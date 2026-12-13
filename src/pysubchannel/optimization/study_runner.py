from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from pysubchannel.core.state import FluidTable2D
from pysubchannel.optimization.case_spec import (
    OptimizationCaseSpec,
    case_spec_from_dict,
    case_spec_to_dict,
    save_case_spec,
)
from pysubchannel.optimization.dakota_io import generate_dakota_deck
from pysubchannel.optimization.evaluator import DakotaEvaluator, EvaluationRecord

ProgressCallback = Callable[[dict[str, Any]], None]


def is_dakota_available() -> bool:
    """Indica se o executável externo `dakota` está disponível no PATH do sistema."""
    return shutil.which("dakota") is not None


@dataclass
class StudyResult:
    """Resultado consolidado de um estudo paramétrico, LHS, SciPy ou Dakota externo."""

    method: str
    case_name: str
    records: list[EvaluationRecord]
    best_record: EvaluationRecord | None
    n_total: int
    n_ok: int
    n_fail: int
    n_feasible: int
    elapsed_s: float
    cancelled: bool = False
    dakota_stdout: str = ""


def _worker_evaluate_single(
    spec_dict: dict[str, Any],
    variables: dict[str, float],
    eval_id: str,
) -> EvaluationRecord:
    """Função top-level picklável para execução paralela com `ProcessPoolExecutor`."""
    spec = case_spec_from_dict(spec_dict)
    # Desabilita escrita direta concorrente de logs pelos workers (agregado no processo pai)
    spec_worker = replace(spec, log_csv=None, log_jsonl=None, warm_start=False)
    evaluator = DakotaEvaluator(spec_worker)
    return evaluator.evaluate(variables, eval_id=eval_id)


def _select_best_record(
    spec: OptimizationCaseSpec,
    records: list[EvaluationRecord],
) -> EvaluationRecord | None:
    ok_recs = [r for r in records if r.status == "OK" and r.responses is not None]
    if not ok_recs:
        return None
    feasible = [r for r in ok_recs if r.all_constraints_satisfied]
    pool = feasible if feasible else ok_recs

    objs = [r for r in spec.responses if r.kind == "objective"]
    primary = objs[0] if objs else spec.responses[0]
    key_name = primary.name
    maximize = primary.sense.strip().lower() == "maximize"

    def _score(rec: EvaluationRecord) -> float:
        assert rec.responses is not None
        val = rec.responses.get(key_name, rec.metrics.get(primary.metric, 0.0))
        return -val if maximize else val

    return min(pool, key=_score)


def _generate_lhs_samples(
    spec: OptimizationCaseSpec,
    n_samples: int,
    seed: int,
) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    n_vars = len(spec.variables)
    if n_vars == 0:
        return [{} for _ in range(n_samples)]

    u = np.empty((n_samples, n_vars), dtype=np.float64)
    for j in range(n_vars):
        perm = rng.permutation(n_samples)
        u[:, j] = (perm + rng.random(n_samples)) / float(n_samples)

    points: list[dict[str, float]] = []
    for i in range(n_samples):
        pt: dict[str, float] = {}
        for j, v in enumerate(spec.variables):
            pt[v.name] = float(v.lower + u[i, j] * (v.upper - v.lower))
        points.append(pt)
    return points


def _generate_sweep_points(
    spec: OptimizationCaseSpec,
    method: str,
    n_samples: int,
) -> list[dict[str, float]]:
    if not spec.variables:
        return [{}]
    base_pt = {v.name: v.effective_initial for v in spec.variables}
    if method == "sweep_1d" or len(spec.variables) == 1:
        v0 = spec.variables[0]
        vals = np.linspace(v0.lower, v0.upper, max(n_samples, 2), dtype=np.float64)
        out = []
        for x in vals:
            pt = dict(base_pt)
            pt[v0.name] = float(x)
            out.append(pt)
        return out

    # grid_2d nas 2 primeiras variáveis
    v0, v1 = spec.variables[0], spec.variables[1]
    n_axis = max(2, int(round(math.sqrt(max(n_samples, 4)))))
    xs = np.linspace(v0.lower, v0.upper, n_axis, dtype=np.float64)
    ys = np.linspace(v1.lower, v1.upper, n_axis, dtype=np.float64)
    out = []
    for x in xs:
        for y in ys:
            pt = dict(base_pt)
            pt[v0.name] = float(x)
            pt[v1.name] = float(y)
            out.append(pt)
    return out


class StudyRunner:
    """Orquestrador de estudos paramétricos, LHS, otimização SciPy e binário externo Dakota."""

    def __init__(self, fluid: FluidTable2D | None = None) -> None:
        self._fluid = fluid

    def run(
        self,
        spec: OptimizationCaseSpec,
        *,
        method: str = "lhs",
        n_samples: int = 12,
        n_workers: int = 1,
        seed: int = 42,
        on_progress: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
        work_dir: str | Path | None = None,
        dakota_method: str = "lhs",
        dakota_executable: str | None = None,
    ) -> StudyResult:
        mkey = method.strip().lower()
        t0 = time.perf_counter()

        if mkey == "dakota_external":
            return self._run_dakota_external(
                spec,
                dakota_method=dakota_method,
                n_samples=n_samples,
                n_workers=n_workers,
                seed=seed,
                on_progress=on_progress,
                cancel_event=cancel_event,
                work_dir=work_dir,
                dakota_executable=dakota_executable,
                t0=t0,
            )

        if mkey == "scipy_opt":
            return self._run_scipy_opt(
                spec,
                max_evals=max(n_samples, 8),
                on_progress=on_progress,
                cancel_event=cancel_event,
                t0=t0,
            )

        if mkey in ("sweep_1d", "grid_2d"):
            points = _generate_sweep_points(spec, mkey, n_samples)
        elif mkey == "lhs":
            points = _generate_lhs_samples(spec, max(n_samples, 2), seed=seed)
        else:
            raise ValueError(
                f"Método de estudo desconhecido: '{method}'. "
                "Use 'sweep_1d', 'grid_2d', 'lhs', 'scipy_opt' ou 'dakota_external'."
            )

        records: list[EvaluationRecord] = []
        cancelled = False
        total = len(points)

        def _emit(rec: EvaluationRecord) -> None:
            if on_progress is None:
                return
            best = _select_best_record(spec, records)
            on_progress(
                {
                    "type": "evaluation",
                    "completed": len(records),
                    "total": total,
                    "n_ok": sum(1 for r in records if r.status == "OK"),
                    "n_fail": sum(1 for r in records if r.status != "OK"),
                    "n_feasible": sum(
                        1 for r in records if r.status == "OK" and r.all_constraints_satisfied
                    ),
                    "record": _record_to_dict(rec),
                    "best": _record_to_dict(best) if best is not None else None,
                }
            )

        if n_workers > 1 and total > 1:
            # Garante que cache .npz exista antes de lançar workers paralelos
            eval_main = DakotaEvaluator(spec, fluid=self._fluid)
            spec_dict = case_spec_to_dict(spec)
            with ProcessPoolExecutor(max_workers=min(n_workers, total)) as pool:
                futs = {
                    pool.submit(_worker_evaluate_single, spec_dict, pt, str(i + 1)): i
                    for i, pt in enumerate(points)
                }
                for fut in as_completed(futs):
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        pool.shutdown(wait=False, cancel_futures=True)
                        break
                    rec = fut.result()
                    eval_main._append_logs(rec)
                    records.append(rec)
                    _emit(rec)
            records.sort(key=lambda r: int(r.eval_id) if r.eval_id.isdigit() else 0)
        else:
            evaluator = DakotaEvaluator(spec, fluid=self._fluid)
            for idx, pt in enumerate(points, start=1):
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                rec = evaluator.evaluate(pt, eval_id=str(idx))
                records.append(rec)
                _emit(rec)

        return _finalize_study_result(mkey, spec, records, time.perf_counter() - t0, cancelled)

    def _run_scipy_opt(
        self,
        spec: OptimizationCaseSpec,
        *,
        max_evals: int,
        on_progress: ProgressCallback | None,
        cancel_event: threading.Event | None,
        t0: float,
    ) -> StudyResult:
        if not spec.variables:
            raise ValueError("Otimização SciPy requer ao menos 1 variável em `spec.variables`.")

        evaluator = DakotaEvaluator(spec, fluid=self._fluid)
        objs = [r for r in spec.responses if r.kind == "objective"]
        primary = objs[0] if objs else spec.responses[0]
        maximize = primary.sense.strip().lower() == "maximize"

        records: list[EvaluationRecord] = []
        cancelled = False

        lowers = np.array([v.lower for v in spec.variables], dtype=np.float64)
        uppers = np.array([v.upper for v in spec.variables], dtype=np.float64)
        spans = np.maximum(uppers - lowers, 1e-12)
        x0_norm = np.array(
            [(v.effective_initial - v.lower) / (v.upper - v.lower) for v in spec.variables],
            dtype=np.float64,
        )

        class _StopOpt(Exception):
            pass

        def _objective(x_norm: np.ndarray) -> float:
            nonlocal cancelled
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                raise _StopOpt()
            if len(records) >= max_evals:
                raise _StopOpt()

            x_clip = np.clip(x_norm, 0.0, 1.0)
            x_real = lowers + x_clip * spans
            vars_map = {v.name: float(x_real[i]) for i, v in enumerate(spec.variables)}
            rec = evaluator.evaluate(vars_map, eval_id=str(len(records) + 1))
            records.append(rec)

            if on_progress is not None:
                best = _select_best_record(spec, records)
                on_progress(
                    {
                        "type": "evaluation",
                        "completed": len(records),
                        "total": max_evals,
                        "n_ok": sum(1 for r in records if r.status == "OK"),
                        "n_fail": sum(1 for r in records if r.status != "OK"),
                        "n_feasible": sum(
                            1 for r in records if r.status == "OK" and r.all_constraints_satisfied
                        ),
                        "record": _record_to_dict(rec),
                        "best": _record_to_dict(best) if best is not None else None,
                    }
                )

            # Barreira suave apenas interna para o otimizador SciPy contornar FAIL/limites
            box_pen = float(np.sum(np.square(x_norm - x_clip))) * 1e6
            if rec.status != "OK" or rec.responses is None:
                return 1.0e9 + box_pen

            raw_val = rec.responses.get(primary.name, rec.metrics.get(primary.metric, 0.0))
            obj_val = -raw_val if maximize else raw_val

            # Penalidade por violação das margens de segurança DesignLimits
            viol = 0.0
            for mkey_name, scale_ref in (
                ("margin_dnbr", 1.0),
                ("margin_t_fuel_k", 100.0),
                ("margin_t_clad_k", 50.0),
                ("margin_delta_p_pa", 1e4),
                ("margin_void", 0.1),
                ("margin_velocity_m_s", 1.0),
            ):
                mval = rec.metrics.get(mkey_name, 0.0)
                if mval < 0.0:
                    viol += (abs(mval) / scale_ref) ** 2
            return float(obj_val + box_pen + 1.0e4 * viol)

        try:
            minimize(
                _objective,
                x0_norm,
                method="Nelder-Mead",
                options={"maxfev": max_evals, "xatol": 1e-3, "fatol": 1e-4},
            )
        except _StopOpt:
            pass

        return _finalize_study_result(
            "scipy_opt", spec, records, time.perf_counter() - t0, cancelled
        )

    def _run_dakota_external(
        self,
        spec: OptimizationCaseSpec,
        *,
        dakota_method: str,
        n_samples: int,
        n_workers: int,
        seed: int,
        on_progress: ProgressCallback | None,
        cancel_event: threading.Event | None,
        work_dir: str | Path | None,
        dakota_executable: str | None,
        t0: float,
    ) -> StudyResult:
        exe = dakota_executable or shutil.which("dakota")
        if not exe:
            raise FileNotFoundError(
                "Executável 'dakota' não encontrado no PATH. Instale o Sandia Dakota ou "
                "use os métodos nativos ('sweep_1d', 'grid_2d', 'lhs', 'scipy_opt')."
            )

        tmp_ctx = tempfile.TemporaryDirectory(prefix="pysubchannel_dakota_") if work_dir is None else None
        run_dir = Path(work_dir) if work_dir is not None else Path(tmp_ctx.name)  # type: ignore[union-attr]
        run_dir.mkdir(parents=True, exist_ok=True)

        try:
            jsonl_path = run_dir / "eval_history.jsonl"
            csv_path = run_dir / "eval_history.csv"
            cache_npz = run_dir / "fluid_cache.npz"
            # Pré-salva tabela termodinâmica no diretório da campanha (< 2 ms por worker!)
            if self._fluid is not None:
                self._fluid.save_npz(cache_npz)

            base_copy = dict(spec.base_config)
            fluid_sec = dict(base_copy.get("fluid", {}))
            if cache_npz.exists():
                fluid_sec["cache_path"] = str(cache_npz)
            base_copy["fluid"] = fluid_sec

            run_spec = replace(
                spec,
                base_config=base_copy,
                log_jsonl=str(jsonl_path),
                log_csv=str(csv_path),
            )
            case_yaml = run_dir / "study.yaml"
            save_case_spec(run_spec, case_yaml)

            driver_cmd = f'"{sys.executable}" -m pysubchannel.optimization.cli'
            deck_txt = generate_dakota_deck(
                run_spec,
                method=dakota_method,
                samples=n_samples,
                concurrency=n_workers,
                batch=(n_workers <= 1),
                driver_cmd=driver_cmd,
                case_file=str(case_yaml),
                seed=seed,
            )
            deck_path = run_dir / "dakota.in"
            deck_path.write_text(deck_txt, encoding="utf-8")

            proc = subprocess.Popen(
                [exe, "-i", str(deck_path)],
                cwd=str(run_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )

            records: list[EvaluationRecord] = []
            read_lines = 0
            cancelled = False

            def _drain_jsonl() -> None:
                nonlocal read_lines
                if not jsonl_path.exists():
                    return
                lines = jsonl_path.read_text(encoding="utf-8").splitlines()
                while read_lines < len(lines):
                    raw_ln = lines[read_lines].strip()
                    read_lines += 1
                    if not raw_ln:
                        continue
                    try:
                        obj = json.loads(raw_ln)
                    except json.JSONDecodeError:
                        continue
                    rec = EvaluationRecord(
                        eval_id=str(obj.get("eval_id", len(records) + 1)),
                        status=str(obj.get("status", "FAIL")),
                        failure_reason=str(obj.get("failure_reason", "")),
                        variables={k: float(v) for k, v in (obj.get("variables") or {}).items()},
                        responses=(
                            None
                            if obj.get("responses") is None
                            else {k: float(v) for k, v in obj["responses"].items()}
                        ),
                        metrics={k: float(v) for k, v in (obj.get("metrics") or {}).items()},
                        all_constraints_satisfied=bool(obj.get("all_constraints_satisfied", False)),
                        wall_time_s=float(obj.get("wall_time_s", 0.0)),
                    )
                    records.append(rec)
                    if on_progress is not None:
                        best = _select_best_record(run_spec, records)
                        on_progress(
                            {
                                "type": "evaluation",
                                "completed": len(records),
                                "total": n_samples,
                                "n_ok": sum(1 for r in records if r.status == "OK"),
                                "n_fail": sum(1 for r in records if r.status != "OK"),
                                "n_feasible": sum(
                                    1
                                    for r in records
                                    if r.status == "OK" and r.all_constraints_satisfied
                                ),
                                "record": _record_to_dict(rec),
                                "best": _record_to_dict(best) if best is not None else None,
                            }
                        )

            while proc.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    proc.terminate()
                    break
                _drain_jsonl()
                time.sleep(0.15)

            stdout_txt, _ = proc.communicate(timeout=10)
            _drain_jsonl()

            res = _finalize_study_result(
                "dakota_external", run_spec, records, time.perf_counter() - t0, cancelled
            )
            res.dakota_stdout = stdout_txt or ""
            return res
        finally:
            if tmp_ctx is not None:
                tmp_ctx.cleanup()


def _record_to_dict(rec: EvaluationRecord) -> dict[str, Any]:
    return {
        "eval_id": rec.eval_id,
        "status": rec.status,
        "failure_reason": rec.failure_reason,
        "all_constraints_satisfied": rec.all_constraints_satisfied,
        "wall_time_s": round(rec.wall_time_s, 4),
        "variables": rec.variables,
        "responses": rec.responses,
        "metrics": rec.metrics,
    }


def _finalize_study_result(
    method: str,
    spec: OptimizationCaseSpec,
    records: list[EvaluationRecord],
    elapsed_s: float,
    cancelled: bool,
) -> StudyResult:
    n_ok = sum(1 for r in records if r.status == "OK")
    n_fail = len(records) - n_ok
    n_feasible = sum(1 for r in records if r.status == "OK" and r.all_constraints_satisfied)
    best = _select_best_record(spec, records)
    return StudyResult(
        method=method,
        case_name=spec.name,
        records=records,
        best_record=best,
        n_total=len(records),
        n_ok=n_ok,
        n_fail=n_fail,
        n_feasible=n_feasible,
        elapsed_s=elapsed_s,
        cancelled=cancelled,
    )
