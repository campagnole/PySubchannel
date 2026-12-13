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
from pysubchannel.optimization.pareto import (
    ParetoAnalysis,
    compute_pareto_analysis,
    constraint_violation_score,
    crowding_distance,
    non_dominated_sort,
    record_is_feasible,
)

ProgressCallback = Callable[[dict[str, Any]], None]


def is_dakota_available() -> bool:
    """Indica se o executável externo `dakota` está disponível no PATH do sistema."""
    return shutil.which("dakota") is not None


@dataclass
class StudyResult:
    """Resultado consolidado de um estudo paramétrico, LHS, NSGA-II, SciPy ou Dakota externo."""

    method: str
    case_name: str
    records: list[EvaluationRecord]
    best_record: EvaluationRecord | None
    pareto: ParetoAnalysis
    n_total: int
    n_ok: int
    n_fail: int
    n_feasible: int
    elapsed_s: float
    cancelled: bool = False
    dakota_stdout: str = ""

    @property
    def pareto_front(self) -> list[EvaluationRecord]:
        return list(self.pareto.front)

    @property
    def recommended_record(self) -> EvaluationRecord | None:
        return self.pareto.recommended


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


def _generate_lhs_unit(n_samples: int, n_vars: int, rng: np.random.Generator) -> np.ndarray:
    """Gera matriz LHS estratificada em [0, 1]^(n_samples × n_vars)."""
    u = np.empty((n_samples, n_vars), dtype=np.float64)
    for j in range(n_vars):
        perm = rng.permutation(n_samples)
        u[:, j] = (perm + rng.random(n_samples)) / float(n_samples)
    return u


def _generate_lhs_samples(
    spec: OptimizationCaseSpec,
    n_samples: int,
    seed: int,
) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    n_vars = len(spec.variables)
    if n_vars == 0:
        return [{} for _ in range(n_samples)]

    u = _generate_lhs_unit(n_samples, n_vars, rng)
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


def _sbx_crossover(
    p1: np.ndarray,
    p2: np.ndarray,
    rng: np.random.Generator,
    *,
    eta_c: float = 15.0,
    prob: float = 0.9,
) -> tuple[np.ndarray, np.ndarray]:
    """Cruzamento binário simulado (SBX) no hipercubo unitário [0, 1]^D."""
    c1 = p1.copy()
    c2 = p2.copy()
    if rng.random() > prob:
        return c1, c2

    for j in range(p1.shape[0]):
        if rng.random() > 0.5 or abs(p1[j] - p2[j]) < 1e-12:
            continue
        u = float(rng.random())
        if u <= 0.5:
            beta = (2.0 * u) ** (1.0 / (eta_c + 1.0))
        else:
            beta = (1.0 / max(2.0 * (1.0 - u), 1e-12)) ** (1.0 / (eta_c + 1.0))
        c1[j] = 0.5 * ((1.0 + beta) * p1[j] + (1.0 - beta) * p2[j])
        c2[j] = 0.5 * ((1.0 - beta) * p1[j] + (1.0 + beta) * p2[j])

    return np.clip(c1, 0.0, 1.0), np.clip(c2, 0.0, 1.0)


def _polynomial_mutation(
    x: np.ndarray,
    rng: np.random.Generator,
    *,
    eta_m: float = 20.0,
) -> np.ndarray:
    """Mutação polinomial de Deb no hipercubo unitário [0, 1]^D."""
    out = x.copy()
    d = max(out.shape[0], 1)
    pm = max(1.0 / d, 0.15)
    for j in range(d):
        if rng.random() > pm:
            continue
        u = float(rng.random())
        if u < 0.5:
            delta = (2.0 * u) ** (1.0 / (eta_m + 1.0)) - 1.0
        else:
            delta = 1.0 - (2.0 * (1.0 - u)) ** (1.0 / (eta_m + 1.0))
        out[j] = float(np.clip(out[j] + delta, 0.0, 1.0))
    return out


def _build_obj_and_viol_arrays(
    spec: OptimizationCaseSpec,
    recs: list[EvaluationRecord],
) -> tuple[np.ndarray, np.ndarray]:
    """Constrói matriz de objetivos em forma de minimização e vetor de violação V(x)."""
    objs = spec.objectives
    n = len(recs)
    m = len(objs)
    obj_min = np.full((n, m), 1.0e12, dtype=np.float64)
    viols = np.full(n, 1.0e9, dtype=np.float64)

    for i, rec in enumerate(recs):
        if rec.status != "OK":
            continue
        viols[i] = constraint_violation_score(rec, spec)
        ok_row = True
        for k, obj in enumerate(objs):
            raw: float | None = None
            if rec.responses is not None and obj.name in rec.responses:
                raw = float(rec.responses[obj.name])
            elif obj.metric in rec.metrics:
                raw = float(rec.metrics[obj.metric])
            if raw is None or not math.isfinite(raw):
                ok_row = False
                break
            obj_min[i, k] = -raw if obj.sense.strip().lower() == "maximize" else raw
        if not ok_row:
            obj_min[i, :] = 1.0e12
            viols[i] = 1.0e9
    return obj_min, viols


def _make_progress_payload(
    spec: OptimizationCaseSpec,
    records: list[EvaluationRecord],
    rec: EvaluationRecord,
    total: int,
    pareto_selection: str | None,
) -> dict[str, Any]:
    pareto = compute_pareto_analysis(spec, records, selection_method=pareto_selection)
    best = pareto.recommended
    return {
        "type": "evaluation",
        "completed": len(records),
        "total": total,
        "n_ok": sum(1 for r in records if r.status == "OK"),
        "n_fail": sum(1 for r in records if r.status != "OK"),
        "n_feasible": sum(1 for r in records if record_is_feasible(r, spec)),
        "record": _record_to_dict(rec),
        "best": _record_to_dict(best) if best is not None else None,
        "pareto": pareto.to_dict(),
    }


class StudyRunner:
    """Orquestrador de estudos paramétricos, LHS, NSGA-II, SciPy e binário externo Dakota."""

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
        dakota_method: str | None = None,
        dakota_executable: str | None = None,
        pareto_selection: str | None = None,
    ) -> StudyResult:
        mkey = method.strip().lower()
        t0 = time.perf_counter()
        eff_selection = (pareto_selection or spec.pareto_selection or "utopia").strip().lower()

        if mkey == "dakota_external":
            eff_dak = (
                dakota_method.strip().lower()
                if dakota_method
                else ("moga" if spec.is_multi_objective else "lhs")
            )
            return self._run_dakota_external(
                spec,
                dakota_method=eff_dak,
                n_samples=n_samples,
                n_workers=n_workers,
                seed=seed,
                on_progress=on_progress,
                cancel_event=cancel_event,
                work_dir=work_dir,
                dakota_executable=dakota_executable,
                pareto_selection=eff_selection,
                t0=t0,
            )

        if mkey == "nsga2":
            return self._run_nsga2(
                spec,
                max_evals=max(n_samples, 6),
                n_workers=n_workers,
                seed=seed,
                on_progress=on_progress,
                cancel_event=cancel_event,
                pareto_selection=eff_selection,
                t0=t0,
            )

        if mkey == "scipy_opt":
            return self._run_scipy_opt(
                spec,
                max_evals=max(n_samples, 8),
                on_progress=on_progress,
                cancel_event=cancel_event,
                pareto_selection=eff_selection,
                t0=t0,
            )

        if mkey in ("sweep_1d", "grid_2d"):
            points = _generate_sweep_points(spec, mkey, n_samples)
        elif mkey == "lhs":
            points = _generate_lhs_samples(spec, max(n_samples, 2), seed=seed)
        else:
            raise ValueError(
                f"Método de estudo desconhecido: '{method}'. "
                "Use 'sweep_1d', 'grid_2d', 'lhs', 'nsga2', 'scipy_opt' ou 'dakota_external'."
            )

        records: list[EvaluationRecord] = []
        cancelled = False
        total = len(points)

        def _emit(rec: EvaluationRecord) -> None:
            if on_progress is None:
                return
            on_progress(_make_progress_payload(spec, records, rec, total, eff_selection))

        if n_workers > 1 and total > 1:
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

        return _finalize_study_result(
            mkey, spec, records, time.perf_counter() - t0, cancelled, eff_selection
        )

    def _run_nsga2(
        self,
        spec: OptimizationCaseSpec,
        *,
        max_evals: int,
        n_workers: int,
        seed: int,
        on_progress: ProgressCallback | None,
        cancel_event: threading.Event | None,
        pareto_selection: str,
        t0: float,
    ) -> StudyResult:
        """NSGA-II restrito nativo (Deb, 2002) para otimização multi-objetivo e Frente de Pareto."""
        if not spec.variables:
            raise ValueError("Otimização NSGA-II requer ao menos 1 variável em `spec.variables`.")

        rng = np.random.default_rng(seed)
        n_vars = len(spec.variables)
        lowers = np.array([v.lower for v in spec.variables], dtype=np.float64)
        uppers = np.array([v.upper for v in spec.variables], dtype=np.float64)
        spans = uppers - lowers

        # Dimensiona população par para executar >= 2 gerações dentro do orçamento `max_evals`
        raw_pop = max(4, min(32, int(round(math.sqrt(max_evals) * 2.0))))
        pop_size = min(raw_pop, max(4, (max_evals // 2) * 2))
        if pop_size % 2 == 1:
            pop_size = max(4, pop_size - 1)

        evaluator = DakotaEvaluator(spec, fluid=self._fluid)
        spec_dict = case_spec_to_dict(spec) if n_workers > 1 else None

        all_records: list[EvaluationRecord] = []
        cancelled = False

        def _unit_to_dict(u_vec: np.ndarray) -> dict[str, float]:
            real = lowers + np.clip(u_vec, 0.0, 1.0) * spans
            return {v.name: float(real[j]) for j, v in enumerate(spec.variables)}

        def _eval_batch(u_mat: np.ndarray) -> tuple[list[np.ndarray], list[EvaluationRecord]]:
            nonlocal cancelled
            k = u_mat.shape[0]
            eval_xs: list[np.ndarray] = []
            eval_recs: list[EvaluationRecord] = []
            if k == 0:
                return eval_xs, eval_recs

            start_id = len(all_records) + 1
            if n_workers > 1 and k > 1 and spec_dict is not None:
                with ProcessPoolExecutor(max_workers=min(n_workers, k)) as pool:
                    fut_map = {
                        pool.submit(
                            _worker_evaluate_single,
                            spec_dict,
                            _unit_to_dict(u_mat[i]),
                            str(start_id + i),
                        ): i
                        for i in range(k)
                    }
                    ordered: list[tuple[int, EvaluationRecord]] = []
                    for fut in as_completed(fut_map):
                        if cancel_event is not None and cancel_event.is_set():
                            cancelled = True
                            pool.shutdown(wait=False, cancel_futures=True)
                            break
                        idx_local = fut_map[fut]
                        rec = fut.result()
                        evaluator._append_logs(rec)
                        all_records.append(rec)
                        ordered.append((idx_local, rec))
                        if on_progress is not None:
                            on_progress(
                                _make_progress_payload(
                                    spec, all_records, rec, max_evals, pareto_selection
                                )
                            )
                    ordered.sort(key=lambda pair: pair[0])
                    for idx_local, rec in ordered:
                        eval_xs.append(u_mat[idx_local].copy())
                        eval_recs.append(rec)
            else:
                for i in range(k):
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        break
                    rec = evaluator.evaluate(_unit_to_dict(u_mat[i]), eval_id=str(start_id + i))
                    all_records.append(rec)
                    eval_xs.append(u_mat[i].copy())
                    eval_recs.append(rec)
                    if on_progress is not None:
                        on_progress(
                            _make_progress_payload(
                                spec, all_records, rec, max_evals, pareto_selection
                            )
                        )
            return eval_xs, eval_recs

        # Geração 0: LHS estratificado para cobertura inicial excelente
        n_init = min(pop_size, max_evals)
        u_init = _generate_lhs_unit(n_init, n_vars, rng)
        pop_x, pop_recs = _eval_batch(u_init)

        # Loop evolutivo (seleção por torneio binário -> SBX -> mutação polinomial -> elitismo)
        while not cancelled and len(all_records) < max_evals and len(pop_recs) >= 2:
            n_cur = len(pop_recs)
            obj_min, viols = _build_obj_and_viol_arrays(spec, pop_recs)
            fronts = non_dominated_sort(obj_min, viols)

            ranks = np.empty(n_cur, dtype=np.int32)
            crowd = np.zeros(n_cur, dtype=np.float64)
            for r_idx, front in enumerate(fronts):
                cd = crowding_distance(obj_min, front)
                for pos, ind_idx in enumerate(front):
                    ranks[ind_idx] = r_idx
                    crowd[ind_idx] = cd[pos]

            def _tournament(
                n_pool: int = n_cur,
                rank_arr: np.ndarray = ranks,
                crowd_arr: np.ndarray = crowd,
            ) -> int:
                a = int(rng.integers(0, n_pool))
                b = int(rng.integers(0, n_pool))
                if rank_arr[a] < rank_arr[b]:
                    return a
                if rank_arr[b] < rank_arr[a]:
                    return b
                return a if crowd_arr[a] >= crowd_arr[b] else b

            n_off = min(pop_size, max_evals - len(all_records))
            off_list: list[np.ndarray] = []
            while len(off_list) < n_off:
                p1 = pop_x[_tournament()]
                p2 = pop_x[_tournament()]
                c1, c2 = _sbx_crossover(p1, p2, rng)
                off_list.append(_polynomial_mutation(c1, rng))
                if len(off_list) < n_off:
                    off_list.append(_polynomial_mutation(c2, rng))

            off_x, off_recs = _eval_batch(np.asarray(off_list, dtype=np.float64))
            if not off_recs:
                break

            # Seleção ambiental elitista (pais + filhos -> melhores `pop_size`)
            comb_x = [*pop_x, *off_x]
            comb_recs = [*pop_recs, *off_recs]
            c_obj, c_viol = _build_obj_and_viol_arrays(spec, comb_recs)
            c_fronts = non_dominated_sort(c_obj, c_viol)

            next_x: list[np.ndarray] = []
            next_recs: list[EvaluationRecord] = []
            for front in c_fronts:
                if len(next_recs) + len(front) <= pop_size:
                    for idx in front:
                        next_x.append(comb_x[idx])
                        next_recs.append(comb_recs[idx])
                else:
                    need = pop_size - len(next_recs)
                    cd = crowding_distance(c_obj, front)
                    order = np.argsort(-cd, kind="mergesort")
                    for pos in order[:need]:
                        idx = front[int(pos)]
                        next_x.append(comb_x[idx])
                        next_recs.append(comb_recs[idx])
                    break
            pop_x = next_x
            pop_recs = next_recs

        all_records.sort(key=lambda r: int(r.eval_id) if r.eval_id.isdigit() else 0)
        return _finalize_study_result(
            "nsga2", spec, all_records, time.perf_counter() - t0, cancelled, pareto_selection
        )

    def _run_scipy_opt(
        self,
        spec: OptimizationCaseSpec,
        *,
        max_evals: int,
        on_progress: ProgressCallback | None,
        cancel_event: threading.Event | None,
        pareto_selection: str,
        t0: float,
    ) -> StudyResult:
        if not spec.variables:
            raise ValueError("Otimização SciPy requer ao menos 1 variável em `spec.variables`.")

        evaluator = DakotaEvaluator(spec, fluid=self._fluid)
        objs = spec.objectives
        weights = np.array([o.weight for o in objs], dtype=np.float64)
        w_norm = weights / float(np.sum(weights))
        signs = np.array(
            [-1.0 if o.sense.strip().lower() == "maximize" else 1.0 for o in objs],
            dtype=np.float64,
        )

        records: list[EvaluationRecord] = []
        cancelled = False
        ref_scales: list[float] | None = None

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
            nonlocal cancelled, ref_scales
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
                on_progress(
                    _make_progress_payload(spec, records, rec, max_evals, pareto_selection)
                )

            # Barreira suave apenas interna para o otimizador SciPy contornar FAIL/limites
            box_pen = float(np.sum(np.square(x_norm - x_clip))) * 1e6
            if rec.status != "OK" or rec.responses is None:
                return 1.0e9 + box_pen

            raw_vals = [
                float(rec.responses.get(o.name, rec.metrics.get(o.metric, 0.0))) for o in objs
            ]
            if ref_scales is None:
                ref_scales = [max(abs(v), 1.0) for v in raw_vals]

            if len(objs) == 1:
                obj_val = float(signs[0] * raw_vals[0])
            else:
                obj_val = float(
                    sum(
                        w_norm[k] * signs[k] * (raw_vals[k] / ref_scales[k])
                        for k in range(len(objs))
                    )
                )

            viol = constraint_violation_score(rec, spec)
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
            "scipy_opt", spec, records, time.perf_counter() - t0, cancelled, pareto_selection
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
        pareto_selection: str,
        t0: float,
    ) -> StudyResult:
        exe = dakota_executable or shutil.which("dakota")
        if not exe:
            raise FileNotFoundError(
                "Executável 'dakota' não encontrado no PATH. Instale o Sandia Dakota ou "
                "use os métodos nativos ('nsga2', 'lhs', 'grid_2d', 'sweep_1d', 'scipy_opt')."
            )

        tmp_ctx = tempfile.TemporaryDirectory(prefix="pysubchannel_dakota_") if work_dir is None else None
        run_dir = Path(work_dir) if work_dir is not None else Path(tmp_ctx.name)  # type: ignore[union-attr]
        run_dir.mkdir(parents=True, exist_ok=True)

        try:
            jsonl_path = run_dir / "eval_history.jsonl"
            csv_path = run_dir / "eval_history.csv"
            cache_npz = run_dir / "fluid_cache.npz"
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
                        on_progress(
                            _make_progress_payload(
                                run_spec, records, rec, n_samples, pareto_selection
                            )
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
                "dakota_external",
                run_spec,
                records,
                time.perf_counter() - t0,
                cancelled,
                pareto_selection,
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
    pareto_selection: str | None = None,
) -> StudyResult:
    n_ok = sum(1 for r in records if r.status == "OK")
    n_fail = len(records) - n_ok
    n_feasible = sum(1 for r in records if record_is_feasible(r, spec))
    pareto = compute_pareto_analysis(spec, records, selection_method=pareto_selection)
    return StudyResult(
        method=method,
        case_name=spec.name,
        records=records,
        best_record=pareto.recommended,
        pareto=pareto,
        n_total=len(records),
        n_ok=n_ok,
        n_fail=n_fail,
        n_feasible=n_feasible,
        elapsed_s=elapsed_s,
        cancelled=cancelled,
    )
