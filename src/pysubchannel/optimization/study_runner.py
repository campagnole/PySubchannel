from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from pysubchannel.backends.parallel import (
    ParallelCommunicator,
    local_thread_context,
)
from pysubchannel.core.state import FluidTable2D
from pysubchannel.io.result_store import resolve_result_dir, sanitize_case_stem
from pysubchannel.optimization.algorithms import (
    enumerate_cartesian_points,
    normalize_method_name,
)
from pysubchannel.optimization.case_spec import (
    OptimizationCaseSpec,
    VariableSpec,
    case_spec_from_dict,
    case_spec_to_dict,
    save_case_spec,
)
from pysubchannel.optimization.dakota_io import generate_dakota_deck
from pysubchannel.optimization.evaluator import DakotaEvaluator, EvaluationRecord
from pysubchannel.optimization.mpi_pool import (
    evaluate_batch_mpi_master,
    init_mpi_workers,
    run_mpi_worker_loop,
    stop_mpi_workers,
)
from pysubchannel.optimization.pareto import (
    ParetoAnalysis,
    compute_pareto_analysis,
    constraint_violation_score,
    crowding_distance,
    non_dominated_sort,
    record_is_feasible,
    write_pareto_csv,
)

ProgressCallback = Callable[[dict[str, Any]], None]

_DAKOTA_METHODS_SET = frozenset(
    {
        "moga",
        "soga",
        "pareto_set",
        "coliny_ea",
        "coliny_pattern_search",
        "efficient_global",
        "optpp_q_newton",
        "sampling",
        "multidim_parameter_study",
        "list_parameter_study",
    }
)


def is_dakota_available(executable: str | None = None) -> bool:
    """Return whether the external `dakota` executable is available on PATH (or explicit path)."""
    if executable:
        p = Path(executable)
        return p.is_file() or shutil.which(executable) is not None
    return shutil.which("dakota") is not None


def is_dakota_wsl_available(distro: str | None = None) -> bool:
    """Return whether `dakota` is callable inside Windows Subsystem for Linux (WSL)."""
    if not sys.platform.startswith("win") or shutil.which("wsl") is None:
        return False
    cmd = ["wsl"]
    if distro:
        cmd.extend(["-d", str(distro)])
    cmd.extend(["--", "which", "dakota"])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        return proc.returncode == 0 and bool(proc.stdout.strip())
    except Exception:
        return False


def _win_to_wsl_path(path: str | Path) -> str:
    """Convert a Windows path (`D:\\foo\\bar`) to its WSL mount path (`/mnt/d/foo/bar`)."""
    raw_in = str(path).strip()
    m_in = re.match(r"^([A-Za-z]):[\\/](.*)$", raw_in)
    if m_in:
        drive = m_in.group(1).lower()
        rest = m_in.group(2).replace("\\", "/")
        return f"/mnt/{drive}/{rest}"
    raw = str(Path(path).resolve())
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", raw)
    if not m:
        return raw.replace("\\", "/")
    drive = m.group(1).lower()
    rest = m.group(2).replace("\\", "/")
    return f"/mnt/{drive}/{rest}"


def resolve_dakota_study_dir(
    spec: OptimizationCaseSpec,
    *,
    output_dir: str | Path | None = None,
    workdir: str | Path | None = None,
) -> Path:
    """Resolve campaign directory: explicit `output_dir`, else `<CASE>_RES/dakota/<STUDY_NAME>/`."""
    if output_dir is not None and str(output_dir).strip():
        return Path(output_dir).resolve()
    if spec.execution.output_dir:
        return Path(spec.execution.output_dir).resolve()
    wd = Path(workdir).resolve() if workdir is not None else Path.cwd().resolve()
    if spec.reference_case:
        case_stem = sanitize_case_stem(spec.reference_case)
    else:
        case_stem = sanitize_case_stem(spec.name)
    res_dir = resolve_result_dir(case_stem, wd)
    study_stem = sanitize_case_stem(spec.name)
    return (res_dir / "dakota" / study_stem).resolve()


def _vars_fingerprint(variables: Mapping[str, Any]) -> str:
    """Canonical fingerprint string for checkpoint/resume deduplication."""
    norm: dict[str, Any] = {}
    for k in sorted(variables.keys()):
        v = variables[k]
        if isinstance(v, (bool,)):
            norm[k] = v
        elif isinstance(v, (int, np.integer)):
            norm[k] = int(v)
        elif isinstance(v, (float, np.floating)):
            fv = float(v)
            norm[k] = round(fv, 10) if math.isfinite(fv) else str(fv)
        else:
            norm[k] = str(v)
    return json.dumps(norm, sort_keys=True, ensure_ascii=False)


def _load_resume_records(jsonl_path: Path) -> tuple[list[EvaluationRecord], dict[str, EvaluationRecord]]:
    """Load prior OK/FAIL records from `eval_history.jsonl` for resume."""
    records: list[EvaluationRecord] = []
    by_fp: dict[str, EvaluationRecord] = {}
    if not jsonl_path.is_file():
        return records, by_fp
    for raw_ln in jsonl_path.read_text(encoding="utf-8").splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError:
            continue
        rec = EvaluationRecord(
            eval_id=str(obj.get("eval_id", len(records) + 1)),
            status=str(obj.get("status", "FAIL")),
            failure_reason=str(obj.get("failure_reason", "")),
            variables=dict(obj.get("variables") or {}),
            responses=(
                None
                if obj.get("responses") is None
                else {str(k): float(v) for k, v in obj["responses"].items()}
            ),
            metrics={str(k): float(v) for k, v in (obj.get("metrics") or {}).items()},
            all_constraints_satisfied=bool(obj.get("all_constraints_satisfied", False)),
            wall_time_s=float(obj.get("wall_time_s", 0.0)),
        )
        records.append(rec)
        if rec.status == "OK":
            by_fp[_vars_fingerprint(rec.variables)] = rec
    return records, by_fp


@dataclass
class StudyResult:
    """Consolidated result of a parametric, LHS, NSGA-II, SciPy, or external Dakota study."""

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
    output_dir: str | None = None
    exported_files: dict[str, str] | None = None

    @property
    def pareto_front(self) -> list[EvaluationRecord]:
        return list(self.pareto.front)

    @property
    def recommended_record(self) -> EvaluationRecord | None:
        return self.pareto.recommended


def _worker_evaluate_single(
    spec_dict: dict[str, Any],
    variables: dict[str, Any],
    eval_id: str,
    eval_dir_str: str | None = None,
    threads_per_worker: int | None = None,
) -> EvaluationRecord:
    """Top-level picklable function for parallel execution with `ProcessPoolExecutor`."""
    spec = case_spec_from_dict(spec_dict)
    spec_worker = replace(spec, log_csv=None, log_jsonl=None, warm_start=False)
    ed = Path(eval_dir_str) if eval_dir_str else None
    with local_thread_context(threads_per_worker, guard_blas=True):
        evaluator = DakotaEvaluator(spec_worker)
        return evaluator.evaluate(variables, eval_id=eval_id, eval_dir=ed)


def _generate_lhs_unit(n_samples: int, n_vars: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a stratified LHS matrix in [0, 1]^(n_samples × n_vars)."""
    u = np.empty((n_samples, n_vars), dtype=np.float64)
    for j in range(n_vars):
        perm = rng.permutation(n_samples)
        u[:, j] = (perm + rng.random(n_samples)) / float(n_samples)
    return u


def _decode_mixed_vector(u_vec: np.ndarray, variables: tuple[VariableSpec, ...]) -> dict[str, Any]:
    """Map unit vector `u` in [0, 1]^D to mixed continuous/stepped/list/dict values."""
    out: dict[str, Any] = {}
    for j, v in enumerate(variables):
        u = float(np.clip(u_vec[j], 0.0, 1.0))
        if v.is_continuous:
            assert v.lower is not None and v.upper is not None
            out[v.name] = float(v.lower + u * (v.upper - v.lower))
        else:
            levels = v.discrete_levels()
            if not levels:
                out[v.name] = v.effective_initial
            else:
                idx = min(int(math.floor(u * len(levels))), len(levels) - 1)
                out[v.name] = levels[idx]
    return out


def _generate_lhs_samples(
    spec: OptimizationCaseSpec,
    n_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    n_vars = len(spec.variables)
    if n_vars == 0:
        return [{} for _ in range(n_samples)]

    u = _generate_lhs_unit(n_samples, n_vars, rng)
    points: list[dict[str, Any]] = []
    for i in range(n_samples):
        points.append(_decode_mixed_vector(u[i], spec.variables))
    return points


def _generate_sweep_points(
    spec: OptimizationCaseSpec,
    method: str,
    n_samples: int,
) -> list[dict[str, Any]]:
    if not spec.variables:
        return [{}]
    base_pt = {v.name: v.effective_initial for v in spec.variables}
    if method == "sweep_1d" or len(spec.variables) == 1:
        v0 = spec.variables[0]
        if v0.is_discrete:
            vals = list(v0.discrete_levels())
        else:
            assert v0.lower is not None and v0.upper is not None
            vals = [float(x) for x in np.linspace(v0.lower, v0.upper, max(n_samples, 2), dtype=np.float64)]
        out = []
        for x in vals:
            pt = dict(base_pt)
            pt[v0.name] = x
            out.append(pt)
        return out

    # grid_2d over the first 2 variables
    v0, v1 = spec.variables[0], spec.variables[1]
    n_axis = max(2, int(round(math.sqrt(max(n_samples, 4)))))
    if v0.is_discrete:
        xs = list(v0.discrete_levels())
    else:
        assert v0.lower is not None and v0.upper is not None
        xs = [float(x) for x in np.linspace(v0.lower, v0.upper, n_axis, dtype=np.float64)]
    if v1.is_discrete:
        ys = list(v1.discrete_levels())
    else:
        assert v1.lower is not None and v1.upper is not None
        ys = [float(y) for y in np.linspace(v1.lower, v1.upper, n_axis, dtype=np.float64)]
    out = []
    for x in xs:
        for y in ys:
            pt = dict(base_pt)
            pt[v0.name] = x
            pt[v1.name] = y
            out.append(pt)
    return out


def _sbx_crossover(
    p1: np.ndarray,
    p2: np.ndarray,
    rng: np.random.Generator,
    *,
    is_discrete: np.ndarray | None = None,
    eta_c: float = 15.0,
    prob: float = 0.9,
) -> tuple[np.ndarray, np.ndarray]:
    """Mixed SBX (continuous) + uniform discrete crossover in `[0, 1]^D`."""
    c1 = p1.copy()
    c2 = p2.copy()
    if rng.random() > prob:
        return c1, c2

    for j in range(p1.shape[0]):
        if is_discrete is not None and bool(is_discrete[j]):
            if rng.random() < 0.5:
                c1[j], c2[j] = p2[j], p1[j]
            continue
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
    is_discrete: np.ndarray | None = None,
    n_levels: np.ndarray | None = None,
    eta_m: float = 20.0,
) -> np.ndarray:
    """Mixed polynomial (continuous) + uniform category mutation in `[0, 1]^D`."""
    out = x.copy()
    d = max(out.shape[0], 1)
    pm = max(1.0 / d, 0.15)
    for j in range(d):
        if rng.random() > pm:
            continue
        if is_discrete is not None and bool(is_discrete[j]):
            k = int(n_levels[j]) if (n_levels is not None and n_levels[j] > 1) else 2
            choice = int(rng.integers(0, k))
            out[j] = (choice + 0.5) / float(k)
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
    """Build objective matrix in canonical minimization form (handles `target` sense) and violations."""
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
            sense = obj.sense.strip().lower()
            if sense == "maximize":
                obj_min[i, k] = -raw
            elif sense == "target":
                tv = 0.0 if obj.target_value is None else float(obj.target_value)
                obj_min[i, k] = abs(raw - tv)
            else:
                obj_min[i, k] = raw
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


def _persist_campaign_bundle(
    spec: OptimizationCaseSpec,
    res: StudyResult,
    out_dir: Path,
    *,
    dakota_method: str,
    samples: int,
    n_workers: int,
    seed: int,
    evaluator: DakotaEvaluator | None = None,
) -> dict[str, str]:
    """Write standardized campaign artifacts inside `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, str] = {}

    study_yaml = save_case_spec(spec, out_dir / "study.yaml")
    exported["study_yaml"] = str(study_yaml)

    if spec.reference_yaml:
        ref_snap = out_dir / "reference_snapshot.yaml"
        ref_snap.write_text(spec.reference_yaml, encoding="utf-8")
        exported["reference_snapshot"] = str(ref_snap)

    deck_txt = generate_dakota_deck(
        spec,
        method=dakota_method,
        samples=samples,
        concurrency=n_workers,
        batch=(n_workers <= 1),
        case_file="study.yaml",
        seed=seed,
    )
    deck_path = out_dir / "dakota.in"
    deck_path.write_text(deck_txt, encoding="utf-8")
    exported["dakota_deck"] = str(deck_path)

    pareto_csv = write_pareto_csv(out_dir / "pareto_front.csv", spec, res.pareto)
    exported["pareto_csv"] = str(pareto_csv)

    if spec.execution.artifact_policy == "pareto_only" and evaluator is not None and res.pareto.front:
        p_dirs = evaluator.export_pareto_artifacts(res.pareto.front, out_dir / "pareto_evals")
        if p_dirs:
            exported["pareto_evals_dir"] = str(out_dir / "pareto_evals")

    summary_payload = {
        "name": spec.name,
        "method": res.method,
        "n_total": res.n_total,
        "n_ok": res.n_ok,
        "n_fail": res.n_fail,
        "n_feasible": res.n_feasible,
        "elapsed_s": round(res.elapsed_s, 4),
        "cancelled": res.cancelled,
        "artifact_policy": spec.execution.artifact_policy,
        "pareto": res.pareto.to_dict(),
        "best": _record_to_dict(res.best_record) if res.best_record is not None else None,
        "exported_files": dict(exported),
    }
    sum_path = out_dir / "study_summary.json"
    sum_path.write_text(json.dumps(summary_payload, indent=2, allow_nan=False), encoding="utf-8")
    exported["summary_json"] = str(sum_path)
    return exported


class StudyRunner:
    """Orchestrator for mixed-variable native, external Dakota, and WSL Dakota studies."""

    def __init__(self, fluid: FluidTable2D | None = None) -> None:
        self._fluid = fluid

    def run(
        self,
        spec: OptimizationCaseSpec,
        *,
        method: str | None = None,
        n_samples: int | None = None,
        n_workers: int | None = None,
        seed: int | None = None,
        on_progress: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
        work_dir: str | Path | None = None,
        dakota_method: str | None = None,
        dakota_executable: str | None = None,
        pareto_selection: str | None = None,
        engine: str | None = None,
        resume: bool | None = None,
        persist_bundle: bool = False,
        comm: ParallelCommunicator | None = None,
    ) -> StudyResult:
        t0 = time.perf_counter()
        eff_engine = (engine or spec.execution.engine or "native").strip().lower()
        eff_method = normalize_method_name(method or spec.algorithm.method or "lhs")
        eff_samples = int(n_samples if n_samples is not None else spec.algorithm.effective_max_evals)
        eff_workers = int(n_workers if n_workers is not None else spec.execution.n_workers)
        eff_seed = int(seed if seed is not None else spec.algorithm.seed)
        eff_selection = (pareto_selection or spec.pareto_selection or "utopia").strip().lower()
        eff_resume = bool(spec.execution.resume if resume is None else resume)
        eff_dak_exe = dakota_executable or spec.execution.dakota_executable
        use_mpi_pool = bool(comm is not None and comm.size > 1 and eff_engine == "native")
        n_cpu = max(int(os.cpu_count() or 1), 1)
        eff_tpw = (
            spec.execution.threads_per_worker
            if spec.execution.threads_per_worker is not None
            else (
                max(1, n_cpu // max(comm.size, 1))
                if use_mpi_pool and comm is not None
                else (max(1, n_cpu // max(eff_workers, 1)) if eff_workers > 1 else None)
            )
        )

        # Non-root OpenMPI ranks act as persistent evaluation workers until Rank 0 finishes
        if use_mpi_pool and comm is not None and not comm.is_root:
            run_mpi_worker_loop(comm, threads_per_worker=eff_tpw)
            empty_pareto = compute_pareto_analysis(spec, [], selection_method=eff_selection)
            return StudyResult(
                method=eff_method,
                case_name=spec.name,
                records=[],
                best_record=None,
                pareto=empty_pareto,
                n_total=0,
                n_ok=0,
                n_fail=0,
                n_feasible=0,
                elapsed_s=time.perf_counter() - t0,
            )
        eff_dak_method = normalize_method_name(
            dakota_method
            if dakota_method
            else (
                eff_method
                if eff_method in _DAKOTA_METHODS_SET
                else (spec.algorithm.dakota_method or ("moga" if spec.is_multi_objective else "sampling"))
            )
        )

        # Auto-select engine if caller passed dakota_external or a Dakota-only method
        if eff_method == "dakota_external":
            eff_engine = "dakota_external"
            eff_method = eff_dak_method
        elif eff_method in _DAKOTA_METHODS_SET and eff_engine == "native" and engine is None and method is not None:
            eff_engine = "dakota_wsl" if (not is_dakota_available(eff_dak_exe) and is_dakota_wsl_available(spec.execution.wsl_distro)) else "dakota_external"

        # Configure persistent bundle logs when output_dir / work_dir / resume requested
        out_dir_path: Path | None = None
        eff_spec = spec
        if persist_bundle or work_dir is not None or spec.execution.output_dir is not None:
            if work_dir is not None and spec.execution.output_dir is None and eff_engine in ("dakota_external", "dakota_wsl"):
                out_dir_path = Path(work_dir).resolve()
            elif persist_bundle or spec.execution.output_dir is not None:
                out_dir_path = resolve_dakota_study_dir(spec, output_dir=spec.execution.output_dir, workdir=work_dir)
            if out_dir_path is not None:
                out_dir_path.mkdir(parents=True, exist_ok=True)
                eff_spec = replace(
                    eff_spec,
                    log_jsonl=eff_spec.log_jsonl or str(out_dir_path / "eval_history.jsonl"),
                    log_csv=eff_spec.log_csv or str(out_dir_path / "eval_history.csv"),
                )

        if eff_engine == "dakota_external":
            res = self._run_dakota_external(
                eff_spec,
                dakota_method=eff_dak_method,
                n_samples=eff_samples,
                n_workers=eff_workers,
                seed=eff_seed,
                on_progress=on_progress,
                cancel_event=cancel_event,
                work_dir=out_dir_path or work_dir,
                dakota_executable=eff_dak_exe,
                pareto_selection=eff_selection,
                t0=t0,
            )
            if out_dir_path is not None and persist_bundle:
                res.output_dir = str(out_dir_path)
                res.exported_files = _persist_campaign_bundle(
                    eff_spec,
                    res,
                    out_dir_path,
                    dakota_method=eff_dak_method,
                    samples=eff_samples,
                    n_workers=eff_workers,
                    seed=eff_seed,
                    evaluator=DakotaEvaluator(eff_spec, fluid=self._fluid),
                )
            return res

        if eff_engine == "dakota_wsl":
            res = self._run_dakota_wsl(
                eff_spec,
                dakota_method=eff_dak_method,
                n_samples=eff_samples,
                n_workers=eff_workers,
                seed=eff_seed,
                on_progress=on_progress,
                cancel_event=cancel_event,
                work_dir=out_dir_path or work_dir,
                wsl_distro=eff_spec.execution.wsl_distro,
                pareto_selection=eff_selection,
                t0=t0,
            )
            if out_dir_path is not None and persist_bundle:
                res.output_dir = str(out_dir_path)
                res.exported_files = _persist_campaign_bundle(
                    eff_spec,
                    res,
                    out_dir_path,
                    dakota_method=eff_dak_method,
                    samples=eff_samples,
                    n_workers=eff_workers,
                    seed=eff_seed,
                    evaluator=DakotaEvaluator(eff_spec, fluid=self._fluid),
                )
            return res

        # Load resume cache if enabled
        resume_cache: dict[str, EvaluationRecord] = {}
        prior_records: list[EvaluationRecord] = []
        if eff_resume and eff_spec.log_jsonl:
            prior_records, resume_cache = _load_resume_records(Path(eff_spec.log_jsonl))

        evaluator = DakotaEvaluator(eff_spec, fluid=self._fluid)
        if use_mpi_pool and comm is not None:
            init_mpi_workers(comm, case_spec_to_dict(eff_spec))

        try:
            if eff_method == "nsga2":
                res = self._run_nsga2(
                    eff_spec,
                    evaluator=evaluator,
                    max_evals=max(eff_samples, 6),
                    n_workers=eff_workers,
                    seed=eff_seed,
                    on_progress=on_progress,
                    cancel_event=cancel_event,
                    pareto_selection=eff_selection,
                    resume_cache=resume_cache,
                    prior_records=prior_records,
                    out_dir=out_dir_path,
                    t0=t0,
                    threads_per_worker=eff_tpw,
                    comm=comm if use_mpi_pool else None,
                )
            elif eff_method == "scipy_opt":
                res = self._run_scipy_opt(
                    eff_spec,
                    evaluator=evaluator,
                    max_evals=max(eff_samples, 8),
                    on_progress=on_progress,
                    cancel_event=cancel_event,
                    pareto_selection=eff_selection,
                    resume_cache=resume_cache,
                    out_dir=out_dir_path,
                    t0=t0,
                )
            else:
                if eff_method in ("sweep_1d", "grid_2d"):
                    points = _generate_sweep_points(eff_spec, eff_method, eff_samples)
                elif eff_method == "full_factorial":
                    points = enumerate_cartesian_points(eff_spec, partitions=eff_spec.algorithm.partitions)
                elif eff_method == "list_study":
                    points = eff_spec.explicit_points_list() or enumerate_cartesian_points(
                        eff_spec, partitions=eff_spec.algorithm.partitions
                    )
                elif eff_method == "lhs":
                    points = _generate_lhs_samples(eff_spec, max(eff_samples, 2), seed=eff_seed)
                else:
                    raise ValueError(
                        f"Unknown study method: '{eff_method}'. "
                        "Use 'sweep_1d', 'grid_2d', 'full_factorial', 'list_study', 'lhs', 'nsga2', 'scipy_opt', or 'dakota_external'."
                    )

                records: list[EvaluationRecord] = []
                cancelled = False
                total = len(points)

                def _emit(rec: EvaluationRecord) -> None:
                    if on_progress is None:
                        return
                    on_progress(_make_progress_payload(eff_spec, records, rec, total, eff_selection))

                # Separate cached resume points vs. pending evaluations
                pending: list[tuple[int, dict[str, Any]]] = []
                for i, pt in enumerate(points):
                    fp = _vars_fingerprint(pt)
                    if fp in resume_cache:
                        cached_rec = resume_cache[fp]
                        records.append(cached_rec)
                        _emit(cached_rec)
                    else:
                        pending.append((i + 1, pt))

                if use_mpi_pool and comm is not None and len(pending) > 0:
                    mpi_tasks: list[tuple[int, str, dict[str, Any], str | None]] = []
                    for pos, (eid_int, pt) in enumerate(pending):
                        ed_str = (
                            str(out_dir_path / "evals" / f"eval_{eid_int}")
                            if (out_dir_path is not None and eff_spec.execution.artifact_policy == "all")
                            else None
                        )
                        mpi_tasks.append((pos, str(eid_int), pt, ed_str))

                    def _on_mpi_res(_idx: int, rec: EvaluationRecord) -> None:
                        evaluator._append_logs(rec)
                        records.append(rec)
                        _emit(rec)

                    _, cancelled = evaluate_batch_mpi_master(
                        comm,
                        mpi_tasks,
                        on_result=_on_mpi_res,
                        cancel_event=cancel_event,
                    )
                    records.sort(key=lambda r: int(r.eval_id) if r.eval_id.isdigit() else 0)
                elif eff_workers > 1 and len(pending) > 1:
                    spec_dict = case_spec_to_dict(eff_spec)
                    with ProcessPoolExecutor(max_workers=min(eff_workers, len(pending))) as pool:
                        futs = {}
                        for eid_int, pt in pending:
                            ed_str = (
                                str(out_dir_path / "evals" / f"eval_{eid_int}")
                                if (out_dir_path is not None and eff_spec.execution.artifact_policy == "all")
                                else None
                            )
                            futs[
                                pool.submit(
                                    _worker_evaluate_single,
                                    spec_dict,
                                    pt,
                                    str(eid_int),
                                    ed_str,
                                    eff_tpw,
                                )
                            ] = eid_int
                        for fut in as_completed(futs):
                            if cancel_event is not None and cancel_event.is_set():
                                cancelled = True
                                pool.shutdown(wait=False, cancel_futures=True)
                                break
                            rec = fut.result()
                            evaluator._append_logs(rec)
                            records.append(rec)
                            _emit(rec)
                    records.sort(key=lambda r: int(r.eval_id) if r.eval_id.isdigit() else 0)
                else:
                    with local_thread_context(eff_tpw, guard_blas=True):
                        for eid_int, pt in pending:
                            if cancel_event is not None and cancel_event.is_set():
                                cancelled = True
                                break
                            ed = (
                                (out_dir_path / "evals" / f"eval_{eid_int}")
                                if (out_dir_path is not None and eff_spec.execution.artifact_policy == "all")
                                else None
                            )
                            rec = evaluator.evaluate(pt, eval_id=str(eid_int), eval_dir=ed)
                            records.append(rec)
                            _emit(rec)

                res = _finalize_study_result(
                    eff_method, eff_spec, records, time.perf_counter() - t0, cancelled, eff_selection
                )
        finally:
            if use_mpi_pool and comm is not None:
                stop_mpi_workers(comm)

        if out_dir_path is not None and persist_bundle:
            res.output_dir = str(out_dir_path)
            res.exported_files = _persist_campaign_bundle(
                eff_spec,
                res,
                out_dir_path,
                dakota_method=eff_dak_method,
                samples=eff_samples,
                n_workers=eff_workers,
                seed=eff_seed,
                evaluator=evaluator,
            )
        return res

    def _run_nsga2(
        self,
        spec: OptimizationCaseSpec,
        *,
        evaluator: DakotaEvaluator,
        max_evals: int,
        n_workers: int,
        seed: int,
        on_progress: ProgressCallback | None,
        cancel_event: threading.Event | None,
        pareto_selection: str,
        resume_cache: dict[str, EvaluationRecord],
        prior_records: list[EvaluationRecord],
        out_dir: Path | None,
        t0: float,
        threads_per_worker: int | None = None,
        comm: ParallelCommunicator | None = None,
    ) -> StudyResult:
        """Native mixed-variable constrained NSGA-II (Deb, 2002)."""
        if not spec.variables:
            raise ValueError("NSGA-II optimization requires at least 1 variable in `spec.variables`.")

        rng = np.random.default_rng(seed)
        n_vars = len(spec.variables)
        is_disc = np.array([v.is_discrete for v in spec.variables], dtype=np.bool_)
        n_levels = np.array([v.n_discrete_levels or 0 for v in spec.variables], dtype=np.int32)

        raw_pop = spec.algorithm.population_size or max(4, min(32, int(round(math.sqrt(max_evals) * 2.0))))
        pop_size = min(raw_pop, max(4, (max_evals // 2) * 2))
        if pop_size % 2 == 1:
            pop_size = max(4, pop_size - 1)

        spec_dict = case_spec_to_dict(spec) if n_workers > 1 else None
        all_records: list[EvaluationRecord] = []
        cancelled = False

        def _eval_batch(u_mat: np.ndarray) -> tuple[list[np.ndarray], list[EvaluationRecord]]:
            nonlocal cancelled
            k = u_mat.shape[0]
            eval_xs: list[np.ndarray] = []
            eval_recs: list[EvaluationRecord] = []
            if k == 0:
                return eval_xs, eval_recs

            start_id = len(all_records) + len(prior_records) + 1
            pending: list[tuple[int, int, dict[str, Any]]] = []
            for i in range(k):
                vdict = _decode_mixed_vector(u_mat[i], spec.variables)
                fp = _vars_fingerprint(vdict)
                if fp in resume_cache:
                    crec = resume_cache[fp]
                    all_records.append(crec)
                    eval_xs.append(u_mat[i].copy())
                    eval_recs.append(crec)
                    if on_progress is not None:
                        on_progress(_make_progress_payload(spec, all_records, crec, max_evals, pareto_selection))
                else:
                    pending.append((i, start_id + i, vdict))

            if comm is not None and comm.size > 1 and len(pending) > 0:
                mpi_tasks_g: list[tuple[int, str, dict[str, Any], str | None]] = []
                for i_loc, eid_i, vdict in pending:
                    ed_s = (
                        str(out_dir / "evals" / f"eval_{eid_i}")
                        if (out_dir is not None and spec.execution.artifact_policy == "all")
                        else None
                    )
                    mpi_tasks_g.append((i_loc, str(eid_i), vdict, ed_s))

                def _on_mpi_g(_idx: int, rec: EvaluationRecord) -> None:
                    evaluator._append_logs(rec)
                    all_records.append(rec)
                    if on_progress is not None:
                        on_progress(
                            _make_progress_payload(spec, all_records, rec, max_evals, pareto_selection)
                        )

                ordered_mpi, c_mpi = evaluate_batch_mpi_master(
                    comm,
                    mpi_tasks_g,
                    on_result=_on_mpi_g,
                    cancel_event=cancel_event,
                )
                if c_mpi:
                    cancelled = True
                for idx_local, rec in ordered_mpi:
                    eval_xs.append(u_mat[idx_local].copy())
                    eval_recs.append(rec)
            elif n_workers > 1 and len(pending) > 1 and spec_dict is not None:
                with ProcessPoolExecutor(max_workers=min(n_workers, len(pending))) as pool:
                    fut_map = {}
                    for i_loc, eid_i, vdict in pending:
                        ed_s = (
                            str(out_dir / "evals" / f"eval_{eid_i}")
                            if (out_dir is not None and spec.execution.artifact_policy == "all")
                            else None
                        )
                        fut_map[
                            pool.submit(
                                _worker_evaluate_single,
                                spec_dict,
                                vdict,
                                str(eid_i),
                                ed_s,
                                threads_per_worker,
                            )
                        ] = i_loc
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
                                _make_progress_payload(spec, all_records, rec, max_evals, pareto_selection)
                            )
                    ordered.sort(key=lambda pair: pair[0])
                    for idx_local, rec in ordered:
                        eval_xs.append(u_mat[idx_local].copy())
                        eval_recs.append(rec)
            else:
                for i_loc, eid_i, vdict in pending:
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        break
                    ed = (
                        (out_dir / "evals" / f"eval_{eid_i}")
                        if (out_dir is not None and spec.execution.artifact_policy == "all")
                        else None
                    )
                    rec = evaluator.evaluate(vdict, eval_id=str(eid_i), eval_dir=ed)
                    all_records.append(rec)
                    eval_xs.append(u_mat[i_loc].copy())
                    eval_recs.append(rec)
                    if on_progress is not None:
                        on_progress(
                            _make_progress_payload(spec, all_records, rec, max_evals, pareto_selection)
                        )
            return eval_xs, eval_recs

        n_init = min(pop_size, max_evals)
        u_init = _generate_lhs_unit(n_init, n_vars, rng)
        pop_x, pop_recs = _eval_batch(u_init)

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
                c1, c2 = _sbx_crossover(p1, p2, rng, is_discrete=is_disc)
                off_list.append(_polynomial_mutation(c1, rng, is_discrete=is_disc, n_levels=n_levels))
                if len(off_list) < n_off:
                    off_list.append(_polynomial_mutation(c2, rng, is_discrete=is_disc, n_levels=n_levels))

            off_x, off_recs = _eval_batch(np.asarray(off_list, dtype=np.float64))
            if not off_recs:
                break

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
        evaluator: DakotaEvaluator,
        max_evals: int,
        on_progress: ProgressCallback | None,
        cancel_event: threading.Event | None,
        pareto_selection: str,
        resume_cache: dict[str, EvaluationRecord],
        out_dir: Path | None,
        t0: float,
    ) -> StudyResult:
        if not spec.variables:
            raise ValueError("SciPy optimization requires at least 1 variable in `spec.variables`.")

        objs = spec.objectives
        weights = np.array([o.weight for o in objs], dtype=np.float64)
        w_norm = weights / float(np.sum(weights))

        records: list[EvaluationRecord] = []
        cancelled = False
        ref_scales: list[float] | None = None

        x0_norm = np.full(len(spec.variables), 0.5, dtype=np.float64)
        for i, v in enumerate(spec.variables):
            if v.is_continuous and v.lower is not None and v.upper is not None:
                x0_norm[i] = (float(v.effective_initial) - v.lower) / max(v.upper - v.lower, 1e-12)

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
            vars_map = _decode_mixed_vector(x_clip, spec.variables)
            fp = _vars_fingerprint(vars_map)
            if fp in resume_cache:
                rec = resume_cache[fp]
            else:
                ed = (
                    (out_dir / "evals" / f"eval_{len(records) + 1}")
                    if (out_dir is not None and spec.execution.artifact_policy == "all")
                    else None
                )
                rec = evaluator.evaluate(vars_map, eval_id=str(len(records) + 1), eval_dir=ed)
            records.append(rec)

            if on_progress is not None:
                on_progress(_make_progress_payload(spec, records, rec, max_evals, pareto_selection))

            box_pen = float(np.sum(np.square(x_norm - x_clip))) * 1e6
            if rec.status != "OK" or rec.responses is None:
                return 1.0e9 + box_pen

            raw_vals = [
                float(rec.responses.get(o.name, rec.metrics.get(o.metric, 0.0))) for o in objs
            ]
            if ref_scales is None:
                ref_scales = [max(abs(v), 1.0) for v in raw_vals]

            def _canon(k: int) -> float:
                sense = objs[k].sense.strip().lower()
                if sense == "maximize":
                    return -raw_vals[k]
                if sense == "target":
                    raw_tv = objs[k].target_value
                    tv = 0.0 if raw_tv is None else float(raw_tv)
                    return abs(raw_vals[k] - tv)
                return raw_vals[k]

            if len(objs) == 1:
                obj_val = _canon(0)
            else:
                obj_val = float(
                    sum(w_norm[k] * (_canon(k) / ref_scales[k]) for k in range(len(objs)))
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
                "Executable 'dakota' not found on PATH. Install Sandia Dakota, use "
                "engine='dakota_wsl' on Windows/WSL, or use the native methods "
                "('nsga2', 'lhs', 'full_factorial', 'grid_2d', 'sweep_1d', 'scipy_opt')."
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
            if not spec.is_universal_mode:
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
                        variables=dict(obj.get("variables") or {}),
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

    def _run_dakota_wsl(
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
        wsl_distro: str | None,
        pareto_selection: str,
        t0: float,
    ) -> StudyResult:
        """Invoke Sandia Dakota inside Windows Subsystem for Linux (WSL)."""
        if not is_dakota_wsl_available(wsl_distro):
            raise FileNotFoundError(
                "Dakota executable not found inside WSL. Install Dakota in your WSL distro "
                "or choose engine='native' / 'dakota_external'."
            )

        tmp_ctx = tempfile.TemporaryDirectory(prefix="pysubchannel_dakota_wsl_") if work_dir is None else None
        run_dir = Path(work_dir) if work_dir is not None else Path(tmp_ctx.name)  # type: ignore[union-attr]
        run_dir.mkdir(parents=True, exist_ok=True)
        try:
            jsonl_path = run_dir / "eval_history.jsonl"
            csv_path = run_dir / "eval_history.csv"
            run_spec = replace(spec, log_jsonl=str(jsonl_path), log_csv=str(csv_path))
            case_yaml = run_dir / "study.yaml"
            save_case_spec(run_spec, case_yaml)

            # Driver script invokes the host Windows Python executable from WSL via /mnt/...
            win_py_wsl = _win_to_wsl_path(sys.executable)
            driver_sh = run_dir / "run_driver.sh"
            driver_sh.write_text(
                f'#!/bin/sh\nexec "{win_py_wsl}" -m pysubchannel.optimization.cli "$@"\n',
                encoding="utf-8",
                newline="\n",
            )
            driver_wsl = _win_to_wsl_path(driver_sh)
            deck_txt = generate_dakota_deck(
                run_spec,
                method=dakota_method,
                samples=n_samples,
                concurrency=n_workers,
                batch=(n_workers <= 1),
                driver_cmd=driver_wsl,
                case_file=_win_to_wsl_path(case_yaml),
                seed=seed,
            )
            deck_path = run_dir / "dakota.in"
            deck_path.write_text(deck_txt, encoding="utf-8", newline="\n")

            cmd = ["wsl"]
            if wsl_distro:
                cmd.extend(["-d", str(wsl_distro)])
            cmd.extend(["--", "bash", "-lc", f'chmod +x "{driver_wsl}" && cd "{_win_to_wsl_path(run_dir)}" && dakota -i dakota.in'])

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            records: list[EvaluationRecord] = []
            read_lines = 0
            cancelled = False

            def _drain() -> None:
                nonlocal read_lines
                if not jsonl_path.exists():
                    return
                lines = jsonl_path.read_text(encoding="utf-8").splitlines()
                while read_lines < len(lines):
                    ln = lines[read_lines].strip()
                    read_lines += 1
                    if not ln:
                        continue
                    try:
                        obj = json.loads(ln)
                    except json.JSONDecodeError:
                        continue
                    rec = EvaluationRecord(
                        eval_id=str(obj.get("eval_id", len(records) + 1)),
                        status=str(obj.get("status", "FAIL")),
                        failure_reason=str(obj.get("failure_reason", "")),
                        variables=dict(obj.get("variables") or {}),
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
                        on_progress(_make_progress_payload(run_spec, records, rec, n_samples, pareto_selection))

            while proc.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    proc.terminate()
                    break
                _drain()
                time.sleep(0.15)
            stdout_txt, _ = proc.communicate(timeout=10)
            _drain()

            res = _finalize_study_result(
                "dakota_wsl",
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
        elapsed_s=float(elapsed_s),
        cancelled=cancelled,
    )
