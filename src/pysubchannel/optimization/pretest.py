"""Pre-test evaluation, geometry preflight, compatibility checks & resource estimator (Ring 3).

Supports two complementary modes before launching a full Dakota campaign:
  1. Static Preflight (instant, 0 solves): validates reference case, variable paths,
     linked dict options / `db_source` presets, safe expressions, algorithm compatibility,
     boundary & discrete-option geometry builds, exact/budgeted evaluation counts, and
     host CPU/RAM/disk vs. worker concurrency.
  2. Timed Reference Probe (`run_probe=True`, 1–2 live evaluations): measures real cold/warm
     wall-clock times, RSS memory, disk footprint, and response extraction, projecting total
     wall time, peak RAM, and disk usage under the configured `artifact_policy`.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from pysubchannel.core.state import FluidTable2D
from pysubchannel.optimization.algorithms import (
    CompatibilityIssue,
    EvaluationBudget,
    check_algorithm_compatibility,
    estimate_evaluation_budget,
    normalize_method_name,
)
from pysubchannel.optimization.case_spec import OptimizationCaseSpec
from pysubchannel.optimization.evaluator import DakotaEvaluator
from pysubchannel.optimization.metrics_registry import get_known_metric_names
from pysubchannel.optimization.parameterizer import apply_variables_to_simulation_dict
from pysubchannel.optimization.safe_expr import validate_safe_expression
from pysubchannel.optimization.study_runner import (
    is_dakota_available,
    is_dakota_wsl_available,
)


def _get_host_memory_mb() -> tuple[float | None, float | None]:
    """Return `(total_ram_mb, available_ram_mb)` without external dependencies like psutil."""
    try:
        if sys.platform.startswith("win"):
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return stat.ullTotalPhys / (1024.0 * 1024.0), stat.ullAvailPhys / (1024.0 * 1024.0)
        elif Path("/proc/meminfo").is_file():
            info: dict[str, float] = {}
            for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                parts = ln.split()
                if len(parts) >= 2:
                    info[parts[0].rstrip(":")] = float(parts[1]) / 1024.0
            return info.get("MemTotal"), info.get("MemAvailable", info.get("MemFree"))
    except Exception:
        pass
    return None, None


def _get_process_rss_mb() -> float:
    """Best-effort current process RSS memory in MB (stdlib only)."""
    try:
        if sys.platform.startswith("win"):
            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            handle = ctypes.windll.kernel32.GetCurrentProcess()  # type: ignore[attr-defined]
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):  # type: ignore[attr-defined]
                return pmc.WorkingSetSize / (1024.0 * 1024.0)
        else:
            import resource

            ru = resource.getrusage(resource.RUSAGE_SELF)
            return float(ru.ru_maxrss) / (1024.0 if sys.platform.startswith("linux") else (1024.0 * 1024.0))
    except Exception:
        pass
    return 0.0


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total / (1024.0 * 1024.0)


@dataclass(frozen=True)
class BoundaryCheckItem:
    """Result of geometry/schema build check at nominal, corner, or discrete option."""

    label: str
    variables: dict[str, Any]
    status: str  # "OK" | "FAIL"
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "variables": dict(self.variables),
            "status": self.status,
            "message": self.message,
        }


@dataclass(frozen=True)
class PretestAdvisory:
    """Structured pre-test advisory (`ok`, `warning`, or `error`)."""

    severity: str
    code: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
        }


@dataclass(frozen=True)
class ProbeResult:
    """Measured runtime/resource telemetry from optional live probe evaluation(s)."""

    n_probes_run: int
    cold_wall_time_s: float
    warm_wall_time_s: float | None
    peak_rss_mb: float
    disk_per_eval_mb: float
    all_responses_ok: bool
    missing_or_failed_responses: tuple[str, ...]
    error_message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_probes_run": self.n_probes_run,
            "cold_wall_time_s": round(self.cold_wall_time_s, 4),
            "warm_wall_time_s": None if self.warm_wall_time_s is None else round(self.warm_wall_time_s, 4),
            "peak_rss_mb": round(self.peak_rss_mb, 2),
            "disk_per_eval_mb": round(self.disk_per_eval_mb, 3),
            "all_responses_ok": self.all_responses_ok,
            "missing_or_failed_responses": list(self.missing_or_failed_responses),
            "error_message": self.error_message,
        }


@dataclass(frozen=True)
class ResourceEstimate:
    """Projected wall time, RAM, and disk requirements vs. host resources."""

    n_workers: int
    cpu_cores: int
    ram_total_mb: float | None
    ram_available_mb: float | None
    disk_free_mb: float
    artifact_policy: str
    estimated_per_eval_s: float
    estimated_wall_time_min_s: float
    estimated_wall_time_expected_s: float
    estimated_wall_time_max_s: float
    estimated_peak_ram_mb: float
    estimated_disk_mb: float
    is_measured: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_workers": self.n_workers,
            "cpu_cores": self.cpu_cores,
            "ram_total_mb": None if self.ram_total_mb is None else round(self.ram_total_mb, 1),
            "ram_available_mb": None if self.ram_available_mb is None else round(self.ram_available_mb, 1),
            "disk_free_mb": round(self.disk_free_mb, 1),
            "artifact_policy": self.artifact_policy,
            "estimated_per_eval_s": round(self.estimated_per_eval_s, 4),
            "estimated_wall_time_min_s": round(self.estimated_wall_time_min_s, 2),
            "estimated_wall_time_expected_s": round(self.estimated_wall_time_expected_s, 2),
            "estimated_wall_time_max_s": round(self.estimated_wall_time_max_s, 2),
            "estimated_peak_ram_mb": round(self.estimated_peak_ram_mb, 1),
            "estimated_disk_mb": round(self.estimated_disk_mb, 2),
            "is_measured": self.is_measured,
        }


@dataclass(frozen=True)
class PretestReport:
    """Consolidated static + optional timed-probe pre-test evaluation report."""

    study_name: str
    method: str
    engine: str
    ready: bool
    profile: dict[str, Any]
    budget: EvaluationBudget
    compatibility: tuple[CompatibilityIssue, ...]
    boundary_checks: tuple[BoundaryCheckItem, ...]
    resources: ResourceEstimate
    probe: ProbeResult | None
    advisories: tuple[PretestAdvisory, ...]
    dakota_available: bool
    dakota_wsl_available: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "study_name": self.study_name,
            "method": self.method,
            "engine": self.engine,
            "ready": self.ready,
            "profile": dict(self.profile),
            "budget": self.budget.to_dict(),
            "compatibility": [c.to_dict() for c in self.compatibility],
            "boundary_checks": [b.to_dict() for b in self.boundary_checks],
            "resources": self.resources.to_dict(),
            "probe": self.probe.to_dict() if self.probe is not None else None,
            "advisories": [a.to_dict() for a in self.advisories],
            "dakota_available": self.dakota_available,
            "dakota_wsl_available": self.dakota_wsl_available,
        }

    def format_text(self) -> str:
        status = "READY" if self.ready else "BLOCKED / ERRORS FOUND"
        lines = [
            "=" * 72,
            f"PySubchannel Dakota Pre-Test Report — {self.study_name} [{status}]",
            "=" * 72,
            f"  Engine / Method : {self.engine} / {self.method}",
            f"  Problem Profile : mode={self.profile.get('mode')} | transient={self.profile.get('is_transient')} | coupling={self.profile.get('coupling_mode')}",
            f"  Simulations     : expected={self.budget.expected_evals} (range {self.budget.min_evals}–{self.budget.max_evals}, {'exact' if self.budget.is_exact else 'budgeted'})",
            f"  Budget Formula  : {self.budget.formula_explanation}",
        ]
        if self.budget.discrete_combinations is not None:
            lines.append(f"  Discrete Space  : {self.budget.discrete_combinations} combinations")
        b_ok = sum(1 for b in self.boundary_checks if b.status == "OK")
        lines.append(f"  Boundary Checks : {b_ok}/{len(self.boundary_checks)} OK")
        for b in self.boundary_checks:
            if b.status != "OK":
                lines.append(f"    ✗ {b.label}: {b.message}")
        r = self.resources
        tag = "measured" if r.is_measured else "heuristic"
        lines.append(
            f"  Time Estimate   : {r.estimated_wall_time_expected_s:.1f}s "
            f"(min {r.estimated_wall_time_min_s:.1f}s, max {r.estimated_wall_time_max_s:.1f}s, {r.estimated_per_eval_s:.2f}s/eval [{tag}], {r.n_workers} worker(s))"
        )
        lines.append(
            f"  RAM / Disk Est. : {r.estimated_peak_ram_mb:.0f} MB RAM peak | "
            f"{r.estimated_disk_mb:.2f} MB disk ({r.artifact_policy}; free {r.disk_free_mb:.0f} MB)"
        )
        if self.probe is not None:
            w_str = f"{self.probe.warm_wall_time_s:.3f}s" if self.probe.warm_wall_time_s is not None else "n/a"
            lines.append(
                f"  Timed Probe     : {self.probe.n_probes_run} eval(s) | cold={self.probe.cold_wall_time_s:.3f}s | warm={w_str} | "
                f"responses_ok={'YES' if self.probe.all_responses_ok else 'NO'}"
            )
        if self.advisories:
            lines.append("  Advisories:")
            for adv in self.advisories:
                icon = {"ok": "✓", "warning": "!", "error": "✗"}.get(adv.severity, "•")
                lines.append(f"    {icon} [{adv.severity.upper()}] {adv.message}")
        lines.append("=" * 72)
        return "\n".join(lines)


def _heuristic_eval_cost(profile: dict[str, Any], artifact_policy: str) -> tuple[float, float, float]:
    """Return `(sec_per_eval, ram_mb_per_worker, disk_mb_per_eval)` heuristic estimates."""
    mode = str(profile.get("mode", "bundle"))
    is_tr = bool(profile.get("is_transient", False))
    cm = str(profile.get("coupling_mode", "none"))
    n_unknowns = int(profile.get("n_unknowns") or 200)

    base_s = 0.25 + 0.0005 * max(n_unknowns, 100)
    ram_mb = 180.0 + 0.02 * max(n_unknowns, 100)
    disk_mb = 0.05 if artifact_policy == "minimal" else (1.5 + 0.001 * n_unknowns)

    if mode == "core":
        base_s = max(base_s, 1.0)
        ram_mb = max(ram_mb, 350.0)
        disk_mb = max(disk_mb, 3.0 if artifact_policy != "minimal" else 0.1)
    if is_tr:
        n_steps = max(int(profile.get("n_transient_steps") or 20), 1)
        base_s *= max(2.0, n_steps * 0.15)
        disk_mb *= 2.0 if artifact_policy != "minimal" else 1.0
    if cm == "openmc":
        backend = str(profile.get("openmc_backend") or "auto")
        if backend == "surrogate":
            base_s = max(base_s, 0.8)
        else:
            base_s = max(base_s * 10.0, 20.0)
            ram_mb = max(ram_mb, 800.0)
            disk_mb = max(disk_mb, 15.0 if artifact_policy != "minimal" else 0.2)
    elif cm in ("precice", "serpent", "four_way"):
        base_s = max(base_s * 8.0, 15.0)
        ram_mb = max(ram_mb, 600.0)
    elif cm == "fmi":
        base_s = max(base_s * 2.0, 1.0)

    return base_s, ram_mb, disk_mb


def run_pretest(
    spec: OptimizationCaseSpec,
    *,
    method: str | None = None,
    engine: str | None = None,
    n_workers: int | None = None,
    run_probe: bool = False,
    n_probe: int = 1,
    fluid: FluidTable2D | None = None,
    save_report_path: str | Path | None = None,
) -> PretestReport:
    """Execute static preflight checks and optional timed probe evaluation(s)."""
    eff_engine = (engine or spec.execution.engine or "native").strip().lower()
    eff_method = normalize_method_name(method or spec.algorithm.method or "nsga2")
    eff_workers = max(1, int(n_workers if n_workers is not None else spec.execution.n_workers))
    policy = spec.execution.artifact_policy
    dak_ok = is_dakota_available(spec.execution.dakota_executable)
    wsl_ok = is_dakota_wsl_available(spec.execution.wsl_distro)

    advisories: list[PretestAdvisory] = []
    boundary_checks: list[BoundaryCheckItem] = []

    # 1. Compatibility checks
    compat = tuple(check_algorithm_compatibility(spec, eff_method, engine=eff_engine))
    for ci in compat:
        advisories.append(PretestAdvisory(ci.severity, "algorithm_compat", ci.message))

    if eff_engine == "dakota_external" and not dak_ok:
        advisories.append(
            PretestAdvisory(
                "error",
                "dakota_missing",
                "Engine 'dakota_external' requested, but 'dakota' binary was not found on PATH.",
            )
        )
    if eff_engine == "dakota_wsl" and not wsl_ok:
        advisories.append(
            PretestAdvisory(
                "error",
                "dakota_wsl_missing",
                "Engine 'dakota_wsl' requested, but 'dakota' was not found inside WSL.",
            )
        )

    # 2. Budget estimation
    budget = estimate_evaluation_budget(spec, eff_method, spec.algorithm, engine=eff_engine)

    # 3. Variable & response validation
    known_metrics = get_known_metric_names()
    for v in spec.variables:
        if v.var_type == "dict":
            try:
                opts = v.resolved_options()
                if not opts:
                    advisories.append(
                        PretestAdvisory("error", "empty_dict_var", f"Linked variable '{v.name}' resolved zero options.")
                    )
            except Exception as exc:
                advisories.append(
                    PretestAdvisory("error", "db_source_error", f"Variable '{v.name}' failed to resolve options: {exc}")
                )
        for dt in v.derived_targets:
            if dt.expression:
                try:
                    validate_safe_expression(dt.expression)
                except ValueError as exc:
                    advisories.append(
                        PretestAdvisory("error", "derived_expr_invalid", f"Derived target '{dt.target}' of '{v.name}': {exc}")
                    )

    for r in spec.responses:
        if r.expression:
            try:
                validate_safe_expression(r.expression)
            except ValueError as exc:
                advisories.append(
                    PretestAdvisory("error", "response_expr_invalid", f"Response '{r.name}': {exc}")
                )
        elif r.metric not in known_metrics and not r.metric.startswith("core.assembly."):
            advisories.append(
                PretestAdvisory(
                    "warning",
                    "custom_metric",
                    f"Response '{r.name}' references non-canonical metric '{r.metric}' (verify it is emitted by launcher/coupling).",
                )
            )

    # 4. Inspect problem profile & run boundary/option build checks (0 solves)
    profile: dict[str, Any] = {
        "mode": "bundle",
        "is_transient": False,
        "coupling_mode": "none",
        "n_unknowns": 0,
        "openmc_backend": None,
        "openmc_threads": 1,
    }

    nominal = {v.name: v.effective_initial for v in spec.variables}
    test_points: list[tuple[str, dict[str, Any]]] = [("nominal", dict(nominal))]
    if spec.variables:
        lo_pt = dict(nominal)
        hi_pt = dict(nominal)
        for v in spec.variables:
            if v.var_type in ("continuous", "stepped") and v.lower is not None and v.upper is not None:
                lo_pt[v.name] = float(v.lower)
                hi_pt[v.name] = float(v.upper)
            elif v.is_discrete:
                lvls = v.discrete_levels()
                if lvls:
                    lo_pt[v.name] = lvls[0]
                    hi_pt[v.name] = lvls[-1]
        test_points.append(("lower_corner", lo_pt))
        test_points.append(("upper_corner", hi_pt))
        for v in spec.variables:
            if v.var_type in ("dict", "list"):
                for opt_val in v.discrete_levels():
                    pt = dict(nominal)
                    pt[v.name] = opt_val
                    test_points.append((f"{v.name}={opt_val}", pt))

    if spec.is_universal_mode:
        from pysubchannel.io.input_file import SimulationInput
        from pysubchannel.io.runner import build_simulation

        ref_base = Path(spec.reference_base_dir).resolve() if spec.reference_base_dir else None
        raw_doc: dict[str, Any] = {}
        try:
            if spec.reference_yaml:
                loaded = yaml.safe_load(spec.reference_yaml)
                if isinstance(loaded, dict):
                    raw_doc = loaded
            elif spec.reference_case:
                rp = Path(spec.reference_case).resolve()
                ref_base = ref_base or rp.parent
                loaded = yaml.safe_load(rp.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    raw_doc = loaded
            elif isinstance(spec.base_config, dict):
                raw_doc = dict(spec.base_config)
        except Exception as exc:
            advisories.append(PretestAdvisory("error", "ref_yaml_load", f"Failed to load reference YAML: {exc}"))

        for idx_pt, (lbl, pt) in enumerate(test_points):
            if not raw_doc:
                break
            try:
                patched = apply_variables_to_simulation_dict(raw_doc, spec.variables, pt, base_dir=ref_base)
                sim = SimulationInput.from_dict(patched, base_dir=ref_base)
                cm = sim.coupling.mode.lower() if sim.coupling else "none"
                if idx_pt == 0:
                    profile["mode"] = sim.mode
                    profile["is_transient"] = bool(sim.transient and sim.transient.enabled)
                    profile["coupling_mode"] = cm
                    if sim.transient and sim.transient.enabled and sim.transient.dt > 0.0:
                        profile["n_transient_steps"] = int(math.ceil((sim.transient.t_end - sim.transient.t_start) / sim.transient.dt))
                    if sim.coupling:
                        profile["openmc_backend"] = sim.coupling.openmc_backend or sim.coupling.openmc_driver
                    if sim.neutronics and sim.neutronics.threads:
                        profile["openmc_threads"] = int(sim.neutronics.threads)
                # Build geometry without solving to catch rod_diameter >= pitch, T_inlet >= T_sat, etc.
                built = build_simulation(sim, fluid_table=fluid)
                if idx_pt == 0:
                    profile["n_ch"] = int(built.session.geom.n_ch)
                    profile["n_z"] = int(built.session.geom.n_z)
                    profile["n_gap"] = int(built.session.geom.n_gap)
                    profile["n_unknowns"] = int(built.session.geom.n_ch * built.session.geom.n_z)
                boundary_checks.append(BoundaryCheckItem(lbl, pt, "OK", "Schema & geometry build valid."))
            except Exception as exc:
                boundary_checks.append(BoundaryCheckItem(lbl, pt, "FAIL", str(exc)))

    n_b_fail = sum(1 for b in boundary_checks if b.status != "OK")
    if n_b_fail > 0:
        advisories.append(
            PretestAdvisory(
                "warning",
                "boundary_check_fail",
                f"{n_b_fail}/{len(boundary_checks)} boundary/option geometry checks failed (will emit FAIL during run).",
            )
        )

    # 5. Host hardware check & oversubscription detection
    cpu_cores = int(os.cpu_count() or 1)
    ram_total_mb, ram_avail_mb = _get_host_memory_mb()
    disk_target = Path(spec.execution.output_dir or Path.cwd()).resolve()
    while not disk_target.exists() and disk_target.parent != disk_target:
        disk_target = disk_target.parent
    disk_free_mb = shutil.disk_usage(disk_target).free / (1024.0 * 1024.0)

    threads_per_worker = max(1, int(profile.get("openmc_threads") or 1))
    if eff_workers * threads_per_worker > cpu_cores:
        advisories.append(
            PretestAdvisory(
                "warning",
                "cpu_oversubscription",
                f"Configured {eff_workers} worker(s) × {threads_per_worker} thread(s) exceeds {cpu_cores} logical CPU cores.",
            )
        )

    # 6. Optional live timed probe
    probe_res: ProbeResult | None = None
    est_s, est_ram_per_worker, est_disk_full_mb = _heuristic_eval_cost(profile, policy)
    is_measured = False
    cold_s = est_s
    warm_s: float | None = None

    if run_probe:
        tmp_probe_ctx = tempfile.TemporaryDirectory(prefix="pysubchannel_pretest_probe_")
        probe_dir = Path(tmp_probe_ctx.name)
        try:
            rss_before = _get_process_rss_mb()
            ev = DakotaEvaluator(spec, fluid=fluid)
            t0 = time.perf_counter()
            rec1 = ev.evaluate(
                nominal,
                eval_id="probe_1",
                eval_dir=probe_dir / "eval_1",
                force_export_artifacts=(policy != "minimal"),
                log_record=False,
            )
            cold_s = max(time.perf_counter() - t0, 1e-4)
            rss_after = _get_process_rss_mb()
            est_ram_per_worker = max(est_ram_per_worker, rss_after, rss_before + 32.0)
            est_disk_full_mb = max(_dir_size_mb(probe_dir / "eval_1"), 0.05)

            missing_resps: list[str] = []
            if rec1.status == "OK" and rec1.responses is not None:
                for r in spec.responses:
                    if r.name not in rec1.responses or not math.isfinite(rec1.responses[r.name]):
                        missing_resps.append(r.name)
            else:
                missing_resps = [r.name for r in spec.responses]

            n_run = 1
            if n_probe >= 2 and rec1.status == "OK" and spec.variables:
                # Slightly perturbed probe to measure warm-start speedup
                pt2 = dict(nominal)
                for v in spec.variables:
                    if v.is_continuous and v.lower is not None and v.upper is not None:
                        pt2[v.name] = float(v.lower + 0.55 * (v.upper - v.lower))
                        break
                t1 = time.perf_counter()
                ev.evaluate(pt2, eval_id="probe_2", log_record=False)
                warm_s = max(time.perf_counter() - t1, 1e-4)
                n_run = 2

            est_s = warm_s if (warm_s is not None and spec.warm_start) else cold_s
            is_measured = True
            probe_res = ProbeResult(
                n_probes_run=n_run,
                cold_wall_time_s=cold_s,
                warm_wall_time_s=warm_s,
                peak_rss_mb=est_ram_per_worker,
                disk_per_eval_mb=est_disk_full_mb,
                all_responses_ok=(rec1.status == "OK" and not missing_resps),
                missing_or_failed_responses=tuple(missing_resps),
                error_message=rec1.failure_reason if rec1.status != "OK" else "",
            )
            if not probe_res.all_responses_ok:
                advisories.append(
                    PretestAdvisory(
                        "error",
                        "probe_failed",
                        f"Timed probe evaluation failed or missed responses ({missing_resps}): {probe_res.error_message}",
                    )
                )
        finally:
            tmp_probe_ctx.cleanup()

    # 7. Resource projections
    startup_s = cold_s if is_measured else 0.0
    eff_min_waves = math.ceil(budget.min_evals / eff_workers)
    eff_exp_waves = math.ceil(budget.expected_evals / eff_workers)
    eff_max_waves = math.ceil(budget.max_evals / eff_workers)
    t_min = startup_s + max(eff_min_waves - (1 if is_measured else 0), 0) * est_s
    t_exp = startup_s + max(eff_exp_waves - (1 if is_measured else 0), 0) * est_s
    t_max = startup_s + max(eff_max_waves - (1 if is_measured else 0), 0) * est_s
    peak_ram = eff_workers * est_ram_per_worker

    log_mb = max(0.02, 0.002 * budget.expected_evals)
    if policy == "minimal":
        est_disk = log_mb
    elif policy == "pareto_only":
        est_pareto = min(max(5, int(round(math.sqrt(budget.expected_evals)))), budget.expected_evals)
        est_disk = log_mb + est_pareto * est_disk_full_mb
    else:
        est_disk = log_mb + budget.expected_evals * est_disk_full_mb

    if ram_avail_mb is not None and peak_ram > 0.85 * ram_avail_mb:
        advisories.append(
            PretestAdvisory(
                "warning",
                "ram_risk",
                f"Projected peak RAM ({peak_ram:.0f} MB) exceeds 85% of available RAM ({ram_avail_mb:.0f} MB).",
            )
        )
    if est_disk > 0.80 * disk_free_mb:
        advisories.append(
            PretestAdvisory(
                "warning",
                "disk_risk",
                f"Projected disk footprint ({est_disk:.1f} MB) exceeds 80% of free disk ({disk_free_mb:.0f} MB). Consider artifact_policy='minimal' or 'pareto_only'.",
            )
        )

    has_error = any(a.severity == "error" for a in advisories)
    if not has_error and not any(a.severity == "warning" for a in advisories):
        advisories.append(
            PretestAdvisory("ok", "all_clear", "Pre-test passed with no compatibility, geometry, or resource warnings.")
        )

    resources = ResourceEstimate(
        n_workers=eff_workers,
        cpu_cores=cpu_cores,
        ram_total_mb=ram_total_mb,
        ram_available_mb=ram_avail_mb,
        disk_free_mb=disk_free_mb,
        artifact_policy=policy,
        estimated_per_eval_s=est_s,
        estimated_wall_time_min_s=t_min,
        estimated_wall_time_expected_s=t_exp,
        estimated_wall_time_max_s=t_max,
        estimated_peak_ram_mb=peak_ram,
        estimated_disk_mb=est_disk,
        is_measured=is_measured,
    )

    report = PretestReport(
        study_name=spec.name,
        method=eff_method,
        engine=eff_engine,
        ready=not has_error,
        profile=profile,
        budget=budget,
        compatibility=compat,
        boundary_checks=tuple(boundary_checks),
        resources=resources,
        probe=probe_res,
        advisories=tuple(advisories),
        dakota_available=dak_ok,
        dakota_wsl_available=wsl_ok,
    )

    if save_report_path is not None:
        dst = Path(save_report_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(report.to_dict(), indent=2, allow_nan=False), encoding="utf-8")

    return report
