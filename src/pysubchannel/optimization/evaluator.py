from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from pysubchannel.backends.numba_cpu import NumbaCPUBackend
from pysubchannel.core.state import FluidTable2D, SubchannelState
from pysubchannel.optimization.case_spec import OptimizationCaseSpec
from pysubchannel.optimization.metrics_registry import (
    extract_all_metrics,
    resolve_responses,
)
from pysubchannel.optimization.parameterizer import apply_variables_to_simulation_dict
from pysubchannel.performance.metrics import PerformanceReport, evaluate_performance


@dataclass(frozen=True)
class EvaluationRecord:
    """Structured record of a single evaluation (success or FAIL)."""

    eval_id: str
    status: str  # "OK" or "FAIL"
    failure_reason: str
    variables: dict[str, Any]
    responses: dict[str, float] | None
    metrics: dict[str, float]
    all_constraints_satisfied: bool
    wall_time_s: float


def _copy_warm_state(src: SubchannelState, dst: SubchannelState) -> None:
    dst.pressure[:, :] = src.pressure
    dst.enthalpy[:, :] = src.enthalpy
    dst.mass_flow[:, :] = src.mass_flow
    dst.density[:, :] = src.density
    dst.temperature[:, :] = src.temperature
    dst.cross_flow[:, :] = src.cross_flow


def _suppress_outputs_for_sim(sim: Any) -> Any:
    """Return a copy of `SimulationInput` with VTK/CSV/JSON exports disabled for fast evals."""
    quiet_out = replace(
        sim.outputs,
        summary_json=False,
        outlet_csv=False,
        axial_csv=False,
        vtk=False,
        vtk_pvd=False,
        timeseries_csv=False,
    )
    return replace(sim, outputs=quiet_out)


def _sanitize_var_value(v: Any) -> Any:
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, bool):
        return bool(v)
    if isinstance(v, (int, float, str)):
        return v
    return str(v)


def _load_reference_doc(spec: OptimizationCaseSpec) -> tuple[dict[str, Any], Path | None]:
    base_dir = Path(spec.reference_base_dir).resolve() if spec.reference_base_dir else None
    if spec.reference_yaml is not None:
        raw = yaml.safe_load(spec.reference_yaml)
        if not isinstance(raw, Mapping):
            raise ValueError("Invalid reference_yaml: expected a root mapping.")
        return dict(raw), base_dir
    if spec.reference_case is not None:
        rpath = Path(spec.reference_case).resolve()
        if base_dir is None:
            base_dir = rpath.parent
        raw = yaml.safe_load(rpath.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"Invalid reference_case YAML at '{rpath}'.")
        return dict(raw), base_dir
    if isinstance(spec.base_config, Mapping) and "geometry" in spec.base_config:
        return dict(spec.base_config), base_dir
    raise ValueError("Universal evaluator requires reference_yaml, reference_case, or geometry base_config.")


def _check_all_constraints(
    spec: OptimizationCaseSpec,
    design_constraints_ok: bool,
    flat_metrics: Mapping[str, float],
) -> bool:
    ok = bool(design_constraints_ok)
    for c in spec.constraints:
        if c.expression:
            from pysubchannel.optimization.safe_expr import evaluate_safe_expression

            try:
                val = evaluate_safe_expression(c.expression, flat_metrics)
            except Exception:
                return False
        else:
            raw = flat_metrics.get(c.metric)
            if raw is None or not math.isfinite(float(raw)):
                return False
            val = float(raw)
        if c.lower_bound is not None and val < c.lower_bound - 1e-12:
            ok = False
        if c.upper_bound is not None and val > c.upper_bound + 1e-12:
            ok = False
    return ok


class DakotaEvaluator:
    """Universal fast evaluator for Dakota campaigns over `SimulationInput` and multiphysics coupling."""

    def __init__(
        self,
        spec: OptimizationCaseSpec,
        *,
        fluid: FluidTable2D | None = None,
        transform_target_responses: bool = False,
    ) -> None:
        self.spec = spec
        self.transform_target_responses = transform_target_responses
        self._fluid_override = fluid
        self._fluid_cache_key: tuple[Any, ...] | None = None
        self.fluid: FluidTable2D | None = fluid
        self._ref_doc, self._ref_base_dir = _load_reference_doc(spec)
        self._backend = NumbaCPUBackend()
        self._last_shape: tuple[int, int, int] | None = None
        self._last_state: SubchannelState | None = None

    # -------------------- UNIVERSAL SIMULATIONINPUT PATH --------------------

    def _get_cached_fluid_for_sim(self, sim: Any) -> FluidTable2D | None:
        if self._fluid_override is not None:
            p_out = float(sim.operating.pressure_out)
            if self._fluid_override.p_min - 1.0 <= p_out <= self._fluid_override.p_max + 1.0:
                return self._fluid_override
            return None
        fl = sim.fluid
        p_out = float(sim.operating.pressure_out)
        fkey = (fl.source, fl.cache_path, fl.p_min, fl.p_max, fl.h_min, fl.h_max, fl.n_p, fl.n_h, fl.constant_properties)
        if (
            self.fluid is not None
            and self._fluid_cache_key == fkey
            and self.fluid.p_min - 1.0 <= p_out <= self.fluid.p_max + 1.0
        ):
            return self.fluid
        from pysubchannel.io.runner import _build_fluid_table

        tbl, _ = _build_fluid_table(sim)
        self.fluid = tbl
        self._fluid_cache_key = fkey
        return tbl

    def _evaluate_universal(
        self,
        vars_clean: dict[str, Any],
        *,
        eval_id: str,
        response_labels: Sequence[str] | None,
        eval_dir: Path | None,
        force_export_artifacts: bool,
        t0: float,
    ) -> EvaluationRecord:
        from pysubchannel.io.input_file import SimulationInput
        from pysubchannel.io.runner import (
            build_simulation,
            export_standard_outputs,
        )
        from pysubchannel.io.transient_runner import TransientRunner

        assert self._ref_doc is not None
        patched_doc = apply_variables_to_simulation_dict(
            self._ref_doc,
            self.spec.variables,
            vars_clean,
            base_dir=self._ref_base_dir,
        )
        sim = SimulationInput.from_dict(patched_doc, base_dir=self._ref_base_dir)
        policy = self.spec.execution.artifact_policy
        export_now = force_export_artifacts or (policy == "all")
        if not export_now:
            sim = _suppress_outputs_for_sim(sim)

        coupling_mode = (sim.coupling.mode.strip().lower() if sim.coupling is not None else "none")
        is_transient = bool(sim.transient is not None and sim.transient.enabled)

        # ---- Dispatch 1: Standalone TH (bundle / core / psbt, steady & transient) ----
        if coupling_mode == "none":
            cached_fluid = self._get_cached_fluid_for_sim(sim)
            if is_transient:
                built = build_simulation(sim, fluid_table=cached_fluid)
                assert built.schedule_bundle is not None
                assert built.m_in_base is not None and built.h_in_base is not None and built.q_ch_base is not None
                try:
                    trans_res = TransientRunner.run(
                        built.session,
                        built.schedule_bundle,
                        m_in_base=built.m_in_base,
                        h_in_base=built.h_in_base,
                        p_out_base=built.p_out_base,
                        q_ch_base=built.q_ch_base,
                        q_rod_base=built.q_rod_base,
                        fuel_spec=built.fuel_spec,
                        core_model=built.core_model,
                        n_rods_vtk=built.n_rods_vtk,
                        pitch_vtk=built.pitch_vtk,
                        wall_distance_vtk=built.wall_distance_vtk,
                        guide_tube_diameter_vtk=built.guide_tube_diameter_vtk,
                        output_dir=eval_dir if (export_now and eval_dir is not None) else None,
                        prefix=sim.case.name,
                        write_timeseries_csv=bool(export_now and sim.outputs.timeseries_csv),
                        write_vtk_pvd=bool(export_now and sim.outputs.vtk_pvd),
                        vtk_binary=sim.outputs.vtk_binary,
                        vtk_fuel_rods=sim.outputs.vtk_fuel_rods,
                    )
                finally:
                    if built.schedule_bundle.power_3d_schedule is not None:
                        built.schedule_bundle.power_3d_schedule.close()
                rep = evaluate_performance(
                    built.session.geom,
                    built.session.state,
                    built.session.fuel_state,
                    built.session.last_metrics,
                    limits=built.limits,
                    wall_time_s=time.perf_counter() - t0,
                )
                assy_sums_tr: tuple[Any, ...] = (
                    tuple(built.core_model.summarize_by_assembly(built.session.state, built.session.fuel_state))
                    if built.core_model is not None
                    else ()
                )
                flat_metrics = extract_all_metrics(
                    report=rep,
                    transient_result=trans_res,
                    assembly_summaries=assy_sums_tr,
                )
                conv_ok = bool(trans_res.converged_all)
                if not conv_ok:
                    return EvaluationRecord(
                        eval_id=eval_id,
                        status="FAIL",
                        failure_reason="Transient evaluation did not converge on all steps.",
                        variables=vars_clean,
                        responses=None,
                        metrics=flat_metrics,
                        all_constraints_satisfied=False,
                        wall_time_s=time.perf_counter() - t0,
                    )
                resp_out = resolve_responses(
                    self.spec,
                    flat_metrics,
                    requested_labels=response_labels,
                    transform_target=self.transform_target_responses,
                )
                all_ok = _check_all_constraints(self.spec, rep.all_constraints_satisfied, flat_metrics)
                return EvaluationRecord(
                    eval_id=eval_id,
                    status="OK",
                    failure_reason="",
                    variables=vars_clean,
                    responses=resp_out,
                    metrics=flat_metrics,
                    all_constraints_satisfied=all_ok,
                    wall_time_s=time.perf_counter() - t0,
                )

            # Steady-state TH with warm-start retry
            def _run_steady(use_warm: bool) -> tuple[Any, PerformanceReport, tuple[Any, ...]]:
                t_s = time.perf_counter()
                built = build_simulation(sim, fluid_table=cached_fluid)
                sess = built.session
                shape_key = (sess.geom.n_z, sess.geom.n_ch, sess.geom.n_gap)
                if use_warm and self._last_shape == shape_key and self._last_state is not None:
                    m_in_bc = sess.state.mass_flow[0, :].copy()
                    h_in_bc = sess.state.enthalpy[0, :].copy()
                    p_out_bc = sess.state.pressure[-1, :].copy()
                    _copy_warm_state(self._last_state, sess.state)
                    sess.state.mass_flow[0, :] = m_in_bc
                    sess.state.enthalpy[0, :] = h_in_bc
                    sess.state.pressure[-1, :] = p_out_bc
                s_metrics = sess.solve()
                wall_s = time.perf_counter() - t_s
                rep = evaluate_performance(
                    sess.geom,
                    sess.state,
                    sess.fuel_state,
                    s_metrics,
                    limits=built.limits,
                    tol_pressure=max(sim.solver.tol_pressure * 10.0, 1e-5),
                    tol_enthalpy=max(sim.solver.tol_enthalpy * 10.0, 1e-5),
                    wall_time_s=wall_s,
                )
                assy_sums: tuple[Any, ...] = ()
                if built.core_model is not None:
                    assy_sums = tuple(built.core_model.summarize_by_assembly(sess.state, sess.fuel_state))
                if export_now and eval_dir is not None:
                    eval_dir.mkdir(parents=True, exist_ok=True)
                    export_standard_outputs(
                        eval_dir,
                        prefix=sim.case.name,
                        geom=sess.geom,
                        state=sess.state,
                        fuel_spec=built.fuel_spec,
                        fuel_state=sess.fuel_state,
                        core_model=built.core_model,
                        assembly_summaries=assy_sums,
                        n_rods_vtk=built.n_rods_vtk,
                        pitch_vtk=built.pitch_vtk,
                        wall_distance_vtk=built.wall_distance_vtk,
                        guide_tube_diameter_vtk=built.guide_tube_diameter_vtk,
                        write_vtk=True,
                    )
                return built, rep, assy_sums

            use_warm = bool(self.spec.warm_start and self._last_state is not None)
            built, rep, assy_sums = _run_steady(use_warm)
            if use_warm and not rep.converged:
                built, rep, assy_sums = _run_steady(False)

            flat_metrics = extract_all_metrics(report=rep, assembly_summaries=assy_sums)
            if not rep.converged:
                reason = (
                    f"Did not converge (res_P={rep.res_pressure:.2e}, "
                    f"res_H={rep.res_enthalpy:.2e}, "
                    f"err_m={rep.mass_balance_error:.2e}, "
                    f"err_E={rep.energy_balance_error:.2e})"
                )
                return EvaluationRecord(
                    eval_id=eval_id,
                    status="FAIL",
                    failure_reason=reason,
                    variables=vars_clean,
                    responses=None,
                    metrics=flat_metrics,
                    all_constraints_satisfied=False,
                    wall_time_s=time.perf_counter() - t0,
                )

            if self.spec.warm_start:
                sess = built.session
                self._last_shape = (sess.geom.n_z, sess.geom.n_ch, sess.geom.n_gap)
                self._last_state = sess.state

            resp_out = resolve_responses(
                self.spec,
                flat_metrics,
                requested_labels=response_labels,
                transform_target=self.transform_target_responses,
            )
            all_ok = _check_all_constraints(self.spec, rep.all_constraints_satisfied, flat_metrics)
            return EvaluationRecord(
                eval_id=eval_id,
                status="OK",
                failure_reason="",
                variables=vars_clean,
                responses=resp_out,
                metrics=flat_metrics,
                all_constraints_satisfied=all_ok,
                wall_time_s=time.perf_counter() - t0,
            )

        # ---- Dispatch 2: OpenMC single-file coupling (bundle & core & depletion) ----
        if coupling_mode == "openmc":
            from pysubchannel.coupling.openmc.runner import run_openmc_workflow

            tmp_ctx = (
                tempfile.TemporaryDirectory(prefix=f"pysubchannel_dak_omc_{eval_id}_")
                if (eval_dir is None or not export_now)
                else None
            )
            run_dir = Path(eval_dir) if (export_now and eval_dir is not None) else Path(tmp_ctx.name)  # type: ignore[union-attr]
            try:
                omc_res = run_openmc_workflow(
                    sim,
                    run_immediately=True,
                    output_dir=str(run_dir),
                )
                # Read TH KPIs directly from `omc_res.summary["performance"]` or JSON files
                extra_th: dict[str, Any] = {}
                if isinstance(omc_res.summary, Mapping) and isinstance(omc_res.summary.get("performance"), Mapping):
                    extra_th.update(omc_res.summary["performance"])
                for sname in ("summary.json", "coupling_summary.json"):
                    sum_file = run_dir / sname
                    if sum_file.is_file():
                        sdata = json.loads(sum_file.read_text(encoding="utf-8"))
                        if isinstance(sdata.get("performance"), Mapping):
                            for pk, pv in sdata["performance"].items():
                                extra_th.setdefault(pk, pv)
                flat_metrics = extract_all_metrics(openmc_result=omc_res, extra_metrics=extra_th)
                if not omc_res.converged and omc_res.status != "completed":
                    return EvaluationRecord(
                        eval_id=eval_id,
                        status="FAIL",
                        failure_reason=omc_res.message or "OpenMC coupling did not complete.",
                        variables=vars_clean,
                        responses=None,
                        metrics=flat_metrics,
                        all_constraints_satisfied=False,
                        wall_time_s=time.perf_counter() - t0,
                    )
                resp_out = resolve_responses(
                    self.spec,
                    flat_metrics,
                    requested_labels=response_labels,
                    transform_target=self.transform_target_responses,
                )
                design_ok = bool(extra_th.get("all_constraints_satisfied", True))
                all_ok = _check_all_constraints(self.spec, design_ok, flat_metrics)
                return EvaluationRecord(
                    eval_id=eval_id,
                    status="OK",
                    failure_reason="",
                    variables=vars_clean,
                    responses=resp_out,
                    metrics=flat_metrics,
                    all_constraints_satisfied=all_ok,
                    wall_time_s=time.perf_counter() - t0,
                )
            finally:
                if tmp_ctx is not None:
                    tmp_ctx.cleanup()

        # ---- Dispatch 3: FMI 2.0 CS co-simulation ----
        if coupling_mode == "fmi":
            from pysubchannel.coupling.fmi import (
                FMICoSimMaster,
                PySubchannelFMUSlave,
                SimplePrimaryLoopModel,
            )

            cached_fluid = self._get_cached_fluid_for_sim(sim)
            built = build_simulation(sim, fluid_table=cached_fluid)
            cp = sim.coupling
            assert cp is not None
            slave = PySubchannelFMUSlave(
                built.session,
                inlet_bc_type=cp.fmi_inlet_bc_type,
                model_name=cp.fmi_model_name,
            )
            loop = SimplePrimaryLoopModel(
                mass_flow_nom=float(np.sum(built.session.state.mass_flow[0, :])),
                h_cold_leg_nom=float(np.mean(built.session.state.enthalpy[0, :])),
                pressure_out_nom=float(sim.operating.pressure_out),
            )
            master = FMICoSimMaster(
                slave,
                loop,
                implicit=cp.fmi_implicit_coupling,
            )
            t_end = float(sim.transient.t_end) if (sim.transient and sim.transient.enabled) else (3.0 * float(cp.fmi_step_size))
            fmi_res = master.run(t_start=0.0, t_end=t_end, dt=float(cp.fmi_step_size))
            rep = evaluate_performance(
                built.session.geom,
                built.session.state,
                built.session.fuel_state,
                {},
                limits=built.limits,
                wall_time_s=time.perf_counter() - t0,
            )
            extra_fmi: dict[str, Any] = {
                "coupling.iterations": float(len(fmi_res.steps)) if hasattr(fmi_res, "steps") else 1.0,
                "coupling.final_residual": float(getattr(fmi_res, "max_residual", 0.0) or 0.0),
            }
            flat_metrics = extract_all_metrics(report=rep, extra_metrics=extra_fmi)
            resp_out = resolve_responses(
                self.spec,
                flat_metrics,
                requested_labels=response_labels,
                transform_target=self.transform_target_responses,
            )
            all_ok = _check_all_constraints(self.spec, rep.all_constraints_satisfied, flat_metrics)
            return EvaluationRecord(
                eval_id=eval_id,
                status="OK",
                failure_reason="",
                variables=vars_clean,
                responses=resp_out,
                metrics=flat_metrics,
                all_constraints_satisfied=all_ok,
                wall_time_s=time.perf_counter() - t0,
            )

        # ---- Dispatch 4: preCICE / Serpent / 4-way (external launcher or built-in surrogate) ----
        if coupling_mode in ("precice", "serpent", "four_way"):
            launcher = self.spec.execution.external_launcher
            if launcher:
                tmp_ctx = (
                    tempfile.TemporaryDirectory(prefix=f"pysubchannel_dak_ext_{eval_id}_")
                    if (eval_dir is None or not export_now)
                    else None
                )
                run_dir = Path(eval_dir) if (export_now and eval_dir is not None) else Path(tmp_ctx.name)  # type: ignore[union-attr]
                run_dir.mkdir(parents=True, exist_ok=True)
                try:
                    case_yaml = run_dir / "case.yaml"
                    metrics_json = run_dir / "metrics.json"
                    sim.to_yaml(case_yaml)
                    cmd = launcher.format(
                        eval_dir=str(run_dir),
                        case_yaml=str(case_yaml),
                        metrics_json=str(metrics_json),
                        eval_id=str(eval_id),
                    )
                    proc = subprocess.run(
                        cmd,
                        shell=True,
                        cwd=str(run_dir),
                        capture_output=True,
                        text=True,
                        timeout=self.spec.execution.timeout_s,
                    )
                    if proc.returncode != 0:
                        raise RuntimeError(
                            f"External launcher exited with code {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}"
                        )
                    extra_ext: dict[str, Any] = {}
                    for cand in (metrics_json, run_dir / "coupling_summary.json", run_dir / "summary.json"):
                        if cand.is_file():
                            loaded = json.loads(cand.read_text(encoding="utf-8"))
                            if isinstance(loaded, Mapping):
                                extra_ext.update(loaded)
                                if isinstance(loaded.get("performance"), Mapping):
                                    extra_ext.update(loaded["performance"])
                    if not extra_ext:
                        raise RuntimeError("External launcher produced no metrics.json / summary.json.")
                    flat_metrics = extract_all_metrics(extra_metrics=extra_ext)
                    resp_out = resolve_responses(
                        self.spec,
                        flat_metrics,
                        requested_labels=response_labels,
                        transform_target=self.transform_target_responses,
                    )
                    design_ok = bool(extra_ext.get("all_constraints_satisfied", True))
                    all_ok = _check_all_constraints(self.spec, design_ok, flat_metrics)
                    return EvaluationRecord(
                        eval_id=eval_id,
                        status="OK",
                        failure_reason="",
                        variables=vars_clean,
                        responses=resp_out,
                        metrics=flat_metrics,
                        all_constraints_satisfied=all_ok,
                        wall_time_s=time.perf_counter() - t0,
                    )
                finally:
                    if tmp_ctx is not None:
                        tmp_ctx.cleanup()

            # Built-in surrogate fallback for in-memory testing & demos
            from pysubchannel.coupling.common.orchestrator import (
                Multiphysics4WayConfig,
                Multiphysics4WayOrchestrator,
            )
            from pysubchannel.coupling.openmc import SurrogateNeutronicsDriver

            cached_fluid = self._get_cached_fluid_for_sim(sim)
            built = build_simulation(sim, fluid_table=cached_fluid)
            tot_p = float(np.sum(built.session.state.linear_power * built.session.geom.dz[:, None]))
            driver = SurrogateNeutronicsDriver(
                n_axial=built.session.geom.n_z,
                n_lateral=built.session.geom.n_ch,
            )
            orch = Multiphysics4WayOrchestrator(
                built.session,
                driver,
                Multiphysics4WayConfig(total_power_w=max(tot_p, 1.0), max_outer_iterations=5),
            )
            c_res = orch.run()
            rep = evaluate_performance(
                built.session.geom,
                built.session.state,
                built.session.fuel_state,
                c_res.metrics,
                limits=built.limits,
                wall_time_s=time.perf_counter() - t0,
            )
            flat_metrics = extract_all_metrics(report=rep, coupling_result=c_res)
            resp_out = resolve_responses(
                self.spec,
                flat_metrics,
                requested_labels=response_labels,
                transform_target=self.transform_target_responses,
            )
            all_ok = _check_all_constraints(self.spec, rep.all_constraints_satisfied, flat_metrics)
            return EvaluationRecord(
                eval_id=eval_id,
                status="OK",
                failure_reason="",
                variables=vars_clean,
                responses=resp_out,
                metrics=flat_metrics,
                all_constraints_satisfied=all_ok,
                wall_time_s=time.perf_counter() - t0,
            )

        raise ValueError(f"Unsupported coupling mode in Dakota evaluator: '{coupling_mode}'.")

    # -------------------- PUBLIC API --------------------

    def evaluate(
        self,
        variables: Mapping[str, Any],
        *,
        eval_id: str = "1",
        response_labels: Sequence[str] | None = None,
        eval_dir: Path | None = None,
        force_export_artifacts: bool = False,
        log_record: bool = True,
    ) -> EvaluationRecord:
        """Run a complete evaluation, returning `status='FAIL'` on any error."""
        t0 = time.perf_counter()
        vars_clean = {str(k): _sanitize_var_value(v) for k, v in variables.items()}

        try:
            rec = self._evaluate_universal(
                vars_clean,
                eval_id=str(eval_id),
                response_labels=response_labels,
                eval_dir=eval_dir,
                force_export_artifacts=force_export_artifacts,
                t0=t0,
            )
            if log_record:
                self._append_logs(rec)
            return rec
        except Exception as exc:
            rec = EvaluationRecord(
                eval_id=str(eval_id),
                status="FAIL",
                failure_reason=str(exc),
                variables=vars_clean,
                responses=None,
                metrics={},
                all_constraints_satisfied=False,
                wall_time_s=time.perf_counter() - t0,
            )
            if log_record:
                self._append_logs(rec)
            return rec

    def evaluate_batch(
        self,
        batch_vars: Sequence[Mapping[str, Any]],
        *,
        eval_ids: Sequence[str] | None = None,
        response_labels_per_eval: Sequence[Sequence[str] | None] | None = None,
    ) -> list[EvaluationRecord]:
        """Evaluate a sequential batch reusing FluidTable2D, Numba JIT, and warm-start."""
        out: list[EvaluationRecord] = []
        for idx, vars_map in enumerate(batch_vars):
            eid = str(eval_ids[idx]) if eval_ids is not None else str(idx + 1)
            rlabels = (
                response_labels_per_eval[idx] if response_labels_per_eval is not None else None
            )
            out.append(self.evaluate(vars_map, eval_id=eid, response_labels=rlabels))
        return out

    def export_pareto_artifacts(
        self,
        front_records: Sequence[EvaluationRecord],
        out_dir: str | Path,
    ) -> list[Path]:
        """Re-evaluate Pareto designs with full artifact + ParaView VTK export."""
        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)
        exported: list[Path] = []
        for rec in front_records:
            ed = root / f"eval_{rec.eval_id}"
            if ed.exists():
                shutil.rmtree(ed, ignore_errors=True)
            ed.mkdir(parents=True, exist_ok=True)
            self.evaluate(
                rec.variables,
                eval_id=rec.eval_id,
                eval_dir=ed,
                force_export_artifacts=True,
                log_record=False,
            )
            exported.append(ed)
        return exported

    def _append_logs(self, rec: EvaluationRecord) -> None:
        if self.spec.log_jsonl:
            jpath = Path(self.spec.log_jsonl)
            jpath.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "eval_id": rec.eval_id,
                "status": rec.status,
                "failure_reason": rec.failure_reason,
                "all_constraints_satisfied": rec.all_constraints_satisfied,
                "wall_time_s": round(rec.wall_time_s, 6),
                "variables": rec.variables,
                "responses": rec.responses,
                "metrics": rec.metrics,
            }
            with jpath.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, allow_nan=False) + "\n")

        if self.spec.log_csv:
            cpath = Path(self.spec.log_csv)
            cpath.parent.mkdir(parents=True, exist_ok=True)
            var_cols = [v.name for v in self.spec.variables] or sorted(rec.variables.keys())
            resp_cols = [r.name for r in self.spec.responses]
            header = [
                "eval_id",
                "status",
                "all_constraints_satisfied",
                "wall_time_s",
                *var_cols,
                *resp_cols,
                "failure_reason",
            ]
            write_header = not cpath.exists() or cpath.stat().st_size == 0
            row: dict[str, Any] = {
                "eval_id": rec.eval_id,
                "status": rec.status,
                "all_constraints_satisfied": int(rec.all_constraints_satisfied),
                "wall_time_s": round(rec.wall_time_s, 6),
                "failure_reason": rec.failure_reason,
            }
            for vc in var_cols:
                row[vc] = rec.variables.get(vc, "")
            for rc in resp_cols:
                row[rc] = "" if rec.responses is None else rec.responses.get(rc, "")
            with cpath.open("a", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=header)
                if write_header:
                    writer.writeheader()
                writer.writerow(row)
