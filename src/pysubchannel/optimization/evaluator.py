from __future__ import annotations

import csv
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from pysubchannel.backends.base import SolverConfig
from pysubchannel.backends.numba_cpu import NumbaCPUBackend
from pysubchannel.core.builders import (
    PWRAssembly,
    get_standard_guide_tube_positions,
)
from pysubchannel.core.fuel import FuelRodSpec
from pysubchannel.core.grids import SpacerGridSpec, get_standard_spacer_grid_bank
from pysubchannel.core.properties import (
    build_analytic_pwr_table,
    build_or_load_iapws_table,
    enthalpy_from_pt,
)
from pysubchannel.core.state import FluidTable2D, SubchannelState
from pysubchannel.optimization.case_spec import (
    OptimizationCaseSpec,
    apply_variables_to_config,
)
from pysubchannel.performance.metrics import (
    DesignLimits,
    PerformanceReport,
    evaluate_performance,
)
from pysubchannel.session import SubchannelSession


@dataclass(frozen=True)
class EvaluationRecord:
    """Registro estruturado de uma avaliação individual (sucesso ou FAIL)."""

    eval_id: str
    status: str  # "OK" ou "FAIL"
    failure_reason: str
    variables: dict[str, float]
    responses: dict[str, float] | None
    metrics: dict[str, float]
    all_constraints_satisfied: bool
    wall_time_s: float


def _load_or_build_fluid_from_cfg(fluid_cfg: Mapping[str, Any]) -> FluidTable2D:
    source = str(fluid_cfg.get("source", "auto")).strip().lower()
    cache_raw = fluid_cfg.get("cache_path", None)
    cache_path = Path(str(cache_raw)) if cache_raw not in (None, "") else None

    if cache_path is not None and cache_path.exists():
        return FluidTable2D.load_npz(cache_path)

    if source in ("iapws", "auto"):
        try:
            if cache_path is not None:
                return build_or_load_iapws_table(cache_path)
            from pysubchannel.core.properties import build_iapws_table

            return build_iapws_table()
        except ImportError:
            if source == "iapws":
                raise

    table = build_analytic_pwr_table()
    if cache_path is not None:
        table.save_npz(cache_path)
    return table


def _build_spacer_grids_from_cfg(
    sg_cfg: Mapping[str, Any],
    height: float,
) -> tuple[SpacerGridSpec, ...]:
    raw_items = sg_cfg.get("items", None)
    loss_model = str(sg_cfg.get("loss_model", "direct"))
    vane_pattern = str(sg_cfg.get("vane_pattern", "checkerboard_swirl"))

    if isinstance(raw_items, Sequence) and not isinstance(raw_items, (str, bytes)) and len(raw_items) > 0:
        grids = [SpacerGridSpec(**dict(item)) for item in raw_items]
    else:
        preset = str(sg_cfg.get("preset", "none")).strip().lower()
        grids = list(
            get_standard_spacer_grid_bank(
                preset,
                height=height,
                loss_model=loss_model,
                vane_pattern=vane_pattern,
            )
        )

    overrides = sg_cfg.get("_overrides", [])
    if overrides and grids:
        for selector, field_name, val in overrides:
            sel = str(selector).strip().lower()
            for idx, g in enumerate(grids):
                match = (
                    sel == "*"
                    or (sel.isdigit() and int(sel) == idx)
                    or sel == g.grid_type.strip().lower()
                )
                if match:
                    if not hasattr(g, field_name):
                        raise ValueError(
                            f"Campo de grade desconhecido em override: '{field_name}'."
                        )
                    grids[idx] = replace(g, **{field_name: val})

    return tuple(grids)


def _copy_warm_state(src: SubchannelState, dst: SubchannelState) -> None:
    dst.pressure[:, :] = src.pressure
    dst.enthalpy[:, :] = src.enthalpy
    dst.mass_flow[:, :] = src.mass_flow
    dst.density[:, :] = src.density
    dst.temperature[:, :] = src.temperature
    dst.cross_flow[:, :] = src.cross_flow


class DakotaEvaluator:
    """Avaliador rápido de campanhas Dakota com cache `.npz`, warm-start e FAIL seguro."""

    def __init__(
        self,
        spec: OptimizationCaseSpec,
        *,
        fluid: FluidTable2D | None = None,
    ) -> None:
        self.spec = spec
        self.fluid: FluidTable2D = (
            fluid
            if fluid is not None
            else _load_or_build_fluid_from_cfg(spec.base_config.get("fluid", {}))
        )
        self._backend = NumbaCPUBackend()
        self._last_shape: tuple[int, int, int] | None = None
        self._last_state: SubchannelState | None = None

    def _run_once(
        self,
        cfg: Mapping[str, Any],
        *,
        use_warm: bool,
    ) -> tuple[SubchannelSession, PerformanceReport]:
        t0 = time.perf_counter()
        assy_cfg = cfg["assembly"]
        op_cfg = cfg["operating"]
        sol_cfg = cfg["solver"]
        fuel_cfg = cfg["fuel"]
        lim_cfg = cfg["limits"]
        sg_cfg = cfg.get("spacer_grids", {})

        n_rods = int(assy_cfg["n_rods"])
        pitch = float(assy_cfg["pitch"])
        rod_d = float(assy_cfg["rod_diameter"])
        height = float(assy_cfg["height"])
        n_z = int(assy_cfg["n_z"])
        bc = str(assy_cfg.get("boundary_condition", "symmetry")).strip().lower()
        wd_raw = assy_cfg.get("wall_distance", None)
        wall_dist = None if (wd_raw is None or bc == "symmetry") else float(wd_raw)

        gt_arr = str(assy_cfg.get("guide_tube_arrangement", "none")).strip().lower()
        if gt_arr == "custom":
            gt_pos = tuple((int(p[0]), int(p[1])) for p in assy_cfg.get("guide_tube_positions", []))
        else:
            gt_pos = get_standard_guide_tube_positions(gt_arr, n_rods=n_rods)
        gt_d_raw = assy_cfg.get("guide_tube_diameter", None)
        gt_d = None if gt_d_raw is None else float(gt_d_raw)

        spacer_grids = _build_spacer_grids_from_cfg(sg_cfg, height=height)
        assy = PWRAssembly(
            n_rods=n_rods,
            pitch=pitch,
            rod_diameter=rod_d,
            height=height,
            n_z=n_z,
            wall_distance=wall_dist,
            boundary_condition=bc,
            guide_tube_positions=gt_pos,
            guide_tube_diameter=gt_d,
            spacer_grids=spacer_grids,
            decay_superposition=str(assy_cfg.get("decay_superposition", "max")),
        )

        fuel_spec: FuelRodSpec | None = None
        if bool(fuel_cfg.get("enabled", True)):
            scale = rod_d / 9.50e-3
            fuel_spec = FuelRodSpec(
                r_fuel=4.095e-3 * scale,
                r_clad_inner=4.180e-3 * scale,
                r_clad_outer=0.5 * rod_d,
                h_gap=float(fuel_cfg.get("h_gap", 10000.0)),
                n_fuel_rings=int(fuel_cfg.get("n_fuel_rings", 8)),
                n_clad_rings=int(fuel_cfg.get("n_clad_rings", 3)),
            )

        solver_config = SolverConfig(
            max_outer_iter=int(sol_cfg.get("max_outer_iter", 250)),
            tol_pressure=float(sol_cfg.get("tol_pressure", 1e-7)),
            tol_enthalpy=float(sol_cfg.get("tol_enthalpy", 1e-7)),
            relax_axial_flow=float(sol_cfg.get("relax_axial_flow", 0.6)),
            relax_crossflow=float(sol_cfg.get("relax_crossflow", 0.4)),
            relax_pressure=float(sol_cfg.get("relax_pressure", 0.4)),
            beta_mixing=float(sol_cfg.get("beta_mixing", 0.01)),
            k_lateral=float(sol_cfg.get("k_lateral", 0.5)),
            f_turb_momentum=float(sol_cfg.get("f_turb_momentum", 0.5)),
            two_phase=bool(sol_cfg.get("two_phase", True)),
            void_model=str(sol_cfg.get("void_model", "chexal_lellouche")),
            subcooled_boiling=bool(sol_cfg.get("subcooled_boiling", True)),
            subcooled_boiling_model=str(sol_cfg.get("subcooled_boiling_model", "bowring")),
            two_phase_mixing_model=str(sol_cfg.get("two_phase_mixing_model", "beus")),
            beus_theta_m=float(sol_cfg.get("beus_theta_m", 5.0)),
            void_drift_model=str(sol_cfg.get("void_drift_model", "none")),
            void_drift_km=float(sol_cfg.get("void_drift_km", 1.4)),
            chf_model=str(sol_cfg.get("chf_model", "epri")),
            epri_cold_wall=bool(sol_cfg.get("epri_cold_wall", False)),
            epri_grid_factor=bool(sol_cfg.get("epri_grid_factor", False)),
            vane_crossflow_mode=str(sol_cfg.get("vane_crossflow_mode", "momentum")),
        )

        session = SubchannelSession.from_assembly(
            assy,
            self.fluid,
            backend=self._backend,
            config=solver_config,
            fuel_spec=fuel_spec,
        )

        # Se grade legado central foi especificada sem SpacerGridSpec
        k_mid = float(sg_cfg.get("k_grid_mid", 0.0))
        if str(sg_cfg.get("preset", "none")).strip().lower() == "legacy_mid" and k_mid > 0.0:
            session.geom.k_grid[session.geom.n_z // 2, :] = k_mid

        shape_key = (session.geom.n_z, session.geom.n_ch, session.geom.n_gap)
        if use_warm and self._last_shape == shape_key and self._last_state is not None:
            _copy_warm_state(self._last_state, session.state)

        p_out = float(op_cfg["pressure_out"])
        g_flux = float(op_cfg["mass_flux"])
        t_in = float(op_cfg["t_inlet_k"])
        h_in = enthalpy_from_pt(self.fluid, p_out, t_in)

        m_in = g_flux * session.geom.area
        h_in_arr = np.full(session.geom.n_ch, h_in, dtype=np.float64)
        session.set_inlet_bc(m_in, h_in_arr, p_out)

        q_rod = assy.build_rod_power(
            float(op_cfg["q_rod_avg"]),
            z_nodes=session.geom.z_nodes,
            axial_profile=str(op_cfg.get("axial_profile", "sine")),
            radial_profile=str(op_cfg.get("radial_profile", "uniform")),
            radial_peaking_factor=float(op_cfg.get("radial_peaking_factor", 1.30)),
            custom_power_map=op_cfg.get("radial_power_map", None),
            hot_rod_factor=float(op_cfg.get("hot_rod_factor", 1.0)),
        )
        session.set_linear_power(q_rod)

        solver_metrics = session.solve()
        wall_s = time.perf_counter() - t0

        limits = DesignLimits(
            dnbr_min=float(lim_cfg.get("dnbr_min", 1.30)),
            t_fuel_centerline_max_k=float(lim_cfg.get("t_fuel_centerline_max_k", 2800.0)),
            t_clad_outer_max_k=float(lim_cfg.get("t_clad_outer_max_k", 650.0)),
            delta_p_max_pa=float(lim_cfg.get("delta_p_max_pa", 300.0e3)),
            max_void_limit=float(lim_cfg.get("max_void_limit", 0.70)),
            max_velocity_m_s=float(lim_cfg.get("max_velocity_m_s", 8.0)),
        )
        report = evaluate_performance(
            session.geom,
            session.state,
            session.fuel_state,
            solver_metrics,
            limits=limits,
            tol_pressure=max(solver_config.tol_pressure * 10.0, 1e-5),
            tol_enthalpy=max(solver_config.tol_enthalpy * 10.0, 1e-5),
            wall_time_s=wall_s,
        )
        return session, report

    def evaluate(
        self,
        variables: Mapping[str, float],
        *,
        eval_id: str = "1",
        response_labels: Sequence[str] | None = None,
    ) -> EvaluationRecord:
        """Executa uma avaliação completa, retornando `status='FAIL'` em qualquer erro."""
        t0 = time.perf_counter()
        vars_clean = {k: float(v) for k, v in variables.items()}

        try:
            cfg = apply_variables_to_config(
                self.spec.base_config,
                self.spec.variables,
                vars_clean,
            )
            use_warm = bool(self.spec.warm_start and self._last_state is not None)
            session, report = self._run_once(cfg, use_warm=use_warm)

            # Se warm-start falhou em convergir, tenta partida a frio antes de declarar FAIL
            if use_warm and not report.converged:
                session, report = self._run_once(cfg, use_warm=False)

            if not report.converged:
                reason = (
                    f"Não convergiu (res_P={report.res_pressure:.2e}, "
                    f"res_H={report.res_enthalpy:.2e}, "
                    f"err_m={report.mass_balance_error:.2e}, "
                    f"err_E={report.energy_balance_error:.2e})"
                )
                rec = EvaluationRecord(
                    eval_id=str(eval_id),
                    status="FAIL",
                    failure_reason=reason,
                    variables=vars_clean,
                    responses=None,
                    metrics=report.to_flat_dict(),
                    all_constraints_satisfied=False,
                    wall_time_s=time.perf_counter() - t0,
                )
                self._append_logs(rec)
                return rec

            if self.spec.warm_start:
                self._last_shape = (session.geom.n_z, session.geom.n_ch, session.geom.n_gap)
                self._last_state = session.state

            flat_metrics = report.to_flat_dict()
            resp_by_name = {r.name: r for r in self.spec.responses}
            requested = (
                list(response_labels)
                if response_labels
                else [r.name for r in self.spec.responses]
            )
            resp_out: dict[str, float] = {}
            for key in requested:
                metric_name = resp_by_name[key].metric if key in resp_by_name else key
                if metric_name not in flat_metrics:
                    raise KeyError(f"Métrica desconhecida solicitada: '{metric_name}'.")
                val = float(flat_metrics[metric_name])
                if not math.isfinite(val):
                    raise ValueError(f"Resposta não finita para '{key}': {val}.")
                resp_out[key] = val

            rec = EvaluationRecord(
                eval_id=str(eval_id),
                status="OK",
                failure_reason="",
                variables=vars_clean,
                responses=resp_out,
                metrics=flat_metrics,
                all_constraints_satisfied=report.all_constraints_satisfied,
                wall_time_s=time.perf_counter() - t0,
            )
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
            self._append_logs(rec)
            return rec

    def evaluate_batch(
        self,
        batch_vars: Sequence[Mapping[str, float]],
        *,
        eval_ids: Sequence[str] | None = None,
        response_labels_per_eval: Sequence[Sequence[str] | None] | None = None,
    ) -> list[EvaluationRecord]:
        """Avalia um lote sequencial reaproveitando FluidTable2D, JIT Numba e warm-start."""
        out: list[EvaluationRecord] = []
        for idx, vars_map in enumerate(batch_vars):
            eid = str(eval_ids[idx]) if eval_ids is not None else str(idx + 1)
            rlabels = (
                response_labels_per_eval[idx] if response_labels_per_eval is not None else None
            )
            out.append(self.evaluate(vars_map, eval_id=eid, response_labels=rlabels))
        return out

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
