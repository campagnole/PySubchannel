"""Executor de simulações transientes a partir de cronogramas (Anel 3)."""

from __future__ import annotations

import csv
import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysubchannel.backends.base import SimulationCancelledError
from pysubchannel.core.core_map import AssemblySummary, CoreModel
from pysubchannel.core.fuel import FuelRodSpec
from pysubchannel.io.schedules import PowerField3DSchedule, TimeSchedule
from pysubchannel.io.vtk_export import (
    export_core_vtu,
    export_fuel_rods_vtu,
    export_pvd_collection,
    export_subchannels_vtu,
)
from pysubchannel.session import SessionCheckpoint, SubchannelSession


@dataclass(frozen=True)
class TransientScheduleBundle:
    """Conjunto de cronogramas em SI pronto para o `TransientRunner`."""

    t_start: float = 0.0
    t_end: float = 10.0
    dt: float = 0.25
    init_checkpoint: str | Path | None = None
    allow_axial_interpolation: bool = True
    reset_time: bool = False
    power_schedule: TimeSchedule | None = None
    power_factor_schedule: TimeSchedule | None = None
    power_3d_schedule: PowerField3DSchedule | None = None
    mass_flow_schedule: TimeSchedule | None = None
    mass_flow_factor_schedule: TimeSchedule | None = None
    t_inlet_schedule: TimeSchedule | None = None
    h_inlet_schedule: TimeSchedule | None = None
    pressure_out_schedule: TimeSchedule | None = None
    rho_ext_schedule: TimeSchedule | None = None
    spider_position_schedule: TimeSchedule | None = None
    vtk_interval: float | None = None
    checkpoint_interval: float | None = None


@dataclass(frozen=True)
class TransientSnapshot:
    """Quadro leve decimado de um instante transiente (para playback na GUI sem estourar RAM)."""

    t_s: float
    step: int
    kpis: dict[str, float]
    outlet_temp_k: list[float]
    outlet_void: list[float]
    hot_z_m: list[float]
    hot_temp_k: list[float]
    hot_void: list[float]
    hot_dnbr: list[float | None]
    assembly_summaries: tuple[AssemblySummary, ...] = ()
    is_summary_only: bool = False
    fields_cell: dict[str, Any] | None = None
    fields_node: dict[str, Any] | None = None
    fuel_frame: dict[str, Any] | None = None


@dataclass(frozen=True)
class TransientRunResult:
    """Resultado completo de uma simulação transiente."""

    times: tuple[float, ...]
    records: tuple[dict[str, float], ...]
    snapshots: tuple[TransientSnapshot, ...]
    min_dnbr_overall: float
    t_min_dnbr: float
    max_t_clad_overall_k: float
    max_t_fuel_overall_k: float
    max_mass_balance_error: float
    max_energy_balance_error: float
    converged_all: bool
    wall_time_s: float
    exported_files: dict[str, Path] = field(default_factory=dict)
    failure_reason: str = ""

    def to_summary_dict(self) -> dict[str, Any]:
        dnbr_val = (
            float(self.min_dnbr_overall)
            if (math.isfinite(self.min_dnbr_overall) and self.min_dnbr_overall < 1.0e6)
            else None
        )
        return {
            "n_steps": max(0, len(self.times) - 1),
            "t_start_s": float(self.times[0]) if self.times else 0.0,
            "t_end_s": float(self.times[-1]) if self.times else 0.0,
            "min_dnbr_overall": dnbr_val,
            "t_min_dnbr_s": float(self.t_min_dnbr),
            "max_t_clad_overall_k": float(self.max_t_clad_overall_k),
            "max_t_fuel_overall_k": float(self.max_t_fuel_overall_k),
            "max_mass_balance_error": float(self.max_mass_balance_error),
            "max_energy_balance_error": float(self.max_energy_balance_error),
            "converged_all": bool(self.converged_all),
            "failure_reason": self.failure_reason,
            "n_snapshots": len(self.snapshots),
            "wall_time_s": float(self.wall_time_s),
        }


def _safe_float(val: float, *, cap_inf: float | None = None) -> float:
    if math.isfinite(val):
        return float(val)
    if cap_inf is not None:
        return cap_inf
    return 0.0


def _extract_kpis(
    session: SubchannelSession,
    metrics: Mapping[str, float],
    *,
    p_tot_base: float = 0.0,
) -> dict[str, float]:
    st = session.state
    finite_dnbr = st.dnbr[np.isfinite(st.dnbr) & (st.dnbr < 1.0e6)]
    min_dnbr = float(np.min(finite_dnbr)) if finite_dnbr.size > 0 else float("inf")
    t_out_max = float(np.max(st.temperature[-1, :]))
    alpha_max = float(np.max(st.void_fraction))
    dp_core = float(np.mean(st.pressure_drop_total[-1, :]))
    p_wall = float(np.sum(st.linear_power * session.geom.dz[:, None]))

    if session.fuel_state is not None:
        fs = session.fuel_state
        if fs.is_guide_tube is not None and bool(np.any(~fs.is_guide_tube)):
            cols = ~fs.is_guide_tube
            max_tc = float(np.max(fs.t_clad_outer[:, cols]))
            max_tf = float(np.max(fs.t_fuel_centerline[:, cols]))
        else:
            max_tc = float(np.max(fs.t_clad_outer))
            max_tf = float(np.max(fs.t_fuel_centerline))
    else:
        max_tc = t_out_max
        max_tf = t_out_max

    kpis: dict[str, float] = {
        "t_s": float(session.time),
        "min_dnbr": min_dnbr,
        "max_t_clad_k": max_tc,
        "max_t_fuel_k": max_tf,
        "max_t_out_k": t_out_max,
        "delta_p_pa": dp_core,
        "alpha_max": alpha_max,
        "power_wall_w": p_wall,
        "power_total_w": float(metrics.get("power_total_w", p_wall)),
        "power_imm_w": float(metrics.get("power_imm_w", p_wall)),
        "power_decay_w": float(metrics.get("power_decay_w", 0.0)),
        "power_rel": float(
            metrics["power_rel"]
            if "power_rel" in metrics
            else (float(metrics.get("power_total_w", p_wall)) / max(p_tot_base, 1.0e-30))
        ),
        "reactivity_pcm": float(metrics.get("reactivity_total", 0.0)) * 1.0e5,
        "mass_flow_total_kg_s": float(np.sum(st.mass_flow[0, :])),
        "pressure_out_pa": float(np.mean(st.pressure[-1, :])),
        "mass_balance_error": float(metrics.get("mass_balance_error", 0.0)),
        "energy_balance_error": float(metrics.get("energy_balance_error", 0.0)),
        "substeps": float(metrics.get("substeps", 1.0)),
        "converged": float(metrics.get("converged", 1.0)),
    }
    return kpis


def _capture_full_frame_data(
    session: SubchannelSession,
    fuel_spec: FuelRodSpec | None,
    n_rods: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """Serializa campos 2D/axiais/radiais de um snapshot transiente no mesmo formato da GUI."""
    st = session.state
    geom = session.geom
    fstate = session.fuel_state
    n_z = geom.n_z
    n_ch = geom.n_ch

    def _mid(arr: np.ndarray) -> np.ndarray:
        return 0.5 * (arr[:-1, :] + arr[1:, :])

    def _clean_dnbr(val: float) -> float | None:
        if not math.isfinite(val) or val >= 1.0e6:
            return None
        return round(val, 4)

    g_node = st.mass_flow / geom.area[None, :]
    g_cell = _mid(g_node)
    dnbr_cell = [
        [_clean_dnbr(float(st.dnbr[n, ch])) for ch in range(n_ch)] for n in range(n_z)
    ]

    fields_cell: dict[str, Any] = {
        "temperature_K": np.round(_mid(st.temperature), 3).tolist(),
        "pressure_MPa": np.round(_mid(st.pressure) * 1e-6, 5).tolist(),
        "pressure_drop_kPa": np.round(_mid(st.pressure_drop_total) * 1e-3, 4).tolist(),
        "pressure_drop_local_kPa": np.round(st.pressure_drop_local * 1e-3, 4).tolist(),
        "pressure_drop_friction_kPa": np.round(
            _mid(st.pressure_drop_friction) * 1e-3, 4
        ).tolist(),
        "loss_coeff_local": np.round(st.loss_coeff_local, 4).tolist(),
        "loss_coeff_cum": np.round(_mid(st.loss_coeff_cum), 4).tolist(),
        "k_grid_eff": np.round(st.k_grid_eff, 4).tolist(),
        "enthalpy_kJ_kg": np.round(_mid(st.enthalpy) * 1e-3, 3).tolist(),
        "density_kg_m3": np.round(_mid(st.density), 3).tolist(),
        "mass_flux_kg_m2s": np.round(g_cell, 2).tolist(),
        "axial_velocity_m_s": np.round(_mid(st.axial_velocity), 4).tolist(),
        "void_fraction": np.round(_mid(st.void_fraction), 5).tolist(),
        "quality_eq": np.round(_mid(st.quality_eq), 5).tolist(),
        "quality_flow": np.round(_mid(st.quality_flow), 5).tolist(),
        "linear_power_kW_m": np.round(st.linear_power * 1e-3, 3).tolist(),
        "f_delta_h": np.round(st.f_delta_h[1:, :], 4).tolist(),
        "f_q": np.round(st.f_q, 4).tolist(),
        "htc_grid_mult": np.round(geom.htc_grid_mult, 4).tolist(),
        "f_chf_grid": np.round(st.f_chf_grid, 4).tolist(),
        "dnbr": dnbr_cell,
    }
    if fstate is not None:
        fields_cell["t_clad_outer_K"] = np.round(st.t_clad_outer, 2).tolist()
        fields_cell["t_fuel_doppler_K"] = np.round(st.t_fuel_avg, 2).tolist()

    fields_node: dict[str, Any] = {
        "temperature_K": np.round(st.temperature, 3).tolist(),
        "pressure_MPa": np.round(st.pressure * 1e-6, 5).tolist(),
        "pressure_drop_kPa": np.round(st.pressure_drop_total * 1e-3, 4).tolist(),
        "pressure_drop_friction_kPa": np.round(
            st.pressure_drop_friction * 1e-3, 4
        ).tolist(),
        "loss_coeff_cum": np.round(st.loss_coeff_cum, 4).tolist(),
        "enthalpy_kJ_kg": np.round(st.enthalpy * 1e-3, 3).tolist(),
        "density_kg_m3": np.round(st.density, 3).tolist(),
        "mass_flux_kg_m2s": np.round(g_node, 2).tolist(),
        "axial_velocity_m_s": np.round(st.axial_velocity, 4).tolist(),
        "void_fraction": np.round(st.void_fraction, 5).tolist(),
        "quality_eq": np.round(st.quality_eq, 5).tolist(),
        "quality_flow": np.round(st.quality_flow, 5).tolist(),
        "f_delta_h": np.round(st.f_delta_h, 4).tolist(),
    }

    fuel_frame: dict[str, Any] | None = None
    if fuel_spec is not None and fstate is not None and n_rods >= 1:
        n_side = n_rods + 1
        t_bulk_rod = np.empty((n_z, n_rods * n_rods), dtype=np.float64)
        t_mid_ch = _mid(st.temperature)
        for ry in range(n_rods):
            for rx in range(n_rods):
                r_id = ry * n_rods + rx
                chs = [
                    ry * n_side + rx,
                    ry * n_side + (rx + 1),
                    (ry + 1) * n_side + rx,
                    (ry + 1) * n_side + (rx + 1),
                ]
                t_bulk_rod[:, r_id] = np.mean(t_mid_ch[:, chs], axis=1)

        max_cl_per_rod = np.max(fstate.t_fuel_centerline, axis=0)
        if fstate.is_guide_tube is not None and not np.all(fstate.is_guide_tube):
            masked_cl = np.where(fstate.is_guide_tube, -np.inf, max_cl_per_rod)
            hot_rod = int(np.argmax(masked_cl))
        else:
            hot_rod = int(np.argmax(max_cl_per_rod))

        fuel_frame = {
            "hot_rod": hot_rod,
            "t_radial_K": np.round(fstate.t_radial, 2).tolist(),
            "t_fuel_centerline_K": np.round(fstate.t_fuel_centerline, 2).tolist(),
            "t_fuel_surface_K": np.round(fstate.t_fuel_surface, 2).tolist(),
            "t_fuel_avg_K": np.round(fstate.t_fuel_avg, 2).tolist(),
            "t_fuel_doppler_K": np.round(fstate.t_fuel_doppler, 2).tolist(),
            "t_clad_inner_K": np.round(fstate.t_clad_inner, 2).tolist(),
            "t_clad_outer_K": np.round(fstate.t_clad_outer, 2).tolist(),
            "t_bulk_K": np.round(t_bulk_rod, 2).tolist(),
            "htc_W_m2K": np.round(fstate.htc, 1).tolist(),
            "linear_power_kW_m": np.round(fstate.linear_power * 1e-3, 3).tolist(),
        }

    return fields_cell, fields_node, fuel_frame


def _capture_snapshot(
    session: SubchannelSession,
    core_model: CoreModel | None,
    step: int,
    kpis: dict[str, float],
    *,
    capture_full_fields: bool = False,
    fuel_spec: FuelRodSpec | None = None,
    n_rods_vtk: int = 0,
) -> TransientSnapshot:
    st = session.state
    geom = session.geom
    hot_ch = int(np.argmax(st.enthalpy[-1, :]))
    summary_only = bool(core_model is not None and geom.n_ch > 500)
    dnbr_col: list[float | None] = []
    for n in range(geom.n_z + 1):
        val = float(st.dnbr[min(n, geom.n_z - 1), hot_ch])
        dnbr_col.append(round(val, 5) if (math.isfinite(val) and val < 1.0e6) else None)

    summaries = (
        tuple(core_model.summarize_by_assembly(st, session.fuel_state))
        if core_model is not None
        else ()
    )
    if summary_only:
        out_t = [round(float(s.t_out_max_k), 4) for s in summaries]
        out_a = [round(float(s.max_void), 6) for s in summaries]
    else:
        out_t = [round(float(v), 4) for v in st.temperature[-1, :]]
        out_a = [round(float(v), 6) for v in st.void_fraction[-1, :]]

    fields_cell: dict[str, Any] | None = None
    fields_node: dict[str, Any] | None = None
    fuel_frame: dict[str, Any] | None = None
    if capture_full_fields and core_model is None and geom.n_z * geom.n_ch <= 8500:
        fields_cell, fields_node, fuel_frame = _capture_full_frame_data(
            session, fuel_spec, n_rods_vtk
        )

    return TransientSnapshot(
        t_s=float(session.time),
        step=int(step),
        kpis=dict(kpis),
        outlet_temp_k=out_t,
        outlet_void=out_a,
        hot_z_m=[round(float(z), 5) for z in geom.z_nodes],
        hot_temp_k=[round(float(v), 4) for v in st.temperature[:, hot_ch]],
        hot_void=[round(float(v), 6) for v in st.void_fraction[:, hot_ch]],
        hot_dnbr=dnbr_col,
        assembly_summaries=summaries,
        is_summary_only=summary_only,
        fields_cell=fields_cell,
        fields_node=fields_node,
        fuel_frame=fuel_frame,
    )


def _enthalpy_from_t_inlet(session: SubchannelSession, p_out: float, t_in_k: float) -> float:
    from pysubchannel.core.properties import enthalpy_from_pt

    return enthalpy_from_pt(session.fluid, p_out, t_in_k)


class TransientRunner:
    """Executa uma simulação transiente completa usando `SubchannelSession`."""

    @staticmethod
    def run(
        session: SubchannelSession,
        schedule: TransientScheduleBundle,
        *,
        m_in_base: NDArray[np.float64],
        h_in_base: NDArray[np.float64],
        p_out_base: float,
        q_ch_base: NDArray[np.float64],
        q_rod_base: NDArray[np.float64] | None = None,
        fuel_spec: FuelRodSpec | None = None,
        core_model: CoreModel | None = None,
        n_rods_vtk: int = 0,
        pitch_vtk: float = 0.0,
        wall_distance_vtk: float | None = None,
        guide_tube_diameter_vtk: float | None = None,
        output_dir: str | Path | None = None,
        prefix: str = "transient",
        write_timeseries_csv: bool = False,
        write_vtk_pvd: bool = False,
        vtk_binary: bool = True,
        vtk_fuel_rods: bool = False,
        max_snapshots: int = 60,
        capture_full_fields: bool = False,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> TransientRunResult:
        t_wall0 = time.perf_counter()
        if schedule.t_end <= schedule.t_start:
            raise ValueError(
                f"t_end ({schedule.t_end}) deve ser > t_start ({schedule.t_start})."
            )
        if schedule.dt <= 0.0 or not math.isfinite(schedule.dt):
            raise ValueError(f"dt deve ser finito e > 0, recebido {schedule.dt}.")

        p_tot_base = float(np.sum(q_ch_base * session.geom.dz[:, None]))
        m_tot_base = float(np.sum(m_in_base))
        m_frac = m_in_base / max(m_tot_base, 1.0e-30)

        def _apply_bcs(t_s: float, *, apply_power_direct: bool) -> None:
            p_cur = (
                schedule.pressure_out_schedule.evaluate(t_s)
                if schedule.pressure_out_schedule is not None
                else float(p_out_base)
            )
            if schedule.mass_flow_schedule is not None:
                m_cur = schedule.mass_flow_schedule.evaluate(t_s) * m_frac
            elif schedule.mass_flow_factor_schedule is not None:
                m_cur = schedule.mass_flow_factor_schedule.evaluate(t_s) * m_in_base
            else:
                m_cur = m_in_base

            h_cur: NDArray[np.float64]
            if schedule.h_inlet_schedule is not None:
                h_cur = np.full(
                    session.geom.n_ch,
                    schedule.h_inlet_schedule.evaluate(t_s),
                    dtype=np.float64,
                )
            elif schedule.t_inlet_schedule is not None:
                h_val = _enthalpy_from_t_inlet(session, p_cur, schedule.t_inlet_schedule.evaluate(t_s))
                h_cur = np.full(session.geom.n_ch, h_val, dtype=np.float64)
            else:
                h_cur = h_in_base

            session.set_inlet_bc(m_cur, h_cur, p_cur)

            if schedule.spider_position_schedule is not None and core_model is not None:
                session.set_spider_insertion(schedule.spider_position_schedule.evaluate(t_s))

            if schedule.rho_ext_schedule is not None:
                session.set_reactivity_external(schedule.rho_ext_schedule.evaluate(t_s))

            has_pke = bool(session.kinetics_spec is not None and session.kinetics_spec.pke.enabled)
            has_dh = bool(
                session.kinetics_spec is not None and session.kinetics_spec.decay_heat.enabled
            )
            if has_dh and not has_pke:
                if schedule.power_factor_schedule is not None:
                    session.set_fission_power_factor(schedule.power_factor_schedule.evaluate(t_s))
                elif schedule.power_schedule is not None and p_tot_base > 0.0:
                    session.set_fission_power_factor(
                        schedule.power_schedule.evaluate(t_s) / p_tot_base
                    )
            elif apply_power_direct and not has_pke:
                if schedule.power_3d_schedule is not None:
                    q_3d = schedule.power_3d_schedule.evaluate(t_s)
                    session.set_linear_power(q_3d)
                elif schedule.power_factor_schedule is not None:
                    pf = schedule.power_factor_schedule.evaluate(t_s)
                    if q_rod_base is not None:
                        if core_model is not None:
                            session.set_core_power(pf * q_ch_base, pf * q_rod_base)
                        else:
                            session.set_linear_power(pf * q_rod_base)
                    else:
                        session.set_linear_power(pf * q_ch_base)
                elif schedule.power_schedule is not None and p_tot_base > 0.0:
                    pf = schedule.power_schedule.evaluate(t_s) / p_tot_base
                    if q_rod_base is not None:
                        if core_model is not None:
                            session.set_core_power(pf * q_ch_base, pf * q_rod_base)
                        else:
                            session.set_linear_power(pf * q_rod_base)
                    else:
                        session.set_linear_power(pf * q_ch_base)

        # Inicialização explícita em t_start (ou continuação de checkpoint / pasta *_RES)
        if schedule.init_checkpoint is not None:
            from pysubchannel.io.result_store import resolve_checkpoint_path

            ckpt_file = resolve_checkpoint_path(schedule.init_checkpoint)
            cp_init = SessionCheckpoint.load_npz(ckpt_file)
            if q_rod_base is not None:
                if core_model is not None:
                    session.set_core_power(q_ch_base, q_rod_base)
                else:
                    session.set_linear_power(q_rod_base)
            else:
                session.set_linear_power(q_ch_base)
            _apply_bcs(schedule.t_start, apply_power_direct=False)
            session.apply_initial_condition(
                cp_init,
                allow_axial_interpolation=schedule.allow_axial_interpolation,
                reset_time=schedule.reset_time,
                for_transient=True,
            )
            if schedule.reset_time:
                session.time = float(schedule.t_start)
            t_cur = float(session.time)
            m0 = dict(session.last_metrics)
        else:
            if q_rod_base is not None:
                if core_model is not None:
                    session.set_core_power(q_ch_base, q_rod_base)
                else:
                    session.set_linear_power(q_rod_base)
            else:
                session.set_linear_power(q_ch_base)
            _apply_bcs(schedule.t_start, apply_power_direct=True)
            m0 = session.solve_monitored(dt=None, cancel_event=cancel_event)
            session.time = float(schedule.t_start)
            t_cur = float(schedule.t_start)

        total_span = float(schedule.t_end - t_cur)
        n_est = max(1, int(math.ceil(total_span / float(schedule.dt))))
        snap_stride = max(1, int(math.ceil((n_est + 1) / max(2, int(max_snapshots)))))

        out_dir = Path(output_dir) if output_dir is not None else None
        exported: dict[str, Path] = {}
        pvd_entries: list[tuple[float, Path]] = []

        if out_dir is not None and (write_timeseries_csv or write_vtk_pvd or schedule.checkpoint_interval):
            out_dir.mkdir(parents=True, exist_ok=True)

        def _write_vtk_frame(frame_idx: int, t_val: float) -> None:
            if out_dir is None or not write_vtk_pvd:
                return
            vtu_name = f"{prefix}_t{frame_idx:04d}.vtu"
            vtu_path = out_dir / vtu_name
            if core_model is not None:
                export_core_vtu(vtu_path, core_model, session.state, binary=vtk_binary)
            else:
                export_subchannels_vtu(
                    vtu_path,
                    session.geom,
                    session.state,
                    max(n_rods_vtk, 1),
                    pitch_vtk if pitch_vtk > 0.0 else 12.6e-3,
                    wall_distance=wall_distance_vtk,
                    binary=vtk_binary,
                )
            pvd_entries.append((float(t_val), vtu_path))
            if (
                vtk_fuel_rods
                and fuel_spec is not None
                and session.fuel_state is not None
                and core_model is None
            ):
                export_fuel_rods_vtu(
                    out_dir / f"{prefix}_rods_t{frame_idx:04d}.vtu",
                    session.geom,
                    fuel_spec,
                    session.fuel_state,
                    max(n_rods_vtk, 1),
                    pitch_vtk if pitch_vtk > 0.0 else 12.6e-3,
                    wall_distance=wall_distance_vtk,
                    guide_tube_mask=session.guide_tube_mask,
                    guide_tube_diameter=guide_tube_diameter_vtk,
                    binary=vtk_binary,
                )

        times: list[float] = [t_cur]
        k0 = _extract_kpis(session, m0, p_tot_base=p_tot_base)
        records: list[dict[str, float]] = [k0]
        snapshots: list[TransientSnapshot] = [
            _capture_snapshot(
                session,
                core_model,
                0,
                k0,
                capture_full_fields=capture_full_fields,
                fuel_spec=fuel_spec,
                n_rods_vtk=n_rods_vtk,
            )
        ]
        vtk_idx = 0
        next_vtk_t = t_cur + float(schedule.vtk_interval) if schedule.vtk_interval else float("inf")
        next_ckpt_t = (
            t_cur + float(schedule.checkpoint_interval) if schedule.checkpoint_interval else float("inf")
        )
        ckpt_idx = 0
        if write_vtk_pvd:
            _write_vtk_frame(vtk_idx, t_cur)
            vtk_idx += 1

        min_dnbr_all = k0["min_dnbr"]
        t_min_dnbr = t_cur
        max_tc_all = k0["max_t_clad_k"]
        max_tf_all = k0["max_t_fuel_k"]
        max_m_err = k0["mass_balance_error"]
        max_e_err = k0["energy_balance_error"]
        converged_all = True
        failure_reason = ""

        step = 0
        while t_cur < float(schedule.t_end) - 1.0e-12 * max(total_span, 1.0):
            if cancel_event is not None and cancel_event.is_set():
                raise SimulationCancelledError(
                    f"Simulação transiente cancelada em t = {t_cur:.3f} s."
                )
            step += 1
            dt_step = min(float(schedule.dt), float(schedule.t_end) - t_cur)
            t_next = t_cur + dt_step

            _apply_bcs(t_next, apply_power_direct=True)
            t_prev = t_cur
            m_step = session.solve_monitored(dt=dt_step, cancel_event=cancel_event)
            t_cur = float(session.time)
            step_failed = bool(m_step.get("converged", 0.0) < 0.5 or t_cur <= t_prev + 1.0e-15)
            if step_failed:
                converged_all = False
                if session.last_failure_reason:
                    failure_reason = session.last_failure_reason
                else:
                    rp_f = float(m_step.get("res_pressure", float("nan")))
                    rh_f = float(m_step.get("res_enthalpy", float("nan")))
                    failure_reason = (
                        f"Passo {step} (t={t_prev:.3f}→{t_next:.3f} s) falhou sem convergir "
                        f"(res_P={rp_f:.2e}, res_H={rh_f:.2e}). Estado revertido para t={t_cur:.3f} s."
                    )

            k_step = _extract_kpis(session, m_step, p_tot_base=p_tot_base)
            times.append(t_cur)
            records.append(k_step)

            if k_step["min_dnbr"] < min_dnbr_all:
                min_dnbr_all = k_step["min_dnbr"]
                t_min_dnbr = t_cur
            max_tc_all = max(max_tc_all, k_step["max_t_clad_k"])
            max_tf_all = max(max_tf_all, k_step["max_t_fuel_k"])
            max_m_err = max(max_m_err, k_step["mass_balance_error"])
            max_e_err = max(max_e_err, k_step["energy_balance_error"])

            is_last = t_cur >= float(schedule.t_end) - 1.0e-12 * max(total_span, 1.0)
            if step % snap_stride == 0 or is_last:
                snapshots.append(
                    _capture_snapshot(
                        session,
                        core_model,
                        step,
                        k_step,
                        capture_full_fields=capture_full_fields,
                        fuel_spec=fuel_spec,
                        n_rods_vtk=n_rods_vtk,
                    )
                )

            write_vtk_now = (
                (t_cur >= next_vtk_t - 1.0e-12 or is_last)
                if schedule.vtk_interval is not None
                else (step % snap_stride == 0 or is_last)
            )
            if write_vtk_pvd and write_vtk_now:
                _write_vtk_frame(vtk_idx, t_cur)
                vtk_idx += 1
                if schedule.vtk_interval:
                    next_vtk_t = t_cur + float(schedule.vtk_interval)

            if out_dir is not None and schedule.checkpoint_interval and (
                t_cur >= next_ckpt_t - 1.0e-12 or is_last
            ):
                ckpt_path = out_dir / f"{prefix}_ckpt_{ckpt_idx:04d}.npz"
                session.save_checkpoint().save_npz(ckpt_path)
                exported[f"checkpoint_{ckpt_idx}"] = ckpt_path
                ckpt_idx += 1
                next_ckpt_t = t_cur + float(schedule.checkpoint_interval)

            if progress_callback is not None:
                progress_callback(
                    {
                        "kind": "transient_step",
                        "step": step,
                        "total_steps": n_est,
                        "t_s": float(t_cur),
                        "t_end_s": float(schedule.t_end),
                        "dt_s": float(dt_step),
                        "converged": not step_failed,
                        "kpis": {
                            k: (_safe_float(v) if k != "min_dnbr" else _safe_float(v, cap_inf=999.0))
                            for k, v in k_step.items()
                        },
                        "elapsed_s": time.perf_counter() - t_wall0,
                    }
                )
            if step_failed:
                break

        if out_dir is not None and write_vtk_pvd and pvd_entries:
            pvd_path = export_pvd_collection(pvd_entries, out_dir / f"{prefix}.pvd")
            exported["vtk_pvd"] = pvd_path

        if out_dir is not None and write_timeseries_csv and records:
            csv_path = out_dir / f"{prefix}_timeseries.csv"
            cols = list(records[0].keys())
            with csv_path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(cols)
                for rec in records:
                    row_out: list[str] = []
                    for c in cols:
                        val = rec[c]
                        if not math.isfinite(val):
                            row_out.append("")
                        else:
                            row_out.append(f"{val:.8g}")
                    writer.writerow(row_out)
            exported["timeseries_csv"] = csv_path

        return TransientRunResult(
            times=tuple(times),
            records=tuple(records),
            snapshots=tuple(snapshots),
            min_dnbr_overall=float(min_dnbr_all),
            t_min_dnbr=float(t_min_dnbr),
            max_t_clad_overall_k=float(max_tc_all),
            max_t_fuel_overall_k=float(max_tf_all),
            max_mass_balance_error=float(max_m_err),
            max_energy_balance_error=float(max_e_err),
            converged_all=bool(converged_all),
            wall_time_s=time.perf_counter() - t_wall0,
            exported_files=exported,
            failure_reason=failure_reason,
        )
