"""Compilation, execution, and result export from ``SimulationInput`` (Ring 3).

Connects the validated declarative model (``input_file.py``) to the Ring 2 SI core
(``PWRAssembly``, ``ReactorCoreBuilder``, ``SubchannelSession``, ``evaluate_performance``)
and to the JSON / CSV / 3D VTK (``.vtu``) exporters.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import socket
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysubchannel import __version__
from pysubchannel.backends.numba_cpu import NumbaCPUBackend
from pysubchannel.backends.parallel import (
    ParallelCommunicator,
    get_active_communicator,
    get_comm_stats,
)
from pysubchannel.backends.partition import build_subdomain_partition
from pysubchannel.benchmarks.psbt import (
    PSBT_B5_RUN_5_1121,
    PSBT_S1_CASES,
    build_psbt_b5_geometry,
    build_psbt_b5_power_type_a,
    build_psbt_single_channel_geometry,
)
from pysubchannel.core.builders import PWRAssembly
from pysubchannel.core.core_map import (
    AssemblySummary,
    CoreAssemblyTypeSpec,
    CoreBypassSpec,
    CoreModel,
    LowerNozzleSpec,
    ReactorCoreBuilder,
    SpiderSpec,
    UpperNozzleSpec,
)
from pysubchannel.core.fuel import FuelRodSpec
from pysubchannel.core.grids import (
    SpacerGridSpec,
    build_uniform_grids,
    get_standard_spacer_grid_bank,
)
from pysubchannel.core.kinetics import DecayHeatSpec, KineticsSpec, PointKineticsSpec
from pysubchannel.core.properties import (
    build_analytic_pwr_table,
    build_iapws_table,
    build_or_load_iapws_table,
    enthalpy_from_pt,
)
from pysubchannel.core.state import FluidTable2D
from pysubchannel.io.input_file import (
    BundleGeometryInput,
    CoreGeometryInput,
    FuelInput,
    SimulationInput,
    SpacerGridsInput,
    TransientInput,
    resolve_core_mask_array,
)
from pysubchannel.io.result_store import (
    _sanitize_json,
    resolve_checkpoint_path,
    resolve_result_dir,
    sanitize_case_stem,
    save_result_bundle,
)
from pysubchannel.io.schedules import PowerField3DSchedule, TimeSchedule
from pysubchannel.io.schema import (
    FLUID_FIELDS,
    OPERATING_COMMON_FIELDS,
    InputIssue,
    InputValidationError,
    format_field_expectation,
)
from pysubchannel.io.transient_runner import (
    TransientRunner,
    TransientRunResult,
    TransientScheduleBundle,
)
from pysubchannel.io.vtk_export import (
    export_core_vtu,
    export_distributed_pvtu,
    export_fuel_rods_vtu,
    export_multiblock_vtm,
    export_subchannels_vtu,
)
from pysubchannel.logging_utils.run_logger import (
    ExecutionTimingSummary,
    ProcessTimingRecord,
)
from pysubchannel.performance.metrics import (
    DesignLimits,
    PerformanceReport,
    evaluate_performance,
)
from pysubchannel.session import SubchannelSession


@dataclass(frozen=True)
class BuiltSimulation:
    """Compiled SI artifacts ready for execution via ``SubchannelSession``."""

    input: SimulationInput
    session: SubchannelSession
    fluid: FluidTable2D
    actual_fluid_source: str
    limits: DesignLimits
    assembly: PWRAssembly | None = None
    core_model: CoreModel | None = None
    fuel_spec: FuelRodSpec | None = None
    benchmark_info: dict[str, Any] | None = None
    t_sat_out_k: float = 0.0
    n_rods_vtk: int = 0
    pitch_vtk: float = 0.0
    wall_distance_vtk: float | None = None
    guide_tube_diameter_vtk: float | None = None
    m_in_base: np.ndarray | None = None
    h_in_base: np.ndarray | None = None
    p_out_base: float = 0.0
    q_ch_base: np.ndarray | None = None
    q_rod_base: np.ndarray | None = None
    kinetics_spec: KineticsSpec | None = None
    schedule_bundle: TransientScheduleBundle | None = None
    initial_condition_checkpoint: Path | None = None
    initial_condition_allow_axial_interp: bool = True
    initial_condition_reset_time: bool = False


@dataclass(frozen=True)
class SimulationRunResult:
    """Complete result of a simulation launched from a single input file."""

    input: SimulationInput
    session: SubchannelSession
    report: PerformanceReport
    metrics: dict[str, float]
    actual_fluid_source: str
    wall_time_s: float
    core_model: CoreModel | None = None
    assembly_summaries: tuple[AssemblySummary, ...] = ()
    benchmark_comparison: dict[str, Any] | None = None
    exported_files: dict[str, Path] = field(default_factory=dict)
    transient: TransientRunResult | None = None
    timing_summary: ExecutionTimingSummary | None = None

    def summary_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable dict with KPIs, margins, conservation, and metadata."""
        geom = self.session.geom
        payload: dict[str, Any] = {
            "pysubchannel_version": __version__,
            "case": {
                "name": self.input.case.name,
                "description": self.input.case.description,
                "mode": self.input.mode,
                "source_file": str(self.input.source_path) if self.input.source_path else None,
            },
            "mesh": {
                "n_z": geom.n_z,
                "n_ch": geom.n_ch,
                "n_gap": geom.n_gap,
                "n_unknowns": geom.n_z * geom.n_ch,
                "height_m": float(geom.z_nodes[-1] - geom.z_nodes[0]),
                "fluid_source": self.actual_fluid_source,
            },
            "parallel": {
                "mode": self.input.parallel.mode,
                "threads": self.input.parallel.effective_num_threads(
                    active_mpi_ranks=self.session.comm.size
                ),
                "threading_layer": self.input.parallel.threading_layer,
                "mpi_ranks": self.session.comm.size,
                "mpi_rank": self.session.comm.rank,
                "mpi_backend": self.session.comm.backend_name,
                "partitioner": self.input.parallel.mpi.partitioner,
                "vtk_distributed": bool(self.input.parallel.mpi.vtk_distributed),
            },
            "performance": _sanitize_json(asdict(self.report)),
            "solver_metrics": {k: _sanitize_json(float(v)) for k, v in self.metrics.items()},
            "exported_files": {k: str(v) for k, v in self.exported_files.items()},
        }
        if self.timing_summary is not None:
            payload["timing"] = _sanitize_json(self.timing_summary.to_dict())
        if self.transient is not None:
            payload["transient"] = _sanitize_json(self.transient.to_summary_dict())
        if self.benchmark_comparison is not None:
            payload["benchmark"] = dict(self.benchmark_comparison)
        if self.assembly_summaries:
            payload["assemblies"] = [asdict(s) for s in self.assembly_summaries]
        if self.core_model is not None:
            type_counts: dict[str, int] = {}
            for slot in self.core_model.assembly_slots:
                type_counts[slot.assembly_type] = type_counts.get(slot.assembly_type, 0) + 1
            payload["core_heterogeneity"] = {
                "is_heterogeneous": self.core_model.is_heterogeneous,
                "assembly_type_counts": type_counts,
            }
        return payload

    def format_report(self) -> str:
        """Formats a readable technical summary for terminal display."""
        r = self.report
        geom = self.session.geom
        conv_str = "YES" if r.converged else "NO"
        lim_str = "OK (all satisfied)" if r.all_constraints_satisfied else "ALERT (limit violated)"
        dnbr_str = f"{r.min_dnbr:.3f}" if (math.isfinite(r.min_dnbr) and r.min_dnbr < 1.0e5) else "N/A (no critical flux)"
        iter_s = (
            self.timing_summary.iterative_solve_time_s
            if self.timing_summary is not None
            else float(self.metrics.get("iterative_solve_time_s", 0.0))
        )

        lines = [
            "=" * 76,
            f"PySubchannel v{__version__} — Simulation Summary: {self.input.case.name}",
            "=" * 76,
            f"  Mode / Fluid   : {self.input.mode} | {self.actual_fluid_source.upper()}",
            f"  Mesh           : {geom.n_ch} subchannels | {geom.n_gap} gaps | {geom.n_z} axial volumes ({geom.n_z * geom.n_ch:,} unknowns)",
            f"  Convergence    : {conv_str} ({r.iterations} iters, wall={self.wall_time_s:.3f} s, iter={iter_s:.3f} s) | res_P={r.res_pressure:.2e} | res_H={r.res_enthalpy:.2e}",
            f"  Conservation   : mass={r.mass_balance_error:.2e} | energy={r.energy_balance_error:.2e}",
            f"  Total power    : {r.total_power_w * 1e-6:.3f} MW ({r.total_power_w * 1e-3:.2f} kW)",
            f"  T_cool,max(out): {r.max_t_coolant_out_k:.2f} K ({r.max_t_coolant_out_k - 273.15:.2f} °C)",
            f"  Max void α     : {r.max_void_fraction:.4f} | Max vel.: {r.max_velocity_m_s:.3f} m/s",
            f"  Core ΔP        : {r.delta_p_core_pa * 1e-3:.2f} kPa (friction: {r.delta_p_friction_pa * 1e-3:.2f} kPa) | K_tot={r.k_loss_total_avg:.2f}",
            f"  Min DNBR       : {dnbr_str} | F_ΔH={r.f_delta_h:.3f} | F_Q={r.f_q:.3f}",
        ]
        if self.transient is not None:
            ts = self.transient.to_summary_dict()
            d_min_t = (
                f"{ts['min_dnbr_overall']:.3f} @ {ts['t_min_dnbr_s']:.2f} s"
                if ts["min_dnbr_overall"] is not None
                else "N/A"
            )
            lines.append(
                f"  Transient      : {ts['n_steps']} steps [{ts['t_start_s']:.2f}, {ts['t_end_s']:.2f}] s "
                f"| conv_all={'YES' if ts['converged_all'] else 'NO'} | DNBR_min={d_min_t} "
                f"| T_clad,max={ts['max_t_clad_overall_k']:.1f} K | T_fuel,max={ts['max_t_fuel_overall_k']:.1f} K"
            )
            lines.append(
                f"  Trans. Cons.   : mass_max={ts['max_mass_balance_error']:.2e} "
                f"| energy_max={ts['max_energy_balance_error']:.2e}"
            )
        if self.session.fuel_state is not None:
            lines.append(
                f"  1D Fuel Rod    : T_UO2,cl,max={r.max_t_fuel_centerline_k:.1f} K "
                f"({r.max_t_fuel_centerline_k - 273.15:.1f} °C) | "
                f"T_clad,max={r.max_t_clad_outer_k:.2f} K ({r.max_t_clad_outer_k - 273.15:.2f} °C)"
            )
        lines.append(f"  Design margins : {lim_str}")

        if self.assembly_summaries:
            hot = max(self.assembly_summaries, key=lambda s: s.t_out_max_k)
            type_tag = f"{hot.assembly_type} | " if (self.core_model is not None and self.core_model.is_heterogeneous) else ""
            lines.append(
                f"  Core ({len(self.assembly_summaries)} assy.): hot=({hot.ay},{hot.ax}) [{type_tag}{hot.fidelity}] "
                f"T_out,max={hot.t_out_max_k:.2f} K | α_max={hot.max_void:.4f} | DNBR={hot.min_dnbr:.3f}"
            )
            if self.core_model is not None and self.core_model.is_heterogeneous:
                counts: dict[str, int] = {}
                for s in self.assembly_summaries:
                    counts[s.assembly_type] = counts.get(s.assembly_type, 0) + 1
                dist_str = ", ".join(f"{k}={v}" for k, v in counts.items())
                lines.append(f"  Core types     : {len(counts)} ({dist_str})")
        if self.benchmark_comparison is not None:
            bc = self.benchmark_comparison
            lines.append(
                f"  PSBT Benchmark : Run {bc['run_id']} at z={bc['z_meas_m']:.3f} m | "
                f"α_sim={bc['alpha_sim']:.4f} vs α_exp={bc['alpha_exp']:.4f} "
                f"(error={bc['abs_error']:+.4f})"
            )
        if self.exported_files:
            lines.append("  Generated files:")
            for label, fpath in self.exported_files.items():
                lines.append(f"    • {label}: {fpath}")
        lines.append("=" * 76)
        return "\n".join(lines)


# ==================== SUBSYSTEM BUILDERS ====================


def _resolve_path(raw: str, base_dir: Path | None) -> Path:
    p = Path(raw)
    if p.is_absolute() or base_dir is None:
        return p
    return (base_dir / p).resolve()


def _build_fluid_table(sim: SimulationInput) -> tuple[FluidTable2D, str]:
    fl = sim.fluid
    p_out = sim.operating.pressure_out
    t_in = sim.operating.t_inlet
    p_lo = p_out
    p_hi = p_out
    t_lo = t_in
    t_hi = t_in
    if sim.transient is not None and sim.transient.enabled:
        if sim.transient.pressure_out:
            p_vals = [v for _, v in sim.transient.pressure_out]
            p_lo = min(p_lo, min(p_vals))
            p_hi = max(p_hi, max(p_vals))
        if sim.transient.t_inlet:
            t_vals = [v for _, v in sim.transient.t_inlet]
            t_lo = min(t_lo, min(t_vals))
            t_hi = max(t_hi, max(t_vals))
    cache_path = _resolve_path(fl.cache_path, sim.base_dir) if fl.cache_path else None

    # Automatically adjust table range when not explicitly specified
    p_min = fl.p_min if fl.p_min is not None else min(12.0e6, max(1.0e6, 0.70 * p_lo))
    p_max = fl.p_max if fl.p_max is not None else max(17.5e6, min(21.5e6, 1.15 * p_hi))
    if p_min >= p_lo:
        p_min = max(0.5e6, 0.85 * p_lo)
    if p_max <= p_hi:
        p_max = min(21.8e6, 1.10 * p_hi)

    h_min = fl.h_min if fl.h_min is not None else (0.30e6 if (p_min < 10.0e6 or t_lo < 515.0) else 1.05e6)
    h_max = fl.h_max if fl.h_max is not None else (2.90e6 if (p_min < 10.0e6 or t_hi > 590.0) else 2.70e6)

    if fl.source == "file":
        if cache_path is None or not cache_path.is_file():
            issue = InputIssue(
                path="fluid.cache_path",
                received=fl.cache_path,
                reason=f"Thermodynamic table `.npz` file not found: '{cache_path}'.",
                summary=FLUID_FIELDS["cache_path"].summary,
                expected_lines=format_field_expectation(FLUID_FIELDS["cache_path"]),
                example=FLUID_FIELDS["cache_path"].example,
            )
            raise InputValidationError([issue], source_name=sim.source_path)
        return FluidTable2D.load_npz(cache_path), "file"

    if cache_path is not None and cache_path.is_file() and fl.source in ("auto", "iapws"):
        return FluidTable2D.load_npz(cache_path), "npz_cache"

    if fl.source in ("iapws", "auto"):
        try:
            coolant_key = getattr(fl, "coolant", "light_water") or "light_water"
            if cache_path is not None:
                tbl = build_or_load_iapws_table(
                    cache_path,
                    p_min=p_min,
                    p_max=p_max,
                    n_p=fl.n_p,
                    h_min=h_min,
                    h_max=h_max,
                    n_h=fl.n_h,
                    coolant=coolant_key,
                )
            else:
                tbl = build_iapws_table(
                    p_min=p_min,
                    p_max=p_max,
                    n_p=fl.n_p,
                    h_min=h_min,
                    h_max=h_max,
                    n_h=fl.n_h,
                    coolant=coolant_key,
                )
            return tbl, ("iapws" if coolant_key == "light_water" else f"coolprop:{coolant_key}")
        except ImportError as exc:
            if fl.source == "iapws":
                issue = InputIssue(
                    path="fluid.source",
                    received="iapws",
                    reason=(
                        "CoolProp is not installed in this environment to generate IAPWS-IF97 properties. "
                        "Install with `pip install -e '.[thermo]'`, provide a `cache_path` `.npz`, "
                        "or set `fluid.source` to `auto` or `analytic`."
                    ),
                    summary=FLUID_FIELDS["source"].summary,
                    expected_lines=format_field_expectation(FLUID_FIELDS["source"]),
                    example="source: auto",
                )
                raise InputValidationError([issue], source_name=sim.source_path) from exc

    tbl = build_analytic_pwr_table(
        p_min=p_min,
        p_max=p_max,
        n_p=fl.n_p,
        h_min=h_min,
        h_max=h_max,
        n_h=fl.n_h,
        constant_properties=fl.constant_properties,
    )
    if cache_path is not None and not fl.constant_properties:
        tbl.save_npz(cache_path)
    return tbl, "analytic"


def _apply_section_grid_overrides(
    grids: tuple[SpacerGridSpec, ...],
    sg: SpacerGridsInput,
    grids_db_path: str | None,
) -> tuple[SpacerGridSpec, ...]:
    """Apply section-level template/geometry/mixing overrides from `SpacerGridsInput` onto grids."""
    if not grids or not sg.has_overrides:
        return grids
    vp_key = sg.vane_pattern.strip().lower()
    out: list[SpacerGridSpec] = []
    for g in grids:
        cur = g
        if sg.template is not None:
            tpl_ovr: dict[str, object] = {"loss_model": sg.loss_model}
            if vp_key == "none":
                tpl_ovr["vane_pattern"] = "none"
                tpl_ovr["vane_angle_deg"] = 0.0
                tpl_ovr["eps_vane"] = 0.0
                tpl_ovr["vane_drag_type"] = "none"
                tpl_ovr["vanes_per_subchannel"] = 0.0
                tpl_ovr["vane_force_strength"] = 0.0
                tpl_ovr["delta_beta_mv"] = 0.0
                tpl_ovr["grid_type"] = "nmv"
            else:
                tpl_ovr["vane_pattern"] = sg.vane_pattern
            cur = SpacerGridSpec.from_template(
                sg.template,
                g.z_center,
                grids_db_path=grids_db_path,
                **tpl_ovr,
            )
        ovr: dict[str, Any] = {}
        if sg.grid_type is not None:
            ovr["grid_type"] = sg.grid_type
            if sg.grid_type.strip().lower() in ("nmv", "simple", "support"):
                ovr["vane_pattern"] = "none"
                ovr["vane_angle_deg"] = 0.0
                ovr["eps_vane"] = 0.0
                ovr["vane_drag_type"] = "none"
                ovr["vanes_per_subchannel"] = 0.0
                ovr["vane_force_strength"] = 0.0
                ovr["delta_beta_mv"] = 0.0
        if sg.k_loss is not None:
            ovr["k_loss"] = float(sg.k_loss)
        if sg.strap_thickness is not None:
            ovr["strap_thickness"] = float(sg.strap_thickness)
        elif sg.eps_strap is not None:
            # Explicit eps_strap without explicit strap_thickness takes precedence over template t_s
            ovr["strap_thickness"] = None
        if sg.strap_height is not None:
            ovr["strap_height"] = float(sg.strap_height)
        if sg.strap_shape is not None:
            ovr["strap_shape"] = sg.strap_shape
        if sg.spring_shape is not None:
            ovr["spring_shape"] = sg.spring_shape
        if sg.dimple_shape is not None:
            ovr["dimple_shape"] = sg.dimple_shape
        if sg.blockage_ratio is not None:
            ovr["blockage_ratio"] = float(sg.blockage_ratio)
        if sg.eps_strap is not None:
            ovr["eps_strap"] = float(sg.eps_strap)
        if sg.eps_spring is not None:
            ovr["eps_spring"] = float(sg.eps_spring)
        if sg.eps_dimple is not None:
            ovr["eps_dimple"] = float(sg.eps_dimple)
        if sg.eps_weld_up is not None:
            ovr["eps_weld_up"] = float(sg.eps_weld_up)
        if sg.eps_weld_down is not None:
            ovr["eps_weld_down"] = float(sg.eps_weld_down)
        if sg.eps_vane is not None:
            ovr["eps_vane"] = float(sg.eps_vane)
        if sg.vane_angle_deg is not None:
            ovr["vane_angle_deg"] = float(sg.vane_angle_deg)
        if sg.vane_blade_area is not None:
            ovr["vane_blade_area"] = float(sg.vane_blade_area)
        if sg.vanes_per_subchannel is not None:
            ovr["vanes_per_subchannel"] = float(sg.vanes_per_subchannel)
        if sg.vane_drag_type is not None:
            ovr["vane_drag_type"] = sg.vane_drag_type
        if sg.chun_oh_form_mode is not None:
            ovr["chun_oh_form_mode"] = sg.chun_oh_form_mode
        if sg.mixing_decay_model is not None:
            ovr["mixing_decay_model"] = sg.mixing_decay_model
        if sg.delta_beta_mv is not None:
            ovr["delta_beta_mv"] = float(sg.delta_beta_mv)
        if sg.decay_length_mix_dh is not None:
            ovr["decay_length_mix_dh"] = float(sg.decay_length_mix_dh)
        if sg.decay_length_vane_dh is not None:
            ovr["decay_length_vane_dh"] = float(sg.decay_length_vane_dh)
        if sg.vane_decay_near_weight is not None:
            ovr["vane_decay_near_weight"] = float(sg.vane_decay_near_weight)
        if sg.decay_length_vane_near_dh is not None:
            ovr["decay_length_vane_near_dh"] = float(sg.decay_length_vane_near_dh)
        if sg.tdc is not None:
            ovr["tdc"] = float(sg.tdc)
        if grids_db_path is not None and cur.grids_db_path != grids_db_path:
            ovr["grids_db_path"] = grids_db_path
        if ovr:
            cur = replace(cur, **ovr)
        out.append(cur)
    return tuple(out)


def _resolve_spacer_grids(
    sg: SpacerGridsInput,
    height: float,
    *,
    base_dir: Path | None = None,
) -> tuple[SpacerGridSpec, ...]:
    grids_db_path = str(_resolve_path(sg.grids_db, base_dir)) if sg.grids_db else None
    if sg.n_grids_explicit and sg.n_grids == 0:
        return ()
    if sg.items:
        return sg.items

    preset_key = sg.preset.strip().lower()
    if preset_key != "none":
        grids = get_standard_spacer_grid_bank(
            preset_key,
            height=height,
            loss_model=sg.loss_model if sg.loss_model_explicit else None,
            vane_pattern=sg.vane_pattern if sg.vane_pattern_explicit else None,
            n_grids=sg.n_grids if sg.n_grids_explicit else None,
            k_loss=sg.k_loss,
            bottom_end_distance=sg.bottom_end_distance,
            top_end_distance=sg.top_end_distance,
            grids_db_path=grids_db_path,
        )
        return _apply_section_grid_overrides(grids, sg, grids_db_path)

    if sg.n_grids <= 0:
        return ()

    # Count-first manual uniform grids (no preset, no explicit items)
    g_type = (sg.grid_type or "mv").strip().lower()
    is_no_vane = g_type in ("nmv", "simple", "support") or (
        sg.vane_pattern_explicit and sg.vane_pattern.strip().lower() == "none"
    )
    default_tpl = sg.template
    if default_tpl is None:
        if g_type == "ifm":
            default_tpl = "ifm_default"
        elif is_no_vane:
            default_tpl = "nmv_default"
        else:
            default_tpl = "uniform_mv_default"

    ovr: dict[str, object] = {
        "grid_type": g_type,
        "loss_model": sg.loss_model,
        "vane_pattern": "none" if is_no_vane else sg.vane_pattern,
    }
    if sg.k_loss is not None:
        ovr["k_loss"] = float(sg.k_loss)
    elif sg.loss_model != "direct":
        ovr["k_loss"] = 0.0

    for attr_name in (
        "strap_thickness",
        "strap_height",
        "strap_shape",
        "spring_shape",
        "dimple_shape",
        "blockage_ratio",
        "eps_strap",
        "eps_spring",
        "eps_dimple",
        "eps_weld_up",
        "eps_weld_down",
        "eps_vane",
        "vane_angle_deg",
        "vane_blade_area",
        "vanes_per_subchannel",
        "vane_drag_type",
        "chun_oh_form_mode",
        "mixing_decay_model",
        "delta_beta_mv",
        "decay_length_mix_dh",
        "decay_length_vane_dh",
        "vane_decay_near_weight",
        "decay_length_vane_near_dh",
        "tdc",
    ):
        val = getattr(sg, attr_name)
        if val is not None:
            ovr[attr_name] = val
    if sg.eps_strap is not None and sg.strap_thickness is None:
        ovr["strap_thickness"] = None

    return build_uniform_grids(
        height,
        sg.n_grids,
        bottom_end_distance=sg.bottom_end_distance,
        top_end_distance=sg.top_end_distance,
        template=default_tpl,
        grids_db_path=grids_db_path,
        **ovr,
    )


def _build_fuel_spec_from_input(
    fu: FuelInput,
    rod_diameter: float,
    *,
    base_dir: Path | None = None,
) -> FuelRodSpec | None:
    if not fu.enabled:
        return None
    mat_db_path = str(_resolve_path(fu.materials_db, base_dir)) if fu.materials_db else None
    is_heater = fu.rod_type.strip().lower() == "heater_tube"
    r_ci_z: tuple[float, ...] | None = None
    if fu.wall_thickness_z is not None:
        rco_ref = 0.5 * rod_diameter if fu.r_clad_outer is None else fu.r_clad_outer
        r_ci_z = tuple(rco_ref - tw for tw in fu.wall_thickness_z)
    if fu.preset is not None:
        overrides: dict[str, object] = {
            "h_gap": fu.h_gap,
            "n_fuel_rings": fu.n_fuel_rings,
            "n_clad_rings": fu.n_clad_rings,
            "constant_k": fu.constant_k,
            "k_fuel_const": fu.k_fuel_const,
            "k_clad_const": fu.k_clad_const,
            "fuel_material": fu.fuel_material,
            "clad_material": fu.clad_material,
            "fuel_porosity": fu.fuel_porosity,
            "rod_type": fu.rod_type,
            "insulator_material": fu.insulator_material,
            "n_insulator_rings": fu.n_insulator_rings,
            "r_inner_insulator": fu.r_inner_insulator,
            "burnup_j_kg": fu.burnup_j_kg,
        }
        if r_ci_z is not None:
            overrides["r_clad_inner_z"] = r_ci_z
        if fu.r_fuel is not None:
            overrides["r_fuel"] = fu.r_fuel
        if fu.r_clad_inner is not None:
            overrides["r_clad_inner"] = fu.r_clad_inner
        if fu.r_clad_outer is not None:
            overrides["r_clad_outer"] = fu.r_clad_outer
        return FuelRodSpec.from_preset(fu.preset, materials_db_path=mat_db_path, **overrides)

    scale = rod_diameter / 9.50e-3
    return FuelRodSpec(
        r_fuel=(4.096e-3 * scale if not is_heater else 4.096e-3 * scale) if fu.r_fuel is None else fu.r_fuel,
        r_clad_inner=4.180e-3 * scale if fu.r_clad_inner is None else fu.r_clad_inner,
        r_clad_outer=0.5 * rod_diameter if fu.r_clad_outer is None else fu.r_clad_outer,
        h_gap=fu.h_gap,
        n_fuel_rings=fu.n_fuel_rings,
        n_clad_rings=fu.n_clad_rings,
        constant_k=fu.constant_k,
        k_fuel_const=fu.k_fuel_const,
        k_clad_const=fu.k_clad_const,
        fuel_material=fu.fuel_material,
        clad_material=fu.clad_material,
        fuel_porosity=fu.fuel_porosity,
        materials_db_path=mat_db_path,
        rod_type=fu.rod_type,
        r_inner_insulator=fu.r_inner_insulator,
        insulator_material=fu.insulator_material,
        n_insulator_rings=fu.n_insulator_rings,
        r_clad_inner_z=r_ci_z,
        burnup_j_kg=fu.burnup_j_kg,
    )


def _pairs_to_schedule(
    pairs: tuple[tuple[float, float], ...] | None,
    interp: str,
) -> TimeSchedule | None:
    if pairs is None:
        return None
    ts = np.asarray([t for t, _ in pairs], dtype=np.float64)
    vs = np.asarray([v for _, v in pairs], dtype=np.float64)
    return TimeSchedule(times=ts, values=vs, interpolation=interp)


def _resolve_ic_checkpoint(sim: SimulationInput) -> tuple[Path | None, bool, bool]:
    """Resolves `initial_condition` (or `transient.init_checkpoint`) to a `checkpoint.npz`."""
    ic = sim.initial_condition
    if ic is not None and ic.enabled and ic.source:
        try:
            ckpt = resolve_checkpoint_path(ic.source, base_dir=sim.base_dir)
        except FileNotFoundError as exc:
            issue = InputIssue(
                path="initial_condition.source",
                received=ic.source,
                reason=str(exc),
                summary="Results folder `*_RES/` or `checkpoint.npz` file for initial condition.",
                expected_lines=(
                    "  • Provide a `*_RES/` directory containing `checkpoint.npz` or a valid `.npz` path.",
                ),
                example="source: ./base_case_RES",
            )
            raise InputValidationError([issue], source_name=sim.source_path) from exc
        return ckpt, bool(ic.allow_axial_interpolation), bool(ic.reset_time)

    if sim.transient is not None and sim.transient.enabled and sim.transient.init_checkpoint:
        try:
            ckpt = resolve_checkpoint_path(sim.transient.init_checkpoint, base_dir=sim.base_dir)
        except FileNotFoundError as exc:
            issue = InputIssue(
                path="transient.init_checkpoint",
                received=sim.transient.init_checkpoint,
                reason=str(exc),
                summary="Results folder `*_RES/` or `checkpoint.npz` file for transient restart.",
                expected_lines=(
                    "  • Provide a `*_RES/` directory containing `checkpoint.npz` or a valid `.npz` path.",
                ),
                example="init_checkpoint: ./steady_case_RES",
            )
            raise InputValidationError([issue], source_name=sim.source_path) from exc
        return ckpt, True, False

    return None, True, False


def _build_kinetics_and_schedules(
    tr: TransientInput | None,
    sim: SimulationInput,
    *,
    ic_checkpoint: Path | None = None,
    ic_allow_interp: bool = True,
    ic_reset_time: bool = False,
) -> tuple[KineticsSpec | None, TransientScheduleBundle | None]:
    if tr is None or not tr.enabled:
        return None, None
    kin_spec = KineticsSpec(
        pke=PointKineticsSpec(
            enabled=tr.kinetics.enabled,
            preset=tr.kinetics.preset,
            lambda_gen=tr.kinetics.lambda_gen,
            alpha_doppler=tr.kinetics.alpha_doppler,
            alpha_moderator=tr.kinetics.alpha_moderator,
            alpha_density=tr.kinetics.alpha_density,
        ),
        decay_heat=DecayHeatSpec(
            enabled=tr.decay_heat.enabled,
            preset=tr.decay_heat.preset,
            operating_time_s=tr.decay_heat.operating_time_s,
            safety_factor=tr.decay_heat.safety_factor,
            include_actinides=tr.decay_heat.include_actinides,
            capture_ratio=tr.decay_heat.capture_ratio,
        ),
    )
    p3d: PowerField3DSchedule | None = None
    if tr.power_3d_file is not None:
        p3d_path = _resolve_path(tr.power_3d_file, sim.base_dir)
        p3d = PowerField3DSchedule(p3d_path, interpolation=tr.power_3d_interpolation)
    bundle = TransientScheduleBundle(
        t_start=tr.t_start,
        t_end=tr.t_end,
        dt=tr.dt,
        init_checkpoint=ic_checkpoint,
        allow_axial_interpolation=ic_allow_interp,
        reset_time=ic_reset_time,
        power_schedule=_pairs_to_schedule(tr.power, tr.power_interpolation),
        power_factor_schedule=_pairs_to_schedule(tr.power_factor, tr.power_factor_interpolation),
        power_3d_schedule=p3d,
        mass_flow_schedule=_pairs_to_schedule(tr.mass_flow, tr.mass_flow_interpolation),
        mass_flow_factor_schedule=_pairs_to_schedule(
            tr.mass_flow_factor, tr.mass_flow_factor_interpolation
        ),
        t_inlet_schedule=_pairs_to_schedule(tr.t_inlet, tr.t_inlet_interpolation),
        h_inlet_schedule=_pairs_to_schedule(tr.h_inlet, tr.h_inlet_interpolation),
        pressure_out_schedule=_pairs_to_schedule(tr.pressure_out, tr.pressure_out_interpolation),
        rho_ext_schedule=_pairs_to_schedule(tr.kinetics.rho_ext, tr.kinetics.rho_ext_interpolation),
        spider_position_schedule=_pairs_to_schedule(
            tr.spider_position, tr.spider_position_interpolation
        ),
        vtk_interval=sim.outputs.vtk_interval,
        checkpoint_interval=sim.outputs.checkpoint_interval,
    )
    return kin_spec, bundle


def _build_fuel_spec(sim: SimulationInput, rod_diameter: float) -> FuelRodSpec | None:
    return _build_fuel_spec_from_input(sim.fuel, rod_diameter, base_dir=sim.base_dir)


def _build_assembly_from_input(
    b: BundleGeometryInput,
    spacer_grids: tuple[SpacerGridSpec, ...],
    decay_superposition: str,
) -> PWRAssembly:
    return PWRAssembly(
        n_rods=b.n_rods,
        pitch=b.pitch,
        rod_diameter=b.rod_diameter,
        height=b.height,
        n_z=b.n_z,
        wall_distance=b.wall_distance,
        include_wall_friction=b.include_wall_friction,
        boundary_condition=b.boundary_condition,
        guide_tube_positions=b.guide_tube_positions,
        guide_tube_diameter=b.guide_tube_diameter,
        control_rod_positions=b.control_rod_positions,
        lower_nozzle_k=b.lower_nozzle_k,
        lower_nozzle_blockage=b.lower_nozzle_blockage,
        lower_nozzle_length=b.lower_nozzle_length,
        upper_nozzle_k=b.upper_nozzle_k,
        upper_nozzle_blockage=b.upper_nozzle_blockage,
        upper_nozzle_length=b.upper_nozzle_length,
        arrangement_name=b.preset if b.preset != "none" else b.guide_tube_arrangement,
        spacer_grids=spacer_grids,
        decay_superposition=decay_superposition,
    )


def _validate_thermodynamic_state(
    sim: SimulationInput,
    fluid: FluidTable2D,
) -> float:
    """Validates that P_out is within table bounds and T_inlet is subcooled (< T_sat)."""
    p_out = sim.operating.pressure_out
    t_in = sim.operating.t_inlet
    issues: list[InputIssue] = []

    if p_out < fluid.p_min - 1.0 or p_out > fluid.p_max + 1.0:
        issues.append(
            InputIssue(
                path="operating.pressure_out",
                received=f"{p_out * 1e-6:.3f} MPa",
                reason=(
                    f"Outlet pressure ({p_out * 1e-6:.3f} MPa) is outside the loaded "
                    f"thermodynamic table range [{fluid.p_min * 1e-6:.2f}, {fluid.p_max * 1e-6:.2f}] MPa."
                ),
                summary=OPERATING_COMMON_FIELDS["pressure_out"].summary,
                expected_lines=format_field_expectation(OPERATING_COMMON_FIELDS["pressure_out"]),
                example="pressure_out: 15.5 MPa",
            )
        )
        raise InputValidationError(issues, source_name=sim.source_path)

    p_grid = fluid.p_min + np.arange(fluid.t_sat.shape[0], dtype=np.float64) * fluid.dp
    t_sat_out = float(np.interp(p_out, p_grid, fluid.t_sat))

    if t_in >= t_sat_out - 0.5:
        issues.append(
            InputIssue(
                path="operating.t_inlet",
                received=f"{t_in:.2f} K ({t_in - 273.15:.2f} °C)",
                reason=(
                    f"Inlet temperature ({t_in:.2f} K / {t_in - 273.15:.2f} °C) is above or "
                    f"too close to saturation ({t_sat_out:.2f} K / {t_sat_out - 273.15:.2f} °C at "
                    f"{p_out * 1e-6:.2f} MPa). The inlet must be subcooled liquid."
                ),
                summary=OPERATING_COMMON_FIELDS["t_inlet"].summary,
                expected_lines=(
                    f"  • Temperature strictly below {t_sat_out - 0.5:.2f} K ({t_sat_out - 273.65:.2f} °C).",
                    *format_field_expectation(OPERATING_COMMON_FIELDS["t_inlet"]),
                ),
                example="t_inlet: 296 C   # or 569.15",
            )
        )

    for (ay, ax), t_loc in sim.operating.assembly_t_inlet:
        if t_loc >= t_sat_out - 0.5:
            issues.append(
                InputIssue(
                    path=f"operating.assembly_t_inlet.{ay},{ax}",
                    received=f"{t_loc:.2f} K",
                    reason=(
                        f"Inlet temperature for assembly ({ay}, {ax}) ({t_loc:.2f} K) "
                        f"exceeds the subcooled limit ({t_sat_out - 0.5:.2f} K)."
                    ),
                    summary="Per-assembly inlet temperature must be below T_sat.",
                    expected_lines=(
                        f"  • Temperature < {t_sat_out - 0.5:.2f} K ({t_sat_out - 273.65:.2f} °C).",
                    ),
                )
            )

    if issues:
        raise InputValidationError(issues, source_name=sim.source_path)

    return t_sat_out


def build_simulation(
    sim: SimulationInput,
    *,
    fluid_table: FluidTable2D | None = None,
    fluid_source_label: str | None = None,
    comm: ParallelCommunicator | None = None,
) -> BuiltSimulation:
    """Compiles a validated ``SimulationInput`` into SI objects ready for ``session.solve()``."""
    eff_comm = comm if comm is not None else get_active_communicator(sim.parallel)
    if fluid_table is not None:
        fluid = fluid_table
        actual_fluid_source = fluid_source_label or sim.fluid.source
    else:
        fluid, actual_fluid_source = _build_fluid_table(sim)
    t_sat_out = _validate_thermodynamic_state(sim, fluid)
    backend = NumbaCPUBackend()
    limits = DesignLimits(
        dnbr_min=sim.limits.dnbr_min,
        t_fuel_centerline_max_k=sim.limits.t_fuel_centerline_max,
        t_clad_outer_max_k=sim.limits.t_clad_outer_max,
        delta_p_max_pa=sim.limits.delta_p_max,
        max_void_limit=sim.limits.max_void_limit,
        max_velocity_m_s=sim.limits.max_velocity,
    )

    op = sim.operating
    par = sim.parallel
    eff_threads = (
        par.effective_num_threads(active_mpi_ranks=eff_comm.size)
        if (par.threads is not None or eff_comm.size > 1 or par.mode in ("serial", "mpi", "hybrid"))
        else sim.solver.num_threads
    )
    eff_solver_cfg = replace(
        sim.solver,
        parallel=bool(sim.solver.parallel and par.wants_local_threads),
        num_threads=eff_threads,
        threading_layer=par.threading_layer,
        min_channels_parallel=par.min_channels_parallel,
        min_rods_parallel=par.min_rods_parallel,
        guard_blas_threads=par.guard_blas_threads,
        mpi_partitioner=par.mpi.partitioner,
    )
    if sim.transient is not None and sim.transient.enabled:
        tr = sim.transient
        eff_solver_cfg = replace(
            eff_solver_cfg,
            transient_auto_substep=tr.auto_substep,
            transient_dt_min=tr.dt_min,
            transient_dt_max=tr.dt_max,
            transient_max_picard=tr.max_picard,
            transient_tol_t_clad=tr.tol_t_clad,
            transient_tol_q_wall=tr.tol_q_wall,
            transient_relax_q_wall=tr.relax_q_wall,
            transient_relax_rho=tr.relax_rho,
            transient_compressibility_stab=tr.compressibility_stab,
        )
    ic_ckpt, ic_interp, ic_reset = _resolve_ic_checkpoint(sim)
    kin_spec, sched_bundle = _build_kinetics_and_schedules(
        sim.transient,
        sim,
        ic_checkpoint=ic_ckpt,
        ic_allow_interp=ic_interp,
        ic_reset_time=ic_reset,
    )

    if sim.mode == "bundle":
        assert sim.bundle is not None
        b = sim.bundle
        grids = _resolve_spacer_grids(sim.spacer_grids, height=b.height, base_dir=sim.base_dir)
        assy = _build_assembly_from_input(b, grids, sim.spacer_grids.decay_superposition)
        fuel_spec = _build_fuel_spec(sim, b.rod_diameter)

        session = SubchannelSession.from_assembly(
            assy,
            fluid,
            backend=backend,
            config=eff_solver_cfg,
            fuel_spec=fuel_spec,
            kinetics_spec=kin_spec,
            comm=eff_comm,
        )

        h_in = enthalpy_from_pt(fluid, op.pressure_out, op.t_inlet)
        if op.mass_flux is not None:
            m_in = op.mass_flux * session.geom.area
        else:
            assert op.total_mass_flow is not None
            area_tot = float(np.sum(session.geom.area))
            m_in = op.total_mass_flow * (session.geom.area / max(area_tot, 1e-30))
        h_in_arr: NDArray[np.float64] = np.full(session.geom.n_ch, h_in, dtype=np.float64)
        session.set_inlet_bc(m_in, h_in_arr, op.pressure_out)

        custom_map = None if op.radial_power_map is None else np.asarray(op.radial_power_map, dtype=np.float64)
        if op.q_rod_avg is not None:
            q_rod = assy.build_rod_power(
                op.q_rod_avg,
                z_nodes=session.geom.z_nodes,
                axial_profile=op.axial_profile,
                axial_sine_shift=op.axial_sine_shift,
                axial_poly_coeffs=op.axial_poly_coeffs or None,
                axial_poly_coord=op.axial_poly_coord,
                radial_profile=op.radial_profile,
                radial_peaking_factor=op.radial_peaking_factor,
                custom_power_map=custom_map,
                hot_rod_factor=op.hot_rod_factor,
                normalize_custom=op.normalize_custom,
            )
        else:
            assert op.total_power is not None
            if op.total_power == 0.0:
                q_rod = np.zeros((session.geom.n_z, assy.n_rods, assy.n_rods), dtype=np.float64)
            else:
                q_unit = assy.build_rod_power(
                    1.0,
                    z_nodes=session.geom.z_nodes,
                    axial_profile=op.axial_profile,
                    axial_sine_shift=op.axial_sine_shift,
                    axial_poly_coeffs=op.axial_poly_coeffs or None,
                    axial_poly_coord=op.axial_poly_coord,
                    radial_profile=op.radial_profile,
                    radial_peaking_factor=op.radial_peaking_factor,
                    custom_power_map=custom_map,
                    hot_rod_factor=op.hot_rod_factor,
                    normalize_custom=op.normalize_custom,
                )
                q_ch_unit = assy.map_rod_power(q_unit)
                raw_tot = float(np.sum(q_ch_unit * session.geom.dz[:, None]))
                scale_p = op.total_power / max(raw_tot, 1e-30)
                q_rod = np.ascontiguousarray(q_unit * scale_p, dtype=np.float64)
        session.set_linear_power(q_rod)
        q_ch_base_b = assy.map_rod_power(q_rod)

        return BuiltSimulation(
            input=sim,
            session=session,
            fluid=fluid,
            actual_fluid_source=actual_fluid_source,
            limits=limits,
            assembly=assy,
            fuel_spec=fuel_spec,
            t_sat_out_k=t_sat_out,
            n_rods_vtk=assy.n_rods,
            pitch_vtk=assy.pitch,
            wall_distance_vtk=assy.wall_distance,
            guide_tube_diameter_vtk=assy.effective_guide_tube_diameter,
            m_in_base=m_in.copy(),
            h_in_base=h_in_arr.copy(),
            p_out_base=float(op.pressure_out),
            q_ch_base=q_ch_base_b.copy(),
            q_rod_base=q_rod.copy(),
            kinetics_spec=kin_spec,
            schedule_bundle=sched_bundle,
            initial_condition_checkpoint=ic_ckpt,
            initial_condition_allow_axial_interp=ic_interp,
            initial_condition_reset_time=ic_reset,
        )

    if sim.mode == "core":
        assert sim.core is not None
        c: CoreGeometryInput = sim.core
        grids = _resolve_spacer_grids(
            sim.spacer_grids, height=c.assembly.height, base_dir=sim.base_dir
        )
        assy = _build_assembly_from_input(c.assembly, grids, sim.spacer_grids.decay_superposition)

        bypass_spec = (
            CoreBypassSpec(
                enabled=c.bypass.enabled,
                area=c.bypass.area,
                area_fraction=c.bypass.area_fraction,
                dh=c.bypass.dh,
                flow_fraction=c.bypass.flow_fraction,
                gamma_heating_fraction=c.bypass.gamma_heating_fraction,
            )
            if c.bypass is not None and c.bypass.enabled
            else None
        )
        lower_nozzle = (
            LowerNozzleSpec.create(
                k_base=c.lower_nozzle.k_base,
                blockage_ratio=c.lower_nozzle.blockage_ratio,
                assembly_k_loss=dict(c.lower_nozzle.assembly_k_loss),
                assembly_blockage=dict(c.lower_nozzle.assembly_blockage),
                subchannel_k_loss=dict(c.lower_nozzle.subchannel_k_loss),
                subchannel_blockage=dict(c.lower_nozzle.subchannel_blockage),
                bypass_k_loss=c.lower_nozzle.bypass_k_loss,
            )
            if c.lower_nozzle is not None
            else None
        )
        upper_nozzle: UpperNozzleSpec | None = None
        if c.upper_nozzle is not None:
            sp_in = c.upper_nozzle.spider
            spider_spec = (
                SpiderSpec.from_map(
                    dict(sp_in.insertions),
                    k_seated=sp_in.k_seated,
                    blockage_seated=sp_in.blockage_seated,
                    decay_fraction=sp_in.decay_fraction,
                    spatial_mode=sp_in.spatial_mode,
                    default_insertion=sp_in.default_insertion,
                )
                if sp_in is not None
                else None
            )
            upper_nozzle = UpperNozzleSpec.create(
                k_base=c.upper_nozzle.k_base,
                blockage_ratio=c.upper_nozzle.blockage_ratio,
                assembly_k_loss=dict(c.upper_nozzle.assembly_k_loss),
                assembly_blockage=dict(c.upper_nozzle.assembly_blockage),
                subchannel_k_loss=dict(c.upper_nozzle.subchannel_k_loss),
                subchannel_blockage=dict(c.upper_nozzle.subchannel_blockage),
                bypass_k_loss=c.upper_nozzle.bypass_k_loss,
                spider=spider_spec,
            )

        assy_fids: dict[tuple[int, int], str] = dict(c.assembly_fidelities)
        for coord in c.zoom_assemblies:
            assy_fids[coord] = "pin_by_pin"

        compiled_type_specs: dict[str, CoreAssemblyTypeSpec] = {}
        for at in c.assembly_types:
            grids_t = (
                _resolve_spacer_grids(at.spacer_grids, at.assembly.height, base_dir=sim.base_dir)
                if at.spacer_grids is not None
                else None
            )
            assy_t = _build_assembly_from_input(
                at.assembly,
                grids_t if grids_t is not None else (),
                sim.spacer_grids.decay_superposition,
            )
            fuel_spec_t = (
                _build_fuel_spec_from_input(at.fuel, assy_t.rod_diameter, base_dir=sim.base_dir)
                if at.fuel is not None
                else None
            )
            compiled_type_specs[at.name] = CoreAssemblyTypeSpec.create(
                name=at.name,
                assembly=assy_t,
                description=at.description,
                spacer_grids=grids_t,
                local_blockages=at.local_blockages,
                lower_nozzle_k=at.lower_nozzle_k,
                lower_nozzle_blockage=at.lower_nozzle_blockage,
                lower_nozzle_length=at.lower_nozzle_length,
                upper_nozzle_k=at.upper_nozzle_k,
                upper_nozzle_blockage=at.upper_nozzle_blockage,
                upper_nozzle_length=at.upper_nozzle_length,
                rod_diameter_overrides=dict(at.rod_diameter_overrides),
                rod_bowing_offsets=dict(at.rod_bowing_offsets),
                fuel_spec=fuel_spec_t,
            )

        core_builder = ReactorCoreBuilder(
            assembly=assy,
            core_mask=resolve_core_mask_array(c),
            name=c.name or sim.case.name,
            assembly_pitch=c.assembly_pitch,
            symmetry=c.symmetry,
            boundary_mode=c.boundary_mode,
            default_fidelity=c.default_fidelity,
            assembly_fidelities=assy_fids,
            include_baffle_wall_friction=c.include_baffle_wall_friction,
            bypass=bypass_spec,
            lower_nozzle=lower_nozzle,
            upper_nozzle=upper_nozzle,
            spacer_grids=grids,
            decay_superposition=sim.spacer_grids.decay_superposition,
            compute_divfree_swirl=c.compute_divfree_swirl,
            assembly_types=compiled_type_specs or None,
            assembly_type_map=dict(c.assembly_type_map) if c.assembly_type_map else None,
        )
        core_model = core_builder.build()
        fuel_spec = _build_fuel_spec(sim, assy.rod_diameter)

        session = SubchannelSession.from_core(
            core_model,
            fluid,
            backend=backend,
            config=eff_solver_cfg,
            fuel_spec=fuel_spec,
            kinetics_spec=kin_spec,
            comm=eff_comm,
        )

        assy_pmap: Any = None
        if op.assembly_power_map is not None:
            assy_pmap = dict(op.assembly_power_map)
        elif op.assembly_power_matrix is not None:
            assy_pmap = np.asarray(op.assembly_power_matrix, dtype=np.float64)

        assert op.total_power is not None and op.total_mass_flow is not None
        q_ch, q_rod = core_model.build_core_power(
            op.total_power,
            is_full_core_power=op.is_full_core_power,
            radial_profile=op.radial_profile,
            radial_peaking_factor=op.radial_peaking_factor,
            assembly_power_map=assy_pmap,
            intra_assembly_profile=op.intra_assembly_profile,
            intra_peaking_factor=op.intra_peaking_factor,
            axial_profile=op.axial_profile,
            axial_sine_shift=op.axial_sine_shift,
            axial_poly_coeffs=op.axial_poly_coeffs or None,
            axial_poly_coord=op.axial_poly_coord,
            assembly_axial_profiles=dict(op.assembly_axial_profiles) if op.assembly_axial_profiles else None,
        )
        m_in, h_in_arr, p_out = core_model.build_inlet_conditions(
            op.total_mass_flow,
            op.t_inlet,
            op.pressure_out,
            fluid,
            is_full_core_flow=op.is_full_core_flow,
            assembly_t_inlet_k=dict(op.assembly_t_inlet) if op.assembly_t_inlet else None,
            assembly_flow_factors=dict(op.assembly_flow_factors) if op.assembly_flow_factors else None,
        )
        session.set_core_power(q_ch, q_rod)
        session.set_inlet_bc(m_in, h_in_arr, p_out)

        return BuiltSimulation(
            input=sim,
            session=session,
            fluid=fluid,
            actual_fluid_source=actual_fluid_source,
            limits=limits,
            assembly=assy,
            core_model=core_model,
            fuel_spec=fuel_spec,
            t_sat_out_k=t_sat_out,
            m_in_base=m_in.copy(),
            h_in_base=h_in_arr.copy(),
            p_out_base=float(p_out),
            q_ch_base=q_ch.copy(),
            q_rod_base=q_rod.copy(),
            kinetics_spec=kin_spec,
            schedule_bundle=sched_bundle,
            initial_condition_checkpoint=ic_ckpt,
            initial_condition_allow_axial_interp=ic_interp,
            initial_condition_reset_time=ic_reset,
        )

    # mode == "psbt"
    assert sim.psbt is not None
    p = sim.psbt
    assert op.mass_flux is not None and op.total_power is not None
    h_in = enthalpy_from_pt(fluid, op.pressure_out, op.t_inlet)
    bench_meta: dict[str, Any] | None = None

    if p.benchmark == "b5":
        geom = build_psbt_b5_geometry(
            n_z=p.n_z,
            k_mv=p.k_mv,
            k_nmv=p.k_nmv,
            k_simple=p.k_simple,
            loss_model=sim.spacer_grids.loss_model,
            vane_pattern=sim.spacer_grids.vane_pattern,
            decay_superposition=sim.spacer_grids.decay_superposition,
        )
        fuel_spec = _build_fuel_spec(sim, 9.50e-3)
        session = SubchannelSession(
            geom=geom,
            fluid=fluid,
            backend=backend,
            config=eff_solver_cfg,
            fuel_spec=fuel_spec,
            n_rods_side=5,
            kinetics_spec=kin_spec,
            comm=eff_comm,
        )
        q_rod, q_ch_b5 = build_psbt_b5_power_type_a(geom.n_z, op.total_power)
        session.set_linear_power(q_rod)
        m_in_b5 = op.mass_flux * geom.area
        h_in_b5 = np.full(geom.n_ch, h_in, dtype=np.float64)
        session.set_inlet_bc(m_in_b5, h_in_b5, op.pressure_out)

        if p.run_id == PSBT_B5_RUN_5_1121.run_id:
            bench_meta = {
                "kind": "b5",
                "run_id": PSBT_B5_RUN_5_1121.run_id,
                "z_meas_m": PSBT_B5_RUN_5_1121.z_meas_m,
                "alpha_exp": PSBT_B5_RUN_5_1121.alpha_exp_central4,
            }
        return BuiltSimulation(
            input=sim,
            session=session,
            fluid=fluid,
            actual_fluid_source=actual_fluid_source,
            limits=limits,
            fuel_spec=fuel_spec,
            benchmark_info=bench_meta,
            t_sat_out_k=t_sat_out,
            n_rods_vtk=5,
            pitch_vtk=12.60e-3,
            wall_distance_vtk=7.25e-3,
            guide_tube_diameter_vtk=9.50e-3,
            m_in_base=m_in_b5.copy(),
            h_in_base=h_in_b5.copy(),
            p_out_base=float(op.pressure_out),
            q_ch_base=q_ch_b5.copy(),
            q_rod_base=q_rod.copy(),
            kinetics_spec=kin_spec,
            schedule_bundle=sched_bundle,
            initial_condition_checkpoint=ic_ckpt,
            initial_condition_allow_axial_interp=ic_interp,
            initial_condition_reset_time=ic_reset,
        )

    # Single subchannel S1–S4
    h_eff = 1.555 if p.height is None else p.height
    geom = build_psbt_single_channel_geometry(p.benchmark.upper(), n_z=p.n_z, height=h_eff)
    session = SubchannelSession(
        geom=geom,
        fluid=fluid,
        backend=backend,
        config=eff_solver_cfg,
        fuel_spec=None,
        kinetics_spec=kin_spec,
        comm=eff_comm,
    )
    q_ch = np.full((geom.n_z, 1), op.total_power / float(geom.z_nodes[-1]), dtype=np.float64)
    session.set_linear_power(q_ch)
    m_in_s = op.mass_flux * geom.area
    h_in_s = np.array([h_in], dtype=np.float64)
    session.set_inlet_bc(m_in_s, h_in_s, op.pressure_out)

    if p.benchmark == "s1" and p.run_id is not None:
        for sc in PSBT_S1_CASES:
            if sc.run_id == p.run_id:
                bench_meta = {
                    "kind": "s1",
                    "run_id": sc.run_id,
                    "z_meas_m": 1.400,
                    "alpha_exp": sc.alpha_exp,
                }
                break

    return BuiltSimulation(
        input=sim,
        session=session,
        fluid=fluid,
        actual_fluid_source=actual_fluid_source,
        limits=limits,
        benchmark_info=bench_meta,
        t_sat_out_k=t_sat_out,
        m_in_base=m_in_s.copy(),
        h_in_base=h_in_s.copy(),
        p_out_base=float(op.pressure_out),
        q_ch_base=q_ch.copy(),
        kinetics_spec=kin_spec,
        schedule_bundle=sched_bundle,
        initial_condition_checkpoint=ic_ckpt,
        initial_condition_allow_axial_interp=ic_interp,
        initial_condition_reset_time=ic_reset,
    )


# ==================== OUTPUT EXPORT ====================


def _sanitize_prefix(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip()).strip("_")
    return cleaned or "pysubchannel_case"


def _compute_benchmark_comparison(
    built: BuiltSimulation,
) -> dict[str, Any] | None:
    if built.benchmark_info is None:
        return None
    info = built.benchmark_info
    geom = built.session.geom
    state = built.session.state
    z_meas = float(info["z_meas_m"])
    if info["kind"] == "s1":
        alpha_sim = float(np.interp(z_meas, geom.z_nodes, state.void_fraction[:, 0]))
    else:
        central4 = (14, 15, 20, 21)
        alpha_profile = np.mean(state.void_fraction[:, central4], axis=1)
        alpha_sim = float(np.interp(z_meas, geom.z_nodes, alpha_profile))
    alpha_exp = float(info["alpha_exp"])
    return {
        "run_id": str(info["run_id"]),
        "z_meas_m": z_meas,
        "alpha_sim": alpha_sim,
        "alpha_exp": alpha_exp,
        "abs_error": alpha_sim - alpha_exp,
    }


def export_standard_outputs(
    out_dir: str | Path,
    *,
    prefix: str,
    geom: Any,
    state: Any,
    fuel_spec: FuelRodSpec | None = None,
    fuel_state: Any | None = None,
    core_model: CoreModel | None = None,
    assembly_summaries: Sequence[AssemblySummary] = (),
    n_rods_vtk: int = 0,
    pitch_vtk: float = 0.0,
    wall_distance_vtk: float | None = None,
    guide_tube_mask: NDArray[np.bool_] | None = None,
    guide_tube_diameter_vtk: float | None = None,
    write_vtk: bool = True,
    vtk_binary: bool = True,
    vtk_compress: bool = True,
    vtk_fuel_rods: bool = True,
    write_outlet_csv: bool = True,
    write_axial_csv: bool = True,
    extra_subchannel_vtk_data: Mapping[str, NDArray[np.float64]] | None = None,
    extra_rod_vtk_data: Mapping[str, NDArray[np.float64]] | None = None,
) -> dict[str, Path]:
    """Exports standard ParaView outputs (``vtk/*.vtu`` + ``*.vtm``) and post-processing CSVs."""
    target_dir = Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_prefix = _sanitize_prefix(prefix)
    exported: dict[str, Path] = {}

    # 1. VTK (.vtu + .vtm MultiBlock) inside vtk/
    if write_vtk and (core_model is not None or n_rods_vtk >= 1):
        vtk_dir = target_dir / "vtk"
        vtk_dir.mkdir(parents=True, exist_ok=True)
        if core_model is not None:
            vtu_path = export_core_vtu(
                vtk_dir / f"{safe_prefix}_core.vtu",
                core_model,
                state,
                binary=vtk_binary,
                compress=vtk_compress,
                extra_cell_data=extra_subchannel_vtk_data,
            )
            exported["vtk_core"] = vtu_path
        elif n_rods_vtk >= 1:
            vtu_sub = export_subchannels_vtu(
                vtk_dir / f"{safe_prefix}_subchannels.vtu",
                geom,
                state,
                n_rods=n_rods_vtk,
                pitch=pitch_vtk,
                wall_distance=wall_distance_vtk,
                binary=vtk_binary,
                compress=vtk_compress,
                extra_cell_data=extra_subchannel_vtk_data,
            )
            exported["vtk_subchannels"] = vtu_sub
            mb_entries: list[tuple[str, Path]] = [("Subchannels", vtu_sub)]
            if vtk_fuel_rods and fuel_spec is not None and fuel_state is not None:
                vtu_rods = export_fuel_rods_vtu(
                    vtk_dir / f"{safe_prefix}_fuel_rods.vtu",
                    geom,
                    fuel_spec,
                    fuel_state,
                    n_rods=n_rods_vtk,
                    pitch=pitch_vtk,
                    wall_distance=wall_distance_vtk,
                    guide_tube_mask=guide_tube_mask,
                    guide_tube_diameter=guide_tube_diameter_vtk,
                    binary=vtk_binary,
                    compress=vtk_compress,
                    extra_rod_data=extra_rod_vtk_data,
                )
                exported["vtk_fuel_rods"] = vtu_rods
                mb_entries.append(("FuelRods", vtu_rods))
            vtm_path = export_multiblock_vtm(
                mb_entries,
                vtk_dir / f"{safe_prefix}_paraview.vtm",
            )
            exported["vtk_multiblock"] = vtm_path

    # 2. Outlet CSV (subchannels or core assemblies)
    if write_outlet_csv:
        if assembly_summaries:
            csv_path = target_dir / f"{safe_prefix}_assemblies.csv"
            fields = list(asdict(assembly_summaries[0]).keys())
            with csv_path.open("w", encoding="utf-8", newline="") as fh:
                dict_writer = csv.DictWriter(fh, fieldnames=fields)
                dict_writer.writeheader()
                for item in assembly_summaries:
                    dict_writer.writerow(asdict(item))
            exported["assemblies_csv"] = csv_path
        else:
            csv_path = target_dir / f"{safe_prefix}_outlet.csv"
            header = [
                "channel_id",
                "area_m2",
                "dh_m",
                "mass_flow_in_kg_s",
                "mass_flow_out_kg_s",
                "t_out_K",
                "t_out_C",
                "h_out_J_kg",
                "void_out",
                "quality_eq_out",
                "velocity_out_m_s",
                "delta_p_total_Pa",
                "dnbr_min",
                "f_delta_h",
            ]
            with csv_path.open("w", encoding="utf-8", newline="") as fh:
                outlet_writer = csv.writer(fh)
                outlet_writer.writerow(header)
                for ch in range(geom.n_ch):
                    dnbr_col = state.dnbr[:, ch]
                    fin = dnbr_col[np.isfinite(dnbr_col) & (dnbr_col < 1.0e6)]
                    dnbr_min = float(np.min(fin)) if fin.size > 0 else float("nan")
                    t_k = float(state.temperature[-1, ch])
                    outlet_writer.writerow(
                        [
                            ch,
                            f"{geom.area[ch]:.8e}",
                            f"{geom.dh[ch]:.8e}",
                            f"{state.mass_flow[0, ch]:.8e}",
                            f"{state.mass_flow[-1, ch]:.8e}",
                            f"{t_k:.4f}",
                            f"{t_k - 273.15:.4f}",
                            f"{state.enthalpy[-1, ch]:.4f}",
                            f"{state.void_fraction[-1, ch]:.6f}",
                            f"{state.quality_eq[-1, ch]:.6f}",
                            f"{state.axial_velocity[-1, ch]:.6f}",
                            f"{state.pressure_drop_total[-1, ch]:.4f}",
                            "" if not math.isfinite(dnbr_min) else f"{dnbr_min:.4f}",
                            f"{state.f_delta_h[-1, ch]:.6f}",
                        ]
                    )
            exported["outlet_csv"] = csv_path

    # 3. Hot-channel axial CSV
    if write_axial_csv:
        hot_ch = int(np.argmax(state.enthalpy[-1, :]))
        ax_path = target_dir / f"{safe_prefix}_axial_hot.csv"
        header = [
            "plane_idx",
            "z_m",
            "temperature_K",
            "temperature_C",
            "enthalpy_J_kg",
            "density_kg_m3",
            "pressure_Pa",
            "mass_flow_kg_s",
            "void_fraction",
            "quality_eq",
            "axial_velocity_m_s",
            "pressure_drop_total_Pa",
            "dnbr_cell",
        ]
        with ax_path.open("w", encoding="utf-8", newline="") as fh:
            axial_writer = csv.writer(fh)
            axial_writer.writerow(header)
            for n in range(geom.n_z + 1):
                t_k = float(state.temperature[n, hot_ch])
                dnbr_cell = float(state.dnbr[min(n, geom.n_z - 1), hot_ch])
                dnbr_s = (
                    f"{dnbr_cell:.4f}"
                    if (math.isfinite(dnbr_cell) and dnbr_cell < 1.0e6)
                    else ""
                )
                axial_writer.writerow(
                    [
                        n,
                        f"{geom.z_nodes[n]:.6f}",
                        f"{t_k:.4f}",
                        f"{t_k - 273.15:.4f}",
                        f"{state.enthalpy[n, hot_ch]:.4f}",
                        f"{state.density[n, hot_ch]:.4f}",
                        f"{state.pressure[n, hot_ch]:.4f}",
                        f"{state.mass_flow[n, hot_ch]:.8e}",
                        f"{state.void_fraction[n, hot_ch]:.6f}",
                        f"{state.quality_eq[n, hot_ch]:.6f}",
                        f"{state.axial_velocity[n, hot_ch]:.6f}",
                        f"{state.pressure_drop_total[n, hot_ch]:.4f}",
                        dnbr_s,
                    ]
                )
        exported["axial_csv"] = ax_path

    return exported


def _export_outputs(
    result: SimulationRunResult,
    built: BuiltSimulation,
    output_dir_override: str | Path | None,
) -> dict[str, Path]:
    o = built.input.outputs
    if not (o.summary_json or o.outlet_csv or o.axial_csv or o.vtk):
        return {}

    if output_dir_override is not None:
        out_dir = Path(output_dir_override).resolve()
    else:
        out_dir = _resolve_path(o.directory, built.input.base_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = _sanitize_prefix(o.prefix or built.input.case.name)

    exported = export_standard_outputs(
        out_dir,
        prefix=prefix,
        geom=result.session.geom,
        state=result.session.state,
        fuel_spec=built.fuel_spec,
        fuel_state=result.session.fuel_state,
        core_model=result.core_model,
        assembly_summaries=result.assembly_summaries,
        n_rods_vtk=built.n_rods_vtk,
        pitch_vtk=built.pitch_vtk,
        wall_distance_vtk=built.wall_distance_vtk,
        guide_tube_mask=result.session.guide_tube_mask,
        guide_tube_diameter_vtk=built.guide_tube_diameter_vtk,
        write_vtk=o.vtk,
        vtk_binary=o.vtk_binary,
        vtk_fuel_rods=o.vtk_fuel_rods,
        write_outlet_csv=o.outlet_csv,
        write_axial_csv=o.axial_csv,
    )

    # 4. Summary JSON (saved last so it records all other exported paths)
    if o.summary_json:
        json_path = out_dir / f"{prefix}_summary.json"
        exported["summary_json"] = json_path
        payload = result.summary_dict()
        payload["exported_files"] = {
            **{k: str(v) for k, v in result.exported_files.items()},
            **{k: str(v) for k, v in exported.items()},
        }
        json_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )

    return exported


def _resolve_effective_output_dir(
    sim: SimulationInput,
    output_dir: str | Path | None,
    workdir: str | Path | None,
) -> Path:
    if output_dir is not None:
        return Path(output_dir).resolve()
    if workdir is not None:
        return resolve_result_dir(sim.source_path or sim.case.name, workdir)
    o_dir = (sim.outputs.directory or "results").strip()
    if o_dir and o_dir != "results":
        return _resolve_path(o_dir, sim.base_dir)
    return resolve_result_dir(sim.source_path or sim.case.name, Path.cwd())


def run_simulation_input(
    sim: SimulationInput,
    *,
    output_dir: str | Path | None = None,
    workdir: str | Path | None = None,
    save_bundle: bool | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
    comm: ParallelCommunicator | None = None,
) -> SimulationRunResult:
    """Compiles, runs, and exports results (`<workdir>/<NAME>_RES/`) from a ``SimulationInput``."""
    from pysubchannel.session import SessionCheckpoint

    t0 = time.perf_counter()
    eff_comm_init = comm if comm is not None else get_active_communicator(sim.parallel)
    comm_stats_start = get_comm_stats(eff_comm_init)
    built = build_simulation(sim, comm=eff_comm_init)
    built.session.reset_timing_stats()
    eff_comm = built.session.comm
    is_root = eff_comm.is_root
    out_dir_eff = _resolve_effective_output_dir(sim, output_dir, workdir)
    has_custom_dir = bool((sim.outputs.directory or "results").strip() not in ("", "results"))
    should_save_bundle = (
        bool(save_bundle)
        if save_bundle is not None
        else bool(
            output_dir is not None
            or workdir is not None
            or sim.source_path is not None
            or has_custom_dir
        )
    )
    should_export_files = bool(
        should_save_bundle or output_dir is not None or workdir is not None
    )
    should_export_here = bool(should_export_files and is_root)

    trans_res: TransientRunResult | None = None
    extra_exported: dict[str, Path] = {}
    is_trans = bool(sim.transient is not None and sim.transient.enabled and built.schedule_bundle is not None)
    if is_trans and built.schedule_bundle is not None:
        prefix = _sanitize_prefix(sim.outputs.prefix or sim.case.name)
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
                output_dir=out_dir_eff if should_export_here else None,
                prefix=prefix,
                write_timeseries_csv=bool(sim.outputs.timeseries_csv and should_export_here),
                write_vtk_pvd=bool(sim.outputs.vtk_pvd and should_export_here),
                vtk_binary=sim.outputs.vtk_binary,
                vtk_fuel_rods=sim.outputs.vtk_fuel_rods,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )
            extra_exported.update(trans_res.exported_files)
            metrics = dict(built.session.last_metrics)
        except ValueError as exc:
            if built.initial_condition_checkpoint is not None and "incompat" in str(exc).lower():
                issue = InputIssue(
                    path="initial_condition.source",
                    received=str(built.initial_condition_checkpoint),
                    reason=str(exc),
                    summary="Topological compatibility of the initial-condition checkpoint.",
                    expected_lines=(
                        "  • Use a checkpoint with the same number of subchannels (`n_ch`) and gaps (`n_gap`).",
                    ),
                )
                raise InputValidationError([issue], source_name=sim.source_path) from exc
            raise
        finally:
            if built.schedule_bundle.power_3d_schedule is not None:
                built.schedule_bundle.power_3d_schedule.close()
    else:
        if built.initial_condition_checkpoint is not None:
            cp_ic = SessionCheckpoint.load_npz(built.initial_condition_checkpoint)
            try:
                built.session.apply_initial_condition(
                    cp_ic,
                    allow_axial_interpolation=built.initial_condition_allow_axial_interp,
                    reset_time=True,
                    for_transient=False,
                )
            except ValueError as exc:
                issue = InputIssue(
                    path="initial_condition.source",
                    received=str(built.initial_condition_checkpoint),
                    reason=str(exc),
                    summary="Compatibility of the initial-condition checkpoint for steady warm-start.",
                    expected_lines=(
                        "  • Use a checkpoint with the same number of subchannels (`n_ch`) and gaps (`n_gap`).",
                        "  • If `n_z` differs, enable `allow_axial_interpolation: true`.",
                    ),
                )
                raise InputValidationError([issue], source_name=sim.source_path) from exc
        def _steady_cb(evt: dict[str, Any]) -> None:
            if progress_callback is None:
                return
            enriched = dict(evt)
            st = built.session.state
            geom = built.session.geom
            m_out = np.maximum(st.mass_flow[-1, :], 0.0)
            m_sum = float(np.sum(m_out))
            t_out_row = st.temperature[-1, :]
            enriched["t_out_mixed_k"] = (
                float(np.sum(m_out * t_out_row) / m_sum)
                if m_sum > 1.0e-30
                else float(np.mean(t_out_row))
            )
            enriched["t_out_max_k"] = float(np.max(t_out_row))
            area_tot = max(float(np.sum(geom.area)), 1.0e-30)
            enriched["void_out_avg"] = float(np.sum(geom.area * st.void_fraction[-1, :]) / area_tot)
            progress_callback(enriched)

        metrics = _solve_steady_with_optional_lateral_heat_loss(
            built,
            progress_callback=_steady_cb if progress_callback is not None else None,
            cancel_event=cancel_event,
        )
    wall_s = time.perf_counter() - t0

    report = evaluate_performance(
        built.session.geom,
        built.session.state,
        built.session.fuel_state,
        metrics,
        limits=built.limits,
        tol_pressure=max(sim.solver.tol_pressure * 10.0, 1.0e-5),
        tol_enthalpy=max(sim.solver.tol_enthalpy * 10.0, 1.0e-5),
        wall_time_s=wall_s,
    )
    summaries = (
        tuple(built.core_model.summarize_by_assembly(built.session.state, built.session.fuel_state))
        if built.core_model is not None
        else ()
    )
    bench_cmp = _compute_benchmark_comparison(built)

    prelim = SimulationRunResult(
        input=sim,
        session=built.session,
        report=report,
        metrics=metrics,
        actual_fluid_source=built.actual_fluid_source,
        wall_time_s=wall_s,
        core_model=built.core_model,
        assembly_summaries=summaries,
        benchmark_comparison=bench_cmp,
        exported_files=dict(extra_exported),
        transient=trans_res,
    )
    exported = dict(extra_exported)
    use_pvtu = bool(
        should_export_files
        and sim.outputs.vtk
        and sim.parallel.mpi.vtk_distributed
        and eff_comm.size > 1
    )
    if use_pvtu:
        out_dir_eff.mkdir(parents=True, exist_ok=True)
        eff_comm.barrier()
        prefix = _sanitize_prefix(sim.outputs.prefix or sim.case.name)
        part = build_subdomain_partition(
            built.session.geom,
            eff_comm.rank,
            eff_comm.size,
            method=sim.parallel.mpi.partitioner,
        )
        nonempty = [r for r, cnt in enumerate(eff_comm.allgather(part.n_owned)) if int(cnt) > 0]
        pvtu_path, piece_path = export_distributed_pvtu(
            out_dir_eff / f"{prefix}_subchannels.pvtu",
            built.session.geom,
            built.session.state,
            part.owned_global,
            eff_comm.rank,
            eff_comm.size,
            core_model=built.core_model,
            n_rods=built.n_rods_vtk or None,
            pitch=built.pitch_vtk or None,
            wall_distance=built.wall_distance_vtk,
            binary=sim.outputs.vtk_binary,
            write_master_pvtu=is_root,
            nonempty_ranks=nonempty,
        )
        eff_comm.barrier()
        if is_root:
            exported["vtk_pvtu"] = pvtu_path
        elif piece_path is not None:
            exported[f"vtk_piece_rank{eff_comm.rank}"] = piece_path

    if should_export_here:
        if use_pvtu:
            # Avoid duplicate rank-0 monolithic VTU when distributed .pvtu was requested
            built_no_vtu = replace(
                built,
                input=replace(sim, outputs=replace(sim.outputs, vtk=False)),
            )
            exported.update(_export_outputs(prelim, built_no_vtu, out_dir_eff))
        else:
            exported.update(_export_outputs(prelim, built, out_dir_eff))

    if should_save_bundle and is_root:
        # Save canonical <NAME>_RES/ bundle (manifest.json, input_snapshot.yaml, checkpoint.npz)
        yaml_snap = (
            sim.source_path.read_text(encoding="utf-8")
            if (sim.source_path is not None and sim.source_path.is_file())
            else sim.to_yaml()
        )
        stem = sanitize_case_stem(sim.source_path or sim.case.name)
        bundle_files = save_result_bundle(
            out_dir_eff,
            case_stem=stem,
            case_name=sim.case.name,
            case_file=sim.source_path,
            yaml_text=yaml_snap,
            session=built.session,
            mode=sim.mode,
            is_transient=is_trans,
            converged=bool(
                report.converged and (trans_res.converged_all if trans_res is not None else True)
            ),
            t_final_s=float(built.session.time),
            extra_files=exported,
        )
        for k, p in bundle_files.items():
            exported.setdefault(k, p)

    eff_comm.barrier()

    # Collect per-process timing & parallel coupling statistics BEFORE diagnostic gather
    rank_wall_s = time.perf_counter() - t0
    comm_delta = get_comm_stats(eff_comm).delta(comm_stats_start)
    eff_threads = sim.parallel.effective_num_threads(active_mpi_ranks=eff_comm.size)
    iter_solve_s = float(built.session.cumulative_iterative_solve_time_s)
    if iter_solve_s <= 0.0 and "iterative_solve_time_s" in metrics:
        iter_solve_s = float(metrics["iterative_solve_time_s"])
    fuel_solve_s = float(built.session.cumulative_fuel_solve_time_s)

    local_proc_rec = ProcessTimingRecord(
        rank=eff_comm.rank,
        wall_time_s=rank_wall_s,
        iterative_solve_time_s=iter_solve_s,
        fuel_solve_time_s=fuel_solve_s,
        parallel_coupling_time_s=comm_delta.total_comm_s,
        halo_exchange_time_s=comm_delta.halo_exchange_s,
        allreduce_time_s=comm_delta.allreduce_s,
        gather_bcast_time_s=comm_delta.gather_bcast_s,
        barrier_time_s=comm_delta.barrier_s,
        p2p_time_s=comm_delta.p2p_s,
        halo_exchange_calls=comm_delta.halo_exchange_calls,
        allreduce_calls=comm_delta.allreduce_calls,
        gather_bcast_calls=comm_delta.gather_bcast_calls,
        barrier_calls=comm_delta.barrier_calls,
        p2p_calls=comm_delta.p2p_calls,
        threads=eff_threads,
        hostname=socket.gethostname(),
        pid=os.getpid(),
    )
    gathered_raw = eff_comm.gather(local_proc_rec.to_dict(), root=0)
    if is_root and gathered_raw is not None:
        per_proc = tuple(
            sorted(
                (ProcessTimingRecord.from_mapping(d) for d in gathered_raw),
                key=lambda rec: rec.rank,
            )
        )
        max_iter_s = max((p.iterative_solve_time_s for p in per_proc), default=iter_solve_s)
        max_fuel_s = max((p.fuel_solve_time_s for p in per_proc), default=fuel_solve_s)
        max_coupl_s = max((p.parallel_coupling_time_s for p in per_proc), default=comm_delta.total_comm_s)
        max_wall_s = max((p.wall_time_s for p in per_proc), default=rank_wall_s)
    else:
        per_proc = (local_proc_rec,)
        max_iter_s = iter_solve_s
        max_fuel_s = fuel_solve_s
        max_coupl_s = comm_delta.total_comm_s
        max_wall_s = rank_wall_s

    eff_par_mode = (
        ("hybrid" if eff_threads > 1 else "mpi")
        if eff_comm.size > 1
        else ("local" if (sim.parallel.mode != "serial" and eff_threads > 1) else sim.parallel.mode)
    )
    run_ok = bool(
        report.converged and (trans_res.converged_all if trans_res is not None else True)
    )
    timing_summary = ExecutionTimingSummary(
        total_wall_time_s=max_wall_s,
        iterative_solve_time_s=max_iter_s,
        fuel_solve_time_s=max_fuel_s,
        parallel_mode=eff_par_mode,
        mpi_backend=eff_comm.backend_name,
        n_processes=eff_comm.size,
        threads_per_process=eff_threads,
        parallel_coupling_time_s=max_coupl_s,
        per_process=per_proc,
        status="COMPLETED" if run_ok else "COMPLETED (NOT CONVERGED)",
    )

    return SimulationRunResult(
        input=sim,
        session=built.session,
        report=report,
        metrics=metrics,
        actual_fluid_source=built.actual_fluid_source,
        wall_time_s=max_wall_s,
        core_model=built.core_model,
        assembly_summaries=summaries,
        benchmark_comparison=bench_cmp,
        exported_files=exported,
        transient=trans_res,
        timing_summary=timing_summary,
    )


def _solve_steady_with_optional_lateral_heat_loss(
    built: BuiltSimulation,
    *,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Run steady solve, applying §12.12.3 core lateral heat-loss boundary sink when configured."""
    sim = built.input
    if (
        sim.mode != "core"
        or sim.core is None
        or built.core_model is None
        or sim.core.thermal_bc.mode != "lateral_heat_loss"
        or built.q_ch_base is None
    ):
        return built.session.solve_monitored(
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )

    tbc = sim.core.thermal_bc
    p_ext = built.core_model.outer_perimeter_per_channel()
    dz = built.session.geom.dz
    q_gen = built.q_ch_base.copy()
    q_rod_base = built.q_rod_base
    area_ext_tot = float(np.sum(p_ext[None, :] * dz[:, None]))

    if area_ext_tot <= 1.0e-15:
        metrics = built.session.solve_monitored(
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
        metrics["lateral_heat_loss_w"] = 0.0
        return metrics

    if tbc.loss_model in ("fixed_flux", "fixed_power"):
        if tbc.loss_model == "fixed_flux":
            q_loss = (tbc.q_flux_w_m2 * p_ext[None, :]) * np.ones((dz.shape[0], 1), dtype=np.float64)
        else:
            q_gen_tot = float(np.sum(q_gen * dz[:, None]))
            q_loss_tot = (
                float(tbc.loss_fraction) * q_gen_tot
                if (tbc.loss_fraction is not None and tbc.loss_fraction > 0.0)
                else float(tbc.total_loss_w)
            )
            q_flux_eff = q_loss_tot / area_ext_tot
            q_loss = (q_flux_eff * p_ext[None, :]) * np.ones((dz.shape[0], 1), dtype=np.float64)
        q_net = np.ascontiguousarray(q_gen - q_loss, dtype=np.float64)
        built.session.set_core_power(q_net, q_rod_physical=q_rod_base, allow_negative_net=True)
        metrics = built.session.solve_monitored(
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
        metrics["lateral_heat_loss_w"] = float(np.sum(q_loss * dz[:, None]))
        return metrics

    # Convective outer Picard loop: q'_loss(z, i) = U_ext * P_ext(i) * (T_bar(z, i) - T_amb)
    q_loss_prev = np.zeros_like(q_gen)
    metrics = {}
    q_scale = max(float(np.sum(q_gen * dz[:, None])) / max(float(np.sum(dz)), 1.0e-12), 1.0)
    picard_iters = 0
    for it in range(1, max(1, tbc.max_picard_iter) + 1):
        picard_iters = it
        q_net = np.ascontiguousarray(q_gen - q_loss_prev, dtype=np.float64)
        built.session.set_core_power(q_net, q_rod_physical=q_rod_base, allow_negative_net=True)
        metrics = built.session.solve_monitored(
            progress_callback=progress_callback if it == 1 else None,
            cancel_event=cancel_event,
        )
        t_node = built.session.state.temperature
        t_cell = 0.5 * (t_node[:-1, :] + t_node[1:, :])
        q_loss_new = tbc.u_ext_w_m2k * p_ext[None, :] * np.maximum(t_cell - tbc.t_amb_k, 0.0)
        rel_diff = float(np.max(np.abs(q_loss_new - q_loss_prev))) / q_scale
        q_loss_prev = 0.5 * q_loss_prev + 0.5 * q_loss_new if it > 1 else q_loss_new
        if rel_diff <= tbc.tol_rel:
            # Final consistent pass with converged loss
            q_net = np.ascontiguousarray(q_gen - q_loss_new, dtype=np.float64)
            built.session.set_core_power(q_net, q_rod_physical=q_rod_base, allow_negative_net=True)
            metrics = built.session.solve_monitored(
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )
            q_loss_prev = q_loss_new
            break

    metrics["lateral_heat_loss_w"] = float(np.sum(q_loss_prev * dz[:, None]))
    metrics["lateral_heat_loss_picard_iters"] = float(picard_iters)
    return metrics


def execute_from_yaml(
    source: str | Path | Mapping[str, Any],
    *,
    output_dir: str | Path | None = None,
    workdir: str | Path | None = None,
    run_name: str | None = None,
    save_bundle: bool | None = None,
    echo_to_console: bool = True,
    command_line: str | None = None,
    comm: ParallelCommunicator | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    log_callback: Callable[[str, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> SimulationRunResult:
    """Strict One-Input-File execution pipeline.

    1. Resolves presets/overrides and compiles `<run_dir>/<RUN_NAME>_full_input_XXXX.yaml`.
    2. Opens `<run_dir>/<RUN_NAME>_XXXX.log` with the standardized diagnostic header.
    3. Reloads `SimulationInput.from_file(resolved_input_path)` and executes strictly from it.
    """
    from contextlib import nullcontext

    from pysubchannel.config.resolver import compile_resolved_input
    from pysubchannel.logging_utils.run_logger import RunLogger

    t_exec0 = time.perf_counter()
    eff_comm = comm if comm is not None else get_active_communicator()
    is_root = eff_comm.is_root

    src_path: Path | None = None
    if isinstance(source, Path) or (isinstance(source, str) and "\n" not in source and Path(source).is_file()):
        src_path = Path(source).resolve()

    if output_dir is not None:
        run_dir = Path(output_dir).resolve()
        eff_workdir = Path(workdir).resolve() if workdir is not None else run_dir
    elif workdir is not None:
        run_dir = Path(workdir).resolve()
        eff_workdir = run_dir
    elif src_path is not None:
        run_dir = src_path.parent
        eff_workdir = src_path.parent
    else:
        run_dir = Path.cwd().resolve()
        eff_workdir = run_dir

    compiled: Any = None
    if is_root:
        compiled = compile_resolved_input(
            source,
            output_dir=run_dir,
            workdir=eff_workdir,
            run_name=run_name or (src_path.stem if src_path is not None else None),
            base_dir=src_path.parent if src_path is not None else eff_workdir,
        )
    resolved_path_str = eff_comm.bcast(
        str(compiled.resolved_input_path) if (is_root and compiled is not None) else "",
        root=0,
    )
    resolved_input_path = Path(resolved_path_str)

    # Respect explicit `outputs.directory` when neither output_dir nor workdir was passed
    raw_out_dir = None
    if is_root and compiled is not None:
        out_sec = compiled.resolved_dict.get("outputs")
        if isinstance(out_sec, Mapping):
            od_val = str(out_sec.get("directory") or "").strip()
            if od_val and od_val != "results":
                raw_out_dir = _resolve_path(od_val, src_path.parent if src_path is not None else eff_workdir)
        eff_out_dir_str = str(
            Path(output_dir).resolve()
            if output_dir is not None
            else (
                raw_out_dir
                if (workdir is None and raw_out_dir is not None)
                else resolve_result_dir(
                    src_path if src_path is not None else compiled.paths.run_name,
                    eff_workdir,
                )
            )
        )
    else:
        eff_out_dir_str = ""
    eff_out_dir = Path(eff_comm.bcast(eff_out_dir_str, root=0))

    logger_cm = (
        RunLogger(
            compiled.log_path,
            command_line=command_line,
            run_name=compiled.paths.run_name,
            run_number=compiled.paths.run_number_str,
            mode=str(compiled.resolved_dict.get("geometry", {}).get("type", "unknown")),
            input_path=src_path,
            resolved_input_path=compiled.resolved_input_path,
            output_path=eff_out_dir,
            working_directory=eff_workdir,
            presets_used=compiled.presets_merged,
            echo_to_console=echo_to_console,
            start_time=t_exec0,
            ui_callback=log_callback,
        )
        if is_root
        else nullcontext(None)
    )
    with logger_cm as run_logger:
        if is_root and run_logger is not None:
            for warn_msg in compiled.warnings:
                run_logger.log_message("warn", warn_msg)
            run_logger.log_message("info", f"Compiled resolved input: {compiled.resolved_input_path}")

        # STRICT EXECUTION CONTRACT: load exclusively from RUN_NAME_full_input_XXXX.yaml
        sim_resolved = SimulationInput.from_file(resolved_input_path)
        if src_path is not None and sim_resolved.base_dir != src_path.parent:
            # Allow relative external data paths (e.g. cache_path, materials_db) defined relative to original file
            if sim_resolved.fluid.cache_path and not (resolved_input_path.parent / sim_resolved.fluid.cache_path).exists():
                sim_resolved = replace(sim_resolved, base_dir=src_path.parent)
            elif sim_resolved.initial_condition and sim_resolved.initial_condition.source and not (
                resolved_input_path.parent / sim_resolved.initial_condition.source
            ).exists():
                sim_resolved = replace(sim_resolved, base_dir=src_path.parent)

        res = run_simulation_input(
            sim_resolved,
            output_dir=eff_out_dir,
            workdir=None,
            save_bundle=save_bundle if save_bundle is not None else True,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
            comm=eff_comm,
        )
        if is_root and run_logger is not None and res.timing_summary is not None:
            run_logger.set_execution_summary(res.timing_summary)

    exported = dict(res.exported_files)
    if is_root and compiled is not None:
        exported["resolved_input"] = compiled.resolved_input_path
        exported["run_log"] = compiled.log_path
    return replace(res, exported_files=exported)


def run_input_file(
    path: str | Path,
    *,
    output_dir: str | Path | None = None,
    workdir: str | Path | None = None,
    save_bundle: bool | None = None,
    command_line: str | None = None,
    comm: ParallelCommunicator | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> SimulationRunResult:
    """OpenMC-style shortcut: compiles `RUN_NAME_full_input_XXXX.yaml`, logs to `RUN_NAME_XXXX.log`, and executes strictly from the compiled YAML."""
    return execute_from_yaml(
        Path(path),
        output_dir=output_dir,
        workdir=workdir,
        save_bundle=save_bundle,
        echo_to_console=False,
        command_line=command_line,
        comm=comm,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
    )
