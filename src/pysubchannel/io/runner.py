"""Compilação, execução e exportação de resultados a partir de ``SimulationInput`` (Anel 3).

Conecta o modelo declarativo validado (``input_file.py``) ao núcleo SI do Anel 2
(``PWRAssembly``, ``ReactorCoreBuilder``, ``SubchannelSession``, ``evaluate_performance``)
e aos exportadores JSON / CSV / VTK 3D (``.vtu``).
"""

from __future__ import annotations

import csv
import json
import math
import re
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
    get_standard_spacer_grid_bank,
    uniform_mv_grids,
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
    export_fuel_rods_vtu,
    export_multiblock_vtm,
    export_subchannels_vtu,
)
from pysubchannel.performance.metrics import (
    DesignLimits,
    PerformanceReport,
    evaluate_performance,
)
from pysubchannel.session import SubchannelSession


@dataclass(frozen=True)
class BuiltSimulation:
    """Artefatos compilados em SI prontos para execução via ``SubchannelSession``."""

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


def _sanitize_json_value(val: Any) -> Any:
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, dict):
        return {k: _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_value(v) for v in val]
    return val


@dataclass(frozen=True)
class SimulationRunResult:
    """Resultado completo de uma simulação disparada a partir de arquivo único."""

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

    def summary_dict(self) -> dict[str, Any]:
        """Retorna dicionário JSON-serializável com KPIs, margens, conservação e metadados."""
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
            "performance": _sanitize_json_value(asdict(self.report)),
            "solver_metrics": {k: _sanitize_json_value(float(v)) for k, v in self.metrics.items()},
            "exported_files": {k: str(v) for k, v in self.exported_files.items()},
        }
        if self.transient is not None:
            payload["transient"] = _sanitize_json_value(self.transient.to_summary_dict())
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
        """Formata um resumo técnico legível para exibição em terminal."""
        r = self.report
        geom = self.session.geom
        conv_str = "SIM" if r.converged else "NÃO"
        lim_str = "OK (todas respeitadas)" if r.all_constraints_satisfied else "ALERTA (limite violado)"
        dnbr_str = f"{r.min_dnbr:.3f}" if (math.isfinite(r.min_dnbr) and r.min_dnbr < 1.0e5) else "N/A (sem fluxo crítico)"

        lines = [
            "=" * 76,
            f"PySubchannel v{__version__} — Resumo da Simulação: {self.input.case.name}",
            "=" * 76,
            f"  Modo / Fluido  : {self.input.mode} | {self.actual_fluid_source.upper()}",
            f"  Malha          : {geom.n_ch} subcanais | {geom.n_gap} gaps | {geom.n_z} volumes axiais ({geom.n_z * geom.n_ch:,} incógnitas)",
            f"  Convergência   : {conv_str} ({r.iterations} iters, {self.wall_time_s:.2f} s) | res_P={r.res_pressure:.2e} | res_H={r.res_enthalpy:.2e}",
            f"  Conservação    : massa={r.mass_balance_error:.2e} | energia={r.energy_balance_error:.2e}",
            f"  Potência total : {r.total_power_w * 1e-6:.3f} MW ({r.total_power_w * 1e-3:.2f} kW)",
            f"  T_cool,max(out): {r.max_t_coolant_out_k:.2f} K ({r.max_t_coolant_out_k - 273.15:.2f} °C)",
            f"  Vazio máx. α   : {r.max_void_fraction:.4f} | Vel. máx.: {r.max_velocity_m_s:.3f} m/s",
            f"  ΔP núcleo      : {r.delta_p_core_pa * 1e-3:.2f} kPa (atrito: {r.delta_p_friction_pa * 1e-3:.2f} kPa) | K_tot={r.k_loss_total_avg:.2f}",
            f"  DNBR mínimo    : {dnbr_str} | F_ΔH={r.f_delta_h:.3f} | F_Q={r.f_q:.3f}",
        ]
        if self.transient is not None:
            ts = self.transient.to_summary_dict()
            d_min_t = (
                f"{ts['min_dnbr_overall']:.3f} @ {ts['t_min_dnbr_s']:.2f} s"
                if ts["min_dnbr_overall"] is not None
                else "N/A"
            )
            lines.append(
                f"  Transiente     : {ts['n_steps']} passos [{ts['t_start_s']:.2f}, {ts['t_end_s']:.2f}] s "
                f"| conv_all={'SIM' if ts['converged_all'] else 'NÃO'} | DNBR_min={d_min_t} "
                f"| T_clad,max={ts['max_t_clad_overall_k']:.1f} K | T_fuel,max={ts['max_t_fuel_overall_k']:.1f} K"
            )
            lines.append(
                f"  Cons. Trans.   : massa_max={ts['max_mass_balance_error']:.2e} "
                f"| energia_max={ts['max_energy_balance_error']:.2e}"
            )
        if self.session.fuel_state is not None:
            lines.append(
                f"  Vareta 1D      : T_UO2,cl,max={r.max_t_fuel_centerline_k:.1f} K "
                f"({r.max_t_fuel_centerline_k - 273.15:.1f} °C) | "
                f"T_clad,max={r.max_t_clad_outer_k:.2f} K ({r.max_t_clad_outer_k - 273.15:.2f} °C)"
            )
        lines.append(f"  Margens projeto: {lim_str}")

        if self.assembly_summaries:
            hot = max(self.assembly_summaries, key=lambda s: s.t_out_max_k)
            type_tag = f"{hot.assembly_type} | " if (self.core_model is not None and self.core_model.is_heterogeneous) else ""
            lines.append(
                f"  Núcleo ({len(self.assembly_summaries)} elem.): quente=({hot.ay},{hot.ax}) [{type_tag}{hot.fidelity}] "
                f"T_out,max={hot.t_out_max_k:.2f} K | α_max={hot.max_void:.4f} | DNBR={hot.min_dnbr:.3f}"
            )
            if self.core_model is not None and self.core_model.is_heterogeneous:
                counts: dict[str, int] = {}
                for s in self.assembly_summaries:
                    counts[s.assembly_type] = counts.get(s.assembly_type, 0) + 1
                dist_str = ", ".join(f"{k}={v}" for k, v in counts.items())
                lines.append(f"  Tipos no núcleo: {len(counts)} ({dist_str})")
        if self.benchmark_comparison is not None:
            bc = self.benchmark_comparison
            lines.append(
                f"  Benchmark PSBT : Run {bc['run_id']} em z={bc['z_meas_m']:.3f} m | "
                f"α_sim={bc['alpha_sim']:.4f} vs α_exp={bc['alpha_exp']:.4f} "
                f"(erro={bc['abs_error']:+.4f})"
            )
        if self.exported_files:
            lines.append("  Arquivos gerados:")
            for label, fpath in self.exported_files.items():
                lines.append(f"    • {label}: {fpath}")
        lines.append("=" * 76)
        return "\n".join(lines)


# ==================== CONSTRUTORES DE SUBSISTEMAS ====================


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

    # Ajusta faixa da tabela automaticamente quando não informada explicitamente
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
                reason=f"Arquivo `.npz` de tabela termodinâmica não encontrado: '{cache_path}'.",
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
            if cache_path is not None:
                tbl = build_or_load_iapws_table(
                    cache_path,
                    p_min=p_min,
                    p_max=p_max,
                    n_p=fl.n_p,
                    h_min=h_min,
                    h_max=h_max,
                    n_h=fl.n_h,
                )
            else:
                tbl = build_iapws_table(
                    p_min=p_min,
                    p_max=p_max,
                    n_p=fl.n_p,
                    h_min=h_min,
                    h_max=h_max,
                    n_h=fl.n_h,
                )
            return tbl, "iapws"
        except ImportError as exc:
            if fl.source == "iapws":
                issue = InputIssue(
                    path="fluid.source",
                    received="iapws",
                    reason=(
                        "CoolProp não está instalado neste ambiente para gerar propriedades IAPWS-IF97. "
                        "Instale com `pip install -e '.[thermo]'`, forneça um `cache_path` `.npz` "
                        "ou mude `fluid.source` para `auto` ou `analytic`."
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


def _resolve_spacer_grids(
    sg: SpacerGridsInput,
    height: float,
    *,
    base_dir: Path | None = None,
) -> tuple[SpacerGridSpec, ...]:
    grids_db_path = str(_resolve_path(sg.grids_db, base_dir)) if sg.grids_db else None
    if sg.items:
        return sg.items
    if sg.preset == "uniform_mv":
        return uniform_mv_grids(
            height=height,
            n_grids=sg.n_grids,
            loss_model=sg.loss_model,
            k_loss=sg.k_loss,
            vane_pattern=sg.vane_pattern,
            grids_db_path=grids_db_path,
        )
    return get_standard_spacer_grid_bank(
        sg.preset,
        height=height,
        loss_model=sg.loss_model,
        vane_pattern=sg.vane_pattern,
        grids_db_path=grids_db_path,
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
        r_fuel=(4.095e-3 * scale if not is_heater else 4.095e-3 * scale) if fu.r_fuel is None else fu.r_fuel,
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
    """Resolve `initial_condition` (ou `transient.init_checkpoint`) para um `checkpoint.npz`."""
    ic = sim.initial_condition
    if ic is not None and ic.enabled and ic.source:
        try:
            ckpt = resolve_checkpoint_path(ic.source, base_dir=sim.base_dir)
        except FileNotFoundError as exc:
            issue = InputIssue(
                path="initial_condition.source",
                received=ic.source,
                reason=str(exc),
                summary="Pasta de resultados `*_RES/` ou arquivo `checkpoint.npz` para condição inicial.",
                expected_lines=(
                    "  • Informe um diretório `*_RES/` contendo `checkpoint.npz` ou um caminho `.npz` válido.",
                ),
                example="source: ./caso_base_RES",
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
                summary="Pasta de resultados `*_RES/` ou arquivo `checkpoint.npz` para restart transiente.",
                expected_lines=(
                    "  • Informe um diretório `*_RES/` contendo `checkpoint.npz` ou um caminho `.npz` válido.",
                ),
                example="init_checkpoint: ./caso_estacionario_RES",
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
        arrangement_name=b.preset if b.preset != "none" else b.guide_tube_arrangement,
        spacer_grids=spacer_grids,
        decay_superposition=decay_superposition,
    )


def _validate_thermodynamic_state(
    sim: SimulationInput,
    fluid: FluidTable2D,
) -> float:
    """Valida que P_out está na faixa da tabela e T_inlet está sub-resfriada (< T_sat)."""
    p_out = sim.operating.pressure_out
    t_in = sim.operating.t_inlet
    issues: list[InputIssue] = []

    if p_out < fluid.p_min - 1.0 or p_out > fluid.p_max + 1.0:
        issues.append(
            InputIssue(
                path="operating.pressure_out",
                received=f"{p_out * 1e-6:.3f} MPa",
                reason=(
                    f"Pressão de saída ({p_out * 1e-6:.3f} MPa) está fora da faixa da tabela "
                    f"termodinâmica carregada [{fluid.p_min * 1e-6:.2f}, {fluid.p_max * 1e-6:.2f}] MPa."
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
                    f"Temperatura de entrada ({t_in:.2f} K / {t_in - 273.15:.2f} °C) está acima ou "
                    f"muito próxima da saturação ({t_sat_out:.2f} K / {t_sat_out - 273.15:.2f} °C a "
                    f"{p_out * 1e-6:.2f} MPa). A entrada deve ser líquido sub-resfriado."
                ),
                summary=OPERATING_COMMON_FIELDS["t_inlet"].summary,
                expected_lines=(
                    f"  • Temperatura estritamente abaixo de {t_sat_out - 0.5:.2f} K ({t_sat_out - 273.65:.2f} °C).",
                    *format_field_expectation(OPERATING_COMMON_FIELDS["t_inlet"]),
                ),
                example="t_inlet: 296 C   # ou 569.15",
            )
        )

    for (ay, ax), t_loc in sim.operating.assembly_t_inlet:
        if t_loc >= t_sat_out - 0.5:
            issues.append(
                InputIssue(
                    path=f"operating.assembly_t_inlet.{ay},{ax}",
                    received=f"{t_loc:.2f} K",
                    reason=(
                        f"Temperatura de entrada do elemento ({ay}, {ax}) ({t_loc:.2f} K) "
                        f"excede o limite sub-resfriado ({t_sat_out - 0.5:.2f} K)."
                    ),
                    summary="Temperatura de entrada por elemento deve estar abaixo de T_sat.",
                    expected_lines=(
                        f"  • Temperatura < {t_sat_out - 0.5:.2f} K ({t_sat_out - 273.65:.2f} °C).",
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
) -> BuiltSimulation:
    """Compila um ``SimulationInput`` validado em objetos SI prontos para ``session.solve()``."""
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
    eff_solver_cfg = sim.solver
    if sim.transient is not None and sim.transient.enabled:
        tr = sim.transient
        eff_solver_cfg = replace(
            sim.solver,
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
        )
        if not sim.spacer_grids.items and sim.spacer_grids.preset == "legacy_mid" and sim.spacer_grids.k_grid_mid > 0.0:
            session.geom.k_grid[session.geom.n_z // 2, :] = sim.spacer_grids.k_grid_mid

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
                upper_nozzle_k=at.upper_nozzle_k,
                upper_nozzle_blockage=at.upper_nozzle_blockage,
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

    # Subcanal individual S1–S4
    h_eff = 1.555 if p.height is None else p.height
    geom = build_psbt_single_channel_geometry(p.benchmark.upper(), n_z=p.n_z, height=h_eff)
    session = SubchannelSession(
        geom=geom,
        fluid=fluid,
        backend=backend,
        config=eff_solver_cfg,
        fuel_spec=None,
        kinetics_spec=kin_spec,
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


# ==================== EXPORTAÇÃO DE SAÍDAS ====================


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
    vtk_fuel_rods: bool = True,
    write_outlet_csv: bool = True,
    write_axial_csv: bool = True,
    extra_subchannel_vtk_data: Mapping[str, NDArray[np.float64]] | None = None,
    extra_rod_vtk_data: Mapping[str, NDArray[np.float64]] | None = None,
) -> dict[str, Path]:
    """Exporta saídas padrão ParaView (``vtk/*.vtu`` + ``*.vtm``) e CSVs de pós-processamento."""
    target_dir = Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_prefix = _sanitize_prefix(prefix)
    exported: dict[str, Path] = {}

    # 1. VTK (.vtu + .vtm MultiBlock) dentro de vtk/
    if write_vtk and (core_model is not None or n_rods_vtk >= 1):
        vtk_dir = target_dir / "vtk"
        vtk_dir.mkdir(parents=True, exist_ok=True)
        if core_model is not None:
            vtu_path = export_core_vtu(
                vtk_dir / f"{safe_prefix}_core.vtu",
                core_model,
                state,
                binary=vtk_binary,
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
                    extra_rod_data=extra_rod_vtk_data,
                )
                exported["vtk_fuel_rods"] = vtu_rods
                mb_entries.append(("FuelRods", vtu_rods))
            vtm_path = export_multiblock_vtm(
                mb_entries,
                vtk_dir / f"{safe_prefix}_paraview.vtm",
            )
            exported["vtk_multiblock"] = vtm_path

    # 2. CSV de saída (subcanais ou elementos do núcleo)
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

    # 3. CSV axial do canal quente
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

    # 4. Resumo JSON (salvo por último para já registrar os demais caminhos exportados)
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
) -> SimulationRunResult:
    """Compila, executa e exporta resultados (`<workdir>/<NOME>_RES/`) de um ``SimulationInput``."""
    from pysubchannel.session import SessionCheckpoint

    t0 = time.perf_counter()
    built = build_simulation(sim)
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
                output_dir=out_dir_eff if should_export_files else None,
                prefix=prefix,
                write_timeseries_csv=bool(sim.outputs.timeseries_csv and should_export_files),
                write_vtk_pvd=bool(sim.outputs.vtk_pvd and should_export_files),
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
                    summary="Compatibilidade topológica do checkpoint de condição inicial.",
                    expected_lines=(
                        "  • Use um checkpoint com o mesmo número de subcanais (`n_ch`) e gaps (`n_gap`).",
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
                    summary="Compatibilidade do checkpoint de condição inicial para warm-start estacionário.",
                    expected_lines=(
                        "  • Use um checkpoint com o mesmo número de subcanais (`n_ch`) e gaps (`n_gap`).",
                        "  • Se `n_z` diferir, habilite `allow_axial_interpolation: true`.",
                    ),
                )
                raise InputValidationError([issue], source_name=sim.source_path) from exc
        metrics = built.session.solve_monitored(
            progress_callback=progress_callback,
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
    if should_export_files:
        exported.update(_export_outputs(prelim, built, out_dir_eff))

    if should_save_bundle:
        # Salva pacote canônico <NOME>_RES/ (manifest.json, input_snapshot.yaml, checkpoint.npz)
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

    return SimulationRunResult(
        input=sim,
        session=built.session,
        report=report,
        metrics=metrics,
        actual_fluid_source=built.actual_fluid_source,
        wall_time_s=wall_s,
        core_model=built.core_model,
        assembly_summaries=summaries,
        benchmark_comparison=bench_cmp,
        exported_files=exported,
        transient=trans_res,
    )


def run_input_file(
    path: str | Path,
    *,
    output_dir: str | Path | None = None,
    workdir: str | Path | None = None,
    save_bundle: bool | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> SimulationRunResult:
    """Atalho estilo OpenMC: carrega, valida e executa diretamente um arquivo único YAML."""
    sim = SimulationInput.from_file(path)
    return run_simulation_input(
        sim,
        output_dir=output_dir,
        workdir=workdir,
        save_bundle=save_bundle,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
    )
