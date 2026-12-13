from __future__ import annotations

import csv
import importlib.util
import math
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pysubchannel.backends.base import SolverConfig
from pysubchannel.backends.numba_cpu import NumbaCPUBackend
from pysubchannel.benchmarks.psbt import (
    PSBT_B5_RUN_5_1121,
    PSBT_S1_CASES,
    build_psbt_b5_geometry,
    build_psbt_b5_power_type_a,
    build_psbt_s1_geometry,
    enthalpy_from_pt,
)
from pysubchannel.core.builders import (
    KWU_16X16_GUIDE_TUBES,
    WESTINGHOUSE_16X16_GUIDE_TUBES,
    WESTINGHOUSE_17X17_GUIDE_TUBES,
    build_guide_tube_mask,
    build_pwr_square_bundle,
    build_radial_power_factors,
    get_standard_guide_tube_positions,
    map_rod_power_to_subchannels,
)
from pysubchannel.core.fuel import FuelRodSpec, FuelRodState, solve_bundle_fuel_rods
from pysubchannel.core.geometry import SubchannelGeometry
from pysubchannel.core.grids import get_standard_spacer_grid_bank
from pysubchannel.core.properties import build_analytic_pwr_table, build_iapws_table
from pysubchannel.core.state import FluidTable2D, SubchannelState
from pysubchannel.io.vtk_export import export_fuel_rods_vtu, export_subchannels_vtu
from pysubchannel.optimization.case_spec import (
    OptimizationCaseSpec,
    ResponseSpec,
    VariableSpec,
    save_case_spec,
)
from pysubchannel.optimization.dakota_io import generate_dakota_deck
from pysubchannel.optimization.pareto import compute_pareto_analysis, write_pareto_csv
from pysubchannel.optimization.study_runner import (
    StudyResult,
    StudyRunner,
    _record_to_dict,
    is_dakota_available,
)
from pysubchannel.performance.metrics import DesignLimits, evaluate_performance


def is_coolprop_available() -> bool:
    """Indica se o pacote CoolProp está disponível no ambiente atual."""
    return importlib.util.find_spec("CoolProp") is not None


@dataclass
class SimulationRequest:
    """Parâmetros de entrada da interface gráfica para uma execução do PySubchannel."""

    preset: str = "pwr_3x3"
    # Geometria (usada em feixes PWR; ignorada nos campos fixos de PSBT)
    n_rods: int = 3
    pitch_mm: float = 12.6
    rod_diameter_mm: float = 9.5
    guide_tube_diameter_mm: float | None = None
    guide_tube_arrangement: str = "none"
    guide_tube_positions: list[list[int]] = field(default_factory=list)
    wall_distance_mm: float = 6.3
    boundary_condition: str = "wall"  # "wall" ou "symmetry"
    height_m: float = 3.66
    n_z: int = 24
    k_grid_mid: float = 0.8
    # Grades espaçadoras (Onda 1)
    spacer_grid_preset: str = "legacy_mid"
    grid_loss_model: str = "direct"
    vane_pattern: str = "checkerboard_swirl"
    vane_crossflow_mode: str = "momentum"
    decay_superposition: str = "max"
    # Condições de contorno e potência
    pressure_mpa: float = 15.5
    mass_flux: float = 3200.0
    t_inlet_c: float = 296.0
    q_rod_kw_m: float = 24.0
    hot_rod_factor: float = 1.50
    radial_profile: str = "uniform"  # "uniform", "cosine" ou "custom"
    radial_peaking_factor: float = 1.30
    radial_power_map: list[list[float]] | None = None
    axial_profile: str = "sine"  # "sine" ou "uniform"
    total_power_kw: float | None = None  # Usado nos presets PSBT
    # Termodinâmica e física bifásica
    fluid_source: str = "iapws"  # "iapws" ou "analytic"
    two_phase: bool = True
    void_model: str = "chexal_lellouche"  # "chexal_lellouche", "drift_flux" ou "hem"
    subcooled_boiling: bool = True
    subcooled_boiling_model: str = "bowring"  # "bowring" ou "saha_zuber"
    two_phase_mixing_model: str = "beus"  # "beus" ou "none"
    beus_theta_m: float = 5.0
    void_drift_model: str = "none"  # "none" (EM) ou "lahey_moody" (EMVD)
    void_drift_km: float = 1.4
    chf_model: str = "epri"  # "epri" ou "w3"
    # Condução 1D na vareta combustível
    solve_fuel: bool = True
    h_gap: float = 10000.0
    n_fuel_rings: int = 10
    n_clad_rings: int = 3
    # Controles do solver SIMPLE
    max_outer_iter: int = 250
    tol_pressure: float = 1e-8
    tol_enthalpy: float = 1e-8
    beta_mixing: float = 0.01
    relax_axial_flow: float = 0.6
    relax_crossflow: float = 0.4
    relax_pressure: float = 0.4

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimulationRequest:
        preset_id = str(data.get("preset", "pwr_3x3"))
        base = dict(get_preset_defaults(preset_id))
        base.update({k: v for k, v in data.items() if v is not None})

        def _f(key: str, default: float) -> float:
            return float(base.get(key, default))

        def _i(key: str, default: int) -> int:
            return int(base.get(key, default))

        def _b(key: str, default: bool) -> bool:
            val = base.get(key, default)
            if isinstance(val, str):
                return val.strip().lower() in ("1", "true", "yes", "on")
            return bool(val)

        tp_raw = base.get("total_power_kw", None)
        total_power_kw = None if tp_raw in (None, "") else float(tp_raw)

        gtd_raw = base.get("guide_tube_diameter_mm", None)
        guide_tube_diameter_mm = None if gtd_raw in (None, "") else float(gtd_raw)

        gt_arr = str(base.get("guide_tube_arrangement", "none")).strip().lower()
        gt_pos_raw = base.get("guide_tube_positions", [])
        if (
            "guide_tube_positions" in data
            and "guide_tube_arrangement" not in data
            and isinstance(data["guide_tube_positions"], list)
            and len(data["guide_tube_positions"]) > 0
        ):
            gt_arr = "custom"

        gt_positions: list[list[int]] = []
        if isinstance(gt_pos_raw, (list, tuple)):
            for item in gt_pos_raw:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    gt_positions.append([int(item[0]), int(item[1])])

        rpm_raw = base.get("radial_power_map", None)
        radial_power_map: list[list[float]] | None = None
        if isinstance(rpm_raw, (list, tuple)) and len(rpm_raw) > 0:
            radial_power_map = [
                [float(v) for v in row] for row in rpm_raw if isinstance(row, (list, tuple))
            ]

        return cls(
            preset=preset_id,
            n_rods=_i("n_rods", 3),
            pitch_mm=_f("pitch_mm", 12.6),
            rod_diameter_mm=_f("rod_diameter_mm", 9.5),
            guide_tube_diameter_mm=guide_tube_diameter_mm,
            guide_tube_arrangement=gt_arr,
            guide_tube_positions=gt_positions,
            wall_distance_mm=_f("wall_distance_mm", 6.3),
            boundary_condition=str(base.get("boundary_condition", "wall")).strip().lower(),
            height_m=_f("height_m", 3.66),
            n_z=_i("n_z", 24),
            k_grid_mid=_f("k_grid_mid", 0.8),
            spacer_grid_preset=str(base.get("spacer_grid_preset", "legacy_mid")),
            grid_loss_model=str(base.get("grid_loss_model", "direct")),
            vane_pattern=str(base.get("vane_pattern", "checkerboard_swirl")),
            vane_crossflow_mode=str(base.get("vane_crossflow_mode", "momentum")),
            decay_superposition=str(base.get("decay_superposition", "max")),
            pressure_mpa=_f("pressure_mpa", 15.5),
            mass_flux=_f("mass_flux", 3200.0),
            t_inlet_c=_f("t_inlet_c", 296.0),
            q_rod_kw_m=_f("q_rod_kw_m", 24.0),
            hot_rod_factor=_f("hot_rod_factor", 1.50),
            radial_profile=str(base.get("radial_profile", "uniform")).strip().lower(),
            radial_peaking_factor=_f("radial_peaking_factor", 1.30),
            radial_power_map=radial_power_map,
            axial_profile=str(base.get("axial_profile", "sine")),
            total_power_kw=total_power_kw,
            fluid_source=str(base.get("fluid_source", "iapws")),
            two_phase=_b("two_phase", True),
            void_model=str(base.get("void_model", "chexal_lellouche")),
            subcooled_boiling=_b("subcooled_boiling", True),
            subcooled_boiling_model=str(base.get("subcooled_boiling_model", "bowring")),
            two_phase_mixing_model=str(base.get("two_phase_mixing_model", "beus")),
            beus_theta_m=_f("beus_theta_m", 5.0),
            void_drift_model=str(base.get("void_drift_model", "none")),
            void_drift_km=_f("void_drift_km", 1.4),
            chf_model=str(base.get("chf_model", "epri")),
            solve_fuel=_b("solve_fuel", True),
            h_gap=_f("h_gap", 10000.0),
            n_fuel_rings=_i("n_fuel_rings", 10),
            n_clad_rings=_i("n_clad_rings", 3),
            max_outer_iter=_i("max_outer_iter", 250),
            tol_pressure=_f("tol_pressure", 1e-8),
            tol_enthalpy=_f("tol_enthalpy", 1e-8),
            beta_mixing=_f("beta_mixing", 0.01),
            relax_axial_flow=_f("relax_axial_flow", 0.6),
            relax_crossflow=_f("relax_crossflow", 0.4),
            relax_pressure=_f("relax_pressure", 0.4),
        )


def _s1_case_map() -> dict[str, Any]:
    return {f"psbt_s1_{c.run_id.replace('.', '')}": c for c in PSBT_S1_CASES}


def get_guide_tube_arrangements_catalog() -> list[dict[str, Any]]:
    """Retorna os arranjos padrão de tubos guias disponíveis para a interface interativa."""
    return [
        {
            "id": "none",
            "name": "Sem tubos guias (todas varetas)",
            "n_rods": None,
            "default_diameter_mm": None,
            "positions": [],
        },
        {
            "id": "westinghouse_17x17",
            "name": "Westinghouse 17×17 (25 tubos guias/inst.)",
            "n_rods": 17,
            "default_diameter_mm": 12.24,
            "positions": [list(p) for p in WESTINGHOUSE_17X17_GUIDE_TUBES],
        },
        {
            "id": "kwu_16x16",
            "name": "KWU / Angra 2 16×16 (20 tubos guias)",
            "n_rods": 16,
            "default_diameter_mm": 13.70,
            "positions": [list(p) for p in KWU_16X16_GUIDE_TUBES],
        },
        {
            "id": "westinghouse_16x16",
            "name": "Westinghouse / Angra 1 16×16 (21 tubos)",
            "n_rods": 16,
            "default_diameter_mm": 12.01,
            "positions": [list(p) for p in WESTINGHOUSE_16X16_GUIDE_TUBES],
        },
        {
            "id": "center",
            "name": "Tubo guia central (1 ou 4 centrais)",
            "n_rods": None,
            "default_diameter_mm": None,
            "positions": [],
        },
        {
            "id": "custom",
            "name": "Personalizado (editar posições no mapa)",
            "n_rods": None,
            "default_diameter_mm": None,
            "positions": [],
        },
    ]


def get_spacer_grid_presets_catalog() -> list[dict[str, str]]:
    """Retorna o catálogo de bancos de grades espaçadoras disponíveis na GUI."""
    return [
        {"id": "legacy_mid", "name": "Grade central única (K_mid)"},
        {"id": "none", "name": "Sem grades espaçadoras"},
        {"id": "uniform_mv", "name": "5 Grades Misturadoras Uniformes (MV)"},
        {"id": "westinghouse_17x17", "name": "Westinghouse 17×17 (8 estruturais + 3 IFMs)"},
        {"id": "westinghouse_17x17_no_ifm", "name": "Westinghouse 17×17 (8 estruturais, sem IFM)"},
        {"id": "kwu_16x16", "name": "KWU / Angra 2 16×16 (9 grades)"},
        {"id": "psbt_b5", "name": "OECD/NEA PSBT B5 (17 grades reais)"},
    ]


def get_optimization_variables_catalog() -> list[dict[str, Any]]:
    """Retorna o catálogo de variáveis parametrizáveis exibido na aba Otimização & Dakota."""
    return [
        {
            "name": "mass_flux",
            "label": "Fluxo Mássico G [kg/(m²·s)]",
            "target": "operating.mass_flux",
            "default_lower": 2600.0,
            "default_upper": 4000.0,
            "scale": 1.0,
        },
        {
            "name": "q_rod_kw_m",
            "label": "Potência Linear q' [kW/m]",
            "target": "operating.q_rod_avg",
            "default_lower": 16.0,
            "default_upper": 30.0,
            "scale": 1000.0,
        },
        {
            "name": "pressure_mpa",
            "label": "Pressão de Saída [MPa]",
            "target": "operating.pressure_out",
            "default_lower": 14.0,
            "default_upper": 16.5,
            "scale": 1.0e6,
        },
        {
            "name": "t_inlet_k",
            "label": "Temperatura de Entrada [K]",
            "target": "operating.t_inlet_k",
            "default_lower": 555.0,
            "default_upper": 580.0,
            "scale": 1.0,
        },
        {
            "name": "beta_mixing",
            "label": "Mistura Turbulenta β_T [-]",
            "target": "solver.beta_mixing",
            "default_lower": 0.002,
            "default_upper": 0.040,
            "scale": 1.0,
        },
        {
            "name": "radial_peaking_factor",
            "label": "Pico Radial Cossenoidal [-]",
            "target": "operating.radial_peaking_factor",
            "default_lower": 1.05,
            "default_upper": 1.55,
            "scale": 1.0,
        },
        {
            "name": "pitch_mm",
            "label": "Pitch das Varetas [mm]",
            "target": "assembly.pitch",
            "default_lower": 11.8,
            "default_upper": 14.0,
            "scale": 1.0e-3,
        },
        {
            "name": "rod_diameter_mm",
            "label": "Diâmetro da Vareta [mm]",
            "target": "assembly.rod_diameter",
            "default_lower": 8.8,
            "default_upper": 10.4,
            "scale": 1.0e-3,
        },
        {
            "name": "h_gap",
            "label": "Condutância do Gap h_gap [W/(m²·K)]",
            "target": "fuel.h_gap",
            "default_lower": 5000.0,
            "default_upper": 20000.0,
            "scale": 1.0,
        },
        {
            "name": "vane_angle_deg",
            "label": "Ângulo das Aletas MV [°]",
            "target": "spacer_grids.mv.vane_angle_deg",
            "default_lower": 12.0,
            "default_upper": 40.0,
            "scale": 1.0,
        },
        {
            "name": "blockage_ratio",
            "label": "Razão de Bloqueio das Grades ε [-]",
            "target": "spacer_grids.mv.blockage_ratio",
            "default_lower": 0.14,
            "default_upper": 0.34,
            "scale": 1.0,
        },
        {
            "name": "k_loss_mv",
            "label": "Perda K das Grades MV [-]",
            "target": "spacer_grids.mv.k_loss",
            "default_lower": 0.40,
            "default_upper": 1.60,
            "scale": 1.0,
        },
    ]


def _resolve_guide_tube_positions(req: SimulationRequest) -> list[tuple[int, int]]:
    """Resolve as coordenadas (ry, rx) dos tubos guias conforme arranjo e posições."""
    arr = req.guide_tube_arrangement.strip().lower()
    if arr == "custom":
        return [(int(p[0]), int(p[1])) for p in req.guide_tube_positions]
    return list(get_standard_guide_tube_positions(arr, n_rods=req.n_rods))


def get_presets_catalog() -> list[dict[str, Any]]:
    """Retorna o catálogo de cenários pré-configurados exibido no painel esquerdo."""
    default_fluid = "iapws" if is_coolprop_available() else "analytic"
    catalog: list[dict[str, Any]] = [
        {
            "id": "pwr_3x3",
            "name": "Feixe PWR 3×3 (Didático Bifásico)",
            "description": "Feixe 3×3 com vareta central quente (+50%), perfil senoidal e grade central.",
            "mode": "bundle",
            "defaults": {
                "preset": "pwr_3x3",
                "n_rods": 3,
                "pitch_mm": 12.6,
                "rod_diameter_mm": 9.5,
                "guide_tube_diameter_mm": None,
                "guide_tube_arrangement": "none",
                "guide_tube_positions": [],
                "wall_distance_mm": 6.3,
                "boundary_condition": "wall",
                "height_m": 3.66,
                "n_z": 24,
                "k_grid_mid": 0.8,
                "spacer_grid_preset": "legacy_mid",
                "grid_loss_model": "direct",
                "vane_pattern": "checkerboard_swirl",
                "vane_crossflow_mode": "momentum",
                "decay_superposition": "max",
                "pressure_mpa": 15.5,
                "mass_flux": 3200.0,
                "t_inlet_c": 296.0,
                "q_rod_kw_m": 24.0,
                "hot_rod_factor": 1.50,
                "radial_profile": "uniform",
                "radial_peaking_factor": 1.30,
                "radial_power_map": None,
                "axial_profile": "sine",
                "total_power_kw": None,
                "fluid_source": default_fluid,
                "two_phase": True,
                "void_model": "chexal_lellouche",
                "subcooled_boiling": True,
                "solve_fuel": True,
                "h_gap": 10000.0,
                "n_fuel_rings": 10,
                "n_clad_rings": 3,
                "max_outer_iter": 250,
                "tol_pressure": 1e-8,
                "tol_enthalpy": 1e-8,
                "beta_mixing": 0.01,
                "relax_axial_flow": 0.6,
                "relax_crossflow": 0.4,
                "relax_pressure": 0.4,
            },
        },
        {
            "id": "pwr_17x17_westinghouse",
            "name": "Elemento PWR 17×17 (Westinghouse — 25 Tubos Guias)",
            "description": (
                "Elemento combustível completo 17×17: 264 varetas UO₂, 24 tubos guias + "
                "1 tubo de instrumentação central (324 subcanais, 612 gaps)."
            ),
            "mode": "bundle",
            "defaults": {
                "preset": "pwr_17x17_westinghouse",
                "n_rods": 17,
                "pitch_mm": 12.6,
                "rod_diameter_mm": 9.5,
                "guide_tube_diameter_mm": 12.24,
                "guide_tube_arrangement": "westinghouse_17x17",
                "guide_tube_positions": [list(p) for p in WESTINGHOUSE_17X17_GUIDE_TUBES],
                "wall_distance_mm": 6.3,
                "boundary_condition": "symmetry",
                "height_m": 3.66,
                "n_z": 24,
                "k_grid_mid": 0.8,
                "spacer_grid_preset": "westinghouse_17x17",
                "grid_loss_model": "direct",
                "vane_pattern": "checkerboard_swirl",
                "vane_crossflow_mode": "momentum",
                "decay_superposition": "max",
                "pressure_mpa": 15.5,
                "mass_flux": 3500.0,
                "t_inlet_c": 292.0,
                "q_rod_kw_m": 18.0,
                "hot_rod_factor": 1.35,
                "radial_profile": "cosine",
                "radial_peaking_factor": 1.30,
                "radial_power_map": None,
                "axial_profile": "sine",
                "total_power_kw": None,
                "fluid_source": default_fluid,
                "two_phase": True,
                "void_model": "chexal_lellouche",
                "subcooled_boiling": True,
                "solve_fuel": True,
                "h_gap": 10000.0,
                "n_fuel_rings": 10,
                "n_clad_rings": 3,
                "max_outer_iter": 250,
                "tol_pressure": 1e-8,
                "tol_enthalpy": 1e-8,
                "beta_mixing": 0.01,
                "relax_axial_flow": 0.6,
                "relax_crossflow": 0.4,
                "relax_pressure": 0.4,
            },
        },
        {
            "id": "pwr_16x16_kwu",
            "name": "Elemento PWR 16×16 (KWU / Angra 2 — 20 Tubos Guias)",
            "description": (
                "Elemento completo 16×16-20 (Siemens/KWU Konvoi): 236 varetas UO₂ e "
                "20 tubos guias simétricos (289 subcanais, 544 gaps)."
            ),
            "mode": "bundle",
            "defaults": {
                "preset": "pwr_16x16_kwu",
                "n_rods": 16,
                "pitch_mm": 14.3,
                "rod_diameter_mm": 10.75,
                "guide_tube_diameter_mm": 13.70,
                "guide_tube_arrangement": "kwu_16x16",
                "guide_tube_positions": [list(p) for p in KWU_16X16_GUIDE_TUBES],
                "wall_distance_mm": 7.15,
                "boundary_condition": "symmetry",
                "height_m": 3.90,
                "n_z": 24,
                "k_grid_mid": 0.8,
                "spacer_grid_preset": "kwu_16x16",
                "grid_loss_model": "direct",
                "vane_pattern": "checkerboard_swirl",
                "vane_crossflow_mode": "momentum",
                "decay_superposition": "max",
                "pressure_mpa": 15.8,
                "mass_flux": 3400.0,
                "t_inlet_c": 291.3,
                "q_rod_kw_m": 20.5,
                "hot_rod_factor": 1.30,
                "radial_profile": "cosine",
                "radial_peaking_factor": 1.30,
                "radial_power_map": None,
                "axial_profile": "sine",
                "total_power_kw": None,
                "fluid_source": default_fluid,
                "two_phase": True,
                "void_model": "chexal_lellouche",
                "subcooled_boiling": True,
                "solve_fuel": True,
                "h_gap": 10000.0,
                "n_fuel_rings": 10,
                "n_clad_rings": 3,
                "max_outer_iter": 250,
                "tol_pressure": 1e-8,
                "tol_enthalpy": 1e-8,
                "beta_mixing": 0.01,
                "relax_axial_flow": 0.6,
                "relax_crossflow": 0.4,
                "relax_pressure": 0.4,
            },
        },
        {
            "id": "pwr_16x16_westinghouse",
            "name": "Elemento PWR 16×16 (Westinghouse / Angra 1 — 21 Tubos)",
            "description": (
                "Elemento completo 16×16-21: 235 varetas UO₂, 20 tubos guias + "
                "1 tubo de instrumentação (289 subcanais, 544 gaps)."
            ),
            "mode": "bundle",
            "defaults": {
                "preset": "pwr_16x16_westinghouse",
                "n_rods": 16,
                "pitch_mm": 12.32,
                "rod_diameter_mm": 9.50,
                "guide_tube_diameter_mm": 12.01,
                "guide_tube_arrangement": "westinghouse_16x16",
                "guide_tube_positions": [list(p) for p in WESTINGHOUSE_16X16_GUIDE_TUBES],
                "wall_distance_mm": 6.16,
                "boundary_condition": "symmetry",
                "height_m": 3.66,
                "n_z": 24,
                "k_grid_mid": 0.8,
                "spacer_grid_preset": "westinghouse_17x17_no_ifm",
                "grid_loss_model": "direct",
                "vane_pattern": "checkerboard_swirl",
                "vane_crossflow_mode": "momentum",
                "decay_superposition": "max",
                "pressure_mpa": 15.5,
                "mass_flux": 3400.0,
                "t_inlet_c": 288.0,
                "q_rod_kw_m": 18.0,
                "hot_rod_factor": 1.30,
                "radial_profile": "cosine",
                "radial_peaking_factor": 1.30,
                "radial_power_map": None,
                "axial_profile": "sine",
                "total_power_kw": None,
                "fluid_source": default_fluid,
                "two_phase": True,
                "void_model": "chexal_lellouche",
                "subcooled_boiling": True,
                "solve_fuel": True,
                "h_gap": 10000.0,
                "n_fuel_rings": 10,
                "n_clad_rings": 3,
                "max_outer_iter": 250,
                "tol_pressure": 1e-8,
                "tol_enthalpy": 1e-8,
                "beta_mixing": 0.01,
                "relax_axial_flow": 0.6,
                "relax_crossflow": 0.4,
                "relax_pressure": 0.4,
            },
        },
        {
            "id": "pwr_custom",
            "name": "Feixe / Elemento PWR Personalizado",
            "description": (
                "Configure livremente o arranjo (até 20×20, incluindo 16×16 e 17×17), "
                "posições dos tubos guias, geometria e potência."
            ),
            "mode": "bundle",
            "defaults": {
                "preset": "pwr_custom",
                "n_rods": 5,
                "pitch_mm": 12.6,
                "rod_diameter_mm": 9.5,
                "guide_tube_diameter_mm": 12.24,
                "guide_tube_arrangement": "center",
                "guide_tube_positions": [[2, 2]],
                "wall_distance_mm": 6.3,
                "boundary_condition": "symmetry",
                "height_m": 3.66,
                "n_z": 20,
                "k_grid_mid": 0.6,
                "spacer_grid_preset": "legacy_mid",
                "grid_loss_model": "direct",
                "vane_pattern": "checkerboard_swirl",
                "vane_crossflow_mode": "momentum",
                "decay_superposition": "max",
                "pressure_mpa": 15.5,
                "mass_flux": 3500.0,
                "t_inlet_c": 292.0,
                "q_rod_kw_m": 20.0,
                "hot_rod_factor": 1.30,
                "radial_profile": "uniform",
                "radial_peaking_factor": 1.30,
                "radial_power_map": None,
                "axial_profile": "sine",
                "total_power_kw": None,
                "fluid_source": default_fluid,
                "two_phase": True,
                "void_model": "chexal_lellouche",
                "subcooled_boiling": True,
                "solve_fuel": True,
                "h_gap": 10000.0,
                "n_fuel_rings": 10,
                "n_clad_rings": 3,
                "max_outer_iter": 250,
                "tol_pressure": 1e-8,
                "tol_enthalpy": 1e-8,
                "beta_mixing": 0.01,
                "relax_axial_flow": 0.6,
                "relax_crossflow": 0.4,
                "relax_pressure": 0.4,
            },
        },
        {
            "id": "psbt_b5_51121",
            "name": "PSBT Ex. 2 — Feixe 5×5 B5 (Run 5.1121)",
            "description": "Benchmark OECD/NEA 5×5 (36 subcanais, grades espaçadoras, α_exp = 0.1791 em z = 3.177 m).",
            "mode": "psbt_b5",
            "defaults": {
                "preset": "psbt_b5_51121",
                "n_rods": 5,
                "pitch_mm": 12.6,
                "rod_diameter_mm": 9.5,
                "wall_distance_mm": 7.25,
                "height_m": 3.658,
                "n_z": 36,
                "k_grid_mid": 0.0,
                "pressure_mpa": round(PSBT_B5_RUN_5_1121.pressure_pa * 1e-6, 4),
                "mass_flux": round(PSBT_B5_RUN_5_1121.mass_flux, 2),
                "t_inlet_c": round(PSBT_B5_RUN_5_1121.t_inlet_k - 273.15, 2),
                "q_rod_kw_m": round((PSBT_B5_RUN_5_1121.power_w / 3.658 / 25.0) * 1e-3, 3),
                "hot_rod_factor": 1.0,
                "axial_profile": "uniform",
                "total_power_kw": round(PSBT_B5_RUN_5_1121.power_w * 1e-3, 2),
                "fluid_source": default_fluid,
                "two_phase": True,
                "void_model": "chexal_lellouche",
                "subcooled_boiling": True,
                "solve_fuel": True,
                "h_gap": 10000.0,
                "n_fuel_rings": 10,
                "n_clad_rings": 3,
                "max_outer_iter": 250,
                "tol_pressure": 1e-7,
                "tol_enthalpy": 1e-7,
                "beta_mixing": 0.02,
                "relax_axial_flow": 0.6,
                "relax_crossflow": 0.4,
                "relax_pressure": 0.4,
            },
        },
    ]

    for case in PSBT_S1_CASES:
        pid = f"psbt_s1_{case.run_id.replace('.', '')}"
        regime_pt = "Sub-resfriado" if case.regime == "subcooled" else "Saturado"
        catalog.append(
            {
                "id": pid,
                "name": f"PSBT Ex. 1 — Subcanal S1 (Run {case.run_id}, {regime_pt})",
                "description": (
                    f"Benchmark OECD/NEA subcanal central S1 (z_meas = 1.400 m, "
                    f"α_exp = {case.alpha_exp:.3f})."
                ),
                "mode": "psbt_s1",
                "defaults": {
                    "preset": pid,
                    "n_rods": 1,
                    "pitch_mm": 12.6,
                    "rod_diameter_mm": 9.5,
                    "wall_distance_mm": 6.3,
                    "height_m": 1.555,
                    "n_z": 32,
                    "k_grid_mid": 0.0,
                    "pressure_mpa": round(case.pressure_pa * 1e-6, 4),
                    "mass_flux": round(case.mass_flux, 2),
                    "t_inlet_c": round(case.t_inlet_k - 273.15, 2),
                    "q_rod_kw_m": round((case.power_w / 1.555) * 1e-3, 3),
                    "hot_rod_factor": 1.0,
                    "axial_profile": "uniform",
                    "total_power_kw": round(case.power_w * 1e-3, 2),
                    "fluid_source": default_fluid,
                    "two_phase": True,
                    "void_model": "chexal_lellouche",
                    "subcooled_boiling": True,
                    "solve_fuel": False,
                    "h_gap": 10000.0,
                    "n_fuel_rings": 10,
                    "n_clad_rings": 3,
                    "max_outer_iter": 200,
                    "tol_pressure": 1e-8,
                    "tol_enthalpy": 1e-8,
                    "beta_mixing": 0.01,
                    "relax_axial_flow": 0.7,
                    "relax_crossflow": 0.5,
                    "relax_pressure": 0.5,
                },
            }
        )

    return catalog


def get_preset_defaults(preset_id: str) -> dict[str, Any]:
    for item in get_presets_catalog():
        if item["id"] == preset_id:
            return item["defaults"]
    return get_presets_catalog()[0]["defaults"]


@dataclass
class _LastSimulationArtifacts:
    preset: str
    mode: str
    geom: SubchannelGeometry
    state: SubchannelState
    n_rods: int
    pitch_m: float
    wall_distance_m: float
    spec: FuelRodSpec | None
    fstate: FuelRodState | None
    guide_tube_mask: np.ndarray | None = None
    guide_tube_diameter_m: float | None = None


@dataclass
class _StudyJob:
    job_id: str
    spec: OptimizationCaseSpec
    method: str
    dakota_method: str
    pareto_selection: str
    total: int
    n_workers: int
    status: str = "running"  # "running", "done", "cancelled", "error"
    error: str = ""
    cancel_event: threading.Event = field(default_factory=threading.Event)
    cond: threading.Condition = field(default_factory=threading.Condition)
    events: list[dict[str, Any]] = field(default_factory=list)
    result: StudyResult | None = None


class SimulationService:
    """Orquestra execuções do PySubchannel com cache de tabela termodinâmica e exportação VTK."""

    def __init__(self, output_dir: str | Path = "output_vtk") -> None:
        self._backend = NumbaCPUBackend()
        self._fluid_cache: dict[str, FluidTable2D] = {}
        self._lock = threading.Lock()
        self._output_dir = Path(output_dir)
        self._last_artifacts: _LastSimulationArtifacts | None = None
        self._study_jobs: dict[str, _StudyJob] = {}

    @property
    def output_dir(self) -> Path:
        return self._output_dir

    def _get_fluid_table(self, source: str) -> tuple[FluidTable2D, str]:
        requested = source.lower().strip()
        if requested == "iapws" and not is_coolprop_available():
            requested = "analytic"

        with self._lock:
            cached = self._fluid_cache.get(requested)
        if cached is not None:
            return cached, requested

        if requested == "iapws":
            table = build_iapws_table(
                p_min=12.0e6, p_max=17.5e6, n_p=28, h_min=1.05e6, h_max=2.70e6, n_h=166
            )
        else:
            requested = "analytic"
            table = build_analytic_pwr_table(
                p_min=12.0e6, p_max=17.5e6, n_p=28, h_min=1.05e6, h_max=2.70e6, n_h=166
            )

        with self._lock:
            self._fluid_cache[requested] = table
        return table, requested

    def _validate_request(self, req: SimulationRequest) -> None:
        if not (4 <= req.n_z <= 120):
            raise ValueError("n_z deve estar entre 4 e 120.")
        if not (12.1 <= req.pressure_mpa <= 17.4):
            raise ValueError("A pressão de saída deve estar entre 12.1 e 17.4 MPa.")
        if req.mass_flux <= 10.0:
            raise ValueError("O fluxo mássico G deve ser maior que 10 kg/(m²·s).")
        if not (180.0 <= req.t_inlet_c <= 352.0):
            raise ValueError("A temperatura de entrada deve estar entre 180 °C e 352 °C.")
        if req.max_outer_iter < 5 or req.max_outer_iter > 2000:
            raise ValueError("max_outer_iter deve estar entre 5 e 2000.")

        is_s1 = req.preset in _s1_case_map()
        is_b5 = req.preset == "psbt_b5_51121"
        if not is_s1 and not is_b5:
            if not (1 <= req.n_rods <= 20):
                raise ValueError(
                    "n_rods deve estar entre 1 e 20 (suporta elementos completos 16×16 e 17×17)."
                )
            if req.rod_diameter_mm <= 0.0 or req.pitch_mm <= req.rod_diameter_mm:
                raise ValueError("O pitch deve ser estritamente maior que o diâmetro da vareta.")
            if req.wall_distance_mm <= 0.5 * req.rod_diameter_mm:
                raise ValueError("wall_distance deve ser maior que o raio da vareta.")
            if req.guide_tube_diameter_mm is not None and (
                req.guide_tube_diameter_mm <= 0.0
                or req.guide_tube_diameter_mm >= req.pitch_mm
            ):
                raise ValueError(
                    "guide_tube_diameter deve ser positivo e estritamente menor que o pitch."
                )
            gt_positions = _resolve_guide_tube_positions(req)
            build_guide_tube_mask(req.n_rods, guide_tube_positions=gt_positions)
            if req.height_m <= 0.05:
                raise ValueError("A altura ativa deve ser positiva.")
            if req.q_rod_kw_m < 0.0:
                raise ValueError("A potência linear não pode ser negativa.")

        if req.solve_fuel:
            if not (2 <= req.n_fuel_rings <= 40):
                raise ValueError("n_fuel_rings deve estar entre 2 e 40.")
            if not (1 <= req.n_clad_rings <= 15):
                raise ValueError("n_clad_rings deve estar entre 1 e 15.")
            if req.h_gap <= 100.0:
                raise ValueError("h_gap deve ser maior que 100 W/(m²·K).")

    def run_simulation(self, req: SimulationRequest) -> dict[str, Any]:
        """Executa a simulação completa e retorna payload JSON estruturado para visualização."""
        self._validate_request(req)
        t0 = time.perf_counter()

        fluid, actual_fluid_source = self._get_fluid_table(req.fluid_source)
        pressure_pa = req.pressure_mpa * 1.0e6
        t_inlet_k = req.t_inlet_c + 273.15

        # Verifica se temperatura de entrada é sub-resfriada na pressão escolhida
        t_sat_in = float(
            np.interp(
                pressure_pa,
                fluid.p_min + np.arange(fluid.t_sat.shape[0]) * fluid.dp,
                fluid.t_sat,
            )
        )
        if t_inlet_k >= t_sat_in - 0.5:
            raise ValueError(
                f"Temperatura de entrada ({req.t_inlet_c:.1f} °C) está acima ou próxima "
                f"da saturação ({t_sat_in - 273.15:.1f} °C a {req.pressure_mpa:.2f} MPa)."
            )

        h_in = enthalpy_from_pt(fluid, pressure_pa, t_inlet_k)

        s1_map = _s1_case_map()
        benchmark_info: dict[str, Any] | None = None
        q_rod: np.ndarray | None = None
        gt_mask: np.ndarray | None = None
        gt_d_m: float | None = None

        if req.preset in s1_map:
            case = s1_map[req.preset]
            mode = "psbt_s1"
            geom = build_psbt_s1_geometry(n_z=req.n_z)
            n_rods = 0
            pitch_m = 12.60e-3
            rod_d_m = 9.50e-3
            wall_dist_m = 6.30e-3
            total_power_w = (
                req.total_power_kw * 1.0e3 if req.total_power_kw is not None else case.power_w
            )
            q_ch = np.full((geom.n_z, 1), total_power_w / float(geom.z_nodes[-1]), dtype=np.float64)
            solve_fuel = False
        elif req.preset == "psbt_b5_51121":
            mode = "psbt_b5"
            geom = build_psbt_b5_geometry(
                n_z=req.n_z,
                loss_model=req.grid_loss_model,
                vane_pattern=req.vane_pattern,
                decay_superposition=req.decay_superposition,
            )
            n_rods = 5
            pitch_m = 12.60e-3
            rod_d_m = 9.50e-3
            wall_dist_m = 7.25e-3
            gt_mask = np.zeros((5, 5), dtype=np.bool_)
            gt_d_m = rod_d_m
            total_power_w = (
                req.total_power_kw * 1.0e3
                if req.total_power_kw is not None
                else PSBT_B5_RUN_5_1121.power_w
            )
            q_rod, q_ch = build_psbt_b5_power_type_a(geom.n_z, total_power_w)
            solve_fuel = req.solve_fuel
        else:
            mode = "bundle"
            n_rods = req.n_rods
            pitch_m = req.pitch_mm * 1.0e-3
            rod_d_m = req.rod_diameter_mm * 1.0e-3
            gt_d_m = (
                rod_d_m
                if req.guide_tube_diameter_mm is None
                else req.guide_tube_diameter_mm * 1.0e-3
            )
            bc_key = req.boundary_condition.strip().lower()
            wall_dist_m = 0.5 * pitch_m if bc_key == "symmetry" else req.wall_distance_mm * 1.0e-3
            gt_positions = _resolve_guide_tube_positions(req)
            gt_mask = build_guide_tube_mask(n_rods, guide_tube_positions=gt_positions)

            grid_preset_key = req.spacer_grid_preset.strip().lower()
            spacer_grids = get_standard_spacer_grid_bank(
                grid_preset_key,
                height=req.height_m,
                loss_model=req.grid_loss_model,
                vane_pattern=req.vane_pattern,
            )

            geom = build_pwr_square_bundle(
                n_rods=n_rods,
                pitch=pitch_m,
                rod_diameter=rod_d_m,
                height=req.height_m,
                n_z=req.n_z,
                wall_distance=wall_dist_m,
                boundary_condition=bc_key,
                guide_tube_mask=gt_mask,
                guide_tube_diameter=gt_d_m,
                spacer_grids=spacer_grids,
                decay_superposition=req.decay_superposition,
            )
            if grid_preset_key == "legacy_mid" and req.k_grid_mid > 0.0:
                geom.k_grid[geom.n_z // 2, :] = req.k_grid_mid

            z_mid = 0.5 * (geom.z_nodes[:-1] + geom.z_nodes[1:])
            if req.axial_profile == "sine":
                axial = np.sin(np.pi * z_mid / req.height_m)
                axial /= float(np.sum(axial * geom.dz) / max(req.height_m, 1e-12))
            else:
                axial = np.ones(geom.n_z, dtype=np.float64)

            radial_factors = build_radial_power_factors(
                n_rods,
                radial_profile=req.radial_profile,
                guide_tube_mask=gt_mask,
                radial_peaking_factor=req.radial_peaking_factor,
                custom_power_map=req.radial_power_map,
                hot_rod_factor=req.hot_rod_factor,
            )
            q_rod = (
                (req.q_rod_kw_m * 1.0e3)
                * axial[:, None, None]
                * radial_factors[None, :, :]
            )

            q_ch = map_rod_power_to_subchannels(n_rods, q_rod, guide_tube_mask=gt_mask)
            solve_fuel = req.solve_fuel

        state = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
        state.mass_flow[0, :] = req.mass_flux * geom.area
        state.enthalpy[0, :] = h_in
        state.pressure[-1, :] = pressure_pa
        state.linear_power[:, :] = q_ch

        cfg = SolverConfig(
            max_outer_iter=req.max_outer_iter,
            tol_pressure=req.tol_pressure,
            tol_enthalpy=req.tol_enthalpy,
            relax_axial_flow=req.relax_axial_flow,
            relax_crossflow=req.relax_crossflow,
            relax_pressure=req.relax_pressure,
            beta_mixing=req.beta_mixing,
            two_phase=req.two_phase,
            void_model=req.void_model,
            subcooled_boiling=req.subcooled_boiling,
            subcooled_boiling_model=req.subcooled_boiling_model,
            two_phase_mixing_model=req.two_phase_mixing_model,
            beus_theta_m=req.beus_theta_m,
            void_drift_model=req.void_drift_model,
            void_drift_km=req.void_drift_km,
            chf_model=req.chf_model,
            vane_crossflow_mode=req.vane_crossflow_mode,
        )
        metrics = self._backend.solve_steady_state(geom, state, fluid, cfg)

        spec: FuelRodSpec | None = None
        fstate: FuelRodState | None = None
        if solve_fuel and q_rod is not None and n_rods >= 1:
            r_co = 0.5 * rod_d_m
            # Mantém espessura padrão de revestimento/gap proporcional quando diâmetro muda
            scale = rod_d_m / 9.50e-3
            spec = FuelRodSpec(
                r_fuel=4.095e-3 * scale,
                r_clad_inner=4.180e-3 * scale,
                r_clad_outer=r_co,
                h_gap=req.h_gap,
                n_fuel_rings=req.n_fuel_rings,
                n_clad_rings=req.n_clad_rings,
            )
            fstate = solve_bundle_fuel_rods(
                geom,
                state,
                fluid,
                spec,
                q_rod,
                n_rods_side=n_rods,
                guide_tube_mask=gt_mask,
            )

        # Verificação de conservação global (critério obrigatório do PHYSICS_SPEC)
        m_in_tot = float(np.sum(state.mass_flow[0, :]))
        m_planes = np.sum(state.mass_flow, axis=1)
        mass_err = float(np.max(np.abs(m_planes - m_in_tot)) / max(m_in_tot, 1e-12))

        h_in_flux = float(np.sum(state.mass_flow[0, :] * state.enthalpy[0, :]))
        h_out_flux = float(np.sum(state.mass_flow[-1, :] * state.enthalpy[-1, :]))
        q_tot = float(np.sum(state.linear_power * geom.dz[:, None]))
        energy_err = float(
            abs((h_out_flux - h_in_flux) - q_tot) / max(abs(q_tot), abs(h_out_flux), 1.0)
        )

        # Métricas de benchmark PSBT quando aplicável
        if mode == "psbt_s1":
            case = s1_map[req.preset]
            z_meas = 1.400
            alpha_sim = float(np.interp(z_meas, geom.z_nodes, state.void_fraction[:, 0]))
            benchmark_info = {
                "run_id": case.run_id,
                "label": f"PSBT Ex. 1 — S1 (Run {case.run_id})",
                "regime": case.regime,
                "z_meas_m": z_meas,
                "alpha_exp": case.alpha_exp,
                "alpha_sim": alpha_sim,
                "abs_error": alpha_sim - case.alpha_exp,
                "channels": [0],
            }
        elif mode == "psbt_b5":
            central4 = [14, 15, 20, 21]
            alpha_profile = np.mean(state.void_fraction[:, central4], axis=1)
            alpha_sim = float(np.interp(PSBT_B5_RUN_5_1121.z_meas_m, geom.z_nodes, alpha_profile))
            benchmark_info = {
                "run_id": PSBT_B5_RUN_5_1121.run_id,
                "label": "PSBT Ex. 2 — Feixe 5×5 B5 (Run 5.1121)",
                "regime": "bundle_two_phase",
                "z_meas_m": PSBT_B5_RUN_5_1121.z_meas_m,
                "alpha_exp": PSBT_B5_RUN_5_1121.alpha_exp_central4,
                "alpha_sim": alpha_sim,
                "abs_error": alpha_sim - PSBT_B5_RUN_5_1121.alpha_exp_central4,
                "channels": central4,
            }

        with self._lock:
            self._last_artifacts = _LastSimulationArtifacts(
                preset=req.preset,
                mode=mode,
                geom=geom,
                state=state,
                n_rods=n_rods,
                pitch_m=pitch_m,
                wall_distance_m=wall_dist_m,
                spec=spec,
                fstate=fstate,
                guide_tube_mask=gt_mask,
                guide_tube_diameter_m=gt_d_m,
            )

        elapsed_s = time.perf_counter() - t0
        return self._serialize_result(
            req=req,
            mode=mode,
            actual_fluid_source=actual_fluid_source,
            geom=geom,
            state=state,
            spec=spec,
            fstate=fstate,
            n_rods=n_rods,
            pitch_m=pitch_m,
            rod_d_m=rod_d_m,
            wall_dist_m=wall_dist_m,
            gt_mask=gt_mask,
            gt_d_m=gt_d_m,
            metrics=metrics,
            mass_err=mass_err,
            energy_err=energy_err,
            h_in=h_in,
            t_sat_in=t_sat_in,
            q_tot=q_tot,
            benchmark_info=benchmark_info,
            elapsed_s=elapsed_s,
        )

    def export_last_vtk(self) -> dict[str, Any]:
        """Exporta a última simulação em arquivos `.vtu` (ParaView)."""
        with self._lock:
            art = self._last_artifacts
        if art is None:
            raise RuntimeError("Nenhuma simulação foi executada ainda para exportar.")

        if art.mode == "psbt_s1" or art.n_rods < 1:
            raise ValueError(
                "A exportação 3D VTK de feixe está disponível para arranjos com varetas "
                "(ex: PWR 3×3, Personalizado ou PSBT 5×5 B5)."
            )

        self._output_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"gui_{art.preset}"
        sub_path = export_subchannels_vtu(
            self._output_dir / f"{prefix}_subchannels.vtu",
            art.geom,
            art.state,
            n_rods=art.n_rods,
            pitch=art.pitch_m,
            wall_distance=art.wall_distance_m,
        )

        files: list[dict[str, str]] = [
            {
                "kind": "subchannels",
                "filename": sub_path.name,
                "path": str(sub_path.resolve()),
                "download_url": f"/api/download-vtk/{sub_path.name}",
            }
        ]

        if art.spec is not None and art.fstate is not None:
            rod_path = export_fuel_rods_vtu(
                self._output_dir / f"{prefix}_rods.vtu",
                art.geom,
                art.spec,
                art.fstate,
                n_rods=art.n_rods,
                pitch=art.pitch_m,
                wall_distance=art.wall_distance_m,
                n_theta=8 if art.n_rods >= 10 else 12,
                guide_tube_mask=art.guide_tube_mask,
                guide_tube_diameter=art.guide_tube_diameter_m,
            )
            files.append(
                {
                    "kind": "fuel_rods",
                    "filename": rod_path.name,
                    "path": str(rod_path.resolve()),
                    "download_url": f"/api/download-vtk/{rod_path.name}",
                }
            )

        return {"output_dir": str(self._output_dir.resolve()), "files": files}

    def _serialize_result(
        self,
        *,
        req: SimulationRequest,
        mode: str,
        actual_fluid_source: str,
        geom: SubchannelGeometry,
        state: SubchannelState,
        spec: FuelRodSpec | None,
        fstate: FuelRodState | None,
        n_rods: int,
        pitch_m: float,
        rod_d_m: float,
        wall_dist_m: float,
        gt_mask: np.ndarray | None,
        gt_d_m: float | None,
        metrics: dict[str, float],
        mass_err: float,
        energy_err: float,
        h_in: float,
        t_sat_in: float,
        q_tot: float,
        benchmark_info: dict[str, Any] | None,
        elapsed_s: float,
    ) -> dict[str, Any]:
        n_z = geom.n_z
        n_ch = geom.n_ch
        n_side = 1 if mode == "psbt_s1" else (n_rods + 1)

        if mode == "psbt_s1":
            edges = [0.0, pitch_m]
            rod_centers: list[list[float]] = []
            ch_types = ["single"]
            pin_types: list[str] = []
            pin_radii_m: list[float] = []
            gt_pos_out: list[list[int]] = []
            n_guide_tubes = 0
            n_fuel_rods = 0
            eff_gt_d_m = rod_d_m
        else:
            eff_gt_d_m = rod_d_m if gt_d_m is None else gt_d_m
            gt_bool = (
                np.asarray(gt_mask, dtype=np.bool_)
                if gt_mask is not None
                else np.zeros((n_rods, n_rods), dtype=np.bool_)
            )
            edges_arr = np.empty(n_side + 1, dtype=np.float64)
            edges_arr[0] = 0.0
            edges_arr[1] = wall_dist_m
            for c in range(2, n_side):
                edges_arr[c] = wall_dist_m + (c - 1) * pitch_m
            edges_arr[n_side] = wall_dist_m + (n_rods - 1) * pitch_m + wall_dist_m
            edges = [float(v) for v in edges_arr]

            rod_centers = []
            pin_types = []
            pin_radii_m = []
            gt_pos_out = []
            for ry in range(n_rods):
                yc = wall_dist_m + ry * pitch_m
                for rx in range(n_rods):
                    xc = wall_dist_m + rx * pitch_m
                    rod_centers.append([float(xc), float(yc)])
                    if gt_bool[ry, rx]:
                        pin_types.append("guide_tube")
                        pin_radii_m.append(round(0.5 * eff_gt_d_m, 6))
                        gt_pos_out.append([ry, rx])
                    else:
                        pin_types.append("fuel")
                        pin_radii_m.append(round(0.5 * rod_d_m, 6))

            n_guide_tubes = len(gt_pos_out)
            n_fuel_rods = n_rods * n_rods - n_guide_tubes

            ch_types = []
            for iy in range(n_side):
                for ix in range(n_side):
                    is_x = ix == 0 or ix == n_side - 1
                    is_y = iy == 0 or iy == n_side - 1
                    if is_x and is_y:
                        ch_types.append("corner")
                    elif is_x or is_y:
                        ch_types.append("edge")
                    else:
                        ch_types.append("interior")

        z_mid = 0.5 * (geom.z_nodes[:-1] + geom.z_nodes[1:])
        grid_elevs = [
            float(z_mid[n])
            for n in range(n_z)
            if float(np.max(geom.k_grid[n, :])) > 0.0
            or float(np.max(geom.grid_rehme_eps2[n, :])) > 0.0
        ]

        def _mid(arr: np.ndarray) -> np.ndarray:
            return 0.5 * (arr[:-1, :] + arr[1:, :])

        g_node = state.mass_flow / geom.area[None, :]
        g_cell = _mid(g_node)

        def _clean_dnbr(val: float) -> float | None:
            if not math.isfinite(val) or val >= 1.0e6:
                return None
            return round(val, 4)

        dnbr_cell = [
            [_clean_dnbr(float(state.dnbr[n, ch])) for ch in range(n_ch)] for n in range(n_z)
        ]

        finite_dnbr = state.dnbr[np.isfinite(state.dnbr) & (state.dnbr < 1.0e6)]
        min_dnbr = float(np.min(finite_dnbr)) if finite_dnbr.size > 0 else None

        hot_ch = int(np.argmax(state.enthalpy[-1, :]))
        cold_ch = int(np.argmin(state.enthalpy[-1, :]))

        fdh_out = state.f_delta_h[-1, :]
        fdh_ch = int(np.argmax(fdh_out))
        fdh_max = float(fdh_out[fdh_ch])
        fq_flat_idx = int(np.argmax(state.f_q))
        fq_z_idx, fq_ch = divmod(fq_flat_idx, n_ch)
        fq_max = float(state.f_q[fq_z_idx, fq_ch])
        fr_max = float(np.max(state.f_radial))

        fields_cell: dict[str, Any] = {
            "temperature_K": np.round(_mid(state.temperature), 3).tolist(),
            "pressure_MPa": np.round(_mid(state.pressure) * 1e-6, 5).tolist(),
            "pressure_drop_kPa": np.round(_mid(state.pressure_drop_total) * 1e-3, 4).tolist(),
            "pressure_drop_local_kPa": np.round(state.pressure_drop_local * 1e-3, 4).tolist(),
            "pressure_drop_friction_kPa": np.round(
                _mid(state.pressure_drop_friction) * 1e-3, 4
            ).tolist(),
            "loss_coeff_local": np.round(state.loss_coeff_local, 4).tolist(),
            "loss_coeff_cum": np.round(_mid(state.loss_coeff_cum), 4).tolist(),
            "k_grid_eff": np.round(state.k_grid_eff, 4).tolist(),
            "enthalpy_kJ_kg": np.round(_mid(state.enthalpy) * 1e-3, 3).tolist(),
            "density_kg_m3": np.round(_mid(state.density), 3).tolist(),
            "mass_flux_kg_m2s": np.round(g_cell, 2).tolist(),
            "axial_velocity_m_s": np.round(_mid(state.axial_velocity), 4).tolist(),
            "void_fraction": np.round(_mid(state.void_fraction), 5).tolist(),
            "quality_eq": np.round(_mid(state.quality_eq), 5).tolist(),
            "quality_flow": np.round(_mid(state.quality_flow), 5).tolist(),
            "linear_power_kW_m": np.round(state.linear_power * 1e-3, 3).tolist(),
            "f_delta_h": np.round(state.f_delta_h[1:, :], 4).tolist(),
            "f_q": np.round(state.f_q, 4).tolist(),
            "htc_grid_mult": np.round(geom.htc_grid_mult, 4).tolist(),
            "f_chf_grid": np.round(state.f_chf_grid, 4).tolist(),
            "dnbr": dnbr_cell,
        }
        if fstate is not None:
            fields_cell["t_clad_outer_K"] = np.round(state.t_clad_outer, 2).tolist()
            fields_cell["t_fuel_doppler_K"] = np.round(state.t_fuel_avg, 2).tolist()

        fields_node: dict[str, Any] = {
            "temperature_K": np.round(state.temperature, 3).tolist(),
            "pressure_MPa": np.round(state.pressure * 1e-6, 5).tolist(),
            "pressure_drop_kPa": np.round(state.pressure_drop_total * 1e-3, 4).tolist(),
            "pressure_drop_friction_kPa": np.round(
                state.pressure_drop_friction * 1e-3, 4
            ).tolist(),
            "loss_coeff_cum": np.round(state.loss_coeff_cum, 4).tolist(),
            "enthalpy_kJ_kg": np.round(state.enthalpy * 1e-3, 3).tolist(),
            "density_kg_m3": np.round(state.density, 3).tolist(),
            "mass_flux_kg_m2s": np.round(g_node, 2).tolist(),
            "axial_velocity_m_s": np.round(state.axial_velocity, 4).tolist(),
            "void_fraction": np.round(state.void_fraction, 5).tolist(),
            "quality_eq": np.round(state.quality_eq, 5).tolist(),
            "quality_flow": np.round(state.quality_flow, 5).tolist(),
            "f_delta_h": np.round(state.f_delta_h, 4).tolist(),
        }

        fuel_payload: dict[str, Any] | None = None
        hot_rod = 0
        if spec is not None and fstate is not None:
            dr_f = spec.r_fuel / spec.n_fuel_rings
            dr_c = (spec.r_clad_outer - spec.r_clad_inner) / spec.n_clad_rings
            r_nodes_mm = [
                round(((k + 0.5) * dr_f) * 1e3, 4) for k in range(spec.n_fuel_rings)
            ] + [
                round((spec.r_clad_inner + (k + 0.5) * dr_c) * 1e3, 4)
                for k in range(spec.n_clad_rings)
            ]

            # Temperatura bulk média ao redor de cada vareta para anotar o contorno convectivo
            t_bulk_rod = np.empty((n_z, n_rods * n_rods), dtype=np.float64)
            t_mid_ch = _mid(state.temperature)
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

            fuel_payload = {
                "n_rods_side": n_rods,
                "n_rods_tot": n_rods * n_rods,
                "n_fuel_rods": n_fuel_rods,
                "n_guide_tubes": n_guide_tubes,
                "pin_types": pin_types,
                "n_fuel_rings": spec.n_fuel_rings,
                "n_clad_rings": spec.n_clad_rings,
                "r_fuel_mm": round(spec.r_fuel * 1e3, 4),
                "r_clad_inner_mm": round(spec.r_clad_inner * 1e3, 4),
                "r_clad_outer_mm": round(spec.r_clad_outer * 1e3, 4),
                "h_gap": spec.h_gap,
                "r_nodes_mm": r_nodes_mm,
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

        outlet_table: list[dict[str, Any]] = []
        for ch in range(n_ch):
            ch_dnbr = state.dnbr[:, ch]
            ch_fin = ch_dnbr[np.isfinite(ch_dnbr) & (ch_dnbr < 1.0e6)]
            ch_min_dnbr = round(float(np.min(ch_fin)), 3) if ch_fin.size > 0 else None
            outlet_table.append(
                {
                    "ch": ch,
                    "type": ch_types[ch],
                    "m_out_kg_s": round(float(state.mass_flow[-1, ch]), 5),
                    "g_out_kg_m2s": round(float(g_node[-1, ch]), 1),
                    "v_out_m_s": round(float(state.axial_velocity[-1, ch]), 3),
                    "delta_p_kPa": round(float(state.pressure_drop_total[-1, ch] * 1e-3), 3),
                    "k_loss_total": round(float(state.loss_coeff_cum[-1, ch]), 3),
                    "t_out_K": round(float(state.temperature[-1, ch]), 2),
                    "h_out_kJ_kg": round(float(state.enthalpy[-1, ch] * 1e-3), 2),
                    "void_out": round(float(state.void_fraction[-1, ch]), 4),
                    "x_flow_out": round(float(state.quality_flow[-1, ch]), 4),
                    "f_delta_h": round(float(state.f_delta_h[-1, ch]), 4),
                    "f_radial": round(float(state.f_radial[ch]), 4),
                    "f_q_max": round(float(np.max(state.f_q[:, ch])), 4),
                    "min_dnbr": ch_min_dnbr,
                }
            )

        summary: dict[str, Any] = {
            "iterations": int(metrics["iterations"]),
            "res_pressure": float(metrics["res_pressure"]),
            "res_enthalpy": float(metrics["res_enthalpy"]),
            "res_momentum": float(metrics["res_momentum"]),
            "mass_conservation_rel_err": mass_err,
            "energy_conservation_rel_err": energy_err,
            "h_inlet_kJ_kg": round(h_in * 1e-3, 2),
            "t_inlet_K": round(float(np.mean(state.temperature[0, :])), 2),
            "t_sat_K": round(t_sat_in, 2),
            "t_outlet_max_K": round(float(np.max(state.temperature[-1, :])), 2),
            "t_outlet_avg_K": round(float(np.mean(state.temperature[-1, :])), 2),
            "delta_p_kPa": round(
                float(np.mean(state.pressure_drop_total[-1, :]) * 1e-3), 3
            ),
            "delta_p_friction_kPa": round(
                float(np.mean(state.pressure_drop_friction[-1, :]) * 1e-3), 3
            ),
            "k_loss_total_avg": round(float(np.mean(state.loss_coeff_cum[-1, :])), 4),
            "k_loss_total_hot": round(float(state.loss_coeff_cum[-1, hot_ch]), 4),
            "max_velocity_m_s": round(float(np.max(state.axial_velocity)), 4),
            "avg_velocity_out_m_s": round(float(np.mean(state.axial_velocity[-1, :])), 4),
            "total_power_kW": round(q_tot * 1e-3, 2),
            "max_void": round(float(np.max(state.void_fraction)), 5),
            "min_dnbr": round(min_dnbr, 3) if min_dnbr is not None else None,
            "f_delta_h": round(fdh_max, 4),
            "f_delta_h_channel": fdh_ch,
            "f_q": round(fq_max, 4),
            "f_q_channel": int(fq_ch),
            "f_q_z_m": round(float(z_mid[fq_z_idx]), 4),
            "f_radial_max": round(fr_max, 4),
            "max_crossflow_kg_ms": round(
                float(np.max(np.abs(state.cross_flow))) if state.cross_flow.size > 0 else 0.0, 5
            ),
            "hot_channel": hot_ch,
            "cold_channel": cold_ch,
            "hot_rod": hot_rod,
            "max_t_clad_outer_K": (
                round(float(np.max(fstate.t_clad_outer)), 2) if fstate is not None else None
            ),
            "max_t_fuel_centerline_K": (
                round(float(np.max(fstate.t_fuel_centerline)), 2) if fstate is not None else None
            ),
            "max_t_fuel_doppler_K": (
                round(float(np.max(fstate.t_fuel_doppler)), 2) if fstate is not None else None
            ),
        }

        perf_report = evaluate_performance(
            geom,
            state,
            fstate,
            metrics,
            limits=DesignLimits(),
            wall_time_s=elapsed_s,
        )

        return {
            "meta": {
                "preset": req.preset,
                "mode": mode,
                "n_rods": n_rods,
                "n_fuel_rods": n_fuel_rods,
                "n_guide_tubes": n_guide_tubes,
                "guide_tube_arrangement": req.guide_tube_arrangement,
                "boundary_condition": (
                    "wall" if mode != "bundle" else req.boundary_condition.strip().lower()
                ),
                "radial_profile": (
                    "psbt_type_a"
                    if mode == "psbt_b5"
                    else ("single" if mode == "psbt_s1" else req.radial_profile.strip().lower())
                ),
                "n_side": n_side,
                "n_ch": n_ch,
                "n_gap": geom.n_gap,
                "n_z": n_z,
                "pitch_m": pitch_m,
                "rod_diameter_m": rod_d_m,
                "guide_tube_diameter_m": eff_gt_d_m,
                "wall_distance_m": wall_dist_m,
                "height_m": float(geom.z_nodes[-1]),
                "fluid_source": actual_fluid_source,
                "two_phase": req.two_phase,
                "void_model": req.void_model,
                "subcooled_boiling": req.subcooled_boiling,
                "subcooled_boiling_model": req.subcooled_boiling_model,
                "two_phase_mixing_model": req.two_phase_mixing_model,
                "beus_theta_m": req.beus_theta_m,
                "void_drift_model": req.void_drift_model,
                "void_drift_km": req.void_drift_km,
                "solve_fuel": fstate is not None,
                "can_export_vtk": mode != "psbt_s1" and n_rods >= 1,
                "elapsed_s": round(elapsed_s, 3),
                "request": asdict(req),
            },
            "geometry": {
                "z_nodes": np.round(geom.z_nodes, 5).tolist(),
                "z_mid": np.round(z_mid, 5).tolist(),
                "edges_m": [round(v, 6) for v in edges],
                "rod_centers_m": [[round(c[0], 6), round(c[1], 6)] for c in rod_centers],
                "rod_radius_m": round(0.5 * rod_d_m, 6),
                "guide_tube_radius_m": round(0.5 * eff_gt_d_m, 6),
                "pin_types": pin_types,
                "pin_radii_m": pin_radii_m,
                "guide_tube_positions": gt_pos_out,
                "channel_types": ch_types,
                "area_mm2": np.round(geom.area * 1e6, 3).tolist(),
                "dh_mm": np.round(geom.dh * 1e3, 3).tolist(),
                "f_radial": np.round(state.f_radial, 4).tolist(),
                "grid_elevations_m": [round(z, 4) for z in grid_elevs],
            },
            "fields_cell": fields_cell,
            "fields_node": fields_node,
            "fuel": fuel_payload,
            "summary": summary,
            "performance": perf_report.to_flat_dict(),
            "benchmark": benchmark_info,
            "outlet_table": outlet_table,
        }

    # ==================== ESTUDOS PARAMÉTRICOS, OTIMIZAÇÃO E DAKOTA ====================

    def build_case_spec_from_gui(self, payload: dict[str, Any]) -> OptimizationCaseSpec:
        """Traduz a configuração atual da GUI + parâmetros da aba Otimização em `OptimizationCaseSpec`."""
        base_req = SimulationRequest.from_dict(dict(payload.get("base_request") or {}))
        raw_vars = payload.get("variables") or []
        if not isinstance(raw_vars, list) or len(raw_vars) == 0:
            raise ValueError("Selecione ao menos 1 variável para o estudo paramétrico/otimização.")
        if len(raw_vars) > 5:
            raise ValueError("Limite de 5 variáveis simultâneas pela interface web.")

        cat_by_name = {v["name"]: v for v in get_optimization_variables_catalog()}
        variables: list[VariableSpec] = []
        for item in raw_vars:
            vname = str(item.get("name", "")).strip()
            meta = cat_by_name.get(vname, {})
            target = str(item.get("target") or meta.get("target") or "")
            scale = float(item.get("scale", meta.get("scale", 1.0)))
            lower = float(item["lower"])
            upper = float(item["upper"])
            init_val = None if item.get("initial") in (None, "") else float(item["initial"])
            variables.append(
                VariableSpec(
                    name=vname,
                    target=target,
                    lower=lower,
                    upper=upper,
                    initial=init_val,
                    scale=scale,
                )
            )

        raw_objectives = payload.get("objectives")
        responses: list[ResponseSpec] = []
        seen_obj_names: set[str] = set()
        if isinstance(raw_objectives, list) and len(raw_objectives) > 0:
            if len(raw_objectives) > 4:
                raise ValueError("Limite de 4 objetivos simultâneos pela interface web.")
            for obj_item in raw_objectives:
                m_name = str(obj_item.get("metric") or obj_item.get("name") or "").strip()
                if not m_name:
                    continue
                if m_name in seen_obj_names:
                    raise ValueError(f"Objetivo duplicado na configuração: '{m_name}'.")
                seen_obj_names.add(m_name)
                o_sense = str(obj_item.get("sense", "minimize")).strip().lower()
                o_weight = float(obj_item.get("weight", 1.0))
                responses.append(
                    ResponseSpec(
                        name=m_name,
                        metric=m_name,
                        kind="objective",
                        sense=o_sense,
                        weight=o_weight,
                    )
                )
        if not responses:
            # Retrocompatibilidade com payload de objetivo único (`objective` + `sense`)
            obj_metric = str(payload.get("objective", "min_dnbr")).strip()
            obj_sense = str(payload.get("sense", "maximize")).strip().lower()
            seen_obj_names.add(obj_metric)
            responses.append(
                ResponseSpec(name=obj_metric, metric=obj_metric, kind="objective", sense=obj_sense)
            )

        pareto_selection = str(payload.get("pareto_selection", "utopia")).strip().lower()
        lim_raw = payload.get("limits") or {}
        dnbr_min = float(lim_raw.get("dnbr_min", 1.30))
        t_fuel_max = float(lim_raw.get("t_fuel_centerline_max_k", 2800.0))
        t_clad_max = float(lim_raw.get("t_clad_outer_max_k", 650.0))
        dp_max_pa = float(lim_raw.get("delta_p_max_kpa", 300.0)) * 1.0e3
        void_max = float(lim_raw.get("max_void_limit", 0.70))
        vel_max = float(lim_raw.get("max_velocity_m_s", 8.0))

        for cname, cmetric, clb, cub in (
            ("min_dnbr", "min_dnbr", dnbr_min, None),
            ("delta_p_core_pa", "delta_p_core_pa", None, dp_max_pa),
            ("max_t_clad_outer_k", "max_t_clad_outer_k", None, t_clad_max),
        ):
            if cname not in seen_obj_names:
                responses.append(
                    ResponseSpec(
                        name=cname,
                        metric=cmetric,
                        kind="constraint",
                        lower_bound=clb,
                        upper_bound=cub,
                    )
                )
        for extra in ("pec_index", "pumping_power_w", "f_delta_h"):
            if all(r.name != extra for r in responses):
                responses.append(ResponseSpec(name=extra, metric=extra, kind="response"))

        bc = base_req.boundary_condition.strip().lower()
        base_cfg = {
            "assembly": {
                "n_rods": base_req.n_rods,
                "pitch": base_req.pitch_mm * 1.0e-3,
                "rod_diameter": base_req.rod_diameter_mm * 1.0e-3,
                "height": base_req.height_m,
                "n_z": base_req.n_z,
                "wall_distance": None if bc == "symmetry" else base_req.wall_distance_mm * 1.0e-3,
                "boundary_condition": bc,
                "guide_tube_arrangement": base_req.guide_tube_arrangement,
                "guide_tube_positions": base_req.guide_tube_positions,
                "guide_tube_diameter": (
                    None
                    if base_req.guide_tube_diameter_mm is None
                    else base_req.guide_tube_diameter_mm * 1.0e-3
                ),
                "decay_superposition": base_req.decay_superposition,
            },
            "spacer_grids": {
                "preset": base_req.spacer_grid_preset,
                "loss_model": base_req.grid_loss_model,
                "vane_pattern": base_req.vane_pattern,
                "k_grid_mid": base_req.k_grid_mid,
            },
            "operating": {
                "pressure_out": base_req.pressure_mpa * 1.0e6,
                "mass_flux": base_req.mass_flux,
                "t_inlet_k": base_req.t_inlet_c + 273.15,
                "q_rod_avg": base_req.q_rod_kw_m * 1.0e3,
                "axial_profile": base_req.axial_profile,
                "radial_profile": base_req.radial_profile,
                "hot_rod_factor": base_req.hot_rod_factor,
                "radial_peaking_factor": base_req.radial_peaking_factor,
                "radial_power_map": base_req.radial_power_map,
            },
            "fluid": {
                "source": base_req.fluid_source,
                "cache_path": None,
            },
            "solver": {
                "max_outer_iter": base_req.max_outer_iter,
                "tol_pressure": max(base_req.tol_pressure, 1e-7),
                "tol_enthalpy": max(base_req.tol_enthalpy, 1e-7),
                "relax_axial_flow": base_req.relax_axial_flow,
                "relax_crossflow": base_req.relax_crossflow,
                "relax_pressure": base_req.relax_pressure,
                "beta_mixing": base_req.beta_mixing,
                "two_phase": base_req.two_phase,
                "void_model": base_req.void_model,
                "subcooled_boiling": base_req.subcooled_boiling,
                "subcooled_boiling_model": base_req.subcooled_boiling_model,
                "two_phase_mixing_model": base_req.two_phase_mixing_model,
                "beus_theta_m": base_req.beus_theta_m,
                "void_drift_model": base_req.void_drift_model,
                "void_drift_km": base_req.void_drift_km,
                "chf_model": base_req.chf_model,
                "vane_crossflow_mode": base_req.vane_crossflow_mode,
            },
            "fuel": {
                "enabled": base_req.solve_fuel,
                "h_gap": base_req.h_gap,
                "n_fuel_rings": base_req.n_fuel_rings,
                "n_clad_rings": base_req.n_clad_rings,
            },
            "limits": {
                "dnbr_min": dnbr_min,
                "t_fuel_centerline_max_k": t_fuel_max,
                "t_clad_outer_max_k": t_clad_max,
                "delta_p_max_pa": dp_max_pa,
                "max_void_limit": void_max,
                "max_velocity_m_s": vel_max,
            },
        }

        study_name = str(payload.get("name") or f"gui_{base_req.preset}_study").strip()
        return OptimizationCaseSpec(
            name=study_name,
            base_config=base_cfg,
            variables=tuple(variables),
            responses=tuple(responses),
            warm_start=bool(payload.get("warm_start", True)),
            pareto_selection=pareto_selection,
        )

    def start_study(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Inicia um estudo paramétrico/multi-objetivo em thread de fundo com SSE em tempo real."""
        spec = self.build_case_spec_from_gui(payload)
        method = str(payload.get("method", "nsga2" if spec.is_multi_objective else "lhs")).strip().lower()
        dakota_method = str(
            payload.get("dakota_method", "moga" if spec.is_multi_objective else "lhs")
        ).strip().lower()
        pareto_selection = spec.pareto_selection
        n_samples = max(2, min(int(payload.get("n_samples", 16)), 200))
        n_workers = max(1, min(int(payload.get("n_workers", 1)), 8))
        seed = int(payload.get("seed", 42))

        if method == "dakota_external" and not is_dakota_available():
            raise ValueError(
                "Executável externo 'dakota' não encontrado no PATH. "
                "Use 'nsga2', 'lhs', 'grid_2d', 'sweep_1d' ou 'scipy_opt', ou exporte o deck .in."
            )

        fluid_source = str(spec.base_config.get("fluid", {}).get("source", "analytic"))
        fluid, _ = self._get_fluid_table(fluid_source)

        job_id = uuid.uuid4().hex[:12]
        job = _StudyJob(
            job_id=job_id,
            spec=spec,
            method=method,
            dakota_method=dakota_method,
            pareto_selection=pareto_selection,
            total=n_samples,
            n_workers=n_workers,
        )
        with self._lock:
            self._study_jobs[job_id] = job

        def _push(ev: dict[str, Any]) -> None:
            with job.cond:
                job.events.append(ev)
                job.cond.notify_all()

        def _worker() -> None:
            try:
                runner = StudyRunner(fluid=fluid)
                res = runner.run(
                    spec,
                    method=method,
                    n_samples=n_samples,
                    n_workers=n_workers,
                    seed=seed,
                    on_progress=_push,
                    cancel_event=job.cancel_event,
                    dakota_method=dakota_method,
                    pareto_selection=pareto_selection,
                )
                with job.cond:
                    job.result = res
                    job.status = "cancelled" if res.cancelled else "done"
                    job.events.append(
                        {
                            "type": "done",
                            "status": job.status,
                            "n_total": res.n_total,
                            "n_ok": res.n_ok,
                            "n_fail": res.n_fail,
                            "n_feasible": res.n_feasible,
                            "elapsed_s": round(res.elapsed_s, 3),
                            "best": (
                                _record_to_dict(res.best_record)
                                if res.best_record is not None
                                else None
                            ),
                            "pareto": res.pareto.to_dict(),
                        }
                    )
                    job.cond.notify_all()
            except Exception as exc:  # noqa: BLE001
                with job.cond:
                    job.status = "error"
                    job.error = str(exc)
                    job.events.append({"type": "error", "error": str(exc)})
                    job.cond.notify_all()

        thread = threading.Thread(target=_worker, name=f"study-{job_id}", daemon=True)
        thread.start()
        return {
            "job_id": job_id,
            "method": method,
            "total": n_samples,
            "is_multi_objective": spec.is_multi_objective,
            "objectives": [
                {"name": o.name, "metric": o.metric, "sense": o.sense, "weight": o.weight}
                for o in spec.objectives
            ],
            "pareto_selection": pareto_selection,
            "dakota_available": is_dakota_available(),
        }

    def cancel_study(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._study_jobs.get(job_id)
        if job is None:
            raise KeyError(f"Estudo '{job_id}' não encontrado.")
        job.cancel_event.set()
        return {"job_id": job_id, "cancelling": True}

    def get_study_status(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._study_jobs.get(job_id)
        if job is None:
            raise KeyError(f"Estudo '{job_id}' não encontrado.")
        with job.cond:
            recs = [ev["record"] for ev in job.events if ev.get("type") == "evaluation"]
            best = None
            pareto_dict = None
            if job.result is not None:
                if job.result.best_record is not None:
                    best = _record_to_dict(job.result.best_record)
                pareto_dict = job.result.pareto.to_dict()
            elif job.events:
                for ev in reversed(job.events):
                    if best is None and ev.get("best") is not None:
                        best = ev["best"]
                    if pareto_dict is None and ev.get("pareto") is not None:
                        pareto_dict = ev["pareto"]
                    if best is not None and pareto_dict is not None:
                        break
            return {
                "job_id": job.job_id,
                "status": job.status,
                "method": job.method,
                "completed": len(recs),
                "total": job.total,
                "n_ok": sum(1 for r in recs if r["status"] == "OK"),
                "n_fail": sum(1 for r in recs if r["status"] != "OK"),
                "n_feasible": sum(
                    1 for r in recs if r["status"] == "OK" and r["all_constraints_satisfied"]
                ),
                "records": recs,
                "best": best,
                "pareto": pareto_dict,
                "error": job.error,
                "elapsed_s": round(job.result.elapsed_s, 3) if job.result is not None else None,
            }

    def iter_study_events(self, job_id: str) -> Iterator[dict[str, Any]]:
        """Gerador bloqueante para streaming SSE em tempo real de cada avaliação."""
        with self._lock:
            job = self._study_jobs.get(job_id)
        if job is None:
            raise KeyError(f"Estudo '{job_id}' não encontrado.")

        cursor = 0
        while True:
            with job.cond:
                while cursor >= len(job.events) and job.status == "running":
                    job.cond.wait(timeout=1.0)
                    if cursor >= len(job.events) and job.status == "running":
                        yield {"type": "heartbeat"}
                batch = job.events[cursor:]
                cursor = len(job.events)
                is_terminal = job.status != "running"

            for ev in batch:
                yield ev
                if ev.get("type") in ("done", "error"):
                    return
            if is_terminal and cursor >= len(job.events):
                return

    def export_study_artifacts(
        self,
        *,
        job_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Exporta `.yaml`, deck `.in` do Dakota e histórico `.csv` para download na GUI."""
        self._output_dir.mkdir(parents=True, exist_ok=True)
        job: _StudyJob | None = None
        if job_id:
            with self._lock:
                job = self._study_jobs.get(job_id)
        if job is not None:
            spec = job.spec
            dakota_method = job.dakota_method
            samples = job.total
            n_workers = job.n_workers
        elif payload is not None:
            spec = self.build_case_spec_from_gui(payload)
            dakota_method = str(payload.get("dakota_method", "lhs")).strip().lower()
            samples = max(2, int(payload.get("n_samples", 20)))
            n_workers = max(1, int(payload.get("n_workers", 1)))
        else:
            raise ValueError("Informe `job_id` ou `payload` para exportar artefatos Dakota.")

        safe_stem = "".join(c if (c.isalnum() or c in "_-") else "_" for c in spec.name) or "study"
        yaml_name = f"{safe_stem}.yaml"
        deck_name = f"{safe_stem}_dakota.in"
        yaml_path = save_case_spec(spec, self._output_dir / yaml_name)

        deck_txt = generate_dakota_deck(
            spec,
            method=dakota_method,
            samples=samples,
            concurrency=n_workers,
            batch=(n_workers <= 1),
            case_file=yaml_name,
        )
        deck_path = self._output_dir / deck_name
        deck_path.write_text(deck_txt, encoding="utf-8")

        files: list[dict[str, str]] = [
            {
                "kind": "yaml",
                "filename": yaml_name,
                "path": str(yaml_path.resolve()),
                "download_url": f"/api/download-study/{yaml_name}",
            },
            {
                "kind": "dakota_deck",
                "filename": deck_name,
                "path": str(deck_path.resolve()),
                "download_url": f"/api/download-study/{deck_name}",
            },
        ]

        if job is not None:
            snap = self.get_study_status(job.job_id)
            recs = snap["records"]
            pareto_info = snap.get("pareto") or {}
            front_id_set = set(pareto_info.get("front_eval_ids") or [])
            rec_id = pareto_info.get("recommended_eval_id")
            utopia_dists = pareto_info.get("utopia_distances") or {}
            if recs:
                csv_name = f"{safe_stem}_history.csv"
                csv_path = self._output_dir / csv_name
                var_cols = [v.name for v in spec.variables]
                metric_cols = [
                    "min_dnbr",
                    "delta_p_core_pa",
                    "max_t_clad_outer_k",
                    "max_t_fuel_centerline_k",
                    "pumping_power_w",
                    "pec_index",
                    "f_delta_h",
                ]
                header = [
                    "eval_id",
                    "status",
                    "all_constraints_satisfied",
                    "is_pareto",
                    "is_recommended",
                    "utopia_distance",
                    "wall_time_s",
                    *var_cols,
                    *metric_cols,
                    "failure_reason",
                ]
                with csv_path.open("w", encoding="utf-8", newline="") as fh:
                    writer = csv.DictWriter(fh, fieldnames=header)
                    writer.writeheader()
                    for r in recs:
                        eid = str(r["eval_id"])
                        row: dict[str, Any] = {
                            "eval_id": eid,
                            "status": r["status"],
                            "all_constraints_satisfied": int(r["all_constraints_satisfied"]),
                            "is_pareto": int(eid in front_id_set),
                            "is_recommended": int(eid == rec_id),
                            "utopia_distance": utopia_dists.get(eid, ""),
                            "wall_time_s": r["wall_time_s"],
                            "failure_reason": r["failure_reason"],
                        }
                        for vc in var_cols:
                            row[vc] = r["variables"].get(vc, "")
                        for mc in metric_cols:
                            row[mc] = r["metrics"].get(mc, "")
                        writer.writerow(row)
                files.append(
                    {
                        "kind": "csv",
                        "filename": csv_name,
                        "path": str(csv_path.resolve()),
                        "download_url": f"/api/download-study/{csv_name}",
                    }
                )

            if job.result is not None and job.result.pareto.n_front > 0:
                pareto_name = f"{safe_stem}_pareto.csv"
                pareto_path = write_pareto_csv(
                    self._output_dir / pareto_name,
                    spec,
                    job.result.pareto,
                )
                files.append(
                    {
                        "kind": "pareto_csv",
                        "filename": pareto_name,
                        "path": str(pareto_path.resolve()),
                        "download_url": f"/api/download-study/{pareto_name}",
                    }
                )
            elif recs and job.result is None:
                from pysubchannel.optimization.evaluator import EvaluationRecord

                tmp_recs = [
                    EvaluationRecord(
                        eval_id=str(r["eval_id"]),
                        status=str(r["status"]),
                        failure_reason=str(r.get("failure_reason", "")),
                        variables=dict(r.get("variables") or {}),
                        responses=r.get("responses"),
                        metrics=dict(r.get("metrics") or {}),
                        all_constraints_satisfied=bool(r.get("all_constraints_satisfied", False)),
                        wall_time_s=float(r.get("wall_time_s", 0.0)),
                    )
                    for r in recs
                ]
                p_live = compute_pareto_analysis(
                    spec, tmp_recs, selection_method=job.pareto_selection
                )
                if p_live.n_front > 0:
                    pareto_name = f"{safe_stem}_pareto.csv"
                    pareto_path = write_pareto_csv(self._output_dir / pareto_name, spec, p_live)
                    files.append(
                        {
                            "kind": "pareto_csv",
                            "filename": pareto_name,
                            "path": str(pareto_path.resolve()),
                            "download_url": f"/api/download-study/{pareto_name}",
                        }
                    )

        return {"output_dir": str(self._output_dir.resolve()), "files": files}
