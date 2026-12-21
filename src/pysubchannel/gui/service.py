from __future__ import annotations

import copy
import csv
import importlib.util
import json
import math
import os
import tempfile
import threading
import time
import uuid
import zipfile
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import yaml

from pysubchannel import __version__
from pysubchannel.backends.base import SimulationCancelledError, SolverConfig
from pysubchannel.backends.numba_cpu import NumbaCPUBackend
from pysubchannel.benchmarks.psbt import enthalpy_from_pt
from pysubchannel.core.builders import (
    KWU_16X16_GUIDE_TUBES,
    WESTINGHOUSE_16X16_GUIDE_TUBES,
    WESTINGHOUSE_17X17_GUIDE_TUBES,
    PWRAssembly,
    get_standard_guide_tube_positions,
)
from pysubchannel.core.core_map import CoreModel
from pysubchannel.core.database import (
    AssemblyDatabase,
    KineticsDatabase,
    MaterialDatabase,
    SpacerGridDatabase,
)
from pysubchannel.core.fuel import FuelRodSpec, FuelRodState
from pysubchannel.core.geometry import SubchannelGeometry
from pysubchannel.core.grids import SpacerGridSpec, get_standard_spacer_grid_bank
from pysubchannel.core.properties import build_analytic_pwr_table, build_iapws_table
from pysubchannel.core.state import FluidTable2D, SubchannelState
from pysubchannel.gui.workspace import WorkspaceManager
from pysubchannel.gui.yaml_bridge import (
    create_new_case_yaml,
    parse_yaml_for_gui,
    patch_yaml_from_form,
)
from pysubchannel.io.examples_catalog import (
    is_example_file,
    is_path_inside_examples,
    list_examples_by_theme,
    read_db_template_text,
    read_example_text,
    strip_example_flag_from_yaml,
)
from pysubchannel.io.input_file import SimulationInput
from pysubchannel.io.result_store import (
    inspect_checkpoint_compatibility,
    list_result_dirs,
    load_checkpoint_from_source,
    load_result_bundle,
    resolve_result_dir,
    sanitize_case_stem,
    save_result_bundle,
)
from pysubchannel.io.runner import (
    BuiltSimulation,
    build_simulation,
    export_standard_outputs,
)
from pysubchannel.io.schema import InputValidationError
from pysubchannel.io.transient_runner import TransientRunner, TransientRunResult
from pysubchannel.io.vtk_export import (
    export_core_vtu,
    export_fuel_rods_vtu,
    export_multiblock_vtm,
    export_subchannels_vtu,
)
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


def is_pyamg_available() -> bool:
    """Indica se o pacote opcional pyamg (MIT) está disponível no ambiente atual."""
    return importlib.util.find_spec("pyamg") is not None


DEFAULT_HETEROGENEOUS_TYPES_YAML = """\
lta_fino_ifm:
  description: "LTA com varetas 9,144 mm (16NGF/ZIRLO), 11 grades (3 IFMs) e bocal anti-detritos"
  rod_diameter: 9.144 mm
  guide_tube_diameter: 12.04 mm
  lower_nozzle_k: 2.65
  upper_nozzle_k: 1.55
  spacer_grids:
    preset: westinghouse_17x17
    loss_model: rehme
    vane_pattern: checkerboard_swirl
  fuel:
    fuel_material: uo2_inb
    clad_material: zirlo
    r_fuel: 3.922 mm
    r_clad_inner: 4.001 mm
    r_clad_outer: 4.572 mm
    h_gap: 11000 W/(m^2*K)

anomalo_deformado:
  description: "Elemento anômalo com swelling, bowing, bloqueio axial e gap degradado"
  lower_nozzle_k: 2.20
  upper_nozzle_k: 1.45
  rod_diameter_overrides:
    "8,7": 10.40 mm
    "7,8": 10.20 mm
  rod_bowing_offsets:
    "8,7": [0.65 mm, 0.35 mm]
    "9,7": [0.00 mm, -0.45 mm]
  local_blockages:
    - z_center: 1.90 m
      length: 60 mm
      blockage_ratio: 0.45
      subchannels: [[8, 7], [8, 8], [9, 7], [9, 8]]
      description: "Obstrução axial localizada"
  fuel:
    r_fuel: 4.095 mm
    r_clad_inner: 4.180 mm
    r_clad_outer: 4.750 mm
    h_gap: 5500 W/(m^2*K)"""

DEFAULT_HETEROGENEOUS_MAP_SPEC = """\
default       lta_fino_ifm      default
lta_fino_ifm  anomalo_deformado lta_fino_ifm
default       lta_fino_ifm      default"""


def get_databases_catalog() -> dict[str, Any]:
    """Retorna metadados completos dos bancos YAML modulares (`materials`, `spacer_grids`, `assemblies`, `kinetics`)."""
    mdb = MaterialDatabase.default()
    gdb = SpacerGridDatabase.default()
    adb = AssemblyDatabase.default()

    materials_out: list[dict[str, Any]] = []
    for name in mdb.list_names():
        mat = mdb.get(name)
        tc = mat.thermal_conductivity
        materials_out.append(
            {
                "name": mat.name,
                "display_name": mat.display_name,
                "category": mat.category,
                "law": tc.law,
                "t_min": round(tc.t_min, 1),
                "t_max": round(tc.t_max, 1),
                "k_600": round(mat.conductivity(600.0), 3),
                "k_1200": round(mat.conductivity(1200.0), 3),
                "density_ref": round(mat.density_ref, 2),
                "cp_ref": round(mat.cp_ref, 2),
                "alpha_linear": mat.alpha_linear,
                "porosity": tc.porosity if tc.law == "fink_maxwell_eucken" else None,
                "citation": mat.citation,
            }
        )

    rod_presets_out: list[dict[str, Any]] = []
    for pname in mdb.list_fuel_rod_presets():
        pr = mdb.get_fuel_rod_preset(pname)
        rod_presets_out.append(
            {
                "name": pr.name,
                "description": pr.description,
                "r_fuel_mm": round(pr.r_fuel * 1e3, 4),
                "r_clad_inner_mm": round(pr.r_clad_inner * 1e3, 4),
                "r_clad_outer_mm": round(pr.r_clad_outer * 1e3, 4),
                "h_gap": pr.h_gap,
                "fuel_material": pr.fuel_material,
                "clad_material": pr.clad_material,
                "n_fuel_rings": pr.n_fuel_rings,
                "n_clad_rings": pr.n_clad_rings,
            }
        )

    grid_templates_out: list[dict[str, Any]] = []
    for tname in gdb.list_templates():
        rec = gdb.get_template(tname)
        flds = dict(rec.fields)
        if "strap_thickness" in flds and flds["strap_thickness"] is not None:
            flds["strap_thickness_mm"] = round(float(flds["strap_thickness"]) * 1e3, 4)
        if "strap_height" in flds and flds["strap_height"] is not None:
            flds["strap_height_mm"] = round(float(flds["strap_height"]) * 1e3, 3)
        grid_templates_out.append(
            {
                "name": rec.name,
                "description": rec.description,
                "citation": rec.citation,
                "fields": flds,
            }
        )

    grid_banks_out: list[dict[str, Any]] = []
    for bname in gdb.list_banks():
        bk = gdb.get_bank(bname)
        grid_banks_out.append(
            {
                "name": bk.name,
                "description": bk.description,
                "reference_height": bk.reference_height,
                "n_grids": len(bk.entries) if bk.entries else bk.default_n_grids,
            }
        )

    assemblies_out: list[dict[str, Any]] = []
    for aname in adb.list_names():
        a = adb.get(aname)
        assemblies_out.append(
            {
                "name": a.name,
                "description": a.description,
                "n_rods": a.n_rods,
                "pitch_mm": round(a.pitch * 1e3, 3),
                "rod_diameter_mm": round(a.rod_diameter * 1e3, 3),
                "height_m": a.height,
                "n_guide_tubes": len(a.guide_tube_positions),
                "citation": a.citation,
            }
        )

    kdb = KineticsDatabase.default()
    delayed_out = [
        {
            "name": dp.name,
            "display_name": dp.display_name,
            "beta_total": dp.beta_total,
            "beta_pcm": round(dp.beta_total * 1e5, 2),
            "lambda_gen": dp.lambda_gen,
            "n_groups": len(dp.beta_i),
            "citation": dp.citation,
        }
        for dp in (kdb.get_delayed_preset(k) for k in kdb.list_delayed_presets())
    ]
    decay_out = [
        {
            "name": dh.name,
            "display_name": dh.display_name,
            "n_groups": len(dh.lambda_s_inv),
            "q_fission_mev": dh.q_fission_mev,
            "citation": dh.citation,
        }
        for dh in (kdb.get_decay_preset(k) for k in kdb.list_decay_presets())
    ]
    act = kdb.actinides
    return {
        "materials": materials_out,
        "fuel_rod_presets": rod_presets_out,
        "drag_coefficients": gdb.list_drag_table(),
        "grid_templates": grid_templates_out,
        "grid_banks": grid_banks_out,
        "assemblies": assemblies_out,
        "kinetics": {
            "delayed_presets": delayed_out,
            "decay_presets": decay_out,
            "actinides": {
                "lambda_u239": act.lambda_u239,
                "energy_u239_mev": act.energy_u239_mev,
                "lambda_np239": act.lambda_np239,
                "energy_np239_mev": act.energy_np239_mev,
                "default_capture_ratio": act.default_capture_ratio,
                "citation": act.citation,
            },
        },
    }


def read_example_payload(example_id: str) -> dict[str, Any]:
    """Lê um exemplo em `examples/<tema>/` ou template de banco (`db:materials_db`)."""
    key = example_id.strip()
    if key.startswith("db:"):
        stem = key.removeprefix("db:").strip()
        text, path = read_db_template_text(stem)
        return {
            "id": key,
            "path": str(path.resolve()),
            "filename": path.name,
            "kind": "database",
            "is_example": True,
            "yaml": text,
        }
    text, path = read_example_text(key)
    return {
        "id": key,
        "path": str(path.resolve()),
        "filename": path.name,
        "kind": "simulation",
        "is_example": True,
        "yaml": text,
    }


@dataclass
class SimulationRequest:
    """Metadados normalizados derivados de `SimulationInput` para serialização/otimização (sem presets hardcoded)."""

    preset: str = "case"
    n_rods: int = 3
    pitch_mm: float = 12.6
    rod_diameter_mm: float = 9.5
    guide_tube_diameter_mm: float | None = None
    guide_tube_arrangement: str = "none"
    guide_tube_positions: list[list[int]] = field(default_factory=list)
    wall_distance_mm: float = 6.3
    boundary_condition: str = "wall"
    height_m: float = 3.66
    n_z: int = 24
    k_grid_mid: float = 0.8
    spacer_grid_preset: str = "uniform_mv"
    grid_loss_model: str = "direct"
    vane_pattern: str = "checkerboard_swirl"
    vane_crossflow_mode: str = "momentum"
    decay_superposition: str = "max"
    grid_template: str = ""
    grid_strap_thickness_mm: float | None = None
    grid_strap_height_mm: float | None = None
    grid_strap_shape: str = ""
    grid_spring_shape: str = ""
    grid_dimple_shape: str = ""
    grid_eps_strap: float | None = None
    grid_eps_spring: float | None = None
    grid_eps_dimple: float | None = None
    grid_eps_weld_up: float | None = None
    grid_eps_weld_down: float | None = None
    grid_eps_vane: float | None = None
    grid_vane_angle_deg: float | None = None
    grid_vane_drag_type: str = ""
    grid_chun_oh_form_mode: str = ""
    grid_mixing_decay_model: str = ""
    grid_decay_length_mix_dh: float | None = None
    grid_decay_length_vane_dh: float | None = None
    grid_vane_decay_near_weight: float | None = None
    grid_decay_length_vane_near_dh: float | None = None
    grids_db_path: str = ""
    pressure_mpa: float = 15.5
    mass_flux: float = 3200.0
    t_inlet_c: float = 296.0
    q_rod_kw_m: float = 24.0
    hot_rod_factor: float = 1.50
    radial_profile: str = "uniform"
    radial_peaking_factor: float = 1.30
    radial_power_map: list[list[float]] | None = None
    axial_profile: str = "sine"
    total_power_kw: float | None = None
    fluid_source: str = "analytic"
    two_phase: bool = True
    void_model: str = "chexal_lellouche"
    subcooled_boiling: bool = True
    subcooled_boiling_model: str = "bowring"
    two_phase_mixing_model: str = "beus"
    beus_theta_m: float = 5.0
    void_drift_model: str = "none"
    void_drift_km: float = 1.4
    chf_model: str = "epri"
    solve_fuel: bool = True
    fuel_material: str = "uo2_95td"
    clad_material: str = "zircaloy_4"
    fuel_porosity: float | None = None
    materials_db_path: str = ""
    h_gap: float = 10000.0
    n_fuel_rings: int = 10
    n_clad_rings: int = 3
    max_outer_iter: int = 250
    tol_pressure: float = 1e-8
    tol_enthalpy: float = 1e-8
    beta_mixing: float = 0.01
    relax_axial_flow: float = 0.6
    relax_crossflow: float = 0.4
    relax_pressure: float = 0.4
    core_symmetry: str = "quarter"
    core_fidelity: str = "lumped_1ch"
    core_boundary_mode: str = "shared"
    core_inlet_bc_mode: str = "uniform_pressure"
    core_linear_solver: str = "auto"
    core_total_power_mw: float = 3411.0
    core_total_flow_kg_s: float = 17400.0
    core_radial_profile: str = "cosine"
    core_bypass_enabled: bool = True
    core_bypass_flow_fraction: float = 0.05
    core_zoom_assemblies: str = ""
    lower_nozzle_k: float = 1.8
    upper_nozzle_k: float = 1.4
    inlet_blockage_spec: str = ""
    outlet_blockage_spec: str = ""
    spider_insertion_spec: str = ""
    spider_k_seated: float = 2.5
    spider_blockage_seated: float = 0.25
    core_heterogeneous_enabled: bool = False
    core_assembly_types_yaml: str = ""
    core_assembly_type_map_spec: str = ""
    transient_enabled: bool = False
    transient: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimulationRequest:
        defaults = asdict(cls())
        valid_keys = set(defaults.keys())
        filtered = {k: v for k, v in data.items() if k in valid_keys and v is not None}
        defaults.update(filtered)
        return cls(**defaults)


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


def _has_advanced_grid_overrides(req: SimulationRequest) -> bool:
    """Indica se o usuário definiu overrides geométricos/mistura avançados de grade na GUI."""
    return bool(
        req.grid_template
        or req.grid_strap_thickness_mm is not None
        or req.grid_strap_height_mm is not None
        or req.grid_strap_shape
        or req.grid_spring_shape
        or req.grid_dimple_shape
        or req.grid_eps_strap is not None
        or req.grid_eps_spring is not None
        or req.grid_eps_dimple is not None
        or req.grid_eps_weld_up is not None
        or req.grid_eps_weld_down is not None
        or req.grid_eps_vane is not None
        or req.grid_vane_angle_deg is not None
        or req.grid_vane_drag_type
        or req.grid_chun_oh_form_mode
        or req.grid_mixing_decay_model
        or req.grid_decay_length_mix_dh is not None
        or req.grid_decay_length_vane_dh is not None
        or req.grid_vane_decay_near_weight is not None
        or req.grid_decay_length_vane_near_dh is not None
    )


def _apply_advanced_grid_overrides(
    grids: tuple[SpacerGridSpec, ...],
    req: SimulationRequest,
) -> tuple[SpacerGridSpec, ...]:
    """Aplica template e overrides avançados da GUI sobre uma tupla de ``SpacerGridSpec``."""
    if not grids:
        return ()
    db_path = req.grids_db_path.strip() or None
    out: list[SpacerGridSpec] = []
    for g in grids:
        cur = g
        if req.grid_template:
            cur = SpacerGridSpec.from_template(
                req.grid_template,
                g.z_center,
                grids_db_path=db_path,
                loss_model=req.grid_loss_model,
                vane_pattern=req.vane_pattern,
            )
        ovr: dict[str, Any] = {}
        if req.grid_strap_thickness_mm is not None:
            ovr["strap_thickness"] = float(req.grid_strap_thickness_mm) * 1.0e-3
        if req.grid_strap_height_mm is not None:
            ovr["strap_height"] = float(req.grid_strap_height_mm) * 1.0e-3
        if req.grid_strap_shape:
            ovr["strap_shape"] = req.grid_strap_shape
        if req.grid_spring_shape:
            ovr["spring_shape"] = req.grid_spring_shape
        if req.grid_dimple_shape:
            ovr["dimple_shape"] = req.grid_dimple_shape
        if req.grid_eps_strap is not None:
            ovr["eps_strap"] = float(req.grid_eps_strap)
        if req.grid_eps_spring is not None:
            ovr["eps_spring"] = float(req.grid_eps_spring)
        if req.grid_eps_dimple is not None:
            ovr["eps_dimple"] = float(req.grid_eps_dimple)
        if req.grid_eps_weld_up is not None:
            ovr["eps_weld_up"] = float(req.grid_eps_weld_up)
        if req.grid_eps_weld_down is not None:
            ovr["eps_weld_down"] = float(req.grid_eps_weld_down)
        if req.grid_eps_vane is not None:
            ovr["eps_vane"] = float(req.grid_eps_vane)
        if req.grid_vane_angle_deg is not None:
            ovr["vane_angle_deg"] = float(req.grid_vane_angle_deg)
        if req.grid_vane_drag_type:
            ovr["vane_drag_type"] = req.grid_vane_drag_type
        if req.grid_chun_oh_form_mode:
            ovr["chun_oh_form_mode"] = req.grid_chun_oh_form_mode
        if req.grid_mixing_decay_model:
            ovr["mixing_decay_model"] = req.grid_mixing_decay_model
        if req.grid_decay_length_mix_dh is not None:
            ovr["decay_length_mix_dh"] = float(req.grid_decay_length_mix_dh)
        if req.grid_decay_length_vane_dh is not None:
            ovr["decay_length_vane_dh"] = float(req.grid_decay_length_vane_dh)
        if req.grid_vane_decay_near_weight is not None:
            ovr["vane_decay_near_weight"] = float(req.grid_vane_decay_near_weight)
        if req.grid_decay_length_vane_near_dh is not None:
            ovr["decay_length_vane_near_dh"] = float(req.grid_decay_length_vane_near_dh)
        if db_path is not None and cur.grids_db_path != db_path:
            ovr["grids_db_path"] = db_path
        if ovr:
            cur = replace(cur, **ovr)
        out.append(cur)
    return tuple(out)


def _resolve_gui_spacer_grids(
    req: SimulationRequest,
    height_m: float,
) -> tuple[tuple[SpacerGridSpec, ...], bool]:
    """Resolve grades espaçadoras da GUI e retorna ``(grids, use_legacy_mid_k)``."""
    grid_preset_key = req.spacer_grid_preset.strip().lower()
    db_path = req.grids_db_path.strip() or None
    has_adv = _has_advanced_grid_overrides(req)

    if grid_preset_key == "legacy_mid":
        if req.grid_loss_model.strip().lower() == "chun_oh_in" or has_adv:
            base_tpl = req.grid_template or "uniform_mv_default"
            mid_grid = SpacerGridSpec.from_template(
                base_tpl,
                0.5 * height_m,
                grids_db_path=db_path,
                loss_model=req.grid_loss_model,
                k_loss=req.k_grid_mid,
                vane_pattern=req.vane_pattern,
            )
            return _apply_advanced_grid_overrides((mid_grid,), req), False
        return (), True

    grids = get_standard_spacer_grid_bank(
        grid_preset_key,
        height=height_m,
        loss_model=req.grid_loss_model,
        vane_pattern=req.vane_pattern,
        grids_db_path=db_path,
    )
    return _apply_advanced_grid_overrides(grids, req), False


def _grid_spec_to_yaml_item(g: SpacerGridSpec) -> dict[str, Any]:
    """Serializa uma ``SpacerGridSpec`` em dicionário validável de `spacer_grids.items[]`."""
    item: dict[str, Any] = {
        "z_center": round(g.z_center, 5),
        "strap_height": f"{g.strap_height * 1e3:.3f} mm",
        "grid_type": g.grid_type,
        "loss_model": g.loss_model,
        "k_loss": round(g.k_loss, 5),
        "blockage_ratio": round(g.blockage_ratio, 5),
        "eps_strap": round(g.eps_strap, 5),
        "eps_spring": round(g.eps_spring, 5),
        "eps_dimple": round(g.eps_dimple, 5),
        "eps_weld_up": round(g.eps_weld_up, 5),
        "eps_weld_down": round(g.eps_weld_down, 5),
        "eps_vane": round(g.eps_vane, 5),
        "strap_shape": g.strap_shape,
        "spring_shape": g.spring_shape,
        "dimple_shape": g.dimple_shape,
        "vane_drag_type": g.vane_drag_type,
        "chun_oh_form_mode": g.chun_oh_form_mode,
        "vane_pattern": g.vane_pattern,
        "vane_angle_deg": round(g.vane_angle_deg, 3),
        "delta_beta_mv": round(g.delta_beta_mv, 5),
        "mixing_decay_model": g.mixing_decay_model,
        "decay_length_mix_dh": round(g.decay_length_mix_dh, 4),
        "decay_length_vane_dh": round(g.decay_length_vane_dh, 4),
        "vane_decay_near_weight": round(g.vane_decay_near_weight, 4),
        "decay_length_vane_near_dh": round(g.decay_length_vane_near_dh, 4),
        "tdc": round(g.tdc, 5),
    }
    if g.strap_thickness is not None:
        item["strap_thickness"] = f"{g.strap_thickness * 1e3:.4f} mm"
    if g.vane_force_strength > 0.0:
        item["vane_force_strength"] = round(g.vane_force_strength, 5)
    if g.vane_blade_area is not None:
        item["vane_blade_area"] = g.vane_blade_area
    if g.vanes_per_subchannel > 0.0:
        item["vanes_per_subchannel"] = g.vanes_per_subchannel
    return item


def _resolve_material_labels(
    fuel_material: str,
    clad_material: str,
    materials_db_path: str | None = None,
) -> tuple[str, str]:
    """Retorna rótulos legíveis ``(fuel_label, clad_label)`` a partir de ``MaterialDatabase``."""
    try:
        mdb = MaterialDatabase.load(materials_db_path or None)
        f_lbl = mdb.get(fuel_material).display_name
        c_lbl = mdb.get(clad_material).display_name
        return f_lbl, c_lbl
    except Exception:  # noqa: BLE001
        return fuel_material, clad_material


def get_spacer_grid_presets_catalog() -> list[dict[str, str]]:
    """Retorna o catálogo de bancos de grades espaçadoras disponíveis na GUI."""
    return [
        {"id": "legacy_mid", "name": "Grade central única (K_mid)"},
        {"id": "none", "name": "Sem grades espaçadoras"},
        {"id": "uniform_mv", "name": "5 Grades Misturadoras Uniformes (MV)"},
        {"id": "santos_2012_cdtn_5x5", "name": "Santos (2012) CDTN 5×5 (3 grades protótipo ASC — Anexo A)"},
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


def _request_from_simulation_input(sim: SimulationInput, *, preset_label: str) -> SimulationRequest:
    """Gera um ``SimulationRequest`` resumido a partir de um ``SimulationInput`` para metadados da GUI."""
    op = sim.operating
    s = sim.solver
    fu = sim.fuel
    n_rods = 3
    pitch_mm = 12.6
    rod_d_mm = 9.5
    wall_d_mm = 6.3
    height_m = 3.66
    n_z = 16
    bc = "wall"
    gt_arr = "none"
    gt_pos: list[list[int]] = []
    gt_d_mm: float | None = None
    core_sym = "full"
    core_fid = "lumped_1ch"
    core_bmode = "shared"
    core_power_mw = (op.total_power * 1e-6) if op.total_power is not None else 0.0
    core_flow = op.total_mass_flow if op.total_mass_flow is not None else 0.0
    if sim.bundle is not None:
        b = sim.bundle
        n_rods = b.n_rods
        pitch_mm = b.pitch * 1e3
        rod_d_mm = b.rod_diameter * 1e3
        wall_d_mm = (b.wall_distance if b.wall_distance is not None else 0.5 * b.pitch) * 1e3
        height_m = b.height
        n_z = b.n_z
        bc = b.boundary_condition
        gt_arr = b.guide_tube_arrangement
        gt_pos = [list(p) for p in b.guide_tube_positions]
        gt_d_mm = b.guide_tube_diameter * 1e3 if b.guide_tube_diameter is not None else None
    elif sim.core is not None:
        c = sim.core
        n_z = c.n_z
        height_m = c.assembly.height
        core_sym = c.symmetry
        core_fid = "zooming" if c.zoom_assemblies else c.default_fidelity
        core_bmode = c.boundary_mode
    elif sim.psbt is not None:
        n_z = sim.psbt.n_z
        height_m = 3.658 if sim.psbt.benchmark == "b5" else (sim.psbt.height or 1.555)
        n_rods = 5 if sim.psbt.benchmark == "b5" else 1

    return SimulationRequest(
        preset=preset_label,
        n_rods=n_rods,
        pitch_mm=pitch_mm,
        rod_diameter_mm=rod_d_mm,
        guide_tube_diameter_mm=gt_d_mm,
        guide_tube_arrangement=gt_arr,
        guide_tube_positions=gt_pos,
        wall_distance_mm=wall_d_mm,
        boundary_condition=bc,
        height_m=height_m,
        n_z=n_z,
        spacer_grid_preset=sim.spacer_grids.preset,
        grid_loss_model=sim.spacer_grids.loss_model,
        vane_pattern=sim.spacer_grids.vane_pattern,
        vane_crossflow_mode=s.vane_crossflow_mode,
        decay_superposition=sim.spacer_grids.decay_superposition,
        pressure_mpa=op.pressure_out * 1e-6,
        mass_flux=op.mass_flux if op.mass_flux is not None else 3200.0,
        t_inlet_c=op.t_inlet - 273.15,
        q_rod_kw_m=(op.q_rod_avg * 1e-3) if op.q_rod_avg is not None else 0.0,
        hot_rod_factor=op.hot_rod_factor,
        radial_profile=op.radial_profile,
        radial_peaking_factor=op.radial_peaking_factor,
        axial_profile=op.axial_profile,
        total_power_kw=(op.total_power * 1e-3) if op.total_power is not None else None,
        fluid_source=sim.fluid.source,
        two_phase=s.two_phase,
        void_model=s.void_model,
        subcooled_boiling=s.subcooled_boiling,
        subcooled_boiling_model=s.subcooled_boiling_model,
        two_phase_mixing_model=s.two_phase_mixing_model,
        beus_theta_m=s.beus_theta_m,
        void_drift_model=s.void_drift_model,
        void_drift_km=s.void_drift_km,
        chf_model=s.chf_model,
        solve_fuel=fu.enabled,
        fuel_material=fu.fuel_material,
        clad_material=fu.clad_material,
        fuel_porosity=fu.fuel_porosity,
        materials_db_path=fu.materials_db or "",
        grids_db_path=sim.spacer_grids.grids_db or "",
        h_gap=fu.h_gap,
        n_fuel_rings=fu.n_fuel_rings,
        n_clad_rings=fu.n_clad_rings,
        max_outer_iter=s.max_outer_iter,
        tol_pressure=s.tol_pressure,
        tol_enthalpy=s.tol_enthalpy,
        beta_mixing=s.beta_mixing,
        relax_axial_flow=s.relax_axial_flow,
        relax_crossflow=s.relax_crossflow,
        relax_pressure=s.relax_pressure,
        core_symmetry=core_sym,
        core_fidelity=core_fid,
        core_boundary_mode=core_bmode,
        core_inlet_bc_mode=s.inlet_bc_mode,
        core_linear_solver=s.linear_solver,
        core_total_power_mw=core_power_mw,
        core_total_flow_kg_s=core_flow,
        core_radial_profile=op.radial_profile,
        core_heterogeneous_enabled=bool(sim.core is not None and len(sim.core.assembly_types) > 0),
        transient_enabled=bool(sim.transient is not None and sim.transient.enabled),
        transient=sim.to_dict().get("transient") if sim.transient is not None else None,
    )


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
    core_model: CoreModel | None = None
    transient_frames: list[dict[str, Any]] = field(default_factory=list)
    transient_records: list[dict[str, Any]] = field(default_factory=list)
    transient_summary: dict[str, Any] | None = None
    transient_export_dir: Path | None = None


@dataclass
class _SimJob:
    job_id: str
    preset: str
    status: str = "running"
    error: str = ""
    cancel_event: threading.Event = field(default_factory=threading.Event)
    cond: threading.Condition = field(default_factory=threading.Condition)
    events: list[dict[str, Any]] = field(default_factory=list)
    result: dict[str, Any] | None = None


@dataclass
class _StudyJob:
    job_id: str
    spec: OptimizationCaseSpec
    method: str
    dakota_method: str
    pareto_selection: str
    total: int
    n_workers: int
    status: str = "running"
    error: str = ""
    cancel_event: threading.Event = field(default_factory=threading.Event)
    cond: threading.Condition = field(default_factory=threading.Condition)
    events: list[dict[str, Any]] = field(default_factory=list)
    result: StudyResult | None = None


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return path


_INTERNAL_RES_FILES = frozenset(
    {
        "manifest.json",
        "gui_result.json",
        "transient_frames.json",
        "core_drilldowns.json",
        "input_snapshot.yaml",
        "checkpoint.npz",
    }
)


def _sanitize_json_obj(val: Any) -> Any:
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, dict):
        return {k: _sanitize_json_obj(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_obj(v) for v in val]
    return val


def _classify_artifact_file(p: Path) -> tuple[str, str]:
    ext = p.suffix.lower()
    stem = p.stem.lower()
    if ext == ".vtm":
        return "paraview", "vtk_multiblock"
    if ext == ".vtu":
        if "fuel_rod" in stem or stem.endswith("_rods"):
            return "paraview", "vtk_fuel_rods"
        if "core" in stem:
            return "paraview", "vtk_core"
        if "subchannel" in stem:
            return "paraview", "vtk_subchannels"
        return "paraview", "vtk_mesh"
    if ext == ".pvd":
        return "paraview", "vtk_pvd"
    if ext == ".zip" and "pvd" in stem:
        return "paraview", "vtk_pvd_zip"
    if ext == ".csv":
        return "csv", "csv"
    if ext == ".json":
        return "json", "json"
    if ext == ".npz":
        return "npz", "npz"
    return "other", "file"


def _collect_result_artifacts(
    res_dir: Path,
    manifest: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    target = res_dir.resolve()
    candidates: list[Path] = []
    seen: set[str] = set()

    def _add(cand: Path) -> None:
        try:
            rp = cand.resolve()
            if not rp.is_file():
                return
            if rp.name in _INTERNAL_RES_FILES and rp.parent == target:
                return
            key = os.path.normcase(str(rp))
            if key in seen:
                return
            seen.add(key)
            candidates.append(rp)
        except OSError:
            return

    vtk_sub = target / "vtk"
    if vtk_sub.is_dir():
        for p in sorted(vtk_sub.iterdir()):
            if p.suffix.lower() in (".vtm", ".vtu", ".pvd", ".zip", ".csv"):
                _add(p)

    if target.is_dir():
        for p in sorted(target.iterdir()):
            if p.is_file() and p.name not in _INTERNAL_RES_FILES:
                if p.suffix.lower() in (".vtm", ".vtu", ".pvd", ".zip", ".csv", ".json", ".npz"):
                    _add(p)

    if manifest and isinstance(manifest.get("files"), Mapping):
        for raw_v in manifest["files"].values():
            if not isinstance(raw_v, str) or not raw_v.strip():
                continue
            pv = Path(raw_v)
            _add(pv if pv.is_absolute() else (target / pv))

    group_order = {"paraview": 0, "csv": 1, "json": 2, "npz": 3, "other": 4}
    kind_order = {
        "vtk_multiblock": 0,
        "vtk_core": 1,
        "vtk_subchannels": 2,
        "vtk_fuel_rods": 3,
        "vtk_pvd": 4,
        "vtk_pvd_zip": 5,
        "vtk_mesh": 6,
    }
    artifacts: list[dict[str, Any]] = []
    for rp in candidates:
        group, kind = _classify_artifact_file(rp)
        try:
            rel = rp.relative_to(target).as_posix()
        except ValueError:
            rel = rp.name
        try:
            size_b = int(rp.stat().st_size)
        except OSError:
            size_b = 0
        url_p = str(rp).replace("\\", "/")
        artifacts.append(
            {
                "kind": kind,
                "group": group,
                "filename": rp.name,
                "rel_path": rel,
                "path": str(rp),
                "size_bytes": size_b,
                "download_url": f"/api/download-artifact?path={quote(url_p, safe='')}",
            }
        )
    artifacts.sort(
        key=lambda a: (
            group_order.get(str(a["group"]), 9),
            kind_order.get(str(a["kind"]), 9),
            str(a["rel_path"]).lower(),
        )
    )
    return artifacts


def _load_coupling_metadata(res_dir: Path) -> dict[str, Any] | None:
    target = res_dir.resolve()
    summary_candidates = [target / "coupling_summary.json", target.parent / "coupling_summary.json"]
    for cand in summary_candidates:
        if cand.is_file():
            try:
                raw = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    return dict(_sanitize_json_obj(raw))
            except (OSError, json.JSONDecodeError, ValueError):
                continue

    hist_candidates = [target / "coupling_history.csv", target.parent / "coupling_history.csv"]
    for cand in hist_candidates:
        if cand.is_file():
            try:
                rows: list[dict[str, Any]] = []
                with cand.open("r", encoding="utf-8", newline="") as fh:
                    for row in csv.DictReader(fh):
                        parsed_row: dict[str, Any] = {}
                        for k, v in row.items():
                            if v is None or v == "":
                                parsed_row[k] = None
                                continue
                            if v.lower() in ("true", "false"):
                                parsed_row[k] = v.lower() == "true"
                                continue
                            try:
                                fv = float(v)
                                parsed_row[k] = fv if math.isfinite(fv) else None
                            except ValueError:
                                parsed_row[k] = v
                        rows.append(parsed_row)
                if rows:
                    last = rows[-1]
                    return {
                        "source": cand.name,
                        "iterations": len(rows),
                        "k_eff": last.get("k_eff"),
                        "k_eff_std": last.get("k_eff_std"),
                        "converged": bool(last.get("converged", False)),
                        "history": rows,
                    }
            except OSError:
                continue
    return None


def _enrich_loaded_payload(
    payload: dict[str, Any],
    target: Path,
    manifest: Mapping[str, Any] | None,
    result_status: str,
) -> dict[str, Any]:
    payload.setdefault("meta", {})
    payload["meta"]["result_dir"] = str(target)
    payload["meta"]["result_status"] = result_status
    payload["meta"]["artifacts"] = _collect_result_artifacts(target, manifest)
    coup_data = _load_coupling_metadata(target)
    if coup_data is not None and not payload.get("coupling"):
        payload["coupling"] = coup_data
    return payload


def _resolve_target_result_dir(raw_dir: str | Path) -> Path:
    target = Path(raw_dir).expanduser().resolve()
    if target.is_file():
        target = target.parent
    if not target.is_dir():
        raise FileNotFoundError(f"Pasta de resultado não encontrada: '{target}'.")
    if (target / "manifest.json").is_file():
        return target
    nested = list_result_dirs(target, max_depth=1)
    if len(nested) == 1:
        return Path(str(nested[0]["result_dir"])).resolve()
    if len(nested) > 1:
        names = ", ".join(str(r.get("dir_name", "")) for r in nested[:8])
        raise FileNotFoundError(
            f"Foram encontradas múltiplas pastas *_RES em '{target}': {names}. Selecione uma delas diretamente."
        )
    raise FileNotFoundError(
        f"Pasta de resultado válida (com manifest.json) não encontrada em '{target}'."
    )


def _normalize_metrics_dict(raw_metrics: Mapping[str, Any] | None, *, default_converged: bool = True) -> dict[str, float]:
    m = dict(raw_metrics or {})
    return {
        "converged": float(m.get("converged", 1.0 if default_converged else 0.0)),
        "iterations": float(m.get("iterations", 0.0)),
        "res_pressure": float(m.get("res_pressure", 0.0)),
        "res_enthalpy": float(m.get("res_enthalpy", 0.0)),
        "res_momentum": float(m.get("res_momentum", 0.0)),
        "res_plenum": float(m.get("res_plenum", 0.0)),
        "mass_balance_error": float(m.get("mass_balance_error", 0.0)),
        "energy_balance_error": float(m.get("energy_balance_error", 0.0)),
    }


def build_gui_result_from_built_session(
    sim: SimulationInput,
    built: BuiltSimulation,
    *,
    metrics: Mapping[str, Any] | None = None,
    source_kind: str = "yaml",
    elapsed_s: float = 0.0,
    converged_override: bool | None = None,
    coupling_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serializa uma `BuiltSimulation` já resolvida em `gui_result.json` sem rodar o solver."""
    svc = SimulationService(persist_state=False)
    eff_metrics = _normalize_metrics_dict(
        metrics if metrics is not None else built.session.last_metrics,
        default_converged=True if converged_override is None else bool(converged_override),
    )
    if converged_override is not None:
        eff_metrics["converged"] = 1.0 if converged_override else 0.0
    payload, _, _ = svc._build_payload_and_artifacts_from_built(
        sim=sim,
        built=built,
        metrics=eff_metrics,
        source_kind=source_kind,
        t0=time.perf_counter() - max(float(elapsed_s), 0.0),
    )
    if coupling_payload is not None:
        payload["coupling"] = _sanitize_json_obj(coupling_payload)
    return dict(_sanitize_json_obj(payload))


class SimulationService:
    """Orquestra casos YAML em arquivo, resultados `<workdir>/<NOME>_RES/`, IC e acoplamentos."""

    def __init__(
        self,
        workdir: str | Path | None = None,
        *,
        output_dir: str | Path | None = None,
        state_file: Path | None = None,
        persist_state: bool | None = None,
    ) -> None:
        self._backend = NumbaCPUBackend()
        self._fluid_cache: dict[str, FluidTable2D] = {}
        self._lock = threading.Lock()
        eff_wd = workdir if workdir is not None else output_dir
        # Quando testes passam workdir/output_dir explícito sem state_file, não polui ~/.pysubchannel
        eff_persist = (state_file is not None) or (eff_wd is None) if persist_state is None else persist_state
        self.workspace = WorkspaceManager(
            initial_workdir=eff_wd,
            state_file=state_file,
            persist_state=eff_persist,
        )
        self._last_artifacts: _LastSimulationArtifacts | None = None
        self._loaded_transient_frames: list[dict[str, Any]] = []
        self._loaded_transient_records: list[dict[str, Any]] = []
        self._loaded_core_drilldowns: dict[str, dict[str, Any]] = {}
        self._last_result_dir: Path | None = None
        self._allowed_artifact_paths: set[str] = set()
        self._study_jobs: dict[str, _StudyJob] = {}
        self._sim_jobs: dict[str, _SimJob] = {}
        self._active_sim_id: str | None = None

    @property
    def last_result_dir(self) -> Path | None:
        with self._lock:
            return self._last_result_dir

    def is_allowed_artifact_path(self, fpath: Path) -> bool:
        try:
            key = os.path.normcase(str(fpath.resolve()))
        except OSError:
            return False
        with self._lock:
            return key in self._allowed_artifact_paths

    def _remember_artifacts(self, payload: dict[str, Any] | None) -> None:
        keys: set[str] = set()
        if isinstance(payload, dict):
            arts = payload.get("meta", {}).get("artifacts") if isinstance(payload.get("meta"), dict) else None
            if isinstance(arts, list):
                for item in arts:
                    if isinstance(item, dict) and item.get("path"):
                        try:
                            keys.add(os.path.normcase(str(Path(str(item["path"])).resolve())))
                        except OSError:
                            continue
        with self._lock:
            self._allowed_artifact_paths = keys

    @property
    def output_dir(self) -> Path:
        if self._last_result_dir is not None:
            return self._last_result_dir
        return self.workspace.active_result_dir()

    def _vtk_output_dir(self) -> Path:
        if self._last_result_dir is not None:
            return self._last_result_dir / "vtk"
        if self.workspace.active_file is not None:
            return self.workspace.active_result_dir() / "vtk"
        return self.workspace.workdir / "_vtk"

    def _dakota_output_dir(self) -> Path:
        if self._last_result_dir is not None:
            return self._last_result_dir / "dakota"
        if self.workspace.active_file is not None:
            return self.workspace.active_result_dir() / "dakota"
        return self.workspace.workdir / "_dakota"

    def _coupling_output_dir(self) -> Path:
        if self._last_result_dir is not None:
            return self._last_result_dir / "coupling"
        if self.workspace.active_file is not None:
            return self.workspace.active_result_dir() / "coupling"
        return self.workspace.workdir / "_coupling"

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
            table = build_analytic_pwr_table(
                p_min=12.0e6, p_max=17.5e6, n_p=28, h_min=1.05e6, h_max=2.70e6, n_h=166
            )
        with self._lock:
            self._fluid_cache[requested] = table
        return table, requested

    # ==================== BOOTSTRAP, WORKSPACE & ARQUIVOS (v0.5.3) ====================

    def get_bootstrap_payload(self) -> dict[str, Any]:
        return {
            "version": __version__,
            "coolprop_available": is_coolprop_available(),
            "pyamg_available": is_pyamg_available(),
            "dakota_available": is_dakota_available(),
            "databases": get_databases_catalog(),
            "guide_tube_arrangements": get_guide_tube_arrangements_catalog(),
            "spacer_grid_presets": get_spacer_grid_presets_catalog(),
            "optimization_variables": get_optimization_variables_catalog(),
            "examples_by_theme": list_examples_by_theme(),
            "workspace": self.workspace.get_state_dict(),
            "results_in_workdir": self.workspace.list_results(),
            "default_heterogeneous_types_yaml": DEFAULT_HETEROGENEOUS_TYPES_YAML,
            "default_heterogeneous_map_spec": DEFAULT_HETEROGENEOUS_MAP_SPEC,
        }

    def set_workdir(self, path: str | Path) -> dict[str, Any]:
        self.workspace.set_workdir(path)
        return {
            "workspace": self.workspace.get_state_dict(),
            "results_in_workdir": self.workspace.list_results(),
        }

    def new_case(self, kind: str = "bundle") -> dict[str, Any]:
        yaml_text = create_new_case_yaml(kind)
        self.workspace.clear_active_file()
        with self._lock:
            self._last_artifacts = None
            self._loaded_transient_frames = []
            self._loaded_transient_records = []
            self._loaded_core_drilldowns = {}
            self._last_result_dir = None
        parsed = parse_yaml_for_gui(yaml_text)
        return {
            "ok": True,
            "kind": kind,
            "yaml": yaml_text,
            "parsed": parsed,
            "is_example": False,
            "result": None,
            "result_status": "none",
            "result_dir": None,
            "workspace": self.workspace.get_state_dict(),
        }

    def _load_or_reconstruct_result_bundle(
        self,
        res_dir: Path,
        *,
        current_yaml_text: str | None = None,
    ) -> tuple[dict[str, Any], _LastSimulationArtifacts | None]:
        bundle = load_result_bundle(res_dir, current_yaml_text=current_yaml_text)
        reconstructed_art: _LastSimulationArtifacts | None = None
        if bundle["gui_result"] is None:
            snap_yaml = str(bundle.get("input_snapshot_yaml") or "")
            ckpt_path = res_dir / "checkpoint.npz"
            if not snap_yaml.strip() or not ckpt_path.is_file():
                raise ValueError(
                    f"A pasta '{res_dir.name}' não possui gui_result.json nem checkpoint.npz/input_snapshot.yaml para reconstrução."
                )
            sim = SimulationInput.from_yaml(
                snap_yaml,
                source_name=res_dir / "input_snapshot.yaml",
                base_dir=res_dir,
            )
            cached_tbl, cached_src = self._maybe_get_cached_fluid_for_sim(sim)
            built = build_simulation(sim, fluid_table=cached_tbl, fluid_source_label=cached_src)
            ckpt, _ = load_checkpoint_from_source(ckpt_path)
            built.session.restore_checkpoint(ckpt)
            manifest = bundle["manifest"] or {}
            eff_metrics = _normalize_metrics_dict(
                built.session.last_metrics,
                default_converged=bool(manifest.get("converged", True)),
            )
            if "converged" in manifest:
                eff_metrics["converged"] = 1.0 if bool(manifest["converged"]) else 0.0
            payload, reconstructed_art, core_drilldowns = self._build_payload_and_artifacts_from_built(
                sim=sim,
                built=built,
                metrics=eff_metrics,
                source_kind="checkpoint",
                t0=time.perf_counter(),
            )
            payload = dict(_sanitize_json_obj(payload))
            bundle["gui_result"] = payload
            if not bundle["core_drilldowns"] and core_drilldowns:
                bundle["core_drilldowns"] = core_drilldowns
            try:
                (res_dir / "gui_result.json").write_text(
                    json.dumps(payload, ensure_ascii=False, allow_nan=False),
                    encoding="utf-8",
                )
            except OSError:
                pass
        return bundle, reconstructed_art

    def _reconstruct_artifacts_from_result_dir(self, res_dir: Path) -> _LastSimulationArtifacts:
        bundle = load_result_bundle(res_dir)
        snap_yaml = str(bundle.get("input_snapshot_yaml") or "")
        ckpt_path = res_dir / "checkpoint.npz"
        if not snap_yaml.strip() or not ckpt_path.is_file():
            raise RuntimeError(
                "Execute a simulação na sessão atual para exportar arquivos VTK (.vtu)."
            )
        sim = SimulationInput.from_yaml(
            snap_yaml,
            source_name=res_dir / "input_snapshot.yaml",
            base_dir=res_dir,
        )
        cached_tbl, cached_src = self._maybe_get_cached_fluid_for_sim(sim)
        built = build_simulation(sim, fluid_table=cached_tbl, fluid_source_label=cached_src)
        ckpt, _ = load_checkpoint_from_source(ckpt_path)
        built.session.restore_checkpoint(ckpt)
        manifest = bundle["manifest"] or {}
        eff_metrics = _normalize_metrics_dict(
            built.session.last_metrics,
            default_converged=bool(manifest.get("converged", True)),
        )
        _, art, _ = self._build_payload_and_artifacts_from_built(
            sim=sim,
            built=built,
            metrics=eff_metrics,
            source_kind="checkpoint",
            t0=time.perf_counter(),
        )
        if art is None:
            raise RuntimeError(
                "Não foi possível reconstruir artefatos VTK a partir da pasta de resultado."
            )
        return art

    def open_case(self, file_path: str | Path) -> dict[str, Any]:
        target = Path(file_path).expanduser().resolve()
        if not target.is_file():
            raise FileNotFoundError(f"Arquivo de caso não encontrado: '{target}'.")
        yaml_text = target.read_text(encoding="utf-8")
        is_ex = is_example_file(yaml_text, target)
        parsed = parse_yaml_for_gui(yaml_text, base_dir=target.parent, file_path=target)
        self.workspace.set_active_file(target, is_example=is_ex)

        res_dir = resolve_result_dir(target, self.workspace.workdir)
        result_payload: dict[str, Any] | None = None
        result_status = "none"
        manifest: dict[str, Any] | None = None

        with self._lock:
            self._last_artifacts = None
            self._loaded_transient_frames = []
            self._loaded_transient_records = []
            self._loaded_core_drilldowns = {}
            self._last_result_dir = None
            self._allowed_artifact_paths = set()

        if (res_dir / "manifest.json").is_file() and (
            (res_dir / "gui_result.json").is_file() or (res_dir / "checkpoint.npz").is_file()
        ):
            try:
                bundle, rec_art = self._load_or_reconstruct_result_bundle(res_dir, current_yaml_text=yaml_text)
                manifest = bundle["manifest"]
                result_payload = bundle["gui_result"]
                is_stale = bool(bundle["is_stale"])
                result_status = "stale" if is_stale else "loaded"
                if isinstance(result_payload, dict):
                    _enrich_loaded_payload(result_payload, res_dir, manifest, result_status)
                    self._remember_artifacts(result_payload)
                with self._lock:
                    self._last_artifacts = rec_art
                    self._loaded_transient_frames = bundle["transient_frames"]
                    self._loaded_core_drilldowns = bundle["core_drilldowns"]
                    self._last_result_dir = res_dir
                    if isinstance(result_payload, dict) and isinstance(result_payload.get("transient"), dict):
                        self._loaded_transient_records = list(result_payload["transient"].get("records") or [])
            except Exception:  # noqa: BLE001
                result_status = "none"
                result_payload = None

        return {
            "ok": True,
            "path": str(target),
            "filename": target.name,
            "stem": target.stem,
            "is_example": bool(is_ex or parsed.get("is_example", False)),
            "yaml": yaml_text,
            "parsed": parsed,
            "result": result_payload,
            "result_status": result_status,
            "result_dir": str(res_dir),
            "manifest": manifest,
            "workspace": self.workspace.get_state_dict(),
            "results_in_workdir": self.workspace.list_results(),
        }

    def open_case_content(self, filename: str, yaml_text: str) -> dict[str, Any]:
        """Importa conteúdo YAML vindo do navegador (`<input type="file">` / Drag-and-Drop)."""
        clean_name = Path(filename or "caso_importado.yaml").name or "caso_importado.yaml"
        stem = sanitize_case_stem(clean_name)
        is_ex = is_example_file(yaml_text, None)
        parsed = parse_yaml_for_gui(yaml_text, base_dir=self.workspace.workdir)
        self.workspace.clear_active_file()

        res_dir = resolve_result_dir(stem, self.workspace.workdir)
        result_payload: dict[str, Any] | None = None
        result_status = "none"
        manifest: dict[str, Any] | None = None

        with self._lock:
            self._last_artifacts = None
            self._loaded_transient_frames = []
            self._loaded_transient_records = []
            self._loaded_core_drilldowns = {}
            self._last_result_dir = None
            self._allowed_artifact_paths = set()

        if (res_dir / "manifest.json").is_file() and (
            (res_dir / "gui_result.json").is_file() or (res_dir / "checkpoint.npz").is_file()
        ):
            try:
                bundle, rec_art = self._load_or_reconstruct_result_bundle(res_dir, current_yaml_text=yaml_text)
                manifest = bundle["manifest"]
                result_payload = bundle["gui_result"]
                is_stale = bool(bundle["is_stale"])
                result_status = "stale" if is_stale else "loaded"
                if isinstance(result_payload, dict):
                    _enrich_loaded_payload(result_payload, res_dir, manifest, result_status)
                    self._remember_artifacts(result_payload)
                with self._lock:
                    self._last_artifacts = rec_art
                    self._loaded_transient_frames = bundle["transient_frames"]
                    self._loaded_core_drilldowns = bundle["core_drilldowns"]
                    self._last_result_dir = res_dir
                    if isinstance(result_payload, dict) and isinstance(result_payload.get("transient"), dict):
                        self._loaded_transient_records = list(result_payload["transient"].get("records") or [])
            except Exception:  # noqa: BLE001
                result_status = "none"
                result_payload = None

        return {
            "ok": True,
            "path": None,
            "filename": clean_name,
            "stem": stem,
            "imported_from_browser": True,
            "is_example": bool(is_ex or parsed.get("is_example", False)),
            "yaml": yaml_text,
            "parsed": parsed,
            "result": result_payload,
            "result_status": result_status,
            "result_dir": str(res_dir),
            "manifest": manifest,
            "workspace": self.workspace.get_state_dict(),
            "results_in_workdir": self.workspace.list_results(),
        }

    def save_case(self, yaml_text: str) -> dict[str, Any]:
        active = self.workspace.active_file
        if active is None:
            return {
                "ok": False,
                "requires_save_as": True,
                "is_example_protected": False,
                "reason": "Caso ainda não foi salvo. Escolha um arquivo em 'Salvar Como'.",
            }
        if self.workspace.active_is_example or is_example_file(yaml_text, active):
            return {
                "ok": False,
                "requires_save_as": True,
                "is_example_protected": True,
                "reason": "Este arquivo está protegido como exemplo (is_example: true). Use 'Salvar Como' para criar sua cópia editável.",
            }
        _atomic_write_text(active, yaml_text)
        res_dir = resolve_result_dir(active, self.workspace.workdir)
        result_status = "none"
        if (res_dir / "manifest.json").is_file():
            try:
                bundle = load_result_bundle(res_dir, current_yaml_text=yaml_text)
                result_status = "stale" if bundle["is_stale"] else "loaded"
            except Exception:  # noqa: BLE001
                result_status = "none"
        return {
            "ok": True,
            "path": str(active),
            "filename": active.name,
            "is_example": False,
            "result_dir": str(res_dir),
            "result_status": result_status,
            "workspace": self.workspace.get_state_dict(),
        }

    def save_case_as(
        self,
        yaml_text: str,
        target_path: str | Path,
        *,
        keep_as_example: bool = False,
    ) -> dict[str, Any]:
        dst = Path(target_path).expanduser()
        if dst.suffix.lower() not in (".yaml", ".yml", ".json"):
            dst = dst.with_suffix(".yaml")
        dst = dst.resolve()

        if is_path_inside_examples(dst):
            return {
                "ok": False,
                "is_example_protected": True,
                "reason": "Não é permitido gravar ou sobrescrever arquivos dentro da pasta oficial `examples/`. Escolha outra pasta.",
            }
        if dst.is_file() and is_example_file(dst.read_text(encoding="utf-8"), dst):
            return {
                "ok": False,
                "is_example_protected": True,
                "reason": f"O arquivo de destino '{dst.name}' está protegido como exemplo (is_example: true). Escolha outro nome.",
            }

        out_yaml = strip_example_flag_from_yaml(yaml_text, keep_as_example=bool(keep_as_example))
        _atomic_write_text(dst, out_yaml)
        self.workspace.set_active_file(dst, is_example=bool(keep_as_example))
        parsed = parse_yaml_for_gui(out_yaml, base_dir=dst.parent, file_path=dst)

        res_dir = resolve_result_dir(dst, self.workspace.workdir)
        result_payload: dict[str, Any] | None = None
        result_status = "none"
        if (res_dir / "manifest.json").is_file() and (
            (res_dir / "gui_result.json").is_file() or (res_dir / "checkpoint.npz").is_file()
        ):
            try:
                bundle, rec_art = self._load_or_reconstruct_result_bundle(res_dir, current_yaml_text=out_yaml)
                result_payload = bundle["gui_result"]
                result_status = "stale" if bundle["is_stale"] else "loaded"
                if isinstance(result_payload, dict):
                    _enrich_loaded_payload(result_payload, res_dir, bundle["manifest"], result_status)
                    self._remember_artifacts(result_payload)
                with self._lock:
                    self._last_artifacts = rec_art
                    self._loaded_transient_frames = bundle["transient_frames"]
                    self._loaded_core_drilldowns = bundle["core_drilldowns"]
                    self._last_result_dir = res_dir
            except Exception:  # noqa: BLE001
                result_status = "none"
        else:
            with self._lock:
                self._last_result_dir = None
                self._allowed_artifact_paths = set()

        return {
            "ok": True,
            "path": str(dst),
            "filename": dst.name,
            "stem": dst.stem,
            "is_example": bool(keep_as_example),
            "yaml": out_yaml,
            "parsed": parsed,
            "result": result_payload,
            "result_status": result_status,
            "result_dir": str(res_dir),
            "workspace": self.workspace.get_state_dict(),
            "results_in_workdir": self.workspace.list_results(),
        }

    def load_result_dir(self, res_dir: str | Path) -> dict[str, Any]:
        target = _resolve_target_result_dir(res_dir)
        bundle, rec_art = self._load_or_reconstruct_result_bundle(target)
        snap_yaml = bundle["input_snapshot_yaml"]
        parsed = parse_yaml_for_gui(snap_yaml, base_dir=target) if snap_yaml.strip() else None
        result_payload = bundle["gui_result"]
        if isinstance(result_payload, dict):
            _enrich_loaded_payload(result_payload, target, bundle["manifest"], "loaded")
            self._remember_artifacts(result_payload)
        else:
            self._remember_artifacts(None)
        with self._lock:
            self._last_artifacts = rec_art
            self._loaded_transient_frames = bundle["transient_frames"]
            self._loaded_core_drilldowns = bundle["core_drilldowns"]
            self._last_result_dir = target
            if isinstance(result_payload, dict) and isinstance(result_payload.get("transient"), dict):
                self._loaded_transient_records = list(result_payload["transient"].get("records") or [])
        return {
            "ok": True,
            "result_dir": str(target),
            "manifest": bundle["manifest"],
            "yaml": snap_yaml,
            "parsed": parsed,
            "result": result_payload,
            "result_status": "loaded",
        }

    def check_initial_condition(self, source: str, yaml_text: str) -> dict[str, Any]:
        base_dir = self.workspace.active_file.parent if self.workspace.active_file else self.workspace.workdir
        try:
            sim = SimulationInput.from_yaml(yaml_text, source_name="gui_editor.yaml", base_dir=base_dir)
            built = build_simulation(sim)
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "status": "invalid_case",
                "message": f"Não foi possível determinar a malha do caso atual: {exc}",
            }
        g = built.session.geom
        return inspect_checkpoint_compatibility(
            source,
            g.n_z,
            g.n_ch,
            g.n_gap,
            base_dir=base_dir,
        )

    def parse_yaml_case(self, yaml_text: str) -> dict[str, Any]:
        active = self.workspace.active_file
        return parse_yaml_for_gui(
            yaml_text,
            base_dir=active.parent if active is not None else self.workspace.workdir,
            file_path=active,
        )

    def patch_yaml_case(self, base_yaml_text: str, form_state: dict[str, Any]) -> dict[str, Any]:
        active = self.workspace.active_file
        return patch_yaml_from_form(
            base_yaml_text,
            form_state,
            base_dir=active.parent if active is not None else self.workspace.workdir,
        )

    # ==================== EXPORTAÇÕES SOB DEMANDA ====================

    def export_last_vtk(self) -> dict[str, Any]:
        with self._lock:
            art = self._last_artifacts
            res_dir = self._last_result_dir
        if art is None and res_dir is not None:
            art = self._reconstruct_artifacts_from_result_dir(res_dir)
            with self._lock:
                self._last_artifacts = art
        if art is None:
            raise RuntimeError("Execute a simulação na sessão atual para exportar arquivos VTK (.vtu).")

        out_dir = self._vtk_output_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_name = sanitize_case_stem(art.preset)

        def _register_path(p: Path) -> None:
            with self._lock:
                self._allowed_artifact_paths.add(os.path.normcase(str(p.resolve())))

        if art.mode == "core" and art.core_model is not None:
            core_path = export_core_vtu(out_dir / f"{safe_name}_core.vtu", art.core_model, art.state, binary=True)
            _register_path(core_path)
            rel_q = str(core_path.resolve()).replace("\\", "/")
            return {
                "output_dir": str(out_dir.resolve()),
                "files": [
                    {
                        "kind": "core_multiscale",
                        "filename": core_path.name,
                        "path": str(core_path.resolve()),
                        "download_url": f"/api/download-artifact?path={rel_q}",
                    }
                ],
            }

        if art.mode == "psbt_s1" or art.n_rods < 1:
            raise ValueError("A exportação 3D VTK de feixe está disponível para arranjos com varetas.")

        sub_path = export_subchannels_vtu(
            out_dir / f"{safe_name}_subchannels.vtu",
            art.geom,
            art.state,
            n_rods=art.n_rods,
            pitch=art.pitch_m,
            wall_distance=art.wall_distance_m,
            binary=True,
        )
        _register_path(sub_path)
        mb_entries: list[tuple[str, Path]] = [("Subchannels", sub_path)]
        files: list[dict[str, str]] = [
            {
                "kind": "subchannels",
                "filename": sub_path.name,
                "path": str(sub_path.resolve()),
                "download_url": f"/api/download-artifact?path={str(sub_path.resolve()).replace(chr(92), '/')}",
            }
        ]
        if art.spec is not None and art.fstate is not None:
            rod_path = export_fuel_rods_vtu(
                out_dir / f"{safe_name}_rods.vtu",
                art.geom,
                art.spec,
                art.fstate,
                n_rods=art.n_rods,
                pitch=art.pitch_m,
                wall_distance=art.wall_distance_m,
                n_theta=8 if art.n_rods >= 10 else 12,
                guide_tube_mask=art.guide_tube_mask,
                guide_tube_diameter=art.guide_tube_diameter_m,
                binary=True,
            )
            _register_path(rod_path)
            mb_entries.append(("FuelRods", rod_path))
            files.append(
                {
                    "kind": "fuel_rods",
                    "filename": rod_path.name,
                    "path": str(rod_path.resolve()),
                    "download_url": f"/api/download-artifact?path={str(rod_path.resolve()).replace(chr(92), '/')}",
                }
            )
        vtm_path = export_multiblock_vtm(mb_entries, out_dir / f"{safe_name}_paraview.vtm")
        _register_path(vtm_path)
        files.insert(
            0,
            {
                "kind": "vtk_multiblock",
                "filename": vtm_path.name,
                "path": str(vtm_path.resolve()),
                "download_url": f"/api/download-artifact?path={str(vtm_path.resolve()).replace(chr(92), '/')}",
            },
        )
        return {"output_dir": str(out_dir.resolve()), "files": files}

    def get_transient_frame(self, idx: int) -> dict[str, Any]:
        with self._lock:
            art = self._last_artifacts
            frames = art.transient_frames if (art is not None and art.transient_frames) else self._loaded_transient_frames
        if not frames:
            raise RuntimeError("Nenhum resultado transiente disponível.")
        if idx < 0 or idx >= len(frames):
            raise ValueError(f"Índice de frame inválido: {idx}. Intervalo válido: [0, {len(frames) - 1}].")
        return copy.deepcopy(frames[idx])

    def export_transient_artifacts(self, include_pvd: bool = True) -> dict[str, Any]:
        with self._lock:
            art = self._last_artifacts
            records = art.transient_records if (art is not None and art.transient_records) else self._loaded_transient_records
            preset_name = art.preset if art is not None else (self.workspace.active_file.stem if self.workspace.active_file else "transient")
        if not records:
            raise RuntimeError("Nenhum resultado transiente disponível para exportação.")

        out_dir = self._vtk_output_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_name = sanitize_case_stem(preset_name)
        csv_name = f"{safe_name}_timeseries.csv"
        csv_path = out_dir / csv_name
        cols = list(records[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(cols)
            for rec in records:
                writer.writerow(["" if rec.get(c) is None else str(rec.get(c)) for c in cols])

        files: list[dict[str, str]] = [
            {
                "kind": "timeseries_csv",
                "filename": csv_name,
                "path": str(csv_path.resolve()),
                "download_url": f"/api/download-artifact?path={str(csv_path.resolve()).replace(chr(92), '/')}",
            }
        ]
        pvd_dir: Path | None = None
        if art is not None and art.transient_export_dir is not None and art.transient_export_dir.is_dir():
            pvd_dir = art.transient_export_dir
        elif self._last_result_dir is not None and (self._last_result_dir / "vtk").is_dir():
            pvd_dir = self._last_result_dir / "vtk"
        if include_pvd and pvd_dir is not None:
            pvd_files = [p for p in sorted(pvd_dir.glob("*")) if p.suffix.lower() in (".pvd", ".vtu", ".csv")]
            if any(p.suffix.lower() == ".pvd" for p in pvd_files):
                zip_name = f"{safe_name}_pvd.zip"
                zip_path = out_dir / zip_name
                with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    for p in pvd_files:
                        zf.write(p, arcname=p.name)
                files.append(
                    {
                        "kind": "vtk_pvd_zip",
                        "filename": zip_name,
                        "path": str(zip_path.resolve()),
                        "download_url": f"/api/download-artifact?path={str(zip_path.resolve()).replace(chr(92), '/')}",
                    }
                )
        return {"output_dir": str(out_dir.resolve()), "files": files}

    # ==================== EXECUÇÃO UNIFICADA DE CASO YAML ====================

    def _maybe_get_cached_fluid_for_sim(self, sim: SimulationInput) -> tuple[FluidTable2D | None, str | None]:
        fl = sim.fluid
        if (
            fl.source not in ("auto", "iapws", "analytic")
            or fl.cache_path is not None
            or fl.constant_properties
            or fl.p_min is not None
            or fl.p_max is not None
            or fl.h_min is not None
            or fl.h_max is not None
        ):
            return None, None
        p_out = sim.operating.pressure_out
        t_in = sim.operating.t_inlet
        if not (12.05e6 <= p_out <= 17.45e6 and t_in >= 523.15):
            return None, None
        want = "iapws" if fl.source in ("auto", "iapws") else "analytic"
        if fl.source == "iapws" and not is_coolprop_available():
            return None, None
        return self._get_fluid_table(want)

    def run_yaml_text(
        self,
        yaml_text: str,
        *,
        case_file: str | Path | None = None,
        save_results: bool = True,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        log_callback: Callable[[str, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        eff_file = Path(case_file).resolve() if case_file is not None else self.workspace.active_file
        base_dir = eff_file.parent if eff_file is not None else self.workspace.workdir
        sim = SimulationInput.from_yaml(
            yaml_text,
            source_name=eff_file or "gui_editor.yaml",
            base_dir=base_dir,
            source_path=eff_file,
        )
        return self._run_simulation_input(
            sim,
            yaml_text=yaml_text,
            case_file=eff_file,
            save_results=save_results,
            source_kind="yaml",
            progress_callback=progress_callback,
            log_callback=log_callback,
            cancel_event=cancel_event,
        )

    def _run_simulation_input(
        self,
        sim: SimulationInput,
        *,
        yaml_text: str,
        case_file: Path | None,
        save_results: bool,
        source_kind: str,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        log_callback: Callable[[str, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        def _log(level: str, msg: str) -> None:
            if log_callback is not None:
                log_callback(level, msg)

        def _clean_json(val: Any) -> Any:
            if isinstance(val, float):
                return val if math.isfinite(val) else None
            if isinstance(val, dict):
                return {k: _clean_json(v) for k, v in val.items()}
            if isinstance(val, (list, tuple)):
                return [_clean_json(v) for v in val]
            return val

        t0 = time.perf_counter()
        is_trans = bool(sim.transient is not None and sim.transient.enabled)
        stem = sanitize_case_stem(case_file or sim.case.name)
        res_dir = resolve_result_dir(case_file or sim.case.name, self.workspace.workdir)
        _log("info", f"Caso validado: '{sim.case.name}', modo='{sim.mode}', transiente={is_trans}.")

        use_cache = not (
            is_trans
            and sim.transient is not None
            and (sim.transient.pressure_out is not None or sim.transient.t_inlet is not None)
        )
        cached_tbl, cached_src = self._maybe_get_cached_fluid_for_sim(sim) if use_cache else (None, None)
        built = build_simulation(sim, fluid_table=cached_tbl, fluid_source_label=cached_src)
        _log("info", f"Tabela termodinâmica pronta: {built.actual_fluid_source.upper()}.")
        if cancel_event is not None and cancel_event.is_set():
            raise SimulationCancelledError("Simulação interrompida pelo usuário após compilação.")

        geom = built.session.geom
        iter_cb = (
            self._build_iteration_monitor(progress_callback, log_callback)
            if (progress_callback is not None or log_callback is not None)
            else None
        )
        ic_info: dict[str, Any] | None = None
        trans_res: TransientRunResult | None = None
        trans_export_dir: Path | None = None

        if is_trans and built.schedule_bundle is not None:
            assert built.m_in_base is not None and built.h_in_base is not None and built.q_ch_base is not None
            if sim.outputs.vtk_pvd:
                trans_export_dir = res_dir / "vtk"
            if built.initial_condition_checkpoint is not None:
                _log("info", f"Condição inicial (transiente): {built.initial_condition_checkpoint}")
            _log(
                "info",
                f"Iniciando marcha transiente [{built.schedule_bundle.t_start:.2f}, {built.schedule_bundle.t_end:.2f}] s "
                f"(dt={built.schedule_bundle.dt:.3f} s, {geom.n_ch} canais, {geom.n_z} planos).",
            )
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
                    output_dir=trans_export_dir,
                    prefix=stem,
                    write_timeseries_csv=False,
                    write_vtk_pvd=bool(sim.outputs.vtk_pvd),
                    vtk_binary=bool(sim.outputs.vtk_binary),
                    vtk_fuel_rods=bool(sim.outputs.vtk_fuel_rods),
                    max_snapshots=25 if (geom.n_z * geom.n_ch > 3000) else 60,
                    capture_full_fields=True,
                    progress_callback=iter_cb,
                    cancel_event=cancel_event,
                )
                metrics = dict(built.session.last_metrics)
            finally:
                if built.schedule_bundle.power_3d_schedule is not None:
                    built.schedule_bundle.power_3d_schedule.close()
        else:
            if built.initial_condition_checkpoint is not None:
                cp_ic, _ = load_checkpoint_from_source(built.initial_condition_checkpoint)
                ic_info = built.session.apply_initial_condition(
                    cp_ic,
                    allow_axial_interpolation=built.initial_condition_allow_axial_interp,
                    reset_time=True,
                    for_transient=False,
                )
                _log(
                    "info",
                    f"Warm-start aplicado de '{built.initial_condition_checkpoint.name}' "
                    f"(interp_axial={ic_info['interpolated_axial']}, n_z: {ic_info['src_n_z']}→{ic_info['dst_n_z']}).",
                )
            _log(
                "info",
                f"Malha compilada: {geom.n_ch} canais, {geom.n_gap} gaps, {geom.n_z} planos "
                f"({geom.n_z * geom.n_ch:,} incógnitas). Iniciando solver SIMPLE...",
            )
            metrics = built.session.solve_monitored(
                progress_callback=iter_cb,
                cancel_event=cancel_event,
            )

        trans_frames: list[dict[str, Any]] = []
        trans_records: list[dict[str, Any]] = []
        trans_summary: dict[str, Any] | None = None
        if trans_res is not None:
            trans_summary = _clean_json(trans_res.to_summary_dict())
            trans_records = [_clean_json(dict(r)) for r in trans_res.records]
            slot_by_idx = (
                {sl.slot_index: sl for sl in built.core_model.assembly_slots}
                if built.core_model is not None
                else {}
            )
            for sn in trans_res.snapshots:
                core_assy_rows: list[dict[str, Any]] | None = None
                if built.core_model is not None and sn.assembly_summaries:
                    core_assy_rows = [
                        {
                            "slot_index": s.slot_index,
                            "ay": s.ay,
                            "ax": s.ax,
                            "fidelity": s.fidelity,
                            "assembly_type": s.assembly_type,
                            "assembly_type_id": int(slot_by_idx[s.slot_index].assembly_type_id),
                            "power_MW": round(s.power_w * 1e-6, 3),
                            "mass_flow_in_kg_s": round(s.mass_flow_in_kg_s, 3),
                            "mass_flow_out_kg_s": round(s.mass_flow_out_kg_s, 3),
                            "t_in_avg_K": round(s.t_in_avg_k, 2),
                            "t_out_avg_K": round(s.t_out_avg_k, 2),
                            "t_out_max_K": round(s.t_out_max_k, 2),
                            "max_void": round(s.max_void, 4),
                            "min_dnbr": round(s.min_dnbr, 3) if s.min_dnbr < 1e5 else None,
                            "f_delta_h_max": round(s.f_delta_h_max, 4),
                            "delta_p_kPa": round(s.delta_p_pa * 1e-3, 3),
                            "max_t_fuel_centerline_K": round(s.max_t_fuel_centerline_k, 1),
                            "max_t_clad_outer_K": round(s.max_t_clad_outer_k, 2),
                            "spider_insertion": round(s.spider_insertion, 3),
                            "has_inlet_blockage": s.has_inlet_blockage,
                            "has_outlet_blockage": s.has_outlet_blockage,
                            "has_axial_blockage": s.has_axial_blockage,
                        }
                        for s in sn.assembly_summaries
                    ]
                frame_doc: dict[str, Any] = {
                    "t_s": sn.t_s,
                    "step": sn.step,
                    "kpis": dict(sn.kpis),
                    "outlet_temp_k": sn.outlet_temp_k,
                    "outlet_void": sn.outlet_void,
                    "hot_z_m": sn.hot_z_m,
                    "hot_temp_k": sn.hot_temp_k,
                    "hot_void": sn.hot_void,
                    "hot_dnbr": sn.hot_dnbr,
                    "assembly_summaries": [asdict(a) for a in sn.assembly_summaries],
                    "is_summary_only": sn.is_summary_only,
                    "fields_cell": sn.fields_cell,
                    "fields_node": sn.fields_node,
                    "fuel": sn.fuel_frame,
                }
                if core_assy_rows is not None:
                    frame_doc["core_assemblies"] = core_assy_rows
                trans_frames.append(_clean_json(frame_doc))

        payload, _, core_drilldowns = self._build_payload_and_artifacts_from_built(
            sim=sim,
            built=built,
            metrics=metrics,
            source_kind=source_kind,
            t0=t0,
            trans_res=trans_res,
            trans_frames=trans_frames,
            trans_records=trans_records,
            trans_summary=trans_summary,
            trans_export_dir=trans_export_dir,
            log_callback=log_callback,
        )

        converged_ok = bool(payload.get("summary", {}).get("converged", False))
        if save_results:
            exported_extra: dict[str, Path] = {}
            o = sim.outputs
            if o.vtk or o.outlet_csv or o.axial_csv or o.summary_json:
                asm_sums = (
                    tuple(
                        built.core_model.summarize_by_assembly(
                            built.session.state, built.session.fuel_state
                        )
                    )
                    if built.core_model is not None
                    else ()
                )
                exported_extra = export_standard_outputs(
                    res_dir,
                    prefix=stem,
                    geom=built.session.geom,
                    state=built.session.state,
                    fuel_spec=built.fuel_spec,
                    fuel_state=built.session.fuel_state,
                    core_model=built.core_model,
                    assembly_summaries=asm_sums,
                    n_rods_vtk=built.n_rods_vtk,
                    pitch_vtk=built.pitch_vtk,
                    wall_distance_vtk=built.wall_distance_vtk,
                    guide_tube_mask=built.session.guide_tube_mask,
                    guide_tube_diameter_vtk=built.guide_tube_diameter_vtk,
                    write_vtk=bool(o.vtk),
                    vtk_binary=bool(o.vtk_binary),
                    vtk_fuel_rods=bool(o.vtk_fuel_rods),
                    write_outlet_csv=bool(o.outlet_csv),
                    write_axial_csv=bool(o.axial_csv),
                )
                if o.summary_json:
                    sum_path = res_dir / f"{stem}_summary.json"
                    exported_extra["summary_json"] = sum_path
                    perf_sum = evaluate_performance(
                        built.session.geom,
                        built.session.state,
                        built.session.fuel_state,
                        _normalize_metrics_dict(metrics, default_converged=converged_ok),
                        limits=built.limits,
                        wall_time_s=time.perf_counter() - t0,
                    )
                    sum_doc = _sanitize_json_obj(
                        {
                            "pysubchannel_version": __version__,
                            "case": {"name": sim.case.name, "mode": sim.mode},
                            "performance": perf_sum.to_flat_dict(),
                            "summary": payload.get("summary", {}),
                            "exported_files": {k: str(v) for k, v in exported_extra.items()},
                        }
                    )
                    sum_path.write_text(
                        json.dumps(sum_doc, indent=2, ensure_ascii=False, allow_nan=False),
                        encoding="utf-8",
                    )

            _enrich_loaded_payload(payload, res_dir, {"files": {k: str(v) for k, v in exported_extra.items()}}, "saved")
            payload = dict(_sanitize_json_obj(payload))
            save_result_bundle(
                res_dir,
                case_stem=stem,
                case_name=sim.case.name,
                case_file=case_file,
                yaml_text=yaml_text,
                session=built.session,
                mode=sim.mode,
                is_transient=is_trans,
                converged=converged_ok,
                t_final_s=float(built.session.time),
                gui_payload=payload,
                transient_frames=trans_frames if trans_frames else None,
                core_drilldowns=core_drilldowns if core_drilldowns else None,
                extra_files=exported_extra if exported_extra else None,
            )
            with self._lock:
                self._last_result_dir = res_dir
                self._loaded_transient_frames = trans_frames
                self._loaded_transient_records = trans_records
                self._loaded_core_drilldowns = core_drilldowns
            self._remember_artifacts(payload)
            _log("ok", f"Resultados salvos em '{res_dir}'.")
            if exported_extra.get("vtk_multiblock"):
                _log("ok", f"ParaView MultiBlock: '{exported_extra['vtk_multiblock']}'.")
            elif exported_extra.get("vtk_core"):
                _log("ok", f"ParaView Core VTU: '{exported_extra['vtk_core']}'.")

        if ic_info is not None:
            payload.setdefault("meta", {})
            payload["meta"]["initial_condition"] = ic_info
        return payload

    def _build_payload_and_artifacts_from_built(
        self,
        *,
        sim: SimulationInput,
        built: BuiltSimulation,
        metrics: Mapping[str, Any],
        source_kind: str,
        t0: float,
        trans_res: TransientRunResult | None = None,
        trans_frames: list[dict[str, Any]] | None = None,
        trans_records: list[dict[str, Any]] | None = None,
        trans_summary: dict[str, Any] | None = None,
        trans_export_dir: Path | None = None,
        log_callback: Callable[[str, str], None] | None = None,
    ) -> tuple[dict[str, Any], _LastSimulationArtifacts | None, dict[str, dict[str, Any]]]:
        t_frames = trans_frames or []
        t_records = trans_records or []
        stem = sanitize_case_stem(sim.source_path or sim.case.name)
        preset_label = sim.case.name or stem
        req_meta = _request_from_simulation_input(sim, preset_label=preset_label)
        geom = built.session.geom
        eff_metrics = _normalize_metrics_dict(metrics)
        core_drilldowns: dict[str, dict[str, Any]] = {}
        artifacts: _LastSimulationArtifacts | None = None

        if sim.mode == "core" and built.core_model is not None:
            payload = self._package_core_payload(
                req=req_meta,
                core_model=built.core_model,
                state=built.session.state,
                spec=built.fuel_spec,
                fstate=built.session.fuel_state,
                metrics=eff_metrics,
                actual_fluid_source=built.actual_fluid_source,
                t_sat_in=built.t_sat_out_k,
                t0=t0,
                source_kind=source_kind,
                case_name=sim.case.name,
                log_callback=None if (trans_res is not None and not trans_res.converged_all) else log_callback,
            )
            if built.core_model.n_assemblies <= 60:
                for slot in built.core_model.assembly_slots:
                    try:
                        core_drilldowns[f"{slot.ay},{slot.ax}"] = self.get_last_core_assembly_drilldown(slot.ay, slot.ax)
                    except Exception:  # noqa: BLE001
                        continue
            with self._lock:
                artifacts = self._last_artifacts
                if artifacts is not None and trans_res is not None and trans_summary is not None:
                    artifacts.transient_frames = t_frames
                    artifacts.transient_records = t_records
                    artifacts.transient_summary = trans_summary
                    artifacts.transient_export_dir = trans_export_dir
            if trans_res is not None and trans_summary is not None:
                if not trans_res.converged_all:
                    payload["summary"]["converged"] = False
                payload["transient"] = {
                    "summary": trans_summary,
                    "records": t_records,
                    "n_frames": len(t_frames),
                    "times": [float(f["t_s"]) for f in t_frames],
                }
            return payload, artifacts, core_drilldowns

        state = built.session.state
        spec = built.fuel_spec
        fstate = built.session.fuel_state
        if trans_res is not None:
            mass_err = float(trans_res.max_mass_balance_error)
            energy_err = float(trans_res.max_energy_balance_error)
        else:
            m_in_tot = float(np.sum(state.mass_flow[0, :]))
            m_planes = np.sum(state.mass_flow, axis=1)
            mass_err = float(np.max(np.abs(m_planes - m_in_tot)) / max(m_in_tot, 1e-12))
            h_in_flux = float(np.sum(state.mass_flow[0, :] * state.enthalpy[0, :]))
            h_out_flux = float(np.sum(state.mass_flow[-1, :] * state.enthalpy[-1, :]))
            q_tot_chk = float(np.sum(state.linear_power * geom.dz[:, None]))
            energy_err = float(abs((h_out_flux - h_in_flux) - q_tot_chk) / max(abs(q_tot_chk), abs(h_out_flux), 1.0))
        q_tot = float(np.sum(state.linear_power * geom.dz[:, None]))
        h_in = float(np.mean(state.enthalpy[0, :]))

        mode = "bundle"
        n_rods = built.n_rods_vtk
        pitch_m = built.pitch_vtk or 12.60e-3
        rod_d_m = 9.50e-3
        wall_dist_m = built.wall_distance_vtk if built.wall_distance_vtk is not None else 0.5 * pitch_m
        gt_mask: np.ndarray | None = None
        gt_d_m: float | None = built.guide_tube_diameter_vtk
        benchmark_info: dict[str, Any] | None = None

        if sim.mode == "bundle" and built.assembly is not None:
            mode = "bundle"
            n_rods = built.assembly.n_rods
            pitch_m = built.assembly.pitch
            rod_d_m = built.assembly.rod_diameter
            wall_dist_m = (
                0.5 * pitch_m
                if built.assembly.boundary_condition == "symmetry" or built.assembly.wall_distance is None
                else float(built.assembly.wall_distance)
            )
            gt_mask = built.assembly.guide_tube_mask()
            gt_d_m = built.assembly.effective_guide_tube_diameter
        elif sim.mode == "psbt" and sim.psbt is not None:
            if sim.psbt.benchmark == "b5":
                mode = "psbt_b5"
                n_rods = 5
                pitch_m = 12.60e-3
                rod_d_m = 9.50e-3
                wall_dist_m = 7.25e-3
                gt_mask = np.zeros((5, 5), dtype=np.bool_)
                gt_d_m = rod_d_m
                if built.benchmark_info is not None:
                    central4 = [14, 15, 20, 21]
                    alpha_profile = np.mean(state.void_fraction[:, central4], axis=1)
                    z_m = float(built.benchmark_info["z_meas_m"])
                    a_exp = float(built.benchmark_info["alpha_exp"])
                    a_sim = float(np.interp(z_m, geom.z_nodes, alpha_profile))
                    benchmark_info = {
                        "run_id": built.benchmark_info["run_id"],
                        "label": f"PSBT Ex. 2 — Feixe 5×5 B5 (Run {built.benchmark_info['run_id']})",
                        "regime": "bundle_two_phase",
                        "z_meas_m": z_m,
                        "alpha_exp": a_exp,
                        "alpha_sim": a_sim,
                        "abs_error": a_sim - a_exp,
                        "channels": central4,
                    }
            else:
                mode = "psbt_s1"
                n_rods = 0
                pitch_m = 12.60e-3
                rod_d_m = 9.50e-3
                wall_dist_m = 6.30e-3
                if built.benchmark_info is not None:
                    z_m = float(built.benchmark_info["z_meas_m"])
                    a_exp = float(built.benchmark_info["alpha_exp"])
                    a_sim = float(np.interp(z_m, geom.z_nodes, state.void_fraction[:, 0]))
                    benchmark_info = {
                        "run_id": built.benchmark_info["run_id"],
                        "label": f"PSBT Ex. 1 — {sim.psbt.benchmark.upper()} (Run {built.benchmark_info['run_id']})",
                        "regime": "single_channel",
                        "z_meas_m": z_m,
                        "alpha_exp": a_exp,
                        "alpha_sim": a_sim,
                        "abs_error": a_sim - a_exp,
                        "channels": [0],
                    }

        artifacts = _LastSimulationArtifacts(
            preset=preset_label,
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
            transient_frames=t_frames,
            transient_records=t_records,
            transient_summary=trans_summary,
            transient_export_dir=trans_export_dir,
        )
        with self._lock:
            self._last_artifacts = artifacts

        elapsed_s = time.perf_counter() - t0
        payload = self._serialize_result(
            req=req_meta,
            mode=mode,
            actual_fluid_source=built.actual_fluid_source,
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
            metrics=eff_metrics,
            mass_err=mass_err,
            energy_err=energy_err,
            h_in=h_in,
            t_sat_in=built.t_sat_out_k,
            q_tot=q_tot,
            benchmark_info=benchmark_info,
            elapsed_s=elapsed_s,
        )
        payload["meta"]["source"] = source_kind
        payload["meta"]["case_name"] = sim.case.name
        if trans_res is not None and trans_summary is not None:
            if not trans_res.converged_all:
                payload["summary"]["converged"] = False
            payload["transient"] = {
                "summary": trans_summary,
                "records": t_records,
                "n_frames": len(t_frames),
                "times": [float(f["t_s"]) for f in t_frames],
            }
        return payload, artifacts, core_drilldowns

    def start_yaml_simulation(
        self,
        yaml_text: str,
        *,
        case_file: str | Path | None = None,
    ) -> dict[str, Any]:
        """Valida o YAML sincronamente (modo Banana) e inicia execução assíncrona com SSE."""
        eff_file = Path(case_file).resolve() if case_file is not None else self.workspace.active_file
        base_dir = eff_file.parent if eff_file is not None else self.workspace.workdir
        sim = SimulationInput.from_yaml(
            yaml_text,
            source_name=eff_file or "gui_editor.yaml",
            base_dir=base_dir,
            source_path=eff_file,
        )
        with self._lock:
            prev_id = self._active_sim_id
            prev_job = self._sim_jobs.get(prev_id) if prev_id else None
        if prev_job is not None and prev_job.status == "running":
            prev_job.cancel_event.set()

        job_id = uuid.uuid4().hex[:12]
        job = _SimJob(job_id=job_id, preset=sim.case.name)
        with self._lock:
            self._sim_jobs[job_id] = job
            self._active_sim_id = job_id

        def _push(ev: dict[str, Any]) -> None:
            with job.cond:
                job.events.append(ev)
                job.cond.notify_all()

        def _log_cb(level: str, message: str) -> None:
            ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
            _push({"type": "log", "ts": ts, "level": level, "message": message})

        def _progress_cb(info: dict[str, Any]) -> None:
            ev_type = "transient_step" if info.get("kind") == "transient_step" else "progress"
            _push({"type": ev_type, **info})

        def _worker() -> None:
            try:
                res = self.run_yaml_text(
                    yaml_text,
                    case_file=eff_file,
                    save_results=True,
                    progress_callback=_progress_cb,
                    log_callback=_log_cb,
                    cancel_event=job.cancel_event,
                )
                with job.cond:
                    job.result = res
                    job.status = "done"
                    job.events.append({"type": "done", "result": res})
                    job.cond.notify_all()
            except SimulationCancelledError as exc:
                _log_cb("warn", f"Simulação encerrada pelo usuário: {exc}")
                with job.cond:
                    job.status = "cancelled"
                    job.error = str(exc)
                    job.events.append({"type": "cancelled", "message": str(exc)})
                    job.cond.notify_all()
            except Exception as exc:  # noqa: BLE001
                _log_cb("error", f"Erro na simulação: {exc}")
                with job.cond:
                    job.status = "error"
                    job.error = str(exc)
                    job.events.append({"type": "error", "error": str(exc)})
                    job.cond.notify_all()

        threading.Thread(target=_worker, name=f"case-sim-{job_id}", daemon=True).start()
        return {
            "job_id": job_id,
            "preset": sim.case.name,
            "mode": sim.mode,
            "status": "running",
        }

    @staticmethod
    def _build_iteration_monitor(
        progress_callback: Callable[[dict[str, Any]], None] | None,
        log_callback: Callable[[str, str], None] | None,
    ) -> Callable[[dict[str, Any]], None]:
        """Cria monitor de convergência que gera logs de iteração e detecta oscilações/fallbacks."""
        best_res_p = float("inf")
        best_res_h = float("inf")
        last_pyamg_fb = 0
        warned_osc = False
        warned_direct_fb = False

        def _on_iter(info: dict[str, Any]) -> None:
            nonlocal best_res_p, best_res_h, last_pyamg_fb, warned_osc, warned_direct_fb
            if info.get("kind") == "transient_step":
                if progress_callback is not None:
                    progress_callback(info)
                if log_callback is not None:
                    kp = info.get("kpis") or {}
                    t_s = float(info.get("t_s", 0.0))
                    t_end_s = float(info.get("t_end_s", 0.0))
                    p_rel = float(kp.get("power_rel", 1.0))
                    t_cl = float(kp.get("max_t_clad_k", 0.0))
                    dnbr = kp.get("min_dnbr")
                    dnbr_s = f"{float(dnbr):.2f}" if (dnbr is not None and float(dnbr) < 100.0) else "N/A"
                    log_callback(
                        "iter",
                        f"t={t_s:.2f}/{t_end_s:.2f} s | P_rel={p_rel:.3f} | T_clad,max={t_cl:.1f} K | DNBR_min={dnbr_s}",
                    )
                return
            if progress_callback is not None:
                progress_callback(info)
            if log_callback is None:
                return

            it = int(info["iteration"])
            max_it = int(info["max_outer_iter"])
            rp = float(info["res_pressure"])
            rh = float(info["res_enthalpy"])
            rm = float(info["res_momentum"])
            rpl = float(info["res_plenum"])
            use_pl = bool(info["use_plenum"])
            n_unk = int(info["n_unknowns"])
            elapsed = float(info["elapsed_s"])
            conv = bool(info["converged"])
            eff_s = str(info["eff_solver"])
            py_fb = int(info["pyamg_fallback_count"])

            if rp < best_res_p:
                best_res_p = rp
            if rh < best_res_h:
                best_res_h = rh

            if py_fb > last_pyamg_fb:
                last_pyamg_fb = py_fb
                log_callback(
                    "warn",
                    f"Iter {it}: 'pcg_pyamg' apresentou instabilidade/não convergência linear — "
                    "acionado fallback automático para PCG 2-níveis (Line-TDMA + Galerkin).",
                )

            if info.get("used_direct_fallback") and not warned_direct_fb:
                warned_direct_fb = True
                log_callback(
                    "warn",
                    f"Iter {it}: solver iterativo ({eff_s}) recorreu ao fallback direto (SuperLU).",
                )

            if not info.get("lin_ok", True):
                log_callback(
                    "warn",
                    f"Iter {it}: sistema linear P' ({eff_s}) não atingiu tolerância interna.",
                )

            stride = 1 if (n_unk >= 1000 or it <= 10 or conv or it == max_it) else (2 if it <= 30 else 5)
            if it % stride == 0 or conv or it == max_it:
                pl_str = f" | res_Pl={rpl:.2e}" if use_pl else ""
                log_callback(
                    "iter",
                    f"SIMPLE {it:3d}/{max_it:<3d} | res_P={rp:.2e} | res_H={rh:.2e} | "
                    f"res_M={rm:.2e}{pl_str} | t={elapsed:.2f}s",
                )

            if not warned_osc and not conv:
                if (it >= 15 and rp > 5.0 * max(best_res_p, 1e-12) and rp > 1e-4) or (
                    it >= 40 and max(rp, rh) > 1e-2
                ):
                    warned_osc = True
                    log_callback(
                        "warn",
                        f"Oscilação ou convergência lenta detectada (iter {it}, res_P={rp:.2e}, "
                        f"res_H={rh:.2e}). Se não estabilizar, clique em Parar, reduza os fatores "
                        "de relaxação (ṁ / w' / P') ou selecione o solver 'pcg_2level'.",
                    )

        return _on_iter

    def get_last_core_assembly_drilldown(self, ay: int, ax: int) -> dict[str, Any]:
        """Retorna o mapa 2D local e perfis axiais de um elemento do núcleo (em memória ou carregado de `*_RES`)."""
        with self._lock:
            art = self._last_artifacts
            loaded_dd = self._loaded_core_drilldowns
        key = f"{ay},{ax}"
        if art is not None and art.core_model is not None:
            core = art.core_model
            state = art.state
            grid = core.extract_assembly_grid(ay, ax, state)
            slot = core.get_slot(ay, ax)
            chs = np.asarray(slot.channel_ids, dtype=np.int32)
            hot_local_idx = int(np.argmax(state.enthalpy[-1, chs]))
            hot_ch = int(chs[hot_local_idx])
            has_ax_blk = (
                bool(core.slot_has_axial_blockage[slot.slot_index])
                if slot.slot_index < len(core.slot_has_axial_blockage)
                else False
            )
            grid["assembly_type_id"] = int(slot.assembly_type_id)
            grid["has_axial_blockage"] = has_ax_blk
            grid["hot_channel_id"] = hot_ch
            grid["z_nodes"] = np.round(core.geometry.z_nodes, 4).tolist()
            grid["axial_hot"] = {
                "temperature_K": np.round(state.temperature[:, hot_ch], 2).tolist(),
                "void_fraction": np.round(state.void_fraction[:, hot_ch], 4).tolist(),
                "axial_velocity_m_s": np.round(state.axial_velocity[:, hot_ch], 3).tolist(),
                "pressure_drop_kPa": np.round(state.pressure_drop_total[:, hot_ch] * 1e-3, 3).tolist(),
                "dnbr": [
                    round(float(v), 3) if (math.isfinite(float(v)) and float(v) < 1.0e6) else None
                    for v in state.dnbr[:, hot_ch]
                ],
            }
            return grid
        if loaded_dd and key in loaded_dd:
            return copy.deepcopy(loaded_dd[key])
        raise RuntimeError("Nenhuma simulação de núcleo multi-escala disponível para drill-down.")

    def _package_core_payload(
        self,
        *,
        req: SimulationRequest,
        core_model: CoreModel,
        state: SubchannelState,
        spec: FuelRodSpec | None,
        fstate: FuelRodState | None,
        metrics: dict[str, float],
        actual_fluid_source: str,
        t_sat_in: float,
        t0: float,
        source_kind: str = "gui",
        case_name: str | None = None,
        log_callback: Callable[[str, str], None] | None = None,
    ) -> dict[str, Any]:
        """Empacota resultado de núcleo multi-escala (homogêneo ou heterogêneo) para a GUI."""
        geom = core_model.geometry
        m_in_tot = float(np.sum(state.mass_flow[0, :]))
        m_planes = np.sum(state.mass_flow, axis=1)
        mass_err = float(np.max(np.abs(m_planes - m_in_tot)) / max(m_in_tot, 1e-12))
        h_in_flux = float(np.sum(state.mass_flow[0, :] * state.enthalpy[0, :]))
        h_out_flux = float(np.sum(state.mass_flow[-1, :] * state.enthalpy[-1, :]))
        q_tot = float(np.sum(state.linear_power * geom.dz[:, None]))
        energy_err = float(
            abs((h_out_flux - h_in_flux) - q_tot) / max(abs(q_tot), abs(h_out_flux), 1.0)
        )

        with self._lock:
            self._last_artifacts = _LastSimulationArtifacts(
                preset=req.preset,
                mode="core",
                geom=geom,
                state=state,
                n_rods=0,
                pitch_m=core_model.pin_pitch,
                wall_distance_m=0.5 * core_model.pin_pitch,
                spec=spec,
                fstate=fstate,
                core_model=core_model,
            )

        elapsed_s = time.perf_counter() - t0
        active_mask = ~core_model.channel_is_bypass
        if log_callback is not None:
            conv_core = bool(metrics.get("converged", 1.0) >= 0.5)
            log_callback(
                "ok" if conv_core else "warn",
                f"Concluído em {elapsed_s:.2f} s ({int(metrics.get('iterations', 0))} iters) | "
                f"Δm={mass_err:.2e} | ΔE={energy_err:.2e} | "
                f"T_out,max={float(np.max(state.temperature[-1, active_mask])):.2f} K.",
            )

        summaries = core_model.summarize_by_assembly(state, fstate)
        hot_slot = max(summaries, key=lambda s: s.t_out_max_k)
        drilldown = self.get_last_core_assembly_drilldown(hot_slot.ay, hot_slot.ax)

        hot_ch = int(np.argmax(np.where(active_mask, state.enthalpy[-1, :], -np.inf)))
        cold_ch = int(np.argmin(np.where(active_mask, state.enthalpy[-1, :], np.inf)))
        finite_dnbr = state.dnbr[np.isfinite(state.dnbr) & (state.dnbr < 1.0e6)]
        min_dnbr = float(np.min(finite_dnbr)) if finite_dnbr.size > 0 else None

        perf_report = evaluate_performance(
            geom, state, fstate, metrics, limits=DesignLimits(), wall_time_s=elapsed_s
        )

        byp_info: dict[str, Any] | None = None
        if core_model.bypass_channel_id is not None:
            bid = core_model.bypass_channel_id
            m_byp = float(state.mass_flow[0, bid])
            byp_info = {
                "channel_id": bid,
                "mass_flow_kg_s": round(m_byp, 3),
                "flow_fraction_pct": round(100.0 * m_byp / max(m_in_tot, 1e-12), 2),
                "t_out_K": round(float(state.temperature[-1, bid]), 2),
                "delta_p_kPa": round(float(state.pressure_drop_total[-1, bid] * 1e-3), 3),
                "inlet_k_loss": round(float(geom.inlet_k_loss[bid]), 3),
            }

        slot_by_idx = {sl.slot_index: sl for sl in core_model.assembly_slots}
        type_id_to_name: dict[int, str] = {}
        type_counts: dict[str, int] = {}
        for sl in core_model.assembly_slots:
            type_id_to_name[int(sl.assembly_type_id)] = sl.assembly_type
            type_counts[sl.assembly_type] = type_counts.get(sl.assembly_type, 0) + 1
        assembly_type_names = [type_id_to_name[k] for k in sorted(type_id_to_name)]

        assy_rows = [
            {
                "slot_index": s.slot_index,
                "ay": s.ay,
                "ax": s.ax,
                "fidelity": s.fidelity,
                "assembly_type": s.assembly_type,
                "assembly_type_id": int(slot_by_idx[s.slot_index].assembly_type_id),
                "power_MW": round(s.power_w * 1e-6, 3),
                "mass_flow_in_kg_s": round(s.mass_flow_in_kg_s, 3),
                "mass_flow_out_kg_s": round(s.mass_flow_out_kg_s, 3),
                "t_in_avg_K": round(s.t_in_avg_k, 2),
                "t_out_avg_K": round(s.t_out_avg_k, 2),
                "t_out_max_K": round(s.t_out_max_k, 2),
                "max_void": round(s.max_void, 4),
                "min_dnbr": round(s.min_dnbr, 3) if s.min_dnbr < 1e5 else None,
                "f_delta_h_max": round(s.f_delta_h_max, 4),
                "delta_p_kPa": round(s.delta_p_pa * 1e-3, 3),
                "max_t_fuel_centerline_K": round(s.max_t_fuel_centerline_k, 1),
                "max_t_clad_outer_K": round(s.max_t_clad_outer_k, 2),
                "spider_insertion": round(s.spider_insertion, 3),
                "has_inlet_blockage": s.has_inlet_blockage,
                "has_outlet_blockage": s.has_outlet_blockage,
                "has_axial_blockage": s.has_axial_blockage,
            }
            for s in summaries
        ]

        outlet_table = [
            {
                "ch": f"({s.ay},{s.ax})",
                "type": (
                    f"{s.assembly_type} ({s.fidelity})"
                    if core_model.is_heterogeneous
                    else s.fidelity
                ),
                "m_out_kg_s": round(s.mass_flow_out_kg_s, 4),
                "g_out_kg_m2s": round(s.power_w * 1e-6, 2),
                "v_out_m_s": round(s.spider_insertion, 2),
                "delta_p_kPa": round(s.delta_p_pa * 1e-3, 3),
                "k_loss_total": round(s.f_delta_h_max, 3),
                "t_out_K": round(s.t_out_max_k, 2),
                "h_out_kJ_kg": round(s.t_out_avg_k, 2),
                "void_out": round(s.max_void, 4),
                "x_flow_out": 0.0,
                "f_delta_h": round(s.f_delta_h_max, 4),
                "f_radial": round(s.power_w * 1e-6, 3),
                "f_q_max": round(s.max_t_fuel_centerline_k, 1),
                "min_dnbr": round(s.min_dnbr, 3) if s.min_dnbr < 1e5 else None,
            }
            for s in summaries
        ]

        z_mid = 0.5 * (geom.z_nodes[:-1] + geom.z_nodes[1:])
        grid_elevs = [
            round(float(z_mid[n]), 5)
            for n in range(geom.n_z)
            if float(np.max(geom.k_grid[n, :])) > 0.0
            or float(np.max(geom.grid_rehme_eps2[n, :])) > 0.0
            or (
                geom.grid_chun_oh_params.shape[0] > 0
                and float(np.max(geom.grid_chun_oh_params[n, :, 0])) > 0.0
            )
        ]
        f_lbl_core, c_lbl_core = _resolve_material_labels(
            spec.fuel_material if spec is not None else req.fuel_material,
            spec.clad_material if spec is not None else req.clad_material,
            spec.materials_db_path if spec is not None else (req.materials_db_path.strip() or None),
        )
        return {
            "meta": {
                "preset": req.preset,
                "source": source_kind,
                "case_name": case_name or core_model.name,
                "mode": "core",
                "n_rods": 0,
                "n_fuel_rods": int(np.sum(~core_model.rod_topology.rod_is_guide_tube)),
                "n_guide_tubes": int(np.sum(core_model.rod_topology.rod_is_guide_tube)),
                "n_side": 1,
                "n_ch": geom.n_ch,
                "n_gap": geom.n_gap,
                "n_z": geom.n_z,
                "height_m": float(geom.z_nodes[-1]),
                "fluid_source": actual_fluid_source,
                "two_phase": req.two_phase,
                "void_model": req.void_model,
                "subcooled_boiling": req.subcooled_boiling,
                "solve_fuel": fstate is not None,
                "fuel_material": spec.fuel_material if spec is not None else req.fuel_material,
                "fuel_material_label": f_lbl_core,
                "clad_material": spec.clad_material if spec is not None else req.clad_material,
                "clad_material_label": c_lbl_core,
                "can_export_vtk": True,
                "elapsed_s": round(elapsed_s, 3),
                "request": asdict(req),
            },
            "geometry": {
                "z_nodes": np.round(geom.z_nodes, 5).tolist(),
                "z_mid": np.round(z_mid, 5).tolist(),
                "grid_elevations_m": grid_elevs,
            },
            "core": {
                "name": core_model.name,
                "symmetry": core_model.symmetry,
                "boundary_mode": core_model.boundary_mode,
                "inlet_bc_mode": req.core_inlet_bc_mode,
                "grid_shape": list(core_model.core_grid_shape),
                "n_assemblies": core_model.n_assemblies,
                "is_heterogeneous": bool(core_model.is_heterogeneous),
                "assembly_type_names": assembly_type_names,
                "assembly_type_counts": type_counts,
                "bypass": byp_info,
                "assemblies": assy_rows,
                "hot_assembly": [hot_slot.ay, hot_slot.ax],
                "drilldown": drilldown,
            },
            "summary": {
                "converged": bool(metrics.get("converged", 1.0) >= 0.5),
                "iterations": int(metrics.get("iterations", 0)),
                "res_pressure": float(metrics.get("res_pressure", 0.0)),
                "res_enthalpy": float(metrics.get("res_enthalpy", 0.0)),
                "res_momentum": float(metrics.get("res_momentum", 0.0)),
                "res_plenum": float(metrics.get("res_plenum", 0.0)),
                "mass_conservation_rel_err": mass_err,
                "energy_conservation_rel_err": energy_err,
                "h_inlet_kJ_kg": round(float(np.mean(state.enthalpy[0, :])) * 1e-3, 2),
                "t_inlet_K": round(float(np.mean(state.temperature[0, :])), 2),
                "t_sat_K": round(t_sat_in, 2),
                "t_outlet_max_K": round(float(np.max(state.temperature[-1, active_mask])), 2),
                "t_outlet_avg_K": round(float(np.mean(state.temperature[-1, active_mask])), 2),
                "delta_p_kPa": round(float(perf_report.delta_p_core_pa * 1e-3), 3),
                "delta_p_friction_kPa": round(float(perf_report.delta_p_friction_pa * 1e-3), 3),
                "k_loss_total_avg": round(float(perf_report.k_loss_total_avg), 4),
                "k_loss_total_hot": round(float(perf_report.k_loss_total_hot), 4),
                "max_velocity_m_s": round(float(perf_report.max_velocity_m_s), 4),
                "avg_velocity_out_m_s": round(float(perf_report.avg_velocity_out_m_s), 4),
                "total_power_kW": round(q_tot * 1e-3, 2),
                "max_void": round(float(perf_report.max_void_fraction), 5),
                "min_dnbr": round(min_dnbr, 3) if min_dnbr is not None else None,
                "f_delta_h": round(float(perf_report.f_delta_h), 4),
                "f_delta_h_channel": hot_ch,
                "f_q": round(float(perf_report.f_q), 4),
                "f_q_channel": hot_ch,
                "f_q_z_m": round(float(z_mid[geom.n_z // 2]), 4),
                "f_radial_max": round(float(perf_report.f_radial_max), 4),
                "max_crossflow_kg_ms": round(
                    float(np.max(np.abs(state.cross_flow))) if state.cross_flow.size > 0 else 0.0, 5
                ),
                "hot_channel": hot_ch,
                "cold_channel": cold_ch,
                "hot_rod": 0,
                "max_t_clad_outer_K": (
                    round(float(perf_report.max_t_clad_outer_k), 2) if fstate is not None else None
                ),
                "max_t_fuel_centerline_K": (
                    round(float(perf_report.max_t_fuel_centerline_k), 2)
                    if fstate is not None
                    else None
                ),
                "max_t_fuel_doppler_K": (
                    round(float(perf_report.max_t_fuel_doppler_k), 2)
                    if fstate is not None
                    else None
                ),
            },
            "performance": perf_report.to_flat_dict(),
            "benchmark": None,
            "outlet_table": outlet_table,
            "fields_cell": {},
            "fields_node": {},
            "fuel": None,
        }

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
            or (
                geom.grid_chun_oh_params.shape[0] > 0
                and float(np.max(geom.grid_chun_oh_params[n, :, 0])) > 0.0
            )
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

            fuel_mat_label, clad_mat_label = _resolve_material_labels(
                spec.fuel_material,
                spec.clad_material,
                spec.materials_db_path,
            )
            fuel_payload = {
                "n_rods_side": n_rods,
                "n_rods_tot": n_rods * n_rods,
                "n_fuel_rods": n_fuel_rods,
                "n_guide_tubes": n_guide_tubes,
                "pin_types": pin_types,
                "fuel_material": spec.fuel_material,
                "fuel_material_label": fuel_mat_label,
                "clad_material": spec.clad_material,
                "clad_material_label": clad_mat_label,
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
            "converged": bool(metrics.get("converged", 1.0) >= 0.5),
            "iterations": int(metrics.get("iterations", 0)),
            "res_pressure": float(metrics.get("res_pressure", 0.0)),
            "res_enthalpy": float(metrics.get("res_enthalpy", 0.0)),
            "res_momentum": float(metrics.get("res_momentum", 0.0)),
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

        meta_fuel_label, meta_clad_label = _resolve_material_labels(
            spec.fuel_material if spec is not None else req.fuel_material,
            spec.clad_material if spec is not None else req.clad_material,
            spec.materials_db_path if spec is not None else (req.materials_db_path.strip() or None),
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
                "fuel_material": spec.fuel_material if spec is not None else req.fuel_material,
                "fuel_material_label": meta_fuel_label,
                "clad_material": spec.clad_material if spec is not None else req.clad_material,
                "clad_material_label": meta_clad_label,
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
        base_yaml = payload.get("base_yaml")
        if isinstance(base_yaml, str) and base_yaml.strip():
            _sim_b = SimulationInput.from_yaml(base_yaml, base_dir=self.workspace.active_file.parent if self.workspace.active_file else None)
            base_req = _request_from_simulation_input(_sim_b, preset_label=_sim_b.case.name)
        else:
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
        dk_dir = self._dakota_output_dir()
        dk_dir.mkdir(parents=True, exist_ok=True)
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
        yaml_path = save_case_spec(spec, dk_dir / yaml_name)

        deck_txt = generate_dakota_deck(
            spec,
            method=dakota_method,
            samples=samples,
            concurrency=n_workers,
            batch=(n_workers <= 1),
            case_file=yaml_name,
        )
        deck_path = dk_dir / deck_name
        deck_path.write_text(deck_txt, encoding="utf-8")

        files: list[dict[str, str]] = [
            {
                "kind": "yaml",
                "filename": yaml_name,
                "path": str(yaml_path.resolve()),
                "download_url": f"/api/download-artifact?path={str(yaml_path.resolve()).replace(chr(92), '/')}",
            },
            {
                "kind": "dakota_deck",
                "filename": deck_name,
                "path": str(deck_path.resolve()),
                "download_url": f"/api/download-artifact?path={str(deck_path.resolve()).replace(chr(92), '/')}",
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
                csv_path = dk_dir / csv_name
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
                        "download_url": f"/api/download-artifact?path={str(csv_path.resolve()).replace(chr(92), '/')}",
                    }
                )

            if job.result is not None and job.result.pareto.n_front > 0:
                pareto_name = f"{safe_stem}_pareto.csv"
                pareto_path = write_pareto_csv(
                    dk_dir / pareto_name,
                    spec,
                    job.result.pareto,
                )
                files.append(
                    {
                        "kind": "pareto_csv",
                        "filename": pareto_name,
                        "path": str(pareto_path.resolve()),
                        "download_url": f"/api/download-artifact?path={str(pareto_path.resolve()).replace(chr(92), '/')}",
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
                    pareto_path = write_pareto_csv(dk_dir / pareto_name, spec, p_live)
                    files.append(
                        {
                            "kind": "pareto_csv",
                            "filename": pareto_name,
                            "path": str(pareto_path.resolve()),
                            "download_url": f"/api/download-artifact?path={str(pareto_path.resolve()).replace(chr(92), '/')}",
                        }
                    )

        return {"output_dir": str(dk_dir.resolve()), "files": files}

    # ==================== SIMULAÇÃO ASSÍNCRONA COM LOG SSE E PARADA ====================

    def cancel_simulation(self, job_id: str | None = None) -> dict[str, Any]:
        """Solicita parada imediata da simulação informada (ou da simulação ativa)."""
        with self._lock:
            target_id = job_id or self._active_sim_id
            job = self._sim_jobs.get(target_id) if target_id else None
        if job is None:
            return {"job_id": target_id, "cancelling": False, "status": "idle"}
        if not job.cancel_event.is_set() and job.status == "running":
            ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
            with job.cond:
                job.events.append(
                    {
                        "type": "log",
                        "ts": ts,
                        "level": "warn",
                        "message": "Sinal de parada (STOP) enviado — aguardando término seguro da etapa atual...",
                    }
                )
                job.cond.notify_all()
        job.cancel_event.set()
        return {"job_id": job.job_id, "cancelling": True, "status": job.status}

    def get_simulation_job_status(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._sim_jobs.get(job_id)
        if job is None:
            raise KeyError(f"Simulação '{job_id}' não encontrada.")
        with job.cond:
            logs = [ev for ev in job.events if ev.get("type") == "log"]
            return {
                "job_id": job.job_id,
                "preset": job.preset,
                "status": job.status,
                "error": job.error,
                "n_logs": len(logs),
                "has_result": job.result is not None,
            }

    def iter_simulation_events(self, job_id: str) -> Iterator[dict[str, Any]]:
        """Gerador SSE de eventos em tempo real (log, progress, done, cancelled, error)."""
        with self._lock:
            job = self._sim_jobs.get(job_id)
        if job is None:
            raise KeyError(f"Simulação '{job_id}' não encontrada.")

        cursor = 0
        while True:
            with job.cond:
                while cursor >= len(job.events) and job.status == "running":
                    job.cond.wait(timeout=0.5)
                    if cursor >= len(job.events) and job.status == "running":
                        yield {"type": "heartbeat"}
                batch = job.events[cursor:]
                cursor = len(job.events)
                is_terminal = job.status != "running"

            for ev in batch:
                yield ev
                if ev.get("type") in ("done", "cancelled", "error"):
                    return
            if is_terminal and cursor >= len(job.events):
                return

    # ==================== ARQUIVO YAML ÚNICO & VALIDADOR "BANANA" (v0.3.1 / v0.3.2) ====================

    def validate_yaml_text(self, yaml_text: str) -> dict[str, Any]:
        """Valida YAML de simulação (com diagnóstico 'banana') ou de banco customizado (materiais/grades)."""
        # Detecção inteligente de templates/bancos YAML customizados (materiais ou grades)
        try:
            raw_probe = yaml.safe_load(yaml_text)
        except yaml.YAMLError:
            raw_probe = None

        if isinstance(raw_probe, Mapping) and "geometry" not in raw_probe and "preset" not in raw_probe:
            is_mat_db = "materials" in raw_probe or "fuel_rod_presets" in raw_probe
            is_grid_db = any(
                k in raw_probe for k in ("drag_coefficients", "grid_templates", "grid_banks")
            )
            if is_mat_db:
                try:
                    with tempfile.TemporaryDirectory() as td:
                        tmp_f = Path(td) / "custom_materials.yaml"
                        tmp_f.write_text(yaml_text, encoding="utf-8")
                        mdb = MaterialDatabase.load(tmp_f)
                    added_mats = (
                        list(raw_probe["materials"].keys())
                        if isinstance(raw_probe.get("materials"), Mapping)
                        else []
                    )
                    summary_lines = [
                        f"Banco de Materiais válido ({len(mdb.list_names())} materiais disponíveis após mesclagem).",
                        f"Entradas definidas neste arquivo: {', '.join(str(k) for k in added_mats) or '(apenas presets)'}",
                    ]
                    for mk in added_mats[:8]:
                        m = mdb.get(str(mk))
                        summary_lines.append(
                            f"  {m.name} [{m.category}] ({m.thermal_conductivity.law}): "
                            f"k(600K)={m.conductivity(600.0):.2f} W/(m·K), "
                            f"k(1200K)={m.conductivity(1200.0):.2f} W/(m·K)"
                        )
                    summary_lines.append(
                        "Salve como `.yaml` e aponte em `fuel.materials_db` ou em Opções Avançadas -> Materiais."
                    )
                    return {
                        "ok": True,
                        "mode": "materials_db",
                        "case_name": "materials_db",
                        "description": "Banco customizado de materiais sólidos",
                        "summary_lines": summary_lines,
                    }
                except Exception as exc:  # noqa: BLE001
                    return {
                        "ok": False,
                        "error": f"Erro ao validar banco de materiais YAML:\n{exc}",
                        "n_issues": 1,
                        "has_banana": False,
                        "issues": [],
                    }
            if is_grid_db:
                try:
                    with tempfile.TemporaryDirectory() as td:
                        tmp_f = Path(td) / "custom_grids.yaml"
                        tmp_f.write_text(yaml_text, encoding="utf-8")
                        gdb = SpacerGridDatabase.load(tmp_f)
                    added_tpls = (
                        list(raw_probe["grid_templates"].keys())
                        if isinstance(raw_probe.get("grid_templates"), Mapping)
                        else []
                    )
                    added_banks = (
                        list(raw_probe["grid_banks"].keys())
                        if isinstance(raw_probe.get("grid_banks"), Mapping)
                        else []
                    )
                    summary_lines = [
                        f"Banco de Grades válido ({len(gdb.list_templates())} templates, {len(gdb.list_banks())} bancos após mesclagem).",
                        f"Templates neste arquivo: {', '.join(str(k) for k in added_tpls) or '(nenhum)'}",
                        f"Bancos axiais neste arquivo: {', '.join(str(k) for k in added_banks) or '(nenhum)'}",
                        "Salve como `.yaml` e aponte em `spacer_grids.grids_db` ou em Opções Avançadas -> Grade Espaçadora.",
                    ]
                    return {
                        "ok": True,
                        "mode": "grids_db",
                        "case_name": "grids_db",
                        "description": "Banco customizado de grades espaçadoras",
                        "summary_lines": summary_lines,
                    }
                except Exception as exc:  # noqa: BLE001
                    return {
                        "ok": False,
                        "error": f"Erro ao validar banco de grades YAML:\n{exc}",
                        "n_issues": 1,
                        "has_banana": False,
                        "issues": [],
                    }

        try:
            sim = SimulationInput.from_yaml(yaml_text, source_name="gui_editor.yaml")
        except InputValidationError as exc:
            return {
                "ok": False,
                "error": str(exc),
                "n_issues": len(exc.issues),
                "has_banana": any(i.is_banana for i in exc.issues),
                "issues": [
                    {
                        "path": i.path,
                        "line": i.line,
                        "reason": i.reason,
                        "is_banana": i.is_banana,
                        "is_missing": i.is_missing,
                    }
                    for i in exc.issues
                ],
            }

        op = sim.operating
        lines: list[str] = [
            f"Caso: {sim.case.name} (modo: {sim.mode})",
            f"Pressão saída: {op.pressure_out * 1e-6:.3f} MPa | T_entrada: {op.t_inlet - 273.15:.2f} °C ({op.t_inlet:.2f} K)",
        ]
        if sim.mode == "core" and sim.core is not None:
            c = sim.core
            n_active = sum(1 for row in c.core_mask for cell in row if cell)
            lines.append(
                f"Núcleo: {n_active} elementos ({len(c.core_mask)}×{len(c.core_mask[0])}), "
                f"simetria={c.symmetry}, fidelidade base={c.default_fidelity}, n_z={c.n_z}, "
                f"H={c.assembly.height:.3f} m"
            )
            if c.assembly_types:
                names = ", ".join(t.name for t in c.assembly_types)
                lines.append(
                    f"Heterogêneo (v0.3.2): {len(c.assembly_types)} tipo(s) customizado(s) [{names}]"
                )
            if op.total_power is not None and op.total_mass_flow is not None:
                lines.append(
                    f"Potência total: {op.total_power * 1e-6:.2f} MW | Vazão total: {op.total_mass_flow:.2f} kg/s"
                )
        elif sim.mode == "bundle" and sim.bundle is not None:
            b = sim.bundle
            lines.append(
                f"Feixe {b.n_rods}×{b.n_rods}: P={b.pitch * 1e3:.2f} mm, D={b.rod_diameter * 1e3:.2f} mm, "
                f"H={b.height:.3f} m, n_z={b.n_z}, tubos guias={len(b.guide_tube_positions)}"
            )
            if op.q_rod_avg is not None:
                lines.append(f"Potência linear média: {op.q_rod_avg * 1e-3:.2f} kW/m")
            elif op.total_power is not None:
                lines.append(f"Potência total: {op.total_power * 1e-3:.2f} kW")
        elif sim.mode == "psbt" and sim.psbt is not None:
            p = sim.psbt
            lines.append(
                f"Benchmark PSBT: {p.benchmark.upper()} (run_id={p.run_id or 'custom'}), n_z={p.n_z}"
            )
        lines.append(
            f"Solver: bifásico={sim.solver.two_phase}, void={sim.solver.void_model}, "
            f"CHF={sim.solver.chf_model}, vareta 1D={sim.fuel.enabled} "
            f"({sim.fuel.fuel_material} / {sim.fuel.clad_material})"
        )
        return {
            "ok": True,
            "mode": sim.mode,
            "case_name": sim.case.name,
            "description": sim.case.description,
            "summary_lines": lines,
        }

    @staticmethod
    def _safe_float(val: Any, default: float = 0.0) -> float:
        try:
            fv = float(val)
        except (TypeError, ValueError):
            return float(default)
        return fv if math.isfinite(fv) else float(default)

    @staticmethod
    def _build_coupling_demo_session(
        n_z: int = 12,
        *,
        with_fuel: bool = True,
        pressure_mpa: float = 15.5,
        t_inlet_c: float = 295.0,
        mass_flux: float = 3500.0,
        q_rod_kw_m: float = 20.0,
    ) -> tuple[Any, PWRAssembly, float]:
        from pysubchannel.session import SubchannelSession

        n_z_clamped = max(4, min(int(n_z), 48))
        p_out = float(pressure_mpa) * 1.0e6
        fluid = build_analytic_pwr_table(p_out)
        assembly = PWRAssembly(
            n_rods=3,
            pitch=12.6e-3,
            rod_diameter=9.5e-3,
            height=3.66,
            n_z=n_z_clamped,
            boundary_condition="symmetry",
        )
        fuel_spec = FuelRodSpec() if with_fuel else None
        config = SolverConfig(
            max_outer_iter=200,
            tol_pressure=1.0e-5,
            tol_enthalpy=1.0e-5,
            two_phase=True,
        )
        session = SubchannelSession.from_assembly(
            assembly,
            fluid,
            config=config,
            fuel_spec=fuel_spec,
        )
        geom = session.geom
        m_in = mass_flux * geom.area
        h_in = np.full(geom.n_ch, enthalpy_from_pt(fluid, p_out, t_inlet_c + 273.15), dtype=np.float64)
        session.set_inlet_bc(m_in, h_in, p_out)
        z_centers = 0.5 * (geom.z_nodes[:-1] + geom.z_nodes[1:])
        ax_shape = np.maximum(np.sin(math.pi * z_centers / assembly.height), 0.1)
        ax_shape /= float(np.mean(ax_shape))
        q_rod_3d = np.broadcast_to(
            (q_rod_kw_m * 1.0e3 * ax_shape)[:, None, None],
            (n_z_clamped, assembly.n_rods, assembly.n_rods),
        ).copy()
        session.set_linear_power(q_rod_3d)
        total_power_w = float(np.sum(q_rod_3d * geom.dz[:, None, None]))
        return session, assembly, total_power_w

    def get_coupling_status(self) -> dict[str, Any]:
        """Retorna disponibilidade das dependências opcionais e opções do Estúdio v0.5.0."""
        from pysubchannel import __version__
        from pysubchannel.coupling import PRECICE_SCENARIOS, get_coupling_availability

        avail = get_coupling_availability()
        return {
            "version": __version__,
            "dependencies": avail,
            "precice_scenarios": list(PRECICE_SCENARIOS),
            "relaxation_schemes": ["picard", "robbins_monro", "aitken"],
            "fmi_inlet_bc_types": ["enthalpy", "temperature"],
            "cfd_inlet_modes": ["mass_flow_enthalpy", "velocity_temperature"],
            "structural_modes": ["robin_neumann", "dirichlet_deformation"],
        }

    def run_coupling_openmc_demo(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Executa acoplamento OpenMC (surrogate) 1:1 com estudo GCI opcional."""
        from pysubchannel.coupling import (
            OpenMCCoupler,
            OpenMCCouplingConfig,
            RelaxationConfig,
            SurrogateNeutronicsDriver,
            compute_gci_scalar,
        )

        n_z = max(4, min(int(payload.get("n_z", 12)), 36))
        scheme = str(payload.get("relaxation_scheme", "aitken")).strip().lower()
        if scheme not in ("picard", "robbins_monro", "aitken"):
            raise ValueError(f"relaxation_scheme inválido: '{scheme}'.")
        omega = max(0.05, min(float(payload.get("omega", 0.5)), 1.0))
        max_iter = max(2, min(int(payload.get("max_iterations", 15)), 50))
        mc_noise = max(0.0, min(float(payload.get("mc_noise_rel", 0.0)), 0.05))
        use_mc_sigma = bool(payload.get("use_mc_sigma", False))
        run_gci = bool(payload.get("run_gci", False))
        raw_levels = payload.get("gci_levels", [6, 12, 24])
        q_rod_kw_m = max(5.0, min(float(payload.get("q_rod_kw_m", 20.0)), 40.0))

        t0 = time.perf_counter()
        session, assembly, total_p = self._build_coupling_demo_session(
            n_z=n_z, with_fuel=True, q_rod_kw_m=q_rod_kw_m
        )
        driver = SurrogateNeutronicsDriver(
            n_axial=n_z,
            n_lateral=session.geom.n_ch,
            z_nodes=session.geom.z_nodes,
            total_power_w=total_p,
            mc_noise_rel=mc_noise,
            k_eff_noise_pcm=mc_noise * 1.0e4 if mc_noise > 0.0 else 0.0,
            seed=42,
        )
        cfg = OpenMCCouplingConfig(
            total_power_w=total_p,
            mapping_mode="one_to_one",
            relaxation=RelaxationConfig(scheme=scheme, omega=omega),
            max_iterations=max_iter,
            tol_power=1.0e-4,
            tol_t_fuel_k=0.5,
            tol_rho_kg_m3=0.5,
            tol_keff_pcm=10.0,
            use_mc_sigma_criterion=use_mc_sigma,
        )
        coupler = OpenMCCoupler(session, driver, cfg, z_nodes_neutronics=session.geom.z_nodes)
        res = coupler.run_steady()

        z_centers = 0.5 * (session.geom.z_nodes[:-1] + session.geom.z_nodes[1:])
        q_ax_kw_m = np.sum(session.state.linear_power, axis=1) * 1.0e-3
        fb = session.get_neutronics_feedback()
        tf_ax = np.mean(fb["t_fuel"], axis=1)
        rho_ax = np.mean(fb["rho_cool"], axis=1)

        history = [
            {
                "iteration": int(rec.iteration),
                "residual": self._safe_float(rec.residual),
                "k_eff": self._safe_float(rec.k_eff),
                "k_eff_std": self._safe_float(rec.k_eff_std),
                "omega": self._safe_float(rec.relaxation_factor),
                "max_delta_t_fuel_k": self._safe_float(rec.max_delta_t_fuel_k),
                "max_delta_rho_kg_m3": self._safe_float(rec.max_delta_rho_kg_m3),
                "power_conservation_err": self._safe_float(rec.power_conservation_err),
                "mass_conservation_err": self._safe_float(rec.mass_conservation_err),
                "energy_conservation_err": self._safe_float(rec.energy_conservation_err),
                "mc_converged": bool(rec.mc_converged_statistically),
            }
            for rec in res.history
        ]

        gci_rows: list[dict[str, Any]] = []
        if run_gci:
            if (
                not isinstance(raw_levels, list)
                or len(raw_levels) != 3
                or len({int(v) for v in raw_levels}) != 3
            ):
                raise ValueError("gci_levels deve conter 3 inteiros distintos (ex.: [6, 12, 24]).")
            levels = sorted(max(4, min(int(v), 36)) for v in raw_levels)
            qoi_vals: dict[str, list[float]] = {
                "T_out_max_K": [],
                "max_void": [],
                "k_eff": [],
                "delta_p_Pa": [],
            }
            hs: list[float] = []
            for lv in levels:
                s_lv, as_lv, tp_lv = self._build_coupling_demo_session(
                    n_z=lv, with_fuel=True, q_rod_kw_m=q_rod_kw_m
                )
                d_lv = SurrogateNeutronicsDriver(
                    n_axial=lv,
                    n_lateral=s_lv.geom.n_ch,
                    z_nodes=s_lv.geom.z_nodes,
                    total_power_w=tp_lv,
                    seed=42,
                )
                c_lv = OpenMCCoupler(
                    s_lv,
                    d_lv,
                    OpenMCCouplingConfig(
                        total_power_w=tp_lv,
                        mapping_mode="one_to_one",
                        relaxation=RelaxationConfig(scheme="aitken", omega=0.5),
                        max_iterations=12,
                    ),
                    z_nodes_neutronics=s_lv.geom.z_nodes,
                )
                r_lv = c_lv.run_steady()
                hs.append(float(as_lv.height / lv))
                qoi_vals["T_out_max_K"].append(float(np.max(s_lv.state.temperature[-1, :])))
                qoi_vals["max_void"].append(float(np.max(s_lv.state.void_fraction)))
                qoi_vals["k_eff"].append(self._safe_float(r_lv.k_eff, 1.0))
                qoi_vals["delta_p_Pa"].append(
                    float(np.mean(s_lv.state.pressure[0, :] - s_lv.state.pressure[-1, :]))
                )
            # hs[0]=coarse, hs[1]=mid, hs[2]=fine
            for qoi_name, vals in qoi_vals.items():
                g = compute_gci_scalar(
                    phi_fine=vals[2],
                    phi_mid=vals[1],
                    phi_coarse=vals[0],
                    h_fine=hs[2],
                    h_mid=hs[1],
                    h_coarse=hs[0],
                    name=qoi_name,
                )
                gci_rows.append(
                    {
                        "name": qoi_name,
                        "levels": levels,
                        "phi_coarse": self._safe_float(vals[0]),
                        "phi_mid": self._safe_float(vals[1]),
                        "phi_fine": self._safe_float(vals[2]),
                        "phi_ext": self._safe_float(g.phi_ext_21),
                        "p_order": self._safe_float(g.apparent_order_p),
                        "gci_fine_pct": self._safe_float(g.gci_fine_21 * 100.0),
                        "u_total": self._safe_float(g.u_numerical_total),
                        "convergence_type": g.convergence_type,
                    }
                )

        return {
            "converged": bool(res.converged),
            "iterations": int(res.iterations),
            "k_eff": self._safe_float(res.k_eff, 1.0),
            "k_eff_std": self._safe_float(res.k_eff_std, 0.0),
            "max_t_fuel_k": self._safe_float(np.max(fb["t_fuel"])),
            "max_t_out_k": self._safe_float(np.max(session.state.temperature[-1, :])),
            "max_void": self._safe_float(np.max(session.state.void_fraction)),
            "delta_p_pa": self._safe_float(
                np.mean(session.state.pressure[0, :] - session.state.pressure[-1, :])
            ),
            "power_conservation_err": self._safe_float(res.power_conservation_err),
            "mass_conservation_err": self._safe_float(res.mass_conservation_err),
            "energy_conservation_err": self._safe_float(res.energy_conservation_err),
            "elapsed_s": self._safe_float(time.perf_counter() - t0),
            "n_z": n_z,
            "relaxation_scheme": scheme,
            "total_power_mw": self._safe_float(total_p * 1.0e-6),
            "history": history,
            "profiles": {
                "z_m": [self._safe_float(v) for v in z_centers],
                "q_axial_kw_m": [self._safe_float(v) for v in q_ax_kw_m],
                "t_fuel_axial_k": [self._safe_float(v) for v in tf_ax],
                "rho_axial_kg_m3": [self._safe_float(v) for v in rho_ax],
            },
            "gci": gci_rows,
            "assembly_height_m": self._safe_float(assembly.height),
        }

    def generate_coupling_precice_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Gera e salva `precice-config-<scenario>.xml` no diretório de saída."""
        from pysubchannel.coupling import PRECICE_SCENARIOS, generate_precice_config_xml

        scenario = str(payload.get("scenario", "three_way_openfoam_subchannel_offbeat")).strip()
        if scenario not in PRECICE_SCENARIOS:
            raise ValueError(
                f"Cenário preCICE inválido: '{scenario}'. Use um de {list(PRECICE_SCENARIOS)}."
            )
        tw = max(1.0e-4, float(payload.get("time_window_size", 0.1)))
        max_t = max(tw, float(payload.get("max_time", 1.0)))
        max_it = max(1, min(int(payload.get("max_iterations", 20)), 200))
        tol = max(1.0e-12, float(payload.get("convergence_tol", 1.0e-5)))
        accel = str(payload.get("acceleration", "IQN-ILS")).strip()

        xml_text = generate_precice_config_xml(
            scenario,
            time_window_size=tw,
            max_time=max_t,
            max_iterations=max_it,
            convergence_tol=tol,
            acceleration=accel,
        )
        cp_dir = self._coupling_output_dir()
        cp_dir.mkdir(parents=True, exist_ok=True)
        fname = f"precice-config-{scenario}.xml"
        (cp_dir / fname).write_text(xml_text, encoding="utf-8")
        return {
            "filename": fname,
            "download_url": f"/api/download-artifact?path={str((cp_dir / fname).resolve()).replace(chr(92), '/')}",
            "scenario": scenario,
            "xml": xml_text,
        }

    def run_coupling_precice_demo(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Executa demonstração determinística preCICE 2/3/4-way em memória."""
        from pysubchannel.coupling import (
            PRECICE_SCENARIOS,
            InMemoryPreciceBroker,
            Multiphysics4WayConfig,
            Multiphysics4WayOrchestrator,
            PreciceCoupler,
            PreciceCouplingConfig,
            PreciceMeshInterface,
            RelaxationConfig,
            SurrogateNeutronicsDriver,
        )

        scenario = str(payload.get("scenario", "three_way_openfoam_subchannel_offbeat")).strip()
        if scenario not in PRECICE_SCENARIOS:
            raise ValueError(
                f"Cenário preCICE inválido: '{scenario}'. Use um de {list(PRECICE_SCENARIOS)}."
            )
        cfd_inlet_mode = str(payload.get("cfd_inlet_mode", "mass_flow_enthalpy")).strip()
        structural_mode = str(payload.get("structural_mode", "robin_neumann")).strip()
        n_z = max(4, min(int(payload.get("n_z", 10)), 24))
        tw = max(0.01, float(payload.get("time_window_size", 0.1)))
        max_dr_um_in = max(0.0, min(float(payload.get("clad_creep_um", 35.0)), 150.0))

        t0 = time.perf_counter()
        session, assembly, total_p = self._build_coupling_demo_session(n_z=n_z, with_fuel=True)
        n_ch = session.geom.n_ch
        n_rods = assembly.n_rods * assembly.n_rods
        z_centers = 0.5 * (session.geom.z_nodes[:-1] + session.geom.z_nodes[1:])
        ax_bump = np.sin(math.pi * z_centers / assembly.height)
        delta_r_arr = np.broadcast_to((max_dr_um_in * 1.0e-6 * ax_bump)[:, None], (n_z, n_rods)).copy()
        p_out_base = 15.5e6
        p_out_vec = p_out_base + np.linspace(-2.5e3, 2.5e3, n_ch)

        if scenario == "four_way_openmc_openfoam_subchannel_offbeat":
            driver = SurrogateNeutronicsDriver(
                n_axial=n_z,
                n_lateral=n_ch,
                z_nodes=session.geom.z_nodes,
                total_power_w=total_p,
                seed=7,
            )

            def _cfd_fn(out_b: dict[str, Any]) -> dict[str, Any]:
                del out_b
                m0 = 3500.0 * session._base_geom.area
                h0 = session.state.enthalpy[0, :].copy()
                return {"mass_flow_in": m0, "enthalpy_in": h0, "pressure_out": p_out_vec}

            def _struct_fn(sb: dict[str, Any], q_ch: Any) -> dict[str, Any]:
                t_bulk = sb["t_bulk"]
                q_rod_avg = float(np.mean(q_ch)) * (n_ch / max(n_rods, 1))
                q_wall_rod = np.full((n_z, n_rods), q_rod_avg, dtype=np.float64)
                t_doppler = np.maximum(t_bulk, 560.0) + 320.0
                return {
                    "delta_r_clad": delta_r_arr,
                    "q_wall_rod": q_wall_rod,
                    "t_fuel_doppler": t_doppler,
                }

            orch = Multiphysics4WayOrchestrator(
                session,
                driver,
                Multiphysics4WayConfig(
                    total_power_w=total_p,
                    max_outer_iterations=12,
                    relaxation=RelaxationConfig(scheme="aitken", omega=0.5),
                ),
                cfd_exchange_fn=_cfd_fn,
                structural_exchange_fn=_struct_fn,
            )
            res = orch.run()
            hist = [
                {
                    "step": int(rec.iteration),
                    "residual": self._safe_float(rec.residual),
                    "k_eff": self._safe_float(rec.k_eff, 1.0),
                    "mass_err": self._safe_float(rec.mass_conservation_err),
                    "energy_err": self._safe_float(rec.energy_conservation_err),
                }
                for rec in res.history
            ]
            dp_ch = session.state.pressure[0, :] - session.state.pressure[-1, :]
            return {
                "scenario": scenario,
                "cfd_inlet_mode": cfd_inlet_mode,
                "structural_mode": structural_mode,
                "converged": bool(res.converged),
                "iterations": int(res.iterations),
                "k_eff": self._safe_float(res.k_eff, 1.0),
                "max_delta_r_um": self._safe_float(np.max(delta_r_arr) * 1.0e6),
                "delta_p_min_pa": self._safe_float(np.min(dp_ch)),
                "delta_p_max_pa": self._safe_float(np.max(dp_ch)),
                "mass_conservation_err": self._safe_float(res.mass_conservation_err),
                "energy_conservation_err": self._safe_float(res.energy_conservation_err),
                "elapsed_s": self._safe_float(time.perf_counter() - t0),
                "history": hist,
                "exchanged_fields": [
                    "Power (OpenMC→PySubchannel)",
                    "T_cool, rho_cool (PySubchannel→OpenMC)",
                    f"CFD Inlet ({cfd_inlet_mode}) & PressureOut (OpenFOAM↔PySubchannel)",
                    "delta_r_clad, q'_wall, T_doppler (OFFBEAT↔PySubchannel→OpenMC)",
                ],
            }

        # 2-way / 3-way via InMemoryPreciceBroker
        has_cfd = scenario in ("openfoam_subchannel", "three_way_openfoam_subchannel_offbeat")
        has_off = scenario in ("offbeat_subchannel", "three_way_openfoam_subchannel_offbeat")
        broker = InMemoryPreciceBroker(time_window_size=tw, max_time=tw * 2.0, max_subiterations=2)
        part = broker.register_participant("PySubchannel")

        cfd_in_if: PreciceMeshInterface | None = None
        cfd_out_if: PreciceMeshInterface | None = None
        st_if: PreciceMeshInterface | None = None
        if has_cfd:
            pos_ch = np.column_stack(
                [np.arange(n_ch, dtype=np.float64) * 12.6e-3, np.zeros(n_ch), np.zeros(n_ch)]
            )
            cfd_in_if = PreciceMeshInterface("CFDInletMesh", pos_ch)
            cfd_out_if = PreciceMeshInterface("CFDOutletMesh", pos_ch)
            m0 = 3500.0 * session._base_geom.area
            h0 = session.state.enthalpy[0, :].copy()
            if cfd_inlet_mode == "velocity_temperature":
                rho0 = 735.0
                v0 = m0 / (rho0 * session._base_geom.area)
                t0_k = np.full(n_ch, 295.0 + 273.15, dtype=np.float64)
                broker.put_data("CFDInletMesh", "Velocity", v0)
                broker.put_data("CFDInletMesh", "Temperature", t0_k)
            else:
                broker.put_data("CFDInletMesh", "MassFlow", m0)
                broker.put_data("CFDInletMesh", "Enthalpy", h0)
            broker.put_data("CFDOutletMesh", "Pressure", p_out_vec)

        if has_off:
            pos_rods = np.zeros((n_z * n_rods, 3), dtype=np.float64)
            st_if = PreciceMeshInterface("StructuralRodsMesh", pos_rods)
            broker.put_data("StructuralRodsMesh", "CladOuterRadiusDelta", delta_r_arr.ravel())
            if structural_mode == "robin_neumann":
                q_wall_rod = np.full((n_z, n_rods), 20.0e3, dtype=np.float64)
                t_dopp = np.full((n_z, n_rods), 920.0, dtype=np.float64)
                broker.put_data("StructuralRodsMesh", "WallLinearHeatRate", q_wall_rod.ravel())
                broker.put_data("StructuralRodsMesh", "FuelDopplerTemperature", t_dopp.ravel())

        coupler = PreciceCoupler(
            session,
            part,
            PreciceCouplingConfig(
                steady=True,
                dt_max=tw,
                cfd_inlet_mode=cfd_inlet_mode,
                structural_mode=structural_mode,
            ),
            cfd_inlet=cfd_in_if,
            cfd_outlet=cfd_out_if,
            structural_rods=st_if,
        )
        res = coupler.run()
        dp_ch = session.state.pressure[0, :] - session.state.pressure[-1, :]
        fields_list: list[str] = []
        if has_cfd:
            fields_list.append(
                f"CFD Inlet ({cfd_inlet_mode}) & PressureOut vetorial (OpenFOAM↔PySubchannel)"
            )
        if has_off:
            fields_list.append(
                f"Estrutural ({structural_mode}): delta_r_clad, t_bulk, htc, pressure"
            )
        return {
            "scenario": scenario,
            "cfd_inlet_mode": cfd_inlet_mode,
            "structural_mode": structural_mode,
            "converged": bool(res.converged),
            "iterations": int(res.iterations),
            "checkpoint_writes": int(part.checkpoint_writes),
            "checkpoint_reads": int(part.checkpoint_reads),
            "max_delta_r_um": self._safe_float(np.max(delta_r_arr) * 1.0e6) if has_off else 0.0,
            "delta_p_min_pa": self._safe_float(np.min(dp_ch)),
            "delta_p_max_pa": self._safe_float(np.max(dp_ch)),
            "mass_conservation_err": self._safe_float(res.mass_conservation_err),
            "energy_conservation_err": self._safe_float(res.energy_conservation_err),
            "elapsed_s": self._safe_float(time.perf_counter() - t0),
            "history": [
                {
                    "step": int(res.iterations),
                    "residual": self._safe_float(res.final_residual),
                    "mass_err": self._safe_float(res.mass_conservation_err),
                    "energy_err": self._safe_float(res.energy_conservation_err),
                }
            ],
            "exchanged_fields": fields_list,
        }

    def export_coupling_fmi_package(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Gera `modelDescription.xml` e pacote `.fmu` portátil no diretório de saída."""
        from pysubchannel.coupling import (
            FMU_VARIABLES,
            export_fmu,
            generate_model_description_xml,
        )

        inlet_bc_type = str(payload.get("inlet_bc_type", "enthalpy")).strip().lower()
        if inlet_bc_type not in ("enthalpy", "temperature"):
            raise ValueError("inlet_bc_type deve ser 'enthalpy' ou 'temperature'.")
        raw_name = str(payload.get("model_name", "PySubchannelFMU")).strip()
        model_name = "".join(ch for ch in raw_name if ch.isalnum() or ch in ("_", "-")) or "PySubchannelFMU"

        cp_dir = self._coupling_output_dir()
        cp_dir.mkdir(parents=True, exist_ok=True)
        out_fmu = cp_dir / f"{model_name}.fmu"
        demo_yaml = Path(__file__).resolve().parents[3] / "examples" / "multiphysics_coupling" / "multiphysics_coupling_demo.yaml"
        if demo_yaml.is_file():
            export_fmu(
                demo_yaml,
                out_fmu,
                inlet_bc_type=inlet_bc_type,
                model_name=model_name,
                build_with_pythonfmu=False,
            )
        else:
            with tempfile.TemporaryDirectory() as td:
                tmp_yaml = Path(td) / "base.yaml"
                tmp_yaml.write_text("case:\n  name: fmu_base\n", encoding="utf-8")
                export_fmu(
                    tmp_yaml,
                    out_fmu,
                    inlet_bc_type=inlet_bc_type,
                    model_name=model_name,
                    build_with_pythonfmu=False,
                )

        xml_text = generate_model_description_xml(model_name, inlet_bc_type=inlet_bc_type)
        vars_out = [
            {
                "name": v.name,
                "vr": int(v.value_reference),
                "causality": v.causality,
                "unit": v.unit,
                "description": v.description,
            }
            for v in FMU_VARIABLES
            if (inlet_bc_type == "enthalpy" and v.name != "t_inlet")
            or (inlet_bc_type == "temperature" and v.name != "h_inlet")
        ]
        return {
            "filename": out_fmu.name,
            "download_url": f"/api/download-artifact?path={str(out_fmu.resolve()).replace(chr(92), '/')}",
            "model_name": model_name,
            "inlet_bc_type": inlet_bc_type,
            "model_description_xml": xml_text,
            "variables": vars_out,
        }

    def run_coupling_fmi_demo(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Executa co-simulação FMI 2.0 CS com `SimplePrimaryLoopModel`."""
        from pysubchannel.coupling import (
            FMICoSimMaster,
            PySubchannelFMUSlave,
            SimplePrimaryLoopModel,
        )

        inlet_bc_type = str(payload.get("inlet_bc_type", "enthalpy")).strip().lower()
        if inlet_bc_type not in ("enthalpy", "temperature"):
            raise ValueError("inlet_bc_type deve ser 'enthalpy' ou 'temperature'.")
        t_end = max(0.5, min(float(payload.get("t_end", 4.0)), 20.0))
        dt = max(0.1, min(float(payload.get("dt", 0.5)), 2.0))
        implicit = bool(payload.get("implicit", False))
        n_z = max(4, min(int(payload.get("n_z", 8)), 20))
        coastdown_tau = max(1.0, min(float(payload.get("pump_coastdown_tau_s", 12.0)), 100.0))

        t0 = time.perf_counter()
        session, _, _ = self._build_coupling_demo_session(n_z=n_z, with_fuel=True)
        m_nom = float(np.sum(session.state.mass_flow[0, :]))
        h_nom = float(np.mean(session.state.enthalpy[0, :]))
        p_nom = float(np.mean(session.state.pressure[-1, :]))

        slave = PySubchannelFMUSlave(
            session,
            inlet_bc_type=inlet_bc_type,
            model_name="PySubchannelFMU",
            steady_step=True,
        )
        loop_model = SimplePrimaryLoopModel(
            mass_flow_nom=m_nom,
            h_cold_leg_nom=h_nom,
            pressure_out_nom=p_nom,
            tau_loop_s=4.0,
            pump_coastdown_tau_s=coastdown_tau,
        )
        master = FMICoSimMaster(slave, loop_model, implicit=implicit)
        res = master.run(t_start=0.0, t_end=t_end, dt=dt)

        return {
            "converged": bool(res.converged_all),
            "inlet_bc_type": inlet_bc_type,
            "implicit": implicit,
            "implicit_rollbacks": int(res.implicit_rollbacks),
            "max_mass_err": self._safe_float(res.max_mass_err),
            "max_energy_err": self._safe_float(res.max_energy_err),
            "elapsed_s": self._safe_float(time.perf_counter() - t0),
            "times_s": [self._safe_float(t) for t in res.times_s],
            "series": {
                "t_out_k": [self._safe_float(r.get("t_out_mixed")) for r in res.records],
                "delta_p_kpa": [self._safe_float(r.get("delta_p_core")) * 1.0e-3 for r in res.records],
                "total_power_mw": [self._safe_float(r.get("total_power_w")) * 1.0e-6 for r in res.records],
                "mass_flow_kg_s": [self._safe_float(r.get("mass_flow_out")) for r in res.records],
                "min_dnbr": [self._safe_float(r.get("min_dnbr")) for r in res.records],
                "max_void": [self._safe_float(r.get("max_void_fraction")) for r in res.records],
            },
        }
