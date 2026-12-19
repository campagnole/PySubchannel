from __future__ import annotations

import copy
import csv
import importlib.util
import math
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

import numpy as np
import yaml

from pysubchannel.backends.base import SimulationCancelledError, SolverConfig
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
    PWRAssembly,
    build_guide_tube_mask,
    build_pwr_square_bundle,
    build_radial_power_factors,
    get_standard_guide_tube_positions,
    map_rod_power_to_subchannels,
)
from pysubchannel.core.core_map import (
    CoreBypassSpec,
    CoreModel,
    LowerNozzleSpec,
    ReactorCoreBuilder,
    SpiderSpec,
    UpperNozzleSpec,
)
from pysubchannel.core.database import (
    AssemblyDatabase,
    KineticsDatabase,
    MaterialDatabase,
    SpacerGridDatabase,
)
from pysubchannel.core.fuel import (
    FuelRodSpec,
    FuelRodState,
    solve_bundle_fuel_rods,
    solve_core_fuel_rods,
)
from pysubchannel.core.geometry import SubchannelGeometry
from pysubchannel.core.grids import SpacerGridSpec, get_standard_spacer_grid_bank
from pysubchannel.core.properties import build_analytic_pwr_table, build_iapws_table
from pysubchannel.core.state import FluidTable2D, SubchannelState
from pysubchannel.io.input_file import SimulationInput
from pysubchannel.io.presets import (
    list_db_templates,
    list_presets,
    load_preset_mapping,
    read_db_template_text,
    read_preset_text,
)
from pysubchannel.io.runner import build_simulation
from pysubchannel.io.schema import InputValidationError
from pysubchannel.io.transient_runner import TransientRunner, TransientRunResult
from pysubchannel.io.vtk_export import (
    export_core_vtu,
    export_fuel_rods_vtu,
    export_pvd_collection,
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


CORE_PRESET_IDS = frozenset(
    {
        "core_heterogeneous_mixed",
        "core_nuscale",
        "core_custom_reactor",
        "core_minicore_3x3_zooming",
        "core_beavrs_quarter_lumped",
        "core_beavrs_quarter_zooming",
        "core_beavrs_quarter_pin_by_pin",
        "core_beavrs_full_lumped",
    }
)

YAML_BASED_CORE_PRESETS = frozenset(
    {
        "core_heterogeneous_mixed",
        "core_nuscale",
        "core_custom_reactor",
    }
)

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


def _parse_heterogeneous_gui_inputs(
    types_yaml: str,
    map_spec: str,
) -> tuple[dict[str, Any], list[str] | None, dict[str, str]]:
    """Interpreta os campos YAML de elementos distintos (v0.3.2) informados na sidebar da GUI."""
    types_dict: dict[str, Any] = {}
    raw_txt = (types_yaml or "").strip()
    if raw_txt:
        try:
            loaded = yaml.safe_load(raw_txt)
        except yaml.YAMLError as exc:
            raise ValueError(f"YAML inválido em 'Tipos de Elementos Combustíveis': {exc}") from exc
        if not isinstance(loaded, dict) or not loaded:
            raise ValueError(
                "O campo 'Tipos de Elementos Combustíveis' deve ser um mapeamento YAML "
                "(ex.: `lta_fino_ifm: {rod_diameter: 9.14 mm}`)."
            )
        if (
            len(loaded) == 1
            and "assembly_types" in loaded
            and isinstance(loaded["assembly_types"], dict)
        ):
            loaded = loaded["assembly_types"]
        types_dict = dict(loaded)

    map_rows: list[str] | None = None
    overrides: dict[str, str] = {}
    spec_txt = (map_spec or "").strip()
    if spec_txt:
        lines = [ln.strip() for ln in spec_txt.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if any((":" in ln or "=" in ln) for ln in lines):
            for token in spec_txt.replace("\n", ";").split(";"):
                tok = token.strip()
                if not tok or tok.startswith("#"):
                    continue
                sep = ":" if ":" in tok else ("=" if "=" in tok else "")
                if not sep:
                    raise ValueError(
                        f"Distribuição de tipo inválida: '{tok}'. Use 'ay,ax: nome_tipo' "
                        "(ex.: '1,1: anomalo_deformado') ou uma matriz 2D separada por espaços."
                    )
                coord_s, name_s = tok.split(sep, 1)
                parts = [p.strip() for p in coord_s.split(",") if p.strip()]
                if len(parts) != 2:
                    raise ValueError(
                        f"Coordenada de elemento inválida: '{coord_s}'. Use 'ay,ax'."
                    )
                key = f"{int(parts[0])},{int(parts[1])}"
                t_name = name_s.strip()
                if not t_name:
                    raise ValueError(f"Nome do tipo de elemento ausente para '{key}'.")
                overrides[key] = t_name
        else:
            map_rows = lines

    return types_dict, map_rows, overrides


def _examples_inputs_dir() -> Path | None:
    cand = Path(__file__).resolve().parents[3] / "examples" / "inputs"
    return cand if cand.is_dir() else None


def get_databases_catalog() -> dict[str, Any]:
    """Retorna metadados completos dos bancos YAML modulares (`materials`, `spacer_grids`, `assemblies`)."""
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
    delayed_out: list[dict[str, Any]] = []
    for kname in kdb.list_delayed_presets():
        dp = kdb.get_delayed_preset(kname)
        delayed_out.append(
            {
                "name": dp.name,
                "display_name": dp.display_name,
                "beta_total": dp.beta_total,
                "beta_pcm": round(dp.beta_total * 1e5, 2),
                "lambda_gen": dp.lambda_gen,
                "n_groups": len(dp.beta_i),
                "citation": dp.citation,
            }
        )
    decay_out: list[dict[str, Any]] = []
    for dname in kdb.list_decay_presets():
        dh = kdb.get_decay_preset(dname)
        decay_out.append(
            {
                "name": dh.name,
                "display_name": dh.display_name,
                "n_groups": len(dh.lambda_s_inv),
                "q_fission_mev": dh.q_fission_mev,
                "citation": dh.citation,
            }
        )
    act = kdb.actinides
    kinetics_out = {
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
    }

    return {
        "materials": materials_out,
        "fuel_rod_presets": rod_presets_out,
        "drag_coefficients": gdb.list_drag_table(),
        "grid_templates": grid_templates_out,
        "grid_banks": grid_banks_out,
        "assemblies": assemblies_out,
        "kinetics": kinetics_out,
    }


def get_transient_presets_catalog() -> list[dict[str, Any]]:
    """Retorna presets prontos de transiente para a interface gráfica (Anel 3)."""
    return [
        {
            "id": "scram_decay",
            "label": "SCRAM + Calor de Decaimento (ANS-5.1)",
            "description": "Corte rápido da fissão imediata (1.0 -> 0.0 em 0.5 s) mantendo calor de decaimento ANSI/ANS-5.1.",
            "transient": {
                "enabled": True,
                "t_start": 0.0,
                "t_end": 10.0,
                "dt": 0.5,
                "dt_min": 1.0e-4,
                "interpolation": "linear",
                "power_factor": [[0.0, 1.0], [0.5, 0.0], [10.0, 0.0]],
                "decay_heat": {
                    "enabled": True,
                    "preset": "ans51_1979_u235_thermal",
                    "operating_time_s": 3.1536e7,
                    "safety_factor": 1.0,
                    "include_actinides": True,
                },
            },
        },
        {
            "id": "lofa_coastdown",
            "label": "LOFA — Perda de Vazão (Coastdown)",
            "description": "Desaceleração da bomba reduzindo a vazão de 100% para 45% em 5 s.",
            "transient": {
                "enabled": True,
                "t_start": 0.0,
                "t_end": 6.0,
                "dt": 0.5,
                "dt_min": 1.0e-4,
                "interpolation": "linear",
                "mass_flow_factor": [[0.0, 1.0], [1.5, 0.72], [4.0, 0.48], [6.0, 0.45]],
            },
        },
        {
            "id": "power_ramp",
            "label": "Rampa de Potência (+25%)",
            "description": "Elevação controlada de potência térmica de 100% para 125% em 4 s.",
            "transient": {
                "enabled": True,
                "t_start": 0.0,
                "t_end": 5.0,
                "dt": 0.5,
                "dt_min": 1.0e-4,
                "interpolation": "linear",
                "power_factor": [[0.0, 1.0], [4.0, 1.25], [5.0, 1.25]],
            },
        },
        {
            "id": "depressurization",
            "label": "Despressurização (15.5 -> 13.0 MPa)",
            "description": "Rampa de despressurização na saída induzindo aumento da fração de vazio (flashing).",
            "transient": {
                "enabled": True,
                "t_start": 0.0,
                "t_end": 5.0,
                "dt": 0.5,
                "dt_min": 1.0e-4,
                "interpolation": "linear",
                "pressure_out": [[0.0, "15.5 MPa"], [5.0, "13.0 MPa"]],
            },
        },
        {
            "id": "ria_pke",
            "label": "RIA — Cinética Pontual 0D (+200 pcm)",
            "description": "Inserção de reatividade (+200 pcm) autolimitada por feedback Doppler (PKE 6 grupos + ANS-5.1).",
            "transient": {
                "enabled": True,
                "t_start": 0.0,
                "t_end": 3.0,
                "dt": 0.25,
                "dt_min": 1.0e-4,
                "interpolation": "linear",
                "kinetics": {
                    "enabled": True,
                    "preset": "pwr_uo2_boc",
                    "alpha_doppler": "-3.0 pcm/K",
                    "alpha_moderator": "-10.0 pcm/K",
                    "alpha_density": 0.0,
                    "rho_ext": [[0.0, "0 pcm"], [0.25, "200 pcm"], [3.0, "200 pcm"]],
                },
                "decay_heat": {
                    "enabled": True,
                    "preset": "ans51_1979_u235_thermal",
                    "operating_time_s": 3.1536e7,
                    "safety_factor": 1.0,
                    "include_actinides": True,
                },
            },
        },
    ]


def get_yaml_presets_catalog() -> list[dict[str, Any]]:
    """Lista presets YAML oficiais, exemplos didáticos e templates de bancos customizados."""
    items: list[dict[str, Any]] = []
    for p in list_presets().values():
        items.append(
            {
                "id": p.name,
                "name": p.name,
                "label": f"[Preset] {p.name} ({p.mode})",
                "mode": p.mode,
                "category": "official",
                "filename": f"io/presets/{p.filename}",
                "description": p.description,
            }
        )
    for t in list_db_templates().values():
        items.append(
            {
                "id": f"db:{t.name}",
                "name": t.name,
                "label": f"[Banco YAML] {t.name}",
                "mode": t.kind,
                "category": "database",
                "filename": f"data/templates/{t.filename}",
                "description": t.description,
            }
        )
    ex_dir = _examples_inputs_dir()
    if ex_dir is not None:
        for path in sorted(ex_dir.glob("*.yaml")):
            desc = ""
            try:
                raw = yaml.safe_load(path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    case_d = raw.get("case")
                    if isinstance(case_d, dict) and case_d.get("description"):
                        desc = str(case_d["description"])
            except Exception:  # noqa: BLE001
                desc = ""
            items.append(
                {
                    "id": f"example:{path.stem}",
                    "name": path.stem,
                    "label": f"[Exemplo] {path.name}",
                    "mode": "yaml",
                    "category": "example",
                    "filename": f"examples/inputs/{path.name}",
                    "description": desc or f"Arquivo de exemplo completo em examples/inputs/{path.name}.",
                }
            )
    return items


def read_yaml_preset_text(preset_id: str) -> dict[str, Any]:
    """Lê o conteúdo YAML comentado de um preset oficial, template de banco ou exemplo didático."""
    key = preset_id.strip()
    if not key or ".." in key or "/" in key or "\\" in key:
        raise ValueError(f"Identificador de preset YAML inválido: {preset_id!r}.")

    if key.startswith("db:"):
        stem = key.removeprefix("db:").strip()
        text, path = read_db_template_text(stem)
        return {
            "id": key,
            "filename": f"data/templates/{path.name}",
            "kind": "database",
            "yaml": text,
        }

    if key.startswith("example:"):
        stem = key.removeprefix("example:").strip()
        ex_dir = _examples_inputs_dir()
        if ex_dir is None:
            raise FileNotFoundError("Diretório `examples/inputs/` não encontrado neste ambiente.")
        fpath = (ex_dir / f"{stem}.yaml").resolve()
        if not fpath.is_file() or fpath.parent != ex_dir.resolve():
            raise FileNotFoundError(f"Exemplo YAML não encontrado: {stem!r}.")
        return {
            "id": key,
            "filename": f"examples/inputs/{fpath.name}",
            "kind": "simulation",
            "yaml": fpath.read_text(encoding="utf-8"),
        }

    text, path = read_preset_text(key)
    return {
        "id": key,
        "filename": f"io/presets/{path.name}",
        "kind": "simulation",
        "yaml": text,
    }


def _parse_zoom_assemblies(spec: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    if not spec or not spec.strip():
        return out
    for token in spec.replace("\n", ";").split(";"):
        tok = token.strip()
        if not tok:
            continue
        parts = [p.strip() for p in tok.split(",") if p.strip()]
        if len(parts) != 2:
            raise ValueError(
                f"Elemento de zooming inválido: '{tok}'. Use formato 'ay,ax' (ex.: '7,8; 8,8')."
            )
        out.append((int(parts[0]), int(parts[1])))
    return out


def _parse_blockage_spec(
    spec: str,
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int, int, int], float]]:
    """Interpreta especificações de bloqueio: 'ay,ax:eps' (elemento) ou 'ay,ax,iy,ix:eps' (subcanal)."""
    assy_blk: dict[tuple[int, int], float] = {}
    sub_blk: dict[tuple[int, int, int, int], float] = {}
    if not spec or not spec.strip():
        return assy_blk, sub_blk
    for token in spec.replace("\n", ";").split(";"):
        tok = token.strip()
        if not tok:
            continue
        sep = ":" if ":" in tok else ("=" if "=" in tok else "")
        if not sep:
            raise ValueError(
                f"Bloqueio inválido: '{tok}'. Use 'ay,ax:eps' ou 'ay,ax,iy,ix:eps' (eps em [0, 1])."
            )
        coord_s, val_s = tok.split(sep, 1)
        parts = [int(p.strip()) for p in coord_s.split(",") if p.strip()]
        eps = float(val_s.strip())
        if len(parts) == 2:
            assy_blk[(parts[0], parts[1])] = eps
        elif len(parts) == 4:
            sub_blk[(parts[0], parts[1], parts[2], parts[3])] = eps
        else:
            raise ValueError(
                f"Coordenada de bloqueio inválida: '{coord_s}'. Use 2 índices (elemento) ou 4 (subcanal)."
            )
    return assy_blk, sub_blk


def _parse_spider_spec(spec: str) -> dict[tuple[int, int], float]:
    """Interpreta inserções da aranha (RCCA): 'ay,ax:ins' com ins em [0, 1] (0=ARO, 1=ARI)."""
    out: dict[tuple[int, int], float] = {}
    if not spec or not spec.strip():
        return out
    for token in spec.replace("\n", ";").split(";"):
        tok = token.strip()
        if not tok:
            continue
        sep = ":" if ":" in tok else ("=" if "=" in tok else "")
        if not sep:
            raise ValueError(
                f"Posição de aranha inválida: '{tok}'. Use 'ay,ax:insercao' (ex.: '7,7:1.0')."
            )
        coord_s, val_s = tok.split(sep, 1)
        parts = [int(p.strip()) for p in coord_s.split(",") if p.strip()]
        if len(parts) != 2:
            raise ValueError(f"Coordenada de aranha inválida: '{coord_s}'. Use 'ay,ax'.")
        out[(parts[0], parts[1])] = float(val_s.strip())
    return out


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
    # Grades espaçadoras (Onda 1 + Modelo Anexo A Santos 2012 & Mistura Pós-Grade)
    spacer_grid_preset: str = "legacy_mid"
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
    # Condução 1D na vareta combustível (Banco Modular `materials.yaml`)
    solve_fuel: bool = True
    fuel_material: str = "uo2_95td"
    clad_material: str = "zircaloy_4"
    fuel_porosity: float | None = None
    materials_db_path: str = ""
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
    # Núcleo completo multi-escala, bocais, bloqueios e aranha (Onda 3)
    core_symmetry: str = "quarter"             # "quarter" ou "full"
    core_fidelity: str = "lumped_1ch"          # "lumped_1ch", "lumped_4ch", "zooming", "pin_by_pin"
    core_boundary_mode: str = "shared"         # "shared" ou "split"
    core_inlet_bc_mode: str = "uniform_pressure"  # "uniform_pressure" ou "mass_flow"
    core_linear_solver: str = "auto"           # "auto", "pcg_2level", "pcg_pyamg", "pcg_ssor"
    core_total_power_mw: float = 3411.0
    core_total_flow_kg_s: float = 17400.0
    core_radial_profile: str = "beavrs"        # "beavrs", "cosine", "uniform"
    core_bypass_enabled: bool = True
    core_bypass_flow_fraction: float = 0.05
    core_zoom_assemblies: str = "7,8"
    lower_nozzle_k: float = 1.8
    upper_nozzle_k: float = 1.4
    inlet_blockage_spec: str = ""              # ex.: "7,8:0.4" ou "7,8,9,9:1.0"
    outlet_blockage_spec: str = ""             # ex.: "7,8,9,9:1.0"
    spider_insertion_spec: str = ""            # ex.: "7,7:1.0; 9,9:0.5"
    spider_k_seated: float = 2.5
    spider_blockage_seated: float = 0.25
    # Núcleo heterogêneo & combustível anômalo (v0.3.2)
    core_heterogeneous_enabled: bool = False
    core_assembly_types_yaml: str = ""
    core_assembly_type_map_spec: str = ""
    # Modo transiente (v0.4.0)
    transient_enabled: bool = False
    transient: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimulationRequest:
        preset_id = str(data.get("preset", "pwr_3x3"))
        base = dict(get_preset_defaults(preset_id))
        base.update({k: v for k, v in data.items() if v is not None})

        def _f(key: str, default: float) -> float:
            return float(base.get(key, default))

        def _f_opt(key: str) -> float | None:
            val = base.get(key, None)
            if val in (None, ""):
                return None
            return float(val)

        def _s_opt(key: str) -> str:
            val = base.get(key, "")
            return "" if val is None else str(val).strip()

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
            grid_template=_s_opt("grid_template"),
            grid_strap_thickness_mm=_f_opt("grid_strap_thickness_mm"),
            grid_strap_height_mm=_f_opt("grid_strap_height_mm"),
            grid_strap_shape=_s_opt("grid_strap_shape").lower(),
            grid_spring_shape=_s_opt("grid_spring_shape").lower(),
            grid_dimple_shape=_s_opt("grid_dimple_shape").lower(),
            grid_eps_strap=_f_opt("grid_eps_strap"),
            grid_eps_spring=_f_opt("grid_eps_spring"),
            grid_eps_dimple=_f_opt("grid_eps_dimple"),
            grid_eps_weld_up=_f_opt("grid_eps_weld_up"),
            grid_eps_weld_down=_f_opt("grid_eps_weld_down"),
            grid_eps_vane=_f_opt("grid_eps_vane"),
            grid_vane_angle_deg=_f_opt("grid_vane_angle_deg"),
            grid_vane_drag_type=_s_opt("grid_vane_drag_type").lower(),
            grid_chun_oh_form_mode=_s_opt("grid_chun_oh_form_mode").lower(),
            grid_mixing_decay_model=_s_opt("grid_mixing_decay_model").lower(),
            grid_decay_length_mix_dh=_f_opt("grid_decay_length_mix_dh"),
            grid_decay_length_vane_dh=_f_opt("grid_decay_length_vane_dh"),
            grid_vane_decay_near_weight=_f_opt("grid_vane_decay_near_weight"),
            grid_decay_length_vane_near_dh=_f_opt("grid_decay_length_vane_near_dh"),
            grids_db_path=_s_opt("grids_db_path"),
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
            fuel_material=_s_opt("fuel_material") or "uo2_95td",
            clad_material=_s_opt("clad_material") or "zircaloy_4",
            fuel_porosity=_f_opt("fuel_porosity"),
            materials_db_path=_s_opt("materials_db_path"),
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
            core_symmetry=str(base.get("core_symmetry", "quarter")).strip().lower(),
            core_fidelity=str(base.get("core_fidelity", "lumped_1ch")).strip().lower(),
            core_boundary_mode=str(base.get("core_boundary_mode", "shared")).strip().lower(),
            core_inlet_bc_mode=str(base.get("core_inlet_bc_mode", "uniform_pressure")).strip().lower(),
            core_linear_solver=str(base.get("core_linear_solver", "auto")).strip().lower(),
            core_total_power_mw=_f("core_total_power_mw", 3411.0),
            core_total_flow_kg_s=_f("core_total_flow_kg_s", 17400.0),
            core_radial_profile=str(base.get("core_radial_profile", "beavrs")).strip().lower(),
            core_bypass_enabled=_b("core_bypass_enabled", True),
            core_bypass_flow_fraction=_f("core_bypass_flow_fraction", 0.05),
            core_zoom_assemblies=str(base.get("core_zoom_assemblies", "7,8")),
            lower_nozzle_k=_f("lower_nozzle_k", 1.8),
            upper_nozzle_k=_f("upper_nozzle_k", 1.4),
            inlet_blockage_spec=str(base.get("inlet_blockage_spec", "")),
            outlet_blockage_spec=str(base.get("outlet_blockage_spec", "")),
            spider_insertion_spec=str(base.get("spider_insertion_spec", "")),
            spider_k_seated=_f("spider_k_seated", 2.5),
            spider_blockage_seated=_f("spider_blockage_seated", 0.25),
            core_heterogeneous_enabled=_b("core_heterogeneous_enabled", False),
            core_assembly_types_yaml=str(base.get("core_assembly_types_yaml", "")),
            core_assembly_type_map_spec=str(base.get("core_assembly_type_map_spec", "")),
            transient_enabled=_b("transient_enabled", False),
            transient=(
                copy.deepcopy(base["transient"])
                if isinstance(base.get("transient"), dict)
                else None
            ),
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
            "id": "santos_2012_cdtn_5x5",
            "name": "Feixe 5×5 CDTN — Santos (2012) Grade Protótipo ASC (Anexo A)",
            "description": (
                "Feixe experimental 5×5 CDTN com grade protótipo aletada ASC (P=12,32 mm, D=9,20 mm, "
                "H=1,85 m — Santos 2012), modelo mecanístico Chun-Oh/In (Anexo A) e decaimento Yang-Chung."
            ),
            "mode": "bundle",
            "defaults": {
                "preset": "santos_2012_cdtn_5x5",
                "n_rods": 5,
                "pitch_mm": 12.32,
                "rod_diameter_mm": 9.20,
                "guide_tube_diameter_mm": None,
                "guide_tube_arrangement": "none",
                "guide_tube_positions": [],
                "wall_distance_mm": 9.535,
                "boundary_condition": "wall",
                "height_m": 1.85,
                "n_z": 24,
                "k_grid_mid": 0.95,
                "spacer_grid_preset": "santos_2012_cdtn_5x5",
                "grid_loss_model": "chun_oh_in",
                "vane_pattern": "checkerboard_swirl",
                "vane_crossflow_mode": "momentum",
                "decay_superposition": "max",
                "grid_template": "santos_2012_cdtn_asc",
                "grid_mixing_decay_model": "yang_chung_1996",
                "pressure_mpa": 15.5,
                "mass_flux": 3400.0,
                "t_inlet_c": 292.0,
                "q_rod_kw_m": 22.0,
                "hot_rod_factor": 1.35,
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
                "fuel_material": "uo2_95td",
                "clad_material": "zircaloy_4",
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
                "Elemento completo 16×16-20 (Siemens/KWU Konvoi — Angra 2, Faria & Sadde 2011): "
                "236 varetas D=10,75 mm (r_f=4,555 mm, r_ci=4,650 mm) e 20 tubos guias (289 subcanais)."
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
                "fuel_material": "uo2_inb",
                "clad_material": "zircaloy_4",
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
            "name": "Elemento PWR 16×16-21 Angra 1 — 16STD (Zry-4, D=9,50 mm)",
            "description": (
                "Elemento 16×16-21 16STD (Boone et al. 2004; Faria & Sadde 2011): 235 varetas "
                "D=9,500 mm Zry-4 (r_f=4,096 mm, r_ci=4,178 mm), 21 tubos guias/inst., H=3,6576 m, sem IFM."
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
                "height_m": 3.6576,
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
                "fuel_material": "uo2_inb",
                "clad_material": "zircaloy_4",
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
            "id": "pwr_16x16_angra1_ngf",
            "name": "Elemento PWR 16×16-21 Angra 1 — 16NGF (ZIRLO™ + IFM, D=9,144 mm)",
            "description": (
                "Elemento avançado 16NGF (INB/KNFC/Westinghouse — Boone et al. 2004; Faria & Sadde 2011): "
                "235 varetas ZIRLO™ D=9,144 mm (r_f=3,922 mm, r_ci=4,001 mm), 21 tubos, grades ZIRLO™ + 3 IFMs."
            ),
            "mode": "bundle",
            "defaults": {
                "preset": "pwr_16x16_angra1_ngf",
                "n_rods": 16,
                "pitch_mm": 12.32,
                "rod_diameter_mm": 9.144,
                "guide_tube_diameter_mm": 12.01,
                "guide_tube_arrangement": "westinghouse_16x16",
                "guide_tube_positions": [list(p) for p in WESTINGHOUSE_16X16_GUIDE_TUBES],
                "wall_distance_mm": 6.16,
                "boundary_condition": "symmetry",
                "height_m": 3.6576,
                "n_z": 24,
                "k_grid_mid": 0.8,
                "spacer_grid_preset": "westinghouse_17x17",
                "grid_loss_model": "chun_oh_in",
                "vane_pattern": "checkerboard_swirl",
                "vane_crossflow_mode": "momentum",
                "decay_superposition": "max",
                "grid_mixing_decay_model": "yang_chung_1996",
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
                "fuel_material": "uo2_inb",
                "clad_material": "zirlo",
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

    # Presets de Núcleo Completo Multi-Escala (Onda 3 + v0.3.1 + v0.3.2)
    catalog.extend(
        [
            {
                "id": "core_heterogeneous_mixed",
                "name": "Núcleo Heterogêneo 3×3 + Anômalo (LTA + Swelling/Bowing, v0.3.2)",
                "description": (
                    "Núcleo PWR 3×3 heterogêneo combinando 3 elementos distintos: Westinghouse 17×17 "
                    "padrão, LTA 9,14 mm com 11 grades (3 IFMs) e bocal anti-detritos, e elemento "
                    "central (1,1) pino-a-pino anômalo com swelling, bowing, bloqueio axial (45%) "
                    "e gap térmico degradado."
                ),
                "mode": "core",
                "defaults": {
                    "preset": "core_heterogeneous_mixed",
                    "n_z": 18,
                    "pressure_mpa": 15.5,
                    "mass_flux": 3400.0,
                    "t_inlet_c": 292.7,
                    "axial_profile": "sine",
                    "fluid_source": default_fluid,
                    "two_phase": True,
                    "void_model": "chexal_lellouche",
                    "subcooled_boiling": True,
                    "solve_fuel": True,
                    "h_gap": 10000.0,
                    "n_fuel_rings": 8,
                    "n_clad_rings": 3,
                    "max_outer_iter": 120,
                    "tol_pressure": 1e-6,
                    "tol_enthalpy": 1e-6,
                    "beta_mixing": 0.01,
                    "relax_axial_flow": 0.6,
                    "relax_crossflow": 0.4,
                    "relax_pressure": 0.4,
                    "core_symmetry": "full",
                    "core_fidelity": "zooming",
                    "core_boundary_mode": "shared",
                    "core_inlet_bc_mode": "uniform_pressure",
                    "core_linear_solver": "pcg_2level",
                    "core_total_power_mw": 158.0,
                    "core_total_flow_kg_s": 830.0,
                    "core_radial_profile": "custom",
                    "core_bypass_enabled": True,
                    "core_bypass_flow_fraction": 0.05,
                    "core_zoom_assemblies": "1,1",
                    "lower_nozzle_k": 1.8,
                    "upper_nozzle_k": 1.4,
                    "inlet_blockage_spec": "",
                    "outlet_blockage_spec": "",
                    "spider_insertion_spec": "",
                    "spider_k_seated": 2.5,
                    "spider_blockage_seated": 0.25,
                    "core_heterogeneous_enabled": True,
                    "core_assembly_types_yaml": DEFAULT_HETEROGENEOUS_TYPES_YAML,
                    "core_assembly_type_map_spec": DEFAULT_HETEROGENEOUS_MAP_SPEC,
                },
            },
            {
                "id": "core_nuscale",
                "name": "Reator SMR NuScale NPM-160 (37 elem. NuFuel-HTP2 17×17, H=2,0 m)",
                "description": (
                    "Reator modular pequeno NuScale NPM-160 em circulação natural (37 elementos "
                    "NuFuel-HTP2 17×17 de 2,0 m, 5 grades HMP/HTP, 12,76 MPa, 258,3 °C, 160 MW, "
                    "587 kg/s, elemento central (3,3) pino-a-pino + 4 vizinhos em 4 quadrantes)."
                ),
                "mode": "core",
                "defaults": {
                    "preset": "core_nuscale",
                    "n_z": 16,
                    "pressure_mpa": 12.76,
                    "mass_flux": 1200.0,
                    "t_inlet_c": 258.3,
                    "axial_profile": "sine",
                    "fluid_source": default_fluid,
                    "two_phase": True,
                    "void_model": "chexal_lellouche",
                    "subcooled_boiling": True,
                    "solve_fuel": True,
                    "h_gap": 10000.0,
                    "n_fuel_rings": 8,
                    "n_clad_rings": 3,
                    "max_outer_iter": 120,
                    "tol_pressure": 1e-6,
                    "tol_enthalpy": 1e-6,
                    "beta_mixing": 0.01,
                    "relax_axial_flow": 0.6,
                    "relax_crossflow": 0.4,
                    "relax_pressure": 0.4,
                    "core_symmetry": "full",
                    "core_fidelity": "zooming",
                    "core_boundary_mode": "shared",
                    "core_inlet_bc_mode": "uniform_pressure",
                    "core_linear_solver": "pcg_2level",
                    "core_total_power_mw": 160.0,
                    "core_total_flow_kg_s": 587.0,
                    "core_radial_profile": "custom",
                    "core_bypass_enabled": True,
                    "core_bypass_flow_fraction": 0.065,
                    "core_zoom_assemblies": "3,3",
                    "lower_nozzle_k": 1.8,
                    "upper_nozzle_k": 1.4,
                    "inlet_blockage_spec": "",
                    "outlet_blockage_spec": "",
                    "spider_insertion_spec": "2,2:0.25; 2,4:0.25; 4,2:0.25; 4,4:0.25",
                    "spider_k_seated": 2.4,
                    "spider_blockage_seated": 0.24,
                    "core_heterogeneous_enabled": False,
                    "core_assembly_types_yaml": "",
                    "core_assembly_type_map_spec": "",
                },
            },
            {
                "id": "core_custom_reactor",
                "name": "Reator SMR Customizado (21 elem. 7×7 do Zero, Grades + Bocais)",
                "description": (
                    "Reator SMR/PWR didático 100% especificado pelo usuário: máscara octogonal 5×5 "
                    "(21 elementos 7×7 com 5 tubos guias), H=2,40 m, 5 grades, orificing, bloqueio "
                    "parcial (40%) em (2,2,4,4) e aranha RCCA."
                ),
                "mode": "core",
                "defaults": {
                    "preset": "core_custom_reactor",
                    "n_z": 16,
                    "pressure_mpa": 15.5,
                    "mass_flux": 2400.0,
                    "t_inlet_c": 290.0,
                    "axial_profile": "sine",
                    "fluid_source": default_fluid,
                    "two_phase": True,
                    "void_model": "chexal_lellouche",
                    "subcooled_boiling": True,
                    "solve_fuel": True,
                    "h_gap": 10000.0,
                    "n_fuel_rings": 8,
                    "n_clad_rings": 3,
                    "max_outer_iter": 120,
                    "tol_pressure": 1e-6,
                    "tol_enthalpy": 1e-6,
                    "beta_mixing": 0.01,
                    "relax_axial_flow": 0.6,
                    "relax_crossflow": 0.4,
                    "relax_pressure": 0.4,
                    "core_symmetry": "full",
                    "core_fidelity": "zooming",
                    "core_boundary_mode": "shared",
                    "core_inlet_bc_mode": "uniform_pressure",
                    "core_linear_solver": "pcg_2level",
                    "core_total_power_mw": 42.0,
                    "core_total_flow_kg_s": 230.0,
                    "core_radial_profile": "custom",
                    "core_bypass_enabled": True,
                    "core_bypass_flow_fraction": 0.05,
                    "core_zoom_assemblies": "2,2",
                    "lower_nozzle_k": 1.8,
                    "upper_nozzle_k": 1.4,
                    "inlet_blockage_spec": "2,2,4,4:0.40",
                    "outlet_blockage_spec": "",
                    "spider_insertion_spec": "1,1:1.0; 3,3:1.0; 2,2:0.35",
                    "spider_k_seated": 2.5,
                    "spider_blockage_seated": 0.25,
                    "core_heterogeneous_enabled": False,
                    "core_assembly_types_yaml": "",
                    "core_assembly_type_map_spec": "",
                },
            },
            {
                "id": "core_beavrs_quarter_zooming",
                "name": "Núcleo BEAVRS 17×17 — 1/4 Zooming Multi-Escala (Onda 3)",
                "description": (
                    "Quarto de núcleo Westinghouse 17×17 (56 posições = 48,25 elem. + bypass), "
                    "elemento quente (7,8) pino-a-pino acoplado 2-way aos vizinhos coarse, bocais "
                    "inferior/superior, aranha RCCA em (7,7) e pleno inferior uniforme."
                ),
                "mode": "core",
                "defaults": {
                    "preset": "core_beavrs_quarter_zooming",
                    "n_z": 12,
                    "pressure_mpa": 15.5,
                    "mass_flux": 3400.0,
                    "t_inlet_c": 292.7,
                    "axial_profile": "sine",
                    "fluid_source": default_fluid,
                    "two_phase": True,
                    "void_model": "chexal_lellouche",
                    "subcooled_boiling": True,
                    "solve_fuel": True,
                    "h_gap": 10000.0,
                    "n_fuel_rings": 8,
                    "n_clad_rings": 2,
                    "max_outer_iter": 100,
                    "tol_pressure": 1e-6,
                    "tol_enthalpy": 1e-6,
                    "beta_mixing": 0.01,
                    "relax_axial_flow": 0.6,
                    "relax_crossflow": 0.4,
                    "relax_pressure": 0.4,
                    "core_symmetry": "quarter",
                    "core_fidelity": "zooming",
                    "core_boundary_mode": "shared",
                    "core_inlet_bc_mode": "uniform_pressure",
                    "core_linear_solver": "auto",
                    "core_total_power_mw": 3411.0,
                    "core_total_flow_kg_s": 17400.0,
                    "core_radial_profile": "beavrs",
                    "core_bypass_enabled": True,
                    "core_bypass_flow_fraction": 0.05,
                    "core_zoom_assemblies": "7,8",
                    "lower_nozzle_k": 1.8,
                    "upper_nozzle_k": 1.4,
                    "inlet_blockage_spec": "",
                    "outlet_blockage_spec": "",
                    "spider_insertion_spec": "7,7:1.0; 9,9:0.5",
                    "spider_k_seated": 2.5,
                    "spider_blockage_seated": 0.25,
                    "core_heterogeneous_enabled": False,
                    "core_assembly_types_yaml": "",
                    "core_assembly_type_map_spec": "",
                },
            },
            {
                "id": "core_beavrs_quarter_lumped",
                "name": "Núcleo BEAVRS 17×17 — 1/4 Lumped (56 elem. + Bypass)",
                "description": (
                    "Modelo rápido 1 canal/elemento (ou 4 quadrantes) de 1/4 de núcleo BEAVRS 17×17 "
                    "com pleno inferior uniforme, bocais, bypass e aranha RCCA."
                ),
                "mode": "core",
                "defaults": {
                    "preset": "core_beavrs_quarter_lumped",
                    "n_z": 12,
                    "pressure_mpa": 15.5,
                    "mass_flux": 3400.0,
                    "t_inlet_c": 292.7,
                    "axial_profile": "sine",
                    "fluid_source": default_fluid,
                    "two_phase": True,
                    "void_model": "chexal_lellouche",
                    "subcooled_boiling": True,
                    "solve_fuel": True,
                    "h_gap": 10000.0,
                    "n_fuel_rings": 8,
                    "n_clad_rings": 2,
                    "max_outer_iter": 100,
                    "tol_pressure": 1e-6,
                    "tol_enthalpy": 1e-6,
                    "beta_mixing": 0.01,
                    "relax_axial_flow": 0.6,
                    "relax_crossflow": 0.4,
                    "relax_pressure": 0.4,
                    "core_symmetry": "quarter",
                    "core_fidelity": "lumped_1ch",
                    "core_boundary_mode": "shared",
                    "core_inlet_bc_mode": "uniform_pressure",
                    "core_linear_solver": "auto",
                    "core_total_power_mw": 3411.0,
                    "core_total_flow_kg_s": 17400.0,
                    "core_radial_profile": "beavrs",
                    "core_bypass_enabled": True,
                    "core_bypass_flow_fraction": 0.05,
                    "core_zoom_assemblies": "7,8",
                    "lower_nozzle_k": 1.8,
                    "upper_nozzle_k": 1.4,
                    "inlet_blockage_spec": "",
                    "outlet_blockage_spec": "",
                    "spider_insertion_spec": "7,7:1.0; 9,9:0.5",
                    "spider_k_seated": 2.5,
                    "spider_blockage_seated": 0.25,
                    "core_heterogeneous_enabled": False,
                    "core_assembly_types_yaml": "",
                    "core_assembly_type_map_spec": "",
                },
            },
            {
                "id": "core_minicore_3x3_zooming",
                "name": "Mini-Núcleo 3×3 PWR — Zooming 2-Way (Central Pino-a-Pino)",
                "description": (
                    "Mini-núcleo didático 3×3 elementos 17×17 com elemento central (1,1) pino-a-pino "
                    "acoplado a 8 vizinhos coarse, bocais inferior/superior e aranha configurável."
                ),
                "mode": "core",
                "defaults": {
                    "preset": "core_minicore_3x3_zooming",
                    "n_z": 12,
                    "pressure_mpa": 15.5,
                    "mass_flux": 3400.0,
                    "t_inlet_c": 292.7,
                    "axial_profile": "sine",
                    "fluid_source": default_fluid,
                    "two_phase": True,
                    "void_model": "chexal_lellouche",
                    "subcooled_boiling": True,
                    "solve_fuel": True,
                    "h_gap": 10000.0,
                    "n_fuel_rings": 8,
                    "n_clad_rings": 2,
                    "max_outer_iter": 100,
                    "tol_pressure": 1e-6,
                    "tol_enthalpy": 1e-6,
                    "beta_mixing": 0.01,
                    "relax_axial_flow": 0.6,
                    "relax_crossflow": 0.4,
                    "relax_pressure": 0.4,
                    "core_symmetry": "full",
                    "core_fidelity": "zooming",
                    "core_boundary_mode": "shared",
                    "core_inlet_bc_mode": "uniform_pressure",
                    "core_linear_solver": "auto",
                    "core_total_power_mw": 160.0,
                    "core_total_flow_kg_s": 810.0,
                    "core_radial_profile": "cosine",
                    "core_bypass_enabled": True,
                    "core_bypass_flow_fraction": 0.05,
                    "core_zoom_assemblies": "1,1",
                    "lower_nozzle_k": 1.8,
                    "upper_nozzle_k": 1.4,
                    "inlet_blockage_spec": "",
                    "outlet_blockage_spec": "",
                    "spider_insertion_spec": "1,1:0.0",
                    "spider_k_seated": 2.5,
                    "spider_blockage_seated": 0.25,
                    "core_heterogeneous_enabled": False,
                    "core_assembly_types_yaml": "",
                    "core_assembly_type_map_spec": "",
                },
            },
            {
                "id": "core_beavrs_quarter_pin_by_pin",
                "name": "Núcleo BEAVRS 17×17 — 1/4 Pino-a-Pino (14k canais, Pesado)",
                "description": (
                    "Quarto de núcleo Westinghouse 17×17 resolvido integralmente pino-a-pino "
                    "(~14.076 subcanais, ~169k incógnitas em n_z=12) com solver paralelo PCG 2-níveis. "
                    "Acompanhe a convergência no Console (tempo típico: 25–40 s)."
                ),
                "mode": "core",
                "defaults": {
                    "preset": "core_beavrs_quarter_pin_by_pin",
                    "n_z": 12,
                    "pressure_mpa": 15.5,
                    "mass_flux": 3400.0,
                    "t_inlet_c": 292.7,
                    "axial_profile": "sine",
                    "fluid_source": default_fluid,
                    "two_phase": True,
                    "void_model": "drift_flux",
                    "subcooled_boiling": True,
                    "solve_fuel": True,
                    "h_gap": 10000.0,
                    "n_fuel_rings": 6,
                    "n_clad_rings": 2,
                    "max_outer_iter": 80,
                    "tol_pressure": 1e-6,
                    "tol_enthalpy": 1e-6,
                    "beta_mixing": 0.01,
                    "relax_axial_flow": 0.7,
                    "relax_crossflow": 0.5,
                    "relax_pressure": 0.5,
                    "core_symmetry": "quarter",
                    "core_fidelity": "pin_by_pin",
                    "core_boundary_mode": "shared",
                    "core_inlet_bc_mode": "uniform_pressure",
                    "core_linear_solver": "pcg_2level",
                    "core_total_power_mw": 3411.0,
                    "core_total_flow_kg_s": 17400.0,
                    "core_radial_profile": "beavrs",
                    "core_bypass_enabled": True,
                    "core_bypass_flow_fraction": 0.05,
                    "core_zoom_assemblies": "7,8",
                    "lower_nozzle_k": 1.8,
                    "upper_nozzle_k": 1.4,
                    "inlet_blockage_spec": "",
                    "outlet_blockage_spec": "",
                    "spider_insertion_spec": "9,9:1.0",
                    "spider_k_seated": 2.5,
                    "spider_blockage_seated": 0.25,
                    "core_heterogeneous_enabled": False,
                    "core_assembly_types_yaml": "",
                    "core_assembly_type_map_spec": "",
                },
            },
            {
                "id": "core_beavrs_full_lumped",
                "name": "Núcleo BEAVRS 17×17 — 360° Completo Lumped (193 elem. + Bypass)",
                "description": (
                    "Núcleo PWR completo 360° com todos os 193 elementos Westinghouse 17×17 em modo "
                    "Lumped + canal de bypass + pleno inferior uniforme."
                ),
                "mode": "core",
                "defaults": {
                    "preset": "core_beavrs_full_lumped",
                    "n_z": 12,
                    "pressure_mpa": 15.5,
                    "mass_flux": 3400.0,
                    "t_inlet_c": 292.7,
                    "axial_profile": "sine",
                    "fluid_source": default_fluid,
                    "two_phase": True,
                    "void_model": "chexal_lellouche",
                    "subcooled_boiling": True,
                    "solve_fuel": True,
                    "h_gap": 10000.0,
                    "n_fuel_rings": 8,
                    "n_clad_rings": 2,
                    "max_outer_iter": 100,
                    "tol_pressure": 1e-6,
                    "tol_enthalpy": 1e-6,
                    "beta_mixing": 0.01,
                    "relax_axial_flow": 0.6,
                    "relax_crossflow": 0.4,
                    "relax_pressure": 0.4,
                    "core_symmetry": "full",
                    "core_fidelity": "lumped_1ch",
                    "core_boundary_mode": "shared",
                    "core_inlet_bc_mode": "uniform_pressure",
                    "core_linear_solver": "auto",
                    "core_total_power_mw": 3411.0,
                    "core_total_flow_kg_s": 17400.0,
                    "core_radial_profile": "beavrs",
                    "core_bypass_enabled": True,
                    "core_bypass_flow_fraction": 0.05,
                    "core_zoom_assemblies": "7,7",
                    "lower_nozzle_k": 1.8,
                    "upper_nozzle_k": 1.4,
                    "inlet_blockage_spec": "",
                    "outlet_blockage_spec": "",
                    "spider_insertion_spec": "7,7:1.0",
                    "spider_k_seated": 2.5,
                    "spider_blockage_seated": 0.25,
                    "core_heterogeneous_enabled": False,
                    "core_assembly_types_yaml": "",
                    "core_assembly_type_map_spec": "",
                },
            },
        ]
    )

    return catalog


def _coord_map_to_yaml_dict(
    m: Mapping[tuple[int, int], float] | Mapping[tuple[int, int, int, int], float],
) -> dict[str, float]:
    return {",".join(str(x) for x in k): float(v) for k, v in m.items()}


def _build_core_input_dict(req: SimulationRequest) -> dict[str, Any]:
    """Constrói um dicionário declarativo ``SimulationInput`` para núcleos a partir da GUI."""
    base_preset_map = {
        "core_heterogeneous_mixed": "core_heterogeneous_mixed",
        "core_nuscale": "core_nuscale",
        "core_custom_reactor": "core_custom_reactor",
        "core_minicore_3x3_zooming": "core_minicore_3x3",
        "core_beavrs_quarter_lumped": "core_beavrs_17x17",
        "core_beavrs_quarter_zooming": "core_beavrs_17x17",
        "core_beavrs_quarter_pin_by_pin": "core_beavrs_17x17",
        "core_beavrs_full_lumped": "core_beavrs_17x17",
    }
    yaml_preset_name = base_preset_map.get(req.preset, "core_beavrs_17x17")
    raw_doc, _ = load_preset_mapping(yaml_preset_name)
    doc: dict[str, Any] = copy.deepcopy(raw_doc)

    defaults = get_preset_defaults(req.preset)
    geom = doc.setdefault("geometry", {})
    geom["type"] = "core"
    geom["n_z"] = int(req.n_z)
    if isinstance(geom.get("assembly"), dict):
        geom["assembly"]["n_z"] = int(req.n_z)
    geom["symmetry"] = req.core_symmetry
    geom["boundary_mode"] = req.core_boundary_mode

    fid_key = req.core_fidelity.strip().lower()
    zoom_list = _parse_zoom_assemblies(req.core_zoom_assemblies) if fid_key == "zooming" else []
    if fid_key == "zooming":
        geom["default_fidelity"] = "lumped_1ch"
        if zoom_list:
            geom["zoom_assemblies"] = [[ay, ax] for ay, ax in zoom_list]
        elif not geom.get("zoom_assemblies"):
            geom["zoom_assemblies"] = [[1, 1]] if "minicore" in req.preset else [[7, 8]]
        zoom_keys = {f"{ay},{ax}" for ay, ax in zoom_list}
        if isinstance(geom.get("assembly_fidelities"), dict) and zoom_keys:
            geom["assembly_fidelities"] = {
                k: v for k, v in geom["assembly_fidelities"].items() if str(k).replace(" ", "") not in zoom_keys
            }
    else:
        geom["default_fidelity"] = fid_key
        geom.pop("zoom_assemblies", None)
        geom.pop("assembly_fidelities", None)

    # Bypass
    if req.core_bypass_enabled:
        byp = geom.setdefault("bypass", {})
        if not isinstance(byp, dict):
            byp = {}
            geom["bypass"] = byp
        byp["enabled"] = True
        byp["flow_fraction"] = float(req.core_bypass_flow_fraction)
    else:
        geom["bypass"] = {"enabled": False}

    # Bocais, bloqueios e aranha RCCA
    in_assy_blk, in_sub_blk = _parse_blockage_spec(req.inlet_blockage_spec)
    out_assy_blk, out_sub_blk = _parse_blockage_spec(req.outlet_blockage_spec)
    spider_map = _parse_spider_spec(req.spider_insertion_spec)

    nozzles = geom.setdefault("nozzles", {})
    if not isinstance(nozzles, dict):
        nozzles = {}
        geom["nozzles"] = nozzles

    lower = nozzles.setdefault("lower", {})
    if not isinstance(lower, dict):
        lower = {}
        nozzles["lower"] = lower
    lower["k_base"] = float(req.lower_nozzle_k)
    if in_assy_blk:
        lower["assembly_blockage"] = _coord_map_to_yaml_dict(in_assy_blk)
    else:
        lower.pop("assembly_blockage", None)
    if in_sub_blk:
        lower["subchannel_blockage"] = _coord_map_to_yaml_dict(in_sub_blk)
    else:
        lower.pop("subchannel_blockage", None)

    upper = nozzles.setdefault("upper", {})
    if not isinstance(upper, dict):
        upper = {}
        nozzles["upper"] = upper
    upper["k_base"] = float(req.upper_nozzle_k)
    if out_assy_blk:
        upper["assembly_blockage"] = _coord_map_to_yaml_dict(out_assy_blk)
    else:
        upper.pop("assembly_blockage", None)
    if out_sub_blk:
        upper["subchannel_blockage"] = _coord_map_to_yaml_dict(out_sub_blk)
    else:
        upper.pop("subchannel_blockage", None)
    if spider_map:
        sp_raw = upper.get("spider")
        sp: dict[str, Any] = dict(sp_raw) if isinstance(sp_raw, dict) else {}
        sp["k_seated"] = float(req.spider_k_seated)
        sp["blockage_seated"] = float(req.spider_blockage_seated)
        sp["insertions"] = _coord_map_to_yaml_dict(spider_map)
        upper["spider"] = sp
    else:
        upper.pop("spider", None)

    # Elementos distintos & combustível anômalo (v0.3.2)
    if req.core_heterogeneous_enabled:
        types_dict, map_rows, overrides = _parse_heterogeneous_gui_inputs(
            req.core_assembly_types_yaml,
            req.core_assembly_type_map_spec,
        )
        if types_dict:
            geom["assembly_types"] = types_dict
        if map_rows is not None:
            geom["assembly_type_map"] = map_rows
            geom.pop("assembly_type_overrides", None)
        elif overrides:
            geom["assembly_type_overrides"] = overrides
            geom.pop("assembly_type_map", None)
    else:
        geom.pop("assembly_types", None)
        geom.pop("assembly_type_map", None)
        geom.pop("assembly_type_overrides", None)

    # Condições operacionais
    op = doc.setdefault("operating", {})
    op["pressure_out"] = f"{req.pressure_mpa:.4f} MPa"
    op["t_inlet"] = f"{req.t_inlet_c:.3f} C"
    op["total_power"] = f"{req.core_total_power_mw:.4f} MW"
    op["total_mass_flow"] = f"{req.core_total_flow_kg_s:.4f} kg/s"
    op["is_full_core_power"] = True
    op["is_full_core_flow"] = True
    op["axial_profile"] = req.axial_profile

    default_t_in = float(defaults.get("t_inlet_c", req.t_inlet_c))
    if abs(req.t_inlet_c - default_t_in) > 0.05:
        op.pop("assembly_t_inlet", None)

    rad_req = req.core_radial_profile.strip().lower()
    if rad_req == "custom" and "assembly_power_map" in op:
        op["radial_profile"] = "custom"
    else:
        mask_rows = geom.get("core_mask")
        is_15x15 = isinstance(mask_rows, list) and len(mask_rows) == 15
        if rad_req == "beavrs" and not is_15x15:
            op["radial_profile"] = "cosine"
        elif rad_req == "custom":
            op["radial_profile"] = "cosine"
        else:
            op["radial_profile"] = rad_req
        op.pop("assembly_power_map", None)

    # Fluido, vareta 1D e solver
    doc["fluid"] = {"source": req.fluid_source.strip().lower()}

    fuel_d = doc.setdefault("fuel", {})
    if not isinstance(fuel_d, dict):
        fuel_d = {}
        doc["fuel"] = fuel_d
    fuel_d["enabled"] = bool(req.solve_fuel)
    fuel_d["fuel_material"] = req.fuel_material
    fuel_d["clad_material"] = req.clad_material
    if req.fuel_porosity is not None:
        fuel_d["fuel_porosity"] = float(req.fuel_porosity)
    else:
        fuel_d.pop("fuel_porosity", None)
    if req.materials_db_path.strip():
        fuel_d["materials_db"] = req.materials_db_path.strip()
    else:
        fuel_d.pop("materials_db", None)
    fuel_d["h_gap"] = float(req.h_gap)
    fuel_d["n_fuel_rings"] = int(req.n_fuel_rings)
    fuel_d["n_clad_rings"] = int(req.n_clad_rings)

    if req.grids_db_path.strip() or req.grid_loss_model or req.grid_mixing_decay_model:
        sg_c = doc.get("spacer_grids")
        if isinstance(sg_c, dict):
            if req.grids_db_path.strip():
                sg_c["grids_db"] = req.grids_db_path.strip()
            if "preset" in sg_c and req.grid_loss_model:
                sg_c["loss_model"] = req.grid_loss_model
            elif isinstance(sg_c.get("items"), list):
                for it in sg_c["items"]:
                    if isinstance(it, dict):
                        if req.grid_loss_model and req.grid_loss_model != "direct":
                            it["loss_model"] = req.grid_loss_model
                        if req.grid_mixing_decay_model:
                            it["mixing_decay_model"] = req.grid_mixing_decay_model
                        if req.grid_strap_thickness_mm is not None:
                            it["strap_thickness"] = f"{req.grid_strap_thickness_mm:.4f} mm"
                        if req.grid_strap_shape:
                            it["strap_shape"] = req.grid_strap_shape
                        if req.grid_spring_shape:
                            it["spring_shape"] = req.grid_spring_shape
                        if req.grid_dimple_shape:
                            it["dimple_shape"] = req.grid_dimple_shape

    solver_d = doc.setdefault("solver", {})
    if not isinstance(solver_d, dict):
        solver_d = {}
        doc["solver"] = solver_d
    solver_d.update(
        {
            "max_outer_iter": int(req.max_outer_iter),
            "tol_pressure": float(req.tol_pressure),
            "tol_enthalpy": float(req.tol_enthalpy),
            "relax_axial_flow": float(req.relax_axial_flow),
            "relax_crossflow": float(req.relax_crossflow),
            "relax_pressure": float(req.relax_pressure),
            "beta_mixing": float(req.beta_mixing),
            "two_phase": bool(req.two_phase),
            "void_model": req.void_model,
            "subcooled_boiling": bool(req.subcooled_boiling),
            "subcooled_boiling_model": req.subcooled_boiling_model,
            "two_phase_mixing_model": req.two_phase_mixing_model,
            "beus_theta_m": float(req.beus_theta_m),
            "void_drift_model": req.void_drift_model,
            "void_drift_km": float(req.void_drift_km),
            "chf_model": req.chf_model,
            "vane_crossflow_mode": req.vane_crossflow_mode,
            "inlet_bc_mode": req.core_inlet_bc_mode,
            "linear_solver": req.core_linear_solver,
            "parallel": True,
        }
    )
    return doc


def _attach_transient(doc: dict[str, Any], req: SimulationRequest) -> dict[str, Any]:
    if req.transient_enabled:
        tr_cfg = copy.deepcopy(req.transient) if isinstance(req.transient, dict) else {}
        tr_cfg["enabled"] = True
        doc["transient"] = tr_cfg
    return doc


def request_to_input_dict(req: SimulationRequest) -> dict[str, Any]:
    """Converte um ``SimulationRequest`` da GUI em dicionário ``SimulationInput`` validável."""
    if req.preset in CORE_PRESET_IDS:
        return _attach_transient(_build_core_input_dict(req), req)

    s1_map = _s1_case_map()
    if req.preset in s1_map:
        case = s1_map[req.preset]
        raw_doc, _ = load_preset_mapping("psbt_s1_12223")
        doc = copy.deepcopy(raw_doc)
        doc["case"]["name"] = f"psbt_s1_{case.run_id.replace('.', '_')}"
        doc["geometry"]["run_id"] = case.run_id
        doc["geometry"]["n_z"] = int(req.n_z)
        doc["operating"]["pressure_out"] = f"{req.pressure_mpa:.4f} MPa"
        doc["operating"]["t_inlet"] = f"{req.t_inlet_c:.3f} C"
        doc["operating"]["mass_flux"] = float(req.mass_flux)
        total_kw = req.total_power_kw if req.total_power_kw is not None else case.power_w * 1e-3
        doc["operating"]["total_power"] = f"{total_kw:.3f} kW"
        doc["fluid"] = {"source": req.fluid_source.strip().lower()}
        doc["solver"].update(
            {
                "max_outer_iter": int(req.max_outer_iter),
                "tol_pressure": float(req.tol_pressure),
                "tol_enthalpy": float(req.tol_enthalpy),
                "two_phase": bool(req.two_phase),
                "void_model": req.void_model,
                "subcooled_boiling": bool(req.subcooled_boiling),
                "subcooled_boiling_model": req.subcooled_boiling_model,
                "chf_model": req.chf_model,
            }
        )
        return _attach_transient(doc, req)

    if req.preset == "psbt_b5_51121":
        raw_doc, _ = load_preset_mapping("psbt_b5_51121")
        doc = copy.deepcopy(raw_doc)
        doc["geometry"]["n_z"] = int(req.n_z)
        doc["spacer_grids"] = {
            "loss_model": req.grid_loss_model,
            "vane_pattern": req.vane_pattern,
            "decay_superposition": req.decay_superposition,
        }
        doc["operating"]["pressure_out"] = f"{req.pressure_mpa:.4f} MPa"
        doc["operating"]["t_inlet"] = f"{req.t_inlet_c:.3f} C"
        doc["operating"]["mass_flux"] = float(req.mass_flux)
        total_kw = (
            req.total_power_kw
            if req.total_power_kw is not None
            else PSBT_B5_RUN_5_1121.power_w * 1e-3
        )
        doc["operating"]["total_power"] = f"{total_kw:.3f} kW"
        doc["fluid"] = {"source": req.fluid_source.strip().lower()}
        doc["fuel"] = {
            "enabled": bool(req.solve_fuel),
            "fuel_material": req.fuel_material,
            "clad_material": req.clad_material,
            "h_gap": float(req.h_gap),
            "n_fuel_rings": int(req.n_fuel_rings),
            "n_clad_rings": int(req.n_clad_rings),
        }
        if req.fuel_porosity is not None:
            doc["fuel"]["fuel_porosity"] = float(req.fuel_porosity)
        if req.materials_db_path.strip():
            doc["fuel"]["materials_db"] = req.materials_db_path.strip()
        doc["solver"].update(
            {
                "max_outer_iter": int(req.max_outer_iter),
                "tol_pressure": float(req.tol_pressure),
                "tol_enthalpy": float(req.tol_enthalpy),
                "relax_axial_flow": float(req.relax_axial_flow),
                "relax_crossflow": float(req.relax_crossflow),
                "relax_pressure": float(req.relax_pressure),
                "beta_mixing": float(req.beta_mixing),
                "two_phase": bool(req.two_phase),
                "void_model": req.void_model,
                "subcooled_boiling": bool(req.subcooled_boiling),
                "subcooled_boiling_model": req.subcooled_boiling_model,
                "two_phase_mixing_model": req.two_phase_mixing_model,
                "beus_theta_m": float(req.beus_theta_m),
                "void_drift_model": req.void_drift_model,
                "void_drift_km": float(req.void_drift_km),
                "chf_model": req.chf_model,
                "vane_crossflow_mode": req.vane_crossflow_mode,
            }
        )
        return _attach_transient(doc, req)

    # Modo bundle (PWR 3x3, 17x17, 16x16, personalizado)
    bc_key = req.boundary_condition.strip().lower()
    geom_b: dict[str, Any] = {
        "type": "bundle",
        "n_rods": int(req.n_rods),
        "pitch": f"{req.pitch_mm:.4f} mm",
        "rod_diameter": f"{req.rod_diameter_mm:.4f} mm",
        "height": f"{req.height_m:.4f} m",
        "n_z": int(req.n_z),
        "boundary_condition": bc_key,
        "guide_tube_arrangement": req.guide_tube_arrangement,
    }
    if bc_key == "wall":
        geom_b["wall_distance"] = f"{req.wall_distance_mm:.4f} mm"
    if req.guide_tube_arrangement == "custom" and req.guide_tube_positions:
        geom_b["guide_tube_positions"] = [list(p) for p in req.guide_tube_positions]
    if req.guide_tube_diameter_mm is not None:
        geom_b["guide_tube_diameter"] = f"{req.guide_tube_diameter_mm:.4f} mm"

    op_b: dict[str, Any] = {
        "pressure_out": f"{req.pressure_mpa:.4f} MPa",
        "t_inlet": f"{req.t_inlet_c:.3f} C",
        "mass_flux": float(req.mass_flux),
        "q_rod_avg": f"{req.q_rod_kw_m:.4f} kW/m",
        "hot_rod_factor": float(req.hot_rod_factor),
        "axial_profile": req.axial_profile,
        "radial_profile": req.radial_profile,
        "radial_peaking_factor": float(req.radial_peaking_factor),
    }
    if req.radial_profile == "custom" and req.radial_power_map:
        op_b["radial_power_map"] = req.radial_power_map

    resolved_grids, use_legacy_mid_k = _resolve_gui_spacer_grids(req, req.height_m)
    sg_b: dict[str, Any]
    if _has_advanced_grid_overrides(req) or (
        req.spacer_grid_preset == "legacy_mid" and not use_legacy_mid_k
    ):
        sg_b = {
            "decay_superposition": req.decay_superposition,
            "items": [_grid_spec_to_yaml_item(g) for g in resolved_grids],
        }
    else:
        sg_b = {
            "preset": req.spacer_grid_preset,
            "loss_model": req.grid_loss_model,
            "vane_pattern": req.vane_pattern,
            "decay_superposition": req.decay_superposition,
        }
        if req.spacer_grid_preset == "legacy_mid":
            sg_b["k_grid_mid"] = float(req.k_grid_mid)
    if req.grids_db_path.strip():
        sg_b["grids_db"] = req.grids_db_path.strip()

    fuel_b: dict[str, Any] = {
        "enabled": bool(req.solve_fuel),
        "fuel_material": req.fuel_material,
        "clad_material": req.clad_material,
        "h_gap": float(req.h_gap),
        "n_fuel_rings": int(req.n_fuel_rings),
        "n_clad_rings": int(req.n_clad_rings),
    }
    if req.fuel_porosity is not None:
        fuel_b["fuel_porosity"] = float(req.fuel_porosity)
    if req.materials_db_path.strip():
        fuel_b["materials_db"] = req.materials_db_path.strip()

    return _attach_transient(
        {
            "case": {
                "name": f"gui_{req.preset}",
                "description": f"Exportado da GUI PySubchannel (preset={req.preset})",
                "schema_version": 1,
            },
            "geometry": geom_b,
            "spacer_grids": sg_b,
            "operating": op_b,
            "fluid": {"source": req.fluid_source.strip().lower()},
            "fuel": fuel_b,
            "solver": {
                "max_outer_iter": int(req.max_outer_iter),
                "tol_pressure": float(req.tol_pressure),
                "tol_enthalpy": float(req.tol_enthalpy),
                "relax_axial_flow": float(req.relax_axial_flow),
                "relax_crossflow": float(req.relax_crossflow),
                "relax_pressure": float(req.relax_pressure),
                "beta_mixing": float(req.beta_mixing),
                "two_phase": bool(req.two_phase),
                "void_model": req.void_model,
                "subcooled_boiling": bool(req.subcooled_boiling),
                "subcooled_boiling_model": req.subcooled_boiling_model,
                "two_phase_mixing_model": req.two_phase_mixing_model,
                "beus_theta_m": float(req.beus_theta_m),
                "void_drift_model": req.void_drift_model,
                "void_drift_km": float(req.void_drift_km),
                "chf_model": req.chf_model,
                "vane_crossflow_mode": req.vane_crossflow_mode,
            },
        },
        req,
    )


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
    core_model: CoreModel | None = None
    transient_frames: list[dict[str, Any]] = field(default_factory=list)
    transient_records: list[dict[str, Any]] = field(default_factory=list)
    transient_summary: dict[str, Any] | None = None
    transient_export_dir: Path | None = None


@dataclass
class _SimJob:
    job_id: str
    preset: str
    status: str = "running"  # "running", "done", "cancelled", "error"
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
        self._sim_jobs: dict[str, _SimJob] = {}
        self._active_sim_id: str | None = None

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
        is_core = req.preset in CORE_PRESET_IDS
        if is_core:
            if req.core_total_power_mw < 0.0:
                raise ValueError("core_total_power_mw deve ser >= 0 MW.")
            if req.core_total_flow_kg_s <= 0.0:
                raise ValueError("core_total_flow_kg_s deve ser > 0 kg/s.")
            if req.lower_nozzle_k < 0.0 or req.upper_nozzle_k < 0.0:
                raise ValueError("Coeficientes de perda dos bocais devem ser >= 0.")
        elif not is_s1 and not is_b5:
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

    def run_simulation(
        self,
        req: SimulationRequest,
        *,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        log_callback: Callable[[str, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Executa a simulação completa e retorna payload JSON estruturado para visualização."""
        def _log(level: str, msg: str) -> None:
            if log_callback is not None:
                log_callback(level, msg)

        self._validate_request(req)
        if req.transient_enabled:
            sim_tr = SimulationInput.from_dict(request_to_input_dict(req))
            return self._run_simulation_input(
                sim_tr,
                source_kind="gui",
                progress_callback=progress_callback,
                log_callback=log_callback,
                cancel_event=cancel_event,
            )
        t0 = time.perf_counter()
        _log("info", f"Iniciando simulação — preset='{req.preset}', n_z={req.n_z}, bifásico={req.two_phase}.")

        if req.fluid_source.lower().strip() == "iapws" and not is_coolprop_available():
            _log("warn", "CoolProp não disponível no ambiente: usando tabela analítica PWR em substituição à IAPWS-IF97.")
        fluid, actual_fluid_source = self._get_fluid_table(req.fluid_source)
        _log("info", f"Tabela termodinâmica pronta: {actual_fluid_source.upper()}.")
        if cancel_event is not None and cancel_event.is_set():
            raise SimulationCancelledError("Simulação interrompida pelo usuário antes da montagem da malha.")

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

        if req.preset in CORE_PRESET_IDS:
            return self._run_core_simulation(
                req,
                fluid,
                actual_fluid_source,
                t_sat_in,
                t0,
                progress_callback=progress_callback,
                log_callback=log_callback,
                cancel_event=cancel_event,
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

            spacer_grids, use_legacy_mid_k = _resolve_gui_spacer_grids(req, req.height_m)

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
            if use_legacy_mid_k and req.k_grid_mid > 0.0:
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
        _log(
            "info",
            f"Malha de subcanal pronta: {geom.n_ch} canais, {geom.n_gap} gaps, {geom.n_z} planos "
            f"({geom.n_z * geom.n_ch} incógnitas). Iniciando solver SIMPLE...",
        )
        iter_cb = (
            self._build_iteration_monitor(progress_callback, log_callback)
            if (progress_callback is not None or log_callback is not None)
            else None
        )
        metrics = self._backend.solve_steady_state(
            geom,
            state,
            fluid,
            cfg,
            progress_callback=iter_cb,
            cancel_event=cancel_event,
        )
        if metrics.get("converged", 1.0) < 0.5:
            _log(
                "warn",
                f"Solver atingiu o limite de {int(metrics['iterations'])} iterações sem atingir "
                f"tolerância estrita (res_P={metrics['res_pressure']:.2e}, "
                f"res_H={metrics['res_enthalpy']:.2e}).",
            )
        if cancel_event is not None and cancel_event.is_set():
            raise SimulationCancelledError("Simulação interrompida pelo usuário antes da condução 1D.")

        spec: FuelRodSpec | None = None
        fstate: FuelRodState | None = None
        if solve_fuel and q_rod is not None and n_rods >= 1:
            _log(
                "info",
                f"Resolvendo condução radial 1D ({req.fuel_material} + {req.clad_material}) "
                f"em {n_rods * n_rods} posições de pinos...",
            )
            r_co = 0.5 * rod_d_m
            # Usa dimensões exatas do banco `materials.yaml` (Tabela 1 Faria & Sadde 2011) para presets oficiais
            preset_rod_map = {
                "pwr_17x17_westinghouse": "westinghouse_17x17",
                "pwr_16x16_kwu": "kwu_16x16",
                "pwr_16x16_westinghouse": "westinghouse_16x16_std",
                "pwr_16x16_angra1_ngf": "westinghouse_16x16_ngf",
            }
            mdb_for_rod = MaterialDatabase.load(req.materials_db_path.strip() or None)
            rod_preset_name = preset_rod_map.get(req.preset, "westinghouse_17x17")
            rp = mdb_for_rod.get_fuel_rod_preset(rod_preset_name)
            scale = r_co / rp.r_clad_outer
            spec = FuelRodSpec(
                r_fuel=rp.r_fuel * scale,
                r_clad_inner=rp.r_clad_inner * scale,
                r_clad_outer=r_co,
                h_gap=req.h_gap,
                n_fuel_rings=req.n_fuel_rings,
                n_clad_rings=req.n_clad_rings,
                fuel_material=req.fuel_material,
                clad_material=req.clad_material,
                fuel_porosity=req.fuel_porosity,
                materials_db_path=req.materials_db_path.strip() or None,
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
        _log(
            "ok",
            f"Concluído em {elapsed_s:.2f} s ({int(metrics['iterations'])} iters) | "
            f"Δm={mass_err:.2e} | ΔE={energy_err:.2e} | "
            f"T_out,max={float(np.max(state.temperature[-1, :])):.2f} K.",
        )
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

    def get_last_core_assembly_drilldown(self, ay: int, ax: int) -> dict[str, Any]:
        """Retorna o mapa 2D local e perfis axiais de um elemento do último núcleo executado."""
        with self._lock:
            art = self._last_artifacts
        if art is None or art.core_model is None:
            raise RuntimeError("Nenhuma simulação de núcleo multi-escala disponível para drill-down.")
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
                f"Concluído em {elapsed_s:.2f} s ({int(metrics['iterations'])} iters) | "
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
                "iterations": int(metrics["iterations"]),
                "res_pressure": float(metrics["res_pressure"]),
                "res_enthalpy": float(metrics["res_enthalpy"]),
                "res_momentum": float(metrics["res_momentum"]),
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

    def _run_core_simulation(
        self,
        req: SimulationRequest,
        fluid: FluidTable2D,
        actual_fluid_source: str,
        t_sat_in: float,
        t0: float,
        *,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        log_callback: Callable[[str, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Executa simulação de núcleo multi-escala (Onda 3 + v0.3.1/v0.3.2) e retorna payload."""
        def _log(level: str, msg: str) -> None:
            if log_callback is not None:
                log_callback(level, msg)

        # Avisos proativos de estabilidade e custo computacional
        lin_key = req.core_linear_solver.strip().lower()
        if lin_key == "pcg_pyamg":
            _log(
                "warn",
                "Solver 'pcg_pyamg' selecionado: o pré-condicionador AMG pode apresentar "
                "instabilidade ou oscilações em casos bifásicos, com zooming ou bloqueios locais. "
                "Fallback automático para PCG 2-níveis está ativo; em caso de lentidão/oscilação, "
                "use 'auto' ou 'pcg_2level'.",
            )
        if req.core_fidelity.strip().lower() == "pin_by_pin" and req.core_symmetry.strip().lower() == "full":
            _log(
                "warn",
                "Modo Full-Core 360° pino-a-pino selecionado: alto custo de memória e CPU "
                "(>50.000 canais). Considere simetria 1/4 ou Zooming multi-escala.",
            )

        # Presets baseados em YAML oficial (NuScale, SMR Customizado, Heterogêneo) ou modo heterogêneo ativo
        if req.preset in YAML_BASED_CORE_PRESETS or req.core_heterogeneous_enabled:
            _log(
                "info",
                f"Compilando núcleo '{req.preset}' via modelo declarativo "
                f"(heterogêneo={'sim' if req.core_heterogeneous_enabled else 'não'})...",
            )
            t_build = time.perf_counter()
            doc = _build_core_input_dict(req)
            sim = SimulationInput.from_dict(doc, source_name=f"gui:{req.preset}")
            built = build_simulation(
                sim,
                fluid_table=fluid,
                fluid_source_label=actual_fluid_source,
            )
            assert built.core_model is not None
            core_model = built.core_model
            geom = core_model.geometry
            n_unk = geom.n_z * geom.n_ch
            type_summary = ""
            if core_model.is_heterogeneous:
                counts: dict[str, int] = {}
                for sl in core_model.assembly_slots:
                    counts[sl.assembly_type] = counts.get(sl.assembly_type, 0) + 1
                type_summary = " | tipos: " + ", ".join(f"{k}={v}" for k, v in counts.items())
            _log(
                "info",
                f"Malha multi-escala compilada em {(time.perf_counter() - t_build) * 1e3:.0f} ms: "
                f"{core_model.n_assemblies} elementos, {geom.n_ch} canais, {geom.n_gap} gaps, "
                f"{geom.n_z} planos ({n_unk:,} incógnitas){type_summary}.",
            )
            if cancel_event is not None and cancel_event.is_set():
                raise SimulationCancelledError("Simulação interrompida pelo usuário após compilação da malha.")

            _log(
                "info",
                f"Executando solver SIMPLE paralelo (linear_solver='{sim.solver.linear_solver}', "
                f"max_iter={sim.solver.max_outer_iter}, tol_P={sim.solver.tol_pressure:.1e}, "
                f"tol_H={sim.solver.tol_enthalpy:.1e})...",
            )
            iter_cb = (
                self._build_iteration_monitor(progress_callback, log_callback)
                if (progress_callback is not None or log_callback is not None)
                else None
            )
            metrics = built.session.solve_monitored(
                progress_callback=iter_cb,
                cancel_event=cancel_event,
            )
            if metrics.get("converged", 1.0) < 0.5:
                _log(
                    "warn",
                    f"Solver atingiu o limite de {int(metrics['iterations'])} iterações sem atingir "
                    f"tolerância estrita (res_P={metrics['res_pressure']:.2e}, "
                    f"res_H={metrics['res_enthalpy']:.2e}).",
                )
            return self._package_core_payload(
                req=req,
                core_model=core_model,
                state=built.session.state,
                spec=built.fuel_spec,
                fstate=built.session.fuel_state,
                metrics=metrics,
                actual_fluid_source=built.actual_fluid_source,
                t_sat_in=built.t_sat_out_k,
                t0=t0,
                source_kind="gui",
                case_name=sim.case.name,
                log_callback=log_callback,
            )

        pressure_pa = req.pressure_mpa * 1.0e6
        t_inlet_k = req.t_inlet_c + 273.15

        in_assy_blk, in_sub_blk = _parse_blockage_spec(req.inlet_blockage_spec)
        out_assy_blk, out_sub_blk = _parse_blockage_spec(req.outlet_blockage_spec)
        spider_map = _parse_spider_spec(req.spider_insertion_spec)

        _log(
            "info",
            f"Compilando geometria do núcleo ({req.core_symmetry}, fidelidade={req.core_fidelity}, "
            f"interface={req.core_boundary_mode}, pleno={req.core_inlet_bc_mode})...",
        )
        t_build = time.perf_counter()

        lower_nozzle = LowerNozzleSpec.create(
            k_base=req.lower_nozzle_k,
            assembly_blockage=in_assy_blk,
            subchannel_blockage=in_sub_blk,
        )
        spider_spec = (
            SpiderSpec.from_map(
                spider_map,
                k_seated=req.spider_k_seated,
                blockage_seated=req.spider_blockage_seated,
            )
            if spider_map
            else None
        )
        upper_nozzle = UpperNozzleSpec.create(
            k_base=req.upper_nozzle_k,
            assembly_blockage=out_assy_blk,
            subchannel_blockage=out_sub_blk,
            spider=spider_spec,
        )
        bypass_spec = (
            CoreBypassSpec(enabled=True, flow_fraction=req.core_bypass_flow_fraction)
            if req.core_bypass_enabled
            else None
        )

        fid_key = req.core_fidelity.strip().lower()
        zoom_list = _parse_zoom_assemblies(req.core_zoom_assemblies) if fid_key == "zooming" else []
        def_fid = "lumped_1ch" if fid_key == "zooming" else fid_key

        is_minicore = req.preset == "core_minicore_3x3_zooming"
        if is_minicore:
            assy = PWRAssembly.westinghouse_17x17(n_z=req.n_z, boundary_condition="symmetry")
            core_model = ReactorCoreBuilder.square_minicore(
                3,
                assy,
                assembly_pitch=215.036e-3,
                symmetry=req.core_symmetry,
                default_fidelity=def_fid,
                zoom_assemblies=zoom_list or [(1, 1)],
                boundary_mode=req.core_boundary_mode,
                bypass=bypass_spec,
                lower_nozzle=lower_nozzle,
                upper_nozzle=upper_nozzle,
            ).build()
            is_full_scale_inputs = req.core_symmetry == "quarter"
            rad_prof = (
                "cosine"
                if req.core_radial_profile in ("beavrs", "custom")
                else req.core_radial_profile
            )
        else:
            core_model = ReactorCoreBuilder.beavrs_17x17(
                n_z=req.n_z,
                symmetry=req.core_symmetry,
                default_fidelity=def_fid,
                zoom_assemblies=zoom_list,
                boundary_mode=req.core_boundary_mode,
                include_bypass=req.core_bypass_enabled,
                bypass=bypass_spec,
                lower_nozzle=lower_nozzle,
                upper_nozzle=upper_nozzle,
            ).build()
            is_full_scale_inputs = req.core_symmetry == "quarter"
            rad_prof = "beavrs" if req.core_radial_profile == "custom" else req.core_radial_profile

        geom = core_model.geometry
        n_unk = geom.n_z * geom.n_ch
        _log(
            "info",
            f"Malha multi-escala compilada em {(time.perf_counter() - t_build) * 1e3:.0f} ms: "
            f"{core_model.n_assemblies} elementos, {geom.n_ch} canais, {geom.n_gap} gaps, "
            f"{geom.n_z} planos ({n_unk:,} incógnitas).",
        )
        if n_unk > 50_000:
            _log(
                "warn",
                f"Sistema de grande porte ({n_unk:,} incógnitas): a simulação pode levar dezenas de "
                "segundos. Acompanhe os resíduos abaixo ou clique em Parar a qualquer momento.",
            )
        n_in_blk = int(np.sum(geom.inlet_blocked != 0))
        n_out_blk = int(np.sum(geom.outlet_blocked != 0))
        if req.lower_nozzle_k > 0.0 or req.upper_nozzle_k > 0.0 or n_in_blk or n_out_blk or spider_map:
            _log(
                "info",
                f"Bocais/bloqueios ativos: K_in={req.lower_nozzle_k:.2f}, K_out={req.upper_nozzle_k:.2f}, "
                f"bloq. totais entrada={n_in_blk}, saída={n_out_blk}, aranhas RCCA={len(spider_map)}.",
            )
        if cancel_event is not None and cancel_event.is_set():
            raise SimulationCancelledError("Simulação interrompida pelo usuário após compilação da malha.")

        q_ch, q_rod = core_model.build_core_power(
            req.core_total_power_mw * 1.0e6,
            is_full_core_power=is_full_scale_inputs,
            radial_profile=rad_prof,
            axial_profile=req.axial_profile,
        )
        m_in, h_in_arr, p_out = core_model.build_inlet_conditions(
            req.core_total_flow_kg_s,
            t_inlet_k,
            pressure_pa,
            fluid,
            is_full_core_flow=is_full_scale_inputs,
        )

        state = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
        state.mass_flow[0, :] = m_in
        state.enthalpy[0, :] = h_in_arr
        state.pressure[-1, :] = p_out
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
            inlet_bc_mode=req.core_inlet_bc_mode,
            linear_solver=req.core_linear_solver,
            parallel=True,
        )
        _log(
            "info",
            f"Executando solver SIMPLE paralelo (linear_solver='{req.core_linear_solver}', "
            f"max_iter={req.max_outer_iter}, tol_P={req.tol_pressure:.1e}, tol_H={req.tol_enthalpy:.1e})...",
        )
        iter_cb = (
            self._build_iteration_monitor(progress_callback, log_callback)
            if (progress_callback is not None or log_callback is not None)
            else None
        )
        metrics = self._backend.solve_steady_state(
            geom,
            state,
            fluid,
            cfg,
            progress_callback=iter_cb,
            cancel_event=cancel_event,
        )
        if metrics.get("converged", 1.0) < 0.5:
            _log(
                "warn",
                f"Solver atingiu o limite de {int(metrics['iterations'])} iterações sem atingir "
                f"tolerância estrita (res_P={metrics['res_pressure']:.2e}, "
                f"res_H={metrics['res_enthalpy']:.2e}). Considere ajustar relaxação ou max_outer_iter.",
            )
        if cancel_event is not None and cancel_event.is_set():
            raise SimulationCancelledError("Simulação interrompida pelo usuário antes da condução 1D.")

        spec: FuelRodSpec | None = None
        fstate: FuelRodState | None = None
        if req.solve_fuel:
            spec = FuelRodSpec(
                h_gap=req.h_gap,
                n_fuel_rings=req.n_fuel_rings,
                n_clad_rings=req.n_clad_rings,
                fuel_material=req.fuel_material,
                clad_material=req.clad_material,
                fuel_porosity=req.fuel_porosity,
                materials_db_path=req.materials_db_path.strip() or None,
            )
            topo = core_model.rod_topology
            rod_rf, rod_rci, rod_rco, rod_hgap = core_model.resolve_rod_fuel_arrays(spec)
            mat_bank, rod_f_mid, rod_c_mid = core_model.resolve_rod_material_arrays(spec)
            _log("info", f"Resolvendo condução radial 1D paralela (CSR) em {topo.n_rods} varetas...")
            fstate = solve_core_fuel_rods(
                geom,
                state,
                fluid,
                spec,
                q_rod,
                topo.rod_ch_ptr,
                topo.rod_ch_indices,
                topo.rod_ch_weights,
                is_guide_tube=topo.rod_is_guide_tube,
                rod_multiplicity=topo.rod_power_scale,
                rod_r_fuel=rod_rf,
                rod_r_clad_inner=rod_rci,
                rod_r_clad_outer=rod_rco,
                rod_h_gap=rod_hgap,
                material_bank=mat_bank,
                rod_fuel_mat_id=rod_f_mid,
                rod_clad_mat_id=rod_c_mid,
                parallel=True,
            )

        return self._package_core_payload(
            req=req,
            core_model=core_model,
            state=state,
            spec=spec,
            fstate=fstate,
            metrics=metrics,
            actual_fluid_source=actual_fluid_source,
            t_sat_in=t_sat_in,
            t0=t0,
            source_kind="gui",
            case_name=core_model.name,
            log_callback=log_callback,
        )

    def export_last_vtk(self) -> dict[str, Any]:
        """Exporta a última simulação em arquivos `.vtu` (ParaView)."""
        with self._lock:
            art = self._last_artifacts
        if art is None:
            raise RuntimeError("Nenhuma simulação foi executada ainda para exportar.")

        safe_preset = "".join(c if (c.isalnum() or c in "_-") else "_" for c in art.preset) or "sim"
        if art.mode == "core" and art.core_model is not None:
            self._output_dir.mkdir(parents=True, exist_ok=True)
            prefix = f"gui_{safe_preset}"
            core_path = export_core_vtu(
                self._output_dir / f"{prefix}_core.vtu",
                art.core_model,
                art.state,
                binary=True,
            )
            return {
                "output_dir": str(self._output_dir.resolve()),
                "files": [
                    {
                        "kind": "core_multiscale",
                        "filename": core_path.name,
                        "path": str(core_path.resolve()),
                        "download_url": f"/api/download-vtk/{core_path.name}",
                    }
                ],
            }

        if art.mode == "psbt_s1" or art.n_rods < 1:
            raise ValueError(
                "A exportação 3D VTK de feixe está disponível para arranjos com varetas "
                "(ex: PWR 3×3, Personalizado ou PSBT 5×5 B5)."
            )

        self._output_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"gui_{safe_preset}"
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

    def get_transient_frame(self, idx: int) -> dict[str, Any]:
        """Retorna um snapshot decimado específico do último transiente executado."""
        with self._lock:
            art = self._last_artifacts
        if art is None or not art.transient_frames:
            raise RuntimeError("Nenhum resultado transiente disponível.")
        if idx < 0 or idx >= len(art.transient_frames):
            raise ValueError(
                f"Índice de frame inválido: {idx}. Intervalo válido: [0, {len(art.transient_frames) - 1}]."
            )
        return copy.deepcopy(art.transient_frames[idx])

    def export_transient_artifacts(self, include_pvd: bool = True) -> dict[str, Any]:
        """Exporta `timeseries.csv` e pacote `.zip` com coleção ParaView `.pvd`/`.vtu`."""
        with self._lock:
            art = self._last_artifacts
        if art is None or not art.transient_records:
            raise RuntimeError("Nenhum resultado transiente disponível para exportação.")

        safe_preset = "".join(c if (c.isalnum() or c in "_-") else "_" for c in art.preset) or "sim"
        self._output_dir.mkdir(parents=True, exist_ok=True)
        files: list[dict[str, str]] = []

        csv_name = f"gui_{safe_preset}_timeseries.csv"
        csv_path = self._output_dir / csv_name
        cols = list(art.transient_records[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(cols)
            for rec in art.transient_records:
                writer.writerow(["" if rec.get(c) is None else str(rec.get(c)) for c in cols])
        files.append(
            {
                "kind": "timeseries_csv",
                "filename": csv_name,
                "path": str(csv_path.resolve()),
                "download_url": f"/api/download-transient/{csv_name}",
            }
        )

        if include_pvd:
            zip_name = f"gui_{safe_preset}_pvd.zip"
            zip_path = self._output_dir / zip_name
            pvd_src = art.transient_export_dir
            existing_pvds = list(pvd_src.glob("*.pvd")) if (pvd_src and pvd_src.is_dir()) else []
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                if existing_pvds and pvd_src is not None:
                    for fp in sorted(pvd_src.iterdir()):
                        if fp.is_file() and fp.suffix.lower() in (".pvd", ".vtu"):
                            zf.write(fp, arcname=fp.name)
                elif art.mode == "core" and art.core_model is not None:
                    with tempfile.TemporaryDirectory() as tmpd:
                        tmp_p = Path(tmpd)
                        vtu_p = export_core_vtu(
                            tmp_p / f"{safe_preset}_t0000.vtu",
                            art.core_model,
                            art.state,
                            binary=True,
                        )
                        t_end = float((art.transient_summary or {}).get("t_end_s", 0.0))
                        pvd_p = export_pvd_collection([(t_end, vtu_p)], tmp_p / f"{safe_preset}.pvd")
                        zf.write(vtu_p, arcname=vtu_p.name)
                        zf.write(pvd_p, arcname=pvd_p.name)
                elif art.n_rods >= 1:
                    with tempfile.TemporaryDirectory() as tmpd:
                        tmp_p = Path(tmpd)
                        vtu_p = export_subchannels_vtu(
                            tmp_p / f"{safe_preset}_t0000.vtu",
                            art.geom,
                            art.state,
                            n_rods=art.n_rods,
                            pitch=art.pitch_m,
                            wall_distance=art.wall_distance_m,
                            binary=True,
                        )
                        t_end = float((art.transient_summary or {}).get("t_end_s", 0.0))
                        pvd_p = export_pvd_collection([(t_end, vtu_p)], tmp_p / f"{safe_preset}.pvd")
                        zf.write(vtu_p, arcname=vtu_p.name)
                        zf.write(pvd_p, arcname=pvd_p.name)
            files.append(
                {
                    "kind": "vtk_pvd_zip",
                    "filename": zip_name,
                    "path": str(zip_path.resolve()),
                    "download_url": f"/api/download-transient/{zip_name}",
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

    # ==================== SIMULAÇÃO ASSÍNCRONA COM LOG SSE E PARADA ====================

    def start_simulation(self, req: SimulationRequest) -> dict[str, Any]:
        """Inicia uma simulação em thread dedicada com streaming de logs/convergência e parada."""
        self._validate_request(req)

        # Cancela eventual simulação ainda ativa para evitar disputa por CPU/estado
        with self._lock:
            prev_id = self._active_sim_id
            prev_job = self._sim_jobs.get(prev_id) if prev_id else None
        if prev_job is not None and prev_job.status == "running":
            prev_job.cancel_event.set()

        job_id = uuid.uuid4().hex[:12]
        job = _SimJob(job_id=job_id, preset=req.preset)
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
                res = self.run_simulation(
                    req,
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

        thread = threading.Thread(target=_worker, name=f"sim-{job_id}", daemon=True)
        thread.start()
        return {"job_id": job_id, "preset": req.preset, "status": "running"}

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

    def export_request_to_yaml(self, req: SimulationRequest) -> dict[str, Any]:
        """Converte a configuração atual da sidebar da GUI em um arquivo YAML único executável."""
        doc = request_to_input_dict(req)
        sim = SimulationInput.from_dict(doc, source_name=f"gui:{req.preset}")
        yaml_text = sim.to_yaml()
        safe_name = "".join(c if (c.isalnum() or c in "_-") else "_" for c in sim.case.name) or "pysubchannel_case"
        return {
            "filename": f"{safe_name}.yaml",
            "mode": sim.mode,
            "case_name": sim.case.name,
            "yaml": yaml_text,
        }

    def _maybe_get_cached_fluid_for_sim(
        self,
        sim: SimulationInput,
    ) -> tuple[FluidTable2D | None, str | None]:
        """Reaproveita o cache de tabela termodinâmica da GUI quando compatível com o YAML."""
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
        tbl, actual = self._get_fluid_table(want)
        return tbl, actual

    def run_yaml_text(
        self,
        yaml_text: str,
        *,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        log_callback: Callable[[str, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Valida, compila e executa um arquivo único YAML retornando payload completo para a GUI."""
        sim = SimulationInput.from_yaml(yaml_text, source_name="gui_editor.yaml")
        return self._run_simulation_input(
            sim,
            source_kind="yaml",
            progress_callback=progress_callback,
            log_callback=log_callback,
            cancel_event=cancel_event,
        )

    def _run_simulation_input(
        self,
        sim: SimulationInput,
        *,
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
        _log("info", f"Caso validado ({source_kind}): '{sim.case.name}', modo='{sim.mode}', transiente={is_trans}.")

        use_cache = True
        if is_trans and sim.transient is not None and (
            sim.transient.pressure_out is not None or sim.transient.t_inlet is not None
        ):
            use_cache = False
        cached_tbl, cached_src = (
            self._maybe_get_cached_fluid_for_sim(sim) if use_cache else (None, None)
        )
        built = build_simulation(
            sim,
            fluid_table=cached_tbl,
            fluid_source_label=cached_src,
        )
        _log("info", f"Tabela termodinâmica pronta: {built.actual_fluid_source.upper()}.")
        if cancel_event is not None and cancel_event.is_set():
            raise SimulationCancelledError("Simulação interrompida pelo usuário após compilação.")

        geom = built.session.geom
        iter_cb = (
            self._build_iteration_monitor(progress_callback, log_callback)
            if (progress_callback is not None or log_callback is not None)
            else None
        )
        trans_res: TransientRunResult | None = None
        trans_export_dir: Path | None = None
        if is_trans and built.schedule_bundle is not None:
            assert built.m_in_base is not None and built.h_in_base is not None and built.q_ch_base is not None
            safe_name = "".join(c if (c.isalnum() or c in "_-") else "_" for c in sim.case.name) or "sim"
            if sim.outputs.vtk_pvd:
                trans_export_dir = self._output_dir / f"transient_{safe_name}"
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
                    prefix=safe_name,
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
            _log(
                "info",
                f"Malha compilada: {geom.n_ch} canais, {geom.n_gap} gaps, {geom.n_z} planos "
                f"({geom.n_z * geom.n_ch:,} incógnitas). Iniciando solver SIMPLE...",
            )
            metrics = built.session.solve_monitored(
                progress_callback=iter_cb,
                cancel_event=cancel_event,
            )
            if metrics.get("converged", 1.0) < 0.5:
                _log(
                    "warn",
                    f"Solver atingiu o limite de {int(metrics['iterations'])} iterações sem atingir "
                    f"tolerância estrita (res_P={metrics['res_pressure']:.2e}, "
                    f"res_H={metrics['res_enthalpy']:.2e}).",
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

        preset_label = sim.case.name or f"{source_kind}_{sim.mode}"
        req_meta = _request_from_simulation_input(sim, preset_label=preset_label)

        if sim.mode == "core" and built.core_model is not None:
            payload = self._package_core_payload(
                req=req_meta,
                core_model=built.core_model,
                state=built.session.state,
                spec=built.fuel_spec,
                fstate=built.session.fuel_state,
                metrics=metrics,
                actual_fluid_source=built.actual_fluid_source,
                t_sat_in=built.t_sat_out_k,
                t0=t0,
                source_kind=source_kind,
                case_name=sim.case.name,
                log_callback=None if (trans_res is not None and not trans_res.converged_all) else log_callback,
            )
            if trans_res is not None and trans_summary is not None:
                if not trans_res.converged_all:
                    payload["summary"]["converged"] = False
                    t_rb = float(trans_res.times[-1]) if trans_res.times else 0.0
                    reason = trans_res.failure_reason or "Falha de convergência no transiente."
                    _log("error", f"Transiente abortado com rollback em t={t_rb:.3f} s: {reason}")
                with self._lock:
                    if self._last_artifacts is not None:
                        self._last_artifacts.transient_frames = trans_frames
                        self._last_artifacts.transient_records = trans_records
                        self._last_artifacts.transient_summary = trans_summary
                        self._last_artifacts.transient_export_dir = trans_export_dir
                payload["transient"] = {
                    "summary": trans_summary,
                    "records": trans_records,
                    "n_frames": len(trans_frames),
                    "times": [float(f["t_s"]) for f in trans_frames],
                }
            return payload

        # Modos bundle ou psbt -> reutiliza _serialize_result para Mapa 2D, Axial, Radial e VTK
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
            energy_err = float(
                abs((h_out_flux - h_in_flux) - q_tot_chk) / max(abs(q_tot_chk), abs(h_out_flux), 1.0)
            )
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

        with self._lock:
            self._last_artifacts = _LastSimulationArtifacts(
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
                transient_frames=trans_frames,
                transient_records=trans_records,
                transient_summary=trans_summary,
                transient_export_dir=trans_export_dir,
            )

        elapsed_s = time.perf_counter() - t0
        tr_failed = bool(trans_res is not None and not trans_res.converged_all)
        if tr_failed and trans_res is not None:
            t_rb = float(trans_res.times[-1]) if trans_res.times else 0.0
            reason = trans_res.failure_reason or "Falha de convergência no transiente."
            _log("error", f"Transiente abortado com rollback em t={t_rb:.3f} s: {reason}")
        else:
            _log(
                "ok",
                f"Concluído em {elapsed_s:.2f} s | Δm={mass_err:.2e} | ΔE={energy_err:.2e} | "
                f"T_out,max={float(np.max(state.temperature[-1, :])):.2f} K.",
            )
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
            metrics=metrics,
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
                "records": trans_records,
                "n_frames": len(trans_frames),
                "times": [float(f["t_s"]) for f in trans_frames],
            }
        return payload

    def start_yaml_simulation(self, yaml_text: str) -> dict[str, Any]:
        """Valida o YAML sincronamente (modo Banana) e inicia execução assíncrona com SSE."""
        sim = SimulationInput.from_yaml(yaml_text, source_name="gui_editor.yaml")

        with self._lock:
            prev_id = self._active_sim_id
            prev_job = self._sim_jobs.get(prev_id) if prev_id else None
        if prev_job is not None and prev_job.status == "running":
            prev_job.cancel_event.set()

        job_id = uuid.uuid4().hex[:12]
        job = _SimJob(job_id=job_id, preset=f"yaml:{sim.case.name}")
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
                _log_cb("warn", f"Simulação YAML encerrada pelo usuário: {exc}")
                with job.cond:
                    job.status = "cancelled"
                    job.error = str(exc)
                    job.events.append({"type": "cancelled", "message": str(exc)})
                    job.cond.notify_all()
            except Exception as exc:  # noqa: BLE001
                _log_cb("error", f"Erro na simulação YAML: {exc}")
                with job.cond:
                    job.status = "error"
                    job.error = str(exc)
                    job.events.append({"type": "error", "error": str(exc)})
                    job.cond.notify_all()

        thread = threading.Thread(target=_worker, name=f"yaml-sim-{job_id}", daemon=True)
        thread.start()
        return {
            "job_id": job_id,
            "preset": f"yaml:{sim.case.name}",
            "mode": sim.mode,
            "status": "running",
        }
