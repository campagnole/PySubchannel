"""Ponte bidirecional YAML (`SimulationInput`) ↔ Formulário da Sidebar (Anel 3, v0.5.3).

Garante que o arquivo YAML seja a **fonte única da verdade**:
  - `parse_yaml_for_gui(yaml_text)` extrai o `form_state` completo para preencher a sidebar
    e identifica blocos avançados não exibidos diretamente no formulário (`unmapped_blocks`).
  - `patch_yaml_from_form(base_yaml_text, form_state)` aplica alterações cirúrgicas sobre o
    dicionário YAML original, preservando `core_mask`, `assembly_power_matrix`,
    `spacer_grids.items`, `coupling`, `limits`, `outputs`, `fluid.cache_path`, etc.
  - `create_new_case_yaml(kind)` gera templates limpos (sem flag `is_example: true`).
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from pysubchannel.io.examples_catalog import (
    deep_merge_input_dicts,
    is_example_file,
    load_base_input_mapping,
    resolve_example_path,
)
from pysubchannel.io.input_file import SimulationInput
from pysubchannel.io.schema import InputValidationError


def _parse_zoom_spec_list(spec: str) -> list[list[int]]:
    out: list[list[int]] = []
    if not spec or not spec.strip():
        return out
    for token in spec.replace("\n", ";").split(";"):
        tok = token.strip()
        if not tok:
            continue
        parts = [p.strip() for p in tok.split(",") if p.strip()]
        if len(parts) == 2:
            out.append([int(parts[0]), int(parts[1])])
    return out


def _format_coord_pairs(items: tuple[tuple[tuple[int, ...], float], ...]) -> str:
    return "; ".join(f"{','.join(str(x) for x in c)}:{v:g}" for c, v in items)


def _parse_blockage_spec_dicts(spec: str) -> tuple[dict[str, float], dict[str, float]]:
    assy: dict[str, float] = {}
    sub: dict[str, float] = {}
    if not spec or not spec.strip():
        return assy, sub
    for token in spec.replace("\n", ";").split(";"):
        tok = token.strip()
        if not tok:
            continue
        sep = ":" if ":" in tok else ("=" if "=" in tok else "")
        if not sep:
            raise ValueError(f"Bloqueio inválido: '{tok}'. Use 'ay,ax:eps' ou 'ay,ax,iy,ix:eps'.")
        cs, vs = tok.split(sep, 1)
        parts = [int(p.strip()) for p in cs.split(",") if p.strip()]
        eps = float(vs.strip())
        key = ",".join(str(p) for p in parts)
        if len(parts) == 2:
            assy[key] = eps
        elif len(parts) == 4:
            sub[key] = eps
        else:
            raise ValueError(f"Coordenada de bloqueio inválida: '{cs}'.")
    return assy, sub


def _parse_spider_spec_dict(spec: str) -> dict[str, float]:
    out: dict[str, float] = {}
    if not spec or not spec.strip():
        return out
    for token in spec.replace("\n", ";").split(";"):
        tok = token.strip()
        if not tok:
            continue
        sep = ":" if ":" in tok else ("=" if "=" in tok else "")
        if not sep:
            raise ValueError(f"Posição de aranha inválida: '{tok}'. Use 'ay,ax:insercao'.")
        cs, vs = tok.split(sep, 1)
        parts = [int(p.strip()) for p in cs.split(",") if p.strip()]
        if len(parts) != 2:
            raise ValueError(f"Coordenada de aranha inválida: '{cs}'.")
        out[f"{parts[0]},{parts[1]}"] = float(vs.strip())
    return out


def _parse_hetero_inputs(types_yaml: str, map_spec: str) -> tuple[dict[str, Any], list[str] | None, dict[str, str]]:
    types_dict: dict[str, Any] = {}
    raw_txt = (types_yaml or "").strip()
    if raw_txt:
        loaded = yaml.safe_load(raw_txt)
        if not isinstance(loaded, dict) or not loaded:
            raise ValueError("`assembly_types` deve ser um mapeamento YAML não vazio.")
        if len(loaded) == 1 and "assembly_types" in loaded and isinstance(loaded["assembly_types"], dict):
            loaded = loaded["assembly_types"]
        types_dict = dict(loaded)

    map_rows: list[str] | None = None
    overrides: dict[str, str] = {}
    spec_txt = (map_spec or "").strip()
    if spec_txt:
        lines = [ln.strip() for ln in spec_txt.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if any((":" in ln or "=" in ln) for ln in lines):
            for tok in spec_txt.replace("\n", ";").split(";"):
                tok = tok.strip()
                if not tok or tok.startswith("#"):
                    continue
                sep = ":" if ":" in tok else ("=" if "=" in tok else "")
                if not sep:
                    raise ValueError(f"Distribuição de tipo inválida: '{tok}'.")
                cs, ns = tok.split(sep, 1)
                parts = [int(p.strip()) for p in cs.split(",") if p.strip()]
                if len(parts) != 2:
                    raise ValueError(f"Coordenada de elemento inválida: '{cs}'.")
                overrides[f"{parts[0]},{parts[1]}"] = ns.strip()
        else:
            map_rows = lines
    return types_dict, map_rows, overrides


def _detect_unmapped_blocks(raw: Mapping[str, Any]) -> list[str]:
    blocks: list[str] = []
    if isinstance(raw.get("coupling"), Mapping):
        mode = str(raw["coupling"].get("mode", "none")).lower()
        if mode != "none":
            blocks.append("coupling")
    if isinstance(raw.get("limits"), Mapping) and raw["limits"]:
        blocks.append("limits")
    if isinstance(raw.get("outputs"), Mapping) and any(
        k in raw["outputs"] for k in ("vtk_interval", "checkpoint_interval", "prefix")
    ):
        blocks.append("outputs")
    if isinstance(raw.get("spacer_grids"), Mapping) and raw["spacer_grids"].get("items"):
        blocks.append("spacer_grids.items")
    geom = raw.get("geometry")
    if isinstance(geom, Mapping) and str(geom.get("type", "")).lower() == "core":
        if geom.get("core_mask"):
            blocks.append("geometry.core_mask")
        if geom.get("assembly_fidelities"):
            blocks.append("geometry.assembly_fidelities")
    op = raw.get("operating")
    if isinstance(op, Mapping):
        if op.get("assembly_power_matrix"):
            blocks.append("operating.assembly_power_matrix")
        if op.get("assembly_power_map"):
            blocks.append("operating.assembly_power_map")
        if op.get("assembly_flow_factors"):
            blocks.append("operating.assembly_flow_factors")
        if op.get("assembly_t_inlet"):
            blocks.append("operating.assembly_t_inlet")
    tr = raw.get("transient")
    if isinstance(tr, Mapping) and tr.get("power_3d_file"):
        blocks.append("transient.power_3d_file")
    fl = raw.get("fluid")
    if isinstance(fl, Mapping) and fl.get("cache_path"):
        blocks.append("fluid.cache_path")
    return blocks


def _sim_to_form_state(sim: SimulationInput, raw: Mapping[str, Any]) -> dict[str, Any]:
    op = sim.operating
    s = sim.solver
    fu = sim.fuel
    sg = sim.spacer_grids
    ic = sim.initial_condition

    form: dict[str, Any] = {
        "case_name": sim.case.name,
        "case_description": sim.case.description,
        "is_example": bool(sim.case.is_example),
        "mode": sim.mode,
        # Defaults de feixe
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
        # Grades
        "spacer_grid_preset": sg.preset,
        "k_grid_mid": sg.k_grid_mid,
        "grid_loss_model": sg.loss_model,
        "vane_pattern": sg.vane_pattern,
        "vane_crossflow_mode": s.vane_crossflow_mode,
        "decay_superposition": sg.decay_superposition,
        "grids_db_path": sg.grids_db or "",
        # Operação
        "pressure_mpa": round(op.pressure_out * 1e-6, 6),
        "mass_flux": float(op.mass_flux) if op.mass_flux is not None else 3200.0,
        "t_inlet_c": round(op.t_inlet - 273.15, 4),
        "q_rod_kw_m": round(op.q_rod_avg * 1e-3, 4) if op.q_rod_avg is not None else 0.0,
        "hot_rod_factor": float(op.hot_rod_factor),
        "radial_profile": op.radial_profile,
        "radial_peaking_factor": float(op.radial_peaking_factor),
        "radial_power_map": [list(r) for r in op.radial_power_map] if op.radial_power_map else None,
        "axial_profile": op.axial_profile,
        "total_power_kw": round(op.total_power * 1e-3, 4) if op.total_power is not None else None,
        # Fluido / física
        "fluid_source": sim.fluid.source,
        "two_phase": bool(s.two_phase),
        "void_model": s.void_model,
        "subcooled_boiling": bool(s.subcooled_boiling),
        "subcooled_boiling_model": s.subcooled_boiling_model,
        "two_phase_mixing_model": s.two_phase_mixing_model,
        "beus_theta_m": float(s.beus_theta_m),
        "void_drift_model": s.void_drift_model,
        "void_drift_km": float(s.void_drift_km),
        "chf_model": s.chf_model,
        # Combustível 1D
        "solve_fuel": bool(fu.enabled),
        "fuel_material": fu.fuel_material,
        "clad_material": fu.clad_material,
        "fuel_porosity": fu.fuel_porosity,
        "materials_db_path": fu.materials_db or "",
        "h_gap": float(fu.h_gap),
        "n_fuel_rings": int(fu.n_fuel_rings),
        "n_clad_rings": int(fu.n_clad_rings),
        # Solver
        "max_outer_iter": int(s.max_outer_iter),
        "tol_pressure": float(s.tol_pressure),
        "tol_enthalpy": float(s.tol_enthalpy),
        "beta_mixing": float(s.beta_mixing),
        "relax_axial_flow": float(s.relax_axial_flow),
        "relax_crossflow": float(s.relax_crossflow),
        "relax_pressure": float(s.relax_pressure),
        # Núcleo
        "core_symmetry": "quarter",
        "core_fidelity": "lumped_1ch",
        "core_boundary_mode": "shared",
        "core_inlet_bc_mode": s.inlet_bc_mode,
        "core_linear_solver": s.linear_solver,
        "core_radial_profile": op.radial_profile,
        "core_total_power_mw": round(op.total_power * 1e-6, 4) if op.total_power is not None else 3411.0,
        "core_total_flow_kg_s": float(op.total_mass_flow) if op.total_mass_flow is not None else 17400.0,
        "core_bypass_enabled": True,
        "core_bypass_flow_fraction": 0.05,
        "core_zoom_assemblies": "",
        "lower_nozzle_k": 0.0,
        "upper_nozzle_k": 0.0,
        "inlet_blockage_spec": "",
        "outlet_blockage_spec": "",
        "spider_insertion_spec": "",
        "spider_k_seated": 2.0,
        "spider_blockage_seated": 0.25,
        "core_heterogeneous_enabled": False,
        "core_assembly_types_yaml": "",
        "core_assembly_type_map_spec": "",
        # Transiente
        "transient_enabled": bool(sim.transient is not None and sim.transient.enabled),
        "transient": None,
        # Condição Inicial (v0.5.3)
        "ic_enabled": bool(ic is not None and ic.enabled and ic.source),
        "ic_source": ic.source if ic is not None and ic.source else "",
        "ic_allow_axial_interpolation": bool(ic.allow_axial_interpolation) if ic is not None else True,
        "ic_reset_time": bool(ic.reset_time) if ic is not None else False,
    }

    if sim.bundle is not None:
        b = sim.bundle
        form.update(
            {
                "n_rods": int(b.n_rods),
                "pitch_mm": round(b.pitch * 1e3, 4),
                "rod_diameter_mm": round(b.rod_diameter * 1e3, 4),
                "guide_tube_diameter_mm": round(b.guide_tube_diameter * 1e3, 4) if b.guide_tube_diameter is not None else None,
                "guide_tube_arrangement": b.guide_tube_arrangement,
                "guide_tube_positions": [list(p) for p in b.guide_tube_positions],
                "wall_distance_mm": round((b.wall_distance if b.wall_distance is not None else 0.5 * b.pitch) * 1e3, 4),
                "boundary_condition": b.boundary_condition,
                "height_m": round(b.height, 4),
                "n_z": int(b.n_z),
            }
        )
    elif sim.core is not None:
        c = sim.core
        form["n_z"] = int(c.n_z)
        form["height_m"] = round(c.assembly.height, 4)
        form["core_symmetry"] = c.symmetry
        form["core_fidelity"] = "zooming" if c.zoom_assemblies else c.default_fidelity
        form["core_boundary_mode"] = c.boundary_mode
        form["core_zoom_assemblies"] = "; ".join(f"{ay},{ax}" for ay, ax in c.zoom_assemblies)
        form["core_bypass_enabled"] = bool(c.bypass.enabled) if c.bypass is not None else False
        form["core_bypass_flow_fraction"] = float(c.bypass.flow_fraction) if c.bypass is not None else 0.0
        in_blk_parts: list[str] = []
        out_blk_parts: list[str] = []
        if c.lower_nozzle is not None:
            form["lower_nozzle_k"] = float(c.lower_nozzle.k_base)
            if c.lower_nozzle.assembly_blockage:
                in_blk_parts.append(_format_coord_pairs(c.lower_nozzle.assembly_blockage))
            if c.lower_nozzle.subchannel_blockage:
                in_blk_parts.append(_format_coord_pairs(c.lower_nozzle.subchannel_blockage))
        if c.upper_nozzle is not None:
            form["upper_nozzle_k"] = float(c.upper_nozzle.k_base)
            if c.upper_nozzle.assembly_blockage:
                out_blk_parts.append(_format_coord_pairs(c.upper_nozzle.assembly_blockage))
            if c.upper_nozzle.subchannel_blockage:
                out_blk_parts.append(_format_coord_pairs(c.upper_nozzle.subchannel_blockage))
            if c.upper_nozzle.spider is not None:
                sp = c.upper_nozzle.spider
                form["spider_k_seated"] = float(sp.k_seated)
                form["spider_blockage_seated"] = float(sp.blockage_seated)
                form["spider_insertion_spec"] = _format_coord_pairs(sp.insertions)
        form["inlet_blockage_spec"] = "; ".join(p for p in in_blk_parts if p)
        form["outlet_blockage_spec"] = "; ".join(p for p in out_blk_parts if p)

        # Preserva texto YAML original de assembly_types se existir no raw
        geom_raw = raw.get("geometry") if isinstance(raw.get("geometry"), Mapping) else {}
        if c.assembly_types:
            form["core_heterogeneous_enabled"] = True
            at_raw = geom_raw.get("assembly_types") if isinstance(geom_raw, Mapping) else None
            if isinstance(at_raw, Mapping):
                form["core_assembly_types_yaml"] = yaml.safe_dump(
                    dict(at_raw), sort_keys=False, allow_unicode=True
                ).strip()
            atm_raw = geom_raw.get("assembly_type_map") if isinstance(geom_raw, Mapping) else None
            ato_raw = geom_raw.get("assembly_type_overrides") if isinstance(geom_raw, Mapping) else None
            if isinstance(atm_raw, list) and atm_raw:
                form["core_assembly_type_map_spec"] = "\n".join(
                    " ".join(str(x) for x in row) if isinstance(row, list) else str(row)
                    for row in atm_raw
                )
            elif isinstance(ato_raw, Mapping) and ato_raw:
                form["core_assembly_type_map_spec"] = "; ".join(f"{k}: {v}" for k, v in ato_raw.items())
            elif c.assembly_type_map:
                form["core_assembly_type_map_spec"] = "; ".join(
                    f"{ay},{ax}: {name}" for (ay, ax), name in c.assembly_type_map
                )
    elif sim.psbt is not None:
        form["n_z"] = int(sim.psbt.n_z)
        form["height_m"] = round(3.658 if sim.psbt.benchmark == "b5" else (sim.psbt.height or 1.555), 4)
        form["n_rods"] = 5 if sim.psbt.benchmark == "b5" else 1
        form["psbt_benchmark"] = sim.psbt.benchmark
        form["psbt_run_id"] = sim.psbt.run_id or ""

    if sim.transient is not None:
        form["transient"] = sim.to_dict().get("transient")
        # Fallback: se transient.init_checkpoint estiver definido e initial_condition não
        if not form["ic_source"] and sim.transient.init_checkpoint:
            form["ic_enabled"] = True
            form["ic_source"] = sim.transient.init_checkpoint

    return form


def parse_yaml_for_gui(
    yaml_text: str,
    *,
    base_dir: Path | None = None,
    file_path: Path | None = None,
) -> dict[str, Any]:
    """Interpreta YAML de simulação (ou banco customizado) para preencher a sidebar da GUI."""
    raw_probe: Any = None
    try:
        raw_probe = yaml.safe_load(yaml_text)
    except yaml.YAMLError:
        raw_probe = None

    is_ex = is_example_file(yaml_text, file_path)

    if isinstance(raw_probe, Mapping) and "geometry" not in raw_probe and "preset" not in raw_probe:
        if "materials" in raw_probe or "fuel_rod_presets" in raw_probe:
            return {
                "ok": True,
                "kind": "materials_db",
                "mode": "materials_db",
                "is_example": is_ex,
                "form_state": None,
                "unmapped_blocks": [],
            }
        if any(k in raw_probe for k in ("drag_coefficients", "grid_templates", "grid_banks")):
            return {
                "ok": True,
                "kind": "grids_db",
                "mode": "grids_db",
                "is_example": is_ex,
                "form_state": None,
                "unmapped_blocks": [],
            }
        if "variables" in raw_probe and ("responses" in raw_probe or "objectives" in raw_probe):
            return {
                "ok": True,
                "kind": "optimization",
                "mode": "optimization",
                "is_example": is_ex,
                "form_state": None,
                "unmapped_blocks": [],
            }

    try:
        sim = SimulationInput.from_yaml(
            yaml_text,
            source_name=file_path or "gui_editor.yaml",
            base_dir=base_dir or (file_path.resolve().parent if file_path is not None else None),
            source_path=file_path.resolve() if file_path is not None else None,
        )
    except InputValidationError as exc:
        return {
            "ok": False,
            "kind": "simulation",
            "is_example": is_ex,
            "error": str(exc),
            "n_issues": len(exc.issues),
            "has_banana": any(i.is_banana for i in exc.issues),
        }

    raw_dict = dict(raw_probe) if isinstance(raw_probe, Mapping) else {}
    return {
        "ok": True,
        "kind": "simulation",
        "mode": sim.mode,
        "case_name": sim.case.name,
        "case_description": sim.case.description,
        "is_example": bool(is_ex or sim.case.is_example),
        "is_transient": bool(sim.transient is not None and sim.transient.enabled),
        "form_state": _sim_to_form_state(sim, raw_dict),
        "unmapped_blocks": _detect_unmapped_blocks(raw_dict),
    }


def _opt_float(val: Any) -> float | None:
    if val in (None, ""):
        return None
    return float(val)


def _opt_str(val: Any) -> str:
    return "" if val is None else str(val).strip()


def patch_yaml_from_form(
    base_yaml_text: str,
    form_state: dict[str, Any],
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Aplica edições da sidebar sobre `base_yaml_text` preservando blocos avançados não visuais."""
    try:
        raw_loaded = yaml.safe_load(base_yaml_text) if base_yaml_text.strip() else {}
    except yaml.YAMLError as exc:
        return {"ok": False, "error": f"YAML base inválido: {exc}"}

    if not isinstance(raw_loaded, Mapping):
        return {"ok": False, "error": "O documento YAML base precisa ser um mapeamento."}

    doc: dict[str, Any] = copy.deepcopy(dict(raw_loaded))

    # Se o documento herda `preset:`, expandimos uma cópia apenas para checar o modo
    eff_doc = doc
    if "preset" in doc and doc["preset"] is not None:
        resolved = resolve_example_path(str(doc["preset"]), base_dir=base_dir)
        if resolved is not None:
            pdoc, _ = load_base_input_mapping(str(resolved), base_dir=resolved.parent)
            eff_doc = deep_merge_input_dicts(pdoc, doc)

    _geom_raw = eff_doc.get("geometry")
    geom_eff: Mapping[str, Any] = _geom_raw if isinstance(_geom_raw, Mapping) else {}
    mode = str(form_state.get("mode") or geom_eff.get("type") or "bundle").strip().lower()

    # 1. case
    case_d = dict(doc.get("case") or {}) if isinstance(doc.get("case"), Mapping) else {}
    if "case_name" in form_state and str(form_state["case_name"]).strip():
        case_d["name"] = str(form_state["case_name"]).strip()
    if "case_description" in form_state:
        case_d["description"] = str(form_state["case_description"])
    doc["case"] = case_d

    # 2. initial_condition
    ic_enabled = bool(form_state.get("ic_enabled", False))
    ic_source = _opt_str(form_state.get("ic_source"))
    if ic_enabled and ic_source:
        doc["initial_condition"] = {
            "enabled": True,
            "source": ic_source,
            "allow_axial_interpolation": bool(form_state.get("ic_allow_axial_interpolation", True)),
            "reset_time": bool(form_state.get("ic_reset_time", False)),
        }
    else:
        doc.pop("initial_condition", None)

    # 3. geometry
    geom = dict(doc.get("geometry") or {}) if isinstance(doc.get("geometry"), Mapping) else {}
    geom["type"] = mode
    if mode == "bundle":
        if "n_rods" in form_state:
            geom["n_rods"] = int(form_state["n_rods"])
        if "pitch_mm" in form_state:
            geom["pitch"] = f"{float(form_state['pitch_mm']):g} mm"
        if "rod_diameter_mm" in form_state:
            geom["rod_diameter"] = f"{float(form_state['rod_diameter_mm']):g} mm"
        if "wall_distance_mm" in form_state and form_state["wall_distance_mm"] not in (None, ""):
            geom["wall_distance"] = f"{float(form_state['wall_distance_mm']):g} mm"
        if "height_m" in form_state:
            geom["height"] = f"{float(form_state['height_m']):g} m"
        if "n_z" in form_state:
            geom["n_z"] = int(form_state["n_z"])
        if "boundary_condition" in form_state:
            geom["boundary_condition"] = str(form_state["boundary_condition"])
        if "guide_tube_arrangement" in form_state:
            gt_arr = str(form_state["guide_tube_arrangement"]).strip().lower()
            geom["guide_tube_arrangement"] = gt_arr
            if gt_arr == "custom":
                gt_pos = form_state.get("guide_tube_positions") or []
                geom["guide_tube_positions"] = [[int(p[0]), int(p[1])] for p in gt_pos]
            else:
                geom.pop("guide_tube_positions", None)
        gtd = _opt_float(form_state.get("guide_tube_diameter_mm"))
        if gtd is not None:
            geom["guide_tube_diameter"] = f"{gtd:g} mm"
        elif "guide_tube_diameter_mm" in form_state:
            geom.pop("guide_tube_diameter", None)
    elif mode == "core":
        if "n_z" in form_state:
            geom["n_z"] = int(form_state["n_z"])
        if "core_symmetry" in form_state:
            geom["symmetry"] = str(form_state["core_symmetry"])
        if "core_boundary_mode" in form_state:
            geom["boundary_mode"] = str(form_state["core_boundary_mode"])
        if "core_fidelity" in form_state:
            fid = str(form_state["core_fidelity"])
            if fid == "zooming":
                geom["default_fidelity"] = "lumped_1ch"
                zs = _parse_zoom_spec_list(_opt_str(form_state.get("core_zoom_assemblies")))
                if zs:
                    geom["zoom_assemblies"] = zs
            else:
                geom["default_fidelity"] = fid
                geom.pop("zoom_assemblies", None)
        if "core_bypass_enabled" in form_state or "core_bypass_flow_fraction" in form_state:
            byp = dict(geom.get("bypass") or {}) if isinstance(geom.get("bypass"), Mapping) else {}
            if "core_bypass_enabled" in form_state:
                byp["enabled"] = bool(form_state["core_bypass_enabled"])
            if "core_bypass_flow_fraction" in form_state:
                byp["flow_fraction"] = float(form_state["core_bypass_flow_fraction"])
            geom["bypass"] = byp

        try:
            in_assy_blk, in_sub_blk = _parse_blockage_spec_dicts(_opt_str(form_state.get("inlet_blockage_spec")))
            out_assy_blk, out_sub_blk = _parse_blockage_spec_dicts(_opt_str(form_state.get("outlet_blockage_spec")))
            sp_map = _parse_spider_spec_dict(_opt_str(form_state.get("spider_insertion_spec")))
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

        noz = dict(geom.get("nozzles") or {}) if isinstance(geom.get("nozzles"), Mapping) else {}
        lo = dict(noz.get("lower") or {}) if isinstance(noz.get("lower"), Mapping) else {}
        if "lower_nozzle_k" in form_state:
            lo["k_base"] = float(form_state["lower_nozzle_k"])
        if in_assy_blk:
            lo["assembly_blockage"] = in_assy_blk
        else:
            lo.pop("assembly_blockage", None)
        if in_sub_blk:
            lo["subchannel_blockage"] = in_sub_blk
        else:
            lo.pop("subchannel_blockage", None)
        noz["lower"] = lo

        up = dict(noz.get("upper") or {}) if isinstance(noz.get("upper"), Mapping) else {}
        if "upper_nozzle_k" in form_state:
            up["k_base"] = float(form_state["upper_nozzle_k"])
        if out_assy_blk:
            up["assembly_blockage"] = out_assy_blk
        else:
            up.pop("assembly_blockage", None)
        if out_sub_blk:
            up["subchannel_blockage"] = out_sub_blk
        else:
            up.pop("subchannel_blockage", None)
        if sp_map:
            up["spider"] = {
                "k_seated": float(form_state.get("spider_k_seated", 2.0)),
                "blockage_seated": float(form_state.get("spider_blockage_seated", 0.25)),
                "insertions": sp_map,
            }
        elif "spider_insertion_spec" in form_state and not sp_map:
            up.pop("spider", None)
        noz["upper"] = up
        geom["nozzles"] = noz

        if "core_heterogeneous_enabled" in form_state:
            if bool(form_state["core_heterogeneous_enabled"]):
                try:
                    t_dict, m_rows, m_ov = _parse_hetero_inputs(
                        _opt_str(form_state.get("core_assembly_types_yaml")),
                        _opt_str(form_state.get("core_assembly_type_map_spec")),
                    )
                except (ValueError, yaml.YAMLError) as exc:
                    return {"ok": False, "error": str(exc)}
                if t_dict:
                    geom["assembly_types"] = t_dict
                if m_rows:
                    geom["assembly_type_map"] = m_rows
                    geom.pop("assembly_type_overrides", None)
                elif m_ov:
                    geom["assembly_type_overrides"] = m_ov
                    geom.pop("assembly_type_map", None)
            else:
                geom.pop("assembly_types", None)
                geom.pop("assembly_type_map", None)
                geom.pop("assembly_type_overrides", None)
    elif mode == "psbt":
        if "n_z" in form_state:
            geom["n_z"] = int(form_state["n_z"])
    doc["geometry"] = geom

    # 4. spacer_grids (preserva `items` caso o usuário não tenha trocado o preset)
    sg = dict(doc.get("spacer_grids") or {}) if isinstance(doc.get("spacer_grids"), Mapping) else {}
    if "grid_loss_model" in form_state:
        sg["loss_model"] = str(form_state["grid_loss_model"])
    if "vane_pattern" in form_state:
        sg["vane_pattern"] = str(form_state["vane_pattern"])
    if "decay_superposition" in form_state:
        sg["decay_superposition"] = str(form_state["decay_superposition"])
    if "grids_db_path" in form_state:
        gdb = _opt_str(form_state["grids_db_path"])
        if gdb:
            sg["grids_db"] = gdb
        else:
            sg.pop("grids_db", None)
    if mode == "bundle":
        if "k_grid_mid" in form_state and not sg.get("items"):
            sg["k_grid_mid"] = float(form_state["k_grid_mid"])
        if "spacer_grid_preset" in form_state:
            new_gp = str(form_state["spacer_grid_preset"]).strip()
            old_gp = str(sg.get("preset", "")).strip()
            if not sg.get("items") or (new_gp and new_gp != old_gp and new_gp != "none"):
                sg["preset"] = new_gp
                if new_gp and new_gp != old_gp:
                    sg.pop("items", None)
    if sg:
        doc["spacer_grids"] = sg

    # 5. operating
    op = dict(doc.get("operating") or {}) if isinstance(doc.get("operating"), Mapping) else {}
    if "pressure_mpa" in form_state:
        op["pressure_out"] = f"{float(form_state['pressure_mpa']):g} MPa"
    if "t_inlet_c" in form_state:
        op["t_inlet"] = f"{float(form_state['t_inlet_c']):g} C"
    if "axial_profile" in form_state:
        op["axial_profile"] = str(form_state["axial_profile"])
    if mode == "core":
        if "core_total_power_mw" in form_state:
            op["total_power"] = f"{float(form_state['core_total_power_mw']):g} MW"
            op.pop("q_rod_avg", None)
        if "core_total_flow_kg_s" in form_state:
            op["total_mass_flow"] = float(form_state["core_total_flow_kg_s"])
            op.pop("mass_flux", None)
        if "core_radial_profile" in form_state:
            op["radial_profile"] = str(form_state["core_radial_profile"])
    elif mode == "psbt":
        if "mass_flux" in form_state:
            op["mass_flux"] = float(form_state["mass_flux"])
        if "total_power_kw" in form_state and form_state["total_power_kw"] not in (None, ""):
            op["total_power"] = f"{float(form_state['total_power_kw']):g} kW"
    else:
        if "mass_flux" in form_state:
            op["mass_flux"] = float(form_state["mass_flux"])
            op.pop("total_mass_flow", None)
        if "q_rod_kw_m" in form_state:
            op["q_rod_avg"] = f"{float(form_state['q_rod_kw_m']):g} kW/m"
            op.pop("total_power", None)
        if "radial_profile" in form_state:
            rp = str(form_state["radial_profile"])
            op["radial_profile"] = rp
            if rp == "custom" and form_state.get("radial_power_map"):
                op["radial_power_map"] = form_state["radial_power_map"]
            elif rp != "custom":
                op.pop("radial_power_map", None)
        if "hot_rod_factor" in form_state:
            op["hot_rod_factor"] = float(form_state["hot_rod_factor"])
        if "radial_peaking_factor" in form_state:
            op["radial_peaking_factor"] = float(form_state["radial_peaking_factor"])
    doc["operating"] = op

    # 6. fluid
    fl = dict(doc.get("fluid") or {}) if isinstance(doc.get("fluid"), Mapping) else {}
    if "fluid_source" in form_state:
        fl["source"] = str(form_state["fluid_source"])
    doc["fluid"] = fl

    # 7. fuel
    fu = dict(doc.get("fuel") or {}) if isinstance(doc.get("fuel"), Mapping) else {}
    if "solve_fuel" in form_state:
        fu["enabled"] = bool(form_state["solve_fuel"])
    if "fuel_material" in form_state and _opt_str(form_state["fuel_material"]):
        fu["fuel_material"] = _opt_str(form_state["fuel_material"])
    if "clad_material" in form_state and _opt_str(form_state["clad_material"]):
        fu["clad_material"] = _opt_str(form_state["clad_material"])
    if "fuel_porosity" in form_state:
        fp = _opt_float(form_state["fuel_porosity"])
        if fp is not None:
            fu["fuel_porosity"] = fp
        else:
            fu.pop("fuel_porosity", None)
    if "materials_db_path" in form_state:
        mdb = _opt_str(form_state["materials_db_path"])
        if mdb:
            fu["materials_db"] = mdb
        else:
            fu.pop("materials_db", None)
    if "h_gap" in form_state:
        fu["h_gap"] = float(form_state["h_gap"])
    if "n_fuel_rings" in form_state:
        fu["n_fuel_rings"] = int(form_state["n_fuel_rings"])
    if "n_clad_rings" in form_state:
        fu["n_clad_rings"] = int(form_state["n_clad_rings"])
    doc["fuel"] = fu

    # 8. solver
    sv = dict(doc.get("solver") or {}) if isinstance(doc.get("solver"), Mapping) else {}
    for form_k, yaml_k, cast in (
        ("two_phase", "two_phase", bool),
        ("void_model", "void_model", str),
        ("subcooled_boiling", "subcooled_boiling", bool),
        ("subcooled_boiling_model", "subcooled_boiling_model", str),
        ("two_phase_mixing_model", "two_phase_mixing_model", str),
        ("beus_theta_m", "beus_theta_m", float),
        ("void_drift_model", "void_drift_model", str),
        ("void_drift_km", "void_drift_km", float),
        ("chf_model", "chf_model", str),
        ("vane_crossflow_mode", "vane_crossflow_mode", str),
        ("max_outer_iter", "max_outer_iter", int),
        ("beta_mixing", "beta_mixing", float),
        ("relax_axial_flow", "relax_axial_flow", float),
        ("relax_crossflow", "relax_crossflow", float),
        ("relax_pressure", "relax_pressure", float),
    ):
        if form_k in form_state and form_state[form_k] is not None:
            sv[yaml_k] = cast(form_state[form_k])
    if mode == "core":
        if "core_inlet_bc_mode" in form_state:
            sv["inlet_bc_mode"] = str(form_state["core_inlet_bc_mode"])
        if "core_linear_solver" in form_state:
            sv["linear_solver"] = str(form_state["core_linear_solver"])
    doc["solver"] = sv

    # 9. transient
    if "transient_enabled" in form_state:
        if bool(form_state["transient_enabled"]):
            tr_in = form_state.get("transient")
            if isinstance(tr_in, Mapping):
                tr_d = copy.deepcopy(dict(tr_in))
                tr_d["enabled"] = True
                doc["transient"] = tr_d
            elif isinstance(doc.get("transient"), Mapping):
                doc["transient"] = {**dict(doc["transient"]), "enabled": True}
            else:
                doc["transient"] = {
                    "enabled": True,
                    "t_start": 0.0,
                    "t_end": 5.0,
                    "dt": 0.5,
                    "dt_min": 1.0e-4,
                    "auto_substep": True,
                    "interpolation": "linear",
                    "power_factor": [[0.0, 1.0], [5.0, 1.0]],
                }
        else:
            if isinstance(doc.get("transient"), Mapping):
                tr_d = dict(doc["transient"])
                tr_d["enabled"] = False
                doc["transient"] = tr_d

    out_yaml = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, default_flow_style=False)
    # Valida o YAML resultante preservando diagnósticos banana
    try:
        SimulationInput.from_yaml(out_yaml, source_name="gui_editor.yaml", base_dir=base_dir)
    except InputValidationError as exc:
        return {
            "ok": False,
            "yaml": out_yaml,
            "error": str(exc),
            "n_issues": len(exc.issues),
            "has_banana": any(i.is_banana for i in exc.issues),
        }

    return {
        "ok": True,
        "yaml": out_yaml,
        "unmapped_blocks": _detect_unmapped_blocks(doc),
    }


def create_new_case_yaml(kind: str = "bundle") -> str:
    """Gera YAML limpo e pronto para edição (sem `is_example: true`)."""
    k = (kind or "bundle").strip().lower()
    if k == "core":
        return """# PySubchannel v0.5.4 — Novo Caso: Mini-Núcleo 3×3 PWR
case:
  name: novo_nucleo_3x3
  description: "Mini-núcleo 3×3 editável"

geometry:
  type: core
  core_mask:
    - "XXX"
    - "XXX"
    - "XXX"
  assembly_pitch: 215.036 mm
  symmetry: full
  boundary_mode: shared
  default_fidelity: lumped_1ch
  zoom_assemblies: [[1, 1]]
  n_z: 12
  assembly:
    n_rods: 5
    pitch: 12.6 mm
    rod_diameter: 9.5 mm
    wall_distance: 6.3 mm
    height: 3.66 m
    boundary_condition: symmetry
  bypass:
    enabled: true
    flow_fraction: 0.05
  nozzles:
    lower:
      k_base: 1.8
    upper:
      k_base: 1.4

spacer_grids:
  preset: uniform_mv
  n_grids: 4
  loss_model: direct
  vane_pattern: checkerboard_swirl

operating:
  pressure_out: 15.5 MPa
  t_inlet: 296 C
  total_power: 150 MW
  total_mass_flow: 750.0
  axial_profile: sine
  radial_profile: cosine
  radial_peaking_factor: 1.25

fluid:
  source: auto

fuel:
  enabled: true
  fuel_material: uo2_95td
  clad_material: zircaloy_4
  h_gap: 10000 W/(m^2*K)
  n_fuel_rings: 8
  n_clad_rings: 3

solver:
  two_phase: true
  void_model: chexal_lellouche
  chf_model: epri
  inlet_bc_mode: uniform_pressure
  linear_solver: auto
  max_outer_iter: 200
  tol_pressure: 1.0e-7
  tol_enthalpy: 1.0e-7

outputs:
  summary_json: true
  outlet_csv: true
  axial_csv: true
  vtk: true
"""
    if k == "transient":
        return """# PySubchannel v0.5.4 — Novo Caso: Transiente em Feixe PWR 3×3
case:
  name: novo_transiente_pwr3x3
  description: "Simulação transiente editável (LOFA / rampa / SCRAM)"

geometry:
  type: bundle
  n_rods: 3
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  wall_distance: 6.3 mm
  height: 3.66 m
  n_z: 18
  boundary_condition: wall

spacer_grids:
  preset: uniform_mv
  n_grids: 4
  loss_model: direct
  vane_pattern: checkerboard_swirl

operating:
  pressure_out: 15.5 MPa
  mass_flux: 3200.0
  t_inlet: 296 C
  q_rod_avg: 20 kW/m
  axial_profile: sine
  radial_profile: uniform
  hot_rod_factor: 1.25

fluid:
  source: auto

fuel:
  enabled: true
  fuel_material: uo2_95td
  clad_material: zircaloy_4
  h_gap: 10000 W/(m^2*K)
  n_fuel_rings: 8
  n_clad_rings: 3

solver:
  two_phase: true
  void_model: chexal_lellouche
  subcooled_boiling: true
  subcooled_boiling_model: bowring
  two_phase_mixing_model: beus
  chf_model: epri
  beta_mixing: 0.01
  tol_pressure: 1.0e-7
  tol_enthalpy: 1.0e-7

transient:
  enabled: true
  t_start: 0.0 s
  t_end: 5.0 s
  dt: 0.5 s
  dt_min: 1.0e-4 s
  auto_substep: true
  interpolation: linear
  mass_flow_factor:
    - [0.0, 1.0]
    - [2.0, 0.7]
    - [5.0, 0.5]

outputs:
  summary_json: true
  timeseries_csv: true
  vtk: true
  vtk_pvd: false
"""
    if k == "psbt":
        return """# PySubchannel v0.5.4 — Novo Caso: Benchmark OECD/NEA PSBT (B5)
case:
  name: novo_psbt_b5
  description: "Benchmark OECD/NEA PSBT feixe 5×5 B5"

geometry:
  type: psbt
  benchmark: b5
  run_id: "5.1121"
  n_z: 32

operating:
  pressure_out: 15.01 MPa
  mass_flux: 1383.0
  t_inlet: 300.0 C
  total_power: 2497 kW

fluid:
  source: auto

fuel:
  enabled: false

solver:
  two_phase: true
  void_model: chexal_lellouche
  subcooled_boiling: true
  subcooled_boiling_model: bowring
  two_phase_mixing_model: beus
  chf_model: epri
  beta_mixing: 0.05
  max_outer_iter: 250
  tol_pressure: 1.0e-8
  tol_enthalpy: 1.0e-8

outputs:
  summary_json: true
  outlet_csv: true
  axial_csv: true
  vtk: true
"""
    return """# PySubchannel v0.5.4 — Novo Caso: Feixe PWR 3×3
case:
  name: novo_feixe_pwr3x3
  description: "Feixe PWR 3×3 editável"

geometry:
  type: bundle
  n_rods: 3
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  wall_distance: 6.3 mm
  height: 3.66 m
  n_z: 24
  boundary_condition: wall

spacer_grids:
  preset: uniform_mv
  n_grids: 5
  loss_model: direct
  vane_pattern: checkerboard_swirl

operating:
  pressure_out: 15.5 MPa
  mass_flux: 3200.0
  t_inlet: 296 C
  q_rod_avg: 24 kW/m
  axial_profile: sine
  radial_profile: uniform
  hot_rod_factor: 1.50

fluid:
  source: auto

fuel:
  enabled: true
  fuel_material: uo2_95td
  clad_material: zircaloy_4
  h_gap: 10000 W/(m^2*K)
  n_fuel_rings: 10
  n_clad_rings: 3

solver:
  two_phase: true
  void_model: chexal_lellouche
  subcooled_boiling: true
  subcooled_boiling_model: bowring
  two_phase_mixing_model: beus
  chf_model: epri
  beta_mixing: 0.01
  max_outer_iter: 250
  tol_pressure: 1.0e-8
  tol_enthalpy: 1.0e-8

outputs:
  summary_json: true
  outlet_csv: true
  axial_csv: true
  vtk: false
"""
