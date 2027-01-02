"""Bidirectional bridge between YAML (`SimulationInput`) and the Sidebar Form (Ring 3, v0.5.3).

Ensures the YAML file is the **single source of truth**:
  - `parse_yaml_for_gui(yaml_text)` extracts the full `form_state` to populate the sidebar
    and identifies advanced blocks not directly exposed in the form (`unmapped_blocks`).
  - `patch_yaml_from_form(base_yaml_text, form_state)` applies surgical edits over the
    original YAML mapping, preserving `core_mask`, `assembly_power_matrix`,
    `spacer_grids.items`, `coupling`, `limits`, `outputs`, `fluid.cache_path`, etc.
  - `create_new_case_yaml(kind)` generates clean templates (without the `is_example: true` flag).
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from pysubchannel import __version__
from pysubchannel.core.database import SpacerGridDatabase
from pysubchannel.core.grids import SpacerGridSpec, compute_uniform_grid_positions
from pysubchannel.io.examples_catalog import (
    deep_merge_input_dicts,
    is_example_file,
    load_base_input_mapping,
    resolve_example_path,
)
from pysubchannel.io.input_file import (
    OPENMC_BUNDLE_TEMPLATE_YAML,
    OPENMC_CORE_TEMPLATE_YAML,
    SimulationInput,
    _neutronics_to_dict,
)
from pysubchannel.io.runner import _resolve_spacer_grids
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
            raise ValueError(f"Invalid blockage specification: '{tok}'. Use 'ay,ax:eps' or 'ay,ax,iy,ix:eps'.")
        cs, vs = tok.split(sep, 1)
        parts = [int(p.strip()) for p in cs.split(",") if p.strip()]
        eps = float(vs.strip())
        key = ",".join(str(p) for p in parts)
        if len(parts) == 2:
            assy[key] = eps
        elif len(parts) == 4:
            sub[key] = eps
        else:
            raise ValueError(f"Invalid blockage coordinate: '{cs}'.")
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
            raise ValueError(f"Invalid spider position: '{tok}'. Use 'ay,ax:insertion'.")
        cs, vs = tok.split(sep, 1)
        parts = [int(p.strip()) for p in cs.split(",") if p.strip()]
        if len(parts) != 2:
            raise ValueError(f"Invalid spider coordinate: '{cs}'.")
        out[f"{parts[0]},{parts[1]}"] = float(vs.strip())
    return out


def _parse_hetero_inputs(types_yaml: str, map_spec: str) -> tuple[dict[str, Any], list[str] | None, dict[str, str]]:
    types_dict: dict[str, Any] = {}
    raw_txt = (types_yaml or "").strip()
    if raw_txt:
        loaded = yaml.safe_load(raw_txt)
        if not isinstance(loaded, dict) or not loaded:
            raise ValueError("`assembly_types` must be a non-empty YAML mapping.")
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
                    raise ValueError(f"Invalid type assignment: '{tok}'.")
                cs, ns = tok.split(sep, 1)
                parts = [int(p.strip()) for p in cs.split(",") if p.strip()]
                if len(parts) != 2:
                    raise ValueError(f"Invalid assembly coordinate: '{cs}'.")
                overrides[f"{parts[0]},{parts[1]}"] = ns.strip()
        else:
            map_rows = lines
    return types_dict, map_rows, overrides


def _detect_unmapped_blocks(raw: Mapping[str, Any]) -> list[str]:
    blocks: list[str] = []
    if isinstance(raw.get("coupling"), Mapping):
        mode = str(raw["coupling"].get("mode", "none")).lower()
        if mode not in ("none", "openmc"):
            blocks.append("coupling")
    if isinstance(raw.get("limits"), Mapping) and raw["limits"]:
        blocks.append("limits")
    if isinstance(raw.get("outputs"), Mapping) and any(
        k in raw["outputs"] for k in ("vtk_interval", "checkpoint_interval", "prefix")
    ):
        blocks.append("outputs")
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


def _spec_to_gui_item(g: SpacerGridSpec) -> dict[str, Any]:
    """Serialize a `SpacerGridSpec` to a JSON-friendly dict for the GUI per-grid editor."""
    lm = g.loss_model.strip().lower()
    return {
        "z_center": round(float(g.z_center), 5),
        "strap_height_mm": round(float(g.strap_height) * 1.0e3, 3),
        "strap_thickness_mm": (
            round(float(g.strap_thickness) * 1.0e3, 4) if g.strap_thickness is not None else None
        ),
        "grid_type": g.grid_type,
        "loss_model": lm,
        "k_loss": round(float(g.k_loss), 5) if lm == "direct" else None,
        "blockage_ratio": round(float(g.blockage_ratio), 5),
        "eps_strap": round(float(g.eps_strap), 5),
        "eps_spring": round(float(g.eps_spring), 5),
        "eps_dimple": round(float(g.eps_dimple), 5),
        "eps_weld_up": round(float(g.eps_weld_up), 5),
        "eps_weld_down": round(float(g.eps_weld_down), 5),
        "eps_vane": round(float(g.eps_vane), 5),
        "strap_shape": g.strap_shape,
        "spring_shape": g.spring_shape,
        "dimple_shape": g.dimple_shape,
        "vane_pattern": g.vane_pattern,
        "vane_angle_deg": round(float(g.vane_angle_deg), 3),
        "vane_drag_type": g.vane_drag_type,
        "chun_oh_form_mode": g.chun_oh_form_mode,
        "mixing_decay_model": g.mixing_decay_model,
        "delta_beta_mv": round(float(g.delta_beta_mv), 5),
        "decay_length_mix_dh": round(float(g.decay_length_mix_dh), 4),
        "decay_length_vane_dh": round(float(g.decay_length_vane_dh), 4),
        "vane_decay_near_weight": round(float(g.vane_decay_near_weight), 4),
        "decay_length_vane_near_dh": round(float(g.decay_length_vane_near_dh), 4),
        "tdc": round(float(g.tdc), 5),
        "template": g.template or "",
    }


def _gui_item_to_yaml_item(raw_it: Mapping[str, Any], *, z_override: float | None = None) -> dict[str, Any]:
    """Convert a GUI per-grid editor dict into a clean declarative `spacer_grids.items[]` entry."""
    z_val = float(z_override) if z_override is not None else float(raw_it.get("z_center", 0.0))
    g_type = str(raw_it.get("grid_type") or "mv").strip().lower()
    is_no_vane = g_type in ("nmv", "simple", "support")
    lm = str(raw_it.get("loss_model") or "direct").strip().lower()
    v_pat = "none" if is_no_vane else str(raw_it.get("vane_pattern") or "checkerboard_swirl").strip().lower()
    if v_pat == "none":
        is_no_vane = True

    item: dict[str, Any] = {
        "z_center": f"{z_val:.5f} m",
        "grid_type": g_type,
        "loss_model": lm,
    }
    if lm == "direct":
        k_val = _opt_float(raw_it.get("k_loss"))
        if k_val is not None:
            item["k_loss"] = round(k_val, 5)
    sh_mm = _opt_float(raw_it.get("strap_height_mm"))
    if sh_mm is not None and sh_mm > 0.0:
        item["strap_height"] = f"{sh_mm:g} mm"
    ts_mm = _opt_float(raw_it.get("strap_thickness_mm"))
    if ts_mm is not None and ts_mm > 0.0:
        item["strap_thickness"] = f"{ts_mm:g} mm"

    for k_str in ("strap_shape", "spring_shape", "dimple_shape", "chun_oh_form_mode", "mixing_decay_model"):
        sv = _opt_str(raw_it.get(k_str))
        if sv:
            item[k_str] = sv

    for k_num in (
        "blockage_ratio",
        "eps_strap",
        "eps_spring",
        "eps_dimple",
        "eps_weld_up",
        "eps_weld_down",
        "decay_length_mix_dh",
        "decay_length_vane_dh",
        "vane_decay_near_weight",
        "decay_length_vane_near_dh",
        "tdc",
    ):
        fv = _opt_float(raw_it.get(k_num))
        if fv is not None:
            item[k_num] = round(fv, 6)

    item["vane_pattern"] = v_pat
    if is_no_vane:
        item["vane_angle_deg"] = 0.0
        item["eps_vane"] = 0.0
        item["vane_drag_type"] = "none"
        item["delta_beta_mv"] = 0.0
    else:
        va = _opt_float(raw_it.get("vane_angle_deg"))
        if va is not None:
            item["vane_angle_deg"] = round(va, 4)
        ev = _opt_float(raw_it.get("eps_vane"))
        if ev is not None:
            item["eps_vane"] = round(ev, 6)
        vdt = _opt_str(raw_it.get("vane_drag_type"))
        if vdt:
            item["vane_drag_type"] = vdt
        db = _opt_float(raw_it.get("delta_beta_mv"))
        if db is not None:
            item["delta_beta_mv"] = round(db, 6)

    return item


def _sim_to_form_state(sim: SimulationInput, raw: Mapping[str, Any]) -> dict[str, Any]:
    op = sim.operating
    s = sim.solver
    fu = sim.fuel
    sg = sim.spacer_grids
    ic = sim.initial_condition

    if sim.bundle is not None:
        active_height = float(sim.bundle.height)
    elif sim.core is not None:
        active_height = float(sim.core.assembly.height)
    elif sim.psbt is not None:
        active_height = float(3.658 if sim.psbt.benchmark == "b5" else (sim.psbt.height or 1.555))
    else:
        active_height = 3.66

    # Resolve the true effective spacer grids so the GUI NEVER disagrees with the solver!
    try:
        resolved_grids = _resolve_spacer_grids(sg, height=active_height, base_dir=sim.base_dir)
    except Exception:  # noqa: BLE001
        resolved_grids = sg.items

    sg_items_gui = [_spec_to_gui_item(g) for g in resolved_grids]
    n_grids_actual = len(resolved_grids)
    first_grid = resolved_grids[0] if resolved_grids else None

    raw_sg_obj = raw.get("spacer_grids")
    raw_sg: Mapping[str, Any] = raw_sg_obj if isinstance(raw_sg_obj, Mapping) else {}

    # Detect spacing_mode accurately
    if "spacing_mode" in raw_sg and raw_sg.get("spacing_mode") in ("uniform", "individual"):
        eff_spacing_mode = str(raw_sg["spacing_mode"]).strip().lower()
    elif sg.preset != "none" and not sg.items:
        try:
            eff_spacing_mode = SpacerGridDatabase.load(sg.grids_db).get_bank(sg.preset).spacing_mode
        except Exception:  # noqa: BLE001
            eff_spacing_mode = "uniform"
    elif n_grids_actual <= 2:
        eff_spacing_mode = "uniform"
    else:
        diffs = [
            resolved_grids[k + 1].z_center - resolved_grids[k].z_center
            for k in range(n_grids_actual - 1)
        ]
        eff_spacing_mode = "uniform" if (max(diffs) - min(diffs)) <= 1.5e-3 else "individual"

    # Detect definition_mode accurately (all equal vs heterogeneous per-grid)
    if "definition_mode" in raw_sg and raw_sg.get("definition_mode") in ("uniform", "individual"):
        eff_def_mode = str(raw_sg["definition_mode"]).strip().lower()
    elif sg.preset != "none" and not sg.items:
        try:
            eff_def_mode = SpacerGridDatabase.load(sg.grids_db).get_bank(sg.preset).definition_mode
        except Exception:  # noqa: BLE001
            eff_def_mode = "uniform"
    elif n_grids_actual <= 1:
        eff_def_mode = "uniform"
    else:
        first_sig = {k: v for k, v in sg_items_gui[0].items() if k != "z_center"}
        all_same = all(
            {k: v for k, v in it.items() if k != "z_center"} == first_sig
            for it in sg_items_gui[1:]
        )
        eff_def_mode = "uniform" if all_same else "individual"

    eff_bot_dist = (
        round(float(sg.bottom_end_distance), 5)
        if sg.bottom_end_distance is not None
        else (round(float(resolved_grids[0].z_center), 5) if resolved_grids else None)
    )
    eff_top_dist = (
        round(float(sg.top_end_distance), 5)
        if sg.top_end_distance is not None
        else (
            round(max(0.0, active_height - float(resolved_grids[-1].z_center)), 5)
            if resolved_grids
            else None
        )
    )

    eff_loss_model = (
        sg.loss_model
        if sg.loss_model_explicit or first_grid is None
        else first_grid.loss_model
    )
    eff_vane_pattern = (
        sg.vane_pattern
        if sg.vane_pattern_explicit or first_grid is None
        else first_grid.vane_pattern
    )
    eff_grid_type = (
        sg.grid_type
        if sg.grid_type is not None
        else (first_grid.grid_type if first_grid is not None else "mv")
    )
    eff_k_loss = (
        round(float(sg.k_loss), 5)
        if sg.k_loss is not None
        else (
            round(float(first_grid.k_loss), 5)
            if first_grid is not None and eff_loss_model == "direct"
            else None
        )
    )

    def _sg_val(field_name: str, scale: float = 1.0) -> Any:
        val = getattr(sg, field_name, None)
        if val is None and first_grid is not None and eff_def_mode == "uniform":
            val = getattr(first_grid, field_name, None)
        if val is None:
            return None
        if isinstance(val, (int, float)):
            return round(float(val) * scale, 6)
        return val

    form: dict[str, Any] = {
        "case_name": sim.case.name,
        "case_description": sim.case.description,
        "is_example": bool(sim.case.is_example),
        "mode": sim.mode,
        # Bundle defaults
        "n_rods": 3,
        "pitch_mm": 12.6,
        "rod_diameter_mm": 9.5,
        "guide_tube_diameter_mm": None,
        "guide_tube_arrangement": "none",
        "guide_tube_positions": [],
        "control_rod_positions": [],
        "assembly_width_mm": None,
        "bundle_lower_nozzle_k": 0.0,
        "bundle_lower_nozzle_blockage": 0.0,
        "bundle_lower_nozzle_length_mm": 0.0,
        "bundle_lower_nozzle_geometry_type": "standard",
        "bundle_upper_nozzle_k": 0.0,
        "bundle_upper_nozzle_blockage": 0.0,
        "bundle_upper_nozzle_length_mm": 0.0,
        "bundle_upper_nozzle_geometry_type": "standard",
        "wall_distance_mm": 6.3,
        "boundary_condition": "wall",
        "height_m": 3.66,
        "n_z": 24,
        # Spacer grids (count-first, spacing + end distances, uniform/individual, YAML presets)
        "spacer_grid_preset": sg.preset,
        "sg_n_grids": n_grids_actual,
        "sg_spacing_mode": eff_spacing_mode,
        "sg_bottom_end_distance": eff_bot_dist,
        "sg_top_end_distance": eff_top_dist,
        "sg_definition_mode": eff_def_mode,
        "sg_grid_type": eff_grid_type,
        "sg_k_loss": eff_k_loss,
        "sg_tdc": _sg_val("tdc"),
        "sg_items": sg_items_gui,
        "grid_loss_model": eff_loss_model,
        "vane_pattern": eff_vane_pattern,
        "vane_crossflow_mode": s.vane_crossflow_mode,
        "decay_superposition": sg.decay_superposition,
        "grids_db_path": sg.grids_db or "",
        "grid_template": sg.template or (first_grid.template if first_grid and first_grid.template else ""),
        "grid_strap_thickness_mm": _sg_val("strap_thickness", 1.0e3),
        "grid_strap_height_mm": _sg_val("strap_height", 1.0e3),
        "grid_strap_shape": sg.strap_shape or (first_grid.strap_shape if first_grid and eff_def_mode == "uniform" else ""),
        "grid_spring_shape": sg.spring_shape or (first_grid.spring_shape if first_grid and eff_def_mode == "uniform" else ""),
        "grid_dimple_shape": sg.dimple_shape or (first_grid.dimple_shape if first_grid and eff_def_mode == "uniform" else ""),
        "grid_blockage_ratio": _sg_val("blockage_ratio"),
        "grid_eps_strap": _sg_val("eps_strap"),
        "grid_eps_spring": _sg_val("eps_spring"),
        "grid_eps_dimple": _sg_val("eps_dimple"),
        "grid_eps_weld_up": _sg_val("eps_weld_up"),
        "grid_eps_weld_down": _sg_val("eps_weld_down"),
        "grid_eps_vane": _sg_val("eps_vane"),
        "grid_vane_angle_deg": _sg_val("vane_angle_deg"),
        "grid_vane_drag_type": sg.vane_drag_type or (first_grid.vane_drag_type if first_grid and eff_def_mode == "uniform" else ""),
        "grid_chun_oh_form_mode": sg.chun_oh_form_mode or (first_grid.chun_oh_form_mode if first_grid and eff_def_mode == "uniform" else ""),
        "grid_mixing_decay_model": sg.mixing_decay_model or (first_grid.mixing_decay_model if first_grid and eff_def_mode == "uniform" else ""),
        "grid_delta_beta_mv": _sg_val("delta_beta_mv"),
        "grid_decay_length_mix_dh": _sg_val("decay_length_mix_dh"),
        "grid_decay_length_vane_dh": _sg_val("decay_length_vane_dh"),
        "grid_vane_decay_near_weight": _sg_val("vane_decay_near_weight"),
        "grid_decay_length_vane_near_dh": _sg_val("decay_length_vane_near_dh"),
        # Operating conditions
        "pressure_mpa": round(op.pressure_out * 1e-6, 6),
        "mass_flux": float(op.mass_flux) if op.mass_flux is not None else 3200.0,
        "t_inlet_c": round(op.t_inlet - 273.15, 4),
        "q_rod_kw_m": round(op.q_rod_avg * 1e-3, 4) if op.q_rod_avg is not None else 0.0,
        "hot_rod_factor": float(op.hot_rod_factor),
        "radial_profile": op.radial_profile,
        "radial_peaking_factor": float(op.radial_peaking_factor),
        "radial_power_map": [list(r) for r in op.radial_power_map] if op.radial_power_map else None,
        "axial_profile": op.axial_profile,
        "axial_sine_shift": float(op.axial_sine_shift),
        "axial_poly_coeffs": [float(c) for c in op.axial_poly_coeffs] if op.axial_poly_coeffs else [0.5, 2.0, -2.0, 0.0, 0.0],
        "axial_poly_coord": op.axial_poly_coord,
        "total_power_kw": round(op.total_power * 1e-3, 4) if op.total_power is not None else None,
        # Fluid / physics
        "fluid_coolant": sim.fluid.coolant,
        "fluid_source": sim.fluid.source,
        "friction_model": s.friction_model,
        "heat_transfer_model": s.heat_transfer_model,
        "boiling_htc_model": s.boiling_htc_model,
        "two_phase": bool(s.two_phase),
        "void_model": s.void_model,
        "subcooled_boiling": bool(s.subcooled_boiling),
        "subcooled_boiling_model": s.subcooled_boiling_model,
        "two_phase_friction_model": s.two_phase_friction_model,
        "two_phase_mixing_model": s.two_phase_mixing_model,
        "beus_theta_m": float(s.beus_theta_m),
        "void_drift_model": s.void_drift_model,
        "void_drift_km": float(s.void_drift_km),
        "chf_model": s.chf_model,
        # 1D fuel rod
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
        # Parallel (local shared-memory + OpenMPI distributed)
        "parallel_mode": sim.parallel.mode,
        "parallel_threads": sim.parallel.threads,
        "parallel_threading_layer": sim.parallel.threading_layer,
        "parallel_min_channels": int(sim.parallel.min_channels_parallel),
        "parallel_min_rods": int(sim.parallel.min_rods_parallel),
        "parallel_guard_blas": bool(sim.parallel.guard_blas_threads),
        "mpi_enabled": bool(sim.parallel.mpi.enabled),
        "mpi_ranks": int(sim.parallel.mpi.ranks),
        "mpi_partitioner": sim.parallel.mpi.partitioner,
        "mpi_launcher": sim.parallel.mpi.launcher,
        "mpi_hostfile": sim.parallel.mpi.hostfile or "",
        "mpi_map_by": sim.parallel.mpi.map_by or "",
        "mpi_bind_to": sim.parallel.mpi.bind_to or "",
        "mpi_oversubscribe": bool(sim.parallel.mpi.oversubscribe),
        "mpi_wsl_distro": sim.parallel.mpi.wsl_distro or "",
        "mpi_vtk_distributed": bool(sim.parallel.mpi.vtk_distributed),
        "mpi_auto_launch": bool(sim.parallel.mpi.auto_launch),
        # Core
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
        "core_thermal_bc_mode": "adiabatic",
        "core_heat_loss_model": "convective",
        "core_u_ext": 250.0,
        "core_t_amb_c": 50.0,
        "core_q_flux": 5000.0,
        "core_loss_fraction": 0.02,
        "core_inlet_flow_mode": "uniform",
        "core_flow_dev_pct": 0.0,
        "core_flow_dev_shape": "linear",
        "core_flow_imported_text": "",
        # Transient
        "transient_enabled": bool(sim.transient is not None and sim.transient.enabled),
        "transient": None,
        # Initial condition (v0.5.3)
        "ic_enabled": bool(ic is not None and ic.enabled and ic.source),
        "ic_source": ic.source if ic is not None and ic.source else "",
        "ic_allow_axial_interpolation": bool(ic.allow_axial_interpolation) if ic is not None else True,
        "ic_reset_time": bool(ic.reset_time) if ic is not None else False,
        # Neutronics & OpenMC coupling (single-file)
        "neutronics": _neutronics_to_dict(sim.neutronics) if sim.neutronics is not None else None,
        "coupling_openmc": (
            {
                "mode": sim.coupling.mode,
                "backend": sim.coupling.openmc_backend or ("auto" if sim.coupling.openmc_driver == "subprocess" else sim.coupling.openmc_driver),
                "run_immediately": bool(sim.coupling.openmc_run_immediately),
                "run_mode": sim.coupling.openmc_run_mode,
                "docker_image": sim.coupling.openmc_docker_image,
                "doppler_formula": sim.coupling.openmc_doppler_formula,
                "convergence_mode": sim.coupling.openmc_convergence_mode,
                "tol_rms_t_cool_k": float(sim.coupling.openmc_tol_rms_t_cool_k),
                "plateau_enabled": bool(sim.coupling.openmc_plateau_enabled),
                "plateau_window": int(sim.coupling.openmc_plateau_window),
                "bypass_fraction": float(sim.coupling.openmc_bypass_fraction),
                "keep_statepoints": bool(sim.coupling.openmc_keep_statepoints),
                "max_iterations": int(sim.coupling.openmc_max_iterations),
                "tol_power": float(sim.coupling.openmc_tol_power),
                "tol_t_fuel_k": float(sim.coupling.openmc_tol_t_fuel_k),
                "tol_rho_kg_m3": float(sim.coupling.openmc_tol_rho_kg_m3),
                "tol_keff_pcm": float(sim.coupling.openmc_tol_keff_pcm),
                "use_mc_sigma": bool(sim.coupling.openmc_use_mc_sigma),
                "mc_noise_rel": float(sim.coupling.openmc_mc_noise_rel),
                "working_dir": sim.coupling.openmc_working_dir or "",
                "relaxation_scheme": sim.coupling.relaxation_scheme,
                "relaxation_omega": float(sim.coupling.relaxation_omega),
                "mapping_mode": sim.coupling.mapping_mode,
                "serpent_ifc_file": sim.coupling.serpent_ifc_file or "",
                "serpent_power_file": sim.coupling.serpent_power_file or "",
                "serpent_res_file": sim.coupling.serpent_res_file or "",
                "serpent_material_name": sim.coupling.serpent_material_name,
            }
            if sim.coupling is not None
            else None
        ),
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
                "control_rod_positions": [list(p) for p in b.control_rod_positions],
                "assembly_width_mm": round(b.assembly_width * 1e3, 4) if b.assembly_width is not None else None,
                "bundle_lower_nozzle_k": round(b.lower_nozzle_k, 5),
                "bundle_lower_nozzle_blockage": round(b.lower_nozzle_blockage, 5),
                "bundle_lower_nozzle_length_mm": round(b.lower_nozzle_length * 1e3, 4),
                "bundle_lower_nozzle_geometry_type": b.lower_nozzle_geometry_type,
                "bundle_upper_nozzle_k": round(b.upper_nozzle_k, 5),
                "bundle_upper_nozzle_blockage": round(b.upper_nozzle_blockage, 5),
                "bundle_upper_nozzle_length_mm": round(b.upper_nozzle_length * 1e3, 4),
                "bundle_upper_nozzle_geometry_type": b.upper_nozzle_geometry_type,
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
        form["core_mask_grid"] = [[bool(v) for v in row] for row in c.core_mask]
        form["core_assembly_pitch_mm"] = round(
            (c.assembly_pitch if c.assembly_pitch is not None else c.assembly.n_rods * c.assembly.pitch) * 1e3, 4
        )
        form["core_assembly_type_names"] = ["default"] + [t.name for t in c.assembly_types]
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
        form["core_thermal_bc_mode"] = c.thermal_bc.mode
        form["core_heat_loss_model"] = c.thermal_bc.loss_model
        form["core_u_ext"] = float(c.thermal_bc.u_ext_w_m2k or 250.0)
        form["core_t_amb_c"] = round(float(c.thermal_bc.t_amb_k) - 273.15, 2)
        form["core_q_flux"] = float(c.thermal_bc.q_flux_w_m2 or 5000.0)
        form["core_loss_fraction"] = float(c.thermal_bc.loss_fraction or 0.02)
        if op.inlet_flow:
            form["core_inlet_flow_mode"] = str(op.inlet_flow.get("mode", "uniform"))
            form["core_flow_dev_pct"] = float(op.inlet_flow.get("center_deviation_pct", 0.0))
            form["core_flow_dev_shape"] = str(op.inlet_flow.get("center_deviation_shape", "linear"))
            form["core_flow_imported_text"] = str(op.inlet_flow.get("imported_text") or "")
        elif op.assembly_flow_factors:
            form["core_inlet_flow_mode"] = "imported"
            form["core_flow_imported_text"] = "; ".join(
                f"{ay},{ax}:{v:g}" for (ay, ax), v in op.assembly_flow_factors
            )

        # Preserve original YAML text for assembly_types if present in raw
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
        # Fallback: if transient.init_checkpoint is set and initial_condition is not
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
    """Parses a simulation YAML (or custom database) to populate the GUI sidebar."""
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
    workdir: Path | None = None,
    expand_full: bool = False,
) -> dict[str, Any]:
    """Applies sidebar edits onto `base_yaml_text` while preserving non-visual advanced blocks."""
    req_mode_hint = str(form_state.get("mode") or "").strip().lower()
    if not base_yaml_text or not base_yaml_text.strip():
        seed_kind = "core" if req_mode_hint == "core" else "bundle"
        base_yaml_text = create_new_case_yaml(seed_kind)

    try:
        raw_loaded = yaml.safe_load(base_yaml_text) if base_yaml_text.strip() else {}
    except yaml.YAMLError as exc:
        return {"ok": False, "error": f"Invalid base YAML: {exc}"}

    if not isinstance(raw_loaded, Mapping):
        return {"ok": False, "error": "The base YAML document must be a mapping."}

    doc: dict[str, Any] = copy.deepcopy(dict(raw_loaded))

    # Expand workflow preset references (`assembly_preset`, `full_core_preset`, etc.) if present
    if any(k in doc for k in ("assembly_preset", "full_core_preset", "coupling_preset", "assembly_presets")):
        from pysubchannel.config.resolver import resolve_input_mapping

        res_m = resolve_input_mapping(
            doc,
            workdir=workdir or base_dir,
            base_dir=base_dir or workdir,
        )
        doc = copy.deepcopy(res_m.merged_dict)

    # If the document inherits `preset:`, expand a copy solely to inspect the mode
    eff_doc = doc
    if "preset" in doc and doc["preset"] is not None:
        resolved = resolve_example_path(str(doc["preset"]), base_dir=base_dir)
        if resolved is not None:
            pdoc, _ = load_base_input_mapping(str(resolved), base_dir=resolved.parent)
            eff_doc = deep_merge_input_dicts(pdoc, doc)

    _geom_raw = eff_doc.get("geometry")
    geom_eff: Mapping[str, Any] = _geom_raw if isinstance(_geom_raw, Mapping) else {}
    prev_mode = str(geom_eff.get("type") or "bundle").strip().lower()
    mode = str(form_state.get("mode") or prev_mode or "bundle").strip().lower()
    if mode != prev_mode and "preset" in doc:
        # Mode switch (e.g., Assembly -> Full Reactor) supersedes a previous single-mode `preset:`
        doc.pop("preset", None)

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
        # Strip core-only geometry keys when transitioning from Full Reactor -> Assembly
        for ck in (
            "core_mask",
            "assembly",
            "assembly_pitch",
            "symmetry",
            "boundary_mode",
            "default_fidelity",
            "zoom_assemblies",
            "bypass",
            "assembly_types",
            "assembly_type_map",
            "assembly_type_overrides",
            "thermal_bc",
            "name",
            "preset",
            "n_assemblies_side",
            "include_baffle_wall_friction",
            "compute_divfree_swirl",
        ):
            geom.pop(ck, None)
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
        if "control_rod_positions" in form_state:
            cr_pos = form_state.get("control_rod_positions") or []
            if cr_pos:
                geom["control_rod_positions"] = [[int(p[0]), int(p[1])] for p in cr_pos]
            else:
                geom.pop("control_rod_positions", None)
        aw_mm = _opt_float(form_state.get("assembly_width_mm"))
        if aw_mm is not None and aw_mm > 0.0:
            geom["assembly_width"] = f"{aw_mm:g} mm"
        elif "assembly_width_mm" in form_state:
            geom.pop("assembly_width", None)
        if any(
            k in form_state
            for k in (
                "bundle_lower_nozzle_k",
                "bundle_lower_nozzle_blockage",
                "bundle_lower_nozzle_length_mm",
                "bundle_upper_nozzle_k",
                "bundle_upper_nozzle_blockage",
                "bundle_upper_nozzle_length_mm",
            )
        ):
            lo_k = _opt_float(form_state.get("bundle_lower_nozzle_k")) or 0.0
            lo_b = _opt_float(form_state.get("bundle_lower_nozzle_blockage")) or 0.0
            lo_l = (_opt_float(form_state.get("bundle_lower_nozzle_length_mm")) or 0.0) * 1.0e-3
            lo_gt = _opt_str(form_state.get("bundle_lower_nozzle_geometry_type")) or "standard"
            up_k = _opt_float(form_state.get("bundle_upper_nozzle_k")) or 0.0
            up_b = _opt_float(form_state.get("bundle_upper_nozzle_blockage")) or 0.0
            up_l = (_opt_float(form_state.get("bundle_upper_nozzle_length_mm")) or 0.0) * 1.0e-3
            up_gt = _opt_str(form_state.get("bundle_upper_nozzle_geometry_type")) or "standard"
            if any(v > 0.0 for v in (lo_k, lo_b, lo_l, up_k, up_b, up_l)):
                geom["nozzles"] = {
                    "lower": {"k_base": lo_k, "blockage_ratio": lo_b, "length": lo_l, "geometry_type": lo_gt},
                    "upper": {"k_base": up_k, "blockage_ratio": up_b, "length": up_l, "geometry_type": up_gt},
                }
            else:
                geom.pop("nozzles", None)
    elif mode == "core":
        # If transitioning from Assembly (`bundle`) -> Full Reactor (`core`), preserve active Assembly geometry
        _bundle_geom_keys = (
            "n_rods",
            "pitch",
            "rod_diameter",
            "wall_distance",
            "height",
            "boundary_condition",
            "guide_tube_arrangement",
            "guide_tube_positions",
            "guide_tube_diameter",
            "control_rod_positions",
            "assembly_width",
        )
        if not isinstance(geom.get("assembly"), Mapping):
            handed_assy: dict[str, Any] = {}
            for bk in _bundle_geom_keys:
                if bk in geom:
                    handed_assy[bk] = copy.deepcopy(geom[bk])
            active_assy_in = form_state.get("active_assembly")
            if isinstance(active_assy_in, Mapping):
                if active_assy_in.get("n_rods") is not None:
                    handed_assy["n_rods"] = int(active_assy_in["n_rods"])
                if active_assy_in.get("pitch_mm") is not None:
                    handed_assy["pitch"] = f"{float(active_assy_in['pitch_mm']):g} mm"
                if active_assy_in.get("rod_diameter_mm") is not None:
                    handed_assy["rod_diameter"] = f"{float(active_assy_in['rod_diameter_mm']):g} mm"
                if active_assy_in.get("wall_distance_mm") is not None:
                    handed_assy["wall_distance"] = f"{float(active_assy_in['wall_distance_mm']):g} mm"
                if active_assy_in.get("height_m") is not None:
                    handed_assy["height"] = f"{float(active_assy_in['height_m']):g} m"
                if active_assy_in.get("boundary_condition"):
                    handed_assy["boundary_condition"] = str(active_assy_in["boundary_condition"])
            if handed_assy:
                geom["assembly"] = handed_assy
        for bk in _bundle_geom_keys:
            geom.pop(bk, None)

        # Resolve Multi-Assembly Preset assignments if provided from Full Reactor tab
        multi_assys = form_state.get("core_multi_assemblies")
        if isinstance(multi_assys, list) and multi_assys:
            from pysubchannel.config.presets import PresetManager
            from pysubchannel.config.resolver import (
                _assembly_preset_to_core_type_dict,
                _assembly_preset_to_sim_doc,
            )
            from pysubchannel.config.schema import (
                AssemblyPresetConfig,
                validate_multi_assembly_compatibility,
            )

            pm = PresetManager(workdir or base_dir or Path.cwd())
            resolved_assys: dict[str, AssemblyPresetConfig] = {}
            for row in multi_assys:
                if not isinstance(row, Mapping):
                    continue
                slot_k = str(row.get("slot") or "").strip()
                preset_ref = str(row.get("preset") or "").strip()
                if slot_k and preset_ref:
                    try:
                        acfg, _ = pm.load_assembly_preset(preset_ref, base_dir=base_dir or workdir)
                        resolved_assys[slot_k] = acfg
                    except Exception as exc:  # noqa: BLE001
                        return {"ok": False, "error": f"Failed to load assembly preset '{preset_ref}': {exc}"}
            if resolved_assys:
                if len(resolved_assys) >= 2:
                    try:
                        validate_multi_assembly_compatibility(resolved_assys, tol_m=1.0e-6)
                    except Exception as exc:  # noqa: BLE001
                        return {"ok": False, "error": str(exc)}
                first_k = next(iter(resolved_assys))
                first_assy = resolved_assys[first_k]
                base_assy_geom = _assembly_preset_to_sim_doc(first_assy)["geometry"]
                base_assy_geom.pop("type", None)
                geom["assembly"] = base_assy_geom
                geom["assembly_pitch"] = first_assy.lateral_width_m
                if len(resolved_assys) >= 2:
                    geom["assembly_types"] = {
                        sk: _assembly_preset_to_core_type_dict(ac)
                        for sk, ac in resolved_assys.items()
                        if sk != first_k
                    }

        # Ensure a valid core_mask or preset exists when transitioning from Assembly -> Full Reactor
        has_mask_or_preset = bool(
            geom.get("core_mask")
            or geom.get("n_assemblies_side") is not None
            or (geom.get("preset") and str(geom.get("preset")).lower() not in ("none", "custom"))
        )
        if not has_mask_or_preset:
            rad_prof = str(form_state.get("core_radial_profile") or "cosine").strip().lower()
            if rad_prof == "beavrs":
                geom["preset"] = "beavrs_17x17"
            else:
                geom["core_mask"] = ["XXX", "XXX", "XXX"]
                geom["preset"] = "custom"
                if "assembly_pitch" not in geom and isinstance(geom.get("assembly"), Mapping):
                    try:
                        nr_a = int(geom["assembly"].get("n_rods", 3))
                        p_raw = geom["assembly"].get("pitch", 0.0126)
                        p_m = float(str(p_raw).split()[0]) * (1e-3 if "mm" in str(p_raw) else 1.0)
                        wd_raw = geom["assembly"].get("wall_distance", 0.5 * p_m)
                        wd_m = float(str(wd_raw).split()[0]) * (1e-3 if "mm" in str(wd_raw) else 1.0)
                        geom["assembly_pitch"] = (nr_a - 1) * p_m + 2.0 * wd_m
                    except (ValueError, TypeError):
                        pass

        # Determine active grid bounds so stale default coordinates (e.g. 7,8) don't break a 3x3 core
        mask_for_bounds = geom.get("core_mask")
        max_ay_bound: int | None = None
        max_ax_bound: int | None = None
        if isinstance(mask_for_bounds, list) and mask_for_bounds:
            max_ay_bound = len(mask_for_bounds)
            first_row = mask_for_bounds[0]
            max_ax_bound = len(first_row.split() if isinstance(first_row, str) and " " in first_row.strip() else first_row)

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
                if max_ay_bound is not None and max_ax_bound is not None:
                    zs = [[ay, ax] for ay, ax in zs if 0 <= ay < max_ay_bound and 0 <= ax < max_ax_bound]
                if zs:
                    geom["zoom_assemblies"] = zs
                elif prev_mode != "core":
                    geom.pop("zoom_assemblies", None)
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
            if max_ay_bound is not None and max_ax_bound is not None:
                sp_map = {
                    k: v
                    for k, v in sp_map.items()
                    if (
                        len(k.split(",")) == 2
                        and 0 <= int(k.split(",")[0].strip()) < max_ay_bound
                        and 0 <= int(k.split(",")[1].strip()) < max_ax_bound
                    )
                }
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

        if "core_thermal_bc_mode" in form_state:
            tmode = str(form_state.get("core_thermal_bc_mode") or "adiabatic").strip().lower()
            if tmode == "lateral_heat_loss":
                hl_model = str(form_state.get("core_heat_loss_model") or "convective").strip().lower()
                tbc_d: dict[str, Any] = {"mode": "lateral_heat_loss", "loss_model": hl_model}
                if hl_model == "convective":
                    tbc_d["u_ext_w_m2k"] = float(form_state.get("core_u_ext") or 250.0)
                    tbc_d["t_amb_k"] = float(form_state.get("core_t_amb_c") or 50.0) + 273.15
                elif hl_model == "fixed_flux":
                    tbc_d["q_flux_w_m2"] = float(form_state.get("core_q_flux") or 5000.0)
                else:
                    tbc_d["loss_fraction"] = float(form_state.get("core_loss_fraction") or 0.02)
                geom["thermal_bc"] = tbc_d
            else:
                geom.pop("thermal_bc", None)
    elif mode == "psbt":
        if "n_z" in form_state:
            geom["n_z"] = int(form_state["n_z"])
    doc["geometry"] = geom

    # 4. spacer_grids (count-first, spacing + end distances, uniform/individual, mandatory K for direct)
    _sg_str_map = (
        ("grid_template", "template"),
        ("grid_strap_shape", "strap_shape"),
        ("grid_spring_shape", "spring_shape"),
        ("grid_dimple_shape", "dimple_shape"),
        ("grid_vane_drag_type", "vane_drag_type"),
        ("grid_chun_oh_form_mode", "chun_oh_form_mode"),
        ("grid_mixing_decay_model", "mixing_decay_model"),
    )
    _sg_mm_map = (
        ("grid_strap_thickness_mm", "strap_thickness"),
        ("grid_strap_height_mm", "strap_height"),
    )
    _sg_num_map = (
        ("grid_blockage_ratio", "blockage_ratio"),
        ("grid_eps_strap", "eps_strap"),
        ("grid_eps_spring", "eps_spring"),
        ("grid_eps_dimple", "eps_dimple"),
        ("grid_eps_weld_up", "eps_weld_up"),
        ("grid_eps_weld_down", "eps_weld_down"),
        ("grid_eps_vane", "eps_vane"),
        ("grid_vane_angle_deg", "vane_angle_deg"),
        ("grid_delta_beta_mv", "delta_beta_mv"),
        ("grid_decay_length_mix_dh", "decay_length_mix_dh"),
        ("grid_decay_length_vane_dh", "decay_length_vane_dh"),
        ("grid_vane_decay_near_weight", "vane_decay_near_weight"),
        ("grid_decay_length_vane_near_dh", "decay_length_vane_near_dh"),
        ("sg_tdc", "tdc"),
    )
    _sg_trigger_keys = {
        "sg_n_grids",
        "sg_spacing_mode",
        "sg_bottom_end_distance",
        "sg_top_end_distance",
        "sg_definition_mode",
        "sg_grid_type",
        "sg_k_loss",
        "sg_items",
        "spacer_grid_preset",
        "grid_loss_model",
        "vane_pattern",
        "decay_superposition",
        "grids_db_path",
        *(fk for fk, _ in (*_sg_str_map, *_sg_mm_map, *_sg_num_map)),
    }

    if any(k in form_state for k in _sg_trigger_keys):
        if "sg_n_grids" in form_state:
            n_g = max(0, int(form_state["sg_n_grids"]))
            if n_g == 0:
                doc["spacer_grids"] = {"n_grids": 0}
            else:
                sp_mode = str(form_state.get("sg_spacing_mode") or "uniform").strip().lower()
                if sp_mode not in ("uniform", "individual"):
                    sp_mode = "uniform"
                def_mode = str(form_state.get("sg_definition_mode") or "uniform").strip().lower()
                if def_mode not in ("uniform", "individual"):
                    def_mode = "uniform"
                bot_d = _opt_float(form_state.get("sg_bottom_end_distance"))
                top_d = _opt_float(form_state.get("sg_top_end_distance"))
                d_sup = str(form_state.get("decay_superposition") or "max").strip().lower()
                gdb = _opt_str(form_state.get("grids_db_path"))

                # Determine active height for computing uniform positions when needed
                height_eff = _opt_float(form_state.get("height_m"))
                if height_eff is None:
                    raw_h = geom_eff.get("height")
                    if raw_h is None and isinstance(geom_eff.get("assembly"), Mapping):
                        raw_h = geom_eff["assembly"].get("height")
                    if isinstance(raw_h, (int, float)):
                        height_eff = float(raw_h)
                    elif isinstance(raw_h, str):
                        try:
                            height_eff = float(raw_h.strip().split()[0])
                        except (ValueError, IndexError):
                            height_eff = 3.66
                    else:
                        height_eff = 3.66

                new_sg: dict[str, Any] = {
                    "n_grids": n_g,
                    "spacing_mode": sp_mode,
                    "definition_mode": def_mode,
                    "decay_superposition": d_sup,
                }
                if bot_d is not None:
                    new_sg["bottom_end_distance"] = f"{bot_d:.5f} m"
                if top_d is not None:
                    new_sg["top_end_distance"] = f"{top_d:.5f} m"
                if gdb:
                    new_sg["grids_db"] = gdb

                if sp_mode == "uniform" and def_mode == "uniform":
                    g_type = str(form_state.get("sg_grid_type") or "mv").strip().lower()
                    lm = str(form_state.get("grid_loss_model") or "direct").strip().lower()
                    is_no_vane = g_type in ("nmv", "simple", "support")
                    v_pat = "none" if is_no_vane else str(form_state.get("vane_pattern") or "checkerboard_swirl").strip().lower()
                    if v_pat == "none":
                        is_no_vane = True

                    new_sg["grid_type"] = g_type
                    new_sg["loss_model"] = lm
                    if lm == "direct":
                        k_val = _opt_float(form_state.get("sg_k_loss"))
                        if k_val is not None:
                            new_sg["k_loss"] = round(k_val, 5)
                    new_sg["vane_pattern"] = v_pat

                    for fk, yk in _sg_str_map:
                        if fk in form_state:
                            sval = _opt_str(form_state[fk])
                            if sval:
                                new_sg[yk] = sval
                    for fk, yk in _sg_mm_map:
                        if fk in form_state:
                            fval = _opt_float(form_state[fk])
                            if fval is not None:
                                new_sg[yk] = f"{fval:g} mm"
                    for fk, yk in _sg_num_map:
                        if fk in form_state:
                            fval = _opt_float(form_state[fk])
                            if fval is not None:
                                new_sg[yk] = round(float(fval), 6)
                    if is_no_vane:
                        new_sg["vane_angle_deg"] = 0.0
                        new_sg["eps_vane"] = 0.0
                        new_sg["vane_drag_type"] = "none"
                        new_sg["delta_beta_mv"] = 0.0
                else:
                    raw_items_in = form_state.get("sg_items")
                    items_src: list[Mapping[str, Any]] = (
                        [it for it in raw_items_in if isinstance(it, Mapping)]
                        if isinstance(raw_items_in, list)
                        else []
                    )
                    if sp_mode == "uniform":
                        try:
                            z_list = list(
                                compute_uniform_grid_positions(
                                    height_eff,
                                    n_g,
                                    bottom_end_distance=bot_d,
                                    top_end_distance=top_d,
                                )
                            )
                        except ValueError as exc:
                            return {"ok": False, "error": str(exc)}
                    else:
                        z_list = [
                            float(items_src[idx].get("z_center", (idx + 1) * height_eff / (n_g + 1)))
                            if idx < len(items_src)
                            else (idx + 1) * height_eff / (n_g + 1)
                            for idx in range(n_g)
                        ]

                    if def_mode == "uniform":
                        shared_item: dict[str, Any] = {
                            "grid_type": str(form_state.get("sg_grid_type") or "mv").strip().lower(),
                            "loss_model": str(form_state.get("grid_loss_model") or "direct").strip().lower(),
                            "k_loss": _opt_float(form_state.get("sg_k_loss")),
                            "vane_pattern": str(form_state.get("vane_pattern") or "checkerboard_swirl").strip().lower(),
                            "strap_height_mm": _opt_float(form_state.get("grid_strap_height_mm")),
                            "strap_thickness_mm": _opt_float(form_state.get("grid_strap_thickness_mm")),
                            "strap_shape": _opt_str(form_state.get("grid_strap_shape")),
                            "spring_shape": _opt_str(form_state.get("grid_spring_shape")),
                            "dimple_shape": _opt_str(form_state.get("grid_dimple_shape")),
                            "blockage_ratio": _opt_float(form_state.get("grid_blockage_ratio")),
                            "eps_strap": _opt_float(form_state.get("grid_eps_strap")),
                            "eps_spring": _opt_float(form_state.get("grid_eps_spring")),
                            "eps_dimple": _opt_float(form_state.get("grid_eps_dimple")),
                            "eps_weld_up": _opt_float(form_state.get("grid_eps_weld_up")),
                            "eps_weld_down": _opt_float(form_state.get("grid_eps_weld_down")),
                            "eps_vane": _opt_float(form_state.get("grid_eps_vane")),
                            "vane_angle_deg": _opt_float(form_state.get("grid_vane_angle_deg")),
                            "vane_drag_type": _opt_str(form_state.get("grid_vane_drag_type")),
                            "chun_oh_form_mode": _opt_str(form_state.get("grid_chun_oh_form_mode")),
                            "mixing_decay_model": _opt_str(form_state.get("grid_mixing_decay_model")),
                            "delta_beta_mv": _opt_float(form_state.get("grid_delta_beta_mv")),
                            "decay_length_mix_dh": _opt_float(form_state.get("grid_decay_length_mix_dh")),
                            "decay_length_vane_dh": _opt_float(form_state.get("grid_decay_length_vane_dh")),
                            "vane_decay_near_weight": _opt_float(form_state.get("grid_vane_decay_near_weight")),
                            "decay_length_vane_near_dh": _opt_float(form_state.get("grid_decay_length_vane_near_dh")),
                            "tdc": _opt_float(form_state.get("sg_tdc")),
                        }
                        yaml_items = [
                            _gui_item_to_yaml_item(shared_item, z_override=z_list[idx])
                            for idx in range(n_g)
                        ]
                    else:
                        yaml_items = []
                        for idx in range(n_g):
                            src_it = items_src[idx] if idx < len(items_src) else (
                                items_src[-1] if items_src else {}
                            )
                            yaml_items.append(
                                _gui_item_to_yaml_item(src_it, z_override=z_list[idx])
                            )
                    if z_list:
                        new_sg["bottom_end_distance"] = f"{z_list[0]:.5f} m"
                        new_sg["top_end_distance"] = f"{max(0.0, height_eff - z_list[-1]):.5f} m"
                    new_sg["items"] = yaml_items

                doc["spacer_grids"] = new_sg
        else:
            # Backward-compatible partial spacer-grid patch (without `sg_n_grids`)
            sg = dict(doc.get("spacer_grids") or {}) if isinstance(doc.get("spacer_grids"), Mapping) else {}
            sg.pop("k_grid_mid", None)
            old_loss_model = str(sg.get("loss_model", "")).strip()
            old_vane_pattern = str(sg.get("vane_pattern", "")).strip()
            if "grid_loss_model" in form_state:
                sg["loss_model"] = str(form_state["grid_loss_model"])
            if "sg_k_loss" in form_state:
                kv = _opt_float(form_state["sg_k_loss"])
                if kv is not None:
                    sg["k_loss"] = round(kv, 5)
                else:
                    sg.pop("k_loss", None)
            if "sg_grid_type" in form_state and _opt_str(form_state["sg_grid_type"]):
                sg["grid_type"] = _opt_str(form_state["sg_grid_type"])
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

            for fk, yk in _sg_str_map:
                if fk in form_state:
                    sval = _opt_str(form_state[fk])
                    if sval:
                        sg[yk] = sval
                    else:
                        sg.pop(yk, None)
            for fk, yk in _sg_mm_map:
                if fk in form_state:
                    fval = _opt_float(form_state[fk])
                    if fval is not None:
                        sg[yk] = f"{fval:g} mm"
                    else:
                        sg.pop(yk, None)
            for fk, yk in _sg_num_map:
                if fk in form_state:
                    fval = _opt_float(form_state[fk])
                    if fval is not None:
                        sg[yk] = float(fval)
                    else:
                        sg.pop(yk, None)

            if "spacer_grid_preset" in form_state:
                new_gp = str(form_state["spacer_grid_preset"]).strip()
                if new_gp == "none":
                    sg = {"n_grids": 0}
                elif new_gp:
                    sg["preset"] = new_gp
                    sg.pop("items", None)

            if isinstance(sg.get("items"), list) and sg["items"]:
                new_lm = str(sg.get("loss_model", "")).strip()
                new_vp = str(sg.get("vane_pattern", "")).strip()
                lm_changed = bool(new_lm and old_loss_model and new_lm != old_loss_model)
                vp_changed = bool(new_vp and old_vane_pattern and new_vp != old_vane_pattern)
                patched_items: list[Any] = []
                for raw_it in sg["items"]:
                    if not isinstance(raw_it, Mapping):
                        patched_items.append(raw_it)
                        continue
                    it = dict(raw_it)
                    if lm_changed:
                        it["loss_model"] = new_lm
                    if vp_changed:
                        it["vane_pattern"] = new_vp
                        if new_vp == "none":
                            it["vane_angle_deg"] = 0.0
                            it["eps_vane"] = 0.0
                            it["vane_drag_type"] = "none"
                            it["delta_beta_mv"] = 0.0
                            it["grid_type"] = "nmv"
                    for _, yk in (*_sg_str_map, *_sg_mm_map, *_sg_num_map):
                        if yk in sg and yk != "template":
                            it[yk] = sg[yk]
                    patched_items.append(it)
                sg["items"] = patched_items

            if sg:
                doc["spacer_grids"] = sg

    # 5. operating
    op = dict(doc.get("operating") or {}) if isinstance(doc.get("operating"), Mapping) else {}
    if "pressure_mpa" in form_state:
        op["pressure_out"] = f"{float(form_state['pressure_mpa']):g} MPa"
    if "t_inlet_c" in form_state:
        op["t_inlet"] = f"{float(form_state['t_inlet_c']):g} C"
    if "axial_profile" in form_state:
        ax_p_str = str(form_state["axial_profile"]).strip().lower()
        op["axial_profile"] = ax_p_str
        if ax_p_str == "sine":
            sh = _opt_float(form_state.get("axial_sine_shift"))
            op["axial_sine_shift"] = float(sh) if sh is not None else 0.0
            op.pop("axial_poly_coeffs", None)
            op.pop("axial_poly_coord", None)
        elif ax_p_str == "polynomial":
            raw_pc = form_state.get("axial_poly_coeffs")
            if isinstance(raw_pc, Sequence) and not isinstance(raw_pc, (str, bytes)) and len(raw_pc) > 0:
                op["axial_poly_coeffs"] = [float(c) for c in raw_pc[:5]]
            else:
                op["axial_poly_coeffs"] = [
                    _opt_float(form_state.get(f"axial_poly_c{k}")) or 0.0 for k in range(5)
                ]
            op["axial_poly_coord"] = str(form_state.get("axial_poly_coord") or "normalized").strip().lower()
            op.pop("axial_sine_shift", None)
        else:
            op.pop("axial_sine_shift", None)
            op.pop("axial_poly_coeffs", None)
            op.pop("axial_poly_coord", None)
    else:
        if "axial_sine_shift" in form_state:
            sh = _opt_float(form_state.get("axial_sine_shift"))
            if sh is not None:
                op["axial_sine_shift"] = float(sh)
        if "axial_poly_coeffs" in form_state and form_state["axial_poly_coeffs"]:
            op["axial_poly_coeffs"] = [float(c) for c in form_state["axial_poly_coeffs"][:5]]
        if "axial_poly_coord" in form_state and form_state["axial_poly_coord"]:
            op["axial_poly_coord"] = str(form_state["axial_poly_coord"]).strip().lower()
    if mode == "core":
        if prev_mode != "core":
            op.pop("mass_flux", None)
            op.pop("q_rod_avg", None)
            op.pop("hot_rod_factor", None)
            op.pop("radial_power_map", None)
        if "core_total_power_mw" in form_state:
            op["total_power"] = f"{float(form_state['core_total_power_mw']):g} MW"
            op.pop("q_rod_avg", None)
        if "core_total_flow_kg_s" in form_state:
            op["total_mass_flow"] = float(form_state["core_total_flow_kg_s"])
            op.pop("mass_flux", None)
        if "core_radial_profile" in form_state:
            op["radial_profile"] = str(form_state["core_radial_profile"])
        if "core_inlet_flow_mode" in form_state:
            if_mode = str(form_state.get("core_inlet_flow_mode") or "uniform").strip().lower()
            if if_mode == "center_deviation":
                op["inlet_flow"] = {
                    "mode": "center_deviation",
                    "center_deviation_pct": float(form_state.get("core_flow_dev_pct") or 0.0),
                    "center_deviation_shape": str(form_state.get("core_flow_dev_shape") or "linear"),
                }
                op.pop("assembly_flow_factors", None)
            elif if_mode == "imported":
                imp_txt = _opt_str(form_state.get("core_flow_imported_text"))
                op["inlet_flow"] = {
                    "mode": "imported",
                    "imported_text": imp_txt,
                }
                op.pop("assembly_flow_factors", None)
            else:
                op.pop("inlet_flow", None)
                op.pop("assembly_flow_factors", None)
    elif mode == "psbt":
        if "mass_flux" in form_state:
            op["mass_flux"] = float(form_state["mass_flux"])
        if "total_power_kw" in form_state and form_state["total_power_kw"] not in (None, ""):
            op["total_power"] = f"{float(form_state['total_power_kw']):g} kW"
    else:
        if prev_mode == "core":
            op.pop("total_mass_flow", None)
            op.pop("total_power", None)
            op.pop("inlet_flow", None)
            op.pop("assembly_flow_factors", None)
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
    if "fluid_coolant" in form_state and _opt_str(form_state["fluid_coolant"]):
        fl["coolant"] = _opt_str(form_state["fluid_coolant"])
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
        ("friction_model", "friction_model", str),
        ("heat_transfer_model", "heat_transfer_model", str),
        ("boiling_htc_model", "boiling_htc_model", str),
        ("two_phase", "two_phase", bool),
        ("void_model", "void_model", str),
        ("subcooled_boiling", "subcooled_boiling", bool),
        ("subcooled_boiling_model", "subcooled_boiling_model", str),
        ("two_phase_friction_model", "two_phase_friction_model", str),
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
    else:
        sv.pop("inlet_bc_mode", None)
        sv.pop("linear_solver", None)
    doc["solver"] = sv

    # 8b. parallel (local threading & OpenMPI distributed execution)
    _par_keys = (
        "parallel_mode",
        "parallel_threads",
        "parallel_threading_layer",
        "parallel_min_channels",
        "parallel_min_rods",
        "parallel_guard_blas",
        "mpi_enabled",
        "mpi_ranks",
        "mpi_partitioner",
        "mpi_launcher",
        "mpi_hostfile",
        "mpi_map_by",
        "mpi_bind_to",
        "mpi_oversubscribe",
        "mpi_wsl_distro",
        "mpi_vtk_distributed",
        "mpi_auto_launch",
    )
    if any(k in form_state for k in _par_keys):
        par_d = (
            copy.deepcopy(dict(doc.get("parallel") or {}))
            if isinstance(doc.get("parallel"), Mapping)
            else {}
        )
        mpi_d = (
            dict(par_d.get("mpi") or {})
            if isinstance(par_d.get("mpi"), Mapping)
            else {}
        )
        if "parallel_mode" in form_state and _opt_str(form_state["parallel_mode"]):
            par_d["mode"] = _opt_str(form_state["parallel_mode"]).lower()
        if "parallel_threads" in form_state:
            pt = _opt_float(form_state["parallel_threads"])
            if pt is not None and int(pt) >= 1:
                par_d["threads"] = int(pt)
            else:
                par_d.pop("threads", None)
        if "parallel_threading_layer" in form_state and _opt_str(form_state["parallel_threading_layer"]):
            par_d["threading_layer"] = _opt_str(form_state["parallel_threading_layer"]).lower()
        if "parallel_min_channels" in form_state and form_state["parallel_min_channels"] not in (None, ""):
            par_d["min_channels_parallel"] = max(1, int(form_state["parallel_min_channels"]))
        if "parallel_min_rods" in form_state and form_state["parallel_min_rods"] not in (None, ""):
            par_d["min_rods_parallel"] = max(1, int(form_state["parallel_min_rods"]))
        if "parallel_guard_blas" in form_state:
            par_d["guard_blas_threads"] = bool(form_state["parallel_guard_blas"])

        if "mpi_enabled" in form_state:
            mpi_d["enabled"] = bool(form_state["mpi_enabled"])
        if "mpi_ranks" in form_state and form_state["mpi_ranks"] not in (None, ""):
            mpi_d["ranks"] = max(1, int(form_state["mpi_ranks"]))
        if "mpi_partitioner" in form_state and _opt_str(form_state["mpi_partitioner"]):
            mpi_d["partitioner"] = _opt_str(form_state["mpi_partitioner"]).lower()
        if "mpi_launcher" in form_state and _opt_str(form_state["mpi_launcher"]):
            mpi_d["launcher"] = _opt_str(form_state["mpi_launcher"]).lower()
        for fk, yk in (
            ("mpi_hostfile", "hostfile"),
            ("mpi_map_by", "map_by"),
            ("mpi_bind_to", "bind_to"),
            ("mpi_wsl_distro", "wsl_distro"),
        ):
            if fk in form_state:
                sv_s = _opt_str(form_state[fk])
                if sv_s:
                    mpi_d[yk] = sv_s
                else:
                    mpi_d.pop(yk, None)
        for fk, yk in (
            ("mpi_oversubscribe", "oversubscribe"),
            ("mpi_vtk_distributed", "vtk_distributed"),
            ("mpi_auto_launch", "auto_launch"),
        ):
            if fk in form_state:
                mpi_d[yk] = bool(form_state[fk])

        if mpi_d.get("enabled") or int(mpi_d.get("ranks", 1)) > 1 or any(
            mpi_d.get(k) for k in ("hostfile", "map_by", "bind_to", "wsl_distro", "oversubscribe", "vtk_distributed", "auto_launch")
        ) or mpi_d.get("partitioner", "auto") != "auto" or mpi_d.get("launcher", "auto") != "auto":
            par_d["mpi"] = mpi_d
        else:
            par_d.pop("mpi", None)

        # Keep YAML tidy when everything is purely at defaults
        is_default_par = (
            par_d.get("mode", "auto") == "auto"
            and "threads" not in par_d
            and par_d.get("threading_layer", "default") == "default"
            and int(par_d.get("min_channels_parallel", 64)) == 64
            and int(par_d.get("min_rods_parallel", 64)) == 64
            and bool(par_d.get("guard_blas_threads", True)) is True
            and "mpi" not in par_d
        )
        if is_default_par and "parallel" not in raw_loaded:
            doc.pop("parallel", None)
        elif par_d:
            doc["parallel"] = par_d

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

    # 10. neutronics (surgical update preserving any advanced custom overrides)
    if isinstance(form_state.get("neutronics"), Mapping):
        base_n = copy.deepcopy(dict(doc.get("neutronics") or {})) if isinstance(doc.get("neutronics"), Mapping) else {}
        incoming_n = copy.deepcopy(dict(form_state["neutronics"]))
        for k_n, v_n in incoming_n.items():
            if isinstance(v_n, Mapping) and isinstance(base_n.get(k_n), Mapping):
                merged_sub = copy.deepcopy(dict(base_n[k_n]))
                for sk, sv in v_n.items():
                    if isinstance(sv, Mapping) and isinstance(merged_sub.get(sk), Mapping):
                        sub_d = {**dict(merged_sub[sk]), **copy.deepcopy(dict(sv))}
                        if k_n == "materials" and sk == "fuel":
                            for clear_k in ("pin_enrichment_map", "assembly_enrichment_map"):
                                if clear_k in sv and sv[clear_k] is None:
                                    sub_d.pop(clear_k, None)
                        merged_sub[sk] = sub_d
                    else:
                        if k_n == "materials" and sk == "fuel" and isinstance(sv, Mapping):
                            sub_d = copy.deepcopy(dict(sv))
                            for clear_k in ("pin_enrichment_map", "assembly_enrichment_map"):
                                if clear_k in sub_d and sub_d[clear_k] is None:
                                    sub_d.pop(clear_k, None)
                            merged_sub[sk] = sub_d
                        else:
                            merged_sub[sk] = copy.deepcopy(sv)
                base_n[k_n] = merged_sub
            else:
                base_n[k_n] = copy.deepcopy(v_n)
        doc["neutronics"] = base_n

    # 11. coupling.openmc (surgical update preserving serpent/precice/fmi sub-blocks)
    if isinstance(form_state.get("coupling_openmc"), Mapping):
        co = dict(form_state["coupling_openmc"])
        cp_d = copy.deepcopy(dict(doc.get("coupling") or {})) if isinstance(doc.get("coupling"), Mapping) else {}
        if "mode" in co and co["mode"]:
            cp_d["mode"] = str(co["mode"])
        rel_d = dict(cp_d.get("relaxation") or {}) if isinstance(cp_d.get("relaxation"), Mapping) else {}
        if "relaxation_scheme" in co and co["relaxation_scheme"]:
            rel_d["scheme"] = str(co["relaxation_scheme"])
        if "relaxation_omega" in co and co["relaxation_omega"] is not None:
            rel_d["omega"] = float(co["relaxation_omega"])
        if rel_d:
            cp_d["relaxation"] = rel_d
        omc_d = dict(cp_d.get("openmc") or {}) if isinstance(cp_d.get("openmc"), Mapping) else {}
        for ok in (
            "backend",
            "run_immediately",
            "run_mode",
            "docker_image",
            "doppler_formula",
            "convergence_mode",
            "tol_rms_t_cool_k",
            "plateau_enabled",
            "plateau_window",
            "bypass_fraction",
            "keep_statepoints",
            "max_iterations",
            "tol_power",
            "tol_t_fuel_k",
            "tol_rho_kg_m3",
            "tol_keff_pcm",
            "use_mc_sigma",
            "mc_noise_rel",
        ):
            if ok in co and co[ok] is not None:
                omc_d[ok] = co[ok]
        if "working_dir" in co:
            wd_s = _opt_str(co["working_dir"])
            omc_d["working_dir"] = wd_s if wd_s else None
        if omc_d:
            cp_d["openmc"] = omc_d
        if "mapping_mode" in co and co["mapping_mode"]:
            map_d = dict(cp_d.get("mapping") or {}) if isinstance(cp_d.get("mapping"), Mapping) else {}
            map_d["mode"] = str(co["mapping_mode"])
            cp_d["mapping"] = map_d
        if any(k in co for k in ("serpent_ifc_file", "serpent_power_file", "serpent_res_file", "serpent_material_name")):
            srp_d = dict(cp_d.get("serpent") or {}) if isinstance(cp_d.get("serpent"), Mapping) else {}
            for ck, sk in (
                ("serpent_ifc_file", "ifc_file"),
                ("serpent_power_file", "power_file"),
                ("serpent_res_file", "res_file"),
                ("serpent_material_name", "material_name"),
            ):
                if ck in co:
                    s_val = _opt_str(co[ck])
                    if s_val:
                        srp_d[sk] = s_val
                    elif sk != "material_name":
                        srp_d.pop(sk, None)
            if srp_d and str(cp_d.get("mode", "")).lower() == "serpent":
                cp_d["serpent"] = srp_d
        doc["coupling"] = cp_d

    out_yaml = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, default_flow_style=False)
    # Validate the resulting YAML while preserving banana diagnostics
    try:
        sim_validated = SimulationInput.from_yaml(out_yaml, source_name="gui_editor.yaml", base_dir=base_dir)
    except InputValidationError as exc:
        return {
            "ok": False,
            "yaml": out_yaml,
            "error": str(exc),
            "n_issues": len(exc.issues),
            "has_banana": any(i.is_banana for i in exc.issues),
        }

    if expand_full:
        full_doc = sim_validated.to_dict()
        # Preserve explicit metadata & any extra top-level sections from doc
        if isinstance(doc.get("metadata"), Mapping):
            full_doc = {"metadata": copy.deepcopy(dict(doc["metadata"])), **full_doc}
        for extra_k in ("limits", "outputs"):
            if extra_k in doc and extra_k not in full_doc:
                full_doc[extra_k] = copy.deepcopy(doc[extra_k])
        out_yaml = yaml.safe_dump(full_doc, sort_keys=False, allow_unicode=True, default_flow_style=False)

    return {
        "ok": True,
        "mode": sim_validated.mode,
        "yaml": out_yaml,
        "unmapped_blocks": _detect_unmapped_blocks(doc),
    }


def create_new_case_yaml(kind: str = "bundle") -> str:
    """Generates clean, editable YAML (without `is_example: true`)."""
    k = (kind or "bundle").strip().lower()
    if k == "blank":
        return """# PySubchannel — Blank Case (Clear Start)
case:
  name: new_case
  description: ""

geometry:
  type: bundle
  n_rods: 1
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  wall_distance: 6.3 mm
  height: 1.0 m
  n_z: 10
  boundary_condition: wall
  guide_tube_arrangement: none

spacer_grids:
  n_grids: 0

operating:
  pressure_out: 15.5 MPa
  t_inlet: 290 C
  mass_flux: 3000.0
  q_rod_avg: 10.0 kW/m
  axial_profile: uniform
  radial_profile: uniform

fluid:
  coolant: light_water
  source: auto

fuel:
  enabled: false
  fuel_material: uo2_95td
  clad_material: zircaloy_4
  h_gap: 10000 W/(m^2*K)
  n_fuel_rings: 6
  n_clad_rings: 2

solver:
  two_phase: false
  subcooled_boiling: false
  max_outer_iter: 120
  beta_mixing: 0.005
"""
    if k == "openmc_bundle":
        return OPENMC_BUNDLE_TEMPLATE_YAML
    if k == "openmc_core":
        return OPENMC_CORE_TEMPLATE_YAML
    if k == "core":
        return f"""# PySubchannel v{__version__} — New Case: PWR 3×3 Mini-Core
case:
  name: novo_nucleo_3x3
  description: "Editable 3×3 mini-core"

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
        return f"""# PySubchannel v{__version__} — New Case: PWR 3×3 Bundle Transient
case:
  name: novo_transiente_pwr3x3
  description: "Editable transient simulation (LOFA / ramp / SCRAM)"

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
        return f"""# PySubchannel v{__version__} — New Case: OECD/NEA PSBT Benchmark (B5)
case:
  name: novo_psbt_b5
  description: "OECD/NEA PSBT 5×5 bundle B5 benchmark"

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
    return f"""# PySubchannel v{__version__} — New Case: PWR 3×3 Bundle
case:
  name: novo_feixe_pwr3x3
  description: "Editable PWR 3×3 bundle"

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
