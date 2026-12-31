"""Unified single-file YAML preset resolver and `RUN_NAME_full_input_XXXX.yaml` compiler (Ring 3).

Enforces the **One Input File Rule**:
  1. Accepts both self-contained manual YAML and preset-referencing YAML
     (`assembly_preset`, `full_core_preset`, `coupling_preset`, `assembly_presets`).
  2. Resolves all preset references with deterministic precedence:
       Explicit run/local overrides > Full Core overrides (incl. Core coolant)
       > Coupling Preset > Full Core Preset > Assembly Preset defaults.
  3. Validates multi-assembly geometric compatibility, multi-material fuel fraction
     sums, center-deviation inlet flow conservation, and coolant feature flags.
  4. Writes the fully expanded, self-contained YAML to disk as:
       `<output_dir>/<RUN_NAME>_full_input_XXXX.yaml`
     paired with `<output_dir>/<RUN_NAME>_XXXX.log` using an auto-incrementing
     zero-padded sequential run number (`0001`, `0002`, ...) that never overwrites
     prior runs.
  5. Simulation runners execute STRICTLY from the compiled YAML file.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from pysubchannel import __version__
from pysubchannel.config.feature_flags import FeatureFlags, get_feature_flags
from pysubchannel.config.flow_profile import (
    generate_center_deviation_flow_factors,
    parse_imported_flow_profile,
)
from pysubchannel.config.presets import PresetManager
from pysubchannel.config.schema import (
    AssemblyPresetConfig,
    CoolantConfig,
    CoreInletFlowConfig,
    CoreLateralThermalBCConfig,
    CouplingPresetConfig,
    FuelMaterialZoneConfig,
    FullCorePresetConfig,
    canonicalize_coolant_name,
    validate_multi_assembly_compatibility,
)
from pysubchannel.core.database import deep_merge_dicts as deep_merge_dicts

_PRESET_REF_KEYS = frozenset(
    {
        "assembly_preset",
        "full_core_preset",
        "coupling_preset",
        "assembly_presets",
        "preset",
    }
)


def sanitize_run_name(raw_name: str | Path) -> str:
    """Produce a safe filename stem for `RUN_NAME_full_input_XXXX.yaml`."""
    raw = str(raw_name).strip()
    if raw.lower().endswith((".yaml", ".yml", ".json")) or "/" in raw or "\\" in raw:
        raw = Path(raw).stem
    # Strip trailing _full_input_XXXX if re-running a previously compiled file
    raw = re.sub(r"_full_input_\d{4,}$", "", raw)
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("_.")
    return cleaned or "pysubchannel_run"


@dataclass(frozen=True)
class RunFilePaths:
    """Allocated sequential paths for a single simulation execution."""

    run_name: str
    run_number: int
    run_number_str: str
    output_dir: Path
    resolved_input_path: Path
    log_path: Path
    summary_path: Path


def allocate_run_paths(output_dir: str | Path, run_name: str) -> RunFilePaths:
    """Determine the next unused sequential `XXXX` index without overwriting prior runs."""
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = sanitize_run_name(run_name)

    pat_input = re.compile(rf"^{re.escape(stem)}_full_input_(\d{{4,}})\.ya?ml$", re.IGNORECASE)
    pat_log = re.compile(rf"^{re.escape(stem)}_(\d{{4,}})\.log$", re.IGNORECASE)
    pat_summary = re.compile(rf"^{re.escape(stem)}_(\d{{4,}})_summary\.json$", re.IGNORECASE)

    max_seq = 0
    for child in out_dir.iterdir():
        if not child.is_file():
            continue
        m_in = pat_input.match(child.name)
        if m_in:
            max_seq = max(max_seq, int(m_in.group(1)))
            continue
        m_log = pat_log.match(child.name)
        if m_log:
            max_seq = max(max_seq, int(m_log.group(1)))
            continue
        m_sum = pat_summary.match(child.name)
        if m_sum:
            max_seq = max(max_seq, int(m_sum.group(1)))

    next_seq = max_seq + 1
    seq_str = f"{next_seq:04d}"
    return RunFilePaths(
        run_name=stem,
        run_number=next_seq,
        run_number_str=seq_str,
        output_dir=out_dir,
        resolved_input_path=(out_dir / f"{stem}_full_input_{seq_str}.yaml").resolve(),
        log_path=(out_dir / f"{stem}_{seq_str}.log").resolve(),
        summary_path=(out_dir / f"{stem}_{seq_str}_summary.json").resolve(),
    )


@dataclass(frozen=True)
class CompiledRunInput:
    """Result of compiling a manual or preset-referencing YAML into `RUN_NAME_full_input_XXXX.yaml`."""

    paths: RunFilePaths
    resolved_dict: dict[str, Any]
    resolved_yaml_text: str
    presets_merged: tuple[str, ...]
    coolant_override_applied: bool
    compatibility_report: dict[str, Any] | None
    warnings: tuple[str, ...]

    @property
    def resolved_input_path(self) -> Path:
        return self.paths.resolved_input_path

    @property
    def log_path(self) -> Path:
        return self.paths.log_path

    @property
    def summary_path(self) -> Path:
        return self.paths.summary_path


def _assembly_preset_to_sim_doc(assy: AssemblyPresetConfig) -> dict[str, Any]:
    """Convert a validated `AssemblyPresetConfig` into a canonical PySubchannel YAML dict."""
    geom: dict[str, Any] = {
        "type": "bundle",
        "preset": "none",
        "n_rods": assy.n_rods,
        "pitch": assy.pitch_m,
        "rod_diameter": assy.rod_diameter_m,
        "height": assy.active_height_m,
        "n_z": assy.n_z,
        "wall_distance": assy.effective_wall_distance_m,
        "boundary_condition": assy.boundary_condition,
        "guide_tube_arrangement": (
            "custom" if assy.guide_tube_positions else assy.guide_tube_arrangement
        ),
        "guide_tube_positions": [[r, c] for r, c in assy.guide_tube_positions],
        "control_rod_positions": [[r, c] for r, c in assy.control_rod_positions],
        "nozzles": {
            "lower": {
                "k_base": assy.lower_nozzle.k_loss,
                "blockage_ratio": assy.lower_nozzle.blockage_ratio,
                "length": assy.lower_nozzle.length_m,
                "geometry_type": assy.lower_nozzle.geometry_type,
            },
            "upper": {
                "k_base": assy.upper_nozzle.k_loss,
                "blockage_ratio": assy.upper_nozzle.blockage_ratio,
                "length": assy.upper_nozzle.length_m,
                "geometry_type": assy.upper_nozzle.geometry_type,
            },
        },
    }
    if assy.guide_tube_diameter_m is not None:
        geom["guide_tube_diameter"] = assy.guide_tube_diameter_m
    if assy.assembly_width_m is not None:
        geom["assembly_width"] = assy.assembly_width_m

    fuel_sec: dict[str, Any] = copy.deepcopy(assy.fuel) if assy.fuel else {"enabled": True}
    fuel_sec.setdefault("enabled", True)
    fuel_sec["fuel_material"] = assy.fuel_material
    fuel_sec["clad_material"] = assy.clad_material

    fluid_sec = _coolant_config_to_fluid_dict(assy.coolant)

    doc: dict[str, Any] = {
        "case": {
            "name": assy.name,
            "description": assy.description,
        },
        "geometry": geom,
        "spacer_grids": copy.deepcopy(assy.spacer_grids) if assy.spacer_grids else {"preset": "none", "n_grids": 0},
        "fluid": fluid_sec,
        "fuel": fuel_sec,
    }
    if assy.operating:
        doc["operating"] = copy.deepcopy(assy.operating)
    if assy.solver:
        doc["solver"] = copy.deepcopy(assy.solver)
    if assy.transient:
        doc["transient"] = copy.deepcopy(assy.transient)
    return doc


def _coolant_config_to_fluid_dict(coolant: CoolantConfig) -> dict[str, Any]:
    out: dict[str, Any] = {
        "coolant": coolant.coolant_type,
        "source": coolant.source,
        "constant_properties": coolant.constant_properties,
    }
    if coolant.cache_path:
        out["cache_path"] = coolant.cache_path
    if coolant.p_min is not None:
        out["p_min"] = coolant.p_min
    if coolant.p_max is not None:
        out["p_max"] = coolant.p_max
    if coolant.h_min is not None:
        out["h_min"] = coolant.h_min
    if coolant.h_max is not None:
        out["h_max"] = coolant.h_max
    return out


def _extract_core_active_coords(core_geom: Mapping[str, Any]) -> tuple[list[tuple[int, int]], tuple[int, int]]:
    """Determine active `(ay, ax)` coordinates and full grid shape `(n_ay, n_ax)` from core geometry."""
    from pysubchannel.core.core_map import build_beavrs_core_mask

    mask_raw = core_geom.get("core_mask")
    sym = str(core_geom.get("symmetry", "quarter")).strip().lower()
    grid: list[list[bool]] = []
    if isinstance(mask_raw, list) and mask_raw:
        if isinstance(mask_raw[0], str):
            for row_s in mask_raw:
                tokens = row_s.split() if " " in row_s.strip() else list(row_s.strip())
                grid.append([t.upper() in ("1", "X", "T", "TRUE") for t in tokens])
        elif isinstance(mask_raw[0], list):
            for row_l in mask_raw:
                grid.append([bool(v) for v in row_l])
    elif core_geom.get("n_assemblies_side") is not None:
        n_side = int(core_geom["n_assemblies_side"])
        grid = [[True] * n_side for _ in range(n_side)]
    else:
        preset_k = str(core_geom.get("preset", "beavrs_17x17")).strip().lower()
        if "minicore" in preset_k:
            n_side = int(core_geom.get("n_assemblies_side") or 3)
            grid = [[True] * n_side for _ in range(n_side)]
        else:
            bmask = build_beavrs_core_mask()
            grid = [[bool(bmask[r, c]) for c in range(bmask.shape[1])] for r in range(bmask.shape[0])]

    n_ay = len(grid)
    n_ax = len(grid[0]) if n_ay > 0 else 0
    coords: list[tuple[int, int]] = []
    for ay in range(n_ay):
        ay_y1 = (ay - 0.5 * n_ay + 1.0)
        if sym == "quarter" and ay_y1 <= 1.0e-9:
            continue
        for ax in range(n_ax):
            if not grid[ay][ax]:
                continue
            ax_x1 = (ax - 0.5 * n_ax + 1.0)
            if sym == "quarter" and ax_x1 <= 1.0e-9:
                continue
            coords.append((ay, ax))
    return coords, (n_ay, n_ax)


def _assembly_preset_to_core_type_dict(assy: AssemblyPresetConfig) -> dict[str, Any]:
    """Convert an `AssemblyPresetConfig` into a `geometry.assembly_types.<name>` dict."""
    entry: dict[str, Any] = {
        "description": assy.description,
        "n_rods": assy.n_rods,
        "pitch": assy.pitch_m,
        "rod_diameter": assy.rod_diameter_m,
        "height": assy.active_height_m,
        "wall_distance": assy.effective_wall_distance_m,
        "guide_tube_arrangement": (
            "custom" if assy.guide_tube_positions else assy.guide_tube_arrangement
        ),
        "guide_tube_positions": [[r, c] for r, c in assy.guide_tube_positions],
        "lower_nozzle_k": assy.lower_nozzle.k_loss,
        "lower_nozzle_blockage": assy.lower_nozzle.blockage_ratio,
        "lower_nozzle_length": assy.lower_nozzle.length_m,
        "upper_nozzle_k": assy.upper_nozzle.k_loss,
        "upper_nozzle_blockage": assy.upper_nozzle.blockage_ratio,
        "upper_nozzle_length": assy.upper_nozzle.length_m,
        "fuel": {
            **(copy.deepcopy(assy.fuel) if assy.fuel else {"enabled": True}),
            "fuel_material": assy.fuel_material,
            "clad_material": assy.clad_material,
        },
    }
    if assy.guide_tube_diameter_m is not None:
        entry["guide_tube_diameter"] = assy.guide_tube_diameter_m
    if assy.spacer_grids:
        entry["spacer_grids"] = copy.deepcopy(assy.spacer_grids)
    return entry


def _coupling_preset_to_sim_sections(cp: CouplingPresetConfig) -> dict[str, Any]:
    """Translate a validated `CouplingPresetConfig` into `neutronics:` and `coupling:` YAML sections."""
    neut_mats = copy.deepcopy(cp.materials) if cp.materials else {}
    fuel_mat_sec: dict[str, Any] = dict(neut_mats.get("fuel") or {})
    if cp.fuel_materials:
        pin_types: dict[str, dict[str, Any]] = {}
        for zone in cp.fuel_materials:
            z_entry: dict[str, Any] = {}
            if zone.enrichment_wt is not None:
                z_entry["enrichment_wt"] = zone.enrichment_wt
            if zone.density_g_cm3 is not None:
                z_entry["density"] = zone.density_g_cm3 * 1000.0
            if zone.components:
                z_entry["components"] = [c.model_dump(mode="python") for c in zone.components]
            pin_types[zone.name] = z_entry
        fuel_mat_sec["pin_types"] = pin_types
        if cp.fuel_materials[0].enrichment_wt is not None and "enrichment_wt" not in fuel_mat_sec:
            fuel_mat_sec["enrichment_wt"] = cp.fuel_materials[0].enrichment_wt
    if cp.pin_material_map is not None:
        fuel_mat_sec["pin_map"] = copy.deepcopy(cp.pin_material_map)
    if cp.assembly_material_map:
        fuel_mat_sec["assembly_material_map"] = dict(cp.assembly_material_map)
    neut_mats["fuel"] = fuel_mat_sec

    neutronics_sec: dict[str, Any] = {
        "batches": cp.transport.total_batches,
        "inactive": cp.transport.inactive_batches,
        "particles": cp.transport.particles_per_batch,
        "temperature_method": cp.transport.temperature_method,
        "temperature_range": list(cp.transport.temperature_range),
        "boundary_conditions": dict(cp.transport.boundary_conditions),
        "materials": neut_mats,
        "depletion": {
            "enabled": cp.depletion.enabled,
            "chain_file": cp.depletion.chain_file,
            "timesteps": list(cp.depletion.timesteps),
            "timestep_units": cp.depletion.timestep_units,
            "normalization_mode": cp.depletion.normalization_mode,
            "integrator": cp.depletion.integrator,
            "th_coupling": cp.depletion.th_coupling,
            "burnup_k_degradation": cp.depletion.burnup_k_degradation,
        },
    }
    if cp.depletion.boron_ppm_schedule is not None:
        neutronics_sec["depletion"]["boron_ppm_schedule"] = list(cp.depletion.boron_ppm_schedule)
    if cp.cross_sections:
        neutronics_sec["cross_sections"] = cp.cross_sections
    if cp.transport.seed is not None:
        neutronics_sec["seed"] = cp.transport.seed
    if cp.transport.threads is not None:
        neutronics_sec["threads"] = cp.transport.threads
    if cp.axial_structures:
        neutronics_sec["axial_structures"] = copy.deepcopy(cp.axial_structures)
    if cp.tallies:
        neutronics_sec["tallies"] = copy.deepcopy(cp.tallies)
    neutronics_sec.setdefault("core", {})
    neutronics_sec["core"]["coupling_granularity"] = (
        "pin_by_pin" if cp.mapping_strategy == "one_to_one" else "assembly"
    )

    coupling_sec: dict[str, Any] = {
        "mode": cp.engine,
        "relaxation": {
            "scheme": cp.relaxation_scheme,
            "omega": cp.relaxation_omega,
        },
        "mapping": {
            "mode": "one_to_one" if cp.mapping_strategy == "one_to_one" else "conservative_mesh",
        },
    }
    openmc_cfg = copy.deepcopy(cp.openmc) if cp.openmc else {}
    openmc_cfg.setdefault("max_iterations", cp.max_iterations)
    openmc_cfg.setdefault("tol_keff_pcm", cp.tol_keff_pcm)
    openmc_cfg.setdefault("tol_power", cp.tol_power)
    openmc_cfg.setdefault("tol_t_fuel_k", cp.tol_t_fuel_k)
    openmc_cfg.setdefault("tol_rms_t_cool_k", cp.tol_t_cool_k)
    coupling_sec["openmc"] = openmc_cfg
    if cp.serpent:
        coupling_sec["serpent"] = copy.deepcopy(cp.serpent)

    return {"neutronics": neutronics_sec, "coupling": coupling_sec}


@dataclass(frozen=True)
class ResolvedInputMapping:
    """In-memory resolved YAML mapping before allocating sequential output paths."""

    merged_dict: dict[str, Any]
    presets_merged: tuple[str, ...]
    coolant_override_applied: bool
    compatibility_report: dict[str, Any] | None
    warnings: tuple[str, ...]


def resolve_input_mapping(
    raw_doc: Mapping[str, Any],
    *,
    workdir: str | Path | None = None,
    base_dir: Path | None = None,
    feature_flags: FeatureFlags | None = None,
    preset_manager: PresetManager | None = None,
) -> ResolvedInputMapping:
    """Resolve preset references, precedence rules, compatibility, and flow profiles in memory."""
    flags = feature_flags if feature_flags is not None else get_feature_flags()
    eff_base = base_dir or (Path(workdir).resolve() if workdir is not None else Path.cwd().resolve())
    wd = Path(workdir).resolve() if workdir is not None else eff_base
    pm = preset_manager if preset_manager is not None else PresetManager(wd)

    presets_merged: list[str] = []
    warnings_out: list[str] = []
    coolant_override_applied = False
    compat_report: dict[str, Any] | None = None
    merged: dict[str, Any] = {}

    # 1. Legacy `preset:` (example / base YAML file inheritance)
    if raw_doc.get("preset"):
        from pysubchannel.io.examples_catalog import load_base_input_mapping

        base_map, ref_path = load_base_input_mapping(str(raw_doc["preset"]), base_dir=eff_base)
        merged = deep_merge_dicts(merged, base_map)
        presets_merged.append(f"base:{ref_path.name}")

    # 2. Assembly Preset (base layer)
    loaded_assemblies: dict[str, AssemblyPresetConfig] = {}
    if raw_doc.get("assembly_preset"):
        ap_ref = raw_doc["assembly_preset"]
        if isinstance(ap_ref, Mapping):
            assy_cfg = AssemblyPresetConfig.model_validate(dict(ap_ref))
            presets_merged.append(f"assembly:{assy_cfg.name}")
        else:
            assy_cfg, ap_path = pm.load_assembly_preset(str(ap_ref), base_dir=eff_base)
            presets_merged.append(f"assembly:{ap_path.stem}")
        loaded_assemblies["default"] = assy_cfg
        merged = deep_merge_dicts(merged, _assembly_preset_to_sim_doc(assy_cfg))

    # 3. Full Core Preset (overrides Assembly Preset defaults, including coolant!)
    core_preset_cfg: FullCorePresetConfig | None = None
    if raw_doc.get("full_core_preset"):
        fc_ref = raw_doc["full_core_preset"]
        if isinstance(fc_ref, Mapping):
            core_preset_cfg = FullCorePresetConfig.model_validate(dict(fc_ref))
            presets_merged.append(f"full_core:{core_preset_cfg.name}")
        else:
            core_preset_cfg, fc_path = pm.load_full_core_preset(str(fc_ref), base_dir=eff_base)
            presets_merged.append(f"full_core:{fc_path.stem}")

        # Resolve assembly presets referenced inside the Full Core preset
        for slot_key, a_ref in core_preset_cfg.assembly_presets.items():
            if isinstance(a_ref, Mapping):
                a_obj = AssemblyPresetConfig.model_validate(dict(a_ref))
                presets_merged.append(f"assembly[{slot_key}]:{a_obj.name}")
            else:
                a_obj, a_path = pm.load_assembly_preset(str(a_ref), base_dir=eff_base)
                presets_merged.append(f"assembly[{slot_key}]:{a_path.stem}")
            loaded_assemblies[slot_key] = a_obj

        core_doc = _full_core_preset_to_sim_doc(core_preset_cfg, loaded_assemblies)
        merged = deep_merge_dicts(merged, core_doc)
        coolant_override_applied = True

    # 4. Top-level or geometry-level multi-assembly preset map (`assembly_presets: {type_name: preset_ref}`)
    extra_assy_refs: dict[str, Any] = {}
    if isinstance(raw_doc.get("assembly_presets"), Mapping):
        extra_assy_refs.update(raw_doc["assembly_presets"])
    geom_raw = raw_doc.get("geometry")
    if isinstance(geom_raw, Mapping) and isinstance(geom_raw.get("assembly_presets"), Mapping):
        extra_assy_refs.update(geom_raw["assembly_presets"])

    if extra_assy_refs:
        for slot_key, a_ref in extra_assy_refs.items():
            if isinstance(a_ref, Mapping):
                a_obj = AssemblyPresetConfig.model_validate(dict(a_ref))
                presets_merged.append(f"assembly[{slot_key}]:{a_obj.name}")
            else:
                a_obj, a_path = pm.load_assembly_preset(str(a_ref), base_dir=eff_base)
                presets_merged.append(f"assembly[{slot_key}]:{a_path.stem}")
            loaded_assemblies[slot_key] = a_obj

    # 5. Coupling Preset
    if raw_doc.get("coupling_preset"):
        cp_ref = raw_doc["coupling_preset"]
        if isinstance(cp_ref, Mapping):
            cp_cfg = CouplingPresetConfig.model_validate(dict(cp_ref))
            presets_merged.append(f"coupling:{cp_cfg.name}")
        else:
            cp_cfg, cp_path = pm.load_coupling_preset(str(cp_ref), base_dir=eff_base)
            presets_merged.append(f"coupling:{cp_path.stem}")
        merged = deep_merge_dicts(merged, _coupling_preset_to_sim_sections(cp_cfg))

    # 6. Apply explicit local YAML overrides (highest precedence!), stripping preset pointer keys
    local_overrides: dict[str, Any] = {k: v for k, v in raw_doc.items() if k not in _PRESET_REF_KEYS}
    if isinstance(local_overrides.get("geometry"), Mapping):
        g_clean = {k: v for k, v in local_overrides["geometry"].items() if k != "assembly_presets"}
        local_overrides["geometry"] = g_clean
    merged = deep_merge_dicts(merged, local_overrides)

    # 7. Populate core assembly types from loaded multi-assembly presets & strictly validate compatibility
    geom_sec = merged.get("geometry")
    if isinstance(geom_sec, Mapping) and str(geom_sec.get("type", "")).strip().lower() == "core":
        geom_mut = dict(geom_sec)
        if loaded_assemblies:
            compat_report = validate_multi_assembly_compatibility(loaded_assemblies, tol_m=1.0e-6)
            default_key = "default" if "default" in loaded_assemblies else next(iter(loaded_assemblies))
            ref_assy = loaded_assemblies[default_key]
            # Populate base core assembly if not explicitly overridden
            if "assembly" not in geom_mut or not isinstance(geom_mut["assembly"], Mapping):
                geom_mut["assembly"] = _assembly_preset_to_sim_doc(ref_assy)["geometry"]
                geom_mut["assembly"].pop("type", None)
            geom_mut.setdefault("assembly_pitch", ref_assy.lateral_width_m)
            geom_mut.setdefault("total_axial_length", ref_assy.total_axial_length_m)
            if compat_report["non_conforming_axial_mesh"]:
                geom_mut["axial_coupling_method"] = "nearest_projection_shape_function"
            assy_types_mut = dict(geom_mut.get("assembly_types") or {})
            for t_key, a_obj in loaded_assemblies.items():
                if t_key == default_key and len(loaded_assemblies) == 1:
                    continue
                if t_key not in assy_types_mut:
                    assy_types_mut[t_key] = _assembly_preset_to_core_type_dict(a_obj)
            if assy_types_mut:
                geom_mut["assembly_types"] = assy_types_mut

            # Core coolant explicitly overrides assembly coolant!
            if "fluid" in local_overrides or core_preset_cfg is not None:
                coolant_override_applied = True
            else:
                # Inherit reference assembly coolant if core did not specify one
                merged.setdefault("fluid", _coolant_config_to_fluid_dict(ref_assy.coolant))

        # Validate core thermal_bc if present
        if "thermal_bc" in geom_mut and isinstance(geom_mut["thermal_bc"], Mapping):
            tbc = CoreLateralThermalBCConfig.model_validate(dict(geom_mut["thermal_bc"]))
            geom_mut["thermal_bc"] = tbc.model_dump(mode="python")

        # Resolve core inlet flow distribution (`uniform` | `imported` | `center_deviation`)
        op_mut = dict(merged.get("operating") or {})
        inlet_flow_raw = op_mut.get("inlet_flow")
        if isinstance(inlet_flow_raw, Mapping):
            inlet_cfg = CoreInletFlowConfig.model_validate(dict(inlet_flow_raw))
            active_coords, core_shape = _extract_core_active_coords(geom_mut)
            if inlet_cfg.mode == "center_deviation":
                factors = generate_center_deviation_flow_factors(
                    active_coords,
                    core_shape=core_shape,
                    deviation_pct=inlet_cfg.center_deviation_pct,
                    shape=inlet_cfg.center_deviation_shape,
                )
                op_mut["assembly_flow_factors"] = {f"{ay},{ax}": f for (ay, ax), f in factors.items()}
            elif inlet_cfg.mode == "imported":
                src_raw: Any = inlet_cfg.imported_factors
                if inlet_cfg.imported_text:
                    src_raw = inlet_cfg.imported_text
                elif inlet_cfg.imported_file:
                    fp = Path(inlet_cfg.imported_file)
                    if not fp.is_absolute():
                        fp = (eff_base / fp).resolve()
                    src_raw = fp.read_text(encoding="utf-8")
                factors = parse_imported_flow_profile(src_raw, active_coords)
                op_mut["assembly_flow_factors"] = {f"{ay},{ax}": f for (ay, ax), f in factors.items()}
            elif inlet_cfg.mode == "uniform":
                op_mut.pop("assembly_flow_factors", None)
            op_mut["inlet_flow"] = inlet_cfg.model_dump(mode="python")
            merged["operating"] = op_mut

        merged["geometry"] = geom_mut

    # 8. Validate multi-material fuel fraction sums (if defined in neutronics.materials.fuel.pin_types)
    neut_sec = merged.get("neutronics")
    if isinstance(neut_sec, Mapping):
        mats_sec = neut_sec.get("materials")
        if isinstance(mats_sec, Mapping):
            fm_sec = mats_sec.get("fuel")
            if isinstance(fm_sec, Mapping) and isinstance(fm_sec.get("pin_types"), Mapping):
                for zname, zbody in fm_sec["pin_types"].items():
                    if isinstance(zbody, Mapping) and zbody.get("components"):
                        FuelMaterialZoneConfig.model_validate({"name": str(zname), **dict(zbody)})

    # 9. Validate coolant against feature flags & enforce single-phase for experimental coolants
    fluid_mut = dict(merged.get("fluid") or {})
    coolant_raw = fluid_mut.get("coolant", "light_water")
    coolant_cfg = CoolantConfig(
        coolant_type=canonicalize_coolant_name(str(coolant_raw)),
        source=fluid_mut.get("source", "auto"),
        cache_path=fluid_mut.get("cache_path"),
        constant_properties=bool(fluid_mut.get("constant_properties", False)),
    )
    coolant_cfg.validate_against_flags(flags)
    fluid_mut["coolant"] = coolant_cfg.coolant_type
    if coolant_cfg.requires_single_phase():
        solver_mut = dict(merged.get("solver") or {})
        if solver_mut.get("two_phase", True) or solver_mut.get("subcooled_boiling", True):
            warnings_out.append(
                f"Experimental single-phase coolant '{coolant_cfg.coolant_type}' selected: "
                "automatically enforcing solver.two_phase=False and solver.subcooled_boiling=False."
            )
        solver_mut["two_phase"] = False
        solver_mut["subcooled_boiling"] = False
        merged["solver"] = solver_mut
    merged["fluid"] = fluid_mut
    return ResolvedInputMapping(
        merged_dict=merged,
        presets_merged=tuple(presets_merged),
        coolant_override_applied=coolant_override_applied,
        compatibility_report=compat_report,
        warnings=tuple(warnings_out),
    )


def compile_resolved_input(
    source: str | Path | Mapping[str, Any],
    *,
    output_dir: str | Path,
    workdir: str | Path | None = None,
    run_name: str | None = None,
    base_dir: Path | None = None,
    feature_flags: FeatureFlags | None = None,
    preset_manager: PresetManager | None = None,
) -> CompiledRunInput:
    """Resolve presets, validate constraints, and write `RUN_NAME_full_input_XXXX.yaml`."""
    source_path: Path | None = None
    if isinstance(source, Path) or (isinstance(source, str) and "\n" not in source and Path(source).is_file()):
        source_path = Path(source).resolve()
        raw_doc = yaml.safe_load(source_path.read_text(encoding="utf-8"))
        eff_base = base_dir or source_path.parent
    elif isinstance(source, str):
        raw_doc = yaml.safe_load(source)
        eff_base = base_dir or (Path(workdir).resolve() if workdir is not None else Path.cwd().resolve())
    else:
        raw_doc = copy.deepcopy(dict(source))
        eff_base = base_dir or (Path(workdir).resolve() if workdir is not None else Path.cwd().resolve())

    if not isinstance(raw_doc, Mapping):
        raise ValueError("Input configuration must be a YAML mapping.")

    wd = Path(workdir).resolve() if workdir is not None else Path(output_dir).resolve()
    resolved = resolve_input_mapping(
        raw_doc,
        workdir=wd,
        base_dir=eff_base,
        feature_flags=feature_flags,
        preset_manager=preset_manager,
    )
    merged = copy.deepcopy(resolved.merged_dict)
    presets_merged = list(resolved.presets_merged)
    coolant_override_applied = resolved.coolant_override_applied
    compat_report = resolved.compatibility_report
    warnings_out = list(resolved.warnings)

    # 10. Determine RUN_NAME and allocate sequential XXXX paths
    case_sec = dict(merged.get("case") or {})
    eff_run_name = sanitize_run_name(
        run_name
        or case_sec.get("name")
        or (source_path.stem if source_path is not None else "pysubchannel_run")
    )
    case_sec.setdefault("name", eff_run_name)
    merged["case"] = case_sec

    paths = allocate_run_paths(output_dir, eff_run_name)

    # 11. Attach top-level audit `metadata:` block and write RUN_NAME_full_input_XXXX.yaml
    now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
    meta_block: dict[str, Any] = {
        "pysubchannel_version": __version__,
        "run_name": paths.run_name,
        "run_number": paths.run_number_str,
        "generated_at": now_iso,
        "source_file": str(source_path) if source_path is not None else None,
        "presets_merged": list(presets_merged),
        "coolant_override_applied": coolant_override_applied,
        "resolved_input_file": paths.resolved_input_path.name,
        "log_file": paths.log_path.name,
    }
    if compat_report is not None:
        meta_block["multi_assembly_compatibility"] = {
            "compatible": compat_report["compatible"],
            "total_axial_length_m": compat_report["total_axial_length_m"],
            "lateral_width_m": compat_report["lateral_width_m"],
            "axial_coupling_method": compat_report["axial_coupling_method"],
        }
    if warnings_out:
        meta_block["warnings"] = list(warnings_out)

    final_doc: dict[str, Any] = {"metadata": meta_block}
    for k, v in merged.items():
        if k != "metadata":
            final_doc[k] = v

    comment_lines = [
        "# ==============================================================================",
        f"# PySubchannel v{__version__} — Resolved Self-Contained Simulation Input",
        f"# Run        : {paths.run_name} (#{paths.run_number_str})",
        f"# Generated  : {now_iso}",
        f"# Presets    : {', '.join(presets_merged) if presets_merged else 'none (self-contained manual YAML)'}",
        f"# Log File   : {paths.log_path.name}",
        "# ==============================================================================",
    ]
    yaml_body = yaml.safe_dump(
        final_doc,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    )
    full_text = "\n".join(comment_lines) + "\n" + yaml_body
    paths.resolved_input_path.write_text(full_text, encoding="utf-8")

    return CompiledRunInput(
        paths=paths,
        resolved_dict=final_doc,
        resolved_yaml_text=full_text,
        presets_merged=tuple(presets_merged),
        coolant_override_applied=coolant_override_applied,
        compatibility_report=compat_report,
        warnings=tuple(warnings_out),
    )


def _full_core_preset_to_sim_doc(
    fc: FullCorePresetConfig,
    loaded_assemblies: Mapping[str, AssemblyPresetConfig],
) -> dict[str, Any]:
    """Convert a `FullCorePresetConfig` + resolved assemblies into a canonical core YAML dict."""
    geom: dict[str, Any] = {
        "type": "core",
        "name": fc.name,
        "n_z": fc.n_z,
        "symmetry": fc.symmetry,
        "boundary_mode": fc.boundary_mode,
        "default_fidelity": fc.default_fidelity,
        "zoom_assemblies": [[r, c] for r, c in fc.zoom_assemblies],
        "thermal_bc": fc.thermal_bc.model_dump(mode="python"),
    }
    if fc.core_mask is not None:
        geom["core_mask"] = copy.deepcopy(fc.core_mask)
        geom["preset"] = "custom"
    elif fc.n_assemblies_side is not None:
        geom["preset"] = "minicore"
        geom["n_assemblies_side"] = fc.n_assemblies_side
    else:
        geom["preset"] = "beavrs_17x17"

    if fc.assembly_type_map is not None:
        if isinstance(fc.assembly_type_map, Mapping):
            geom["assembly_type_overrides"] = dict(fc.assembly_type_map)
        else:
            geom["assembly_type_map"] = list(fc.assembly_type_map)
    if fc.nozzles:
        geom["nozzles"] = copy.deepcopy(fc.nozzles)
    if fc.bypass:
        geom["bypass"] = copy.deepcopy(fc.bypass)

    if loaded_assemblies:
        default_key = "default" if "default" in loaded_assemblies else next(iter(loaded_assemblies))
        ref_assy = loaded_assemblies[default_key]
        assy_geom = _assembly_preset_to_sim_doc(ref_assy)["geometry"]
        assy_geom.pop("type", None)
        geom["assembly"] = assy_geom
        geom["assembly_pitch"] = ref_assy.lateral_width_m
        spacer_grids_sec = copy.deepcopy(ref_assy.spacer_grids)
        fuel_sec = {
            **(copy.deepcopy(ref_assy.fuel) if ref_assy.fuel else {"enabled": True}),
            "fuel_material": ref_assy.fuel_material,
            "clad_material": ref_assy.clad_material,
        }
    else:
        spacer_grids_sec = {"preset": "none", "n_grids": 0}
        fuel_sec = {"enabled": True}

    doc: dict[str, Any] = {
        "case": {
            "name": fc.name,
            "description": fc.description,
        },
        "geometry": geom,
        "spacer_grids": spacer_grids_sec,
        "operating": {
            "pressure_out": fc.pressure_out_pa,
            "t_inlet": fc.t_inlet_k,
            "total_power": fc.total_power_w,
            "total_mass_flow": fc.total_mass_flow_kg_s,
            "radial_profile": fc.radial_profile,
            "axial_profile": fc.axial_profile,
            "axial_sine_shift": fc.axial_sine_shift,
            **(
                {
                    "axial_poly_coeffs": list(fc.axial_poly_coeffs),
                    "axial_poly_coord": fc.axial_poly_coord,
                }
                if fc.axial_poly_coeffs
                else {}
            ),
            "inlet_flow": fc.inlet_flow.model_dump(mode="python"),
        },
        "fluid": _coolant_config_to_fluid_dict(fc.coolant_override),
        "fuel": fuel_sec,
    }
    if fc.solver:
        doc["solver"] = copy.deepcopy(fc.solver)
    if fc.transient:
        doc["transient"] = copy.deepcopy(fc.transient)
    return doc
