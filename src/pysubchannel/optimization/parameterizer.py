"""Universal YAML parameterizer for Dakota studies over `SimulationInput` (Ring 3).

Supports:
  - Dotted YAML paths at any level (`geometry.*`, `spacer_grids.*`, `fuel.*`,
    `operating.*`, `solver.*`, `transient.*`, `neutronics.*`, `coupling.*`, `limits.*`).
  - Wildcards (`*`) across lists and dicts (including `geometry.assembly_types.*.*`).
  - Automatic spacer-grid bank expansion when mutating `spacer_grids.items.<sel>.<field>`
    or `spacer_grids.<sel>.<field>` on a preset-based reference case.
  - Linked dictionary variables (`dict`) and database shortcuts (`db_source`).
  - Continuous coupled derived targets evaluated via safe AST expressions.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from pysubchannel.core.database import (
    AssemblyDatabase,
    KineticsDatabase,
    MaterialDatabase,
    SpacerGridDatabase,
)
from pysubchannel.core.grids import get_standard_spacer_grid_bank
from pysubchannel.io.examples_catalog import (
    deep_merge_input_dicts,
    load_base_input_mapping,
    resolve_example_path,
)
from pysubchannel.io.input_file import SimulationInput
from pysubchannel.optimization.case_spec import VariableSpec
from pysubchannel.optimization.safe_expr import evaluate_safe_expression

_GRID_TEMPLATE_FIELDS: tuple[str, ...] = (
    "grid_type",
    "strap_height",
    "strap_thickness",
    "strap_shape",
    "spring_shape",
    "dimple_shape",
    "k_loss",
    "blockage_ratio",
    "eps_strap",
    "eps_spring",
    "eps_dimple",
    "eps_weld_up",
    "eps_weld_down",
    "eps_vane",
    "vane_pattern",
    "vane_angle_deg",
    "vane_drag_type",
    "delta_beta_mv",
    "decay_length_mix_dh",
    "decay_length_vane_dh",
    "tdc",
)

_KNOWN_GRID_TYPES = frozenset({"mv", "nmv", "support", "ifm", "simple"})


def get_linked_presets_catalog() -> dict[str, list[dict[str, Any]]]:
    """Return available database shortcut options for GUI/CLI linked-dictionary authoring."""
    mdb = MaterialDatabase.default()
    gdb = SpacerGridDatabase.default()
    adb = AssemblyDatabase.default()
    kdb = KineticsDatabase.default()

    return {
        "spacer_grids.templates": [
            {"key": name, "label": name, "description": gdb.get_template(name).description}
            for name in gdb.list_templates()
        ],
        "spacer_grids.banks": [
            {"key": name, "label": name, "description": gdb.get_bank(name).description}
            for name in gdb.list_banks()
        ],
        "materials.fuel": [
            {"key": name, "label": mdb.get(name).display_name, "description": mdb.get(name).citation}
            for name in mdb.list_names(category="fuel")
        ],
        "materials.clad": [
            {"key": name, "label": mdb.get(name).display_name, "description": mdb.get(name).citation}
            for name in mdb.list_names(category="cladding")
        ],
        "materials.rod_presets": [
            {"key": name, "label": name, "description": mdb.get_fuel_rod_preset(name).description}
            for name in mdb.list_fuel_rod_presets()
        ],
        "assemblies": [
            {"key": name, "label": name, "description": adb.get(name).description}
            for name in adb.list_names()
        ],
        "kinetics": [
            {"key": name, "label": name, "description": kdb.get_delayed_preset(name).display_name}
            for name in kdb.list_delayed_presets()
        ],
    }


def resolve_db_linked_options(
    db_source: str,
    values: Sequence[str] | None = None,
    *,
    db_target: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve a `db_source` shortcut into `{option_key: {dotted_path: value}}`."""
    ds = str(db_source).strip().lower()
    requested = [str(v) for v in values] if values else None
    out: dict[str, dict[str, Any]] = {}

    if ds == "spacer_grids.templates":
        gdb = SpacerGridDatabase.default()
        prefix = (db_target or "spacer_grids.items.*").rstrip(".")
        keys = requested if requested is not None else list(gdb.list_templates())
        for name in keys:
            rec = gdb.get_template(name)
            bundle: dict[str, Any] = {}
            for fld in _GRID_TEMPLATE_FIELDS:
                if fld in rec.fields and rec.fields[fld] is not None:
                    bundle[f"{prefix}.{fld}"] = copy.deepcopy(rec.fields[fld])
            out[name] = bundle
        return out

    if ds == "spacer_grids.banks":
        gdb = SpacerGridDatabase.default()
        keys = requested if requested is not None else list(gdb.list_banks())
        for name in keys:
            gdb.get_bank(name)  # Validate key exists
            out[name] = {"spacer_grids.preset": name, "spacer_grids.items": []}
        return out

    if ds == "materials.fuel":
        mdb = MaterialDatabase.default()
        keys = requested if requested is not None else list(mdb.list_names(category="fuel"))
        for name in keys:
            mdb.get(name)
            out[name] = {"fuel.fuel_material": name}
        return out

    if ds == "materials.clad":
        mdb = MaterialDatabase.default()
        keys = requested if requested is not None else list(mdb.list_names(category="cladding"))
        for name in keys:
            mdb.get(name)
            out[name] = {"fuel.clad_material": name}
        return out

    if ds == "materials.rod_presets":
        mdb = MaterialDatabase.default()
        keys = requested if requested is not None else list(mdb.list_fuel_rod_presets())
        for name in keys:
            pr = mdb.get_fuel_rod_preset(name)
            out[name] = {
                "fuel.preset": name,
                "fuel.fuel_material": pr.fuel_material,
                "fuel.clad_material": pr.clad_material,
                "fuel.r_fuel": pr.r_fuel,
                "fuel.r_clad_inner": pr.r_clad_inner,
                "fuel.r_clad_outer": pr.r_clad_outer,
                "fuel.h_gap": pr.h_gap,
            }
        return out

    if ds == "assemblies":
        adb = AssemblyDatabase.default()
        keys = requested if requested is not None else list(adb.list_names())
        for name in keys:
            a = adb.get(name)
            out[name] = {
                "geometry.preset": name,
                "geometry.n_rods": a.n_rods,
                "geometry.pitch": a.pitch,
                "geometry.rod_diameter": a.rod_diameter,
                "geometry.height": a.height,
            }
        return out

    if ds == "kinetics":
        kdb = KineticsDatabase.default()
        keys = requested if requested is not None else list(kdb.list_delayed_presets())
        for name in keys:
            kdb.get_delayed_preset(name)
            out[name] = {"transient.kinetics.preset": name}
        return out

    raise ValueError(f"Unknown db_source: '{db_source}'.")


def _extract_reference_height(doc: Mapping[str, Any]) -> float:
    geom = doc.get("geometry")
    if isinstance(geom, Mapping):
        for candidate in (geom.get("height"), (geom.get("assembly") or {}).get("height") if isinstance(geom.get("assembly"), Mapping) else None):
            if candidate is None:
                continue
            if isinstance(candidate, (int, float)):
                return float(candidate)
            if isinstance(candidate, str):
                parts = candidate.strip().split()
                try:
                    val = float(parts[0])
                    if len(parts) > 1 and parts[1].lower() == "mm":
                        return val * 1e-3
                    if len(parts) > 1 and parts[1].lower() == "cm":
                        return val * 1e-2
                    return val
                except ValueError:
                    pass
    return 3.66


def _ensure_spacer_grid_items_expanded(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand `spacer_grids` (YAML preset or uniform `n_grids`) into explicit `items` list if empty."""
    sg = doc.setdefault("spacer_grids", {})
    if not isinstance(sg, dict):
        sg = {}
        doc["spacer_grids"] = sg
    items = sg.get("items")
    if isinstance(items, list) and len(items) > 0:
        return items

    height = _extract_reference_height(doc)
    preset = str(sg.get("preset", "none")).strip().lower()
    raw_n = sg.get("n_grids")
    n_grids = int(raw_n) if raw_n is not None else None
    loss_model = str(sg["loss_model"]) if sg.get("loss_model") is not None else None
    vane_pattern = str(sg["vane_pattern"]) if sg.get("vane_pattern") is not None else None
    k_loss = float(sg["k_loss"]) if sg.get("k_loss") is not None else None

    if preset != "none":
        bank = get_standard_spacer_grid_bank(
            preset,
            height=height,
            loss_model=loss_model,
            vane_pattern=vane_pattern,
            n_grids=n_grids,
            k_loss=k_loss,
        )
    elif n_grids and n_grids > 0:
        from pysubchannel.core.grids import build_uniform_grids

        bank = build_uniform_grids(
            height=height,
            n_grids=n_grids,
            template="uniform_mv_default",
            loss_model=loss_model or "direct",
            k_loss=k_loss if k_loss is not None else 0.9,
            vane_pattern=vane_pattern or "checkerboard_swirl",
        )
    else:
        return []
    expanded: list[dict[str, Any]] = []
    for g in bank:
        gd = asdict(g)
        cleaned: dict[str, Any] = {}
        for k, v in gd.items():
            if v is None:
                continue
            if k == "channel_type_factors":
                if v:
                    cleaned[k] = dict(v)
                continue
            if k == "grids_db_path":
                cleaned["grids_db"] = v
                continue
            if k in ("per_channel_values", "vane_pattern_custom"):
                cleaned[k] = list(v)
                continue
            cleaned[k] = v
        expanded.append(cleaned)
    sg["items"] = expanded
    return expanded


def _assign_dotted_with_wildcards(node: Any, parts: Sequence[str], value: Any, full_path: str) -> None:
    if len(parts) == 0:
        raise ValueError(f"Empty path segment in '{full_path}'.")
    head = parts[0]
    tail = parts[1:]

    if len(tail) == 0:
        if head == "*":
            if isinstance(node, dict):
                for k in list(node.keys()):
                    node[k] = copy.deepcopy(value)
            elif isinstance(node, list):
                for i in range(len(node)):
                    node[i] = copy.deepcopy(value)
            else:
                raise ValueError(f"Cannot apply wildcard '*' leaf in '{full_path}'.")
        elif isinstance(node, dict):
            node[head] = copy.deepcopy(value)
        elif isinstance(node, list):
            node[int(head)] = copy.deepcopy(value)
        else:
            raise ValueError(f"Cannot assign leaf '{head}' in '{full_path}'.")
        return

    # Intermediate traversal
    if head == "*":
        if isinstance(node, dict):
            for child in node.values():
                _assign_dotted_with_wildcards(child, tail, value, full_path)
        elif isinstance(node, list):
            for child in node:
                _assign_dotted_with_wildcards(child, tail, value, full_path)
        else:
            raise ValueError(f"Cannot expand wildcard '*' at '{full_path}'.")
        return

    if isinstance(node, list):
        sel_low = head.strip().lower()
        if sel_low.isdigit():
            idx = int(sel_low)
            if idx < 0 or idx >= len(node):
                raise IndexError(f"Index {idx} out of range for '{full_path}' (len={len(node)}).")
            _assign_dotted_with_wildcards(node[idx], tail, value, full_path)
            return
        # Match by spacer grid `grid_type` inside lists of dicts
        matched = False
        for item in node:
            if isinstance(item, dict) and str(item.get("grid_type", "")).strip().lower() == sel_low:
                _assign_dotted_with_wildcards(item, tail, value, full_path)
                matched = True
        if not matched:
            raise ValueError(f"Selector '{head}' matched no items in '{full_path}'.")
        return

    if isinstance(node, dict):
        if head not in node:
            node[head] = {}
        _assign_dotted_with_wildcards(node[head], tail, value, full_path)
        return

    raise ValueError(f"Cannot traverse '{head}' in '{full_path}'.")


def _format_value_with_unit(val: Any, unit: str | None) -> Any:
    if unit and isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"{float(val):.12g} {unit.strip()}"
    return copy.deepcopy(val)


def _normalize_spacer_grid_path(target: str) -> tuple[str, bool]:
    """Normalize shorthand `spacer_grids.<sel>.<field>` to `spacer_grids.items.<sel>.<field>`."""
    parts = [p.strip() for p in target.split(".") if p.strip()]
    if len(parts) == 3 and parts[0] == "spacer_grids":
        sel = parts[1].lower()
        if sel == "*" or sel.isdigit() or sel in _KNOWN_GRID_TYPES:
            return f"spacer_grids.items.{parts[1]}.{parts[2]}", True
    if len(parts) >= 4 and parts[0] == "spacer_grids" and parts[1] == "items":
        return target, True
    return target, False


def _resolve_dict_option_key(vspec: VariableSpec, raw_val: Any, opts: Mapping[str, Mapping[str, Any]]) -> str:
    keys = list(opts.keys())
    if not keys:
        raise ValueError(f"Linked variable '{vspec.name}' has no options.")
    if isinstance(raw_val, (int, np.integer)) and not isinstance(raw_val, bool):
        idx = int(raw_val)
        if idx < 0 or idx >= len(keys):
            raise ValueError(
                f"Integer index {idx} out of bounds for linked variable '{vspec.name}' (0..{len(keys) - 1})."
            )
        return keys[idx]
    if isinstance(raw_val, float) and raw_val.is_integer() and str(raw_val) not in opts:
        idx = int(raw_val)
        if 0 <= idx < len(keys):
            return keys[idx]
    key = str(raw_val)
    if key not in opts:
        raise ValueError(
            f"Unknown option '{key}' for linked variable '{vspec.name}'. Valid options: {keys}."
        )
    return key


def apply_variables_to_simulation_dict(
    base_doc: Mapping[str, Any],
    variables: Sequence[VariableSpec],
    values: Mapping[str, Any],
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Patch a unified `SimulationInput` dict with mixed/linked Dakota variable values."""
    doc: dict[str, Any] = copy.deepcopy(dict(base_doc))
    # Strip study blocks and example protection flag from candidate copies
    doc.pop("dakota", None)
    doc.pop("optimization", None)
    if isinstance(doc.get("case"), dict):
        doc["case"].pop("is_example", None)

    # Resolve top-level `preset:` inheritance so mutations patch concrete fields
    if "preset" in doc and doc["preset"] is not None and isinstance(doc["preset"], str):
        resolved_p = resolve_example_path(doc["preset"], base_dir=base_dir)
        if resolved_p is not None and resolved_p.is_file():
            inherited, _ = load_base_input_mapping(str(resolved_p))
            override = {k: v for k, v in doc.items() if k != "preset"}
            doc = deep_merge_input_dicts(inherited, override)
            doc.pop("dakota", None)
            doc.pop("optimization", None)
            if isinstance(doc.get("case"), dict):
                doc["case"].pop("is_example", None)

    var_by_name = {v.name: v for v in variables}
    numeric_env: dict[str, float] = {}
    for vn, rv in values.items():
        if isinstance(rv, (int, float, np.integer, np.floating)) and not isinstance(rv, bool):
            fv = float(rv)
            if math.isfinite(fv):
                numeric_env[vn] = fv

    def _set_target(raw_target: str, val: Any) -> None:
        norm_target, needs_grid_expand = _normalize_spacer_grid_path(raw_target)
        if needs_grid_expand:
            _ensure_spacer_grid_items_expanded(doc)
        parts = [p.strip() for p in norm_target.split(".") if p.strip()]
        _assign_dotted_with_wildcards(doc, parts, val, norm_target)

    # First pass: apply dict/linked variables so explicit continuous overrides can refine them
    for var_name, raw_val in values.items():
        vspec = var_by_name.get(var_name)
        if vspec is not None and vspec.var_type == "dict":
            opts = vspec.resolved_options()
            opt_key = _resolve_dict_option_key(vspec, raw_val, opts)
            bundle = opts[opt_key]
            for target_path, target_val in bundle.items():
                _set_target(target_path, target_val)

    # Second pass: apply continuous, stepped, list variables + direct dotted paths
    for var_name, raw_val in values.items():
        vspec = var_by_name.get(var_name)
        if vspec is not None and vspec.var_type == "dict":
            continue
        if vspec is not None:
            if isinstance(raw_val, (int, float, np.integer, np.floating)) and not isinstance(raw_val, bool):
                fv = float(raw_val)
                if not math.isfinite(fv):
                    raise ValueError(f"Non-finite value for variable '{var_name}': {raw_val}.")
                out_val: Any = (
                    _format_value_with_unit(fv, vspec.unit)
                    if vspec.unit
                    else (fv * vspec.scale)
                )
            else:
                out_val = raw_val
            _set_target(vspec.target, out_val)

            # Evaluate coupled derived targets
            if vspec.derived_targets and isinstance(raw_val, (int, float, np.integer, np.floating)) and not isinstance(raw_val, bool):
                local_env = dict(numeric_env)
                local_env["x"] = float(raw_val)
                for dt in vspec.derived_targets:
                    if dt.expression:
                        dval = evaluate_safe_expression(dt.expression, local_env)
                    else:
                        dval = float(raw_val) * dt.scale + dt.offset
                    dt_out = _format_value_with_unit(dval, dt.unit) if dt.unit else dval
                    _set_target(dt.target, dt_out)
        else:
            _set_target(var_name, raw_val)

    return doc


def patch_reference_yaml(
    reference_yaml: str,
    variables: Sequence[VariableSpec],
    values: Mapping[str, Any],
    *,
    base_dir: Path | None = None,
) -> tuple[dict[str, Any], SimulationInput]:
    """Patch a reference YAML text with variable values and validate as `SimulationInput`."""
    raw = yaml.safe_load(reference_yaml)
    if not isinstance(raw, Mapping):
        raise ValueError("Reference YAML must have a root mapping.")
    patched = apply_variables_to_simulation_dict(raw, variables, values, base_dir=base_dir)
    sim = SimulationInput.from_dict(patched, base_dir=base_dir)
    return patched, sim
