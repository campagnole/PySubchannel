"""Thematic catalog of self-contained YAML examples (`examples/`) and `is_example` protection.

In `v0.5.3`, the legacy presets in `src/pysubchannel/io/presets/` were
unified into `examples/` (organized into thematic subfolders). All example files
are human-readable, self-contained YAML and protected against direct overwrite
via the `case.is_example: true` flag (or the comment directive
`# pysubchannel-example: true` for database templates without a `case:` section)
and/or by residing inside `examples/`.
"""

from __future__ import annotations

import copy
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DB_TEMPLATES_DIR: Path = Path(__file__).resolve().parent.parent / "data" / "templates"

_EXAMPLE_COMMENT_RE = re.compile(
    r"^\s*#\s*@?pysubchannel-example\s*:\s*(true|yes|1)\s*$",
    re.IGNORECASE,
)
_EXAMPLE_COMMENT_ANY_RE = re.compile(
    r"^\s*#\s*@?pysubchannel-example\s*:\s*(?:true|false|yes|no|1|0)\s*$",
    re.IGNORECASE,
)
_HEADER_SCAN_LINES = 15

# Official thematic taxonomy of `examples/` (display order in GUI and CLI)
EXAMPLE_THEMES: tuple[tuple[str, str, str], ...] = (
    (
        "templates",
        "Starter Templates",
        "Minimal, heavily commented starter YAML inputs for rapid authoring",
    ),
    ("bundles", "PWR Bundles & Assemblies", "Didactic bundles and full 16x16 / 17x17 fuel assemblies"),
    (
        "grids_and_materials",
        "Grids & Materials",
        "Chun & Oh / In spacer grids (Karoutas 1995 AS), ATF materials, and YAML database templates",
    ),
    (
        "full_core",
        "Full Core & SMR",
        "Multi-scale cores (BEAVRS, mini-core, heterogeneous, and custom reactor)",
    ),
    (
        "transients",
        "Transients (Pre-CHF)",
        "LOFA, SCRAM + ANS-5.1 decay heat, 0D kinetics RIA, ramps, depressurization, and PSBT 7T",
    ),
    ("benchmarks_psbt", "PSBT Benchmarks", "OECD/NEA PSBT validation (Single Channel S1 and Bundle B5)"),
    (
        "optimization_dakota",
        "Optimization & Dakota",
        "Parametric studies and Dakota decks for spacer-grid optimization",
    ),
    (
        "multiphysics_coupling",
        "Multiphysics Coupling",
        "OpenMC/Serpent, preCICE 2/3/4-way, FMI 2.0 Co-Sim, and GCI uncertainty",
    ),
)

_THEME_META: dict[str, tuple[str, str]] = {k: (lbl, desc) for k, lbl, desc in EXAMPLE_THEMES}

# Canonical `geometry.preset` short identifiers defined in `io/schema.py`
_CANONICAL_CORE_PRESETS: dict[str, str] = {
    "minicore": "full_core/core_minicore_3x3_zooming.yaml",
    "heterogeneous_mixed": "full_core/core_heterogeneous_mixed.yaml",
    "custom_reactor": "full_core/core_custom_reactor_7x7.yaml",
}


@dataclass(frozen=True)
class DbTemplateInfo:
    """Metadata for a YAML template of a custom database (materials or spacer grids)."""

    name: str
    filename: str
    kind: str  # "materials_db" or "grids_db"
    description: str
    aliases: tuple[str, ...] = ()

    @property
    def path(self) -> Path:
        return DB_TEMPLATES_DIR / self.filename


@dataclass(frozen=True)
class ExampleEntry:
    """Metadata for an example YAML file in `examples/<theme>/`."""

    id: str  # e.g. "bundles/pwr_3x3"
    name: str  # file stem
    theme: str
    theme_label: str
    path: Path
    rel_path: str  # e.g. "examples/bundles/pwr_3x3.yaml"
    mode: str  # "bundle" | "core" | "psbt" | "materials_db" | "grids_db" | "optimization"
    kind: str  # "simulation" | "materials_db" | "grids_db" | "optimization"
    is_transient: bool
    description: str


_DB_TEMPLATES: tuple[DbTemplateInfo, ...] = (
    DbTemplateInfo(
        name="materials_db",
        filename="materials_custom_template.yaml",
        kind="materials_db",
        description=(
            "Custom solid-materials YAML database template (Fink/Maxwell-Eucken, "
            "polynomial, tabulated, and constant laws + fuel-rod presets)"
        ),
        aliases=("materials", "custom_materials"),
    ),
    DbTemplateInfo(
        name="grids_db",
        filename="spacer_grids_custom_template.yaml",
        kind="grids_db",
        description=(
            "Custom spacer-grids YAML database template (Chun & Oh 1998 / In et al. 2002 "
            "drag table, post-grid decay, and axial banks)"
        ),
        aliases=("grids", "spacer_grids", "custom_grids"),
    ),
)
_DB_TEMPLATES_BY_NAME: dict[str, DbTemplateInfo] = {t.name: t for t in _DB_TEMPLATES}
_DB_ALIAS_TO_CANONICAL: dict[str, str] = {}
for _t in _DB_TEMPLATES:
    _DB_ALIAS_TO_CANONICAL[_t.name.lower()] = _t.name
    for _al in _t.aliases:
        _DB_ALIAS_TO_CANONICAL[_al.lower()] = _t.name


def get_examples_root() -> Path:
    """Resolves the `examples/` root directory (env var, editable repo, cwd, or wheel)."""
    env_dir = os.environ.get("PYSUBCHANNEL_EXAMPLES_DIR", "").strip()
    if env_dir:
        p = Path(env_dir).expanduser().resolve()
        if p.is_dir():
            return p

    repo_cand = (Path(__file__).resolve().parents[3] / "examples").resolve()
    if repo_cand.is_dir():
        return repo_cand

    cwd_cand = (Path.cwd() / "examples").resolve()
    if cwd_cand.is_dir():
        return cwd_cand

    # Fallback for shared-data installed via wheel (sys.prefix/share/pysubchannel/examples)
    import sys

    wheel_cand = (Path(sys.prefix) / "share" / "pysubchannel" / "examples").resolve()
    if wheel_cand.is_dir():
        return wheel_cand

    return repo_cand


def _inspect_example_yaml(path: Path, theme: str) -> ExampleEntry:
    text = path.read_text(encoding="utf-8")
    raw: Any = None
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError:
        raw = None

    desc = ""
    mode = "bundle"
    kind = "simulation"
    is_transient = False

    if isinstance(raw, Mapping):
        case_d = raw.get("case")
        if isinstance(case_d, Mapping) and case_d.get("description"):
            desc = str(case_d["description"]).strip()

        if "geometry" not in raw:
            if "materials" in raw or "fuel_rod_presets" in raw:
                mode = "materials_db"
                kind = "materials_db"
                if not desc:
                    desc = "Custom solid-materials YAML database template."
            elif any(k in raw for k in ("drag_coefficients", "grid_templates", "grid_banks")):
                mode = "grids_db"
                kind = "grids_db"
                if not desc:
                    desc = "Custom spacer-grids YAML database template."
            elif "variables" in raw and ("responses" in raw or "objectives" in raw):
                mode = "optimization"
                kind = "optimization"
                if not desc:
                    desc = "Parametric optimization / Dakota study specification."
            elif "full_core_preset" in raw:
                mode = "core"
        else:
            geom_d = raw.get("geometry")
            if isinstance(geom_d, Mapping):
                gtype = str(geom_d.get("type", "bundle")).strip().lower()
                if gtype in ("bundle", "core", "psbt"):
                    mode = gtype
            tr_d = raw.get("transient")
            if isinstance(tr_d, Mapping) and bool(tr_d.get("enabled", False)):
                is_transient = True

    if not desc:
        desc = f"Example file at examples/{theme}/{path.name}."

    theme_label = _THEME_META.get(theme, (theme.replace("_", " ").title(), ""))[0]
    return ExampleEntry(
        id=f"{theme}/{path.stem}",
        name=path.stem,
        theme=theme,
        theme_label=theme_label,
        path=path.resolve(),
        rel_path=f"examples/{theme}/{path.name}",
        mode=mode,
        kind=kind,
        is_transient=is_transient,
        description=desc,
    )


def list_examples(*, theme: str | None = None) -> list[ExampleEntry]:
    """Lists all example YAML files in `examples/<theme>/`."""
    root = get_examples_root()
    if not root.is_dir():
        return []

    theme_order = [t[0] for t in EXAMPLE_THEMES]
    discovered: list[str] = []
    if theme is not None:
        discovered = [theme]
    else:
        for t in theme_order:
            if (root / t).is_dir():
                discovered.append(t)
        for child in sorted(root.iterdir()):
            if (
                child.is_dir()
                and child.name not in discovered
                and child.name != "scripts"
                and not child.name.startswith(".")
            ):
                discovered.append(child.name)

    entries: list[ExampleEntry] = []
    for tname in discovered:
        tdir = root / tname
        if not tdir.is_dir():
            continue
        for ypath in sorted(tdir.glob("*.yaml")):
            entries.append(_inspect_example_yaml(ypath, tname))
    return entries


def list_examples_by_theme() -> list[dict[str, Any]]:
    """Returns catalog grouped by theme (ready for JSON serialization in GUI/CLI)."""
    all_entries = list_examples()
    by_theme: dict[str, list[ExampleEntry]] = {}
    for entry in all_entries:
        by_theme.setdefault(entry.theme, []).append(entry)

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tkey, tlabel, tdesc in EXAMPLE_THEMES:
        items = by_theme.get(tkey, [])
        if not items:
            continue
        seen.add(tkey)
        out.append(
            {
                "theme": tkey,
                "label": tlabel,
                "description": tdesc,
                "items": [
                    {
                        "id": e.id,
                        "name": e.name,
                        "theme": e.theme,
                        "theme_label": e.theme_label,
                        "path": str(e.path),
                        "rel_path": e.rel_path,
                        "mode": e.mode,
                        "kind": e.kind,
                        "is_transient": e.is_transient,
                        "description": e.description,
                    }
                    for e in items
                ],
            }
        )

    for tkey, items in sorted(by_theme.items()):
        if tkey in seen:
            continue
        out.append(
            {
                "theme": tkey,
                "label": tkey.replace("_", " ").title(),
                "description": "",
                "items": [
                    {
                        "id": e.id,
                        "name": e.name,
                        "theme": e.theme,
                        "theme_label": e.theme_label,
                        "path": str(e.path),
                        "rel_path": e.rel_path,
                        "mode": e.mode,
                        "kind": e.kind,
                        "is_transient": e.is_transient,
                        "description": e.description,
                    }
                    for e in items
                ],
            }
        )
    return out


def list_db_templates() -> dict[str, DbTemplateInfo]:
    """Returns custom database YAML templates (`materials_db`, `grids_db`)."""
    return dict(_DB_TEMPLATES_BY_NAME)


def resolve_db_template_path(name: str) -> Path | None:
    """Resolves a custom YAML database template name or alias."""
    key = name.strip().lower()
    if not key:
        return None
    canonical = _DB_ALIAS_TO_CANONICAL.get(key)
    if canonical is None:
        return None
    path = _DB_TEMPLATES_BY_NAME[canonical].path
    return path if path.is_file() else None


def read_db_template_text(name: str) -> tuple[str, Path]:
    """Reads the commented YAML text of a database template (`materials_db` or `grids_db`)."""
    path = resolve_db_template_path(name)
    if path is None or not path.is_file():
        raise FileNotFoundError(f"Database template not found: {name!r}")
    return path.read_text(encoding="utf-8"), path


def resolve_example_path(
    name_or_path: str,
    *,
    base_dir: Path | None = None,
    expected_mode: str | None = None,
) -> Path | None:
    """Resolve a `.yaml` path, thematic ID (`bundles/pwr_3x3`), or exact example stem."""
    key = name_or_path.strip()
    if not key:
        return None

    # 1. Direct path (relative to `base_dir` or absolute)
    cand = Path(key)
    if not cand.is_absolute() and base_dir is not None:
        rel_cand = (base_dir / cand).resolve()
        if rel_cand.is_file():
            return rel_cand
    if cand.is_file():
        return cand.resolve()

    root = get_examples_root()
    norm = key.replace("\\", "/").lstrip("./")
    if norm.startswith("examples/"):
        norm = norm.removeprefix("examples/")

    # 2. Direct thematic ID inside `examples/` (with or without `.yaml`)
    for rel in (norm, f"{norm}.yaml" if not norm.lower().endswith((".yaml", ".yml")) else norm):
        ecand = (root / rel).resolve()
        if ecand.is_file() and root.resolve() in ecand.parents:
            return ecand

    # 2b. Canonical `geometry.preset` identifiers
    if key.lower() == "beavrs_17x17":
        disambig = (
            "bundles/beavrs_17x17.yaml"
            if expected_mode == "bundle"
            else "full_core/core_beavrs_quarter_zooming.yaml"
        )
        dcand = (root / disambig).resolve()
        if dcand.is_file():
            return dcand
    core_rel = _CANONICAL_CORE_PRESETS.get(key.lower())
    if core_rel is not None:
        ccand = (root / core_rel).resolve()
        if ccand.is_file():
            return ccand

    # 3. Exact stem in any thematic subfolder of `examples/`
    low_stem = Path(norm).stem.lower()
    if expected_mode is not None:
        for entry in list_examples():
            if (entry.name.lower() == low_stem or entry.id.lower() == norm.lower()) and entry.mode == expected_mode:
                return entry.path
    for entry in list_examples():
        if entry.name.lower() == low_stem or entry.id.lower() == norm.lower():
            return entry.path
    return None


def read_example_text(
    name_or_path: str,
    *,
    base_dir: Path | None = None,
) -> tuple[str, Path]:
    """Reads the commented YAML content of an example file or specified path."""
    path = resolve_example_path(name_or_path, base_dir=base_dir)
    if path is None or not path.is_file():
        raise FileNotFoundError(f"Example not found: {name_or_path!r}")
    return path.read_text(encoding="utf-8"), path


def list_example_choices_with_files() -> dict[str, str]:
    """Returns `{thematic_id: description [file: examples/...]}` for 'banana' messages and CLI."""
    return {
        e.id: f"{e.description} [file: {e.rel_path}]"
        for e in list_examples()
        if e.kind == "simulation"
    }


def list_template_names_map() -> dict[str, str]:
    """Returns `{template_name: description}` map compatible with `pysubchannel init`."""
    out: dict[str, str] = {}
    for e in list_examples():
        if e.kind == "simulation":
            out[e.id] = f"{e.description} [{e.rel_path}]"
    for t in _DB_TEMPLATES:
        alias_part = f" (aliases: {', '.join(t.aliases)})" if t.aliases else ""
        out[t.name] = f"{t.description}{alias_part} [data/templates/{t.filename}]"
    return out


# ==================== EXAMPLE OVERWRITE PROTECTION ====================


def is_path_inside_examples(path: Path | None) -> bool:
    """Returns `True` if `path` is located inside the official `examples/` directory."""
    if path is None:
        return False
    try:
        resolved = path.resolve()
        root = get_examples_root().resolve()
        return resolved == root or root in resolved.parents
    except OSError:
        return False


def is_example_file(yaml_text: str, path: Path | None = None) -> bool:
    """Determines whether a file is an example protected against direct overwrite.

    Returns `True` if any of the following conditions hold:
      1. `path` is inside the official `examples/` directory.
      2. The first 15 lines contain `# pysubchannel-example: true` (useful for database templates).
      3. The YAML document defines `case.is_example: true`.
    """
    if is_path_inside_examples(path):
        return True

    if yaml_text:
        lines = yaml_text.splitlines()[:_HEADER_SCAN_LINES]
        if any(_EXAMPLE_COMMENT_RE.match(ln) for ln in lines):
            return True
        try:
            raw = yaml.safe_load(yaml_text)
        except yaml.YAMLError:
            return False
        if isinstance(raw, Mapping):
            case_d = raw.get("case")
            if isinstance(case_d, Mapping) and bool(case_d.get("is_example", False)):
                return True
    return False


def strip_example_flag_from_yaml(
    yaml_text: str,
    *,
    keep_as_example: bool = False,
) -> str:
    """Removes or sets the `is_example` protection flag while preserving comments and layout."""
    lines = yaml_text.splitlines(keepends=True)
    had_trailing_nl = yaml_text.endswith("\n")

    if not keep_as_example:
        out_lines: list[str] = []
        in_case_block = False
        case_indent = -1
        for line in lines:
            stripped = line.strip()
            if _EXAMPLE_COMMENT_ANY_RE.match(stripped):
                continue
            indent = len(line) - len(line.lstrip(" "))
            if re.match(r"^case\s*:\s*(#.*)?$", line):
                in_case_block = True
                case_indent = indent
                out_lines.append(line)
                continue
            if in_case_block:
                if stripped and not stripped.startswith("#") and indent <= case_indent:
                    in_case_block = False
                elif re.match(r"^\s+is_example\s*:", line):
                    continue
            out_lines.append(line)
        result = "".join(out_lines)
        if had_trailing_nl and result and not result.endswith("\n"):
            result += "\n"
        return result

    # keep_as_example=True: ensure explicit protection in header
    try:
        raw = yaml.safe_load(yaml_text)
    except yaml.YAMLError:
        raw = None

    has_case_section = isinstance(raw, Mapping) and isinstance(raw.get("case"), Mapping)
    if has_case_section:
        if any(re.match(r"^\s+is_example\s*:", ln) for ln in lines):
            out_lines = [
                re.sub(r"(^\s+is_example\s*:\s*).*$", r"\1true", ln.rstrip("\r\n")) + ("\n" if ln.endswith("\n") else "")
                for ln in lines
            ]
            return "".join(out_lines)
        out_lines = []
        inserted = False
        for ln in lines:
            out_lines.append(ln)
            if not inserted and re.match(r"^case\s*:\s*(#.*)?$", ln):
                out_lines.append("  is_example: true\n")
                inserted = True
        return "".join(out_lines)

    # File without `case:` section (e.g., database template): add comment directive at top
    if any(_EXAMPLE_COMMENT_RE.match(ln.strip()) for ln in lines[:_HEADER_SCAN_LINES]):
        return yaml_text
    cleaned = [ln for ln in lines if not _EXAMPLE_COMMENT_ANY_RE.match(ln.strip())]
    return "# pysubchannel-example: true\n" + "".join(cleaned)


# ==================== OPTIONAL BASE FILE INHERITANCE (`preset:`) ====================


def deep_merge_input_dicts(
    base: Mapping[str, Any],
    override: Mapping[str, Any],
) -> dict[str, Any]:
    """Recursively merges a base YAML file with user overrides."""
    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for k, v in override.items():
        if k == "preset":
            continue
        if isinstance(v, Mapping) and isinstance(merged.get(k), Mapping):
            sub = deep_merge_input_dicts(merged[k], v)
            if k == "operating":
                if "total_power" in v and "q_rod_avg" not in v:
                    sub.pop("q_rod_avg", None)
                elif "q_rod_avg" in v and "total_power" not in v:
                    sub.pop("total_power", None)
                if "total_mass_flow" in v and "mass_flux" not in v:
                    sub.pop("mass_flux", None)
                elif "mass_flux" in v and "total_mass_flow" not in v:
                    sub.pop("total_mass_flow", None)
            elif k == "spacer_grids":
                if "preset" in v and "items" not in v:
                    sub.pop("items", None)
                elif "items" in v and "preset" not in v:
                    sub.pop("preset", None)
            elif k == "geometry":
                if (
                    "guide_tube_arrangement" in v
                    and str(v["guide_tube_arrangement"]).strip().lower() != "custom"
                ):
                    if "guide_tube_positions" not in v:
                        sub.pop("guide_tube_positions", None)
            # Do not automatically inherit is_example flag from base file when customizing a case
            if k == "case" and "is_example" not in v:
                sub.pop("is_example", None)
            merged[k] = sub
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def load_base_input_mapping(
    name_or_path: str,
    *,
    base_dir: Path | None = None,
    _seen: frozenset[Path] = frozenset(),
) -> tuple[dict[str, Any], Path]:
    """Recursively loads and resolves (cycle-free) the YAML dict of a base file or example."""
    text, path = read_example_text(name_or_path, base_dir=base_dir)
    resolved = path.resolve()
    if resolved in _seen:
        raise ValueError(f"Circular reference detected among YAML files involving '{resolved}'.")
    raw = yaml.safe_load(text)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Invalid base file '{resolved}': expected a YAML mapping.")

    data = dict(raw)
    if "preset" in data and data["preset"] is not None:
        parent_ref = str(data["preset"])
        parent_data, _ = load_base_input_mapping(
            parent_ref,
            base_dir=resolved.parent,
            _seen=_seen | {resolved},
        )
        data = deep_merge_input_dicts(parent_data, data)
    return data, resolved
