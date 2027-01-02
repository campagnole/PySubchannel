"""Declarative input schema registry and OpenFOAM-style 'banana' diagnostic engine.

Provides:
  - ``FieldSpec`` and ``INPUT_SCHEMA``: single source of truth for all sections,
    variables, valid options, SI/accepted units, physical bounds, and examples.
  - ``load_yaml_with_lines``: safe YAML loader with exact line-number tracking
    for every key/item and duplicate-key detection.
  - ``InputIssue`` and ``InputValidationError``: consistent formatting using the
    *"Oops! That's not right — we expected something like this:"* pattern,
    including ``banana`` / ``?`` / ``help`` lookup, typo suggestions, and a
    minimal runnable block.
  - ``describe_schema``: direct schema lookup (CLI ``pysubchannel schema``).
"""

from __future__ import annotations

import difflib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from pysubchannel.closures import ModelRegistry
from pysubchannel.io.examples_catalog import list_example_choices_with_files
from pysubchannel.io.units import QUANTITIES

# Tokens that explicitly trigger the OpenFOAM-style "banana" helper
BANANA_TOKENS: frozenset[str] = frozenset(
    {"banana", "?", "help", "ajuda", "options", "opcoes", "opções"}
)


def is_banana_token(value: Any) -> bool:
    """Return True if ``value`` is a 'banana' lookup keyword (OpenFOAM style)."""
    return isinstance(value, str) and value.strip().lower() in BANANA_TOKENS


@dataclass(frozen=True)
class FieldSpec:
    """Descriptive metadata for a field or section of the single input file."""

    name: str
    kind: str  # "section", "enum", "float", "int", "bool", "string", "path", "list", "matrix", "coord_list", "coord_map"
    summary: str
    example: str
    choices: dict[str, str] | None = None
    quantity: str | None = None
    unit_si: str | None = None
    min_val: float | None = None
    max_val: float | None = None
    exclusive_min: bool = False
    exclusive_max: bool = False
    typical_range: str | None = None
    default: Any = None
    required_hint: str | None = None
    structure_hint: str | None = None
    children: dict[str, FieldSpec] | None = None
    model_category: str | None = None


def get_field_choices(spec: FieldSpec) -> dict[str, str] | None:
    """Return valid enum choices for ``spec``, querying dynamic registries when linked."""
    if spec.model_category == "__coupling_adapter__":
        from pysubchannel.coupling.registry import CouplingRegistry

        out: dict[str, str] = {"none": "Disabled (standalone thermal-hydraulic run)."}
        out.update(CouplingRegistry.get_choices())
        return out
    if spec.model_category is not None:
        return ModelRegistry.get_choices(spec.model_category)
    return spec.choices


@dataclass(frozen=True)
class InputIssue:
    """A structured problem detected while loading or validating the input file."""

    path: str
    received: Any
    reason: str
    summary: str
    expected_lines: tuple[str, ...]
    example: str | None = None
    line: int | None = None
    suggestion: str | None = None
    is_missing: bool = False
    is_banana: bool = False


class InputValidationError(ValueError):
    """Validation error with detailed OpenFOAM 'banana'-style diagnostics."""

    def __init__(
        self,
        issues: Sequence[InputIssue],
        *,
        source_name: str | Path | None = None,
        minimal_hint: str | None = None,
        mode_hint: str | None = None,
    ) -> None:
        self.issues: tuple[InputIssue, ...] = tuple(issues)
        self.source_name: str | None = None if source_name is None else str(source_name)
        self.minimal_hint: str | None = minimal_hint
        self.mode_hint: str | None = mode_hint
        super().__init__(
            format_validation_error(
                self.issues,
                source_name=self.source_name,
                minimal_hint=self.minimal_hint,
                mode_hint=self.mode_hint,
            )
        )


def _format_value_repr(val: Any) -> str:
    if val is None:
        return "null (empty)"
    if isinstance(val, str):
        return f"{val!r}"
    if isinstance(val, (dict, list)):
        if len(val) > 6:
            return f"<{type(val).__name__} with {len(val)} items>"
        return repr(val)
    return repr(val)


def format_field_expectation(spec: FieldSpec) -> tuple[str, ...]:
    """Generate human-readable lines describing what is expected for ``spec``."""
    lines: list[str] = []

    choices = get_field_choices(spec)
    if spec.kind == "enum" and choices:
        max_k = max((len(k) for k in choices), default=10)
        for opt, desc in choices.items():
            default_tag = (
                " [default]"
                if isinstance(spec.default, str) and spec.default.lower() == opt.lower()
                else ""
            )
            lines.append(f"  • {opt:<{max_k}} — {desc}{default_tag}")
        return tuple(lines)

    if spec.kind == "section" and spec.children:
        max_k = max((len(k) for k in spec.children), default=12)
        for cname, cspec in spec.children.items():
            tag = _compact_type_tag(cspec)
            lines.append(f"  • {cname:<{max_k}} — {cspec.summary} [{tag}]")
        return tuple(lines)

    if spec.kind in ("float", "int"):
        kind_label = "Integer (int)" if spec.kind == "int" else "Real number (float)"
        bounds: list[str] = []
        if spec.min_val is not None:
            op = ">" if spec.exclusive_min else ">="
            bounds.append(f"{op} {_fmt_num(spec.min_val)}")
        if spec.max_val is not None:
            op = "<" if spec.exclusive_max else "<="
            bounds.append(f"{op} {_fmt_num(spec.max_val)}")
        bound_str = f" ({', '.join(bounds)})" if bounds else ""

        unit_part = ""
        if spec.quantity and spec.quantity in QUANTITIES:
            qspec = QUANTITIES[spec.quantity]
            units_str = ", ".join(qspec.display_units)
            unit_part = f" in {qspec.unit_si} (SI) — or with explicit unit: {units_str}"
        elif spec.unit_si:
            unit_part = f" in {spec.unit_si}"

        lines.append(f"  • {kind_label}{bound_str}{unit_part}")
        if spec.typical_range:
            lines.append(f"  • Typical range: {spec.typical_range}")
        if spec.default is not None:
            lines.append(f"  • Default if omitted: {spec.default}")
        return tuple(lines)

    if spec.kind == "bool":
        def_str = f" (default: {str(spec.default).lower()})" if spec.default is not None else ""
        lines.append(f"  • YAML boolean: true or false{def_str}")
        return tuple(lines)

    if spec.kind in ("string", "path"):
        kind_label = "File/directory path (string)" if spec.kind == "path" else "Text (string)"
        def_str = f" (default: {spec.default!r})" if spec.default is not None else ""
        lines.append(f"  • {kind_label}{def_str}")
        if spec.structure_hint:
            lines.append(f"  • {spec.structure_hint}")
        return tuple(lines)

    # Composite structures: list, matrix, coord_list, coord_map
    if spec.structure_hint:
        lines.append(f"  • {spec.structure_hint}")
    else:
        lines.append(f"  • Expected structure of type '{spec.kind}'.")
    if spec.children:
        lines.append("  • Accepted fields in each item:")
        max_k = max((len(k) for k in spec.children), default=12)
        for cname, cspec in spec.children.items():
            tag = _compact_type_tag(cspec)
            lines.append(f"      - {cname:<{max_k}} — {cspec.summary} [{tag}]")
    return tuple(lines)


def _fmt_num(v: float) -> str:
    if float(v).is_integer() and abs(v) < 1e6:
        return str(int(v))
    return f"{v:g}"


def _compact_type_tag(spec: FieldSpec) -> str:
    choices = get_field_choices(spec)
    if spec.kind == "enum" and choices:
        opts = " | ".join(choices.keys())
        return opts
    if spec.kind in ("float", "int"):
        unit = f" {spec.unit_si}" if spec.unit_si else ""
        req = ", required" if spec.required_hint == "always" else ""
        return f"{spec.kind}{unit}{req}"
    if spec.kind == "bool":
        if spec.default is not None:
            return f"bool, default: {str(spec.default).lower()}"
        return "bool"
    if spec.kind == "section":
        return "YAML section"
    return spec.kind


def format_validation_error(
    issues: Sequence[InputIssue],
    *,
    source_name: str | None = None,
    minimal_hint: str | None = None,
    mode_hint: str | None = None,
) -> str:
    """Format all inconsistencies in the friendly 'Oops! That's not right' style."""
    src_part = f" in file '{source_name}'" if source_name else ""
    n = len(issues)
    plural = "issue found" if n == 1 else "issues found"
    bar = "=" * 76
    out: list[str] = [
        bar,
        f"Oops! That's not right{src_part} ({n} {plural}):",
        bar,
    ]

    for idx, issue in enumerate(issues, start=1):
        loc = f"`{issue.path}`" if issue.path else "file root"
        line_tag = f" (line {issue.line})" if issue.line is not None else ""
        banana_tag = '  ["banana" mode]' if issue.is_banana else ""
        out.append("")
        if issue.is_missing:
            out.append(
                f"[{idx}] Oops! That's not right — missing {loc}{line_tag}:{banana_tag}"
            )
        else:
            out.append(
                f"[{idx}] Oops! That's not right at {loc}{line_tag}:{banana_tag}"
            )
            out.append(f"    Received : {_format_value_repr(issue.received)}")
        if issue.reason:
            out.append(f"    Reason   : {issue.reason}")
        if issue.summary:
            out.append(f"    What it is: {issue.summary}")
        if issue.suggestion:
            out.append(f"    Suggestion: {issue.suggestion}")
        out.append("    We expected something like this:")
        for line in issue.expected_lines:
            out.append(f"    {line}")
        if issue.example:
            ex_lines = issue.example.splitlines()
            if len(ex_lines) == 1:
                out.append(f"    Example  : {ex_lines[0]}")
            else:
                out.append("    Example  :")
                for el in ex_lines:
                    out.append(f"      {el}")

    if minimal_hint:
        mode_lbl = f" (`{mode_hint}` mode)" if mode_hint else ""
        out.append("")
        out.append("-" * 76)
        out.append(f"Minimum required to run{mode_lbl}:")
        out.append("-" * 76)
        out.append(minimal_hint.rstrip())

    out.append("")
    out.append(
        'Tip: set `banana` (or `?`) on any variable or section and run '
        '`pysubchannel validate <file.yaml>` to list all accepted options.'
    )
    return "\n".join(out)


def suggest_closest(received: str, valid_keys: Sequence[str]) -> str | None:
    """Return a 'Did you mean `...`?' suggestion if a close match exists."""
    if not received or is_banana_token(received):
        return None
    matches = difflib.get_close_matches(received.strip().lower(), list(valid_keys), n=2, cutoff=0.55)
    if not matches:
        return None
    if len(matches) == 1:
        return f"Did you mean `{matches[0]}`?"
    return f"Did you mean `{matches[0]}` or `{matches[1]}`?"


# ==================== YAML LOADER WITH LINE TRACKING ====================


def _collect_node_lines(
    node: yaml.Node,
    prefix: str,
    line_map: dict[str, int],
    duplicates: list[tuple[str, int, int]],
) -> None:
    """Walk the PyYAML AST recording 1-based line numbers and duplicate keys."""
    if isinstance(node, yaml.MappingNode):
        seen_keys: dict[str, int] = {}
        for k_node, v_node in node.value:
            key_str = str(k_node.value)
            child_path = f"{prefix}.{key_str}" if prefix else key_str
            line_no = k_node.start_mark.line + 1
            if key_str in seen_keys:
                duplicates.append((child_path, seen_keys[key_str], line_no))
            else:
                seen_keys[key_str] = line_no
            line_map[child_path] = line_no
            _collect_node_lines(v_node, child_path, line_map, duplicates)
    elif isinstance(node, yaml.SequenceNode):
        for idx, item_node in enumerate(node.value):
            item_path = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
            line_map[item_path] = item_node.start_mark.line + 1
            _collect_node_lines(item_node, item_path, line_map, duplicates)


def load_yaml_with_lines(
    text: str,
    *,
    source_name: str | Path | None = None,
) -> tuple[Any, dict[str, int]]:
    """Load YAML with line-number tracking and duplicate-key detection."""
    try:
        root_node = yaml.compose(text, Loader=yaml.SafeLoader)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        line_no = int(mark.line) + 1 if mark is not None else None
        problem = str(getattr(exc, "problem", exc))
        issue = InputIssue(
            path="",
            received="<YAML syntax error>",
            reason=f"Could not parse YAML: {problem}.",
            summary="Declarative YAML input file (space indentation, key: value).",
            expected_lines=(
                "  • Valid YAML syntax: use spaces (not TABs) and `key: value` with a space after `:`.",
                "  • Quote strings containing special characters.",
            ),
            example=minimal_yaml_snippet("bundle"),
            line=line_no,
        )
        raise InputValidationError([issue], source_name=source_name) from exc

    if root_node is None:
        return None, {}

    line_map: dict[str, int] = {"": root_node.start_mark.line + 1}
    duplicates: list[tuple[str, int, int]] = []
    _collect_node_lines(root_node, "", line_map, duplicates)

    if duplicates:
        issues: list[InputIssue] = []
        for dup_path, first_line, second_line in duplicates:
            issues.append(
                InputIssue(
                    path=dup_path,
                    received=f"duplicate key (lines {first_line} and {second_line})",
                    reason=f"Key `{dup_path}` was declared more than once (first on line {first_line}).",
                    summary="Each key must appear only once within the same YAML section.",
                    expected_lines=(
                        "  • Remove the duplicate and keep only one definition for this variable.",
                    ),
                    line=second_line,
                )
            )
        raise InputValidationError(issues, source_name=source_name)

    data = yaml.safe_load(text)
    return data, line_map


# ==================== CANONICAL SCHEMA REGISTRY (SINGLE SOURCE) ====================


CASE_FIELDS: dict[str, FieldSpec] = {
    "name": FieldSpec(
        name="name",
        kind="string",
        summary="Short identifier name for the simulation case (used in logs and output file prefixes).",
        default="pysubchannel_case",
        example="name: pwr_3x3_tutorial",
    ),
    "description": FieldSpec(
        name="description",
        kind="string",
        summary="Free-text description documenting the objective of the simulation.",
        default="",
        example='description: "Steady-state two-phase analysis with mixing-vane grid"',
    ),
    "schema_version": FieldSpec(
        name="schema_version",
        kind="int",
        summary="Format version of the PySubchannel input file.",
        min_val=1,
        max_val=1,
        default=1,
        example="schema_version: 1",
    ),
    "is_example": FieldSpec(
        name="is_example",
        kind="bool",
        summary=(
            "Protects the file against direct overwrite in the GUI (Save redirects to Save As). "
            "Can also be used on custom user example files in any directory."
        ),
        default=False,
        example="is_example: true",
    ),
}

INITIAL_CONDITION_FIELDS: dict[str, FieldSpec] = {
    "enabled": FieldSpec(
        name="enabled",
        kind="bool",
        summary="Enables using a saved result (`*_RES` or `checkpoint.npz`) as the initial condition.",
        default=True,
        example="enabled: true",
    ),
    "source": FieldSpec(
        name="source",
        kind="path",
        summary=(
            "Path to a `<NAME>_RES/` results folder or directly to a `checkpoint.npz` "
            "file generated by PySubchannel."
        ),
        structure_hint="Path relative to the YAML file or absolute (e.g., ./base_case_RES or ./checkpoint.npz).",
        example="source: ./base_case_RES",
    ),
    "allow_axial_interpolation": FieldSpec(
        name="allow_axial_interpolation",
        kind="bool",
        summary=(
            "Allows axial interpolation of fields in normalized coordinate ξ ∈ [0, 1] when "
            "`n_z` or `z_nodes` differ from the source checkpoint (requires matching `n_ch` and `n_gap`)."
        ),
        default=True,
        example="allow_axial_interpolation: true",
    ),
    "reset_time": FieldSpec(
        name="reset_time",
        kind="bool",
        summary=(
            "If `true`, resets `t = t_start` (and equilibrium kinetics/decay heat) when starting from a "
            "transient checkpoint. If `false`, continues from the time saved in the checkpoint."
        ),
        default=False,
        example="reset_time: false",
    ),
}

SPACER_GRID_ITEM_FIELDS: dict[str, FieldSpec] = {
    "z_center": FieldSpec(
        name="z_center",
        kind="float",
        summary="Axial elevation of the spacer grid center from the inlet (z = 0).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        typical_range="0 to height (e.g., 1.83 m)",
        example="z_center: 1.83 m   # or use z_bottom",
    ),
    "z_bottom": FieldSpec(
        name="z_bottom",
        kind="float",
        summary="Alternative to `z_center`: axial elevation of the bottom face of the spacer grid.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        example="z_bottom: 1.81 m",
    ),
    "strap_height": FieldSpec(
        name="strap_height",
        kind="float",
        summary="Axial height of the spacer grid strap.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        typical_range="25 to 45 mm (0.025 to 0.045 m)",
        default=0.040,
        example="strap_height: 40 mm   # or 0.040",
    ),
    "grid_type": FieldSpec(
        name="grid_type",
        kind="enum",
        summary="Constructive category of the spacer grid.",
        choices={
            "mv": "Structural grid with mixing vanes (Mixing Vane)",
            "nmv": "Structural grid without mixing vanes (Non-Mixing Vane)",
            "ifm": "Intermediate flow mixing grid (Intermediate Flow Mixer)",
            "simple": "Simple support grid (e.g., PSBT B5)",
            "support": "End support grid",
        },
        default="mv",
        example="grid_type: mv",
    ),
    "loss_model": FieldSpec(
        name="loss_model",
        kind="enum",
        summary="Physical model for the local spacer-grid form loss coefficient K (resolved via ModelRegistry).",
        model_category="spacer_grid_loss",
        default="direct",
        example="loss_model: chun_oh_in",
    ),
    "k_loss": FieldSpec(
        name="k_loss",
        kind="float",
        summary=(
            "Dimensionless spacer-grid loss coefficient (REQUIRED when `loss_model: direct` "
            "and not supplied by a template)."
        ),
        min_val=0.0,
        typical_range="0.4 to 1.3",
        default=None,
        example="k_loss: 1.05",
    ),
    "blockage_ratio": FieldSpec(
        name="blockage_ratio",
        kind="float",
        summary="Frontal blockage ratio ε = A_grid / A_channel (used in Rehme and YHL HTC).",
        min_val=0.0,
        max_val=0.9,
        exclusive_max=True,
        typical_range="0.14 to 0.30",
        default=0.22,
        example="blockage_ratio: 0.25",
    ),
    "eps_strap": FieldSpec(
        name="eps_strap",
        kind="float",
        summary="Partial blockage due to grid straps (for `detailed_geometric`).",
        min_val=0.0,
        max_val=0.6,
        default=0.14,
        example="eps_strap: 0.14",
    ),
    "eps_spring": FieldSpec(
        name="eps_spring",
        kind="float",
        summary="Partial blockage due to springs and dimples (for `detailed_geometric`).",
        min_val=0.0,
        max_val=0.3,
        default=0.05,
        example="eps_spring: 0.05",
    ),
    "eps_vane": FieldSpec(
        name="eps_vane",
        kind="float",
        summary="Projected blockage of mixing vanes (for `detailed_geometric`, `chun_oh_in`, and YHL).",
        min_val=0.0,
        max_val=0.6,
        default=0.06,
        example="eps_vane: 0.06",
    ),
    "cd_strap": FieldSpec(
        name="cd_strap",
        kind="float",
        summary="Form drag coefficient of the grid straps.",
        min_val=0.0,
        default=2.75,
        example="cd_strap: 2.75",
    ),
    "cd_spring": FieldSpec(
        name="cd_spring",
        kind="float",
        summary="Drag coefficient of the grid springs and dimples.",
        min_val=0.0,
        default=1.40,
        example="cd_spring: 1.40",
    ),
    "cd_vane": FieldSpec(
        name="cd_vane",
        kind="float",
        summary="Drag coefficient of the mixing vanes.",
        min_val=0.0,
        default=1.00,
        example="cd_vane: 1.00",
    ),
    "f_strap": FieldSpec(
        name="f_strap",
        kind="float",
        summary="Wall friction factor on the strap surface.",
        min_val=0.0,
        default=0.02,
        example="f_strap: 0.02",
    ),
    "template": FieldSpec(
        name="template",
        kind="str",
        summary="Name of a template in `spacer_grids.yaml` (e.g., `karoutas_1995_as`, `vera_17x17_mid`, `beavrs_17x17_mid`).",
        example="template: karoutas_1995_as",
    ),
    "strap_thickness": FieldSpec(
        name="strap_thickness",
        kind="float",
        summary="Actual metal strap thickness `t_s` of the grid (computes exact projection in `chun_oh_in`).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        typical_range="0.30 to 0.60 mm",
        example="strap_thickness: 0.48 mm",
    ),
    "strap_shape": FieldSpec(
        name="strap_shape",
        kind="enum",
        summary="Strap leading/trailing edge shape (Chun & Oh, 1998 / In et al., 2002).",
        choices={"straight": "Straight strap (C_d = 0.90)", "rounded": "Rounded strap (C_d = 0.45)"},
        default="straight",
        example="strap_shape: straight",
    ),
    "spring_shape": FieldSpec(
        name="spring_shape",
        kind="enum",
        summary="Spring orientation (Chun & Oh, 1998 / In et al., 2002).",
        choices={"horizontal": "Horizontal spring (C_d = 0.45)", "vertical": "Vertical spring (C_d = 1.20)"},
        default="horizontal",
        example="spring_shape: vertical",
    ),
    "dimple_shape": FieldSpec(
        name="dimple_shape",
        kind="enum",
        summary="Dimple shape (Chun & Oh, 1998 / In et al., 2002).",
        choices={"horizontal": "Horizontal dimple (C_d = 0.45)", "oval": "Oval dimple (C_d = 0.76)"},
        default="horizontal",
        example="dimple_shape: oval",
    ),
    "eps_dimple": FieldSpec(
        name="eps_dimple",
        kind="float",
        summary="Projected area fraction of dimples (Appendix A).",
        min_val=0.0,
        max_val=0.25,
        default=0.0,
        example="eps_dimple: 0.045",
    ),
    "eps_weld_up": FieldSpec(
        name="eps_weld_up",
        kind="float",
        summary="Projected area fraction of upstream welds (Appendix A).",
        min_val=0.0,
        max_val=0.15,
        default=0.0,
        example="eps_weld_up: 0.020",
    ),
    "eps_weld_down": FieldSpec(
        name="eps_weld_down",
        kind="float",
        summary="Projected area fraction of downstream welds (Appendix A).",
        min_val=0.0,
        max_val=0.15,
        default=0.0,
        example="eps_weld_down: 0.020",
    ),
    "wetted_area_ratio": FieldSpec(
        name="wetted_area_ratio",
        kind="float",
        summary="Explicit ratio of grid wetted area to free flow area `A_f / A_0` (Appendix A; optional).",
        min_val=0.0,
        example="wetted_area_ratio: 21.73",
    ),
    "vane_blade_area": FieldSpec(
        name="vane_blade_area",
        kind="float",
        summary="Surface area of a single mixing-vane blade [m²] (projected via `sin(vane_angle_deg)`).",
        min_val=0.0,
        example="vane_blade_area: 32.4e-6",
    ),
    "vanes_per_subchannel": FieldSpec(
        name="vanes_per_subchannel",
        kind="float",
        summary="Average number of mixing vanes per interior subchannel.",
        min_val=0.0,
        default=0.0,
        example="vanes_per_subchannel: 2.0",
    ),
    "vane_drag_type": FieldSpec(
        name="vane_drag_type",
        kind="enum",
        summary="Mixing-vane drag coefficient (Table A.1).",
        choices={
            "as_chun_oh_1998": "Split-vane Chun & Oh (1998) (C_dm = 1.17)",
            "as_in_2002_22deg": "Split-vane 22° In et al. (2002) (C_dm = 0.72)",
            "none": "No vane drag (C_dm = 0.0)",
        },
        default="as_chun_oh_1998",
        example="vane_drag_type: as_chun_oh_1998",
    ),
    "cd_vane_override": FieldSpec(
        name="cd_vane_override",
        kind="float",
        summary="Explicit override of `C_dm` for mixing vanes in `chun_oh_in`.",
        min_val=0.0,
        example="cd_vane_override: 1.17",
    ),
    "chun_oh_form_mode": FieldSpec(
        name="chun_oh_form_mode",
        kind="enum",
        summary="Formulation of the structural grid form-loss term in Appendix A.",
        choices={
            "component_sum": "Explicit component-wise sum via Table A.1 (Eq. A.2)",
            "in_reynolds": "Re-dependent correlation by In et al. (2002) (Eq. A.3)",
        },
        default="component_sum",
        example="chun_oh_form_mode: component_sum",
    ),
    "mixing_decay_model": FieldSpec(
        name="mixing_decay_model",
        kind="enum",
        summary="Axial decay law for post-grid turbulent mixing `Delta_beta(z)` (resolved via ModelRegistry).",
        model_category="spacer_grid_mixing",
        default="exponential",
        example="mixing_decay_model: angle_dependent",
    ),
    "vane_decay_near_weight": FieldSpec(
        name="vane_decay_near_weight",
        kind="float",
        summary="Weight in [0, 1] of the fast near-field scale in secondary-flow decay.",
        min_val=0.0,
        max_val=1.0,
        default=0.0,
        example="vane_decay_near_weight: 0.558",
    ),
    "decay_length_vane_near_dh": FieldSpec(
        name="decay_length_vane_near_dh",
        kind="float",
        summary="Fast near-field decay length in multiples of D_h.",
        min_val=0.0,
        exclusive_min=True,
        default=2.0,
        example="decay_length_vane_near_dh: 1.16",
    ),
    "grids_db": FieldSpec(
        name="grids_db",
        kind="path",
        summary="Optional YAML file extending or overriding the spacer-grid database.",
        example="grids_db: custom_grids.yaml",
    ),
    "channel_type_factors": FieldSpec(
        name="channel_type_factors",
        kind="coord_map",
        summary="Optional loss/blockage multipliers by subchannel type (`interior`, `edge`, `corner`).",
        structure_hint="Mapping `{interior: 1.0, edge: 0.9, corner: 0.8}` with values >= 0.",
        example="channel_type_factors: {interior: 1.0, edge: 0.9, corner: 0.8}",
    ),
    "per_channel_values": FieldSpec(
        name="per_channel_values",
        kind="list",
        summary="Explicit list with one k_loss/blockage value per subchannel (length n_ch).",
        structure_hint="List of numbers >= 0 with exactly n_ch elements.",
        example="per_channel_values: [0.8, 0.8, 1.0, 1.0]",
    ),
    "vane_pattern": FieldSpec(
        name="vane_pattern",
        kind="enum",
        summary="Spatial orientation pattern of split-vane mixing vanes across gaps.",
        choices={
            "none": "No directed vane deflection (isotropic mixing only)",
            "checkerboard_swirl": "Westinghouse/PSBT checkerboard swirl pattern with balanced vortices",
            "uniform_x": "Uniform lateral deflection in the X direction",
            "uniform_y": "Uniform lateral deflection in the Y direction",
            "custom": "Explicit per-gap vector supplied in `vane_pattern_custom`",
        },
        default="none",
        example="vane_pattern: checkerboard_swirl",
    ),
    "vane_pattern_custom": FieldSpec(
        name="vane_pattern_custom",
        kind="list",
        summary="Per-gap vane orientation vector (required when `vane_pattern: custom`).",
        structure_hint="List of numbers in [-1, 1] with length n_gap.",
        example="vane_pattern_custom: [1.0, -1.0, 1.0, -1.0]",
    ),
    "vane_angle_deg": FieldSpec(
        name="vane_angle_deg",
        kind="float",
        summary="Bend angle of mixing vanes relative to the axial axis.",
        quantity="angle_deg",
        unit_si="°",
        min_val=0.0,
        max_val=60.0,
        typical_range="20° to 35° for MV grids",
        default=0.0,
        example="vane_angle_deg: 28.0",
    ),
    "delta_beta_mv": FieldSpec(
        name="delta_beta_mv",
        kind="float",
        summary="Increment Δβ₀ in turbulent mixing at the grid exit.",
        min_val=0.0,
        typical_range="0.004 (NMV) to 0.025 (MV/IFM)",
        default=0.0,
        example="delta_beta_mv: 0.020",
    ),
    "decay_length_mix_dh": FieldSpec(
        name="decay_length_mix_dh",
        kind="float",
        summary="Characteristic axial decay length of turbulent mixing (in multiples of D_h).",
        min_val=0.0,
        exclusive_min=True,
        typical_range="8 to 20 D_h",
        default=12.0,
        example="decay_length_mix_dh: 12.0",
    ),
    "vane_force_strength": FieldSpec(
        name="vane_force_strength",
        kind="float",
        summary="Explicit override of strength C_vane,0 = v_vane/u_ax (0 = computed automatically from angle).",
        min_val=0.0,
        default=0.0,
        example="vane_force_strength: 0.0",
    ),
    "decay_length_vane_dh": FieldSpec(
        name="decay_length_vane_dh",
        kind="float",
        summary="Characteristic axial decay length of the vane swirl (in multiples of D_h).",
        min_val=0.0,
        exclusive_min=True,
        typical_range="6 to 12 D_h",
        default=8.0,
        example="decay_length_vane_dh: 8.0",
    ),
    "tdc": FieldSpec(
        name="tdc",
        kind="float",
        summary="Thermal diffusion coefficient (TDC) for the Tong spacer factor F_s in W-3 CHF.",
        min_val=0.0,
        typical_range="0.019 (NMV) to 0.052 (IFM)",
        default=0.0,
        example="tdc: 0.038",
    ),
    "f_chf_override": FieldSpec(
        name="f_chf_override",
        kind="float",
        summary="Explicit CHF multiplier downstream of the grid (0 = use default correlation).",
        min_val=0.0,
        default=0.0,
        example="f_chf_override: 0.0",
    ),
}

SPACER_GRIDS_FIELDS: dict[str, FieldSpec] = {
    "preset": FieldSpec(
        name="preset",
        kind="string",
        summary=(
            "Optional file-backed spacer-grid distribution preset ID read dynamically from "
            "`data/spacer_grid_presets/*.yaml`, the user presets folder, or `grids_db` "
            "(use `none` or omit when configuring manually via `n_grids`)."
        ),
        default="none",
        example="preset: vera_17x17   # or uniform_mv, beavrs_17x17, psbt_b5, or a user YAML preset ID",
    ),
    "n_grids": FieldSpec(
        name="n_grids",
        kind="int",
        summary="Number of spacer grids along the bundle (choose first: 0 = bare bundle with no grids).",
        min_val=0,
        max_val=50,
        default=0,
        example="n_grids: 5",
    ),
    "spacing_mode": FieldSpec(
        name="spacing_mode",
        kind="enum",
        summary="Axial positioning mode for spacer grids.",
        choices={
            "uniform": "Equal spacing between grids with configurable bottom/top end distances (default)",
            "individual": "Individual axial elevation per grid (`items[].z_center` / `z_bottom`)",
        },
        default="uniform",
        example="spacing_mode: uniform",
    ),
    "bottom_end_distance": FieldSpec(
        name="bottom_end_distance",
        kind="float",
        summary="Distance from bundle bottom (z = 0) to Grid 1 center (default: H / (n_grids + 1)).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        typical_range="0.02 to 0.70 m",
        default=None,
        example="bottom_end_distance: 0.61 m",
    ),
    "top_end_distance": FieldSpec(
        name="top_end_distance",
        kind="float",
        summary="Distance from top-most grid center to bundle top (z = H) (default: H / (n_grids + 1)).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        typical_range="0.02 to 0.70 m",
        default=None,
        example="top_end_distance: 0.61 m",
    ),
    "definition_mode": FieldSpec(
        name="definition_mode",
        kind="enum",
        summary="Whether all grids share one common definition or are defined individually.",
        choices={
            "uniform": "All grids share the same type, loss model, and geometry (default)",
            "individual": "Each grid in `items` has its own type, loss model, and geometry",
        },
        default="uniform",
        example="definition_mode: uniform",
    ),
    "grid_type": SPACER_GRID_ITEM_FIELDS["grid_type"],
    "k_loss": FieldSpec(
        name="k_loss",
        kind="float",
        summary=(
            "Loss coefficient K per grid (REQUIRED when `loss_model: direct` and not supplied "
            "by a YAML preset or template)."
        ),
        min_val=0.0,
        default=None,
        example="k_loss: 0.9",
    ),
    "loss_model": FieldSpec(
        name="loss_model",
        kind="enum",
        summary="Form-loss model applied to uniform grids (or overriding a preset when explicitly set; resolved via ModelRegistry).",
        model_category="spacer_grid_loss",
        default="direct",
        example="loss_model: direct",
    ),
    "vane_pattern": FieldSpec(
        name="vane_pattern",
        kind="enum",
        summary="Mixing-vane pattern applied to MV/IFM grids.",
        choices=SPACER_GRID_ITEM_FIELDS["vane_pattern"].choices,
        default="checkerboard_swirl",
        example="vane_pattern: checkerboard_swirl",
    ),
    "decay_superposition": FieldSpec(
        name="decay_superposition",
        kind="enum",
        summary="Axial superposition rule for decay downstream of multiple grids.",
        choices={
            "max": "Maximum envelope over all upstream grids (default)",
            "nearest": "Considers only the immediately upstream grid",
            "sum": "Linear sum of increments from all upstream grids",
        },
        default="max",
        example="decay_superposition: max",
    ),
    "grids_db": FieldSpec(
        name="grids_db",
        kind="path",
        summary="Optional path to a custom spacer-grid YAML database (merged on top of `spacer_grids.yaml`).",
        example="grids_db: my_grids.yaml",
    ),
    # Optional section-level geometric/mixing overrides applied to uniform grids or selected preset
    "template": SPACER_GRID_ITEM_FIELDS["template"],
    "strap_thickness": SPACER_GRID_ITEM_FIELDS["strap_thickness"],
    "strap_height": SPACER_GRID_ITEM_FIELDS["strap_height"],
    "strap_shape": SPACER_GRID_ITEM_FIELDS["strap_shape"],
    "spring_shape": SPACER_GRID_ITEM_FIELDS["spring_shape"],
    "dimple_shape": SPACER_GRID_ITEM_FIELDS["dimple_shape"],
    "blockage_ratio": SPACER_GRID_ITEM_FIELDS["blockage_ratio"],
    "eps_strap": SPACER_GRID_ITEM_FIELDS["eps_strap"],
    "eps_spring": SPACER_GRID_ITEM_FIELDS["eps_spring"],
    "eps_dimple": SPACER_GRID_ITEM_FIELDS["eps_dimple"],
    "eps_weld_up": SPACER_GRID_ITEM_FIELDS["eps_weld_up"],
    "eps_weld_down": SPACER_GRID_ITEM_FIELDS["eps_weld_down"],
    "eps_vane": SPACER_GRID_ITEM_FIELDS["eps_vane"],
    "vane_angle_deg": SPACER_GRID_ITEM_FIELDS["vane_angle_deg"],
    "vane_blade_area": SPACER_GRID_ITEM_FIELDS["vane_blade_area"],
    "vanes_per_subchannel": SPACER_GRID_ITEM_FIELDS["vanes_per_subchannel"],
    "vane_drag_type": SPACER_GRID_ITEM_FIELDS["vane_drag_type"],
    "chun_oh_form_mode": SPACER_GRID_ITEM_FIELDS["chun_oh_form_mode"],
    "mixing_decay_model": SPACER_GRID_ITEM_FIELDS["mixing_decay_model"],
    "delta_beta_mv": SPACER_GRID_ITEM_FIELDS["delta_beta_mv"],
    "decay_length_mix_dh": SPACER_GRID_ITEM_FIELDS["decay_length_mix_dh"],
    "decay_length_vane_dh": SPACER_GRID_ITEM_FIELDS["decay_length_vane_dh"],
    "vane_decay_near_weight": SPACER_GRID_ITEM_FIELDS["vane_decay_near_weight"],
    "decay_length_vane_near_dh": SPACER_GRID_ITEM_FIELDS["decay_length_vane_near_dh"],
    "tdc": SPACER_GRID_ITEM_FIELDS["tdc"],
    "items": FieldSpec(
        name="items",
        kind="list",
        summary="Explicit list of custom spacer grids (supports individual positions, types, and loss models).",
        structure_hint="List of spacer-grid objects (each item must provide `z_center` or `z_bottom`).",
        children=SPACER_GRID_ITEM_FIELDS,
        example=(
            "items:\n"
            "  - z_center: 0.90 m\n"
            "    grid_type: mv\n"
            "    loss_model: direct\n"
            "    k_loss: 1.0\n"
            "    vane_pattern: checkerboard_swirl\n"
            "    vane_angle_deg: 28.0"
        ),
    ),
}

BUNDLE_GEOMETRY_FIELDS: dict[str, FieldSpec] = {
    "type": FieldSpec(
        name="type",
        kind="enum",
        summary="Geometric model type for the simulation.",
        choices={
            "bundle": "Square bundle or full PWR fuel assembly (N × N pins)",
            "core": "Full PWR core or multi-scale mini-core (Wave 3: Lumped, Zooming, Pin-by-Pin)",
            "psbt": "Official OECD/NEA PSBT Phase I benchmark (subchannels S1–S4 or 5×5 bundle B5)",
        },
        required_hint="always",
        example="type: bundle",
    ),
    "preset": FieldSpec(
        name="preset",
        kind="enum",
        summary=(
            "Fuel-assembly YAML file in `examples/` "
            "(or a user `.yaml` path) that populates n_rods, pitch, diameters, height, and guide tubes."
        ),
        choices={
            "none": "Manual geometry (specify n_rods, pitch, rod_diameter, height, and n_z)",
            "pwr_3x3": "Tutorial 3×3 PWR bundle [examples/bundles/pwr_3x3.yaml]",
            "vera_17x17": "VERA 17×17 Westinghouse Standard (264 rods + 25 guide tubes) [examples/bundles/vera_17x17.yaml]",
            "beavrs_17x17": "BEAVRS 17×17 Westinghouse OFA (264 rods D=9.144 mm + 25 guide tubes) [examples/bundles/beavrs_17x17.yaml]",
        },
        default="none",
        example="preset: vera_17x17   # or ./my_assembly.yaml",
    ),
    "n_rods": FieldSpec(
        name="n_rods",
        kind="int",
        summary="Number of pin positions per side on the square N × N lattice (creates (N+1)² subchannels).",
        min_val=1,
        max_val=30,
        typical_range="2 to 17 (e.g., 3 for tutorial 3×3, 17 for Westinghouse 17×17)",
        example="n_rods: 3",
    ),
    "pitch": FieldSpec(
        name="pitch",
        kind="float",
        summary="Pitch (center-to-center spacing) between adjacent rods.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        typical_range="12.3 to 14.3 mm (0.0123 to 0.0143 m)",
        example="pitch: 12.6 mm   # or 0.0126 (SI in m)",
    ),
    "rod_diameter": FieldSpec(
        name="rod_diameter",
        kind="float",
        summary="Outer diameter of fuel rods (must be strictly smaller than `pitch`).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        typical_range="9.14 to 10.75 mm (0.00914 to 0.01075 m)",
        example="rod_diameter: 9.5 mm   # or 0.0095 (SI in m)",
    ),
    "height": FieldSpec(
        name="height",
        kind="float",
        summary="Active heated axial height of the bundle/assembly.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        typical_range="1.5 to 4.2 m (typical PWR: 3.66 m)",
        example="height: 3.66 m   # or 3.66",
    ),
    "n_z": FieldSpec(
        name="n_z",
        kind="int",
        summary="Target number of axial control volumes along the active height.",
        min_val=1,
        max_val=500,
        typical_range="12 to 48 volumes",
        default=24,
        example="n_z: 24",
    ),
    "boundary_condition": FieldSpec(
        name="boundary_condition",
        kind="enum",
        summary="Boundary condition at the outer lateral boundaries of the bundle.",
        choices={
            "wall": "Solid outer duct/wall with wall friction (shrouded test section)",
            "symmetry": "Infinite lattice / reflective symmetry plane with no wall friction (PWR open-lattice)",
        },
        default="wall",
        example="boundary_condition: symmetry",
    ),
    "wall_distance": FieldSpec(
        name="wall_distance",
        kind="float",
        summary="Distance from peripheral rod center to the outer wall (default: pitch / 2).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        typical_range="pitch / 2 (e.g., 6.3 mm)",
        example="wall_distance: 6.3 mm",
    ),
    "include_wall_friction": FieldSpec(
        name="include_wall_friction",
        kind="bool",
        summary="Includes the outer-wall wetted perimeter in D_h calculation (incompatible with `symmetry`).",
        default=None,
        example="include_wall_friction: true",
    ),
    "guide_tube_arrangement": FieldSpec(
        name="guide_tube_arrangement",
        kind="enum",
        summary="Standard position pattern for unheated guide tubes / instrument tube.",
        choices={
            "none": "No guide tubes (all positions are fuel rods)",
            "vera_17x17": "25 VERA 17×17 guide/instrument tubes (Godfrey, 2014; requires n_rods=17)",
            "beavrs_17x17": "25 BEAVRS 17×17 OFA guide/instrument tubes (Horelik et al., 2016; requires n_rods=17)",
            "center": "Guide tube(s) at the central lattice position(s)",
            "custom": "Explicit positions specified in `guide_tube_positions`",
        },
        default="none",
        example="guide_tube_arrangement: vera_17x17",
    ),
    "guide_tube_positions": FieldSpec(
        name="guide_tube_positions",
        kind="coord_list",
        summary="List of 0-based `[ry, rx]` guide-tube coordinates (used when `custom`).",
        structure_hint="List of integer pairs `[ry, rx]` or strings `'ry,rx'` within `0 .. n_rods-1`.",
        example="guide_tube_positions: [[2, 2], [4, 4]]",
    ),
    "guide_tube_diameter": FieldSpec(
        name="guide_tube_diameter",
        kind="float",
        summary="Outer diameter of guide tubes (if omitted, uses `rod_diameter`).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        typical_range="12.0 to 13.7 mm (smaller than `pitch`)",
        example="guide_tube_diameter: 12.24 mm",
    ),
    "control_rod_positions": FieldSpec(
        name="control_rod_positions",
        kind="coord_list",
        summary="Explicit list of 0-based `[ry, rx]` guide-tube coordinates containing control rods.",
        structure_hint="Subset of `guide_tube_positions` as `[ry, rx]` pairs.",
        example="control_rod_positions: [[2, 5], [2, 8]]",
    ),
    "assembly_width": FieldSpec(
        name="assembly_width",
        kind="float",
        summary="Optional outer lateral envelope width of the fuel assembly (default: `(n_rods-1)*pitch + 2*wall_distance`).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        example="assembly_width: 215.0 mm",
    ),
}

BYPASS_FIELDS: dict[str, FieldSpec] = {
    "enabled": FieldSpec(
        name="enabled",
        kind="bool",
        summary="Enables the parallel core bypass channel (baffle-barrel gap / leakage paths).",
        default=True,
        example="enabled: true",
    ),
    "area": FieldSpec(
        name="area",
        kind="float",
        summary="Explicit bypass channel flow area (if omitted, uses `area_fraction` of active area).",
        quantity="area",
        unit_si="m²",
        min_val=0.0,
        exclusive_min=True,
        example="area: 0.25 m^2",
    ),
    "area_fraction": FieldSpec(
        name="area_fraction",
        kind="float",
        summary="Fraction of active flow area assigned to bypass when `area` is not specified.",
        min_val=0.0,
        max_val=1.0,
        exclusive_min=True,
        exclusive_max=True,
        typical_range="0.04 to 0.10",
        default=0.06,
        example="area_fraction: 0.06",
    ),
    "dh": FieldSpec(
        name="dh",
        kind="float",
        summary="Equivalent hydraulic diameter of the bypass channel.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        typical_range="15 to 30 mm (0.020 m)",
        default=0.020,
        example="dh: 20 mm   # or 0.020",
    ),
    "flow_fraction": FieldSpec(
        name="flow_fraction",
        kind="float",
        summary="Target fraction of total core flow diverted through bypass (calibrates inlet loss).",
        min_val=0.0,
        max_val=0.5,
        exclusive_max=True,
        typical_range="0.03 to 0.08 (typical PWR: 5% = 0.05)",
        default=0.05,
        example="flow_fraction: 0.05",
    ),
    "gamma_heating_fraction": FieldSpec(
        name="gamma_heating_fraction",
        kind="float",
        summary="Fraction of total thermal power deposited directly in the bypass channel (gamma heating).",
        min_val=0.0,
        max_val=0.2,
        exclusive_max=True,
        typical_range="0.0 to 0.02",
        default=0.0,
        example="gamma_heating_fraction: 0.0",
    ),
}

SPIDER_FIELDS: dict[str, FieldSpec] = {
    "k_seated": FieldSpec(
        name="k_seated",
        kind="float",
        summary="Additional loss coefficient K of the RCCA spider when fully inserted (ARI = 1.0).",
        min_val=0.0,
        typical_range="1.5 to 3.5",
        default=2.0,
        example="k_seated: 2.5",
    ),
    "blockage_seated": FieldSpec(
        name="blockage_seated",
        kind="float",
        summary="Geometric blockage fraction of the spider at the upper nozzle when seated (ARI = 1.0).",
        min_val=0.0,
        max_val=1.0,
        exclusive_max=True,
        typical_range="0.15 to 0.35",
        default=0.25,
        example="blockage_seated: 0.25",
    ),
    "decay_fraction": FieldSpec(
        name="decay_fraction",
        kind="float",
        summary="Exponential decay constant λ_spider for obstruction relief as the spider is withdrawn.",
        min_val=0.0,
        exclusive_min=True,
        typical_range="0.10 to 0.30",
        default=0.20,
        example="decay_fraction: 0.20",
    ),
    "spatial_mode": FieldSpec(
        name="spatial_mode",
        kind="enum",
        summary="Spatial distribution of spider obstruction across the assembly subchannels.",
        choices={
            "guide_tube_channels": "Concentrates loss in subchannels adjacent to guide tubes (default)",
            "uniform": "Distributes uniformly across all assembly subchannels",
        },
        default="guide_tube_channels",
        example="spatial_mode: guide_tube_channels",
    ),
    "default_insertion": FieldSpec(
        name="default_insertion",
        kind="float",
        summary="Default fractional spider insertion for assemblies not listed in `insertions` (0=ARO, 1=ARI).",
        min_val=0.0,
        max_val=1.0,
        default=0.0,
        example="default_insertion: 0.0",
    ),
    "insertions": FieldSpec(
        name="insertions",
        kind="coord_map",
        summary="Map of fractional spider insertion per fuel assembly `(ay, ax) -> [0, 1]`.",
        structure_hint="YAML mapping `'ay,ax': insertion` with `insertion` between 0.0 (ARO) and 1.0 (ARI).",
        example='insertions:\n  "7,7": 1.0\n  "9,9": 0.5',
    ),
}

LOWER_NOZZLE_FIELDS: dict[str, FieldSpec] = {
    "k_base": FieldSpec(
        name="k_base",
        kind="float",
        summary="Base local form-loss coefficient K of the lower nozzle (z = 0).",
        min_val=0.0,
        typical_range="1.0 to 2.5",
        default=0.0,
        example="k_base: 1.8",
    ),
    "k_loss": FieldSpec(
        name="k_loss",
        kind="float",
        summary="Alias for `k_base`: base form-loss coefficient K of the lower nozzle.",
        min_val=0.0,
        default=0.0,
        example="k_loss: 1.8",
    ),
    "length": FieldSpec(
        name="length",
        kind="float",
        summary="Axial length of the lower end nozzle (contributes to total assembly length).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        default=0.0,
        example="length: 0.125 m",
    ),
    "geometry_type": FieldSpec(
        name="geometry_type",
        kind="string",
        summary="Descriptive geometry identifier for the lower end nozzle.",
        default="standard",
        example="geometry_type: westinghouse_lower_nozzle",
    ),
    "blockage_ratio": FieldSpec(
        name="blockage_ratio",
        kind="float",
        summary="Uniform fractional inlet blockage across all active assemblies [0, 1].",
        min_val=0.0,
        max_val=1.0,
        default=0.0,
        example="blockage_ratio: 0.0",
    ),
    "assembly_k_loss": FieldSpec(
        name="assembly_k_loss",
        kind="coord_map",
        summary="Extra inlet losses (orificing) per fuel assembly `'ay,ax': K`.",
        structure_hint="YAML mapping `'ay,ax': K` with `K >= 0`.",
        example='assembly_k_loss:\n  "7,8": 0.5',
    ),
    "assembly_blockage": FieldSpec(
        name="assembly_blockage",
        kind="coord_map",
        summary="Partial or total inlet blockages (ε = 1.0) per assembly `'ay,ax': eps`.",
        structure_hint="YAML mapping `'ay,ax': eps` with `eps` in [0.0, 1.0] (1.0 = full blockage).",
        example='assembly_blockage:\n  "7,8": 0.40',
    ),
    "subchannel_k_loss": FieldSpec(
        name="subchannel_k_loss",
        kind="coord_map",
        summary="Extra inlet losses in specific subchannels `'ay,ax,iy,ix': K`.",
        structure_hint="YAML mapping `'ay,ax,iy,ix': K` with `K >= 0`.",
        example='subchannel_k_loss:\n  "7,8,5,5": 2.0',
    ),
    "subchannel_blockage": FieldSpec(
        name="subchannel_blockage",
        kind="coord_map",
        summary="Partial or total inlet blockages in specific subchannels `'ay,ax,iy,ix': eps`.",
        structure_hint="YAML mapping `'ay,ax,iy,ix': eps` with `eps` in [0.0, 1.0].",
        example='subchannel_blockage:\n  "7,8,5,5": 0.50',
    ),
    "bypass_k_loss": FieldSpec(
        name="bypass_k_loss",
        kind="float",
        summary="Manual override for bypass channel inlet loss (auto-calibrated if omitted).",
        min_val=0.0,
        default=None,
        example="bypass_k_loss: 25.0",
    ),
}

UPPER_NOZZLE_FIELDS: dict[str, FieldSpec] = {
    "k_base": FieldSpec(
        name="k_base",
        kind="float",
        summary="Base local form-loss coefficient K of the upper nozzle (z = H).",
        min_val=0.0,
        typical_range="0.8 to 2.0",
        default=0.0,
        example="k_base: 1.4",
    ),
    "k_loss": FieldSpec(
        name="k_loss",
        kind="float",
        summary="Alias for `k_base`: base form-loss coefficient K of the upper nozzle.",
        min_val=0.0,
        default=0.0,
        example="k_loss: 1.4",
    ),
    "length": FieldSpec(
        name="length",
        kind="float",
        summary="Axial length of the upper end nozzle (contributes to total assembly length).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        default=0.0,
        example="length: 0.125 m",
    ),
    "geometry_type": FieldSpec(
        name="geometry_type",
        kind="string",
        summary="Descriptive geometry identifier for the upper end nozzle.",
        default="standard",
        example="geometry_type: westinghouse_upper_nozzle",
    ),
    "blockage_ratio": FieldSpec(
        name="blockage_ratio",
        kind="float",
        summary="Uniform fractional outlet blockage across all active assemblies [0, 1].",
        min_val=0.0,
        max_val=1.0,
        default=0.0,
        example="blockage_ratio: 0.0",
    ),
    "assembly_k_loss": FieldSpec(
        name="assembly_k_loss",
        kind="coord_map",
        summary="Extra outlet losses per fuel assembly `'ay,ax': K`.",
        structure_hint="YAML mapping `'ay,ax': K` with `K >= 0`.",
        example='assembly_k_loss:\n  "7,8": 0.4',
    ),
    "assembly_blockage": FieldSpec(
        name="assembly_blockage",
        kind="coord_map",
        summary="Partial or total outlet blockages (ε = 1.0) per assembly `'ay,ax': eps`.",
        structure_hint="YAML mapping `'ay,ax': eps` with `eps` in [0.0, 1.0].",
        example='assembly_blockage:\n  "7,8": 0.30',
    ),
    "subchannel_k_loss": FieldSpec(
        name="subchannel_k_loss",
        kind="coord_map",
        summary="Extra outlet losses in specific subchannels `'ay,ax,iy,ix': K`.",
        structure_hint="YAML mapping `'ay,ax,iy,ix': K` with `K >= 0`.",
        example='subchannel_k_loss:\n  "7,8,5,5": 1.5',
    ),
    "subchannel_blockage": FieldSpec(
        name="subchannel_blockage",
        kind="coord_map",
        summary="Partial or total outlet blockages in specific subchannels `'ay,ax,iy,ix': eps`.",
        structure_hint="YAML mapping `'ay,ax,iy,ix': eps` with `eps` in [0.0, 1.0].",
        example='subchannel_blockage:\n  "7,8,5,5": 1.0',
    ),
    "bypass_k_loss": FieldSpec(
        name="bypass_k_loss",
        kind="float",
        summary="Local form loss K at the bypass channel outlet.",
        min_val=0.0,
        default=0.0,
        example="bypass_k_loss: 0.0",
    ),
    "spider": FieldSpec(
        name="spider",
        kind="section",
        summary="Hydraulic effect of control-rod cluster assembly (RCCA) spider position at the upper nozzle.",
        children=SPIDER_FIELDS,
        example='spider:\n  k_seated: 2.5\n  blockage_seated: 0.25\n  insertions:\n    "7,7": 1.0',
    ),
}

NOZZLES_FIELDS: dict[str, FieldSpec] = {
    "lower": FieldSpec(
        name="lower",
        kind="section",
        summary="Lower nozzle specification (z = 0), orificing, and inlet blockages.",
        children=LOWER_NOZZLE_FIELDS,
        example='lower:\n  k_base: 1.8\n  subchannel_blockage:\n    "7,8,5,5": 0.5',
    ),
    "upper": FieldSpec(
        name="upper",
        kind="section",
        summary="Upper nozzle specification (z = H), outlet blockages, and RCCA spider.",
        children=UPPER_NOZZLE_FIELDS,
        example='upper:\n  k_base: 1.4\n  spider:\n    insertions:\n      "7,7": 1.0',
    ),
}

# Attach optional bundle-level nozzles before copying CORE_ASSEMBLY_FIELDS
BUNDLE_GEOMETRY_FIELDS["nozzles"] = FieldSpec(
    name="nozzles",
    kind="section",
    summary="Optional lower and upper end nozzles for standalone fuel assemblies.",
    children=NOZZLES_FIELDS,
    example="nozzles:\n  lower:\n    k_base: 1.8\n    length: 0.125 m\n  upper:\n    k_base: 1.4\n    length: 0.125 m",
)

# Subset of `assembly` nested inside `geometry` in `core` mode (without `type`)
CORE_ASSEMBLY_FIELDS: dict[str, FieldSpec] = {
    k: v for k, v in BUNDLE_GEOMETRY_FIELDS.items() if k != "type"
}

LOCAL_BLOCKAGE_ITEM_FIELDS: dict[str, FieldSpec] = {
    "z_center": FieldSpec(
        name="z_center",
        kind="float",
        summary="Center axial elevation of the local blockage inside the assembly.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        required_hint="always",
        example="z_center: 1.85 m",
    ),
    "length": FieldSpec(
        name="length",
        kind="float",
        summary="Axial length of the blocked region (debris, ballooning, deformation).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        default=0.040,
        example="length: 60 mm",
    ),
    "blockage_ratio": FieldSpec(
        name="blockage_ratio",
        kind="float",
        summary="Obstructed flow-area fraction ε = A_block / A_0 (0 < ε < 0.95).",
        min_val=0.0,
        exclusive_min=True,
        max_val=0.95,
        exclusive_max=True,
        default=0.30,
        example="blockage_ratio: 0.45",
    ),
    "k_loss_override": FieldSpec(
        name="k_loss_override",
        kind="float",
        summary="Optional override of the local loss coefficient K (if omitted, uses Idelchik/Borda-Carnot).",
        min_val=0.0,
        example="k_loss_override: 2.5",
    ),
    "subchannels": FieldSpec(
        name="subchannels",
        kind="coord_list",
        summary="Optional list of blocked local subchannels `[iy, ix]` (empty = entire assembly).",
        structure_hint="List of pairs `[iy, ix]` or strings `'iy,ix'` in `0 .. n_rods`.",
        example="subchannels: [[8, 7], [8, 8], [9, 7], [9, 8]]",
    ),
    "description": FieldSpec(
        name="description",
        kind="string",
        summary="Short description of the anomaly or axial blockage.",
        default="",
        example='description: "Ballooning/debris near core mid-plane"',
    ),
}

CORE_ASSEMBLY_TYPE_FIELDS: dict[str, FieldSpec] = {
    "description": FieldSpec(
        name="description",
        kind="string",
        summary="Descriptive note for this fuel assembly type (LTA, anomalous, etc.).",
        default="",
        example='description: "LTA assembly with 9.14 mm rods and debris filter"',
    ),
    **CORE_ASSEMBLY_FIELDS,
    "spacer_grids": FieldSpec(
        name="spacer_grids",
        kind="section",
        summary=(
            "Spacer grids specific to this assembly type (same format as the "
            "`spacer_grids` section; inherits core default grids if omitted; use `preset: none` to remove)."
        ),
        children=SPACER_GRIDS_FIELDS,
        example="spacer_grids:\n  preset: vera_17x17\n  loss_model: rehme",
    ),
    "local_blockages": FieldSpec(
        name="local_blockages",
        kind="list",
        summary="List of local axial blockages for this assembly type (debris, ballooning, deformation).",
        children=LOCAL_BLOCKAGE_ITEM_FIELDS,
        structure_hint="List of mappings with `z_center`, `length`, `blockage_ratio`, and optional `subchannels`.",
        example="local_blockages:\n  - z_center: 1.85 m\n    length: 60 mm\n    blockage_ratio: 0.45\n    subchannels: [[8, 7], [8, 8]]",
    ),
    "lower_nozzle_k": FieldSpec(
        name="lower_nozzle_k",
        kind="float",
        summary="Lower-nozzle base loss coefficient K specific to this type (overrides `nozzles.lower.k_base`).",
        min_val=0.0,
        example="lower_nozzle_k: 2.60",
    ),
    "lower_nozzle_blockage": FieldSpec(
        name="lower_nozzle_blockage",
        kind="float",
        summary="Lower-nozzle base fractional blockage specific to this type (0 to 1).",
        min_val=0.0,
        max_val=1.0,
        example="lower_nozzle_blockage: 0.10",
    ),
    "lower_nozzle_length": FieldSpec(
        name="lower_nozzle_length",
        kind="float",
        summary="Lower-nozzle axial length for this assembly type (used in total axial length matching).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        example="lower_nozzle_length: 0.125 m",
    ),
    "upper_nozzle_k": FieldSpec(
        name="upper_nozzle_k",
        kind="float",
        summary="Upper-nozzle base loss coefficient K specific to this type (overrides `nozzles.upper.k_base`).",
        min_val=0.0,
        example="upper_nozzle_k: 1.55",
    ),
    "upper_nozzle_blockage": FieldSpec(
        name="upper_nozzle_blockage",
        kind="float",
        summary="Upper-nozzle base fractional blockage specific to this type (0 to 1).",
        min_val=0.0,
        max_val=1.0,
        example="upper_nozzle_blockage: 0.05",
    ),
    "upper_nozzle_length": FieldSpec(
        name="upper_nozzle_length",
        kind="float",
        summary="Upper-nozzle axial length for this assembly type (used in total axial length matching).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        example="upper_nozzle_length: 0.125 m",
    ),
    "rod_diameter_overrides": FieldSpec(
        name="rod_diameter_overrides",
        kind="coord_map",
        summary=(
            "Swelling or custom diameter for individual pins `'ry,rx': diameter` "
            "(accepts units such as `10.5 mm` or SI meters)."
        ),
        quantity="length",
        unit_si="m",
        structure_hint="Mapping `'ry,rx': length` with `0 <= ry, rx < n_rods`.",
        example='rod_diameter_overrides:\n  "8,7": 10.4 mm',
    ),
    "rod_bowing_offsets": FieldSpec(
        name="rod_bowing_offsets",
        kind="coord_map",
        summary=(
            "Lateral bowing offset for individual pins `'ry,rx': [dx, dy]` "
            "(accepts units such as `[0.65 mm, -0.30 mm]` or SI meters)."
        ),
        quantity="length",
        unit_si="m",
        structure_hint="Mapping `'ry,rx': [dx, dy]` with `0 <= ry, rx < n_rods`.",
        example='rod_bowing_offsets:\n  "8,7": [0.65 mm, 0.30 mm]',
    ),
}

CORE_GEOMETRY_FIELDS: dict[str, FieldSpec] = {
    "type": BUNDLE_GEOMETRY_FIELDS["type"],
    "preset": FieldSpec(
        name="preset",
        kind="enum",
        summary=(
            "Core-geometry YAML file in `examples/` "
            "(or `custom` to define `core_mask` + `assembly` from scratch, or a `.yaml` path)."
        ),
        choices={
            "beavrs_17x17": "Westinghouse 17×17 OFA BEAVRS Rev. 2.0 core (193 asm.) [examples/full_core/core_beavrs_quarter_zooming.yaml]",
            "minicore": "Square N × N mini-core [examples/full_core/core_minicore_3x3_zooming.yaml]",
            "heterogeneous_mixed": "Heterogeneous 3×3 PWR core (standard + LTA + anomalous bowed/swollen assembly) [examples/full_core/core_heterogeneous_mixed.yaml]",
            "custom_reactor": "Custom 21-assembly (7×7) SMR/PWR reactor [examples/full_core/core_custom_reactor_7x7.yaml]",
            "custom": "Arbitrary 2D map defined inline via `core_mask` + `assembly`",
        },
        default="beavrs_17x17",
        example="preset: beavrs_17x17   # or custom with core_mask + assembly",
    ),
    "name": FieldSpec(
        name="name",
        kind="string",
        summary="Descriptive name of the compiled core model.",
        default="",
        example="name: beavrs_quarter_zooming",
    ),
    "n_z": FieldSpec(
        name="n_z",
        kind="int",
        summary="Target number of axial planes/control volumes along the active core height.",
        min_val=1,
        max_val=500,
        typical_range="10 to 36 volumes",
        default=12,
        example="n_z: 12",
    ),
    "n_assemblies_side": FieldSpec(
        name="n_assemblies_side",
        kind="int",
        summary="Number of fuel assemblies per side when `preset: minicore` (e.g., 2 or 3).",
        min_val=1,
        max_val=25,
        default=3,
        example="n_assemblies_side: 3",
    ),
    "core_mask": FieldSpec(
        name="core_mask",
        kind="matrix",
        summary="2D map of active core assemblies (0/1 matrix or list of ASCII strings with 'X' and '.').",
        structure_hint="2D matrix of 0/1 or list of ASCII rows ('X'/'1' = active, '.'/'0' = empty).",
        example='core_mask:\n  - ".X."\n  - "XXX"\n  - ".X."',
    ),
    "assembly": FieldSpec(
        name="assembly",
        kind="section",
        summary="Fuel-assembly specification used to populate each active core position.",
        children=CORE_ASSEMBLY_FIELDS,
        example="assembly:\n  preset: vera_17x17\n  n_z: 12",
    ),
    "assembly_pitch": FieldSpec(
        name="assembly_pitch",
        kind="float",
        summary="Center-to-center pitch between adjacent fuel assemblies (must be >= n_rods * pitch).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        typical_range="215.036 mm (Westinghouse 17×17)",
        example="assembly_pitch: 215.036 mm",
    ),
    "symmetry": FieldSpec(
        name="symmetry",
        kind="enum",
        summary="Symmetry sector of the simulated core.",
        choices={
            "quarter": "Quarter core (1/4, upper-right quadrant with reflective planes)",
            "full": "Full 360° core",
        },
        default="quarter",
        example="symmetry: quarter",
    ),
    "default_fidelity": FieldSpec(
        name="default_fidelity",
        kind="enum",
        summary="Default discretization fidelity applied to core assemblies.",
        choices={
            "lumped_1ch": "1 lumped channel per fuel assembly (fast / baseline for zooming)",
            "lumped_4ch": "4 quadrants (2×2) per fuel assembly",
            "pin_by_pin": "Full pin-by-pin resolution across all assemblies",
        },
        default="lumped_1ch",
        example="default_fidelity: lumped_1ch",
    ),
    "zoom_assemblies": FieldSpec(
        name="zoom_assemblies",
        kind="coord_list",
        summary="List of assemblies `[ay, ax]` promoted to `pin_by_pin` resolution (two-way zooming).",
        structure_hint="List of pairs `[ay, ax]` or strings `'ay,ax'` present in the active core map.",
        example="zoom_assemblies: [[7, 8]]",
    ),
    "assembly_fidelities": FieldSpec(
        name="assembly_fidelities",
        kind="coord_map",
        summary="Explicit fidelity override per assembly `'ay,ax': lumped_1ch | lumped_4ch | pin_by_pin`.",
        structure_hint="YAML mapping `'ay,ax': fidelity`.",
        example='assembly_fidelities:\n  "7,8": pin_by_pin\n  "7,7": lumped_4ch',
    ),
    "boundary_mode": FieldSpec(
        name="boundary_mode",
        kind="enum",
        summary="Lateral interface treatment between adjacent assemblies in `pin_by_pin` resolution.",
        choices={
            "shared": "Edge channels merged across the inter-assembly gap (CTF/SUBCHANFLOW convention)",
            "split": "Each assembly keeps its own (N+1)² subchannels connected by explicit gaps",
        },
        default="shared",
        example="boundary_mode: shared",
    ),
    "include_baffle_wall_friction": FieldSpec(
        name="include_baffle_wall_friction",
        kind="bool",
        summary="Includes outer baffle wall friction on peripheral core subchannels.",
        default=True,
        example="include_baffle_wall_friction: true",
    ),
    "bypass": FieldSpec(
        name="bypass",
        kind="section",
        summary="Specification of the parallel core bypass channel.",
        children=BYPASS_FIELDS,
        example="bypass:\n  enabled: true\n  flow_fraction: 0.05",
    ),
    "nozzles": FieldSpec(
        name="nozzles",
        kind="section",
        summary="Lower and upper nozzles, orificing, partial/total blockages, and RCCA spider.",
        children=NOZZLES_FIELDS,
        example="nozzles:\n  lower:\n    k_base: 1.8\n  upper:\n    k_base: 1.4",
    ),
    "compute_divfree_swirl": FieldSpec(
        name="compute_divfree_swirl",
        kind="bool",
        summary="Precomputes divergence-free vane swirl projection for `thermal` mode.",
        default=False,
        example="compute_divfree_swirl: false",
    ),
    "assembly_types": FieldSpec(
        name="assembly_types",
        kind="section",
        summary=(
            "Optional catalog of distinct fuel assembly types within the same core "
            "(diameters, guide tubes, spacer grids, nozzles, swelling, bowing, axial blockages, and 1D rod)."
        ),
        children=CORE_ASSEMBLY_TYPE_FIELDS,
        structure_hint="YAML mapping `<type_name>: { ... }` (omitted fields inherit from `geometry.assembly`).",
        example=(
            "assembly_types:\n"
            "  lta_fino:\n"
            "    rod_diameter: 9.14 mm\n"
            "    lower_nozzle_k: 2.6\n"
            "  anomalo_bowing:\n"
            '    rod_bowing_offsets: {"4,4": [0.65 mm, 0.0 mm]}'
        ),
    ),
    "assembly_type_map": FieldSpec(
        name="assembly_type_map",
        kind="matrix",
        summary=(
            "Optional 2D map matching the shape of `core_mask` assigning an assembly type name "
            "to each position (use `'default'` for the standard assembly or `.` for empty positions)."
        ),
        structure_hint="List of space-separated strings (`- \"default lta default\"`) or 2D matrix of type names.",
        example='assembly_type_map:\n  - "default  lta_fino       default"\n  - "lta_fino anomalo_bowing lta_fino"\n  - "default  lta_fino       default"',
    ),
    "assembly_type_overrides": FieldSpec(
        name="assembly_type_overrides",
        kind="coord_map",
        summary="Optional point-wise assignment of assembly type by coordinate `'ay,ax': type_name`.",
        structure_hint="YAML mapping `'ay,ax': <name_in_assembly_types>`.",
        example='assembly_type_overrides:\n  "1,1": anomalo_bowing\n  "0,1": lta_fino',
    ),
    "thermal_bc": FieldSpec(
        name="thermal_bc",
        kind="section",
        summary="Core outer-perimeter thermal boundary condition (`adiabatic` or `lateral_heat_loss`).",
        example="thermal_bc:\n  mode: adiabatic",
    ),
    "total_axial_length": FieldSpec(
        name="total_axial_length",
        kind="float",
        summary="Total assembly axial length (lower nozzle + active height + upper nozzle) enforced across multi-assembly cores.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        example="total_axial_length: 3.9076 m",
    ),
    "axial_coupling_method": FieldSpec(
        name="axial_coupling_method",
        kind="enum",
        summary="Axial projection strategy when assemblies have non-conforming internal meshes.",
        choices={
            "conforming": "All assemblies share identical active height and spacer-grid elevations",
            "nearest_projection_shape_function": "Conservative overlap / shape-function axial projection across non-conforming meshes",
        },
        default="conforming",
        example="axial_coupling_method: nearest_projection_shape_function",
    ),
}

PSBT_GEOMETRY_FIELDS: dict[str, FieldSpec] = {
    "type": BUNDLE_GEOMETRY_FIELDS["type"],
    "benchmark": FieldSpec(
        name="benchmark",
        kind="enum",
        summary="Official OECD/NEA PSBT Phase I experimental geometry.",
        choices={
            "s1": "Exercise 1 — Typical interior subchannel S1 (Table 13, 1 channel)",
            "s2": "Exercise 1 — Interior subchannel with guide tube S2 (Table 13, 1 channel)",
            "s3": "Exercise 1 — Edge/side subchannel S3 (Table 13, 1 channel)",
            "s4": "Exercise 1 — Corner subchannel S4 (Table 13, 1 channel)",
            "b5": "Exercise 2 — 5×5 bundle B5 (36 subchannels, 17 actual spacer grids)",
        },
        required_hint="always",
        example="benchmark: b5",
    ),
    "run_id": FieldSpec(
        name="run_id",
        kind="string",
        summary="Built-in experimental run ID (auto-fills `operating`: S1 `'1.2211'`, `'1.2223'`, `'1.2237'`; B5 `'5.1121'`).",
        structure_hint="For S1: '1.2211', '1.2223', or '1.2237'. For B5: '5.1121'. Optional for custom runs.",
        example='run_id: "5.1121"',
    ),
    "n_z": FieldSpec(
        name="n_z",
        kind="int",
        summary="Target number of axial control volumes on the PSBT mesh.",
        min_val=4,
        max_val=300,
        default=32,
        example="n_z: 36",
    ),
    "height": FieldSpec(
        name="height",
        kind="float",
        summary="Heated height (official default: 1.555 m for S1–S4, 3.658 m for B5).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        example="height: 1.555 m",
    ),
    "k_mv": FieldSpec(
        name="k_mv",
        kind="float",
        summary="Loss coefficient K of the 7 MV grids in bundle B5 (when `loss_model: direct`).",
        min_val=0.0,
        default=1.0,
        example="k_mv: 1.0",
    ),
    "k_nmv": FieldSpec(
        name="k_nmv",
        kind="float",
        summary="Loss coefficient K of the 2 NMV grids in bundle B5.",
        min_val=0.0,
        default=0.7,
        example="k_nmv: 0.7",
    ),
    "k_simple": FieldSpec(
        name="k_simple",
        kind="float",
        summary="Loss coefficient K of the 8 simple support grids in bundle B5.",
        min_val=0.0,
        default=0.4,
        example="k_simple: 0.4",
    ),
}

OPERATING_COMMON_FIELDS: dict[str, FieldSpec] = {
    "pressure_out": FieldSpec(
        name="pressure_out",
        kind="float",
        summary="Static pressure reference at the outlet plane (z = H).",
        quantity="pressure",
        unit_si="Pa",
        min_val=0.0,
        exclusive_min=True,
        typical_range="4.9 to 17.4 MPa (nominal PWR: 15.5 MPa = 15.5e6 Pa)",
        required_hint="always",
        example="pressure_out: 15.5 MPa   # or 15.5e6 (SI in Pa)",
    ),
    "t_inlet": FieldSpec(
        name="t_inlet",
        kind="float",
        summary="Coolant inlet temperature (z = 0); must be below T_sat(pressure_out).",
        quantity="temperature",
        unit_si="K",
        min_val=273.15,
        exclusive_min=True,
        typical_range="550 to 600 K (277 to 327 °C; nominal PWR: 292–296 °C)",
        required_hint="always",
        example="t_inlet: 296 C   # or 569.15 (SI in K)",
    ),
    "axial_profile": FieldSpec(
        name="axial_profile",
        kind="enum",
        summary="Shape of the axial thermal power generation profile along z.",
        choices={
            "sine": "Sine profile sin(π η(z/H)) normalized to unit average (standard PWR, optional center shift)",
            "uniform": "Uniform constant axial profile along the height",
            "polynomial": "Custom polynomial up to 4th order in z: c0 + c1*x + c2*x^2 + c3*x^3 + c4*x^4",
        },
        default="sine",
        example="axial_profile: sine",
    ),
    "axial_sine_shift": FieldSpec(
        name="axial_sine_shift",
        kind="float",
        summary="Dimensionless axial center dislocation (z_peak - H/2)/H in [-0.45, +0.45] for `axial_profile: sine`.",
        unit_si="-",
        min_val=-0.45,
        max_val=0.45,
        default=0.0,
        typical_range="-0.25 (bottom-peaked) to +0.25 (top-peaked); 0.0 = centered",
        example="axial_sine_shift: -0.10",
    ),
    "axial_poly_coeffs": FieldSpec(
        name="axial_poly_coeffs",
        kind="list",
        summary="Up to 5 polynomial coefficients [c0, c1, c2, c3, c4] for `axial_profile: polynomial` (up to 4th order).",
        default=None,
        example="axial_poly_coeffs: [0.5, 2.0, -2.0, 0.0, 0.0]",
    ),
    "axial_poly_coord": FieldSpec(
        name="axial_poly_coord",
        kind="enum",
        summary="Coordinate basis x used to evaluate `axial_poly_coeffs`: normalized z/H in [0, 1] or physical z [m].",
        choices={
            "normalized": "Normalized dimensionless elevation x = (z - z0) / H in [0, 1] (default)",
            "z_m": "Physical elevation x = z - z0 in [0, H] [m]",
        },
        default="normalized",
        example="axial_poly_coord: normalized",
    ),
}

OPERATING_BUNDLE_FIELDS: dict[str, FieldSpec] = {
    **OPERATING_COMMON_FIELDS,
    "mass_flux": FieldSpec(
        name="mass_flux",
        kind="float",
        summary="Nominal inlet mass flux G = m_dot / A_tot (specify `mass_flux` OR `total_mass_flow`).",
        quantity="mass_flux",
        unit_si="kg/(m²·s)",
        min_val=0.0,
        exclusive_min=True,
        typical_range="1000 to 4500 kg/(m²·s) (typical PWR: 3200–3500)",
        example="mass_flux: 3200.0",
    ),
    "total_mass_flow": FieldSpec(
        name="total_mass_flow",
        kind="float",
        summary="Alternative to `mass_flux`: total mass flow rate at the bundle inlet.",
        quantity="mass_flow",
        unit_si="kg/s",
        min_val=0.0,
        exclusive_min=True,
        example="total_mass_flow: 4.5 kg/s",
    ),
    "q_rod_avg": FieldSpec(
        name="q_rod_avg",
        kind="float",
        summary="Average linear power per fuel rod (specify `q_rod_avg` OR `total_power`).",
        quantity="linear_power",
        unit_si="W/m",
        min_val=0.0,
        typical_range="15 to 30 kW/m (15000 to 30000 W/m)",
        example="q_rod_avg: 24 kW/m   # or 24000.0 (SI in W/m)",
    ),
    "total_power": FieldSpec(
        name="total_power",
        kind="float",
        summary="Alternative to `q_rod_avg`: total thermal power deposited in the bundle.",
        quantity="power",
        unit_si="W",
        min_val=0.0,
        example="total_power: 790 kW   # or 790000.0 (SI in W)",
    ),
    "radial_profile": FieldSpec(
        name="radial_profile",
        kind="enum",
        summary="Radial distribution of power factors across the bundle rods.",
        choices={
            "uniform": "All fuel rods with factor 1.0 (optionally applying `hot_rod_factor` at the center)",
            "cosine": "Symmetric 2D cosine profile scaled by `radial_peaking_factor`",
            "custom": "Explicit `(n_rods, n_rods)` matrix supplied in `radial_power_map`",
        },
        default="uniform",
        example="radial_profile: uniform",
    ),
    "hot_rod_factor": FieldSpec(
        name="hot_rod_factor",
        kind="float",
        summary="Multiplicative factor applied to the center fuel rod when `radial_profile: uniform`.",
        min_val=0.0,
        typical_range="1.0 to 1.6",
        default=1.0,
        example="hot_rod_factor: 1.50",
    ),
    "radial_peaking_factor": FieldSpec(
        name="radial_peaking_factor",
        kind="float",
        summary="Target radial peaking factor F_R when `radial_profile: cosine`.",
        min_val=1.0,
        typical_range="1.05 to 1.60",
        default=1.30,
        example="radial_peaking_factor: 1.30",
    ),
    "radial_power_map": FieldSpec(
        name="radial_power_map",
        kind="matrix",
        summary="2D `(n_rods, n_rods)` matrix of per-rod power factors (for `radial_profile: custom`).",
        structure_hint="2D `(n_rods, n_rods)` matrix of numbers >= 0.",
        example="radial_power_map:\n  - [0.9, 1.0, 0.9]\n  - [1.0, 1.4, 1.0]\n  - [0.9, 1.0, 0.9]",
    ),
    "normalize_custom": FieldSpec(
        name="normalize_custom",
        kind="bool",
        summary="Normalizes `radial_power_map` to unit average over heated fuel rods.",
        default=False,
        example="normalize_custom: false",
    ),
}

OPERATING_CORE_FIELDS: dict[str, FieldSpec] = {
    **OPERATING_COMMON_FIELDS,
    "total_power": FieldSpec(
        name="total_power",
        kind="float",
        summary="Total thermal power of the core (or of the simulated sector if `is_full_core_power: false`).",
        quantity="power",
        unit_si="W",
        min_val=0.0,
        typical_range="3411 MW (BEAVRS 4-loop) or 160 MW (3×3 mini-core)",
        required_hint="always",
        example="total_power: 3411 MW   # or 3411.0e6 (SI in W)",
    ),
    "total_mass_flow": FieldSpec(
        name="total_mass_flow",
        kind="float",
        summary="Total inlet mass flow rate of the core (or of the sector if `is_full_core_flow: false`).",
        quantity="mass_flow",
        unit_si="kg/s",
        min_val=0.0,
        exclusive_min=True,
        typical_range="17400 kg/s (BEAVRS 4-loop) or 810 kg/s (3×3 mini-core)",
        required_hint="always",
        example="total_mass_flow: 17400 kg/s",
    ),
    "is_full_core_power": FieldSpec(
        name="is_full_core_power",
        kind="bool",
        summary="If true under `quarter` symmetry, automatically divides `total_power` by 4.",
        default=True,
        example="is_full_core_power: true",
    ),
    "is_full_core_flow": FieldSpec(
        name="is_full_core_flow",
        kind="bool",
        summary="If true under `quarter` symmetry, automatically divides `total_mass_flow` by 4.",
        default=True,
        example="is_full_core_flow: true",
    ),
    "radial_profile": FieldSpec(
        name="radial_profile",
        kind="enum",
        summary="Radial power distribution across the core fuel assemblies.",
        choices={
            "beavrs": "Typical BEAVRS 15×15 radial map (requires a 15×15 core)",
            "cosine": "Radial cosine profile scaled by `radial_peaking_factor`",
            "uniform": "Uniform power across all fuel assemblies",
            "custom": "Explicit per-assembly map specified in `assembly_power_map`",
        },
        default="cosine",
        example="radial_profile: beavrs",
    ),
    "radial_peaking_factor": FieldSpec(
        name="radial_peaking_factor",
        kind="float",
        summary="Radial peaking factor across assemblies when `radial_profile: cosine`.",
        min_val=1.0,
        typical_range="1.10 to 1.50",
        default=1.30,
        example="radial_peaking_factor: 1.30",
    ),
    "assembly_power_map": FieldSpec(
        name="assembly_power_map",
        kind="coord_map",
        summary="Per-assembly power factors (mapping `'ay,ax': factor` or 2D `(n_ay, n_ax)` matrix).",
        structure_hint="Mapping `'ay,ax': factor` or 2D `(n_ay, n_ax)` matrix with values >= 0.",
        example='assembly_power_map:\n  "7,8": 1.35\n  "7,7": 1.15',
    ),
    "intra_assembly_profile": FieldSpec(
        name="intra_assembly_profile",
        kind="enum",
        summary="Pin-by-pin power profile within assemblies using `pin_by_pin` fidelity.",
        choices={
            "uniform": "Uniform power across rods within an assembly (default)",
            "cosine": "Intra-assembly cosine profile scaled by `intra_peaking_factor`",
        },
        default="uniform",
        example="intra_assembly_profile: uniform",
    ),
    "intra_peaking_factor": FieldSpec(
        name="intra_peaking_factor",
        kind="float",
        summary="Intra-assembly peaking factor when `intra_assembly_profile: cosine`.",
        min_val=1.0,
        default=1.0,
        example="intra_peaking_factor: 1.15",
    ),
    "assembly_axial_profiles": FieldSpec(
        name="assembly_axial_profiles",
        kind="coord_map",
        summary="Custom axial profiles per assembly `'ay,ax': [f_0, ..., f_{n_z-1}]`.",
        structure_hint="Mapping `'ay,ax': list_of_n_z_factors`.",
        example='assembly_axial_profiles:\n  "7,8": [0.7, 1.0, 1.3, 1.0]',
    ),
    "assembly_t_inlet": FieldSpec(
        name="assembly_t_inlet",
        kind="coord_map",
        summary="Inlet temperature tilt per assembly `'ay,ax': T`.",
        structure_hint="Mapping `'ay,ax': temperature` (in K or with unit `C`).",
        example='assembly_t_inlet:\n  "7,8": 295 C',
    ),
    "assembly_flow_factors": FieldSpec(
        name="assembly_flow_factors",
        kind="coord_map",
        summary="Relative initial inlet flow distribution factors per assembly `'ay,ax': factor`.",
        structure_hint="Mapping `'ay,ax': factor >= 0`.",
        example='assembly_flow_factors:\n  "7,8": 0.95',
    ),
    "inlet_flow": FieldSpec(
        name="inlet_flow",
        kind="section",
        summary="Core inlet flow distribution generator (`uniform`, `imported`, or `center_deviation`).",
        example="inlet_flow:\n  mode: center_deviation\n  center_deviation_pct: 10.0\n  center_deviation_shape: linear",
    ),
}

OPERATING_PSBT_FIELDS: dict[str, FieldSpec] = {
    "pressure_out": OPERATING_COMMON_FIELDS["pressure_out"],
    "t_inlet": OPERATING_COMMON_FIELDS["t_inlet"],
    "mass_flux": OPERATING_BUNDLE_FIELDS["mass_flux"],
    "total_power": FieldSpec(
        name="total_power",
        kind="float",
        summary="Total thermal power applied to the PSBT subchannel/bundle.",
        quantity="power",
        unit_si="W",
        min_val=0.0,
        typical_range="60–90 kW (S1) or ~3 MW (B5)",
        example="total_power: 2990 kW   # or 2990.0e3 (SI in W)",
    ),
}

FLUID_FIELDS: dict[str, FieldSpec] = {
    "coolant": FieldSpec(
        name="coolant",
        kind="string",
        summary="Coolant medium (`light_water`, `heavy_water`, `custom_npz`, or feature-flagged single-phase CoolProp fluid).",
        default="light_water",
        example="coolant: light_water",
    ),
    "source": FieldSpec(
        name="source",
        kind="enum",
        summary="Source of the 2D (P, h) thermodynamic water table (`FluidTable2D`).",
        choices={
            "auto": "Loads `cache_path` if present; otherwise uses IAPWS-IF97 (CoolProp) with analytic fallback (default)",
            "iapws": "Requires real IAPWS-IF97 properties via CoolProp (or loads `cache_path`)",
            "analytic": "Smooth analytic table calibrated to PWR water (fast, no CoolProp)",
            "file": "Loads an existing `.npz` table directly from `cache_path`",
        },
        default="auto",
        example="source: auto",
    ),
    "cache_path": FieldSpec(
        name="cache_path",
        kind="path",
        summary="Path to a binary `.npz` file for `FluidTable2D` (for fast loading or cache saving).",
        structure_hint="Relative to the input YAML directory or absolute path.",
        default=None,
        example="cache_path: validation/psbt/data/iapws_psbt_full.npz",
    ),
    "constant_properties": FieldSpec(
        name="constant_properties",
        kind="bool",
        summary="If true with `source: analytic`, uses constant incompressible fluid (1D analytic verification).",
        default=False,
        example="constant_properties: false",
    ),
    "p_min": FieldSpec(
        name="p_min",
        kind="float",
        summary="Minimum pressure of the thermodynamic table grid (auto-adjusted if omitted).",
        quantity="pressure",
        unit_si="Pa",
        min_val=0.1e6,
        example="p_min: 12.0 MPa",
    ),
    "p_max": FieldSpec(
        name="p_max",
        kind="float",
        summary="Maximum pressure of the thermodynamic table grid.",
        quantity="pressure",
        unit_si="Pa",
        min_val=0.2e6,
        example="p_max: 17.5 MPa",
    ),
    "n_p": FieldSpec(
        name="n_p",
        kind="int",
        summary="Number of pressure points in the 2D table.",
        min_val=4,
        max_val=300,
        default=28,
        example="n_p: 28",
    ),
    "h_min": FieldSpec(
        name="h_min",
        kind="float",
        summary="Minimum specific enthalpy of the thermodynamic table.",
        quantity="enthalpy",
        unit_si="J/kg",
        min_val=0.0,
        example="h_min: 1.05 MJ/kg",
    ),
    "h_max": FieldSpec(
        name="h_max",
        kind="float",
        summary="Maximum specific enthalpy of the thermodynamic table.",
        quantity="enthalpy",
        unit_si="J/kg",
        min_val=0.1e6,
        example="h_max: 2.70 MJ/kg",
    ),
    "n_h": FieldSpec(
        name="n_h",
        kind="int",
        summary="Number of enthalpy points in the 2D table.",
        min_val=10,
        max_val=1000,
        default=166,
        example="n_h: 166",
    ),
}

FUEL_FIELDS: dict[str, FieldSpec] = {
    "enabled": FieldSpec(
        name="enabled",
        kind="bool",
        summary="Enables the 1D radial conduction solver in fuel rods (UO₂ + He gap + Zry-4).",
        default=True,
        example="enabled: true",
    ),
    "r_fuel": FieldSpec(
        name="r_fuel",
        kind="float",
        summary="Outer radius of the UO₂ pellet (scales automatically with `rod_diameter` if omitted).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        typical_range="4.095 mm (Westinghouse 17×17)",
        example="r_fuel: 4.095 mm",
    ),
    "r_clad_inner": FieldSpec(
        name="r_clad_inner",
        kind="float",
        summary="Inner radius of the Zircaloy-4 cladding (must be > `r_fuel` and < `r_clad_outer`).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        typical_range="4.180 mm (Westinghouse 17×17)",
        example="r_clad_inner: 4.180 mm",
    ),
    "r_clad_outer": FieldSpec(
        name="r_clad_outer",
        kind="float",
        summary="Outer radius of the cladding (default: `rod_diameter / 2`).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        typical_range="4.750 mm (Westinghouse 17×17)",
        example="r_clad_outer: 4.750 mm",
    ),
    "h_gap": FieldSpec(
        name="h_gap",
        kind="float",
        summary="Thermal conductance of the pellet–cladding helium gap.",
        quantity="htc",
        unit_si="W/(m²·K)",
        min_val=0.0,
        exclusive_min=True,
        typical_range="5000 to 15000 W/(m²·K) (default: 10000)",
        default=10000.0,
        example="h_gap: 10000 W/(m^2*K)",
    ),
    "n_fuel_rings": FieldSpec(
        name="n_fuel_rings",
        kind="int",
        summary="Number of radial finite-volume rings in the UO₂ pellet.",
        min_val=2,
        max_val=60,
        default=10,
        example="n_fuel_rings: 10",
    ),
    "n_clad_rings": FieldSpec(
        name="n_clad_rings",
        kind="int",
        summary="Number of radial rings in the Zircaloy-4 cladding.",
        min_val=1,
        max_val=30,
        default=3,
        example="n_clad_rings: 3",
    ),
    "constant_k": FieldSpec(
        name="constant_k",
        kind="bool",
        summary="Uses constant conductivities `k_fuel_const`/`k_clad_const` instead of Fink/MATPRO (verification).",
        default=False,
        example="constant_k: false",
    ),
    "k_fuel_const": FieldSpec(
        name="k_fuel_const",
        kind="float",
        summary="Constant UO₂ thermal conductivity used when `constant_k: true`.",
        quantity="conductivity",
        unit_si="W/(m·K)",
        min_val=0.0,
        exclusive_min=True,
        default=3.0,
        example="k_fuel_const: 3.0",
    ),
    "k_clad_const": FieldSpec(
        name="k_clad_const",
        kind="float",
        summary="Constant cladding thermal conductivity used when `constant_k: true`.",
        quantity="conductivity",
        unit_si="W/(m·K)",
        min_val=0.0,
        exclusive_min=True,
        default=16.0,
        example="k_clad_const: 16.0",
    ),
    "preset": FieldSpec(
        name="preset",
        kind="str",
        summary="Rod preset loaded from `materials.yaml` (e.g., `vera_17x17`, `beavrs_17x17`, `psbt_heater_uniform`).",
        example="preset: vera_17x17",
    ),
    "fuel_material": FieldSpec(
        name="fuel_material",
        kind="str",
        summary="Fuel material key in `materials.yaml` (e.g., `uo2_95td`, `uo2_100td`, `mox_95td`, `u3si2`).",
        default="uo2_95td",
        example="fuel_material: uo2_95td",
    ),
    "clad_material": FieldSpec(
        name="clad_material",
        kind="str",
        summary="Cladding material key in `materials.yaml` (e.g., `zircaloy_4`, `zirlo`, `m5`, `fecral`, `ss316`).",
        default="zircaloy_4",
        example="clad_material: zircaloy_4",
    ),
    "fuel_porosity": FieldSpec(
        name="fuel_porosity",
        kind="float",
        summary="Optional override of fractional porosity `p` in [0, 0.5) for ceramic fuels (Maxwell-Eucken).",
        min_val=0.0,
        max_val=0.5,
        exclusive_max=True,
        example="fuel_porosity: 0.05",
    ),
    "burnup": FieldSpec(
        name="burnup",
        kind="float",
        summary="Optional uniform local fuel burnup for burnup-degraded conductivity k(T, B) [J/kgHM or MWd/kg].",
        quantity="burnup",
        unit_si="J/kg",
        min_val=0.0,
        default=0.0,
        example="burnup: 20 MWd/kg",
    ),
    "materials_db": FieldSpec(
        name="materials_db",
        kind="path",
        summary="Optional path to a custom YAML file extending or overriding `materials.yaml`.",
        example="materials_db: custom_materials.yaml",
    ),
    "rod_type": FieldSpec(
        name="rod_type",
        kind="enum",
        summary="1D radial rod type: PWR pellet (`pwr_pellet`) or hollow/insulated electric heater tube (`heater_tube`, e.g., PSBT).",
        choices={"pwr_pellet": "UO₂/MOX pellet + gap + cladding.", "heater_tube": "Inconel/steel heater tube + optional internal insulator."},
        default="pwr_pellet",
        example="rod_type: heater_tube",
    ),
    "insulator_material": FieldSpec(
        name="insulator_material",
        kind="str",
        summary="Internal insulator material key in `materials.yaml` for `rod_type: heater_tube` (e.g., `boron_nitride`, `alumina`).",
        example="insulator_material: boron_nitride",
    ),
    "n_insulator_rings": FieldSpec(
        name="n_insulator_rings",
        kind="int",
        summary="Number of radial rings in the internal insulator (`rod_type: heater_tube`; `0` = adiabatic hollow tube).",
        min_val=0,
        max_val=30,
        default=0,
        example="n_insulator_rings: 4",
    ),
    "r_inner_insulator": FieldSpec(
        name="r_inner_insulator",
        kind="float",
        summary="Inner insulator radius in `heater_tube` (`0.0` = solid fill to centerline).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        default=0.0,
        example="r_inner_insulator: 0.0",
    ),
    "wall_thickness_z": FieldSpec(
        name="wall_thickness_z",
        kind="list",
        summary="Optional list of wall thicknesses per axial plane `n_z` for variable heater tubes (e.g., PSBT cosine).",
        structure_hint="List of lengths in SI (`m`) or unit strings (e.g., `0.65 mm`).",
        example="wall_thickness_z: [0.65 mm, 0.55 mm, ...]",
    ),
}

CORE_ASSEMBLY_TYPE_FIELDS["fuel"] = FieldSpec(
    name="fuel",
    kind="section",
    summary=(
        "1D radial rod parameters specific to this assembly type "
        "(e.g., distinct pellet/cladding radii or degraded `h_gap` in anomalous fuel)."
    ),
    children=FUEL_FIELDS,
    example="fuel:\n  r_fuel: 3.922 mm\n  r_clad_inner: 4.001 mm\n  r_clad_outer: 4.572 mm\n  h_gap: 5000 W/(m^2*K)",
)

SOLVER_FIELDS: dict[str, FieldSpec] = {
    "max_outer_iter": FieldSpec(
        name="max_outer_iter",
        kind="int",
        summary="Maximum number of outer SIMPLE iterations.",
        min_val=1,
        max_val=5000,
        typical_range="80 to 300 iterations",
        default=200,
        example="max_outer_iter: 200",
    ),
    "tol_pressure": FieldSpec(
        name="tol_pressure",
        kind="float",
        summary="Relative convergence criterion for the pressure correction P'.",
        min_val=0.0,
        exclusive_min=True,
        typical_range="1e-8 to 1e-6",
        default=1.0e-7,
        example="tol_pressure: 1.0e-7",
    ),
    "tol_enthalpy": FieldSpec(
        name="tol_enthalpy",
        kind="float",
        summary="Relative convergence criterion for the enthalpy field h.",
        min_val=0.0,
        exclusive_min=True,
        typical_range="1e-8 to 1e-6",
        default=1.0e-7,
        example="tol_enthalpy: 1.0e-7",
    ),
    "relax_axial_flow": FieldSpec(
        name="relax_axial_flow",
        kind="float",
        summary="Under-relaxation factor for axial mass flow rate m_dot.",
        min_val=0.0,
        max_val=1.0,
        exclusive_min=True,
        typical_range="0.4 to 0.8",
        default=0.7,
        example="relax_axial_flow: 0.7",
    ),
    "relax_crossflow": FieldSpec(
        name="relax_crossflow",
        kind="float",
        summary="Under-relaxation factor for lateral crossflow w'_g.",
        min_val=0.0,
        max_val=1.0,
        exclusive_min=True,
        typical_range="0.3 to 0.6",
        default=0.5,
        example="relax_crossflow: 0.5",
    ),
    "relax_pressure": FieldSpec(
        name="relax_pressure",
        kind="float",
        summary="Under-relaxation factor for pressure correction P'.",
        min_val=0.0,
        max_val=1.0,
        exclusive_min=True,
        typical_range="0.3 to 0.6",
        default=0.5,
        example="relax_pressure: 0.5",
    ),
    "beta_mixing": FieldSpec(
        name="beta_mixing",
        kind="float",
        summary="Bare-bundle lateral turbulent mixing coefficient β.",
        min_val=0.0,
        typical_range="0.005 to 0.06 (typical PWR: 0.01; PSBT A1: 0.06)",
        default=0.01,
        example="beta_mixing: 0.01",
    ),
    "k_lateral": FieldSpec(
        name="k_lateral",
        kind="float",
        summary="Lateral crossflow loss coefficient K_G across gaps.",
        min_val=0.0,
        exclusive_min=True,
        typical_range="0.5 (CTF/COBRA default)",
        default=0.5,
        example="k_lateral: 0.5",
    ),
    "f_turb_momentum": FieldSpec(
        name="f_turb_momentum",
        kind="float",
        summary="Efficiency factor f_T for turbulent axial momentum exchange.",
        min_val=0.0,
        max_val=2.0,
        default=0.5,
        example="f_turb_momentum: 0.5",
    ),
    "gravity": FieldSpec(
        name="gravity",
        kind="float",
        summary="Axial gravitational acceleration g₀ (0.0 disables the hydrostatic term).",
        quantity="acceleration",
        unit_si="m/s²",
        min_val=0.0,
        default=9.80665,
        example="gravity: 9.80665",
    ),
    "friction_model": FieldSpec(
        name="friction_model",
        kind="enum",
        summary="Single-phase wall Darcy friction correlation f(Re) (resolved via ModelRegistry).",
        model_category="friction",
        default="mcadams",
        example="friction_model: mcadams",
    ),
    "heat_transfer_model": FieldSpec(
        name="heat_transfer_model",
        kind="enum",
        summary="Single-phase convective heat transfer correlation h_conv (resolved via ModelRegistry).",
        model_category="heat_transfer",
        default="dittus_boelter",
        example="heat_transfer_model: dittus_boelter",
    ),
    "boiling_htc_model": FieldSpec(
        name="boiling_htc_model",
        kind="enum",
        summary="Nucleate boiling wall superheat correlation Delta T_sat(q'', P) (resolved via ModelRegistry).",
        model_category="boiling_heat_transfer",
        default="thom",
        example="boiling_htc_model: thom",
    ),
    "two_phase": FieldSpec(
        name="two_phase",
        kind="bool",
        summary="Enables two-phase flow closures (void fraction, two-phase friction, nucleate boiling, and CHF/DNBR).",
        default=True,
        example="two_phase: true",
    ),
    "void_model": FieldSpec(
        name="void_model",
        kind="enum",
        summary="Void fraction correlation α(x) for two-phase flow (resolved via ModelRegistry).",
        model_category="void_fraction",
        default="chexal_lellouche",
        example="void_model: chexal_lellouche",
    ),
    "subcooled_boiling": FieldSpec(
        name="subcooled_boiling",
        kind="bool",
        summary="Enables subcooled boiling (NVG point + Levy true-quality profile).",
        default=True,
        example="subcooled_boiling: true",
    ),
    "subcooled_boiling_model": FieldSpec(
        name="subcooled_boiling_model",
        kind="enum",
        summary="Net Vapor Generation (NVG) bubble-departure criterion for subcooled boiling (resolved via ModelRegistry).",
        model_category="subcooled_boiling",
        default="bowring",
        example="subcooled_boiling_model: bowring",
    ),
    "two_phase_friction_model": FieldSpec(
        name="two_phase_friction_model",
        kind="enum",
        summary="Two-phase wall friction multiplier correlation phi_lo^2 (resolved via ModelRegistry).",
        model_category="two_phase_friction",
        default="muller_steinhagen_heck",
        example="two_phase_friction_model: muller_steinhagen_heck",
    ),
    "two_phase_mixing_model": FieldSpec(
        name="two_phase_mixing_model",
        kind="enum",
        summary="Two-phase multiplier Θ_TP for lateral turbulent mixing (resolved via ModelRegistry).",
        model_category="two_phase_mixing",
        default="beus",
        example="two_phase_mixing_model: beus",
    ),
    "beus_theta_m": FieldSpec(
        name="beus_theta_m",
        kind="float",
        summary="Dimensionless peak Θ_M of the Beus two-phase mixing multiplier.",
        min_val=1.0,
        max_val=20.0,
        typical_range="3.0 to 6.0 (default: 5.0)",
        default=5.0,
        example="beus_theta_m: 5.0",
    ),
    "void_drift_model": FieldSpec(
        name="void_drift_model",
        kind="enum",
        summary="Preferential void-drift model between subchannels of different sizes (resolved via ModelRegistry).",
        model_category="void_drift",
        default="none",
        example="void_drift_model: none",
    ),
    "void_drift_km": FieldSpec(
        name="void_drift_km",
        kind="float",
        summary="Empirical constant K_M for the Lahey & Moody (1977) EMVD void-drift model.",
        min_val=0.0,
        max_val=10.0,
        typical_range="1.2 to 1.6 (default: 1.4)",
        default=1.4,
        example="void_drift_km: 1.4",
    ),
    "chf_model": FieldSpec(
        name="chf_model",
        kind="enum",
        summary="Critical Heat Flux (CHF) correlation for DNBR margin evaluation (resolved via ModelRegistry).",
        model_category="chf",
        default="epri",
        example="chf_model: epri",
    ),
    "epri_cold_wall": FieldSpec(
        name="epri_cold_wall",
        kind="bool",
        summary="Applies cold-wall factors (F_A, F_C) in the EPRI-1 CHF correlation.",
        default=False,
        example="epri_cold_wall: false",
    ),
    "epri_grid_factor": FieldSpec(
        name="epri_grid_factor",
        kind="bool",
        summary="Applies explicit grid factor F_g in the EPRI-1 CHF correlation.",
        default=False,
        example="epri_grid_factor: false",
    ),
    "vane_crossflow_mode": FieldSpec(
        name="vane_crossflow_mode",
        kind="enum",
        summary="Coupling mode for directed crossflow induced by spacer-grid mixing vanes.",
        choices={
            "momentum": "Physical deflection source in lateral momentum coupled to SIMPLE (conservative)",
            "thermal": "Directed thermal exchange (divergence-free projection) without altering P' (didactic)",
        },
        default="momentum",
        example="vane_crossflow_mode: momentum",
    ),
    "inlet_bc_mode": FieldSpec(
        name="inlet_bc_mode",
        kind="enum",
        summary="Hydraulic boundary condition at the inlet plane (z = 0).",
        choices={
            "mass_flow": "Mass flow rate prescribed directly in each subchannel at the inlet",
            "uniform_pressure": "Uniform-pressure lower plenum equalizing ΔP across channels and bypass",
        },
        default="mass_flow",
        example="inlet_bc_mode: uniform_pressure",
    ),
    "relax_inlet_flow": FieldSpec(
        name="relax_inlet_flow",
        kind="float",
        summary="Under-relaxation for iterative inlet flow redistribution in `uniform_pressure` mode.",
        min_val=0.0,
        max_val=1.0,
        exclusive_min=True,
        default=0.5,
        example="relax_inlet_flow: 0.5",
    ),
    "linear_solver": FieldSpec(
        name="linear_solver",
        kind="enum",
        summary="Linear solver for the sparse SPD pressure-correction system P'.",
        choices={
            "auto": "Automatically selects `direct` (small meshes) or `pcg_2level` (large cores)",
            "direct": "Direct sparse SuperLU factorization (ideal up to ~12k unknowns)",
            "pcg_ssor": "Preconditioned Conjugate Gradient (PCG) with SSOR",
            "pcg_2level": "Parallel matrix-free PCG with 2-level preconditioner (Line-TDMA + Galerkin)",
            "pcg_pyamg": "PCG with AMG preconditioner via optional `pyamg` (auto-fallback to 2-level)",
        },
        default="auto",
        example="linear_solver: auto",
    ),
    "parallel": FieldSpec(
        name="parallel",
        kind="bool",
        summary="Enables Numba parallelism (`prange`) in momentum, energy, and rod kernels above 64 channels.",
        default=True,
        example="parallel: true",
    ),
    "direct_solver_max_unknowns": FieldSpec(
        name="direct_solver_max_unknowns",
        kind="int",
        summary="Maximum unknown count allowed for the direct SuperLU solver (guard against RAM blow-up).",
        min_val=100,
        max_val=200000,
        default=12000,
        example="direct_solver_max_unknowns: 12000",
    ),
}

PARALLEL_MPI_FIELDS: dict[str, FieldSpec] = {
    "enabled": FieldSpec(
        name="enabled",
        kind="bool",
        summary="Explicitly enables distributed OpenMPI execution (`mpi4py`). Auto-enabled when `ranks > 1` or launched via `mpirun`.",
        default=False,
        example="enabled: true",
    ),
    "ranks": FieldSpec(
        name="ranks",
        kind="int",
        summary="Target number of OpenMPI processes (`-np`).",
        min_val=1,
        max_val=131072,
        default=1,
        example="ranks: 4",
    ),
    "partitioner": FieldSpec(
        name="partitioner",
        kind="enum",
        summary="Lateral 2D subchannel graph partitioning strategy across MPI ranks.",
        choices={
            "auto": "Assembly-aligned `coarse_group` on cores, balanced `graph_bfs` on bundles",
            "coarse_group": "Assigns complete coarse groups / assemblies with load balancing",
            "graph_bfs": "Balanced deterministic BFS wavefront partitioning minimizing gap cut",
            "contiguous": "Simple equal contiguous channel index blocks",
            "metis": "Optional multilevel graph partitioning via `pymetis` (auto-fallback to `graph_bfs`)",
        },
        default="auto",
        example="partitioner: auto",
    ),
    "launcher": FieldSpec(
        name="launcher",
        kind="enum",
        summary="MPI launcher used for auto-launch, OpenMC MPI, and Dakota MPI runs.",
        choices={
            "auto": "Detects SLURM `srun`, native `mpirun`/`mpiexec`, or Windows WSL `mpirun`",
            "mpirun": "OpenMPI `mpirun`",
            "mpiexec": "Standard `mpiexec`",
            "srun": "SLURM `srun`",
            "wsl_mpirun": "OpenMPI `mpirun` inside Windows Subsystem for Linux (WSL)",
        },
        default="auto",
        example="launcher: auto",
    ),
    "executable": FieldSpec(
        name="executable",
        kind="path",
        summary="Optional explicit path to the `mpirun`/`mpiexec`/`srun` executable.",
        default=None,
        example="executable: /usr/bin/mpirun",
    ),
    "wsl_distro": FieldSpec(
        name="wsl_distro",
        kind="string",
        summary="Optional WSL distribution name on Windows (e.g., `Ubuntu`).",
        default=None,
        example="wsl_distro: Ubuntu",
    ),
    "hostfile": FieldSpec(
        name="hostfile",
        kind="path",
        summary="Optional OpenMPI `--hostfile` / machinefile for multi-node distributed execution.",
        default=None,
        example="hostfile: ./hosts.txt",
    ),
    "map_by": FieldSpec(
        name="map_by",
        kind="string",
        summary="Optional OpenMPI `--map-by` placement policy (e.g., `socket`, `numa`, `node`, `ppr:4:node`).",
        default=None,
        example="map_by: socket",
    ),
    "bind_to": FieldSpec(
        name="bind_to",
        kind="string",
        summary="Optional OpenMPI `--bind-to` affinity policy (e.g., `core`, `socket`, `numa`, `none`).",
        default=None,
        example="bind_to: core",
    ),
    "oversubscribe": FieldSpec(
        name="oversubscribe",
        kind="bool",
        summary="Passes `--oversubscribe` to OpenMPI to allow more ranks than physical cores.",
        default=False,
        example="oversubscribe: false",
    ),
    "extra_args": FieldSpec(
        name="extra_args",
        kind="list",
        summary="Optional list of extra CLI flags forwarded to `mpirun`/`srun`.",
        structure_hint="YAML list of strings, e.g. `['--mca', 'btl_vader_single_copy_mechanism', 'none']`.",
        example='extra_args: ["--report-bindings"]',
    ),
    "auto_launch": FieldSpec(
        name="auto_launch",
        kind="bool",
        summary="When true and invoked outside `mpirun`, CLI automatically relaunches under OpenMPI.",
        default=False,
        example="auto_launch: false",
    ),
    "vtk_distributed": FieldSpec(
        name="vtk_distributed",
        kind="bool",
        summary="When true in MPI runs (`ranks > 1`), writes per-rank `.vtu` pieces + master `.pvtu` instead of gathering VTK on Rank 0.",
        default=False,
        example="vtk_distributed: false",
    ),
    "openmc_mpi": FieldSpec(
        name="openmc_mpi",
        kind="bool",
        summary="Launches OpenMC transport via OpenMPI (`mpirun -np <ranks> openmc -s <threads>`).",
        default=False,
        example="openmc_mpi: true",
    ),
    "openmc_ranks": FieldSpec(
        name="openmc_ranks",
        kind="int",
        summary="Optional MPI rank override for OpenMC transport (defaults to `parallel.mpi.ranks`).",
        min_val=1,
        max_val=131072,
        default=None,
        example="openmc_ranks: 8",
    ),
    "dakota_mpi": FieldSpec(
        name="dakota_mpi",
        kind="bool",
        summary="Distributes Dakota/native optimization evaluations across OpenMPI worker ranks.",
        default=False,
        example="dakota_mpi: true",
    ),
}

PARALLEL_FIELDS: dict[str, FieldSpec] = {
    "mode": FieldSpec(
        name="mode",
        kind="enum",
        summary="Top-level parallel execution mode (local threads, distributed OpenMPI, or hybrid).",
        choices={
            "auto": "Uses local Numba `prange` threads; automatically activates MPI if launched under `mpirun`",
            "serial": "Forces single-thread, single-process execution",
            "local": "Shared-memory local parallelism via Numba `prange` threads",
            "mpi": "Distributed-memory domain decomposition via OpenMPI (`mpi4py`, 1 thread/rank unless `threads` is set)",
            "hybrid": "Hybrid OpenMPI (`ranks`) × shared-memory Numba/OpenMP (`threads`) execution",
        },
        default="auto",
        example="mode: hybrid",
    ),
    "threads": FieldSpec(
        name="threads",
        kind="int",
        summary="Number of local Numba/OpenMP threads per process/rank (`null` = auto CPU/ranks).",
        min_val=1,
        max_val=1024,
        default=None,
        example="threads: 4",
    ),
    "threading_layer": FieldSpec(
        name="threading_layer",
        kind="enum",
        summary="Numba shared-memory threading layer backend.",
        choices={
            "default": "Numba automatic default layer",
            "workqueue": "Built-in lightweight lock-free workqueue",
            "omp": "OpenMP threading layer",
            "tbb": "Intel TBB threading layer (if installed)",
        },
        default="default",
        example="threading_layer: default",
    ),
    "min_channels_parallel": FieldSpec(
        name="min_channels_parallel",
        kind="int",
        summary="Minimum local owned subchannel count required to activate Numba `prange` loops.",
        min_val=1,
        max_val=100000,
        default=64,
        example="min_channels_parallel: 64",
    ),
    "min_rods_parallel": FieldSpec(
        name="min_rods_parallel",
        kind="int",
        summary="Minimum local rod count required to activate Numba `prange` 1D fuel conduction.",
        min_val=1,
        max_val=100000,
        default=64,
        example="min_rods_parallel: 64",
    ),
    "guard_blas_threads": FieldSpec(
        name="guard_blas_threads",
        kind="bool",
        summary="Clamps `OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS`/`MKL_NUM_THREADS` to prevent thread oversubscription.",
        default=True,
        example="guard_blas_threads: true",
    ),
    "mpi": FieldSpec(
        name="mpi",
        kind="section",
        summary="Distributed OpenMPI (`mpi4py`) settings: ranks, partitioner, launcher, affinity, WSL, `.pvtu`, OpenMC/Dakota MPI.",
        children=PARALLEL_MPI_FIELDS,
        example="mpi:\n  enabled: true\n  ranks: 4\n  partitioner: auto",
    ),
}

LIMITS_FIELDS: dict[str, FieldSpec] = {
    "dnbr_min": FieldSpec(
        name="dnbr_min",
        kind="float",
        summary="Minimum allowable design limit for the DNBR margin.",
        min_val=0.0,
        exclusive_min=True,
        typical_range="1.30 (typical PWR W-3/EPRI)",
        default=1.30,
        example="dnbr_min: 1.30",
    ),
    "t_fuel_centerline_max": FieldSpec(
        name="t_fuel_centerline_max",
        kind="float",
        summary="Maximum allowable UO₂ pellet centerline temperature.",
        quantity="temperature",
        unit_si="K",
        min_val=273.15,
        exclusive_min=True,
        typical_range="2800 K (~2527 °C)",
        default=2800.0,
        example="t_fuel_centerline_max: 2800 K",
    ),
    "t_clad_outer_max": FieldSpec(
        name="t_clad_outer_max",
        kind="float",
        summary="Maximum allowable Zry-4 cladding outer surface temperature.",
        quantity="temperature",
        unit_si="K",
        min_val=273.15,
        exclusive_min=True,
        typical_range="650 K (~377 °C)",
        default=650.0,
        example="t_clad_outer_max: 650 K",
    ),
    "delta_p_max": FieldSpec(
        name="delta_p_max",
        kind="float",
        summary="Maximum allowable total pressure drop across the core/assembly.",
        quantity="pressure",
        unit_si="Pa",
        min_val=0.0,
        exclusive_min=True,
        typical_range="300 kPa (300000 Pa)",
        default=300.0e3,
        example="delta_p_max: 300 kPa",
    ),
    "max_void_limit": FieldSpec(
        name="max_void_limit",
        kind="float",
        summary="Maximum allowable flow void fraction.",
        min_val=0.0,
        max_val=1.0,
        exclusive_min=True,
        default=0.70,
        example="max_void_limit: 0.70",
    ),
    "max_velocity": FieldSpec(
        name="max_velocity",
        kind="float",
        summary="Maximum allowable axial coolant velocity.",
        quantity="velocity",
        unit_si="m/s",
        min_val=0.0,
        exclusive_min=True,
        default=8.0,
        example="max_velocity: 8.0 m/s",
    ),
}

OUTPUTS_FIELDS: dict[str, FieldSpec] = {
    "directory": FieldSpec(
        name="directory",
        kind="path",
        summary="Directory where exported files (JSON, CSV, VTK) are saved.",
        structure_hint="Relative to the input YAML directory or absolute path.",
        default="results",
        example="directory: results/case_3x3",
    ),
    "prefix": FieldSpec(
        name="prefix",
        kind="string",
        summary="Prefix for generated output files (defaults to `case.name`).",
        default=None,
        example="prefix: pwr_3x3",
    ),
    "summary_json": FieldSpec(
        name="summary_json",
        kind="bool",
        summary="Exports structured `<prefix>_summary.json` summary with KPIs, margins, and conservation.",
        default=True,
        example="summary_json: true",
    ),
    "outlet_csv": FieldSpec(
        name="outlet_csv",
        kind="bool",
        summary="Exports outlet CSV table per subchannel (or per-assembly summary in `core` mode).",
        default=True,
        example="outlet_csv: true",
    ),
    "axial_csv": FieldSpec(
        name="axial_csv",
        kind="bool",
        summary="Exports hot-channel axial profile CSV (`z`, `T`, `h`, `P`, `alpha`, `DNBR`, `u`).",
        default=True,
        example="axial_csv: true",
    ),
    "vtk": FieldSpec(
        name="vtk",
        kind="bool",
        summary="Exports 3D `.vtu` mesh and `.vtm` multiblock in `vtk/` for ParaView (default: true; use `vtk: false` or `--no-vtk` to disable).",
        default=True,
        example="vtk: true",
    ),
    "vtk_binary": FieldSpec(
        name="vtk_binary",
        kind="bool",
        summary="Uses base64 binary VTK XML encoding (faster and more compact in ParaView).",
        default=True,
        example="vtk_binary: true",
    ),
    "vtk_fuel_rods": FieldSpec(
        name="vtk_fuel_rods",
        kind="bool",
        summary="Also exports the 3D `.vtu` mesh for fuel rods when `vtk: true` in `bundle` mode.",
        default=True,
        example="vtk_fuel_rods: true",
    ),
    "print_summary": FieldSpec(
        name="print_summary",
        kind="bool",
        summary="Prints the summary report to the terminal when run via CLI.",
        default=True,
        example="print_summary: true",
    ),
    "timeseries_csv": FieldSpec(
        name="timeseries_csv",
        kind="bool",
        summary="Exports `<prefix>_timeseries.csv` with per-step scalar KPIs in transient mode.",
        default=True,
        example="timeseries_csv: true",
    ),
    "vtk_pvd": FieldSpec(
        name="vtk_pvd",
        kind="bool",
        summary="Exports ParaView `<prefix>.pvd` collection referencing `.vtu` frames in transient mode.",
        default=False,
        example="vtk_pvd: true",
    ),
    "vtk_interval": FieldSpec(
        name="vtk_interval",
        kind="float",
        summary="Time interval between `.vtu` frames in the `.pvd` collection (default: snapshot cadence).",
        quantity="time",
        unit_si="s",
        min_val=0.0,
        exclusive_min=True,
        example="vtk_interval: 1.0 s",
    ),
    "checkpoint_interval": FieldSpec(
        name="checkpoint_interval",
        kind="float",
        summary="Time interval for saving atomic checkpoints `<prefix>_ckpt_XXXX.npz`.",
        quantity="time",
        unit_si="s",
        min_val=0.0,
        exclusive_min=True,
        example="checkpoint_interval: 5.0 s",
    ),
}

DECAY_HEAT_FIELDS: dict[str, FieldSpec] = {
    "enabled": FieldSpec(
        name="enabled",
        kind="bool",
        summary="Enables the dynamic decay-heat model (ANSI/ANS-5.1 + optional U-239/Np-239 chain).",
        default=False,
        example="enabled: true",
    ),
    "preset": FieldSpec(
        name="preset",
        kind="str",
        summary="Preset name in `kinetics.yaml` (`ans51_1979_u235_thermal`, `ans73_11g`).",
        default="ans51_1979_u235_thermal",
        example="preset: ans51_1979_u235_thermal",
    ),
    "operating_time_s": FieldSpec(
        name="operating_time_s",
        kind="float",
        summary="Prior operating time at nominal power for initial equilibrium (supports `inf`).",
        quantity="time",
        unit_si="s",
        min_val=0.0,
        default=3.1536e7,
        example="operating_time_s: 365 d",
    ),
    "safety_factor": FieldSpec(
        name="safety_factor",
        kind="float",
        summary="Conservative multiplicative factor on decay heat (e.g., `1.0` nominal, `1.2` App. K).",
        min_val=0.0,
        default=1.0,
        example="safety_factor: 1.0",
    ),
    "include_actinides": FieldSpec(
        name="include_actinides",
        kind="bool",
        summary="Includes the U-238 capture chain (`U-239 -> Np-239`).",
        default=True,
        example="include_actinides: true",
    ),
    "capture_ratio": FieldSpec(
        name="capture_ratio",
        kind="float",
        summary="Capture ratio R = U-238 captures / fissions (database default: `0.6`).",
        min_val=0.0,
        example="capture_ratio: 0.6",
    ),
}

KINETICS_FIELDS: dict[str, FieldSpec] = {
    "enabled": FieldSpec(
        name="enabled",
        kind="bool",
        summary="Enables 0D point kinetics (6 delayed-neutron groups). Mutually exclusive with `power`/`power_factor`/`power_3d_file`.",
        default=False,
        example="enabled: true",
    ),
    "preset": FieldSpec(
        name="preset",
        kind="str",
        summary="Delayed-neutron preset in `kinetics.yaml` (`u235_thermal_keepin`, `pu239_thermal_keepin`, `pwr_uo2_boc`, `pwr_uo2_eoc`).",
        default="pwr_uo2_boc",
        example="preset: pwr_uo2_boc",
    ),
    "lambda_gen": FieldSpec(
        name="lambda_gen",
        kind="float",
        summary="Optional override of prompt neutron generation time `Λ` [s].",
        quantity="time",
        unit_si="s",
        min_val=0.0,
        exclusive_min=True,
        example="lambda_gen: 2.0e-5 s",
    ),
    "alpha_doppler": FieldSpec(
        name="alpha_doppler",
        kind="float",
        summary="Doppler reactivity coefficient `α_D` [dk/k/K] (or `pcm/K`).",
        quantity="reactivity_per_temp",
        unit_si="dk/k/K",
        default=0.0,
        example="alpha_doppler: -3.0 pcm/K",
    ),
    "alpha_moderator": FieldSpec(
        name="alpha_moderator",
        kind="float",
        summary="Moderator temperature coefficient `α_M` [dk/k/K] (or `pcm/K`).",
        quantity="reactivity_per_temp",
        unit_si="dk/k/K",
        default=0.0,
        example="alpha_moderator: -10.0 pcm/K",
    ),
    "alpha_density": FieldSpec(
        name="alpha_density",
        kind="float",
        summary="Moderator density coefficient `α_ρ` [dk/k/(kg/m³)].",
        quantity="reactivity_per_density",
        unit_si="dk/k/(kg/m³)",
        default=0.0,
        example="alpha_density: 0.0",
    ),
    "rho_ext": FieldSpec(
        name="rho_ext",
        kind="any",
        summary="External reactivity schedule (`dk/k`, `pcm`, or `$`/`dollar` scaled by `β_eff`).",
        structure_hint="Scalar, list `[[t, val], ...]`, dict `{points|file, interpolation}`, or CSV path.",
        example="rho_ext:\n  - [0.0, 0 pcm]\n  - [0.2, 200 pcm]",
    ),
}

TRANSIENT_FIELDS: dict[str, FieldSpec] = {
    "enabled": FieldSpec(
        name="enabled",
        kind="bool",
        summary="Enables implicit transient simulation mode (`dt > 0`).",
        default=True,
        example="enabled: true",
    ),
    "t_start": FieldSpec(
        name="t_start",
        kind="float",
        summary="Start time of the transient.",
        quantity="time",
        unit_si="s",
        default=0.0,
        example="t_start: 0.0 s",
    ),
    "t_end": FieldSpec(
        name="t_end",
        kind="float",
        summary="End time of the transient (`t_end > t_start`).",
        quantity="time",
        unit_si="s",
        default=10.0,
        example="t_end: 10.0 s",
    ),
    "dt": FieldSpec(
        name="dt",
        kind="float",
        summary="Nominal Backward Euler time step (`dt > 0`).",
        quantity="time",
        unit_si="s",
        min_val=0.0,
        exclusive_min=True,
        default=0.25,
        example="dt: 0.25 s",
    ),
    "dt_min": FieldSpec(
        name="dt_min",
        kind="float",
        summary="Minimum allowed step size during automatic sub-stepping.",
        quantity="time",
        unit_si="s",
        min_val=0.0,
        exclusive_min=True,
        default=1.0e-5,
        example="dt_min: 1.0e-5 s",
    ),
    "dt_max": FieldSpec(
        name="dt_max",
        kind="float",
        summary="Optional maximum step size during automatic sub-stepping.",
        quantity="time",
        unit_si="s",
        min_val=0.0,
        exclusive_min=True,
        example="dt_max: 0.5 s",
    ),
    "auto_substep": FieldSpec(
        name="auto_substep",
        kind="bool",
        summary="Enables automatic `dt` halving on failure or non-convergence.",
        default=True,
        example="auto_substep: true",
    ),
    "max_picard": FieldSpec(
        name="max_picard",
        kind="int",
        summary="Maximum Picard iterations `kinetics ↔ rod ↔ fluid` per time step.",
        min_val=1,
        max_val=200,
        default=20,
        example="max_picard: 20",
    ),
    "tol_t_clad": FieldSpec(
        name="tol_t_clad",
        kind="float",
        summary="Picard convergence tolerance on `max |ΔT_clad|` [K].",
        min_val=0.0,
        exclusive_min=True,
        default=1.0e-4,
        example="tol_t_clad: 1.0e-4",
    ),
    "tol_q_wall": FieldSpec(
        name="tol_q_wall",
        kind="float",
        summary="Relative Picard convergence tolerance on `q'_wall`.",
        min_val=0.0,
        exclusive_min=True,
        default=1.0e-6,
        example="tol_q_wall: 1.0e-6",
    ),
    "relax_q_wall": FieldSpec(
        name="relax_q_wall",
        kind="float",
        summary="Under-relaxation factor on `q'_wall` in the Picard loop `(0, 1]`.",
        min_val=0.0,
        exclusive_min=True,
        max_val=1.0,
        default=1.0,
        example="relax_q_wall: 1.0",
    ),
    "relax_rho": FieldSpec(
        name="relax_rho",
        kind="float",
        summary="Under-relaxation factor on `rho` in two-phase transient mode `(0, 1]`.",
        min_val=0.0,
        exclusive_min=True,
        max_val=1.0,
        default=0.7,
        example="relax_rho: 0.7",
    ),
    "compressibility_stab": FieldSpec(
        name="compressibility_stab",
        kind="bool",
        summary="Enables stabilization `d_comp = V max(∂ρ/∂P, 0) / Δt` during early outer iterations.",
        default=True,
        example="compressibility_stab: true",
    ),
    "init_checkpoint": FieldSpec(
        name="init_checkpoint",
        kind="path",
        summary="Optional initial `.npz` checkpoint path instead of solving steady state at `t_start`.",
        example="init_checkpoint: ckpt_0000.npz",
    ),
    "interpolation": FieldSpec(
        name="interpolation",
        kind="enum",
        summary="Default interpolation method for time-dependent curves.",
        choices={"linear": "Piecewise linear.", "step": "Step (zero-order hold)."},
        default="linear",
        example="interpolation: linear",
    ),
    "power": FieldSpec(
        name="power",
        kind="any",
        summary="Total thermal power schedule [W] (mutually exclusive with `power_factor`, `power_3d_file`, and `kinetics`).",
        example="power: [[0.0, 1.0 MW], [5.0, 0.5 MW]]",
    ),
    "power_factor": FieldSpec(
        name="power_factor",
        kind="any",
        summary="Dimensionless factor on nominal power (or prompt power when `decay_heat.enabled: true`).",
        example="power_factor: [[0.0, 1.0], [0.5, 0.0]]",
    ),
    "power_3d_file": FieldSpec(
        name="power_3d_file",
        kind="path",
        summary="`.npz` or `.h5` file containing `q'(t, z, ...)` field (sliced lazily for `.h5`).",
        example="power_3d_file: power_hist.npz",
    ),
    "mass_flow": FieldSpec(
        name="mass_flow",
        kind="any",
        summary="Total inlet mass flow schedule [kg/s] (mutually exclusive with `mass_flow_factor`).",
        example="mass_flow: [[0.0, 100 kg/s], [5.0, 40 kg/s]]",
    ),
    "mass_flow_factor": FieldSpec(
        name="mass_flow_factor",
        kind="any",
        summary="Dimensionless factor on nominal inlet mass flow rate.",
        example="mass_flow_factor: [[0.0, 1.0], [5.0, 0.4]]",
    ),
    "t_inlet": FieldSpec(
        name="t_inlet",
        kind="any",
        summary="Inlet temperature schedule (mutually exclusive with `h_inlet`).",
        example="t_inlet: [[0.0, 296 C], [5.0, 290 C]]",
    ),
    "h_inlet": FieldSpec(
        name="h_inlet",
        kind="any",
        summary="Inlet specific enthalpy schedule [J/kg] (mutually exclusive with `t_inlet`).",
        example="h_inlet: [[0.0, 1.30 MJ/kg], [5.0, 1.25 MJ/kg]]",
    ),
    "pressure_out": FieldSpec(
        name="pressure_out",
        kind="any",
        summary="Outlet pressure schedule [Pa].",
        example="pressure_out: [[0.0, 15.5 MPa], [5.0, 12.0 MPa]]",
    ),
    "spider_position": FieldSpec(
        name="spider_position",
        kind="any",
        summary="RCCA spider insertion schedule at the upper nozzle `[0.0, 1.0]` (requires `core` + `upper.spider`).",
        example="spider_position: [[0.0, 0.0], [1.0, 1.0]]",
    ),
    "kinetics": FieldSpec(
        name="kinetics",
        kind="section",
        summary="Optional 0D point-kinetics configuration (6 groups).",
        children=KINETICS_FIELDS,
        example="kinetics:\n  enabled: true\n  preset: pwr_uo2_boc",
    ),
    "decay_heat": FieldSpec(
        name="decay_heat",
        kind="section",
        summary="Optional ANSI/ANS-5.1 decay-heat configuration.",
        children=DECAY_HEAT_FIELDS,
        example="decay_heat:\n  enabled: true\n  preset: ans51_1979_u235_thermal",
    ),
}

# Full union for general documentation of `geometry` and `operating`
ALL_GEOMETRY_FIELDS: dict[str, FieldSpec] = {
    **BUNDLE_GEOMETRY_FIELDS,
    **{k: v for k, v in CORE_GEOMETRY_FIELDS.items() if k not in BUNDLE_GEOMETRY_FIELDS},
    **{k: v for k, v in PSBT_GEOMETRY_FIELDS.items() if k not in BUNDLE_GEOMETRY_FIELDS},
}

COUPLING_RELAXATION_FIELDS: dict[str, FieldSpec] = {
    "scheme": FieldSpec(
        name="scheme",
        kind="enum",
        summary="Under-relaxation or dynamic acceleration scheme between coupled codes.",
        choices={
            "picard": "Constant under-relaxation x = (1 - ω)x_old + ω x_raw (default).",
            "robbins_monro": "Stochastic damping ω_k = 1/(k - 1 + k_0) for Monte Carlo noise.",
            "aitken": "Dynamic Aitken Δ² acceleration with zero-denominator guard.",
        },
        default="picard",
        example="scheme: aitken",
    ),
    "omega": FieldSpec(
        name="omega",
        kind="float",
        summary="Initial / constant relaxation factor ω in (0, 1].",
        min_val=0.0,
        max_val=1.0,
        exclusive_min=True,
        default=0.5,
        example="omega: 0.5",
    ),
    "omega_min": FieldSpec(
        name="omega_min",
        kind="float",
        summary="Lower bound on ω for adaptive schemes (Robbins-Monro / Aitken).",
        min_val=0.0,
        max_val=1.0,
        exclusive_min=True,
        default=0.05,
        example="omega_min: 0.05",
    ),
    "omega_max": FieldSpec(
        name="omega_max",
        kind="float",
        summary="Upper bound on ω for adaptive schemes.",
        min_val=0.0,
        max_val=1.0,
        exclusive_min=True,
        default=1.0,
        example="omega_max: 1.0",
    ),
    "robbins_monro_offset": FieldSpec(
        name="robbins_monro_offset",
        kind="float",
        summary="Offset k_0 > 0 in the rule ω_k = 1/(k - 1 + k_0).",
        min_val=0.0,
        exclusive_min=True,
        default=1.0,
        example="robbins_monro_offset: 1.0",
    ),
}

COUPLING_MAPPING_FIELDS: dict[str, FieldSpec] = {
    "mode": FieldSpec(
        name="mode",
        kind="enum",
        summary="Spatial field-transfer strategy between meshes (MeshMapper).",
        choices={
            "one_to_one": "Exact 1:1 fine-mesh correspondence (Vieira et al., 2020; zero interpolation error).",
            "lumped": "Lumped / coarse assembly-level field-transfer mapping.",
            "conservative_mesh": "Conservative geometric overlap (1D axial / 2D CSR / 3D RegularMesh).",
            "unstructured": "Cell-to-cell / unstructured mapping (OpenMC UnstructuredMesh / Serpent IFC).",
        },
        default="one_to_one",
        example="mode: one_to_one",
    ),
    "power_tol": FieldSpec(
        name="power_tol",
        kind="float",
        summary="Maximum allowed integral relative power error tolerance in MeshMapper.",
        min_val=0.0,
        exclusive_min=True,
        default=1.0e-12,
        example="power_tol: 1.0e-12",
    ),
}

COUPLING_GCI_FIELDS: dict[str, FieldSpec] = {
    "enabled": FieldSpec(
        name="enabled",
        kind="bool",
        summary="Enables 3-mesh GCI / Richardson extrapolation study (Vieira et al., 2020; Celik et al., 2008).",
        default=False,
        example="enabled: true",
    ),
    "mesh_levels": FieldSpec(
        name="mesh_levels",
        kind="list",
        summary="List of exactly 3 distinct axial resolutions [coarse, medium, fine].",
        structure_hint="[int, int, int]",
        default=[6, 12, 24],
        example="mesh_levels: [6, 12, 24]",
    ),
    "safety_factor": FieldSpec(
        name="safety_factor",
        kind="float",
        summary="GCI safety factor F_s for monotonic convergence (Celik 2008 default: 1.25).",
        min_val=1.0,
        default=1.25,
        example="safety_factor: 1.25",
    ),
    "mc_coverage_k": FieldSpec(
        name="mc_coverage_k",
        kind="float",
        summary="Coverage factor k for statistical uncertainty U_MC = k * sigma_MC.",
        min_val=0.0,
        default=2.0,
        example="mc_coverage_k: 2.0",
    ),
}

COUPLING_OPENMC_FIELDS: dict[str, FieldSpec] = {
    "backend": FieldSpec(
        name="backend",
        kind="enum",
        summary="Execution backend for OpenMC preparation and transport.",
        choices={
            "auto": "Auto-detect native `openmc`, then `docker`, else prepare scripts only.",
            "docker": "Execute OpenMC inside a Docker container (zero host `openmc` dependency).",
            "native": "Execute locally installed `openmc` binary via subprocess.",
            "lib": "In-memory C API `openmc.lib` (lazy import).",
            "surrogate": "Built-in physical 3D pin-by-pin surrogate model (zero external dependencies).",
        },
        default="auto",
        example="backend: auto",
    ),
    "driver": FieldSpec(
        name="driver",
        kind="enum",
        summary="Backward-compatible alias for `backend`.",
        choices={
            "surrogate": "Built-in physical diffusive/analytic model (zero external dependencies).",
            "lib": "In-memory C API `openmc.lib` (lazy import).",
            "subprocess": "External `openmc` execution via XML patching + H5 statepoint (lazy import).",
            "auto": "Auto-detect native `openmc`, then `docker`, else prepare scripts only.",
            "docker": "Execute OpenMC inside a Docker container.",
            "native": "Execute locally installed `openmc` binary via subprocess.",
        },
        default="surrogate",
        example="driver: surrogate",
    ),
    "run_immediately": FieldSpec(
        name="run_immediately",
        kind="bool",
        summary="If `true`, `pysubchannel-openmc` runs the workflow immediately after preparing OpenMC files.",
        default=False,
        example="run_immediately: false",
    ),
    "run_mode": FieldSpec(
        name="run_mode",
        kind="enum",
        summary="Execution mode when `run_immediately` is enabled.",
        choices={
            "coupled": "Full bidirectional OpenMC ↔ PySubchannel coupled iteration.",
            "isothermal": "Single OpenMC transport pass at uniform initial T/ρ (pre-check).",
        },
        default="coupled",
        example="run_mode: coupled",
    ),
    "docker_image": FieldSpec(
        name="docker_image",
        kind="string",
        summary="Docker image used when `backend: docker`.",
        default="openmc/openmc:latest",
        example="docker_image: openmc/openmc:latest",
    ),
    "doppler_formula": FieldSpec(
        name="doppler_formula",
        kind="enum",
        summary="Effective fuel temperature formula for Doppler feedback.",
        choices={
            "arnold_dannels": "T_s + 0.35 * (T_c - T_s) (OpenMC/COBRA-EN/SUBSC standard).",
            "rowlands": "(5/9) * T_s + (4/9) * T_c.",
            "volume_avg": "Volume-averaged pellet temperature.",
        },
        default="arnold_dannels",
        example="doppler_formula: arnold_dannels",
    ),
    "convergence_mode": FieldSpec(
        name="convergence_mode",
        kind="enum",
        summary="Convergence criterion for coupled Monte Carlo ↔ TH iterations.",
        choices={
            "hierarchical": "3-tier hierarchical (Δk_eff, RMS fields, MC statistical floor + plateau).",
            "classic": "Classic L2 power + max ΔT_fuel / Δρ / Δk_eff tolerances.",
        },
        default="hierarchical",
        example="convergence_mode: hierarchical",
    ),
    "tol_rms_t_cool_k": FieldSpec(
        name="tol_rms_t_cool_k",
        kind="float",
        summary="RMS tolerance [K] on pin-cell coolant temperature (hierarchical mode).",
        min_val=0.0,
        exclusive_min=True,
        default=0.1,
        example="tol_rms_t_cool_k: 0.1",
    ),
    "plateau_enabled": FieldSpec(
        name="plateau_enabled",
        kind="bool",
        summary="Enable high-particle plateau stabilization fallback in hierarchical convergence.",
        default=True,
        example="plateau_enabled: true",
    ),
    "plateau_window": FieldSpec(
        name="plateau_window",
        kind="int",
        summary="Consecutive iterations required to detect plateau convergence.",
        min_val=2,
        default=3,
        example="plateau_window: 3",
    ),
    "bypass_fraction": FieldSpec(
        name="bypass_fraction",
        kind="float",
        summary="Fraction of total mass flow bypassing active subchannels (e.g., 0.09 for GT bypass).",
        min_val=0.0,
        max_val=0.5,
        exclusive_max=True,
        default=0.0,
        example="bypass_fraction: 0.0",
    ),
    "keep_statepoints": FieldSpec(
        name="keep_statepoints",
        kind="bool",
        summary="Retain statepoint HDF5 files from intermediate coupled iterations.",
        default=False,
        example="keep_statepoints: false",
    ),
    "max_iterations": FieldSpec(
        name="max_iterations",
        kind="int",
        summary="Maximum number of outer OpenMC ↔ PySubchannel iterations.",
        min_val=1,
        default=20,
        example="max_iterations: 20",
    ),
    "tol_power": FieldSpec(
        name="tol_power",
        kind="float",
        summary="Relative L2 tolerance on mapped power.",
        min_val=0.0,
        exclusive_min=True,
        default=1.0e-4,
        example="tol_power: 1.0e-4",
    ),
    "tol_t_fuel_k": FieldSpec(
        name="tol_t_fuel_k",
        kind="float",
        summary="Absolute tolerance [K] on effective fuel temperature.",
        min_val=0.0,
        exclusive_min=True,
        default=0.5,
        example="tol_t_fuel_k: 0.5",
    ),
    "tol_rho_kg_m3": FieldSpec(
        name="tol_rho_kg_m3",
        kind="float",
        summary="Absolute tolerance [kg/m³] on coolant density.",
        min_val=0.0,
        exclusive_min=True,
        default=0.5,
        example="tol_rho_kg_m3: 0.5",
    ),
    "tol_keff_pcm": FieldSpec(
        name="tol_keff_pcm",
        kind="float",
        summary="Absolute tolerance [pcm] on k_eff.",
        min_val=0.0,
        exclusive_min=True,
        default=10.0,
        example="tol_keff_pcm: 10.0",
    ),
    "use_mc_sigma": FieldSpec(
        name="use_mc_sigma",
        kind="bool",
        summary="Allows statistical stopping when |Δk_eff| <= k*sigma(k_eff) and ||ΔP|| <= k*sigma(P).",
        default=False,
        example="use_mc_sigma: false",
    ),
    "mc_noise_rel": FieldSpec(
        name="mc_noise_rel",
        kind="float",
        summary="Optional relative Gaussian noise in `surrogate` mode (emulates MC statistics).",
        min_val=0.0,
        max_val=0.5,
        default=0.0,
        example="mc_noise_rel: 0.01",
    ),
    "working_dir": FieldSpec(
        name="working_dir",
        kind="string",
        summary="OpenMC working directory (required only for `subprocess` driver).",
        default=None,
        example="working_dir: ./openmc_case",
    ),
}

COUPLING_SERPENT_FIELDS: dict[str, FieldSpec] = {
    "ifc_file": FieldSpec(
        name="ifc_file",
        kind="string",
        summary="Path to the Serpent 2 IFC file (TH -> Serpent output).",
        default=None,
        example="ifc_file: core.ifc",
    ),
    "power_file": FieldSpec(
        name="power_file",
        kind="string",
        summary="Path to the IFC power file generated by Serpent [W].",
        default=None,
        example="power_file: core_power.ifc",
    ),
    "res_file": FieldSpec(
        name="res_file",
        kind="string",
        summary="Path to the Serpent `*_res.m` file for reading IMP_KEFF.",
        default=None,
        example="res_file: case_res.m",
    ),
    "material_name": FieldSpec(
        name="material_name",
        kind="string",
        summary="Serpent material name referenced in the IFC header.",
        default="water",
        example="material_name: water",
    ),
}

COUPLING_PRECICE_FIELDS: dict[str, FieldSpec] = {
    "scenario": FieldSpec(
        name="scenario",
        kind="enum",
        summary="preCICE v3 participant topology (out-of-process GPL isolation).",
        choices={
            "openfoam_subchannel": "2-way: OpenFOAM (CFD plenums) ↔ PySubchannel.",
            "offbeat_subchannel": "2-way: OFFBEAT (thermo-mechanical rod) ↔ PySubchannel.",
            "three_way_openfoam_subchannel_offbeat": "3-way: OpenFOAM + PySubchannel + OFFBEAT.",
            "four_way_openmc_openfoam_subchannel_offbeat": "4-way: OpenMC/Serpent + OpenFOAM + PySubchannel + OFFBEAT.",
        },
        default="three_way_openfoam_subchannel_offbeat",
        example="scenario: three_way_openfoam_subchannel_offbeat",
    ),
    "config_file": FieldSpec(
        name="config_file",
        kind="string",
        summary="Path to the `precice-config.xml` file.",
        default="precice-config.xml",
        example="config_file: precice-config.xml",
    ),
    "participant_name": FieldSpec(
        name="participant_name",
        kind="string",
        summary="PySubchannel participant name in the preCICE XML.",
        default="PySubchannel",
        example="participant_name: PySubchannel",
    ),
    "cfd_inlet_mode": FieldSpec(
        name="cfd_inlet_mode",
        kind="enum",
        summary="Pair of variables read from OpenFOAM on the `cfd_inlet` interface.",
        choices={
            "mass_flow_enthalpy": "Reads (MassFlow [kg/s], Enthalpy [J/kg]) with conservative m_dot and m_dot*h mapping.",
            "velocity_temperature": "Reads (Velocity [m/s], Temperature [K]) and converts via FluidTable2D at the boundary.",
        },
        default="mass_flow_enthalpy",
        example="cfd_inlet_mode: mass_flow_enthalpy",
    ),
    "structural_mode": FieldSpec(
        name="structural_mode",
        kind="enum",
        summary="Thermo-mechanical boundary mode for PySubchannel ↔ OFFBEAT/FEniCSx.",
        choices={
            "robin_neumann": "OFFBEAT replaces internal 1D solver (returns q'_wall + delta_r_clad + t_fuel_doppler).",
            "dirichlet_deformation": "Keeps internal 1D solver active and applies only delta_r_clad.",
        },
        default="robin_neumann",
        example="structural_mode: robin_neumann",
    ),
    "time_window_size": FieldSpec(
        name="time_window_size",
        kind="float",
        quantity="time",
        unit_si="s",
        summary="preCICE time-window size [s].",
        min_val=0.0,
        exclusive_min=True,
        default=0.1,
        example="time_window_size: 0.1 s",
    ),
    "max_time": FieldSpec(
        name="max_time",
        kind="float",
        quantity="time",
        unit_si="s",
        summary="Maximum preCICE coupling time [s].",
        min_val=0.0,
        exclusive_min=True,
        default=1.0,
        example="max_time: 1.0 s",
    ),
}

COUPLING_FMI_FIELDS: dict[str, FieldSpec] = {
    "inlet_bc_type": FieldSpec(
        name="inlet_bc_type",
        kind="enum",
        summary="Fixed FMI 2.0 parameter unambiguously selecting the thermal inlet variable.",
        choices={
            "enthalpy": "Uses `h_inlet` [J/kg] input (ignores `t_inlet`).",
            "temperature": "Uses `t_inlet` [K] input converted via FluidTable2D (ignores `h_inlet`).",
        },
        default="enthalpy",
        example="inlet_bc_type: enthalpy",
    ),
    "model_name": FieldSpec(
        name="model_name",
        kind="string",
        summary="Exported FMU model identifier in `modelDescription.xml`.",
        default="PySubchannelFMU",
        example="model_name: PySubchannelFMU",
    ),
    "step_size": FieldSpec(
        name="step_size",
        kind="float",
        quantity="time",
        unit_si="s",
        summary="FMI Co-Simulation communication step size [s].",
        min_val=0.0,
        exclusive_min=True,
        default=0.1,
        example="step_size: 0.1 s",
    ),
    "implicit_coupling": FieldSpec(
        name="implicit_coupling",
        kind="bool",
        summary="Enables implicit sub-iterations with FMUstate rollback in FMICoSimMaster.",
        default=False,
        example="implicit_coupling: false",
    ),
}

COUPLING_FIELDS: dict[str, FieldSpec] = {
    "mode": FieldSpec(
        name="mode",
        kind="enum",
        summary="Multiphysics coupling mode (populated dynamically from `CouplingRegistry`).",
        model_category="__coupling_adapter__",
        default="none",
        example="mode: openmc",
    ),
    "relaxation": FieldSpec(
        name="relaxation",
        kind="section",
        summary="Under-relaxation or acceleration scheme (Picard, Robbins-Monro, Aitken Δ²).",
        children=COUPLING_RELAXATION_FIELDS,
        example="relaxation:\n  scheme: aitken\n  omega: 0.5",
    ),
    "mapping": FieldSpec(
        name="mapping",
        kind="section",
        summary="Conservative spatial mapping configuration (`MeshMapper`).",
        children=COUPLING_MAPPING_FIELDS,
        example="mapping:\n  mode: one_to_one\n  power_tol: 1.0e-12",
    ),
    "uncertainty_gci": FieldSpec(
        name="uncertainty_gci",
        kind="section",
        summary="GCI / Richardson discretization uncertainty estimate (Vieira et al., 2020).",
        children=COUPLING_GCI_FIELDS,
        example="uncertainty_gci:\n  enabled: true\n  mesh_levels: [6, 12, 24]",
    ),
    "openmc": FieldSpec(
        name="openmc",
        kind="section",
        summary="OpenMC adapter parameters.",
        children=COUPLING_OPENMC_FIELDS,
        example="openmc:\n  driver: surrogate\n  max_iterations: 20",
    ),
    "serpent": FieldSpec(
        name="serpent",
        kind="section",
        summary="Serpent 2 IFC adapter parameters (type 2 regular / type 7 cell-by-cell).",
        children=COUPLING_SERPENT_FIELDS,
        example='serpent:\n  ifc_file: core.ifc\n  material_name: water',
    ),
    "precice": FieldSpec(
        name="precice",
        kind="section",
        summary="preCICE v3 adapter parameters (out-of-process OpenFOAM / OFFBEAT).",
        children=COUPLING_PRECICE_FIELDS,
        example="precice:\n  scenario: three_way_openfoam_subchannel_offbeat",
    ),
    "fmi": FieldSpec(
        name="fmi",
        kind="section",
        summary="FMI 2.0 Co-Simulation adapter parameters.",
        children=COUPLING_FMI_FIELDS,
        example="fmi:\n  inlet_bc_type: enthalpy\n  model_name: PySubchannelFMU",
    ),
}


NEUTRONICS_BC_FIELDS: dict[str, FieldSpec] = {
    "radial": FieldSpec(
        name="radial",
        kind="enum",
        summary="Optional shorthand applied to all radial boundaries (x_min, x_max, y_min, y_max).",
        choices={
            "reflective": "Specular reflection (infinite lattice / symmetry).",
            "vacuum": "Zero incoming neutron current (leakage).",
            "periodic": "Periodic translation boundary.",
            "transmission": "Internal transmission boundary.",
        },
        default=None,
        example="radial: reflective",
    ),
    "x_min": FieldSpec(
        name="x_min",
        kind="enum",
        summary="Neutronics boundary condition on the -x face.",
        choices={
            "reflective": "Specular reflection.",
            "vacuum": "Zero incoming current.",
            "periodic": "Periodic translation.",
            "transmission": "Transmission.",
        },
        default="reflective",
        example="x_min: reflective",
    ),
    "x_max": FieldSpec(
        name="x_max",
        kind="enum",
        summary="Neutronics boundary condition on the +x face.",
        choices={
            "reflective": "Specular reflection.",
            "vacuum": "Zero incoming current.",
            "periodic": "Periodic translation.",
            "transmission": "Transmission.",
        },
        default="reflective",
        example="x_max: reflective",
    ),
    "y_min": FieldSpec(
        name="y_min",
        kind="enum",
        summary="Neutronics boundary condition on the -y face.",
        choices={
            "reflective": "Specular reflection.",
            "vacuum": "Zero incoming current.",
            "periodic": "Periodic translation.",
            "transmission": "Transmission.",
        },
        default="reflective",
        example="y_min: reflective",
    ),
    "y_max": FieldSpec(
        name="y_max",
        kind="enum",
        summary="Neutronics boundary condition on the +y face.",
        choices={
            "reflective": "Specular reflection.",
            "vacuum": "Zero incoming current.",
            "periodic": "Periodic translation.",
            "transmission": "Transmission.",
        },
        default="reflective",
        example="y_max: reflective",
    ),
    "z_min": FieldSpec(
        name="z_min",
        kind="enum",
        summary="Neutronics boundary condition on the bottom (-z) face.",
        choices={"vacuum": "Zero incoming current (default).", "reflective": "Specular reflection."},
        default="vacuum",
        example="z_min: vacuum",
    ),
    "z_max": FieldSpec(
        name="z_max",
        kind="enum",
        summary="Neutronics boundary condition on the top (+z) face.",
        choices={"vacuum": "Zero incoming current (default).", "reflective": "Specular reflection."},
        default="vacuum",
        example="z_max: vacuum",
    ),
}

NEUTRONICS_CUSTOM_MATERIAL_FIELDS: dict[str, FieldSpec] = {
    "density": FieldSpec(
        name="density",
        kind="float",
        summary="Material mass density [kg/m³ or g/cm³].",
        quantity="density",
        unit_si="kg/m³",
        min_val=0.0,
        exclusive_min=True,
        example="density: 10.3 g/cm^3",
    ),
    "elements": FieldSpec(
        name="elements",
        kind="list",
        summary="List of `[symbol, fraction, 'wo'|'ao']` element entries.",
        structure_hint="[['Zr', 0.9823, 'wo'], ['Sn', 0.0145, 'wo']]",
        example="elements: [[Zr, 0.98, wo], [Sn, 0.02, wo]]",
    ),
    "nuclides": FieldSpec(
        name="nuclides",
        kind="list",
        summary="List of `[nuclide, fraction, 'wo'|'ao']` nuclide entries.",
        structure_hint="[['U235', 0.031, 'wo'], ['U238', 0.969, 'wo']]",
        example="nuclides: [[U235, 0.031, wo], [U238, 0.969, wo]]",
    ),
    "s_alpha_beta": FieldSpec(
        name="s_alpha_beta",
        kind="list",
        summary="Optional list of S(α,β) thermal scattering tables (e.g., `['c_H_in_H2O']`).",
        structure_hint="List of strings",
        example="s_alpha_beta: [c_H_in_H2O]",
    ),
}

NEUTRONICS_FUEL_MAT_FIELDS: dict[str, FieldSpec] = {
    "enrichment_wt": FieldSpec(
        name="enrichment_wt",
        kind="float",
        summary="Uniform U-235 enrichment [wt%].",
        min_val=0.0,
        max_val=100.0,
        exclusive_min=True,
        exclusive_max=True,
        default=3.1,
        example="enrichment_wt: 3.1",
    ),
    "pin_enrichment_map": FieldSpec(
        name="pin_enrichment_map",
        kind="matrix",
        summary="Optional N×N matrix of per-pin U-235 enrichments [wt%] (0.0 or null on guide tubes).",
        structure_hint="Square N×N matrix matching geometry.n_rods.",
        example="pin_enrichment_map:\n  - [4.0, 2.0]\n  - [2.0, 4.0]",
    ),
    "pin_types": FieldSpec(
        name="pin_types",
        kind="coord_map",
        summary="Optional named pin fuel types (`{name: {enrichment_wt, density, material, custom_composition}}`).",
        structure_hint="Mapping of type name -> fuel dict.",
        example="pin_types:\n  high: {enrichment_wt: 4.0}\n  low: {enrichment_wt: 2.0}",
    ),
    "pin_map": FieldSpec(
        name="pin_map",
        kind="matrix",
        summary="Optional N×N matrix of named pin types (referencing `pin_types`).",
        structure_hint="Square N×N matrix of strings.",
        example="pin_map:\n  - [high, low]\n  - [low, high]",
    ),
    "assembly_enrichment_map": FieldSpec(
        name="assembly_enrichment_map",
        kind="matrix",
        summary="Core mode: 2D matrix matching `core_mask` shape OR mapping `{'ay,ax': wt%}` of per-assembly U-235 enrichments [wt%].",
        structure_hint="2D matrix of floats (0.0/null on inactive slots) or dict {'ay,ax': wt%}.",
        example='assembly_enrichment_map:\n  - [3.1, 2.4, 3.1]\n  - [2.4, 4.2, 2.4]\n  - [3.1, 2.4, 3.1]',
    ),
    "assembly_type_enrichments": FieldSpec(
        name="assembly_type_enrichments",
        kind="coord_map",
        summary="Core mode: mapping `{assembly_type_name: enrichment_wt}` assigning default U-235 wt% per assembly type.",
        structure_hint="Mapping of assembly type name -> wt% float.",
        example="assembly_type_enrichments:\n  default: 3.1\n  lta_fino_ifm: 4.2",
    ),
    "assembly_pin_enrichment_maps": FieldSpec(
        name="assembly_pin_enrichment_maps",
        kind="coord_map",
        summary="Core mode: optional mapping `{assembly_type_name: N×N matrix}` of per-pin U-235 enrichments [wt%] per assembly type.",
        structure_hint="Mapping of assembly type name -> square N×N matrix matching that type's n_rods.",
        example="assembly_pin_enrichment_maps:\n  default:\n    - [3.1, 3.1]\n    - [3.1, 3.1]",
    ),
    "density": FieldSpec(
        name="density",
        kind="float",
        summary="Optional fuel density override [kg/m³ or g/cm³] (defaults to `fuel.fuel_material` DB).",
        quantity="density",
        unit_si="kg/m³",
        min_val=0.0,
        exclusive_min=True,
        default=None,
        example="density: 10.257 g/cm^3",
    ),
    "u234_to_u235": FieldSpec(
        name="u234_to_u235",
        kind="float",
        summary="Optional U-234/U-235 mass ratio (e.g., 0.0089 for VERA).",
        min_val=0.0,
        default=None,
        example="u234_to_u235: 0.0089",
    ),
    "u236_to_u235": FieldSpec(
        name="u236_to_u235",
        kind="float",
        summary="Optional U-236/U-235 mass ratio (e.g., 0.0046 for VERA).",
        min_val=0.0,
        default=None,
        example="u236_to_u235: 0.0046",
    ),
    "custom_composition": FieldSpec(
        name="custom_composition",
        kind="section",
        summary="Optional raw OpenMC composition override for fuel.",
        children=NEUTRONICS_CUSTOM_MATERIAL_FIELDS,
        example="custom_composition:\n  density: 10.3 g/cm^3\n  nuclides: [[U235, 0.04, wo]]",
    ),
}

NEUTRONICS_COOLANT_MAT_FIELDS: dict[str, FieldSpec] = {
    "boron_ppm": FieldSpec(
        name="boron_ppm",
        kind="float",
        summary="Soluble natural boron concentration in primary coolant [ppmw].",
        min_val=0.0,
        default=1000.0,
        example="boron_ppm: 1300.0",
    ),
    "s_alpha_beta": FieldSpec(
        name="s_alpha_beta",
        kind="string",
        summary="Thermal scattering S(α,β) table name for water (empty/none to disable).",
        default="c_H_in_H2O",
        example="s_alpha_beta: c_H_in_H2O",
    ),
    "b10_atom_fraction": FieldSpec(
        name="b10_atom_fraction",
        kind="float",
        summary="B-10 isotopic atom fraction in natural/enriched boron.",
        min_val=0.0,
        max_val=1.0,
        exclusive_min=True,
        exclusive_max=True,
        default=0.199,
        example="b10_atom_fraction: 0.199",
    ),
    "custom_composition": FieldSpec(
        name="custom_composition",
        kind="section",
        summary="Optional raw OpenMC composition override for coolant.",
        children=NEUTRONICS_CUSTOM_MATERIAL_FIELDS,
        example="custom_composition:\n  density: 0.74 g/cm^3\n  elements: [[H, 2, ao], [O, 1, ao]]",
    ),
}

NEUTRONICS_MATERIALS_FIELDS: dict[str, FieldSpec] = {
    "fuel": FieldSpec(
        name="fuel",
        kind="section",
        summary="Fuel neutronics composition and enrichment map.",
        children=NEUTRONICS_FUEL_MAT_FIELDS,
        example="fuel:\n  enrichment_wt: 3.1",
    ),
    "coolant": FieldSpec(
        name="coolant",
        kind="section",
        summary="Coolant neutronics composition (boron concentration and S(α,β)).",
        children=NEUTRONICS_COOLANT_MAT_FIELDS,
        example="coolant:\n  boron_ppm: 1300.0",
    ),
    "cladding": FieldSpec(
        name="cladding",
        kind="string",
        summary="Cladding material key in `materials.yaml` (defaults to `fuel.clad_material`).",
        default=None,
        example="cladding: zircaloy_4",
    ),
    "gap": FieldSpec(
        name="gap",
        kind="string",
        summary="Fuel-clad gap gas key in `materials.yaml`.",
        default="helium",
        example="gap: helium",
    ),
    "gap_density": FieldSpec(
        name="gap_density",
        kind="float",
        summary="Optional gap gas density override [kg/m³ or g/cm³].",
        quantity="density",
        unit_si="kg/m³",
        min_val=0.0,
        exclusive_min=True,
        default=None,
        example="gap_density: 0.001598 g/cm^3",
    ),
    "guide_tube": FieldSpec(
        name="guide_tube",
        kind="string",
        summary="Guide tube alloy key in `materials.yaml` (defaults to `cladding`).",
        default=None,
        example="guide_tube: zircaloy_4",
    ),
    "instrument_tube": FieldSpec(
        name="instrument_tube",
        kind="string",
        summary="Instrument tube alloy key in `materials.yaml` (defaults to `guide_tube`).",
        default=None,
        example="instrument_tube: zircaloy_4",
    ),
    "spacer_grid_default": FieldSpec(
        name="spacer_grid_default",
        kind="string",
        summary="Default alloy key for mid-span spacer grids.",
        default="zircaloy_4",
        example="spacer_grid_default: zircaloy_4",
    ),
    "spacer_grid_end": FieldSpec(
        name="spacer_grid_end",
        kind="string",
        summary="Default alloy key for end spacer grids.",
        default="inconel_718",
        example="spacer_grid_end: inconel_718",
    ),
    "nozzle": FieldSpec(
        name="nozzle",
        kind="string",
        summary="Upper/lower nozzle homogenized alloy key in `materials.yaml`.",
        default="ss304",
        example="nozzle: ss304",
    ),
    "core_plate": FieldSpec(
        name="core_plate",
        kind="string",
        summary="Core support plate alloy key in `materials.yaml`.",
        default="ss304",
        example="core_plate: ss304",
    ),
    "overrides": FieldSpec(
        name="overrides",
        kind="coord_map",
        summary="Optional custom OpenMC composition overrides keyed by role (`cladding`, `gap`, `nozzle`, etc.).",
        structure_hint="Mapping role_name -> {density, elements, nuclides, s_alpha_beta}.",
        example="overrides:\n  cladding:\n    density: 6.5 g/cm^3\n    elements: [[Zr, 1.0, wo]]",
    ),
    "t_fuel_init": FieldSpec(
        name="t_fuel_init",
        kind="float",
        summary="Initial fuel temperature for OpenMC model generation [K or °C].",
        quantity="temperature",
        unit_si="K",
        min_val=200.0,
        default=None,
        example="t_fuel_init: 600 K",
    ),
    "t_cool_init": FieldSpec(
        name="t_cool_init",
        kind="float",
        summary="Initial coolant temperature (defaults to `operating.t_inlet`).",
        quantity="temperature",
        unit_si="K",
        min_val=250.0,
        default=None,
        example="t_cool_init: 565 K",
    ),
    "t_clad_init": FieldSpec(
        name="t_clad_init",
        kind="float",
        summary="Initial cladding temperature.",
        quantity="temperature",
        unit_si="K",
        min_val=250.0,
        default=None,
        example="t_clad_init: 565 K",
    ),
    "t_gap_init": FieldSpec(
        name="t_gap_init",
        kind="float",
        summary="Initial gap temperature.",
        quantity="temperature",
        unit_si="K",
        min_val=250.0,
        default=None,
        example="t_gap_init: 565 K",
    ),
    "rho_cool_init": FieldSpec(
        name="rho_cool_init",
        kind="float",
        summary="Initial coolant density [kg/m³ or g/cm³].",
        quantity="density",
        unit_si="kg/m³",
        min_val=1.0,
        default=None,
        example="rho_cool_init: 0.743 g/cm^3",
    ),
}

NEUTRONICS_AXIAL_STRUCTURES_FIELDS: dict[str, FieldSpec] = {
    "bottom_reflector": FieldSpec(
        name="bottom_reflector",
        kind="float",
        summary="Height of lower axial water reflector.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        default=0.0,
        example="bottom_reflector: 20 cm",
    ),
    "top_reflector": FieldSpec(
        name="top_reflector",
        kind="float",
        summary="Height of upper axial water reflector.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        default=0.0,
        example="top_reflector: 20 cm",
    ),
    "lower_core_plate_height": FieldSpec(
        name="lower_core_plate_height",
        kind="float",
        summary="Height of lower core plate (50/50 water/steel homogenized if > 0).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        default=0.0,
        example="lower_core_plate_height: 5 cm",
    ),
    "upper_core_plate_height": FieldSpec(
        name="upper_core_plate_height",
        kind="float",
        summary="Height of upper core plate (50/50 water/steel homogenized if > 0).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        default=0.0,
        example="upper_core_plate_height: 7.6 cm",
    ),
    "lower_nozzle_height": FieldSpec(
        name="lower_nozzle_height",
        kind="float",
        summary="Height of lower nozzle region.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        default=0.0,
        example="lower_nozzle_height: 6.053 cm",
    ),
    "lower_nozzle_mass": FieldSpec(
        name="lower_nozzle_mass",
        kind="float",
        summary="Total metal mass of the lower nozzle (for exact volume homogenization).",
        quantity="mass",
        unit_si="kg",
        min_val=0.0,
        default=0.0,
        example="lower_nozzle_mass: 6.25 kg",
    ),
    "upper_nozzle_height": FieldSpec(
        name="upper_nozzle_height",
        kind="float",
        summary="Height of upper nozzle region.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        default=0.0,
        example="upper_nozzle_height: 8.827 cm",
    ),
    "upper_nozzle_mass": FieldSpec(
        name="upper_nozzle_mass",
        kind="float",
        summary="Total metal mass of the upper nozzle.",
        quantity="mass",
        unit_si="kg",
        min_val=0.0,
        default=0.0,
        example="upper_nozzle_mass: 6.25 kg",
    ),
    "lower_gap_height": FieldSpec(
        name="lower_gap_height",
        kind="float",
        summary="Lower water gap height between lower nozzle and end plugs.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        default=0.0,
        example="lower_gap_height: 4.228 cm",
    ),
    "lower_end_plug_height": FieldSpec(
        name="lower_end_plug_height",
        kind="float",
        summary="Lower solid rod end-plug height.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        default=0.0,
        example="lower_end_plug_height: 1.67 cm",
    ),
    "gas_plenum_height": FieldSpec(
        name="gas_plenum_height",
        kind="float",
        summary="Upper fission-gas plenum height above active fuel.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        default=0.0,
        example="gas_plenum_height: 16 cm",
    ),
    "upper_end_plug_height": FieldSpec(
        name="upper_end_plug_height",
        kind="float",
        summary="Upper solid rod end-plug height.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        default=0.0,
        example="upper_end_plug_height: 1.67 cm",
    ),
    "upper_gap_height": FieldSpec(
        name="upper_gap_height",
        kind="float",
        summary="Upper water gap height between end plugs and upper nozzle.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        default=0.0,
        example="upper_gap_height: 2.129 cm",
    ),
    "guide_tube_inner_diameter": FieldSpec(
        name="guide_tube_inner_diameter",
        kind="float",
        summary="Inner diameter of guide tubes (water-filled inside).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        default=None,
        example="guide_tube_inner_diameter: 11.22 mm",
    ),
    "instrument_tube_position": FieldSpec(
        name="instrument_tube_position",
        kind="list",
        summary="Optional `[row, col]` index of central instrument tube (distinct inner/outer diameters).",
        structure_hint="[row, col] integer pair.",
        default=None,
        example="instrument_tube_position: [8, 8]",
    ),
    "instrument_tube_inner_diameter": FieldSpec(
        name="instrument_tube_inner_diameter",
        kind="float",
        summary="Inner diameter of the instrument tube.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        default=None,
        example="instrument_tube_inner_diameter: 11.18 mm",
    ),
    "instrument_tube_outer_diameter": FieldSpec(
        name="instrument_tube_outer_diameter",
        kind="float",
        summary="Outer diameter of the instrument tube.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        default=None,
        example="instrument_tube_outer_diameter: 12.10 mm",
    ),
    "include_spacer_grids": FieldSpec(
        name="include_spacer_grids",
        kind="bool",
        summary="Automatically model spacer-grid metal sleeves in OpenMC from `spacer_grids:`.",
        default=True,
        example="include_spacer_grids: true",
    ),
    "spacer_grid_specs": FieldSpec(
        name="spacer_grid_specs",
        kind="list",
        summary="Optional list overriding per-grid neutronic material/mass/density or adding out-of-core plenum grids.",
        structure_hint="List of dicts with keys {index, material, mass, density, z_center, height, out_of_core}.",
        default=None,
        example="spacer_grid_specs:\n  - {index: 0, material: inconel_718, mass: 1.017 kg}",
    ),
}

NEUTRONICS_TALLIES_FIELDS: dict[str, FieldSpec] = {
    "power_score": FieldSpec(
        name="power_score",
        kind="enum",
        summary="OpenMC score used for 3D pin power tally.",
        choices={
            "heating-local": "Local recoverable heating [eV/src] (default).",
            "kappa-fission": "Fission energy deposition [eV/src].",
            "fission": "Fission reaction rate [1/src].",
        },
        default="heating-local",
        example="power_score: heating-local",
    ),
    "fuel_flux_2g": FieldSpec(
        name="fuel_flux_2g",
        kind="bool",
        summary="Enable 2-group neutron flux tally restricted to active UO2 pellets.",
        default=True,
        example="fuel_flux_2g: true",
    ),
    "energy_cutoff_ev": FieldSpec(
        name="energy_cutoff_ev",
        kind="float",
        summary="Thermal/fast energy group boundary [eV].",
        quantity="energy_ev",
        unit_si="eV",
        min_val=0.0,
        exclusive_min=True,
        default=0.625,
        example="energy_cutoff_ev: 0.625 eV",
    ),
    "axial_flux_central_pin": FieldSpec(
        name="axial_flux_central_pin",
        kind="bool",
        summary="Enable fine axial 2-group flux tally along the central pin (including reflectors).",
        default=False,
        example="axial_flux_central_pin: false",
    ),
    "radial_flux_midplane": FieldSpec(
        name="radial_flux_midplane",
        kind="bool",
        summary="Enable 2D radial midplane 2-group flux tally.",
        default=False,
        example="radial_flux_midplane: false",
    ),
}

NEUTRONICS_DEPLETION_FIELDS: dict[str, FieldSpec] = {
    "enabled": FieldSpec(
        name="enabled",
        kind="bool",
        summary="Enable OpenMC burnup / depletion coupling.",
        default=False,
        example="enabled: false",
    ),
    "chain_file": FieldSpec(
        name="chain_file",
        kind="path",
        summary="Path to OpenMC depletion chain XML (or `OPENMC_CHAIN_FILE` env var).",
        default=None,
        example="chain_file: /nuclear_data/chain_endfb71_pwr.xml",
    ),
    "timesteps": FieldSpec(
        name="timesteps",
        kind="list",
        summary="Positive burnup or time step increments (e.g., `[1.0, 2.0, 5.0]` MWd/kg).",
        structure_hint="Non-empty list of floats > 0.",
        default=[],
        example="timesteps: [1.0, 2.0, 5.0]",
    ),
    "timestep_units": FieldSpec(
        name="timestep_units",
        kind="enum",
        summary="Units of `timesteps` entries.",
        choices={
            "MWd/kg": "Specific burnup [MWd/kgHM] (default).",
            "d": "Days.",
            "h": "Hours.",
            "s": "Seconds.",
        },
        default="MWd/kg",
        example="timestep_units: MWd/kg",
    ),
    "integrator": FieldSpec(
        name="integrator",
        kind="enum",
        summary="Time-integration scheme in `openmc.deplete`.",
        choices={
            "predictor": "First-order predictor integrator (default).",
            "cecm": "Constant Extrapolation / Constant Midpoint (CE/CM).",
            "epc_rk4": "Extended Predictor-Corrector RK4.",
            "cf4": "Commutator-Free 4th order.",
            "si_celi": "Stochastic Implicit CE/LI.",
        },
        default="predictor",
        example="integrator: predictor",
    ),
    "normalization_mode": FieldSpec(
        name="normalization_mode",
        kind="enum",
        summary="Power normalization mode in `openmc.deplete.CoupledOperator`.",
        choices={
            "fission-q": "Normalize using fission-q heating values (default).",
            "energy-deposition": "Normalize using local energy deposition.",
        },
        default="fission-q",
        example="normalization_mode: fission-q",
    ),
    "th_coupling": FieldSpec(
        name="th_coupling",
        kind="enum",
        summary="Coupling strategy between burnup steps and PySubchannel thermal-hydraulics.",
        choices={
            "per_step": "Converge/update PySubchannel TH and burnup k(T, B) at every burnup step (default).",
            "boc_fixed": "Converge BOC TH once, then run full depletion at fixed 3D TH fields.",
        },
        default="per_step",
        example="th_coupling: per_step",
    ),
    "th_iterations_per_step": FieldSpec(
        name="th_iterations_per_step",
        kind="int",
        summary="Optional cap on inner coupled TH ↔ OpenMC iterations per burnup step.",
        min_val=1,
        default=None,
        example="th_iterations_per_step: 5",
    ),
    "boron_ppm_schedule": FieldSpec(
        name="boron_ppm_schedule",
        kind="list",
        summary="Optional soluble boron concentrations [ppmw] per burnup step.",
        structure_hint="List of floats >= 0 with length len(timesteps) or len(timesteps) + 1.",
        default=None,
        example="boron_ppm_schedule: [1300.0, 900.0, 400.0, 50.0]",
    ),
    "burnup_k_degradation": FieldSpec(
        name="burnup_k_degradation",
        kind="bool",
        summary="Apply NFI / FRAPCON-4 burnup-degraded UO2 thermal conductivity k(T, B) during depletion.",
        default=True,
        example="burnup_k_degradation: true",
    ),
}

NEUTRONICS_CORE_FIELDS: dict[str, FieldSpec] = {
    "coupling_granularity": FieldSpec(
        name="coupling_granularity",
        kind="enum",
        summary="Mapping granularity between OpenMC fuel/coolant feedback zones and `CoreModel`.",
        choices={
            "match_th": "1:1 with `CoreModel.rod_topology` (lumped_1ch / lumped_4ch / pin_by_pin / zooming). [default]",
            "assembly": "1 homogenized fuel/feedback zone per active fuel assembly slot.",
            "pin_by_pin": "1 fuel/feedback zone per active fuel pin across the entire core.",
        },
        default="match_th",
        example="coupling_granularity: match_th",
    ),
    "baffle_thickness": FieldSpec(
        name="baffle_thickness",
        kind="float",
        summary="Core baffle steel plate thickness facing inactive reflector slots.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        default=0.0222,
        example="baffle_thickness: 2.22 cm",
    ),
    "baffle_material": FieldSpec(
        name="baffle_material",
        kind="string",
        summary="Material key from `materials.yaml` for the core baffle plates.",
        default="ss304",
        example="baffle_material: ss304",
    ),
    "radial_reflector_thickness": FieldSpec(
        name="radial_reflector_thickness",
        kind="float",
        summary="Radial water reflector thickness outside the full core assembly grid.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        default=0.20,
        example="radial_reflector_thickness: 20 cm",
    ),
    "core_barrel_inner_radius": FieldSpec(
        name="core_barrel_inner_radius",
        kind="float",
        summary="Optional inner radius of the cylindrical core barrel enclosing the radial reflector.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        default=None,
        example="core_barrel_inner_radius: 1.88 m",
    ),
    "core_barrel_outer_radius": FieldSpec(
        name="core_barrel_outer_radius",
        kind="float",
        summary="Optional outer radius of the cylindrical core barrel (must exceed inner radius).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        default=None,
        example="core_barrel_outer_radius: 1.94 m",
    ),
}

NEUTRONICS_CONTROL_RODS_FIELDS: dict[str, FieldSpec] = {
    "enabled": FieldSpec(
        name="enabled",
        kind="bool",
        summary="Insert RCCA control-rod absorber cylinders into guide tubes above withdrawal height.",
        default=False,
        example="enabled: true",
    ),
    "sync_with_spider": FieldSpec(
        name="sync_with_spider",
        kind="bool",
        summary="Inherit control-rod insertions from `geometry.nozzles.upper.spider` when not overridden.",
        default=True,
        example="sync_with_spider: true",
    ),
    "absorber_material": FieldSpec(
        name="absorber_material",
        kind="string",
        summary="Absorber material key from `materials.yaml` (e.g., `ag_in_cd`, `b4c`).",
        default="ag_in_cd",
        example="absorber_material: ag_in_cd",
    ),
    "absorber_radius": FieldSpec(
        name="absorber_radius",
        kind="float",
        summary="Outer radius of control-rod absorber cylinders inside guide tubes.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        default=4.33e-3,
        example="absorber_radius: 4.33 mm",
    ),
    "default_insertion": FieldSpec(
        name="default_insertion",
        kind="float",
        summary="Default fractional insertion [0 = ARO, 1 = ARI] from top of active core.",
        min_val=0.0,
        max_val=1.0,
        default=0.0,
        example="default_insertion: 0.0",
    ),
    "insertions": FieldSpec(
        name="insertions",
        kind="coord_map",
        summary="Optional per-assembly insertion overrides `{'ay,ax': fraction}` in [0, 1].",
        structure_hint="Mapping of 'ay,ax' -> float in [0, 1].",
        example='insertions:\n  "1,1": 0.5',
    ),
}

NEUTRONICS_FIELDS: dict[str, FieldSpec] = {
    "cross_sections": FieldSpec(
        name="cross_sections",
        kind="path",
        summary="Path to OpenMC `cross_sections.xml` (falls back to `OPENMC_CROSS_SECTIONS` env var).",
        default=None,
        example="cross_sections: /nuclear_data/cross_sections.xml",
    ),
    "batches": FieldSpec(
        name="batches",
        kind="int",
        summary="Total number of Monte Carlo eigenvalue batches (active + inactive).",
        min_val=2,
        default=100,
        example="batches: 100",
    ),
    "inactive": FieldSpec(
        name="inactive",
        kind="int",
        summary="Number of inactive fission-source convergence batches (must satisfy < batches).",
        min_val=1,
        default=20,
        example="inactive: 20",
    ),
    "particles": FieldSpec(
        name="particles",
        kind="int",
        summary="Number of neutron histories per batch.",
        min_val=100,
        default=10000,
        example="particles: 50000",
    ),
    "seed": FieldSpec(
        name="seed",
        kind="int",
        summary="Optional reproducible RNG seed for OpenMC.",
        min_val=1,
        default=None,
        example="seed: 42",
    ),
    "threads": FieldSpec(
        name="threads",
        kind="int",
        summary="Optional OpenMP thread count for OpenMC execution.",
        min_val=1,
        default=None,
        example="threads: 8",
    ),
    "symmetry": FieldSpec(
        name="symmetry",
        kind="enum",
        summary="Neutronics lateral symmetry domain.",
        choices={
            "full": "Full N×N assembly in OpenMC (default).",
            "quarter": "1/4 reflective quadrant (requires odd `geometry.n_rods`).",
        },
        default="full",
        example="symmetry: full",
    ),
    "axial_mesh": FieldSpec(
        name="axial_mesh",
        kind="enum",
        summary="Axial tally/material discretization strategy.",
        choices={
            "match_th": "Exact 1:1 alignment with PySubchannel `geom.z_nodes` (via RectilinearMesh if non-uniform).",
            "uniform": "Uniform axial mesh with `n_axial` divisions (conservative MeshMapper).",
        },
        default="match_th",
        example="axial_mesh: match_th",
    ),
    "n_axial": FieldSpec(
        name="n_axial",
        kind="int",
        summary="Number of uniform axial bins (used only when `axial_mesh: uniform`).",
        min_val=1,
        default=None,
        example="n_axial: 20",
    ),
    "temperature_method": FieldSpec(
        name="temperature_method",
        kind="enum",
        summary="OpenMC Doppler cross-section temperature treatment.",
        choices={
            "interpolation": "Windowed multipole / linear interpolation between tabulated temperatures (default).",
            "nearest": "Nearest tabulated temperature.",
        },
        default="interpolation",
        example="temperature_method: interpolation",
    ),
    "temperature_range": FieldSpec(
        name="temperature_range",
        kind="list",
        summary="Temperature range `[t_min_k, t_max_k]` loaded by OpenMC.",
        structure_hint="[float, float] with t_min_k < t_max_k.",
        default=[300.0, 2500.0],
        example="temperature_range: [500.0, 2000.0]",
    ),
    "temperature_tolerance": FieldSpec(
        name="temperature_tolerance",
        kind="float",
        summary="OpenMC `settings.temperature['tolerance']` [K].",
        min_val=0.0,
        exclusive_min=True,
        default=1000.0,
        example="temperature_tolerance: 1000.0",
    ),
    "entropy_mesh_enabled": FieldSpec(
        name="entropy_mesh_enabled",
        kind="bool",
        summary="Enable Shannon entropy mesh diagnostic in OpenMC.",
        default=True,
        example="entropy_mesh_enabled: true",
    ),
    "entropy_mesh_dimension": FieldSpec(
        name="entropy_mesh_dimension",
        kind="list",
        summary="Optional `[nx, ny, nz]` Shannon entropy mesh dimension.",
        structure_hint="[int, int, int]",
        default=None,
        example="entropy_mesh_dimension: [5, 5, 20]",
    ),
    "boundary_conditions": FieldSpec(
        name="boundary_conditions",
        kind="section",
        summary="Explicit neutronics boundary conditions on all 6 faces.",
        children=NEUTRONICS_BC_FIELDS,
        example="boundary_conditions:\n  radial: reflective\n  z_min: vacuum\n  z_max: vacuum",
    ),
    "materials": FieldSpec(
        name="materials",
        kind="section",
        summary="Hybrid material compositions, enrichment map, boron ppm, and custom overrides.",
        children=NEUTRONICS_MATERIALS_FIELDS,
        example="materials:\n  fuel:\n    enrichment_wt: 3.1\n  coolant:\n    boron_ppm: 1300",
    ),
    "axial_structures": FieldSpec(
        name="axial_structures",
        kind="section",
        summary="Axial reflectors, core plates, nozzles, end plugs, plenum, GT/IT radii, and spacer-grid neutronics.",
        children=NEUTRONICS_AXIAL_STRUCTURES_FIELDS,
        example="axial_structures:\n  bottom_reflector: 20 cm\n  top_reflector: 20 cm",
    ),
    "tallies": FieldSpec(
        name="tallies",
        kind="section",
        summary="OpenMC tally configuration (pin power score, 2G fuel flux, optional flux profiles).",
        children=NEUTRONICS_TALLIES_FIELDS,
        example="tallies:\n  power_score: heating-local\n  fuel_flux_2g: true",
    ),
    "depletion": FieldSpec(
        name="depletion",
        kind="section",
        summary="Optional OpenMC burnup / depletion coupling settings.",
        children=NEUTRONICS_DEPLETION_FIELDS,
        example="depletion:\n  enabled: false\n  th_coupling: per_step",
    ),
    "core": FieldSpec(
        name="core",
        kind="section",
        summary="Core-mode OpenMC coupling granularity, steel baffle, radial reflector, and optional core barrel.",
        children=NEUTRONICS_CORE_FIELDS,
        example="core:\n  coupling_granularity: match_th\n  baffle_thickness: 2.22 cm\n  radial_reflector_thickness: 20 cm",
    ),
    "control_rods": FieldSpec(
        name="control_rods",
        kind="section",
        summary="Core-mode RCCA control-rod absorber cylinders synchronized with `upper_nozzle.spider`.",
        children=NEUTRONICS_CONTROL_RODS_FIELDS,
        example="control_rods:\n  enabled: true\n  sync_with_spider: true\n  absorber_material: ag_in_cd",
    ),
}


ALL_OPERATING_FIELDS: dict[str, FieldSpec] = {
    **OPERATING_BUNDLE_FIELDS,
    **{k: v for k, v in OPERATING_CORE_FIELDS.items() if k not in OPERATING_BUNDLE_FIELDS},
}

DAKOTA_VARIABLE_FIELDS: dict[str, FieldSpec] = {
    "name": FieldSpec(
        name="name",
        kind="string",
        summary="Unique descriptor for this optimization/uncertainty variable.",
        required_hint="always",
        example="name: spacer_grid_type",
    ),
    "type": FieldSpec(
        name="type",
        kind="enum",
        summary="Variable parameterization type.",
        choices={
            "continuous": "Continuous real interval [lower, upper].",
            "stepped": "Discrete stepped grid lower + k * step <= upper.",
            "list": "Explicit discrete list of numeric or string values.",
            "dict": "Linked dictionary mapping one option key to multiple correlated YAML paths.",
            "linked": "Alias for `dict`.",
            "choice": "Alias for `list`.",
            "range": "Alias for `stepped` when `step` is set.",
        },
        default="continuous",
        example="type: stepped",
    ),
    "role": FieldSpec(
        name="role",
        kind="enum",
        summary="Role in Dakota study.",
        choices={
            "design": "Controllable design variable.",
            "uncertain": "Uncertain UQ variable (for sampling/UQ studies).",
        },
        default="design",
        example="role: design",
    ),
    "target": FieldSpec(
        name="target",
        kind="string",
        summary="Dotted YAML path to mutate in the reference problem (supports `*` wildcards).",
        example="target: operating.mass_flux",
    ),
    "lower": FieldSpec(
        name="lower",
        kind="float",
        summary="Lower bound (for `continuous` or `stepped`).",
        example="lower: 2600.0",
    ),
    "upper": FieldSpec(
        name="upper",
        kind="float",
        summary="Upper bound (for `continuous` or `stepped`).",
        example="upper: 3800.0",
    ),
    "step": FieldSpec(
        name="step",
        kind="float",
        summary="Increment between discrete levels (for `stepped`).",
        min_val=0.0,
        exclusive_min=True,
        example="step: 200.0",
    ),
    "initial": FieldSpec(
        name="initial",
        kind="string",
        summary="Optional starting value (numeric or option key).",
        example="initial: 3200.0",
    ),
    "unit": FieldSpec(
        name="unit",
        kind="string",
        summary="Optional unit string appended when patching the reference YAML (e.g., `mm`, `MPa`, `C`, `kW/m`).",
        example="unit: mm",
    ),
    "scale": FieldSpec(
        name="scale",
        kind="float",
        summary="Optional multiplicative scale factor to convert optimizer units to SI.",
        min_val=0.0,
        exclusive_min=True,
        default=1.0,
        example="scale: 1.0e-3",
    ),
    "values": FieldSpec(
        name="values",
        kind="list",
        summary="Explicit discrete values (for `list`) or subset of keys (for `db_source`).",
        example="values: [zircaloy_4, zirlo, fecral]",
    ),
    "options": FieldSpec(
        name="options",
        kind="section",
        summary="Mapping `{option_key: {dotted.path: value, ...}}` for `dict`/`linked` variables.",
        example="options:\n  nmv:\n    spacer_grids.items.*.k_loss: 0.70\n    spacer_grids.items.*.delta_beta_mv: 0.0",
    ),
    "db_source": FieldSpec(
        name="db_source",
        kind="enum",
        summary="Shortcut to populate linked dictionary options from modular YAML databases.",
        choices={
            "spacer_grids.templates": "Templates from `spacer_grids.yaml`.",
            "spacer_grids.banks": "Standard spacer-grid banks from `spacer_grids.yaml`.",
            "materials.fuel": "Fuel materials from `materials.yaml`.",
            "materials.clad": "Cladding materials from `materials.yaml`.",
            "materials.rod_presets": "Fuel rod presets from `materials.yaml`.",
            "assemblies": "Standard fuel assemblies from `assemblies.yaml`.",
            "kinetics": "Point-kinetics presets from `kinetics.yaml`.",
        },
        example="db_source: materials.clad",
    ),
    "db_target": FieldSpec(
        name="db_target",
        kind="string",
        summary="Optional target prefix when `db_source: spacer_grids.templates` (default `spacer_grids.items.*`).",
        example="db_target: spacer_grids.items.*",
    ),
    "derived_targets": FieldSpec(
        name="derived_targets",
        kind="list",
        summary="Coupled secondary YAML paths driven by a safe expression of this variable (`x`).",
        example="derived_targets:\n  - target: fuel.r_clad_outer\n    expression: '0.5 * x'\n    unit: mm",
    ),
    "distribution": FieldSpec(
        name="distribution",
        kind="enum",
        summary="UQ distribution when `role: uncertain`.",
        choices={
            "uniform": "Uniform distribution over [lower, upper].",
            "normal": "Normal distribution with `mean` and `std_dev`.",
        },
        default="uniform",
        example="distribution: uniform",
    ),
    "mean": FieldSpec(name="mean", kind="float", summary="Mean value for normal UQ distribution.", example="mean: 3200.0"),
    "std_dev": FieldSpec(name="std_dev", kind="float", summary="Standard deviation for normal UQ distribution.", example="std_dev: 100.0"),
}

DAKOTA_RESPONSE_FIELDS: dict[str, FieldSpec] = {
    "name": FieldSpec(name="name", kind="string", summary="Unique response descriptor.", required_hint="always", example="name: min_dnbr"),
    "metric": FieldSpec(name="metric", kind="string", summary="Canonical metric key (e.g., `min_dnbr`, `neutronics.k_eff`, `transient.min_dnbr_overall`).", example="metric: min_dnbr"),
    "expression": FieldSpec(name="expression", kind="string", summary="Optional safe math expression over canonical metrics (e.g., `abs(neutronics.k_eff - 1.0)`).", example="expression: 'min_dnbr / max(delta_p_core_pa * 1e-3, 1e-6)'"),
    "kind": FieldSpec(
        name="kind",
        kind="enum",
        summary="Response role.",
        choices={
            "objective": "Optimization objective.",
            "constraint": "Nonlinear inequality constraint (`lower_bound` / `upper_bound`).",
            "response": "Monitored response / QOI (no direct optimization sense).",
        },
        default="objective",
        example="kind: objective",
    ),
    "sense": FieldSpec(
        name="sense",
        kind="enum",
        summary="Optimization direction (for `kind: objective`).",
        choices={
            "minimize": "Minimize the metric.",
            "maximize": "Maximize the metric.",
            "target": "Minimize `|metric - target_value|`.",
        },
        default="minimize",
        example="sense: maximize",
    ),
    "target_value": FieldSpec(name="target_value", kind="float", summary="Target scalar value when `sense: target`.", example="target_value: 1.0"),
    "lower_bound": FieldSpec(name="lower_bound", kind="float", summary="Lower constraint bound.", example="lower_bound: 1.30"),
    "upper_bound": FieldSpec(name="upper_bound", kind="float", summary="Upper constraint bound.", example="upper_bound: 650.0"),
    "weight": FieldSpec(name="weight", kind="float", summary="Relative positive weight for compromise selection / scalarization.", min_val=0.0, exclusive_min=True, default=1.0, example="weight: 1.0"),
}

DAKOTA_ALGORITHM_FIELDS: dict[str, FieldSpec] = {
    "method": FieldSpec(
        name="method",
        kind="enum",
        summary="Native Python or Dakota method identifier.",
        choices={
            "nsga2": "Native mixed-variable constrained NSGA-II (multi-objective).",
            "lhs": "Native mixed-variable stratified Latin Hypercube Sampling.",
            "full_factorial": "Native Cartesian enumeration over discrete/partitioned variables.",
            "sweep_1d": "Native 1D parameter sweep over the first variable.",
            "grid_2d": "Native 2D grid sweep over the first two variables.",
            "list_study": "Native evaluation over an explicit list of design points.",
            "scipy_opt": "Native SciPy Nelder-Mead continuous optimization.",
            "moga": "Dakota Multi-Objective Genetic Algorithm.",
            "soga": "Dakota Single-Objective Genetic Algorithm.",
            "pareto_set": "Dakota Pareto-Set meta-iterator.",
            "coliny_ea": "Dakota COLINY Evolutionary Algorithm.",
            "coliny_pattern_search": "Dakota COLINY Pattern Search.",
            "efficient_global": "Dakota Kriging EGO surrogate optimizer.",
            "optpp_q_newton": "Dakota OPT++ Quasi-Newton optimizer (FD gradients).",
            "sampling": "Dakota LHS/Random sampling.",
            "multidim_parameter_study": "Dakota multidimensional Cartesian study.",
            "list_parameter_study": "Dakota explicit list parameter study.",
            "dakota_external": "Legacy alias to invoke external Dakota using `dakota_method`.",
        },
        default="nsga2",
        example="method: nsga2",
    ),
    "dakota_method": FieldSpec(name="dakota_method", kind="string", summary="Dakota method used when generating `.in` decks or running external Dakota.", default="moga", example="dakota_method: moga"),
    "samples": FieldSpec(name="samples", kind="int", summary="Sample count or max evaluations budget.", min_val=1, default=20, example="samples: 30"),
    "max_evals": FieldSpec(name="max_evals", kind="int", summary="Optional explicit maximum function evaluations override.", min_val=1, example="max_evals: 60"),
    "population_size": FieldSpec(name="population_size", kind="int", summary="Population size for GA methods (`nsga2`, `moga`, `soga`, `coliny_ea`).", min_val=2, example="population_size: 16"),
    "max_iterations": FieldSpec(name="max_iterations", kind="int", summary="Maximum iterations for iterative optimizers (`optpp_q_newton`, `efficient_global`).", min_val=1, example="max_iterations: 40"),
    "crossover_rate": FieldSpec(name="crossover_rate", kind="float", summary="Crossover probability in (0, 1].", min_val=0.0, max_val=1.0, default=0.8, example="crossover_rate: 0.8"),
    "mutation_rate": FieldSpec(name="mutation_rate", kind="float", summary="Mutation probability in [0, 1].", min_val=0.0, max_val=1.0, default=0.1, example="mutation_rate: 0.1"),
    "crossover_type": FieldSpec(name="crossover_type", kind="string", summary="Dakota GA crossover operator name.", default="shuffle_random", example="crossover_type: shuffle_random"),
    "mutation_type": FieldSpec(name="mutation_type", kind="string", summary="Dakota GA mutation operator name.", default="replace_uniform", example="mutation_type: replace_uniform"),
    "fitness_type": FieldSpec(name="fitness_type", kind="string", summary="Dakota GA fitness operator (`domination_count`, `linear_rank`, `merit_function`).", default="domination_count", example="fitness_type: domination_count"),
    "replacement_type": FieldSpec(name="replacement_type", kind="string", summary="Dakota GA replacement rule.", default="below_limit = 6", example="replacement_type: below_limit = 6"),
    "convergence_tolerance": FieldSpec(name="convergence_tolerance", kind="float", summary="Convergence tolerance.", min_val=0.0, exclusive_min=True, default=1.0e-4, example="convergence_tolerance: 1.0e-4"),
    "partitions": FieldSpec(name="partitions", kind="int", summary="Number of partitions per continuous axis for `multidim_parameter_study` / `full_factorial`.", min_val=1, example="partitions: 3"),
    "initial_delta": FieldSpec(name="initial_delta", kind="float", summary="Initial step size for `coliny_pattern_search`.", min_val=0.0, exclusive_min=True, default=0.25, example="initial_delta: 0.25"),
    "threshold_delta": FieldSpec(name="threshold_delta", kind="float", summary="Minimum step size for `coliny_pattern_search`.", min_val=0.0, exclusive_min=True, default=1.0e-3, example="threshold_delta: 1.0e-3"),
    "fd_step_size": FieldSpec(name="fd_step_size", kind="float", summary="Finite-difference step for `optpp_q_newton`.", min_val=0.0, exclusive_min=True, default=1.0e-3, example="fd_step_size: 1.0e-3"),
    "sample_type": FieldSpec(name="sample_type", kind="enum", summary="Sampling type for `sampling`.", choices={"lhs": "Latin Hypercube Sampling.", "random": "Monte Carlo random sampling."}, default="lhs", example="sample_type: lhs"),
    "sub_method": FieldSpec(name="sub_method", kind="string", summary="Sub-optimizer wrapped by `pareto_set`.", default="coliny_pattern_search", example="sub_method: coliny_pattern_search"),
    "weight_sets": FieldSpec(name="weight_sets", kind="list", summary="Explicit objective weight vectors for `pareto_set`.", example="weight_sets: [[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]]"),
    "seed": FieldSpec(name="seed", kind="int", summary="Deterministic random seed.", default=42, example="seed: 42"),
    "extra_keywords": FieldSpec(name="extra_keywords", kind="section", summary="Extra typed Dakota method keywords emitted into the `.in` deck.", example="extra_keywords:\n  max_iterations: 100"),
    "raw_method_lines": FieldSpec(name="raw_method_lines", kind="list", summary="Raw Dakota keyword lines appended verbatim inside the `method` block.", example="raw_method_lines:\n  - 'output verbose'"),
}

DAKOTA_EXECUTION_FIELDS: dict[str, FieldSpec] = {
    "engine": FieldSpec(
        name="engine",
        kind="enum",
        summary="Execution backend for running the optimization campaign.",
        choices={
            "native": "Built-in Python mixed-variable optimizer/DOE runner.",
            "dakota_external": "External Sandia `dakota` executable on host PATH (or `dakota_executable`).",
            "dakota_wsl": "External Sandia `dakota` executable invoked inside Windows Subsystem for Linux (WSL).",
        },
        default="native",
        example="engine: native",
    ),
    "n_workers": FieldSpec(name="n_workers", kind="int", summary="Number of parallel evaluation workers / Dakota concurrency.", min_val=1, default=1, example="n_workers: 4"),
    "threads_per_worker": FieldSpec(name="threads_per_worker", kind="int", summary="Numba/OpenMP threads per worker or MPI rank (prevents oversubscription).", min_val=1, default=None, example="threads_per_worker: 2"),
    "mpi_enabled": FieldSpec(name="mpi_enabled", kind="bool", summary="Enables distributed evaluation pooling via OpenMPI (`mpi4py`).", default=False, example="mpi_enabled: true"),
    "mpi_ranks": FieldSpec(name="mpi_ranks", kind="int", summary="Total OpenMPI ranks (`1` coordinator + `ranks - 1` workers) for distributed studies.", min_val=1, default=1, example="mpi_ranks: 4"),
    "mpi_hostfile": FieldSpec(name="mpi_hostfile", kind="path", summary="Optional OpenMPI `--hostfile` for multi-node optimization campaigns.", default=None, example="mpi_hostfile: ./hosts.txt"),
    "mpi_oversubscribe": FieldSpec(name="mpi_oversubscribe", kind="bool", summary="Passes `--oversubscribe` to OpenMPI.", default=False, example="mpi_oversubscribe: false"),
    "warm_start": FieldSpec(name="warm_start", kind="bool", summary="Reuse previous converged steady-state `SubchannelState` when topology matches.", default=True, example="warm_start: true"),
    "artifact_policy": FieldSpec(
        name="artifact_policy",
        kind="enum",
        summary="Per-evaluation artifact retention policy (controls disk footprint & VTK generation).",
        choices={
            "minimal": "Keep lightweight CSV/JSONL/summary logs only (suppresses per-eval VTK/checkpoints).",
            "pareto_only": "Fast intermediate evals, then export full results + ParaView VTK for Pareto designs.",
            "all": "Retain full artifacts and VTK for every evaluation.",
        },
        default="minimal",
        example="artifact_policy: minimal",
    ),
    "resume": FieldSpec(name="resume", kind="bool", summary="Resume from existing `eval_history.jsonl`, skipping already-evaluated designs.", default=False, example="resume: true"),
    "dakota_executable": FieldSpec(name="dakota_executable", kind="path", summary="Optional explicit path to the `dakota` executable.", example="dakota_executable: /opt/dakota/bin/dakota"),
    "wsl_distro": FieldSpec(name="wsl_distro", kind="string", summary="Optional WSL distribution name for `engine: dakota_wsl`.", example="wsl_distro: Ubuntu"),
    "external_launcher": FieldSpec(name="external_launcher", kind="string", summary="Optional shell command template for `precice`/`serpent`/`four_way` evaluations (`{eval_dir}`, `{case_yaml}`, `{metrics_json}`).", example="external_launcher: 'python run_peer.py --case {case_yaml} --out {metrics_json}'"),
    "output_dir": FieldSpec(name="output_dir", kind="path", summary="Override campaign output folder (default `<CASE>_RES/dakota/<STUDY_NAME>/`).", example="output_dir: ./my_study"),
    "timeout_s": FieldSpec(name="timeout_s", kind="float", summary="Optional timeout per external launcher evaluation [s].", min_val=0.0, exclusive_min=True, example="timeout_s: 3600"),
}

DAKOTA_FIELDS: dict[str, FieldSpec] = {
    "name": FieldSpec(name="name", kind="string", summary="Name of the Dakota optimization/parametric study.", default="pysubchannel_study", example="name: bundle_mixed_opt"),
    "reference_case": FieldSpec(name="reference_case", kind="path", summary="Path to a reference `SimulationInput` YAML (used in standalone study YAMLs).", example="reference_case: ../bundles/pwr_3x3.yaml"),
    "pareto_selection": FieldSpec(
        name="pareto_selection",
        kind="enum",
        summary="Compromise optimum selection criterion over the Pareto front.",
        choices={
            "utopia": "Minimum weighted L2 distance to the Utopia point.",
            "topsis": "Maximum relative closeness (Utopia vs. Nadir).",
            "knee": "Maximum inward perpendicular distance to the anchor hyperplane.",
            "weighted_sum": "Minimum normalized weighted sum.",
        },
        default="utopia",
        example="pareto_selection: utopia",
    ),
    "warm_start": FieldSpec(name="warm_start", kind="bool", summary="Shorthand alias for `execution.warm_start`.", default=True, example="warm_start: true"),
    "artifact_policy": FieldSpec(name="artifact_policy", kind="enum", summary="Shorthand alias for `execution.artifact_policy`.", choices=DAKOTA_EXECUTION_FIELDS["artifact_policy"].choices, default="minimal", example="artifact_policy: minimal"),
    "resume": FieldSpec(name="resume", kind="bool", summary="Shorthand alias for `execution.resume`.", default=False, example="resume: false"),
    "log_csv": FieldSpec(name="log_csv", kind="path", summary="Optional CSV history path override.", example="log_csv: eval_history.csv"),
    "log_jsonl": FieldSpec(name="log_jsonl", kind="path", summary="Optional JSONL history path override.", example="log_jsonl: eval_history.jsonl"),
    "output_dir": FieldSpec(name="output_dir", kind="path", summary="Optional campaign output directory override.", example="output_dir: ./dakota_out"),
    "variables": FieldSpec(name="variables", kind="list", summary="List of design/uncertain variables (continuous, stepped, list, dict/linked).", children=DAKOTA_VARIABLE_FIELDS, example="variables:\n  - name: mass_flux\n    type: stepped\n    target: operating.mass_flux\n    lower: 2600\n    upper: 3800\n    step: 300"),
    "responses": FieldSpec(name="responses", kind="list", summary="Objectives, constraints, and monitored responses (canonical metrics or safe expressions).", children=DAKOTA_RESPONSE_FIELDS, example="responses:\n  - name: min_dnbr\n    metric: min_dnbr\n    kind: objective\n    sense: maximize"),
    "algorithm": FieldSpec(name="algorithm", kind="section", summary="Optimization/sampling algorithm and hyperparameters.", children=DAKOTA_ALGORITHM_FIELDS, example="algorithm:\n  method: nsga2\n  dakota_method: moga\n  samples: 24"),
    "execution": FieldSpec(name="execution", kind="section", summary="Execution engine, workers, artifact retention, WSL, and resume settings.", children=DAKOTA_EXECUTION_FIELDS, example="execution:\n  engine: native\n  n_workers: 1\n  artifact_policy: minimal"),
    "points": FieldSpec(name="points", kind="list", summary="Explicit list of evaluation points for `list_study` / `list_parameter_study`.", example="points:\n  - {mass_flux: 2800}\n  - {mass_flux: 3600}"),
}


TOP_LEVEL_SCHEMA: dict[str, FieldSpec] = {
    "preset": FieldSpec(
        name="preset",
        kind="enum",
        summary=(
            "Optional: inherits all sections from an example YAML file in `examples/` "
            "(or any user `.yaml` path), allowing parameter overrides."
        ),
        choices=list_example_choices_with_files(),
        example="preset: ./my_base_case.yaml   # or bundles/pwr_3x3",
    ),
    "metadata": FieldSpec(
        name="metadata",
        kind="section",
        summary="Auto-generated audit metadata block embedded in compiled `RUN_NAME_full_input_XXXX.yaml` files.",
        example="metadata:\n  run_name: my_run\n  run_number: '0001'",
    ),
    "assembly_preset": FieldSpec(
        name="assembly_preset",
        kind="string",
        summary="Optional reference to a saved Assembly Preset name or YAML path.",
        example="assembly_preset: vera_17x17_standard",
    ),
    "full_core_preset": FieldSpec(
        name="full_core_preset",
        kind="string",
        summary="Optional reference to a saved Full Core Preset name or YAML path.",
        example="full_core_preset: beavrs_quarter_zooming",
    ),
    "coupling_preset": FieldSpec(
        name="coupling_preset",
        kind="string",
        summary="Optional reference to a saved Coupling Preset name or YAML path.",
        example="coupling_preset: openmc_pwr_pin_by_pin",
    ),
    "assembly_presets": FieldSpec(
        name="assembly_presets",
        kind="section",
        summary="Optional mapping of core assembly type labels to Assembly Preset names/paths.",
        example="assembly_presets:\n  default: beavrs_17x17_ofa\n  lta: beavrs_17x17_lta",
    ),
    "case": FieldSpec(
        name="case",
        kind="section",
        summary="Optional case identification metadata (`name`, `description`, `schema_version`, `is_example`).",
        children=CASE_FIELDS,
        example='case:\n  name: my_case\n  description: "PWR analysis"',
    ),
    "initial_condition": FieldSpec(
        name="initial_condition",
        kind="section",
        summary=(
            "Optional initial condition (steady warm-start or transient restart) from "
            "a `*_RES/` folder or `checkpoint.npz` file (with automatic axial interpolation)."
        ),
        children=INITIAL_CONDITION_FIELDS,
        example="initial_condition:\n  enabled: true\n  source: ./base_case_RES\n  allow_axial_interpolation: true",
    ),
    "geometry": FieldSpec(
        name="geometry",
        kind="section",
        summary="Required simulation geometry (`type`: `bundle`, `core`, or `psbt`).",
        required_hint="always",
        children=ALL_GEOMETRY_FIELDS,
        example=(
            "geometry:\n"
            "  type: bundle\n"
            "  n_rods: 3\n"
            "  pitch: 12.6 mm\n"
            "  rod_diameter: 9.5 mm\n"
            "  height: 3.66 m\n"
            "  n_z: 24"
        ),
    ),
    "operating": FieldSpec(
        name="operating",
        kind="section",
        summary="Thermal-hydraulic boundary conditions and power distribution.",
        required_hint="always",
        children=ALL_OPERATING_FIELDS,
        example=(
            "operating:\n"
            "  pressure_out: 15.5 MPa\n"
            "  mass_flux: 3200.0\n"
            "  t_inlet: 296 C\n"
            "  q_rod_avg: 24 kW/m"
        ),
    ),
    "spacer_grids": FieldSpec(
        name="spacer_grids",
        kind="section",
        summary="Optional spacer grids (`preset` catalog or explicit `items` list).",
        children=SPACER_GRIDS_FIELDS,
        example="spacer_grids:\n  preset: uniform_mv\n  loss_model: direct",
    ),
    "fluid": FieldSpec(
        name="fluid",
        kind="section",
        summary="Optional `FluidTable2D` thermodynamic table configuration (IAPWS-IF97, `.npz`, or analytic).",
        children=FLUID_FIELDS,
        example="fluid:\n  source: auto",
    ),
    "fuel": FieldSpec(
        name="fuel",
        kind="section",
        summary="Optional 1D radial conduction configuration in the fuel rod (UO₂ + gap + Zry-4).",
        children=FUEL_FIELDS,
        example="fuel:\n  enabled: true\n  h_gap: 10000 W/(m^2*K)",
    ),
    "solver": FieldSpec(
        name="solver",
        kind="section",
        summary="Optional SIMPLE solver, two-phase closures, and linear solver configuration.",
        children=SOLVER_FIELDS,
        example="solver:\n  two_phase: true\n  void_model: chexal_lellouche\n  chf_model: epri",
    ),
    "parallel": FieldSpec(
        name="parallel",
        kind="section",
        summary="Optional local shared-memory (Numba threads) and distributed OpenMPI (`mpi4py`) parallelism configuration.",
        children=PARALLEL_FIELDS,
        example="parallel:\n  mode: hybrid\n  threads: 4\n  mpi:\n    enabled: true\n    ranks: 4\n    partitioner: auto",
    ),
    "limits": FieldSpec(
        name="limits",
        kind="section",
        summary="Optional design limits for safety-margin evaluation (`PerformanceReport`).",
        children=LIMITS_FIELDS,
        example="limits:\n  dnbr_min: 1.30\n  t_clad_outer_max: 650 K",
    ),
    "outputs": FieldSpec(
        name="outputs",
        kind="section",
        summary="Optional exported output file configuration (JSON, CSV, and VTK `.vtu`).",
        children=OUTPUTS_FIELDS,
        example="outputs:\n  directory: results\n  summary_json: true\n  vtk: true",
    ),
    "transient": FieldSpec(
        name="transient",
        kind="section",
        summary="Optional implicit transient simulation configuration (`dt > 0`), 0D kinetics, and decay heat.",
        children=TRANSIENT_FIELDS,
        example="transient:\n  enabled: true\n  t_end: 10 s\n  dt: 0.25 s",
    ),
    "neutronics": FieldSpec(
        name="neutronics",
        kind="section",
        summary="Optional single-file OpenMC neutronics, materials, BCs, axial structures, tallies, and depletion specification.",
        children=NEUTRONICS_FIELDS,
        example="neutronics:\n  batches: 100\n  inactive: 20\n  particles: 10000",
    ),
    "coupling": FieldSpec(
        name="coupling",
        kind="section",
        summary="Optional multiphysics coupling configuration (OpenMC, Serpent IFC, preCICE, FMI 2.0, GCI).",
        children=COUPLING_FIELDS,
        example="coupling:\n  mode: openmc\n  relaxation:\n    scheme: aitken",
    ),
    "dakota": FieldSpec(
        name="dakota",
        kind="section",
        summary="Optional universal Dakota optimization/UQ study block (mixed/linked variables, multi-objective, pre-test). Ignored by standalone `pysubchannel run`.",
        children=DAKOTA_FIELDS,
        example="dakota:\n  name: my_study\n  variables:\n    - name: mass_flux\n      type: continuous\n      target: operating.mass_flux\n      lower: 2600\n      upper: 3800\n  responses:\n    - name: min_dnbr\n      metric: min_dnbr\n      kind: objective\n      sense: maximize",
    ),
    "optimization": FieldSpec(
        name="optimization",
        kind="section",
        summary="Alias for `dakota:` (universal optimization/UQ study block).",
        children=DAKOTA_FIELDS,
        example="optimization:\n  name: my_study",
    ),
}

ROOT_SPEC = FieldSpec(
    name="root",
    kind="section",
    summary="Single declarative PySubchannel input file (OpenMC style).",
    children=TOP_LEVEL_SCHEMA,
    example="",
)


def minimal_yaml_snippet(mode: str | None = None) -> str:
    """Return the minimal YAML block required to run the given mode."""
    key = (mode or "bundle").strip().lower()
    if key == "core":
        return (
            "geometry:\n"
            "  type: core\n"
            "  preset: beavrs_17x17       # or `minicore` / `custom` with `core_mask`\n"
            "  symmetry: quarter          # `quarter` or `full`\n"
            "  default_fidelity: lumped_1ch\n"
            "  n_z: 12\n"
            "operating:\n"
            "  pressure_out: 15.5 MPa     # outlet pressure (SI: 15.5e6)\n"
            "  t_inlet: 292.7 C           # inlet temperature (SI: 565.85 K)\n"
            "  total_power: 3411 MW       # total core power (SI: 3411e6 W)\n"
            "  total_mass_flow: 17400 kg/s"
        )
    if key == "psbt":
        return (
            "geometry:\n"
            "  type: psbt\n"
            "  benchmark: b5              # `s1`, `s2`, `s3`, `s4`, or `b5`\n"
            '  run_id: "5.1121"           # optional: auto-fills `operating`\n'
            "  n_z: 36"
        )
    return (
        "geometry:\n"
        "  type: bundle               # `bundle`, `core`, or `psbt`\n"
        "  n_rods: 3                  # (or use `preset: vera_17x17`)\n"
        "  pitch: 12.6 mm             # rod-to-rod pitch (SI: 0.0126)\n"
        "  rod_diameter: 9.5 mm       # outer diameter (SI: 0.0095)\n"
        "  height: 3.66 m             # active heated height\n"
        "  n_z: 24                    # axial control volumes\n"
        "operating:\n"
        "  pressure_out: 15.5 MPa     # outlet pressure (SI: 15.5e6)\n"
        "  mass_flux: 3200.0          # mass flux G [kg/(m²·s)] (or `total_mass_flow`)\n"
        "  t_inlet: 296 C             # inlet temperature (SI: 569.15 K)\n"
        "  q_rod_avg: 24 kW/m         # average linear power (or `total_power`)"
    )


def get_field_spec(path: str | None) -> FieldSpec | None:
    """Resolve a dotted path (e.g., `solver.void_model`, `geometry.nozzles.upper.spider`) in the schema."""
    if path is None or not path.strip():
        return ROOT_SPEC
    parts = [p.strip() for p in path.strip().split(".") if p.strip()]
    node: FieldSpec = ROOT_SPEC
    for part in parts:
        # Supports notation `spacer_grids.items[0].k_loss` or `spacer_grids.items.k_loss`
        clean = part.split("[", 1)[0]
        if node.children and clean in node.children:
            node = node.children[clean]
        else:
            return None
    return node


def describe_schema(path: str | None = None) -> str:
    """Return formatted 'banana'-style documentation for any section or variable."""
    spec = get_field_spec(path)
    if spec is None:
        parts = [p.strip() for p in (path or "").split(".") if p.strip()]
        parent_path = ".".join(parts[:-1])
        parent = get_field_spec(parent_path)
        valid_children = list(parent.children.keys()) if (parent and parent.children) else list(TOP_LEVEL_SCHEMA.keys())
        sugg = suggest_closest(parts[-1] if parts else "", valid_children)
        lines = [
            f"Oops! That's not right — unknown schema path: `{path}`.",
        ]
        if sugg:
            lines.append(f"  Suggestion: {sugg}")
        lines.append("  We expected something like this:")
        target = parent if (parent and parent.children) else ROOT_SPEC
        for line in format_field_expectation(target):
            lines.append(f"  {line}")
        return "\n".join(lines)

    title = f"`{path}`" if path and path.strip() else "PySubchannel Input File (root)"
    lines = [
        f"=== PySubchannel Schema — {title} ===",
        f"What it is: {spec.summary}",
        "We expected something like this:",
        *format_field_expectation(spec),
    ]
    if spec.example:
        lines.append("Example  :")
        for el in spec.example.splitlines():
            lines.append(f"  {el}")
    if not path or not path.strip():
        lines.append("")
        lines.append("Minimum required to run (`bundle` mode):")
        lines.append(minimal_yaml_snippet("bundle"))
    return "\n".join(lines)


def unknown_keys_issues(
    mapping: Mapping[str, Any],
    allowed: Mapping[str, FieldSpec],
    section_path: str,
    line_map: Mapping[str, int],
) -> list[InputIssue]:
    """Generate banana-style `InputIssue` items for unknown keys or `banana:` within a section."""
    issues: list[InputIssue] = []
    allowed_names = list(allowed.keys())
    section_spec = FieldSpec(
        name=section_path or "root",
        kind="section",
        summary=f"Section `{section_path}`" if section_path else "Input file root",
        children=dict(allowed),
        example="",
    )
    expected_all = format_field_expectation(section_spec)

    for raw_key in mapping:
        key = str(raw_key)
        if key in allowed:
            continue
        full_path = f"{section_path}.{key}" if section_path else key
        line_no = line_map.get(full_path, line_map.get(section_path))
        banana = is_banana_token(key)
        reason = (
            "'banana' lookup of valid keys in this section."
            if banana
            else f"Unknown key `{key}` in `{section_path or 'root'}`."
        )
        issues.append(
            InputIssue(
                path=full_path,
                received=key,
                reason=reason,
                summary=f"Recognized keys in this section ({len(allowed_names)} available).",
                expected_lines=expected_all,
                suggestion=suggest_closest(key, allowed_names),
                line=line_no,
                is_banana=banana,
            )
        )
    return issues


def _field_spec_to_json_schema(spec: FieldSpec) -> dict[str, Any]:
    """Recursively convert a ``FieldSpec`` into a JSON Schema (Draft 2020-12) node."""
    node: dict[str, Any] = {"description": spec.summary}
    if spec.default is not None:
        node["default"] = spec.default
    if spec.unit_si:
        node["x-unit-si"] = spec.unit_si
    if spec.quantity:
        node["x-quantity"] = spec.quantity
    if spec.example:
        node["examples"] = [spec.example]

    if spec.kind == "section":
        node["type"] = "object"
        node["additionalProperties"] = False
        if spec.children:
            props: dict[str, Any] = {}
            req: list[str] = []
            for cname, cspec in spec.children.items():
                props[cname] = _field_spec_to_json_schema(cspec)
                if cspec.required_hint == "always":
                    req.append(cname)
            node["properties"] = props
            if req:
                node["required"] = req
        return node

    if spec.kind == "enum":
        node["type"] = "string"
        choices = get_field_choices(spec) or {}
        node["enum"] = list(choices.keys())
        node["x-enum-descriptions"] = dict(choices)
        if spec.model_category == "__coupling_adapter__":
            node["x-coupling-registry"] = True
        elif spec.model_category is not None:
            node["x-model-category"] = spec.model_category
        return node

    if spec.kind == "float":
        node["type"] = ["number", "string"] if spec.quantity else "number"
        if spec.min_val is not None:
            node["exclusiveMinimum" if spec.exclusive_min else "minimum"] = spec.min_val
        if spec.max_val is not None:
            node["exclusiveMaximum" if spec.exclusive_max else "maximum"] = spec.max_val
        return node

    if spec.kind == "int":
        node["type"] = "integer"
        if spec.min_val is not None:
            node["minimum"] = int(spec.min_val)
        if spec.max_val is not None:
            node["maximum"] = int(spec.max_val)
        return node

    if spec.kind == "bool":
        node["type"] = "boolean"
        return node

    if spec.kind in ("string", "str", "path"):
        node["type"] = "string"
        return node

    if spec.kind in ("list", "coord_list", "matrix"):
        node["type"] = "array"
        if spec.children:
            node["items"] = {
                "type": "object",
                "properties": {
                    cname: _field_spec_to_json_schema(cspec)
                    for cname, cspec in spec.children.items()
                },
            }
        return node

    if spec.kind == "coord_map":
        node["type"] = "object"
        return node

    node["type"] = "string"
    return node


def export_input_json_schema(section: str | None = None) -> dict[str, Any]:
    """Export the live PySubchannel YAML input schema as JSON Schema Draft 2020-12.

    All pluggable closure model enums are populated dynamically from ``ModelRegistry``.
    """
    spec = get_field_spec(section)
    if spec is None:
        raise KeyError(f"Unknown schema section or path: '{section}'.")
    schema = _field_spec_to_json_schema(spec)
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["title"] = (
        f"PySubchannel Input Schema ({section})" if section else "PySubchannel Input Schema"
    )
    schema["x-registered-models"] = ModelRegistry.to_catalog_dict()
    return schema
