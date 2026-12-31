"""Shared protocols, metadata dataclasses, and SI unit conventions for Ring 0B closures.

Strict Ring 0B contract:
  - Pure stdlib + typing only (zero Pydantic, zero Ring 1–3 imports).
  - Every computational kernel accepts exclusively SI scalars/arrays (`float64`,
    `int32`, `int8`, `bool`) and must be decorated with `@njit(cache=True)`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

# Canonical SI unit conventions enforced across all closure models
SI_UNIT_CONVENTIONS: dict[str, str] = {
    "length": "m",
    "area": "m^2",
    "mass_flow": "kg/s",
    "mass_flux": "kg/(m^2*s)",
    "pressure": "Pa",
    "temperature": "K",
    "enthalpy": "J/kg",
    "density": "kg/m^3",
    "viscosity": "Pa*s",
    "conductivity": "W/(m*K)",
    "specific_heat": "J/(kg*K)",
    "surface_tension": "N/m",
    "heat_flux": "W/m^2",
    "htc": "W/(m^2*K)",
    "gravity": "m/s^2",
    "angle": "rad (internal kernels) / deg (user config)",
    "dimensionless": "-",
}

# Canonical closure categories, their subpackage directory, and SI return unit
CLOSURE_CATEGORIES: dict[str, dict[str, str]] = {
    "friction": {
        "package": "friction",
        "return_unit": "-",
        "description": "Single-phase Darcy wall friction factor f(Re).",
        "signature": "(re: float) -> float",
    },
    "heat_transfer": {
        "package": "heat_transfer",
        "return_unit": "W/(m^2*K)",
        "description": "Single-phase convective heat transfer coefficient h_conv.",
        "signature": "(mass_flow, area, dh, mu, k_fluid, cp) -> float",
    },
    "boiling_heat_transfer": {
        "package": "heat_transfer",
        "return_unit": "K",
        "description": "Nucleate boiling wall superheat Delta T_sat = T_w - T_sat.",
        "signature": "(q_flux, pressure) -> float",
    },
    "void_fraction": {
        "package": "two_phase",
        "return_unit": "-",
        "description": "Two-phase void fraction alpha(x, G, P, D_h, ...) in [0, 1].",
        "signature": "(x, mass_flux, pressure, dh, rho_f, rho_g, mu_f, mu_g, sigma, gravity) -> float",
    },
    "subcooled_boiling": {
        "package": "two_phase",
        "return_unit": "-",
        "description": "Subcooled boiling net vapor generation (NVG) & true flow quality x in [0, 1].",
        "signature": "(x_eq, q_flux, mass_flux, pressure, dh, rho_f, cp_f, mu_f, k_f, h_fg) -> float",
    },
    "two_phase_friction": {
        "package": "two_phase",
        "return_unit": "-",
        "description": "Two-phase wall friction multiplier phi_lo^2 >= 1.",
        "signature": "(x, mass_flux, dh, rho_f, rho_g, mu_f, mu_g) -> float",
    },
    "two_phase_mixing": {
        "package": "mixing",
        "return_unit": "-",
        "description": "Two-phase turbulent mixing multiplier Theta_TP >= 1.",
        "signature": "(x, mass_flux, dh, rho_f, rho_g, mu_f, gravity, param0) -> float",
    },
    "void_drift": {
        "package": "mixing",
        "return_unit": "J/kg",
        "description": "Equilibrium enthalpy offset Delta h_eq^VD for preferential void drift.",
        "signature": "(alpha_i, alpha_j, g_i, g_j, h_i, h_j, rho_f, rho_g, h_fg, param0) -> float",
    },
    "chf": {
        "package": "chf",
        "return_unit": "W/m^2",
        "description": "Critical heat flux q''_CHF [W/m^2] and spacer grid CHF factor F_s [-].",
        "signature": "(pressure, mass_flux, x_eq, x_in, dh, h_f, h_in, q_flux, is_cold_wall, y_axial, grid_loss_k, use_grid_factor, tdc_eff, f_chf_override) -> tuple[float, float]",
    },
    "spacer_grid_loss": {
        "package": "spacer_grids",
        "return_unit": "-",
        "description": "Spacer-grid localized pressure-loss coefficient K (static or Re-dependent).",
        "signature": "(re, f_darcy, dh, cell_frac, strap_height, eps_struct, p3, p4, p5, p6, p7, p8, p9) -> float",
    },
    "spacer_grid_mixing": {
        "package": "spacer_grids",
        "return_unit": "-",
        "description": "Post-grid turbulent mixing & secondary-flow axial decay model.",
        "signature": "(dz_downstream, dh, param0, param1, param2) -> float",
    },
    "spacer_grid_htc": {
        "package": "spacer_grids",
        "return_unit": "-",
        "description": "Post-grid convective heat transfer enhancement ratio Nu / Nu_0 >= 1.",
        "signature": "(dz_downstream, dh, blockage, vane_blockage, vane_angle_rad) -> float",
    },
    "nozzle_blockage": {
        "package": "nozzles",
        "return_unit": "-",
        "description": "Localized end-nozzle or axial blockage loss coefficient K(eps).",
        "signature": "(blockage_ratio) -> float",
    },
    "nozzle_spider": {
        "package": "nozzles",
        "return_unit": "-",
        "description": "RCCA spider proximity factor in [0, 1] at the upper nozzle.",
        "signature": "(insertion, decay_fraction) -> float",
    },
}


@dataclass(frozen=True)
class ParameterSpec:
    """Declarative specification for a tunable scalar model parameter (strict SI)."""

    name: str
    type: str = "float"  # "float", "int", "bool", "string", "enum"
    default: Any = None
    unit: str = "-"
    description: str = ""
    min_val: float | None = None
    max_val: float | None = None
    choices: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "type": self.type,
            "default": self.default,
            "unit": self.unit,
            "description": self.description,
        }
        if self.min_val is not None:
            out["min"] = self.min_val
        if self.max_val is not None:
            out["max"] = self.max_val
        if self.choices:
            out["choices"] = list(self.choices)
        return out

    def to_json_schema(self) -> dict[str, Any]:
        type_map = {
            "float": "number",
            "int": "integer",
            "bool": "boolean",
            "string": "string",
            "enum": "string",
        }
        schema: dict[str, Any] = {
            "type": type_map.get(self.type, "string"),
            "description": f"{self.description} [{self.unit}]".strip() if self.unit else self.description,
        }
        if self.default is not None:
            schema["default"] = self.default
        if self.min_val is not None:
            schema["minimum"] = self.min_val
        if self.max_val is not None:
            schema["maximum"] = self.max_val
        if self.choices:
            schema["enum"] = list(self.choices)
        return schema


@dataclass(frozen=True)
class ModelMetadata:
    """Registry record describing a single pluggable closure correlation."""

    category: str
    name: str
    display_name: str
    description: str
    reference: str
    kernel: Callable[..., Any]
    params_schema: tuple[ParameterSpec, ...] = ()
    default: bool = False
    extra: tuple[tuple[str, Any], ...] = ()

    def extra_dict(self) -> dict[str, Any]:
        return dict(self.extra)

    def get_extra(self, key: str, default: Any = None) -> Any:
        for k, v in self.extra:
            if k == key:
                return v
        return default

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable metadata dictionary (excludes non-serializable callables)."""
        serializable_extra: dict[str, Any] = {}
        for k, v in self.extra:
            if isinstance(v, (bool, int, float, str)) or v is None:
                serializable_extra[k] = v
            elif isinstance(v, (list, tuple)) and all(isinstance(x, (bool, int, float, str)) for x in v):
                serializable_extra[k] = list(v)
        return {
            "category": self.category,
            "name": self.name,
            "display_name": self.display_name,
            "description": self.description,
            "reference": self.reference,
            "default": self.default,
            "params_schema": [p.to_dict() for p in self.params_schema],
            "defaults": {p.name: p.default for p in self.params_schema if p.default is not None},
            "meta": serializable_extra,
        }


def coerce_params_schema(
    raw: Mapping[str, Any] | tuple[ParameterSpec, ...] | list[ParameterSpec] | None,
) -> tuple[ParameterSpec, ...]:
    """Normalize optional `params_schema` passed to `@register_model` into `tuple[ParameterSpec, ...]`."""
    if raw is None:
        return ()
    if isinstance(raw, Mapping):
        specs: list[ParameterSpec] = []
        for pname, pdef in raw.items():
            if isinstance(pdef, ParameterSpec):
                specs.append(pdef)
            elif isinstance(pdef, Mapping):
                specs.append(
                    ParameterSpec(
                        name=str(pname),
                        type=str(pdef.get("type", "float")),
                        default=pdef.get("default"),
                        unit=str(pdef.get("unit", "-")),
                        description=str(pdef.get("description", "")),
                        min_val=pdef.get("min_val", pdef.get("min")),
                        max_val=pdef.get("max_val", pdef.get("max")),
                        choices=tuple(pdef.get("choices") or ()),
                    )
                )
            else:
                specs.append(ParameterSpec(name=str(pname), default=pdef))
        return tuple(specs)
    return tuple(raw)
