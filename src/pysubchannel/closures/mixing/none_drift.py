"""Disabled void drift (pure equal-mass turbulent mixing, Delta h_eq^VD = 0)."""

from __future__ import annotations

from numba import njit

from pysubchannel.closures.registry import register_model


@register_model(
    category="void_drift",
    name="none",
    display_name="None (Equal-Mass Mixing Only)",
    description="Pure equal-mass turbulent mixing (SUBCHANFLOW/PSBT default, Delta h_eq^VD = 0).",
    reference="",
    default=True,
    active=False,
)
@njit(cache=True)
def no_void_drift_offset(
    alpha_i: float,
    alpha_j: float,
    g_i: float,
    g_j: float,
    h_i: float,
    h_j: float,
    rho_f: float,
    rho_g: float,
    h_fg: float,
    k_m: float = 0.0,
) -> float:
    """Zero void-drift enthalpy offset [J/kg]."""
    _ = (alpha_i, alpha_j, g_i, g_j, h_i, h_j, rho_f, rho_g, h_fg, k_m)
    return 0.0
