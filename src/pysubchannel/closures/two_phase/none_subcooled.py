"""Equilibrium quality only (subcooled boiling disabled: x_true = clip(x_eq, 0, 1))."""

from __future__ import annotations

from numba import njit

from pysubchannel.closures.registry import register_model


@register_model(
    category="subcooled_boiling",
    name="none",
    display_name="None (Equilibrium Quality Only)",
    description="Disables subcooled boiling; vapor forms only for x_eq > 0.",
    reference="",
)
@njit(cache=True)
def equilibrium_quality_only(
    x_eq: float,
    q_flux: float,
    mass_flux: float,
    pressure: float,
    dh: float,
    rho_f: float,
    cp_f: float,
    mu_f: float,
    k_f: float,
    h_fg: float,
) -> float:
    """Pure thermodynamic equilibrium flow quality x = clip(x_eq, 0, 1)."""
    _ = (q_flux, mass_flux, pressure, dh, rho_f, cp_f, mu_f, k_f, h_fg)
    return min(1.0, max(0.0, x_eq))
