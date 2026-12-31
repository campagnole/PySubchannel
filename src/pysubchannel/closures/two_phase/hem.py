"""Homogeneous Equilibrium Model (HEM) void fraction correlation."""

from __future__ import annotations

from numba import njit

from pysubchannel.closures.registry import register_model


@njit(cache=True)
def void_fraction_hem(x: float, rho_f: float, rho_g: float) -> float:
    """Void fraction from the Homogeneous Equilibrium Model (HEM, slip ratio S = 1)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    vg_term = x / rho_g
    vf_term = (1.0 - x) / rho_f
    return vg_term / (vg_term + vf_term)


@register_model(
    category="void_fraction",
    name="hem",
    display_name="HEM (Homogeneous Equilibrium)",
    description="Zero-slip Homogeneous Equilibrium Model (C0 = 1, v_gj = 0).",
    reference="Standard HEM",
)
@njit(cache=True)
def void_fraction_hem_kernel(
    x: float,
    mass_flux: float,
    pressure: float,
    dh: float,
    rho_f: float,
    rho_g: float,
    mu_f: float,
    mu_g: float,
    sigma: float,
    gravity: float,
) -> float:
    """Unified 10-arg void-fraction kernel dispatching to `void_fraction_hem`."""
    _ = (mass_flux, pressure, dh, mu_f, mu_g, sigma, gravity)
    return void_fraction_hem(x, rho_f, rho_g)
