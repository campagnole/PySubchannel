"""Zuber-Findlay (1965) Drift-Flux void fraction correlation for PWR bundles."""

from __future__ import annotations

import math

from numba import njit

from pysubchannel.closures.registry import register_model


@njit(cache=True)
def void_fraction_drift_flux(
    x: float,
    mass_flux: float,
    rho_f: float,
    rho_g: float,
    sigma: float,
    gravity: float,
) -> float:
    """Void fraction via Zuber-Findlay (1965) Drift-Flux correlation for PWR bundles."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    g_abs = max(abs(mass_flux), 1.0)
    drho = max(rho_f - rho_g, 0.0)
    v_gj = 1.41 * ((sigma * gravity * drho) / (rho_f * rho_f)) ** 0.25 * math.sqrt(1.0 - x)
    c0 = 1.0 + 0.13 * (1.0 - x)

    denom = rho_g * (c0 * (x / rho_g + (1.0 - x) / rho_f) + v_gj / g_abs)
    alpha = x / denom
    return min(1.0, max(0.0, alpha))


@register_model(
    category="void_fraction",
    name="drift_flux",
    display_name="Drift-Flux (Zuber-Findlay, 1965)",
    description="Classic Zuber-Findlay drift-flux void fraction model for vertical PWR rod bundles.",
    reference="Zuber & Findlay (1965)",
)
@njit(cache=True)
def void_fraction_drift_flux_kernel(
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
    """Unified 10-arg void-fraction kernel dispatching to `void_fraction_drift_flux`."""
    _ = (pressure, dh, mu_f, mu_g)
    return void_fraction_drift_flux(x, mass_flux, rho_f, rho_g, sigma, gravity)
