"""Saha-Zuber (1974) Peclet-number NVG criterion + Levy (1967) true flow quality."""

from __future__ import annotations

import math

from numba import njit

from pysubchannel.closures.registry import register_model


@njit(cache=True)
def saha_zuber_levy_quality(
    x_eq: float,
    q_flux: float,
    mass_flux: float,
    dh: float,
    cp_f: float,
    k_f: float,
    h_fg: float,
) -> float:
    """Compute the true flow quality x via Saha-Zuber (NVG) + Levy profile."""
    if q_flux <= 0.0 or mass_flux <= 1e-9 or h_fg <= 1e-6:
        return min(1.0, max(0.0, x_eq))

    pe = mass_flux * dh * cp_f / max(k_f, 1e-12)
    if pe <= 70000.0:
        dt_sub_d = 0.0022 * q_flux * dh / max(k_f, 1e-12)
    else:
        dt_sub_d = 153.8 * q_flux / max(mass_flux * cp_f, 1e-12)

    x_d = -cp_f * dt_sub_d / h_fg
    if x_eq <= x_d:
        return 0.0

    # Levy (1967) exponential profile
    if x_d < -1e-9:
        ratio = x_eq / x_d - 1.0
        x_true = x_eq - x_d * math.exp(max(ratio, -50.0))
    else:
        x_true = x_eq

    return min(1.0, max(0.0, x_true))


@register_model(
    category="subcooled_boiling",
    name="saha_zuber",
    display_name="Saha-Zuber (1974) + Levy",
    description="Classic Peclet-number (Pe = 70,000) subcooled boiling NVG criterion + Levy profile.",
    reference="Saha & Zuber (1974); Levy (1967)",
)
@njit(cache=True)
def saha_zuber_levy_quality_kernel(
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
    """Unified 10-arg subcooled boiling kernel dispatching to `saha_zuber_levy_quality`."""
    _ = (pressure, rho_f, mu_f)
    return saha_zuber_levy_quality(x_eq, q_flux, mass_flux, dh, cp_f, k_f, h_fg)
