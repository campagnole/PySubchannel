"""Beus (1970) two-phase turbulent mixing multiplier Theta_TP."""

from __future__ import annotations

import math

from numba import njit

from pysubchannel.closures.base import ParameterSpec
from pysubchannel.closures.registry import register_model


@register_model(
    category="two_phase_mixing",
    name="beus",
    display_name="Beus (1970)",
    description="Two-phase turbulent mixing multiplier peaking at Theta_M at slug-annular transition.",
    reference="Beus (1970), WAPD-T-2438",
    params_schema=(
        ParameterSpec(
            name="beus_theta_m",
            type="float",
            default=5.0,
            unit="-",
            min_val=1.0,
            max_val=20.0,
            description="Peak two-phase mixing multiplier Theta_M at slug-annular transition",
        ),
    ),
    default=True,
)
@njit(cache=True)
def beus_two_phase_mixing_multiplier(
    x: float,
    mass_flux: float,
    dh: float,
    rho_f: float,
    rho_g: float,
    mu_f: float,
    gravity: float = 9.80665,
    theta_m: float = 5.0,
) -> float:
    """Two-phase turbulent mixing multiplier Theta_TP of Beus (1970, WAPD-T-2438).

    Scales the single-phase turbulent mixing coefficient with zero net mass transfer,
    peaking at `theta_m` at the Wallis slug-annular transition (x_M) and decaying
    hyperbolically in the annular regime (x > x_M). Strictly in SI.
    """
    if x <= 0.0 or theta_m <= 1.0:
        return 1.0

    g_abs = max(abs(mass_flux), 1.0)
    rho_f_s = max(rho_f, 1e-6)
    rho_g_s = max(rho_g, 1e-6)
    dh_s = max(dh, 1e-6)
    drho = max(rho_f_s - rho_g_s, 0.0)

    num = 0.4 * math.sqrt(rho_f_s * drho * max(gravity, 0.0) * dh_s) / g_abs + 0.6
    den = math.sqrt(rho_f_s / rho_g_s) + 0.6
    x_m = max(num / max(den, 1e-6), 1e-4)

    if x <= x_m:
        return 1.0 + (theta_m - 1.0) * (x / x_m)

    re_l = max(g_abs * dh_s / max(mu_f, 1e-12), 1.0)
    x0_ratio = 0.57 * (re_l ** 0.0417)
    if x0_ratio > 0.95:
        x0_ratio = 0.95
    x_0 = x0_ratio * x_m
    return 1.0 + (theta_m - 1.0) * (x_m - x_0) / max(x - x_0, 1e-9)
