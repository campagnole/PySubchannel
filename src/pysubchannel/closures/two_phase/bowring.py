"""Bowring (1962) NVG bubble-departure + Levy (1967) true flow quality profile."""

from __future__ import annotations

import math

from numba import njit

from pysubchannel.closures.registry import register_model


@register_model(
    category="subcooled_boiling",
    name="bowring",
    display_name="Bowring (1962) + Levy",
    description="Bowring (HPR-10) subcooled boiling NVG criterion with Levy true-quality profile (PSBT best fit).",
    reference="Bowring (1962), HPR-10; Levy (1967)",
    default=True,
)
@njit(cache=True)
def bowring_levy_quality(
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
    """Compute the true flow quality x via Bowring (1962) departure + Levy profile."""
    if q_flux <= 0.0 or mass_flux <= 1e-9 or h_fg <= 1e-6:
        return min(1.0, max(0.0, x_eq))

    # Bowring (1962, HPR-10) empirical parameter: eta = (14 + 0.1 * P_bar) * 1e-6 [K.m^3/W]
    p_bar = max(pressure, 1.0e4) * 1.0e-5
    eta = (14.0 + 0.1 * p_bar) * 1.0e-6
    v_l = max(abs(mass_flux) / max(rho_f, 1.0), 1e-4)
    dt_sub_d = eta * q_flux / v_l

    # Physical limit for onset of nucleate boiling (T_w >= T_sat via Dittus-Boelter)
    re_l = max(abs(mass_flux) * dh / max(mu_f, 1e-12), 1.0)
    pr_l = max(cp_f * mu_f / max(k_f, 1e-12), 0.1)
    h_1ph = 0.023 * (re_l ** 0.8) * (pr_l ** 0.4) * k_f / max(dh, 1e-6)
    dt_onb = q_flux / max(h_1ph, 1.0)
    if dt_sub_d > dt_onb:
        dt_sub_d = dt_onb

    x_d = -cp_f * dt_sub_d / h_fg
    if x_eq <= x_d:
        return 0.0

    if x_d < -1e-9:
        ratio = x_eq / x_d - 1.0
        x_true = x_eq - x_d * math.exp(max(ratio, -50.0))
    else:
        x_true = x_eq

    return min(1.0, max(0.0, x_true))
