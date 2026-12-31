"""Chexal-Lellouche (1992) full-range drift-flux void fraction correlation."""

from __future__ import annotations

import math

from numba import njit

from pysubchannel.closures.registry import register_model


@register_model(
    category="void_fraction",
    name="chexal_lellouche",
    display_name="Chexal-Lellouche (1992)",
    description="Full-range flow-regime-independent drift-flux void fraction correlation (PSBT validated).",
    reference="Chexal et al. (1992), Prog. Nucl. Energy 27(4):255–295",
    default=True,
)
@njit(cache=True)
def void_fraction_chexal_lellouche(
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
    """Void fraction via the full-range Chexal-Lellouche (1992) Drift-Flux correlation.

    Pure SI implementation for vertical upward steam-water flow.
    """
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    g_abs = max(abs(mass_flux), 1.0)
    rho_f_s = max(rho_f, 1e-6)
    rho_g_s = max(rho_g, 1e-6)
    j_g = g_abs * x / rho_g_s
    j_f = g_abs * (1.0 - x) / rho_f_s
    j_tot = j_g + j_f

    re_g = g_abs * x * dh / max(mu_g, 1e-12)
    re_f = g_abs * (1.0 - x) * dh / max(mu_f, 1e-12)
    re_eff = re_g if (re_g > re_f or re_g == 0.0) else re_f

    a1 = 1.0 / (1.0 + math.exp(-min(re_eff / 60000.0, 50.0)))
    b1 = 0.8 if a1 > 0.8 else a1

    rho_ratio = min(max(rho_g_s / rho_f_s, 1e-6), 0.999)
    k0 = b1 + (1.0 - b1) * (rho_ratio ** 0.25)
    r_exp = (1.0 + 1.57 * rho_ratio) / max(1.0 - b1, 1e-6)

    p_crit = 22.120e6
    p_c = min(max(pressure, 1.0e4), p_crit * 0.999)
    c1 = 4.0 * p_crit * p_crit / (p_c * (p_crit - p_c))
    denom_l = max(1.0 - math.exp(-min(c1, 500.0)), 1e-12)

    c5 = math.sqrt(150.0 * rho_ratio)
    if c5 >= 1.0:
        c2 = 1.0
    else:
        arg2 = min(c5 / max(1.0 - c5, 1e-9), 500.0)
        c2 = 1.0 / max(1.0 - math.exp(-arg2), 1e-12)

    c3 = 2.0 * math.exp(-min(abs(re_f) / 60000.0, 50.0))
    if c3 < 0.50:
        c3 = 0.50

    d2 = 0.09144  # 3.6 in (Chexal-Lellouche, 1992)
    c7 = (d2 / max(dh, 1e-5)) ** 0.6
    if c7 >= 1.0:
        c4 = 1.0
    else:
        c8 = c7 / max(1.0 - c7, 1e-9)
        c4 = 1.0 / max(1.0 - math.exp(-min(c8, 500.0)), 1e-12)

    drho = max(rho_f_s - rho_g_s, 0.0)
    vgj_base = (
        1.41
        * ((drho * gravity * max(sigma, 1e-6)) / (rho_f_s * rho_f_s)) ** 0.25
        * c2
        * c3
        * c4
    )

    # Implicit root f(alpha) = alpha * (C0(alpha) * j_tot + v_gj(alpha)) - j_g = 0 on (0, 1)
    lo = 0.0
    hi = 1.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        l_val = (1.0 - math.exp(-min(c1 * mid, 500.0))) / denom_l
        c0 = l_val / max(k0 + (1.0 - k0) * (mid ** r_exp), 1e-9)
        vgj = vgj_base * ((1.0 - mid) ** b1)
        f_mid = mid * (c0 * j_tot + vgj) - j_g
        if f_mid < 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-9:
            break

    return min(1.0, max(0.0, 0.5 * (lo + hi)))
