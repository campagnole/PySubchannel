from __future__ import annotations

import math

from numba import njit


@njit(cache=True)
def rehme_drag_cv(re: float) -> float:
    """Coeficiente de arrasto modificado C_v(Re) de Rehme (1973) para grades espaçadoras."""
    re_eff = max(re, 1.0e3)
    cv = 3.5 + 73.14 * (re_eff ** -0.264) + 2.79e10 * (re_eff ** -2.79)
    return min(cv, 20.0)


@njit(cache=True)
def rehme_grid_k(re: float, eps2: float) -> float:
    """Perda de carga localizada de Rehme (1973): K = C_v(Re) * eps^2."""
    if eps2 <= 0.0:
        return 0.0
    return rehme_drag_cv(re) * eps2


@njit(cache=True)
def in_detailed_grid_k(
    eps_strap: float,
    eps_spring: float,
    eps_vane: float,
    strap_height: float,
    dh: float,
    cd_strap: float = 2.75,
    cd_spring: float = 1.4,
    cd_vane: float = 1.0,
    f_strap: float = 0.02,
) -> float:
    """Decomposição geométrica detalhada de perda de carga (In, 2001 / Chun & Oh, 1998)."""
    es = max(eps_strap, 0.0)
    esp = max(eps_spring, 0.0)
    ev = max(eps_vane, 0.0)
    eps_tot = min(es + esp + ev, 0.85)
    if eps_tot <= 0.0:
        return 0.0

    inv_open2 = 1.0 / ((1.0 - eps_tot) * (1.0 - eps_tot))
    k_form = (cd_strap * es + cd_spring * esp + cd_vane * ev) * inv_open2
    k_fric = f_strap * (max(strap_height, 0.0) / max(dh, 1.0e-6)) * es * inv_open2
    return k_form + k_fric


@njit(cache=True)
def yhl_htc_multiplier(
    dz_downstream: float,
    dh: float,
    blockage: float,
    vane_blockage: float,
    vane_angle_rad: float,
) -> float:
    """Fator de intensificação convectiva Nu/Nu_0 de Yao, Hochreiter & Leech (1982)."""
    if dz_downstream < 0.0 or dh <= 0.0:
        return 1.0
    eps = max(blockage, 0.0)
    av = max(vane_blockage, 0.0)
    if eps <= 0.0 and av <= 0.0:
        return 1.0

    z_over_dh = dz_downstream / dh
    term_block = 1.0 + 5.55 * eps * eps * math.exp(-0.13 * z_over_dh)

    if av > 0.0 and vane_angle_rad > 0.0:
        phi = min(vane_angle_rad, math.radians(60.0))
        tan_phi = math.tan(phi)
        term_vane = (1.0 + (av * av) * (tan_phi * tan_phi) * math.exp(-0.34 * z_over_dh)) ** 0.4
    else:
        term_vane = 1.0

    return term_block * term_vane


@njit(cache=True)
def w3_spacer_factor_tong(mass_flux: float, tdc_eff: float) -> float:
    """Fator de espaçador F_s de Tong (1972) aplicado ao CHF Westinghouse W-3 (unidades SI)."""
    if tdc_eff <= 0.0:
        return 1.0
    g_m = abs(mass_flux) * 737.3381e-6
    return 1.0 + 0.03 * g_m * ((tdc_eff / 0.019) ** 0.35)
