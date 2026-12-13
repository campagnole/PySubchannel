from __future__ import annotations

import math

from numba import njit

from pysubchannel.core.properties import interp_1d

__all__ = [
    "chf_westinghouse_w3_si",
    "interp_1d",
    "phi2_muller_steinhagen_heck",
    "saha_zuber_levy_quality",
    "thom_boiling_wall_superheat",
    "void_fraction_drift_flux",
    "void_fraction_hem",
]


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
    """Calcula o título real de escoamento x via Saha-Zuber (NVG) + perfil de Levy."""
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

    # Perfil exponencial de Levy (1967)
    if x_d < -1e-9:
        ratio = x_eq / x_d - 1.0
        x_true = x_eq - x_d * math.exp(max(ratio, -50.0))
    else:
        x_true = x_eq

    return min(1.0, max(0.0, x_true))


@njit(cache=True)
def void_fraction_hem(x: float, rho_f: float, rho_g: float) -> float:
    """Fração de vazio pelo Modelo Homogêneo de Equilíbrio (HEM)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    vg_term = x / rho_g
    vf_term = (1.0 - x) / rho_f
    return vg_term / (vg_term + vf_term)


@njit(cache=True)
def void_fraction_drift_flux(
    x: float,
    mass_flux: float,
    rho_f: float,
    rho_g: float,
    sigma: float,
    gravity: float,
) -> float:
    """Fração de vazio via Drift-Flux de Zuber-Findlay (1965) para feixes PWR."""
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


@njit(cache=True)
def phi2_muller_steinhagen_heck(
    x: float,
    mass_flux: float,
    dh: float,
    rho_f: float,
    rho_g: float,
    mu_f: float,
    mu_g: float,
) -> float:
    """Multiplicador de atrito bifásico phi_lo^2 de Müller-Steinhagen & Heck (1986)."""
    if x <= 0.0:
        return 1.0

    g_abs = max(abs(mass_flux), 1e-6)
    re_lo = g_abs * dh / max(mu_f, 1e-12)
    re_go = g_abs * dh / max(mu_g, 1e-12)

    f_lo = 64.0 / max(re_lo, 1.0) if re_lo < 2300.0 else 0.184 * (re_lo ** -0.2)
    f_go = 64.0 / max(re_go, 1.0) if re_go < 2300.0 else 0.184 * (re_go ** -0.2)

    ratio_b_a = (f_go * rho_f) / max(f_lo * rho_g, 1e-12)
    if x >= 1.0:
        return ratio_b_a

    return (1.0 + 2.0 * (ratio_b_a - 1.0) * x) * ((1.0 - x) ** (1.0 / 3.0)) + ratio_b_a * (x ** 3)


@njit(cache=True)
def thom_boiling_wall_superheat(q_flux: float, pressure: float) -> float:
    """Superaquecimento de parede Delta T_sat [K] em ebulição nucleada (Thom, 1965)."""
    if q_flux <= 0.0:
        return 0.0
    q_mw = q_flux * 1.0e-6
    return 22.65 * math.sqrt(q_mw) * math.exp(-pressure / 8.7e6)


@njit(cache=True)
def chf_westinghouse_w3_si(
    pressure: float,
    mass_flux: float,
    x_eq: float,
    dh: float,
    h_f: float,
    h_in: float,
) -> float:
    """Fluxo Crítico de Calor (CHF) [W/m^2] pela correlação Westinghouse W-3 (Tong, 1967)."""
    p_psia = pressure * 1.450377377e-4
    g_m = abs(mass_flux) * 737.3381e-6
    de_in = dh * 39.37007874
    dh_sub_in = max(h_f - h_in, 0.0) * 4.29922614e-4

    xe = min(max(x_eq, -0.25), 0.30)

    term1 = (2.022 - 0.0004302 * p_psia) + (0.1722 - 0.0000984 * p_psia) * math.exp(
        (18.177 - 0.004129 * p_psia) * xe
    )
    term2 = (0.1484 - 1.596 * xe + 0.1729 * xe * abs(xe)) * g_m + 1.037
    term3 = 1.157 - 0.869 * xe
    term4 = 0.2664 + 0.8357 * math.exp(-3.151 * de_in)
    term5 = 0.8258 + 0.000794 * dh_sub_in

    q_chf_mb = term1 * term2 * term3 * term4 * term5
    q_chf_si = q_chf_mb * 3.15459075e6
    return max(q_chf_si, 1.0e4)
