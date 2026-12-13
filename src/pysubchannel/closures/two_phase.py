from __future__ import annotations

import math

from numba import njit

from pysubchannel.core.properties import interp_1d

__all__ = [
    "beus_two_phase_mixing_multiplier",
    "bowring_levy_quality",
    "chf_epri_si",
    "chf_westinghouse_w3_si",
    "interp_1d",
    "lahey_moody_emvd_enthalpy_offset",
    "phi2_muller_steinhagen_heck",
    "saha_zuber_levy_quality",
    "thom_boiling_wall_superheat",
    "void_fraction_chexal_lellouche",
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
    """Calcula o título real de escoamento x via destacamento de Bowring (1962) + perfil de Levy."""
    if q_flux <= 0.0 or mass_flux <= 1e-9 or h_fg <= 1e-6:
        return min(1.0, max(0.0, x_eq))

    # Parâmetro empírico de Bowring (1962, HPR-10): eta = (14 + 0.1 * P_bar) * 1e-6 [K.m^3/W]
    p_bar = max(pressure, 1.0e4) * 1.0e-5
    eta = (14.0 + 0.1 * p_bar) * 1.0e-6
    v_l = max(abs(mass_flux) / max(rho_f, 1.0), 1e-4)
    dt_sub_d = eta * q_flux / v_l

    # Limite físico de início de ebulição nucleada convectiva (T_w >= T_sat via Dittus-Boelter)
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
    """Fração de vazio via correlação Drift-Flux de Chexal-Lellouche (1992, faixa completa).

    Implementação pura em SI para escoamento vertical ascendente água–vapor.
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

    # Raiz implícita f(alpha) = alpha * (C0(alpha) * j_tot + v_gj(alpha)) - j_g = 0 em (0, 1)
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


@njit(cache=True)
def chf_epri_si(
    pressure: float,
    mass_flux: float,
    x_eq: float,
    x_in: float,
    q_flux: float,
    is_cold_wall: bool = False,
    y_axial: float = 1.0,
    grid_loss_k: float = 1.0,
) -> float:
    """Fluxo Crítico de Calor (CHF) [W/m^2] via EPRI-1 / Columbia (Reddy & Fighetti, 1983).

    Assinatura estritamente no SI (`Pa`, `kg/(m^2.s)`, `-`, `-`, `W/m^2` -> `W/m^2`),
    com conversões imperiais encapsuladas internamente. Faixa nominal:
    P in [1.38, 16.9] MPa, G in [271, 5560] kg/(m^2.s), x_eq in [-0.25, 0.75].
    """
    p_crit_pa = 22.120e6  # 3208.2 psia (EPRI-NP-2609)
    p_r = min(max(pressure / p_crit_pa, 0.01), 0.99)
    g_m = max(abs(mass_flux) * 737.3381e-6, 0.05)  # Mlbm/(hr.ft^2)
    q_m = q_flux / 3.15459075e6  # MBtu/(hr.ft^2)

    p1 = 0.5328
    p2 = 0.1212
    p3 = 1.6151
    p4 = 1.4066
    p5 = -0.3040
    p6 = 0.4843
    p7 = -0.3285
    p8 = -2.0749

    a_val = p1 * (p_r ** p2) * (g_m ** (p5 + p7 * p_r))
    c_val = p3 * (p_r ** p4) * (g_m ** (p6 + p8 * p_r))

    if is_cold_wall:
        g_pow = g_m ** 0.1
        f_a = g_pow
        f_c = 1.183 * g_pow
    else:
        f_a = 1.0
        f_c = 1.0

    f_g = min(max(1.3 - 0.3 * grid_loss_k, 0.55), 1.30)
    c_nu = max(0.25, 1.0 + (y_axial - 1.0) / (1.0 + g_m))
    c_eff = max(c_val * f_c * f_g * c_nu, 1e-6)

    if q_m > 1e-6:
        denom = c_eff + (x_eq - x_in) / q_m
        if denom > 1e-6:
            q_chf_m = (a_val * f_a - x_in) / denom
        else:
            q_chf_m = max(a_val * f_a - x_eq, 0.0) / c_eff
    else:
        q_chf_m = max(a_val * f_a - x_eq, 0.0) / c_eff

    return max(q_chf_m * 3.15459075e6, 1.0e4)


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
    """Multiplicador de mistura turbulenta bifásica Theta_TP de Beus (1970, WAPD-T-2438).

    Escala o coeficiente de mistura turbulenta monofásico sem transferência líquida de massa,
    atingindo pico `theta_m` na transição slug–anular de Wallis (x_M) e decaindo
    hiperbolicamente no regime anular (x > x_M). Estritamente em SI.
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


@njit(cache=True)
def lahey_moody_emvd_enthalpy_offset(
    alpha_i: float,
    alpha_j: float,
    g_i: float,
    g_j: float,
    h_i: float,
    h_j: float,
    rho_f: float,
    rho_g: float,
    h_fg: float,
    k_m: float = 1.4,
) -> float:
    """Diferença de entalpia de equilíbrio Delta h_eq^VD [J/kg] (EMVD — Lahey & Moody, 1977).

    Mapeia o deslocamento de vazio de equilíbrio (alpha_i - alpha_j)_eq em títulos
    saturados limitados x(alpha_eq) in [0, 1] (com atenuação suave no regime anular
    alpha_bar > 0.75), garantindo |Delta h_eq^VD| <= h_fg, antissimetria exata em
    (i <-> j) e redução nula em monofásico (alpha_bar = 0) ou vapor puro (alpha_bar = 1).
    """
    alpha_bar = 0.5 * (alpha_i + alpha_j)
    if alpha_bar <= 0.0 or alpha_bar >= 1.0 or k_m <= 0.0 or h_fg <= 1e-6:
        return 0.0

    g_bar = 0.5 * (abs(g_i) + abs(g_j))
    if g_bar <= 1e-9:
        return 0.0

    f_ann = 1.0 if alpha_bar <= 0.75 else (1.0 - alpha_bar) / 0.25
    dalpha_eq = f_ann * k_m * alpha_bar * ((g_i - g_j) / g_bar)
    a_eq_i = min(1.0, max(0.0, alpha_bar + 0.5 * dalpha_eq))
    a_eq_j = min(1.0, max(0.0, alpha_bar - 0.5 * dalpha_eq))

    rho_f_s = max(rho_f, 1e-6)
    rho_g_s = max(rho_g, 1e-6)
    x_eq_i = (a_eq_i * rho_g_s) / (a_eq_i * rho_g_s + (1.0 - a_eq_i) * rho_f_s)
    x_eq_j = (a_eq_j * rho_g_s) / (a_eq_j * rho_g_s + (1.0 - a_eq_j) * rho_f_s)
    dh_eq = h_fg * (x_eq_i - x_eq_j)

    if dh_eq > 0.0 and alpha_j <= 0.0:
        dh_lim = max(h_i - h_j, 0.0)
        if dh_eq > dh_lim:
            dh_eq = dh_lim
    elif dh_eq < 0.0 and alpha_i <= 0.0:
        dh_lim = min(h_i - h_j, 0.0)
        if dh_eq < dh_lim:
            dh_eq = dh_lim

    return dh_eq
