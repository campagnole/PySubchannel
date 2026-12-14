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
def chun_oh_grid_loss_components(
    re: float,
    dh: float,
    strap_height: float,
    eps_tot: float,
    k_form_static: float,
    form_mode_in_re: float,
    af_over_a0: float,
    k_form_vane: float,
    re_l_crit: float = 30000.0,
    in_cd_a: float = 2.75,
    in_cd_b: float = 0.27,
) -> tuple[float, float, float, float]:
    """Modelo mecanístico completo de perda de carga em grades espaçadoras (Anexo A, Santos 2012).

    Implementa Chun & Oh (1998) e In et al. (2002) conforme Eqs. (A.1)-(A.10) e Tabela A.1
    de Santos (2012, pp. 178-180), retornando a decomposição:
      `(k_form_grid, k_fric_grid, k_fric_bundle, k_form_vane)`.
    """
    re_eff = max(re, 100.0)
    dh_eff = max(dh, 1.0e-9)
    l_strap = max(strap_height, 0.0)
    eps_c = min(max(eps_tot, 0.0), 0.85)
    inv_open2 = 1.0 / ((1.0 - eps_c) * (1.0 - eps_c))

    # Termo A: Arrasto de forma da grade estrutural (Eq. A.2 ou Eq. A.3)
    if form_mode_in_re > 0.5:
        cd_g = max(in_cd_a - in_cd_b * math.log10(re_eff), 0.1)
        k_form_grid = cd_g * eps_c * inv_open2
    else:
        k_form_grid = max(k_form_static, 0.0)

    # Termo B: Atrito de placa plana nas tiras com transição laminar -> turbulento (Eqs. A.4-A.6)
    re_l = re_eff * l_strap / dh_eff
    if re_l <= 1.0 or af_over_a0 <= 0.0 or l_strap <= 0.0:
        k_fric_grid = 0.0
    else:
        re_crit = max(re_l_crit, 100.0)
        re_lt = min(re_l, re_crit)
        frac_lam = re_lt / re_l
        cf_lam = 1.328 / math.sqrt(re_lt)
        if re_l > re_crit:
            log_rel = math.log10(re_l)
            cf_tur = 0.455 / (log_rel ** 2.58)
            cf_eff = cf_lam * frac_lam + cf_tur * (1.0 - frac_lam)
        else:
            cf_eff = cf_lam
        k_fric_grid = cf_eff * af_over_a0 * inv_open2

    # Termo C: Atrito acelerado nas varetas no interior da grade (Eqs. A.7-A.9)
    if l_strap <= 0.0:
        k_fric_bundle = 0.0
    else:
        if re_eff < 30000.0:
            lam = 0.316 * (re_eff ** -0.25)
        else:
            lam = 0.184 * (re_eff ** -0.20)
        k_fric_bundle = lam * (l_strap / dh_eff) * inv_open2

    # Termo D: Arrasto de forma das aletas misturadoras (Eq. A.10)
    k_vane = max(k_form_vane, 0.0)

    return k_form_grid, k_fric_grid, k_fric_bundle, k_vane


@njit(cache=True)
def chun_oh_grid_k_excess(
    re: float,
    f_darcy_solver: float,
    dh: float,
    cell_frac: float,
    strap_height: float,
    eps_tot: float,
    k_form_static: float,
    form_mode_in_re: float,
    af_over_a0: float,
    k_form_vane: float,
    re_l_crit: float = 30000.0,
    in_cd_a: float = 2.75,
    in_cd_b: float = 0.27,
) -> float:
    """Coeficiente de perda excedente `Delta K` do modelo Anexo A sobre o atrito liso já no solver.

    Como a equação de quantidade de movimento axial já contabiliza `f_darcy_solver * dz / D_h`,
    subtrai-se `f_darcy_solver * L / D_h` para que a perda irreversível total no volume da grade
    seja exatamente igual à Eq. (A.2) sem dupla contagem do atrito de parede nas varetas.
    """
    if cell_frac <= 0.0 or strap_height <= 0.0:
        return 0.0
    k_fg, k_frg, k_frb, k_fv = chun_oh_grid_loss_components(
        re,
        dh,
        strap_height,
        eps_tot,
        k_form_static,
        form_mode_in_re,
        af_over_a0,
        k_form_vane,
        re_l_crit,
        in_cd_a,
        in_cd_b,
    )
    k_bare_span = f_darcy_solver * (strap_height / max(dh, 1.0e-9))
    k_excess = (k_fg + k_frg + k_frb + k_fv) - k_bare_span
    if k_excess <= 0.0:
        return 0.0
    return cell_frac * k_excess


@njit(cache=True)
def yang_chung_mixing_ratio(
    dz_downstream: float,
    dh: float,
    amplitude: float = 3.97558,
    decay_rate: float = 0.387,
    z_offset_dh: float = 0.57,
) -> float:
    """Razão de mistura turbulenta `w' / w'_0` pós-grade de Yang & Chung (1996b; Santos 2012 Eq. 2.22)."""
    if dz_downstream < 0.0 or dh <= 0.0:
        return 1.0
    z_dh = dz_downstream / dh
    return 1.0 + amplitude * math.exp(-decay_rate * (z_dh + z_offset_dh))


@njit(cache=True)
def secondary_flow_decay_factor(
    dz_downstream: float,
    dh: float,
    decay_length_dh: float,
    near_weight: float = 0.0,
    decay_length_near_dh: float = 2.0,
) -> float:
    """Fator adimensional de decaimento axial em `(0, 1]` do escoamento secundário pós-grade.

    Suporta decaimento exponencial simples (padrão *swirl-dominated*, ex.: Karoutas AS) e
    decaimento em duas escalas (padrão *crossflow-dominated*, ex.: Santos 2012 CDTN ASC).
    """
    if dz_downstream <= 0.0 or dh <= 0.0:
        return 1.0
    z_dh = dz_downstream / dh
    l_far = max(decay_length_dh, 1.0e-6)
    f_far = math.exp(-z_dh / l_far)
    w_near = min(max(near_weight, 0.0), 1.0)
    if w_near > 0.0:
        l_near = max(decay_length_near_dh, 1.0e-6)
        f_near = math.exp(-z_dh / l_near)
        return w_near * f_near + (1.0 - w_near) * f_far
    return f_far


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
