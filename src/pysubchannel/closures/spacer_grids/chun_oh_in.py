"""Chun & Oh (1998) / In et al. (2002) mechanistic 4-component spacer-grid pressure-loss model."""

from __future__ import annotations

import math

from numba import njit

from pysubchannel.closures.base import ParameterSpec
from pysubchannel.closures.registry import register_model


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
    """Full mechanistic spacer-grid pressure-loss model (Chun & Oh, 1998; In et al., 2002).

    Implements the four-component decomposition:
      `(k_form_grid, k_fric_grid, k_fric_bundle, k_form_vane)`.
    """
    re_eff = max(re, 100.0)
    dh_eff = max(dh, 1.0e-9)
    l_strap = max(strap_height, 0.0)
    eps_c = min(max(eps_tot, 0.0), 0.85)
    inv_open2 = 1.0 / ((1.0 - eps_c) * (1.0 - eps_c))

    # Term A: Structural grid form drag (Eq. A.2 or Eq. A.3)
    if form_mode_in_re > 0.5:
        cd_g = max(in_cd_a - in_cd_b * math.log10(re_eff), 0.1)
        k_form_grid = cd_g * eps_c * inv_open2
    else:
        k_form_grid = max(k_form_static, 0.0)

    # Term B: Flat-plate friction on straps with laminar -> turbulent transition (Eqs. A.4-A.6)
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

    # Term C: Accelerated friction on fuel rods inside the grid span (Eqs. A.7-A.9)
    if l_strap <= 0.0:
        k_fric_bundle = 0.0
    else:
        if re_eff < 30000.0:
            lam = 0.316 * (re_eff ** -0.25)
        else:
            lam = 0.184 * (re_eff ** -0.20)
        k_fric_bundle = lam * (l_strap / dh_eff) * inv_open2

    # Term D: Mixing-vane form drag (Eq. A.10)
    k_vane = max(k_form_vane, 0.0)

    return k_form_grid, k_fric_grid, k_fric_bundle, k_vane


@register_model(
    category="spacer_grid_loss",
    name="chun_oh_in",
    display_name="Chun & Oh (1998) / In et al. (2002)",
    description="Full 4-component mechanistic spacer-grid loss model with projected area and dynamic Re_L.",
    reference="Chun & Oh (1998), JNST 35(7):508–510; In et al. (2002), Nucl. Technol. 139:72–79",
    params_schema=(
        ParameterSpec(
            name="chun_oh_form_mode",
            type="enum",
            default="component_sum",
            unit="-",
            choices=("component_sum", "in_reynolds"),
            description="Structural form-drag mode (Eq. A.2 component sum or Eq. A.3 Re-dependent C_d0)",
        ),
    ),
    re_dependent=True,
)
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
    """Excess dynamic loss coefficient `Delta K` of Chun & Oh (1998) / In et al. (2002)."""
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
