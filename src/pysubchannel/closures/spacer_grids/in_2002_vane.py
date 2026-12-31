"""In et al. (2002) vaned mechanistic spacer-grid pressure-loss correlation."""

from __future__ import annotations

import math

from numba import njit

from pysubchannel.closures.registry import register_model


@njit(cache=True)
def in_2002_vane_grid_k_components(
    re: float,
    dh: float,
    strap_height: float,
    eps_struct: float,
    eps_vane: float,
    vane_angle_rad: float,
) -> tuple[float, float, float, float]:
    """In et al. (2002) vaned spacer-grid four-component loss decomposition.

    Returns `(k_form_grid, k_fric_grid, k_fric_bundle, k_form_vane)`.
    Strictly returns `k_form_vane == 0.0` when `eps_vane <= 0` or `vane_angle_rad <= 0`.
    """
    re_eff = max(re, 1.0e3)
    dh_eff = max(dh, 1.0e-9)
    l_strap = max(strap_height, 0.0)
    a = min(max(eps_struct, 0.0), 0.85)
    av = min(max(eps_vane, 0.0), 0.60)
    inv_open2 = 1.0 / ((1.0 - a) * (1.0 - a))

    k_form_grid = (1.32 * a) * inv_open2 if a > 0.0 else 0.0
    if av > 0.0 and vane_angle_rad > 0.0:
        phi = min(vane_angle_rad, math.radians(60.0))
        tan_phi = math.tan(phi)
        k_form_vane = (1.15 * av * (tan_phi ** 1.15)) * inv_open2
    else:
        k_form_vane = 0.0

    if l_strap <= 0.0:
        k_fric_grid = 0.0
        k_fric_bundle = 0.0
    else:
        re_l = max(re_eff * (l_strap / dh_eff), 1.0e3)
        log_rel = math.log10(re_l)
        cf_strap = 0.455 / (log_rel ** 2.58)
        f_rod = 0.184 * (re_eff ** -0.20)
        k_fric_grid = (2.2 * cf_strap * (l_strap / dh_eff)) * inv_open2
        k_fric_bundle = (f_rod * (l_strap / dh_eff)) * inv_open2

    return k_form_grid, k_fric_grid, k_fric_bundle, k_form_vane


@register_model(
    category="spacer_grid_loss",
    name="in_2002_vane",
    display_name="In et al. (2002) Vaned",
    description="Vaned mechanistic correlation with tan(phi)^1.15 vane drag and dynamic Re_L.",
    reference="In et al. (2002), Nucl. Technol. 139:72–79",
    re_dependent=True,
)
@njit(cache=True)
def in_2002_vane_grid_k_excess(
    re: float,
    f_darcy: float,
    dh: float,
    cell_frac: float,
    strap_height: float,
    eps_struct: float,
    p3: float,
    p4: float,
    p5: float,
    p6: float,
    p7: float,
    p8: float,
    p9: float,
) -> float:
    """Unified 13-arg dynamic kernel for In et al. (2002) vaned model (`p5=eps_vane`, `p6=vane_angle_rad`)."""
    _ = (p3, p4, p7, p8, p9)
    if cell_frac <= 0.0 or strap_height <= 0.0:
        return 0.0
    k_fg, k_frg, k_frb, k_fv = in_2002_vane_grid_k_components(
        re, dh, strap_height, eps_struct, p5, p6
    )
    k_bare_span = f_darcy * (strap_height / max(dh, 1.0e-9))
    k_excess = (k_fg + k_frg + k_frb + k_fv) - k_bare_span
    if k_excess <= 0.0:
        return 0.0
    return cell_frac * k_excess
