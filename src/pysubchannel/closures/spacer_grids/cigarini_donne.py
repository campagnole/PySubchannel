"""Cigarini-Donne (1988) bounded Rehme spacer-grid pressure-loss correlation."""

from __future__ import annotations

from numba import njit

from pysubchannel.closures.registry import register_model
from pysubchannel.closures.spacer_grids.rehme import rehme_drag_cv


@njit(cache=True)
def cigarini_donne_grid_k(re: float, eps: float) -> float:
    """Cigarini-Donne (1988) bounded Rehme loss coefficient: min(C_v(Re) * eps^2, 2.0)."""
    a = min(max(eps, 0.0), 0.89)
    if a <= 0.0:
        return 0.0
    k_val = rehme_drag_cv(re) * a * a
    return min(k_val, 2.0)


@register_model(
    category="spacer_grid_loss",
    name="cigarini_donne",
    display_name="Cigarini–Donne (1988)",
    description="Bounded Rehme spacer-grid drag correlation: min(C_v(Re) * eps^2, 2.0).",
    reference="Cigarini & Dalle Donne (1988)",
    re_dependent=True,
)
@njit(cache=True)
def cigarini_donne_grid_k_excess(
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
    """Unified 13-arg dynamic Cigarini-Donne (1988) kernel."""
    _ = (f_darcy, dh, strap_height, p3, p4, p5, p6, p7, p8, p9)
    if cell_frac <= 0.0 or eps_struct <= 0.0:
        return 0.0
    return cell_frac * cigarini_donne_grid_k(re, eps_struct)
