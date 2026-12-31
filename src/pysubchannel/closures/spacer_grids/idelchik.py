"""Idel'chik (1986) orifice contraction-expansion spacer-grid loss correlation."""

from __future__ import annotations

import math

from numba import njit

from pysubchannel.closures.registry import register_model


@njit(cache=True)
def idelchik_grid_k(eps: float) -> float:
    """Idel'chik (1986) geometric orifice contraction-expansion loss coefficient."""
    a = min(max(eps, 0.0), 0.89)
    if a <= 0.0:
        return 0.0
    ratio = (math.sqrt(0.5 * a) + a) / (1.0 - a)
    return ratio * ratio


@register_model(
    category="spacer_grid_loss",
    name="idelchik",
    display_name="Idel'chik (1986) Orifice",
    description="Geometric orifice contraction-expansion loss [(sqrt(0.5*eps) + eps)/(1 - eps)]^2.",
    reference="Idel'chik (1986)",
    re_dependent=False,
)
@njit(cache=True)
def idelchik_grid_k_kernel(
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
    """Unified 13-arg static kernel for Idel'chik (1986)."""
    _ = (re, f_darcy, dh, strap_height, p3, p4, p5, p6, p7, p8, p9)
    if cell_frac <= 0.0 or eps_struct <= 0.0:
        return 0.0
    return cell_frac * idelchik_grid_k(eps_struct)
