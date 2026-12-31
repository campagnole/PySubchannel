"""Yao, Hochreiter & Leech (1982) post-grid convective heat transfer enhancement Nu/Nu_0."""

from __future__ import annotations

import math

from numba import njit

from pysubchannel.closures.registry import register_model


@register_model(
    category="spacer_grid_htc",
    name="yhl",
    display_name="Yao, Hochreiter & Leech (1982)",
    description="Post-grid convective Nusselt enhancement Nu/Nu_0 from blockage wake and vane swirl.",
    reference="Yao, Hochreiter & Leech (1982), J. Heat Transfer 104:76–81",
    default=True,
)
@njit(cache=True)
def yhl_htc_multiplier(
    dz_downstream: float,
    dh: float,
    blockage: float,
    vane_blockage: float,
    vane_angle_rad: float,
) -> float:
    """Convective heat-transfer enhancement factor Nu/Nu_0 of Yao, Hochreiter & Leech (1982)."""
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
