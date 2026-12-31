"""Detailed geometric pressure-loss decomposition (In, 2001 / Chun & Oh, 1998)."""

from __future__ import annotations

from numba import njit

from pysubchannel.closures.registry import register_model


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
    """Detailed geometric pressure-loss decomposition (In, 2001 / Chun & Oh, 1998)."""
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


@register_model(
    category="spacer_grid_loss",
    name="detailed_geometric",
    display_name="Geometric (In, 2001)",
    description="Static geometric decomposition into strap, spring/dimple, vane form drag, and strap friction.",
    reference="In (2001) / Chun & Oh (1998)",
    re_dependent=False,
)
@njit(cache=True)
def in_detailed_grid_k_kernel(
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
    """Unified 13-arg static kernel for `in_detailed_grid_k`.

    Slots: `p3=eps_strap`, `p4=eps_spring`, `p5=eps_vane`, `p6=f_strap`,
    `p7=cd_strap`, `p8=cd_spring`, `p9=cd_vane`.
    """
    _ = (re, f_darcy, eps_struct)
    if cell_frac <= 0.0:
        return 0.0
    return cell_frac * in_detailed_grid_k(p3, p4, p5, strap_height, dh, p7, p8, p9, p6)
