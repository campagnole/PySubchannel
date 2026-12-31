"""CTF / Paik et al. Reynolds-dependent spacer-grid pressure-loss correlation."""

from __future__ import annotations

from numba import njit

from pysubchannel.closures.registry import register_model


@njit(cache=True)
def ctf_paik_grid_k(re: float, eps: float, floss: float = 1.0) -> float:
    """CTF / Paik et al. spacer loss correlation: min(20, 196 * Re^-0.333) * floss * eps^2."""
    a = min(max(eps, 0.0), 0.89)
    if a <= 0.0:
        return 0.0
    re_eff = max(re, 1.0e3)
    coef = min(20.0, 196.0 * (re_eff ** -0.333))
    return coef * max(floss, 0.0) * a * a


@register_model(
    category="spacer_grid_loss",
    name="ctf_paik",
    display_name="CTF / Paik",
    description="CTF spacer-grid loss correlation min(20, 196 * Re^-0.333) * eps^2.",
    reference="COBRA-TF / Paik et al.",
    re_dependent=True,
)
@njit(cache=True)
def ctf_paik_grid_k_excess(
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
    """Unified 13-arg dynamic CTF / Paik kernel."""
    _ = (f_darcy, dh, strap_height, p3, p4, p5, p6, p7, p8, p9)
    if cell_frac <= 0.0 or eps_struct <= 0.0:
        return 0.0
    return cell_frac * ctf_paik_grid_k(re, eps_struct)
