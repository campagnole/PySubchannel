"""Rehme (1973) spacer-grid pressure-loss correlation: K = C_v(Re) * eps^2."""

from __future__ import annotations

from numba import njit

from pysubchannel.closures.base import ParameterSpec
from pysubchannel.closures.registry import register_model


@njit(cache=True)
def rehme_drag_cv(re: float) -> float:
    """Modified drag coefficient C_v(Re) of Rehme (1973) for spacer grids."""
    re_eff = max(re, 1.0e3)
    cv = 3.5 + 73.14 * (re_eff ** -0.264) + 2.79e10 * (re_eff ** -2.79)
    return min(cv, 20.0)


@njit(cache=True)
def rehme_grid_k(re: float, eps2: float) -> float:
    """Localized pressure-loss coefficient of Rehme (1973): K = C_v(Re) * eps^2."""
    if eps2 <= 0.0:
        return 0.0
    return rehme_drag_cv(re) * eps2


@register_model(
    category="spacer_grid_loss",
    name="rehme",
    display_name="Rehme (1973) C_v(Re)·ε²",
    description="Classic Reynolds-dependent spacer drag correlation K = C_v(Re) * eps^2.",
    reference="Rehme (1973), Nucl. Technol. 17(1):15–23",
    params_schema=(
        ParameterSpec(
            name="blockage_ratio",
            type="float",
            default=0.22,
            unit="-",
            min_val=0.0,
            max_val=0.89,
            description="Frontal blockage ratio eps = A_grid / A_channel",
        ),
    ),
    re_dependent=True,
)
@njit(cache=True)
def rehme_grid_k_excess(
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
    """Unified 13-arg dynamic Rehme (1973) kernel (`cell_frac * C_v(Re) * eps^2`)."""
    _ = (f_darcy, dh, strap_height, p3, p4, p5, p6, p7, p8, p9)
    if cell_frac <= 0.0 or eps_struct <= 0.0:
        return 0.0
    return rehme_grid_k(re, cell_frac * eps_struct * eps_struct)
