"""Direct user-specified spacer-grid pressure-loss coefficient (`loss_model="direct"`)."""

from __future__ import annotations

from numba import njit

from pysubchannel.closures.base import ParameterSpec
from pysubchannel.closures.registry import register_model


@register_model(
    category="spacer_grid_loss",
    name="direct",
    display_name="Direct (K_loss)",
    description="Localized loss coefficient K specified directly via `k_loss`.",
    reference="Direct empirical input",
    params_schema=(
        ParameterSpec(
            name="k_loss",
            type="float",
            default=0.8,
            unit="-",
            min_val=0.0,
            description="Direct dimensionless spacer-grid form-loss coefficient K",
        ),
    ),
    default=True,
    re_dependent=False,
    requires_k_loss=True,
)
@njit(cache=True)
def direct_grid_k_kernel(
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
    """Return direct localized loss coefficient `cell_frac * max(k_loss, 0.0)` (`p3 = k_loss`)."""
    _ = (re, f_darcy, dh, strap_height, eps_struct, p4, p5, p6, p7, p8, p9)
    if cell_frac <= 0.0 or p3 <= 0.0:
        return 0.0
    return cell_frac * p3
