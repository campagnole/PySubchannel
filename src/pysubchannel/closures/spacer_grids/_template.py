"""Template for adding a new spacer-grid pressure-loss correlation (`category="spacer_grid_loss"`).

Steps:
  1. Copy this file to `src/pysubchannel/closures/spacer_grids/<model_name>.py`.
  2. Set `re_dependent=True` if K depends on local Reynolds number Re (evaluated
     each outer SIMPLE iteration in Numba), or `re_dependent=False` if K depends
     only on grid geometry (pre-compiled once into `k_grid(n_z, n_ch)`).
  3. Add a unit test in `tests/`. Zero edits needed in solver, YAML schema, CLI, or GUI!
"""

from __future__ import annotations

from numba import njit

from pysubchannel.closures.registry import register_model


@register_model(
    category="spacer_grid_loss",
    name="my_grid_loss",
    display_name="My Spacer Grid Model (Year)",
    description="Custom spacer-grid pressure-loss correlation K(Re, eps).",
    reference="Author et al. (Year)",
    re_dependent=True,
)
@njit(cache=True)
def my_grid_loss_kernel(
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
    """Return excess localized loss coefficient Delta K [-] in SI."""
    _ = (f_darcy, dh, strap_height, p3, p4, p5, p6, p7, p8, p9)
    if cell_frac <= 0.0 or eps_struct <= 0.0:
        return 0.0
    re_eff = max(re, 1.0e3)
    return cell_frac * (6.0 * (re_eff ** -0.1) * eps_struct * eps_struct)
