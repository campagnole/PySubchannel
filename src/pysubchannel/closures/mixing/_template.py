"""Template for adding a two-phase mixing multiplier or void-drift correlation."""

from __future__ import annotations

from numba import njit

from pysubchannel.closures.registry import register_model


@register_model(
    category="two_phase_mixing",
    name="my_tp_mixing",
    display_name="My Two-Phase Mixing Model (Year)",
    description="Two-phase turbulent mixing enhancement multiplier Theta_TP >= 1.0.",
    reference="Author et al. (Year)",
)
@njit(cache=True)
def my_tp_mixing_kernel(
    x: float,
    mass_flux: float,
    dh: float,
    rho_f: float,
    rho_g: float,
    mu_f: float,
    gravity: float,
    param0: float = 5.0,
) -> float:
    """Return dimensionless mixing multiplier Theta_TP >= 1.0."""
    _ = (mass_flux, dh, rho_f, rho_g, mu_f, gravity, param0)
    if x <= 0.0:
        return 1.0
    return 1.0 + 2.0 * min(x, 1.0)
