"""Template for adding a void fraction, subcooled boiling, or two-phase friction correlation."""

from __future__ import annotations

from numba import njit

from pysubchannel.closures.registry import register_model


@register_model(
    category="void_fraction",
    name="my_void_model",
    display_name="My Void Fraction Model (Year)",
    description="Two-phase void fraction correlation alpha(x, ...) in [0, 1].",
    reference="Author et al. (Year)",
)
@njit(cache=True)
def my_void_kernel(
    x: float,
    mass_flux: float,
    pressure: float,
    dh: float,
    rho_f: float,
    rho_g: float,
    mu_f: float,
    mu_g: float,
    sigma: float,
    gravity: float,
) -> float:
    """Return void fraction alpha in [0, 1] in strict SI."""
    _ = (mass_flux, pressure, dh, mu_f, mu_g, sigma, gravity)
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    vg = x / max(rho_g, 1e-6)
    vf = (1.0 - x) / max(rho_f, 1e-6)
    return vg / (vg + vf)
