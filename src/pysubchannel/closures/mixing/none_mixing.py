"""Disabled two-phase turbulent mixing enhancement (Theta_TP = 1.0)."""

from __future__ import annotations

from numba import njit

from pysubchannel.closures.registry import register_model


@register_model(
    category="two_phase_mixing",
    name="none",
    display_name="None (Single-Phase Mixing Only)",
    description="No two-phase enhancement of lateral turbulent mixing (Theta_TP = 1.0).",
    reference="",
    active=False,
)
@njit(cache=True)
def no_two_phase_mixing_multiplier(
    x: float,
    mass_flux: float,
    dh: float,
    rho_f: float,
    rho_g: float,
    mu_f: float,
    gravity: float = 9.80665,
    theta_m: float = 1.0,
) -> float:
    """Identity two-phase mixing multiplier (Theta_TP = 1.0)."""
    _ = (x, mass_flux, dh, rho_f, rho_g, mu_f, gravity, theta_m)
    return 1.0
