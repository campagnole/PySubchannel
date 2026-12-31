"""Thom (1965) nucleate boiling wall superheat correlation."""

from __future__ import annotations

import math

from numba import njit

from pysubchannel.closures.registry import register_model


@register_model(
    category="boiling_heat_transfer",
    name="thom",
    display_name="Thom (1965)",
    description="High-pressure PWR nucleate boiling superheat Delta T_sat = 22.65 * sqrt(q''_MW) * exp(-P / 8.7 MPa).",
    reference="Thom et al. (1965)",
    default=True,
)
@njit(cache=True)
def thom_boiling_wall_superheat(q_flux: float, pressure: float) -> float:
    """Wall superheat Delta T_sat [K] in nucleate boiling (Thom, 1965)."""
    if q_flux <= 0.0:
        return 0.0
    q_mw = q_flux * 1.0e-6
    return 22.65 * math.sqrt(q_mw) * math.exp(-pressure / 8.7e6)
