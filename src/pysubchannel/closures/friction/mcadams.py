"""McAdams (turbulent) / Hagen-Poiseuille (laminar) single-phase Darcy wall friction."""

from __future__ import annotations

from numba import njit

from pysubchannel.closures.registry import register_model


@register_model(
    category="friction",
    name="mcadams",
    display_name="McAdams / Poiseuille",
    description="Laminar 64/Re (Re < 2300) and McAdams turbulent 0.184 * Re^-0.20 (smooth PWR rods).",
    reference="McAdams (1954)",
    default=True,
)
@njit(cache=True)
def darcy_friction_mcadams(re: float) -> float:
    """Single-phase Darcy friction factor f [-] (McAdams turbulent / Poiseuille laminar)."""
    if re < 2300.0:
        return 64.0 / max(re, 1.0)
    return 0.184 * (re ** -0.2)
