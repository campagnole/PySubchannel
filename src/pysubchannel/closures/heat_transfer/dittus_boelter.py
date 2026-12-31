"""Dittus-Boelter (1930) single-phase turbulent convective heat transfer correlation."""

from __future__ import annotations

from numba import njit

from pysubchannel.closures.registry import register_model


@register_model(
    category="heat_transfer",
    name="dittus_boelter",
    display_name="Dittus-Boelter (1930)",
    description="Single-phase forced convection Nu = 0.023 * Re^0.8 * Pr^0.4 (laminar Nu = 4.36).",
    reference="Dittus & Boelter (1930)",
    default=True,
)
@njit(cache=True)
def dittus_boelter_htc(
    mass_flow: float,
    area: float,
    dh: float,
    mu: float,
    k_fluid: float,
    cp: float,
) -> float:
    """Single-phase convective heat transfer coefficient [W/(m^2*K)] via Dittus-Boelter (heating)."""
    re = abs(mass_flow) * dh / max(area * mu, 1e-12)
    if re < 2300.0:
        nu = 4.36
    else:
        pr = cp * mu / max(k_fluid, 1e-12)
        nu = 0.023 * (re ** 0.8) * (pr ** 0.4)
    return nu * k_fluid / dh
