"""Normalized exponential RCCA spider proximity model at the upper nozzle."""

from __future__ import annotations

import math

from numba import njit

from pysubchannel.closures.base import ParameterSpec
from pysubchannel.closures.registry import register_model


@register_model(
    category="nozzle_spider",
    name="exponential_spider",
    display_name="Exponential Spider Proximity",
    description="Normalized exponential relief factor in [0, 1] for RCCA spider seating on upper nozzle.",
    reference="PySubchannel §10.3",
    params_schema=(
        ParameterSpec(
            name="decay_fraction",
            type="float",
            default=0.20,
            unit="-",
            min_val=1.0e-6,
            max_val=1.0,
            description="Exponential decay scale for spider obstruction relief",
        ),
    ),
    default=True,
)
@njit(cache=True)
def spider_proximity_factor(insertion: float, decay_fraction: float = 0.20) -> float:
    """Dimensionless [0, 1] spider (RCCA) proximity factor to the upper nozzle.

    - ``insertion <= 0.0`` (ARO — rods fully withdrawn): returns 0.0.
    - ``insertion >= 1.0`` (ARI — spider seated on the upper nozzle): returns 1.0.
    - Intermediate: normalized exponential decay with scale ``decay_fraction > 0``.
    """
    if insertion <= 0.0:
        return 0.0
    if insertion >= 1.0:
        return 1.0
    lam = decay_fraction if decay_fraction > 1.0e-6 else 1.0e-6
    e_end = math.exp(-1.0 / lam)
    denom = 1.0 - e_end
    if denom <= 1.0e-15:
        return insertion
    return (math.exp(-(1.0 - insertion) / lam) - e_end) / denom
