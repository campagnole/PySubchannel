"""Template for adding a nozzle blockage or RCCA spider proximity model."""

from __future__ import annotations

from numba import njit

from pysubchannel.closures.registry import register_model


@register_model(
    category="nozzle_blockage",
    name="my_nozzle_blockage",
    display_name="My Nozzle Blockage Model (Year)",
    description="Localized form-loss coefficient K(eps) for partial inlet/outlet blockage.",
    reference="Author et al. (Year)",
)
@njit(cache=True)
def my_nozzle_blockage_kernel(blockage_ratio: float) -> float:
    """Return dimensionless loss coefficient K [-] for blockage ratio eps in [0, 1)."""
    if blockage_ratio <= 0.0:
        return 0.0
    eps = min(blockage_ratio, 0.999999)
    return (eps * (0.5 + eps)) / ((1.0 - eps) * (1.0 - eps))
