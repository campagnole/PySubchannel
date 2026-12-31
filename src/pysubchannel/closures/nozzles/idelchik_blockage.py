"""Idel'chik / Borda-Carnot localized blockage pressure-loss coefficient."""

from __future__ import annotations

from numba import njit

from pysubchannel.closures.registry import register_model


@register_model(
    category="nozzle_blockage",
    name="idelchik_blockage",
    display_name="Idel'chik / Borda-Carnot",
    description="Localized orifice blockage loss K = eps * (0.5 + eps) / (1 - eps)^2.",
    reference="Idel'chik (1986)",
    default=True,
)
@njit(cache=True)
def blockage_loss_coefficient(blockage_ratio: float) -> float:
    """Localized blockage loss coefficient (Idelchik / Borda-Carnot) in SI [-].

    For blocked area ratio ``eps = A_blocked / A_0`` in ``[0, 1)``:
        K_block(eps) = eps * (0.5 + eps) / (1 - eps)^2

    Reduces exactly to 0.0 for ``eps <= 0.0`` and saturates smoothly before the
    total-blockage singularity (handled separately by the ``blocked`` mask).
    """
    if blockage_ratio <= 0.0:
        return 0.0
    eps = blockage_ratio if blockage_ratio < 0.999999 else 0.999999
    one_minus = 1.0 - eps
    return (eps * (0.5 + eps)) / (one_minus * one_minus)
