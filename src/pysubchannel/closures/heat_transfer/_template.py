"""Template for adding a single-phase HTC or nucleate-boiling heat transfer correlation.

Steps:
  1. Copy this file to `src/pysubchannel/closures/heat_transfer/<model_name>.py`.
  2. Keep `@register_model(...)` above `@njit(cache=True)` and adhere strictly to SI.
  3. Add a unit test in `tests/`.
"""

from __future__ import annotations

from numba import njit

from pysubchannel.closures.registry import register_model


@register_model(
    category="heat_transfer",
    name="my_htc_model",
    display_name="My Convective HTC (Year)",
    description="Single-phase convective heat transfer correlation [W/(m^2*K)].",
    reference="Author et al. (Year)",
)
@njit(cache=True)
def my_htc_kernel(
    mass_flow: float,
    area: float,
    dh: float,
    mu: float,
    k_fluid: float,
    cp: float,
) -> float:
    """Return convective heat transfer coefficient h [W/(m^2*K)]."""
    re = abs(mass_flow) * dh / max(area * mu, 1e-12)
    if re < 2300.0:
        nu = 4.36
    else:
        pr = cp * mu / max(k_fluid, 1e-12)
        nu = 0.023 * (re ** 0.8) * (pr ** 0.4)
    return nu * k_fluid / max(dh, 1e-12)
