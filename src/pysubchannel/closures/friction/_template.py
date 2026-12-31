"""Template for adding a new single-phase wall friction correlation.

Steps:
  1. Copy this file to `src/pysubchannel/closures/friction/<model_name>.py`.
  2. Replace metadata fields and implement the `@njit(cache=True)` SI kernel.
  3. Add a unit test in `tests/`. Auto-discovery wires CLI, schema, solver, and GUI.
"""

from __future__ import annotations

from numba import njit

from pysubchannel.closures.registry import register_model


@register_model(
    category="friction",
    name="my_friction_model",
    display_name="My Friction Correlation (Year)",
    description="Concise description of correlation and validity range.",
    reference="Author et al. (Year), Journal",
)
@njit(cache=True)
def my_friction_kernel(re: float) -> float:
    """Return Darcy friction factor f [-] in SI."""
    if re < 2300.0:
        return 64.0 / max(re, 1.0)
    return 0.316 * (re ** -0.25)
