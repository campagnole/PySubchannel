"""Canonical signature contract for single-phase wall friction models (`category="friction"`).

Every model in `closures/friction/` must implement:
    @register_model(category="friction", name=..., display_name=..., description=..., reference=...)
    @njit(cache=True)
    def my_friction(re: float) -> float:
        '''Return dimensionless Darcy friction factor f [-].'''

Inputs (strict SI, float64):
    re : float — Reynolds number Re = |G| * D_h / mu [-]

Output (strict SI, float64):
    f_darcy : float — Darcy-Weisbach friction factor [-] (strictly > 0).
"""

from __future__ import annotations

from typing import Protocol


class FrictionKernel(Protocol):
    def __call__(self, re: float) -> float: ...
