"""Canonical signature contracts for two-phase mixing and void-drift closures (`closures/mixing/`).

1. Two-phase turbulent mixing multiplier (`category="two_phase_mixing"`):
       (x, mass_flux, dh, rho_f, rho_g, mu_f, gravity, param0) -> float
   Returns dimensionless multiplier Theta_TP >= 1.0 (`param0` = Beus peak Theta_M).

2. Preferential void-drift enthalpy offset (`category="void_drift"`):
       (alpha_i, alpha_j, g_i, g_j, h_i, h_j, rho_f, rho_g, h_fg, param0) -> float
   Returns antisymmetric equilibrium enthalpy offset Delta h_eq^VD [J/kg] (`param0` = K_M).
"""

from __future__ import annotations

from typing import Protocol


class TwoPhaseMixingKernel(Protocol):
    def __call__(
        self,
        x: float,
        mass_flux: float,
        dh: float,
        rho_f: float,
        rho_g: float,
        mu_f: float,
        gravity: float,
        param0: float,
    ) -> float: ...


class VoidDriftKernel(Protocol):
    def __call__(
        self,
        alpha_i: float,
        alpha_j: float,
        g_i: float,
        g_j: float,
        h_i: float,
        h_j: float,
        rho_f: float,
        rho_g: float,
        h_fg: float,
        param0: float,
    ) -> float: ...
