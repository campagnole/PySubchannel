"""Canonical signature contracts for two-phase void, subcooled boiling, and friction multiplier closures.

1. Void fraction (`category="void_fraction"`):
       (x, mass_flux, pressure, dh, rho_f, rho_g, mu_f, mu_g, sigma, gravity) -> float
   Returns void fraction alpha in [0, 1] [-].

2. Subcooled boiling / NVG (`category="subcooled_boiling"`):
       (x_eq, q_flux, mass_flux, pressure, dh, rho_f, cp_f, mu_f, k_f, h_fg) -> float
   Returns true flow quality x in [0, 1] [-].

3. Two-phase wall friction multiplier (`category="two_phase_friction"`):
       (x, mass_flux, dh, rho_f, rho_g, mu_f, mu_g) -> float
   Returns liquid-only friction multiplier phi_lo^2 >= 1.0 [-].
"""

from __future__ import annotations

from typing import Protocol


class VoidFractionKernel(Protocol):
    def __call__(
        self,
        x: float,
        mass_flux: float,
        pressure: float,
        dh: float,
        rho_f: float,
        rho_g: float,
        mu_f: float,
        mu_g: float,
        sigma: float,
        gravity: float,
    ) -> float: ...


class SubcooledBoilingKernel(Protocol):
    def __call__(
        self,
        x_eq: float,
        q_flux: float,
        mass_flux: float,
        pressure: float,
        dh: float,
        rho_f: float,
        cp_f: float,
        mu_f: float,
        k_f: float,
        h_fg: float,
    ) -> float: ...


class TwoPhaseFrictionKernel(Protocol):
    def __call__(
        self,
        x: float,
        mass_flux: float,
        dh: float,
        rho_f: float,
        rho_g: float,
        mu_f: float,
        mu_g: float,
    ) -> float: ...
