"""Canonical signature contracts for convective and boiling heat transfer (`closures/heat_transfer/`).

1. Single-phase convective HTC (`category="heat_transfer"`):
       (mass_flow: float, area: float, dh: float, mu: float, k_fluid: float, cp: float) -> float
   Inputs (SI): mass_flow [kg/s], area [m^2], dh [m], mu [Pa*s], k_fluid [W/(m*K)], cp [J/(kg*K)].
   Output (SI): h_conv [W/(m^2*K)] (> 0).

2. Nucleate boiling wall superheat (`category="boiling_heat_transfer"`):
       (q_flux: float, pressure: float) -> float
   Inputs (SI): q_flux [W/m^2], pressure [Pa].
   Output (SI): delta_t_sat = T_wall - T_sat [K] (>= 0).
"""

from __future__ import annotations

from typing import Protocol


class SinglePhaseHTCKernel(Protocol):
    def __call__(
        self,
        mass_flow: float,
        area: float,
        dh: float,
        mu: float,
        k_fluid: float,
        cp: float,
    ) -> float: ...


class BoilingSuperheatKernel(Protocol):
    def __call__(self, q_flux: float, pressure: float) -> float: ...
