"""Canonical signature contract for Critical Heat Flux (CHF / DNB) correlations (`category="chf"`).

Every registered CHF kernel in `closures/chf/` must implement:
    (
        pressure: float,         # [Pa]
        mass_flux: float,        # [kg/(m^2*s)]
        x_eq: float,             # Equilibrium quality [-]
        x_in: float,             # Inlet equilibrium quality [-]
        dh: float,               # Hydraulic diameter [m]
        h_f: float,              # Saturated liquid enthalpy [J/kg]
        h_in: float,             # Inlet enthalpy [J/kg]
        q_flux: float,           # Local wall heat flux [W/m^2]
        is_cold_wall: bool,      # True if channel has unheated wall & cold-wall correction enabled
        y_axial: float,          # Axial non-uniformity ratio q''_avg(0..z) / q''(z) [-]
        grid_loss_k: float,      # Upstream spacer grid K [-] (1.0 when grid factor disabled)
        use_grid_factor: bool,   # Whether explicit grid factor F_g is active
        tdc_eff: float,          # Effective spacer TDC for Tong F_s [-]
        f_chf_override: float,   # Explicit CHF multiplier override (>0 overrides spacer factor)
    ) -> tuple[float, float]     # (q_chf_eff [W/m^2], f_chf_grid [-])
"""

from __future__ import annotations

from typing import Protocol


class CHFKernel(Protocol):
    def __call__(
        self,
        pressure: float,
        mass_flux: float,
        x_eq: float,
        x_in: float,
        dh: float,
        h_f: float,
        h_in: float,
        q_flux: float,
        is_cold_wall: bool,
        y_axial: float,
        grid_loss_k: float,
        use_grid_factor: bool,
        tdc_eff: float,
        f_chf_override: float,
    ) -> tuple[float, float]: ...
