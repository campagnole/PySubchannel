from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class CouplableThermalHydraulics(Protocol):
    """Contrato externo exposto a drivers multifísicos (OpenMC, preCICE, FMI)."""

    def set_linear_power(self, q_prime: NDArray[np.float64]) -> None:
        """Recebe potência linear [W/m] por subcanal ou vareta (ex: do OpenMC)."""
        ...

    def set_inlet_bc(
        self,
        mass_flow_in: NDArray[np.float64],
        enthalpy_in: NDArray[np.float64],
        pressure_out: float,
    ) -> None:
        """Recebe condições de contorno do primário (ex: do OpenModelica/FMI ou OpenFOAM)."""
        ...

    def solve(self, dt: float | None = None) -> dict[str, float]:
        """Executa solução estacionária (dt=None) ou passo transiente (dt > 0)."""
        ...

    def get_neutronics_feedback(self) -> dict[str, NDArray[np.float64]]:
        """Retorna {'t_fuel': ..., 't_cool': ..., 'rho_cool': ...} no SI."""
        ...

    def get_structural_boundary(self) -> dict[str, NDArray[np.float64]]:
        """Retorna {'t_clad_outer': ..., 'pressure': ..., 'htc': ...} para OFFBEAT/FEniCSx."""
        ...

    def get_system_response(self) -> dict[str, float]:
        """Retorna {'delta_p_core': ..., 'h_out_mixed': ...} para códigos de sistema (FMI)."""
        ...
