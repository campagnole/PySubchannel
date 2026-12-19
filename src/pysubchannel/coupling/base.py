"""Contratos base e tipos canônicos para acoplamento multifísico (Anel 3, v0.5.0)."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class CouplingDependencyError(ImportError):
    """Erro lançado quando uma biblioteca opcional de acoplamento não está instalada."""


def get_coupling_availability() -> dict[str, bool]:
    """Inspeciona disponibilidade das dependências externas de acoplamento (sem importá-las)."""
    return {
        "openmc": importlib.util.find_spec("openmc") is not None,
        "precice": importlib.util.find_spec("precice") is not None,
        "fmpy": importlib.util.find_spec("fmpy") is not None,
        "pythonfmu": importlib.util.find_spec("pythonfmu") is not None,
        "h5py": importlib.util.find_spec("h5py") is not None,
    }


@dataclass(frozen=True)
class CouplingIterationRecord:
    """Registro estruturado de uma iteração externa de acoplamento multifísico."""

    iteration: int
    residual: float
    relaxation_factor: float
    k_eff: float | None = None
    k_eff_std: float | None = None
    max_delta_t_fuel_k: float = 0.0
    max_delta_rho_kg_m3: float = 0.0
    max_delta_power_rel: float = 0.0
    power_conservation_err: float = 0.0
    mass_conservation_err: float = 0.0
    energy_conservation_err: float = 0.0
    mc_converged_statistically: bool = False


@dataclass(frozen=True)
class CouplingResult:
    """Resultado consolidado de uma execução de acoplamento multifísico."""

    converged: bool
    iterations: int
    final_residual: float
    history: tuple[CouplingIterationRecord, ...] = ()
    k_eff: float | None = None
    k_eff_std: float | None = None
    power_conservation_err: float = 0.0
    mass_conservation_err: float = 0.0
    energy_conservation_err: float = 0.0
    metrics: dict[str, float] = field(default_factory=dict)


class CouplableThermalHydraulics(Protocol):
    """Contrato externo exposto a drivers multifísicos (OpenMC, Serpent, preCICE, FMI)."""

    def set_linear_power(self, q_prime: NDArray[np.float64]) -> None:
        """Recebe potência linear [W/m] por subcanal ou vareta (ex: do OpenMC)."""
        ...

    def set_inlet_bc(
        self,
        mass_flow_in: NDArray[np.float64],
        enthalpy_in: NDArray[np.float64],
        pressure_out: float | NDArray[np.float64],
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
        """Retorna {'t_clad_outer': ..., 'pressure': ..., 'htc': ..., 't_bulk': ...} no SI."""
        ...

    def get_system_response(self) -> dict[str, float]:
        """Retorna {'delta_p_core': ..., 'h_out_mixed': ...} para códigos de sistema (FMI)."""
        ...
