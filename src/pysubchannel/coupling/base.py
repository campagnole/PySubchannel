"""Base contracts and canonical types for multiphysics coupling (Ring 3, v0.6.0)."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray


class CouplingDependencyError(ImportError):
    """Error raised when an optional coupling library is not installed."""


def get_coupling_availability() -> dict[str, bool]:
    """Inspect availability of external coupling dependencies (without importing them)."""
    return {
        "openmc": importlib.util.find_spec("openmc") is not None,
        "precice": importlib.util.find_spec("precice") is not None,
        "fmpy": importlib.util.find_spec("fmpy") is not None,
        "pythonfmu": importlib.util.find_spec("pythonfmu") is not None,
        "h5py": importlib.util.find_spec("h5py") is not None,
    }


@dataclass(frozen=True)
class CouplingAdapterMetadata:
    """Declarative metadata for a pluggable multiphysics coupling adapter (Ring 3)."""

    name: str
    display_name: str
    domain: str  # "neutronics" | "cfd_structural" | "system" | "multiphysics"
    description: str
    package: str
    optional_dependencies: tuple[str, ...] = ()
    out_of_process: bool = False
    ui_enabled_by_default: bool = True
    reference: str = ""
    adapter_cls: type[Any] | None = None

    def is_available(self) -> bool:
        """Return True if all optional Python dependencies are discoverable (without importing)."""
        return all(importlib.util.find_spec(pkg) is not None for pkg in self.optional_dependencies)

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata to a JSON-safe dictionary for CLI/GUI/schema introspection."""
        return {
            "name": self.name,
            "display_name": self.display_name,
            "domain": self.domain,
            "description": self.description,
            "package": self.package,
            "optional_dependencies": list(self.optional_dependencies),
            "available": self.is_available(),
            "out_of_process": self.out_of_process,
            "ui_enabled_by_default": self.ui_enabled_by_default,
            "reference": self.reference,
        }


@dataclass(frozen=True)
class CouplingIterationRecord:
    """Structured record of one outer multiphysics coupling iteration."""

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
    t_fuel_cl_max_k: float | None = None
    t_out_mixed_k: float | None = None
    void_out_avg: float | None = None
    power_rms_rel: float | None = None
    power_max_rel: float | None = None


@dataclass(frozen=True)
class CouplingResult:
    """Consolidated result of a multiphysics coupling run."""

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
    """External contract exposed to multiphysics drivers (OpenMC, Serpent, preCICE, FMI)."""

    def set_linear_power(self, q_prime: NDArray[np.float64]) -> None:
        """Receive linear power [W/m] per subchannel or rod (e.g., from OpenMC)."""
        ...

    def set_inlet_bc(
        self,
        mass_flow_in: NDArray[np.float64],
        enthalpy_in: NDArray[np.float64],
        pressure_out: float | NDArray[np.float64],
    ) -> None:
        """Receive primary-loop boundary conditions (e.g., from OpenModelica/FMI or OpenFOAM)."""
        ...

    def solve(self, dt: float | None = None) -> dict[str, float]:
        """Run a steady-state solve (dt=None) or a transient step (dt > 0)."""
        ...

    def get_neutronics_feedback(self) -> dict[str, NDArray[np.float64]]:
        """Return {'t_fuel': ..., 't_cool': ..., 'rho_cool': ...} in SI units."""
        ...

    def get_structural_boundary(self) -> dict[str, NDArray[np.float64]]:
        """Return {'t_clad_outer': ..., 'pressure': ..., 'htc': ..., 't_bulk': ...} in SI units."""
        ...

    def get_system_response(self) -> dict[str, float]:
        """Return {'delta_p_core': ..., 'h_out_mixed': ...} for system codes (FMI)."""
        ...
