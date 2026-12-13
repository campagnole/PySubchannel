from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from pysubchannel.core.geometry import SubchannelGeometry
from pysubchannel.core.state import FluidTable2D, SubchannelState


@dataclass(frozen=True)
class SolverConfig:
    max_outer_iter: int = 100
    tol_pressure: float = 1e-6       # Relativa
    tol_enthalpy: float = 1e-6       # Relativa
    relax_axial_flow: float = 0.7    # Sub-relaxação de m_dot
    relax_crossflow: float = 0.5     # Sub-relaxação de w'_g
    relax_pressure: float = 0.5      # Sub-relaxação de P'
    beta_mixing: float = 0.01        # Coeficiente de mistura turbulenta
    k_lateral: float = 0.5           # Perda de carga lateral K_G
    f_turb_momentum: float = 0.5     # Fator f_T no momento axial
    gravity: float = 9.80665         # Aceleração da gravidade [m/s^2]
    # Controles do modelo bifásico (Fase 2)
    two_phase: bool = False
    void_model: str = "drift_flux"   # "drift_flux" ou "hem"
    subcooled_boiling: bool = True
    # Controles de aletas misturadoras das grades espaçadoras (Onda 1)
    vane_crossflow_mode: str = "momentum"  # "momentum" (SIMPLE) ou "thermal" (didático)


class SolverBackend(Protocol):
    """Contrato único implementado pelos backends Numba, C++ ou Rust."""

    def solve_steady_state(
        self,
        geom: SubchannelGeometry,
        state: SubchannelState,
        fluid: FluidTable2D,
        config: SolverConfig,
    ) -> dict[str, float]:
        """Resolve o estado estacionário in-place em `state` e retorna métricas de convergência."""
        ...
