from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from pysubchannel.core.geometry import SubchannelGeometry
from pysubchannel.core.state import FluidTable2D, SubchannelState


class SimulationCancelledError(RuntimeError):
    """Exceção lançada quando a simulação é interrompida pelo usuário."""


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
    void_model: str = "chexal_lellouche"       # "chexal_lellouche", "drift_flux" ou "hem"
    subcooled_boiling: bool = True
    subcooled_boiling_model: str = "bowring"   # "bowring" ou "saha_zuber"
    two_phase_mixing_model: str = "beus"       # "beus" (Beus 1970) ou "none"
    beus_theta_m: float = 5.0                  # Pico Theta_M de Beus na transição slug-anular
    void_drift_model: str = "none"             # "none" (EM puro) ou "lahey_moody" (EMVD 1977)
    void_drift_km: float = 1.4                 # Constante empírica K_M de Lahey & Moody (1977)
    chf_model: str = "epri"                    # "epri" (Reddy-Fighetti 1983) ou "w3" (Westinghouse W-3)
    epri_cold_wall: bool = False     # Fatores de parede fria EPRI (F_A, F_C)
    epri_grid_factor: bool = False   # Fator de grade EPRI F_g = 1.3 - 0.3*K_g
    # Controles de aletas misturadoras das grades espaçadoras (Onda 1)
    vane_crossflow_mode: str = "momentum"  # "momentum" (SIMPLE) ou "thermal" (didático)
    # Controles multi-escala, pleno inferior e solver linear escalável (Onda 3)
    inlet_bc_mode: str = "mass_flow"       # "mass_flow" ou "uniform_pressure"
    relax_inlet_flow: float = 0.5          # Sub-relaxação da redistribuição de entrada em uniform_pressure
    linear_solver: str = "auto"            # "auto", "direct", "pcg_ssor", "pcg_2level", "pcg_pyamg"
    parallel: bool = True                  # Ativa kernels Numba prange acima de n_ch >= 64
    direct_solver_max_unknowns: int = 12000  # Teto seguro contra explosão de RAM com spsolve direto
    # Controles do solver transiente (Onda 4, v0.4.0)
    transient_auto_substep: bool = True
    transient_dt_min: float = 1.0e-5
    transient_dt_max: float | None = None
    transient_max_picard: int = 20
    transient_tol_t_clad: float = 1.0e-4    # [K]
    transient_tol_q_wall: float = 1.0e-6    # Relativa
    transient_relax_q_wall: float = 1.0
    transient_relax_rho: float = 0.7        # Sub-relaxação de rho no bifásico transiente
    transient_compressibility_stab: bool = True


class SolverBackend(Protocol):
    """Contrato único implementado pelos backends Numba, C++ ou Rust."""

    def solve_steady_state(
        self,
        geom: SubchannelGeometry,
        state: SubchannelState,
        fluid: FluidTable2D,
        config: SolverConfig,
        *,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, float]:
        """Resolve o estado estacionário in-place em `state` e retorna métricas de convergência."""
        ...

    def solve_transient_step(
        self,
        geom: SubchannelGeometry,
        state: SubchannelState,
        state_old: SubchannelState,
        fluid: FluidTable2D,
        config: SolverConfig,
        dt: float,
        *,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, float]:
        """Resolve um passo transiente Backward Euler in-place em `state` dado `state_old` e `dt`."""
        ...
