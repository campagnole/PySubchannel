from __future__ import annotations

import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from pysubchannel.backends.parallel import ParallelCommunicator
from pysubchannel.closures import ModelRegistry
from pysubchannel.core.geometry import SubchannelGeometry
from pysubchannel.core.state import FluidTable2D, SubchannelState


class SimulationCancelledError(RuntimeError):
    """Exception raised when the simulation is interrupted by the user."""


@dataclass(frozen=True)
class SolverConfig:
    max_outer_iter: int = 100
    tol_pressure: float = 1e-6       # Relative
    tol_enthalpy: float = 1e-6       # Relative
    relax_axial_flow: float = 0.7    # Under-relaxation for m_dot
    relax_crossflow: float = 0.5     # Under-relaxation for w'_g
    relax_pressure: float = 0.5      # Under-relaxation for P'
    beta_mixing: float = 0.01        # Turbulent mixing coefficient
    k_lateral: float = 0.5           # Lateral loss coefficient K_G
    f_turb_momentum: float = 0.5     # Factor f_T in axial momentum
    gravity: float = 9.80665         # Gravitational acceleration [m/s^2]
    # Single-phase & heat-transfer pluggable closure models
    friction_model: str = "mcadams"
    heat_transfer_model: str = "dittus_boelter"
    boiling_htc_model: str = "thom"
    # Two-phase pluggable closure models (resolved via ModelRegistry)
    two_phase: bool = False
    void_model: str = "chexal_lellouche"
    subcooled_boiling: bool = True
    subcooled_boiling_model: str = "bowring"
    two_phase_friction_model: str = "muller_steinhagen_heck"
    two_phase_mixing_model: str = "beus"
    beus_theta_m: float = 5.0        # Beus peak Theta_M at the slug-annular transition
    void_drift_model: str = "none"
    void_drift_km: float = 1.4       # Empirical constant K_M of Lahey & Moody (1977)
    chf_model: str = "epri"
    epri_cold_wall: bool = False     # EPRI cold-wall factors (F_A, F_C)
    epri_grid_factor: bool = False   # EPRI grid factor F_g = 1.3 - 0.3*K_g
    # Spacer-grid mixing-vane controls
    vane_crossflow_mode: str = "momentum"  # "momentum" (SIMPLE) or "thermal" (didactic)
    # Multi-scale, lower-plenum, and scalable linear solver controls
    inlet_bc_mode: str = "mass_flow"       # "mass_flow" or "uniform_pressure"
    relax_inlet_flow: float = 0.5          # Under-relaxation for inlet redistribution in uniform_pressure
    linear_solver: str = "auto"            # "auto", "direct", "pcg_ssor", "pcg_2level", "pcg_pyamg"
    parallel: bool = True                  # Enables Numba prange kernels above min_channels_parallel
    num_threads: int | None = None         # Optional explicit Numba/OpenMP thread count per rank
    threading_layer: str = "default"       # "default", "workqueue", "omp", "tbb"
    min_channels_parallel: int = 64        # Channel count threshold to activate prange kernels
    min_rods_parallel: int = 64            # Rod count threshold to activate prange rod kernels
    guard_blas_threads: bool = True        # Clamp BLAS/OpenMP threads to prevent oversubscription
    mpi_partitioner: str = "auto"          # "auto", "coarse_group", "graph_bfs", "contiguous", "metis"
    direct_solver_max_unknowns: int = 12000  # Safe ceiling against RAM blow-up with direct spsolve
    # Transient solver controls
    transient_auto_substep: bool = True
    transient_dt_min: float = 1.0e-5
    transient_dt_max: float | None = None
    transient_max_picard: int = 20
    transient_tol_t_clad: float = 1.0e-4    # [K]
    transient_tol_q_wall: float = 1.0e-6    # Relative
    transient_relax_q_wall: float = 1.0
    transient_relax_rho: float = 0.7        # Under-relaxation for rho in transient two-phase
    transient_compressibility_stab: bool = True


@dataclass(frozen=True)
class ResolvedSolverClosures:
    """Compiled `@njit(cache=True)` closure callables resolved once at solver initialization."""

    friction_fn: Callable[..., float]
    void_fn: Callable[..., float]
    subcool_fn: Callable[..., float]
    phi2_fn: Callable[..., float]
    tp_mix_fn: Callable[..., float]
    vd_fn: Callable[..., float]
    chf_fn: Callable[..., tuple[float, float]]
    htc_fn: Callable[..., float]
    boiling_fn: Callable[..., float]
    use_tp_mixing: bool
    use_void_drift: bool
    use_vane_momentum: bool
    use_vane_thermal: bool


def _lookup_closure_meta(category: str, model_name: str, field_name: str) -> Any:
    try:
        return ModelRegistry.get_metadata(category, model_name)
    except ValueError as exc:
        raise ValueError(f"Invalid {field_name}: '{model_name}'. {exc}") from exc


def resolve_solver_closures(config: SolverConfig) -> ResolvedSolverClosures:
    """Validate and resolve all active `@njit(cache=True)` closure kernels once before iteration."""
    friction_fn = _lookup_closure_meta("friction", config.friction_model, "friction_model").kernel
    void_fn = _lookup_closure_meta("void_fraction", config.void_model, "void_model").kernel

    # Always validate subcooled_boiling_model name even when subcooled_boiling=False
    subcool_selected = _lookup_closure_meta(
        "subcooled_boiling", config.subcooled_boiling_model, "subcooled_boiling_model"
    ).kernel
    subcool_fn = (
        subcool_selected
        if config.subcooled_boiling
        else ModelRegistry.get_kernel("subcooled_boiling", "none")
    )

    phi2_fn = _lookup_closure_meta(
        "two_phase_friction", config.two_phase_friction_model, "two_phase_friction_model"
    ).kernel

    tp_mix_meta = _lookup_closure_meta(
        "two_phase_mixing", config.two_phase_mixing_model, "two_phase_mixing_model"
    )
    if config.beus_theta_m < 1.0 or not math.isfinite(config.beus_theta_m):
        raise ValueError(
            f"Invalid beus_theta_m: {config.beus_theta_m}. Must be finite and >= 1.0."
        )
    tp_mix_active = bool(tp_mix_meta.get_extra("active", True))
    use_tp_mixing = tp_mix_active and (
        tp_mix_meta.name != "beus" or config.beus_theta_m > 1.0
    )

    vd_meta = _lookup_closure_meta("void_drift", config.void_drift_model, "void_drift_model")
    if config.void_drift_km < 0.0 or not math.isfinite(config.void_drift_km):
        raise ValueError(
            f"Invalid void_drift_km: {config.void_drift_km}. Must be finite and >= 0.0."
        )
    vd_active = bool(vd_meta.get_extra("active", True))
    use_void_drift = vd_active and (
        vd_meta.name != "lahey_moody" or config.void_drift_km > 0.0
    )

    chf_fn = _lookup_closure_meta("chf", config.chf_model, "chf_model").kernel
    htc_fn = _lookup_closure_meta(
        "heat_transfer", config.heat_transfer_model, "heat_transfer_model"
    ).kernel
    boiling_fn = _lookup_closure_meta(
        "boiling_heat_transfer", config.boiling_htc_model, "boiling_htc_model"
    ).kernel

    vane_mode = config.vane_crossflow_mode.strip().lower()
    if vane_mode not in ("momentum", "thermal"):
        raise ValueError(
            f"Invalid vane_crossflow_mode: '{config.vane_crossflow_mode}'. "
            "Use 'momentum' or 'thermal'."
        )

    return ResolvedSolverClosures(
        friction_fn=friction_fn,
        void_fn=void_fn,
        subcool_fn=subcool_fn,
        phi2_fn=phi2_fn,
        tp_mix_fn=tp_mix_meta.kernel,
        vd_fn=vd_meta.kernel,
        chf_fn=chf_fn,
        htc_fn=htc_fn,
        boiling_fn=boiling_fn,
        use_tp_mixing=use_tp_mixing,
        use_void_drift=use_void_drift,
        use_vane_momentum=(vane_mode == "momentum"),
        use_vane_thermal=(vane_mode == "thermal"),
    )


def resolve_dynamic_grid_kernels(
    geom: SubchannelGeometry,
) -> tuple[tuple[Callable[..., float], Any], ...]:
    """Resolve active Re-dependent spacer-grid `@njit` kernels once before solver iteration."""
    if geom.grid_dynamic_models:
        return tuple(
            (ModelRegistry.get_kernel("spacer_grid_loss", name), params)
            for name, params in geom.grid_dynamic_models
        )

    # Compatibility for manually constructed `SubchannelGeometry` populating raw arrays directly
    import numpy as np

    resolved: list[tuple[Callable[..., float], Any]] = []
    if geom.grid_rehme_eps2.size > 0 and float(np.max(geom.grid_rehme_eps2)) > 0.0:
        n_z, n_ch = geom.grid_rehme_eps2.shape
        p_rehme = np.zeros((n_z, n_ch, 10), dtype=np.float64)
        mask = geom.grid_rehme_eps2 > 0.0
        p_rehme[:, :, 0] = np.where(mask, 1.0, 0.0)
        p_rehme[:, :, 2] = np.sqrt(np.maximum(geom.grid_rehme_eps2, 0.0))
        resolved.append((ModelRegistry.get_kernel("spacer_grid_loss", "rehme"), p_rehme))
    if geom.grid_chun_oh_params.shape[0] > 0 and float(np.max(geom.grid_chun_oh_params[:, :, 0])) > 0.0:
        resolved.append(
            (ModelRegistry.get_kernel("spacer_grid_loss", "chun_oh_in"), geom.grid_chun_oh_params)
        )
    return tuple(resolved)


class SolverBackend(Protocol):
    """Single contract implemented by Numba, C++, or Rust backends."""

    def solve_steady_state(
        self,
        geom: SubchannelGeometry,
        state: SubchannelState,
        fluid: FluidTable2D,
        config: SolverConfig,
        *,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
        comm: ParallelCommunicator | None = None,
    ) -> dict[str, float]:
        """Solve steady state in place in `state` and return convergence metrics."""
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
        comm: ParallelCommunicator | None = None,
    ) -> dict[str, float]:
        """Solve one Backward Euler transient step in place in `state` given `state_old` and `dt`."""
        ...
