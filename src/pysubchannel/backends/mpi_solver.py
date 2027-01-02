"""Distributed OpenMPI 2D-domain-decomposed SIMPLE solver (Ring 1).

Supports ALL physical regimes on both 1D standard and 2D axially deformed geometries:
  - Steady-state (`solve_steady_state_mpi`)
  - Implicit Backward Euler transient (`solve_transient_step_mpi`)
  - Single-phase and two-phase (all pluggable `ModelRegistry` closures, subcooled boiling,
    two-phase mixing, EMVD void drift, CHF/DNBR, static & Re-dependent spacer grids,
    directed/thermal mixing vanes, local/total nozzle blockages)
  - Prescribed `mass_flow` and `uniform_pressure` lower-plenum boundary conditions
  - Hybrid OpenMPI × Numba `prange` execution inside each rank

Guarantees exact equivalence with serial `NumbaCPUBackend`, global mass conservation
`< 1e-12`, global energy conservation `< 1e-11`, and exact symmetry `< 1e-12`.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from pysubchannel.backends.base import (
    SimulationCancelledError,
    SolverConfig,
    resolve_dynamic_grid_kernels,
    resolve_solver_closures,
)
from pysubchannel.backends.linear_solvers import (
    build_coarse_topology,
    build_graph_coloring_kernel,
)
from pysubchannel.backends.mpi_linear_solvers import solve_pressure_correction_2level_mpi
from pysubchannel.backends.numba_cpu_deformed import (
    _accumulate_dynamic_grid_k_2d_kernel,
    _accumulate_dynamic_grid_k_2d_kernel_parallel,
    _check_transient_envelope_2d_kernel,
    _compute_dnbr_2d_kernel,
    _compute_dnbr_2d_kernel_parallel,
    _compute_f_chf_grid_2d_kernel,
    _compute_hot_channel_factors_2d_kernel,
    _compute_hydraulic_diagnostics_2d_kernel,
    _compute_hydraulic_diagnostics_2d_kernel_parallel,
    _compute_transient_mass_source_2d_kernel,
    _compute_transient_mass_source_2d_kernel_parallel,
    _inlet_plenum_predictor_2d_kernel,
    _update_properties_2d_kernel,
    _update_properties_2d_kernel_parallel,
    _update_two_phase_mixing_2d_kernel,
    _update_two_phase_properties_2d_kernel,
    _update_two_phase_properties_2d_kernel_parallel,
    _update_void_drift_2d_kernel,
    _validate_blockage_topology_2d,
)
from pysubchannel.backends.parallel import (
    ParallelCommunicator,
    get_comm_stats,
    local_thread_context,
)
from pysubchannel.backends.partition import (
    SubdomainPartition,
    build_subdomain_partition,
    slice_local_geometry_arrays,
)
from pysubchannel.closures.friction._base import FrictionKernel
from pysubchannel.core.geometry import SubchannelGeometry
from pysubchannel.core.state import FluidTable2D, SubchannelState

_EMPTY_2D = np.empty((0, 0), dtype=np.float64)


def _build_owned_coloring(part: SubdomainPartition) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Build deterministic greedy graph coloring restricted strictly to owned-to-owned gaps."""
    n_owned = part.n_owned
    if n_owned == 0:
        return np.zeros(1, dtype=np.int32), np.empty(0, dtype=np.int32)
    internal_from: list[int] = []
    internal_to: list[int] = []
    adj: list[list[int]] = [[] for _ in range(n_owned)]
    for lg in range(part.n_local_gap):
        li = int(part.local_gap_from[lg])
        lj = int(part.local_gap_to[lg])
        if li < n_owned and lj < n_owned:
            g_idx = len(internal_from)
            internal_from.append(li)
            internal_to.append(lj)
            adj[li].append(g_idx)
            adj[lj].append(g_idx)
    ptr = np.zeros(n_owned + 1, dtype=np.int32)
    tot = 0
    for i in range(n_owned):
        tot += len(adj[i])
        ptr[i + 1] = tot
    indices = np.empty(tot, dtype=np.int32)
    cur = 0
    for i in range(n_owned):
        for g_idx in adj[i]:
            indices[cur] = g_idx
            cur += 1
    return build_graph_coloring_kernel(
        n_owned,
        np.asarray(internal_from, dtype=np.int32),
        np.asarray(internal_to, dtype=np.int32),
        ptr,
        indices,
    )


@njit(cache=True)
def _mpi_momentum_predictor_kernel(
    n_owned: int,
    dz: np.ndarray,
    area_2d_loc: np.ndarray,
    dh_2d_loc: np.ndarray,
    k_grid_eff_owned: np.ndarray,
    beta_grid_add_loc: np.ndarray,
    vane_force_coeff_loc: np.ndarray,
    vane_swirl_divfree_loc: np.ndarray,
    local_gap_from: np.ndarray,
    local_gap_to: np.ndarray,
    gap_width_2d_loc: np.ndarray,
    gap_length_loc: np.ndarray,
    gap_k_mult_loc: np.ndarray,
    gap_beta_mult_loc: np.ndarray,
    outlet_k_loss_owned: np.ndarray,
    outlet_blocked_owned: np.ndarray,
    local_ch_gap_ptr: np.ndarray,
    local_ch_gap_indices: np.ndarray,
    local_ch_gap_sign: np.ndarray,
    pressure_loc: np.ndarray,
    mass_flow_loc: np.ndarray,
    cross_flow_loc: np.ndarray,
    density_loc: np.ndarray,
    viscosity_owned: np.ndarray,
    phi2_wall_owned: np.ndarray,
    phi2_grid_owned: np.ndarray,
    phi2_out_owned: np.ndarray,
    theta_mix_gap_loc: np.ndarray,
    friction_fn: FrictionKernel,
    beta_mixing: float,
    k_lateral: float,
    f_turb_mom: float,
    gravity: float,
    relax_m: float,
    relax_w: float,
    use_vane_momentum: bool,
    has_divfree_swirl: bool,
    g_bulk_ref: float,
    inv_dt: float,
    mass_flow_old_owned: np.ndarray,
    cross_flow_old_loc: np.ndarray,
    is_transient: bool,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Subdomain momentum predictor: updates all `n_local_gap` gaps and `n_owned` channels."""
    n_z = dz.shape[0]
    n_local_ch = area_2d_loc.shape[1]
    n_local_gap = local_gap_from.shape[0]

    d_ax_owned = np.empty((n_z, n_owned), dtype=np.float64)
    d_lat_loc = np.empty((n_z, n_local_gap), dtype=np.float64)
    m_star_owned = np.empty((n_z + 1, n_owned), dtype=np.float64)
    for n in range(n_z + 1):
        for i in range(n_owned):
            m_star_owned[n, i] = mass_flow_loc[n, i]
    w_star_loc = cross_flow_loc.copy()
    max_mom_res = 0.0

    u_ax_loc = np.empty((n_z + 1, n_local_ch), dtype=np.float64)
    for n in range(n_z + 1):
        c_idx = n - 1 if n > 0 else 0
        for i in range(n_local_ch):
            u_ax_loc[n, i] = mass_flow_loc[n, i] / max(density_loc[n, i] * area_2d_loc[c_idx, i], 1e-12)

    for n in range(n_z):
        dzn = dz[n]
        for g in range(n_local_gap):
            i = local_gap_from[g]
            j = local_gap_to[g]
            sg = gap_width_2d_loc[n, g]
            lg = gap_length_loc[g]
            k_lat_g = k_lateral * gap_k_mult_loc[g]
            w_old = cross_flow_loc[n + 1, g]
            w_prev = cross_flow_loc[n, g]

            if w_old >= 0.0:
                u_donor = u_ax_loc[n + 1, i]
                rho_donor = density_loc[n + 1, i]
            else:
                u_donor = u_ax_loc[n + 1, j]
                rho_donor = density_loc[n + 1, j]
            u_prev = u_ax_loc[n, i] if w_prev >= 0.0 else u_ax_loc[n, j]

            a_inert = abs(u_donor) / dzn
            a_time = inv_dt if is_transient else 0.0
            w_fric_scale = abs(w_old)
            vane_rhs = 0.0
            if use_vane_momentum and has_divfree_swirl:
                w_vane_target = vane_swirl_divfree_loc[n, g] * g_bulk_ref
                w_vane_prev = vane_swirl_divfree_loc[n - 1, g] * g_bulk_ref if n > 0 else 0.0
                if abs(w_vane_target) > w_fric_scale:
                    w_fric_scale = abs(w_vane_target)
                a_fric = (k_lat_g * w_fric_scale) / max(2.0 * rho_donor * sg * lg, 1e-12)
                a_w = max(a_inert + a_fric + a_time, 1e-6)
                vane_rhs = (a_inert + a_fric) * w_vane_target - (u_prev * w_vane_prev) / dzn
            else:
                if use_vane_momentum:
                    cv = vane_force_coeff_loc[n, g]
                    if cv != 0.0:
                        g_bar_lat = 0.5 * (
                            abs(mass_flow_loc[n + 1, i]) / area_2d_loc[n, i]
                            + abs(mass_flow_loc[n + 1, j]) / area_2d_loc[n, j]
                        )
                        rho_bar_lat = 0.5 * (density_loc[n + 1, i] + density_loc[n + 1, j])
                        w_vane_abs = abs(cv) * g_bar_lat * sg
                        if w_vane_abs > w_fric_scale:
                            w_fric_scale = w_vane_abs
                        vane_rhs = (
                            k_lat_g
                            * abs(cv)
                            * cv
                            * (g_bar_lat * g_bar_lat / max(2.0 * rho_bar_lat, 1e-12))
                            * (sg / lg)
                        )
                a_fric = (k_lat_g * w_fric_scale) / max(2.0 * rho_donor * sg * lg, 1e-12)
                a_w = max(a_inert + a_fric + a_time, 1e-6)

            t_rhs = inv_dt * cross_flow_old_loc[n + 1, g] if is_transient else 0.0
            rhs = (
                (sg / lg) * (pressure_loc[n, i] - pressure_loc[n, j])
                + (u_prev * w_prev) / dzn
                + vane_rhs
                + t_rhs
            )
            w_new = rhs / a_w
            w_star_loc[n + 1, g] = (1.0 - relax_w) * w_old + relax_w * w_new
            d_lat_loc[n, g] = relax_w * (sg / lg) / a_w

    for n in range(n_z):
        dzn = dz[n]
        is_top = n == n_z - 1
        for i in range(n_owned):
            if is_top and outlet_blocked_owned[i] != 0:
                m_star_owned[n + 1, i] = 0.0
                d_ax_owned[n, i] = 0.0
                continue

            ai = area_2d_loc[n, i]
            ai_in = area_2d_loc[n - 1, i] if n > 0 else ai
            a_bar = 0.5 * (ai_in + ai)
            dhi = dh_2d_loc[n, i]

            m_in = mass_flow_loc[n, i]
            m_old = mass_flow_loc[n + 1, i]
            rho_in = density_loc[n, i]
            rho_out = density_loc[n + 1, i]
            rho_mid = 0.5 * (rho_in + rho_out)
            mu_mid = 0.5 * (viscosity_owned[n, i] + viscosity_owned[n + 1, i])

            a_lat = 0.0
            rhs_lat = 0.0
            inv_rho_a = 1.0 / max(rho_out * ai, 1e-12)
            for idx in range(local_ch_gap_ptr[i], local_ch_gap_ptr[i + 1]):
                g = local_ch_gap_indices[idx]
                s = local_ch_gap_sign[idx]
                ii = local_gap_from[g]
                jj = local_gap_to[g]
                nb = jj if i == ii else ii
                wg = w_star_loc[n + 1, g]
                w_out = s * wg
                g_bar = 0.5 * (
                    abs(mass_flow_loc[n + 1, ii]) / area_2d_loc[n, ii]
                    + abs(mass_flow_loc[n + 1, jj]) / area_2d_loc[n, jj]
                )
                beta_eff = (
                    beta_mixing * gap_beta_mult_loc[g] + beta_grid_add_loc[n, g]
                ) * theta_mix_gap_loc[n, g]
                w_turb = beta_eff * g_bar * gap_width_2d_loc[n, g]

                c_turb = dzn * f_turb_mom * w_turb
                a_lat += c_turb * inv_rho_a
                rhs_lat += c_turb * u_ax_loc[n + 1, nb]

                if w_out >= 0.0:
                    a_lat += dzn * w_out * inv_rho_a
                else:
                    rhs_lat += dzn * (-w_out) * u_ax_loc[n + 1, nb]

            m_mid = 0.5 * (m_in + m_old)
            re = abs(m_mid) * dhi / max(ai * mu_mid, 1e-12)
            f_darcy = friction_fn(re)
            k_eff = k_grid_eff_owned[n, i]

            k_fric = (
                0.5 * phi2_wall_owned[n, i] * f_darcy * dzn / dhi
                + 0.5 * phi2_grid_owned[n, i] * k_eff
            ) / (rho_mid * ai)

            a_acc = abs(m_old) * inv_rho_a
            a_f = 0.5 * k_fric * abs(m_mid)
            a_time_m = dzn * inv_dt if is_transient else 0.0
            a_out = 0.0
            if is_top and outlet_k_loss_owned[i] > 0.0:
                m_out_scale = max(abs(m_old), 1e-6 * rho_out * ai)
                a_out = 0.5 * phi2_out_owned[i] * outlet_k_loss_owned[i] * m_out_scale * inv_rho_a

            a_m = max(a_acc + a_f + a_lat + a_out + a_time_m, 1e-6)

            dp_force = a_bar * (pressure_loc[n, i] - pressure_loc[n + 1, i])
            grav_force = rho_mid * gravity * ai * dzn
            inlet_mom = (m_in * abs(m_in)) / max(rho_in * ai_in, 1e-12)
            fric_in_term = 0.5 * k_fric * abs(m_mid) * m_in
            time_rhs_m = dzn * inv_dt * mass_flow_old_owned[n + 1, i] if is_transient else 0.0

            rhs = dp_force - grav_force + inlet_mom + rhs_lat - fric_in_term + time_rhs_m
            m_new = rhs / a_m
            res = abs(m_new - m_old) / max(abs(m_old), 1e-9)
            if res > max_mom_res:
                max_mom_res = res

            m_star_owned[n + 1, i] = (1.0 - relax_m) * m_old + relax_m * m_new
            d_ax_owned[n, i] = relax_m * a_bar / a_m

    for n in range(1, n_z + 1):
        for i in range(n_owned):
            mass_flow_loc[n, i] = m_star_owned[n, i]
        for g in range(n_local_gap):
            cross_flow_loc[n, g] = w_star_loc[n, g]

    return d_ax_owned, d_lat_loc, max_mom_res


@njit(cache=True, parallel=True)
def _mpi_momentum_predictor_kernel_parallel(
    n_owned: int,
    dz: np.ndarray,
    area_2d_loc: np.ndarray,
    dh_2d_loc: np.ndarray,
    k_grid_eff_owned: np.ndarray,
    beta_grid_add_loc: np.ndarray,
    vane_force_coeff_loc: np.ndarray,
    vane_swirl_divfree_loc: np.ndarray,
    local_gap_from: np.ndarray,
    local_gap_to: np.ndarray,
    gap_width_2d_loc: np.ndarray,
    gap_length_loc: np.ndarray,
    gap_k_mult_loc: np.ndarray,
    gap_beta_mult_loc: np.ndarray,
    outlet_k_loss_owned: np.ndarray,
    outlet_blocked_owned: np.ndarray,
    local_ch_gap_ptr: np.ndarray,
    local_ch_gap_indices: np.ndarray,
    local_ch_gap_sign: np.ndarray,
    pressure_loc: np.ndarray,
    mass_flow_loc: np.ndarray,
    cross_flow_loc: np.ndarray,
    density_loc: np.ndarray,
    viscosity_owned: np.ndarray,
    phi2_wall_owned: np.ndarray,
    phi2_grid_owned: np.ndarray,
    phi2_out_owned: np.ndarray,
    theta_mix_gap_loc: np.ndarray,
    friction_fn: FrictionKernel,
    beta_mixing: float,
    k_lateral: float,
    f_turb_mom: float,
    gravity: float,
    relax_m: float,
    relax_w: float,
    use_vane_momentum: bool,
    has_divfree_swirl: bool,
    g_bulk_ref: float,
    inv_dt: float,
    mass_flow_old_owned: np.ndarray,
    cross_flow_old_loc: np.ndarray,
    is_transient: bool,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Hybrid MPI + Numba `prange` momentum predictor on subdomain."""
    n_z = dz.shape[0]
    n_local_ch = area_2d_loc.shape[1]
    n_local_gap = local_gap_from.shape[0]

    d_ax_owned = np.empty((n_z, n_owned), dtype=np.float64)
    d_lat_loc = np.empty((n_z, n_local_gap), dtype=np.float64)
    m_star_owned = np.empty((n_z + 1, n_owned), dtype=np.float64)
    for i in prange(n_owned):
        for n in range(n_z + 1):
            m_star_owned[n, i] = mass_flow_loc[n, i]
    w_star_loc = cross_flow_loc.copy()
    res_ch = np.zeros(n_owned, dtype=np.float64)

    u_ax_loc = np.empty((n_z + 1, n_local_ch), dtype=np.float64)
    for i in prange(n_local_ch):
        for n in range(n_z + 1):
            c_idx = n - 1 if n > 0 else 0
            u_ax_loc[n, i] = mass_flow_loc[n, i] / max(density_loc[n, i] * area_2d_loc[c_idx, i], 1e-12)

    for g in prange(n_local_gap):
        i = local_gap_from[g]
        j = local_gap_to[g]
        lg = gap_length_loc[g]
        k_lat_g = k_lateral * gap_k_mult_loc[g]
        a_time = inv_dt if is_transient else 0.0
        for n in range(n_z):
            dzn = dz[n]
            sg = gap_width_2d_loc[n, g]
            w_old = cross_flow_loc[n + 1, g]
            w_prev = cross_flow_loc[n, g]

            if w_old >= 0.0:
                u_donor = u_ax_loc[n + 1, i]
                rho_donor = density_loc[n + 1, i]
            else:
                u_donor = u_ax_loc[n + 1, j]
                rho_donor = density_loc[n + 1, j]
            u_prev = u_ax_loc[n, i] if w_prev >= 0.0 else u_ax_loc[n, j]

            a_inert = abs(u_donor) / dzn
            w_fric_scale = abs(w_old)
            vane_rhs = 0.0
            if use_vane_momentum and has_divfree_swirl:
                w_vane_target = vane_swirl_divfree_loc[n, g] * g_bulk_ref
                w_vane_prev = vane_swirl_divfree_loc[n - 1, g] * g_bulk_ref if n > 0 else 0.0
                if abs(w_vane_target) > w_fric_scale:
                    w_fric_scale = abs(w_vane_target)
                a_fric = (k_lat_g * w_fric_scale) / max(2.0 * rho_donor * sg * lg, 1e-12)
                a_w = max(a_inert + a_fric + a_time, 1e-6)
                vane_rhs = (a_inert + a_fric) * w_vane_target - (u_prev * w_vane_prev) / dzn
            else:
                if use_vane_momentum:
                    cv = vane_force_coeff_loc[n, g]
                    if cv != 0.0:
                        g_bar_lat = 0.5 * (
                            abs(mass_flow_loc[n + 1, i]) / area_2d_loc[n, i]
                            + abs(mass_flow_loc[n + 1, j]) / area_2d_loc[n, j]
                        )
                        rho_bar_lat = 0.5 * (density_loc[n + 1, i] + density_loc[n + 1, j])
                        w_vane_abs = abs(cv) * g_bar_lat * sg
                        if w_vane_abs > w_fric_scale:
                            w_fric_scale = w_vane_abs
                        vane_rhs = (
                            k_lat_g
                            * abs(cv)
                            * cv
                            * (g_bar_lat * g_bar_lat / max(2.0 * rho_bar_lat, 1e-12))
                            * (sg / lg)
                        )
                a_fric = (k_lat_g * w_fric_scale) / max(2.0 * rho_donor * sg * lg, 1e-12)
                a_w = max(a_inert + a_fric + a_time, 1e-6)

            t_rhs = inv_dt * cross_flow_old_loc[n + 1, g] if is_transient else 0.0
            rhs = (
                (sg / lg) * (pressure_loc[n, i] - pressure_loc[n, j])
                + (u_prev * w_prev) / dzn
                + vane_rhs
                + t_rhs
            )
            w_new = rhs / a_w
            w_star_loc[n + 1, g] = (1.0 - relax_w) * w_old + relax_w * w_new
            d_lat_loc[n, g] = relax_w * (sg / lg) / a_w

    for i in prange(n_owned):
        p_start = local_ch_gap_ptr[i]
        p_end = local_ch_gap_ptr[i + 1]
        out_blk = outlet_blocked_owned[i]
        out_k = outlet_k_loss_owned[i]
        local_max = 0.0
        for n in range(n_z):
            dzn = dz[n]
            is_top = n == n_z - 1
            if is_top and out_blk != 0:
                m_star_owned[n + 1, i] = 0.0
                d_ax_owned[n, i] = 0.0
                continue

            ai = area_2d_loc[n, i]
            ai_in = area_2d_loc[n - 1, i] if n > 0 else ai
            a_bar = 0.5 * (ai_in + ai)
            dhi = dh_2d_loc[n, i]

            m_in = mass_flow_loc[n, i]
            m_old = mass_flow_loc[n + 1, i]
            rho_in = density_loc[n, i]
            rho_out = density_loc[n + 1, i]
            rho_mid = 0.5 * (rho_in + rho_out)
            mu_mid = 0.5 * (viscosity_owned[n, i] + viscosity_owned[n + 1, i])

            a_lat = 0.0
            rhs_lat = 0.0
            inv_rho_a = 1.0 / max(rho_out * ai, 1e-12)
            for idx in range(p_start, p_end):
                g = local_ch_gap_indices[idx]
                s = local_ch_gap_sign[idx]
                ii = local_gap_from[g]
                jj = local_gap_to[g]
                nb = jj if i == ii else ii
                wg = w_star_loc[n + 1, g]
                w_out = s * wg
                g_bar = 0.5 * (
                    abs(mass_flow_loc[n + 1, ii]) / area_2d_loc[n, ii]
                    + abs(mass_flow_loc[n + 1, jj]) / area_2d_loc[n, jj]
                )
                beta_eff = (
                    beta_mixing * gap_beta_mult_loc[g] + beta_grid_add_loc[n, g]
                ) * theta_mix_gap_loc[n, g]
                w_turb = beta_eff * g_bar * gap_width_2d_loc[n, g]

                c_turb = dzn * f_turb_mom * w_turb
                a_lat += c_turb * inv_rho_a
                rhs_lat += c_turb * u_ax_loc[n + 1, nb]

                if w_out >= 0.0:
                    a_lat += dzn * w_out * inv_rho_a
                else:
                    rhs_lat += dzn * (-w_out) * u_ax_loc[n + 1, nb]

            m_mid = 0.5 * (m_in + m_old)
            re = abs(m_mid) * dhi / max(ai * mu_mid, 1e-12)
            f_darcy = friction_fn(re)
            k_eff = k_grid_eff_owned[n, i]

            k_fric = (
                0.5 * phi2_wall_owned[n, i] * f_darcy * dzn / dhi
                + 0.5 * phi2_grid_owned[n, i] * k_eff
            ) / (rho_mid * ai)

            a_acc = abs(m_old) * inv_rho_a
            a_f = 0.5 * k_fric * abs(m_mid)
            a_time_m = dzn * inv_dt if is_transient else 0.0
            a_out = 0.0
            if is_top and out_k > 0.0:
                m_out_scale = max(abs(m_old), 1e-6 * rho_out * ai)
                a_out = 0.5 * phi2_out_owned[i] * out_k * m_out_scale * inv_rho_a

            a_m = max(a_acc + a_f + a_lat + a_out + a_time_m, 1e-6)

            dp_force = a_bar * (pressure_loc[n, i] - pressure_loc[n + 1, i])
            grav_force = rho_mid * gravity * ai * dzn
            inlet_mom = (m_in * abs(m_in)) / max(rho_in * ai_in, 1e-12)
            fric_in_term = 0.5 * k_fric * abs(m_mid) * m_in
            time_rhs_m = dzn * inv_dt * mass_flow_old_owned[n + 1, i] if is_transient else 0.0

            rhs = dp_force - grav_force + inlet_mom + rhs_lat - fric_in_term + time_rhs_m
            m_new = rhs / a_m
            res = abs(m_new - m_old) / max(abs(m_old), 1e-9)
            if res > local_max:
                local_max = res

            m_star_owned[n + 1, i] = (1.0 - relax_m) * m_old + relax_m * m_new
            d_ax_owned[n, i] = relax_m * a_bar / a_m
        res_ch[i] = local_max

    for i in prange(n_owned):
        for n in range(1, n_z + 1):
            mass_flow_loc[n, i] = m_star_owned[n, i]
    for g in prange(n_local_gap):
        for n in range(1, n_z + 1):
            cross_flow_loc[n, g] = w_star_loc[n, g]

    max_mom_res = 0.0
    for i in range(n_owned):
        if res_ch[i] > max_mom_res:
            max_mom_res = res_ch[i]
    return d_ax_owned, d_lat_loc, max_mom_res


@njit(cache=True)
def _mpi_apply_pressure_correction_kernel(
    n_owned: int,
    dz: np.ndarray,
    local_gap_from: np.ndarray,
    local_gap_to: np.ndarray,
    pressure_loc: np.ndarray,
    mass_flow_loc: np.ndarray,
    cross_flow_loc: np.ndarray,
    d_ax_owned: np.ndarray,
    d_lat_loc: np.ndarray,
    p_prime_loc: np.ndarray,
    relax_p: float,
    use_plenum: bool,
    d_in_owned: np.ndarray,
    inlet_blocked_owned: np.ndarray,
    p_plenum_prime: float,
) -> float:
    """Apply P' correction on owned channels and all local gaps (with halo-synced `p_prime_loc`)."""
    n_z = dz.shape[0]
    n_local_gap = local_gap_from.shape[0]
    max_dp = abs(p_plenum_prime) if use_plenum else 0.0
    for n in range(n_z):
        for i in range(n_owned):
            dp_val = p_prime_loc[n, i]
            pressure_loc[n, i] += relax_p * dp_val
            if abs(dp_val) > max_dp:
                max_dp = abs(dp_val)
    if use_plenum:
        for i in range(n_owned):
            if inlet_blocked_owned[i] == 0:
                mass_flow_loc[0, i] += d_in_owned[i] * (p_plenum_prime - p_prime_loc[0, i])
            else:
                mass_flow_loc[0, i] = 0.0
    for n in range(n_z):
        for g in range(n_local_gap):
            ii = local_gap_from[g]
            jj = local_gap_to[g]
            cross_flow_loc[n + 1, g] += d_lat_loc[n, g] * (
                p_prime_loc[n, ii] - p_prime_loc[n, jj]
            )
        for i in range(n_owned):
            p_up = p_prime_loc[n + 1, i] if n + 1 < n_z else 0.0
            mass_flow_loc[n + 1, i] += d_ax_owned[n, i] * (p_prime_loc[n, i] - p_up)
    return max_dp


@njit(cache=True)
def _mpi_energy_plane_sweep_kernel(
    n: int,
    n_owned: int,
    dzn: float,
    g_plane: float,
    area_2d_loc: np.ndarray,
    local_gap_from: np.ndarray,
    local_gap_to: np.ndarray,
    gap_width_2d_loc: np.ndarray,
    gap_beta_mult_loc: np.ndarray,
    local_ch_gap_ptr: np.ndarray,
    local_ch_gap_indices: np.ndarray,
    local_ch_gap_sign: np.ndarray,
    beta_grid_add_loc: np.ndarray,
    vane_force_coeff_loc: np.ndarray,
    vane_swirl_divfree_loc: np.ndarray,
    mass_flow_loc: np.ndarray,
    cross_flow_loc: np.ndarray,
    linear_power_owned: np.ndarray,
    enthalpy_loc: np.ndarray,
    density_old_owned: np.ndarray,
    enthalpy_old_owned: np.ndarray,
    pressure_loc: np.ndarray,
    pressure_old_owned: np.ndarray,
    theta_mix_gap_loc: np.ndarray,
    dh_eq_vd_gap_loc: np.ndarray,
    beta_mixing: float,
    use_vane_thermal: bool,
    inv_dt: float,
    is_transient: bool,
) -> float:
    """One Gauss-Seidel sweep over owned channels `[0..n_owned-1]` on axial plane `n`."""
    max_step = 0.0
    for i in range(n_owned):
        if is_transient:
            vol = area_2d_loc[n, i] * dzn
            m_in_pos = mass_flow_loc[n, i] if mass_flow_loc[n, i] > 0.0 else 0.0
            diag = m_in_pos + vol * density_old_owned[n + 1, i] * inv_dt
            rhs = (
                m_in_pos * enthalpy_loc[n, i]
                + linear_power_owned[n, i] * dzn
                + vol * density_old_owned[n + 1, i] * enthalpy_old_owned[n + 1, i] * inv_dt
                + vol * (pressure_loc[n, i] - pressure_old_owned[n, i]) * inv_dt
            )
        else:
            diag = mass_flow_loc[n + 1, i]
            rhs = mass_flow_loc[n, i] * enthalpy_loc[n, i] + linear_power_owned[n, i] * dzn

        for idx in range(local_ch_gap_ptr[i], local_ch_gap_ptr[i + 1]):
            g = local_ch_gap_indices[idx]
            s = local_ch_gap_sign[idx]
            ii = local_gap_from[g]
            jj = local_gap_to[g]
            nb = jj if i == ii else ii
            w = cross_flow_loc[n + 1, g]
            g_bar = 0.5 * (
                abs(mass_flow_loc[n + 1, ii]) / area_2d_loc[n, ii]
                + abs(mass_flow_loc[n + 1, jj]) / area_2d_loc[n, jj]
            )
            beta_eff = (
                beta_mixing * gap_beta_mult_loc[g] + beta_grid_add_loc[n, g]
            ) * theta_mix_gap_loc[n, g]
            w_turb = beta_eff * g_bar * gap_width_2d_loc[n, g]
            if use_vane_thermal:
                c_swirl_s = vane_swirl_divfree_loc[n, g]
                w += c_swirl_s * g_plane
                c_disp_s = abs(vane_force_coeff_loc[n, g] * gap_width_2d_loc[n, g] - c_swirl_s)
                w_turb += 0.5 * c_disp_s * g_bar
            w_out = s * w
            diag += dzn * w_turb
            rhs += dzn * w_turb * enthalpy_loc[n + 1, nb]
            dh_vd = dh_eq_vd_gap_loc[n, g]
            if dh_vd != 0.0:
                rhs += dzn * s * w_turb * dh_vd
            if is_transient:
                if w_out < 0.0:
                    w_in = -w_out
                    diag += dzn * w_in
                    rhs += dzn * w_in * enthalpy_loc[n + 1, nb]
            else:
                if w_out >= 0.0:
                    diag += dzn * w_out
                else:
                    rhs += dzn * (-w_out) * enthalpy_loc[n + 1, nb]

        h_new = rhs / max(diag, 1e-12)
        if not math.isfinite(h_new):
            return math.nan
        diff = abs(h_new - enthalpy_loc[n + 1, i]) / max(abs(h_new), 1.0)
        if diff > max_step:
            max_step = diff
        enthalpy_loc[n + 1, i] = h_new
    return max_step


@njit(cache=True, parallel=True)
def _mpi_energy_plane_sweep_colored_parallel(
    n: int,
    n_owned: int,
    dzn: float,
    g_plane: float,
    area_2d_loc: np.ndarray,
    local_gap_from: np.ndarray,
    local_gap_to: np.ndarray,
    gap_width_2d_loc: np.ndarray,
    gap_beta_mult_loc: np.ndarray,
    local_ch_gap_ptr: np.ndarray,
    local_ch_gap_indices: np.ndarray,
    local_ch_gap_sign: np.ndarray,
    color_ptr: np.ndarray,
    color_nodes: np.ndarray,
    beta_grid_add_loc: np.ndarray,
    vane_force_coeff_loc: np.ndarray,
    vane_swirl_divfree_loc: np.ndarray,
    mass_flow_loc: np.ndarray,
    cross_flow_loc: np.ndarray,
    linear_power_owned: np.ndarray,
    enthalpy_loc: np.ndarray,
    density_old_owned: np.ndarray,
    enthalpy_old_owned: np.ndarray,
    pressure_loc: np.ndarray,
    pressure_old_owned: np.ndarray,
    theta_mix_gap_loc: np.ndarray,
    dh_eq_vd_gap_loc: np.ndarray,
    beta_mixing: float,
    use_vane_thermal: bool,
    inv_dt: float,
    is_transient: bool,
    diff_buf: np.ndarray,
) -> float:
    """One multicolored Gauss-Seidel sweep in parallel (`prange`) over owned channels."""
    n_colors = color_ptr.shape[0] - 1
    for c in range(n_colors):
        c_start = color_ptr[c]
        c_end = color_ptr[c + 1]
        for k in prange(c_start, c_end):
            i = color_nodes[k]
            if is_transient:
                vol = area_2d_loc[n, i] * dzn
                m_in_pos = mass_flow_loc[n, i] if mass_flow_loc[n, i] > 0.0 else 0.0
                diag = m_in_pos + vol * density_old_owned[n + 1, i] * inv_dt
                rhs = (
                    m_in_pos * enthalpy_loc[n, i]
                    + linear_power_owned[n, i] * dzn
                    + vol * density_old_owned[n + 1, i] * enthalpy_old_owned[n + 1, i] * inv_dt
                    + vol * (pressure_loc[n, i] - pressure_old_owned[n, i]) * inv_dt
                )
            else:
                diag = mass_flow_loc[n + 1, i]
                rhs = mass_flow_loc[n, i] * enthalpy_loc[n, i] + linear_power_owned[n, i] * dzn

            for idx in range(local_ch_gap_ptr[i], local_ch_gap_ptr[i + 1]):
                g = local_ch_gap_indices[idx]
                s = local_ch_gap_sign[idx]
                ii = local_gap_from[g]
                jj = local_gap_to[g]
                nb = jj if i == ii else ii
                w = cross_flow_loc[n + 1, g]
                g_bar = 0.5 * (
                    abs(mass_flow_loc[n + 1, ii]) / area_2d_loc[n, ii]
                    + abs(mass_flow_loc[n + 1, jj]) / area_2d_loc[n, jj]
                )
                beta_eff = (
                    beta_mixing * gap_beta_mult_loc[g] + beta_grid_add_loc[n, g]
                ) * theta_mix_gap_loc[n, g]
                w_turb = beta_eff * g_bar * gap_width_2d_loc[n, g]
                if use_vane_thermal:
                    c_swirl_s = vane_swirl_divfree_loc[n, g]
                    w += c_swirl_s * g_plane
                    c_disp_s = abs(vane_force_coeff_loc[n, g] * gap_width_2d_loc[n, g] - c_swirl_s)
                    w_turb += 0.5 * c_disp_s * g_bar
                w_out = s * w
                diag += dzn * w_turb
                rhs += dzn * w_turb * enthalpy_loc[n + 1, nb]
                dh_vd = dh_eq_vd_gap_loc[n, g]
                if dh_vd != 0.0:
                    rhs += dzn * s * w_turb * dh_vd
                if is_transient:
                    if w_out < 0.0:
                        w_in = -w_out
                        diag += dzn * w_in
                        rhs += dzn * w_in * enthalpy_loc[n + 1, nb]
                else:
                    if w_out >= 0.0:
                        diag += dzn * w_out
                    else:
                        rhs += dzn * (-w_out) * enthalpy_loc[n + 1, nb]

            h_new = rhs / max(diag, 1e-12)
            if not math.isfinite(h_new):
                diff_buf[i] = math.nan
                enthalpy_loc[n + 1, i] = math.nan
            else:
                diff_buf[i] = abs(h_new - enthalpy_loc[n + 1, i]) / max(abs(h_new), 1.0)
                enthalpy_loc[n + 1, i] = h_new

    max_step = 0.0
    for i in range(n_owned):
        d = diff_buf[i]
        if not math.isfinite(d):
            return math.nan
        if d > max_step:
            max_step = d
    return max_step


def _solve_energy_distributed(
    dz: NDArray[np.float64],
    part: SubdomainPartition,
    comm: ParallelCommunicator,
    area_2d_loc: NDArray[np.float64],
    gap_width_2d_loc: NDArray[np.float64],
    gap_beta_mult_loc: NDArray[np.float64],
    beta_grid_add_loc: NDArray[np.float64],
    vane_force_coeff_loc: NDArray[np.float64],
    vane_swirl_divfree_loc: NDArray[np.float64],
    mass_flow_loc: NDArray[np.float64],
    cross_flow_loc: NDArray[np.float64],
    linear_power_owned: NDArray[np.float64],
    enthalpy_loc: NDArray[np.float64],
    density_old_owned: NDArray[np.float64],
    enthalpy_old_owned: NDArray[np.float64],
    pressure_loc: NDArray[np.float64],
    pressure_old_owned: NDArray[np.float64],
    theta_mix_gap_loc: NDArray[np.float64],
    dh_eq_vd_gap_loc: NDArray[np.float64],
    beta_mixing: float,
    use_vane_thermal: bool,
    inv_dt: float,
    is_transient: bool,
    use_local_parallel: bool,
    color_ptr: NDArray[np.int32] | None,
    color_nodes: NDArray[np.int32] | None,
    *,
    max_gs_iter: int = 250,
    tol_gs: float = 1e-13,
) -> float:
    """Plane-by-plane distributed implicit energy solver with halo synchronization."""
    n_z = int(dz.shape[0])
    n_owned = part.n_owned
    max_dh_rel_loc = 0.0
    diff_buf = np.empty(n_owned, dtype=np.float64) if n_owned > 0 else np.empty(0, dtype=np.float64)

    for n in range(n_z):
        dzn = float(dz[n])
        h_old_plane = enthalpy_loc[n + 1, :n_owned].copy()
        if n_owned > 0:
            zero_mask = enthalpy_loc[n + 1, :n_owned] <= 0.0
            if np.any(zero_mask):
                enthalpy_loc[n + 1, :n_owned][zero_mask] = enthalpy_loc[n, :n_owned][zero_mask]
        part.exchange_channel_field_1d(comm, enthalpy_loc[n + 1, :], tag=300)

        if use_vane_thermal:
            a_loc = float(np.sum(area_2d_loc[n, :n_owned])) if n_owned > 0 else 0.0
            m_loc = float(np.sum(np.abs(mass_flow_loc[n + 1, :n_owned]))) if n_owned > 0 else 0.0
            red = comm.allreduce_sum_array(np.array([m_loc, a_loc], dtype=np.float64))
            g_plane = float(red[0]) / max(float(red[1]), 1e-12)
        else:
            g_plane = 0.0

        for _ in range(max_gs_iter):
            if n_owned == 0:
                step_loc = 0.0
            elif use_local_parallel and color_ptr is not None and color_nodes is not None:
                step_loc = float(
                    _mpi_energy_plane_sweep_colored_parallel(
                        n,
                        n_owned,
                        dzn,
                        g_plane,
                        area_2d_loc,
                        part.local_gap_from,
                        part.local_gap_to,
                        gap_width_2d_loc,
                        gap_beta_mult_loc,
                        part.local_ch_gap_ptr,
                        part.local_ch_gap_indices,
                        part.local_ch_gap_sign,
                        color_ptr,
                        color_nodes,
                        beta_grid_add_loc,
                        vane_force_coeff_loc,
                        vane_swirl_divfree_loc,
                        mass_flow_loc,
                        cross_flow_loc,
                        linear_power_owned,
                        enthalpy_loc,
                        density_old_owned,
                        enthalpy_old_owned,
                        pressure_loc,
                        pressure_old_owned,
                        theta_mix_gap_loc,
                        dh_eq_vd_gap_loc,
                        beta_mixing,
                        use_vane_thermal,
                        inv_dt,
                        is_transient,
                        diff_buf,
                    )
                )
            else:
                step_loc = float(
                    _mpi_energy_plane_sweep_kernel(
                        n,
                        n_owned,
                        dzn,
                        g_plane,
                        area_2d_loc,
                        part.local_gap_from,
                        part.local_gap_to,
                        gap_width_2d_loc,
                        gap_beta_mult_loc,
                        part.local_ch_gap_ptr,
                        part.local_ch_gap_indices,
                        part.local_ch_gap_sign,
                        beta_grid_add_loc,
                        vane_force_coeff_loc,
                        vane_swirl_divfree_loc,
                        mass_flow_loc,
                        cross_flow_loc,
                        linear_power_owned,
                        enthalpy_loc,
                        density_old_owned,
                        enthalpy_old_owned,
                        pressure_loc,
                        pressure_old_owned,
                        theta_mix_gap_loc,
                        dh_eq_vd_gap_loc,
                        beta_mixing,
                        use_vane_thermal,
                        inv_dt,
                        is_transient,
                    )
                )

            part.exchange_channel_field_1d(comm, enthalpy_loc[n + 1, :], tag=301)
            any_nan = comm.allreduce_or_bool(not math.isfinite(step_loc))
            if any_nan:
                return math.nan
            step_glob = comm.allreduce_max_float(step_loc)
            if step_glob < tol_gs:
                break

        if n_owned > 0:
            h_cur = enthalpy_loc[n + 1, :n_owned]
            if not np.all(np.isfinite(h_cur)):
                max_dh_rel_loc = math.nan
            else:
                rel = float(np.max(np.abs(h_cur - h_old_plane) / np.maximum(np.abs(h_cur), 1.0)))
                if rel > max_dh_rel_loc:
                    max_dh_rel_loc = rel

    if comm.allreduce_or_bool(not math.isfinite(max_dh_rel_loc)):
        return math.nan
    return comm.allreduce_max_float(max_dh_rel_loc)


def _compute_k_grid_eff_owned(
    area_2d_owned: NDArray[np.float64],
    dh_2d_owned: NDArray[np.float64],
    k_grid_owned: NDArray[np.float64],
    mass_flow_owned: NDArray[np.float64],
    viscosity_owned: NDArray[np.float64],
    friction_fn: FrictionKernel,
    dyn_grids_owned: tuple[tuple[Callable[..., float], NDArray[np.float64]], ...],
    k_grid_buf: NDArray[np.float64],
    use_parallel: bool,
) -> NDArray[np.float64]:
    if not dyn_grids_owned or area_2d_owned.shape[1] == 0:
        return k_grid_owned
    k_grid_buf[:, :] = k_grid_owned
    kern = (
        _accumulate_dynamic_grid_k_2d_kernel_parallel
        if use_parallel
        else _accumulate_dynamic_grid_k_2d_kernel
    )
    for grid_kernel, grid_params_owned in dyn_grids_owned:
        kern(
            area_2d_owned,
            dh_2d_owned,
            mass_flow_owned,
            viscosity_owned,
            friction_fn,
            grid_params_owned,
            grid_kernel,
            k_grid_buf,
        )
    return k_grid_buf


def _exchange_packed_fields(
    part: SubdomainPartition,
    comm: ParallelCommunicator,
    fields: tuple[NDArray[np.float64], ...],
    tag: int,
) -> None:
    """Pack multiple `(n_rows, n_local_ch)` fields into a single non-blocking MPI halo exchange."""
    if part.n_ranks <= 1 or (not part.send_neighbors and not part.recv_neighbors):
        return
    n_local_ch = part.n_local_ch
    total_rows = sum(int(f.shape[0]) for f in fields)
    packed = np.empty((total_rows, n_local_ch), dtype=np.float64)
    offset = 0
    for f in fields:
        nr = int(f.shape[0])
        packed[offset : offset + nr, :] = f
        offset += nr
    part.exchange_channel_field_2d(comm, packed, tag=tag)
    offset = 0
    for f in fields:
        nr = int(f.shape[0])
        f[:, part.n_owned :] = packed[offset : offset + nr, part.n_owned :]
        offset += nr


def _solve_simple_mpi_core(
    geom: SubchannelGeometry,
    state: SubchannelState,
    fluid: FluidTable2D,
    config: SolverConfig,
    comm: ParallelCommunicator,
    *,
    state_old: SubchannelState | None = None,
    dt: float = 0.0,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
    partition: SubdomainPartition | None = None,
) -> dict[str, float]:
    """Unified distributed OpenMPI SIMPLE solver (steady/transient, 1D/2D deformed)."""
    is_transient = state_old is not None and dt > 0.0
    if state_old is not None and (dt <= 0.0 or not np.isfinite(dt)):
        raise ValueError(f"dt must be finite and > 0 s, got {dt}.")
    inv_dt = (1.0 / float(dt)) if is_transient else 0.0

    t_solve_start = time.perf_counter()
    comm_stats_start = get_comm_stats(comm)
    n_z = geom.n_z
    n_ch = geom.n_ch
    n_unknowns = n_z * n_ch

    inlet_mode = config.inlet_bc_mode.strip().lower()
    if inlet_mode not in ("mass_flow", "uniform_pressure"):
        raise ValueError(f"Invalid inlet_bc_mode: '{config.inlet_bc_mode}'.")

    area_2d_glob = geom.effective_area_2d()
    wetted_2d_glob = geom.effective_wetted_perim_2d()
    heated_2d_glob = geom.effective_heated_perim_2d()
    dh_2d_glob = geom.effective_dh_2d()
    gap_w_2d_glob = geom.effective_gap_width_2d()

    if np.any(geom.inlet_blocked != 0) or np.any(geom.outlet_blocked != 0):
        in_ok, out_ok = _validate_blockage_topology_2d(
            n_ch,
            geom.gap_from,
            geom.gap_to,
            geom.ch_gap_ptr,
            geom.ch_gap_indices,
            geom.inlet_blocked,
            geom.outlet_blocked,
        )
        if not in_ok:
            raise ValueError("Invalid total blockage: connected component has no open inlet.")
        if not out_ok:
            raise ValueError("Invalid total blockage: connected component has no open outlet.")

    m_tot_target = float(np.sum(state.mass_flow[0, :]))
    if m_tot_target <= 0.0:
        raise ValueError("Total inlet mass flow rate must be strictly positive.")
    open_inlet_mask = geom.inlet_blocked == 0
    n_open_inlet = int(np.sum(open_inlet_mask))
    if n_open_inlet == 0:
        raise ValueError("All subchannels are totally blocked at the inlet.")
    if np.any(geom.inlet_blocked != 0):
        state.mass_flow[0, ~open_inlet_mask] = 0.0
        open_sum = float(np.sum(state.mass_flow[0, open_inlet_mask]))
        if open_sum > 0.0:
            state.mass_flow[0, open_inlet_mask] *= m_tot_target / open_sum
        else:
            area_open_g = area_2d_glob[0, open_inlet_mask]
            state.mass_flow[0, open_inlet_mask] = m_tot_target * (
                area_open_g / float(np.sum(area_open_g))
            )
    if np.any(geom.outlet_blocked != 0):
        state.mass_flow[-1, geom.outlet_blocked != 0] = 0.0

    use_plenum_mode = inlet_mode == "uniform_pressure" and n_open_inlet >= 2
    m_avg_open = m_tot_target / float(n_open_inlet)

    p_out = state.pressure[-1, :].copy()
    if not is_transient:
        for n in range(n_z):
            if np.all(state.pressure[n, :] == 0.0):
                state.pressure[n, :] = p_out
        for n in range(1, n_z + 1):
            if np.all(state.mass_flow[n, :] == 0.0):
                state.mass_flow[n, :] = state.mass_flow[0, :]
            if np.all(state.enthalpy[n, :] == 0.0):
                state.enthalpy[n, :] = state.enthalpy[0, :]

    # Build deterministic lateral subdomain partition and global Galerkin coarse topology
    part = (
        partition
        if partition is not None
        else build_subdomain_partition(geom, comm.rank, comm.size, method=config.mpi_partitioner)
    )
    n_owned = part.n_owned
    n_local_gap = part.n_local_gap
    ch_loc_idx = part.local_to_global_ch
    gap_loc_idx = part.local_to_global_gap
    owned_idx = part.owned_global

    # Coarse topology for exact global 2-level Galerkin coarse operator
    cg_glob, n_grp, c_from, c_to, gap_to_cgap = build_coarse_topology(
        n_ch,
        geom.gap_from,
        geom.gap_to,
        geom.ch_gap_ptr,
        geom.ch_gap_indices,
        geom.coarse_group,
    )
    # Guarantee a non-trivial coarse space even for small bundles (e.g., 2x2 or 3x3)
    if n_grp >= n_ch and n_ch >= 2:
        cg_glob = np.zeros(n_ch, dtype=np.int32)
        n_grp = 1
        c_from = np.empty(0, dtype=np.int32)
        c_to = np.empty(0, dtype=np.int32)
        gap_to_cgap = np.full(geom.n_gap, -1, dtype=np.int32)

    owned_coarse_group = np.ascontiguousarray(cg_glob[owned_idx], dtype=np.int32)
    local_gap_to_cgap = np.ascontiguousarray(gap_to_cgap[gap_loc_idx], dtype=np.int32)

    # Slice local SoA geometry arrays
    loc_geom = slice_local_geometry_arrays(geom, part)
    dz = loc_geom["dz"]
    area_2d_loc = np.ascontiguousarray(area_2d_glob[:, ch_loc_idx], dtype=np.float64)
    wetted_2d_owned = np.ascontiguousarray(wetted_2d_glob[:, owned_idx], dtype=np.float64)
    heated_2d_owned = np.ascontiguousarray(heated_2d_glob[:, owned_idx], dtype=np.float64)
    dh_2d_loc = np.ascontiguousarray(dh_2d_glob[:, ch_loc_idx], dtype=np.float64)
    gap_w_2d_loc = np.ascontiguousarray(gap_w_2d_glob[:, gap_loc_idx], dtype=np.float64)
    area_2d_owned = np.ascontiguousarray(area_2d_loc[:, :n_owned], dtype=np.float64)
    dh_2d_owned = np.ascontiguousarray(dh_2d_loc[:, :n_owned], dtype=np.float64)
    k_grid_owned = np.ascontiguousarray(geom.k_grid[:, owned_idx], dtype=np.float64)
    inlet_k_owned = np.ascontiguousarray(geom.inlet_k_loss[owned_idx], dtype=np.float64)
    inlet_blk_owned = np.ascontiguousarray(geom.inlet_blocked[owned_idx], dtype=np.int8)
    outlet_k_owned = np.ascontiguousarray(geom.outlet_k_loss[owned_idx], dtype=np.float64)
    outlet_blk_owned = np.ascontiguousarray(geom.outlet_blocked[owned_idx], dtype=np.int8)
    grid_tdc_owned = np.ascontiguousarray(geom.grid_tdc_eff[:, owned_idx], dtype=np.float64)
    f_chf_ov_owned = np.ascontiguousarray(geom.f_chf_grid_override[:, owned_idx], dtype=np.float64)
    gap_length_loc = loc_geom["gap_length"]
    gap_k_mult_loc = loc_geom["gap_k_mult"]
    gap_beta_mult_loc = loc_geom["gap_beta_mult"]
    beta_grid_add_loc = loc_geom["beta_grid_add"]
    vane_force_loc = loc_geom["vane_force_coeff"]
    vane_swirl_loc = loc_geom["vane_swirl_divfree"]

    closures = resolve_solver_closures(config)
    dyn_grids_global = resolve_dynamic_grid_kernels(geom)
    dyn_grids_owned = tuple(
        (gk, np.ascontiguousarray(gp[:, owned_idx, :], dtype=np.float64))
        for gk, gp in dyn_grids_global
    )
    use_tp_mixing = closures.use_tp_mixing
    use_void_drift = closures.use_void_drift
    use_vane_momentum = closures.use_vane_momentum
    use_vane_thermal = closures.use_vane_thermal

    use_local_parallel = bool(
        config.parallel and n_owned >= max(1, int(config.min_channels_parallel))
    )
    color_ptr, color_nodes = _build_owned_coloring(part) if use_local_parallel else (None, None)

    # Local state arrays (columns [0:n_owned] are owned; [n_owned:n_local_ch] are halo)
    p_loc = np.ascontiguousarray(state.pressure[:, ch_loc_idx], dtype=np.float64)
    h_loc = np.ascontiguousarray(state.enthalpy[:, ch_loc_idx], dtype=np.float64)
    m_loc = np.ascontiguousarray(state.mass_flow[:, ch_loc_idx], dtype=np.float64)
    rho_loc = np.ascontiguousarray(state.density[:, ch_loc_idx], dtype=np.float64)
    t_owned = np.ascontiguousarray(state.temperature[:, owned_idx], dtype=np.float64)
    visc_owned = np.empty((n_z + 1, n_owned), dtype=np.float64)
    q_eq_owned = np.ascontiguousarray(state.quality_eq[:, owned_idx], dtype=np.float64)
    q_flow_loc = np.ascontiguousarray(state.quality_flow[:, ch_loc_idx], dtype=np.float64)
    void_loc = np.ascontiguousarray(state.void_fraction[:, ch_loc_idx], dtype=np.float64)
    w_loc = np.ascontiguousarray(state.cross_flow[:, gap_loc_idx], dtype=np.float64)
    q_lin_owned = np.ascontiguousarray(state.linear_power[:, owned_idx], dtype=np.float64)

    k_grid_eff_buf = np.empty((n_z, n_owned), dtype=np.float64)
    phi2_wall_owned = np.ones((n_z, n_owned), dtype=np.float64)
    phi2_grid_owned = np.ones((n_z, n_owned), dtype=np.float64)
    phi2_out_owned = np.ones(n_owned, dtype=np.float64)
    theta_mix_gap_loc = np.ones((n_z, n_local_gap), dtype=np.float64)
    dh_eq_vd_gap_loc = np.zeros((n_z, n_local_gap), dtype=np.float64)
    d_in_owned = np.zeros(n_owned, dtype=np.float64)

    if is_transient and state_old is not None:
        m_old_owned = np.ascontiguousarray(state_old.mass_flow[:, owned_idx], dtype=np.float64)
        w_old_loc = np.ascontiguousarray(state_old.cross_flow[:, gap_loc_idx], dtype=np.float64)
        rho_old_owned = np.ascontiguousarray(state_old.density[:, owned_idx], dtype=np.float64)
        h_old_owned = np.ascontiguousarray(state_old.enthalpy[:, owned_idx], dtype=np.float64)
        p_old_owned = np.ascontiguousarray(state_old.pressure[:, owned_idx], dtype=np.float64)
        mass_accum_owned = np.zeros((n_z, n_owned), dtype=np.float64)
        d_comp_owned = np.zeros((n_z, n_owned), dtype=np.float64)
        rho_prev_owned = rho_loc[:, :n_owned].copy()
        vol_owned = dz[:, None] * area_2d_owned
    else:
        m_old_owned = _EMPTY_2D
        w_old_loc = _EMPTY_2D
        rho_old_owned = _EMPTY_2D
        h_old_owned = _EMPTY_2D
        p_old_owned = _EMPTY_2D
        mass_accum_owned = _EMPTY_2D
        d_comp_owned = _EMPTY_2D
        rho_prev_owned = _EMPTY_2D
        vol_owned = _EMPTY_2D

    p_scale = max(float(np.mean(p_out)), 1.0)
    has_divfree_swirl = bool(
        use_vane_momentum and geom.n_gap > 0 and np.any(geom.vane_swirl_divfree != 0.0)
    )
    g_bulk_ref = float(
        np.sum(np.abs(state.mass_flow[0, :])) / max(float(np.sum(area_2d_glob[0, :])), 1.0e-12)
    )

    if use_plenum_mode and is_transient and state_old is not None:
        area_open = area_2d_glob[0, open_inlet_mask]
        g0_old = state_old.mass_flow[0, open_inlet_mask] / area_open
        dp0_old = (
            0.5
            * geom.inlet_k_loss[open_inlet_mask]
            * g0_old
            * np.abs(g0_old)
            / np.maximum(state_old.density[0, open_inlet_mask], 1e-12)
        )
        p_plenum = float(
            np.sum(area_open * (state_old.pressure[0, open_inlet_mask] + dp0_old))
            / np.sum(area_open)
        )
        plenum_initialized = True
    else:
        p_plenum = float(np.mean(p_out))
        plenum_initialized = False

    res_p = math.inf
    res_h = math.inf
    res_m = math.inf
    res_rho = 0.0 if not is_transient else math.inf
    res_plenum = 0.0
    mass_err = 0.0 if not is_transient else math.inf
    energy_err = 0.0 if not is_transient else math.inf
    converged = False
    n_iter = 0
    max_iters = max(config.max_outer_iter, 150) if is_transient else config.max_outer_iter
    rho_relax = float(np.clip(config.transient_relax_rho, 0.1, 1.0))

    tp_prop_fn = (
        _update_two_phase_properties_2d_kernel_parallel
        if use_local_parallel
        else _update_two_phase_properties_2d_kernel
    )
    sp_prop_fn = (
        _update_properties_2d_kernel_parallel
        if use_local_parallel
        else _update_properties_2d_kernel
    )
    mom_fn = (
        _mpi_momentum_predictor_kernel_parallel
        if use_local_parallel
        else _mpi_momentum_predictor_kernel
    )
    mass_src_fn = (
        _compute_transient_mass_source_2d_kernel_parallel
        if use_local_parallel
        else _compute_transient_mass_source_2d_kernel
    )

    t_iter_start = time.perf_counter()
    for it in range(1, max_iters + 1):
        if cancel_event is not None:
            if comm.allreduce_or_bool(cancel_event.is_set()):
                raise SimulationCancelledError(
                    f"Distributed simulation interrupted by user at iteration {it - 1}."
                )
        n_iter = it
        if is_transient and n_owned > 0:
            rho_prev_owned[:, :] = rho_loc[:, :n_owned]

        # 1) Thermodynamic properties on owned channels
        p_own_v = np.ascontiguousarray(p_loc[:, :n_owned], dtype=np.float64)
        h_own_v = np.ascontiguousarray(h_loc[:, :n_owned], dtype=np.float64)
        m_own_v = np.ascontiguousarray(m_loc[:, :n_owned], dtype=np.float64)
        rho_own_v = np.ascontiguousarray(rho_loc[:, :n_owned], dtype=np.float64)
        qflow_own_v = np.ascontiguousarray(q_flow_loc[:, :n_owned], dtype=np.float64)
        void_own_v = np.ascontiguousarray(void_loc[:, :n_owned], dtype=np.float64)

        if config.two_phase:
            if n_owned > 0:
                tp_prop_fn(
                    area_2d_owned,
                    dh_2d_owned,
                    heated_2d_owned,
                    p_own_v,
                    h_own_v,
                    m_own_v,
                    q_lin_owned,
                    rho_own_v,
                    t_owned,
                    visc_owned,
                    q_eq_owned,
                    qflow_own_v,
                    void_own_v,
                    phi2_wall_owned,
                    phi2_grid_owned,
                    phi2_out_owned,
                    fluid.rho,
                    fluid.temp,
                    fluid.mu,
                    fluid.k,
                    fluid.cp,
                    fluid.t_sat,
                    fluid.h_f,
                    fluid.h_g,
                    fluid.rho_f,
                    fluid.rho_g,
                    fluid.mu_f,
                    fluid.mu_g,
                    fluid.sigma,
                    fluid.p_min,
                    fluid.dp,
                    fluid.h_min,
                    fluid.dh,
                    config.gravity,
                    closures.void_fn,
                    closures.subcool_fn,
                    closures.phi2_fn,
                )
            if is_transient and n_owned > 0:
                res_rho_loc = (
                    float(
                        np.max(
                            np.abs(rho_own_v - rho_prev_owned)
                            / np.maximum(np.abs(rho_own_v), 1.0e-12)
                        )
                    )
                    if np.all(np.isfinite(rho_own_v))
                    else float("nan")
                )
                ar = min(rho_relax, 0.5) if dt < 0.02 else rho_relax
                if it > 1 and ar < 1.0:
                    rho_own_v[:, :] = (1.0 - ar) * rho_prev_owned + ar * rho_own_v
            else:
                res_rho_loc = 0.0

            if n_owned > 0:
                rho_loc[:, :n_owned] = rho_own_v
                q_flow_loc[:, :n_owned] = qflow_own_v
                void_loc[:, :n_owned] = void_own_v

            _exchange_packed_fields(part, comm, (rho_loc, q_flow_loc, void_loc), tag=110)

            if use_tp_mixing and n_local_gap > 0:
                _update_two_phase_mixing_2d_kernel(
                    area_2d_loc,
                    dh_2d_loc,
                    part.local_gap_from,
                    part.local_gap_to,
                    p_loc,
                    m_loc,
                    q_flow_loc,
                    fluid.rho_f,
                    fluid.rho_g,
                    fluid.mu_f,
                    fluid.p_min,
                    fluid.dp,
                    config.gravity,
                    config.beus_theta_m,
                    closures.tp_mix_fn,
                    theta_mix_gap_loc,
                )
            if use_void_drift and n_local_gap > 0:
                vd_relax = (0.5 if it == 1 else 0.35) if is_transient else (1.0 if it == 1 else 0.4)
                _update_void_drift_2d_kernel(
                    area_2d_loc,
                    part.local_gap_from,
                    part.local_gap_to,
                    p_loc,
                    h_loc,
                    m_loc,
                    void_loc,
                    fluid.h_f,
                    fluid.h_g,
                    fluid.rho_f,
                    fluid.rho_g,
                    fluid.p_min,
                    fluid.dp,
                    config.void_drift_km,
                    vd_relax,
                    closures.vd_fn,
                    dh_eq_vd_gap_loc,
                )
        else:
            if n_owned > 0:
                sp_prop_fn(
                    p_own_v,
                    h_own_v,
                    rho_own_v,
                    t_owned,
                    visc_owned,
                    fluid.rho,
                    fluid.temp,
                    fluid.mu,
                    fluid.p_min,
                    fluid.dp,
                    fluid.h_min,
                    fluid.dh,
                )
                rho_loc[:, :n_owned] = rho_own_v
                res_rho_loc = (
                    float(
                        np.max(
                            np.abs(rho_own_v - rho_prev_owned)
                            / np.maximum(np.abs(rho_own_v), 1.0e-12)
                        )
                    )
                    if (is_transient and np.all(np.isfinite(rho_own_v)))
                    else (float("nan") if (is_transient and not np.all(np.isfinite(rho_own_v))) else 0.0)
                )
            else:
                res_rho_loc = 0.0
            part.exchange_channel_field_2d(comm, rho_loc, tag=111)

        if is_transient:
            if comm.allreduce_or_bool(
                (not math.isfinite(res_rho_loc))
                or (n_owned > 0 and not np.all(np.isfinite(t_owned)))
            ):
                res_p = float("nan")
                res_h = float("nan")
                res_rho = float("nan")
                break
            res_rho = comm.allreduce_max_float(res_rho_loc)

        # 2) Dynamic grid K and Momentum Predictor
        k_grid_eff_owned = _compute_k_grid_eff_owned(
            area_2d_owned,
            dh_2d_owned,
            k_grid_owned,
            m_own_v,
            visc_owned,
            closures.friction_fn,
            dyn_grids_owned,
            k_grid_eff_buf,
            use_local_parallel,
        )
        d_ax_owned, d_lat_loc, res_m_loc = mom_fn(
            n_owned,
            dz,
            area_2d_loc,
            dh_2d_loc,
            k_grid_eff_owned,
            beta_grid_add_loc,
            vane_force_loc,
            vane_swirl_loc,
            part.local_gap_from,
            part.local_gap_to,
            gap_w_2d_loc,
            gap_length_loc,
            gap_k_mult_loc,
            gap_beta_mult_loc,
            outlet_k_owned,
            outlet_blk_owned,
            part.local_ch_gap_ptr,
            part.local_ch_gap_indices,
            part.local_ch_gap_sign,
            p_loc,
            m_loc,
            w_loc,
            rho_loc,
            visc_owned,
            phi2_wall_owned,
            phi2_grid_owned,
            phi2_out_owned,
            theta_mix_gap_loc,
            closures.friction_fn,
            config.beta_mixing,
            config.k_lateral,
            config.f_turb_momentum,
            config.gravity,
            config.relax_axial_flow,
            config.relax_crossflow,
            use_vane_momentum,
            has_divfree_swirl,
            g_bulk_ref,
            inv_dt,
            m_old_owned,
            w_old_loc,
            is_transient,
        )
        res_m = comm.allreduce_max_float(float(res_m_loc))
        part.exchange_channel_field_2d(comm, m_loc, tag=112)

        # 3) Lower-plenum predictor (uniform_pressure)
        active_plenum = use_plenum_mode and (is_transient or it >= 2)
        if active_plenum:
            if not plenum_initialized:
                open_loc = inlet_blk_owned == 0
                if np.any(open_loc):
                    a_op = area_2d_owned[0, open_loc]
                    g0_op = m_loc[0, :n_owned][open_loc] / a_op
                    dp0_op = (
                        0.5
                        * inlet_k_owned[open_loc]
                        * g0_op
                        * np.abs(g0_op)
                        / np.maximum(rho_loc[0, :n_owned][open_loc], 1e-12)
                    )
                    num_l = float(np.sum(a_op * (p_loc[0, :n_owned][open_loc] + dp0_op)))
                    den_l = float(np.sum(a_op))
                else:
                    num_l = 0.0
                    den_l = 0.0
                red_pl = comm.allreduce_sum_array(np.array([num_l, den_l], dtype=np.float64))
                p_plenum = float(red_pl[0]) / max(float(red_pl[1]), 1e-30)
                plenum_initialized = True
            if n_owned > 0:
                m_own_cur = np.ascontiguousarray(m_loc[:, :n_owned], dtype=np.float64)
                p_own_cur = np.ascontiguousarray(p_loc[:, :n_owned], dtype=np.float64)
                rho_own_cur = np.ascontiguousarray(rho_loc[:, :n_owned], dtype=np.float64)
                max_r_in_loc = float(
                    _inlet_plenum_predictor_2d_kernel(
                        area_2d_owned[0, :],
                        inlet_k_owned,
                        inlet_blk_owned,
                        p_own_cur,
                        m_own_cur,
                        rho_own_cur,
                        d_ax_owned,
                        p_plenum,
                        config.relax_inlet_flow,
                        m_avg_open,
                        d_in_owned,
                    )
                )
                m_loc[0, :n_owned] = m_own_cur[0, :]
            else:
                max_r_in_loc = 0.0
            part.exchange_channel_field_1d(comm, m_loc[0, :], tag=113)
            res_plenum = comm.allreduce_max_float(max_r_in_loc) / p_scale
        else:
            d_in_owned.fill(0.0)
            res_plenum = 0.0

        # 4) Transient mass accumulation + compressibility stabilization
        if is_transient:
            in_polish_tol = (
                it >= 4
                and res_p < 5.0e-5
                and res_h < 5.0e-5
                and res_rho < 1.0e-5
                and (not use_plenum_mode or res_plenum < 5.0e-5)
            )
            disable_comp = (
                it >= 5
                and res_p < 1.0e-8
                and res_h < 1.0e-8
                and res_rho < 1.0e-8
                and (not use_plenum_mode or res_plenum < 1.0e-8)
            ) or (it >= max_iters - 3)
            use_comp = bool(config.transient_compressibility_stab and not disable_comp)
            pcg_tol = 1.0e-12 if (in_polish_tol or disable_comp) else 1.0e-7
            if n_owned > 0:
                mass_src_fn(
                    dz,
                    area_2d_owned,
                    np.ascontiguousarray(rho_loc[:, :n_owned], dtype=np.float64),
                    rho_old_owned,
                    np.ascontiguousarray(p_loc[:, :n_owned], dtype=np.float64),
                    np.ascontiguousarray(h_loc[:, :n_owned], dtype=np.float64),
                    np.ascontiguousarray(void_loc[:, :n_owned], dtype=np.float64),
                    fluid.rho,
                    fluid.h_f,
                    fluid.h_g,
                    fluid.rho_f,
                    fluid.rho_g,
                    fluid.p_min,
                    fluid.dp,
                    fluid.h_min,
                    fluid.dh,
                    inv_dt,
                    config.two_phase,
                    use_comp,
                    mass_accum_owned,
                    d_comp_owned,
                )
            active_d_comp = d_comp_owned if use_comp else _EMPTY_2D
            local_ok = True
            if n_owned > 0:
                local_ok = bool(
                    np.all(np.isfinite(p_loc[:, :n_owned]))
                    and np.all(np.isfinite(h_loc[:, :n_owned]))
                    and np.all(np.isfinite(m_loc[:, :n_owned]))
                    and np.all(np.isfinite(rho_loc[:, :n_owned]))
                    and np.all(np.isfinite(d_ax_owned))
                    and np.all(np.isfinite(mass_accum_owned))
                    and float(np.min(p_loc[:, :n_owned])) > 0.0
                    and float(np.max(p_loc[:, :n_owned])) < 1.0e10
                )
            if not comm.allreduce_and_bool(local_ok):
                res_p = float("nan")
                res_h = float("nan")
                break
        else:
            pcg_tol = (
                1e-12
                if (
                    it >= 8
                    and res_p < 5e-4
                    and res_h < 5e-4
                    and (not use_plenum_mode or res_plenum < 5e-4)
                )
                or it >= max_iters - 3
                else 1e-7
            )
            active_d_comp = _EMPTY_2D

        # 5) Distributed matrix-free 2-level PCG pressure correction
        p_prime_loc, p_plenum_prime, lin_ok = solve_pressure_correction_2level_mpi(
            dz,
            part,
            comm,
            m_loc,
            w_loc,
            d_ax_owned,
            d_lat_loc,
            active_plenum,
            d_in_owned,
            m_tot_target,
            owned_coarse_group,
            n_grp,
            c_from,
            c_to,
            local_gap_to_cgap,
            tol_rel=pcg_tol,
            max_iter=600,
            use_local_parallel=use_local_parallel,
            cancel_event=cancel_event,
            mass_accum_owned=mass_accum_owned if is_transient else None,
            d_comp_owned=active_d_comp if is_transient else None,
        )

        p_finite = comm.allreduce_and_bool(
            bool(math.isfinite(p_plenum_prime) and np.all(np.isfinite(p_prime_loc)))
        )
        if not p_finite:
            res_p = float("nan")
            res_h = float("nan")
            break

        if active_plenum:
            p_plenum += config.relax_pressure * p_plenum_prime

        max_dp_loc = float(
            _mpi_apply_pressure_correction_kernel(
                n_owned,
                dz,
                part.local_gap_from,
                part.local_gap_to,
                p_loc,
                m_loc,
                w_loc,
                d_ax_owned,
                d_lat_loc,
                p_prime_loc,
                config.relax_pressure,
                active_plenum,
                d_in_owned,
                inlet_blk_owned,
                p_plenum_prime,
            )
        )
        res_p = comm.allreduce_max_float(max_dp_loc) / p_scale
        _exchange_packed_fields(part, comm, (p_loc, m_loc), tag=114)

        # 6) Distributed implicit energy equation (plane-by-plane with halo exchange)
        res_h = _solve_energy_distributed(
            dz,
            part,
            comm,
            area_2d_loc,
            gap_w_2d_loc,
            gap_beta_mult_loc,
            beta_grid_add_loc,
            vane_force_loc,
            vane_swirl_loc,
            m_loc,
            w_loc,
            q_lin_owned,
            h_loc,
            rho_old_owned,
            h_old_owned,
            p_loc,
            p_old_owned,
            theta_mix_gap_loc,
            dh_eq_vd_gap_loc,
            config.beta_mixing,
            use_vane_thermal,
            inv_dt,
            is_transient,
            use_local_parallel,
            color_ptr,
            color_nodes,
        )

        fields_ok = comm.allreduce_and_bool(
            bool(
                math.isfinite(res_p)
                and math.isfinite(res_h)
                and (
                    n_owned == 0
                    or (
                        np.all(np.isfinite(p_loc[:, :n_owned]))
                        and np.all(np.isfinite(h_loc[:, :n_owned]))
                        and np.all(np.isfinite(m_loc[:, :n_owned]))
                    )
                )
            )
        )
        if not fields_ok:
            break

        # 7) Convergence check (global reductions)
        plenum_converged = (not use_plenum_mode) or (
            it >= (3 if is_transient else 4) and res_plenum < config.tol_pressure
        )
        if is_transient:
            if n_owned > 0:
                m_acc_l = float(np.sum(vol_owned * (rho_loc[1:, :n_owned] - rho_old_owned[1:, :]) * inv_dt))
                m_in_l = float(np.sum(m_loc[0, :n_owned]))
                m_out_l = float(np.sum(m_loc[-1, :n_owned]))
                u_acc_l = float(
                    np.sum(
                        vol_owned
                        * (
                            rho_loc[1:, :n_owned] * h_loc[1:, :n_owned]
                            - rho_old_owned[1:, :] * h_old_owned[1:, :]
                        )
                        * inv_dt
                    )
                )
                vp_l = float(np.sum(vol_owned * (p_loc[:-1, :n_owned] - p_old_owned[:-1, :]) * inv_dt))
                e_in_l = float(np.sum(m_loc[0, :n_owned] * h_loc[0, :n_owned]))
                e_out_l = float(np.sum(m_loc[-1, :n_owned] * h_loc[-1, :n_owned]))
                q_l = float(np.sum(q_lin_owned * dz[:, None]))
            else:
                m_acc_l = m_in_l = m_out_l = u_acc_l = vp_l = e_in_l = e_out_l = q_l = 0.0
            bal_g = comm.allreduce_sum_array(
                np.array([m_acc_l, m_in_l, m_out_l, u_acc_l, vp_l, e_in_l, e_out_l, q_l], dtype=np.float64)
            )
            mass_err = abs(bal_g[0] + bal_g[2] - bal_g[1]) / max(abs(bal_g[1]), 1.0e-30)
            energy_err = abs(bal_g[3] + (bal_g[6] - bal_g[5]) - bal_g[4] - bal_g[7]) / max(
                abs(bal_g[7]), abs(bal_g[5]), 1.0e-30
            )
            iter_converged = bool(
                it >= 3
                and res_p < config.tol_pressure
                and res_h < config.tol_enthalpy
                and res_rho < 1.0e-7
                and plenum_converged
                and mass_err < 1.0e-12
                and energy_err < 1.0e-11
            )
        else:
            iter_converged = bool(
                it >= 3
                and res_p < config.tol_pressure
                and res_h < config.tol_enthalpy
                and plenum_converged
            )

        if progress_callback is not None and comm.is_root:
            payload: dict[str, Any] = {
                "iteration": it,
                "max_outer_iter": max_iters,
                "res_pressure": float(res_p),
                "res_enthalpy": float(res_h),
                "res_momentum": float(res_m),
                "res_plenum": float(res_plenum),
                "use_plenum": bool(use_plenum_mode),
                "lin_ok": bool(lin_ok),
                "eff_solver": "pcg_2level_mpi",
                "mpi_ranks": comm.size,
                "elapsed_s": time.perf_counter() - t_solve_start,
                "converged": iter_converged,
                "n_unknowns": n_unknowns,
            }
            if is_transient:
                payload["res_rho"] = float(res_rho)
            progress_callback(payload)

        if iter_converged:
            converged = True
            break

    iter_elapsed_s = time.perf_counter() - t_iter_start

    # Handle non-finite transient failure cleanly
    all_main_finite = comm.allreduce_and_bool(
        bool(
            n_owned == 0
            or (
                np.all(np.isfinite(p_loc[:, :n_owned]))
                and np.all(np.isfinite(h_loc[:, :n_owned]))
                and np.all(np.isfinite(m_loc[:, :n_owned]))
                and np.all(np.isfinite(rho_loc[:, :n_owned]))
            )
        )
    )
    if is_transient and not converged and not all_main_finite:
        return {
            "iterations": float(n_iter),
            "res_pressure": float(res_p),
            "res_enthalpy": float(res_h),
            "res_momentum": float(res_m),
            "res_rho": float(res_rho),
            "res_plenum": float(res_plenum),
            "p_plenum_in": float("nan"),
            "used_direct_fallback": 0.0,
            "pyamg_fallback_count": 0.0,
            "converged": 0.0,
            "mass_balance_error": float("nan"),
            "fluid_energy_balance_error": float("nan"),
            "energy_balance_error": float("nan"),
            "f_delta_h": float("nan"),
            "f_q": float("nan"),
            "f_radial_max": float("nan"),
            "max_velocity": float("nan"),
            "delta_p_core": float("nan"),
            "k_loss_total_mean": float("nan"),
            "has_flow_reversal": 0.0,
            "has_superheat": 0.0,
            "mpi_ranks": float(comm.size),
            "mpi_edge_cut": float(part.edge_cut_global),
            "iterative_solve_time_s": float(iter_elapsed_s),
            "solve_time_s": float(time.perf_counter() - t_solve_start),
            "parallel_coupling_time_s": float(get_comm_stats(comm).delta(comm_stats_start).total_comm_s),
        }

    # Final property refresh + post-processing on owned channels
    p_own_f = np.ascontiguousarray(p_loc[:, :n_owned], dtype=np.float64)
    h_own_f = np.ascontiguousarray(h_loc[:, :n_owned], dtype=np.float64)
    m_own_f = np.ascontiguousarray(m_loc[:, :n_owned], dtype=np.float64)
    rho_own_f = np.ascontiguousarray(rho_loc[:, :n_owned], dtype=np.float64)
    qflow_own_f = np.ascontiguousarray(q_flow_loc[:, :n_owned], dtype=np.float64)
    void_own_f = np.ascontiguousarray(void_loc[:, :n_owned], dtype=np.float64)

    has_rev = False
    has_sup = False
    if is_transient:
        if n_owned > 0:
            has_rev_l, min_m_l, has_sup_l, max_dh_l = _check_transient_envelope_2d_kernel(
                m_own_f, p_own_f, h_own_f, fluid.h_g, fluid.p_min, fluid.dp, config.two_phase
            )
        else:
            has_rev_l, min_m_l, has_sup_l, max_dh_l = False, 0.0, False, 0.0
        has_rev = comm.allreduce_or_bool(bool(has_rev_l))
        has_sup = comm.allreduce_or_bool(bool(has_sup_l))
        min_m_g = comm.allreduce_min_float(float(min_m_l))
        max_dh_g = comm.allreduce_max_float(float(max_dh_l))
        if converged and (has_rev or has_sup):
            if has_rev:
                raise ValueError(f"Axial flow reversal detected (min m_dot = {min_m_g:.4e} kg/s).")
            raise ValueError(f"Superheated vapor detected (max h - h_g = {max_dh_g:.2f} J/kg).")

    chf_owned = np.full((n_z, n_owned), math.inf, dtype=np.float64)
    dnbr_owned = np.full((n_z, n_owned), math.inf, dtype=np.float64)
    f_chf_grid_owned = np.ones((n_z, n_owned), dtype=np.float64)
    ax_vel_owned = np.zeros((n_z + 1, n_owned), dtype=np.float64)
    dp_tot_owned = np.zeros((n_z + 1, n_owned), dtype=np.float64)
    dp_loc_owned = np.zeros((n_z, n_owned), dtype=np.float64)
    dp_fric_owned = np.zeros((n_z + 1, n_owned), dtype=np.float64)
    k_loc_owned = np.zeros((n_z, n_owned), dtype=np.float64)
    k_cum_owned = np.zeros((n_z + 1, n_owned), dtype=np.float64)
    k_grid_eff_out_owned = np.zeros((n_z, n_owned), dtype=np.float64)

    if n_owned > 0:
        if not is_transient:
            if config.two_phase:
                tp_prop_fn(
                    area_2d_owned,
                    dh_2d_owned,
                    heated_2d_owned,
                    p_own_f,
                    h_own_f,
                    m_own_f,
                    q_lin_owned,
                    rho_own_f,
                    t_owned,
                    visc_owned,
                    q_eq_owned,
                    qflow_own_f,
                    void_own_f,
                    phi2_wall_owned,
                    phi2_grid_owned,
                    phi2_out_owned,
                    fluid.rho,
                    fluid.temp,
                    fluid.mu,
                    fluid.k,
                    fluid.cp,
                    fluid.t_sat,
                    fluid.h_f,
                    fluid.h_g,
                    fluid.rho_f,
                    fluid.rho_g,
                    fluid.mu_f,
                    fluid.mu_g,
                    fluid.sigma,
                    fluid.p_min,
                    fluid.dp,
                    fluid.h_min,
                    fluid.dh,
                    config.gravity,
                    closures.void_fn,
                    closures.subcool_fn,
                    closures.phi2_fn,
                )
            else:
                sp_prop_fn(
                    p_own_f,
                    h_own_f,
                    rho_own_f,
                    t_owned,
                    visc_owned,
                    fluid.rho,
                    fluid.temp,
                    fluid.mu,
                    fluid.p_min,
                    fluid.dp,
                    fluid.h_min,
                    fluid.dh,
                )

        if config.two_phase:
            dnbr_fn = _compute_dnbr_2d_kernel_parallel if use_local_parallel else _compute_dnbr_2d_kernel
            dnbr_fn(
                dz,
                area_2d_owned,
                dh_2d_owned,
                wetted_2d_owned,
                heated_2d_owned,
                k_grid_owned,
                p_own_f,
                h_own_f,
                m_own_f,
                q_eq_owned,
                q_lin_owned,
                grid_tdc_owned,
                f_chf_ov_owned,
                fluid.h_f,
                fluid.h_g,
                fluid.p_min,
                fluid.dp,
                closures.chf_fn,
                config.epri_cold_wall,
                config.epri_grid_factor,
                chf_owned,
                dnbr_owned,
                f_chf_grid_owned,
            )
        else:
            _compute_f_chf_grid_2d_kernel(
                area_2d_owned, m_own_f, grid_tdc_owned, f_chf_ov_owned, f_chf_grid_owned
            )

        k_grid_eff_final = _compute_k_grid_eff_owned(
            area_2d_owned,
            dh_2d_owned,
            k_grid_owned,
            m_own_f,
            visc_owned,
            closures.friction_fn,
            dyn_grids_owned,
            k_grid_eff_buf,
            use_local_parallel,
        )
        diag_fn = (
            _compute_hydraulic_diagnostics_2d_kernel_parallel
            if use_local_parallel
            else _compute_hydraulic_diagnostics_2d_kernel
        )
        diag_fn(
            dz,
            area_2d_owned,
            dh_2d_owned,
            k_grid_eff_final,
            inlet_k_owned,
            inlet_blk_owned,
            outlet_k_owned,
            outlet_blk_owned,
            p_own_f,
            m_own_f,
            rho_own_f,
            visc_owned,
            phi2_wall_owned,
            phi2_grid_owned,
            phi2_out_owned,
            closures.friction_fn,
            ax_vel_owned,
            dp_tot_owned,
            dp_loc_owned,
            dp_fric_owned,
            k_loc_owned,
            k_cum_owned,
            k_grid_eff_out_owned,
        )

    # Synchronize full global SubchannelState across ranks via allgather on owned slices
    state.pressure[:, :] = part.allgather_channel_field_2d(comm, p_own_f)
    state.enthalpy[:, :] = part.allgather_channel_field_2d(comm, h_own_f)
    state.mass_flow[:, :] = part.allgather_channel_field_2d(comm, m_own_f)
    state.density[:, :] = part.allgather_channel_field_2d(comm, rho_own_f)
    state.temperature[:, :] = part.allgather_channel_field_2d(comm, t_owned)
    state.quality_eq[:, :] = part.allgather_channel_field_2d(comm, q_eq_owned)
    state.quality_flow[:, :] = part.allgather_channel_field_2d(comm, qflow_own_f)
    state.void_fraction[:, :] = part.allgather_channel_field_2d(comm, void_own_f)
    state.cross_flow[:, :] = part.allgather_gap_field_2d(comm, w_loc)
    state.chf[:, :] = part.allgather_channel_field_2d(comm, chf_owned)
    state.dnbr[:, :] = part.allgather_channel_field_2d(comm, dnbr_owned)
    state.f_chf_grid[:, :] = part.allgather_channel_field_2d(comm, f_chf_grid_owned)
    state.axial_velocity[:, :] = part.allgather_channel_field_2d(comm, ax_vel_owned)
    state.pressure_drop_total[:, :] = part.allgather_channel_field_2d(comm, dp_tot_owned)
    state.pressure_drop_local[:, :] = part.allgather_channel_field_2d(comm, dp_loc_owned)
    state.pressure_drop_friction[:, :] = part.allgather_channel_field_2d(comm, dp_fric_owned)
    state.loss_coeff_local[:, :] = part.allgather_channel_field_2d(comm, k_loc_owned)
    state.loss_coeff_cum[:, :] = part.allgather_channel_field_2d(comm, k_cum_owned)
    state.k_grid_eff[:, :] = part.allgather_channel_field_2d(comm, k_grid_eff_out_owned)

    _compute_hot_channel_factors_2d_kernel(
        dz,
        heated_2d_glob,
        state.enthalpy,
        state.mass_flow,
        state.linear_power,
        state.f_delta_h,
        state.f_q,
        state.f_radial,
    )

    metrics: dict[str, float] = {
        "iterations": float(n_iter),
        "res_pressure": float(res_p),
        "res_enthalpy": float(res_h),
        "res_momentum": float(res_m),
        "res_plenum": float(res_plenum),
        "p_plenum_in": float(
            np.mean(state.pressure[0, open_inlet_mask] + state.pressure_drop_total[0, open_inlet_mask])
        ),
        "used_direct_fallback": 0.0,
        "pyamg_fallback_count": 0.0,
        "converged": 1.0 if converged else 0.0,
        "f_delta_h": float(np.max(state.f_delta_h[-1, :])),
        "f_q": float(np.max(state.f_q)),
        "f_radial_max": float(np.max(state.f_radial)),
        "max_velocity": float(np.max(state.axial_velocity)),
        "delta_p_core": float(np.mean(state.pressure_drop_total[-1, :])),
        "k_loss_total_mean": float(np.mean(state.loss_coeff_cum[-1, :])),
        "mpi_ranks": float(comm.size),
        "mpi_edge_cut": float(part.edge_cut_global),
        "iterative_solve_time_s": float(iter_elapsed_s),
        "solve_time_s": float(time.perf_counter() - t_solve_start),
        "parallel_coupling_time_s": float(get_comm_stats(comm).delta(comm_stats_start).total_comm_s),
    }
    if is_transient:
        metrics["res_rho"] = float(res_rho)
        metrics["mass_balance_error"] = float(mass_err)
        metrics["fluid_energy_balance_error"] = float(energy_err)
        metrics["energy_balance_error"] = float(energy_err)
        metrics["has_flow_reversal"] = 1.0 if has_rev else 0.0
        metrics["has_superheat"] = 1.0 if has_sup else 0.0
    if config.two_phase:
        metrics["max_void"] = float(np.max(state.void_fraction))
        metrics["min_dnbr"] = float(np.min(state.dnbr))
    return metrics


def solve_steady_state_mpi(
    geom: SubchannelGeometry,
    state: SubchannelState,
    fluid: FluidTable2D,
    config: SolverConfig,
    comm: ParallelCommunicator,
    *,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
    partition: SubdomainPartition | None = None,
) -> dict[str, float]:
    """Solve steady-state SIMPLE distributed across `comm.size` MPI ranks."""
    with local_thread_context(
        config.num_threads,
        threading_layer=config.threading_layer,
        guard_blas=config.guard_blas_threads,
    ):
        return _solve_simple_mpi_core(
            geom,
            state,
            fluid,
            config,
            comm,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
            partition=partition,
        )


def solve_transient_step_mpi(
    geom: SubchannelGeometry,
    state: SubchannelState,
    state_old: SubchannelState,
    fluid: FluidTable2D,
    config: SolverConfig,
    dt: float,
    comm: ParallelCommunicator,
    *,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
    partition: SubdomainPartition | None = None,
) -> dict[str, float]:
    """Solve one Backward Euler transient step distributed across `comm.size` MPI ranks."""
    with local_thread_context(
        config.num_threads,
        threading_layer=config.threading_layer,
        guard_blas=config.guard_blas_threads,
    ):
        return _solve_simple_mpi_core(
            geom,
            state,
            fluid,
            config,
            comm,
            state_old=state_old,
            dt=dt,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
            partition=partition,
        )
