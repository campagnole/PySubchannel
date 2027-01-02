"""Dedicated Numba backend for 2D axially deformed geometry (Wave 5, v0.5.0).

Keeps the 1D kernels in `backends/numba_cpu.py` 100% untouched (guaranteeing strict zero
regression relative to v0.4.0). When `geom.has_axial_deformation` is `True`,
`NumbaCPUBackend` dispatches to `solve_steady_state_deformed` and
`solve_transient_step_deformed`, where `area_2d(n_z, n_ch)`, `dh_2d(n_z, n_ch)`,
`wetted_perim_2d(n_z, n_ch)`, `heated_perim_2d(n_z, n_ch)`, and
`gap_width_2d(n_z, n_gap)` vary axially per control volume.

SI formulations (Section 12.2 of `docs/PHYSICS_SPEC.md`):
  - Inlet momentum flux uses `A_in = A_{n-1,i}` (telescopic).
  - Pressure force uses `A_bar = 0.5 * (A_in + A_{n,i})` (2nd-order Bernoulli).
  - Transient accumulation volume uses `V_{n,i} = A_{n,i} * dz_n`.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from numba import njit, prange

from pysubchannel.backends.base import (
    SimulationCancelledError,
    SolverConfig,
    resolve_dynamic_grid_kernels,
    resolve_solver_closures,
)
from pysubchannel.backends.linear_solvers import (
    build_coarse_topology,
    build_graph_coloring_kernel,
    solve_pressure_correction_2level,
    solve_pressure_correction_direct,
    solve_pressure_correction_pcg_ssor_kernel,
    solve_pressure_correction_pcg_ssor_transient_kernel,
    solve_pressure_correction_pyamg,
)
from pysubchannel.backends.parallel import local_thread_context
from pysubchannel.closures.chf._base import CHFKernel
from pysubchannel.closures.chf.w3 import w3_spacer_factor_tong
from pysubchannel.closures.friction._base import FrictionKernel
from pysubchannel.closures.mixing._base import TwoPhaseMixingKernel, VoidDriftKernel
from pysubchannel.closures.spacer_grids._base import SpacerGridLossKernel
from pysubchannel.closures.two_phase._base import (
    SubcooledBoilingKernel,
    TwoPhaseFrictionKernel,
    VoidFractionKernel,
)
from pysubchannel.core.geometry import SubchannelGeometry
from pysubchannel.core.properties import interp_1d
from pysubchannel.core.properties import interp_bilinear as _interp_bilinear
from pysubchannel.core.state import FluidTable2D, SubchannelState


@njit(cache=True)
def _accumulate_dynamic_grid_k_2d_kernel(
    area_2d: np.ndarray,
    dh_2d: np.ndarray,
    mass_flow: np.ndarray,
    viscosity: np.ndarray,
    friction_fn: FrictionKernel,
    grid_params: np.ndarray,
    grid_kernel: SpacerGridLossKernel,
    k_grid_eff: np.ndarray,
) -> None:
    """Add Re-dependent spacer-grid excess loss Delta K(Re) into `k_grid_eff` for 2D deformed meshes."""
    n_z, n_ch = k_grid_eff.shape
    for n in range(n_z):
        for i in range(n_ch):
            cell_frac = grid_params[n, i, 0]
            if cell_frac <= 0.0:
                continue
            m_mid = 0.5 * (mass_flow[n, i] + mass_flow[n + 1, i])
            mu_mid = 0.5 * (viscosity[n, i] + viscosity[n + 1, i])
            dhi = dh_2d[n, i]
            re = abs(m_mid) * dhi / max(area_2d[n, i] * mu_mid, 1e-12)
            f_darcy = friction_fn(re)
            k_grid_eff[n, i] += grid_kernel(
                re,
                f_darcy,
                dhi,
                cell_frac,
                grid_params[n, i, 1],
                grid_params[n, i, 2],
                grid_params[n, i, 3],
                grid_params[n, i, 4],
                grid_params[n, i, 5],
                grid_params[n, i, 6],
                grid_params[n, i, 7],
                grid_params[n, i, 8],
                grid_params[n, i, 9],
            )


@njit(cache=True, parallel=True)
def _accumulate_dynamic_grid_k_2d_kernel_parallel(
    area_2d: np.ndarray,
    dh_2d: np.ndarray,
    mass_flow: np.ndarray,
    viscosity: np.ndarray,
    friction_fn: FrictionKernel,
    grid_params: np.ndarray,
    grid_kernel: SpacerGridLossKernel,
    k_grid_eff: np.ndarray,
) -> None:
    """Parallel (prange over N_ch) Re-dependent spacer-grid excess loss for 2D deformed meshes."""
    n_z, n_ch = k_grid_eff.shape
    for i in prange(n_ch):
        for n in range(n_z):
            cell_frac = grid_params[n, i, 0]
            if cell_frac <= 0.0:
                continue
            m_mid = 0.5 * (mass_flow[n, i] + mass_flow[n + 1, i])
            mu_mid = 0.5 * (viscosity[n, i] + viscosity[n + 1, i])
            dhi = dh_2d[n, i]
            re = abs(m_mid) * dhi / max(area_2d[n, i] * mu_mid, 1e-12)
            f_darcy = friction_fn(re)
            k_grid_eff[n, i] += grid_kernel(
                re,
                f_darcy,
                dhi,
                cell_frac,
                grid_params[n, i, 1],
                grid_params[n, i, 2],
                grid_params[n, i, 3],
                grid_params[n, i, 4],
                grid_params[n, i, 5],
                grid_params[n, i, 6],
                grid_params[n, i, 7],
                grid_params[n, i, 8],
                grid_params[n, i, 9],
            )


@njit(cache=True)
def _update_properties_2d_kernel(
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    density: np.ndarray,
    temperature: np.ndarray,
    viscosity: np.ndarray,
    rho_tab: np.ndarray,
    t_tab: np.ndarray,
    mu_tab: np.ndarray,
    p_min: float,
    dp: float,
    h_min: float,
    dh: float,
) -> None:
    n_planes, n_ch = pressure.shape
    for n in range(n_planes):
        for i in range(n_ch):
            p = pressure[n, i]
            h = enthalpy[n, i]
            density[n, i] = _interp_bilinear(rho_tab, p, h, p_min, dp, h_min, dh)
            temperature[n, i] = _interp_bilinear(t_tab, p, h, p_min, dp, h_min, dh)
            viscosity[n, i] = _interp_bilinear(mu_tab, p, h, p_min, dp, h_min, dh)


@njit(cache=True, parallel=True)
def _update_properties_2d_kernel_parallel(
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    density: np.ndarray,
    temperature: np.ndarray,
    viscosity: np.ndarray,
    rho_tab: np.ndarray,
    t_tab: np.ndarray,
    mu_tab: np.ndarray,
    p_min: float,
    dp: float,
    h_min: float,
    dh: float,
) -> None:
    n_planes, n_ch = pressure.shape
    for i in prange(n_ch):
        for n in range(n_planes):
            p = pressure[n, i]
            h = enthalpy[n, i]
            density[n, i] = _interp_bilinear(rho_tab, p, h, p_min, dp, h_min, dh)
            temperature[n, i] = _interp_bilinear(t_tab, p, h, p_min, dp, h_min, dh)
            viscosity[n, i] = _interp_bilinear(mu_tab, p, h, p_min, dp, h_min, dh)


@njit(cache=True)
def _update_two_phase_properties_2d_kernel(
    area_2d: np.ndarray,
    dh_2d: np.ndarray,
    heated_perim_2d: np.ndarray,
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    mass_flow: np.ndarray,
    linear_power: np.ndarray,
    density: np.ndarray,
    temperature: np.ndarray,
    viscosity: np.ndarray,
    quality_eq: np.ndarray,
    quality_flow: np.ndarray,
    void_fraction: np.ndarray,
    phi2_wall: np.ndarray,
    phi2_grid: np.ndarray,
    phi2_out: np.ndarray,
    rho_tab: np.ndarray,
    t_tab: np.ndarray,
    mu_tab: np.ndarray,
    k_tab: np.ndarray,
    cp_tab: np.ndarray,
    t_sat_tab: np.ndarray,
    h_f_tab: np.ndarray,
    h_g_tab: np.ndarray,
    rho_f_tab: np.ndarray,
    rho_g_tab: np.ndarray,
    mu_f_tab: np.ndarray,
    mu_g_tab: np.ndarray,
    sigma_tab: np.ndarray,
    p_min: float,
    dp: float,
    h_min: float,
    dh_tab: float,
    gravity: float,
    void_fn: VoidFractionKernel,
    subcool_fn: SubcooledBoilingKernel,
    phi2_fn: TwoPhaseFrictionKernel,
) -> None:
    n_planes, n_ch = pressure.shape
    n_z = n_planes - 1

    for n in range(n_planes):
        cell_idx = n - 1 if n > 0 else 0
        for i in range(n_ch):
            p = pressure[n, i]
            h = enthalpy[n, i]

            rho_l = _interp_bilinear(rho_tab, p, h, p_min, dp, h_min, dh_tab)
            t_l = _interp_bilinear(t_tab, p, h, p_min, dp, h_min, dh_tab)
            mu_l = _interp_bilinear(mu_tab, p, h, p_min, dp, h_min, dh_tab)
            k_l = _interp_bilinear(k_tab, p, h, p_min, dp, h_min, dh_tab)
            cp_l = _interp_bilinear(cp_tab, p, h, p_min, dp, h_min, dh_tab)

            t_sat = interp_1d(t_sat_tab, p, p_min, dp)
            h_f = interp_1d(h_f_tab, p, p_min, dp)
            h_g = interp_1d(h_g_tab, p, p_min, dp)
            rho_f = interp_1d(rho_f_tab, p, p_min, dp)
            rho_g = interp_1d(rho_g_tab, p, p_min, dp)
            mu_f = interp_1d(mu_f_tab, p, p_min, dp)
            mu_g = interp_1d(mu_g_tab, p, p_min, dp)
            sigma = interp_1d(sigma_tab, p, p_min, dp)

            h_fg = max(h_g - h_f, 1.0)
            x_eq = (h - h_f) / h_fg
            quality_eq[n, i] = x_eq

            ph_i = heated_perim_2d[cell_idx, i]
            q_flux = linear_power[cell_idx, i] / ph_i if ph_i > 1e-12 else 0.0
            a_i = area_2d[cell_idx, i]
            dh_i = dh_2d[cell_idx, i]
            g_flux = abs(mass_flow[n, i]) / a_i

            x_true = subcool_fn(
                x_eq, q_flux, g_flux, p, dh_i, rho_f, cp_l, mu_f, k_l, h_fg
            )
            quality_flow[n, i] = x_true

            if x_true > 0.0:
                alpha = void_fn(
                    x_true, g_flux, p, dh_i, rho_f, rho_g, mu_f, mu_g, sigma, gravity
                )

                rho_liq_eff = rho_f if x_eq >= 0.0 else rho_l
                density[n, i] = (1.0 - alpha) * rho_liq_eff + alpha * rho_g
                temperature[n, i] = t_sat if x_eq >= 0.0 else t_l
                viscosity[n, i] = mu_f if x_eq >= 0.0 else mu_l
                void_fraction[n, i] = alpha
            else:
                density[n, i] = rho_l
                temperature[n, i] = t_l
                viscosity[n, i] = mu_l
                void_fraction[n, i] = 0.0

    for i in range(n_ch):
        x_exit = quality_flow[n_z, i]
        if x_exit > 0.0:
            p_exit = pressure[n_z, i]
            rho_f = interp_1d(rho_f_tab, p_exit, p_min, dp)
            rho_g = interp_1d(rho_g_tab, p_exit, p_min, dp)
            phi2_out[i] = 1.0 + x_exit * (rho_f / rho_g - 1.0)
        else:
            phi2_out[i] = 1.0

    for n in range(n_z):
        for i in range(n_ch):
            x_mid = 0.5 * (quality_flow[n, i] + quality_flow[n + 1, i])
            if x_mid > 0.0:
                p_mid = 0.5 * (pressure[n, i] + pressure[n + 1, i])
                g_mid = 0.5 * (abs(mass_flow[n, i]) + abs(mass_flow[n + 1, i])) / area_2d[n, i]
                rho_f = interp_1d(rho_f_tab, p_mid, p_min, dp)
                rho_g = interp_1d(rho_g_tab, p_mid, p_min, dp)
                mu_f = interp_1d(mu_f_tab, p_mid, p_min, dp)
                mu_g = interp_1d(mu_g_tab, p_mid, p_min, dp)

                phi2_wall[n, i] = phi2_fn(
                    x_mid, g_mid, dh_2d[n, i], rho_f, rho_g, mu_f, mu_g
                )
                phi2_grid[n, i] = 1.0 + x_mid * (rho_f / rho_g - 1.0)
            else:
                phi2_wall[n, i] = 1.0
                phi2_grid[n, i] = 1.0


@njit(cache=True, parallel=True)
def _update_two_phase_properties_2d_kernel_parallel(
    area_2d: np.ndarray,
    dh_2d: np.ndarray,
    heated_perim_2d: np.ndarray,
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    mass_flow: np.ndarray,
    linear_power: np.ndarray,
    density: np.ndarray,
    temperature: np.ndarray,
    viscosity: np.ndarray,
    quality_eq: np.ndarray,
    quality_flow: np.ndarray,
    void_fraction: np.ndarray,
    phi2_wall: np.ndarray,
    phi2_grid: np.ndarray,
    phi2_out: np.ndarray,
    rho_tab: np.ndarray,
    t_tab: np.ndarray,
    mu_tab: np.ndarray,
    k_tab: np.ndarray,
    cp_tab: np.ndarray,
    t_sat_tab: np.ndarray,
    h_f_tab: np.ndarray,
    h_g_tab: np.ndarray,
    rho_f_tab: np.ndarray,
    rho_g_tab: np.ndarray,
    mu_f_tab: np.ndarray,
    mu_g_tab: np.ndarray,
    sigma_tab: np.ndarray,
    p_min: float,
    dp: float,
    h_min: float,
    dh_tab: float,
    gravity: float,
    void_fn: VoidFractionKernel,
    subcool_fn: SubcooledBoilingKernel,
    phi2_fn: TwoPhaseFrictionKernel,
) -> None:
    """Parallel (prange over N_ch) two-phase property update for 2D deformed meshes."""
    n_planes, n_ch = pressure.shape
    n_z = n_planes - 1

    for i in prange(n_ch):
        for n in range(n_planes):
            cell_idx = n - 1 if n > 0 else 0
            p = pressure[n, i]
            h = enthalpy[n, i]

            rho_l = _interp_bilinear(rho_tab, p, h, p_min, dp, h_min, dh_tab)
            t_l = _interp_bilinear(t_tab, p, h, p_min, dp, h_min, dh_tab)
            mu_l = _interp_bilinear(mu_tab, p, h, p_min, dp, h_min, dh_tab)
            k_l = _interp_bilinear(k_tab, p, h, p_min, dp, h_min, dh_tab)
            cp_l = _interp_bilinear(cp_tab, p, h, p_min, dp, h_min, dh_tab)

            t_sat = interp_1d(t_sat_tab, p, p_min, dp)
            h_f = interp_1d(h_f_tab, p, p_min, dp)
            h_g = interp_1d(h_g_tab, p, p_min, dp)
            rho_f = interp_1d(rho_f_tab, p, p_min, dp)
            rho_g = interp_1d(rho_g_tab, p, p_min, dp)
            mu_f = interp_1d(mu_f_tab, p, p_min, dp)
            mu_g = interp_1d(mu_g_tab, p, p_min, dp)
            sigma = interp_1d(sigma_tab, p, p_min, dp)

            h_fg = max(h_g - h_f, 1.0)
            x_eq = (h - h_f) / h_fg
            quality_eq[n, i] = x_eq

            ph_i = heated_perim_2d[cell_idx, i]
            q_flux = linear_power[cell_idx, i] / ph_i if ph_i > 1e-12 else 0.0
            a_i = area_2d[cell_idx, i]
            dh_i = dh_2d[cell_idx, i]
            g_flux = abs(mass_flow[n, i]) / a_i

            x_true = subcool_fn(
                x_eq, q_flux, g_flux, p, dh_i, rho_f, cp_l, mu_f, k_l, h_fg
            )
            quality_flow[n, i] = x_true

            if x_true > 0.0:
                alpha = void_fn(
                    x_true, g_flux, p, dh_i, rho_f, rho_g, mu_f, mu_g, sigma, gravity
                )

                rho_liq_eff = rho_f if x_eq >= 0.0 else rho_l
                density[n, i] = (1.0 - alpha) * rho_liq_eff + alpha * rho_g
                temperature[n, i] = t_sat if x_eq >= 0.0 else t_l
                viscosity[n, i] = mu_f if x_eq >= 0.0 else mu_l
                void_fraction[n, i] = alpha
            else:
                density[n, i] = rho_l
                temperature[n, i] = t_l
                viscosity[n, i] = mu_l
                void_fraction[n, i] = 0.0

        x_exit = quality_flow[n_z, i]
        if x_exit > 0.0:
            p_exit = pressure[n_z, i]
            rho_f = interp_1d(rho_f_tab, p_exit, p_min, dp)
            rho_g = interp_1d(rho_g_tab, p_exit, p_min, dp)
            phi2_out[i] = 1.0 + x_exit * (rho_f / rho_g - 1.0)
        else:
            phi2_out[i] = 1.0

        for n in range(n_z):
            x_mid = 0.5 * (quality_flow[n, i] + quality_flow[n + 1, i])
            if x_mid > 0.0:
                p_mid = 0.5 * (pressure[n, i] + pressure[n + 1, i])
                g_mid = 0.5 * (abs(mass_flow[n, i]) + abs(mass_flow[n + 1, i])) / area_2d[n, i]
                rho_f = interp_1d(rho_f_tab, p_mid, p_min, dp)
                rho_g = interp_1d(rho_g_tab, p_mid, p_min, dp)
                mu_f = interp_1d(mu_f_tab, p_mid, p_min, dp)
                mu_g = interp_1d(mu_g_tab, p_mid, p_min, dp)

                phi2_wall[n, i] = phi2_fn(
                    x_mid, g_mid, dh_2d[n, i], rho_f, rho_g, mu_f, mu_g
                )
                phi2_grid[n, i] = 1.0 + x_mid * (rho_f / rho_g - 1.0)
            else:
                phi2_wall[n, i] = 1.0
                phi2_grid[n, i] = 1.0


@njit(cache=True)
def _update_two_phase_mixing_2d_kernel(
    area_2d: np.ndarray,
    dh_2d: np.ndarray,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    pressure: np.ndarray,
    mass_flow: np.ndarray,
    quality_flow: np.ndarray,
    rho_f_tab: np.ndarray,
    rho_g_tab: np.ndarray,
    mu_f_tab: np.ndarray,
    p_min: float,
    dp: float,
    gravity: float,
    theta_m: float,
    tp_mix_fn: TwoPhaseMixingKernel,
    theta_mix_gap: np.ndarray,
) -> None:
    n_z = theta_mix_gap.shape[0]
    n_gap = gap_from.shape[0]
    for n in range(n_z):
        for g in range(n_gap):
            ii = gap_from[g]
            jj = gap_to[g]
            x_gap = 0.25 * (
                quality_flow[n, ii]
                + quality_flow[n + 1, ii]
                + quality_flow[n, jj]
                + quality_flow[n + 1, jj]
            )
            if x_gap <= 0.0:
                theta_mix_gap[n, g] = 1.0
            else:
                p_gap = 0.25 * (
                    pressure[n, ii]
                    + pressure[n + 1, ii]
                    + pressure[n, jj]
                    + pressure[n + 1, jj]
                )
                g_gap = 0.25 * (
                    (abs(mass_flow[n, ii]) + abs(mass_flow[n + 1, ii])) / area_2d[n, ii]
                    + (abs(mass_flow[n, jj]) + abs(mass_flow[n + 1, jj])) / area_2d[n, jj]
                )
                dh_gap = 0.5 * (dh_2d[n, ii] + dh_2d[n, jj])
                rho_f = interp_1d(rho_f_tab, p_gap, p_min, dp)
                rho_g = interp_1d(rho_g_tab, p_gap, p_min, dp)
                mu_f = interp_1d(mu_f_tab, p_gap, p_min, dp)
                theta_mix_gap[n, g] = tp_mix_fn(
                    x_gap, g_gap, dh_gap, rho_f, rho_g, mu_f, gravity, theta_m
                )


@njit(cache=True)
def _update_void_drift_2d_kernel(
    area_2d: np.ndarray,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    mass_flow: np.ndarray,
    void_fraction: np.ndarray,
    h_f_tab: np.ndarray,
    h_g_tab: np.ndarray,
    rho_f_tab: np.ndarray,
    rho_g_tab: np.ndarray,
    p_min: float,
    dp: float,
    k_m: float,
    relax: float,
    vd_fn: VoidDriftKernel,
    dh_eq_vd_gap: np.ndarray,
) -> None:
    n_z = dh_eq_vd_gap.shape[0]
    n_gap = gap_from.shape[0]
    for n in range(n_z):
        for g in range(n_gap):
            ii = gap_from[g]
            jj = gap_to[g]
            alpha_i = 0.5 * (void_fraction[n, ii] + void_fraction[n + 1, ii])
            alpha_j = 0.5 * (void_fraction[n, jj] + void_fraction[n + 1, jj])
            if alpha_i <= 0.0 and alpha_j <= 0.0:
                dh_new = 0.0
            else:
                g_i = 0.5 * (mass_flow[n, ii] + mass_flow[n + 1, ii]) / area_2d[n, ii]
                g_j = 0.5 * (mass_flow[n, jj] + mass_flow[n + 1, jj]) / area_2d[n, jj]
                h_i = 0.5 * (enthalpy[n, ii] + enthalpy[n + 1, ii])
                h_j = 0.5 * (enthalpy[n, jj] + enthalpy[n + 1, jj])
                p_gap = 0.25 * (
                    pressure[n, ii]
                    + pressure[n + 1, ii]
                    + pressure[n, jj]
                    + pressure[n + 1, jj]
                )
                h_f = interp_1d(h_f_tab, p_gap, p_min, dp)
                h_g = interp_1d(h_g_tab, p_gap, p_min, dp)
                rho_f = interp_1d(rho_f_tab, p_gap, p_min, dp)
                rho_g = interp_1d(rho_g_tab, p_gap, p_min, dp)
                h_fg = max(h_g - h_f, 1.0)
                dh_new = vd_fn(
                    alpha_i, alpha_j, g_i, g_j, h_i, h_j, rho_f, rho_g, h_fg, k_m
                )
            dh_eq_vd_gap[n, g] = (1.0 - relax) * dh_eq_vd_gap[n, g] + relax * dh_new


@njit(cache=True)
def _compute_dnbr_2d_kernel(
    dz: np.ndarray,
    area_2d: np.ndarray,
    dh_2d: np.ndarray,
    wetted_perim_2d: np.ndarray,
    heated_perim_2d: np.ndarray,
    k_grid: np.ndarray,
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    mass_flow: np.ndarray,
    quality_eq: np.ndarray,
    linear_power: np.ndarray,
    grid_tdc_eff: np.ndarray,
    f_chf_grid_override: np.ndarray,
    h_f_tab: np.ndarray,
    h_g_tab: np.ndarray,
    p_min: float,
    dp: float,
    chf_fn: CHFKernel,
    epri_cold_wall: bool,
    epri_grid_factor: bool,
    chf_out: np.ndarray,
    dnbr_out: np.ndarray,
    f_chf_grid_out: np.ndarray,
) -> None:
    n_z = dz.shape[0]
    n_ch = area_2d.shape[1]
    for i in range(n_ch):
        h_in = enthalpy[0, i]
        cum_q = 0.0
        z_heated = 0.0
        k_upstream = 1.0
        for n in range(n_z):
            dzn = dz[n]
            ph_i = heated_perim_2d[n, i]
            pw_i = wetted_perim_2d[n, i]
            is_cw = epri_cold_wall and (pw_i > ph_i + 1e-9)
            q_flux = linear_power[n, i] / ph_i if ph_i > 1e-12 else 0.0
            p_mid = 0.5 * (pressure[n, i] + pressure[n + 1, i])
            g_mid = 0.5 * (abs(mass_flow[n, i]) + abs(mass_flow[n + 1, i])) / area_2d[n, i]
            x_mid = 0.5 * (quality_eq[n, i] + quality_eq[n + 1, i])
            h_f = interp_1d(h_f_tab, p_mid, p_min, dp)
            h_g = interp_1d(h_g_tab, p_mid, p_min, dp)
            x_in = (h_in - h_f) / max(h_g - h_f, 1.0)

            if k_grid[n, i] > 0.0:
                k_upstream = k_grid[n, i]

            if q_flux > 1e-6:
                z_mid_h = z_heated + 0.5 * dzn
                q_int_mid = cum_q + 0.5 * q_flux * dzn
                y_axial = (q_int_mid / max(z_mid_h, 1e-12)) / q_flux
                cum_q += q_flux * dzn
                z_heated += dzn
            else:
                y_axial = 1.0

            q_chf, f_s = chf_fn(
                p_mid,
                g_mid,
                x_mid,
                x_in,
                dh_2d[n, i],
                h_f,
                h_in,
                q_flux,
                is_cw,
                y_axial,
                k_upstream,
                epri_grid_factor,
                grid_tdc_eff[n, i],
                f_chf_grid_override[n, i],
            )
            f_chf_grid_out[n, i] = f_s
            chf_out[n, i] = q_chf
            dnbr_out[n, i] = q_chf / q_flux if q_flux > 1.0 else 1.0e9


@njit(cache=True, parallel=True)
def _compute_dnbr_2d_kernel_parallel(
    dz: np.ndarray,
    area_2d: np.ndarray,
    dh_2d: np.ndarray,
    wetted_perim_2d: np.ndarray,
    heated_perim_2d: np.ndarray,
    k_grid: np.ndarray,
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    mass_flow: np.ndarray,
    quality_eq: np.ndarray,
    linear_power: np.ndarray,
    grid_tdc_eff: np.ndarray,
    f_chf_grid_override: np.ndarray,
    h_f_tab: np.ndarray,
    h_g_tab: np.ndarray,
    p_min: float,
    dp: float,
    chf_fn: CHFKernel,
    epri_cold_wall: bool,
    epri_grid_factor: bool,
    chf_out: np.ndarray,
    dnbr_out: np.ndarray,
    f_chf_grid_out: np.ndarray,
) -> None:
    n_z = dz.shape[0]
    n_ch = area_2d.shape[1]
    for i in prange(n_ch):
        h_in = enthalpy[0, i]
        cum_q = 0.0
        z_heated = 0.0
        k_upstream = 1.0
        for n in range(n_z):
            dzn = dz[n]
            ph_i = heated_perim_2d[n, i]
            pw_i = wetted_perim_2d[n, i]
            is_cw = epri_cold_wall and (pw_i > ph_i + 1e-9)
            q_flux = linear_power[n, i] / ph_i if ph_i > 1e-12 else 0.0
            p_mid = 0.5 * (pressure[n, i] + pressure[n + 1, i])
            g_mid = 0.5 * (abs(mass_flow[n, i]) + abs(mass_flow[n + 1, i])) / area_2d[n, i]
            x_mid = 0.5 * (quality_eq[n, i] + quality_eq[n + 1, i])
            h_f = interp_1d(h_f_tab, p_mid, p_min, dp)
            h_g = interp_1d(h_g_tab, p_mid, p_min, dp)
            x_in = (h_in - h_f) / max(h_g - h_f, 1.0)

            if k_grid[n, i] > 0.0:
                k_upstream = k_grid[n, i]

            if q_flux > 1e-6:
                z_mid_h = z_heated + 0.5 * dzn
                q_int_mid = cum_q + 0.5 * q_flux * dzn
                y_axial = (q_int_mid / max(z_mid_h, 1e-12)) / q_flux
                cum_q += q_flux * dzn
                z_heated += dzn
            else:
                y_axial = 1.0

            q_chf, f_s = chf_fn(
                p_mid,
                g_mid,
                x_mid,
                x_in,
                dh_2d[n, i],
                h_f,
                h_in,
                q_flux,
                is_cw,
                y_axial,
                k_upstream,
                epri_grid_factor,
                grid_tdc_eff[n, i],
                f_chf_grid_override[n, i],
            )
            f_chf_grid_out[n, i] = f_s
            chf_out[n, i] = q_chf
            dnbr_out[n, i] = q_chf / q_flux if q_flux > 1.0 else 1.0e9


@njit(cache=True)
def _compute_f_chf_grid_2d_kernel(
    area_2d: np.ndarray,
    mass_flow: np.ndarray,
    grid_tdc_eff: np.ndarray,
    f_chf_grid_override: np.ndarray,
    f_chf_grid_out: np.ndarray,
) -> None:
    n_z, n_ch = area_2d.shape
    for n in range(n_z):
        for i in range(n_ch):
            f_ov = f_chf_grid_override[n, i]
            if f_ov > 0.0:
                f_chf_grid_out[n, i] = f_ov
            else:
                g_mid = 0.5 * (abs(mass_flow[n, i]) + abs(mass_flow[n + 1, i])) / area_2d[n, i]
                f_chf_grid_out[n, i] = w3_spacer_factor_tong(g_mid, grid_tdc_eff[n, i])


@njit(cache=True)
def _compute_hydraulic_diagnostics_2d_kernel(
    dz: np.ndarray,
    area_2d: np.ndarray,
    dh_2d: np.ndarray,
    k_grid_eff_in: np.ndarray,
    inlet_k_loss: np.ndarray,
    inlet_blocked: np.ndarray,
    outlet_k_loss: np.ndarray,
    outlet_blocked: np.ndarray,
    pressure: np.ndarray,
    mass_flow: np.ndarray,
    density: np.ndarray,
    viscosity: np.ndarray,
    phi2_wall: np.ndarray,
    phi2_grid: np.ndarray,
    phi2_out: np.ndarray,
    friction_fn: FrictionKernel,
    axial_velocity_out: np.ndarray,
    dp_total_out: np.ndarray,
    dp_local_out: np.ndarray,
    dp_friction_out: np.ndarray,
    loss_coeff_local_out: np.ndarray,
    loss_coeff_cum_out: np.ndarray,
    k_grid_eff_out: np.ndarray,
) -> None:
    n_z = dz.shape[0]
    n_ch = area_2d.shape[1]

    for i in range(n_ch):
        ai0 = area_2d[0, i]
        k_in = inlet_k_loss[i] if inlet_blocked[i] == 0 else 0.0
        g0 = mass_flow[0, i] / ai0
        dp_in = k_in * 0.5 * g0 * abs(g0) / max(density[0, i], 1e-12)
        p_plenum_in = pressure[0, i] + dp_in

        for n in range(n_z + 1):
            c_idx = n - 1 if n > 0 else 0
            axial_velocity_out[n, i] = mass_flow[n, i] / max(density[n, i] * area_2d[c_idx, i], 1e-12)
            dp_total_out[n, i] = p_plenum_in - pressure[n, i]

        dp_friction_out[0, i] = dp_in
        loss_coeff_cum_out[0, i] = k_in
        cum_dp_irr = dp_in
        cum_k = k_in

        for n in range(n_z):
            dzn = dz[n]
            ai = area_2d[n, i]
            dhi = dh_2d[n, i]
            m_mid = 0.5 * (mass_flow[n, i] + mass_flow[n + 1, i])
            rho_mid = 0.5 * (density[n, i] + density[n + 1, i])
            mu_mid = 0.5 * (viscosity[n, i] + viscosity[n + 1, i])
            re = abs(m_mid) * dhi / max(ai * mu_mid, 1e-12)
            f_darcy = friction_fn(re)
            k_eff = k_grid_eff_in[n, i]

            k_wall_loc = phi2_wall[n, i] * f_darcy * dzn / dhi
            k_grid_loc = phi2_grid[n, i] * k_eff
            k_loc = k_wall_loc + k_grid_loc

            g_mid = m_mid / ai
            q_dyn = 0.5 * g_mid * abs(g_mid) / max(rho_mid, 1e-12)
            dp_irr_loc = k_loc * q_dyn

            if n == n_z - 1 and outlet_blocked[i] == 0 and outlet_k_loss[i] > 0.0:
                g_out = mass_flow[n_z, i] / ai
                q_dyn_out = 0.5 * g_out * abs(g_out) / max(density[n_z, i], 1e-12)
                k_out_loc = phi2_out[i] * outlet_k_loss[i]
                k_loc += k_out_loc
                dp_irr_loc += k_out_loc * q_dyn_out

            k_grid_eff_out[n, i] = k_eff
            loss_coeff_local_out[n, i] = k_loc
            dp_local_out[n, i] = pressure[n, i] - pressure[n + 1, i]

            cum_k += k_loc
            cum_dp_irr += dp_irr_loc
            loss_coeff_cum_out[n + 1, i] = cum_k
            dp_friction_out[n + 1, i] = cum_dp_irr


@njit(cache=True, parallel=True)
def _compute_hydraulic_diagnostics_2d_kernel_parallel(
    dz: np.ndarray,
    area_2d: np.ndarray,
    dh_2d: np.ndarray,
    k_grid_eff_in: np.ndarray,
    inlet_k_loss: np.ndarray,
    inlet_blocked: np.ndarray,
    outlet_k_loss: np.ndarray,
    outlet_blocked: np.ndarray,
    pressure: np.ndarray,
    mass_flow: np.ndarray,
    density: np.ndarray,
    viscosity: np.ndarray,
    phi2_wall: np.ndarray,
    phi2_grid: np.ndarray,
    phi2_out: np.ndarray,
    friction_fn: FrictionKernel,
    axial_velocity_out: np.ndarray,
    dp_total_out: np.ndarray,
    dp_local_out: np.ndarray,
    dp_friction_out: np.ndarray,
    loss_coeff_local_out: np.ndarray,
    loss_coeff_cum_out: np.ndarray,
    k_grid_eff_out: np.ndarray,
) -> None:
    n_z = dz.shape[0]
    n_ch = area_2d.shape[1]

    for i in prange(n_ch):
        ai0 = area_2d[0, i]
        k_in = inlet_k_loss[i] if inlet_blocked[i] == 0 else 0.0
        g0 = mass_flow[0, i] / ai0
        dp_in = k_in * 0.5 * g0 * abs(g0) / max(density[0, i], 1e-12)
        p_plenum_in = pressure[0, i] + dp_in

        for n in range(n_z + 1):
            c_idx = n - 1 if n > 0 else 0
            axial_velocity_out[n, i] = mass_flow[n, i] / max(density[n, i] * area_2d[c_idx, i], 1e-12)
            dp_total_out[n, i] = p_plenum_in - pressure[n, i]

        dp_friction_out[0, i] = dp_in
        loss_coeff_cum_out[0, i] = k_in
        cum_dp_irr = dp_in
        cum_k = k_in

        for n in range(n_z):
            dzn = dz[n]
            ai = area_2d[n, i]
            dhi = dh_2d[n, i]
            m_mid = 0.5 * (mass_flow[n, i] + mass_flow[n + 1, i])
            rho_mid = 0.5 * (density[n, i] + density[n + 1, i])
            mu_mid = 0.5 * (viscosity[n, i] + viscosity[n + 1, i])
            re = abs(m_mid) * dhi / max(ai * mu_mid, 1e-12)
            f_darcy = friction_fn(re)
            k_eff = k_grid_eff_in[n, i]

            k_wall_loc = phi2_wall[n, i] * f_darcy * dzn / dhi
            k_grid_loc = phi2_grid[n, i] * k_eff
            k_loc = k_wall_loc + k_grid_loc

            g_mid = m_mid / ai
            q_dyn = 0.5 * g_mid * abs(g_mid) / max(rho_mid, 1e-12)
            dp_irr_loc = k_loc * q_dyn

            if n == n_z - 1 and outlet_blocked[i] == 0 and outlet_k_loss[i] > 0.0:
                g_out = mass_flow[n_z, i] / ai
                q_dyn_out = 0.5 * g_out * abs(g_out) / max(density[n_z, i], 1e-12)
                k_out_loc = phi2_out[i] * outlet_k_loss[i]
                k_loc += k_out_loc
                dp_irr_loc += k_out_loc * q_dyn_out

            k_grid_eff_out[n, i] = k_eff
            loss_coeff_local_out[n, i] = k_loc
            dp_local_out[n, i] = pressure[n, i] - pressure[n + 1, i]

            cum_k += k_loc
            cum_dp_irr += dp_irr_loc
            loss_coeff_cum_out[n + 1, i] = cum_k
            dp_friction_out[n + 1, i] = cum_dp_irr


@njit(cache=True)
def _compute_hot_channel_factors_2d_kernel(
    dz: np.ndarray,
    heated_perim_2d: np.ndarray,
    enthalpy: np.ndarray,
    mass_flow: np.ndarray,
    linear_power: np.ndarray,
    f_delta_h_out: np.ndarray,
    f_q_out: np.ndarray,
    f_radial_out: np.ndarray,
) -> None:
    n_z, n_ch = linear_power.shape
    m0_tot = 0.0
    mh0_tot = 0.0
    q0_tot = 0.0
    for i in range(n_ch):
        m0_tot += mass_flow[0, i]
        mh0_tot += mass_flow[0, i] * enthalpy[0, i]
        q0_tot += linear_power[0, i]
    h0_bar = mh0_tot / max(m0_tot, 1e-12)

    if q0_tot > 1e-9 and m0_tot > 1e-12:
        dh_dz_avg = q0_tot / m0_tot
        for i in range(n_ch):
            m_i0 = mass_flow[0, i]
            f_delta_h_out[0, i] = (linear_power[0, i] / m_i0) / dh_dz_avg if m_i0 > 1e-12 else 0.0
    else:
        for i in range(n_ch):
            f_delta_h_out[0, i] = 1.0

    for n in range(1, n_z + 1):
        mn_tot = 0.0
        mhn_tot = 0.0
        for i in range(n_ch):
            mn_tot += mass_flow[n, i]
            mhn_tot += mass_flow[n, i] * enthalpy[n, i]
        hn_bar = mhn_tot / max(mn_tot, 1e-12)
        dh_bar = hn_bar - h0_bar
        if abs(dh_bar) > 1e-6:
            inv_dh_bar = 1.0 / dh_bar
            for i in range(n_ch):
                f_delta_h_out[n, i] = (enthalpy[n, i] - enthalpy[0, i]) * inv_dh_bar
        else:
            for i in range(n_ch):
                f_delta_h_out[n, i] = 1.0

    q_tot = 0.0
    a_h_tot = 0.0
    for n in range(n_z):
        dzn = dz[n]
        for i in range(n_ch):
            q_tot += linear_power[n, i] * dzn
            a_h_tot += heated_perim_2d[n, i] * dzn

    q_flux_avg = q_tot / a_h_tot if a_h_tot > 1e-12 else 0.0
    if q_flux_avg > 1e-9:
        inv_q_avg = 1.0 / q_flux_avg
        for i in range(n_ch):
            q_ch_tot = 0.0
            a_h_ch = 0.0
            for n in range(n_z):
                dzn = dz[n]
                ph_ni = heated_perim_2d[n, i]
                q_lin = linear_power[n, i]
                q_ch_tot += q_lin * dzn
                a_h_ch += ph_ni * dzn
                f_q_out[n, i] = (q_lin / ph_ni) * inv_q_avg if ph_ni > 1e-12 else 0.0
            f_radial_out[i] = (q_ch_tot / a_h_ch) * inv_q_avg if a_h_ch > 1e-12 else 0.0
    else:
        for i in range(n_ch):
            f_radial_out[i] = 0.0
            for n in range(n_z):
                f_q_out[n, i] = 0.0


@njit(cache=True)
def _inlet_plenum_predictor_2d_kernel(
    area_0: np.ndarray,
    inlet_k_loss: np.ndarray,
    inlet_blocked: np.ndarray,
    pressure: np.ndarray,
    mass_flow: np.ndarray,
    density: np.ndarray,
    d_ax: np.ndarray,
    p_plenum: float,
    relax_in: float,
    m_avg_open: float,
    d_in_out: np.ndarray,
) -> float:
    n_ch = area_0.shape[0]
    max_r_in = 0.0
    m_floor = 1e-9 * max(m_avg_open, 1e-6)
    for i in range(n_ch):
        if inlet_blocked[i] != 0:
            mass_flow[0, i] = 0.0
            d_in_out[i] = 0.0
            continue
        ai = area_0[i]
        m0 = mass_flow[0, i]
        rho0 = max(density[0, i], 1e-12)
        k_in = inlet_k_loss[i]
        inv_rho_a2 = 1.0 / max(rho0 * ai * ai, 1e-24)
        dp_in = 0.5 * k_in * m0 * abs(m0) * inv_rho_a2
        r_in = p_plenum - (pressure[0, i] + dp_in)
        ar = abs(r_in)
        if ar > max_r_in:
            max_r_in = ar
        a_in = k_in * abs(m0) * inv_rho_a2 + 0.5 / max(d_ax[0, i], 1e-12)
        d_in_i = relax_in / max(a_in, 1e-12)
        m_cand = m0 + d_in_i * r_in
        if m_cand < m_floor:
            m_cand = m_floor
        mass_flow[0, i] = m_cand
        d_in_out[i] = d_in_i
    return max_r_in


@njit(cache=True)
def _apply_pressure_correction_2d_kernel(
    dz: np.ndarray,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    pressure: np.ndarray,
    mass_flow: np.ndarray,
    cross_flow: np.ndarray,
    d_ax: np.ndarray,
    d_lat: np.ndarray,
    p_prime_flat: np.ndarray,
    relax_p: float,
    use_plenum: bool,
    d_in: np.ndarray,
    inlet_blocked: np.ndarray,
    p_plenum_prime: float,
) -> float:
    n_z = dz.shape[0]
    n_ch = pressure.shape[1]
    n_gap = gap_from.shape[0]
    p_prime = np.zeros((n_z + 1, n_ch), dtype=np.float64)
    max_dp = abs(p_plenum_prime) if use_plenum else 0.0
    for n in range(n_z):
        for i in range(n_ch):
            dp_val = p_prime_flat[n * n_ch + i]
            p_prime[n, i] = dp_val
            pressure[n, i] += relax_p * dp_val
            adp = abs(dp_val)
            if adp > max_dp:
                max_dp = adp
    if use_plenum:
        for i in range(n_ch):
            if inlet_blocked[i] == 0:
                mass_flow[0, i] += d_in[i] * (p_plenum_prime - p_prime[0, i])
            else:
                mass_flow[0, i] = 0.0
    for n in range(n_z):
        for g in range(n_gap):
            ii = gap_from[g]
            jj = gap_to[g]
            cross_flow[n + 1, g] += d_lat[n, g] * (p_prime[n, ii] - p_prime[n, jj])
        for i in range(n_ch):
            mass_flow[n + 1, i] += d_ax[n, i] * (p_prime[n, i] - p_prime[n + 1, i])
    return max_dp


@njit(cache=True)
def _momentum_predictor_2d_kernel(
    dz: np.ndarray,
    area_2d: np.ndarray,
    dh_2d: np.ndarray,
    k_grid_eff: np.ndarray,
    beta_grid_add: np.ndarray,
    vane_force_coeff: np.ndarray,
    vane_swirl_divfree: np.ndarray,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    gap_width_2d: np.ndarray,
    gap_length: np.ndarray,
    gap_k_mult: np.ndarray,
    gap_beta_mult: np.ndarray,
    outlet_k_loss: np.ndarray,
    outlet_blocked: np.ndarray,
    ch_gap_ptr: np.ndarray,
    ch_gap_indices: np.ndarray,
    ch_gap_sign: np.ndarray,
    pressure: np.ndarray,
    mass_flow: np.ndarray,
    cross_flow: np.ndarray,
    density: np.ndarray,
    viscosity: np.ndarray,
    phi2_wall: np.ndarray,
    phi2_grid: np.ndarray,
    phi2_out: np.ndarray,
    theta_mix_gap: np.ndarray,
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
    mass_flow_old: np.ndarray,
    cross_flow_old: np.ndarray,
    is_transient: bool,
) -> tuple[np.ndarray, np.ndarray, float]:
    n_z = dz.shape[0]
    n_ch = area_2d.shape[1]
    n_gap = gap_from.shape[0]

    d_ax = np.empty((n_z, n_ch), dtype=np.float64)
    d_lat = np.empty((n_z, n_gap), dtype=np.float64)
    m_star = mass_flow.copy()
    w_star = cross_flow.copy()
    max_mom_res = 0.0

    u_ax = np.empty((n_z + 1, n_ch), dtype=np.float64)
    for n in range(n_z + 1):
        c_idx = n - 1 if n > 0 else 0
        for i in range(n_ch):
            u_ax[n, i] = mass_flow[n, i] / max(density[n, i] * area_2d[c_idx, i], 1e-12)

    for n in range(n_z):
        dzn = dz[n]
        for g in range(n_gap):
            i = gap_from[g]
            j = gap_to[g]
            sg = gap_width_2d[n, g]
            lg = gap_length[g]
            k_lat_g = k_lateral * gap_k_mult[g]
            w_old = cross_flow[n + 1, g]
            w_prev = cross_flow[n, g]

            if w_old >= 0.0:
                u_donor = u_ax[n + 1, i]
                rho_donor = density[n + 1, i]
            else:
                u_donor = u_ax[n + 1, j]
                rho_donor = density[n + 1, j]
            u_prev = u_ax[n, i] if w_prev >= 0.0 else u_ax[n, j]

            a_inert = abs(u_donor) / dzn
            a_time = inv_dt if is_transient else 0.0
            w_fric_scale = abs(w_old)
            vane_rhs = 0.0
            if use_vane_momentum and has_divfree_swirl:
                w_vane_target = vane_swirl_divfree[n, g] * g_bulk_ref
                w_vane_prev = vane_swirl_divfree[n - 1, g] * g_bulk_ref if n > 0 else 0.0
                if abs(w_vane_target) > w_fric_scale:
                    w_fric_scale = abs(w_vane_target)
                a_fric = (k_lat_g * w_fric_scale) / max(2.0 * rho_donor * sg * lg, 1e-12)
                a_w = max(a_inert + a_fric + a_time, 1e-6)
                vane_rhs = (a_inert + a_fric) * w_vane_target - (u_prev * w_vane_prev) / dzn
            else:
                if use_vane_momentum:
                    cv = vane_force_coeff[n, g]
                    if cv != 0.0:
                        g_bar_lat = 0.5 * (
                            abs(mass_flow[n + 1, i]) / area_2d[n, i]
                            + abs(mass_flow[n + 1, j]) / area_2d[n, j]
                        )
                        rho_bar_lat = 0.5 * (density[n + 1, i] + density[n + 1, j])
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

            t_rhs = inv_dt * cross_flow_old[n + 1, g] if is_transient else 0.0
            rhs = (
                (sg / lg) * (pressure[n, i] - pressure[n, j])
                + (u_prev * w_prev) / dzn
                + vane_rhs
                + t_rhs
            )
            w_new = rhs / a_w
            w_star[n + 1, g] = (1.0 - relax_w) * w_old + relax_w * w_new
            d_lat[n, g] = relax_w * (sg / lg) / a_w

    for n in range(n_z):
        dzn = dz[n]
        is_top = n == n_z - 1
        for i in range(n_ch):
            if is_top and outlet_blocked[i] != 0:
                m_star[n + 1, i] = 0.0
                d_ax[n, i] = 0.0
                continue

            ai = area_2d[n, i]
            ai_in = area_2d[n - 1, i] if n > 0 else ai
            a_bar = 0.5 * (ai_in + ai)
            dhi = dh_2d[n, i]

            m_in = mass_flow[n, i]
            m_old = mass_flow[n + 1, i]
            rho_in = density[n, i]
            rho_out = density[n + 1, i]
            rho_mid = 0.5 * (rho_in + rho_out)
            mu_mid = 0.5 * (viscosity[n, i] + viscosity[n + 1, i])

            a_lat = 0.0
            rhs_lat = 0.0
            inv_rho_a = 1.0 / max(rho_out * ai, 1e-12)
            for idx in range(ch_gap_ptr[i], ch_gap_ptr[i + 1]):
                g = ch_gap_indices[idx]
                s = ch_gap_sign[idx]
                ii = gap_from[g]
                jj = gap_to[g]
                nb = jj if i == ii else ii
                wg = w_star[n + 1, g]
                w_out = s * wg
                g_bar = 0.5 * (
                    abs(mass_flow[n + 1, ii]) / area_2d[n, ii]
                    + abs(mass_flow[n + 1, jj]) / area_2d[n, jj]
                )
                beta_eff = (
                    beta_mixing * gap_beta_mult[g] + beta_grid_add[n, g]
                ) * theta_mix_gap[n, g]
                w_turb = beta_eff * g_bar * gap_width_2d[n, g]

                c_turb = dzn * f_turb_mom * w_turb
                a_lat += c_turb * inv_rho_a
                rhs_lat += c_turb * u_ax[n + 1, nb]

                if w_out >= 0.0:
                    a_lat += dzn * w_out * inv_rho_a
                else:
                    rhs_lat += dzn * (-w_out) * u_ax[n + 1, nb]

            m_mid = 0.5 * (m_in + m_old)
            re = abs(m_mid) * dhi / max(ai * mu_mid, 1e-12)
            f_darcy = friction_fn(re)
            k_eff = k_grid_eff[n, i]

            k_fric = (
                0.5 * phi2_wall[n, i] * f_darcy * dzn / dhi
                + 0.5 * phi2_grid[n, i] * k_eff
            ) / (rho_mid * ai)

            a_acc = abs(m_old) * inv_rho_a
            a_f = 0.5 * k_fric * abs(m_mid)
            a_time_m = dzn * inv_dt if is_transient else 0.0
            a_out = 0.0
            if is_top and outlet_k_loss[i] > 0.0:
                m_out_scale = max(abs(m_old), 1e-6 * rho_out * ai)
                a_out = 0.5 * phi2_out[i] * outlet_k_loss[i] * m_out_scale * inv_rho_a

            a_m = max(a_acc + a_f + a_lat + a_out + a_time_m, 1e-6)

            dp_force = a_bar * (pressure[n, i] - pressure[n + 1, i])
            grav_force = rho_mid * gravity * ai * dzn
            inlet_mom = (m_in * abs(m_in)) / max(rho_in * ai_in, 1e-12)
            fric_in_term = 0.5 * k_fric * abs(m_mid) * m_in
            time_rhs_m = dzn * inv_dt * mass_flow_old[n + 1, i] if is_transient else 0.0

            rhs = dp_force - grav_force + inlet_mom + rhs_lat - fric_in_term + time_rhs_m
            m_new = rhs / a_m
            res = abs(m_new - m_old) / max(abs(m_old), 1e-9)
            if res > max_mom_res:
                max_mom_res = res

            m_star[n + 1, i] = (1.0 - relax_m) * m_old + relax_m * m_new
            d_ax[n, i] = relax_m * a_bar / a_m

    for n in range(1, n_z + 1):
        for i in range(n_ch):
            mass_flow[n, i] = m_star[n, i]
        for g in range(n_gap):
            cross_flow[n, g] = w_star[n, g]

    return d_ax, d_lat, max_mom_res


@njit(cache=True, parallel=True)
def _momentum_predictor_2d_kernel_parallel(
    dz: np.ndarray,
    area_2d: np.ndarray,
    dh_2d: np.ndarray,
    k_grid_eff: np.ndarray,
    beta_grid_add: np.ndarray,
    vane_force_coeff: np.ndarray,
    vane_swirl_divfree: np.ndarray,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    gap_width_2d: np.ndarray,
    gap_length: np.ndarray,
    gap_k_mult: np.ndarray,
    gap_beta_mult: np.ndarray,
    outlet_k_loss: np.ndarray,
    outlet_blocked: np.ndarray,
    ch_gap_ptr: np.ndarray,
    ch_gap_indices: np.ndarray,
    ch_gap_sign: np.ndarray,
    pressure: np.ndarray,
    mass_flow: np.ndarray,
    cross_flow: np.ndarray,
    density: np.ndarray,
    viscosity: np.ndarray,
    phi2_wall: np.ndarray,
    phi2_grid: np.ndarray,
    phi2_out: np.ndarray,
    theta_mix_gap: np.ndarray,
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
    mass_flow_old: np.ndarray,
    cross_flow_old: np.ndarray,
    is_transient: bool,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Parallel (prange) momentum predictor for 2D axially deformed meshes."""
    n_z = dz.shape[0]
    n_ch = area_2d.shape[1]
    n_gap = gap_from.shape[0]

    d_ax = np.empty((n_z, n_ch), dtype=np.float64)
    d_lat = np.empty((n_z, n_gap), dtype=np.float64)
    m_star = mass_flow.copy()
    w_star = cross_flow.copy()
    res_ch = np.zeros(n_ch, dtype=np.float64)

    u_ax = np.empty((n_z + 1, n_ch), dtype=np.float64)
    for i in prange(n_ch):
        for n in range(n_z + 1):
            c_idx = n - 1 if n > 0 else 0
            u_ax[n, i] = mass_flow[n, i] / max(density[n, i] * area_2d[c_idx, i], 1e-12)

    for g in prange(n_gap):
        i = gap_from[g]
        j = gap_to[g]
        lg = gap_length[g]
        k_lat_g = k_lateral * gap_k_mult[g]
        a_time = inv_dt if is_transient else 0.0
        for n in range(n_z):
            dzn = dz[n]
            sg = gap_width_2d[n, g]
            w_old = cross_flow[n + 1, g]
            w_prev = cross_flow[n, g]

            if w_old >= 0.0:
                u_donor = u_ax[n + 1, i]
                rho_donor = density[n + 1, i]
            else:
                u_donor = u_ax[n + 1, j]
                rho_donor = density[n + 1, j]
            u_prev = u_ax[n, i] if w_prev >= 0.0 else u_ax[n, j]

            a_inert = abs(u_donor) / dzn
            w_fric_scale = abs(w_old)
            vane_rhs = 0.0
            if use_vane_momentum and has_divfree_swirl:
                w_vane_target = vane_swirl_divfree[n, g] * g_bulk_ref
                w_vane_prev = vane_swirl_divfree[n - 1, g] * g_bulk_ref if n > 0 else 0.0
                if abs(w_vane_target) > w_fric_scale:
                    w_fric_scale = abs(w_vane_target)
                a_fric = (k_lat_g * w_fric_scale) / max(2.0 * rho_donor * sg * lg, 1e-12)
                a_w = max(a_inert + a_fric + a_time, 1e-6)
                vane_rhs = (a_inert + a_fric) * w_vane_target - (u_prev * w_vane_prev) / dzn
            else:
                if use_vane_momentum:
                    cv = vane_force_coeff[n, g]
                    if cv != 0.0:
                        g_bar_lat = 0.5 * (
                            abs(mass_flow[n + 1, i]) / area_2d[n, i]
                            + abs(mass_flow[n + 1, j]) / area_2d[n, j]
                        )
                        rho_bar_lat = 0.5 * (density[n + 1, i] + density[n + 1, j])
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

            t_rhs = inv_dt * cross_flow_old[n + 1, g] if is_transient else 0.0
            rhs = (
                (sg / lg) * (pressure[n, i] - pressure[n, j])
                + (u_prev * w_prev) / dzn
                + vane_rhs
                + t_rhs
            )
            w_new = rhs / a_w
            w_star[n + 1, g] = (1.0 - relax_w) * w_old + relax_w * w_new
            d_lat[n, g] = relax_w * (sg / lg) / a_w

    for i in prange(n_ch):
        p_start = ch_gap_ptr[i]
        p_end = ch_gap_ptr[i + 1]
        out_blk = outlet_blocked[i]
        out_k = outlet_k_loss[i]
        local_max = 0.0
        for n in range(n_z):
            dzn = dz[n]
            is_top = n == n_z - 1
            if is_top and out_blk != 0:
                m_star[n + 1, i] = 0.0
                d_ax[n, i] = 0.0
                continue

            ai = area_2d[n, i]
            ai_in = area_2d[n - 1, i] if n > 0 else ai
            a_bar = 0.5 * (ai_in + ai)
            dhi = dh_2d[n, i]

            m_in = mass_flow[n, i]
            m_old = mass_flow[n + 1, i]
            rho_in = density[n, i]
            rho_out = density[n + 1, i]
            rho_mid = 0.5 * (rho_in + rho_out)
            mu_mid = 0.5 * (viscosity[n, i] + viscosity[n + 1, i])

            a_lat = 0.0
            rhs_lat = 0.0
            inv_rho_a = 1.0 / max(rho_out * ai, 1e-12)
            for idx in range(p_start, p_end):
                g = ch_gap_indices[idx]
                s = ch_gap_sign[idx]
                ii = gap_from[g]
                jj = gap_to[g]
                nb = jj if i == ii else ii
                wg = w_star[n + 1, g]
                w_out = s * wg
                g_bar = 0.5 * (
                    abs(mass_flow[n + 1, ii]) / area_2d[n, ii]
                    + abs(mass_flow[n + 1, jj]) / area_2d[n, jj]
                )
                beta_eff = (
                    beta_mixing * gap_beta_mult[g] + beta_grid_add[n, g]
                ) * theta_mix_gap[n, g]
                w_turb = beta_eff * g_bar * gap_width_2d[n, g]

                c_turb = dzn * f_turb_mom * w_turb
                a_lat += c_turb * inv_rho_a
                rhs_lat += c_turb * u_ax[n + 1, nb]

                if w_out >= 0.0:
                    a_lat += dzn * w_out * inv_rho_a
                else:
                    rhs_lat += dzn * (-w_out) * u_ax[n + 1, nb]

            m_mid = 0.5 * (m_in + m_old)
            re = abs(m_mid) * dhi / max(ai * mu_mid, 1e-12)
            f_darcy = friction_fn(re)
            k_eff = k_grid_eff[n, i]

            k_fric = (
                0.5 * phi2_wall[n, i] * f_darcy * dzn / dhi
                + 0.5 * phi2_grid[n, i] * k_eff
            ) / (rho_mid * ai)

            a_acc = abs(m_old) * inv_rho_a
            a_f = 0.5 * k_fric * abs(m_mid)
            a_time_m = dzn * inv_dt if is_transient else 0.0
            a_out = 0.0
            if is_top and out_k > 0.0:
                m_out_scale = max(abs(m_old), 1e-6 * rho_out * ai)
                a_out = 0.5 * phi2_out[i] * out_k * m_out_scale * inv_rho_a

            a_m = max(a_acc + a_f + a_lat + a_out + a_time_m, 1e-6)

            dp_force = a_bar * (pressure[n, i] - pressure[n + 1, i])
            grav_force = rho_mid * gravity * ai * dzn
            inlet_mom = (m_in * abs(m_in)) / max(rho_in * ai_in, 1e-12)
            fric_in_term = 0.5 * k_fric * abs(m_mid) * m_in
            time_rhs_m = dzn * inv_dt * mass_flow_old[n + 1, i] if is_transient else 0.0

            rhs = dp_force - grav_force + inlet_mom + rhs_lat - fric_in_term + time_rhs_m
            m_new = rhs / a_m
            res = abs(m_new - m_old) / max(abs(m_old), 1e-9)
            if res > local_max:
                local_max = res

            m_star[n + 1, i] = (1.0 - relax_m) * m_old + relax_m * m_new
            d_ax[n, i] = relax_m * a_bar / a_m
        res_ch[i] = local_max

    for i in prange(n_ch):
        for n in range(1, n_z + 1):
            mass_flow[n, i] = m_star[n, i]
    for g in prange(n_gap):
        for n in range(1, n_z + 1):
            cross_flow[n, g] = w_star[n, g]

    max_mom_res = 0.0
    for i in range(n_ch):
        if res_ch[i] > max_mom_res:
            max_mom_res = res_ch[i]
    return d_ax, d_lat, max_mom_res


@njit(cache=True)
def _solve_energy_implicit_2d_kernel(
    dz: np.ndarray,
    area_2d: np.ndarray,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    gap_width_2d: np.ndarray,
    gap_beta_mult: np.ndarray,
    ch_gap_ptr: np.ndarray,
    ch_gap_indices: np.ndarray,
    ch_gap_sign: np.ndarray,
    beta_grid_add: np.ndarray,
    vane_force_coeff: np.ndarray,
    vane_swirl_divfree: np.ndarray,
    mass_flow: np.ndarray,
    cross_flow: np.ndarray,
    linear_power: np.ndarray,
    enthalpy: np.ndarray,
    density_old: np.ndarray,
    enthalpy_old: np.ndarray,
    pressure: np.ndarray,
    pressure_old: np.ndarray,
    theta_mix_gap: np.ndarray,
    dh_eq_vd_gap: np.ndarray,
    beta_mixing: float,
    use_vane_thermal: bool,
    inv_dt: float,
    is_transient: bool,
    max_gs_iter: int,
    tol_gs: float,
) -> float:
    n_z = dz.shape[0]
    n_ch = area_2d.shape[1]
    max_dh_rel = 0.0

    for n in range(n_z):
        dzn = dz[n]
        h_old_plane = enthalpy[n + 1, :].copy()
        total_area_n = 0.0
        m_plane_abs = 0.0
        for i in range(n_ch):
            total_area_n += area_2d[n, i]
            m_plane_abs += abs(mass_flow[n + 1, i])
            if enthalpy[n + 1, i] <= 0.0:
                enthalpy[n + 1, i] = enthalpy[n, i]
        g_plane = m_plane_abs / max(total_area_n, 1e-12)

        for _ in range(max_gs_iter):
            max_step = 0.0
            for i in range(n_ch):
                if is_transient:
                    vol = area_2d[n, i] * dzn
                    m_in_pos = mass_flow[n, i] if mass_flow[n, i] > 0.0 else 0.0
                    diag = m_in_pos + vol * density_old[n + 1, i] * inv_dt
                    rhs = (
                        m_in_pos * enthalpy[n, i]
                        + linear_power[n, i] * dzn
                        + vol * density_old[n + 1, i] * enthalpy_old[n + 1, i] * inv_dt
                        + vol * (pressure[n, i] - pressure_old[n, i]) * inv_dt
                    )
                else:
                    diag = mass_flow[n + 1, i]
                    rhs = mass_flow[n, i] * enthalpy[n, i] + linear_power[n, i] * dzn

                for idx in range(ch_gap_ptr[i], ch_gap_ptr[i + 1]):
                    g = ch_gap_indices[idx]
                    s = ch_gap_sign[idx]
                    ii = gap_from[g]
                    jj = gap_to[g]
                    nb = jj if i == ii else ii
                    w = cross_flow[n + 1, g]
                    g_bar = 0.5 * (
                        abs(mass_flow[n + 1, ii]) / area_2d[n, ii]
                        + abs(mass_flow[n + 1, jj]) / area_2d[n, jj]
                    )
                    beta_eff = (
                        beta_mixing * gap_beta_mult[g] + beta_grid_add[n, g]
                    ) * theta_mix_gap[n, g]
                    w_turb = beta_eff * g_bar * gap_width_2d[n, g]
                    if use_vane_thermal:
                        c_swirl_s = vane_swirl_divfree[n, g]
                        w += c_swirl_s * g_plane
                        c_disp_s = abs(vane_force_coeff[n, g] * gap_width_2d[n, g] - c_swirl_s)
                        w_turb += 0.5 * c_disp_s * g_bar
                    w_out = s * w
                    diag += dzn * w_turb
                    rhs += dzn * w_turb * enthalpy[n + 1, nb]
                    dh_vd = dh_eq_vd_gap[n, g]
                    if dh_vd != 0.0:
                        rhs += dzn * s * w_turb * dh_vd
                    if is_transient:
                        if w_out < 0.0:
                            w_in = -w_out
                            diag += dzn * w_in
                            rhs += dzn * w_in * enthalpy[n + 1, nb]
                    else:
                        if w_out >= 0.0:
                            diag += dzn * w_out
                        else:
                            rhs += dzn * (-w_out) * enthalpy[n + 1, nb]

                h_new = rhs / max(diag, 1e-12)
                if not math.isfinite(h_new):
                    return math.nan
                diff = abs(h_new - enthalpy[n + 1, i]) / max(abs(h_new), 1.0)
                if diff > max_step:
                    max_step = diff
                enthalpy[n + 1, i] = h_new
            if max_step < tol_gs:
                break

        for i in range(n_ch):
            if not math.isfinite(enthalpy[n + 1, i]):
                return math.nan
            rel = abs(enthalpy[n + 1, i] - h_old_plane[i]) / max(abs(enthalpy[n + 1, i]), 1.0)
            if rel > max_dh_rel:
                max_dh_rel = rel

    return max_dh_rel


@njit(cache=True, parallel=True)
def _solve_energy_implicit_2d_kernel_colored_parallel(
    dz: np.ndarray,
    area_2d: np.ndarray,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    gap_width_2d: np.ndarray,
    gap_beta_mult: np.ndarray,
    ch_gap_ptr: np.ndarray,
    ch_gap_indices: np.ndarray,
    ch_gap_sign: np.ndarray,
    color_ptr: np.ndarray,
    color_nodes: np.ndarray,
    beta_grid_add: np.ndarray,
    vane_force_coeff: np.ndarray,
    vane_swirl_divfree: np.ndarray,
    mass_flow: np.ndarray,
    cross_flow: np.ndarray,
    linear_power: np.ndarray,
    enthalpy: np.ndarray,
    density_old: np.ndarray,
    enthalpy_old: np.ndarray,
    pressure: np.ndarray,
    pressure_old: np.ndarray,
    theta_mix_gap: np.ndarray,
    dh_eq_vd_gap: np.ndarray,
    beta_mixing: float,
    use_vane_thermal: bool,
    inv_dt: float,
    is_transient: bool,
    max_gs_iter: int,
    tol_gs: float,
) -> float:
    """Race-free multicolored Gauss-Seidel energy solver in parallel (prange) for 2D deformed meshes."""
    n_z = dz.shape[0]
    n_ch = area_2d.shape[1]
    n_colors = color_ptr.shape[0] - 1
    max_dh_rel = 0.0
    diff_ch = np.empty(n_ch, dtype=np.float64)
    h_old_plane = np.empty(n_ch, dtype=np.float64)

    for n in range(n_z):
        dzn = dz[n]
        total_area_n = 0.0
        m_plane_abs = 0.0
        for i in range(n_ch):
            h_old_plane[i] = enthalpy[n + 1, i]
            total_area_n += area_2d[n, i]
            m_plane_abs += abs(mass_flow[n + 1, i])
            if enthalpy[n + 1, i] <= 0.0:
                enthalpy[n + 1, i] = enthalpy[n, i]
        g_plane = m_plane_abs / max(total_area_n, 1e-12)

        for _ in range(max_gs_iter):
            for c in range(n_colors):
                c_start = color_ptr[c]
                c_end = color_ptr[c + 1]
                for k in prange(c_start, c_end):
                    i = color_nodes[k]
                    if is_transient:
                        vol = area_2d[n, i] * dzn
                        m_in_pos = mass_flow[n, i] if mass_flow[n, i] > 0.0 else 0.0
                        diag = m_in_pos + vol * density_old[n + 1, i] * inv_dt
                        rhs = (
                            m_in_pos * enthalpy[n, i]
                            + linear_power[n, i] * dzn
                            + vol * density_old[n + 1, i] * enthalpy_old[n + 1, i] * inv_dt
                            + vol * (pressure[n, i] - pressure_old[n, i]) * inv_dt
                        )
                    else:
                        diag = mass_flow[n + 1, i]
                        rhs = mass_flow[n, i] * enthalpy[n, i] + linear_power[n, i] * dzn

                    for idx in range(ch_gap_ptr[i], ch_gap_ptr[i + 1]):
                        g = ch_gap_indices[idx]
                        s = ch_gap_sign[idx]
                        ii = gap_from[g]
                        jj = gap_to[g]
                        nb = jj if i == ii else ii
                        w = cross_flow[n + 1, g]
                        g_bar = 0.5 * (
                            abs(mass_flow[n + 1, ii]) / area_2d[n, ii]
                            + abs(mass_flow[n + 1, jj]) / area_2d[n, jj]
                        )
                        beta_eff = (
                            beta_mixing * gap_beta_mult[g] + beta_grid_add[n, g]
                        ) * theta_mix_gap[n, g]
                        w_turb = beta_eff * g_bar * gap_width_2d[n, g]
                        if use_vane_thermal:
                            c_swirl_s = vane_swirl_divfree[n, g]
                            w += c_swirl_s * g_plane
                            c_disp_s = abs(vane_force_coeff[n, g] * gap_width_2d[n, g] - c_swirl_s)
                            w_turb += 0.5 * c_disp_s * g_bar
                        w_out = s * w
                        diag += dzn * w_turb
                        rhs += dzn * w_turb * enthalpy[n + 1, nb]
                        dh_vd = dh_eq_vd_gap[n, g]
                        if dh_vd != 0.0:
                            rhs += dzn * s * w_turb * dh_vd
                        if is_transient:
                            if w_out < 0.0:
                                w_in = -w_out
                                diag += dzn * w_in
                                rhs += dzn * w_in * enthalpy[n + 1, nb]
                        else:
                            if w_out >= 0.0:
                                diag += dzn * w_out
                            else:
                                rhs += dzn * (-w_out) * enthalpy[n + 1, nb]

                    h_new = rhs / max(diag, 1e-12)
                    if not math.isfinite(h_new):
                        diff_ch[i] = math.nan
                        enthalpy[n + 1, i] = math.nan
                    else:
                        diff_ch[i] = abs(h_new - enthalpy[n + 1, i]) / max(abs(h_new), 1.0)
                        enthalpy[n + 1, i] = h_new

            max_step = 0.0
            for i in range(n_ch):
                d = diff_ch[i]
                if not math.isfinite(d):
                    return math.nan
                if d > max_step:
                    max_step = d
            if max_step < tol_gs:
                break

        for i in range(n_ch):
            if not math.isfinite(enthalpy[n + 1, i]):
                return math.nan
            rel = abs(enthalpy[n + 1, i] - h_old_plane[i]) / max(abs(enthalpy[n + 1, i]), 1.0)
            if rel > max_dh_rel:
                max_dh_rel = rel

    return max_dh_rel


@njit(cache=True)
def _compute_transient_mass_source_2d_kernel(
    dz: np.ndarray,
    area_2d: np.ndarray,
    density: np.ndarray,
    density_old: np.ndarray,
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    void_fraction: np.ndarray,
    rho_tab: np.ndarray,
    h_f_tab: np.ndarray,
    h_g_tab: np.ndarray,
    rho_f_tab: np.ndarray,
    rho_g_tab: np.ndarray,
    p_min: float,
    dp: float,
    h_min: float,
    dh: float,
    inv_dt: float,
    two_phase: bool,
    use_comp: bool,
    mass_accum: np.ndarray,
    d_comp: np.ndarray,
) -> None:
    n_z = dz.shape[0]
    n_ch = area_2d.shape[1]
    dp_fd = max(100.0, 0.25 * dp)
    p_max = p_min + dp * float(rho_f_tab.shape[0] - 1)
    for n in range(n_z):
        dzn = dz[n]
        for i in range(n_ch):
            vol = area_2d[n, i] * dzn
            mass_accum[n, i] = vol * (density[n + 1, i] - density_old[n + 1, i]) * inv_dt
            if use_comp:
                p_cur = pressure[n, i]
                p_lo = max(p_min, p_cur - dp_fd)
                p_hi = min(p_max, p_cur + dp_fd)
                dp_span = p_hi - p_lo
                if dp_span > 1.0:
                    h_cur = enthalpy[n + 1, i]
                    r_lo_l = _interp_bilinear(rho_tab, p_lo, h_cur, p_min, dp, h_min, dh)
                    r_hi_l = _interp_bilinear(rho_tab, p_hi, h_cur, p_min, dp, h_min, dh)
                    drho_dp = (r_hi_l - r_lo_l) / dp_span
                    al = void_fraction[n + 1, i] if two_phase else 0.0
                    if two_phase and al > 1.0e-6:
                        hf_lo = interp_1d(h_f_tab, p_lo, p_min, dp)
                        hg_lo = interp_1d(h_g_tab, p_lo, p_min, dp)
                        rf_lo = interp_1d(rho_f_tab, p_lo, p_min, dp)
                        rg_lo = interp_1d(rho_g_tab, p_lo, p_min, dp)
                        hf_hi = interp_1d(h_f_tab, p_hi, p_min, dp)
                        hg_hi = interp_1d(h_g_tab, p_hi, p_min, dp)
                        rf_hi = interp_1d(rho_f_tab, p_hi, p_min, dp)
                        rg_hi = interp_1d(rho_g_tab, p_hi, p_min, dp)
                        x_lo = min(1.0, max(0.0, (h_cur - hf_lo) / max(hg_lo - hf_lo, 1.0)))
                        x_hi = min(1.0, max(0.0, (h_cur - hf_hi) / max(hg_hi - hf_hi, 1.0)))
                        if x_lo > 0.0 or x_hi > 0.0:
                            r_lo = 1.0 / (x_lo / max(rg_lo, 1e-6) + (1.0 - x_lo) / max(rf_lo, 1e-6))
                            r_hi = 1.0 / (x_hi / max(rg_hi, 1e-6) + (1.0 - x_hi) / max(rf_hi, 1e-6))
                            drho_2p = (r_hi - r_lo) / dp_span
                            if drho_2p > drho_dp:
                                drho_dp = drho_2p
                    if drho_dp < 0.0:
                        drho_dp = 0.0
                    d_comp[n, i] = vol * drho_dp * inv_dt
                else:
                    d_comp[n, i] = 0.0
            else:
                d_comp[n, i] = 0.0


@njit(cache=True, parallel=True)
def _compute_transient_mass_source_2d_kernel_parallel(
    dz: np.ndarray,
    area_2d: np.ndarray,
    density: np.ndarray,
    density_old: np.ndarray,
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    void_fraction: np.ndarray,
    rho_tab: np.ndarray,
    h_f_tab: np.ndarray,
    h_g_tab: np.ndarray,
    rho_f_tab: np.ndarray,
    rho_g_tab: np.ndarray,
    p_min: float,
    dp: float,
    h_min: float,
    dh: float,
    inv_dt: float,
    two_phase: bool,
    use_comp: bool,
    mass_accum: np.ndarray,
    d_comp: np.ndarray,
) -> None:
    n_z = dz.shape[0]
    n_ch = area_2d.shape[1]
    dp_fd = max(100.0, 0.25 * dp)
    p_max = p_min + dp * float(rho_f_tab.shape[0] - 1)
    for i in prange(n_ch):
        for n in range(n_z):
            dzn = dz[n]
            vol = area_2d[n, i] * dzn
            mass_accum[n, i] = vol * (density[n + 1, i] - density_old[n + 1, i]) * inv_dt
            if use_comp:
                p_cur = pressure[n, i]
                p_lo = max(p_min, p_cur - dp_fd)
                p_hi = min(p_max, p_cur + dp_fd)
                dp_span = p_hi - p_lo
                if dp_span > 1.0:
                    h_cur = enthalpy[n + 1, i]
                    r_lo_l = _interp_bilinear(rho_tab, p_lo, h_cur, p_min, dp, h_min, dh)
                    r_hi_l = _interp_bilinear(rho_tab, p_hi, h_cur, p_min, dp, h_min, dh)
                    drho_dp = (r_hi_l - r_lo_l) / dp_span
                    al = void_fraction[n + 1, i] if two_phase else 0.0
                    if two_phase and al > 1.0e-6:
                        hf_lo = interp_1d(h_f_tab, p_lo, p_min, dp)
                        hg_lo = interp_1d(h_g_tab, p_lo, p_min, dp)
                        rf_lo = interp_1d(rho_f_tab, p_lo, p_min, dp)
                        rg_lo = interp_1d(rho_g_tab, p_lo, p_min, dp)
                        hf_hi = interp_1d(h_f_tab, p_hi, p_min, dp)
                        hg_hi = interp_1d(h_g_tab, p_hi, p_min, dp)
                        rf_hi = interp_1d(rho_f_tab, p_hi, p_min, dp)
                        rg_hi = interp_1d(rho_g_tab, p_hi, p_min, dp)
                        x_lo = min(1.0, max(0.0, (h_cur - hf_lo) / max(hg_lo - hf_lo, 1.0)))
                        x_hi = min(1.0, max(0.0, (h_cur - hf_hi) / max(hg_hi - hf_hi, 1.0)))
                        if x_lo > 0.0 or x_hi > 0.0:
                            r_lo = 1.0 / (x_lo / max(rg_lo, 1e-6) + (1.0 - x_lo) / max(rf_lo, 1e-6))
                            r_hi = 1.0 / (x_hi / max(rg_hi, 1e-6) + (1.0 - x_hi) / max(rf_hi, 1e-6))
                            drho_2p = (r_hi - r_lo) / dp_span
                            if drho_2p > drho_dp:
                                drho_dp = drho_2p
                    if drho_dp < 0.0:
                        drho_dp = 0.0
                    d_comp[n, i] = vol * drho_dp * inv_dt
                else:
                    d_comp[n, i] = 0.0
            else:
                d_comp[n, i] = 0.0


@njit(cache=True)
def _check_transient_envelope_2d_kernel(
    mass_flow: np.ndarray,
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    h_g_tab: np.ndarray,
    p_min: float,
    dp: float,
    two_phase: bool,
) -> tuple[bool, float, bool, float]:
    n_planes, n_ch = mass_flow.shape
    has_rev = False
    min_m = 0.0
    has_sup = False
    max_dh_sup = 0.0
    for n in range(n_planes):
        for i in range(n_ch):
            m = mass_flow[n, i]
            if m < -1.0e-9:
                has_rev = True
                if m < min_m:
                    min_m = m
            if two_phase:
                h_g = interp_1d(h_g_tab, pressure[n, i], p_min, dp)
                dh_sup = enthalpy[n, i] - h_g
                if dh_sup > 1.0e-3:
                    has_sup = True
                    if dh_sup > max_dh_sup:
                        max_dh_sup = dh_sup
    return has_rev, min_m, has_sup, max_dh_sup


@njit(cache=True)
def _validate_blockage_topology_2d(
    n_ch: int,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    ch_gap_ptr: np.ndarray,
    ch_gap_indices: np.ndarray,
    inlet_blocked: np.ndarray,
    outlet_blocked: np.ndarray,
) -> tuple[bool, bool]:
    visited = np.zeros(n_ch, dtype=np.int8)
    queue = np.empty(n_ch, dtype=np.int32)
    for start in range(n_ch):
        if visited[start] != 0:
            continue
        head = 0
        tail = 0
        queue[tail] = start
        tail += 1
        visited[start] = 1
        has_open_in = False
        has_open_out = False
        while head < tail:
            u = queue[head]
            head += 1
            if inlet_blocked[u] == 0:
                has_open_in = True
            if outlet_blocked[u] == 0:
                has_open_out = True
            for idx in range(ch_gap_ptr[u], ch_gap_ptr[u + 1]):
                g = ch_gap_indices[idx]
                ii = gap_from[g]
                jj = gap_to[g]
                nb = jj if u == ii else ii
                if visited[nb] == 0:
                    visited[nb] = 1
                    queue[tail] = nb
                    tail += 1
        if not has_open_in or not has_open_out:
            return has_open_in, has_open_out
    return True, True


def _compute_k_grid_eff_2d(
    area_2d: np.ndarray,
    dh_2d: np.ndarray,
    geom_k_grid: np.ndarray,
    mass_flow: np.ndarray,
    viscosity: np.ndarray,
    friction_fn: FrictionKernel,
    dyn_grids: tuple[tuple[Callable[..., float], Any], ...],
    k_grid_buf: np.ndarray,
    use_parallel: bool = False,
) -> np.ndarray:
    if not dyn_grids:
        return geom_k_grid
    k_grid_buf[:, :] = geom_k_grid
    kern = (
        _accumulate_dynamic_grid_k_2d_kernel_parallel
        if use_parallel
        else _accumulate_dynamic_grid_k_2d_kernel
    )
    for grid_kernel, grid_params in dyn_grids:
        kern(
            area_2d, dh_2d, mass_flow, viscosity, friction_fn, grid_params, grid_kernel, k_grid_buf
        )
    return k_grid_buf


def _choose_linear_solver(geom: SubchannelGeometry, area_2d: np.ndarray, config: SolverConfig) -> str:
    n_unknowns = geom.n_z * geom.n_ch
    lin_mode = config.linear_solver.strip().lower()
    if lin_mode not in ("auto", "direct", "pcg_ssor", "pcg_2level", "pcg_pyamg"):
        raise ValueError(f"Invalid linear_solver: '{config.linear_solver}'.")
    if lin_mode != "auto":
        return lin_mode
    area_ratio = float(np.max(area_2d) / max(float(np.min(area_2d)), 1e-18))
    if n_unknowns <= 1024:
        return "direct"
    if geom.n_ch >= 256 or n_unknowns > 4096 or area_ratio > 5.0 or geom.coarse_group.size == geom.n_ch:
        return "pcg_2level"
    return "pcg_ssor"


def solve_steady_state_deformed(
    geom: SubchannelGeometry,
    state: SubchannelState,
    fluid: FluidTable2D,
    config: SolverConfig,
    *,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, float]:
    """Solve steady-state SIMPLE for 2D axially deformed geometry."""
    with local_thread_context(
        config.num_threads,
        threading_layer=config.threading_layer,
        guard_blas=config.guard_blas_threads,
    ):
        return _solve_steady_state_deformed_impl(
            geom,
            state,
            fluid,
            config,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )


def _solve_steady_state_deformed_impl(
    geom: SubchannelGeometry,
    state: SubchannelState,
    fluid: FluidTable2D,
    config: SolverConfig,
    *,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, float]:
    """Inner steady-state SIMPLE solver for 2D axially deformed geometry."""
    t_solve_start = time.perf_counter()
    n_z = geom.n_z
    n_ch = geom.n_ch
    n_unknowns = n_z * n_ch

    inlet_mode = config.inlet_bc_mode.strip().lower()
    if inlet_mode not in ("mass_flow", "uniform_pressure"):
        raise ValueError(f"Invalid inlet_bc_mode: '{config.inlet_bc_mode}'.")

    area_2d = geom.effective_area_2d()
    wetted_2d = geom.effective_wetted_perim_2d()
    heated_2d = geom.effective_heated_perim_2d()
    dh_2d = geom.effective_dh_2d()
    gap_w_2d = geom.effective_gap_width_2d()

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
        raise ValueError("All subchannels are blocked at the inlet.")
    if np.any(geom.inlet_blocked != 0):
        state.mass_flow[0, ~open_inlet_mask] = 0.0
        open_sum = float(np.sum(state.mass_flow[0, open_inlet_mask]))
        if open_sum > 0.0:
            state.mass_flow[0, open_inlet_mask] *= m_tot_target / open_sum
        else:
            area_open = area_2d[0, open_inlet_mask]
            state.mass_flow[0, open_inlet_mask] = m_tot_target * (area_open / float(np.sum(area_open)))
    if np.any(geom.outlet_blocked != 0):
        state.mass_flow[-1, geom.outlet_blocked != 0] = 0.0

    use_plenum_mode = inlet_mode == "uniform_pressure" and n_open_inlet >= 2
    m_avg_open = m_tot_target / float(n_open_inlet)

    p_out = state.pressure[-1, :].copy()
    for n in range(n_z):
        if np.all(state.pressure[n, :] == 0.0):
            state.pressure[n, :] = p_out
    for n in range(1, n_z + 1):
        if np.all(state.mass_flow[n, :] == 0.0):
            state.mass_flow[n, :] = state.mass_flow[0, :]
        if np.all(state.enthalpy[n, :] == 0.0):
            state.enthalpy[n, :] = state.enthalpy[0, :]

    closures = resolve_solver_closures(config)
    dyn_grids = resolve_dynamic_grid_kernels(geom)
    use_tp_mixing = closures.use_tp_mixing
    use_void_drift = closures.use_void_drift
    use_vane_momentum = closures.use_vane_momentum
    use_vane_thermal = closures.use_vane_thermal
    use_parallel = bool(config.parallel and n_ch >= max(1, int(config.min_channels_parallel)))
    eff_solver = _choose_linear_solver(geom, area_2d, config)
    coarse_topo = (
        build_coarse_topology(
            n_ch, geom.gap_from, geom.gap_to, geom.ch_gap_ptr, geom.ch_gap_indices, geom.coarse_group
        )
        if eff_solver == "pcg_2level"
        else None
    )
    color_ptr: np.ndarray | None = None
    color_nodes: np.ndarray | None = None
    if use_parallel:
        color_ptr, color_nodes = build_graph_coloring_kernel(
            n_ch, geom.gap_from, geom.gap_to, geom.ch_gap_ptr, geom.ch_gap_indices
        )
    amg_cache: dict[str, Any] = {}

    viscosity = np.empty((n_z + 1, n_ch), dtype=np.float64)
    k_grid_eff_buf = np.empty((n_z, n_ch), dtype=np.float64)
    phi2_wall = np.ones((n_z, n_ch), dtype=np.float64)
    phi2_grid = np.ones((n_z, n_ch), dtype=np.float64)
    phi2_out = np.ones(n_ch, dtype=np.float64)
    theta_mix_gap = np.ones((n_z, geom.n_gap), dtype=np.float64)
    dh_eq_vd_gap = np.zeros((n_z, geom.n_gap), dtype=np.float64)
    d_in = np.zeros(n_ch, dtype=np.float64)
    empty_2d = np.empty((0, 0), dtype=np.float64)

    p_scale = max(float(np.mean(p_out)), 1.0)
    p_plenum = float(np.mean(p_out))
    plenum_initialized = False
    res_p = math.inf
    res_h = math.inf
    res_m = math.inf
    res_plenum = 0.0
    converged = False
    used_direct_fallback = False
    pyamg_fallback_count = 0
    n_iter = 0
    has_divfree_swirl = bool(
        use_vane_momentum and geom.n_gap > 0 and np.any(geom.vane_swirl_divfree != 0.0)
    )
    g_bulk_ref = float(
        np.sum(np.abs(state.mass_flow[0, :])) / max(float(np.sum(area_2d[0, :])), 1.0e-12)
    )

    t_iter_start = time.perf_counter()
    for it in range(1, config.max_outer_iter + 1):
        if cancel_event is not None and cancel_event.is_set():
            raise SimulationCancelledError(
                f"Simulation interrupted by the user at SIMPLE iteration {it - 1}."
            )
        n_iter = it

        if config.two_phase:
            tp_kernel_2d = (
                _update_two_phase_properties_2d_kernel_parallel
                if use_parallel
                else _update_two_phase_properties_2d_kernel
            )
            tp_kernel_2d(
                area_2d, dh_2d, heated_2d,
                state.pressure, state.enthalpy, state.mass_flow, state.linear_power,
                state.density, state.temperature, viscosity,
                state.quality_eq, state.quality_flow, state.void_fraction,
                phi2_wall, phi2_grid, phi2_out,
                fluid.rho, fluid.temp, fluid.mu, fluid.k, fluid.cp,
                fluid.t_sat, fluid.h_f, fluid.h_g, fluid.rho_f, fluid.rho_g,
                fluid.mu_f, fluid.mu_g, fluid.sigma,
                fluid.p_min, fluid.dp, fluid.h_min, fluid.dh,
                config.gravity, closures.void_fn, closures.subcool_fn, closures.phi2_fn,
            )
            if use_tp_mixing and geom.n_gap > 0:
                _update_two_phase_mixing_2d_kernel(
                    area_2d, dh_2d, geom.gap_from, geom.gap_to,
                    state.pressure, state.mass_flow, state.quality_flow,
                    fluid.rho_f, fluid.rho_g, fluid.mu_f,
                    fluid.p_min, fluid.dp, config.gravity, config.beus_theta_m,
                    closures.tp_mix_fn, theta_mix_gap,
                )
            if use_void_drift and geom.n_gap > 0:
                _update_void_drift_2d_kernel(
                    area_2d, geom.gap_from, geom.gap_to,
                    state.pressure, state.enthalpy, state.mass_flow, state.void_fraction,
                    fluid.h_f, fluid.h_g, fluid.rho_f, fluid.rho_g,
                    fluid.p_min, fluid.dp, config.void_drift_km, 1.0 if it == 1 else 0.4,
                    closures.vd_fn, dh_eq_vd_gap,
                )
        else:
            sp_kernel_2d = (
                _update_properties_2d_kernel_parallel
                if use_parallel
                else _update_properties_2d_kernel
            )
            sp_kernel_2d(
                state.pressure, state.enthalpy, state.density, state.temperature, viscosity,
                fluid.rho, fluid.temp, fluid.mu, fluid.p_min, fluid.dp, fluid.h_min, fluid.dh,
            )

        k_grid_eff = _compute_k_grid_eff_2d(
            area_2d, dh_2d, geom.k_grid, state.mass_flow, viscosity,
            closures.friction_fn, dyn_grids, k_grid_eff_buf, use_parallel=use_parallel,
        )
        mom_kernel_2d = (
            _momentum_predictor_2d_kernel_parallel
            if use_parallel
            else _momentum_predictor_2d_kernel
        )
        d_ax, d_lat, res_m = mom_kernel_2d(
            geom.dz, area_2d, dh_2d, k_grid_eff,
            geom.beta_grid_add, geom.vane_force_coeff, geom.vane_swirl_divfree,
            geom.gap_from, geom.gap_to, gap_w_2d, geom.gap_length,
            geom.gap_k_mult, geom.gap_beta_mult, geom.outlet_k_loss, geom.outlet_blocked,
            geom.ch_gap_ptr, geom.ch_gap_indices, geom.ch_gap_sign,
            state.pressure, state.mass_flow, state.cross_flow, state.density, viscosity,
            phi2_wall, phi2_grid, phi2_out, theta_mix_gap,
            closures.friction_fn,
            config.beta_mixing, config.k_lateral, config.f_turb_momentum, config.gravity,
            config.relax_axial_flow, config.relax_crossflow,
            use_vane_momentum, has_divfree_swirl, g_bulk_ref,
            0.0, empty_2d, empty_2d, False,
        )

        active_plenum = use_plenum_mode and it >= 2
        if active_plenum:
            if not plenum_initialized:
                area_open = area_2d[0, open_inlet_mask]
                g0_open = state.mass_flow[0, open_inlet_mask] / area_open
                dp0_open = (
                    0.5 * geom.inlet_k_loss[open_inlet_mask] * g0_open * np.abs(g0_open)
                    / np.maximum(state.density[0, open_inlet_mask], 1e-12)
                )
                p_plenum = float(
                    np.sum(area_open * (state.pressure[0, open_inlet_mask] + dp0_open))
                    / np.sum(area_open)
                )
                plenum_initialized = True
            max_r_in = _inlet_plenum_predictor_2d_kernel(
                area_2d[0, :], geom.inlet_k_loss, geom.inlet_blocked,
                state.pressure, state.mass_flow, state.density, d_ax,
                p_plenum, config.relax_inlet_flow, m_avg_open, d_in,
            )
            res_plenum = max_r_in / p_scale
        else:
            d_in.fill(0.0)
            res_plenum = 0.0

        pcg_tol = (
            1e-12
            if (it >= 8 and res_p < 5e-4 and res_h < 5e-4 and (not use_plenum_mode or res_plenum < 5e-4))
            or it >= config.max_outer_iter - 3
            else 1e-7
        )

        p_plenum_prime = 0.0
        lin_ok = False
        if eff_solver == "direct":
            p_prime, p_plenum_prime = solve_pressure_correction_direct(
                geom.dz, geom.gap_from, geom.gap_to,
                geom.ch_gap_ptr, geom.ch_gap_indices, geom.ch_gap_sign,
                state.mass_flow, state.cross_flow, d_ax, d_lat,
                active_plenum, d_in, m_tot_target,
            )
            lin_ok = True
        elif eff_solver == "pcg_pyamg":
            p_prime, p_plenum_prime, lin_ok = solve_pressure_correction_pyamg(
                geom.dz, geom.gap_from, geom.gap_to,
                geom.ch_gap_ptr, geom.ch_gap_indices, geom.ch_gap_sign,
                state.mass_flow, state.cross_flow, d_ax, d_lat,
                active_plenum, d_in, m_tot_target,
                tol_rel=pcg_tol, amg_cache=amg_cache, cancel_event=cancel_event,
            )
            if not lin_ok:
                pyamg_fallback_count += 1
                if coarse_topo is None:
                    coarse_topo = build_coarse_topology(
                        n_ch, geom.gap_from, geom.gap_to, geom.ch_gap_ptr, geom.ch_gap_indices, geom.coarse_group
                    )
                grp_fb, n_grp_fb, c_from_fb, c_to_fb, gap_to_cgap_fb = coarse_topo
                p_prime, p_plenum_prime, lin_ok = solve_pressure_correction_2level(
                    geom.dz, geom.gap_from, geom.gap_to,
                    geom.ch_gap_ptr, geom.ch_gap_indices, geom.ch_gap_sign,
                    state.mass_flow, state.cross_flow, d_ax, d_lat,
                    active_plenum, d_in, m_tot_target,
                    grp_fb, n_grp_fb, c_from_fb, c_to_fb, gap_to_cgap_fb,
                    tol_rel=pcg_tol, max_iter=500, cancel_event=cancel_event,
                )
        elif eff_solver == "pcg_2level" and coarse_topo is not None:
            grp, n_grp, c_from, c_to, gap_to_cgap = coarse_topo
            p_prime, p_plenum_prime, lin_ok = solve_pressure_correction_2level(
                geom.dz, geom.gap_from, geom.gap_to,
                geom.ch_gap_ptr, geom.ch_gap_indices, geom.ch_gap_sign,
                state.mass_flow, state.cross_flow, d_ax, d_lat,
                active_plenum, d_in, m_tot_target,
                grp, n_grp, c_from, c_to, gap_to_cgap,
                tol_rel=pcg_tol, cancel_event=cancel_event,
            )
        else:
            p_prime, p_plenum_prime, lin_ok = solve_pressure_correction_pcg_ssor_kernel(
                geom.dz, geom.gap_from, geom.gap_to,
                geom.ch_gap_ptr, geom.ch_gap_indices, geom.ch_gap_sign,
                state.mass_flow, state.cross_flow, d_ax, d_lat,
                active_plenum, d_in, m_tot_target,
            )

        if not lin_ok and n_unknowns <= config.direct_solver_max_unknowns:
            used_direct_fallback = True
            p_prime, p_plenum_prime = solve_pressure_correction_direct(
                geom.dz, geom.gap_from, geom.gap_to,
                geom.ch_gap_ptr, geom.ch_gap_indices, geom.ch_gap_sign,
                state.mass_flow, state.cross_flow, d_ax, d_lat,
                active_plenum, d_in, m_tot_target,
            )

        if active_plenum:
            p_plenum += config.relax_pressure * p_plenum_prime

        max_dp = _apply_pressure_correction_2d_kernel(
            geom.dz, geom.gap_from, geom.gap_to,
            state.pressure, state.mass_flow, state.cross_flow, d_ax, d_lat,
            p_prime, config.relax_pressure, active_plenum, d_in, geom.inlet_blocked, p_plenum_prime,
        )
        res_p = max_dp / p_scale

        if use_parallel and color_ptr is not None and color_nodes is not None:
            res_h = _solve_energy_implicit_2d_kernel_colored_parallel(
                geom.dz, area_2d, geom.gap_from, geom.gap_to, gap_w_2d, geom.gap_beta_mult,
                geom.ch_gap_ptr, geom.ch_gap_indices, geom.ch_gap_sign,
                color_ptr, color_nodes,
                geom.beta_grid_add, geom.vane_force_coeff, geom.vane_swirl_divfree,
                state.mass_flow, state.cross_flow, state.linear_power, state.enthalpy,
                empty_2d, empty_2d, state.pressure, empty_2d,
                theta_mix_gap, dh_eq_vd_gap, config.beta_mixing, use_vane_thermal,
                0.0, False, 250, 1.0e-13,
            )
        else:
            res_h = _solve_energy_implicit_2d_kernel(
                geom.dz, area_2d, geom.gap_from, geom.gap_to, gap_w_2d, geom.gap_beta_mult,
                geom.ch_gap_ptr, geom.ch_gap_indices, geom.ch_gap_sign,
                geom.beta_grid_add, geom.vane_force_coeff, geom.vane_swirl_divfree,
                state.mass_flow, state.cross_flow, state.linear_power, state.enthalpy,
                empty_2d, empty_2d, state.pressure, empty_2d,
                theta_mix_gap, dh_eq_vd_gap, config.beta_mixing, use_vane_thermal,
                0.0, False, 250, 1.0e-13,
            )

        plenum_converged = (not use_plenum_mode) or (it >= 4 and res_plenum < config.tol_pressure)
        iter_converged = bool(
            it >= 3 and res_p < config.tol_pressure and res_h < config.tol_enthalpy and plenum_converged
        )
        if progress_callback is not None:
            progress_callback(
                {
                    "iteration": it,
                    "max_outer_iter": config.max_outer_iter,
                    "res_pressure": float(res_p),
                    "res_enthalpy": float(res_h),
                    "res_momentum": float(res_m),
                    "res_plenum": float(res_plenum),
                    "use_plenum": bool(use_plenum_mode),
                    "lin_ok": bool(lin_ok),
                    "eff_solver": eff_solver,
                    "pyamg_fallback_count": pyamg_fallback_count,
                    "used_direct_fallback": bool(used_direct_fallback),
                    "elapsed_s": time.perf_counter() - t_solve_start,
                    "converged": iter_converged,
                    "n_unknowns": n_unknowns,
                }
            )
        if iter_converged:
            converged = True
            break

    iter_elapsed_s = time.perf_counter() - t_iter_start

    if config.two_phase:
        tp_post = (
            _update_two_phase_properties_2d_kernel_parallel
            if use_parallel
            else _update_two_phase_properties_2d_kernel
        )
        tp_post(
            area_2d, dh_2d, heated_2d,
            state.pressure, state.enthalpy, state.mass_flow, state.linear_power,
            state.density, state.temperature, viscosity,
            state.quality_eq, state.quality_flow, state.void_fraction,
            phi2_wall, phi2_grid, phi2_out,
            fluid.rho, fluid.temp, fluid.mu, fluid.k, fluid.cp,
            fluid.t_sat, fluid.h_f, fluid.h_g, fluid.rho_f, fluid.rho_g,
            fluid.mu_f, fluid.mu_g, fluid.sigma,
            fluid.p_min, fluid.dp, fluid.h_min, fluid.dh,
            config.gravity, closures.void_fn, closures.subcool_fn, closures.phi2_fn,
        )
        dnbr_post = _compute_dnbr_2d_kernel_parallel if use_parallel else _compute_dnbr_2d_kernel
        dnbr_post(
            geom.dz, area_2d, dh_2d, wetted_2d, heated_2d, geom.k_grid,
            state.pressure, state.enthalpy, state.mass_flow, state.quality_eq, state.linear_power,
            geom.grid_tdc_eff, geom.f_chf_grid_override,
            fluid.h_f, fluid.h_g, fluid.p_min, fluid.dp,
            closures.chf_fn, config.epri_cold_wall, config.epri_grid_factor,
            state.chf, state.dnbr, state.f_chf_grid,
        )
    else:
        sp_post = _update_properties_2d_kernel_parallel if use_parallel else _update_properties_2d_kernel
        sp_post(
            state.pressure, state.enthalpy, state.density, state.temperature, viscosity,
            fluid.rho, fluid.temp, fluid.mu, fluid.p_min, fluid.dp, fluid.h_min, fluid.dh,
        )
        _compute_f_chf_grid_2d_kernel(
            area_2d, state.mass_flow, geom.grid_tdc_eff, geom.f_chf_grid_override, state.f_chf_grid
        )

    k_grid_eff = _compute_k_grid_eff_2d(
        area_2d, dh_2d, geom.k_grid, state.mass_flow, viscosity,
        closures.friction_fn, dyn_grids, k_grid_eff_buf, use_parallel=use_parallel,
    )
    diag_post = (
        _compute_hydraulic_diagnostics_2d_kernel_parallel
        if use_parallel
        else _compute_hydraulic_diagnostics_2d_kernel
    )
    diag_post(
        geom.dz, area_2d, dh_2d, k_grid_eff,
        geom.inlet_k_loss, geom.inlet_blocked, geom.outlet_k_loss, geom.outlet_blocked,
        state.pressure, state.mass_flow, state.density, viscosity,
        phi2_wall, phi2_grid, phi2_out, closures.friction_fn,
        state.axial_velocity, state.pressure_drop_total, state.pressure_drop_local,
        state.pressure_drop_friction, state.loss_coeff_local, state.loss_coeff_cum, state.k_grid_eff,
    )
    _compute_hot_channel_factors_2d_kernel(
        geom.dz, heated_2d, state.enthalpy, state.mass_flow, state.linear_power,
        state.f_delta_h, state.f_q, state.f_radial,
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
        "used_direct_fallback": 1.0 if used_direct_fallback else 0.0,
        "pyamg_fallback_count": float(pyamg_fallback_count),
        "converged": 1.0 if converged else 0.0,
        "f_delta_h": float(np.max(state.f_delta_h[-1, :])),
        "f_q": float(np.max(state.f_q)),
        "f_radial_max": float(np.max(state.f_radial)),
        "max_velocity": float(np.max(state.axial_velocity)),
        "delta_p_core": float(np.mean(state.pressure_drop_total[-1, :])),
        "k_loss_total_mean": float(np.mean(state.loss_coeff_cum[-1, :])),
        "iterative_solve_time_s": float(iter_elapsed_s),
        "solve_time_s": float(time.perf_counter() - t_solve_start),
    }
    if config.two_phase:
        metrics["max_void"] = float(np.max(state.void_fraction))
        metrics["min_dnbr"] = float(np.min(state.dnbr))
    return metrics


def solve_transient_step_deformed(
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
    """Solve one Backward Euler transient step for 2D axially deformed geometry."""
    with local_thread_context(
        config.num_threads,
        threading_layer=config.threading_layer,
        guard_blas=config.guard_blas_threads,
    ):
        return _solve_transient_step_deformed_impl(
            geom,
            state,
            state_old,
            fluid,
            config,
            dt,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )


def _solve_transient_step_deformed_impl(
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
    """Inner Backward Euler transient step for 2D axially deformed geometry."""
    if dt <= 0.0 or not np.isfinite(dt):
        raise ValueError(f"dt must be finite and > 0 s, got {dt}.")
    t_solve_start = time.perf_counter()
    inv_dt = 1.0 / float(dt)
    n_z = geom.n_z
    n_ch = geom.n_ch
    n_unknowns = n_z * n_ch

    inlet_mode = config.inlet_bc_mode.strip().lower()
    if inlet_mode not in ("mass_flow", "uniform_pressure"):
        raise ValueError(f"Invalid inlet_bc_mode: '{config.inlet_bc_mode}'.")

    area_2d = geom.effective_area_2d()
    wetted_2d = geom.effective_wetted_perim_2d()
    heated_2d = geom.effective_heated_perim_2d()
    dh_2d = geom.effective_dh_2d()
    gap_w_2d = geom.effective_gap_width_2d()
    vol = geom.dz[:, None] * area_2d

    m_tot_target = float(np.sum(state.mass_flow[0, :]))
    if m_tot_target <= 0.0:
        raise ValueError("Total inlet mass flow rate must be strictly positive.")
    open_inlet_mask = geom.inlet_blocked == 0
    n_open_inlet = int(np.sum(open_inlet_mask))
    if n_open_inlet == 0:
        raise ValueError("All subchannels are blocked at the inlet.")
    if np.any(geom.inlet_blocked != 0):
        state.mass_flow[0, ~open_inlet_mask] = 0.0
        open_sum = float(np.sum(state.mass_flow[0, open_inlet_mask]))
        if open_sum > 0.0:
            state.mass_flow[0, open_inlet_mask] *= m_tot_target / open_sum
        else:
            area_open = area_2d[0, open_inlet_mask]
            state.mass_flow[0, open_inlet_mask] = m_tot_target * (area_open / float(np.sum(area_open)))
    if np.any(geom.outlet_blocked != 0):
        state.mass_flow[-1, geom.outlet_blocked != 0] = 0.0

    use_plenum_mode = inlet_mode == "uniform_pressure" and n_open_inlet >= 2
    m_avg_open = m_tot_target / float(n_open_inlet)

    p_out = state.pressure[-1, :].copy()
    p_scale = max(float(np.mean(p_out)), 1.0)
    closures = resolve_solver_closures(config)
    dyn_grids = resolve_dynamic_grid_kernels(geom)
    use_tp_mixing = closures.use_tp_mixing
    use_void_drift = closures.use_void_drift
    use_vane_momentum = closures.use_vane_momentum
    use_vane_thermal = closures.use_vane_thermal
    use_parallel = bool(config.parallel and n_ch >= max(1, int(config.min_channels_parallel)))
    eff_solver = _choose_linear_solver(geom, area_2d, config)
    coarse_topo = (
        build_coarse_topology(
            n_ch, geom.gap_from, geom.gap_to, geom.ch_gap_ptr, geom.ch_gap_indices, geom.coarse_group
        )
        if eff_solver == "pcg_2level"
        else None
    )
    color_ptr: np.ndarray | None = None
    color_nodes: np.ndarray | None = None
    if use_parallel:
        color_ptr, color_nodes = build_graph_coloring_kernel(
            n_ch, geom.gap_from, geom.gap_to, geom.ch_gap_ptr, geom.ch_gap_indices
        )
    amg_cache: dict[str, Any] = {}

    viscosity = np.empty((n_z + 1, n_ch), dtype=np.float64)
    k_grid_eff_buf = np.empty((n_z, n_ch), dtype=np.float64)
    phi2_wall = np.ones((n_z, n_ch), dtype=np.float64)
    phi2_grid = np.ones((n_z, n_ch), dtype=np.float64)
    phi2_out = np.ones(n_ch, dtype=np.float64)
    theta_mix_gap = np.ones((n_z, geom.n_gap), dtype=np.float64)
    dh_eq_vd_gap = np.zeros((n_z, geom.n_gap), dtype=np.float64)
    d_in = np.zeros(n_ch, dtype=np.float64)
    mass_accum = np.zeros((n_z, n_ch), dtype=np.float64)
    d_comp = np.zeros((n_z, n_ch), dtype=np.float64)
    empty_d_comp = np.empty((0, 0), dtype=np.float64)
    rho_prev = np.ascontiguousarray(state.density, dtype=np.float64).copy()

    if use_plenum_mode:
        area_open = area_2d[0, open_inlet_mask]
        g0_old = state_old.mass_flow[0, open_inlet_mask] / area_open
        dp0_old = (
            0.5 * geom.inlet_k_loss[open_inlet_mask] * g0_old * np.abs(g0_old)
            / np.maximum(state_old.density[0, open_inlet_mask], 1e-12)
        )
        p_plenum = float(
            np.sum(area_open * (state_old.pressure[0, open_inlet_mask] + dp0_old)) / np.sum(area_open)
        )
    else:
        p_plenum = float(np.mean(p_out))

    has_divfree_swirl = bool(
        use_vane_momentum and geom.n_gap > 0 and np.any(geom.vane_swirl_divfree != 0.0)
    )
    g_bulk_ref = float(
        np.sum(np.abs(state.mass_flow[0, :])) / max(float(np.sum(area_2d[0, :])), 1.0e-12)
    )

    max_iters = max(config.max_outer_iter, 60)
    res_p = math.inf
    res_h = math.inf
    res_m = math.inf
    res_rho = math.inf
    res_plenum = 0.0
    mass_err = math.inf
    energy_err = math.inf
    converged = False
    used_direct_fallback = False
    pyamg_fallback_count = 0
    n_iter = 0
    rho_relax = float(np.clip(config.transient_relax_rho, 0.1, 1.0))

    t_iter_start = time.perf_counter()
    for it in range(1, max_iters + 1):
        if cancel_event is not None and cancel_event.is_set():
            raise SimulationCancelledError(
                f"Transient simulation interrupted at iteration {it - 1}."
            )
        n_iter = it
        rho_prev[:, :] = state.density

        if config.two_phase:
            tp_kernel_2d = (
                _update_two_phase_properties_2d_kernel_parallel
                if use_parallel
                else _update_two_phase_properties_2d_kernel
            )
            tp_kernel_2d(
                area_2d, dh_2d, heated_2d,
                state.pressure, state.enthalpy, state.mass_flow, state.linear_power,
                state.density, state.temperature, viscosity,
                state.quality_eq, state.quality_flow, state.void_fraction,
                phi2_wall, phi2_grid, phi2_out,
                fluid.rho, fluid.temp, fluid.mu, fluid.k, fluid.cp,
                fluid.t_sat, fluid.h_f, fluid.h_g, fluid.rho_f, fluid.rho_g,
                fluid.mu_f, fluid.mu_g, fluid.sigma,
                fluid.p_min, fluid.dp, fluid.h_min, fluid.dh,
                config.gravity, closures.void_fn, closures.subcool_fn, closures.phi2_fn,
            )
            if rho_relax < 1.0:
                state.density[:, :] = (1.0 - rho_relax) * rho_prev + rho_relax * state.density
            if use_tp_mixing and geom.n_gap > 0:
                _update_two_phase_mixing_2d_kernel(
                    area_2d, dh_2d, geom.gap_from, geom.gap_to,
                    state.pressure, state.mass_flow, state.quality_flow,
                    fluid.rho_f, fluid.rho_g, fluid.mu_f,
                    fluid.p_min, fluid.dp, config.gravity, config.beus_theta_m,
                    closures.tp_mix_fn, theta_mix_gap,
                )
            if use_void_drift and geom.n_gap > 0:
                _update_void_drift_2d_kernel(
                    area_2d, geom.gap_from, geom.gap_to,
                    state.pressure, state.enthalpy, state.mass_flow, state.void_fraction,
                    fluid.h_f, fluid.h_g, fluid.rho_f, fluid.rho_g,
                    fluid.p_min, fluid.dp, config.void_drift_km, 0.5 if it == 1 else 0.35,
                    closures.vd_fn, dh_eq_vd_gap,
                )
        else:
            sp_kernel_2d = (
                _update_properties_2d_kernel_parallel
                if use_parallel
                else _update_properties_2d_kernel
            )
            sp_kernel_2d(
                state.pressure, state.enthalpy, state.density, state.temperature, viscosity,
                fluid.rho, fluid.temp, fluid.mu, fluid.p_min, fluid.dp, fluid.h_min, fluid.dh,
            )

        if not (np.all(np.isfinite(state.density)) and np.all(np.isfinite(state.temperature))):
            res_p = float("nan")
            res_h = float("nan")
            break
        res_rho = float(np.max(np.abs(state.density - rho_prev) / np.maximum(np.abs(state.density), 1.0)))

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

        k_grid_eff = _compute_k_grid_eff_2d(
            area_2d, dh_2d, geom.k_grid, state.mass_flow, viscosity,
            closures.friction_fn, dyn_grids, k_grid_eff_buf, use_parallel=use_parallel,
        )
        mom_kernel_2d = (
            _momentum_predictor_2d_kernel_parallel
            if use_parallel
            else _momentum_predictor_2d_kernel
        )
        d_ax, d_lat, res_m = mom_kernel_2d(
            geom.dz, area_2d, dh_2d, k_grid_eff,
            geom.beta_grid_add, geom.vane_force_coeff, geom.vane_swirl_divfree,
            geom.gap_from, geom.gap_to, gap_w_2d, geom.gap_length,
            geom.gap_k_mult, geom.gap_beta_mult, geom.outlet_k_loss, geom.outlet_blocked,
            geom.ch_gap_ptr, geom.ch_gap_indices, geom.ch_gap_sign,
            state.pressure, state.mass_flow, state.cross_flow, state.density, viscosity,
            phi2_wall, phi2_grid, phi2_out, theta_mix_gap,
            closures.friction_fn,
            config.beta_mixing, config.k_lateral, config.f_turb_momentum, config.gravity,
            config.relax_axial_flow, config.relax_crossflow,
            use_vane_momentum, has_divfree_swirl, g_bulk_ref,
            inv_dt, state_old.mass_flow, state_old.cross_flow, True,
        )

        active_plenum = use_plenum_mode
        if active_plenum:
            max_r_in = _inlet_plenum_predictor_2d_kernel(
                area_2d[0, :], geom.inlet_k_loss, geom.inlet_blocked,
                state.pressure, state.mass_flow, state.density, d_ax,
                p_plenum, config.relax_inlet_flow, m_avg_open, d_in,
            )
            res_plenum = max_r_in / p_scale
        else:
            d_in.fill(0.0)
            res_plenum = 0.0

        mass_src_2d = (
            _compute_transient_mass_source_2d_kernel_parallel
            if use_parallel
            else _compute_transient_mass_source_2d_kernel
        )
        mass_src_2d(
            geom.dz, area_2d, state.density, state_old.density,
            state.pressure, state.enthalpy, state.void_fraction,
            fluid.rho, fluid.h_f, fluid.h_g, fluid.rho_f, fluid.rho_g,
            fluid.p_min, fluid.dp, fluid.h_min, fluid.dh,
            inv_dt, config.two_phase, use_comp, mass_accum, d_comp,
        )
        active_d_comp = d_comp if use_comp else empty_d_comp

        fields_finite = (
            np.all(np.isfinite(state.pressure))
            and np.all(np.isfinite(state.enthalpy))
            and np.all(np.isfinite(state.mass_flow))
            and np.all(np.isfinite(state.density))
            and np.all(np.isfinite(d_ax))
            and np.all(np.isfinite(d_lat))
            and np.all(np.isfinite(mass_accum))
            and np.all(np.isfinite(active_d_comp))
            and bool(np.min(state.pressure) > 0.0)
            and bool(np.max(state.pressure) < 1.0e10)
        )
        if not fields_finite:
            res_p = float("nan")
            res_h = float("nan")
            break

        p_plenum_prime = 0.0
        lin_ok = False
        if eff_solver == "direct":
            try:
                p_prime, p_plenum_prime = solve_pressure_correction_direct(
                    geom.dz, geom.gap_from, geom.gap_to,
                    geom.ch_gap_ptr, geom.ch_gap_indices, geom.ch_gap_sign,
                    state.mass_flow, state.cross_flow, d_ax, d_lat,
                    active_plenum, d_in, m_tot_target,
                    mass_accum=mass_accum, d_comp=active_d_comp,
                )
            except ValueError:
                res_p = float("nan")
                res_h = float("nan")
                break
            lin_ok = True
        elif eff_solver == "pcg_pyamg":
            p_prime, p_plenum_prime, lin_ok = solve_pressure_correction_pyamg(
                geom.dz, geom.gap_from, geom.gap_to,
                geom.ch_gap_ptr, geom.ch_gap_indices, geom.ch_gap_sign,
                state.mass_flow, state.cross_flow, d_ax, d_lat,
                active_plenum, d_in, m_tot_target,
                tol_rel=pcg_tol, amg_cache=amg_cache, cancel_event=cancel_event,
                mass_accum=mass_accum, d_comp=active_d_comp,
            )
            if not lin_ok:
                pyamg_fallback_count += 1
                if coarse_topo is None:
                    coarse_topo = build_coarse_topology(
                        n_ch, geom.gap_from, geom.gap_to, geom.ch_gap_ptr, geom.ch_gap_indices, geom.coarse_group
                    )
                grp_fb, n_grp_fb, c_from_fb, c_to_fb, gap_to_cgap_fb = coarse_topo
                p_prime, p_plenum_prime, lin_ok = solve_pressure_correction_2level(
                    geom.dz, geom.gap_from, geom.gap_to,
                    geom.ch_gap_ptr, geom.ch_gap_indices, geom.ch_gap_sign,
                    state.mass_flow, state.cross_flow, d_ax, d_lat,
                    active_plenum, d_in, m_tot_target,
                    grp_fb, n_grp_fb, c_from_fb, c_to_fb, gap_to_cgap_fb,
                    tol_rel=pcg_tol, max_iter=500, cancel_event=cancel_event,
                    mass_accum=mass_accum, d_comp=active_d_comp,
                )
        elif eff_solver == "pcg_2level" and coarse_topo is not None:
            grp, n_grp, c_from, c_to, gap_to_cgap = coarse_topo
            p_prime, p_plenum_prime, lin_ok = solve_pressure_correction_2level(
                geom.dz, geom.gap_from, geom.gap_to,
                geom.ch_gap_ptr, geom.ch_gap_indices, geom.ch_gap_sign,
                state.mass_flow, state.cross_flow, d_ax, d_lat,
                active_plenum, d_in, m_tot_target,
                grp, n_grp, c_from, c_to, gap_to_cgap,
                tol_rel=pcg_tol, cancel_event=cancel_event,
                mass_accum=mass_accum, d_comp=active_d_comp,
            )
        else:
            p_prime, p_plenum_prime, lin_ok = solve_pressure_correction_pcg_ssor_transient_kernel(
                geom.dz, geom.gap_from, geom.gap_to,
                geom.ch_gap_ptr, geom.ch_gap_indices, geom.ch_gap_sign,
                state.mass_flow, state.cross_flow, d_ax, d_lat,
                active_plenum, d_in, m_tot_target,
                mass_accum, active_d_comp, pcg_tol, 600, 1.45,
            )

        if not lin_ok and n_unknowns <= config.direct_solver_max_unknowns:
            used_direct_fallback = True
            try:
                p_prime, p_plenum_prime = solve_pressure_correction_direct(
                    geom.dz, geom.gap_from, geom.gap_to,
                    geom.ch_gap_ptr, geom.ch_gap_indices, geom.ch_gap_sign,
                    state.mass_flow, state.cross_flow, d_ax, d_lat,
                    active_plenum, d_in, m_tot_target,
                    mass_accum=mass_accum, d_comp=active_d_comp,
                )
            except ValueError:
                res_p = float("nan")
                res_h = float("nan")
                break

        if not (np.all(np.isfinite(p_prime)) and math.isfinite(p_plenum_prime)):
            res_p = float("nan")
            res_h = float("nan")
            break

        if active_plenum:
            p_plenum += config.relax_pressure * p_plenum_prime

        max_dp = _apply_pressure_correction_2d_kernel(
            geom.dz, geom.gap_from, geom.gap_to,
            state.pressure, state.mass_flow, state.cross_flow, d_ax, d_lat,
            p_prime, config.relax_pressure, active_plenum, d_in, geom.inlet_blocked, p_plenum_prime,
        )
        res_p = max_dp / p_scale

        if use_parallel and color_ptr is not None and color_nodes is not None:
            res_h = _solve_energy_implicit_2d_kernel_colored_parallel(
                geom.dz, area_2d, geom.gap_from, geom.gap_to, gap_w_2d, geom.gap_beta_mult,
                geom.ch_gap_ptr, geom.ch_gap_indices, geom.ch_gap_sign,
                color_ptr, color_nodes,
                geom.beta_grid_add, geom.vane_force_coeff, geom.vane_swirl_divfree,
                state.mass_flow, state.cross_flow, state.linear_power, state.enthalpy,
                state_old.density, state_old.enthalpy, state.pressure, state_old.pressure,
                theta_mix_gap, dh_eq_vd_gap, config.beta_mixing, use_vane_thermal,
                inv_dt, True, 250, 1.0e-13,
            )
        else:
            res_h = _solve_energy_implicit_2d_kernel(
                geom.dz, area_2d, geom.gap_from, geom.gap_to, gap_w_2d, geom.gap_beta_mult,
                geom.ch_gap_ptr, geom.ch_gap_indices, geom.ch_gap_sign,
                geom.beta_grid_add, geom.vane_force_coeff, geom.vane_swirl_divfree,
                state.mass_flow, state.cross_flow, state.linear_power, state.enthalpy,
                state_old.density, state_old.enthalpy, state.pressure, state_old.pressure,
                theta_mix_gap, dh_eq_vd_gap, config.beta_mixing, use_vane_thermal,
                inv_dt, True, 250, 1.0e-13,
            )

        if not (
            math.isfinite(res_p)
            and math.isfinite(res_h)
            and np.all(np.isfinite(state.pressure))
            and np.all(np.isfinite(state.enthalpy))
            and np.all(np.isfinite(state.mass_flow))
        ):
            break

        m_acc_tot = float(np.sum(vol * (state.density[1:, :] - state_old.density[1:, :]) * inv_dt))
        m_in_tot = float(np.sum(state.mass_flow[0, :]))
        m_out_tot = float(np.sum(state.mass_flow[-1, :]))
        mass_err = abs(m_acc_tot + m_out_tot - m_in_tot) / max(abs(m_in_tot), 1.0e-30)

        u_acc_tot = float(
            np.sum(
                vol
                * (
                    state.density[1:, :] * state.enthalpy[1:, :]
                    - state_old.density[1:, :] * state_old.enthalpy[1:, :]
                )
                * inv_dt
            )
        )
        vp_tot = float(np.sum(vol * (state.pressure[:-1, :] - state_old.pressure[:-1, :]) * inv_dt))
        e_in_tot = float(np.sum(state.mass_flow[0, :] * state.enthalpy[0, :]))
        e_out_tot = float(np.sum(state.mass_flow[-1, :] * state.enthalpy[-1, :]))
        q_tot = float(np.sum(state.linear_power * geom.dz[:, None]))
        energy_err = abs(u_acc_tot + (e_out_tot - e_in_tot) - vp_tot - q_tot) / max(
            abs(q_tot), abs(e_in_tot), 1.0e-30
        )

        plenum_converged = (not use_plenum_mode) or (it >= 3 and res_plenum < config.tol_pressure)
        iter_converged = bool(
            it >= 3
            and res_p < config.tol_pressure
            and res_h < config.tol_enthalpy
            and res_rho < 1.0e-7
            and plenum_converged
            and mass_err < 1.0e-12
            and energy_err < 1.0e-11
        )
        if progress_callback is not None:
            progress_callback(
                {
                    "iteration": it,
                    "max_outer_iter": max_iters,
                    "res_pressure": float(res_p),
                    "res_enthalpy": float(res_h),
                    "res_momentum": float(res_m),
                    "res_rho": float(res_rho),
                    "res_plenum": float(res_plenum),
                    "use_plenum": bool(use_plenum_mode),
                    "lin_ok": bool(lin_ok),
                    "eff_solver": eff_solver,
                    "pyamg_fallback_count": pyamg_fallback_count,
                    "used_direct_fallback": bool(used_direct_fallback),
                    "elapsed_s": time.perf_counter() - t_solve_start,
                    "converged": iter_converged,
                    "n_unknowns": n_unknowns,
                }
            )
        if iter_converged:
            converged = True
            break

    iter_elapsed_s = time.perf_counter() - t_iter_start

    all_main_finite = bool(
        np.all(np.isfinite(state.pressure))
        and np.all(np.isfinite(state.enthalpy))
        and np.all(np.isfinite(state.mass_flow))
        and np.all(np.isfinite(state.density))
    )
    if not converged and not all_main_finite:
        return {
            "iterations": float(n_iter),
            "res_pressure": float(res_p),
            "res_enthalpy": float(res_h),
            "res_momentum": float(res_m),
            "res_rho": float(res_rho),
            "res_plenum": float(res_plenum),
            "p_plenum_in": float("nan"),
            "used_direct_fallback": 1.0 if used_direct_fallback else 0.0,
            "pyamg_fallback_count": float(pyamg_fallback_count),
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
            "iterative_solve_time_s": float(iter_elapsed_s),
            "solve_time_s": float(time.perf_counter() - t_solve_start),
        }

    has_rev, min_m, has_sup, max_dh_sup = _check_transient_envelope_2d_kernel(
        state.mass_flow, state.pressure, state.enthalpy, fluid.h_g, fluid.p_min, fluid.dp, config.two_phase
    )
    if converged and (has_rev or has_sup):
        if has_rev:
            raise ValueError(
                f"Axial flow reversal detected (min m_dot = {min_m:.4e} kg/s)."
            )
        raise ValueError(
            f"Superheated vapor detected (max h - h_g = {max_dh_sup:.2f} J/kg)."
        )

    if config.two_phase:
        dnbr_tr = _compute_dnbr_2d_kernel_parallel if use_parallel else _compute_dnbr_2d_kernel
        dnbr_tr(
            geom.dz, area_2d, dh_2d, wetted_2d, heated_2d, geom.k_grid,
            state.pressure, state.enthalpy, state.mass_flow, state.quality_eq, state.linear_power,
            geom.grid_tdc_eff, geom.f_chf_grid_override,
            fluid.h_f, fluid.h_g, fluid.p_min, fluid.dp,
            closures.chf_fn, config.epri_cold_wall, config.epri_grid_factor,
            state.chf, state.dnbr, state.f_chf_grid,
        )
    else:
        _compute_f_chf_grid_2d_kernel(
            area_2d, state.mass_flow, geom.grid_tdc_eff, geom.f_chf_grid_override, state.f_chf_grid
        )

    k_grid_eff = _compute_k_grid_eff_2d(
        area_2d, dh_2d, geom.k_grid, state.mass_flow, viscosity,
        closures.friction_fn, dyn_grids, k_grid_eff_buf, use_parallel=use_parallel,
    )
    diag_tr = (
        _compute_hydraulic_diagnostics_2d_kernel_parallel
        if use_parallel
        else _compute_hydraulic_diagnostics_2d_kernel
    )
    diag_tr(
        geom.dz, area_2d, dh_2d, k_grid_eff,
        geom.inlet_k_loss, geom.inlet_blocked, geom.outlet_k_loss, geom.outlet_blocked,
        state.pressure, state.mass_flow, state.density, viscosity,
        phi2_wall, phi2_grid, phi2_out, closures.friction_fn,
        state.axial_velocity, state.pressure_drop_total, state.pressure_drop_local,
        state.pressure_drop_friction, state.loss_coeff_local, state.loss_coeff_cum, state.k_grid_eff,
    )
    _compute_hot_channel_factors_2d_kernel(
        geom.dz, heated_2d, state.enthalpy, state.mass_flow, state.linear_power,
        state.f_delta_h, state.f_q, state.f_radial,
    )
    out_metrics: dict[str, float] = {
        "iterations": float(n_iter),
        "res_pressure": float(res_p),
        "res_enthalpy": float(res_h),
        "res_momentum": float(res_m),
        "res_rho": float(res_rho),
        "res_plenum": float(res_plenum),
        "p_plenum_in": float(
            np.mean(state.pressure[0, open_inlet_mask] + state.pressure_drop_total[0, open_inlet_mask])
        ),
        "used_direct_fallback": 1.0 if used_direct_fallback else 0.0,
        "pyamg_fallback_count": float(pyamg_fallback_count),
        "converged": 1.0 if converged else 0.0,
        "mass_balance_error": float(mass_err),
        "fluid_energy_balance_error": float(energy_err),
        "energy_balance_error": float(energy_err),
        "f_delta_h": float(np.max(state.f_delta_h[-1, :])),
        "f_q": float(np.max(state.f_q)),
        "f_radial_max": float(np.max(state.f_radial)),
        "max_velocity": float(np.max(state.axial_velocity)),
        "delta_p_core": float(np.mean(state.pressure_drop_total[-1, :])),
        "k_loss_total_mean": float(np.mean(state.loss_coeff_cum[-1, :])),
        "has_flow_reversal": 1.0 if has_rev else 0.0,
        "has_superheat": 1.0 if has_sup else 0.0,
        "iterative_solve_time_s": float(iter_elapsed_s),
        "solve_time_s": float(time.perf_counter() - t_solve_start),
    }
    if config.two_phase:
        out_metrics["max_void"] = float(np.max(state.void_fraction))
        out_metrics["min_dnbr"] = float(np.min(state.dnbr))
    return out_metrics
