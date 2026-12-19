from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from numba import njit, prange

from pysubchannel.backends.base import SimulationCancelledError, SolverConfig
from pysubchannel.backends.linear_solvers import (
    build_coarse_topology,
    build_graph_coloring_kernel,
    solve_pressure_correction_2level,
    solve_pressure_correction_direct,
    solve_pressure_correction_pcg_ssor_kernel,
    solve_pressure_correction_pcg_ssor_transient_kernel,
    solve_pressure_correction_pyamg,
)
from pysubchannel.closures.spacer_grids import (
    chun_oh_grid_k_excess,
    rehme_grid_k,
    w3_spacer_factor_tong,
)
from pysubchannel.closures.two_phase import (
    beus_two_phase_mixing_multiplier,
    bowring_levy_quality,
    chf_epri_si,
    chf_westinghouse_w3_si,
    lahey_moody_emvd_enthalpy_offset,
    phi2_muller_steinhagen_heck,
    saha_zuber_levy_quality,
    void_fraction_chexal_lellouche,
    void_fraction_drift_flux,
    void_fraction_hem,
)
from pysubchannel.core.geometry import SubchannelGeometry
from pysubchannel.core.properties import interp_1d
from pysubchannel.core.properties import interp_bilinear as _interp_bilinear
from pysubchannel.core.state import FluidTable2D, SubchannelState


@njit(cache=True)
def _darcy_friction(re: float) -> float:
    """Correlação de McAdams (turbulento) / Poiseuille (laminar)."""
    if re < 2300.0:
        return 64.0 / max(re, 1.0)
    return 0.184 * (re ** -0.2)


@njit(cache=True)
def _update_properties_kernel(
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
    """Atualiza propriedades monofásicas (rho, T, mu) em todos os planos axiais."""
    n_planes, n_ch = pressure.shape
    for n in range(n_planes):
        for i in range(n_ch):
            p = pressure[n, i]
            h = enthalpy[n, i]
            density[n, i] = _interp_bilinear(rho_tab, p, h, p_min, dp, h_min, dh)
            temperature[n, i] = _interp_bilinear(t_tab, p, h, p_min, dp, h_min, dh)
            viscosity[n, i] = _interp_bilinear(mu_tab, p, h, p_min, dp, h_min, dh)


@njit(cache=True)
def _validate_blockage_topology(
    n_ch: int,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    ch_gap_ptr: np.ndarray,
    ch_gap_indices: np.ndarray,
    inlet_blocked: np.ndarray,
    outlet_blocked: np.ndarray,
    mass_flow_in: np.ndarray,
) -> tuple[bool, bool]:
    """Verifica que todo componente conexo tem ao menos uma entrada ativa e uma saída aberta."""
    visited = np.zeros(n_ch, dtype=np.int8)
    queue = np.empty(n_ch, dtype=np.int32)

    for seed in range(n_ch):
        if visited[seed] != 0:
            continue
        visited[seed] = 1
        head = 0
        tail = 0
        queue[tail] = seed
        tail += 1

        has_open_inlet = False
        has_open_outlet = False

        while head < tail:
            u = queue[head]
            head += 1
            if inlet_blocked[u] == 0 and mass_flow_in[u] >= 0.0:
                has_open_inlet = True
            if outlet_blocked[u] == 0:
                has_open_outlet = True
            for idx in range(ch_gap_ptr[u], ch_gap_ptr[u + 1]):
                g = ch_gap_indices[idx]
                ii = gap_from[g]
                jj = gap_to[g]
                nb = jj if u == ii else ii
                if visited[nb] == 0:
                    visited[nb] = 1
                    queue[tail] = nb
                    tail += 1

        if not has_open_inlet:
            return False, True
        if not has_open_outlet:
            return True, False

    return True, True


@njit(cache=True, parallel=True)
def _update_properties_kernel_parallel(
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
    """Atualiza propriedades monofásicas (rho, T, mu) em paralelo (prange sobre N_ch)."""
    n_planes, n_ch = pressure.shape
    for i in prange(n_ch):
        for n in range(n_planes):
            p = pressure[n, i]
            h = enthalpy[n, i]
            density[n, i] = _interp_bilinear(rho_tab, p, h, p_min, dp, h_min, dh)
            temperature[n, i] = _interp_bilinear(t_tab, p, h, p_min, dp, h_min, dh)
            viscosity[n, i] = _interp_bilinear(mu_tab, p, h, p_min, dp, h_min, dh)


@njit(cache=True)
def _update_two_phase_properties_kernel(
    area: np.ndarray,
    dh_ch: np.ndarray,
    heated_perim: np.ndarray,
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
    void_mode: int,
    subcool_mode: int,
) -> None:
    """Atualiza rho_m, T, x_eq, x, alpha e multiplicadores bifásicos em todos os planos.

    void_mode: 0=hem, 1=drift_flux (Zuber-Findlay), 2=chexal_lellouche (1992).
    subcool_mode: 0=desativado, 1=saha_zuber, 2=bowring.
    """
    n_planes, n_ch = pressure.shape
    n_z = n_planes - 1

    for n in range(n_planes):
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

            cell_idx = n - 1 if n > 0 else 0
            ph_i = heated_perim[i]
            q_flux = linear_power[cell_idx, i] / ph_i if ph_i > 1e-12 else 0.0
            g_flux = abs(mass_flow[n, i]) / area[i]

            if subcool_mode == 2:
                x_true = bowring_levy_quality(
                    x_eq, q_flux, g_flux, p, dh_ch[i], rho_f, cp_l, mu_f, k_l, h_fg
                )
            elif subcool_mode == 1:
                x_true = saha_zuber_levy_quality(
                    x_eq, q_flux, g_flux, dh_ch[i], cp_l, k_l, h_fg
                )
            else:
                x_true = min(1.0, max(0.0, x_eq))
            quality_flow[n, i] = x_true

            if x_true > 0.0:
                if void_mode == 2:
                    alpha = void_fraction_chexal_lellouche(
                        x_true, g_flux, p, dh_ch[i], rho_f, rho_g, mu_f, mu_g, sigma, gravity
                    )
                elif void_mode == 1:
                    alpha = void_fraction_drift_flux(x_true, g_flux, rho_f, rho_g, sigma, gravity)
                else:
                    alpha = void_fraction_hem(x_true, rho_f, rho_g)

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
                g_mid = 0.5 * (abs(mass_flow[n, i]) + abs(mass_flow[n + 1, i])) / area[i]
                rho_f = interp_1d(rho_f_tab, p_mid, p_min, dp)
                rho_g = interp_1d(rho_g_tab, p_mid, p_min, dp)
                mu_f = interp_1d(mu_f_tab, p_mid, p_min, dp)
                mu_g = interp_1d(mu_g_tab, p_mid, p_min, dp)

                phi2_wall[n, i] = phi2_muller_steinhagen_heck(
                    x_mid, g_mid, dh_ch[i], rho_f, rho_g, mu_f, mu_g
                )
                phi2_grid[n, i] = 1.0 + x_mid * (rho_f / rho_g - 1.0)
            else:
                phi2_wall[n, i] = 1.0
                phi2_grid[n, i] = 1.0


@njit(cache=True, parallel=True)
def _update_two_phase_properties_kernel_parallel(
    area: np.ndarray,
    dh_ch: np.ndarray,
    heated_perim: np.ndarray,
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
    void_mode: int,
    subcool_mode: int,
) -> None:
    """Versão paralela (prange sobre N_ch) da atualização de propriedades bifásicas."""
    n_planes, n_ch = pressure.shape
    n_z = n_planes - 1

    for i in prange(n_ch):
        ai = area[i]
        dhi = dh_ch[i]
        ph_i = heated_perim[i]
        for n in range(n_planes):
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

            cell_idx = n - 1 if n > 0 else 0
            q_flux = linear_power[cell_idx, i] / ph_i if ph_i > 1e-12 else 0.0
            g_flux = abs(mass_flow[n, i]) / ai

            if subcool_mode == 2:
                x_true = bowring_levy_quality(
                    x_eq, q_flux, g_flux, p, dhi, rho_f, cp_l, mu_f, k_l, h_fg
                )
            elif subcool_mode == 1:
                x_true = saha_zuber_levy_quality(x_eq, q_flux, g_flux, dhi, cp_l, k_l, h_fg)
            else:
                x_true = min(1.0, max(0.0, x_eq))
            quality_flow[n, i] = x_true

            if x_true > 0.0:
                if void_mode == 2:
                    alpha = void_fraction_chexal_lellouche(
                        x_true, g_flux, p, dhi, rho_f, rho_g, mu_f, mu_g, sigma, gravity
                    )
                elif void_mode == 1:
                    alpha = void_fraction_drift_flux(x_true, g_flux, rho_f, rho_g, sigma, gravity)
                else:
                    alpha = void_fraction_hem(x_true, rho_f, rho_g)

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
                g_mid = 0.5 * (abs(mass_flow[n, i]) + abs(mass_flow[n + 1, i])) / ai
                rho_f = interp_1d(rho_f_tab, p_mid, p_min, dp)
                rho_g = interp_1d(rho_g_tab, p_mid, p_min, dp)
                mu_f = interp_1d(mu_f_tab, p_mid, p_min, dp)
                mu_g = interp_1d(mu_g_tab, p_mid, p_min, dp)

                phi2_wall[n, i] = phi2_muller_steinhagen_heck(
                    x_mid, g_mid, dhi, rho_f, rho_g, mu_f, mu_g
                )
                phi2_grid[n, i] = 1.0 + x_mid * (rho_f / rho_g - 1.0)
            else:
                phi2_wall[n, i] = 1.0
                phi2_grid[n, i] = 1.0


@njit(cache=True)
def _update_two_phase_mixing_kernel(
    area: np.ndarray,
    dh_ch: np.ndarray,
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
    theta_mix_gap: np.ndarray,
) -> None:
    """Atualiza o multiplicador de mistura turbulenta bifásica de Beus por gap (n_z, n_gap)."""
    n_z, n_gap = theta_mix_gap.shape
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
                    (abs(mass_flow[n, ii]) + abs(mass_flow[n + 1, ii])) / area[ii]
                    + (abs(mass_flow[n, jj]) + abs(mass_flow[n + 1, jj])) / area[jj]
                )
                dh_gap = 0.5 * (dh_ch[ii] + dh_ch[jj])
                rho_f = interp_1d(rho_f_tab, p_gap, p_min, dp)
                rho_g = interp_1d(rho_g_tab, p_gap, p_min, dp)
                mu_f = interp_1d(mu_f_tab, p_gap, p_min, dp)
                theta_mix_gap[n, g] = beus_two_phase_mixing_multiplier(
                    x_gap, g_gap, dh_gap, rho_f, rho_g, mu_f, gravity, theta_m
                )


@njit(cache=True)
def _update_void_drift_kernel(
    area: np.ndarray,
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
    relax_vd: float,
    dh_eq_vd_gap: np.ndarray,
) -> None:
    """Atualiza o termo de deriva de vazio EMVD Delta h_eq^VD por gap (n_z, n_gap)."""
    n_z, n_gap = dh_eq_vd_gap.shape
    for n in range(n_z):
        for g in range(n_gap):
            ii = gap_from[g]
            jj = gap_to[g]
            alpha_i = 0.5 * (void_fraction[n, ii] + void_fraction[n + 1, ii])
            alpha_j = 0.5 * (void_fraction[n, jj] + void_fraction[n + 1, jj])
            if alpha_i <= 0.0 and alpha_j <= 0.0:
                dh_new = 0.0
            else:
                g_i = 0.5 * (mass_flow[n, ii] + mass_flow[n + 1, ii]) / area[ii]
                g_j = 0.5 * (mass_flow[n, jj] + mass_flow[n + 1, jj]) / area[jj]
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
                dh_new = lahey_moody_emvd_enthalpy_offset(
                    alpha_i, alpha_j, g_i, g_j, h_i, h_j, rho_f, rho_g, h_fg, k_m
                )
            dh_eq_vd_gap[n, g] = (1.0 - relax_vd) * dh_eq_vd_gap[n, g] + relax_vd * dh_new


@njit(cache=True)
def _compute_dnbr_kernel(
    dz: np.ndarray,
    area: np.ndarray,
    dh_ch: np.ndarray,
    wetted_perim: np.ndarray,
    heated_perim: np.ndarray,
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
    use_epri: bool,
    epri_cold_wall: bool,
    epri_grid_factor: bool,
    chf_out: np.ndarray,
    dnbr_out: np.ndarray,
    f_chf_grid_out: np.ndarray,
) -> None:
    """Calcula q''_CHF (EPRI-1 ou Westinghouse W-3 × F_s de Tong) e DNBR em SI."""
    n_z, n_ch = linear_power.shape
    for i in range(n_ch):
        ph_i = heated_perim[i]
        pw_i = wetted_perim[i]
        is_cw = epri_cold_wall and (pw_i > ph_i + 1e-9)
        h_in = enthalpy[0, i]
        cum_q = 0.0
        z_heated = 0.0
        k_upstream = 1.0

        for n in range(n_z):
            dzn = dz[n]
            q_flux = linear_power[n, i] / ph_i if ph_i > 1e-12 else 0.0
            p_mid = 0.5 * (pressure[n, i] + pressure[n + 1, i])
            g_mid = 0.5 * (abs(mass_flow[n, i]) + abs(mass_flow[n + 1, i])) / area[i]
            x_mid = 0.5 * (quality_eq[n, i] + quality_eq[n + 1, i])
            h_f = interp_1d(h_f_tab, p_mid, p_min, dp)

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

            f_ovr = f_chf_grid_override[n, i]
            if use_epri:
                h_g = interp_1d(h_g_tab, p_mid, p_min, dp)
                x_in = (h_in - h_f) / max(h_g - h_f, 1.0)
                k_fg = k_upstream if epri_grid_factor else 1.0
                q_chf_base = chf_epri_si(
                    p_mid, g_mid, x_mid, x_in, q_flux, is_cw, y_axial, k_fg
                )
                if f_ovr > 0.0:
                    f_s = f_ovr
                    q_chf = q_chf_base * f_ovr
                else:
                    f_g = min(max(1.3 - 0.3 * k_fg, 0.55), 1.30)
                    f_s = 1.0 / f_g if epri_grid_factor else 1.0
                    q_chf = q_chf_base
                f_chf_grid_out[n, i] = f_s
            else:
                if f_ovr > 0.0:
                    f_s = f_ovr
                else:
                    f_s = w3_spacer_factor_tong(g_mid, grid_tdc_eff[n, i])
                f_chf_grid_out[n, i] = f_s
                q_chf = chf_westinghouse_w3_si(p_mid, g_mid, x_mid, dh_ch[i], h_f, h_in) * f_s

            chf_out[n, i] = q_chf
            dnbr_out[n, i] = q_chf / q_flux if q_flux > 1.0 else 1.0e9


@njit(cache=True, parallel=True)
def _compute_dnbr_kernel_parallel(
    dz: np.ndarray,
    area: np.ndarray,
    dh_ch: np.ndarray,
    wetted_perim: np.ndarray,
    heated_perim: np.ndarray,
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
    use_epri: bool,
    epri_cold_wall: bool,
    epri_grid_factor: bool,
    chf_out: np.ndarray,
    dnbr_out: np.ndarray,
    f_chf_grid_out: np.ndarray,
) -> None:
    """Versão paralela (prange sobre N_ch) do cálculo de CHF e DNBR."""
    n_z, n_ch = linear_power.shape
    for i in prange(n_ch):
        ph_i = heated_perim[i]
        pw_i = wetted_perim[i]
        is_cw = epri_cold_wall and (pw_i > ph_i + 1e-9)
        h_in = enthalpy[0, i]
        cum_q = 0.0
        z_heated = 0.0
        k_upstream = 1.0

        for n in range(n_z):
            dzn = dz[n]
            q_flux = linear_power[n, i] / ph_i if ph_i > 1e-12 else 0.0
            p_mid = 0.5 * (pressure[n, i] + pressure[n + 1, i])
            g_mid = 0.5 * (abs(mass_flow[n, i]) + abs(mass_flow[n + 1, i])) / area[i]
            x_mid = 0.5 * (quality_eq[n, i] + quality_eq[n + 1, i])
            h_f = interp_1d(h_f_tab, p_mid, p_min, dp)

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

            f_ovr = f_chf_grid_override[n, i]
            if use_epri:
                h_g = interp_1d(h_g_tab, p_mid, p_min, dp)
                x_in = (h_in - h_f) / max(h_g - h_f, 1.0)
                k_fg = k_upstream if epri_grid_factor else 1.0
                q_chf_base = chf_epri_si(
                    p_mid, g_mid, x_mid, x_in, q_flux, is_cw, y_axial, k_fg
                )
                if f_ovr > 0.0:
                    f_s = f_ovr
                    q_chf = q_chf_base * f_ovr
                else:
                    f_g = min(max(1.3 - 0.3 * k_fg, 0.55), 1.30)
                    f_s = 1.0 / f_g if epri_grid_factor else 1.0
                    q_chf = q_chf_base
                f_chf_grid_out[n, i] = f_s
            else:
                if f_ovr > 0.0:
                    f_s = f_ovr
                else:
                    f_s = w3_spacer_factor_tong(g_mid, grid_tdc_eff[n, i])
                f_chf_grid_out[n, i] = f_s
                q_chf = chf_westinghouse_w3_si(p_mid, g_mid, x_mid, dh_ch[i], h_f, h_in) * f_s

            chf_out[n, i] = q_chf
            dnbr_out[n, i] = q_chf / q_flux if q_flux > 1.0 else 1.0e9


@njit(cache=True)
def _compute_f_chf_grid_kernel(
    area: np.ndarray,
    mass_flow: np.ndarray,
    grid_tdc_eff: np.ndarray,
    f_chf_grid_override: np.ndarray,
    f_chf_grid_out: np.ndarray,
) -> None:
    """Calcula apenas o fator de espaçador CHF (F_s) em modo monofásico para diagnósticos/VTK."""
    n_z, n_ch = f_chf_grid_out.shape
    for n in range(n_z):
        for i in range(n_ch):
            f_ovr = f_chf_grid_override[n, i]
            if f_ovr > 0.0:
                f_chf_grid_out[n, i] = f_ovr
            else:
                g_mid = 0.5 * (abs(mass_flow[n, i]) + abs(mass_flow[n + 1, i])) / area[i]
                f_chf_grid_out[n, i] = w3_spacer_factor_tong(g_mid, grid_tdc_eff[n, i])


@njit(cache=True)
def _compute_hydraulic_diagnostics_kernel(
    dz: np.ndarray,
    area: np.ndarray,
    dh_ch: np.ndarray,
    k_grid: np.ndarray,
    grid_rehme_eps2: np.ndarray,
    grid_chun_oh_params: np.ndarray,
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
    axial_velocity_out: np.ndarray,
    dp_total_out: np.ndarray,
    dp_local_out: np.ndarray,
    dp_friction_out: np.ndarray,
    loss_coeff_local_out: np.ndarray,
    loss_coeff_cum_out: np.ndarray,
    k_grid_eff_out: np.ndarray,
) -> None:
    """Calcula velocidade axial e perda de carga (incluindo bocais inferior/superior) em SI."""
    n_z = dz.shape[0]
    n_ch = area.shape[0]
    has_chun_oh = grid_chun_oh_params.shape[0] > 0

    for i in range(n_ch):
        ai = area[i]
        k_in = inlet_k_loss[i] if inlet_blocked[i] == 0 else 0.0
        g0 = mass_flow[0, i] / ai
        dp_in = k_in * 0.5 * g0 * abs(g0) / max(density[0, i], 1e-12)
        p_plenum_in = pressure[0, i] + dp_in

        for n in range(n_z + 1):
            axial_velocity_out[n, i] = mass_flow[n, i] / max(density[n, i] * ai, 1e-12)
            dp_total_out[n, i] = p_plenum_in - pressure[n, i]

        dp_friction_out[0, i] = dp_in
        loss_coeff_cum_out[0, i] = k_in
        cum_dp_irr = dp_in
        cum_k = k_in

        for n in range(n_z):
            dzn = dz[n]
            m_mid = 0.5 * (mass_flow[n, i] + mass_flow[n + 1, i])
            rho_mid = 0.5 * (density[n, i] + density[n + 1, i])
            mu_mid = 0.5 * (viscosity[n, i] + viscosity[n + 1, i])
            re = abs(m_mid) * dh_ch[i] / max(ai * mu_mid, 1e-12)
            f_darcy = _darcy_friction(re)
            k_eff = k_grid[n, i] + rehme_grid_k(re, grid_rehme_eps2[n, i])
            if has_chun_oh and grid_chun_oh_params[n, i, 0] > 0.0:
                k_eff += chun_oh_grid_k_excess(
                    re,
                    f_darcy,
                    dh_ch[i],
                    grid_chun_oh_params[n, i, 0],
                    grid_chun_oh_params[n, i, 1],
                    grid_chun_oh_params[n, i, 2],
                    grid_chun_oh_params[n, i, 3],
                    grid_chun_oh_params[n, i, 4],
                    grid_chun_oh_params[n, i, 5],
                    grid_chun_oh_params[n, i, 6],
                    grid_chun_oh_params[n, i, 7],
                    grid_chun_oh_params[n, i, 8],
                    grid_chun_oh_params[n, i, 9],
                )

            k_wall_loc = phi2_wall[n, i] * f_darcy * dzn / dh_ch[i]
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
def _compute_hydraulic_diagnostics_kernel_parallel(
    dz: np.ndarray,
    area: np.ndarray,
    dh_ch: np.ndarray,
    k_grid: np.ndarray,
    grid_rehme_eps2: np.ndarray,
    grid_chun_oh_params: np.ndarray,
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
    axial_velocity_out: np.ndarray,
    dp_total_out: np.ndarray,
    dp_local_out: np.ndarray,
    dp_friction_out: np.ndarray,
    loss_coeff_local_out: np.ndarray,
    loss_coeff_cum_out: np.ndarray,
    k_grid_eff_out: np.ndarray,
) -> None:
    """Versão paralela (prange sobre N_ch) dos diagnósticos hidráulicos axiais."""
    n_z = dz.shape[0]
    n_ch = area.shape[0]
    has_chun_oh = grid_chun_oh_params.shape[0] > 0

    for i in prange(n_ch):
        ai = area[i]
        k_in = inlet_k_loss[i] if inlet_blocked[i] == 0 else 0.0
        g0 = mass_flow[0, i] / ai
        dp_in = k_in * 0.5 * g0 * abs(g0) / max(density[0, i], 1e-12)
        p_plenum_in = pressure[0, i] + dp_in

        for n in range(n_z + 1):
            axial_velocity_out[n, i] = mass_flow[n, i] / max(density[n, i] * ai, 1e-12)
            dp_total_out[n, i] = p_plenum_in - pressure[n, i]

        dp_friction_out[0, i] = dp_in
        loss_coeff_cum_out[0, i] = k_in
        cum_dp_irr = dp_in
        cum_k = k_in

        for n in range(n_z):
            dzn = dz[n]
            m_mid = 0.5 * (mass_flow[n, i] + mass_flow[n + 1, i])
            rho_mid = 0.5 * (density[n, i] + density[n + 1, i])
            mu_mid = 0.5 * (viscosity[n, i] + viscosity[n + 1, i])
            re = abs(m_mid) * dh_ch[i] / max(ai * mu_mid, 1e-12)
            f_darcy = _darcy_friction(re)
            k_eff = k_grid[n, i] + rehme_grid_k(re, grid_rehme_eps2[n, i])
            if has_chun_oh and grid_chun_oh_params[n, i, 0] > 0.0:
                k_eff += chun_oh_grid_k_excess(
                    re,
                    f_darcy,
                    dh_ch[i],
                    grid_chun_oh_params[n, i, 0],
                    grid_chun_oh_params[n, i, 1],
                    grid_chun_oh_params[n, i, 2],
                    grid_chun_oh_params[n, i, 3],
                    grid_chun_oh_params[n, i, 4],
                    grid_chun_oh_params[n, i, 5],
                    grid_chun_oh_params[n, i, 6],
                    grid_chun_oh_params[n, i, 7],
                    grid_chun_oh_params[n, i, 8],
                    grid_chun_oh_params[n, i, 9],
                )

            k_wall_loc = phi2_wall[n, i] * f_darcy * dzn / dh_ch[i]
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
def _compute_hot_channel_factors_kernel(
    dz: np.ndarray,
    heated_perim: np.ndarray,
    enthalpy: np.ndarray,
    mass_flow: np.ndarray,
    linear_power: np.ndarray,
    f_delta_h_out: np.ndarray,
    f_q_out: np.ndarray,
    f_radial_out: np.ndarray,
) -> None:
    """Calcula os fatores de canal quente F_dH(z, i), F_Q(z, i) e F_R(i) dos subcanais."""
    n_z, n_ch = linear_power.shape

    # 1. Entalpia média ponderada pela vazão mássica na entrada (n = 0)
    m0_tot = 0.0
    mh0_tot = 0.0
    q0_tot = 0.0
    for i in range(n_ch):
        m0_tot += mass_flow[0, i]
        mh0_tot += mass_flow[0, i] * enthalpy[0, i]
        q0_tot += linear_power[0, i]
    h0_bar = mh0_tot / max(m0_tot, 1e-12)

    # Limite contínuo z -> 0+ para F_dH no plano de entrada
    if q0_tot > 1e-9 and m0_tot > 1e-12:
        dh_dz_avg = q0_tot / m0_tot
        for i in range(n_ch):
            m_i0 = mass_flow[0, i]
            if m_i0 > 1e-12:
                f_delta_h_out[0, i] = (linear_power[0, i] / m_i0) / dh_dz_avg
            else:
                f_delta_h_out[0, i] = 0.0
    else:
        for i in range(n_ch):
            f_delta_h_out[0, i] = 1.0

    # 2. F_dH(z_n, i) nos planos n = 1 .. n_z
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

    # 3. Fluxo de calor médio do feixe e fatores F_Q(z, i) e F_R(i)
    h_tot = 0.0
    for n in range(n_z):
        h_tot += dz[n]

    q_tot = 0.0
    ph_tot = 0.0
    for i in range(n_ch):
        ph_tot += heated_perim[i]
        for n in range(n_z):
            q_tot += linear_power[n, i] * dz[n]

    a_h_tot = ph_tot * h_tot
    q_flux_avg = q_tot / a_h_tot if a_h_tot > 1e-12 else 0.0

    if q_flux_avg > 1e-9:
        inv_q_avg = 1.0 / q_flux_avg
        for i in range(n_ch):
            ph_i = heated_perim[i]
            if ph_i > 1e-12:
                q_ch_tot = 0.0
                inv_ph_i = 1.0 / ph_i
                for n in range(n_z):
                    q_lin = linear_power[n, i]
                    q_ch_tot += q_lin * dz[n]
                    f_q_out[n, i] = (q_lin * inv_ph_i) * inv_q_avg
                f_radial_out[i] = (q_ch_tot / (ph_i * h_tot)) * inv_q_avg
            else:
                f_radial_out[i] = 0.0
                for n in range(n_z):
                    f_q_out[n, i] = 0.0
    else:
        for i in range(n_ch):
            f_radial_out[i] = 0.0
            for n in range(n_z):
                f_q_out[n, i] = 0.0


def compute_hot_channel_factors(
    geom: SubchannelGeometry,
    state: SubchannelState,
) -> dict[str, float]:
    """Calcula in-place em ``state`` os fatores de canal quente F_dH, F_Q e F_R.

    Retorna um resumo com os valores máximos do elemento.
    """
    _compute_hot_channel_factors_kernel(
        geom.dz,
        geom.heated_perim,
        state.enthalpy,
        state.mass_flow,
        state.linear_power,
        state.f_delta_h,
        state.f_q,
        state.f_radial,
    )
    return {
        "f_delta_h": float(np.max(state.f_delta_h[-1, :])),
        "f_delta_h_channel": float(int(np.argmax(state.f_delta_h[-1, :]))),
        "f_q": float(np.max(state.f_q)),
        "f_radial_max": float(np.max(state.f_radial)),
    }


@njit(cache=True)
def _momentum_predictor_kernel(
    dz: np.ndarray,
    area: np.ndarray,
    dh_ch: np.ndarray,
    k_grid: np.ndarray,
    grid_rehme_eps2: np.ndarray,
    grid_chun_oh_params: np.ndarray,
    beta_grid_add: np.ndarray,
    vane_force_coeff: np.ndarray,
    vane_swirl_divfree: np.ndarray,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    gap_width: np.ndarray,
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
    beta_mixing: float,
    k_lateral: float,
    f_turb_mom: float,
    gravity: float,
    relax_m: float,
    relax_w: float,
    use_vane_momentum: bool,
    has_divfree_swirl: bool,
    g_bulk_ref: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Passo preditor de momento axial e lateral (SIMPLE) + coeficientes d_ax e d_lat."""
    n_z = dz.shape[0]
    n_ch = area.shape[0]
    n_gap = gap_from.shape[0]
    has_chun_oh = grid_chun_oh_params.shape[0] > 0

    d_ax = np.empty((n_z, n_ch), dtype=np.float64)
    d_lat = np.empty((n_z, n_gap), dtype=np.float64)

    m_star = mass_flow.copy()
    w_star = cross_flow.copy()
    max_mom_res = 0.0

    u_ax = np.empty((n_z + 1, n_ch), dtype=np.float64)
    for n in range(n_z + 1):
        for i in range(n_ch):
            u_ax[n, i] = mass_flow[n, i] / max(density[n, i] * area[i], 1e-12)

    # 1. Momento lateral em cada gap g, volume n (armazenado em cross_flow[n+1, g])
    for n in range(n_z):
        dzn = dz[n]
        for g in range(n_gap):
            i = gap_from[g]
            j = gap_to[g]
            sg = gap_width[g]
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
            w_fric_scale = abs(w_old)
            vane_rhs = 0.0
            if use_vane_momentum and has_divfree_swirl:
                w_vane_target = vane_swirl_divfree[n, g] * g_bulk_ref
                w_vane_prev = vane_swirl_divfree[n - 1, g] * g_bulk_ref if n > 0 else 0.0
                if abs(w_vane_target) > w_fric_scale:
                    w_fric_scale = abs(w_vane_target)
                a_fric = (k_lat_g * w_fric_scale) / max(2.0 * rho_donor * sg * lg, 1e-12)
                a_w = max(a_inert + a_fric, 1e-6)
                vane_rhs = (a_inert + a_fric) * w_vane_target - (u_prev * w_vane_prev) / dzn
            else:
                if use_vane_momentum:
                    cv = vane_force_coeff[n, g]
                    if cv != 0.0:
                        g_bar_lat = 0.5 * (
                            abs(mass_flow[n + 1, i]) / area[i]
                            + abs(mass_flow[n + 1, j]) / area[j]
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
                a_w = max(a_inert + a_fric, 1e-6)

            rhs = (sg / lg) * (pressure[n, i] - pressure[n, j]) + (u_prev * w_prev) / dzn + vane_rhs
            w_new = rhs / a_w
            w_star[n + 1, g] = (1.0 - relax_w) * w_old + relax_w * w_new
            d_lat[n, g] = relax_w * (sg / lg) / a_w

    # 2. Momento axial em cada subcanal i, volume n -> n+1
    for n in range(n_z):
        dzn = dz[n]
        is_top = n == n_z - 1
        for i in range(n_ch):
            if is_top and outlet_blocked[i] != 0:
                m_star[n + 1, i] = 0.0
                d_ax[n, i] = 0.0
                continue

            ai = area[i]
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
                    abs(mass_flow[n + 1, ii]) / area[ii]
                    + abs(mass_flow[n + 1, jj]) / area[jj]
                )
                beta_eff = (
                    beta_mixing * gap_beta_mult[g] + beta_grid_add[n, g]
                ) * theta_mix_gap[n, g]
                w_turb = beta_eff * g_bar * gap_width[g]

                c_turb = dzn * f_turb_mom * w_turb
                a_lat += c_turb * inv_rho_a
                rhs_lat += c_turb * u_ax[n + 1, nb]

                if w_out >= 0.0:
                    a_lat += dzn * w_out * inv_rho_a
                else:
                    rhs_lat += dzn * (-w_out) * u_ax[n + 1, nb]

            m_mid = 0.5 * (m_in + m_old)
            re = abs(m_mid) * dh_ch[i] / max(ai * mu_mid, 1e-12)
            f_darcy = _darcy_friction(re)
            k_eff = k_grid[n, i] + rehme_grid_k(re, grid_rehme_eps2[n, i])
            if has_chun_oh and grid_chun_oh_params[n, i, 0] > 0.0:
                k_eff += chun_oh_grid_k_excess(
                    re,
                    f_darcy,
                    dh_ch[i],
                    grid_chun_oh_params[n, i, 0],
                    grid_chun_oh_params[n, i, 1],
                    grid_chun_oh_params[n, i, 2],
                    grid_chun_oh_params[n, i, 3],
                    grid_chun_oh_params[n, i, 4],
                    grid_chun_oh_params[n, i, 5],
                    grid_chun_oh_params[n, i, 6],
                    grid_chun_oh_params[n, i, 7],
                    grid_chun_oh_params[n, i, 8],
                    grid_chun_oh_params[n, i, 9],
                )

            k_fric = (
                0.5 * phi2_wall[n, i] * f_darcy * dzn / dh_ch[i]
                + 0.5 * phi2_grid[n, i] * k_eff
            ) / (rho_mid * ai)

            a_acc = abs(m_old) * inv_rho_a
            a_f = 0.5 * k_fric * abs(m_mid)
            a_out = 0.0
            if is_top and outlet_k_loss[i] > 0.0:
                m_out_scale = max(abs(m_old), 1e-6 * rho_out * ai)
                a_out = 0.5 * phi2_out[i] * outlet_k_loss[i] * m_out_scale * inv_rho_a

            a_m = max(a_acc + a_f + a_lat + a_out, 1e-6)

            dp_force = ai * (pressure[n, i] - pressure[n + 1, i])
            grav_force = rho_mid * gravity * ai * dzn
            inlet_mom = (m_in * abs(m_in)) / max(rho_in * ai, 1e-12)
            fric_in_term = 0.5 * k_fric * abs(m_mid) * m_in

            rhs = dp_force - grav_force + inlet_mom + rhs_lat - fric_in_term
            m_new = rhs / a_m
            res = abs(m_new - m_old) / max(abs(m_old), 1e-9)
            if res > max_mom_res:
                max_mom_res = res

            m_star[n + 1, i] = (1.0 - relax_m) * m_old + relax_m * m_new
            d_ax[n, i] = relax_m * ai / a_m

    for n in range(1, n_z + 1):
        for i in range(n_ch):
            mass_flow[n, i] = m_star[n, i]
        for g in range(n_gap):
            cross_flow[n, g] = w_star[n, g]

    return d_ax, d_lat, max_mom_res


@njit(cache=True, parallel=True)
def _momentum_predictor_kernel_parallel(
    dz: np.ndarray,
    area: np.ndarray,
    dh_ch: np.ndarray,
    k_grid: np.ndarray,
    grid_rehme_eps2: np.ndarray,
    grid_chun_oh_params: np.ndarray,
    beta_grid_add: np.ndarray,
    vane_force_coeff: np.ndarray,
    vane_swirl_divfree: np.ndarray,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    gap_width: np.ndarray,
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
    beta_mixing: float,
    k_lateral: float,
    f_turb_mom: float,
    gravity: float,
    relax_m: float,
    relax_w: float,
    use_vane_momentum: bool,
    has_divfree_swirl: bool,
    g_bulk_ref: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Versão paralela (prange) do preditor de momento axial e lateral."""
    n_z = dz.shape[0]
    n_ch = area.shape[0]
    n_gap = gap_from.shape[0]
    has_chun_oh = grid_chun_oh_params.shape[0] > 0

    d_ax = np.empty((n_z, n_ch), dtype=np.float64)
    d_lat = np.empty((n_z, n_gap), dtype=np.float64)
    m_star = mass_flow.copy()
    w_star = cross_flow.copy()
    u_ax = np.empty((n_z + 1, n_ch), dtype=np.float64)

    for i in prange(n_ch):
        ai = area[i]
        for n in range(n_z + 1):
            u_ax[n, i] = mass_flow[n, i] / max(density[n, i] * ai, 1e-12)

    for g in prange(n_gap):
        i = gap_from[g]
        j = gap_to[g]
        sg = gap_width[g]
        lg = gap_length[g]
        k_lat_g = k_lateral * gap_k_mult[g]
        sg_lg = sg / lg
        for n in range(n_z):
            dzn = dz[n]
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
                a_w = max(a_inert + a_fric, 1e-6)
                vane_rhs = (a_inert + a_fric) * w_vane_target - (u_prev * w_vane_prev) / dzn
            else:
                if use_vane_momentum:
                    cv = vane_force_coeff[n, g]
                    if cv != 0.0:
                        g_bar_lat = 0.5 * (
                            abs(mass_flow[n + 1, i]) / area[i]
                            + abs(mass_flow[n + 1, j]) / area[j]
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
                            * sg_lg
                        )
                a_fric = (k_lat_g * w_fric_scale) / max(2.0 * rho_donor * sg * lg, 1e-12)
                a_w = max(a_inert + a_fric, 1e-6)

            rhs = sg_lg * (pressure[n, i] - pressure[n, j]) + (u_prev * w_prev) / dzn + vane_rhs
            w_new = rhs / a_w
            w_star[n + 1, g] = (1.0 - relax_w) * w_old + relax_w * w_new
            d_lat[n, g] = relax_w * sg_lg / a_w

    res_ch = np.zeros(n_ch, dtype=np.float64)
    for i in prange(n_ch):
        ai = area[i]
        dhi = dh_ch[i]
        p_start = ch_gap_ptr[i]
        p_end = ch_gap_ptr[i + 1]
        local_max_res = 0.0

        for n in range(n_z):
            is_top = n == n_z - 1
            if is_top and outlet_blocked[i] != 0:
                m_star[n + 1, i] = 0.0
                d_ax[n, i] = 0.0
                continue

            dzn = dz[n]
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
                    abs(mass_flow[n + 1, ii]) / area[ii]
                    + abs(mass_flow[n + 1, jj]) / area[jj]
                )
                beta_eff = (
                    beta_mixing * gap_beta_mult[g] + beta_grid_add[n, g]
                ) * theta_mix_gap[n, g]
                w_turb = beta_eff * g_bar * gap_width[g]

                c_turb = dzn * f_turb_mom * w_turb
                a_lat += c_turb * inv_rho_a
                rhs_lat += c_turb * u_ax[n + 1, nb]

                if w_out >= 0.0:
                    a_lat += dzn * w_out * inv_rho_a
                else:
                    rhs_lat += dzn * (-w_out) * u_ax[n + 1, nb]

            m_mid = 0.5 * (m_in + m_old)
            re = abs(m_mid) * dhi / max(ai * mu_mid, 1e-12)
            f_darcy = _darcy_friction(re)
            k_eff = k_grid[n, i] + rehme_grid_k(re, grid_rehme_eps2[n, i])
            if has_chun_oh and grid_chun_oh_params[n, i, 0] > 0.0:
                k_eff += chun_oh_grid_k_excess(
                    re,
                    f_darcy,
                    dhi,
                    grid_chun_oh_params[n, i, 0],
                    grid_chun_oh_params[n, i, 1],
                    grid_chun_oh_params[n, i, 2],
                    grid_chun_oh_params[n, i, 3],
                    grid_chun_oh_params[n, i, 4],
                    grid_chun_oh_params[n, i, 5],
                    grid_chun_oh_params[n, i, 6],
                    grid_chun_oh_params[n, i, 7],
                    grid_chun_oh_params[n, i, 8],
                    grid_chun_oh_params[n, i, 9],
                )

            k_fric = (
                0.5 * phi2_wall[n, i] * f_darcy * dzn / dhi
                + 0.5 * phi2_grid[n, i] * k_eff
            ) / (rho_mid * ai)

            a_acc = abs(m_old) * inv_rho_a
            a_f = 0.5 * k_fric * abs(m_mid)
            a_out = 0.0
            if is_top and outlet_k_loss[i] > 0.0:
                m_out_scale = max(abs(m_old), 1e-6 * rho_out * ai)
                a_out = 0.5 * phi2_out[i] * outlet_k_loss[i] * m_out_scale * inv_rho_a

            a_m = max(a_acc + a_f + a_lat + a_out, 1e-6)

            dp_force = ai * (pressure[n, i] - pressure[n + 1, i])
            grav_force = rho_mid * gravity * ai * dzn
            inlet_mom = (m_in * abs(m_in)) / max(rho_in * ai, 1e-12)
            fric_in_term = 0.5 * k_fric * abs(m_mid) * m_in

            rhs = dp_force - grav_force + inlet_mom + rhs_lat - fric_in_term
            m_new = rhs / a_m
            res = abs(m_new - m_old) / max(abs(m_old), 1e-9)
            if res > local_max_res:
                local_max_res = res

            m_star[n + 1, i] = (1.0 - relax_m) * m_old + relax_m * m_new
            d_ax[n, i] = relax_m * ai / a_m

        res_ch[i] = local_max_res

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
def _inlet_plenum_predictor_kernel(
    area: np.ndarray,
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
    """Atualiza vazões preditas na entrada m*_0 e sensibilidades d_in para pleno uniforme."""
    n_ch = area.shape[0]
    max_r_in = 0.0
    m_floor = 1e-9 * max(m_avg_open, 1e-6)

    for i in range(n_ch):
        if inlet_blocked[i] != 0:
            mass_flow[0, i] = 0.0
            d_in_out[i] = 0.0
            continue

        ai = area[i]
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
def _apply_pressure_correction_kernel(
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
    """Aplica P' (e P'_plenum opcional) a P, m_dot e w'_g com continuidade exata."""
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
def _solve_energy_implicit_kernel(
    dz: np.ndarray,
    area: np.ndarray,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    gap_width: np.ndarray,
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
    theta_mix_gap: np.ndarray,
    dh_eq_vd_gap: np.ndarray,
    beta_mixing: float,
    use_vane_thermal: bool,
    max_gs_iter: int = 250,
    tol_gs: float = 1e-13,
) -> float:
    """Resolve a equação de energia implícita plano-a-plano via Gauss-Seidel (diagonal dominante)."""
    n_z = dz.shape[0]
    n_ch = area.shape[0]
    max_dh_rel = 0.0

    total_area = 0.0
    for i in range(n_ch):
        total_area += area[i]

    for n in range(n_z):
        dzn = dz[n]
        h_old_plane = enthalpy[n + 1, :].copy()

        m_plane_abs = 0.0
        for i in range(n_ch):
            m_plane_abs += abs(mass_flow[n + 1, i])
            if enthalpy[n + 1, i] <= 0.0:
                enthalpy[n + 1, i] = enthalpy[n, i]
        g_plane = m_plane_abs / max(total_area, 1e-12)

        for _ in range(max_gs_iter):
            max_step = 0.0
            for i in range(n_ch):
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
                        abs(mass_flow[n + 1, ii]) / area[ii]
                        + abs(mass_flow[n + 1, jj]) / area[jj]
                    )
                    beta_eff = (
                        beta_mixing * gap_beta_mult[g] + beta_grid_add[n, g]
                    ) * theta_mix_gap[n, g]
                    w_turb = beta_eff * g_bar * gap_width[g]

                    if use_vane_thermal:
                        c_swirl_s = vane_swirl_divfree[n, g]
                        w += c_swirl_s * g_plane
                        c_disp_s = abs(vane_force_coeff[n, g] * gap_width[g] - c_swirl_s)
                        w_turb += 0.5 * c_disp_s * g_bar

                    w_out = s * w

                    diag += dzn * w_turb
                    rhs += dzn * w_turb * enthalpy[n + 1, nb]
                    dh_vd = dh_eq_vd_gap[n, g]
                    if dh_vd != 0.0:
                        rhs += dzn * s * w_turb * dh_vd

                    if w_out >= 0.0:
                        diag += dzn * w_out
                    else:
                        rhs += dzn * (-w_out) * enthalpy[n + 1, nb]

                h_new = rhs / max(diag, 1e-12)
                diff = abs(h_new - enthalpy[n + 1, i]) / max(abs(h_new), 1.0)
                if diff > max_step:
                    max_step = diff
                enthalpy[n + 1, i] = h_new

            if max_step < tol_gs:
                break

        for i in range(n_ch):
            rel = abs(enthalpy[n + 1, i] - h_old_plane[i]) / max(abs(enthalpy[n + 1, i]), 1.0)
            if rel > max_dh_rel:
                max_dh_rel = rel

    return max_dh_rel


@njit(cache=True, parallel=True)
def _solve_energy_implicit_kernel_colored_parallel(
    dz: np.ndarray,
    area: np.ndarray,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    gap_width: np.ndarray,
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
    theta_mix_gap: np.ndarray,
    dh_eq_vd_gap: np.ndarray,
    beta_mixing: float,
    use_vane_thermal: bool,
    max_gs_iter: int = 250,
    tol_gs: float = 1e-13,
) -> float:
    """Resolve a equação de energia implícita em paralelo via Gauss-Seidel multicolorido."""
    n_z = dz.shape[0]
    n_ch = area.shape[0]
    n_colors = color_ptr.shape[0] - 1
    max_dh_rel = 0.0

    total_area = 0.0
    for i in range(n_ch):
        total_area += area[i]

    step_ch = np.empty(n_ch, dtype=np.float64)
    h_old_plane = np.empty(n_ch, dtype=np.float64)

    for n in range(n_z):
        dzn = dz[n]
        m_plane_abs = 0.0
        for i in prange(n_ch):
            h_old_plane[i] = enthalpy[n + 1, i]
            m_plane_abs += abs(mass_flow[n + 1, i])
            if enthalpy[n + 1, i] <= 0.0:
                enthalpy[n + 1, i] = enthalpy[n, i]
        g_plane = m_plane_abs / max(total_area, 1e-12)

        for _ in range(max_gs_iter):
            for c in range(n_colors):
                c_start = color_ptr[c]
                c_end = color_ptr[c + 1]
                for k in prange(c_start, c_end):
                    i = color_nodes[k]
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
                            abs(mass_flow[n + 1, ii]) / area[ii]
                            + abs(mass_flow[n + 1, jj]) / area[jj]
                        )
                        beta_eff = (
                            beta_mixing * gap_beta_mult[g] + beta_grid_add[n, g]
                        ) * theta_mix_gap[n, g]
                        w_turb = beta_eff * g_bar * gap_width[g]

                        if use_vane_thermal:
                            c_swirl_s = vane_swirl_divfree[n, g]
                            w += c_swirl_s * g_plane
                            c_disp_s = abs(vane_force_coeff[n, g] * gap_width[g] - c_swirl_s)
                            w_turb += 0.5 * c_disp_s * g_bar

                        w_out = s * w

                        diag += dzn * w_turb
                        rhs += dzn * w_turb * enthalpy[n + 1, nb]
                        dh_vd = dh_eq_vd_gap[n, g]
                        if dh_vd != 0.0:
                            rhs += dzn * s * w_turb * dh_vd

                        if w_out >= 0.0:
                            diag += dzn * w_out
                        else:
                            rhs += dzn * (-w_out) * enthalpy[n + 1, nb]

                    h_new = rhs / max(diag, 1e-12)
                    step_ch[i] = abs(h_new - enthalpy[n + 1, i]) / max(abs(h_new), 1.0)
                    enthalpy[n + 1, i] = h_new

            max_step = 0.0
            for i in range(n_ch):
                if step_ch[i] > max_step:
                    max_step = step_ch[i]
            if max_step < tol_gs:
                break

        for i in range(n_ch):
            rel = abs(enthalpy[n + 1, i] - h_old_plane[i]) / max(abs(enthalpy[n + 1, i]), 1.0)
            if rel > max_dh_rel:
                max_dh_rel = rel

    return max_dh_rel


# ==================== KERNELS TRANSIENTES BACKWARD EULER (Onda 4, v0.4.0) ====================


@njit(cache=True)
def _compute_transient_mass_source_kernel(
    dz: np.ndarray,
    area: np.ndarray,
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
    """Calcula termo de acumulação mássica e compressibilidade estabilizada `d_comp`."""
    n_z = dz.shape[0]
    n_ch = area.shape[0]
    dp_fd = max(100.0, 0.25 * dp)
    p_max = p_min + dp * float(rho_f_tab.shape[0] - 1)

    for n in range(n_z):
        dzn = dz[n]
        for i in range(n_ch):
            vol = area[i] * dzn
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
                            r_lo = 1.0 / (
                                x_lo / max(rg_lo, 1e-6) + (1.0 - x_lo) / max(rf_lo, 1e-6)
                            )
                            r_hi = 1.0 / (
                                x_hi / max(rg_hi, 1e-6) + (1.0 - x_hi) / max(rf_hi, 1e-6)
                            )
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
def _compute_transient_mass_source_kernel_parallel(
    dz: np.ndarray,
    area: np.ndarray,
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
    """Versão paralela (prange) de `_compute_transient_mass_source_kernel`."""
    n_z = dz.shape[0]
    n_ch = area.shape[0]
    dp_fd = max(100.0, 0.25 * dp)
    p_max = p_min + dp * float(rho_f_tab.shape[0] - 1)

    for i in prange(n_ch):
        ai = area[i]
        for n in range(n_z):
            vol = ai * dz[n]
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
                            r_lo = 1.0 / (
                                x_lo / max(rg_lo, 1e-6) + (1.0 - x_lo) / max(rf_lo, 1e-6)
                            )
                            r_hi = 1.0 / (
                                x_hi / max(rg_hi, 1e-6) + (1.0 - x_hi) / max(rf_hi, 1e-6)
                            )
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
def _check_transient_envelope_kernel(
    mass_flow: np.ndarray,
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    h_g_tab: np.ndarray,
    p_min: float,
    dp: float,
    two_phase: bool,
) -> tuple[bool, float, bool, float]:
    """Verifica envelope físico v0.4.0 (`m_dot >= 0` e `h <= h_g`)."""
    n_planes, n_ch = mass_flow.shape
    min_m = 0.0
    max_dh_sup = 0.0
    has_rev = False
    has_sup = False
    for n in range(n_planes):
        for i in range(n_ch):
            m_val = mass_flow[n, i]
            if m_val < -1.0e-9:
                has_rev = True
                if m_val < min_m:
                    min_m = m_val
            if two_phase:
                hg = interp_1d(h_g_tab, pressure[n, i], p_min, dp)
                dh_sup = enthalpy[n, i] - hg
                if dh_sup > 1.0e-3:
                    has_sup = True
                    if dh_sup > max_dh_sup:
                        max_dh_sup = dh_sup
    return has_rev, min_m, has_sup, max_dh_sup


@njit(cache=True)
def _momentum_predictor_transient_kernel(
    dz: np.ndarray,
    area: np.ndarray,
    dh_ch: np.ndarray,
    k_grid: np.ndarray,
    grid_rehme_eps2: np.ndarray,
    grid_chun_oh_params: np.ndarray,
    beta_grid_add: np.ndarray,
    vane_force_coeff: np.ndarray,
    vane_swirl_divfree: np.ndarray,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    gap_width: np.ndarray,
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
    mass_flow_old: np.ndarray,
    cross_flow_old: np.ndarray,
    density: np.ndarray,
    viscosity: np.ndarray,
    phi2_wall: np.ndarray,
    phi2_grid: np.ndarray,
    phi2_out: np.ndarray,
    theta_mix_gap: np.ndarray,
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
) -> tuple[np.ndarray, np.ndarray, float]:
    """Preditor de momento axial e lateral Backward Euler implícito (Onda 4, v0.4.0)."""
    n_z = dz.shape[0]
    n_ch = area.shape[0]
    n_gap = gap_from.shape[0]
    has_chun_oh = grid_chun_oh_params.shape[0] > 0

    d_ax = np.empty((n_z, n_ch), dtype=np.float64)
    d_lat = np.empty((n_z, n_gap), dtype=np.float64)
    m_star = mass_flow.copy()
    w_star = cross_flow.copy()
    max_mom_res = 0.0

    u_ax = np.empty((n_z + 1, n_ch), dtype=np.float64)
    for n in range(n_z + 1):
        for i in range(n_ch):
            u_ax[n, i] = mass_flow[n, i] / max(density[n, i] * area[i], 1e-12)

    for n in range(n_z):
        dzn = dz[n]
        for g in range(n_gap):
            i = gap_from[g]
            j = gap_to[g]
            sg = gap_width[g]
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
            w_fric_scale = abs(w_old)
            vane_rhs = 0.0
            if use_vane_momentum and has_divfree_swirl:
                w_vane_target = vane_swirl_divfree[n, g] * g_bulk_ref
                w_vane_prev = vane_swirl_divfree[n - 1, g] * g_bulk_ref if n > 0 else 0.0
                if abs(w_vane_target) > w_fric_scale:
                    w_fric_scale = abs(w_vane_target)
                a_fric = (k_lat_g * w_fric_scale) / max(2.0 * rho_donor * sg * lg, 1e-12)
                a_w = max(a_inert + a_fric + inv_dt, 1e-6)
                vane_rhs = (a_inert + a_fric) * w_vane_target - (u_prev * w_vane_prev) / dzn
            else:
                if use_vane_momentum:
                    cv = vane_force_coeff[n, g]
                    if cv != 0.0:
                        g_bar_lat = 0.5 * (
                            abs(mass_flow[n + 1, i]) / area[i]
                            + abs(mass_flow[n + 1, j]) / area[j]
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
                a_w = max(a_inert + a_fric + inv_dt, 1e-6)

            rhs = (
                (sg / lg) * (pressure[n, i] - pressure[n, j])
                + (u_prev * w_prev) / dzn
                + vane_rhs
                + inv_dt * cross_flow_old[n + 1, g]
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

            ai = area[i]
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
                    abs(mass_flow[n + 1, ii]) / area[ii]
                    + abs(mass_flow[n + 1, jj]) / area[jj]
                )
                beta_eff = (
                    beta_mixing * gap_beta_mult[g] + beta_grid_add[n, g]
                ) * theta_mix_gap[n, g]
                w_turb = beta_eff * g_bar * gap_width[g]

                c_turb = dzn * f_turb_mom * w_turb
                a_lat += c_turb * inv_rho_a
                rhs_lat += c_turb * u_ax[n + 1, nb]
                if w_out >= 0.0:
                    a_lat += dzn * w_out * inv_rho_a
                else:
                    rhs_lat += dzn * (-w_out) * u_ax[n + 1, nb]

            m_mid = 0.5 * (m_in + m_old)
            re = abs(m_mid) * dh_ch[i] / max(ai * mu_mid, 1e-12)
            f_darcy = _darcy_friction(re)
            k_eff = k_grid[n, i] + rehme_grid_k(re, grid_rehme_eps2[n, i])
            if has_chun_oh and grid_chun_oh_params[n, i, 0] > 0.0:
                k_eff += chun_oh_grid_k_excess(
                    re,
                    f_darcy,
                    dh_ch[i],
                    grid_chun_oh_params[n, i, 0],
                    grid_chun_oh_params[n, i, 1],
                    grid_chun_oh_params[n, i, 2],
                    grid_chun_oh_params[n, i, 3],
                    grid_chun_oh_params[n, i, 4],
                    grid_chun_oh_params[n, i, 5],
                    grid_chun_oh_params[n, i, 6],
                    grid_chun_oh_params[n, i, 7],
                    grid_chun_oh_params[n, i, 8],
                    grid_chun_oh_params[n, i, 9],
                )

            k_fric = (
                0.5 * phi2_wall[n, i] * f_darcy * dzn / dh_ch[i]
                + 0.5 * phi2_grid[n, i] * k_eff
            ) / (rho_mid * ai)

            a_acc = abs(m_old) * inv_rho_a
            a_f = 0.5 * k_fric * abs(m_mid)
            a_out = 0.0
            if is_top and outlet_k_loss[i] > 0.0:
                m_out_scale = max(abs(m_old), 1e-6 * rho_out * ai)
                a_out = 0.5 * phi2_out[i] * outlet_k_loss[i] * m_out_scale * inv_rho_a

            a_time = dzn * inv_dt
            a_m = max(a_acc + a_f + a_lat + a_out + a_time, 1e-6)

            dp_force = ai * (pressure[n, i] - pressure[n + 1, i])
            grav_force = rho_mid * gravity * ai * dzn
            inlet_mom = (m_in * abs(m_in)) / max(rho_in * ai, 1e-12)
            fric_in_term = 0.5 * k_fric * abs(m_mid) * m_in

            rhs = (
                dp_force
                - grav_force
                + inlet_mom
                + rhs_lat
                - fric_in_term
                + a_time * mass_flow_old[n + 1, i]
            )
            m_new = rhs / a_m
            res = abs(m_new - m_old) / max(abs(m_old), 1e-9)
            if res > max_mom_res:
                max_mom_res = res

            m_star[n + 1, i] = (1.0 - relax_m) * m_old + relax_m * m_new
            d_ax[n, i] = relax_m * ai / a_m

    for n in range(1, n_z + 1):
        for i in range(n_ch):
            mass_flow[n, i] = m_star[n, i]
        for g in range(n_gap):
            cross_flow[n, g] = w_star[n, g]

    return d_ax, d_lat, max_mom_res


@njit(cache=True, parallel=True)
def _momentum_predictor_transient_kernel_parallel(
    dz: np.ndarray,
    area: np.ndarray,
    dh_ch: np.ndarray,
    k_grid: np.ndarray,
    grid_rehme_eps2: np.ndarray,
    grid_chun_oh_params: np.ndarray,
    beta_grid_add: np.ndarray,
    vane_force_coeff: np.ndarray,
    vane_swirl_divfree: np.ndarray,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    gap_width: np.ndarray,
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
    mass_flow_old: np.ndarray,
    cross_flow_old: np.ndarray,
    density: np.ndarray,
    viscosity: np.ndarray,
    phi2_wall: np.ndarray,
    phi2_grid: np.ndarray,
    phi2_out: np.ndarray,
    theta_mix_gap: np.ndarray,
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
) -> tuple[np.ndarray, np.ndarray, float]:
    """Versão paralela (prange) de `_momentum_predictor_transient_kernel`."""
    n_z = dz.shape[0]
    n_ch = area.shape[0]
    n_gap = gap_from.shape[0]
    has_chun_oh = grid_chun_oh_params.shape[0] > 0

    d_ax = np.empty((n_z, n_ch), dtype=np.float64)
    d_lat = np.empty((n_z, n_gap), dtype=np.float64)
    m_star = mass_flow.copy()
    w_star = cross_flow.copy()
    u_ax = np.empty((n_z + 1, n_ch), dtype=np.float64)

    for i in prange(n_ch):
        ai = area[i]
        for n in range(n_z + 1):
            u_ax[n, i] = mass_flow[n, i] / max(density[n, i] * ai, 1e-12)

    for g in prange(n_gap):
        i = gap_from[g]
        j = gap_to[g]
        sg = gap_width[g]
        lg = gap_length[g]
        k_lat_g = k_lateral * gap_k_mult[g]
        sg_lg = sg / lg
        for n in range(n_z):
            dzn = dz[n]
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
                a_w = max(a_inert + a_fric + inv_dt, 1e-6)
                vane_rhs = (a_inert + a_fric) * w_vane_target - (u_prev * w_vane_prev) / dzn
            else:
                if use_vane_momentum:
                    cv = vane_force_coeff[n, g]
                    if cv != 0.0:
                        g_bar_lat = 0.5 * (
                            abs(mass_flow[n + 1, i]) / area[i]
                            + abs(mass_flow[n + 1, j]) / area[j]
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
                            * sg_lg
                        )
                a_fric = (k_lat_g * w_fric_scale) / max(2.0 * rho_donor * sg * lg, 1e-12)
                a_w = max(a_inert + a_fric + inv_dt, 1e-6)

            rhs = (
                sg_lg * (pressure[n, i] - pressure[n, j])
                + (u_prev * w_prev) / dzn
                + vane_rhs
                + inv_dt * cross_flow_old[n + 1, g]
            )
            w_new = rhs / a_w
            w_star[n + 1, g] = (1.0 - relax_w) * w_old + relax_w * w_new
            d_lat[n, g] = relax_w * sg_lg / a_w

    res_ch = np.zeros(n_ch, dtype=np.float64)
    for i in prange(n_ch):
        ai = area[i]
        dhi = dh_ch[i]
        p_start = ch_gap_ptr[i]
        p_end = ch_gap_ptr[i + 1]
        local_max_res = 0.0
        for n in range(n_z):
            is_top = n == n_z - 1
            if is_top and outlet_blocked[i] != 0:
                m_star[n + 1, i] = 0.0
                d_ax[n, i] = 0.0
                continue
            dzn = dz[n]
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
                    abs(mass_flow[n + 1, ii]) / area[ii]
                    + abs(mass_flow[n + 1, jj]) / area[jj]
                )
                beta_eff = (
                    beta_mixing * gap_beta_mult[g] + beta_grid_add[n, g]
                ) * theta_mix_gap[n, g]
                w_turb = beta_eff * g_bar * gap_width[g]
                c_turb = dzn * f_turb_mom * w_turb
                a_lat += c_turb * inv_rho_a
                rhs_lat += c_turb * u_ax[n + 1, nb]
                if w_out >= 0.0:
                    a_lat += dzn * w_out * inv_rho_a
                else:
                    rhs_lat += dzn * (-w_out) * u_ax[n + 1, nb]

            m_mid = 0.5 * (m_in + m_old)
            re = abs(m_mid) * dhi / max(ai * mu_mid, 1e-12)
            f_darcy = _darcy_friction(re)
            k_eff = k_grid[n, i] + rehme_grid_k(re, grid_rehme_eps2[n, i])
            if has_chun_oh and grid_chun_oh_params[n, i, 0] > 0.0:
                k_eff += chun_oh_grid_k_excess(
                    re,
                    f_darcy,
                    dhi,
                    grid_chun_oh_params[n, i, 0],
                    grid_chun_oh_params[n, i, 1],
                    grid_chun_oh_params[n, i, 2],
                    grid_chun_oh_params[n, i, 3],
                    grid_chun_oh_params[n, i, 4],
                    grid_chun_oh_params[n, i, 5],
                    grid_chun_oh_params[n, i, 6],
                    grid_chun_oh_params[n, i, 7],
                    grid_chun_oh_params[n, i, 8],
                    grid_chun_oh_params[n, i, 9],
                )

            k_fric = (
                0.5 * phi2_wall[n, i] * f_darcy * dzn / dhi + 0.5 * phi2_grid[n, i] * k_eff
            ) / (rho_mid * ai)

            a_acc = abs(m_old) * inv_rho_a
            a_f = 0.5 * k_fric * abs(m_mid)
            a_out = 0.0
            if is_top and outlet_k_loss[i] > 0.0:
                m_out_scale = max(abs(m_old), 1e-6 * rho_out * ai)
                a_out = 0.5 * phi2_out[i] * outlet_k_loss[i] * m_out_scale * inv_rho_a

            a_time = dzn * inv_dt
            a_m = max(a_acc + a_f + a_lat + a_out + a_time, 1e-6)

            dp_force = ai * (pressure[n, i] - pressure[n + 1, i])
            grav_force = rho_mid * gravity * ai * dzn
            inlet_mom = (m_in * abs(m_in)) / max(rho_in * ai, 1e-12)
            fric_in_term = 0.5 * k_fric * abs(m_mid) * m_in
            rhs = (
                dp_force
                - grav_force
                + inlet_mom
                + rhs_lat
                - fric_in_term
                + a_time * mass_flow_old[n + 1, i]
            )
            m_new = rhs / a_m
            res = abs(m_new - m_old) / max(abs(m_old), 1e-9)
            if res > local_max_res:
                local_max_res = res

            m_star[n + 1, i] = (1.0 - relax_m) * m_old + relax_m * m_new
            d_ax[n, i] = relax_m * ai / a_m
        res_ch[i] = local_max_res

    max_mom_res = 0.0
    for i in range(n_ch):
        if res_ch[i] > max_mom_res:
            max_mom_res = res_ch[i]

    for n in range(1, n_z + 1):
        for i in prange(n_ch):
            mass_flow[n, i] = m_star[n, i]
        for g in prange(n_gap):
            cross_flow[n, g] = w_star[n, g]

    return d_ax, d_lat, max_mom_res


@njit(cache=True)
def _solve_energy_implicit_transient_kernel(
    dz: np.ndarray,
    area: np.ndarray,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    gap_width: np.ndarray,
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
    density: np.ndarray,
    pressure: np.ndarray,
    density_old: np.ndarray,
    enthalpy_old: np.ndarray,
    pressure_old: np.ndarray,
    theta_mix_gap: np.ndarray,
    dh_eq_vd_gap: np.ndarray,
    beta_mixing: float,
    use_vane_thermal: bool,
    inv_dt: float,
    max_gs_iter: int = 250,
    tol_gs: float = 1e-13,
) -> float:
    """Resolve equação de energia implícita Backward Euler plano-a-plano via Gauss-Seidel."""
    n_z = dz.shape[0]
    n_ch = area.shape[0]
    max_dh_rel = 0.0

    total_area = 0.0
    for i in range(n_ch):
        total_area += area[i]

    for n in range(n_z):
        dzn = dz[n]
        h_old_plane = enthalpy[n + 1, :].copy()
        m_plane_abs = 0.0
        for i in range(n_ch):
            m_plane_abs += abs(mass_flow[n + 1, i])
            if enthalpy[n + 1, i] <= 0.0:
                enthalpy[n + 1, i] = enthalpy[n, i]
        g_plane = m_plane_abs / max(total_area, 1e-12)

        for _ in range(max_gs_iter):
            max_step = 0.0
            for i in range(n_ch):
                vol = area[i] * dzn
                m_in_pos = mass_flow[n, i] if mass_flow[n, i] > 0.0 else 0.0
                diag = m_in_pos + vol * density_old[n + 1, i] * inv_dt
                rhs = (
                    m_in_pos * enthalpy[n, i]
                    + linear_power[n, i] * dzn
                    + vol * density_old[n + 1, i] * enthalpy_old[n + 1, i] * inv_dt
                    + vol * (pressure[n, i] - pressure_old[n, i]) * inv_dt
                )

                for idx in range(ch_gap_ptr[i], ch_gap_ptr[i + 1]):
                    g = ch_gap_indices[idx]
                    s = ch_gap_sign[idx]
                    ii = gap_from[g]
                    jj = gap_to[g]
                    nb = jj if i == ii else ii

                    w = cross_flow[n + 1, g]
                    g_bar = 0.5 * (
                        abs(mass_flow[n + 1, ii]) / area[ii]
                        + abs(mass_flow[n + 1, jj]) / area[jj]
                    )
                    beta_eff = (
                        beta_mixing * gap_beta_mult[g] + beta_grid_add[n, g]
                    ) * theta_mix_gap[n, g]
                    w_turb = beta_eff * g_bar * gap_width[g]

                    if use_vane_thermal:
                        c_swirl_s = vane_swirl_divfree[n, g]
                        w += c_swirl_s * g_plane
                        c_disp_s = abs(vane_force_coeff[n, g] * gap_width[g] - c_swirl_s)
                        w_turb += 0.5 * c_disp_s * g_bar

                    w_out = s * w
                    diag += dzn * w_turb
                    rhs += dzn * w_turb * enthalpy[n + 1, nb]
                    dh_vd = dh_eq_vd_gap[n, g]
                    if dh_vd != 0.0:
                        rhs += dzn * s * w_turb * dh_vd

                    if w_out < 0.0:
                        w_in = -w_out
                        diag += dzn * w_in
                        rhs += dzn * w_in * enthalpy[n + 1, nb]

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
def _solve_energy_implicit_transient_kernel_colored_parallel(
    dz: np.ndarray,
    area: np.ndarray,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    gap_width: np.ndarray,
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
    density: np.ndarray,
    pressure: np.ndarray,
    density_old: np.ndarray,
    enthalpy_old: np.ndarray,
    pressure_old: np.ndarray,
    theta_mix_gap: np.ndarray,
    dh_eq_vd_gap: np.ndarray,
    beta_mixing: float,
    use_vane_thermal: bool,
    inv_dt: float,
    max_gs_iter: int = 250,
    tol_gs: float = 1e-13,
) -> float:
    """Versão paralela multicolorida de `_solve_energy_implicit_transient_kernel`."""
    n_z = dz.shape[0]
    n_ch = area.shape[0]
    n_colors = color_ptr.shape[0] - 1
    max_dh_rel = 0.0

    total_area = 0.0
    for i in range(n_ch):
        total_area += area[i]

    step_ch = np.empty(n_ch, dtype=np.float64)
    h_old_plane = np.empty(n_ch, dtype=np.float64)

    for n in range(n_z):
        dzn = dz[n]
        m_plane_abs = 0.0
        for i in prange(n_ch):
            h_old_plane[i] = enthalpy[n + 1, i]
            m_plane_abs += abs(mass_flow[n + 1, i])
            if enthalpy[n + 1, i] <= 0.0:
                enthalpy[n + 1, i] = enthalpy[n, i]
        g_plane = m_plane_abs / max(total_area, 1e-12)

        for _ in range(max_gs_iter):
            for c in range(n_colors):
                c_start = color_ptr[c]
                c_end = color_ptr[c + 1]
                for k in prange(c_start, c_end):
                    i = color_nodes[k]
                    vol = area[i] * dzn
                    m_in_pos = mass_flow[n, i] if mass_flow[n, i] > 0.0 else 0.0
                    diag = m_in_pos + vol * density_old[n + 1, i] * inv_dt
                    rhs = (
                        m_in_pos * enthalpy[n, i]
                        + linear_power[n, i] * dzn
                        + vol * density_old[n + 1, i] * enthalpy_old[n + 1, i] * inv_dt
                        + vol * (pressure[n, i] - pressure_old[n, i]) * inv_dt
                    )

                    for idx in range(ch_gap_ptr[i], ch_gap_ptr[i + 1]):
                        g = ch_gap_indices[idx]
                        s = ch_gap_sign[idx]
                        ii = gap_from[g]
                        jj = gap_to[g]
                        nb = jj if i == ii else ii

                        w = cross_flow[n + 1, g]
                        g_bar = 0.5 * (
                            abs(mass_flow[n + 1, ii]) / area[ii]
                            + abs(mass_flow[n + 1, jj]) / area[jj]
                        )
                        beta_eff = (
                            beta_mixing * gap_beta_mult[g] + beta_grid_add[n, g]
                        ) * theta_mix_gap[n, g]
                        w_turb = beta_eff * g_bar * gap_width[g]

                        if use_vane_thermal:
                            c_swirl_s = vane_swirl_divfree[n, g]
                            w += c_swirl_s * g_plane
                            c_disp_s = abs(vane_force_coeff[n, g] * gap_width[g] - c_swirl_s)
                            w_turb += 0.5 * c_disp_s * g_bar

                        w_out = s * w
                        diag += dzn * w_turb
                        rhs += dzn * w_turb * enthalpy[n + 1, nb]
                        dh_vd = dh_eq_vd_gap[n, g]
                        if dh_vd != 0.0:
                            rhs += dzn * s * w_turb * dh_vd

                        if w_out < 0.0:
                            w_in = -w_out
                            diag += dzn * w_in
                            rhs += dzn * w_in * enthalpy[n + 1, nb]

                    h_new = rhs / max(diag, 1e-12)
                    if not math.isfinite(h_new):
                        step_ch[i] = math.nan
                        enthalpy[n + 1, i] = math.nan
                    else:
                        step_ch[i] = abs(h_new - enthalpy[n + 1, i]) / max(abs(h_new), 1.0)
                        enthalpy[n + 1, i] = h_new

            max_step = 0.0
            for i in range(n_ch):
                si = step_ch[i]
                if not math.isfinite(si):
                    return math.nan
                if si > max_step:
                    max_step = si
            if max_step < tol_gs:
                break

        for i in range(n_ch):
            if not math.isfinite(enthalpy[n + 1, i]):
                return math.nan
            rel = abs(enthalpy[n + 1, i] - h_old_plane[i]) / max(abs(enthalpy[n + 1, i]), 1.0)
            if rel > max_dh_rel:
                max_dh_rel = rel

    return max_dh_rel


class NumbaCPUBackend:
    """Backend acessível em Python/Numba usando esquema SIMPLE em malha deslocada."""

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
        if geom.has_axial_deformation:
            from pysubchannel.backends.numba_cpu_deformed import solve_steady_state_deformed

            return solve_steady_state_deformed(
                geom,
                state,
                fluid,
                config,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )
        t_solve_start = time.perf_counter()
        n_z = geom.n_z
        n_ch = geom.n_ch
        n_unknowns = n_z * n_ch

        # Validações de configuração Onda 3
        inlet_mode = config.inlet_bc_mode.strip().lower()
        if inlet_mode not in ("mass_flow", "uniform_pressure"):
            raise ValueError(
                f"inlet_bc_mode inválido: '{config.inlet_bc_mode}'. "
                "Use 'mass_flow' ou 'uniform_pressure'."
            )
        lin_mode = config.linear_solver.strip().lower()
        if lin_mode not in ("auto", "direct", "pcg_ssor", "pcg_2level", "pcg_pyamg"):
            raise ValueError(
                f"linear_solver inválido: '{config.linear_solver}'. "
                "Use 'auto', 'direct', 'pcg_ssor', 'pcg_2level' ou 'pcg_pyamg'."
            )
        if not (0.0 < config.relax_inlet_flow <= 1.0):
            raise ValueError(
                f"relax_inlet_flow deve estar em (0, 1], recebido {config.relax_inlet_flow}."
            )
        if lin_mode == "direct" and n_unknowns > config.direct_solver_max_unknowns:
            raise ValueError(
                f"linear_solver='direct' recusado para {n_unknowns} incógnitas "
                f"(limite direct_solver_max_unknowns={config.direct_solver_max_unknowns}). "
                "Use 'auto', 'pcg_2level' ou 'pcg_pyamg'."
            )

        # Validação topológica de bloqueios totais na entrada e saída
        if np.any(geom.inlet_blocked != 0) or np.any(geom.outlet_blocked != 0):
            in_ok, out_ok = _validate_blockage_topology(
                n_ch,
                geom.gap_from,
                geom.gap_to,
                geom.ch_gap_ptr,
                geom.ch_gap_indices,
                geom.inlet_blocked,
                geom.outlet_blocked,
                state.mass_flow[0, :],
            )
            if not in_ok:
                raise ValueError(
                    "Bloqueio total inválido: componente conectado sem nenhuma entrada aberta."
                )
            if not out_ok:
                raise ValueError(
                    "Bloqueio total inválido: componente conectado sem nenhuma saída aberta."
                )

        # Impõe vazão zero na entrada nos canais totalmente bloqueados, preservando vazão total
        m_tot_target = float(np.sum(state.mass_flow[0, :]))
        if m_tot_target <= 0.0:
            raise ValueError("Vazão mássica total de entrada deve ser estritamente positiva.")
        open_inlet_mask = geom.inlet_blocked == 0
        n_open_inlet = int(np.sum(open_inlet_mask))
        if n_open_inlet == 0:
            raise ValueError("Todos os subcanais estão totalmente bloqueados na entrada.")
        if np.any(geom.inlet_blocked != 0):
            state.mass_flow[0, ~open_inlet_mask] = 0.0
            open_sum = float(np.sum(state.mass_flow[0, open_inlet_mask]))
            if open_sum > 0.0:
                state.mass_flow[0, open_inlet_mask] *= m_tot_target / open_sum
            else:
                area_open = geom.area[open_inlet_mask]
                state.mass_flow[0, open_inlet_mask] = m_tot_target * (
                    area_open / float(np.sum(area_open))
                )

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
        if np.any(geom.outlet_blocked != 0):
            state.mass_flow[-1, geom.outlet_blocked != 0] = 0.0

        viscosity = np.empty((n_z + 1, n_ch), dtype=np.float64)
        phi2_wall = np.ones((n_z, n_ch), dtype=np.float64)
        phi2_grid = np.ones((n_z, n_ch), dtype=np.float64)
        phi2_out = np.ones(n_ch, dtype=np.float64)
        theta_mix_gap = np.ones((n_z, geom.n_gap), dtype=np.float64)
        dh_eq_vd_gap = np.zeros((n_z, geom.n_gap), dtype=np.float64)
        d_in = np.zeros(n_ch, dtype=np.float64)

        void_key = config.void_model.strip().lower()
        if void_key == "chexal_lellouche":
            void_mode = 2
        elif void_key == "drift_flux":
            void_mode = 1
        elif void_key == "hem":
            void_mode = 0
        else:
            raise ValueError(
                f"void_model inválido: '{config.void_model}'. "
                "Use 'chexal_lellouche', 'drift_flux' ou 'hem'."
            )

        subcool_key = config.subcooled_boiling_model.strip().lower()
        if subcool_key not in ("bowring", "saha_zuber"):
            raise ValueError(
                f"subcooled_boiling_model inválido: '{config.subcooled_boiling_model}'. "
                "Use 'bowring' ou 'saha_zuber'."
            )
        if not config.subcooled_boiling:
            subcool_mode = 0
        elif subcool_key == "bowring":
            subcool_mode = 2
        else:
            subcool_mode = 1
        tp_mix_key = config.two_phase_mixing_model.strip().lower()
        if tp_mix_key not in ("beus", "none"):
            raise ValueError(
                f"two_phase_mixing_model inválido: '{config.two_phase_mixing_model}'. "
                "Use 'beus' ou 'none'."
            )
        if config.beus_theta_m < 1.0 or not np.isfinite(config.beus_theta_m):
            raise ValueError(
                f"beus_theta_m inválido: {config.beus_theta_m}. Deve ser finito e >= 1.0."
            )
        use_beus_mixing = tp_mix_key == "beus" and config.beus_theta_m > 1.0
        vd_key = config.void_drift_model.strip().lower()
        if vd_key not in ("none", "lahey_moody"):
            raise ValueError(
                f"void_drift_model inválido: '{config.void_drift_model}'. "
                "Use 'none' ou 'lahey_moody'."
            )
        if config.void_drift_km < 0.0 or not np.isfinite(config.void_drift_km):
            raise ValueError(
                f"void_drift_km inválido: {config.void_drift_km}. Deve ser finito e >= 0.0."
            )
        use_void_drift = vd_key == "lahey_moody" and config.void_drift_km > 0.0
        chf_key = config.chf_model.strip().lower()
        if chf_key not in ("epri", "w3"):
            raise ValueError(
                f"chf_model inválido: '{config.chf_model}'. Use 'epri' ou 'w3'."
            )
        use_epri = chf_key == "epri"
        vane_mode = config.vane_crossflow_mode.strip().lower()
        if vane_mode not in ("momentum", "thermal"):
            raise ValueError(
                f"vane_crossflow_mode inválido: '{config.vane_crossflow_mode}'. "
                "Use 'momentum' ou 'thermal'."
            )
        use_vane_momentum = vane_mode == "momentum"
        use_vane_thermal = vane_mode == "thermal"
        p_scale = max(float(np.mean(p_out)), 1.0)

        # Seleção do solver linear e paralelismo
        use_parallel = bool(config.parallel and n_ch >= 64)
        area_ratio = float(np.max(geom.area) / max(float(np.min(geom.area)), 1e-18))
        if lin_mode == "auto":
            if n_unknowns <= 1024:
                eff_solver = "direct"
            elif (
                n_ch >= 256
                or n_unknowns > 4096
                or area_ratio > 5.0
                or geom.coarse_group.size == n_ch
            ):
                eff_solver = "pcg_2level"
            else:
                eff_solver = "pcg_ssor"
        else:
            eff_solver = lin_mode

        # Pré-computa topologia grossa (para pcg_2level) e coloração do grafo (para energia paralela)
        coarse_topo: (
            tuple[
                np.ndarray,
                int,
                np.ndarray,
                np.ndarray,
                np.ndarray,
            ]
            | None
        ) = None
        if eff_solver == "pcg_2level":
            coarse_topo = build_coarse_topology(
                n_ch,
                geom.gap_from,
                geom.gap_to,
                geom.ch_gap_ptr,
                geom.ch_gap_indices,
                geom.coarse_group,
            )

        color_ptr: np.ndarray | None = None
        color_nodes: np.ndarray | None = None
        if use_parallel:
            color_ptr, color_nodes = build_graph_coloring_kernel(
                n_ch,
                geom.gap_from,
                geom.gap_to,
                geom.ch_gap_ptr,
                geom.ch_gap_indices,
            )

        res_p = 1.0
        res_h = 1.0
        res_m = 1.0
        res_plenum = 0.0
        p_plenum = float(np.mean(p_out))
        plenum_initialized = False
        n_iter = 0
        used_direct_fallback = False
        pyamg_fallback_count = 0
        converged = False
        amg_cache: dict[str, object] = {}
        has_divfree_swirl = bool(
            use_vane_momentum
            and geom.n_gap > 0
            and np.any(geom.vane_swirl_divfree != 0.0)
        )
        g_bulk_ref = float(
            np.sum(np.abs(state.mass_flow[0, :])) / max(float(np.sum(geom.area)), 1.0e-12)
        )

        for it in range(1, config.max_outer_iter + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise SimulationCancelledError(
                    f"Simulação interrompida pelo usuário na iteração SIMPLE {it - 1}."
                )
            n_iter = it

            if config.two_phase:
                tp_kernel = (
                    _update_two_phase_properties_kernel_parallel
                    if use_parallel
                    else _update_two_phase_properties_kernel
                )
                tp_kernel(
                    geom.area,
                    geom.dh,
                    geom.heated_perim,
                    state.pressure,
                    state.enthalpy,
                    state.mass_flow,
                    state.linear_power,
                    state.density,
                    state.temperature,
                    viscosity,
                    state.quality_eq,
                    state.quality_flow,
                    state.void_fraction,
                    phi2_wall,
                    phi2_grid,
                    phi2_out,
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
                    void_mode,
                    subcool_mode,
                )
                if use_beus_mixing and geom.n_gap > 0:
                    _update_two_phase_mixing_kernel(
                        geom.area,
                        geom.dh,
                        geom.gap_from,
                        geom.gap_to,
                        state.pressure,
                        state.mass_flow,
                        state.quality_flow,
                        fluid.rho_f,
                        fluid.rho_g,
                        fluid.mu_f,
                        fluid.p_min,
                        fluid.dp,
                        config.gravity,
                        config.beus_theta_m,
                        theta_mix_gap,
                    )
                if use_void_drift and geom.n_gap > 0:
                    _update_void_drift_kernel(
                        geom.area,
                        geom.gap_from,
                        geom.gap_to,
                        state.pressure,
                        state.enthalpy,
                        state.mass_flow,
                        state.void_fraction,
                        fluid.h_f,
                        fluid.h_g,
                        fluid.rho_f,
                        fluid.rho_g,
                        fluid.p_min,
                        fluid.dp,
                        config.void_drift_km,
                        1.0 if it == 1 else 0.4,
                        dh_eq_vd_gap,
                    )
            else:
                sp_kernel = (
                    _update_properties_kernel_parallel
                    if use_parallel
                    else _update_properties_kernel
                )
                sp_kernel(
                    state.pressure,
                    state.enthalpy,
                    state.density,
                    state.temperature,
                    viscosity,
                    fluid.rho,
                    fluid.temp,
                    fluid.mu,
                    fluid.p_min,
                    fluid.dp,
                    fluid.h_min,
                    fluid.dh,
                )

            mom_kernel = (
                _momentum_predictor_kernel_parallel if use_parallel else _momentum_predictor_kernel
            )
            d_ax, d_lat, res_m = mom_kernel(
                geom.dz,
                geom.area,
                geom.dh,
                geom.k_grid,
                geom.grid_rehme_eps2,
                geom.grid_chun_oh_params,
                geom.beta_grid_add,
                geom.vane_force_coeff,
                geom.vane_swirl_divfree,
                geom.gap_from,
                geom.gap_to,
                geom.gap_width,
                geom.gap_length,
                geom.gap_k_mult,
                geom.gap_beta_mult,
                geom.outlet_k_loss,
                geom.outlet_blocked,
                geom.ch_gap_ptr,
                geom.ch_gap_indices,
                geom.ch_gap_sign,
                state.pressure,
                state.mass_flow,
                state.cross_flow,
                state.density,
                viscosity,
                phi2_wall,
                phi2_grid,
                phi2_out,
                theta_mix_gap,
                config.beta_mixing,
                config.k_lateral,
                config.f_turb_momentum,
                config.gravity,
                config.relax_axial_flow,
                config.relax_crossflow,
                use_vane_momentum,
                has_divfree_swirl,
                g_bulk_ref,
            )

            # Preditor de pleno inferior de pressão uniforme (a partir de it >= 2, após P[0,:] inicializado)
            active_plenum = use_plenum_mode and it >= 2
            if active_plenum:
                if not plenum_initialized:
                    g0_open = state.mass_flow[0, open_inlet_mask] / geom.area[open_inlet_mask]
                    dp0_open = (
                        0.5
                        * geom.inlet_k_loss[open_inlet_mask]
                        * g0_open
                        * np.abs(g0_open)
                        / np.maximum(state.density[0, open_inlet_mask], 1e-12)
                    )
                    area_open = geom.area[open_inlet_mask]
                    p_plenum = float(
                        np.sum(area_open * (state.pressure[0, open_inlet_mask] + dp0_open))
                        / np.sum(area_open)
                    )
                    plenum_initialized = True
                max_r_in = _inlet_plenum_predictor_kernel(
                    geom.area,
                    geom.inlet_k_loss,
                    geom.inlet_blocked,
                    state.pressure,
                    state.mass_flow,
                    state.density,
                    d_ax,
                    p_plenum,
                    config.relax_inlet_flow,
                    m_avg_open,
                    d_in,
                )
                res_plenum = max_r_in / p_scale
            else:
                d_in.fill(0.0)
                res_plenum = 0.0

            # Tolerância adaptativa no PCG: relaxada no transiente inicial, estrita (1e-12) próximo à convergência
            pcg_tol = (
                1e-12
                if (
                    it >= 8
                    and res_p < 5e-4
                    and res_h < 5e-4
                    and (not use_plenum_mode or res_plenum < 5e-4)
                )
                or it >= config.max_outer_iter - 3
                else 1e-7
            )

            # Resolução do sistema SPD de correção de pressão P' (+ pleno opcional)
            p_plenum_prime = 0.0
            lin_ok = False

            if eff_solver == "direct":
                p_prime, p_plenum_prime = solve_pressure_correction_direct(
                    geom.dz,
                    geom.gap_from,
                    geom.gap_to,
                    geom.ch_gap_ptr,
                    geom.ch_gap_indices,
                    geom.ch_gap_sign,
                    state.mass_flow,
                    state.cross_flow,
                    d_ax,
                    d_lat,
                    active_plenum,
                    d_in,
                    m_tot_target,
                )
                lin_ok = True
            elif eff_solver == "pcg_pyamg":
                p_prime, p_plenum_prime, lin_ok = solve_pressure_correction_pyamg(
                    geom.dz,
                    geom.gap_from,
                    geom.gap_to,
                    geom.ch_gap_ptr,
                    geom.ch_gap_indices,
                    geom.ch_gap_sign,
                    state.mass_flow,
                    state.cross_flow,
                    d_ax,
                    d_lat,
                    active_plenum,
                    d_in,
                    m_tot_target,
                    tol_rel=pcg_tol,
                    amg_cache=amg_cache,
                    cancel_event=cancel_event,
                )
                if not lin_ok:
                    # Fallback seguro para PCG 2-níveis antes de tentar direto (evita divergência/explosão RAM)
                    pyamg_fallback_count += 1
                    if coarse_topo is None:
                        coarse_topo = build_coarse_topology(
                            n_ch,
                            geom.gap_from,
                            geom.gap_to,
                            geom.ch_gap_ptr,
                            geom.ch_gap_indices,
                            geom.coarse_group,
                        )
                    grp_fb, n_grp_fb, c_from_fb, c_to_fb, gap_to_cgap_fb = coarse_topo
                    p_prime, p_plenum_prime, lin_ok = solve_pressure_correction_2level(
                        geom.dz,
                        geom.gap_from,
                        geom.gap_to,
                        geom.ch_gap_ptr,
                        geom.ch_gap_indices,
                        geom.ch_gap_sign,
                        state.mass_flow,
                        state.cross_flow,
                        d_ax,
                        d_lat,
                        active_plenum,
                        d_in,
                        m_tot_target,
                        grp_fb,
                        n_grp_fb,
                        c_from_fb,
                        c_to_fb,
                        gap_to_cgap_fb,
                        tol_rel=pcg_tol,
                        max_iter=500,
                        cancel_event=cancel_event,
                    )
            elif eff_solver == "pcg_2level" and coarse_topo is not None:
                grp, n_grp, c_from, c_to, gap_to_cgap = coarse_topo
                p_prime, p_plenum_prime, lin_ok = solve_pressure_correction_2level(
                    geom.dz,
                    geom.gap_from,
                    geom.gap_to,
                    geom.ch_gap_ptr,
                    geom.ch_gap_indices,
                    geom.ch_gap_sign,
                    state.mass_flow,
                    state.cross_flow,
                    d_ax,
                    d_lat,
                    active_plenum,
                    d_in,
                    m_tot_target,
                    grp,
                    n_grp,
                    c_from,
                    c_to,
                    gap_to_cgap,
                    tol_rel=pcg_tol,
                    cancel_event=cancel_event,
                )
                if not lin_ok and n_unknowns > config.direct_solver_max_unknowns:
                    # Retentativa com orçamento ampliado sem jamais cair em SuperLU direto acima do teto
                    p_prime, p_plenum_prime, lin_ok = solve_pressure_correction_2level(
                        geom.dz,
                        geom.gap_from,
                        geom.gap_to,
                        geom.ch_gap_ptr,
                        geom.ch_gap_indices,
                        geom.ch_gap_sign,
                        state.mass_flow,
                        state.cross_flow,
                        d_ax,
                        d_lat,
                        active_plenum,
                        d_in,
                        m_tot_target,
                        grp,
                        n_grp,
                        c_from,
                        c_to,
                        gap_to_cgap,
                        tol_rel=pcg_tol,
                        max_iter=800,
                        cancel_event=cancel_event,
                    )
            else:
                p_prime, p_plenum_prime, lin_ok = solve_pressure_correction_pcg_ssor_kernel(
                    geom.dz,
                    geom.gap_from,
                    geom.gap_to,
                    geom.ch_gap_ptr,
                    geom.ch_gap_indices,
                    geom.ch_gap_sign,
                    state.mass_flow,
                    state.cross_flow,
                    d_ax,
                    d_lat,
                    active_plenum,
                    d_in,
                    m_tot_target,
                )

            if not lin_ok and n_unknowns <= config.direct_solver_max_unknowns:
                used_direct_fallback = True
                p_prime, p_plenum_prime = solve_pressure_correction_direct(
                    geom.dz,
                    geom.gap_from,
                    geom.gap_to,
                    geom.ch_gap_ptr,
                    geom.ch_gap_indices,
                    geom.ch_gap_sign,
                    state.mass_flow,
                    state.cross_flow,
                    d_ax,
                    d_lat,
                    active_plenum,
                    d_in,
                    m_tot_target,
                )

            if active_plenum:
                p_plenum += config.relax_pressure * p_plenum_prime

            max_dp = _apply_pressure_correction_kernel(
                geom.dz,
                geom.gap_from,
                geom.gap_to,
                state.pressure,
                state.mass_flow,
                state.cross_flow,
                d_ax,
                d_lat,
                p_prime,
                config.relax_pressure,
                active_plenum,
                d_in,
                geom.inlet_blocked,
                p_plenum_prime,
            )
            res_p = max_dp / p_scale

            if use_parallel and color_ptr is not None and color_nodes is not None:
                res_h = _solve_energy_implicit_kernel_colored_parallel(
                    geom.dz,
                    geom.area,
                    geom.gap_from,
                    geom.gap_to,
                    geom.gap_width,
                    geom.gap_beta_mult,
                    geom.ch_gap_ptr,
                    geom.ch_gap_indices,
                    geom.ch_gap_sign,
                    color_ptr,
                    color_nodes,
                    geom.beta_grid_add,
                    geom.vane_force_coeff,
                    geom.vane_swirl_divfree,
                    state.mass_flow,
                    state.cross_flow,
                    state.linear_power,
                    state.enthalpy,
                    theta_mix_gap,
                    dh_eq_vd_gap,
                    config.beta_mixing,
                    use_vane_thermal,
                )
            else:
                res_h = _solve_energy_implicit_kernel(
                    geom.dz,
                    geom.area,
                    geom.gap_from,
                    geom.gap_to,
                    geom.gap_width,
                    geom.gap_beta_mult,
                    geom.ch_gap_ptr,
                    geom.ch_gap_indices,
                    geom.ch_gap_sign,
                    geom.beta_grid_add,
                    geom.vane_force_coeff,
                    geom.vane_swirl_divfree,
                    state.mass_flow,
                    state.cross_flow,
                    state.linear_power,
                    state.enthalpy,
                    theta_mix_gap,
                    dh_eq_vd_gap,
                    config.beta_mixing,
                    use_vane_thermal,
                )

            plenum_converged = (not use_plenum_mode) or (
                it >= 4 and res_plenum < config.tol_pressure
            )
            iter_converged = bool(
                it >= 3
                and res_p < config.tol_pressure
                and res_h < config.tol_enthalpy
                and plenum_converged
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

        if cancel_event is not None and cancel_event.is_set():
            raise SimulationCancelledError(
                f"Simulação interrompida pelo usuário após a iteração SIMPLE {n_iter}."
            )

        hyd_kernel = (
            _compute_hydraulic_diagnostics_kernel_parallel
            if use_parallel
            else _compute_hydraulic_diagnostics_kernel
        )

        if config.two_phase:
            tp_kernel = (
                _update_two_phase_properties_kernel_parallel
                if use_parallel
                else _update_two_phase_properties_kernel
            )
            tp_kernel(
                geom.area,
                geom.dh,
                geom.heated_perim,
                state.pressure,
                state.enthalpy,
                state.mass_flow,
                state.linear_power,
                state.density,
                state.temperature,
                viscosity,
                state.quality_eq,
                state.quality_flow,
                state.void_fraction,
                phi2_wall,
                phi2_grid,
                phi2_out,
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
                void_mode,
                subcool_mode,
            )
            dnbr_kernel = _compute_dnbr_kernel_parallel if use_parallel else _compute_dnbr_kernel
            dnbr_kernel(
                geom.dz,
                geom.area,
                geom.dh,
                geom.wetted_perim,
                geom.heated_perim,
                geom.k_grid,
                state.pressure,
                state.enthalpy,
                state.mass_flow,
                state.quality_eq,
                state.linear_power,
                geom.grid_tdc_eff,
                geom.f_chf_grid_override,
                fluid.h_f,
                fluid.h_g,
                fluid.p_min,
                fluid.dp,
                use_epri,
                config.epri_cold_wall,
                config.epri_grid_factor,
                state.chf,
                state.dnbr,
                state.f_chf_grid,
            )
            hyd_kernel(
                geom.dz,
                geom.area,
                geom.dh,
                geom.k_grid,
                geom.grid_rehme_eps2,
                geom.grid_chun_oh_params,
                geom.inlet_k_loss,
                geom.inlet_blocked,
                geom.outlet_k_loss,
                geom.outlet_blocked,
                state.pressure,
                state.mass_flow,
                state.density,
                viscosity,
                phi2_wall,
                phi2_grid,
                phi2_out,
                state.axial_velocity,
                state.pressure_drop_total,
                state.pressure_drop_local,
                state.pressure_drop_friction,
                state.loss_coeff_local,
                state.loss_coeff_cum,
                state.k_grid_eff,
            )
            hcf = compute_hot_channel_factors(geom, state)
            return {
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
                "max_void": float(np.max(state.void_fraction)),
                "min_dnbr": float(np.min(state.dnbr)),
                "f_delta_h": hcf["f_delta_h"],
                "f_q": hcf["f_q"],
                "f_radial_max": hcf["f_radial_max"],
                "max_velocity": float(np.max(state.axial_velocity)),
                "delta_p_core": float(np.mean(state.pressure_drop_total[-1, :])),
                "k_loss_total_mean": float(np.mean(state.loss_coeff_cum[-1, :])),
            }

        sp_kernel = (
            _update_properties_kernel_parallel if use_parallel else _update_properties_kernel
        )
        sp_kernel(
            state.pressure,
            state.enthalpy,
            state.density,
            state.temperature,
            viscosity,
            fluid.rho,
            fluid.temp,
            fluid.mu,
            fluid.p_min,
            fluid.dp,
            fluid.h_min,
            fluid.dh,
        )
        _compute_f_chf_grid_kernel(
            geom.area,
            state.mass_flow,
            geom.grid_tdc_eff,
            geom.f_chf_grid_override,
            state.f_chf_grid,
        )
        hyd_kernel(
            geom.dz,
            geom.area,
            geom.dh,
            geom.k_grid,
            geom.grid_rehme_eps2,
            geom.grid_chun_oh_params,
            geom.inlet_k_loss,
            geom.inlet_blocked,
            geom.outlet_k_loss,
            geom.outlet_blocked,
            state.pressure,
            state.mass_flow,
            state.density,
            viscosity,
            phi2_wall,
            phi2_grid,
            phi2_out,
            state.axial_velocity,
            state.pressure_drop_total,
            state.pressure_drop_local,
            state.pressure_drop_friction,
            state.loss_coeff_local,
            state.loss_coeff_cum,
            state.k_grid_eff,
        )
        hcf = compute_hot_channel_factors(geom, state)
        return {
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
            "f_delta_h": hcf["f_delta_h"],
            "f_q": hcf["f_q"],
            "f_radial_max": hcf["f_radial_max"],
            "max_velocity": float(np.max(state.axial_velocity)),
            "delta_p_core": float(np.mean(state.pressure_drop_total[-1, :])),
            "k_loss_total_mean": float(np.mean(state.loss_coeff_cum[-1, :])),
        }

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
        """Resolve um passo transiente Backward Euler implícito in-place em `state`."""
        if geom.has_axial_deformation:
            from pysubchannel.backends.numba_cpu_deformed import solve_transient_step_deformed

            return solve_transient_step_deformed(
                geom,
                state,
                state_old,
                fluid,
                config,
                dt,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )
        if dt <= 0.0 or not np.isfinite(dt):
            raise ValueError(f"dt deve ser finito e > 0 s, recebido {dt}.")
        t_solve_start = time.perf_counter()
        n_z = geom.n_z
        n_ch = geom.n_ch
        n_unknowns = n_z * n_ch
        inv_dt = 1.0 / float(dt)

        inlet_mode = config.inlet_bc_mode.strip().lower()
        if inlet_mode not in ("mass_flow", "uniform_pressure"):
            raise ValueError(
                f"inlet_bc_mode inválido: '{config.inlet_bc_mode}'. "
                "Use 'mass_flow' ou 'uniform_pressure'."
            )
        lin_mode = config.linear_solver.strip().lower()
        if lin_mode not in ("auto", "direct", "pcg_ssor", "pcg_2level", "pcg_pyamg"):
            raise ValueError(
                f"linear_solver inválido: '{config.linear_solver}'. "
                "Use 'auto', 'direct', 'pcg_ssor', 'pcg_2level' ou 'pcg_pyamg'."
            )
        if lin_mode == "direct" and n_unknowns > config.direct_solver_max_unknowns:
            raise ValueError(
                f"linear_solver='direct' recusado para {n_unknowns} incógnitas "
                f"(limite direct_solver_max_unknowns={config.direct_solver_max_unknowns})."
            )

        if np.any(geom.inlet_blocked != 0) or np.any(geom.outlet_blocked != 0):
            in_ok, out_ok = _validate_blockage_topology(
                n_ch,
                geom.gap_from,
                geom.gap_to,
                geom.ch_gap_ptr,
                geom.ch_gap_indices,
                geom.inlet_blocked,
                geom.outlet_blocked,
                state.mass_flow[0, :],
            )
            if not in_ok:
                raise ValueError(
                    "Bloqueio total inválido: componente conectado sem nenhuma entrada aberta."
                )
            if not out_ok:
                raise ValueError(
                    "Bloqueio total inválido: componente conectado sem nenhuma saída aberta."
                )

        m_tot_target = float(np.sum(state.mass_flow[0, :]))
        if m_tot_target <= 0.0:
            raise ValueError("Vazão mássica total de entrada deve ser estritamente positiva.")
        open_inlet_mask = geom.inlet_blocked == 0
        n_open_inlet = int(np.sum(open_inlet_mask))
        if n_open_inlet == 0:
            raise ValueError("Todos os subcanais estão totalmente bloqueados na entrada.")
        if np.any(geom.inlet_blocked != 0):
            state.mass_flow[0, ~open_inlet_mask] = 0.0
            open_sum = float(np.sum(state.mass_flow[0, open_inlet_mask]))
            if open_sum > 0.0:
                state.mass_flow[0, open_inlet_mask] *= m_tot_target / open_sum
            else:
                area_open = geom.area[open_inlet_mask]
                state.mass_flow[0, open_inlet_mask] = m_tot_target * (
                    area_open / float(np.sum(area_open))
                )
        if np.any(geom.outlet_blocked != 0):
            state.mass_flow[-1, geom.outlet_blocked != 0] = 0.0

        use_plenum_mode = inlet_mode == "uniform_pressure" and n_open_inlet >= 2
        m_avg_open = m_tot_target / float(n_open_inlet)

        p_out = state.pressure[-1, :].copy()
        p_scale = max(float(np.mean(p_out)), 1.0)
        viscosity = np.empty((n_z + 1, n_ch), dtype=np.float64)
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

        void_key = config.void_model.strip().lower()
        void_mode = 2 if void_key == "chexal_lellouche" else (1 if void_key == "drift_flux" else 0)
        subcool_key = config.subcooled_boiling_model.strip().lower()
        subcool_mode = 0 if not config.subcooled_boiling else (2 if subcool_key == "bowring" else 1)
        use_beus_mixing = (
            config.two_phase_mixing_model.strip().lower() == "beus" and config.beus_theta_m > 1.0
        )
        use_void_drift = (
            config.void_drift_model.strip().lower() == "lahey_moody" and config.void_drift_km > 0.0
        )
        use_epri = config.chf_model.strip().lower() == "epri"
        vane_mode = config.vane_crossflow_mode.strip().lower()
        use_vane_momentum = vane_mode == "momentum"
        use_vane_thermal = vane_mode == "thermal"

        use_parallel = bool(config.parallel and n_ch >= 64)
        area_ratio = float(np.max(geom.area) / max(float(np.min(geom.area)), 1e-18))
        if lin_mode == "auto":
            if n_unknowns <= 1024:
                eff_solver = "direct"
            elif (
                n_ch >= 256
                or n_unknowns > 4096
                or area_ratio > 5.0
                or geom.coarse_group.size == n_ch
            ):
                eff_solver = "pcg_2level"
            else:
                eff_solver = "pcg_ssor"
        else:
            eff_solver = lin_mode

        coarse_topo = (
            build_coarse_topology(
                n_ch,
                geom.gap_from,
                geom.gap_to,
                geom.ch_gap_ptr,
                geom.ch_gap_indices,
                geom.coarse_group,
            )
            if eff_solver == "pcg_2level"
            else None
        )
        color_ptr: np.ndarray | None = None
        color_nodes: np.ndarray | None = None
        if use_parallel:
            color_ptr, color_nodes = build_graph_coloring_kernel(
                n_ch,
                geom.gap_from,
                geom.gap_to,
                geom.ch_gap_ptr,
                geom.ch_gap_indices,
            )

        has_divfree_swirl = bool(
            use_vane_momentum
            and geom.n_gap > 0
            and np.any(geom.vane_swirl_divfree != 0.0)
        )
        g_bulk_ref = float(
            np.sum(np.abs(state.mass_flow[0, :])) / max(float(np.sum(geom.area)), 1.0e-12)
        )

        # Inicializa pleno a partir de state_old
        if use_plenum_mode:
            g0_old = state_old.mass_flow[0, open_inlet_mask] / geom.area[open_inlet_mask]
            dp0_old = (
                0.5
                * geom.inlet_k_loss[open_inlet_mask]
                * g0_old
                * np.abs(g0_old)
                / np.maximum(state_old.density[0, open_inlet_mask], 1e-12)
            )
            area_open = geom.area[open_inlet_mask]
            p_plenum = float(
                np.sum(area_open * (state_old.pressure[0, open_inlet_mask] + dp0_old))
                / np.sum(area_open)
            )
        else:
            p_plenum = float(np.mean(p_out))

        res_p = 1.0
        res_h = 1.0
        res_m = 1.0
        res_rho = 1.0
        res_plenum = 0.0
        mass_err = 1.0
        energy_err = 1.0
        n_iter = 0
        used_direct_fallback = False
        pyamg_fallback_count = 0
        converged = False
        amg_cache: dict[str, object] = {}
        max_iters = max(int(config.max_outer_iter), 150)

        for it in range(1, max_iters + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise SimulationCancelledError(
                    f"Simulação transiente interrompida pelo usuário na iteração {it - 1}."
                )
            n_iter = it
            rho_prev[:, :] = state.density

            if config.two_phase:
                tp_kernel = (
                    _update_two_phase_properties_kernel_parallel
                    if use_parallel
                    else _update_two_phase_properties_kernel
                )
                tp_kernel(
                    geom.area,
                    geom.dh,
                    geom.heated_perim,
                    state.pressure,
                    state.enthalpy,
                    state.mass_flow,
                    state.linear_power,
                    state.density,
                    state.temperature,
                    viscosity,
                    state.quality_eq,
                    state.quality_flow,
                    state.void_fraction,
                    phi2_wall,
                    phi2_grid,
                    phi2_out,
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
                    void_mode,
                    subcool_mode,
                )
                res_rho = (
                    float(
                        np.max(
                            np.abs(state.density - rho_prev)
                            / np.maximum(np.abs(state.density), 1.0e-12)
                        )
                    )
                    if np.all(np.isfinite(state.density))
                    else float("nan")
                )
                if not math.isfinite(res_rho):
                    break
                ar = (
                    min(float(config.transient_relax_rho), 0.5)
                    if dt < 0.02
                    else float(config.transient_relax_rho)
                )
                if it > 1 and ar < 1.0:
                    state.density[:, :] = (1.0 - ar) * rho_prev + ar * state.density
                if use_beus_mixing and geom.n_gap > 0:
                    _update_two_phase_mixing_kernel(
                        geom.area,
                        geom.dh,
                        geom.gap_from,
                        geom.gap_to,
                        state.pressure,
                        state.mass_flow,
                        state.quality_flow,
                        fluid.rho_f,
                        fluid.rho_g,
                        fluid.mu_f,
                        fluid.p_min,
                        fluid.dp,
                        config.gravity,
                        config.beus_theta_m,
                        theta_mix_gap,
                    )
                if use_void_drift and geom.n_gap > 0:
                    _update_void_drift_kernel(
                        geom.area,
                        geom.gap_from,
                        geom.gap_to,
                        state.pressure,
                        state.enthalpy,
                        state.mass_flow,
                        state.void_fraction,
                        fluid.h_f,
                        fluid.h_g,
                        fluid.rho_f,
                        fluid.rho_g,
                        fluid.p_min,
                        fluid.dp,
                        config.void_drift_km,
                        1.0 if it == 1 else 0.4,
                        dh_eq_vd_gap,
                    )
            else:
                sp_kernel = (
                    _update_properties_kernel_parallel
                    if use_parallel
                    else _update_properties_kernel
                )
                sp_kernel(
                    state.pressure,
                    state.enthalpy,
                    state.density,
                    state.temperature,
                    viscosity,
                    fluid.rho,
                    fluid.temp,
                    fluid.mu,
                    fluid.p_min,
                    fluid.dp,
                    fluid.h_min,
                    fluid.dh,
                )
                res_rho = (
                    float(
                        np.max(
                            np.abs(state.density - rho_prev)
                            / np.maximum(np.abs(state.density), 1.0e-12)
                        )
                    )
                    if np.all(np.isfinite(state.density))
                    else float("nan")
                )
                if not math.isfinite(res_rho):
                    break

            tight_pcg = bool(
                it >= 3
                and res_p < 5.0 * max(config.tol_pressure, 1.0e-7)
                and res_h < 5.0 * max(config.tol_enthalpy, 1.0e-7)
                and res_rho < 1.0e-6
            )
            comp_polish = bool(
                it >= 3
                and res_p < min(1.0e-8, 10.0 * config.tol_pressure)
                and res_h < min(1.0e-8, 10.0 * config.tol_enthalpy)
                and res_rho < 1.0e-8
            )
            use_comp = bool(config.transient_compressibility_stab and not comp_polish)
            pcg_tol = 1.0e-12 if tight_pcg else 1.0e-7

            mom_kernel = (
                _momentum_predictor_transient_kernel_parallel
                if use_parallel
                else _momentum_predictor_transient_kernel
            )
            d_ax, d_lat, res_m = mom_kernel(
                geom.dz,
                geom.area,
                geom.dh,
                geom.k_grid,
                geom.grid_rehme_eps2,
                geom.grid_chun_oh_params,
                geom.beta_grid_add,
                geom.vane_force_coeff,
                geom.vane_swirl_divfree,
                geom.gap_from,
                geom.gap_to,
                geom.gap_width,
                geom.gap_length,
                geom.gap_k_mult,
                geom.gap_beta_mult,
                geom.outlet_k_loss,
                geom.outlet_blocked,
                geom.ch_gap_ptr,
                geom.ch_gap_indices,
                geom.ch_gap_sign,
                state.pressure,
                state.mass_flow,
                state.cross_flow,
                state_old.mass_flow,
                state_old.cross_flow,
                state.density,
                viscosity,
                phi2_wall,
                phi2_grid,
                phi2_out,
                theta_mix_gap,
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
            )

            active_plenum = use_plenum_mode
            if active_plenum:
                max_r_in = _inlet_plenum_predictor_kernel(
                    geom.area,
                    geom.inlet_k_loss,
                    geom.inlet_blocked,
                    state.pressure,
                    state.mass_flow,
                    state.density,
                    d_ax,
                    p_plenum,
                    config.relax_inlet_flow,
                    m_avg_open,
                    d_in,
                )
                res_plenum = max_r_in / p_scale
            else:
                d_in.fill(0.0)
                res_plenum = 0.0

            ms_kernel = (
                _compute_transient_mass_source_kernel_parallel
                if use_parallel
                else _compute_transient_mass_source_kernel
            )
            ms_kernel(
                geom.dz,
                geom.area,
                state.density,
                state_old.density,
                state.pressure,
                state.enthalpy,
                state.void_fraction,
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
                mass_accum,
                d_comp,
            )
            active_d_comp = d_comp if use_comp else empty_d_comp

            # Guarda de finitude antes de montar/resolver o sistema linear P'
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
                        geom.dz,
                        geom.gap_from,
                        geom.gap_to,
                        geom.ch_gap_ptr,
                        geom.ch_gap_indices,
                        geom.ch_gap_sign,
                        state.mass_flow,
                        state.cross_flow,
                        d_ax,
                        d_lat,
                        active_plenum,
                        d_in,
                        m_tot_target,
                        mass_accum=mass_accum,
                        d_comp=active_d_comp,
                    )
                except ValueError:
                    res_p = float("nan")
                    res_h = float("nan")
                    break
                lin_ok = True
            elif eff_solver == "pcg_pyamg":
                p_prime, p_plenum_prime, lin_ok = solve_pressure_correction_pyamg(
                    geom.dz,
                    geom.gap_from,
                    geom.gap_to,
                    geom.ch_gap_ptr,
                    geom.ch_gap_indices,
                    geom.ch_gap_sign,
                    state.mass_flow,
                    state.cross_flow,
                    d_ax,
                    d_lat,
                    active_plenum,
                    d_in,
                    m_tot_target,
                    tol_rel=pcg_tol,
                    amg_cache=amg_cache,
                    cancel_event=cancel_event,
                    mass_accum=mass_accum,
                    d_comp=active_d_comp,
                )
                if not lin_ok:
                    pyamg_fallback_count += 1
                    if coarse_topo is None:
                        coarse_topo = build_coarse_topology(
                            n_ch,
                            geom.gap_from,
                            geom.gap_to,
                            geom.ch_gap_ptr,
                            geom.ch_gap_indices,
                            geom.coarse_group,
                        )
                    grp_fb, n_grp_fb, c_from_fb, c_to_fb, gap_to_cgap_fb = coarse_topo
                    p_prime, p_plenum_prime, lin_ok = solve_pressure_correction_2level(
                        geom.dz,
                        geom.gap_from,
                        geom.gap_to,
                        geom.ch_gap_ptr,
                        geom.ch_gap_indices,
                        geom.ch_gap_sign,
                        state.mass_flow,
                        state.cross_flow,
                        d_ax,
                        d_lat,
                        active_plenum,
                        d_in,
                        m_tot_target,
                        grp_fb,
                        n_grp_fb,
                        c_from_fb,
                        c_to_fb,
                        gap_to_cgap_fb,
                        tol_rel=pcg_tol,
                        max_iter=500,
                        cancel_event=cancel_event,
                        mass_accum=mass_accum,
                        d_comp=active_d_comp,
                    )
            elif eff_solver == "pcg_2level" and coarse_topo is not None:
                grp, n_grp, c_from, c_to, gap_to_cgap = coarse_topo
                p_prime, p_plenum_prime, lin_ok = solve_pressure_correction_2level(
                    geom.dz,
                    geom.gap_from,
                    geom.gap_to,
                    geom.ch_gap_ptr,
                    geom.ch_gap_indices,
                    geom.ch_gap_sign,
                    state.mass_flow,
                    state.cross_flow,
                    d_ax,
                    d_lat,
                    active_plenum,
                    d_in,
                    m_tot_target,
                    grp,
                    n_grp,
                    c_from,
                    c_to,
                    gap_to_cgap,
                    tol_rel=pcg_tol,
                    cancel_event=cancel_event,
                    mass_accum=mass_accum,
                    d_comp=active_d_comp,
                )
            else:
                p_prime, p_plenum_prime, lin_ok = (
                    solve_pressure_correction_pcg_ssor_transient_kernel(
                        geom.dz,
                        geom.gap_from,
                        geom.gap_to,
                        geom.ch_gap_ptr,
                        geom.ch_gap_indices,
                        geom.ch_gap_sign,
                        state.mass_flow,
                        state.cross_flow,
                        d_ax,
                        d_lat,
                        active_plenum,
                        d_in,
                        m_tot_target,
                        mass_accum,
                        active_d_comp,
                        pcg_tol,
                        600,
                        1.45,
                    )
                )

            if not lin_ok and n_unknowns <= config.direct_solver_max_unknowns:
                used_direct_fallback = True
                try:
                    p_prime, p_plenum_prime = solve_pressure_correction_direct(
                        geom.dz,
                        geom.gap_from,
                        geom.gap_to,
                        geom.ch_gap_ptr,
                        geom.ch_gap_indices,
                        geom.ch_gap_sign,
                        state.mass_flow,
                        state.cross_flow,
                        d_ax,
                        d_lat,
                        active_plenum,
                        d_in,
                        m_tot_target,
                        mass_accum=mass_accum,
                        d_comp=active_d_comp,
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

            max_dp = _apply_pressure_correction_kernel(
                geom.dz,
                geom.gap_from,
                geom.gap_to,
                state.pressure,
                state.mass_flow,
                state.cross_flow,
                d_ax,
                d_lat,
                p_prime,
                config.relax_pressure,
                active_plenum,
                d_in,
                geom.inlet_blocked,
                p_plenum_prime,
            )
            res_p = max_dp / p_scale

            if use_parallel and color_ptr is not None and color_nodes is not None:
                res_h = _solve_energy_implicit_transient_kernel_colored_parallel(
                    geom.dz,
                    geom.area,
                    geom.gap_from,
                    geom.gap_to,
                    geom.gap_width,
                    geom.gap_beta_mult,
                    geom.ch_gap_ptr,
                    geom.ch_gap_indices,
                    geom.ch_gap_sign,
                    color_ptr,
                    color_nodes,
                    geom.beta_grid_add,
                    geom.vane_force_coeff,
                    geom.vane_swirl_divfree,
                    state.mass_flow,
                    state.cross_flow,
                    state.linear_power,
                    state.enthalpy,
                    state.density,
                    state.pressure,
                    state_old.density,
                    state_old.enthalpy,
                    state_old.pressure,
                    theta_mix_gap,
                    dh_eq_vd_gap,
                    config.beta_mixing,
                    use_vane_thermal,
                    inv_dt,
                    250,
                    1.0e-13,
                )
            else:
                res_h = _solve_energy_implicit_transient_kernel(
                    geom.dz,
                    geom.area,
                    geom.gap_from,
                    geom.gap_to,
                    geom.gap_width,
                    geom.gap_beta_mult,
                    geom.ch_gap_ptr,
                    geom.ch_gap_indices,
                    geom.ch_gap_sign,
                    geom.beta_grid_add,
                    geom.vane_force_coeff,
                    geom.vane_swirl_divfree,
                    state.mass_flow,
                    state.cross_flow,
                    state.linear_power,
                    state.enthalpy,
                    state.density,
                    state.pressure,
                    state_old.density,
                    state_old.enthalpy,
                    state_old.pressure,
                    theta_mix_gap,
                    dh_eq_vd_gap,
                    config.beta_mixing,
                    use_vane_thermal,
                    inv_dt,
                    250,
                    1.0e-13,
                )

            if not (
                math.isfinite(res_p)
                and math.isfinite(res_h)
                and np.all(np.isfinite(state.pressure))
                and np.all(np.isfinite(state.enthalpy))
                and np.all(np.isfinite(state.mass_flow))
            ):
                break

            # Calcula erros discretos exatos de conservação contra state_old
            vol = geom.dz[:, None] * geom.area[None, :]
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

            plenum_converged = (not use_plenum_mode) or (
                it >= 3 and res_plenum < config.tol_pressure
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
            }

        has_rev, min_m, has_sup, max_dh_sup = _check_transient_envelope_kernel(
            state.mass_flow,
            state.pressure,
            state.enthalpy,
            fluid.h_g,
            fluid.p_min,
            fluid.dp,
            config.two_phase,
        )
        if converged and (has_rev or has_sup):
            if has_rev:
                raise ValueError(
                    f"Reversão de fluxo axial detectada (min m_dot = {min_m:.4e} kg/s). "
                    "O solver v0.4.0 suporta apenas escoamento ascendente (reversão prevista em v0.6.0)."
                )
            raise ValueError(
                f"Vapor superaquecido detectado (h - h_g máx = {max_dh_sup:.2f} J/kg). "
                "O solver v0.4.0 suporta apenas h <= h_g (pós-CHF e vapor superaquecido previstos em v0.6.0)."
            )

        # Diagnósticos finais (sem sobrescrever density/enthalpy/pressure já convergidos)
        hyd_kernel = (
            _compute_hydraulic_diagnostics_kernel_parallel
            if use_parallel
            else _compute_hydraulic_diagnostics_kernel
        )
        if config.two_phase:
            dnbr_kernel = _compute_dnbr_kernel_parallel if use_parallel else _compute_dnbr_kernel
            dnbr_kernel(
                geom.dz,
                geom.area,
                geom.dh,
                geom.wetted_perim,
                geom.heated_perim,
                geom.k_grid,
                state.pressure,
                state.enthalpy,
                state.mass_flow,
                state.quality_eq,
                state.linear_power,
                geom.grid_tdc_eff,
                geom.f_chf_grid_override,
                fluid.h_f,
                fluid.h_g,
                fluid.p_min,
                fluid.dp,
                use_epri,
                config.epri_cold_wall,
                config.epri_grid_factor,
                state.chf,
                state.dnbr,
                state.f_chf_grid,
            )
        else:
            _compute_f_chf_grid_kernel(
                geom.area,
                state.mass_flow,
                geom.grid_tdc_eff,
                geom.f_chf_grid_override,
                state.f_chf_grid,
            )
        hyd_kernel(
            geom.dz,
            geom.area,
            geom.dh,
            geom.k_grid,
            geom.grid_rehme_eps2,
            geom.grid_chun_oh_params,
            geom.inlet_k_loss,
            geom.inlet_blocked,
            geom.outlet_k_loss,
            geom.outlet_blocked,
            state.pressure,
            state.mass_flow,
            state.density,
            viscosity,
            phi2_wall,
            phi2_grid,
            phi2_out,
            state.axial_velocity,
            state.pressure_drop_total,
            state.pressure_drop_local,
            state.pressure_drop_friction,
            state.loss_coeff_local,
            state.loss_coeff_cum,
            state.k_grid_eff,
        )
        hcf = compute_hot_channel_factors(geom, state)
        out_metrics: dict[str, float] = {
            "iterations": float(n_iter),
            "res_pressure": float(res_p),
            "res_enthalpy": float(res_h),
            "res_momentum": float(res_m),
            "res_rho": float(res_rho),
            "res_plenum": float(res_plenum),
            "p_plenum_in": float(
                np.mean(
                    state.pressure[0, open_inlet_mask]
                    + state.pressure_drop_total[0, open_inlet_mask]
                )
            ),
            "used_direct_fallback": 1.0 if used_direct_fallback else 0.0,
            "pyamg_fallback_count": float(pyamg_fallback_count),
            "converged": 1.0 if converged else 0.0,
            "mass_balance_error": float(mass_err),
            "fluid_energy_balance_error": float(energy_err),
            "energy_balance_error": float(energy_err),
            "f_delta_h": hcf["f_delta_h"],
            "f_q": hcf["f_q"],
            "f_radial_max": hcf["f_radial_max"],
            "max_velocity": float(np.max(state.axial_velocity)),
            "delta_p_core": float(np.mean(state.pressure_drop_total[-1, :])),
            "k_loss_total_mean": float(np.mean(state.loss_coeff_cum[-1, :])),
            "has_flow_reversal": 1.0 if has_rev else 0.0,
            "has_superheat": 1.0 if has_sup else 0.0,
        }
        if config.two_phase:
            out_metrics["max_void"] = float(np.max(state.void_fraction))
            out_metrics["min_dnbr"] = float(np.min(state.dnbr))
        return out_metrics
