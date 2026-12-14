from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from pysubchannel.closures.two_phase import thom_boiling_wall_superheat
from pysubchannel.core.geometry import SubchannelGeometry
from pysubchannel.core.properties import interp_1d
from pysubchannel.core.properties import interp_bilinear as _interp_bilinear
from pysubchannel.core.state import FluidTable2D, SubchannelState


@dataclass(frozen=True)
class FuelRodSpec:
    """Especificação geométrica e térmica de uma vareta combustível PWR padrão."""

    r_fuel: float = 4.095e-3         # Raio da pastilha UO2 [m]
    r_clad_inner: float = 4.180e-3   # Raio interno do revestimento [m]
    r_clad_outer: float = 4.750e-3   # Raio externo do revestimento [m]
    h_gap: float = 10000.0           # Condutância térmica do gap de He [W/(m^2.K)]
    n_fuel_rings: int = 10           # Anéis radiais na pastilha
    n_clad_rings: int = 3            # Anéis radiais no revestimento
    constant_k: bool = False         # Se True, usa condutividades constantes (testes analíticos)
    k_fuel_const: float = 3.0        # [W/(m.K)]
    k_clad_const: float = 16.0       # [W/(m.K)]

    @property
    def n_radial(self) -> int:
        return self.n_fuel_rings + self.n_clad_rings


@dataclass
class FuelRodState:
    """Campos térmicos 3D das varetas em layout SoA (planos axiais x varetas x anéis)."""

    t_radial: NDArray[np.float64]           # Shape: (n_z, n_rods_tot, n_radial) [K]
    t_fuel_centerline: NDArray[np.float64]  # Shape: (n_z, n_rods_tot) [K]
    t_fuel_surface: NDArray[np.float64]     # Shape: (n_z, n_rods_tot) [K]
    t_fuel_avg: NDArray[np.float64]         # Shape: (n_z, n_rods_tot) [K]
    t_fuel_doppler: NDArray[np.float64]     # Shape: (n_z, n_rods_tot) [K] (Rowlands)
    t_clad_inner: NDArray[np.float64]       # Shape: (n_z, n_rods_tot) [K]
    t_clad_outer: NDArray[np.float64]       # Shape: (n_z, n_rods_tot) [K]
    htc: NDArray[np.float64]                # Shape: (n_z, n_rods_tot) [W/(m^2.K)]
    linear_power: NDArray[np.float64]       # Shape: (n_z, n_rods_tot) [W/m]
    is_guide_tube: NDArray[np.bool_] | None = None  # Shape: (n_rods_tot,)


@njit(cache=True)
def _k_uo2_fink(t_k: float) -> float:
    """Condutividade térmica do UO2 (95% TD) segundo Fink (2000) [W/(m.K)]."""
    t = max(300.0, min(t_k, 3100.0))
    tau = t * 1.0e-3
    k100 = 100.0 / (7.5408 + 17.692 * tau + 3.6142 * tau * tau) + (
        6400.0 / (tau ** 2.5)
    ) * math.exp(-16.35 / tau)
    # Fator de porosidade Maxwell-Eucken para 95% TD (p = 0.05)
    return k100 * (1.0 - 0.05) / (1.0 + 0.5 * 0.05)


@njit(cache=True)
def _k_zircaloy_matpro(t_k: float) -> float:
    """Condutividade térmica do Zircaloy-4 (MATPRO/IAEA) [W/(m.K)]."""
    t = max(300.0, min(t_k, 1800.0))
    return 7.51 + 2.09e-2 * t - 1.45e-5 * t * t + 7.67e-9 * t * t * t


@njit(cache=True)
def _dittus_boelter_htc(
    mass_flow: float,
    area: float,
    dh: float,
    mu: float,
    k_fluid: float,
    cp: float,
) -> float:
    """Coeficiente convectivo monofásico [W/(m^2.K)] via Dittus-Boelter (aquecimento)."""
    re = abs(mass_flow) * dh / max(area * mu, 1e-12)
    if re < 2300.0:
        nu = 4.36
    else:
        pr = cp * mu / max(k_fluid, 1e-12)
        nu = 0.023 * (re ** 0.8) * (pr ** 0.4)
    return nu * k_fluid / dh


@njit(cache=True)
def _solve_tdma(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    x: np.ndarray,
) -> None:
    """Algoritmo de Thomas (TDMA) in-place para sistemas tridiagonais."""
    n = b.shape[0]
    c_star = np.empty(n, dtype=np.float64)
    d_star = np.empty(n, dtype=np.float64)

    inv_b0 = 1.0 / b[0]
    c_star[0] = c[0] * inv_b0
    d_star[0] = d[0] * inv_b0

    for i in range(1, n):
        denom = b[i] - a[i] * c_star[i - 1]
        inv_denom = 1.0 / denom
        c_star[i] = c[i] * inv_denom if i < n - 1 else 0.0
        d_star[i] = (d[i] - a[i] * d_star[i - 1]) * inv_denom

    x[n - 1] = d_star[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = d_star[i] - c_star[i] * x[i + 1]


@njit(cache=True)
def _solve_single_rod_slice_kernel(
    q_linear: float,
    t_bulk: float,
    h_conv: float,
    r_fuel: float,
    r_ci: float,
    r_co: float,
    h_gap: float,
    n_fuel: int,
    n_clad: int,
    constant_k: bool,
    k_fuel_const: float,
    k_clad_const: float,
    t_out: np.ndarray,
    max_picard: int = 40,
    tol_k: float = 1e-7,
) -> tuple[float, float, float, float, float, float]:
    """Resolve condução radial 1D cilíndrica (UO2 + gap + Zry) em uma fatia axial.

    Retorna: (t_centerline, t_fuel_surf, t_fuel_avg, t_fuel_doppler, t_clad_in, t_clad_out).
    """
    dr_f = r_fuel / n_fuel
    dr_c = (r_co - r_ci) / n_clad
    two_pi = 2.0 * math.pi

    # Raios de centro e faces dos volumes na pastilha
    r_f_cent = np.empty(n_fuel, dtype=np.float64)
    vol_f = np.empty(n_fuel, dtype=np.float64)
    for k in range(n_fuel):
        r0 = k * dr_f
        r1 = (k + 1) * dr_f
        r_f_cent[k] = 0.5 * (r0 + r1)
        vol_f[k] = math.pi * (r1 * r1 - r0 * r0)

    q_vol = q_linear / (math.pi * r_fuel * r_fuel)

    # Temperatura externa do revestimento (condição de contorno convectiva exata)
    t_co = t_bulk + q_linear / (two_pi * r_co * h_conv)

    # Perfil no revestimento via resistência cilíndrica logarítmica exata (iterativo para k(T))
    t_clad_nodes = np.full(n_clad, t_co, dtype=np.float64)
    t_ci = t_co
    for _ in range(15):
        t_ci_prev = t_ci
        t_face_out = t_co
        for k in range(n_clad - 1, -1, -1):
            r0 = r_ci + k * dr_c
            r1 = r_ci + (k + 1) * dr_c
            kc = k_clad_const if constant_k else _k_zircaloy_matpro(t_clad_nodes[k])
            dt_ring = q_linear * math.log(r1 / r0) / (two_pi * kc)
            t_face_in = t_face_out + dt_ring
            t_clad_nodes[k] = 0.5 * (t_face_in + t_face_out)
            t_face_out = t_face_in
        t_ci = t_face_out
        if abs(t_ci - t_ci_prev) < tol_k:
            break

    # Salto térmico exato no gap de hélio (baseado na área externa da pastilha)
    t_fo = t_ci + q_linear / (two_pi * r_fuel * h_gap)

    # Perfil radial na pastilha via Volumes Finitos harmônicos + TDMA/Picard
    t_fuel = np.full(n_fuel, t_fo + 50.0, dtype=np.float64)
    a = np.zeros(n_fuel, dtype=np.float64)
    b = np.zeros(n_fuel, dtype=np.float64)
    c = np.zeros(n_fuel, dtype=np.float64)
    d = np.zeros(n_fuel, dtype=np.float64)
    k_val = np.empty(n_fuel, dtype=np.float64)

    for _ in range(max_picard):
        t_prev = t_fuel.copy()
        for k in range(n_fuel):
            k_val[k] = k_fuel_const if constant_k else _k_uo2_fink(t_fuel[k])

        for k in range(n_fuel):
            a[k] = 0.0
            c[k] = 0.0
            b[k] = 0.0
            d[k] = q_vol * vol_f[k]

            if k > 0:
                r_face = k * dr_f
                k_harm = 2.0 * k_val[k - 1] * k_val[k] / (k_val[k - 1] + k_val[k])
                g_left = two_pi * r_face * k_harm / dr_f
                a[k] = -g_left
                b[k] += g_left

            if k < n_fuel - 1:
                r_face = (k + 1) * dr_f
                k_harm = 2.0 * k_val[k] * k_val[k + 1] / (k_val[k] + k_val[k + 1])
                g_right = two_pi * r_face * k_harm / dr_f
                c[k] = -g_right
                b[k] += g_right
            else:
                # Contorno Dirichlet em r = r_fuel (meia célula: dr_f / 2)
                g_surf = two_pi * r_fuel * k_val[k] / (0.5 * dr_f)
                b[k] += g_surf
                d[k] += g_surf * t_fo

        _solve_tdma(a, b, c, d, t_fuel)

        max_diff = 0.0
        for k in range(n_fuel):
            df = abs(t_fuel[k] - t_prev[k])
            if df > max_diff:
                max_diff = df
        if max_diff < tol_k:
            break

    # Temperatura média volumétrica na pastilha
    vol_tot = math.pi * r_fuel * r_fuel
    t_avg = 0.0
    for k in range(n_fuel):
        t_avg += t_fuel[k] * vol_f[k]
    t_avg /= vol_tot

    # Extrapolação quadrática exata para r = 0 (simetria dT/dr = 0)
    if n_fuel >= 2:
        r0 = r_f_cent[0]
        r1 = r_f_cent[1]
        t_center = t_fuel[0] + (t_fuel[0] - t_fuel[1]) * (r0 * r0) / (r1 * r1 - r0 * r0)
    else:
        t_center = t_fuel[0]

    # Temperatura efetiva de Rowlands para feedback Doppler
    t_doppler = (4.0 / 9.0) * t_center + (5.0 / 9.0) * t_fo

    for k in range(n_fuel):
        t_out[k] = t_fuel[k]
    for k in range(n_clad):
        t_out[n_fuel + k] = t_clad_nodes[k]

    return t_center, t_fo, t_avg, t_doppler, t_ci, t_co


@njit(cache=True)
def _solve_bundle_rods_kernel(
    n_z: int,
    rod_channels: np.ndarray,
    rod_weights: np.ndarray,
    is_guide_tube: np.ndarray,
    q_rod_flat: np.ndarray,
    area: np.ndarray,
    dh: np.ndarray,
    htc_grid_mult: np.ndarray,
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    mass_flow: np.ndarray,
    temperature: np.ndarray,
    mu_tab: np.ndarray,
    k_tab: np.ndarray,
    cp_tab: np.ndarray,
    t_sat_tab: np.ndarray,
    p_min: float,
    dp: float,
    h_min: float,
    dh_tab: float,
    r_fuel: float,
    r_ci: float,
    r_co: float,
    h_gap: float,
    n_fuel: int,
    n_clad: int,
    constant_k: bool,
    k_fuel_const: float,
    k_clad_const: float,
    t_radial: np.ndarray,
    t_centerline: np.ndarray,
    t_fuel_surf: np.ndarray,
    t_fuel_avg: np.ndarray,
    t_fuel_doppler: np.ndarray,
    t_clad_in: np.ndarray,
    t_clad_out: np.ndarray,
    htc_out: np.ndarray,
) -> None:
    """Resolve todas as varetas do feixe em todas as fatias axiais."""
    n_rods_tot = rod_channels.shape[0]
    n_adj = rod_channels.shape[1]
    two_pi_rco = 2.0 * math.pi * r_co
    n_radial = n_fuel + n_clad

    for n in range(n_z):
        for r in range(n_rods_tot):
            t_bulk = 0.0
            h_conv = 0.0
            p_avg_rod = 0.0

            for m in range(n_adj):
                ch = rod_channels[r, m]
                w = rod_weights[r, m]
                p_mid = 0.5 * (pressure[n, ch] + pressure[n + 1, ch])
                h_mid = 0.5 * (enthalpy[n, ch] + enthalpy[n + 1, ch])
                m_mid = 0.5 * (mass_flow[n, ch] + mass_flow[n + 1, ch])
                t_mid = 0.5 * (temperature[n, ch] + temperature[n + 1, ch])

                mu_f = _interp_bilinear(mu_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                k_f = _interp_bilinear(k_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                cp_f = _interp_bilinear(cp_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)

                h_ch = _dittus_boelter_htc(m_mid, area[ch], dh[ch], mu_f, k_f, cp_f)
                h_ch *= htc_grid_mult[n, ch]
                t_bulk += w * t_mid
                h_conv += w * h_ch
                p_avg_rod += w * p_mid

            # Tubo guia / instrumentação: sem geração interna de calor (isotérmico em T_bulk)
            if is_guide_tube[r] != 0:
                htc_out[n, r] = h_conv
                for k in range(n_radial):
                    t_radial[n, r, k] = t_bulk
                t_centerline[n, r] = t_bulk
                t_fuel_surf[n, r] = t_bulk
                t_fuel_avg[n, r] = t_bulk
                t_fuel_doppler[n, r] = t_bulk
                t_clad_in[n, r] = t_bulk
                t_clad_out[n, r] = t_bulk
                continue

            # Limite de ebulição nucleada de Thom (1965) quando ONB é atingido
            q_lin = q_rod_flat[n, r]
            q_flux_rod = q_lin / two_pi_rco
            if q_flux_rod > 0.0:
                t_sat_rod = interp_1d(t_sat_tab, p_avg_rod, p_min, dp)
                t_w_1ph = t_bulk + q_flux_rod / max(h_conv, 1e-6)
                t_w_nb = t_sat_rod + thom_boiling_wall_superheat(q_flux_rod, p_avg_rod)
                if t_w_1ph > t_w_nb:
                    h_conv = q_flux_rod / max(t_w_nb - t_bulk, 0.5)

            htc_out[n, r] = h_conv
            tc, tfs, tfa, tfd, tci, tco = _solve_single_rod_slice_kernel(
                q_lin,
                t_bulk,
                h_conv,
                r_fuel,
                r_ci,
                r_co,
                h_gap,
                n_fuel,
                n_clad,
                constant_k,
                k_fuel_const,
                k_clad_const,
                t_radial[n, r, :],
            )
            t_centerline[n, r] = tc
            t_fuel_surf[n, r] = tfs
            t_fuel_avg[n, r] = tfa
            t_fuel_doppler[n, r] = tfd
            t_clad_in[n, r] = tci
            t_clad_out[n, r] = tco


def solve_bundle_fuel_rods(
    geom: SubchannelGeometry,
    state: SubchannelState,
    fluid: FluidTable2D,
    spec: FuelRodSpec,
    q_rod: NDArray[np.float64],
    n_rods_side: int,
    guide_tube_mask: NDArray[np.bool_] | None = None,
) -> FuelRodState:
    """Resolve a condução radial 1D para todas as varetas combustíveis de um feixe PWR."""
    n_z = geom.n_z
    n_rods_tot = n_rods_side * n_rods_side
    n_side_ch = n_rods_side + 1

    if guide_tube_mask is not None:
        gt_bool = np.asarray(guide_tube_mask, dtype=np.bool_)
        if gt_bool.shape != (n_rods_side, n_rods_side):
            raise ValueError(
                f"guide_tube_mask deve ter shape ({n_rods_side}, {n_rods_side}), "
                f"recebido {gt_bool.shape}."
            )
        is_gt_bool_flat = np.ascontiguousarray(gt_bool.reshape(n_rods_tot), dtype=np.bool_)
    else:
        is_gt_bool_flat = np.zeros(n_rods_tot, dtype=np.bool_)

    is_gt_i8 = np.ascontiguousarray(is_gt_bool_flat.astype(np.int8))

    rod_channels = np.empty((n_rods_tot, 4), dtype=np.int32)
    rod_weights = np.full((n_rods_tot, 4), 0.25, dtype=np.float64)
    for ry in range(n_rods_side):
        for rx in range(n_rods_side):
            r_id = ry * n_rods_side + rx
            rod_channels[r_id, 0] = ry * n_side_ch + rx
            rod_channels[r_id, 1] = ry * n_side_ch + (rx + 1)
            rod_channels[r_id, 2] = (ry + 1) * n_side_ch + rx
            rod_channels[r_id, 3] = (ry + 1) * n_side_ch + (rx + 1)

    q_flat = np.ascontiguousarray(q_rod.reshape(n_z, n_rods_tot), dtype=np.float64).copy()
    if np.any(is_gt_bool_flat):
        q_flat[:, is_gt_bool_flat] = 0.0

    t_radial = np.empty((n_z, n_rods_tot, spec.n_radial), dtype=np.float64)
    t_centerline = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_fuel_surf = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_fuel_avg = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_fuel_doppler = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_clad_in = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_clad_out = np.empty((n_z, n_rods_tot), dtype=np.float64)
    htc_out = np.empty((n_z, n_rods_tot), dtype=np.float64)

    _solve_bundle_rods_kernel(
        n_z,
        rod_channels,
        rod_weights,
        is_gt_i8,
        q_flat,
        geom.area,
        geom.dh,
        geom.htc_grid_mult,
        state.pressure,
        state.enthalpy,
        state.mass_flow,
        state.temperature,
        fluid.mu,
        fluid.k,
        fluid.cp,
        fluid.t_sat,
        fluid.p_min,
        fluid.dp,
        fluid.h_min,
        fluid.dh,
        spec.r_fuel,
        spec.r_clad_inner,
        spec.r_clad_outer,
        spec.h_gap,
        spec.n_fuel_rings,
        spec.n_clad_rings,
        spec.constant_k,
        spec.k_fuel_const,
        spec.k_clad_const,
        t_radial,
        t_centerline,
        t_fuel_surf,
        t_fuel_avg,
        t_fuel_doppler,
        t_clad_in,
        t_clad_out,
        htc_out,
    )

    # Atualiza campos resumidos no SubchannelState por média apenas nas varetas combustíveis
    ch_counts = np.zeros(geom.n_ch, dtype=np.float64)
    state.t_clad_outer.fill(0.0)
    state.t_fuel_avg.fill(0.0)
    for r_id in range(n_rods_tot):
        if is_gt_bool_flat[r_id]:
            continue
        for m in range(4):
            ch = int(rod_channels[r_id, m])
            state.t_clad_outer[:, ch] += t_clad_out[:, r_id]
            state.t_fuel_avg[:, ch] += t_fuel_doppler[:, r_id]
            ch_counts[ch] += 1.0
    valid = ch_counts > 0.0
    state.t_clad_outer[:, valid] /= ch_counts[valid]
    state.t_fuel_avg[:, valid] /= ch_counts[valid]
    if not np.all(valid):
        t_mid = 0.5 * (state.temperature[:-1, :] + state.temperature[1:, :])
        state.t_clad_outer[:, ~valid] = t_mid[:, ~valid]
        state.t_fuel_avg[:, ~valid] = t_mid[:, ~valid]

    return FuelRodState(
        t_radial=t_radial,
        t_fuel_centerline=t_centerline,
        t_fuel_surface=t_fuel_surf,
        t_fuel_avg=t_fuel_avg,
        t_fuel_doppler=t_fuel_doppler,
        t_clad_inner=t_clad_in,
        t_clad_outer=t_clad_out,
        htc=htc_out,
        linear_power=q_flat,
        is_guide_tube=is_gt_bool_flat,
    )


@njit(cache=True)
def _solve_core_rods_csr_kernel(
    n_z: int,
    rod_ch_ptr: np.ndarray,
    rod_ch_indices: np.ndarray,
    rod_ch_weights: np.ndarray,
    is_guide_tube: np.ndarray,
    q_rod_flat: np.ndarray,
    area: np.ndarray,
    dh: np.ndarray,
    htc_grid_mult: np.ndarray,
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    mass_flow: np.ndarray,
    temperature: np.ndarray,
    mu_tab: np.ndarray,
    k_tab: np.ndarray,
    cp_tab: np.ndarray,
    t_sat_tab: np.ndarray,
    p_min: float,
    dp: float,
    h_min: float,
    dh_tab: float,
    r_fuel_arr: np.ndarray,
    r_ci_arr: np.ndarray,
    r_co_arr: np.ndarray,
    h_gap_arr: np.ndarray,
    n_fuel: int,
    n_clad: int,
    constant_k: bool,
    k_fuel_const: float,
    k_clad_const: float,
    t_radial: np.ndarray,
    t_centerline: np.ndarray,
    t_fuel_surf: np.ndarray,
    t_fuel_avg: np.ndarray,
    t_fuel_doppler: np.ndarray,
    t_clad_in: np.ndarray,
    t_clad_out: np.ndarray,
    htc_out: np.ndarray,
) -> None:
    """Resolve condução radial 1D em topologia CSR arbitrária vareta <-> subcanais."""
    n_rods_tot = rod_ch_ptr.shape[0] - 1
    n_radial = n_fuel + n_clad

    for r in range(n_rods_tot):
        p0 = rod_ch_ptr[r]
        p1 = rod_ch_ptr[r + 1]
        r_fuel = r_fuel_arr[r]
        r_ci = r_ci_arr[r]
        r_co = r_co_arr[r]
        h_gap = h_gap_arr[r]
        two_pi_rco = 2.0 * math.pi * r_co
        for n in range(n_z):
            t_bulk = 0.0
            h_conv = 0.0
            p_avg_rod = 0.0
            for idx in range(p0, p1):
                ch = rod_ch_indices[idx]
                w = rod_ch_weights[idx]
                p_mid = 0.5 * (pressure[n, ch] + pressure[n + 1, ch])
                h_mid = 0.5 * (enthalpy[n, ch] + enthalpy[n + 1, ch])
                m_mid = 0.5 * (mass_flow[n, ch] + mass_flow[n + 1, ch])
                t_mid = 0.5 * (temperature[n, ch] + temperature[n + 1, ch])

                mu_f = _interp_bilinear(mu_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                k_f = _interp_bilinear(k_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                cp_f = _interp_bilinear(cp_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)

                h_ch = _dittus_boelter_htc(m_mid, area[ch], dh[ch], mu_f, k_f, cp_f)
                h_ch *= htc_grid_mult[n, ch]
                t_bulk += w * t_mid
                h_conv += w * h_ch
                p_avg_rod += w * p_mid

            if is_guide_tube[r] != 0:
                htc_out[n, r] = h_conv
                for k in range(n_radial):
                    t_radial[n, r, k] = t_bulk
                t_centerline[n, r] = t_bulk
                t_fuel_surf[n, r] = t_bulk
                t_fuel_avg[n, r] = t_bulk
                t_fuel_doppler[n, r] = t_bulk
                t_clad_in[n, r] = t_bulk
                t_clad_out[n, r] = t_bulk
                continue

            q_lin = q_rod_flat[n, r]
            q_flux_rod = q_lin / two_pi_rco
            if q_flux_rod > 0.0:
                t_sat_rod = interp_1d(t_sat_tab, p_avg_rod, p_min, dp)
                t_w_1ph = t_bulk + q_flux_rod / max(h_conv, 1e-6)
                t_w_nb = t_sat_rod + thom_boiling_wall_superheat(q_flux_rod, p_avg_rod)
                if t_w_1ph > t_w_nb:
                    h_conv = q_flux_rod / max(t_w_nb - t_bulk, 0.5)

            htc_out[n, r] = h_conv
            tc, tfs, tfa, tfd, tci, tco = _solve_single_rod_slice_kernel(
                q_lin,
                t_bulk,
                h_conv,
                r_fuel,
                r_ci,
                r_co,
                h_gap,
                n_fuel,
                n_clad,
                constant_k,
                k_fuel_const,
                k_clad_const,
                t_radial[n, r, :],
            )
            t_centerline[n, r] = tc
            t_fuel_surf[n, r] = tfs
            t_fuel_avg[n, r] = tfa
            t_fuel_doppler[n, r] = tfd
            t_clad_in[n, r] = tci
            t_clad_out[n, r] = tco


@njit(cache=True, parallel=True)
def _solve_core_rods_csr_kernel_parallel(
    n_z: int,
    rod_ch_ptr: np.ndarray,
    rod_ch_indices: np.ndarray,
    rod_ch_weights: np.ndarray,
    is_guide_tube: np.ndarray,
    q_rod_flat: np.ndarray,
    area: np.ndarray,
    dh: np.ndarray,
    htc_grid_mult: np.ndarray,
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    mass_flow: np.ndarray,
    temperature: np.ndarray,
    mu_tab: np.ndarray,
    k_tab: np.ndarray,
    cp_tab: np.ndarray,
    t_sat_tab: np.ndarray,
    p_min: float,
    dp: float,
    h_min: float,
    dh_tab: float,
    r_fuel_arr: np.ndarray,
    r_ci_arr: np.ndarray,
    r_co_arr: np.ndarray,
    h_gap_arr: np.ndarray,
    n_fuel: int,
    n_clad: int,
    constant_k: bool,
    k_fuel_const: float,
    k_clad_const: float,
    t_radial: np.ndarray,
    t_centerline: np.ndarray,
    t_fuel_surf: np.ndarray,
    t_fuel_avg: np.ndarray,
    t_fuel_doppler: np.ndarray,
    t_clad_in: np.ndarray,
    t_clad_out: np.ndarray,
    htc_out: np.ndarray,
) -> None:
    """Versão paralela (prange sobre N_rods) da condução radial 1D em topologia CSR."""
    n_rods_tot = rod_ch_ptr.shape[0] - 1
    n_radial = n_fuel + n_clad

    for r in prange(n_rods_tot):
        p0 = rod_ch_ptr[r]
        p1 = rod_ch_ptr[r + 1]
        r_fuel = r_fuel_arr[r]
        r_ci = r_ci_arr[r]
        r_co = r_co_arr[r]
        h_gap = h_gap_arr[r]
        two_pi_rco = 2.0 * math.pi * r_co
        for n in range(n_z):
            t_bulk = 0.0
            h_conv = 0.0
            p_avg_rod = 0.0
            for idx in range(p0, p1):
                ch = rod_ch_indices[idx]
                w = rod_ch_weights[idx]
                p_mid = 0.5 * (pressure[n, ch] + pressure[n + 1, ch])
                h_mid = 0.5 * (enthalpy[n, ch] + enthalpy[n + 1, ch])
                m_mid = 0.5 * (mass_flow[n, ch] + mass_flow[n + 1, ch])
                t_mid = 0.5 * (temperature[n, ch] + temperature[n + 1, ch])

                mu_f = _interp_bilinear(mu_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                k_f = _interp_bilinear(k_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                cp_f = _interp_bilinear(cp_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)

                h_ch = _dittus_boelter_htc(m_mid, area[ch], dh[ch], mu_f, k_f, cp_f)
                h_ch *= htc_grid_mult[n, ch]
                t_bulk += w * t_mid
                h_conv += w * h_ch
                p_avg_rod += w * p_mid

            if is_guide_tube[r] != 0:
                htc_out[n, r] = h_conv
                for k in range(n_radial):
                    t_radial[n, r, k] = t_bulk
                t_centerline[n, r] = t_bulk
                t_fuel_surf[n, r] = t_bulk
                t_fuel_avg[n, r] = t_bulk
                t_fuel_doppler[n, r] = t_bulk
                t_clad_in[n, r] = t_bulk
                t_clad_out[n, r] = t_bulk
                continue

            q_lin = q_rod_flat[n, r]
            q_flux_rod = q_lin / two_pi_rco
            if q_flux_rod > 0.0:
                t_sat_rod = interp_1d(t_sat_tab, p_avg_rod, p_min, dp)
                t_w_1ph = t_bulk + q_flux_rod / max(h_conv, 1e-6)
                t_w_nb = t_sat_rod + thom_boiling_wall_superheat(q_flux_rod, p_avg_rod)
                if t_w_1ph > t_w_nb:
                    h_conv = q_flux_rod / max(t_w_nb - t_bulk, 0.5)

            htc_out[n, r] = h_conv
            tc, tfs, tfa, tfd, tci, tco = _solve_single_rod_slice_kernel(
                q_lin,
                t_bulk,
                h_conv,
                r_fuel,
                r_ci,
                r_co,
                h_gap,
                n_fuel,
                n_clad,
                constant_k,
                k_fuel_const,
                k_clad_const,
                t_radial[n, r, :],
            )
            t_centerline[n, r] = tc
            t_fuel_surf[n, r] = tfs
            t_fuel_avg[n, r] = tfa
            t_fuel_doppler[n, r] = tfd
            t_clad_in[n, r] = tci
            t_clad_out[n, r] = tco


@njit(cache=True)
def _aggregate_rods_to_channels_kernel(
    n_z: int,
    n_ch: int,
    rod_ch_ptr: np.ndarray,
    rod_ch_indices: np.ndarray,
    rod_ch_weights: np.ndarray,
    rod_multiplicity: np.ndarray,
    is_guide_tube: np.ndarray,
    t_clad_out_rod: np.ndarray,
    t_fuel_doppler_rod: np.ndarray,
    temperature: np.ndarray,
    t_clad_ch_out: np.ndarray,
    t_fuel_ch_out: np.ndarray,
) -> None:
    """Agrega temperaturas das varetas combustíveis de volta para os subcanais."""
    n_rods_tot = rod_ch_ptr.shape[0] - 1
    ch_w_sum = np.zeros(n_ch, dtype=np.float64)
    t_clad_ch_out.fill(0.0)
    t_fuel_ch_out.fill(0.0)

    for r in range(n_rods_tot):
        if is_guide_tube[r] != 0:
            continue
        mult = rod_multiplicity[r]
        if mult <= 0.0:
            continue
        for idx in range(rod_ch_ptr[r], rod_ch_ptr[r + 1]):
            ch = rod_ch_indices[idx]
            w = mult * rod_ch_weights[idx]
            ch_w_sum[ch] += w
            for n in range(n_z):
                t_clad_ch_out[n, ch] += w * t_clad_out_rod[n, r]
                t_fuel_ch_out[n, ch] += w * t_fuel_doppler_rod[n, r]

    for ch in range(n_ch):
        ws = ch_w_sum[ch]
        if ws > 0.0:
            inv_w = 1.0 / ws
            for n in range(n_z):
                t_clad_ch_out[n, ch] *= inv_w
                t_fuel_ch_out[n, ch] *= inv_w
        else:
            for n in range(n_z):
                t_mid = 0.5 * (temperature[n, ch] + temperature[n + 1, ch])
                t_clad_ch_out[n, ch] = t_mid
                t_fuel_ch_out[n, ch] = t_mid


def solve_core_fuel_rods(
    geom: SubchannelGeometry,
    state: SubchannelState,
    fluid: FluidTable2D,
    spec: FuelRodSpec,
    q_rod_flat: NDArray[np.float64],
    rod_ch_ptr: NDArray[np.int32],
    rod_ch_indices: NDArray[np.int32],
    rod_ch_weights: NDArray[np.float64],
    *,
    is_guide_tube: NDArray[np.bool_] | None = None,
    rod_multiplicity: NDArray[np.float64] | None = None,
    rod_r_fuel: NDArray[np.float64] | None = None,
    rod_r_clad_inner: NDArray[np.float64] | None = None,
    rod_r_clad_outer: NDArray[np.float64] | None = None,
    rod_h_gap: NDArray[np.float64] | None = None,
    parallel: bool = True,
) -> FuelRodState:
    """Resolve condução radial 1D para varetas em topologia SoA arbitrária (núcleo multi-escala)."""
    n_z = geom.n_z
    n_rods_tot = int(rod_ch_ptr.shape[0] - 1)
    q_arr = np.ascontiguousarray(q_rod_flat, dtype=np.float64).copy()
    if q_arr.shape != (n_z, n_rods_tot):
        raise ValueError(
            f"q_rod_flat deve ter shape ({n_z}, {n_rods_tot}), recebido {q_arr.shape}."
        )

    if is_guide_tube is not None:
        is_gt_bool = np.ascontiguousarray(is_guide_tube, dtype=np.bool_)
        if is_gt_bool.shape != (n_rods_tot,):
            raise ValueError(
                f"is_guide_tube deve ter shape ({n_rods_tot},), recebido {is_gt_bool.shape}."
            )
    else:
        is_gt_bool = np.zeros(n_rods_tot, dtype=np.bool_)

    if rod_multiplicity is not None:
        mult_arr = np.ascontiguousarray(rod_multiplicity, dtype=np.float64)
        if mult_arr.shape != (n_rods_tot,):
            raise ValueError(
                f"rod_multiplicity deve ter shape ({n_rods_tot},), recebido {mult_arr.shape}."
            )
    else:
        mult_arr = np.ones(n_rods_tot, dtype=np.float64)

    r_fuel_arr = (
        np.ascontiguousarray(rod_r_fuel, dtype=np.float64)
        if rod_r_fuel is not None
        else np.full(n_rods_tot, spec.r_fuel, dtype=np.float64)
    )
    r_ci_arr = (
        np.ascontiguousarray(rod_r_clad_inner, dtype=np.float64)
        if rod_r_clad_inner is not None
        else np.full(n_rods_tot, spec.r_clad_inner, dtype=np.float64)
    )
    r_co_arr = (
        np.ascontiguousarray(rod_r_clad_outer, dtype=np.float64)
        if rod_r_clad_outer is not None
        else np.full(n_rods_tot, spec.r_clad_outer, dtype=np.float64)
    )
    h_gap_arr = (
        np.ascontiguousarray(rod_h_gap, dtype=np.float64)
        if rod_h_gap is not None
        else np.full(n_rods_tot, spec.h_gap, dtype=np.float64)
    )
    for arr_name, arr_v in (
        ("rod_r_fuel", r_fuel_arr),
        ("rod_r_clad_inner", r_ci_arr),
        ("rod_r_clad_outer", r_co_arr),
        ("rod_h_gap", h_gap_arr),
    ):
        if arr_v.shape != (n_rods_tot,):
            raise ValueError(
                f"{arr_name} deve ter shape ({n_rods_tot},), recebido {arr_v.shape}."
            )
    if np.any(r_fuel_arr <= 0.0) or np.any(r_ci_arr <= r_fuel_arr) or np.any(r_co_arr <= r_ci_arr):
        raise ValueError("Raios por vareta devem satisfazer 0 < r_fuel < r_clad_inner < r_clad_outer.")
    if np.any(h_gap_arr <= 0.0):
        raise ValueError("rod_h_gap deve ser estritamente positivo (> 0 W/(m^2*K)).")

    if np.any(is_gt_bool):
        q_arr[:, is_gt_bool] = 0.0
    is_gt_i8 = np.ascontiguousarray(is_gt_bool.astype(np.int8))

    ptr_c = np.ascontiguousarray(rod_ch_ptr, dtype=np.int32)
    idx_c = np.ascontiguousarray(rod_ch_indices, dtype=np.int32)
    w_c = np.ascontiguousarray(rod_ch_weights, dtype=np.float64)

    t_radial = np.empty((n_z, n_rods_tot, spec.n_radial), dtype=np.float64)
    t_centerline = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_fuel_surf = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_fuel_avg = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_fuel_doppler = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_clad_in = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_clad_out = np.empty((n_z, n_rods_tot), dtype=np.float64)
    htc_out = np.empty((n_z, n_rods_tot), dtype=np.float64)

    kernel = (
        _solve_core_rods_csr_kernel_parallel
        if (parallel and n_rods_tot >= 64)
        else _solve_core_rods_csr_kernel
    )
    kernel(
        n_z,
        ptr_c,
        idx_c,
        w_c,
        is_gt_i8,
        q_arr,
        geom.area,
        geom.dh,
        geom.htc_grid_mult,
        state.pressure,
        state.enthalpy,
        state.mass_flow,
        state.temperature,
        fluid.mu,
        fluid.k,
        fluid.cp,
        fluid.t_sat,
        fluid.p_min,
        fluid.dp,
        fluid.h_min,
        fluid.dh,
        r_fuel_arr,
        r_ci_arr,
        r_co_arr,
        h_gap_arr,
        spec.n_fuel_rings,
        spec.n_clad_rings,
        spec.constant_k,
        spec.k_fuel_const,
        spec.k_clad_const,
        t_radial,
        t_centerline,
        t_fuel_surf,
        t_fuel_avg,
        t_fuel_doppler,
        t_clad_in,
        t_clad_out,
        htc_out,
    )

    _aggregate_rods_to_channels_kernel(
        n_z,
        geom.n_ch,
        ptr_c,
        idx_c,
        w_c,
        mult_arr,
        is_gt_i8,
        t_clad_out,
        t_fuel_doppler,
        state.temperature,
        state.t_clad_outer,
        state.t_fuel_avg,
    )

    return FuelRodState(
        t_radial=t_radial,
        t_fuel_centerline=t_centerline,
        t_fuel_surface=t_fuel_surf,
        t_fuel_avg=t_fuel_avg,
        t_fuel_doppler=t_fuel_doppler,
        t_clad_inner=t_clad_in,
        t_clad_outer=t_clad_out,
        htc=htc_out,
        linear_power=q_arr,
        is_guide_tube=is_gt_bool,
    )
