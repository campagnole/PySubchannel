from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

from pysubchannel.core.fuel import FuelRodState
from pysubchannel.core.geometry import SubchannelGeometry
from pysubchannel.core.state import SubchannelState


@dataclass(frozen=True)
class DesignLimits:
    """Limites de projeto PWR (SI) para cálculo de margens de segurança e restrições Dakota."""

    dnbr_min: float = 1.30
    t_fuel_centerline_max_k: float = 2800.0
    t_clad_outer_max_k: float = 650.0
    delta_p_max_pa: float = 300.0e3
    max_void_limit: float = 0.70
    max_velocity_m_s: float = 8.0

    def __post_init__(self) -> None:
        if self.dnbr_min <= 0.0:
            raise ValueError("dnbr_min deve ser > 0.")
        if self.t_fuel_centerline_max_k <= 273.15 or self.t_clad_outer_max_k <= 273.15:
            raise ValueError("Limites de temperatura devem ser > 273.15 K.")
        if self.delta_p_max_pa <= 0.0:
            raise ValueError("delta_p_max_pa deve ser > 0 Pa.")
        if not (0.0 < self.max_void_limit <= 1.0):
            raise ValueError("max_void_limit deve estar em (0, 1].")
        if self.max_velocity_m_s <= 0.0:
            raise ValueError("max_velocity_m_s deve ser > 0 m/s.")


@dataclass(frozen=True)
class ReferenceBaseline:
    """Referência de feixe liso (sem grades) para normalização do índice PEC de Webb."""

    htc_ref_w_m2k: float
    k_loss_ref: float

    def __post_init__(self) -> None:
        if self.htc_ref_w_m2k <= 0.0 or self.k_loss_ref <= 0.0:
            raise ValueError("Valores de referência htc_ref_w_m2k e k_loss_ref devem ser > 0.")


@dataclass(frozen=True)
class PerformanceReport:
    """Conjunto canônico de KPIs termohidráulicos, margens de segurança e figuras de mérito (SI)."""

    # KPIs termohidráulicos diretos
    min_dnbr: float
    max_t_fuel_centerline_k: float
    max_t_fuel_doppler_k: float
    max_t_clad_outer_k: float
    max_t_coolant_out_k: float
    max_void_fraction: float
    delta_p_core_pa: float
    delta_p_friction_pa: float
    k_loss_total_avg: float
    k_loss_total_hot: float
    pumping_power_w: float
    max_velocity_m_s: float
    avg_velocity_out_m_s: float
    f_delta_h: float
    f_q: float
    f_radial_max: float
    total_power_w: float
    htc_mean_w_m2k: float

    # Margens de segurança assinadas (>= 0: viável; < 0: violada)
    margin_dnbr: float
    margin_t_fuel_k: float
    margin_t_clad_k: float
    margin_delta_p_pa: float
    margin_void: float
    margin_velocity_m_s: float
    all_constraints_satisfied: bool

    # Figuras de mérito compostas
    thermal_to_pumping_ratio: float
    dnbr_per_delta_p_kpa: float
    pec_index: float

    # Diagnóstico numérico e de conservação
    converged: bool
    mass_balance_error: float
    energy_balance_error: float
    res_pressure: float
    res_enthalpy: float
    iterations: int
    wall_time_s: float

    def to_flat_dict(self) -> dict[str, float]:
        """Retorna todas as métricas como dicionário escalar `str -> float` (para Dakota/CSV)."""
        raw = asdict(self)
        out: dict[str, float] = {}
        for k, v in raw.items():
            if isinstance(v, bool):
                out[k] = 1.0 if v else 0.0
            else:
                out[k] = float(v)
        return out


def evaluate_performance(
    geom: SubchannelGeometry,
    state: SubchannelState,
    fuel_state: FuelRodState | None = None,
    solver_metrics: Mapping[str, float] | None = None,
    *,
    limits: DesignLimits | None = None,
    baseline: ReferenceBaseline | None = None,
    tol_pressure: float = 1e-5,
    tol_enthalpy: float = 1e-5,
    tol_mass_conservation: float = 1e-10,
    tol_energy_conservation: float = 1e-9,
    wall_time_s: float = 0.0,
) -> PerformanceReport:
    """Avalia KPIs físicos, margens de segurança e índice PEC de Webb sobre um estado resolvido."""
    lim = limits if limits is not None else DesignLimits()
    metrics = solver_metrics or {}

    # 1. Erros globais de conservação de massa e energia
    m_in = state.mass_flow[0, :]
    m_out = state.mass_flow[-1, :]
    m_in_tot = float(np.sum(m_in))
    m_out_tot = float(np.sum(m_out))
    mass_err = abs(m_out_tot - m_in_tot) / max(abs(m_in_tot), 1e-30)

    e_in = float(np.sum(m_in * state.enthalpy[0, :]))
    e_out = float(np.sum(m_out * state.enthalpy[-1, :]))
    total_power_w = float(np.sum(state.linear_power * geom.dz[:, None]))
    energy_err = abs((e_out - e_in) - total_power_w) / max(abs(total_power_w), abs(e_in), 1e-30)

    res_p = float(metrics.get("res_pressure", 0.0))
    res_h = float(metrics.get("res_enthalpy", 0.0))
    iterations = int(round(float(metrics.get("iterations", 0.0))))

    # 2. Hidráulica, velocidade, perda de carga e potência de bombeamento
    m_in_safe = max(m_in_tot, 1e-30)
    m_out_safe = max(m_out_tot, 1e-30)
    p_in_plenum = state.pressure[0, :] + state.pressure_drop_total[0, :]
    p_in_mixed = float(np.sum(m_in * p_in_plenum)) / m_in_safe
    p_out_mixed = float(np.sum(m_out * state.pressure[-1, :])) / m_out_safe
    delta_p_core_pa = p_in_mixed - p_out_mixed

    delta_p_friction_pa = float(np.sum(m_out * state.pressure_drop_friction[-1, :])) / m_out_safe
    k_loss_total_avg = float(np.sum(m_out * state.loss_coeff_cum[-1, :])) / m_out_safe
    hot_ch = int(np.argmax(state.enthalpy[-1, :]))
    k_loss_total_hot = float(state.loss_coeff_cum[-1, hot_ch])

    vol_flow_in = m_in / np.maximum(state.density[0, :], 1e-12)
    pumping_power_w = float(np.sum(vol_flow_in * state.pressure_drop_total[-1, :]))

    max_velocity_m_s = float(np.max(state.axial_velocity))
    avg_velocity_out_m_s = float(np.mean(state.axial_velocity[-1, :]))

    # 3. Campos térmicos, vazio, DNBR e fatores de canal quente
    max_t_coolant_out_k = float(np.max(state.temperature[-1, :]))
    max_void_fraction = float(np.max(state.void_fraction))

    finite_dnbr = state.dnbr[np.isfinite(state.dnbr) & (state.dnbr < 1.0e6)]
    min_dnbr = float(np.min(finite_dnbr)) if finite_dnbr.size > 0 else 1.0e6

    f_delta_h = float(np.max(state.f_delta_h[-1, :]))
    f_q = float(np.max(state.f_q))
    f_radial_max = float(np.max(state.f_radial))

    if fuel_state is not None:
        if fuel_state.is_guide_tube is not None and not np.all(fuel_state.is_guide_tube):
            fuel_cols = ~fuel_state.is_guide_tube
            max_t_fuel_centerline_k = float(np.max(fuel_state.t_fuel_centerline[:, fuel_cols]))
            max_t_fuel_doppler_k = float(np.max(fuel_state.t_fuel_doppler[:, fuel_cols]))
            max_t_clad_outer_k = float(np.max(fuel_state.t_clad_outer[:, fuel_cols]))
            htc_mean_w_m2k = float(np.mean(fuel_state.htc[:, fuel_cols]))
        else:
            max_t_fuel_centerline_k = float(np.max(fuel_state.t_fuel_centerline))
            max_t_fuel_doppler_k = float(np.max(fuel_state.t_fuel_doppler))
            max_t_clad_outer_k = float(np.max(fuel_state.t_clad_outer))
            htc_mean_w_m2k = float(np.mean(fuel_state.htc))
    else:
        t_clad_valid = state.t_clad_outer[state.t_clad_outer > 0.0]
        t_fuel_valid = state.t_fuel_avg[state.t_fuel_avg > 0.0]
        max_t_clad_outer_k = (
            float(np.max(t_clad_valid)) if t_clad_valid.size > 0 else max_t_coolant_out_k
        )
        max_t_fuel_doppler_k = (
            float(np.max(t_fuel_valid)) if t_fuel_valid.size > 0 else max_t_clad_outer_k
        )
        max_t_fuel_centerline_k = max_t_fuel_doppler_k
        htc_mean_w_m2k = 0.0

    # 4. Figuras de mérito compostas (Q/W_pump, DNBR/ΔP e índice PEC de Webb)
    thermal_to_pumping_ratio = total_power_w / max(abs(pumping_power_w), 1e-12)
    dnbr_per_delta_p_kpa = (
        min_dnbr / max(delta_p_core_pa * 1.0e-3, 1e-6) if min_dnbr < 1.0e5 else 0.0
    )

    if baseline is not None and htc_mean_w_m2k > 0.0:
        htc_ratio = htc_mean_w_m2k / baseline.htc_ref_w_m2k
        k_ratio = max(k_loss_total_avg / baseline.k_loss_ref, 1e-12)
        pec_index = htc_ratio / (k_ratio ** (1.0 / 3.0))
    else:
        # Referência intrínseca de feixe liso: Nu/Nu_0 = média ponderada de htc_grid_mult
        # e K_wall = K_tot - soma(K_grid_eff * phi2_grid_est)
        dz_w = geom.dz[:, None] / max(float(np.sum(geom.dz)), 1e-12)
        htc_ratio = float(np.sum(geom.htc_grid_mult * dz_w)) / max(geom.n_ch, 1)
        k_grid_sum = np.sum(state.k_grid_eff, axis=0)
        k_wall_est = np.maximum(state.loss_coeff_cum[-1, :] - k_grid_sum, 1e-9)
        k_wall_avg = float(np.sum(m_out * k_wall_est)) / m_out_safe
        k_ratio = max(k_loss_total_avg / max(k_wall_avg, 1e-9), 1.0)
        pec_index = htc_ratio / (k_ratio ** (1.0 / 3.0))

    # 5. Margens de segurança assinadas (>= 0: viável; < 0: violada)
    margin_dnbr = min_dnbr - lim.dnbr_min
    margin_t_fuel_k = lim.t_fuel_centerline_max_k - max_t_fuel_centerline_k
    margin_t_clad_k = lim.t_clad_outer_max_k - max_t_clad_outer_k
    margin_delta_p_pa = lim.delta_p_max_pa - delta_p_core_pa
    margin_void = lim.max_void_limit - max_void_fraction
    margin_velocity_m_s = lim.max_velocity_m_s - max_velocity_m_s

    all_constraints_satisfied = bool(
        margin_dnbr >= 0.0
        and margin_t_fuel_k >= 0.0
        and margin_t_clad_k >= 0.0
        and margin_delta_p_pa >= 0.0
        and margin_void >= 0.0
        and margin_velocity_m_s >= 0.0
    )

    finite_core = bool(
        math.isfinite(delta_p_core_pa)
        and math.isfinite(max_t_coolant_out_k)
        and math.isfinite(max_velocity_m_s)
        and math.isfinite(k_loss_total_avg)
        and math.isfinite(mass_err)
        and math.isfinite(energy_err)
    )
    converged = bool(
        finite_core
        and res_p <= tol_pressure
        and res_h <= tol_enthalpy
        and mass_err <= tol_mass_conservation
        and energy_err <= tol_energy_conservation
    )

    return PerformanceReport(
        min_dnbr=min_dnbr,
        max_t_fuel_centerline_k=max_t_fuel_centerline_k,
        max_t_fuel_doppler_k=max_t_fuel_doppler_k,
        max_t_clad_outer_k=max_t_clad_outer_k,
        max_t_coolant_out_k=max_t_coolant_out_k,
        max_void_fraction=max_void_fraction,
        delta_p_core_pa=delta_p_core_pa,
        delta_p_friction_pa=delta_p_friction_pa,
        k_loss_total_avg=k_loss_total_avg,
        k_loss_total_hot=k_loss_total_hot,
        pumping_power_w=pumping_power_w,
        max_velocity_m_s=max_velocity_m_s,
        avg_velocity_out_m_s=avg_velocity_out_m_s,
        f_delta_h=f_delta_h,
        f_q=f_q,
        f_radial_max=f_radial_max,
        total_power_w=total_power_w,
        htc_mean_w_m2k=htc_mean_w_m2k,
        margin_dnbr=margin_dnbr,
        margin_t_fuel_k=margin_t_fuel_k,
        margin_t_clad_k=margin_t_clad_k,
        margin_delta_p_pa=margin_delta_p_pa,
        margin_void=margin_void,
        margin_velocity_m_s=margin_velocity_m_s,
        all_constraints_satisfied=all_constraints_satisfied,
        thermal_to_pumping_ratio=thermal_to_pumping_ratio,
        dnbr_per_delta_p_kpa=dnbr_per_delta_p_kpa,
        pec_index=pec_index,
        converged=converged,
        mass_balance_error=mass_err,
        energy_balance_error=energy_err,
        res_pressure=res_p,
        res_enthalpy=res_h,
        iterations=iterations,
        wall_time_s=float(wall_time_s),
    )


@dataclass(frozen=True)
class SecondaryFlowProfile:
    """Perfil axial da intensidade de escoamento secundário SF(z) (Santos, 2012, Eq. 3.34/3.60)."""

    z_mid: NDArray[np.float64]       # Elevação média dos volumes axiais [m], shape (n_z,)
    sf_gap: NDArray[np.float64]      # Média ponderada por gap de |v_lat| / U_0 [-], shape (n_z,)
    sf_rms: NDArray[np.float64]      # RMS ponderado por gap de |v_lat| / U_0 [-], shape (n_z,)
    u_bulk_mean: float               # Velocidade axial média de referência U_0 [m/s]
    v_lat_gap: NDArray[np.float64]   # Velocidade lateral por gap [m/s], shape (n_z, n_gap)


def compute_secondary_flow_profile(
    geom: SubchannelGeometry,
    state: SubchannelState,
    *,
    gap_mask: NDArray[np.bool_] | None = None,
    u_ref: float | None = None,
) -> SecondaryFlowProfile:
    """Calcula o perfil axial de escoamento secundário `SF(z)` sobre um estado convergido.

    Segue a definição de intensidade de escoamento secundário de Santos (2012, Eqs. 3.34 e 3.60),
    avaliando a velocidade lateral através dos gaps `v_lat = w / (rho_bar * s_g)` normalizada
    pela velocidade axial média `U_0`.
    """
    n_z = geom.n_z
    n_gap = geom.n_gap
    z_mid = np.ascontiguousarray(0.5 * (geom.z_nodes[:-1] + geom.z_nodes[1:]), dtype=np.float64)

    area_2d = geom.effective_area_2d()
    gap_w_2d = geom.effective_gap_width_2d()

    if u_ref is not None and u_ref > 0.0:
        u0 = float(u_ref)
    else:
        area_planes = np.empty((n_z + 1, geom.n_ch), dtype=np.float64)
        area_planes[0, :] = area_2d[0, :]
        area_planes[1:, :] = area_2d
        area_tot_z = np.maximum(np.sum(area_planes, axis=1), 1.0e-12)
        u_axial_planes = state.mass_flow / np.maximum(state.density * area_planes, 1.0e-12)
        u_bulk_z = np.sum(u_axial_planes * area_planes, axis=1) / area_tot_z
        u0 = max(float(np.mean(np.abs(u_bulk_z))), 1.0e-12)

    if n_gap == 0:
        return SecondaryFlowProfile(
            z_mid=z_mid,
            sf_gap=np.zeros(n_z, dtype=np.float64),
            sf_rms=np.zeros(n_z, dtype=np.float64),
            u_bulk_mean=u0,
            v_lat_gap=np.zeros((n_z, 0), dtype=np.float64),
        )

    if gap_mask is not None:
        mask = np.asarray(gap_mask, dtype=np.bool_)
        if mask.shape != (n_gap,):
            raise ValueError(f"gap_mask deve ter shape ({n_gap},), recebido {mask.shape}.")
    else:
        mask = np.all(gap_w_2d > 0.0, axis=0)

    # `state.cross_flow[n + 1, g]` armazena a vazão cruzada w [kg/(m.s)] do volume axial n
    w_vol = state.cross_flow[1:, :]
    rho_bar = 0.5 * (
        state.density[1:, geom.gap_from] + state.density[1:, geom.gap_to]
    )
    v_lat = w_vol / np.maximum(rho_bar * gap_w_2d, 1.0e-12)

    if not np.any(mask):
        return SecondaryFlowProfile(
            z_mid=z_mid,
            sf_gap=np.zeros(n_z, dtype=np.float64),
            sf_rms=np.zeros(n_z, dtype=np.float64),
            u_bulk_mean=u0,
            v_lat_gap=np.ascontiguousarray(v_lat, dtype=np.float64),
        )

    weights_2d = gap_w_2d[:, mask]
    w_sum_z = np.maximum(np.sum(weights_2d, axis=1), 1.0e-12)
    v_sel = np.abs(v_lat[:, mask])
    sf_gap = np.sum(v_sel * weights_2d, axis=1) / (w_sum_z * u0)
    sf_rms = np.sqrt(np.sum(v_sel * v_sel * weights_2d, axis=1) / w_sum_z) / u0

    return SecondaryFlowProfile(
        z_mid=z_mid,
        sf_gap=np.ascontiguousarray(sf_gap, dtype=np.float64),
        sf_rms=np.ascontiguousarray(sf_rms, dtype=np.float64),
        u_bulk_mean=u0,
        v_lat_gap=np.ascontiguousarray(v_lat, dtype=np.float64),
    )
