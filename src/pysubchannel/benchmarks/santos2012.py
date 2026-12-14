from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pysubchannel.backends.base import SolverConfig
from pysubchannel.backends.numba_cpu import NumbaCPUBackend
from pysubchannel.core.builders import PWRAssembly, build_pwr_square_bundle
from pysubchannel.core.database import load_santos2012_benchmark_data
from pysubchannel.core.geometry import SubchannelGeometry
from pysubchannel.core.grids import SpacerGridSpec
from pysubchannel.core.state import FluidTable2D, SubchannelState
from pysubchannel.performance.metrics import compute_secondary_flow_profile


def _eval_poly(coeffs: list[float], x: NDArray[np.float64]) -> NDArray[np.float64]:
    out: NDArray[np.float64] = np.full_like(x, float(coeffs[-1]), dtype=np.float64)
    for c in reversed(coeffs[:-1]):
        out = out * x + float(c)
    return out


def build_santos2012_water_table(
    *,
    p_min_pa: float = 1.0e5,
    p_max_pa: float = 10.0e5,
    t_min_c: float = 5.0,
    t_max_c: float = 60.0,
    n_p: int = 10,
    n_h: int = 64,
) -> FluidTable2D:
    """Constrói `FluidTable2D` de água líquida fria via ajustes IAPWS-IF97 de Santos (2012).

    Utiliza exatamente as Eqs. (3.16) e (3.18) de Santos (2012, pp. 65-66), carregadas do
    banco modular `benchmarks_santos2012.yaml`, sem dependência de `CoolProp`.
    """
    data = load_santos2012_benchmark_data()["water_properties_ambient"]
    rho_coeffs = [float(c) for c in data["rho_poly_tc"]]
    mu_coeffs = [float(c) for c in data["mu_poly_tc"]]

    cp_ref = 4181.3  # J/(kg.K) — água líquida a ~26 C
    k_ref = 0.609    # W/(m.K) — água líquida a ~26 C
    t_ref_c = 0.0
    h_min = cp_ref * (t_min_c - t_ref_c)
    h_max = cp_ref * (t_max_c - t_ref_c)

    p_grid = np.linspace(p_min_pa, p_max_pa, n_p, dtype=np.float64)
    h_grid = np.linspace(h_min, h_max, n_h, dtype=np.float64)
    tc_grid = t_ref_c + h_grid / cp_ref
    tk_grid = tc_grid + 273.15

    rho_1d = np.asarray(_eval_poly(rho_coeffs, tc_grid), dtype=np.float64)
    mu_1d = np.asarray(_eval_poly(mu_coeffs, tc_grid), dtype=np.float64)

    rho = np.broadcast_to(rho_1d[None, :], (n_p, n_h)).copy()
    temp = np.broadcast_to(tk_grid[None, :], (n_p, n_h)).copy()
    mu = np.broadcast_to(mu_1d[None, :], (n_p, n_h)).copy()
    cp = np.full((n_p, n_h), cp_ref, dtype=np.float64)
    k = np.full((n_p, n_h), k_ref, dtype=np.float64)

    # Curvas de saturação aproximadas para P in [1, 10] bar (escoamento estritamente monofásico)
    p_bar = np.maximum(p_grid * 1.0e-5, 0.5)
    t_sat_c = 100.0 + 28.5 * np.log(p_bar)
    t_sat = t_sat_c + 273.15
    h_f = cp_ref * t_sat_c
    h_fg = 2.257e6 - 2.3e3 * (t_sat_c - 100.0)
    h_g = h_f + h_fg
    rho_f = np.full(n_p, 958.0, dtype=np.float64)
    rho_g = np.maximum(0.59 * p_bar, 0.3)
    mu_f = np.full(n_p, 2.8e-4, dtype=np.float64)
    mu_g = np.full(n_p, 1.25e-5, dtype=np.float64)
    sigma = np.full(n_p, 0.0589, dtype=np.float64)

    dp = float((p_max_pa - p_min_pa) / (n_p - 1))
    dh = float((h_max - h_min) / (n_h - 1))

    return FluidTable2D(
        p_min=float(p_min_pa),
        p_max=float(p_max_pa),
        dp=dp,
        h_min=float(h_min),
        h_max=float(h_max),
        dh=dh,
        rho=rho,
        temp=temp,
        mu=mu,
        cp=cp,
        k=k,
        t_sat=t_sat,
        h_f=h_f,
        h_g=h_g,
        rho_f=rho_f,
        rho_g=rho_g,
        mu_f=mu_f,
        mu_g=mu_g,
        sigma=sigma,
    )


def interior_gap_mask_square(geom: SubchannelGeometry, n_rods: int) -> NDArray[np.bool_]:
    """Retorna máscara booleana dos gaps internos (conectando dois subcanais interiores)."""
    side = n_rods + 1
    mask = np.zeros(geom.n_gap, dtype=np.bool_)
    for g in range(geom.n_gap):
        iy_i, ix_i = divmod(int(geom.gap_from[g]), side)
        iy_j, ix_j = divmod(int(geom.gap_to[g]), side)
        i_int = 0 < ix_i < side - 1 and 0 < iy_i < side - 1
        j_int = 0 < ix_j < side - 1 and 0 < iy_j < side - 1
        mask[g] = i_int and j_int
    return mask


@dataclass(frozen=True)
class Santos2012PressureDropResult:
    """Resultado de validação de perda de carga para uma grade aletada da tese Santos (2012)."""

    case_name: str
    dp_grid_span_sim_pa: float
    dp_grid_span_ref_pa: float
    dp_grid_rel_error: float
    dp_rods_sim_pa: float | None
    dp_rods_ref_pa: float | None
    dp_rods_rel_error: float | None
    k_grid_total_sim: float
    k_grid_total_ref: float
    mass_balance_error: float
    converged: bool


@dataclass(frozen=True)
class Santos2012SecondaryFlowResult:
    """Resultado de validação do decaimento axial do escoamento secundário SF(z/p)."""

    case_name: str
    z_over_p: NDArray[np.float64]
    sf_exp: NDArray[np.float64]
    sf_sim: NDArray[np.float64]
    rmse: float
    mae: float
    r2: float
    max_abs_error: float
    mass_balance_error: float
    converged: bool


@dataclass(frozen=True)
class Santos2012ValidationSummary:
    """Resumo integrado das validações de perda de carga e mistura pós-grade da tese Santos (2012)."""

    karoutas_as_dp: Santos2012PressureDropResult
    cdtn_asc_dp: Santos2012PressureDropResult
    karoutas_as_sf: Santos2012SecondaryFlowResult
    cdtn_asc_sf: Santos2012SecondaryFlowResult


def _interp_pressure_at_z(
    geom: SubchannelGeometry,
    p_profile: NDArray[np.float64],
    z_target: float,
) -> float:
    return float(np.interp(z_target, geom.z_nodes, p_profile))


def _r2_score(y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1.0e-30)


def validate_karoutas_as_pressure_drop(
    *,
    n_z: int = 66,
    use_periodic_central: bool = True,
) -> Santos2012PressureDropResult:
    """Valida perda de carga da grade aletada AS (Karoutas et al., 1995; Santos 2012 Sec. 4.1)."""
    bench = load_santos2012_benchmark_data()["karoutas_1995_as"]
    g_info = bench["geometry"]
    op = bench["operating_conditions"]
    dp_ref = bench["pressure_drop"]

    z_grid_center = 0.5 * (float(g_info["z_grid_bottom"]) + float(g_info["z_grid_top"]))
    grid = SpacerGridSpec.from_template(
        "karoutas_1995_as",
        z_center=z_grid_center,
        vane_pattern="none" if use_periodic_central else "checkerboard_swirl",
    )

    if use_periodic_central:
        # Domínio central periódico 2x2 subcanais (exato de Santos 2012, Fig. 3.28 e Tabela III.14)
        geom = build_pwr_square_bundle(
            n_rods=1,
            pitch=float(g_info["pitch"]),
            rod_diameter=float(g_info["rod_diameter"]),
            height=float(g_info["domain_length"]),
            n_z=n_z,
            boundary_condition="symmetry",
            spacer_grids=(grid,),
        )
    else:
        assy = PWRAssembly.from_database(
            "karoutas_1995_5x5",
            n_z=n_z,
            spacer_grids=(grid,),
        )
        geom = assy.build_geometry()

    fluid = build_santos2012_water_table()
    state = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
    t_in_c = float(op["temperature_c"])
    h_in = 4181.3 * t_in_c
    p_out = float(op["pressure_pa"])
    u0 = float(op["u_bulk"])
    rho_in = float(op["rho_ref"])

    state.mass_flow[0, :] = rho_in * u0 * geom.area
    state.enthalpy[0, :] = h_in
    state.pressure[-1, :] = p_out
    state.linear_power[:, :] = 0.0

    cfg = SolverConfig(
        max_outer_iter=200,
        tol_pressure=1.0e-9,
        tol_enthalpy=1.0e-9,
        gravity=0.0,  # Referência da tese reporta perda irreversível (sem termo hidrostático)
        vane_crossflow_mode="momentum",
    )
    metrics = NumbaCPUBackend().solve_steady_state(geom, state, fluid, cfg)

    area_tot = float(np.sum(geom.area))
    p_mean_z = (state.pressure @ geom.area) / area_tot
    z_o = float(g_info["z_station_o"])
    z_a = float(g_info["z_station_a"])
    z_g = float(g_info["z_station_g"])

    dp_oa = _interp_pressure_at_z(geom, p_mean_z, z_o) - _interp_pressure_at_z(geom, p_mean_z, z_a)
    dp_ag = _interp_pressure_at_z(geom, p_mean_z, z_a) - _interp_pressure_at_z(geom, p_mean_z, z_g)

    # Identifica a célula da grade para ler K_grid total (parede + excesso Anexo A)
    grid_cell = int(np.argmax(np.max(geom.grid_chun_oh_params[:, :, 0], axis=1)))
    k_grid_tot = float(np.sum(state.loss_coeff_local[grid_cell, :] * geom.area) / area_tot)

    dp_oa_ref = float(dp_ref["dp_grid_oa_pa"])
    dp_ag_ref = float(dp_ref["dp_rods_ag_pa"])
    m_in = float(np.sum(state.mass_flow[0, :]))
    m_out = float(np.sum(state.mass_flow[-1, :]))
    mass_err = abs(m_out - m_in) / max(abs(m_in), 1.0e-30)

    return Santos2012PressureDropResult(
        case_name="karoutas_1995_as",
        dp_grid_span_sim_pa=dp_oa,
        dp_grid_span_ref_pa=dp_oa_ref,
        dp_grid_rel_error=(dp_oa - dp_oa_ref) / dp_oa_ref,
        dp_rods_sim_pa=dp_ag,
        dp_rods_ref_pa=dp_ag_ref,
        dp_rods_rel_error=(dp_ag - dp_ag_ref) / dp_ag_ref,
        k_grid_total_sim=k_grid_tot,
        k_grid_total_ref=float(dp_ref["k_grid_total_ref"]),
        mass_balance_error=mass_err,
        converged=bool(metrics["converged"] > 0.5),
    )


def validate_cdtn_asc_pressure_drop(*, n_z: int = 65) -> Santos2012PressureDropResult:
    """Valida perda de carga da grade aletada ASC no feixe 5x5 CDTN (Santos, 2012 Sec. 4.2)."""
    bench = load_santos2012_benchmark_data()["santos_2012_cdtn_asc"]
    g_info = bench["geometry"]
    op = bench["operating_conditions"]
    dp_ref = bench["pressure_drop"]

    grid_spacing = float(g_info["grid_spacing"])  # 0.523 m
    domain_h = 0.650
    z_grid_center = 0.100  # Grade em [0.080, 0.120] m -> 1 passo completo [0.050, 0.573] m
    grid = SpacerGridSpec.from_template(
        "santos_2012_cdtn_asc",
        z_center=z_grid_center,
        vane_pattern="checkerboard_swirl",
    )
    assy = PWRAssembly.from_database(
        "santos_2012_cdtn_5x5",
        n_z=n_z,
        height=domain_h,
        spacer_grids=(grid,),
    )
    geom = assy.build_geometry()
    fluid = build_santos2012_water_table()
    state = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)

    m_tot = float(op["mass_flow_kg_s"])
    area_tot = float(np.sum(geom.area))
    state.mass_flow[0, :] = m_tot * (geom.area / area_tot)
    state.enthalpy[0, :] = 4181.3 * float(op["temperature_c"])
    state.pressure[-1, :] = float(op["pressure_pa"])
    state.linear_power[:, :] = 0.0

    cfg = SolverConfig(
        max_outer_iter=250,
        tol_pressure=1.0e-8,
        tol_enthalpy=1.0e-8,
        gravity=0.0,  # Perda de carga por atrito/forma (tomada diferencial piezométrica)
        vane_crossflow_mode="momentum",
    )
    metrics = NumbaCPUBackend().solve_steady_state(geom, state, fluid, cfg)

    p_mean_z = (state.pressure @ geom.area) / area_tot
    z_tap_up = 0.050
    z_tap_dn = z_tap_up + grid_spacing
    dp_pitch = _interp_pressure_at_z(geom, p_mean_z, z_tap_up) - _interp_pressure_at_z(
        geom, p_mean_z, z_tap_dn
    )

    grid_cell = int(np.argmax(np.max(geom.grid_chun_oh_params[:, :, 0], axis=1)))
    k_grid_tot = float(np.sum(state.loss_coeff_local[grid_cell, :] * geom.area) / area_tot)

    dp_pitch_ref = float(dp_ref["dp_one_pitch_corr_pa"])
    m_in = float(np.sum(state.mass_flow[0, :]))
    m_out = float(np.sum(state.mass_flow[-1, :]))
    mass_err = abs(m_out - m_in) / max(abs(m_in), 1.0e-30)

    return Santos2012PressureDropResult(
        case_name="santos_2012_cdtn_asc",
        dp_grid_span_sim_pa=dp_pitch,
        dp_grid_span_ref_pa=dp_pitch_ref,
        dp_grid_rel_error=(dp_pitch - dp_pitch_ref) / dp_pitch_ref,
        dp_rods_sim_pa=None,
        dp_rods_ref_pa=None,
        dp_rods_rel_error=None,
        k_grid_total_sim=k_grid_tot,
        k_grid_total_ref=float(dp_ref["k_grid_total_ref"]),
        mass_balance_error=mass_err,
        converged=bool(metrics["converged"] > 0.5),
    )


def validate_karoutas_as_secondary_flow(*, n_z: int = 80) -> Santos2012SecondaryFlowResult:
    """Valida decaimento axial SF(z/p) pós-grade contra LDV de Karoutas et al. (1995)."""
    bench = load_santos2012_benchmark_data()["karoutas_1995_as"]
    g_info = bench["geometry"]
    op = bench["operating_conditions"]
    ldv = bench["secondary_flow_ldv"]["stations"]

    pitch = float(g_info["pitch"])
    z_grid_top = float(g_info["z_grid_top"])
    z_grid_center = 0.5 * (float(g_info["z_grid_bottom"]) + z_grid_top)

    grid = SpacerGridSpec.from_template(
        "karoutas_1995_as",
        z_center=z_grid_center,
        vane_pattern="checkerboard_swirl",
    )
    assy = PWRAssembly.from_database(
        "karoutas_1995_5x5",
        n_z=n_z,
        spacer_grids=(grid,),
    )
    geom = assy.build_geometry()
    fluid = build_santos2012_water_table()
    state = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)

    u0 = float(op["u_bulk"])
    rho_in = float(op["rho_ref"])
    state.mass_flow[0, :] = rho_in * u0 * geom.area
    state.enthalpy[0, :] = 4181.3 * float(op["temperature_c"])
    state.pressure[-1, :] = float(op["pressure_pa"])
    state.linear_power[:, :] = 0.0

    cfg = SolverConfig(
        max_outer_iter=250,
        tol_pressure=1.0e-8,
        tol_enthalpy=1.0e-8,
        gravity=0.0,
        vane_crossflow_mode="momentum",
    )
    metrics = NumbaCPUBackend().solve_steady_state(geom, state, fluid, cfg)

    int_gaps = interior_gap_mask_square(geom, n_rods=5)
    sf_prof = compute_secondary_flow_profile(geom, state, gap_mask=int_gaps)

    z_over_p = np.asarray([float(st["z_over_p"]) for st in ldv], dtype=np.float64)
    sf_exp = np.asarray([float(st["sf_exp"]) for st in ldv], dtype=np.float64)
    z_targets = z_grid_top + z_over_p * pitch
    sf_sim = np.interp(z_targets, sf_prof.z_mid, sf_prof.sf_gap)

    err = sf_sim - sf_exp
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(np.abs(err)))
    r2 = _r2_score(sf_exp, sf_sim)
    m_in = float(np.sum(state.mass_flow[0, :]))
    m_out = float(np.sum(state.mass_flow[-1, :]))

    return Santos2012SecondaryFlowResult(
        case_name="karoutas_1995_as",
        z_over_p=z_over_p,
        sf_exp=sf_exp,
        sf_sim=sf_sim,
        rmse=rmse,
        mae=mae,
        r2=r2,
        max_abs_error=float(np.max(np.abs(err))),
        mass_balance_error=abs(m_out - m_in) / max(abs(m_in), 1.0e-30),
        converged=bool(metrics["converged"] > 0.5),
    )


def validate_cdtn_asc_secondary_flow(*, n_z: int = 90) -> Santos2012SecondaryFlowResult:
    """Valida decaimento axial SF(z/p) pós-grade contra LDV do experimento CDTN 5x5 (Santos, 2012)."""
    bench = load_santos2012_benchmark_data()["santos_2012_cdtn_asc"]
    g_info = bench["geometry"]
    op = bench["operating_conditions"]
    ldv = bench["secondary_flow_ldv"]["stations"]

    z_grid_center = 0.100
    z_grid_top = z_grid_center + 0.5 * float(g_info["strap_height"])
    domain_h = 0.650

    grid = SpacerGridSpec.from_template(
        "santos_2012_cdtn_asc",
        z_center=z_grid_center,
        vane_pattern="checkerboard_swirl",
    )
    assy = PWRAssembly.from_database(
        "santos_2012_cdtn_5x5",
        n_z=n_z,
        height=domain_h,
        spacer_grids=(grid,),
    )
    geom = assy.build_geometry()
    fluid = build_santos2012_water_table()
    state = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)

    m_tot = float(op["mass_flow_kg_s"])
    area_tot = float(np.sum(geom.area))
    state.mass_flow[0, :] = m_tot * (geom.area / area_tot)
    state.enthalpy[0, :] = 4181.3 * float(op["temperature_c"])
    state.pressure[-1, :] = float(op["pressure_pa"])
    state.linear_power[:, :] = 0.0

    cfg = SolverConfig(
        max_outer_iter=250,
        tol_pressure=1.0e-8,
        tol_enthalpy=1.0e-8,
        gravity=0.0,
        vane_crossflow_mode="momentum",
    )
    metrics = NumbaCPUBackend().solve_steady_state(geom, state, fluid, cfg)

    int_gaps = interior_gap_mask_square(geom, n_rods=5)
    sf_prof = compute_secondary_flow_profile(geom, state, gap_mask=int_gaps)

    z_over_p = np.asarray([float(st["z_over_p"]) for st in ldv], dtype=np.float64)
    z_m = np.asarray([float(st["z_m"]) for st in ldv], dtype=np.float64)
    sf_exp = np.asarray([float(st["sf_exp"]) for st in ldv], dtype=np.float64)
    z_targets = z_grid_top + z_m
    sf_sim = np.interp(z_targets, sf_prof.z_mid, sf_prof.sf_gap)

    err = sf_sim - sf_exp
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(np.abs(err)))
    r2 = _r2_score(sf_exp, sf_sim)
    m_in = float(np.sum(state.mass_flow[0, :]))
    m_out = float(np.sum(state.mass_flow[-1, :]))

    return Santos2012SecondaryFlowResult(
        case_name="santos_2012_cdtn_asc",
        z_over_p=z_over_p,
        sf_exp=sf_exp,
        sf_sim=sf_sim,
        rmse=rmse,
        mae=mae,
        r2=r2,
        max_abs_error=float(np.max(np.abs(err))),
        mass_balance_error=abs(m_out - m_in) / max(abs(m_in), 1.0e-30),
        converged=bool(metrics["converged"] > 0.5),
    )


def run_santos2012_validation_suite() -> Santos2012ValidationSummary:
    """Executa toda a suíte de validação experimental e analítica da tese Santos (2012)."""
    return Santos2012ValidationSummary(
        karoutas_as_dp=validate_karoutas_as_pressure_drop(),
        cdtn_asc_dp=validate_cdtn_asc_pressure_drop(),
        karoutas_as_sf=validate_karoutas_as_secondary_flow(),
        cdtn_asc_sf=validate_cdtn_asc_secondary_flow(),
    )
