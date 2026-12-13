import math
from pathlib import Path

import numpy as np
import pytest

from pysubchannel.backends.base import SolverConfig
from pysubchannel.backends.numba_cpu import NumbaCPUBackend
from pysubchannel.benchmarks.psbt import (
    PSBT_S1_CASES,
    build_psbt_s1_geometry,
    build_psbt_single_channel_geometry,
    enthalpy_from_pt,
)
from pysubchannel.closures.two_phase import (
    beus_two_phase_mixing_multiplier,
    bowring_levy_quality,
    chf_epri_si,
    chf_westinghouse_w3_si,
    lahey_moody_emvd_enthalpy_offset,
    phi2_muller_steinhagen_heck,
    saha_zuber_levy_quality,
    thom_boiling_wall_superheat,
    void_fraction_chexal_lellouche,
    void_fraction_drift_flux,
    void_fraction_hem,
)
from pysubchannel.core.builders import build_pwr_square_bundle, map_rod_power_to_subchannels
from pysubchannel.core.fuel import FuelRodSpec, solve_bundle_fuel_rods
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.core.state import FluidTable2D, SubchannelState


def test_two_phase_reduces_exactly_to_single_phase_when_subcooled():
    """Abaixo do ponto NVG, o solver bifásico deve reproduzir o monofásico à precisão de máquina."""
    geom = build_pwr_square_bundle(
        n_rods=2, pitch=12.6e-3, rod_diameter=9.5e-3, height=3.66, n_z=12,
    )
    fluid = build_analytic_pwr_table(constant_properties=False)

    st_1ph = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
    st_2ph = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
    for st in (st_1ph, st_2ph):
        st.mass_flow[0, :] = 3500.0 * geom.area
        st.enthalpy[0, :] = 1.20e6
        st.pressure[-1, :] = 15.5e6
        q_rod = np.full((geom.n_z, 2, 2), 10.0e3)
        st.linear_power[:, :] = map_rod_power_to_subchannels(2, q_rod)

    backend = NumbaCPUBackend()
    backend.solve_steady_state(
        geom, st_1ph, fluid, SolverConfig(max_outer_iter=150, tol_pressure=1e-10, two_phase=False)
    )
    backend.solve_steady_state(
        geom, st_2ph, fluid, SolverConfig(max_outer_iter=150, tol_pressure=1e-10, two_phase=True)
    )

    assert np.max(st_2ph.void_fraction) == 0.0
    assert np.allclose(st_2ph.pressure, st_1ph.pressure, rtol=1e-12)
    assert np.allclose(st_2ph.enthalpy, st_1ph.enthalpy, rtol=1e-12)
    assert np.allclose(st_2ph.mass_flow, st_1ph.mass_flow, rtol=1e-12)


def test_drift_flux_slip_and_closures_physics():
    """Verifica alpha_DriftFlux < alpha_HEM (escorregamento S > 1), phi2_lo >= 1 e W-3."""
    p = 15.5e6
    g = 3500.0
    rho_f, rho_g = 594.0, 101.9
    mu_f, mu_g = 6.8e-5, 2.3e-5
    sigma = 4.6e-3
    dh = 0.0118

    for x in (0.02, 0.10, 0.30, 0.60):
        a_hem = void_fraction_hem(x, rho_f, rho_g)
        a_df = void_fraction_drift_flux(x, g, rho_f, rho_g, sigma, 9.80665)
        assert 0.0 < a_df < a_hem < 1.0

    assert phi2_muller_steinhagen_heck(0.0, g, dh, rho_f, rho_g, mu_f, mu_g) == 1.0
    phi_10 = phi2_muller_steinhagen_heck(0.10, g, dh, rho_f, rho_g, mu_f, mu_g)
    phi_30 = phi2_muller_steinhagen_heck(0.30, g, dh, rho_f, rho_g, mu_f, mu_g)
    assert 1.0 < phi_10 < phi_30

    q_chf_sub = chf_westinghouse_w3_si(p, g, -0.05, dh, 1.63e6, 1.29e6)
    q_chf_sat = chf_westinghouse_w3_si(p, g, 0.00, dh, 1.63e6, 1.29e6)
    q_chf_pos = chf_westinghouse_w3_si(p, g, 0.10, dh, 1.63e6, 1.29e6)
    assert 1.5e6 < q_chf_sat < 3.5e6
    assert q_chf_sub > q_chf_sat > q_chf_pos

    dt_thom = thom_boiling_wall_superheat(1.0e6, p)
    assert 3.0 < dt_thom < 5.0


def test_boiling_hot_channel_3x3_conservation_and_dnbr():
    """Feixe 3x3 em alta potência atingindo ebulição: conservação exata, vazio, DNBR e Thom."""
    n_rods = 3
    spec = FuelRodSpec(n_fuel_rings=10, n_clad_rings=3)
    geom = build_pwr_square_bundle(
        n_rods=n_rods, pitch=12.6e-3, rod_diameter=2.0 * spec.r_clad_outer, height=3.66, n_z=20,
    )
    fluid = build_analytic_pwr_table(constant_properties=False)
    state = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)

    state.mass_flow[0, :] = 3200.0 * geom.area
    state.enthalpy[0, :] = 1.32e6
    state.pressure[-1, :] = 15.5e6

    z_mid = 0.5 * (geom.z_nodes[:-1] + geom.z_nodes[1:])
    axial = np.sin(np.pi * z_mid / 3.66)
    axial /= np.mean(axial)

    q_rod = np.full((geom.n_z, n_rods, n_rods), 24.0e3) * axial[:, None, None]
    q_rod[:, 1, 1] *= 1.55
    state.linear_power[:, :] = map_rod_power_to_subchannels(n_rods, q_rod)

    cfg = SolverConfig(
        max_outer_iter=250,
        tol_pressure=1e-8,
        tol_enthalpy=1e-8,
        relax_axial_flow=0.6,
        relax_crossflow=0.4,
        relax_pressure=0.4,
        two_phase=True,
        void_model="drift_flux",
        subcooled_boiling=True,
    )
    metrics = NumbaCPUBackend().solve_steady_state(geom, state, fluid, cfg)
    assert metrics["res_pressure"] < 1e-7

    m_in_tot = np.sum(state.mass_flow[0, :])
    assert np.allclose(np.sum(state.mass_flow, axis=1), m_in_tot, rtol=1e-12)

    h_in_flux = np.sum(state.mass_flow[0, :] * state.enthalpy[0, :])
    h_out_flux = np.sum(state.mass_flow[-1, :] * state.enthalpy[-1, :])
    q_tot = np.sum(state.linear_power * geom.dz[:, None])
    assert np.isclose(h_out_flux - h_in_flux, q_tot, rtol=1e-11)

    hot_ch = [5, 6, 9, 10]
    assert np.max(state.void_fraction[:, hot_ch]) > 0.05
    assert 1.0 < np.min(state.dnbr[:, hot_ch]) < 6.0

    fstate = solve_bundle_fuel_rods(geom, state, fluid, spec, q_rod, n_rods_side=n_rods)
    assert np.max(fstate.t_clad_outer[:, 4]) < 626.0


def test_chf_epri_si_analytical_limits_and_wide_range() -> None:
    """Valida a correlação EPRI-1 (Reddy & Fighetti, 1983): referência analítica, limites e faixa ampla."""
    # 1. Ponto de referência analítico PWR nominal (15 MPa, G = 3390 kg/m^2.s, x_eq = 0.05, x_in = -0.20)
    p = 15.0e6
    g = 3390.0
    x_eq = 0.05
    x_in = -0.20
    q_flux = 1.58e6

    p_r = p / 22.120e6
    g_m = g * 737.3381e-6
    q_m = q_flux / 3.15459075e6
    a_ref = 0.5328 * (p_r ** 0.1212) * (g_m ** (-0.3040 - 0.3285 * p_r))
    c_ref = 1.6151 * (p_r ** 1.4066) * (g_m ** (0.4843 - 2.0749 * p_r))
    q_chf_expected = ((a_ref - x_in) / (c_ref + (x_eq - x_in) / q_m)) * 3.15459075e6

    q_chf_val = chf_epri_si(p, g, x_eq, x_in, q_flux, False, 1.0, 1.0)
    assert math.isclose(q_chf_val, q_chf_expected, rel_tol=1e-12)
    assert 1.5e6 < q_chf_val < 2.5e6

    # 2. Monotonicidade em faixa ampla de título (sem saturação artificial em x = 0.30 como na W-3)
    q_sub = chf_epri_si(p, g, -0.10, -0.25, q_flux)
    q_zero = chf_epri_si(p, g, 0.00, -0.25, q_flux)
    q_x30 = chf_epri_si(p, g, 0.30, -0.25, q_flux)
    q_x55 = chf_epri_si(p, g, 0.55, -0.25, q_flux)
    assert q_sub > q_zero > q_x30 > q_x55 > 1.0e4

    # 3. Monotonicidade com fluxo mássico em pressão PWR (15.5 MPa) e sob balanço térmico (10 MPa),
    #    além de cobertura suave em baixa/alta pressão (5.0 a 16.6 MPa)
    assert chf_epri_si(15.5e6, 3500.0, 0.05, -0.20, q_flux) > chf_epri_si(
        15.5e6, 1200.0, 0.05, -0.20, q_flux
    )
    # Sob potência fixa a 10 MPa, maior G reduz (x_eq - x_in) ~ 1/G, elevando estritamente q''_CHF
    assert chf_epri_si(10.0e6, 3500.0, -0.20 + 0.12, -0.20, q_flux) > chf_epri_si(
        10.0e6, 1200.0, -0.20 + 0.35, -0.20, q_flux
    )
    for p_test in (5.0e6, 7.5e6, 10.0e6, 14.7e6, 16.6e6):
        q_p = chf_epri_si(p_test, 2500.0, 0.05, -0.20, q_flux)
        assert 0.8e6 < q_p < 5.0e6

    # 4. Limites físicos dos fatores de correção (parede fria, grade F_g, não-uniforme C_nu e q_flux=0)
    q_cw = chf_epri_si(p, g, x_eq, x_in, q_flux, True, 1.0, 1.0)
    assert q_cw < q_chf_val  # F_C = 1.183 G^0.1 penaliza mais o denominador que F_A = G^0.1 no numerador
    q_grid_hi = chf_epri_si(p, g, x_eq, x_in, q_flux, False, 1.0, 1.5)
    assert q_grid_hi > q_chf_val  # K_grid = 1.5 -> F_g = 0.85 < 1 -> eleva CHF
    q_nu_exit = chf_epri_si(p, g, x_eq, x_in, q_flux, False, 1.6, 1.0)
    assert q_nu_exit < q_chf_val  # Y > 1 (cauda de saída do cosseno) -> C_nu > 1 -> reduz CHF local
    q_zero_flux = chf_epri_si(p, g, x_eq, x_in, 0.0, False, 1.0, 1.0)
    assert math.isfinite(q_zero_flux) and q_zero_flux > 1.0e5


def test_chf_epri_2x2_symmetry_conservation_and_validation() -> None:
    """Valida conservação, simetria exata 2x2 e rejeição de chf_model inválido no backend."""
    geom = build_pwr_square_bundle(
        n_rods=2, pitch=12.6e-3, rod_diameter=9.5e-3, height=3.66, n_z=16,
    )
    fluid = build_analytic_pwr_table(constant_properties=False)
    st = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
    st.mass_flow[0, :] = 3200.0 * geom.area
    st.enthalpy[0, :] = 1.30e6
    st.pressure[-1, :] = 15.5e6
    q_rod = np.full((geom.n_z, 2, 2), 22.0e3, dtype=np.float64)
    st.linear_power[:, :] = map_rod_power_to_subchannels(2, q_rod)

    backend = NumbaCPUBackend()
    metrics = backend.solve_steady_state(
        geom,
        st,
        fluid,
        SolverConfig(
            max_outer_iter=200,
            tol_pressure=1e-9,
            tol_enthalpy=1e-9,
            two_phase=True,
            chf_model="epri",
        ),
    )
    assert metrics["res_pressure"] < 1e-8
    assert np.allclose(np.sum(st.mass_flow, axis=1), np.sum(st.mass_flow[0, :]), rtol=1e-12)
    e_in = float(np.sum(st.mass_flow[0, :] * st.enthalpy[0, :]))
    e_out = float(np.sum(st.mass_flow[-1, :] * st.enthalpy[-1, :]))
    q_tot = float(np.sum(st.linear_power * geom.dz[:, None]))
    assert math.isclose(e_out - e_in, q_tot, rel_tol=1e-11)
    # Simetria 2x2 nos 4 subcanais de canto (0, 2, 6, 8) e nos 4 laterais (1, 3, 5, 7)
    assert np.allclose(st.dnbr[:, 0], st.dnbr[:, 2], rtol=1e-11)
    assert np.allclose(st.dnbr[:, 0], st.dnbr[:, 6], rtol=1e-11)
    assert np.allclose(st.dnbr[:, 0], st.dnbr[:, 8], rtol=1e-11)
    assert np.allclose(st.dnbr[:, 1], st.dnbr[:, 3], rtol=1e-11)
    assert np.allclose(st.dnbr[:, 1], st.dnbr[:, 5], rtol=1e-11)
    assert np.allclose(st.dnbr[:, 1], st.dnbr[:, 7], rtol=1e-11)
    assert 1.0 < metrics["min_dnbr"] < 8.0

    with pytest.raises(ValueError, match="chf_model inválido"):
        backend.solve_steady_state(
            geom, st, fluid, SolverConfig(two_phase=True, chf_model="invalido")
        )


def test_chf_epri_eliminates_low_pressure_psbt_overprediction() -> None:
    """Confirma que EPRI-1 elimina a superestimativa extrema da W-3 em 5 MPa (PSBT Run 02-1430)."""
    npz_path = (
        Path(__file__).resolve().parent.parent
        / "validation"
        / "psbt"
        / "data"
        / "iapws_psbt_full.npz"
    )
    fluid = FluidTable2D.load_npz(npz_path)
    # Condições reais da rodada PSBT A2 02-1430: P = 5.0 MPa, G = 1381 kg/m^2.s, Tin = 125.6 C, Q_exp = 4.36 MW
    geom = build_pwr_square_bundle(
        n_rods=5,
        pitch=12.60e-3,
        rod_diameter=9.50e-3,
        height=3.658,
        n_z=24,
        wall_distance=0.5 * (64.9e-3 - 4.0 * 12.60e-3),
        include_wall_friction=True,
    )
    w = np.full((5, 5), 0.85, dtype=np.float64)
    w[1:4, 1:4] = 1.00
    w /= np.sum(w)
    q_rod = (4.36e6 / 3.658) * np.ones((geom.n_z, 1, 1), dtype=np.float64) * w[None, :, :]
    q_ch = map_rod_power_to_subchannels(5, q_rod)

    p_pa = 5.0e6
    p_grid = fluid.p_min + np.arange(fluid.temp.shape[0], dtype=np.float64) * fluid.dp
    h_grid = fluid.h_min + np.arange(fluid.temp.shape[1], dtype=np.float64) * fluid.dh
    ip = int(np.clip(np.floor((p_pa - fluid.p_min) / fluid.dp), 0, len(p_grid) - 2))
    tp = float(np.clip((p_pa - p_grid[ip]) / fluid.dp, 0.0, 1.0))
    t_prof = (1.0 - tp) * fluid.temp[ip, :] + tp * fluid.temp[ip + 1, :]
    h_f = (1.0 - tp) * fluid.h_f[ip] + tp * fluid.h_f[ip + 1]
    h_in = float(np.interp(125.6 + 273.15, t_prof[h_grid <= h_f], h_grid[h_grid <= h_f]))

    backend = NumbaCPUBackend()
    dnbrs: dict[str, float] = {}
    for model in ("w3", "epri"):
        st = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
        st.mass_flow[0, :] = 1381.0 * geom.area
        st.enthalpy[0, :] = h_in
        st.pressure[-1, :] = p_pa
        st.linear_power[:, :] = q_ch
        m = backend.solve_steady_state(
            geom,
            st,
            fluid,
            SolverConfig(
                max_outer_iter=250,
                tol_pressure=1e-6,
                tol_enthalpy=1e-6,
                relax_axial_flow=0.45,
                relax_crossflow=0.25,
                relax_pressure=0.25,
                beta_mixing=0.06,
                two_phase=True,
                chf_model=model,
            ),
        )
        dnbrs[model] = float(m["min_dnbr"])

    # Na potência crítica experimental (4.36 MW), EPRI-1 prevê DNBR ~ 1.0 (0.75-1.20),
    # enquanto W-3 extrapolada a 5 MPa superestima grosseiramente (DNBR > 1.8)
    assert 0.70 < dnbrs["epri"] < 1.25
    assert dnbrs["w3"] > 1.80


def test_bowring_levy_and_chexal_lellouche_analytical_limits_and_physics() -> None:
    """Valida limites analíticos, física de escorregamento e faixa ampla de Bowring + Chexal-Lellouche."""
    # 1. Bowring + Levy: referência analítica e limites
    p = 15.0e6
    g = 3000.0
    dh = 0.00784
    q_flux = 1.2e6
    rho_f = 602.0
    cp_f = 6650.0
    mu_f = 7.0e-5
    k_f = 0.48
    h_fg = 1.01e6

    # Fluxo térmico nulo reduz exatamente a clamp(x_eq, 0, 1)
    assert bowring_levy_quality(-0.05, 0.0, g, p, dh, rho_f, cp_f, mu_f, k_f, h_fg) == 0.0
    assert bowring_levy_quality(0.25, 0.0, g, p, dh, rho_f, cp_f, mu_f, k_f, h_fg) == 0.25
    assert bowring_levy_quality(1.20, 0.0, g, p, dh, rho_f, cp_f, mu_f, k_f, h_fg) == 1.0

    # Valor analítico exato de Bowring (1962) + Levy (1967)
    eta = (14.0 + 0.1 * (p * 1e-5)) * 1e-6
    v_l = g / rho_f
    re_l = g * dh / mu_f
    pr_l = cp_f * mu_f / k_f
    h_1ph = 0.023 * (re_l ** 0.8) * (pr_l ** 0.4) * k_f / dh
    dt_d = min(eta * q_flux / v_l, q_flux / h_1ph)
    x_d = -cp_f * dt_d / h_fg
    assert bowring_levy_quality(x_d - 1e-4, q_flux, g, p, dh, rho_f, cp_f, mu_f, k_f, h_fg) == 0.0
    x_eq_test = 0.5 * x_d
    x_expected = x_eq_test - x_d * math.exp(x_eq_test / x_d - 1.0)
    x_got = bowring_levy_quality(x_eq_test, q_flux, g, p, dh, rho_f, cp_f, mu_f, k_f, h_fg)
    assert math.isclose(x_got, x_expected, rel_tol=1e-12)
    # Em alto título, converge suavemente para x_eq
    x_hi = bowring_levy_quality(0.35, q_flux, g, p, dh, rho_f, cp_f, mu_f, k_f, h_fg)
    assert math.isclose(x_hi, 0.35, abs_tol=1e-4)

    # Em baixa pressão (5 MPa), Bowring reduz a superestimativa sub-resfriada de Saha-Zuber
    p_lo = 5.0e6
    g_lo = 1380.0
    dh_lo = 0.00609
    q_lo = 1.08e6
    rho_f_lo, cp_f_lo, mu_f_lo, k_f_lo, h_fg_lo = 777.0, 5030.0, 1.00e-4, 0.60, 1.64e6
    x_sz = saha_zuber_levy_quality(-0.025, q_lo, g_lo, dh_lo, cp_f_lo, k_f_lo, h_fg_lo)
    x_bw = bowring_levy_quality(
        -0.025, q_lo, g_lo, p_lo, dh_lo, rho_f_lo, cp_f_lo, mu_f_lo, k_f_lo, h_fg_lo
    )
    assert 0.0 <= x_bw < x_sz

    # 2. Chexal-Lellouche (1992): limites exatos, escorregamento e monotonicidade em 5-15.5 MPa
    states = [
        (5.0e6, 777.0, 25.4, 1.00e-4, 1.80e-5, 22.8e-3),
        (10.0e6, 688.0, 55.5, 8.20e-5, 2.02e-5, 11.9e-3),
        (15.5e6, 594.0, 101.9, 6.85e-5, 2.30e-5, 4.60e-3),
    ]
    alphas_at_x10: list[float] = []
    for p_s, rf, rg, mf, mg, sig in states:
        assert void_fraction_chexal_lellouche(0.0, g, p_s, dh, rf, rg, mf, mg, sig, 9.80665) == 0.0
        assert void_fraction_chexal_lellouche(1.0, g, p_s, dh, rf, rg, mf, mg, sig, 9.80665) == 1.0
        prev = 0.0
        for x in (0.02, 0.10, 0.30, 0.60):
            a_cl = void_fraction_chexal_lellouche(x, g, p_s, dh, rf, rg, mf, mg, sig, 9.80665)
            a_hem = void_fraction_hem(x, rf, rg)
            assert prev < a_cl < 1.0
            if x >= 0.10:
                # Em escoamento bifásico desenvolvido (C_0 > 1), escorregamento impõe alpha_CL < alpha_HEM
                assert a_cl < a_hem
            prev = a_cl
            if x == 0.10:
                alphas_at_x10.append(a_cl)
    # Maior pressão aumenta rho_g/rho_f -> reduz alpha para o mesmo título
    assert alphas_at_x10[0] > alphas_at_x10[1] > alphas_at_x10[2]


def test_chexal_lellouche_bowring_2x2_conservation_symmetry_and_validation() -> None:
    """Valida conservação exata, simetria 2x2 e validação de opções no backend para CL + Bowring."""
    geom = build_pwr_square_bundle(
        n_rods=2, pitch=12.6e-3, rod_diameter=9.5e-3, height=3.66, n_z=16,
    )
    fluid = build_analytic_pwr_table(constant_properties=False)
    st = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
    st.mass_flow[0, :] = 3200.0 * geom.area
    st.enthalpy[0, :] = 1.38e6
    st.pressure[-1, :] = 15.5e6
    q_rod = np.full((geom.n_z, 2, 2), 26.0e3, dtype=np.float64)
    st.linear_power[:, :] = map_rod_power_to_subchannels(2, q_rod)

    backend = NumbaCPUBackend()
    metrics = backend.solve_steady_state(
        geom,
        st,
        fluid,
        SolverConfig(
            max_outer_iter=250,
            tol_pressure=1e-11,
            tol_enthalpy=1e-11,
            relax_axial_flow=0.5,
            relax_crossflow=0.35,
            relax_pressure=0.35,
            two_phase=True,
            void_model="chexal_lellouche",
            subcooled_boiling=True,
            subcooled_boiling_model="bowring",
        ),
    )
    assert metrics["res_pressure"] < 1e-8
    assert metrics["max_void"] > 0.10
    assert np.allclose(np.sum(st.mass_flow, axis=1), np.sum(st.mass_flow[0, :]), rtol=1e-12)
    e_in = float(np.sum(st.mass_flow[0, :] * st.enthalpy[0, :]))
    e_out = float(np.sum(st.mass_flow[-1, :] * st.enthalpy[-1, :]))
    q_tot = float(np.sum(st.linear_power * geom.dz[:, None]))
    assert math.isclose(e_out - e_in, q_tot, rel_tol=1e-11)

    # Simetria 2x2 nos 4 subcanais de canto (0, 2, 6, 8) e nos 4 laterais (1, 3, 5, 7)
    for c_idx in (2, 6, 8):
        assert np.allclose(st.void_fraction[:, 0], st.void_fraction[:, c_idx], atol=1e-11)
        assert np.allclose(st.pressure[:, 0], st.pressure[:, c_idx], rtol=1e-11)
    for s_idx in (3, 5, 7):
        assert np.allclose(st.void_fraction[:, 1], st.void_fraction[:, s_idx], atol=1e-11)
        assert np.allclose(st.pressure[:, 1], st.pressure[:, s_idx], rtol=1e-11)

    with pytest.raises(ValueError, match="void_model inválido"):
        backend.solve_steady_state(
            geom, st, fluid, SolverConfig(two_phase=True, void_model="invalido")
        )
    with pytest.raises(ValueError, match="subcooled_boiling_model inválido"):
        backend.solve_steady_state(
            geom, st, fluid, SolverConfig(two_phase=True, subcooled_boiling_model="invalido")
        )


def test_chexal_lellouche_bowring_psbt_s1_s3_regression() -> None:
    """Regressão PSBT S1 (1.2223, 14.7 MPa) e S3 (3.6461, 5.0 MPa): Bowring + CL elimina viés em 5 MPa."""
    npz_path = (
        Path(__file__).resolve().parent.parent
        / "validation"
        / "psbt"
        / "data"
        / "iapws_psbt_full.npz"
    )
    fluid = FluidTable2D.load_npz(npz_path)
    backend = NumbaCPUBackend()

    # Caso 1: PSBT S1 Run 1.2223 (14.72 MPa, alpha_exp = 0.311)
    geom_s1 = build_psbt_s1_geometry(n_z=32)
    case_s1 = [c for c in PSBT_S1_CASES if c.run_id == "1.2223"][0]
    st_s1 = SubchannelState.allocate(geom_s1.n_z, geom_s1.n_ch, geom_s1.n_gap)
    st_s1.mass_flow[0, 0] = case_s1.mass_flux * geom_s1.area[0]
    st_s1.enthalpy[0, 0] = enthalpy_from_pt(fluid, case_s1.pressure_pa, case_s1.t_inlet_k)
    st_s1.pressure[-1, 0] = case_s1.pressure_pa
    st_s1.linear_power[:, 0] = case_s1.power_w / float(geom_s1.z_nodes[-1])
    backend.solve_steady_state(
        geom_s1,
        st_s1,
        fluid,
        SolverConfig(
            max_outer_iter=200,
            tol_pressure=1e-8,
            tol_enthalpy=1e-8,
            two_phase=True,
            void_model="chexal_lellouche",
            subcooled_boiling=True,
            subcooled_boiling_model="bowring",
        ),
    )
    alpha_s1 = float(np.interp(1.400, geom_s1.z_nodes, st_s1.void_fraction[:, 0]))
    assert abs(alpha_s1 - case_s1.alpha_exp) < 0.06

    # Caso 2: PSBT S3 Run 3.6461 (5.0 MPa, sub-resfriado, alpha_exp = 0.023, SCF = 0.062)
    geom_s3 = build_psbt_single_channel_geometry("S3", n_z=32)
    p_s3 = 50.6 * 98066.5
    g_s3 = 4.96e6 / 3600.0
    q_s3 = 25.2e3
    h_in_s3 = enthalpy_from_pt(fluid, p_s3, 203.9 + 273.15)
    alphas_s3: dict[str, float] = {}
    for label, v_mod, s_mod in (
        ("old_zf_sz", "drift_flux", "saha_zuber"),
        ("new_cl_bw", "chexal_lellouche", "bowring"),
    ):
        st3 = SubchannelState.allocate(geom_s3.n_z, geom_s3.n_ch, geom_s3.n_gap)
        st3.mass_flow[0, 0] = g_s3 * geom_s3.area[0]
        st3.enthalpy[0, 0] = h_in_s3
        st3.pressure[-1, 0] = p_s3
        st3.linear_power[:, 0] = q_s3 / float(geom_s3.z_nodes[-1])
        backend.solve_steady_state(
            geom_s3,
            st3,
            fluid,
            SolverConfig(
                max_outer_iter=200,
                tol_pressure=1e-8,
                tol_enthalpy=1e-8,
                two_phase=True,
                void_model=v_mod,
                subcooled_boiling=True,
                subcooled_boiling_model=s_mod,
            ),
        )
        alphas_s3[label] = float(np.interp(1.400, geom_s3.z_nodes, st3.void_fraction[:, 0]))

    # Bowring + Chexal-Lellouche elimina o viés severo de Saha-Zuber a 5 MPa (~0.23 -> <0.08)
    assert alphas_s3["old_zf_sz"] > 0.15
    assert abs(alphas_s3["new_cl_bw"] - 0.023) < 0.06


def test_beus_two_phase_mixing_multiplier_analytical_and_limits() -> None:
    """Valida limites analíticos, transição slug-anular de Wallis e decaimento hiperbólico de Beus."""
    g = 3200.0
    dh = 0.01178
    rho_f, rho_g, mu_f = 594.0, 101.9, 6.85e-5
    grav = 9.80665
    theta_m = 5.0

    # 1. Redução exata a 1.0 em monofásico (x <= 0) ou quando theta_m <= 1.0
    assert beus_two_phase_mixing_multiplier(0.0, g, dh, rho_f, rho_g, mu_f, grav, theta_m) == 1.0
    assert beus_two_phase_mixing_multiplier(-0.05, g, dh, rho_f, rho_g, mu_f, grav, theta_m) == 1.0
    assert beus_two_phase_mixing_multiplier(0.15, g, dh, rho_f, rho_g, mu_f, grav, 1.0) == 1.0

    # 2. Título de transição analítico de Wallis (j_g* = 0.4 + 0.6 j_f*)
    x_m = (
        0.4 * math.sqrt(rho_f * (rho_f - rho_g) * grav * dh) / g + 0.6
    ) / (math.sqrt(rho_f / rho_g) + 0.6)
    assert 0.15 < x_m < 0.25

    # Rampa linear exata em (0, x_M] e pico exato Theta_M em x = x_M
    th_half = beus_two_phase_mixing_multiplier(0.5 * x_m, g, dh, rho_f, rho_g, mu_f, grav, theta_m)
    assert math.isclose(th_half, 1.0 + 0.5 * (theta_m - 1.0), rel_tol=1e-12)
    th_peak = beus_two_phase_mixing_multiplier(x_m, g, dh, rho_f, rho_g, mu_f, grav, theta_m)
    assert math.isclose(th_peak, theta_m, rel_tol=1e-12)

    # Continuidade na transição x_M e decaimento hiperbólico estrito no regime anular (x > x_M)
    th_left = beus_two_phase_mixing_multiplier(x_m - 1e-7, g, dh, rho_f, rho_g, mu_f, grav, theta_m)
    th_right = beus_two_phase_mixing_multiplier(x_m + 1e-7, g, dh, rho_f, rho_g, mu_f, grav, theta_m)
    assert abs(th_left - th_right) < 1e-3
    th_a1 = beus_two_phase_mixing_multiplier(1.5 * x_m, g, dh, rho_f, rho_g, mu_f, grav, theta_m)
    th_a2 = beus_two_phase_mixing_multiplier(3.0 * x_m, g, dh, rho_f, rho_g, mu_f, grav, theta_m)
    assert theta_m > th_a1 > th_a2 > 1.0

    # Robustez em altíssimo Re (> 1e6) onde 0.57 * Re^0.0417 > 1 sem teto em 0.95*x_M
    th_hire = beus_two_phase_mixing_multiplier(0.50, 9000.0, dh, rho_f, rho_g, mu_f, grav, theta_m)
    assert 1.0 < th_hire < theta_m


def test_beus_two_phase_mixing_bundle_conservation_symmetry_and_flattening() -> None:
    """Valida conservação, simetria 2x2, achatamento de entalpia no canal quente e erros de config."""
    backend = NumbaCPUBackend()
    fluid = build_analytic_pwr_table(constant_properties=False)

    # 1. Simetria exata 2x2 e conservação com Beus ativo
    geom2 = build_pwr_square_bundle(
        n_rods=2, pitch=12.6e-3, rod_diameter=9.5e-3, height=3.66, n_z=16,
    )
    st2 = SubchannelState.allocate(geom2.n_z, geom2.n_ch, geom2.n_gap)
    st2.mass_flow[0, :] = 3200.0 * geom2.area
    st2.enthalpy[0, :] = 1.38e6
    st2.pressure[-1, :] = 15.5e6
    st2.linear_power[:, :] = map_rod_power_to_subchannels(
        2, np.full((geom2.n_z, 2, 2), 26.0e3, dtype=np.float64)
    )
    m2 = backend.solve_steady_state(
        geom2,
        st2,
        fluid,
        SolverConfig(
            max_outer_iter=250,
            tol_pressure=1e-11,
            tol_enthalpy=1e-11,
            relax_axial_flow=0.5,
            relax_crossflow=0.35,
            relax_pressure=0.35,
            beta_mixing=0.04,
            two_phase=True,
            two_phase_mixing_model="beus",
            beus_theta_m=5.0,
        ),
    )
    assert m2["res_pressure"] < 1e-8
    assert np.allclose(np.sum(st2.mass_flow, axis=1), np.sum(st2.mass_flow[0, :]), rtol=1e-12)
    e_in = float(np.sum(st2.mass_flow[0, :] * st2.enthalpy[0, :]))
    e_out = float(np.sum(st2.mass_flow[-1, :] * st2.enthalpy[-1, :]))
    q_tot = float(np.sum(st2.linear_power * geom2.dz[:, None]))
    assert math.isclose(e_out - e_in, q_tot, rel_tol=1e-11)
    for c_idx in (2, 6, 8):
        assert np.allclose(st2.enthalpy[:, 0], st2.enthalpy[:, c_idx], rtol=1e-11)
    for s_idx in (3, 5, 7):
        assert np.allclose(st2.enthalpy[:, 1], st2.enthalpy[:, s_idx], rtol=1e-11)

    # 2. Feixe 3x3 assimétrico em ebulição: Beus reduz F_delta_h (entropia/entalpia no canal quente) e eleva DNBR
    geom3 = build_pwr_square_bundle(
        n_rods=3, pitch=12.6e-3, rod_diameter=9.5e-3, height=3.66, n_z=18,
    )
    q_rod3 = np.full((geom3.n_z, 3, 3), 24.0e3, dtype=np.float64)
    q_rod3[:, 1, 1] *= 1.55
    q_ch3 = map_rod_power_to_subchannels(3, q_rod3)

    res_by_mix: dict[str, tuple[SubchannelState, dict[str, float]]] = {}
    for mix_mode in ("none", "beus"):
        st3 = SubchannelState.allocate(geom3.n_z, geom3.n_ch, geom3.n_gap)
        st3.mass_flow[0, :] = 3200.0 * geom3.area
        st3.enthalpy[0, :] = 1.38e6
        st3.pressure[-1, :] = 15.5e6
        st3.linear_power[:, :] = q_ch3
        m3 = backend.solve_steady_state(
            geom3,
            st3,
            fluid,
            SolverConfig(
                max_outer_iter=250,
                tol_pressure=1e-8,
                tol_enthalpy=1e-8,
                relax_axial_flow=0.5,
                relax_crossflow=0.35,
                relax_pressure=0.35,
                beta_mixing=0.04,
                two_phase=True,
                two_phase_mixing_model=mix_mode,
                beus_theta_m=5.0,
            ),
        )
        assert np.allclose(np.sum(st3.mass_flow, axis=1), np.sum(st3.mass_flow[0, :]), rtol=1e-12)
        e3_in = float(np.sum(st3.mass_flow[0, :] * st3.enthalpy[0, :]))
        e3_out = float(np.sum(st3.mass_flow[-1, :] * st3.enthalpy[-1, :]))
        q3_tot = float(np.sum(st3.linear_power * geom3.dz[:, None]))
        assert math.isclose(e3_out - e3_in, q3_tot, rel_tol=1e-11)
        res_by_mix[mix_mode] = (st3, m3)

    st_none, m_none = res_by_mix["none"]
    st_beus, m_beus = res_by_mix["beus"]
    assert m_beus["f_delta_h"] < m_none["f_delta_h"]
    assert float(np.max(st_beus.enthalpy[-1, :])) < float(np.max(st_none.enthalpy[-1, :]))
    assert m_beus["min_dnbr"] > m_none["min_dnbr"]

    # 3. Validação de configuração inválida
    with pytest.raises(ValueError, match="two_phase_mixing_model inválido"):
        backend.solve_steady_state(
            geom2, st2, fluid, SolverConfig(two_phase=True, two_phase_mixing_model="invalido")
        )
    with pytest.raises(ValueError, match="beus_theta_m inválido"):
        backend.solve_steady_state(
            geom2, st2, fluid, SolverConfig(two_phase=True, beus_theta_m=0.5)
        )


def test_lahey_moody_emvd_enthalpy_offset_analytical_antisymmetry_and_guards() -> None:
    """Valida a identidade analítica, antissimetria exata, limite anular e guarda sub-resfriada do EMVD."""
    rho_f, rho_g, h_fg = 594.0, 101.9, 9.66e5
    k_m = 1.4

    # 1. Limites exatos: monofásico, vapor puro, k_m=0 ou G_i == G_j -> 0.0
    assert (
        lahey_moody_emvd_enthalpy_offset(0.0, 0.0, 3200.0, 2800.0, 1.5e6, 1.4e6, rho_f, rho_g, h_fg, k_m)
        == 0.0
    )
    assert (
        lahey_moody_emvd_enthalpy_offset(1.0, 1.0, 3200.0, 2800.0, 2.6e6, 2.6e6, rho_f, rho_g, h_fg, k_m)
        == 0.0
    )
    assert (
        lahey_moody_emvd_enthalpy_offset(0.35, 0.25, 3200.0, 2800.0, 1.8e6, 1.7e6, rho_f, rho_g, h_fg, 0.0)
        == 0.0
    )
    assert (
        lahey_moody_emvd_enthalpy_offset(0.35, 0.25, 3000.0, 3000.0, 1.8e6, 1.7e6, rho_f, rho_g, h_fg, k_m)
        == 0.0
    )

    # 2. Valor analítico exato (forma não-linear x(alpha_eq)) e antissimetria (i <-> j)
    alpha_i, alpha_j = 0.40, 0.30
    g_i, g_j = 3200.0, 2800.0
    h_i, h_j = 1.85e6, 1.75e6
    a_bar = 0.5 * (alpha_i + alpha_j)
    da_eq = k_m * a_bar * ((g_i - g_j) / (0.5 * (g_i + g_j)))
    a_eq_i = a_bar + 0.5 * da_eq
    a_eq_j = a_bar - 0.5 * da_eq
    x_eq_i = (a_eq_i * rho_g) / (a_eq_i * rho_g + (1.0 - a_eq_i) * rho_f)
    x_eq_j = (a_eq_j * rho_g) / (a_eq_j * rho_g + (1.0 - a_eq_j) * rho_f)
    dh_expected = h_fg * (x_eq_i - x_eq_j)
    dh_ij = lahey_moody_emvd_enthalpy_offset(
        alpha_i, alpha_j, g_i, g_j, h_i, h_j, rho_f, rho_g, h_fg, k_m
    )
    dh_ji = lahey_moody_emvd_enthalpy_offset(
        alpha_j, alpha_i, g_j, g_i, h_j, h_i, rho_f, rho_g, h_fg, k_m
    )
    assert dh_ij > 0.0
    assert math.isclose(dh_ij, dh_expected, rel_tol=1e-12)
    assert math.isclose(dh_ij, -dh_ji, rel_tol=1e-12)

    # 3. Limitação estrita <= h_fg e atenuação suave no regime anular (5 MPa, alpha = 0.90 -> 0.98)
    dh_ann_90 = lahey_moody_emvd_enthalpy_offset(
        0.92, 0.88, 2000.0, 1400.0, 2.2e6, 2.0e6, 777.0, 25.4, 1.64e6, k_m
    )
    dh_ann_98 = lahey_moody_emvd_enthalpy_offset(
        0.99, 0.97, 2000.0, 1400.0, 2.5e6, 2.4e6, 777.0, 25.4, 1.64e6, k_m
    )
    assert 0.0 < dh_ann_90 < 1.64e6
    assert 0.0 < dh_ann_98 < dh_ann_90

    # 4. Guarda física em canal doador sub-resfriado (alpha_j == 0): limita a max(h_i - h_j, 0) e preserva antissimetria
    dh_sub_ij = lahey_moody_emvd_enthalpy_offset(
        0.30, 0.0, 3400.0, 2600.0, 1.65e6, 1.64e6, rho_f, rho_g, h_fg, k_m
    )
    dh_sub_ji = lahey_moody_emvd_enthalpy_offset(
        0.0, 0.30, 2600.0, 3400.0, 1.64e6, 1.65e6, rho_f, rho_g, h_fg, k_m
    )
    assert math.isclose(dh_sub_ij, 1.0e4, rel_tol=1e-12)
    assert math.isclose(dh_sub_ij, -dh_sub_ji, rel_tol=1e-12)


def test_emvd_bundle_conservation_symmetry_void_migration_and_validation() -> None:
    """Valida conservação, simetria 2x2 e migração de vapor ao subcanal central de maior G sob EMVD."""
    backend = NumbaCPUBackend()
    fluid = build_analytic_pwr_table(constant_properties=False)
    geom = build_pwr_square_bundle(
        n_rods=2,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=3.66,
        n_z=16,
        include_wall_friction=True,
    )
    q_ch = map_rod_power_to_subchannels(2, np.full((geom.n_z, 2, 2), 26.0e3, dtype=np.float64))

    states: dict[str, SubchannelState] = {}
    for vd_mode in ("none", "lahey_moody"):
        st = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
        st.mass_flow[0, :] = 3200.0 * geom.area
        st.enthalpy[0, :] = 1.40e6
        st.pressure[-1, :] = 15.5e6
        st.linear_power[:, :] = q_ch
        m = backend.solve_steady_state(
            geom,
            st,
            fluid,
            SolverConfig(
                max_outer_iter=250,
                tol_pressure=1e-10,
                tol_enthalpy=1e-10,
                relax_axial_flow=0.5,
                relax_crossflow=0.35,
                relax_pressure=0.35,
                beta_mixing=0.05,
                two_phase=True,
                two_phase_mixing_model="beus",
                beus_theta_m=5.0,
                void_drift_model=vd_mode,
                void_drift_km=1.4,
            ),
        )
        assert m["res_pressure"] < 1e-9
        assert np.allclose(np.sum(st.mass_flow, axis=1), np.sum(st.mass_flow[0, :]), rtol=1e-12)
        e_in = float(np.sum(st.mass_flow[0, :] * st.enthalpy[0, :]))
        e_out = float(np.sum(st.mass_flow[-1, :] * st.enthalpy[-1, :]))
        q_tot = float(np.sum(st.linear_power * geom.dz[:, None]))
        assert math.isclose(e_out - e_in, q_tot, rel_tol=1e-11)
        for c_idx in (2, 6, 8):
            assert np.allclose(st.enthalpy[:, 0], st.enthalpy[:, c_idx], rtol=1e-10)
            assert np.allclose(st.void_fraction[:, 0], st.void_fraction[:, c_idx], atol=1e-10)
        for s_idx in (3, 5, 7):
            assert np.allclose(st.enthalpy[:, 1], st.enthalpy[:, s_idx], rtol=1e-10)
            assert np.allclose(st.void_fraction[:, 1], st.void_fraction[:, s_idx], atol=1e-10)
        states[vd_mode] = st

    # No duto encaixotado 2x2, o canal central (4) tem maior D_h e maior G que os laterais (1,3,5,7):
    # o EMVD de Lahey & Moody concentra mais vapor/entalpia no canal central (4)
    st_em = states["none"]
    st_emvd = states["lahey_moody"]
    g_center = float(st_emvd.mass_flow[-1, 4] / geom.area[4])
    g_side = float(st_emvd.mass_flow[-1, 1] / geom.area[1])
    assert g_center > g_side
    assert float(st_emvd.void_fraction[-1, 4]) > float(st_em.void_fraction[-1, 4]) + 1e-3
    assert float(st_emvd.enthalpy[-1, 4]) > float(st_em.enthalpy[-1, 4]) + 1.0e3

    # Validação de opções inválidas
    with pytest.raises(ValueError, match="void_drift_model inválido"):
        backend.solve_steady_state(
            geom, st_em, fluid, SolverConfig(two_phase=True, void_drift_model="invalido")
        )
    with pytest.raises(ValueError, match="void_drift_km inválido"):
        backend.solve_steady_state(
            geom, st_em, fluid, SolverConfig(two_phase=True, void_drift_km=-0.1)
        )
