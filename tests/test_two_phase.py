import numpy as np

from pysubchannel.backends.base import SolverConfig
from pysubchannel.backends.numba_cpu import NumbaCPUBackend
from pysubchannel.closures.two_phase import (
    chf_westinghouse_w3_si,
    phi2_muller_steinhagen_heck,
    thom_boiling_wall_superheat,
    void_fraction_drift_flux,
    void_fraction_hem,
)
from pysubchannel.core.builders import build_pwr_square_bundle, map_rod_power_to_subchannels
from pysubchannel.core.fuel import FuelRodSpec, solve_bundle_fuel_rods
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.core.state import SubchannelState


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
