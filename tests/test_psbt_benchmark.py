import numpy as np

from pysubchannel.backends.base import SolverConfig
from pysubchannel.backends.numba_cpu import NumbaCPUBackend
from pysubchannel.benchmarks.psbt import (
    PSBT_B5_RUN_5_1121,
    PSBT_S1_CASES,
    build_psbt_b5_geometry,
    build_psbt_b5_power_type_a,
    build_psbt_s1_geometry,
    enthalpy_from_pt,
)
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.core.state import SubchannelState


def test_psbt_s1_subcooled_and_saturated_void_trends():
    """Verifica que Drift-Flux + Saha-Zuber captura ebulição sub-resfriada e escorregamento em S1."""
    geom = build_psbt_s1_geometry(n_z=32)
    fluid = build_analytic_pwr_table(p_min=13.0e6, p_max=17.5e6, n_p=24, h_min=1.05e6, h_max=2.70e6, n_h=150)
    backend = NumbaCPUBackend()

    alphas_df = []
    alphas_hem = []
    for case in PSBT_S1_CASES:
        h_in = enthalpy_from_pt(fluid, case.pressure_pa, case.t_inlet_k)
        q_lin = case.power_w / float(geom.z_nodes[-1])

        for model, bucket in (("drift_flux", alphas_df), ("hem", alphas_hem)):
            st = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
            st.mass_flow[0, 0] = case.mass_flux * geom.area[0]
            st.enthalpy[0, 0] = h_in
            st.pressure[-1, 0] = case.pressure_pa
            st.linear_power[:, 0] = q_lin
            backend.solve_steady_state(
                geom,
                st,
                fluid,
                SolverConfig(
                    max_outer_iter=200,
                    tol_pressure=1e-8,
                    tol_enthalpy=1e-8,
                    two_phase=True,
                    void_model=model,
                    subcooled_boiling=(model == "drift_flux"),
                ),
            )
            bucket.append(float(np.interp(1.400, geom.z_nodes, st.void_fraction[:, 0])))

    # Monotonicidade física entre os 3 casos (1.2211 < 1.2223 < 1.2237)
    assert alphas_df[0] < alphas_df[1] < alphas_df[2]
    # Em ebulição saturada (1.2223 e 1.2237), Drift-Flux prevê menor vazio que HEM (S > 1)
    assert alphas_df[1] < alphas_hem[1]
    assert alphas_df[2] < alphas_hem[2]


def test_psbt_b5_5x5_bundle_conservation_and_void():
    """Verifica conservação exata e geração de vazio no feixe 5x5 PSBT B5 (Run 5.1121)."""
    geom = build_psbt_b5_geometry(n_z=24)
    assert geom.n_ch == 36
    assert geom.n_gap == 60

    fluid = build_analytic_pwr_table(p_min=13.0e6, p_max=17.5e6, n_p=24, h_min=1.05e6, h_max=2.70e6, n_h=150)
    _, q_ch = build_psbt_b5_power_type_a(geom.n_z, PSBT_B5_RUN_5_1121.power_w)
    h_in = enthalpy_from_pt(fluid, PSBT_B5_RUN_5_1121.pressure_pa, PSBT_B5_RUN_5_1121.t_inlet_k)

    st = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
    st.mass_flow[0, :] = PSBT_B5_RUN_5_1121.mass_flux * geom.area
    st.enthalpy[0, :] = h_in
    st.pressure[-1, :] = PSBT_B5_RUN_5_1121.pressure_pa
    st.linear_power[:, :] = q_ch

    cfg = SolverConfig(
        max_outer_iter=250,
        tol_pressure=1e-7,
        tol_enthalpy=1e-7,
        relax_axial_flow=0.6,
        relax_crossflow=0.4,
        relax_pressure=0.4,
        beta_mixing=0.02,
        two_phase=True,
        void_model="drift_flux",
        subcooled_boiling=True,
    )
    metrics = NumbaCPUBackend().solve_steady_state(geom, st, fluid, cfg)
    assert metrics["res_pressure"] < 1e-6

    m_in_tot = np.sum(st.mass_flow[0, :])
    assert np.allclose(np.sum(st.mass_flow, axis=1), m_in_tot, rtol=1e-12)

    h_in_flux = np.sum(st.mass_flow[0, :] * st.enthalpy[0, :])
    h_out_flux = np.sum(st.mass_flow[-1, :] * st.enthalpy[-1, :])
    q_tot = np.sum(st.linear_power * geom.dz[:, None])
    assert np.isclose(h_out_flux - h_in_flux, q_tot, rtol=1e-11)

    central4 = [14, 15, 20, 21]
    alpha_c4 = float(np.interp(PSBT_B5_RUN_5_1121.z_meas_m, geom.z_nodes, np.mean(st.void_fraction[:, central4], axis=1)))
    assert 0.05 < alpha_c4 < 0.45
