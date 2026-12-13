from pathlib import Path

import numpy as np
import pytest

from pysubchannel.backends.base import SolverConfig
from pysubchannel.backends.numba_cpu import NumbaCPUBackend
from pysubchannel.benchmarks.psbt import (
    PSBT_B5_RUN_5_1121,
    PSBT_S1_CASES,
    PSBT_SINGLE_CHANNEL_TABLE13,
    build_psbt_b5_geometry,
    build_psbt_b5_power_type_a,
    build_psbt_s1_geometry,
    build_psbt_single_channel_geometry,
    enthalpy_from_pt,
)
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.core.state import FluidTable2D, SubchannelState


def test_psbt_single_channel_table13_dimensions() -> None:
    """Valida as dimensões experimentais SI da Tabela 13 (OECD/NEA PSBT Vol. I) para S1–S4."""
    geom_s1 = build_psbt_s1_geometry(n_z=32)
    assert geom_s1.n_ch == 1
    assert geom_s1.n_gap == 0
    assert np.isclose(geom_s1.area[0], 107.098e-6, rtol=1e-12)
    assert np.isclose(geom_s1.heated_perim[0], 29.845e-3, rtol=1e-12)
    assert np.isclose(geom_s1.wetted_perim[0], 54.645e-3, rtol=1e-12)
    assert np.isclose(geom_s1.dh[0], 4.0 * 107.098e-6 / 54.645e-3, rtol=1e-12)
    assert np.isclose(geom_s1.z_nodes[-1], 1.555, rtol=1e-12)

    for key, (area_exp, ph_exp, pw_exp) in PSBT_SINGLE_CHANNEL_TABLE13.items():
        g = build_psbt_single_channel_geometry(key.lower(), n_z=16)
        assert np.isclose(g.area[0], area_exp, rtol=1e-12)
        assert np.isclose(g.heated_perim[0], ph_exp, rtol=1e-12)
        assert np.isclose(g.wetted_perim[0], pw_exp, rtol=1e-12)
        assert np.isclose(g.dh[0], 4.0 * area_exp / pw_exp, rtol=1e-12)

    with pytest.raises(ValueError, match="Tipo de subcanal PSBT inválido"):
        build_psbt_single_channel_geometry("S9")


def test_psbt_s1_run_12223_conservation_and_oecd_quality() -> None:
    """Confirma conservação exata e título de equilíbrio OECD Tab. AI-2 (~0.046) na Run 1.2223."""
    npz_path = (
        Path(__file__).resolve().parent.parent
        / "validation"
        / "psbt"
        / "data"
        / "iapws_psbt_full.npz"
    )
    fluid = FluidTable2D.load_npz(npz_path)
    geom = build_psbt_s1_geometry(n_z=32)
    case = [c for c in PSBT_S1_CASES if c.run_id == "1.2223"][0]

    h_in = enthalpy_from_pt(fluid, case.pressure_pa, case.t_inlet_k)
    q_lin = case.power_w / float(geom.z_nodes[-1])
    st = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
    st.mass_flow[0, 0] = case.mass_flux * geom.area[0]
    st.enthalpy[0, 0] = h_in
    st.pressure[-1, 0] = case.pressure_pa
    st.linear_power[:, 0] = q_lin

    NumbaCPUBackend().solve_steady_state(
        geom,
        st,
        fluid,
        SolverConfig(
            max_outer_iter=200,
            tol_pressure=1e-8,
            tol_enthalpy=1e-8,
            two_phase=True,
            void_model="drift_flux",
            subcooled_boiling=True,
        ),
    )

    m_in = float(st.mass_flow[0, 0])
    assert np.allclose(st.mass_flow[:, 0], m_in, rtol=1e-12)
    e_err = abs(m_in * (float(st.enthalpy[-1, 0]) - h_in) - case.power_w) / case.power_w
    assert e_err < 1e-11

    # Balanço analítico 1D em z = 1.400 m e título de equilíbrio OECD Vol. II Tab. AI-2 (0.0460)
    h_1400 = float(np.interp(1.400, geom.z_nodes, st.enthalpy[:, 0]))
    h_1400_exact = h_in + (q_lin * 1.400) / m_in
    assert np.isclose(h_1400, h_1400_exact, rtol=1e-11)

    x_eq_1400 = float(np.interp(1.400, geom.z_nodes, st.quality_eq[:, 0]))
    assert abs(x_eq_1400 - 0.0460) < 0.002


def test_psbt_s1_subcooled_and_saturated_void_trends():
    """Verifica que Drift-Flux + Saha-Zuber captura ebulição sub-resfriada e escorregamento em S1."""
    geom = build_psbt_s1_geometry(n_z=32)
    fluid = build_analytic_pwr_table(p_min=13.0e6, p_max=17.5e6, n_p=24, h_min=1.05e6, h_max=2.70e6, n_h=150)
    backend = NumbaCPUBackend()

    alphas_df = []
    alphas_df_nosub = []
    alphas_hem = []
    for case in PSBT_S1_CASES:
        h_in = enthalpy_from_pt(fluid, case.pressure_pa, case.t_inlet_k)
        q_lin = case.power_w / float(geom.z_nodes[-1])

        for model, sub_boil, bucket in (
            ("drift_flux", True, alphas_df),
            ("drift_flux", False, alphas_df_nosub),
            ("hem", False, alphas_hem),
        ):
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
                    subcooled_boiling=sub_boil,
                ),
            )
            bucket.append(float(np.interp(1.400, geom.z_nodes, st.void_fraction[:, 0])))

    # Monotonicidade física entre os 3 casos (1.2211 < 1.2223 < 1.2237)
    assert alphas_df[0] < alphas_df[1] < alphas_df[2]
    # No regime sub-resfriado (1.2211), Saha-Zuber/Levy gera vazio enquanto HEM é nulo
    assert alphas_df[0] > 0.0 and alphas_hem[0] == 0.0
    # Sob mesmo título de equilíbrio (subcooled_boiling=False), Drift-Flux < HEM (S > 1)
    assert alphas_df_nosub[1] < alphas_hem[1]
    assert alphas_df_nosub[2] < alphas_hem[2]
    # Em ebulição saturada desenvolvida (1.2237), o escorregamento domina mesmo com Levy ativo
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
