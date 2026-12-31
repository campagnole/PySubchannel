import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from pysubchannel.backends.base import SolverConfig
from pysubchannel.backends.numba_cpu import NumbaCPUBackend, compute_hot_channel_factors
from pysubchannel.core.builders import (
    PWRAssembly,
    build_pwr_square_bundle,
    map_rod_power_to_subchannels,
)
from pysubchannel.core.geometry import SubchannelGeometry, build_channel_gap_csr
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.core.state import SubchannelState
from pysubchannel.io.vtk_export import export_subchannels_vtu


def _single_channel_geom(n_z: int = 24, height: float = 3.66) -> SubchannelGeometry:
    area = np.array([8.8e-5], dtype=np.float64)
    pw = np.array([0.030], dtype=np.float64)
    dh = 4.0 * area / pw
    z_nodes = np.linspace(0.0, height, n_z + 1, dtype=np.float64)
    dz = np.diff(z_nodes)
    gf = np.empty(0, dtype=np.int32)
    gt = np.empty(0, dtype=np.int32)
    ptr, idx, sgn = build_channel_gap_csr(1, gf, gt)
    return SubchannelGeometry(
        z_nodes=z_nodes,
        dz=dz,
        area=area,
        wetted_perim=pw,
        heated_perim=pw.copy(),
        dh=dh,
        gap_from=gf,
        gap_to=gt,
        gap_width=np.empty(0, dtype=np.float64),
        gap_length=np.empty(0, dtype=np.float64),
        ch_gap_ptr=ptr,
        ch_gap_indices=idx,
        ch_gap_sign=sgn,
        k_grid=np.zeros((n_z, 1), dtype=np.float64),
    )


def test_1d_analytical_hot_channel_factors_uniform_and_sine():
    """In a 1D channel: F_dH == 1.0 always; F_Q == 1.0 (uniform) or max(axial)/mean(axial) (sine)."""
    geom = _single_channel_geom(n_z=30, height=3.66)
    fluid = build_analytic_pwr_table(constant_properties=True)
    backend = NumbaCPUBackend()

    # Case 1: uniform power
    st_u = SubchannelState.allocate(geom.n_z, 1, 0)
    st_u.mass_flow[0, 0] = 0.30
    st_u.enthalpy[0, 0] = 1.25e6
    st_u.pressure[-1, 0] = 15.5e6
    st_u.linear_power[:, 0] = 20.0e3

    metrics_u = backend.solve_steady_state(
        geom, st_u, fluid, SolverConfig(max_outer_iter=100, tol_pressure=1e-10, tol_enthalpy=1e-10)
    )
    assert np.allclose(st_u.f_delta_h, 1.0, rtol=1e-13)
    assert np.allclose(st_u.f_q, 1.0, rtol=1e-13)
    assert np.allclose(st_u.f_radial, 1.0, rtol=1e-13)
    assert np.isclose(metrics_u["f_delta_h"], 1.0, rtol=1e-13)
    assert np.isclose(metrics_u["f_q"], 1.0, rtol=1e-13)

    # Case 2: sinusoidal axial profile
    z_mid = 0.5 * (geom.z_nodes[:-1] + geom.z_nodes[1:])
    axial = np.sin(np.pi * z_mid / 3.66)
    axial /= float(np.mean(axial))
    expected_fq = float(np.max(axial))  # ~ pi/2 ≈ 1.570

    st_s = SubchannelState.allocate(geom.n_z, 1, 0)
    st_s.mass_flow[0, 0] = 0.30
    st_s.enthalpy[0, 0] = 1.25e6
    st_s.pressure[-1, 0] = 15.5e6
    st_s.linear_power[:, 0] = 20.0e3 * axial

    metrics_s = backend.solve_steady_state(
        geom, st_s, fluid, SolverConfig(max_outer_iter=100, tol_pressure=1e-10, tol_enthalpy=1e-10)
    )
    assert np.allclose(st_s.f_delta_h, 1.0, rtol=1e-13)
    assert np.isclose(metrics_s["f_q"], expected_fq, rtol=1e-13)
    assert np.allclose(st_s.f_q[:, 0], axial, rtol=1e-13)
    assert np.isclose(st_s.f_radial[0], 1.0, rtol=1e-13)


def test_2x2_symmetry_and_exact_weighted_identities():
    """Verify exact symmetry and weighted-average == 1.0 identities for F_dH, F_Q, and F_R."""
    geom = build_pwr_square_bundle(
        n_rods=2,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=2.0,
        n_z=10,
        wall_distance=0.5 * 12.6e-3,
        include_wall_friction=False,
    )
    fluid = build_analytic_pwr_table(constant_properties=False)
    state = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
    state.mass_flow[0, :] = 3500.0 * geom.area
    state.enthalpy[0, :] = 1.28e6
    state.pressure[-1, :] = 15.5e6

    q_rod = np.full((geom.n_z, 2, 2), 18.0e3, dtype=np.float64)
    state.linear_power[:, :] = map_rod_power_to_subchannels(2, q_rod)

    NumbaCPUBackend().solve_steady_state(
        geom, state, fluid, SolverConfig(max_outer_iter=150, tol_pressure=1e-10, tol_enthalpy=1e-10)
    )

    # Exact identity: mass-flow-weighted mean of F_dH at each plane n >= 1 is 1.0
    for n in range(1, geom.n_z + 1):
        weighted_fdh = np.sum(state.mass_flow[n, :] * state.f_delta_h[n, :]) / np.sum(
            state.mass_flow[n, :]
        )
        assert np.isclose(weighted_fdh, 1.0, rtol=1e-12)

    # Exact identity: heated-area-weighted mean of F_Q and F_R is 1.0
    a_h_cell = geom.dz[:, None] * geom.heated_perim[None, :]
    weighted_fq = np.sum(state.f_q * a_h_cell) / np.sum(a_h_cell)
    weighted_fr = np.sum(state.f_radial * geom.heated_perim) / np.sum(geom.heated_perim)
    assert np.isclose(weighted_fq, 1.0, rtol=1e-13)
    assert np.isclose(weighted_fr, 1.0, rtol=1e-13)

    # Exact symmetry across corners (0, 2, 6, 8) and edges (1, 3, 5, 7)
    for c in (2, 6, 8):
        assert np.allclose(state.f_delta_h[:, c], state.f_delta_h[:, 0], rtol=1e-12)
    for e in (3, 5, 7):
        assert np.allclose(state.f_delta_h[:, e], state.f_delta_h[:, 1], rtol=1e-12)


def test_mixing_reduces_hot_channel_factor_and_vtk_export(tmp_path: Path):
    """In a 3x3 bundle with a hot rod, higher turbulent mixing beta_T lowers F_dH; VTK exports F_dH."""
    geom = build_pwr_square_bundle(
        n_rods=3, pitch=12.6e-3, rod_diameter=9.5e-3, height=3.66, n_z=16
    )
    fluid = build_analytic_pwr_table(constant_properties=False)
    z_mid = 0.5 * (geom.z_nodes[:-1] + geom.z_nodes[1:])
    axial = np.sin(np.pi * z_mid / 3.66)
    axial /= float(np.mean(axial))

    q_rod = np.full((geom.n_z, 3, 3), 20.0e3, dtype=np.float64) * axial[:, None, None]
    q_rod[:, 1, 1] *= 1.60
    q_ch = map_rod_power_to_subchannels(3, q_rod)

    results = {}
    for beta in (0.002, 0.05):
        st = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
        st.mass_flow[0, :] = 3400.0 * geom.area
        st.enthalpy[0, :] = 1.29e6
        st.pressure[-1, :] = 15.5e6
        st.linear_power[:, :] = q_ch
        cfg = SolverConfig(
            max_outer_iter=200,
            tol_pressure=1e-9,
            tol_enthalpy=1e-9,
            beta_mixing=beta,
            two_phase=True,
        )
        m = NumbaCPUBackend().solve_steady_state(geom, st, fluid, cfg)
        results[beta] = (m, st)

    m_low, st_low = results[0.002]
    m_high, _ = results[0.05]

    # Interior hot subchannels (5, 6, 9, 10) have F_dH > 1.0 and stronger mixing attenuates F_dH
    assert m_low["f_delta_h"] > 1.05
    assert m_high["f_delta_h"] < m_low["f_delta_h"]
    assert m_low["f_q"] > m_low["f_radial_max"] > 1.0

    # Verify mass-flow-weighted identity in two-phase regime
    w_fdh = np.sum(st_low.mass_flow[-1, :] * st_low.f_delta_h[-1, :]) / np.sum(
        st_low.mass_flow[-1, :]
    )
    assert np.isclose(w_fdh, 1.0, rtol=1e-12)

    # Verify export of f_delta_h, f_q, and f_radial fields in VTK
    vtu_path = export_subchannels_vtu(tmp_path / "hcf_sub.vtu", geom, st_low, 3, 12.6e-3)
    root = ET.parse(vtu_path).getroot()
    names = {el.attrib.get("Name") for el in root.findall(".//CellData/DataArray")}
    assert {"f_delta_h", "f_q", "f_radial"}.issubset(names)


def test_hot_channel_factors_with_guide_tubes_in_17x17_assembly():
    """In a 17x17 assembly with 25 guide tubes, exact identities hold and channels near tubes are cooler."""
    asm = PWRAssembly.vera_17x17(n_z=10)
    geom = asm.build_geometry()
    fluid = build_analytic_pwr_table(constant_properties=False)
    state = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
    state.mass_flow[0, :] = 3500.0 * geom.area
    state.enthalpy[0, :] = 1.29e6
    state.pressure[-1, :] = 15.5e6

    q_rod = np.full((geom.n_z, 17, 17), 18.0e3, dtype=np.float64)
    q_rod[:, 8, 7] *= 1.35  # Hot rod adjacent to central instrument tube (8, 8)
    state.linear_power[:, :] = asm.map_rod_power(q_rod)

    NumbaCPUBackend().solve_steady_state(
        geom,
        state,
        fluid,
        SolverConfig(max_outer_iter=200, tol_pressure=1e-8, tol_enthalpy=1e-8, two_phase=True),
    )
    hcf = compute_hot_channel_factors(geom, state)

    assert hcf["f_delta_h"] > 1.05
    assert hcf["f_q"] > 1.05
    w_fdh = np.sum(state.mass_flow[-1, :] * state.f_delta_h[-1, :]) / np.sum(state.mass_flow[-1, :])
    assert np.isclose(w_fdh, 1.0, rtol=1e-12)
    # Subchannel next to instrument tube (8, 8) without hot rod (9, 9) is cooler
    # than an interior subchannel surrounded by 4 fuel rods (7, 10) and cooler than the hot channel
    ch_near_gt = 9 * 18 + 9
    ch_interior_4fuel = 7 * 18 + 10
    assert state.f_delta_h[-1, ch_near_gt] < state.f_delta_h[-1, ch_interior_4fuel]
    assert state.f_delta_h[-1, ch_near_gt] < hcf["f_delta_h"]
