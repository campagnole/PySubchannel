import numpy as np

from pysubchannel.backends.base import SolverConfig
from pysubchannel.backends.numba_cpu import NumbaCPUBackend
from pysubchannel.closures.friction import darcy_friction_mcadams
from pysubchannel.core.builders import build_pwr_square_bundle, map_rod_power_to_subchannels
from pysubchannel.core.geometry import SubchannelGeometry, build_channel_gap_csr
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.core.state import SubchannelState


def test_1d_analytical_channel_drop_and_enthalpy():
    """Verify exact 1D pressure drop (friction + gravity) and enthalpy rise."""
    n_z = 20
    height = 3.66
    area = np.array([8.8e-5], dtype=np.float64)
    pw = np.array([0.030], dtype=np.float64)
    dh = 4.0 * area / pw

    z_nodes = np.linspace(0.0, height, n_z + 1, dtype=np.float64)
    dz = np.diff(z_nodes)
    gf = np.empty(0, dtype=np.int32)
    gt = np.empty(0, dtype=np.int32)
    ptr, idx, sgn = build_channel_gap_csr(1, gf, gt)

    geom = SubchannelGeometry(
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

    fluid = build_analytic_pwr_table(constant_properties=True)
    state = SubchannelState.allocate(n_z, 1, 0)
    m_in = 0.30
    h_in = 1.25e6
    p_out = 15.5e6
    q_lin = 20.0e3

    state.mass_flow[0, 0] = m_in
    state.enthalpy[0, 0] = h_in
    state.pressure[-1, 0] = p_out
    state.linear_power[:, 0] = q_lin

    cfg = SolverConfig(max_outer_iter=150, tol_pressure=1e-11, tol_enthalpy=1e-11)
    NumbaCPUBackend().solve_steady_state(geom, state, fluid, cfg)

    # Exact analytical solution (constant properties: rho=710, mu=8.6e-5)
    rho = 710.0
    mu = 8.6e-5
    re = m_in * dh[0] / (area[0] * mu)
    f = darcy_friction_mcadams(re)
    u = m_in / (rho * area[0])
    dp_exact = (f * height / dh[0]) * 0.5 * rho * u * u + rho * cfg.gravity * height
    h_out_exact = h_in + q_lin * height / m_in

    assert np.isclose(state.pressure[0, 0] - p_out, dp_exact, rtol=1e-6)
    assert np.isclose(state.enthalpy[-1, 0], h_out_exact, rtol=1e-12)
    assert np.allclose(state.mass_flow[:, 0], m_in, rtol=1e-14)


def test_perfect_symmetry_2x2_rod_bundle():
    """In a perfectly symmetric 2x2 bundle with uniform power, the solution preserves symmetry."""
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
    q_rod = np.full((geom.n_z, 2, 2), 16.0e3)
    state.linear_power[:, :] = map_rod_power_to_subchannels(2, q_rod)

    cfg = SolverConfig(max_outer_iter=150, tol_pressure=1e-10, tol_enthalpy=1e-10)
    NumbaCPUBackend().solve_steady_state(geom, state, fluid, cfg)

    # The 4 corners (0, 2, 6, 8) must be identical to each other, and likewise the 4 edges (1, 3, 5, 7)
    corners = [0, 2, 6, 8]
    edges = [1, 3, 5, 7]
    for c in corners[1:]:
        assert np.allclose(state.enthalpy[:, c], state.enthalpy[:, corners[0]], rtol=1e-12)
        assert np.allclose(state.pressure[:, c], state.pressure[:, corners[0]], rtol=1e-12)
    for e in edges[1:]:
        assert np.allclose(state.enthalpy[:, e], state.enthalpy[:, edges[0]], rtol=1e-12)
        assert np.allclose(state.pressure[:, e], state.pressure[:, edges[0]], rtol=1e-12)


def test_conservation_and_crossflow_asymmetric_3x3_bundle():
    """Verify exact mass/energy conservation and physical cross-flow in an asymmetric 3x3 bundle."""
    geom = build_pwr_square_bundle(
        n_rods=3, pitch=12.6e-3, rod_diameter=9.5e-3, height=3.66, n_z=16,
    )
    geom.k_grid[8, 5] = 2.0  # Partial grid blockage in inner subchannel 5

    fluid = build_analytic_pwr_table(constant_properties=False)
    state = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)

    state.mass_flow[0, :] = 3500.0 * geom.area
    state.enthalpy[0, :] = 1.29e6
    state.pressure[-1, :] = 15.5e6

    q_rod = np.full((geom.n_z, 3, 3), 18.0e3)
    q_rod[:, 1, 1] *= 1.5
    state.linear_power[:, :] = map_rod_power_to_subchannels(3, q_rod)

    cfg = SolverConfig(max_outer_iter=200, tol_pressure=1e-9, tol_enthalpy=1e-9)
    metrics = NumbaCPUBackend().solve_steady_state(geom, state, fluid, cfg)
    assert metrics["res_pressure"] < 1e-8

    # Exact global mass conservation at all axial planes
    m_in_tot = np.sum(state.mass_flow[0, :])
    assert np.allclose(np.sum(state.mass_flow, axis=1), m_in_tot, rtol=1e-12)

    # Exact global energy conservation
    h_in_flux = np.sum(state.mass_flow[0, :] * state.enthalpy[0, :])
    h_out_flux = np.sum(state.mass_flow[-1, :] * state.enthalpy[-1, :])
    q_tot = np.sum(state.linear_power * geom.dz[:, None])
    assert np.isclose(h_out_flux - h_in_flux, q_tot, rtol=1e-11)

    # Non-zero cross-flow must occur due to power asymmetry and grid blockage
    assert np.max(np.abs(state.cross_flow)) > 1e-3
