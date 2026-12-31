from __future__ import annotations

import numpy as np

from pysubchannel.coupling.common.mesh_mapper import (
    MeshMapper,
    build_box_overlap_matrix,
)


def test_identity_1to1_exact_conservation_and_passthrough() -> None:
    n_z, n_ch = 8, 9
    mapper = MeshMapper.identity_1to1(n_z * n_ch, n_axial=n_z, n_lateral=n_ch)
    rng = np.random.default_rng(123)
    p = rng.uniform(1.0e3, 5.0e4, size=(n_z, n_ch))
    p_mapped = mapper.map_power_total_w(p)
    assert p_mapped.shape == p.shape
    assert np.allclose(p_mapped, p, rtol=0.0, atol=1.0e-15)
    assert mapper.verify_conservation(p, p_mapped, tol=1.0e-15) == 0.0

    m = rng.uniform(0.1, 0.5, size=(n_z, n_ch))
    h = rng.uniform(1.2e6, 1.5e6, size=(n_z, n_ch))
    m_d, h_d = mapper.map_mass_weighted_enthalpy(m, h)
    assert np.allclose(m_d, m, rtol=0.0, atol=1.0e-15)
    assert np.allclose(h_d, h, rtol=1.0e-14, atol=0.0)


def test_axial_grid_mapper_conservations_and_monotonicity() -> None:
    z_src = np.linspace(0.0, 3.6, 13)
    z_dst = np.linspace(0.0, 3.6, 20)
    mapper = MeshMapper.from_axial_grids(z_src, z_dst, n_lateral=4)

    rng = np.random.default_rng(42)
    p_src = rng.uniform(100.0, 1.0e4, size=(12, 4))
    p_dst = mapper.map_power_total_w(p_src)
    assert p_dst.shape == (19, 4)
    assert mapper.verify_conservation(p_src, p_dst, tol=1.0e-12) < 1.0e-13

    # Simultaneous conservation of mass and enthalpy flux m*h
    m_src = rng.uniform(0.2, 0.8, size=(12, 4))
    h_src = rng.uniform(1.25e6, 1.48e6, size=(12, 4))
    m_dst, h_dst = mapper.map_mass_weighted_enthalpy(m_src, h_src)
    e_err = abs(float(np.sum(m_dst * h_dst)) - float(np.sum(m_src * h_src))) / float(
        np.sum(m_src * h_src)
    )
    m_err = abs(float(np.sum(m_dst)) - float(np.sum(m_src))) / float(np.sum(m_src))
    assert m_err < 1.0e-12
    assert e_err < 1.0e-12

    # Constant preservation and monotonicity for an intensive field
    const_f = np.full((12, 4), 735.25, dtype=np.float64)
    assert np.max(np.abs(mapper.map_intensive_field(const_f) - 735.25)) < 1.0e-12
    t_dst = mapper.map_intensive_field(h_src)
    assert float(np.min(t_dst)) >= float(np.min(h_src)) - 1.0e-9
    assert float(np.max(t_dst)) <= float(np.max(h_src)) + 1.0e-9


def test_2d_box_and_3d_cartesian_mappers() -> None:
    x_src = np.array([0.0, 0.5, 1.0, 1.5])
    y_src = np.array([0.0, 0.5, 1.0])
    z_src = np.linspace(0.0, 2.0, 6)
    z_dst = np.linspace(0.0, 2.0, 9)

    bounds_dst = np.array(
        [
            [0.0, 0.0, 0.75, 1.0],
            [0.75, 0.0, 1.5, 1.0],
        ],
        dtype=np.float64,
    )
    # Direct 2D CSR
    bounds_src = np.array(
        [[x_src[i], y_src[j], x_src[i + 1], y_src[j + 1]] for j in range(2) for i in range(3)],
        dtype=np.float64,
    )
    wc, wa = build_box_overlap_matrix(bounds_src, bounds_dst)
    m2d = MeshMapper(wc, wa)
    p2d = np.arange(1.0, 7.0) * 100.0
    p2d_out = m2d.map_power_total_w(p2d)
    assert m2d.verify_conservation(p2d, p2d_out, tol=1.0e-12) < 1.0e-14

    # 3D Cartesian -> subchannels/regions
    m3d = MeshMapper.from_cartesian_3d(x_src, y_src, z_src, bounds_dst, z_dst)
    rng = np.random.default_rng(7)
    p3d = rng.uniform(50.0, 500.0, size=(5 * 6,))
    p3d_out = m3d.map_power_total_w(p3d)
    assert m3d.verify_conservation(p3d, p3d_out, tol=1.0e-12) < 1.0e-13
    t_const = np.full(5 * 6, 610.0)
    assert np.max(np.abs(m3d.map_intensive_field(t_const) - 610.0)) < 1.0e-12


def test_unstructured_and_point_cloud_mappers() -> None:
    rng = np.random.default_rng(99)
    pts_src = rng.uniform(0.0, 1.0, size=(20, 3))
    pts_dst = rng.uniform(0.0, 1.0, size=(10, 3))

    # Cell-to-cell with cell_map
    cmap = np.arange(20, dtype=np.int32) % 10
    m_cell = MeshMapper.from_unstructured_cells(pts_src, pts_dst, cell_map=cmap)
    p_src = rng.uniform(10.0, 100.0, size=20)
    p_dst = m_cell.map_power_total_w(p_src)
    assert m_cell.verify_conservation(p_src, p_dst, tol=1.0e-12) < 1.0e-14
    assert np.max(np.abs(m_cell.map_intensive_field(np.full(20, 550.0)) - 550.0)) < 1.0e-12

    # Point cloud (inverse_distance and nearest)
    for method in ("inverse_distance", "nearest"):
        m_pc = MeshMapper.from_point_cloud(pts_src, pts_dst, method=method, k_nearest=4)
        p_pc = m_pc.map_power_total_w(p_src)
        assert m_pc.verify_conservation(p_src, p_pc, tol=1.0e-12) < 1.0e-13
        assert np.max(np.abs(m_pc.map_intensive_field(np.full(20, 880.0)) - 880.0)) < 1.0e-12
