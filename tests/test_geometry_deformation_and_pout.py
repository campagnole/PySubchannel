from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from pysubchannel.backends.base import SolverConfig
from pysubchannel.core.builders import PWRAssembly
from pysubchannel.core.core_map import ReactorCoreBuilder
from pysubchannel.core.fuel import FuelRodSpec
from pysubchannel.core.geometry import SubchannelGeometry
from pysubchannel.core.properties import build_analytic_pwr_table, enthalpy_from_pt
from pysubchannel.session import SessionCheckpoint, SubchannelSession


def test_uniform_2d_deformation_matches_1d_kernel_exactly() -> None:
    """Malha 2D uniforme deve reproduzir o solver 1D original (< 1e-13)."""
    fluid = build_analytic_pwr_table()
    cfg = SolverConfig(max_outer_iter=150, tol_pressure=1.0e-8, tol_enthalpy=1.0e-8, two_phase=False)

    assy = PWRAssembly(n_rods=2, pitch=12.6e-3, rod_diameter=9.5e-3, height=1.8, n_z=8)
    s1d = SubchannelSession.from_assembly(assy, fluid, config=cfg)
    s2d = SubchannelSession.from_assembly(assy, fluid, config=cfg)

    p_out = 15.5e6
    h_in = np.full(s1d.geom.n_ch, enthalpy_from_pt(fluid, p_out, 565.0), dtype=np.float64)
    m_in = 3200.0 * s1d.geom.area
    q_ch = np.full((s1d.geom.n_z, s1d.geom.n_ch), 12.0e3, dtype=np.float64)

    s1d.set_inlet_bc(m_in, h_in, p_out)
    s1d.set_linear_power(q_ch)
    m1 = s1d.solve()

    g = s2d.geom
    s2d.set_axial_geometry_deformation(
        area_z=np.broadcast_to(g.area[None, :], (g.n_z, g.n_ch)).copy(),
        wetted_perim_z=np.broadcast_to(g.wetted_perim[None, :], (g.n_z, g.n_ch)).copy(),
        heated_perim_z=np.broadcast_to(g.heated_perim[None, :], (g.n_z, g.n_ch)).copy(),
        gap_width_z=np.broadcast_to(g.gap_width[None, :], (g.n_z, g.n_gap)).copy(),
    )
    assert s2d.geom.has_axial_deformation is True
    s2d.set_inlet_bc(m_in, h_in, p_out)
    s2d.set_linear_power(q_ch)
    m2 = s2d.solve()

    assert m1["converged"] == 1.0
    assert m2["converged"] == 1.0
    assert np.max(np.abs(s1d.state.pressure - s2d.state.pressure)) / p_out < 1.0e-13
    assert np.max(np.abs(s1d.state.enthalpy - s2d.state.enthalpy)) / 1.3e6 < 1.0e-13
    assert np.max(np.abs(s1d.state.mass_flow - s2d.state.mass_flow)) / np.max(m_in) < 1.0e-13
    assert np.max(np.abs(s1d.state.temperature - s2d.state.temperature)) / 600.0 < 1.0e-13


def test_analytical_1d_venturi_bernoulli_and_conservation() -> None:
    """Contração–expansão 1D sem atrito/gravidade deve seguir Bernoulli e conservar massa/energia."""
    n_z = 9
    height = 1.8
    z_nodes = np.linspace(0.0, height, n_z + 1)
    a0 = 1.0e-4
    pw0 = 4.0 * math.sqrt(a0)
    empty_i = np.empty(0, dtype=np.int32)
    empty_f = np.empty(0, dtype=np.float64)
    geom = SubchannelGeometry(
        z_nodes=z_nodes,
        dz=np.diff(z_nodes),
        area=np.array([a0], dtype=np.float64),
        wetted_perim=np.array([pw0], dtype=np.float64),
        heated_perim=np.array([0.0], dtype=np.float64),
        dh=np.array([4.0 * a0 / pw0], dtype=np.float64),
        k_grid=np.zeros((n_z, 1), dtype=np.float64),
        gap_from=empty_i,
        gap_to=empty_i,
        gap_width=empty_f,
        gap_length=empty_f,
        gap_k_mult=empty_f,
        gap_beta_mult=empty_f,
        ch_gap_ptr=np.array([0, 0], dtype=np.int32),
        ch_gap_indices=empty_i,
        ch_gap_sign=empty_f,
    )
    fluid = build_analytic_pwr_table()
    cfg = SolverConfig(
        max_outer_iter=200,
        tol_pressure=1.0e-9,
        tol_enthalpy=1.0e-9,
        two_phase=False,
        gravity=0.0,
    )
    sess = SubchannelSession(geom, fluid, config=cfg)

    # Garganta suave no centro (n = 4): área cai para 60%
    a_z = np.full((n_z, 1), a0, dtype=np.float64)
    a_z[3, 0] = 0.8 * a0
    a_z[4, 0] = 0.6 * a0
    a_z[5, 0] = 0.8 * a0
    pw_z = 4.0 * np.sqrt(a_z)
    ph_z = np.zeros((n_z, 1), dtype=np.float64)
    sess.set_axial_geometry_deformation(a_z, pw_z, ph_z)

    p_out = 15.5e6
    h_in = np.array([enthalpy_from_pt(fluid, p_out, 560.0)], dtype=np.float64)
    m_in = np.array([0.35], dtype=np.float64)
    sess.set_inlet_bc(m_in, h_in, p_out)
    metrics = sess.solve()

    assert metrics["converged"] == 1.0
    assert metrics["mass_balance_error"] < 1.0e-12
    assert metrics["energy_balance_error"] < 1.0e-11

    # Na malha deslocada (staggered), a queda de pressão por aceleração até a garganta (n=4)
    # aparece no nó P[5], seguida por recuperação real de pressão na expansão (n=5..6)!
    p = sess.state.pressure[:, 0]
    rho = float(np.mean(sess.state.density[1:, 0]))
    u0 = m_in[0] / (rho * a0)
    u_t = m_in[0] / (rho * a_z[4, 0])
    dp_bernoulli = 0.5 * rho * (u_t * u_t - u0 * u0)
    dp_fric_cell = float(p[0] - p[1])
    assert p[5] < p[0]
    assert p[5] < p[6] < p[7]  # recuperação real de pressão na seção divergente
    # Queda de pressão através da contração (deduzindo atrito uniforme equivalente) vs. Bernoulli
    dp_accel_num = float((p[0] - p[5]) - 5.0 * dp_fric_cell)
    assert math.isclose(dp_accel_num, dp_bernoulli, rel_tol=0.4)
    # Recuperação na expansão (somando o atrito das 2 células divergentes)
    dp_recov_num = float((p[7] - p[5]) + 2.0 * dp_fric_cell)
    assert dp_recov_num > 0.6 * dp_bernoulli


def test_apply_rod_radius_deformation_conservation_symmetry_and_guards() -> None:
    """Deformação radial de varetas conserva área sólida+fluida, simetria 2x2 e rejeita contato."""
    fluid = build_analytic_pwr_table()
    cfg = SolverConfig(max_outer_iter=150, tol_pressure=1.0e-7, tol_enthalpy=1.0e-7, two_phase=False)

    # 1. PWRAssembly 2x2 simétrico
    assy = PWRAssembly(
        n_rods=2,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=1.5,
        n_z=6,
        boundary_condition="symmetry",
    )
    sess = SubchannelSession.from_assembly(assy, fluid, config=cfg, fuel_spec=FuelRodSpec())
    a_tot_base = float(np.sum(sess._base_geom.area))
    n_rods = assy.n_rods * assy.n_rods
    r_base = 0.5 * assy.rod_diameter

    z_c = 0.5 * (sess.geom.z_nodes[:-1] + sess.geom.z_nodes[1:])
    dr_ax = 60.0e-6 * np.sin(math.pi * z_c / assy.height)
    dr = np.broadcast_to(dr_ax[:, None], (assy.n_z, n_rods)).copy()
    sess.apply_rod_radius_deformation(dr)

    # Conservação exata de área sólida + fluida em cada nível axial (< 1e-15)
    for n in range(assy.n_z):
        a_fluid_n = float(np.sum(sess.geom.area_z[n, :]))
        r_new = r_base + dr_ax[n]
        a_solid_delta = n_rods * math.pi * (r_new * r_new - r_base * r_base)
        assert abs((a_fluid_n + a_solid_delta) - a_tot_base) / a_tot_base < 1.0e-14

    p_out = 15.5e6
    h_in = np.full(sess.geom.n_ch, enthalpy_from_pt(fluid, p_out, 565.0), dtype=np.float64)
    m_in = 3200.0 * sess._base_geom.area
    q_rod = np.full((assy.n_z, assy.n_rods, assy.n_rods), 18.0e3, dtype=np.float64)
    sess.set_inlet_bc(m_in, h_in, p_out)
    sess.set_linear_power(q_rod)
    metrics = sess.solve()
    assert metrics["converged"] == 1.0
    assert metrics["mass_balance_error"] < 1.0e-12
    assert metrics["energy_balance_error"] < 1.0e-11

    # Simetria 2x2 nos 4 subcanais de canto (0, 2, 6, 8) sob deformação e potência uniformes
    corners = [0, 2, 6, 8]
    h_out_c = sess.state.enthalpy[-1, corners]
    assert np.max(np.abs(h_out_c - np.mean(h_out_c))) / float(np.mean(h_out_c)) < 1.0e-12

    # Transiente com malha 2D deformada
    m_tr = sess.solve(dt=0.2)
    assert m_tr["converged"] == 1.0
    assert m_tr["mass_balance_error"] < 1.0e-12
    assert m_tr["energy_balance_error"] < 1.0e-11

    # Guarda contra contato vareta-vareta (pitch - d_rod = 3.1 mm -> dr > 1.55 mm colapsa gap)
    with pytest.raises(ValueError):
        sess.apply_rod_radius_deformation(np.full((assy.n_z, n_rods), 2.0e-3, dtype=np.float64))

    # 2. CoreModel
    core = ReactorCoreBuilder(
        assy,
        [[1]],
        assembly_pitch=2.0 * assy.pitch,
        default_fidelity="pin_by_pin",
    ).build()
    cs = SubchannelSession.from_core(core, fluid, config=cfg)
    a_core_base = float(np.sum(cs._base_geom.area))
    n_rods_core = core.rod_topology.n_rods
    dr_core = np.full((6, n_rods_core), 30.0e-6, dtype=np.float64)
    cs.apply_rod_radius_deformation(dr_core)
    a_delta = n_rods_core * math.pi * ((r_base + 30.0e-6) ** 2 - r_base**2)
    assert abs((float(np.sum(cs.geom.area_z[0, :])) + a_delta) - a_core_base) / a_core_base < 1.0e-14


def test_vectorial_pressure_out_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """pressure_out vetorial induz fluxo cruzado conservativo e checkpoint preserva 2D/overrides."""
    fluid = build_analytic_pwr_table()
    assy = PWRAssembly(n_rods=2, pitch=12.6e-3, rod_diameter=9.5e-3, height=1.5, n_z=6)
    cfg = SolverConfig(max_outer_iter=200, tol_pressure=1.0e-7, tol_enthalpy=1.0e-7, two_phase=False)

    # Modo mass_flow com pressure_out vetorial
    s_mf = SubchannelSession.from_assembly(assy, fluid, config=cfg)
    n_ch = s_mf.geom.n_ch
    p_vec = 15.5e6 + np.linspace(-8.0e3, 8.0e3, n_ch)
    m_in = 3000.0 * s_mf.geom.area
    h_in = np.full(n_ch, enthalpy_from_pt(fluid, 15.5e6, 565.0), dtype=np.float64)
    s_mf.set_inlet_bc(m_in, h_in, p_vec)
    s_mf.set_linear_power(np.full((6, n_ch), 10.0e3, dtype=np.float64))
    met_mf = s_mf.solve()
    assert met_mf["converged"] == 1.0
    assert met_mf["mass_balance_error"] < 1.0e-12
    assert met_mf["energy_balance_error"] < 1.0e-11
    assert np.max(np.abs(s_mf.state.cross_flow)) > 1.0e-4

    # Modo uniform_pressure com pressure_out vetorial
    cfg_up = SolverConfig(
        max_outer_iter=400,
        tol_pressure=1.0e-6,
        tol_enthalpy=5.0e-6,
        two_phase=False,
        inlet_bc_mode="uniform_pressure",
    )
    s_up = SubchannelSession.from_assembly(assy, fluid, config=cfg_up)
    s_up.set_inlet_bc(m_in, h_in, p_vec)
    s_up.set_linear_power(np.full((6, n_ch), 10.0e3, dtype=np.float64))
    met_up = s_up.solve()
    assert met_up["converged"] == 1.0
    assert met_up["mass_balance_error"] < 1.0e-12
    assert met_up["energy_balance_error"] < 1.0e-11

    # Round-trip SessionCheckpoint (memória + .npz) preservando deformação 2D e overrides externos
    n_rods = assy.n_rods * assy.n_rods
    dr = np.full((6, n_rods), 25.0e-6, dtype=np.float64)
    q_ext = np.full((6, n_rods), 16.0e3, dtype=np.float64)
    tf_ext = np.full((6, n_rods), 985.0, dtype=np.float64)
    s_mf.apply_rod_radius_deformation(dr)
    s_mf.set_external_rod_wall_heat_flux(q_ext, t_fuel_doppler=tf_ext)
    cp = s_mf.save_checkpoint()

    npz_path = tmp_path / "cp_v050.npz"
    cp.save_npz(npz_path)
    cp_loaded = SessionCheckpoint.load_npz(npz_path)

    s_restored = SubchannelSession.from_assembly(assy, fluid, config=cfg)
    s_restored.restore_checkpoint(cp_loaded)
    assert s_restored.geom.has_axial_deformation is True
    assert np.allclose(s_restored.geom.area_z, s_mf.geom.area_z, rtol=0.0, atol=1.0e-15)
    assert s_restored._external_fuel_solver is True
    assert s_restored._external_q_wall_rod is not None
    assert np.allclose(s_restored._external_q_wall_rod, q_ext, rtol=0.0, atol=1.0e-12)
    assert s_restored._external_t_fuel_doppler is not None
    assert np.allclose(s_restored._external_t_fuel_doppler, tf_ext, rtol=0.0, atol=1.0e-12)
    fb = s_restored.get_neutronics_feedback()
    assert np.allclose(fb["t_fuel"], tf_ext, rtol=0.0, atol=1.0e-12)
