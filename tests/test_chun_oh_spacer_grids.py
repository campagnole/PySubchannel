"""Tests for the mechanistic spacer-grid model of Chun & Oh (1998) / In et al. (2002).

Validates:
  - 4-component pressure-drop decomposition (K_form_grid, K_fric_grid, K_fric_bundle, K_form_vane);
  - Continuity at Re_L = 30,000 and the zero-blockage physical limit;
  - Re-dependent formulation of In et al. (2002);
  - Absence of wall-friction double counting in the 1D solver;
  - Exact conservation of projected strap area in the 5x5 Karoutas et al. (1995) AS bundle;
  - Yang & Chung (1996b) turbulent mixing decay and secondary-flow decay;
  - 2x2 symmetry (< 1e-12) and mass (< 1e-12) and energy (< 1e-11) conservation.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pysubchannel.backends.base import SolverConfig
from pysubchannel.backends.numba_cpu import NumbaCPUBackend
from pysubchannel.closures.friction import darcy_friction_mcadams
from pysubchannel.closures.spacer_grids import (
    chun_oh_grid_k_excess,
    chun_oh_grid_loss_components,
    secondary_flow_decay_factor,
    yang_chung_mixing_ratio,
)
from pysubchannel.core.builders import build_pwr_square_bundle, map_rod_power_to_subchannels
from pysubchannel.core.database import AssemblyDatabase
from pysubchannel.core.geometry import SubchannelGeometry, build_channel_gap_csr
from pysubchannel.core.grids import (
    SpacerGridSpec,
    build_grid_aligned_z_nodes,
    compile_spacer_grids_into_geometry,
)
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.core.state import SubchannelState


def test_chun_oh_four_component_loss_karoutas_as_and_continuity() -> None:
    """Verify the 4 Chun & Oh (1998) components for Karoutas (1995) AS and continuity at Re_L=3e4."""
    dh = 12.16e-3
    l_strap = 40.0e-3
    eps = 0.1330
    k_form_static = 0.90 * eps / ((1.0 - eps) ** 2)
    af_over_a0 = 1.15
    k_form_vane = 1.17 * 0.3051 / ((1.0 - 0.3051) ** 2)

    k_fg, k_frg, k_frb, k_fv = chun_oh_grid_loss_components(
        re=5.0e4,
        dh=dh,
        strap_height=l_strap,
        eps_tot=eps,
        k_form_static=k_form_static,
        form_mode_in_re=0.0,
        af_over_a0=af_over_a0,
        k_form_vane=k_form_vane,
    )
    k_tot = k_fg + k_frg + k_frb + k_fv
    assert k_fg > 0.0 and k_frg > 0.0 and k_frb > 0.0 and k_fv > 0.0
    assert math.isclose(k_fg, k_form_static, rel_tol=1e-12)
    assert math.isclose(k_fv, k_form_vane, rel_tol=1e-12)
    assert 0.5 < k_tot < 2.0

    # Continuity across the laminar -> turbulent transition at Re_L = 30,000
    re_crit = 30000.0 * dh / l_strap
    k_low = chun_oh_grid_loss_components(
        re=re_crit * (1.0 - 1.0e-6),
        dh=dh,
        strap_height=l_strap,
        eps_tot=eps,
        k_form_static=k_form_static,
        form_mode_in_re=0.0,
        af_over_a0=af_over_a0,
        k_form_vane=k_form_vane,
    )
    k_high = chun_oh_grid_loss_components(
        re=re_crit * (1.0 + 1.0e-6),
        dh=dh,
        strap_height=l_strap,
        eps_tot=eps,
        k_form_static=k_form_static,
        form_mode_in_re=0.0,
        af_over_a0=af_over_a0,
        k_form_vane=k_form_vane,
    )
    assert math.isclose(sum(k_low), sum(k_high), rel_tol=1e-4)

    # Re-dependent mode of In et al. (2002)
    k_in_low = chun_oh_grid_loss_components(
        re=1.0e4, dh=dh, strap_height=l_strap, eps_tot=eps,
        k_form_static=k_form_static, form_mode_in_re=1.0, af_over_a0=af_over_a0, k_form_vane=0.0,
    )
    k_in_high = chun_oh_grid_loss_components(
        re=1.0e5, dh=dh, strap_height=l_strap, eps_tot=eps,
        k_form_static=k_form_static, form_mode_in_re=1.0, af_over_a0=af_over_a0, k_form_vane=0.0,
    )
    assert k_in_high[0] < k_in_low[0]

    # Zero blockage and zero strap height limit
    k_zero = chun_oh_grid_loss_components(
        re=5.0e4, dh=dh, strap_height=0.0, eps_tot=0.0,
        k_form_static=0.0, form_mode_in_re=0.0, af_over_a0=0.0, k_form_vane=0.0,
    )
    assert sum(k_zero) == 0.0


def test_chun_oh_zero_double_counting_in_1d_solver() -> None:
    """Ensure `chun_oh_grid_k_excess` avoids double counting wall friction in the 1D solver."""
    dh = 12.16e-3
    area = 8.9e-5
    pw = 4.0 * area / dh
    l_strap = 0.040
    height = 0.40
    n_z = 10
    z_nodes = np.linspace(0.0, height, n_z + 1, dtype=np.float64)
    dz = np.diff(z_nodes)
    gf = np.empty(0, dtype=np.int32)
    gt = np.empty(0, dtype=np.int32)
    ptr, idx, sgn = build_channel_gap_csr(1, gf, gt)
    base_geom = SubchannelGeometry(
        z_nodes=z_nodes,
        dz=dz,
        area=np.array([area], dtype=np.float64),
        wetted_perim=np.array([pw], dtype=np.float64),
        heated_perim=np.array([pw], dtype=np.float64),
        dh=np.array([dh], dtype=np.float64),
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
    cfg = SolverConfig(max_outer_iter=100, tol_pressure=1e-11, tol_enthalpy=1e-11, two_phase=False)

    def _run_dp(g: SubchannelGeometry) -> tuple[float, float, float]:
        st = SubchannelState.allocate(g.n_z, 1, 0)
        st.mass_flow[0, 0] = 0.30
        st.enthalpy[0, 0] = 1.25e6
        st.pressure[-1, 0] = 15.5e6
        NumbaCPUBackend().solve_steady_state(g, st, fluid, cfg)
        dp = float(st.pressure[0, 0] - st.pressure[-1, 0])
        rho = float(st.density[0, 0])
        mu = float(fluid.mu[0, 0])
        u = float(st.mass_flow[0, 0] / (rho * area))
        re = rho * u * dh / mu
        return dp, 0.5 * rho * u * u, re

    dp_bare, q_dyn, re = _run_dp(base_geom)
    grid = SpacerGridSpec.from_template("karoutas_1995_as", z_center=0.20)
    z_g, placements = build_grid_aligned_z_nodes(height, n_z, (grid,))
    grid_base_geom = SubchannelGeometry(
        z_nodes=z_g,
        dz=np.diff(z_g),
        area=np.array([area], dtype=np.float64),
        wetted_perim=np.array([pw], dtype=np.float64),
        heated_perim=np.array([pw], dtype=np.float64),
        dh=np.array([dh], dtype=np.float64),
        gap_from=gf,
        gap_to=gt,
        gap_width=np.empty(0, dtype=np.float64),
        gap_length=np.empty(0, dtype=np.float64),
        ch_gap_ptr=ptr,
        ch_gap_indices=idx,
        ch_gap_sign=sgn,
        k_grid=np.zeros((z_g.shape[0] - 1, 1), dtype=np.float64),
    )
    grid_geom = compile_spacer_grids_into_geometry(grid_base_geom, (grid,), placements, n_rods=None)
    dp_grid, _, _ = _run_dp(grid_geom)

    params = grid_geom.grid_chun_oh_params
    g_cell = int(np.argmax(params[:, 0, 0]))
    f_bare = float(darcy_friction_mcadams(re))
    k_ex = chun_oh_grid_k_excess(
        re, f_bare, dh,
        float(params[g_cell, 0, 0]), float(params[g_cell, 0, 1]), float(params[g_cell, 0, 2]),
        float(params[g_cell, 0, 3]), float(params[g_cell, 0, 4]), float(params[g_cell, 0, 5]),
        float(params[g_cell, 0, 6]), float(params[g_cell, 0, 7]), float(params[g_cell, 0, 8]),
        float(params[g_cell, 0, 9]),
    )
    k_comp = chun_oh_grid_loss_components(
        re, dh,
        float(params[g_cell, 0, 1]), float(params[g_cell, 0, 2]), float(params[g_cell, 0, 3]),
        float(params[g_cell, 0, 4]), float(params[g_cell, 0, 5]), float(params[g_cell, 0, 6]),
        float(params[g_cell, 0, 7]), float(params[g_cell, 0, 8]), float(params[g_cell, 0, 9]),
    )
    expected_dp_inc = k_ex * q_dyn
    assert math.isclose(dp_grid - dp_bare, expected_dp_inc, rel_tol=1e-6)
    assert math.isclose(sum(k_comp) - f_bare * (l_strap / dh), k_ex, rel_tol=1e-12)


def test_karoutas_5x5_strap_projection_and_decay_models() -> None:
    """Check strap projection on the 5x5 Karoutas (1995) AS bundle and post-grid decay laws."""
    kdb = AssemblyDatabase.default().get("karoutas_1995_5x5")
    grid = SpacerGridSpec.from_template("karoutas_1995_as", z_center=0.20)
    geom = build_pwr_square_bundle(
        n_rods=kdb.n_rods,
        pitch=kdb.pitch,
        rod_diameter=kdb.rod_diameter,
        height=kdb.height,
        n_z=20,
        wall_distance=kdb.wall_distance,
        boundary_condition=kdb.boundary_condition,
        spacer_grids=(grid,),
    )

    g_cell = int(np.argmax(geom.grid_chun_oh_params[:, 0, 0]))
    eps_ch = geom.grid_chun_oh_params[g_cell, :, 2]
    assert np.all(eps_ch > 0.0)
    assert np.all(eps_ch < 0.85)
    # Projected area must preserve 4-fold symmetry across corners (0, 5, 30, 35)
    for c in (5, 30, 35):
        assert math.isclose(float(eps_ch[c]), float(eps_ch[0]), rel_tol=1e-12)

    # Yang & Chung (1996b) mixing decay
    r0 = yang_chung_mixing_ratio(0.0, 0.012)
    r1 = yang_chung_mixing_ratio(0.06, 0.012)
    r_far = yang_chung_mixing_ratio(1.0, 0.012)
    assert r0 > r1 > r_far >= 1.0
    assert math.isclose(r_far, 1.0, abs_tol=1e-5)

    # Single- and two-scale exponential decay
    assert secondary_flow_decay_factor(0.0, 0.012, 15.09) == 1.0
    f_single = secondary_flow_decay_factor(0.12, 0.012, 15.09, near_weight=0.0)
    assert math.isclose(f_single, math.exp(-10.0 / 15.09), rel_tol=1e-12)
    f_two = secondary_flow_decay_factor(0.12, 0.012, 15.09, near_weight=0.4, decay_length_near_dh=2.0)
    assert 0.0 < f_two < f_single < 1.0


def test_chun_oh_2x2_symmetry_and_exact_conservation() -> None:
    """Validate 2x2 symmetry (< 1e-12) and mass (< 1e-12) and energy (< 1e-11) conservation."""
    grid = SpacerGridSpec.from_template("karoutas_1995_as", z_center=0.60, vane_pattern="none")
    geom = build_pwr_square_bundle(
        n_rods=2,
        pitch=12.70e-3,
        rod_diameter=9.53e-3,
        height=1.20,
        n_z=12,
        boundary_condition="wall",
        spacer_grids=(grid,),
    )

    fluid = build_analytic_pwr_table(constant_properties=False)
    st = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
    st.mass_flow[0, :] = 3400.0 * geom.area
    st.enthalpy[0, :] = 1.28e6
    st.pressure[-1, :] = 15.5e6
    st.linear_power[:, :] = map_rod_power_to_subchannels(
        2, np.full((geom.n_z, 2, 2), 18.0e3, dtype=np.float64)
    )

    metrics = NumbaCPUBackend().solve_steady_state(
        geom, st, fluid, SolverConfig(max_outer_iter=150, tol_pressure=1e-10, tol_enthalpy=1e-10)
    )
    assert metrics["converged"] > 0.5
    assert np.allclose(
        np.sum(st.mass_flow, axis=1), float(np.sum(st.mass_flow[0, :])), rtol=1e-12
    )
    e_in = float(np.sum(st.mass_flow[0, :] * st.enthalpy[0, :]))
    e_out = float(np.sum(st.mass_flow[-1, :] * st.enthalpy[-1, :]))
    q_tot = float(np.sum(st.linear_power * geom.dz[:, None]))
    assert math.isclose(e_out - e_in, q_tot, rel_tol=1e-11)

    for c in (2, 6, 8):
        assert np.allclose(st.enthalpy[:, c], st.enthalpy[:, 0], rtol=1e-12)
        assert np.allclose(st.pressure[:, c], st.pressure[:, 0], rtol=1e-12)
    for e in (3, 5, 7):
        assert np.allclose(st.enthalpy[:, e], st.enthalpy[:, 1], rtol=1e-12)
        assert np.allclose(st.pressure[:, e], st.pressure[:, 1], rtol=1e-12)

    assert pytest.approx(float(np.sum(st.mass_flow[-1, :])), rel=1e-12) == float(
        np.sum(st.mass_flow[0, :])
    )
