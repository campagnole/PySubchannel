from __future__ import annotations

import math

import numpy as np

from pysubchannel.backends.base import SolverConfig
from pysubchannel.backends.numba_cpu import NumbaCPUBackend
from pysubchannel.benchmarks.santos2012 import (
    build_santos2012_water_table,
    validate_cdtn_asc_pressure_drop,
    validate_cdtn_asc_secondary_flow,
    validate_karoutas_as_pressure_drop,
    validate_karoutas_as_secondary_flow,
)
from pysubchannel.closures.spacer_grids import (
    chun_oh_grid_k_excess,
    chun_oh_grid_loss_components,
    secondary_flow_decay_factor,
    yang_chung_mixing_ratio,
)
from pysubchannel.core.builders import build_pwr_square_bundle, map_rod_power_to_subchannels
from pysubchannel.core.geometry import SubchannelGeometry, build_channel_gap_csr
from pysubchannel.core.grids import (
    SpacerGridSpec,
    build_grid_aligned_z_nodes,
    compile_spacer_grids_into_geometry,
)
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.core.state import SubchannelState


def test_chun_oh_anexo_a_components_continuity_and_zero_double_counting() -> None:
    """Valida analiticamente os 4 termos do Anexo A (Santos, 2012), continuidade e sem dupla contagem."""
    # 1. Caso analítico Karoutas AS: Re = 95314, Dh = 12.018 mm, L = 40 mm
    re = 95314.0
    dh = 12.018e-3
    l_strap = 40.0e-3
    eps = 0.1330
    k_form_static = 0.90 * eps / ((1.0 - eps) ** 2)
    af_over_a0 = 21.734
    k_form_vane = 1.17 * 0.3044

    k_fg, k_frg, k_frb, k_fv = chun_oh_grid_loss_components(
        re, dh, l_strap, eps, k_form_static, 0.0, af_over_a0, k_form_vane
    )
    k_tot = k_fg + k_frg + k_frb + k_fv
    assert math.isclose(k_fg, 0.1592, abs_tol=2e-3)
    assert math.isclose(k_frg, 0.1678, abs_tol=2e-3)
    assert math.isclose(k_frb, 0.0822, abs_tol=2e-3)
    assert math.isclose(k_fv, 0.3561, abs_tol=2e-3)
    assert math.isclose(k_tot, 0.7654, abs_tol=3e-3)

    # 2. Continuidade na transição laminar -> turbulenta em Re_L = 30.000
    re_trans = 30000.0 * (dh / l_strap)
    k_lo = sum(
        chun_oh_grid_loss_components(
            re_trans * (1.0 - 1e-7), dh, l_strap, eps, k_form_static, 0.0, af_over_a0, k_form_vane
        )
    )
    k_hi = sum(
        chun_oh_grid_loss_components(
            re_trans * (1.0 + 1e-7), dh, l_strap, eps, k_form_static, 0.0, af_over_a0, k_form_vane
        )
    )
    assert math.isclose(k_lo, k_hi, rel_tol=1e-5)

    # 3. Limite sem bloqueio: excesso sobre atrito nu McAdams é exatamente 0.0
    f_mcadams = 0.184 * (re ** -0.2)
    k_zero = chun_oh_grid_k_excess(re, f_mcadams, dh, 1.0, l_strap, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert math.isclose(k_zero, 0.0, abs_tol=1e-15)

    # 4. Modo In et al. (2002) Eq. (A.3): K_form decresce monotonicamente com Re
    k_in_lo = chun_oh_grid_loss_components(4.0e4, dh, l_strap, 0.22, 0.0, 1.0, 18.0, 0.20)[0]
    k_in_hi = chun_oh_grid_loss_components(1.0e5, dh, l_strap, 0.22, 0.0, 1.0, 18.0, 0.20)[0]
    assert k_in_lo > k_in_hi > 0.0

    # 5. Verificação 1D no solver completo: zero dupla contagem na célula da grade
    a0 = 89.96e-6
    pw = 4.0 * a0 / dh
    grid = SpacerGridSpec(
        z_center=0.25,
        strap_height=l_strap,
        loss_model="chun_oh_in",
        eps_strap=eps,
        eps_spring=0.0,
        eps_vane=0.3044,
        wetted_area_ratio=af_over_a0,
        vane_pattern="none",
        vane_angle_deg=25.0,
        vane_drag_type="as_chun_oh_1998",
    )
    z_nodes, placements = build_grid_aligned_z_nodes(0.50, 10, (grid,))
    ptr, idx, sgn = build_channel_gap_csr(1, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32))
    base = SubchannelGeometry(
        z_nodes=z_nodes,
        dz=np.diff(z_nodes),
        area=np.array([a0]),
        wetted_perim=np.array([pw]),
        heated_perim=np.array([pw]),
        dh=np.array([dh]),
        gap_from=np.empty(0, dtype=np.int32),
        gap_to=np.empty(0, dtype=np.int32),
        gap_width=np.empty(0, dtype=np.float64),
        gap_length=np.empty(0, dtype=np.float64),
        ch_gap_ptr=ptr,
        ch_gap_indices=idx,
        ch_gap_sign=sgn,
        k_grid=np.zeros((len(z_nodes) - 1, 1), dtype=np.float64),
    )
    geom = compile_spacer_grids_into_geometry(base, (grid,), placements)
    fluid = build_santos2012_water_table()
    state = SubchannelState.allocate(geom.n_z, 1, 0)
    rho0 = 996.54
    u0 = 6.79
    state.mass_flow[0, 0] = rho0 * u0 * a0
    state.enthalpy[0, 0] = 4181.3 * 26.67
    state.pressure[-1, 0] = 4.83e5
    NumbaCPUBackend().solve_steady_state(
        geom, state, fluid, SolverConfig(max_outer_iter=80, tol_pressure=1e-11, tol_enthalpy=1e-11, gravity=0.0)
    )
    cell = placements[0].cell_index
    dp_cell = float(state.pressure[cell, 0] - state.pressure[cell + 1, 0])
    q_dyn = 0.5 * (state.mass_flow[0, 0] / a0) ** 2 / float(state.density[cell, 0])
    re_sim = abs(state.mass_flow[0, 0]) * dh / (a0 * float(fluid.mu[0, 0]))
    # Re real no estado convergido -> k_cell deve coincidir exatamente com soma dos 4 termos Anexo A
    k_cell_sim = dp_cell / q_dyn
    assert math.isclose(k_cell_sim, float(state.loss_coeff_local[cell, 0]), rel_tol=1e-10)
    assert math.isclose(k_cell_sim, k_tot, rel_tol=2e-3)
    assert re_sim > 50000.0


def test_exact_strap_projection_and_mixing_decay_laws() -> None:
    """Valida conservação geométrica das tiras em feixe 5x5 e leis de decaimento pós-grade."""
    pitch = 12.32e-3
    d_rod = 9.20e-3
    w_dist = 9.535e-3
    t_s = 0.45e-3
    h_duct = 4.0 * pitch + 2.0 * w_dist

    grid = SpacerGridSpec.from_template("santos_2012_cdtn_asc", z_center=0.20, eps_spring=0.0, eps_dimple=0.0, eps_weld_up=0.0, eps_weld_down=0.0)
    geom = build_pwr_square_bundle(
        n_rods=5,
        pitch=pitch,
        rod_diameter=d_rod,
        height=0.40,
        n_z=10,
        wall_distance=w_dist,
        boundary_condition="wall",
        spacer_grids=(grid,),
    )
    cell = int(np.argmax(np.max(geom.grid_chun_oh_params[:, :, 0], axis=1)))
    a_strap_sum = float(np.sum(geom.grid_chun_oh_params[cell, :, 2] * geom.area))
    a_strap_exact = 12.0 * h_duct * t_s - 36.0 * t_s * t_s
    assert math.isclose(a_strap_sum, a_strap_exact, rel_tol=1e-13)

    # Yang & Chung (1996b) Eq. (2.22)
    yc0 = yang_chung_mixing_ratio(0.0, 0.012)
    yc10 = yang_chung_mixing_ratio(0.12, 0.012)
    assert math.isclose(yc0, 1.0 + 3.97558 * math.exp(-0.387 * 0.57), rel_tol=1e-14)
    assert yc0 > yc10 > 1.0

    # Decaimento de escoamento secundário: ASC (2 escalas) decai mais rápido no campo próximo que AS
    f_as_2 = secondary_flow_decay_factor(2.0 * 0.012, 0.012, 15.09, 0.0, 15.09)
    f_asc_2 = secondary_flow_decay_factor(2.0 * 0.012, 0.012, 15.70, 0.558, 1.16)
    assert math.isclose(secondary_flow_decay_factor(0.0, 0.012, 15.0, 0.5, 1.5), 1.0, rel_tol=1e-15)
    assert f_asc_2 < f_as_2


def test_2x2_symmetry_and_conservation_with_chun_oh_and_post_grid_mixing() -> None:
    """Gate obrigatório: conservação massa < 1e-12, energia < 1e-11 e simetria 2x2 < 1e-12."""
    grid = SpacerGridSpec.from_template(
        "santos_2012_cdtn_asc",
        z_center=0.60,
        vane_pattern="none",  # Simetria exata nos 4 quadrantes
    )
    geom = build_pwr_square_bundle(
        n_rods=1,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=1.20,
        n_z=16,
        boundary_condition="symmetry",
        spacer_grids=(grid,),
    )
    fluid = build_analytic_pwr_table(constant_properties=False)
    state = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
    state.mass_flow[0, :] = 3400.0 * geom.area
    state.enthalpy[0, :] = 1.29e6
    state.pressure[-1, :] = 15.5e6
    q_rod = np.full((geom.n_z, 1, 1), 22.0e3, dtype=np.float64)
    state.linear_power[:, :] = map_rod_power_to_subchannels(1, q_rod)

    metrics = NumbaCPUBackend().solve_steady_state(
        geom, state, fluid, SolverConfig(max_outer_iter=200, tol_pressure=1e-13, tol_enthalpy=1e-13)
    )
    assert metrics["converged"] > 0.5

    m_in = float(np.sum(state.mass_flow[0, :]))
    assert np.allclose(np.sum(state.mass_flow, axis=1), m_in, rtol=1e-12)
    e_in = float(np.sum(state.mass_flow[0, :] * state.enthalpy[0, :]))
    e_out = float(np.sum(state.mass_flow[-1, :] * state.enthalpy[-1, :]))
    q_tot = float(np.sum(state.linear_power * geom.dz[:, None]))
    assert math.isclose(e_out - e_in, q_tot, rel_tol=1e-11)

    # Simetria exata entre os 4 subcanais equivalentes (2x2)
    for ch in range(1, 4):
        assert np.allclose(state.mass_flow[:, ch], state.mass_flow[:, 0], rtol=1e-12, atol=1e-14)
        assert np.allclose(state.enthalpy[:, ch], state.enthalpy[:, 0], rtol=1e-12, atol=1e-12)
        assert np.allclose(state.pressure[:, ch], state.pressure[:, 0], rtol=1e-12, atol=1e-10)


def test_santos2012_karoutas_as_pressure_drop_validation() -> None:
    """Validação de perda de carga contra Karoutas et al. (1995) / Santos (2012, Sec. 4.1)."""
    res = validate_karoutas_as_pressure_drop()
    assert res.converged
    assert res.mass_balance_error < 1e-12
    assert abs(res.dp_grid_rel_error) < 0.02
    assert res.dp_rods_rel_error is not None and abs(res.dp_rods_rel_error) < 0.02
    assert abs(res.k_grid_total_sim - res.k_grid_total_ref) < 0.01


def test_santos2012_cdtn_asc_pressure_drop_validation() -> None:
    """Validação de perda de carga contra feixe 5x5 CDTN ASC (Santos, 2012, Sec. 4.2)."""
    res = validate_cdtn_asc_pressure_drop()
    assert res.converged
    assert res.mass_balance_error < 1e-12
    # Dentro da incerteza experimental (13.0%) e da correlação Chun-Oh/In (15.0%)
    assert abs(res.dp_grid_rel_error) < 0.10


def test_santos2012_post_grid_secondary_flow_decay_validation() -> None:
    """Validação do decaimento axial SF(z/p) pós-grade contra os dois conjuntos LDV da tese."""
    as_res = validate_karoutas_as_secondary_flow()
    asc_res = validate_cdtn_asc_secondary_flow()

    assert as_res.converged and as_res.mass_balance_error < 1e-12
    assert asc_res.converged and asc_res.mass_balance_error < 1e-12

    assert as_res.r2 > 0.98
    assert as_res.rmse < 0.01
    assert np.all(np.diff(as_res.sf_sim) < 0.0)

    assert asc_res.r2 > 0.98
    assert asc_res.rmse < 0.01
    assert np.all(np.diff(asc_res.sf_sim) < 0.0)

    # Física chave da tese (Fig. 4.21): grade ASC (crossflow-dominante) decai proporcionalmente
    # mais rápido entre as duas primeiras estações (~1.2 -> 2.4 p) do que a AS (swirl-dominante)
    ratio_as = float(as_res.sf_sim[1] / as_res.sf_sim[0])
    ratio_asc = float(asc_res.sf_sim[1] / asc_res.sf_sim[0])
    assert ratio_asc < ratio_as
