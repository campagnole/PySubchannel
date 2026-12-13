from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from pysubchannel.backends.base import SolverConfig
from pysubchannel.backends.numba_cpu import NumbaCPUBackend
from pysubchannel.core.builders import (
    PWRAssembly,
    build_pwr_square_bundle,
    build_radial_power_factors,
    map_rod_power_to_subchannels,
)
from pysubchannel.core.grids import uniform_mv_grids
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.core.state import SubchannelState
from pysubchannel.gui.service import SimulationRequest, SimulationService


def test_symmetry_boundary_condition_equal_velocity_and_zero_crossflow() -> None:
    """Com contorno 'symmetry' e potência uniforme, u(z) é idêntica em todos os subcanais."""
    fluid = build_analytic_pwr_table(constant_properties=False)
    backend = NumbaCPUBackend()
    cfg = SolverConfig(
        max_outer_iter=200,
        tol_pressure=1e-10,
        tol_enthalpy=1e-10,
        two_phase=True,
    )

    geom_sym = build_pwr_square_bundle(
        n_rods=3,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=3.66,
        n_z=12,
        boundary_condition="symmetry",
    )
    geom_wall = build_pwr_square_bundle(
        n_rods=3,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=3.66,
        n_z=12,
        boundary_condition="wall",
    )

    # Em 'symmetry' (P/2, sem parede), D_h é exatamente igual em cantos, bordas e internos
    assert np.allclose(geom_sym.dh, geom_sym.dh[5], rtol=1e-14)
    # Em 'wall', D_h de canto < borda < interno
    assert geom_wall.dh[0] < geom_wall.dh[1] < geom_wall.dh[5]

    def _run(geom):
        st = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
        st.mass_flow[0, :] = 3200.0 * geom.area
        st.enthalpy[0, :] = 1.32e6
        st.pressure[-1, :] = 15.5e6
        q_rod = np.full((geom.n_z, 3, 3), 20.0e3, dtype=np.float64)
        st.linear_power[:, :] = map_rod_power_to_subchannels(3, q_rod)
        backend.solve_steady_state(geom, st, fluid, cfg)
        return st

    st_sym = _run(geom_sym)
    st_wall = _run(geom_wall)

    # Em simetria: velocidade axial idêntica em todos os subcanais e cross-flow nulo
    u_ref = st_sym.axial_velocity[:, 5:6]
    assert np.allclose(st_sym.axial_velocity, u_ref, rtol=1e-11)
    assert float(np.max(np.abs(st_sym.cross_flow))) < 1e-11

    # Conservação global exata
    assert np.allclose(
        np.sum(st_sym.mass_flow, axis=1), float(np.sum(st_sym.mass_flow[0, :])), rtol=1e-12
    )
    e_in = float(np.sum(st_sym.mass_flow[0, :] * st_sym.enthalpy[0, :]))
    e_out = float(np.sum(st_sym.mass_flow[-1, :] * st_sym.enthalpy[-1, :]))
    q_tot = float(np.sum(st_sym.linear_power * geom_sym.dz[:, None]))
    assert math.isclose(e_out - e_in, q_tot, rel_tol=1e-11)

    # Em parede/duto: velocidade de saída nos cantos/bordas é menor que nos canais internos
    assert float(st_wall.axial_velocity[-1, 0]) < float(st_wall.axial_velocity[-1, 1])
    assert float(st_wall.axial_velocity[-1, 1]) < float(st_wall.axial_velocity[-1, 5])

    # Combinação incompatível deve levantar ValueError
    with pytest.raises(ValueError, match="incompatível"):
        build_pwr_square_bundle(
            n_rods=3,
            pitch=12.6e-3,
            rod_diameter=9.5e-3,
            height=1.0,
            n_z=4,
            boundary_condition="symmetry",
            include_wall_friction=True,
        )


def test_radial_power_profiles_uniform_cosine_and_custom() -> None:
    """Valida perfis radiais uniforme, cossenoidal 2D e personalizado (inclusive com tubos guias)."""
    # 1. Cossenoidal 2D em elemento 17x17 Westinghouse com 25 tubos guias
    assy = PWRAssembly.westinghouse_17x17(
        n_z=12,
        boundary_condition="symmetry",
        spacer_grids=uniform_mv_grids(height=3.66, n_grids=3),
    )
    gt_mask = assy.guide_tube_mask()
    f_cos = build_radial_power_factors(
        17,
        "cosine",
        guide_tube_mask=gt_mask,
        radial_peaking_factor=1.35,
    )
    assert np.all(f_cos[gt_mask] == 0.0)
    assert math.isclose(float(np.mean(f_cos[~gt_mask])), 1.0, rel_tol=1e-12)
    assert math.isclose(float(np.max(f_cos[~gt_mask])), 1.35, rel_tol=1e-6)
    # Simetria octante perfeita
    assert np.allclose(f_cos, f_cos.T, rtol=1e-13)
    assert np.allclose(f_cos, f_cos[::-1, :], rtol=1e-13)
    assert np.allclose(f_cos, f_cos[:, ::-1], rtol=1e-13)
    # Varetas de canto têm potência menor que varetas próximas ao centro
    assert f_cos[0, 0] < f_cos[7, 7]

    # Potência total exata mesmo em malha axial não-uniforme alinhada às grades
    geom = assy.build_geometry()
    q_avg = 18.0e3
    q_rod = assy.build_rod_power(
        q_avg,
        z_nodes=geom.z_nodes,
        axial_profile="sine",
        radial_profile="cosine",
        radial_peaking_factor=1.35,
    )
    q_ch = assy.map_rod_power(q_rod)
    q_total_sim = float(np.sum(q_ch * geom.dz[:, None]))
    q_total_exact = assy.n_fuel_rods * q_avg * assy.height
    assert math.isclose(q_total_sim, q_total_exact, rel_tol=1e-12)

    # 2. Personalizado por vareta (preserva fatores exatos e zera tubos guias)
    custom_3x3 = [
        [1.40, 1.10, 0.80],
        [1.10, 1.50, 0.90],
        [0.80, 0.90, 0.70],
    ]
    gt_center = np.zeros((3, 3), dtype=np.bool_)
    gt_center[1, 1] = True
    f_cust = build_radial_power_factors(
        3,
        "custom",
        guide_tube_mask=gt_center,
        custom_power_map=custom_3x3,
    )
    assert f_cust[1, 1] == 0.0
    assert math.isclose(float(f_cust[0, 0]), 1.40, rel_tol=1e-15)
    assert math.isclose(float(f_cust[2, 2]), 0.70, rel_tol=1e-15)

    f_cust_norm = build_radial_power_factors(
        3,
        "custom",
        guide_tube_mask=gt_center,
        custom_power_map=custom_3x3,
        normalize_custom=True,
    )
    assert math.isclose(float(np.mean(f_cust_norm[~gt_center])), 1.0, rel_tol=1e-12)

    # Validações de erro
    with pytest.raises(ValueError, match="shape"):
        build_radial_power_factors(3, "custom", custom_power_map=[[1.0, 1.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="não negativos"):
        build_radial_power_factors(2, "custom", custom_power_map=[[1.0, -0.5], [1.0, 1.0]])


def test_gui_service_symmetry_bc_and_radial_profiles(tmp_path: Path) -> None:
    """Valida contorno 'symmetry' e perfis radiais 'uniform', 'cosine' e 'custom' via GUI."""
    svc = SimulationService(output_dir=tmp_path)

    # 1. Simetria com potência uniforme: velocidade de saída idêntica em todos os subcanais
    res_sym = svc.run_simulation(
        SimulationRequest.from_dict(
            {
                "preset": "pwr_3x3",
                "n_z": 10,
                "boundary_condition": "symmetry",
                "spacer_grid_preset": "none",
                "radial_profile": "uniform",
                "hot_rod_factor": 1.0,
                "fluid_source": "analytic",
                "solve_fuel": False,
            }
        )
    )
    assert res_sym["meta"]["boundary_condition"] == "symmetry"
    v_outs = [row["v_out_m_s"] for row in res_sym["outlet_table"]]
    assert max(v_outs) - min(v_outs) < 1e-3
    assert res_sym["summary"]["mass_conservation_rel_err"] < 1e-12
    assert res_sym["summary"]["energy_conservation_rel_err"] < 1e-11

    # 2. Cossenoidal 2D com contorno simétrico (feixe 5x5 para perfil radial bem resolvido)
    res_cos = svc.run_simulation(
        SimulationRequest.from_dict(
            {
                "preset": "pwr_custom",
                "n_rods": 5,
                "guide_tube_arrangement": "none",
                "n_z": 10,
                "boundary_condition": "symmetry",
                "radial_profile": "cosine",
                "radial_peaking_factor": 1.35,
                "fluid_source": "analytic",
                "solve_fuel": True,
            }
        )
    )
    assert res_cos["meta"]["radial_profile"] == "cosine"
    assert res_cos["summary"]["f_radial_max"] > 1.20
    assert res_cos["summary"]["f_delta_h"] > 1.10
    assert res_cos["summary"]["mass_conservation_rel_err"] < 1e-12
    assert res_cos["summary"]["energy_conservation_rel_err"] < 1e-11

    # 3. Personalizado por vareta com canto (0, 0) muito quente
    custom_map = [
        [1.80, 1.00, 0.80],
        [1.00, 0.90, 0.80],
        [0.80, 0.80, 0.70],
    ]
    res_cust = svc.run_simulation(
        SimulationRequest.from_dict(
            {
                "preset": "pwr_3x3",
                "n_z": 10,
                "boundary_condition": "symmetry",
                "radial_profile": "custom",
                "radial_power_map": custom_map,
                "fluid_source": "analytic",
                "solve_fuel": True,
            }
        )
    )
    assert res_cust["meta"]["radial_profile"] == "custom"
    # Subcanal de canto #0 (adjacente exclusivamente à vareta (0,0) = 1.80) é o mais quente
    assert res_cust["summary"]["hot_channel"] == 0
    assert res_cust["summary"]["mass_conservation_rel_err"] < 1e-12
    assert res_cust["summary"]["energy_conservation_rel_err"] < 1e-11
