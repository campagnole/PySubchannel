import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from pysubchannel.backends.base import SolverConfig
from pysubchannel.backends.numba_cpu import NumbaCPUBackend
from pysubchannel.core.builders import (
    KWU_16X16_GUIDE_TUBES,
    WESTINGHOUSE_16X16_GUIDE_TUBES,
    WESTINGHOUSE_17X17_GUIDE_TUBES,
    PWRAssembly,
    build_pwr_square_bundle,
    get_standard_guide_tube_positions,
    map_rod_power_to_subchannels,
)
from pysubchannel.core.fuel import FuelRodSpec, solve_bundle_fuel_rods
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.core.state import SubchannelState
from pysubchannel.io.vtk_export import export_fuel_rods_vtu, export_subchannels_vtu


def test_guide_tube_geometry_analytical():
    """Valida área, perímetros molhado/aquecido, Dh e largura de gap ao redor de um tubo guia."""
    pitch = 12.60e-3
    d_rod = 9.50e-3
    d_gt = 12.24e-3
    r_rod = 0.5 * d_rod
    r_gt = 0.5 * d_gt

    geom = build_pwr_square_bundle(
        n_rods=3,
        pitch=pitch,
        rod_diameter=d_rod,
        height=3.66,
        n_z=8,
        guide_tube_positions=[(1, 1)],
        guide_tube_diameter=d_gt,
    )

    # Os 4 subcanais internos (5, 6, 9, 10) cercam o tubo guia central (1, 1) e 3 varetas
    expected_area = pitch * pitch - 0.75 * math.pi * r_rod * r_rod - 0.25 * math.pi * r_gt * r_gt
    expected_pw = 1.5 * math.pi * r_rod + 0.5 * math.pi * r_gt
    expected_ph = 1.5 * math.pi * r_rod
    expected_dh = 4.0 * expected_area / expected_pw

    for ch in (5, 6, 9, 10):
        assert np.isclose(geom.area[ch], expected_area, rtol=1e-13)
        assert np.isclose(geom.wetted_perim[ch], expected_pw, rtol=1e-13)
        assert np.isclose(geom.heated_perim[ch], expected_ph, rtol=1e-13)
        assert np.isclose(geom.dh[ch], expected_dh, rtol=1e-13)

    # Gap interno entre subcanal 5 (ix=1, iy=1) e 6 (ix=2, iy=1) cruza pinos (0,1) [fuel] e (1,1) [GT]
    idx_5_6 = np.where((geom.gap_from == 5) & (geom.gap_to == 6))[0]
    assert len(idx_5_6) == 1
    assert np.isclose(geom.gap_width[idx_5_6[0]], pitch - r_rod - r_gt, rtol=1e-13)

    # Validações de erro
    with pytest.raises(ValueError):
        build_pwr_square_bundle(3, pitch, d_rod, 1.0, 4, guide_tube_positions=[(3, 0)])
    with pytest.raises(ValueError):
        build_pwr_square_bundle(3, pitch, d_rod, 1.0, 4, guide_tube_positions=[(1, 1)], guide_tube_diameter=pitch)


def test_symmetry_and_unheated_center_subchannel_with_guide_tubes():
    """Subcanal cercado apenas por tubos guias tem P_h=0, q'=0 e preserva simetria 4x."""
    gt_pos = [(1, 1), (1, 2), (2, 1), (2, 2)]
    geom = build_pwr_square_bundle(
        n_rods=4,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=2.0,
        n_z=10,
        include_wall_friction=False,
        guide_tube_positions=gt_pos,
        guide_tube_diameter=12.0e-3,
    )
    # Subcanal central (ix=2, iy=2) => índice 2*5 + 2 = 12, cercado só pelos 4 tubos guias
    assert geom.heated_perim[12] == 0.0

    gt_mask = np.zeros((4, 4), dtype=np.bool_)
    for ry, rx in gt_pos:
        gt_mask[ry, rx] = True

    q_rod = np.full((geom.n_z, 4, 4), 18.0e3, dtype=np.float64)
    q_ch = map_rod_power_to_subchannels(4, q_rod, guide_tube_mask=gt_mask)
    assert np.all(q_ch[:, 12] == 0.0)
    # Conservação exata de potência: apenas 12 varetas combustíveis aquecem o feixe
    assert np.isclose(np.sum(q_ch), 12 * geom.n_z * 18.0e3, rtol=1e-13)

    fluid = build_analytic_pwr_table(constant_properties=False)
    state = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
    state.mass_flow[0, :] = 3500.0 * geom.area
    state.enthalpy[0, :] = 1.28e6
    state.pressure[-1, :] = 15.5e6
    state.linear_power[:, :] = q_ch

    NumbaCPUBackend().solve_steady_state(
        geom, state, fluid, SolverConfig(max_outer_iter=200, tol_pressure=1e-9, tol_enthalpy=1e-9)
    )

    # Simetria exata nos 4 cantos (0, 4, 20, 24)
    for c in (4, 20, 24):
        assert np.allclose(state.enthalpy[:, c], state.enthalpy[:, 0], rtol=1e-11)
        assert np.allclose(state.pressure[:, c], state.pressure[:, 0], rtol=1e-11)

    # Subcanal central não aquecido deve ser o mais frio na saída
    assert state.enthalpy[-1, 12] < np.mean(state.enthalpy[-1, :])

    # Conservação global exata
    m_in = np.sum(state.mass_flow[0, :])
    assert np.allclose(np.sum(state.mass_flow, axis=1), m_in, rtol=1e-12)
    h_in_flux = np.sum(state.mass_flow[0, :] * state.enthalpy[0, :])
    h_out_flux = np.sum(state.mass_flow[-1, :] * state.enthalpy[-1, :])
    q_tot = np.sum(state.linear_power * geom.dz[:, None])
    assert np.isclose(h_out_flux - h_in_flux, q_tot, rtol=1e-11)


def test_full_17x17_westinghouse_assembly_conservation_symmetry_and_vtk(tmp_path: Path):
    """Simula elemento completo Westinghouse 17x17 (264 varetas + 25 tubos guias, 324 subcanais)."""
    asm = PWRAssembly.westinghouse_17x17(n_z=10)
    assert asm.n_rods == 17
    assert asm.n_guide_tubes == 25
    assert asm.n_fuel_rods == 264
    assert len(WESTINGHOUSE_17X17_GUIDE_TUBES) == 25
    assert set(get_standard_guide_tube_positions("westinghouse_17x17", 17)) == set(
        WESTINGHOUSE_17X17_GUIDE_TUBES
    )

    # Confirma simetria octante (8x) do mapa de tubos guias 17x17
    gt_set = set(WESTINGHOUSE_17X17_GUIDE_TUBES)
    for ry, rx in gt_set:
        assert (ry, 16 - rx) in gt_set
        assert (16 - ry, rx) in gt_set
        assert (rx, ry) in gt_set

    geom = asm.build_geometry()
    assert geom.n_ch == 18 * 18
    assert geom.n_gap == 2 * 18 * 17

    fluid = build_analytic_pwr_table(constant_properties=False)
    state = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
    state.mass_flow[0, :] = 3500.0 * geom.area
    state.enthalpy[0, :] = 1.29e6
    state.pressure[-1, :] = 15.5e6

    q_rod = np.full((geom.n_z, 17, 17), 19.0e3, dtype=np.float64)
    state.linear_power[:, :] = asm.map_rod_power(q_rod)

    cfg = SolverConfig(
        max_outer_iter=200,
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

    # Conservação global exata de massa e energia em elemento 17x17 completo
    m_in = np.sum(state.mass_flow[0, :])
    assert np.allclose(np.sum(state.mass_flow, axis=1), m_in, rtol=1e-12)
    h_in_flux = np.sum(state.mass_flow[0, :] * state.enthalpy[0, :])
    h_out_flux = np.sum(state.mass_flow[-1, :] * state.enthalpy[-1, :])
    q_tot = np.sum(state.linear_power * geom.dz[:, None])
    assert np.isclose(h_out_flux - h_in_flux, q_tot, rtol=1e-11)

    # Simetria 4x nos 4 subcanais de canto (0, 17, 306, 323)
    for corner in (17, 17 * 18, 17 * 18 + 17):
        assert np.allclose(state.enthalpy[:, corner], state.enthalpy[:, 0], rtol=1e-9)

    # Condução 1D nas 264 varetas combustíveis (e tubos guias isotérmicos)
    spec = FuelRodSpec(n_fuel_rings=6, n_clad_rings=2)
    gt_mask = asm.guide_tube_mask()
    fstate = solve_bundle_fuel_rods(
        geom, state, fluid, spec, q_rod, n_rods_side=17, guide_tube_mask=gt_mask
    )
    gt_flat = gt_mask.ravel()
    assert np.all(fstate.linear_power[:, gt_flat] == 0.0)
    assert np.allclose(fstate.t_fuel_centerline[:, gt_flat], fstate.t_clad_outer[:, gt_flat])
    assert np.all(fstate.t_fuel_centerline[:, ~gt_flat] > fstate.t_clad_outer[:, ~gt_flat] + 100.0)

    # Exportação VTK 3D com distinção de tubos guias (material_id = 2)
    sub_vtu = export_subchannels_vtu(tmp_path / "w17_sub.vtu", geom, state, 17, asm.pitch)
    rod_vtu = export_fuel_rods_vtu(
        tmp_path / "w17_rods.vtu",
        geom,
        spec,
        fstate,
        17,
        asm.pitch,
        n_theta=6,
        guide_tube_mask=gt_mask,
        guide_tube_diameter=asm.guide_tube_diameter,
    )
    for vtu in (sub_vtu, rod_vtu):
        assert vtu.exists()
        root = ET.parse(vtu).getroot()
        assert root.tag == "VTKFile"
    assert "2" in rod_vtu.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("factory", "expected_gt", "expected_fuel"),
    [
        (PWRAssembly.kwu_16x16, 20, 236),
        (PWRAssembly.westinghouse_16x16, 21, 235),
        (PWRAssembly.westinghouse_16x16_ngf, 21, 235),
    ],
)
def test_full_16x16_assemblies_conservation(factory, expected_gt: int, expected_fuel: int):
    """Simula elementos completos 16x16 (KWU 16x16-20 e Westinghouse 16x16-21) com conservação exata."""
    asm = factory(n_z=10)
    assert asm.n_rods == 16
    assert asm.n_guide_tubes == expected_gt
    assert asm.n_fuel_rods == expected_fuel
    assert len(KWU_16X16_GUIDE_TUBES) == 20
    assert len(WESTINGHOUSE_16X16_GUIDE_TUBES) == 21

    geom = asm.build_geometry()
    assert geom.n_ch == 17 * 17
    assert geom.n_gap == 2 * 17 * 16

    fluid = build_analytic_pwr_table(constant_properties=False)
    state = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
    state.mass_flow[0, :] = 3400.0 * geom.area
    state.enthalpy[0, :] = 1.28e6
    state.pressure[-1, :] = 15.5e6

    q_rod = np.full((geom.n_z, 16, 16), 19.0e3, dtype=np.float64)
    state.linear_power[:, :] = asm.map_rod_power(q_rod)

    cfg = SolverConfig(
        max_outer_iter=200,
        tol_pressure=1e-8,
        tol_enthalpy=1e-8,
        relax_axial_flow=0.6,
        relax_crossflow=0.4,
        relax_pressure=0.4,
        two_phase=True,
    )
    metrics = NumbaCPUBackend().solve_steady_state(geom, state, fluid, cfg)
    assert metrics["res_pressure"] < 1e-7

    m_in = np.sum(state.mass_flow[0, :])
    assert np.allclose(np.sum(state.mass_flow, axis=1), m_in, rtol=1e-12)
    h_in_flux = np.sum(state.mass_flow[0, :] * state.enthalpy[0, :])
    h_out_flux = np.sum(state.mass_flow[-1, :] * state.enthalpy[-1, :])
    q_tot = np.sum(state.linear_power * geom.dz[:, None])
    assert np.isclose(h_out_flux - h_in_flux, q_tot, rtol=1e-11)
