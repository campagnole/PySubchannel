from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from pysubchannel.backends.base import SolverConfig
from pysubchannel.backends.numba_cpu import NumbaCPUBackend, _darcy_friction
from pysubchannel.benchmarks.psbt import build_psbt_b5_geometry
from pysubchannel.closures.spacer_grids import (
    chun_oh_grid_k_excess,
    in_detailed_grid_k,
    rehme_drag_cv,
    w3_spacer_factor_tong,
    yhl_htc_multiplier,
)
from pysubchannel.core.builders import (
    PWRAssembly,
    build_pwr_square_bundle,
    map_rod_power_to_subchannels,
)
from pysubchannel.core.fuel import FuelRodSpec, solve_bundle_fuel_rods
from pysubchannel.core.geometry import SubchannelGeometry, build_channel_gap_csr
from pysubchannel.core.grids import (
    SpacerGridSpec,
    build_grid_aligned_z_nodes,
    compile_spacer_grids_into_geometry,
    kwu_16x16_grids,
    psbt_b5_grids,
    uniform_mv_grids,
    westinghouse_17x17_grids,
)
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.core.state import SubchannelState
from pysubchannel.gui.service import SimulationService
from pysubchannel.io.vtk_export import export_subchannels_vtu


def test_grid_aligned_axial_mesh_exact_faces_and_overlap_validation() -> None:
    """Valida alinhamento exato às faces [z_bottom, z_top] e rejeição de sobreposição."""
    # Sem grades -> malha uniforme idêntica
    z_unif, plc_empty = build_grid_aligned_z_nodes(3.66, 12, ())
    assert plc_empty == ()
    assert z_unif.shape == (13,)
    assert np.allclose(z_unif, np.linspace(0.0, 3.66, 13))

    # Grades passadas fora de ordem + grade próxima à entrada (edge snap)
    g2 = SpacerGridSpec(z_center=2.00, strap_height=0.040, k_loss=1.0)
    g1 = SpacerGridSpec.from_bottom(0.002, strap_height=0.036, k_loss=0.7)
    z_nodes, placements = build_grid_aligned_z_nodes(3.66, 20, (g2, g1))

    assert z_nodes[0] == 0.0
    assert z_nodes[-1] == 3.66
    assert np.all(np.diff(z_nodes) > 0.0)
    assert len(placements) == 2

    # Primeira grade sofre snap limpo para z_bottom = 0.0
    p0, p1 = placements[0], placements[1]
    assert p0.z_bottom == 0.0
    assert math.isclose(z_nodes[p0.cell_index], p0.z_bottom, abs_tol=1e-12)
    assert math.isclose(z_nodes[p0.cell_index + 1], p0.z_top, abs_tol=1e-12)
    assert math.isclose(z_nodes[p1.cell_index], 1.98, abs_tol=1e-12)
    assert math.isclose(z_nodes[p1.cell_index + 1], 2.02, abs_tol=1e-12)

    # Sobreposição de grades deve levantar ValueError (compatível com FAIL do Dakota)
    g_ov_a = SpacerGridSpec(z_center=1.00, strap_height=0.050)
    g_ov_b = SpacerGridSpec(z_center=1.03, strap_height=0.050)
    with pytest.raises(ValueError, match="Sobreposição"):
        build_grid_aligned_z_nodes(3.66, 20, (g_ov_a, g_ov_b))

    with pytest.raises(ValueError, match="fora da altura ativa"):
        build_grid_aligned_z_nodes(3.66, 20, (SpacerGridSpec(z_center=4.0),))


def _build_1d_channel_with_grid(grid: SpacerGridSpec | None) -> SubchannelGeometry:
    height = 2.0
    area = np.array([8.8e-5], dtype=np.float64)
    pw = np.array([0.030], dtype=np.float64)
    dh = 4.0 * area / pw
    gf = np.empty(0, dtype=np.int32)
    gt = np.empty(0, dtype=np.int32)
    ptr, idx, sgn = build_channel_gap_csr(1, gf, gt)

    grids = (grid,) if grid is not None else ()
    z_nodes, placements = build_grid_aligned_z_nodes(height, 12, grids)
    dz = np.diff(z_nodes)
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
        k_grid=np.zeros((dz.shape[0], 1), dtype=np.float64),
    )
    if grids:
        geom = compile_spacer_grids_into_geometry(geom, grids, placements, n_rods=None)
    return geom


@pytest.mark.parametrize("loss_model", ["direct", "rehme", "detailed_geometric", "chun_oh_in"])
def test_1d_analytical_grid_pressure_drop_models(loss_model: str) -> None:
    """Valida queda de pressão analítica exata 1D para os 4 modelos de perda de grade."""
    fluid = build_analytic_pwr_table(constant_properties=True)
    rho = 710.0
    mu = 8.6e-5
    m_in = 0.30
    p_out = 15.5e6

    grid = SpacerGridSpec(
        z_center=1.0,
        strap_height=0.040,
        loss_model=loss_model,
        k_loss=1.15,
        blockage_ratio=0.25,
        eps_strap=0.14,
        eps_spring=0.05,
        eps_vane=0.06,
        vane_angle_deg=28.0,
    )
    geom = _build_1d_channel_with_grid(grid)
    st = SubchannelState.allocate(geom.n_z, 1, 0)
    st.mass_flow[0, 0] = m_in
    st.enthalpy[0, 0] = 1.25e6
    st.pressure[-1, 0] = p_out

    cfg = SolverConfig(max_outer_iter=200, tol_pressure=1e-11, tol_enthalpy=1e-11)
    NumbaCPUBackend().solve_steady_state(geom, st, fluid, cfg)

    area = float(geom.area[0])
    dh = float(geom.dh[0])
    g_flux = m_in / area
    re = m_in * dh / (area * mu)
    f_d = _darcy_friction(re)
    dp_bare = (f_d * 2.0 / dh) * (g_flux * g_flux / (2.0 * rho)) + rho * cfg.gravity * 2.0

    if loss_model == "direct":
        k_expected = 1.15
    elif loss_model == "rehme":
        k_expected = rehme_drag_cv(re) * (0.25 ** 2)
    elif loss_model == "chun_oh_in":
        cell_idx = int(np.argmax(geom.grid_chun_oh_params[:, 0, 0]))
        p = geom.grid_chun_oh_params[cell_idx, 0, :]
        k_expected = chun_oh_grid_k_excess(
            re, f_d, dh, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9]
        )
    else:
        k_expected = in_detailed_grid_k(0.14, 0.05, 0.06, 0.040, dh)

    dp_expected = dp_bare + k_expected * (g_flux * g_flux / (2.0 * rho))
    dp_sim = float(st.pressure[0, 0] - st.pressure[-1, 0])
    assert math.isclose(dp_sim, dp_expected, rel_tol=1e-7)


def test_channel_type_factors_and_decay_superposition_modes() -> None:
    """Valida diferenciação de K por tipo de subcanal e modos de superposição axial."""
    g1 = SpacerGridSpec(
        z_center=0.80,
        strap_height=0.040,
        loss_model="direct",
        k_loss=1.0,
        blockage_ratio=0.25,
        eps_vane=0.06,
        vane_pattern="checkerboard_swirl",
        vane_angle_deg=28.0,
        delta_beta_mv=0.020,
        channel_type_factors=(("interior", 1.1), ("edge", 0.9), ("corner", 0.8)),
    )
    g2 = SpacerGridSpec(
        z_center=0.95,
        strap_height=0.040,
        loss_model="direct",
        k_loss=0.8,
        blockage_ratio=0.20,
        eps_vane=0.05,
        vane_pattern="checkerboard_swirl",
        vane_angle_deg=25.0,
        delta_beta_mv=0.015,
    )

    geoms = {
        mode: build_pwr_square_bundle(
            n_rods=3,
            pitch=12.6e-3,
            rod_diameter=9.5e-3,
            height=2.0,
            n_z=20,
            spacer_grids=(g1, g2),
            decay_superposition=mode,
        )
        for mode in ("nearest", "max", "sum")
    }

    # Diferenciação por tipo de subcanal na primeira grade (canto=0, borda=1, interno=5)
    g_max = geoms["max"]
    g1_cell = int(np.argmax(g_max.k_grid[:, 5]))
    assert math.isclose(float(g_max.k_grid[g1_cell, 5]), 1.1, rel_tol=1e-12)
    assert math.isclose(float(g_max.k_grid[g1_cell, 1]), 0.9, rel_tol=1e-12)
    assert math.isclose(float(g_max.k_grid[g1_cell, 0]), 0.8, rel_tol=1e-12)

    # A jusante da segunda grade (z_mid > 0.97 m): sum > max >= nearest
    z_mid = 0.5 * (g_max.z_nodes[:-1] + g_max.z_nodes[1:])
    down_idx = int(np.searchsorted(z_mid, 1.05))
    assert float(geoms["sum"].beta_grid_add[down_idx, 0]) > float(
        geoms["max"].beta_grid_add[down_idx, 0]
    )
    assert float(geoms["max"].beta_grid_add[down_idx, 0]) >= float(
        geoms["nearest"].beta_grid_add[down_idx, 0]
    )
    assert float(geoms["sum"].htc_grid_mult[down_idx, 5]) > float(
        geoms["max"].htc_grid_mult[down_idx, 5]
    )

    # Decaimento monotônico após a última grade
    last_tail = g_max.htc_grid_mult[down_idx:, 5]
    assert np.all(last_tail >= 1.0)
    assert np.all(np.diff(last_tail) <= 1e-12)


def test_split_vane_directed_crossflow_momentum_and_thermal_modes() -> None:
    """Valida projeção de divergência nula, conservação exata e ambos modos de aleta."""
    grids = (
        SpacerGridSpec(
            z_center=0.60,
            strap_height=0.040,
            k_loss=0.9,
            blockage_ratio=0.25,
            eps_vane=0.07,
            vane_pattern="checkerboard_swirl",
            vane_angle_deg=30.0,
            delta_beta_mv=0.015,
            tdc=0.038,
        ),
        SpacerGridSpec(
            z_center=1.20,
            strap_height=0.040,
            k_loss=0.9,
            blockage_ratio=0.25,
            eps_vane=0.07,
            vane_pattern="uniform_x",
            vane_angle_deg=25.0,
            delta_beta_mv=0.010,
            tdc=0.038,
        ),
    )
    geom = build_pwr_square_bundle(
        n_rods=3,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=1.8,
        n_z=14,
        guide_tube_positions=[(1, 1)],
        guide_tube_diameter=11.0e-3,
        spacer_grids=grids,
    )

    # 1. Divergência exata nula da projeção de vórtice em TODOS os subcanais (internos, borda, canto)
    for n in range(geom.n_z):
        for i in range(geom.n_ch):
            div_i = 0.0
            for idx in range(int(geom.ch_gap_ptr[i]), int(geom.ch_gap_ptr[i + 1])):
                g = int(geom.ch_gap_indices[idx])
                s = int(geom.ch_gap_sign[idx])
                div_i += s * float(geom.vane_swirl_divfree[n, g])
            assert abs(div_i) < 1e-14

    fluid = build_analytic_pwr_table(constant_properties=False)
    backend = NumbaCPUBackend()

    # 2. Feixe adiabático com entalpia uniforme: preservação exata de entalpia em ambos os modos
    for mode in ("momentum", "thermal"):
        st_ad = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
        st_ad.mass_flow[0, :] = 3200.0 * geom.area
        st_ad.enthalpy[0, :] = 1.30e6
        st_ad.pressure[-1, :] = 15.5e6
        backend.solve_steady_state(
            geom,
            st_ad,
            fluid,
            SolverConfig(
                max_outer_iter=150,
                tol_pressure=1e-9,
                tol_enthalpy=1e-9,
                vane_crossflow_mode=mode,
            ),
        )
        assert np.max(np.abs(st_ad.enthalpy - 1.30e6)) < 1e-6
        if mode == "momentum":
            assert float(np.max(np.abs(st_ad.cross_flow))) > 1e-3

    # 3. Feixe aquecido assimétrico bifásico: conservação exata < 1e-12 / < 1e-11 nos dois modos
    q_rod = np.full((geom.n_z, 3, 3), 24.0e3, dtype=np.float64)
    q_rod[:, 0, 0] *= 1.45
    gt_mask = np.zeros((3, 3), dtype=np.bool_)
    gt_mask[1, 1] = True
    q_ch = map_rod_power_to_subchannels(3, q_rod, guide_tube_mask=gt_mask)

    results = {}
    for mode in ("momentum", "thermal"):
        st = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
        st.mass_flow[0, :] = 3200.0 * geom.area
        st.enthalpy[0, :] = 1.38e6
        st.pressure[-1, :] = 15.5e6
        st.linear_power[:, :] = q_ch
        metrics = backend.solve_steady_state(
            geom,
            st,
            fluid,
            SolverConfig(
                max_outer_iter=250,
                tol_pressure=1e-8,
                tol_enthalpy=1e-8,
                two_phase=True,
                vane_crossflow_mode=mode,
            ),
        )
        m_in_tot = float(np.sum(st.mass_flow[0, :]))
        assert np.allclose(np.sum(st.mass_flow, axis=1), m_in_tot, rtol=1e-12)
        h_in_f = float(np.sum(st.mass_flow[0, :] * st.enthalpy[0, :]))
        h_out_f = float(np.sum(st.mass_flow[-1, :] * st.enthalpy[-1, :]))
        q_tot = float(np.sum(st.linear_power * geom.dz[:, None]))
        assert math.isclose(h_out_f - h_in_f, q_tot, rel_tol=1e-11)
        results[mode] = (st, metrics)

    # Os dois modos produzem campos de cross-flow distintos (didático vs SIMPLE acoplado)
    assert not np.allclose(results["momentum"][0].cross_flow, results["thermal"][0].cross_flow)


def test_yhl_htc_and_tong_chf_spacer_factor_effects() -> None:
    """Valida que YHL reduz T_clad monofásica e Tong F_s / override eleva CHF e DNBR."""
    # Teste analítico pontual das funções de fechamento
    assert math.isclose(yhl_htc_multiplier(0.0, 0.012, 0.0, 0.0, 0.0), 1.0, rel_tol=1e-15)
    assert yhl_htc_multiplier(0.0, 0.012, 0.25, 0.06, math.radians(28.0)) > 1.30
    assert math.isclose(w3_spacer_factor_tong(3500.0, 0.0), 1.0, rel_tol=1e-15)
    assert w3_spacer_factor_tong(3500.0, 0.038) > 1.08

    fluid = build_analytic_pwr_table(constant_properties=False)
    spec = FuelRodSpec(n_fuel_rings=8, n_clad_rings=3)
    backend = NumbaCPUBackend()

    # Compara mesma malha axial: uma grade com efeitos nulos vs grade com YHL + Tong F_s
    g_zero = SpacerGridSpec(
        z_center=0.90,
        strap_height=0.040,
        k_loss=0.0,
        blockage_ratio=0.0,
        eps_vane=0.0,
        vane_pattern="none",
        vane_angle_deg=0.0,
        delta_beta_mv=0.0,
        tdc=0.0,
    )
    g_mv = SpacerGridSpec(
        z_center=0.90,
        strap_height=0.040,
        k_loss=0.9,
        blockage_ratio=0.28,
        eps_vane=0.07,
        vane_pattern="none",
        vane_angle_deg=30.0,
        delta_beta_mv=0.0,
        tdc=0.038,
    )
    g_ovr = SpacerGridSpec(
        z_center=0.90,
        strap_height=0.040,
        k_loss=0.9,
        blockage_ratio=0.28,
        eps_vane=0.07,
        vane_pattern="none",
        vane_angle_deg=30.0,
        delta_beta_mv=0.0,
        f_chf_override=1.25,
    )

    def _run(grid_spec: SpacerGridSpec) -> tuple[SubchannelGeometry, SubchannelState, np.ndarray]:
        geom = build_pwr_square_bundle(
            n_rods=2,
            pitch=12.6e-3,
            rod_diameter=9.5e-3,
            height=2.0,
            n_z=12,
            spacer_grids=(grid_spec,),
        )
        st = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
        st.mass_flow[0, :] = 3500.0 * geom.area
        st.enthalpy[0, :] = 1.25e6
        st.pressure[-1, :] = 15.5e6
        q_rod = np.full((geom.n_z, 2, 2), 18.0e3, dtype=np.float64)
        st.linear_power[:, :] = map_rod_power_to_subchannels(2, q_rod)
        backend.solve_steady_state(
            geom,
            st,
            fluid,
            SolverConfig(
                max_outer_iter=150,
                tol_pressure=1e-9,
                tol_enthalpy=1e-9,
                two_phase=True,
                chf_model="w3",
            ),
        )
        fstate = solve_bundle_fuel_rods(geom, st, fluid, spec, q_rod, n_rods_side=2)
        return geom, st, fstate.t_clad_outer

    geom_0, st_0, tco_0 = _run(g_zero)
    geom_mv, st_mv, tco_mv = _run(g_mv)
    _, st_ovr, _ = _run(g_ovr)

    grid_cell = int(np.argmax(geom_mv.htc_grid_mult[:, 4]))
    assert geom_0.n_z == geom_mv.n_z
    assert np.allclose(geom_0.htc_grid_mult, 1.0)
    assert np.allclose(st_0.f_chf_grid, 1.0)
    # Na célula da grade e imediatamente a jusante, YHL reduz T_clad externa
    assert float(tco_mv[grid_cell, 0]) < float(tco_0[grid_cell, 0])
    # Tong F_s > 1 eleva CHF e DNBR a jusante da grade
    assert float(st_mv.f_chf_grid[grid_cell + 1, 4]) > 1.05
    assert float(st_mv.chf[grid_cell + 1, 4]) > float(st_0.chf[grid_cell + 1, 4])
    assert float(st_mv.dnbr[grid_cell + 1, 4]) > float(st_0.dnbr[grid_cell + 1, 4])
    # Override explícito aplica exatamente 1.25
    assert math.isclose(float(st_ovr.f_chf_grid[grid_cell + 1, 4]), 1.25, rel_tol=1e-12)


def test_standard_catalogs_psbt_vtk_and_gui_integration(tmp_path: Path) -> None:
    """Valida catálogos padrão, 17 grades PSBT B5, exportação VTK e GUI com grades."""
    assert len(westinghouse_17x17_grids(include_ifm=True)) == 11
    assert len(westinghouse_17x17_grids(include_ifm=False)) == 8
    assert len(kwu_16x16_grids()) == 9
    assert len(psbt_b5_grids()) == 17
    assert len(uniform_mv_grids(n_grids=5)) == 5

    # PSBT B5 com 17 grades alinhadas na malha axial
    geom_b5 = build_psbt_b5_geometry(n_z=24)
    grid_cells_b5 = [n for n in range(geom_b5.n_z) if float(np.max(geom_b5.k_grid[n, :])) > 0.0]
    assert len(grid_cells_b5) == 17

    # Elemento Westinghouse 17x17 com catálogo Rehme + exportação VTK dos campos de grade
    assy = PWRAssembly.westinghouse_17x17(
        n_z=12,
        spacer_grids=westinghouse_17x17_grids(loss_model="rehme"),
    )
    geom_17 = assy.build_geometry()
    st_17 = SubchannelState.allocate(geom_17.n_z, geom_17.n_ch, geom_17.n_gap)
    st_17.mass_flow[0, :] = 3500.0 * geom_17.area
    st_17.enthalpy[0, :] = 1.29e6
    st_17.pressure[-1, :] = 15.5e6
    q_rod = np.full((geom_17.n_z, 17, 17), 18.0e3, dtype=np.float64)
    st_17.linear_power[:, :] = assy.map_rod_power(q_rod)

    NumbaCPUBackend().solve_steady_state(
        geom_17,
        st_17,
        build_analytic_pwr_table(),
        SolverConfig(max_outer_iter=200, tol_pressure=1e-7, tol_enthalpy=1e-7, two_phase=True),
    )
    assert np.allclose(
        np.sum(st_17.mass_flow, axis=1), float(np.sum(st_17.mass_flow[0, :])), rtol=1e-12
    )

    vtu_path = export_subchannels_vtu(tmp_path / "w17_grids.vtu", geom_17, st_17, 17, assy.pitch)
    tree = ET.parse(vtu_path)
    cell_array_names = {
        el.attrib.get("Name") for el in tree.findall(".//CellData/DataArray")
    }
    assert {"k_grid", "htc_grid_mult", "f_chf_grid"}.issubset(cell_array_names)

    # GUI com banco de grades uniform_mv, perda geométrica detalhada e modo térmico didático
    svc = SimulationService(output_dir=tmp_path)
    res = svc.run_yaml_text(
        """
case:
  name: pwr_3x3_grids_mv
geometry:
  type: bundle
  n_rods: 3
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 3.66 m
  n_z: 12
  boundary_condition: wall
spacer_grids:
  preset: uniform_mv
  loss_model: detailed_geometric
  vane_pattern: checkerboard_swirl
  decay_superposition: max
solver:
  vane_crossflow_mode: thermal
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3500.0
  t_inlet: 296 C
  q_rod_avg: 18 kW/m
fluid:
  source: analytic
fuel:
  enabled: true
""",
        save_results=False,
    )
    assert len(res["geometry"]["grid_elevations_m"]) == 5
    assert "htc_grid_mult" in res["fields_cell"]
    assert "f_chf_grid" in res["fields_cell"]
    assert "axial_velocity_m_s" in res["fields_node"]
    assert "pressure_drop_kPa" in res["fields_node"]
    assert "pressure_drop_friction_kPa" in res["fields_node"]
    assert "loss_coeff_cum" in res["fields_node"]
    assert "pressure_drop_local_kPa" in res["fields_cell"]
    assert "loss_coeff_local" in res["fields_cell"]
    assert "k_grid_eff" in res["fields_cell"]
    assert res["summary"]["max_velocity_m_s"] > 0.0
    assert res["summary"]["k_loss_total_avg"] > 0.0
    assert res["summary"]["delta_p_friction_kPa"] > 0.0
    assert "v_out_m_s" in res["outlet_table"][0]
    assert "delta_p_kPa" in res["outlet_table"][0]
    assert "k_loss_total" in res["outlet_table"][0]
    assert res["summary"]["mass_conservation_rel_err"] < 1e-12
    assert res["summary"]["energy_conservation_rel_err"] < 1e-11


def test_hydraulic_diagnostics_velocity_and_loss_coefficients_analytical(tmp_path: Path) -> None:
    """Valida velocidade axial u(z), ΔP e coeficiente K (local e acumulado) contra solução 1D."""
    fluid = build_analytic_pwr_table(constant_properties=True)
    rho = 710.0
    mu = 8.6e-5
    m_in = 0.30
    p_out = 15.5e6

    grid = SpacerGridSpec(
        z_center=1.0,
        strap_height=0.040,
        loss_model="rehme",
        blockage_ratio=0.25,
    )
    geom = _build_1d_channel_with_grid(grid)
    st = SubchannelState.allocate(geom.n_z, 1, 0)
    st.mass_flow[0, 0] = m_in
    st.enthalpy[0, 0] = 1.25e6
    st.pressure[-1, 0] = p_out

    cfg = SolverConfig(max_outer_iter=200, tol_pressure=1e-11, tol_enthalpy=1e-11)
    metrics = NumbaCPUBackend().solve_steady_state(geom, st, fluid, cfg)

    area = float(geom.area[0])
    dh = float(geom.dh[0])
    g_flux = m_in / area
    u_exact = m_in / (rho * area)
    re = m_in * dh / (area * mu)
    f_d = _darcy_friction(re)
    k_rehme = rehme_drag_cv(re) * (0.25 ** 2)
    k_total_exact = f_d * 2.0 / dh + k_rehme
    dp_fric_exact = k_total_exact * (g_flux * g_flux / (2.0 * rho))
    dp_total_exact = dp_fric_exact + rho * cfg.gravity * 2.0

    # Velocidade axial uniforme exata
    assert np.allclose(st.axial_velocity[:, 0], u_exact, rtol=1e-11)
    assert math.isclose(metrics["max_velocity"], u_exact, rel_tol=1e-11)

    # Queda de pressão total e local consistentes
    assert st.pressure_drop_total[0, 0] == 0.0
    assert math.isclose(float(st.pressure_drop_total[-1, 0]), dp_total_exact, rel_tol=1e-7)
    assert math.isclose(
        float(np.sum(st.pressure_drop_local[:, 0])),
        float(st.pressure_drop_total[-1, 0]),
        rel_tol=1e-12,
    )

    # Coeficiente de perda de carga local, acumulado e K_grid efetivo de Rehme
    assert st.loss_coeff_cum[0, 0] == 0.0
    assert math.isclose(float(st.loss_coeff_cum[-1, 0]), k_total_exact, rel_tol=1e-11)
    assert math.isclose(
        float(np.sum(st.loss_coeff_local[:, 0])),
        float(st.loss_coeff_cum[-1, 0]),
        rel_tol=1e-12,
    )
    assert math.isclose(float(st.pressure_drop_friction[-1, 0]), dp_fric_exact, rel_tol=1e-11)
    grid_cell = int(np.argmax(st.k_grid_eff[:, 0]))
    assert math.isclose(float(st.k_grid_eff[grid_cell, 0]), k_rehme, rel_tol=1e-11)

    # Exportação VTK inclui todos os novos diagnósticos hidráulicos
    geom_2x2 = build_pwr_square_bundle(
        n_rods=2,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=2.0,
        n_z=8,
        spacer_grids=(grid,),
    )
    st_2x2 = SubchannelState.allocate(geom_2x2.n_z, geom_2x2.n_ch, geom_2x2.n_gap)
    st_2x2.mass_flow[0, :] = 3500.0 * geom_2x2.area
    st_2x2.enthalpy[0, :] = 1.25e6
    st_2x2.pressure[-1, :] = 15.5e6
    NumbaCPUBackend().solve_steady_state(geom_2x2, st_2x2, fluid, cfg)
    vtu_path = export_subchannels_vtu(tmp_path / "hyd_diag.vtu", geom_2x2, st_2x2, 2, 12.6e-3)
    tree = ET.parse(vtu_path)
    names = {el.attrib.get("Name") for el in tree.findall(".//CellData/DataArray")}
    assert {
        "axial_velocity_m_s",
        "pressure_drop_total_Pa",
        "pressure_drop_local_Pa",
        "pressure_drop_friction_Pa",
        "loss_coeff_local",
        "loss_coeff_cum",
        "k_grid_eff",
    }.issubset(names)
