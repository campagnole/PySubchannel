"""Testes de verificação física, analítica e YAML para núcleos heterogêneos (v0.3.2).

Cobre:
  - Interseção analítica exata círculo–retângulo e conservação exata de área/perímetro/gaps sob bowing;
  - Núcleo 2×2 heterogêneo (simetria diagonal exata, conservação massa < 1e-12 e energia < 1e-11,
    grades espaçadoras desalinhadas multi-célula, bocais distintos e condução 1D por vareta);
  - Combustível anômalo pino-a-pino (swelling, bowing, bloqueio axial localizado e VTK assembly_type_id);
  - Interface não-conforme entre redes distintas (4×4 ao lado de 5×5 no mesmo assembly_pitch);
  - Camada YAML completa, round-trip, diagnóstico "banana" e execução end-to-end do exemplo oficial.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from pysubchannel.backends.base import SolverConfig
from pysubchannel.core.builders import PWRAssembly
from pysubchannel.core.core_map import (
    CoreAssemblyTypeSpec,
    CoreBypassSpec,
    LowerNozzleSpec,
    ReactorCoreBuilder,
    UpperNozzleSpec,
    circle_rect_area_and_arc,
)
from pysubchannel.core.fuel import FuelRodSpec
from pysubchannel.core.grids import LocalAxialBlockageSpec, SpacerGridSpec
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.io import (
    InputValidationError,
    SimulationInput,
    export_core_vtu,
    get_preset_path,
    load_input,
    run_input_file,
)
from pysubchannel.session import SubchannelSession

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_circle_rect_analytical_and_bowing_exact_conservation() -> None:
    """Valida interseção analítica círculo–retângulo e conservação exata sob bowing lateral."""
    r = 4.75e-3

    # 1. Caso analítico centrado: quadrante exato = (pi*r^2/4, pi*r/2)
    a_q, l_q = circle_rect_area_and_arc(0.0, 0.0, r, 0.0, 0.0, 0.02, 0.02)
    assert a_q == pytest.approx(0.25 * math.pi * r * r, rel=1e-14, abs=1e-18)
    assert l_q == pytest.approx(0.5 * math.pi * r, rel=1e-14, abs=1e-18)

    # 2. Contenção completa e disjunção completa
    a_full, l_full = circle_rect_area_and_arc(0.0, 0.0, r, -0.02, -0.02, 0.02, 0.02)
    assert a_full == pytest.approx(math.pi * r * r, rel=1e-14)
    assert l_full == pytest.approx(2.0 * math.pi * r, rel=1e-14)
    assert circle_rect_area_and_arc(0.0, 0.0, r, 0.01, 0.01, 0.02, 0.02) == (0.0, 0.0)

    # 3. Conservação exata sobre os 4 retângulos ao redor para vários deslocamentos (dx, dy)
    quads = (
        (-0.02, -0.02, 0.0, 0.0),
        (0.0, -0.02, 0.02, 0.0),
        (-0.02, 0.0, 0.0, 0.02),
        (0.0, 0.0, 0.02, 0.02),
    )
    for dx, dy in ((0.0, 0.0), (0.8e-3, 0.0), (1.1e-3, -0.6e-3), (-2.0e-3, 1.5e-3), (4.7e-3, 0.2e-3)):
        tot_a = 0.0
        tot_l = 0.0
        for x0, y0, x1, y1 in quads:
            ai, li = circle_rect_area_and_arc(dx, dy, r, x0, y0, x1, y1)
            tot_a += ai
            tot_l += li
        assert tot_a == pytest.approx(math.pi * r * r, rel=1e-13, abs=1e-18)
        assert tot_l == pytest.approx(2.0 * math.pi * r, rel=1e-13, abs=1e-18)

    # 4. Compara elemento 3x3 pino-a-pino sem bowing vs. com bowing no pino central (1, 1)
    base_assy = PWRAssembly(
        n_rods=3,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=2.0,
        n_z=8,
        boundary_condition="symmetry",
    )
    dx_b, dy_b = 0.85e-3, 0.45e-3
    bow_spec = CoreAssemblyTypeSpec.create(
        "bowed",
        base_assy,
        rod_bowing_offsets={(1, 1): (dx_b, dy_b)},
    )
    core_ref = ReactorCoreBuilder(
        base_assy, [[1]], default_fidelity="pin_by_pin", include_baffle_wall_friction=False
    ).build()
    core_bow = ReactorCoreBuilder(
        base_assy,
        [[1]],
        default_fidelity="pin_by_pin",
        include_baffle_wall_friction=False,
        assembly_types={"bowed": bow_spec},
        assembly_type_map={(0, 0): "bowed"},
    ).build()

    # Bowing puro conserva área total e perímetros molhado/aquecido totais à precisão de máquina
    assert float(np.sum(core_bow.geometry.area)) == pytest.approx(
        float(np.sum(core_ref.geometry.area)), rel=1e-13
    )
    assert float(np.sum(core_bow.geometry.wetted_perim)) == pytest.approx(
        float(np.sum(core_ref.geometry.wetted_perim)), rel=1e-13
    )
    assert float(np.sum(core_bow.geometry.heated_perim)) == pytest.approx(
        float(np.sum(core_ref.geometry.heated_perim)), rel=1e-13
    )

    # Subcanal superior-direito (2,2) é comprimido; inferior-esquerdo (1,1) é dilatado
    grid_ref = core_ref.assembly_slots[0].local_grid_channel_ids
    grid_bow = core_bow.assembly_slots[0].local_grid_channel_ids
    ch_ur_ref, ch_ur_bow = grid_ref[2][2], grid_bow[2][2]
    ch_ll_ref, ch_ll_bow = grid_ref[1][1], grid_bow[1][1]
    assert core_bow.geometry.area[ch_ur_bow] < core_ref.geometry.area[ch_ur_ref]
    assert core_bow.geometry.dh[ch_ur_bow] < core_ref.geometry.dh[ch_ur_ref]
    assert core_bow.geometry.heated_perim[ch_ur_bow] > core_ref.geometry.heated_perim[ch_ur_ref]
    assert core_bow.geometry.area[ch_ll_bow] > core_ref.geometry.area[ch_ll_ref]

    # Gap horizontal entre (2,1) e (2,2) é delimitado pelos pinos (1,1) e (2,1): distância euclidiana exata!
    ch_ul_bow = grid_bow[2][1]
    g_match = [
        g
        for g in range(core_bow.geometry.n_gap)
        if {int(core_bow.geometry.gap_from[g]), int(core_bow.geometry.gap_to[g])} == {ch_ul_bow, ch_ur_bow}
    ]
    assert len(g_match) == 1
    expected_sg = math.hypot(0.0 - dx_b, 12.6e-3 - dy_b) - 9.5e-3
    assert float(core_bow.geometry.gap_width[g_match[0]]) == pytest.approx(expected_sg, rel=1e-12)

    # 5. Guarda física contra colisão entre pinos
    bad_bow = CoreAssemblyTypeSpec.create(
        "colisao", base_assy, rod_bowing_offsets={(1, 1): (3.5e-3, 0.0)}
    )
    with pytest.raises(ValueError, match="Colisão|interpenetração"):
        ReactorCoreBuilder(
            base_assy,
            [[1]],
            default_fidelity="pin_by_pin",
            assembly_types={"colisao": bad_bow},
            assembly_type_map={(0, 0): "colisao"},
        ).build()


def test_heterogeneous_2x2_symmetry_conservation_staggered_grids_nozzles_and_fuel() -> None:
    """Núcleo 2×2 xadrez heterogêneo: simetria exata, conservação < 1e-12/1e-11, grades/bocais/varetas distintos."""
    fluid = build_analytic_pwr_table()
    assy_std = PWRAssembly(
        n_rods=4,
        pitch=12.6e-3,
        rod_diameter=9.50e-3,
        height=2.40,
        n_z=12,
        boundary_condition="symmetry",
    )
    assy_lta = PWRAssembly(
        n_rods=4,
        pitch=12.6e-3,
        rod_diameter=9.14e-3,
        height=2.40,
        n_z=12,
        boundary_condition="symmetry",
    )
    # Grades desalinhadas e com sobreposição parcial entre tipos A e B!
    grids_std = (
        SpacerGridSpec(z_center=0.60, strap_height=0.040, k_loss=0.80, loss_model="direct"),
        SpacerGridSpec(z_center=1.20, strap_height=0.040, k_loss=0.90, loss_model="direct"),
        SpacerGridSpec(z_center=1.80, strap_height=0.040, k_loss=0.80, loss_model="direct"),
    )
    grids_lta = (
        SpacerGridSpec(z_center=0.615, strap_height=0.050, k_loss=1.10, loss_model="direct"),
        SpacerGridSpec(z_center=1.00, strap_height=0.030, k_loss=0.70, loss_model="direct"),
        SpacerGridSpec(z_center=1.50, strap_height=0.030, k_loss=0.70, loss_model="direct"),
        SpacerGridSpec(z_center=1.80, strap_height=0.040, k_loss=1.00, loss_model="direct"),
    )
    fuel_std = FuelRodSpec(r_fuel=4.095e-3, r_clad_inner=4.180e-3, r_clad_outer=4.750e-3, h_gap=10000.0)
    fuel_lta = FuelRodSpec(r_fuel=3.922e-3, r_clad_inner=4.000e-3, r_clad_outer=4.570e-3, h_gap=5500.0)

    spec_lta = CoreAssemblyTypeSpec.create(
        "lta",
        assy_lta,
        spacer_grids=grids_lta,
        lower_nozzle_k=3.0,
        upper_nozzle_k=1.6,
        fuel_spec=fuel_lta,
    )

    core = ReactorCoreBuilder(
        assembly=assy_std,
        core_mask=[[1, 1], [1, 1]],
        assembly_pitch=52.0e-3,
        symmetry="full",
        default_fidelity="lumped_1ch",
        lower_nozzle=LowerNozzleSpec(k_base=1.2),
        upper_nozzle=UpperNozzleSpec(k_base=1.0),
        spacer_grids=grids_std,
        assembly_types={"lta": spec_lta},
        assembly_type_map=[["default", "lta"], ["lta", "default"]],
    ).build()

    assert core.is_heterogeneous
    assert set(core.assembly_type_names) == {"default", "lta"}

    # Verifica conservação exata da perda K total das grades por canal mesmo em células subdivididas!
    ch_std = core.get_slot(0, 0).channel_ids[0]
    ch_lta = core.get_slot(0, 1).channel_ids[0]
    assert float(np.sum(core.geometry.k_grid[:, ch_std])) == pytest.approx(0.80 + 0.90 + 0.80, rel=1e-13)
    assert float(np.sum(core.geometry.k_grid[:, ch_lta])) == pytest.approx(1.10 + 0.70 + 0.70 + 1.00, rel=1e-13)
    assert float(core.geometry.inlet_k_loss[ch_std]) == pytest.approx(1.2, rel=1e-13)
    assert float(core.geometry.inlet_k_loss[ch_lta]) == pytest.approx(3.0, rel=1e-13)

    cfg = SolverConfig(
        two_phase=False,
        inlet_bc_mode="uniform_pressure",
        linear_solver="direct",
        max_outer_iter=150,
        tol_pressure=1e-8,
        tol_enthalpy=1e-8,
    )
    sess = SubchannelSession.from_core(core, fluid, config=cfg, fuel_spec=fuel_std)
    q_ch, q_rod = core.build_core_power(2.4e6, radial_profile="uniform", axial_profile="sine")
    m_in, h_in, p_out = core.build_inlet_conditions(12.0, 563.15, 15.5e6, fluid)
    sess.set_core_power(q_ch, q_rod_physical=q_rod)
    sess.set_inlet_bc(m_in, h_in, p_out)
    metrics = sess.solve()

    assert metrics["mass_balance_error"] < 1e-12
    assert metrics["energy_balance_error"] < 1e-11

    sums = {(s.ay, s.ax): s for s in core.summarize_by_assembly(sess.state, sess.fuel_state)}
    # Simetria xadrez diagonal exata
    for a, b in (((0, 0), (1, 1)), ((0, 1), (1, 0))):
        assert sums[a].assembly_type == sums[b].assembly_type
        assert sums[a].mass_flow_in_kg_s == pytest.approx(sums[b].mass_flow_in_kg_s, rel=1e-6)
        assert sums[a].mass_flow_out_kg_s == pytest.approx(sums[b].mass_flow_out_kg_s, rel=1e-6)
        assert sums[a].t_out_avg_k == pytest.approx(sums[b].t_out_avg_k, rel=1e-6)
        assert sums[a].max_t_fuel_centerline_k == pytest.approx(
            sums[b].max_t_fuel_centerline_k, rel=1e-6
        )

    # Física: LTA tem bocal inferior mais restritivo (K=3.0 vs 1.2) -> entra menos vazão no LTA!
    assert sums[(0, 1)].mass_flow_in_kg_s < sums[(0, 0)].mass_flow_in_kg_s
    # Física: LTA tem h_gap degradado (5500 vs 10000) -> T_UO2,cl estritamente maior no LTA!
    assert sums[(0, 1)].max_t_fuel_centerline_k > sums[(0, 0)].max_t_fuel_centerline_k + 40.0


def test_heterogeneous_pin_by_pin_anomalous_swelling_bowing_axial_blockage_and_vtk(
    tmp_path: Path,
) -> None:
    """Compara elemento normal vs. anômalo pino-a-pino (shared seam) com swelling, bowing, bloqueio axial e VTK."""
    fluid = build_analytic_pwr_table()
    assy = PWRAssembly(
        n_rods=3,
        pitch=12.6e-3,
        rod_diameter=9.50e-3,
        height=2.0,
        n_z=12,
        boundary_condition="symmetry",
    )
    anom_spec = CoreAssemblyTypeSpec.create(
        "anomalo",
        assy,
        lower_nozzle_k=2.0,
        rod_diameter_overrides={(1, 1): 10.60e-3},
        rod_bowing_offsets={(1, 1): (0.55e-3, 0.35e-3)},
        local_blockages=(
            LocalAxialBlockageSpec(
                z_center=1.0,
                length=0.06,
                blockage_ratio=0.50,
                subchannels=((1, 1), (1, 2), (2, 1), (2, 2)),
            ),
        ),
    )

    core = ReactorCoreBuilder(
        assembly=assy,
        core_mask=[[1, 1]],
        assembly_pitch=39.0e-3,
        symmetry="full",
        boundary_mode="shared",
        default_fidelity="pin_by_pin",
        lower_nozzle=LowerNozzleSpec(k_base=1.0),
        upper_nozzle=UpperNozzleSpec(k_base=1.0),
        bypass=CoreBypassSpec(enabled=True, flow_fraction=0.05),
        assembly_types={"anomalo": anom_spec},
        assembly_type_map={(0, 1): "anomalo"},
    ).build()

    cfg = SolverConfig(
        two_phase=False,
        inlet_bc_mode="uniform_pressure",
        linear_solver="direct",
        max_outer_iter=150,
        tol_pressure=1e-7,
        tol_enthalpy=1e-7,
    )
    fuel_spec = FuelRodSpec(r_fuel=4.095e-3, r_clad_inner=4.180e-3, r_clad_outer=4.750e-3, h_gap=10000.0)
    sess = SubchannelSession.from_core(core, fluid, config=cfg, fuel_spec=fuel_spec)
    q_ch, q_rod = core.build_core_power(0.75e6, radial_profile="uniform", axial_profile="sine")
    m_in, h_in, p_out = core.build_inlet_conditions(4.0, 563.15, 15.5e6, fluid)
    sess.set_core_power(q_ch, q_rod_physical=q_rod)
    sess.set_inlet_bc(m_in, h_in, p_out)
    metrics = sess.solve()

    assert metrics["mass_balance_error"] < 1e-12
    assert metrics["energy_balance_error"] < 1e-11

    sums = {(s.ay, s.ax): s for s in core.summarize_by_assembly(sess.state, sess.fuel_state)}
    assert sums[(0, 0)].assembly_type == "default"
    assert sums[(0, 1)].assembly_type == "anomalo"
    assert sums[(0, 0)].has_axial_blockage is False
    assert sums[(0, 1)].has_axial_blockage is True
    # Elemento anômalo recebe menos vazão e aquece mais no pico local do subcanal comprimido/bloqueado
    assert sums[(0, 1)].mass_flow_in_kg_s < sums[(0, 0)].mass_flow_in_kg_s
    assert sums[(0, 1)].t_out_max_k > sums[(0, 0)].t_out_max_k

    # Verifica que o pino dilatado (1, 1) teve r_clad_outer expandido para 5.30 mm na condução 1D
    _, _, r_co_arr, _ = core.resolve_rod_fuel_arrays(fuel_spec)
    assert float(np.max(r_co_arr)) == pytest.approx(5.30e-3, rel=1e-12)

    # Exportação VTK inclui campo `assembly_type_id`
    vtu_path = export_core_vtu(tmp_path / "het_core.vtu", core, sess.state, binary=False)
    vtu_txt = vtu_path.read_text(encoding="utf-8")
    assert 'Name="assembly_type_id"' in vtu_txt


def test_heterogeneous_nonconforming_lattice_4x4_next_to_5x5() -> None:
    """Valida interface não-conforme 1-para-N entre elemento 4×4 e elemento 5×5 no mesmo assembly_pitch."""
    fluid = build_analytic_pwr_table()
    assy_4 = PWRAssembly(
        n_rods=4,
        pitch=15.5e-3,
        rod_diameter=11.0e-3,
        height=2.0,
        n_z=8,
        boundary_condition="symmetry",
    )
    assy_5 = PWRAssembly(
        n_rods=5,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=2.0,
        n_z=8,
        boundary_condition="symmetry",
    )
    spec_5 = CoreAssemblyTypeSpec.create("lattice_5x5", assy_5)

    core = ReactorCoreBuilder(
        assembly=assy_4,
        core_mask=[[1, 1]],
        assembly_pitch=64.0e-3,
        symmetry="full",
        boundary_mode="shared",
        default_fidelity="pin_by_pin",
        assembly_types={"lattice_5x5": spec_5},
        assembly_type_map={(0, 1): "lattice_5x5"},
    ).build()

    # 25 canais no 4x4 + 36 canais no 5x5 = 61 canais (sem fusão de faces incompatíveis)
    assert core.geometry.n_ch == 25 + 36
    # Confirma existência de gaps laterais cruzando a interface entre os 2 elementos
    g_cross = [
        g
        for g in range(core.geometry.n_gap)
        if core.channel_assembly_idx[core.geometry.gap_from[g]]
        != core.channel_assembly_idx[core.geometry.gap_to[g]]
    ]
    assert len(g_cross) >= 5

    cfg = SolverConfig(
        two_phase=False,
        inlet_bc_mode="uniform_pressure",
        linear_solver="direct",
        max_outer_iter=120,
        tol_pressure=1e-7,
        tol_enthalpy=1e-7,
    )
    sess = SubchannelSession.from_core(core, fluid, config=cfg)
    q_ch, q_rod = core.build_core_power(1.2e6, radial_profile="uniform", axial_profile="sine")
    m_in, h_in, p_out = core.build_inlet_conditions(6.0, 563.15, 15.5e6, fluid)
    sess.set_core_power(q_ch, q_rod_physical=q_rod)
    sess.set_inlet_bc(m_in, h_in, p_out)
    metrics = sess.solve()

    assert metrics["mass_balance_error"] < 1e-12
    assert metrics["energy_balance_error"] < 1e-11


def test_heterogeneous_yaml_round_trip_banana_and_official_example(tmp_path: Path) -> None:
    """Valida preset/exemplo YAML heterogêneo end-to-end, round-trip YAML e diagnósticos 'banana'."""
    # 1. Execução end-to-end do exemplo oficial `examples/full_core/core_heterogeneous_mixed.yaml`
    ex_path = REPO_ROOT / "examples" / "full_core" / "core_heterogeneous_mixed.yaml"
    res = run_input_file(ex_path, output_dir=tmp_path / "het_ex_out")
    assert res.core_model is not None
    assert res.core_model.is_heterogeneous
    assert res.core_model.n_assemblies == 9
    assert set(res.core_model.assembly_type_names) == {
        "default",
        "lta_fino_ifm",
        "anomalo_deformado",
    }
    assert res.report.converged
    assert res.report.mass_balance_error < 1e-12
    assert res.report.energy_balance_error < 1e-11
    assert res.report.all_constraints_satisfied

    # Verifica metadados de tipo no CSV e no JSON
    with res.exported_files["assemblies_csv"].open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 9
    types_in_csv = {r["assembly_type"] for r in rows}
    assert types_in_csv == {"default", "lta_fino_ifm", "anomalo_deformado"}
    anom_row = next(r for r in rows if r["assembly_type"] == "anomalo_deformado")
    assert anom_row["has_axial_blockage"] == "True"

    summary_payload = json.loads(res.exported_files["summary_json"].read_text(encoding="utf-8"))
    assert summary_payload["core_heterogeneity"]["is_heterogeneous"] is True
    assert summary_payload["core_heterogeneity"]["assembly_type_counts"] == {
        "default": 4,
        "lta_fino_ifm": 4,
        "anomalo_deformado": 1,
    }

    # 2. Round-trip YAML preserva todos os tipos, swelling, bowing, bloqueios axiais e overrides
    preset_sim = load_input(get_preset_path("full_core/core_heterogeneous_mixed"))
    rt_path = tmp_path / "het_roundtrip.yaml"
    preset_sim.to_yaml(rt_path)
    reloaded = load_input(rt_path)
    assert reloaded.core is not None and preset_sim.core is not None
    assert {t.name for t in reloaded.core.assembly_types} == {"lta_fino_ifm", "anomalo_deformado"}
    assert reloaded.core.assembly_type_map == preset_sim.core.assembly_type_map
    anom_rt = next(t for t in reloaded.core.assembly_types if t.name == "anomalo_deformado")
    assert len(anom_rt.rod_diameter_overrides) == 2
    assert len(anom_rt.rod_bowing_offsets) == 2
    assert len(anom_rt.local_blockages) == 1

    # 3. Diagnósticos "banana" em `assembly_types`, typo em nome de tipo e colisão por bowing
    with pytest.raises(InputValidationError) as exc_b:
        SimulationInput.from_yaml(
            """
geometry:
  type: core
  preset: minicore
  n_assemblies_side: 2
  assembly_types: banana
operating:
  pressure_out: 15.5 MPa
  t_inlet: 290 C
  total_power: 30 MW
  total_mass_flow: 160 kg/s
"""
        )
    assert "Ops! Isso não está certo em `geometry.assembly_types`" in str(exc_b.value)
    assert "rod_bowing_offsets" in str(exc_b.value)

    with pytest.raises(InputValidationError) as exc_typo:
        SimulationInput.from_yaml(
            """
preset: core_heterogeneous_mixed
geometry:
  assembly_type_overrides:
    "0,0": lta_fino_ifx
"""
        )
    tmsg = str(exc_typo.value)
    assert "Ops! Isso não está certo" in tmsg
    assert "Você quis dizer `lta_fino_ifm`?" in tmsg

    with pytest.raises(InputValidationError) as exc_col:
        SimulationInput.from_yaml(
            """
geometry:
  type: core
  core_mask: ["X"]
  assembly:
    n_rods: 3
    pitch: 12.6 mm
    rod_diameter: 9.5 mm
    height: 2.0 m
    n_z: 8
    boundary_condition: symmetry
  assembly_types:
    colide:
      rod_bowing_offsets:
        "1,1": [4.0 mm, 0.0 mm]
  assembly_type_overrides:
    "0,0": colide
operating:
  pressure_out: 15.5 MPa
  t_inlet: 290 C
  total_power: 1 MW
  total_mass_flow: 6 kg/s
"""
        )
    assert "Colisão física entre pinos" in str(exc_col.value)
