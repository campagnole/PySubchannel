from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from pysubchannel.backends.base import SolverConfig
from pysubchannel.backends.numba_cpu import NumbaCPUBackend
from pysubchannel.core.builders import (
    PWRAssembly,
    build_pwr_square_bundle,
    map_rod_power_to_subchannels,
)
from pysubchannel.core.core_map import CoreAssemblyTypeSpec, ReactorCoreBuilder
from pysubchannel.core.database import (
    AssemblyDatabase,
    MaterialDatabase,
    SpacerGridDatabase,
)
from pysubchannel.core.fuel import (
    FuelRodSpec,
    evaluate_material_conductivity_kernel,
    solve_bundle_fuel_rods,
    solve_core_fuel_rods,
)
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.core.state import SubchannelState
from pysubchannel.io.cli import main as cli_main
from pysubchannel.io.input_file import SimulationInput
from pysubchannel.io.runner import run_simulation_input


def test_default_yaml_databases_completeness_and_citations() -> None:
    """Valida integridade dos bancos YAML de materiais, grades e elementos combustíveis."""
    mdb = MaterialDatabase.default()
    for key in ("uo2_95td", "uo2_100td", "mox_95td", "u3si2", "zircaloy_4", "zirlo", "m5", "fecral", "ss316"):
        mat = mdb.get(key)
        assert mat.citation, f"Material '{key}' deve possuir referência bibliográfica."
        assert mat.conductivity(600.0) > 0.0
        assert mat.conductivity(1200.0) > 0.0

    # Dilatação linear de referência de Santos (2012, Eq. 3.15, p. 66)
    assert math.isclose(mdb.get("zircaloy_4").linear_expansion_factor(100.0), 1.0 + 5.6e-4, rel_tol=1e-14)
    assert math.isclose(mdb.get("acrylic_pmma").alpha_linear, 7.0e-5, rel_tol=1e-14)

    gdb = SpacerGridDatabase.default()
    # Tabela A.1 exata (Santos, 2012, p. 179)
    assert gdb.drag_coeff("strap", "straight") == 0.90
    assert gdb.drag_coeff("strap", "rounded") == 0.45
    assert gdb.drag_coeff("spring", "horizontal") == 0.45
    assert gdb.drag_coeff("spring", "vertical") == 1.20
    assert gdb.drag_coeff("dimple", "horizontal") == 0.45
    assert gdb.drag_coeff("dimple", "oval") == 0.76
    assert gdb.drag_coeff("weld", "upstream") == 1.17
    assert gdb.drag_coeff("weld", "downstream") == 0.42
    assert gdb.drag_coeff("mixing_vane", "as_chun_oh_1998") == 1.17
    assert gdb.drag_coeff("mixing_vane", "as_in_2002_22deg") == 0.72
    assert "karoutas_1995_as" in gdb.list_templates()
    assert "santos_2012_cdtn_asc" in gdb.list_templates()

    adb = AssemblyDatabase.default()
    w17 = adb.get("westinghouse_17x17")
    assert w17.n_rods == 17 and len(w17.guide_tube_positions) == 25
    cdtn = adb.get("santos_2012_cdtn_5x5")
    assert cdtn.n_rods == 5 and math.isclose(cdtn.pitch, 12.32e-3, rel_tol=1e-12)
    assert math.isclose(cdtn.rod_diameter, 9.20e-3, rel_tol=1e-12)
    assert "16ngf" not in cdtn.description.lower()
    assert "16ngf" not in gdb.get_template("santos_2012_cdtn_asc").description.lower()

    # Conferência exata Angra 1 (16STD / 16NGF) e Angra 2 (Boone et al. 2004; Faria & Sadde 2011 Tab. 1)
    uo2_inb = mdb.get("uo2_inb")
    assert math.isclose(uo2_inb.density_ref, 10550.0, rel_tol=1e-12)
    rp_a1std = mdb.get_fuel_rod_preset("westinghouse_16x16_std")
    assert math.isclose(rp_a1std.r_fuel, 4.096e-3, rel_tol=1e-12)
    assert math.isclose(rp_a1std.r_clad_inner, 4.178e-3, rel_tol=1e-12)
    assert math.isclose(rp_a1std.r_clad_outer, 4.750e-3, rel_tol=1e-12)
    assert rp_a1std.clad_material == "zircaloy_4"

    rp_a1ngf = mdb.get_fuel_rod_preset("westinghouse_16x16_ngf")
    assert math.isclose(rp_a1ngf.r_fuel, 3.922e-3, rel_tol=1e-12)
    assert math.isclose(rp_a1ngf.r_clad_inner, 4.001e-3, rel_tol=1e-12)
    assert math.isclose(rp_a1ngf.r_clad_outer, 4.572e-3, rel_tol=1e-12)
    assert rp_a1ngf.clad_material == "zirlo"

    rp_a2 = mdb.get_fuel_rod_preset("kwu_16x16")
    assert math.isclose(rp_a2.r_fuel, 4.555e-3, rel_tol=1e-12)
    assert math.isclose(rp_a2.r_clad_inner, 4.650e-3, rel_tol=1e-12)
    assert math.isclose(rp_a2.r_clad_outer, 5.375e-3, rel_tol=1e-12)

    a1_std = adb.get("westinghouse_16x16")
    assert math.isclose(a1_std.pitch, 12.32e-3, rel_tol=1e-12)
    assert math.isclose(a1_std.rod_diameter, 9.500e-3, rel_tol=1e-12)
    assert math.isclose(a1_std.height, 3.6576, rel_tol=1e-12)
    assert a1_std.fuel_rod_preset == "westinghouse_16x16_std"

    a1_ngf = adb.get("westinghouse_16x16_ngf")
    assert math.isclose(a1_ngf.pitch, 12.32e-3, rel_tol=1e-12)
    assert math.isclose(a1_ngf.rod_diameter, 9.144e-3, rel_tol=1e-12)
    assert math.isclose(a1_ngf.height, 3.6576, rel_tol=1e-12)
    assert a1_ngf.fuel_rod_preset == "westinghouse_16x16_ngf"
    assert len(a1_ngf.guide_tube_positions) == 21


def test_njit_conductivity_kernel_matches_fink_matpro_and_tabulated() -> None:
    """Verifica equivalência bit-a-bit entre kernel `@njit`, banco Python e fórmulas Fink/MATPRO."""
    mdb = MaterialDatabase.default()
    specs = (
        mdb.get("uo2_95td").thermal_conductivity,
        mdb.get("zircaloy_4").thermal_conductivity,
        mdb.get("fecral").thermal_conductivity,
        mdb.get("housing_steel").thermal_conductivity,
    )
    bank = mdb.compile_specs(specs)

    for temp_k in (250.0, 300.0, 600.0, 950.0, 1400.0, 2200.0, 3500.0):
        # 1. UO2 95% TD (Fink 2000 + Maxwell-Eucken)
        k_njit = evaluate_material_conductivity_kernel(
            temp_k, 0, bank.law_codes, bank.params, bank.tab_starts, bank.tab_lens, bank.tab_t, bank.tab_k
        )
        t_c = max(300.0, min(temp_k, 3100.0))
        tau = t_c * 1.0e-3
        k_ref = (
            100.0 / (7.5408 + 17.692 * tau + 3.6142 * tau * tau)
            + (6400.0 / (tau ** 2.5)) * math.exp(-16.35 / tau)
        ) * (1.0 - 0.05) / (1.0 + 0.5 * 0.05)
        assert math.isclose(k_njit, k_ref, rel_tol=1e-14)
        assert math.isclose(k_njit, specs[0].evaluate(temp_k), rel_tol=1e-14)

        # 2. Zircaloy-4 (MATPRO polinomial)
        kz_njit = evaluate_material_conductivity_kernel(
            temp_k, 1, bank.law_codes, bank.params, bank.tab_starts, bank.tab_lens, bank.tab_t, bank.tab_k
        )
        tz = max(300.0, min(temp_k, 1800.0))
        kz_ref = 7.51 + 2.09e-2 * tz - 1.45e-5 * tz * tz + 7.67e-9 * tz * tz * tz
        assert math.isclose(kz_njit, kz_ref, rel_tol=1e-14)

        # 3. FeCrAl (tabulado) e Aço (constante)
        kf_njit = evaluate_material_conductivity_kernel(
            temp_k, 2, bank.law_codes, bank.params, bank.tab_starts, bank.tab_lens, bank.tab_t, bank.tab_k
        )
        assert math.isclose(kf_njit, specs[2].evaluate(temp_k), rel_tol=1e-14)
        ks_njit = evaluate_material_conductivity_kernel(
            temp_k, 3, bank.law_codes, bank.params, bank.tab_starts, bank.tab_lens, bank.tab_t, bank.tab_k
        )
        assert math.isclose(ks_njit, 50.0, rel_tol=1e-14)


def test_alternative_materials_porosity_and_custom_yaml_override(tmp_path: Path) -> None:
    """Valida materiais ATF/MOX, porosidade customizada e override por arquivo YAML do usuário."""
    geom = build_pwr_square_bundle(n_rods=2, pitch=12.6e-3, rod_diameter=9.5e-3, height=1.2, n_z=6)
    fluid = build_analytic_pwr_table(constant_properties=False)
    state = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
    state.mass_flow[0, :] = 3500.0 * geom.area
    state.enthalpy[0, :] = 1.29e6
    state.pressure[-1, :] = 15.5e6
    q_rod = np.full((geom.n_z, 2, 2), 25.0e3, dtype=np.float64)
    state.linear_power[:, :] = map_rod_power_to_subchannels(2, q_rod)

    NumbaCPUBackend().solve_steady_state(
        geom, state, fluid, SolverConfig(max_outer_iter=120, tol_pressure=1e-8, tol_enthalpy=1e-8)
    )

    f_uo2 = solve_bundle_fuel_rods(
        geom, state, fluid, FuelRodSpec.from_preset("westinghouse_17x17"), q_rod, n_rods_side=2
    )
    f_mox = solve_bundle_fuel_rods(
        geom,
        state,
        fluid,
        FuelRodSpec(fuel_material="mox_95td", clad_material="zircaloy_4"),
        q_rod,
        n_rods_side=2,
    )
    f_atf = solve_bundle_fuel_rods(
        geom,
        state,
        fluid,
        FuelRodSpec(fuel_material="u3si2", clad_material="fecral"),
        q_rod,
        n_rods_side=2,
    )
    f_por = solve_bundle_fuel_rods(
        geom,
        state,
        fluid,
        FuelRodSpec(fuel_material="uo2_95td", fuel_porosity=0.10),
        q_rod,
        n_rods_side=2,
    )

    # U3Si2 (k alto) << UO2 95% TD < UO2 90% TD (maior porosidade) e MOX (k menor)
    assert float(np.max(f_atf.t_fuel_centerline)) < float(np.max(f_uo2.t_fuel_centerline)) - 250.0
    assert float(np.max(f_mox.t_fuel_centerline)) > float(np.max(f_uo2.t_fuel_centerline)) + 20.0
    assert float(np.max(f_por.t_fuel_centerline)) > float(np.max(f_uo2.t_fuel_centerline)) + 15.0

    # Banco YAML customizado adicionando um combustível experimental novo
    custom_yaml = tmp_path / "custom_materials.yaml"
    custom_yaml.write_text(
        "materials:\n"
        "  custom_un_atf:\n"
        "    category: fuel\n"
        "    display_name: 'UN Experimental'\n"
        "    citation: 'Teste unitario'\n"
        "    thermal_conductivity:\n"
        "      law: constant\n"
        "      t_min: 300.0\n"
        "      t_max: 2500.0\n"
        "      k: 22.0\n",
        encoding="utf-8",
    )
    f_custom = solve_bundle_fuel_rods(
        geom,
        state,
        fluid,
        FuelRodSpec(fuel_material="custom_un_atf", materials_db_path=str(custom_yaml)),
        q_rod,
        n_rods_side=2,
    )
    assert float(np.max(f_custom.t_fuel_centerline)) < float(np.max(f_atf.t_fuel_centerline))


def test_heterogeneous_core_mixed_materials_uo2_and_u3si2() -> None:
    """Valida núcleo heterogêneo 2x1 com materiais distintos (UO2/Zry-4 vs U3Si2/FeCrAl)."""
    base_assy = PWRAssembly(n_rods=2, pitch=12.6e-3, rod_diameter=9.5e-3, height=1.2, n_z=6)
    type_a = CoreAssemblyTypeSpec(
        name="uo2_std",
        assembly=base_assy,
        fuel_spec=FuelRodSpec(fuel_material="uo2_95td", clad_material="zircaloy_4"),
    )
    type_b = CoreAssemblyTypeSpec(
        name="atf_u3si2",
        assembly=base_assy,
        fuel_spec=FuelRodSpec(fuel_material="u3si2", clad_material="fecral"),
    )
    mask = np.ones((1, 2), dtype=np.bool_)
    builder = ReactorCoreBuilder(
        assembly=base_assy,
        core_mask=mask,
        name="mixed_mat_core",
        assembly_types={"uo2_std": type_a, "atf_u3si2": type_b},
        assembly_type_map={(0, 0): "uo2_std", (0, 1): "atf_u3si2"},
        assembly_fidelities={(0, 0): "pin_by_pin", (0, 1): "pin_by_pin"},
        default_fidelity="pin_by_pin",
    )
    core = builder.build()
    geom = core.geometry
    fluid = build_analytic_pwr_table(constant_properties=False)
    state = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
    state.mass_flow[0, :] = 3500.0 * geom.area
    state.enthalpy[0, :] = 1.29e6
    state.pressure[-1, :] = 15.5e6

    topo = core.rod_topology
    q_rod = np.full((geom.n_z, topo.n_rods), 24.0e3, dtype=np.float64)
    state.linear_power[:, :] = core.map_rod_power_to_subchannels(q_rod)

    NumbaCPUBackend().solve_steady_state(
        geom, state, fluid, SolverConfig(max_outer_iter=150, tol_pressure=1e-8, tol_enthalpy=1e-8)
    )

    default_spec = FuelRodSpec()
    rf, rci, rco, hgap = core.resolve_rod_fuel_arrays(default_spec)
    mat_bank, f_ids, c_ids = core.resolve_rod_material_arrays(default_spec)
    fstate = solve_core_fuel_rods(
        geom,
        state,
        fluid,
        default_spec,
        q_rod,
        topo.rod_ch_ptr,
        topo.rod_ch_indices,
        topo.rod_ch_weights,
        is_guide_tube=topo.rod_is_guide_tube,
        rod_multiplicity=topo.rod_power_scale,
        rod_r_fuel=rf,
        rod_r_clad_inner=rci,
        rod_r_clad_outer=rco,
        rod_h_gap=hgap,
        material_bank=mat_bank,
        rod_fuel_mat_id=f_ids,
        rod_clad_mat_id=c_ids,
        parallel=False,
    )

    rods_a = topo.rod_assembly_idx == 0
    rods_b = topo.rod_assembly_idx == 1
    assert np.all(f_ids[rods_a] != f_ids[rods_b])
    assert float(np.max(fstate.t_fuel_centerline[:, rods_a])) > (
        float(np.max(fstate.t_fuel_centerline[:, rods_b])) + 200.0
    )


def test_yaml_input_roundtrip_and_cli_db_commands(tmp_path: Path, capsys) -> None:
    """Valida entrada YAML com materiais/templates do banco, execução completa e `pysubchannel db`."""
    yaml_text = """
case:
  name: modular_db_smoke
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 1.0 m
  n_z: 10
operating:
  pressure_out: 15.5 MPa
  t_inlet: 290 C
  mass_flux: 3200 kg/(m^2*s)
  q_rod_avg: 18 kW/m
spacer_grids:
  items:
    - z_center: 0.50 m
      template: karoutas_1995_as
      loss_model: chun_oh_in
      mixing_decay_model: yang_chung_1996
fluid:
  source: analytic
fuel:
  enabled: true
  preset: westinghouse_17x17
  fuel_material: u3si2
  clad_material: fecral
solver:
  max_outer_iter: 120
  tol_pressure: 1e-7
  tol_enthalpy: 1e-7
"""
    yml = tmp_path / "case.yaml"
    yml.write_text(yaml_text, encoding="utf-8")

    sim = SimulationInput.from_file(yml)
    assert sim.fuel.fuel_material == "u3si2"
    assert sim.fuel.clad_material == "fecral"
    assert sim.spacer_grids.items[0].loss_model == "chun_oh_in"
    assert sim.spacer_grids.items[0].mixing_decay_model == "yang_chung_1996"

    # Round-trip to_dict -> from_dict
    sim2 = SimulationInput.from_dict(sim.to_dict())
    assert sim2.fuel.fuel_material == "u3si2"
    assert sim2.fuel.clad_material == "fecral"
    assert sim2.spacer_grids.items[0].loss_model == "chun_oh_in"

    res = run_simulation_input(sim, save_bundle=False)
    assert res.report.converged
    assert res.report.mass_balance_error < 1e-12
    assert res.report.energy_balance_error < 1e-11

    # CLI `db` subcommands
    for argv in (
        ["db"],
        ["db", "materials"],
        ["db", "materials", "uo2_95td"],
        ["db", "grids"],
        ["db", "grids", "karoutas_1995_as"],
        ["db", "assemblies"],
        ["db", "benchmarks"],
    ):
        rc = cli_main(argv)
        assert rc == 0
        captured = capsys.readouterr().out
        assert len(captured) > 20
