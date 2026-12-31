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
    """Validate completeness of the YAML material, grid, and fuel assembly databases."""
    mdb = MaterialDatabase.default()
    for key in ("uo2_95td", "uo2_100td", "mox_95td", "u3si2", "zircaloy_4", "zirlo", "m5", "fecral", "ss316"):
        mat = mdb.get(key)
        assert mat.citation, f"Material '{key}' must have a bibliographic citation."
        assert mat.conductivity(600.0) > 0.0
        assert mat.conductivity(1200.0) > 0.0

    # Reference linear thermal expansion for Zircaloy-4
    assert math.isclose(mdb.get("zircaloy_4").linear_expansion_factor(100.0), 1.0 + 5.6e-4, rel_tol=1e-14)

    gdb = SpacerGridDatabase.default()
    # Drag coefficients Cd (Chun & Oh, 1998; In et al., 2002)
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
    assert "vera_17x17_mid" in gdb.list_templates()
    assert "beavrs_17x17_mid" in gdb.list_templates()
    assert "santos_2012_cdtn_asc" not in gdb.list_templates()

    adb = AssemblyDatabase.default()
    assert set(adb.list_names()) == {"vera_17x17", "beavrs_17x17", "psbt_b5", "psbt_b7", "karoutas_1995_5x5"}
    vera = adb.get("vera_17x17")
    assert vera.n_rods == 17 and len(vera.guide_tube_positions) == 25
    assert math.isclose(vera.pitch, 12.60e-3, rel_tol=1e-12)
    assert math.isclose(vera.rod_diameter, 9.50e-3, rel_tol=1e-12)
    assert math.isclose(vera.guide_tube_diameter, 12.04e-3, rel_tol=1e-12)

    beavrs = adb.get("beavrs_17x17")
    assert beavrs.n_rods == 17 and len(beavrs.guide_tube_positions) == 25
    assert math.isclose(beavrs.pitch, 12.5984e-3, rel_tol=1e-12)
    assert math.isclose(beavrs.rod_diameter, 9.144e-3, rel_tol=1e-12)
    assert math.isclose(beavrs.guide_tube_diameter, 12.0396e-3, rel_tol=1e-12)

    karoutas = adb.get("karoutas_1995_5x5")
    assert karoutas.n_rods == 5 and math.isclose(karoutas.pitch, 12.70e-3, rel_tol=1e-12)
    assert math.isclose(karoutas.rod_diameter, 9.53e-3, rel_tol=1e-12)

    # Primary VERA and BEAVRS materials
    uo2_vera = mdb.get("uo2_vera")
    assert math.isclose(uo2_vera.density_ref, 10257.0, rel_tol=1e-12)
    uo2_beavrs = mdb.get("uo2_beavrs")
    assert math.isclose(uo2_beavrs.density_ref, 10297.0, rel_tol=1e-12)

    rp_vera = mdb.get_fuel_rod_preset("vera_17x17")
    assert math.isclose(rp_vera.r_fuel, 4.096e-3, rel_tol=1e-12)
    assert math.isclose(rp_vera.r_clad_inner, 4.180e-3, rel_tol=1e-12)
    assert math.isclose(rp_vera.r_clad_outer, 4.750e-3, rel_tol=1e-12)
    assert rp_vera.clad_material == "zircaloy_4"

    rp_beavrs = mdb.get_fuel_rod_preset("beavrs_17x17")
    assert math.isclose(rp_beavrs.r_fuel, 3.9218e-3, rel_tol=1e-12)
    assert math.isclose(rp_beavrs.r_clad_inner, 4.0005e-3, rel_tol=1e-12)
    assert math.isclose(rp_beavrs.r_clad_outer, 4.5720e-3, rel_tol=1e-12)
    assert rp_beavrs.clad_material == "zircaloy_4"

    # Removed entries must raise KeyError
    import pytest

    for removed_mat in ("uo2_inb", "housing_steel", "acrylic_pmma", "pvc"):
        with pytest.raises(KeyError):
            mdb.get(removed_mat)
    for removed_assy in ("westinghouse_17x17", "westinghouse_16x16", "westinghouse_16x16_ngf", "kwu_16x16", "santos_2012_cdtn_5x5"):
        with pytest.raises(KeyError):
            adb.get(removed_assy)
    for removed_grid in ("westinghouse_17x17", "kwu_16x16", "santos_2012_cdtn_5x5"):
        with pytest.raises(KeyError):
            gdb.get_bank(removed_grid)


def test_njit_conductivity_kernel_matches_fink_matpro_and_tabulated() -> None:
    """Verify bit-for-bit equivalence between `@njit` kernel, Python database, and Fink/MATPRO formulas."""
    mdb = MaterialDatabase.default()
    specs = (
        mdb.get("uo2_95td").thermal_conductivity,
        mdb.get("zircaloy_4").thermal_conductivity,
        mdb.get("fecral").thermal_conductivity,
        mdb.get("inconel_600").thermal_conductivity,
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

        # 2. Zircaloy-4 (MATPRO polynomial)
        kz_njit = evaluate_material_conductivity_kernel(
            temp_k, 1, bank.law_codes, bank.params, bank.tab_starts, bank.tab_lens, bank.tab_t, bank.tab_k
        )
        tz = max(300.0, min(temp_k, 1800.0))
        kz_ref = 7.51 + 2.09e-2 * tz - 1.45e-5 * tz * tz + 7.67e-9 * tz * tz * tz
        assert math.isclose(kz_njit, kz_ref, rel_tol=1e-14)

        # 3. FeCrAl (tabulated) and steel (constant)
        kf_njit = evaluate_material_conductivity_kernel(
            temp_k, 2, bank.law_codes, bank.params, bank.tab_starts, bank.tab_lens, bank.tab_t, bank.tab_k
        )
        assert math.isclose(kf_njit, specs[2].evaluate(temp_k), rel_tol=1e-14)
        ks_njit = evaluate_material_conductivity_kernel(
            temp_k, 3, bank.law_codes, bank.params, bank.tab_starts, bank.tab_lens, bank.tab_t, bank.tab_k
        )
        assert math.isclose(ks_njit, specs[3].evaluate(temp_k), rel_tol=1e-14)


def test_alternative_materials_porosity_and_custom_yaml_override(tmp_path: Path) -> None:
    """Validate ATF/MOX materials, custom porosity, and override via a user YAML file."""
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

    vera_spec = FuelRodSpec.from_preset("vera_17x17")
    assert math.isclose(vera_spec.r_fuel, 4.096e-3, rel_tol=1e-12)
    assert math.isclose(vera_spec.h_gap, 5678.3, rel_tol=1e-12)
    assert vera_spec.fuel_material == "uo2_vera"

    f_uo2 = solve_bundle_fuel_rods(
        geom,
        state,
        fluid,
        FuelRodSpec.from_preset("vera_17x17", fuel_material="uo2_95td", h_gap=10000.0),
        q_rod,
        n_rods_side=2,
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

    # U3Si2 (high k) << UO2 95% TD < UO2 90% TD (higher porosity) and MOX (lower k)
    assert float(np.max(f_atf.t_fuel_centerline)) < float(np.max(f_uo2.t_fuel_centerline)) - 250.0
    assert float(np.max(f_mox.t_fuel_centerline)) > float(np.max(f_uo2.t_fuel_centerline)) + 20.0
    assert float(np.max(f_por.t_fuel_centerline)) > float(np.max(f_uo2.t_fuel_centerline)) + 15.0

    # Custom YAML database adding a new experimental fuel
    custom_yaml = tmp_path / "custom_materials.yaml"
    custom_yaml.write_text(
        "materials:\n"
        "  custom_un_atf:\n"
        "    category: fuel\n"
        "    display_name: 'UN Experimental'\n"
        "    citation: 'Unit test'\n"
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
    """Validate heterogeneous 2x1 core with distinct materials (UO2/Zry-4 vs. U3Si2/FeCrAl)."""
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
    """Validate YAML input with database materials/templates, full run, and `pysubchannel db`."""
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
  preset: vera_17x17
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
        ["db", "kinetics"],
    ):
        rc = cli_main(argv)
        assert rc == 0
        captured = capsys.readouterr().out
        assert len(captured) > 20
