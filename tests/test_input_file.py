"""Comprehensive tests for the single-file YAML interface (v0.3.1), 'banana' feature, and CLI."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from pysubchannel import __version__
from pysubchannel.core.builders import (
    BEAVRS_17X17_GUIDE_TUBES,
    VERA_17X17_GUIDE_TUBES,
)
from pysubchannel.core.core_map import build_beavrs_core_mask
from pysubchannel.io import (
    InputValidationError,
    SimulationInput,
    describe_schema,
    generate_template,
    get_examples_root,
    get_preset_path,
    is_example_file,
    list_examples,
    list_templates,
    load_input,
    run_input_file,
    validate_input,
)
from pysubchannel.io.cli import main as cli_main
from pysubchannel.io.units import parse_quantity

REPO_ROOT = Path(__file__).resolve().parent.parent
OFFLINE_IAPWS_NPZ = REPO_ROOT / "validation" / "psbt" / "data" / "iapws_psbt_full.npz"


# ==================== 1. SI UNIT CONVERSION ====================


def test_unit_conversions_to_strict_si() -> None:
    """Validate pure SI numbers and deterministic conversion of human-readable units."""
    assert parse_quantity(15.5e6, "pressure") == (15.5e6, None)
    assert parse_quantity("15.5 MPa", "pressure")[0] == pytest.approx(15.5e6)
    assert parse_quantity("155 bar", "pressure")[0] == pytest.approx(15.5e6)
    assert parse_quantity("300 kPa", "pressure")[0] == pytest.approx(300.0e3)

    assert parse_quantity("12.6 mm", "length")[0] == pytest.approx(12.6e-3)
    assert parse_quantity("1.26 cm", "length")[0] == pytest.approx(12.6e-3)
    assert parse_quantity("1 in", "length")[0] == pytest.approx(0.0254)

    assert parse_quantity("296 C", "temperature")[0] == pytest.approx(569.15)
    assert parse_quantity("296 °C", "temperature")[0] == pytest.approx(569.15)
    assert parse_quantity("569.15 K", "temperature")[0] == pytest.approx(569.15)

    assert parse_quantity("24 kW/m", "linear_power")[0] == pytest.approx(24000.0)
    assert parse_quantity("3411 MW", "power")[0] == pytest.approx(3411.0e6)
    assert parse_quantity("3600 kg/h", "mass_flow")[0] == pytest.approx(1.0)
    assert parse_quantity("3.6 t/h", "mass_flow")[0] == pytest.approx(1.0)
    assert parse_quantity("10 kW/(m^2*K)", "htc")[0] == pytest.approx(10000.0)
    assert parse_quantity(f"{math.pi / 6.0} rad", "angle_deg")[0] == pytest.approx(30.0)

    # Safe rejections: boolean, incompatible unit, NaN/banana
    val_b, err_b = parse_quantity(True, "pressure")
    assert val_b is None and err_b is not None
    val_u, err_u = parse_quantity("15.5 mm", "pressure")
    assert val_u is None and err_u is not None and "incompatible" in err_u
    val_n, err_n = parse_quantity("banana", "pressure")
    assert val_n is None and err_n is not None


# ==================== 2. 'BANANA' FEATURE (OPENFOAM-STYLE) ====================


def test_banana_on_enum_lists_all_options_and_description() -> None:
    """Writing `banana` or `?` in choice fields lists all options with explanations."""
    yaml_text = """
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 2.0 m
  n_z: 8
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3200.0
  t_inlet: 296 C
  q_rod_avg: 20 kW/m
solver:
  void_model: banana
  chf_model: "?"
"""
    with pytest.raises(InputValidationError) as exc_info:
        SimulationInput.from_yaml(yaml_text, source_name="teste_banana.yaml")

    msg = str(exc_info.value)
    assert "Oops! That's not right" in msg
    assert "We expected something like this:" in msg
    assert "solver.void_model" in msg
    assert "solver.chf_model" in msg
    assert "chexal_lellouche" in msg
    assert "drift_flux" in msg
    assert "hem" in msg
    assert "epri" in msg
    assert "w3" in msg
    assert "What it is" in msg
    assert '["banana" mode]' in msg
    assert "(line " in msg
    assert len(exc_info.value.issues) == 2


def test_banana_on_numeric_and_bool_shows_type_unit_and_summary() -> None:
    """Writing `banana` in numeric/boolean fields shows expected type, unit, range, and description."""
    yaml_text = """
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 2.0 m
  n_z: banana
operating:
  pressure_out: banana
  mass_flux: 3200.0
  t_inlet: 296 C
  q_rod_avg: 20 kW/m
solver:
  two_phase: banana
"""
    with pytest.raises(InputValidationError) as exc_info:
        SimulationInput.from_yaml(yaml_text)

    msg = str(exc_info.value)
    assert "Oops! That's not right" in msg
    assert "Integer (int)" in msg
    assert "Real number (float)" in msg
    assert "MPa" in msg and "Pa (SI)" in msg
    assert "true or false" in msg
    assert "Static pressure" in msg
    assert len(exc_info.value.issues) == 3


def test_banana_on_section_and_root_lists_keys_and_minimal_snippet() -> None:
    """`banana` at the root or an entire section shows all accepted keys and the minimum required to run."""
    with pytest.raises(InputValidationError) as root_exc:
        SimulationInput.from_yaml("banana\n")
    root_msg = str(root_exc.value)
    assert "Oops! That's not right" in root_msg
    assert "geometry" in root_msg and "operating" in root_msg and "solver" in root_msg
    assert "Minimum required to run" in root_msg

    yaml_sec = """
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 2.0 m
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3200.0
  t_inlet: 296 C
  q_rod_avg: 20 kW/m
solver: banana
"""
    with pytest.raises(InputValidationError) as sec_exc:
        SimulationInput.from_yaml(yaml_sec)
    sec_msg = str(sec_exc.value)
    assert "Oops! That's not right at `solver`" in sec_msg
    assert "void_model" in sec_msg and "linear_solver" in sec_msg


def test_unknown_key_typo_suggests_closest_and_lists_valid_keys() -> None:
    """Key typos show a 'Did you mean ...?' suggestion and list valid keys."""
    yaml_text = """
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 2.0 m
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3200.0
  t_inlet: 296 C
  q_rod_avg: 20 kW/m
solver:
  void_modell: hem
"""
    with pytest.raises(InputValidationError) as exc_info:
        SimulationInput.from_yaml(yaml_text)

    msg = str(exc_info.value)
    assert "Oops! That's not right at `solver.void_modell`" in msg
    assert "Did you mean `void_model`" in msg
    assert "We expected something like this:" in msg


def test_missing_required_fields_collected_together_with_minimal_hint() -> None:
    """Missing minimal fields are reported together with a ready-to-run minimal snippet."""
    # Empty file
    with pytest.raises(InputValidationError) as empty_exc:
        SimulationInput.from_yaml("")
    assert "Minimum required to run" in str(empty_exc.value)

    # Bundle missing several required fields
    yaml_partial = """
geometry:
  type: bundle
  n_rods: 3
operating:
  pressure_out: 15.5 MPa
"""
    with pytest.raises(InputValidationError) as part_exc:
        SimulationInput.from_yaml(yaml_partial)
    msg = str(part_exc.value)
    assert "Oops! That's not right" in msg
    assert "geometry.pitch" in msg
    assert "geometry.rod_diameter" in msg
    assert "geometry.height" in msg
    assert "operating.t_inlet" in msg
    assert "operating.mass_flux" in msg
    assert "operating.q_rod_avg" in msg
    assert "Minimum required to run (`bundle` mode):" in msg

    # Core missing power and flow rate
    yaml_core_partial = """
geometry:
  type: core
  preset: beavrs_17x17
operating:
  pressure_out: 15.5 MPa
  t_inlet: 292 C
"""
    with pytest.raises(InputValidationError) as core_exc:
        SimulationInput.from_yaml(yaml_core_partial)
    cmsg = str(core_exc.value)
    assert "operating.total_power" in cmsg
    assert "operating.total_mass_flow" in cmsg
    assert "Minimum required to run (`core` mode):" in cmsg


def test_invalid_units_cross_field_physics_syntax_and_duplicate_keys() -> None:
    """Validate unit errors, cross-field physical constraints, saturation, YAML syntax, and duplicates."""
    # 1. Wrong unit + rod_diameter >= pitch + symmetry with wall_friction + invalid fuel radii
    yaml_bad_phys = """
geometry:
  type: bundle
  n_rods: 3
  pitch: 9.0 mm
  rod_diameter: 9.5 mm
  height: 3.66 m
  boundary_condition: symmetry
  include_wall_friction: true
operating:
  pressure_out: 15.5 mm
  mass_flux: 3200.0
  total_mass_flow: 5.0 kg/s
  t_inlet: 296 C
  q_rod_avg: 20 kW/m
fuel:
  enabled: true
  r_fuel: 4.5 mm
  r_clad_inner: 4.2 mm
  r_clad_outer: 4.75 mm
"""
    with pytest.raises(InputValidationError) as exc_phys:
        SimulationInput.from_yaml(yaml_bad_phys)
    pmsg = str(exc_phys.value)
    assert "rod_diameter" in pmsg
    assert "include_wall_friction" in pmsg
    assert "operating.pressure_out" in pmsg
    assert "operating.total_mass_flow" in pmsg
    assert "fuel.r_fuel" in pmsg

    # 2. T_inlet above saturation (detected in build())
    sim_hot_in = SimulationInput.from_yaml(
        """
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 1.5 m
  n_z: 6
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3000.0
  t_inlet: 350 C
  q_rod_avg: 15 kW/m
fluid:
  source: analytic
"""
    )
    with pytest.raises(InputValidationError) as exc_sat:
        sim_hot_in.build()
    assert "saturation" in str(exc_sat.value)

    # 3. YAML syntax error
    with pytest.raises(InputValidationError) as exc_syn:
        SimulationInput.from_yaml("geometry:\n  type: [bundle\n")
    assert "Oops! That's not right" in str(exc_syn.value)

    # 4. Duplicate YAML key
    with pytest.raises(InputValidationError) as exc_dup:
        SimulationInput.from_yaml(
            "geometry:\n  type: bundle\n  n_rods: 3\n  n_rods: 4\n"
        )
    assert "declared more than once" in str(exc_dup.value)


# ==================== 3. PHYSICAL VERIFICATION & CONSERVATION ====================


def test_input_file_1d_analytical_verification() -> None:
    """1D analytical case with constant properties via YAML: exact balance Δh = Q / m_dot."""
    yaml_text = """
case:
  name: analytical_1d_check
geometry:
  type: bundle
  n_rods: 1
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 2.0 m
  n_z: 10
  boundary_condition: symmetry
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3000.0
  t_inlet: 560 K
  q_rod_avg: 20 kW/m
  axial_profile: uniform
  radial_profile: uniform
fluid:
  source: analytic
  constant_properties: true
fuel:
  enabled: false
solver:
  two_phase: false
  gravity: 0.0
  max_outer_iter: 80
  tol_pressure: 1.0e-10
  tol_enthalpy: 1.0e-10
"""
    sim = SimulationInput.from_yaml(yaml_text)
    res = sim.run()
    state = res.session.state
    geom = res.session.geom

    assert res.report.converged
    assert res.report.mass_balance_error < 1e-12
    assert res.report.energy_balance_error < 1e-11
    # Perfect symmetry in 1x1 with 4 identical subchannels
    assert float(np.max(np.abs(state.cross_flow))) < 1e-12

    m_tot = float(np.sum(state.mass_flow[0, :]))
    q_tot = 20000.0 * 2.0  # 1 rod * 20 kW/m * 2 m = 40 kW
    dh_analytic = q_tot / m_tot
    dh_sim = float(np.mean(state.enthalpy[-1, :] - state.enthalpy[0, :]))
    assert abs(dh_sim - dh_analytic) / dh_analytic < 1e-12
    assert float(np.sum(state.linear_power * geom.dz[:, None])) == pytest.approx(q_tot, rel=1e-12)


def test_input_file_2x2_exact_symmetry_and_conservation() -> None:
    """Symmetric 2x2 bundle via YAML preserves perfect symmetry (max |w'| < 1e-12) and conservation."""
    yaml_text = """
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 3.0 m
  n_z: 12
  boundary_condition: symmetry
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3200.0
  t_inlet: 292 C
  q_rod_avg: 18 kW/m
  axial_profile: sine
  radial_profile: uniform
fluid:
  source: analytic
fuel:
  enabled: true
solver:
  two_phase: true
  void_model: chexal_lellouche
  tol_pressure: 1.0e-8
  tol_enthalpy: 1.0e-8
"""
    res = SimulationInput.from_yaml(yaml_text).run()
    assert res.report.converged
    assert res.report.mass_balance_error < 1e-12
    assert res.report.energy_balance_error < 1e-11
    assert float(np.max(np.abs(res.session.state.cross_flow))) < 1e-12


def test_input_file_bundle_with_units_spacer_grids_fuel_and_exports(tmp_path: Path) -> None:
    """Run a 3x3 bundle with readable units, explicit grids, 1D fuel rod, and all exports."""
    case_path = tmp_path / "pwr_3x3_full.yaml"
    case_path.write_text(
        """
case:
  name: pwr_3x3_test
  description: "Full single-file test with JSON, CSV, and VTK export"
geometry:
  type: bundle
  n_rods: 3
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 3.66 m
  n_z: 12
  boundary_condition: wall
spacer_grids:
  items:
    - z_bottom: 1.00 m
      strap_height: 40 mm
      grid_type: mv
      loss_model: rehme
      blockage_ratio: 0.24
      vane_pattern: checkerboard_swirl
      vane_angle_deg: 28 deg
      delta_beta_mv: 0.018
    - z_center: 2.40 m
      strap_height: 40 mm
      grid_type: mv
      loss_model: direct
      k_loss: 1.0
      vane_pattern: checkerboard_swirl
      vane_angle_deg: 26 deg
      delta_beta_mv: 0.015
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3200.0
  t_inlet: 296 C
  q_rod_avg: 24 kW/m
  axial_profile: sine
  radial_profile: uniform
  hot_rod_factor: 1.45
fluid:
  source: analytic
fuel:
  enabled: true
  h_gap: 10 kW/(m^2*K)
  n_fuel_rings: 8
  n_clad_rings: 2
solver:
  two_phase: true
  void_model: chexal_lellouche
  chf_model: epri
  max_outer_iter: 200
  tol_pressure: 1.0e-7
  tol_enthalpy: 1.0e-7
outputs:
  directory: out_files
  summary_json: true
  outlet_csv: true
  axial_csv: true
  vtk: true
  vtk_binary: true
  vtk_fuel_rods: true
""",
        encoding="utf-8",
    )

    res = run_input_file(case_path)
    assert res.report.converged
    assert res.report.mass_balance_error < 1e-12
    assert res.report.energy_balance_error < 1e-11
    assert res.session.fuel_state is not None
    assert res.report.max_t_fuel_centerline_k > res.report.max_t_clad_outer_k > 600.0

    # Verify all exported files (including MultiBlock .vtm, v0.5.3 bundle, resolved YAML & run log)
    assert set(res.exported_files.keys()) == {
        "summary_json",
        "outlet_csv",
        "axial_csv",
        "vtk_subchannels",
        "vtk_fuel_rods",
        "vtk_multiblock",
        "manifest",
        "input_snapshot",
        "checkpoint",
        "resolved_input",
        "run_log",
    }
    for p in res.exported_files.values():
        assert p.is_file()

    summary_data = json.loads(res.exported_files["summary_json"].read_text(encoding="utf-8"))
    assert summary_data["pysubchannel_version"] == __version__
    assert summary_data["case"]["name"] == "pwr_3x3_test"
    assert summary_data["performance"]["mass_balance_error"] < 1e-12

    with res.exported_files["outlet_csv"].open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 16  # (3 + 1)^2 subchannels

    assert "<VTKFile" in res.exported_files["vtk_subchannels"].read_text(encoding="utf-8")
    assert "<VTKFile" in res.exported_files["vtk_fuel_rods"].read_text(encoding="utf-8")
    assert "vtkMultiBlockDataSet" in res.exported_files["vtk_multiblock"].read_text(encoding="utf-8")
    assert res.exported_files["vtk_subchannels"].parent.name == "vtk"


def test_input_file_vera_17x17_preset_with_total_power_and_flow() -> None:
    """Validate VERA 17x17 preset using total_mass_flow and total_power."""
    yaml_text = """
geometry:
  type: bundle
  preset: vera_17x17
  n_z: 8
operating:
  pressure_out: 15.5 MPa
  total_mass_flow: 85.0 kg/s
  t_inlet: 292 C
  total_power: 17.5 MW
  axial_profile: sine
  radial_profile: cosine
  radial_peaking_factor: 1.25
fluid:
  source: analytic
fuel:
  enabled: true
  n_fuel_rings: 6
  n_clad_rings: 2
solver:
  two_phase: true
  max_outer_iter: 150
  tol_pressure: 1.0e-7
  tol_enthalpy: 1.0e-7
"""
    res = SimulationInput.from_yaml(yaml_text).run()
    assert res.report.converged
    assert res.session.geom.n_ch == 324
    assert res.report.mass_balance_error < 1e-12
    assert res.report.energy_balance_error < 1e-11
    assert res.report.total_power_w == pytest.approx(17.5e6, rel=1e-11)
    assert float(np.sum(res.session.state.mass_flow[0, :])) == pytest.approx(85.0, rel=1e-12)


def test_input_file_core_multiscale_beavrs_and_custom_ascii_mask(tmp_path: Path) -> None:
    """Validate 1/4 BEAVRS zooming core + nozzles/blockage/spider and custom core with ASCII mask."""
    # Part A: 1/4 BEAVRS zooming with blockage, spider, and VTK + CSV export
    beavrs_yaml = """
case:
  name: beavrs_test
geometry:
  type: core
  preset: beavrs_17x17
  n_z: 8
  symmetry: quarter
  default_fidelity: lumped_1ch
  zoom_assemblies:
    - [7, 8]
  boundary_mode: shared
  bypass:
    enabled: true
    flow_fraction: 0.05
  nozzles:
    lower:
      k_base: 1.8
      subchannel_blockage:
        "7,8,5,5": 0.50
    upper:
      k_base: 1.4
      spider:
        k_seated: 2.5
        blockage_seated: 0.25
        insertions:
          "9,9": 1.0
operating:
  pressure_out: 15.5 MPa
  t_inlet: 292.7 C
  total_power: 3411 MW
  total_mass_flow: 17400 kg/s
  is_full_core_power: true
  is_full_core_flow: true
  radial_profile: beavrs
  axial_profile: sine
fluid:
  source: analytic
fuel:
  enabled: true
  n_fuel_rings: 6
  n_clad_rings: 2
solver:
  two_phase: true
  void_model: drift_flux
  inlet_bc_mode: uniform_pressure
  linear_solver: pcg_2level
  max_outer_iter: 80
  tol_pressure: 1.0e-6
  tol_enthalpy: 1.0e-6
outputs:
  summary_json: true
  outlet_csv: true
  vtk: true
  vtk_binary: true
"""
    res_core = SimulationInput.from_yaml(beavrs_yaml).run(output_dir=tmp_path / "core_out")
    assert res_core.core_model is not None
    assert res_core.report.mass_balance_error < 1e-12
    assert res_core.report.energy_balance_error < 1e-11
    assert len(res_core.assembly_summaries) == 56
    assert res_core.exported_files["vtk_core"].is_file()
    assert res_core.exported_files["assemblies_csv"].is_file()
    assert res_core.exported_files["summary_json"].is_file()

    # Part B: custom cross-shaped core (5 assemblies) via ASCII core_mask
    custom_core_yaml = """
case:
  name: cross_5_core
geometry:
  type: core
  core_mask:
    - ".X."
    - "XXX"
    - ".X."
  symmetry: full
  default_fidelity: lumped_1ch
  assembly_fidelities:
    "1,1": lumped_4ch
  assembly:
    n_rods: 4
    pitch: 12.6 mm
    rod_diameter: 9.5 mm
    height: 2.0 m
    n_z: 6
    boundary_condition: symmetry
  bypass:
    enabled: false
operating:
  pressure_out: 15.5 MPa
  t_inlet: 290 C
  total_power: 12 MW
  total_mass_flow: 65 kg/s
  radial_profile: custom
  assembly_power_map:
    "0,1": 0.9
    "1,0": 0.9
    "1,1": 1.4
    "1,2": 0.9
    "2,1": 0.9
fluid:
  source: analytic
fuel:
  enabled: false
solver:
  two_phase: false
  inlet_bc_mode: uniform_pressure
"""
    res_custom = SimulationInput.from_yaml(custom_core_yaml).run()
    assert res_custom.core_model is not None
    assert res_custom.core_model.n_assemblies == 5
    assert res_custom.report.mass_balance_error < 1e-12
    assert res_custom.report.energy_balance_error < 1e-11


def test_input_file_psbt_s1_and_b5_benchmarks() -> None:
    """Validate execution of OECD/NEA PSBT S1 and B5 benchmarks via single-file YAML."""
    # S1 with automatic fill of official operating conditions from run_id
    s1_yaml = f"""
geometry:
  type: psbt
  benchmark: s1
  run_id: "1.2223"
  n_z: 24
fluid:
  source: file
  cache_path: "{OFFLINE_IAPWS_NPZ.as_posix()}"
solver:
  two_phase: true
  void_model: chexal_lellouche
  subcooled_boiling_model: bowring
"""
    res_s1 = SimulationInput.from_yaml(s1_yaml).run()
    assert res_s1.report.mass_balance_error < 1e-12
    assert res_s1.report.energy_balance_error < 1e-11
    assert res_s1.benchmark_comparison is not None
    assert res_s1.benchmark_comparison["run_id"] == "1.2223"
    assert abs(res_s1.benchmark_comparison["abs_error"]) < 0.08

    # B5 Run 5.1121
    b5_yaml = f"""
geometry:
  type: psbt
  benchmark: b5
  run_id: "5.1121"
  n_z: 24
fluid:
  source: file
  cache_path: "{OFFLINE_IAPWS_NPZ.as_posix()}"
fuel:
  enabled: false
solver:
  two_phase: true
  void_model: chexal_lellouche
  beta_mixing: 0.06
"""
    res_b5 = SimulationInput.from_yaml(b5_yaml).run()
    assert res_b5.session.geom.n_ch == 36
    assert res_b5.report.mass_balance_error < 1e-12
    assert res_b5.report.energy_balance_error < 1e-11
    assert res_b5.benchmark_comparison is not None
    assert res_b5.benchmark_comparison["run_id"] == "5.1121"
    assert abs(res_b5.benchmark_comparison["abs_error"]) < 0.08


# ==================== 4. OPENMC ROUND-TRIP, TEMPLATES & CLI ====================


def test_openmc_style_yaml_round_trip_and_all_file_backed_presets(tmp_path: Path) -> None:
    """All examples are readable thematic YAML files, with io/presets/ removed and exact round-trip."""
    assert not (REPO_ROOT / "src" / "pysubchannel" / "io" / "presets").exists()
    assert not (REPO_ROOT / "src" / "pysubchannel" / "io" / "presets.py").exists()
    assert get_examples_root().is_dir()

    examples = {e.id: e for e in list_examples() if e.kind == "simulation"}
    expected_examples = {
        "bundles/pwr_3x3",
        "bundles/vera_17x17",
        "bundles/beavrs_17x17",
        "grids_and_materials/chun_oh_grid_and_atf_materials",
        "full_core/core_beavrs_quarter_zooming",
        "full_core/core_minicore_3x3_zooming",
        "full_core/core_custom_reactor_7x7",
        "benchmarks_psbt/psbt_b5_51121",
        "benchmarks_psbt/psbt_s1_12223",
    }
    assert expected_examples <= set(examples.keys())

    # Each example YAML file exists on disk, runs directly, and round-trips cleanly
    for eid, info in examples.items():
        assert info.path.is_file(), f"Missing example file: {info.path}"
        assert is_example_file(info.path.read_text(encoding="utf-8"), None) is True
        sim = load_input(info.path)
        assert sim.mode == info.mode
        assert sim.case.is_example is True
        safe_name = eid.replace("/", "__")
        yaml_out = sim.to_yaml(tmp_path / f"{safe_name}_roundtrip.yaml")
        sim2 = load_input(tmp_path / f"{safe_name}_roundtrip.yaml")
        assert sim2.mode == sim.mode
        assert sim2.case.is_example is True
        assert sim2.operating.pressure_out == pytest.approx(sim.operating.pressure_out)
        assert sim2.operating.t_inlet == pytest.approx(sim.operating.t_inlet)
        assert yaml_out.strip()

    # Exact consistency between preset YAML files and canonical core constants
    vera = load_input(get_preset_path("vera_17x17"))
    assert vera.bundle is not None
    assert vera.bundle.n_rods == 17
    assert vera.bundle.pitch == pytest.approx(12.60e-3)
    assert vera.bundle.rod_diameter == pytest.approx(9.50e-3)
    assert vera.bundle.guide_tube_diameter == pytest.approx(12.04e-3)
    assert vera.bundle.guide_tube_positions == VERA_17X17_GUIDE_TUBES
    from pysubchannel.core.grids import get_standard_spacer_grid_bank

    assert vera.spacer_grids.preset == "vera_17x17"
    assert len(get_standard_spacer_grid_bank("vera_17x17", height=vera.bundle.height)) == 7

    # Disambiguation of `beavrs_17x17` as bundle vs core
    b_bundle = SimulationInput.from_yaml(
        """
geometry:
  type: bundle
  preset: beavrs_17x17
  n_z: 8
operating:
  pressure_out: 15.513 MPa
  total_mass_flow: 89.045 kg/s
  t_inlet: 566.48 K
  total_power: 17.6736 MW
fluid:
  source: analytic
"""
    )
    assert b_bundle.bundle is not None
    assert b_bundle.bundle.n_rods == 17
    assert b_bundle.bundle.pitch == pytest.approx(12.5984e-3)
    assert b_bundle.bundle.rod_diameter == pytest.approx(9.144e-3)
    assert b_bundle.bundle.guide_tube_diameter == pytest.approx(12.0396e-3)
    assert b_bundle.bundle.guide_tube_positions == BEAVRS_17X17_GUIDE_TUBES

    b_core = SimulationInput.from_yaml(
        """
geometry:
  type: core
  preset: beavrs_17x17
  symmetry: quarter
  n_z: 8
operating:
  pressure_out: 15.513 MPa
  total_mass_flow: 17185.6 kg/s
  t_inlet: 566.48 K
  total_power: 3411 MW
fluid:
  source: analytic
"""
    )
    assert b_core.core is not None
    assert np.array_equal(np.asarray(b_core.core.core_mask, dtype=np.bool_), build_beavrs_core_mask())
    assert b_core.core.assembly.guide_tube_positions == BEAVRS_17X17_GUIDE_TUBES
    assert b_core.core.assembly.rod_diameter == pytest.approx(9.144e-3)

    beavrs = load_input(get_preset_path("full_core/core_beavrs_quarter_zooming"))
    assert beavrs.core is not None
    assert np.array_equal(np.asarray(beavrs.core.core_mask, dtype=np.bool_), build_beavrs_core_mask())
    assert beavrs.core.assembly.guide_tube_positions == BEAVRS_17X17_GUIDE_TUBES
    assert beavrs.core.assembly_pitch == pytest.approx(215.0364e-3)

    # Removed presets must fail with InputValidationError
    for removed in ("westinghouse_17x17", "kwu_16x16", "westinghouse_16x16", "santos_2012_cdtn_5x5"):
        with pytest.raises(InputValidationError):
            SimulationInput.from_yaml(
                f"geometry:\n  type: bundle\n  preset: {removed}\n"
                "operating:\n  pressure_out: 15.5 MPa\n  mass_flux: 3200\n  t_inlet: 290 C\n  q_rod_avg: 18 kW/m\n"
            )
    with pytest.raises(InputValidationError):
        SimulationInput.from_yaml(
            "geometry:\n  type: core\n  preset: nuscale\n"
            "operating:\n  pressure_out: 12.76 MPa\n  total_mass_flow: 587 kg/s\n  t_inlet: 258 C\n  total_power: 160 MW\n"
        )

    # Canonical thematic IDs and stems resolve directly via real files
    for ref in (
        "bundles/pwr_3x3",
        "vera_17x17",
        "bundles/beavrs_17x17",
        "grids_and_materials/chun_oh_grid_and_atf_materials",
        "full_core/core_beavrs_quarter_zooming",
        "full_core/core_minicore_3x3_zooming",
        "full_core/core_heterogeneous_mixed",
        "full_core/core_custom_reactor_7x7",
        "benchmarks_psbt/psbt_b5_51121",
        "benchmarks_psbt/psbt_s1_12223",
    ):
        sim_al = SimulationInput.from_template(ref)
        assert sim_al.mode in ("bundle", "core", "psbt")

    # Banana in the template/preset selector lists all preset files
    with pytest.raises(InputValidationError) as exc_tpl:
        generate_template("banana")
    tmsg = str(exc_tpl.value)
    assert "Oops! That's not right" in tmsg
    for pname in list_templates():
        assert pname in tmsg
        assert ".yaml" in tmsg


def test_top_level_preset_inheritance_user_file_and_banana(tmp_path: Path) -> None:
    """Validate `preset:` inheritance from official preset, user YAML file, and banana mode."""
    # 1. Inherits `vera_17x17` and swaps q_rod_avg/mass_flux for total_power/total_mass_flow
    sim_inh = SimulationInput.from_yaml(
        """
preset: vera_17x17
geometry:
  n_z: 8
operating:
  total_power: 17.5 MW
  total_mass_flow: 85.0 kg/s
fluid:
  source: analytic
"""
    )
    assert sim_inh.bundle is not None
    assert sim_inh.bundle.n_rods == 17
    assert sim_inh.bundle.n_z == 8
    assert sim_inh.bundle.guide_tube_positions == VERA_17X17_GUIDE_TUBES
    assert sim_inh.operating.total_power == pytest.approx(17.5e6)
    assert sim_inh.operating.q_rod_avg is None
    assert sim_inh.operating.total_mass_flow == pytest.approx(85.0)
    assert sim_inh.operating.mass_flux is None

    # 2. Inheritance from a user-created YAML file
    base_file = tmp_path / "meu_elemento_base.yaml"
    base_file.write_text(
        """
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 2.0 m
  n_z: 8
  boundary_condition: symmetry
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3000.0
  t_inlet: 290 C
  q_rod_avg: 18 kW/m
fluid:
  source: analytic
""",
        encoding="utf-8",
    )
    child_file = tmp_path / "variacao_potencia.yaml"
    child_file.write_text(
        """
preset: ./meu_elemento_base.yaml
case:
  name: variacao_22kw
operating:
  q_rod_avg: 22 kW/m
""",
        encoding="utf-8",
    )
    sim_child = load_input(child_file)
    assert sim_child.bundle is not None and sim_child.bundle.n_rods == 2
    assert sim_child.operating.q_rod_avg == pytest.approx(22000.0)
    assert sim_child.operating.pressure_out == pytest.approx(15.5e6)

    # 3. `preset: banana` at top level lists readable examples in `examples/`
    with pytest.raises(InputValidationError) as exc_b:
        SimulationInput.from_yaml("preset: banana\n")
    bmsg = str(exc_b.value)
    assert "Oops! That's not right at `preset`" in bmsg
    assert "vera_17x17" in bmsg
    assert "core_custom_reactor" in bmsg
    assert "examples/" in bmsg

    # 4. Circular reference between preset files is blocked with a clear diagnostic
    cyc_a = tmp_path / "cyc_a.yaml"
    cyc_b = tmp_path / "cyc_b.yaml"
    cyc_a.write_text("preset: ./cyc_b.yaml\n", encoding="utf-8")
    cyc_b.write_text("preset: ./cyc_a.yaml\n", encoding="utf-8")
    with pytest.raises(InputValidationError) as exc_cyc:
        load_input(cyc_a)
    assert "circular" in str(exc_cyc.value).lower()


def test_cli_init_validate_run_schema_and_banana_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Test all `pysubchannel` CLI subcommands (including presets, direct shortcut, and banana)."""
    out_yaml = tmp_path / "caso_cli.yaml"

    # 0. examples (list all, inspect one, and banana)
    assert cli_main(["examples"]) == 0
    e_list = capsys.readouterr().out
    assert "vera_17x17" in e_list and "core_custom_reactor_7x7" in e_list
    assert cli_main(["examples", "bundles/vera_17x17"]) == 0
    p_show = capsys.readouterr().out
    assert "guide_tube_arrangement: vera_17x17" in p_show and "12.60 mm" in p_show
    assert cli_main(["examples", "banana"]) == 2
    assert "Oops! That's not right" in capsys.readouterr().err

    # 1. init (automatically strips is_example flag when saving to -o)
    assert cli_main(["init", "bundles/pwr_3x3", "-o", str(out_yaml)]) == 0
    assert out_yaml.is_file()
    assert not is_example_file(out_yaml.read_text(encoding="utf-8"), out_yaml)

    # Switch to analytic + small n_z for instant CLI execution
    text = out_yaml.read_text(encoding="utf-8")
    text = text.replace("source: auto", "source: analytic").replace("n_z: 24", "n_z: 8")
    out_yaml.write_text(text, encoding="utf-8")

    # 2. validate and validate --check-build
    assert cli_main(["validate", str(out_yaml)]) == 0
    assert "[OK]" in capsys.readouterr().out
    assert cli_main(["validate", "--check-build", str(out_yaml)]) == 0
    assert "mesh built successfully" in capsys.readouterr().out

    # 3. run via direct shortcut `pysubchannel <file.yaml>`
    run_out = tmp_path / "cli_results"
    assert cli_main([str(out_yaml), "-o", str(run_out)]) == 0
    stdout = capsys.readouterr().out
    assert "Simulation Summary" in stdout
    assert (run_out / "pwr_3x3_didatico_summary.json").is_file()

    # 4. schema / banana in terminal
    assert cli_main(["schema", "solver.void_model"]) == 0
    s_out = capsys.readouterr().out
    assert "chexal_lellouche" in s_out and "drift_flux" in s_out and "hem" in s_out

    assert "Oops! That's not right" in describe_schema("solver.nao_existe")

    # 5. File with 'banana' returns exit code 2 and friendly message on stderr
    bad_yaml = tmp_path / "bad_banana.yaml"
    bad_yaml.write_text("geometry:\n  type: banana\n", encoding="utf-8")
    assert cli_main(["validate", str(bad_yaml)]) == 2
    err_out = capsys.readouterr().err
    assert "Oops! That's not right" in err_out
    assert "We expected something like this:" in err_out
    assert "bundle" in err_out and "core" in err_out and "psbt" in err_out


def test_repo_example_input_files_and_custom_reactor_end_to_end(tmp_path: Path) -> None:
    """All examples in `examples/<theme>/*.yaml` validate, and custom reactor/PSBT execute."""
    examples_dir = REPO_ROOT / "examples"
    sim_entries = [e for e in list_examples() if e.kind == "simulation"]
    assert len(sim_entries) >= 15

    for entry in sim_entries:
        assert is_example_file(entry.path.read_text(encoding="utf-8"), None) is True
        sim = validate_input(entry.path)
        assert sim.mode in ("bundle", "core", "psbt")

    # 1. Execute the 100% user-defined reactor end-to-end (no hidden presets)
    custom_path = examples_dir / "full_core" / "core_custom_reactor_7x7.yaml"
    res_custom = run_input_file(custom_path, output_dir=tmp_path / "custom_reactor_out")
    assert res_custom.core_model is not None
    assert res_custom.core_model.n_assemblies == 21
    fidelities = {s.fidelity for s in res_custom.core_model.assembly_slots}
    assert fidelities == {"lumped_1ch", "lumped_4ch", "pin_by_pin"}
    assert res_custom.report.converged
    assert res_custom.report.mass_balance_error < 1e-12
    assert res_custom.report.energy_balance_error < 1e-11
    assert res_custom.report.all_constraints_satisfied
    assert res_custom.report.min_dnbr > 1.30
    assert 0.0 < res_custom.report.max_void_fraction < 0.70
    byp_id = res_custom.core_model.bypass_channel_id
    assert byp_id is not None
    # Volumetric gamma heating in the bypass (P_h = 0) raises T_out without spurious wall boiling
    assert float(res_custom.session.state.temperature[-1, byp_id]) > (
        float(res_custom.session.state.temperature[0, byp_id]) + 5.0
    )
    assert float(res_custom.session.state.void_fraction[:, byp_id].max()) == 0.0
    assert float(res_custom.session.state.dnbr[:, byp_id].min()) > 1e6
    assert res_custom.session.fuel_state is not None
    assert res_custom.exported_files["summary_json"].is_file()
    assert res_custom.exported_files["assemblies_csv"].is_file()
    assert res_custom.exported_files["axial_csv"].is_file()

    # 3. Run the offline PSBT B5 example
    res_psbt = run_input_file(
        examples_dir / "benchmarks_psbt" / "psbt_b5_51121.yaml",
        output_dir=tmp_path / "psbt_out",
    )
    assert res_psbt.report.converged
    assert res_psbt.report.mass_balance_error < 1e-12
    assert res_psbt.report.energy_balance_error < 1e-11
    assert res_psbt.benchmark_comparison is not None


def test_chun_oh_grid_atf_preset_and_db_templates_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Validate `chun_oh_grid` preset, Karoutas AS + ATF (U3Si2/FeCrAl) example, and `materials_db`/`grids_db` templates."""
    from pysubchannel.core.database import MaterialDatabase, SpacerGridDatabase

    # 1. Runnable example with Chun & Oh / In model + Yang-Chung decay + ATF (U3Si2/FeCrAl)
    atf_example = REPO_ROOT / "examples" / "grids_and_materials" / "chun_oh_grid_and_atf_materials.yaml"
    assert atf_example.is_file()
    res_atf = run_input_file(atf_example, output_dir=tmp_path / "atf_out")
    assert res_atf.report.converged
    assert res_atf.report.mass_balance_error < 1e-12
    assert res_atf.report.energy_balance_error < 1e-11
    assert res_atf.session.fuel_state is not None
    assert res_atf.session.geom.grid_chun_oh_params.shape[0] == res_atf.session.geom.n_z
    assert float(np.max(res_atf.session.geom.grid_chun_oh_params[:, :, 0])) > 0.0

    # 2. Official example template
    sim_tpl = SimulationInput.from_template("grids_and_materials/chun_oh_grid_and_atf_materials")
    assert sim_tpl.mode == "bundle"
    assert sim_tpl.fuel.fuel_material == "u3si2"
    assert sim_tpl.fuel.clad_material == "fecral"
    assert len(sim_tpl.spacer_grids.items) == 3

    # 3. `pysubchannel init materials_db` and `pysubchannel init grids_db` generate usable valid databases
    mat_db_path = tmp_path / "meus_materiais.yaml"
    grid_db_path = tmp_path / "minhas_grades.yaml"
    assert cli_main(["init", "materials_db", "-o", str(mat_db_path)]) == 0
    assert cli_main(["init", "grids_db", "-o", str(grid_db_path)]) == 0
    _ = capsys.readouterr()
    assert mat_db_path.is_file() and grid_db_path.is_file()

    mdb = MaterialDatabase.load(mat_db_path)
    assert "meu_uo2_gd_95td" in mdb.list_names()
    assert "meu_un_atf" in mdb.list_names()
    assert "meu_revestimento_cr" in mdb.list_names()
    assert "minha_vareta_atf_17x17" in mdb.list_fuel_rod_presets()

    gdb = SpacerGridDatabase.load(grid_db_path)
    assert "minha_grade_aletada_asc" in gdb.list_templates()
    assert "meu_banco_5_grades" in gdb.list_banks()

    # 4. End-to-end run of a case consuming both generated database templates
    custom_case = tmp_path / "caso_bancos_custom.yaml"
    custom_case.write_text(
        f"""
case:
  name: teste_bancos_templates
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 1.5 m
  n_z: 10
  boundary_condition: symmetry
spacer_grids:
  grids_db: "{grid_db_path.as_posix()}"
  items:
    - z_center: 0.75 m
      template: minha_grade_aletada_asc
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3200.0
  t_inlet: 292 C
  q_rod_avg: 20 kW/m
fluid:
  source: analytic
fuel:
  enabled: true
  materials_db: "{mat_db_path.as_posix()}"
  fuel_material: meu_un_atf
  clad_material: meu_revestimento_cr
  n_fuel_rings: 6
  n_clad_rings: 2
solver:
  two_phase: true
  max_outer_iter: 120
  tol_pressure: 1.0e-7
  tol_enthalpy: 1.0e-7
""",
        encoding="utf-8",
    )
    res_cust = run_input_file(custom_case, output_dir=tmp_path / "cust_out")
    assert res_cust.report.converged
    assert res_cust.report.mass_balance_error < 1e-12
    assert res_cust.report.energy_balance_error < 1e-11
    assert res_cust.session.fuel_state is not None


def test_coupling_yaml_demo_roundtrip_and_banana(tmp_path: Path) -> None:
    """Validate multiphysics coupling YAML, round-trip, banana diagnostics, and CLI coupling."""
    from pysubchannel.io.cli import main as cli_main

    demo_path = (
        Path(__file__).resolve().parent.parent
        / "examples"
        / "multiphysics_coupling"
        / "multiphysics_coupling_demo.yaml"
    )
    sim = SimulationInput.from_file(demo_path)
    assert sim.coupling.mode != "none"

    rt_path = tmp_path / "coupling_rt.yaml"
    sim.to_yaml(rt_path)
    sim2 = SimulationInput.from_file(rt_path)
    assert sim2.coupling == sim.coupling

    # "banana" diagnostic on coupling fields:
    bad_yaml = """
case:
  name: bad_coupling
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 1.0 m
  n_z: 4
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3000.0
  t_inlet: 295 C
  q_rod_avg: 18 kW/m
coupling:
  mode: banana
  relaxation:
    scheme: banana
  precice:
    scenario: banana
"""
    with pytest.raises(InputValidationError) as exc_info:
        SimulationInput.from_yaml(bad_yaml)
    msg = str(exc_info.value)
    assert "coupling.mode" in msg
    assert "coupling.relaxation.scheme" in msg
    assert "coupling.precice.scenario" in msg

    # CLI coupling subcommands
    cli_main(["coupling", "status"])
    xml_out = tmp_path / "precice-config.xml"
    cli_main(
        [
            "coupling",
            "precice-config",
            "three_way_openfoam_subchannel_offbeat",
            "-o",
            str(xml_out),
        ]
    )
    assert xml_out.is_file()
    assert "precice-configuration" in xml_out.read_text(encoding="utf-8")

    fmu_out = tmp_path / "demo.fmu"
    cli_main(["coupling", "export-fmu", str(demo_path), "-o", str(fmu_out)])
    assert fmu_out.is_file()

    cli_main(["coupling", "fmi-manifest", "--inlet-bc", "temperature"])
    cli_main(["coupling", "gci-demo"])


def test_default_paraview_and_csv_outputs_on_cli_run(tmp_path: Path) -> None:
    """Without an `outputs:` block, CLI writes ParaView (.vtu/.vtm) + CSV/JSON by default; `--no-vtk` disables it."""
    case_yaml = tmp_path / "padrao_pv.yaml"
    case_yaml.write_text(
        """
case:
  name: padrao_pv
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 1.2 m
  n_z: 6
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3000.0
  t_inlet: 292 C
  q_rod_avg: 18 kW/m
fluid:
  source: analytic
fuel:
  enabled: true
solver:
  two_phase: false
""",
        encoding="utf-8",
    )
    wd = tmp_path / "wd_default"
    wd.mkdir()
    assert cli_main(["run", str(case_yaml), "--workdir", str(wd), "-q"]) == 0
    res_dir = wd / "padrao_pv_RES"
    for rel in (
        "manifest.json",
        "input_snapshot.yaml",
        "checkpoint.npz",
        "padrao_pv_summary.json",
        "padrao_pv_outlet.csv",
        "padrao_pv_axial_hot.csv",
        "vtk/padrao_pv_subchannels.vtu",
        "vtk/padrao_pv_fuel_rods.vtu",
        "vtk/padrao_pv_paraview.vtm",
    ):
        assert (res_dir / rel).is_file(), f"Missing default output: {rel}"

    vtm_txt = (res_dir / "vtk" / "padrao_pv_paraview.vtm").read_text(encoding="utf-8")
    assert "vtkMultiBlockDataSet" in vtm_txt
    assert "padrao_pv_subchannels.vtu" in vtm_txt
    assert "padrao_pv_fuel_rods.vtu" in vtm_txt

    wd_no_vtk = tmp_path / "wd_no_vtk"
    wd_no_vtk.mkdir()
    assert cli_main(["run", str(case_yaml), "--workdir", str(wd_no_vtk), "--no-vtk", "-q"]) == 0
    assert not (wd_no_vtk / "padrao_pv_RES" / "vtk").exists()
    assert (wd_no_vtk / "padrao_pv_RES" / "padrao_pv_outlet.csv").is_file()
