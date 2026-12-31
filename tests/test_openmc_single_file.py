"""Comprehensive tests for single-file OpenMC coupling, CLI, depletion, and XML patching."""

from __future__ import annotations

import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from pysubchannel.coupling.base import CouplingDependencyError
from pysubchannel.coupling.openmc.builder import compile_openmc_model_spec, prepare_openmc_case
from pysubchannel.coupling.openmc.cli import main as omc_cli_main
from pysubchannel.coupling.openmc.runner import (
    DockerOpenMCBundleDriver,
    NativeOpenMCBundleDriver,
    _patch_bundle_materials_xml,
    run_openmc_workflow,
)
from pysubchannel.io.cli import main as main_cli
from pysubchannel.io.input_file import OPENMC_BUNDLE_TEMPLATE_YAML, SimulationInput
from pysubchannel.io.runner import build_simulation
from pysubchannel.io.schema import InputValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
TC2A_YAML = REPO_ROOT / "examples" / "multiphysics_coupling" / "test_case_2a_5x5_openmc.yaml"
TC2B_YAML = REPO_ROOT / "examples" / "multiphysics_coupling" / "test_case_2b_vera_p6_openmc.yaml"


def _minimal_openmc_bundle_yaml(**overrides: str) -> str:
    extra_neut = overrides.get("extra_neut", "")
    sym = overrides.get("symmetry", "full")
    n_rods = overrides.get("n_rods", "5")
    batches = overrides.get("batches", "40")
    inactive = overrides.get("inactive", "10")
    extra_dep = overrides.get("depletion", "")
    run_imm = overrides.get("run_immediately", "false")
    backend = overrides.get("backend", "surrogate")
    return f"""
case:
  name: unit_omc_bundle
geometry:
  type: bundle
  n_rods: {n_rods}
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  wall_distance: 6.3 mm
  height: 1.5 m
  n_z: 6
  boundary_condition: symmetry
operating:
  pressure_out: 15.5 MPa
  t_inlet: 540 K
  mass_flux: 3500.0
  total_power: 1.2 MW
  axial_profile: sine
  radial_profile: uniform
fluid:
  source: analytic
fuel:
  enabled: true
  fuel_material: uo2_95td
  clad_material: zircaloy_4
solver:
  two_phase: false
  max_outer_iter: 120
neutronics:
  batches: {batches}
  inactive: {inactive}
  particles: 2000
  symmetry: {sym}
  {extra_neut}
  depletion:
    enabled: false
    {extra_dep}
coupling:
  mode: openmc
  openmc:
    backend: {backend}
    run_immediately: {run_imm}
    max_iterations: 12
    tol_keff_pcm: 50.0
    tol_power: 0.01
    tol_t_fuel_k: 2.0
"""


def test_schema_validation_and_banana_diagnostics() -> None:
    # 'banana' help at neutronics and depletion sections
    with pytest.raises(InputValidationError) as exc_n:
        SimulationInput.from_yaml(_minimal_openmc_bundle_yaml().replace("batches: 40", "batches: banana"))
    assert any(i.is_banana for i in exc_n.value.issues)

    with pytest.raises(InputValidationError) as exc_d:
        SimulationInput.from_yaml(
            _minimal_openmc_bundle_yaml().replace("depletion:\n    enabled: false", "depletion: banana")
        )
    assert any(i.is_banana for i in exc_d.value.issues)

    # inactive >= batches
    with pytest.raises(InputValidationError):
        SimulationInput.from_yaml(_minimal_openmc_bundle_yaml(batches="20", inactive="20"))

    # quarter symmetry with even n_rods
    with pytest.raises(InputValidationError):
        SimulationInput.from_yaml(_minimal_openmc_bundle_yaml(symmetry="quarter", n_rods="4"))

    # pin_enrichment_map shape mismatch
    with pytest.raises(InputValidationError):
        SimulationInput.from_yaml(
            _minimal_openmc_bundle_yaml(
                extra_neut="materials:\n    fuel:\n      enrichment_wt: 3.1\n      pin_enrichment_map: [[3.1, 3.1], [3.1, 3.1]]"
            )
        )

    # mismatched boron_ppm_schedule length
    bad_dep_yaml = """
case: {name: bad_bsched}
geometry: {type: bundle, n_rods: 3, pitch: 12.6 mm, rod_diameter: 9.5 mm, height: 1.0 m, n_z: 4}
operating: {pressure_out: 15.5 MPa, t_inlet: 540 K, mass_flux: 3000.0, total_power: 0.5 MW}
neutronics:
  batches: 20
  inactive: 5
  particles: 1000
  depletion:
    enabled: true
    timesteps: [5, 5]
    timestep_units: mwd/kg
    boron_ppm_schedule: [1000, 800, 600, 400]
"""
    with pytest.raises(InputValidationError):
        SimulationInput.from_yaml(bad_dep_yaml)

    # Case-insensitive timestep_units accepted and canonicalized to MWd/kg
    ok_dep_yaml = bad_dep_yaml.replace("[1000, 800, 600, 400]", "[1000, 800, 600]")
    sim_ok = SimulationInput.from_yaml(ok_dep_yaml)
    assert sim_ok.neutronics is not None
    assert sim_ok.neutronics.depletion.timestep_units == "MWd/kg"


def test_zero_geometry_mismatch_tc2a_and_tc2b_vera_p6() -> None:
    sim2a = SimulationInput.from_file(TC2A_YAML)
    built2a = build_simulation(sim2a)
    spec2a = compile_openmc_model_spec(sim2a, built2a)
    assert spec2a.n_rods == 5
    assert spec2a.quarter_symmetry is False
    assert spec2a.half_width_cm == pytest.approx(3.125, abs=1.0e-9)
    assert spec2a.n_axial == 30
    assert spec2a.fuel_flux_2g is True
    enr2a = np.asarray(spec2a.pin_enrichment_full)
    assert enr2a.shape == (5, 5)
    assert set(np.unique(enr2a)) == {2.0, 4.0}

    sim2b = SimulationInput.from_file(TC2B_YAML)
    built2b = build_simulation(sim2b)
    spec2b = compile_openmc_model_spec(sim2b, built2b)
    assert spec2b.n_rods == 17
    assert spec2b.quarter_symmetry is True
    assert spec2b.n_xy == 9
    assert spec2b.half_width_cm == pytest.approx(10.75, abs=1.0e-9)
    assert spec2b.n_axial == 49
    assert len(spec2b.guide_tube_positions) == 25
    assert len(spec2b.spacer_grids) >= 7
    # Ensure unit-string masses like "1.017 kg" parsed properly into non-zero grid sleeves
    assert all(0.0 < g.inner_half_width_cm < 0.5 * spec2b.pitch_cm for g in spec2b.spacer_grids)
    # Center pin volume is 1/4 of a full pellet slice
    vols = np.asarray(spec2b.fuel_volumes_cm3)
    assert vols.shape == (49, 9, 9)
    assert float(vols[0, 0, 0]) == 0.0  # central IT


def test_prepare_only_and_surrogate_coupled_isothermal_depletion(tmp_path: Path) -> None:
    # 1. Prepare-only with run_immediately=False
    sim_prep = SimulationInput.from_yaml(_minimal_openmc_bundle_yaml(run_immediately="false"))
    wf_prep = run_openmc_workflow(sim_prep, workdir=tmp_path)
    assert wf_prep.status == "prepared"
    omc_dir = wf_prep.prepared.openmc_dir
    assert (omc_dir / "openmc_case_spec.json").is_file()
    assert (omc_dir / "build_model.py").is_file()
    assert (omc_dir / "extract_statepoint.py").is_file()
    assert (wf_prep.prepared.result_dir / "openmc_prepare_manifest.json").is_file()
    # Verify build_model.py uses exact half_w in pin_mesh and non-distorted lat.lower_left
    bm_txt = (omc_dir / "build_model.py").read_text(encoding="utf-8")
    assert "-0.5 * n_rods * pitch" in bm_txt
    assert "half_w" in bm_txt

    # 2. Coupled 5x5 full steady-state with surrogate
    sim_coup = SimulationInput.from_yaml(_minimal_openmc_bundle_yaml(run_immediately="true"))
    wf_coup = run_openmc_workflow(sim_coup, workdir=tmp_path / "coupled_5x5")
    assert wf_coup.status == "completed"
    assert wf_coup.converged is True
    assert wf_coup.power_conservation_err < 1.0e-12
    assert wf_coup.mass_conservation_err < 1.0e-12
    assert wf_coup.energy_conservation_err < 1.0e-11
    res_dir = wf_coup.prepared.result_dir
    assert (res_dir / "coupling_summary.json").is_file()
    assert (res_dir / "coupling_history.csv").is_file()
    assert (res_dir / "coupled_fields_3d.npz").is_file()
    assert (res_dir / "checkpoint.npz").is_file()
    with np.load(res_dir / "coupled_fields_3d.npz") as zf:
        assert "pin_power_w" in zf
        assert "flux_thermal_n_m2_s" in zf
        assert "flux_fast_n_m2_s" in zf
        assert "fast_to_thermal_ratio" in zf

    # 3. Isothermal pre-check
    wf_iso = run_openmc_workflow(sim_coup, run_mode="isothermal", workdir=tmp_path / "iso")
    assert wf_iso.status == "completed"
    assert wf_iso.iterations == 1
    iso_sum = json.loads((wf_iso.prepared.result_dir / "coupling_summary.json").read_text(encoding="utf-8"))
    assert iso_sum["run_mode"] == "isothermal"
    assert iso_sum["k_eff"] is not None

    # 4. Depletion per_step with boron_ppm_schedule & burnup k(T, B) degradation
    dep_yaml = """
case:
  name: dep_per_step
geometry:
  type: bundle
  n_rods: 3
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 1.2 m
  n_z: 6
  boundary_condition: wall
operating:
  pressure_out: 15.5 MPa
  t_inlet: 540 K
  mass_flux: 3200.0
  total_power: 0.4 MW
  axial_profile: sine
fluid:
  source: analytic
fuel:
  enabled: true
  fuel_material: uo2_95td
  clad_material: zircaloy_4
solver:
  two_phase: false
  max_outer_iter: 120
neutronics:
  batches: 20
  inactive: 5
  particles: 1000
  symmetry: full
  depletion:
    enabled: true
    timesteps: [10.0, 20.0]
    timestep_units: MWd/kg
    th_coupling: per_step
    th_iterations_per_step: 8
    boron_ppm_schedule: [1200, 600, 100]
    burnup_k_degradation: true
coupling:
  mode: openmc
  openmc:
    backend: surrogate
    run_immediately: true
    max_iterations: 8
outputs:
  vtk: true
  vtk_binary: false
  vtk_fuel_rods: true
"""
    sim_dep = SimulationInput.from_yaml(dep_yaml)
    wf_dep = run_openmc_workflow(sim_dep, workdir=tmp_path / "dep_per")
    assert wf_dep.status == "completed"
    assert (wf_dep.prepared.openmc_dir / "step_depletion.py").is_file()
    bu_csv = wf_dep.prepared.result_dir / "burnup_history.csv"
    assert bu_csv.is_file()
    rows = list(csv.DictReader(bu_csv.read_text(encoding="utf-8").splitlines()))
    assert len(rows) == 3
    assert float(rows[-1]["max_t_fuel_cl_k"]) > float(rows[0]["max_t_fuel_cl_k"]) + 10.0
    assert float(rows[-1]["boron_ppm"]) == pytest.approx(100.0)
    with np.load(wf_dep.prepared.result_dir / "coupled_fields_3d.npz") as zf:
        assert "burnup_mwd_kghm" in zf
    rod_vtus = sorted(wf_dep.prepared.result_dir.rglob("*fuel_rods*.vtu"))
    assert len(rod_vtus) >= 1
    vtu_txt = rod_vtus[0].read_text(encoding="utf-8")
    for field_name in (
        "pin_power_w",
        "flux_thermal_n_m2_s",
        "flux_fast_n_m2_s",
        "fast_to_thermal_ratio",
        "burnup_mwd_kghm",
    ):
        assert f'Name="{field_name}"' in vtu_txt

    # 5. Depletion boc_fixed
    sim_boc = SimulationInput.from_yaml(dep_yaml.replace("th_coupling: per_step", "th_coupling: boc_fixed"))
    wf_boc = run_openmc_workflow(sim_boc, workdir=tmp_path / "dep_boc")
    assert wf_boc.status == "completed"
    assert (wf_boc.prepared.result_dir / "burnup_history.csv").is_file()
    assert len(wf_boc.burnup_history) == 3


def test_surrogate_quarter_symmetry_tc2b_vera_p6(tmp_path: Path) -> None:
    sim2b = SimulationInput.from_file(TC2B_YAML)
    wf = run_openmc_workflow(sim2b, run_immediately=True, backend="surrogate", workdir=tmp_path)
    assert wf.status == "completed"
    assert wf.power_conservation_err < 1.0e-12
    assert wf.mass_conservation_err < 1.0e-12
    assert wf.energy_conservation_err < 1.0e-11
    with np.load(wf.prepared.result_dir / "coupled_fields_3d.npz") as zf:
        p = zf["pin_power_w"]
    assert p.shape == (49, 17, 17)
    # Exact quarter symmetry in unfolded full 17x17 power distribution
    np.testing.assert_allclose(p, p[:, ::-1, :], rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(p, p[:, :, ::-1], rtol=1.0e-12, atol=1.0e-12)


def test_mocked_native_docker_xml_boron_patching_and_missing_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sim = SimulationInput.from_yaml(_minimal_openmc_bundle_yaml(backend="native", run_immediately="false"))
    prep = prepare_openmc_case(sim, workdir=tmp_path, backend_override="surrogate")
    omc_dir = prep.openmc_dir

    # Write minimal materials.xml + material_map.json
    mat_xml = omc_dir / "materials.xml"
    mat_xml.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<materials>
  <material id="1" temperature="600.0">
    <density value="10.4" units="g/cm3"/>
    <nuclide name="U235" wo="0.03"/>
  </material>
  <material id="2" temperature="540.0">
    <density value="0.78" units="g/cm3"/>
    <nuclide name="H1" wo="0.111"/>
    <nuclide name="O16" wo="0.888"/>
    <nuclide name="B10" wo="0.0002"/>
    <nuclide name="B11" wo="0.0008"/>
  </material>
  <material id="3" temperature="540.0"><density value="0.78" units="g/cm3"/><nuclide name="H1" wo="0.111"/><nuclide name="O16" wo="0.889"/></material>
  <material id="4" temperature="540.0"><density value="0.78" units="g/cm3"/><nuclide name="H1" wo="0.111"/><nuclide name="O16" wo="0.889"/></material>
</materials>""",
        encoding="utf-8",
    )
    mat_map = {
        "n_axial": 1,
        "n_xy": 1,
        "fuel_ids": [[[1]]],
        "cool_ids": [[[2]]],
        "bottom_reflector_id": 3,
        "top_reflector_id": 4,
    }
    (omc_dir / "material_map.json").write_text(json.dumps(mat_map), encoding="utf-8")

    # Patch temperature, density, and boron_ppm=500
    _patch_bundle_materials_xml(
        mat_xml,
        mat_map,
        t_fuel_eff_k=np.array([[[900.0]]]),
        t_cool_k=np.array([[[580.0]]]),
        rho_cool_kg_m3=np.array([[[710.0]]]),
        t_cool_inlet_k=560.0,
        rho_cool_inlet_kg_m3=750.0,
        t_cool_outlet_k=600.0,
        rho_cool_outlet_kg_m3=660.0,
        boron_ppm=500.0,
        b10_atom_fraction=0.20,
    )
    root = ET.parse(mat_xml).getroot()
    m1 = root.find("./material[@id='1']")
    m2 = root.find("./material[@id='2']")
    assert m1 is not None and float(m1.attrib["temperature"]) == pytest.approx(900.0)
    assert m2 is not None and float(m2.attrib["temperature"]) == pytest.approx(580.0)
    d2 = m2.find("density")
    assert d2 is not None and float(d2.attrib["value"]) == pytest.approx(0.71, rel=1.0e-6)
    b10 = m2.find("./nuclide[@name='B10']")
    b11 = m2.find("./nuclide[@name='B11']")
    assert b10 is not None and b11 is not None
    assert float(b10.attrib["wo"]) + float(b11.attrib["wo"]) == pytest.approx(500.0e-6, rel=1.0e-6)

    # Zero boron removes B10/B11
    _patch_bundle_materials_xml(
        mat_xml,
        mat_map,
        t_fuel_eff_k=np.array([[[900.0]]]),
        t_cool_k=np.array([[[580.0]]]),
        rho_cool_kg_m3=np.array([[[710.0]]]),
        t_cool_inlet_k=560.0,
        rho_cool_inlet_kg_m3=750.0,
        t_cool_outlet_k=600.0,
        rho_cool_outlet_kg_m3=660.0,
        boron_ppm=0.0,
    )
    m2_after = ET.parse(mat_xml).getroot().find("./material[@id='2']")
    assert m2_after is not None and m2_after.find("./nuclide[@name='B10']") is None

    # Mocked Docker command mounts
    captured_cmds: list[list[str]] = []

    def fake_runner(cmd: list[str], cwd: Path) -> int:
        captured_cmds.append(cmd)
        if "extract_statepoint.py" in cmd:
            (cwd / "extracted_meta.json").write_text(
                json.dumps({"k_eff": 1.05, "k_eff_std": 0.0002, "score_used": "heating-local"}), encoding="utf-8"
            )
            np.savez(
                cwd / "extracted_tallies.npz",
                pin_mean=np.ones((1, 1, 1)),
                pin_std=np.zeros((1, 1, 1)),
                z_edges_m=np.array([0.0, 1.5]),
            )
        return 0

    dk = DockerOpenMCBundleDriver(omc_dir, prep.spec, docker_image="openmc/openmc:test", runner_fn=fake_runner)
    dk.initialize()
    res_dk = dk.run_transport(1)
    assert res_dk.k_eff == pytest.approx(1.05)
    assert captured_cmds[0][0] == "docker"
    assert any(":/work" in tok for tok in captured_cmds[0])
    assert "openmc/openmc:test" in captured_cmds[0]

    nat = NativeOpenMCBundleDriver(omc_dir, prep.spec, runner_fn=fake_runner)
    nat.initialize()
    assert nat.run_transport(1).k_eff == pytest.approx(1.05)

    # Missing native & docker with run_immediately=True raises CouplingDependencyError
    monkeypatch.setattr("pysubchannel.coupling.openmc.builder.shutil.which", lambda _name: None)
    monkeypatch.setattr("pysubchannel.coupling.openmc.builder.importlib.util.find_spec", lambda _name: None)
    sim_auto = SimulationInput.from_yaml(_minimal_openmc_bundle_yaml(backend="auto", run_immediately="true"))
    with pytest.raises(CouplingDependencyError):
        run_openmc_workflow(sim_auto, workdir=tmp_path / "missing_bin")


def test_cli_entrypoints_and_standalone_run_isolation(tmp_path: Path) -> None:
    case_yaml = tmp_path / "omc_case.yaml"
    case_yaml.write_text(_minimal_openmc_bundle_yaml(run_immediately="false"), encoding="utf-8")

    # 1. `pysubchannel init openmc_bundle`
    tpl_out = tmp_path / "new_omc.yaml"
    assert main_cli(["init", "openmc_bundle", "-o", str(tpl_out)]) == 0
    assert tpl_out.is_file()
    assert "neutronics:" in tpl_out.read_text(encoding="utf-8")
    assert "neutronics:" in OPENMC_BUNDLE_TEMPLATE_YAML

    # 2. `pysubchannel run` remains strictly standalone TH (no openmc/ dir created)
    standalone_wd = tmp_path / "standalone_wd"
    assert main_cli(["run", str(case_yaml), "--workdir", str(standalone_wd), "-q"]) == 0
    assert not (standalone_wd / "omc_case_RES" / "openmc").exists()

    # 3. `pysubchannel-openmc --prepare-only`
    prep_wd = tmp_path / "prep_wd"
    assert omc_cli_main([str(case_yaml), "--prepare-only", "--workdir", str(prep_wd), "-q"]) == 0
    assert (prep_wd / "omc_case_RES" / "openmc" / "build_model.py").is_file()

    # 4. `pysubchannel-openmc --run --backend surrogate --mode isothermal`
    iso_wd = tmp_path / "iso_wd"
    assert omc_cli_main([str(case_yaml), "--run", "--backend", "surrogate", "--mode", "isothermal", "--workdir", str(iso_wd), "-q"]) == 0
    assert (iso_wd / "omc_case_RES" / "coupling_summary.json").is_file()

    # 5. `pysubchannel coupling openmc --run --backend surrogate`
    coup_wd = tmp_path / "coup_wd"
    assert main_cli(["coupling", "openmc", str(case_yaml), "--run", "--backend", "surrogate", "--workdir", str(coup_wd), "-q"]) == 0
    assert (coup_wd / "omc_case_RES" / "coupling_summary.json").is_file()
