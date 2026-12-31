"""Comprehensive tests for single-file OpenMC multi-scale core coupling."""

from __future__ import annotations

import ast
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from pysubchannel.coupling.openmc.builder import prepare_openmc_case
from pysubchannel.coupling.openmc.cli import main as omc_cli_main
from pysubchannel.coupling.openmc.core_builder import compile_openmc_core_model_spec
from pysubchannel.coupling.openmc.core_runner import (
    DockerOpenMCCoreDriver,
    NativeOpenMCCoreDriver,
    _patch_core_materials_xml,
)
from pysubchannel.coupling.openmc.runner import run_openmc_workflow
from pysubchannel.io.cli import main as main_cli
from pysubchannel.io.input_file import OPENMC_CORE_TEMPLATE_YAML, SimulationInput
from pysubchannel.io.runner import build_simulation
from pysubchannel.io.schema import InputValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
TC_CORE_3X3 = REPO_ROOT / "examples" / "multiphysics_coupling" / "test_case_core_3x3_openmc.yaml"
CORE_HET_MIXED = REPO_ROOT / "examples" / "full_core" / "core_heterogeneous_mixed.yaml"


def _core_yaml(
    *,
    name: str = "unit_core_omc",
    core_mask_lines: str = '    - "XX"\n    - "XX"',
    symmetry: str = "full",
    n_rods: int = 3,
    default_fidelity: str = "lumped_1ch",
    zoom: str = "",
    n_z: int = 4,
    granularity: str = "match_th",
    cr_enabled: bool = False,
    cr_insertions: str = "",
    extra_fuel: str = "",
    extra_dep: str = "enabled: false",
    extra_barrel: str = "",
    vtk: bool = False,
) -> str:
    zoom_blk = f"  zoom_assemblies:\n    - {zoom}\n" if zoom else ""
    cr_ins_blk = f"    insertions:\n{cr_insertions}\n" if cr_insertions else ""
    return f"""
case:
  name: {name}
geometry:
  type: core
  name: {name}
  core_mask:
{core_mask_lines}
  assembly_pitch: 37.8 mm
  n_z: {n_z}
  symmetry: {symmetry}
  default_fidelity: {default_fidelity}
{zoom_blk}  boundary_mode: shared
  assembly:
    n_rods: {n_rods}
    pitch: 12.6 mm
    rod_diameter: 9.5 mm
    guide_tube_diameter: 12.0 mm
    guide_tube_arrangement: center
    height: 1.2 m
    n_z: {n_z}
    boundary_condition: symmetry
  bypass:
    enabled: true
    area_fraction: 0.06
    dh: 20 mm
    flow_fraction: 0.05
    gamma_heating_fraction: 0.01
  nozzles:
    lower:
      k_base: 1.8
    upper:
      k_base: 1.4
      spider:
        k_seated: 2.0
        blockage_seated: 0.25
        default_insertion: 0.0
operating:
  pressure_out: 15.5 MPa
  t_inlet: 560 K
  total_power: 4.0 MW
  total_mass_flow: 30.0 kg/s
  is_full_core_power: true
  is_full_core_flow: true
  radial_profile: uniform
  axial_profile: sine
fluid:
  source: analytic
fuel:
  enabled: true
  fuel_material: uo2_vera
  clad_material: zircaloy_4
  r_fuel: 4.096 mm
  r_clad_inner: 4.180 mm
  r_clad_outer: 4.750 mm
  h_gap: 5678.3 W/(m^2*K)
  n_fuel_rings: 5
  n_clad_rings: 2
solver:
  two_phase: false
  inlet_bc_mode: uniform_pressure
  linear_solver: pcg_2level
  max_outer_iter: 120
  tol_pressure: 1.0e-8
  tol_enthalpy: 1.0e-8
outputs:
  vtk: {str(vtk).lower()}
  vtk_binary: false
  outlet_csv: true
neutronics:
  batches: 30
  inactive: 10
  particles: 2000
  axial_mesh: match_th
  materials:
    fuel:
      enrichment_wt: 3.1
{extra_fuel}
    coolant:
      boron_ppm: 1000.0
      s_alpha_beta: c_H_in_H2O
  core:
    coupling_granularity: {granularity}
    baffle_thickness: 2.22 cm
    baffle_material: ss304
    radial_reflector_thickness: 10 cm
{extra_barrel}
  control_rods:
    enabled: {str(cr_enabled).lower()}
    sync_with_spider: true
    absorber_material: ag_in_cd
    absorber_radius: 4.33 mm
    default_insertion: 0.0
{cr_ins_blk}  depletion:
    {extra_dep}
coupling:
  mode: openmc
  openmc:
    backend: surrogate
    run_immediately: true
    max_iterations: 12
    tol_keff_pcm: 50.0
    tol_power: 0.01
    tol_t_fuel_k: 2.0
"""


def test_core_schema_validation_and_banana_diagnostics() -> None:
    # 'banana' on neutronics.core and neutronics.control_rods
    banana_core = _core_yaml().split("neutronics:", 1)[0] + "neutronics:\n  core: banana\n"
    with pytest.raises(InputValidationError) as exc_c:
        SimulationInput.from_yaml(banana_core)
    assert any(i.is_banana for i in exc_c.value.issues)

    banana_cr = _core_yaml().split("neutronics:", 1)[0] + "neutronics:\n  control_rods: banana\n"
    with pytest.raises(InputValidationError) as exc_cr:
        SimulationInput.from_yaml(banana_cr)
    assert any(i.is_banana for i in exc_cr.value.issues)

    # Symmetry mismatch with geometry.symmetry
    with pytest.raises(InputValidationError):
        SimulationInput.from_yaml(_core_yaml(symmetry="full").replace("  batches: 30", "  symmetry: quarter\n  batches: 30"))

    # Bad assembly_enrichment_map shape
    with pytest.raises(InputValidationError):
        SimulationInput.from_yaml(
            _core_yaml(extra_fuel="      assembly_enrichment_map:\n        - [3.1, 3.1, 3.1]\n        - [3.1, 3.1, 3.1]")
        )

    # Bad barrel radii (only one set, and outer <= inner)
    with pytest.raises(InputValidationError):
        SimulationInput.from_yaml(_core_yaml(extra_barrel="    core_barrel_inner_radius: 1.5 m"))
    with pytest.raises(InputValidationError):
        SimulationInput.from_yaml(
            _core_yaml(extra_barrel="    core_barrel_inner_radius: 1.5 m\n    core_barrel_outer_radius: 1.2 m")
        )

    # Bad control rod insertion (> 1.0)
    with pytest.raises(InputValidationError):
        SimulationInput.from_yaml(_core_yaml(cr_enabled=True, cr_insertions='      "0,0": 1.5'))

    # Inherited symmetry & BC defaults in core mode
    sim_q = SimulationInput.from_yaml(_core_yaml(symmetry="quarter"))
    assert sim_q.neutronics is not None
    assert sim_q.neutronics.symmetry == "quarter"
    assert sim_q.neutronics.boundary_conditions.x_min == "reflective"
    assert sim_q.neutronics.boundary_conditions.y_min == "reflective"
    assert sim_q.neutronics.boundary_conditions.x_max == "vacuum"
    assert sim_q.neutronics.boundary_conditions.y_max == "vacuum"


def test_core_zero_mismatch_granularities_quarter_and_heterogeneous(tmp_path: Path) -> None:
    # 1. Example test_case_core_3x3_openmc.yaml (grid-aligned z_nodes matches built.session.geom.n_z)
    sim3 = SimulationInput.from_file(TC_CORE_3X3)
    built3 = build_simulation(sim3)
    prep3 = prepare_openmc_case(sim3, built=built3, workdir=tmp_path / "ex3x3", backend_override="surrogate")
    assert prep3.spec.mode == "core"
    assert prep3.spec.n_axial == built3.session.geom.n_z
    assert len(prep3.spec.slots) == 9
    # Generated Python scripts are syntactically valid
    for py_name in ("build_model.py", "extract_statepoint.py"):
        ast.parse((prep3.openmc_dir / py_name).read_text(encoding="utf-8"))

    # 2. Exact total fuel volume invariance across match_th / assembly / pin_by_pin
    vols_tot: dict[str, float] = {}
    for gran in ("match_th", "assembly", "pin_by_pin"):
        s = SimulationInput.from_yaml(_core_yaml(name=f"gran_{gran}", default_fidelity="lumped_4ch", granularity=gran))
        b = build_simulation(s)
        sp = compile_openmc_core_model_spec(s, b)
        vols_tot[gran] = float(np.sum(np.asarray(sp.zone_volumes_cm3)))
    assert vols_tot["match_th"] == pytest.approx(vols_tot["assembly"], rel=1.0e-12)
    assert vols_tot["match_th"] == pytest.approx(vols_tot["pin_by_pin"], rel=1.0e-12)

    # 3. Even 2x2 quarter core origin == (0.0, 0.0)
    s_qeven = SimulationInput.from_yaml(_core_yaml(name="q_even", symmetry="quarter", granularity="match_th"))
    sp_qe = compile_openmc_core_model_spec(s_qeven, build_simulation(s_qeven))
    assert sp_qe.lat_lower_left_cm == (pytest.approx(0.0), pytest.approx(0.0))
    assert len(sp_qe.slots) == 1

    # 4. Heterogeneous mixed core with assembly_type_enrichments
    het_txt = CORE_HET_MIXED.read_text(encoding="utf-8")
    het_txt += """
neutronics:
  batches: 20
  inactive: 5
  particles: 1000
  materials:
    fuel:
      enrichment_wt: 2.4
      assembly_type_enrichments:
        default: 2.4
        lta_fino_ifm: 3.6
        anomalo_deformado: 4.2
  core:
    coupling_granularity: match_th
coupling:
  mode: openmc
  openmc:
    backend: surrogate
    run_immediately: false
"""
    sim_het = SimulationInput.from_yaml(het_txt)
    prep_het = prepare_openmc_case(sim_het, workdir=tmp_path / "het", backend_override="surrogate")
    assert len(prep_het.spec.assembly_types) == 3
    ast.parse((prep_het.openmc_dir / "build_model.py").read_text(encoding="utf-8"))


def test_core_surrogate_coupled_symmetry_rcca_isothermal_depletion_and_vtk(tmp_path: Path) -> None:
    # 1. 2x2 symmetric full core (pin_by_pin) -> conservation & symmetry
    sim_sym = SimulationInput.from_yaml(
        _core_yaml(name="sym_2x2_core", default_fidelity="pin_by_pin", granularity="pin_by_pin", vtk=True)
    )
    wf_sym = run_openmc_workflow(sim_sym, workdir=tmp_path / "sym2x2")
    assert wf_sym.status == "completed"
    assert wf_sym.converged is True
    assert wf_sym.power_conservation_err < 1.0e-12
    assert wf_sym.mass_conservation_err < 1.0e-12
    assert wf_sym.energy_conservation_err < 1.0e-11
    res_dir = wf_sym.prepared.result_dir
    assert (res_dir / "coupling_summary.json").is_file()
    assert (res_dir / "assembly_coupling_summary.csv").is_file()
    assert (res_dir / "coupled_fields_3d.npz").is_file()
    assy_rows = list(csv.DictReader((res_dir / "assembly_coupling_summary.csv").read_text(encoding="utf-8").splitlines()))
    assert len(assy_rows) == 4
    pows = [float(r["power_w"]) for r in assy_rows]
    assert np.ptp(pows) / np.mean(pows) < 1.0e-11

    # 2. 3x3 zooming mini-core (test_case_core_3x3_openmc.yaml) prepare-only + coupled
    sim3 = SimulationInput.from_file(TC_CORE_3X3)
    wf3_prep = run_openmc_workflow(sim3, run_immediately=False, workdir=tmp_path / "tc3_prep")
    assert wf3_prep.status == "prepared"
    wf3_run = run_openmc_workflow(sim3, run_immediately=True, backend="surrogate", workdir=tmp_path / "tc3_run")
    assert wf3_run.status == "completed"
    assert wf3_run.power_conservation_err < 1.0e-12
    assert wf3_run.mass_conservation_err < 1.0e-12
    assert wf3_run.energy_conservation_err < 1.0e-11

    # 3. Isothermal core pre-check
    wf_iso = run_openmc_workflow(sim_sym, run_mode="isothermal", workdir=tmp_path / "iso_core")
    assert wf_iso.status == "completed"
    assert wf_iso.iterations == 1
    iso_sum = json.loads((wf_iso.prepared.result_dir / "coupling_summary.json").read_text(encoding="utf-8"))
    assert iso_sum["run_mode"] == "isothermal"

    # 4. RCCA control rod insertion lowers k_eff and depresses power in rodded assembly
    sim_aro = SimulationInput.from_yaml(_core_yaml(name="rcca_aro", cr_enabled=True, cr_insertions='      "0,0": 0.0'))
    sim_ari = SimulationInput.from_yaml(_core_yaml(name="rcca_ari", cr_enabled=True, cr_insertions='      "0,0": 1.0'))
    wf_aro = run_openmc_workflow(sim_aro, workdir=tmp_path / "aro")
    wf_ari = run_openmc_workflow(sim_ari, workdir=tmp_path / "ari")
    assert wf_aro.k_eff is not None and wf_ari.k_eff is not None
    assert wf_ari.k_eff < wf_aro.k_eff - 0.005
    r_aro = list(csv.DictReader((wf_aro.prepared.result_dir / "assembly_coupling_summary.csv").read_text(encoding="utf-8").splitlines()))
    r_ari = list(csv.DictReader((wf_ari.prepared.result_dir / "assembly_coupling_summary.csv").read_text(encoding="utf-8").splitlines()))
    p00_aro = next(float(r["power_w"]) for r in r_aro if r["ay"] == "0" and r["ax"] == "0")
    p00_ari = next(float(r["power_w"]) for r in r_ari if r["ay"] == "0" and r["ax"] == "0")
    assert p00_ari < 0.85 * p00_aro

    # 5. Core depletion per_step (burnup k(T, B) rise + VTK neutronics arrays) and boc_fixed
    dep_block = """enabled: true
    timesteps: [10.0, 20.0]
    timestep_units: MWd/kg
    th_coupling: per_step
    th_iterations_per_step: 6
    boron_ppm_schedule: [1200, 600, 100]
    burnup_k_degradation: true"""
    sim_dep = SimulationInput.from_yaml(_core_yaml(name="core_dep_ps", extra_dep=dep_block, vtk=True))
    wf_dep = run_openmc_workflow(sim_dep, workdir=tmp_path / "dep_ps")
    assert wf_dep.status == "completed"
    assert (wf_dep.prepared.openmc_dir / "step_depletion.py").is_file()
    bu_rows = list(csv.DictReader((wf_dep.prepared.result_dir / "burnup_history.csv").read_text(encoding="utf-8").splitlines()))
    assert len(bu_rows) == 3
    assert float(bu_rows[-1]["max_t_fuel_cl_k"]) > float(bu_rows[0]["max_t_fuel_cl_k"]) + 10.0
    vtus = sorted(wf_dep.prepared.result_dir.rglob("*_core.vtu"))
    assert len(vtus) == 1
    vtu_txt = vtus[0].read_text(encoding="utf-8")
    for fname in ("coupled_power_w", "flux_thermal_n_m2_s", "flux_fast_n_m2_s", "fast_to_thermal_ratio", "burnup_mwd_kghm"):
        assert f'Name="{fname}"' in vtu_txt

    sim_boc = SimulationInput.from_yaml(
        _core_yaml(name="core_dep_boc", extra_dep=dep_block.replace("th_coupling: per_step", "th_coupling: boc_fixed"))
    )
    wf_boc = run_openmc_workflow(sim_boc, workdir=tmp_path / "dep_boc")
    assert wf_boc.status == "completed"
    assert len(wf_boc.burnup_history) == 3


def test_core_mocked_drivers_and_cli_isolation(tmp_path: Path) -> None:
    sim = SimulationInput.from_yaml(_core_yaml(name="mock_core_drv"))
    prep = prepare_openmc_case(sim, workdir=tmp_path, backend_override="surrogate")
    omc_dir = prep.openmc_dir
    mat_xml = omc_dir / "materials.xml"
    mat_xml.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<materials>
  <material id="1" temperature="600.0"><density value="10.4" units="g/cm3"/><nuclide name="U235" wo="0.03"/></material>
  <material id="2" temperature="560.0"><density value="0.75" units="g/cm3"/><nuclide name="H1" wo="0.111"/><nuclide name="O16" wo="0.888"/><nuclide name="B10" wo="0.0002"/><nuclide name="B11" wo="0.0008"/></material>
  <material id="3" temperature="560.0"><density value="0.75" units="g/cm3"/><nuclide name="H1" wo="0.111"/><nuclide name="O16" wo="0.889"/></material>
  <material id="4" temperature="560.0"><density value="0.75" units="g/cm3"/><nuclide name="H1" wo="0.111"/><nuclide name="O16" wo="0.889"/></material>
  <material id="5" temperature="560.0"><density value="0.75" units="g/cm3"/><nuclide name="H1" wo="0.111"/><nuclide name="O16" wo="0.889"/></material>
</materials>""",
        encoding="utf-8",
    )
    mat_map = {
        "mode": "core",
        "n_axial": 1,
        "n_zones": 1,
        "fuel_ids": [[1]],
        "cool_ids": [[2]],
        "bottom_reflector_id": 3,
        "top_reflector_id": 4,
        "radial_reflector_id": 5,
    }
    (omc_dir / "material_map.json").write_text(json.dumps(mat_map), encoding="utf-8")

    _patch_core_materials_xml(
        mat_xml,
        mat_map,
        t_fuel_eff_k=np.array([[920.0]]),
        t_cool_k=np.array([[585.0]]),
        rho_cool_kg_m3=np.array([[705.0]]),
        t_cool_inlet_k=560.0,
        rho_cool_inlet_kg_m3=750.0,
        t_cool_outlet_k=610.0,
        rho_cool_outlet_kg_m3=650.0,
        t_radial_refl_k=565.0,
        rho_radial_refl_kg_m3=740.0,
        boron_ppm=400.0,
    )
    root = ET.parse(mat_xml).getroot()
    m5 = root.find("./material[@id='5']")
    assert m5 is not None and float(m5.attrib["temperature"]) == pytest.approx(565.0)
    b10 = m5.find("./nuclide[@name='B10']")
    b11 = m5.find("./nuclide[@name='B11']")
    assert b10 is not None and b11 is not None
    assert float(b10.attrib["wo"]) + float(b11.attrib["wo"]) == pytest.approx(400.0e-6, rel=1.0e-6)

    def fake_runner(cmd: list[str], cwd: Path) -> int:
        if "extract_statepoint.py" in cmd:
            (cwd / "extracted_meta.json").write_text(
                json.dumps({"k_eff": 1.02, "k_eff_std": 0.0003, "score_used": "heating-local"}), encoding="utf-8"
            )
            np.savez(
                cwd / "extracted_tallies.npz",
                zone_mean=np.ones((1, 1)),
                zone_std=np.zeros((1, 1)),
                z_edges_m=np.array([0.0, 1.2]),
            )
        return 0

    dk = DockerOpenMCCoreDriver(omc_dir, prep.spec, docker_image="openmc/openmc:test", runner_fn=fake_runner)
    dk.initialize()
    assert dk.run_transport(1).k_eff == pytest.approx(1.02)
    nt = NativeOpenMCCoreDriver(omc_dir, prep.spec, runner_fn=fake_runner)
    nt.initialize()
    assert nt.run_transport(1).k_eff == pytest.approx(1.02)

    # CLI checks: init openmc_core, standalone run isolation, pysubchannel-openmc, coupling openmc
    tpl_path = tmp_path / "tpl_core.yaml"
    assert main_cli(["init", "openmc_core", "-o", str(tpl_path)]) == 0
    assert "control_rods:" in tpl_path.read_text(encoding="utf-8")
    assert "coupling_granularity:" in OPENMC_CORE_TEMPLATE_YAML

    case_yaml = tmp_path / "cli_core.yaml"
    case_yaml.write_text(_core_yaml(name="cli_core"), encoding="utf-8")

    st_wd = tmp_path / "standalone_core"
    assert main_cli(["run", str(case_yaml), "--workdir", str(st_wd), "-q"]) == 0
    assert not (st_wd / "cli_core_RES" / "openmc").exists()

    omc_wd = tmp_path / "omc_core"
    assert omc_cli_main([str(case_yaml), "--run", "--backend", "surrogate", "--workdir", str(omc_wd), "-q"]) == 0
    assert (omc_wd / "cli_core_RES" / "coupling_summary.json").is_file()

    sub_wd = tmp_path / "sub_core"
    assert main_cli(["coupling", "openmc", str(case_yaml), "--run", "--backend", "surrogate", "--mode", "isothermal", "--workdir", str(sub_wd), "-q"]) == 0
    assert (sub_wd / "cli_core_RES" / "coupling_summary.json").is_file()
