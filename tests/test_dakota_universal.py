from __future__ import annotations

import json
import math
import sys
import threading
from pathlib import Path
from urllib.request import Request, urlopen

import pytest
import yaml

from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.gui.server import create_server
from pysubchannel.io.cli import main as root_cli_main
from pysubchannel.io.input_file import SimulationInput
from pysubchannel.io.runner import run_simulation_input
from pysubchannel.io.schema import InputValidationError
from pysubchannel.optimization.algorithms import (
    check_algorithm_compatibility,
    estimate_evaluation_budget,
)
from pysubchannel.optimization.case_spec import (
    DerivedTargetSpec,
    OptimizationCaseSpec,
    ResponseSpec,
    VariableSpec,
    case_spec_from_dict,
    load_case_spec,
)
from pysubchannel.optimization.cli import main as dakota_cli_main
from pysubchannel.optimization.dakota_io import generate_dakota_deck, parse_dakota_params
from pysubchannel.optimization.evaluator import DakotaEvaluator
from pysubchannel.optimization.metrics_registry import extract_all_metrics, resolve_responses
from pysubchannel.optimization.parameterizer import (
    apply_variables_to_simulation_dict,
    resolve_db_linked_options,
)
from pysubchannel.optimization.pareto import compute_pareto_analysis
from pysubchannel.optimization.pretest import run_pretest
from pysubchannel.optimization.safe_expr import evaluate_safe_expression, validate_safe_expression
from pysubchannel.optimization.study_runner import (
    StudyRunner,
    _win_to_wsl_path,
    resolve_dakota_study_dir,
)


def _bundle_ref_yaml(name: str = "dakota_bundle_ref", *, n_z: int = 8, n_rods: int = 2) -> str:
    return (
        f"case:\n  name: {name}\n"
        f"geometry:\n  type: bundle\n  n_rods: {n_rods}\n  pitch: 12.6 mm\n"
        "  rod_diameter: 9.5 mm\n  height: 2.0 m\n"
        f"  n_z: {n_z}\n  boundary_condition: symmetry\n"
        "spacer_grids:\n  preset: uniform_mv\n  loss_model: direct\n"
        "operating:\n  pressure_out: 15.5 MPa\n  mass_flux: 3200.0\n"
        "  t_inlet: 296 C\n  q_rod_avg: 18 kW/m\n  axial_profile: sine\n"
        "fluid:\n  source: analytic\n"
        "fuel:\n  enabled: true\n  n_fuel_rings: 5\n  n_clad_rings: 2\n"
    )


def test_safe_expr_valid_and_security_rejection() -> None:
    env = {"min_dnbr": 2.4, "delta_p_core_pa": 120000.0, "neutronics.k_eff": 1.005, "x": 9.4}
    assert math.isclose(evaluate_safe_expression("0.5 * x", env), 4.7, rel_tol=1e-12)
    assert math.isclose(
        evaluate_safe_expression("abs(neutronics.k_eff - 1.0) * 1000", env), 5.0, rel_tol=1e-12
    )
    assert math.isclose(
        evaluate_safe_expression("min_dnbr / max(delta_p_core_pa * 1e-3, 1.0)", env), 0.02, rel_tol=1e-12
    )
    assert validate_safe_expression("sqrt(abs(x)) + clip(x, 0, 5)") == ("x",)

    for bad in (
        "__import__('os').system('echo hi')",
        "x.__class__",
        "open('foo')",
        "[i for i in range(3)]",
        "lambda z: z + 1",
    ):
        with pytest.raises(ValueError):
            validate_safe_expression(bad)


def test_embedded_dakota_schema_banana_roundtrip_and_standalone_ref(tmp_path: Path) -> None:
    # 1. Embedded dakota: block validates & round-trips in SimulationInput
    embedded_text = _bundle_ref_yaml("emb_case") + (
        "dakota:\n"
        "  name: emb_study\n"
        "  pareto_selection: utopia\n"
        "  variables:\n"
        "    - name: mass_flux\n"
        "      type: stepped\n"
        "      target: operating.mass_flux\n"
        "      lower: 2800.0\n"
        "      upper: 3600.0\n"
        "      step: 400.0\n"
        "  responses:\n"
        "    - name: min_dnbr\n"
        "      metric: min_dnbr\n"
        "      kind: objective\n"
        "      sense: maximize\n"
        "  algorithm:\n"
        "    method: sweep_1d\n"
        "    samples: 3\n"
        "  execution:\n"
        "    engine: native\n"
        "    artifact_policy: minimal\n"
    )
    sim = SimulationInput.from_yaml(embedded_text)
    assert sim.dakota is not None
    assert sim.dakota["name"] == "emb_study"
    d = sim.to_dict()
    assert "dakota" in d
    sim2 = SimulationInput.from_dict(d)
    assert sim2.dakota is not None and sim2.dakota["name"] == "emb_study"

    # 2. Banana diagnostic works on dakota section
    with pytest.raises(InputValidationError) as exc_info:
        SimulationInput.from_yaml(_bundle_ref_yaml() + "dakota: banana\n")
    assert "banana" in str(exc_info.value).lower() or "dakota" in str(exc_info.value).lower()

    # 3. load_case_spec loads embedded YAML and standalone reference_case YAML
    emb_path = tmp_path / "embedded.yaml"
    emb_path.write_text(embedded_text, encoding="utf-8")
    spec_emb = load_case_spec(emb_path)
    assert spec_emb.is_universal_mode is True
    assert spec_emb.variables[0].discrete_levels() == (2800, 3200, 3600)

    ref_path = tmp_path / "ref.yaml"
    ref_path.write_text(_bundle_ref_yaml("standalone_ref"), encoding="utf-8")
    study_path = tmp_path / "study.yaml"
    study_path.write_text(
        yaml.safe_dump(
            {
                "name": "standalone_study",
                "reference_case": "ref.yaml",
                "variables": [
                    {
                        "name": "clad_mat",
                        "type": "dict",
                        "db_source": "materials.clad",
                        "values": ["zircaloy_4", "fecral"],
                    }
                ],
                "responses": [{"name": "min_dnbr", "metric": "min_dnbr", "kind": "objective", "sense": "maximize"}],
            }
        ),
        encoding="utf-8",
    )
    spec_st = load_case_spec(study_path)
    assert spec_st.is_universal_mode is True
    assert spec_st.reference_case == str(ref_path.resolve())
    assert set(spec_st.variables[0].resolved_options().keys()) == {"zircaloy_4", "fecral"}

    # 4. Standalone `pysubchannel run` ignores embedded `dakota:` block and executes single TH run
    sim_no_out = SimulationInput.from_yaml(
        embedded_text
        + "outputs:\n  summary_json: false\n  outlet_csv: false\n  axial_csv: false\n  vtk: false\n"
    )
    res = run_simulation_input(sim_no_out, save_bundle=False)
    assert res.report.converged is True
    assert res.report.mass_balance_error < 1e-12
    assert res.report.energy_balance_error < 1e-11


def test_mixed_linked_db_derived_targets_and_grid_expansion() -> None:
    base_doc = yaml.safe_load(_bundle_ref_yaml("param_test"))
    v_rod = VariableSpec(
        name="rod_diameter",
        target="geometry.rod_diameter",
        lower=9.0,
        upper=10.0,
        unit="mm",
        derived_targets=(DerivedTargetSpec(target="fuel.r_clad_outer", expression="0.5 * x", unit="mm"),),
    )
    v_grid = VariableSpec(
        name="grid_type",
        var_type="dict",
        options={
            "nmv": {"spacer_grids.items.*.grid_type": "nmv", "spacer_grids.items.*.k_loss": 0.65, "spacer_grids.items.*.delta_beta_mv": 0.0},
            "mv": {"spacer_grids.items.*.grid_type": "mv", "spacer_grids.items.*.k_loss": 1.15, "spacer_grids.items.*.delta_beta_mv": 0.03},
        },
    )
    v_clad = VariableSpec(name="clad", var_type="dict", db_source="materials.clad", values=("zircaloy_4", "zirlo"))
    patched = apply_variables_to_simulation_dict(
        base_doc,
        (v_rod, v_grid, v_clad),
        {"rod_diameter": 9.6, "grid_type": "mv", "clad": "zirlo"},
    )
    sim = SimulationInput.from_dict(patched)
    assert sim.bundle is not None
    assert math.isclose(sim.bundle.rod_diameter, 9.6e-3, rel_tol=1e-12)
    assert math.isclose(sim.fuel.r_clad_outer or 0.0, 4.8e-3, rel_tol=1e-12)
    assert sim.fuel.clad_material == "zirlo"
    assert len(sim.spacer_grids.items) > 0
    assert all(math.isclose(g.k_loss, 1.15, rel_tol=1e-12) for g in sim.spacer_grids.items)

    # Test DB shortcuts resolve cleanly
    for src in ("spacer_grids.templates", "spacer_grids.banks", "materials.fuel", "materials.clad", "materials.rod_presets", "assemblies", "kinetics"):
        opts = resolve_db_linked_options(src)
        assert len(opts) >= 1


def test_multilevel_evaluation_bundle_core_transient_openmc_fmi_and_launcher(tmp_path: Path) -> None:
    fluid = build_analytic_pwr_table()

    # 1. Steady bundle with linked dict + target sense + expression response
    spec_b = case_spec_from_dict(
        {
            "name": "bundle_univ",
            "reference_yaml": _bundle_ref_yaml("b_ref"),
            "variables": [
                {"name": "mass_flux", "type": "stepped", "target": "operating.mass_flux", "lower": 2800.0, "upper": 3600.0, "step": 400.0},
                {
                    "name": "grid_opt",
                    "type": "dict",
                    "options": {
                        "low_k": {"spacer_grids.items.*.k_loss": 0.6, "spacer_grids.items.*.delta_beta_mv": 0.0},
                        "high_k": {"spacer_grids.items.*.k_loss": 1.2, "spacer_grids.items.*.delta_beta_mv": 0.025},
                    },
                },
            ],
            "responses": [
                {"name": "min_dnbr", "metric": "min_dnbr", "kind": "objective", "sense": "maximize"},
                {"name": "dp_target", "metric": "delta_p_core_pa", "kind": "objective", "sense": "target", "target_value": 50000.0},
                {"name": "ratio", "kind": "response", "expression": "min_dnbr / max(delta_p_core_pa * 1e-3, 1.0)"},
            ],
        }
    )
    ev_b = DakotaEvaluator(spec_b, fluid=fluid)
    r_low = ev_b.evaluate({"mass_flux": 3200, "grid_opt": "low_k"}, eval_id="1")
    r_hi = ev_b.evaluate({"mass_flux": 3200, "grid_opt": "high_k"}, eval_id="2")
    assert r_low.status == "OK" and r_hi.status == "OK"
    assert r_hi.metrics["delta_p_core_pa"] > r_low.metrics["delta_p_core_pa"]
    assert r_low.metrics["mass_balance_error"] < 1e-12
    assert r_low.metrics["energy_balance_error"] < 1e-11
    assert r_low.responses is not None and "ratio" in r_low.responses

    # Target transformation mode for external Dakota driver
    ev_t = DakotaEvaluator(spec_b, fluid=fluid, transform_target_responses=True)
    rt = ev_t.evaluate({"mass_flux": 3200, "grid_opt": "low_k"}, eval_id="t1")
    assert rt.status == "OK" and rt.responses is not None
    assert math.isclose(rt.responses["dp_target"], abs(rt.metrics["delta_p_core_pa"] - 50000.0), rel_tol=1e-12)

    # 2. Transient LOFA evaluation
    tr_yaml = (
        _bundle_ref_yaml("tr_ref", n_z=6, n_rods=2)
        + "transient:\n  enabled: true\n  t_start: 0.0 s\n  t_end: 0.4 s\n  dt: 0.2 s\n"
        + "  mass_flow_factor:\n    - [0.0, 1.0]\n    - [0.4, 0.8]\n"
    )
    spec_tr = case_spec_from_dict(
        {
            "name": "tr_study",
            "reference_yaml": tr_yaml,
            "variables": [{"name": "mass_flux", "target": "operating.mass_flux", "lower": 2800.0, "upper": 3600.0}],
            "responses": [
                {"name": "transient.max_t_clad_overall_k", "metric": "transient.max_t_clad_overall_k", "kind": "objective", "sense": "minimize"},
                {"name": "transient.n_steps", "metric": "transient.n_steps", "kind": "response"},
            ],
        }
    )
    rec_tr = DakotaEvaluator(spec_tr, fluid=fluid).evaluate({"mass_flux": 3200.0})
    assert rec_tr.status == "OK", rec_tr.failure_reason
    assert "transient.max_t_clad_overall_k" in rec_tr.metrics
    assert rec_tr.metrics["transient.n_steps"] >= 2.0

    # 3. External launcher hook (mocked preCICE/Serpent/4-way)
    launcher_py = tmp_path / "mock_peer.py"
    launcher_py.write_text(
        "import json, sys\nfrom pathlib import Path\n"
        "Path(sys.argv[1]).write_text(json.dumps({'min_dnbr': 2.34, 'delta_p_core_pa': 77000.0, 'neutronics.k_eff': 1.0012}))\n",
        encoding="utf-8",
    )
    ext_yaml = _bundle_ref_yaml("ext_ref") + "coupling:\n  mode: precice\n"
    spec_ext = case_spec_from_dict(
        {
            "name": "ext_study",
            "reference_yaml": ext_yaml,
            "variables": [{"name": "mass_flux", "target": "operating.mass_flux", "lower": 2800.0, "upper": 3600.0}],
            "responses": [
                {"name": "keff", "metric": "neutronics.k_eff", "kind": "objective", "sense": "target", "target_value": 1.0},
                {"name": "min_dnbr", "metric": "min_dnbr", "kind": "objective", "sense": "maximize"},
            ],
            "execution": {
                "engine": "native",
                "external_launcher": f'"{sys.executable}" "{launcher_py}" "{{metrics_json}}"',
            },
        }
    )
    rec_ext = DakotaEvaluator(spec_ext, fluid=fluid).evaluate({"mass_flux": 3200.0})
    assert rec_ext.status == "OK", rec_ext.failure_reason
    assert math.isclose(rec_ext.metrics["neutronics.k_eff"], 1.0012, rel_tol=1e-12)

    # 4. Multi-scale core evaluation
    core_yaml = (
        "case:\n  name: mini_core_dakota\n"
        "geometry:\n  type: core\n  preset: minicore\n  n_assemblies_side: 3\n"
        "  symmetry: full\n  default_fidelity: lumped_1ch\n  n_z: 6\n"
        "operating:\n  pressure_out: 15.5 MPa\n  t_inlet: 292.7 C\n"
        "  total_power: 120 MW\n  total_mass_flow: 650 kg/s\n"
        "fluid:\n  source: analytic\n"
        "fuel:\n  enabled: false\n"
    )
    spec_core = case_spec_from_dict(
        {
            "name": "core_study_test",
            "reference_yaml": core_yaml,
            "variables": [{"name": "total_mass_flow", "target": "operating.total_mass_flow", "lower": 600.0, "upper": 720.0}],
            "responses": [
                {"name": "core.hot_assembly_min_dnbr", "metric": "core.hot_assembly_min_dnbr", "kind": "objective", "sense": "maximize"},
                {"name": "core.n_assemblies", "metric": "core.n_assemblies", "kind": "response"},
            ],
        }
    )
    rec_core = DakotaEvaluator(spec_core, fluid=fluid).evaluate({"total_mass_flow": 660.0})
    assert rec_core.status == "OK", rec_core.failure_reason
    assert "core.hot_assembly_min_dnbr" in rec_core.metrics
    assert rec_core.metrics["core.n_assemblies"] >= 1.0

    # 5. OpenMC surrogate coupled evaluation
    omc_yaml = (
        _bundle_ref_yaml("omc_surr_ref", n_z=4, n_rods=2)
        + "neutronics:\n  batches: 10\n  inactive: 2\n  particles: 100\n"
        + "coupling:\n  mode: openmc\n  openmc:\n    backend: surrogate\n    run_immediately: true\n"
        + "    max_iterations: 3\n    tol_power: 1.0e-1\n    tol_t_fuel_k: 50.0\n    tol_rho_kg_m3: 50.0\n"
    )
    spec_omc = case_spec_from_dict(
        {
            "name": "omc_study_test",
            "reference_yaml": omc_yaml,
            "variables": [{"name": "mass_flux", "target": "operating.mass_flux", "lower": 2800.0, "upper": 3600.0}],
            "responses": [
                {"name": "keff", "metric": "neutronics.k_eff", "kind": "objective", "sense": "target", "target_value": 1.0},
                {"name": "min_dnbr", "metric": "min_dnbr", "kind": "objective", "sense": "maximize"},
            ],
        }
    )
    rec_omc = DakotaEvaluator(spec_omc, fluid=fluid).evaluate({"mass_flux": 3200.0})
    assert rec_omc.status == "OK", rec_omc.failure_reason
    assert "neutronics.k_eff" in rec_omc.metrics

    # 6. FMI 2.0 Co-Simulation evaluation
    fmi_yaml = (
        _bundle_ref_yaml("fmi_ref", n_z=4, n_rods=2)
        + "coupling:\n  mode: fmi\n  fmi:\n    step_size: 0.2 s\n    inlet_bc_type: enthalpy\n"
    )
    spec_fmi = case_spec_from_dict(
        {
            "name": "fmi_study_test",
            "reference_yaml": fmi_yaml,
            "variables": [{"name": "mass_flux", "target": "operating.mass_flux", "lower": 2800.0, "upper": 3600.0}],
            "responses": [
                {"name": "min_dnbr", "metric": "min_dnbr", "kind": "objective", "sense": "maximize"},
            ],
        }
    )
    rec_fmi = DakotaEvaluator(spec_fmi, fluid=fluid).evaluate({"mass_flux": 3200.0})
    assert rec_fmi.status == "OK", rec_fmi.failure_reason


def test_all_dakota_examples_load_and_pass_static_pretest() -> None:
    ex_dir = Path(__file__).resolve().parent.parent / "examples" / "optimization_dakota"
    for name in (
        "spacer_grid_study.yaml",
        "bundle_mixed_grid_material_study.yaml",
        "core_multiscale_study.yaml",
        "transient_lofa_study.yaml",
        "openmc_coupled_study.yaml",
    ):
        spec = load_case_spec(ex_dir / name)
        rep = run_pretest(spec, run_probe=False)
        assert rep.ready is True, f"{name} failed static pretest: {[a.message for a in rep.advisories]}"


def test_dakota_decks_all_methods_compatibility_and_wsl_path(tmp_path: Path) -> None:
    spec = case_spec_from_dict(
        {
            "name": "mixed_deck_test",
            "reference_yaml": _bundle_ref_yaml("deck_ref"),
            "variables": [
                {"name": "mass_flux", "type": "continuous", "target": "operating.mass_flux", "lower": 2600.0, "upper": 3800.0},
                {"name": "grid_steps", "type": "stepped", "target": "solver.beus_theta_m", "lower": 2.0, "upper": 6.0, "step": 2.0},
                {"name": "clad_mat", "type": "dict", "db_source": "materials.clad", "values": ["zircaloy_4", "zirlo"]},
            ],
            "responses": [
                {"name": "min_dnbr", "metric": "min_dnbr", "kind": "objective", "sense": "maximize"},
                {"name": "keff_err", "metric": "neutronics.k_eff", "kind": "objective", "sense": "target", "target_value": 1.0},
            ],
            "algorithm": {"raw_method_lines": ["output verbose"]},
        }
    )

    # Compatibility checks catch continuous-only algorithm on mixed variables
    issues = check_algorithm_compatibility(spec, "optpp_q_newton")
    assert any(i.severity == "error" for i in issues)
    bud = estimate_evaluation_budget(spec, "full_factorial", spec.algorithm)
    assert bud.is_exact and bud.discrete_combinations == 6

    for m in (
        "moga",
        "soga",
        "pareto_set",
        "coliny_ea",
        "coliny_pattern_search",
        "efficient_global",
        "optpp_q_newton",
        "sampling",
        "multidim_parameter_study",
        "list_parameter_study",
    ):
        deck = generate_dakota_deck(spec, method=m, samples=16, concurrency=2)
        assert "output verbose" in deck
        assert "failure_capture recover" in deck
        if m in ("moga", "soga", "sampling"):
            assert "discrete_design_set" in deck or "discrete_uncertain_set" in deck
        if m == "moga":
            assert "string = 1" in deck
        if m == "coliny_ea":
            assert "integer = 2" in deck

    # Parse string tokens from params.in
    p_in = tmp_path / "params_str.in"
    p_in.write_text(
        "3 variables\n3200.5 mass_flux\n4 grid_steps\n'zirlo' clad_mat\n"
        "2 functions\n1 ASV_1:min_dnbr\n1 ASV_2:keff_err\n1 eval_id\n",
        encoding="utf-8",
    )
    reqs = parse_dakota_params(p_in)
    assert reqs[0].variables == {"mass_flux": 3200.5, "grid_steps": 4, "clad_mat": "zirlo"}

    # WSL path translation
    assert _win_to_wsl_path(r"C:\work\pysubchannel\study.yaml").startswith("/mnt/c/")


def test_mixed_nsga2_full_factorial_resume_artifact_policy_and_pretest(tmp_path: Path) -> None:
    fluid = build_analytic_pwr_table()
    spec = case_spec_from_dict(
        {
            "name": "mixed_campaign",
            "reference_case": str(tmp_path / "my_bundle.yaml"),
            "reference_yaml": _bundle_ref_yaml("my_bundle"),
            "variables": [
                {"name": "mass_flux", "type": "stepped", "target": "operating.mass_flux", "lower": 2800.0, "upper": 3400.0, "step": 600.0},
                {"name": "clad", "type": "dict", "db_source": "materials.clad", "values": ["zircaloy_4", "fecral"]},
            ],
            "responses": [
                {"name": "min_dnbr", "metric": "min_dnbr", "kind": "objective", "sense": "maximize"},
                {"name": "delta_p_core_pa", "metric": "delta_p_core_pa", "kind": "objective", "sense": "minimize"},
            ],
            "execution": {"engine": "native", "artifact_policy": "pareto_only", "resume": False},
        }
    )

    # Nested output directory resolution
    nested = resolve_dakota_study_dir(spec, workdir=tmp_path)
    assert nested == (tmp_path / "my_bundle_RES" / "dakota" / "mixed_campaign").resolve()

    # Pre-test static + live probe
    rep = run_pretest(spec, method="full_factorial", run_probe=True, n_probe=2, fluid=fluid)
    assert rep.ready is True
    assert rep.budget.expected_evals == 4
    assert rep.probe is not None and rep.probe.all_responses_ok is True
    assert rep.resources.is_measured is True

    # Pre-test detects invalid geometry boundary (rod_diameter >= pitch)
    bad_spec = case_spec_from_dict(
        {
            "name": "bad_geom",
            "reference_yaml": _bundle_ref_yaml("bad"),
            "variables": [{"name": "rod_d", "target": "geometry.rod_diameter", "lower": 9.0, "upper": 14.0, "unit": "mm"}],
            "responses": [{"name": "min_dnbr", "metric": "min_dnbr", "kind": "objective", "sense": "maximize"}],
        }
    )
    bad_rep = run_pretest(bad_spec, method="sweep_1d", fluid=fluid)
    assert any(b.status == "FAIL" for b in bad_rep.boundary_checks)

    # Run full_factorial with pareto_only artifact export
    runner = StudyRunner(fluid=fluid)
    res1 = runner.run(spec, method="full_factorial", work_dir=tmp_path, persist_bundle=True)
    assert res1.n_total == 4 and res1.n_ok == 4
    assert res1.output_dir is not None
    out_dir = Path(res1.output_dir)
    assert (out_dir / "pareto_front.csv").is_file()
    assert (out_dir / "study_summary.json").is_file()
    assert (out_dir / "pareto_evals").is_dir()

    # Resume reuses cached JSONL records without re-running new evals
    log_file = out_dir / "eval_history.jsonl"
    size_before = log_file.stat().st_size
    res2 = runner.run(spec, method="full_factorial", work_dir=tmp_path, resume=True, persist_bundle=True)
    assert res2.n_ok == 4
    assert log_file.stat().st_size == size_before

    # Mixed NSGA-II
    res_nsga = runner.run(spec, method="nsga2", n_samples=6, seed=11)
    assert res_nsga.n_total == 6 and res_nsga.n_ok == 6


def test_target_pareto_dominance_and_metrics_registry() -> None:
    spec = OptimizationCaseSpec(
        name="target_test",
        base_config={},
        variables=(),
        responses=(
            ResponseSpec(name="k_eff", metric="neutronics.k_eff", kind="objective", sense="target", target_value=1.0),
            ResponseSpec(name="min_dnbr", metric="min_dnbr", kind="objective", sense="maximize"),
        ),
    )
    from pysubchannel.optimization.evaluator import EvaluationRecord

    recs = [
        EvaluationRecord("1", "OK", "", {}, {"k_eff": 1.001, "min_dnbr": 2.2}, {"neutronics.k_eff": 1.001, "min_dnbr": 2.2}, True, 0.1),
        EvaluationRecord("2", "OK", "", {}, {"k_eff": 1.020, "min_dnbr": 2.1}, {"neutronics.k_eff": 1.020, "min_dnbr": 2.1}, True, 0.1),
    ]
    pa = compute_pareto_analysis(spec, recs)
    assert pa.front_eval_ids == ("1",)
    assert pa.utopia_point["k_eff"] == 1.0

    flat = extract_all_metrics(extra_metrics={"neutronics.k_eff": 1.005, "min_dnbr": 2.0})
    r = resolve_responses(spec, flat, transform_target=True)
    assert math.isclose(r["k_eff"], 0.005, rel_tol=1e-12)


def test_unified_cli_and_gui_dakota_studio_endpoints(tmp_path: Path) -> None:
    # 1. CLI subcommands
    study_yaml = tmp_path / "cli_study.yaml"
    rc_init = root_cli_main(["dakota", "init", "bundle_linked", "-o", str(study_yaml)])
    assert rc_init == 0 and study_yaml.is_file()

    emb = tmp_path / "emb.yaml"
    emb.write_text(
        _bundle_ref_yaml("cli_emb")
        + "dakota:\n  name: cli_emb_opt\n  variables:\n    - name: mass_flux\n      type: stepped\n      target: operating.mass_flux\n      lower: 3000\n      upper: 3400\n      step: 400\n  responses:\n    - name: min_dnbr\n      metric: min_dnbr\n      kind: objective\n      sense: maximize\n  algorithm:\n    method: sweep_1d\n    samples: 2\n",
        encoding="utf-8",
    )
    assert root_cli_main(["dakota", "pretest", str(emb)]) == 0
    deck_out = tmp_path / "cli.in"
    assert root_cli_main(["dakota", "deck", str(emb), "-o", str(deck_out)]) == 0
    assert deck_out.is_file()
    assert dakota_cli_main(["--case", str(emb), "--pretest"]) == 0

    # 2. GUI HTTP endpoints for top-level Dakota master tab
    httpd = create_server(host="127.0.0.1", port=0, workdir=tmp_path)
    port = int(httpd.server_address[1])
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"{base}/") as resp:
            html = resp.read().decode("utf-8")
            assert 'data-master="dakota"' in html
            assert 'data-master="subchannel"' in html
            assert 'data-master="core"' in html
            assert 'data-master="coupling"' in html
            assert 'id="sidebar-dakota-panel"' in html
            assert 'id="welcome-version"' in html

        # Empty base_yaml fallback for universal mixed/linked variables
        empty_yaml_payload = {
            "name": "gui_empty_yaml_test",
            "universal": True,
            "base_yaml": "",
            "method": "nsga2",
            "dakota_method": "moga",
            "variables": [
                {
                    "name": "mass_flux",
                    "lower": 2600,
                    "upper": 4000,
                },
                {
                    "name": "mass_flux_step",
                    "type": "stepped",
                    "target": "operating.mass_flux",
                    "lower": 3000,
                    "upper": 3400,
                    "step": 400,
                },
                {
                    "name": "clad_mat",
                    "type": "dict",
                    "db_source": "materials.clad",
                    "values": ["zircaloy_4", "fecral"],
                },
            ],
            "objectives": [{"metric": "min_dnbr", "sense": "maximize", "weight": 1.0}],
        }
        for ep in ("/api/study/pretest", "/api/study/deck-preview"):
            req = Request(
                f"{base}{ep}",
                data=json.dumps(empty_yaml_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req) as resp:
                assert resp.status == 200
                data = json.loads(resp.read().decode("utf-8"))
                if ep.endswith("pretest"):
                    assert data["ready"] is True
                else:
                    assert "moga" in data["deck"]

        with urlopen(f"{base}/api/bootstrap") as resp:
            boot = json.loads(resp.read().decode("utf-8"))
            assert "dakota_wsl_available" in boot
            assert len(boot["dakota_algorithms"]) >= 15
            assert len(boot["dakota_metrics_catalog"]) >= 30
            assert "materials.clad" in boot["dakota_linked_presets"]

        study_payload = {
            "name": "gui_univ_test",
            "universal": True,
            "base_yaml": _bundle_ref_yaml("gui_ref"),
            "method": "sweep_1d",
            "dakota_method": "moga",
            "variables": [
                {"name": "clad_mat", "type": "dict", "db_source": "materials.clad", "values": ["zircaloy_4", "fecral"]}
            ],
            "objectives": [{"metric": "min_dnbr", "sense": "maximize", "weight": 1.0}],
        }
        for ep in ("/api/study/pretest", "/api/study/deck-preview"):
            req = Request(
                f"{base}{ep}",
                data=json.dumps(study_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if ep.endswith("pretest"):
                    assert data["ready"] is True
                else:
                    assert "moga" in data["deck"]
                    assert "string = 1" in data["deck"]

        # Direct start + apply test uses live job_id
        start_req = Request(
            f"{base}/api/study/start",
            data=json.dumps(study_payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(start_req) as resp:
            started = json.loads(resp.read().decode("utf-8"))
            job_id = started["job_id"]
        with urlopen(f"{base}/api/study/stream/{job_id}", timeout=30) as resp:
            for raw_ln in resp:
                ln = raw_ln.decode("utf-8").strip()
                if ln.startswith("data:") and '"done"' in ln:
                    break
        apply_req = Request(
            f"{base}/api/study/apply-design",
            data=json.dumps({"job_id": job_id}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(apply_req) as resp:
            applied = json.loads(resp.read().decode("utf-8"))
            assert "yaml" in applied
            assert applied["case_name"] == "gui_ref"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3.0)
