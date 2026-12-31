"""Acceptance tests for PySubchannel v0.6.0:
  1. Zero-hardcoding drop-in closure model registration (registry -> YAML -> Pydantic -> CLI -> GUI -> solver).
  2. Category signature & physical sanity conformance across all 14 ModelRegistry categories.
  3. End-to-end AI-friendly CLI workflow (`list-models`, `list-presets`, `schema`, `validate`, `run --dry-run/--json`, `RUN_NAME_XXXX_summary.json`).
  4. Public open-source repository hygiene checks.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pytest
from numba import njit

import pysubchannel
from pysubchannel.closures import ModelRegistry, register_model
from pysubchannel.closures.base import CLOSURE_CATEGORIES
from pysubchannel.config.schema import AssemblyPresetConfig
from pysubchannel.coupling import CouplingRegistry, register_coupling_adapter
from pysubchannel.gui.service import SimulationService
from pysubchannel.io.cli import main as cli_main
from pysubchannel.io.input_file import SimulationInput
from pysubchannel.io.runner import run_simulation_input

REPO_ROOT = Path(__file__).resolve().parent.parent


# ==================== 1. ZERO-HARDCODING DROP-IN MODEL TEST ====================


@njit(cache=True)
def _dummy_dropin_grid_loss(
    re: float,
    f_darcy: float,
    dh: float,
    cell_frac: float,
    strap_height: float,
    eps_struct: float,
    p3: float,
    p4: float,
    p5: float,
    p6: float,
    p7: float,
    p8: float,
    p9: float,
) -> float:
    return cell_frac * (2.5 + 1.0e4 / max(re, 1000.0))


@njit(cache=True)
def _dummy_dropin_htc(
    mass_flow: float,
    area: float,
    dh: float,
    mu: float,
    k_fluid: float,
    cp: float,
) -> float:
    return 12000.0


@njit(cache=True)
def _dummy_dropin_void(
    x: float,
    mass_flux: float,
    pressure: float,
    dh: float,
    rho_f: float,
    rho_g: float,
    mu_f: float,
    mu_g: float,
    sigma: float,
    gravity: float,
) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return 0.5 * x


def test_zero_hardcoding_drop_in_models_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Dynamically registering new @njit models wires them into every layer with zero code edits."""
    grid_name = "test_dropin_grid_v060"
    htc_name = "test_dropin_htc_v060"
    void_name = "test_dropin_void_v060"

    register_model(
        category="spacer_grid_loss",
        name=grid_name,
        display_name="Dummy Drop-In Grid Loss",
        description="Synthetic Re-dependent drop-in test spacer-grid model.",
        reference="Unit Test (v0.6.0)",
        re_dependent=True,
    )(_dummy_dropin_grid_loss)
    register_model(
        category="heat_transfer",
        name=htc_name,
        display_name="Dummy Drop-In HTC",
        description="Constant 12 kW/(m^2*K) drop-in convective HTC model.",
        reference="Unit Test (v0.6.0)",
    )(_dummy_dropin_htc)
    register_model(
        category="void_fraction",
        name=void_name,
        display_name="Dummy Drop-In Void",
        description="Linear alpha = 0.5 * x drop-in void fraction model.",
        reference="Unit Test (v0.6.0)",
    )(_dummy_dropin_void)

    try:
        # 1. Registry visibility
        assert ModelRegistry.has_model("spacer_grid_loss", grid_name)
        assert ModelRegistry.has_model("heat_transfer", htc_name)
        assert ModelRegistry.has_model("void_fraction", void_name)

        # 2. Pydantic v2 config validation accepts drop-in models dynamically
        preset = AssemblyPresetConfig(
            name="dropin_assy",
            n_rods=2,
            spacer_grids={"n_grids": 1, "loss_model": grid_name},
            solver={
                "heat_transfer_model": htc_name,
                "void_model": void_name,
            },
        )
        assert preset.solver["heat_transfer_model"] == htc_name
        assert preset.spacer_grids["loss_model"] == grid_name

        # 3. CLI list-models --json and schema --json expose drop-in models dynamically
        assert cli_main(["list-models", "--json"]) == 0
        lm_doc = json.loads(capsys.readouterr().out)
        assert grid_name in {m["name"] for m in lm_doc["models"]["spacer_grid_loss"]}
        assert htc_name in {m["name"] for m in lm_doc["models"]["heat_transfer"]}
        assert void_name in {m["name"] for m in lm_doc["models"]["void_fraction"]}

        assert cli_main(["schema", "--section", "solver", "--json"]) == 0
        solver_schema = json.loads(capsys.readouterr().out)
        assert htc_name in solver_schema["properties"]["heat_transfer_model"]["enum"]
        assert void_name in solver_schema["properties"]["void_model"]["enum"]

        assert cli_main(["schema", "--section", "spacer_grids", "--json"]) == 0
        sg_schema = json.loads(capsys.readouterr().out)
        assert grid_name in sg_schema["properties"]["loss_model"]["enum"]

        # 4. GUI bootstrap catalog exposes drop-in models dynamically
        gui = SimulationService(workdir=tmp_path, persist_state=False)
        boot = gui.get_bootstrap_payload()
        assert grid_name in {m["name"] for m in boot["models"]["spacer_grid_loss"]}
        assert htc_name in {m["name"] for m in boot["models"]["heat_transfer"]}
        assert void_name in {m["name"] for m in boot["models"]["void_fraction"]}

        # 5. YAML validation & live solver execution use the drop-in kernels directly
        base_yaml = """
case:
  name: dropin_baseline
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 1.5 m
  n_z: 8
spacer_grids:
  n_grids: 2
  loss_model: {grid_model}
  blockage_ratio: 0.20
  k_loss: 0.5
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3000.0
  t_inlet: 292 C
  q_rod_avg: 22 kW/m
fluid:
  source: analytic
fuel:
  enabled: true
solver:
  two_phase: true
  heat_transfer_model: {htc_model}
  void_model: {void_model}
  max_outer_iter: 120
  tol_pressure: 1.0e-7
  tol_enthalpy: 1.0e-7
outputs:
  vtk: false
"""
        sim_ref = SimulationInput.from_yaml(
            base_yaml.format(
                grid_model="direct",
                htc_model="dittus_boelter",
                void_model="chexal_lellouche",
            )
        )
        sim_drop = SimulationInput.from_yaml(
            base_yaml.format(
                grid_model=grid_name,
                htc_model=htc_name,
                void_model=void_name,
            )
        )

        res_ref = run_simulation_input(sim_ref, output_dir=None, save_bundle=False)
        res_drop = run_simulation_input(sim_drop, output_dir=None, save_bundle=False)

        assert res_drop.report.converged
        assert res_drop.report.mass_balance_error < 1.0e-12
        assert res_drop.report.energy_balance_error < 1.0e-11
        # Higher grid loss (K ~ 2.5 vs 0.5) strictly increases core pressure drop
        assert res_drop.report.delta_p_core_pa > res_ref.report.delta_p_core_pa
        # Lower constant HTC (12 kW/(m^2*K) vs Dittus-Boelter ~40 kW/(m^2*K)) strictly raises clad temp
        assert res_drop.report.max_t_clad_outer_k > res_ref.report.max_t_clad_outer_k
    finally:
        ModelRegistry.unregister("spacer_grid_loss", grid_name)
        ModelRegistry.unregister("heat_transfer", htc_name)
        ModelRegistry.unregister("void_fraction", void_name)


# ==================== 2. ALL-CATEGORIES SIGNATURE & SANITY CONFORMANCE ====================


def test_all_registered_models_metadata_and_physical_conformance() -> None:
    """Every registered model across all 14 categories satisfies metadata, @njit, and SI sanity contracts."""
    ModelRegistry.ensure_discovered()
    categories = ModelRegistry.list_categories()
    assert set(CLOSURE_CATEGORIES.keys()) <= set(categories)

    # Representative PWR SI operating state (15.5 MPa saturated/subcooled water)
    p = 15.5e6
    g = 3200.0
    dh = 0.0118
    area = 8.8e-5
    m_dot = g * area
    rho_f = 594.0
    rho_g = 102.0
    mu_f = 7.0e-5
    mu_g = 2.3e-5
    k_f = 0.45
    cp_f = 8950.0
    h_fg = 966.0e3
    h_f = 1.63e6
    h_in = 1.30e6
    sigma = 0.0046
    grav = 9.81
    q_flux = 6.0e5
    re = g * dh / mu_f

    total_checked = 0
    for cat in categories:
        metas = ModelRegistry.get_metadata(cat)
        assert len(metas) >= 1, f"Category '{cat}' has no registered models."
        for meta in metas:
            total_checked += 1
            assert meta.category == cat
            assert meta.name and meta.name == meta.name.lower()
            assert meta.display_name.strip()
            assert meta.description.strip()
            assert callable(meta.kernel)
            assert isinstance(meta.params_schema, tuple)

            k = meta.kernel
            if cat == "friction":
                val = float(k(re))
                assert math.isfinite(val) and 0.001 < val < 0.5, f"{cat}/{meta.name}: {val}"
            elif cat == "heat_transfer":
                val = float(k(m_dot, area, dh, mu_f, k_f, cp_f))
                assert math.isfinite(val) and val > 0.0, f"{cat}/{meta.name}: {val}"
            elif cat == "boiling_heat_transfer":
                val = float(k(q_flux, p))
                assert math.isfinite(val) and val >= 0.0, f"{cat}/{meta.name}: {val}"
            elif cat == "void_fraction":
                a0 = float(k(0.0, g, p, dh, rho_f, rho_g, mu_f, mu_g, sigma, grav))
                a1 = float(k(0.15, g, p, dh, rho_f, rho_g, mu_f, mu_g, sigma, grav))
                assert a0 == pytest.approx(0.0, abs=1e-12)
                assert math.isfinite(a1) and 0.0 <= a1 <= 1.0, f"{cat}/{meta.name}: {a1}"
            elif cat == "subcooled_boiling":
                x_true = float(k(-0.02, q_flux, g, p, dh, rho_f, cp_f, mu_f, k_f, h_fg))
                assert math.isfinite(x_true) and 0.0 <= x_true <= 1.0
            elif cat == "two_phase_friction":
                phi2 = float(k(0.10, g, dh, rho_f, rho_g, mu_f, mu_g))
                assert math.isfinite(phi2) and phi2 >= 1.0
            elif cat == "two_phase_mixing":
                th = float(k(0.10, g, dh, rho_f, rho_g, mu_f, grav, 5.0))
                assert math.isfinite(th) and th >= 1.0
            elif cat == "void_drift":
                dh_sym = float(k(0.2, 0.2, g, g, h_f, h_f, rho_f, rho_g, h_fg, 1.4))
                dh_asym = float(k(0.3, 0.1, g, g, h_f, h_f, rho_f, rho_g, h_fg, 1.4))
                assert math.isfinite(dh_sym) and abs(dh_sym) < 1e-12
                assert math.isfinite(dh_asym)
            elif cat == "chf":
                q_chf, f_g = k(p, g, 0.05, -0.34, dh, h_f, h_in, q_flux, False, 1.0, 1.0, False, 0.019, 0.0)
                assert math.isfinite(float(q_chf)) and float(q_chf) > 0.0
                assert math.isfinite(float(f_g)) and float(f_g) > 0.0
            elif cat == "spacer_grid_loss":
                k_val = float(k(re, 0.015, dh, 1.0, 0.038, 0.22, 0.85, 0.04, 0.06, 0.436, 1.0, 0.8, 0.5))
                assert math.isfinite(k_val) and k_val >= 0.0
            elif cat == "spacer_grid_mixing":
                m_val = float(k(0.05, dh, 0.20, 0.436, 1.0))
                assert math.isfinite(m_val) and m_val >= 0.0
            elif cat == "spacer_grid_htc":
                nu_r = float(k(0.05, dh, 0.22, 0.08, 0.436))
                assert math.isfinite(nu_r) and nu_r >= 1.0
            elif cat == "nozzle_blockage":
                assert float(k(0.0)) == pytest.approx(0.0, abs=1e-12)
                kb = float(k(0.35))
                assert math.isfinite(kb) and kb > 0.0
            elif cat == "nozzle_spider":
                fs = float(k(0.5, 0.15))
                assert math.isfinite(fs) and 0.0 <= fs <= 1.0
            else:
                pytest.fail(f"Unhandled closure category in conformance test: '{cat}'")

    assert total_checked >= 25


# ==================== 3. AI INPUT & RUN FACILITATION E2E CLI TEST ====================


def test_ai_cli_discovery_validation_dry_run_and_summary_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify full agent-friendly CLI contract with --json, --dry-run, and RUN_NAME_XXXX_summary.json."""
    # 3.1 list-models --json
    assert cli_main(["list-models", "--json"]) == 0
    lm = json.loads(capsys.readouterr().out)
    assert lm["status"] == "ok"
    assert lm["pysubchannel_version"] == "0.6.0"
    assert len(lm["categories"]) == 14
    assert "chexal_lellouche" in {m["name"] for m in lm["models"]["void_fraction"]}

    assert cli_main(["list-models", "--category", "unknown_cat_xyz", "--json"]) == 2
    lm_err = json.loads(capsys.readouterr().out)
    assert lm_err["status"] == "error"
    assert "available_categories" in lm_err

    # 3.2 list-presets --json
    assert cli_main(["list-presets", "--workdir", str(tmp_path), "--json"]) == 0
    lp = json.loads(capsys.readouterr().out)
    assert lp["status"] == "ok"
    assert {"assemblies", "full_cores", "couplings", "spacer_grids"} <= set(lp["presets"].keys())
    assert "pwr_3x3_standard" in {p["id"] for p in lp["presets"]["assemblies"]}

    assert cli_main(["list-presets", "--category", "bad_preset_cat", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "error"

    # 3.3 schema --json (full + section + invalid section)
    assert cli_main(["schema", "--json"]) == 0
    full_schema = json.loads(capsys.readouterr().out)
    assert full_schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert "solver" in full_schema["properties"]
    assert "x-registered-models" in full_schema

    assert cli_main(["schema", "--section", "solver", "--json"]) == 0
    solver_schema = json.loads(capsys.readouterr().out)
    assert "mcadams" in solver_schema["properties"]["friction_model"]["enum"]
    assert "epri" in solver_schema["properties"]["chf_model"]["enum"]

    assert cli_main(["schema", "--section", "nonexistent_section_xyz", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "error"

    # 3.4 validate --json on all 4 starter templates
    templates_dir = REPO_ROOT / "examples" / "templates"
    for tpl_name in (
        "standalone_assembly.yaml",
        "full_reactor.yaml",
        "preset_based_run.yaml",
        "coupling_openmc.yaml",
    ):
        tpl_path = templates_dir / tpl_name
        assert tpl_path.is_file()
        assert cli_main(["validate", str(tpl_path), "--json"]) == 0
        v_ok = json.loads(capsys.readouterr().out)
        assert v_ok["status"] == "ok"
        if tpl_name == "preset_based_run.yaml":
            assert any("pwr_3x3_standard" in p for p in v_ok["presets_merged"])

    # 3.5 validate <bad.yaml> --json returns exit 2 and pinpoint field-level JSON errors
    bad_yaml = tmp_path / "bad_case.yaml"
    bad_yaml.write_text(
        """
geometry:
  type: bundle
  n_rods: 2
  pitch: 10.0 mm
  rod_diameter: 12.0 mm
  height: 1.5 m
  n_z: 6
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3000.0
  t_inlet: 290 C
  q_rod_avg: 18 kW/m
solver:
  void_model: invalid_void_xyz
""",
        encoding="utf-8",
    )
    assert cli_main(["validate", str(bad_yaml), "--json"]) == 2
    v_bad = json.loads(capsys.readouterr().out)
    assert v_bad["status"] == "error"
    err_paths = {e["path"] for e in v_bad["errors"]}
    assert "solver.void_model" in err_paths
    assert any("rod_diameter" in p for p in err_paths)

    # 3.6 run <good.yaml> --dry-run --json compiles RUN_NAME_full_input_XXXX.yaml without solving
    good_yaml = tmp_path / "fast_bundle.yaml"
    good_yaml.write_text(
        """
case:
  name: fast_bundle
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
  t_inlet: 292 C
  q_rod_avg: 18 kW/m
fluid:
  source: analytic
fuel:
  enabled: true
solver:
  two_phase: true
  max_outer_iter: 120
  tol_pressure: 1.0e-7
  tol_enthalpy: 1.0e-7
outputs:
  vtk: false
""",
        encoding="utf-8",
    )
    out_dir = tmp_path / "cli_runs"
    assert cli_main(["run", str(good_yaml), "--dry-run", "-o", str(out_dir), "--json"]) == 0
    dry_doc = json.loads(capsys.readouterr().out)
    assert dry_doc["status"] == "dry_run_ok"
    assert dry_doc["run_number"] == "0001"
    resolved_dry = Path(dry_doc["paths"]["resolved_input"])
    assert resolved_dry.is_file()
    assert resolved_dry.name == "fast_bundle_full_input_0001.yaml"
    assert not (out_dir / "fast_bundle_0001.log").exists()

    # 3.7 run <good.yaml> --json runs non-interactively and writes RUN_NAME_XXXX_summary.json
    assert cli_main(["run", str(good_yaml), "-o", str(out_dir), "--json"]) == 0
    run_doc = json.loads(capsys.readouterr().out)
    assert run_doc["status"] == "ok"
    assert run_doc["run_number"] == "0002"
    summary_file = Path(run_doc["paths"]["summary_json"])
    assert summary_file.is_file()
    assert summary_file.name == "fast_bundle_0002_summary.json"
    disk_summary: dict[str, Any] = json.loads(summary_file.read_text(encoding="utf-8"))
    assert disk_summary["status"] == "ok"
    assert disk_summary["convergence"]["converged"] is True
    assert disk_summary["convergence"]["mass_balance_error"] < 1.0e-12
    assert disk_summary["convergence"]["energy_balance_error"] < 1.0e-11
    integ = disk_summary["integral_results"]
    assert integ["delta_p_core_pa"] > 0.0
    assert integ["t_out_mixed_k"] > 565.0
    assert integ["max_t_clad_outer_k"] > integ["t_out_mixed_k"]
    assert integ["max_t_fuel_centerline_k"] > integ["max_t_clad_outer_k"]
    assert integ["min_dnbr"] > 1.0

    # 3.8 Failing run still writes RUN_NAME_XXXX_summary.json with status == "error"
    fail_yaml = tmp_path / "boiling_inlet_fail.yaml"
    fail_yaml.write_text(
        good_yaml.read_text(encoding="utf-8").replace("t_inlet: 292 C", "t_inlet: 380 C"),
        encoding="utf-8",
    )
    rc_fail = cli_main(["run", str(fail_yaml), "-o", str(out_dir), "--json"])
    assert rc_fail != 0
    fail_doc = json.loads(capsys.readouterr().out)
    assert fail_doc["status"] == "error"
    assert fail_doc["error"]
    fail_summary = Path(fail_doc["paths"]["summary_json"])
    assert fail_summary.is_file()
    assert json.loads(fail_summary.read_text(encoding="utf-8"))["status"] == "error"


# ==================== 4. PUBLIC OSS HYGIENE CHECK ====================


def test_public_oss_hygiene_v060() -> None:
    """Verify single-source-of-truth v0.6.0, purged legacy artifacts, and zero hardcoded local paths."""
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m_ver = re.search(r'(?m)^version\s*=\s*"([^"]+)"\s*$', pyproject_text)
    assert m_ver is not None, "Could not find project version in pyproject.toml"
    assert m_ver.group(1) == "0.6.0"
    assert pysubchannel.__version__ == "0.6.0"

    # Purged legacy & publication artifacts must not exist
    for removed_rel in (
        "docs/PUBLICATION_STRATEGY.md",
        "docs/PUBLICATION_STRATEGY_pt.md",
        "docs/PLAN_V0_5_0_COUPLING.md",
        "docs/PLAN_V0_5_0_COUPLING_pt.md",
        "docs/AUDIT_TRACEABILITY_MATRIX.md",
        "spacer-grid-analyzer",
        "benchmarks/cpc_paper",
        "validation/psbt/results/v0.2.0",
        "validation/psbt/results/v0.2.5",
        "validation/psbt/results/v0.3.0",
    ):
        assert not (REPO_ROOT / removed_rel).exists(), f"Purged artifact still present: {removed_rel}"

    # Runtime logs and generated run artifacts must be gitignored
    gitignore_lines = {
        line.strip()
        for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    }
    assert "logs/" in gitignore_lines
    assert "*.log" in gitignore_lines

    # Required v0.6.0 public OSS & AI navigation docs must exist
    for required_rel in (
        "AGENTS.md",
        "CONTRIBUTING.md",
        "README.md",
        "README_pt.md",
        "CHANGELOG.md",
        "CHANGELOG_pt.md",
        "src/pysubchannel/closures/README.md",
        "examples/INPUT_GUIDE.md",
        "validation/psbt/results/v0.4.0/REPORT.md",
    ):
        assert (REPO_ROOT / required_rel).is_file(), f"Missing required OSS doc: {required_rel}"

    # Zero hardcoded local machine paths across src/, examples/, and top-level docs
    forbidden_paths = ("d:\\trab", "d:/trab", "c:\\users\\acamp", "c:/users/acamp")
    scan_files = [
        *(REPO_ROOT / "src" / "pysubchannel").rglob("*.py"),
        *(REPO_ROOT / "examples").rglob("*.yaml"),
        REPO_ROOT / "README.md",
        REPO_ROOT / "README_pt.md",
        REPO_ROOT / "AGENTS.md",
        REPO_ROOT / "CONTRIBUTING.md",
    ]
    for fpath in scan_files:
        text_low = fpath.read_text(encoding="utf-8", errors="ignore").lower()
        for bad in forbidden_paths:
            assert bad not in text_low, f"Hardcoded local path '{bad}' found in {fpath}"


def test_modular_coupling_registry_and_drop_in_adapter(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify per-code coupling subpackages auto-discover and accept drop-in adapters cleanly."""
    CouplingRegistry.ensure_discovered()
    adapters = CouplingRegistry.list_adapters()
    assert {"openmc", "serpent", "precice", "fmi", "four_way"} <= set(adapters)

    # Verify CLI `coupling status --json` reflects registered adapters
    assert cli_main(["coupling", "status", "--json"]) == 0
    status_doc = json.loads(capsys.readouterr().out)
    assert status_doc["status"] == "ok"
    assert {"openmc", "serpent", "precice", "fmi", "four_way"} <= {
        a["name"] for a in status_doc["adapters"]
    }

    # Verify dynamic drop-in registration wires into CouplingRegistry, schema, and YAML validation
    dummy_name = "test_dropin_code_v060"

    @register_coupling_adapter(
        name=dummy_name,
        display_name="Dummy Drop-In Code",
        domain="neutronics",
        description="Synthetic drop-in coupling adapter for v0.6.0 testing.",
        package="pysubchannel.coupling.test_dropin",
    )
    class _DummyCoupler:
        pass

    try:
        assert CouplingRegistry.has_adapter(dummy_name)
        assert cli_main(["schema", "--section", "coupling", "--json"]) == 0
        cp_schema = json.loads(capsys.readouterr().out)
        assert dummy_name in cp_schema["properties"]["mode"]["enum"]

        sim = SimulationInput.from_yaml(
            f"""
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 1.5 m
  n_z: 4
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3000.0
  t_inlet: 292 C
  q_rod_avg: 18 kW/m
coupling:
  mode: {dummy_name}
"""
        )
        assert sim.coupling is not None
        assert sim.coupling.mode == dummy_name
    finally:
        CouplingRegistry.unregister(dummy_name)
