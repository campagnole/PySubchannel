"""Deterministic tests for Test Case 2B (VERA Problem 6, 17x17 PWR HFP) and 2nd validation suite."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pysubchannel.core.state import FluidTable2D
from pysubchannel.coupling import (
    detect_convergence_plateau,
    evaluate_hierarchical_convergence,
    extract_pin_cell_feedback,
    fold_full_pin_field_to_quarter,
    fold_full_subchannel_to_quarter,
    map_pin_power_w_to_session,
    unfold_quarter_pin_power_to_full,
)
from pysubchannel.io import SimulationInput, build_simulation
from pysubchannel.io.examples_catalog import resolve_example_path

REPO_ROOT = Path(__file__).resolve().parent.parent
TC2B_YAML = REPO_ROOT / "examples" / "multiphysics_coupling" / "test_case_2b_vera_p6_openmc.yaml"
TC2B_SCRIPT = REPO_ROOT / "examples" / "multiphysics_coupling" / "run_test_case_2b_vera_p6_openmc.py"
VERA_REF_JSON = REPO_ROOT / "validation" / "vera_p6" / "data" / "vera_p6_reference_dataset.json"
VERA_VALIDATE_SCRIPT = REPO_ROOT / "validation" / "vera_p6" / "scripts" / "validate_vera_p6.py"
OFFLINE_IAPWS_NPZ = REPO_ROOT / "validation" / "psbt" / "data" / "iapws_psbt_full.npz"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_ref_json() -> dict[str, Any]:
    return dict(json.loads(VERA_REF_JSON.read_text(encoding="utf-8")))


def _json_9x9(mat: list[list[float | None]]) -> np.ndarray:
    return np.array([[np.nan if v is None else float(v) for v in row] for row in mat], dtype=float)


def _quarter_mean(grid: np.ndarray) -> float:
    w = np.ones((9, 9), dtype=float)
    w[0, :] *= 0.5
    w[:, 0] *= 0.5
    m = ~np.isnan(grid)
    return float(np.sum(w[m] * grid[m]) / np.sum(w[m]))


def test_vera_p6_reference_dataset_integrity() -> None:
    """Validate integrity of embedded reference data (Tables + Figs. 4, 6, 7, 8, and 9)."""
    assert VERA_REF_JSON.is_file()
    ds = _load_ref_json()
    assert len(ds["keff_benchmarks"]) == 10
    assert ds["keff_primary_ref"] == pytest.approx(1.16424)
    assert len(ds["geometry"]["z_edges_rel_cm"]) == 50
    assert len(ds["geometry"]["z_centers_rel_cm"]) == 49
    assert sum(1 for g in ds["geometry"]["is_spacer_grid_level"] if g) == 7

    mc21_p = _json_9x9(ds["radial_pin_power_coupled_9x9"]["MC21_CTF"])
    v3a_p = _json_9x9(ds["radial_pin_power_vera3a_isothermal_9x9"]["VERA_KENO_V"])
    v3a_omc = _json_9x9(ds["radial_pin_power_vera3a_isothermal_9x9"]["OpenMC_standalone"])
    mc21_t = _json_9x9(ds["coolant_outlet_temp_c_9x9"]["MC21_CTF"])

    assert int(np.sum(~np.isnan(mc21_p))) == 72
    assert int(np.sum(~np.isnan(v3a_p))) == 72
    assert mc21_t.shape == (9, 9) and bool(np.all(np.isfinite(mc21_t)))
    assert abs(_quarter_mean(mc21_p) - 1.0) < 5.0e-4
    assert abs(_quarter_mean(v3a_p) - 1.0) < 5.0e-4
    v3a_diff_pct = 100.0 * (v3a_omc - v3a_p) / v3a_p
    assert float(np.nanmin(v3a_diff_pct)) >= -0.25
    assert float(np.nanmax(v3a_diff_pct)) <= +0.25
    assert ds["axial_fuel_temp_reference_fig9"]["is_digitized"] is True
    assert len(ds["axial_fuel_temp_reference_fig9"]["points"]) >= 12


def test_vera_p6_yaml_validates_exact_49_mesh_and_gate3_standalone() -> None:
    """Gate 3 standalone: exact 49-level mesh, conservation, 4-fold symmetry, and T_out within ±1.0 °C."""
    assert TC2B_YAML.is_file()
    for ref in ("multiphysics_coupling/test_case_2b_vera_p6_openmc", "test_case_2b_vera_p6_openmc"):
        assert resolve_example_path(ref) == TC2B_YAML.resolve()

    mod = _load_module("run_test_case_2b_vera_p6_openmc", TC2B_SCRIPT)
    z_vera_abs_m, _ = mod.build_vera_49_axial_edges_m()
    z_vera_rel_m = z_vera_abs_m - z_vera_abs_m[0]

    sim = SimulationInput.from_file(TC2B_YAML)
    assert sim.case.is_example is True
    assert sim.mode == "bundle"
    assert sim.bundle is not None and sim.bundle.n_rods == 17

    # Use embedded offline IAPWS-IF97 table when CoolProp is not installed (e.g., minimal CI)
    if importlib.util.find_spec("CoolProp") is None and OFFLINE_IAPWS_NPZ.is_file():
        built = build_simulation(
            sim,
            fluid_table=FluidTable2D.load_npz(OFFLINE_IAPWS_NPZ),
            fluid_source_label="iapws_offline_npz",
        )
    else:
        built = build_simulation(sim)
    sess = built.session
    assert sess.geom.n_ch == 324
    assert sess.geom.n_z == 49
    assert np.allclose(sess.geom.z_nodes, z_vera_rel_m, atol=1.0e-8, rtol=0.0)

    grid_cells = [int(z_idx) for z_idx in np.where(np.max(sess.geom.k_grid, axis=1) > 0.0)[0]]
    assert grid_cells == [0, 8, 15, 22, 29, 36, 43]

    metrics = sess.solve()
    assert bool(metrics["converged"])
    assert metrics["mass_balance_error"] < 1.0e-12
    assert metrics["energy_balance_error"] < 1.0e-11

    t_out_18_c = (sess.state.temperature[-1, :] - 273.15).reshape(18, 18)
    assert np.allclose(t_out_18_c, np.flipud(t_out_18_c), atol=1.0e-9)
    assert np.allclose(t_out_18_c, np.fliplr(t_out_18_c), atol=1.0e-9)
    # Published MC21/CTF table has residual MC statistical asymmetry ~3e-4 (=> ~3.5e-3 °C on diagonal)
    assert np.allclose(t_out_18_c, t_out_18_c.T, atol=1.0e-2)

    ds = _load_ref_json()
    ref_t = _json_9x9(ds["coolant_outlet_temp_c_9x9"]["MC21_CTF"])
    t_out_q = fold_full_subchannel_to_quarter(t_out_18_c)
    diff = t_out_q - ref_t
    assert float(np.max(np.abs(diff))) <= 1.0, f"Max T_out deviation: {np.max(np.abs(diff)):.3f} °C"


def test_quarter_unfold_fold_exact_conservation_and_symmetry() -> None:
    """9x9->17x17 unfolding (with boundary half-pins) conserves power exactly (< 1e-13)."""
    rng = np.random.default_rng(123)
    p_full_true = rng.uniform(0.5, 1.5, size=(5, 17, 17))
    # Apply 4-fold symmetrization
    p_sym = 0.25 * (
        p_full_true
        + p_full_true[:, ::-1, :]
        + p_full_true[:, :, ::-1]
        + p_full_true[:, ::-1, ::-1]
    )
    # Build quadrant with half-pin weights at qr=0 / qc=0 (1/4 at center)
    p_q = p_sym[:, 8:, 8:].copy()
    p_q[:, 0, :] *= 0.5
    p_q[:, :, 0] *= 0.5

    p_unfolded = unfold_quarter_pin_power_to_full(p_q, half_pin_boundary=True)
    assert p_unfolded.shape == (5, 17, 17)
    rel_err = abs(float(np.sum(p_unfolded)) - 4.0 * float(np.sum(p_q))) / float(np.sum(p_unfolded))
    assert rel_err < 1.0e-13
    assert np.allclose(p_unfolded, p_sym, rtol=1.0e-13, atol=1.0e-13)

    p_folded = fold_full_pin_field_to_quarter(p_unfolded)
    assert p_folded.shape == (5, 9, 9)
    assert np.allclose(p_folded, p_sym[:, 8:, 8:], rtol=1.0e-13, atol=1.0e-13)

    ch_18 = np.arange(18 * 18, dtype=float).reshape(18, 18)
    ch_sym = 0.25 * (ch_18 + np.flipud(ch_18) + np.fliplr(ch_18) + np.flipud(np.fliplr(ch_18)))
    ch_q = fold_full_subchannel_to_quarter(ch_sym)
    assert ch_q.shape == (9, 9)
    assert np.allclose(ch_q, ch_sym[9:, 9:], rtol=1.0e-13, atol=1.0e-13)


def test_guide_tube_feedback_active_mask_and_plateau_fallback() -> None:
    """Validate distinct GT radius, active-power renormalization, mask, and plateau detection."""
    sim = SimulationInput.from_file(TC2B_YAML)
    # Use embedded offline IAPWS-IF97 table when CoolProp is not installed (e.g., minimal CI)
    if importlib.util.find_spec("CoolProp") is None and OFFLINE_IAPWS_NPZ.is_file():
        built = build_simulation(
            sim,
            fluid_table=FluidTable2D.load_npz(OFFLINE_IAPWS_NPZ),
            fluid_source_label="iapws_offline_npz",
        )
    else:
        built = build_simulation(sim)
    sess = built.session

    # 1. Feedback uses GT radius (6.02 mm) at (8,8) -> different A_ov than a fuel rod (4.75 mm)
    sess.state.density[:, :] = 700.0
    sess.state.temperature[:, :] = 580.0
    sess.state.mass_flow[:, :] = 1000.0 * sess.geom.area[None, :]
    fb = extract_pin_cell_feedback(sess, doppler_formula="arnold_dannels")
    assert fb.t_cool_k.shape == (49, 17, 17)
    assert np.allclose(fb.rho_cool_kg_m3, 700.0, rtol=1.0e-12)

    # 2. renormalize_active_pins=True conserves power even with residual heating in GT/IT
    p_src = np.full((49, 17, 17), 100.0, dtype=float)
    p_src *= 17.67e6 / float(np.sum(p_src))
    q_rod, map_err = map_pin_power_w_to_session(
        sess,
        p_src,
        conservation_tol=1.0e-12,
        renormalize_active_pins=True,
    )
    assert map_err < 1.0e-12
    assert float(np.sum(q_rod[:, sess.guide_tube_mask])) == 0.0
    assert math.isclose(
        float(np.sum(q_rod * sess.geom.dz[:, None, None])),
        17.67e6,
        rel_tol=1.0e-12,
    )

    # 3. active_mask ignores guide tubes with artificial noise
    p0 = np.where(~sess.guide_tube_mask[None, :, :], 1000.0, 0.0)
    p1 = p0.copy()
    p1[:, sess.guide_tube_mask] = 99999.0  # must be ignored!
    tf0 = np.full_like(p0, 900.0)
    tc0 = np.full_like(p0, 580.0)
    rh0 = np.full_like(p0, 700.0)
    rep = evaluate_hierarchical_convergence(
        p_curr_w=p1,
        p_prev_w=p0,
        p_std_w=np.zeros_like(p0),
        t_fuel_curr=tf0,
        t_fuel_prev=tf0,
        t_cool_curr=tc0,
        t_cool_prev=tc0,
        rho_curr=rh0,
        rho_prev=rh0,
        k_eff_curr=1.16424,
        k_eff_prev=1.16424,
        active_mask=~sess.guide_tube_mask,
    )
    assert rep.rms_s == pytest.approx(0.0, abs=1.0e-12)
    assert rep.converged is True

    # 4. detect_convergence_plateau: accepts plateau and rejects growing oscillation
    assert detect_convergence_plateau(
        [0.050, 0.011, 0.0062, 0.0058],
        [8.0, 2.6, 2.1, 1.99],
        [0.12, 0.032, 0.020, 0.016],
        window=3,
    )
    assert not detect_convergence_plateau(
        [0.010, 0.006, 0.012],
        [2.0, 1.8, 1.7],
        [0.02, 0.018, 0.016],
        window=3,
    )


def test_vera_p6_xml_patching_quarter_and_full_y_flip(tmp_path: Path) -> None:
    """Updating VERA P6 `materials.xml` respects `r=16-ry`, GT/IT, OuterGap, and upper structures."""
    mod = _load_module("run_test_case_2b_vera_p6_openmc", TC2B_SCRIPT)
    n_z, n_pins = 2, 17
    fuel_ids = [[[0] * n_pins for _ in range(n_pins)] for _ in range(n_z)]
    cool_ids = [[[0] * n_pins for _ in range(n_pins)] for _ in range(n_z)]
    mat_elems: list[str] = []
    next_id = 1
    lat_fuel_id: dict[tuple[int, int, int], int] = {}

    for k in range(n_z):
        for r in range(n_pins):
            ry = (n_pins - 1) - r
            for c in range(n_pins):
                rx = c
                if not (r <= 8 and c >= 8):
                    continue
                cid = next_id
                next_id += 1
                cool_ids[k][ry][rx] = cid
                mat_elems.append(f'<material id="{cid}" temperature="565.0"><density value="0.743" units="g/cm3"/></material>')
                if (r, c) not in mod.GT_POSITIONS_17 and (r, c) != mod.IT_POSITION_17:
                    fid = next_id
                    next_id += 1
                    fuel_ids[k][ry][rx] = fid
                    lat_fuel_id[(k, r, c)] = fid
                    mat_elems.append(f'<material id="{fid}" temperature="565.0"/>')

    outer_ids = [next_id, next_id + 1]
    next_id += 2
    water_exit_id, he_plenum_id, zirc_act_id, zirc_up_id, inc_up_id, noz_id, plate_id = range(next_id, next_id + 7)
    for mid in (*outer_ids, water_exit_id, noz_id, plate_id):
        mat_elems.append(f'<material id="{mid}" temperature="565.0"><density value="0.743" units="g/cm3"/></material>')
    for mid in (he_plenum_id, zirc_act_id, zirc_up_id, inc_up_id):
        mat_elems.append(f'<material id="{mid}" temperature="565.0"/>')

    xml_path = tmp_path / "materials.xml"
    xml_path.write_text('<?xml version="1.0"?><materials>' + "".join(mat_elems) + "</materials>", encoding="utf-8")

    mat_map = {
        "fuel_ids": fuel_ids,
        "cool_ids": cool_ids,
        "outer_gap_ids": outer_ids,
        "water_exit_id": water_exit_id,
        "he_plenum_id": he_plenum_id,
        "zirc_active_id": zirc_act_id,
        "zirc_upper_id": zirc_up_id,
        "inc_upper_id": inc_up_id,
        "upper_nozzle_id": noz_id,
        "upper_plate_id": plate_id,
        "vf_ss_upper_noz": 0.2,
        "vf_ss_upper_plate": 0.5,
    }

    tf = np.full((n_z, n_pins, n_pins), 900.0)
    tf[:, 16, 16] = 1050.0  # ry=16 (+y), rx=16 (+x) => OpenMC r=0, c=16
    tc = np.full((n_z, n_pins, n_pins), 585.0)
    rho = np.full((n_z, n_pins, n_pins), 700.0)

    mod.update_vera_p6_materials_xml(
        xml_path,
        mat_map,
        t_fuel_eff_k=tf,
        t_cool_k=tc,
        rho_cool_kg_m3=rho,
        t_cool_inlet_k=565.0,
        rho_cool_inlet_kg_m3=743.0,
        t_cool_outlet_k=600.0,
        rho_cool_outlet_kg_m3=660.0,
    )
    by_id = {int(el.attrib["id"]): el for el in ET.parse(xml_path).getroot().findall("material")}
    assert math.isclose(float(by_id[lat_fuel_id[(0, 0, 16)]].attrib["temperature"]), 1050.0, abs_tol=1e-3)
    assert math.isclose(float(by_id[water_exit_id].attrib["temperature"]), 600.0, abs_tol=1e-3)
    w_dens = by_id[water_exit_id].find("density")
    assert w_dens is not None and math.isclose(float(w_dens.attrib["value"]), 0.660, abs_tol=1e-6)
    p_dens = by_id[plate_id].find("density")
    assert p_dens is not None and math.isclose(float(p_dens.attrib["value"]), 0.5 * 8.0 + 0.5 * 0.660, abs_tol=1e-6)
    assert math.isclose(float(by_id[outer_ids[0]].attrib["temperature"]), 585.0, abs_tol=1e-3)


def test_run_test_case_2b_surrogate_quarter_and_vera3a_end_to_end(tmp_path: Path) -> None:
    """End-to-end surrogate run (1/4 HFP + VERA 3A) produces all artifacts and loads in the GUI."""
    mod = _load_module("run_test_case_2b_vera_p6_openmc", TC2B_SCRIPT)

    v3a = mod.run_coupled_test_case_2b_vera_p6(
        run_dir=tmp_path / "vera3a",
        mode="vera3a",
        quarter_symmetry=True,
        openmc_backend="surrogate",
        verbose=False,
    )
    assert abs(v3a["radial_rel_diff_min_pct"]) < 1.0e-3
    assert abs(v3a["radial_rel_diff_max_pct"]) < 1.0e-3
    assert (tmp_path / "vera3a" / "vera3a_summary.json").is_file()

    run_dir = tmp_path / "coupled"
    summary = mod.run_coupled_test_case_2b_vera_p6(
        run_dir=run_dir,
        mode="coupled",
        quarter_symmetry=True,
        openmc_backend="surrogate",
        max_iterations=12,
        verbose=False,
    )
    assert summary["converged"] is True
    assert summary["mass_balance_error"] < 1.0e-12
    assert summary["energy_balance_error"] < 1.0e-11
    assert abs(summary["delta_keff_vs_mc21_ctf_pcm"]) < 25.0

    for rel in (
        "coupling_history.csv",
        "coupling_summary.json",
        "coupling_run.log",
        "coupled_fields_3d.npz",
        "test_case_2b_RES/checkpoint.npz",
        "test_case_2b_RES/manifest.json",
        "test_case_2b_RES/gui_result.json",
        "test_case_2b_RES/vtk/test_case_2b_subchannels.vtu",
        "test_case_2b_RES/vtk/test_case_2b_fuel_rods.vtu",
        "test_case_2b_RES/vtk/test_case_2b_paraview.vtm",
        "postprocess_inputs/neutronics_summary.json",
        "postprocess_inputs/radial_pin_power.csv",
        "postprocess_inputs/axial_pin_power.csv",
        "postprocess_inputs/coolant_outlet_temp.csv",
        "postprocess_inputs/axial_fuel_temp.csv",
        "postprocess_inputs/picard_convergence.csv",
    ):
        assert (run_dir / rel).is_file(), f"Missing artifact: {rel}"

    import ast
    import importlib.util

    if importlib.util.find_spec("matplotlib") is not None:
        assert (run_dir / "coupling_global_evolution.png").is_file()
        assert (run_dir / "test_case_2b_RES/coupling_global_evolution.png").is_file()

    rod_vtu_txt = (run_dir / "test_case_2b_RES/vtk/test_case_2b_fuel_rods.vtu").read_text(encoding="utf-8")
    for arr_name in (
        "pin_power_W",
        "pin_power_norm",
        "flux_thermal_n_cm2_s",
        "flux_fast_n_cm2_s",
        "flux_total_n_cm2_s",
        "fast_to_thermal_ratio",
    ):
        assert f'Name="{arr_name}"' in rod_vtu_txt

    with np.load(run_dir / "coupled_fields_3d.npz") as fnpz:
        assert "flux_thermal_n_m2_s" in fnpz and "flux_fast_n_m2_s" in fnpz

    with (run_dir / "coupling_history.csv").open(encoding="utf-8") as fh:
        h_rows = list(csv.DictReader(fh))
        assert len(h_rows) == summary["iterations"]
        for col in ("t_fuel_cl_max_k", "t_out_mixed_k", "void_out_avg", "power_rms_rel", "f_q"):
            assert col in h_rows[0]

    # Rendered OpenMC scripts compile and include the 2G UO2 pellet tally
    b_src = mod._render_build_vera_p6_coupled_py(
        quarter_symmetry=True, particles=100, batches=20, inactive=5, unique_active_materials=True
    )
    e_src = mod._render_extract_statepoint_py(quarter_symmetry=True, preferred_score="kappa-fission")
    ast.parse(b_src)
    ast.parse(e_src)
    assert "pin_fuel_flux_2g" in b_src and "MaterialFilter" in b_src and "0.625" in b_src
    assert "pin_fuel_flux_2g" in e_src and "flux_th_raw" in e_src

    with (run_dir / "postprocess_inputs/axial_pin_power.csv").open(encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == 49
    with (run_dir / "postprocess_inputs/coolant_outlet_temp.csv").open(encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == 81

    from pysubchannel.gui.service import SimulationService

    svc = SimulationService(workdir=run_dir, persist_state=False)
    loaded = svc.load_result_dir(run_dir)
    assert loaded["ok"] is True
    assert loaded["result"]["coupling"]["k_eff"] == pytest.approx(summary["k_eff"], rel=1e-9)

    (run_dir / "test_case_2b_RES/gui_result.json").unlink()
    rebuilt = svc.load_result_dir(run_dir / "test_case_2b_RES")
    assert rebuilt["ok"] is True
    assert rebuilt["result"]["summary"]["converged"] is True


def test_vera_p6_validation_suite_end_to_end(tmp_path: Path) -> None:
    """Run validate_vera_p6.py (matplotlib/pandas optional in CI), generating CSVs, PNGs, VTK, and REPORT.md."""
    pytest.importorskip("matplotlib")
    pytest.importorskip("pandas")
    val_mod = _load_module("validate_vera_p6", VERA_VALIDATE_SCRIPT)
    outdir = tmp_path / "val_out"
    rc = val_mod.main(["--mode", "surrogate", "--outdir", str(outdir)])
    assert rc == 0

    for rel in (
        "REPORT.md",
        "validation_metrics.json",
        "table01_keff_benchmark_comparison.csv",
        "table02_radial_pin_power_comparison.csv",
        "table03_axial_power_comparison.csv",
        "table04_coolant_outlet_temp_comparison.csv",
        "table05_axial_fuel_temp_comparison.csv",
        "table06_picard_convergence_history.csv",
        "table07_validation_summary_gate2b.csv",
        "table08_vera3a_isothermal_comparison.csv",
        "table09_standalone_th_gate3_outlet_temp.csv",
        "figures/fig01_picard_convergence.png",
        "figures/fig02_keff_benchmark_comparison.png",
        "figures/fig03_radial_pin_power_map.png",
        "figures/fig04_axial_pin_power_profile.png",
        "figures/fig05_coolant_outlet_temp_map.png",
        "figures/fig06_axial_fuel_temp_profile.png",
        "figures/fig07_vera3a_isothermal_pin_power.png",
        "figures/fig08_global_th_evolution.png",
        "vtk/test_case_2b_subchannels.vtu",
        "vtk/test_case_2b_fuel_rods.vtu",
        "vtk/test_case_2b_paraview.vtm",
    ):
        fpath = outdir / rel
        assert fpath.is_file() and fpath.stat().st_size > 0, f"Missing or empty output: {rel}"

    # Also verify regeneration via --run-dir on an already-executed folder
    outdir2 = tmp_path / "val_from_dir"
    rc2 = val_mod.main(["--run-dir", str(outdir / "coupled_work"), "--outdir", str(outdir2)])
    assert rc2 == 0
    assert (outdir2 / "figures/fig08_global_th_evolution.png").is_file()
    assert (outdir2 / "vtk/test_case_2b_fuel_rods.vtu").is_file()
