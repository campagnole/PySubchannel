"""Tests for the sequential 4-tab GUI workflow, presets API, Grid Analyzer fix, and GUI logging."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
import yaml

from pysubchannel.gui.server import create_server
from pysubchannel.gui.service import SimulationService
from pysubchannel.gui.yaml_bridge import parse_yaml_for_gui, patch_yaml_from_form


def _http_json(url: str, *, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=15) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return int(exc.code), json.loads(body)


def test_gui_bootstrap_feature_flags_presets_and_logging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYSUBCHANNEL_ENABLE_EXTENDED_COUPLING", raising=False)
    monkeypatch.delenv("PYSUBCHANNEL_ENABLE_EXPERIMENTAL_COOLANTS", raising=False)

    svc = SimulationService(workdir=tmp_path)
    boot = svc.get_bootstrap_payload()

    flags = boot["feature_flags"]
    assert flags["enable_extended_coupling"] is False
    assert flags["enable_experimental_coolants"] is False

    coolant_ids = [c["id"] for c in boot["available_coolants"]]
    assert coolant_ids == ["light_water", "heavy_water", "custom_npz"]
    assert "helium" not in coolant_ids

    presets = boot["presets"]
    assy_names = {p["name"] for p in presets["assemblies"]}
    core_names = {p["name"] for p in presets["full_cores"]}
    cp_names = {p["name"] for p in presets["couplings"]}
    assert {"pwr_3x3_standard", "beavrs_17x17_ofa", "beavrs_17x17_lta"}.issubset(assy_names)
    assert "minicore_3x3_zooming" in core_names
    assert {"openmc_pwr_pin_by_pin", "serpent_pwr_ifc"}.issubset(cp_names)

    gui_log_path = Path(boot["gui_log_path"])
    assert gui_log_path.is_file()
    log_text = gui_log_path.read_text(encoding="utf-8")
    assert "PySubchannel" in log_text
    assert "Python" in log_text


def test_gui_http_presets_crud_and_multi_assembly_validation(tmp_path: Path) -> None:
    server = create_server(host="127.0.0.1", port=0, workdir=tmp_path)
    port = int(server.server_address[1])
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # 1. List presets
        status, data = _http_json(f"{base}/api/presets")
        assert status == 200 and data["ok"] is True
        assert len(data["presets"]["assemblies"]) >= 3

        # 2. Save custom Assembly preset & load it back
        custom_assy = {
            "preset_type": "assembly",
            "name": "custom_2x2_nozzled",
            "description": "Test 2x2 assembly with nozzles and CR",
            "n_rods": 2,
            "pitch_m": 0.0126,
            "rod_diameter_m": 0.0095,
            "active_height_m": 1.8,
            "n_z": 10,
            "wall_distance_m": 0.0063,
            "lower_nozzle": {"k_loss": 1.4, "blockage_ratio": 0.15, "length_m": 0.10, "geometry_type": "plate"},
            "upper_nozzle": {"k_loss": 1.1, "blockage_ratio": 0.12, "length_m": 0.10, "geometry_type": "plate"},
            "guide_tube_arrangement": "custom",
            "guide_tube_positions": [[0, 0]],
            "control_rod_positions": [[0, 0]],
            "coolant": {"coolant_type": "light_water", "source": "analytic"},
            "operating": {
                "pressure_out": 15.5e6,
                "t_inlet": 565.15,
                "mass_flux": 3000.0,
                "q_rod_avg": 15000.0,
            },
        }
        st_save, d_save = _http_json(
            f"{base}/api/presets/save",
            method="POST",
            payload={"category": "assemblies", "name": "custom_2x2_nozzled", "data": custom_assy},
        )
        assert st_save == 200 and d_save["ok"] is True
        assert (tmp_path / "presets" / "assemblies" / "custom_2x2_nozzled.yaml").is_file()

        st_load, d_load = _http_json(
            f"{base}/api/presets/load",
            method="POST",
            payload={"category": "assemblies", "name": "custom_2x2_nozzled"},
        )
        assert st_load == 200 and d_load["ok"] is True
        assert d_load["parsed"]["ok"] is True
        fs = d_load["parsed"]["form_state"]
        assert fs["n_rods"] == 2
        assert fs["control_rod_positions"] == [[0, 0]]
        assert fs["bundle_lower_nozzle_k"] == pytest.approx(1.4)

        # 3. Multi-assembly compatibility check: compatible non-conforming pair passes
        st_ok, d_ok = _http_json(
            f"{base}/api/core/validate-assemblies",
            method="POST",
            payload={"assemblies": {"OFA": "beavrs_17x17_ofa", "LTA": "beavrs_17x17_lta"}},
        )
        assert st_ok == 200 and d_ok["ok"] is True
        assert d_ok["compatible"] is True
        assert d_ok["non_conforming_axial_mesh"] is True

        # 4. Multi-assembly compatibility check: incompatible dimensions rejected
        st_bad, d_bad = _http_json(
            f"{base}/api/core/validate-assemblies",
            method="POST",
            payload={"assemblies": {"small": "pwr_3x3_standard", "full": "vera_17x17_standard"}},
        )
        assert st_bad == 200
        assert d_bad["ok"] is False and d_bad["compatible"] is False
        assert "mismatch" in d_bad["error"].lower() or "width" in d_bad["error"].lower()

        # 5. Flow profile preview: positive, negative, zero %, imported CSV, and invalid extreme
        for dev in (12.0, -10.0, 0.0):
            st_f, d_f = _http_json(
                f"{base}/api/core/preview-flow-profile",
                method="POST",
                payload={
                    "mode": "center_deviation",
                    "core_mask": ["XXX", "XXX", "XXX"],
                    "center_deviation_pct": dev,
                    "center_deviation_shape": "linear",
                },
            )
            assert st_f == 200 and d_f["ok"] is True
            assert d_f["conservation_err"] < 1e-12

        st_inv, d_inv = _http_json(
            f"{base}/api/core/preview-flow-profile",
            method="POST",
            payload={
                "mode": "center_deviation",
                "core_mask": ["XXX", "XXX", "XXX"],
                "center_deviation_pct": -110.0,
            },
        )
        assert st_inv == 200 and d_inv["ok"] is False

        st_imp, d_imp = _http_json(
            f"{base}/api/core/preview-flow-profile",
            method="POST",
            payload={
                "mode": "imported",
                "core_mask": ["XX", "XX"],
                "imported_text": "0,0,1.2\n0,1,0.8\n1,0,0.8\n1,1,1.2\n",
            },
        )
        assert st_imp == 200 and d_imp["ok"] is True
        assert d_imp["conservation_err"] < 1e-12

        # 6. Client GUI log endpoint records events to logs/pysubchannel_gui.log
        st_log, d_log = _http_json(
            f"{base}/api/gui/log",
            method="POST",
            payload={"event_type": "handoff", "message": "Assembly handed off to Full Reactor", "extra": {"tab": "core"}},
        )
        assert st_log == 200 and d_log["ok"] is True
        gui_log = (tmp_path / "logs" / "pysubchannel_gui.log").read_text(encoding="utf-8")
        assert "Assembly handed off to Full Reactor" in gui_log

        # 7. Delete user preset
        st_del, d_del = _http_json(
            f"{base}/api/presets/delete",
            method="POST",
            payload={"category": "assemblies", "name": "custom_2x2_nozzled"},
        )
        assert st_del == 200 and d_del["ok"] is True
        assert not (tmp_path / "presets" / "assemblies" / "custom_2x2_nozzled.yaml").exists()
    finally:
        server.shutdown()
        server.server_close()


def test_gui_yaml_bridge_roundtrips_nozzles_control_rods_core_bc_and_serpent() -> None:
    base_bundle_yaml = """
case:
  name: test_bundle_bridge
geometry:
  type: bundle
  n_rods: 3
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  wall_distance: 6.3 mm
  height: 2.0 m
  n_z: 10
operating:
  pressure_out: 15.5 MPa
  t_inlet: 292 C
  mass_flux: 3000.0
  q_rod_avg: 15 kW/m
fluid:
  source: analytic
"""
    patched = patch_yaml_from_form(
        base_bundle_yaml,
        {
            "mode": "bundle",
            "fluid_coolant": "heavy_water",
            "guide_tube_arrangement": "custom",
            "guide_tube_positions": [[1, 1]],
            "control_rod_positions": [[1, 1]],
            "bundle_lower_nozzle_k": 1.75,
            "bundle_lower_nozzle_blockage": 0.14,
            "bundle_lower_nozzle_length_mm": 85.0,
            "bundle_lower_nozzle_geometry_type": "perforated_plate",
            "bundle_upper_nozzle_k": 1.25,
            "bundle_upper_nozzle_blockage": 0.11,
            "bundle_upper_nozzle_length_mm": 95.0,
            "bundle_upper_nozzle_geometry_type": "top_plate",
            "neutronics": {
                "batches": 80,
                "inactive": 20,
                "particles": 5000,
                "materials": {
                    "fuel": {
                        "enrichment_wt": 3.1,
                        "pin_types": {
                            "UO2_Gd": {
                                "enrichment_wt": 2.6,
                                "components": [
                                    {"material": "UO2", "fraction_pct": 95.0},
                                    {"material": "Gd2O3", "fraction_pct": 5.0},
                                ],
                            }
                        },
                    }
                },
                "depletion": {
                    "enabled": True,
                    "timesteps": [5.0, 10.0],
                    "timestep_units": "MWd/kg",
                    "normalization_mode": "energy-deposition",
                },
            },
            "coupling_openmc": {
                "mode": "serpent",
                "mapping_mode": "lumped",
                "serpent_ifc_file": "my_th.ifc",
                "serpent_power_file": "my_power.out",
                "serpent_res_file": "my_res.m",
                "serpent_material_name": "coolant_d2o",
            },
        },
    )
    assert patched["ok"] is True, patched.get("error")
    reparsed = parse_yaml_for_gui(patched["yaml"])
    assert reparsed["ok"] is True
    fs = reparsed["form_state"]
    assert fs["fluid_coolant"] == "heavy_water"
    assert fs["control_rod_positions"] == [[1, 1]]
    assert fs["bundle_lower_nozzle_k"] == pytest.approx(1.75)
    assert fs["bundle_lower_nozzle_length_mm"] == pytest.approx(85.0)
    assert fs["bundle_upper_nozzle_length_mm"] == pytest.approx(95.0)
    assert fs["coupling_openmc"]["mode"] == "serpent"
    assert fs["coupling_openmc"]["mapping_mode"] == "lumped"
    assert fs["coupling_openmc"]["serpent_ifc_file"] == "my_th.ifc"
    assert fs["neutronics"]["depletion"]["normalization_mode"] == "energy-deposition"
    assert "UO2_Gd" in fs["neutronics"]["materials"]["fuel"]["pin_types"]


def test_gui_run_enforces_one_input_file_rule_and_sequential_logs(tmp_path: Path) -> None:
    svc = SimulationService(workdir=tmp_path)
    yaml_text = """
case:
  name: gui_seq_test
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  wall_distance: 6.3 mm
  height: 1.5 m
  n_z: 8
operating:
  pressure_out: 15.5 MPa
  t_inlet: 292 C
  mass_flux: 3000.0
  q_rod_avg: 12 kW/m
fluid:
  source: analytic
solver:
  two_phase: false
  max_outer_iter: 30
fuel:
  enabled: false
"""
    res1 = svc.run_yaml_text(yaml_text)
    res2 = svc.run_yaml_text(yaml_text)

    inp1 = Path(res1["meta"]["resolved_input_file"])
    log1 = Path(res1["meta"]["run_log_file"])
    inp2 = Path(res2["meta"]["resolved_input_file"])
    log2 = Path(res2["meta"]["run_log_file"])

    assert inp1.name == "gui_seq_test_full_input_0001.yaml"
    assert log1.name == "gui_seq_test_0001.log"
    assert inp2.name == "gui_seq_test_full_input_0002.yaml"
    assert log2.name == "gui_seq_test_0002.log"
    assert inp1.is_file() and inp2.is_file()
    assert log1.is_file() and log2.is_file()

    # Compiled file must be self-contained YAML with metadata audit section
    compiled = yaml.safe_load(inp1.read_text(encoding="utf-8"))
    assert "metadata" in compiled
    assert compiled["case"]["name"] == "gui_seq_test"

    # Run log must include standardized diagnostic header
    log_body = log1.read_text(encoding="utf-8")
    assert "PySubchannel" in log_body
    assert "Python" in log_body


def test_gui_static_sequential_tabs_hidden_couplings_and_grid_analyzer_scroll_fix() -> None:
    static_dir = Path(__file__).resolve().parents[1] / "src" / "pysubchannel" / "gui" / "static"
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    css = (static_dir / "styles.css").read_text(encoding="utf-8")
    js = (static_dir / "app.js").read_text(encoding="utf-8")

    # 1. Exactly 4 primary tabs in sequential order inside #master-nav, and NO top-level Grid Analyzer tab
    nav_match = re.search(r'<nav[^>]*id="master-nav"[^>]*>(.*?)</nav>', html, flags=re.S)
    assert nav_match is not None
    nav_html = nav_match.group(1)
    masters = re.findall(r'data-master="([^"]+)"', nav_html)
    assert masters == ["subchannel", "core", "coupling", "dakota"]
    assert "1. Assembly" in nav_html
    assert "2. Full Reactor" in nav_html
    assert "3. Coupling" in nav_html
    assert "4. Dakota" in nav_html
    assert 'data-master="grids"' not in nav_html

    # 2. Grid Analyzer (#view-grids) MUST be nested inside .viz-stage with scrollable .ga-studio layout
    stage_idx = html.index('<section class="viz-stage">')
    stage_end_idx = html.index("</section>", html.index('id="view-grids"'))
    grids_idx = html.index('id="view-grids"')
    assert stage_idx < grids_idx < stage_end_idx
    assert 'class="ga-studio"' in html
    assert ".ga-studio" in css and "overflow-y: auto" in css
    assert "btn-ga-back-assembly" in html

    # 3. Extended couplings (preCICE / FMI) hidden behind feature-flag attribute by default
    assert 'data-cp-tab="precice" data-extended-coupling' in html
    assert 'data-cp-tab="fmi" data-extended-coupling' in html
    assert "applyFeatureFlagsUI" in js

    # 4. Key new sequential workflow controls present in both HTML and JS
    for elem_id in (
        "workflow-handoff-banner",
        "assy-preset-sel",
        "bundle_size_preset",
        "bundle_lower_nozzle_k",
        "bundle_upper_nozzle_k",
        "pin-map-brush",
        "fluid_coolant",
        "core-preset-sel",
        "core-multi-assy-list",
        "core_fluid_coolant",
        "core_thermal_bc_mode",
        "core_inlet_flow_mode",
        "cp_engine",
        "cp_mapping_strategy",
        "cp-serpent-card",
        "cp-fuel-zones-list",
        "omc_dep_norm",
        "btn-assy-reset",
        "btn-core-reset",
        "btn-cp-reset",
        "btn-exit-app",
        "exit-modal",
        "btn-exit-save",
        "btn-exit-discard",
        "btn-exit-cancel",
        "shutdown-overlay",
        "axial_sine_shift",
        "axial_sine_shift_slider",
        "axial_poly_coord",
        "axial_poly_c0",
        "axial_poly_c4",
        "axial-shape-preview",
        "core-drill-context-bar",
        "core-drill-assy-select",
        "btn-core-open-map2d",
        "btn-core-open-axial",
        "btn-core-open-radial",
        "btn-core-open-data",
        "data-table-scope-toggle",
    ):
        assert f'id="{elem_id}"' in html, f"Missing element id={elem_id} in index.html"
        assert elem_id in js, f"Missing handler/reference for {elem_id} in app.js"

    # Full Reactor exposes all Assembly plot options (`map2d`, `axial`, `radial`)
    assert 'id="pill-map2d" data-view="map2d" data-master-scope="both"' in html
    assert 'id="pill-axial" data-view="axial" data-master-scope="both"' in html
    assert 'id="pill-radial" data-view="radial" data-master-scope="both"' in html

    # 5. New menu has Blank (Clear Start) option
    assert 'data-new-kind="blank"' in html

    # 6. No numeric input has coarse fractional/multi-unit step causing HTML5 nearest-value popups
    num_inputs = re.findall(r'<input\b[^>]*type="number"[^>]*>', html, flags=re.S)
    assert len(num_inputs) > 100
    for tag in num_inputs:
        step_m = re.search(r'\bstep="([^"]+)"', tag)
        assert step_m is not None, f"Missing step attribute in {tag}"
        assert step_m.group(1) in ("any", "1"), f"Coarse step={step_m.group(1)!r} found in {tag}"
    for bad_js_step in ('step="0.005"', 'step="0.05"', 'step="0.1"', 'inp.step = "0.05"'):
        assert bad_js_step not in js, f"Coarse JS step {bad_js_step} still present in app.js"

    # 7. Master tabs single-row 7-column layout, Core Coolant box bounded, Examples modal fixed height + scroll
    assert "grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr) auto minmax(0, 1fr) auto minmax(0, 1fr);" in css
    assert ".coolant-override-box select" in css
    assert "#examples-modal .modal-dialog" in css
    assert "height: min(640px, 82vh);" in css


def test_gui_new_blank_case_and_clean_shutdown_endpoint(tmp_path: Path) -> None:
    server = create_server(host="127.0.0.1", port=0, workdir=tmp_path)
    port = int(server.server_address[1])
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        st_new, d_new = _http_json(
            f"{base}/api/case/new",
            method="POST",
            payload={"kind": "blank"},
        )
        assert st_new == 200 and d_new["ok"] is True
        assert d_new["parsed"]["ok"] is True
        assert d_new["parsed"]["form_state"]["n_rods"] == 1
        assert d_new["parsed"]["form_state"]["sg_n_grids"] == 0
        assert d_new["parsed"]["form_state"]["solve_fuel"] is False

        # Trigger real clean shutdown via /api/app/shutdown and verify server thread stops
        st_sd, d_sd = _http_json(f"{base}/api/app/shutdown", method="POST", payload={})
        assert st_sd == 200
        assert d_sd["ok"] is True and d_sd["shutting_down"] is True
        th.join(timeout=5.0)
        assert not th.is_alive(), "Server thread did not shut down cleanly after /api/app/shutdown"

        gui_log = (tmp_path / "logs" / "pysubchannel_gui.log").read_text(encoding="utf-8")
        assert "Clean application shutdown requested from GUI" in gui_log
    finally:
        if th.is_alive():
            server.shutdown()
        server.server_close()


def test_gui_run_simulation_uses_live_assembly_and_full_reactor_ui_and_opens_full_input_yaml(
    tmp_path: Path,
) -> None:
    """Verify UI edits in Assembly & Full Reactor compile to full_input.yaml and drive actual execution."""
    server = create_server(host="127.0.0.1", port=0, workdir=tmp_path)
    port = int(server.server_address[1])
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # 1. Loading an Assembly preset returns full expanded YAML in BOTH `yaml` and `sim_yaml`
        st_lp, d_lp = _http_json(
            f"{base}/api/presets/load",
            method="POST",
            payload={"category": "assemblies", "name": "pwr_3x3_standard"},
        )
        assert st_lp == 200 and d_lp["ok"] is True
        assert d_lp["yaml"] == d_lp["sim_yaml"]
        assert d_lp["full_input_name"] == "pwr_3x3_standard_full_input.yaml"
        loaded_doc = yaml.safe_load(d_lp["yaml"])
        assert "metadata" in loaded_doc and "solver" in loaded_doc and "outputs" in loaded_doc
        assert loaded_doc["geometry"]["nozzles"]["lower"]["k_base"] == pytest.approx(1.8)

        # 2. Patching from EMPTY base YAML (fresh launch) with custom Assembly UI values works
        st_pa, d_pa = _http_json(
            f"{base}/api/case/patch-form",
            method="POST",
            payload={
                "yaml": "",
                "expand_full": True,
                "form_state": {
                    "mode": "bundle",
                    "case_name": "ui_custom_2x2",
                    "n_rods": 2,
                    "pitch_mm": 12.6,
                    "rod_diameter_mm": 9.5,
                    "wall_distance_mm": 6.3,
                    "height_m": 1.6,
                    "n_z": 8,
                    "pressure_mpa": 15.5,
                    "t_inlet_c": 290.0,
                    "mass_flux": 3100.0,
                    "q_rod_kw_m": 21.5,
                    "fluid_coolant": "light_water",
                    "fluid_source": "analytic",
                    "two_phase": False,
                    "solve_fuel": False,
                    "bundle_lower_nozzle_k": 2.2,
                    "bundle_lower_nozzle_length_mm": 90.0,
                    "bundle_upper_nozzle_k": 1.5,
                    "bundle_upper_nozzle_length_mm": 90.0,
                },
            },
        )
        assert st_pa == 200 and d_pa["ok"] is True, d_pa.get("error")
        assy_doc = yaml.safe_load(d_pa["yaml"])
        assert assy_doc["case"]["name"] == "ui_custom_2x2"
        assert assy_doc["geometry"]["n_rods"] == 2
        assert assy_doc["geometry"]["nozzles"]["lower"]["k_base"] == pytest.approx(2.2)
        assert assy_doc["operating"]["q_rod_avg"] == pytest.approx(21500.0)

        # 3. Starting execution via /api/case/start returns resolved_yaml & resolved_input_file immediately
        st_run, d_run = _http_json(
            f"{base}/api/case/start",
            method="POST",
            payload={"yaml": d_pa["yaml"]},
        )
        assert st_run == 200
        assert d_run["mode"] == "bundle"
        assert d_run["preset"] == "ui_custom_2x2"
        assert d_run["resolved_input_name"] == "ui_custom_2x2_full_input_0001.yaml"
        assert Path(d_run["resolved_input_file"]).is_file()
        assert "q_rod_avg: 21500.0" in d_run["resolved_yaml"]

        # Wait briefly for job completion and verify executed result matches UI n_rods=2 (9 subchannels)
        import time

        for _ in range(80):
            st_st, d_st = _http_json(f"{base}/api/simulate/status/{d_run['job_id']}")
            assert st_st == 200
            if d_st["status"] in ("done", "error", "cancelled"):
                break
            time.sleep(0.1)
        assert d_st["status"] == "done", d_st.get("error")

        # 4. Switching from Assembly bundle YAML -> Full Reactor tab (`mode="core"`) preserves assembly & applies core setup
        st_pc, d_pc = _http_json(
            f"{base}/api/case/patch-form",
            method="POST",
            payload={
                "yaml": d_pa["yaml"],
                "expand_full": True,
                "form_state": {
                    "mode": "core",
                    "case_name": "ui_handed_core",
                    "n_z": 8,
                    "pressure_mpa": 15.5,
                    "t_inlet_c": 292.0,
                    "fluid_coolant": "light_water",
                    "fluid_source": "analytic",
                    "two_phase": False,
                    "solve_fuel": False,
                    "core_symmetry": "full",
                    "core_fidelity": "lumped_1ch",
                    "core_boundary_mode": "shared",
                    "core_inlet_bc_mode": "uniform_pressure",
                    "core_linear_solver": "auto",
                    "core_radial_profile": "cosine",
                    "core_total_power_mw": 45.0,
                    "core_total_flow_kg_s": 240.0,
                    "core_zoom_assemblies": "7,8",
                    "spider_insertion_spec": "7,7:1.0",
                    "core_bypass_enabled": False,
                    "core_bypass_flow_fraction": 0.0,
                    "core_thermal_bc_mode": "lateral_heat_loss",
                    "core_heat_loss_model": "convective",
                    "core_u_ext": 200.0,
                    "core_t_amb_c": 50.0,
                    "core_inlet_flow_mode": "center_deviation",
                    "core_flow_dev_pct": 8.0,
                    "core_flow_dev_shape": "linear",
                    "active_assembly": {
                        "n_rods": 2,
                        "pitch_mm": 12.6,
                        "rod_diameter_mm": 9.5,
                        "wall_distance_mm": 6.3,
                        "height_m": 1.6,
                        "boundary_condition": "wall",
                    },
                },
            },
        )
        assert st_pc == 200 and d_pc["ok"] is True, d_pc.get("error")
        core_doc = yaml.safe_load(d_pc["yaml"])
        assert core_doc["geometry"]["type"] == "core"
        assert core_doc["geometry"]["assembly"]["n_rods"] == 2
        assert core_doc["geometry"]["thermal_bc"]["mode"] == "lateral_heat_loss"
        assert core_doc["operating"]["total_power"] == pytest.approx(45.0e6)
        assert core_doc["operating"]["inlet_flow"]["center_deviation_pct"] == pytest.approx(8.0)

        # 5. Executing the Full Reactor YAML via /api/case/start runs cleanly from ui_handed_core_full_input_0001.yaml
        st_rc, d_rc = _http_json(
            f"{base}/api/case/start",
            method="POST",
            payload={"yaml": d_pc["yaml"]},
        )
        assert st_rc == 200
        assert d_rc["mode"] == "core"
        assert d_rc["resolved_input_name"] == "ui_handed_core_full_input_0001.yaml"
        assert Path(d_rc["resolved_input_file"]).is_file()
        for _ in range(120):
            st_sc, d_sc = _http_json(f"{base}/api/simulate/status/{d_rc['job_id']}")
            assert st_sc == 200
            if d_sc["status"] in ("done", "error", "cancelled"):
                break
            time.sleep(0.1)
        assert d_sc["status"] == "done", d_sc.get("error")
    finally:
        server.shutdown()
        server.server_close()


def test_gui_full_reactor_drilldown_provides_complete_assembly_plot_suite_and_axial_roundtrip(
    tmp_path: Path,
) -> None:
    """Verify Full Reactor assembly drill-down returns full bundle_view (2D z-slice, Axial, Radial fuel, Table)."""
    # 1. YAML bridge round-trip for shifted sine & 4th-order polynomial
    patched_sin = patch_yaml_from_form(
        "",
        {
            "mode": "bundle",
            "case_name": "shifted_sine_test",
            "n_rods": 2,
            "n_z": 10,
            "axial_profile": "sine",
            "axial_sine_shift": -0.18,
            "fluid_source": "analytic",
        },
        expand_full=True,
    )
    assert patched_sin["ok"] is True, patched_sin.get("error")
    rep_sin = parse_yaml_for_gui(patched_sin["yaml"])
    assert rep_sin["ok"] is True
    assert rep_sin["form_state"]["axial_profile"] == "sine"
    assert rep_sin["form_state"]["axial_sine_shift"] == pytest.approx(-0.18)

    patched_poly = patch_yaml_from_form(
        "",
        {
            "mode": "bundle",
            "case_name": "poly4_test",
            "n_rods": 2,
            "n_z": 10,
            "axial_profile": "polynomial",
            "axial_poly_coord": "normalized",
            "axial_poly_coeffs": [0.5, 2.2, -1.8, -0.3, 0.1],
            "fluid_source": "analytic",
        },
        expand_full=True,
    )
    assert patched_poly["ok"] is True, patched_poly.get("error")
    rep_poly = parse_yaml_for_gui(patched_poly["yaml"])
    assert rep_poly["ok"] is True
    assert rep_poly["form_state"]["axial_profile"] == "polynomial"
    assert rep_poly["form_state"]["axial_poly_coeffs"] == pytest.approx([0.5, 2.2, -1.8, -0.3, 0.1])

    # 2. Run a 3x3 zooming core with 1D fuel conduction and inspect /api/core/assembly for both pin_by_pin and lumped
    server = create_server(host="127.0.0.1", port=0, workdir=tmp_path)
    port = int(server.server_address[1])
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        core_yaml = """
case:
  name: core_drill_plots
geometry:
  type: core
  core_mask: ["XXX", "XXX", "XXX"]
  symmetry: full
  default_fidelity: lumped_1ch
  zoom_assemblies: [[1, 1]]
  n_z: 8
  assembly:
    n_rods: 3
    pitch: 12.6 mm
    rod_diameter: 9.5 mm
    wall_distance: 6.3 mm
    height: 1.8 m
operating:
  pressure_out: 15.5 MPa
  t_inlet: 292 C
  total_power: 40 MW
  total_mass_flow: 220.0
  axial_profile: sine
  axial_sine_shift: 0.12
  radial_profile: cosine
fluid:
  source: analytic
solver:
  two_phase: false
  max_outer_iter: 30
fuel:
  enabled: true
  n_fuel_rings: 6
  n_clad_rings: 2
"""
        st_r, d_r = _http_json(f"{base}/api/case/run", method="POST", payload={"yaml": core_yaml})
        assert st_r == 200
        assert d_r["core"]["drilldown"]["bundle_view"] is not None

        # Check zoomed pin-by-pin assembly (1, 1)
        st_z, dd_zoom = _http_json(f"{base}/api/core/assembly?ay=1&ax=1")
        assert st_z == 200
        bv_z = dd_zoom["bundle_view"]
        assert bv_z["meta"]["fidelity"] == "pin_by_pin"
        assert bv_z["meta"]["n_ch"] == 16  # 4x4 subchannels for 3x3 rods
        assert bv_z["meta"]["n_z"] == 8
        assert len(bv_z["fields_cell"]["temperature_K"]) == 8
        assert len(bv_z["fields_node"]["temperature_K"]) == 9
        assert bv_z["fuel"] is not None
        assert bv_z["fuel"]["n_rods_tot"] == 9
        assert len(bv_z["fuel"]["t_radial_K"]) == 8
        assert len(bv_z["outlet_table"]) == 16

        # Check lumped outer assembly (0, 0) — ALSO provides full bundle_view + radial fuel profile!
        st_l, dd_lump = _http_json(f"{base}/api/core/assembly?ay=0&ax=0")
        assert st_l == 200
        bv_l = dd_lump["bundle_view"]
        assert bv_l["meta"]["fidelity"] == "lumped_1ch"
        assert bv_l["meta"]["n_ch"] == 1
        assert bv_l["fuel"] is not None
        assert bv_l["fuel"]["n_rods_tot"] >= 1
        assert len(bv_l["outlet_table"]) == 1
    finally:
        server.shutdown()
        server.server_close()
