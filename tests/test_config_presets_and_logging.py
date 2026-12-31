"""Unit tests for `pysubchannel.config` and `pysubchannel.logging_utils` (Phase 2)."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from pysubchannel.config import (
    AssemblyCompatibilityError,
    AssemblyPresetConfig,
    CoolantConfig,
    CoreLateralThermalBCConfig,
    FeatureFlags,
    FuelComponentFraction,
    FuelMaterialZoneConfig,
    FullCorePresetConfig,
    NozzleConfig,
    PresetManager,
    allocate_run_paths,
    compile_resolved_input,
    generate_center_deviation_flow_factors,
    parse_imported_flow_profile,
    validate_multi_assembly_compatibility,
)
from pysubchannel.logging_utils import (
    GUILogger,
    RunLogger,
    collect_diagnostic_info,
    format_diagnostic_header,
)


def _sample_assembly(
    name: str,
    *,
    n_rods: int = 17,
    pitch_m: float = 12.6e-3,
    rod_diameter_m: float = 9.5e-3,
    active_height_m: float = 3.66,
    lower_len_m: float = 0.12,
    upper_len_m: float = 0.12,
    wall_distance_m: float = 6.7e-3,
    assembly_width_m: float | None = 0.215,
    coolant_type: str = "light_water",
    clad_material: str = "zircaloy_4",
    n_grids: int = 5,
) -> AssemblyPresetConfig:
    return AssemblyPresetConfig(
        name=name,
        n_rods=n_rods,
        pitch_m=pitch_m,
        rod_diameter_m=rod_diameter_m,
        active_height_m=active_height_m,
        wall_distance_m=wall_distance_m,
        assembly_width_m=assembly_width_m,
        lower_nozzle=NozzleConfig(k_loss=1.8, length_m=lower_len_m),
        upper_nozzle=NozzleConfig(k_loss=1.4, length_m=upper_len_m),
        coolant=CoolantConfig(coolant_type=coolant_type, source="analytic"),
        clad_material=clad_material,
        spacer_grids={"preset": "uniform_mv", "n_grids": n_grids, "loss_model": "direct", "k_loss": 0.9},
        operating={
            "pressure_out": 15.5e6,
            "t_inlet": 569.15,
            "mass_flux": 3200.0,
            "q_rod_avg": 24000.0,
        },
    )


def test_preset_manager_save_load_list_delete_and_builtin_protection(tmp_path: Path) -> None:
    pm = PresetManager(tmp_path)
    builtin_assemblies = pm.list_presets("assemblies")
    builtin_ids = {p["id"] for p in builtin_assemblies}
    assert {"pwr_3x3_standard", "vera_17x17_standard", "beavrs_17x17_ofa", "beavrs_17x17_lta"} <= builtin_ids

    custom_assy = _sample_assembly("my_test_assy", n_rods=3, assembly_width_m=None, wall_distance_m=6.3e-3)
    saved_path = pm.save_preset("assemblies", "my_test_assy", custom_assy.model_dump())
    assert saved_path.is_file()
    assert saved_path.parent == tmp_path / "presets" / "assemblies"

    loaded, loaded_path = pm.load_assembly_preset("my_test_assy")
    assert loaded_path == saved_path
    assert loaded.name == "my_test_assy"
    assert loaded.total_axial_length_m == pytest.approx(3.90, abs=1e-12)

    # Built-in presets cannot be deleted by delete_preset
    assert pm.delete_preset("assemblies", "pwr_3x3_standard") is False
    # User preset can be deleted cleanly
    assert pm.delete_preset("assemblies", "my_test_assy") is True
    assert not saved_path.exists()


def test_multi_assembly_compatibility_passes_non_conforming_internal_and_rejects_envelope_mismatch() -> None:
    assy_a = _sample_assembly(
        "ofa",
        rod_diameter_m=9.144e-3,
        active_height_m=3.6576,
        lower_len_m=0.125,
        upper_len_m=0.125,
        assembly_width_m=0.2150364,
        n_grids=8,
    )
    # Different internal active height, rod diameter, grids, clad — identical total length & outer width!
    assy_b = _sample_assembly(
        "lta",
        rod_diameter_m=9.50e-3,
        active_height_m=3.6000,
        lower_len_m=0.1538,
        upper_len_m=0.1538,
        assembly_width_m=0.2150364,
        clad_material="fecral",
        n_grids=6,
    )
    report = validate_multi_assembly_compatibility({"ofa": assy_a, "lta": assy_b}, tol_m=1e-6)
    assert report["compatible"] is True
    assert report["non_conforming_axial_mesh"] is True
    assert report["axial_coupling_method"] == "nearest_projection_shape_function"

    # Reject axial length mismatch (> 1e-6 m)
    assy_bad_len = _sample_assembly(
        "too_tall",
        active_height_m=3.66,
        lower_len_m=0.13,
        upper_len_m=0.125,
        assembly_width_m=0.2150364,
    )
    with pytest.raises(AssemblyCompatibilityError, match="Total axial length mismatch"):
        validate_multi_assembly_compatibility({"ofa": assy_a, "too_tall": assy_bad_len})

    # Reject lateral width mismatch (> 1e-6 m)
    assy_bad_wid = _sample_assembly(
        "too_wide",
        active_height_m=3.6576,
        lower_len_m=0.125,
        upper_len_m=0.125,
        assembly_width_m=0.216,
    )
    with pytest.raises(AssemblyCompatibilityError, match="Outer lateral width mismatch"):
        validate_multi_assembly_compatibility({"ofa": assy_a, "too_wide": assy_bad_wid})


def test_control_rod_must_live_on_guide_tube_and_fuel_fractions_must_sum() -> None:
    # Valid control rods subset of guide tubes
    ok_assy = AssemblyPresetConfig(
        name="gt_cr_ok",
        n_rods=5,
        guide_tube_positions=[(1, 1), (1, 3), (3, 1), (3, 3), (2, 2)],
        control_rod_positions=[(1, 1), (1, 3), (3, 1), (3, 3)],
    )
    assert len(ok_assy.control_rod_positions) == 4

    # Invalid: control rod placed on a fuel pin
    with pytest.raises(ValidationError, match="existing guide tube"):
        AssemblyPresetConfig(
            name="gt_cr_bad",
            n_rods=5,
            guide_tube_positions=[(2, 2)],
            control_rod_positions=[(0, 0)],
        )

    # Multi-material fuel blend: valid 100 wt%
    zone_ok = FuelMaterialZoneConfig(
        name="uo2_gd",
        components=[
            FuelComponentFraction(material="uo2_95td", fraction=92.0, unit="wt_pct"),
            FuelComponentFraction(material="gd2o3", fraction=8.0, unit="wt_pct"),
        ],
    )
    assert len(zone_ok.components) == 2

    # Invalid sum != 100%
    with pytest.raises(ValidationError, match="sum to"):
        FuelMaterialZoneConfig(
            name="uo2_gd_bad",
            components=[
                FuelComponentFraction(material="uo2_95td", fraction=90.0, unit="wt_pct"),
                FuelComponentFraction(material="gd2o3", fraction=5.0, unit="wt_pct"),
            ],
        )

    # Invalid core lateral heat loss missing U_ext
    with pytest.raises(ValidationError, match="u_ext_w_m2k > 0"):
        CoreLateralThermalBCConfig(mode="lateral_heat_loss", loss_model="convective", u_ext_w_m2k=0.0)


@pytest.mark.parametrize("shape", ["linear", "parabolic", "cosine"])
@pytest.mark.parametrize("deviation_pct", [-20.0, -5.0, 0.0, 10.0, 25.0])
def test_center_deviation_flow_profile_exact_conservation(shape: str, deviation_pct: float) -> None:
    coords = [(r, c) for r in range(5) for c in range(5)]
    areas = {c: 0.025 + 0.001 * ((c[0] + c[1]) % 3) for c in coords}
    factors = generate_center_deviation_flow_factors(
        coords,
        core_shape=(5, 5),
        deviation_pct=deviation_pct,
        assembly_areas=areas,
        shape=shape,
    )
    assert set(factors.keys()) == set(coords)
    assert all(v > 0.0 for v in factors.values())

    # Exact area-weighted conservation (< 1e-12)
    a_arr = np.array([areas[c] for c in coords], dtype=np.float64)
    f_arr = np.array([factors[c] for c in coords], dtype=np.float64)
    mean_f = float(np.sum(a_arr * f_arr) / np.sum(a_arr))
    assert abs(mean_f - 1.0) < 1.0e-12

    # Exact center value f_center = 1 + delta/100
    f_center = factors[(2, 2)]
    f_corner = factors[(0, 0)]
    assert f_center == pytest.approx(1.0 + deviation_pct / 100.0, abs=1.0e-12)
    if deviation_pct > 0:
        assert f_center > 1.0 > f_corner
    elif deviation_pct < 0:
        assert f_center < 1.0 < f_corner
    else:
        assert all(abs(v - 1.0) < 1.0e-12 for v in factors.values())


def test_center_deviation_rejects_non_positive_and_imported_profile_normalizes() -> None:
    coords = [(r, c) for r in range(3) for c in range(3)]
    # Excessive positive deviation drives corner flow factor <= 0
    with pytest.raises(ValueError, match="non-positive inlet flow factor"):
        generate_center_deviation_flow_factors(coords, core_shape=(3, 3), deviation_pct=350.0)
    # Excessive negative deviation drives center flow factor <= 0
    with pytest.raises(ValueError, match="non-positive inlet flow factor"):
        generate_center_deviation_flow_factors(coords, core_shape=(3, 3), deviation_pct=-105.0)

    csv_text = "ay,ax,factor\n0,0,0.8\n0,1,1.0\n0,2,0.8\n1,0,1.0\n1,1,1.4\n1,2,1.0\n2,0,0.8\n2,1,1.0\n2,2,0.8\n"
    imp = parse_imported_flow_profile(csv_text, coords)
    assert np.mean(list(imp.values())) == pytest.approx(1.0, abs=1.0e-12)
    assert imp[(1, 1)] > imp[(0, 0)]


def test_preset_override_precedence_coolant_override_and_sequential_full_input(tmp_path: Path) -> None:
    pm = PresetManager(tmp_path)
    assy = _sample_assembly("assy_d2o", n_rods=3, assembly_width_m=None, wall_distance_m=6.3e-3, coolant_type="heavy_water")
    pm.save_preset("assemblies", "assy_d2o", assy.model_dump())

    core_preset = FullCorePresetConfig(
        name="core_h2o_override",
        assembly_presets={"default": "assy_d2o"},
        n_assemblies_side=3,
        symmetry="full",
        coolant_override=CoolantConfig(coolant_type="light_water", source="analytic"),
        pressure_out_pa=15.5e6,
        t_inlet_k=565.0,
        total_power_w=6.0e6,
        total_mass_flow_kg_s=35.0,
        inlet_flow={"mode": "center_deviation", "center_deviation_pct": 12.0, "center_deviation_shape": "linear"},
    )
    pm.save_preset("full_cores", "core_h2o_override", core_preset.model_dump())

    out_dir = tmp_path / "runs"
    input_doc = {
        "case": {"name": "study_alpha"},
        "full_core_preset": "core_h2o_override",
        "operating": {"total_power": 7.5e6},
    }

    compiled_1 = compile_resolved_input(input_doc, output_dir=out_dir, workdir=tmp_path)
    compiled_2 = compile_resolved_input(input_doc, output_dir=out_dir, workdir=tmp_path)

    assert compiled_1.resolved_input_path.name == "study_alpha_full_input_0001.yaml"
    assert compiled_1.log_path.name == "study_alpha_0001.log"
    assert compiled_2.resolved_input_path.name == "study_alpha_full_input_0002.yaml"
    assert compiled_2.log_path.name == "study_alpha_0002.log"
    assert compiled_1.resolved_input_path.is_file()
    assert compiled_2.resolved_input_path.is_file()

    # Verify core coolant explicitly overrode assembly D2O coolant and local power overrode preset
    reloaded = yaml.safe_load(compiled_1.resolved_input_path.read_text(encoding="utf-8"))
    assert reloaded["fluid"]["coolant"] == "light_water"
    assert reloaded["operating"]["total_power"] == pytest.approx(7.5e6)
    assert reloaded["metadata"]["coolant_override_applied"] is True
    assert "full_core_preset" not in reloaded
    assert "assembly_preset" not in reloaded
    assert "assembly_flow_factors" in reloaded["operating"]
    assert reloaded["operating"]["assembly_flow_factors"]["1,1"] == pytest.approx(1.12, abs=1e-9)

    # Verify sequential allocator never overwrites existing log or yaml
    (out_dir / "study_alpha_0005.log").write_text("existing", encoding="utf-8")
    p_next = allocate_run_paths(out_dir, "study_alpha")
    assert p_next.run_number == 6
    assert p_next.resolved_input_path.name == "study_alpha_full_input_0006.yaml"


def test_experimental_coolant_feature_flag_and_single_phase_enforcement(tmp_path: Path) -> None:
    doc = {
        "case": {"name": "he_case"},
        "assembly_preset": "pwr_3x3_standard",
        "fluid": {"coolant": "helium", "source": "iapws"},
        "solver": {"two_phase": True, "subcooled_boiling": True},
    }
    # Blocked by default when feature flag is off
    with pytest.raises(ValueError, match="experimental single-phase CoolProp coolant"):
        compile_resolved_input(
            doc,
            output_dir=tmp_path,
            workdir=tmp_path,
            feature_flags=FeatureFlags(enable_experimental_coolants=False),
        )

    # Allowed when enabled, forcing single-phase automatically
    compiled = compile_resolved_input(
        doc,
        output_dir=tmp_path,
        workdir=tmp_path,
        feature_flags=FeatureFlags(enable_experimental_coolants=True),
    )
    assert compiled.resolved_dict["fluid"]["coolant"] == "helium"
    assert compiled.resolved_dict["solver"]["two_phase"] is False
    assert compiled.resolved_dict["solver"]["subcooled_boiling"] is False
    assert any("two_phase=False" in w for w in compiled.warnings)


def test_diagnostic_header_run_logger_and_gui_logger(tmp_path: Path) -> None:
    info = collect_diagnostic_info(
        run_name="demo_run",
        run_number="0001",
        mode="bundle (steady-state)",
        presets_used=["assembly:pwr_3x3_standard"],
    )
    header = format_diagnostic_header(info)
    assert "PySubchannel" in header
    assert info.version in header
    assert info.python_version in header
    assert "numpy:" in header
    assert "numba:" in header
    assert "pydantic:" in header
    assert "demo_run (#0001)" in header

    # Normal run capture (stdout + warnings + explicit log message)
    log_ok = tmp_path / "demo_run_0001.log"
    ui_events: list[tuple[str, str]] = []
    with RunLogger(
        log_ok,
        run_name="demo_run",
        run_number="0001",
        echo_to_console=False,
        ui_callback=lambda lvl, msg: ui_events.append((lvl, msg)),
    ) as rl:
        print("Solver iteration 1: residual=1.23e-4")
        warnings.warn("Test synthetic warning", UserWarning, stacklevel=1)
        rl.log_message("info", "Converged cleanly.")

    text_ok = log_ok.read_text(encoding="utf-8")
    assert "PySubchannel" in text_ok
    assert "Solver iteration 1: residual=1.23e-4" in text_ok
    assert "Test synthetic warning" in text_ok
    assert "Converged cleanly." in text_ok
    assert any("Solver iteration 1" in msg for _, msg in ui_events)

    # Simulated exception traceback capture
    log_err = tmp_path / "demo_run_0002.log"
    with pytest.raises(RuntimeError, match="Simulated kernel failure"):
        with RunLogger(log_err, run_name="demo_run", run_number="0002", echo_to_console=False):
            print("Before failure")
            raise RuntimeError("Simulated kernel failure")

    text_err = log_err.read_text(encoding="utf-8")
    assert "Before failure" in text_err
    assert "[UNCAUGHT EXCEPTION]" in text_err
    assert "RuntimeError: Simulated kernel failure" in text_err
    assert "Traceback" in text_err

    # GUI logger startup header + lifecycle events + uncaught exception
    gui_log_path = tmp_path / "logs" / "pysubchannel_gui.log"
    gl = GUILogger(gui_log_path, workdir=tmp_path)
    try:
        gl.log_navigation("assembly", "core", context="user click")
        gl.log_handoff("assembly", "core", "Loaded pwr_3x3_standard")
        gl.log_preset_event("save", "assemblies", "my_bundle", path=tmp_path / "presets" / "assemblies" / "my_bundle.yaml")
        gl.log_validation_error("full_reactor", "Total axial length mismatch")
        gl.log_run_launch("demo_run", resolved_input_path=tmp_path / "demo_run_full_input_0001.yaml", log_path=log_ok, mode="bundle")
        try:
            raise ValueError("UI test crash")
        except ValueError as exc:
            gl.log_exception("gui_api", exc)
    finally:
        gl.close()

    gui_text = gui_log_path.read_text(encoding="utf-8")
    assert "GUI session started" in gui_text
    assert "NAVIGATION | assembly -> core" in gui_text
    assert "HANDOFF | assembly -> core | Loaded pwr_3x3_standard" in gui_text
    assert "PRESET | action=save | category=assemblies | name=my_bundle" in gui_text
    assert "VALIDATION_ERROR | source=full_reactor | Total axial length mismatch" in gui_text
    assert "RUN_LAUNCH | run=demo_run" in gui_text
    assert "ValueError: UI test crash" in gui_text
