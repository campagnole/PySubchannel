"""Integration tests for Step 3: strict single-file execution, nozzles, non-conforming core, and lateral heat loss."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from pysubchannel.backends.base import SolverConfig
from pysubchannel.config import (
    AssemblyPresetConfig,
    CoolantConfig,
    FullCorePresetConfig,
    NozzleConfig,
    PresetManager,
)
from pysubchannel.core.builders import PWRAssembly
from pysubchannel.core.core_map import (
    project_axial_field_nearest_shape,
    project_discrete_axial_loss,
)
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.io.input_file import SimulationInput
from pysubchannel.io.runner import execute_from_yaml, run_input_file
from pysubchannel.performance.metrics import evaluate_performance
from pysubchannel.session import SubchannelSession


def test_bundle_end_nozzles_increase_dp_with_exact_conservation_and_2x2_symmetry() -> None:
    fluid = build_analytic_pwr_table(constant_properties=False)
    base_assy = PWRAssembly(
        n_rods=2,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=3.0,
        n_z=12,
        wall_distance=6.3e-3,
        boundary_condition="symmetry",
    )
    noz_assy = PWRAssembly(
        n_rods=2,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=3.0,
        n_z=12,
        wall_distance=6.3e-3,
        boundary_condition="symmetry",
        lower_nozzle_k=2.0,
        lower_nozzle_length=0.12,
        upper_nozzle_k=1.5,
        upper_nozzle_length=0.12,
    )
    assert noz_assy.total_axial_length == pytest.approx(3.24, abs=1e-12)

    tight_cfg = SolverConfig(max_outer_iter=200, tol_pressure=1.0e-10, tol_enthalpy=1.0e-10)
    s_base = SubchannelSession.from_assembly(base_assy, fluid, config=tight_cfg)
    s_noz = SubchannelSession.from_assembly(noz_assy, fluid, config=tight_cfg)

    for s, assy in ((s_base, base_assy), (s_noz, noz_assy)):
        m_in = 3200.0 * s.geom.area
        h_in = np.full(s.geom.n_ch, 1.30e6, dtype=np.float64)
        s.set_inlet_bc(m_in, h_in, 15.5e6)
        q_rod = assy.build_rod_power(18000.0, z_nodes=s.geom.z_nodes, axial_profile="uniform")
        s.set_linear_power(q_rod)
        metrics = s.solve()
        rep = evaluate_performance(s.geom, s.state, s.fuel_state, metrics)
        assert rep.converged is True
        assert rep.mass_balance_error < 1.0e-12
        assert rep.energy_balance_error < 1.0e-11
        # Exact 2x2 symmetry check (symmetric infinite-lattice bundle with uniform power)
        assert float(np.max(np.abs(s.state.cross_flow))) < 1.0e-12

    dp_base = float(np.mean(s_base.state.pressure_drop_total[-1, :]))
    dp_noz = float(np.mean(s_noz.state.pressure_drop_total[-1, :]))
    assert dp_noz > dp_base + 5.0e3


def test_non_conforming_axial_projection_conserves_integrals() -> None:
    src_edges = np.array([0.0, 0.9, 1.8, 2.7, 3.6], dtype=np.float64)
    src_q = np.array([15000.0, 28000.0, 26000.0, 14000.0], dtype=np.float64)
    dst_edges = np.linspace(0.0, 3.6, 13, dtype=np.float64)

    dst_q = project_axial_field_nearest_shape(src_edges, src_q, dst_edges)
    int_src = float(np.sum(src_q * np.diff(src_edges)))
    int_dst = float(np.sum(dst_q * np.diff(dst_edges)))
    assert abs(int_dst - int_src) / int_src < 1.0e-13

    k_dist = project_discrete_axial_loss(1.23, 0.040, 0.95, dst_edges)
    assert abs(float(np.sum(k_dist)) - 0.95) < 1.0e-13
    assert np.all(k_dist >= 0.0)


def test_core_lateral_heat_loss_reduces_outlet_temp_and_conserves_energy() -> None:
    base_yaml = """
case:
  name: core_heat_loss_test
geometry:
  type: core
  preset: minicore
  n_assemblies_side: 3
  n_z: 8
  symmetry: full
  default_fidelity: lumped_1ch
  assembly:
    preset: none
    n_rods: 3
    pitch: 12.6 mm
    rod_diameter: 9.5 mm
    height: 3.0 m
    n_z: 8
    guide_tube_arrangement: none
  bypass:
    enabled: false
operating:
  pressure_out: 15.5 MPa
  t_inlet: 565.0 K
  total_power: 6.0 MW
  total_mass_flow: 45.0 kg/s
  radial_profile: uniform
  axial_profile: uniform
fluid:
  coolant: light_water
  source: analytic
fuel:
  enabled: false
solver:
  two_phase: false
"""
    sim_ad = SimulationInput.from_yaml(base_yaml)
    res_ad = sim_ad.run()
    assert res_ad.report.converged
    assert res_ad.report.mass_balance_error < 1.0e-12
    assert res_ad.report.energy_balance_error < 1.0e-11
    t_out_ad = float(np.mean(res_ad.session.state.temperature[-1, :]))

    # Convective lateral heat loss (realistic vessel/baffle U_ext = 250 W/(m^2*K))
    conv_yaml = base_yaml.replace(
        "  bypass:\n    enabled: false",
        "  bypass:\n    enabled: false\n  thermal_bc:\n    mode: lateral_heat_loss\n"
        "    loss_model: convective\n    u_ext_w_m2k: 250.0\n    t_amb_k: 320.0",
    )
    sim_conv = SimulationInput.from_yaml(conv_yaml)
    res_conv = sim_conv.run()
    assert res_conv.report.converged
    assert res_conv.metrics["lateral_heat_loss_w"] > 1.0e4
    assert res_conv.report.mass_balance_error < 1.0e-12
    assert res_conv.report.energy_balance_error < 1.0e-11
    t_out_conv = float(np.mean(res_conv.session.state.temperature[-1, :]))
    assert t_out_conv < t_out_ad - 0.1

    # Fixed power loss fraction (5%)
    fix_yaml = base_yaml.replace(
        "  bypass:\n    enabled: false",
        "  bypass:\n    enabled: false\n  thermal_bc:\n    mode: lateral_heat_loss\n"
        "    loss_model: fixed_power\n    loss_fraction: 0.05",
    )
    sim_fix = SimulationInput.from_yaml(fix_yaml)
    res_fix = sim_fix.run()
    assert res_fix.report.converged
    assert res_fix.metrics["lateral_heat_loss_w"] == pytest.approx(0.05 * 6.0e6, rel=1e-6)
    assert res_fix.report.energy_balance_error < 1.0e-11


def test_strict_single_file_execution_from_manual_and_preset_yaml(tmp_path: Path) -> None:
    pm = PresetManager(tmp_path)
    assy = AssemblyPresetConfig(
        name="assy_3x3_test",
        n_rods=3,
        pitch_m=12.6e-3,
        rod_diameter_m=9.5e-3,
        active_height_m=3.0,
        n_z=8,
        wall_distance_m=6.3e-3,
        lower_nozzle=NozzleConfig(k_loss=1.5, length_m=0.10),
        upper_nozzle=NozzleConfig(k_loss=1.2, length_m=0.10),
        coolant=CoolantConfig(coolant_type="light_water", source="analytic"),
        operating={
            "pressure_out": 15.5e6,
            "t_inlet": 565.0,
            "mass_flux": 3200.0,
            "q_rod_avg": 18000.0,
        },
        fuel={"enabled": False},
    )
    pm.save_preset("assemblies", "assy_3x3_test", assy.model_dump())

    core_p = FullCorePresetConfig(
        name="mini_core_3x3_test",
        assembly_presets={"default": "assy_3x3_test"},
        n_assemblies_side=3,
        symmetry="full",
        n_z=8,
        coolant_override=CoolantConfig(coolant_type="light_water", source="analytic"),
        pressure_out_pa=15.5e6,
        t_inlet_k=565.0,
        total_power_w=5.0e6,
        total_mass_flow_kg_s=45.0,
        inlet_flow={"mode": "center_deviation", "center_deviation_pct": 15.0, "center_deviation_shape": "linear"},
        bypass={"enabled": False},
    )
    pm.save_preset("full_cores", "mini_core_3x3_test", core_p.model_dump())

    # Write a preset-referencing input YAML file
    preset_case_file = tmp_path / "preset_run.yaml"
    preset_case_file.write_text(
        yaml.safe_dump(
            {
                "case": {"name": "preset_run"},
                "full_core_preset": "mini_core_3x3_test",
                "fuel": {"enabled": False},
                "outputs": {"vtk": False, "print_summary": False},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    res1 = run_input_file(preset_case_file, workdir=tmp_path)
    res2 = execute_from_yaml(preset_case_file, workdir=tmp_path, echo_to_console=False)

    f1 = res1.exported_files["resolved_input"]
    l1 = res1.exported_files["run_log"]
    f2 = res2.exported_files["resolved_input"]
    l2 = res2.exported_files["run_log"]

    assert f1.name == "preset_run_full_input_0001.yaml"
    assert l1.name == "preset_run_0001.log"
    assert f2.name == "preset_run_full_input_0002.yaml"
    assert l2.name == "preset_run_0002.log"
    assert f1.is_file() and l1.is_file() and f2.is_file() and l2.is_file()

    # Strict contract: solver ran directly from the generated RUN_NAME_full_input_XXXX.yaml
    assert res1.input.source_path == f1
    assert res2.input.source_path == f2
    assert res1.report.converged
    assert res1.report.mass_balance_error < 1.0e-12
    assert res1.report.energy_balance_error < 1.0e-11

    # Verify log file contains standardized diagnostic header
    log_txt = l1.read_text(encoding="utf-8")
    assert "PySubchannel" in log_txt
    assert "preset_run (#0001)" in log_txt
    assert "preset_run_full_input_0001.yaml" in log_txt

    # Verify center-deviation (+15%) increased center assembly flow over corner while conserving total flow
    assert res1.core_model is not None
    m_in_0 = res1.session.state.mass_flow[0, :]
    assert float(np.sum(m_in_0)) == pytest.approx(45.0, rel=1e-11)
    by_coord = {(s.ay, s.ax): s.mass_flow_in_kg_s for s in res1.assembly_summaries}
    assert by_coord[(1, 1)] > by_coord[(0, 0)]


def test_shifted_sine_axial_profile_exact_peak_conservation_and_2x2_symmetry() -> None:
    """Validate §12.13 shifted-sine axial profile: peak placement, zero-shift equivalence, 2x2 symmetry & conservation."""
    from pysubchannel.backends.base import SolverConfig
    from pysubchannel.backends.numba_cpu import NumbaCPUBackend
    from pysubchannel.core.builders import PWRAssembly, build_axial_power_factors
    from pysubchannel.core.properties import build_analytic_pwr_table
    from pysubchannel.session import SubchannelSession

    z_nodes = np.linspace(0.0, 3.66, 49, dtype=np.float64)
    dz = np.diff(z_nodes)
    z_mid = 0.5 * (z_nodes[:-1] + z_nodes[1:])
    H = float(z_nodes[-1] - z_nodes[0])

    # 1. Zero shift reproduces classical sin(pi * z/H) bit-for-bit
    w0 = build_axial_power_factors(z_nodes, axial_profile="sine", axial_sine_shift=0.0)
    ref = np.sin(np.pi * z_mid / H)
    ref = ref / (float(np.sum(ref * dz)) / H)
    assert np.allclose(w0, ref, rtol=0.0, atol=1e-14)

    # 2. Negative shift -> bottom-peaked; positive shift -> top-peaked; exact integral = 1.0
    w_bot = build_axial_power_factors(z_nodes, axial_profile="sine", axial_sine_shift=-0.20)
    w_top = build_axial_power_factors(z_nodes, axial_profile="sine", axial_sine_shift=+0.20)
    assert abs(float(np.sum(w_bot * dz)) / H - 1.0) < 1e-14
    assert abs(float(np.sum(w_top * dz)) / H - 1.0) < 1e-14
    assert abs(float(z_mid[int(np.argmax(w_bot))]) / H - 0.30) < 0.03
    assert abs(float(z_mid[int(np.argmax(w_top))]) / H - 0.70) < 0.03

    # 3. 2x2 symmetric bundle run: exact symmetry, exact mass/energy conservation, shifted mid-plane T
    assy = PWRAssembly(
        n_rods=2,
        pitch=0.0126,
        rod_diameter=0.0095,
        height=2.0,
        n_z=16,
        wall_distance=0.0063,
        boundary_condition="symmetry",
    )
    fluid = build_analytic_pwr_table()
    cfg = SolverConfig(two_phase=False, max_outer_iter=80, tol_pressure=1e-10, tol_enthalpy=1e-10)
    m_in = 3200.0 * assy.build_geometry().area
    h_in = np.full(assy.build_geometry().n_ch, 1.30e6, dtype=np.float64)

    t_mid_by_shift: dict[float, float] = {}
    t_out_by_shift: dict[float, float] = {}
    for shift in (-0.25, +0.25):
        sess = SubchannelSession.from_assembly(assy, fluid, backend=NumbaCPUBackend(), config=cfg)
        sess.set_inlet_bc(m_in, h_in, 15.5e6)
        q_rod = assy.build_rod_power(
            18000.0,
            z_nodes=sess.geom.z_nodes,
            axial_profile="sine",
            axial_sine_shift=shift,
        )
        sess.set_linear_power(q_rod)
        metrics = sess.solve()
        rep = evaluate_performance(sess.geom, sess.state, sess.fuel_state, metrics)
        assert rep.converged is True
        assert rep.mass_balance_error < 1e-12
        assert rep.energy_balance_error < 1e-11
        # Exact 2x2 corner symmetry (channels 0, 2, 6, 8)
        t_out = sess.state.temperature[-1, :]
        assert np.allclose(t_out[[0, 2, 6, 8]], t_out[0], rtol=1e-12, atol=1e-12)
        t_mid_by_shift[shift] = float(np.mean(sess.state.temperature[8, :]))
        t_out_by_shift[shift] = float(np.mean(t_out))

    # Bottom-peaked heats coolant earlier -> higher mid-plane T, while outlet T matches (same total power!)
    assert t_mid_by_shift[-0.25] > t_mid_by_shift[+0.25] + 1.0
    assert abs(t_out_by_shift[-0.25] - t_out_by_shift[+0.25]) < 0.05


def test_polynomial_4th_order_axial_profile_analytical_conservation_and_validation() -> None:
    """Validate §12.13 custom polynomial up to 4th order in both normalized z/H and physical z [m]."""
    from pysubchannel.core.builders import build_axial_power_factors
    from pysubchannel.io.input_file import SimulationInput
    from pysubchannel.io.runner import run_simulation_input

    z_nodes = np.linspace(0.0, 2.0, 21, dtype=np.float64)
    dz = np.diff(z_nodes)
    z_mid = 0.5 * (z_nodes[:-1] + z_nodes[1:])
    H = 2.0

    # 4th-order polynomial in normalized coordinate xi = z/H
    coeffs = [0.4, 2.5, -2.0, -0.5, 0.2]
    w_norm = build_axial_power_factors(
        z_nodes, axial_profile="polynomial", axial_poly_coeffs=coeffs, axial_poly_coord="normalized"
    )
    xi = z_mid / H
    expected = coeffs[0] + coeffs[1] * xi + coeffs[2] * xi**2 + coeffs[3] * xi**3 + coeffs[4] * xi**4
    expected /= float(np.sum(expected * dz)) / H
    assert np.allclose(w_norm, expected, rtol=1e-13, atol=1e-13)
    assert abs(float(np.sum(w_norm * dz)) / H - 1.0) < 1e-14

    # Equivalent polynomial in physical z [m] (c_k / H^k) gives identical normalized weights!
    coeffs_phys = [coeffs[k] / (H**k) for k in range(5)]
    w_phys = build_axial_power_factors(
        z_nodes, axial_profile="polynomial", axial_poly_coeffs=coeffs_phys, axial_poly_coord="z_m"
    )
    assert np.allclose(w_phys, w_norm, rtol=1e-13, atol=1e-13)

    # Validation guards: negative values, >4th order, out-of-range shift rejected
    with pytest.raises(ValueError, match="negative"):
        build_axial_power_factors(z_nodes, axial_profile="polynomial", axial_poly_coeffs=[0.5, -2.0])
    with pytest.raises(ValueError, match="4th order"):
        build_axial_power_factors(z_nodes, axial_profile="polynomial", axial_poly_coeffs=[1, 0, 0, 0, 0, 1])
    with pytest.raises(ValueError, match="axial_sine_shift"):
        build_axial_power_factors(z_nodes, axial_profile="sine", axial_sine_shift=0.6)

    # Full YAML execution with 4th-order polynomial preserves exact mass & energy conservation
    yaml_poly = """
case:
  name: poly4_bundle
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  wall_distance: 6.3 mm
  height: 2.0 m
  n_z: 12
operating:
  pressure_out: 15.5 MPa
  t_inlet: 292 C
  mass_flux: 3000.0
  q_rod_avg: 15 kW/m
  axial_profile: polynomial
  axial_poly_coeffs: [0.4, 2.5, -2.0, -0.5, 0.2]
  axial_poly_coord: normalized
fluid:
  source: analytic
solver:
  two_phase: false
  max_outer_iter: 40
fuel:
  enabled: false
"""
    sim = SimulationInput.from_yaml(yaml_poly)
    assert sim.operating.axial_profile == "polynomial"
    assert sim.operating.axial_poly_coeffs == (0.4, 2.5, -2.0, -0.5, 0.2)
    run_res = run_simulation_input(sim, save_bundle=False)
    assert run_res.report.converged
    assert run_res.report.mass_balance_error < 1e-12
    assert run_res.report.energy_balance_error < 1e-11
