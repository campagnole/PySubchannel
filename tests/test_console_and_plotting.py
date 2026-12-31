"""Deterministic tests for OpenMC-style output, power metrics, plotting, and 2G UO2 flux."""

from __future__ import annotations

import builtins
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pysubchannel.coupling import (
    EV_TO_JOULE,
    normalize_fuel_pellet_flux_2g,
    synthesize_surrogate_fuel_flux_2g,
)
from pysubchannel.io import (
    compute_power_change_metrics,
    format_openmc_style_banner,
    format_phase_header,
    format_power_update_block,
    plot_coupling_global_evolution,
)
from pysubchannel.io.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_banner_and_phase_header_are_cp1252_ascii_safe() -> None:
    banner = format_openmc_style_banner(
        title="PySubchannel Test",
        mode="steady-state",
        case_name="pwr_3x3",
        metadata={"Total Power": "1.2500 MW", "Mesh": "16 ch x 10 z"},
    )
    phase = format_phase_header("OPENMC TRANSPORT - ITER 1/5")
    for text in (banner, phase):
        text.encode("ascii")
        text.encode("cp1252")
    assert "PySubchannel" in banner
    assert "pwr_3x3" in banner
    assert "1.2500 MW" in banner
    assert "===>" in phase and "<===" in phase


def test_compute_power_change_metrics_analytical() -> None:
    p_prev = np.array([[[10.0, 10.0], [10.0, 10.0]]], dtype=np.float64)
    p_curr = np.array([[[12.0, 8.0], [10.0, 10.0]]], dtype=np.float64)
    p_raw = np.array([[[14.0, 6.0], [10.0, 10.0]]], dtype=np.float64)
    z_c = np.array([0.75], dtype=np.float64)

    m = compute_power_change_metrics(
        p_curr,
        p_prev,
        p_raw_w=p_raw,
        z_centers_m=z_c,
        omega_used=0.5,
        is_initial_comparison=False,
    )
    assert math.isclose(m.p_prev_total_w, 40.0, rel_tol=1e-12)
    assert math.isclose(m.p_curr_total_w, 40.0, rel_tol=1e-12)
    assert math.isclose(m.delta_p_total_pct, 0.0, abs_tol=1e-12)
    # diff = [+2, -2, 0, 0], P_avg = 10 => RMS = sqrt((0.04+0.04)/4) = sqrt(0.02)
    assert math.isclose(m.rms_rel, math.sqrt(0.02), rel_tol=1e-12)
    assert math.isclose(m.max_rel, 0.2, rel_tol=1e-12)
    assert m.rms_raw_rel is not None and math.isclose(m.rms_raw_rel, math.sqrt(0.08), rel_tol=1e-12)
    assert m.max_raw_rel is not None and math.isclose(m.max_raw_rel, 0.4, rel_tol=1e-12)
    assert m.max_loc == (0, 0, 0)
    assert m.max_z_m == pytest.approx(0.75)
    assert math.isclose(m.fq_prev, 1.0, rel_tol=1e-12)
    assert math.isclose(m.fq_curr, 1.2, rel_tol=1e-12)
    assert math.isclose(m.delta_fq_pct, 20.0, rel_tol=1e-12)
    expected_l2 = math.sqrt(8.0) / math.sqrt(144.0 + 64.0 + 100.0 + 100.0)
    assert math.isclose(m.l2_rel, expected_l2, rel_tol=1e-12)

    blk = format_power_update_block(m)
    assert "[POWER UPDATED]" in blk
    assert "OpenMC Raw Delta" in blk
    assert "z=0.750 m" in blk


def test_cli_run_prints_banner_and_progress_and_quiet_is_silent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case_yaml = REPO_ROOT / "examples" / "bundles" / "pwr_3x3.yaml"
    rc = cli_main(["run", str(case_yaml), "--output-dir", str(tmp_path / "out1"), "--no-vtk"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "%%%%%%%%%%%%" in out
    assert "STEADY-STATE THERMAL-HYDRAULICS" in out
    assert "T_out_avg" in out

    rc_q = cli_main(
        ["run", str(case_yaml), "--output-dir", str(tmp_path / "out2"), "--no-vtk", "--quiet"]
    )
    assert rc_q == 0
    out_q = capsys.readouterr().out
    assert out_q == ""


def test_cli_transient_prints_step_progress(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tr_yaml = REPO_ROOT / "examples" / "transients" / "transient_power_ramp.yaml"
    rc = cli_main(["run", str(tr_yaml), "--output-dir", str(tmp_path / "tr_out"), "--no-vtk"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "TRANSIENT THERMAL-HYDRAULICS" in out
    assert "dP_tot(%)" in out
    assert "P_tot(MW)" in out


def test_plot_coupling_global_evolution_and_lazy_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("matplotlib")
    rows_1 = [
        {
            "iteration": 1,
            "t_fuel_cl_max_k": 1450.0,
            "t_fuel_eff_max_k": 1050.0,
            "t_clad_max_k": 618.0,
            "t_out_mixed_k": 598.0,
            "t_out_max_k": 602.0,
            "void_out_avg": 0.0,
            "void_max": 0.0,
            "power_rms_rel": 0.12,
            "power_rms_raw_rel": 0.12,
            "power_max_rel": 0.25,
        }
    ]
    png1 = plot_coupling_global_evolution(rows_1, tmp_path / "evo1.png")
    assert png1 is not None and png1.is_file() and png1.stat().st_size > 1000

    rows_3 = [
        *rows_1,
        {
            "iteration": 2,
            "t_fuel_cl_max_k": 1420.0,
            "t_fuel_eff_max_k": 1030.0,
            "t_clad_max_k": 616.0,
            "t_out_mixed_k": 597.5,
            "t_out_max_k": 601.0,
            "void_out_avg": 0.02,
            "void_max": 0.08,
            "power_rms_rel": 0.03,
            "power_rms_raw_rel": 0.06,
            "power_max_rel": 0.07,
        },
        {
            "iteration": 3,
            "t_fuel_cl_max_k": 1418.0,
            "t_fuel_eff_max_k": 1029.0,
            "t_clad_max_k": 615.8,
            "t_out_mixed_k": 597.4,
            "t_out_max_k": 600.8,
            "void_out_avg": 0.019,
            "void_max": 0.078,
            "power_rms_rel": 0.004,
            "power_rms_raw_rel": 0.008,
            "power_max_rel": 0.01,
        },
    ]
    png3 = plot_coupling_global_evolution(rows_3, tmp_path / "evo3.png")
    assert png3 is not None and png3.is_file() and png3.stat().st_size > 1000

    real_import = builtins.__import__

    def _block_mpl(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("matplotlib blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_mpl)
    assert plot_coupling_global_evolution(rows_3, tmp_path / "evo_blocked.png") is None


def test_normalize_fuel_pellet_flux_2g_quarter_invariance_and_analytical() -> None:
    """Validate phi = S * T / V_fuel (<1e-12), 1/4 vs. full invariance, and zero in guide tubes."""
    n_z = 3
    n_full = 5
    n_q = 3
    r_f = 4.1e-3
    dz = np.array([0.5, 0.7, 0.8], dtype=np.float64)
    p_tot = 1.0e6

    # Guide tube at center (2,2)
    gt_full = np.zeros((n_full, n_full), dtype=bool)
    gt_full[2, 2] = True

    # Full symmetric field (volume-integrated heating and track-length tallies)
    ax = np.array([0.8, 1.3, 0.9], dtype=np.float64)
    p_raw_full = np.zeros((n_z, n_full, n_full), dtype=np.float64)
    t_th_full = np.zeros_like(p_raw_full)
    t_fa_full = np.zeros_like(p_raw_full)
    for k in range(n_z):
        for ry in range(n_full):
            for rx in range(n_full):
                if gt_full[ry, rx]:
                    continue
                rad = 1.0 + 0.1 * ((ry - 2) ** 2 + (rx - 2) ** 2)
                p_raw_full[k, ry, rx] = ax[k] * dz[k] * rad * 1.0e6
                t_th_full[k, ry, rx] = ax[k] * dz[k] * rad * 2.5
                t_fa_full[k, ry, rx] = ax[k] * dz[k] * rad * 11.0

    # Build the exact 1/4-core equivalent (half-cell weights on reflective boundaries)
    w_sym = np.ones((n_q, n_q), dtype=np.float64)
    w_sym[0, :] *= 0.5
    w_sym[:, 0] *= 0.5
    p_raw_q = p_raw_full[:, 2:, 2:] * w_sym[None, :, :]
    t_th_q = t_th_full[:, 2:, 2:] * w_sym[None, :, :]
    t_fa_q = t_fa_full[:, 2:, 2:] * w_sym[None, :, :]

    res_full = normalize_fuel_pellet_flux_2g(
        t_th_full,
        t_fa_full,
        p_raw_full,
        total_power_w=p_tot,
        r_fuel_m=r_f,
        dz_m=dz,
        quarter_symmetry=False,
        guide_tube_mask_full=gt_full,
    )
    res_q = normalize_fuel_pellet_flux_2g(
        t_th_q,
        t_fa_q,
        p_raw_q,
        total_power_w=p_tot,
        r_fuel_m=r_f,
        dz_m=dz,
        quarter_symmetry=True,
        guide_tube_mask_full=gt_full,
    )

    assert np.allclose(res_full.flux_thermal_n_m2_s, res_q.flux_thermal_n_m2_s, rtol=1e-12, atol=0.0)
    assert np.allclose(res_full.flux_fast_n_m2_s, res_q.flux_fast_n_m2_s, rtol=1e-12, atol=0.0)
    assert np.all(res_full.flux_thermal_n_m2_s[:, gt_full] == 0.0)
    assert np.all(res_q.flux_fast_n_m2_s[:, gt_full] == 0.0)

    # Check pointwise analytical formula phi = S * T[m/src] / V_fuel
    s_exact = p_tot / (float(np.sum(p_raw_full)) * EV_TO_JOULE)
    vol_0 = math.pi * r_f * r_f * dz[0]
    phi_th_ex = s_exact * (t_th_full[0, 0, 0] * 1.0e-2) / vol_0
    assert math.isclose(res_full.flux_thermal_n_m2_s[0, 0, 0], phi_th_ex, rel_tol=1e-12)
    assert math.isclose(res_full.fast_to_thermal_ratio[0, 0, 0], 11.0 / 2.5, rel_tol=1e-12)

    # Surrogate synthesis check
    syn = synthesize_surrogate_fuel_flux_2g(
        np.broadcast_to(np.where(gt_full[None, :, :], 0.0, 2000.0), (n_z, n_full, n_full)).copy(),
        np.full((n_z, n_full, n_full), 710.0),
        r_fuel_m=r_f,
        dz_m=dz,
        guide_tube_mask=gt_full,
    )
    assert np.all(syn.flux_thermal_n_m2_s[:, ~gt_full] > 0.0)
    assert np.all(syn.flux_fast_n_m2_s[:, ~gt_full] > syn.flux_thermal_n_m2_s[:, ~gt_full])
    assert np.all(syn.flux_thermal_n_m2_s[:, gt_full] == 0.0)
