from __future__ import annotations

import ast
import json
from pathlib import Path

from pysubchannel.core.state import FluidTable2D

REPO_ROOT = Path(__file__).resolve().parent.parent
PSBT_VAL_ROOT = REPO_ROOT / "validation" / "psbt"
BASELINE_V040 = PSBT_VAL_ROOT / "results" / "v0.4.0"


def test_psbt_reference_dataset_integrity() -> None:
    """Verify presence and completeness of the experimental PSBT + SUBCHANFLOW dataset stored in the repo."""
    ds_path = PSBT_VAL_ROOT / "data" / "psbt_reference_dataset.json"
    assert ds_path.is_file(), f"Missing reference dataset: {ds_path}"

    ds = json.loads(ds_path.read_text(encoding="utf-8"))
    assert ds["meta"]["schema_version"] == 1
    vol1 = ds["vol1"]

    expected_counts = {
        "S1": 43,
        "S2": 43,
        "S3": 20,
        "S4": 20,
        "A1": 59,
        "B5": 73,
        "A0": 70,
        "A2": 76,
        "A3": 57,
        "A4": 76,
        "A8": 93,
        "A13": 60,
    }
    for key, n_exp in expected_counts.items():
        assert len(vol1[key]) == n_exp, f"Series {key}: expected {n_exp}, got {len(vol1[key])}"

    # A1: 59 tests x 36 subchannels (2,124 thermocouples)
    assert all(len(r["t_exp_36"]) == 36 and len(r["t_scf_36"]) == 36 for r in vol1["A1"])
    # A3: 47 non-clipped runs <= 8 MW aligned + 10 clipped > 8 MW
    a3_non_clipped = [r for r in vol1["A3"] if r.get("q_crit_exp_mw") is not None]
    assert len(a3_non_clipped) == 47
    # B7 transients (7T) and transient DNB (Table 10)
    assert set(ds["transient_b7_svg"].keys()) == {"7T_PI", "7T_FR", "7T_DP", "7T_TI"}
    assert len(ds["transient_dnb_table10"]) == 8


def test_psbt_offline_iapws_table_loads() -> None:
    """Ensure the compressed IAPWS-IF97 table loads without CoolProp and covers the full PSBT range."""
    npz_path = PSBT_VAL_ROOT / "data" / "iapws_psbt_full.npz"
    assert npz_path.is_file(), f"Missing compressed IAPWS table: {npz_path}"

    fluid = FluidTable2D.load_npz(npz_path)
    assert fluid.p_min <= 4.5e6
    assert fluid.p_max >= 17.5e6
    assert fluid.h_min <= 0.30e6
    assert fluid.h_max >= 2.90e6
    assert fluid.rho.shape == (66, 261)


def test_psbt_v040_frozen_baseline_and_runners() -> None:
    """Ensure integrity of the frozen v0.4.0 reference baseline, figures, batch runners, and CLI scripts."""
    assert (REPO_ROOT / "CHANGELOG.md").is_file()
    assert (PSBT_VAL_ROOT / "README.md").is_file()
    assert (PSBT_VAL_ROOT / "run_psbt_validation.bat").is_file()
    assert (PSBT_VAL_ROOT / "run_psbt_validation.sh").is_file()

    # Python scripts parse without syntax errors
    for script in ("run_validation.py", "plot_validation.py"):
        sp = PSBT_VAL_ROOT / "scripts" / script
        assert sp.is_file(), f"Missing script: {sp}"
        ast.parse(sp.read_text(encoding="utf-8"), filename=str(sp))

    # Frozen v0.4.0 reference baseline
    assert (BASELINE_V040 / "REPORT.md").is_file()
    assert (BASELINE_V040 / "validation_results.json").is_file()

    s040 = json.loads((BASELINE_V040 / "summary.json").read_text(encoding="utf-8"))
    assert s040["pysubchannel_version"] == "0.4.0"

    # Exact conservation (steady-state + 7T transient)
    cons = s040["conservation"]
    assert cons["a1_beta006_max_mass_err"] < 1e-12
    assert cons["a1_beta006_max_energy_err"] < 1e-11
    assert cons["b5_max_mass_err"] < 1e-12
    assert cons["b5_max_energy_err"] < 1e-11
    assert cons["transient_7t_max_mass_err"] < 1e-12
    assert cons["transient_7t_max_energy_err"] < 1e-11

    # Quantitative accuracy against SUBCHANFLOW and dynamic 7T improvement over quasi-steady
    assert s040["sec_31_mean_rmse"]["py_df"] < s040["sec_31_mean_rmse"]["scf"]
    s34 = s040["sec_34_transient_b7_mean_rmse"]
    assert s34["py_trans"] < s34["py_qs"]
    assert s34["py_trans"] < 0.055
    assert "py_trans_power_rel_rmse_pct" in s040["sec_36_transient_dnb"]

    # All 6 comparative figures (PNG + SVG) present in the v0.4.0 baseline
    fig_dir = BASELINE_V040 / "figures"
    for stem in (
        "fig1_single_subchannel_void",
        "fig2_mixing_a1_calibration",
        "fig3_bundle_b5_void",
        "fig4_transient_b7_void",
        "fig5_steady_dnb_chf",
        "fig6_transient_dnb_and_summary",
    ):
        assert (fig_dir / f"{stem}.png").is_file()
        assert (fig_dir / f"{stem}.svg").is_file()
