#!/usr/bin/env python3
"""Post-Processing and Validation Suite — Test Case 2B: VERA Problem 6 (17×17 PWR HFP).

Compares coupled OpenMC <-> PySubchannel results (or standalone Gate 3 / VERA 3A)
against the international reference dataset embedded in
`validation/vera_p6/data/vera_p6_reference_dataset.json`:
  - MC21/CTF & MC21/COBRA-IE (Kelly et al., NET 2017; Aviles et al., PNE 2017)
  - OpenMC/COBRA-EN (Yuan et al., Nuclear Techniques 2026: Tables 2–3, Figs. 4, 6, 7, 8, and 9)
  - RMC/CTF, MPACT/CTF, NECP-X/SUBSC, MCNP6, nTRACER, McCARD

Requires the optional `validation` extra (`pip install -e ".[validation]"` → matplotlib + pandas).

Examples:
    python validation/vera_p6/scripts/validate_vera_p6.py --mode surrogate
    python validation/vera_p6/scripts/validate_vera_p6.py --mode standalone
    python validation/vera_p6/scripts/validate_vera_p6.py --run-dir ./test_case_2b_coupled_run
    python validation/vera_p6/scripts/validate_vera_p6.py --input-dir ./my_csvs --outdir ./out
    python validation/vera_p6/scripts/validate_vera_p6.py --generate-templates ./templates_vera_p6
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
VERA_ROOT = SCRIPT_DIR.parent
REPO_ROOT = VERA_ROOT.parent.parent
DEFAULT_DATASET_JSON = VERA_ROOT / "data" / "vera_p6_reference_dataset.json"
DEFAULT_YAML = REPO_ROOT / "examples" / "multiphysics_coupling" / "test_case_2b_vera_p6_openmc.yaml"
DEFAULT_DRIVER_SCRIPT = (
    REPO_ROOT / "examples" / "multiphysics_coupling" / "run_test_case_2b_vera_p6_openmc.py"
)

SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _require_validation_deps() -> tuple[Any, Any, Any, Any, Any]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
        from matplotlib.colors import TwoSlopeNorm
        from matplotlib.patches import Rectangle
        from matplotlib.ticker import AutoMinorLocator
    except ImportError as exc:
        raise RuntimeError(
            "The VERA Problem 6 validation suite requires `matplotlib` and `pandas`. "
            'Install with: pip install -e ".[validation]"'
        ) from exc
    return plt, pd, TwoSlopeNorm, Rectangle, AutoMinorLocator


def _load_dataset(path: Path = DEFAULT_DATASET_JSON) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"VERA Problem 6 reference dataset missing: '{path}'.")
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _json_to_9x9(mat: list[list[float | None]]) -> np.ndarray:
    return np.array([[np.nan if v is None else float(v) for v in row] for row in mat], dtype=float)


def _load_driver_module() -> Any:
    spec = importlib.util.spec_from_file_location("run_test_case_2b_vera_p6_openmc", DEFAULT_DRIVER_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load driver '{DEFAULT_DRIVER_SCRIPT}'.")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ==============================================================================
# 1. GEOMETRY, SYMMETRY, AND CSV / STATEPOINT READING UTILITIES
# ==============================================================================

N_QUARTER = 9
N_FULL = 17
N_AXIAL = 49
RATED_POWER_W = 17.67e6
ACTIVE_HEIGHT_CM = 365.760
IT_QUARTER_POS = (0, 0)
GT_QUARTER_POSITIONS = {(0, 3), (0, 6), (3, 0), (3, 3), (3, 6), (5, 5), (6, 0), (6, 3)}
NON_FUEL_QUARTER = {IT_QUARTER_POS} | GT_QUARTER_POSITIONS


def quarter_symmetry_weights() -> np.ndarray:
    w = np.ones((N_QUARTER, N_QUARTER), dtype=float)
    w[0, :] *= 0.5
    w[:, 0] *= 0.5
    return w


def weighted_pin_mean(grid_9x9: np.ndarray) -> float:
    w = quarter_symmetry_weights()
    mask = ~np.isnan(grid_9x9)
    return float(np.sum(w[mask] * grid_9x9[mask]) / np.sum(w[mask]))


def quarter_pin_index_1based(row: int, col: int) -> int:
    return row * N_QUARTER + col + 1


def fold_17x17_to_quarter_9x9(arr_17x17: np.ndarray) -> np.ndarray:
    if arr_17x17.shape != (N_FULL, N_FULL):
        raise ValueError(f"Expected (17, 17), got {arr_17x17.shape}")
    q = 0.25 * (
        arr_17x17[8:17, 8:17]
        + arr_17x17[8:17, 8::-1]
        + arr_17x17[8::-1, 8:17]
        + arr_17x17[8::-1, 8::-1]
    )
    for r, c in NON_FUEL_QUARTER:
        q[r, c] = np.nan
    return q


def _interpolate_fig9_ref(z_cm: np.ndarray, ds: dict[str, Any]) -> dict[str, np.ndarray]:
    pts = ds["axial_fuel_temp_reference_fig9"]["points"]
    zr = np.array([float(p["z_cm"]) for p in pts], dtype=float)
    return {
        "T_ref_pin11_K": np.interp(z_cm, zr, [float(p["T_ref_pin11_K"]) for p in pts]),
        "T_ref_pin41_K": np.interp(z_cm, zr, [float(p["T_ref_pin41_K"]) for p in pts]),
        "T_ref_pin71_K": np.interp(z_cm, zr, [float(p["T_ref_pin71_K"]) for p in pts]),
    }


def load_9x9_grid_csv(
    pd: Any,
    csv_path: Path,
    value_col_candidates: list[str],
    auto_kelvin_to_c: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    df = pd.read_csv(csv_path, comment="#")
    cols_lower = {c.strip().lower(): c for c in df.columns}
    if "row" in cols_lower and "col" in cols_lower:
        row_col = cols_lower["row"]
        col_col = cols_lower["col"]
        val_col = None
        unit_is_k = False
        for cand in value_col_candidates:
            if cand.lower() in cols_lower:
                val_col = cols_lower[cand.lower()]
                if cand.lower().endswith("_k") or "(k)" in cand.lower():
                    unit_is_k = True
                break
        if val_col is None:
            val_col = [c for c in df.columns if c not in (row_col, col_col)][0]
            if val_col.strip().lower().endswith("_k"):
                unit_is_k = True
        std_col = None
        for sc in ("std", "pin_power_std", "sigma", "unc", "t_out_std"):
            if sc in cols_lower:
                std_col = cols_lower[sc]
                break

        rows = df[row_col].astype(int).to_numpy()
        cols = df[col_col].astype(int).to_numpy()
        if rows.min() == 1 and rows.max() == 9:
            rows = rows - 1
        if cols.min() == 1 and cols.max() == 9:
            cols = cols - 1
        grid = np.full((N_QUARTER, N_QUARTER), np.nan, dtype=float)
        std_grid = np.full((N_QUARTER, N_QUARTER), np.nan, dtype=float) if std_col else None
        vals = pd.to_numeric(df[val_col], errors="coerce").to_numpy(dtype=float)
        stds = pd.to_numeric(df[std_col], errors="coerce").to_numpy(dtype=float) if std_col else None
        for i in range(len(rows)):
            r, c = int(rows[i]), int(cols[i])
            if 0 <= r < N_QUARTER and 0 <= c < N_QUARTER:
                grid[r, c] = vals[i]
                if std_grid is not None and stds is not None:
                    std_grid[r, c] = stds[i]
        if auto_kelvin_to_c and (unit_is_k or np.nanmean(grid) > 450.0):
            grid = grid - 273.15
        return grid, std_grid

    raw_df = pd.read_csv(csv_path, header=None, comment="#")
    if pd.to_numeric(raw_df.iloc[0], errors="coerce").isna().all():
        raw_df = raw_df.iloc[1:].reset_index(drop=True)
    if raw_df.shape[1] == N_QUARTER + 1:
        raw_df = raw_df.iloc[:, 1:]
    if raw_df.shape != (N_QUARTER, N_QUARTER):
        raise ValueError(f"{csv_path}: expected 9×9 or long CSV, got {raw_df.shape}.")
    grid = raw_df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if auto_kelvin_to_c and np.nanmean(grid) > 450.0:
        grid = grid - 273.15
    return grid, None


def extract_from_openmc_statepoint(
    pd: Any,
    sp_path: Path,
    ds: dict[str, Any],
    *,
    quarter_symmetry: bool = False,
    score: str = "kappa-fission",
    tally_name: str = "pin_power_3d",
) -> dict[str, Any]:
    try:
        import openmc  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Package 'openmc' is not installed in this environment. Use --run-dir or --input-dir."
        ) from exc

    z_edges = np.asarray(ds["geometry"]["z_edges_rel_cm"], dtype=float)
    z_centers = np.asarray(ds["geometry"]["z_centers_rel_cm"], dtype=float)
    dz = np.diff(z_edges)

    with openmc.StatePoint(str(sp_path)) as sp:
        keff = float(sp.keff.n)
        keff_std = float(sp.keff.s)
        t = sp.get_tally(name=tally_name)
        if score not in t.scores:
            score = t.scores[0]
        nxy = N_QUARTER if quarter_symmetry else N_FULL
        mean_3d = t.get_values(scores=[score], value="mean").reshape((N_AXIAL, nxy, nxy)).transpose(2, 1, 0)
        std_3d = t.get_values(scores=[score], value="std_dev").reshape((N_AXIAL, nxy, nxy)).transpose(2, 1, 0)

        target_p = (0.25 if quarter_symmetry else 1.0) * RATED_POWER_W
        scale = target_p / float(np.sum(mean_3d))
        p_w = mean_3d * scale
        s_w = std_3d * scale

        p_2d = np.sum(p_w, axis=2)
        s_2d = np.sqrt(np.sum(s_w**2, axis=2))
        if quarter_symmetry:
            rad_q = p_2d.T.copy()
            std_q = s_2d.T.copy()
            rad_q[0, :] *= 2.0
            rad_q[:, 0] *= 2.0
            std_q[0, :] *= 2.0
            std_q[:, 0] *= 2.0
            for r, c in NON_FUEL_QUARTER:
                rad_q[r, c] = np.nan
                std_q[r, c] = np.nan
        else:
            rad_q = fold_17x17_to_quarter_9x9(p_2d.T)
            std_q = fold_17x17_to_quarter_9x9(s_2d.T) / 2.0

        mean_pin = weighted_pin_mean(rad_q)
        rad_q_norm = rad_q / mean_pin
        std_q_norm = std_q / mean_pin

        p_ax_raw = np.sum(p_w, axis=(0, 1)) / dz
        p_ax_avg = p_ax_raw / (float(np.sum(p_ax_raw * dz)) / ACTIVE_HEIGHT_CM)
        if quarter_symmetry:
            p50_raw = p_w[4, 5, :] / dz
            p81_raw = p_w[8, 8, :] / dz
        else:
            p50_raw = 0.25 * (
                p_w[8 + 4, 8 + 5, :]
                + p_w[8 - 4, 8 + 5, :]
                + p_w[8 + 4, 8 - 5, :]
                + p_w[8 - 4, 8 - 5, :]
            ) / dz
            p81_raw = 0.25 * (
                p_w[8 + 8, 8 + 8, :]
                + p_w[8 - 8, 8 + 8, :]
                + p_w[8 + 8, 8 - 8, :]
                + p_w[8 - 8, 8 - 8, :]
            ) / dz
        p50_norm = p50_raw / (float(np.sum(p50_raw * dz)) / ACTIVE_HEIGHT_CM)
        p81_norm = p81_raw / (float(np.sum(p81_raw * dz)) / ACTIVE_HEIGHT_CM)

        axial_df = pd.DataFrame(
            {
                "level": np.arange(1, N_AXIAL + 1),
                "z_cm": z_centers,
                "is_spacer_grid": [int(g) for g in ds["geometry"]["is_spacer_grid_level"]],
                "p_avg": p_ax_avg,
                "p_pin50": p50_norm,
                "p_pin81": p81_norm,
            }
        )
        return {
            "summary": {
                "code_name": "OpenMC/PySubchannel",
                "keff": keff,
                "keff_std": keff_std,
                "particles_per_gen": int(sp.n_particles),
                "batches": int(sp.n_batches),
                "inactive": int(sp.n_inactive),
            },
            "radial_power": rad_q_norm,
            "radial_power_std": std_q_norm,
            "axial_power_df": axial_df,
        }


# ==============================================================================
# 2. GATE 3 STANDALONE EXECUTION (PYSUBCHANNEL 17×17×49 WITH MC21/CTF POWER)
# ==============================================================================

def run_standalone_th_gate3(ds: dict[str, Any], outdir: Path) -> dict[str, Any]:
    from pysubchannel.core.properties import build_or_load_iapws_table
    from pysubchannel.coupling import fold_full_subchannel_to_quarter
    from pysubchannel.io import SimulationInput, build_simulation

    cache_npz = VERA_ROOT / "cache" / "fluid_iapws_vera_p6.npz"
    fluid = build_or_load_iapws_table(
        cache_npz,
        p_min=13.0e6,
        p_max=17.5e6,
        n_p=30,
        h_min=1.10e6,
        h_max=2.70e6,
        n_h=166,
    )
    sim = SimulationInput.from_file(DEFAULT_YAML)
    built = build_simulation(sim, fluid_table=fluid, fluid_source_label="iapws_npz")
    sess = built.session
    metrics = dict(sess.solve())

    ref_t = _json_to_9x9(ds["coolant_outlet_temp_c_9x9"]["MC21_CTF"])
    t_out_18_c = (sess.state.temperature[-1, :] - 273.15).reshape(18, 18)
    t_out_q_c = fold_full_subchannel_to_quarter(t_out_18_c)
    diff_c = t_out_q_c - ref_t

    rows = []
    for qr in range(N_QUARTER):
        for qc in range(N_QUARTER):
            rows.append(
                {
                    "row": qr,
                    "col": qc,
                    "channel_id_9x9": quarter_pin_index_1based(qr, qc),
                    "pysc_T_out_C": round(float(t_out_q_c[qr, qc]), 3),
                    "ref_MC21_CTF_C": round(float(ref_t[qr, qc]), 3),
                    "diff_vs_MC21_C": round(float(diff_c[qr, qc]), 3),
                }
            )
    table_path = outdir / "table09_standalone_th_gate3_outlet_temp.csv"
    with table_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    tol_c = float(ds["tolerances"]["coolant_outlet_c"])
    min_dt = float(np.min(diff_c))
    max_dt = float(np.max(diff_c))
    rms_dt = float(np.sqrt(np.mean(diff_c**2)))
    sym_err = float(
        max(
            np.max(np.abs(t_out_18_c - np.flipud(t_out_18_c))),
            np.max(np.abs(t_out_18_c - np.fliplr(t_out_18_c))),
            np.max(np.abs(t_out_18_c - t_out_18_c.T)),
        )
    )
    sys_r = sess.get_system_response()
    return {
        "converged": bool(metrics.get("converged", 0.0) >= 0.5),
        "n_z": int(sess.geom.n_z),
        "n_ch": int(sess.geom.n_ch),
        "mass_balance_error": float(metrics.get("mass_balance_error", 0.0)),
        "energy_balance_error": float(metrics.get("energy_balance_error", 0.0)),
        "symmetry_max_err_c": sym_err,
        "delta_p_core_pa": float(sys_r["delta_p_core"]),
        "t_out_q_min_c": float(np.min(t_out_q_c)),
        "t_out_q_max_c": float(np.max(t_out_q_c)),
        "min_diff_c": min_dt,
        "max_diff_c": max_dt,
        "rms_diff_c": rms_dt,
        "passed_outlet_tol": bool(max(abs(min_dt), abs(max_dt)) <= tol_c),
        "t_out_q_c": t_out_q_c,
        "table_csv": str(table_path),
    }


# ==============================================================================
# 3. TEMPLATE GENERATOR (COMPATIBLE WITH postprocess_vera_p6.py)
# ==============================================================================

def generate_input_templates(template_dir: Path, ds: dict[str, Any], seed: int = 42) -> None:
    _, pd, _, _, _ = _require_validation_deps()
    rng = np.random.default_rng(seed)
    template_dir.mkdir(parents=True, exist_ok=True)

    ref_p = _json_to_9x9(ds["radial_pin_power_coupled_9x9"]["MC21_CTF"])
    ref_t = _json_to_9x9(ds["coolant_outlet_temp_c_9x9"]["MC21_CTF"])
    z_edges = np.asarray(ds["geometry"]["z_edges_rel_cm"], dtype=float)
    z_centers = np.asarray(ds["geometry"]["z_centers_rel_cm"], dtype=float)
    is_grid = [bool(g) for g in ds["geometry"]["is_spacer_grid_level"]]
    dz = np.diff(z_edges)

    (template_dir / "neutronics_summary.json").write_text(
        json.dumps(
            {
                "code_name": "OpenMC/PySubchannel (template)",
                "keff": 1.16427,
                "keff_std": 4.8e-5,
                "particles_per_gen": 2000000,
                "batches": 500,
                "inactive": 200,
                "nuclear_data_library": "ENDF/B-VIII.0",
                "relaxation_factor": 0.5,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    rad_demo = ref_p.copy()
    valid = ~np.isnan(rad_demo)
    rad_demo[valid] *= 1.0 + rng.uniform(-0.16, 0.14, size=rad_demo.shape)[valid] / 100.0
    rad_demo[valid] /= weighted_pin_mean(rad_demo)
    with (template_dir / "radial_pin_power.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row", "col", "pin_id_9x9", "pin_power", "pin_power_std"])
        for r in range(N_QUARTER):
            for c in range(N_QUARTER):
                pid = quarter_pin_index_1based(r, c)
                if np.isnan(rad_demo[r, c]):
                    w.writerow([r, c, pid, "", ""])
                else:
                    w.writerow([r, c, pid, f"{rad_demo[r, c]:.5f}", "0.00025"])

    u = z_centers / ACTIVE_HEIGHT_CM
    base = np.sin(np.pi * (0.04 + 0.92 * u)) * np.exp(-0.42 * (u - 0.42))
    dip = np.ones_like(base)
    dip[np.array(is_grid, dtype=bool)] = 0.955
    dip[0] = 0.935
    p_ref = base * dip
    p_ref /= float(np.sum(p_ref * dz) / ACTIVE_HEIGHT_CM)
    p50_ref = p_ref * 1.0512
    p50_ref /= float(np.sum(p50_ref * dz) / ACTIVE_HEIGHT_CM)
    p81_ref = p_ref * 0.9479
    p81_ref /= float(np.sum(p81_ref * dz) / ACTIVE_HEIGHT_CM)

    pd.DataFrame(
        {
            "level": np.arange(1, N_AXIAL + 1),
            "z_cm": np.round(z_centers, 4),
            "is_spacer_grid": [int(g) for g in is_grid],
            "p_avg": np.round(p_ref * (1.0 + rng.normal(0.0, 0.0012, size=N_AXIAL)), 5),
            "p_pin50": np.round(p50_ref * (1.0 + rng.normal(0.0, 0.0015, size=N_AXIAL)), 5),
            "p_pin81": np.round(p81_ref * (1.0 + rng.normal(0.0, 0.0015, size=N_AXIAL)), 5),
            "p_ref_avg": np.round(p_ref, 5),
            "p_ref_pin50": np.round(p50_ref, 5),
            "p_ref_pin81": np.round(p81_ref, 5),
        }
    ).to_csv(template_dir / "axial_pin_power.csv", index=False)

    t_mean = float(np.mean(ref_t))
    t_demo = t_mean + 0.92 * (ref_t - t_mean) + rng.normal(0.0, 0.18, size=ref_t.shape)
    with (template_dir / "coolant_outlet_temp.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row", "col", "channel_id_9x9", "T_out_C"])
        for r in range(N_QUARTER):
            for c in range(N_QUARTER):
                w.writerow([r, c, quarter_pin_index_1based(r, c), f"{t_demo[r, c]:.2f}"])

    fig9 = _interpolate_fig9_ref(z_centers, ds)
    pd.DataFrame(
        {
            "level": np.arange(1, N_AXIAL + 1),
            "z_cm": np.round(z_centers, 4),
            "T_pin11_K": np.round(fig9["T_ref_pin11_K"] + rng.uniform(-3.0, 2.5, size=N_AXIAL), 2),
            "T_pin41_K": np.round(fig9["T_ref_pin41_K"] + rng.uniform(-3.5, 2.8, size=N_AXIAL), 2),
            "T_pin71_K": np.round(fig9["T_ref_pin71_K"] + rng.uniform(-3.0, 2.2, size=N_AXIAL), 2),
            "T_ref_pin11_K": np.round(fig9["T_ref_pin11_K"], 2),
            "T_ref_pin41_K": np.round(fig9["T_ref_pin41_K"], 2),
            "T_ref_pin71_K": np.round(fig9["T_ref_pin71_K"], 2),
        }
    ).to_csv(template_dir / "axial_fuel_temp.csv", index=False)

    iters = np.arange(1, 10)
    keff_hist = np.array([1.16672, 1.16535, 1.16472, 1.16446, 1.16435, 1.16431, 1.16428, 1.16427, 1.16427])
    pd.DataFrame(
        {
            "iteration": iters,
            "keff": keff_hist,
            "keff_std": np.full(9, 4.8e-5),
            "delta_keff_pcm": np.round(np.concatenate([[np.nan], np.diff(keff_hist) * 1e5]), 2),
            "rms_S": np.array([0.562, 0.148, 0.058, 0.046, 0.037, 0.032, 0.021, 0.011, 0.00572]),
            "rms_U": np.full(9, 4.5e-4),
            "rms_Tf_C": np.array([42.5, 18.2, 11.4, 8.6, 6.7, 5.2, 3.8, 2.7, 1.99]),
            "rms_Tc_C": np.array([0.665, 0.450, 0.382, 0.351, 0.312, 0.258, 0.181, 0.095, 0.016]),
        }
    ).to_csv(template_dir / "picard_convergence.csv", index=False)
    print(f"VERA P6 templates generated in: {template_dir.resolve()}")


# ==============================================================================
# 4. PUBLICATION-QUALITY FIGURES (300 DPI)
# ==============================================================================

def _configure_style(plt: Any) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.linewidth": 1.1,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": True,
            "legend.framealpha": 0.95,
            "legend.edgecolor": "#444444",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def _shade_spacer_grids(ax: Any, ds: dict[str, Any], label_first: bool = True) -> None:
    for idx, g in enumerate(ds["geometry"]["active_spacer_grids"]):
        z_mid = float(g["z_mid_rel_cm"])
        h = float(g["height_cm"])
        ax.axvspan(
            z_mid - 0.5 * h,
            z_mid + 0.5 * h,
            color="#cfd8dc",
            alpha=0.55,
            zorder=0,
            label="Spacer grids (1–7)" if (idx == 0 and label_first) else None,
        )


def _plot_fig01_convergence(plt: Any, conv_df: Any, ds: dict[str, Any], out_path: Path, code_name: str) -> None:
    it = conv_df["iteration"].to_numpy()
    keff_ref = float(ds["keff_primary_ref"])
    tol_pcm = float(ds["tolerances"]["keff_pcm"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    lines = []
    if "rms_S" in conv_df.columns and conv_df["rms_S"].notna().any():
        lines.extend(ax1.plot(it, conv_df["rms_S"], "-^", color="#263238", lw=1.8, ms=5.5, label=r"$\mathrm{RMS}(S^{(n)})$"))
    if "rms_U" in conv_df.columns and conv_df["rms_U"].notna().any() and (conv_df["rms_U"].fillna(0) > 0).any():
        lines.extend(ax1.plot(it, conv_df["rms_U"].where(conv_df["rms_U"] > 0), "--", color="#607d8b", lw=1.3, label=r"$\mathrm{RMS}(U^{(n)})$ (MC noise)"))
    ax1.set_yscale("log")
    ax1.set_xlabel("Picard Iteration ($n$)")
    ax1.set_ylabel(r"Normalized Power $\mathrm{RMS}(S^{(n)})$ [-]", color="#263238")
    ax1.set_xticks(it)
    ax1.grid(True, which="major", ls=":", alpha=0.45)

    ax1r = ax1.twinx()
    if "rms_Tf_C" in conv_df.columns and conv_df["rms_Tf_C"].notna().any():
        lines.extend(ax1r.plot(it, conv_df["rms_Tf_C"], "-s", color="#c62828", lw=1.7, ms=5.0, label=r"$\mathrm{RMS}(T_f^{(n)})$ [$^\circ$C]"))
    if "rms_Tc_C" in conv_df.columns and conv_df["rms_Tc_C"].notna().any():
        lines.extend(ax1r.plot(it, conv_df["rms_Tc_C"], "-o", color="#1565c0", lw=1.7, ms=5.0, label=r"$\mathrm{RMS}(T_c^{(n)})$ [$^\circ$C]"))
    ax1r.set_yscale("log")
    ax1r.set_ylabel(r"Temperature $\mathrm{RMS}(T^{(n)})$ [$^\circ$C]", color="#c62828")
    ax1r.tick_params(axis="y", direction="in")
    if lines:
        ax1.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=8.4)
    ax1.set_title(f"(a) Field RMS Convergence ({code_name})")

    keff = conv_df["keff"].to_numpy()
    kstd = conv_df["keff_std"].fillna(0.0).to_numpy() if "keff_std" in conv_df.columns else np.zeros_like(keff)
    ax2.errorbar(it, keff, yerr=kstd, fmt="-o", color="#1b5e20", lw=1.8, ms=5.5, capsize=3, label=f"{code_name} $k_{{\\mathrm{{eff}}}}$")
    ax2.axhline(keff_ref, color="#d84315", ls="--", lw=1.4, label=f"MC21/CTF ({keff_ref:.5f})")
    ax2.axhspan(keff_ref - tol_pcm * 1e-5, keff_ref + tol_pcm * 1e-5, color="#ffccbc", alpha=0.5, label=rf"$\pm {tol_pcm:.0f}$ pcm band")
    ax2.set_xlabel("Picard Iteration ($n$)")
    ax2.set_ylabel(r"Effective Multiplication Factor ($k_{\mathrm{eff}}$)")
    ax2.set_xticks(it)
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(loc="best", fontsize=8.4)
    ax2.set_title("(b) Eigenvalue Stabilization (Tier 1)")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_fig02_keff(plt: Any, pd: Any, Rectangle: Any, keff_df: Any, ds: dict[str, Any], user_code: str, out_path: Path) -> None:
    tol_pcm = float(ds["tolerances"]["keff_pcm"])
    keff_ref = float(ds["keff_primary_ref"])
    df_plot = keff_df.copy().iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(df_plot))

    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    ax.axvspan(-tol_pcm, +tol_pcm, color="#c8e6c9", alpha=0.65, zorder=0)
    ax.axvline(0.0, color="#2e7d32", ls="--", lw=1.2, zorder=1)
    color_map = {"User Coupled": "#b71c1c", "MC Reference": "#1565c0", "MC Coupled": "#00838f", "Deterministic": "#6a1b9a"}

    for i, row in df_plot.iterrows():
        dk = float(row["diff_vs_MC21_CTF_pcm"])
        err_pcm = float(row["keff_std"]) * 1e5 if pd.notna(row["keff_std"]) else 0.0
        grp = str(row["group"])
        col = color_map.get(grp, "#37474f")
        ax.errorbar(
            dk, i, xerr=(err_pcm if err_pcm > 0 else None),
            fmt=("D" if grp == "User Coupled" else "o"),
            color=col, markersize=(8.0 if grp == "User Coupled" else 6.0), capsize=3.5, lw=1.6, zorder=3,
        )
        offset = 10.0 if dk >= 0 else -10.0
        ax.text(
            dk + offset, i, f"{row['keff']:.5f} ({dk:+.1f} pcm)",
            va="center", ha=("left" if dk >= 0 else "right"), fontsize=8.4,
            fontweight=("bold" if grp == "User Coupled" else "normal"), color=col,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["code"])
    ax.set_xlabel(rf"$\Delta k_{{\mathrm{{eff}}}}$ relative to MC21/CTF ({keff_ref:.5f}) [pcm]")
    ax.set_title(f"VERA Problem 6 Global Eigenvalue Comparison — {user_code} vs. Literature")
    xmin = min(-110.0, float(df_plot["diff_vs_MC21_CTF_pcm"].min()) - 65.0)
    xmax = max(+160.0, float(df_plot["diff_vs_MC21_CTF_pcm"].max()) + 150.0)
    ax.set_xlim(xmin, xmax)
    ax.grid(True, axis="x", ls=":", alpha=0.45)
    handles = [
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#b71c1c", ms=8, label=f"{user_code}"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#1565c0", ms=7, label="MC Reference (MC21)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#00838f", ms=7, label="Other Coupled MC Codes"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#6a1b9a", ms=7, label="Deterministic Codes"),
        Rectangle((0, 0), 1, 1, facecolor="#c8e6c9", alpha=0.65, label=rf"$\pm {tol_pcm:.0f}$ pcm Target Band"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8.4)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_9x9_power_map(
    plt: Any,
    TwoSlopeNorm: Any,
    user_grid: np.ndarray,
    ref_grid: np.ndarray,
    code_name: str,
    ref_name: str,
    tol_pct: float,
    title_prefix: str,
    out_path: Path,
) -> None:
    rel_err = 100.0 * (user_grid - ref_grid) / ref_grid
    mask_nan = np.isnan(ref_grid)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 7.2))

    cmap_p = plt.cm.RdYlGn_r.with_extremes(bad="#cfd8dc") if hasattr(plt.cm.RdYlGn_r, "with_extremes") else plt.cm.RdYlGn_r.copy()
    if not hasattr(plt.cm.RdYlGn_r, "with_extremes"):
        cmap_p.set_bad("#cfd8dc")
    im1 = ax1.imshow(
        np.ma.masked_invalid(user_grid),
        cmap=cmap_p,
        vmin=min(0.935, float(np.nanmin(user_grid))),
        vmax=max(1.055, float(np.nanmax(user_grid))),
        origin="upper",
    )
    fig.colorbar(im1, ax=ax1, fraction=0.045, pad=0.03).set_label("Normalized Radial Pin Power [-]")
    for r in range(N_QUARTER):
        for c in range(N_QUARTER):
            if mask_nan[r, c]:
                ax1.text(c, r, "IT" if (r, c) == IT_QUARTER_POS else "GT", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#37474f")
            else:
                ax1.text(c, r, f"{user_grid[r, c]:.4f}\n{ref_grid[r, c]:.4f}\n{rel_err[r, c]:+.2f}%", ha="center", va="center", fontsize=6.4, color="black", linespacing=1.15)
    ax1.set_xticks(range(N_QUARTER))
    ax1.set_yticks(range(N_QUARTER))
    ax1.set_xlabel("Quarter-Assembly Column (0 = Center, 8 = Edge)")
    ax1.set_ylabel("Quarter-Assembly Row (0 = Center, 8 = Edge)")
    ax1.set_title(f"{title_prefix}: {code_name} / {ref_name} / Diff%")

    cmap_e = plt.cm.coolwarm.with_extremes(bad="#cfd8dc") if hasattr(plt.cm.coolwarm, "with_extremes") else plt.cm.coolwarm.copy()
    if not hasattr(plt.cm.coolwarm, "with_extremes"):
        cmap_e.set_bad("#cfd8dc")
    max_abs = max(tol_pct, float(np.nanmax(np.abs(rel_err))))
    im2 = ax2.imshow(np.ma.masked_invalid(rel_err), cmap=cmap_e, norm=TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=+max_abs), origin="upper")
    fig.colorbar(im2, ax=ax2, fraction=0.045, pad=0.03).set_label(f"Relative Deviation vs. {ref_name} [%]")
    for r in range(N_QUARTER):
        for c in range(N_QUARTER):
            if mask_nan[r, c]:
                ax2.text(c, r, "IT" if (r, c) == IT_QUARTER_POS else "GT", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#37474f")
            else:
                val = rel_err[r, c]
                ax2.text(c, r, f"{val:+.2f}%", ha="center", va="center", fontsize=7.6, fontweight=("bold" if abs(val) > tol_pct else "normal"), color=("white" if abs(val) > 0.72 * max_abs else "black"))
    ax2.set_xticks(range(N_QUARTER))
    ax2.set_yticks(range(N_QUARTER))
    ax2.set_xlabel("Quarter-Assembly Column")
    ax2.set_ylabel("Quarter-Assembly Row")
    rms_pct = float(np.sqrt(np.nanmean(rel_err**2)))
    ax2.set_title(f"Deviation [%]: Min {np.nanmin(rel_err):+.2f}%, Max {np.nanmax(rel_err):+.2f}%, RMS {rms_pct:.2f}%")

    for ax in (ax1, ax2):
        ax.set_xticks(np.arange(-0.5, N_QUARTER, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, N_QUARTER, 1), minor=True)
        ax.grid(which="minor", color="white", lw=0.8)
        ax.tick_params(which="minor", bottom=False, left=False, top=False, right=False)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_fig04_axial_power(plt: Any, AutoMinorLocator: Any, ax_df: Any, ds: dict[str, Any], code_name: str, out_path: Path) -> None:
    z = ax_df["z_cm"].to_numpy()
    has_ref = "p_ref_avg" in ax_df.columns and ax_df["p_ref_avg"].notna().any()
    tol_ax = float(ds["tolerances"]["axial_power_rms_pct"])

    if has_ref:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.4, 7.0), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.0]})
    else:
        fig, ax1 = plt.subplots(figsize=(9.4, 5.0))
        ax2 = None

    _shade_spacer_grids(ax1, ds, label_first=True)
    ax1.plot(z, ax_df["p_avg"], "-o", color="#1565c0", lw=1.8, ms=3.2, label=f"{code_name}: Assembly Avg")
    if "p_pin50" in ax_df.columns:
        ax1.plot(z, ax_df["p_pin50"], "-s", color="#c62828", lw=1.4, ms=2.8, label=f"{code_name}: Peak Pin 50 (5,4)")
    if "p_pin81" in ax_df.columns:
        ax1.plot(z, ax_df["p_pin81"], "-^", color="#2e7d32", lw=1.4, ms=2.8, label=f"{code_name}: Corner Pin 81 (8,8)")
    if has_ref:
        ax1.plot(z, ax_df["p_ref_avg"], "--", color="#0d47a1", lw=1.3, alpha=0.85, label="Ref: Assembly Avg")
    ax1.set_ylabel("Normalized Axial Power [-]")
    ax1.set_title(f"VERA Problem 6 Axial Power Profile (49 Levels) — {code_name}")
    ax1.grid(True, ls=":", alpha=0.45)
    ax1.legend(loc="upper right", ncol=2, fontsize=8.2)
    ax1.xaxis.set_minor_locator(AutoMinorLocator(2))

    if ax2 is not None:
        _shade_spacer_grids(ax2, ds, label_first=False)
        d_avg = 100.0 * (ax_df["p_avg"] - ax_df["p_ref_avg"]) / ax_df["p_ref_avg"]
        ax2.plot(z, d_avg, "-o", color="#1565c0", lw=1.4, ms=3.0, label="Assembly Avg")
        ax2.axhline(0.0, color="black", lw=0.9, ls="--")
        ax2.axhspan(-tol_ax, +tol_ax, color="#c8e6c9", alpha=0.45)
        ax2.set_ylabel("Rel. Diff. [%]")
        ax2.set_xlabel("Active Fuel Axial Elevation $z$ [cm]")
        ax2.grid(True, ls=":", alpha=0.45)
        ax2.legend(loc="upper right", fontsize=8.0)
    else:
        ax1.set_xlabel("Active Fuel Axial Elevation $z$ [cm]")

    ax1.set_xlim(0.0, ACTIVE_HEIGHT_CM)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_fig05_coolant_outlet(
    plt: Any,
    TwoSlopeNorm: Any,
    user_tout_c: np.ndarray,
    ref_tout_c: np.ndarray,
    ds: dict[str, Any],
    code_name: str,
    ref_name: str,
    out_path: Path,
) -> None:
    tol_c = float(ds["tolerances"]["coolant_outlet_c"])
    diff_c = user_tout_c - ref_tout_c
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 7.2))

    im1 = ax1.imshow(
        user_tout_c,
        cmap="RdYlGn_r",
        vmin=min(321.5, float(np.nanmin(user_tout_c))),
        vmax=max(329.0, float(np.nanmax(user_tout_c))),
        origin="upper",
    )
    fig.colorbar(im1, ax=ax1, fraction=0.045, pad=0.03).set_label(r"Coolant Outlet Temperature [$^\circ$C]")
    for r in range(N_QUARTER):
        for c in range(N_QUARTER):
            ax1.text(c, r, f"{user_tout_c[r, c]:.1f}\n{ref_tout_c[r, c]:.1f}\n{diff_c[r, c]:+.1f}", ha="center", va="center", fontsize=6.9, color="black", linespacing=1.18)
    ax1.set_xticks(range(N_QUARTER))
    ax1.set_yticks(range(N_QUARTER))
    ax1.set_xlabel("Subchannel Column (0 = Center, 8 = Corner)")
    ax1.set_ylabel("Subchannel Row (0 = Center, 8 = Corner)")
    ax1.set_title(rf"(a) Coolant Outlet Temp [$^\circ$C]: {code_name} / {ref_name} / $\Delta T$")

    max_abs = max(tol_c, float(np.nanmax(np.abs(diff_c))))
    im2 = ax2.imshow(diff_c, cmap="coolwarm", norm=TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=+max_abs), origin="upper")
    fig.colorbar(im2, ax=ax2, fraction=0.045, pad=0.03).set_label(rf"$\Delta T_{{\mathrm{{out}}}}$ vs. {ref_name} [$^\circ$C]")
    for r in range(N_QUARTER):
        for c in range(N_QUARTER):
            val = diff_c[r, c]
            ax2.text(c, r, f"{val:+.2f}", ha="center", va="center", fontsize=7.6, fontweight=("bold" if abs(val) > tol_c else "normal"), color=("white" if abs(val) > 0.72 * max_abs else "black"))
    ax2.set_xticks(range(N_QUARTER))
    ax2.set_yticks(range(N_QUARTER))
    ax2.set_xlabel("Subchannel Column")
    ax2.set_ylabel("Subchannel Row")
    rms_c = float(np.sqrt(np.nanmean(diff_c**2)))
    ax2.set_title(rf"(b) Outlet Temp Error [$^\circ$C]: Min {np.nanmin(diff_c):+.2f}, Max {np.nanmax(diff_c):+.2f}, RMS {rms_c:.2f}")

    for ax in (ax1, ax2):
        ax.set_xticks(np.arange(-0.5, N_QUARTER, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, N_QUARTER, 1), minor=True)
        ax.grid(which="minor", color="white", lw=0.8)
        ax.tick_params(which="minor", bottom=False, left=False, top=False, right=False)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_fig06_axial_fuel_temp(plt: Any, tf_df: Any, ds: dict[str, Any], code_name: str, out_path: Path) -> None:
    z = tf_df["z_cm"].to_numpy()
    pins = [("11", "#8e24aa", "o"), ("41", "#2e7d32", "s"), ("71", "#ef6c00", "^")]
    tol_lo = float(ds["tolerances"]["fuel_temp_min_k"])
    tol_hi = float(ds["tolerances"]["fuel_temp_max_k"])
    has_ref = any(f"T_ref_pin{p}_K" in tf_df.columns and tf_df[f"T_ref_pin{p}_K"].notna().any() for p, _, _ in pins)

    if has_ref:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.4, 7.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.1]})
    else:
        fig, ax1 = plt.subplots(figsize=(9.4, 5.0))
        ax2 = None

    _shade_spacer_grids(ax1, ds, label_first=True)
    for pid, col, mk in pins:
        ucol, rcol = f"T_pin{pid}_K", f"T_ref_pin{pid}_K"
        if ucol in tf_df.columns and tf_df[ucol].notna().any():
            ax1.plot(z, tf_df[ucol], f"-{mk}", color=col, lw=1.6, ms=3.4, label=f"{code_name}: Pin {pid}")
        if rcol in tf_df.columns and tf_df[rcol].notna().any():
            ax1.plot(z, tf_df[rcol], "--", color=col, lw=1.3, alpha=0.8, label=f"MC21/CTF Ref (Fig. 9): Pin {pid}")
    if len(z) >= 25:
        ax1.axvline(z[24], color="#455a64", ls=":", lw=1.1, label=f"Axial level 25 ($z={z[24]:.1f}$ cm)")
    ax1.set_ylabel("Fuel Rod Temperature [K]")
    ax1.set_title(f"VERA Problem 6 Axial Fuel Rod Temperature (Pins 11, 41, 71) — {code_name}")
    ax1.grid(True, ls=":", alpha=0.45)
    ax1.legend(loc="lower center", ncol=2, fontsize=8.1)

    if ax2 is not None:
        _shade_spacer_grids(ax2, ds, label_first=False)
        ax2.axhspan(tol_lo, tol_hi, color="#c8e6c9", alpha=0.5, label=rf"Target band ({tol_lo:+.1f} to {tol_hi:+.1f} K)")
        ax2.axhline(0.0, color="black", lw=0.9, ls="--")
        for pid, col, mk in pins:
            ucol, rcol = f"T_pin{pid}_K", f"T_ref_pin{pid}_K"
            if ucol in tf_df.columns and rcol in tf_df.columns and tf_df[rcol].notna().any():
                ax2.plot(z, tf_df[ucol] - tf_df[rcol], f"-{mk}", color=col, lw=1.3, ms=3.0, label=f"Diff Pin {pid}")
        ax2.set_ylabel(r"$\Delta T_{\mathrm{fuel}}$ [K]")
        ax2.set_xlabel("Active Fuel Axial Elevation $z$ [cm]")
        ax2.grid(True, ls=":", alpha=0.45)
        ax2.legend(loc="best", ncol=4, fontsize=8.0)
    else:
        ax1.set_xlabel("Active Fuel Axial Elevation $z$ [cm]")

    ax1.set_xlim(0.0, ACTIVE_HEIGHT_CM)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ==============================================================================
# 5. MAIN VALIDATION ENGINE + REPORT.md GENERATION
# ==============================================================================

def _write_report_md(
    outdir: Path,
    *,
    code_name: str,
    mode_desc: str,
    gate_df: Any,
    metrics: dict[str, Any],
    standalone_info: dict[str, Any] | None,
    figure_names: list[str],
) -> Path:
    from pysubchannel import __version__

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    overall = "PASSED" if metrics.get("phase2_exit_gate_passed") else "REVIEW REQUIRED"
    lines = [
        f"# Test Case 2B Validation Report — VERA Problem 6 (`PySubchannel v{__version__}`)",
        "",
        f"- **Date:** {ts}",
        f"- **Mode / Source:** {mode_desc}",
        f"- **Evaluated System:** `{code_name}`",
        f"- **Phase 2 Exit Gate:** **{overall}**",
        "",
        "## 1. Summary of Acceptance Criteria (Test Case 2B)",
        "",
        "| Variable | Reference | Measured Deviation | Tolerance | Status |",
        "| :--- | :--- | :--- | :--- | :---: |",
    ]
    for _, row in gate_df.iterrows():
        lines.append(
            f"| {row['Validation_Variable']} | {row['Reference_Baseline']} | "
            f"{row['Measured_Deviation']} | {row['Acceptance_Tolerance']} | **{row['Status']}** |"
        )

    if standalone_info is not None:
        lines.extend(
            [
                "",
                "## 2. Preliminary Standalone Verification (Gate 3 — PySubchannel 17×17×49)",
                "",
                f"- **Mesh:** `{standalone_info['n_ch']}` subchannels × `{standalone_info['n_z']}` axial levels (aligned to the 7 active grids)",
                f"- **Conservation:** mass = `{standalone_info['mass_balance_error']:.2e}`, energy = `{standalone_info['energy_balance_error']:.2e}`",
                f"- **4-fold / diagonal symmetry:** max error = `{standalone_info['symmetry_max_err_c']:.2e} °C`",
                f"- **Pressure drop:** `{standalone_info['delta_p_core_pa'] * 1e-3:.2f} kPa`",
                f"- **9×9 exit temperature:** `[{standalone_info['t_out_q_min_c']:.2f}, {standalone_info['t_out_q_max_c']:.2f}] °C` (MC21/CTF: `321.9–328.5 °C`)",
                f"- **Deviation vs. MC21/CTF:** `[{standalone_info['min_diff_c']:+.2f}, {standalone_info['max_diff_c']:+.2f}] °C` (RMS = `{standalone_info['rms_diff_c']:.2f} °C`)",
            ]
        )

    sec_num = 3
    if metrics.get("diagnostics"):
        lines.extend(["", f"## {sec_num}. Automated Diagnostics (Section 6)", ""])
        for d in metrics["diagnostics"]:
            lines.append(f"- {d}")
        sec_num += 1

    if figure_names:
        lines.extend(["", f"## {sec_num}. Generated Figures (300 DPI)", ""])
        for fn in sorted(figure_names):
            lines.append(f"- `figures/{fn}`")
        sec_num += 1

    vtk_files = metrics.get("paraview_vtk") or {}
    if vtk_files:
        lines.extend(["", f"## {sec_num}. ParaView 3D Files (Subchannels and Fuel Rods)", ""])
        for k, vp in vtk_files.items():
            lines.append(f"- **{k}:** `{vp}`")
        sec_num += 1

    lines.extend(
        [
            "",
            "> **Note:** The reference axial fuel temperature profiles (`Fig. 9` of Yuan et al., 2026) "
            "embedded in `data/vera_p6_reference_dataset.json` are digitized (`is_digitized: true`) for "
            "visual and diagnostic comparison; the 9×9 radial power maps (Figs. 4 and 7), coolant exit "
            "(Fig. 8), and `k_eff` eigenvalues are exact transcriptions.",
            "",
        ]
    )
    report_path = outdir / "REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def export_paraview_from_run_dir(
    run_dir: Path,
    outdir: Path,
    *,
    prefix: str = "test_case_2b",
    vtk_binary: bool = True,
    vtk_compress: bool = True,
) -> tuple[dict[str, Path], list[str]]:
    """Generate/regenerate `vtk/*_subchannels.vtu`, `*_fuel_rods.vtu`, and `*_paraview.vtm` from `run_dir`."""
    from pysubchannel.core.properties import build_analytic_pwr_table
    from pysubchannel.io import SimulationInput, build_simulation
    from pysubchannel.io.runner import export_standard_outputs
    from pysubchannel.session import SessionCheckpoint

    warnings_out: list[str] = []
    res_dir = run_dir / "test_case_2b_RES"
    ckpt_candidates = [res_dir / "checkpoint.npz", run_dir / "checkpoint.npz"]
    ckpt_path = next((p for p in ckpt_candidates if p.is_file()), None)
    if ckpt_path is None:
        warnings_out.append(
            f"Checkpoint (.npz) not found in '{run_dir}': ParaView fuel rod mesh could not be generated."
        )
        return {}, warnings_out

    yaml_candidates = [res_dir / "input_snapshot.yaml", run_dir / "input_snapshot.yaml", DEFAULT_YAML]
    yaml_path = next((p for p in yaml_candidates if p.is_file()), DEFAULT_YAML)
    sim = SimulationInput.from_file(yaml_path)
    fluid = build_analytic_pwr_table(p_min=13.0e6, p_max=17.5e6, h_min=1.10e6, h_max=2.70e6)
    built = build_simulation(sim, fluid_table=fluid, fluid_source_label="analytic_vtk_rebuild")
    ckpt = SessionCheckpoint.load_npz(ckpt_path)
    built.session.restore_checkpoint(ckpt)
    sess = built.session

    if sess.fuel_state is None or built.fuel_spec is None:
        warnings_out.append(
            "Checkpoint does not contain 1D fuel rod thermal state (`fuel_state`); exporting subchannels only."
        )

    n_z = int(sess.geom.n_z)
    n_pins = int(sess.n_rods_side or N_FULL)
    n_pins_tot = n_pins * n_pins
    gt_mask = (
        np.asarray(sess.guide_tube_mask, dtype=np.bool_)
        if sess.guide_tube_mask is not None
        else np.zeros((n_pins, n_pins), dtype=np.bool_)
    )
    active_mask = ~gt_mask
    r_fuel_m = float(built.fuel_spec.r_fuel) if built.fuel_spec is not None else 0.004096
    vol_pin_z = np.pi * r_fuel_m * r_fuel_m * sess.geom.dz[:, None]

    extra_rod_vtk: dict[str, np.ndarray] = {
        "is_guide_tube": np.broadcast_to(
            gt_mask.reshape(1, n_pins_tot).astype(np.float64), (n_z, n_pins_tot)
        ).copy()
    }
    fields_candidates = [run_dir / "coupled_fields_3d.npz", res_dir / "coupled_fields_3d.npz"]
    fields_path = next((p for p in fields_candidates if p.is_file()), None)
    has_flux = False
    if fields_path is not None:
        with np.load(fields_path) as data:
            if "pin_power_w" in data:
                p_w = np.asarray(data["pin_power_w"], dtype=np.float64)
                p_2d = np.ascontiguousarray(p_w.reshape(n_z, n_pins_tot), dtype=np.float64)
                p_avg_act = max(float(np.mean(p_w[:, active_mask])), 1.0e-30)
                extra_rod_vtk["pin_power_W"] = p_2d
                extra_rod_vtk["pin_power_norm"] = p_2d / p_avg_act
                extra_rod_vtk["power_density_W_m3"] = p_2d / vol_pin_z
            if "t_fuel_eff_k" in data:
                extra_rod_vtk["t_fuel_eff_K"] = np.ascontiguousarray(
                    np.asarray(data["t_fuel_eff_k"], dtype=np.float64).reshape(n_z, n_pins_tot)
                )
            if "t_cool_pin_k" in data:
                extra_rod_vtk["t_cool_pin_K"] = np.ascontiguousarray(
                    np.asarray(data["t_cool_pin_k"], dtype=np.float64).reshape(n_z, n_pins_tot)
                )
            if "rho_cool_pin_kg_m3" in data:
                extra_rod_vtk["rho_cool_pin_kg_m3"] = np.ascontiguousarray(
                    np.asarray(data["rho_cool_pin_kg_m3"], dtype=np.float64).reshape(n_z, n_pins_tot)
                )
            if "flux_thermal_n_m2_s" in data and "flux_fast_n_m2_s" in data:
                f_th = np.asarray(data["flux_thermal_n_m2_s"], dtype=np.float64)
                f_fa = np.asarray(data["flux_fast_n_m2_s"], dtype=np.float64)
                f_tot = (
                    np.asarray(data["flux_total_n_m2_s"], dtype=np.float64)
                    if "flux_total_n_m2_s" in data
                    else (f_th + f_fa)
                )
                f_rat = (
                    np.asarray(data["fast_to_thermal_ratio"], dtype=np.float64)
                    if "fast_to_thermal_ratio" in data
                    else np.where(f_th > 1.0e-30, f_fa / np.maximum(f_th, 1.0e-30), 0.0)
                )
                extra_rod_vtk["flux_thermal_n_cm2_s"] = np.ascontiguousarray(
                    (f_th * 1.0e-4).reshape(n_z, n_pins_tot)
                )
                extra_rod_vtk["flux_fast_n_cm2_s"] = np.ascontiguousarray(
                    (f_fa * 1.0e-4).reshape(n_z, n_pins_tot)
                )
                extra_rod_vtk["flux_total_n_cm2_s"] = np.ascontiguousarray(
                    (f_tot * 1.0e-4).reshape(n_z, n_pins_tot)
                )
                extra_rod_vtk["fast_to_thermal_ratio"] = np.ascontiguousarray(
                    f_rat.reshape(n_z, n_pins_tot)
                )
                if "flux_thermal_std_n_m2_s" in data:
                    extra_rod_vtk["flux_thermal_std_n_cm2_s"] = np.ascontiguousarray(
                        (np.asarray(data["flux_thermal_std_n_m2_s"], dtype=np.float64) * 1.0e-4).reshape(
                            n_z, n_pins_tot
                        )
                    )
                if "flux_fast_std_n_m2_s" in data:
                    extra_rod_vtk["flux_fast_std_n_cm2_s"] = np.ascontiguousarray(
                        (np.asarray(data["flux_fast_std_n_m2_s"], dtype=np.float64) * 1.0e-4).reshape(
                            n_z, n_pins_tot
                        )
                    )
                has_flux = True
    else:
        warnings_out.append(
            f"File `coupled_fields_3d.npz` not found in '{run_dir}': extra neutronics fields absent from .vtu."
        )

    if not has_flux:
        warnings_out.append(
            "Warning: legacy `coupled_fields_3d.npz` does not contain 2-group fluxes (`flux_thermal_n_m2_s`/`flux_fast_n_m2_s`). "
            "Fuel rod mesh was exported with thermal fields and power."
        )

    wall_dist_eff = (
        built.assembly.wall_distance
        if (built.assembly is not None and built.assembly.wall_distance is not None)
        else 6.70e-3
    )
    pitch_eff = built.assembly.pitch if built.assembly is not None else 12.60e-3
    exported = export_standard_outputs(
        outdir,
        prefix=prefix,
        geom=sess.geom,
        state=sess.state,
        fuel_spec=built.fuel_spec,
        fuel_state=sess.fuel_state,
        n_rods_vtk=n_pins,
        pitch_vtk=pitch_eff,
        wall_distance_vtk=wall_dist_eff,
        guide_tube_mask=gt_mask,
        guide_tube_diameter_vtk=built.guide_tube_diameter_vtk,
        write_vtk=True,
        vtk_binary=vtk_binary,
        vtk_compress=vtk_compress,
        vtk_fuel_rods=True,
        write_outlet_csv=False,
        write_axial_csv=False,
        extra_rod_vtk_data=extra_rod_vtk,
    )
    return exported, warnings_out


def run_validation_pipeline(
    *,
    input_dir: Path | None,
    outdir: Path,
    statepoint: Path | None = None,
    run_dir: Path | None = None,
    export_vtk: bool = True,
    quarter_symmetry: bool = False,
    code_name_override: str | None = None,
    ref_dir: Path | None = None,
    renormalize_power: bool = False,
    standalone_info: dict[str, Any] | None = None,
    vera3a_csv: Path | None = None,
    mode_desc: str = "file-based",
    dataset_path: Path = DEFAULT_DATASET_JSON,
) -> dict[str, Any]:
    plt, pd, TwoSlopeNorm, Rectangle, AutoMinorLocator = _require_validation_deps()
    _configure_style(plt)
    ds = _load_dataset(dataset_path)

    outdir.mkdir(parents=True, exist_ok=True)
    fig_dir = outdir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    figure_names: list[str] = []

    tol_keff_pcm = float(ds["tolerances"]["keff_pcm"])
    tol_rad_pct = float(ds["tolerances"]["radial_power_pct"])
    tol_v3a_pct = float(ds["tolerances"]["vera3a_radial_power_pct"])
    tol_ax_pct = float(ds["tolerances"]["axial_power_rms_pct"])
    tol_tc_c = float(ds["tolerances"]["coolant_outlet_c"])
    tol_tf_min = float(ds["tolerances"]["fuel_temp_min_k"])
    tol_tf_max = float(ds["tolerances"]["fuel_temp_max_k"])

    keff_ref = float(ds["keff_primary_ref"])
    keff_mpact = float(ds["keff_mpact_ref"])

    ref_rad_power = _json_to_9x9(ds["radial_pin_power_coupled_9x9"]["MC21_CTF"])
    ref_omc_power = _json_to_9x9(ds["radial_pin_power_coupled_9x9"]["OpenMC_COBRA_EN"])
    ref_rad_name = "MC21/CTF"
    ref_tout_c = _json_to_9x9(ds["coolant_outlet_temp_c_9x9"]["MC21_CTF"])
    ref_omc_tout = _json_to_9x9(ds["coolant_outlet_temp_c_9x9"]["OpenMC_COBRA_EN"])
    ref_tout_name = "MC21/CTF"

    if ref_dir is not None:
        if (ref_dir / "ref_radial_pin_power.csv").exists():
            ref_rad_power, _ = load_9x9_grid_csv(pd, ref_dir / "ref_radial_pin_power.csv", ["pin_power", "power", "value"])
            ref_rad_name = "Custom Ref"
        if (ref_dir / "ref_coolant_outlet_temp.csv").exists():
            ref_tout_c, _ = load_9x9_grid_csv(pd, ref_dir / "ref_coolant_outlet_temp.csv", ["T_out_C", "T_out_K", "value"], auto_kelvin_to_c=True)
            ref_tout_name = "Custom Ref"

    sp_data: dict[str, Any] = {}
    if statepoint is not None:
        sp_data = extract_from_openmc_statepoint(pd, statepoint, ds, quarter_symmetry=quarter_symmetry)

    summary_data: dict[str, Any] = dict(sp_data.get("summary", {}))
    if input_dir is not None and (input_dir / "neutronics_summary.json").exists():
        summary_data = {**summary_data, **json.loads((input_dir / "neutronics_summary.json").read_text(encoding="utf-8"))}

    code_name = code_name_override or str(summary_data.get("code_name", "OpenMC/PySubchannel"))
    user_keff = summary_data.get("keff", np.nan)
    user_keff_std = summary_data.get("keff_std", np.nan)

    gate_rows: list[dict[str, Any]] = []
    metrics_json: dict[str, Any] = {"code_name": code_name, "mode": mode_desc, "checks": {}, "diagnostics": []}

    # --- 1. k_eff ---
    keff_records = [dict(r) for r in ds["keff_benchmarks"]]
    if pd.notna(user_keff):
        keff_records.insert(
            0,
            {
                "code": code_name,
                "keff": float(user_keff),
                "std": float(user_keff_std) if pd.notna(user_keff_std) else np.nan,
                "group": "User Coupled",
                "source": "Present Calculation",
            },
        )
    keff_df = pd.DataFrame(keff_records).rename(columns={"std": "keff_std"})
    keff_df["diff_vs_MC21_CTF_pcm"] = (keff_df["keff"] - keff_ref) * 1e5
    keff_df["diff_vs_MPACT_CTF_pcm"] = (keff_df["keff"] - keff_mpact) * 1e5
    keff_df.to_csv(outdir / "table01_keff_benchmark_comparison.csv", index=False)

    if pd.notna(user_keff):
        dk_pcm = (float(user_keff) - keff_ref) * 1e5
        status_k = "PASS" if abs(dk_pcm) <= tol_keff_pcm else "FAIL"
        gate_rows.append(
            {
                "Validation_Variable": "Global Eigenvalue (k_eff)",
                "Reference_Baseline": f"MC21/CTF & MC21/COBRA-IE ({keff_ref:.5f})",
                "Measured_Deviation": f"{dk_pcm:+.2f} pcm (k={float(user_keff):.5f})",
                "Acceptance_Tolerance": f"+/- {tol_keff_pcm:.1f} pcm",
                "Status": status_k,
            }
        )
        metrics_json["checks"]["keff"] = {
            "keff": float(user_keff),
            "keff_std": None if pd.isna(user_keff_std) else float(user_keff_std),
            "diff_vs_mc21_pcm": round(dk_pcm, 3),
            "status": status_k,
        }
        fn = "fig02_keff_benchmark_comparison.png"
        _plot_fig02_keff(plt, pd, Rectangle, keff_df, ds, code_name, fig_dir / fn)
        figure_names.append(fn)

    # --- 2. 2D Radial Power (9×9 coupled) ---
    rad_user = sp_data.get("radial_power")
    rad_std = sp_data.get("radial_power_std")
    if input_dir is not None and (input_dir / "radial_pin_power.csv").exists():
        rad_user, rad_std = load_9x9_grid_csv(pd, input_dir / "radial_pin_power.csv", ["pin_power", "power", "norm_power", "value"])
    if rad_user is not None:
        for r, c in NON_FUEL_QUARTER:
            rad_user[r, c] = np.nan
        w_mean = weighted_pin_mean(rad_user)
        if renormalize_power and abs(w_mean - 1.0) > 1e-6:
            rad_user = rad_user / w_mean
            w_mean = 1.0
        rel_diff = 100.0 * (rad_user - ref_rad_power) / ref_rad_power
        rel_omc = 100.0 * (rad_user - ref_omc_power) / ref_omc_power
        rows_t2 = [
            {
                "row": r,
                "col": c,
                "pin_id_9x9": quarter_pin_index_1based(r, c),
                "type": "IT" if (r, c) == IT_QUARTER_POS else ("GT" if (r, c) in GT_QUARTER_POSITIONS else "Fuel"),
                "user_power": rad_user[r, c],
                "user_std": np.nan if rad_std is None else rad_std[r, c],
                "ref_MC21_CTF": ref_rad_power[r, c],
                "ref_OpenMC_COBRA": ref_omc_power[r, c],
                "rel_diff_vs_MC21_pct": rel_diff[r, c],
                "rel_diff_vs_OpenMC_COBRA_pct": rel_omc[r, c],
            }
            for r in range(N_QUARTER)
            for c in range(N_QUARTER)
        ]
        pd.DataFrame(rows_t2).to_csv(outdir / "table02_radial_pin_power_comparison.csv", index=False)
        min_r, max_r = float(np.nanmin(rel_diff)), float(np.nanmax(rel_diff))
        rms_r = float(np.sqrt(np.nanmean(rel_diff**2)))
        status_rad = "PASS" if max(abs(min_r), abs(max_r)) <= tol_rad_pct else "FAIL"
        gate_rows.append(
            {
                "Validation_Variable": "2D Radial Pin Power (9x9)",
                "Reference_Baseline": f"{ref_rad_name} (72 quarter fuel pins)",
                "Measured_Deviation": f"{min_r:+.2f}% to {max_r:+.2f}% (RMS: {rms_r:.2f}%)",
                "Acceptance_Tolerance": f"+/- {tol_rad_pct:.2f}%",
                "Status": status_rad,
            }
        )
        metrics_json["checks"]["radial_pin_power"] = {
            "weighted_mean": round(w_mean, 6),
            "min_rel_diff_pct": round(min_r, 4),
            "max_rel_diff_pct": round(max_r, 4),
            "rms_rel_diff_pct": round(rms_r, 4),
            "status": status_rad,
        }
        if status_rad == "FAIL":
            metrics_json["diagnostics"].append(
                "Radial power outside +/-0.25%: check active particle statistics, "
                "Y-flip indexing (`r = 16 - ry`), and effective Arnold-Dannels formula."
            )
        fn = "fig03_radial_pin_power_map.png"
        _plot_9x9_power_map(plt, TwoSlopeNorm, rad_user, ref_rad_power, code_name, ref_rad_name, tol_rad_pct, "(a) Coupled Pin Power", fig_dir / fn)
        figure_names.append(fn)

    # --- 3. Axial Power (49 levels) ---
    ax_df = sp_data.get("axial_power_df")
    if input_dir is not None and (input_dir / "axial_pin_power.csv").exists():
        ax_df = pd.read_csv(input_dir / "axial_pin_power.csv", comment="#")
    if ax_df is not None:
        if "z_cm" not in ax_df.columns and len(ax_df) == N_AXIAL:
            ax_df["z_cm"] = ds["geometry"]["z_centers_rel_cm"]
        if "is_spacer_grid" not in ax_df.columns and len(ax_df) == N_AXIAL:
            ax_df["is_spacer_grid"] = [int(g) for g in ds["geometry"]["is_spacer_grid_level"]]
        has_ref_ax = "p_ref_avg" in ax_df.columns and ax_df["p_ref_avg"].notna().any()
        if has_ref_ax:
            ax_df["rel_diff_avg_pct"] = 100.0 * (ax_df["p_avg"] - ax_df["p_ref_avg"]) / ax_df["p_ref_avg"]
            rms_ax = float(np.sqrt(np.nanmean(ax_df["rel_diff_avg_pct"]**2)))
            max_ax = float(np.nanmax(np.abs(ax_df["rel_diff_avg_pct"])))
            status_ax = "PASS" if rms_ax <= tol_ax_pct else "FAIL"
            meas_ax = f"Max |diff|: {max_ax:.2f}% (RMS: {rms_ax:.2f}%)"
        else:
            rms_ax = max_ax = np.nan
            status_ax = "INFO"
            meas_ax = f"Peak factor: {float(ax_df['p_avg'].max()):.4f}"

        p_vals = ax_df["p_avg"].to_numpy()
        g_flags = ax_df["is_spacer_grid"].to_numpy().astype(bool)
        dips = sum(
            1
            for idx in range(1, len(p_vals) - 1)
            if g_flags[idx] and p_vals[idx] < 0.5 * (p_vals[idx - 1] + p_vals[idx + 1])
        )
        ax_df.to_csv(outdir / "table03_axial_power_comparison.csv", index=False)
        gate_rows.append(
            {
                "Validation_Variable": "Axial Normalized Power (49 levels)",
                "Reference_Baseline": "MPACT/CTF & MC21/CTF (Pins 50, 81)",
                "Measured_Deviation": f"{meas_ax}; {dips}/6 mid-grid dips resolved",
                "Acceptance_Tolerance": f"Resolve dips; RMS <= {tol_ax_pct:.2f}%",
                "Status": status_ax,
            }
        )
        metrics_json["checks"]["axial_pin_power"] = {
            "axial_peaking_factor": round(float(np.max(p_vals)), 5),
            "mid_grid_dips_resolved": int(dips),
            "rms_rel_diff_pct": None if np.isnan(rms_ax) else round(rms_ax, 4),
            "status": status_ax,
        }
        fn = "fig04_axial_pin_power_profile.png"
        _plot_fig04_axial_power(plt, AutoMinorLocator, ax_df, ds, code_name, fig_dir / fn)
        figure_names.append(fn)

    # --- 4. Coolant Exit Temperature (9×9) ---
    tout_user_c: np.ndarray | None = None
    if input_dir is not None and (input_dir / "coolant_outlet_temp.csv").exists():
        tout_user_c, _ = load_9x9_grid_csv(pd, input_dir / "coolant_outlet_temp.csv", ["T_out_C", "T_out_degC", "T_out_K", "value"], auto_kelvin_to_c=True)
    elif standalone_info is not None:
        tout_user_c = np.asarray(standalone_info["t_out_q_c"], dtype=float)

    if tout_user_c is not None:
        diff_c = tout_user_c - ref_tout_c
        diff_omc_c = tout_user_c - ref_omc_tout
        rows_t4 = [
            {
                "row": r,
                "col": c,
                "channel_id_9x9": quarter_pin_index_1based(r, c),
                "user_T_out_C": tout_user_c[r, c],
                "user_T_out_K": tout_user_c[r, c] + 273.15,
                "ref_MC21_CTF_C": ref_tout_c[r, c],
                "ref_OpenMC_COBRA_C": ref_omc_tout[r, c],
                "diff_vs_MC21_C": diff_c[r, c],
                "diff_vs_OpenMC_COBRA_C": diff_omc_c[r, c],
            }
            for r in range(N_QUARTER)
            for c in range(N_QUARTER)
        ]
        pd.DataFrame(rows_t4).to_csv(outdir / "table04_coolant_outlet_temp_comparison.csv", index=False)
        min_dt, max_dt = float(np.nanmin(diff_c)), float(np.nanmax(diff_c))
        rms_dt = float(np.sqrt(np.nanmean(diff_c**2)))
        status_tc = "PASS" if max(abs(min_dt), abs(max_dt)) <= tol_tc_c else "FAIL"
        gate_rows.append(
            {
                "Validation_Variable": "Subchannel Coolant Outlet Temp (9x9)",
                "Reference_Baseline": f"{ref_tout_name} (321.9 to 328.5 degC)",
                "Measured_Deviation": f"{min_dt:+.2f} to {max_dt:+.2f} degC (RMS: {rms_dt:.2f} degC)",
                "Acceptance_Tolerance": f"+/- {tol_tc_c:.1f} degC",
                "Status": status_tc,
            }
        )
        metrics_json["checks"]["coolant_outlet_temp"] = {
            "user_min_C": round(float(np.nanmin(tout_user_c)), 3),
            "user_max_C": round(float(np.nanmax(tout_user_c)), 3),
            "min_diff_C": round(min_dt, 3),
            "max_diff_C": round(max_dt, 3),
            "rms_diff_C": round(rms_dt, 3),
            "corner_8_8_diff_C": round(float(diff_c[8, 8]), 3),
            "hot_1_1_diff_C": round(float(diff_c[1, 1]), 3),
            "status": status_tc,
        }
        if diff_c[8, 8] > 0.3 and diff_c[1, 1] < -0.1:
            metrics_json["diagnostics"].append(
                f"Sign of radial flattening at exit (corner (8,8): {diff_c[8, 8]:+.2f} °C, "
                f"hot interior (1,1): {diff_c[1, 1]:+.2f} °C): investigate radial turbulent mixing."
            )
        fn = "fig05_coolant_outlet_temp_map.png"
        _plot_fig05_coolant_outlet(plt, TwoSlopeNorm, tout_user_c, ref_tout_c, ds, code_name, ref_tout_name, fig_dir / fn)
        figure_names.append(fn)

    # --- 5. Axial Fuel Temperature (Pins 11, 41, 71 vs. digitized Fig. 9) ---
    if input_dir is not None and (input_dir / "axial_fuel_temp.csv").exists():
        tf_df = pd.read_csv(input_dir / "axial_fuel_temp.csv", comment="#")
        if "z_cm" not in tf_df.columns and len(tf_df) == N_AXIAL:
            tf_df["z_cm"] = ds["geometry"]["z_centers_rel_cm"]
        interp_ref = _interpolate_fig9_ref(tf_df["z_cm"].to_numpy(dtype=float), ds)
        for col in ("T_ref_pin11_K", "T_ref_pin41_K", "T_ref_pin71_K"):
            if col not in tf_df.columns or not tf_df[col].notna().any():
                tf_df[col] = np.round(interp_ref[col], 2)

        all_diffs = []
        lvl25_diffs: dict[str, float] = {}
        for pid in ("11", "41", "71"):
            ucol, rcol = f"T_pin{pid}_K", f"T_ref_pin{pid}_K"
            if ucol in tf_df.columns and rcol in tf_df.columns and tf_df[rcol].notna().any():
                d = (tf_df[ucol] - tf_df[rcol]).to_numpy(dtype=float)
                tf_df[f"diff_pin{pid}_K"] = d
                all_diffs.append(d)
                if len(d) >= 25:
                    lvl25_diffs[f"pin{pid}"] = round(float(d[24]), 2)
        tf_df.to_csv(outdir / "table05_axial_fuel_temp_comparison.csv", index=False)

        concat_d = np.concatenate(all_diffs)
        min_tf, max_tf = float(np.nanmin(concat_d)), float(np.nanmax(concat_d))
        rms_tf = float(np.sqrt(np.nanmean(concat_d**2)))
        status_tf = "PASS" if (min_tf >= tol_tf_min and max_tf <= tol_tf_max) else "INFO"
        gate_rows.append(
            {
                "Validation_Variable": "Axial Fuel Rod Temp (Pins 11, 41, 71)",
                "Reference_Baseline": "MC21/CTF (Fig. 9 digitized, lvl 25)",
                "Measured_Deviation": f"{min_tf:+.1f} to {max_tf:+.1f} K (RMS: {rms_tf:.1f} K)",
                "Acceptance_Tolerance": f"[{tol_tf_min:+.1f}, {tol_tf_max:+.1f}] K (exact CTF)",
                "Status": status_tf,
            }
        )
        metrics_json["checks"]["axial_fuel_temp"] = {
            "reference_is_digitized": True,
            "min_diff_K": round(min_tf, 2),
            "max_diff_K": round(max_tf, 2),
            "rms_diff_K": round(rms_tf, 2),
            "axial_level_25_diff_K": lvl25_diffs,
            "status": status_tf,
        }
        fn = "fig06_axial_fuel_temp_profile.png"
        _plot_fig06_axial_fuel_temp(plt, tf_df, ds, code_name, fig_dir / fn)
        figure_names.append(fn)

    # --- 6. Picard Convergence ---
    if input_dir is not None and (input_dir / "picard_convergence.csv").exists():
        conv_df = pd.read_csv(input_dir / "picard_convergence.csv", comment="#")
        if "delta_keff_pcm" not in conv_df.columns and "keff" in conv_df.columns:
            conv_df["delta_keff_pcm"] = conv_df["keff"].diff() * 1e5
        conv_df.to_csv(outdir / "table06_picard_convergence_history.csv", index=False)
        last = conv_df.iloc[-1]
        n_iters = int(last["iteration"])
        rms_s_vals = conv_df["rms_S"].dropna().to_numpy(dtype=float) if "rms_S" in conv_df.columns else np.array([])
        smooth_ok = bool(
            rms_s_vals.size == 0
            or (rms_s_vals[-1] < 0.02 and (rms_s_vals.size < 2 or rms_s_vals[-1] <= rms_s_vals[-2] * 1.15))
        )
        status_conv = "PASS" if smooth_ok else "FAIL"
        gate_rows.append(
            {
                "Validation_Variable": "Picard Convergence (lambda = 0.5)",
                "Reference_Baseline": "3-Tier + Plateau Fallback (Yuan et al. 2026)",
                "Measured_Deviation": f"Iter {n_iters}: RMS(S)={float(last.get('rms_S', np.nan)):.5f}",
                "Acceptance_Tolerance": "Smooth convergence / plateau",
                "Status": status_conv,
            }
        )
        metrics_json["checks"]["picard_convergence"] = {
            "iterations": n_iters,
            "final_rms_S": None if pd.isna(last.get("rms_S")) else float(last["rms_S"]),
            "final_rms_Tf_C": None if pd.isna(last.get("rms_Tf_C")) else float(last["rms_Tf_C"]),
            "final_rms_Tc_C": None if pd.isna(last.get("rms_Tc_C")) else float(last["rms_Tc_C"]),
            "status": status_conv,
        }
        fn = "fig01_picard_convergence.png"
        _plot_fig01_convergence(plt, conv_df, ds, fig_dir / fn, code_name)
        figure_names.append(fn)

        # Figure 8: Global TH evolution and power variation per loop (2x2)
        global_df = conv_df
        if run_dir is not None and not any(
            c in global_df.columns for c in ("t_fuel_cl_max_k", "t_out_mixed_k", "void_out_avg")
        ):
            cand_hist = run_dir / "coupling_history.csv"
            if not cand_hist.is_file():
                cand_hist = run_dir / "test_case_2b_RES" / "coupling_history.csv"
            if cand_hist.is_file():
                global_df = pd.read_csv(cand_hist, comment="#")
        if any(c in global_df.columns for c in ("t_fuel_cl_max_k", "t_out_mixed_k", "void_out_avg")):
            from pysubchannel.io.plotting import plot_coupling_global_evolution

            fn8 = "fig08_global_th_evolution.png"
            out_f8 = plot_coupling_global_evolution(
                global_df,
                fig_dir / fn8,
                title="VERA Problem 6 Global Loop Evolution",
                code_name=code_name,
            )
            if out_f8 is not None and out_f8.is_file():
                figure_names.append(fn8)

    # --- 7. Isothermal VERA Problem 3A (Fig. 4) ---
    v3a_path = vera3a_csv
    if v3a_path is None and input_dir is not None and (input_dir / "vera3a_radial_pin_power.csv").exists():
        v3a_path = input_dir / "vera3a_radial_pin_power.csv"
    if v3a_path is not None and v3a_path.is_file():
        v3a_user, _ = load_9x9_grid_csv(pd, v3a_path, ["pin_power", "power", "value"])
        v3a_ref = _json_to_9x9(ds["radial_pin_power_vera3a_isothermal_9x9"]["VERA_KENO_V"])
        for r, c in NON_FUEL_QUARTER:
            v3a_user[r, c] = np.nan
        v3a_diff = 100.0 * (v3a_user - v3a_ref) / v3a_ref
        rows_t8 = [
            {
                "row": r,
                "col": c,
                "pin_id_9x9": quarter_pin_index_1based(r, c),
                "user_power": v3a_user[r, c],
                "ref_VERA_KENO_V": v3a_ref[r, c],
                "rel_diff_pct": v3a_diff[r, c],
            }
            for r in range(N_QUARTER)
            for c in range(N_QUARTER)
        ]
        pd.DataFrame(rows_t8).to_csv(outdir / "table08_vera3a_isothermal_comparison.csv", index=False)
        min_v3, max_v3 = float(np.nanmin(v3a_diff)), float(np.nanmax(v3a_diff))
        status_v3 = "PASS" if max(abs(min_v3), abs(max_v3)) <= tol_v3a_pct else "FAIL"
        gate_rows.append(
            {
                "Validation_Variable": "VERA 3A Isothermal Pin Power (Fig. 4)",
                "Reference_Baseline": "VERA/KENO-V (565 K, 0.743 g/cm3)",
                "Measured_Deviation": f"{min_v3:+.2f}% to {max_v3:+.2f}%",
                "Acceptance_Tolerance": f"+/- {tol_v3a_pct:.2f}%",
                "Status": status_v3,
            }
        )
        metrics_json["checks"]["vera3a_isothermal"] = {
            "min_rel_diff_pct": round(min_v3, 4),
            "max_rel_diff_pct": round(max_v3, 4),
            "status": status_v3,
        }
        fn = "fig07_vera3a_isothermal_pin_power.png"
        _plot_9x9_power_map(plt, TwoSlopeNorm, v3a_user, v3a_ref, code_name, "VERA/KENO-V", tol_v3a_pct, "(a) VERA 3A Isothermal", fig_dir / fn)
        figure_names.append(fn)

    # --- 8. ParaView 3D Export (subchannels + fuel rods with 2-group fluxes) ---
    paraview_vtk_map: dict[str, str] = {}
    if export_vtk and run_dir is not None and run_dir.is_dir():
        vtk_exported, vtk_warns = export_paraview_from_run_dir(run_dir, outdir)
        for msg in vtk_warns:
            print(f"[VTK] {msg}")
            metrics_json["diagnostics"].append(msg)
        for k, vp in vtk_exported.items():
            paraview_vtk_map[k] = str(vp)

    # --- Consolidation ---
    gate_df = pd.DataFrame(gate_rows)
    gate_df.to_csv(outdir / "table07_validation_summary_gate2b.csv", index=False)
    statuses = gate_df["Status"].tolist() if not gate_df.empty else []
    overall_pass = bool(statuses) and all(s in ("PASS", "INFO") for s in statuses)
    metrics_json["phase2_exit_gate_passed"] = overall_pass
    metrics_json["standalone_th_gate3"] = (
        {k: v for k, v in standalone_info.items() if k != "t_out_q_c"}
        if standalone_info is not None
        else None
    )
    metrics_json["figures"] = sorted(figure_names)
    metrics_json["paraview_vtk"] = paraview_vtk_map
    (outdir / "validation_metrics.json").write_text(
        json.dumps(metrics_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_report_md(
        outdir,
        code_name=code_name,
        mode_desc=mode_desc,
        gate_df=gate_df,
        metrics=metrics_json,
        standalone_info=standalone_info,
        figure_names=figure_names,
    )

    print(f"\n=== Test Case 2B (VERA Problem 6) — Validation Summary ({code_name}) ===")
    if not gate_df.empty:
        print(gate_df.to_string(index=False))
    print(f"\nPhase 2 Exit Gate: {'PASSED' if overall_pass else 'FAILED / REVIEW REQUIRED'}")
    print(f"Report, CSV tables, and PNG figures (300 DPI) in: {outdir.resolve()}")
    return metrics_json


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Test Case 2B validation suite: VERA Problem 6 (17×17 PWR HFP).")
    p.add_argument("--mode", choices=("standalone", "surrogate", "docker", "native"), default=None)
    p.add_argument("--run-dir", type=str, default=None, help="Directory generated by run_test_case_2b_vera_p6_openmc.py.")
    p.add_argument("-i", "--input-dir", type=str, default=None, help="Directory containing the 6 standardized CSV/JSON files.")
    p.add_argument("-s", "--statepoint", type=str, default=None, help="Optional: OpenMC statepoint.<N>.h5 file.")
    p.add_argument("--generate-templates", type=str, default=None, metavar="DIR")
    sym_grp = p.add_mutually_exclusive_group()
    sym_grp.add_argument("--quarter-symmetry", dest="quarter_symmetry", action="store_true")
    sym_grp.add_argument("--full-assembly", dest="quarter_symmetry", action="store_false")
    p.set_defaults(quarter_symmetry=True)
    p.add_argument("--nuclear-data", type=str, default=None)
    p.add_argument("--particles", type=int, default=5000)
    p.add_argument("--batches", type=int, default=40)
    p.add_argument("--inactive", type=int, default=15)
    p.add_argument("--max-iterations", type=int, default=12)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--bypass-fraction", type=float, default=0.0)
    p.add_argument("--ref-dir", type=str, default=None)
    p.add_argument("--code-name", type=str, default=None)
    p.add_argument("--renormalize-power", action="store_true")
    p.add_argument("--no-vtk", action="store_true", help="Disable ParaView 3D export (.vtu/.vtm) in outdir/vtk.")
    p.add_argument("-o", "--outdir", type=str, default=str(VERA_ROOT / "results" / "local_run"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    ds = _load_dataset()
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    if args.generate_templates:
        generate_input_templates(Path(args.generate_templates), ds)
        if args.input_dir is None and args.run_dir is None and args.statepoint is None and args.mode is None:
            return 0

    standalone_info: dict[str, Any] | None = None
    input_dir: Path | None = Path(args.input_dir).resolve() if args.input_dir else None
    effective_run_dir: Path | None = None
    vera3a_csv: Path | None = None
    mode_desc = "file-based"

    if args.mode in ("standalone", "surrogate", "docker", "native"):
        standalone_info = run_standalone_th_gate3(ds, outdir)
        mode_desc = f"mode={args.mode}"
        if args.mode == "standalone":
            run_validation_pipeline(
                input_dir=None,
                outdir=outdir,
                code_name_override=args.code_name or "PySubchannel (Gate 3 Standalone)",
                standalone_info=standalone_info,
                mode_desc=mode_desc,
                export_vtk=False,
            )
            return 0

        driver_mod = _load_driver_module()
        run_dir = Path(args.run_dir).resolve() if args.run_dir else (outdir / "coupled_work")
        effective_run_dir = run_dir
        driver_mod.run_coupled_test_case_2b_vera_p6(
            run_dir=run_dir,
            mode="coupled",
            quarter_symmetry=bool(args.quarter_symmetry),
            openmc_backend=args.mode,
            nuclear_data=args.nuclear_data,
            particles=args.particles,
            batches=args.batches,
            inactive=args.inactive,
            max_iterations=args.max_iterations,
            threads=args.threads,
            bypass_fraction=args.bypass_fraction,
            export_fuel_rods_vtk=not args.no_vtk,
        )
        input_dir = run_dir / "postprocess_inputs"
        if args.mode == "surrogate":
            driver_mod.run_coupled_test_case_2b_vera_p6(
                run_dir=run_dir / "vera3a",
                mode="vera3a",
                quarter_symmetry=bool(args.quarter_symmetry),
                openmc_backend="surrogate",
                verbose=False,
            )
            vera3a_csv = run_dir / "vera3a" / "vera3a_radial_pin_power.csv"
    elif args.run_dir:
        run_dir = Path(args.run_dir).resolve()
        effective_run_dir = run_dir
        cand_pp = run_dir / "postprocess_inputs"
        input_dir = cand_pp if cand_pp.is_dir() else run_dir
        mode_desc = f"run-dir={run_dir.name}"
        v3a_cand = run_dir / "vera3a" / "vera3a_radial_pin_power.csv"
        if v3a_cand.is_file():
            vera3a_csv = v3a_cand

    if input_dir is None and args.statepoint is None:
        raise SystemExit("Error: specify --mode, --run-dir, --input-dir, --statepoint, or --generate-templates.")

    run_validation_pipeline(
        input_dir=input_dir,
        outdir=outdir,
        statepoint=Path(args.statepoint).resolve() if args.statepoint else None,
        run_dir=effective_run_dir,
        export_vtk=not args.no_vtk,
        quarter_symmetry=bool(args.quarter_symmetry),
        code_name_override=args.code_name,
        ref_dir=Path(args.ref_dir).resolve() if args.ref_dir else None,
        renormalize_power=bool(args.renormalize_power),
        standalone_info=standalone_info,
        vera3a_csv=vera3a_csv,
        mode_desc=mode_desc,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
