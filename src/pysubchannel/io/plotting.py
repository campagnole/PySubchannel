"""Lightweight global evolution plots for multiphysics coupling (Ring 3).

`matplotlib` is imported strictly *lazily* inside the functions so that the
PySubchannel core works without mandatory graphical dependencies.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


def _extract_series(rows: Sequence[Mapping[str, Any]], key: str) -> np.ndarray:
    vals: list[float] = []
    for r in rows:
        raw = r.get(key)
        if raw is None or raw == "":
            vals.append(math.nan)
            continue
        try:
            fv = float(raw)
        except (TypeError, ValueError):
            fv = math.nan
        vals.append(fv if math.isfinite(fv) else math.nan)
    return np.asarray(vals, dtype=np.float64)


def _normalize_history_rows(history: Any) -> list[Mapping[str, Any]]:
    """Accepts `Sequence[Mapping]` or `pandas.DataFrame` (without importing pandas)."""
    if hasattr(history, "to_dict") and callable(history.to_dict):
        records = history.to_dict(orient="records")
        return list(records)
    if isinstance(history, Sequence):
        return [r for r in history if isinstance(r, Mapping)]
    return []


def plot_coupling_global_evolution(
    history: Any,
    out_path: str | Path,
    *,
    title: str = "Coupled Loop Global Thermal-Hydraulic Evolution",
    code_name: str = "OpenMC/PySubchannel",
    dpi: int = 300,
) -> Path | None:
    """Generates a 2x2 (300 DPI) figure showing per-loop global KPIs and power change.

    Silently returns ``None`` if ``matplotlib`` is not installed or if
    ``history`` is empty.
    """
    rows = _normalize_history_rows(history)
    if not rows:
        return None

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    iters = _extract_series(rows, "iteration")
    if not np.any(np.isfinite(iters)):
        iters = np.arange(1, len(rows) + 1, dtype=np.float64)

    t_cl = _extract_series(rows, "t_fuel_cl_max_k")
    t_eff = _extract_series(rows, "t_fuel_eff_max_k")
    t_clad = _extract_series(rows, "t_clad_max_k")
    t_out_mix_k = _extract_series(rows, "t_out_mixed_k")
    t_out_max_k = _extract_series(rows, "t_out_max_k")
    a_out = _extract_series(rows, "void_out_avg")
    a_max = _extract_series(rows, "void_max")
    p_rms = _extract_series(rows, "power_rms_rel") * 100.0
    p_rms_raw = _extract_series(rows, "power_rms_raw_rel") * 100.0
    p_max = _extract_series(rows, "power_max_rel") * 100.0

    # Fallback for alternative column names coming from legacy CSVs
    if not np.any(np.isfinite(p_rms)):
        p_rms = _extract_series(rows, "rms_s") * 100.0
    if not np.any(np.isfinite(p_rms)):
        p_rms = _extract_series(rows, "rms_S") * 100.0

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    try:
        ax_fuel, ax_cool, ax_void, ax_pow = axes.ravel()
        xtick_vals = [int(round(v)) for v in iters if math.isfinite(v)]
        x_lo = (min(xtick_vals) - 0.35) if xtick_vals else 0.5
        x_hi = (max(xtick_vals) + 0.35) if xtick_vals else 1.5

        # (a) Fuel and cladding [K]
        has_fuel = False
        for arr, lbl, style, col in (
            (t_cl, r"$T_{\mathrm{fuel,cl,max}}$", "-o", "#b71c1c"),
            (t_eff, r"$T_{\mathrm{fuel,eff,max}}$", "--s", "#ef6c00"),
            (t_clad, r"$T_{\mathrm{clad,max}}$", "-.^", "#455a64"),
        ):
            if np.any(np.isfinite(arr)):
                ax_fuel.plot(iters, arr, style, color=col, lw=1.8, ms=5.0, label=lbl)
                has_fuel = True
        ax_fuel.set_title("(a) Peak Fuel & Cladding Temperature")
        ax_fuel.set_xlabel("Coupling Iteration ($n$)")
        ax_fuel.set_ylabel("Temperature [K]")
        ax_fuel.set_xlim(x_lo, x_hi)
        if xtick_vals and len(xtick_vals) <= 20:
            ax_fuel.set_xticks(xtick_vals)
        ax_fuel.grid(True, ls=":", alpha=0.45)
        if has_fuel:
            ax_fuel.legend(loc="best", fontsize=8.5)
        else:
            ax_fuel.text(0.5, 0.5, "No fuel temperature data", ha="center", va="center", transform=ax_fuel.transAxes)

        # (b) Coolant outlet [C] + secondary axis [K]
        has_cool = False
        t_mix_c = t_out_mix_k - 273.15
        t_max_c = t_out_max_k - 273.15
        for arr, lbl, style, col in (
            (t_mix_c, r"$T_{\mathrm{out,mixed}}$ (mass-avg)", "-o", "#1565c0"),
            (t_max_c, r"$T_{\mathrm{out,max}}$", "--s", "#00838f"),
        ):
            if np.any(np.isfinite(arr)):
                ax_cool.plot(iters, arr, style, color=col, lw=1.8, ms=5.0, label=lbl)
                has_cool = True
        ax_cool.set_title("(b) Coolant Outlet Temperature")
        ax_cool.set_xlabel("Coupling Iteration ($n$)")
        ax_cool.set_ylabel(r"Temperature [$^\circ$C]")
        ax_cool.set_xlim(x_lo, x_hi)
        if xtick_vals and len(xtick_vals) <= 20:
            ax_cool.set_xticks(xtick_vals)
        ax_cool.grid(True, ls=":", alpha=0.45)
        if has_cool:
            y0, y1 = ax_cool.get_ylim()
            if abs(y1 - y0) < 0.2:
                ym = 0.5 * (y0 + y1)
                ax_cool.set_ylim(ym - 0.25, ym + 0.25)
            ax_cool_k = ax_cool.twinx()
            cy0, cy1 = ax_cool.get_ylim()
            ax_cool_k.set_ylim(cy0 + 273.15, cy1 + 273.15)
            ax_cool_k.set_ylabel("Temperature [K]", color="#37474f")
            ax_cool.legend(loc="best", fontsize=8.5)
        else:
            ax_cool.text(0.5, 0.5, "No coolant outlet data", ha="center", va="center", transform=ax_cool.transAxes)

        # (c) Outlet void fraction [-]
        has_void = False
        for arr, lbl, style, col in (
            (a_out, r"$\bar{\alpha}_{\mathrm{out}}$ (area-avg)", "-o", "#2e7d32"),
            (a_max, r"$\alpha_{\mathrm{max}}$", "--^", "#6a1b9a"),
        ):
            if np.any(np.isfinite(arr)):
                ax_void.plot(iters, arr, style, color=col, lw=1.8, ms=5.0, label=lbl)
                has_void = True
        ax_void.set_title("(c) Outlet & Peak Void Fraction")
        ax_void.set_xlabel("Coupling Iteration ($n$)")
        ax_void.set_ylabel(r"Void Fraction $\alpha$ [-]")
        ax_void.set_xlim(x_lo, x_hi)
        if xtick_vals and len(xtick_vals) <= 20:
            ax_void.set_xticks(xtick_vals)
        if has_void:
            all_v = np.concatenate([a_out[np.isfinite(a_out)], a_max[np.isfinite(a_max)]])
            vmax = float(np.max(all_v)) if all_v.size else 0.0
            ax_void.set_ylim(-0.005, max(0.05, 1.15 * vmax))
            ax_void.legend(loc="best", fontsize=8.5)
        else:
            ax_void.text(0.5, 0.5, "No void fraction data", ha="center", va="center", transform=ax_void.transAxes)
        ax_void.grid(True, ls=":", alpha=0.45)

        # (d) Power change per loop [%]
        has_pow = False
        for arr, lbl, style, col in (
            (p_rms, r"$\mathrm{RMS}(\Delta P / P_{\mathrm{avg}})$ applied [%]", "-o", "#263238"),
            (p_rms_raw, r"$\mathrm{RMS}(\Delta P / P_{\mathrm{avg}})$ OpenMC raw [%]", ":d", "#78909c"),
            (p_max, r"$\max |\Delta P| / P_{\mathrm{avg}}$ applied [%]", "--s", "#d84315"),
        ):
            if np.any(np.isfinite(arr)):
                ax_pow.plot(iters, arr, style, color=col, lw=1.7, ms=4.8, label=lbl)
                has_pow = True
        ax_pow.set_title("(d) Power Redistribution per Loop")
        ax_pow.set_xlabel("Coupling Iteration ($n$)")
        ax_pow.set_ylabel("Power Change [%]")
        ax_pow.set_xlim(x_lo, x_hi)
        if xtick_vals and len(xtick_vals) <= 20:
            ax_pow.set_xticks(xtick_vals)
        if has_pow:
            pos_vals = np.concatenate([
                p_rms[np.isfinite(p_rms) & (p_rms > 0)],
                p_rms_raw[np.isfinite(p_rms_raw) & (p_rms_raw > 0)],
                p_max[np.isfinite(p_max) & (p_max > 0)],
            ])
            if pos_vals.size > 0 and (float(np.max(pos_vals)) / max(float(np.min(pos_vals)), 1e-12)) > 20.0:
                ax_pow.set_yscale("log")
            else:
                ax_pow.set_ylim(bottom=0.0)
            ax_pow.legend(loc="best", fontsize=8.0)
        else:
            ax_pow.text(0.5, 0.5, "No power-change data", ha="center", va="center", transform=ax_pow.transAxes)
        ax_pow.grid(True, which="both", ls=":", alpha=0.45)

        fig.suptitle(f"{title} — {code_name}", fontsize=13, fontweight="bold", y=0.995)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
        fig.savefig(target, dpi=dpi, bbox_inches="tight")
        return target
    finally:
        plt.close(fig)
