"""Shared OpenMC-style terminal output and unified logging infrastructure (Ring 3).

All borders and the ASCII header use strictly pure ASCII characters for
full compatibility with Windows terminals (`cp1252`).
"""

from __future__ import annotations

import math
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

import numpy as np
from numpy.typing import NDArray

from pysubchannel import __version__

_BANNER_LOGO: tuple[str, ...] = (
    "                                %%%%%%%%%%%%%%%%",
    "                           %%%%%%%%%%%%%%%%%%%%%%%%",
    "                        %%%%%%                  %%%%%%",
    "                      %%%%%    PySubchannel       %%%%%",
    "                     %%%%%     PWR Subchannel      %%%%%",
    "                      %%%%%    Analysis Code      %%%%%",
    "                        %%%%%%                  %%%%%%",
    "                           %%%%%%%%%%%%%%%%%%%%%%%%",
    "                                %%%%%%%%%%%%%%%%",
)


class TeeConsoleLogger:
    """Writes messages simultaneously to the terminal and to a UTF-8 log file."""

    def __init__(
        self,
        log_path: str | Path | None = None,
        *,
        enabled: bool = True,
        append: bool = False,
        stream: TextIO | None = None,
    ) -> None:
        self.log_path = Path(log_path) if log_path is not None else None
        self.enabled = bool(enabled)
        self.append = bool(append)
        self._stream = stream
        self._fh: TextIO | None = None

    def __enter__(self) -> TeeConsoleLogger:
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            if self.append:
                self._fh = self.log_path.open("a", encoding="utf-8", errors="replace")
            else:
                self._fh = self.log_path.open("w", encoding="utf-8", errors="replace")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.close()

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.flush()
                self._fh.close()
            finally:
                self._fh = None

    def write(self, text: str = "") -> None:
        if self._fh is not None:
            self._fh.write(text)
            self._fh.flush()
        if self.enabled:
            out = self._stream if self._stream is not None else sys.stdout
            try:
                out.write(text)
            except UnicodeEncodeError:
                enc = getattr(out, "encoding", None) or "ascii"
                out.write(text.encode(enc, errors="replace").decode(enc, errors="replace"))
            out.flush()

    def print(self, line: str = "") -> None:
        self.write(f"{line}\n")

    def run_streaming_subprocess(
        self,
        cmd: list[str],
        *,
        cwd: str | Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> int:
        """Runs a subprocess streaming stdout/stderr live to both terminal and log."""
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            env=dict(env) if env is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                self.write(line)
        finally:
            proc.stdout.close()
        return int(proc.wait())


def format_openmc_style_banner(
    *,
    title: str = "PySubchannel",
    mode: str = "standalone",
    case_name: str = "",
    metadata: Mapping[str, str] | None = None,
    width: int = 86,
) -> str:
    """Formats a pure ASCII (cp1252-safe) OpenMC-style header banner."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    sep = "=" * width
    lines: list[str] = [sep]
    lines.extend(_BANNER_LOGO)
    lines.append("")
    lines.append(f"  {title}")
    lines.append(f"  {'Version':<18}: {__version__}")
    lines.append(f"  {'Date/Time':<18}: {ts}")
    lines.append(f"  {'Execution Mode':<18}: {mode}")
    if case_name:
        lines.append(f"  {'Case':<18}: {case_name}")
    if metadata:
        for k, v in metadata.items():
            lines.append(f"  {str(k):<18}: {v}")
    lines.append(sep)
    return "\n".join(lines)


def format_phase_header(label: str, width: int = 86) -> str:
    """Formats a highlighted OpenMC-style phase separator (`===> LABEL <===`)."""
    core = f"   {label.strip()}   "
    rem = max(width - len(core) - 2, 6)
    left = rem // 2
    right = rem - left
    return f"{'=' * left}>{core}<{'=' * right}"


@dataclass(frozen=True)
class PowerChangeMetrics:
    """Spatial and global power variation metrics between two states."""

    p_prev_total_w: float
    p_curr_total_w: float
    delta_p_total_w: float
    delta_p_total_pct: float
    rms_rel: float
    rms_raw_rel: float | None
    max_rel: float
    max_raw_rel: float | None
    max_loc: tuple[int, ...]
    max_z_m: float | None
    l2_rel: float
    fq_prev: float
    fq_curr: float
    delta_fq_pct: float
    omega_used: float
    is_initial_comparison: bool


def _compute_fq(power_arr: NDArray[np.float64], mask: NDArray[np.bool_] | None) -> float:
    vals = power_arr[mask] if mask is not None else power_arr.ravel()
    if vals.size == 0:
        return 0.0
    p_mean = float(np.mean(vals))
    if p_mean <= 1.0e-30:
        return 0.0
    return float(np.max(vals) / p_mean)


def compute_power_change_metrics(
    p_curr_w: NDArray[np.float64],
    p_prev_w: NDArray[np.float64],
    *,
    p_raw_w: NDArray[np.float64] | None = None,
    active_mask: NDArray[np.bool_] | None = None,
    z_centers_m: NDArray[np.float64] | None = None,
    omega_used: float = 1.0,
    is_initial_comparison: bool = False,
) -> PowerChangeMetrics:
    """Computes spatial and global power change metrics (SI)."""
    curr = np.asarray(p_curr_w, dtype=np.float64)
    prev = np.asarray(p_prev_w, dtype=np.float64)
    if curr.shape != prev.shape:
        raise ValueError(f"Incompatible power shapes: curr={curr.shape} vs prev={prev.shape}.")

    mask: NDArray[np.bool_] | None = None
    if active_mask is not None:
        am = np.asarray(active_mask, dtype=np.bool_)
        if am.shape == curr.shape:
            mask = am
        elif am.ndim == 2 and curr.ndim == 3 and am.shape == curr.shape[1:]:
            mask = np.broadcast_to(am[None, :, :], curr.shape)
        else:
            raise ValueError(
                f"active_mask incompatible with p_curr_w {curr.shape}: received {am.shape}."
            )

    c_vec = curr[mask] if mask is not None else curr.ravel()
    p_vec = prev[mask] if mask is not None else prev.ravel()
    p_prev_tot = float(np.sum(p_vec))
    p_curr_tot = float(np.sum(c_vec))
    dp_tot = p_curr_tot - p_prev_tot
    dp_tot_pct = (100.0 * dp_tot / p_prev_tot) if abs(p_prev_tot) > 1.0e-30 else 0.0

    p_avg = max(float(np.mean(c_vec)), float(np.mean(p_vec)), 1.0e-30)
    diff = curr - prev
    diff_vec = c_vec - p_vec
    abs_diff_masked = np.where(mask, np.abs(diff), -1.0) if mask is not None else np.abs(diff)
    flat_max_idx = int(np.argmax(abs_diff_masked))
    max_loc = tuple(int(i) for i in np.unravel_index(flat_max_idx, curr.shape))

    rms_rel = float(np.sqrt(np.mean((diff_vec / p_avg) ** 2)))
    max_rel = float(np.max(np.abs(diff_vec)) / p_avg)
    c_norm = float(np.linalg.norm(c_vec))
    p_norm = float(np.linalg.norm(p_vec))
    l2_rel = float(np.linalg.norm(diff_vec) / max(c_norm, p_norm, 1.0e-30))

    rms_raw_rel: float | None = None
    max_raw_rel: float | None = None
    if p_raw_w is not None:
        raw = np.asarray(p_raw_w, dtype=np.float64)
        if raw.shape == curr.shape:
            r_vec = raw[mask] if mask is not None else raw.ravel()
            r_diff = r_vec - p_vec
            r_avg = max(float(np.mean(r_vec)), float(np.mean(p_vec)), 1.0e-30)
            rms_raw_rel = float(np.sqrt(np.mean((r_diff / r_avg) ** 2)))
            max_raw_rel = float(np.max(np.abs(r_diff)) / r_avg)

    max_z_m: float | None = None
    if z_centers_m is not None and len(max_loc) >= 1:
        zc = np.asarray(z_centers_m, dtype=np.float64).ravel()
        if 0 <= max_loc[0] < zc.size:
            max_z_m = float(zc[max_loc[0]])

    fq_prev = _compute_fq(prev, mask)
    fq_curr = _compute_fq(curr, mask)
    delta_fq_pct = (100.0 * (fq_curr - fq_prev) / fq_prev) if fq_prev > 1.0e-30 else 0.0

    return PowerChangeMetrics(
        p_prev_total_w=p_prev_tot,
        p_curr_total_w=p_curr_tot,
        delta_p_total_w=dp_tot,
        delta_p_total_pct=dp_tot_pct,
        rms_rel=rms_rel,
        rms_raw_rel=rms_raw_rel,
        max_rel=max_rel,
        max_raw_rel=max_raw_rel,
        max_loc=max_loc,
        max_z_m=max_z_m,
        l2_rel=l2_rel,
        fq_prev=fq_prev,
        fq_curr=fq_curr,
        delta_fq_pct=delta_fq_pct,
        omega_used=float(omega_used),
        is_initial_comparison=bool(is_initial_comparison),
    )


def format_power_update_block(metrics: PowerChangeMetrics) -> str:
    """Formats a readable block reporting that power was updated and by how much."""
    ref_label = "initial profile" if metrics.is_initial_comparison else "previous loop"
    if len(metrics.max_loc) == 3:
        loc_str = f"(iz={metrics.max_loc[0]}, ry={metrics.max_loc[1]}, rx={metrics.max_loc[2]})"
    elif len(metrics.max_loc) == 2:
        loc_str = f"(iz={metrics.max_loc[0]}, ch={metrics.max_loc[1]})"
    else:
        loc_str = str(metrics.max_loc)
    if metrics.max_z_m is not None:
        loc_str += f" @ z={metrics.max_z_m:.3f} m"

    lines = [
        f"  [POWER UPDATED] Compared against {ref_label} (relax omega={metrics.omega_used:.3f}):",
        (
            f"    Total Power      : {metrics.p_prev_total_w * 1e-6:.4f} -> "
            f"{metrics.p_curr_total_w * 1e-6:.4f} MW (dP_tot={metrics.delta_p_total_pct:+.4f}%)"
        ),
        (
            f"    Applied Change   : RMS(dP/P_avg)={metrics.rms_rel * 100.0:.3f}% | "
            f"max|dP|/P_avg={metrics.max_rel * 100.0:.3f}% at {loc_str}"
        ),
        f"    Relative L2 Norm : {metrics.l2_rel * 100.0:.3f}%",
        (
            f"    Peak Factor F_Q  : {metrics.fq_prev:.4f} -> {metrics.fq_curr:.4f} "
            f"({metrics.delta_fq_pct:+.2f}%)"
        ),
    ]
    if metrics.rms_raw_rel is not None and metrics.max_raw_rel is not None:
        lines.insert(
            3,
            (
                f"    OpenMC Raw Delta : RMS(dP/P_avg)={metrics.rms_raw_rel * 100.0:.3f}% | "
                f"max|dP|/P_avg={metrics.max_raw_rel * 100.0:.3f}%"
            ),
        )
    return "\n".join(lines)


def extract_global_th_kpis(
    session: Any,
    *,
    doppler_formula: str = "arnold_dannels",
) -> dict[str, float | None]:
    """Extracts global TH quantities in SI from a `SubchannelSession`."""
    geom = session.geom
    st = session.state
    fs = session.fuel_state

    m_out = np.maximum(st.mass_flow[-1, :], 0.0)
    m_out_sum = float(np.sum(m_out))
    t_out_row = st.temperature[-1, :]
    t_out_mixed = (
        float(np.sum(m_out * t_out_row) / m_out_sum)
        if m_out_sum > 1.0e-30
        else float(np.mean(t_out_row))
    )
    t_out_min = float(np.min(t_out_row))
    t_out_max = float(np.max(t_out_row))

    area_tot = max(float(np.sum(geom.area)), 1.0e-30)
    void_out_avg = float(np.sum(geom.area * st.void_fraction[-1, :]) / area_tot)
    void_max = float(np.max(st.void_fraction))
    rho_out_avg = float(np.sum(geom.area * st.density[-1, :]) / area_tot)
    dp_core_pa = float(np.mean(st.pressure_drop_total[-1, :]))

    fin_dnbr = st.dnbr[np.isfinite(st.dnbr) & (st.dnbr < 1.0e6)]
    min_dnbr: float | None = float(np.min(fin_dnbr)) if fin_dnbr.size > 0 else None

    q_vals = st.linear_power
    q_mean = float(np.mean(q_vals)) if q_vals.size > 0 else 0.0
    f_q = float(np.max(q_vals) / q_mean) if q_mean > 1.0e-30 else 0.0

    if fs is not None:
        gt_raw = getattr(fs, "is_guide_tube", None)
        if gt_raw is None:
            gt_raw = getattr(session, "guide_tube_mask", None)
        if gt_raw is not None:
            gt_flat = np.asarray(gt_raw, dtype=np.bool_).ravel()
            active_cols = ~gt_flat if gt_flat.size == fs.t_fuel_centerline.shape[1] else None
        else:
            active_cols = None

        if active_cols is not None and bool(np.any(active_cols)):
            t_cl = fs.t_fuel_centerline[:, active_cols]
            t_s = fs.t_fuel_surface[:, active_cols]
            t_avg = fs.t_fuel_avg[:, active_cols]
            t_co = fs.t_clad_outer[:, active_cols]
        else:
            t_cl = fs.t_fuel_centerline
            t_s = fs.t_fuel_surface
            t_avg = fs.t_fuel_avg
            t_co = fs.t_clad_outer

        dk = doppler_formula.strip().lower()
        if dk == "arnold_dannels":
            t_eff = t_s + 0.35 * (t_cl - t_s)
        elif dk == "rowlands":
            t_eff = (5.0 / 9.0) * t_s + (4.0 / 9.0) * t_cl
        else:
            t_eff = t_avg

        t_fuel_cl_max = float(np.max(t_cl))
        t_fuel_eff_max = float(np.max(t_eff))
        t_clad_max = float(np.max(t_co))
    else:
        t_fuel_cl_max = t_out_max
        t_fuel_eff_max = t_out_max
        t_clad_max = t_out_max

    return {
        "t_fuel_cl_max_k": t_fuel_cl_max,
        "t_fuel_eff_max_k": t_fuel_eff_max,
        "t_clad_max_k": t_clad_max,
        "t_out_mixed_k": t_out_mixed,
        "t_out_min_k": t_out_min,
        "t_out_max_k": t_out_max,
        "void_out_avg": void_out_avg,
        "void_max": void_max,
        "rho_out_avg_kg_m3": rho_out_avg,
        "delta_p_core_pa": dp_core_pa,
        "min_dnbr": min_dnbr,
        "f_q": f_q,
    }


def format_th_loop_summary(
    kpis: Mapping[str, float | None],
    *,
    th_metrics: Mapping[str, float],
    iteration: int | None = None,
    max_iterations: int | None = None,
) -> str:
    """Formats a SIMPLE solver convergence summary and global KPIs in SI + C."""
    conv = bool(th_metrics.get("converged", 0.0) >= 0.5)
    n_it = int(th_metrics.get("iterations", 0.0))
    res_p = float(th_metrics.get("res_pressure", math.nan))
    res_h = float(th_metrics.get("res_enthalpy", math.nan))
    m_err = float(th_metrics.get("mass_balance_error", 0.0))
    e_err = float(th_metrics.get("energy_balance_error", 0.0))

    t_cl = kpis.get("t_fuel_cl_max_k") or 0.0
    t_eff = kpis.get("t_fuel_eff_max_k") or 0.0
    t_clad = kpis.get("t_clad_max_k") or 0.0
    t_out_m = kpis.get("t_out_mixed_k") or 0.0
    t_out_x = kpis.get("t_out_max_k") or 0.0
    a_out = kpis.get("void_out_avg") or 0.0
    a_max = kpis.get("void_max") or 0.0
    dp_kpa = (kpis.get("delta_p_core_pa") or 0.0) * 1.0e-3
    dnbr = kpis.get("min_dnbr")
    dnbr_s = f"{dnbr:.3f}" if (dnbr is not None and math.isfinite(dnbr)) else "N/A"
    tag = (
        f"Loop {iteration}/{max_iterations}"
        if (iteration is not None and max_iterations is not None)
        else (f"Loop {iteration}" if iteration is not None else "SIMPLE")
    )
    status_s = "CONVERGED" if conv else "NOT CONVERGED"

    return "\n".join(
        [
            (
                f"  [TH {status_s}] {tag} | iters={n_it} | res_P={res_p:.2e} | res_H={res_h:.2e} | "
                f"mass_err={m_err:.2e} | energy_err={e_err:.2e}"
            ),
            (
                f"    Fuel Peak        : T_cl,max={t_cl:.2f} K ({t_cl - 273.15:.2f} C) | "
                f"T_eff,max={t_eff:.2f} K | T_clad,max={t_clad:.2f} K"
            ),
            (
                f"    Coolant Outlet   : T_out,mixed={t_out_m:.2f} K ({t_out_m - 273.15:.2f} C) | "
                f"T_out,max={t_out_x:.2f} K ({t_out_x - 273.15:.2f} C)"
            ),
            (
                f"    Void & Margins   : alpha_out,avg={a_out:.5f} | alpha_max={a_max:.5f} | "
                f"dP={dp_kpa:.2f} kPa | DNBR_min={dnbr_s}"
            ),
        ]
    )


class CLIProgressPrinter:
    """Live progress callback for steady-state and transient SIMPLE solvers."""

    def __init__(
        self,
        *,
        mode: str = "steady",
        logger: TeeConsoleLogger | None = None,
        stride: int = 10,
        min_interval_s: float = 0.4,
        p_tot_base_w: float | None = None,
    ) -> None:
        self.mode = mode.strip().lower()
        self.logger = logger if logger is not None else TeeConsoleLogger(enabled=True)
        self.stride = max(int(stride), 1)
        self.min_interval_s = float(min_interval_s)
        self.p_tot_base_w = p_tot_base_w
        self._header_printed = False
        self._last_print_t = -1.0e9
        self._last_power_w: NDArray[np.float64] | float | None = (
            float(p_tot_base_w) if p_tot_base_w is not None else None
        )

    def _emit(self, line: str) -> None:
        self.logger.print(line)

    def __call__(self, evt: dict[str, Any]) -> None:
        now = time.perf_counter()
        if evt.get("kind") == "transient_step" or self.mode == "transient":
            if not self._header_printed:
                self._emit(
                    f"  {'Step':>5} {'t(s)':>8} {'P_tot(MW)':>10} {'dP_tot(%)':>10} "
                    f"{'T_fuel(K)':>10} {'T_out(K)':>9} {'alpha_max':>10} {'DNBR_min':>9} {'Status':>7}"
                )
                self._emit("  " + "-" * 86)
                self._header_printed = True

            kpis = evt.get("kpis", {})
            step = int(evt.get("step", 0))
            t_s = float(evt.get("t_s", 0.0))
            p_w = float(kpis.get("power_total_w", kpis.get("power_wall_w", 0.0)))
            if isinstance(self._last_power_w, float) and self._last_power_w > 1.0e-30:
                dp_pct = 100.0 * (p_w - self._last_power_w) / self._last_power_w
            else:
                dp_pct = 0.0
            self._last_power_w = p_w
            tf_k = float(kpis.get("max_t_fuel_k", 0.0))
            to_k = float(kpis.get("max_t_out_k", 0.0))
            a_max = float(kpis.get("alpha_max", 0.0))
            dnbr = float(kpis.get("min_dnbr", math.inf))
            dnbr_s = f"{dnbr:9.3f}" if (math.isfinite(dnbr) and dnbr < 900.0) else "      N/A"
            ok_s = "OK" if bool(evt.get("converged", True)) else "FAIL"
            self._emit(
                f"  {step:5d} {t_s:8.3f} {p_w * 1e-6:10.4f} {dp_pct:+10.3f} "
                f"{tf_k:10.2f} {to_k:9.2f} {a_max:10.5f} {dnbr_s} {ok_s:>7}"
            )
            return

        it = int(evt.get("iteration", 0))
        max_it = int(evt.get("max_outer_iter", 0))
        conv = bool(evt.get("converged", False))
        elapsed = float(evt.get("elapsed_s", 0.0))

        if self.mode == "coupled_inner":
            if it == 1:
                self._emit("  Running PySubchannel SIMPLE solver ...")
                self._last_print_t = now
                return
            if not conv and (now - self._last_print_t) < max(self.min_interval_s, 1.0):
                return
            res_p = float(evt.get("res_pressure", math.nan))
            res_h = float(evt.get("res_enthalpy", math.nan))
            res_m = float(evt.get("res_momentum", math.nan))
            self._emit(
                f"    SIMPLE iter {it:4d}/{max_it}: res_P={res_p:.2e} res_H={res_h:.2e} "
                f"res_M={res_m:.2e} ({elapsed:.2f} s)"
            )
            self._last_print_t = now
            return

        should_print = (
            it == 1
            or conv
            or (it % self.stride == 0)
            or (now - self._last_print_t >= self.min_interval_s)
        )
        if not should_print:
            return
        if not self._header_printed:
            self._emit(
                f"  {'Iter':>4} {'res_P':>10} {'res_H':>10} {'res_M':>10} "
                f"{'T_out_avg':>10} {'T_out_max':>10} {'alpha_out':>10} {'t(s)':>7}"
            )
            self._emit("  " + "-" * 78)
            self._header_printed = True

        res_p = float(evt.get("res_pressure", math.nan))
        res_h = float(evt.get("res_enthalpy", math.nan))
        res_m = float(evt.get("res_momentum", math.nan))
        t_avg = evt.get("t_out_mixed_k")
        t_max = evt.get("t_out_max_k")
        a_out = evt.get("void_out_avg")
        t_avg_s = f"{float(t_avg):10.2f}" if t_avg is not None else "       ---"
        t_max_s = f"{float(t_max):10.2f}" if t_max is not None else "       ---"
        a_out_s = f"{float(a_out):10.5f}" if a_out is not None else "       ---"
        mark = " *" if conv else ""
        self._emit(
            f"  {it:4d} {res_p:10.2e} {res_h:10.2e} {res_m:10.2e} "
            f"{t_avg_s} {t_max_s} {a_out_s} {elapsed:7.2f}{mark}"
        )
        self._last_print_t = now
