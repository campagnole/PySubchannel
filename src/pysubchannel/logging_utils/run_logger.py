"""Thread-safe per-run dual stdout/stderr/warnings/traceback logger (Ring 3).

Every PySubchannel simulation run writes a dedicated log file matching its run
identifier (`RUN_NAME_XXXX.log`) with the standardized diagnostic header at the
top and captures all console outputs, warnings, Python `logging` messages,
solver progress, and full exception tracebacks simultaneously to both the
screen/UI callback and the log file.
"""

from __future__ import annotations

import logging
import math
import sys
import threading
import time
import traceback
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from pysubchannel.logging_utils.header import format_diagnostic_header


@dataclass(frozen=True)
class ProcessTimingRecord:
    """Per-process (per-MPI-rank) execution and parallel coupling timing record [s]."""

    rank: int
    wall_time_s: float
    iterative_solve_time_s: float = 0.0
    fuel_solve_time_s: float = 0.0
    parallel_coupling_time_s: float = 0.0
    halo_exchange_time_s: float = 0.0
    allreduce_time_s: float = 0.0
    gather_bcast_time_s: float = 0.0
    barrier_time_s: float = 0.0
    p2p_time_s: float = 0.0
    halo_exchange_calls: int = 0
    allreduce_calls: int = 0
    gather_bcast_calls: int = 0
    barrier_calls: int = 0
    p2p_calls: int = 0
    threads: int = 1
    hostname: str = ""
    pid: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": int(self.rank),
            "wall_time_s": round(float(self.wall_time_s), 6),
            "iterative_solve_time_s": round(float(self.iterative_solve_time_s), 6),
            "fuel_solve_time_s": round(float(self.fuel_solve_time_s), 6),
            "parallel_coupling_time_s": round(float(self.parallel_coupling_time_s), 6),
            "halo_exchange_time_s": round(float(self.halo_exchange_time_s), 6),
            "allreduce_time_s": round(float(self.allreduce_time_s), 6),
            "gather_bcast_time_s": round(float(self.gather_bcast_time_s), 6),
            "barrier_time_s": round(float(self.barrier_time_s), 6),
            "p2p_time_s": round(float(self.p2p_time_s), 6),
            "halo_exchange_calls": int(self.halo_exchange_calls),
            "allreduce_calls": int(self.allreduce_calls),
            "gather_bcast_calls": int(self.gather_bcast_calls),
            "barrier_calls": int(self.barrier_calls),
            "p2p_calls": int(self.p2p_calls),
            "threads": int(self.threads),
            "hostname": self.hostname,
            "pid": int(self.pid),
        }

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ProcessTimingRecord:
        return cls(
            rank=int(data.get("rank", 0)),
            wall_time_s=float(data.get("wall_time_s", 0.0)),
            iterative_solve_time_s=float(data.get("iterative_solve_time_s", 0.0)),
            fuel_solve_time_s=float(data.get("fuel_solve_time_s", 0.0)),
            parallel_coupling_time_s=float(data.get("parallel_coupling_time_s", 0.0)),
            halo_exchange_time_s=float(data.get("halo_exchange_time_s", 0.0)),
            allreduce_time_s=float(data.get("allreduce_time_s", 0.0)),
            gather_bcast_time_s=float(data.get("gather_bcast_time_s", 0.0)),
            barrier_time_s=float(data.get("barrier_time_s", 0.0)),
            p2p_time_s=float(data.get("p2p_time_s", 0.0)),
            halo_exchange_calls=int(data.get("halo_exchange_calls", 0)),
            allreduce_calls=int(data.get("allreduce_calls", 0)),
            gather_bcast_calls=int(data.get("gather_bcast_calls", 0)),
            barrier_calls=int(data.get("barrier_calls", 0)),
            p2p_calls=int(data.get("p2p_calls", 0)),
            threads=int(data.get("threads", 1)),
            hostname=str(data.get("hostname", "")),
            pid=int(data.get("pid", 0)),
        )


@dataclass(frozen=True)
class ExecutionTimingSummary:
    """Consolidated end-of-run wall clock, iterative solver, and parallel coupling summary."""

    total_wall_time_s: float
    iterative_solve_time_s: float = 0.0
    fuel_solve_time_s: float = 0.0
    parallel_mode: str = "serial"
    mpi_backend: str = "serial"
    n_processes: int = 1
    threads_per_process: int = 1
    parallel_coupling_time_s: float = 0.0
    per_process: tuple[ProcessTimingRecord, ...] = ()
    status: str = "COMPLETED"
    extra_timings: Mapping[str, float] = field(default_factory=dict)

    @property
    def is_parallel(self) -> bool:
        return (
            self.n_processes > 1
            or self.threads_per_process > 1
            or self.parallel_mode not in ("serial", "")
        )

    def to_dict(self) -> dict[str, Any]:
        procs = [p.to_dict() for p in self.per_process]
        wall_vals = [p.wall_time_s for p in self.per_process] if self.per_process else [self.total_wall_time_s]
        max_w = max(wall_vals) if wall_vals else self.total_wall_time_s
        min_w = min(wall_vals) if wall_vals else self.total_wall_time_s
        mean_w = (sum(wall_vals) / len(wall_vals)) if wall_vals else self.total_wall_time_s
        imbalance_pct = ((max_w - mean_w) / mean_w * 100.0) if (mean_w > 1.0e-12 and len(wall_vals) > 1) else 0.0

        halo_max = max((p.halo_exchange_time_s for p in self.per_process), default=0.0)
        allred_max = max((p.allreduce_time_s for p in self.per_process), default=0.0)
        gb_max = max((p.gather_bcast_time_s for p in self.per_process), default=0.0)
        bar_max = max((p.barrier_time_s for p in self.per_process), default=0.0)
        p2p_max = max((p.p2p_time_s for p in self.per_process), default=0.0)

        out: dict[str, Any] = {
            "status": self.status,
            "total_wall_time_s": round(float(self.total_wall_time_s), 6),
            "iterative_solve_time_s": round(float(self.iterative_solve_time_s), 6),
            "fuel_solve_time_s": round(float(self.fuel_solve_time_s), 6),
            "parallel_mode": self.parallel_mode,
            "mpi_backend": self.mpi_backend,
            "n_processes": int(self.n_processes),
            "threads_per_process": int(self.threads_per_process),
            "total_workers": int(self.n_processes) * int(self.threads_per_process),
            "parallel_coupling_time_s": round(float(self.parallel_coupling_time_s), 6),
            "parallel_coupling_breakdown_s": {
                "halo_exchange_s": round(float(halo_max), 6),
                "allreduce_s": round(float(allred_max), 6),
                "gather_bcast_s": round(float(gb_max), 6),
                "barrier_s": round(float(bar_max), 6),
                "p2p_s": round(float(p2p_max), 6),
            },
            "per_process_wall_min_s": round(float(min_w), 6),
            "per_process_wall_mean_s": round(float(mean_w), 6),
            "per_process_wall_max_s": round(float(max_w), 6),
            "load_imbalance_pct": round(float(imbalance_pct), 4),
            "per_process": procs,
        }
        if self.extra_timings:
            out["extra_timings_s"] = {k: round(float(v), 6) for k, v in self.extra_timings.items()}
        return out


def _fmt_duration(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0.0:
        return "0.0000 s"
    if seconds >= 60.0:
        mins, rem = divmod(seconds, 60.0)
        hrs, mins = divmod(int(mins), 60)
        return f"{seconds:.4f} s ({hrs:02d}:{mins:02d}:{rem:06.3f})"
    return f"{seconds:.4f} s"


def format_execution_timing_summary(
    summary: ExecutionTimingSummary,
    *,
    width: int = 86,
) -> str:
    """Format the pure-ASCII execution timing & parallel performance footer block."""
    sep = "=" * width
    sub = "-" * width
    tot = max(float(summary.total_wall_time_s), 0.0)
    tot_safe = max(tot, 1.0e-12)
    iter_pct = (summary.iterative_solve_time_s / tot_safe) * 100.0 if tot > 0.0 else 0.0

    lines: list[str] = [
        sep,
        "  EXECUTION TIMING & PARALLEL PERFORMANCE SUMMARY",
        sub,
        f"  {'Run Status':<24}: {summary.status}",
        f"  {'Total Wall Clock Time':<24}: {_fmt_duration(tot)}",
        f"  {'Iterative Solver Time':<24}: {_fmt_duration(summary.iterative_solve_time_s)} ({iter_pct:.2f}% of wall time)",
    ]
    if summary.fuel_solve_time_s > 0.0:
        fuel_pct = (summary.fuel_solve_time_s / tot_safe) * 100.0 if tot > 0.0 else 0.0
        lines.append(
            f"  {'Fuel Conduction Time':<24}: {_fmt_duration(summary.fuel_solve_time_s)} ({fuel_pct:.2f}% of wall time)"
        )
    for k, v in summary.extra_timings.items():
        lines.append(f"  {str(k):<24}: {_fmt_duration(float(v))}")

    n_proc = max(int(summary.n_processes), 1)
    n_thr = max(int(summary.threads_per_process), 1)
    if summary.is_parallel:
        lines.extend(
            [
                sub,
                "  PARALLEL EXECUTION BREAKDOWN",
                f"  {'Parallel Mode':<24}: {summary.parallel_mode} (backend: {summary.mpi_backend})",
                f"  {'Processes (Ranks)':<24}: {n_proc}",
                f"  {'Threads per Process':<24}: {n_thr} (total workers: {n_proc * n_thr})",
            ]
        )
        coupl_s = max(float(summary.parallel_coupling_time_s), 0.0)
        coupl_pct = (coupl_s / tot_safe) * 100.0 if tot > 0.0 else 0.0
        if n_proc > 1:
            lines.append(
                f"  {'Parallel Coupling Time':<24}: {_fmt_duration(coupl_s)} ({coupl_pct:.2f}% of wall time, max across processes)"
            )
            if summary.per_process:
                halo_s = max(p.halo_exchange_time_s for p in summary.per_process)
                halo_n = sum(p.halo_exchange_calls for p in summary.per_process)
                allr_s = max(p.allreduce_time_s for p in summary.per_process)
                allr_n = sum(p.allreduce_calls for p in summary.per_process)
                gb_s = max(p.gather_bcast_time_s for p in summary.per_process)
                gb_n = sum(p.gather_bcast_calls for p in summary.per_process)
                bar_s = max(p.barrier_time_s for p in summary.per_process)
                bar_n = sum(p.barrier_calls for p in summary.per_process)
                p2p_s = max(p.p2p_time_s for p in summary.per_process)
                p2p_n = sum(p.p2p_calls for p in summary.per_process)
                lines.append(f"    - {'Halo Exchanges':<20}: {halo_s:.4f} s (max/proc; {halo_n} calls total)")
                lines.append(f"    - {'Allreduce / Sync':<20}: {allr_s:.4f} s (max/proc; {allr_n} calls total)")
                lines.append(f"    - {'Gather / Bcast':<20}: {gb_s:.4f} s (max/proc; {gb_n} calls total)")
                lines.append(f"    - {'Barriers':<20}: {bar_s:.4f} s (max/proc; {bar_n} calls total)")
                if p2p_n > 0 or p2p_s > 0.0:
                    lines.append(f"    - {'Point-to-Point':<20}: {p2p_s:.4f} s (max/proc; {p2p_n} calls total)")
        else:
            lines.append(
                f"  {'Parallel Coupling Time':<24}: {_fmt_duration(coupl_s)} (shared-memory; no inter-process MPI coupling)"
            )

        if summary.per_process:
            lines.append("  Per-Process Execution Time:")
            lines.append(
                f"    {'Process / Rank':<20}  {'Wall [s]':>10}  {'Iter. Solve [s]':>15}  {'Par. Coupl. [s]':>15}  {'Coupl. [%]':>10}"
            )
            for p in summary.per_process:
                p_pct = (p.parallel_coupling_time_s / max(p.wall_time_s, 1.0e-12)) * 100.0 if p.wall_time_s > 0.0 else 0.0
                lbl = f"Process {p.rank} (Rank {p.rank})"
                lines.append(
                    f"    {lbl:<20}  {p.wall_time_s:10.4f}  {p.iterative_solve_time_s:15.4f}  {p.parallel_coupling_time_s:15.4f}  {p_pct:9.2f}%"
                )
            if len(summary.per_process) > 1:
                w_vals = [p.wall_time_s for p in summary.per_process]
                w_min = min(w_vals)
                w_max = max(w_vals)
                w_mean = sum(w_vals) / len(w_vals)
                imb = ((w_max - w_mean) / w_mean * 100.0) if w_mean > 1.0e-12 else 0.0
                lines.append(
                    f"    {'Min / Mean / Max':<20}  {w_min:.4f} / {w_mean:.4f} / {w_max:.4f} s (load imbalance: {imb:.2f}%)"
                )
    else:
        lines.append(f"  {'Parallel Mode':<24}: serial (1 process x 1 thread)")

    lines.append(sep)
    return "\n".join(lines)

_PROXY_LOCK = threading.Lock()
_ACTIVE_COUNT = 0
_ORIG_STDOUT: TextIO | None = None
_ORIG_STDERR: TextIO | None = None
_ORIG_SHOWWARNING: Any = None
_THREAD_STATE = threading.local()


def _get_thread_stack() -> list[RunLogger]:
    stack: list[RunLogger] | None = getattr(_THREAD_STATE, "run_loggers", None)
    if stack is None:
        stack = []
        _THREAD_STATE.run_loggers = stack
    return stack


class _ThreadAwareTeeStream:
    """Routes writes from threads running a `RunLogger` to both stream and log file."""

    def __init__(self, target_stream: TextIO, *, is_stderr: bool) -> None:
        self._target = target_stream
        self._is_stderr = is_stderr

    def write(self, data: str) -> int:
        if not isinstance(data, str):
            data = str(data)
        stack = _get_thread_stack()
        echo_console = True
        for rl in stack:
            rl._write_from_stream(data, is_stderr=self._is_stderr)
            if not rl.echo_to_console:
                echo_console = False
        if echo_console:
            try:
                self._target.write(data)
            except UnicodeEncodeError:
                enc = getattr(self._target, "encoding", None) or "ascii"
                self._target.write(data.encode(enc, errors="replace").decode(enc, errors="replace"))
        return len(data)

    def flush(self) -> None:
        try:
            self._target.flush()
        except Exception:  # noqa: BLE001
            pass
        for rl in _get_thread_stack():
            rl.flush()

    def isatty(self) -> bool:
        return bool(getattr(self._target, "isatty", lambda: False)())

    @property
    def encoding(self) -> str:
        return str(getattr(self._target, "encoding", "utf-8"))

    def fileno(self) -> int:
        return int(self._target.fileno())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)


def _thread_aware_showwarning(
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    file: TextIO | None = None,
    line: str | None = None,
) -> None:
    formatted = warnings.formatwarning(message, category, filename, lineno, line)
    stack = _get_thread_stack()
    if stack and file is None:
        for rl in stack:
            rl._write_from_stream(formatted, is_stderr=True, level_override="warn")
        if all(rl.echo_to_console for rl in stack) and _ORIG_STDERR is not None:
            _ORIG_STDERR.write(formatted)
            _ORIG_STDERR.flush()
        return
    if _ORIG_SHOWWARNING is not None:
        _ORIG_SHOWWARNING(message, category, filename, lineno, file=file, line=line)


class _RunLoggingHandler(logging.Handler):
    """Forwards `logging` records emitted on the active thread into `RunLogger`."""

    def __init__(self, run_logger: RunLogger, thread_id: int) -> None:
        super().__init__()
        self._rl = run_logger
        self._thread_id = thread_id

    def emit(self, record: logging.LogRecord) -> None:
        if threading.get_ident() != self._thread_id:
            return
        try:
            msg = self.format(record)
            lvl = "err" if record.levelno >= logging.ERROR else (
                "warn" if record.levelno >= logging.WARNING else "info"
            )
            self._rl._write_from_stream(f"{msg}\n", is_stderr=(record.levelno >= logging.WARNING), level_override=lvl)
        except Exception:  # noqa: BLE001
            pass


class RunLogger:
    """Context manager capturing all run output, warnings, and tracebacks to `RUN_NAME_XXXX.log`."""

    def __init__(
        self,
        log_path: str | Path,
        *,
        command_line: str | None = None,
        run_name: str | None = None,
        run_number: str | None = None,
        mode: str | None = None,
        input_path: str | Path | None = None,
        resolved_input_path: str | Path | None = None,
        output_path: str | Path | None = None,
        working_directory: str | Path | None = None,
        presets_used: Sequence[str] | None = None,
        extra_metadata: Mapping[str, str] | None = None,
        echo_to_console: bool = True,
        echo_header: bool = False,
        echo_footer: bool = False,
        start_time: float | None = None,
        ui_callback: Callable[[str, str], None] | None = None,
        capture_streams: bool = True,
    ) -> None:
        self.log_path = Path(log_path).resolve()
        self.echo_to_console = bool(echo_to_console)
        self.echo_header = bool(echo_header)
        self.echo_footer = bool(echo_footer)
        self.ui_callback = ui_callback
        self.capture_streams = bool(capture_streams)
        self._start_time: float = float(start_time) if start_time is not None else time.perf_counter()
        self._execution_summary: ExecutionTimingSummary | None = None
        self._header_text = format_diagnostic_header(
            context="simulation_run",
            command_line=command_line,
            run_name=run_name,
            run_number=run_number,
            mode=mode,
            input_path=input_path,
            resolved_input_path=resolved_input_path,
            output_path=output_path,
            log_path=self.log_path,
            working_directory=working_directory,
            presets_used=presets_used,
            extra_metadata=extra_metadata,
        )
        self._fh: TextIO | None = None
        self._file_lock = threading.Lock()
        self._log_handler: _RunLoggingHandler | None = None
        self._ui_buf: str = ""
        self._installed_global = False

    def set_execution_summary(self, summary: ExecutionTimingSummary) -> None:
        """Attach timing & parallel execution statistics to be rendered at log close."""
        self._execution_summary = summary

    @property
    def header_text(self) -> str:
        return self._header_text

    def __enter__(self) -> RunLogger:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.log_path.open("w", encoding="utf-8", errors="replace")
        self._fh.write(self._header_text + "\n\n")
        self._fh.flush()

        if self.echo_header and self.echo_to_console:
            target = _ORIG_STDOUT if _ORIG_STDOUT is not None else sys.stdout
            try:
                target.write(self._header_text + "\n\n")
                target.flush()
            except Exception:  # noqa: BLE001
                pass

        if self.capture_streams:
            self._install_stream_proxies()
            _get_thread_stack().append(self)
            handler = _RunLoggingHandler(self, threading.get_ident())
            handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
            logging.getLogger("pysubchannel").addHandler(handler)
            self._log_handler = handler

        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if exc_type is not None:
                tb_text = "".join(traceback.format_exception(exc_type, exc, tb))
                self._write_raw(f"\n[UNCAUGHT EXCEPTION]\n{tb_text}\n")
                if self.ui_callback is not None:
                    self.ui_callback("err", f"Uncaught error: {exc}")

            elapsed_total = max(time.perf_counter() - self._start_time, 0.0)
            if self._execution_summary is not None:
                eff_wall = max(elapsed_total, float(self._execution_summary.total_wall_time_s))
                eff_status = (
                    "FAILED" if exc_type is not None else self._execution_summary.status
                )
                final_summary = ExecutionTimingSummary(
                    total_wall_time_s=eff_wall,
                    iterative_solve_time_s=self._execution_summary.iterative_solve_time_s,
                    fuel_solve_time_s=self._execution_summary.fuel_solve_time_s,
                    parallel_mode=self._execution_summary.parallel_mode,
                    mpi_backend=self._execution_summary.mpi_backend,
                    n_processes=self._execution_summary.n_processes,
                    threads_per_process=self._execution_summary.threads_per_process,
                    parallel_coupling_time_s=self._execution_summary.parallel_coupling_time_s,
                    per_process=self._execution_summary.per_process,
                    status=eff_status,
                    extra_timings=self._execution_summary.extra_timings,
                )
            else:
                final_summary = ExecutionTimingSummary(
                    total_wall_time_s=elapsed_total,
                    status="FAILED" if exc_type is not None else "COMPLETED",
                )
            footer_text = format_execution_timing_summary(final_summary)
            self._write_raw("\n" + footer_text + "\n")
            if self.echo_footer and self.echo_to_console:
                target = _ORIG_STDOUT if _ORIG_STDOUT is not None else sys.stdout
                try:
                    target.write("\n" + footer_text + "\n")
                    target.flush()
                except Exception:  # noqa: BLE001
                    pass
        finally:
            if self._log_handler is not None:
                logging.getLogger("pysubchannel").removeHandler(self._log_handler)
                self._log_handler = None
            if self.capture_streams:
                stack = _get_thread_stack()
                if self in stack:
                    stack.remove(self)
                self._uninstall_stream_proxies()
            self.close()

    def _install_stream_proxies(self) -> None:
        global _ACTIVE_COUNT, _ORIG_STDOUT, _ORIG_STDERR, _ORIG_SHOWWARNING
        with _PROXY_LOCK:
            if _ACTIVE_COUNT == 0:
                _ORIG_STDOUT = sys.stdout
                _ORIG_STDERR = sys.stderr
                _ORIG_SHOWWARNING = warnings.showwarning
                sys.stdout = _ThreadAwareTeeStream(_ORIG_STDOUT, is_stderr=False)  # type: ignore[assignment]
                sys.stderr = _ThreadAwareTeeStream(_ORIG_STDERR, is_stderr=True)  # type: ignore[assignment]
                warnings.showwarning = _thread_aware_showwarning
            _ACTIVE_COUNT += 1
            self._installed_global = True

    def _uninstall_stream_proxies(self) -> None:
        global _ACTIVE_COUNT, _ORIG_STDOUT, _ORIG_STDERR, _ORIG_SHOWWARNING
        if not self._installed_global:
            return
        with _PROXY_LOCK:
            _ACTIVE_COUNT = max(0, _ACTIVE_COUNT - 1)
            self._installed_global = False
            if _ACTIVE_COUNT == 0:
                if _ORIG_STDOUT is not None:
                    sys.stdout = _ORIG_STDOUT
                if _ORIG_STDERR is not None:
                    sys.stderr = _ORIG_STDERR
                if _ORIG_SHOWWARNING is not None:
                    warnings.showwarning = _ORIG_SHOWWARNING
                _ORIG_STDOUT = None
                _ORIG_STDERR = None
                _ORIG_SHOWWARNING = None

    def _write_raw(self, text: str) -> None:
        with self._file_lock:
            if self._fh is not None:
                self._fh.write(text)
                self._fh.flush()

    def _write_from_stream(
        self,
        text: str,
        *,
        is_stderr: bool = False,
        level_override: str | None = None,
    ) -> None:
        self._write_raw(text)
        if self.ui_callback is not None:
            level = level_override or ("err" if is_stderr else "info")
            self._ui_buf += text
            while "\n" in self._ui_buf:
                line, self._ui_buf = self._ui_buf.split("\n", 1)
                if line.strip():
                    self.ui_callback(level, line)

    def log_message(self, level: str, message: str) -> None:
        """Write an explicit timestamped message to the run log and optional UI callback."""
        lvl = level.strip().lower()
        tag = lvl.upper()
        self._write_raw(f"[{tag}] {message}\n")
        if self.ui_callback is not None:
            self.ui_callback(lvl, message)

    def flush(self) -> None:
        with self._file_lock:
            if self._fh is not None:
                self._fh.flush()

    def close(self) -> None:
        with self._file_lock:
            if self._ui_buf.strip() and self.ui_callback is not None:
                self.ui_callback("info", self._ui_buf.strip())
                self._ui_buf = ""
            if self._fh is not None:
                try:
                    self._fh.flush()
                    self._fh.close()
                finally:
                    self._fh = None
