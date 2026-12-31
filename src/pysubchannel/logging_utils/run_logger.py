"""Thread-safe per-run dual stdout/stderr/warnings/traceback logger (Ring 3).

Every PySubchannel simulation run writes a dedicated log file matching its run
identifier (`RUN_NAME_XXXX.log`) with the standardized diagnostic header at the
top and captures all console outputs, warnings, Python `logging` messages,
solver progress, and full exception tracebacks simultaneously to both the
screen/UI callback and the log file.
"""

from __future__ import annotations

import logging
import sys
import threading
import traceback
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from pysubchannel.logging_utils.header import format_diagnostic_header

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
        ui_callback: Callable[[str, str], None] | None = None,
        capture_streams: bool = True,
    ) -> None:
        self.log_path = Path(log_path).resolve()
        self.echo_to_console = bool(echo_to_console)
        self.echo_header = bool(echo_header)
        self.ui_callback = ui_callback
        self.capture_streams = bool(capture_streams)
        self._header_text = format_diagnostic_header(
            context="simulation_run",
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
