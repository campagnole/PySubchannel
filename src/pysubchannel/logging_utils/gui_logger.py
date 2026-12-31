"""Dedicated GUI session logger with rotation and standardized header (Ring 3).

Writes to `<workdir>/logs/pysubchannel_gui.log`, embedding the standardized
diagnostic header on startup and recording tab navigation, preset loads/saves,
cross-tab handoffs, validation errors, launched runs, and uncaught exceptions.
"""

from __future__ import annotations

import logging
import threading
import traceback
from collections.abc import Mapping
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from pysubchannel.logging_utils.header import format_diagnostic_header


class GUILogger:
    """Thread-safe rotating file logger for the PySubchannel Web GUI."""

    def __init__(
        self,
        log_path: str | Path,
        *,
        workdir: str | Path | None = None,
        max_bytes: int = 5 * 1024 * 1024,
        backup_count: int = 5,
    ) -> None:
        self.log_path = Path(log_path).resolve()
        self.workdir = Path(workdir).resolve() if workdir is not None else self.log_path.parent.parent
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

        logger_name = f"pysubchannel.gui.session.{id(self)}"
        self._logger = logging.getLogger(logger_name)
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False

        self._handler = RotatingFileHandler(
            str(self.log_path),
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        self._handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        )
        self._logger.addHandler(self._handler)
        self.log_startup()

    def log_startup(self, *, host: str | None = None, port: int | None = None) -> None:
        extra: dict[str, str] = {}
        if host is not None and port is not None:
            extra["GUI URL"] = f"http://{host}:{port}/"
        header = format_diagnostic_header(
            context="gui_session",
            working_directory=self.workdir,
            log_path=self.log_path,
            extra_metadata=extra,
        )
        with self._lock:
            self._logger.info("GUI session started\n%s", header)
            self._handler.flush()

    def log_navigation(self, from_tab: str, to_tab: str, *, context: str = "") -> None:
        detail = f" ({context})" if context else ""
        with self._lock:
            self._logger.info("NAVIGATION | %s -> %s%s", from_tab or "none", to_tab, detail)
            self._handler.flush()

    def log_handoff(self, source_tab: str, target_tab: str, summary: str) -> None:
        with self._lock:
            self._logger.info("HANDOFF | %s -> %s | %s", source_tab, target_tab, summary)
            self._handler.flush()

    def log_preset_event(
        self,
        action: str,
        category: str,
        preset_name: str,
        *,
        path: str | Path | None = None,
    ) -> None:
        path_part = f" | path={path}" if path else ""
        with self._lock:
            self._logger.info("PRESET | action=%s | category=%s | name=%s%s", action, category, preset_name, path_part)
            self._handler.flush()

    def log_validation_error(self, source: str, detail: str) -> None:
        with self._lock:
            self._logger.warning("VALIDATION_ERROR | source=%s | %s", source, detail)
            self._handler.flush()

    def log_run_launch(
        self,
        run_name: str,
        *,
        resolved_input_path: str | Path | None = None,
        log_path: str | Path | None = None,
        mode: str = "",
        command: str = "",
    ) -> None:
        with self._lock:
            self._logger.info(
                "RUN_LAUNCH | run=%s | mode=%s | input=%s | log=%s | cmd=%s",
                run_name,
                mode or "unknown",
                resolved_input_path or "—",
                log_path or "—",
                command or "gui_run",
            )
            self._handler.flush()

    def log_exception(self, context: str, exc: BaseException) -> None:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        with self._lock:
            self._logger.error("EXCEPTION | context=%s | %s\n%s", context, exc, tb)
            self._handler.flush()

    def log_client_event(
        self,
        event_type: str,
        message: str,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        evt = (event_type or "client").strip().upper()
        extra_str = f" | extra={dict(extra)}" if extra else ""
        with self._lock:
            if evt in ("ERROR", "UNCAUGHT_EXCEPTION", "EXCEPTION"):
                self._logger.error("CLIENT_%s | %s%s", evt, message, extra_str)
            elif evt in ("WARN", "WARNING", "VALIDATION_ERROR"):
                self._logger.warning("CLIENT_%s | %s%s", evt, message, extra_str)
            else:
                self._logger.info("CLIENT_%s | %s%s", evt, message, extra_str)
            self._handler.flush()

    def flush(self) -> None:
        with self._lock:
            self._handler.flush()

    def close(self) -> None:
        with self._lock:
            self._handler.flush()
            self._handler.close()
            self._logger.removeHandler(self._handler)
