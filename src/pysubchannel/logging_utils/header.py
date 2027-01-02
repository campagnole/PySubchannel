"""Standardized diagnostic program header generator for PySubchannel (Ring 3).

Produces a clean, pure-ASCII (cp1252-safe) diagnostic header block embedded at
the top of every per-run simulation log (`RUN_NAME_XXXX.log`) and GUI session
log (`logs/pysubchannel_gui.log`).
"""

from __future__ import annotations

import importlib.metadata
import os
import platform
import shlex
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from pysubchannel import __version__

_CORE_PACKAGES: tuple[tuple[str, str], ...] = (
    ("numpy", "numpy"),
    ("numba", "numba"),
    ("scipy", "scipy"),
    ("pyyaml", "PyYAML"),
    ("pydantic", "pydantic"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("CoolProp", "CoolProp"),
    ("pyamg", "pyamg"),
    ("pyvista", "pyvista"),
    ("h5py", "h5py"),
    ("openmc", "openmc"),
    ("pyprecice", "pyprecice"),
    ("fmpy", "fmpy"),
    ("pythonfmu", "pythonfmu"),
    ("mpi4py", "mpi4py"),
)


def format_command_line(argv: Sequence[str] | None = None) -> str:
    """Format an argv sequence (or `PYSUBCHANNEL_COMMAND_LINE` / `sys.argv`) safely."""
    if argv is None:
        env_cmd = os.environ.get("PYSUBCHANNEL_COMMAND_LINE", "").strip()
        if env_cmd:
            return env_cmd
        argv = sys.argv
    tokens = [str(tok) for tok in argv if str(tok) != ""]
    if not tokens:
        return "pysubchannel"
    try:
        return shlex.join(tokens)
    except Exception:  # noqa: BLE001
        return " ".join(tokens)


@dataclass(frozen=True)
class GitMetadata:
    """Best-effort Git repository metadata (gracefully absent outside a Git repo)."""

    available: bool
    branch: str = "not a git repository"
    commit: str = "unavailable"
    dirty: bool = False


@dataclass(frozen=True)
class DiagnosticHeaderInfo:
    """Structured environment and run metadata rendered into the diagnostic header."""

    program_name: str = "PySubchannel"
    version: str = __version__
    timestamp_iso: str = ""
    local_timezone: str = ""
    git: GitMetadata = field(default_factory=lambda: GitMetadata(available=False))
    os_platform: str = ""
    machine_arch: str = ""
    cpu_count: int = 1
    working_directory: str = ""
    python_version: str = ""
    python_executable: str = ""
    gui_framework: str = "PySubchannel Web GUI (Python stdlib http.server + HTML/JS)"
    package_versions: Mapping[str, str] = field(default_factory=dict)
    context: str = "simulation"
    command_line: str = ""
    run_name: str | None = None
    run_number: str | None = None
    mode: str | None = None
    input_path: str | None = None
    resolved_input_path: str | None = None
    output_path: str | None = None
    log_path: str | None = None
    presets_used: tuple[str, ...] = ()
    extra_metadata: Mapping[str, str] = field(default_factory=dict)


def _detect_git_metadata(cwd: Path | None = None) -> GitMetadata:
    search_dir = str(cwd) if cwd is not None else str(Path(__file__).resolve().parents[3])
    try:
        commit_proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=search_dir,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if commit_proc.returncode != 0 or not commit_proc.stdout.strip():
            return GitMetadata(available=False)
        branch_proc = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=search_dir,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        dirty_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=search_dir,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        return GitMetadata(
            available=True,
            branch=branch_proc.stdout.strip() or "HEAD",
            commit=commit_proc.stdout.strip(),
            dirty=bool(dirty_proc.stdout.strip()),
        )
    except Exception:  # noqa: BLE001
        return GitMetadata(available=False)


def _detect_package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for display_name, dist_name in _CORE_PACKAGES:
        try:
            versions[display_name] = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            versions[display_name] = "not installed"
        except Exception:  # noqa: BLE001
            versions[display_name] = "not installed"
    return versions


def collect_diagnostic_info(
    *,
    context: str = "simulation",
    command_line: str | None = None,
    run_name: str | None = None,
    run_number: str | None = None,
    mode: str | None = None,
    input_path: str | Path | None = None,
    resolved_input_path: str | Path | None = None,
    output_path: str | Path | None = None,
    log_path: str | Path | None = None,
    working_directory: str | Path | None = None,
    presets_used: Sequence[str] | None = None,
    extra_metadata: Mapping[str, str] | None = None,
) -> DiagnosticHeaderInfo:
    """Collect runtime, OS, Python, Git, and installed package versions."""
    now_local = datetime.now().astimezone()
    tz_label = now_local.tzname() or "local"
    wd = Path(working_directory).resolve() if working_directory is not None else Path.cwd().resolve()

    def _fmt_path(p: str | Path | None) -> str | None:
        if p is None or not str(p).strip():
            return None
        try:
            return str(Path(p).resolve())
        except OSError:
            return str(p)

    return DiagnosticHeaderInfo(
        program_name="PySubchannel",
        version=__version__,
        timestamp_iso=now_local.isoformat(timespec="seconds"),
        local_timezone=tz_label,
        git=_detect_git_metadata(wd),
        os_platform=platform.platform(),
        machine_arch=platform.machine() or platform.processor() or "unknown",
        cpu_count=os.cpu_count() or 1,
        working_directory=str(wd),
        python_version=platform.python_version(),
        python_executable=sys.executable,
        package_versions=_detect_package_versions(),
        context=context,
        command_line=(
            command_line.strip()
            if (command_line is not None and command_line.strip())
            else format_command_line()
        ),
        run_name=run_name,
        run_number=run_number,
        mode=mode,
        input_path=_fmt_path(input_path),
        resolved_input_path=_fmt_path(resolved_input_path),
        output_path=_fmt_path(output_path),
        log_path=_fmt_path(log_path),
        presets_used=tuple(presets_used or ()),
        extra_metadata=dict(extra_metadata or {}),
    )


def format_diagnostic_header(
    info: DiagnosticHeaderInfo | None = None,
    *,
    width: int = 86,
    context: str = "simulation",
    command_line: str | None = None,
    run_name: str | None = None,
    run_number: str | None = None,
    mode: str | None = None,
    input_path: str | Path | None = None,
    resolved_input_path: str | Path | None = None,
    output_path: str | Path | None = None,
    log_path: str | Path | None = None,
    working_directory: str | Path | None = None,
    presets_used: Sequence[str] | None = None,
    extra_metadata: Mapping[str, str] | None = None,
) -> str:
    """Format the standardized PySubchannel diagnostic header as pure ASCII text."""
    if info is None:
        info = collect_diagnostic_info(
            context=context,
            command_line=command_line,
            run_name=run_name,
            run_number=run_number,
            mode=mode,
            input_path=input_path,
            resolved_input_path=resolved_input_path,
            output_path=output_path,
            log_path=log_path,
            working_directory=working_directory,
            presets_used=presets_used,
            extra_metadata=extra_metadata,
        )

    sep = "=" * width
    sub = "-" * width
    git_str = (
        f"{info.git.branch} @ {info.git.commit}{'*' if info.git.dirty else ''}"
        if info.git.available
        else "not a git repository"
    )

    lines: list[str] = [
        sep,
        f"  {info.program_name} — Nuclear Subchannel Thermal-Hydraulics Platform",
        sub,
        f"  {'Program':<20}: {info.program_name} v{info.version}",
        f"  {'Git Revision':<20}: {git_str}",
        f"  {'Timestamp':<20}: {info.timestamp_iso} ({info.local_timezone})",
        f"  {'Context':<20}: {info.context}",
    ]
    if info.run_name:
        run_lbl = f"{info.run_name} (#{info.run_number})" if info.run_number else info.run_name
        lines.append(f"  {'Run Identifier':<20}: {run_lbl}")
    if info.mode:
        lines.append(f"  {'Execution Mode':<20}: {info.mode}")
    if info.command_line:
        lines.append(f"  {'Command Line':<20}: {info.command_line}")

    lines.extend(
        [
            sub,
            "  SYSTEM & PATHS",
            f"  {'Operating System':<20}: {info.os_platform}",
            f"  {'Architecture':<20}: {info.machine_arch} ({info.cpu_count} logical CPUs)",
            f"  {'Working Directory':<20}: {info.working_directory}",
        ]
    )
    if info.input_path:
        lines.append(f"  {'Source Input':<20}: {info.input_path}")
    if info.resolved_input_path:
        lines.append(f"  {'Resolved Input':<20}: {info.resolved_input_path}")
    if info.output_path:
        lines.append(f"  {'Output Directory':<20}: {info.output_path}")
    if info.log_path:
        lines.append(f"  {'Log File':<20}: {info.log_path}")
    if info.presets_used:
        lines.append(f"  {'Presets Merged':<20}: {', '.join(info.presets_used)}")
    for key, val in info.extra_metadata.items():
        lines.append(f"  {str(key):<20}: {val}")

    lines.extend(
        [
            sub,
            "  RUNTIME & LIBRARIES",
            f"  {'Python':<20}: {info.python_version} ({info.python_executable})",
            f"  {'GUI Framework':<20}: {info.gui_framework}",
        ]
    )

    pkg_items = list(info.package_versions.items())
    for idx in range(0, len(pkg_items), 2):
        left_k, left_v = pkg_items[idx]
        left_col = f"{left_k}: {left_v}"
        if idx + 1 < len(pkg_items):
            right_k, right_v = pkg_items[idx + 1]
            right_col = f"{right_k}: {right_v}"
            lines.append(f"  {left_col:<40}  {right_col}")
        else:
            lines.append(f"  {left_col}")

    lines.append(sep)
    return "\n".join(lines)
