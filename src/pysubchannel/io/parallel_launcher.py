"""OpenMPI / HPC launcher, WSL bridge, environment probe, and job-script generator (Ring 3).

Supports:
  - Native Linux/macOS OpenMPI (`mpirun` / `mpiexec`), SLURM (`srun`), and Windows WSL
    OpenMPI (`wsl -- mpirun ...`) with deterministic Windows-to-WSL path translation.
  - Hybrid MPI × OpenMP/Numba thread env forwarding (`OMP_NUM_THREADS`,
    `NUMBA_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`).
  - OpenMPI affinity & placement options (`--hostfile`, `--map-by`, `--bind-to`,
    `--oversubscribe`, `extra_args`).
  - SLURM, PBS/Torque, and standalone OpenMPI shell job-script generation.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from pysubchannel.backends.parallel import (
    MPIParallelConfig,
    ParallelConfig,
    detect_mpi_environment,
    has_native_mpi_runtime,
)


def win_to_wsl_path(path: str | Path) -> str:
    """Convert a Windows path (`D:\\foo\\bar`) into its WSL mount path (`/mnt/d/foo/bar`)."""
    raw = str(path).strip()
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", raw)
    if m:
        drive = m.group(1).lower()
        rest = m.group(2).replace("\\", "/")
        return f"/mnt/{drive}/{rest}"
    return raw.replace("\\", "/")


def _maybe_translate_wsl_arg(arg: str) -> str:
    if re.match(r"^[A-Za-z]:[\\/]", arg):
        return win_to_wsl_path(arg)
    return arg


def _probe_mpirun_flavor(exe: str, *, via_wsl: bool = False, wsl_distro: str | None = None) -> str:
    cmd = ["wsl", *(["-d", wsl_distro] if wsl_distro else []), "--", exe, "--version"] if via_wsl else [exe, "--version"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=4)
        out = f"{proc.stdout}\n{proc.stderr}".lower()
        if "open mpi" in out or "open-mpi" in out or "openmpi" in out:
            return "openmpi"
        if "hydra" in out or "mpich" in out:
            return "mpich"
        if "intel" in out:
            return "intelmpi"
        if "microsoft" in out:
            return "msmpi"
        return "unknown"
    except Exception:
        return "unknown"


def is_wsl_openmpi_available(wsl_distro: str | None = None) -> tuple[bool, str | None, str]:
    """Return `(available, mpirun_path_in_wsl, flavor)` for OpenMPI inside Windows WSL."""
    if not sys.platform.startswith("win") or shutil.which("wsl") is None:
        return False, None, "none"
    cmd = ["wsl"]
    if wsl_distro:
        cmd.extend(["-d", str(wsl_distro)])
    cmd.extend(["--", "which", "mpirun"])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        path_str = proc.stdout.strip()
        if proc.returncode == 0 and path_str:
            flavor = _probe_mpirun_flavor("mpirun", via_wsl=True, wsl_distro=wsl_distro)
            return True, path_str, flavor
    except Exception:
        pass
    return False, None, "none"


def detect_mpi_launchers(*, wsl_distro: str | None = None) -> dict[str, Any]:
    """Inspect available native and WSL MPI launchers on this host."""
    mpirun_path = shutil.which("mpirun")
    mpiexec_path = shutil.which("mpiexec")
    srun_path = shutil.which("srun")
    mpirun_flavor = _probe_mpirun_flavor(mpirun_path) if mpirun_path else "none"
    if mpirun_flavor == "none" and mpiexec_path:
        mpirun_flavor = _probe_mpirun_flavor(mpiexec_path)

    wsl_ok, wsl_mpirun, wsl_flavor = is_wsl_openmpi_available(wsl_distro)

    recommended = "none"
    if srun_path and ("SLURM_JOB_ID" in os.environ):
        recommended = "srun"
    elif mpirun_path:
        recommended = "mpirun"
    elif mpiexec_path:
        recommended = "mpiexec"
    elif wsl_ok:
        recommended = "wsl_mpirun"

    return {
        "platform": sys.platform,
        "mpirun": mpirun_path,
        "mpiexec": mpiexec_path,
        "srun": srun_path,
        "native_flavor": mpirun_flavor,
        "wsl_available": bool(sys.platform.startswith("win") and shutil.which("wsl") is not None),
        "wsl_openmpi_available": wsl_ok,
        "wsl_mpirun": wsl_mpirun,
        "wsl_flavor": wsl_flavor,
        "recommended_launcher": recommended,
    }


def get_parallel_environment_report(*, wsl_distro: str | None = None) -> dict[str, Any]:
    """Consolidated machine-readable report of local & distributed OpenMPI capabilities."""
    rt = detect_mpi_environment()
    launchers = detect_mpi_launchers(wsl_distro=wsl_distro)
    native_lib_ok = has_native_mpi_runtime()
    native_launcher_ok = bool(launchers["mpirun"] or launchers["mpiexec"] or launchers["srun"])
    native_ready = bool(rt.mpi4py_available and native_lib_ok and native_launcher_ok)
    wsl_ready = bool(launchers["wsl_openmpi_available"])

    install_hint = ""
    if not (native_ready or wsl_ready):
        if sys.platform.startswith("win"):
            if rt.mpi4py_available and not native_lib_ok:
                install_hint = (
                    "mpi4py is installed, but msmpi.dll/mpiexec.exe is missing. "
                    "Install Microsoft MPI (msmpisetup.exe) for native Windows MPI, "
                    "or install Ubuntu in WSL + OpenMPI for OpenMPI."
                )
            else:
                install_hint = (
                    "Install Microsoft MPI (msmpisetup.exe) + `pip install mpi4py` on Windows, "
                    "or install Ubuntu in WSL + OpenMPI (`sudo apt install openmpi-bin libopenmpi-dev`)."
                )
        else:
            install_hint = (
                "Install OpenMPI (`sudo apt install openmpi-bin libopenmpi-dev`) "
                "and `pip install pysubchannel[mpi]`."
            )

    return {
        "runtime": {
            **asdict(rt),
            "mpi_runtime_library_available": native_lib_ok,
        },
        "launchers": launchers,
        "ready_for_local_parallel": rt.numba_threads_max >= 1,
        "ready_for_distributed_mpi": bool(native_ready or wsl_ready),
        "install_hint": install_hint,
    }


def resolve_mpi_launcher(mpi_cfg: MPIParallelConfig) -> tuple[str, str]:
    """Resolve `(launcher_kind, executable)` from `mpi_cfg` and host environment."""
    kind = mpi_cfg.launcher.strip().lower()
    if mpi_cfg.executable:
        exe = str(mpi_cfg.executable)
        if kind == "auto":
            low = Path(exe).name.lower()
            if "srun" in low:
                return "srun", exe
            if "mpiexec" in low:
                return "mpiexec", exe
            return "mpirun", exe
        return kind, exe

    if kind == "wsl_mpirun":
        return "wsl_mpirun", "mpirun"
    if kind == "srun":
        return "srun", shutil.which("srun") or "srun"
    if kind == "mpiexec":
        return "mpiexec", shutil.which("mpiexec") or "mpiexec"
    if kind == "mpirun":
        return "mpirun", shutil.which("mpirun") or "mpirun"

    # kind == "auto"
    if "SLURM_JOB_ID" in os.environ and shutil.which("srun"):
        return "srun", shutil.which("srun") or "srun"
    mpirun_exe = shutil.which("mpirun")
    if mpirun_exe:
        return "mpirun", mpirun_exe
    mpiexec_exe = shutil.which("mpiexec")
    if mpiexec_exe:
        return "mpiexec", mpiexec_exe
    if sys.platform.startswith("win") and shutil.which("wsl"):
        return "wsl_mpirun", "mpirun"
    return "mpirun", "mpirun"


def build_mpi_command(
    target_cmd: Sequence[str],
    mpi_cfg: MPIParallelConfig,
    *,
    ranks: int | None = None,
    threads_per_rank: int | None = None,
    env_overrides: Mapping[str, str] | None = None,
    allow_run_as_root: bool = False,
) -> tuple[list[str], dict[str, str]]:
    """Construct the exact OpenMPI/MPI launcher command and environment dictionary."""
    n_ranks = max(int(ranks if ranks is not None else mpi_cfg.ranks), 1)
    launcher_kind, exe = resolve_mpi_launcher(mpi_cfg)
    via_wsl = launcher_kind == "wsl_mpirun"

    env = os.environ.copy()
    forwarded_env: dict[str, str] = {}
    if threads_per_rank is not None:
        t_str = str(max(int(threads_per_rank), 1))
        for k in (
            "OMP_NUM_THREADS",
            "NUMBA_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            env[k] = t_str
            forwarded_env[k] = t_str
    if env_overrides:
        for k, v in env_overrides.items():
            env[str(k)] = str(v)
            forwarded_env[str(k)] = str(v)

    cmd: list[str] = []
    if via_wsl:
        cmd.append("wsl")
        if mpi_cfg.wsl_distro:
            cmd.extend(["-d", str(mpi_cfg.wsl_distro)])
        cmd.append("--")

    if launcher_kind == "srun":
        cmd.extend([exe, "-n", str(n_ranks)])
        if threads_per_rank is not None:
            cmd.extend(["--cpus-per-task", str(max(int(threads_per_rank), 1))])
        if mpi_cfg.oversubscribe:
            cmd.append("--oversubscribe")
        if mpi_cfg.extra_args:
            cmd.extend(str(a) for a in mpi_cfg.extra_args)
    elif launcher_kind == "mpiexec" and sys.platform.startswith("win"):
        # Microsoft MPI (mpiexec.exe) on native Windows uses -n, -machinefile, and -env KEY VAL
        cmd.extend([exe, "-n", str(n_ranks)])
        if mpi_cfg.hostfile:
            cmd.extend(["-machinefile", str(mpi_cfg.hostfile)])
        for k, v in forwarded_env.items():
            cmd.extend(["-env", k, v])
        if mpi_cfg.extra_args:
            cmd.extend(str(a) for a in mpi_cfg.extra_args)
    else:
        cmd.extend([exe, "-np", str(n_ranks)])
        if allow_run_as_root:
            cmd.append("--allow-run-as-root")
        if mpi_cfg.hostfile:
            hf = win_to_wsl_path(mpi_cfg.hostfile) if via_wsl else str(mpi_cfg.hostfile)
            cmd.extend(["--hostfile", hf])
        if mpi_cfg.map_by:
            cmd.extend(["--map-by", str(mpi_cfg.map_by)])
        if mpi_cfg.bind_to:
            cmd.extend(["--bind-to", str(mpi_cfg.bind_to)])
        if mpi_cfg.oversubscribe:
            cmd.append("--oversubscribe")
        # Forward thread control env vars explicitly for OpenMPI remote nodes / WSL
        for k, v in forwarded_env.items():
            cmd.extend(["-x", f"{k}={v}"])
        if mpi_cfg.extra_args:
            cmd.extend(
                _maybe_translate_wsl_arg(str(a)) if via_wsl else str(a)
                for a in mpi_cfg.extra_args
            )

    if via_wsl:
        cmd.extend(_maybe_translate_wsl_arg(str(a)) for a in target_cmd)
    else:
        cmd.extend(str(a) for a in target_cmd)

    if "PYSUBCHANNEL_COMMAND_LINE" not in env:
        try:
            env["PYSUBCHANNEL_COMMAND_LINE"] = shlex.join(cmd)
        except Exception:  # noqa: BLE001
            env["PYSUBCHANNEL_COMMAND_LINE"] = " ".join(cmd)

    return cmd, env


def launch_mpi_subprocess(
    target_cmd: Sequence[str],
    mpi_cfg: MPIParallelConfig,
    *,
    ranks: int | None = None,
    threads_per_rank: int | None = None,
    cwd: Path | None = None,
    env_overrides: Mapping[str, str] | None = None,
    capture_output: bool = False,
    allow_run_as_root: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Execute `target_cmd` under the configured OpenMPI / SLURM / WSL launcher."""
    cmd, env = build_mpi_command(
        target_cmd,
        mpi_cfg,
        ranks=ranks,
        threads_per_rank=threads_per_rank,
        env_overrides=env_overrides,
        allow_run_as_root=allow_run_as_root,
    )
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        capture_output=capture_output,
        text=True,
    )


def generate_hpc_job_script(
    input_file: str | Path,
    *,
    scheduler: str = "slurm",
    nodes: int = 1,
    ntasks_per_node: int = 4,
    threads_per_task: int = 1,
    walltime: str = "01:00:00",
    partition_name: str | None = None,
    job_name: str | None = None,
    parallel_cfg: ParallelConfig | None = None,
    extra_cli_args: Sequence[str] = (),
    python_executable: str = "python",
) -> str:
    """Generate a ready-to-submit SLURM, PBS/Torque, or standalone OpenMPI job script."""
    sched = scheduler.strip().lower()
    if sched not in ("slurm", "pbs", "openmpi"):
        raise ValueError(f"Unsupported scheduler '{scheduler}'. Use 'slurm', 'pbs', or 'openmpi'.")
    n_nodes = max(int(nodes), 1)
    n_per_node = max(int(ntasks_per_node), 1)
    n_threads = max(int(threads_per_task), 1)
    total_ranks = n_nodes * n_per_node
    inp = Path(input_file)
    jname = job_name or f"pysubchannel_{inp.stem}"
    mpi_cfg = parallel_cfg.mpi if parallel_cfg is not None else MPIParallelConfig(ranks=total_ranks)

    lines: list[str] = ["#!/usr/bin/env bash"]
    if sched == "slurm":
        lines.extend(
            [
                f"#SBATCH --job-name={jname}",
                f"#SBATCH --nodes={n_nodes}",
                f"#SBATCH --ntasks-per-node={n_per_node}",
                f"#SBATCH --cpus-per-task={n_threads}",
                f"#SBATCH --time={walltime}",
                f"#SBATCH --output={jname}_%j.out",
                f"#SBATCH --error={jname}_%j.err",
            ]
        )
        if partition_name:
            lines.append(f"#SBATCH --partition={partition_name}")
    elif sched == "pbs":
        lines.extend(
            [
                f"#PBS -N {jname}",
                f"#PBS -l select={n_nodes}:ncpus={n_per_node * n_threads}:mpiprocs={n_per_node}:ompthreads={n_threads}",
                f"#PBS -l walltime={walltime}",
                "#PBS -j oe",
                f"#PBS -o {jname}.out",
            ]
        )
        if partition_name:
            lines.append(f"#PBS -q {partition_name}")

    lines.extend(
        [
            "set -euo pipefail",
            "",
            "# Hybrid OpenMPI x Numba/OpenMP thread control (prevents oversubscription)",
            f"export OMP_NUM_THREADS={n_threads}",
            f"export NUMBA_NUM_THREADS={n_threads}",
            f"export OPENBLAS_NUM_THREADS={n_threads}",
            f"export MKL_NUM_THREADS={n_threads}",
            "",
        ]
    )
    if sched == "pbs":
        lines.append('cd "${PBS_O_WORKDIR:-.}"')
        lines.append("")

    cli_parts = [
        python_executable,
        "-m",
        "pysubchannel.io.cli",
        "run",
        str(input_file),
        "--mpi",
        "--threads",
        str(n_threads),
    ]
    if mpi_cfg.partitioner != "auto":
        cli_parts.extend(["--partitioner", mpi_cfg.partitioner])
    if mpi_cfg.vtk_distributed:
        cli_parts.append("--vtk-distributed")
    cli_parts.extend(str(a) for a in extra_cli_args)

    if sched == "slurm" and mpi_cfg.launcher in ("auto", "srun"):
        run_tokens = [
            "srun",
            "-n",
            str(total_ranks),
            f"--cpus-per-task={n_threads}",
            *cli_parts,
        ]
    else:
        run_tokens = ["mpirun", "-np", str(total_ranks)]
        if mpi_cfg.hostfile:
            run_tokens.extend(["--hostfile", str(mpi_cfg.hostfile)])
        if mpi_cfg.map_by:
            run_tokens.extend(["--map-by", str(mpi_cfg.map_by)])
        if mpi_cfg.bind_to:
            run_tokens.extend(["--bind-to", str(mpi_cfg.bind_to)])
        if mpi_cfg.oversubscribe:
            run_tokens.append("--oversubscribe")
        for extra in mpi_cfg.extra_args:
            run_tokens.append(str(extra))
        run_tokens.extend(cli_parts)

    lines.append(" ".join(shlex.quote(t) for t in run_tokens))
    lines.append("")
    return "\n".join(lines)
