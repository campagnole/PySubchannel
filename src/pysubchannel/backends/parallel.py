"""Local shared-memory and distributed OpenMPI parallel runtime primitives (Ring 1).

Design invariants:
  - Strictly MIT/BSD-compatible and zero hard dependency on `mpi4py`.
  - `mpi4py` is imported exclusively *lazily* inside `MPI4PyCommunicator`.
  - Provides three interchangeable `ParallelCommunicator` implementations:
      1. `SerialCommunicator`: zero-overhead rank-0 / size-1 default.
      2. `MPI4PyCommunicator`: production OpenMPI / MPICH / SLURM backend via `mpi4py`.
      3. `InProcessMultiRankCommunicator`: deterministic threaded multi-rank communicator
         with identical collective + non-blocking halo + point-to-point semantics for
         cross-platform verification without requiring an external `mpirun` runtime.
"""

from __future__ import annotations

import ctypes.util
import importlib.util
import os
import shutil
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, TypeVar

import numpy as np
from numpy.typing import NDArray

T = TypeVar("T")

VALID_PARALLEL_MODES: frozenset[str] = frozenset({"auto", "serial", "local", "mpi", "hybrid"})
VALID_THREADING_LAYERS: frozenset[str] = frozenset({"default", "workqueue", "omp", "tbb"})
VALID_MPI_PARTITIONERS: frozenset[str] = frozenset(
    {"auto", "coarse_group", "graph_bfs", "contiguous", "metis"}
)
VALID_MPI_LAUNCHERS: frozenset[str] = frozenset(
    {"auto", "mpirun", "mpiexec", "srun", "wsl_mpirun"}
)

_BLAS_THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


class MPINotAvailableError(RuntimeError):
    """Raised when MPI execution is explicitly requested but `mpi4py` / OpenMPI is unavailable."""


@dataclass(frozen=True)
class MPIParallelConfig:
    """Distributed OpenMPI configuration block (Ring 1 SoA-free value object)."""

    enabled: bool = False
    ranks: int = 1
    partitioner: str = "auto"
    launcher: str = "auto"
    executable: str | None = None
    wsl_distro: str | None = None
    hostfile: str | None = None
    map_by: str | None = None
    bind_to: str | None = None
    oversubscribe: bool = False
    extra_args: tuple[str, ...] = ()
    auto_launch: bool = False
    vtk_distributed: bool = False
    openmc_mpi: bool = False
    openmc_ranks: int | None = None
    dakota_mpi: bool = False

    def __post_init__(self) -> None:
        if self.ranks < 1:
            raise ValueError(f"mpi.ranks must be >= 1, got {self.ranks}.")
        part = self.partitioner.strip().lower()
        if part not in VALID_MPI_PARTITIONERS:
            raise ValueError(
                f"Invalid mpi.partitioner: '{self.partitioner}'. "
                f"Expected one of {sorted(VALID_MPI_PARTITIONERS)}."
            )
        object.__setattr__(self, "partitioner", part)
        lnch = self.launcher.strip().lower()
        if lnch not in VALID_MPI_LAUNCHERS:
            raise ValueError(
                f"Invalid mpi.launcher: '{self.launcher}'. "
                f"Expected one of {sorted(VALID_MPI_LAUNCHERS)}."
            )
        object.__setattr__(self, "launcher", lnch)
        if self.openmc_ranks is not None and self.openmc_ranks < 1:
            raise ValueError(f"mpi.openmc_ranks must be >= 1, got {self.openmc_ranks}.")


@dataclass(frozen=True)
class ParallelConfig:
    """Unified local + distributed parallel configuration."""

    mode: str = "auto"
    threads: int | None = None
    threading_layer: str = "default"
    min_channels_parallel: int = 64
    min_rods_parallel: int = 64
    guard_blas_threads: bool = True
    mpi: MPIParallelConfig = field(default_factory=MPIParallelConfig)

    def __post_init__(self) -> None:
        m = self.mode.strip().lower()
        if m not in VALID_PARALLEL_MODES:
            raise ValueError(
                f"Invalid parallel.mode: '{self.mode}'. "
                f"Expected one of {sorted(VALID_PARALLEL_MODES)}."
            )
        object.__setattr__(self, "mode", m)

        tl = self.threading_layer.strip().lower()
        if tl not in VALID_THREADING_LAYERS:
            raise ValueError(
                f"Invalid parallel.threading_layer: '{self.threading_layer}'. "
                f"Expected one of {sorted(VALID_THREADING_LAYERS)}."
            )
        object.__setattr__(self, "threading_layer", tl)

        if self.threads is not None and self.threads < 1:
            raise ValueError(f"parallel.threads must be >= 1, got {self.threads}.")
        if self.min_channels_parallel < 1:
            raise ValueError(
                f"parallel.min_channels_parallel must be >= 1, got {self.min_channels_parallel}."
            )
        if self.min_rods_parallel < 1:
            raise ValueError(
                f"parallel.min_rods_parallel must be >= 1, got {self.min_rods_parallel}."
            )

    @property
    def wants_mpi(self) -> bool:
        return self.mode in ("mpi", "hybrid") or self.mpi.enabled or self.mpi.ranks > 1

    @property
    def wants_local_threads(self) -> bool:
        if self.mode == "serial":
            return False
        if self.mode == "mpi" and self.threads is None:
            return False
        if self.threads is not None and self.threads == 1:
            return False
        return True

    def effective_num_threads(
        self,
        *,
        active_mpi_ranks: int = 1,
        max_cpus: int | None = None,
    ) -> int:
        """Compute safe local Numba/OpenMP thread count per rank without oversubscription."""
        n_cpu = max(int(max_cpus if max_cpus is not None else (os.cpu_count() or 1)), 1)
        ranks = max(int(active_mpi_ranks), 1)
        if self.mode == "serial":
            return 1
        if self.mode == "mpi" and self.threads is None:
            return 1
        if self.threads is not None:
            requested = max(int(self.threads), 1)
            if self.mpi.oversubscribe:
                return min(requested, n_cpu)
            return min(requested, n_cpu)
        # Auto mode: divide available CPUs evenly across active ranks to prevent oversubscription
        return max(1, n_cpu // ranks)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["mpi"]["extra_args"] = list(self.mpi.extra_args)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> ParallelConfig:
        if not data:
            return cls()
        mpi_raw = data.get("mpi")
        mpi_cfg = MPIParallelConfig()
        if isinstance(mpi_raw, Mapping):
            extra_raw = mpi_raw.get("extra_args") or ()
            extra_tuple = tuple(str(x) for x in extra_raw) if not isinstance(extra_raw, str) else (extra_raw,)
            mpi_cfg = MPIParallelConfig(
                enabled=bool(mpi_raw.get("enabled", False)),
                ranks=int(mpi_raw.get("ranks", 1)),
                partitioner=str(mpi_raw.get("partitioner", "auto")),
                launcher=str(mpi_raw.get("launcher", "auto")),
                executable=None if mpi_raw.get("executable") is None else str(mpi_raw["executable"]),
                wsl_distro=None if mpi_raw.get("wsl_distro") is None else str(mpi_raw["wsl_distro"]),
                hostfile=None if mpi_raw.get("hostfile") is None else str(mpi_raw["hostfile"]),
                map_by=None if mpi_raw.get("map_by") is None else str(mpi_raw["map_by"]),
                bind_to=None if mpi_raw.get("bind_to") is None else str(mpi_raw["bind_to"]),
                oversubscribe=bool(mpi_raw.get("oversubscribe", False)),
                extra_args=extra_tuple,
                auto_launch=bool(mpi_raw.get("auto_launch", False)),
                vtk_distributed=bool(mpi_raw.get("vtk_distributed", False)),
                openmc_mpi=bool(mpi_raw.get("openmc_mpi", False)),
                openmc_ranks=(
                    None if mpi_raw.get("openmc_ranks") is None else int(mpi_raw["openmc_ranks"])
                ),
                dakota_mpi=bool(mpi_raw.get("dakota_mpi", False)),
            )
        return cls(
            mode=str(data.get("mode", "auto")),
            threads=None if data.get("threads") is None else int(data["threads"]),
            threading_layer=str(data.get("threading_layer", "default")),
            min_channels_parallel=int(data.get("min_channels_parallel", 64)),
            min_rods_parallel=int(data.get("min_rods_parallel", 64)),
            guard_blas_threads=bool(data.get("guard_blas_threads", True)),
            mpi=mpi_cfg,
        )


@dataclass(frozen=True)
class MPIRuntimeInfo:
    """Snapshot of the local CPU, Numba, and MPI runtime environment (zero mpi4py import)."""

    cpu_count: int
    numba_threads_current: int
    numba_threads_max: int
    numba_threading_layer: str
    mpi4py_available: bool
    pymetis_available: bool
    in_mpi_environment: bool
    env_mpi_rank: int
    env_mpi_size: int
    env_mpi_vendor: str


def is_mpi4py_available() -> bool:
    """Return True if `mpi4py` is installed in the active Python environment."""
    return importlib.util.find_spec("mpi4py") is not None


def has_native_mpi_runtime() -> bool:
    """Return True if a native MPI C runtime library appears available (without calling MPI_Init).

    On Windows, `pip install mpi4py` installs Python bindings only; running MPI natively
    also requires Microsoft MPI (`msmpi.dll` / `mpiexec.exe`) or Intel MPI (`impi.dll`).
    """
    if sys.platform.startswith("win"):
        for lib_name in ("msmpi", "impi"):
            if ctypes.util.find_library(lib_name) is not None:
                return True
        # Check standard MS-MPI / Intel MPI install locations
        for env_var in ("MSMPI_BIN", "I_MPI_ROOT"):
            val = os.environ.get(env_var)
            if val and os.path.isdir(val):
                return True
        sys_root = os.environ.get("SystemRoot", r"C:\Windows")
        if os.path.isfile(os.path.join(sys_root, "System32", "msmpi.dll")):
            return True
        return False
    # POSIX (Linux / macOS / WSL): check shared MPI library or launcher on PATH
    for lib_name in ("mpi", "mpich", "open-rte"):
        if ctypes.util.find_library(lib_name) is not None:
            return True
    return any(shutil.which(exe) is not None for exe in ("mpirun", "mpiexec", "srun"))


def is_pymetis_available() -> bool:
    """Return True if optional `pymetis` is importable."""
    return importlib.util.find_spec("pymetis") is not None


def detect_mpi_environment() -> MPIRuntimeInfo:
    """Inspect active CPU, Numba, and MPI environment variables without initializing MPI."""
    import numba

    n_cpu = max(int(os.cpu_count() or 1), 1)
    try:
        cur_threads = int(numba.get_num_threads())
    except Exception:
        cur_threads = 1
    try:
        max_threads = int(getattr(numba.config, "NUMBA_NUM_THREADS", n_cpu))
    except Exception:
        max_threads = n_cpu
    layer = str(getattr(numba.config, "THREADING_LAYER", "default"))

    env = os.environ
    vendor = "none"
    rank = 0
    size = 1

    def _int_env(name: str, default: int) -> int:
        raw = env.get(name)
        if raw is None:
            return default
        try:
            return int(raw)
        except ValueError:
            return default

    if "OMPI_COMM_WORLD_SIZE" in env:
        vendor = "openmpi"
        size = max(_int_env("OMPI_COMM_WORLD_SIZE", 1), 1)
        rank = max(_int_env("OMPI_COMM_WORLD_RANK", 0), 0)
    elif "PMI_SIZE" in env:
        vendor = "pmi"
        size = max(_int_env("PMI_SIZE", 1), 1)
        rank = max(_int_env("PMI_RANK", 0), 0)
    elif "MV2_COMM_WORLD_SIZE" in env:
        vendor = "mvapich2"
        size = max(_int_env("MV2_COMM_WORLD_SIZE", 1), 1)
        rank = max(_int_env("MV2_COMM_WORLD_RANK", 0), 0)
    elif "SLURM_NTASKS" in env and _int_env("SLURM_NTASKS", 1) > 1:
        vendor = "slurm"
        size = max(_int_env("SLURM_NTASKS", 1), 1)
        rank = max(_int_env("SLURM_PROCID", 0), 0)
    elif "PMIX_RANK" in env:
        vendor = "pmix"
        rank = max(_int_env("PMIX_RANK", 0), 0)
        size = max(_int_env("SLURM_NTASKS", 1), 1)

    in_mpi = vendor != "none" and (size > 1 or "OMPI_COMM_WORLD_RANK" in env or "PMI_RANK" in env)

    return MPIRuntimeInfo(
        cpu_count=n_cpu,
        numba_threads_current=cur_threads,
        numba_threads_max=max_threads,
        numba_threading_layer=layer,
        mpi4py_available=is_mpi4py_available(),
        pymetis_available=is_pymetis_available(),
        in_mpi_environment=in_mpi,
        env_mpi_rank=rank,
        env_mpi_size=size,
        env_mpi_vendor=vendor,
    )


def get_numba_max_threads() -> int:
    """Return the upper bound accepted by `numba.set_num_threads` in this process."""
    import numba

    try:
        return max(int(getattr(numba.config, "NUMBA_NUM_THREADS", os.cpu_count() or 1)), 1)
    except Exception:
        return max(int(os.cpu_count() or 1), 1)


@contextmanager
def local_thread_context(
    threads: int | None,
    *,
    threading_layer: str = "default",
    guard_blas: bool = True,
) -> Iterator[int]:
    """Temporarily configure Numba thread count and BLAS/OpenMP oversubscription guards.

    Always restores the previous Numba thread count and environment variables on exit.
    Yields the effective Numba thread count active inside the block.
    """
    import numba

    prev_threads = int(numba.get_num_threads())
    prev_layer = str(getattr(numba.config, "THREADING_LAYER", "default"))
    max_allowed = get_numba_max_threads()

    if threads is None:
        eff_threads = prev_threads
    else:
        eff_threads = max(1, min(int(threads), max_allowed))

    saved_env: dict[str, str | None] = {}
    if guard_blas and threads is not None:
        for var in _BLAS_THREAD_ENV_VARS:
            saved_env[var] = os.environ.get(var)
            os.environ[var] = str(eff_threads)

    layer_norm = threading_layer.strip().lower()
    if layer_norm in VALID_THREADING_LAYERS and layer_norm != prev_layer:
        try:
            numba.config.THREADING_LAYER = layer_norm  # type: ignore[attr-defined]
        except Exception:
            pass

    changed_numba = False
    if eff_threads != prev_threads:
        try:
            numba.set_num_threads(eff_threads)
            changed_numba = True
        except Exception:
            eff_threads = prev_threads

    try:
        yield eff_threads
    finally:
        if changed_numba:
            try:
                numba.set_num_threads(prev_threads)
            except Exception:
                pass
        if layer_norm != prev_layer:
            try:
                numba.config.THREADING_LAYER = prev_layer  # type: ignore[attr-defined]
            except Exception:
                pass
        for var, old_val in saved_env.items():
            if old_val is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = old_val


# ==================== COMMUNICATOR PROTOCOL & IMPLEMENTATIONS ====================


@dataclass(frozen=True)
class ParallelCommStats:
    """Accumulated wall-clock timing [s] and call counts for parallel coupling / MPI calls."""

    halo_exchange_s: float = 0.0
    allreduce_s: float = 0.0
    gather_bcast_s: float = 0.0
    barrier_s: float = 0.0
    p2p_s: float = 0.0
    halo_exchange_calls: int = 0
    allreduce_calls: int = 0
    gather_bcast_calls: int = 0
    barrier_calls: int = 0
    p2p_calls: int = 0

    @property
    def total_comm_s(self) -> float:
        return (
            self.halo_exchange_s
            + self.allreduce_s
            + self.gather_bcast_s
            + self.barrier_s
            + self.p2p_s
        )

    @property
    def total_calls(self) -> int:
        return (
            self.halo_exchange_calls
            + self.allreduce_calls
            + self.gather_bcast_calls
            + self.barrier_calls
            + self.p2p_calls
        )

    def delta(self, start: ParallelCommStats) -> ParallelCommStats:
        return ParallelCommStats(
            halo_exchange_s=max(0.0, self.halo_exchange_s - start.halo_exchange_s),
            allreduce_s=max(0.0, self.allreduce_s - start.allreduce_s),
            gather_bcast_s=max(0.0, self.gather_bcast_s - start.gather_bcast_s),
            barrier_s=max(0.0, self.barrier_s - start.barrier_s),
            p2p_s=max(0.0, self.p2p_s - start.p2p_s),
            halo_exchange_calls=max(0, self.halo_exchange_calls - start.halo_exchange_calls),
            allreduce_calls=max(0, self.allreduce_calls - start.allreduce_calls),
            gather_bcast_calls=max(0, self.gather_bcast_calls - start.gather_bcast_calls),
            barrier_calls=max(0, self.barrier_calls - start.barrier_calls),
            p2p_calls=max(0, self.p2p_calls - start.p2p_calls),
        )

    def to_dict(self) -> dict[str, float | int]:
        return {
            "total_comm_s": float(self.total_comm_s),
            "halo_exchange_s": float(self.halo_exchange_s),
            "allreduce_s": float(self.allreduce_s),
            "gather_bcast_s": float(self.gather_bcast_s),
            "barrier_s": float(self.barrier_s),
            "p2p_s": float(self.p2p_s),
            "total_calls": int(self.total_calls),
            "halo_exchange_calls": int(self.halo_exchange_calls),
            "allreduce_calls": int(self.allreduce_calls),
            "gather_bcast_calls": int(self.gather_bcast_calls),
            "barrier_calls": int(self.barrier_calls),
            "p2p_calls": int(self.p2p_calls),
        }


class _CommTimingMixin:
    """Internal per-rank accumulator for parallel coupling / MPI communication timing."""

    def _init_comm_timing(self) -> None:
        self._t_halo_s: float = 0.0
        self._t_allreduce_s: float = 0.0
        self._t_gather_bcast_s: float = 0.0
        self._t_barrier_s: float = 0.0
        self._t_p2p_s: float = 0.0
        self._n_halo: int = 0
        self._n_allreduce: int = 0
        self._n_gather_bcast: int = 0
        self._n_barrier: int = 0
        self._n_p2p: int = 0

    def reset_comm_stats(self) -> None:
        self._init_comm_timing()

    def comm_stats(self) -> ParallelCommStats:
        return ParallelCommStats(
            halo_exchange_s=self._t_halo_s,
            allreduce_s=self._t_allreduce_s,
            gather_bcast_s=self._t_gather_bcast_s,
            barrier_s=self._t_barrier_s,
            p2p_s=self._t_p2p_s,
            halo_exchange_calls=self._n_halo,
            allreduce_calls=self._n_allreduce,
            gather_bcast_calls=self._n_gather_bcast,
            barrier_calls=self._n_barrier,
            p2p_calls=self._n_p2p,
        )


def get_comm_stats(comm: Any) -> ParallelCommStats:
    """Return accumulated `ParallelCommStats` for `comm` (safe fallback to zeros)."""
    fn = getattr(comm, "comm_stats", None)
    if callable(fn):
        res = fn()
        if isinstance(res, ParallelCommStats):
            return res
    return ParallelCommStats()


class ParallelCommunicator(Protocol):
    """Minimal collective + non-blocking halo + point-to-point MPI abstraction."""

    @property
    def rank(self) -> int: ...

    @property
    def size(self) -> int: ...

    @property
    def is_root(self) -> bool: ...

    @property
    def backend_name(self) -> str: ...

    def barrier(self) -> None: ...

    def allreduce_sum_float(self, value: float) -> float: ...

    def allreduce_max_float(self, value: float) -> float: ...

    def allreduce_min_float(self, value: float) -> float: ...

    def allreduce_and_bool(self, value: bool) -> bool: ...

    def allreduce_or_bool(self, value: bool) -> bool: ...

    def allreduce_sum_array(self, arr: NDArray[np.float64]) -> NDArray[np.float64]: ...

    def allreduce_max_array(self, arr: NDArray[np.float64]) -> NDArray[np.float64]: ...

    def bcast(self, obj: Any, root: int = 0) -> Any: ...

    def gather(self, obj: Any, root: int = 0) -> list[Any] | None: ...

    def allgather(self, obj: Any) -> list[Any]: ...

    def send_obj(self, obj: Any, dest: int, tag: int = 0) -> None: ...

    def recv_obj(self, source: int = -1, tag: int = -1) -> tuple[Any, int, int]: ...

    def exchange_halos_f64(
        self,
        send_buffers: Mapping[int, NDArray[np.float64]],
        recv_shapes: Mapping[int, tuple[int, ...]],
        tag: int = 0,
    ) -> dict[int, NDArray[np.float64]]: ...


class SerialCommunicator(_CommTimingMixin):
    """Zero-overhead communicator for single-rank execution."""

    def __init__(self) -> None:
        self._init_comm_timing()

    @property
    def rank(self) -> int:
        return 0

    @property
    def size(self) -> int:
        return 1

    @property
    def is_root(self) -> bool:
        return True

    @property
    def backend_name(self) -> str:
        return "serial"

    def barrier(self) -> None:
        return None

    def allreduce_sum_float(self, value: float) -> float:
        return float(value)

    def allreduce_max_float(self, value: float) -> float:
        return float(value)

    def allreduce_min_float(self, value: float) -> float:
        return float(value)

    def allreduce_and_bool(self, value: bool) -> bool:
        return bool(value)

    def allreduce_or_bool(self, value: bool) -> bool:
        return bool(value)

    def allreduce_sum_array(self, arr: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.ascontiguousarray(arr, dtype=np.float64).copy()

    def allreduce_max_array(self, arr: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.ascontiguousarray(arr, dtype=np.float64).copy()

    def bcast(self, obj: Any, root: int = 0) -> Any:
        return obj

    def gather(self, obj: Any, root: int = 0) -> list[Any] | None:
        return [obj]

    def allgather(self, obj: Any) -> list[Any]:
        return [obj]

    def send_obj(self, obj: Any, dest: int, tag: int = 0) -> None:
        raise RuntimeError("SerialCommunicator does not support point-to-point send_obj.")

    def recv_obj(self, source: int = -1, tag: int = -1) -> tuple[Any, int, int]:
        raise RuntimeError("SerialCommunicator does not support point-to-point recv_obj.")

    def exchange_halos_f64(
        self,
        send_buffers: Mapping[int, NDArray[np.float64]],
        recv_shapes: Mapping[int, tuple[int, ...]],
        tag: int = 0,
    ) -> dict[int, NDArray[np.float64]]:
        return {}


class MPI4PyCommunicator(_CommTimingMixin):
    """OpenMPI / MPICH distributed communicator backed by strictly lazy `mpi4py`."""

    def __init__(self, comm: Any | None = None) -> None:
        self._init_comm_timing()
        try:
            from mpi4py import MPI  # noqa: PLC0415
        except ImportError as exc:
            raise MPINotAvailableError(
                "mpi4py is not installed. Install it with `pip install pysubchannel[mpi]` "
                "(requires Microsoft MPI on native Windows, or OpenMPI on Linux / WSL)."
            ) from exc
        except (RuntimeError, OSError) as exc:
            if sys.platform.startswith("win"):
                raise MPINotAvailableError(
                    "mpi4py is installed, but no native Windows MPI runtime DLL (msmpi.dll or impi.dll) "
                    "was found on this system. To run distributed MPI on Windows, either:\n"
                    "  1) Install Microsoft MPI (msmpisetup.exe — provides msmpi.dll and mpiexec.exe) "
                    "from Microsoft Download Center, OR\n"
                    "  2) Install a Linux distro in WSL (e.g., `wsl --install -d Ubuntu`) with OpenMPI "
                    "(`sudo apt install openmpi-bin libopenmpi-dev` and `pip install -e .[mpi]`) and "
                    "use launcher `wsl_mpirun`.\n"
                    "Note: Local multi-thread parallelism (`parallel.mode: local`) works immediately on "
                    "Windows without any MPI installation.\n"
                    f"Original loader error: {exc}"
                ) from exc
            raise MPINotAvailableError(
                "mpi4py is installed, but the native MPI shared library (libmpi) could not be loaded. "
                "Install OpenMPI (`sudo apt install openmpi-bin libopenmpi-dev` or `brew install open-mpi`) "
                f"and ensure its library directory is on your loader path. Original error: {exc}"
            ) from exc
        self._mpi = MPI
        self._comm = MPI.COMM_WORLD if comm is None else comm
        self._rank = int(self._comm.Get_rank())
        self._size = int(self._comm.Get_size())

    @property
    def raw_comm(self) -> Any:
        return self._comm

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def size(self) -> int:
        return self._size

    @property
    def is_root(self) -> bool:
        return self._rank == 0

    @property
    def backend_name(self) -> str:
        return "mpi4py"

    def barrier(self) -> None:
        t0 = time.perf_counter()
        self._comm.Barrier()
        self._t_barrier_s += time.perf_counter() - t0
        self._n_barrier += 1

    def allreduce_sum_float(self, value: float) -> float:
        t0 = time.perf_counter()
        send_buf = np.array([float(value)], dtype=np.float64)
        recv_buf = np.empty(1, dtype=np.float64)
        self._comm.Allreduce(send_buf, recv_buf, op=self._mpi.SUM)
        self._t_allreduce_s += time.perf_counter() - t0
        self._n_allreduce += 1
        return float(recv_buf[0])

    def allreduce_max_float(self, value: float) -> float:
        t0 = time.perf_counter()
        send_buf = np.array([float(value)], dtype=np.float64)
        recv_buf = np.empty(1, dtype=np.float64)
        self._comm.Allreduce(send_buf, recv_buf, op=self._mpi.MAX)
        self._t_allreduce_s += time.perf_counter() - t0
        self._n_allreduce += 1
        return float(recv_buf[0])

    def allreduce_min_float(self, value: float) -> float:
        t0 = time.perf_counter()
        send_buf = np.array([float(value)], dtype=np.float64)
        recv_buf = np.empty(1, dtype=np.float64)
        self._comm.Allreduce(send_buf, recv_buf, op=self._mpi.MIN)
        self._t_allreduce_s += time.perf_counter() - t0
        self._n_allreduce += 1
        return float(recv_buf[0])

    def allreduce_and_bool(self, value: bool) -> bool:
        t0 = time.perf_counter()
        send_buf = np.array([1 if value else 0], dtype=np.int32)
        recv_buf = np.empty(1, dtype=np.int32)
        self._comm.Allreduce(send_buf, recv_buf, op=self._mpi.MIN)
        self._t_allreduce_s += time.perf_counter() - t0
        self._n_allreduce += 1
        return bool(recv_buf[0] != 0)

    def allreduce_or_bool(self, value: bool) -> bool:
        t0 = time.perf_counter()
        send_buf = np.array([1 if value else 0], dtype=np.int32)
        recv_buf = np.empty(1, dtype=np.int32)
        self._comm.Allreduce(send_buf, recv_buf, op=self._mpi.MAX)
        self._t_allreduce_s += time.perf_counter() - t0
        self._n_allreduce += 1
        return bool(recv_buf[0] != 0)

    def allreduce_sum_array(self, arr: NDArray[np.float64]) -> NDArray[np.float64]:
        t0 = time.perf_counter()
        send_buf = np.ascontiguousarray(arr, dtype=np.float64)
        recv_buf = np.empty_like(send_buf)
        self._comm.Allreduce(send_buf, recv_buf, op=self._mpi.SUM)
        self._t_allreduce_s += time.perf_counter() - t0
        self._n_allreduce += 1
        return recv_buf

    def allreduce_max_array(self, arr: NDArray[np.float64]) -> NDArray[np.float64]:
        t0 = time.perf_counter()
        send_buf = np.ascontiguousarray(arr, dtype=np.float64)
        recv_buf = np.empty_like(send_buf)
        self._comm.Allreduce(send_buf, recv_buf, op=self._mpi.MAX)
        self._t_allreduce_s += time.perf_counter() - t0
        self._n_allreduce += 1
        return recv_buf

    def bcast(self, obj: Any, root: int = 0) -> Any:
        t0 = time.perf_counter()
        out = self._comm.bcast(obj, root=int(root))
        self._t_gather_bcast_s += time.perf_counter() - t0
        self._n_gather_bcast += 1
        return out

    def gather(self, obj: Any, root: int = 0) -> list[Any] | None:
        t0 = time.perf_counter()
        res = self._comm.gather(obj, root=int(root))
        self._t_gather_bcast_s += time.perf_counter() - t0
        self._n_gather_bcast += 1
        return None if res is None else list(res)

    def allgather(self, obj: Any) -> list[Any]:
        t0 = time.perf_counter()
        res = list(self._comm.allgather(obj))
        self._t_gather_bcast_s += time.perf_counter() - t0
        self._n_gather_bcast += 1
        return res

    def send_obj(self, obj: Any, dest: int, tag: int = 0) -> None:
        t0 = time.perf_counter()
        self._comm.send(obj, dest=int(dest), tag=int(tag))
        self._t_p2p_s += time.perf_counter() - t0
        self._n_p2p += 1

    def recv_obj(self, source: int = -1, tag: int = -1) -> tuple[Any, int, int]:
        t0 = time.perf_counter()
        src = self._mpi.ANY_SOURCE if source < 0 else int(source)
        tg = self._mpi.ANY_TAG if tag < 0 else int(tag)
        status = self._mpi.Status()
        payload = self._comm.recv(source=src, tag=tg, status=status)
        self._t_p2p_s += time.perf_counter() - t0
        self._n_p2p += 1
        return payload, int(status.Get_source()), int(status.Get_tag())

    def exchange_halos_f64(
        self,
        send_buffers: Mapping[int, NDArray[np.float64]],
        recv_shapes: Mapping[int, tuple[int, ...]],
        tag: int = 0,
    ) -> dict[int, NDArray[np.float64]]:
        t0 = time.perf_counter()
        requests: list[Any] = []
        recv_buffers: dict[int, NDArray[np.float64]] = {}
        keepalive_sends: list[NDArray[np.float64]] = []

        for peer, shape in recv_shapes.items():
            rbuf = np.empty(shape, dtype=np.float64)
            recv_buffers[int(peer)] = rbuf
            requests.append(self._comm.Irecv(rbuf, source=int(peer), tag=int(tag)))

        for peer, sbuf in send_buffers.items():
            contig = np.ascontiguousarray(sbuf, dtype=np.float64)
            keepalive_sends.append(contig)
            requests.append(self._comm.Isend(contig, dest=int(peer), tag=int(tag)))

        if requests:
            self._mpi.Request.Waitall(requests)
        self._t_halo_s += time.perf_counter() - t0
        self._n_halo += 1
        return recv_buffers


class _InProcessMPIBus:
    """Thread-safe shared fabric for `InProcessMultiRankCommunicator`."""

    def __init__(self, size: int) -> None:
        if size < 1:
            raise ValueError(f"size must be >= 1, got {size}.")
        self.size = int(size)
        self.barrier = threading.Barrier(self.size)
        self.coll_slots: list[Any] = [None] * self.size
        self.halo_cond = threading.Condition()
        # (dst, src, tag) -> deque of copies
        self.halo_mailboxes: dict[tuple[int, int, int], deque[NDArray[np.float64]]] = {}
        self.p2p_cond = threading.Condition()
        # dst -> deque of (src, tag, obj)
        self.p2p_queues: dict[int, deque[tuple[int, int, Any]]] = {r: deque() for r in range(self.size)}

    def abort(self) -> None:
        self.barrier.abort()
        with self.halo_cond:
            self.halo_cond.notify_all()
        with self.p2p_cond:
            self.p2p_cond.notify_all()


class InProcessMultiRankCommunicator(_CommTimingMixin):
    """Deterministic multi-rank in-process communicator with true MPI collective & halo semantics.

    Designed for unit, conservation, symmetry, and distributed algorithm verification on
    any platform (including Windows without native OpenMPI).
    """

    def __init__(self, rank: int, bus: _InProcessMPIBus) -> None:
        self._init_comm_timing()
        self._rank = int(rank)
        self._bus = bus

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def size(self) -> int:
        return self._bus.size

    @property
    def is_root(self) -> bool:
        return self._rank == 0

    @property
    def backend_name(self) -> str:
        return "inprocess_mpi"

    def barrier(self) -> None:
        t0 = time.perf_counter()
        self._bus.barrier.wait()
        self._t_barrier_s += time.perf_counter() - t0
        self._n_barrier += 1

    def _collective_exchange(self, local_val: Any) -> list[Any]:
        self._bus.coll_slots[self._rank] = local_val
        self._bus.barrier.wait()
        snapshot = list(self._bus.coll_slots)
        self._bus.barrier.wait()
        return snapshot

    def allreduce_sum_float(self, value: float) -> float:
        t0 = time.perf_counter()
        vals = self._collective_exchange(float(value))
        out = float(sum(vals))
        self._t_allreduce_s += time.perf_counter() - t0
        self._n_allreduce += 1
        return out

    def allreduce_max_float(self, value: float) -> float:
        t0 = time.perf_counter()
        vals = self._collective_exchange(float(value))
        out = float(max(vals))
        self._t_allreduce_s += time.perf_counter() - t0
        self._n_allreduce += 1
        return out

    def allreduce_min_float(self, value: float) -> float:
        t0 = time.perf_counter()
        vals = self._collective_exchange(float(value))
        out = float(min(vals))
        self._t_allreduce_s += time.perf_counter() - t0
        self._n_allreduce += 1
        return out

    def allreduce_and_bool(self, value: bool) -> bool:
        t0 = time.perf_counter()
        vals = self._collective_exchange(bool(value))
        out = bool(all(vals))
        self._t_allreduce_s += time.perf_counter() - t0
        self._n_allreduce += 1
        return out

    def allreduce_or_bool(self, value: bool) -> bool:
        t0 = time.perf_counter()
        vals = self._collective_exchange(bool(value))
        out = bool(any(vals))
        self._t_allreduce_s += time.perf_counter() - t0
        self._n_allreduce += 1
        return out

    def allreduce_sum_array(self, arr: NDArray[np.float64]) -> NDArray[np.float64]:
        t0 = time.perf_counter()
        vals = self._collective_exchange(np.ascontiguousarray(arr, dtype=np.float64).copy())
        acc = np.zeros_like(vals[0], dtype=np.float64)
        for v in vals:
            acc += v
        self._t_allreduce_s += time.perf_counter() - t0
        self._n_allreduce += 1
        return acc

    def allreduce_max_array(self, arr: NDArray[np.float64]) -> NDArray[np.float64]:
        t0 = time.perf_counter()
        vals = self._collective_exchange(np.ascontiguousarray(arr, dtype=np.float64).copy())
        acc = vals[0].copy()
        for v in vals[1:]:
            np.maximum(acc, v, out=acc)
        self._t_allreduce_s += time.perf_counter() - t0
        self._n_allreduce += 1
        return acc

    def bcast(self, obj: Any, root: int = 0) -> Any:
        t0 = time.perf_counter()
        vals = self._collective_exchange(obj if self._rank == root else None)
        self._t_gather_bcast_s += time.perf_counter() - t0
        self._n_gather_bcast += 1
        return vals[int(root)]

    def gather(self, obj: Any, root: int = 0) -> list[Any] | None:
        t0 = time.perf_counter()
        vals = self._collective_exchange(obj)
        self._t_gather_bcast_s += time.perf_counter() - t0
        self._n_gather_bcast += 1
        return vals if self._rank == int(root) else None

    def allgather(self, obj: Any) -> list[Any]:
        t0 = time.perf_counter()
        vals = self._collective_exchange(obj)
        self._t_gather_bcast_s += time.perf_counter() - t0
        self._n_gather_bcast += 1
        return vals

    def send_obj(self, obj: Any, dest: int, tag: int = 0) -> None:
        t0 = time.perf_counter()
        with self._bus.p2p_cond:
            self._bus.p2p_queues[int(dest)].append((self._rank, int(tag), obj))
            self._bus.p2p_cond.notify_all()
        self._t_p2p_s += time.perf_counter() - t0
        self._n_p2p += 1

    def recv_obj(self, source: int = -1, tag: int = -1) -> tuple[Any, int, int]:
        t0 = time.perf_counter()
        with self._bus.p2p_cond:
            q = self._bus.p2p_queues[self._rank]
            while True:
                for idx, (src, tg, payload) in enumerate(q):
                    if (source < 0 or src == source) and (tag < 0 or tg == tag):
                        del q[idx]
                        self._t_p2p_s += time.perf_counter() - t0
                        self._n_p2p += 1
                        return payload, src, tg
                if self._bus.barrier.broken:
                    raise RuntimeError("InProcessMultiRankCommunicator aborted.")
                self._bus.p2p_cond.wait(timeout=0.05)

    def exchange_halos_f64(
        self,
        send_buffers: Mapping[int, NDArray[np.float64]],
        recv_shapes: Mapping[int, tuple[int, ...]],
        tag: int = 0,
    ) -> dict[int, NDArray[np.float64]]:
        t0 = time.perf_counter()
        tg = int(tag)
        with self._bus.halo_cond:
            for peer, sbuf in send_buffers.items():
                key = (int(peer), self._rank, tg)
                q = self._bus.halo_mailboxes.get(key)
                if q is None:
                    q = deque()
                    self._bus.halo_mailboxes[key] = q
                q.append(np.ascontiguousarray(sbuf, dtype=np.float64).copy())
            self._bus.halo_cond.notify_all()

            out: dict[int, NDArray[np.float64]] = {}
            pending = {int(p): tuple(sh) for p, sh in recv_shapes.items()}
            while pending:
                delivered: list[int] = []
                for peer, expected_shape in pending.items():
                    key = (self._rank, peer, tg)
                    q = self._bus.halo_mailboxes.get(key)
                    if q:
                        arr = q.popleft()
                        if arr.shape != expected_shape:
                            raise ValueError(
                                f"Halo shape mismatch from rank {peer} to {self._rank}: "
                                f"expected {expected_shape}, received {arr.shape}."
                            )
                        out[peer] = arr
                        delivered.append(peer)
                for peer in delivered:
                    del pending[peer]
                if pending:
                    if self._bus.barrier.broken:
                        raise RuntimeError("InProcessMultiRankCommunicator aborted during halo exchange.")
                    self._bus.halo_cond.wait(timeout=0.05)
            self._t_halo_s += time.perf_counter() - t0
            self._n_halo += 1
            return out


def run_inprocess_mpi(
    n_ranks: int,
    worker_fn: Callable[[InProcessMultiRankCommunicator], T],
) -> list[T]:
    """Execute `worker_fn(comm)` concurrently across `n_ranks` in-process MPI ranks.

    Returns the list of per-rank return values `[res_0, ..., res_{P-1}]`.
    If any rank raises an exception, the shared barrier is aborted immediately so sibling
    ranks never deadlock.
    """
    bus = _InProcessMPIBus(n_ranks)
    comms = [InProcessMultiRankCommunicator(r, bus) for r in range(n_ranks)]

    def _run(comm: InProcessMultiRankCommunicator) -> T:
        try:
            return worker_fn(comm)
        except BaseException:
            bus.abort()
            raise

    with ThreadPoolExecutor(max_workers=n_ranks) as pool:
        futures = [pool.submit(_run, c) for c in comms]
        return [f.result() for f in futures]


def get_active_communicator(
    config: ParallelConfig | None = None,
    *,
    require_mpi: bool = False,
) -> ParallelCommunicator:
    """Resolve the active communicator (`MPI4PyCommunicator` if in MPI, else `SerialCommunicator`).

    Outside an active MPI job (`mpirun` / `mpiexec` / `srun`), a single process can never
    spawn additional ranks internally; therefore, unless `require_mpi=True`, this returns
    `SerialCommunicator()` cleanly without attempting to load `msmpi.dll` / `libmpi`.
    """
    info = detect_mpi_environment()
    if not require_mpi and not info.in_mpi_environment:
        return SerialCommunicator()

    if info.mpi4py_available:
        try:
            comm = MPI4PyCommunicator()
        except MPINotAvailableError:
            if require_mpi or info.in_mpi_environment:
                raise
            return SerialCommunicator()
        if comm.size > 1 or require_mpi or info.in_mpi_environment:
            return comm
        return SerialCommunicator()

    if require_mpi:
        raise MPINotAvailableError(
            "MPI execution was requested, but `mpi4py` is not installed. "
            "Install with `pip install pysubchannel[mpi]` (and Microsoft MPI on Windows or OpenMPI on Linux/WSL)."
        )
    return SerialCommunicator()
