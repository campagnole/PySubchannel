"""Dynamic master-worker OpenMPI evaluation pool for Dakota & native optimization (Ring 3).

Supports both real OpenMPI (`MPI4PyCommunicator`) and in-process multi-rank testing
(`InProcessMultiRankCommunicator`) through `ParallelCommunicator`.

Architecture:
  - Rank 0 (coordinator): runs the optimization / sampling algorithm (LHS, sweep,
    full_factorial, list_study, NSGA-II), writes logs/resume/Pareto, and dynamically
    dispatches pending evaluations to worker ranks `1 .. comm.size - 1`.
  - Ranks `1 .. comm.size - 1` (workers): cache the compiled `DakotaEvaluator` (and
    `.npz` `FluidTable2D`) in memory across batches/generations and execute each
    assigned evaluation inside `local_thread_context(threads_per_worker, guard_blas=True)`
    to prevent hybrid MPI × Numba thread oversubscription.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from pysubchannel.backends.parallel import ParallelCommunicator, local_thread_context
from pysubchannel.optimization.case_spec import case_spec_from_dict
from pysubchannel.optimization.evaluator import DakotaEvaluator, EvaluationRecord

_TAG_INIT_SPEC = 700
_TAG_TASK = 701
_TAG_RESULT = 702
_TAG_STOP = 703


def init_mpi_workers(
    comm: ParallelCommunicator,
    spec_dict: dict[str, Any],
) -> None:
    """Broadcast the study specification once from Rank 0 to all worker ranks."""
    if comm.size <= 1:
        return
    for r in range(1, comm.size):
        comm.send_obj(spec_dict, dest=r, tag=_TAG_INIT_SPEC)


def stop_mpi_workers(comm: ParallelCommunicator) -> None:
    """Gracefully terminate all worker ranks `1 .. comm.size - 1`."""
    if comm.size <= 1 or not comm.is_root:
        return
    for r in range(1, comm.size):
        comm.send_obj(None, dest=r, tag=_TAG_STOP)


def evaluate_batch_mpi_master(
    comm: ParallelCommunicator,
    tasks: Sequence[tuple[int, str, dict[str, Any], str | None]],
    *,
    on_result: Callable[[int, EvaluationRecord], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list[tuple[int, EvaluationRecord]], bool]:
    """Dynamically dispatch `(local_idx, eval_id, variables, eval_dir_str)` across worker ranks.

    Returns `(ordered_results, cancelled)` where `ordered_results` is sorted by `local_idx`.
    Does not stop workers so multi-generation algorithms (e.g., NSGA-II) reuse warm workers.
    """
    if not comm.is_root:
        raise RuntimeError("evaluate_batch_mpi_master must be called exclusively on Rank 0.")
    n_workers = comm.size - 1
    if n_workers <= 0:
        raise ValueError("Distributed MPI evaluation pool requires comm.size >= 2.")

    task_list = list(tasks)
    if not task_list:
        return [], False

    results: list[tuple[int, EvaluationRecord]] = []
    cancelled = False
    next_idx = 0
    in_flight = 0

    # Prime each worker rank with an initial task
    for worker_rank in range(1, comm.size):
        if next_idx >= len(task_list):
            break
        comm.send_obj(task_list[next_idx], dest=worker_rank, tag=_TAG_TASK)
        next_idx += 1
        in_flight += 1

    # Dynamic work-stealing loop: assign next task as soon as any worker finishes
    while in_flight > 0:
        payload, src_rank, _ = comm.recv_obj(source=-1, tag=_TAG_RESULT)
        in_flight -= 1
        local_idx, rec = payload
        results.append((int(local_idx), rec))
        if on_result is not None:
            on_result(int(local_idx), rec)

        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            continue

        if next_idx < len(task_list):
            comm.send_obj(task_list[next_idx], dest=src_rank, tag=_TAG_TASK)
            next_idx += 1
            in_flight += 1

    results.sort(key=lambda pair: pair[0])
    return results, cancelled


def run_mpi_worker_loop(
    comm: ParallelCommunicator,
    *,
    threads_per_worker: int | None = None,
) -> int:
    """Worker event loop for non-root MPI ranks (`rank > 0`). Returns count of completed evals."""
    if comm.is_root:
        raise RuntimeError("run_mpi_worker_loop must only be called on non-root worker ranks.")

    evaluator: DakotaEvaluator | None = None
    completed = 0

    with local_thread_context(threads_per_worker, guard_blas=True):
        while True:
            payload, _, tag = comm.recv_obj(source=0, tag=-1)
            if tag == _TAG_STOP:
                break
            if tag == _TAG_INIT_SPEC:
                spec = case_spec_from_dict(payload)
                spec_worker = replace(spec, log_csv=None, log_jsonl=None, warm_start=spec.warm_start)
                evaluator = DakotaEvaluator(spec_worker)
                continue
            if tag == _TAG_TASK:
                if evaluator is None:
                    raise RuntimeError(
                        f"MPI worker rank {comm.rank} received task before spec initialization."
                    )
                local_idx, eval_id, variables, eval_dir_str = payload
                ed = Path(eval_dir_str) if eval_dir_str else None
                rec = evaluator.evaluate(variables, eval_id=str(eval_id), eval_dir=ed)
                comm.send_obj((int(local_idx), rec), dest=0, tag=_TAG_RESULT)
                completed += 1

    return completed
