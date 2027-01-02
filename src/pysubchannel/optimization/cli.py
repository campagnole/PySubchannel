from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from pysubchannel.optimization.case_spec import (
    VALID_ARTIFACT_POLICIES,
    VALID_ENGINES,
    VALID_PARETO_SELECTIONS,
    load_case_spec,
)
from pysubchannel.optimization.dakota_io import (
    generate_dakota_deck,
    parse_dakota_params,
    write_dakota_results,
)
from pysubchannel.optimization.evaluator import DakotaEvaluator
from pysubchannel.optimization.pareto import write_pareto_csv
from pysubchannel.optimization.pretest import run_pretest
from pysubchannel.optimization.study_runner import StudyRunner

_STUDY_TEMPLATES: dict[str, str] = {
    "bundle_linked": """\
# Standalone Dakota Study Template — PWR Bundle with Stepped + Linked Dictionary Variables
name: bundle_linked_dakota_study
reference_case: ../bundles/pwr_3x3.yaml
pareto_selection: utopia

variables:
  - name: mass_flux
    type: stepped
    target: operating.mass_flux
    lower: 2600.0
    upper: 3800.0
    step: 300.0
  - name: spacer_grid_type
    type: dict
    options:
      standard_nmv:
        spacer_grids.items.*.grid_type: nmv
        spacer_grids.items.*.k_loss: 0.70
        spacer_grids.items.*.delta_beta_mv: 0.0
        spacer_grids.items.*.vane_angle_deg: 0.0
      high_swirl_mv:
        spacer_grids.items.*.grid_type: mv
        spacer_grids.items.*.k_loss: 1.05
        spacer_grids.items.*.delta_beta_mv: 0.025
        spacer_grids.items.*.vane_angle_deg: 30.0
  - name: clad_material
    type: dict
    db_source: materials.clad
    values: [zircaloy_4, zirlo, fecral]

responses:
  - name: min_dnbr
    metric: min_dnbr
    kind: objective
    sense: maximize
  - name: delta_p_core_pa
    metric: delta_p_core_pa
    kind: objective
    sense: minimize
  - name: max_t_clad_outer_k
    metric: max_t_clad_outer_k
    kind: constraint
    upper_bound: 650.0

algorithm:
  method: nsga2
  dakota_method: moga
  samples: 24
  population_size: 12
  seed: 42

execution:
  engine: native
  n_workers: 1
  warm_start: true
  artifact_policy: minimal
  resume: false
""",
    "core": """\
# Standalone Dakota Study Template — Multi-Scale Core
name: core_multiscale_dakota_study
reference_case: ../full_core/core_minicore_3x3_zooming.yaml
pareto_selection: utopia

variables:
  - name: total_mass_flow
    type: continuous
    target: operating.total_mass_flow
    lower: 260.0
    upper: 360.0
    initial: 310.0

responses:
  - name: core.hot_assembly_min_dnbr
    metric: core.hot_assembly_min_dnbr
    kind: objective
    sense: maximize
  - name: delta_p_core_pa
    metric: delta_p_core_pa
    kind: objective
    sense: minimize

algorithm:
  method: lhs
  dakota_method: sampling
  samples: 8
  seed: 42

execution:
  engine: native
  n_workers: 1
  artifact_policy: minimal
""",
    "transient": """\
# Standalone Dakota Study Template — Transient LOFA Margin Optimization
name: transient_lofa_dakota_study
reference_case: ../transients/transient_lofa_pwr3x3.yaml
pareto_selection: utopia

variables:
  - name: mass_flux
    type: stepped
    target: operating.mass_flux
    lower: 2800.0
    upper: 3800.0
    step: 250.0

responses:
  - name: transient.min_dnbr_overall
    metric: transient.min_dnbr_overall
    kind: objective
    sense: maximize
  - name: transient.max_t_clad_overall_k
    metric: transient.max_t_clad_overall_k
    kind: objective
    sense: minimize

algorithm:
  method: sweep_1d
  dakota_method: list_parameter_study
  samples: 5

execution:
  engine: native
  n_workers: 1
  artifact_policy: minimal
""",
    "openmc": """\
# Standalone Dakota Study Template — OpenMC Coupled Target k_eff Optimization
name: openmc_coupled_dakota_study
reference_case: ../multiphysics_coupling/test_case_2a_5x5_openmc.yaml
pareto_selection: utopia

variables:
  - name: mass_flux
    type: continuous
    target: operating.mass_flux
    lower: 2800.0
    upper: 4000.0
    initial: 3400.0

responses:
  - name: keff_error
    metric: neutronics.k_eff
    kind: objective
    sense: target
    target_value: 1.0
  - name: min_dnbr
    metric: min_dnbr
    kind: objective
    sense: maximize

algorithm:
  method: lhs
  dakota_method: moga
  samples: 6
  seed: 42

execution:
  engine: native
  n_workers: 1
  artifact_policy: minimal
""",
}


def _apply_execution_overrides(
    spec_path: str,
    *,
    engine: str | None = None,
    artifact_policy: str | None = None,
    resume: bool = False,
    output_dir: str | None = None,
    wsl_distro: str | None = None,
    dakota_exe: str | None = None,
    workers: int | None = None,
    threads_per_worker: int | None = None,
    mpi_enabled: bool = False,
    mpi_ranks: int | None = None,
    mpi_hostfile: str | None = None,
    mpi_oversubscribe: bool = False,
    out_csv: str | None = None,
    pareto_selection: str | None = None,
):
    spec = load_case_spec(spec_path)
    exe = spec.execution
    if engine:
        exe = replace(exe, engine=engine)
    if artifact_policy:
        exe = replace(exe, artifact_policy=artifact_policy)
    if resume:
        exe = replace(exe, resume=True)
    if output_dir:
        exe = replace(exe, output_dir=str(output_dir))
    if wsl_distro:
        exe = replace(exe, wsl_distro=str(wsl_distro))
    if dakota_exe:
        exe = replace(exe, dakota_executable=str(dakota_exe))
    if workers is not None:
        exe = replace(exe, n_workers=max(1, int(workers)))
    if threads_per_worker is not None:
        exe = replace(exe, threads_per_worker=max(1, int(threads_per_worker)))
    if mpi_enabled or (mpi_ranks is not None and int(mpi_ranks) > 1):
        exe = replace(exe, mpi_enabled=True)
    if mpi_ranks is not None:
        exe = replace(exe, mpi_ranks=max(1, int(mpi_ranks)))
    if mpi_hostfile:
        exe = replace(exe, mpi_hostfile=str(mpi_hostfile))
    if mpi_oversubscribe:
        exe = replace(exe, mpi_oversubscribe=True)
    spec = replace(spec, execution=exe)
    if out_csv:
        spec = replace(spec, log_csv=str(out_csv))
    if pareto_selection:
        spec = replace(spec, pareto_selection=pareto_selection)
    return spec


def _print_study_summary(spec, res, out_pareto: str | None) -> None:
    print(
        f"[PySubchannel Study] method={res.method} | total={res.n_total} | "
        f"OK={res.n_ok} | FAIL={res.n_fail} | feasible={res.n_feasible} | "
        f"Pareto={res.pareto.n_front} | HV_norm={res.pareto.hypervolume_norm:.4f} | "
        f"time={res.elapsed_s:.2f}s"
    )
    if res.output_dir:
        print(f"  Campaign directory: {res.output_dir}")
    if res.pareto.front:
        print(
            f"  Pareto Front ({res.pareto.n_front} points, criterion='{res.pareto.selection_method}'):"
        )
        rec_id = res.pareto.recommended.eval_id if res.pareto.recommended else None
        for pt in res.pareto.front:
            mark = " ★ RECOMMENDED OPTIMUM" if pt.eval_id == rec_id else ""
            dist = res.pareto.utopia_distances.get(pt.eval_id, 0.0)
            objs_str = ", ".join(
                f"{o.name}={pt.metrics.get(o.metric, float('nan')):.4g}"
                for o in res.pareto.objectives
            )
            print(f"    #{pt.eval_id}: {objs_str} | d_utopia={dist:.4f}{mark}")
    if res.best_record is not None:
        print(
            f"  Recommended Optimum (#{res.best_record.eval_id}): vars={res.best_record.variables}"
        )
    if out_pareto:
        p_out = write_pareto_csv(out_pareto, spec, res.pareto)
        print(f"  Pareto Front CSV saved to: {p_out.resolve()}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pysubchannel-dakota",
        description=(
            "Universal Dakota driver (params.in -> results.out, single/batch), "
            ".in deck generator (mixed/discrete/linked vars, MOGA/SOGA/EGO/Pareto Set), "
            "pre-test resource estimator, and multi-objective runner for PySubchannel."
        ),
    )
    parser.add_argument(
        "--case",
        type=str,
        required=True,
        help="Path to study YAML or SimulationInput YAML containing an embedded `dakota:` block.",
    )
    parser.add_argument(
        "--generate-deck",
        type=str,
        default=None,
        help="Generate a Dakota `.in` deck at the specified path and exit.",
    )
    parser.add_argument(
        "--pretest",
        action="store_true",
        help="Run static pre-test evaluation (schema, geometry builds, compatibility, resources) and exit.",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="When used with --pretest, execute 1–2 live timed probe evaluations.",
    )
    parser.add_argument(
        "--n-probe",
        type=int,
        default=1,
        help="Number of probe evaluations for --pretest --probe (1 or 2).",
    )
    parser.add_argument(
        "--run-study",
        action="store_true",
        help="Run the study directly with the selected engine (native, dakota_external, dakota_wsl).",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="nsga2",
        help=(
            "Method: nsga2, lhs, full_factorial, sweep_1d, grid_2d, list_study, scipy_opt, "
            "dakota_external, moga, soga, pareto_set, coliny_ea, coliny_pattern_search, "
            "efficient_global, optpp_q_newton, sampling, multidim_parameter_study, list_parameter_study."
        ),
    )
    parser.add_argument(
        "--engine",
        type=str,
        default=None,
        choices=sorted(VALID_ENGINES),
        help="Execution engine (native, dakota_external, dakota_wsl).",
    )
    parser.add_argument(
        "--artifact-policy",
        type=str,
        default=None,
        choices=sorted(VALID_ARTIFACT_POLICIES),
        help="Per-evaluation artifact retention policy (minimal, pareto_only, all).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing eval_history.jsonl skipping already-evaluated designs.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override campaign output directory (default: <CASE>_RES/dakota/<STUDY_NAME>/).",
    )
    parser.add_argument(
        "--workdir",
        type=str,
        default=None,
        help="Parent working directory for default <CASE>_RES/dakota/<STUDY_NAME>/ storage.",
    )
    parser.add_argument(
        "--wsl-distro",
        type=str,
        default=None,
        help="Optional WSL distribution name for --engine dakota_wsl.",
    )
    parser.add_argument(
        "--dakota-exe",
        type=str,
        default=None,
        help="Optional explicit path to the `dakota` executable.",
    )
    parser.add_argument(
        "--pareto-selection",
        type=str,
        default=None,
        choices=sorted(VALID_PARETO_SELECTIONS),
        help="Selection criterion for recommended Pareto optimum.",
    )
    parser.add_argument(
        "--out-pareto",
        type=str,
        default=None,
        help="Optional path to export the Pareto front as CSV.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=20,
        help="Number of samples / maximum evaluations.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel worker processes (or Dakota evaluation_concurrency).",
    )
    parser.add_argument(
        "--threads-per-worker",
        type=int,
        default=None,
        help="Numba/BLAS threads per worker process/rank (prevents oversubscription).",
    )
    parser.add_argument(
        "--mpi",
        action="store_true",
        help="Enable OpenMPI distributed master-worker evaluation pool.",
    )
    parser.add_argument(
        "--np",
        type=int,
        default=None,
        help="Number of OpenMPI ranks (1 coordinator + N-1 workers).",
    )
    parser.add_argument(
        "--mpi-launch",
        action="store_true",
        help="Auto-launch via mpirun/mpiexec/srun/wsl when not already under MPI.",
    )
    parser.add_argument(
        "--hostfile",
        type=str,
        default=None,
        help="Optional OpenMPI hostfile/machinefile.",
    )
    parser.add_argument(
        "--oversubscribe",
        action="store_true",
        help="Pass --oversubscribe to OpenMPI mpirun.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed.",
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        default=None,
        help="Override the path of the evaluations CSV log.",
    )
    parser.add_argument(
        "params_file",
        nargs="?",
        default=None,
        help="params.in file provided by Dakota (analysis_driver mode).",
    )
    parser.add_argument(
        "results_file",
        nargs="?",
        default=None,
        help="results.out file expected by Dakota (analysis_driver mode).",
    )
    return parser


def run_dakota_subcommand(args: argparse.Namespace) -> int:
    """Handle `pysubchannel dakota <action>` subcommands lazily invoked by `io/cli.py`."""
    act = getattr(args, "dakota_action", None)
    if act == "init":
        tmpl_name = str(getattr(args, "template", "bundle_linked")).strip().lower()
        if tmpl_name not in _STUDY_TEMPLATES:
            print(f"Unknown Dakota study template '{tmpl_name}'. Choices: {sorted(_STUDY_TEMPLATES)}")
            return 2
        text = _STUDY_TEMPLATES[tmpl_name]
        out_p = getattr(args, "output", None)
        if not out_p:
            print(text, end="")
            return 0
        dst = Path(out_p)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text, encoding="utf-8")
        print(f"Dakota study template '{tmpl_name}' saved to: {dst.resolve()}")
        return 0

    if act == "pretest":
        spec = _apply_execution_overrides(
            args.case,
            engine=getattr(args, "engine", None),
            workers=getattr(args, "workers", None),
            output_dir=getattr(args, "output_dir", None),
            wsl_distro=getattr(args, "wsl_distro", None),
            dakota_exe=getattr(args, "dakota_exe", None),
        )
        rep = run_pretest(
            spec,
            method=getattr(args, "method", None),
            engine=getattr(args, "engine", None),
            n_workers=getattr(args, "workers", None),
            run_probe=bool(getattr(args, "probe", False)),
            n_probe=int(getattr(args, "n_probe", 1)),
            save_report_path=getattr(args, "out_json", None),
        )
        print(rep.format_text())
        return 0 if rep.ready else 1

    if act == "deck":
        spec = _apply_execution_overrides(args.case)
        deck_method = getattr(args, "method", None) or spec.algorithm.dakota_method or "moga"
        if deck_method == "nsga2":
            deck_method = "moga"
        samples = int(getattr(args, "samples", None) or spec.algorithm.effective_max_evals)
        workers = int(getattr(args, "workers", None) or spec.execution.n_workers)
        deck_txt = generate_dakota_deck(
            spec,
            method=deck_method,
            samples=samples,
            concurrency=workers,
            batch=(workers <= 1),
            case_file=str(args.case),
            seed=int(getattr(args, "seed", None) or spec.algorithm.seed),
        )
        out_p = getattr(args, "output", None)
        if not out_p:
            print(deck_txt, end="")
            return 0
        dst = Path(out_p)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(deck_txt, encoding="utf-8")
        print(f"Dakota deck ({deck_method}) saved to: {dst.resolve()}")
        return 0

    if act == "run":
        import os
        import sys

        from pysubchannel.backends.parallel import (
            MPIParallelConfig,
            detect_mpi_environment,
            get_active_communicator,
        )
        from pysubchannel.io.parallel_launcher import launch_mpi_subprocess

        spec = _apply_execution_overrides(
            args.case,
            engine=getattr(args, "engine", None),
            artifact_policy=getattr(args, "artifact_policy", None),
            resume=bool(getattr(args, "resume", False)),
            output_dir=getattr(args, "output_dir", None),
            wsl_distro=getattr(args, "wsl_distro", None),
            dakota_exe=getattr(args, "dakota_exe", None),
            workers=getattr(args, "workers", None),
            threads_per_worker=getattr(args, "threads_per_worker", None),
            mpi_enabled=bool(getattr(args, "mpi", False)),
            mpi_ranks=getattr(args, "np", None),
            mpi_hostfile=getattr(args, "hostfile", None),
            mpi_oversubscribe=bool(getattr(args, "oversubscribe", False)),
            pareto_selection=getattr(args, "pareto_selection", None),
        )
        rt_env = detect_mpi_environment()
        if (
            bool(getattr(args, "mpi_launch", False))
            and not rt_env.in_mpi_environment
            and os.environ.get("PYSUBCHANNEL_MPI_LAUNCHED") != "1"
        ):
            n_ranks = max(int(spec.execution.mpi_ranks), 2)
            mpi_cfg = MPIParallelConfig(
                enabled=True,
                ranks=n_ranks,
                wsl_distro=spec.execution.wsl_distro,
                hostfile=spec.execution.mpi_hostfile,
                oversubscribe=spec.execution.mpi_oversubscribe,
            )
            relaunch = [
                sys.executable,
                "-m",
                "pysubchannel.io.cli",
                "dakota",
                "run",
                str(Path(args.case).resolve()),
                "--mpi",
            ]
            if getattr(args, "method", None):
                relaunch.extend(["--method", str(args.method)])
            if getattr(args, "samples", None) is not None:
                relaunch.extend(["--samples", str(args.samples)])
            if getattr(args, "seed", None) is not None:
                relaunch.extend(["--seed", str(args.seed)])
            if getattr(args, "output_dir", None):
                relaunch.extend(["-o", str(Path(args.output_dir).resolve())])
            if getattr(args, "workdir", None):
                relaunch.extend(["--workdir", str(Path(args.workdir).resolve())])
            if getattr(args, "threads_per_worker", None) is not None:
                relaunch.extend(["--threads-per-worker", str(args.threads_per_worker)])
            if getattr(args, "resume", False):
                relaunch.append("--resume")
            proc = launch_mpi_subprocess(
                relaunch,
                mpi_cfg,
                ranks=n_ranks,
                threads_per_rank=spec.execution.threads_per_worker,
                env_overrides={"PYSUBCHANNEL_MPI_LAUNCHED": "1"},
            )
            return int(proc.returncode)

        comm = get_active_communicator(
            require_mpi=bool(spec.execution.mpi_enabled and rt_env.in_mpi_environment)
        )
        runner = StudyRunner()
        res = runner.run(
            spec,
            method=getattr(args, "method", None),
            n_samples=getattr(args, "samples", None),
            n_workers=getattr(args, "workers", None),
            seed=getattr(args, "seed", None),
            work_dir=getattr(args, "workdir", None),
            pareto_selection=getattr(args, "pareto_selection", None),
            engine=getattr(args, "engine", None),
            resume=bool(getattr(args, "resume", False)),
            persist_bundle=True,
            comm=comm,
        )
        if comm.is_root:
            _print_study_summary(spec, res, getattr(args, "out_pareto", None))
        comm.barrier()
        return 0

    if act == "driver":
        spec = load_case_spec(args.case)
        requests = parse_dakota_params(args.params_file)
        evaluator = DakotaEvaluator(spec, transform_target_responses=True)
        records = evaluator.evaluate_batch(
            [req.variables for req in requests],
            eval_ids=[req.eval_id for req in requests],
            response_labels_per_eval=[req.response_labels or None for req in requests],
        )
        resp_order = list(requests[0].response_labels) if requests[0].response_labels else [
            r.name for r in spec.responses
        ]
        write_dakota_results(
            args.results_file,
            [rec.responses if rec.status == "OK" else None for rec in records],
            response_order=resp_order,
            batch_mode=(len(requests) > 1),
        )
        return 0

    return 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    spec = _apply_execution_overrides(
        args.case,
        engine=args.engine,
        artifact_policy=args.artifact_policy,
        resume=args.resume,
        output_dir=args.output_dir,
        wsl_distro=args.wsl_distro,
        dakota_exe=args.dakota_exe,
        workers=args.workers if args.workers != 1 else None,
        threads_per_worker=args.threads_per_worker,
        mpi_enabled=bool(args.mpi),
        mpi_ranks=args.np,
        mpi_hostfile=args.hostfile,
        mpi_oversubscribe=bool(args.oversubscribe),
        out_csv=args.out_csv,
        pareto_selection=args.pareto_selection,
    )

    if args.pretest:
        rep = run_pretest(
            spec,
            method=args.method,
            engine=args.engine,
            n_workers=args.workers,
            run_probe=args.probe,
            n_probe=args.n_probe,
        )
        print(rep.format_text())
        return 0 if rep.ready else 1

    if args.generate_deck:
        deck_method = args.method
        if deck_method == "nsga2":
            deck_method = "moga"
        deck_txt = generate_dakota_deck(
            spec,
            method=deck_method,
            samples=args.samples,
            concurrency=args.workers,
            batch=(args.workers <= 1),
            case_file=str(args.case),
            seed=args.seed,
        )
        out_path = Path(args.generate_deck)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(deck_txt, encoding="utf-8")
        print(f"Dakota deck ({deck_method}) saved to: {out_path.resolve()}")
        return 0

    if args.run_study:
        import os
        import sys

        from pysubchannel.backends.parallel import (
            MPIParallelConfig,
            detect_mpi_environment,
            get_active_communicator,
        )
        from pysubchannel.io.parallel_launcher import launch_mpi_subprocess

        rt_env = detect_mpi_environment()
        if (
            bool(args.mpi_launch)
            and not rt_env.in_mpi_environment
            and os.environ.get("PYSUBCHANNEL_MPI_LAUNCHED") != "1"
        ):
            n_ranks = max(int(spec.execution.mpi_ranks), 2)
            mpi_cfg = MPIParallelConfig(
                enabled=True,
                ranks=n_ranks,
                wsl_distro=spec.execution.wsl_distro,
                hostfile=spec.execution.mpi_hostfile,
                oversubscribe=spec.execution.mpi_oversubscribe,
            )
            relaunch = [
                sys.executable,
                "-m",
                "pysubchannel.optimization.cli",
                "--case",
                str(Path(args.case).resolve()),
                "--run-study",
                "--method",
                str(args.method),
                "--samples",
                str(args.samples),
                "--seed",
                str(args.seed),
                "--mpi",
            ]
            if args.output_dir:
                relaunch.extend(["--output-dir", str(Path(args.output_dir).resolve())])
            if args.workdir:
                relaunch.extend(["--workdir", str(Path(args.workdir).resolve())])
            if args.threads_per_worker is not None:
                relaunch.extend(["--threads-per-worker", str(args.threads_per_worker)])
            if args.resume:
                relaunch.append("--resume")
            proc = launch_mpi_subprocess(
                relaunch,
                mpi_cfg,
                ranks=n_ranks,
                threads_per_rank=spec.execution.threads_per_worker,
                env_overrides={"PYSUBCHANNEL_MPI_LAUNCHED": "1"},
            )
            return int(proc.returncode)

        comm = get_active_communicator(
            require_mpi=bool(spec.execution.mpi_enabled and rt_env.in_mpi_environment)
        )
        runner = StudyRunner()
        res = runner.run(
            spec,
            method=args.method,
            n_samples=args.samples,
            n_workers=args.workers,
            seed=args.seed,
            work_dir=args.workdir,
            pareto_selection=args.pareto_selection,
            engine=args.engine,
            resume=args.resume,
            persist_bundle=bool(args.output_dir or args.workdir),
            comm=comm,
        )
        if comm.is_root:
            _print_study_summary(spec, res, args.out_pareto)
        comm.barrier()
        return 0

    if not args.params_file or not args.results_file:
        parser.error(
            "In Dakota analysis_driver mode, provide both `params_file` and `results_file` "
            "(or use `--pretest` / `--generate-deck` / `--run-study`)."
        )

    requests = parse_dakota_params(args.params_file)
    evaluator = DakotaEvaluator(spec, transform_target_responses=True)
    records = evaluator.evaluate_batch(
        [req.variables for req in requests],
        eval_ids=[req.eval_id for req in requests],
        response_labels_per_eval=[req.response_labels or None for req in requests],
    )

    resp_order = list(requests[0].response_labels) if requests[0].response_labels else [
        r.name for r in spec.responses
    ]
    write_dakota_results(
        args.results_file,
        [rec.responses if rec.status == "OK" else None for rec in records],
        response_order=resp_order,
        batch_mode=(len(requests) > 1),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
