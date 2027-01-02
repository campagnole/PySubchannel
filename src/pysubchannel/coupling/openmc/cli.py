"""CLI entrypoint for single-file OpenMC preparation and coupled execution (`pysubchannel-openmc`)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from pysubchannel.coupling.openmc.runner import run_openmc_workflow
from pysubchannel.io.console import format_openmc_style_banner
from pysubchannel.io.input_file import SimulationInput
from pysubchannel.io.schema import InputValidationError


def build_openmc_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pysubchannel-openmc",
        description=(
            "Prepare OpenMC input files from a single PySubchannel YAML and optionally "
            "run the coupled/isothermal/depletion simulation when `run_immediately` is enabled."
        ),
    )
    parser.add_argument("input_file", type=str, help="Path to single-file YAML case.")
    run_grp = parser.add_mutually_exclusive_group()
    run_grp.add_argument(
        "--run",
        action="store_true",
        help="Override YAML `run_immediately: false` and execute immediately.",
    )
    run_grp.add_argument(
        "--prepare-only",
        action="store_true",
        help="Override YAML `run_immediately: true` and only generate OpenMC files.",
    )
    parser.add_argument(
        "--mode",
        choices=["coupled", "isothermal"],
        default=None,
        help="Override YAML `coupling.openmc.run_mode` (`coupled` or `isothermal`).",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "docker", "native", "lib", "surrogate"],
        default=None,
        help="Override YAML `coupling.openmc.backend`.",
    )
    parser.add_argument("--workdir", type=str, default=None, help="Parent dir for `<NAME>_RES/`.")
    parser.add_argument("-o", "--output-dir", type=str, default=None, help="Override `<NAME>_RES/` path.")
    parser.add_argument("--nuclear-data", type=str, default=None, help="Path to `cross_sections.xml`.")
    parser.add_argument("--docker-image", type=str, default=None, help="Docker image for `backend: docker`.")
    parser.add_argument("--threads", type=int, default=None, help="OpenMP threads for OpenMC.")
    parser.add_argument("--mpi", action="store_true", help="Run OpenMC transport with OpenMPI (`mpirun`).")
    parser.add_argument("--np", type=int, default=None, help="MPI ranks for OpenMC transport.")
    parser.add_argument("--hostfile", type=str, default=None, help="OpenMPI `--hostfile` path.")
    parser.add_argument("--map-by", type=str, default=None, help="OpenMPI `--map-by` placement.")
    parser.add_argument("--bind-to", type=str, default=None, help="OpenMPI `--bind-to` affinity.")
    parser.add_argument("--oversubscribe", action="store_true", help="Pass `--oversubscribe` to OpenMPI.")
    parser.add_argument("--wsl-distro", type=str, default=None, help="WSL distro on Windows for OpenMPI.")
    parser.add_argument("-q", "--quiet", action="store_true", help="Suppress verbose output.")
    return parser


def run_openmc_cli_args(args: argparse.Namespace) -> int:
    try:
        sim = SimulationInput.from_file(args.input_file)
    except InputValidationError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    run_imm: bool | None = None
    if getattr(args, "run", False):
        run_imm = True
    elif getattr(args, "prepare_only", False):
        run_imm = False

    quiet = bool(getattr(args, "quiet", False))
    if not quiet:
        print(
            format_openmc_style_banner(
                title="PySubchannel — Single-File OpenMC Workflow",
                mode=f"{args.mode or (sim.coupling.openmc_run_mode if sim.coupling else 'coupled')}",
                case_name=sim.case.name,
                metadata={
                    "Input File": str(args.input_file),
                    "Backend": str(args.backend or (sim.coupling.openmc_backend if sim.coupling and sim.coupling.openmc_backend else "auto")),
                    "Run Immediately": str(run_imm if run_imm is not None else (sim.coupling.openmc_run_immediately if sim.coupling else False)),
                },
            ),
            flush=True,
        )

    def _cb(ev: dict[str, Any]) -> None:
        if not quiet and ev.get("message"):
            print(f"  [{ev.get('phase', 'openmc')}] {ev['message']}", flush=True)

    mpi_base = sim.parallel.mpi
    cli_mpi = bool(getattr(args, "mpi", False))
    cli_np = getattr(args, "np", None)
    eff_openmc_ranks = (
        max(1, int(cli_np))
        if cli_np is not None
        else (mpi_base.openmc_ranks if mpi_base.openmc_ranks is not None else mpi_base.ranks)
    )
    eff_mpi = replace(
        mpi_base,
        openmc_mpi=bool(mpi_base.openmc_mpi or cli_mpi or (cli_np is not None and int(cli_np) > 1)),
        openmc_ranks=eff_openmc_ranks,
        ranks=max(mpi_base.ranks, eff_openmc_ranks),
        hostfile=getattr(args, "hostfile", None) or mpi_base.hostfile,
        map_by=getattr(args, "map_by", None) or mpi_base.map_by,
        bind_to=getattr(args, "bind_to", None) or mpi_base.bind_to,
        oversubscribe=bool(mpi_base.oversubscribe or getattr(args, "oversubscribe", False)),
        wsl_distro=getattr(args, "wsl_distro", None) or mpi_base.wsl_distro,
    )

    try:
        res = run_openmc_workflow(
            sim,
            run_immediately=run_imm,
            run_mode=args.mode,
            backend=args.backend,
            workdir=args.workdir,
            output_dir=args.output_dir,
            nuclear_data=args.nuclear_data,
            docker_image=args.docker_image,
            threads=args.threads,
            mpi_config=eff_mpi,
            progress_callback=_cb if not quiet else None,
        )
    except KeyboardInterrupt:
        print("\nOpenMC workflow interrupted by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error in OpenMC workflow: {exc}", file=sys.stderr)
        return 1

    if not quiet:
        print(f"\nStatus      : {res.status.upper()}")
        print(f"OpenMC dir  : {res.prepared.openmc_dir}")
        print(f"Result dir  : {res.prepared.result_dir}")
        print(f"XML built   : {'YES' if res.prepared.xml_generated else 'NO (scripts ready)'}")
        print(f"Message     : {res.message}")
        if res.k_eff is not None:
            print(f"k_eff       : {res.k_eff:.5f} +/- {(res.k_eff_std or 0.0):.5f}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_openmc_cli_parser()
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    return run_openmc_cli_args(args)


if __name__ == "__main__":
    raise SystemExit(main())
