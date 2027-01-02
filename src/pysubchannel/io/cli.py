"""Unified PySubchannel command-line interface (CLI) (v0.6.0).

Agent- and user-friendly non-interactive commands (with ``--json`` support):
  - ``pysubchannel list-models [--category <cat>] [--json]``
  - ``pysubchannel list-presets [--category <cat>] [--workdir <dir>] [--json]``
  - ``pysubchannel schema [path] [--section <name>] [--output json|text] [--json]``
  - ``pysubchannel validate <case.yaml> [--check-build] [--workdir <dir>] [--json]``
  - ``pysubchannel run <case.yaml> [--dry-run] [-o <dir>] [--json]`` (or ``pysubchannel <case.yaml>``)
  - ``pysubchannel init [template] [-o case.yaml]``
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml

from pysubchannel import __version__
from pysubchannel.closures import ModelRegistry
from pysubchannel.core.database import (
    AssemblyDatabase,
    KineticsDatabase,
    MaterialDatabase,
    SpacerGridDatabase,
)
from pysubchannel.io.console import (
    CLIProgressPrinter,
    format_openmc_style_banner,
    format_phase_header,
)
from pysubchannel.io.examples_catalog import list_examples_by_theme
from pysubchannel.io.input_file import (
    SimulationInput,
    generate_template,
    get_preset_path,
    list_templates,
)
from pysubchannel.io.result_store import (
    _atomic_write_json,
    _sanitize_json,
    resolve_result_dir,
)
from pysubchannel.io.runner import SimulationRunResult, build_simulation, run_simulation_input
from pysubchannel.io.schema import (
    TOP_LEVEL_SCHEMA,
    InputValidationError,
    describe_schema,
    export_input_json_schema,
)

_SUBCOMMANDS = frozenset(
    {
        "run",
        "validate",
        "list-models",
        "list-presets",
        "init",
        "examples",
        "example",
        "schema",
        "banana",
        "help-input",
        "db",
        "database",
        "coupling",
        "dakota",
        "grid-analyzer",
        "grids",
        "parallel",
    }
)

_MODULAR_PRESET_KEYS = frozenset(
    {
        "assembly_preset",
        "full_core_preset",
        "coupling_preset",
        "assembly_presets",
    }
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pysubchannel",
        description=(
            "PySubchannel — Single-file input interface (OpenMC-style) "
            "with interactive 'banana' diagnostics (OpenFOAM-style)."
        ),
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"pysubchannel {__version__}",
    )

    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    # 1. run
    p_run = sub.add_parser(
        "run",
        help="Compile, validate, and run a simulation from a single YAML/JSON input file.",
    )
    p_run.add_argument("input_file", type=str, help="Path to the YAML/JSON input file.")
    p_run.add_argument(
        "--dry-run",
        action="store_true",
        help="Compile RUN_NAME_full_input_XXXX.yaml and verify solver setup without running the solver loop.",
    )
    p_run.add_argument(
        "--workdir",
        type=str,
        default=None,
        help="Working directory where `<NAME>_RES/` will be created (default: current directory).",
    )
    p_run.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default=None,
        help="Override the output directory (`<workdir>/<NAME>_RES/`).",
    )
    p_run.add_argument(
        "--vtk",
        action="store_true",
        help="Ensure 3D ParaView mesh export (.vtu/.vtm) (enabled by default).",
    )
    p_run.add_argument(
        "--no-vtk",
        action="store_true",
        help="Disable ParaView VTK export (.vtu/.vtm) even if enabled in the input file.",
    )
    p_run.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress verbose terminal output.",
    )
    p_run.add_argument(
        "--json",
        action="store_true",
        help="Emit compact machine-readable JSON output (implies --quiet).",
    )
    # Local & OpenMPI parallel overrides
    p_run.add_argument(
        "--parallel-mode",
        choices=["auto", "serial", "local", "mpi", "hybrid"],
        default=None,
        help="Override parallel execution mode (local threads, distributed OpenMPI, or hybrid).",
    )
    p_run.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Override local Numba/OpenMP thread count per process/rank.",
    )
    p_run.add_argument(
        "--mpi",
        action="store_true",
        help="Enable distributed OpenMPI execution (`mpi4py`).",
    )
    p_run.add_argument(
        "--np",
        type=int,
        default=None,
        help="Number of OpenMPI processes (for `--mpi-launch` or YAML override).",
    )
    p_run.add_argument(
        "--mpi-launch",
        action="store_true",
        help="Automatically relaunch this command under OpenMPI (`mpirun` / `srun` / WSL `mpirun`).",
    )
    p_run.add_argument(
        "--partitioner",
        choices=["auto", "coarse_group", "graph_bfs", "contiguous", "metis"],
        default=None,
        help="Lateral subchannel graph partitioning strategy across MPI ranks.",
    )
    p_run.add_argument(
        "--mpi-launcher",
        choices=["auto", "mpirun", "mpiexec", "srun", "wsl_mpirun"],
        default=None,
        help="OpenMPI / HPC launcher backend.",
    )
    p_run.add_argument("--hostfile", type=str, default=None, help="OpenMPI `--hostfile` path.")
    p_run.add_argument("--map-by", type=str, default=None, help="OpenMPI `--map-by` policy (e.g., socket, numa).")
    p_run.add_argument("--bind-to", type=str, default=None, help="OpenMPI `--bind-to` affinity (e.g., core, socket).")
    p_run.add_argument("--oversubscribe", action="store_true", help="Pass `--oversubscribe` to OpenMPI.")
    p_run.add_argument("--wsl-distro", type=str, default=None, help="WSL distro name on Windows for OpenMPI.")
    p_run.add_argument(
        "--vtk-distributed",
        action="store_true",
        help="Export parallel `.pvtu` + per-rank `.vtu` files in MPI runs instead of Rank-0 gather.",
    )

    # 2. validate
    p_val = sub.add_parser(
        "validate",
        help="Resolve presets and validate the input file without running the solver.",
    )
    p_val.add_argument("input_file", type=str, help="Path to the YAML/JSON input file.")
    p_val.add_argument(
        "--check-build",
        action="store_true",
        help="In addition to syntax/schema, build geometry and verify T_inlet < T_sat on FluidTable2D.",
    )
    p_val.add_argument(
        "--workdir",
        type=str,
        default=None,
        help="Working directory used to locate user presets (default: input file parent / cwd).",
    )
    p_val.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON validation status or field-path errors.",
    )

    # 2b. list-models
    p_lm = sub.add_parser(
        "list-models",
        help="List all dynamically registered closure/physics models from ModelRegistry.",
    )
    p_lm.add_argument(
        "--category",
        type=str,
        default=None,
        help="Optional closure category filter (e.g., void_fraction, chf, spacer_grid_loss).",
    )
    p_lm.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON catalog with descriptions, references, and parameter defaults.",
    )

    # 2c. list-presets
    p_lp = sub.add_parser(
        "list-presets",
        help="List available Assembly, Full Core, Coupling, and Spacer Grid presets.",
    )
    p_lp.add_argument(
        "--category",
        type=str,
        default=None,
        help="Optional preset category filter (assemblies, full_cores, couplings, spacer_grids).",
    )
    p_lp.add_argument(
        "--workdir",
        type=str,
        default=None,
        help="Working directory for discovering user presets alongside built-in presets.",
    )
    p_lp.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON preset catalog with geometric/physical metadata.",
    )

    # 3. init
    p_init = sub.add_parser(
        "init",
        help="Generate a template YAML file ready for editing and execution.",
    )
    p_init.add_argument(
        "template",
        nargs="?",
        default="bundles/pwr_3x3",
        help=(
            f"Template name ({', '.join(list_templates().keys())}) "
            "or `banana` to list all templates with descriptions."
        ),
    )
    p_init.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Output file path (if omitted, prints to terminal).",
    )
    p_init.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Overwrite the destination file if it already exists.",
    )

    # 4. examples
    p_examples = sub.add_parser(
        "examples",
        aliases=["example"],
        help="List example YAML files organized by theme in `examples/` (or display one file).",
    )
    p_examples.add_argument(
        "name",
        nargs="?",
        default=None,
        help="Name, thematic ID (e.g., `bundles/pwr_3x3`), or theme to inspect.",
    )

    # 5. schema / banana / help-input
    p_schema = sub.add_parser(
        "schema",
        aliases=["banana", "help-input"],
        help="Inspect valid options, units, and live JSON Schema (with dynamic ModelRegistry enums).",
    )
    p_schema.add_argument(
        "path",
        nargs="?",
        default=None,
        help="Optional dotted path (e.g., `solver.void_model`, `geometry.nozzles.upper.spider`).",
    )
    p_schema.add_argument(
        "--section",
        type=str,
        default=None,
        help="Optional section or dotted path to export (alternative to positional path).",
    )
    p_schema.add_argument(
        "--output",
        choices=["text", "json"],
        default="text",
        help="Output format (`text` for human-readable banana schema, `json` for Draft 2020-12 JSON Schema).",
    )
    p_schema.add_argument(
        "--json",
        action="store_true",
        help="Shorthand for `--output json`.",
    )

    # 6. db / database
    p_db = sub.add_parser(
        "db",
        aliases=["database"],
        help="Inspect modular YAML databases (materials, grids, assemblies, kinetics).",
    )
    p_db.add_argument(
        "section",
        nargs="?",
        default="summary",
        choices=["summary", "materials", "grids", "assemblies", "kinetics"],
        help="Database to inspect: `materials`, `grids`, `assemblies`, `kinetics`, or `summary`.",
    )
    p_db.add_argument(
        "name",
        nargs="?",
        default=None,
        help="Optional entry name to display details and citations.",
    )
    p_db.add_argument(
        "--db-file",
        type=str,
        default=None,
        help="Optional custom YAML file to merge over the default database.",
    )

    # 7. coupling (Wave 5, v0.5.0)
    p_coup = sub.add_parser(
        "coupling",
        help="Multiphysics coupling tools (status, preCICE XML, FMI FMU, GCI).",
    )
    coup_sub = p_coup.add_subparsers(dest="coupling_action", metavar="ACTION")
    p_cstatus = coup_sub.add_parser("status", help="Show registered coupling adapters and optional dependency availability.")
    p_cstatus.add_argument("--json", action="store_true", help="Emit machine-readable JSON status.")

    p_pcfg = coup_sub.add_parser("precice-config", help="Generate `precice-config.xml` (v3).")
    p_pcfg.add_argument(
        "scenario",
        choices=[
            "openfoam_subchannel",
            "offbeat_subchannel",
            "three_way_openfoam_subchannel_offbeat",
            "four_way_openmc_openfoam_subchannel_offbeat",
        ],
    )
    p_pcfg.add_argument("-o", "--output", type=str, default=None, help="Output XML file.")
    p_pcfg.add_argument("--time-window", type=float, default=0.1)
    p_pcfg.add_argument("--max-time", type=float, default=1.0)

    p_fmu = coup_sub.add_parser("export-fmu", help="Export FMI 2.0 CS `.fmu` package.")
    p_fmu.add_argument("input_file", type=str, help="Base YAML input file for the case.")
    p_fmu.add_argument("-o", "--output", type=str, required=True, help="Output `.fmu` path.")
    p_fmu.add_argument("--inlet-bc", choices=["enthalpy", "temperature"], default="enthalpy")
    p_fmu.add_argument("--model-name", type=str, default="PySubchannelFMU")
    p_fmu.add_argument("--pythonfmu", action="store_true", help="Build using `pythonfmu` (lazy).")

    p_man = coup_sub.add_parser("fmi-manifest", help="Display SI variables or `modelDescription.xml`.")
    p_man.add_argument("--xml", action="store_true", help="Print `modelDescription.xml`.")
    p_man.add_argument("--inlet-bc", choices=["enthalpy", "temperature"], default="enthalpy")
    p_man.add_argument("--model-name", type=str, default="PySubchannelFMU")

    p_gci = coup_sub.add_parser("gci-demo", help="3-mesh GCI demonstration (Vieira et al., 2020).")
    p_gci.add_argument("--n-z", type=str, default="6,12,24", help="Three axial resolutions (e.g., 6,12,24).")

    p_omc = coup_sub.add_parser(
        "openmc",
        help="Prepare single-file OpenMC inputs and run coupled/isothermal/depletion simulation.",
    )
    p_omc.add_argument("input_file", type=str, help="Path to single-file YAML case.")
    omc_grp = p_omc.add_mutually_exclusive_group()
    omc_grp.add_argument("--run", action="store_true", help="Override run_immediately and execute now.")
    omc_grp.add_argument("--prepare-only", action="store_true", help="Prepare OpenMC files only.")
    p_omc.add_argument("--mode", choices=["coupled", "isothermal"], default=None)
    p_omc.add_argument("--backend", choices=["auto", "docker", "native", "lib", "surrogate"], default=None)
    p_omc.add_argument("--workdir", type=str, default=None)
    p_omc.add_argument("-o", "--output-dir", type=str, default=None)
    p_omc.add_argument("--nuclear-data", type=str, default=None)
    p_omc.add_argument("--docker-image", type=str, default=None)
    p_omc.add_argument("--threads", type=int, default=None)
    p_omc.add_argument("--mpi", action="store_true", help="Run OpenMC transport with OpenMPI (`mpirun`).")
    p_omc.add_argument("--np", type=int, default=None, help="Number of MPI ranks for OpenMC transport.")
    p_omc.add_argument("--hostfile", type=str, default=None, help="OpenMPI `--hostfile` for OpenMC.")
    p_omc.add_argument("--map-by", type=str, default=None, help="OpenMPI `--map-by` for OpenMC.")
    p_omc.add_argument("--bind-to", type=str, default=None, help="OpenMPI `--bind-to` for OpenMC.")
    p_omc.add_argument("--oversubscribe", action="store_true", help="Pass `--oversubscribe` to OpenMPI.")
    p_omc.add_argument("--wsl-distro", type=str, default=None, help="WSL distro for OpenMPI on Windows.")
    p_omc.add_argument("-q", "--quiet", action="store_true")

    # 8. dakota (Universal Dakota Optimization Plugin, v0.5.7)
    p_dak = sub.add_parser(
        "dakota",
        help="Universal Dakota optimization (pretest, run, deck, init, driver).",
    )
    dak_sub = p_dak.add_subparsers(dest="dakota_action", metavar="ACTION")

    p_dk_pre = dak_sub.add_parser("pretest", help="Run pre-test evaluation and resource estimate.")
    p_dk_pre.add_argument("case", type=str, help="Study YAML or SimulationInput YAML with `dakota:` block.")
    p_dk_pre.add_argument("--probe", action="store_true", help="Run 1–2 live timed probe evaluation(s).")
    p_dk_pre.add_argument("--n-probe", type=int, default=1)
    p_dk_pre.add_argument("--method", type=str, default=None)
    p_dk_pre.add_argument("--engine", type=str, default=None)
    p_dk_pre.add_argument("--workers", type=int, default=None)
    p_dk_pre.add_argument("--output-dir", type=str, default=None)
    p_dk_pre.add_argument("--out-json", type=str, default=None)
    p_dk_pre.add_argument("--wsl-distro", type=str, default=None)
    p_dk_pre.add_argument("--dakota-exe", type=str, default=None)

    p_dk_run = dak_sub.add_parser("run", help="Run an optimization or parametric study.")
    p_dk_run.add_argument("case", type=str, help="Study YAML or SimulationInput YAML with `dakota:` block.")
    p_dk_run.add_argument("--method", type=str, default=None)
    p_dk_run.add_argument("--engine", type=str, default=None)
    p_dk_run.add_argument("--samples", type=int, default=None)
    p_dk_run.add_argument("--workers", type=int, default=None)
    p_dk_run.add_argument("--seed", type=int, default=None)
    p_dk_run.add_argument("--artifact-policy", type=str, default=None)
    p_dk_run.add_argument("--resume", action="store_true")
    p_dk_run.add_argument("--pareto-selection", type=str, default=None)
    p_dk_run.add_argument("-o", "--output-dir", type=str, default=None)
    p_dk_run.add_argument("--workdir", type=str, default=None)
    p_dk_run.add_argument("--out-pareto", type=str, default=None)
    p_dk_run.add_argument("--wsl-distro", type=str, default=None)
    p_dk_run.add_argument("--dakota-exe", type=str, default=None)
    p_dk_run.add_argument("--mpi", action="store_true", help="Distribute evaluations via OpenMPI (`mpi4py`).")
    p_dk_run.add_argument("--np", type=int, default=None, help="Number of OpenMPI ranks for distributed study.")
    p_dk_run.add_argument("--mpi-launch", action="store_true", help="Auto-launch Dakota/native study under OpenMPI.")
    p_dk_run.add_argument("--threads-per-worker", type=int, default=None, help="Numba threads per evaluation worker/rank.")
    p_dk_run.add_argument("--hostfile", type=str, default=None, help="OpenMPI `--hostfile` for distributed campaign.")
    p_dk_run.add_argument("--oversubscribe", action="store_true", help="Pass `--oversubscribe` to OpenMPI.")

    p_dk_deck = dak_sub.add_parser("deck", help="Generate a Dakota `.in` input deck.")
    p_dk_deck.add_argument("case", type=str)
    p_dk_deck.add_argument("-o", "--output", type=str, default=None)
    p_dk_deck.add_argument("--method", type=str, default=None)
    p_dk_deck.add_argument("--samples", type=int, default=None)
    p_dk_deck.add_argument("--workers", type=int, default=None)
    p_dk_deck.add_argument("--seed", type=int, default=None)

    p_dk_init = dak_sub.add_parser("init", help="Generate a starter standalone Dakota study YAML.")
    p_dk_init.add_argument("template", nargs="?", default="bundle_linked", choices=["bundle_linked", "core", "transient", "openmc"])
    p_dk_init.add_argument("-o", "--output", type=str, default=None)

    p_dk_drv = dak_sub.add_parser("driver", help="Dakota fork analysis_driver mode.")
    p_dk_drv.add_argument("--case", type=str, required=True)
    p_dk_drv.add_argument("params_file", type=str)
    p_dk_drv.add_argument("results_file", type=str)

    p_ga = sub.add_parser(
        "grid-analyzer",
        aliases=["grids"],
        help="Spacer Grid Analyzer (experimental database, model benchmark, and YAML export).",
    )
    ga_sub = p_ga.add_subparsers(dest="ga_action", required=True)
    p_ga_bm = ga_sub.add_parser("benchmark", help="Benchmark pressure-loss / HTC / SFI models against the database.")
    p_ga_bm.add_argument(
        "--category",
        choices=["Pressure Loss (K_SG)", "Heat Transfer (Nu/Nu0)", "Mixing Decay (SFI)"],
        default="Pressure Loss (K_SG)",
    )
    p_ga_bm.add_argument(
        "--origin",
        choices=["All", "Published Literature (Extracted)", "Synthetic (Literature-Calibrated)"],
        default="Published Literature (Extracted)",
    )
    p_ga_bm.add_argument("--source", choices=["All", "Experimental", "CFD"], default="All")

    p_ga_ls = ga_sub.add_parser("list", help="List unique grids from the experimental/CFD spacer-grid database.")
    p_ga_ls.add_argument("--origin", default="Published Literature (Extracted)")
    p_ga_ls.add_argument("--source", default="All")

    p_ga_exp = ga_sub.add_parser("export-yaml", help="Generate a PySubchannel `spacer_grids:` YAML snippet for a grid.")
    p_ga_exp.add_argument("--grid-id", type=str, default=None, help="Database grid_id (e.g., LIT_NAV2011_EXP25).")
    p_ga_exp.add_argument("--alpha", type=float, default=0.22, help="Structural blockage ratio alpha [-].")
    p_ga_exp.add_argument("--vane-angle", type=float, default=25.0, help="Mixing vane angle [deg] (0 for no vanes).")
    p_ga_exp.add_argument("--vane-area", type=float, default=0.12, help="Projected vane area ratio Av/Af [-].")
    p_ga_exp.add_argument("--strap-height-mm", type=float, default=40.0, help="Strap height [mm].")
    p_ga_exp.add_argument("--loss-model", type=str, default="chun_oh_in")
    p_ga_exp.add_argument("--mixing-model", type=str, default="angle_dependent")

    # 10. parallel (Local & OpenMPI diagnostics + HPC job-script generator)
    p_par = sub.add_parser(
        "parallel",
        help="Inspect local threading / OpenMPI / WSL capabilities and generate HPC job scripts.",
    )
    par_sub = p_par.add_subparsers(dest="parallel_action", metavar="ACTION")

    p_par_info = par_sub.add_parser("info", help="Show CPU, Numba, `mpi4py`, `mpirun`/`srun`, and WSL OpenMPI availability.")
    p_par_info.add_argument("--wsl-distro", type=str, default=None)
    p_par_info.add_argument("--json", action="store_true", help="Emit machine-readable JSON diagnostics.")

    p_par_job = par_sub.add_parser("job-script", help="Generate a SLURM, PBS, or OpenMPI batch submission script.")
    p_par_job.add_argument("input_file", type=str, help="YAML case file to execute in the job script.")
    p_par_job.add_argument("--scheduler", choices=["slurm", "pbs", "openmpi"], default="slurm")
    p_par_job.add_argument("--nodes", type=int, default=1)
    p_par_job.add_argument("--ntasks-per-node", type=int, default=4)
    p_par_job.add_argument("--threads", type=int, default=1, help="OpenMP/Numba threads per MPI rank.")
    p_par_job.add_argument("--walltime", type=str, default="01:00:00")
    p_par_job.add_argument("--partition", type=str, default=None, help="Cluster partition/queue name.")
    p_par_job.add_argument("--job-name", type=str, default=None)
    p_par_job.add_argument("--hostfile", type=str, default=None)
    p_par_job.add_argument("--map-by", type=str, default=None)
    p_par_job.add_argument("--bind-to", type=str, default=None)
    p_par_job.add_argument("--oversubscribe", action="store_true")
    p_par_job.add_argument("--vtk-distributed", action="store_true")
    p_par_job.add_argument("-o", "--output", type=str, default=None, help="Output script path (default: stdout).")

    return parser


def _format_db_output(section: str, name: str | None, db_file: str | None) -> str:
    lines: list[str] = []
    if section == "summary":
        mdb = MaterialDatabase.default()
        gdb = SpacerGridDatabase.default()
        adb = AssemblyDatabase.default()
        kdb = KineticsDatabase.default()
        lines.append("=== Modular YAML Databases — PySubchannel ===")
        lines.append(f"  • materials  ({len(mdb.list_names())} materials, {len(mdb.list_fuel_rod_presets())} fuel-rod presets)")
        lines.append(f"  • grids      ({len(gdb.list_templates())} templates, {len(gdb.list_banks())} axial banks, Chun & Oh 1998 / In et al. 2002)")
        lines.append(f"  • assemblies ({len(adb.list_names())} PWR arrangements / experimental bundles)")
        lines.append(f"  • kinetics   ({len(kdb.list_delayed_presets())} PKE presets, {len(kdb.list_decay_presets())} decay-heat presets)")
        lines.append("")
        lines.append("Use `pysubchannel db materials|grids|assemblies|kinetics [name]` to audit values.")
        return "\n".join(lines)

    if section == "materials":
        mdb = MaterialDatabase.load(db_file)
        if name is not None:
            mat = mdb.get(name)
            tc = mat.thermal_conductivity
            lines.append(f"=== Material: {mat.name} ({mat.display_name}) ===")
            lines.append(f"  Category       : {mat.category}")
            lines.append(f"  k(T) law       : {tc.law}  (valid in [{tc.t_min:.1f}, {tc.t_max:.1f}] K)")
            lines.append(f"  k(600 K)       : {mat.conductivity(600.0):.4f} W/(m·K)")
            lines.append(f"  k(1200 K)      : {mat.conductivity(1200.0):.4f} W/(m·K)")
            lines.append(f"  rho_ref / cp   : {mat.density_ref:.1f} kg/m³ | {mat.cp_ref:.1f} J/(kg·K)")
            lines.append(f"  alpha_linear   : {mat.alpha_linear:.3e} 1/K")
            lines.append(f"  Source         : {mat.citation}")
            return "\n".join(lines)
        lines.append("=== Solid Materials Database (`materials.yaml`) ===")
        for mname in mdb.list_names():
            mat = mdb.get(mname)
            lines.append(
                f"  • {mname:<15} [{mat.category:<10}] law={mat.thermal_conductivity.law:<20} "
                f"k(600K)={mat.conductivity(600.0):6.2f} W/(m·K) | {mat.display_name}"
            )
        lines.append("")
        lines.append("Fuel-rod presets:")
        for pname in mdb.list_fuel_rod_presets():
            pr = mdb.get_fuel_rod_preset(pname)
            lines.append(
                f"  • {pname:<22} r_f={pr.r_fuel * 1e3:.3f} mm, r_ci={pr.r_clad_inner * 1e3:.3f} mm, "
                f"r_co={pr.r_clad_outer * 1e3:.3f} mm ({pr.fuel_material} / {pr.clad_material})"
            )
        return "\n".join(lines)

    if section == "grids":
        gdb = SpacerGridDatabase.load(db_file)
        if name is not None:
            rec = gdb.get_template(name)
            lines.append(f"=== Grid Template: {rec.name} ===")
            lines.append(f"  Description : {rec.description}")
            lines.append(f"  Source      : {rec.citation}")
            for fk, fv in rec.fields.items():
                lines.append(f"  {fk:<26}: {fv}")
            return "\n".join(lines)
        lines.append("=== Spacer Grids Database (`spacer_grids.yaml`) ===")
        lines.append("Drag Coefficients C_d (Chun & Oh 1998; In et al. 2002):")
        for comp, shapes in gdb.list_drag_table().items():
            pairs = ", ".join(f"{sh}={cd:.2f}" for sh, cd in shapes.items())
            lines.append(f"  • {comp:<12}: {pairs}")
        lines.append("")
        lines.append("Grid templates:")
        for tname in gdb.list_templates():
            rec = gdb.get_template(tname)
            lines.append(f"  • {tname:<24} — {rec.description}")
        lines.append("")
        lines.append("Standard axial banks:")
        for bname in gdb.list_banks():
            bk = gdb.get_bank(bname)
            lines.append(f"  • {bname:<24} ({len(bk.entries) or bk.default_n_grids} grids) — {bk.description}")
        return "\n".join(lines)

    if section == "assemblies":
        adb = AssemblyDatabase.load(db_file)
        if name is not None:
            a = adb.get(name)
            lines.append(f"=== Fuel Assembly / Bundle: {a.name} ===")
            lines.append(f"  Description    : {a.description}")
            lines.append(f"  Lattice        : {a.n_rods}x{a.n_rods} | P={a.pitch * 1e3:.2f} mm | d={a.rod_diameter * 1e3:.2f} mm | H={a.height:.3f} m")
            lines.append(f"  Guide tubes    : {len(a.guide_tube_positions)} (d_gt={a.guide_tube_diameter * 1e3:.2f} mm)")
            lines.append(f"  Source         : {a.citation}")
            return "\n".join(lines)
        lines.append("=== Fuel Assemblies Database (`assemblies.yaml`) ===")
        for aname in adb.list_names():
            a = adb.get(aname)
            lines.append(
                f"  • {aname:<22} {a.n_rods:2d}x{a.n_rods:<2d} P={a.pitch * 1e3:5.2f} mm "
                f"d={a.rod_diameter * 1e3:5.2f} mm H={a.height:5.3f} m — {a.description}"
            )
        return "\n".join(lines)

    if section == "kinetics":
        kdb = KineticsDatabase.load(db_file)
        if name is not None:
            if name in kdb.list_delayed_presets():
                dp = kdb.get_delayed_preset(name)
                lines.append(f"=== Point Kinetics (Delayed Neutrons): {dp.name} ===")
                lines.append(f"  Name      : {dp.display_name}")
                lines.append(f"  beta_eff  : {dp.beta_total:.6f} ({dp.beta_total * 1e5:.1f} pcm)")
                lines.append(f"  Lambda    : {dp.lambda_gen:.3e} s")
                lines.append(f"  Groups    : {len(dp.beta_i)}")
                for i, (b, lam) in enumerate(zip(dp.beta_i, dp.lambda_i, strict=True), start=1):
                    lines.append(f"    g{i}: beta={b:.6e}, lambda={lam:.5f} 1/s")
                lines.append(f"  Source    : {dp.citation}")
                return "\n".join(lines)
            dh = kdb.get_decay_preset(name)
            lines.append(f"=== Decay Heat: {dh.name} ===")
            lines.append(f"  Name      : {dh.display_name}")
            lines.append(f"  Groups    : {len(dh.lambda_s_inv)} | Q_fiss={dh.q_fission_mev:.1f} MeV")
            lines.append(f"  Source    : {dh.citation}")
            return "\n".join(lines)
        lines.append("=== 0D Kinetics & Decay Heat Database (`kinetics.yaml`) ===")
        lines.append("Delayed neutron presets (6 groups):")
        for kname in kdb.list_delayed_presets():
            dp = kdb.get_delayed_preset(kname)
            lines.append(
                f"  • {kname:<24} beta_eff={dp.beta_total * 1e5:5.1f} pcm  Lambda={dp.lambda_gen:.2e} s — {dp.display_name}"
            )
        lines.append("")
        lines.append("Decay-heat presets:")
        for dname in kdb.list_decay_presets():
            dh = kdb.get_decay_preset(dname)
            lines.append(
                f"  • {dname:<28} ({len(dh.lambda_s_inv):2d} groups) — {dh.display_name}"
            )
        lines.append("")
        lines.append("Actinides (U-238 capture):")
        act = kdb.actinides
        lines.append(
            f"  • U-239  : lambda={act.lambda_u239:.3e} 1/s, E={act.energy_u239_mev:.3f} MeV"
        )
        lines.append(
            f"  • Np-239 : lambda={act.lambda_np239:.3e} 1/s, E={act.energy_np239_mev:.3f} MeV "
            f"(default R = {act.default_capture_ratio:.2f})"
        )
        return "\n".join(lines)

    raise ValueError(f"Unknown database section: {section!r}")


def _handle_coupling_cli(args: argparse.Namespace) -> int:
    from pysubchannel.coupling.base import get_coupling_availability
    from pysubchannel.coupling.fmi import (
        FMU_VARIABLES,
        export_fmu,
        generate_model_description_xml,
    )
    from pysubchannel.coupling.precice import generate_precice_config_xml
    from pysubchannel.coupling.registry import CouplingRegistry

    act = getattr(args, "coupling_action", None)
    if act == "status" or act is None:
        avail = get_coupling_availability()
        adapters = CouplingRegistry.to_catalog_dict()
        if getattr(args, "json", False):
            _emit_json(
                {
                    "status": "ok",
                    "pysubchannel_version": __version__,
                    "adapters": adapters,
                    "dependencies": avail,
                }
            )
            return 0
        print(f"=== Multiphysics Coupling — PySubchannel v{__version__} ===")
        print("Registered adapters (`src/pysubchannel/coupling/`):")
        for ad in adapters:
            deps = ", ".join(ad["optional_dependencies"]) if ad["optional_dependencies"] else "none (built-in)"
            mark = "READY" if ad["available"] else "missing optional dep"
            print(f"  • {ad['name']:<10} [{ad['domain']:<14}] ({mark}; deps: {deps}) — {ad['display_name']}")
        print("")
        print("Optional Python packages:")
        for pkg, ok in avail.items():
            mark = "INSTALLED" if ok else "missing (mock/lazy)"
            print(f"  • {pkg:<12}: {mark}")
        print("")
        print("Unified contract: CouplableThermalHydraulics / SubchannelSession (strict SI)")
        print("Install optional extras via: pip install -e \".[coupling]\"")
        return 0

    if act == "precice-config":
        xml_text = generate_precice_config_xml(
            args.scenario,
            time_window_size=float(args.time_window),
            max_time=float(args.max_time),
        )
        if args.output:
            dst = Path(args.output)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(xml_text, encoding="utf-8")
            print(f"preCICE config saved to: {dst.resolve()}")
        else:
            print(xml_text, end="")
        return 0

    if act == "export-fmu":
        out = export_fmu(
            args.input_file,
            args.output,
            inlet_bc_type=args.inlet_bc,
            model_name=args.model_name,
            build_with_pythonfmu=bool(args.pythonfmu),
        )
        print(f"FMU exported to: {out.resolve()}")
        return 0

    if act == "fmi-manifest":
        if args.xml:
            print(
                generate_model_description_xml(
                    args.model_name, inlet_bc_type=args.inlet_bc
                ),
                end="",
            )
            return 0
        print("=== FMI 2.0 CS Manifest — SI Variables ===")
        for v in FMU_VARIABLES:
            print(
                f"  vr={v.value_reference:<3} {v.causality:<9} {v.name:<22} [{v.unit:<5}] — {v.description}"
            )
        return 0

    if act == "gci-demo":
        import numpy as np

        from pysubchannel.backends.base import SolverConfig
        from pysubchannel.core.builders import PWRAssembly
        from pysubchannel.core.properties import build_analytic_pwr_table
        from pysubchannel.coupling.common.relaxation import RelaxationConfig
        from pysubchannel.coupling.common.uncertainty import run_gci_discretization_study
        from pysubchannel.coupling.openmc import (
            OpenMCCoupler,
            OpenMCCouplingConfig,
            SurrogateNeutronicsDriver,
        )
        from pysubchannel.session import SubchannelSession

        levels = [int(x.strip()) for x in str(args.n_z).split(",") if x.strip()]
        if len(levels) != 3:
            print("Error: --n-z requires exactly 3 comma-separated integers (e.g., 6,12,24).", file=sys.stderr)
            return 2
        fluid = build_analytic_pwr_table(constant_properties=False)

        def _run_lvl(nz: int) -> dict[str, object]:
            assy = PWRAssembly(n_rods=2, pitch=12.6e-3, rod_diameter=9.5e-3, height=3.66, n_z=nz)
            sess = SubchannelSession.from_assembly(
                assy, fluid, config=SolverConfig(max_outer_iter=150, tol_pressure=1e-9, tol_enthalpy=1e-9)
            )
            m_in = 3200.0 * sess.geom.area
            h_in = np.full(sess.geom.n_ch, 1.28e6, dtype=np.float64)
            sess.set_inlet_bc(m_in, h_in, pressure_out=15.5e6)
            p_tot = 4.0 * 20.0e3 * 3.66
            drv = SurrogateNeutronicsDriver(nz, sess.geom.n_ch, z_nodes=sess.geom.z_nodes, total_power_w=p_tot)
            cpl = OpenMCCoupler(
                sess,
                drv,
                OpenMCCouplingConfig(
                    total_power_w=p_tot,
                    relaxation=RelaxationConfig(scheme="aitken", omega=0.5),
                    max_iterations=15,
                    tol_power=1.0e-4,
                ),
            )
            res = cpl.run_steady()
            return {
                "scalars": {
                    "k_eff": float(res.k_eff or 0.0),
                    "delta_p_core_pa": float(sess.get_system_response()["delta_p_core"]),
                    "t_out_k": float(sess.get_system_response()["t_out_mixed"]),
                }
            }

        rep = run_gci_discretization_study(_run_lvl, levels, domain_length=3.66)
        print(f"=== GCI Study (Vieira et al., 2020) — meshes {levels} ===")
        for name, sc in rep.scalars.items():
            print(
                f"  • {name:<16}: fine={sc.phi_fine:.6g}  ext={sc.phi_ext_21:.6g}  "
                f"p={sc.apparent_order_p:.2f}  GCI={sc.gci_fine_21 * 100:.3f}%  ({sc.convergence_type})"
            )
        return 0

    if act == "openmc":
        from pysubchannel.coupling.openmc.cli import run_openmc_cli_args

        return run_openmc_cli_args(args)

    return 2


def _emit_json(payload: Any) -> None:
    """Print deterministic, NaN-safe JSON to stdout."""
    print(json.dumps(_sanitize_json(payload), indent=2, ensure_ascii=False))


def _format_pydantic_loc(loc: Sequence[Any]) -> str:
    """Format a Pydantic error `loc` tuple into a dotted/indexed field path."""
    parts: list[str] = []
    for seg in loc:
        if isinstance(seg, int):
            if parts:
                parts[-1] = f"{parts[-1]}[{seg}]"
            else:
                parts.append(f"[{seg}]")
        else:
            parts.append(str(seg))
    return ".".join(parts)


def _format_structured_errors(exc: BaseException) -> list[dict[str, Any]]:
    """Convert any validation or runtime exception into a uniform JSON error list."""
    if isinstance(exc, InputValidationError):
        return [
            {
                "path": issue.path,
                "line": issue.line,
                "reason": issue.reason,
                "received": _sanitize_json(issue.received),
                "expected": list(issue.expected_lines),
                "suggestion": issue.suggestion,
            }
            for issue in exc.issues
        ]
    try:
        from pydantic import ValidationError

        if isinstance(exc, ValidationError):
            out: list[dict[str, Any]] = []
            for err in exc.errors():
                out.append(
                    {
                        "path": _format_pydantic_loc(err.get("loc", ())),
                        "line": None,
                        "reason": str(err.get("msg", "")),
                        "received": _sanitize_json(err.get("input")),
                        "expected": [],
                        "suggestion": None,
                        "type": str(err.get("type", "")),
                    }
                )
            return out
    except ImportError:
        pass
    return [
        {
            "path": "",
            "line": None,
            "reason": str(exc),
            "received": None,
            "expected": [],
            "suggestion": None,
        }
    ]


def _handle_list_models_cli(args: argparse.Namespace) -> int:
    ModelRegistry.ensure_discovered()
    all_cats = list(ModelRegistry.list_categories())
    req_cat = args.category.strip().lower() if args.category else None
    if req_cat is not None and req_cat not in all_cats:
        msg = f"Unknown closure category '{args.category}'. Available categories: {all_cats}."
        if args.json:
            _emit_json(
                {
                    "status": "error",
                    "error": msg,
                    "available_categories": all_cats,
                }
            )
        else:
            print(msg, file=sys.stderr)
        return 2

    catalog = ModelRegistry.to_catalog_dict(req_cat)
    if args.json:
        _emit_json(
            {
                "status": "ok",
                "pysubchannel_version": __version__,
                "categories": list(catalog.keys()),
                "models": catalog,
            }
        )
        return 0

    print(f"=== Registered Physics & Closure Models — PySubchannel v{__version__} ===")
    for cat, items in catalog.items():
        print(f"\n[{cat}] ({len(items)} models)")
        for m in items:
            def_tag = " [default]" if m.get("default") else ""
            ref_tag = f" ({m['reference']})" if m.get("reference") else ""
            print(f"  • {m['name']:<26}{def_tag} — {m['display_name']}{ref_tag}")
            print(f"    {m['description']}")
            params = m.get("params_schema") or []
            if params:
                p_str = ", ".join(
                    f"{p['name']}={p['default']}{' ' + p['unit'] if p.get('unit') else ''}"
                    for p in params
                )
                print(f"    Params: {p_str}")
    return 0


def _handle_list_presets_cli(args: argparse.Namespace) -> int:
    from pysubchannel.config.presets import PresetManager

    workdir = Path(args.workdir).resolve() if args.workdir else Path.cwd().resolve()
    pm = PresetManager(workdir)
    gdb = SpacerGridDatabase.default()

    alias_map = {
        "assembly": "assemblies",
        "assemblies": "assemblies",
        "full_core": "full_cores",
        "full_cores": "full_cores",
        "core": "full_cores",
        "cores": "full_cores",
        "coupling": "couplings",
        "couplings": "couplings",
        "grid": "spacer_grids",
        "grids": "spacer_grids",
        "spacer_grid": "spacer_grids",
        "spacer_grids": "spacer_grids",
    }
    valid_cats = ("assemblies", "full_cores", "couplings", "spacer_grids")

    req_cat: str | None = None
    if args.category:
        key = args.category.strip().lower().replace("-", "_")
        if key not in alias_map:
            msg = f"Unknown preset category '{args.category}'. Expected one of {list(valid_cats)}."
            if args.json:
                _emit_json({"status": "error", "error": msg, "available_categories": list(valid_cats)})
            else:
                print(msg, file=sys.stderr)
            return 2
        req_cat = alias_map[key]

    target_cats = (req_cat,) if req_cat is not None else valid_cats
    presets_out: dict[str, list[dict[str, Any]]] = {}
    for cat in target_cats:
        if cat == "spacer_grids":
            banks: list[dict[str, Any]] = []
            for bname in gdb.list_banks():
                bk = gdb.get_bank(bname)
                banks.append(
                    {
                        "id": bname,
                        "name": bname,
                        "category": "spacer_grids",
                        "description": bk.description,
                        "n_grids": len(bk.entries) or bk.default_n_grids,
                        "source": "builtin",
                        "is_builtin": True,
                    }
                )
            presets_out["spacer_grids"] = banks
        else:
            presets_out[cat] = pm.list_presets(cat)

    if args.json:
        _emit_json(
            {
                "status": "ok",
                "pysubchannel_version": __version__,
                "workdir": str(workdir),
                "presets": presets_out,
            }
        )
        return 0

    print(f"=== Available Presets — PySubchannel v{__version__} (workdir: {workdir}) ===")
    for cat, items in presets_out.items():
        print(f"\n[{cat}] ({len(items)} presets)")
        for item in items:
            src_tag = f"[{item.get('source', 'builtin')}]"
            extra_parts: list[str] = []
            if "n_rods" in item:
                extra_parts.append(f"{item['n_rods']}x{item['n_rods']}")
            if "active_height_m" in item:
                extra_parts.append(f"H={item['active_height_m']:.3f} m")
            if "coolant_type" in item:
                extra_parts.append(f"coolant={item['coolant_type']}")
            if "engine" in item:
                extra_parts.append(f"engine={item['engine']}")
            if "n_grids" in item:
                extra_parts.append(f"{item['n_grids']} grids")
            extra_s = f" ({', '.join(extra_parts)})" if extra_parts else ""
            print(f"  • {item['id']:<28} {src_tag:<9}{extra_s} — {item.get('description', '')}")
    return 0


def _handle_schema_cli(args: argparse.Namespace) -> int:
    target = args.section if args.section is not None else args.path
    as_json = bool(args.json or args.output == "json")
    if not as_json:
        print(describe_schema(target))
        return 0
    try:
        schema_doc = export_input_json_schema(target)
    except KeyError as exc:
        _emit_json(
            {
                "status": "error",
                "error": str(exc),
                "available_sections": sorted(TOP_LEVEL_SCHEMA.keys()),
            }
        )
        return 2
    _emit_json(schema_doc)
    return 0


def _handle_validate_cli(args: argparse.Namespace) -> int:
    from pysubchannel.config.resolver import resolve_input_mapping

    src_path = Path(args.input_file)
    eff_workdir = Path(args.workdir).resolve() if args.workdir else Path.cwd().resolve()
    presets_merged: list[str] = []
    warnings_out: list[str] = []

    try:
        if not src_path.is_file():
            # Triggers canonical InputValidationError with friendly diagnostics
            SimulationInput.from_file(src_path)

        raw_text = src_path.read_text(encoding="utf-8")
        try:
            raw_doc = yaml.safe_load(raw_text)
        except yaml.YAMLError:
            # Delegate to SimulationInput.from_file for exact line-tracked YAML error
            SimulationInput.from_file(src_path)
            raw_doc = None

        use_resolver = isinstance(raw_doc, Mapping) and (
            any(raw_doc.get(k) is not None for k in _MODULAR_PRESET_KEYS)
            or (
                isinstance(raw_doc.get("geometry"), Mapping)
                and raw_doc["geometry"].get("assembly_presets") is not None
            )
        )
        if use_resolver:
            assert isinstance(raw_doc, Mapping)
            resolved = resolve_input_mapping(
                raw_doc,
                workdir=eff_workdir,
                base_dir=src_path.resolve().parent,
            )
            presets_merged = list(resolved.presets_merged)
            warnings_out = list(resolved.warnings)
            sim = SimulationInput.from_dict(
                resolved.merged_dict,
                source_name=src_path,
                base_dir=src_path.resolve().parent,
            )
        else:
            sim = SimulationInput.from_file(src_path)
            if isinstance(raw_doc, Mapping) and raw_doc.get("preset"):
                presets_merged.append(f"base:{raw_doc['preset']}")

        mesh_info: dict[str, Any] | None = None
        if args.check_build:
            built = build_simulation(sim)
            geom = built.session.geom
            mesh_info = {
                "n_ch": geom.n_ch,
                "n_gap": geom.n_gap,
                "n_z": geom.n_z,
                "height_m": float(geom.z_nodes[-1] - geom.z_nodes[0]),
                "fluid_source": built.actual_fluid_source,
            }

        if args.json:
            payload: dict[str, Any] = {
                "status": "ok",
                "input_file": str(src_path.resolve()),
                "case_name": sim.case.name,
                "mode": sim.mode,
                "is_transient": bool(sim.transient is not None and sim.transient.enabled),
                "presets_merged": presets_merged,
                "warnings": warnings_out,
                "operating": {
                    "pressure_out_pa": float(sim.operating.pressure_out),
                    "t_inlet_k": float(sim.operating.t_inlet),
                },
            }
            if mesh_info is not None:
                payload["mesh"] = mesh_info
            _emit_json(payload)
        elif mesh_info is not None:
            print(
                f"[OK] Valid file and mesh built successfully: '{sim.case.name}' "
                f"(mode={sim.mode}, channels={mesh_info['n_ch']}, gaps={mesh_info['n_gap']}, "
                f"planes={mesh_info['n_z']}, fluid={str(mesh_info['fluid_source']).upper()})."
            )
        else:
            print(
                f"[OK] Valid input file: '{sim.case.name}' "
                f"(mode={sim.mode}, P_out={sim.operating.pressure_out * 1e-6:.3f} MPa, "
                f"T_in={sim.operating.t_inlet - 273.15:.2f} °C)."
            )
        return 0
    except Exception as exc:  # noqa: BLE001
        if args.json:
            _emit_json(
                {
                    "status": "error",
                    "input_file": str(src_path),
                    "errors": _format_structured_errors(exc),
                }
            )
        else:
            print(str(exc), file=sys.stderr)
        return 2


def _build_run_summary_payload(
    *,
    status: str,
    run_name: str,
    run_number: str,
    case_name: str,
    mode: str,
    is_transient: bool,
    wall_time_s: float,
    source_input: Path,
    resolved_input: Path,
    log_file: Path | None,
    summary_json: Path | None,
    output_dir: Path,
    presets_merged: Sequence[str],
    warnings: Sequence[str],
    result: SimulationRunResult | None = None,
    error: str | None = None,
    errors: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble the compact `RUN_NAME_XXXX_summary.json` contract."""
    payload: dict[str, Any] = {
        "status": status,
        "pysubchannel_version": __version__,
        "run_name": run_name,
        "run_number": run_number,
        "case_name": case_name,
        "mode": mode,
        "is_transient": is_transient,
        "wall_time_s": round(float(wall_time_s), 6),
        "error": error,
        "presets_merged": list(presets_merged),
        "warnings": list(warnings),
        "paths": {
            "source_input": str(source_input),
            "resolved_input": str(resolved_input),
            "log_file": str(log_file) if log_file is not None else None,
            "summary_json": str(summary_json) if summary_json is not None else None,
            "output_dir": str(output_dir),
            "exported_files": (
                {k: str(v) for k, v in result.exported_files.items()}
                if result is not None
                else {}
            ),
        },
    }
    if errors is not None:
        payload["errors"] = errors

    if result is not None:
        r = result.report
        geom = result.session.geom
        sys_resp = result.session.get_system_response()
        payload["mesh"] = {
            "n_z": geom.n_z,
            "n_ch": geom.n_ch,
            "n_gap": geom.n_gap,
            "height_m": float(geom.z_nodes[-1] - geom.z_nodes[0]),
            "fluid_source": result.actual_fluid_source,
        }
        payload["convergence"] = {
            "converged": bool(r.converged),
            "iterations": int(r.iterations),
            "res_pressure": float(r.res_pressure),
            "res_enthalpy": float(r.res_enthalpy),
            "mass_balance_error": float(r.mass_balance_error),
            "energy_balance_error": float(r.energy_balance_error),
        }
        if result.timing_summary is not None:
            payload["timing"] = result.timing_summary.to_dict()
        payload["integral_results"] = {
            "delta_p_core_pa": float(r.delta_p_core_pa),
            "delta_p_friction_pa": float(r.delta_p_friction_pa),
            "t_out_mixed_k": float(sys_resp["t_out_mixed"]),
            "h_out_mixed_j_kg": float(sys_resp["h_out_mixed"]),
            "max_t_coolant_out_k": float(r.max_t_coolant_out_k),
            "max_t_clad_outer_k": float(r.max_t_clad_outer_k),
            "max_t_fuel_centerline_k": float(r.max_t_fuel_centerline_k),
            "min_dnbr": (
                float(r.min_dnbr)
                if (math.isfinite(r.min_dnbr) and r.min_dnbr < 1.0e5)
                else None
            ),
            "max_void_fraction": float(r.max_void_fraction),
            "max_velocity_m_s": float(r.max_velocity_m_s),
            "total_power_w": float(r.total_power_w),
            "mass_flow_total_kg_s": float(sys_resp["mass_flow_total"]),
            "all_constraints_satisfied": bool(r.all_constraints_satisfied),
        }
        if result.transient is not None:
            payload["transient"] = result.transient.to_summary_dict()
        if result.benchmark_comparison is not None:
            payload["benchmark"] = dict(result.benchmark_comparison)
    else:
        payload["convergence"] = None
        payload["integral_results"] = None

    return payload


def _apply_cli_parallel_overrides(sim: SimulationInput, args: argparse.Namespace) -> SimulationInput:
    """Apply CLI `--parallel-mode`, `--threads`, `--mpi`, `--np`, etc. onto `SimulationInput`."""
    par = sim.parallel
    mpi = par.mpi

    mode = getattr(args, "parallel_mode", None) or par.mode
    threads = getattr(args, "threads", None)
    eff_threads = par.threads if threads is None else max(int(threads), 1)
    mpi_flag = bool(getattr(args, "mpi", False))
    np_arg = getattr(args, "np", None)
    eff_ranks = mpi.ranks if np_arg is None else max(int(np_arg), 1)
    mpi_enabled = bool(mpi.enabled or mpi_flag or eff_ranks > 1)
    if mpi_enabled and mode == "auto":
        mode = "hybrid" if (eff_threads is not None and eff_threads > 1) else "mpi"

    new_mpi = replace(
        mpi,
        enabled=mpi_enabled,
        ranks=eff_ranks,
        partitioner=getattr(args, "partitioner", None) or mpi.partitioner,
        launcher=getattr(args, "mpi_launcher", None) or mpi.launcher,
        hostfile=getattr(args, "hostfile", None) or mpi.hostfile,
        map_by=getattr(args, "map_by", None) or mpi.map_by,
        bind_to=getattr(args, "bind_to", None) or mpi.bind_to,
        oversubscribe=bool(mpi.oversubscribe or getattr(args, "oversubscribe", False)),
        wsl_distro=getattr(args, "wsl_distro", None) or mpi.wsl_distro,
        auto_launch=bool(mpi.auto_launch or getattr(args, "mpi_launch", False)),
        vtk_distributed=bool(mpi.vtk_distributed or getattr(args, "vtk_distributed", False)),
    )
    new_par = replace(par, mode=mode, threads=eff_threads, mpi=new_mpi)
    eff_solver = replace(
        sim.solver,
        parallel=bool(sim.solver.parallel and new_par.wants_local_threads) if mode != "hybrid" else new_par.wants_local_threads,
        num_threads=new_par.threads,
        threading_layer=new_par.threading_layer,
        min_channels_parallel=new_par.min_channels_parallel,
        min_rods_parallel=new_par.min_rods_parallel,
        guard_blas_threads=new_par.guard_blas_threads,
        mpi_partitioner=new_mpi.partitioner,
    )
    return replace(sim, parallel=new_par, solver=eff_solver)


def _handle_parallel_cli(args: argparse.Namespace) -> int:
    from pysubchannel.backends.parallel import MPIParallelConfig, ParallelConfig
    from pysubchannel.io.parallel_launcher import (
        generate_hpc_job_script,
        get_parallel_environment_report,
    )

    act = getattr(args, "parallel_action", None)
    if act == "info" or act is None:
        rep = get_parallel_environment_report(wsl_distro=getattr(args, "wsl_distro", None))
        if getattr(args, "json", False):
            _emit_json({"status": "ok", "pysubchannel_version": __version__, **rep})
            return 0
        rt = rep["runtime"]
        ln = rep["launchers"]
        print(f"=== Parallel Execution Environment — PySubchannel v{__version__} ===")
        print(f"  CPU cores             : {rt['cpu_count']}")
        print(f"  Numba threads         : {rt['numba_threads_current']} / {rt['numba_threads_max']} (layer: {rt['numba_threading_layer']})")
        print(f"  mpi4py installed      : {'YES' if rt['mpi4py_available'] else 'NO (install: pip install pysubchannel[mpi])'}")
        print(f"  pymetis installed     : {'YES' if rt['pymetis_available'] else 'NO (native BFS/coarse_group partitioner active)'}")
        print(f"  Active MPI job env    : {'YES' if rt['in_mpi_environment'] else 'NO'} (vendor={rt['env_mpi_vendor']}, rank={rt['env_mpi_rank']}/{rt['env_mpi_size']})")
        print(f"  Native mpirun         : {ln['mpirun'] or 'not found'} (flavor: {ln['native_flavor']})")
        print(f"  Native mpiexec / srun : {ln['mpiexec'] or 'not found'} | {ln['srun'] or 'not found'}")
        if ln["wsl_available"]:
            print(f"  Windows WSL OpenMPI   : {'READY' if ln['wsl_openmpi_available'] else 'not found'} ({ln['wsl_mpirun'] or '—'}, flavor: {ln['wsl_flavor']})")
        print(f"  Recommended launcher  : {ln['recommended_launcher']}")
        return 0

    if act == "job-script":
        total_ranks = max(int(args.nodes), 1) * max(int(args.ntasks_per_node), 1)
        mpi_cfg = MPIParallelConfig(
            enabled=True,
            ranks=total_ranks,
            hostfile=args.hostfile,
            map_by=args.map_by,
            bind_to=args.bind_to,
            oversubscribe=bool(args.oversubscribe),
            vtk_distributed=bool(args.vtk_distributed),
        )
        par_cfg = ParallelConfig(mode="hybrid" if int(args.threads) > 1 else "mpi", threads=int(args.threads), mpi=mpi_cfg)
        script = generate_hpc_job_script(
            args.input_file,
            scheduler=args.scheduler,
            nodes=int(args.nodes),
            ntasks_per_node=int(args.ntasks_per_node),
            threads_per_task=int(args.threads),
            walltime=str(args.walltime),
            partition_name=args.partition,
            job_name=args.job_name,
            parallel_cfg=par_cfg,
        )
        if args.output:
            dst = Path(args.output)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(script, encoding="utf-8")
            print(f"HPC job script ({args.scheduler}) saved to: {dst.resolve()}")
        else:
            print(script, end="")
        return 0

    return 2


def _handle_run_cli(args: argparse.Namespace) -> int:
    import os

    from pysubchannel.backends.parallel import (
        detect_mpi_environment,
        get_active_communicator,
    )
    from pysubchannel.config.resolver import compile_resolved_input
    from pysubchannel.io.parallel_launcher import launch_mpi_subprocess
    from pysubchannel.logging_utils.run_logger import RunLogger

    t0 = time.perf_counter()
    as_json = bool(args.json)
    quiet = bool(args.quiet or as_json)
    src_file = Path(args.input_file).resolve()

    if not src_file.is_file():
        try:
            SimulationInput.from_file(src_file)
        except InputValidationError as exc:
            if as_json:
                _emit_json(
                    {
                        "status": "error",
                        "error": str(exc),
                        "errors": _format_structured_errors(exc),
                    }
                )
            else:
                print(str(exc), file=sys.stderr)
            return 2

    # Optional OpenMPI auto-launch when requested outside an active MPI job
    rt_env = detect_mpi_environment()
    if (
        not args.dry_run
        and not rt_env.in_mpi_environment
        and os.environ.get("PYSUBCHANNEL_MPI_LAUNCHED") != "1"
    ):
        want_auto_launch = bool(getattr(args, "mpi_launch", False))
        pre_sim: SimulationInput | None = None
        if not want_auto_launch:
            try:
                raw_doc = yaml.safe_load(src_file.read_text(encoding="utf-8"))
                if isinstance(raw_doc, Mapping):
                    p_sec = raw_doc.get("parallel")
                    if isinstance(p_sec, Mapping):
                        m_sec = p_sec.get("mpi")
                        if isinstance(m_sec, Mapping) and bool(m_sec.get("auto_launch", False)):
                            want_auto_launch = True
            except Exception:
                pass
        if want_auto_launch:
            pre_sim = _apply_cli_parallel_overrides(SimulationInput.from_file(src_file), args)
            n_ranks = max(int(pre_sim.parallel.mpi.ranks), 1)
            if n_ranks > 1 or getattr(args, "mpi_launch", False):
                relaunch_cmd: list[str] = [
                    "python3" if pre_sim.parallel.mpi.launcher == "wsl_mpirun" else sys.executable,
                    "-m",
                    "pysubchannel.io.cli",
                    "run",
                    str(src_file),
                    "--mpi",
                ]
                if args.workdir:
                    relaunch_cmd.extend(["--workdir", str(Path(args.workdir).resolve())])
                if args.output_dir:
                    relaunch_cmd.extend(["-o", str(Path(args.output_dir).resolve())])
                if args.vtk:
                    relaunch_cmd.append("--vtk")
                if args.no_vtk:
                    relaunch_cmd.append("--no-vtk")
                if args.quiet:
                    relaunch_cmd.append("--quiet")
                if args.json:
                    relaunch_cmd.append("--json")
                if args.parallel_mode:
                    relaunch_cmd.extend(["--parallel-mode", str(args.parallel_mode)])
                if args.threads is not None:
                    relaunch_cmd.extend(["--threads", str(args.threads)])
                if args.partitioner:
                    relaunch_cmd.extend(["--partitioner", str(args.partitioner)])
                if args.vtk_distributed:
                    relaunch_cmd.append("--vtk-distributed")
                t_per_rank = pre_sim.parallel.effective_num_threads(active_mpi_ranks=n_ranks)
                proc = launch_mpi_subprocess(
                    relaunch_cmd,
                    pre_sim.parallel.mpi,
                    ranks=n_ranks,
                    threads_per_rank=t_per_rank,
                    env_overrides={"PYSUBCHANNEL_MPI_LAUNCHED": "1"},
                )
                return int(proc.returncode)

    comm = get_active_communicator(require_mpi=bool(getattr(args, "mpi", False) and rt_env.in_mpi_environment))
    is_root = comm.is_root
    if not is_root:
        quiet = True
        as_json = False

    eff_workdir = Path(args.workdir or Path.cwd()).resolve()
    run_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir is not None
        else eff_workdir
    )
    eff_out_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir is not None
        else resolve_result_dir(src_file, eff_workdir)
    )

    compiled: Any = None
    compile_err: Exception | None = None
    if is_root:
        try:
            compiled = compile_resolved_input(
                src_file,
                output_dir=run_dir,
                workdir=eff_workdir,
                run_name=src_file.stem,
                base_dir=src_file.parent,
            )
        except Exception as exc:  # noqa: BLE001
            compile_err = exc

    ok_compile = comm.bcast(compile_err is None, root=0)
    if not ok_compile:
        if is_root and compile_err is not None:
            if as_json:
                _emit_json(
                    {
                        "status": "error",
                        "input_file": str(src_file),
                        "error": str(compile_err),
                        "errors": _format_structured_errors(compile_err),
                    }
                )
            else:
                print(str(compile_err), file=sys.stderr)
        return 2

    resolved_input_path = Path(
        comm.bcast(str(compiled.resolved_input_path) if is_root else "", root=0)
    )

    if args.dry_run:
        try:
            sim = _apply_cli_parallel_overrides(SimulationInput.from_file(resolved_input_path), args)
            built = build_simulation(sim, comm=comm)
            geom = built.session.geom
            if is_root:
                dry_payload: dict[str, Any] = {
                    "status": "dry_run_ok",
                    "pysubchannel_version": __version__,
                    "run_name": compiled.paths.run_name,
                    "run_number": compiled.paths.run_number_str,
                    "case_name": sim.case.name,
                    "mode": sim.mode,
                    "is_transient": bool(sim.transient is not None and sim.transient.enabled),
                    "wall_time_s": round(time.perf_counter() - t0, 6),
                    "presets_merged": list(compiled.presets_merged),
                    "warnings": list(compiled.warnings),
                    "paths": {
                        "source_input": str(src_file),
                        "resolved_input": str(compiled.resolved_input_path),
                        "output_dir": str(eff_out_dir),
                    },
                    "mesh": {
                        "n_z": geom.n_z,
                        "n_ch": geom.n_ch,
                        "n_gap": geom.n_gap,
                        "height_m": float(geom.z_nodes[-1] - geom.z_nodes[0]),
                        "fluid_source": built.actual_fluid_source,
                    },
                    "parallel": {
                        "mode": sim.parallel.mode,
                        "threads": sim.parallel.effective_num_threads(active_mpi_ranks=comm.size),
                        "mpi_ranks": comm.size,
                        "mpi_backend": comm.backend_name,
                        "partitioner": sim.parallel.mpi.partitioner,
                    },
                }
                if as_json:
                    _emit_json(dry_payload)
                elif not quiet:
                    print(
                        f"[DRY-RUN OK] Compiled '{compiled.resolved_input_path}' "
                        f"(mode={sim.mode}, channels={geom.n_ch}, gaps={geom.n_gap}, "
                        f"planes={geom.n_z}, fluid={built.actual_fluid_source.upper()}, "
                        f"mpi_ranks={comm.size})."
                    )
            comm.barrier()
            return 0
        except Exception as exc:  # noqa: BLE001
            if is_root:
                fail_payload = _build_run_summary_payload(
                    status="error",
                    run_name=compiled.paths.run_name,
                    run_number=compiled.paths.run_number_str,
                    case_name=str((compiled.resolved_dict.get("case") or {}).get("name") or compiled.paths.run_name),
                    mode=str((compiled.resolved_dict.get("geometry") or {}).get("type") or "unknown"),
                    is_transient=bool((compiled.resolved_dict.get("transient") or {}).get("enabled", False)),
                    wall_time_s=time.perf_counter() - t0,
                    source_input=src_file,
                    resolved_input=compiled.resolved_input_path,
                    log_file=None,
                    summary_json=compiled.summary_path,
                    output_dir=eff_out_dir,
                    presets_merged=compiled.presets_merged,
                    warnings=compiled.warnings,
                    error=str(exc),
                    errors=_format_structured_errors(exc),
                )
                _atomic_write_json(compiled.summary_path, fail_payload, indent=2)
                if as_json:
                    _emit_json(fail_payload)
                else:
                    print(str(exc), file=sys.stderr)
            return 2

    try:
        from contextlib import nullcontext

        invoked_cmd = (
            os.environ.get("PYSUBCHANNEL_COMMAND_LINE", "").strip()
            or str(getattr(args, "_invoked_command_line", "") or "").strip()
            or None
        )
        logger_cm = (
            RunLogger(
                compiled.log_path,
                command_line=invoked_cmd,
                run_name=compiled.paths.run_name,
                run_number=compiled.paths.run_number_str,
                mode=str(compiled.resolved_dict.get("geometry", {}).get("type", "unknown")),
                input_path=src_file,
                resolved_input_path=compiled.resolved_input_path,
                output_path=eff_out_dir,
                working_directory=eff_workdir,
                presets_used=compiled.presets_merged,
                echo_to_console=not quiet,
                echo_header=not quiet,
                echo_footer=not quiet,
                start_time=t0,
            )
            if is_root
            else nullcontext(None)
        )
        with logger_cm as run_logger:
            if is_root and run_logger is not None:
                for w_msg in compiled.warnings:
                    run_logger.log_message("warn", w_msg)

            # STRICT EXECUTION CONTRACT: execute exclusively from RUN_NAME_full_input_XXXX.yaml
            sim = _apply_cli_parallel_overrides(SimulationInput.from_file(resolved_input_path), args)
            if args.vtk and not args.no_vtk:
                sim = replace(sim, outputs=replace(sim.outputs, vtk=True))
            elif args.no_vtk:
                sim = replace(sim, outputs=replace(sim.outputs, vtk=False))

            is_trans = bool(sim.transient is not None and sim.transient.enabled)
            progress_cb = None
            if is_root and not quiet:
                print(
                    format_openmc_style_banner(
                        mode=sim.mode,
                        case_name=sim.case.name,
                    ),
                    flush=True,
                )
                phase_lbl = (
                    "TRANSIENT THERMAL-HYDRAULICS"
                    if is_trans
                    else "STEADY-STATE THERMAL-HYDRAULICS"
                )
                print(format_phase_header(phase_lbl), flush=True)
                progress_cb = CLIProgressPrinter(
                    mode="transient" if is_trans else "steady",
                    p_tot_base_w=sim.operating.total_power,
                )

            result = run_simulation_input(
                sim,
                output_dir=eff_out_dir,
                workdir=None,
                save_bundle=True,
                progress_callback=progress_cb,
                comm=comm,
            )
            if is_root and run_logger is not None and result.timing_summary is not None:
                run_logger.set_execution_summary(result.timing_summary)
            if is_root and not quiet and sim.outputs.print_summary:
                print(result.format_report(), flush=True)

        if is_root:
            summary_payload = _build_run_summary_payload(
                status="ok",
                run_name=compiled.paths.run_name,
                run_number=compiled.paths.run_number_str,
                case_name=sim.case.name,
                mode=sim.mode,
                is_transient=is_trans,
                wall_time_s=time.perf_counter() - t0,
                source_input=src_file,
                resolved_input=compiled.resolved_input_path,
                log_file=compiled.log_path,
                summary_json=compiled.summary_path,
                output_dir=eff_out_dir,
                presets_merged=compiled.presets_merged,
                warnings=compiled.warnings,
                result=result,
            )
            _atomic_write_json(compiled.summary_path, summary_payload, indent=2)
            if as_json:
                _emit_json(summary_payload)
        comm.barrier()
        return 0
    except KeyboardInterrupt:
        raise
    except Exception as exc:  # noqa: BLE001
        if is_root and compiled is not None:
            fail_payload = _build_run_summary_payload(
                status="error",
                run_name=compiled.paths.run_name,
                run_number=compiled.paths.run_number_str,
                case_name=str((compiled.resolved_dict.get("case") or {}).get("name") or compiled.paths.run_name),
                mode=str((compiled.resolved_dict.get("geometry") or {}).get("type") or "unknown"),
                is_transient=bool((compiled.resolved_dict.get("transient") or {}).get("enabled", False)),
                wall_time_s=time.perf_counter() - t0,
                source_input=src_file,
                resolved_input=compiled.resolved_input_path,
                log_file=compiled.log_path,
                summary_json=compiled.summary_path,
                output_dir=eff_out_dir,
                presets_merged=compiled.presets_merged,
                warnings=compiled.warnings,
                error=str(exc),
                errors=_format_structured_errors(exc),
            )
            _atomic_write_json(compiled.summary_path, fail_payload, indent=2)
            if as_json:
                _emit_json(fail_payload)
            elif isinstance(exc, InputValidationError):
                print(str(exc), file=sys.stderr)
            else:
                print(f"Error during execution: {exc}", file=sys.stderr)
        return 2 if isinstance(exc, (InputValidationError, ValueError, FileNotFoundError)) else 1


def _normalize_argv(argv: Sequence[str]) -> list[str]:
    """Allows direct shortcut `pysubchannel case.yaml` equivalent to `pysubchannel run case.yaml`."""
    args = list(argv)
    if args and not args[0].startswith("-") and args[0] not in _SUBCOMMANDS:
        return ["run", *args]
    return args


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = _build_parser()
    if not raw_argv:
        parser.print_help()
        return 0

    args = parser.parse_args(_normalize_argv(raw_argv))
    try:
        args._invoked_command_line = shlex.join(["pysubchannel", *raw_argv])
    except Exception:  # noqa: BLE001
        args._invoked_command_line = "pysubchannel " + " ".join(raw_argv)

    try:
        if args.command in ("examples", "example"):
            if args.name is None:
                print("=== PySubchannel YAML Examples (organized by theme in `examples/`) ===")
                for grp in list_examples_by_theme():
                    print(f"\n[{grp['theme']}] {grp['label']}")
                    for item in grp["items"]:
                        tr_tag = " [transient]" if item["is_transient"] else ""
                        print(f"  • {item['id']:<42} [{item['mode']:<12}]{tr_tag} — {item['description']}")
                        print(f"    File: {item['rel_path']}")
                print("")
                print(
                    "Use `pysubchannel examples <id_or_name>` to read the full file, "
                    "`pysubchannel init <id_or_name> -o case.yaml` to create an editable copy, "
                    "or `pysubchannel run <path.yaml>` to execute."
                )
                return 0
            # Allow filtering by theme
            groups = list_examples_by_theme()
            match_grp = next((g for g in groups if g["theme"].lower() == args.name.strip().lower()), None)
            if match_grp is not None:
                print(f"=== [{match_grp['theme']}] {match_grp['label']} ===")
                for item in match_grp["items"]:
                    print(f"  • {item['id']:<42} — {item['description']}")
                    print(f"    File: {item['rel_path']}")
                return 0
            preset_path = get_preset_path(args.name)
            print(f"# Example file: {preset_path}")
            print(preset_path.read_text(encoding="utf-8"), end="")
            return 0

        if args.command == "list-models":
            return _handle_list_models_cli(args)

        if args.command == "list-presets":
            return _handle_list_presets_cli(args)

        if args.command in ("schema", "banana", "help-input"):
            return _handle_schema_cli(args)

        if args.command in ("db", "database"):
            print(_format_db_output(args.section, args.name, args.db_file))
            return 0

        if args.command == "coupling":
            return _handle_coupling_cli(args)

        if args.command == "dakota":
            from pysubchannel.optimization.cli import run_dakota_subcommand

            return run_dakota_subcommand(args)

        if args.command == "parallel":
            return _handle_parallel_cli(args)

        if args.command in ("grid-analyzer", "grids"):
            import yaml as _yaml

            from pysubchannel.grid_analyzer import (
                benchmark_models,
                build_spacer_grids_yaml_section,
                filter_dataset,
                list_unique_grids,
                load_spacer_grid_dataset,
            )

            rows = load_spacer_grid_dataset()
            if args.ga_action == "benchmark":
                filt = filter_dataset(rows, data_origin=args.origin, data_source=args.source)
                res = benchmark_models(filt, category=args.category)
                print(
                    f"=== Spacer Grid Model Benchmark: {res['category']} "
                    f"(origin={args.origin}, source={args.source}, N={res['n_points']}) ==="
                )
                for m in res["metrics"]:
                    print(
                        f"  {m['Model']:<42s} RMSE={m['RMSE']:.4f}  MAPE={m['MAPE_%']:6.2f}%  "
                        f"Within15%={m['Within_15%']:5.1f}%  R2={m['R2']:.4f}"
                    )
                return 0
            if args.ga_action == "list":
                grids = list_unique_grids(rows, data_origin=args.origin, data_source=args.source)
                print(f"=== Spacer Grid Database ({len(grids)} grids) ===")
                for g in grids:
                    k_str = f"{g['loss_coefficient_K']:.4f}" if g["loss_coefficient_K"] is not None else "  —   "
                    print(
                        f"  {g['grid_id']:<24s} {g['grid_type']:<20s} {g['data_source']:<12s} "
                        f"phi={g['vane_angle_deg']:4.1f}°  alpha={g['blockage_ratio_alpha']:.3f}  K={k_str}"
                    )
                return 0
            if args.ga_action == "export-yaml":
                spec: dict[str, object] = {
                    "blockage_ratio_alpha": args.alpha,
                    "vane_angle_deg": args.vane_angle,
                    "vane_projected_area_ratio": args.vane_area if args.vane_angle > 0 else 0.0,
                    "strap_height_mm": args.strap_height_mm,
                    "has_vanes": args.vane_angle > 0.1 and args.vane_area > 0.0,
                }
                if args.grid_id:
                    matches = [g for g in list_unique_grids(rows) if g["grid_id"] == args.grid_id]
                    if not matches:
                        print(f"Grid ID '{args.grid_id}' not found in dataset.", file=sys.stderr)
                        return 2
                    spec = dict(matches[0])
                sec = build_spacer_grids_yaml_section(
                    spec,
                    loss_model=args.loss_model,
                    mixing_decay_model=args.mixing_model,
                )
                print(_yaml.safe_dump({"spacer_grids": sec}, sort_keys=False, allow_unicode=True), end="")
                return 0
            return 0

        if args.command == "init":
            content = generate_template(args.template, strip_example_flag=(args.output is not None))
            if args.output is None:
                print(content, end="")
                return 0
            dst = Path(args.output)
            if dst.exists() and not args.force:
                print(
                    f"Oops! That's not right — file '{dst}' already exists. "
                    "Use `--force` to overwrite or choose another path with `-o`.",
                    file=sys.stderr,
                )
                return 2
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(content, encoding="utf-8")
            print(f"Template '{args.template}' saved to: {dst.resolve()}")
            return 0

        if args.command == "validate":
            return _handle_validate_cli(args)

        if args.command == "run":
            return _handle_run_cli(args)

        parser.print_help()
        return 0
    except InputValidationError as exc:
        if getattr(args, "json", False):
            _emit_json({"status": "error", "error": str(exc), "errors": _format_structured_errors(exc)})
        else:
            print(str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nSimulation interrupted by user.", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001
        if getattr(args, "json", False):
            _emit_json({"status": "error", "error": str(exc), "errors": _format_structured_errors(exc)})
        else:
            print(f"Error during execution: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
