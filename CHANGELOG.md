# Version History — PySubchannel
> **Versão em Português:** [CHANGELOG_pt.md](CHANGELOG_pt.md)

All notable changes in physics, numerical solvers, architecture, and validation are documented in this file. The project follows [Semantic Versioning](https://semver.org/lang/pt-BR/).

---

## [Unreleased] — Next Version (`0.7.0+`)

> **Version boundary:** Version **`v0.6.1`** adds hybrid local shared-memory (`Numba prange`) and distributed OpenMPI (`mpi4py`) parallelism across the thermal-hydraulic solver, 1D fuel-rod conduction, Dakota optimization campaigns, OpenMC coupling, CLI, and Web GUI, together with command-line auditing and wall-clock / iterative-solver / per-process / parallel-coupling timing summaries in every per-run log.
> **Mandatory rule:** Any future physical or numerical enhancement must bump the version in `pyproject.toml` and `src/pysubchannel/__init__.py` and run `validation/psbt/run_psbt_validation.bat` (or `.sh`) to record and compare against `validation/psbt/results/v0.4.0/`.

### Planned Enhancements (`0.7.0+`)
- **`v0.7.0` (Post-CHF & Flow Reversal):** full post-CHF boiling curve, `FluidTable2D` `format_version = 2` (superheated steam $h > h_g$), and bidirectional axial *upwind* ($\dot{m} < 0$).

---

## [0.6.1] — 2027-01-01 *(Local Shared-Memory & Distributed OpenMPI Parallelism + Execution Timing & Command-Line Logs)*

### Added
- **Local Shared-Memory Parallelism & Oversubscription Guard (`backends/parallel.py`, `backends/numba_cpu.py`, `backends/numba_cpu_deformed.py`, `core/fuel.py`):**
  - Added `ParallelConfig` / `MPIParallelConfig` (`mode: auto | serial | local | mpi | hybrid`, `threads`, `threading_layer: default | workqueue | omp | tbb`, `min_channels_parallel`, `min_rods_parallel`, `guard_blas_threads`) and scoped `local_thread_context(...)` bounding Numba, OpenMP, and BLAS threads automatically during hybrid MPI and multi-worker runs.
  - Achieved full `@njit(cache=True, parallel=True)` (`prange`) parity across 2D axially deformed subchannel kernels (`numba_cpu_deformed.py`) and 1D radial fuel-rod conduction kernels (`core/fuel.py`, bundle and CSR core, steady-state and transient) with `rod_range` slicing for distributed execution.
- **Distributed OpenMPI 2D Domain Decomposition & Matrix-Free 2-Level PCG (`backends/partition.py`, `backends/mpi_linear_solvers.py`, `backends/mpi_solver.py`, `session.py`, `docs/PHYSICS_SPEC.md` §12.15):**
  - Added optional `[mpi]` extra (`mpi4py>=3.1`) with strictly lazy imports keeping the MIT core 100% dependency-free when MPI is not installed, plus an in-process multi-rank communicator (`InProcessMultiRankCommunicator`) for deterministic CI/local testing without spawning `mpirun`.
  - Implemented deterministic 2D lateral CSR subchannel partitioners (`auto`, `coarse_group` assembly-aligned, `graph_bfs`, `contiguous`, optional lazy `pymetis`) with 1-ring halo/ghost exchange (`Isend`/`Irecv` + `Waitall`).
  - Implemented distributed matrix-free 2-level PCG (`mpi_linear_solvers.py`) combining 100% rank-local axial `Line-TDMA` smoothing (`prange`) with an exact global Galerkin coarse operator $A_c = P^T A P$ (uniquely owned cut gaps, zero double-counting) and distributed uniform lower-plenum coupling.
  - Implemented unified distributed SIMPLE steady-state and Backward Euler transient execution (`mpi_solver.py`) for 1D and 2D deformed geometries, two-phase boiling, spacer grids, and distributed 1D fuel-rod conduction, preserving exact global mass ($< 10^{-12}$), energy ($< 10^{-11}$), and 2×2 symmetry ($< 10^{-12}$) equivalence with serial runs.
- **Parallel I/O, OpenMPI/MS-MPI/SLURM/WSL Launcher & HPC Batch Scripts (`io/vtk_export.py`, `io/parallel_launcher.py`, `io/schema.py`, `io/input_file.py`, `io/cli.py`):**
  - Added Rank-0 centralized I/O by default (standard `.vtu`/`.vtm`, `checkpoint.npz`, CSV, `summary.json`, and run logs identical to serial) plus optional distributed ParaView output (`vtk_distributed: true` → `<stem>.pvtu` + per-rank `<stem>_rank<r>.vtu`).
  - Added `parallel:` YAML section, CLI flags (`--parallel-mode`, `--threads`, `--threading-layer`, `--mpi`, `--np`, `--mpi-launch`, `--partitioner`, `--hostfile`, `--map-by`, `--bind-to`, `--oversubscribe`, `--vtk-distributed`), and `pysubchannel parallel info [--json]` / `pysubchannel parallel job-script --scheduler slurm|pbs|openmpi` subcommands.
  - Added automatic native OpenMPI (`mpirun`), Windows MS-MPI (`mpiexec` with compatible flags), SLURM (`srun`), and WSL OpenMPI command construction with Windows↔WSL path translation and safe environment probing.
- **Distributed Dakota Optimization Pool & Hybrid OpenMC Execution (`optimization/mpi_pool.py`, `optimization/study_runner.py`, `optimization/cli.py`, `coupling/openmc/`):**
  - Added dynamic master-worker OpenMPI evaluation pool (`optimization/mpi_pool.py`) for Dakota / native multi-objective studies with Rank-0 checkpoint/resume (`eval_history.jsonl`) and Pareto aggregation, plus `--mpi` / `--np` / `--threads-per-worker` flags on `pysubchannel-dakota`.
  - Added hybrid OpenMC MPI+OpenMP support (`mpi_ranks`, `openmp_threads`, `mpi_launcher`, `mpi_hostfile`, `mpi_oversubscribe`) across bundle and core OpenMC runners and `pysubchannel-openmc`.
- **Web GUI Parallel Panel (`gui/server.py`, `gui/service.py`, `gui/yaml_bridge.py`, `gui/static/`):**
  - Added interactive **Parallel** configuration panel (Mode, Threads, Threading Layer, OpenMPI Ranks, Partitioner, Launcher, Hostfile, Distributed `.pvtu`, Environment detection card, and HPC SLURM/PBS/OpenMPI job-script generator/download) wired to `/api/parallel/info` and `/api/parallel/job-script`.
- **Execution Command-Line Header & Timing / Parallel Coupling Log Footer (`logging_utils/header.py`, `logging_utils/run_logger.py`, `io/runner.py`, `io/cli.py`, `gui/service.py`):**
  - Every per-run log (`RUN_NAME_XXXX.log`) now records the exact executed **Command Line** in the diagnostic header (including full `mpirun`/`srun`/`wsl` invocations forwarded via `PYSUBCHANNEL_COMMAND_LINE`).
  - Added standardized **Execution Timing & Parallel Performance Summary** footer (and `"timing"` block in `summary.json`) reporting total wall-clock time, cumulative iterative solver time, optional 1D fuel conduction time, active process/rank and thread counts, per-process execution table (min/mean/max and load imbalance), and total time spent in parallel coupling routines (halo exchanges, `Allreduce`, `Gather`/`Bcast`, barriers, and point-to-point communication).
- **Acceptance & Regression Tests (`tests/test_parallel_local_and_mpi.py`, `tests/test_architecture.py`):**
  - Added 24 end-to-end tests covering local `prange`, CSR partitioners, 2/3/4/6-rank MPI steady/transient/2D-deformed/multi-scale core parity, `.pvtu`, Dakota MPI LHS & NSGA-II, OpenMC hybrid commands, launcher/HPC script generation, YAML/CLI/GUI integration, log command-line & timing footer auditing, and Windows missing-MPI-runtime fallback.

### Fixed
- **2D Deformed & MPI `divfree` Mixing-Vane Inertia Term (`backends/numba_cpu_deformed.py`, `backends/mpi_solver.py`):** Corrected `vane_rhs` axial convection subtraction to use `w_vane_prev` consistently with the 1D reference kernel (`numba_cpu.py`), eliminating numerical divergence on two-phase mixing-vane bundles.
- **Windows Missing Native MPI DLL Fallback (`backends/parallel.py`, `io/parallel_launcher.py`, `gui/service.py`):** Guarded against `mpi4py` raising `RuntimeError`/`OSError` when `msmpi.dll` or `impi.dll` is absent on Windows; non-MPI runs now cleanly use `SerialCommunicator` without importing `mpi4py.MPI`, and `parallel info` reports native MPI runtime availability with actionable install guidance.

---

## [0.6.0] — 2026-12-31 *(Clean-Slate Public OSS Release, Zero-Hardcoding Pluggable Closures & AI-Friendly CLI)*

### Added
- **Zero-Hardcoding Pluggable Closure Architecture (`src/pysubchannel/closures/`, `docs/PHYSICS_SPEC.md` §12.14):**
  - Replaced monolithic closure modules with a unified `ModelRegistry`, `@register_model(...)` decorator, `ModelMetadata` / `ParameterSpec` contracts, and automatic `pkgutil` discovery across **7 subpackages / 14 closure categories** (`friction`, `heat_transfer`, `boiling_heat_transfer`, `void_fraction`, `subcooled_boiling`, `two_phase_friction`, `two_phase_mixing`, `void_drift`, `chf`, `spacer_grid_loss`, `spacer_grid_mixing`, `spacer_grid_htc`, `nozzle_blockage`, `nozzle_spider`).
  - Added `src/pysubchannel/closures/README.md` (<100 lines) and per-category `_base.py` (exact `@njit` Protocol signatures and SI units) + `_template.py` drop-in templates so new correlations require creating a single file with zero edits to solvers, validators, CLI, or GUI.
  - Dynamically wired all layers to `ModelRegistry`: Numba 1D/2D solvers (`backends/base.py`, `numba_cpu.py`, `numba_cpu_deformed.py`, `core/fuel.py`, `core/grids.py`) resolve `@njit(cache=True)` callables once before iteration loops (zero Python overhead in hot loops); `io/schema.py` ("banana" + Draft 2020-12 JSON Schema) and `config/schema.py` (Pydantic v2) validate model names dynamically; Web GUI (`/api/bootstrap`, `/api/models`, `data-model-category` `<select>` elements) populates all 11 model dropdowns dynamically.
  - Added `friction_model`, `heat_transfer_model`, `boiling_htc_model`, and `two_phase_friction_model` to `SolverConfig`, YAML `solver:` schema, and Web GUI Advanced Options.
- **AI-Friendly Input Authoring, Non-Interactive CLI & Compact Run Summaries (`src/pysubchannel/io/cli.py`, `config/resolver.py`, `examples/templates/`):**
  - Added `pysubchannel list-models [--category <cat>] [--json]`, `pysubchannel list-presets [--category <cat>] [--workdir <dir>] [--json]`, `pysubchannel schema [--section <name>] [--output json|text] [--json]`, `pysubchannel validate <input.yaml> [--workdir <dir>] [--json]` (with preset resolution and structured field-path error JSON), and `pysubchannel run <input.yaml> [--dry-run] [--json]`.
  - Every `pysubchannel run` invocation now writes a lightweight, machine-readable `RUN_NAME_XXXX_summary.json` alongside `RUN_NAME_full_input_XXXX.yaml` and `RUN_NAME_XXXX.log` on both success and failure (status, wall time, file paths, convergence residuals/balance errors, and integral thermal-hydraulic results).
  - Created minimal commented starter templates in `examples/templates/` (`standalone_assembly.yaml`, `full_reactor.yaml`, `preset_based_run.yaml`, `coupling_openmc.yaml`) and `examples/INPUT_GUIDE.md`.
- **Modular Per-Code Multiphysics Coupling Architecture (`src/pysubchannel/coupling/`):**
  - Reorganized `coupling/` to mirror `closures/` with `CouplingRegistry`, `@register_coupling_adapter(...)`, `pkgutil` auto-discovery, `coupling/README.md`, `_template/`, and dedicated per-code subpackages: `common/` (`mesh_mapper.py`, `relaxation.py`, `uncertainty.py`, `orchestrator.py`), `openmc/` (`adapter.py`, `builder.py`, `runner.py`, `core_builder.py`, `core_runner.py`, `cli.py`), `serpent/` (`adapter.py`), `precice/` (`adapter.py`), and `fmi/` (`adapter.py`).
  - Dynamically wired `coupling.mode` in `io/schema.py` and `pysubchannel coupling status [--json]` to `CouplingRegistry`, and expanded `tests/test_architecture.py` to enforce lazy optional imports recursively across all `coupling/` subpackages.
- **Public Open-Source Governance & Acceptance Tests:**
  - Rewrote root `AGENTS.md` (<100 lines) as a 1-screen navigation map preserving all 5 mandatory governance rules; added `CONTRIBUTING.md`; polished `README.md` / `README_pt.md` and `docs/ARCHITECTURE.md` / `ARCHITECTURE_pt.md`.
  - Added `tests/test_v060_pluggable_and_cli.py` validating drop-in dynamic model registration end-to-end across registry, YAML, Pydantic, CLI, GUI, and solver execution, full CLI `--json` / `--dry-run` / summary JSON workflows, and signature/sanity conformance across all 14 categories.

### Changed & Removed (Clean-Slate Break)
- **Single Source of Truth Version Bump (`0.6.0`):** Standardized version string `0.6.0` across `pyproject.toml`, `src/pysubchannel/__init__.py`, CLI, GUI, coupling adapters, and example headers.
- **Removed Legacy Shims & Internal/Publication Artifacts:**
  - Permanently removed internal publication/planning notes (`docs/PUBLICATION_STRATEGY*.md`, `docs/PLAN_V0_5_0_COUPLING*.md`, `docs/AUDIT_TRACEABILITY_MATRIX.md`), tracked log artifacts (`logs/pysubchannel_gui.log`), standalone duplicate companion app (`spacer-grid-analyzer/`, fully superseded by `src/pysubchannel/grid_analyzer/`), legacy benchmark drafts (`benchmarks/cpc_paper/`), and superseded PSBT archives (`validation/psbt/results/v0.2.0/`, `v0.2.5/`, `v0.3.0/`; retaining `v0.4.0/`).
  - Removed legacy Wave 2 Dakota `base_config` code paths (~720 LOC), `_COMPAT_ALIASES` and Portuguese DB template aliases in `io/examples_catalog.py`, deprecated GUI `--output-dir` alias, and CLI `presets`/`preset` alias.
  - Sanitized hardcoded local paths across scripts and docs, and tightened `.gitignore`.
- **Deduplication & Simplification:**
  - Consolidated `deep_merge_dicts` (`core/database.py` → `config/resolver.py`, removing dead `_deep_merge` in `optimization/case_spec.py`), `enthalpy_from_pt` (`core/properties.py` → `benchmarks/psbt.py`), `_atomic_write_text` & `_sanitize_json` (`io/result_store.py` → `io/runner.py`, `gui/service.py`), and `SubchannelGeometry.has_spacer_grid_at_cell` (`core/geometry.py` → `gui/service.py`).
  - Consolidated 3× duplicated spacer-grid compilation loops in `core/grids.py` into `_compile_grid_loss_for_channels(...)`.
  - Fixed warm-start inlet/outlet BC preservation bug in `optimization/evaluator.py`.

---

## [0.5.9] — 2026-12-30 *(Count-First Heterogeneous Spacer-Grid Workflow, File-Backed YAML Presets & Direct `k_loss` Validation)*

### Added
- **Count-First Spacer-Grid Definition with Equal/Individual Spacing & End Distances (`core/grids.py`, `io/schema.py`, `io/input_file.py`, `io/runner.py`, `gui/`):**
  - Users now select `n_grids >= 0` first (`0` = bare bundle with zero grids), then choose `spacing_mode: uniform | individual` with explicit `bottom_end_distance` (from $z = 0$ to Grid 1 center) and `top_end_distance` (from Grid $N$ center to $z = H$; symmetric default $H / (N + 1)$ via `compute_uniform_grid_positions`).
  - Added `definition_mode: uniform | individual`: all grids share a single specification by default, or each grid can define its own constructive type (`mv`, `nmv`, `ifm`, `simple`, `support`), dimensions, vane geometry, and **independent pressure-loss model** within the same fuel bundle.
  - Dedicated interactive **Spacer Grids** workflow in the Web GUI (`gui/static/index.html`, `app.js`, `styles.css`) featuring dynamic preset loading, inline Save/Delete user preset panel, visual axial schematic bar, individual elevation editor, per-grid editor with template fill, and batch copy actions.
- **File-Backed YAML Spacer-Grid Presets & User Preset Library (`core/database.py`, `data/spacer_grid_presets/`, `gui/server.py`, `gui/service.py`):**
  - Replaced hardcoded built-in grid bank presets with individual YAML files in `src/pysubchannel/data/spacer_grid_presets/` (`uniform_mv.yaml`, `vera_17x17.yaml`, `beavrs_17x17.yaml`, `psbt_b5.yaml`) and added `nmv_default` / `ifm_default` templates to `src/pysubchannel/data/spacer_grids.yaml`.
  - Added dynamic user preset directory (`~/.pysubchannel/spacer_grid_presets/` or `PYSUBCHANNEL_USER_GRID_PRESETS_DIR`) with `mtime`-keyed caching in `SpacerGridDatabase.load()`, `save_user_preset()`, `delete_user_preset()` (protecting built-in presets), and HTTP endpoints `GET /api/grid-presets`, `POST /api/grid-presets/save`, and `POST /api/grid-presets/delete`.

### Changed & Fixed
- **Removed Legacy `legacy_mid` Preset and `k_grid_mid`; Mandatory `k_loss` for `Direct` (`core/grids.py`, `io/`, `grid_analyzer/`, `optimization/`, `gui/`):**
  - Removed `preset: legacy_mid` and `k_grid_mid` across schema, parser, core builders, optimization, Grid Analyzer, and GUI (clear validation error emitted if encountered in old files).
  - Enforced mandatory `k_loss` whenever `loss_model: direct` is selected (uniformly or per individual item without a template), automatically enabling/validating the `K_loss` input in the GUI only for `direct`.
- **Fixed 3×3 Example Spacer-Grid Consistency & Zero-Grid Clearing (`examples/bundles/pwr_3x3.yaml`, `gui/yaml_bridge.py`):**
  - Converted `examples/bundles/pwr_3x3.yaml` to the count-first schema (`n_grids: 5`, `bottom_end_distance: 0.61 m`, `top_end_distance: 0.61 m`, `loss_model: direct`, `k_loss: 0.90`).
  - Removed `spacer_grids.items` from `unmapped_blocks` so the GUI always reflects the true grid count (`sg_n_grids`), and setting `sg_n_grids: 0` cleanly clears all grids (`n_grids: 0`) so bare-bundle runs have strictly zero localized grid pressure drop.
- **Performance & Validation (`core/database.py`, `core/grids.py`, `tests/test_spacer_grid_validation.py`):**
  - Hoisted `yang_chung` database lookup out of axial/gap compilation loops and added `mtime`-keyed preset directory caching in `SpacerGridDatabase.load()`.
  - Expanded `tests/test_spacer_grid_validation.py` to 30 tests covering `legacy_mid`/`k_grid_mid` removal, mandatory `direct` `k_loss`, 3×3 bare-bundle & multi-grid regression, asymmetric end distances, 4-model heterogeneous 2×2 bundles (mass `< 1e-12`, energy `< 1e-11`, symmetry `< 1e-12`), and full user YAML preset HTTP lifecycle.

---

## [0.5.8] — 2026-12-30 *(Spacer-Grid Physics & Dimension Fixes + Integrated Spacer Grid Analyzer & Experimental Validation)*

### Fixed
- **Spacer-Grid Model Selection Never Reverts to Fixed $K$ (`io/runner.py`, `io/input_file.py`, `gui/yaml_bridge.py`):**
  - Selecting any physical loss model or geometric/mixing override on `preset: legacy_mid` now compiles a full `SpacerGridSpec` at mid-plane instead of silently reverting to fixed `k_grid_mid`.
  - `spacer_grids.items` entries that omit `loss_model` now inherit the section-level `spacer_grids.loss_model` instead of reverting to `"direct"`.
  - Full bidirectional synchronization in `gui/yaml_bridge.py` and `gui/static/app.js` for all 22 advanced grid geometry/mixing fields (`strap_thickness`, `strap_height`, `blockage_ratio`, `eps_*`, `vane_*`, `mixing_decay_model`, `delta_beta_mv`, `decay_length_*`) with propagation onto `spacer_grids.items`.
- **Strict No-Vane Grid Physics (`core/grids.py`, `closures/spacer_grids.py`):**
  - Enforced `SpacerGridSpec.has_vanes` invariant: plain/no-vane grids (`vane_pattern="none"` on presets/banks, `vane_angle_deg <= 0`, `vane_drag_type="none"`, or zero vane area) strictly produce zero vane projected blockage, zero vane form drag ($K_{\text{form}}^{\text{vane}} = 0$), zero directed swirl crossflow, `term_vane = 1.0` in YHL HTC, and no mixing-vane $\Delta\beta_{\text{mv}}$ boost.
  - Removed the artificial `0.06` floor in `effective_vane_force_0` and restored `z_offset_dh` (`0.57`) in Yang & Chung (1996b) post-grid mixing decay (`docs/PHYSICS_SPEC.md` §6.3).
- **Grid Dimensions Respected Across All Geometric Models (`core/grids.py`, `closures/spacer_grids.py`):**
  - Shared exact per-subchannel blockage computation (`_compute_subchannel_blockages`) now propagates `strap_thickness`, `strap_height`, spring/dimple/weld/vane areas, and vane angle across `rehme`, `detailed_geometric`, `chun_oh_in`, and the newly added `idelchik`, `cigarini_donne`, `ctf_paik`, and `in_2002_vane` `@njit(cache=True)` SI closures.
  - Added geometry/angle-dependent post-grid mixing & secondary-flow decay (`mixing_decay_model="angle_dependent"`, Tas-Koehler 2020 / Navarro & Santos 2009 / No-Vane Structural baseline).

### Added
- **Incorporated `spacer-grid-analyzer` (Ring 3 Module, Experimental Database, CLI & Web GUI):**
  - Bundled the curated experimental & CFD database in `src/pysubchannel/data/spacer_grid_dataset.csv` (1,091 rows, 137 grids, including 33 peer-reviewed configurations from 10 papers) and `src/pysubchannel/data/pwr_spacer_grid_literature_catalog.csv` (28 PWR papers with DOIs), alongside the standalone `spacer-grid-analyzer/` workspace app.
  - Added pure-NumPy, zero-extra-dependency Ring 3 engine `src/pysubchannel/grid_analyzer/` (`engine.py`) with 11 pressure-loss models, 5 HTC models, 5 SFI mixing-decay models, 4 two-phase multipliers, quantitative benchmarking leaderboard, Pareto frontier extraction, 6 pure-NumPy regressors, model recommendation, and direct `SpacerGridSpec` / YAML export.
  - Added CLI subcommand `pysubchannel grid-analyzer benchmark|list|export-yaml` (`io/cli.py`).
  - Added a **5th top-level Web GUI master tab (`Grid Analyzer`)** (`gui/server.py` `/api/grid-analyzer/*`, `static/index.html`, `static/app.js`, `static/styles.css`) for side-by-side comparison, benchmarking, Pareto analysis, regression fitting, and one-click **"Apply to Active Case"** export directly into the active fuel assembly YAML.
- **Experimental Validation Test Suite (`tests/test_spacer_grid_validation.py`):**
  - 24 automated tests validating all 8 loss models, no-vane invariants, dimension monotonicity, GUI YAML round-trip, integrated Grid Analyzer API/HTTP endpoints, and 5×5 PWR fuel-assembly simulations against peer-reviewed experimental/CFD data (Navarro & Santos 2009 ICONE17, Karoutas 1995 / Navarro & Santos 2011, Qu et al. 2021, Lee et al. 2012, Holloway et al. 2008, and Matozinhos et al. 2021) with exact mass (`< 1e-12`), energy (`< 1e-11`), and 2×2 symmetry (`< 1e-12`).

---

## [0.5.7] — 2026-12-26 *(Universal Dakota Optimization Plugin, Mixed/Linked Variables, Pre-Test Estimator & Top-Level GUI Tab)*

### Added
- **Universal Dakota Specification (`docs/PHYSICS_SPEC.md` §12.11, `docs/INPUT_FILE_SPEC.md`):**
  - Optional top-level `dakota:` (alias `optimization:`) block with `"banana"` validation in `io/schema.py` and `io/input_file.py` (`SimulationInput.dakota`), standalone `reference_case:` study YAMLs, and full backward compatibility with legacy Wave 2 `base_config:` files. `pysubchannel run` remains strictly single-case TH.
  - Mixed variable types in `optimization/case_spec.py` & `parameterizer.py`: `continuous`, `stepped` (`lower`/`upper`/`step`), `list` (discrete numeric/string), and `dict`/`linked` multi-parameter dictionaries (including `db_source` shortcuts to `spacer_grids.yaml`, `materials.yaml`, `assemblies.yaml`, `kinetics.yaml`) plus safe AST `derived_targets` and wildcard spacer-grid preset auto-expansion.
  - Multi-level KPI registry (`optimization/metrics_registry.py`) spanning steady TH, transient envelopes, full-core assembly summaries, OpenMC neutronics/depletion, and external coupling metrics, plus `sense: target` objectives (`|f - f_target|`) and safe AST custom expressions (`optimization/safe_expr.py`).
- **Algorithm Catalog, Dakota/WSL Runtime, Pre-Test & Resume:**
  - `optimization/algorithms.py`: typed catalog for Dakota (`moga`, `soga`, `pareto_set`, `coliny_ea`, `coliny_pattern_search`, `efficient_global`, `optpp_q_newton`, `sampling`, `multidim_parameter_study`, `list_parameter_study` + raw keyword pass-through) and mixed-variable Native Python (`nsga2`, `lhs`, `full_factorial`, `sweep_1d`, `grid_2d`, `list_study`, `scipy_opt`), with compatibility checks and budget estimation.
  - Upgraded `optimization/dakota_io.py`, `evaluator.py`, `pareto.py`, and `study_runner.py` with discrete Dakota variable blocks, `sense: target` handling, auto-dispatch across TH/transient/OpenMC/FMI/preCICE/Serpent/4-way (with `external_launcher` support), optional Windows WSL Dakota engine (`dakota_wsl`), `artifact_policy` (`minimal` | `pareto_only` | `all`), checkpoint/resume via `eval_history.jsonl`, and nested `<CASE>_RES/dakota/<STUDY_NAME>/` storage.
  - `optimization/pretest.py`: instant static preflight (schema, paths, boundary/option geometry builds, compatibility, CPU/RAM/disk checks) and optional timed reference probe (`--probe`) projecting total wall time, peak RAM, and disk usage.
- **Unified CLI, 4th Top-Level GUI Tab & Examples:**
  - New `pysubchannel dakota pretest|run|deck|init|driver` subcommands and upgraded `pysubchannel-dakota` CLI.
  - Promoted Dakota to a **4th top-level Web GUI master tab** (`data-master="dakota"`) with 6-step Studio workflow and new HTTP endpoints (`/api/study/pretest`, `/api/study/deck-preview`, `/api/study/apply-design`).
  - Added multi-level examples in `examples/optimization_dakota/` and comprehensive test suite `tests/test_dakota_universal.py`.

---

## [0.5.6] — 2026-12-26 *(Single-File Bundle & Full-Core OpenMC Coupling, Burnup $k(T,B)$, Depletion, CLI & GUI)*

### Added
- **Single-File OpenMC ↔ PySubchannel Coupling — Bundle (`docs/PHYSICS_SPEC.md` §12.9) & Multi-Scale Core (`docs/PHYSICS_SPEC.md` §12.10):**
  - Unified `neutronics:` (bundle, `core`, `control_rods`, and `depletion`) and extended `coupling.openmc:` YAML schema (`src/pysubchannel/io/schema.py`, `input_file.py`, `units.py`, `docs/INPUT_FILE_SPEC.md`).
  - Bundle builder & runner (`src/pysubchannel/coupling/openmc_builder.py`, `openmc_runner.py`) supporting `auto|docker|native|lib|surrogate` backends, quarter/full symmetry, pin-by-pin enrichment grids, boron patching, and depletion (`per_step` / `boc_fixed` with boron letdown schedules).
  - Multi-scale core builder & runner (`src/pysubchannel/coupling/openmc_core_builder.py`, `openmc_core_runner.py`) supporting `lumped_1ch`, `lumped_4ch`, 2-way `zoom_assemblies`, `pin_by_pin`, heterogeneous `assembly_types`, `full`/`quarter` symmetry, steel baffle, radial reflector, optional core barrel, RCCA control rods synced with `upper_nozzle.spider`, depletion, and core VTK neutronics export (`extra_cell_data` in `vtk_export.py`).
  - Fixed relative `coupling.openmc.working_dir` anchoring in `resolve_openmc_dirs(...)` to respect `workdir`/`output_dir` instead of writing into `examples/`.
- **Burnup-Degraded UO₂ Thermal Conductivity & Depletion (`docs/PHYSICS_SPEC.md` §4.1):**
  - NFI/FRAPCON-4 burnup-dependent UO₂ conductivity $k(T, B)$ (`evaluate_material_conductivity_burnup_kernel` in `core/fuel.py`, `core/database.py`, `data/materials.yaml`), `set_fuel_burnup`, and `SessionCheckpoint.fuel_burnup_j_kg` persistence in `session.py`.
  - Added `zircaloy_2`, `ag_in_cd`, `b4c`, and `neutronics:` compositions in `src/pysubchannel/data/materials.yaml`.
- **Dedicated CLIs, Examples & Web GUI Studio:**
  - New `pysubchannel-openmc` script entrypoint, `pysubchannel coupling openmc` subcommand, and `pysubchannel init openmc_bundle|openmc_core` templates (`coupling/cli.py`, `io/cli.py`, `io/examples_catalog.py`), keeping `pysubchannel run` strictly standalone TH.
  - Web GUI single-file OpenMC bundle & core coupling studio (`gui/yaml_bridge.py`, `service.py`, `server.py`, `static/index.html`, `static/app.js`, `static/styles.css`) with bidirectional YAML sync, interactive pin/core enrichment editors, Prepare/Run/Isothermal/Cancel controls, SSE streaming, and automatic result loading.
  - Upgraded `examples/multiphysics_coupling/test_case_2a_5x5_openmc.yaml` and `test_case_2b_vera_p6_openmc.yaml`; added `examples/multiphysics_coupling/test_case_core_3x3_openmc.yaml`.
  - Added test suites `tests/test_burnup_conductivity.py`, `tests/test_openmc_single_file.py`, and `tests/test_openmc_core_coupling.py`; extended `tests/test_gui.py`.

---

## [0.5.4] — 2026-12-21 *(OpenMC Test Case 2A Coupling, Default ParaView & Result Loading in GUI)*

### Added
- **Serial OpenMC ↔ PySubchannel Coupling — Test Case 2A (`docs/PHYSICS_SPEC.md` §12.8):**
  - Pin-by-pin helpers in `src/pysubchannel/coupling/openmc_adapter.py`: `PinCellFeedback`, `HierarchicalConvergenceReport`, `pysc_pin_to_openmc_lattice_rc`, `compute_pin_effective_fuel_temperature` (Arnold & Dannels), `extract_pin_cell_feedback`, `map_pin_power_w_to_session`, `evaluate_hierarchical_convergence`, and `build_constant_property_fluid_table`.
  - Declarative input [`examples/multiphysics_coupling/test_case_2a_5x5_openmc.yaml`](examples/multiphysics_coupling/test_case_2a_5x5_openmc.yaml) (aliases `test_case_2a` / `test_case_2a_5x5` in `io/examples_catalog.py`) and runner [`examples/multiphysics_coupling/run_test_case_2a_openmc.py`](examples/multiphysics_coupling/run_test_case_2a_openmc.py) with `auto|docker|native|surrogate` backends, `iapws|constant` fluid, `export_vtk=True` by default, and self-contained `test_case_2a_RES/` bundle (enriched ParaView `.vtm`/`.vtu`, `test_case_2a_axial_profiles.csv`, `test_case_2a_pins_3d.csv`, `test_case_2a_subchannels_3d.csv`, `test_case_2a_outlet.csv`, `test_case_2a_axial_hot.csv`, `coupling_history.csv`, `coupling_summary.json`, `coupled_fields_3d.npz`, and `gui_result.json`).
- **Default ParaView & Post-Processing (`src/pysubchannel/io/`):**
  - `vtk_export.py`: support for `extra_cell_data` / `extra_rod_data` and new `export_multiblock_vtm(...)` function (exported in `pysubchannel.io`).
  - `input_file.py` / `schema.py` / `cli.py` / `yaml_bridge.py` / `examples/**/*.yaml`: defaults for `outputs.summary_json`, `outputs.outlet_csv`, `outputs.axial_csv`, and `outputs.vtk` changed to `true` (opt-out via `vtk: false` or `--no-vtk`).
  - `runner.py`: reusable helper `export_standard_outputs(...)` writing meshes to `vtk/` and guard in `run_simulation_input(...)` preventing writes to `Path.cwd()` during purely in-memory runs.
- **Full `*_RES/` Loading in the Web GUI (`src/pysubchannel/gui/`):**
  - `result_store.py` (`list_result_dirs(..., max_depth=1)`) and `workspace.py` (`max_depth=2`) to automatically detect results in `workdir` subfolders.
  - `service.py`: automatic reconstruction of `gui_result.json` from `checkpoint.npz` + `input_snapshot.yaml` when missing, automatic resolution of parent folder containing a single `*_RES`, `build_gui_result_from_built_session(...)`, artifact collection (`meta.artifacts`) and coupling metadata (`coupling`), and `export_last_vtk()` working on loaded results as well.
  - `server.py`: safe download support for loaded result artifacts (including outside `workdir`, keeping *path traversal* blocking `403`) and MIME types for `.vtm`/`.npz`.
  - `static/index.html`, `static/app.js`, `static/styles.css`: **Open Result (`*_RES`)...** buttons, automatic ParaView links in the top bar, **ParaView & Post-Processing Files** and **Neutronics ↔ Thermal-Hydraulics Coupling** cards in the **Data & Table** tab, and automatic population of coupling plots.

### Changed
- `.gitignore`: added `*_RES/`, `*_coupled_run/`, `*.vtm`, and `*.pvd` to keep local outputs out of version control.

---

## [0.5.3] — 2026-12-19 *(File-Based Paradigm, Protected Thematic Examples, `NAME_RES` & Initial Condition)*

### Added
- **Axial Checkpoint Remapping & Initial Condition (`docs/PHYSICS_SPEC.md` §12.7, `src/pysubchannel/session.py`):**
  - `SessionCheckpoint.z_nodes` persisted in `.npz` as `geom_z_nodes` (backward compatible with legacy checkpoints).
  - `remap_checkpoint_axial(...)` function with linear interpolation in normalized axial coordinate $\xi \in [0, 1]$ (preserving `inf` in `dnbr`/`chf` and validating `(n_ch, n_gap)` topology).
  - `SubchannelSession.apply_initial_condition(..., allow_axial_interpolation=True, reset_time=False, for_transient=False)` supporting steady-state *warm-start* (preserving new BCs/power) and transient *restart*/continuation (auto-initializing missing `fuel_state` and `kinetics_state`).
- **Thematic Examples Catalog & `is_example` Protection (`src/pysubchannel/io/examples_catalog.py`, `examples/`):**
  - Reorganized `examples/` into thematic subfolders: `bundles/`, `grids_and_materials/`, `full_core/`, `transients/`, `benchmarks_psbt/`, `optimization_dakota/`, `multiphysics_coupling/`, and `scripts/`.
  - Overwrite protection for files inside `examples/`, carrying `case.is_example: true` in YAML or `# pysubchannel-example: true` in the first 15 lines (including user-created example files outside `examples/`).
  - New optional `initial_condition:` block and `case.is_example` field in `io/schema.py` and `io/input_file.py` with *banana* validation.
- **Standardized `<workdir>/<NAME>_RES/` Storage (`src/pysubchannel/io/result_store.py`, `io/runner.py`, `io/cli.py`):**
  - Complete per-simulation bundle (`manifest.json`, `input_snapshot.yaml`, `checkpoint.npz`, `gui_result.json`, `transient_frames.json`, `core_drilldowns.json`, `summary.json`, CSVs, and on-demand subfolders `vtk/`, `dakota/`, `coupling/`) with `stale` detection via SHA-256 hash of the snapshot.
  - CLI aligned with `--workdir`, `pysubchannel examples` subcommand (keeping `presets` alias), and automatic removal of the `is_example` flag in `pysubchannel init -o`.
- **File-Based Web GUI (`src/pysubchannel/gui/`):**
  - New modules `workspace.py` (persistence of `workdir` and recent files in `~/.pysubchannel/gui_state.json`, quick shortcuts, fast drive enumeration via `GetLogicalDrives`, safe folder creation, and instant listing without `tkinter`) and `yaml_bridge.py` (surgical patch of sidebar form into YAML preserving unmapped advanced blocks).
  - Lightweight built-in web file browser (`/api/fs/list`, `/api/fs/mkdir`) + native browser import (`<input type="file">` and *Drag-and-Drop* via `/api/case/open-content`), completely eliminating the `tkinter` subprocess (`file_dialogs.py` removed).
  - Fixed project bar (**New / Open / Examples / Save / Save As / Results & IC**), redesigned home screen, examples/results/file-browser modals, `loaded`/`stale` badge, and REST endpoints `/api/bootstrap`, `/api/examples*`, `/api/workspace*`, `/api/fs/*`, `/api/results/*`, `/api/case/*`, and `/api/download-artifact`.

### Removed
- Hardcoded presets from the graphical interface (`get_presets_catalog`, `get_transient_presets_catalog`) and `src/pysubchannel/io/presets/` directory + `io/presets.py` module, fully replaced by YAML files in `examples/` and `io/examples_catalog.py`.

---

## [0.5.0] — 2026-12-19 *(Wave 5 — Multiphysics Coupling & GCI Numerical Uncertainty)*

### Added
- **Isolated 2D Axial Deformation & Vector `pressure_out` (Rings 0A–2):**
  - Optional 2D fields (`area_z`, `wetted_perim_z`, `heated_perim_z`, `dh_z`, `gap_width_z`) in `SubchannelGeometry`, new isolated module `src/pysubchannel/backends/numba_cpu_deformed.py` with steady-state and transient `@njit(cache=True)` kernels (automatic dispatch only when `geom.has_axial_deformation` is `True`, keeping the 1D kernels in `numba_cpu.py` 100% untouched).
  - Vector outlet boundary `pressure_out` in `SubchannelSession.set_inlet_bc(...)` and readback via `get_outlet_boundary()`.
  - Thermo-mechanical coupling methods on the session: `set_axial_geometry_deformation`, `clear_axial_geometry_deformation`, `apply_rod_radius_deformation`, `set_external_rod_wall_heat_flux`, `set_external_fuel_doppler_temperature`, addition of `"t_bulk"` + actual HTC in `get_structural_boundary()`, and full persistence in `SessionCheckpoint` (in-memory and `.npz`).
- **Decoupled Multiphysics Layer (`src/pysubchannel/coupling/`, Ring 3):**
  - `mesh_mapper.py`: `MeshMapper` conservative in power, mass flow, and enthalpy flux ($\dot{m} h$) with 1:1 (`identity_1to1`), 1D axial, 2D CSR box, 3D Cartesian grid, unstructured cell, and point-cloud modes.
  - `relaxation.py`: fixed Picard, Robbins-Monro, and Aitken $\Delta^2$ relaxation.
  - `uncertainty.py`: Richardson extrapolation and **GCI** (Celik et al., 2008; Vieira et al., 2020) for scalar QoIs and axial profiles with $U_{\text{num}} = \sqrt{U_d^2 + U_{\text{MC}}^2 + U_{\text{iter}}^2}$.
  - `openmc_adapter.py` & `serpent_adapter.py`: drivers `OpenMCLibDriver`, `OpenMCSubprocessDriver`, `SerpentIFCDriver` (regular type 2 and 1:1 unstructured type 7 IFC with negative density convention `-rho_g_cm3` and `*_res.m` parser), `SurrogateNeutronicsDriver`, and `OpenMCCoupler` with optional MC statistical criterion ($\sigma(k_{\text{eff}})$ / $\sigma(P)$) and preservation of 1D rod conduction for real Doppler feedback.
  - `precice_adapter.py` & `orchestrator.py`: preCICE v3 adapter (*lazy import*), `mass_flow_enthalpy`/`velocity_temperature` modes, `robin_neumann`/`dirichlet_deformation`, implicit checkpointing via `SessionCheckpoint`, `generate_precice_config_xml` generator for 2/3/4-way scenarios, and `Multiphysics4WayOrchestrator`.
  - `fmi_adapter.py`: `PySubchannelFMUSlave` (bidirectional FMI 2.0 CS with `inlet_bc_type="enthalpy"|"temperature"`, `power_factor` working with or without PKE kinetics, `get/set/serialize/deserialize_fmu_state`), portable ZIP `.fmu` export (or lazy `pythonfmu`), lazy `FmpySlaveWrapper`, `SimplePrimaryLoopModel`, and `FMICoSimMaster` (explicit and implicit with rollback).
- **YAML, CLI, Examples & Coupling Studio GUI:**
  - Optional `coupling:` block with *banana* validation in `io/schema.py` and `io/input_file.py`; subcommands `pysubchannel coupling status|precice-config|export-fmu|fmi-manifest|gci-demo` in `io/cli.py`.
  - Standalone examples in `examples/coupling/` and `examples/inputs/acoplamento_multifisico_demo.yaml`.
  - New active **Coupling** tab in the Web GUI (`pysubchannel-gui`) with 3 sub-tabs (**OpenMC/Serpent & GCI**, **preCICE 2/3/4-Way**, **FMI 2.0 Co-Sim**), optional dependency badges, `.xml`/`.fmu` downloads, and native SVG plots.
  - Normative specification updated in `docs/PHYSICS_SPEC.md` (Section 12), `docs/ARCHITECTURE.md`, and `docs/INPUT_FILE_SPEC.md`.

---

## [0.4.0] — 2026-12-19 *(Wave 4 — Implicit Transient Solver, 0D Point Kinetics & Decay Heat)*

### Added
- **0D Point Kinetics & Decay Heat (`src/pysubchannel/data/kinetics.yaml`, `src/pysubchannel/core/kinetics.py`, `core/database.py`):**
  - Declarative database `kinetics.yaml` with presets `u235_thermal_keepin`, `pu239_thermal_keepin`, `pwr_uo2_boc`, `pwr_uo2_eoc`, **ANSI/ANS-5.1-1979 (23 groups)** and **ANS-73 (11 groups)** decay curves, and `U-239 → Np-239` actinide chain.
  - Exact exponential advancement (`-expm1`) for 6 delayed neutron precursor groups and decay groups, exact equilibrium normalization $P_0 = P_{\text{imm},0} + P_{\text{decay},0}$ for any `operating_time_s` (default `3.1536e7 s` = 1 year; supports `inf`), and Doppler/moderator/density reactivity feedback.
  - `cp(T)` tables in `src/pysubchannel/data/materials.yaml` and new materials `inconel_600`, `boron_nitride`, `alumina`, and `psbt_heater_uniform`.
- **1D Transient Radial Conduction & PSBT Electric Heater Tube (`src/pysubchannel/core/fuel.py`):**
  - Coupled TDMA `@njit(cache=True)` kernels with effective specific heat `cp_eff` / exact internal energy `u(T)` (`compute_rod_stored_energy_j`), support for `rod_type="heater_tube"` (hollow or with internal `BN`/`Al2O3` insulator and axially variable thickness `r_clad_inner_z`), and `solve_core_fuel_rods_transient` in CSR topology.
- **Pre-CHF Implicit Transient SIMPLE Solver (`src/pysubchannel/backends/numba_cpu.py`, `backends/linear_solvers.py`, `backends/base.py`):**
  - Backward Euler `solve_transient_step` (mass, momentum, and energy with compressibility stabilization disabled in *polish* mode), explicit pre-CHF envelope guards (`m_dot >= 0`, `h <= h_g`), and full preservation (bit-for-bit) of `solve_steady_state`.
- **Session, Checkpoints, *Tight* Picard & Dynamic Spider (`src/pysubchannel/session.py`, `core/state.py`, `core/core_map.py`):**
  - In-memory and atomic `.npz` (`allow_pickle=False`) `SessionCheckpoint`, `SubchannelSession.solve(dt=...)` / `solve_monitored(...)` with `UserWarning` on cold start, automatic sub-stepping (`dt/2` down to `transient_dt_min`) with clean *rollback*, *tight* Picard loop `kinetics/decay ↔ rod ↔ fluid`, `DNBR` based on actual wall heat flux `q''_wall`, combined energy balance (fluid + rod + $-V\Delta P/\Delta t$), and `CoreModel.with_spider_insertion(...)`.
- **YAML Interface, CLI, ParaView `.pvd` & Examples (`src/pysubchannel/io/`):**
  - `transient:`, `kinetics:`, and `decay_heat:` blocks in `schema.py`/`input_file.py` with *banana* validation, time/reactivity units (`ms`, `min`, `h`, `d`, `yr`, `pcm`, `$`, `dk/k`), `TimeSchedule` curves (inline/CSV) and `PowerField3DSchedule` (`.npz` and `.h5` with lazy sliced reading), `TransientRunner` with decimated snapshots, `export_pvd_collection` in `vtk_export.py`, and CLI command `pysubchannel db kinetics [name]`.
  - Updated documentation in `docs/PHYSICS_SPEC.md` (Section 11), `docs/ARCHITECTURE.md`, and `docs/INPUT_FILE_SPEC.md`, plus 4 ready-to-run examples in `examples/inputs/`: `transiente_lofa_pwr3x3.yaml`, `transiente_scram_decaimento.yaml`, `transiente_ria_cinetica.yaml`, and `transiente_psbt_7t_dp.yaml`.
- **Transient Web GUI (`src/pysubchannel/gui/`):**
  - `Steady-State / Transient` selector, 5 presets (`scram_decay`, `lofa_coastdown`, `power_ramp`, `depressurization`, `ria_pke`), `[t, value]` curve editor, 0D PKE and decay heat *toggles*, SSE streaming of `transient_step` events with `STOP` button, new **Time Series** tab with native SVG plots, *playback* bar coupled to 2D/1D maps, and `timeseries.csv` / `.pvd`+`.vtu` `.zip` export.
- **OECD/NEA PSBT `v0.4.0` Validation (`validation/psbt/results/v0.4.0/`):**
  - Added `build_bundle_rod_power`, `build_psbt_heater_rod_spec`, `run_section_34_transient_b7_dynamic`, and `run_section_36_transient_dnb_dynamic` (parallelized via `ProcessPoolExecutor` with default `--transient-dt 0.2`), preserving quasi-steady results side-by-side and **zero regression (`delta = +0.0000`)** on all 7 steady-state/QS metrics vs. `v0.3.0`.
  - **Dynamic 7T (`dt = 0.2 s`):** mean RMSE reduced from `0.0572` (QS) to **`0.0537`** (`-6.1%`; `SCF 0.0431`), with `max_mass_err = 5.73e-16` and `max_energy_err = 1.16e-12` (below the initial target `0.050` due to the steady-state void bias at the upper elevation of `7T_DP`, `0.0957` vs. SCF `0.0743`, documented in `validation/psbt/results/v0.4.0/REPORT.md`).
  - **Transient DNB 11T/12T (`dt = 0.2 s`):** critical power relative RMSE **`1.57%`** (vs. `1.55%` QS and `2.51%` SCF).

### Fixed
- **Numba dispatcher cache miss in transient kernels (`src/pysubchannel/backends/numba_cpu.py`):** explicit passing of default arguments in `solve_pressure_correction_pcg_ssor_transient_kernel` (`600, 1.45`), `_solve_energy_implicit_transient_kernel`, and `_solve_energy_implicit_transient_kernel_colored_parallel` (`250, 1.0e-13`), eliminating `Dispatcher._compile_for_args` recompilation/re-dispatch on every outer iteration.
- **Transient stability at small `dt`, PKE/finiteness guards, and GUI playback (`docs/PHYSICS_SPEC.md`, `core/kinetics.py`, `session.py`, `backends/numba_cpu.py`, `backends/linear_solvers.py`, `io/transient_runner.py`, `gui/`):** subtracted continuity form (Patankar/CTF) in implicit transient energy kernels (serial and colored parallel), liquid compressibility *fallback* in subcooled boiling, continuous density under-relaxation and two-stage polishing, denominator/overflow guards in 0D point kinetics and finiteness/singularity guards in `solve_pressure_correction_direct`/`solve_transient_step` (eliminating `RuntimeWarning` and `MatrixRankWarning`), Picard feedback under-relaxation, full field capture per snapshot (`fields_cell`, `fields_node`, `fuel`, `core_assemblies`) for real 2D/1D/radial map animation during *playback*, automatic qualification of default units on transient curves (`pcm`, `MPa`, `C`/`K`) with preservation of compatible curves when enabling PKE, and explicit display of failures/*rollbacks* in `#error-banner` and GUI status.

---

## [0.3.2] — 2026-12-13 *(Heterogeneous Cores, Distinct Fuel Assemblies & Anomalous Fuel)*

### Added
- **Distinct Fuel Assemblies in the Same Core (`src/pysubchannel/core/core_map.py`):**
  - New optional `CoreAssemblyTypeSpec` accepted in `ReactorCoreBuilder(..., assembly_types=..., assembly_type_map=...)` allowing assemblies from distinct designs/vendors to be distributed inside the same core structural pitch (`assembly_pitch`, `height`), varying rod/guide tube diameters, guide tube layout, local pitch/mesh, lower/upper nozzles (`lower_nozzle_k`, `lower_nozzle_blockage`, `upper_nozzle_k`, `upper_nozzle_blockage`), spacer grids, and 1D radial rod properties.
  - Area-weighted convex combination ($f_{i,t} = A_{i,t}/A_i$) in shared subchannels (`boundary_mode="shared"`) at the interface between distinct types and automatic 1-to-$N$ connection between lattices of different pitch or `n_rods`.
  - Type metadata propagated to `AssemblySlotInfo`, `AssemblySummary`, `CoreModel`, CSV tables (`assemblies.csv`), `summary.json`, GUI drill-down, and `assembly_type_id` field in 3D VTK (`export_core_vtu`).
- **Exact Anomalous Fuel Modeling (*Swelling*, Lateral *Bowing* & Axial Blockages):**
  - `rod_diameter_overrides` (*swelling*/*ballooning* of individual pins) and `rod_bowing_offsets` (lateral displacement `[dx, dy]`) compiled via closed-form analytical circle–rectangle intersection (`circle_rect_area_and_arc`, conserving area $\pi R^2$ and perimeter $2\pi R$ exactly to machine precision $< 10^{-15}$), exact Euclidean gap width $s_g = \|\mathbf{x}_b - \mathbf{x}_a\| - (R_a + R_b)$, exact angular rod→subchannel power splitting, and strict physical guard against pin-to-pin collision/interpenetration.
  - `LocalAxialBlockageSpec` and heterogeneous grid compiler (`build_heterogeneous_grid_aligned_z_nodes`, `compile_heterogeneous_core_spacer_grids` in `src/pysubchannel/core/grids.py`): aligns the shared `z_nodes` axial mesh to the union of grid and axial blockage faces across all active types, distributing $K$ / Rehme $\varepsilon^2$ losses conservatively ($\Delta z_n / L_g$) across multi-cell grids, and applying Idelchik/Borda-Carnot axial blockages per entire assembly or specific `[iy, ix]` subchannels.
- **Heterogeneous Per-Rod 1D Radial Conduction (`src/pysubchannel/core/fuel.py`, `session.py`):** `solve_core_fuel_rods` accepts contiguous per-rod SoA arrays (`rod_r_fuel`, `rod_r_clad_inner`, `rod_r_clad_outer`, `rod_h_gap`), preserving exact surface heat flux across assemblies of different diameters, swollen rods, and anomalous assemblies with degraded *gap*.
- **OpenMC-Style YAML Interface + "Banana" Diagnostics (`src/pysubchannel/io/`):**
  - New optional keys under `geometry` (`assembly_types`, `assembly_type_map`, `assembly_type_overrides`, including `rod_diameter_overrides`, `rod_bowing_offsets`, `local_blockages`, `lower_nozzle_k`, `upper_nozzle_k`, `spacer_grids`, and per-type `fuel`) with full unit support (`mm`, `um`, `m`, `W/(m^2*K)`), YAML round-trip, and *banana* validation (including typo suggestions and early pin-collision detection).
  - New official readable preset [`src/pysubchannel/io/presets/core_heterogeneous_mixed.yaml`](src/pysubchannel/io/presets/core_heterogeneous_mixed.yaml) (11th official preset) and educational example [`examples/inputs/nucleo_heterogeneo_anomalo.yaml`](examples/inputs/nucleo_heterogeneo_anomalo.yaml).
- **Full Web GUI Integration (`src/pysubchannel/gui/`):**
  - New presets in the **Full Core** module: **Heterogeneous 3×3 + Anomalous Core**, **SMR NuScale NPM-160 Reactor (37 elem., H = 2.0 m)**, and **Custom SMR Reactor (21 elem. 7×7 from scratch)**, plus a dedicated sidebar panel (*Distinct Assemblies & Anomalous Fuel*) with quick example fill for `assembly_types` and map/overrides.
  - Enhanced 2D core visualization with categorical `assembly_type_id` field (*Assembly Type* + legend per type), heterogeneity badge, dashed amber highlight for assemblies with localized axial blockage, and type/blockage display in tooltip, *drill-down*, and inspector.
  - New **YAML File** tab (single-input Studio + real-time *banana* validator) with browser for all 11 official presets and 7 educational examples, `.yaml` upload/download, automatic YAML generation from the current GUI configuration (`POST /api/yaml/export`), interactive validation (`POST /api/yaml/validate`), and execution with SSE streaming to the Console and full visualizations (`POST /api/yaml/run` and `/api/yaml/start`).
- **Specification & Tests:** Section 10.6 in `docs/PHYSICS_SPEC.md`, update to `docs/INPUT_FILE_SPEC.md`, new `tests/test_heterogeneous_core.py` suite, and expanded `tests/test_gui.py` (analytical verification of circle–rectangle intersection and exact conservation of area/perimeter/gaps under *bowing*, exact mass/energy conservation in heterogeneous cores, 2×2 heterogeneous symmetry, flow diversion by nozzle/grid/diameter, localized axial blockage, per-rod 1D conduction, YAML round-trip, *banana* errors, and new GUI endpoints/presets).

---

## [0.3.1] — 2026-12-13 *(OpenMC-Style Single-File YAML Interface + OpenFOAM-Style "Banana" Feature)*

### Added
- **Single-File Input Layer (`src/pysubchannel/io/input_file.py`, `io/schema.py`, `io/units.py`, `io/runner.py`):**
  - Declarative single-file `.yaml` / `.json` input covering all PySubchannel physical modes: **`bundle`** (bundles and full assemblies `westinghouse_17x17`, `kwu_16x16`, `westinghouse_16x16`, guide tubes, spacer grids, and radial/axial profiles), multi-scale **`core`** (BEAVRS 17×17, mini-cores, and custom `core_mask` in 0/1 or ASCII, `lumped_1ch`/`lumped_4ch`/`zooming`/`pin_by_pin`, *bypass* channel, lower/upper nozzles, partial/total local blockages, and RCCA spider), and **`psbt`** (subchannels S1–S4 and 5×5 B5 bundle with built-in official cases).
  - **Strict SI + optional explicit units (`io/units.py`):** pure numbers are always interpreted in SI; human-readable strings with units (`15.5 MPa`, `296 C`, `12.6 mm`, `24 kW/m`, `3411 MW`, `10000 W/(m^2*K)`) are converted at the Ring 3 boundary preserving 100% of the core SI contract.
  - **OpenMC-Style Python API (`pysubchannel.io`):** `SimulationInput.from_file(...)`, `from_yaml(...)`, `from_dict(...)`, `from_template(...)`, `to_yaml(...)`, `build()`, `run()`, and `run_input_file(...)`, with optional integrated export of `summary.json`, CSV tables (`outlet.csv` / `assemblies.csv` and `axial_hot.csv` axial profile), and 3D VTK meshes (`.vtu`).
- **Interactive OpenFOAM-Style "Banana" Diagnostics (`src/pysubchannel/io/schema.py`):**
  - Any invalid input, typo, incompatible unit, number out of physical range, unknown key, cross-field inconsistency (e.g., `rod_diameter >= pitch`, `t_inlet >= T_sat`), missing required field, or explicit query using `banana` (or `?` / `help`) raises `InputValidationError` in the standardized **`"Oops! That's not right ... We expected something like this:"`** format, with **YAML line number** tracking, duplicate key detection, typo suggestions (`Did you mean ...?`), short variable description, complete list of options or accepted numeric range/units, and **`Minimum required to run`** block when required fields are missing.
- **Official Presets as Readable YAML Files (`src/pysubchannel/io/presets/`, `io/presets.py`):** all 10 official presets (`pwr_3x3.yaml`, `westinghouse_17x17.yaml`, `kwu_16x16.yaml`, `westinghouse_16x16.yaml`, `core_beavrs_17x17.yaml`, `core_minicore_3x3.yaml`, `core_nuscale.yaml`, `core_custom_reactor.yaml`, `psbt_b5_51121.yaml`, and `psbt_s1_12223.yaml`) are complete, commented, directly executable YAML files (no hidden parameters in Python), supporting inheritance via `preset: <name_or_path.yaml>` at the top level or under `geometry.preset`, and direct inspection via `pysubchannel presets [name]`.
- **Unified CLI (`pysubchannel` / `python -m pysubchannel`, `src/pysubchannel/io/cli.py`, `src/pysubchannel/__main__.py`):**
  - `pysubchannel run caso.yaml` (or shorthand `pysubchannel caso.yaml`), `pysubchannel validate caso.yaml [--check-build]`, `pysubchannel presets [name]`, `pysubchannel init [preset] [-o caso.yaml]`, `pysubchannel schema [path]` (aliases `banana`, `help-input`), and `pysubchannel --version`.
- **Specification, Examples, and Tests:** created `docs/INPUT_FILE_SPEC.md`, updated `docs/ARCHITECTURE.md` (Ring 3), added 6 ready-to-run YAML files in `examples/inputs/` — highlighting the **NuScale NPM-160** SMR (`nuscale_smr.yaml`, 37 NuFuel-HTP2™ 17×17 assemblies under natural circulation) and the educational example of a reactor built 100% by the user (`reator_customizado_completo.yaml`, 21 7×7 assemblies without hidden presets), plus `pwr_3x3.yaml`, `westinghouse_17x17.yaml`, `beavrs_quarter_zooming.yaml`, and `psbt_b5_51121.yaml` — and a comprehensive new test suite `tests/test_input_file.py` validating all *banana* workflows, file-based presets, exact conservation, 1D analytical case, 2×2 symmetry, multi-scale core, PSBT, YAML round-trip, and CLI.

### Fixed
- **Volumetric gamma heating in unheated *bypass* channel (`src/pysubchannel/backends/numba_cpu.py`):** in the two-phase property and DNBR kernels (`_update_properties_two_phase_kernel*` and `_compute_dnbr_kernel*`), channels with zero heated perimeter (`heated_perim[i] <= 1e-12`, such as the *bypass* channel with `gamma_heating_fraction > 0`) now use $q''_{\text{wall}} = 0$ instead of dividing $q'$ by `1e-12`, preserving volumetric enthalpy heating without triggering spurious subcooled wall boiling or DNBR (zero effect on all heated-rod channels and on the PSBT baseline).

---

## [0.3.0] — 2026-12-13 *(Wave 3 — Multi-Scale PWR Core Analysis, Nozzles, Blockages & RCCA Spider)*

### Added
- **Multi-Scale Core Builder (`src/pysubchannel/core/core_map.py`):** `ReactorCoreBuilder` and `CoreModel` with support for arbitrary 2D maps and **Westinghouse 17×17 VERA/BEAVRS preset (193 assemblies)** in **`360°` (`full`)** and **`1/4` (`quarter`)** symmetry (with exact physical centroid preservation for 1/4 vs. 360° equivalence), **`lumped_1ch`**, **`lumped_4ch`**, **2-way monolithic Zooming**, and **Full-Core `pin_by_pin`** (~14,076 subchannels in 1/4 BEAVRS) fidelities, inter-assembly boundaries `shared` (CTF/SUBCHANFLOW default) and `split`, self-calibrated parallel **bypass** channel (`CoreBypassSpec`), and double-count-free aggregation (`summarize_by_assembly`).
- **Lower/Upper Nozzles, Partial/Total Blockages, and RCCA Spider Position (`src/pysubchannel/closures/nozzles.py`, `core/geometry.py`, `core/core_map.py`, `backends/numba_cpu.py`):**
  - Pure `@njit(cache=True)` SI closures: `blockage_loss_coefficient` (Idelchik / Borda-Carnot) and `spider_proximity_factor` (normalized exponential decay between ARO=0 and ARI=1).
  - Specifications `LowerNozzleSpec`, `UpperNozzleSpec`, and `SpiderSpec` for localized nozzle losses, *orificing*, **partial** ($\varepsilon \in (0, 1)$) or **total** ($\varepsilon = 1 \Rightarrow \dot{m}_{\text{in},i}=0$ or $\dot{m}_{\text{out},i}=0$ with 100% conservative lateral redistribution and topological validation against invalid total blockage) local blockages per assembly or subchannel, plus additional upper pressure loss due to control-rod spider proximity.
- **Uniform-Pressure Lower Plenum and Parallel Scalable Solver (`src/pysubchannel/backends/linear_solvers.py`, `backends/numba_cpu.py`, `backends/base.py`):**
  - `inlet_bc_mode="uniform_pressure"` mode with plenum pressure node implicitly coupled to the SPD $P'$ system, equalizing inlet pressure between active assemblies and *bypass* with exact conservation of total mass flow.
  - Parallel Numba kernels (`@njit(cache=True, parallel=True)`) automatically activated for `n_ch >= 64`, parallel graph-colored Gauss-Seidel energy solver, matrix-free PCG with symmetric 2-level V-cycle preconditioner (axial `Line-TDMA` + Galerkin coarse space, `linear_solver="pcg_2level"`), optional MIT **`pyamg`** integration (`pip install -e ".[fullcore]"`, `linear_solver="pcg_pyamg"` with AMG hierarchy caching), and `direct_solver_max_unknowns` safety guard against `spsolve` RAM exhaustion.
- **Generalized 1D Radial Conduction in CSR (`src/pysubchannel/core/fuel.py`, `session.py`):** parallel `solve_core_fuel_rods` for arbitrary rod↔subchannel topologies (fine real pins and *coarse* representative rods), `SubchannelSession.from_core(...)`, `set_core_power(...)`, and per-rod thermo-structural boundary in `get_structural_boundary()`.
- **Binary Base64 VTK Export & Reorganized GUI (`src/pysubchannel/io/vtk_export.py`, `gui/`):** vectorized base64 binary `export_core_vtu(..., binary=True)` (zero external dependencies, scalable to $>10^5$ cells); web interface reorganized into **3 master tabs** (**Subchannel** with Dakota module, **Full Core** with 5 presets including pin-by-pin 1/4 BEAVRS, nozzle/blockage/spider controls, 2D map + *drill-down* via `GET /api/core/assembly`, and **Coupling** *Soon*); **real-time Console/Terminal tab** (SSE streaming `/api/simulate/start|stream|cancel`, live $\log_{10}$ plot of SIMPLE residuals, proactive `pcg_pyamg` instability warnings, and oscillation detection); **Stop (`STOP`) button** with safe solver cancellation; and educational example `examples/run_core_multiscale.py`.
- **Specification, Governance, and Tests:** Section 10 of `docs/PHYSICS_SPEC.md`, update to `docs/ARCHITECTURE.md` and `tests/test_architecture.py` (Ring 2 `core_map` and `pyamg` guard), new suite `tests/test_core_multiscale.py` (including real 1/4 BEAVRS 17×17 `pin_by_pin` case with `n_z=12` and `pyamg` test), and frozen baseline `validation/psbt/results/v0.3.0/` confirming **delta `+0.0000`** on all PSBT metrics vs. `v0.2.5`.

---

## [0.2.5] — 2026-12-13 *(Validated Baseline — Enhanced Steady-State Physical Models)*

### Added
- **EMVD Void Drift — Lahey & Moody (1977) (`lahey_moody_emvd_enthalpy_offset` in `src/pysubchannel/closures/two_phase.py`):** configurable option via `SolverConfig.void_drift_model` (`"none"` default EM aligned with SUBCHANFLOW/PSBT, or `"lahey_moody"` for EMVD with `void_drift_km=1.4`), preserving zero net mass transfer, M-matrix in energy, and exact conservation.
- **Beus Two-Phase Turbulent Mixing Multiplier (1970, WAPD-T-2438) (`beus_two_phase_mixing_multiplier` in `src/pysubchannel/closures/two_phase.py`):** pure SI `@njit(cache=True)` implementation, Wallis *slug*–annular transition ($x_M$) and hyperbolic decay with asymptote $x_0$, selectable via `SolverConfig.two_phase_mixing_model` (`"beus"` default or `"none"`) and `beus_theta_m` (default `5.0`), preserving zero net mass transfer and exact energy conservation.
- **Chexal-Lellouche Void Fraction (1992) + Bowring Subcooled Boiling (1962) (`void_fraction_chexal_lellouche` and `bowring_levy_quality` in `src/pysubchannel/closures/two_phase.py`):** pure SI `@njit(cache=True)` implementations, selectable via `SolverConfig.void_model` (`"chexal_lellouche"` default, `"drift_flux"`, or `"hem"`) and `SolverConfig.subcooled_boiling_model` (`"bowring"` default or `"saha_zuber"`).
- **Broad-Range EPRI-1 / Columbia CHF Correlation (`chf_epri_si` in `src/pysubchannel/closures/two_phase.py`):** pure SI `@njit(cache=True)` implementation of Reddy & Fighetti (1983, EPRI-NP-2609), covering $P \in [1.38,\,16.9]\text{ MPa}$ and $x_e \in [-0.25,\,0.75]$, with non-uniform axial flux factor $C_{\text{nu}}$, optional cold-wall factors ($F_A, F_C$), and spacer grid factor ($F_g$), selectable via `SolverConfig.chf_model` (`"epri"` default or `"w3"`).
- **Generic S1–S4 Builder:** added `build_psbt_single_channel_geometry(channel_type, n_z, height)` (with `PSBT_SINGLE_CHANNEL_TABLE13`) covering S1, S2, S3, and S4, reused directly by `validation/psbt/scripts/run_validation.py`.
- **Validated Baseline `v0.2.5` (`validation/psbt/results/v0.2.5/`):** full PSBT campaign (Sections 3.1 to 3.6), comparative report (`REPORT.md`), KPIs (`summary.json`), case-by-case results (`validation_results.json`), and 6 comparative plots in SVG and PNG.

### Fixed
- **PSBT Exercise 1 Experimental Geometry (`src/pysubchannel/benchmarks/psbt.py`):** corrected `build_psbt_s1_geometry()` dimensions to the official values of Table 13, OECD/NEA PSBT Volume I ($A = 107.098\text{ mm}^2$, $P_h = 29.845\text{ mm}$, $P_w = 54.645\text{ mm}$, $D_h = 4A/P_w \approx 7.840\text{ mm}$), replacing the previous nominal bundle cell values ($A = 87.878\text{ mm}^2$, $P_w = 29.845\text{ mm}$).
- **Specification and tests:** updated Sections 5.1, 5.2, 5.5, 5.10, 5.11, and 8 of `docs/PHYSICS_SPEC.md` and expanded the suite to 67 tests in `tests/` (including `v0.2.5` baseline integrity and regression against `v0.2.0`).

### Quantitative Summary of PSBT Baseline (`v0.2.0` → `v0.2.5`)

| PSBT Campaign (Imke & Sanchez, 2012) | PySubchannel `v0.2.0` | **PySubchannel `v0.2.5`** | SUBCHANFLOW 2.1 (Ref.) |
| :--- | :---: | :---: | :---: |
| **3.1 Individual Subchannels S1–S4** ($N=124$) | RMSE $\alpha = 0.0747$ | **RMSE $\alpha = 0.0487$** (`−34.8%`) | RMSE $\alpha = 0.0498$ |
| **3.2 Single-Phase Mixing A1** ($2,124$ pts, $\beta=0.06$) | RMSE $= 4.62\text{ °C}$ | **RMSE $= 4.62\text{ °C}$** (`95.4%`) | RMSE $= 4.84\text{ °C}$ (`95.2%`) |
| **3.3 Steady-State Bundle B5** ($N=73$, 3 elevations) | RMSE $\alpha = 0.0613$ | **RMSE $\alpha = 0.0473$** (`−22.8%`) | RMSE $\alpha = 0.0473$ |
| **Ex. I-4 Pressure Drop 7T-PI** ($t=0\text{ s}$) | $\Delta P = 1.65\text{ kg/cm}^2$ | **$\Delta P = 1.65\text{ kg/cm}^2$ (+3.1%)** | $\Delta P = 2.02\text{ kg/cm}^2$ (+26.3%) |
| **3.4 B7 Transients — 7T Series** (4 cases) | RMSE $\alpha = 0.0542$ *(QS)* | RMSE $\alpha = 0.0572$ *(QS)* | RMSE $\alpha = 0.0431$ *(Trans.)* |
| **3.5 Steady-State DNB A0–A13** ($N=422$) | `16.25%` (`14.85%` at $P\ge 6.9$) | **`9.61%`** (**`8.76%`** at $P\ge 6.9$) | `8.90%` |
| **3.6 Transient DNB 11T/12T** (8 cases, Tab. 10) | `3.47%` (`6.0 s`) *(QS)* | **`1.55%`** (**`3.08 s`**) *(QS)* | `2.51%` (`3.8 s`) *(Trans.)* |

---

## [0.2.0] — 2026-12-13 *(Validated Baseline — Boundary of This Version)*

### Consolidated Capabilities
- **SoA + Numba Thermal-Hydraulic Core (`@njit(cache=True)`):** coupled `SIMPLE` solver on staggered mesh with PCG/SuperLU, exact conservation of mass ($< 10^{-15}$) and energy ($< 10^{-12}$), wall/symmetry boundary conditions, configurable radial/axial profiles, and full PWR arrays ($16 \times 16$ KWU/Westinghouse and $17 \times 17$).
- **Two-Phase Flow (Phase 2):** IAPWS-IF97 `FluidTable2D` with `.npz` binary serialization, subcooled boiling (Saha-Zuber + Levy), void fraction (Zuber-Findlay Drift-Flux and HEM), friction multiplier (Müller-Steinhagen & Heck), heat transfer (Thom), and CHF/DNBR (Westinghouse W-3 + Tong spacer factor $F_s$).
- **Detailed Spacer Grids (Wave 1):** axial mesh aligned to grid faces, pressure losses (`direct`, `rehme`, `detailed_geometric`), mixing vanes (`checkerboard_swirl`), and CHF/HTC enhancement factor.
- **1D Radial Fuel Rod Conduction:** $\text{UO}_2$ pellet (Fink 2000) + helium *gap* + Zircaloy-4 (MATPRO/IAEA) + Rowlands effective temperature.
- **Performance, Dakota Optimization & Web GUI Module (Wave 2):** `PerformanceEvaluator`, `pysubchannel-dakota` driver, multi-objective Pareto / NSGA-II analysis, and local web GUI (`pysubchannel-gui`) with 3D VTK export (`.vtu`).
- **Full OECD/NEA PSBT Validation Suite (`validation/psbt/`):** experimental database + SUBCHANFLOW 2.1 curves (`psbt_reference_dataset.json`), compressed IAPWS-IF97 table (`iapws_psbt_full.npz`), local runners (`run_psbt_validation.bat` / `.sh`), SVG/PNG plot generator, and frozen results in `validation/psbt/results/v0.2.0/`.

### Quantitative Summary of PSBT Baseline (`v0.2.0`)

| PSBT Campaign (Imke & Sanchez, 2012) | PySubchannel `v0.2.0` | SUBCHANFLOW 2.1 (Ref.) | Notes |
| :--- | :---: | :---: | :--- |
| **3.1 Individual Subchannels S1–S4** ($N=124$) | Mean RMSE $\alpha = 0.075$ | Mean RMSE $\alpha = 0.050$ | Drift-Flux outperforms HEM in S1, S2, and S4. |
| **3.2 Single-Phase Mixing A1** ($2,124$ pts, $\beta=0.06$) | **RMSE $= 4.62\text{ °C}$** (`95.4%` in ±10 °C) | RMSE $= 4.84\text{ °C}$ (`95.2%` in ±10 °C) | 59/59 converged; optimum at $\beta=0.05$ (`4.49 °C`). |
| **3.3 Steady-State Bundle B5** ($N=73$, 3 elevations) | Mean RMSE $\alpha = 0.061$ | Mean RMSE $\alpha = 0.047$ | Mean quality B5–B8 vs. Tab. AII-1: RMSE $\le 0.0037$. |
| **Ex. I-4 Pressure Drop 7T-PI** ($t=0\text{ s}$) | **$\Delta P = 1.65\text{ kg/cm}^2$ (+3.1%)** | $\Delta P = 2.02\text{ kg/cm}^2$ (+26.3%) | OECD/PSBT reference: $1.60\text{ kg/cm}^2$. |
| **3.4 B7 Transients — 7T Series** (4 cases) | Mean RMSE $\alpha = 0.054$ *(QS)* | Mean RMSE $\alpha = 0.043$ *(Trans.)* | Quasi-steady evaluation ($dt>0$ solver in Wave 4). |
| **3.5 Steady-State DNB A0–A13** ($N=422$) | Rel. RMSE `16.3%` (`14.9%` at $P \ge 6.9\text{ MPa}$) | Rel. RMSE `8.9%` | W-3 + Tong $F_s$ (`9.8%` in A13; bias `−0.2%` in A4). |
| **3.6 Transient DNB 11T/12T** (8 cases, Tab. 10) | RMSE $Q_{\text{crit}} = 3.5\%$ *(QS)* | RMSE $Q_{\text{crit}} = 2.5\%$ *(Trans.)* | Critical power between `−5.7%` and `+3.0%` of experiment. |
