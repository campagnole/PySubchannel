# Architecture and Technical Governance — PySubchannel
> **Versão em Português:** [ARCHITECTURE_pt.md](ARCHITECTURE_pt.md)

This document defines the structural boundaries, data contracts, and evolution rules of **PySubchannel** to support **detailed spacer grids**, **multi-scale full core**, **multiphysics coupling** (OpenMC, OpenFOAM, thermo-structural OFFBEAT/FEniCSx, and FMI system codes), and **optimization with Dakota**, without degrading modularity or numerical performance.

---

## 1. Acyclic Layer Graph (Strict DAG)

Dependencies between packages are strictly unidirectional (lower layers never import higher layers). This rule is automatically verified via AST in `tests/test_architecture.py`.

```mermaid
flowchart TD
    R3["Ring 3 — External Boundaries<br/>config/ | logging_utils/ | coupling/ | optimization/ | io/ | gui/ | benchmarks/"]
    R2["Ring 2 — Builders, Session & Performance<br/>core/builders.py | core/grids.py | core/core_map.py | session.py | performance/"]
    R1["Ring 1 — Numerical Backends<br/>backends/base.py | backends/numba_cpu.py | backends/numba_cpu_deformed.py"]
    R0B["Ring 0B — Closures & Local Physics<br/>closures/ | core/fuel.py | core/kinetics.py"]
    R0A["Ring 0A — SoA Structures, Properties & Databases<br/>core/state.py | core/geometry.py | core/properties.py | core/database.py | data/*.yaml"]

    R3 --> R2
    R3 --> R1
    R3 --> R0B
    R3 --> R0A
    R2 --> R1
    R2 --> R0B
    R2 --> R0A
    R1 --> R0B
    R1 --> R0A
    R0B --> R0A
```

### Responsibilities by Ring

| Ring | Modules | Allowed Contents | Strict Prohibitions |
| :--- | :--- | :--- | :--- |
| **0A** | `core/state.py`, `core/geometry.py`, `core/properties.py`, `core/database.py`, `data/*.yaml`, `data/spacer_grid_presets/*.yaml` | SoA arrays (`float64`, `int32`, `int8`), CSR graph of subchannels/gaps, `FluidTable2D` (`.npz` + `@njit` interpolators), modular YAML databases (solid materials `materials.yaml`, kinetics/decay `kinetics.yaml`, spacer grids `spacer_grids.yaml`, citable standard assemblies `assemblies.yaml`), and file-backed spacer-grid distribution presets (`data/spacer_grid_presets/*.yaml` + user presets folder). | No closure physics, no solvers, no high-level objects. `CoolProp` is only allowed via *lazy* import inside `build_iapws_table()`. No physical material property, nuclear coefficient, grid thickness/coefficient, or spacer-grid preset may be hardcoded in source code. |
| **0B** | `closures/`, `core/fuel.py`, `core/kinetics.py` | Zero-hardcoding pluggable physical closures (`ModelRegistry` + `@register_model` + `pkgutil` auto-discovery across 7 subpackages / 14 categories), steady-state/transient 1D radial fuel rod conduction (including PSBT heater tube), 0D point kinetics, and decay heat in pure SI `@njit(cache=True)` functions. | No imports of `backends/`, `core/builders.py`, `session.py`, `coupling/`, or external dependencies. |
| **1** | `backends/` | `SolverBackend` protocol and implementations (steady-state and transient 1D SIMPLE/Numba CPU in `numba_cpu.py`, dedicated 2D axially deformed geometry in `numba_cpu_deformed.py`, preconditioned PCG, local thread/oversubscription control in `parallel.py`, lateral CSR graph partitioner in `partition.py`, distributed OpenMPI 2-level PCG and SIMPLE solvers in `mpi_linear_solvers.py` / `mpi_solver.py` with strictly lazy `mpi4py`, future C++/Rust). | Receives exclusively `SubchannelGeometry`, `SubchannelState`, `FluidTable2D`, and `SolverConfig` (plus optional `ParallelCommunicator`). Never knows about OpenMC, Serpent, preCICE, FMI, Dakota, GUI, or high-level geometries. |
| **2** | `core/builders.py`, `session.py`, `core/grids.py`, `core/core_map.py`, `performance/` | User-friendly specifications (`PWRAssembly`, `SpacerGridSpec`, `ReactorCoreBuilder`), compilation to SoA, `SubchannelSession` (concrete implementation of `CouplableThermalHydraulics`, checkpoints/rollback, `z_nodes`, axial remapping `remap_checkpoint_axial`, `apply_initial_condition`, and transient Picard), and KPI calculation. | No imports of external adapters (`openmc`, `pyprecice`, `fmpy`, `dakota`) nor of `gui/` or `io/`. |
| **3** | `config/`, `logging_utils/`, `coupling/`, `optimization/`, `grid_analyzer/`, `io/`, `gui/`, `benchmarks/` | Pydantic-validated unified configuration & preset engine (`config/schema.py`, `config/presets.py`, `config/resolver.py`, `config/flow_profile.py`, `config/feature_flags.py`), standardized diagnostic header & dual stdout/stderr/GUI loggers (`logging_utils/`), multiphysics adapters (OpenMC, Serpent, preCICE, FMI — with non-OpenMC/Serpent UI hidden by feature flag), Dakota driver, integrated Spacer Grid Analyzer (`grid_analyzer/engine.py`), declarative single-file YAML interface (`io/`), agent-friendly `--json` CLI (`list-models`, `list-presets`, `schema`, `validate`, `run --dry-run`), mandatory pre-execution `RUN_NAME_full_input_XXXX.yaml` / `RUN_NAME_XXXX.log` / `RUN_NAME_XXXX_summary.json` pipeline, VTK/PVD/HDF5 export, local Web GUI (`Assembly → Full Reactor → Coupling → Dakota → Grid Analyzer`) with dynamic `ModelRegistry` selectors, and PSBT/VERA benchmarks. | Non-SI unit conversion, Pydantic validation, preset resolution, logging, and spatial mappings live exclusively here; GPL codes (OpenFOAM/OFFBEAT) couple only *out-of-process* via preCICE. |

---

## 2. Numerical and Data Invariants

1. **Single Source of Physical Truth:** every new equation or correlation enters `docs/PHYSICS_SPEC.md` first (strict SI units, `float64`) before generating code in `src/`.
2. **SoA / `@njit(cache=True)` Boundary:**
   - All `@njit` kernels must declare `cache=True` (avoiding JIT recompilation during campaigns with hundreds/thousands of evaluations in Dakota).
   - Parameters of `@njit` functions are restricted to scalars (`float`, `int`, `bool`) and contiguous NumPy arrays (`float64`, `int32`, `int8`).
3. **Zero Heavy Dependencies in the Loop:** thermodynamic lookups exclusively use `FluidTable2D`. For parametric studies and Dakota, use `FluidTable2D.save_npz()` / `FluidTable2D.load_npz()` or `build_or_load_iapws_table()` to load IAPWS-IF97 tables in `< 5 ms` without importing `CoolProp`.
4. **Mandatory Global Conservation:**
   - Global relative mass error `< 1e-12`.
   - Global relative energy error `< 1e-11` (single-phase and two-phase).
   - Exact symmetry in symmetric arrays (`max |w'_g| < 1e-12`).
5. **MIT License in the Core:** no GPL code or library is directly imported by the core. OpenFOAM and OFFBEAT communicate exclusively via independent process (**preCICE**) in `src/pysubchannel/coupling/`.

---

## 3. Planned Extension Points (Waves 1 to 4)

### Wave 1 — Spacer Grids (`core/grids.py`)
- `SpacerGridSpec` in the Builder layer defines axial elevation, type (support, NMV, mixing vanes MV, IFM), blockage `ε` or `K_loss`, mixing intensity, and axial decay length.
- Compilation to `SubchannelGeometry` pre-computes SoA arrays: `k_grid(n_z, n_ch)`, `beta_grid_mult(n_z, n_gap)`, and `f_chf_grid(n_z, n_ch)`. The `@njit` kernels consume only the pre-compiled arrays.

### Wave 2 — Performance Module & Universal Dakota (`performance/` + `optimization/`)
- `PerformanceEvaluator` (Ring 2) extracts canonical KPIs (`min_dnbr`, `max_t_fuel_centerline`, `max_t_clad_outer`, `delta_p_core`, `pumping_power_w`, `f_delta_h`, `f_q`, balance errors, and convergence status).
- `optimization/` (Ring 3, expanded in `v0.5.7` and cleaned up in `v0.6.0`) sits on top of `SimulationInput` (`io/`) and the multiphysics runners (`coupling/`), supporting embedded `dakota:` blocks and standalone `reference_case:` study YAMLs. It exposes unified CLI `pysubchannel dakota pretest|run|deck|init|driver` and `pysubchannel-dakota`, a 4th top-level Web GUI master tab (`data-master="dakota"`), mixed/linked parameterization, `pretest.py` resource estimation, native/external/WSL Dakota engines, `artifact_policy` (`minimal | pareto_only | all`), resume via `eval_history.jsonl`, and nested campaign storage under `<CASE>_RES/dakota/<STUDY_NAME>/`. `io/schema.py` and `io/input_file.py` never import `optimization/` (avoiding circular imports; `io/cli.py` imports `optimization.cli` lazily).

### Wave 3 — Multi-Scale Full Core, Nozzles & Spider (`core/core_map.py` + `backends/`)
- Because `SubchannelGeometry` already represents any planar graph in CSR (extended with `gap_k_mult`, `gap_beta_mult`, `inlet_k_loss`, `outlet_k_loss`, `inlet_blocked`, `outlet_blocked`, and `coarse_group` in Ring 0A), `ReactorCoreBuilder` generates 3 fidelity levels over the same contract (`360°` and `1/4`, `shared` and `split` interfaces):
  1. **Lumped** (`lumped_1ch` or `lumped_4ch`) for system modeling and Dakota screening;
  2. **2-way Multi-Scale Zooming** (pin-by-pin hot assemblies coupled via inter-assembly gaps with hydraulic equivalence to *coarse* neighbors + *bypass* channel);
  3. **Pin-by-Pin Full-Core** (`360°` or `1/4`, `beavrs_17x17` OFA / `vera_17x17` Standard preset + generic 2D builder) with parallel matrix-free PCG (`prange`), 2-level preconditioner (axial `Line-TDMA` + aggregated coarse space), and optional `pyamg` (MIT).
- Includes `LowerNozzleSpec` and `UpperNozzleSpec` (lower/upper nozzle, local partial or total blockages at inlet and outlet per assembly or subchannel, and spider / RCCA position effect on upper pressure loss), `uniform_pressure` lower plenum, SoA generalization of `fuel.py`/`grids.py`, multi-scale binary 3D VTK, and 2D map with drill-down in the web GUI.

### Wave 4+ — Transients (`v0.4.0`), Multiphysics (`v0.5.0`), Pluggable Closures (`v0.6.0`), and Post-CHF/Reversal (`v0.7.0+`)
- **`v0.4.0` (Pre-CHF Transient + 0D Kinetics + Decay):** `SubchannelSession.solve(dt > 0)` in implicit Backward Euler with coupled transient radial conduction (PWR rod and PSBT heater tube), 0D point kinetics (6 groups) and dynamic decay heat (ANSI/ANS-5.1 + actinides), checkpoints/rollback (`SessionCheckpoint`), `TransientRunner`, decimated `.pvd`/`.vtu`, transient GUI, and dynamic PSBT validation (`7T`, `11T`, `12T`).
- **`v0.5.0` (Multiphysics Adapters `coupling/` — Wave 5, modularized in `v0.6.0`):** per-code subpackages with `CouplingRegistry` auto-discovery (`coupling/common/{mesh_mapper,relaxation,uncertainty,orchestrator}.py`, `coupling/openmc/{adapter,builder,runner,core_builder,core_runner,cli}.py`, `coupling/serpent/adapter.py`, `coupling/precice/adapter.py`, `coupling/fmi/adapter.py`), conservative `MeshMapper` (`< 1e-12`, 1:1 *fine-mesh* Vieira et al. 2020, 1D/2D CSR/3D/unstructured), GCI / Richardson uncertainty (Celik et al. 2008), Picard/Robbins-Monro/Aitken $\Delta^2$ relaxation, optional 2D `SubchannelGeometry` with isolated dispatch to `backends/numba_cpu_deformed.py` (1D kernels untouched), vector `pressure_out`, `t_bulk` and external `q_wall` in `SubchannelSession`. All third-party imports (`openmc`, `precice`, `fmpy`, `pythonfmu`, `h5py`) are strictly *lazy*.
- **`v0.6.0` (Clean-Slate OSS Release & Zero-Hardcoding Pluggable Closures):** unified `ModelRegistry` + `@register_model` + `pkgutil` auto-discovery under `src/pysubchannel/closures/` (14 categories) dynamically wired to Numba 1D/2D kernels via first-class `@njit(cache=True)` callables resolved once at setup, dynamic YAML/Pydantic/JSON-Schema validation, dynamic Web GUI dropdowns, and non-interactive AI-friendly CLI (`list-models`, `list-presets`, `schema --json`, `validate --json`, `run --dry-run/--json` + `RUN_NAME_XXXX_summary.json`).
- **`v0.7.0+` (Post-CHF, Axial Reversal & `FluidTable2D` v2):** complete post-CHF boiling curve with *rewet*, 2D superheated steam in `FluidTable2D` (`format_version = 2`), and iterative bidirectional *upwind* for `m_dot < 0`.

---

## 4. Automated Quality Gates

Every pull request or completed milestone must fully pass:

```bash
ruff check src tests
mypy src/pysubchannel
pytest -v
```

`tests/test_architecture.py` guarantees that no contribution (human or AI-assisted) breaks DAG boundaries, introduces objects into `@njit`, omits `cache=True`, or violates MIT core isolation.
