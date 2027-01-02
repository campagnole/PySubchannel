# PySubchannel — AI & Developer Navigation Map (`v0.6.1`)

## 1. Directory Map (5-Ring DAG: `0A → 0B → 1 → 2 → 3`)

```text
src/pysubchannel/
├── core/            # Ring 0A: SoA arrays (state.py, geometry.py, properties.py, database.py)
│                    # Ring 0B: 1D fuel conduction (fuel.py), 0D kinetics (kinetics.py)
│                    # Ring 2:  builders.py (PWRAssembly), grids.py, core_map.py
├── closures/        # Ring 0B: Zero-hardcoding pluggable physics models + ModelRegistry
│   ├── README.md    # 3-step guide to drop in a new model (<120 lines)
│   ├── registry.py  # ModelRegistry + @register_model + pkgutil auto-discovery
│   ├── base.py      # ModelMetadata, ParameterSpec, SI conventions
│   ├── friction/    # Single-phase wall friction f(Re)
│   ├── heat_transfer/  # Single-phase HTC + nucleate boiling wall superheat
│   ├── two_phase/   # Void fraction, subcooled boiling (NVG), two-phase friction phi_lo^2
│   ├── mixing/      # Two-phase turbulent mixing multiplier & void drift (EMVD)
│   ├── chf/         # Critical Heat Flux (CHF / DNB) correlations
│   ├── spacer_grids/# Grid pressure loss (static & Re-dependent), mixing decay, YHL HTC
│   └── nozzles/     # End-nozzle blockage & RCCA spider proximity closures
├── backends/        # Ring 1: NumbaCPUBackend (1D, 2D deformed, linear solvers, local/MPI parallel & partition)
├── session.py       # Ring 2: SubchannelSession implementing CouplableThermalHydraulics + checkpoints
├── performance.py   # Ring 2: Assembly/core KPI evaluation
├── config/          # Ring 3: Pydantic v2 preset schemas, resolver, feature flags
├── io/              # Ring 3: YAML parser/schema ("banana"), CLI, runner, MPI/HPC launcher, VTK/PVTU/CSV export
├── gui/             # Ring 3: Local Web GUI (server.py, service.py, yaml_bridge.py, static/)
├── coupling/        # Ring 3: Pluggable multiphysics subpackages + CouplingRegistry
│   ├── README.md    # 3-step guide to add a new coupling adapter
│   ├── registry.py  # CouplingRegistry + @register_coupling_adapter + pkgutil auto-discovery
│   ├── common/      # Shared MeshMapper, FieldRelaxer, GCI uncertainty, 4-way orchestrator
│   ├── openmc/      # OpenMC bundle & core builders, runners, drivers, and CLI
│   ├── serpent/     # Serpent 2 IFC (type 2 & 7) adapter
│   ├── precice/     # preCICE v3 out-of-process adapter (OpenFOAM / OFFBEAT)
│   └── fmi/         # FMI 2.0 Co-Simulation slave, .fmu exporter, and master
├── optimization/    # Ring 3: Universal Dakota / SciPy optimization, UQ drivers & OpenMPI eval pool
├── grid_analyzer/   # Ring 3: Experimental spacer-grid correlation benchmarking
├── benchmarks/      # Ring 3: OECD/NEA PSBT benchmark geometries & reference data
└── data/            # Built-in YAML databases (materials, kinetics, spacer_grids, assemblies, presets)

examples/            # Ready-to-run YAML inputs, starter templates (examples/templates/), INPUT_GUIDE.md
validation/psbt/     # Official PSBT validation scripts & v0.4.0 reference report
docs/                # PHYSICS_SPEC.md, ARCHITECTURE.md (+ Portuguese *_pt.md mirrors)
tests/               # Pytest verification, conservation, architecture DAG, and CLI suites
```

---

## 2. Where to Go for Common Tasks

| Goal | Minimal Files / Commands to Read or Run |
| :--- | :--- |
| **Add a new closure / correlation** | Read `src/pysubchannel/closures/README.md` + `<category>/_base.py` + `<category>/_template.py`, copy template, add unit test. Zero edits needed in solver, schema, CLI, or GUI. |
| **Generate & validate a YAML input** | Read `examples/INPUT_GUIDE.md` + copy from `examples/templates/`; inspect models & schema via `pysubchannel list-models --json`, `pysubchannel list-presets --json`, `pysubchannel schema --json`; validate via `pysubchannel validate <file.yaml> --json`. |
| **Run a simulation non-interactively** | Dry-run compile: `pysubchannel run <file.yaml> --dry-run --json`. Full run: `pysubchannel run <file.yaml> --json` → read compact `RUN_NAME_XXXX_summary.json`. |
| **Add/edit materials, grids, kinetics** | Edit `src/pysubchannel/data/{materials,spacer_grids,kinetics}.yaml` (no hardcoded constants in Python). |
| **Modify SIMPLE numerical solver** | Read `docs/PHYSICS_SPEC.md` + `src/pysubchannel/backends/base.py` + `numba_cpu.py` (1D) or `numba_cpu_deformed.py` (2D). |
| **Add a multiphysics adapter** | Read `src/pysubchannel/coupling/README.md` + `coupling/_template/` + `.agents/skills/add-coupling-adapter/SKILL.md`. |
| **Debug Web GUI or YAML bridge** | `src/pysubchannel/gui/{server.py,service.py,yaml_bridge.py}` + `static/{index.html,app.js}`. |

---

## 3. Global Conventions

- **Strict SI Units (`float64`):** `m`, `kg`, `s`, `Pa`, `K`, `W`, `J/kg`, `kg/(m^2*s)`, `W/m`, `W/m^2`. Unit conversion from YAML strings occurs only in Ring 3 (`io/units.py`).
- **Array Indexing (Staggered SoA):**
  - Axial node fields (`pressure`, `enthalpy`, `mass_flow`, `density`, `temperature`, `void_fraction`): `(n_z + 1, n_ch)` where `n = 0` is inlet (`z = 0`) and `n = n_z` is outlet (`z = H`).
  - Axial cell fields (`linear_power`, `chf`, `dnbr`, `k_grid`, `k_grid_eff`): `(n_z, n_ch)`.
  - Lateral crossflow (`cross_flow`): `(n_z + 1, n_gap)` with `cross_flow[n + 1, g]` active on cell `n`.
- **Numba Hot-Loop Rules:** Every kernel in `closures/`, `backends/`, `core/fuel.py`, and `core/properties.py` MUST use `@njit(cache=True)` and accept only scalars, contiguous NumPy arrays (`float64`/`int32`/`int8`), and first-class `@njit` callables resolved once before the iteration loop.

---

## 4. Mandatory Development Rules (Enforced by `tests/test_architecture.py`)

1. **Mandatory Workflow (Spec → Contract → Test → Code):**
   - Specify every new equation or physical model first in `docs/PHYSICS_SPEC.md` in strict SI (`float64`).
   - Respect the 5-ring DAG defined in `docs/ARCHITECTURE.md` (validated automatically by `tests/test_architecture.py`).
2. **SoA vs. API Separation:**
   - High-level objects (`PWRAssembly`, `FuelRodSpec`, `SpacerGridSpec`, `PSBTBundleCase`, `SubchannelSession`) live in Ring 2+.
   - Never pass `dict`, `list`, `tuple`, `Any`, or class instances into `@njit(cache=True)` kernels.
3. **No Heavy Dependencies in the Core:**
   - Fluid properties inside numerical loops exclusively use `FluidTable2D` (`.npz` cached via `save_npz`/`load_npz`). Never import or call `CoolProp`, `iapws`, or `pydantic` in Rings 0A–2 (except offline table generation in `build_iapws_table`).
4. **MIT Licensing & Multiphysics Coupling:**
   - The core is MIT-licensed. External adapters consume `CouplableThermalHydraulics` / `SubchannelSession` without modifying the core.
   - GPL codes (OpenFOAM/OFFBEAT) may only be coupled as independent processes via **preCICE** in `src/pysubchannel/coupling/`.
5. **Mandatory Verification Gates (Run Before Concluding Any Change):**
   ```bash
   python -m ruff check src tests
   python -m mypy src/pysubchannel
   python -m pytest -v
   ```
   - Every new physical model must include unit tests validating dimensional/1D physics, global mass conservation (`< 1e-12`), energy conservation (`< 1e-11`), 2×2 symmetry, and zero regression on OECD/NEA PSBT benchmarks.
