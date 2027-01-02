# PySubchannel

> **Versão em Português:** [README_pt.md](README_pt.md)

Open-source, modular subchannel thermal-hydraulics analysis code for pressurized water reactors (PWR), built with Python and Numba (`@njit`) for **scientific research, reactor design optimization, multiphysics coupling, and education**.

> [!IMPORTANT]
> **AI-Assisted Development & Human Review in Progress**
>
> PySubchannel was developed with the assistance of Artificial Intelligence tools and is architected for transparent collaboration between nuclear engineers and AI coding agents. **Human review and independent verification are ongoing**: inspect inputs, closure validity bounds, and physical conservation before using results in safety assessments or publications. **Contributions improving physics, tests, validation, or documentation are very welcome** — see [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Key Capabilities (`v0.6.1`)

- **Zero-Hardcoding Pluggable Physics (`src/pysubchannel/closures/`):** Unified `ModelRegistry` + `@register_model` + `pkgutil` auto-discovery across **14 closure categories** (single-phase friction, single-phase & boiling HTC, void fraction, subcooled boiling, two-phase friction, turbulent mixing, void drift, CHF/DNBR, spacer-grid pressure loss, mixing decay, YHL HTC, and nozzle/spider closures). Drop in a single `@njit(cache=True)` file to make a new model available everywhere — solver, YAML/Pydantic validation, JSON Schema, CLI, and Web GUI — with zero edits elsewhere.
- **Coupled Steady-State & Pre-CHF Implicit Transient SIMPLE Solver:** Pure-SI (`float64`) Structure-of-Arrays (SoA) Numba CPU kernels (`backends/numba_cpu.py`, plus isolated 2D axially deformed kernels in `backends/numba_cpu_deformed.py`), parallel `prange` + 2-level V-cycle / optional `pyamg` PCG linear solvers, exact mass ($< 10^{-12}$) and energy ($< 10^{-11}$) conservation, 1D radial fuel-rod / PSBT electric heater conduction, 0D point kinetics, and ANSI/ANS-5.1 decay heat.
- **Local Shared-Memory & Distributed OpenMPI Parallelism:** Hybrid Numba `prange` threading (full parity across 1D, 2D deformed, and 1D fuel-rod kernels with automatic BLAS/OpenMP oversubscription guards) and distributed 2D lateral domain decomposition via optional `mpi4py` (`pysubchannel[mpi]`, matrix-free 2-level PCG with exact Galerkin coarse operator, distributed ParaView `.pvtu`, OpenMPI/MS-MPI/SLURM/WSL launcher, HPC batch script generator, Dakota MPI evaluation pool, and hybrid OpenMC MPI+OpenMP). Per-run logs record the exact executed command line plus wall-clock, iterative solver, per-process, and parallel coupling timing summaries.
- **Multi-Scale Cores & Heterogeneous Assemblies:** Single subchannels, $N \times N$ fuel bundles, and full/quarter PWR cores (`lumped_1ch`, `lumped_4ch`, 2-way monolithic `zoom_assemblies`, full-core `pin_by_pin`, heterogeneous `assembly_types`, anomalous swelling/bowing/blockages, nozzles, RCCA spider, and parallel bypass).
- **Count-First Spacer Grids & Integrated Grid Analyzer:** Uniform or per-grid heterogeneous spacer-grid banks (`direct`, `rehme`, `detailed_geometric`, `chun_oh_in`, `idelchik`, `cigarini_donne`, `ctf_paik`, `in_2002_vane`), file-backed YAML presets, and a built-in pure-NumPy Spacer Grid Analyzer (`grid_analyzer/`) benchmarked against 137 experimental/CFD grids.
- **AI- & Automation-Friendly CLI (`pysubchannel`):** Deterministic, non-interactive CLI with `--json` output across `list-models`, `list-presets`, `schema`, `validate`, and `run --dry-run`, automatic compilation of self-contained `RUN_NAME_full_input_XXXX.yaml`, and compact `RUN_NAME_XXXX_summary.json` outputs.
- **Multiphysics Coupling & Optimization:** Modular Ring 3 adapters for **OpenMC** (single-file bundle & core coupling with burnup-dependent UO₂ $k(T, B)$), **Serpent 2**, **preCICE v3** (OpenFOAM / OFFBEAT out-of-process), **FMI 2.0 Co-Simulation**, **GCI uncertainty**, and universal **Dakota / SciPy** multi-objective optimization.
- **Local Web GUI & 3D ParaView Export:** Browser-based GUI (`pysubchannel-gui`, zero Qt dependencies) and vectorized binary `.vtu` / `.vtm` / `.pvd` export for ParaView.

---

## Installation

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Optional extras:

```bash
# Real IAPWS-IF97 properties (CoolProp) + AMG preconditioner (pyamg, MIT)
pip install -e ".[dev,thermo,fullcore]"

# Distributed OpenMPI parallelism (requires OpenMPI or MS-MPI on the system)
pip install -e ".[dev,mpi]"

# Multiphysics coupling tools (h5py, fmpy, etc.)
pip install -e ".[dev,thermo,coupling]"
```

---

## Quickstart & AI-Assisted Workflow

Start from a minimal commented template in [`examples/templates/`](examples/templates/) (see [`examples/INPUT_GUIDE.md`](examples/INPUT_GUIDE.md)):

```bash
# 1. Discover registered physics models, saved presets, and live JSON Schema
pysubchannel list-models --json
pysubchannel list-presets --json
pysubchannel schema --section solver --json

# 2. Initialize an editable case and validate before running
pysubchannel init templates/standalone_assembly -o my_case.yaml
pysubchannel validate my_case.yaml --check-build --json

# 3. Compile resolved input without running the solver (--dry-run)
pysubchannel run my_case.yaml --dry-run --json

# 4. Run non-interactively and inspect compact RUN_NAME_XXXX_summary.json
pysubchannel run my_case.yaml -o ./runs --json
```

Launch the **local Web GUI**:

```bash
pysubchannel-gui
# or: python -m pysubchannel.gui
```

Run the **Spacer Grid Analyzer** or **multiphysics utilities**:

```bash
pysubchannel grid-analyzer benchmark --origin "Published Literature (Extracted)"
pysubchannel coupling status
pysubchannel db materials
```

---

## OECD/NEA PSBT Validation Baseline (`v0.4.0`)

PySubchannel embeds the OECD/NEA NUPEC PSBT Phase I experimental dataset and compressed IAPWS-IF97 table in [`validation/psbt/`](validation/psbt/) so anyone can reproduce steady-state and dynamic validation locally without external dependencies:

```bash
./validation/psbt/run_psbt_validation.sh all       # Linux / macOS
validation\psbt\run_psbt_validation.bat quick      # Windows (~45 s quick subset)
```

| PSBT Campaign | PySubchannel (`v0.4.0` Baseline, `dt = 0.2 s`) | SUBCHANFLOW 2.1 |
| :--- | :---: | :---: |
| **3.4 B7 Transients — 7T Series** (RMSE $\alpha$) | **`0.0537`** | `0.0431` |
| **3.6 Transient DNB 11T/12T** (RMSE $Q_{\text{crit}}$) | **`1.57%`** | `2.51%` |

See the reference report in [`validation/psbt/results/v0.4.0/REPORT.md`](validation/psbt/results/v0.4.0/REPORT.md) and [`validation/psbt/README.md`](validation/psbt/README.md).

---

## Repository Structure

PySubchannel enforces a strict 5-ring Acyclic Layer Graph (`0A → 0B → 1 → 2 → 3`), verified automatically via AST in [`tests/test_architecture.py`](tests/test_architecture.py):

```text
PySubchannel/
├── AGENTS.md                   # Concise AI & developer navigation map + governance rules
├── CONTRIBUTING.md             # Contributor workflow & quality gates
├── CHANGELOG.md                # Release history (v0.6.1 & roadmap)
├── docs/
│   ├── PHYSICS_SPEC.md         # Single source of mathematical truth (strict SI)
│   ├── ARCHITECTURE.md         # 5-ring DAG specification
│   └── INPUT_FILE_SPEC.md      # Complete YAML input reference
├── src/pysubchannel/
│   ├── core/                   # Ring 0A/0B/2: SoA state/geometry, FluidTable2D, YAML DBs, fuel, kinetics, builders
│   ├── closures/               # Ring 0B: ModelRegistry + 7 pluggable closure subpackages (14 categories)
│   ├── backends/               # Ring 1: NumbaCPUBackend (1D + 2D deformed SIMPLE, PCG/AMG linear solvers)
│   ├── session.py              # Ring 2: SubchannelSession (CouplableThermalHydraulics + checkpoints)
│   ├── performance/            # Ring 2: Canonical KPI & safety-margin evaluation
│   ├── config/                 # Ring 3: Pydantic v2 presets, resolver, RUN_NAME_full_input_XXXX compiler
│   ├── io/                     # Ring 3: YAML parser/schema ("banana"), CLI, runner, VTK/CSV export
│   ├── gui/                    # Ring 3: Local Web GUI (Assembly, Full Core, Coupling, Dakota, Grid Analyzer)
│   ├── coupling/               # Ring 3: CouplingRegistry + per-code subpackages (common/, openmc/, serpent/, precice/, fmi/)
│   ├── optimization/           # Ring 3: Universal Dakota / SciPy optimization & UQ drivers
│   ├── grid_analyzer/          # Ring 3: Experimental spacer-grid correlation benchmarking
│   ├── benchmarks/             # Ring 3: OECD/NEA PSBT geometries & reference cases
│   └── data/                   # Built-in YAML databases, presets, and experimental grid CSVs
├── examples/
│   ├── templates/              # Minimal commented starter YAMLs + INPUT_GUIDE.md
│   └── <topic>/                # Thematic runnable examples (bundles, full_core, transients, psbt, coupling, dakota)
├── validation/psbt/            # Reproducible OECD/NEA PSBT validation suite & v0.4.0 reference report
└── tests/                      # Unit, conservation, architecture DAG, pluggable-model, CLI, and GUI suites
```

---

## Contributing & Extending

- **Add a new physical closure in 3 steps:** Read [`src/pysubchannel/closures/README.md`](src/pysubchannel/closures/README.md), copy the category `_template.py`, and add a unit test.
- **Navigation & rules:** Read [`AGENTS.md`](AGENTS.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md).
- **Mandatory verification before any PR:**
  ```bash
  python -m ruff check src tests
  python -m mypy src/pysubchannel
  python -m pytest -v
  ```

## License

Distributed under the **MIT License**. See [LICENSE](LICENSE) for details.
