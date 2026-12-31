# Modular Multiphysics Coupling (`src/pysubchannel/coupling/`)

Every external multiphysics code coupled to PySubchannel lives in its own self-contained subpackage and is **automatically discovered** by `CouplingRegistry` — mirroring the pluggable `closures/` architecture.

## 3-Step Workflow to Add a Coupling Adapter

1. **Create a subpackage:** copy `_template/` to `src/pysubchannel/coupling/<code_name>/` (any folder **not** starting with `_` is auto-discovered).
2. **Implement the adapter against `CouplableThermalHydraulics`:** decorate the main adapter/coupler class with `@register_coupling_adapter(...)` (see `_template/_base.py` and `_template/_template.py`), keep all third-party imports **strictly lazy**, and reuse `common/mesh_mapper.py` + `common/relaxation.py`.
3. **Add deterministic mock tests & verify:** add unit tests in `tests/` (power/mass conservation `< 1e-12`, warm-start convergence, missing-dependency guard) and run:
   ```bash
   python -m ruff check src tests
   python -m mypy src/pysubchannel
   python -m pytest -v
   ```

## Folder Map

| Subpackage | Role / Registered Mode | External Dependency (Lazy) | Isolation |
| :--- | :--- | :--- | :--- |
| `common/` | Shared `MeshMapper`, `FieldRelaxer`, GCI `uncertainty`, and `four_way` `Multiphysics4WayOrchestrator` | None (pure NumPy/SciPy) | Ring 3 |
| `openmc/` | `openmc` — Bundle & multi-scale core builders, runners, drivers (`lib`/`docker`/`native`/`surrogate`), and `pysubchannel-openmc` CLI | `openmc` (optional) | MIT-compatible |
| `serpent/` | `serpent` — Serpent 2 IFC type 2 & type 7 mesh I/O and `*_res.m` parser | None (file IFC) | Out-of-process |
| `precice/` | `precice` — preCICE v3 adapter for OpenFOAM & OFFBEAT + `precice-config.xml` generator | `precice` / `pyprecice` | Out-of-process (GPL-safe) |
| `fmi/` | `fmi` — Bidirectional FMI 2.0 Co-Simulation slave, `.fmu` exporter, and `FMICoSimMaster` | `fmpy` / `pythonfmu` | Standard FMI 2.0 CS |
| `_template/` | Reference `_base.py` contract & `_template.py` drop-in starter (ignored by discovery) | None | Template |

## Mandatory Ring 3 Rules

- **Single Contract:** interact with the core exclusively via `CouplableThermalHydraulics` (`coupling/base.py`) / `SubchannelSession` (`session.py`). Never modify `core/` or `backends/` for an external code.
- **MIT Core Isolation:** GPL codes (OpenFOAM, OFFBEAT) may only couple *out-of-process* via **preCICE** or IPC.
- **Strictly Lazy Optional Imports:** never import `openmc`, `precice`, `pyprecice`, `fmpy`, `pythonfmu`, or `h5py` at module level (enforced recursively by `tests/test_architecture.py`).
- **SI Boundary & Conservation:** convert non-SI units (`cm`, `eV`, `g/cm³`, `bar`, `°C`) exclusively at the adapter boundary; guarantee integral power conservation `< 1e-12` via `MeshMapper`.

## Quick Inspection via CLI

```bash
pysubchannel coupling status --json
pysubchannel schema --section coupling --json
```
