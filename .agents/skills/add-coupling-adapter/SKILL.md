---
name: add-coupling-adapter
description: >-
  Runbook for implementing a multiphysics coupling adapter (OpenMC, Serpent,
  preCICE for OpenFOAM/OFFBEAT, FMI for system codes, or a new code) in
  PySubchannel without breaking the MIT core boundary, SI conventions, or
  conservative field mapping.
---

# Implement a Multiphysics Coupling Adapter (`v0.6.0` Modular Layout)

Use this procedure whenever creating or extending subpackages under `src/pysubchannel/coupling/` (mirrors `src/pysubchannel/closures/`).

## 1. Modular Folder & Registry Contract
1. Place every code-specific adapter in its own subpackage `src/pysubchannel/coupling/<code_name>/` (copy `src/pysubchannel/coupling/_template/` as a starting point; see `src/pysubchannel/coupling/README.md`).
2. Reuse shared infrastructure from `src/pysubchannel/coupling/common/` (`mesh_mapper.py`, `relaxation.py`, `uncertainty.py`, `orchestrator.py`).
3. Decorate the primary adapter/coupler class with `@register_coupling_adapter(...)` (from `pysubchannel.coupling.registry`) and import it in `<code_name>/__init__.py` so `CouplingRegistry` auto-discovers it across `pysubchannel coupling status`, YAML validation (`coupling.mode`), and `pysubchannel schema --section coupling --json`.
4. Consume exclusively `CouplableThermalHydraulics` (`src/pysubchannel/coupling/base.py`) / `SubchannelSession` (`src/pysubchannel/session.py`). **Forbidden** to alter kernels in `backends/` or `core/` for an external code.
5. GPL codes (**OpenFOAM**, **OFFBEAT**) must operate only *out-of-process* via **preCICE** or IPC.
6. Imports of optional third-party libraries (`openmc`, `precice`, `pyprecice`, `fmpy`, `pythonfmu`, `h5py`) must be **strictly lazy** inside functions/methods (enforced recursively by `tests/test_architecture.py`), raising `CouplingDependencyError` with installation guidance.

## 2. Unit Boundary and Spatial Conservation
1. Convert all external quantities (`cm`, `eV`, `g/cm³`, `bar`, `°C`) to SI (`W/m`, `kg/s`, `J/kg`, `Pa`, `K`, `kg/m³`) immediately at the adapter boundary and convert back only at output.
2. Any power mapping between meshes (`MeshMapper`) must guarantee integral conservation of total thermal power with relative error `< 1e-12`.
3. Encapsulate under-relaxation (`FieldRelaxer`: Picard / Robbins-Monro / Aitken) with explicit convergence metrics.

## 3. Deterministic Tests without External Binaries
Add tests in `tests/` using lightweight mocks/surrogates validating:
1. `CouplingRegistry` auto-discovery and dynamic `coupling.mode` schema registration.
2. Conservation of power and flow rate at the boundary (`< 1e-12`).
3. Convergence of at least 2 coupling iterations with *warm-start* of `SubchannelSession`.
4. Clean `CouplingDependencyError` behavior when the optional dependency is missing.

## 4. Final Gates
```bash
python -m ruff check src tests
python -m mypy src/pysubchannel
python -m pytest -v
```
