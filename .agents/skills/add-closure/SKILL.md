---
name: add-closure
description: >-
  Runbook for adding or updating a thermohydraulic closure, spacer-grid model,
  or local heat-transfer correlation in PySubchannel while preserving SI units,
  PHYSICS_SPEC.md alignment, SoA/@njit purity, and conservation invariants.
---

# Add or Update a Physical Closure / Correlation (`v0.6.0` Pluggable Registry)

Adding a new closure model requires **zero edits** to the solver, YAML/Pydantic validators, CLI, or Web GUI thanks to `ModelRegistry` auto-discovery. Follow this exact 4-step workflow:

## 1. Physical Specification First (`docs/PHYSICS_SPEC.md`)
1. Document the complete equation, validity domain, literature reference, and exact SI units in `docs/PHYSICS_SPEC.md`.
2. Inspect `src/pysubchannel/closures/README.md` and the target category's `_base.py` (exact `@njit` Protocol signature and SI parameter order) and `_template.py`.

## 2. Drop-In Pure SI Implementation (`src/pysubchannel/closures/<subpackage>/`)
1. Copy `_template.py` into a new non-underscore module (e.g., `src/pysubchannel/closures/friction/blasius.py`).
2. Decorate the pure function with `@register_model(...)` **above** `@njit(cache=True)` so the registered callable is the compiled Numba kernel:
   - Provide `category`, `name` (canonical lowercase YAML/CLI key), `display_name`, `description`, `reference`, and optional `params_schema`.
   - Use strictly `float64` SI units (`m`, `kg`, `s`, `K`, `Pa`, `W`, `J/kg`). Encapsulate any legacy imperial conversion internally.
   - Never accept `dict`, `list`, `tuple`, `Any`, or Python class instances in `@njit` signatures; guard denominators with `max(..., 1e-12)`.
3. Importing `pysubchannel.closures` auto-discovers the file via `pkgutil` and wires it into `ModelRegistry`, YAML/Pydantic validation, JSON Schema (`pysubchannel schema --json`), `pysubchannel list-models --json`, GUI dropdowns, and Numba solvers automatically.

## 3. Mandatory Verification (`tests/`)
Add or update `pytest` tests verifying:
1. **Registration & discovery:** `ModelRegistry.has_model(category, name)` and metadata/signature sanity.
2. **Analytical / dimensional physics:** reference values, monotonicity, and limiting behavior (e.g., single-phase reduction or `K_grid = 0`).
3. **Conservation & symmetry:** global mass error `< 1e-12`, energy error `< 1e-11`, 2×2 bundle symmetry `< 1e-12`.
4. **Architecture & PSBT regression:** `tests/test_architecture.py` and `tests/test_psbt_benchmark.py` remain 100% green.

## 4. Final Quality Gates
Run from the repository root:
```bash
python -m ruff check src tests
python -m mypy src/pysubchannel
python -m pytest -v
```
