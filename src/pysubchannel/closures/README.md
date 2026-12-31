# Pluggable Physical Closures (`src/pysubchannel/closures/`)

Every selectable thermal-hydraulic correlation in PySubchannel lives here and is **automatically discovered** by `ModelRegistry`. Adding a new model requires **zero edits** to solvers, YAML validators, JSON schemas, CLI commands, or Web GUI dropdowns.

## 3-Step Workflow to Add a Model

1. **Copy the category template:** copy `_template.py` inside the target category folder to `<your_model>.py` (any filename **not** starting with `_` is auto-discovered).
2. **Implement the pure SI `@njit(cache=True)` kernel:** follow the exact function signature in that category's `_base.py` and decorate it with `@register_model(...)` **above** `@njit(cache=True)`.
3. **Add a unit test & verify:** add a sanity/conservation test in `tests/` and run:
   ```bash
   ruff check src tests
   mypy src/pysubchannel
   pytest -v
   ```

## Active Categories & Folder Map

| Folder | Registry Category | Canonical SI Return | `_base.py` & `_template.py` |
| :--- | :--- | :--- | :--- |
| `friction/` | `friction` | Darcy `f` `[-]` | `friction/_base.py`, `friction/_template.py` |
| `heat_transfer/` | `heat_transfer`, `boiling_heat_transfer` | `h_conv` `[W/(m²·K)]`, `ΔT_sat` `[K]` | `heat_transfer/_base.py`, `heat_transfer/_template.py` |
| `two_phase/` | `void_fraction`, `subcooled_boiling`, `two_phase_friction` | `α` `[-]`, `x` `[-]`, `φ²_lo` `[-]` | `two_phase/_base.py`, `two_phase/_template.py` |
| `mixing/` | `two_phase_mixing`, `void_drift` | `Θ_TP` `[-]`, `Δh_eq^VD` `[J/kg]` | `mixing/_base.py`, `mixing/_template.py` |
| `chf/` | `chf` | `(q''_CHF [W/m²], F_s [-])` | `chf/_base.py`, `chf/_template.py` |
| `spacer_grids/` | `spacer_grid_loss`, `spacer_grid_mixing`, `spacer_grid_htc` | `K` `[-]`, decay `[-]`, `Nu/Nu_0` `[-]` | `spacer_grids/_base.py`, `spacer_grids/_template.py` |
| `nozzles/` | `nozzle_blockage`, `nozzle_spider` | `K_block` `[-]`, proximity `[-]` | `nozzles/_base.py`, `nozzles/_template.py` |

## Mandatory Rules (Ring 0B & Numba Purity)

- **Strict SI (`float64`):** inputs and outputs are always SI (`m`, `kg`, `s`, `Pa`, `K`, `W`, `J`). Encapsulate any imperial conversion inside the kernel.
- **Decorator order:** always place `@register_model(...)` **above** `@njit(cache=True)` so `ModelRegistry` stores the compiled Numba dispatcher (zero Python overhead inside solver loops).
- **No objects in kernels:** `@njit(cache=True)` functions accept only scalars (`float`, `int`, `bool`) and contiguous NumPy arrays (`float64`, `int32`, `int8`).
- **Ring 0B isolation:** never import `pydantic`, `backends/`, `core/builders.py`, `core/grids.py`, `session.py`, `config/`, `io/`, `gui/`, or `CoolProp`.
- **Smooth limits:** guard denominators with `max(..., 1e-12)` and ensure physical reduction at bounds (e.g., `x <= 0` → `α = 0`, `φ² = 1`).
- **Document equations first:** add the governing equation and citation to `docs/PHYSICS_SPEC.md`.

## Quick Inspection via CLI

```bash
pysubchannel list-models --json
pysubchannel list-models --category void_fraction --json
```
