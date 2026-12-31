# Contributing to PySubchannel

Thank you for your interest in contributing to **PySubchannel**! Whether you are adding a new thermal-hydraulic correlation, improving solver performance, expanding validation, or fixing bugs, please follow the workflow below so the codebase remains fast, reproducible, and strictly SI-consistent.

---

## 1. Orient Yourself Quickly

- **Repository map & engineering rules:** Read [`AGENTS.md`](AGENTS.md) (<100 lines).
- **Adding a physics/closure model:** Read [`src/pysubchannel/closures/README.md`](src/pysubchannel/closures/README.md) (<100 lines) and copy the `_template.py` inside the target category folder. Thanks to `ModelRegistry` auto-discovery, adding a closure requires **zero edits** to the solver, YAML/Pydantic validators, CLI, or Web GUI.
- **Authoring simulation inputs:** Read [`examples/INPUT_GUIDE.md`](examples/INPUT_GUIDE.md) and inspect [`examples/templates/`](examples/templates/).
- **Architecture boundaries:** See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) (5-ring DAG `0A → 0B → 1 → 2 → 3`).

---

## 2. Mandatory Development Workflow (`Spec → Contract → Test → Code`)

1. **Specify equations first:** Document every new correlation, equation, validity range, and literature citation in [`docs/PHYSICS_SPEC.md`](docs/PHYSICS_SPEC.md) in **strict SI (`float64`)** (`m`, `kg`, `s`, `Pa`, `K`, `W`, `J/kg`).
2. **Respect the 5-ring DAG & SoA boundary:**
   - Never import higher rings from lower rings (enforced automatically by `tests/test_architecture.py`).
   - All numerical kernels in `closures/`, `backends/`, `core/fuel.py`, and `core/properties.py` must use `@njit(cache=True)` and accept only scalars, contiguous NumPy arrays (`float64`/`int32`/`int8`), and Protocol-typed `@njit` callables — never `dict`, `list`, `tuple`, `Any`, or Python class instances.
   - Never import heavy/optional libraries (`CoolProp`, `pydantic`, `openmc`, `pyprecice`, `fmpy`, `pyamg`) in Rings 0A–2 (except lazy `CoolProp` inside `build_iapws_table`).
   - Keep the MIT core strictly decoupled from GPL codes (e.g., OpenFOAM/OFFBEAT couple exclusively *out-of-process* via preCICE in `src/pysubchannel/coupling/`).
3. **Write thorough verification tests:** Every new physical model or solver change should include tests checking:
   - Dimensional/analytical reference values and physical monotonicity;
   - Limiting cases (e.g., single-phase reduction, `K_grid = 0`);
   - Global mass conservation (`< 1e-12`), global energy conservation (`< 1e-11`), and 2×2 bundle symmetry (`< 1e-12`);
   - Zero unintended regression on existing OECD/NEA PSBT benchmarks.

---

## 3. Local Setup & Verification Gates

```bash
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Before opening a Pull Request, run all three mandatory quality gates from the repository root and confirm zero errors:

```bash
python -m ruff check src tests
python -m mypy src/pysubchannel
python -m pytest -v
```

If you modify physics or default closures, also run the PSBT validation campaign (`validation/psbt/run_psbt_validation.sh quick` or `validation\psbt\run_psbt_validation.bat quick`) and summarize any numerical delta in your PR description.

---

## 4. Pull Request Guidelines

- Keep PRs focused and well-scoped (one model, feature, or bugfix per PR).
- Include clear commit messages, concise docstrings, and strict type annotations.
- Update relevant documentation (`docs/PHYSICS_SPEC.md`, `CHANGELOG.md`, and Portuguese `*_pt.md` mirrors where applicable).
- By submitting a contribution, you agree that your work will be licensed under the repository's **MIT License**.
