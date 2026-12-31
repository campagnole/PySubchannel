# Test Case 2B Validation Suite — VERA Problem 6 (17×17 PWR HFP)

> **Versão em Português:** [README_pt.md](README_pt.md)

This folder implements the **second official validation benchmark** for **PySubchannel**, targeting the commercial Westinghouse 17×17 fuel assembly **CASL VERA Core Physics Benchmark Progression Problem 6** (plus the isothermal pre-check **VERA Problem 3A**) coupled to **OpenMC**.

Published reference data (MC21/CTF, MC21/COBRA-IE, OpenMC/COBRA-EN, RMC/CTF, MPACT/CTF, NECP-X/SUBSC, MCNP6, nTRACER, McCARD, VERA/KENO-V from Fig. 4, convergence from Fig. 6, and digitized axial fuel temperature curves from Fig. 9 of Yuan et al., 2026) are embedded locally in `data/vera_p6_reference_dataset.json`.

---

## Structure

```text
validation/vera_p6/
├── README.md                              # This guide
├── run_vera_p6_validation.bat             # Windows runner (standalone/surrogate/docker/from-dir)
├── run_vera_p6_validation.sh              # Equivalent Linux/macOS runner
├── data/
│   └── vera_p6_reference_dataset.json     # Full reference database (Tables + Figs. 4, 6, 7, 8, and 9)
├── scripts/
│   └── validate_vera_p6.py                # Post-processing, CSV tables, 300 DPI PNG figures, and REPORT.md
└── results/
    └── local_run/                         # Local outputs (git-ignored)
```

The declarative input file and the serial OpenMC ↔ PySubchannel coupled driver live in:
- [`examples/multiphysics_coupling/test_case_2b_vera_p6_openmc.yaml`](../../examples/multiphysics_coupling/test_case_2b_vera_p6_openmc.yaml)
- [`examples/multiphysics_coupling/run_test_case_2b_vera_p6_openmc.py`](../../examples/multiphysics_coupling/run_test_case_2b_vera_p6_openmc.py)

---

## Prerequisites

```bash
# Optional dependencies for matplotlib/pandas plots (not required by the core):
pip install -e ".[thermo,validation]"
```

To run actual Monte Carlo transport (`docker` or `native` modes):
- **Docker**: `openmc/openmc:latest` image and ENDF/B-VIII.0 nuclear data library (`cross_sections.xml`).
- **Native**: `openmc` installed on `PATH` and `OPENMC_CROSS_SECTIONS` environment variable set.

---

## Acceptance Criteria (Phase 2 / Test Case 2B Exit Gate)

| Variable | Primary Reference | Tolerance |
| :--- | :--- | :--- |
| Global $k_{\text{eff}}$ | MC21/CTF & MC21/COBRA-IE (`1.16424 ± 2.6e-5`) | `± 5.0 pcm` |
| 2D radial power (9×9, 72 active pins) | MC21/CTF (Fig. 7) | `± 0.25%` |
| Isothermal VERA 3A radial power (9×9) | VERA/KENO-V (Fig. 4) | `± 0.25%` |
| Normalized axial power (49 levels) | Dips at the 7 spacer grids (Pins 50 and 81) | Resolve dips; RMS `≤ 0.50%` |
| Coolant outlet temperature (9×9) | MC21/CTF (Fig. 8, `321.9–328.5 °C`) | `± 1.0 °C` |
| Axial fuel temperature (Pins 11, 41, 71) | MC21/CTF (digitized Fig. 9, level 25) | `[-6.8, +4.0] K` |
| Picard convergence (`lambda = 0.5`) | 3 levels + *High-Particle Plateau Fallback* | Non-oscillatory |

---

## How to Run

### Windows (`run_vera_p6_validation.bat`)

```bat
:: Fast validation in surrogate mode + standalone Gate 3 + VERA 3A (~10 s)
validation\vera_p6\run_vera_p6_validation.bat surrogate

:: Standalone Gate 3 only (PySubchannel 17×17×49 with MC21/CTF power)
validation\vera_p6\run_vera_p6_validation.bat standalone

:: Real OpenMC smoke test via Docker (5k particles × 40 batches × 3 iters)
validation\vera_p6\run_vera_p6_validation.bat docker-smoke

:: Validate an existing run directory (e.g., test_case_2b_coupled_run)
validation\vera_p6\run_vera_p6_validation.bat from-dir test_case_2b_coupled_run
```

### Linux / macOS or Direct Python

```bash
./validation/vera_p6/run_vera_p6_validation.sh surrogate

# or directly:
python validation/vera_p6/scripts/validate_vera_p6.py --mode surrogate --outdir validation/vera_p6/results/local_run/surrogate

# Full Docker run with production statistics:
python examples/multiphysics_coupling/run_test_case_2b_vera_p6_openmc.py \
  --openmc-backend docker \
  --nuclear-data /path/to/cross_sections.xml \
  --quarter-symmetry \
  --particles 2000000 --batches 500 --inactive 200 \
  --run-dir ./test_case_2b_coupled_run
python validation/vera_p6/scripts/validate_vera_p6.py \
  --run-dir ./test_case_2b_coupled_run \
  --outdir validation/vera_p6/results/local_run/docker_full
```

---

## Generated Outputs

- `table01_keff_benchmark_comparison.csv` … `table09_standalone_th_gate3_outlet_temp.csv`
- `validation_metrics.json` (automated Section 6 metrics and diagnostics)
- `REPORT.md` (consolidated Phase 2 Exit Gate report)
- `figures/fig01_picard_convergence.png` … `figures/fig07_vera3a_isothermal_pin_power.png` (300 DPI)
