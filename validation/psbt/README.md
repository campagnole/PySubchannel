# OECD/NEA NUPEC PSBT Validation Suite — PySubchannel

> **Versão em Português:** [README_pt.md](README_pt.md)

This folder embeds the complete **PySubchannel** validation campaign based on the **OECD/NEA NUPEC PWR Sub-channel and Bundle Tests (PSBT)** (Volumes I, II, and III), reproducing the methodological workflow of **Imke & Sanchez (2012)** (*Validation of the Subchannel Code SUBCHANFLOW Using the NUPEC PWR Tests (PSBT)*, STNI 2012, Art. ID 465059).

The experimental data, SUBCHANFLOW reference curves, and compressed IAPWS-IF97 thermodynamic table are stored locally so that **any user or future code update can re-run the exact same validation** reproducibly, without reprocessing PDFs or installing `CoolProp`.

---

## Suite Structure

```text
validation/psbt/
├── README.md                              # This guide
├── run_psbt_validation.bat                # Human-readable runner for Windows (double-click or terminal)
├── run_psbt_validation.sh                 # Equivalent runner for Linux / macOS
├── data/
│   ├── psbt_reference_dataset.json        # Full PSBT database (Vols. I–III) + SUBCHANFLOW
│   └── iapws_psbt_full.npz                # Compressed IAPWS-IF97 table (4.5–17.5 MPa; 0.30–2.90 MJ/kg)
├── scripts/
│   ├── run_validation.py                  # CLI runner for Sections 3.1 to 3.6 + automatic comparison
│   └── plot_validation.py                 # Comparative plot generator (pure SVG + optional PNG)
└── results/
    └── v0.4.0/                            # Official frozen reference baseline (steady + dynamic transients)
        ├── REPORT.md                      # Full v0.4.0 report (steady-state & dynamic 7T/11T/12T vs. SCF)
        ├── summary.json                   # Summarized KPIs (used in regression comparison)
        ├── validation_results.json        # Detailed case-by-case results (~1,300 simulations)
        └── figures/                       # Comparative panels (high-resolution PNG + vector SVG)
```

---

## How to Run Locally

### Windows (Batch Script)

From the repository root or by double-clicking `validation\psbt\run_psbt_validation.bat`:

```bat
:: Full campaign (Sections 3.1 to 3.6 + plots + comparison vs. v0.4.0 baseline)
validation\psbt\run_psbt_validation.bat

:: Quick run (Sections 3.1, 3.3, 3.4, and 3.6) — ~45 s
validation\psbt\run_psbt_validation.bat quick

:: Selected sections only (e.g., single subchannels S1–S4 and bundle B5)
validation\psbt\run_psbt_validation.bat 3.1,3.3

:: Regenerate SVG/PNG plots only
validation\psbt\run_psbt_validation.bat plots-only
```

### Linux / macOS or Direct Python

```bash
./validation/psbt/run_psbt_validation.sh all
# or directly via Python CLI:
python validation/psbt/scripts/run_validation.py --sections all --beta 0.06
```

Useful CLI options in `scripts/run_validation.py`:
- `--sections all|quick|3.1,3.3`: selects which sections to run.
- `--beta 0.06`: sets the turbulent mixing coefficient $\beta$ for Sections 3.3–3.6.
- `--void-model <name>`: any model registered in `ModelRegistry` category `void_fraction` (default: `chexal_lellouche`).
- `--subcooled-model <name>`: any model registered in `subcooled_boiling` (default: `bowring`).
- `--two-phase-mixing <name>` and `--beus-theta-m 5.0`: two-phase mixing multiplier (default: `beus`, $\Theta_M = 5.0$).
- `--void-drift <name>` and `--void-drift-km 1.4`: void drift model (default: `none`).
- `--chf-model <name>`: CHF correlation for DNB in Sections 3.5–3.6 (default: `epri`).
- `--workers 4`: controls parallelism in Section 3.5 (steady-state DNB, 432 cases).
- `--no-png`: generates `.svg` vector plots only.
- `--rebuild-fluid-table`: rebuilds the IAPWS-IF97 table via `CoolProp` (if installed).
- `--compare-baseline <summary.json>`: automatically compares all metrics against a reference baseline (default: `results/v0.4.0/summary.json`).

---

## Versioning Policy and Reference Baseline (`v0.4.0`)

- **`results/v0.4.0/`** is the official frozen steady-state and dynamic transient validation baseline.
- Local runs write to `results/local_run/` (git-ignored) by default unless archiving a new release baseline.
- Any future physical or numerical enhancement that changes default closure/solver behavior must bump the version in `pyproject.toml` and `src/pysubchannel/__init__.py` and record a comparison against `results/v0.4.0/summary.json`.

See the complete reference report in **[results/v0.4.0/REPORT.md](results/v0.4.0/REPORT.md)**.
