> **Official Baseline — PySubchannel `v0.4.0` (Wave 4 — Implicit Transient Solver)**  
> This document records the complete steady-state/QS **zero-regression** verification and the first **implicit dynamic (`dt = 0.2 s`)** results for version **`0.4.0`** on the OECD/NEA PSBT campaign (Sections 3.1 to 3.6 and Exercise I-4) against the **`v0.3.0`** ([`../v0.3.0/REPORT.md`](../v0.3.0/REPORT.md)), **`v0.2.5`** ([`../v0.2.5/REPORT.md`](../v0.2.5/REPORT.md)), and **`v0.2.0`** ([`../v0.2.0/REPORT.md`](../v0.2.0/REPORT.md)) baselines, all preserved untouched.

# OECD/NEA PSBT Validation — PySubchannel `v0.4.0`

> **Versão em Português:** [REPORT_pt.md](REPORT_pt.md)

**Reference study:** Imke, U. & Sanchez, V. H. (2012), *"Validation of the Subchannel Code SUBCHANFLOW Using the NUPEC PWR Tests (PSBT)"*, *Science and Technology of Nuclear Installations*, Art. ID 465059.  
**Scope of `v0.4.0` (Wave 4 — pre-CHF Phase 1):** Implicit Backward Euler transient solver (`dt > 0`, `m_dot >= 0`, `h <= h_g`) coupled to 1D transient radial conduction in PWR rods (`pwr_pellet`) and PSBT electric heater tubes (`heater_tube` made of **Inconel-600 + boron nitride** with cosine wall thickness `r_clad_inner_z`), optional 0D point kinetics (6 groups) and dynamic decay heat (ANSI/ANS-5.1-1979 23 groups + ANS-73 11 groups + `U-239 → Np-239` chain), `SessionCheckpoint`, dynamic RCCA spider insertion, declarative YAML/CLI interface (`transient:`, `kinetics:`, `decay_heat:`, ParaView `.pvd`/`.vtu` export), and Transient mode in the web GUI — **preserving bit-for-bit the steady-state physical closures validated in `v0.3.0`**.  
**Total campaign wall time (`run_psbt_validation.bat all`, `dt = 0.2 s`):** `1,342.6 s` (`22 min 23 s`, `workers = 4` in 3.4 and `workers = 6` in 3.5/3.6).

---

## 1. Zero-Regression Verification & Transient Gains (`v0.3.0` → `v0.4.0`)

| PSBT Campaign (Imke & Sanchez, 2012) | PySubchannel `v0.2.0` | PySubchannel `v0.2.5` | PySubchannel `v0.3.0` | **PySubchannel `v0.4.0` (QS)** | $\Delta$ (QS − `v0.3.0`) | **PySubchannel `v0.4.0` (Trans.)** | SUBCHANFLOW 2.1 (Ref.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **3.1 Single Subchannels S1–S4** ($N = 124$) RMSE $\alpha$ | `0.0747` | `0.0487` | `0.0487` | **`0.0487`** | **`+0.0000`** | — | `0.0498` |
| **3.2 Single-Phase Mixing A1** ($2,124$ pts, $\beta=0.06$) | `4.62 °C` | `4.62 °C` | `4.62 °C` | **`4.62 °C`** (`95.4%`) | **`+0.0000`** | — | `4.84 °C` (`95.2%`) |
| **3.3 Steady-State Bundle B5** ($N = 73$, 3 elev.) RMSE $\alpha$ | `0.0613` | `0.0473` | `0.0473` | **`0.0473`** | **`+0.0000`** | — | `0.0473` |
| **Ex. I-4 Pressure Drop 7T-PI** ($t = 0\text{ s}$) | `1.650 kg/cm²` | `1.650 kg/cm²` | `1.650 kg/cm²` | **`1.650 kg/cm²`** | **`+0.0000`** | — | `2.020 kg/cm²` |
| **3.4 Transients B7 — Series 7T** (4 cases) RMSE $\alpha$ | `0.0542` | `0.0572` | `0.0572` | **`0.0572`** *(QS)* | **`+0.0000`** | **`0.0537`** *(`-6.1%` vs. QS)* | `0.0431` *(Trans.)* |
| **3.5 Steady-State DNB — All A0–A13** ($N = 422$) rel. RMSE | `16.25%` | `9.61%` | `9.61%` | **`9.61%`** (`76.3%` within ±10%) | **`+0.0000`** | — | `8.90%` (`77.3%`) |
| **3.5 Steady-State DNB — $P \ge 6.9\text{ MPa}$** ($N = 396$) | `14.85%` | `8.76%` | `8.76%` | **`8.76%`** (`80.1%` within ±10%) | **`+0.0000`** | — | `8.90%` |
| **3.6 Transient DNB 11T/12T** (8 cases) RMSE $Q_{\text{crit}}$ | `3.47%` | `1.55%` | `1.55%` | **`1.55%`** *(QS)* | **`+0.0000`** | **`1.57%`** *(Trans.)* | `2.51%` *(Trans.)* |

> [!NOTE]
> **Exact conservation (steady-state + dynamic transient):**
> - **A1 ($\beta = 0.06$, 59/59 tests):** max relative mass error = $4.27 \times 10^{-16}$, energy = $3.90 \times 10^{-13}$.
> - **B5 (73/73 tests, `non_strict_conv = 0`):** max relative mass error = $6.98 \times 10^{-16}$, energy = $6.06 \times 10^{-13}$.
> - **7T Transient (`dt = 0.2 s`, 4/4 cases, Inconel-600 + BN):** max relative mass error = $5.73 \times 10^{-16}$ (`< 1e-12`), combined energy (fluid + rod + $-V\Delta P/\Delta t$) = $1.16 \times 10^{-12}$ (`< 1e-11`).

---

## 2. Section 3.4 — Void Fraction Transients in Bundle B7 (Series 7T, `dt = 0.2 s`)

| Case | Elevation | PySub `v0.4.0` QS RMSE (bias) | **PySub `v0.4.0` Trans. RMSE (bias)** | SUBCHANFLOW (Trans.) RMSE | Runtime |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`7T_PI`** *(Power increase)* | Lower (`2.216 m`) | `0.0493` (`+0.0355`) | **`0.0462`** (`+0.0314`) | `0.0498` | `28.0 s` |
| | Middle (`2.669 m`) | `0.0624` (`+0.0449`) | **`0.0489`** (`+0.0346`) | `0.0533` | |
| | Upper (`3.177 m`) | `0.0551` (`-0.0151`) | **`0.0482`** (`-0.0318`) | `0.0329` | |
| **`7T_FR`** *(Flow reduction)* | Lower (`2.216 m`) | `0.0948` (`+0.0778`) | **`0.0888`** (`+0.0666`) | `0.0862` | `34.0 s` |
| | Middle (`2.669 m`) | `0.0350` (`+0.0194`) | **`0.0224`** (`+0.0020`) | `0.0294` | |
| | Upper (`3.177 m`) | `0.0430` (`-0.0291`) | `0.0594` (`-0.0540`) | `0.0405` | |
| **`7T_DP`** *(Depressurization)* | Lower (`2.216 m`) | `0.0227` (`-0.0162`) | **`0.0225`** (`-0.0159`) | `0.0101` | `376.9 s` |
| | Middle (`2.669 m`) | `0.0532` (`-0.0308`) | **`0.0528`** (`-0.0303`) | `0.0358` | |
| | Upper (`3.177 m`) | `0.0964` (`-0.0849`) | **`0.0957`** (`-0.0843`) | `0.0743` | |
| **`7T_TI`** *($T_{\text{in}}$ increase)* | Lower (`2.216 m`) | `0.0591` (`+0.0228`) | **`0.0560`** (`+0.0218`) | `0.0434` | `245.8 s` |
| | Middle (`2.669 m`) | `0.0516` (`+0.0165`) | **`0.0462`** (`+0.0153`) | `0.0292` | |
| | Upper (`3.177 m`) | `0.0642` (`-0.0120`) | **`0.0568`** (`-0.0134`) | `0.0328` | |
| **Mean (12 curves)** | — | `0.0572` | **`0.0537`** (`-0.0035` / **`-6.1%`**) | `0.0431` | — |

### Physical Analysis of the Initial Target (`0.050`) vs. Measured Result (`0.0537`)
The initial target of `< 0.050` planned prior to the campaign proved physically unreachable while keeping steady-state closures frozen (`delta = +0.0000` relative to `v0.3.0`):
- **`7T_PI` and `7T_TI` improved at all 3 elevations** (means `0.0556 → 0.0478` and `0.0583 → 0.0530`), reflecting the true thermal inertia of the Inconel-600 + boron nitride heater tube and fluid transit time.
- **`7T_FR` improved at the lower (`0.0948 → 0.0888`) and middle (`0.0350 → 0.0224`) elevations**, but removing the artificial QS phase lead exposed the pre-existing negative steady-state bias at the upper elevation (`-0.0291 → -0.0540`, RMSE `0.0430 → 0.0594`).
- **`7T_DP` (slow 156 s depressurization)** is dominated by the steady-state void bias at the upper elevation (`-0.0849` QS vs. `-0.0843` Trans., RMSE `0.0964 → 0.0957` against SUBCHANFLOW's `0.0743`), where thermal inertia plays a secondary role.
- Any uniform time shift $\tau$ applied to the `v0.3.0` QS curves worsens the global mean RMSE relative to `0.0572` (e.g., $\tau = +1.0\text{ s}$ rises to `0.0617`), confirming that **`0.0537` arises from genuine thermal/advective lag physics** rather than an artificial shift.
- During plan review, the user approved preserving **`delta = +0.0000`** in steady state and setting the suite gate to **`py_trans < py_qs` and `py_trans < 0.055`**.

---

## 3. Section 3.6 — Transient DNB (Series 11T [A4] and 12T [A8], `dt = 0.2 s`)

| Case | PSBT Exp. $(t, Q)$ | SUBCHANFLOW $(t, Q)$ | PySub `v0.4.0` QS $(t, Q)$ | **PySub `v0.4.0` Trans. $(t, Q)$** | $Q$ Dev. (Trans. vs. Exp.) | Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A4_PI`** | `(106.7 s, 3.81 MW)` | `(101.9 s, 3.66 MW)` | `(107.96 s, 3.829 MW)` | `(107.96 s, 3.829 MW)` | `+0.50%` | `138.8 s` |
| **`A4_FR`** | `(52.9 s, 2.50 MW)` | `(52.5 s, 2.50 MW)` | `(51.20 s, 2.500 MW)` | `(51.64 s, 2.500 MW)` | `+0.00%` | `118.1 s` |
| **`A4_DP`** | `(88.8 s, 3.59 MW)` | `(82.6 s, 3.40 MW)` | `(88.96 s, 3.589 MW)` | `(89.29 s, 3.599 MW)` | `+0.25%` | `129.2 s` |
| **`A4_TI`** | `(140.6 s, 3.16 MW)` | `(140.8 s, 3.15 MW)` | `(140.85 s, 3.157 MW)` | `(141.33 s, 3.167 MW)` | `+0.22%` | `156.4 s` |
| **`A8_PI`** | `(86.6 s, 3.81 MW)` | `(90.0 s, 3.89 MW)` | `(87.85 s, 3.835 MW)` | `(87.85 s, 3.835 MW)` | `+0.66%` | `121.6 s` |
| **`A8_FR`** | `(55.0 s, 2.48 MW)` | `(52.3 s, 2.49 MW)` | `(51.19 s, 2.490 MW)` | `(51.77 s, 2.490 MW)` | `+0.40%` | `110.7 s` |
| **`A8_DP`** | `(143.8 s, 3.37 MW)` | `(144.0 s, 3.37 MW)` | `(151.21 s, 3.514 MW)` | `(151.21 s, 3.514 MW)` | `+4.27%` | `126.4 s` |
| **`A8_TI`** | `(128.8 s, 3.22 MW)` | `(134.8 s, 3.27 MW)` | `(129.44 s, 3.229 MW)` | `(130.12 s, 3.241 MW)` | `+0.65%` | `117.9 s` |
| **Relative RMSE $Q_{\text{crit}}$** | — | `2.51%` | `1.55%` | **`1.57%`** | — | — |

The heater-tube thermal lag shifted DNB onset by `+0.3 s` to `+0.7 s` in the fast transients (`A4_FR`, `A8_FR`, `A4_DP`, `A4_TI`, `A8_TI`), bringing `A4_FR` and `A8_FR` times closer to the experiment while keeping the relative critical power error at **`1.57%`** — significantly below SUBCHANFLOW's **`2.51%`**.

---

## 4. Generated Comparative Panels (`v0.4.0`)

All six SVG and PNG panels were regenerated in [`./figures/`](./figures/) from [`validation_results.json`](./validation_results.json) and [`summary.json`](./summary.json):

- [`fig1_single_subchannel_void.png`](./figures/fig1_single_subchannel_void.png) — Section 3.1: Void fraction in single subchannels S1–S4.
- [`fig2_mixing_a1_calibration.png`](./figures/fig2_mixing_a1_calibration.png) — Section 3.2: Single-phase turbulent mixing calibration (Bundle A1).
- [`fig3_bundle_b5_void.png`](./figures/fig3_bundle_b5_void.png) — Section 3.3: Steady-state void fraction in 5×5 bundle (B5).
- [`fig4_transient_b7_void.png`](./figures/fig4_transient_b7_void.png) — Section 3.4: Dynamic (`dt = 0.2 s`) vs. QS evolution of B7 (7T) transients.
- [`fig5_steady_dnb_chf.png`](./figures/fig5_steady_dnb_chf.png) — Section 3.5: Steady-state DNB (A0–A13, EPRI-1).
- [`fig6_transient_dnb_and_summary.png`](./figures/fig6_transient_dnb_and_summary.png) — Section 3.6: Transient DNB (11T/12T, QS vs. Trans.) and global summary.
