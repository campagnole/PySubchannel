> **English version:** [REPORT.md](REPORT.md)

> **Linha de Base Oficial — PySubchannel `v0.4.0` (Onda 4 — Solver Transiente Implícito)**  
> Este documento registra a verificação completa de **regressão zero** no estacionário/QS e os primeiros resultados **dinâmicos implícitos (`dt = 0,2 s`)** da versão **`0.4.0`** na campanha OECD/NEA PSBT (Seções 3.1 a 3.6 e Exercício I-4) frente à linha de base **`v0.3.0`** ([`../v0.3.0/REPORT.md`](../v0.3.0/REPORT.md)), **`v0.2.5`** ([`../v0.2.5/REPORT.md`](../v0.2.5/REPORT.md)) e **`v0.2.0`** ([`../v0.2.0/REPORT.md`](../v0.2.0/REPORT.md)), todas preservadas integralmente sem alteração.

# Validação OECD/NEA PSBT — PySubchannel `v0.4.0`

**Referência-modelo:** Imke, U. & Sanchez, V. H. (2012), *"Validation of the Subchannel Code SUBCHANFLOW Using the NUPEC PWR Tests (PSBT)"*, *Science and Technology of Nuclear Installations*, Art. ID 465059.  
**Escopo da `v0.4.0` (Onda 4 — Fase 1 pré-CHF):** Solver transiente implícito Backward Euler (`dt > 0`, `m_dot >= 0`, `h <= h_g`) acoplado à condução radial 1D transiente em varetas PWR (`pwr_pellet`) e tubos aquecedores elétricos PSBT (`heater_tube` em **Inconel-600 + nitreto de boro** com espessura cossenoidal `r_clad_inner_z`), cinética pontual 0D opcional (6 grupos) e calor de decaimento dinâmico (ANSI/ANS-5.1-1979 23 grupos + ANS-73 11 grupos + cadeia `U-239 → Np-239`), `SessionCheckpoint`, inserção dinâmica da aranha RCCA, interface declarativa YAML/CLI (`transient:`, `kinetics:`, `decay_heat:`, exportação ParaView `.pvd`/`.vtu`) e modo Transiente na GUI web — **preservando bit-a-bit os fechamentos físicos estacionários validados na `v0.3.0`**.  
**Tempo total da campanha (`run_psbt_validation.bat all`, `dt = 0,2 s`):** `1.342,6 s` (`22 min 23 s`, `workers = 4` em 3.4 e `workers = 6` em 3.5/3.6).

---

## 1. Verificação de Regressão Zero & Ganhos Transientes (`v0.3.0` → `v0.4.0`)

| Campanha PSBT (Imke & Sanchez, 2012) | PySubchannel `v0.2.0` | PySubchannel `v0.2.5` | PySubchannel `v0.3.0` | **PySubchannel `v0.4.0` (QS)** | $\Delta$ (QS − `v0.3.0`) | **PySubchannel `v0.4.0` (Trans.)** | SUBCHANFLOW 2.1 (Ref.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **3.1 Subcanais S1–S4** ($N = 124$) RMSE $\alpha$ | `0,0747` | `0,0487` | `0,0487` | **`0,0487`** | **`+0,0000`** | — | `0,0498` |
| **3.2 Mistura Monofásica A1** ($2.124$ pts, $\beta=0{,}06$) | `4,62 °C` | `4,62 °C` | `4,62 °C` | **`4,62 °C`** (`95,4%`) | **`+0,0000`** | — | `4,84 °C` (`95,2%`) |
| **3.3 Feixe Estacionário B5** ($N = 73$, 3 cotas) RMSE $\alpha$ | `0,0613` | `0,0473` | `0,0473` | **`0,0473`** | **`+0,0000`** | — | `0,0473` |
| **Ex. I-4 Queda de Pressão 7T-PI** ($t = 0\text{ s}$) | `1,650 kg/cm²` | `1,650 kg/cm²` | `1,650 kg/cm²` | **`1,650 kg/cm²`** | **`+0,0000`** | — | `2,020 kg/cm²` |
| **3.4 Transientes B7 — Série 7T** (4 casos) RMSE $\alpha$ | `0,0542` | `0,0572` | `0,0572` | **`0,0572`** *(QS)* | **`+0,0000`** | **`0,0537`** *(`-6,1%` vs. QS)* | `0,0431` *(Trans.)* |
| **3.5 DNB Estacionário — Todos A0–A13** ($N = 422$) RMSE rel. | `16,25%` | `9,61%` | `9,61%` | **`9,61%`** (`76,3%` em ±10%) | **`+0,0000`** | — | `8,90%` (`77,3%`) |
| **3.5 DNB Estacionário — $P \ge 6{,}9\text{ MPa}$** ($N = 396$) | `14,85%` | `8,76%` | `8,76%` | **`8,76%`** (`80,1%` em ±10%) | **`+0,0000`** | — | `8,90%` |
| **3.6 DNB Transiente 11T/12T** (8 casos) RMSE $Q_{\text{crit}}$ | `3,47%` | `1,55%` | `1,55%` | **`1,55%`** *(QS)* | **`+0,0000`** | **`1,57%`** *(Trans.)* | `2,51%` *(Trans.)* |

> [!NOTE]
> **Conservação exata (estacionário + transiente dinâmico):**
> - **A1 ($\beta = 0{,}06$, 59/59 testes):** erro máximo relativo de massa = $4{,}27 \times 10^{-16}$, energia = $3{,}90 \times 10^{-13}$.
> - **B5 (73/73 testes, `non_strict_conv = 0`):** erro máximo relativo de massa = $6{,}98 \times 10^{-16}$, energia = $6{,}06 \times 10^{-13}$.
> - **7T Transiente (`dt = 0,2 s`, 4/4 casos, Inconel-600 + BN):** erro máximo relativo de massa = $5{,}73 \times 10^{-16}$ (`< 1e-12`), energia combinada (fluido + vareta + $-V\Delta P/\Delta t$) = $1{,}16 \times 10^{-12}$ (`< 1e-11`).

---

## 2. Seção 3.4 — Transientes de Fração de Vazio no Feixe B7 (Série 7T, `dt = 0,2 s`)

| Caso | Cota | PySub `v0.4.0` QS RMSE (viés) | **PySub `v0.4.0` Trans. RMSE (viés)** | SUBCHANFLOW (Trans.) RMSE | Tempo de execução |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`7T_PI`** *(Aumento de potência)* | Inferior (`2,216 m`) | `0,0493` (`+0,0355`) | **`0,0462`** (`+0,0314`) | `0,0498` | `28,0 s` |
| | Média (`2,669 m`) | `0,0624` (`+0,0449`) | **`0,0489`** (`+0,0346`) | `0,0533` | |
| | Superior (`3,177 m`) | `0,0551` (`-0,0151`) | **`0,0482`** (`-0,0318`) | `0,0329` | |
| **`7T_FR`** *(Redução de vazão)* | Inferior (`2,216 m`) | `0,0948` (`+0,0778`) | **`0,0888`** (`+0,0666`) | `0,0862` | `34,0 s` |
| | Média (`2,669 m`) | `0,0350` (`+0,0194`) | **`0,0224`** (`+0,0020`) | `0,0294` | |
| | Superior (`3,177 m`) | `0,0430` (`-0,0291`) | `0,0594` (`-0,0540`) | `0,0405` | |
| **`7T_DP`** *(Despressurização)* | Inferior (`2,216 m`) | `0,0227` (`-0,0162`) | **`0,0225`** (`-0,0159`) | `0,0101` | `376,9 s` |
| | Média (`2,669 m`) | `0,0532` (`-0,0308`) | **`0,0528`** (`-0,0303`) | `0,0358` | |
| | Superior (`3,177 m`) | `0,0964` (`-0,0849`) | **`0,0957`** (`-0,0843`) | `0,0743` | |
| **`7T_TI`** *(Aumento de $T_{\text{in}}$)* | Inferior (`2,216 m`) | `0,0591` (`+0,0228`) | **`0,0560`** (`+0,0218`) | `0,0434` | `245,8 s` |
| | Média (`2,669 m`) | `0,0516` (`+0,0165`) | **`0,0462`** (`+0,0153`) | `0,0292` | |
| | Superior (`3,177 m`) | `0,0642` (`-0,0120`) | **`0,0568`** (`-0,0134`) | `0,0328` | |
| **Média (12 curvas)** | — | `0,0572` | **`0,0537`** (`-0,0035` / **`-6,1%`**) | `0,0431` | — |

### Análise Física da Meta Inicial (`0,050`) vs. Resultado Medido (`0,0537`)
A meta inicial de `< 0,050` planejada antes da campanha revelou-se fisicamente inatingível mantendo os fechamentos estacionários congelados (`delta = +0,0000` frente à `v0.3.0`):
- **`7T_PI` e `7T_TI` melhoraram em todas as 3 cotas** (médias `0,0556 → 0,0478` e `0,0583 → 0,0530`), refletindo a inércia térmica real do tubo aquecedor de Inconel-600 + nitreto de boro e o tempo de trânsito do fluido.
- **`7T_FR` melhorou nas cotas inferior (`0,0948 → 0,0888`) e média (`0,0350 → 0,0224`)**, mas a eliminação do avanço de fase artificial do QS expôs o viés estacionário negativo pré-existente na cota superior (`-0,0291 → -0,0540`, RMSE `0,0430 → 0,0594`).
- **`7T_DP` (despressurização lenta de 156 s)** é dominado pelo viés estacionário de vazio na cota superior (`-0,0849` QS vs. `-0,0843` Trans., RMSE `0,0964 → 0,0957` contra `0,0743` do SUBCHANFLOW), onde efeitos de inércia térmica têm papel secundário.
- Qualquer deslocamento temporal uniforme $\tau$ aplicado sobre as curvas QS da `v0.3.0` piora o RMSE médio global em relação a `0,0572` (por exemplo, $\tau = +1{,}0\text{ s}$ sobe para `0,0617`), confirmando que **`0,0537` decorre de física genuína de atraso térmico/advectivo** e não de um deslocamento artificial.
- Em revisão de plano, o usuário aprovou preservar **`delta = +0,0000`** no estacionário e ajustar o gate da suíte para **`py_trans < py_qs` e `py_trans < 0,055`**.

---

## 3. Seção 3.6 — DNB Transiente (Séries 11T [A4] e 12T [A8], `dt = 0,2 s`)

| Caso | PSBT Exp. $(t, Q)$ | SUBCHANFLOW $(t, Q)$ | PySub `v0.4.0` QS $(t, Q)$ | **PySub `v0.4.0` Trans. $(t, Q)$** | Desvio $Q$ (Trans. vs. Exp.) | Tempo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A4_PI`** | `(106,7 s, 3,81 MW)` | `(101,9 s, 3,66 MW)` | `(107,96 s, 3,829 MW)` | `(107,96 s, 3,829 MW)` | `+0,50%` | `138,8 s` |
| **`A4_FR`** | `(52,9 s, 2,50 MW)` | `(52,5 s, 2,50 MW)` | `(51,20 s, 2,500 MW)` | `(51,64 s, 2,500 MW)` | `+0,00%` | `118,1 s` |
| **`A4_DP`** | `(88,8 s, 3,59 MW)` | `(82,6 s, 3,40 MW)` | `(88,96 s, 3,589 MW)` | `(89,29 s, 3,599 MW)` | `+0,25%` | `129,2 s` |
| **`A4_TI`** | `(140,6 s, 3,16 MW)` | `(140,8 s, 3,15 MW)` | `(140,85 s, 3,157 MW)` | `(141,33 s, 3,167 MW)` | `+0,22%` | `156,4 s` |
| **`A8_PI`** | `(86,6 s, 3,81 MW)` | `(90,0 s, 3,89 MW)` | `(87,85 s, 3,835 MW)` | `(87,85 s, 3,835 MW)` | `+0,66%` | `121,6 s` |
| **`A8_FR`** | `(55,0 s, 2,48 MW)` | `(52,3 s, 2,49 MW)` | `(51,19 s, 2,490 MW)` | `(51,77 s, 2,490 MW)` | `+0,40%` | `110,7 s` |
| **`A8_DP`** | `(143,8 s, 3,37 MW)` | `(144,0 s, 3,37 MW)` | `(151,21 s, 3,514 MW)` | `(151,21 s, 3,514 MW)` | `+4,27%` | `126,4 s` |
| **`A8_TI`** | `(128,8 s, 3,22 MW)` | `(134,8 s, 3,27 MW)` | `(129,44 s, 3,229 MW)` | `(130,12 s, 3,241 MW)` | `+0,65%` | `117,9 s` |
| **RMSE Relativo $Q_{\text{crit}}$** | — | `2,51%` | `1,55%` | **`1,57%`** | — | — |

O atraso térmico do tubo aquecedor deslocou o instante de DNB em `+0,3 s` a `+0,7 s` nos transientes rápidos (`A4_FR`, `A8_FR`, `A4_DP`, `A4_TI`, `A8_TI`), aproximando os tempos de `A4_FR` e `A8_FR` do experimental e mantendo o erro relativo de potência crítica em **`1,57%`** — significativamente abaixo do **`2,51%`** do SUBCHANFLOW.

---

## 4. Painéis Comparativos Gerados (`v0.4.0`)

Todos os seis painéis em SVG e PNG foram regenerados em [`./figures/`](./figures/) a partir de [`validation_results.json`](./validation_results.json) e [`summary.json`](./summary.json):

- [`fig1_single_subchannel_void.png`](./figures/fig1_single_subchannel_void.png) — Seção 3.1: Fração de vazio em subcanais individuais S1–S4.
- [`fig2_mixing_a1_calibration.png`](./figures/fig2_mixing_a1_calibration.png) — Seção 3.2: Calibração da mistura turbulenta monofásica (Feixe A1).
- [`fig3_bundle_b5_void.png`](./figures/fig3_bundle_b5_void.png) — Seção 3.3: Fração de vazio estacionária em feixe 5×5 (B5).
- [`fig4_transient_b7_void.png`](./figures/fig4_transient_b7_void.png) — Seção 3.4: Evolução dinâmica (`dt = 0,2 s`) vs. QS dos transientes B7 (7T).
- [`fig5_steady_dnb_chf.png`](./figures/fig5_steady_dnb_chf.png) — Seção 3.5: DNB estacionário (A0–A13, EPRI-1).
- [`fig6_transient_dnb_and_summary.png`](./figures/fig6_transient_dnb_and_summary.png) — Seção 3.6: DNB transiente (11T/12T, QS vs. Trans.) e síntese global.
