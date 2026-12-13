> **Linha de Base Oficial — PySubchannel `v0.3.0` (Onda 3 — Núcleo Multi-Escala)**  
> Este documento registra a verificação completa de **regressão zero** da versão **`0.3.0`** na campanha OECD/NEA PSBT (Seções 3.1 a 3.6 e Exercício I-4) frente à linha de base estacionária **`v0.2.5`** ([`../v0.2.5/REPORT.md`](../v0.2.5/REPORT.md)) e à linha de base histórica **`v0.2.0`** ([`../v0.2.0/REPORT.md`](../v0.2.0/REPORT.md)), ambas preservadas integralmente sem alteração.

# Validação OECD/NEA PSBT — PySubchannel `v0.3.0`

**Referência-modelo:** Imke, U. & Sanchez, V. H. (2012), *"Validation of the Subchannel Code SUBCHANFLOW Using the NUPEC PWR Tests (PSBT)"*, *Science and Technology of Nuclear Installations*, Art. ID 465059.  
**Escopo da `v0.3.0` (Onda 3):** Introdução da camada multi-escala de núcleo completo (`ReactorCoreBuilder`, `Lumped 1ch/4ch`, *Zooming* 2-way monolítico e `pin_by_pin` em simetria `360°`/`1/4` com preset BEAVRS 17×17), bocais inferior/superior, bloqueios locais parciais/totais, sensibilidade à posição da aranha de barras de controle (RCCA), pleno inferior de pressão uniforme, canal de *bypass*, solver escalável paralelo (`pcg_2level` + opcional MIT `pyamg`), condução radial 1D CSR (`solve_core_fuel_rods`), exportação VTK binária base64 e interface web multi-escala — **preservando bit-a-bit os fechamentos físicos estacionários validados na `v0.2.5`**.

---

## 1. Verificação de Regressão Zero (`v0.2.5` → `v0.3.0`)

| Campanha PSBT (Imke & Sanchez, 2012) | PySubchannel `v0.2.0` | PySubchannel `v0.2.5` | **PySubchannel `v0.3.0`** | $\Delta$ (`v0.3.0` − `v0.2.5`) | SUBCHANFLOW 2.1 (Ref.) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **3.1 Subcanais S1–S4** ($N = 124$) RMSE $\alpha$ | `0,0747` | `0,0487` | **`0,0487`** | **`+0,0000`** | `0,0498` |
| **3.2 Mistura Monofásica A1** ($2.124$ pts, $\beta=0{,}06$) | `4,62 °C` | `4,62 °C` | **`4,62 °C`** (`95,4%`) | **`+0,0000`** | `4,84 °C` (`95,2%`) |
| **3.3 Feixe Estacionário B5** ($N = 73$, 3 cotas) RMSE $\alpha$ | `0,0613` | `0,0473` | **`0,0473`** | **`+0,0000`** | `0,0473` |
| **Ex. I-4 Queda de Pressão 7T-PI** ($t = 0\text{ s}$) | `1,650 kg/cm²` | `1,650 kg/cm²` | **`1,650 kg/cm²`** | **`+0,0000`** | `2,020 kg/cm²` |
| **3.4 Transientes B7 — Série 7T** (4 casos, QS) RMSE $\alpha$ | `0,0542` | `0,0572` | **`0,0572`** *(QS)* | **`+0,0000`** | `0,0431` *(Trans.)* |
| **3.5 DNB Estacionário — Todos A0–A13** ($N = 422$) RMSE rel. | `16,25%` | `9,61%` | **`9,61%`** (`76,3%` em ±10%) | **`+0,0000`** | `8,90%` (`77,3%`) |
| **3.5 DNB Estacionário — $P \ge 6{,}9\text{ MPa}$** ($N = 396$) | `14,85%` | `8,76%` | **`8,76%`** (`80,1%` em ±10%) | **`+0,0000`** | `8,90%` |
| **3.6 DNB Transiente 11T/12T** (8 casos, QS) RMSE $Q_{\text{crit}}$ | `3,47%` | `1,55%` | **`1,55%`** *(QS)* | **`+0,0000`** | `2,51%` *(Trans.)* |

> [!NOTE]
> **Conservação exata inalterada:**
> - **A1 ($\beta = 0{,}06$, 59/59 testes):** erro máximo relativo de massa = $4{,}27 \times 10^{-16}$, energia = $3{,}90 \times 10^{-13}$.
> - **B5 (73/73 testes, `non_strict_conv = 0`):** erro máximo relativo de massa = $6{,}98 \times 10^{-16}$, energia = $6{,}06 \times 10^{-13}$.

---

## 2. Painéis Comparativos Gerados (`v0.3.0`)

Todos os seis painéis em SVG e PNG foram regenerados em [`./figures/`](./figures/) a partir de [`validation_results.json`](./validation_results.json) e [`summary.json`](./summary.json):

- [`fig1_single_subchannel_void.png`](./figures/fig1_single_subchannel_void.png) — Seção 3.1: Fração de vazio em subcanais individuais S1–S4.
- [`fig2_mixing_a1_calibration.png`](./figures/fig2_mixing_a1_calibration.png) — Seção 3.2: Calibração da mistura turbulenta monofásica (Feixe A1).
- [`fig3_bundle_b5_void.png`](./figures/fig3_bundle_b5_void.png) — Seção 3.3: Fração de vazio estacionária em feixe 5×5 (B5).
- [`fig4_transient_b7_void.png`](./figures/fig4_transient_b7_void.png) — Seção 3.4: Evolução quase-estacionária dos transientes B7 (7T).
- [`fig5_steady_dnb_chf.png`](./figures/fig5_steady_dnb_chf.png) — Seção 3.5: DNB estacionário (A0–A13, EPRI-1).
- [`fig6_transient_dnb_and_summary.png`](./figures/fig6_transient_dnb_and_summary.png) — Seção 3.6: DNB transiente (11T/12T) e síntese global.
