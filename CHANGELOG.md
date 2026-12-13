# Histórico de Versões — PySubchannel

Todas as mudanças relevantes de física, solver numérico, arquitetura e validação são documentadas neste arquivo. O projeto adota [Semantic Versioning](https://semver.org/lang/pt-BR/).

---

## [Unreleased] — Próxima Versão (`0.3.0+`)

> **Fronteira de versão:** A tag **`v0.2.5`** marca a linha de base validada dos novos fechamentos físicos estacionários (`validation/psbt/results/v0.2.5/`), preservando intocada a linha de base histórica **`v0.2.0`** (`validation/psbt/results/v0.2.0/`).  
> **Regra obrigatória:** Qualquer futuro aprimoramento físico, numérico ou funcional deve avançar a versão em `pyproject.toml` e `src/pysubchannel/__init__.py` e executar `validation/psbt/run_psbt_validation.bat` (ou `.sh`) para registrar e comparar a nova linha de base em `validation/psbt/results/v<nova_versao>/`.

### Aprimoramentos Planejados (`0.3.0+`)
- Implementar solver transiente implícito acoplado à condução na vareta (**Onda 4**, `dt > 0`).

---

## [0.2.5] — 2026-12-13 *(Linha de Base Validada — Aprimoramento dos Modelos Físicos Estacionários)*

### Adicionado
- **Deriva de vazio EMVD — Lahey & Moody (1977) (`lahey_moody_emvd_enthalpy_offset` em `src/pysubchannel/closures/two_phase.py`):** opção configurável via `SolverConfig.void_drift_model` (`"none"` padrão EM alinhado ao SUBCHANFLOW/PSBT, ou `"lahey_moody"` para EMVD com `void_drift_km=1.4`), preservando transferência líquida nula de massa, M-matriz na energia e conservação exata.
- **Multiplicador de mistura turbulenta bifásica de Beus (1970, WAPD-T-2438) (`beus_two_phase_mixing_multiplier` em `src/pysubchannel/closures/two_phase.py`):** implementação pura em SI com `@njit(cache=True)`, transição *slug*–anular de Wallis ($x_M$) e decaimento hiperbólico com assíntota $x_0$, selecionável via `SolverConfig.two_phase_mixing_model` (`"beus"` padrão ou `"none"`) e `beus_theta_m` (padrão `5.0`), preservando transferência líquida nula de massa e conservação exata de energia.
- **Fração de vazio Chexal-Lellouche (1992) + Ebulição sub-resfriada de Bowring (1962) (`void_fraction_chexal_lellouche` e `bowring_levy_quality` em `src/pysubchannel/closures/two_phase.py`):** implementações puras em SI com `@njit(cache=True)`, selecionáveis via `SolverConfig.void_model` (`"chexal_lellouche"` padrão, `"drift_flux"` ou `"hem"`) e `SolverConfig.subcooled_boiling_model` (`"bowring"` padrão ou `"saha_zuber"`).
- **Correlação de CHF de faixa ampla EPRI-1 / Columbia (`chf_epri_si` em `src/pysubchannel/closures/two_phase.py`):** implementação pura em SI com `@njit(cache=True)` de Reddy & Fighetti (1983, EPRI-NP-2609), cobrindo $P \in [1{,}38;\,16{,}9]\text{ MPa}$ e $x_e \in [-0{,}25;\,0{,}75]$, com fator de fluxo axial não-uniforme $C_{\text{nu}}$, fatores opcionais de parede fria ($F_A, F_C$) e grade espaçadora ($F_g$), selecionável via `SolverConfig.chf_model` (`"epri"` padrão ou `"w3"`).
- **Construtor genérico S1–S4:** adicionado `build_psbt_single_channel_geometry(channel_type, n_z, height)` (com `PSBT_SINGLE_CHANNEL_TABLE13`) cobrindo S1, S2, S3 e S4, reutilizado diretamente pela suíte `validation/psbt/scripts/run_validation.py`.
- **Linha de Base Validada `v0.2.5` (`validation/psbt/results/v0.2.5/`):** campanha completa PSBT (Seções 3.1 a 3.6), relatório comparativo (`REPORT.md`), KPIs (`summary.json`), resultados caso a caso (`validation_results.json`) e 6 gráficos comparativos em SVG e PNG.

### Corrigido
- **Geometria experimental PSBT Exercício 1 (`src/pysubchannel/benchmarks/psbt.py`):** corrigidas as dimensões de `build_psbt_s1_geometry()` para os valores oficiais da Tabela 13 do Volume I OECD/NEA PSBT ($A = 107{,}098\text{ mm}^2$, $P_h = 29{,}845\text{ mm}$, $P_w = 54{,}645\text{ mm}$, $D_h = 4A/P_w \approx 7{,}840\text{ mm}$), substituindo os valores anteriores de célula nominal de feixe ($A = 87{,}878\text{ mm}^2$, $P_w = 29{,}845\text{ mm}$).
- **Especificação e testes:** atualizadas as Seções 5.1, 5.2, 5.5, 5.10, 5.11 e 8 de `docs/PHYSICS_SPEC.md` e expandida a suíte para 67 testes em `tests/` (incluindo integridade da baseline `v0.2.5` e regressão contra `v0.2.0`).

### Resumo Quantitativo da Linha de Base PSBT (`v0.2.0` → `v0.2.5`)

| Campanha PSBT (Imke & Sanchez, 2012) | PySubchannel `v0.2.0` | **PySubchannel `v0.2.5`** | SUBCHANFLOW 2.1 (Ref.) |
| :--- | :---: | :---: | :---: |
| **3.1 Subcanais Individuais S1–S4** ($N=124$) | RMSE $\alpha = 0{,}0747$ | **RMSE $\alpha = 0{,}0487$** (`−34,8%`) | RMSE $\alpha = 0{,}0498$ |
| **3.2 Mistura Monofásica A1** ($2.124$ pts, $\beta=0{,}06$) | RMSE $= 4{,}62\text{ °C}$ | **RMSE $= 4{,}62\text{ °C}$** (`95,4%`) | RMSE $= 4{,}84\text{ °C}$ (`95,2%`) |
| **3.3 Feixe Estacionário B5** ($N=73$, 3 cotas) | RMSE $\alpha = 0{,}0613$ | **RMSE $\alpha = 0{,}0473$** (`−22,8%`) | RMSE $\alpha = 0{,}0473$ |
| **Ex. I-4 Queda de Pressão 7T-PI** ($t=0\text{ s}$) | $\Delta P = 1{,}65\text{ kg/cm}^2$ | **$\Delta P = 1{,}65\text{ kg/cm}^2$ (+3,1%)** | $\Delta P = 2{,}02\text{ kg/cm}^2$ (+26,3%) |
| **3.4 Transientes B7 — Série 7T** (4 casos) | RMSE $\alpha = 0{,}0542$ *(QS)* | RMSE $\alpha = 0{,}0572$ *(QS)* | RMSE $\alpha = 0{,}0431$ *(Trans.)* |
| **3.5 DNB Estacionário A0–A13** ($N=422$) | `16,25%` (`14,85%` em $P\ge 6{,}9$) | **`9,61%`** (**`8,76%`** em $P\ge 6{,}9$) | `8,90%` |
| **3.6 DNB Transiente 11T/12T** (8 casos, Tab. 10) | `3,47%` (`6,0 s`) *(QS)* | **`1,55%`** (**`3,08 s`**) *(QS)* | `2,51%` (`3,8 s`) *(Trans.)* |

---

## [0.2.0] — 2026-12-13 *(Linha de Base Validada — Limite desta Versão)*

### Capacidades Consolidadas
- **Núcleo Termo-hidráulico SoA + Numba (`@njit(cache=True)`):** solver acoplado `SIMPLE` em malha deslocada com PCG/SuperLU, conservação exata de massa ($< 10^{-15}$) e energia ($< 10^{-12}$), condições de contorno de parede/simetria, perfis radiais/axiais configuráveis e arranjos PWR completos ($16 \times 16$ KWU/Westinghouse e $17 \times 17$).
- **Escoamento Bifásico (Fase 2):** `FluidTable2D` IAPWS-IF97 com serialização binária `.npz`, ebulição sub-resfriada (Saha-Zuber + Levy), fração de vazio (Drift-Flux Zuber-Findlay e HEM), multiplicador de atrito (Müller-Steinhagen & Heck), transferência de calor (Thom) e CHF/DNBR (Westinghouse W-3 + fator de espaçador de Tong $F_s$).
- **Grades Espaçadoras Detalhadas (Onda 1):** malha axial alinhada às faces da grade, perdas de carga (`direct`, `rehme`, `detailed_geometric`), aletas misturadoras (`checkerboard_swirl`) e fator de ganho de CHF/HTC.
- **Condução Radial 1D na Vareta:** pastilha $\text{UO}_2$ (Fink 2000) + *gap* de hélio + Zircaloy-4 (MATPRO/IAEA) + temperatura efetiva de Rowlands.
- **Módulo de Desempenho, Otimização Dakota e Interface Web (Onda 2):** `PerformanceEvaluator`, driver `pysubchannel-dakota`, análise multiobjetivo de Pareto / NSGA-II e interface gráfica web local (`pysubchannel-gui`) com exportação VTK 3D (`.vtu`).
- **Suíte Completa de Validação OECD/NEA PSBT (`validation/psbt/`):** base experimental + curvas SUBCHANFLOW 2.1 (`psbt_reference_dataset.json`), tabela IAPWS-IF97 comprimida (`iapws_psbt_full.npz`), executores locais (`run_psbt_validation.bat` / `.sh`), gerador de gráficos SVG/PNG e resultados congelados em `validation/psbt/results/v0.2.0/`.

### Resumo Quantitativo da Linha de Base PSBT (`v0.2.0`)

| Campanha PSBT (Imke & Sanchez, 2012) | PySubchannel `v0.2.0` | SUBCHANFLOW 2.1 (Ref.) | Observação |
| :--- | :---: | :---: | :--- |
| **3.1 Subcanais Individuais S1–S4** ($N=124$) | RMSE médio $\alpha = 0{,}075$ | RMSE médio $\alpha = 0{,}050$ | Drift-Flux supera HEM em S1, S2 e S4. |
| **3.2 Mistura Monofásica A1** ($2.124$ pts, $\beta=0{,}06$) | **RMSE $= 4{,}62\text{ °C}$** (`95,4%` em ±10 °C) | RMSE $= 4{,}84\text{ °C}$ (`95,2%` em ±10 °C) | 59/59 convergidos; ótimo em $\beta=0{,}05$ (`4,49 °C`). |
| **3.3 Feixe Estacionário B5** ($N=73$, 3 cotas) | RMSE médio $\alpha = 0{,}061$ | RMSE médio $\alpha = 0{,}047$ | Qualidade média B5–B8 vs. Tab. AII-1: RMSE $\le 0{,}0037$. |
| **Ex. I-4 Queda de Pressão 7T-PI** ($t=0\text{ s}$) | **$\Delta P = 1{,}65\text{ kg/cm}^2$ (+3,1%)** | $\Delta P = 2{,}02\text{ kg/cm}^2$ (+26,3%) | Referência OECD/PSBT: $1{,}60\text{ kg/cm}^2$. |
| **3.4 Transientes B7 — Série 7T** (4 casos) | RMSE médio $\alpha = 0{,}054$ *(QS)* | RMSE médio $\alpha = 0{,}043$ *(Trans.)* | Avaliação quase-estacionária (solver $dt>0$ na Onda 4). |
| **3.5 DNB Estacionário A0–A13** ($N=422$) | RMSE rel. `16,3%` (`14,9%` em $P \ge 6{,}9\text{ MPa}$) | RMSE rel. `8,9%` | W-3 + Tong $F_s$ (`9,8%` em A13; viés `−0,2%` em A4). |
| **3.6 DNB Transiente 11T/12T** (8 casos, Tab. 10) | RMSE $Q_{\text{crit}} = 3{,}5\%$ *(QS)* | RMSE $Q_{\text{crit}} = 2{,}5\%$ *(Trans.)* | Potência crítica entre `−5,7%` e `+3,0%` do experimento. |
