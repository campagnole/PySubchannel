# Histórico de Versões — PySubchannel

Todas as mudanças relevantes de física, solver numérico, arquitetura e validação são documentadas neste arquivo. O projeto adota [Semantic Versioning](https://semver.org/lang/pt-BR/).

---

## [Unreleased] — Próxima Versão (`0.3.0+`)

> **Fronteira de versão:** A tag **`v0.2.0`** marca o limite congelado da versão `0.2.0`, acompanhado de sua linha de base completa de validação OECD/NEA PSBT em `validation/psbt/results/v0.2.0/`.  
> **Regra obrigatória:** Qualquer futuro aprimoramento físico, numérico ou arquitetural (incluindo os itens abaixo) deve avançar a versão em `pyproject.toml` e `src/pysubchannel/__init__.py` e executar `validation/psbt/run_psbt_validation.bat` (ou `.sh`) para registrar e comparar a nova linha de base em `validation/psbt/results/v<nova_versao>/`.

### Aprimoramentos Planejados a Partir da Validação `v0.2.0`
- Corrigir dimensões experimentais de `build_psbt_s1_geometry()` em `src/pysubchannel/benchmarks/psbt.py` para a Tabela 13 do Volume I ($A = 107{,}098\text{ mm}^2$, $P_w = 54{,}645\text{ mm}$) e adicionar construtores S2–S4.
- Adicionar correlação de CHF de faixa ampla (**EPRI Reddy-Fighetti** ou **Groeneveld 2006 LUT**) em `src/pysubchannel/closures/two_phase.py`.
- Adicionar modelo de deslizamento **Chexal-Lellouche** + ebulição sub-resfriada de **Bowring** e multiplicador bifásico de mistura (**Beus**).
- Implementar solver transiente implícito acoplado à condução na vareta (**Onda 4**, `dt > 0`).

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
