> **Linha de Base Oficial — PySubchannel `v0.2.0`**  
> Este documento congela os resultados de validação PSBT da versão **`0.2.0`**. Qualquer aprimoramento futuro de física ou solver deve avançar a versão em `pyproject.toml` e `src/pysubchannel/__init__.py` e registrar uma nova pasta em `validation/psbt/results/v<nova_versao>/`.

# Validação do Código PySubchannel com os Testes OECD/NEA NUPEC PWR (PSBT)

**Referência-modelo:** Imke, U. & Sanchez, V. H. (2012), *"Validation of the Subchannel Code SUBCHANFLOW Using the NUPEC PWR Tests (PSBT)"*, *Science and Technology of Nuclear Installations*, Art. ID 465059 (`Subchan validation.pdf`).
**Base experimental:** OECD/NEA *Benchmark Based on NUPEC PWR Sub-channel and Bundle Tests (PSBT)* — Volume I (`NEA/NSC/DOC(2012)1`), Volume II (`NEA/NSC/R(2015)4`, Fração de Vazio e Queda de Pressão) e Volume III (`NEA/NSC/R(2015)7`, Mistura e DNB).
**Escopo avaliado:** Código **PySubchannel** em seu estado atual de implementação (sem modificações nos kernels físicos de `src/pysubchannel/`), utilizando o backend `NumbaCPUBackend` (SIMPLE + PCG/SuperLU) e tabela termodinâmica `FluidTable2D` IAPWS-IF97 completa (`4,5–17,5 MPa`, `0,30–2,90 MJ/kg`, gerada via `CoolProp 8.1.0` e carregada em cache `.npz`).

---

## 1. Comparação Arquitetural e Física: PySubchannel Atual vs. SUBCHANFLOW 2.1

Antes da análise quantitativa, a tabela abaixo resume as diferenças de modelagem física e numérica entre o **PySubchannel** (estado atual) e o **SUBCHANFLOW 2.1** (conforme reportado em Imke & Sanchez, 2012), que explicam diretamente os padrões observados nas seis campanhas experimentais.

| Fenômeno / Submodelo | PySubchannel (Atual) | SUBCHANFLOW 2.1 (Imke & Sanchez, 2012) | Impacto Esperado no PSBT |
| :--- | :--- | :--- | :--- |
| **Propriedades da água** | `FluidTable2D` IAPWS-IF97 (66×261 em $P, h$) | IAPWS-97 | Equivalente (erro médio em título de equilíbrio $< 0,003$). |
| **Atrito monofásico** | McAdams ($f = 0,184\,\mathrm{Re}^{-0,20}$) | Blasius ($f = 0,3164\,\mathrm{Re}^{-0,25}$) | Menor superestimativa de $\Delta P$ em alto $\mathrm{Re}$ no PySubchannel. |
| **Multiplicador bifásico ($\phi^2$)** | Müller-Steinhagen & Heck (1986) | Armand (1946) | Melhor aderência de $\Delta P$ no Exercício I-4 (+3,1% vs. +26,3% do SCF). |
| **Ebulição sub-resfriada (OSV)** | Saha-Zuber (1974) + perfil de Levy (1967) | Bowring (1962) | Saha-Zuber/Levy tende a antecipar vazio em baixa pressão ($5\text{ MPa}$). |
| **Relação título–vazio (Slip)** | Drift-Flux Zuber-Findlay ($C_0 = 1 + 0,13(1-x)$, $v_{gj}$ padrão) | Chexal-Lellouche (1992) ($C_0$ dependente de $P$, $\mathrm{Re}$, $\alpha$) | Maior sensibilidade à pressão no Chexal-Lellouche reduz RMSE em S1–S4 e B5. |
| **Mistura turbulenta lateral** | Monofásica $w' = \beta \bar{G} s$ (e opção nativa `checkerboard_swirl` para grades MV) | Monofásica $w' = \beta \bar{G} s$ + fator bifásico (Beus) | Desempenho equivalente/superior em A1 monofásico; leve subestimativa em alto vazio no topo de B5. |
| **Correlação de CHF / DNB** | Westinghouse W-3 (Tong, 1967; clamped em $x \in [-0,25,\,0,30]$, faixa nominal $6,9\text{–}15,9\text{ MPa}$) × fator de espaçador de Tong $F_s$ | EPRI (Reddy-Fighetti, 1983; faixa $1,4\text{–}16,9\text{ MPa}$, $x \in [-0,25,\,0,75]$) | Boa acurácia em feixes PWR de alta pressão; superestimativa expressiva em $P < 6,9\text{ MPa}$ e em rodadas de alto título ($x > 0,30$). |
| **Regime transiente ($dt > 0$)** | Não implementado (`NotImplementedError`, previsto para Onda 4) | Implícito transiente + condução radial na vareta | Avaliado em **sequência quase-estacionária** nas Seções 3.4 e 3.6, evidenciando o avanço de fase por ausência de inércia térmica e tempo de trânsito. |

> [!NOTE]
> **Verificação de conservação numérica e achado em `psbt.py`:** Em todas as simulações de feixes estacionários (A1 e B5), o PySubchannel convergiu mantendo conservação exata de massa ($\Delta\dot{m}/\dot{m} \le 5{,}3 \times 10^{-16}$) e energia ($\Delta\dot{E}/\dot{E} \le 8{,}9 \times 10^{-13}$). Durante a auditoria do repositório, identificou-se que o auxiliar existente [psbt.py](../../../../src/pysubchannel/benchmarks/psbt.py) (`build_psbt_s1_geometry()`) utiliza dimensões nominais de célula interna de feixe ($A = 87{,}88\text{ mm}^2$, $P_w = 29{,}85\text{ mm}$), ao passo que o aparato experimental de subcanal único PSBT (Volume I, Tabela 13) possui $A = 107{,}10\text{ mm}^2$ e $P_w = 54{,}65\text{ mm}$ devido às folgas do duto. Na rodada `1.2223` ($\alpha_{\text{exp}} = 0{,}3112$, $x_{\text{recalc}} = 0{,}0460$), a geometria exata da Tabela 13 resulta em $x_{\text{eq}} = 0{,}0452$ e $\alpha = 0{,}2570$ (aderente ao SUBCHANFLOW: $0{,}2687$), enquanto o auxiliar atual produz $x_{\text{eq}} = 0{,}0867$ (quase o dobro) e $\alpha = 0{,}3577$. Para fidelidade experimental, esta validação utilizou as geometrias exatas da Tabela 13 (S1–S4) e das Tabelas 15–22 (feixes) via `SubchannelGeometry` e `build_pwr_square_bundle`, preservando intacto o código-fonte do repositório.

---

## 2. Seção 3.1 — Fração de Vazio em Subcanais Individuais (Séries S1–S4)

Foram simulados todos os 126 ensaios das quatro geometrias de subcanal único do Volume I (Tabela 13, comprimento aquecido $L = 1{,}555\text{ m}$, medição por tomografia de raios X em $z = 1{,}400\text{ m}$), avaliando tanto o modelo padrão **Drift-Flux** (`Zuber-Findlay + Saha-Zuber/Levy`) quanto o **HEM** (`void_model="hem"`). Seguindo as Figs. 1–4 e Tabela 3 de Imke & Sanchez (2012), as estatísticas referem-se aos 124 pontos dentro da janela $[0;\,0{,}8]$ (2 casos de S3 com $\alpha > 0{,}8$ ficam fora da escala original).

![Seção 3.1 — Fração de Vazio em Subcanais Individuais (S1–S4)](./figures/fig1_single_subchannel_void.png)

| Série (Tipo de Subcanal) | $N$ | PySub (DF) Viés | PySub (DF) RMSE | PySub (DF) ±0,05 | PySub (HEM) RMSE | SUBCHANFLOW Viés | SUBCHANFLOW RMSE (Tab. 3) | SUBCHANFLOW ±0,05 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1** — Central típico | 43 | +0,012 | 0,077 | 51,2% | 0,083 | +0,000 | 0,049 (0,05) | 67,4% |
| **S2** — Central c/ tubo guia | 43 | +0,022 | 0,055 | 58,1% | 0,090 | +0,011 | 0,040 (0,04) | 79,1% |
| **S3** — Lateral | 18 | +0,046 | 0,111 | 38,9% | 0,063 | +0,028 | 0,079 (0,08) | 61,1% |
| **S4** — Canto | 20 | +0,007 | 0,057 | 70,0% | 0,081 | −0,007 | 0,031 (0,03) | 90,0% |
| **Média S1–S4** | **124** | **+0,022** | **0,075** | **54,6%** | **0,079** | **+0,008** | **0,050 (0,05)** | **74,4%** |

**Diagnóstico físico:**
1. O modelo **Drift-Flux** do PySubchannel supera claramente o **HEM** em S1, S2 e S4 (reduzindo o RMSE de ~0,08–0,09 para 0,055–0,077), confirmando a necessidade do deslizamento entre fases e da ebulição sub-resfriada.
2. Os maiores desvios do PySubchannel concentram-se em **baixa pressão ($4{,}9\text{–}5{,}0\text{ MPa}$)** e no regime **sub-resfriado ($x_{\text{eq}} \in [-0{,}03;\,0{,}02]$)** — por exemplo, `3.6461` ($5{,}0\text{ MPa}$, $x_{\text{eq}} = -0{,}025$: $\alpha_{\text{exp}} = 0{,}023$, $\alpha_{\text{SCF}} = 0{,}062$, $\alpha_{\text{PySub}} = 0{,}232$) e `1.6211` ($4{,}9\text{ MPa}$, $x_{\text{eq}} = +0{,}015$: $\alpha_{\text{exp}} = 0{,}375$, $\alpha_{\text{SCF}} = 0{,}447$, $\alpha_{\text{PySub}} = 0{,}544$). Nessa faixa, a combinação `Saha-Zuber + Levy` inicia a geração líquida de vapor cedo demais e o $C_0$ simplificado de Zuber-Findlay superestima $\alpha$ frente ao Chexal-Lellouche + Bowring do SUBCHANFLOW.

---

## 3. Seção 3.2 — Mistura Monofásica e Calibração de $\beta$ (Conjunto A1)

Foram simulados todos os **59 testes monofásicos do conjunto A1** ($5 \times 5$ varetas, perfil radial assimétrico Tipo C $1{,}00 / 0{,}25$, 7 grades MV + 2 NMV + 8 simples, altura total $4{,}115\text{ m}$ até os 36 termopares de saída), totalizando **2.124 pontos experimentais**.

![Seção 3.2 — Mistura Monofásica e Calibração de β no Conjunto A1](./figures/fig2_mixing_a1_calibration.png)

| Configuração / Código | Testes Conv. | Viés Médio [°C] | Desvio-Padrão $\sigma$ [°C] | RMSE [°C] | Dentro de ±10 °C | Conservação ($\Delta m/m$, $\Delta E/E$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| PySubchannel ($\beta = 0{,}01$) | 56/59* | −3,91 | 13,13 | 13,70 | 46,7% | $4{,}2\times 10^{-16}$, $1{,}4\times 10^{-14}$ |
| PySubchannel ($\beta = 0{,}02$) | 57/59* | −2,76 | 8,80 | 9,22 | 72,9% | $4{,}9\times 10^{-16}$, $2{,}4\times 10^{-14}$ |
| PySubchannel ($\beta = 0{,}03$) | 57/59* | −2,16 | 6,07 | 6,44 | 88,5% | $3{,}6\times 10^{-16}$, $6{,}9\times 10^{-14}$ |
| PySubchannel ($\beta = 0{,}04$) | 57/59* | −1,81 | 4,62 | 4,96 | 94,4% | $5{,}3\times 10^{-16}$, $1{,}6\times 10^{-13}$ |
| **PySubchannel ($\beta = 0{,}05$ — ótimo)** | **58/59** | **−1,62** | **4,19** | **4,49** | **95,8%** | **$4{,}0\times 10^{-16}$, $2{,}7\times 10^{-13}$** |
| **PySubchannel ($\beta = 0{,}06$ — padrão SCF)** | **59/59** | **−1,41** | **4,40** | **4,62** | **95,4%** | **$4{,}3\times 10^{-16}$, $3{,}9\times 10^{-13}$** |
| PySubchannel ($\beta = 0{,}08$) | 59/59 | −1,24 | 5,31 | 5,46 | 92,7% | $4{,}0\times 10^{-16}$, $6{,}2\times 10^{-13}$ |
| PySubchannel ($\beta = 0{,}10$) | 59/59 | −1,16 | 6,14 | 6,25 | 88,7% | $4{,}0\times 10^{-16}$, $8{,}9\times 10^{-13}$ |
| PySubchannel (`checkerboard_swirl`, $\beta=0{,}02$, $\Delta\beta_{\text{MV}}=0{,}015$) | 57/59 | −2,39 | 6,79 | 7,20 | 85,1% | $4{,}9\times 10^{-16}$, $9{,}1\times 10^{-14}$ |
| PySubchannel (`checkerboard_swirl`, $\beta=0{,}05$, $\Delta\beta_{\text{MV}}=0{,}015$) | 58/59 | −1,54 | 4,30 | 4,56 | 95,5% | $3{,}6\times 10^{-16}$, $2{,}6\times 10^{-13}$ |
| **SUBCHANFLOW ($\beta = 0{,}06$, Fig. 5 / 2.124 pts)** | **59/59** | **−1,16** | **4,70** | **4,84** | **95,2%** | *(Tabela 4 reporta $\sigma = 3{,}9\text{ °C}$)* |

*\*Para $\beta \le 0{,}04$, de 1 a 3 testes de vazão ultrabaixa (ex.: `01-3231`, $G = 122\text{ kg/m}^2\text{s}$) experimentam estagnação/recirculação local por empuxo no lado frio sem mistura suficiente, incompatível com o esquema upwind estritamente positivo do solver de energia; a partir de $\beta \ge 0{,}06$, 100% dos 59 testes convergem.*

**Destaque de desempenho:** No exercício de mistura monofásica A1, o **PySubchannel reproduz exatamente a curva de calibração do SUBCHANFLOW** com mínimo em $\beta \approx 0{,}05\text{–}0{,}06$, e em $\beta = 0{,}06$ (59/59 testes convergidos) atinge **RMSE = 4,62 °C** ($\sigma = 4{,}40\text{ °C}$, **95,4%** dentro de ±10 °C), **ligeiramente superior ao SUBCHANFLOW digitalizado da Fig. 5** (RMSE = 4,84 °C, $\sigma = 4{,}70\text{ °C}$, 95,2%). Nos 9 casos oficiais do Exercício II-1 (Volume III, Tabela 3.2.4-2), o erro por região (Canto / Central / Lateral) do PySubchannel acompanha o SUBCHANFLOW dentro de $0{,}1\text{–}1{,}0\text{ °C}$ (por exemplo, `01-5342`: PySub `+2,37 / +2,87 / +1,09 °C` vs. SCF `+3,44 / +3,80 / +2,05 °C`; `01-5125`: PySub `+0,34 / −1,11 / −0,28 °C` vs. SCF `+0,29 / −1,16 / −0,43 °C`). Além disso, ativar o modelo nativo de grades MV (`checkerboard_swirl` + $\Delta\beta_{\text{MV}} = 0{,}015$) em $\beta = 0{,}02$ reduz o RMSE de $9{,}22\text{ °C}$ para $7{,}20\text{ °C}$, evidenciando o efeito físico das aletas misturadoras.

---

## 4. Seção 3.3 — Fração de Vazio Estacionária em Feixes (B5–B8) e Queda de Pressão (Exercício I-4)

Adotando $\beta = 0{,}06$ (calibrado na Seção 3.2, exatamente como em Imke & Sanchez), foram simulados todos os **73 ensaios estacionários do conjunto B5** (feixe $5 \times 5$, potência axial uniforme, 7 MV + 1 NMV + 8 simples) nas três elevações de tomografia (Inferior $2{,}216\text{ m}$, Média $2{,}669\text{ m}$ e Superior $3{,}177\text{ m}$), avaliando a média nos 4 subcanais centrais. Todos os 73 casos convergiram estritamente (`non_strict_conv = 0`, conservação de massa $5{,}2\times 10^{-16}$ e energia $3{,}2\times 10^{-13}$).

![Seção 3.3 — Fração de Vazio Estacionária no Feixe B5](./figures/fig3_bundle_b5_void.png)

| Elevação no Feixe B5 ($N = 73$) | PySub Viés | PySub $\sigma$ | PySub RMSE | PySub ±0,05 | SCF Viés | SCF $\sigma$ | SCF RMSE | SCF ±0,05 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Inferior** ($z = 2{,}216\text{ m}$, Fig. 6) | +0,026 | 0,050 | 0,056 | 61,6% | +0,017 | 0,031 | 0,035 | 79,5% |
| **Média** ($z = 2{,}669\text{ m}$, Fig. 7) | +0,021 | 0,060 | 0,064 | 50,7% | +0,031 | 0,051 | 0,059 | 49,3% |
| **Superior** ($z = 3{,}177\text{ m}$, Fig. 8) | −0,048 | 0,043 | 0,064 | 52,1% | −0,025 | 0,041 | 0,048 | 68,5% |
| **Média das 3 cotas** | **−0,000** | **0,051** | **0,061** | **54,8%** | **+0,008** | **0,041** | **0,047** | **65,8%** |

**Verificação cruzada com o Volume II (Qualidade Média e Queda de Pressão — Exercício I-4):**
- **Qualidade termodinâmica média do feixe (Tabela AII-1, 135 pontos em B5, B6, B7 e B8):** o PySubchannel reproduz os títulos de equilíbrio recalculados pela OECD/NEA com RMSE de **0,0022** (B5), **0,0023** (B6), **0,0037** (B7, com tubo guia) e **0,0024** (B8), confirmando exatidão do balanço de entalpia e integração do perfil axial cossenoidal.
- **Tendência axial de vazio:** Na cota média ($z = 2{,}669\text{ m}$), o PySubchannel obtém desempenho praticamente idêntico ao SUBCHANFLOW (viés menor: `+0,021` vs. `+0,031`; acerto em ±0,05: `50,7%` vs. `49,3%`). Na cota inferior, o viés positivo (`+0,026`) reflete a antecipação da ebulição sub-resfriada (Saha-Zuber/Levy); na cota superior, o viés negativo (`−0,048`, mesmo sinal do SUBCHANFLOW `−0,025`, porém acentuado em ~0,023) decorre do comportamento de $C_0$ em alto vazio e da ausência de multiplicador bifásico de mistura turbulenta (Beus).
- **Queda de pressão (Exercício I-4, condição inicial 7T-PI — Vol. II Fig. AIV-3):** o PySubchannel (McAdams + Müller-Steinhagen & Heck + perdas diretas das grades PSBT) prevê **$\Delta P = 1{,}65\text{ kg/cm}^2$** frente à referência experimental OECD/PSBT de **$1{,}60\text{ kg/cm}^2$** (**+3,1%**, no nível dos melhores códigos participantes como FLICA, VIPRE e ASSERT-PV), enquanto o SUBCHANFLOW (Blasius + Armand) prevê **$2{,}02\text{ kg/cm}^2$ (+26,3%)**.

---

## 5. Seção 3.4 — Transientes de Fração de Vazio no Feixe B7 (Série 7T)

> [!IMPORTANT]
> **Limitação de escopo do código atual:** No PySubchannel atual, o modo transiente temporal (`SubchannelSession.solve(dt > 0)`) ainda não está implementado (previsto para a Onda 4), não modelando portanto acumulação temporal ($\partial/\partial t$) no escoamento nem capacitância térmica das varetas aquecedoras de Inconel 600. Para quantificar objetivamente o comportamento das correlações atuais ao longo das trajetórias transientes da Série 7T (Figs. 13–16 de Imke & Sanchez), executou-se uma **sequência quase-estacionária** usando as condições de contorno instantâneas tabuladas no Volume I (205 estados estacionários encadeados com *warm-start*).

![Seção 3.4 — Transientes de Fração de Vazio no Feixe B7 (Série 7T)](./figures/fig4_transient_b7_void.png)

| Transiente B7 (Série 7T) | PySub (QS) RMSE Inf / Méd / Sup | SUBCHANFLOW (Trans.) RMSE Inf / Méd / Sup | Observação Física Principal |
| :--- | :---: | :---: | :--- |
| **7T-PI** — Aumento de Potência (Fig. 13) | 0,045 / 0,053 / 0,054 | 0,050 / 0,053 / 0,033 | Avanço de fase de ~0,5 s na rampa (34–36 s) por ausência de capacitância térmica da vareta; platô superior ligeiramente abaixo. |
| **7T-FR** — Redução de Vazão (Fig. 14) | 0,086 / 0,030 / 0,049 | 0,086 / 0,029 / 0,041 | Desempenho praticamente idêntico ao SUBCHANFLOW nas três cotas (pico em ~161 s bem capturado). |
| **7T-DP** — Despressurização (Fig. 15) | 0,016 / 0,048 / 0,101 | 0,010 / 0,036 / 0,074 | Excelente aderência na cota inferior; ambos os códigos subestimam o topo na fase de *flashing* (efeito amplificado no PySubchannel). |
| **7T-TI** — Aumento de Temp. Entrada (Fig. 16) | 0,050 / 0,048 / 0,069 | 0,043 / 0,029 / 0,033 | Avanço de fase nítido (~3–4 s) na onda térmica ascendente, correspondendo exatamente ao tempo de trânsito axial ($L/u \approx 1\text{ s}$) somado à inércia térmica do aquecedor. |

---

## 6. Seção 3.5 — Fluxo Crítico de Calor / DNB Estacionário (Conjuntos A0–A13)

Foram avaliados **todos os 422 ensaios não recortados** das seis campanhas de DNB estacionário (Figs. 17–22 de Imke & Sanchez, 2012), determinando para cada teste a potência crítica $Q_{\text{crit}}$ [MW] na qual o mínimo global de $\mathrm{DNBR} = 1{,}0$ (via secante/bisseção em $\ln(\mathrm{DNBR})$ com precisão $\pm 0{,}008\text{ MW}$). No conjunto **A3** ($6 \times 6$, 57 testes na Tabela 52 vs. 47 plotados abaixo de $8{,}0\text{ MW}$ na Fig. 19), os 10 casos acima de $8\text{ MW}$ foram alinhados e verificados via programação dinâmica calibrada pela física de A2 ($r = 0{,}9914$).

![Seção 3.5 — Fluxo Crítico de Calor / Potência Crítica Estacionária (A0–A13)](./figures/fig5_steady_dnb_chf.png)

| Conjunto (Geometria / Axial) | $N$ | PySub (W-3+$F_s$) Viés Rel. | PySub RMSE Rel. (Todos) | PySub ±10% (Todos) | PySub RMSE Rel. ($P \ge 6{,}9\text{ MPa}$) | PySub ±10% ($P \ge 6{,}9\text{ MPa}$) | SCF (EPRI) Viés Rel. | SCF RMSE Rel. | SCF ±10% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A0** ($5\times 5$, 5 MV, Unif., Fig. 17) | 70 | +8,7% | 16,2% | 51,4% | 16,1% ($N=70$) | 51,4% | +6,8% | 8,3% | 84,3% |
| **A2** ($5\times 5$, 7 MV, Unif., Fig. 18) | 76 | +4,8% | 23,4% | 60,5% | 21,0% ($N=62$) | 64,5% | −9,3% | 12,6% | 55,3% |
| **A3** ($6\times 6$, 7 MV, Unif., Fig. 19) | 47 | −6,3% | 16,8% | 55,3% | 16,8% ($N=47$) | 55,3% | −8,7% | 10,8% | 63,8% |
| **A4** ($5\times 5$, 7 MV, Coss., Fig. 20) | 76 | **−0,2%** | 14,8% | 59,2% | **12,9%** ($N=72$) | 62,5% | −6,3% | 8,5% | 76,3% |
| **A8** ($5\times 5$ TG, 7 MV, Coss., Fig. 21) | 93 | +4,1% | 13,6% | **71,0%** | **11,9%** ($N=85$) | **74,1%** | −4,4% | 7,4% | 82,8% |
| **A13** ($5\times 5$, Coss. Alta $P$, Fig. 22) | 60 | −8,7% | **9,8%** | 56,7% | **9,8%** ($N=60$) | 56,7% | −3,4% | 4,2% | 100,0% |
| **Global — Todos os casos** | **422** | **+1,24%** | **16,25%** | **60,0%** | — | — | **−4,09%** | **8,90%** | **77,3%** |
| **Global — Domínio $P \ge 6{,}9\text{ MPa}$** | **396** | **−0,15%** | — | — | **14,85%** | **61,6%** | — | — | — |
| **Global — Fora de faixa $P < 6{,}9\text{ MPa}$** | **26** | **+22,29%** | **30,46%** | **34,6%** | — | — | — | — | — |

**Diagnóstico físico detalhado das divergências (W-3 + Tong $F_s$ vs. EPRI):**
1. **Regime PWR nominal (feixes cossenoidais A4, A8 e A13 com $P \ge 6{,}9\text{ MPa}$):** O PySubchannel atual apresenta comportamento sólido e fisicamente consistente — viés quase nulo em A4 (`−0,2%` global), RMSE relativo de `9,8%` (A13), `11,9%` (A8, com **74,1%** dos pontos dentro de ±10%) e `12,9%` (A4). Em **A13** (alta pressão $10\text{–}16{,}6\text{ MPa}$, altas vazões), a dispersão é muito baixa ($\sigma \approx 4{,}5\%$), mas há um viés conservador sistemático de `−8,7%` (subestimativa do ganho das grades MV em alta pressão pelo fator de Tong $F_s$ com `tdc = 0,038` frente ao fator de espaçador EPRI).
2. **Extrapolação em baixa pressão ($P < 6{,}9\text{ MPa}$, 26 casos a $4{,}9\text{–}5{,}0\text{ MPa}$ em A2, A4 e A8 — quadrados vermelhos na Fig. 5):** A correlação Westinghouse W-3 foi desenvolvida para pressões PWR ($6{,}9\text{–}15,9\text{ MPa}$). Ao ser aplicada em $5{,}0\text{ MPa}$, produz viés não-conservador de **+22,3%** e RMSE de **30,5%** (picos de +40% a +74%, como `02-1430` e `04-1730`), enquanto a correlação **EPRI** do SUBCHANFLOW cobre nativamente até $1{,}4\text{ MPa}$.
3. **Saturação do título na W-3 em feixes uniformes de baixa vazão (A0, A2, A3):** Nos piores *outliers* dentro de $P \ge 6{,}9\text{ MPa}$ (como `00-3230`, `00-3430` e `02-2430`, todos em $P = 7{,}4\text{–}9{,}8\text{ MPa}$ e $G \approx 1\,400\text{ kg/m}^2\text{s}$), o título de equilíbrio na saída ultrapassa $x > 0{,}30$ (transição para *dryout* anular). Como `w3_chf()` em [two_phase.py](../../../../src/pysubchannel/closures/two_phase.py) satura (`clamp`) o título em $x_{\max} = 0{,}30$, o CHF calculado deixa de cair em altos títulos, superestimando $Q_{\text{crit}}$ em até +69% a +73%. A correlação EPRI (válida até $x = 0{,}75$) evita totalmente esse artefato.

---

## 7. Seção 3.6 — DNB em Transientes (Séries 11T e 12T) e Síntese Global

Para os 8 transientes de DNB das Séries 11T (conjunto A4) e 12T (conjunto A8, com tubo guia), comparou-se o instante e a potência de ocorrência de DNB ($\mathrm{DNBR}_{\min} \le 1{,}0$) obtidos em **avaliação quase-estacionária** pelo PySubchannel com os valores experimentais e do SUBCHANFLOW (Tabela 10 de Imke & Sanchez, 2012).

![Seção 3.6 e Síntese Global — DNB Transiente, Exercício I-4 e Comparativo Geral](./figures/fig6_transient_dnb_and_summary.png)

| Transiente (Tabela 10) | PSBT Exp. Tempo [s] | PSBT Exp. Potência [MW] | SCF (Trans.) Tempo [s] | SCF (Trans.) Potência [MW] | PySub (QS) Tempo [s] | PySub (QS) Potência [MW] | Desvio Pot. PySub vs. Exp | Desvio Tempo PySub vs. Exp |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A4-PI** (11T Aum. Pot.) | 106,7 | 3,81 | 101,9 | 3,66 | 99,8 | 3,60 | −5,5% | −6,9 s |
| **A4-FR** (11T Red. Vazão) | 52,9 | 2,50 | 52,5 | 2,50 | 47,8 | 2,49 | −0,4% | −5,1 s |
| **A4-DP** (11T Despress.) | 88,8 | 3,59 | 82,6 | 3,40 | 83,4 | 3,43 | −4,5% | −5,4 s |
| **A4-TI** (11T Aum. Temp.) | 140,6 | 3,16 | 140,8 | 3,15 | 129,3 | 2,98 | −5,7% | −11,3 s |
| **A8-PI** (12T Aum. Pot.) | 86,6 | 3,81 | 90,0 | 3,89 | 85,0 | 3,75 | −1,6% | −1,6 s |
| **A8-FR** (12T Red. Vazão) | 55,0 | 2,48 | 52,3 | 2,49 | 51,0 | 2,49 | +0,4% | −4,0 s |
| **A8-DP** (12T Despress.) | 143,8 | 3,37 | 144,0 | 3,37 | 148,8* | 3,47* | +3,0% | +5,0 s |
| **A8-TI** (12T Aum. Temp.) | 128,8 | 3,22 | 134,8 | 3,27 | 125,9 | 3,17 | −1,6% | −2,9 s |
| **RMSE Global (8 casos)** | — | — | **3,8 s** | **2,5% (0,09 MW)** | **6,0 s** | **3,5% (0,12 MW)** | — | — |

*\*Em `A8-DP`, o $\mathrm{DNBR}_{\min}$ ao fim da janela tabulada ($144\text{ s}$) foi $1{,}043$; o valor apresentado corresponde à potência crítica W-3 nas condições finais e extrapolação linear da rampa.*

**Análise:** Mesmo em modo quase-estacionário, o PySubchannel prevê a potência crítica transiente dentro de **−5,7% a +3,0%** (RMSE de **3,5%** vs. **2,5%** do SUBCHANFLOW), aproximando-se inclusive mais do experimento do que o SUBCHANFLOW em `A4-DP`, `A8-PI` e `A8-TI`. O adiantamento sistemático do tempo de DNB (especialmente `−4` a `−11 s` em `FR` e `TI`) é um diagnóstico claro e conservador da ausência do atraso de transporte advectivo e da inércia térmica das varetas no regime quase-estacionário.

---

## 8. Conclusões e Roadmap Priorizado de Evolução do PySubchannel

A campanha completa de validação PSBT (cerca de **2.900 comparações experimentais diretas** entre fração de vazio, temperatura de mistura, queda de pressão e DNB) demonstra que a base numérica atual do **PySubchannel** (`SIMPLE` em malha deslocada + `FluidTable2D` IAPWS-IF97 + grades espaçadoras `SpacerGridSpec`) já apresenta **excelente robustez, conservação em precisão de máquina e desempenho comparável ou superior ao SUBCHANFLOW em mistura monofásica (A1) e queda de pressão bifásica (Exercício I-4)**, mantendo boa aderência no núcleo do envelope operacional PWR ($P \ge 6{,}9\text{ MPa}$, perfil cossenoidal).

Para elevar o PySubchannel ao mesmo patamar de acurácia global do SUBCHANFLOW em todo o envelope PSBT (sempre seguindo o fluxo `docs/PHYSICS_SPEC.md` → contrato → teste → `@njit` de `AGENTS.md`), recomenda-se o seguinte roadmap em ordem de impacto:

1. **Correção imediata de geometria no benchmark S1 ([psbt.py](../../../../src/pysubchannel/benchmarks/psbt.py)):** Atualizar `build_psbt_s1_geometry()` para os valores oficiais da Tabela 13 ($A = 107{,}098\text{ mm}^2$, $P_h = 29{,}845\text{ mm}$, $P_w = 54{,}645\text{ mm}$) e adicionar construtores para S2, S3 e S4.
2. **Correlação de CHF de faixa ampla (EPRI Reddy-Fighetti ou Tabela LUT Groeneveld 2006) em [two_phase.py](../../../../src/pysubchannel/closures/two_phase.py):** Principal fonte de erro na Seção 3.5 — elimina a superestimativa em baixa pressão ($P < 6{,}9\text{ MPa}$, RMSE hoje de 30,5%) e em alto título ($x > 0{,}30$ em A0/A2/A3), com potencial de reduzir o RMSE global de DNB de **16,3% para < 9%**.
3. **Fechamentos de vazio Chexal-Lellouche + Bowring (ebulição sub-resfriada):** Substitui/complementa Zuber-Findlay + Saha-Zuber/Levy, atacando diretamente o viés positivo em $5\text{ MPa}$ e reduzindo o RMSE de fração de vazio em S1–S4 (de 0,075 para ~0,04–0,05) e B5 (de 0,061 para ~0,045).
4. **Multiplicador bifásico de mistura turbulenta (Beus, $\theta_M$) + aprimoramento de estabilidade em baixo fluxo:** Corrige a leve subestimativa de vazio na cota superior do feixe B5 (`−0,048`) e trata recirculação local por empuxo em testes de vazão ultrabaixa ($\beta < 0{,}04$).
5. **Solver transiente implícito acoplado à condução na vareta (Onda 4):** Elimina o avanço de fase de $0{,}5\text{–}11\text{ s}$ observado nas séries 7T, 11T e 12T, habilitando validação transiente temporal completa.
