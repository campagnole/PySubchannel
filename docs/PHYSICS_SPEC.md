# Especificação Física e Numérica — PySubchannel (Consolidada: Fase 1, Fase 2 Bifásico e Benchmark PSBT)

## 1. Convenções Gerais e Unidades
- **Sistema de Unidades:** Estritamente SI em todos os módulos internos e interfaces de acoplamento (`m`, `kg`, `s`, `K`, `Pa`, `W`, `J`).
- **Precisão Numérica:** Ponto flutuante `float64` para campos físicos; inteiros `int32`/`int8` para índices de malha e conectividade.
- **Índices:**
  - Subcanal: $i \in \{0, \dots, N_{ch}-1\}$
  - Gap lateral: $g \in \{0, \dots, N_{gap}-1\}$, conectando $i = \text{from}[g]$ a $j = \text{to}[g]$, com convenção canônica $i < j$.
  - Plano axial: $n \in \{0, \dots, N_z\}$ ($n=0$ entrada inferior, $n=N_z$ saída superior), definindo $N_z$ volumes axiais com altura $\Delta z_n = z_{n+1} - z_n$.
  - Vareta combustível: $r \in \{0, \dots, N_{rod}-1\}$.

## 2. Topologia e Convenção de Sinais nos Gaps
Para cada gap $g$ entre $(i, j)$ com $i < j$:
- O fluxo cruzado de diversão por unidade de comprimento axial, $w'_g$ [$\text{kg}/(\text{m}\cdot\text{s})$], é **positivo** quando o fluido escoa de $i \to j$.
- O fator de incidência é:
  $$S_{i,g} = \begin{cases} +1 & \text{se } i = \text{from}[g] \\ -1 & \text{se } i = \text{to}[g] \\ 0 & \text{caso contrário} \end{cases}$$
- **Conservação topológica exata:** $\sum_{i=0}^{N_{ch}-1} S_{i,g} = 0$ para todo gap $g$.
- **Elementos PWR Completos (16×16, 17×17) e Tubos Guias:** Cada posição $(r_y, r_x)$ da grade quadrada de passo $P$ pode abrigar uma vareta combustível de raio $r_{\text{rod}} = D_{\text{rod}}/2$ ou um tubo guia / instrumentação não aquecido de raio $r_{\text{gt}} = D_{\text{gt}}/2$. Para cada subcanal $i$ adjacente ao conjunto de pinos $\mathcal{P}(i)$:
  $$A_i = \Delta x_i \Delta y_i - \sum_{p \in \mathcal{P}(i)} \frac{\pi}{4} r_p^2, \qquad P_{w,i} = P_{\text{wall},i} + \sum_{p \in \mathcal{P}(i)} \frac{\pi}{2} r_p, \qquad P_{h,i} = \sum_{\substack{p \in \mathcal{P}(i) \\ p \text{ combustível}}} \frac{\pi}{2} r_p$$
  e a largura do gap $g$ entre dois pinos adjacentes $(p_1, p_2)$ é $s_g = P - r_{p_1} - r_{p_2}$ (ou $w_{\text{dist}} - r_p$ em gaps adjacentes à fronteira). Tubos guias possuem $q'_p = 0$.
- **Condição de Contorno Lateral (`wall` vs. `symmetry`):**
  - **Parede / Duto (`wall`):** representa seção de testes ou canal encaixotado; inclui o perímetro molhado da parede externa ($P_{\text{wall},i} > 0$) nos subcanais de borda e canto, reduzindo $D_{h,i}$ e a velocidade axial junto à fronteira.
  - **Simetria (`symmetry`):** representa rede infinita ou fronteira reflexiva entre elementos de núcleo aberto (PWR *open-lattice*), com plano de simetria em $w_{\text{dist}} = P/2$ e tensão de cisalhamento nula na fronteira ($P_{\text{wall},i} = 0$). Para varetas idênticas e potência uniforme, $D_{h,\text{canto}} = D_{h,\text{borda}} = D_{h,\text{interno}}$ e a velocidade axial é idêntica em todos os subcanais ($u_{\text{borda}} = u_{\text{canto}} = u_{\text{interno}}$, $\max |w'_g| < 10^{-12}$).
- **Distribuição Radial de Potência por Vareta (`uniform`, `cosine`, `custom`):** cada vareta $(r_y, r_x)$ recebe um fator radial $f_R^{\text{rod}}(r_y, r_x) \ge 0$ (zerado em tubos guias), podendo ser:
  - `uniform`: constante igual a $1.0$ (com fator de pico opcional na vareta central);
  - `cosine`: perfil cossenoidal 2D simétrico $f_R^{\text{rod}}(r_y, r_x) = C \cos(\gamma u_x)\cos(\gamma u_y)$ com $u_x = (r_x - c)/R_{\max}$, $u_y = (r_y - c)/R_{\max}$, $c = (N_{\text{rods}}-1)/2$, normalizado à média unitária nas varetas combustíveis com fator de pico radial configurável;
  - `custom`: matriz explícita $(N_{\text{rods}}, N_{\text{rods}})$ definida por vareta.

## 3. Equações de Conservação (Regime Permanente, Esquema SIMPLE)

### 3.1 Conservação de Massa
$$\dot{m}_{i, n+1} - \dot{m}_{i, n} + \Delta z_n \sum_{g \in \mathcal{G}(i)} S_{i,g} \, w'_{g, n+1} = 0$$

### 3.2 Conservação de Energia
$$\dot{m}_{i, n+1} h_{i, n+1} - \dot{m}_{i, n} h_{i, n} + \Delta z_n \sum_{g \in \mathcal{G}(i)} S_{i,g} \, w'_{g, n+1} h^*_{g, n+1} + \Delta z_n \sum_{g \in \mathcal{G}(i)} S_{i,g} \, q'^T_{g, n+1} = q'_{i, n} \Delta z_n$$

onde $h^*_g$ é a entalpia *donor-cell* e a mistura turbulenta sem transferência líquida de massa é $q'^T_g = w'^T_g \big[(h_{\text{from}[g]} - h_{\text{to}[g]}) - \Delta h_{\text{eq},g}^{\text{VD}}\big]$, com $w'^T_g = \Theta_{\text{TP},g}\,(\gamma_{\beta,g}\beta_{\text{bare}} + \Delta\beta_{\text{grid},n,g})\,\bar{G}_g s_g$ ($\Theta_{\text{TP},g}$ via multiplicador de Beus na Seção 5.10, termo opcional de deriva de vazio EMVD $\Delta h_{\text{eq},g}^{\text{VD}}$ na Seção 5.11 e fator de escala multi-escala $\gamma_{\beta,g} = \text{gap\_beta\_mult}[g]$ da Seção 10.2, igual a $1.0$ no modo pino-a-pino).

### 3.3 Conservação de Momento Axial
$$(P_{i, n+1} - P_{i, n}) A_i + \left(\frac{\dot{m}_{i, n+1}^2}{\rho_{i, n+1} A_i} - \frac{\dot{m}_{i, n}^2}{\rho_{i, n} A_i}\right) + \Delta z_n \sum_{g \in \mathcal{G}(i)} S_{i,g} \, w'_{g, n+1} u^*_{g, n+1} + \Delta z_n \sum_{g \in \mathcal{G}(i)} S_{i,g} \, f_T w'^T_{g, n+1} (u_{\text{from}[g]} - u_{\text{to}[g]}) = -\Delta z_n \left(\frac{\phi_{lo}^2 f_i}{2 D_{h,i}} + \frac{\phi_{grid}^2 K_{grid, i, n}}{2 \Delta z_n}\right) \frac{\dot{m}_i |\dot{m}_i|}{\rho_i A_i} - \rho_i g_0 A_i \Delta z_n$$

No modo monofásico, $\phi_{lo}^2 = \phi_{grid}^2 = 1$.

### 3.4 Conservação de Momento Lateral (Gap $g$)
$$\frac{(u^*_g w'_g)_{n+1} - (u^*_g w'_g)_n}{\Delta z_n} + \frac{K_{G,g}}{2 \rho^*_g s_g l_g} |w'_{g, n+1}| w'_{g, n+1} = \frac{s_g}{l_g} \left(P_{\text{from}[g], n+1} - P_{\text{to}[g], n+1}\right)$$

onde $K_{G,g} = \gamma_{K,g}\,K_G$ ($\gamma_{K,g} = \text{gap\_k\_mult}[g]$, igual a $1.0$ em malhas pino-a-pino e escalado pelo número equivalente de fileiras de varetas em malhas *coarse*/multi-escala na Seção 10.2). O acoplamento pressão–velocidade é resolvido globalmente via esquema **SIMPLE** com matriz esparsa Simétrica Positiva Definida (SPD) de correção de pressão $P'$, assegurando conservação exata de massa a cada iteração. Nos planos de fronteira $z = 0$ e $z = H$, perdas localizadas de bocal inferior ($K_{\text{inlet},i}$), bocal superior / aranha ($K_{\text{outlet},i}$) e bloqueios locais parciais/totais seguem a Seção 10.3.

## 4. Condução Radial 1D na Vareta Combustível e Banco de Dados de Materiais
$$\frac{1}{r} \frac{d}{dr}\left(k(T) \, r \frac{dT}{dr}\right) + q'''(r, z_n) = 0$$
Todas as propriedades termofísicas sólidas residem exclusivamente no banco de dados modular `src/pysubchannel/data/materials.yaml` (extensível por arquivos YAML do usuário), compilado no Anel 0A (`core/database.py`) em arrays SoA contíguos (`float64`/`int32`) para avaliação pura em `@njit(cache=True)` sem constantes fixas no código:
- **Leis de condutividade térmica $k(T)$ suportadas pelo banco de dados:**
  1. **Fink–Maxwell-Eucken (`fink_maxwell_eucken`):** para combustíveis óxidos ($\text{UO}_2$ 95% TD, 94% TD, 100% TD; MOX 95% TD), com $\tau = T_{\text{clip}} \times 10^{-3}$, porosidade $\phi$ e fator $\beta_\phi$:
     $$k(T) = \left[\frac{c_0}{c_1 + c_2\tau + c_3\tau^2} + \frac{c_4}{\tau^{2.5}}\exp\!\left(-\frac{c_5}{\tau}\right)\right]\frac{1 - \phi}{1 + \beta_\phi\,\phi}$$
     Para $\text{UO}_2$ 95% TD (Fink, 2000; *J. Nucl. Mater.* 279:1–18): $c_0 = 100$, $c_1 = 7.5408$, $c_2 = 17.692$, $c_3 = 3.6142$, $c_4 = 6400$, $c_5 = 16.35$, $\phi = 0.05$, $\beta_\phi = 0.5$, $T \in [300, 3100]\text{ K}$.
  2. **Polinomial (`polynomial`):** $k(T) = \sum_{m=0}^{4} a_m T_{\text{clip}}^m$ para revestimentos e combustíveis metálicos/silicetos (Zircaloy-4 MATPRO/IAEA: $a_0 = 7.51$, $a_1 = 2.09\times 10^{-2}$, $a_2 = -1.45\times 10^{-5}$, $a_3 = 7.67\times 10^{-9}$, $T \in [300, 1800]\text{ K}$; além de ZIRLO, M5, FeCrAl, SS316, SS304, Inconel 718 e $\text{U}_3\text{Si}_2$).
  3. **Tabulada (`tabulated`):** interpolação linear contínua sobre pares $(T_j, k_j)$ em SI definidos em YAML.
  4. **Constante (`constant`):** valor escalar $k_0$ (verificação analítica).
- **Pastilha:** Volumes Finitos harmônicos ($O(\Delta r^2)$) + TDMA/Picard.
- **Gap de Hélio:** condutância equivalente $h_{gap}$ [$\text{W}/(\text{m}^2\cdot\text{K})$].
- **Revestimento:** resistência cilíndrica logarítmica exata por anel com $k(T)$ do material selecionado no banco.
- **Contorno Convectivo:** Dittus-Boelter em monofásico (multiplicado por `htc_grid_mult`), limitado por ebulição nucleada de **Thom (1965)** quando $T_{w,1\phi} > T_{sat} + \Delta T_{sat,Thom}$.
- **Temperatura Doppler (Rowlands):** $T_{Doppler} = \frac{4}{9} T_{center} + \frac{5}{9} T_{surface}$.
- **Dilatação Térmica Linear (Referência Experimental — Santos, 2012, Eq. 3.15, pp. 65–66):** $\ell_x = \ell_x^{T_0}[1 + \alpha(T - T_0)]$, com coeficientes $\alpha$ registrados em `materials.yaml` (Zircaloy $5.6\times 10^{-6}\text{ K}^{-1}$, aço inox $17\times 10^{-6}\text{ K}^{-1}$, aço estrutural $12\times 10^{-6}\text{ K}^{-1}$, acrílico $70\times 10^{-6}\text{ K}^{-1}$).

## 5. Modelo Bifásico (Fase 2)

### 5.1 Ebulição Sub-resfriada (NVG — `subcooled_boiling_model`)
O título real de escoamento $x \in [0, 1]$ a partir do título termodinâmico de equilíbrio $x_{eq} = (h - h_f)/h_{fg}$ utiliza o perfil exponencial de Levy (1967) a jusante do ponto de destacamento de bolhas $x_d = -c_{p,f}\Delta T_{\text{sub},d}/h_{fg}$:
$$x = \begin{cases} 0 & \text{se } x_{eq} \le x_d \\ x_{eq} - x_d \exp\!\left(\dfrac{x_{eq}}{x_d} - 1\right) & \text{se } x_{eq} > x_d \end{cases}$$
O critério de sub-resfriamento de destacamento $\Delta T_{\text{sub},d}$ é selecionável via `SolverConfig.subcooled_boiling_model`:
1. **Bowring (1962, HPR-10) (`"bowring"`, padrão):** com $P_{\text{bar}} = P \times 10^{-5}$, velocidade líquida superficial $v_l = G / \rho_f$ e teto de início de ebulição nucleada (ONB) $\Delta T_{\text{ONB}} = q'' / h_{1\phi}$ (Dittus-Boelter),
   $$\eta = (14.0 + 0.1\,P_{\text{bar}})\times 10^{-6}\;[\text{K}\cdot\text{m}^3/\text{W}], \qquad \Delta T_{\text{sub},d} = \min\!\left(\frac{\eta\,q''}{v_l},\;\frac{q''}{h_{1\phi}}\right)$$
2. **Saha-Zuber (1974) (`"saha_zuber"`):** com $Pe = G D_h c_{p,f} / k_f$,
   $$\Delta T_{\text{sub},d} = \begin{cases} 0.0022\,\dfrac{q'' D_h}{k_f} & Pe \le 70\,000 \\ 153.8\,\dfrac{q''}{G c_{p,f}} & Pe > 70\,000 \end{cases}$$

### 5.2 Fração de Vazio ($\alpha$) — `void_model`
Densidade da mistura: $\rho_m = (1-\alpha)\rho_{l,\text{eff}} + \alpha \rho_g$. O fechamento $\alpha(x)$ é selecionável via `SolverConfig.void_model`:
1. **Chexal-Lellouche (1992, *Prog. Nucl. Energy* 27(4):255–295) (`"chexal_lellouche"`, padrão):** correlação *drift-flux* independente de regime em faixa completa para escoamento vertical ascendente água–vapor. Com velocidades superficiais $j_g = Gx/\rho_g$, $j_f = G(1-x)/\rho_f$, $j = j_g + j_f$, números de Reynolds $\text{Re}_g = GxD_h/\mu_g$, $\text{Re}_f = G(1-x)D_h/\mu_f$, $\text{Re} = \max(\text{Re}_g, \text{Re}_f)$ e $P_{\text{crit}} = 22.120\text{ MPa}$:
   $$A_1 = \frac{1}{1 + \exp(-\text{Re}/60\,000)}, \qquad B_1 = \min(0.8,\,A_1), \qquad K_0 = B_1 + (1-B_1)\left(\frac{\rho_g}{\rho_f}\right)^{0.25}, \qquad r = \frac{1 + 1.57\,(\rho_g/\rho_f)}{1 - B_1}$$
   $$C_1 = \frac{4 P_{\text{crit}}^2}{P(P_{\text{crit}} - P)}, \qquad L(\alpha) = \frac{1 - \exp(-C_1 \alpha)}{1 - \exp(-C_1)}, \qquad C_0(\alpha) = \frac{L(\alpha)}{K_0 + (1 - K_0)\alpha^r}$$
   $$v_{gj}(\alpha) = 1.41\left[\frac{(\rho_f - \rho_g) g_0 \sigma}{\rho_f^2}\right]^{0.25} C_2\,C_3\,C_4\,(1 - \alpha)^{B_1}$$
   com $C_5 = \sqrt{150\,\rho_g/\rho_f}$, $C_2 = 1$ se $C_5 \ge 1$ senão $[1 - \exp(-C_5/(1-C_5))]^{-1}$; $C_3 = \max(0.50,\,2\exp(-|\text{Re}_f|/60\,000))$; $C_7 = (D_2/D_h)^{0.6}$ ($D_2 = 0.09144\text{ m}$), $C_8 = C_7/(1-C_7)$, $C_4 = 1$ se $C_7 \ge 1$ senão $[1 - \exp(-C_8)]^{-1}$. A raiz implícita de $f(\alpha) = \alpha[C_0(\alpha) j + v_{gj}(\alpha)] - j_g = 0$ em $(0, 1)$ (com $f(0) = -j_g < 0$ e $f(1) = j_f > 0$) é resolvida numericamente por bisseção garantida até $10^{-9}$.
2. **Zuber-Findlay (1965) (`"drift_flux"`):**
   $$\alpha = \frac{x}{\rho_g \left[ C_0 \left(\dfrac{x}{\rho_g} + \dfrac{1-x}{\rho_f}\right) + \dfrac{v_{gj}}{G} \right]}, \qquad C_0 = 1.0 + 0.13(1-x), \qquad v_{gj} = 1.41 \left[\frac{\sigma g_0 (\rho_f - \rho_g)}{\rho_f^2}\right]^{0.25} (1-x)^{0.5}$$
3. **Modelo Homogêneo de Equilíbrio — HEM (`"hem"`):** caso limite com $C_0 = 1$, $v_{gj} = 0$.

### 5.3 Multiplicador de Atrito Bifásico — Müller-Steinhagen & Heck (1986)
$$\phi_{lo}^2 = \left[1 + 2\left(\frac{B}{A} - 1\right)x\right](1-x)^{1/3} + \frac{B}{A} x^3, \qquad \frac{B}{A} = \frac{f_{go}\,\rho_f}{f_{lo}\,\rho_g}$$
Grades espaçadoras: multiplicador homogêneo $\phi_{grid}^2 = 1 + x(\rho_f/\rho_g - 1)$.

### 5.4 Transferência de Calor em Ebulição Nucleada — Thom (1965)
$$\Delta T_{sat,Thom} = 22.65\,(q'' \times 10^{-6})^{0.5}\exp\!\left(-\frac{P}{8.7\times 10^6}\right)$$

### 5.5 Fluxo Crítico de Calor (CHF) e Margem DNBR (`chf_model`)
Avaliado em cada volume axial aquecido ($P_{h,i} > 0$, $q''_{\text{local}} = q'_{i,n} / P_{h,i} > 0$) fornecendo $\text{DNBR} = q''_{\text{CHF,eff}} / q''_{\text{local}}$. O modelo é selecionável via `SolverConfig.chf_model`:

1. **EPRI-1 / Columbia — Reddy & Fighetti (1983, EPRI-NP-2609) (`chf_model="epri"`, padrão):** correlação generalizada de subcanal para feixes de varetas PWR/BWR válida em faixa ampla ($P \in [1.38,\,16.9]\text{ MPa}$, $G \in [271,\,5560]\text{ kg/(m}^2\cdot\text{s)}$, $x_e \in [-0.25,\,0.75]$). Com pressão reduzida $P_r = P / P_{\text{crit}}$ ($P_{\text{crit}} = 22.120\text{ MPa}$), fluxo mássico imperial $G_M = |G|\times 737.3381\times 10^{-6}\;[\text{Mlbm}/(\text{hr}\cdot\text{ft}^2)]$, fluxo térmico local $q''_M = q''_{\text{local}} / 3.15459075\times 10^6\;[\text{MBtu}/(\text{hr}\cdot\text{ft}^2)]$ e título de equilíbrio de entrada $x_{\text{in}} = (h_{0,i} - h_f)/h_{fg}$:
   $$A = p_1\,P_r^{p_2}\,G_M^{p_5 + p_7 P_r}, \qquad C = p_3\,P_r^{p_4}\,G_M^{p_6 + p_8 P_r}$$
   com constantes universais $p_1 = 0.5328$, $p_2 = 0.1212$, $p_3 = 1.6151$, $p_4 = 1.4066$, $p_5 = -0.3040$, $p_6 = 0.4843$, $p_7 = -0.3285$ e $p_8 = -2.0749$. Na forma de balanço térmico (com conversão final $q''_{\text{CHF,SI}} = 3.15459075\times 10^6\,q''_{\text{CHF},M}\;[\text{W/m}^2]$):
   $$q''_{\text{CHF},M} = \frac{A\,F_A - x_{\text{in}}}{C\,F_C\,F_g\,C_{\text{nu}} + \dfrac{x_e - x_{\text{in}}}{q''_M}}$$
   - **Fator de fluxo axial não-uniforme ($C_{\text{nu}}$):** com $Y(z) = \frac{1}{z_h}\int_0^{z_h} \frac{q''(z')}{q''(z)}\,dz'$ sobre o comprimento aquecido $z_h$,
     $$C_{\text{nu}} = \max\!\left(0.25,\; 1.0 + \frac{Y(z) - 1.0}{1.0 + G_M}\right)$$
     reduzindo identicamente a $C_{\text{nu}} = 1.0$ para perfil axial uniforme ($Y = 1$).
   - **Fatores opcionais de parede fria (`epri_cold_wall`, padrão `False` para PWR):** quando ativos em subcanais com $P_w > P_h$, $F_A = G_M^{0.1}$ e $F_C = 1.183\,G_M^{0.1}$; caso contrário, $F_A = F_C = 1.0$.
   - **Fator opcional de grade espaçadora (`epri_grid_factor`, padrão `False`, pois grades típicas de feixes PWR já integram a base EPRI-1):** $F_g = \text{clip}(1.3 - 0.3\,C_g,\,0.55,\,1.30)$ em função do coeficiente de perda da grade $C_g$ (reduzindo a $F_g = 1.0$ para $C_g = 1.0$ ou quando desativado). Um `f_chf_override > 0` explícito em `SpacerGridSpec` multiplica diretamente $q''_{\text{CHF,eff}}$.
   - No limite $q''_{\text{local}} \to 0$, a expressão reduz suavemente à forma local $\max(A F_A - x_e,\,0)/(C F_C F_g C_{\text{nu}})$, com piso físico de $10^4\text{ W/m}^2$.

2. **Westinghouse W-3 — Tong (1967) (`chf_model="w3"`):** correlação PWR clássica ($P \in [6.9,\,15.9]\text{ MPa}$, $x_e \in [-0.25,\,0.30]$) multiplicada pelo fator de espaçador de Tong $F_s$ (Seção 6.6).

### 5.6 Fatores de Canal Quente dos Subcanais ($F_{\Delta H}$, $F_Q$ e $F_R$)
Com a entalpia média ponderada pela vazão mássica no plano axial $n$, $\bar{h}_n = \frac{\sum_j \dot{m}_{j,n} h_{j,n}}{\sum_j \dot{m}_{j,n}}$, e o aumento médio de entalpia do feixe $\overline{\Delta h}_n = \bar{h}_n - \bar{h}_0$:
- **Fator de Canal Quente de Elevação de Entalpia ($F_{\Delta H}$):**
  $$F_{\Delta H}(z_n, i) = \frac{h_{i, n} - h_{i, 0}}{\overline{\Delta h}_n} \quad (n \ge 1), \qquad F_{\Delta H}(0^+, i) = \frac{q'_{i, 0} / \dot{m}_{i, 0}}{\left(\sum_j q'_{j, 0}\right) / \dot{m}_{\text{tot}}}$$
  No plano de saída ($n = N_z$), $F_{\Delta H, i} = F_{\Delta H}(z_{N_z}, i)$ e o fator do elemento é $F_{\Delta H} = \max_i F_{\Delta H, i}$. Para entalpia de entrada uniforme, satisfaz exatamente $\frac{\sum_i \dot{m}_{i, N_z} F_{\Delta H, i}}{\sum_i \dot{m}_{i, N_z}} = 1$.
- **Fator de Pico de Fluxo de Calor Local ($F_Q$):** com fluxo médio $\overline{q''} = \frac{\sum_{n,j} q'_{j,n} \Delta z_n}{\sum_{n,j} P_{h,j} \Delta z_n}$,
  $$F_{Q, n, i} = \begin{cases} \dfrac{q'_{i, n} / P_{h, i}}{\overline{q''}} & \text{se } P_{h,i} > 0 \\ 0 & \text{se } P_{h,i} = 0 \end{cases}, \qquad F_Q = \max_{n, i} F_{Q, n, i}$$
- **Fator de Potência Radial do Subcanal ($F_{R, i}$):** razão entre o fluxo de calor médio axial do subcanal $i$ e $\overline{q''}$ (sem efeito de mistura lateral):
  $$F_{R, i} = \frac{\left(\sum_n q'_{i,n} \Delta z_n\right) / (P_{h,i} H)}{\overline{q''}} \quad (P_{h,i} > 0)$$

### 5.7 Diagnósticos Hidráulicos Axiais (Velocidade e Perda de Carga)
Para avaliação axial pós-processada em todos os planos e volumes:
- **Velocidade Axial ($u$):** $u_{n, i} = \dfrac{\dot{m}_{n, i}}{\rho_{n, i} A_i}\;[\text{m/s}]$ nos nós $n \in \{0, \dots, N_z\}$.
- **Perda de Carga em Pressão ($\Delta P$):** queda de pressão total acumulada $\Delta P_{\text{cum}}(z_n, i) = P_{0, i} - P_{n, i}\;[\text{Pa}]$, queda local por volume $\Delta P_{n, i} = P_{n, i} - P_{n+1, i}\;[\text{Pa}]$ e parcela irreversível (atrito + grades) $\Delta P_{\text{irr}, n, i} = K_{\text{loss}, n, i}\,\dfrac{G_{\text{mid}, n, i} |G_{\text{mid}, n, i}|}{2 \rho_{\text{mid}, n, i}}$ acumulada em $\Delta P_{\text{irr,cum}}(z_n, i) = \sum_{m=0}^{n-1} \Delta P_{\text{irr}, m, i}$.
- **Coeficiente de Perda de Carga ($K$):** perda irreversível adimensional local por volume e acumulada desde a entrada:
  $$K_{\text{loss}, n, i} = \phi_{lo, n, i}^2\,f_{n, i}\,\frac{\Delta z_n}{D_{h, i}} + \phi_{\text{grid}, n, i}^2\,K_{\text{eff}, n, i}, \qquad K_{\text{cum}}(z_n, i) = \sum_{m=0}^{n-1} K_{\text{loss}, m, i}$$
  com $K_{\text{eff}, n, i} = K_{\text{grid}, n, i} + C_v(\text{Re}_{n, i})\,\varepsilon_{\text{Rehme}, n, i}^2$.

### 5.8 Métricas de Desempenho, Margens de Projeto e PEC (Onda 2)
No módulo `performance/` (Anel 2), todos os indicadores escalares para avaliação de projeto e otimização (Dakota) seguem estritamente o SI:
- **Potência de Bombeamento Hidráulico ($W_{\text{pump}}$):**
  $$W_{\text{pump}} = \sum_{i=0}^{N_{ch}-1} \frac{\dot{m}_{0, i}}{\rho_{0, i}}\,\Delta P_{\text{cum}}(H, i) \quad [\text{W}], \qquad \eta_{th/p} = \frac{Q_{\text{tot}}}{\max(W_{\text{pump}}, 10^{-12})}$$
- **Índice Termohidráulico PEC (Webb, 1981):** compara ganho de transferência de calor à penalidade de perda de carga a potência de bombeamento constante em relação a um feixe liso de referência $(h_0, K_0)$:
  $$\text{PEC} = \frac{\overline{h}_{\text{conv}} / h_0}{\left(\overline{K}_{\text{tot}} / K_0\right)^{1/3}}$$
  (Na ausência de referência explícita, adota a razão média $\overline{\text{htc\_grid\_mult}}$ no numerador e $\overline{K}_{\text{tot}} / \overline{K}_{\text{wall}}$ no denominador, reduzindo exatamente a $1.0$ para feixe liso sem grades.)
- **Margens de Segurança Assinadas (`DesignLimits`):** positivas quando viáveis e negativas quando violadas ($M_{\text{DNBR}} = \text{DNBR}_{\min} - \text{DNBR}_{\text{lim}}$, $M_{T,\text{fuel}} = T_{\text{fuel,lim}} - T_{\text{center,max}}$, $M_{T,\text{clad}} = T_{\text{clad,lim}} - T_{\text{clad,max}}$, $M_{\Delta P} = \Delta P_{\text{lim}} - \Delta P_{\text{core}}$, $M_\alpha = \alpha_{\text{lim}} - \alpha_{\max}$, $M_u = u_{\text{lim}} - u_{\max}$).

### 5.9 Otimização Multi-Objetivo, Frente de Pareto e Indicação do Ótimo (Onda 2)
No pacote `optimization/` (Anel 3), a otimização multi-objetivo suporta $M \ge 2$ objetivos conflitantes $f_1(\mathbf{x}), \dots, f_M(\mathbf{x})$ (cada qual com sentido `minimize` ou `maximize` e peso $w_k > 0$) sujeitos às restrições de `DesignLimits` e `ResponseSpec(kind="constraint")`:
- **Forma Canônica de Minimização:**
  $$\tilde{f}_k(\mathbf{x}) = \begin{cases} -f_k(\mathbf{x}) & \text{se } \text{sense}_k = \text{maximize} \\ +f_k(\mathbf{x}) & \text{se } \text{sense}_k = \text{minimize} \end{cases}$$
- **Dominância de Pareto com Prioridade de Viabilidade (Deb, 2002):**
  Entre soluções válidas (`status == "OK"`), a Frente de Pareto $\mathcal{P}$ é extraída preferencialmente do conjunto viável ($\mathcal{F}$, onde todas as margens de projeto e restrições explícitas são satisfeitas; recorrendo a todas as avaliações válidas somente se $\mathcal{F} = \emptyset$). Um ponto $\mathbf{a}$ domina $\mathbf{b}$ ($\mathbf{a} \prec \mathbf{b}$) se e somente se:
  $$\forall k \in \{1, \dots, M\},\; \tilde{f}_k(\mathbf{a}) \le \tilde{f}_k(\mathbf{b}) + \epsilon \quad \text{e} \quad \exists k,\; \tilde{f}_k(\mathbf{a}) < \tilde{f}_k(\mathbf{b}) - \epsilon$$
  com $\epsilon = 10^{-12}$. No algoritmo evolutivo nativo NSGA-II, soluções viáveis dominam sempre inviáveis; entre duas inviáveis, vence a de menor violação quadrática normalizada $V(\mathbf{x}) \ge 0$.
- **Normalização Utopia–Nadir:** sobre a frente não-dominada $\mathcal{P}$, definem-se o ponto **Utopia (Ideal)** $u_k^* = \min_{p \in \mathcal{P}} \tilde{f}_k(p)$ e o ponto **Nadir** $n_k^* = \max_{p \in \mathcal{P}} \tilde{f}_k(p)$, obtendo coordenadas adimensionais invariantes a escala:
  $$\hat{f}_k(p) = \begin{cases} \dfrac{\tilde{f}_k(p) - u_k^*}{n_k^* - u_k^*} & \text{se } n_k^* - u_k^* > 10^{-12} \\ 0 & \text{caso contrário} \end{cases}, \qquad \bar{w}_k = \frac{w_k}{\sum_{j=1}^{M} w_j}$$
- **Critérios de Indicação do Ótimo de Compromisso ($p^* \in \mathcal{P}$):**
  1. **`utopia` (padrão — Compromisso $L_2$ ao Ponto Utopia):** $p^* = \arg\min_{p \in \mathcal{P}} \sqrt{\sum_{k=1}^{M} \bar{w}_k\,\hat{f}_k(p)^2}$.
  2. **`topsis` (Proximidade Relativa Utopia vs. Nadir):** maximiza $C(p) = D^-(p) / \big(D^+(p) + D^-(p)\big)$, com $D^+(p) = \sqrt{\sum_k \bar{w}_k \hat{f}_k(p)^2}$ e $D^-(p) = \sqrt{\sum_k \bar{w}_k (1 - \hat{f}_k(p))^2}$.
  3. **`knee` (Joelho da Frente):** maximiza a distância perpendicular ao hiperplano (ou segmento em 2D) que une os pontos âncora extremos de $\mathcal{P}$ no espaço normalizado (reduzindo a `utopia` para $|\mathcal{P}| < 3$).
  4. **`weighted_sum` (Soma Ponderada Normalizada):** $p^* = \arg\min_{p \in \mathcal{P}} \sum_{k=1}^{M} \bar{w}_k\,\hat{f}_k(p)$.
- **Indicador de Hipervolume Normalizado ($\text{HV}_{\text{norm}} \in [0, 1]$):** volume dominado por $\mathcal{P}$ no cubo normalizado $[0, 1]^M$ em relação ao ponto de referência nadir $(1, \dots, 1)$ (calculado exatamente em 2D pela soma de retângulos disjuntos e por inclusão-exclusão/amostragem determinística em $M \ge 3$).

### 5.10 Multiplicador de Mistura Turbulenta Bifásica — Beus (1970) (`two_phase_mixing_model`)
Em regime bifásico, a turbulência induzida pelas bolhas e golfadas intensifica a troca turbulenta lateral sem transferência líquida de massa entre subcanais adjacentes $(i, j)$ através do gap $g$:
$$w'^T_{g, n} = \Theta_{\text{TP}}(n, g)\,\left(\beta_{\text{bare}} + \Delta\beta_{\text{grid}}(n, g)\right)\,\bar{G}_{g, n+1}\,s_g$$
O fechamento de $\Theta_{\text{TP}} \ge 1$ é selecionável via `SolverConfig.two_phase_mixing_model`:
1. **Beus (1970, WAPD-T-2438 / CTF / SUBCHANFLOW) (`"beus"`, padrão):** a partir do título real médio no gap $x_g = \frac{1}{4}(x_{n,i} + x_{n+1,i} + x_{n,j} + x_{n+1,j})$, pressão média $P_g$, fluxo mássico médio $\bar{G}_g$, diâmetro hidráulico médio $D_{h,g} = \frac{1}{2}(D_{h,i} + D_{h,j})$ e número de Reynolds líquido $\text{Re}_g = |\bar{G}_g| D_{h,g} / \mu_f(P_g)$, define-se o título de transição *slug*–anular de Wallis ($j_g^* = 0.4 + 0.6\,j_f^*$):
   $$x_M = \frac{\dfrac{0.4\sqrt{\rho_f(\rho_f - \rho_g)\,g_0\,D_{h,g}}}{|\bar{G}_g|} + 0.6}{\sqrt{\dfrac{\rho_f}{\rho_g}} + 0.6}, \qquad x_0 = x_M\,\min\!\left(0.57\,\text{Re}_g^{0.0417},\;0.95\right)$$
   e o multiplicador contínuo por partes (com pico $\Theta_M = \text{beus\_theta\_m} \ge 1$, padrão $5.0$):
   $$\Theta_{\text{TP}}(x_g) = \begin{cases} 1.0 & \text{se } x_g \le 0 \\ 1.0 + (\Theta_M - 1.0)\,\dfrac{x_g}{x_M} & \text{se } 0 < x_g \le x_M \\ 1.0 + (\Theta_M - 1.0)\,\dfrac{x_M - x_0}{x_g - x_0} & \text{se } x_g > x_M \end{cases}$$
   Por simetria exata em $(i, j)$, $\Theta_{\text{TP}}(n, g)$ preserva identicamente a conservação global de energia ($< 10^{-11}$), a transferência líquida nula de massa ($< 10^{-12}$), a simetria 2×2 e reduz-se exatamente a $\Theta_{\text{TP}} \equiv 1.0$ em regime monofásico ($x_g = 0$).
2. **Constante (`"none"`):** mantém $\Theta_{\text{TP}} \equiv 1.0$ (mistura monofásica).

### 5.11 Deriva de Vazio em Troca de Massa Igual — EMVD (Lahey & Moody, 1977) (`void_drift_model`)
O PySubchannel adota troca turbulenta de massa igual (**EM**, sem transferência líquida de massa turbulenta, $\Delta\dot{m}_{\text{turb}} = 0$), permitindo ativar opcionalmente o modelo de **deriva de vazio (*Void Drift*) de Lahey & Moody (1977)** (**EMVD**) via `SolverConfig.void_drift_model`:
1. **EM puro (`"none"`, padrão):** $\Delta h_{\text{eq},g}^{\text{VD}} \equiv 0$ (alinhado ao SUBCHANFLOW 2.1 na validação OECD/NEA PSBT, Tabela 7).
2. **EMVD — Lahey & Moody (1977) (`"lahey_moody"`):** em escoamento bifásico com subcanais adjacentes $(i, j)$ de fluxos mássicos distintos ($G_i \ne G_j$), a fase vapor tende a migrar para o subcanal de maior fluxo mássico até a distribuição de equilíbrio de vazio (com atenuação linear $f_{\text{ann}}(\bar{\alpha}_g) = \text{clip}((1 - \bar{\alpha}_g)/0.25,\,0,\,1)$ na transição para escoamento anular/névoa $\bar{\alpha}_g > 0.75$):
   $$(\alpha_i - \alpha_j)_{\text{eq}} = f_{\text{ann}}(\bar{\alpha}_g)\,K_M\,\bar{\alpha}_g\,\frac{G_i - G_j}{\bar{G}_g}, \qquad \bar{\alpha}_g = \frac{\alpha_i + \alpha_j}{2}, \qquad \bar{G}_g = \frac{|G_i| + |G_j|}{2}$$
   com constante empírica configurável $K_M = \text{void\_drift\_km} \ge 0$ (padrão canônico $K_M = 1.4$). Mapeando os estados de equilíbrio limitados $\alpha_{\text{eq},i/j} = \text{clip}\!\left(\bar{\alpha}_g \pm \frac{1}{2}(\alpha_i - \alpha_j)_{\text{eq}},\,0,\,1\right)$ via título saturado exato $x(\alpha) = \frac{\alpha\rho_g}{\alpha\rho_g + (1-\alpha)\rho_f}$, obtém-se a diferença de entalpia de equilíbrio equivalente sob troca de massa igual ($\Delta\dot{m}_{\text{turb}} = 0$, concordando em $O(\Delta\alpha^3)$ com $\frac{\rho_f\rho_g}{\bar{\rho}_m^2}h_{fg}\Delta\alpha_{\text{eq}}$ e estritamente limitada a $[-h_{fg}, +h_{fg}]$):
   $$\Delta h_{\text{eq},g}^{\text{VD}} = h_{fg}\,\left[x(\alpha_{\text{eq},i}) - x(\alpha_{\text{eq},j})\right], \qquad q'^T_{g,\text{EMVD}} = w'^T_g\,\left[(h_i - h_j) - \Delta h_{\text{eq},g}^{\text{VD}}\right]$$
   Quando o canal doador da deriva é monofásico sub-resfriado ($\alpha_{\text{doador}} = 0$), $\Delta h_{\text{eq},g}^{\text{VD}}$ é limitado à magnitude da difusão externa $(h_i - h_j)$ no mesmo sentido para impedir resfriamento não-físico de líquido sub-resfriado. Por antissimetria exata em $(i, j)$, o termo entra de forma estritamente conservativa no lado direito da equação de energia implícita (com sub-relaxação de ponto fixo nas iterações externas SIMPLE), mantendo a matriz diagonalmente dominante (M-matriz), conservação exata de massa ($< 10^{-12}$) e energia ($< 10^{-11}$), simetria 2×2 e redução idêntica ao regime monofásico quando $\bar{\alpha}_g = 0$.

## 6. Modelagem de Grades Espaçadoras (Onda 1)

### 6.1 Malha Axial Alinhada às Grades
Quando um conjunto não vazio de grades espaçadoras $\{k = 0, \dots, M-1\}$ é especificado, cada grade de altura de tira $L_{s,k} > 0$ e elevação central $z_{c,k}$ ocupa o intervalo exato $[z_{\text{bot},k}, z_{\text{top},k}] = [\max(0, z_{c,k} - L_{s,k}/2), \min(H, z_{c,k} + L_{s,k}/2)]$ (com ajuste de borda nos extremos $0$ e $H$ para evitar volumes degenerados $< 5\text{ mm}$ e rejeição explícita de sobreposição $z_{\text{top},k} > z_{\text{bot},k+1}$). Cada grade forma exatamente 1 volume axial na malha, e os vãos livres entre grades são subdivididos proporcionalmente ao espaçamento-alvo $\Delta z_{\text{target}} = H / N_z$. Sem grades, a malha permanece uniforme com $N_z$ volumes.

### 6.2 Perda de Carga Localizada ($K_{\text{grid}, n, i}$) e Banco de Dados de Grades (`spacer_grids.yaml`)
Todas as características geométricas padrão de grades espaçadoras (espessuras e alturas de tiras, dimensões de aletas, coeficientes de arrasto por elemento e forma da Tabela A.1, constantes de correlação e bancos Westinghouse 17×17, KWU 16×16, PSBT B5, Karoutas 1995 AS e Santos 2012 CDTN ASC) residem no banco de dados modular `src/pysubchannel/data/spacer_grids.yaml`. No volume axial $n$ ocupado pela grade $k$, o coeficiente efetivo de perda localizada $K_{\text{eff}, n, i}$ suporta quatro formulações selecionáveis por grade:
1. **Direta (`direct`):** $K_{\text{eff}, n, i} = K_{\text{loss}, k, i}$ (escalar uniforme ou diferenciado por subcanal).
2. **Rehme (1973) (`rehme`):** a partir da razão de bloqueio projetada $\varepsilon_{k,i} = A_{\text{proj},k,i} / A_i \in [0, 0.9)$ e do número de Reynolds local $\text{Re}_{n,i} = |\dot{m}_{\text{mid}}| D_{h,i} / (A_i \mu_{\text{mid}})$,
   $$C_v(\text{Re}) = \min\!\left(20.0,\; 3.5 + 73.14\,\text{Re}^{-0.264} + 2.79 \times 10^{10}\,\text{Re}^{-2.79}\right), \qquad K_{\text{Rehme}, n, i} = C_v(\text{Re}_{n,i})\,\varepsilon_{k,i}^2$$
   com $\text{Re} \ge 10^3$ na avaliação de $C_v$.
3. **Decomposição Geométrica Simplificada (`detailed_geometric`):** compatibilidade legada com soma estática $(C_{d,\text{strap}}\varepsilon_{\text{strap}} + C_{d,\text{spring}}\varepsilon_{\text{spring}} + C_{d,\text{vane}}\varepsilon_{\text{vane}})/(1-\varepsilon_{\text{tot}})^2 + f_{\text{strap}}(L/D_h)\varepsilon_{\text{strap}}/(1-\varepsilon_{\text{tot}})^2$.
4. **Modelo Mecanístico Completo — Chun & Oh (1998), In et al. (2002) e Santos (2012, Anexo A, pp. 178–180) (`chun_oh_in`):** baseado no balanço de forças hidráulicas com áreas projetadas e molhadas exatas de cada elemento construtivo da grade (tiras de espessura $t_s$ e altura $L$, molas, apoios/*dimples*, soldas e aletas misturadoras) e dependência dinâmica do número de Reynolds local $\text{Re} = U_0 D_h / \nu$ e do número de Reynolds na altura da tira $\text{Re}_L = U_0 L / \nu$:
   $$\Delta p = K\,\frac{\rho U_0^2}{2}, \qquad K = K_{\text{forma}}^{\text{grade}} + K_{\text{atrito}}^{\text{grade}} + K_{\text{atrito}}^{\text{feixe}} + K_{\text{forma}}^{\text{mistura}}$$
   - **Perda de forma estrutural ($K_{\text{forma}}^{\text{grade}}$, Eq. A.2–A.3 & Tabela A.1):** com razão de área bloqueada por elemento $\varepsilon_m = A_{s,m}/A_0$ e bloqueio estrutural total $\varepsilon = \min(0.85, \sum_m \varepsilon_m)$:
     - Modo por componentes (`chun_oh_form_mode="components"`, padrão):
       $$K_{\text{forma}}^{\text{grade}} = \sum_{m} \frac{C_{d,m}\,\varepsilon_m}{(1 - \varepsilon_m)^2}$$
       com $C_{d,m}$ lidos de `spacer_grids.yaml` (Tabela A.1 de Santos, 2012, p. 179): tira reta $0.90$, tira arredondada $0.45$, mola horizontal $0.45$, mola vertical $1.20$, apoio horizontal $0.45$, apoio oval $0.76$, solda a montante $1.17$, solda a jusante $0.42$.
     - Modo semiempírico In et al. (2002) (`chun_oh_form_mode="in_2002"`, $3\times 10^4 < \text{Re} < 10^5$):
       $$C_{d,g}(\text{Re}) = 2.75 - 0.27\log_{10}(\text{Re}), \qquad K_{\text{forma}}^{\text{grade}} = \frac{C_{d,g}(\text{Re})\,\varepsilon}{(1 - \varepsilon)^2}$$
   - **Projeção geométrica exata de tiras e área molhada:** quando `strap_thickness` $t_s > 0$ é informado em um feixe quadrado de passo $P$ e distância de parede $w_{\text{dist}}$, o compilador calcula exatamente para cada subcanal:
     - Interno: $A_{s,\text{tira}} = 2 P t_s - t_s^2$, $A_f = 4(P - t_s)L$;
     - Borda (com tira periférica): $A_{s,\text{tira}} = (P + w_{\text{dist}})t_s - t_s^2$, $A_f = (2 w_{\text{dist}} + P - 2 t_s)L$;
     - Canto: $A_{s,\text{tira}} = 2 w_{\text{dist}} t_s - t_s^2$, $A_f = 2(w_{\text{dist}} - t_s)L$.
     Para aletas misturadoras de área de pá $A_{\text{pá}}$, ângulo $\theta_v$ e multiplicidade $N_v$ por subcanal, $A_v = N_v A_{\text{pá}}\sin\theta_v$ e $\varepsilon_v = A_v / A_0$.
   - **Atrito de camada limite sobre as tiras ($K_{\text{atrito}}^{\text{grade}}$, Eq. A.4–A.6):** placa plana com transição laminar $\to$ turbulenta em $\text{Re}_{L,\text{crit}} = 30\,000$ ($L_t = L\min(1, \text{Re}_{L,\text{crit}}/\text{Re}_L)$, $\text{Re}_{L_t} = \min(\text{Re}_L, \text{Re}_{L,\text{crit}})$):
     $$C_{f,\text{lam}} = \frac{1.328}{\sqrt{\text{Re}_{L_t}}}, \qquad C_{f,\text{tur}} = \frac{0.455}{\left(\log_{10}\text{Re}_L\right)^{2.58}}, \qquad K_{\text{atrito}}^{\text{grade}} = \left(C_{f,\text{lam}}\frac{L_t}{L} + \frac{\max[C_{f,\text{tur}}(L - L_t), 0]}{L}\right)\frac{A_f / A_0}{(1 - \varepsilon)^2}$$
   - **Atrito acelerado no feixe de varetas dentro da grade ($K_{\text{atrito}}^{\text{feixe}}$, Eq. A.7–A.9):** com $\lambda(\text{Re}) = 0.184\,\text{Re}^{-0.2}$ para $\text{Re} > 3\times 10^4$, $0.316\,\text{Re}^{-0.25}$ para $2300 \le \text{Re} \le 3\times 10^4$ e $64/\text{Re}$ para $\text{Re} < 2300$:
     $$K_{\text{atrito}}^{\text{feixe}} = \frac{\lambda(\text{Re})\,(L / D_h)}{(1 - \varepsilon)^2}$$
     No solver de subcanal (onde o atrito nu $\lambda_{\text{solver}}(\text{Re})\,L/D_h$ já integra a equação de momento axial da célula), soma-se apenas o **excesso por contração** $\Delta K_{\text{atrito}}^{\text{feixe}} = K_{\text{atrito}}^{\text{feixe}} - \lambda_{\text{solver}}(\text{Re})\,(L/D_h)$ (sem dupla contagem), de modo que a perda total da célula reproduza exatamente Eq. (A.2).
   - **Perda de forma do dispositivo misturador ($K_{\text{forma}}^{\text{mistura}}$, Eq. A.10 & Tabela A.1):**
     $$K_{\text{forma}}^{\text{mistura}} = C_{dm}\,\frac{A_v}{A_0}$$
     com $C_{dm} = 1.17$ (Chun & Oh, 1998 — aletas *split* AS) ou $C_{dm} = 0.72$ (In et al., 2002 — aletas 22° / ASC), lidos de `spacer_grids.yaml`.

No kernel de momento axial, soma-se $K_{\text{eff}, n, i} = K_{\text{grid}, n, i} + C_v(\text{Re}_{n,i})\,\varepsilon_{\text{Rehme}, n, i}^2 + K_{\text{Chun-Oh,excess}, n, i}(\text{Re}_{n,i}, \text{Re}_{L,n,i})$, multiplicado por $\phi_{\text{grid}}^2$ em regime bifásico.

### 6.3 Intensificação de Mistura Turbulenta e Decaimento Axial ($\beta_{\text{eff}}$)
A jusante de cada grade $k$ ($z_{\text{mid}, n} \ge z_{\text{top},k}$, $\Delta z_k = z_{\text{mid},n} - z_{\text{top},k}$), com $D_{h,g} = \frac{1}{2}(D_{h,\text{from}[g]} + D_{h,\text{to}[g]})$, suportam-se dois modelos selecionáveis via `mixing_decay_model`:
1. **Exponencial clássico (`exponential`, padrão):**
   $$\Delta\beta_{k}(n, g) = \Delta\beta_{0,k} \exp\!\left(-\frac{\Delta z_k}{\lambda_{\text{mix},k}\,D_{h,g}}\right)$$
2. **Yang & Chung (1996b) — Correlação de turbulência pós-grade (Santos, 2012, Eq. 2.22, p. 42 & Fig. 4.4/4.5/4.16) (`yang_chung_1996`):**
   $$\Delta\beta_{k}(n, g) = \Delta\beta_{0,k} \exp\!\left(-c_{\text{YC}}\left(\frac{\Delta z_k}{D_{h,g}} + z_{0,\text{YC}}\right)\right)$$
   com $c_{\text{YC}} = 0.387$ e $z_{0,\text{YC}} = 0.57$ (e amplitude nominal $A_{\text{YC}} = 3.97558\,\beta_{\text{bare}}$ quando `delta_beta_mv` não é sobrescrito), capturando o rápido decaimento da turbulência nos primeiros $10\text{–}15\,D_h$ verificado por LDV em Yang & Chung (1996b) e Santos (2012).

A combinação entre múltiplas grades usa $\beta_{\text{eff}}(n, g) = \beta_{\text{bare}} + \mathcal{S}_k\big[\Delta\beta_k(n, g)\big]$, onde $\mathcal{S}_k \in \{\text{max}, \text{nearest}, \text{sum}\}$.

### 6.4 Fluxo Cruzado Direcionado por Aletas Misturadoras (Split-Vane) e Decaimento do Movimento Secundário ($SF$)
Cada grade com aletas misturadoras define um padrão de orientação por gap $s_{\text{vane}, k, g} \in [-1, +1]$ (`none`, `checkerboard_swirl`, `uniform_x`, `uniform_y` ou vetor customizado $(N_{\text{gap}},)$). No padrão canônico `checkerboard_swirl` (Westinghouse/PSBT) sobre gaps internos, $s_x(i_x, i_y) = (-1)^{i_x + i_y}$ e $s_y(i_x, i_y) = -(-1)^{i_x + i_y}$, garantindo divergência líquida nula em todos os subcanais internos. O coeficiente direcionado com decaimento axial exponencial simples ou em duas escalas (campo próximo de *crossflow* rápido $\lambda_{\text{near}}$ + campo distante de vórtice/*swirl* $\lambda_{\text{vane}}$, calibrado nos dados LDV de Santos, 2012) é:
$$f_{\text{decay},k}(\Delta z_k, D_{h,g}) = w_{\text{near},k}\exp\!\left(-\frac{\Delta z_k}{\lambda_{\text{near},k}\,D_{h,g}}\right) + (1 - w_{\text{near},k})\exp\!\left(-\frac{\Delta z_k}{\lambda_{\text{vane},k}\,D_{h,g}}\right)$$
$$C_{\text{vane}}(n, g) = \mathcal{S}_k\!\left[s_{\text{vane},k,g}\,C_{\text{vane},0,k}\,f_{\text{decay},k}(\Delta z_k, D_{h,g})\right]$$
com redução exata ao decaimento exponencial único quando $w_{\text{near},k} = 0$. Os valores referenciais extraídos de Santos (2012) e armazenados em `spacer_grids.yaml` distinguem claramente o regime de mistura:
- **Grade AS *swirl*-dominante (Karoutas et al., 1995; Santos, 2012, Fig. 4.7):** $SF_0 = 0.218$, $\lambda_{\text{vane}} = 15.09\,D_h$ ($R^2 = 0.996$);
- **Grade ASC *crossflow*-dominante com corte (CDTN; Santos, 2012, Fig. 4.18 & Fig. 4.21):** decaimento mais acelerado no campo próximo ($SF_0 = 0.151$, $\lambda_{\text{vane}} = 10.08\,D_h$ em 1 escala, $R^2 = 0.952$; ou 2 escalas com $R^2 = 0.998$).

Para validação quantitativa contra medidas LDV/PIV (Santos, 2012, Eq. 3.34 e 3.60, pp. 83 e 104), define-se o **Índice de Movimento Secundário Médio por plano axial ($SF$):**
$$SF_{\text{sub}}(z_n) = \frac{\sum_{g \in \mathcal{G}_{\text{eval}}} s_g \left|v_{\text{lat}, n, g}\right|}{\sum_{g \in \mathcal{G}_{\text{eval}}} s_g \bar{u}_{\text{ax}, n, g}}, \qquad v_{\text{lat}, n, g} = \frac{w'_{n+1, g}}{\bar{\rho}_{n+1, g}\,s_g}$$
Dois modos de acoplamento são selecionáveis via `SolverConfig.vane_crossflow_mode`:
1. **`momentum` (padrão, conservativo via SIMPLE):** define $C_{\text{vane}}(n, g)$ como a razão adimensional de deflexão lateral alvo ($v_{\text{vane}} / u_{\text{ax}}$, com $C_{\text{vane},0} = 2\,\varepsilon_{\text{vane}}\sin\theta_v\cos\theta_v$ por padrão) e $w'_{\text{vane}, n, g} = C_{\text{vane}}(n, g)\,\bar{G}_{g, n+1}\,s_g$, adicionando no RHS da equação discreta de momento lateral do gap $g$ (Seção 3.4) o termo consistente de impulso convectivo + equilíbrio de arrasto das aletas:
   $$F_{\text{vane}, g, n} = \left(a_{\text{inert}, g, n} + a_{\text{fric}, g, n}\right) w'_{\text{vane}, n, g} - \frac{u_{\text{prev}, g, n}}{\Delta z_n}\,w'_{\text{vane}, n-1, g}$$
   No limite de gradiente transversal nulo ($\Delta P = 0$), a decomposição $\tilde{w}' = w' - w'_{\text{vane}}$ elimina o atraso inercial artificial da malha axial e reproduz exatamente $w'_g(z) = C_{\text{vane}}(z)\,\bar{G}_g\,s_g$ desde a face superior da grade ($z = z_{\text{top}}$), enquanto o desvio induzido por pressão $\tilde{w}'$ obedece integralmente à equação SIMPLE e impõe continuidade exata em todos os volumes ($< 10^{-12}$).
2. **`thermal` (didático, troca térmica direcionada sem alterar $P'$):** decompõe $C_{\text{vane}}$ na camada de pré-processamento em sua projeção de divergência nula $C_{\text{swirl}}$ ($\sum_{g \in \mathcal{G}(i)} S_{i,g}\,C_{\text{swirl}, g} = 0$) e componente residual $C_{\text{disp}} = C_{\text{vane}} - C_{\text{swirl}}$, aplicando advecção direcional de vórtice $w'_{\text{swirl}, g} = C_{\text{swirl}}(n, g)\,\bar{G}_g s_g$ e dispersão simétrica $\frac{1}{2}|C_{\text{disp}}|\,\bar{G}_g s_g$ na equação de energia implícita, preservando estritamente dominância diagonal, entalpia uniforme e balanço global de energia ($< 10^{-11}$).

### 6.5 Intensificação Convectiva de HTC — Yao, Hochreiter & Leech (1982)
A jusante de cada grade $k$, o coeficiente convectivo monofásico de Dittus-Boelter na vareta é multiplicado pelo fator pré-compilado `htc_grid_mult(n_z, n_ch)` antes da aplicação do teto de ebulição nucleada de Thom (1965):
$$\frac{\text{Nu}_k(n, i)}{\text{Nu}_0} = \left[1 + 5.55\,\varepsilon_{k,i}^2 \exp\!\left(-0.13\,\frac{\Delta z_k}{D_{h,i}}\right)\right] \left[1 + \varepsilon_{\text{vane}, k, i}^2 \tan^2(\theta_{v,k}) \exp\!\left(-0.34\,\frac{\Delta z_k}{D_{h,i}}\right)\right]^{0.4}$$
combinado entre grades pelo mesmo operador $\mathcal{S}_k$ (reduzindo exatamente a $1.0$ sem grades).

### 6.6 Fator de Espaçador no CHF (W-3) — Tong (1972)
O fluxo crítico de calor efetivo em cada volume aquecido é $q''_{\text{CHF,eff}} = F_s\,q''_{\text{CHF,W3}}$, onde o fator de espaçador de Tong ($F_s \ge 1$) em função do fluxo mássico $G_M = |G| \times 737.3381 \times 10^{-6}\;[\text{Mlbm}/(\text{hr}\cdot\text{ft}^2)]$ e do coeficiente efetivo de difusão térmica $\text{TDC}_{\text{eff}}$ da grade a montante (ajustado pelo espaçamento local entre grades $g_{sp}$ em relação a $0.6604\text{ m} = 26\text{ in}$) é:
$$F_s = \begin{cases} 1.0 + 0.03\,G_M \left(\dfrac{\text{TDC}_{\text{eff}}}{0.019}\right)^{0.35} & \text{se } \text{TDC}_{\text{eff}} > 0 \\ 1.0 & \text{caso contrário} \end{cases}$$
Um multiplicador explícito opcional `f_chf_override > 0` na `SpacerGridSpec` sobrepõe $F_s$ diretamente para estudos paramétricos e otimização.

## 7. Propriedades Termofísicas (IAPWS-IF97)
Tabela 2D $(P, h)$ para propriedades de líquido ($\rho, T, \mu, k, c_p$) e curvas 1D de saturação em função de $P$ ($T_{sat}, h_f, h_g, \rho_f, \rho_g, \mu_f, \mu_g, \sigma$), consultadas em tempo $O(1)$ dentro dos kernels `@njit`, com cache binário `.npz` (`save_npz`/`load_npz`) para carregamento rápido.

## 8. Benchmark de Validação OECD/NEA PSBT (Fase I)
- **Exercício 1 (Subcanais Individuais S1–S4 — Volume I, Tabela 13):** $L = 1.555\text{ m}$, medição em $z = 1.400\text{ m}$ (para S1, casos de referência 1.2211, 1.2223 e 1.2237). No aparato experimental de subcanal único, as folgas junto ao duto isolante aumentam a área de escoamento e o perímetro molhado em relação à célula interna nominal de um feixe ($p^2 - \pi D^2/4 = 87.878\text{ mm}^2$), devendo-se utilizar os valores exatos da Tabela 13 (unidades SI, $D_h = 4A/P_w$):
  - **S1 (Central típico, 4×1/4 aquecido):** $A = 107.098 \times 10^{-6}\text{ m}^2$, $P_h = 29.845 \times 10^{-3}\text{ m}$, $P_w = 54.645 \times 10^{-3}\text{ m}$ ($D_h = 7.8395 \times 10^{-3}\text{ m}$).
  - **S2 (Central com tubo guia, 3×1/4 aquecido):** $A = 107.098 \times 10^{-6}\text{ m}^2$, $P_h = 22.384 \times 10^{-3}\text{ m}$, $P_w = 54.645 \times 10^{-3}\text{ m}$.
  - **S3 (Lateral, 2×1/4 aquecido):** $A = 68.464 \times 10^{-6}\text{ m}^2$, $P_h = 14.923 \times 10^{-3}\text{ m}$, $P_w = 44.923 \times 10^{-3}\text{ m}$.
  - **S4 (Canto, 1×1/4 aquecido):** $A = 42.592 \times 10^{-6}\text{ m}^2$, $P_h = 7.461 \times 10^{-3}\text{ m}$, $P_w = 33.161 \times 10^{-3}\text{ m}$.
- **Exercício 2 (Feixe 5×5 B5):** 25 varetas, 36 subcanais, 60 gaps, duto de $64.9\text{ mm}$, $L = 3.658\text{ m}$, distribuição radial Tipo A (3×3 internas = 100%, 16 periféricas = 85%), 17 grades espaçadoras (7 MV, 2 NMV, 8 simples) modeladas via `SpacerGridSpec` e medição nos 4 subcanais centrais em $z = 3.177\text{ m}$ (Run 5.1121, $\alpha_{exp} = 0.1791$).

### 8.2 Benchmarks de Perda de Carga e Movimento Secundário Pós-Grade — Santos (2012, UFMG/CDTN)
Referência bibliográfica: A. A. C. dos Santos, *"Investigação Numérica e Experimental do Escoamento de Água em Feixe de Varetas Representativo de Elementos Combustíveis Nucleares de Reatores do Tipo PWR"*, Tese de Doutorado, UFMG/CDTN, Belo Horizonte, Nov. 2012. Todos os dados experimentais, dimensões e referências estão armazenados em `src/pysubchannel/data/benchmarks_santos2012.yaml` e validados por `src/pysubchannel/benchmarks/santos2012.py`:
- **Propriedades da água a baixa pressão ($5^\circ\text{C} < T < 60^\circ\text{C}$, Eq. 3.16 e 3.18, p. 66, ajustadas da IAPWS-IF97):**
  $$\rho(T_C) = -4.20822\times 10^{-3}\,T_C^2 - 3.731448\times 10^{-2}\,T_C + 1000.52806\;[\text{kg/m}^3]$$
  $$\mu(T_C) = -4.88346\times 10^{-9}\,T_C^3 + 7.8748\times 10^{-7}\,T_C^2 - 5.10784\times 10^{-5}\,T_C + 1.748098\times 10^{-3}\;[\text{Pa}\cdot\text{s}]$$
- **Grade Aletada 1 — Karoutas et al. (1995) AS (Split-Vane sem corte, $25^\circ$, Seção 3.2.1 & 4.1):** feixe central periódico $2\times 2$ ($P = 12.70\text{ mm}$, $D = 9.53\text{ mm}$, $A_0 = 359.84\text{ mm}^2$, $D_h = 12.02\text{ mm}$), tiras $L = 40.0\text{ mm} \times t_s = 0.48\text{ mm}$ sem molas/apoios, 8 aletas ($10 \times 4.5\text{ mm}$, $25^\circ$), água a $26.67^\circ\text{C}$, $4.83\text{ bar}$, $U_0 = 6.79\text{ m/s}$ ($\text{Re} \approx 9.5\times 10^4$). Validação de $\Delta P_{\text{grade}}$ (trecho O–A = $102.7\text{ mm}$, ref. $19.81\text{ kPa} \pm 15\%$), $\Delta P_{\text{varetas}}$ (trecho A–G = $465.8\text{ mm}$, ref. $16.56\text{ kPa}$) e decaimento LDV de $SF(z/p)$ em 7 estações ($z/p \in [1.0, 37.68]$, $\lambda_{\text{vane}} = 15.09\,D_h$).
- **Grade Aletada 2 — Grade Protótipo Experimental CDTN ASC (Split-Vane com corte, Seção 3.1, 3.2.2 & 4.2):** feixe $5\times 5$ no Circuito Água-Ar (CAA/CDTN) em duto quadrado $H = 68.35\text{ mm}$ ($P = 12.32\text{ mm}$, $D = 9.20\text{ mm}$, $A_{\text{free}} = 3009.8\text{ mm}^2$, $D_h = 12.09\text{ mm}$, espaçamento entre grades $L_g = 523.0\text{ mm}$), água a $26.0^\circ\text{C}$, $3.72\text{ bar}$, $\dot{m} = 11.97\text{ kg/s}$, $U_0 = 3.96\text{ m/s}$ ($\text{Re} \approx 5.6\times 10^4$), com tiras, molas, apoios, soldas e aletas ASC com corte (grade protótipo independente da 16NGF). Validação de $\Delta P$ ao longo das tomadas 2–9 ($523\text{ mm}$, ref. Chun–Oh/In $148.92\text{ mbar}$, acordo experimental de $13.6\%$ dentro dos $15\%$ da correlação) e decaimento LDV de $SF(z/p)$ em 5 estações ($z = 15, 30, 90, 230, 450\text{ mm} \Rightarrow z/p \in [1.22, 36.53]$).

### 8.3 Dados de Referência de Elementos Combustíveis PWR Brasileiros (Angra 1 e Angra 2)
As dimensões nominais e materiais dos elementos combustíveis de **Angra 1** (**16STD** original e **16NGF** avançado, projeto conjunto INB/KNFC/Westinghouse implementado em Angra 1, Kori 2 e Krško — 121 elementos no núcleo) e de **Angra 2** (**KWU 16×16-20**) armazenados em `src/pysubchannel/data/assemblies.yaml`, `src/pysubchannel/data/materials.yaml` e nos presets `westinghouse_16x16.yaml`, `westinghouse_16x16_ngf.yaml` e `kwu_16x16.yaml` seguem estritamente **Boone et al. (2004)** e **Faria & Sadde (2011, INAC 2011, Tabela 1 e Tabela 8)**:

| Parâmetro (SI / Nominal) | **Angra 1 — 16STD (`A1STD`)** | **Angra 1 — 16NGF (`A1NGF`)** | **Angra 2 — KWU (`A2`)** |
|---|---|---|---|
| Arranjo / Varetas + Tubos Guias | 16×16 (235 + 21) | 16×16 (235 + 21) | 16×16 (236 + 20) |
| Passo entre varetas $P$ | $12.32\text{ mm}$ ($0.485\text{ in} = 12.319\text{ mm}$) | $12.32\text{ mm}$ ($0.485\text{ in} = 12.319\text{ mm}$) | $14.30\text{ mm}$ |
| Diâmetro externo da vareta $D_{\text{rod}}$ | $9.500\text{ mm}$ ($0.374\text{ in}$) | $9.144\text{ mm}$ ($0.360\text{ in}$) | $10.750\text{ mm}$ |
| Raio da pastilha $\text{UO}_2$ ($r_{\text{fuel}}$) | $4.096\text{ mm}$ | $3.922\text{ mm}$ | $4.555\text{ mm}$ |
| Altura da pastilha $\text{UO}_2$ | $9.8\text{ mm}$ | $9.4\text{ mm}$ | $11.0\text{ mm}$ |
| Raio interno do revestimento ($r_{ci}$) | $4.178\text{ mm}$ | $4.001\text{ mm}$ | $4.650\text{ mm}$ |
| Raio externo do revestimento ($r_{co}$) | $4.750\text{ mm}$ | $4.572\text{ mm}$ | $5.375\text{ mm}$ |
| Comprimento ativo ($H$) | $3.6576\text{ m}$ ($365.76\text{ cm}$) | $3.6576\text{ m}$ ($365.76\text{ cm}$) | $3.900\text{ m}$ |
| Densidade nominal $\text{UO}_2$ (`uo2_inb`) | $10\,550\text{ kg/m}^3$ ($10.55\text{ g/cm}^3$) | $10\,550\text{ kg/m}^3$ ($10.55\text{ g/cm}^3$) | $10\,550\text{ kg/m}^3$ ($10.55\text{ g/cm}^3$) |
| Liga de revestimento / tubos guias | Zircaloy-4 (`zircaloy_4`) | ZIRLO™ (`zirlo`, *tube-in-tube*) | Zircaloy-4 (`zircaloy_4`) |
| Grades estruturais / IFM | Inconel (Mid), sem IFM | ZIRLO™ (Mid + IFMs, ganho DNB $>20\%$), Inconel (Top/Bottom/P-Grid) | Zircaloy-4 / Inconel |
| Elementos no núcleo | 121 (Angra 1) | 121 (Angra 1) | 193 (Angra 2) |

> **Nota de dissociação (CDTN vs. 16NGF):** A seção de testes experimental $5\times 5$ de **Santos (2012, Seção 8.2)** (`santos_2012_cdtn_5x5` / `santos_2012_cdtn_asc`) utiliza uma **grade protótipo** aletada com corte (ASC) e varetas de $D = 9.20\text{ mm}$, sendo totalmente independente do elemento combustível comercial **Angra 1 16NGF** ($D = 9.144\text{ mm}$, $r_{co} = 4.572\text{ mm}$, $r_{ci} = 4.001\text{ mm}$, $r_{\text{fuel}} = 3.922\text{ mm}$, Boone et al., 2004; Faria & Sadde, 2011).

## 9. Critérios Obrigatórios de Verificação
1. **Conservação Global:** $|\sum_i \dot{m}_{i, N_z} - \sum_i \dot{m}_{i, 0}| / \dot{m}_{tot} < 10^{-12}$ e erro de balanço entálpico $< 10^{-11}$ (monofásico, bifásico, com grades/aletas nos modos `momentum` e `thermal`, e em núcleos multi-escala com bocais, bloqueios parciais/totais e modo `uniform_pressure`).
2. **Simetria Perfeita:** Em arranjo 2×2 ou núcleo simétrico com potência uniforme e sem aletas assimétricas, $\max |w'_g| < 10^{-12}$.
3. **Redução Monofásica, Sem Grades e Sem Bocais Exata:** Abaixo do ponto NVG, o solver bifásico reproduz o monofásico à precisão de máquina; com lista vazia de grades e $K_{\text{inlet}} = K_{\text{outlet}} = 0$, todos os multiplicadores reduzem identicamente a $0$ / $1$.

## 10. Núcleo Completo Multi-Escala, Bocais, Bloqueios e Aranha — RCCA (Onda 3)

### 10.1 Topologia Multi-Escala e Simetria de Núcleo (`360°` e `1/4`)
Um núcleo PWR aberto (*open-lattice*) é definido por uma grade bidimensional de posições de elementos $(a_y, a_x)$ com passo de elemento $P_{\text{assy}} \ge N_{\text{rods}} P_{\text{pin}}$ e folga inter-elementos $g_{\text{inter}} = P_{\text{assy}} - N_{\text{rods}} P_{\text{pin}}$. Sobre o mesmo contrato `SubchannelGeometry`, cada elemento ativo recebe um nível de fidelidade selecionável:
1. **`lumped_1ch` (1 canal/elemento):**
   $$A_{\text{assy}} = P_{\text{assy}}^2 - N_{\text{fuel}} \frac{\pi}{4} D_{\text{rod}}^2 - N_{\text{gt}} \frac{\pi}{4} D_{\text{gt}}^2, \qquad P_{h,\text{assy}} = N_{\text{fuel}} \pi D_{\text{rod}}, \qquad P_{w,\text{assy}} = P_{h,\text{assy}} + N_{\text{gt}} \pi D_{\text{gt}} + P_{\text{baffle}}$$
2. **`lumped_4ch` (4 quadrantes $2 \times 2$/elemento):** particiona exatamente área, perímetros, varetas combustíveis e tubos guias nos quatro quadrantes, preservando $\sum_{q=1}^4 A_q = A_{\text{assy}}$ e $\sum_{q=1}^4 P_{h,q} = P_{h,\text{assy}}$.
3. **`pin_by_pin` (pino-a-pino):** malha detalhada com todas as varetas e tubos guias do elemento, com duas opções configuráveis de interface entre elementos pino-a-pino adjacentes:
   - **`shared` (padrão CTF/SUBCHANFLOW):** os meios-canais de borda adjacentes e a folga $g_{\text{inter}}$ fundem-se em um único subcanal inter-elemento de largura $w_{\text{shared}} = 2 w_{\text{edge}} + g_{\text{inter}}$ (evitando gaps curtos mal-condicionados);
   - **`split` (verificação):** cada elemento preserva seus $(N_{\text{rods}} + 1)^2$ subcanais, conectados por gaps inter-elementos explícitos de largura $s_g$ igual ao comprimento da face compartilhada e distância $l_g = 2 w_{\text{edge}} + g_{\text{inter}}$.

No setor de simetria **`quarter` (`1/4` de núcleo)**, o domínio retém o quadrante superior direito em torno dos eixos centrais de simetria reflexiva ($P_{\text{wall}} = 0$, sem gaps cruzando os planos de simetria):
- Para elementos com $N_{\text{rods}}$ **ímpar** (ex.: Westinghouse $17 \times 17$, com $N_{\text{rods}} + 1 = 18$ par), os planos de simetria coincidem exatamente com faces entre subcanais (cortando a fila/coluna central de varetas ao meio, sem gerar meios-subcanais).
- Para elementos com $N_{\text{rods}}$ **par** (ex.: $16 \times 16$), a faixa central de subcanais sobre o eixo é recortada pela metade ($A \to A/2$, $P_w \to P_w/2$, $P_h \to P_h/2$, $q' \to q'/2$), preservando exatamente $D_h = 4A/P_w$.

### 10.2 Equivalência Hidráulica nos Gaps *Coarse* e na Interface *Zooming* (2-way)
Nos modos *lumped* e *zooming* monolítico 2-way (onde canais *coarse* conectam-se diretamente a canais *coarse* ou via interface 1-para-$N$ aos subcanais finos de borda do elemento quente), a física lateral mantém consistência dimensional entre escalas através dos multiplicadores SoA `gap_k_mult` ($\gamma_{K,g}$) e `gap_beta_mult` ($\gamma_{\beta,g}$):
- **Gap *fine–fine*:** $\gamma_{K,g} = 1.0$, $\gamma_{\beta,g} = 1.0$.
- **Gap *coarse–coarse*:** $s_g$ igual à soma das larguras livres de passagem na face compartilhada, $l_g$ igual à distância centroide-a-centroide, $\gamma_{K,g} = \max(1.0,\, l_g / P_{\text{pin}})$ (número equivalente de fileiras de varetas atravessadas) e $\gamma_{\beta,g} = \min(1.0,\, P_{\text{pin}} / l_g)$ (preservando a difusividade turbulenta física $\varepsilon_M = \beta_{\text{pin}} \bar{u} P_{\text{pin}}$).
- **Gap *fine–coarse* (interface *zooming*):** cada subcanal fino de borda conecta-se ao canal *coarse* adjacente com largura livre local $s_g$, distância real $l_g = \frac{1}{2} W_{\text{coarse}} + \frac{1}{2} w_{\text{fine}}$, $\gamma_{K,g} = \max(1.0,\, l_g / P_{\text{pin}})$ e $\gamma_{\beta,g} = \min(1.0,\, P_{\text{pin}} / l_g)$.

### 10.3 Bocais Inferior e Superior, Bloqueios Locais (Parciais/Totais) e Aranha (RCCA)
O PySubchannel modela explicitamente as perdas localizadas dos **bocais inferior ($z = 0$) e superior ($z = H$)**, **bloqueios locais parciais ou totais** por elemento ou por subcanal individual ($\varepsilon \in [0, 1]$) e o **efeito da posição da aranha do feixe de barras de controle (RCCA)** na saída do elemento combustível, pré-compilados nos arrays SoA `inlet_k_loss`, `outlet_k_loss` (`float64`) e `inlet_blocked`, `outlet_blocked` (`int8`):

1. **Perda de Carga de Bloqueio Local (Idelchik / Borda-Carnot, $\varepsilon = A_{\text{bloqueada}}/A_0 \in [0, 1)$):**
   $$K_{\text{block}}(\varepsilon) = \frac{\varepsilon\,(0.5 + \varepsilon)}{(1 - \varepsilon)^2}$$
   satisfazendo exatamente $K_{\text{block}}(0) = 0$ e crescendo monotonicamente com $\varepsilon \to 1^-$. Valores $\varepsilon \ge 1 - 10^{-6}$ sinalizam **bloqueio total** (`blocked = 1`).
2. **Bocal Inferior e Bloqueio de Entrada ($z = 0$):**
   $$K_{\text{inlet},i} = K_{\text{base,in},i} + K_{\text{orifice},i} + K_{\text{block}}(\varepsilon_{\text{in},i}), \qquad \Delta P_{\text{inlet},i} = K_{\text{inlet},i}\,\frac{\dot{m}_{0,i}\,|\dot{m}_{0,i}|}{2\,\rho_{0,i}\,A_i^2}$$
   - Se `inlet_blocked[i] == 1`: impõe exatamente $\dot{m}_{0,i} = 0$ no plano de entrada ($n = 0$); a jusante ($n \ge 0$), o subcanal bloqueado é reabastecido fisicamente por fluxo cruzado lateral $w'_g$ vindo dos vizinhos desbloqueados, preservando conservação exata de massa e energia.
3. **Bocal Superior, Bloqueio de Saída e Posição da Aranha — RCCA ($z = H$):**
   Para cada elemento $a$ com inserção fracionária da aranha $\text{ins}_a \in [0, 1]$ (`0.0` = ARO totalmente retirada; `1.0` = ARI totalmente inserida / assentada no bocal superior) e constante de decaimento de proximidade $\lambda_{\text{spider}} > 0$ (padrão $0.20$):
   $$f_{\text{spider}}(\text{ins}_a) = \begin{cases} 0 & \text{se } \text{ins}_a \le 0 \\ \dfrac{\exp\!\left(-(1 - \text{ins}_a)/\lambda_{\text{spider}}\right) - \exp(-1/\lambda_{\text{spider}})}{1 - \exp(-1/\lambda_{\text{spider}})} & \text{se } 0 < \text{ins}_a < 1 \\ 1 & \text{se } \text{ins}_a \ge 1 \end{cases}$$
   garantindo $f_{\text{spider}}(0) = 0$, $f_{\text{spider}}(1) = 1$ e decaimento exponencial suave ao retirar a aranha do bocal superior. Com bloqueio efetivo combinado $\varepsilon_{\text{out,eff},i} = \min\!\big(1.0,\;\varepsilon_{\text{out},i} + f_{\text{spider}}(\text{ins}_{a(i)})\,w_{\text{spider},i}\,\varepsilon_{\text{spider,seated}}\big)$:
   $$K_{\text{outlet},i} = K_{\text{base,out},i} + K_{\text{block}}(\varepsilon_{\text{out,eff},i}) + f_{\text{spider}}(\text{ins}_{a(i)})\,w_{\text{spider},i}\,K_{\text{spider,seated}}$$
   onde $w_{\text{spider},i} \ge 0$ é o fator de localização espacial da aranha (`guide_tube_channels` concentra a obstrução nos subcanais adjacentes aos tubos guias/cubo central no modo pino-a-pino; `uniform` distribui sobre todo o elemento).
   - No volume axial de topo ($n = N_z - 1$), a perda do bocal superior atua exclusivamente sobre a vazão de saída $\dot{m}_{N_z,i}$:
     $$F_{\text{outlet},i} = \left(\frac{\phi^2_{\text{out},i}\,K_{\text{outlet},i}\,|\dot{m}_{N_z,i}|}{2\,\rho_{N_z,i}\,A_i}\right)\dot{m}_{N_z,i}, \qquad \phi^2_{\text{out},i} = 1 + x_{N_z,i}\left(\frac{\rho_f}{\rho_g} - 1\right)$$
     entrando apenas na diagonal do preditor de momento axial (sem acoplamento espúrio a $\dot{m}_{N_z-1,i}$).
   - Se `outlet_blocked[i] == 1` (bloqueio total na saída): impõe exatamente $\dot{m}_{N_z,i} = 0$ e $d_{\text{ax}}[N_z - 1, i] = 0$ na matriz SPD de correção de pressão $P'$, elevando a pressão a montante e forçando 100% da vazão a desviar lateralmente pelos gaps para subcanais abertos antes da saída.

### 10.4 Pleno Inferior de Pressão Uniforme (`inlet_bc_mode="uniform_pressure"`) e Canal de *Bypass*
Além do modo clássico `inlet_bc_mode="mass_flow"` (vazão prescrita em $n = 0$), o solver suporta o modo **`uniform_pressure`** com vazão total prescrita $\dot{m}_{\text{tot}} = \sum_i \dot{m}_{0,i}$ e equalização da pressão de pleno inferior sobre todos os canais de entrada abertos (`inlet_blocked[i] == 0`):
$$P_{\text{plenum,in},i} = P_{0,i} + K_{\text{inlet},i}\,\frac{\dot{m}_{0,i}\,|\dot{m}_{0,i}|}{2\,\rho_{0,i}\,A_i^2} = P_{\text{plenum,in}}$$
A redistribuição iterativa da vazão de entrada conserva $\sum_i \dot{m}_{0,i} = \dot{m}_{\text{tot}}$ exatamente a cada iteração externa SIMPLE, determinando automaticamente a partição de vazão entre elementos quentes, frios, elementos com bloqueios/aranha inserida e o **canal de *bypass*** paralelo (conectado apenas pelos plenos de entrada e saída, com $P_h = 0$ ou fração opcional de aquecimento gama e $K_{\text{grid}} = 0$). A queda de pressão total do núcleo (pleno inferior → pleno superior) é:
$$\Delta P_{\text{core,plenum},i} = \left(P_{0,i} + \Delta P_{\text{inlet},i}\right) - P_{N_z,i}$$
reduzindo-se identicamente a $P_{0,i} - P_{N_z,i}$ quando $K_{\text{inlet},i} = 0$.

### 10.5 Solver Linear Escalável de 2 Níveis e Paralelismo (`prange`)
Para sistemas de $10^5\text{–}10^6+$ incógnitas, o sistema SPD de correção de pressão $P'$ é resolvido por **PCG matrix-free paralelo (`prange`)** com pré-condicionador simétrico de **2 níveis**:
1. **Suavizador fino (`Line-TDMA` axial):** resolve exatamente o sistema tridiagonal em $z$ de cada subcanal $i$ em paralelo (`prange(n_ch)`), eliminando a rigidez axial.
2. **Correção de espaço grosso (agregação por `coarse_group`):** projeta o resíduo no espaço agregado por elemento/bloco ($A_c = R A P$), resolve $A_c e_c = R r$ e prolonga $P e_c$, eliminando modos globais de pressão inter-elementos e saltos de escala no *zooming*.
3. **AMG opcional (`pyamg`):** selecionável via `SolverConfig.linear_solver = "pcg_pyamg"` (dependência opcional MIT).
4. **Energia paralela por multicoloração:** varredura Gauss-Seidel implícita plano-a-plano paralela sobre classes de cor independentes do grafo lateral, preservando exatamente a matriz M e a conservação global de energia ($< 10^{-11}$).

### 10.6 Núcleos Heterogêneos, Elementos Distintos e Combustível Anômalo (`v0.3.2`)
O construtor multi-escala (`ReactorCoreBuilder`) suporta opcionalmente um **catálogo de tipos distintos de elementos combustíveis** (`CoreAssemblyTypeSpec`, distribuídos no mapa 2D do núcleo via `assembly_type_map`) compartilhando a mesma grade estrutural do vaso (mesmo passo entre elementos $P_{\text{assy}}$ e mesma altura ativa $H$). Todos os parâmetros são expressos exclusivamente em unidades SI (`float64`) e pré-compilados no contrato SoA padrão `SubchannelGeometry` / `RodTopology`, preservando exatamente a conservação global de massa ($< 10^{-12}$), energia ($< 10^{-11}$) e a regressão zero em núcleos homogêneos:

1. **Geometria Distinta por Tipo de Elemento (Núcleos Mistos / LTAs):**
   Cada tipo de elemento $t$ pode definir seu próprio `PWRAssembly` ($N_{\text{rods},t}$, $P_{\text{pin},t}$, $D_{\text{rod},t}$, $D_{\text{gt},t}$ e mapa de tubos guias), sujeito à restrição geométrica $N_{\text{rods},t}\,P_{\text{pin},t} \le P_{\text{assy}}$ e $H_t = H$, com largura de canal de borda local $w_{\text{edge},t} = \frac{1}{2} P_{\text{pin},t} + \frac{1}{2}(P_{\text{assy}} - N_{\text{rods},t} P_{\text{pin},t})$.
   - Na fronteira **`shared`** entre dois elementos `pin_by_pin` adjacentes com a mesma partição de borda, o subcanal compartilhado $i$ acumula exatamente área, perímetros e a **fração de pertencimento ponderada por área** $f_{i,t} = A_{i,t} / A_i$ ($\sum_t f_{i,t} = 1$).
   - Entre elementos de redes incompatíveis ($N_{\text{rods},t_1} \neq N_{\text{rods},t_2}$ ou $P_{\text{pin},t_1} \neq P_{\text{pin},t_2}$), as faces não coincidentes permanecem conectadas por gaps laterais 1-para-$N$ exatos via varredura de interseção de faces.

2. **Dilatação Local (*Swelling* / *Ballooning*) e Envergamento Lateral (*Bowing*) de Varetas:**
   Para estudo de combustíveis anômalos, cada tipo de elemento admite sobrescritas locais por pino $(r_y, r_x)$:
   - **Dilatação / *swelling*:** raio local $R_p = \frac{1}{2} D_{p} > 0$ substituindo o diâmetro nominal do pino $(r_y, r_x)$.
   - **Envergamento lateral (*bowing*):** deslocamento do centro do pino $(\Delta x_p, \Delta y_p)$ [m] a partir da posição nominal $(x_{p,0}, y_{p,0})$, levando-o a $(x_p, y_p) = (x_{p,0} + \Delta x_p,\, y_{p,0} + \Delta y_p)$.
   - **Interseção Analítica Exata Círculo–Retângulo:** para cada subcanal retangular $B_k = [x_{0,k}, x_{1,k}] \times [y_{0,k}, y_{1,k}]$ vizinho, a área obstruída $A_{\cap}(p, B_k)$ e o comprimento de arco contido $L_{\cap}(p, B_k)$ são integrados analiticamente em forma fechada (antiderivada exata de $\sqrt{R_p^2 - x^2}$ e particionamento angular exato), garantindo à precisão de máquina ($< 10^{-15}$):
     $$\sum_k A_{\cap}(p, B_k) = \pi R_p^2, \qquad \sum_k L_{\cap}(p, B_k) = 2\pi R_p$$
     Logo, o *bowing* puro conserva exatamente a área total de escoamento e o perímetro total do elemento, transferindo área de um subcanal comprimido para o subcanal oposto dilatado. O peso de repartição de potência vareta $\to$ subcanal $k$ acompanha exatamente a fração angular $w_{p \to k} = L_{\cap}(p, B_k) / (2\pi R_p)$ ($\sum_k w_{p \to k} = 1$).
   - **Largura de Gap Exata Sob *Bowing* e Diâmetros Heterogêneos:** para qualquer par de pinos adjacentes $(a, b)$ delimitando um gap fino, a folga livre é a distância euclidiana mínima entre superfícies:
     $$s_g = \sqrt{(x_b - x_a)^2 + (y_b - y_a)^2} - (R_a + R_b) > s_{\min}$$
     com guarda geométrica estrita proibindo contato/interpenetração não física entre pinos ($s_g \le 10^{-5}\text{ m}$) ou com a fronteira do elemento.

3. **Grades Espaçadoras e Bloqueios Axiais Localizados Distintos por Elemento:**
   Cada tipo de elemento $t$ pode possuir seu próprio conjunto de grades espaçadoras $\mathcal{G}_t$ (elevações, alturas, modelos `direct`/`rehme`/`detailed_geometric`, perdas $K$, aletas, TDC) e bloqueios axiais localizados (`LocalAxialBlockageSpec` em $[z_c - L_b/2,\, z_c + L_b/2]$ sobre todo o elemento ou subcanais específicos $(i_y, i_x)$, usando $K_{\text{block}}(\varepsilon)$ de Idelchik/Borda-Carnot):
   - A malha axial compartilhada `z_nodes` do núcleo alinha-se à **união** das faces de todas as grades e bloqueios axiais de todos os tipos ativos (fundindo faces separadas por menos de $\delta_{\text{snap}} = 2\text{ mm}$ para evitar células degeneradas).
   - Quando uma grade ou bloqueio $g$ do tipo $t$ ocupa $m \ge 1$ volumes axiais contíguos $n \in [n_1, n_2]$ com espessura total $L_g = \sum_{n=n_1}^{n_2} \Delta z_n$, sua perda localizada é distribuída conservativamente na proporção $\Delta z_n / L_g$:
     $$K_{n,i}^{(t)} \mathrel{+}= K_{g,i}\,\frac{\Delta z_n}{L_g}, \qquad \sum_{n=n_1}^{n_2} K_{n,i}^{(t)} = K_{g,i}$$
   - Nos canais internos de um elemento do tipo $t$, $f_{i,t} = 1$ (efeito 100% exclusivo das grades/bloqueios do tipo $t$); em canais compartilhados na interface entre tipos distintos, $K_{n,i}$, $\varepsilon^2_{n,i}$, $M_{\text{HTC},n,i}$ e $\text{TDC}_{n,i}$ combinam-se de forma convexa pelos pesos de área $f_{i,t}$.

4. **Bocais Inferior/Superior e Condução Radial 1D Distintos por Tipo:**
   - Cada tipo $t$ pode sobrescrever as perdas e bloqueios base de entrada ($K_{\text{in,base},t}, \varepsilon_{\text{in,base},t}$) e saída ($K_{\text{out,base},t}, \varepsilon_{\text{out,base},t}$) — combinadas por $f_{i,t}$ em canais compartilhados e somadas a quaisquer *orificing*, bloqueios pontuais ou aranha RCCA.
   - Cada tipo $t$ pode fornecer seu próprio `FuelRodSpec` ($r_{\text{fuel},t}, r_{\text{ci},t}, r_{\text{co},t}, h_{\text{gap},t}$), compilado em arrays SoA contíguos por vareta (`float64`, tamanho $N_{\text{rods,tot}}$) para o kernel `@njit(cache=True)` `solve_core_fuel_rods`, preservando exatamente o fluxo térmico de superfície $q'' = q' / (2\pi r_{\text{co},r})$ em varetas de diferentes diâmetros ou com *gap* degradado.

---

## 11. Formulação Transiente Implícita, Cinética Pontual 0D e Calor de Decaimento (Onda 4, `v0.4.0`)

Esta seção especifica as equações governantes do solver transiente pré-CHF (`dt > 0`) introduzido na versão **`v0.4.0`**. Todas as grandezas utilizam exclusivamente unidades SI (`m`, `kg`, `s`, `K`, `Pa`, `W`, `J`) e precisão `float64`.

### 11.1 Equações de Conservação no Fluido (Backward Euler Implícito)

Sobre o volume de controle axial $n \in \{0, \dots, N_z-1\}$ do subcanal $i$, de volume $V_{n,i} = A_i \Delta z_n$, adotando o mesmo alinhamento da malha deslocada da Seção 3 ($\rho_{i,n+1}, h_{i,n+1}, P_{i,n}$), a discretização temporal **Backward Euler** do passo $t^k \to t^{k+1} = t^k + \Delta t$ é:

- **Conservação de Massa:**
  $$V_{n,i}\frac{\rho_{i,n+1}^{k+1} - \rho_{i,n+1}^{k}}{\Delta t} + \dot{m}_{i,n+1}^{k+1} - \dot{m}_{i,n}^{k+1} + \Delta z_n \sum_{g \in \mathcal{G}(i)} S_{i,g} w'^{k+1}_{g,n+1} = 0$$

- **Conservação de Energia (forma de continuidade subtraída / Patankar-CTF):**
  $$V_{n,i}\frac{\rho_{i,n+1}^{k+1} h_{i,n+1}^{k+1} - \rho_{i,n+1}^{k} h_{i,n+1}^{k}}{\Delta t} - V_{n,i}\frac{P_{i,n}^{k+1} - P_{i,n}^{k}}{\Delta t} + \dot{m}_{i,n+1}^{k+1} h_{i,n+1}^{k+1} - \dot{m}_{i,n}^{k+1} h_{i,n}^{k+1} + \Delta z_n \sum_{g \in \mathcal{G}(i)} S_{i,g}\left(w'^{k+1}_{g,n+1} h^{*,k+1}_{g,n+1} + q'^{T,k+1}_{g,n+1}\right) = q'_{\text{wall},i,n}\,\Delta z_n$$
  onde $q'_{\text{wall},i,n}$ [$\text{W/m}$] é o fluxo térmico linear efetivamente transferido da superfície das varetas ao refrigerante (somado a eventual aquecimento gama direto $q'_{\gamma,i,n}$). Para preservar a propriedade de matriz M e impedir que resíduos intermediários de continuidade ($R_{\text{mass}} h_{i,n+1}$) sejam amplificados durante iterações externas SIMPLE com compressibilidade estabilizada (especialmente em $\Delta t$ pequeno), subtrai-se $h_{i,n+1}^{k+1}$ vezes a equação discreta de continuidade no kernel Gauss-Seidel implícito, resultando na diagonal estritamente não negativa:
  $$D_{n,i} = \max\!\left(\dot{m}_{i,n}^{k+1}, 0\right) + \frac{V_{n,i}\rho_{i,n+1}^k}{\Delta t} + \Delta z_n \sum_{g \in \mathcal{G}(i)} \left(w'^{T,\text{eff}}_{g,n+1} + \max\!\left(-S_{i,g} w'^{k+1}_{g,n+1}, 0\right)\right)$$
  Na convergência ($\varepsilon_{\text{massa}} < 10^{-12}$), essa forma é algebricamente idêntica à equação conservativa à precisão de máquina ($\varepsilon_{\text{energia}} < 10^{-11}$).

- **Conservação de Momento Axial:** acrescenta-se ao lado esquerdo da Eq. 3.3 o termo inercial temporal:
  $$\Delta z_n \frac{\dot{m}_{i,n+1}^{k+1} - \dot{m}_{i,n+1}^{k}}{\Delta t} \quad [\text{N}]$$
  correspondendo a $a_m \mathrel{+}= \Delta z_n / \Delta t$ e $\text{RHS}_m \mathrel{+}= (\Delta z_n / \Delta t)\dot{m}_{i,n+1}^{k}$.

- **Conservação de Momento Lateral (Gap $g$):** acrescenta-se ao lado esquerdo da Eq. 3.4 o termo inercial temporal:
  $$\frac{w'^{k+1}_{g,n+1} - w'^{k}_{g,n+1}}{\Delta t} \quad [\text{Pa}]$$
  correspondendo a $a_w \mathrel{+}= 1 / \Delta t$ e $\text{RHS}_w \mathrel{+}= w'^{k}_{g,n+1} / \Delta t$.

- **Estabilização por Compressibilidade em $P'$:** nas iterações externas do esquema SIMPLE transiente (especialmente em despressurizações bifásicas e $\Delta t$ pequeno), adiciona-se à diagonal da matriz SPD de correção de pressão $P'$ o termo:
  $$d_{\text{comp},n,i} = V_{n,i}\,\frac{\max(\partial\rho/\partial P,\,0)}{\Delta t}$$
  Em regime de ebulição sub-resfriada ($\alpha > 10^{-6}$ com $h < h_f$), adota-se o *fallback* seguro $\partial\rho/\partial P = \max\!\left((\partial\rho/\partial P)_{\text{líq}},\,(\partial\rho/\partial P)_{2\phi}\right)$, evitando zerar $d_{\text{comp},n,i}$. O polimento final ocorre em dois estágios: primeiro aperta-se a tolerância linear PCG para $10^{-12}$ e, somente quando os resíduos de pressão, entalpia e densidade já estão abaixo de $10^{-8}$, zera-se $d_{\text{comp},n,i}$ para assegurar conservação discreta exata de massa ($\varepsilon_{\text{massa}} < 10^{-12}$). A sub-relaxação de densidade bifásica permanece contínua (sem descontinuidade em limiares de resíduo), e guardas explícitos de finitude e singularidade abortam imediatamente iterações divergentes sem propagar `NaN`/`Inf` ao solver linear.

### 11.2 Condução Radial 1D Transiente e Tubo Aquecedor (PSBT)

Para cada fatia axial $n$ de cada vareta $r$, a equação radial cilíndrica transiente é:
$$\rho_m \frac{\partial u_m(T)}{\partial t} = \frac{1}{r}\frac{\partial}{\partial r}\left(r\,k_m(T)\frac{\partial T}{\partial r}\right) + q'''(r, z_n, t)$$
onde $u_m(T) = \int_0^T c_{p,m}(s)\,ds$ [$\text{J/kg}$] é a entalpia específica exata do sólido (avaliada analiticamente para leis `constant`, `polynomial` e `tabulated` de `materials.yaml`). No esquema Backward Euler, define-se o calor específico efetivo de passo:
$$c_{p,\text{eff}}(T^{k+1}, T^{k}) = \frac{u_m(T^{k+1}) - u_m(T^{k})}{T^{k+1} - T^{k}}$$
garantindo conservação discreta exata de energia sólida mesmo sob $c_p(T)$ variável.

Dois perfis geométricos são suportados sobre um **único sistema TDMA radial acoplado**:
1. **Vareta PWR (`pwr_pellet`):** pastilha ($r \in [0, r_f]$) com geração uniforme $q''' = q'_{\text{gen}}/(\pi r_f^2)$, *gap* de gás acoplado via condutância equivalente $G_{\text{gap}}$ e revestimento ($r \in [r_{\text{ci}}, r_{\text{co}}]$) sem geração interna.
2. **Tubo aquecedor oco ou isolado (`heater_tube`):** usado em seções de teste elétricas (como OECD/NEA PSBT em Inconel 600), com geração Joule na parede metálica $q''' = q'_{\text{gen}}/[\pi(r_{\text{co}}^2 - r_{\text{ci},n}^2)]$, raio interno opcionalmente variável axialmente $r_{\text{ci},n}$ (perfil cossenoidal) e núcleo isolante interno opcional (`boron_nitride` / `alumina`, $q''' = 0$).

A condição de contorno externa em $r = r_{\text{co}}$ é do tipo Robin não-linear linearizada por Newton/Picard:
$$q''_{\text{wall}}(T_{\text{co}}) = \max\!\left[h_{\text{DB}}(T_{\text{co}} - T_{\text{bulk}}),\; C_{\text{Thom}}(P)\,(T_{\text{co}} - T_{\text{sat}})^2\right], \qquad C_{\text{Thom}}(P) = \frac{10^6}{\left[22.65\,e^{-P / 8.7\times 10^6}\right]^2}$$
com derivada exata $\partial q''_{\text{wall}}/\partial T_{\text{co}}$ eliminando $T_{\text{co}}$ diretamente na última linha do TDMA (com gancho `mode` reservado para a curva pós-CHF em `v0.6.0`).

### 11.3 Acoplamento Picard *Tight* e Conservação Global Combinada

Em cada passo $\Delta t$, `SubchannelSession` executa iteração implícita de Picard entre cinética/decaimento $\leftrightarrow$ condução radial das varetas $\leftrightarrow$ solver SIMPLE do fluido até convergência simultânea de $\max |\Delta T_{\text{clad}}|$, erro relativo de $q'_{\text{wall}}$ e $|\Delta n_{\text{rel}}|$:
- A potência gerada $q'_{\text{gen}}$ permanece em `fuel_state.linear_power`, enquanto o fluxo efetivo na superfície da parede $q'_{\text{wall}}$ (somado a eventual $q'_\gamma$) alimenta `state.linear_power`, a energia do fluido e o cálculo de **DNBR**.
- Os invariantes obrigatórios de conservação transiente são:
  $$\varepsilon_{\text{massa}} = \frac{\left|\frac{M^{k+1}-M^k}{\Delta t} + \sum_i \dot{m}_{i,N_z}^{k+1} - \sum_i \dot{m}_{i,0}^{k+1}\right|}{\max\!\left(\sum_i \dot{m}_{i,0}^{k+1}, 10^{-30}\right)} < 10^{-12}$$
  $$\varepsilon_{\text{energia}} = \frac{\left|\frac{U_{\text{fluido}}^{k+1}-U_{\text{fluido}}^k}{\Delta t} + \frac{U_{\text{varetas}}^{k+1}-U_{\text{varetas}}^k}{\Delta t} + E_{\text{out}} - E_{\text{in}} - \sum_{n,i} V_{n,i}\frac{P_{i,n}^{k+1}-P_{i,n}^k}{\Delta t} - Q_{\text{gen}}\right|}{\max(|Q_{\text{gen}}|, |E_{\text{in}}|, 10^{-30})} < 10^{-11}$$

### 11.4 Cinética Pontual 0D (6 Grupos) e Calor de Decaimento Dinâmico

Todos os parâmetros nucleares residem exclusivamente em `src/pysubchannel/data/kinetics.yaml`:
- **Cinética Pontual 0D (PKE):**
  $$\frac{dn_{\text{rel}}}{dt} = \frac{\rho(t) - \beta}{\Lambda} n_{\text{rel}}(t) + \sum_{g=1}^{G} \lambda_g C_g(t), \qquad \frac{dC_g}{dt} = \frac{\beta_g}{\Lambda} n_{\text{rel}}(t) - \lambda_g C_g(t)$$
  $$\rho(t) = \rho_{\text{ext}}(t) + \alpha_D (T_D - T_{D,\text{ref}}) + \alpha_M (T_M - T_{M,\text{ref}}) + \alpha_\rho (\rho_{\text{cool}} - \rho_{\text{cool,ref}})$$
  Integrado em Backward Euler com eliminação escalar exata de $C_g^{k+1}$ ($O(G)$ por subpasso) e sub-stepping interno adaptativo mantendo $|(\rho - \beta) h / \Lambda| \le 0.25$ para estabilidade e positividade mesmo em excursões pronto-críticas ($\rho > \beta$). Guardas estritos exigem denominador positivo (`denom > 1e-12`) e amplitude finita ($0 \le n_{\text{rel}} \le 10^{12}$) em cada subpasso, abortando explicitamente com erro claro em caso de reatividade excessiva ou passo $\Delta t$ incompatível (evitando *overflow* para `inf` ou inversão espúria de sinal).

- **Calor de Decaimento Dinâmico (ANSI/ANS-5.1-1979 / ANS-73 + Actinídeos $^{239}\text{U}\to{}^{239}\text{Np}$):**
  $$\frac{dD_j}{dt} = \frac{\alpha_j}{Q_{\text{fiss}}} P_{\text{imm}}(t) - \lambda_j D_j(t)$$
  Integrado analiticamente via função exponencial exata $1 - e^{-\lambda_j \Delta t} = -\text{expm1}(-\lambda_j \Delta t)$ para cada grupo $j$ (garantindo positividade e precisão independente de $\Delta t$). A cadeia de captura de $^{238}\text{U}$ ($^{239}\text{U} \to {}^{239}\text{Np}$) é integrada pela solução analítica exata de Bateman em 2 estágios (em potência térmica $A_U, A_{Np}$ [$\text{W}$]), com constante de decaimento e energia recuperável de `kinetics.yaml`.
  - **Normalização em $t = 0$:** a potência nominal total informada em `operating` satisfaz $P_0 = P_{\text{imm},0} + P_{\text{decay},0}$ em equilíbrio para o tempo de operação prévio $T_{\text{op}}$ (`operating_time_s`, padrão $3.1536\times 10^7\text{ s}$ = 1 ano), com $P_{\text{decay},0} = F_s \sum_j D_{j,0} + F_s(A_{U,0} + A_{Np,0})$.

### 11.5 Envelope de Validade (`v0.4.0`)

A versão `v0.4.0` cobre regime **pré-CHF** ($h \le h_g(P)$) e **escoamento axial ascendente** ($\dot{m} \ge 0$). Tentativas de entrada persistente em vapor superaquecido ou reversão axial emitem erro explícito; a curva pós-CHF com *rewet*, `FluidTable2D` `v2` e reversão axial estão planejadas para `v0.6.0` (após os adaptadores multifísicos de `v0.5.0`).

---

## 12. Acoplamento Multifísico, Mapeamento Conservativo, Incerteza de Discretização e Deformação Geométrica Axial (Onda 5, `v0.5.0`)

Esta seção especifica as equações governantes e contratos de fronteira da camada de acoplamento multifísico (**Anel 3 — `src/pysubchannel/coupling/`**) e das extensões mínimas nos Anéis 0A–2 introduzidas na versão **`v0.5.0`**. Todas as grandezas internas utilizam exclusivamente unidades SI (`m`, `kg`, `s`, `K`, `Pa`, `W`, `J`) e precisão `float64`.

### 12.1 Mapeamento Espacial Conservativo (`MeshMapper`)

Dadas malhas de origem $s$ e destino $d$ (tipicamente neutrônica Monte Carlo, CFD 3D de plenos ou termo-mecânica de varetas $\leftrightarrow$ subcanais/varetas do PySubchannel), definem-se duas matrizes esparsas CSR (`scipy.sparse.csr_matrix`):

- **Sobreposição Axial 1D:** para intervalos $[z_{\text{src},s}, z_{\text{src},s+1}]$ (largura $\Delta z_{\text{src},s}$) e $[z_{\text{dst},d}, z_{\text{dst},d+1}]$:
  $$L_{d,s} = \max\!\left(0,\; \min(z_{\text{dst},d+1}, z_{\text{src},s+1}) - \max(z_{\text{dst},d}, z_{\text{src},s})\right)$$
  $$W^{\text{cons}}_{d,s} = \frac{L_{d,s}}{\Delta z_{\text{src},s}}, \qquad W^{\text{avg}}_{d,s} = \frac{L_{d,s}}{\sum_{s'} L_{d,s'}}$$
  A matriz $W^{\text{cons}}$ projeta grandezas **extensivas** ($P_{\text{dst}} = W^{\text{cons}} P_{\text{src}}$ [$\text{W}$] ou $\dot{m}_{\text{dst}} = W^{\text{cons}} \dot{m}_{\text{src}}$ [$\text{kg/s}$]), garantindo conservação integral à precisão de máquina ($\varepsilon_{\text{map}} = |\sum P_{\text{dst}} - \sum P_{\text{src}}| / \max(|\sum P_{\text{src}}|, 10^{-30}) < 10^{-12}$ quando os suportes coincidem). A matriz $W^{\text{avg}}$ projeta grandezas **intensivas** ($T, \rho, P, \text{HTC}$), preservando constantes ($W^{\text{avg}} \mathbf{1} = \mathbf{1}$) e monotonicidade.

- **Sobreposição Retangular 2D (Caixa–Caixa) e 3D Cartesiana (`RegularMesh`):** a área de interseção exata $A_{d,s} = \Delta x_{d,s}\,\Delta y_{d,s}$ em CSR combina-se ao mapeamento axial via produto de Kronecker esparso ($W = W_{\text{ax}} \otimes W_{\text{xy}}$), escalável para núcleos completos ($> 10^4$ subcanais).

- **Modo *Fine-Mesh* 1:1 e Malhas Não-Estruturadas (Vieira et al., 2020):** quando a malha neutrônica coincide célula-a-célula com a malha termo-hidráulica (`MeshMapper.identity_1to1`), ambas as matrizes reduzem-se à identidade $I$, eliminando completamente o erro espacial de interpolação. Para malhas não-estruturadas (*UnstructuredMesh* OpenMC / Serpent 2 IFC), o mapeamento célula-a-célula preserva exatamente volume/potência total por renormalização conservativa de colunas.

- **Conservação Simultânea de Massa e Fluxo de Entalpia (Interface CFD):** nas fronteiras de pleno (OpenFOAM $\to$ PySubchannel), mapeiam-se extensivamente a vazão mássica $\dot{m}$ e o fluxo de entalpia $E = \dot{m} h$:
  $$\dot{m}_{\text{dst}} = W^{\text{cons}} \dot{m}_{\text{src}}, \qquad E_{\text{dst}} = W^{\text{cons}} (\dot{m}_{\text{src}} h_{\text{src}}), \qquad h_{\text{dst}} = \frac{E_{\text{dst}}}{\max(\dot{m}_{\text{dst}}, 10^{-30})}$$
  preservando simultaneamente $\sum \dot{m}$ e $\sum \dot{m} h$ com erro relativo $< 10^{-12}$.

### 12.2 Deformação Geométrica Axial 2D (Acoplamento Termo-Mecânico)

A partir da perturbação axial de raio externo do revestimento $\Delta R_{n,r}$ [$\text{m}$] de cada vareta $r$ em cada volume axial $n$ ($R_{n,r} = R_{0,r} + \Delta R_{n,r} > 0$), calculada **sempre** em relação à geometria nominal não deformada (`_base_geom`, evitando acúmulo entre sub-iterações):
$$A_{n,i} = A_{0,i} - \sum_{r \in \mathcal{R}(i)} w_{r \to i}\,\pi\left(R_{n,r}^2 - R_{0,r}^2\right)$$
$$P_{w,n,i} = P_{w,0,i} + \sum_{r \in \mathcal{R}(i)} w_{r \to i}\,2\pi\,\Delta R_{n,r}, \qquad P_{h,n,i} = P_{h,0,i} + \sum_{r \in \mathcal{R}_{\text{fuel}}(i)} w_{r \to i}\,2\pi\,\Delta R_{n,r}$$
$$D_{h,n,i} = \frac{4 A_{n,i}}{P_{w,n,i}}, \qquad s_{n,g} = s_{0,g} - \Delta R_{n,a(g)} - \Delta R_{n,b(g)}$$
conservando exatamente a soma área sólida + área fluida à precisão de máquina ($< 10^{-15}$), com guardas estritos $A_{n,i} \ge A_{\min}$ e $s_{n,g} \ge s_{\min}$.

No solver dedicado `backends/numba_cpu_deformed.py` (mantendo os kernels 1D em `backends/numba_cpu.py` **100% intocados** para regressão zero absoluta), o momento axial de área variável utiliza:
- Fluxo de momento de entrada com área a montante $A_{\text{in}} = A_{n-1,i}$ (para $n > 0$; $A_{0,i}$ em $n=0$): $\dot{m}_{n,i}|\dot{m}_{n,i}| / (\rho_{n,i} A_{\text{in}})$;
- Força de pressão com área média na face/célula $\bar{A}_{n,i} = \frac{1}{2}(A_{\text{in}} + A_{n,i})$: $\bar{A}_{n,i}(P_{n,i} - P_{n+1,i})$ (recuperação de pressão de Bernoulli de 2ª ordem em contrações/expansões, e identidade IEEE-754 exata $\frac{1}{2}(x+x)=x$ quando uniforme);
- Volume de controle transiente $V_{n,i} = A_{n,i}\,\Delta z_n$.

### 12.3 Pressão de Saída Vetorial (`pressure_out`)

A condição de contorno de saída aceita pressão escalar uniforme ou vetor por subcanal $P_{N_z, i} = P_{\text{out}, i} > 0$ [$\text{Pa}$] (shape `(n_ch,)`), permitindo acoplamento direto com campos heterogêneos de pressão do pleno superior CFD (OpenFOAM).

### 12.4 Relaxação de Acoplamento e Convergência Estocástica

Para mitigar oscilações numéricas ou ruído estatístico Monte Carlo na iteração externa $x^{(k)} = (1 - \omega_k) x^{(k-1)} + \omega_k \tilde{x}^{(k)}$, suportam-se três esquemas em `coupling/relaxation.py`:
1. **Picard constante:** $\omega_k = \omega \in (0, 1]$.
2. **Robbins-Monro (amortecimento estocástico):** $\omega_k = \text{clip}\!\left(\frac{1}{k - 1 + k_0},\; \omega_{\min},\; \omega_{\max}\right)$ com $k_0 > 0$.
3. **Aitken $\Delta^2$ dinâmico:** com $\mathbf{r}_k = \tilde{x}^{(k)} - x^{(k-1)}$,
   $$\omega_k = \text{clip}\!\left(-\omega_{k-1}\,\frac{\mathbf{r}_{k-1}\cdot(\mathbf{r}_k - \mathbf{r}_{k-1})}{\|\mathbf{r}_k - \mathbf{r}_{k-1}\|_2^2},\; \omega_{\min},\; \omega_{\max}\right)$$
   com guarda de denominador nulo retornando $\omega$. No critério estatístico opcional de Monte Carlo, a parada é satisfeita quando $|\Delta k_{\text{eff}}| \le k_{\text{cov}}\,\sigma(k_{\text{eff}})$ e $\|\Delta P\| \le k_{\text{cov}}\,\|\sigma(P)\|$.

### 12.5 Incerteza de Discretização Multifísica — GCI (Vieira et al., 2020; Celik et al., 2008)

Dadas três malhas sistematicamente refinadas $h_1 < h_2 < h_3$ com razões $r_{21} = h_2/h_1 > 1$ e $r_{32} = h_3/h_2 > 1$, e diferenças $\varepsilon_{32} = \phi_3 - \phi_2$, $\varepsilon_{21} = \phi_2 - \phi_1$, $s = \text{sgn}(\varepsilon_{32}/\varepsilon_{21})$:
- **Ordem aparente $p$:** resolvida por iteração de ponto fixo (Celik et al., 2008):
  $$p = \frac{1}{\ln r_{21}}\left|\ln\left|\frac{\varepsilon_{32}}{\varepsilon_{21}}\right| + q(p)\right|, \qquad q(p) = \ln\!\left(\frac{r_{21}^p - s}{r_{32}^p - s}\right)$$
- **Extrapolação de Richardson e GCI fino:**
  $$\phi_{\text{ext}}^{21} = \frac{r_{21}^p \phi_1 - \phi_2}{r_{21}^p - 1}, \qquad e_a^{21} = \left|\frac{\phi_1 - \phi_2}{\phi_1}\right|, \qquad \text{GCI}_{\text{fine}}^{21} = \frac{F_s\,e_a^{21}}{r_{21}^p - 1}$$
  com fator de segurança $F_s = 1{,}25$ em convergência monotônica ($s > 0$) e $F_s = 3{,}0$ em convergência oscilatória ($s < 0$).
- **Incerteza Numérica Combinada:**
  $$U_d = \text{GCI}_{\text{fine}}^{21}\,|\phi_1|, \qquad U_{\text{MC}} = k_{\text{cov}}\,\sigma_{\text{MC}}, \qquad U_{\text{num}} = \sqrt{U_d^2 + U_{\text{MC}}^2 + U_{\text{iter}}^2}$$

### 12.6 Contratos de Fronteira dos Adaptadores

- **OpenMC (`openmc.lib` / *subprocess* / surrogate):** recebe `t_fuel_k` [$\text{K}$], `t_cool_k` [$\text{K}$] e `rho_cool_g_cm3 = rho_kg_m3 * 1e-3` [$\text{g/cm}^3$]; devolve aquecimento em `eV/src` (ou `W`/`W/m`) normalizado para `total_power_w / symmetry_factor`, `cm` $\leftrightarrow$ `m` exclusivamente na borda.
- **Serpent 2 IFC (interface multifísica tipo 2 regular e tipo 7 não-estruturada):** adota a convenção de densidade negativa do Serpent (`-rho_g_cm3` = densidade mássica em $\text{g/cm}^3$), coordenadas em `cm`, temperatura em `K` e leitura de potência em `W` e `IMP_KEFF` em `*_res.m`.
- **preCICE v3 (2-way, 3-way e 4-way):** *out-of-process* para códigos GPL (OpenFOAM, OFFBEAT). `cfd_inlet` aceita `(MassFlow, Enthalpy)` ou `(Velocity, Temperature)` (convertidos via `FluidTable2D` na borda); `cfd_outlet` fornece `pressure_out` vetorial; `structural_rods` expõe `t_clad_outer`, `t_bulk`, `pressure`, `htc` e `linear_power`, operando em modo `robin_neumann` (OFFBEAT retorna `q_wall` + `delta_r_clad` + `t_fuel_doppler` opcional) ou `dirichlet_deformation` (apenas `delta_r_clad`), com *checkpointing* implícito ligado a `SessionCheckpoint`. No modo **4-way**, o `t_fuel_doppler` retornado pelo OFFBEAT fecha diretamente o *feedback* Doppler para OpenMC/Serpent.
- **FMI 2.0 Co-Simulation:** parâmetro fixo `inlet_bc_type` (`"enthalpy"` ou `"temperature"`) eliminando ambiguidade entre `h_inlet` e `t_inlet`, 7 entradas e 13 saídas `Real` SI com `valueReference` estáveis e `get/set/serialize_fmu_state` respaldados por `SessionCheckpoint` (`allow_pickle=False`).

### 12.7 Remapeamento Axial de Checkpoints e Condições Iniciais (`v0.5.3`)

Para permitir reutilizar resultados convergidos (`<NOME>_RES/checkpoint.npz` ou qualquer `.npz` compatível) como **condição inicial (IC)** tanto em simulações estacionárias (*warm-start*) quanto transientes (*restart* / continuação), mantendo estrita conformidade em unidades SI (`float64`):

- **Coordenada Axial Normalizada ($\xi \in [0, 1]$):** dadas as elevações nodais de origem $z_{\text{src},n}$ ($n = 0 \dots N_{z,\text{src}}$, altura total $H_{\text{src}} = z_{\text{src},N_{z,\text{src}}} - z_{\text{src},0}$) e destino $z_{\text{dst},m}$ ($m = 0 \dots N_{z,\text{dst}}$, altura $H_{\text{dst}} = z_{\text{dst},N_{z,\text{dst}}} - z_{\text{dst},0}$):
  $$\xi_{\text{node},n} = \frac{z_n - z_0}{z_{N_z} - z_0}, \qquad \xi_{\text{cell},n} = \frac{\frac{1}{2}(z_n + z_{n+1}) - z_0}{z_{N_z} - z_0}$$
  Se `z_nodes` estiver ausente (checkpoints v1 legados), assume-se distribuição axial uniforme em $[0, 1]$.
- **Invariante Topológico Transversal:** exige-se igualdade exata de $(N_{\text{ch}}, N_{\text{gap}})$ (e $N_{\text{rods}}$ quando há `FuelRodState`). Caso contrário, o carregamento é rejeitado com erro explícito (sem extrapolação transversal silenciosa).
- **Interpolação Linear por Partes (`float64`):** quando $N_{z,\text{src}} \ne N_{z,\text{dst}}$ ou $\max|\xi_{\text{src,node}} - \xi_{\text{dst,node}}| > 10^{-12}$, cada coluna espacial (por subcanal, gap ou vareta) é interpolada linearmente ao longo do eixo axial:
  - Campos **nodais** (`shape[0] = n_z + 1`): `pressure`, `enthalpy`, `mass_flow`, `density`, `temperature`, `quality_eq`, `quality_flow`, `void_fraction`, `cross_flow`, `f_delta_h`, `axial_velocity`, `pressure_drop_total`, `pressure_drop_friction`, `loss_coeff_cum`.
  - Campos **centrados em célula** (`shape[0] = n_z`): `linear_power`, `t_clad_outer`, `t_fuel_avg`, `chf`, `dnbr`, `f_chf_grid`, `f_q`, `pressure_drop_local`, `loss_coeff_local`, `k_grid_eff`, bem como `FuelRodState` (`t_radial`, `t_fuel_centerline`, `t_fuel_surface`, `t_fuel_avg`, `t_fuel_doppler`, `t_clad_inner`, `t_clad_outer`, `htc`, `linear_power`, `wall_linear_power`), arrays de potência de referência (`q_ch_gen`, `q_gamma`, `q_rod`, `*_ref`) e eventuais arrays opcionais de deformação 2D (`area_z`, `wetted_perim_z`, `heated_perim_z`, `dh_z`, `gap_width_z`).
  - Campos não finitos (ex.: `dnbr = +inf`, `chf = +inf`) são tratados sem gerar `NaN` (preservando `inf` em colunas totalmente infinitas e interpolando apenas pontos finitos).
- **Remapeamento Radial Opcional de `t_radial`:** se o número de anéis radiais $N_r$ diferir do especificado em `target_fuel_spec`, cada perfil radial é interpolado linearmente em coordenada normalizada $\eta \in [0, 1]$ preservando os extremos (`centerline` e `clad_outer`).
- **Limites Físicos Pós-Interpolação:**
  $$\alpha \leftarrow \text{clip}(\alpha, 0, 1), \qquad x \leftarrow \max(x, 0), \qquad \rho \leftarrow \max(\rho, 10^{-3}\text{ kg/m}^3)$$
- **Semântica de Aplicação:**
  - **Estacionário (*warm-start*):** restaura o campo termohidráulico interno e `fuel_state` (se ativo), **preservando as condições de contorno de entrada/saída (`mass_flow[0]`, `enthalpy[0]`, `pressure[-1]`) e a distribuição de potência do novo caso**, mantendo `t = 0 s`. O solver SIMPLE converge então sobre o problema do novo caso com conservação exata (erro de massa `< 1e-12`, erro de energia `< 1e-11`).
  - **Transiente (*restart* / continuação):** restaura estado fluido, `fuel_state`, `kinetics_state` e `time` (ou `t = 0 s` se `reset_time = true`). Se o checkpoint de origem for estacionário sem `fuel_state` ou sem `kinetics_state`, mas o novo caso transiente os exigir, a sessão inicializa automaticamente a condução radial estacionária e/ou o estado de equilíbrio da cinética pontual 0D e do calor de decaimento ANSI/ANS-5.1 sobre o estado restaurado.

### 12.8 Acoplamento Pino-Centrado OpenMC (Células de Pino, Temperatura Doppler Efetiva, Refletores Axiais e Convergência Hierárquica)

Para benchmarks de feixes PWR pino-a-pino acoplados ao transporte Monte Carlo contínuo em energia (ex.: Test Case 2A 5×5 de Xie et al., 2023 / Jareteg et al., 2014), os *tallies* de potência são coletados em células unitárias **centradas no pino** `(n_z, N, N)`, enquanto o solver de subcanais opera em volumes **centrados no refrigerante** `(n_z, (N+1)^2)`. Todas as grandezas utilizam exclusivamente unidades SI (`float64`):

1. **Mapeamento Bidirecional Pino $\leftrightarrow$ Subcanal:**
   - **Potência (OpenMC $\to$ PySubchannel):** a potência nodal por pino $P_{\text{pin}}[n, r_y, r_x]$ [$\text{W}$] é eventualmente remapeada no eixo axial via `MeshMapper.from_axial_grids` quando as malhas axiais diferem e convertida para potência linear $q'_{\text{rod}}[n, r_y, r_x] = P_{\text{pin}}[n, r_y, r_x] / \Delta z_n$ [$\text{W/m}$], preservando integralmente o contraste radial entre pinos heterogêneos (ex.: xadrez 4%/2% U-235). Cada vareta distribui exatamente $1/4$ de $q'_{\text{rod}}$ para cada um dos 4 subcanais adjacentes, garantindo conservação integral com erro relativo $< 10^{-12}$.
   - **Feedback do Refrigerante (PySubchannel $\to$ OpenMC):** a célula de pino centrada em $(x_p, y_p)$ de lado $P$ intersecta os 4 subcanais adjacentes $q \in \{0, 1, 2, 3\}$ com áreas de sobreposição líquida (excluindo o setor circular de raio $r_{\text{clad,out}}$) $A_{\text{ov},q}$. A densidade e a temperatura do moderador atribuídas ao pino são:
     $$\rho_{c,\text{pin}} = \frac{\sum_{q=0}^{3} A_{\text{ov},q}\,\bar{\rho}_q}{\sum_{q=0}^{3} A_{\text{ov},q}}, \qquad T_{c,\text{pin}} = \frac{\sum_{q=0}^{3} \dot{m}_{\text{ov},q}\,\bar{T}_q}{\sum_{q=0}^{3} \dot{m}_{\text{ov},q}}, \qquad \dot{m}_{\text{ov},q} = A_{\text{ov},q}\,\bar{G}_q$$
     onde $\bar{\rho}_q$, $\bar{T}_q$ e $\bar{G}_q$ são médias axiais nodais no volume $n$ (com *fallback* ponderado por $A_{\text{ov},q}\bar{\rho}_q$ caso $\sum_q \dot{m}_{\text{ov},q} \le 10^{-30}$).
   - **Convenção de Eixo $Y$ em `openmc.RectLattice`:** em `openmc.RegularMesh` e no PySubchannel, $r_y = 0$ corresponde a $-y$ e $r_y = N-1$ a $+y$; já em `openmc.RectLattice`, a linha `r = 0` corresponde a $+y$ e `r = N-1` a $-y$. O mapeamento exato de índices é $r = (N - 1) - r_y$, $c = r_x$ e $k = i_z$.

2. **Temperatura Efetiva Doppler na Pastilha:**
   Sem anéis radiais explícitos dentro do OpenMC, a temperatura Doppler do combustível $T_{f,\text{eff}}$ [$\text{K}$] é obtida a partir da temperatura de superfície da pastilha $T_s$ e de linha de centro $T_c$:
   - **Arnold & Dannels (1969, padrão OpenMC/COBRA-EN/SUBSC):** $T_{f,\text{eff}} = T_s + 0.35\,(T_c - T_s)$;
   - **Rowlands (1962):** $T_{f,\text{eff}} = \frac{5}{9} T_s + \frac{4}{9} T_c$;
   - **Média volumétrica:** $T_{f,\text{eff}} = T_{f,\text{avg}}$.

3. **Refletores Axiais Não Aquecidos:**
   Para regiões de refletor inferior ($z < z_{\text{act,bot}}$) e superior ($z > z_{\text{act,top}}$) fora da região ativa aquecida do subcanal, atribuem-se as médias globais de fronteira nos planos $n = 0$ (entrada) e $n = N_z$ (saída):
   $$T_{\text{refl}} = \frac{\sum_i \dot{m}_i T_i}{\sum_i \dot{m}_i}, \qquad \rho_{\text{refl}} = \frac{\sum_i A_i \rho_i}{\sum_i A_i}$$

4. **Critério de Convergência Hierárquica em 3 Níveis:**
   Definindo o incremento entre iterações $\Delta X^{(n)} = X^{(n)} - X^{(n-1)}$ sobre $m$ nós ativos, o erro RMS $\text{RMS}(X^{(n)}) = \sqrt{\frac{1}{m}\sum_{i=1}^{m}|x_i^{(n)} - x_i^{(n-1)}|^2}$, a potência normalizada $s_i = P_i / \tilde{P}$ ($\tilde{P} = \frac{1}{m}\sum_i P_i$) e a incerteza estatística normalizada $u_i = \sigma_{P,i} / \tilde{P}$:
   - **Nível 1 (Autovalor global):** $|\Delta k_{\text{eff}}| \le \max(\varepsilon_k,\; k_{\text{cov}}\,\sigma_{k_{\text{eff}}})$;
   - **Nível 2 (Estabilidade RMS dos campos):** $\text{RMS}(T_f^{(n)}) \le \varepsilon_{T_f}$, $\text{RMS}(T_c^{(n)}) \le \varepsilon_{T_c}$ e $\text{RMS}(\rho_c^{(n)}) \le \varepsilon_\rho$;
   - **Nível 3 (Piso de ruído estatístico MC):** $\text{RMS}(S^{(n)}) \le \varepsilon_S$ ou $\text{RMS}(S^{(n)}) \le \text{RMS}(U^{(n)})$.

---

## 13. Referências Bibliográficas
1. **ANSI/ANS-5.1-1979.** *American National Standard for Decay Heat Power in Light Water Reactors*, American Nuclear Society (reproduzido em NUREG/CR-5535 / RELAP5; também versão preliminar ANS-73 11 grupos).
2. **Beus, S. G. (1970).** *Two-Phase Turbulent Mixing Model for Flow in Rod Bundles*, WAPD-T-2438, Bettis Atomic Power Laboratory.
3. **Boone, M. L., King, S. J., Pulver, E. F., Jeon, K.-L., Esteves, R., & Kurinčič, B. (2004).** *Development of an Advanced 16x16 Westinghouse Type PWR Fuel Assembly for Slovenia*, Proc. 5th International Conference on Nuclear Option in Countries with Small and Medium Electricity Grids, Dubrovnik, Croatia, May 16–20, 2004, pp. 1–11.
4. **Bowring, R. W. (1962).** *Physical Model, Based on Bubble Detachment, and Calculation of Steam Voidage in the Sub-Cooled Region of a Heated Channel*, OECD Halden Reactor Project Report HPR-10.
5. **Celik, I. B., Ghia, U., Roache, P. J., Freitas, C. J., Coleman, H., & Raad, P. E. (2008).** *Procedure for Estimation and Reporting of Uncertainty Due to Discretization in CFD Applications*, ASME J. Fluids Eng., 130(7), 078001.
6. **Chexal, B., Lellouche, G., Horowitz, J., & Healzer, J. (1992).** *A Void Fraction Correlation for Generalized Applications*, Prog. Nucl. Energy, 27(4), 255–295.
7. **Chun, T. H., & Oh, D. S. (1998).** *A Pressure Drop Model for Spacer Grids With and Without Flow Mixing Vanes*, J. Nucl. Sci. Technol., 35(7), 508–510.
8. **Faria, E. F., & Sadde, L. M. (2011).** *Optimum Moderation in Criticality Safety Evaluations at Nuclear Fuel Fabrication Facility*, Proc. 2011 International Nuclear Atlantic Conference — INAC 2011, Belo Horizonte, MG, Brazil, Oct. 24–28, 2011, ABEN, ISBN 978-85-99141-04-5 (Tabela 1, p. 2; Tabela 8, p. 8).
9. **Fink, J. K. (2000).** *Thermophysical Properties of Uranium Dioxide*, J. Nucl. Mater., 279(1), 1–18.
10. **Imke, U., & Sanchez, V. H. (2012).** *Validation of the Subchannel Code SUBCHANFLOW Using the NUPEC PWR Tests (PSBT)*, Sci. Technol. Nucl. Install., 2012, Article ID 465059.
11. **In, W. K., Oh, D. S., & Chun, T. H. (2002).** *Empirical and Computational Pressure Drop Correlations for PWR Fuel Spacer Grids*, Nucl. Technol., 139, 72–79.
12. **Karoutas, Z., Gu, C. Y., & Scholin, B. (1995).** *3-D Flow Analyses for Design of Nuclear Fuel Spacer*, Proc. NURETH-7, Saratoga Springs, NY, USA.
13. **Keepin, G. R. (1965).** *Physics of Nuclear Kinetics*, Addison-Wesley, Reading, MA (parâmetros de 6 grupos de nêutrons atrasados para $^{235}\text{U}$ e $^{239}\text{Pu}$).
14. **Lahey, R. T., & Moody, F. J. (1977).** *The Thermal-Hydraulics of a Boiling Water Nuclear Reactor*, American Nuclear Society.
15. **Müller-Steinhagen, H., & Heck, K. (1986).** *A Simple Friction Pressure Drop Correlation for Two-Phase Flow in Pipes*, Chem. Eng. Process., 20(6), 297–308.
16. **OECD/NEA (2012).** *International Benchmark on Pressurized Water Reactor Sub-Channel and Bundle Tests (PSBT)*, Vol. I–III, NEA/NSC/DOC(2012)1.
17. **Reddy, D. G., & Fighetti, C. F. (1983).** *Parametric Study of CHF Data — Vol. 2: A Generalized Subchannel CHF Correlation for PWR and BWR Fuel Assemblies*, EPRI-NP-2609.
18. **Rehme, K. (1973).** *Pressure Drop Correlations for Fuel Element Spacers*, Nucl. Technol., 17(1), 15–23.
19. **Santos, A. A. C. dos (2012).** *Investigação Numérica e Experimental do Escoamento de Água em Feixe de Varetas Representativo de Elementos Combustíveis Nucleares de Reatores do Tipo PWR*, Tese de Doutorado, PPGEM/UFMG & CDTN, Belo Horizonte, Nov. 2012 (Anexo A, pp. 178–180; Cap. 3–4).
20. **Special Metals Corporation (2008).** *INCONEL alloy 600 — Technical Bulletin SMC-027* (densidade, calor específico e condutividade térmica).
21. **Thom, J. R. S., Walker, W. M., Fallon, T. A., & Reising, G. F. S. (1965).** *Boiling in Sub-Cooled Water During Flow Up Heated Tubes or Annuli*, Proc. Inst. Mech. Eng., 180(3C), 226–246.
22. **Tong, L. S. (1967).** *Prediction of Departure from Nucleate Boiling for an Axially Non-Uniform Heat Flux Distribution*, J. Nucl. Energy, 21, 241–248.
23. **Vieira, T. A. S., Barros, G. P., Campolina, D., Vasconcelos, V., & Santos, A. A. C. dos (2020).** *Study of a fine-mesh 1:1 Computational Fluid Dynamics – Monte Carlo neutron transport coupling method with discretization uncertainty estimation*, Annals of Nuclear Energy, 148, 107718, doi:10.1016/j.anucene.2020.107718.
24. **Yang, S. K., & Chung, M. K. (1996b).** *Spacer Grid Effects on Turbulent Flow in Rod Bundles*, J. Korean Nucl. Soc., 28(1), 56–71.
25. **Arnold, W. H., & Dannels, R. A. (1969).** *The Effective Resonance Integral of Uranium Dioxide Rods*, WCAP-7403 (relação Doppler efetiva $T_{f,\text{eff}} = T_s + 0.35(T_c - T_s)$).
26. **Jareteg, K., Vinai, P., & Demazière, C. (2014).** *Fine-mesh deterministic modeling of PWR fuel assemblies: Proof-of-principle of coupled neutronic/thermal–hydraulic calculations*, Ann. Nucl. Energy, 68, 247–256.
27. **Xie, Q., Li, W., Guan, C., Sun, Q., Chai, X., & Liu, X. (2023).** *Development of 3D transient neutronics and thermal-hydraulics coupling procedure and its application to a fuel pin analysis*, Nucl. Eng. Des., 404, 112164.
