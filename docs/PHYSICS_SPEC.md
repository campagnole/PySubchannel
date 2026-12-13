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

onde $h^*_g$ é a entalpia *donor-cell* e a mistura turbulenta sem transferência líquida de massa é $q'^T_g = w'^T_g (h_{\text{from}[g]} - h_{\text{to}[g]})$, com $w'^T_g = \beta_g \bar{G}_g s_g$.

### 3.3 Conservação de Momento Axial
$$(P_{i, n+1} - P_{i, n}) A_i + \left(\frac{\dot{m}_{i, n+1}^2}{\rho_{i, n+1} A_i} - \frac{\dot{m}_{i, n}^2}{\rho_{i, n} A_i}\right) + \Delta z_n \sum_{g \in \mathcal{G}(i)} S_{i,g} \, w'_{g, n+1} u^*_{g, n+1} + \Delta z_n \sum_{g \in \mathcal{G}(i)} S_{i,g} \, f_T w'^T_{g, n+1} (u_{\text{from}[g]} - u_{\text{to}[g]}) = -\Delta z_n \left(\frac{\phi_{lo}^2 f_i}{2 D_{h,i}} + \frac{\phi_{grid}^2 K_{grid, i, n}}{2 \Delta z_n}\right) \frac{\dot{m}_i |\dot{m}_i|}{\rho_i A_i} - \rho_i g_0 A_i \Delta z_n$$

No modo monofásico, $\phi_{lo}^2 = \phi_{grid}^2 = 1$.

### 3.4 Conservação de Momento Lateral (Gap $g$)
$$\frac{(u^*_g w'_g)_{n+1} - (u^*_g w'_g)_n}{\Delta z_n} + \frac{K_G}{2 \rho^*_g s_g l_g} |w'_{g, n+1}| w'_{g, n+1} = \frac{s_g}{l_g} \left(P_{\text{from}[g], n+1} - P_{\text{to}[g], n+1}\right)$$

O acoplamento pressão–velocidade é resolvido globalmente via esquema **SIMPLE** com matriz esparsa Simétrica Positiva Definida (SPD) de correção de pressão $P'$, assegurando conservação exata de massa a cada iteração.

## 4. Condução Radial 1D na Vareta Combustível
$$\frac{1}{r} \frac{d}{dr}\left(k(T) \, r \frac{dT}{dr}\right) + q'''(r, z_n) = 0$$
- **Pastilha ($\text{UO}_2$, 95% TD):** condutividade de Fink (2000), Volumes Finitos harmônicos ($O(\Delta r^2)$) + TDMA/Picard.
- **Gap de Hélio:** condutância equivalente $h_{gap}$.
- **Revestimento (Zircaloy-4):** condutividade MATPRO/IAEA e resistência cilíndrica logarítmica exata.
- **Contorno Convectivo:** Dittus-Boelter em monofásico, limitado por ebulição nucleada de **Thom (1965)** quando $T_{w,1\phi} > T_{sat} + \Delta T_{sat,Thom}$.
- **Temperatura Doppler (Rowlands):** $T_{Doppler} = \frac{4}{9} T_{center} + \frac{5}{9} T_{surface}$.

## 5. Modelo Bifásico (Fase 2)

### 5.1 Ebulição Sub-resfriada (NVG — Saha-Zuber 1974 + Levy 1967)
Com $Pe = G D_h c_{p,f} / k_f$:
$$\Delta T_{sub,d} = \begin{cases} 0.0022\,\dfrac{q'' D_h}{k_f} & Pe \le 70\,000 \\ 153.8\,\dfrac{q''}{G c_{p,f}} & Pe > 70\,000 \end{cases}, \qquad x_d = -\frac{c_{p,f} \Delta T_{sub,d}}{h_{fg}}$$
Para $x_{eq} = (h - h_f)/h_{fg} > x_d$:
$$x = x_{eq} - x_d \exp\!\left(\frac{x_{eq}}{x_d} - 1\right)$$

### 5.2 Fração de Vazio ($\alpha$) — HEM e Drift-Flux (Zuber-Findlay 1965)
$$\alpha = \frac{x}{\rho_g \left[ C_0 \left(\dfrac{x}{\rho_g} + \dfrac{1-x}{\rho_f}\right) + \dfrac{v_{gj}}{G} \right]}, \qquad v_{gj} = 1.41 \left[\frac{\sigma g (\rho_f - \rho_g)}{\rho_f^2}\right]^{0.25} (1-x)^{0.5}$$
com $C_0 = 1.0 + 0.13(1-x)$ para Drift-Flux e $C_0 = 1, v_{gj} = 0$ para HEM. Densidade da mistura: $\rho_m = (1-\alpha)\rho_{l,eff} + \alpha \rho_g$.

### 5.3 Multiplicador de Atrito Bifásico — Müller-Steinhagen & Heck (1986)
$$\phi_{lo}^2 = \left[1 + 2\left(\frac{B}{A} - 1\right)x\right](1-x)^{1/3} + \frac{B}{A} x^3, \qquad \frac{B}{A} = \frac{f_{go}\,\rho_f}{f_{lo}\,\rho_g}$$
Grades espaçadoras: multiplicador homogêneo $\phi_{grid}^2 = 1 + x(\rho_f/\rho_g - 1)$.

### 5.4 Transferência de Calor em Ebulição Nucleada — Thom (1965)
$$\Delta T_{sat,Thom} = 22.65\,(q'' \times 10^{-6})^{0.5}\exp\!\left(-\frac{P}{8.7\times 10^6}\right)$$

### 5.5 Fluxo Crítico de Calor (CHF) e Margem DNBR — Westinghouse W-3 (Tong 1967)
Avaliado em cada volume axial aquecido fornecendo $\text{DNBR} = q''_{CHF,W3} / q''_{local}$.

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

## 6. Modelagem de Grades Espaçadoras (Onda 1)

### 6.1 Malha Axial Alinhada às Grades
Quando um conjunto não vazio de grades espaçadoras $\{k = 0, \dots, M-1\}$ é especificado, cada grade de altura de tira $L_{s,k} > 0$ e elevação central $z_{c,k}$ ocupa o intervalo exato $[z_{\text{bot},k}, z_{\text{top},k}] = [\max(0, z_{c,k} - L_{s,k}/2), \min(H, z_{c,k} + L_{s,k}/2)]$ (com ajuste de borda nos extremos $0$ e $H$ para evitar volumes degenerados $< 5\text{ mm}$ e rejeição explícita de sobreposição $z_{\text{top},k} > z_{\text{bot},k+1}$). Cada grade forma exatamente 1 volume axial na malha, e os vãos livres entre grades são subdivididos proporcionalmente ao espaçamento-alvo $\Delta z_{\text{target}} = H / N_z$. Sem grades, a malha permanece uniforme com $N_z$ volumes.

### 6.2 Perda de Carga Localizada ($K_{\text{grid}, n, i}$)
No volume axial $n$ ocupado pela grade $k$, o coeficiente efetivo de perda localizada $K_{\text{eff}, n, i}$ suporta três formulações selecionáveis por grade:
1. **Direta (`direct`):** $K_{\text{eff}, n, i} = K_{\text{loss}, k, i}$ (escalar uniforme ou diferenciado por subcanal).
2. **Rehme (1973) (`rehme`):** a partir da razão de bloqueio projetada $\varepsilon_{k,i} = A_{\text{proj},k,i} / A_i \in [0, 0.9)$ e do número de Reynolds local $\text{Re}_{n,i} = |\dot{m}_{\text{mid}}| D_{h,i} / (A_i \mu_{\text{mid}})$,
   $$C_v(\text{Re}) = \min\!\left(20.0,\; 3.5 + 73.14\,\text{Re}^{-0.264} + 2.79 \times 10^{10}\,\text{Re}^{-2.79}\right), \qquad K_{\text{Rehme}, n, i} = C_v(\text{Re}_{n,i})\,\varepsilon_{k,i}^2$$
   com $\text{Re} \ge 10^3$ na avaliação de $C_v$.
3. **Decomposição Geométrica Detalhada — In (2001) / Chun & Oh (1998) (`detailed_geometric`):** separa os bloqueios da tira ($\varepsilon_{\text{strap}}$), molas/dimples ($\varepsilon_{\text{spring}}$) e aletas misturadoras ($\varepsilon_{\text{vane}} = \varepsilon_{v,0}\sin\theta_v$ ou informado), com $\varepsilon_{\text{tot}} = \min(0.85, \varepsilon_{\text{strap}} + \varepsilon_{\text{spring}} + \varepsilon_{\text{vane}})$:
   $$K_{\text{detail}, i} = \frac{C_{d,\text{strap}}\,\varepsilon_{\text{strap},i} + C_{d,\text{spring}}\,\varepsilon_{\text{spring},i} + C_{d,\text{vane}}\,\varepsilon_{\text{vane},i}}{(1 - \varepsilon_{\text{tot},i})^2} + f_{\text{strap}}\frac{L_{s,k}}{D_{h,i}}\frac{\varepsilon_{\text{strap},i}}{(1 - \varepsilon_{\text{tot},i})^2}$$

No kernel de momento axial, soma-se $K_{\text{eff}, n, i} = K_{\text{grid}, n, i} + C_v(\text{Re}_{n,i})\,\varepsilon_{\text{Rehme}, n, i}^2$, multiplicado por $\phi_{\text{grid}}^2$ em regime bifásico.

### 6.3 Intensificação de Mistura Turbulenta e Decaimento Axial ($\beta_{\text{eff}}$)
A jusante de cada grade $k$ ($z_{\text{mid}, n} \ge z_{\text{top},k}$, $\Delta z_k = z_{\text{mid},n} - z_{\text{top},k}$), com $D_{h,g} = \frac{1}{2}(D_{h,\text{from}[g]} + D_{h,\text{to}[g]})$:
$$\Delta\beta_{k}(n, g) = \Delta\beta_{0,k} \exp\!\left(-\frac{\Delta z_k}{\lambda_{\text{mix},k}\,D_{h,g}}\right), \qquad \beta_{\text{eff}}(n, g) = \beta_{\text{bare}} + \mathcal{S}_k\big[\Delta\beta_k(n, g)\big]$$
onde o operador de superposição $\mathcal{S}_k$ é configurável: envelope máximo (`max`, padrão), grade imediatamente a montante (`nearest`) ou soma linear (`sum`).

### 6.4 Fluxo Cruzado Direcionado por Aletas Misturadoras (Split-Vane)
Cada grade com aletas misturadoras define um padrão de orientação por gap $s_{\text{vane}, k, g} \in [-1, +1]$ (`none`, `checkerboard_swirl`, `uniform_x`, `uniform_y` ou vetor customizado $(N_{\text{gap}},)$). No padrão canônico `checkerboard_swirl` (Westinghouse/PSBT) sobre gaps internos, $s_x(i_x, i_y) = (-1)^{i_x + i_y}$ e $s_y(i_x, i_y) = -(-1)^{i_x + i_y}$, garantindo divergência líquida nula em todos os subcanais internos. O coeficiente direcionado com decaimento axial ($\lambda_{\text{vane}, k} \approx 8\,D_h$) é:
$$C_{\text{vane}}(n, g) = \mathcal{S}_k\!\left[s_{\text{vane},k,g}\,C_{\text{vane},0,k}\exp\!\left(-\frac{\Delta z_k}{\lambda_{\text{vane},k}\,D_{h,g}}\right)\right]$$
Dois modos de acoplamento são selecionáveis via `SolverConfig.vane_crossflow_mode`:
1. **`momentum` (padrão, conservativo via SIMPLE):** define $C_{\text{vane}}(n, g)$ como a razão adimensional de deflexão lateral alvo ($v_{\text{vane}} / u_{\text{ax}}$, com $C_{\text{vane},0} = 2\,\varepsilon_{\text{vane}}\sin\theta_v\cos\theta_v$ por padrão) e adiciona o termo fonte de deflexão das aletas calibrado pela perda lateral $K_G$ no RHS da equação de momento lateral do gap $g$ (Seção 3.4):
   $$F_{\text{vane}, g, n} = K_G\,|C_{\text{vane}}(n, g)|\,C_{\text{vane}}(n, g)\,\frac{\bar{G}_{g, n+1}^2}{2\bar{\rho}_{g, n+1}}\,\frac{s_g}{l_g}$$
   No limite de gradiente transversal nulo ($\Delta P = 0$), o equilíbrio de arrasto reproduz exatamente $w'_g = C_{\text{vane}}\,\bar{G}_g\,s_g$; a correção global de pressão $P'$ impõe continuidade exata em todos os volumes ($< 10^{-12}$).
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
- **Exercício 1 (Subcanal Central S1):** $P_{pitch} = 12.60\text{ mm}$, $D = 9.50\text{ mm}$, $L = 1.555\text{ m}$, medição em $z = 1.400\text{ m}$ (casos 1.2211, 1.2223 e 1.2237).
- **Exercício 2 (Feixe 5×5 B5):** 25 varetas, 36 subcanais, 60 gaps, duto de $64.9\text{ mm}$, $L = 3.658\text{ m}$, distribuição radial Tipo A (3×3 internas = 100%, 16 periféricas = 85%), 17 grades espaçadoras (7 MV, 2 NMV, 8 simples) modeladas via `SpacerGridSpec` e medição nos 4 subcanais centrais em $z = 3.177\text{ m}$ (Run 5.1121, $\alpha_{exp} = 0.1791$).

## 9. Critérios Obrigatórios de Verificação
1. **Conservação Global:** $|\sum_i \dot{m}_{i, N_z} - \sum_i \dot{m}_{i, 0}| / \dot{m}_{tot} < 10^{-12}$ e erro de balanço entálpico $< 10^{-11}$ (monofásico, bifásico e com grades/aletas nos modos `momentum` e `thermal`).
2. **Simetria Perfeita:** Em arranjo 2×2 simétrico com potência uniforme e sem aletas assimétricas, $\max |w'_g| < 10^{-12}$.
3. **Redução Monofásica e Sem Grades Exata:** Abaixo do ponto NVG, o solver bifásico reproduz o monofásico à precisão de máquina; com lista vazia de grades, todos os multiplicadores reduzem identicamente a $0$ / $1$.
