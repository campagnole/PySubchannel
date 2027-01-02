# Physical and Numerical Specification — PySubchannel (Consolidated: Phase 1, Phase 2 Two-Phase, and PSBT Benchmark)
> **Versão em Português:** [PHYSICS_SPEC_pt.md](PHYSICS_SPEC_pt.md)

## 1. General Conventions and Units
- **Unit System:** Strictly SI in all internal modules and coupling interfaces (`m`, `kg`, `s`, `K`, `Pa`, `W`, `J`).
- **Numerical Precision:** `float64` floating point for physical fields; `int32`/`int8` integers for mesh indices and connectivity.
- **Indices:**
  - Subchannel: $i \in \{0, \dots, N_{ch}-1\}$
  - Lateral gap: $g \in \{0, \dots, N_{gap}-1\}$, connecting $i = \text{from}[g]$ to $j = \text{to}[g]$, with canonical convention $i < j$.
  - Axial plane: $n \in \{0, \dots, N_z\}$ ($n=0$ bottom inlet, $n=N_z$ top outlet), defining $N_z$ axial volumes with height $\Delta z_n = z_{n+1} - z_n$.
  - Fuel rod: $r \in \{0, \dots, N_{rod}-1\}$.

## 2. Topology and Gap Sign Convention
For each gap $g$ between $(i, j)$ with $i < j$:
- The diversion crossflow per unit axial length, $w'_g$ [$\text{kg}/(\text{m}\cdot\text{s})$], is **positive** when fluid flows from $i \to j$.
- The incidence factor is:
  $$S_{i,g} = \begin{cases} +1 & \text{if } i = \text{from}[g] \\ -1 & \text{if } i = \text{to}[g] \\ 0 & \text{otherwise} \end{cases}$$
- **Exact topological conservation:** $\sum_{i=0}^{N_{ch}-1} S_{i,g} = 0$ for every gap $g$.
- **Full PWR Assemblies (16×16, 17×17) and Guide Tubes:** Each position $(r_y, r_x)$ of the square lattice with pitch $P$ may house a fuel rod of radius $r_{\text{rod}} = D_{\text{rod}}/2$ or an unheated guide/instrumentation tube of radius $r_{\text{gt}} = D_{\text{gt}}/2$. For each subchannel $i$ adjacent to the set of pins $\mathcal{P}(i)$:
  $$A_i = \Delta x_i \Delta y_i - \sum_{p \in \mathcal{P}(i)} \frac{\pi}{4} r_p^2, \qquad P_{w,i} = P_{\text{wall},i} + \sum_{p \in \mathcal{P}(i)} \frac{\pi}{2} r_p, \qquad P_{h,i} = \sum_{\substack{p \in \mathcal{P}(i) \\ p \text{ fuel}}} \frac{\pi}{2} r_p$$
  and the width of gap $g$ between two adjacent pins $(p_1, p_2)$ is $s_g = P - r_{p_1} - r_{p_2}$ (or $w_{\text{dist}} - r_p$ in gaps adjacent to the boundary). Guide tubes have $q'_p = 0$.
- **Lateral Boundary Condition (`wall` vs. `symmetry`):**
  - **Wall / Shroud (`wall`):** represents a test section or shrouded bundle; includes the wetted perimeter of the outer wall ($P_{\text{wall},i} > 0$) in edge and corner subchannels, reducing $D_{h,i}$ and the axial velocity near the boundary.
  - **Symmetry (`symmetry`):** represents an infinite lattice or reflective boundary between open-lattice PWR core assemblies, with a symmetry plane at $w_{\text{dist}} = P/2$ and zero shear stress at the boundary ($P_{\text{wall},i} = 0$). For identical rods and uniform power, $D_{h,\text{corner}} = D_{h,\text{edge}} = D_{h,\text{interior}}$ and the axial velocity is identical across all subchannels ($u_{\text{edge}} = u_{\text{corner}} = u_{\text{interior}}$, $\max |w'_g| < 10^{-12}$).
- **Radial Rod Power Distribution (`uniform`, `cosine`, `custom`):** each rod $(r_y, r_x)$ receives a radial factor $f_R^{\text{rod}}(r_y, r_x) \ge 0$ (zero on guide tubes), which may be:
  - `uniform`: constant equal to $1.0$ (with optional peaking factor on the central rod);
  - `cosine`: symmetric 2D cosine profile $f_R^{\text{rod}}(r_y, r_x) = C \cos(\gamma u_x)\cos(\gamma u_y)$ with $u_x = (r_x - c)/R_{\max}$, $u_y = (r_y - c)/R_{\max}$, $c = (N_{\text{rods}}-1)/2$, normalized to unit mean over fuel rods with configurable radial peaking factor;
  - `custom`: explicit $(N_{\text{rods}}, N_{\text{rods}})$ matrix defined per rod.

## 3. Conservation Equations (Steady State, SIMPLE Scheme)

### 3.1 Mass Conservation
$$\dot{m}_{i, n+1} - \dot{m}_{i, n} + \Delta z_n \sum_{g \in \mathcal{G}(i)} S_{i,g} \, w'_{g, n+1} = 0$$

### 3.2 Energy Conservation
$$\dot{m}_{i, n+1} h_{i, n+1} - \dot{m}_{i, n} h_{i, n} + \Delta z_n \sum_{g \in \mathcal{G}(i)} S_{i,g} \, w'_{g, n+1} h^*_{g, n+1} + \Delta z_n \sum_{g \in \mathcal{G}(i)} S_{i,g} \, q'^T_{g, n+1} = q'_{i, n} \Delta z_n$$

where $h^*_g$ is the *donor-cell* enthalpy and turbulent mixing with zero net mass transfer is $q'^T_g = w'^T_g \big[(h_{\text{from}[g]} - h_{\text{to}[g]}) - \Delta h_{\text{eq},g}^{\text{VD}}\big]$, with $w'^T_g = \Theta_{\text{TP},g}\,(\gamma_{\beta,g}\beta_{\text{bare}} + \Delta\beta_{\text{grid},n,g})\,\bar{G}_g s_g$ ($\Theta_{\text{TP},g}$ via the Beus multiplier in Section 5.10, optional EMVD void-drift term $\Delta h_{\text{eq},g}^{\text{VD}}$ in Section 5.11, and multi-scale scaling factor $\gamma_{\beta,g} = \text{gap\_beta\_mult}[g]$ from Section 10.2, equal to $1.0$ in pin-by-pin mode).

### 3.3 Axial Momentum Conservation
$$(P_{i, n+1} - P_{i, n}) A_i + \left(\frac{\dot{m}_{i, n+1}^2}{\rho_{i, n+1} A_i} - \frac{\dot{m}_{i, n}^2}{\rho_{i, n} A_i}\right) + \Delta z_n \sum_{g \in \mathcal{G}(i)} S_{i,g} \, w'_{g, n+1} u^*_{g, n+1} + \Delta z_n \sum_{g \in \mathcal{G}(i)} S_{i,g} \, f_T w'^T_{g, n+1} (u_{\text{from}[g]} - u_{\text{to}[g]}) = -\Delta z_n \left(\frac{\phi_{lo}^2 f_i}{2 D_{h,i}} + \frac{\phi_{grid}^2 K_{grid, i, n}}{2 \Delta z_n}\right) \frac{\dot{m}_i |\dot{m}_i|}{\rho_i A_i} - \rho_i g_0 A_i \Delta z_n$$

In single-phase mode, $\phi_{lo}^2 = \phi_{grid}^2 = 1$.

### 3.4 Lateral Momentum Conservation (Gap $g$)
$$\frac{(u^*_g w'_g)_{n+1} - (u^*_g w'_g)_n}{\Delta z_n} + \frac{K_{G,g}}{2 \rho^*_g s_g l_g} |w'_{g, n+1}| w'_{g, n+1} = \frac{s_g}{l_g} \left(P_{\text{from}[g], n+1} - P_{\text{to}[g], n+1}\right)$$

where $K_{G,g} = \gamma_{K,g}\,K_G$ ($\gamma_{K,g} = \text{gap\_k\_mult}[g]$, equal to $1.0$ on pin-by-pin meshes and scaled by the equivalent number of rod rows on *coarse*/multi-scale meshes in Section 10.2). Pressure–velocity coupling is solved globally via the **SIMPLE** scheme with a Symmetric Positive Definite (SPD) sparse pressure-correction matrix $P'$, ensuring exact mass conservation at every iteration. At the boundary planes $z = 0$ and $z = H$, localized losses for the lower nozzle ($K_{\text{inlet},i}$), upper nozzle / spider ($K_{\text{outlet},i}$), and local partial/total blockages follow Section 10.3.

## 4. 1D Radial Conduction in the Fuel Rod and Material Database
$$\frac{1}{r} \frac{d}{dr}\left(k(T) \, r \frac{dT}{dr}\right) + q'''(r, z_n) = 0$$
All solid thermophysical properties reside exclusively in the modular database `src/pysubchannel/data/materials.yaml` (extensible via user YAML files), compiled in Ring 0A (`core/database.py`) into contiguous SoA arrays (`float64`/`int32`) for pure `@njit(cache=True)` evaluation without hardcoded constants in source code:
- **Thermal conductivity laws $k(T)$ supported by the database:**
  1. **Fink–Maxwell-Eucken (`fink_maxwell_eucken`):** for oxide fuels ($\text{UO}_2$ 95% TD, 94% TD, 100% TD; MOX 95% TD), with $\tau = T_{\text{clip}} \times 10^{-3}$, porosity $\phi$, and factor $\beta_\phi$:
     $$k(T) = \left[\frac{c_0}{c_1 + c_2\tau + c_3\tau^2} + \frac{c_4}{\tau^{2.5}}\exp\!\left(-\frac{c_5}{\tau}\right)\right]\frac{1 - \phi}{1 + \beta_\phi\,\phi}$$
     For $\text{UO}_2$ 95% TD (Fink, 2000; *J. Nucl. Mater.* 279:1–18): $c_0 = 100$, $c_1 = 7.5408$, $c_2 = 17.692$, $c_3 = 3.6142$, $c_4 = 6400$, $c_5 = 16.35$, $\phi = 0.05$, $\beta_\phi = 0.5$, $T \in [300, 3100]\text{ K}$.
  2. **Polynomial (`polynomial`):** $k(T) = \sum_{m=0}^{4} a_m T_{\text{clip}}^m$ for claddings and metallic/silicide fuels (Zircaloy-4 MATPRO/IAEA: $a_0 = 7.51$, $a_1 = 2.09\times 10^{-2}$, $a_2 = -1.45\times 10^{-5}$, $a_3 = 7.67\times 10^{-9}$, $T \in [300, 1800]\text{ K}$; plus ZIRLO, M5, FeCrAl, SS316, SS304, Inconel 718, and $\text{U}_3\text{Si}_2$).
  3. **Tabulated (`tabulated`):** continuous linear interpolation over $(T_j, k_j)$ pairs in SI defined in YAML.
  4. **Constant (`constant`):** scalar value $k_0$ (analytical verification).
- **Pellet:** Harmonic Finite Volumes ($O(\Delta r^2)$) + TDMA/Picard.
- **Helium Gap:** equivalent conductance $h_{gap}$ [$\text{W}/(\text{m}^2\cdot\text{K})$].
- **Cladding:** exact logarithmic cylindrical resistance per ring using $k(T)$ from the material selected in the database.
- **Convective Boundary:** Dittus-Boelter in single-phase (multiplied by `htc_grid_mult`), capped by **Thom (1965)** nucleate boiling when $T_{w,1\phi} > T_{sat} + \Delta T_{sat,Thom}$.
- **Doppler Temperature (Rowlands):** $T_{Doppler} = \frac{4}{9} T_{center} + \frac{5}{9} T_{surface}$.
- **Linear Thermal Expansion:** $\ell_x = \ell_x^{T_0}[1 + \alpha(T - T_0)]$, with coefficients $\alpha$ recorded in `materials.yaml` (e.g., Zircaloy-4 $5.6\times 10^{-6}\text{ K}^{-1}$, stainless steel $17\times 10^{-6}\text{ K}^{-1}$).

### 4.1 Burnup-Dependent $\text{UO}_2$ Thermal Conductivity $k(T, B)$
Local fuel burnup $B$ is stored exclusively in strict SI $[\text{J/kgHM}]$. Defining the engineering burnup ratio $Bu = B / B_0$ with the exact SI conversion constant $B_0 = 8.64 \times 10^{10}\;\text{J/kgHM} \equiv 1\;\text{MWd/kgHM}$, the Fink–Maxwell–Eucken law is extended with the NFI / FRAPCON-4 (Luscher & Geelhood, 2015, PNNL-19418) phonon-scattering resistance term for dissolved fission products and thermally annealed radiation damage:
$$k_{100}(T, B) = \frac{c_0}{c_1 + c_2 \tau + c_3 \tau^2 + \Delta R_{\text{bu}}(T, Bu)} + \frac{c_4}{\tau^{2.5}}\exp\!\left(-\frac{c_5}{\tau}\right), \qquad \tau = \frac{T_{\text{clip}}}{1000\;\text{K}}$$
$$\Delta R_{\text{bu}}(T, Bu) = c_{\text{bu},1}\,Bu + \left(1 - \alpha_{\text{tr}}\,e^{-\lambda_{\text{tr}}\,Bu}\right)\,c_{\text{bu},2}\,Bu^{p_{\text{bu}}}\,\frac{1}{1 + c_h \exp(-Q_h / T_{\text{clip}})}$$
$$k(T, B) = k_{100}(T, B)\,\frac{1 - \phi}{1 + \beta_\phi\,\phi}$$
All burnup degradation coefficients reside exclusively in `src/pysubchannel/data/materials.yaml` (under each $\text{UO}_2$ entry's `burnup_degradation:` block) and are packed into contiguous SoA arrays (`burnup_params`) in `CompiledMaterialBank` for pure `@njit(cache=True)` evaluation. Canonical $\text{UO}_2$ values (scaled to match Fink's $c_0 = 100$ numerator): $c_{\text{bu},1} = 0.187$, $c_{\text{bu},2} = 3.80$, $p_{\text{bu}} = 0.28$, $c_h = 396.0$, $Q_h = 6380.0\;\text{K}$, $\alpha_{\text{tr}} = 0.9$, $\lambda_{\text{tr}} = 0.04$. At zero burnup ($B = 0$), $\Delta R_{\text{bu}} = 0$ identically, recovering $k(T, 0) \equiv k_{\text{Fink}}(T)$ to machine precision. For $B > 0$, $\partial k / \partial B < 0$ everywhere and high-$T$ annealing reduces the fractional degradation relative to lower temperatures.

## 5. Two-Phase Model (Phase 2)

### 5.1 Subcooled Boiling (NVG — `subcooled_boiling_model`)
The actual flow quality $x \in [0, 1]$ from the thermodynamic equilibrium quality $x_{eq} = (h - h_f)/h_{fg}$ uses the Levy (1967) exponential profile downstream of the bubble departure point $x_d = -c_{p,f}\Delta T_{\text{sub},d}/h_{fg}$:
$$x = \begin{cases} 0 & \text{if } x_{eq} \le x_d \\ x_{eq} - x_d \exp\!\left(\dfrac{x_{eq}}{x_d} - 1\right) & \text{if } x_{eq} > x_d \end{cases}$$
The departure subcooling criterion $\Delta T_{\text{sub},d}$ is selectable via `SolverConfig.subcooled_boiling_model`:
1. **Bowring (1962, HPR-10) (`"bowring"`, default):** with $P_{\text{bar}} = P \times 10^{-5}$, superficial liquid velocity $v_l = G / \rho_f$, and onset of nucleate boiling (ONB) cap $\Delta T_{\text{ONB}} = q'' / h_{1\phi}$ (Dittus-Boelter),
   $$\eta = (14.0 + 0.1\,P_{\text{bar}})\times 10^{-6}\;[\text{K}\cdot\text{m}^3/\text{W}], \qquad \Delta T_{\text{sub},d} = \min\!\left(\frac{\eta\,q''}{v_l},\;\frac{q''}{h_{1\phi}}\right)$$
2. **Saha-Zuber (1974) (`"saha_zuber"`):** with $Pe = G D_h c_{p,f} / k_f$,
   $$\Delta T_{\text{sub},d} = \begin{cases} 0.0022\,\dfrac{q'' D_h}{k_f} & Pe \le 70\,000 \\ 153.8\,\dfrac{q''}{G c_{p,f}} & Pe > 70\,000 \end{cases}$$

### 5.2 Void Fraction ($\alpha$) — `void_model`
Mixture density: $\rho_m = (1-\alpha)\rho_{l,\text{eff}} + \alpha \rho_g$. The closure $\alpha(x)$ is selectable via `SolverConfig.void_model`:
1. **Chexal-Lellouche (1992, *Prog. Nucl. Energy* 27(4):255–295) (`"chexal_lellouche"`, default):** full-range regime-independent *drift-flux* correlation for vertical upward steam–water flow. With superficial velocities $j_g = Gx/\rho_g$, $j_f = G(1-x)/\rho_f$, $j = j_g + j_f$, Reynolds numbers $\text{Re}_g = GxD_h/\mu_g$, $\text{Re}_f = G(1-x)D_h/\mu_f$, $\text{Re} = \max(\text{Re}_g, \text{Re}_f)$, and $P_{\text{crit}} = 22.120\text{ MPa}$:
   $$A_1 = \frac{1}{1 + \exp(-\text{Re}/60\,000)}, \qquad B_1 = \min(0.8,\,A_1), \qquad K_0 = B_1 + (1-B_1)\left(\frac{\rho_g}{\rho_f}\right)^{0.25}, \qquad r = \frac{1 + 1.57\,(\rho_g/\rho_f)}{1 - B_1}$$
   $$C_1 = \frac{4 P_{\text{crit}}^2}{P(P_{\text{crit}} - P)}, \qquad L(\alpha) = \frac{1 - \exp(-C_1 \alpha)}{1 - \exp(-C_1)}, \qquad C_0(\alpha) = \frac{L(\alpha)}{K_0 + (1 - K_0)\alpha^r}$$
   $$v_{gj}(\alpha) = 1.41\left[\frac{(\rho_f - \rho_g) g_0 \sigma}{\rho_f^2}\right]^{0.25} C_2\,C_3\,C_4\,(1 - \alpha)^{B_1}$$
   with $C_5 = \sqrt{150\,\rho_g/\rho_f}$, $C_2 = 1$ if $C_5 \ge 1$ else $[1 - \exp(-C_5/(1-C_5))]^{-1}$; $C_3 = \max(0.50,\,2\exp(-|\text{Re}_f|/60\,000))$; $C_7 = (D_2/D_h)^{0.6}$ ($D_2 = 0.09144\text{ m}$), $C_8 = C_7/(1-C_7)$, $C_4 = 1$ if $C_7 \ge 1$ else $[1 - \exp(-C_8)]^{-1}$. The implicit root of $f(\alpha) = \alpha[C_0(\alpha) j + v_{gj}(\alpha)] - j_g = 0$ in $(0, 1)$ (with $f(0) = -j_g < 0$ and $f(1) = j_f > 0$) is solved numerically by guaranteed bisection to $10^{-9}$.
2. **Zuber-Findlay (1965) (`"drift_flux"`):**
   $$\alpha = \frac{x}{\rho_g \left[ C_0 \left(\dfrac{x}{\rho_g} + \dfrac{1-x}{\rho_f}\right) + \dfrac{v_{gj}}{G} \right]}, \qquad C_0 = 1.0 + 0.13(1-x), \qquad v_{gj} = 1.41 \left[\frac{\sigma g_0 (\rho_f - \rho_g)}{\rho_f^2}\right]^{0.25} (1-x)^{0.5}$$
3. **Homogeneous Equilibrium Model — HEM (`"hem"`):** limiting case with $C_0 = 1$, $v_{gj} = 0$.

### 5.3 Two-Phase Friction Multiplier — Müller-Steinhagen & Heck (1986)
$$\phi_{lo}^2 = \left[1 + 2\left(\frac{B}{A} - 1\right)x\right](1-x)^{1/3} + \frac{B}{A} x^3, \qquad \frac{B}{A} = \frac{f_{go}\,\rho_f}{f_{lo}\,\rho_g}$$
Spacer grids: homogeneous multiplier $\phi_{grid}^2 = 1 + x(\rho_f/\rho_g - 1)$.

### 5.4 Nucleate Boiling Heat Transfer — Thom (1965)
$$\Delta T_{sat,Thom} = 22.65\,(q'' \times 10^{-6})^{0.5}\exp\!\left(-\frac{P}{8.7\times 10^6}\right)$$

### 5.5 Critical Heat Flux (CHF) and DNBR Margin (`chf_model`)
Evaluated in every heated axial volume ($P_{h,i} > 0$, $q''_{\text{local}} = q'_{i,n} / P_{h,i} > 0$), giving $\text{DNBR} = q''_{\text{CHF,eff}} / q''_{\text{local}}$. The model is selectable via `SolverConfig.chf_model`:

1. **EPRI-1 / Columbia — Reddy & Fighetti (1983, EPRI-NP-2609) (`chf_model="epri"`, default):** generalized subchannel correlation for PWR/BWR rod bundles valid over a wide range ($P \in [1.38,\,16.9]\text{ MPa}$, $G \in [271,\,5560]\text{ kg/(m}^2\cdot\text{s)}$, $x_e \in [-0.25,\,0.75]$). With reduced pressure $P_r = P / P_{\text{crit}}$ ($P_{\text{crit}} = 22.120\text{ MPa}$), imperial mass flux $G_M = |G|\times 737.3381\times 10^{-6}\;[\text{Mlbm}/(\text{hr}\cdot\text{ft}^2)]$, local heat flux $q''_M = q''_{\text{local}} / 3.15459075\times 10^6\;[\text{MBtu}/(\text{hr}\cdot\text{ft}^2)]$, and inlet equilibrium quality $x_{\text{in}} = (h_{0,i} - h_f)/h_{fg}$:
   $$A = p_1\,P_r^{p_2}\,G_M^{p_5 + p_7 P_r}, \qquad C = p_3\,P_r^{p_4}\,G_M^{p_6 + p_8 P_r}$$
   with universal constants $p_1 = 0.5328$, $p_2 = 0.1212$, $p_3 = 1.6151$, $p_4 = 1.4066$, $p_5 = -0.3040$, $p_6 = 0.4843$, $p_7 = -0.3285$, and $p_8 = -2.0749$. In heat-balance form (with final conversion $q''_{\text{CHF,SI}} = 3.15459075\times 10^6\,q''_{\text{CHF},M}\;[\text{W/m}^2]$):
   $$q''_{\text{CHF},M} = \frac{A\,F_A - x_{\text{in}}}{C\,F_C\,F_g\,C_{\text{nu}} + \dfrac{x_e - x_{\text{in}}}{q''_M}}$$
   - **Non-uniform axial flux factor ($C_{\text{nu}}$):** with $Y(z) = \frac{1}{z_h}\int_0^{z_h} \frac{q''(z')}{q''(z)}\,dz'$ over the heated length $z_h$,
     $$C_{\text{nu}} = \max\!\left(0.25,\; 1.0 + \frac{Y(z) - 1.0}{1.0 + G_M}\right)$$
     reducing identically to $C_{\text{nu}} = 1.0$ for a uniform axial profile ($Y = 1$).
   - **Optional cold-wall factors (`epri_cold_wall`, default `False` for PWR):** when enabled in subchannels with $P_w > P_h$, $F_A = G_M^{0.1}$ and $F_C = 1.183\,G_M^{0.1}$; otherwise, $F_A = F_C = 1.0$.
   - **Optional spacer-grid factor (`epri_grid_factor`, default `False`, since typical PWR bundle grids are already embedded in the EPRI-1 database):** $F_g = \text{clip}(1.3 - 0.3\,C_g,\,0.55,\,1.30)$ as a function of the grid loss coefficient $C_g$ (reducing to $F_g = 1.0$ for $C_g = 1.0$ or when disabled). An explicit `f_chf_override > 0` in `SpacerGridSpec` directly multiplies $q''_{\text{CHF,eff}}$.
   - In the limit $q''_{\text{local}} \to 0$, the expression reduces smoothly to the local form $\max(A F_A - x_e,\,0)/(C F_C F_g C_{\text{nu}})$, with a physical floor of $10^4\text{ W/m}^2$.

2. **Westinghouse W-3 — Tong (1967) (`chf_model="w3"`):** classic PWR correlation ($P \in [6.9,\,15.9]\text{ MPa}$, $x_e \in [-0.25,\,0.30]$) multiplied by the Tong spacer factor $F_s$ (Section 6.6).

### 5.6 Subchannel Hot-Channel Factors ($F_{\Delta H}$, $F_Q$, and $F_R$)
With the mass-flow-weighted mean enthalpy at axial plane $n$, $\bar{h}_n = \frac{\sum_j \dot{m}_{j,n} h_{j,n}}{\sum_j \dot{m}_{j,n}}$, and the bundle mean enthalpy rise $\overline{\Delta h}_n = \bar{h}_n - \bar{h}_0$:
- **Enthalpy-Rise Hot-Channel Factor ($F_{\Delta H}$):**
  $$F_{\Delta H}(z_n, i) = \frac{h_{i, n} - h_{i, 0}}{\overline{\Delta h}_n} \quad (n \ge 1), \qquad F_{\Delta H}(0^+, i) = \frac{q'_{i, 0} / \dot{m}_{i, 0}}{\left(\sum_j q'_{j, 0}\right) / \dot{m}_{\text{tot}}}$$
  At the outlet plane ($n = N_z$), $F_{\Delta H, i} = F_{\Delta H}(z_{N_z}, i)$ and the assembly factor is $F_{\Delta H} = \max_i F_{\Delta H, i}$. For uniform inlet enthalpy, it satisfies exactly $\frac{\sum_i \dot{m}_{i, N_z} F_{\Delta H, i}}{\sum_i \dot{m}_{i, N_z}} = 1$.
- **Local Heat-Flux Peaking Factor ($F_Q$):** with mean heat flux $\overline{q''} = \frac{\sum_{n,j} q'_{j,n} \Delta z_n}{\sum_{n,j} P_{h,j} \Delta z_n}$,
  $$F_{Q, n, i} = \begin{cases} \dfrac{q'_{i, n} / P_{h, i}}{\overline{q''}} & \text{if } P_{h,i} > 0 \\ 0 & \text{if } P_{h,i} = 0 \end{cases}, \qquad F_Q = \max_{n, i} F_{Q, n, i}$$
- **Subchannel Radial Power Factor ($F_{R, i}$):** ratio of the axially averaged heat flux of subchannel $i$ to $\overline{q''}$ (without lateral mixing effects):
  $$F_{R, i} = \frac{\left(\sum_n q'_{i,n} \Delta z_n\right) / (P_{h,i} H)}{\overline{q''}} \quad (P_{h,i} > 0)$$

### 5.7 Axial Hydraulic Diagnostics (Velocity and Pressure Drop)
For post-processed axial evaluation across all planes and volumes:
- **Axial Velocity ($u$):** $u_{n, i} = \dfrac{\dot{m}_{n, i}}{\rho_{n, i} A_i}\;[\text{m/s}]$ at nodes $n \in \{0, \dots, N_z\}$.
- **Pressure Drop ($\Delta P$):** cumulative total pressure drop $\Delta P_{\text{cum}}(z_n, i) = P_{0, i} - P_{n, i}\;[\text{Pa}]$, local drop per volume $\Delta P_{n, i} = P_{n, i} - P_{n+1, i}\;[\text{Pa}]$, and irreversible component (friction + grids) $\Delta P_{\text{irr}, n, i} = K_{\text{loss}, n, i}\,\dfrac{G_{\text{mid}, n, i} |G_{\text{mid}, n, i}|}{2 \rho_{\text{mid}, n, i}}$ accumulated in $\Delta P_{\text{irr,cum}}(z_n, i) = \sum_{m=0}^{n-1} \Delta P_{\text{irr}, m, i}$.
- **Loss Coefficient ($K$):** local dimensionless irreversible loss per volume and cumulative loss from the inlet:
  $$K_{\text{loss}, n, i} = \phi_{lo, n, i}^2\,f_{n, i}\,\frac{\Delta z_n}{D_{h, i}} + \phi_{\text{grid}, n, i}^2\,K_{\text{eff}, n, i}, \qquad K_{\text{cum}}(z_n, i) = \sum_{m=0}^{n-1} K_{\text{loss}, m, i}$$
  with $K_{\text{eff}, n, i} = K_{\text{grid}, n, i} + C_v(\text{Re}_{n, i})\,\varepsilon_{\text{Rehme}, n, i}^2$.

### 5.8 Performance Metrics, Design Margins, and PEC (Wave 2)
In the `performance/` module (Ring 2), all scalar indicators for design evaluation and optimization (Dakota) strictly follow SI:
- **Hydraulic Pumping Power ($W_{\text{pump}}$):**
  $$W_{\text{pump}} = \sum_{i=0}^{N_{ch}-1} \frac{\dot{m}_{0, i}}{\rho_{0, i}}\,\Delta P_{\text{cum}}(H, i) \quad [\text{W}], \qquad \eta_{th/p} = \frac{Q_{\text{tot}}}{\max(W_{\text{pump}}, 10^{-12})}$$
- **Thermal-Hydraulic Performance Evaluation Criterion — PEC (Webb, 1981):** compares heat-transfer enhancement against pressure-drop penalty at constant pumping power relative to a smooth reference bundle $(h_0, K_0)$:
  $$\text{PEC} = \frac{\overline{h}_{\text{conv}} / h_0}{\left(\overline{K}_{\text{tot}} / K_0\right)^{1/3}}$$
  (In the absence of an explicit reference, it uses the mean ratio $\overline{\text{htc\_grid\_mult}}$ in the numerator and $\overline{K}_{\text{tot}} / \overline{K}_{\text{wall}}$ in the denominator, reducing exactly to $1.0$ for a bare bundle without grids.)
- **Signed Safety Margins (`DesignLimits`):** positive when feasible and negative when violated ($M_{\text{DNBR}} = \text{DNBR}_{\min} - \text{DNBR}_{\text{lim}}$, $M_{T,\text{fuel}} = T_{\text{fuel,lim}} - T_{\text{center,max}}$, $M_{T,\text{clad}} = T_{\text{clad,lim}} - T_{\text{clad,max}}$, $M_{\Delta P} = \Delta P_{\text{lim}} - \Delta P_{\text{core}}$, $M_\alpha = \alpha_{\text{lim}} - \alpha_{\max}$, $M_u = u_{\text{lim}} - u_{\max}$).

### 5.9 Multi-Objective Optimization, Pareto Front, and Optimum Selection (Wave 2)
In the `optimization/` package (Ring 3), multi-objective optimization supports $M \ge 2$ conflicting objectives $f_1(\mathbf{x}), \dots, f_M(\mathbf{x})$ (each with sense `minimize` or `maximize` and weight $w_k > 0$) subject to the constraints of `DesignLimits` and `ResponseSpec(kind="constraint")`:
- **Canonical Minimization Form:**
  $$\tilde{f}_k(\mathbf{x}) = \begin{cases} -f_k(\mathbf{x}) & \text{if } \text{sense}_k = \text{maximize} \\ +f_k(\mathbf{x}) & \text{if } \text{sense}_k = \text{minimize} \end{cases}$$
- **Pareto Dominance with Feasibility Priority (Deb, 2002):**
  Among valid solutions (`status == "OK"`), the Pareto Front $\mathcal{P}$ is preferentially extracted from the feasible set ($\mathcal{F}$, where all design margins and explicit constraints are satisfied; falling back to all valid evaluations only if $\mathcal{F} = \emptyset$). A point $\mathbf{a}$ dominates $\mathbf{b}$ ($\mathbf{a} \prec \mathbf{b}$) if and only if:
  $$\forall k \in \{1, \dots, M\},\; \tilde{f}_k(\mathbf{a}) \le \tilde{f}_k(\mathbf{b}) + \epsilon \quad \text{and} \quad \exists k,\; \tilde{f}_k(\mathbf{a}) < \tilde{f}_k(\mathbf{b}) - \epsilon$$
  with $\epsilon = 10^{-12}$. In the native evolutionary algorithm NSGA-II, feasible solutions always dominate infeasible ones; between two infeasible solutions, the one with smaller normalized quadratic violation $V(\mathbf{x}) \ge 0$ wins.
- **Utopia–Nadir Normalization:** over the non-dominated front $\mathcal{P}$, the **Utopia (Ideal)** point $u_k^* = \min_{p \in \mathcal{P}} \tilde{f}_k(p)$ and **Nadir** point $n_k^* = \max_{p \in \mathcal{P}} \tilde{f}_k(p)$ are defined, yielding scale-invariant dimensionless coordinates:
  $$\hat{f}_k(p) = \begin{cases} \dfrac{\tilde{f}_k(p) - u_k^*}{n_k^* - u_k^*} & \text{if } n_k^* - u_k^* > 10^{-12} \\ 0 & \text{otherwise} \end{cases}, \qquad \bar{w}_k = \frac{w_k}{\sum_{j=1}^{M} w_j}$$
- **Compromise Optimum Selection Criteria ($p^* \in \mathcal{P}$):**
  1. **`utopia` (default — $L_2$ Compromise to the Utopia Point):** $p^* = \arg\min_{p \in \mathcal{P}} \sqrt{\sum_{k=1}^{M} \bar{w}_k\,\hat{f}_k(p)^2}$.
  2. **`topsis` (Relative Closeness Utopia vs. Nadir):** maximizes $C(p) = D^-(p) / \big(D^+(p) + D^-(p)\big)$, with $D^+(p) = \sqrt{\sum_k \bar{w}_k \hat{f}_k(p)^2}$ and $D^-(p) = \sqrt{\sum_k \bar{w}_k (1 - \hat{f}_k(p))^2}$.
  3. **`knee` (Front Knee):** maximizes the perpendicular distance to the hyperplane (or line segment in 2D) joining the extreme anchor points of $\mathcal{P}$ in normalized space (reducing to `utopia` for $|\mathcal{P}| < 3$).
  4. **`weighted_sum` (Normalized Weighted Sum):** $p^* = \arg\min_{p \in \mathcal{P}} \sum_{k=1}^{M} \bar{w}_k\,\hat{f}_k(p)$.
- **Normalized Hypervolume Indicator ($\text{HV}_{\text{norm}} \in [0, 1]$):** volume dominated by $\mathcal{P}$ in the normalized cube $[0, 1]^M$ relative to the nadir reference point $(1, \dots, 1)$ (computed exactly in 2D by summing disjoint rectangles and by inclusion-exclusion/deterministic sampling for $M \ge 3$).

### 5.10 Two-Phase Turbulent Mixing Multiplier — Beus (1970) (`two_phase_mixing_model`)
In two-phase flow, bubble- and slug-induced turbulence intensifies lateral turbulent exchange with zero net mass transfer between adjacent subchannels $(i, j)$ across gap $g$:
$$w'^T_{g, n} = \Theta_{\text{TP}}(n, g)\,\left(\beta_{\text{bare}} + \Delta\beta_{\text{grid}}(n, g)\right)\,\bar{G}_{g, n+1}\,s_g$$
The closure for $\Theta_{\text{TP}} \ge 1$ is selectable via `SolverConfig.two_phase_mixing_model`:
1. **Beus (1970, WAPD-T-2438 / CTF / SUBCHANFLOW) (`"beus"`, default):** from the mean actual gap quality $x_g = \frac{1}{4}(x_{n,i} + x_{n+1,i} + x_{n,j} + x_{n+1,j})$, mean pressure $P_g$, mean mass flux $\bar{G}_g$, mean hydraulic diameter $D_{h,g} = \frac{1}{2}(D_{h,i} + D_{h,j})$, and liquid Reynolds number $\text{Re}_g = |\bar{G}_g| D_{h,g} / \mu_f(P_g)$, the Wallis *slug*-to-annular transition quality ($j_g^* = 0.4 + 0.6\,j_f^*$) is defined as:
   $$x_M = \frac{\dfrac{0.4\sqrt{\rho_f(\rho_f - \rho_g)\,g_0\,D_{h,g}}}{|\bar{G}_g|} + 0.6}{\sqrt{\dfrac{\rho_f}{\rho_g}} + 0.6}, \qquad x_0 = x_M\,\min\!\left(0.57\,\text{Re}_g^{0.0417},\;0.95\right)$$
   and the piecewise-continuous multiplier (with peak $\Theta_M = \text{beus\_theta\_m} \ge 1$, default $5.0$):
   $$\Theta_{\text{TP}}(x_g) = \begin{cases} 1.0 & \text{if } x_g \le 0 \\ 1.0 + (\Theta_M - 1.0)\,\dfrac{x_g}{x_M} & \text{if } 0 < x_g \le x_M \\ 1.0 + (\Theta_M - 1.0)\,\dfrac{x_M - x_0}{x_g - x_0} & \text{if } x_g > x_M \end{cases}$$
   By exact symmetry in $(i, j)$, $\Theta_{\text{TP}}(n, g)$ identically preserves global energy conservation ($< 10^{-11}$), zero net mass transfer ($< 10^{-12}$), 2×2 symmetry, and reduces exactly to $\Theta_{\text{TP}} \equiv 1.0$ in single-phase flow ($x_g = 0$).
2. **Constant (`"none"`):** keeps $\Theta_{\text{TP}} \equiv 1.0$ (single-phase mixing).

### 5.11 Equal-Mass Void Drift — EMVD (Lahey & Moody, 1977) (`void_drift_model`)
PySubchannel adopts equal-mass turbulent exchange (**EM**, zero net turbulent mass transfer, $\Delta\dot{m}_{\text{turb}} = 0$), with the option to enable the **Lahey & Moody (1977) *Void Drift* model** (**EMVD**) via `SolverConfig.void_drift_model`:
1. **Pure EM (`"none"`, default):** $\Delta h_{\text{eq},g}^{\text{VD}} \equiv 0$ (aligned with SUBCHANFLOW 2.1 in the OECD/NEA PSBT validation, Table 7).
2. **EMVD — Lahey & Moody (1977) (`"lahey_moody"`):** in two-phase flow between adjacent subchannels $(i, j)$ with distinct mass fluxes ($G_i \ne G_j$), the vapor phase tends to migrate toward the higher-mass-flux subchannel up to the equilibrium void distribution (with linear attenuation $f_{\text{ann}}(\bar{\alpha}_g) = \text{clip}((1 - \bar{\alpha}_g)/0.25,\,0,\,1)$ across the annular/mist transition $\bar{\alpha}_g > 0.75$):
   $$(\alpha_i - \alpha_j)_{\text{eq}} = f_{\text{ann}}(\bar{\alpha}_g)\,K_M\,\bar{\alpha}_g\,\frac{G_i - G_j}{\bar{G}_g}, \qquad \bar{\alpha}_g = \frac{\alpha_i + \alpha_j}{2}, \qquad \bar{G}_g = \frac{|G_i| + |G_j|}{2}$$
   with configurable empirical constant $K_M = \text{void\_drift\_km} \ge 0$ (canonical default $K_M = 1.4$). Mapping the clipped equilibrium states $\alpha_{\text{eq},i/j} = \text{clip}\!\left(\bar{\alpha}_g \pm \frac{1}{2}(\alpha_i - \alpha_j)_{\text{eq}},\,0,\,1\right)$ via the exact saturated quality $x(\alpha) = \frac{\alpha\rho_g}{\alpha\rho_g + (1-\alpha)\rho_f}$ yields the equivalent equilibrium enthalpy difference under equal-mass exchange ($\Delta\dot{m}_{\text{turb}} = 0$, agreeing to $O(\Delta\alpha^3)$ with $\frac{\rho_f\rho_g}{\bar{\rho}_m^2}h_{fg}\Delta\alpha_{\text{eq}}$ and strictly bounded to $[-h_{fg}, +h_{fg}]$):
   $$\Delta h_{\text{eq},g}^{\text{VD}} = h_{fg}\,\left[x(\alpha_{\text{eq},i}) - x(\alpha_{\text{eq},j})\right], \qquad q'^T_{g,\text{EMVD}} = w'^T_g\,\left[(h_i - h_j) - \Delta h_{\text{eq},g}^{\text{VD}}\right]$$
   When the drift donor channel is single-phase subcooled ($\alpha_{\text{donor}} = 0$), $\Delta h_{\text{eq},g}^{\text{VD}}$ is capped at the magnitude of the outer diffusion $(h_i - h_j)$ in the same direction to prevent unphysical cooling of subcooled liquid. By exact antisymmetry in $(i, j)$, the term enters strictly conservatively on the right-hand side of the implicit energy equation (with fixed-point under-relaxation in the outer SIMPLE iterations), preserving the diagonally dominant M-matrix, exact mass ($< 10^{-12}$) and energy ($< 10^{-11}$) conservation, 2×2 symmetry, and identical reduction to single-phase flow when $\bar{\alpha}_g = 0$.

## 6. Spacer Grid Modeling (Wave 1)

### 6.1 Count-First Axial Distribution, End Distances, and Grid-Aligned Axial Mesh
Spacer-grid configuration follows a strict count-first specification ($N = n_{\text{grids}} \ge 0$):
- When $N = 0$ (bare bundle), **no** spacer grids are inserted, $K_{\text{grid}, n, i} = 0$, and the axial mesh remains uniform with $N_z$ volumes.
- When $N \ge 1$, axial center elevations $\{z_{c,k}\}_{k=0}^{N-1} \subset [0, H]$ are determined by `spacing_mode`:
  1. **Equal spacing (`spacing_mode = "uniform"`, default)** with end-to-bundle-end distances $d_{\text{bot}} \ge 0$ (`bottom_end_distance`, from $z = 0$ to Grid 1 center) and $d_{\text{top}} \ge 0$ (`top_end_distance`, from Grid $N$ center to $z = H$):
     - Default end distances (when omitted): $d_{\text{bot}} = d_{\text{top}} = H / (N + 1)$.
     - For $N = 1$: $z_{c,0} = d_{\text{bot}}$ if only $d_{\text{bot}}$ is given, $H - d_{\text{top}}$ if only $d_{\text{top}}$ is given, or $\frac{1}{2}[d_{\text{bot}} + (H - d_{\text{top}})]$ when both are given ($d_{\text{bot}} + d_{\text{top}} \le H$).
     - For $N \ge 2$ (requiring $d_{\text{bot}} + d_{\text{top}} < H$):
       $$\Delta z_{\text{span}} = \frac{(H - d_{\text{top}}) - d_{\text{bot}}}{N - 1}, \qquad z_{c,k} = d_{\text{bot}} + k\,\Delta z_{\text{span}} \quad (k = 0, \dots, N-1)$$
       which satisfies $z_{c,0} = d_{\text{bot}}$, $H - z_{c,N-1} = d_{\text{top}}$, and reduces identically to $z_{c,k} = (k+1)H/(N+1)$ when $d_{\text{bot}} = d_{\text{top}} = H/(N+1)$.
  2. **Individual positions (`spacing_mode = "individual"`):** each grid $k$ specifies its own elevation $z_{c,k}$ (or bottom face $z_{\text{bot},k}$), with implied end distances $d_{\text{bot}} = z_{c,0}$ and $d_{\text{top}} = H - z_{c,N-1}$ and arbitrary inter-grid pitches $\Delta z_k = z_{c,k} - z_{c,k-1}$.
- Each grid of strap height $L_{s,k} > 0$ and center elevation $z_{c,k}$ occupies the exact interval $[z_{\text{bot},k}, z_{\text{top},k}] = [\max(0, z_{c,k} - L_{s,k}/2), \min(H, z_{c,k} + L_{s,k}/2)]$ (with edge snapping at $0$ and $H$ to avoid degenerate volumes $< 5\text{ mm}$ and explicit rejection of overlaps $z_{\text{top},k} > z_{\text{bot},k+1}$). Each grid forms exactly 1 axial volume in the mesh, and the bare spans between grids are subdivided proportionally to the target spacing $\Delta z_{\text{target}} = H / N_z$.
- **Uniform vs. individual grid definitions (`definition_mode`):**
  - `definition_mode = "uniform"` (default): all $N$ grids share the same constructive type, pressure-loss model, dimensions, and mixing parameters.
  - `definition_mode = "individual"`: each grid $k \in \{0, \dots, N-1\}$ independently defines its own constructive type (`nmv`/`simple`/`support` without vanes, `ifm` mixing-only, or `mv` structural with mixing vanes), pressure-loss model (heterogeneous loss models across axial stations are natively compiled per cell into SoA), geometry, and mixing parameters.

### 6.2 Localized Pressure Loss ($K_{\text{grid}, n, i}$) and File-Backed YAML Grid Presets
All standard geometric characteristics of spacer grids (strap thicknesses and heights, vane dimensions, element and form drag coefficients according to Chun & Oh 1998 and In et al. 2002, correlation constants, and individual grid templates) reside in the modular database `src/pysubchannel/data/spacer_grids.yaml`, complemented by the peer-reviewed experimental/CFD benchmark dataset `src/pysubchannel/data/spacer_grid_dataset.csv` and literature catalog `src/pysubchannel/data/pwr_spacer_grid_literature_catalog.csv`. Axial spacer-grid distribution presets are **never hardcoded** in source code: built-in presets are loaded dynamically from individual YAML files in `src/pysubchannel/data/spacer_grid_presets/` (`uniform_mv.yaml`, `vera_17x17.yaml`, `beavrs_17x17.yaml`, `psbt_b5.yaml`), and custom user-saved distributions are stored and discovered dynamically as YAML files in the dedicated user presets directory (`~/.pysubchannel/spacer_grid_presets/` or `PYSUBCHANNEL_USER_GRID_PRESETS_DIR`).

#### Direct Loss Contract (`loss_model = "direct"`)
The legacy single mid-plane shortcut (`legacy_mid` / `k_grid_mid`) is removed. Whenever `loss_model = "direct"` is chosen for a grid (uniformly or individually) without inheriting `k_loss` from a preset or template, an explicit non-negative `k_loss` value is **mandatory**; when any mechanistic or empirical loss model (`rehme`, `detailed_geometric`, `chun_oh_in`, `in_2002_vane`, `idelchik`, `cigarini_donne`, `ctf_paik`) is selected, `k_loss` is unused and $K_{\text{eff}, n, i}$ is evaluated strictly from the grid geometry and flow state.

#### Geometric Blockage & Vane-Presence Invariant
A spacer grid is classified as **vaned** (`has_vanes = True`) if and only if its vane angle $\theta_v > 0$, its vane drag type is not `"none"`, and it has positive projected vane area ($\varepsilon_{\text{vane}} > 0$ or $N_v A_{\text{blade}} > 0$). When a grid has **no vanes** (`has_vanes = False`, including `vane_pattern = "none"` selected at bank/preset level or $\theta_v = 0$):
- Projected vane blockage is strictly $\varepsilon_{\text{vane}, i} = 0$;
- Vane form drag is strictly $K_{\text{form}}^{\text{mix}} = 0$;
- Directed swirl coefficient is strictly $C_{\text{vane}, 0} = 0$;
- The YHL vane enhancement factor is strictly $1.0$;
- Post-grid mixing enhancement does not apply a mixing-vane $\Delta\beta_{\text{mv}}$ or vane swirl decay length, reducing to zero (or structural wake baseline when `angle_dependent` is selected).

When actual strap thickness $t_s > 0$ is provided on a square bundle of pitch $P$ and wall distance $w_{\text{dist}}$, the per-subchannel strap projected blockage $\varepsilon_{\text{strap}, i} = A_{s,\text{strap}, i} / A_{0, i}$ and wetted area ratio $A_{f, i} / A_{0, i}$ are computed from the exact geometry and respected across **all** geometric pressure-loss models (`rehme`, `detailed_geometric`, `chun_oh_in`, `idelchik`, `cigarini_donne`, `ctf_paik`, `in_2002_vane`):
- Interior: $A_{s,\text{strap}} = 2 P t_s - t_s^2$, $A_f = 4(P - t_s)L$;
- Edge (with outer strap): $A_{s,\text{strap}} = (P + w_{\text{dist}})t_s - t_s^2$, $A_f = (2 w_{\text{dist}} + P - 2 t_s)L$;
- Corner: $A_{s,\text{strap}} = 2 w_{\text{dist}} t_s - t_s^2$, $A_f = 2(w_{\text{dist}} - t_s)L$.

In axial volume $n$ occupied by grid $k$, the effective localized loss coefficient $K_{\text{eff}, n, i}$ supports eight selectable formulations per grid:
1. **Direct (`direct`):** $K_{\text{eff}, n, i} = K_{\text{loss}, k, i}$ (uniform scalar or differentiated per subchannel).
2. **Rehme (1973) (`rehme`):** from the effective projected blockage ratio $\varepsilon_{k,i} \in [0, 0.9)$ (computed from exact strap/component/vane dimensions when `strap_thickness` is provided, or `blockage_ratio` otherwise) and local Reynolds number $\text{Re}_{n,i} = |\dot{m}_{\text{mid}}| D_{h,i} / (A_i \mu_{\text{mid}})$,
   $$C_v(\text{Re}) = \min\!\left(20.0,\; 3.5 + 73.14\,\text{Re}^{-0.264} + 2.79 \times 10^{10}\,\text{Re}^{-2.79}\right), \qquad K_{\text{Rehme}, n, i} = C_v(\text{Re}_{n,i})\,\varepsilon_{k,i}^2$$
   with $\text{Re} \ge 10^3$ when evaluating $C_v$.
3. **Simplified Geometric Decomposition (`detailed_geometric`):** static sum $(C_{d,\text{strap}}\varepsilon_{\text{strap},i} + C_{d,\text{spring}}\varepsilon_{\text{spring}} + C_{d,\text{vane}}\varepsilon_{\text{vane},i})/(1-\varepsilon_{\text{tot},i})^2 + f_{\text{strap}}(L/D_{h,i})\varepsilon_{\text{strap},i}/(1-\varepsilon_{\text{tot},i})^2$, respecting `strap_thickness` and zeroing $\varepsilon_{\text{vane},i}$ for no-vane grids.
4. **Full Mechanistic Model — Chun & Oh (1998) and In et al. (2002) (`chun_oh_in`):** based on the hydraulic force balance using the exact projected and wetted areas of each structural element of the grid (straps of thickness $t_s$ and height $L$, springs, *dimples*, welds, and mixing vanes) and dynamic dependence on the local Reynolds number $\text{Re} = U_0 D_h / \nu$ and strap-height Reynolds number $\text{Re}_L = U_0 L / \nu$:
   $$\Delta p = K\,\frac{\rho U_0^2}{2}, \qquad K = K_{\text{form}}^{\text{grid}} + K_{\text{fric}}^{\text{grid}} + K_{\text{fric}}^{\text{bundle}} + K_{\text{form}}^{\text{mix}}$$
   - **Structural form loss ($K_{\text{form}}^{\text{grid}}$):** with element blockage ratio $\varepsilon_m = A_{s,m}/A_0$ and total structural blockage $\varepsilon = \min(0.85, \sum_m \varepsilon_m)$:
     - Component-sum mode (`chun_oh_form_mode="component_sum"`, default):
       $$K_{\text{form}}^{\text{grid}} = \sum_{m} \frac{C_{d,m}\,\varepsilon_m}{(1 - \varepsilon_m)^2}$$
       with $C_{d,m}$ read from `spacer_grids.yaml` (Chun & Oh, 1998; In et al., 2002): straight strap $0.90$, rounded strap $0.45$, horizontal spring $0.45$, vertical spring $1.20$, horizontal dimple $0.45$, oval dimple $0.76$, upstream weld $1.17$, downstream weld $0.42$.
     - Semi-empirical In et al. (2002) mode (`chun_oh_form_mode="in_reynolds"`, $3\times 10^4 < \text{Re} < 10^5$):
       $$C_{d,g}(\text{Re}) = 2.75 - 0.27\log_{10}(\text{Re}), \qquad K_{\text{form}}^{\text{grid}} = \frac{C_{d,g}(\text{Re})\,\varepsilon}{(1 - \varepsilon)^2}$$
   - For mixing vanes of blade area $A_{\text{blade}}$, angle $\theta_v$, and multiplicity $N_v$ per subchannel, $A_v = N_v A_{\text{blade}}\sin\theta_v$ and $\varepsilon_v = A_v / A_0$.
   - **Boundary-layer friction on the straps ($K_{\text{fric}}^{\text{grid}}$, Eq. A.4–A.6):** flat plate with laminar $\to$ turbulent transition at $\text{Re}_{L,\text{crit}} = 30\,000$ ($L_t = L\min(1, \text{Re}_{L,\text{crit}}/\text{Re}_L)$, $\text{Re}_{L_t} = \min(\text{Re}_L, \text{Re}_{L,\text{crit}})$):
     $$C_{f,\text{lam}} = \frac{1.328}{\sqrt{\text{Re}_{L_t}}}, \qquad C_{f,\text{tur}} = \frac{0.455}{\left(\log_{10}\text{Re}_L\right)^{2.58}}, \qquad K_{\text{fric}}^{\text{grid}} = \left(C_{f,\text{lam}}\frac{L_t}{L} + \frac{\max[C_{f,\text{tur}}(L - L_t), 0]}{L}\right)\frac{A_f / A_0}{(1 - \varepsilon)^2}$$
   - **Accelerated rod-bundle friction inside the grid ($K_{\text{fric}}^{\text{bundle}}$, Eq. A.7–A.9):** with $\lambda(\text{Re}) = 0.184\,\text{Re}^{-0.2}$ for $\text{Re} > 3\times 10^4$, $0.316\,\text{Re}^{-0.25}$ for $2300 \le \text{Re} \le 3\times 10^4$, and $64/\text{Re}$ for $\text{Re} < 2300$:
     $$K_{\text{fric}}^{\text{bundle}} = \frac{\lambda(\text{Re})\,(L / D_h)}{(1 - \varepsilon)^2}$$
     In the subchannel solver (where bare friction $\lambda_{\text{solver}}(\text{Re})\,L/D_h$ is already included in the cell axial momentum equation), only the **contraction excess** $\Delta K_{\text{fric}}^{\text{bundle}} = K_{\text{fric}}^{\text{bundle}} - \lambda_{\text{solver}}(\text{Re})\,(L/D_h)$ is added (avoiding double counting), so that the total cell loss reproduces Eq. (A.2) exactly.
   - **Mixing-device form loss ($K_{\text{form}}^{\text{mix}}$, Eq. A.10 & Table A.1):**
     $$K_{\text{form}}^{\text{mix}} = C_{dm}\,\frac{A_v}{A_0}$$
     with $C_{dm} = 1.17$ (Chun & Oh, 1998 — *split* vanes AS) or $C_{dm} = 0.72$ (In et al., 2002 — 22° vanes / ASC), read from `spacer_grids.yaml` ($0$ when `has_vanes = False`).
5. **Idel'chik (1986) (`idelchik`):** geometric orifice contraction-expansion loss $K = \left[\left(\sqrt{0.5\,\varepsilon_{k,i}} + \varepsilon_{k,i}\right)/(1 - \varepsilon_{k,i})\right]^2$.
6. **Cigarini–Donne (1988) (`cigarini_donne`):** bounded Rehme correlation $K = \min\!\left(C_v(\text{Re})\,\varepsilon_{k,i}^2,\; 2.0\right)$.
7. **CTF / Paik (`ctf_paik`):** $K = \min\!\left(20.0,\; 196.0\,\text{Re}^{-0.333}\right)\,\varepsilon_{k,i}^2$.
8. **In et al. (2002) Vaned (`in_2002_vane`):** compact empirical-mechanistic formulation using structural blockage $\varepsilon$, vane area ratio $\varepsilon_v$, vane angle $\theta_v$, strap height $L$, and local $\text{Re}$:
   $$K = \frac{1.32\,\varepsilon + 1.15\,\varepsilon_v (\tan\theta_v)^{1.15} + \left(2.2\,C_{f,\text{tur}}(\text{Re}_L) + 0.184\,\text{Re}^{-0.20}\right)(L/D_h)}{(1 - \varepsilon)^2}$$
   (with bare rod friction $\lambda_{\text{solver}}\,L/D_h$ subtracted in the solver to avoid double counting, and vane term identically $0$ when $\theta_v = 0$ or `has_vanes = False`).

In the axial momentum kernel, $K_{\text{eff}, n, i} = K_{\text{grid}, n, i} + C_v(\text{Re}_{n,i})\,\varepsilon_{\text{Rehme}, n, i}^2 + K_{\text{dynamic}, n, i}(\text{Re}_{n,i}, \text{Re}_{L,n,i})$ is added, multiplied by $\phi_{\text{grid}}^2$ in two-phase flow.

### 6.3 Turbulent Mixing Enhancement and Axial Decay ($\beta_{\text{eff}}$)
Downstream of each grid $k$ ($z_{\text{mid}, n} \ge z_{\text{top},k}$, $\Delta z_k = z_{\text{mid},n} - z_{\text{top},k}$), with $D_{h,g} = \frac{1}{2}(D_{h,\text{from}[g]} + D_{h,\text{to}[g]})$, three models selectable via `mixing_decay_model` are supported:
1. **Classic Exponential (`exponential`, default):**
   $$\Delta\beta_{k}(n, g) = \Delta\beta_{0,k} \exp\!\left(-\frac{\Delta z_k}{\lambda_{\text{mix},k}\,D_{h,g}}\right)$$
   When `has_vanes = False` and `delta_beta_mv` is not explicitly forced for a no-vane structural grid, $\Delta\beta_{0,k} = 0$.
2. **Yang & Chung (1996b) — Post-grid turbulence correlation (`yang_chung_1996`):**
   $$\Delta\beta_{k}(n, g) = \Delta\beta_{0,k} \exp\!\left(-c_{\text{YC}}\left(\frac{\Delta z_k}{D_{h,g}} + z_{0,\text{YC}}\right)\right)$$
   with $c_{\text{YC}} = 0.387$ and $z_{0,\text{YC}} = 0.57$ (read from `spacer_grids.yaml`), capturing the rapid turbulence decay over the first $10\text{–}15\,D_h$ verified by LDV in Yang & Chung (1996b).
3. **Geometry- and Angle-Dependent Mixing & Swirl Decay (`angle_dependent`, Tas-Koehler 2020 / Navarro & Santos 2009 / Busco-Xiong 2020):**
   Derives both the initial intensity and axial decay rate directly from the grid's actual vane angle $\theta_v$, projected vane area $\varepsilon_v$, and structural blockage $\varepsilon$:
   - **No-vane structural grid (`has_vanes = False` or $\theta_v \le 0.1^\circ$):**
     $$k_{\text{dec}} = 0.29\;D_h^{-1}\;(\lambda \approx 3.45\,D_h), \qquad \Delta\beta_{0,\text{nmv}} = 0.045\,\varepsilon^2, \qquad C_{\text{vane},0} = 0$$
   - **Mixing-vane grid (`has_vanes = True`, $\theta_v > 0.1^\circ$):**
     $$SFI_0(\theta_v) = \text{clip}\!\left(0.12 + 0.48\sin\theta_v - 0.08\max\!\left(0, \frac{\theta_v^\circ - 33}{7}\right)^2,\; 0.14,\; 0.44\right)$$
     $$k_{\text{dec}}(\theta_v) = \max\!\left(0.03,\; 0.092 + 0.0030\,(\theta_v^\circ - 15)\right)\;D_h^{-1}$$
     $$\Delta\beta_k(n, g) = \Delta\beta_{0,k}\,\exp\!\left(-k_{\text{dec}}(\theta_v)\,\frac{\Delta z_k}{D_{h,g}}\right)$$
     with $\Delta\beta_{0,k} = \Delta\beta_{\text{mv}}$ if explicitly set $> 0$, or geometrically scaled $\Delta\beta_{0,k} = 0.08\,SFI_0(\theta_v)\,(\varepsilon_v / 0.14)$ otherwise.

Combination across multiple grids uses $\beta_{\text{eff}}(n, g) = \beta_{\text{bare}} + \mathcal{S}_k\big[\Delta\beta_k(n, g)\big]$, where $\mathcal{S}_k \in \{\text{max}, \text{nearest}, \text{sum}\}$.

### 6.4 Mixing-Vane Directed Crossflow (Split-Vane) and Secondary-Flow Decay ($SF$)
Each grid with mixing vanes defines a per-gap orientation pattern $s_{\text{vane}, k, g} \in [-1, +1]$ (`none`, `checkerboard_swirl`, `uniform_x`, `uniform_y`, or custom vector $(N_{\text{gap}},)$). In the canonical `checkerboard_swirl` pattern over interior gaps, $s_x(i_x, i_y) = (-1)^{i_x + i_y}$ and $s_y(i_x, i_y) = -(-1)^{i_x + i_y}$, guaranteeing zero net divergence in every interior subchannel. The directed coefficient with single-exponential or two-scale axial decay (rapid near-field *crossflow* $\lambda_{\text{near}}$ + far-field vortex/*swirl* $\lambda_{\text{vane}}$) is:
$$f_{\text{decay},k}(\Delta z_k, D_{h,g}) = w_{\text{near},k}\exp\!\left(-\frac{\Delta z_k}{\lambda_{\text{near},k}\,D_{h,g}}\right) + (1 - w_{\text{near},k})\exp\!\left(-\frac{\Delta z_k}{\lambda_{\text{vane},k}\,D_{h,g}}\right)$$
$$C_{\text{vane}}(n, g) = \mathcal{S}_k\!\left[s_{\text{vane},k,g}\,C_{\text{vane},0,k}\,f_{\text{decay},k}(\Delta z_k, D_{h,g})\right]$$
reducing exactly to single-exponential decay when $w_{\text{near},k} = 0$. The reference secondary-flow value stored in `spacer_grids.yaml` refers to the *split-vane* AS grid:
- **Swirl-dominated AS grid (Karoutas et al., 1995, NURETH-7):** $SF_0 = 0.2182$, $\lambda_{\text{vane}} = 15.09\,D_h$.

For quantitative validation against LDV/PIV measurements, the **Plane-Averaged Secondary Flow Index ($SF$)** is defined as:
$$SF_{\text{sub}}(z_n) = \frac{\sum_{g \in \mathcal{G}_{\text{eval}}} s_g \left|v_{\text{lat}, n, g}\right|}{\sum_{g \in \mathcal{G}_{\text{eval}}} s_g \bar{u}_{\text{ax}, n, g}}, \qquad v_{\text{lat}, n, g} = \frac{w'_{n+1, g}}{\bar{\rho}_{n+1, g}\,s_g}$$
Two coupling modes are selectable via `SolverConfig.vane_crossflow_mode`:
1. **`momentum` (default, conservative via SIMPLE):** defines $C_{\text{vane}}(n, g)$ as the dimensionless target lateral deflection ratio ($v_{\text{vane}} / u_{\text{ax}}$, with $C_{\text{vane},0} = 2\,\varepsilon_{\text{vane}}\sin\theta_v\cos\theta_v$ by default) and $w'_{\text{vane}, n, g} = C_{\text{vane}}(n, g)\,\bar{G}_{g, n+1}\,s_g$, adding to the RHS of the discrete lateral momentum equation of gap $g$ (Section 3.4) the consistent convective-impulse + vane-drag-equilibrium term:
   $$F_{\text{vane}, g, n} = \left(a_{\text{inert}, g, n} + a_{\text{fric}, g, n}\right) w'_{\text{vane}, n, g} - \frac{u_{\text{prev}, g, n}}{\Delta z_n}\,w'_{\text{vane}, n-1, g}$$
   In the limit of zero transverse gradient ($\Delta P = 0$), the decomposition $\tilde{w}' = w' - w'_{\text{vane}}$ eliminates the artificial inertial lag of the axial mesh and reproduces exactly $w'_g(z) = C_{\text{vane}}(z)\,\bar{G}_g\,s_g$ starting at the top face of the grid ($z = z_{\text{top}}$), while the pressure-induced deviation $\tilde{w}'$ fully obeys the SIMPLE equation and enforces exact continuity in every volume ($< 10^{-12}$).
2. **`thermal` (didactic, directed thermal exchange without modifying $P'$):** decomposes $C_{\text{vane}}$ in the preprocessing layer into its divergence-free projection $C_{\text{swirl}}$ ($\sum_{g \in \mathcal{G}(i)} S_{i,g}\,C_{\text{swirl}, g} = 0$) and residual component $C_{\text{disp}} = C_{\text{vane}} - C_{\text{swirl}}$, applying directional swirl advection $w'_{\text{swirl}, g} = C_{\text{swirl}}(n, g)\,\bar{G}_g s_g$ and symmetric dispersion $\frac{1}{2}|C_{\text{disp}}|\,\bar{G}_g s_g$ in the implicit energy equation, strictly preserving diagonal dominance, uniform enthalpy, and global energy balance ($< 10^{-11}$).

### 6.5 Convective HTC Enhancement — Yao, Hochreiter & Leech (1982)
Downstream of each grid $k$, the single-phase Dittus-Boelter convective coefficient on the rod is multiplied by the precompiled factor `htc_grid_mult(n_z, n_ch)` before applying the Thom (1965) nucleate-boiling cap:
$$\frac{\text{Nu}_k(n, i)}{\text{Nu}_0} = \left[1 + 5.55\,\varepsilon_{k,i}^2 \exp\!\left(-0.13\,\frac{\Delta z_k}{D_{h,i}}\right)\right] \left[1 + \varepsilon_{\text{vane}, k, i}^2 \tan^2(\theta_{v,k}) \exp\!\left(-0.34\,\frac{\Delta z_k}{D_{h,i}}\right)\right]^{0.4}$$
combined across grids by the same operator $\mathcal{S}_k$ (reducing exactly to $1.0$ without grids).

### 6.6 Spacer Factor in CHF (W-3) — Tong (1972)
The effective critical heat flux in each heated volume is $q''_{\text{CHF,eff}} = F_s\,q''_{\text{CHF,W3}}$, where the Tong spacer factor ($F_s \ge 1$) as a function of mass flux $G_M = |G| \times 737.3381 \times 10^{-6}\;[\text{Mlbm}/(\text{hr}\cdot\text{ft}^2)]$ and the effective thermal diffusion coefficient $\text{TDC}_{\text{eff}}$ of the upstream grid (adjusted by the local grid spacing $g_{sp}$ relative to $0.6604\text{ m} = 26\text{ in}$) is:
$$F_s = \begin{cases} 1.0 + 0.03\,G_M \left(\dfrac{\text{TDC}_{\text{eff}}}{0.019}\right)^{0.35} & \text{if } \text{TDC}_{\text{eff}} > 0 \\ 1.0 & \text{otherwise} \end{cases}$$
An optional explicit multiplier `f_chf_override > 0` in `SpacerGridSpec` directly overrides $F_s$ for parametric and optimization studies.

## 7. Thermophysical Properties (IAPWS-IF97)
2D table $(P, h)$ for liquid properties ($\rho, T, \mu, k, c_p$) and 1D saturation curves as a function of $P$ ($T_{sat}, h_f, h_g, \rho_f, \rho_g, \mu_f, \mu_g, \sigma$), queried in $O(1)$ time inside `@njit` kernels, with binary `.npz` caching (`save_npz`/`load_npz`) for fast loading.

## 8. Primary Reference Benchmarks

### 8.1 OECD/NRC NUPEC PSBT (Rubin et al., 2010; NEA/NSC/DOC(2012)1)
Primary references: **Rubin et al. (2010, Vol. I, NEA/NSC/DOC(2012)1)**, **Rubin (2011)**, and **Avramova, Rubin & Utsuno (2013)**.
- **Exercise 1 (Single Subchannels S1–S4 — Volume I, Table 13):** $L = 1.555\text{ m}$, measured at $z = 1.400\text{ m}$ (for S1, reference cases 1.2211, 1.2223, and 1.2237). In the single-subchannel experimental apparatus, gaps along the insulating shroud increase the flow area and wetted perimeter relative to the nominal interior cell of a bundle ($p^2 - \pi D^2/4 = 87.878\text{ mm}^2$):
  - **S1 (Typical central, 4×1/4 heated):** $A = 107.098 \times 10^{-6}\text{ m}^2$, $P_h = 29.845 \times 10^{-3}\text{ m}$, $P_w = 54.645 \times 10^{-3}\text{ m}$ ($D_h = 7.8395 \times 10^{-3}\text{ m}$).
  - **S2 (Central with guide tube, 3×1/4 heated):** $A = 107.098 \times 10^{-6}\text{ m}^2$, $P_h = 22.384 \times 10^{-3}\text{ m}$, $P_w = 54.645 \times 10^{-3}\text{ m}$.
  - **S3 (Side, 2×1/4 heated):** $A = 68.464 \times 10^{-6}\text{ m}^2$, $P_h = 14.923 \times 10^{-3}\text{ m}$, $P_w = 44.923 \times 10^{-3}\text{ m}$.
  - **S4 (Corner, 1×1/4 heated):** $A = 42.592 \times 10^{-6}\text{ m}^2$, $P_h = 7.461 \times 10^{-3}\text{ m}$, $P_w = 33.161 \times 10^{-3}\text{ m}$.
  > **Audit note (S3/S4 $P_w$):** `src/pysubchannel/benchmarks/psbt.py` and the frozen `v0.4.0` baseline use $P_w = 44.923\text{ mm}$ (S3) and $33.161\text{ mm}$ (S4) to maintain zero regression. The compiled summary `nupec_psbt_benchmark_reference_data.md` reports $43.323\text{ mm}$ (S3, $D_h = 6.321\text{ mm}$) and $32.261\text{ mm}$ (S4, $D_h = 5.281\text{ mm}$) for direct cross-checking against the original Table 13 of Volume I.
- **Exercise 2 (5×5 Bundle B5, B6, B7):** 25 positions ($5\times 5$, 36 subchannels, 60 gaps), square shroud $64.9\text{ mm}$ (`wall_distance = 7.25 mm`), $P = 12.60\text{ mm}$, $D = 9.50\text{ mm}$ (B7 with central tube $D_{\text{gt}} = 12.24\text{ mm}$), $L = 3.658\text{ m}$, Type A radial distribution (B5/B6: 3×3 inner = 1.00, 16 peripheral = 0.85) or Type B (B7), 17 spacer grids (7 MV $K=1.0$, 2 NMV $K=0.7$, 8 simple $K=0.4$) modeled via `SpacerGridSpec`, and measurement in the 4 central subchannels at $z = 2.216, 2.669, 3.177\text{ m}$ (Run 5.1121, $\alpha_{\text{exp}} = 0.1791$).

### 8.2 PWR 17×17 Benchmarks and Reference Vaned Grid

#### 8.2.1 VERA 17×17 — Westinghouse Standard (Godfrey, 2014, CASL-U-2012-0131-004)
Preset `vera_17x17` in `assemblies.yaml`, `materials.yaml`, `spacer_grids.yaml`, and `examples/bundles/vera_17x17.yaml` (based on VERA Progression Problems #3 and #6 — Watts Bar Unit 1):

| Parameter (SI / Nominal) | **VERA 17×17 (Standard)** |
|---|---|
| Lattice / Rods + GT + IT | $17\times 17$ (264 + 24 + 1 at `[8, 8]`) |
| Assembly pitch $P_{\text{assy}}$ / `wall_distance` | $215.00\text{ mm}$ / $6.70\text{ mm}$ |
| Rod pitch $P$ | $12.60\text{ mm}$ |
| Outer rod diameter $D_{\text{rod}}$ / GT $D_{\text{gt}}$ | $9.50\text{ mm}$ / $12.04\text{ mm}$ (IT: $12.10\text{ mm}$) |
| $\text{UO}_2$ pellet ($r_{\text{fuel}}$) / Cladding ($r_{ci}$, $r_{co}$) | $4.096\text{ mm}$ / $4.180\text{ mm}$, $4.750\text{ mm}$ |
| Active length ($H$) | $3.6576\text{ m}$ ($365.76\text{ cm}$) |
| $\text{UO}_2$ density (`uo2_vera`) / Cladding | $10\,257\text{ kg/m}^3$ ($p=0.06414$) / Zircaloy-4 |
| Gap conductance ($h_{\text{gap}}$) | $5678.3\text{ W/(m}^2\cdot\text{K)}$ |
| Active spacer grids in heated length | 7 (1 Inconel-718 $38.66\text{ mm}$ + 6 Zry-4 MV $38.10\text{ mm}$; Grid 8 in upper plenum) |
| HFP conditions (Problem #6) | $17.67\text{ MW}_{\text{th}}$, $85.968\text{ kg/s}$, $15.513\text{ MPa}$, $565.0\text{ K}$ |

#### 8.2.2 BEAVRS 17×17 — Westinghouse OFA (Horelik et al., 2016, Rev. 2.0)
Preset `beavrs_17x17` in `assemblies.yaml`, `materials.yaml`, `spacer_grids.yaml`, `examples/bundles/beavrs_17x17.yaml`, and `examples/full_core/core_beavrs_*.yaml` (4-loop commercial core, 193 OFA assemblies):

| Parameter (SI / Nominal) | **BEAVRS 17×17 (OFA)** |
|---|---|
| Lattice / Rods + GT + IT | $17\times 17$ (264 + 24 + 1 at `[8, 8]`) |
| Assembly pitch $P_{\text{assy}}$ / `wall_distance` | $215.0364\text{ mm}$ ($8.466\text{ in}$) / $6.7310\text{ mm}$ |
| Rod pitch $P$ | $12.5984\text{ mm}$ ($0.496\text{ in}$) |
| Outer rod diameter $D_{\text{rod}}$ / GT $D_{\text{gt}}$ | $9.144\text{ mm}$ / $12.0396\text{ mm}$ (IT: $12.0904\text{ mm}$) |
| $\text{UO}_2$ pellet ($r_{\text{fuel}}$) / Cladding ($r_{ci}$, $r_{co}$) | $3.9218\text{ mm}$ / $4.0005\text{ mm}$, $4.5720\text{ mm}$ |
| Active length ($H$) | $3.6576\text{ m}$ ($144.0\text{ in}$) |
| $\text{UO}_2$ density (`uo2_beavrs`) / Cladding | $10\,297\text{ kg/m}^3$ ($p=0.06049$) / Zircaloy-4 |
| Active spacer grids in heated length | 7 (1 Inconel-718 $33.5788\text{ mm}$ + 6 Zry-4 MV $57.15\text{ mm}$; Grid 8 $38.6588\text{ mm}$ in upper plenum) |
| HFP Cycle 1 conditions (193 assemblies) | $3411\text{ MW}_{\text{th}}$ ($17.6736\text{ MW}$/assy), $17\,185.6\text{ kg/s}$ ($89.045\text{ kg/s}$/assy), $15.513\text{ MPa}$, $566.48\text{ K}$ |

#### 8.2.3 Split-Vane AS Grid — Karoutas et al. (1995, NURETH-7)
Template `karoutas_1995_as` and geometry `karoutas_1995_5x5` maintained exclusively for verification of the mechanistic `chun_oh_in` model (Chun & Oh, 1998; In et al., 2002) and post-grid secondary-flow decay: $5\times 5$ bundle ($P = 12.70\text{ mm}$, $D = 9.53\text{ mm}$, `wall_distance = 8.395 mm`, straps $L = 40.0\text{ mm} \times t_s = 0.48\text{ mm}$, *split-vane* $25^\circ$, $A_{\text{blade}} = 32.4\times 10^{-6}\text{ m}^2$, $C_{dm} = 1.17$, $SF_0 = 0.2182$, $\lambda_{\text{vane}} = 15.09\,D_h$).

### 8.3 Planned Future Benchmark (Plate-Type Fuel) — COPHP (NPIC, Li et al., 2026)
The **COPHP** benchmark (*High-Parameter Plate-Type PWR*, Nuclear Power Institute of China — **Li et al., 2026, *Ann. Nucl. Energy* 226, 111895**) is recorded here as a future target for full-core multiphysics validation with **high quality and high local void fraction ($\alpha_{\text{out}} > 0.50$)**:
- **Scope:** two SMPWR core configurations (**COPHP-A**: 14 steady-state cases; **COPHP-B**: 18 steady-state cases), 6 distinct **parallel $\text{UO}_2$ plate** fuel assembly types ($\approx 7.7 \times 7.7\text{ cm}$), $T_{\text{in}} = 560.0\text{ K}$ ($286.85^\circ\text{C}$), $\bar{T}_{\text{cool}} = 309.15^\circ\text{C}$, $T_{\text{out}} = 326.54^\circ\text{C}$, **NEACRP-L-335** solid properties (**Finnemann et al., 1993**), and **IAPWS-IF97** water.
- **Physical relevance:** demonstrates the necessity of a multichannel solver with $\Delta P$-driven flow redistribution, a *drift-flux* model (vs. single-phase/single-channel HEM that errs by $> 1000\text{ pcm}$ and $> 5\%$ in PWE), and asymmetric conduction across both faces of the fuel plate.
- **Current status:** **no rod-bundle preset is created for COPHP**. Implementation requires (i) exact plate dimensions, isotopic densities, and loading maps from Part I (**Li et al., 2025**), and (ii) geometric/1D planar conduction extensions for rectangular channels and asymmetric fuel plates.

## 9. Mandatory Verification Criteria
1. **Global Conservation:** $|\sum_i \dot{m}_{i, N_z} - \sum_i \dot{m}_{i, 0}| / \dot{m}_{tot} < 10^{-12}$ and enthalpy balance error $< 10^{-11}$ (single-phase, two-phase, with grids/vanes in `momentum` and `thermal` modes, and in multi-scale cores with nozzles, partial/total blockages, and `uniform_pressure` mode).
2. **Perfect Symmetry:** In a 2×2 array or symmetric core with uniform power and without asymmetric vanes, $\max |w'_g| < 10^{-12}$.
3. **Exact Single-Phase, No-Grid, and No-Nozzle Reduction:** Below the NVG point, the two-phase solver reproduces the single-phase solution to machine precision; with an empty grid list and $K_{\text{inlet}} = K_{\text{outlet}} = 0$, all multipliers reduce identically to $0$ / $1$.

## 10. Multi-Scale Full Core, Nozzles, Blockages, and Spider — RCCA (Wave 3)

### 10.1 Multi-Scale Topology and Core Symmetry (`360°` and `1/4`)
An open-lattice PWR core is defined by a 2D grid of assembly positions $(a_y, a_x)$ with assembly pitch $P_{\text{assy}} \ge N_{\text{rods}} P_{\text{pin}}$ and inter-assembly gap $g_{\text{inter}} = P_{\text{assy}} - N_{\text{rods}} P_{\text{pin}}$. On the same `SubchannelGeometry` contract, each active assembly receives a selectable fidelity level:
1. **`lumped_1ch` (1 channel/assembly):**
   $$A_{\text{assy}} = P_{\text{assy}}^2 - N_{\text{fuel}} \frac{\pi}{4} D_{\text{rod}}^2 - N_{\text{gt}} \frac{\pi}{4} D_{\text{gt}}^2, \qquad P_{h,\text{assy}} = N_{\text{fuel}} \pi D_{\text{rod}}, \qquad P_{w,\text{assy}} = P_{h,\text{assy}} + N_{\text{gt}} \pi D_{\text{gt}} + P_{\text{baffle}}$$
2. **`lumped_4ch` (4 quadrants $2 \times 2$/assembly):** partitions area, perimeters, fuel rods, and guide tubes exactly across the four quadrants, preserving $\sum_{q=1}^4 A_q = A_{\text{assy}}$ and $\sum_{q=1}^4 P_{h,q} = P_{h,\text{assy}}$.
3. **`pin_by_pin` (pin-by-pin):** detailed mesh with all fuel rods and guide tubes in the assembly, with two configurable interface options between adjacent pin-by-pin assemblies:
   - **`shared` (CTF/SUBCHANFLOW default):** adjacent edge half-channels and the gap $g_{\text{inter}}$ merge into a single inter-assembly subchannel of width $w_{\text{shared}} = 2 w_{\text{edge}} + g_{\text{inter}}$ (avoiding ill-conditioned short gaps);
   - **`split` (verification):** each assembly retains its $(N_{\text{rods}} + 1)^2$ subchannels, connected by explicit inter-assembly gaps of width $s_g$ equal to the shared face length and distance $l_g = 2 w_{\text{edge}} + g_{\text{inter}}$.

In the **`quarter` (`1/4` core)** symmetry sector, the domain retains the upper-right quadrant around the central reflective symmetry axes ($P_{\text{wall}} = 0$, no gaps crossing the symmetry planes):
- For assemblies with **odd** $N_{\text{rods}}$ (e.g., Westinghouse $17 \times 17$, with even $N_{\text{rods}} + 1 = 18$), the symmetry planes coincide exactly with faces between subchannels (cutting the central row/column of rods in half, without generating half-subchannels).
- For assemblies with **even** $N_{\text{rods}}$ (e.g., $16 \times 16$), the central strip of subchannels along the axis is cut in half ($A \to A/2$, $P_w \to P_w/2$, $P_h \to P_h/2$, $q' \to q'/2$), preserving $D_h = 4A/P_w$ exactly.

### 10.2 Hydraulic Equivalence on *Coarse* Gaps and the *Zooming* Interface (2-way)
In *lumped* and monolithic 2-way *zooming* modes (where *coarse* channels connect directly to *coarse* channels or via a 1-to-$N$ interface to the fine edge subchannels of the hot assembly), lateral physics maintains dimensional consistency across scales via the SoA multipliers `gap_k_mult` ($\gamma_{K,g}$) and `gap_beta_mult` ($\gamma_{\beta,g}$):
- ***Fine–fine* gap:** $\gamma_{K,g} = 1.0$, $\gamma_{\beta,g} = 1.0$.
- ***Coarse–coarse* gap:** $s_g$ equals the sum of free passage widths along the shared face, $l_g$ equals the centroid-to-centroid distance, $\gamma_{K,g} = \max(1.0,\, l_g / P_{\text{pin}})$ (equivalent number of rod rows crossed), and $\gamma_{\beta,g} = \min(1.0,\, P_{\text{pin}} / l_g)$ (preserving the physical turbulent diffusivity $\varepsilon_M = \beta_{\text{pin}} \bar{u} P_{\text{pin}}$).
- ***Fine–coarse* gap (*zooming* interface):** each fine edge subchannel connects to the adjacent *coarse* channel with local free width $s_g$, true distance $l_g = \frac{1}{2} W_{\text{coarse}} + \frac{1}{2} w_{\text{fine}}$, $\gamma_{K,g} = \max(1.0,\, l_g / P_{\text{pin}})$, and $\gamma_{\beta,g} = \min(1.0,\, P_{\text{pin}} / l_g)$.

### 10.3 Lower and Upper Nozzles, Local Blockages (Partial/Total), and Spider (RCCA)
PySubchannel explicitly models localized losses for the **lower ($z = 0$) and upper ($z = H$) nozzles**, **partial or total local blockages** per assembly or per individual subchannel ($\varepsilon \in [0, 1]$), and the **effect of the control-rod cluster assembly (RCCA) spider position** at the fuel assembly outlet, precompiled into the SoA arrays `inlet_k_loss`, `outlet_k_loss` (`float64`) and `inlet_blocked`, `outlet_blocked` (`int8`):

1. **Local Blockage Pressure Loss (Idelchik / Borda-Carnot, $\varepsilon = A_{\text{blocked}}/A_0 \in [0, 1)$):**
   $$K_{\text{block}}(\varepsilon) = \frac{\varepsilon\,(0.5 + \varepsilon)}{(1 - \varepsilon)^2}$$
   satisfying $K_{\text{block}}(0) = 0$ identically and growing monotonically as $\varepsilon \to 1^-$. Values $\varepsilon \ge 1 - 10^{-6}$ flag a **total blockage** (`blocked = 1`).
2. **Lower Nozzle and Inlet Blockage ($z = 0$):**
   $$K_{\text{inlet},i} = K_{\text{base,in},i} + K_{\text{orifice},i} + K_{\text{block}}(\varepsilon_{\text{in},i}), \qquad \Delta P_{\text{inlet},i} = K_{\text{inlet},i}\,\frac{\dot{m}_{0,i}\,|\dot{m}_{0,i}|}{2\,\rho_{0,i}\,A_i^2}$$
   - If `inlet_blocked[i] == 1`: enforces $\dot{m}_{0,i} = 0$ exactly at the inlet plane ($n = 0$); downstream ($n \ge 0$), the blocked subchannel is physically re-fed by lateral crossflow $w'_g$ from unblocked neighbors, preserving exact mass and energy conservation.
3. **Upper Nozzle, Outlet Blockage, and Spider Position — RCCA ($z = H$):**
   For each assembly $a$ with fractional spider insertion $\text{ins}_a \in [0, 1]$ (`0.0` = ARO fully withdrawn; `1.0` = ARI fully inserted / seated on the upper nozzle) and proximity decay constant $\lambda_{\text{spider}} > 0$ (default $0.20$):
   $$f_{\text{spider}}(\text{ins}_a) = \begin{cases} 0 & \text{if } \text{ins}_a \le 0 \\ \dfrac{\exp\!\left(-(1 - \text{ins}_a)/\lambda_{\text{spider}}\right) - \exp(-1/\lambda_{\text{spider}})}{1 - \exp(-1/\lambda_{\text{spider}})} & \text{if } 0 < \text{ins}_a < 1 \\ 1 & \text{if } \text{ins}_a \ge 1 \end{cases}$$
   guaranteeing $f_{\text{spider}}(0) = 0$, $f_{\text{spider}}(1) = 1$, and smooth exponential decay as the spider is withdrawn from the upper nozzle. With combined effective blockage $\varepsilon_{\text{out,eff},i} = \min\!\big(1.0,\;\varepsilon_{\text{out},i} + f_{\text{spider}}(\text{ins}_{a(i)})\,w_{\text{spider},i}\,\varepsilon_{\text{spider,seated}}\big)$:
   $$K_{\text{outlet},i} = K_{\text{base,out},i} + K_{\text{block}}(\varepsilon_{\text{out,eff},i}) + f_{\text{spider}}(\text{ins}_{a(i)})\,w_{\text{spider},i}\,K_{\text{spider,seated}}$$
   where $w_{\text{spider},i} \ge 0$ is the spider spatial localization factor (`guide_tube_channels` concentrates the obstruction in subchannels adjacent to guide tubes/central hub in pin-by-pin mode; `uniform` distributes over the whole assembly).
   - In the top axial volume ($n = N_z - 1$), the upper-nozzle loss acts exclusively on the outlet mass flow rate $\dot{m}_{N_z,i}$:
     $$F_{\text{outlet},i} = \left(\frac{\phi^2_{\text{out},i}\,K_{\text{outlet},i}\,|\dot{m}_{N_z,i}|}{2\,\rho_{N_z,i}\,A_i}\right)\dot{m}_{N_z,i}, \qquad \phi^2_{\text{out},i} = 1 + x_{N_z,i}\left(\frac{\rho_f}{\rho_g} - 1\right)$$
     entering only on the diagonal of the axial momentum predictor (without spurious coupling to $\dot{m}_{N_z-1,i}$).
   - If `outlet_blocked[i] == 1` (total outlet blockage): enforces $\dot{m}_{N_z,i} = 0$ and $d_{\text{ax}}[N_z - 1, i] = 0$ in the SPD pressure-correction matrix $P'$, raising upstream pressure and forcing 100% of the flow to divert laterally through gaps into open subchannels before exiting.

### 10.4 Uniform-Pressure Lower Plenum (`inlet_bc_mode="uniform_pressure"`) and *Bypass* Channel
In addition to the classic `inlet_bc_mode="mass_flow"` mode (prescribed mass flow at $n = 0$), the solver supports **`uniform_pressure`** mode with prescribed total mass flow rate $\dot{m}_{\text{tot}} = \sum_i \dot{m}_{0,i}$ and equalization of lower-plenum pressure over all open inlet channels (`inlet_blocked[i] == 0`):
$$P_{\text{plenum,in},i} = P_{0,i} + K_{\text{inlet},i}\,\frac{\dot{m}_{0,i}\,|\dot{m}_{0,i}|}{2\,\rho_{0,i}\,A_i^2} = P_{\text{plenum,in}}$$
Iterative redistribution of the inlet mass flow conserves $\sum_i \dot{m}_{0,i} = \dot{m}_{\text{tot}}$ exactly at every outer SIMPLE iteration, automatically determining the flow split between hot assemblies, cold assemblies, assemblies with blockages/inserted spider, and the parallel ***bypass* channel** (connected only through the inlet and outlet plena, with $P_h = 0$ or optional gamma-heating fraction and $K_{\text{grid}} = 0$). The total core pressure drop (lower plenum → upper plenum) is:
$$\Delta P_{\text{core,plenum},i} = \left(P_{0,i} + \Delta P_{\text{inlet},i}\right) - P_{N_z,i}$$
reducing identically to $P_{0,i} - P_{N_z,i}$ when $K_{\text{inlet},i} = 0$.

### 10.5 Scalable 2-Level Linear Solver and Parallelism (`prange`)
For systems of $10^5\text{–}10^6+$ unknowns, the SPD pressure-correction system $P'$ is solved by **parallel matrix-free PCG (`prange`)** with a symmetric **2-level** preconditioner:
1. **Fine smoother (axial `Line-TDMA`):** solves the tridiagonal system in $z$ of each subchannel $i$ exactly in parallel (`prange(n_ch)`), eliminating axial stiffness.
2. **Coarse-space correction (aggregation by `coarse_group`):** projects the residual onto the assembly/block aggregated space ($A_c = R A P$), solves $A_c e_c = R r$, and prolongates $P e_c$, eliminating global inter-assembly pressure modes and scale jumps in *zooming*.
3. **Optional AMG (`pyamg`):** selectable via `SolverConfig.linear_solver = "pcg_pyamg"` (optional MIT dependency).
4. **Parallel multicolored energy solve:** plane-by-plane implicit Gauss-Seidel sweep in parallel over independent color classes of the lateral graph, preserving the M-matrix and global energy conservation ($< 10^{-11}$) exactly.

### 10.6 Heterogeneous Cores, Distinct Assemblies, and Anomalous Fuel (`v0.3.2`)
The multi-scale builder (`ReactorCoreBuilder`) optionally supports a **catalog of distinct fuel assembly types** (`CoreAssemblyTypeSpec`, distributed over the 2D core map via `assembly_type_map`) sharing the same vessel structural grid (same assembly pitch $P_{\text{assy}}$ and same active height $H$). All parameters are expressed exclusively in SI units (`float64`) and precompiled into the standard SoA contract `SubchannelGeometry` / `RodTopology`, preserving exact global mass conservation ($< 10^{-12}$), energy conservation ($< 10^{-11}$), and zero regression on homogeneous cores:

1. **Distinct Geometry per Assembly Type (Mixed Cores / LTAs):**
   Each assembly type $t$ may define its own `PWRAssembly` ($N_{\text{rods},t}$, $P_{\text{pin},t}$, $D_{\text{rod},t}$, $D_{\text{gt},t}$, and guide-tube map), subject to the geometric constraints $N_{\text{rods},t}\,P_{\text{pin},t} \le P_{\text{assy}}$ and $H_t = H$, with local edge channel width $w_{\text{edge},t} = \frac{1}{2} P_{\text{pin},t} + \frac{1}{2}(P_{\text{assy}} - N_{\text{rods},t} P_{\text{pin},t})$.
   - At a **`shared`** boundary between two adjacent `pin_by_pin` assemblies with the same edge partitioning, the shared subchannel $i$ accumulates area, perimeters, and the **area-weighted membership fraction** $f_{i,t} = A_{i,t} / A_i$ ($\sum_t f_{i,t} = 1$) exactly.
   - Between assemblies with incompatible lattices ($N_{\text{rods},t_1} \neq N_{\text{rods},t_2}$ or $P_{\text{pin},t_1} \neq P_{\text{pin},t_2}$), non-coincident faces remain connected by exact 1-to-$N$ lateral gaps via face-intersection sweeping.

2. **Local Swelling / Ballooning and Lateral Rod Bowing:**
   For anomalous-fuel studies, each assembly type accepts local per-pin overrides $(r_y, r_x)$:
   - **Swelling / ballooning:** local radius $R_p = \frac{1}{2} D_{p} > 0$ replacing the nominal diameter of pin $(r_y, r_x)$.
   - **Lateral bowing:** pin center displacement $(\Delta x_p, \Delta y_p)$ [m] from the nominal position $(x_{p,0}, y_{p,0})$, moving it to $(x_p, y_p) = (x_{p,0} + \Delta x_p,\, y_{p,0} + \Delta y_p)$.
   - **Exact Analytic Circle–Rectangle Intersection:** for each neighboring rectangular subchannel $B_k = [x_{0,k}, x_{1,k}] \times [y_{0,k}, y_{1,k}]$, the obstructed area $A_{\cap}(p, B_k)$ and contained arc length $L_{\cap}(p, B_k)$ are integrated analytically in closed form (exact antiderivative of $\sqrt{R_p^2 - x^2}$ and exact angular partitioning), guaranteeing to machine precision ($< 10^{-15}$):
     $$\sum_k A_{\cap}(p, B_k) = \pi R_p^2, \qquad \sum_k L_{\cap}(p, B_k) = 2\pi R_p$$
     Hence pure *bowing* conserves total flow area and total perimeter of the assembly exactly, transferring area from a compressed subchannel to the opposite expanded subchannel. The rod $\to$ subchannel $k$ power-split weight follows the exact angular fraction $w_{p \to k} = L_{\cap}(p, B_k) / (2\pi R_p)$ ($\sum_k w_{p \to k} = 1$).
   - **Exact Gap Width Under *Bowing* and Heterogeneous Diameters:** for any pair of adjacent pins $(a, b)$ bounding a fine gap, the free clearance is the minimum Euclidean surface-to-surface distance:
     $$s_g = \sqrt{(x_b - x_a)^2 + (y_b - y_a)^2} - (R_a + R_b) > s_{\min}$$
     with a strict geometric guard forbidding unphysical contact/interpenetration between pins ($s_g \le 10^{-5}\text{ m}$) or with the assembly boundary.

3. **Distinct Spacer Grids and Localized Axial Blockages per Assembly:**
   Each assembly type $t$ may have its own set of spacer grids $\mathcal{G}_t$ (elevations, heights, `direct`/`rehme`/`detailed_geometric` models, $K$ losses, vanes, TDC) and localized axial blockages (`LocalAxialBlockageSpec` over $[z_c - L_b/2,\, z_c + L_b/2]$ across the entire assembly or specific subchannels $(i_y, i_x)$, using Idelchik/Borda-Carnot $K_{\text{block}}(\varepsilon)$):
   - The core's shared axial mesh `z_nodes` aligns to the **union** of the faces of all grids and axial blockages across all active types (merging faces separated by less than $\delta_{\text{snap}} = 2\text{ mm}$ to prevent degenerate cells).
   - When a grid or blockage $g$ of type $t$ spans $m \ge 1$ contiguous axial volumes $n \in [n_1, n_2]$ with total thickness $L_g = \sum_{n=n_1}^{n_2} \Delta z_n$, its localized loss is distributed conservatively in proportion to $\Delta z_n / L_g$:
     $$K_{n,i}^{(t)} \mathrel{+}= K_{g,i}\,\frac{\Delta z_n}{L_g}, \qquad \sum_{n=n_1}^{n_2} K_{n,i}^{(t)} = K_{g,i}$$
   - In interior channels of an assembly of type $t$, $f_{i,t} = 1$ (100% exclusive effect of type-$t$ grids/blockages); in shared interface channels between distinct types, $K_{n,i}$, $\varepsilon^2_{n,i}$, $M_{\text{HTC},n,i}$, and $\text{TDC}_{n,i}$ combine convexly by the area weights $f_{i,t}$.

4. **Distinct Lower/Upper Nozzles and 1D Radial Conduction per Type:**
   - Each type $t$ may override base inlet losses/blockages ($K_{\text{in,base},t}, \varepsilon_{\text{in,base},t}$) and outlet losses/blockages ($K_{\text{out,base},t}, \varepsilon_{\text{out,base},t}$) — combined by $f_{i,t}$ on shared channels and summed with any *orificing*, point blockages, or RCCA spider.
   - Each type $t$ may provide its own `FuelRodSpec` ($r_{\text{fuel},t}, r_{\text{ci},t}, r_{\text{co},t}, h_{\text{gap},t}$), compiled into contiguous per-rod SoA arrays (`float64`, size $N_{\text{rods,tot}}$) for the `@njit(cache=True)` kernel `solve_core_fuel_rods`, preserving the exact surface heat flux $q'' = q' / (2\pi r_{\text{co},r})$ on rods of different diameters or degraded *gap* conductance.

---

## 11. Implicit Transient Formulation, 0D Point Kinetics, and Decay Heat (Wave 4, `v0.4.0`)

This section specifies the governing equations of the pre-CHF transient solver (`dt > 0`) introduced in **`v0.4.0`**. All quantities strictly use SI units (`m`, `kg`, `s`, `K`, `Pa`, `W`, `J`) and `float64` precision.

### 11.1 Fluid Conservation Equations (Implicit Backward Euler)

Over axial control volume $n \in \{0, \dots, N_z-1\}$ of subchannel $i$, with volume $V_{n,i} = A_i \Delta z_n$, adopting the same staggered-mesh alignment as Section 3 ($\rho_{i,n+1}, h_{i,n+1}, P_{i,n}$), the **Backward Euler** temporal discretization from step $t^k \to t^{k+1} = t^k + \Delta t$ is:

- **Mass Conservation:**
  $$V_{n,i}\frac{\rho_{i,n+1}^{k+1} - \rho_{i,n+1}^{k}}{\Delta t} + \dot{m}_{i,n+1}^{k+1} - \dot{m}_{i,n}^{k+1} + \Delta z_n \sum_{g \in \mathcal{G}(i)} S_{i,g} w'^{k+1}_{g,n+1} = 0$$

- **Energy Conservation (continuity-subtracted / Patankar-CTF form):**
  $$V_{n,i}\frac{\rho_{i,n+1}^{k+1} h_{i,n+1}^{k+1} - \rho_{i,n+1}^{k} h_{i,n+1}^{k}}{\Delta t} - V_{n,i}\frac{P_{i,n}^{k+1} - P_{i,n}^{k}}{\Delta t} + \dot{m}_{i,n+1}^{k+1} h_{i,n+1}^{k+1} - \dot{m}_{i,n}^{k+1} h_{i,n}^{k+1} + \Delta z_n \sum_{g \in \mathcal{G}(i)} S_{i,g}\left(w'^{k+1}_{g,n+1} h^{*,k+1}_{g,n+1} + q'^{T,k+1}_{g,n+1}\right) = q'_{\text{wall},i,n}\,\Delta z_n$$
  where $q'_{\text{wall},i,n}$ [$\text{W/m}$] is the linear heat rate effectively transferred from the rod surface to the coolant (plus any direct gamma heating $q'_{\gamma,i,n}$). To preserve the M-matrix property and prevent intermediate continuity residuals ($R_{\text{mass}} h_{i,n+1}$) from being amplified during outer SIMPLE iterations with compressibility stabilization (especially at small $\Delta t$), $h_{i,n+1}^{k+1}$ times the discrete continuity equation is subtracted inside the implicit Gauss-Seidel kernel, yielding the strictly non-negative diagonal:
  $$D_{n,i} = \max\!\left(\dot{m}_{i,n}^{k+1}, 0\right) + \frac{V_{n,i}\rho_{i,n+1}^k}{\Delta t} + \Delta z_n \sum_{g \in \mathcal{G}(i)} \left(w'^{T,\text{eff}}_{g,n+1} + \max\!\left(-S_{i,g} w'^{k+1}_{g,n+1}, 0\right)\right)$$
  At convergence ($\varepsilon_{\text{mass}} < 10^{-12}$), this form is algebraically identical to the conservative equation to machine precision ($\varepsilon_{\text{energy}} < 10^{-11}$).

- **Axial Momentum Conservation:** the transient inertial term is added to the left-hand side of Eq. 3.3:
  $$\Delta z_n \frac{\dot{m}_{i,n+1}^{k+1} - \dot{m}_{i,n+1}^{k}}{\Delta t} \quad [\text{N}]$$
  corresponding to $a_m \mathrel{+}= \Delta z_n / \Delta t$ and $\text{RHS}_m \mathrel{+}= (\Delta z_n / \Delta t)\dot{m}_{i,n+1}^{k}$.

- **Lateral Momentum Conservation (Gap $g$):** the transient inertial term is added to the left-hand side of Eq. 3.4:
  $$\frac{w'^{k+1}_{g,n+1} - w'^{k}_{g,n+1}}{\Delta t} \quad [\text{Pa}]$$
  corresponding to $a_w \mathrel{+}= 1 / \Delta t$ and $\text{RHS}_w \mathrel{+}= w'^{k}_{g,n+1} / \Delta t$.

- **Compressibility Stabilization in $P'$:** during outer iterations of the transient SIMPLE scheme (especially in two-phase depressurizations and small $\Delta t$), the following term is added to the diagonal of the SPD pressure-correction matrix $P'$:
  $$d_{\text{comp},n,i} = V_{n,i}\,\frac{\max(\partial\rho/\partial P,\,0)}{\Delta t}$$
  In the subcooled boiling regime ($\alpha > 10^{-6}$ with $h < h_f$), the safe *fallback* $\partial\rho/\partial P = \max\!\left((\partial\rho/\partial P)_{\text{liq}},\,(\partial\rho/\partial P)_{2\phi}\right)$ is used, avoiding zeroing out $d_{\text{comp},n,i}$. Final polishing runs in two stages: first the linear PCG tolerance is tightened to $10^{-12}$ and, only after the pressure, enthalpy, and density residuals are already below $10^{-8}$, $d_{\text{comp},n,i}$ is set to zero to ensure exact discrete mass conservation ($\varepsilon_{\text{mass}} < 10^{-12}$). Two-phase density under-relaxation remains continuous (no discontinuity at residual thresholds), and explicit finiteness and singularity guards immediately abort diverging iterations without propagating `NaN`/`Inf` into the linear solver.

### 11.2 1D Transient Radial Conduction and Heater Tube (PSBT)

For each axial slice $n$ of each rod $r$, the transient cylindrical radial equation is:
$$\rho_m \frac{\partial u_m(T)}{\partial t} = \frac{1}{r}\frac{\partial}{\partial r}\left(r\,k_m(T)\frac{\partial T}{\partial r}\right) + q'''(r, z_n, t)$$
where $u_m(T) = \int_0^T c_{p,m}(s)\,ds$ [$\text{J/kg}$] is the exact specific enthalpy of the solid (evaluated analytically for `constant`, `polynomial`, and `tabulated` laws in `materials.yaml`). In the Backward Euler scheme, the step-effective specific heat is defined as:
$$c_{p,\text{eff}}(T^{k+1}, T^{k}) = \frac{u_m(T^{k+1}) - u_m(T^{k})}{T^{k+1} - T^{k}}$$
guaranteeing exact discrete solid energy conservation even under variable $c_p(T)$.

Two geometric profiles are supported on a **single coupled radial TDMA system**:
1. **PWR Rod (`pwr_pellet`):** pellet ($r \in [0, r_f]$) with uniform generation $q''' = q'_{\text{gen}}/(\pi r_f^2)$, gas *gap* coupled via equivalent conductance $G_{\text{gap}}$, and cladding ($r \in [r_{\text{ci}}, r_{\text{co}}]$) with no internal generation.
2. **Hollow or Insulated Heater Tube (`heater_tube`):** used in electrically heated test sections (such as OECD/NEA PSBT in Inconel 600), with Joule heating in the metallic wall $q''' = q'_{\text{gen}}/[\pi(r_{\text{co}}^2 - r_{\text{ci},n}^2)]$, optionally axially varying inner radius $r_{\text{ci},n}$ (cosine profile), and optional internal insulating core (`boron_nitride` / `alumina`, $q''' = 0$).

The outer boundary condition at $r = r_{\text{co}}$ is nonlinear Robin linearized by Newton/Picard:
$$q''_{\text{wall}}(T_{\text{co}}) = \max\!\left[h_{\text{DB}}(T_{\text{co}} - T_{\text{bulk}}),\; C_{\text{Thom}}(P)\,(T_{\text{co}} - T_{\text{sat}})^2\right], \qquad C_{\text{Thom}}(P) = \frac{10^6}{\left[22.65\,e^{-P / 8.7\times 10^6}\right]^2}$$
with exact derivative $\partial q''_{\text{wall}}/\partial T_{\text{co}}$ eliminating $T_{\text{co}}$ directly in the last row of the TDMA (with a `mode` hook reserved for the post-CHF curve in `v0.6.0`).

### 11.3 *Tight* Picard Coupling and Combined Global Conservation

At each time step $\Delta t$, `SubchannelSession` executes implicit Picard iteration between kinetics/decay $\leftrightarrow$ rod radial conduction $\leftrightarrow$ fluid SIMPLE solver until simultaneous convergence of $\max |\Delta T_{\text{clad}}|$, relative error of $q'_{\text{wall}}$, and $|\Delta n_{\text{rel}}|$:
- Generated power $q'_{\text{gen}}$ remains in `fuel_state.linear_power`, while effective wall surface heat rate $q'_{\text{wall}}$ (plus any $q'_\gamma$) feeds `state.linear_power`, fluid energy, and the **DNBR** calculation.
- The mandatory transient conservation invariants are:
  $$\varepsilon_{\text{mass}} = \frac{\left|\frac{M^{k+1}-M^k}{\Delta t} + \sum_i \dot{m}_{i,N_z}^{k+1} - \sum_i \dot{m}_{i,0}^{k+1}\right|}{\max\!\left(\sum_i \dot{m}_{i,0}^{k+1}, 10^{-30}\right)} < 10^{-12}$$
  $$\varepsilon_{\text{energy}} = \frac{\left|\frac{U_{\text{fluid}}^{k+1}-U_{\text{fluid}}^k}{\Delta t} + \frac{U_{\text{rods}}^{k+1}-U_{\text{rods}}^k}{\Delta t} + E_{\text{out}} - E_{\text{in}} - \sum_{n,i} V_{n,i}\frac{P_{i,n}^{k+1}-P_{i,n}^k}{\Delta t} - Q_{\text{gen}}\right|}{\max(|Q_{\text{gen}}|, |E_{\text{in}}|, 10^{-30})} < 10^{-11}$$

### 11.4 0D Point Kinetics (6 Groups) and Dynamic Decay Heat

All nuclear parameters reside exclusively in `src/pysubchannel/data/kinetics.yaml`:
- **0D Point Kinetics (PKE):**
  $$\frac{dn_{\text{rel}}}{dt} = \frac{\rho(t) - \beta}{\Lambda} n_{\text{rel}}(t) + \sum_{g=1}^{G} \lambda_g C_g(t), \qquad \frac{dC_g}{dt} = \frac{\beta_g}{\Lambda} n_{\text{rel}}(t) - \lambda_g C_g(t)$$
  $$\rho(t) = \rho_{\text{ext}}(t) + \alpha_D (T_D - T_{D,\text{ref}}) + \alpha_M (T_M - T_{M,\text{ref}}) + \alpha_\rho (\rho_{\text{cool}} - \rho_{\text{cool,ref}})$$
  Integrated with Backward Euler using exact scalar elimination of $C_g^{k+1}$ ($O(G)$ per substep) and adaptive internal sub-stepping maintaining $|(\rho - \beta) h / \Lambda| \le 0.25$ for stability and positivity even during prompt-critical excursions ($\rho > \beta$). Strict guards require a positive denominator (`denom > 1e-12`) and finite amplitude ($0 \le n_{\text{rel}} \le 10^{12}$) at each substep, explicitly aborting with a clear error under excessive reactivity or an incompatible $\Delta t$ (preventing *overflow* to `inf` or spurious sign reversal).

- **Dynamic Decay Heat (ANSI/ANS-5.1-1979 / ANS-73 + $^{239}\text{U}\to{}^{239}\text{Np}$ Actinides):**
  $$\frac{dD_j}{dt} = \frac{\alpha_j}{Q_{\text{fiss}}} P_{\text{imm}}(t) - \lambda_j D_j(t)$$
  Integrated analytically via the exact exponential function $1 - e^{-\lambda_j \Delta t} = -\text{expm1}(-\lambda_j \Delta t)$ for each group $j$ (guaranteeing positivity and accuracy independent of $\Delta t$). The $^{238}\text{U}$ capture chain ($^{239}\text{U} \to {}^{239}\text{Np}$) is integrated via the exact 2-stage Bateman analytical solution (in thermal power $A_U, A_{Np}$ [$\text{W}$]), with decay constant and recoverable energy from `kinetics.yaml`.
  - **Normalization at $t = 0$:** the total nominal power given in `operating` satisfies $P_0 = P_{\text{imm},0} + P_{\text{decay},0}$ in equilibrium for the prior operating time $T_{\text{op}}$ (`operating_time_s`, default $3.1536\times 10^7\text{ s}$ = 1 year), with $P_{\text{decay},0} = F_s \sum_j D_{j,0} + F_s(A_{U,0} + A_{Np,0})$.

### 11.5 Validity Envelope (`v0.4.0`)

Version `v0.4.0` covers the **pre-CHF** regime ($h \le h_g(P)$) and **upward axial flow** ($\dot{m} \ge 0$). Attempts to persistently enter superheated steam or axial flow reversal raise an explicit error; the post-CHF curve with *rewet*, `FluidTable2D` `v2`, and axial flow reversal are planned for `v0.6.0` (after the multiphysics adapters in `v0.5.0`).

---

## 12. Multiphysics Coupling, Conservative Mapping, Discretization Uncertainty, and Axial Geometric Deformation (Wave 5, `v0.5.0`)

This section specifies the governing equations and boundary contracts of the multiphysics coupling layer (**Ring 3 — `src/pysubchannel/coupling/`**) and the minimal extensions in Rings 0A–2 introduced in **`v0.5.0`**. All internal quantities strictly use SI units (`m`, `kg`, `s`, `K`, `Pa`, `W`, `J`) and `float64` precision.

### 12.1 Conservative Spatial Mapping (`MeshMapper`)

Given source mesh $s$ and destination mesh $d$ (typically Monte Carlo neutronics, 3D plenum CFD, or rod thermo-mechanics $\leftrightarrow$ PySubchannel subchannels/rods), two sparse CSR matrices (`scipy.sparse.csr_matrix`) are defined:

- **1D Axial Overlap:** for intervals $[z_{\text{src},s}, z_{\text{src},s+1}]$ (width $\Delta z_{\text{src},s}$) and $[z_{\text{dst},d}, z_{\text{dst},d+1}]$:
  $$L_{d,s} = \max\!\left(0,\; \min(z_{\text{dst},d+1}, z_{\text{src},s+1}) - \max(z_{\text{dst},d}, z_{\text{src},s})\right)$$
  $$W^{\text{cons}}_{d,s} = \frac{L_{d,s}}{\Delta z_{\text{src},s}}, \qquad W^{\text{avg}}_{d,s} = \frac{L_{d,s}}{\sum_{s'} L_{d,s'}}$$
  Matrix $W^{\text{cons}}$ projects **extensive** quantities ($P_{\text{dst}} = W^{\text{cons}} P_{\text{src}}$ [$\text{W}$] or $\dot{m}_{\text{dst}} = W^{\text{cons}} \dot{m}_{\text{src}}$ [$\text{kg/s}$]), guaranteeing integral conservation to machine precision ($\varepsilon_{\text{map}} = |\sum P_{\text{dst}} - \sum P_{\text{src}}| / \max(|\sum P_{\text{src}}|, 10^{-30}) < 10^{-12}$ when supports match). Matrix $W^{\text{avg}}$ projects **intensive** quantities ($T, \rho, P, \text{HTC}$), preserving constants ($W^{\text{avg}} \mathbf{1} = \mathbf{1}$) and monotonicity.

- **2D Rectangular (Box–Box) and 3D Cartesian (`RegularMesh`) Overlap:** the exact intersection area $A_{d,s} = \Delta x_{d,s}\,\Delta y_{d,s}$ in CSR combines with the axial mapping via the sparse Kronecker product ($W = W_{\text{ax}} \otimes W_{\text{xy}}$), scalable to full cores ($> 10^4$ subchannels).

- **1:1 *Fine-Mesh* Mode and Unstructured Meshes (Vieira et al., 2020):** when the neutronics mesh coincides cell-by-cell with the thermal-hydraulic mesh (`MeshMapper.identity_1to1`), both matrices reduce to the identity $I$, completely eliminating spatial interpolation error. For unstructured meshes (OpenMC *UnstructuredMesh* / Serpent 2 IFC), cell-by-cell mapping preserves total volume/power exactly via conservative column renormalization.

- **Simultaneous Conservation of Mass and Enthalpy Flux (CFD Interface):** at plenum boundaries (OpenFOAM $\to$ PySubchannel), mass flow rate $\dot{m}$ and enthalpy flux $E = \dot{m} h$ are mapped extensively:
  $$\dot{m}_{\text{dst}} = W^{\text{cons}} \dot{m}_{\text{src}}, \qquad E_{\text{dst}} = W^{\text{cons}} (\dot{m}_{\text{src}} h_{\text{src}}), \qquad h_{\text{dst}} = \frac{E_{\text{dst}}}{\max(\dot{m}_{\text{dst}}, 10^{-30})}$$
  simultaneously preserving $\sum \dot{m}$ and $\sum \dot{m} h$ with relative error $< 10^{-12}$.

### 12.2 2D Axial Geometric Deformation (Thermo-Mechanical Coupling)

From the axial perturbation of the outer cladding radius $\Delta R_{n,r}$ [$\text{m}$] of each rod $r$ in each axial volume $n$ ($R_{n,r} = R_{0,r} + \Delta R_{n,r} > 0$), **always** computed relative to the nominal undeformed geometry (`_base_geom`, preventing drift across sub-iterations):
$$A_{n,i} = A_{0,i} - \sum_{r \in \mathcal{R}(i)} w_{r \to i}\,\pi\left(R_{n,r}^2 - R_{0,r}^2\right)$$
$$P_{w,n,i} = P_{w,0,i} + \sum_{r \in \mathcal{R}(i)} w_{r \to i}\,2\pi\,\Delta R_{n,r}, \qquad P_{h,n,i} = P_{h,0,i} + \sum_{r \in \mathcal{R}_{\text{fuel}}(i)} w_{r \to i}\,2\pi\,\Delta R_{n,r}$$
$$D_{h,n,i} = \frac{4 A_{n,i}}{P_{w,n,i}}, \qquad s_{n,g} = s_{0,g} - \Delta R_{n,a(g)} - \Delta R_{n,b(g)}$$
conserving the sum solid area + fluid area exactly to machine precision ($< 10^{-15}$), with strict guards $A_{n,i} \ge A_{\min}$ and $s_{n,g} \ge s_{\min}$.

In the dedicated solver `backends/numba_cpu_deformed.py` (keeping the 1D kernels in `backends/numba_cpu.py` **100% untouched** for absolute zero regression), variable-area axial momentum uses:
- Inlet momentum flux with upstream area $A_{\text{in}} = A_{n-1,i}$ (for $n > 0$; $A_{0,i}$ at $n=0$): $\dot{m}_{n,i}|\dot{m}_{n,i}| / (\rho_{n,i} A_{\text{in}})$;
- Pressure force with face/cell mean area $\bar{A}_{n,i} = \frac{1}{2}(A_{\text{in}} + A_{n,i})$: $\bar{A}_{n,i}(P_{n,i} - P_{n+1,i})$ (2nd-order Bernoulli pressure recovery across contractions/expansions, and exact IEEE-754 identity $\frac{1}{2}(x+x)=x$ when uniform);
- Transient control volume $V_{n,i} = A_{n,i}\,\Delta z_n$.

### 12.3 Vector Outlet Pressure (`pressure_out`)

The outlet boundary condition accepts either a uniform scalar pressure or a per-subchannel vector $P_{N_z, i} = P_{\text{out}, i} > 0$ [$\text{Pa}$] (shape `(n_ch,)`), enabling direct coupling with heterogeneous upper-plenum CFD pressure fields (OpenFOAM).

### 12.4 Coupling Relaxation and Stochastic Convergence

To mitigate numerical oscillations or Monte Carlo statistical noise in the outer iteration $x^{(k)} = (1 - \omega_k) x^{(k-1)} + \omega_k \tilde{x}^{(k)}$, three schemes are supported in `coupling/relaxation.py`:
1. **Constant Picard:** $\omega_k = \omega \in (0, 1]$.
2. **Robbins-Monro (stochastic damping):** $\omega_k = \text{clip}\!\left(\frac{1}{k - 1 + k_0},\; \omega_{\min},\; \omega_{\max}\right)$ with $k_0 > 0$.
3. **Dynamic Aitken $\Delta^2$:** with $\mathbf{r}_k = \tilde{x}^{(k)} - x^{(k-1)}$,
   $$\omega_k = \text{clip}\!\left(-\omega_{k-1}\,\frac{\mathbf{r}_{k-1}\cdot(\mathbf{r}_k - \mathbf{r}_{k-1})}{\|\mathbf{r}_k - \mathbf{r}_{k-1}\|_2^2},\; \omega_{\min},\; \omega_{\max}\right)$$
   with a zero-denominator guard returning $\omega$. In the optional Monte Carlo statistical criterion, stopping is satisfied when $|\Delta k_{\text{eff}}| \le k_{\text{cov}}\,\sigma(k_{\text{eff}})$ and $\|\Delta P\| \le k_{\text{cov}}\,\|\sigma(P)\|$.

### 12.5 Multiphysics Discretization Uncertainty — GCI (Vieira et al., 2020; Celik et al., 2008)

Given three systematically refined meshes $h_1 < h_2 < h_3$ with ratios $r_{21} = h_2/h_1 > 1$ and $r_{32} = h_3/h_2 > 1$, and differences $\varepsilon_{32} = \phi_3 - \phi_2$, $\varepsilon_{21} = \phi_2 - \phi_1$, $s = \text{sgn}(\varepsilon_{32}/\varepsilon_{21})$:
- **Apparent order $p$:** solved by fixed-point iteration (Celik et al., 2008):
  $$p = \frac{1}{\ln r_{21}}\left|\ln\left|\frac{\varepsilon_{32}}{\varepsilon_{21}}\right| + q(p)\right|, \qquad q(p) = \ln\!\left(\frac{r_{21}^p - s}{r_{32}^p - s}\right)$$
- **Richardson extrapolation and fine GCI:**
  $$\phi_{\text{ext}}^{21} = \frac{r_{21}^p \phi_1 - \phi_2}{r_{21}^p - 1}, \qquad e_a^{21} = \left|\frac{\phi_1 - \phi_2}{\phi_1}\right|, \qquad \text{GCI}_{\text{fine}}^{21} = \frac{F_s\,e_a^{21}}{r_{21}^p - 1}$$
  with safety factor $F_s = 1.25$ for monotonic convergence ($s > 0$) and $F_s = 3.0$ for oscillatory convergence ($s < 0$).
- **Combined Numerical Uncertainty:**
  $$U_d = \text{GCI}_{\text{fine}}^{21}\,|\phi_1|, \qquad U_{\text{MC}} = k_{\text{cov}}\,\sigma_{\text{MC}}, \qquad U_{\text{num}} = \sqrt{U_d^2 + U_{\text{MC}}^2 + U_{\text{iter}}^2}$$

### 12.6 Adapter Boundary Contracts

- **OpenMC (`openmc.lib` / *subprocess* / surrogate):** receives `t_fuel_k` [$\text{K}$], `t_cool_k` [$\text{K}$], and `rho_cool_g_cm3 = rho_kg_m3 * 1e-3` [$\text{g/cm}^3$]; returns heating in `eV/src` (or `W`/`W/m`) normalized to `total_power_w / symmetry_factor`, with `cm` $\leftrightarrow$ `m` strictly at the boundary.
- **Serpent 2 IFC (type 2 regular and type 7 unstructured multiphysics interface):** adopts Serpent's negative density convention (`-rho_g_cm3` = mass density in $\text{g/cm}^3$), coordinates in `cm`, temperature in `K`, and reads power in `W` and `IMP_KEFF` from `*_res.m`.
- **preCICE v3 (2-way, 3-way, and 4-way):** *out-of-process* for GPL codes (OpenFOAM, OFFBEAT). `cfd_inlet` accepts `(MassFlow, Enthalpy)` or `(Velocity, Temperature)` (converted via `FluidTable2D` at the boundary); `cfd_outlet` provides vector `pressure_out`; `structural_rods` exposes `t_clad_outer`, `t_bulk`, `pressure`, `htc`, and `linear_power`, operating in `robin_neumann` mode (OFFBEAT returns `q_wall` + `delta_r_clad` + optional `t_fuel_doppler`) or `dirichlet_deformation` mode (only `delta_r_clad`), with implicit *checkpointing* tied to `SessionCheckpoint`. In **4-way** mode, `t_fuel_doppler` returned by OFFBEAT directly closes the Doppler *feedback* to OpenMC/Serpent.
- **FMI 2.0 Co-Simulation:** fixed parameter `inlet_bc_type` (`"enthalpy"` or `"temperature"`) eliminating ambiguity between `h_inlet` and `t_inlet`, 7 `Real` SI inputs and 13 `Real` SI outputs with stable `valueReference` IDs, and `get/set/serialize_fmu_state` backed by `SessionCheckpoint` (`allow_pickle=False`).

### 12.7 Axial Remapping of Checkpoints and Initial Conditions (`v0.5.3`)

To reuse converged results (`<NAME>_RES/checkpoint.npz` or any compatible `.npz`) as an **initial condition (IC)** in both steady-state (*warm-start*) and transient (*restart* / continuation) simulations while maintaining strict SI compliance (`float64`):

- **Normalized Axial Coordinate ($\xi \in [0, 1]$):** given source nodal elevations $z_{\text{src},n}$ ($n = 0 \dots N_{z,\text{src}}$, total height $H_{\text{src}} = z_{\text{src},N_{z,\text{src}}} - z_{\text{src},0}$) and destination elevations $z_{\text{dst},m}$ ($m = 0 \dots N_{z,\text{dst}}$, total height $H_{\text{dst}} = z_{\text{dst},N_{z,\text{dst}}} - z_{\text{dst},0}$):
  $$\xi_{\text{node},n} = \frac{z_n - z_0}{z_{N_z} - z_0}, \qquad \xi_{\text{cell},n} = \frac{\frac{1}{2}(z_n + z_{n+1}) - z_0}{z_{N_z} - z_0}$$
  If `z_nodes` is absent (legacy v1 checkpoints), a uniform axial distribution on $[0, 1]$ is assumed.
- **Transverse Topological Invariant:** exact equality of $(N_{\text{ch}}, N_{\text{gap}})$ (and $N_{\text{rods}}$ when `FuelRodState` is present) is required. Otherwise loading is rejected with an explicit error (no silent transverse extrapolation).
- **Piecewise Linear Interpolation (`float64`):** when $N_{z,\text{src}} \ne N_{z,\text{dst}}$ or $\max|\xi_{\text{src,node}} - \xi_{\text{dst,node}}| > 10^{-12}$, each spatial column (per subchannel, gap, or rod) is linearly interpolated along the axial axis:
  - **Nodal** fields (`shape[0] = n_z + 1`): `pressure`, `enthalpy`, `mass_flow`, `density`, `temperature`, `quality_eq`, `quality_flow`, `void_fraction`, `cross_flow`, `f_delta_h`, `axial_velocity`, `pressure_drop_total`, `pressure_drop_friction`, `loss_coeff_cum`.
  - **Cell-centered** fields (`shape[0] = n_z`): `linear_power`, `t_clad_outer`, `t_fuel_avg`, `chf`, `dnbr`, `f_chf_grid`, `f_q`, `pressure_drop_local`, `loss_coeff_local`, `k_grid_eff`, as well as `FuelRodState` (`t_radial`, `t_fuel_centerline`, `t_fuel_surface`, `t_fuel_avg`, `t_fuel_doppler`, `t_clad_inner`, `t_clad_outer`, `htc`, `linear_power`, `wall_linear_power`), reference power arrays (`q_ch_gen`, `q_gamma`, `q_rod`, `*_ref`), and any optional 2D deformation arrays (`area_z`, `wetted_perim_z`, `heated_perim_z`, `dh_z`, `gap_width_z`).
  - Non-finite fields (e.g., `dnbr = +inf`, `chf = +inf`) are handled without producing `NaN` (preserving `inf` in fully infinite columns and interpolating only finite points).
- **Optional Radial Remapping of `t_radial`:** if the number of radial rings $N_r$ differs from that specified in `target_fuel_spec`, each radial profile is linearly interpolated in normalized coordinate $\eta \in [0, 1]$ while preserving the endpoints (`centerline` and `clad_outer`).
- **Post-Interpolation Physical Bounds:**
  $$\alpha \leftarrow \text{clip}(\alpha, 0, 1), \qquad x \leftarrow \max(x, 0), \qquad \rho \leftarrow \max(\rho, 10^{-3}\text{ kg/m}^3)$$
- **Application Semantics:**
  - **Steady-state (*warm-start*):** restores the internal thermal-hydraulic field and `fuel_state` (if active), **preserving the inlet/outlet boundary conditions (`mass_flow[0]`, `enthalpy[0]`, `pressure[-1]`) and power distribution of the new case**, keeping `t = 0 s`. The SIMPLE solver then converges on the new case problem with exact conservation (mass error `< 1e-12`, energy error `< 1e-11`).
  - **Transient (*restart* / continuation):** restores fluid state, `fuel_state`, `kinetics_state`, and `time` (or `t = 0 s` if `reset_time = true`). If the source checkpoint is steady-state without `fuel_state` or without `kinetics_state`, but the new transient case requires them, the session automatically initializes steady-state radial conduction and/or the equilibrium state of the 0D point kinetics and ANSI/ANS-5.1 decay heat on top of the restored state.

### 12.8 Pin-Centered OpenMC Coupling (Pin Cells, Effective Doppler Temperature, Axial Reflectors, and Hierarchical Convergence)

For pin-by-pin PWR bundle benchmarks coupled to continuous-energy Monte Carlo transport (e.g., Test Case 2A 5×5 of Xie et al., 2023 / Jareteg et al., 2014), power *tallies* are collected on **pin-centered** unit cells `(n_z, N, N)`, whereas the subchannel solver operates on **coolant-centered** volumes `(n_z, (N+1)^2)`. All quantities strictly use SI units (`float64`):

1. **Bidirectional Pin $\leftrightarrow$ Subchannel Mapping:**
   - **Power (OpenMC $\to$ PySubchannel):** nodal pin power $P_{\text{pin}}[n, r_y, r_x]$ [$\text{W}$] is optionally remapped axially via `MeshMapper.from_axial_grids` when axial meshes differ and converted to linear power $q'_{\text{rod}}[n, r_y, r_x] = P_{\text{pin}}[n, r_y, r_x] / \Delta z_n$ [$\text{W/m}$], fully preserving the radial contrast across heterogeneous pins (e.g., 4%/2% U-235 checkerboard). Each rod distributes exactly $1/4$ of $q'_{\text{rod}}$ to each of the 4 adjacent subchannels, guaranteeing integral conservation with relative error $< 10^{-12}$.
   - **Coolant Feedback (PySubchannel $\to$ OpenMC):** the pin cell centered at $(x_p, y_p)$ of side $P$ intersects the 4 adjacent subchannels $q \in \{0, 1, 2, 3\}$ with liquid overlap areas (excluding the circular sector of radius $r_{\text{clad,out}}$) $A_{\text{ov},q}$. The moderator density and temperature assigned to the pin are:
     $$\rho_{c,\text{pin}} = \frac{\sum_{q=0}^{3} A_{\text{ov},q}\,\bar{\rho}_q}{\sum_{q=0}^{3} A_{\text{ov},q}}, \qquad T_{c,\text{pin}} = \frac{\sum_{q=0}^{3} \dot{m}_{\text{ov},q}\,\bar{T}_q}{\sum_{q=0}^{3} \dot{m}_{\text{ov},q}}, \qquad \dot{m}_{\text{ov},q} = A_{\text{ov},q}\,\bar{G}_q$$
     where $\bar{\rho}_q$, $\bar{T}_q$, and $\bar{G}_q$ are nodal axial averages over volume $n$ (with an $A_{\text{ov},q}\bar{\rho}_q$-weighted *fallback* if $\sum_q \dot{m}_{\text{ov},q} \le 10^{-30}$).
   - **$Y$-Axis Convention in `openmc.RectLattice`:** in `openmc.RegularMesh` and PySubchannel, $r_y = 0$ corresponds to $-y$ and $r_y = N-1$ to $+y$; in `openmc.RectLattice`, row `r = 0` corresponds to $+y$ and `r = N-1` to $-y$. The exact index mapping is $r = (N - 1) - r_y$, $c = r_x$, and $k = i_z$.

2. **Effective Doppler Temperature in the Pellet:**
   Without explicit radial rings inside OpenMC, the fuel Doppler temperature $T_{f,\text{eff}}$ [$\text{K}$] is obtained from the pellet surface temperature $T_s$ and centerline temperature $T_c$:
   - **Arnold & Dannels (1969, OpenMC/COBRA-EN/SUBSC default):** $T_{f,\text{eff}} = T_s + 0.35\,(T_c - T_s)$;
   - **Rowlands (1962):** $T_{f,\text{eff}} = \frac{5}{9} T_s + \frac{4}{9} T_c$;
   - **Volume average:** $T_{f,\text{eff}} = T_{f,\text{avg}}$.

3. **Unheated Axial Reflectors:**
   For bottom ($z < z_{\text{act,bot}}$) and top ($z > z_{\text{act,top}}$) reflector regions outside the heated active subchannel region, the global boundary averages at planes $n = 0$ (inlet) and $n = N_z$ (outlet) are assigned:
   $$T_{\text{refl}} = \frac{\sum_i \dot{m}_i T_i}{\sum_i \dot{m}_i}, \qquad \rho_{\text{refl}} = \frac{\sum_i A_i \rho_i}{\sum_i A_i}$$

4. **3-Level Hierarchical Convergence Criterion:**
   Defining the inter-iteration increment $\Delta X^{(n)} = X^{(n)} - X^{(n-1)}$ over $m$ active nodes, the RMS error $\text{RMS}(X^{(n)}) = \sqrt{\frac{1}{m}\sum_{i=1}^{m}|x_i^{(n)} - x_i^{(n-1)}|^2}$, normalized power $s_i = P_i / \tilde{P}$ ($\tilde{P} = \frac{1}{m}\sum_i P_i$), and normalized statistical uncertainty $u_i = \sigma_{P,i} / \tilde{P}$:
   - **Level 1 (Global eigenvalue):** $|\Delta k_{\text{eff}}| \le \max(\varepsilon_k,\; k_{\text{cov}}\,\sigma_{k_{\text{eff}}})$;
   - **Level 2 (RMS field stability):** $\text{RMS}(T_f^{(n)}) \le \varepsilon_{T_f}$, $\text{RMS}(T_c^{(n)}) \le \varepsilon_{T_c}$, and $\text{RMS}(\rho_c^{(n)}) \le \varepsilon_\rho$;
   - **Level 3 (MC statistical noise floor):** $\text{RMS}(S^{(n)}) \le \varepsilon_S$ or $\text{RMS}(S^{(n)}) \le \text{RMS}(U^{(n)})$.

5. **Extensions for Commercial Assemblies with Guide Tubes, 1/4 Symmetry, and *Plateau Fallback* (VERA Problem 6 / Test Case 2B):**
   - **Position-Specific Outer Radius (Guide Tubes and Instrumentation):** when computing the liquid overlap areas $A_{\text{ov},q}$ between the pin-centered cell and the 4 adjacent subchannels, the local outer radius $r_{\text{pin}}(r_y, r_x) \in \{r_{\text{clad,out}}, r_{\text{GT,out}}\}$ is used (distinguishing fuel rods from guide/instrumentation tubes via `guide_tube_mask`).
   - **Conservative Active-Power Renormalization:** when the Monte Carlo *tally* includes non-zero gamma deposition in guide tubes (e.g., `heating-local`), power in non-fuel positions (`guide_tube_mask`) may be zeroed and active positions rescaled to preserve total thermal power identically ($\varepsilon_{\text{rel}} < 10^{-12}$).
   - **Conservative 1/4 Symmetry Unfolding and Folding ($9\times 9 \leftrightarrow 17\times 17$):**
     * Axis convention: PySubchannel `(ry, rx)` (`ry=0` at $-y$, center `(8,8)`); OpenMC `RectLattice` `(r, c)` (`r = 16 - ry`, `c = rx`, active quadrant $x \ge 0, y \ge 0 \iff r \le 8, c \ge 8$); canonical 1/4 map `(qr, qc)` with `(0,0)` at the center (IT) and `(8,8)` at the outer corner (`qr = ry - 8 = 8 - r`, `qc = rx - 8 = c - 8`).
     * Half-pin boundary weights: on a 1/4 mesh ($x \ge 0, y \ge 0$), cells at `qr = 0` or `qc = 0` cover half a pin (and `(0,0)` covers $1/4$). During unfolding $P_q(n_z, n_q, n_q) \to P_{\text{full}}(n_z, 2n_q-1, 2n_q-1)$, each symmetric position receives $w_{\text{mult}} P_q$ with $w_{\text{mult}} = 1$ (interior, 4 copies), $2$ (axes `qr = 0` or `qc = 0`, 2 copies), or $4$ (center `(0,0)`, 1 copy), guaranteeing $\sum P_{\text{full}} = 4 \sum P_q$ with relative error $< 10^{-13}$.
     * Folding of pin fields $(2n_q - 1) \times (2n_q - 1) \to n_q \times n_q$ and subchannel fields $2n_q \times 2n_q \to n_q \times n_q$ (e.g., $18\times 18 \to 9\times 9$): arithmetic mean of the 4 symmetric positions around the geometric center of the assembly (for even subchannel grids, `q1 = A[n_q:, n_q:]`, `q2 = A[n_q:, n_q-1::-1]`, `q3 = A[n_q-1::-1, n_q:]`, `q4 = A[n_q-1::-1, n_q-1::-1]`).
   - **Active-Cell Mask and *High-Particle Plateau Fallback*:** $\text{RMS}(S)$, $\text{RMS}(U)$, and $\text{RMS}(T_f)$ are evaluated exclusively over the active set $m = N_z \cdot N_{\text{fuel}}$ (e.g., $49 \times 264 = 12\,936$ cells in VERA Problem 6). When $\text{RMS}(U^{(n)}) \sim 10^{-4}$ (high Monte Carlo histories, e.g., $2\times 10^6$ part./generation), the strict condition $\text{RMS}(S^{(n)}) \le \text{RMS}(U^{(n)})$ becomes overly restrictive; the controller accepts **plateau** convergence when $|\Delta k_{\text{eff}}|$ satisfies Level 1 and, over a consecutive window of $W \ge 3$ iterations, $\text{RMS}(S)$, $\text{RMS}(T_f)$, and $\text{RMS}(T_c)$ remain below allowable ceilings with stabilized relative variation and no diverging oscillatory growth.

6. **2-Group Neutron Flux in the Fuel Pellet ($0.625\;\text{eV}$), Power Redistribution Diagnostics, and Per-Loop Global Quantities:**
   - **2-Group Energy Structure:** standard PWR boundary between thermal and fast groups at $E_c = 0.625\;\text{eV}$:
     - Thermal group ($g = 1$): $E \in [0,\; 0.625]\;\text{eV}$;
     - Fast group ($g = 2$): $E \in [0.625\;\text{eV},\; 20\;\text{MeV}]$.
   - **Exact Fuel Pellet Volume (SI):** for axial node $k$ of height $\Delta z_k$ [$\text{m}$] and pellet radius $R_{\text{fuel}}$ [$\text{m}$]:
     $$V_{\text{fuel},k,r_y,r_x} = w_{\text{sym}}(r_y, r_x)\,\pi R_{\text{fuel}}^2 \Delta z_k \quad [\text{m}^3]$$
     where $w_{\text{sym}} = 1/2$ on the half-cell reflective axes of 1/4 symmetry (`qr = 0` or `qc = 0`), $w_{\text{sym}} = 1/4$ at the central corner `(0,0)` if fuel, and $w_{\text{sym}} = 1$ for full pins. Guide tubes and instrumentation tubes have identically zero fuel flux.
   - **Physical Normalization of Source Rate and Pellet-Average Flux (SI):** from the total simulated heating in the domain $H_{\text{model}} = \sum_{\text{active}} H_{\text{raw}}$ [$\text{eV/src}$], the thermal power of the simulated domain $P_{\text{model}} = P_{\text{total}} / f_{\text{sym}}$ [$\text{W}$] ($f_{\text{sym}} = 4$ in 1/4 symmetry, $f_{\text{sym}} = 1$ in full assembly), and the exact constant $e = 1.602176634 \times 10^{-19}\;\text{J/eV}$:
     $$S_{\text{model}} = \frac{P_{\text{model}}}{H_{\text{model}}\,e} \quad [\text{s}^{-1}]$$
     Converting the OpenMC track-length integral $T_g$ [$\text{cm/src}$] to $T_g^{\text{SI}} = 10^{-2}\,T_g$ [$\text{m/src}$] at the Ring 3 boundary:
     $$\bar{\phi}_{g,k,r_y,r_x} = \frac{S_{\text{model}}\,T_{g,k,r_y,r_x}^{\text{SI}}}{V_{\text{fuel},k,r_y,r_x}} \quad [\text{m}^{-2}\text{s}^{-1}], \qquad \bar{\phi}_{\text{tot}} = \bar{\phi}_{\text{th}} + \bar{\phi}_{\text{fast}}, \qquad R_{f/t} = \frac{\bar{\phi}_{\text{fast}}}{\bar{\phi}_{\text{th}}}$$
     Since this is an **intensive** quantity, 1/4 $\to$ full unfolding replicates the values without boundary multiplication (`half_pin_boundary=False`), guaranteeing exact invariance between 1/4 symmetry and the full assembly. For conventional nuclear visualization in ParaView/CSVs, it is additionally exported in $\text{n/(cm}^2\cdot\text{s)}$ via the factor $10^{-4}$.
   - **Inter-Iteration Power Redistribution Metrics:** over the $m$ active fuel cells, with $\bar{P}^{(n)} = \frac{1}{m}\sum_i P_i^{(n)}$:
     $$\Delta P_{\text{tot}} = \frac{P_{\text{tot}}^{(n)} - P_{\text{tot}}^{(n-1)}}{P_{\text{tot}}^{(n-1)}}, \qquad \text{RMS}_{\Delta P} = \sqrt{\frac{1}{m}\sum_{i=1}^{m}\left(\frac{P_i^{(n)} - P_i^{(n-1)}}{\bar{P}^{(n)}}\right)^2}$$
     $$\max_{\Delta P} = \max_{i}\frac{|P_i^{(n)} - P_i^{(n-1)}|}{\bar{P}^{(n)}}, \qquad \delta_{L_2} = \frac{\|P^{(n)} - P^{(n-1)}\|_2}{\|P^{(n)}\|_2}, \qquad F_Q^{(n)} = \frac{\max_i (P_i^{(n)}/\Delta z_i)}{\frac{1}{m}\sum_i (P_i^{(n)}/\Delta z_i)}$$
     Both the **applied** field (after relaxation $\omega$) and the **raw** field returned by OpenMC (including iteration 1 against the session's initial profile) are reported.
   - **Intermediate Global Quantities per Loop (SI):** recorded incrementally after each coupled step:
     - Fuel and cladding (excluding guide tubes): $T_{f,\text{cl,max}}$ [$\text{K}$], $T_{f,\text{eff,max}}$ [$\text{K}$], and $T_{\text{clad,max}}$ [$\text{K}$];
     - Mixed outlet temperature (mass-flow weighted): $T_{\text{out,mixed}} = \frac{\sum_j \dot{m}_j T_j}{\sum_j \dot{m}_j}$ [$\text{K}$] and $T_{\text{out,max}}$ [$\text{K}$];
     - Mean outlet void fraction (flow-area weighted): $\bar{\alpha}_{\text{out}} = \frac{\sum_j A_j \alpha_{\text{out},j}}{\sum_j A_j}$ and $\alpha_{\text{max}}$;
     - Total pressure drop $\Delta P_{\text{core}}$ [$\text{Pa}$], $\text{DNBR}_{\min}$, $F_Q$, and power-variation metrics.

### 12.9 Single-File OpenMC Model Generation, Isothermal Verification, and Coupled Burnup/Depletion
To eliminate geometry mismatch between thermal-hydraulics and neutronics, a single declarative YAML file (`geometry:`, `spacer_grids:`, `operating:`, `fuel:`, `neutronics:`, and `coupling:`) defines both solvers for `bundle` geometries (arbitrary $N \times N$ array, guide/instrument tubes, spacer grids, optional 1/4 symmetry):
1. **Single-Source Geometry & Material Inheritance:** radial dimensions ($P$, $D_{\text{rod}}$, $D_{\text{gt}}$, wall distance, $r_{\text{fuel}}$, $r_{\text{clad,in}}$, $r_{\text{clad,out}}$), active axial nodes $z_k$ (`geom.z_nodes`, including non-uniform spacer-grid faces mapped via `openmc.RectilinearMesh` when `neutronics.axial_mesh: match_th`), homogenized spacer-grid sleeves, and alloy compositions are compiled directly from `BuiltSimulation` and `src/pysubchannel/data/materials.yaml` into self-contained OpenMC scripts (`build_model.py`, `extract_statepoint.py`, and optionally `step_depletion.py`) inside `<NAME>_RES/openmc/` (or `coupling.openmc.working_dir`). Optional full PWR axial structures (reflectors, core plates, nozzles, end plugs, gas plenum, GT/IT inner radii) extend the geometry axially outside the active fuel stack without duplicating active TH dimensions.
2. **Exact Per-Node Depletable Fuel Volumes:** every active fuel material clone $(k, r_y, r_x)$ receives its exact pellet volume (converted from $\text{m}^3$ to $\text{cm}^3$ solely at the Ring 3 boundary):
   $$V_{k,r_y,r_x} = w_{\text{sym}}(r_y, r_x)\,\pi r_{\text{fuel}}^2 \Delta z_k \quad [\text{m}^3]$$
   with $w_{\text{sym}} = \tfrac{1}{4}$ at $(0, 0)$ (if fuel), $\tfrac{1}{2}$ on the reflective symmetry axes (`qr = 0` or `qc = 0`) in quarter symmetry, and $1$ otherwise. Heavy-metal mass follows $m_{\text{HM},k,r_y,r_x} = \rho_{\text{fuel}}\,f_{\text{HM}}\,V_{k,r_y,r_x}$ [$\text{kg}$], and depletion power is scaled by $1 / f_{\text{sym}}$ ($f_{\text{sym}} = 4$ in quarter symmetry, $1$ in full assembly).
3. **Burnup/Depletion ↔ Thermal-Hydraulics Coupling Modes (`neutronics.depletion.th_coupling`):**
   - `per_step` (default): for each burnup interval $\Delta t_s$ (in `MWd/kg`, `d`, `h`, or `s`), apply optional `boron_ppm_schedule[s]`, update local fuel burnup $B_{k,r_y,r_x}$ in SI $[\text{J/kgHM}]$ via `SubchannelSession.set_fuel_burnup(...)` (activating Section 4.1 $k(T, B)$ degradation when `burnup_k_degradation: true`), converge the inner coupled TH $\leftrightarrow$ OpenMC loop, record KPIs in `burnup_history.csv`, and advance isotopics with `openmc.deplete` using:
     $$B_{k,r_y,r_x}^{s+1} = B_{k,r_y,r_x}^{s} + \frac{P_{k,r_y,r_x}\,\Delta t_s}{m_{\text{HM},k,r_y,r_x}} \quad [\text{J/kgHM}]$$
     (or the direct per-material burnup reported by OpenMC depletion when executed via native/Docker).
   - `boc_fixed`: converge the BOC ($B = 0$) OpenMC $\leftrightarrow$ PySubchannel problem once, freeze the converged 3D $(T_{f,\text{eff}}, T_c, \rho_c)$ fields, and execute the full `openmc.deplete` schedule across all burnup steps.
4. **3D Neutronics Visualization & Result Persistence:** converged fields (`pin_power_w`, `flux_thermal_n_m2_s`, `flux_fast_n_m2_s`, `fast_to_thermal_ratio`, and `burnup_mwd_kghm` when depleted) are stored in `<NAME>_RES/coupled_fields_3d.npz` and exported to `<NAME>_RES/vtk/` alongside `coupling_summary.json`, `coupling_history.csv`, `burnup_history.csv`, and the standard `<NAME>_RES/` bundle.
5. **Isothermal Pre-Check Mode (`run_mode: isothermal`):** executes a single OpenMC transport pass at uniform initial temperatures and coolant density (bypassing the TH feedback loop) to verify criticality and power shape before full coupled runs.

### 12.10 Multi-Scale Core OpenMC Coupling (`geometry.type: core`)

The single-file OpenMC coupling architecture generalizes from `bundle` to arbitrary multi-scale PWR cores (`lumped_1ch`, `lumped_4ch`, 2-way `zoom_assemblies`, `pin_by_pin`, heterogeneous `assembly_types`, `full` and `quarter` symmetry, steel baffle, radial water reflector, optional cylindrical core barrel, and RCCA control rods). All internal fields strictly use SI units (`float64`):

1. **Feedback-Zone Abstraction (`neutronics.core.coupling_granularity`):**
   - `match_th` (default): 1:1 alignment with `CoreModel.rod_topology` — each `lumped_1ch` slot yields 1 zone, each `lumped_4ch` slot yields up to 4 quadrant zones, and each `pin_by_pin`/zoomed assembly yields 1 zone per active fuel pin.
   - `assembly`: 1 homogenized feedback/fuel zone per active assembly slot (all pins in the slot share the slot material ID per axial band `k`).
   - `pin_by_pin`: 1 zone per active fuel pin across the entire core, even when the TH model uses coarse `lumped_1ch`/`lumped_4ch` discretization.
   - Each active fuel zone $z$ at axial level $k$ carries exact pellet volume and heavy-metal mass:
     $$V_{k,z} = N_{\text{fuel,equiv}}(z)\,\pi r_{\text{fuel}}(z)^2 \Delta z_k \quad [\text{m}^3], \qquad m_{\text{HM},k,z} = \rho_{\text{fuel}}(z)\,f_{\text{HM}}\,V_{k,z} \quad [\text{kg}]$$
     respecting quarter-symmetry boundary weights ($w_{\text{sym}} \in \{1, \tfrac{1}{2}, \tfrac{1}{4}\}$) and per-`assembly_type` radii/densities. Total active fuel volume is invariant across `match_th`, `assembly`, and `pin_by_pin`.

2. **Universal Core `RectLattice` Origin & Outer Structures:**
   - For a full core grid `(n_ay, n_ax)` of assembly pitch $P_{\text{assy}}$:
     $$a_{y,\text{start}} = \begin{cases}\lfloor n_{ay}/2 \rfloor & \text{quarter}\\ 0 & \text{full}\end{cases}, \qquad a_{x,\text{start}} = \begin{cases}\lfloor n_{ax}/2 \rfloor & \text{quarter}\\ 0 & \text{full}\end{cases}$$
     $$x_{\text{LL}} = \left(a_{x,\text{start}} - \tfrac{1}{2} n_{ax}\right) P_{\text{assy}}, \qquad y_{\text{LL}} = \left(a_{y,\text{start}} - \tfrac{1}{2} n_{ay}\right) P_{\text{assy}}$$
     This places the lattice identically for both odd (e.g., 3×3, 15×15) and even (e.g., 2×2, 4×4) core grids. OpenMC lattice row $r = (n_{\text{lat},y} - 1) - (a_y - a_{y,\text{start}})$, column $c = a_x - a_{x,\text{start}}$.
   - Inactive `core_mask` positions contain borated radial reflector water plus stainless-steel baffle plates (`baffle_thickness`, `baffle_material`) on faces adjacent to active assemblies. Optional concentric core barrel cylinders (`core_barrel_inner_radius` $< r <$ `core_barrel_outer_radius`) enclose the radial reflector.

3. **Conservative Power Mapping (OpenMC $\to$ PySubchannel):**
   - OpenMC tallies `zone_power_3d` over `MaterialFilter(active_fuel_mats)` with `heating-local` (or configured score). Zone powers $P_{k,z}$ [$\text{W}$] are normalized strictly to active model power $P_{\text{act}} = P_{\text{model}}(1 - f_\gamma)$ (where $f_\gamma$ is `bypass.gamma_heating_fraction` when a bypass channel is present), optionally remapped axially via `MeshMapper`, distributed to `CoreModel.rod_topology` rods ($q'_{\text{rod}}[k, r]$ [$\text{W/m}$]), mapped via `q_ch = core_model.map_rod_power_to_subchannels(q_rod)` (+ bypass gamma power on `bypass_channel_id`), and applied exclusively through `session.set_core_power(q_ch, q_rod_physical=q_rod)` (integral conservation error $< 10^{-12}$).

4. **TH $\to$ OpenMC Feedback Extraction:**
   - Per-rod effective fuel temperature $T_{f,\text{eff}}$ uses `arnold_dannels`, `rowlands`, or `volume_avg`.
   - Per-rod coolant $(T_c, \rho_c)$ are aggregated over the CSR stencil (`rod_ch_indices`, `rod_ch_weights`):
     $$\rho_{c,r} = \frac{\sum_j w_{r,j} \bar{\rho}_j}{\sum_j w_{r,j}}, \qquad T_{c,r} = \frac{\sum_j w_{r,j} \dot{m}_j \bar{T}_j}{\sum_j w_{r,j} \dot{m}_j}$$
     and then volume/equivalent-rod-weighted into `(n_z, n_zones)`.
   - Bottom/top axial reflectors receive mass-flow-weighted inlet/outlet $T$ and area-weighted $\rho$; the radial reflector receives the bypass channel mean $(T, \rho)$ when enabled, or core average coolant otherwise.

5. **RCCA Control Rods, 2-Group Flux, Depletion & VTK:**
   - When `neutronics.control_rods.enabled: true`, absorber cylinders (`absorber_material`, `absorber_radius`) fill guide tubes (excluding `instrument_tube_position`) for axial elevations $z_{\text{mid,act}} \ge (1 - I_{a_y,a_x}) H$, where insertion $I_{a_y,a_x} \in [0, 1]$ comes from `control_rods.insertions` or falls back to `upper_nozzle.spider.insertion_for(ay, ax)` when `sync_with_spider: true`.
   - 2-group pellet flux (`zone_fuel_flux_2g`) uses `MaterialFilter(active_fuel_mats)` + `EnergyFilter([0, E_c, 20 MeV])` normalized with exact per-zone $V_{k,z}$.
   - Depletion supports `per_step` (updating `SubchannelSession.set_fuel_burnup(burnup_rod_j_kg)` for Section 4.1 $k(T, B)$ degradation) and `boc_fixed`.
   - Core VTK export (`vtk/<prefix>_core.vtu`) attaches cell-centered neutronics arrays `(n_z, n_ch)`: `coupled_power_w`, `flux_thermal_n_m2_s`, `flux_fast_n_m2_s`, `fast_to_thermal_ratio`, and (when depleted) `burnup_mwd_kghm`.

### 12.11 Universal Dakota Optimization, Mixed/Linked Parameterization, Target Objectives & Pre-Test Estimation (`v0.5.7`)
Operating in Ring 3 strictly on top of `SimulationInput` and the coupling runners (without modifying Ring 0A–2 physics kernels), the universal Dakota plugin generalizes §5.9 across all simulation levels (`bundle`, `core`, `psbt`, steady/transient, `openmc`, `fmi`, `precice`, `serpent`, and `four_way`):

1. **Target-Matching Objective Transformation:**
   In addition to `minimize` and `maximize` objectives defined in §5.9, a `ResponseSpec` may specify `sense="target"` with finite scalar $f_k^{\text{target}} \in \mathbb{R}$. Its canonical minimization value is the absolute deviation:
   $$\tilde{f}_k(\mathbf{x}) = \left|f_k(\mathbf{x}) - f_k^{\text{target}}\right| \ge 0$$
   When invoking external Sandia Dakota, the deck declares `sense 'minimize'` and the driver emits $\tilde{f}_k(\mathbf{x})$, while the raw un-transformed physical metric $f_k(\mathbf{x})$ is retained in `EvaluationRecord.metrics` for reporting, CSV export, and Pareto visualization.

2. **Mixed-Variable Space and Linked Parameter Bundles:**
   The design/uncertain space generalizes from continuous boxes to a mixed Cartesian product:
   $$\mathcal{X} = \mathcal{X}_{\text{cont}} \times \mathcal{X}_{\text{step}} \times \mathcal{X}_{\text{list}} \times \mathcal{X}_{\text{dict}}$$
   - **Continuous** ($x_j \in [l_j, u_j] \subset \mathbb{R}$): optionally drives secondary coupled paths via safe arithmetic rules $y_{j,m} = g_{j,m}(\mathbf{x})$ (e.g., $r_{\text{clad,outer}} = 0.5\,D_{\text{rod}}$).
   - **Stepped** ($x_j \in \{l_j + k\,\Delta_j \mid k \in \mathbb{Z}_{\ge 0},\; l_j + k\,\Delta_j \le u_j + 10^{-12}\}$): exact discrete arithmetic grid.
   - **Discrete List** ($x_j \in \{v_{j,1}, \dots, v_{j,K_j}\}$): numeric or categorical strings.
   - **Linked Dictionary** ($\Phi_j: \mathcal{K}_j \to \prod_{m} \mathcal{V}_{j,m}$): selecting a single key $k \in \mathcal{K}_j$ atomically assigns multiple correlated physical/geometric/material properties (either explicit mappings or shortcuts resolved from `spacer_grids.yaml`, `materials.yaml`, `assemblies.yaml`, and `kinetics.yaml`), preserving physical self-consistency (e.g., grid drag $K_{\text{loss}}$, blockage $\varepsilon$, vane angle, and mixing $\Delta\beta_{\text{MV}}$ changing together).

3. **Safe Derived Response Expressions:**
   Any response may optionally define a pure mathematical expression over canonical SI flat metrics (whitelisted AST: `+ - * / ** %`, unary signs, numeric constants, and `abs`, `min`, `max`, `sqrt`, `log`, `log10`, `exp`, `sin`, `cos`, `tan`, `pow`, `clip`).

4. **Pre-Test Resource Projection Model:**
   Before executing a campaign with $N_{\text{eval}}$ budgeted evaluations and $N_{\text{workers}}$ parallel workers, given cold/warm per-evaluation wall times $(T_{\text{cold}}, T_{\text{warm}})$, startup overhead $T_{\text{startup}}$, per-worker peak RSS memory $M_{\text{eval}}$, and per-evaluation retained disk size $D_{\text{eval}}$ under `artifact_policy` (`minimal`, `pareto_only`, `all`):
   $$T_{\text{est}} = T_{\text{startup}} + \left\lceil \frac{N_{\text{eval}}}{N_{\text{workers}}} \right\rceil T_{\text{eval}}, \qquad M_{\text{peak}} = N_{\text{workers}}\,M_{\text{eval}}$$
   $$D_{\text{est}} = \begin{cases} D_{\text{logs}} & \text{policy} = \text{minimal} \\ D_{\text{logs}} + N_{\text{pareto,est}}\,D_{\text{full}} & \text{policy} = \text{pareto\_only} \\ D_{\text{logs}} + N_{\text{eval}}\,D_{\text{full}} & \text{policy} = \text{all} \end{cases}$$

### 12.12 Unified Assembly/Full-Core Workflow Extensions (Nozzles, Non-Conforming Axial Projection, Core Lateral Heat Loss, Center-Deviation Inlet Flow, and Coolant Tables)

All extensions strictly use SI units (`float64`) and preserve unmodified Ring 0B–1 `@njit` numerical kernels.

1. **Assembly End Nozzles & Envelope Dimensions:**
   A complete fuel assembly specification defines lower and upper end nozzles with base hydraulic loss coefficients $(K_{\text{lower}}, K_{\text{upper}}) \ge 0$, blockage ratios $(\varepsilon_{\text{lower}}, \varepsilon_{\text{upper}}) \in [0, 1)$, and axial lengths $(L_{\text{lower}}, L_{\text{upper}}) \ge 0$ [$\text{m}$]. In standalone `bundle` mode, `PWRAssembly.build_geometry()` populates `SubchannelGeometry.inlet_k_loss` and `outlet_k_loss` identically to `ReactorCoreBuilder` (via §5.8 blockage loss $K_{\text{eff}} = K_{\text{base}} + K_{\text{blk}}(\varepsilon)$). The assembly outer envelope is defined by:
   $$L_{\text{total}} = L_{\text{lower}} + H_{\text{active}} + L_{\text{upper}} \quad [\text{m}], \qquad W_{\text{box}} = (N_{\text{rods}} - 1)\,P + 2\,d_{\text{wall}} \quad [\text{m}]$$
   (or explicit `assembly_pitch` when provided). Explicit control-rod guide-tube coordinates satisfy $\mathcal{C}_{\text{CR}} \subseteq \mathcal{C}_{\text{GT}}$.

2. **Multi-Assembly Geometric Compatibility & Non-Conforming Axial Mesh Projection:**
   When multiple assembly presets $\{A_m\}$ occupy a single core, every preset must strictly satisfy:
   $$\left|L_{\text{total}}(A_m) - L_{\text{total}}(A_0)\right| \le 10^{-6}\;\text{m}, \qquad \left|W_{\text{box}}(A_m) - W_{\text{box}}(A_0)\right| \le 10^{-6}\;\text{m}$$
   Internal assembly characteristics (rod count, pitch, rod diameter, guide tubes, active fuel height $H_{\text{active}}(A_m)$, spacer-grid count/elevations, and solid materials) may vary freely between presets; assemblies couple laterally through inter-assembly gaps.
   When distinct assemblies have non-conforming axial meshes (differing active fuel elevations $[z_{\text{act,bot},m}, z_{\text{act,top},m}]$ or spacer-grid elevations $\{z_{g,m}\}$), each assembly's local axial quantities are projected onto the common core axial control-volume mesh $\{[z_n, z_{n+1}]\}_{n=0}^{N_z-1}$ via **Conservative Overlap / Linear Shape-Function Projection**:
   - **Distributed axial quantities** (linear heat rate $q'_m(z)$ [$\text{W/m}$], axial mixing/CHF enhancement fields): for source interval $J_k = [s_k, s_{k+1}]$ and target core volume $I_n = [z_n, z_{n+1}]$:
     $$W_{n,k} = \frac{\max\left(0,\; \min(z_{n+1}, s_{k+1}) - \max(z_n, s_k)\right)}{s_{k+1} - s_k}, \qquad \sum_{n=0}^{N_z-1} W_{n,k} = 1$$
     guaranteeing exact integral conservation $\sum_n q'_{n}\Delta z_n = \sum_k q'_{m,k}\Delta s_k$ ($\varepsilon_{\text{rel}} < 10^{-13}$).
   - **Discrete axial features** (spacer-grid form losses $K_g$ at $z_g$): when $z_g$ lies inside $[z_n, z_{n+1}]$, nearest-projection / linear hat shape-function weights $(1 - \xi, \xi)$ across adjacent target cells (or exact cell overlap over $[z_g - H_g/2, z_g + H_g/2]$ when strap height $H_g > 0$) satisfy $\sum_n K_{g,n} = K_g$ identically.

3. **Core Thermal Boundary Condition — Adiabatic vs. Lateral Heat Loss:**
   Core outer-perimeter channels $i \in \mathcal{B}_{\text{ext}}$ possess exposed external baffle/shroud perimeter $P_{\text{ext},i} > 0$ [$\text{m}$] (total outer lateral area $A_{\text{ext,tot}} = \sum_{n, i \in \mathcal{B}_{\text{ext}}} P_{\text{ext},i}\Delta z_n$ [$\text{m}^2$]).
   - **Adiabatic (`adiabatic`):** $q'_{\text{loss},i,n} = 0$.
   - **Lateral Heat Loss (`lateral_heat_loss`):**
     - *Convective mode* ($U_{\text{ext}} \ge 0$ [$\text{W/(m}^2\cdot\text{K)}$], $T_{\text{amb}}$ [$\text{K}$]):
       $$q'_{\text{loss},i,n} = U_{\text{ext}}\,P_{\text{ext},i}\,\left(\bar{T}_{i,n} - T_{\text{amb}}\right) \quad [\text{W/m}]$$
       solved cleanly via outer fixed-point Picard iteration over `SubchannelSession` ($\max |q'^{(k)}_{\text{loss}} - q'^{(k-1)}_{\text{loss}}| / \max(Q_{\text{core}}/H, 1) < 10^{-7}$), leaving `@njit` kernels untouched.
     - *Fixed heat-flux / total power mode* ($q''_{\text{loss}} \ge 0$ [$\text{W/m}^2$] or $Q_{\text{loss}} \ge 0$ [$\text{W}$] / fraction $f_{\text{loss}} \in [0, 1)$):
       $$q'_{\text{loss},i,n} = q''_{\text{loss}}\,P_{\text{ext},i} \quad \text{or} \quad q'_{\text{loss},i,n} = \frac{Q_{\text{loss}}}{A_{\text{ext,tot}}}\,P_{\text{ext},i} \quad [\text{W/m}]$$
   The net channel heat input applied to the solver is $q'_{\text{net},i,n} = q'_{\text{gen},i,n} - q'_{\text{loss},i,n}$, and total lateral loss $Q_{\text{loss,tot}} = \sum_{n,i} q'_{\text{loss},i,n}\Delta z_n$ is explicitly accounted for in global energy conservation ($\varepsilon_E < 10^{-11}$).

4. **Auto-Generated Center-Deviation Core Inlet Flow Profile:**
   For active core assemblies $a \in \{1, \dots, N_A\}$ with centroids $(x_a, y_a)$ relative to the full-core geometric center $(x_c, y_c)$, radial distance $r_a = \sqrt{(x_a - x_c)^2 + (y_a - y_c)^2}$, normalized radius $\hat{r}_a = r_a / R_{\max} \in [0, 1]$ ($R_{\max} = \max_a r_a$; if $R_{\max} = 0$, $f_a = 1$), open flow area $A_a > 0$, monotonic radial shape function:
   $$g(\hat{r}) = \begin{cases} \hat{r} & \text{linear (default)} \\ \hat{r}^2 & \text{parabolic} \\ 1 - \cos\!\left(\frac{\pi}{2}\hat{r}\right) & \text{cosine} \end{cases}$$
   and area-weighted mean $\langle g \rangle_A = \frac{\sum_a A_a g(\hat{r}_a)}{\sum_a A_a}$, the user-supplied center deviation percentage $\delta \in (-100\%, +100\%)$ produces assembly inlet flow factors:
   $$f_a = 1 + \frac{\delta}{100}\left(1 - \frac{g(\hat{r}_a)}{\langle g \rangle_A}\right)$$
   - At the core center ($\hat{r}_a = 0$), $g(0) = 0 \implies f_{\text{center}} = 1 + \delta/100$ exactly (positive $\delta$ concentrates flow at the center; negative $\delta$ shifts flow toward the periphery; $\delta = 0$ yields uniform $f_a = 1$).
   - Exact area-weighted conservation holds algebraically: $\frac{\sum_a A_a f_a}{\sum_a A_a} = 1$, preserving total core mass flow $\dot{m}_{\text{core}}$ to machine precision ($< 10^{-12}$).
   - Validation strictly requires $\min_a f_a > 0$; excessive $|\delta|$ that would generate zero or negative flow factors is rejected prior to execution.

5. **Coolant Property Tables & Single-Phase Experimental Coolants:**
   `FluidTable2D` supports `light_water` (`IF97::Water` or calibrated analytic PWR water), `heavy_water` (`HEOS::HeavyWater` via CoolProp), and custom `.npz` files. Core-level coolant selection strictly overrides assembly-preset coolant(s). Additional single-phase CoolProp fluids (`helium`, `co2`, `nitrogen`, `air`, `sodium`) are gated behind the experimental feature flag `PYSUBCHANNEL_ENABLE_EXPERIMENTAL_COOLANTS=1` and automatically enforce `solver.two_phase = False` (single-phase regime only).

### 12.13 Generalized Axial Power Profiles (Shifted Sine & 4th-Order Polynomial)

For an axial mesh with cell edges $z_0 < z_1 < \dots < z_{N_z}$ [$\text{m}$], cell heights $\Delta z_k = z_{k+1} - z_k$ [$\text{m}$], active length $H = z_{N_z} - z_0 > 0$ [$\text{m}$], cell midpoints $z_{\text{mid},k} = \frac{1}{2}(z_k + z_{k+1})$, and normalized axial coordinate $\xi_k = (z_{\text{mid},k} - z_0) / H \in (0, 1)$, the discrete axial power weighting vector $w_k \ge 0$ (`float64`, dimensionless) satisfies exact length-weighted conservation:
$$\frac{1}{H}\sum_{k=0}^{N_z-1} w_k\,\Delta z_k = 1.0 \quad \left(\text{residual} < 10^{-14}\right)$$

1. **Uniform (`uniform`):** $f_k = 1.0 \implies w_k = 1.0$.
2. **Axially Dislocated / Skewed Sine (`sine`):**
   Given a dimensionless center shift $\Delta\xi = (z_{\text{peak}} - H/2) / H \in [-0.45, +0.45]$ (default `axial_sine_shift = 0.0`), the peak elevation fraction is $\xi_c = 0.5 + \Delta\xi \in [0.05, 0.95]$ ($z_{\text{peak}} = z_0 + \xi_c H$). Using the smooth monotonic power-law coordinate warp:
   $$\gamma = \frac{\ln(0.5)}{\ln(\xi_c)} > 0, \qquad \eta(\xi) = \xi^{\gamma}, \qquad f(\xi) = \sin\!\left(\pi\,\eta(\xi)\right)$$
   - At $\Delta\xi = 0$ ($\xi_c = 0.5$), $\gamma = 1.0$ identically, recovering the classical centered PWR sine profile $f(\xi) = \sin(\pi\xi)$ to machine precision.
   - For any $\Delta\xi \in [-0.45, +0.45]$, $f(\xi)$ is smooth ($C^\infty$ on $(0, 1)$), strictly non-negative, vanishes at the boundaries $\xi \in \{0, 1\}$, and achieves its unique maximum at **exact** elevation $z_{\text{peak}} = z_0 + (0.5 + \Delta\xi)H$.
   - Negative $\Delta\xi$ produces bottom-peaked PWR profiles (e.g., BOC / rod insertion); positive $\Delta\xi$ produces top-peaked profiles (e.g., EOC / xenon transient).
3. **Custom Polynomial up to 4th Order in $z$ (`polynomial`):**
   Given coefficients $(c_0, c_1, c_2, c_3, c_4) \in \mathbb{R}^5$ (1 to 5 finite floats, zero-padded to degree 4) and coordinate basis $x_k$:
   $$x_k = \begin{cases} \xi_k = (z_{\text{mid},k} - z_0) / H \in (0, 1) & \text{if } \texttt{axial\_poly\_coord} = \texttt{"normalized"} \text{ (default)} \\ z_{\text{mid},k} - z_0 \in (0, H)\;[\text{m}] & \text{if } \texttt{axial\_poly\_coord} = \texttt{"z\_m"} \end{cases}$$
   the raw shape is evaluated via Horner's scheme:
   $$f(x_k) = c_0 + c_1 x_k + c_2 x_k^2 + c_3 x_k^3 + c_4 x_k^4$$
   Validation strictly rejects any coefficient set yielding $f(x_k) < -10^{-12}$ or non-positive integral $\sum_k f(x_k)\Delta z_k \le 0$. Normalized weights $w_k = f(x_k) / \left(\frac{1}{H}\sum_j f(x_j)\Delta z_j\right)$ guarantee exact conservation of prescribed bundle or core thermal power.

### 12.14 Pluggable Closure Model Registry & Zero-Hardcoding Dispatch (`v0.6.0`)

All selectable physical closure correlations live in **Ring 0B** (`src/pysubchannel/closures/`) and register declaratively via `@register_model(...)` into `ModelRegistry` (auto-discovered via `pkgutil` on package import, ignoring `_`-prefixed base/template files). Every registered kernel obeys strict SI (`float64`) category signatures and is decorated with `@njit(cache=True)`:

| Category | Default Key | Canonical SI Signature (`float64` -> `float64` / `tuple`) |
| :--- | :--- | :--- |
| `friction` | `mcadams` | `(re) -> f_darcy` `[-]` |
| `heat_transfer` | `dittus_boelter` | `(mass_flow, area, dh, mu, k_fluid, cp) -> h_conv` `[W/(m^2*K)]` |
| `boiling_heat_transfer` | `thom` | `(q_flux, pressure) -> dt_sat` `[K]` |
| `void_fraction` | `chexal_lellouche` | `(x, mass_flux, pressure, dh, rho_f, rho_g, mu_f, mu_g, sigma, gravity) -> alpha` `[-]` |
| `subcooled_boiling` | `bowring` | `(x_eq, q_flux, mass_flux, pressure, dh, rho_f, cp_f, mu_f, k_f, h_fg) -> x_true` `[-]` |
| `two_phase_friction` | `muller_steinhagen_heck` | `(x, mass_flux, dh, rho_f, rho_g, mu_f, mu_g) -> phi2_lo` `[-]` |
| `two_phase_mixing` | `beus` | `(x, mass_flux, dh, rho_f, rho_g, mu_f, gravity, param0) -> theta_tp` `[-]` |
| `void_drift` | `none` | `(alpha_i, alpha_j, g_i, g_j, h_i, h_j, rho_f, rho_g, h_fg, param0) -> dh_eq_vd` `[J/kg]` |
| `chf` | `epri` | `(pressure, mass_flux, x_eq, x_in, dh, h_f, h_in, q_flux, is_cold_wall, y_axial, grid_loss_k, tdc_eff, f_chf_override) -> (q_chf, f_chf_grid)` `[W/m^2, -]` |
| `spacer_grid_loss` | `direct` | Static (`re_dependent=False`) pre-compiled into `k_grid(n_z, n_ch)`, or dynamic (`re_dependent=True`) `@njit` `(re, f_darcy, dh, cell_frac, strap_height, eps_struct, p3..p9) -> delta_k` `[-]` |
| `spacer_grid_mixing` | `exponential` | Post-grid mixing decay (`exponential`, `yang_chung_1996`, `angle_dependent`) `[-]` |
| `spacer_grid_htc` | `yhl` | `(dz_downstream, dh, blockage, vane_blockage, vane_angle_rad) -> nu_ratio` `[-]` |
| `nozzle_blockage` | `idelchik_blockage` | `(blockage_ratio) -> k_block` `[-]` |
| `nozzle_spider` | `exponential_spider` | `(insertion, decay_fraction) -> proximity` `[-]` |

At solver initialization (outside iteration loops), `backends/` resolves each selected `@njit(cache=True)` callable once from `ModelRegistry` and passes it directly as a first-class Numba callable into compiled serial and `parallel=True` kernels, ensuring zero string/branch dispatch overhead and exact numerical equivalence with all prior validation baselines.

### 12.15 Local Shared-Memory & Distributed OpenMPI Parallelism

PySubchannel implements a two-level hybrid parallel execution model combining intra-node **shared-memory threading** (Numba `prange`) and inter-node **distributed-memory message passing** (OpenMPI via strictly lazy optional `mpi4py`, extra `pysubchannel[mpi]`), preserving strict SI (`float64`) physics, exact global conservation ($\varepsilon_m < 10^{-12}$, $\varepsilon_E < 10^{-11}$), and exact symmetry ($\max |w'_g| < 10^{-12}$) across arbitrary rank and thread counts.

1. **Local Shared-Memory Execution & Oversubscription Guard:**
   - Configurable local thread pool `threads` ($T \ge 1$, or automatic CPU count), Numba threading backend (`threading_layer`: `default | workqueue | omp | tbb`), and explicit activation thresholds `min_channels_parallel` (default $64$) and `min_rods_parallel` (default $64$).
   - All 1D (`numba_cpu.py`), 2D axially deformed (`numba_cpu_deformed.py`), and 1D radial fuel-rod (`core/fuel.py` bundle and CSR core, steady-state and transient) hot loops expose matching `@njit(cache=True, parallel=True)` kernels over independent subchannels/rods (or race-free greedy graph-colored sets for implicit energy).
   - When executing hybrid MPI ($R$ ranks $\times$ $T$ threads) or multi-worker Dakota studies ($W$ workers), BLAS/OpenMP/Numba thread counts are bounded per process so $R \cdot T \le N_{\text{cores}}$ (unless `--oversubscribe` is requested).

2. **2D Lateral Domain Decomposition of the Subchannel Graph:**
   Because axial hydraulic/thermal coupling is strong and sequential (axial Line-TDMA and upwind enthalpy transport) whereas lateral coupling across subchannel gaps is sparse and local, the lateral subchannel set $\mathcal{V} = \{0, \dots, N_{\text{ch}}-1\}$ is partitioned into $P$ disjoint owned subdomains:
   $$\mathcal{V} = \bigsqcup_{r=0}^{P-1} \Omega_r, \qquad \Omega_r \cap \Omega_q = \emptyset \quad (r \ne q)$$
   - **Deterministic Partitioning (`partitioner`):**
     - `coarse_group` (default for full-core models where `geom.coarse_group` encodes assemblies): assigns complete coarse groups via greedy load-balancing by subchannel count, keeping intra-assembly gaps completely rank-local and aligning the coarse space with ranks.
     - `graph_bfs` (default fallback for bundles without `coarse_group`): balanced BFS region growing over the CSR gap graph minimizing inter-rank edge cut.
     - `contiguous`: equal contiguous index blocks; `metis`: optional lazy `pymetis` multilevel graph partitioning with deterministic fallback.
   - **1-Ring Halo Closure:** Each rank $r$ constructs its local active subchannel set $\bar{\Omega}_r = \Omega_r \cup \mathcal{H}_r$, where the 1-ring ghost set $\mathcal{H}_r = \{j \notin \Omega_r \mid \exists (i,j) \in \mathcal{G},\, i \in \Omega_r\}$ contains all lateral neighbors incident to cut gaps $\mathcal{G}_{\text{bnd},r}$. Non-blocking point-to-point halo exchanges (`Isend`/`Irecv` + `Waitall`) synchronize nodal/cell fields across $\mathcal{H}_r$ at zero axial communication cost.

3. **Distributed Matrix-Free 2-Level PCG for Pressure Correction ($A P' = b$):**
   For steady-state and Backward Euler transient systems (both 1D and 2D axially deformed geometries, with or without uniform lower-plenum coupling $P'_{\text{plenum}}$):
   - **Local Exact Axial Line-TDMA Smoother:** Since all $N_z$ axial cells of each owned subchannel $i \in \Omega_r$ reside on rank $r$, the tridiagonal Thomas factorization and forward/backward sweeps execute 100% locally in parallel via `prange` with zero MPI communication.
   - **Exact Distributed Matrix-Free Matvec:** Before evaluating $(A p)_{n,i}$ on $i \in \Omega_r$, ranks perform a 1-ring halo exchange of $p$ on $\mathcal{H}_r$. The resulting local matvec entries on $\Omega_r$ match the global operator $A p$ to floating-point roundoff.
   - **Global Inner Products & Plenum Reduction:** All PCG scalars ($\|b\|_2^2$, $r^T z$, $p^T A p$, $\|r\|_2^2$, and plenum terms $\sum_i d_{\text{in},i}$, $\sum_i \dot{m}_{0,i}$, $\sum_i d_{\text{in},i}(p_{\text{pl}} - p_{0,i})$) are accumulated locally over $\Omega_r$ and reduced globally via `Allreduce(SUM)`.
   - **Exact Global Galerkin Coarse Operator ($A_c = P^T A P$):** Given global coarse-group mapping $g(i) \in \{0, \dots, N_{\text{grp}}-1\}$, each rank $r$ accumulates local axial/compressibility/inlet contributions over $i \in \Omega_r$ and inter-group gap conductances $d_{\text{lat},n,e}$ over uniquely owned edges (owned by $\min(\text{rank}(i), \text{rank}(j))$ to prevent double counting across cut gaps). A single `Allreduce(SUM)` yields the exact global coarse operator $A_c$ (dimension $N_z N_{\text{grp}} + \mathbb{1}_{\text{plenum}}$), factored via `splu`, preserving unconditional SPD symmetry and algebraic equivalence with serial 2-level PCG.

4. **Distributed SIMPLE Loop, Fuel Rods, and Parallel I/O:**
   - **Momentum & Energy:** Halo exchanges synchronize $(P, \rho, h, \mu, \alpha, x, \dot{m}, \phi^2)$ before the momentum predictor and $P'$ / $w'_g$ corrections. The implicit enthalpy equation runs local multicolored Gauss-Seidel sweeps over $\Omega_r$ interleaved with halo exchanges of $h$ on $\mathcal{H}_r$ until global `Allreduce(MAX)` residual convergence, guaranteeing $\varepsilon_E < 10^{-11}$.
   - **Distributed 1D Fuel Rods:** Fuel rods are partitioned across ranks; each rank solves its owned rods via local `prange` kernels and exchanges surface heat flux / cladding temperatures via collective gather/allgather so transient Picard coupling remains exact.
   - **I/O Policy:** By default (`vtk_distributed=False`), Rank 0 gathers the converged global `SubchannelState` / `FuelRodState` to emit standard `.vtu`/`.vtm`, `checkpoint.npz`, CSV, `summary.json`, and log files identical to serial execution. When `vtk_distributed=True`, each rank writes its local subdomain piece (`<stem>_rank<r>.vtu`) and Rank 0 writes the ParaView master `<stem>.pvtu` descriptor.

5. **Distributed Campaign & Multiphysics Parallelism (Ring 3):**
   - **Dakota / Native Optimization:** In OpenMPI SPMD mode, Rank 0 coordinates the optimization/sampling state, `eval_history.jsonl` checkpoint/resume, and Pareto analysis while dynamically dispatching evaluations to worker ranks $1 \dots P-1$ (each running with bounded local threads).
   - **OpenMC Neutronics Coupling:** Supports launching OpenMC via `mpirun`/`mpiexec` (native Linux, WSL on Windows, or Docker MPI) in hybrid mode ($R$ MPI ranks $\times$ $T$ OpenMP threads via `-s T` and `OMP_NUM_THREADS=T`).

6. **Execution Log Auditing & Parallel Performance Profiling:**
   - Every per-run log (`RUN_NAME_XXXX.log`) records the exact executed **Command Line** in the diagnostic header (including `mpirun`/`srun`/`wsl` invocations forwarded via `PYSUBCHANNEL_COMMAND_LINE`).
   - Upon completion (or failure), `RunLogger` appends a standardized **Execution Timing & Parallel Performance Summary** reporting total wall-clock time, cumulative iterative solver time, optional 1D fuel conduction time, active process/rank and thread counts, per-process wall/solver/coupling timings (gathered across MPI ranks with min/mean/max and load imbalance), and total time spent in parallel coupling routines (broken down into halo exchanges, `Allreduce`, `Gather`/`Bcast`, barriers, and point-to-point operations).

---

## 13. References
1. **ANSI/ANS-5.1-1979.** *American National Standard for Decay Heat Power in Light Water Reactors*, American Nuclear Society (reproduced in NUREG/CR-5535 / RELAP5; also preliminary ANS-73 11-group version).
2. **Avramova, M., Rubin, A., & Utsuno, H. (2013).** *Overview and discussion of the OECD/NRC benchmark based on NUPEC PWR subchannel and bundle tests*, Sci. Technol. Nucl. Install., 2013, Article ID 946173.
3. **Beus, S. G. (1970).** *Two-Phase Turbulent Mixing Model for Flow in Rod Bundles*, WAPD-T-2438, Bettis Atomic Power Laboratory.
4. **Bowring, R. W. (1962).** *Physical Model, Based on Bubble Detachment, and Calculation of Steam Voidage in the Sub-Cooled Region of a Heated Channel*, OECD Halden Reactor Project Report HPR-10.
5. **Celik, I. B., Ghia, U., Roache, P. J., Freitas, C. J., Coleman, H., & Raad, P. E. (2008).** *Procedure for Estimation and Reporting of Uncertainty Due to Discretization in CFD Applications*, ASME J. Fluids Eng., 130(7), 078001.
6. **Chexal, B., Lellouche, G., Horowitz, J., & Healzer, J. (1992).** *A Void Fraction Correlation for Generalized Applications*, Prog. Nucl. Energy, 27(4), 255–295.
7. **Chun, T. H., & Oh, D. S. (1998).** *A Pressure Drop Model for Spacer Grids With and Without Flow Mixing Vanes*, J. Nucl. Sci. Technol., 35(7), 508–510.
8. **Collins, B., Godfrey, A., Stimpson, S., & Palmtag, S. (2020).** *Simulation of the BEAVRS benchmark using VERA*, Ann. Nucl. Energy, 145, 107602.
9. **Fink, J. K. (2000).** *Thermophysical Properties of Uranium Dioxide*, J. Nucl. Mater., 279(1), 1–18.
10. **Finnemann, H., Bauer, H., & Galati, A. (1993).** *NEACRP 3-D LWR Core Transient Benchmarks*, OECD/NEA Technical Report **NEA/NSC/DOC(93)25** (NEACRP-L-335).
11. **Godfrey, A. T. (2014).** *VERA Core Physics Benchmark Progression Problem Specifications*, **CASL-U-2012-0131-004**, Oak Ridge National Laboratory.
12. **Horelik, N., Herman, B., Forget, B., & Smith, K. (2016).** *MIT Benchmark for Evaluation and Validation of Reactor Simulations (BEAVRS), Version 2.0*, MIT Computational Reactor Physics Group, Massachusetts Institute of Technology.
13. **Imke, U., & Sanchez, V. H. (2012).** *Validation of the Subchannel Code SUBCHANFLOW Using the NUPEC PWR Tests (PSBT)*, Sci. Technol. Nucl. Install., 2012, Article ID 465059.
14. **In, W. K., Oh, D. S., & Chun, T. H. (2002).** *Empirical and Computational Pressure Drop Correlations for PWR Fuel Spacer Grids*, Nucl. Technol., 139, 72–79.
15. **Iwasaki, S., et al. (1984).** *JRR-3M Plate-Type Fuel Assembly Design*.
16. **Karoutas, Z., Gu, C. Y., & Scholin, B. (1995).** *3-D Flow Analyses for Design of Nuclear Fuel Spacer*, Proc. NURETH-7, Saratoga Springs, NY, USA.
17. **Keepin, G. R. (1965).** *Physics of Nuclear Kinetics*, Addison-Wesley, Reading, MA (6-group delayed-neutron parameters for $^{235}\text{U}$ and $^{239}\text{Pu}$).
18. **Kozlowski, T., & Downar, T. J. (2007).** *OECD/NEA and U.S. NRC PWR MOX/UO2 Core Transient Benchmark*, OECD/NEA.
19. **Lahey, R. T., & Moody, F. J. (1977).** *The Thermal-Hydraulics of a Boiling Water Nuclear Reactor*, American Nuclear Society.
20. **Li, Z., et al. (2025).** *COPHP Benchmark — Part I: Assembly Design and Computational Analysis*.
21. **Li, Z., et al. (2026).** *COPHP: A high-parameter PWR full core cell-wise neutronics/thermal-hydraulics coupling benchmark — Part II: Cell-wise static N-TH coupling*, Ann. Nucl. Energy, 226, 111895.
22. **Luscher, W. G., & Geelhood, K. J. (2010).** *Material Property Correlations: Comparisons between FRAPCON-3.4, FRAPTRAN-1.4, and MATPRO*, NUREG/CR-7024 (PNNL-19417).
23. **Müller-Steinhagen, H., & Heck, K. (1986).** *A Simple Friction Pressure Drop Correlation for Two-Phase Flow in Pipes*, Chem. Eng. Process., 20(6), 297–308.
24. **Reddy, D. G., & Fighetti, C. F. (1983).** *Parametric Study of CHF Data — Vol. 2: A Generalized Subchannel CHF Correlation for PWR and BWR Fuel Assemblies*, EPRI-NP-2609.
25. **Rehme, K. (1973).** *Pressure Drop Correlations for Fuel Element Spacers*, Nucl. Technol., 17(1), 15–23.
26. **Rubin, A., Schoedel, A., Avramova, M., Utsuno, H., Bajorek, S., & Velazquez-Lozada, A. (2010).** *OECD/NRC Benchmark Based on NUPEC PWR Subchannel and Bundle Tests (PSBT), Volume I: Experimental Database and Final Problem Specifications*, U.S. NRC & OECD/NEA Technical Report **NEA/NSC/DOC(2012)1**.
27. **Rubin, A. (2011).** *OECD/NRC Benchmark Based on NUPEC PWR Subchannel and Bundle Tests (PSBT) — Analysis Using Subchannel Code CTF and System Code TRACE*, Master's Thesis, The Pennsylvania State University.
28. **Special Metals Corporation (2008).** *INCONEL alloy 600 — Technical Bulletin SMC-027* (density, specific heat, and thermal conductivity).
29. **Thom, J. R. S., Walker, W. M., Fallon, T. A., & Reising, G. F. S. (1965).** *Boiling in Sub-Cooled Water During Flow Up Heated Tubes or Annuli*, Proc. Inst. Mech. Eng., 180(3C), 226–246.
30. **Tong, L. S. (1967).** *Prediction of Departure from Nucleate Boiling for an Axially Non-Uniform Heat Flux Distribution*, J. Nucl. Energy, 21, 241–248.
31. **Vieira, T. A. S., Barros, G. P., Campolina, D., Vasconcelos, V., & Santos, A. A. C. dos (2020).** *Study of a fine-mesh 1:1 Computational Fluid Dynamics – Monte Carlo neutron transport coupling method with discretization uncertainty estimation*, Annals of Nuclear Energy, 148, 107718, doi:10.1016/j.anucene.2020.107718.
32. **Yang, S. K., & Chung, M. K. (1996b).** *Spacer Grid Effects on Turbulent Flow in Rod Bundles*, J. Korean Nucl. Soc., 28(1), 56–71.
33. **Arnold, W. H., & Dannels, R. A. (1969).** *The Effective Resonance Integral of Uranium Dioxide Rods*, WCAP-7403 (effective Doppler relation $T_{f,\text{eff}} = T_s + 0.35(T_c - T_s)$).
34. **Jareteg, K., Vinai, P., & Demazière, C. (2014).** *Fine-mesh deterministic modeling of PWR fuel assemblies: Proof-of-principle of coupled neutronic/thermal–hydraulic calculations*, Ann. Nucl. Energy, 68, 247–256.
35. **Xie, Q., Li, W., Guan, C., Sun, Q., Chai, X., & Liu, X. (2023).** *Development of 3D transient neutronics and thermal-hydraulics coupling procedure and its application to a fuel pin analysis*, Nucl. Eng. Des., 404, 112164.
36. **Kelly, D. J., Kelly, A. E., Aviles, B. N., et al. (2017).** *MC21/CTF and VERA multiphysics solutions to VERA core physics benchmark progression problems 6 and 7*, Nucl. Eng. Technol., 49(6), 1326–1338, doi:10.1016/j.net.2017.07.016.
37. **Aviles, B. N., Kelly, D. J., Aumiller, D. L., et al. (2017).** *MC21/COBRA-IE and VERA-CS multiphysics solutions to VERA core physics benchmark problem #6*, Prog. Nucl. Energy, 101, 338–351, doi:10.1016/j.pnucene.2017.05.017.
38. **Yu, J., Lee, H., Kim, H., & Lee, D. (2019).** *Coupled Neutronics-Thermal-Hydraulic Simulation of BEAVRS Cycle 1 Depletion by the MCS/CTF Code System*, Ann. Nucl. Energy.
39. **Yu, J., Lee, H., Lemaire, M., Kim, H., Zhang, P., & Lee, D. (2020).** *Fuel performance analysis of BEAVRS benchmark Cycle 1 depletion with MCS/FRAPCON coupled system*, Ann. Nucl. Energy, 138, 107192.
40. **Yuan, X., Fan, D., Guan, C., Zhang, B., Zhang, Y., Zhou, J., & Tang, H. (2026).** *A coupled neutronics/thermal-hydraulics calculation method for PWRs based on OpenMC/COBRA-EN*, Nuclear Techniques, 49(6), 060603, doi:10.3724/j.0253-3219.2026.hjs.49.250391.
