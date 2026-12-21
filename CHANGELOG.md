# Histórico de Versões — PySubchannel

Todas as mudanças relevantes de física, solver numérico, arquitetura e validação são documentadas neste arquivo. O projeto adota [Semantic Versioning](https://semver.org/lang/pt-BR/).

---

## [Unreleased] — Próxima Versão (`0.6.0+`)

> **Fronteira de versão:** A versão **`v0.5.4`** adiciona o benchmark acoplado 3D OpenMC ↔ PySubchannel **Test Case 2A (5×5 PWR)**, torna as exportações ParaView (`.vtu` + `.vtm` MultiBlock) e CSV/JSON saídas padrão (CLI, GUI e acoplamento) e habilita a abertura e reconstrução automática de qualquer pasta `*_RES/` na Web GUI — mantendo os kernels 1D originais (`numba_cpu.py` e `core/fuel.py`) e os contratos `CouplableThermalHydraulics` intocados.
> **Regra obrigatória:** Qualquer futuro aprimoramento físico ou numérico deve avançar a versão em `pyproject.toml` e `src/pysubchannel/__init__.py` e executar `validation/psbt/run_psbt_validation.bat` (ou `.sh`) para registrar e comparar a nova linha de base em `validation/psbt/results/v<nova_versao>/`.

### Aprimoramentos Planejados (`0.6.0+`)
- **`v0.6.0` (Pós-CHF & Reversão):** curva completa de ebulição pós-CHF, `FluidTable2D` `format_version = 2` (vapor superaquecido $h > h_g$) e *upwind* axial bidirecional ($\dot{m} < 0$).

---

## [0.5.4] — 2026-12-21 *(Acoplamento OpenMC Test Case 2A, ParaView Padrão & Carregamento de Resultados na GUI)*

### Adicionado
- **Acoplamento Serial OpenMC ↔ PySubchannel — Test Case 2A (`docs/PHYSICS_SPEC.md` §12.8):**
  - Helpers pino-a-pino em `src/pysubchannel/coupling/openmc_adapter.py`: `PinCellFeedback`, `HierarchicalConvergenceReport`, `pysc_pin_to_openmc_lattice_rc`, `compute_pin_effective_fuel_temperature` (Arnold & Dannels), `extract_pin_cell_feedback`, `map_pin_power_w_to_session`, `evaluate_hierarchical_convergence` e `build_constant_property_fluid_table`.
  - Input declarativo [`examples/multiphysics_coupling/test_case_2a_5x5_openmc.yaml`](examples/multiphysics_coupling/test_case_2a_5x5_openmc.yaml) (aliases `test_case_2a` / `test_case_2a_5x5` em `io/examples_catalog.py`) e runner [`examples/multiphysics_coupling/run_test_case_2a_openmc.py`](examples/multiphysics_coupling/run_test_case_2a_openmc.py) com backends `auto|docker|native|surrogate`, fluido `iapws|constant`, `export_vtk=True` por padrão e pacote `test_case_2a_RES/` autossuficiente (ParaView `.vtm`/`.vtu` enriquecidos, `test_case_2a_axial_profiles.csv`, `test_case_2a_pins_3d.csv`, `test_case_2a_subchannels_3d.csv`, `test_case_2a_outlet.csv`, `test_case_2a_axial_hot.csv`, `coupling_history.csv`, `coupling_summary.json`, `coupled_fields_3d.npz` e `gui_result.json`).
- **ParaView & Pós-Processamento Padrão (`src/pysubchannel/io/`):**
  - `vtk_export.py`: suporte a `extra_cell_data` / `extra_rod_data` e nova função `export_multiblock_vtm(...)` (exportada em `pysubchannel.io`).
  - `input_file.py` / `schema.py` / `cli.py` / `yaml_bridge.py` / `examples/**/*.yaml`: defaults de `outputs.summary_json`, `outputs.outlet_csv`, `outputs.axial_csv` e `outputs.vtk` alterados para `true` (opt-out via `vtk: false` ou `--no-vtk`).
  - `runner.py`: helper reutilizável `export_standard_outputs(...)` gravando malhas em `vtk/` e guarda em `run_simulation_input(...)` evitando escrita em `Path.cwd()` em execuções puramente em memória.
- **Carregamento Completo de `*_RES/` na Web GUI (`src/pysubchannel/gui/`):**
  - `result_store.py` (`list_result_dirs(..., max_depth=1)`) e `workspace.py` (`max_depth=2`) para detectar automaticamente resultados em subpastas do `workdir`.
  - `service.py`: reconstrução automática de `gui_result.json` a partir de `checkpoint.npz` + `input_snapshot.yaml` quando ausente, resolução automática de pasta pai contendo um único `*_RES`, `build_gui_result_from_built_session(...)`, coleta de artefatos (`meta.artifacts`) e metadados de acoplamento (`coupling`), e `export_last_vtk()` funcional também sobre resultados carregados.
  - `server.py`: suporte a download seguro de artefatos do resultado carregado (inclusive fora do `workdir`, mantendo bloqueio contra *path traversal* `403`) e MIME types para `.vtm`/`.npz`.
  - `static/index.html`, `static/app.js`, `static/styles.css`: botões **Abrir Resultado (`*_RES`)...**, links ParaView automáticos na barra superior, cards **Arquivos ParaView & Pós-Processamento** e **Acoplamento Neutrônica ↔ Termohidráulica** na aba **Dados & Tabela** e preenchimento automático dos gráficos de acoplamento.

### Alterado
- `.gitignore`: adicionados `*_RES/`, `*_coupled_run/`, `*.vtm` e `*.pvd` para manter saídas locais fora do controle de versão.

---

## [0.5.3] — 2026-12-19 *(Paradigma de Arquivos, Exemplos Temáticos Protegidos, `NOME_RES` & Condição Inicial)*

### Adicionado
- **Remapeamento Axial de Checkpoints & Condição Inicial (`docs/PHYSICS_SPEC.md` §12.7, `src/pysubchannel/session.py`):**
  - `SessionCheckpoint.z_nodes` persistido em `.npz` como `geom_z_nodes` (compatibilidade retroativa com checkpoints antigos).
  - Função `remap_checkpoint_axial(...)` com interpolação linear em coordenada axial normalizada $\xi \in [0, 1]$ (preservando `inf` em `dnbr`/`chf` e validando topologia `(n_ch, n_gap)`).
  - `SubchannelSession.apply_initial_condition(..., allow_axial_interpolation=True, reset_time=False, for_transient=False)` suportando *warm-start* estacionário (preservando novas CCs/potência) e *restart*/continuação transiente (auto-inicializando `fuel_state` e `kinetics_state` ausentes).
- **Catálogo Temático de Exemplos & Proteção `is_example` (`src/pysubchannel/io/examples_catalog.py`, `examples/`):**
  - Reorganização de `examples/` em subpastas temáticas: `bundles/`, `grids_and_materials/`, `full_core/`, `transients/`, `benchmarks_psbt/`, `optimization_dakota/`, `multiphysics_coupling/` e `scripts/`.
  - Proteção contra sobrescrita para arquivos dentro de `examples/`, com `case.is_example: true` em YAML ou `# pysubchannel-example: true` nas primeiras 15 linhas (inclusive para arquivos-exemplo próprios do usuário fora de `examples/`).
  - Novo bloco opcional `initial_condition:` e campo `case.is_example` em `io/schema.py` e `io/input_file.py` com validação *banana*.
- **Armazenamento Padronizado `<workdir>/<NOME>_RES/` (`src/pysubchannel/io/result_store.py`, `io/runner.py`, `io/cli.py`):**
  - Bundle completo por simulação (`manifest.json`, `input_snapshot.yaml`, `checkpoint.npz`, `gui_result.json`, `transient_frames.json`, `core_drilldowns.json`, `summary.json`, CSVs e subpastas sob demanda `vtk/`, `dakota/`, `coupling/`) com detecção de defasagem (`stale`) via hash SHA-256 do snapshot.
  - CLI alinhada com `--workdir`, subcomando `pysubchannel examples` (mantendo alias `presets`) e remoção automática da flag `is_example` em `pysubchannel init -o`.
- **GUI Web Baseada em Arquivos (`src/pysubchannel/gui/`):**
  - Novos módulos `workspace.py` (persistência de `workdir` e recentes em `~/.pysubchannel/gui_state.json`, atalhos rápidos, enumeração rápida de drives via `GetLogicalDrives`, criação segura de pastas e listagem instantânea sem `tkinter`) e `yaml_bridge.py` (patch cirúrgico do formulário lateral no YAML preservando blocos avançados não mapeados).
  - Navegador de arquivos web embutido leve (`/api/fs/list`, `/api/fs/mkdir`) + importação nativa do navegador (`<input type="file">` e *Drag-and-Drop* via `/api/case/open-content`), eliminando completamente o subprocesso `tkinter` (`file_dialogs.py` removido).
  - Barra fixa de projeto (**Novo / Abrir / Exemplos / Salvar / Salvar como / Resultados & CI**), tela inicial redesenhada, modais de exemplos/resultados/navegador de arquivos, badge `loaded`/`stale` e endpoints REST `/api/bootstrap`, `/api/examples*`, `/api/workspace*`, `/api/fs/*`, `/api/results/*`, `/api/case/*` e `/api/download-artifact`.

### Removido
- Presets hardcoded da interface gráfica (`get_presets_catalog`, `get_transient_presets_catalog`) e diretório `src/pysubchannel/io/presets/` + módulo `io/presets.py`, substituídos integralmente por arquivos YAML em `examples/` e `io/examples_catalog.py`.

---

## [0.5.0] — 2026-12-19 *(Onda 5 — Acoplamento Multifísico & Incerteza Numérica GCI)*

### Adicionado
- **Deformação Axial 2D Isolada & `pressure_out` Vetorial (Anéis 0A–2):**
  - Campos opcionais 2D (`area_z`, `wetted_perim_z`, `heated_perim_z`, `dh_z`, `gap_width_z`) em `SubchannelGeometry`, novo módulo isolado `src/pysubchannel/backends/numba_cpu_deformed.py` com kernels `@njit(cache=True)` estacionários e transientes (despacho automático somente quando `geom.has_axial_deformation` é `True`, preservando os kernels 1D de `numba_cpu.py` 100% intocados).
  - Contorno de saída vetorial `pressure_out` em `SubchannelSession.set_inlet_bc(...)` e leitura via `get_outlet_boundary()`.
  - Métodos de acoplamento termo-mecânico na sessão: `set_axial_geometry_deformation`, `clear_axial_geometry_deformation`, `apply_rod_radius_deformation`, `set_external_rod_wall_heat_flux`, `set_external_fuel_doppler_temperature`, adição de `"t_bulk"` + HTC real em `get_structural_boundary()` e persistência completa em `SessionCheckpoint` (memória e `.npz`).
- **Camada Multifísica Desacoplada (`src/pysubchannel/coupling/`, Anel 3):**
  - `mesh_mapper.py`: `MeshMapper` conservativo em potência, vazão e fluxo entálpico ($\dot{m} h$) com modos 1:1 (`identity_1to1`), axial 1D, caixas 2D CSR, grade cartesiana 3D, células não estruturadas e nuvem de pontos.
  - `relaxation.py`: relaxação Picard fixa, Robbins-Monro e Aitken $\Delta^2$.
  - `uncertainty.py`: extrapolação de Richardson e **GCI** (Celik et al., 2008; Vieira et al., 2020) para QoIs escalares e perfis axiais com $U_{\text{num}} = \sqrt{U_d^2 + U_{\text{MC}}^2 + U_{\text{iter}}^2}$.
  - `openmc_adapter.py` & `serpent_adapter.py`: drivers `OpenMCLibDriver`, `OpenMCSubprocessDriver`, `SerpentIFCDriver` (IFC tipo 2 regular e tipo 7 não estruturado 1:1 com convenção de densidade negativa `-rho_g_cm3` e parser `*_res.m`), `SurrogateNeutronicsDriver` e `OpenMCCoupler` com critério estatístico MC opcional ($\sigma(k_{\text{eff}})$ / $\sigma(P)$) e preservação da condução 1D de varetas para feedback Doppler real.
  - `precice_adapter.py` & `orchestrator.py`: adaptador preCICE v3 (*import lazy*), modos `mass_flow_enthalpy`/`velocity_temperature`, `robin_neumann`/`dirichlet_deformation`, checkpointing implícito via `SessionCheckpoint`, gerador `generate_precice_config_xml` para cenários 2/3/4-way e `Multiphysics4WayOrchestrator`.
  - `fmi_adapter.py`: `PySubchannelFMUSlave` (FMI 2.0 CS bidirecional com `inlet_bc_type="enthalpy"|"temperature"`, `power_factor` funcionando com ou sem cinética PKE, `get/set/serialize/deserialize_fmu_state`), exportação `.fmu` ZIP portátil (ou `pythonfmu` lazy), `FmpySlaveWrapper` lazy, `SimplePrimaryLoopModel` e `FMICoSimMaster` (explícito e implícito com rollback).
- **YAML, CLI, Exemplos & GUI Estúdio de Acoplamento:**
  - Bloco opcional `coupling:` com validação *banana* em `io/schema.py` e `io/input_file.py`; subcomandos `pysubchannel coupling status|precice-config|export-fmu|fmi-manifest|gci-demo` em `io/cli.py`.
  - Exemplos autônomos em `examples/coupling/` e `examples/inputs/acoplamento_multifisico_demo.yaml`.
  - Nova aba ativa **Acoplamento** na GUI Web (`pysubchannel-gui`) com 3 sub-abas (**OpenMC/Serpent & GCI**, **preCICE 2/3/4-Way**, **FMI 2.0 Co-Sim**), badges de dependências opcionais, download de `.xml`/`.fmu` e gráficos SVG nativos.
  - Especificação normativa atualizada em `docs/PHYSICS_SPEC.md` (Seção 12), `docs/ARCHITECTURE.md` e `docs/INPUT_FILE_SPEC.md`.

---

## [0.4.0] — 2026-12-19 *(Onda 4 — Solver Transiente Implícito, Cinética Pontual 0D & Calor de Decaimento)*

### Adicionado
- **Cinética Pontual 0D & Calor de Decaimento (`src/pysubchannel/data/kinetics.yaml`, `src/pysubchannel/core/kinetics.py`, `core/database.py`):**
  - Banco declarativo `kinetics.yaml` com presets `u235_thermal_keepin`, `pu239_thermal_keepin`, `pwr_uo2_boc`, `pwr_uo2_eoc`, curvas de decaimento **ANSI/ANS-5.1-1979 (23 grupos)** e **ANS-73 (11 grupos)** e cadeia actinídea `U-239 → Np-239`.
  - Avanço exponencial exato (`-expm1`) para 6 grupos de precursores de nêutrons atrasados e grupos de decaimento, normalização exata de equilíbrio $P_0 = P_{\text{imm},0} + P_{\text{decay},0}$ para qualquer `operating_time_s` (padrão `3,1536e7 s` = 1 ano; suporta `inf`) e feedback de reatividade Doppler/moderador/densidade.
  - Tabelas `cp(T)` em `src/pysubchannel/data/materials.yaml` e novos materiais `inconel_600`, `boron_nitride`, `alumina` e `psbt_heater_uniform`.
- **Condução Radial 1D Transiente & Tubo Aquecedor Elétrico PSBT (`src/pysubchannel/core/fuel.py`):**
  - Kernels `@njit(cache=True)` TDMA acoplados com calor específico efetivo `cp_eff` / energia interna exata `u(T)` (`compute_rod_stored_energy_j`), suporte a `rod_type="heater_tube"` (oco ou com isolante interno `BN`/`Al2O3` e espessura axialmente variável `r_clad_inner_z`) e `solve_core_fuel_rods_transient` em topologia CSR.
- **Solver SIMPLE Transiente Implícito pré-CHF (`src/pysubchannel/backends/numba_cpu.py`, `backends/linear_solvers.py`, `backends/base.py`):**
  - `solve_transient_step` Backward Euler (massa, momento e energia com estabilização de compressibilidade desligada em modo *polish*), guardas explícitas do envelope pré-CHF (`m_dot >= 0`, `h <= h_g`) e preservação integral (bit-a-bit) de `solve_steady_state`.
- **Sessão, Checkpoints, Picard *Tight* & Aranha Dinâmica (`src/pysubchannel/session.py`, `core/state.py`, `core/core_map.py`):**
  - `SessionCheckpoint` em memória e `.npz` atômico (`allow_pickle=False`), `SubchannelSession.solve(dt=...)` / `solve_monitored(...)` com aviso `UserWarning` em partida fria, sub-stepping automático (`dt/2` até `transient_dt_min`) com *rollback* limpo, laço Picard *tight* `cinética/decaimento ↔ vareta ↔ fluido`, `DNBR` baseado em fluxo de parede real `q''_wall`, balanço de energia combinado (fluido + vareta + $-V\Delta P/\Delta t$) e `CoreModel.with_spider_insertion(...)`.
- **Interface YAML, CLI, ParaView `.pvd` & Exemplos (`src/pysubchannel/io/`):**
  - Blocos `transient:`, `kinetics:` e `decay_heat:` em `schema.py`/`input_file.py` com validação *banana*, unidades temporais/reatividade (`ms`, `min`, `h`, `d`, `yr`, `pcm`, `$`, `dk/k`), curvas `TimeSchedule` (inline/CSV) e `PowerField3DSchedule` (`.npz` e `.h5` com leitura fatiada lazy), `TransientRunner` com snapshots decimados, `export_pvd_collection` em `vtk_export.py` e comando CLI `pysubchannel db kinetics [nome]`.
  - Documentação atualizada em `docs/PHYSICS_SPEC.md` (Seção 11), `docs/ARCHITECTURE.md` e `docs/INPUT_FILE_SPEC.md`, além de 4 exemplos prontos em `examples/inputs/`: `transiente_lofa_pwr3x3.yaml`, `transiente_scram_decaimento.yaml`, `transiente_ria_cinetica.yaml` e `transiente_psbt_7t_dp.yaml`.
- **Interface Gráfica Web Transiente (`src/pysubchannel/gui/`):**
  - Seletor `Estacionário / Transiente`, 5 presets (`scram_decay`, `lofa_coastdown`, `power_ramp`, `depressurization`, `ria_pke`), editor de curvas `[t, valor]`, *toggles* de PKE 0D e calor de decaimento, streaming SSE de eventos `transient_step` com botão `STOP`, nova aba **Série Temporal** com gráficos SVG nativos, barra de *playback* acoplada aos mapas 2D/1D e exportação `timeseries.csv` / `.zip` `.pvd`+`.vtu`.
- **Validação OECD/NEA PSBT `v0.4.0` (`validation/psbt/results/v0.4.0/`):**
  - Adicionados `build_bundle_rod_power`, `build_psbt_heater_rod_spec`, `run_section_34_transient_b7_dynamic` e `run_section_36_transient_dnb_dynamic` (paralelizados via `ProcessPoolExecutor` com `--transient-dt 0.2` padrão), preservando os resultados quase-estacionários lado a lado e **regressão zero (`delta = +0,0000`)** nas 7 métricas estacionárias/QS frente à `v0.3.0`.
  - **7T dinâmico (`dt = 0,2 s`):** RMSE médio reduzido de `0,0572` (QS) para **`0,0537`** (`-6,1%`; `SCF 0,0431`), com `max_mass_err = 5,73e-16` e `max_energy_err = 1,16e-12` (abaixo da meta inicial `0,050` devido ao viés estacionário de vazio na cota superior do `7T_DP`, `0,0957` vs. SCF `0,0743`, documentado em `validation/psbt/results/v0.4.0/REPORT.md`).
  - **DNB transiente 11T/12T (`dt = 0,2 s`):** RMSE relativo de potência crítica **`1,57%`** (vs. `1,55%` QS e `2,51%` SCF).

### Corrigido
- **Cache miss do dispatcher Numba em kernels transientes (`src/pysubchannel/backends/numba_cpu.py`):** passagem explícita dos argumentos default em `solve_pressure_correction_pcg_ssor_transient_kernel` (`600, 1.45`), `_solve_energy_implicit_transient_kernel` e `_solve_energy_implicit_transient_kernel_colored_parallel` (`250, 1.0e-13`), eliminando recompilação/re-dispatch `Dispatcher._compile_for_args` a cada iteração externa.
- **Estabilidade transiente em `dt` pequeno, guardas PKE/finitude e playback na GUI (`docs/PHYSICS_SPEC.md`, `core/kinetics.py`, `session.py`, `backends/numba_cpu.py`, `backends/linear_solvers.py`, `io/transient_runner.py`, `gui/`):** forma de continuidade subtraída (Patankar/CTF) nos kernels implícitos de energia transiente (serial e paralelo colorido), *fallback* de compressibilidade líquida em ebulição sub-resfriada, sub-relaxação contínua de densidade e polimento em dois estágios, guardas de denominador/overflow na cinética pontual 0D e de finitude/singularidade em `solve_pressure_correction_direct`/`solve_transient_step` (eliminando `RuntimeWarning` e `MatrixRankWarning`), sub-relaxação de feedback Picard, captura de campos completos por snapshot (`fields_cell`, `fields_node`, `fuel`, `core_assemblies`) para animação real dos mapas 2D/1D/radiais no *playback*, qualificação automática de unidades padrão nas curvas transientes (`pcm`, `MPa`, `C`/`K`) com preservação de curvas compatíveis ao ativar PKE, e exibição explícita de falhas/*rollback* no `#error-banner` e status da GUI.

---

## [0.3.2] — 2026-12-13 *(Núcleos Heterogêneos, Elementos Combustíveis Distintos & Combustível Anômalo)*

### Adicionado
- **Elementos Combustíveis Distintos no Mesmo Núcleo (`src/pysubchannel/core/core_map.py`):**
  - Nova especificação opcional `CoreAssemblyTypeSpec` aceita em `ReactorCoreBuilder(..., assembly_types=..., assembly_type_map=...)` permitindo distribuir elementos de projetos/fornecedores distintos dentro da mesma grade estrutural do núcleo (`assembly_pitch`, `height`), variando diâmetros de varetas/tubos guias, arranjo de tubos guias, passo/malha local, bocais inferior/superior (`lower_nozzle_k`, `lower_nozzle_blockage`, `upper_nozzle_k`, `upper_nozzle_blockage`), grades espaçadoras e propriedades radiais 1D da vareta.
  - Combinação convexa ponderada por área ($f_{i,t} = A_{i,t}/A_i$) em subcanais compartilhados (`boundary_mode="shared"`) na interface entre tipos distintos e conexão 1-para-$N$ automática entre redes de passo ou `n_rods` diferentes.
  - Metadados de tipo propagados em `AssemblySlotInfo`, `AssemblySummary`, `CoreModel`, tabelas CSV (`assemblies.csv`), `summary.json`, GUI drill-down e campo `assembly_type_id` no VTK 3D (`export_core_vtu`).
- **Modelagem Exata de Combustíveis Anômalos (Dilatação/*Swelling*, *Bowing* Lateral & Bloqueios Axiais):**
  - `rod_diameter_overrides` (dilatação/*ballooning* de pinos individuais) e `rod_bowing_offsets` (deslocamento lateral `[dx, dy]`) compilados via interseção analítica fechada círculo–retângulo (`circle_rect_area_and_arc`, conservando exatamente área $\pi R^2$ e perímetro $2\pi R$ à precisão de máquina $< 10^{-15}$), largura de gap euclidiana exata $s_g = \|\mathbf{x}_b - \mathbf{x}_a\| - (R_a + R_b)$, repartição angular exata de potência vareta→subcanal e guarda física estrita contra colisão/interpenetração entre pinos.
  - `LocalAxialBlockageSpec` e compilador heterogêneo de grades (`build_heterogeneous_grid_aligned_z_nodes`, `compile_heterogeneous_core_spacer_grids` em `src/pysubchannel/core/grids.py`): alinha a malha axial compartilhada `z_nodes` à união das faces das grades e bloqueios axiais de todos os tipos ativos, distribuindo perdas $K$ / Rehme $\varepsilon^2$ de forma conservativa ($\Delta z_n / L_g$) em grades multi-célula e aplicando bloqueios axiais Idelchik/Borda-Carnot por elemento inteiro ou por subcanais específicos `[iy, ix]`.
- **Condução Radial 1D Heterogênea por Vareta (`src/pysubchannel/core/fuel.py`, `session.py`):** `solve_core_fuel_rods` aceita arrays SoA contíguos por vareta (`rod_r_fuel`, `rod_r_clad_inner`, `rod_r_clad_outer`, `rod_h_gap`), preservando fluxo térmico de superfície exato em elementos de diferentes diâmetros, varetas dilatadas e elementos anômalos com *gap* degradado.
- **Interface YAML Estilo OpenMC + Diagnóstico "Banana" (`src/pysubchannel/io/`):**
  - Novas chaves opcionais em `geometry` (`assembly_types`, `assembly_type_map`, `assembly_type_overrides`, incluindo `rod_diameter_overrides`, `rod_bowing_offsets`, `local_blockages`, `lower_nozzle_k`, `upper_nozzle_k`, `spacer_grids` e `fuel` por tipo) com suporte completo a unidades (`mm`, `um`, `m`, `W/(m^2*K)`), round-trip YAML e validação *banana* (incluindo sugestões de typo e detecção antecipada de colisão de pinos).
  - Novo preset oficial legível [`src/pysubchannel/io/presets/core_heterogeneous_mixed.yaml`](src/pysubchannel/io/presets/core_heterogeneous_mixed.yaml) (11º preset oficial) e exemplo didático [`examples/inputs/nucleo_heterogeneo_anomalo.yaml`](examples/inputs/nucleo_heterogeneo_anomalo.yaml).
- **Integração Completa na Interface Gráfica Web (`src/pysubchannel/gui/`):**
  - Novos presets no módulo **Reator Completo**: **Núcleo Heterogêneo 3×3 + Anômalo**, **Reator SMR NuScale NPM-160 (37 elem., H = 2,0 m)** e **Reator SMR Customizado (21 elem. 7×7 do zero)**, além de painel dedicado na sidebar (*Elementos Distintos & Anômalo*) com preenchimento rápido de exemplo para `assembly_types` e mapa/sobrescritas.
  - Visualização 2D do núcleo aprimorada com campo categórico `assembly_type_id` (*Tipo de Elemento* + legenda por tipo), badge de heterogeneidade, destaque tracejado âmbar para elementos com bloqueio axial localizado e exibição do tipo/bloqueios no tooltip, *drill-down* e inspetor.
  - Nova aba **Arquivo YAML** (Studio de entrada única + validador *banana* em tempo real) com navegador de todos os 11 presets oficiais e 7 exemplos didáticos, upload/download `.yaml`, geração automática de YAML a partir da configuração atual da GUI (`POST /api/yaml/export`), validação interativa (`POST /api/yaml/validate`) e execução com streaming SSE no Console e visualizações completas (`POST /api/yaml/run` e `/api/yaml/start`).
- **Especificação & Testes:** Seção 10.6 em `docs/PHYSICS_SPEC.md`, atualização de `docs/INPUT_FILE_SPEC.md` e novas suítes `tests/test_heterogeneous_core.py` e expansão de `tests/test_gui.py` (verificação analítica da interseção círculo–retângulo e conservação exata de área/perímetro/gaps sob *bowing*, conservação exata de massa/energia em núcleos heterogêneos, simetria 2×2 heterogênea, desvio de vazão por bocal/grade/diâmetro, bloqueio axial localizado, condução 1D por vareta, YAML round-trip, erros *banana* e novos endpoints/presets da GUI).

---

## [0.3.1] — 2026-12-13 *(Interface por Arquivo Único YAML Estilo OpenMC + Recurso "Banana" Estilo OpenFOAM)*

### Adicionado
- **Camada de Arquivo Único de Entrada (`src/pysubchannel/io/input_file.py`, `io/schema.py`, `io/units.py`, `io/runner.py`):**
  - Entrada declarativa em arquivo único `.yaml` / `.json` cobrindo todos os modos físicos do PySubchannel: **`bundle`** (feixes e elementos completos `westinghouse_17x17`, `kwu_16x16`, `westinghouse_16x16`, tubos guias, grades espaçadoras e perfis radiais/axiais), **`core`** multi-escala (BEAVRS 17×17, mini-núcleos e `core_mask` customizado em 0/1 ou ASCII, `lumped_1ch`/`lumped_4ch`/`zooming`/`pin_by_pin`, canal de *bypass*, bocais inferior/superior, bloqueios locais parciais/totais e aranha RCCA) e **`psbt`** (subcanais S1–S4 e feixe 5×5 B5 com casos oficiais embutidos).
  - **SI estrito + unidades explícitas opcionais (`io/units.py`):** números puros são sempre interpretados no SI; strings legíveis com unidade (`15.5 MPa`, `296 C`, `12.6 mm`, `24 kW/m`, `3411 MW`, `10000 W/(m^2*K)`) são convertidas na fronteira do Anel 3 preservando 100% o contrato SI do núcleo.
  - **API Python estilo OpenMC (`pysubchannel.io`):** `SimulationInput.from_file(...)`, `from_yaml(...)`, `from_dict(...)`, `from_template(...)`, `to_yaml(...)`, `build()`, `run()` e `run_input_file(...)`, com exportação opcional integrada de `summary.json`, tabelas CSV (`outlet.csv` / `assemblies.csv` e perfil axial `axial_hot.csv`) e malhas 3D VTK (`.vtu`).
- **Diagnóstico Interativo "Banana" Estilo OpenFOAM (`src/pysubchannel/io/schema.py`):**
  - Qualquer entrada inválida, erro de digitação, unidade incompatível, número fora da faixa física, inconsistência cruzada (ex.: `rod_diameter >= pitch`, `t_inlet >= T_sat`), campo obrigatório ausente ou consulta explícita com `banana` (ou `?` / `help`) dispara `InputValidationError` com formato padronizado **`"Ops! Isso não está certo ... Esperamos por algo assim:"`**, rastreamento de **número da linha YAML**, detecção de chaves duplicadas, sugestões de typo (`Você quis dizer ...?`), descrição curta da variável, lista completa de opções ou faixa numérica/unidades aceitas e bloco **`Mínimo necessário para rodar`** quando faltam campos obrigatórios.
- **Presets Oficiais como Arquivos YAML Legíveis (`src/pysubchannel/io/presets/`, `io/presets.py`):** todos os 10 presets oficiais (`pwr_3x3.yaml`, `westinghouse_17x17.yaml`, `kwu_16x16.yaml`, `westinghouse_16x16.yaml`, `core_beavrs_17x17.yaml`, `core_minicore_3x3.yaml`, `core_nuscale.yaml`, `core_custom_reactor.yaml`, `psbt_b5_51121.yaml` e `psbt_s1_12223.yaml`) são arquivos YAML completos, comentados e diretamente executáveis (sem parâmetros escondidos em Python), suportando herança via `preset: <nome_ou_caminho.yaml>` no topo do arquivo ou em `geometry.preset` e inspeção direta via `pysubchannel presets [nome]`.
- **CLI Unificada (`pysubchannel` / `python -m pysubchannel`, `src/pysubchannel/io/cli.py`, `src/pysubchannel/__main__.py`):**
  - `pysubchannel run caso.yaml` (ou atalho `pysubchannel caso.yaml`), `pysubchannel validate caso.yaml [--check-build]`, `pysubchannel presets [nome]`, `pysubchannel init [preset] [-o caso.yaml]`, `pysubchannel schema [caminho]` (aliases `banana`, `help-input`) e `pysubchannel --version`.
- **Especificação, Exemplos e Testes:** criado `docs/INPUT_FILE_SPEC.md`, atualizado `docs/ARCHITECTURE.md` (Anel 3), adicionados 6 arquivos YAML prontos em `examples/inputs/` — destacando o reator SMR **NuScale NPM-160** (`nuscale_smr.yaml`, 37 elementos NuFuel-HTP2™ 17×17 em circulação natural) e o exemplo didático de reator criado 100% pelo usuário (`reator_customizado_completo.yaml`, 21 elementos 7×7 sem presets ocultos), além de `pwr_3x3.yaml`, `westinghouse_17x17.yaml`, `beavrs_quarter_zooming.yaml` e `psbt_b5_51121.yaml` — e nova suíte abrangente `tests/test_input_file.py` validando todos os fluxos *banana*, presets em arquivo, conservação exata, caso analítico 1D, simetria 2×2, núcleo multi-escala, PSBT, round-trip YAML e CLI.

### Corrigido
- **Aquecimento gama volumétrico em canal de *bypass* sem parede aquecida (`src/pysubchannel/backends/numba_cpu.py`):** nos kernels de propriedades bifásicas e DNBR (`_update_properties_two_phase_kernel*` e `_compute_dnbr_kernel*`), canais com perímetro aquecido nulo (`heated_perim[i] <= 1e-12`, como o canal de *bypass* com `gamma_heating_fraction > 0`) agora usam $q''_{\text{wall}} = 0$ em vez de dividir $q'$ por `1e-12`, preservando o aquecimento volumétrico da entalpia sem disparar ebulição subresfriada de parede nem DNBR espúrios (efeito zero em todos os canais com varetas aquecidas e na linha de base PSBT).

---

## [0.3.0] — 2026-12-13 *(Onda 3 — Análise Multi-Escala de Núcleo PWR, Bocais, Bloqueios & Aranha RCCA)*

### Adicionado
- **Construtor Multi-Escala de Núcleo (`src/pysubchannel/core/core_map.py`):** `ReactorCoreBuilder` e `CoreModel` com suporte a mapas 2D arbitrários e preset **Westinghouse 17×17 VERA/BEAVRS (193 elementos)** em simetria **`360°` (`full`)** e **`1/4` (`quarter`)** (com preservação exata de centroide físico para equivalência 1/4 vs. 360°), fidelidades **`lumped_1ch`**, **`lumped_4ch`**, **Zooming 2-way monolítico** e **Full-Core `pin_by_pin`** (~14.076 subcanais em 1/4 BEAVRS), fronteiras inter-elemento `shared` (padrão CTF/SUBCHANFLOW) e `split`, canal de **bypass** paralelo auto-calibrado (`CoreBypassSpec`) e agregação sem dupla contagem (`summarize_by_assembly`).
- **Bocais Inferior/Superior, Bloqueios Parciais/Totais e Posição da Aranha RCCA (`src/pysubchannel/closures/nozzles.py`, `core/geometry.py`, `core/core_map.py`, `backends/numba_cpu.py`):**
  - Fechamentos puros `@njit(cache=True)` em SI: `blockage_loss_coefficient` (Idelchik / Borda-Carnot) e `spider_proximity_factor` (decaimento exponencial normalizado entre ARO=0 e ARI=1).
  - Especificações `LowerNozzleSpec`, `UpperNozzleSpec` e `SpiderSpec` para perdas localizadas nos bocais, *orificing*, bloqueios locais **parciais** ($\varepsilon \in (0, 1)$) ou **totais** ($\varepsilon = 1 \Rightarrow \dot{m}_{\text{in},i}=0$ ou $\dot{m}_{\text{out},i}=0$ com 100% de redistribuição lateral conservativa e validação topológica de bloqueio total inválido), além de perda de carga adicional no topo devida à proximidade da aranha de barras de controle.
- **Pleno Inferior de Pressão Uniforme e Solver Escalável Paralelo (`src/pysubchannel/backends/linear_solvers.py`, `backends/numba_cpu.py`, `backends/base.py`):**
  - Modo `inlet_bc_mode="uniform_pressure"` com nó de pressão de pleno acoplado implicitamente ao sistema SPD de $P'$, equalizando a pressão de entrada entre elementos ativos e *bypass* com conservação exata da vazão total.
  - Kernels Numba paralelos (`@njit(cache=True, parallel=True)`) ativados automaticamente para `n_ch >= 64`, energia Gauss-Seidel paralela por coloração de grafo, PCG matrix-free com pré-condicionador simétrico V-cycle de 2 níveis (`Line-TDMA` axial + espaço grosso de Galerkin, `linear_solver="pcg_2level"`), integração opcional MIT com **`pyamg`** (`pip install -e ".[fullcore]"`, `linear_solver="pcg_pyamg"` com cache de hierarquia AMG) e trava de segurança `direct_solver_max_unknowns` contra explosão de RAM no `spsolve`.
- **Condução Radial 1D Generalizada em CSR (`src/pysubchannel/core/fuel.py`, `session.py`):** `solve_core_fuel_rods` paralelo para topologias arbitrárias vareta↔subcanais (pinos reais finos e varetas representativas *coarse*), `SubchannelSession.from_core(...)`, `set_core_power(...)` e contorno termo-estrutural por vareta em `get_structural_boundary()`.
- **Exportação VTK Binária Base64 & GUI Reorganizada (`src/pysubchannel/io/vtk_export.py`, `gui/`):** `export_core_vtu(..., binary=True)` vetorizado em binário base64 (zero dependências externas, escalável para $>10^5$ células); interface web reorganizada em **3 abas master** (**Subcanal** com módulo Dakota, **Reator Completo** com 5 presets incluindo 1/4 BEAVRS pino-a-pino, controles de bocais/bloqueios/aranha, mapa 2D + *drill-down* via `GET /api/core/assembly`, e **Acoplamento** *Soon*); **aba Console/Terminal em tempo real** (streaming SSE `/api/simulate/start|stream|cancel`, gráfico ao vivo $\log_{10}$ dos resíduos SIMPLE, avisos proativos de instabilidade do `pcg_pyamg` e detecção de oscilações); **botão Parar (`STOP`)** com cancelamento seguro no solver; e exemplo didático `examples/run_core_multiscale.py`.
- **Especificação, Governança e Testes:** Seção 10 de `docs/PHYSICS_SPEC.md`, atualização de `docs/ARCHITECTURE.md` e `tests/test_architecture.py` (Anel 2 `core_map` e guarda `pyamg`), nova suíte `tests/test_core_multiscale.py` (incluindo caso real 1/4 BEAVRS 17×17 `pin_by_pin` com `n_z=12` e teste `pyamg`) e linha de base congelada `validation/psbt/results/v0.3.0/` confirmando **delta `+0,0000`** em todas as métricas PSBT frente à `v0.2.5`.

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
