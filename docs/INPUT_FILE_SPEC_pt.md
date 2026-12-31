> **English version:** [INPUT_FILE_SPEC.md](INPUT_FILE_SPEC.md)

# Especificação da Interface por Arquivo Único de Entrada — PySubchannel (`v0.5.3`)

Este documento define o contrato normativo da camada de entrada declarativa por arquivo único (**Anel 3 — `src/pysubchannel/io/`**), inspirada na ergonomia declarativa do **OpenMC** e no recurso de diagnóstico **"banana"** do **OpenFOAM**.

---

## 1. Princípios de Projeto e Fronteira Arquitetural

1. **Arquivo Único Autocontido (YAML / JSON):** toda a configuração de uma análise — geometria (feixe, elemento completo, núcleo multi-escala ou benchmark PSBT), grades espaçadoras, bocais/bloqueios/aranha RCCA, condições operacionais, fluido, condução radial 1D na vareta, controles do solver SIMPLE, limites de projeto e saídas — reside em um único arquivo `.yaml` (ou `.yml` / `.json`).
2. **Isolamento Estrito no Anel 3 (`io/`):** toda leitura de arquivos, conversão opcional de unidades legíveis para SI e exportação de resultados vivem exclusivamente em `src/pysubchannel/io/`. Os núcleos numéricos (Anéis 0A–2) continuam recebendo exclusivamente objetos/arrays em **SI estrito (`float64`)**.
3. **Unidades SI como Padrão + Unidades Explícitas Opcionais:**
   - Todo número puro no arquivo é interpretado estritamente em **SI** (`m`, `Pa`, `K`, `W`, `W/m`, `kg/s`, `kg/(m²·s)`, `W/(m²·K)`, `°` para ângulo de aleta).
   - Opcionalmente, o usuário pode informar strings com unidade explícita (ex.: `15.5 MPa`, `296 C`, `12.6 mm`, `24 kW/m`, `3411 MW`, `10 kW/(m^2*K)`), convertidas de forma determinística para SI na camada `io/units.py`.
4. **Recurso "Banana" (Diagnóstico Interativo Estilo OpenFOAM):**
   - Qualquer valor inválido, tipo incorreto, unidade incompatível, número fora de faixa física, chave desconhecida (typo), inconsistência física cruzada ou campo obrigatório ausente gera `InputValidationError` com o formato canônico:
     - Cabeçalho amigável: `Ops! Isso não está certo ...`
     - Explicação curta (`O que é:`) lembrando o significado físico/numérico da variável.
     - Seção `Esperamos por algo assim:` listando **todas as opções válidas** (para variáveis de escolha, com descrição de cada opção), ou o **tipo numérico + unidade SI + unidades aceitas + faixa física** (para números), ou as **chaves válidas da seção** (para chaves desconhecidas/seções).
     - Sugestão automática de correção (`Você quis dizer ...?`) para erros de digitação.
     - Para campos obrigatórios faltantes (ou arquivo vazio/`banana`), inclui sempre um bloco **`Mínimo necessário para rodar`** pronto para copiar e colar.
   - O usuário pode escrever literalmente `banana` (ou `?` / `help`) em qualquer variável, seção ou no topo do arquivo para consultar rapidamente as opções e o significado esperado via `pysubchannel validate caso.yaml` ou `pysubchannel run caso.yaml`.
   - Todos os erros do arquivo são coletados e reportados de uma só vez, indicando o **número da linha** no YAML sempre que disponível.

---

## 2. Estrutura Canônica do Arquivo Único

```yaml
preset: ./meu_caso_base.yaml  # Opcional: herda qualquer arquivo YAML do usuário ou exemplo (ex.: bundles/pwr_3x3)

case:                    # Opcional: metadados de identificação
  name: meu_caso
  description: "Descrição breve da análise"
  schema_version: 1
  is_example: false      # Se true, protege o arquivo contra sobrescrita direta na GUI (Save -> Save As)

initial_condition:       # Opcional (v0.5.3): reutiliza pasta NOME_RES ou checkpoint .npz como IC
  enabled: true
  source: ./caso_base_RES   # ou caminho para checkpoint.npz (aceita pasta *_RES)
  allow_axial_interpolation: true  # interpola axialmente se n_z/z_nodes diferir (exige mesmo n_ch, n_gap)
  reset_time: false      # true: reinicia t=0/t_start ao continuar um transiente

geometry:                # Obrigatório: tipo 'bundle', 'core' ou 'psbt'
  type: bundle           # "bundle" | "core" | "psbt"
  ...

operating:               # Obrigatório (opcional quando PSBT usa run_id oficial)
  pressure_out: 15.5 MPa
  t_inlet: 296 C
  ...

spacer_grids:            # Opcional: distribuição orientada por quantidade, preset YAML ou lista por grade
  preset: none           # ID dinâmico de preset YAML em data/spacer_grid_presets/ ou pasta de presets do usuário
  n_grids: 0             # Quantidade de grades escolhida primeiro (>= 0; 0 = feixe sem grades)
  spacing_mode: uniform  # "uniform" (espaçamento igual, padrão) | "individual"
  bottom_end_distance: null # Distância do fundo do feixe (z = 0) ao centro da Grade 1 [m]
  top_end_distance: null    # Distância do centro da Grade N ao topo do feixe (z = H) [m]
  definition_mode: uniform  # "uniform" (todas iguais, padrão) | "individual"
  grid_type: mv          # "mv" | "nmv" | "ifm" | "simple" | "support"
  loss_model: direct     # "direct" (exige k_loss obrigatório) | "rehme" | "detailed_geometric" | "chun_oh_in" | "in_2002_vane" | "idelchik" | "cigarini_donne" | "ctf_paik"
  k_loss: null           # Obrigatório (>= 0) quando loss_model == "direct" (salvo herança de preset/template)
  items: []              # Lista opcional com definições individuais por grade (tipos/modelos/posições distintos)

fluid:                   # Opcional: tabela termodinâmica FluidTable2D
  source: auto           # "auto" | "iapws" | "analytic" | "file"
  cache_path: null

fuel:                    # Opcional: condução radial 1D na vareta combustível
  enabled: true
  ...

solver:                  # Opcional: todos os parâmetros de SolverConfig
  two_phase: true
  void_model: chexal_lellouche
  ...

limits:                  # Opcional: limites de projeto (DesignLimits) para margens
  dnbr_min: 1.30
  ...

outputs:                 # Opcional: exportação automática de resultados (padrão: true para ParaView + CSV/JSON)
  directory: results
  summary_json: true
  outlet_csv: true
  axial_csv: true
  timeseries_csv: true   # CSV de KPIs temporais no modo transiente
  vtk: true              # Malhas 3D .vtu + conjunto MultiBlock .vtm em vtk/ para o ParaView
  vtk_pvd: false         # Coleção ParaView .pvd/.vtu no modo transiente
  vtk_interval: null     # Intervalo opcional entre frames .vtu [s]
  checkpoint_interval: null # Intervalo opcional de checkpoints .npz [s]
  vtk_binary: true
  vtk_fuel_rods: true
  print_summary: true

transient:               # Opcional: solver transiente implícito pré-CHF (v0.4.0)
  enabled: true
  t_start: 0.0 s
  t_end: 10.0 s
  dt: 0.25 s
  dt_min: 1.0e-5 s
  auto_substep: true
  interpolation: linear  # "linear" | "step"
  # Cronogramas: [[t, val], ...], {points|file, interpolation} ou CSV
  power_factor: null     # exclusivo com power, power_3d_file e kinetics.enabled
  mass_flow_factor: null # exclusivo com mass_flow
  t_inlet: null          # exclusivo com h_inlet
  pressure_out: null
  spider_position: null  # requer geometry.type: core + nozzles.upper.spider
  kinetics:
    enabled: false       # PKE 0D (6 grupos)
    preset: pwr_uo2_boc
    alpha_doppler: -3.0 pcm/K
    alpha_moderator: -10.0 pcm/K
    alpha_density: 0.0
    rho_ext: null        # aceita dk/k, pcm, $ / -$ / dollar
  decay_heat:
    enabled: false       # ANSI/ANS-5.1-1979 (23 grupos + U-239/Np-239)
    preset: ans51_1979_u235_thermal
    operating_time_s: 365 d
    safety_factor: 1.0
    include_actinides: true

coupling:                # Opcional: acoplamento multifísico (v0.5.0)
  mode: none             # "none" | "openmc" | "serpent" | "precice" | "fmi" | "four_way"
  relaxation:
    scheme: picard       # "picard" | "robbins_monro" | "aitken"
    omega: 0.5
    omega_min: 0.05
    omega_max: 1.0
    robbins_monro_offset: 1.0
  mapping:
    mode: one_to_one     # "one_to_one" | "conservative_mesh" | "unstructured"
    power_tol: 1.0e-12
  uncertainty_gci:
    enabled: false       # GCI / Richardson (Vieira et al., 2020; Celik et al., 2008)
    mesh_levels: [6, 12, 24]
    safety_factor: 1.25
    mc_coverage_k: 2.0
  openmc:
    driver: surrogate    # "surrogate" | "lib" | "subprocess"
    max_iterations: 20
    tol_power: 1.0e-4
    tol_t_fuel_k: 0.5
    tol_rho_kg_m3: 0.5
    tol_keff_pcm: 10.0
    use_mc_sigma: false
    mc_noise_rel: 0.0
    working_dir: null
  serpent:
    ifc_file: null
    power_file: null
    res_file: null
    material_name: water
  precice:
    scenario: three_way_openfoam_subchannel_offbeat
    config_file: precice-config.xml
    participant_name: PySubchannel
    cfd_inlet_mode: mass_flow_enthalpy  # ou "velocity_temperature"
    structural_mode: robin_neumann      # ou "dirichlet_deformation"
    time_window_size: 0.1 s
    max_time: 1.0 s
  fmi:
    inlet_bc_type: enthalpy             # "enthalpy" | "temperature"
    model_name: PySubchannelFMU
    step_size: 0.1 s
    implicit_coupling: false
```

---

## 3. Modos Suportados e Mínimo Necessário para Rodar

### 3.1 Modo `bundle` (Feixe / Elemento Combustível PWR)
- **Mínimo com geometria explícita:** `geometry.{type: bundle, n_rods, pitch, rod_diameter, height, n_z}` + `operating.{pressure_out, t_inlet, mass_flux|total_mass_flow, q_rod_avg|total_power}`.
- **Mínimo com preset de elemento:** `geometry.{type: bundle, preset: vera_17x17 | beavrs_17x17}` (+ overrides opcionais como `n_z`, `boundary_condition`, `wall_distance`) + `operating.{...}`.
- Suporta `guide_tube_arrangement` (`none`, `vera_17x17`, `beavrs_17x17`, `center`, `custom`), `guide_tube_positions`, `guide_tube_diameter`, `radial_profile` (`uniform`, `cosine`, `custom` + `radial_power_map`) e `axial_profile` (`sine`, `uniform`).

### 3.2 Modo `core` (Núcleo Completo Multi-Escala & Heterogêneo — Onda 3 / `v0.3.2`)
- **Mínimo com preset:** `geometry.{type: core, preset: beavrs_17x17 | heterogeneous_mixed}` (ou `preset: minicore` + `n_assemblies_side`) + `operating.{pressure_out, t_inlet, total_power, total_mass_flow}`.
- **Mínimo com mapa customizado:** `geometry.{type: core, core_mask, assembly}` + `operating.{...}`, onde `core_mask` aceita matriz 2D `0/1` ou lista de strings ASCII (`X` = ativo, `.` = vazio).
- Suporta `symmetry` (`quarter`, `full`), `default_fidelity` (`lumped_1ch`, `lumped_4ch`, `pin_by_pin`), `zoom_assemblies`, `assembly_fidelities`, `boundary_mode` (`shared`, `split`), `bypass`, `nozzles.lower` e `nozzles.upper` (incluindo bloqueios parciais/totais por elemento `"ay,ax"` ou por subcanal `"ay,ax,iy,ix"` e `spider` RCCA).
- **Núcleos Heterogêneos e Combustível Anômalo (opcional, `v0.3.2`):**
  - `geometry.assembly_types.<nome>` define tipos distintos de elementos combustíveis dentro do mesmo núcleo (diâmetros de vareta/tubo guia diferentes, passo/arranjo diferente dentro de `assembly_pitch`, `spacer_grids` próprios, `lower_nozzle_k` / `upper_nozzle_k` / bloqueios base próprios, `fuel` próprio com raios ou `h_gap` distintos, além de deformações locais por pino: `rod_diameter_overrides` para *swelling*/*ballooning*, `rod_bowing_offsets` `[dx, dy]` para *bowing* lateral com interseção exata círculo–retângulo e `local_blockages` para bloqueios axiais localizados em qualquer elevação `z_center`).
  - Distribuição sobre `core_mask` via `geometry.assembly_type_map` (mapa 2D de nomes separados por espaço ou matriz) e/ou `geometry.assembly_type_overrides` (`"ay,ax": nome_tipo`).

### 3.3 Modo `psbt` (Benchmarks OECD/NEA PSBT Fase I)
- **Mínimo com caso oficial:** `geometry.{type: psbt, benchmark: s1|s2|s3|s4|b5, run_id: "1.2223"|"5.1121"}` (condições operacionais oficiais preenchidas automaticamente, podendo ser sobrescritas em `operating`).
- **Mínimo livre (sem `run_id`):** `geometry.{type: psbt, benchmark}` + `operating.{pressure_out, mass_flux, t_inlet, total_power}`.

---

## 4. Interfaces de Execução (CLI e API Python estilo OpenMC)

### 4.1 Linha de Comando (`pysubchannel` / `python -m pysubchannel`)
- `pysubchannel run caso.yaml [--workdir PASTA] [-o PASTA_SAIDA]` (ou atalho direto `pysubchannel caso.yaml`) — por padrão grava o pacote completo de resultados em `<workdir>/<NOME>_RES/`, onde `NOME` é o *stem* do arquivo `.yaml` (ex.: `caso.yaml` → `./caso_RES/`)
- `pysubchannel validate caso.yaml [--check-build]`
- `pysubchannel examples [tema_ou_nome]` (alias retrocompatível: `presets`) — lista todos os exemplos YAML autocontidos em `examples/` organizados por subpasta temática (ou imprime o conteúdo legível de um exemplo)
- `pysubchannel init [exemplo|materials_db|grids_db] [-o arquivo.yaml]` — copia um arquivo de exemplo de `examples/` (removendo automaticamente `is_example: true` para edição livre) ou um template editável de banco de dados customizado (`materials_db` / `grids_db`)
- `pysubchannel schema [caminho]` (aliases: `banana`, `help-input`)
- `pysubchannel db [materials|grids|assemblies|kinetics] [nome] [--db-file arquivo.yaml]` — inspeciona e audita os bancos de dados YAML modulares (materiais de pastilha/revestimento/isolante, coeficientes de arrasto Chun & Oh / In, templates e bancos de grades espaçadoras, cinética pontual 0D / calor de decaimento ANSI/ANS-5.1 e elementos padrão)
- `pysubchannel coupling status` — exibe disponibilidade real de dependências opcionais (`openmc`, `precice`, `fmpy`, `pythonfmu`, `h5py`)
- `pysubchannel coupling precice-config <scenario> [-o precice-config.xml]` — gera arquivo XML preCICE v3 para 2/3/4 participantes
- `pysubchannel coupling export-fmu <caso.yaml> -o <saida.fmu> [--inlet-bc enthalpy|temperature] [--pythonfmu]` — exporta pacote FMU FMI 2.0 CS
- `pysubchannel coupling fmi-manifest [--xml] [--inlet-bc enthalpy|temperature]` — imprime manifesto de variáveis SI ou `modelDescription.xml`
- `pysubchannel coupling gci-demo [--n-z 6,12,24]` — executa demonstração de incerteza de discretização GCI (Vieira et al., 2020)
- `pysubchannel --version`

### 4.2 Estrutura Temática de `examples/` e Proteção `is_example` (`v0.5.3`)
Na versão **`v0.5.3`**, o diretório `src/pysubchannel/io/presets/` foi removido e todos os presets passaram a existir como arquivos `.yaml` autocontidos em **`examples/`**, organizados em subpastas temáticas (fonte única para GUI e CLI):
- `examples/bundles/` — feixes e elementos PWR (`pwr_3x3.yaml`, `vera_17x17.yaml`, `beavrs_17x17.yaml`, `pwr_custom_bundle.yaml`).
- `examples/grids_and_materials/` — grades espaçadoras mecanísticas `chun_oh_in` (Karoutas 1995 AS), materiais ATF e templates customizáveis (`chun_oh_grid_and_atf_materials.yaml`, `materials_custom_template.yaml`, `spacer_grids_custom_template.yaml`).
- `examples/full_core/` — núcleos multi-escala e heterogêneos (`core_beavrs_quarter_zooming.yaml`, `core_beavrs_quarter_lumped.yaml`, `core_beavrs_quarter_pin_by_pin.yaml`, `core_beavrs_full_lumped.yaml`, `core_minicore_3x3_zooming.yaml`, `core_heterogeneous_mixed.yaml`, `core_custom_reactor_7x7.yaml`).
- `examples/transients/` — transientes pré-CHF (`transient_lofa_pwr3x3.yaml`, `transient_scram_decay.yaml`, `transient_ria_kinetics.yaml`, `transient_power_ramp.yaml`, `transient_depressurization.yaml`, `transient_psbt_7t_dp.yaml`).
- `examples/benchmarks_psbt/` — benchmarks OECD/NEA PSBT (`psbt_b5_51121.yaml`, `psbt_s1_12223.yaml`).
- `examples/optimization_dakota/` — estudos Dakota (`spacer_grid_study.yaml`, `dakota_spacer_opt.in`, `run_spacer_study.py`).
- `examples/multiphysics_coupling/` — acoplamento multifísico (`multiphysics_coupling_demo.yaml` e demos Python OpenMC/preCICE/FMI).
- `examples/scripts/` — scripts didáticos (`run_pwr_3x3.py`, `run_core_multiscale.py`, `run_gui.py`, `validate_psbt.py`).

**Proteção de Arquivos de Exemplo:** qualquer arquivo YAML localizado dentro de `examples/`, ou que contenha `case.is_example: true` (ou a diretiva de comentário `# pysubchannel-example: true` nas primeiras 15 linhas, útil para templates de bancos sem seção `case:`), é tratado como **exemplo protegido**. Na GUI, **Salvar** redireciona automaticamente para **Salvar Como**, limpando o flag na nova cópia por padrão (o usuário pode marcar opcionalmente para criar seu próprio arquivo de exemplo protegido em qualquer pasta).

### 4.3 Pasta de Trabalho e Pacote de Resultados `<workdir>/<NOME>_RES/` (`v0.5.3`)
Ao executar um caso (`caso1.yaml`), todos os resultados são gravados em `<workdir>/caso1_RES/`:
- `manifest.json` — metadados (`manifest_version`, `input_sha256`, `mode`, `is_transient`, `n_z`, `n_ch`, `n_gap`, `converged`, `kpis_preview`, `files`).
- `input_snapshot.yaml` — cópia exata do YAML executado (usada para detectar *Input modificado* ao reabrir).
- `checkpoint.npz` — `SessionCheckpoint` completo (incluindo `geom_z_nodes`) reutilizável em `initial_condition.source` ou `transient.init_checkpoint`.
- `gui_result.json` — payload serializado para recarregamento instantâneo na GUI (mais `transient_frames.json` em casos transientes e `core_drilldowns.json` em núcleos).
- `summary.json`, CSVs (`outlet.csv` / `assemblies.csv`, `axial_hot.csv`, `timeseries.csv`).
- Subpastas: `vtk/` (gerada por padrão com `*_subchannels.vtu`, `*_fuel_rods.vtu`, `*_paraview.vtm` ou `*_core.vtu` — desative com `outputs.vtk: false` ou `--no-vtk`), `dakota/`, `coupling/`.

### 4.4 API Python (`pysubchannel.io`)
- `sim = SimulationInput.from_file("caso.yaml")` / `load_input("caso.yaml")`
- `sim.to_yaml("copia.yaml")` / `sim.to_dict()`
- `built = sim.build()` — constrói `SubchannelSession`, `FluidTable2D`, `CoreModel`/`PWRAssembly`
- `res = sim.run()` / `run_input_file("caso.yaml", workdir="...")` — executa solver, avalia `PerformanceReport`, salva `<workdir>/<NOME>_RES/` e retorna `SimulationRunResult`
- `list_examples()` / `resolve_example_path(name)` / `is_example_file(text, path)` / `generate_template(name)` / `describe_schema(path)`
- `resolve_result_dir(case, workdir)` / `save_result_bundle(...)` / `load_result_bundle(res_dir)` / `inspect_checkpoint_compatibility(...)`

---

## 5. Otimização Dakota Universal (Bloco `dakota:` e Estudo `reference_case:` — `v0.5.7`)

O PySubchannel suporta três formatos de estudo Dakota sobre o mesmo motor universal (Anel 3):
1. **Bloco `dakota:` embutido** (alias `optimization:`) em qualquer YAML unificado `SimulationInput` (`bundle`, `core`, `psbt`, transiente ou acoplado `openmc`/`fmi`/`precice`/`serpent`/`four_way`). O comando `pysubchannel run <caso.yaml>` permanece estritamente TH autônomo.
2. **YAML de estudo autônomo** com `reference_case: caminho/para/caso.yaml`.
3. **YAML legado `base_config:` da Onda 2** (totalmente retrocompatível).

Suporta variáveis `continuous`, `stepped` (`lower`/`upper`/`step`), `list` e `dict`/`linked` (incluindo atalhos `db_source` para `spacer_grids.yaml`, `materials.yaml`, `assemblies.yaml` e `kinetics.yaml`), `derived_targets` via AST seguro, objetivos `minimize | maximize | target` (`target_value`), expressões customizadas em `responses`, catálogo completo Dakota + Python nativo, `execution.engine` (`native | dakota_external | dakota_wsl`), `artifact_policy` (`minimal | pareto_only | all`), `resume`, pré-teste estático e com sonda cronometrada (`--probe`), CLI unificada (`pysubchannel dakota pretest|run|deck|init|driver` / `pysubchannel-dakota`) e armazenamento em `<CASO>_RES/dakota/<ESTUDO>/`.
