# Especificação da Interface por Arquivo Único de Entrada — PySubchannel (`v0.4.0`)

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
preset: westinghouse_17x17  # Opcional: herda qualquer arquivo YAML em io/presets/ ou caminho .yaml do usuário

case:                    # Opcional: metadados de identificação
  name: meu_caso
  description: "Descrição breve da análise"
  schema_version: 1

geometry:                # Obrigatório: tipo 'bundle', 'core' ou 'psbt'
  type: bundle           # "bundle" | "core" | "psbt"
  ...

operating:               # Obrigatório (opcional quando PSBT usa run_id oficial)
  pressure_out: 15.5 MPa
  t_inlet: 296 C
  ...

spacer_grids:            # Opcional: banco padrão ou lista explícita de grades
  preset: none
  ...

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

outputs:                 # Opcional: exportação automática de resultados
  directory: results
  summary_json: true
  outlet_csv: false
  axial_csv: false
  timeseries_csv: true   # CSV de KPIs temporais no modo transiente
  vtk: false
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
```

---

## 3. Modos Suportados e Mínimo Necessário para Rodar

### 3.1 Modo `bundle` (Feixe / Elemento Combustível PWR)
- **Mínimo com geometria explícita:** `geometry.{type: bundle, n_rods, pitch, rod_diameter, height, n_z}` + `operating.{pressure_out, t_inlet, mass_flux|total_mass_flow, q_rod_avg|total_power}`.
- **Mínimo com preset de elemento:** `geometry.{type: bundle, preset: westinghouse_17x17 | kwu_16x16 | westinghouse_16x16 | westinghouse_16x16_ngf}` (+ overrides opcionais como `n_z`, `boundary_condition`, `wall_distance`) + `operating.{...}`.
- Suporta `guide_tube_arrangement` (`none`, `westinghouse_17x17`, `kwu_16x16`, `westinghouse_16x16`, `center`, `custom`), `guide_tube_positions`, `guide_tube_diameter`, `radial_profile` (`uniform`, `cosine`, `custom` + `radial_power_map`) e `axial_profile` (`sine`, `uniform`).

### 3.2 Modo `core` (Núcleo Completo Multi-Escala & Heterogêneo — Onda 3 / `v0.3.2`)
- **Mínimo com preset:** `geometry.{type: core, preset: beavrs_17x17 | nuscale | heterogeneous_mixed}` (ou `preset: minicore` + `n_assemblies_side`) + `operating.{pressure_out, t_inlet, total_power, total_mass_flow}`.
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
- `pysubchannel run caso.yaml` (ou atalho direto `pysubchannel caso.yaml`)
- `pysubchannel validate caso.yaml [--check-build]`
- `pysubchannel presets [nome]` — lista todos os arquivos `.yaml` de presets oficiais em `src/pysubchannel/io/presets/` (ou imprime o conteúdo legível de um preset)
- `pysubchannel init [preset|materials_db|grids_db] [-o arquivo.yaml]` — copia um arquivo de preset legível (ex.: `grade_detalhada_materiais`) ou um template editável de banco de dados customizado (`materials_db` / `grids_db`)
- `pysubchannel schema [caminho]` (aliases: `banana`, `help-input`)
- `pysubchannel db [materials|grids|assemblies|kinetics|benchmarks] [nome] [--db-file arquivo.yaml]` — inspeciona e audita os bancos de dados YAML modulares (materiais de pastilha/revestimento/isolante, coeficientes de arrasto Tabela A.1, templates e bancos de grades espaçadoras, cinética pontual 0D / calor de decaimento ANSI/ANS-5.1 e elementos padrão)
- `pysubchannel --version`

### 4.2 Presets Legíveis e Templates de Bancos YAML (`src/pysubchannel/io/presets/` e `data/templates/`)
Todos os 13 presets oficiais (`pwr_3x3.yaml`, `grade_detalhada_materiais.yaml`, `westinghouse_17x17.yaml`, `kwu_16x16.yaml`, `westinghouse_16x16.yaml`, `westinghouse_16x16_ngf.yaml`, `core_beavrs_17x17.yaml`, `core_minicore_3x3.yaml`, `core_nuscale.yaml`, `core_heterogeneous_mixed.yaml`, `core_custom_reactor.yaml`, `psbt_b5_51121.yaml` e `psbt_s1_12223.yaml`) são **arquivos YAML reais, autocontidos, comentados e imediatamente executáveis** com todos os diâmetros, passos, posições de tubos guias, grades espaçadoras, materiais modulares (`fuel_material`/`clad_material`), mapas de núcleo e condições operacionais declarados à vista (incluindo as dimensões oficiais de Angra 1 16STD/16NGF e Angra 2 de Boone et al., 2004 e Faria & Sadde, 2011).
- **Templates para definir grades e propriedades customizadas fora do código:**
  - `pysubchannel init grade_detalhada_materiais -o meu_caso.yaml` — caso executável completo demonstrando perda de carga mecanística Anexo A (`loss_model: chun_oh_in`, espessura da tira, formas Tabela A.1, áreas projetadas, decaimento pós-grade `yang_chung_1996` em 2 escalas) e materiais modulares (`fuel_material`, `clad_material`, `fuel_porosity`).
  - `pysubchannel init materials_db -o meus_materiais.yaml` (espelho em [`examples/databases/materials_custom_template.yaml`](../examples/databases/materials_custom_template.yaml)) — template completo para declarar novos combustíveis, revestimentos e presets de vareta nas 4 leis (`fink_maxwell_eucken`, `polynomial`, `tabulated`, `constant`), referenciado via `fuel.materials_db`.
  - `pysubchannel init grids_db -o minhas_grades.yaml` (espelho em [`examples/databases/spacer_grids_custom_template.yaml`](../examples/databases/spacer_grids_custom_template.yaml)) — template completo para customizar coeficientes de arrasto Tabela A.1 (`drag_coefficients`), templates de grades (`grid_templates`) e bancos axiais (`grid_banks`), referenciado via `spacer_grids.grids_db`.
- Referências `preset: <nome>` (no topo do arquivo ou em `geometry.preset`) ou `preset: ./meu_base.yaml` carregam diretamente os dados desses arquivos YAML e mesclam os overrides do usuário.
- Consulte [`examples/inputs/grade_anexo_a_e_materiais_atf.yaml`](../examples/inputs/grade_anexo_a_e_materiais_atf.yaml) (feixe 5×5 com grades Anexo A de Santos 2012 + mistura Yang-Chung + vareta ATF `u3si2`/`fecral`), [`examples/inputs/nucleo_heterogeneo_anomalo.yaml`](../examples/inputs/nucleo_heterogeneo_anomalo.yaml), [`examples/inputs/nuscale_smr.yaml`](../examples/inputs/nuscale_smr.yaml) e [`examples/inputs/reator_customizado_completo.yaml`](../examples/inputs/reator_customizado_completo.yaml).

### 4.3 API Python (`pysubchannel.io`)
- `sim = SimulationInput.from_file("caso.yaml")` / `load_input("caso.yaml")`
- `sim.to_yaml("copia.yaml")` / `sim.to_dict()`
- `built = sim.build()` — constrói `SubchannelSession`, `FluidTable2D`, `CoreModel`/`PWRAssembly`
- `res = sim.run()` / `run_input_file("caso.yaml")` — executa solver, avalia `PerformanceReport`, exporta saídas e retorna `SimulationRunResult`
- `list_presets()` / `get_preset_path(name)` / `generate_template(name)` / `describe_schema(path)`
