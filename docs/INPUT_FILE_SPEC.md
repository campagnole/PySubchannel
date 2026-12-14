# Especificação da Interface por Arquivo Único de Entrada — PySubchannel (`v0.3.1`)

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
  vtk: false
  vtk_binary: true
  vtk_fuel_rods: true
  print_summary: true
```

---

## 3. Modos Suportados e Mínimo Necessário para Rodar

### 3.1 Modo `bundle` (Feixe / Elemento Combustível PWR)
- **Mínimo com geometria explícita:** `geometry.{type: bundle, n_rods, pitch, rod_diameter, height, n_z}` + `operating.{pressure_out, t_inlet, mass_flux|total_mass_flow, q_rod_avg|total_power}`.
- **Mínimo com preset de elemento:** `geometry.{type: bundle, preset: westinghouse_17x17 | kwu_16x16 | westinghouse_16x16}` (+ overrides opcionais como `n_z`, `boundary_condition`, `wall_distance`) + `operating.{...}`.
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
- `pysubchannel init [preset] [-o caso.yaml]` — copia um arquivo de preset legível como ponto de partida
- `pysubchannel schema [caminho]` (aliases: `banana`, `help-input`)
- `pysubchannel --version`

### 4.2 Presets Legíveis Baseados em Arquivos (`src/pysubchannel/io/presets/`)
Todos os 11 presets oficiais (`pwr_3x3.yaml`, `westinghouse_17x17.yaml`, `kwu_16x16.yaml`, `westinghouse_16x16.yaml`, `core_beavrs_17x17.yaml`, `core_minicore_3x3.yaml`, `core_nuscale.yaml`, `core_heterogeneous_mixed.yaml`, `core_custom_reactor.yaml`, `psbt_b5_51121.yaml` e `psbt_s1_12223.yaml`) são **arquivos YAML reais, autocontidos, comentados e imediatamente executáveis** com todos os diâmetros, passos, posições de tubos guias, grades espaçadoras, mapas de núcleo e condições operacionais declarados à vista.
- Referências `preset: <nome>` (no topo do arquivo ou em `geometry.preset`) ou `preset: ./meu_base.yaml` carregam diretamente os dados desses arquivos YAML e mesclam os overrides do usuário.
- Consulte [`examples/inputs/nucleo_heterogeneo_anomalo.yaml`](../examples/inputs/nucleo_heterogeneo_anomalo.yaml) (núcleo misto 3×3 com elementos distintos + combustível anômalo com *swelling*, *bowing* e bloqueio axial), [`examples/inputs/nuscale_smr.yaml`](../examples/inputs/nuscale_smr.yaml) (reator SMR **NuScale NPM-160**, 37 elementos NuFuel-HTP2™ 17×17 em circulação natural) e [`examples/inputs/reator_customizado_completo.yaml`](../examples/inputs/reator_customizado_completo.yaml) (guia didático completo de criação de um reator do zero, sem usar nenhum preset).

### 4.3 API Python (`pysubchannel.io`)
- `sim = SimulationInput.from_file("caso.yaml")` / `load_input("caso.yaml")`
- `sim.to_yaml("copia.yaml")` / `sim.to_dict()`
- `built = sim.build()` — constrói `SubchannelSession`, `FluidTable2D`, `CoreModel`/`PWRAssembly`
- `res = sim.run()` / `run_input_file("caso.yaml")` — executa solver, avalia `PerformanceReport`, exporta saídas e retorna `SimulationRunResult`
- `list_presets()` / `get_preset_path(name)` / `generate_template(name)` / `describe_schema(path)`
