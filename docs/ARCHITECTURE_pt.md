> **English version:** [ARCHITECTURE.md](ARCHITECTURE.md)

# Arquitetura e Governança Técnica — PySubchannel

Este documento define as fronteiras estruturais, contratos de dados e regras de evolução do **PySubchannel** para suportar **grades espaçadoras detalhadas**, **núcleo completo multi-escala**, **acoplamento multifísico** (OpenMC, OpenFOAM, termo-estrutural OFFBEAT/FEniCSx e códigos de sistema FMI) e **otimização com Dakota**, sem degradação da modularidade nem do desempenho numérico.

---

## 1. Grafo Acíclico de Camadas (DAG Estrito)

As dependências entre pacotes são estritamente unidirecionais (camadas inferiores nunca importam camadas superiores). Esta regra é verificada automaticamente via AST em `tests/test_architecture.py`.

```mermaid
flowchart TD
    R3["Anel 3 — Fronteiras Externas<br/>coupling/ | optimization/ | io/ | gui/ | benchmarks/"]
    R2["Anel 2 — Builders, Sessão & Desempenho<br/>core/builders.py | core/grids.py | core/core_map.py | session.py | performance/"]
    R1["Anel 1 — Backends Numéricos<br/>backends/base.py | backends/numba_cpu.py | backends/numba_cpu_deformed.py"]
    R0B["Anel 0B — Fechamentos & Física Local<br/>closures/ | core/fuel.py | core/kinetics.py"]
    R0A["Anel 0A — Estruturas SoA, Propriedades & Bancos<br/>core/state.py | core/geometry.py | core/properties.py | core/database.py | data/*.yaml"]

    R3 --> R2
    R3 --> R1
    R3 --> R0B
    R3 --> R0A
    R2 --> R1
    R2 --> R0B
    R2 --> R0A
    R1 --> R0B
    R1 --> R0A
    R0B --> R0A
```

### Responsabilidades por Anel

| Anel | Módulos | O que pode conter | Proibições rígidas |
| :--- | :--- | :--- | :--- |
| **0A** | `core/state.py`, `core/geometry.py`, `core/properties.py`, `core/database.py`, `data/*.yaml`, `data/spacer_grid_presets/*.yaml` | Arrays SoA (`float64`, `int32`, `int8`), grafo CSR de subcanais/gaps, `FluidTable2D` (`.npz` + interpoladores `@njit`), bancos de dados YAML modulares (materiais sólidos `materials.yaml`, cinética/decaimento `kinetics.yaml`, grades espaçadoras `spacer_grids.yaml`, elementos padrão citáveis `assemblies.yaml`) e presets YAML de distribuições de grades (`data/spacer_grid_presets/*.yaml` + pasta de presets do usuário). | Sem física de fechamento, sem solvers, sem objetos de alto nível. `CoolProp` só é permitido em import *lazy* dentro de `build_iapws_table()`. Nenhuma propriedade física de material, coeficiente nuclear, espessura/coeficiente ou preset de grade deve ficar fixa em código. |
| **0B** | `closures/`, `core/fuel.py`, `core/kinetics.py` | Fechamentos físicos plugáveis sem hardcoding (`ModelRegistry` + `@register_model` + autodescoberta `pkgutil` em 7 subpacotes / 14 categorias), condução radial 1D transiente/estacionária na vareta (incluindo tubo aquecedor PSBT), cinética pontual 0D e calor de decaimento em funções `@njit(cache=True)` puras no SI. | Sem imports de `backends/`, `core/builders.py`, `session.py`, `coupling/` ou dependências externas. |
| **1** | `backends/` | Protocolo `SolverBackend` e implementações (SIMPLE/Numba CPU estacionário e transiente 1D em `numba_cpu.py`, geometria axial deformada 2D dedicada em `numba_cpu_deformed.py`, PCG pré-condicionado, controle local de threads/oversubscription em `parallel.py`, particionador lateral de grafo em `partition.py`, PCG 2-níveis e solver SIMPLE distribuídos via OpenMPI em `mpi_linear_solvers.py` / `mpi_solver.py` com `mpi4py` estritamente *lazy*, futuro C++/Rust). | Recebe exclusivamente `SubchannelGeometry`, `SubchannelState`, `FluidTable2D` e `SolverConfig` (além de `ParallelCommunicator` opcional). Nunca conhece OpenMC, Serpent, preCICE, FMI, Dakota, GUI ou geometrias de alto nível. |
| **2** | `core/builders.py`, `session.py`, `core/grids.py`, `core/core_map.py`, `performance/` | Especificações amigáveis (`PWRAssembly`, `SpacerGridSpec`, `ReactorCoreBuilder`), compilação para SoA, `SubchannelSession` (implementação concreta de `CouplableThermalHydraulics`, checkpoints/rollback, `z_nodes`, remapeamento axial `remap_checkpoint_axial`, `apply_initial_condition` e Picard transiente) e cálculo de KPIs. | Sem imports de adaptadores externos (`openmc`, `pyprecice`, `fmpy`, `dakota`) nem de `gui/` ou `io/`. |
| **3** | `config/`, `logging_utils/`, `coupling/`, `optimization/`, `grid_analyzer/`, `io/`, `gui/`, `benchmarks/` | Motor unificado de configuração/presets com Pydantic v2 (`config/`), loggers padronizados (`logging_utils/`), adaptadores multifísicos (OpenMC, Serpent, preCICE, FMI), driver Dakota, Spacer Grid Analyzer (`grid_analyzer/`), interface declarativa por arquivo único YAML com diagnóstico *"banana"*, CLI amigável para IA com `--json` (`list-models`, `list-presets`, `schema`, `validate`, `run --dry-run`), pipeline `RUN_NAME_full_input_XXXX.yaml` / `RUN_NAME_XXXX.log` / `RUN_NAME_XXXX_summary.json`, exportação VTK/PVD/HDF5, interface web local (`gui/`) com seletores dinâmicos via `ModelRegistry` e benchmarks PSBT/VERA. | Conversão de unidades não-SI, validação Pydantic e mapeamentos espaciais vivem exclusivamente aqui; códigos GPL (OpenFOAM/OFFBEAT) acoplam somente *out-of-process* via preCICE. |

---

## 2. Invariantes Numéricos e de Dados

1. **Fonte Única da Verdade Física:** toda nova equação ou correlação entra primeiro em `docs/PHYSICS_SPEC.md` (unidades SI estritas, `float64`) antes de gerar código em `src/`.
2. **Fronteira SoA / `@njit(cache=True)`:**
   - Todos os kernels `@njit` devem declarar `cache=True` (evitando recompilação JIT em campanhas de centenas/milhares de avaliações no Dakota).
   - Parâmetros de funções `@njit` restringem-se a escalares (`float`, `int`, `bool`) e arrays NumPy contíguos (`float64`, `int32`, `int8`).
3. **Zero Dependências Pesadas no Loop:** consultas termodinâmicas usam exclusivamente `FluidTable2D`. Para estudos paramétricos e Dakota, use `FluidTable2D.save_npz()` / `FluidTable2D.load_npz()` ou `build_or_load_iapws_table()` para carregar tabelas IAPWS-IF97 em `< 5 ms` sem importar `CoolProp`.
4. **Conservação Global Obrigatória:**
   - Erro relativo global de massa `< 1e-12`.
   - Erro relativo global de energia `< 1e-11` (monofásico e bifásico).
   - Simetria exata em arranjos simétricos (`max |w'_g| < 1e-12`).
5. **Licença MIT no Núcleo:** nenhum código ou biblioteca GPL é importado diretamente pelo núcleo. OpenFOAM e OFFBEAT comunicam-se apenas via processo independente (**preCICE**) em `src/pysubchannel/coupling/`.

---

## 3. Pontos de Extensão Planejados (Ondas 1 a 4)

### Onda 1 — Grades Espaçadoras (`core/grids.py`)
- `SpacerGridSpec` na camada Builder define elevação axial, tipo (suporte, NMV, aletas misturadoras MV, IFM), bloqueio `ε` ou `K_loss`, intensidade de mistura e comprimento de decaimento axial.
- A compilação para `SubchannelGeometry` pré-calcula arrays SoA: `k_grid(n_z, n_ch)`, `beta_grid_mult(n_z, n_gap)` e `f_chf_grid(n_z, n_ch)`. Os kernels `@njit` consomem apenas os arrays pré-compilados.

### Onda 2 — Módulo de Desempenho & Dakota (`performance/` + `optimization/`)
- `PerformanceEvaluator` (Anel 2) extrai KPIs canônicos (`min_dnbr`, `max_t_fuel_centerline`, `max_t_clad_outer`, `delta_p_core`, `pumping_power_w`, `f_delta_h`, `f_q`, erros de balanço e status de convergência).
- `optimization/` (Anel 3, expandido na `v0.5.7` e enxugado na `v0.6.0`) opera acima de `SimulationInput` (`io/`) e dos runners multifísicos (`coupling/`), suportando blocos `dakota:` embutidos e arquivos autônomos `reference_case:`. Expõe `pysubchannel dakota pretest|run|deck|init|driver`, `pysubchannel-dakota`, 4ª aba principal na GUI Web (`data-master="dakota"`), variáveis mistas/associadas, pré-teste (`pretest.py`), motores nativo/Dakota/WSL, `artifact_policy`, retomada via `eval_history.jsonl` e diretório `<CASO>_RES/dakota/<ESTUDO>/`. `io/schema.py` e `io/input_file.py` nunca importam `optimization/` (`io/cli.py` faz import *lazy*).

### Onda 3 — Núcleo Completo Multi-Escala, Bocais & Aranha (`core/core_map.py` + `backends/`)
- Como `SubchannelGeometry` já representa qualquer grafo planar em CSR (estendido com `gap_k_mult`, `gap_beta_mult`, `inlet_k_loss`, `outlet_k_loss`, `inlet_blocked`, `outlet_blocked` e `coarse_group` no Anel 0A), `ReactorCoreBuilder` gera 3 níveis de fidelidade sobre o mesmo contrato (`360°` e `1/4`, interfaces `shared` e `split`):
  1. **Lumped** (`lumped_1ch` ou `lumped_4ch`) para sistema e triagem Dakota;
  2. **Zooming Multi-Escala 2-way** (elementos quentes pino-a-pino acoplados via gaps inter-elementos com equivalência hidráulica a vizinhos *coarse* + canal de *bypass*);
  3. **Full-Core Pino-a-Pino** (`360°` ou `1/4`, preset `beavrs_17x17` OFA / `vera_17x17` Standard + construtor genérico 2D) com PCG matrix-free paralelo (`prange`), pré-condicionador de 2 níveis (`Line-TDMA` axial + espaço grosso agregado) e opção `pyamg` (MIT).
- Inclui `LowerNozzleSpec` e `UpperNozzleSpec` (bocal inferior/superior, bloqueios locais parciais ou totais na entrada e saída por elemento ou subcanal, e efeito da posição da aranha / RCCA na perda de carga superior), pleno inferior `uniform_pressure`, generalização SoA de `fuel.py`/`grids.py`, VTK 3D binário multi-escala e mapa 2D com drill-down na GUI web.

### Onda 4+ — Transientes (`v0.4.0`), Multifísica (`v0.5.0`), Fechamentos Plugáveis (`v0.6.0`) e Pós-CHF/Reversão (`v0.7.0+`)
- **`v0.4.0` (Transiente Pré-CHF + Cinética 0D + Decaimento):** `SubchannelSession.solve(dt > 0)` em Backward Euler implícito com condução radial transiente acoplada (vareta PWR e tubo aquecedor PSBT), cinética pontual 0D (6 grupos) e calor de decaimento dinâmico (ANSI/ANS-5.1 + actinídeos), checkpoints/rollback (`SessionCheckpoint`), `TransientRunner`, `.pvd`/`.vtu` decimados, GUI transiente e validação dinâmica PSBT (`7T`, `11T`, `12T`).
- **`v0.5.0` (Adaptadores Multifísicos `coupling/` — Onda 5, modularizados na `v0.6.0`):** subpacotes por código com autodescoberta `CouplingRegistry` (`coupling/common/{mesh_mapper,relaxation,uncertainty,orchestrator}.py`, `coupling/openmc/{adapter,builder,runner,core_builder,core_runner,cli}.py`, `coupling/serpent/adapter.py`, `coupling/precice/adapter.py`, `coupling/fmi/adapter.py`), `MeshMapper` conservativo (`< 1e-12`, 1:1 *fine-mesh* Vieira et al. 2020, 1D/2D CSR/3D/não-estruturado), incerteza GCI / Richardson (Celik et al. 2008), relaxação Picard/Robbins-Monro/Aitken $\Delta^2$, `SubchannelGeometry` 2D opcional com dispatch isolado para `backends/numba_cpu_deformed.py` (kernels 1D intocados), `pressure_out` vetorial, `t_bulk` e `q_wall` externo em `SubchannelSession`. Todos os imports de terceiros (`openmc`, `precice`, `fmpy`, `pythonfmu`, `h5py`) são estritamente *lazy*.
- **`v0.6.0` (Lançamento Público Open-Source & Fechamentos Plugáveis Sem Hardcoding):** `ModelRegistry` unificado + `@register_model` + autodescoberta `pkgutil` em `src/pysubchannel/closures/` (14 categorias), resolvidos uma vez na inicialização do solver como callables `@njit(cache=True)`, validação dinâmica YAML/Pydantic/JSON-Schema, seletores dinâmicos na GUI Web e CLI determinística amigável para IA (`list-models`, `list-presets`, `schema --json`, `validate --json`, `run --dry-run/--json` + `RUN_NAME_XXXX_summary.json`).
- **`v0.7.0+` (Pós-CHF, Reversão Axial & `FluidTable2D` v2):** curva completa de ebulição pós-CHF com *rewet*, vapor superaquecido 2D em `FluidTable2D` (`format_version = 2`) e *upwind* bidirecional iterativo para `m_dot < 0`.

---

## 4. Gates Automatizados de Qualidade

Todo pull request ou etapa concluída deve passar integralmente em:

```bash
ruff check src tests
mypy src/pysubchannel
pytest -v
```

O arquivo `tests/test_architecture.py` garante que nenhuma contribuição (humana ou assistida por IA) quebre as fronteiras do DAG, introduza objetos em `@njit`, omita `cache=True` ou viole o isolamento MIT do núcleo.
