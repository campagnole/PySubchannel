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
| **0A** | `core/state.py`, `core/geometry.py`, `core/properties.py`, `core/database.py`, `data/*.yaml` | Arrays SoA (`float64`, `int32`, `int8`), grafo CSR de subcanais/gaps, `FluidTable2D` (`.npz` + interpoladores `@njit`) e bancos de dados YAML modulares (materiais sólidos `materials.yaml`, cinética/decaimento `kinetics.yaml`, grades espaçadoras `spacer_grids.yaml`, elementos padrão `assemblies.yaml` e benchmarks `benchmarks_santos2012.yaml`). | Sem física de fechamento, sem solvers, sem objetos de alto nível. `CoolProp` só é permitido em import *lazy* dentro de `build_iapws_table()`. Nenhuma propriedade física de material, coeficiente nuclear ou espessura/coeficiente de grade deve ficar fixa em código. |
| **0B** | `closures/`, `core/fuel.py`, `core/kinetics.py` | Correlações físicas bifásicas, condução radial 1D transiente/estacionária na vareta (incluindo tubo aquecedor PSBT), cinética pontual 0D e calor de decaimento em funções `@njit(cache=True)` puras no SI. | Sem imports de `backends/`, `core/builders.py`, `session.py`, `coupling/` ou dependências externas. |
| **1** | `backends/` | Protocolo `SolverBackend` e implementações (SIMPLE/Numba CPU estacionário e transiente 1D em `numba_cpu.py`, geometria axial deformada 2D dedicada em `numba_cpu_deformed.py`, PCG pré-condicionado, futuro C++/Rust). | Recebe exclusivamente `SubchannelGeometry`, `SubchannelState`, `FluidTable2D` e `SolverConfig`. Nunca conhece OpenMC, Serpent, preCICE, FMI, Dakota, GUI ou geometrias de alto nível. |
| **2** | `core/builders.py`, `session.py`, `core/grids.py`, `core/core_map.py`, `performance/` | Especificações amigáveis (`PWRAssembly`, `SpacerGridSpec`, `ReactorCoreBuilder`), compilação para SoA, `SubchannelSession` (implementação concreta de `CouplableThermalHydraulics`, checkpoints/rollback, `z_nodes`, remapeamento axial `remap_checkpoint_axial`, `apply_initial_condition` e Picard transiente) e cálculo de KPIs. | Sem imports de adaptadores externos (`openmc`, `pyprecice`, `fmpy`, `dakota`) nem de `gui/` ou `io/`. |
| **3** | `coupling/`, `optimization/`, `io/`, `gui/`, `benchmarks/` | Adaptadores multifísicos (OpenMC, preCICE, FMI), driver Dakota, interface declarativa por arquivo único YAML com diagnóstico *"banana"*, catálogo temático de exemplos (`io/examples_catalog.py`), persistência `<NOME>_RES/` (`io/result_store.py`), cronogramas/execução transiente e CLI (`io/input_file.py`, `io/schema.py`, `io/units.py`, `io/schedules.py`, `io/transient_runner.py`, `io/runner.py`, `io/cli.py`), exportação VTK/PVD/HDF5, interface web baseada em arquivos (`gui/workspace.py`, `gui/yaml_bridge.py`, `gui/service.py`, `gui/server.py`, com navegador web embutido `/api/fs/list` + `/api/fs/mkdir` e importação nativa do navegador `/api/case/open-content`) e benchmarks PSBT/VERA. | Conversão de unidades não-SI e mapeamentos espaciais vivem exclusivamente aqui; códigos GPL (OpenFOAM/OFFBEAT) acoplam somente *out-of-process* via preCICE. |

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
- `optimization/dakota_driver.py` (Anel 3) expõe CLI `pysubchannel-dakota params.in results.out`, suporta modo `batch`/persistente + cache `.npz` de `FluidTable2D` + *warm-start* de `SubchannelSession` e emite `FAIL` limpo para geometrias fisicamente inviáveis.

### Onda 3 — Núcleo Completo Multi-Escala, Bocais & Aranha (`core/core_map.py` + `backends/`)
- Como `SubchannelGeometry` já representa qualquer grafo planar em CSR (estendido com `gap_k_mult`, `gap_beta_mult`, `inlet_k_loss`, `outlet_k_loss`, `inlet_blocked`, `outlet_blocked` e `coarse_group` no Anel 0A), `ReactorCoreBuilder` gera 3 níveis de fidelidade sobre o mesmo contrato (`360°` e `1/4`, interfaces `shared` e `split`):
  1. **Lumped** (`lumped_1ch` ou `lumped_4ch`) para sistema e triagem Dakota;
  2. **Zooming Multi-Escala 2-way** (elementos quentes pino-a-pino acoplados via gaps inter-elementos com equivalência hidráulica a vizinhos *coarse* + canal de *bypass*);
  3. **Full-Core Pino-a-Pino** (`360°` ou `1/4`, preset Westinghouse 17×17 BEAVRS/VERA + construtor genérico 2D) com PCG matrix-free paralelo (`prange`), pré-condicionador de 2 níveis (`Line-TDMA` axial + espaço grosso agregado) e opção `pyamg` (MIT).
- Inclui `LowerNozzleSpec` e `UpperNozzleSpec` (bocal inferior/superior, bloqueios locais parciais ou totais na entrada e saída por elemento ou subcanal, e efeito da posição da aranha / RCCA na perda de carga superior), pleno inferior `uniform_pressure`, generalização SoA de `fuel.py`/`grids.py`, VTK 3D binário multi-escala e mapa 2D com drill-down na GUI web.

### Onda 4 — Transiente Pré-CHF (`v0.4.0`), Acoplamento Multifísico (`v0.5.0`) e Pós-CHF/Reversão (`v0.6.0`)
- **`v0.4.0` (Transiente Pré-CHF + Cinética 0D + Decaimento):** `SubchannelSession.solve(dt > 0)` em Backward Euler implícito com condução radial transiente acoplada (vareta PWR e tubo aquecedor PSBT), cinética pontual 0D (6 grupos) e calor de decaimento dinâmico (ANSI/ANS-5.1 + actinídeos), checkpoints/rollback (`SessionCheckpoint`), `TransientRunner`, `.pvd`/`.vtu` decimados, GUI transiente e validação dinâmica PSBT (`7T`, `11T`, `12T`).
- **`v0.5.0` (Adaptadores Multifísicos `coupling/` — Onda 5):** `MeshMapper` conservativo (`< 1e-12`, 1:1 *fine-mesh* Vieira et al. 2020, 1D/2D CSR/3D/não-estruturado), `uncertainty.py` (GCI / Richardson, Celik et al. 2008), `relaxation.py` (Picard, Robbins-Monro, Aitken $\Delta^2$), `SubchannelGeometry` 2D opcional com dispatch isolado para `backends/numba_cpu_deformed.py` (kernels 1D intocados), `pressure_out` vetorial, `t_bulk` e `q_wall` externo em `SubchannelSession`, `coupling/openmc_adapter.py` (`openmc.lib`, *subprocess*, surrogate), `coupling/serpent_adapter.py` (IFC tipo 2/7), `coupling/precice_adapter.py` (OpenFOAM, OFFBEAT Robin–Neumann e Dirichlet, 2/3-way com *checkpointing*), `coupling/fmi_adapter.py` (FMI 2.0 CS bidirecional com `inlet_bc_type` fixo) e `coupling/orchestrator.py` (4-way). Todos os imports de terceiros (`openmc`, `precice`, `fmpy`, `pythonfmu`, `h5py`) são estritamente *lazy*.
- **`v0.6.0` (Pós-CHF, Reversão Axial & `FluidTable2D` v2):** curva completa de ebulição pós-CHF com *rewet*, vapor superaquecido 2D em `FluidTable2D` (`format_version = 2`) e *upwind* bidirecional iterativo para `m_dot < 0`.

---

## 4. Gates Automatizados de Qualidade

Todo pull request ou etapa concluída deve passar integralmente em:

```bash
ruff check src tests
mypy src/pysubchannel
pytest -v
```

O arquivo `tests/test_architecture.py` garante que nenhuma contribuição (humana ou assistida por IA) quebre as fronteiras do DAG, introduza objetos em `@njit`, omita `cache=True` ou viole o isolamento MIT do núcleo.
