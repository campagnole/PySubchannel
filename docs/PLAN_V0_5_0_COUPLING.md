# Plano de Implementação — PySubchannel `v0.5.0` (Onda 5: Acoplamento Multifísico)

Este documento registra o plano aprovado (após duas rodadas de `/grill-me`) para a **versão `v0.5.0` — Onda 5: Acoplamento Multifísico**, seguindo o fluxo obrigatório **Spec → Contrato → Teste → Código** ([`AGENTS.md`](../AGENTS.md)), o DAG de anéis ([`docs/ARCHITECTURE.md`](ARCHITECTURE.md)) e o isolamento estrito de licença MIT.

---

## 1. Decisões Estratégicas Consolidadas

1. **Regressão Zero Garantida por Isolamento:** os kernels 1D existentes em `src/pysubchannel/backends/numba_cpu.py` e `src/pysubchannel/core/fuel.py` permanecem **100% intocados**. Quando `geom.has_axial_deformation` é `True`, o backend despacha para o módulo dedicado `src/pysubchannel/backends/numba_cpu_deformed.py` (Anel 1) e para kernels auxiliares 2D em `core/fuel.py` (Anel 0B).
2. **Fronteira Termo-Mecânica Completa (OFFBEAT / FEniCSx):** suporte a modo **Robin–Neumann** (`t_bulk`, `htc`, `pressure` → OFFBEAT → `q_wall` substituindo solver 1D interno + `delta_r_clad` + `t_fuel_doppler` opcional) e modo **Dirichlet / deformação** (solver 1D interno ativo + `delta_r_clad`).
3. **Neutrônica Monte Carlo (OpenMC + Serpent 2) & Vieira et al. (2020):**
   - Modo **fine-mesh 1:1** (`MeshMapper.identity_1to1`), malhas não-estruturadas / célula-a-célula, `RegularMesh` 3D e `CoreModel` multi-escala (`1/4 ↔ 360°`).
   - Adaptador **OpenMC** (`openmc.lib`, *subprocess* XML/H5 e `SurrogateNeutronicsDriver`) e adaptador **Serpent 2 IFC** (escritor/leitor puro de interface multifísica tipo 2 regular e tipo 7 não-estruturada + `*_res.m`).
   - Relaxação configurável (**Picard**, **Robbins-Monro**, **Aitken $\Delta^2$**) com critério opcional estatístico via $\sigma(k_{\text{eff}})$ / $\sigma(P)$.
   - Módulo `coupling/uncertainty.py` com **GCI / extrapolação de Richardson (Celik et al., 2008; Roache; Vieira et al., 2020)** para QoIs escalares e perfis axiais, combinando $U_{\text{num}} = \sqrt{U_d^2 + U_{\text{MC}}^2 + U_{\text{iter}}^2}$.
4. **preCICE v3 (2-way, 3-way e Orquestrador 4-way):** interface `cfd_inlet` aceita `(MassFlow, Enthalpy)` ou `(Velocity, Temperature)` (conversão via `FluidTable2D` na borda, conservação simultânea de $\dot{m}$ e $\dot{m} h$), `cfd_outlet` com `pressure_out` vetorial, `structural_rods` com *checkpointing* implícito (`SessionCheckpoint`), gerador `precice-config.xml` v3 e `Multiphysics4WayOrchestrator` (`OpenMC/Serpent + OpenFOAM + PySubchannel + OFFBEAT`).
5. **FMI 2.0 Co-Simulation Bidirecional:** `PySubchannelFMUSlave` exportável (`.fmu` portátil ou *lazy* `pythonfmu`) + `FMICoSimMaster` (*lazy* `fmpy` / `SimplePrimaryLoopModel`) com parâmetro fixo `inlet_bc_type` (`"enthalpy"` ou `"temperature"`).
6. **Interface Completa:** seção opcional `coupling:` validada pelo motor *banana* no arquivo único YAML, CLI `pysubchannel coupling ...`, Estúdio de Acoplamento ativo na aba master **Acoplamento** da GUI Web e exemplos autocontidos em `examples/coupling/`.
7. **Validação PSBT em 2 Estágios:** nesta entrega rodam todos os *gates* (`ruff`, `mypy`, `pytest -v`) e `run_validation.py --sections quick` em diretório temporário (confirmando `delta = +0,0000` frente à `v0.4.0`). A campanha completa `all` (~22 min) para congelar `validation/psbt/results/v0.5.0/` é executada após revisão final do código.

---

## 2. Arquitetura (DAG Estrito)

```mermaid
flowchart TD
    R3["Anel 3 — Acoplamento, YAML, CLI & GUI<br/>coupling/{base,relaxation,mesh_mapper,uncertainty,openmc_adapter,serpent_adapter,precice_adapter,fmi_adapter,orchestrator}.py<br/>io/{schema,input_file,cli}.py | gui/ | examples/coupling/"]
    R2["Anel 2 — Sessão & Desempenho<br/>session.py (pressure_out vetorial, t_bulk, q_wall externo, deformação 2D, SessionCheckpoint)<br/>performance/metrics.py"]
    R1["Anel 1 — Backends Numéricos<br/>backends/numba_cpu.py (1D intocado + dispatch) | backends/numba_cpu_deformed.py (2D)"]
    R0B["Anel 0B — Física Local<br/>core/fuel.py (1D intocado + helpers 2D e HTC bulk)"]
    R0A["Anel 0A — Estruturas SoA<br/>core/geometry.py (campos opcionais 2D: area_z, wetted_perim_z, heated_perim_z, dh_z, gap_width_z)"]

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

---

## 3. Invariantes e Verificações Obrigatórias

- **Isolamento MIT:** `openmc`, `precice`, `pyprecice`, `fmpy`, `pythonfmu` proibidos nos Anéis 0A–2 e permitidos apenas via *import lazy* dentro de funções em `src/pysubchannel/coupling/` (verificado via AST em `tests/test_architecture.py`).
- **Conservação:** potência no `MeshMapper` `< 1e-12`, massa e fluxo de entalpia `< 1e-12`, solver massa `< 1e-12` e energia `< 1e-11` (estacionário e transiente, inclusive sob deformação axial 2D e `pressure_out` vetorial).
- **Simetria e Deformação:** `apply_rod_radius_deformation` sempre calculado a partir de `self._base_geom` (sem acúmulo espúrio entre iterações Picard/preCICE), preservando simetria 2×2 (`max |w'| < 1e-12`).
- **Gates:**
  - `ruff check src tests`
  - `mypy src/pysubchannel`
  - `pytest -v`
  - Sanity check PSBT `quick` com `delta = +0.0000` frente à `v0.4.0`.

---

## 4. Mapa de Etapas

1. **Etapa 1 — Spec & Docs:** `docs/PHYSICS_SPEC.md` (Seção 12 + Vieira et al. 2020 + Celik et al. 2008), `docs/ARCHITECTURE.md`, `docs/INPUT_FILE_SPEC.md`.
2. **Etapa 2 — Núcleo (Anéis 0A–2):** `core/geometry.py`, `backends/numba_cpu_deformed.py`, dispatch mínimo em `backends/numba_cpu.py`, helpers 2D/HTC em `core/fuel.py`, extensões de acoplamento em `session.py` e `performance/metrics.py`.
3. **Etapa 3 — Camada `coupling/` (Anel 3):** `base.py`, `relaxation.py`, `mesh_mapper.py`, `uncertainty.py`, `openmc_adapter.py`, `serpent_adapter.py`, `precice_adapter.py`, `fmi_adapter.py`, `orchestrator.py`, `__init__.py`, `pyproject.toml`.
4. **Etapa 4 — Interfaces:** bloco `coupling:` *banana* em `io/schema.py` e `io/input_file.py`, CLI `pysubchannel coupling` em `io/cli.py`, exemplos em `examples/coupling/` e `examples/inputs/`, Estúdio de Acoplamento na GUI Web (`gui/`).
5. **Etapa 5 — Testes, Bump `0.5.0` e Sanity Check PSBT:** suítes completas em `tests/`, `CHANGELOG.md`, `README.md`, `ruff`, `mypy`, `pytest -v` e `run_validation.py --sections quick`.
