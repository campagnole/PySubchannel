# PySubchannel

Código aberto e modular de análise termo-hidráulica por subcanal para reatores nucleares refrigerados a água pressurizada (PWR), desenvolvido para **pesquisa científica e ensino**.

> [!IMPORTANT]
> **Desenvolvimento assistido por IA e conferência humana em andamento**
>
> O PySubchannel foi gerado com auxílio de ferramentas de Inteligência Artificial e estruturado para que humanos e agentes de IA trabalhem em conjunto na programação. A **conferência humana das funções ainda está em andamento**: utilize o código com o devido cuidado, verificando criticamente os resultados antes de empregá-los em estudos, publicações ou qualquer aplicação. **Contribuições que melhorem o código, os modelos físicos, os testes ou a documentação são muito bem-vindas.**
>
> Cada etapa de implementação passa por um planejamento prévio e exige verificações estruturadas, seguindo o fluxo obrigatório **Spec → Contrato → Teste → Código** e os *gates* de qualidade (`ruff check src tests`, `mypy src/pysubchannel` e `pytest -v`), de modo a minimizar erros e manter a consistência do projeto. Essas regras estão descritas nos arquivos de diretrizes para agentes:
>
> - [`AGENTS.md`](AGENTS.md) — diretrizes gerais (especificação física em SI, separação SoA × API, dependências do núcleo, licenciamento MIT e verificações obrigatórias);
> - [`src/pysubchannel/backends/AGENTS.md`](src/pysubchannel/backends/AGENTS.md) — regras específicas para os kernels numéricos (`@njit`, arrays contíguos);
> - [`src/pysubchannel/coupling/AGENTS.md`](src/pysubchannel/coupling/AGENTS.md) — regras para adaptadores de acoplamento multifísico;
> - [`.agents/skills/`](.agents/skills/) — roteiros (*runbooks*) para tarefas recorrentes: `add-closure`, `add-coupling-adapter` e `dakota-study`;
> - complementados por [`docs/PHYSICS_SPEC.md`](docs/PHYSICS_SPEC.md) e [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) (DAG de anéis validado por `tests/test_architecture.py`).
>
> Além de produzir um código para estudos e ensino de engenharia nuclear, o projeto pretende **testar os limites das ferramentas atuais de IA no desenvolvimento de códigos complexos na área nuclear**, adotando uma filosofia estruturada de arquivos e pastas para orientar o desenvolvimento.

## Destaques da Versão 0.5.4 (Acoplamento OpenMC Test Case 2A, ParaView Padrão & Abertura Completa de `*_RES` na GUI)
- **Benchmark Acoplado OpenMC ↔ PySubchannel (`Test Case 2A`, Feixe PWR 5×5):** novo exemplo declarativo [`examples/multiphysics_coupling/test_case_2a_5x5_openmc.yaml`](examples/multiphysics_coupling/test_case_2a_5x5_openmc.yaml) e driver serial [`examples/multiphysics_coupling/run_test_case_2a_openmc.py`](examples/multiphysics_coupling/run_test_case_2a_openmc.py) (backends `auto|docker|native|surrogate`, fluido `iapws|constant`), com mapeamento pino-a-pino em xadrez 4%/2%, conversão explícita `RectLattice` Y-flip, Doppler efetivo de **Arnold & Dannels**, refletores axiais e convergência hierárquica em 3 níveis (Seção 12.8 de [`docs/PHYSICS_SPEC.md`](docs/PHYSICS_SPEC.md)).
- **ParaView & CSV/JSON como Saída Padrão:** `outputs.vtk`, `outputs.summary_json`, `outputs.outlet_csv` e `outputs.axial_csv` agora são `true` por padrão (use `vtk: false` ou `--no-vtk` para desativar). Casos de feixe geram automaticamente `vtk/*_subchannels.vtu`, `vtk/*_fuel_rods.vtu` e o conjunto MultiBlock **`vtk/*_paraview.vtm`** (com campos extras de pino no Test Case 2A: `pin_power_W`, `power_density_W_m3`, `t_fuel_eff_K`, `enrichment_wt_pct`), além de tabelas CSV 3D/axiais prontas para pós-processamento.
- **Abertura Completa de Qualquer Pasta `*_RES/` na Web GUI:** a interface carrega resultados de CLI, scripts acoplados (inclusive em subpastas de `workdir`, `max_depth=2`) e pastas antigas **sem `gui_result.json`** (reconstrução automática a partir de `checkpoint.npz` + `input_snapshot.yaml`). Novos botões **Abrir Resultado (`*_RES`)...**, links ParaView diretos na barra superior e cards de **Arquivos ParaView & Pós-Processamento** e **Acoplamento Neutrônica ↔ Termohidráulica** na aba **Dados & Tabela**.

## Destaques da Versão 0.5.3 (Paradigma de Arquivos, Exemplos Protegidos, `NOME_RES` & Condição Inicial)
- **Paradigma Clássico Baseado em Arquivos (Zero Presets Hardcoded):** a interface gráfica (`pysubchannel-gui`) removeu os seletores de presets embutidos e passou a operar com barra fixa de projeto (**Novo / Abrir / Exemplos / Salvar / Salvar como / Resultados & CI**), pasta de trabalho (`workdir`) persistente, navegador de arquivos web leve embutido (`/api/fs/list`, `/api/fs/mkdir` com atalhos, filtro e criação de pasta — sem subprocesso `tkinter`), importação nativa pelo navegador (`<input type="file">` e *Drag-and-Drop* via `/api/case/open-content`) e sincronização cirúrgica entre o formulário lateral e o arquivo `.yaml` (preservando blocos avançados não mapeados).
- **Exemplos Temáticos & Proteção contra Sobrescrita (`is_example`):** a pasta `examples/` foi reorganizada em subpastas temáticas (`bundles/`, `grids_and_materials/`, `full_core/`, `transients/`, `benchmarks_psbt/`, `optimization_dakota/`, `multiphysics_coupling/` e `scripts/`), e `src/pysubchannel/io/presets/` foi removido. Arquivos dentro de `examples/` ou que carreguem `case.is_example: true` (ou `# pysubchannel-example: true` nas primeiras 15 linhas) são protegidos contra sobrescrita — permitindo que usuários definam seus próprios arquivos-exemplo em qualquer pasta (`Save` redireciona para `Save As`, removendo a flag por padrão).
- **Pasta Automática de Resultados `<workdir>/<NOME>_RES/`:** CLI e GUI gravam um pacote completo (`manifest.json`, `input_snapshot.yaml`, `checkpoint.npz`, `gui_result.json`, `transient_frames.json`, `core_drilldowns.json`, `summary.json`, CSVs e subpastas sob demanda `vtk/`, `dakota/`, `coupling/`). Ao abrir um `.yaml`, o resultado existente é recarregado automaticamente com badge de status (`loaded` ou `stale` via hash SHA-256 do snapshot).
- **Condição Inicial (Estacionário *Warm-Start* & Transiente *Restart*):** resultados salvos (`*_RES/` ou `.npz`) podem ser usados como condição inicial em novas simulações estacionárias ou transientes (incluindo continuação e partida a partir de estado estacionário com auto-inicialização de `fuel_state`/`kinetics_state`), com **interpolação axial automática** em coordenada normalizada $\xi \in [0, 1]$ quando `n_z`/`z_nodes` diferem (exigindo mesma topologia `(n_ch, n_gap)`).

## Destaques da Versão 0.5.0 (Onda 5 — Acoplamento Multifísico & Incerteza GCI)
- **Isolamento 1D + Deformação Axial 2D & `pressure_out` Vetorial:** os kernels 1D originais (`numba_cpu.py` e `core/fuel.py`) permanecem 100% intocados; geometrias axialmente deformadas despacham automaticamente para `backends/numba_cpu_deformed.py` (estacionário e transiente) com suporte a `apply_rod_radius_deformation`, `pressure_out` vetorial por subcanal e contorno estrutural Robin–Neumann (`q_wall`, `delta_r_clad`, `t_fuel_doppler`) ou Dirichlet.
- **OpenMC / Serpent 2 + Incerteza GCI (Vieira et al., 2020):** `MeshMapper` conservativo (1:1, axial, 2D CSR, 3D, não estruturado), relaxação Picard / Robbins-Monro / Aitken $\Delta^2$, critério estatístico MC opcional ($\sigma(k_{\text{eff}})$ / $\sigma(P)$), drivers `openmc.lib`, *subprocess* XML/H5, **Serpent 2 IFC** (tipos 2 e 7) e módulo `coupling/uncertainty.py` com **GCI / extrapolação de Richardson** (Celik et al., 2008).
- **preCICE v3 (2/3/4-Way) & FMI 2.0 Co-Simulation:** acoplamento *out-of-process* com **OpenFOAM** (`mass_flow_enthalpy` ou `velocity_temperature` + `pressure_out` vetorial) e **OFFBEAT**, `Multiphysics4WayOrchestrator`, exportação `.fmu` portátil (ou `pythonfmu` lazy), `FMICoSimMaster` (explícito/implícito com rollback via `FMUstate`) e Estúdio de Acoplamento ativo na GUI Web (`pysubchannel-gui`).
- **CLI & Exemplos de Acoplamento:** `pysubchannel coupling status`, `precice-config`, `export-fmu`, `fmi-manifest` e `gci-demo`, além dos scripts em `examples/multiphysics_coupling/` e do YAML `examples/multiphysics_coupling/multiphysics_coupling_demo.yaml`.

## Destaques da Versão 0.4.0 (Onda 4 — Solver Transiente Implícito, Cinética 0D & Calor de Decaimento)
- **Solver Transiente Implícito pré-CHF (`dt > 0`, `m_dot >= 0`, `h <= h_g`):** formulação Backward Euler acoplada (`SubchannelSession.solve(dt=...)`) com estabilização de compressibilidade em modo transitório, sub-stepping automático (`dt/2`), *rollback* limpo via `SessionCheckpoint` (memória e `.npz` atômico), acoplamento Picard *tight* `cinética/decaimento ↔ vareta ↔ fluido`, `DNBR` baseado em fluxo de parede real `q''_wall` e inserção dinâmica da aranha RCCA (`CoreModel.with_spider_insertion`).
- **Condução Radial 1D Transiente & Tubo Aquecedor Elétrico PSBT:** `cp(T)` tabulado / energia interna exata `u(T)` para `pwr_pellet` e novo `rod_type="heater_tube"` (`Inconel-600` + isolante `boron_nitride`/`alumina` e espessura axial variável `r_clad_inner_z`), mantendo regressão zero bit-a-bit no estacionário.
- **Cinética Pontual 0D & Calor de Decaimento Dinâmico:** banco declarativo `kinetics.yaml` (`pysubchannel db kinetics`) com 6 grupos de precursores (`u235_thermal_keepin`, `pu239_thermal_keepin`, `pwr_uo2_boc`, `pwr_uo2_eoc`), decaimento **ANSI/ANS-5.1-1979 (23 grupos)** / **ANS-73 (11 grupos)** e cadeia `U-239 → Np-239`, com normalização exata de equilíbrio $P_0 = P_{\text{imm},0} + P_{\text{decay},0}$.
- **YAML/CLI, ParaView `.pvd` & GUI Web Transiente:** novos blocos `transient:`, `kinetics:`, `decay_heat:`, 4 exemplos prontos em `examples/inputs/transiente_*.yaml`, exportação de coleções `.pvd`/`.vtu`, além de modo **Transiente** na GUI (`pysubchannel-gui`) com 5 presets, streaming SSE `transient_step`, aba **Série Temporal** SVG nativa e barra de *playback*.
- **Validação OECD/NEA PSBT `v0.4.0` (`dt = 0,2 s`):** regressão zero exata (`delta = +0,0000`) em todas as métricas estacionárias/QS frente à `v0.3.0`, melhoria no **7T dinâmico** (`0,0572` QS → **`0,0537`** Trans., `-6,1%`; conservação `5,73e-16` / `1,16e-12`) e **`1,57%`** no DNB transiente 11T/12T (vs. `2,51%` SCF).

## Destaques da Versão 0.3.2 (Núcleos Heterogêneos, Elementos Distintos & Combustível Anômalo)
- **Elementos Combustíveis Distintos no Mesmo Núcleo (`CoreAssemblyTypeSpec`, `assembly_types` + `assembly_type_map` / `assembly_type_overrides`):** combine no mesmo núcleo elementos de projetos/fornecedores diferentes (núcleos mistos / *Lead Test Assemblies*) com **diâmetros de varetas/tubos guias diferentes**, **grades espaçadoras diferentes** (alinhadas automaticamente à união das elevações com conservação exata da perda $K$), **bocais inferior/superior diferentes** e **condução radial 1D própria por vareta** (`r_fuel`, `r_clad_inner`, `r_clad_outer`, `h_gap`).
- **Combustíveis Anômalos (Dilatação/*Swelling*, *Bowing* Lateral & Bloqueios Axiais Localizados):** modele deformações em pinos individuais via `rod_diameter_overrides` (dilatação/*ballooning*), `rod_bowing_offsets` (`[dx, dy]` com interseção analítica exata círculo–retângulo conservando área $\pi R^2$ e perímetro $2\pi R$ à precisão de máquina e largura de gap euclidiana exata) e `local_blockages` (`LocalAxialBlockageSpec` por elemento ou subcanais específicos em qualquer elevação axial). Veja o exemplo pronto [`examples/inputs/nucleo_heterogeneo_anomalo.yaml`](examples/inputs/nucleo_heterogeneo_anomalo.yaml) e a Seção 10.6 de [`docs/PHYSICS_SPEC.md`](docs/PHYSICS_SPEC.md).
- **GUI Web Integrada (Heterogêneo, NuScale, SMR Customizado & Studio YAML/Banana):** a interface gráfica (`pysubchannel-gui`) inclui os novos presets de núcleo (**Núcleo Heterogêneo 3×3 + Anômalo**, **SMR NuScale NPM-160** e **SMR Customizado 21 elem.**), controles de elementos distintos na sidebar, mapa 2D categórico por tipo de elemento (`assembly_type_id`) com destaque de bloqueio axial, e a nova aba **Arquivo YAML** para carregar presets/exemplos, exportar a configuração da GUI para `.yaml`, validar com diagnóstico *banana* e executar com streaming SSE e visualização completa.

## Destaques da Versão 0.3.1 (Interface por Arquivo Único YAML Estilo OpenMC + Recurso "Banana")
- **Arquivo Único Declarativo & CLI Unificada (`pysubchannel` / `python -m pysubchannel`):** especifique toda a simulação (geometria `bundle`, núcleo multi-escala `core` ou benchmark `psbt`, grades espaçadoras, bocais/bloqueios/aranha, fluido, vareta 1D, solver, limites e exportações JSON/CSV/VTK) em um único arquivo `.yaml`, com números puros em SI e suporte opcional a unidades legíveis (`15.5 MPa`, `296 C`, `12.6 mm`, `24 kW/m`, `3411 MW`).
- **Diagnóstico Interativo "Banana" (Estilo OpenFOAM):** coloque `banana` (ou `?`) em qualquer variável ou seção — ou cometa qualquer erro/omissão no arquivo — e o PySubchannel responde imediatamente no formato **`"Ops! Isso não está certo ... Esperamos por algo assim:"`**, indicando a linha no YAML, uma frase curta lembrando o significado da variável, todas as opções válidas (ou tipo numérico/unidade/faixa), sugestão de typo e o bloco mínimo necessário para rodar.
- **Presets Legíveis Baseados em Arquivos YAML (`src/pysubchannel/io/presets/`):** todos os 11 presets oficiais (`pwr_3x3.yaml`, `westinghouse_17x17.yaml`, `kwu_16x16.yaml`, `westinghouse_16x16.yaml`, `core_beavrs_17x17.yaml`, `core_minicore_3x3.yaml`, `core_nuscale.yaml`, `core_heterogeneous_mixed.yaml`, `core_custom_reactor.yaml`, `psbt_b5_51121.yaml` e `psbt_s1_12223.yaml`) são arquivos YAML completos, comentados e diretamente executáveis, que também podem ser inspecionados (`pysubchannel presets [nome]`) ou herdados via `preset: <nome_ou_caminho.yaml>`.
- **Exemplos Didáticos de SMR (NuScale & Reator 100% Customizado):** [`examples/inputs/nuscale_smr.yaml`](examples/inputs/nuscale_smr.yaml) modela o módulo **NuScale NPM-160** (37 elementos NuFuel-HTP2™ 17×17, $H = 2{,}0\text{ m}$, 5 grades HMP/HTP, circulação natural a 12,76 MPa / 160 MWth), e [`examples/inputs/reator_customizado_completo.yaml`](examples/inputs/reator_customizado_completo.yaml) demonstra passo a passo, sem presets ocultos, como montar um reator SMR/PWR de 21 elementos (7×7) do zero com mapa ASCII, diâmetros, passos, posições de tubos guias, 5 grades explícitas, bocais, orificing, bloqueio parcial, aranha RCCA, bypass e mapa radial customizado.
- **API Python Estilo OpenMC (`pysubchannel.io`):** `SimulationInput.from_file("caso.yaml")`, `to_yaml(...)`, `run_input_file(...)`, `list_presets()`, `get_preset_path(...)`, `generate_template(...)` e `describe_schema(...)`. Consulte [`docs/INPUT_FILE_SPEC.md`](docs/INPUT_FILE_SPEC.md) e os exemplos prontos em `examples/inputs/`.

## Destaques da Versão 0.3.0 (Onda 3 — Núcleo Multi-Escala, Bocais & Aranha RCCA + Validação PSBT)
- **Análise Multi-Escala de Núcleo PWR (`ReactorCoreBuilder` e `SubchannelSession.from_core`):** suporte nativo a mapas 2D arbitrários e preset **Westinghouse 17×17 VERA/BEAVRS (193 elementos)** em simetria `360°` ou `1/4`, com fidelidades **`lumped_1ch`**, **`lumped_4ch`**, **Zooming 2-way monolítico** e **Full-Core `pin_by_pin`** (~14.076 subcanais em 1/4 BEAVRS), fronteiras inter-elemento `shared` (CTF/SUBCHANFLOW) ou `split` e canal de **bypass** paralelo.
- **Bocais Inferior/Superior, Bloqueios Locais & Posição da Aranha (RCCA):** configuração em SI (`LowerNozzleSpec`, `UpperNozzleSpec`, `SpiderSpec`) de perdas localizadas nos bocais, orificing, bloqueios **parciais** (Idelchik/Borda-Carnot) ou **totais** (`inlet_blocked`/`outlet_blocked` com redistribuição lateral 100% conservativa) por elemento ou subcanal, pleno inferior de pressão uniforme (`inlet_bc_mode="uniform_pressure"`) e sensibilidade à inserção da aranha de barras de controle no bocal superior.
- **Solver Escalável Paralelo (`prange`) & AMG Opcional:** PCG matrix-free paralelo com pré-condicionador simétrico V-cycle de 2 níveis (`Line-TDMA` axial + espaço grosso de Galerkin, `linear_solver="pcg_2level"`), solver opcional MIT **`pyamg`** (`pip install -e ".[fullcore]"`, `linear_solver="pcg_pyamg"`), energia Gauss-Seidel paralela por coloração de grafo e condução radial 1D generalizada em topologia CSR (`solve_core_fuel_rods`).
- **Núcleo acessível em Python/Numba:** layout *Structure of Arrays* (SoA) preparado para acoplamento *zero-copy* com futuros backends de alta performance em C++ ou Rust.
- **Solver Acoplado SIMPLE (Monofásico e Bifásico):** malha deslocada com matriz esparsa SPD de correção de pressão, garantindo conservação exata de massa ($< 10^{-12}$) e energia ($< 10^{-11}$) mesmo em núcleos multi-escala, bloqueios totais e escoamento bifásico com grades espaçadoras.
- **Modelagem Bifásica Completa:**
  - Ebulição sub-resfriada (NVG) via **Bowring (1962, HPR-10) + Levy (1967)** (padrão) ou **Saha-Zuber (1974) + Levy**.
  - Fração de vazio via **Chexal-Lellouche (1992)** (padrão), **Drift-Flux (Zuber-Findlay, 1965)** ou **HEM**.
  - Mistura turbulenta bifásica com **multiplicador de Beus (1970)** ($\Theta_M = 5{,}0$, padrão) e opção configurável **EMVD (Lahey & Moody, 1977)**.
  - Multiplicador de atrito bifásico de **Müller-Steinhagen & Heck (1986)**.
  - Transferência de calor em ebulição nucleada via **Thom (1965)**.
  - Fluxo Crítico de Calor (CHF) e margem **DNBR** via **EPRI-1 / Columbia (Reddy & Fighetti, 1983)** (faixa ampla, padrão) ou **Westinghouse W-3 (Tong, 1967) × $F_s$**.
- **Condução Radial 1D na Vareta:** pastilha de $\text{UO}_2$ (Fink 2000) + *gap* de hélio + revestimento Zircaloy-4 (MATPRO/IAEA), com temperatura efetiva de Rowlands para feedback Doppler.
- **Benchmark OECD/NEA PSBT:** casos oficiais da Fase I — Exercício 1 (Subcanais S1–S4 com dimensões exatas da Tabela 13) e Exercício 2 (Feixe 5×5 B5 com 17 grades espaçadoras).
- **Validação OECD/NEA PSBT (Linhas de Base `v0.2.0`, `v0.2.5` e `v0.3.0`):** reprodução completa das Seções 3.1 a 3.6 e Exercício I-4 do artigo de Imke & Sanchez (2012) em `validation/psbt/`, com base experimental autocontida, tabela IAPWS-IF97 comprimida, scripts CLI, lançadores `.bat`/`.sh`, relatórios técnicos e 6 painéis comparativos salvos em `validation/psbt/results/v0.3.0/` (preservando os históricos `v0.2.5/` e `v0.2.0/`).
- **Visualização 3D & GUI Multi-Escala:** exportação nativa em `.vtu` (XML VTK **binário base64** vetorizado para núcleos com $>10^5$ células, zero dependências externas) para o **ParaView**, além de interface gráfica web local (`pysubchannel-gui`) com mapa 2D do núcleo, controle de bocais/bloqueios/aranha e *drill-down* interativo por elemento.
- **Preparado para Multifísica:** contratos desacoplados para integração com **OpenMC** (`openmc.lib`), **OpenFOAM / OFFBEAT** (via **preCICE**) e códigos de sistema (**OpenModelica / FMI**).

## Instalação Rápida

```bash
python -m venv .venv
source .venv/bin/activate  # No Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Para usar propriedades reais **IAPWS-IF97** via CoolProp e o pré-condicionador opcional **AMG** (`pyamg`, MIT) para núcleos completos:

```bash
pip install -e ".[dev,thermo,fullcore]"
```

## Execução por Arquivo Único (CLI), Testes, Exemplos e Interface Gráfica

```bash
# Listar/inspecionar exemplos YAML temáticos, gerar um caso (sem flag is_example), validar ("banana") e executar:
pysubchannel examples
pysubchannel examples bundles/westinghouse_17x17
pysubchannel init full_core/core_custom_reactor_7x7 -o meu_reator.yaml
pysubchannel validate meu_reator.yaml
pysubchannel run meu_reator.yaml --workdir ./trabalho   # grava em ./trabalho/meu_reator_RES/
pysubchannel schema solver.void_model                  # consulta opções de qualquer campo no terminal

# Rodar os exemplos prontos de arquivo único (incluindo o reator 100% customizado):
pysubchannel run examples/full_core/core_custom_reactor_7x7.yaml
pysubchannel run examples/bundles/pwr_3x3.yaml
pysubchannel run examples/full_core/core_beavrs_quarter_zooming.yaml
pysubchannel run examples/benchmarks_psbt/psbt_b5_51121.yaml
pysubchannel run examples/transients/transient_lofa_pwr3x3.yaml
pysubchannel run examples/transients/transient_scram_decay.yaml
pysubchannel run examples/transients/transient_ria_kinetics.yaml
pysubchannel db kinetics

# Acoplamento multifísico (v0.5.0+):
pysubchannel coupling status
pysubchannel coupling precice-config --scenario three_way_openfoam_subchannel_offbeat -o precice-config.xml
pysubchannel coupling export-fmu examples/multiphysics_coupling/multiphysics_coupling_demo.yaml -o pysubchannel.fmu
pysubchannel coupling gci-demo
python examples/multiphysics_coupling/run_openmc_coupling_demo.py
python examples/multiphysics_coupling/run_precice_3way_demo.py
python examples/multiphysics_coupling/run_fmi_cosim_demo.py

# Suíte de testes e scripts Python didáticos:
pytest -v
python examples/scripts/run_pwr_3x3.py
python examples/scripts/run_core_multiscale.py
python examples/scripts/validate_psbt.py
```

Para abrir a **interface gráfica web local** (painel de configurações à esquerda e visualizações 2D/1D/radial/VTK à direita, sem dependências Qt):

```bash
python -m pysubchannel.gui
# ou, após `pip install -e .`:
pysubchannel-gui
```

Os arquivos `.vtu` gerados em `output_vtk/` podem ser abertos diretamente no **ParaView**.

## Execução da Suíte Completa de Validação PSBT

Os dados experimentais OECD/NEA PSBT (Vols. I–III), os dados de referência do SUBCHANFLOW e a tabela termodinâmica IAPWS-IF97 comprimida estão incorporados em `validation/psbt/`. Para reexecutar localmente a validação completa (ou um subconjunto rápido) e comparar com a linha de base oficial `v0.2.5`:

```bat
:: Windows (Prompt de Comando, PowerShell ou duplo clique)
validation\psbt\run_psbt_validation.bat          :: Campanha completa (Seções 3.1–3.6 + gráficos)
validation\psbt\run_psbt_validation.bat quick    :: Execução rápida (~45 s: 3.1, 3.3, 3.4, 3.6)
```

```bash
# Linux / macOS
./validation/psbt/run_psbt_validation.sh all
```

| Campanha PSBT | `v0.3.0` (Est./QS) | **`v0.4.0` (Trans., `dt = 0,2 s`)** | SUBCHANFLOW 2.1 |
| :--- | :---: | :---: | :---: |
| **3.4 Transientes B7 — Série 7T** (RMSE $\alpha$) | `0,0572` *(QS)* | **`0,0537`** *(`-6,1%`)* | `0,0431` *(Trans.)* |
| **3.6 DNB Transiente 11T/12T** (RMSE $Q_{\text{crit}}$) | `1,55%` *(QS)* | **`1,57%`** | `2,51%` *(Trans.)* |

Consulte o relatório oficial da `v0.4.0` em [`validation/psbt/results/v0.4.0/REPORT.md`](validation/psbt/results/v0.4.0/REPORT.md) (e os históricos congelados em [`v0.3.0/REPORT.md`](validation/psbt/results/v0.3.0/REPORT.md), [`v0.2.5/REPORT.md`](validation/psbt/results/v0.2.5/REPORT.md) e [`v0.2.0/REPORT.md`](validation/psbt/results/v0.2.0/REPORT.md)), o guia em [`validation/psbt/README.md`](validation/psbt/README.md) e o histórico de versões em [`CHANGELOG.md`](CHANGELOG.md).

## Estrutura do Projeto

```text
py-subchannel/
├── docs/PHYSICS_SPEC.md        # Especificação matemática consolidada (Fase 1, Fase 2 e PSBT)
├── AGENTS.md                   # Diretrizes para desenvolvimento assistido por IA
├── src/pysubchannel/
│   ├── core/                   # Geometria SoA, estado, propriedades IAPWS-IF97, núcleo multi-escala e vareta CSR
│   ├── closures/               # Fechamentos bifásicos (Chexal-Lellouche, Bowring, Beus, EMVD, EPRI-1, W-3) e bocais/aranha
│   ├── backends/               # Protocolo de solver, PCG 2-níveis/pyamg e implementação Numba CPU (SIMPLE paralelo)
│   ├── benchmarks/             # Geometrias e casos oficiais OECD/NEA PSBT (S1–S4 e B5)
│   ├── coupling/               # Contratos para OpenMC, preCICE e FMI
│   ├── gui/                    # Interface gráfica web local (feixes, núcleo 2D + drill-down, otimização)
│   └── io/                     # Arquivo único YAML (estilo OpenMC), diagnóstico "banana", CLI e VTK 3D (.vtu)
├── tests/                      # Suíte de verificação física (monofásico, vareta, bifásico, PSBT, núcleo multi-escala, GUI)
├── validation/psbt/            # Suíte reprodutível PSBT, lançadores .bat/.sh e baselines v0.2.0 / v0.2.5 / v0.3.0
├── examples/                   # Exemplos YAML temáticos (protegidos por is_example) e scripts didáticos
└── CHANGELOG.md                # Histórico de versões e fronteiras v0.2.0 / v0.2.5 / v0.3.0
```

## Licença
Distribuído sob a licença **MIT**. Consulte o arquivo `LICENSE` para mais detalhes.
