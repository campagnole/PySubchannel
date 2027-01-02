> **English version:** [README.md](README.md)

# PySubchannel

Código aberto e modular de análise termo-hidráulica por subcanal para reatores nucleares refrigerados a água pressurizada (PWR), construído em Python e Numba (`@njit`) para **pesquisa científica, otimização de projeto, acoplamento multifísico e ensino**.

> [!IMPORTANT]
> **Desenvolvimento Assistido por IA e Conferência Humana em Andamento**
>
> O PySubchannel foi desenvolvido com auxílio de ferramentas de Inteligência Artificial e estruturado para colaboração transparente entre engenheiros nucleares e agentes de IA. A **conferência humana e verificação independente estão em andamento**: revise entradas, faixas de validade das correlações e balanços de conservação antes de utilizar resultados em estudos de segurança ou publicações. **Contribuições que melhorem modelos físicos, testes, validação ou documentação são muito bem-vindas** — consulte [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Principais Capacidades (`v0.6.1`)

- **Física Plugável Sem Hardcoding (`src/pysubchannel/closures/`):** `ModelRegistry` unificado + `@register_model` + autodescoberta via `pkgutil` em **14 categorias de fechamento** (atrito monofásico, HTC monofásico e em ebulição, fração de vazio, ebulição sub-resfriada, atrito bifásico, mistura turbulenta, *void drift*, CHF/DNBR, perda de carga em grades espaçadoras, decaimento de mistura, HTC YHL e bocais/aranha RCCA). Basta adicionar um único arquivo `@njit(cache=True)` para disponibilizar um novo modelo automaticamente no solver, na validação YAML/Pydantic, no JSON Schema, na CLI e na GUI Web — sem editar nenhum outro arquivo.
- **Solver SIMPLE Acoplado Estacionário e Transiente Implícito Pré-CHF:** kernels Numba CPU em SI estrito (`float64`) com layout *Structure of Arrays* (SoA) (`backends/numba_cpu.py` e kernels isolados 2D para geometrias axialmente deformadas em `backends/numba_cpu_deformed.py`), PCG paralelo (`prange`) de 2 níveis / `pyamg` opcional, conservação exata de massa ($< 10^{-12}$) e energia ($< 10^{-11}$), condução radial 1D na vareta / tubo aquecedor PSBT, cinética pontual 0D e calor de decaimento ANSI/ANS-5.1.
- **Paralelismo Local (Memória Compartilhada) e Distribuído com OpenMPI:** threads Numba `prange` (paridade completa nos kernels 1D, 2D deformados e de condução em varetas 1D, com guarda automática contra *oversubscription* BLAS/OpenMP) e decomposição lateral 2D via `mpi4py` opcional (`pysubchannel[mpi]`, PCG 2-níveis *matrix-free* com operador grosso de Galerkin exato, exportação distribuída ParaView `.pvtu`, lançador OpenMPI/MS-MPI/SLURM/WSL, gerador de scripts HPC, pool MPI para Dakota e OpenMC híbrido MPI+OpenMP). Os logs de execução registram a linha de comando executada e o resumo de tempos (wall-clock, solver iterativo, por processo e funções de acoplamento paralelo).
- **Núcleos Multiescala e Elementos Heterogêneos:** subcanais individuais, feixes $N \times N$ e núcleos PWR completos ou 1/4 (`lumped_1ch`, `lumped_4ch`, `zoom_assemblies` bidirecional monolítico, `pin_by_pin` de núcleo completo, `assembly_types` heterogêneos, dilatação/*bowing*/bloqueios anômalos, bocais, aranha RCCA e canal de *bypass* paralelo).
- **Grades Espaçadoras Orientadas por Quantidade e Grid Analyzer Integrado:** bancos uniformes ou heterogêneos por grade (`direct`, `rehme`, `detailed_geometric`, `chun_oh_in`, `idelchik`, `cigarini_donne`, `ctf_paik`, `in_2002_vane`), presets YAML externos e analisador de grades em NumPy puro (`grid_analyzer/`) comparado contra 137 grades experimentais/CFD.
- **CLI Amigável para IA e Automação (`pysubchannel`):** CLI determinística e não interativa com saída `--json` em `list-models`, `list-presets`, `schema`, `validate` e `run --dry-run`, compilação automática de `RUN_NAME_full_input_XXXX.yaml` autocontido e resumo compacto `RUN_NAME_XXXX_summary.json`.
- **Acoplamento Multifísico e Otimização:** adaptadores modulares no Anel 3 para **OpenMC** (feixe e núcleo em arquivo único com condutividade UO₂ dependente de queima $k(T, B)$), **Serpent 2**, **preCICE v3** (OpenFOAM / OFFBEAT *out-of-process*), **FMI 2.0 Co-Simulation**, **incerteza GCI** e otimização multiobjetivo universal com **Dakota / SciPy**.
- **Interface Web Local e Exportação 3D ParaView:** interface em navegador (`pysubchannel-gui`, zero dependências Qt) e exportação binária vetorizada `.vtu` / `.vtm` / `.pvd` para ParaView.

---

## Instalação

Requer Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Extras opcionais:

```bash
# Propriedades reais IAPWS-IF97 (CoolProp) + pré-condicionador AMG (pyamg, MIT)
pip install -e ".[dev,thermo,fullcore]"

# Paralelismo distribuído com OpenMPI (requer OpenMPI ou MS-MPI no sistema)
pip install -e ".[dev,mpi]"

# Ferramentas de acoplamento multifísico (h5py, fmpy, etc.)
pip install -e ".[dev,thermo,coupling]"
```

---

## Início Rápido & Fluxo Assistido por IA

Comece a partir de um template mínimo comentado em [`examples/templates/`](examples/templates/) (consulte [`examples/INPUT_GUIDE.md`](examples/INPUT_GUIDE.md)):

```bash
# 1. Descobrir modelos físicos registrados, presets salvos e JSON Schema vivo
pysubchannel list-models --json
pysubchannel list-presets --json
pysubchannel schema --section solver --json

# 2. Inicializar um caso editável e validar antes de rodar
pysubchannel init templates/standalone_assembly -o meu_caso.yaml
pysubchannel validate meu_caso.yaml --check-build --json

# 3. Compilar a entrada resolvida sem executar o solver (--dry-run)
pysubchannel run meu_caso.yaml --dry-run --json

# 4. Executar de forma não interativa e ler o resumo compacto RUN_NAME_XXXX_summary.json
pysubchannel run meu_caso.yaml -o ./runs --json
```

Iniciar a **Interface Gráfica Web local**:

```bash
pysubchannel-gui
# ou: python -m pysubchannel.gui
```

Executar o **Spacer Grid Analyzer** ou utilitários multifísicos:

```bash
pysubchannel grid-analyzer benchmark --origin "Published Literature (Extracted)"
pysubchannel coupling status
pysubchannel db materials
```

---

## Linha de Base de Validação OECD/NEA PSBT (`v0.4.0`)

O PySubchannel incorpora a base experimental OECD/NEA NUPEC PSBT Fase I e a tabela IAPWS-IF97 comprimida em [`validation/psbt/`](validation/psbt/) para reprodução local completa sem dependências externas:

```bash
./validation/psbt/run_psbt_validation.sh all       # Linux / macOS
validation\psbt\run_psbt_validation.bat quick      # Windows (~45 s subconjunto rápido)
```

| Campanha PSBT | PySubchannel (Linha de Base `v0.4.0`, `dt = 0,2 s`) | SUBCHANFLOW 2.1 |
| :--- | :---: | :---: |
| **3.4 Transientes B7 — Série 7T** (RMSE $\alpha$) | **`0,0537`** | `0,0431` |
| **3.6 DNB Transiente 11T/12T** (RMSE $Q_{\text{crit}}$) | **`1,57%`** | `2,51%` |

Consulte o relatório de referência em [`validation/psbt/results/v0.4.0/REPORT.md`](validation/psbt/results/v0.4.0/REPORT.md) e [`validation/psbt/README_pt.md`](validation/psbt/README_pt.md).

---

## Estrutura do Repositório

O PySubchannel impõe um grafo acíclico estrito de 5 anéis (`0A → 0B → 1 → 2 → 3`), verificado automaticamente via AST em [`tests/test_architecture.py`](tests/test_architecture.py):

```text
PySubchannel/
├── AGENTS.md                   # Mapa conciso de navegação para IA/devs + regras de governança
├── CONTRIBUTING.md             # Fluxo de contribuição e gates de qualidade
├── CHANGELOG_pt.md             # Histórico de versões (v0.6.1 e roadmap)
├── docs/
│   ├── PHYSICS_SPEC.md         # Fonte única da verdade matemática (SI estrito)
│   ├── ARCHITECTURE_pt.md      # Especificação do DAG de 5 anéis
│   └── INPUT_FILE_SPEC.md      # Referência completa do arquivo YAML
├── src/pysubchannel/
│   ├── core/                   # Anel 0A/0B/2: estado/geometria SoA, FluidTable2D, bancos YAML, vareta, cinética, builders
│   ├── closures/               # Anel 0B: ModelRegistry + 7 subpacotes plugáveis de fechamentos (14 categorias)
│   ├── backends/               # Anel 1: NumbaCPUBackend (SIMPLE 1D + 2D deformado, PCG/AMG)
│   ├── session.py              # Anel 2: SubchannelSession (CouplableThermalHydraulics + checkpoints)
│   ├── performance/            # Anel 2: KPIs canônicos e margens de segurança
│   ├── config/                 # Anel 3: Presets Pydantic v2, resolvedor, compilador RUN_NAME_full_input_XXXX
│   ├── io/                     # Anel 3: Parser/schema YAML ("banana"), CLI, runner, exportação VTK/CSV
│   ├── gui/                    # Anel 3: Interface Web local (Assembly, Full Core, Coupling, Dakota, Grid Analyzer)
│   ├── coupling/               # Anel 3: CouplingRegistry + subpacotes por código (common/, openmc/, serpent/, precice/, fmi/)
│   ├── optimization/           # Anel 3: Drivers universais Dakota / SciPy
│   ├── grid_analyzer/          # Anel 3: Benchmarking experimental de grades espaçadoras
│   ├── benchmarks/             # Anel 3: Geometrias e casos oficiais OECD/NEA PSBT
│   └── data/                   # Bancos YAML embutidos, presets e CSVs experimentais de grades
├── examples/
│   ├── templates/              # Templates YAML mínimos comentados + INPUT_GUIDE.md
│   └── <tema>/                 # Exemplos temáticos prontos (bundles, full_core, transients, psbt, coupling, dakota)
├── validation/psbt/            # Suíte reprodutível OECD/NEA PSBT e relatório de referência v0.4.0
└── tests/                      # Testes unitários, conservação, DAG arquitetural, modelos plugáveis, CLI e GUI
```

---

## Como Contribuir e Estender

- **Adicionar um novo fechamento físico em 3 passos:** Leia [`src/pysubchannel/closures/README.md`](src/pysubchannel/closures/README.md), copie o `_template.py` da categoria e adicione um teste unitário.
- **Navegação e regras:** Consulte [`AGENTS.md`](AGENTS.md) e [`CONTRIBUTING.md`](CONTRIBUTING.md).
- **Verificações obrigatórias antes de qualquer PR:**
  ```bash
  python -m ruff check src tests
  python -m mypy src/pysubchannel
  python -m pytest -v
  ```

## Licença

Distribuído sob a **Licença MIT**. Consulte [LICENSE](LICENSE) para mais detalhes.
