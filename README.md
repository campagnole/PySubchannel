# PySubchannel

Código aberto e modular de análise termo-hidráulica por subcanal para reatores nucleares refrigerados a água pressurizada (PWR), desenvolvido para **pesquisa científica e ensino**.

## Destaques da Versão 0.2.5 (Fase 1 + Fase 2 Bifásico & Validação PSBT)
- **Núcleo acessível em Python/Numba:** layout *Structure of Arrays* (SoA) preparado para acoplamento *zero-copy* com futuros backends de alta performance em C++ ou Rust.
- **Solver Acoplado SIMPLE (Monofásico e Bifásico):** malha deslocada com matriz esparsa SPD de correção de pressão, garantindo conservação exata de massa e energia ($< 10^{-11}$) mesmo em escoamento bifásico com alto gradiente de potência e grades espaçadoras.
- **Modelagem Bifásica Completa:**
  - Ebulição sub-resfriada (NVG) via **Bowring (1962, HPR-10) + Levy (1967)** (padrão) ou **Saha-Zuber (1974) + Levy**.
  - Fração de vazio via **Chexal-Lellouche (1992)** (padrão), **Drift-Flux (Zuber-Findlay, 1965)** ou **HEM**.
  - Mistura turbulenta bifásica com **multiplicador de Beus (1970)** ($\Theta_M = 5{,}0$, padrão) e opção configurável **EMVD (Lahey & Moody, 1977)**.
  - Multiplicador de atrito bifásico de **Müller-Steinhagen & Heck (1986)**.
  - Transferência de calor em ebulição nucleada via **Thom (1965)**.
  - Fluxo Crítico de Calor (CHF) e margem **DNBR** via **EPRI-1 / Columbia (Reddy & Fighetti, 1983)** (faixa ampla, padrão) ou **Westinghouse W-3 (Tong, 1967) × $F_s$**.
- **Condução Radial 1D na Vareta:** pastilha de $\text{UO}_2$ (Fink 2000) + *gap* de hélio + revestimento Zircaloy-4 (MATPRO/IAEA), com temperatura efetiva de Rowlands para feedback Doppler.
- **Benchmark OECD/NEA PSBT:** casos oficiais da Fase I — Exercício 1 (Subcanais S1–S4 com dimensões exatas da Tabela 13) e Exercício 2 (Feixe 5×5 B5 com 17 grades espaçadoras).
- **Validação OECD/NEA PSBT (Linhas de Base `v0.2.0` e `v0.2.5`):** reprodução completa das Seções 3.1 a 3.6 e Exercício I-4 do artigo de Imke & Sanchez (2012) em `validation/psbt/`, com base experimental autocontida, tabela IAPWS-IF97 comprimida, scripts CLI, lançadores `.bat`/`.sh`, relatórios técnicos e 6 painéis comparativos salvos em `validation/psbt/results/v0.2.5/` (e histórico `v0.2.0/`).
- **Visualização 3D:** exportação nativa em `.vtu` (XML VTK) sem dependências externas para visualização direta no **ParaView** (incluindo `void_fraction`, `quality_flow` e `dnbr`).
- **Preparado para Multifísica:** contratos desacoplados para integração com **OpenMC** (`openmc.lib`), **OpenFOAM / OFFBEAT** (via **preCICE**) e códigos de sistema (**OpenModelica / FMI**).

## Instalação Rápida

```bash
python -m venv .venv
source .venv/bin/activate  # No Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Para usar propriedades reais **IAPWS-IF97** via CoolProp (recomendado para o benchmark PSBT):

```bash
pip install -e ".[dev,thermo]"
```

## Execução dos Testes, Exemplos e Interface Gráfica

```bash
pytest -v
python examples/run_pwr_3x3.py
python examples/validate_psbt.py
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

Consulte o relatório congelado da `v0.2.5` em [`validation/psbt/results/v0.2.5/REPORT.md`](validation/psbt/results/v0.2.5/REPORT.md) (e histórico `v0.2.0` em [`validation/psbt/results/v0.2.0/REPORT.md`](validation/psbt/results/v0.2.0/REPORT.md)), o guia em [`validation/psbt/README.md`](validation/psbt/README.md) e o histórico de versões em [`CHANGELOG.md`](CHANGELOG.md).

## Estrutura do Projeto

```text
py-subchannel/
├── docs/PHYSICS_SPEC.md        # Especificação matemática consolidada (Fase 1, Fase 2 e PSBT)
├── AGENTS.md                   # Diretrizes para desenvolvimento assistido por IA
├── src/pysubchannel/
│   ├── core/                   # Geometria SoA, estado, propriedades IAPWS-IF97 e vareta 1D
│   ├── closures/               # Fechamentos bifásicos (Chexal-Lellouche, Bowring, Beus, EMVD, EPRI-1, W-3)
│   ├── backends/               # Protocolo de solver e implementação Numba CPU (SIMPLE)
│   ├── benchmarks/             # Geometrias e casos oficiais OECD/NEA PSBT (S1–S4 e B5)
│   ├── coupling/               # Contratos para OpenMC, preCICE e FMI
│   ├── gui/                    # Interface gráfica web local (servidor HTTP + visualizações)
│   └── io/                     # Exportação 3D VTK (.vtu)
├── tests/                      # Suíte de verificação física (monofásico, vareta, bifásico, PSBT, GUI)
├── validation/psbt/            # Suíte reprodutível PSBT, lançadores .bat/.sh e baselines v0.2.0 / v0.2.5
├── examples/                   # Scripts didáticos (feixe 3x3, validação PSBT, Dakota e GUI)
└── CHANGELOG.md                # Histórico de versões e fronteiras v0.2.0 / v0.2.5
```

## Licença
Distribuído sob a licença **MIT**. Consulte o arquivo `LICENSE` para mais detalhes.
