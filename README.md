# PySubchannel

Código aberto e modular de análise termohidráulica por subcanal para reatores nucleares refrigerados a água pressurizada (PWR), desenvolvido para **pesquisa científica e ensino**.

## Destaques da Versão 0.2.0 (Fase 1 + Fase 2 Bifásico & PSBT)
- **Núcleo acessível em Python/Numba:** layout *Structure of Arrays* (SoA) preparado para acoplamento *zero-copy* com futuros backends de alta performance em C++ ou Rust.
- **Solver Acoplado SIMPLE (Monofásico e Bifásico):** malha deslocada com matriz esparsa SPD de correção de pressão, garantindo conservação exata de massa e energia ($< 10^{-11}$) mesmo em escoamento bifásico com alto gradiente de potência e grades espaçadoras.
- **Modelagem Bifásica Completa:**
  - Ebulição sub-resfriada (NVG) via **Saha-Zuber (1974) + Levy (1967)**.
  - Fração de vazio via **Drift-Flux (Zuber-Findlay, 1965)** ou **HEM**.
  - Multiplicador de atrito bifásico de **Müller-Steinhagen & Heck (1986)**.
  - Transferência de calor em ebulição nucleada via **Thom (1965)**.
  - Fluxo Crítico de Calor (CHF) e margem **DNBR** via **Westinghouse W-3 (Tong, 1967)**.
- **Condução Radial 1D na Vareta:** pastilha de $\text{UO}_2$ (Fink 2000) + *gap* de hélio + revestimento Zircaloy-4 (MATPRO/IAEA), com temperatura efetiva de Rowlands para feedback Doppler.
- **Benchmark OECD/NEA PSBT:** casos oficiais da Fase I — Exercício 1 (Subcanal S1) e Exercício 2 (Feixe 5×5 B5 com 17 grades espaçadoras).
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

## Estrutura do Projeto

```text
py-subchannel/
├── docs/PHYSICS_SPEC.md        # Especificação matemática consolidada (Fase 1, Fase 2 e PSBT)
├── AGENTS.md                   # Diretrizes para desenvolvimento assistido por IA
├── src/pysubchannel/
│   ├── core/                   # Geometria SoA, estado, propriedades IAPWS-IF97 e vareta 1D
│   ├── closures/               # Relações de fechamento bifásicas (Drift-Flux, MSH, Thom, W-3)
│   ├── backends/               # Protocolo de solver e implementação Numba CPU (SIMPLE)
│   ├── benchmarks/             # Geometrias e casos oficiais OECD/NEA PSBT (S1 e B5)
│   ├── coupling/               # Contratos para OpenMC, preCICE e FMI
│   ├── gui/                    # Interface gráfica web local (servidor HTTP + visualizações)
│   └── io/                     # Exportação 3D VTK (.vtu)
├── tests/                      # Suíte de verificação física (monofásico, vareta, bifásico, PSBT, GUI)
└── examples/                   # Scripts didáticos (feixe 3x3, validação PSBT e GUI)
```

## Licença
Distribuído sob a licença **MIT**. Consulte o arquivo `LICENSE` para mais detalhes.
