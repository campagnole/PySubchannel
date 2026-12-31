> **English version:** [README.md](README.md)

# Suíte de Validação OECD/NEA NUPEC PSBT — PySubchannel

Esta pasta incorpora ao repositório a campanha completa de validação do **PySubchannel** baseada nos testes **OECD/NEA NUPEC PWR Sub-channel and Bundle Tests (PSBT)** (Volumes I, II e III), reproduzindo o roteiro metodológico de **Imke & Sanchez (2012)** (*Validation of the Subchannel Code SUBCHANFLOW Using the NUPEC PWR Tests (PSBT)*, STNI 2012, Art. ID 465059).

Os dados experimentais, as curvas de referência do SUBCHANFLOW e a tabela termodinâmica IAPWS-IF97 comprimida estão armazenados localmente para que **qualquer usuário ou atualização futura do código possa reexecutar exatamente a mesma validação** de forma reprodutível, sem necessidade de reprocessar PDFs nem de instalar o `CoolProp`.

---

## Estrutura da Suíte

```text
validation/psbt/
├── README_pt.md                           # Este guia
├── run_psbt_validation.bat                # Executor legível para Windows (duplo clique ou terminal)
├── run_psbt_validation.sh                 # Executor equivalente para Linux / macOS
├── data/
│   ├── psbt_reference_dataset.json        # Base completa PSBT (Vols. I–III) + SUBCHANFLOW
│   └── iapws_psbt_full.npz                # Tabela IAPWS-IF97 (4,5–17,5 MPa; 0,30–2,90 MJ/kg) comprimida
├── scripts/
│   ├── run_validation.py                  # Executor CLI das Seções 3.1 a 3.6 + comparativo automático
│   └── plot_validation.py                 # Gerador de gráficos comparativos (SVG puro + PNG opcional)
└── results/
    └── v0.4.0/                            # Linha de base oficial congelada (estacionário + transientes)
        ├── REPORT.md                      # Relatório completo v0.4.0 (estacionário e 7T/11T/12T vs. SCF)
        ├── summary.json                   # KPIs resumidos (usados no comparativo de regressão)
        ├── validation_results.json        # Resultados detalhados caso a caso (~1.300 simulações)
        └── figures/                       # Painéis comparativos (PNG alta resolução + SVG vetorial)
```

---

## Como Executar Localmente

### Windows (Batch legível)

Na raiz do repositório ou dando duplo clique em `validation\psbt\run_psbt_validation.bat`:

```bat
:: Campanha completa (Seções 3.1 a 3.6 + gráficos + comparativo vs. v0.4.0)
validation\psbt\run_psbt_validation.bat

:: Execução rápida (Seções 3.1, 3.3, 3.4 e 3.6) — ~45 s
validation\psbt\run_psbt_validation.bat quick

:: Apenas seções selecionadas (ex.: subcanais S1–S4 e feixe B5)
validation\psbt\run_psbt_validation.bat 3.1,3.3

:: Regenerar apenas os gráficos SVG/PNG
validation\psbt\run_psbt_validation.bat plots-only
```

### Linux / macOS ou Python direto

```bash
./validation/psbt/run_psbt_validation.sh all
# ou diretamente via CLI Python:
python validation/psbt/scripts/run_validation.py --sections all --beta 0.06
```

Opções CLI úteis em `scripts/run_validation.py`:
- `--sections all|quick|3.1,3.3`: seleciona quais seções executar.
- `--beta 0.06`: define o coeficiente de mistura turbulenta $\beta$ para as Seções 3.3–3.6.
- `--void-model <nome>`: qualquer modelo registrado na categoria `void_fraction` do `ModelRegistry` (padrão: `chexal_lellouche`).
- `--subcooled-model <nome>`: qualquer modelo registrado em `subcooled_boiling` (padrão: `bowring`).
- `--two-phase-mixing <nome>` e `--beus-theta-m 5.0`: multiplicador bifásico de mistura (padrão: `beus`, $\Theta_M = 5{,}0$).
- `--void-drift <nome>` e `--void-drift-km 1.4`: modelo de *void drift* (padrão: `none`).
- `--chf-model <nome>`: correlação de CHF para DNB nas Seções 3.5–3.6 (padrão: `epri`).
- `--workers 4`: controla o paralelismo na Seção 3.5 (DNB estacionário, 432 casos).
- `--no-png`: gera apenas gráficos vetoriais `.svg`.
- `--rebuild-fluid-table`: reconstrói a tabela IAPWS-IF97 via `CoolProp` (se instalado).
- `--compare-baseline <summary.json>`: compara automaticamente todas as métricas com a linha de base de referência (padrão: `results/v0.4.0/summary.json`).

---

## Política de Versionamento e Linha de Base (`v0.4.0`)

- A pasta **`results/v0.4.0/`** define a linha de base oficial congelada (estacionário e transientes dinâmicos).
- Execuções locais gravam em `results/local_run/` (ignorado pelo Git) por padrão.
- Qualquer futuro aprimoramento físico ou numérico que altere resultados padrão deve avançar a versão em `pyproject.toml` e `src/pysubchannel/__init__.py` e registrar a comparação frente a `results/v0.4.0/summary.json`.

Consulte o relatório completo de referência em **[results/v0.4.0/REPORT.md](results/v0.4.0/REPORT.md)**.
