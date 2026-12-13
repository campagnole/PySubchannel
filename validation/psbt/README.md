# Suíte de Validação OECD/NEA NUPEC PSBT — PySubchannel

Esta pasta incorpora ao repositório a campanha completa de validação do **PySubchannel** baseada nos testes **OECD/NEA NUPEC PWR Sub-channel and Bundle Tests (PSBT)** (Volumes I, II e III), reproduzindo o roteiro metodológico de **Imke & Sanchez (2012)** (*Validation of the Subchannel Code SUBCHANFLOW Using the NUPEC PWR Tests (PSBT)*, STNI 2012, Art. ID 465059).

Os dados experimentais, as curvas de referência do SUBCHANFLOW e a tabela termodinâmica IAPWS-IF97 comprimida estão armazenados localmente para que **qualquer usuário ou atualização futura do código possa reexecutar exatamente a mesma validação** de forma reprodutível, sem necessidade de reprocessar PDFs nem de instalar o `CoolProp`.

---

## Estrutura da Suíte

```text
validation/psbt/
├── README.md                              # Este guia
├── run_psbt_validation.bat                # Executor legível para Windows (duplo clique ou terminal)
├── run_psbt_validation.sh                 # Executor equivalente para Linux / macOS
├── data/
│   ├── psbt_reference_dataset.json        # Base completa PSBT (Vols. I–III) + SUBCHANFLOW (447 KB)
│   └── iapws_psbt_full.npz                # Tabela IAPWS-IF97 (4,5–17,5 MPa; 0,30–2,90 MJ/kg) comprimida (286 KB)
├── scripts/
│   ├── run_validation.py                  # Executor CLI das Seções 3.1 a 3.6 + comparativo automático
│   └── plot_validation.py                 # Gerador de gráficos comparativos (SVG puro + PNG opcional)
└── results/
    ├── v0.2.0/                            # Linha de base histórica congelada da versão 0.2.0
    └── v0.2.5/                            # Linha de base oficial CONGELADA da versão 0.2.5
        ├── REPORT.md                      # Relatório completo da v0.2.5 (com comparativo vs. v0.2.0 e SCF)
        ├── summary.json                   # KPIs resumidos da v0.2.5 (usados no comparativo de regressão)
        ├── validation_results.json        # Resultados detalhados caso a caso (~1.300 simulações)
        └── figures/                       # 6 painéis comparativos (PNG alta resolução + SVG vetorial)
```

---

## Como Executar Localmente

### Windows (Batch legível)

Na raiz do repositório ou dando duplo clique em `validation\psbt\run_psbt_validation.bat`:

```bat
:: Campanha completa (Seções 3.1 a 3.6 + 6 gráficos + comparativo vs. v0.2.0) — ~6 a 10 min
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
- `--void-model chexal_lellouche|drift_flux|hem`: modelo de fração de vazio (padrão: `chexal_lellouche`).
- `--subcooled-model bowring|saha_zuber`: modelo de ebulição sub-resfriada (padrão: `bowring`).
- `--two-phase-mixing beus|none` e `--beus-theta-m 5.0`: multiplicador bifásico de mistura (padrão: `beus`, $\Theta_M = 5{,}0$).
- `--void-drift none|lahey_moody` e `--void-drift-km 1.4`: ativa EMVD de Lahey & Moody (1977) (padrão: `none` [EM puro]).
- `--chf-model epri|w3`: correlação de CHF para DNB nas Seções 3.5–3.6 (padrão: `epri`).
- `--workers 4`: controla o paralelismo na Seção 3.5 (DNB estacionário, 432 casos).
- `--no-png`: gera apenas gráficos vetoriais `.svg` (zero dependência de navegador headless).
- `--rebuild-fluid-table`: reconstrói a tabela IAPWS-IF97 via `CoolProp` (se instalado).
- `--compare-baseline <summary.json>`: compara automaticamente todas as métricas com uma versão anterior (padrão: `results/v0.2.5/summary.json`).

---

## Política de Versionamento e Linhas de Base Congeladas (`v0.2.0` e `v0.2.5`)

- As pastas **`results/v0.2.0/`** e **`results/v0.2.5/`** definem as **fronteiras oficiais congeladas** das versões `0.2.0` e `0.2.5`.
- Se o script for executado na versão atual já congelada (`0.2.5`), os arquivos são salvos em `results/local_run/` (ignorado pelo Git) para proteger a linha de base oficial (use `--overwrite-baseline` apenas se desejar sobrescrevê-la intencionalmente).
- **Qualquer aprimoramento futuro** (ex.: solver transiente da Onda 4) **deve avançar a versão** em `pyproject.toml` e `src/pysubchannel/__init__.py` (ex.: `0.3.0`) e executar `run_psbt_validation.bat` para gerar e arquivar `results/v0.3.0/` junto com a tabela de ganho sobre `v0.2.5`.

Consulte o relatório completo da versão atual em **[results/v0.2.5/REPORT.md](results/v0.2.5/REPORT.md)** (e o histórico anterior em **[results/v0.2.0/REPORT.md](results/v0.2.0/REPORT.md)**).
