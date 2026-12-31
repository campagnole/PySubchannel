> **English version:** [README.md](README.md)

# Suíte de Validação Test Case 2B — VERA Problem 6 (17×17 PWR HFP)

Esta pasta implementa o **segundo benchmark oficial de validação** do **PySubchannel**, focado no elemento combustível comercial Westinghouse 17×17 **CASL VERA Core Physics Benchmark Progression Problem 6** (e pré-verificação isotérmica **VERA Problem 3A**) acoplado ao **OpenMC**.

Os dados de referência publicados (MC21/CTF, MC21/COBRA-IE, OpenMC/COBRA-EN, RMC/CTF, MPACT/CTF, NECP-X/SUBSC, MCNP6, nTRACER, McCARD, VERA/KENO-V da Fig. 4, convergência da Fig. 6 e curvas digitalizadas de temperatura axial do combustível da Fig. 9 de Yuan et al., 2026) estão embutidos localmente em `data/vera_p6_reference_dataset.json`.

---

## Estrutura

```text
validation/vera_p6/
├── README.md                              # Este guia
├── run_vera_p6_validation.bat             # Executor Windows (standalone/surrogate/docker/from-dir)
├── run_vera_p6_validation.sh              # Executor Linux/macOS equivalente
├── data/
│   └── vera_p6_reference_dataset.json     # Base completa de referência (Tabelas + Figs. 4, 6, 7, 8 e 9)
├── scripts/
│   └── validate_vera_p6.py                # Pós-processamento, tabelas CSV, figuras PNG 300 DPI e REPORT.md
└── results/
    └── local_run/                         # Saídas locais (ignorado pelo Git)
```

O arquivo de entrada declarativo e o driver acoplado serial OpenMC ↔ PySubchannel vivem em:
- [`examples/multiphysics_coupling/test_case_2b_vera_p6_openmc.yaml`](../../examples/multiphysics_coupling/test_case_2b_vera_p6_openmc.yaml)
- [`examples/multiphysics_coupling/run_test_case_2b_vera_p6_openmc.py`](../../examples/multiphysics_coupling/run_test_case_2b_vera_p6_openmc.py)

---

## Pré-requisitos

```bash
# Dependências opcionais para gráficos matplotlib/pandas (não obrigatórias no núcleo):
pip install -e ".[thermo,validation]"
```

Para executar o transporte Monte Carlo real (modos `docker` ou `native`):
- **Docker**: imagem `openmc/openmc:latest` e biblioteca nuclear ENDF/B-VIII.0 (`cross_sections.xml`).
- **Nativo**: `openmc` instalado no `PATH` e variável `OPENMC_CROSS_SECTIONS` configurada.

---

## Critérios de Aceitação (Phase 2 / Test Case 2B Exit Gate)

| Variável | Referência Principal | Tolerância |
| :--- | :--- | :--- |
| $k_{\text{eff}}$ global | MC21/CTF & MC21/COBRA-IE (`1.16424 ± 2.6e-5`) | `± 5.0 pcm` |
| Potência radial 2D (9×9, 72 pinos ativos) | MC21/CTF (Fig. 7) | `± 0.25%` |
| Potência radial VERA 3A isotérmico (9×9) | VERA/KENO-V (Fig. 4) | `± 0.25%` |
| Potência axial normalizada (49 níveis) | Dips nas 7 grades (Pins 50 e 81) | Resolver dips; RMS `≤ 0.50%` |
| Temperatura de saída do refrigerante (9×9) | MC21/CTF (Fig. 8, `321.9–328.5 °C`) | `± 1.0 °C` |
| Temperatura axial do combustível (Pins 11, 41, 71) | MC21/CTF (Fig. 9 digitalizada, nível 25) | `[-6.8, +4.0] K` |
| Convergência Picard (`lambda = 0.5`) | 3 níveis + *High-Particle Plateau Fallback* | Sem oscilação |

---

## Como Executar

### Windows (`run_vera_p6_validation.bat`)

```bat
:: Validação rápida em modo surrogate + Gate 3 standalone + VERA 3A (~10 s)
validation\vera_p6\run_vera_p6_validation.bat surrogate

:: Apenas Gate 3 standalone (PySubchannel 17×17×49 com potência MC21/CTF)
validation\vera_p6\run_vera_p6_validation.bat standalone

:: Smoke test real OpenMC via Docker (5k partículas × 40 batches × 3 iters)
validation\vera_p6\run_vera_p6_validation.bat docker-smoke

:: Validar um diretório já executado (ex.: test_case_2b_coupled_run)
validation\vera_p6\run_vera_p6_validation.bat from-dir test_case_2b_coupled_run
```

### Linux / macOS ou Python direto

```bash
./validation/vera_p6/run_vera_p6_validation.sh surrogate

# ou diretamente:
python validation/vera_p6/scripts/validate_vera_p6.py --mode surrogate --outdir validation/vera_p6/results/local_run/surrogate

# Execução completa Docker com estatística de produção:
python examples/multiphysics_coupling/run_test_case_2b_vera_p6_openmc.py \
  --openmc-backend docker \
  --nuclear-data /caminho/cross_sections.xml \
  --quarter-symmetry \
  --particles 2000000 --batches 500 --inactive 200 \
  --run-dir ./test_case_2b_coupled_run
python validation/vera_p6/scripts/validate_vera_p6.py \
  --run-dir ./test_case_2b_coupled_run \
  --outdir validation/vera_p6/results/local_run/docker_full
```

---

## Saídas Geradas

- `table01_keff_benchmark_comparison.csv` … `table09_standalone_th_gate3_outlet_temp.csv`
- `validation_metrics.json` (métricas e diagnósticos automáticos da Seção 6)
- `REPORT.md` (relatório consolidado do Phase 2 Exit Gate)
- `figures/fig01_picard_convergence.png` … `figures/fig07_vera3a_isothermal_pin_power.png` (300 DPI)
