---
name: dakota-study
description: >-
  Runbook for building or running performance evaluators and Dakota optimization
  or UQ drivers in PySubchannel with fast .npz FluidTable2D caching, warm-start,
  batch evaluation, and safe FAIL handling.
---

# Módulo de Desempenho e Drivers de Otimização com Dakota

Use este procedimento ao implementar ou estender métricas de desempenho (`performance/`) e drivers Dakota (`optimization/`).

## 1. Separação de Camadas
1. **KPIs de Engenharia (`src/pysubchannel/performance/`, Anel 2):** funções puras sobre `(SubchannelGeometry, SubchannelState, FuelRodState | None, metrics)` retornando escalares finitos no SI (`min_dnbr`, `max_t_fuel_centerline`, `max_t_clad_outer`, `delta_p_core`, `pumping_power_w`, `f_delta_h`, `f_q`, `converged`).
2. **Driver Dakota (`src/pysubchannel/optimization/`, Anel 3):** parsing de `params.in`, escrita de `results.out` e orquestração de campanhas paramétricas/otimização/UQ.

## 2. Requisitos de Desempenho para Milhares de Avaliações
1. **Cache Binário da Tabela Termodinâmica:** carregue `FluidTable2D` via `FluidTable2D.load_npz(...)` ou `build_or_load_iapws_table(...)` (evitando ~2–4 s de reconstrução no CoolProp por avaliação).
2. **Cache Numba:** assegure que todos os kernels invocados possuem `@njit(cache=True)`.
3. **Modo Batch / Persistente:** prefira processar múltiplos pontos de projeto no mesmo processo Python reutilizando `FluidTable2D` e aproveitando *warm-start* da `SubchannelSession` quando a topologia não mudar.

## 3. Robustez de Otimização (`FAIL`)
1. Se uma combinação de variáveis candidatas gerar geometria inválida (`s_g <= 0`, `A_i <= 0`) ou falha de convergência (`res_pressure` / `res_enthalpy` acima da tolerância ou `NaN`), **nunca** encerre com traceback não tratado silencioso: registre o motivo e grave exatamente `FAIL` no arquivo `results.out` conforme a especificação do Dakota.

## 4. Gates Finais
```bash
ruff check src tests
mypy src/pysubchannel
pytest -v
```
