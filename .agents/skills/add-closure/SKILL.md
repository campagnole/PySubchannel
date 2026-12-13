---
name: add-closure
description: >-
  Runbook for adding or updating a thermohydraulic closure, spacer-grid model,
  or local heat-transfer correlation in PySubchannel while preserving SI units,
  PHYSICS_SPEC.md alignment, SoA/@njit purity, and conservation invariants.
---

# Adicionar ou Atualizar Correlação Física / Modelo de Grade

Siga estritamente esta sequência antes de declarar a tarefa concluída:

## 1. Especificação Física Primeiro (`docs/PHYSICS_SPEC.md`)
1. Documente a equação completa, o domínio de validade, a referência bibliográfica e as unidades SI exatas em `docs/PHYSICS_SPEC.md`.
2. Se o modelo introduzir parâmetros geométricos/operacionais (ex.: grades espaçadoras), defina primeiro os arrays SoA pré-compilados em `SubchannelGeometry` ou os parâmetros escalares em `SolverConfig` — **nunca** passe objetos ou dicionários para kernels `@njit`.

## 2. Implementação Pura em SI (`closures/` ou `core/`)
1. Escreva a correlação como função pura decorada com `@njit(cache=True)` em `src/pysubchannel/closures/` (ou `src/pysubchannel/core/fuel.py` se for física da vareta).
2. Use exclusivamente `float64` no SI (`m`, `kg`, `s`, `K`, `Pa`, `W`, `J`). Se uma correlação clássica da literatura usar unidades imperiais (como Westinghouse W-3), faça a conversão de entrada/saída encapsulada dentro da função mantendo assinatura externa 100% SI.
3. Garanta comportamento suave nos limites (evite divisões por zero com `max(..., 1e-12)` e garanta redução exata ao caso base/monofásico quando aplicável).

## 3. Verificação Obrigatória (`tests/`)
Crie ou atualize testes `pytest` cobrindo:
1. **Caso analítico / dimensional:** valores de referência exatos e monotonicidade física.
2. **Caso limite:** redução exata ao modelo base (ex.: `K_grid = 0` ou `x <= 0`).
3. **Conservação e simetria:** massa `< 1e-12`, energia `< 1e-11`, simetria 2×2 `< 1e-12`.
4. **Regressão PSBT:** verifique que `tests/test_psbt_benchmark.py` e `tests/test_architecture.py` permanecem 100% verdes.

## 4. Gates Finais
Execute na raiz do repositório:
```bash
ruff check src tests
mypy src/pysubchannel
pytest -v
```
