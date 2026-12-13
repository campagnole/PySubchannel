---
name: add-coupling-adapter
description: >-
  Runbook for implementing a multiphysics coupling adapter (OpenMC, preCICE for
  OpenFOAM/OFFBEAT, or FMI for system codes) in PySubchannel without breaking
  the MIT core boundary, SI conventions, or conservative field mapping.
---

# Implementar Adaptador de Acoplamento Multifísico

Use este procedimento sempre que criar ou estender módulos em `src/pysubchannel/coupling/`.

## 1. Contrato e Isolamento
1. O adaptador deve consumir exclusivamente `CouplableThermalHydraulics` (`src/pysubchannel/coupling/base.py`) / `SubchannelSession` (`src/pysubchannel/session.py`).
2. **Proibido** alterar kernels em `backends/` ou `core/` para acomodar formatos ou bibliotecas externas.
3. Códigos GPL (**OpenFOAM**, **OFFBEAT**) devem operar apenas *out-of-process* via **preCICE** ou IPC.
4. Imports de bibliotecas externas (`openmc`, `pyprecice`, `fmpy`) devem ser *lazy*, falhando com `ImportError` claro indicando o extra opcional (`pip install -e ".[coupling]"`).

## 2. Fronteira de Unidades e Conservação Espacial
1. Converta todas as grandezas externas para SI (`W/m`, `kg/s`, `J/kg`, `Pa`, `K`, `kg/m^3`) imediatamente ao receber dados e converta de volta apenas na saída do adaptador.
2. Qualquer mapeamento de potência entre malhas (`MeshMapper`) deve garantir conservação integral da potência térmica total com erro relativo `< 1e-12`.
3. Se houver sub-relaxação de acoplamento (Picard / Robbins-Monro / Aitken), encapsule-a no adaptador com critério de convergência explícito e logável.

## 3. Testes Determinísticos sem Binários Externos
Adicione testes em `tests/` usando *mocks* ou *fakes* leves para o código externo validando:
1. Conservação de potência e vazão na fronteira (`< 1e-12`).
2. Convergência de ao menos 2 iterações de acoplamento com *warm-start* da `SubchannelSession`.
3. Comportamento limpo quando a dependência opcional não está instalada.

## 4. Gates Finais
```bash
ruff check src tests
mypy src/pysubchannel
pytest -v
```
