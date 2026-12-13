# Diretrizes Locais — Backends Numéricos (`src/pysubchannel/backends/`)

- **Fronteira de Imports (Anel 1):** importe apenas de `pysubchannel.core.{geometry,state,properties,fuel}` e `pysubchannel.closures.*`. Nunca importe de `core.builders`, `session`, `coupling`, `optimization`, `performance`, `gui`, `io` ou `benchmarks`.
- **Contratos SoA & Numba:** todo kernel numérico deve usar `@njit(cache=True)`, receber apenas escalares e arrays contíguos (`float64`, `int32`, `int8`) e evitar alocações Python dentro das iterações externas do esquema SIMPLE.
- **Unidades e Conservação:** todas as grandezas são estritamente SI (`float64`). Qualquer modificação no solver linear, mistura lateral ou acoplamento pressão-velocidade deve preservar erro global de massa `< 1e-12`, energia `< 1e-11` e simetria `< 1e-12`.
- **Escalabilidade Multi-Escala:** novas rotinas de matriz esparsa (`P'`) devem evitar montagens densas e fallbacks que explodam em RAM acima de `10^5` incógnitas (preparação para núcleo completo).
