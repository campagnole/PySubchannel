# Diretrizes de Desenvolvimento — PySubchannel

1. **Fluxo Obrigatório (Spec → Contrato → Teste → Código):**
   - Toda equação ou modelo físico novo (Fase 1, Fase 2, grades espaçadoras, núcleo completo, transiente e benchmarks) deve ser especificado primeiro em `docs/PHYSICS_SPEC.md`, usando exclusivamente unidades SI (`float64`).
   - Toda nova camada ou interface deve respeitar o DAG de anéis definido em `docs/ARCHITECTURE.md` (validado automaticamente por `tests/test_architecture.py`).
2. **Separação SoA vs. API:**
   - Objetos amigáveis (`PWRAssembly`, `FuelRodSpec`, `SpacerGridSpec`, `PSBTBundleCase`, `SubchannelSession`) vivem na camada de configuração/orquestração (Anel 2+).
   - Kernels em `src/pysubchannel/backends/`, `src/pysubchannel/closures/`, `src/pysubchannel/core/fuel.py` e `src/pysubchannel/core/properties.py` só podem receber escalares e arrays NumPy contíguos (`float64`, `int32`, `int8`) e devem usar `@njit(cache=True)`. É proibido passar dicionários, listas Python ou instâncias de classe para funções `@njit`.
3. **Sem Dependências Pesadas no Núcleo:**
   - Propriedades da água dentro de loops numéricos usam exclusivamente `FluidTable2D` (com cache binário `.npz` via `save_npz`/`load_npz` para partidas rápidas no Dakota). Nunca chamar `CoolProp` ou `iapws` dentro de iterações.
4. **Licenciamento MIT e Acoplamento Multifísico:**
   - O núcleo é MIT. Adaptadores externos (OpenMC, OpenFOAM, OFFBEAT, FMI/sistema, Dakota) consomem `CouplableThermalHydraulics` / `SubchannelSession` sem alterar o núcleo.
   - Códigos GPL (OpenFOAM/OFFBEAT) só podem ser acoplados via processos independentes (**preCICE**) em `src/pysubchannel/coupling/`.
5. **Verificação Obrigatória (Gates):**
   - Antes de concluir qualquer alteração, execute e mantenha verdes: `ruff check src tests`, `mypy src/pysubchannel` e `pytest -v`.
   - Toda nova função física deve incluir testes `pytest` validando análise dimensional/caso analítico 1D, conservação exata de massa (`< 1e-12`) e energia (`< 1e-11`), simetria 2×2 e regressão nos benchmarks OECD/NEA PSBT.
