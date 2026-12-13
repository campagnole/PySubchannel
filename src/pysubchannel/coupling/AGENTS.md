# Diretrizes Locais — Acoplamento Multifísico (`src/pysubchannel/coupling/`)

- **Contrato Único:** todos os adaptadores (OpenMC, preCICE/OpenFOAM/OFFBEAT, FMI/sistema) interagem exclusivamente através de `CouplableThermalHydraulics` (`coupling/base.py`) / `SubchannelSession` (`session.py`). Nunca modifique kernels em `backends/` ou `core/` para acomodar especificidades de um código externo.
- **Isolamento de Licença MIT:** códigos GPL (OpenFOAM, OFFBEAT) só podem ser acoplados *out-of-process* via **preCICE** ou protocolo IPC explícito.
- **Dependências Opcionais:** imports de `openmc`, `pyprecice`, `fmpy` etc. devem ser *lazy* ou protegidos com mensagem clara de instalação (`pip install -e ".[coupling]"`), permitindo que toda a suíte de testes rode na CI usando mocks determinísticos.
- **Unidades e Conservação na Borda:** converta unidades externas (ex.: `eV`, `cm`, `bar`, `°C`) para SI exclusivamente na fronteira do adaptador. Todo mapeamento espacial de potência (`MeshMapper`) deve ser testado com erro de conservação `< 1e-12`.
