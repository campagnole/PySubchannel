"""Reference contract for drop-in multiphysics coupling adapters (`src/pysubchannel/coupling/`).

Every coupling subpackage (`coupling/<code_name>/`) must:
  1. Register its primary adapter/coupler via `@register_coupling_adapter(...)`.
  2. Interact with PySubchannel exclusively through `CouplableThermalHydraulics`
     (`coupling/base.py`) / `SubchannelSession` (`session.py`).
  3. Keep all third-party imports (`openmc`, `precice`, `fmpy`, etc.) strictly lazy
     inside functions/methods, raising `CouplingDependencyError` when missing.
  4. Convert all external units to strict SI (`m`, `kg`, `s`, `Pa`, `K`, `W`, `J/kg`)
     at the adapter boundary and verify power conservation `< 1e-12` via `MeshMapper`.
"""

from __future__ import annotations

from typing import Protocol

from pysubchannel.coupling.base import CouplingResult


class CouplingAdapterProtocol(Protocol):
    """Minimal lifecycle protocol recommended for coupled steady/transient orchestrators."""

    def run_steady(self) -> CouplingResult: ...
