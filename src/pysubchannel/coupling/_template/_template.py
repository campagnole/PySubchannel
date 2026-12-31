"""Drop-in template for adding a new multiphysics coupling adapter to PySubchannel.

Steps:
  1. Copy `_template/` to `src/pysubchannel/coupling/<your_code>/`.
  2. Rename `_template.py` to `adapter.py`, add `__init__.py` importing the adapter class,
     and update the `@register_coupling_adapter(...)` metadata below.
  3. Add deterministic mock tests in `tests/test_coupling_<your_code>.py`.
"""

from __future__ import annotations

from typing import Any

from pysubchannel.coupling.base import (
    CouplableThermalHydraulics,
    CouplingDependencyError,
    CouplingResult,
)
from pysubchannel.coupling.common.mesh_mapper import MeshMapper
from pysubchannel.coupling.common.relaxation import FieldRelaxer, RelaxationConfig
from pysubchannel.coupling.registry import register_coupling_adapter


@register_coupling_adapter(
    name="my_external_code",
    display_name="My External Code (Template)",
    domain="neutronics",
    description="Template multiphysics coupling adapter (replace before enabling).",
    package="pysubchannel.coupling.my_external_code",
    optional_dependencies=("my_external_pkg",),
    out_of_process=True,
    ui_enabled_by_default=False,
    reference="Author (Year)",
)
class MyExternalCodeCoupler:
    """Example coupler consuming `CouplableThermalHydraulics` in strict SI units."""

    def __init__(
        self,
        session: CouplableThermalHydraulics,
        *,
        relaxation: RelaxationConfig | None = None,
        mapper: MeshMapper | None = None,
    ) -> None:
        self.session = session
        self.relaxer = FieldRelaxer(relaxation or RelaxationConfig())
        self.mapper = mapper

    def _import_dependency(self) -> Any:
        try:
            import my_external_pkg  # type: ignore[import-not-found]
        except ImportError as exc:
            raise CouplingDependencyError(
                "Optional dependency 'my_external_pkg' is required. "
                "Install it or use a deterministic surrogate driver."
            ) from exc
        return my_external_pkg

    def run_steady(self) -> CouplingResult:
        metrics = self.session.solve()
        return CouplingResult(
            converged=bool(metrics.get("converged", True)),
            iterations=1,
            final_residual=0.0,
            metrics=metrics,
        )
