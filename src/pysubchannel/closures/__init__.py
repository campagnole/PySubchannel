"""Pluggable thermal-hydraulic closures with auto-discovery via `ModelRegistry` (Ring 0B).

Importing `pysubchannel.closures` automatically discovers and registers every
non-underscore model module under its category subpackages:
  `friction/`, `heat_transfer/`, `two_phase/`, `mixing/`, `chf/`,
  `spacer_grids/`, `nozzles/`.
"""

from pysubchannel.closures.base import (
    CLOSURE_CATEGORIES,
    SI_UNIT_CONVENTIONS,
    ModelMetadata,
    ParameterSpec,
)
from pysubchannel.closures.registry import ModelRegistry, register_model

# Eagerly discover all built-in closure models upon importing the package
ModelRegistry.ensure_discovered()

__all__ = [
    "CLOSURE_CATEGORIES",
    "SI_UNIT_CONVENTIONS",
    "ModelMetadata",
    "ModelRegistry",
    "ParameterSpec",
    "register_model",
]
