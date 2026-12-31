"""Feature flags governing optional/hidden GUI and physics modules (Ring 3).

Keeps backend modules intact while isolating non-OpenMC/Serpent coupling UIs
(preCICE, FMI, four-way) and experimental non-water single-phase CoolProp
coolants behind clean, auditable flags.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

_TRUTHY = frozenset({"1", "true", "yes", "on", "y"})


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in _TRUTHY


@dataclass(frozen=True)
class FeatureFlags:
    """Runtime feature flags for PySubchannel configuration and Web GUI."""

    # Hide preCICE (OpenFOAM/OFFBEAT), FMI, and four-way coupling tabs in GUI by default
    enable_extended_coupling: bool = False
    # Hide experimental single-phase CoolProp coolants (Helium, CO2, N2, Air, Ammonia) by default
    enable_experimental_coolants: bool = False

    @classmethod
    def from_env(cls) -> FeatureFlags:
        return cls(
            enable_extended_coupling=_env_flag("PYSUBCHANNEL_ENABLE_EXTENDED_COUPLING", False),
            enable_experimental_coolants=_env_flag("PYSUBCHANNEL_ENABLE_EXPERIMENTAL_COOLANTS", False),
        )

    def to_dict(self) -> dict[str, bool]:
        return {
            "enable_extended_coupling": bool(self.enable_extended_coupling),
            "enable_experimental_coolants": bool(self.enable_experimental_coolants),
        }


def get_feature_flags() -> FeatureFlags:
    """Return active feature flags evaluated from the current process environment."""
    return FeatureFlags.from_env()
