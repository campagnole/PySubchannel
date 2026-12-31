"""Relaxation schemes for multiphysics coupling (Picard, Robbins-Monro, Aitken)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

VALID_RELAXATION_SCHEMES = frozenset({"picard", "robbins_monro", "aitken"})


@dataclass(frozen=True)
class RelaxationConfig:
    """Configuration for under-relaxation or dynamic acceleration between coupled codes."""

    scheme: str = "picard"
    omega: float = 0.5
    omega_min: float = 0.05
    omega_max: float = 1.0
    robbins_monro_offset: float = 1.0

    def __post_init__(self) -> None:
        sc = self.scheme.strip().lower()
        if sc not in VALID_RELAXATION_SCHEMES:
            raise ValueError(
                f"Invalid relaxation scheme: '{self.scheme}'. "
                f"Use one of {sorted(VALID_RELAXATION_SCHEMES)}."
            )
        if not (math.isfinite(self.omega) and 0.0 < self.omega <= 1.0):
            raise ValueError(f"omega must be in (0, 1], got {self.omega}.")
        if not (math.isfinite(self.omega_min) and 0.0 < self.omega_min <= 1.0):
            raise ValueError(f"omega_min must be in (0, 1], got {self.omega_min}.")
        if not (math.isfinite(self.omega_max) and self.omega_min <= self.omega_max <= 1.0):
            raise ValueError(
                f"omega_max must be in [omega_min, 1], got {self.omega_max}."
            )
        if not (math.isfinite(self.robbins_monro_offset) and self.robbins_monro_offset > 0.0):
            raise ValueError(
                f"robbins_monro_offset must be > 0, got {self.robbins_monro_offset}."
            )


class FieldRelaxer:
    """Apply Picard, Robbins-Monro, or Aitken Delta^2 under-relaxation to NumPy arrays."""

    def __init__(self, config: RelaxationConfig | None = None) -> None:
        self.config = config if config is not None else RelaxationConfig()
        self._iter: int = 0
        self._prev_residual: NDArray[np.float64] | None = None
        self._prev_omega: float = float(self.config.omega)

    def reset(self) -> None:
        """Reset internal state (e.g., at the start of a new time window)."""
        self._iter = 0
        self._prev_residual = None
        self._prev_omega = float(self.config.omega)

    def update(
        self,
        x_old: NDArray[np.float64],
        x_raw: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], float, float]:
        """Compute `(x_relaxed, omega_used, rel_l2_residual)` for the current field."""
        old_arr = np.asarray(x_old, dtype=np.float64)
        raw_arr = np.asarray(x_raw, dtype=np.float64)
        if old_arr.shape != raw_arr.shape:
            raise ValueError(
                f"Incompatible shapes in FieldRelaxer: x_old={old_arr.shape}, x_raw={raw_arr.shape}."
            )
        self._iter += 1
        r_vec = (raw_arr - old_arr).ravel()
        denom_rel = max(float(np.linalg.norm(raw_arr.ravel())), float(np.linalg.norm(old_arr.ravel())), 1.0e-30)
        rel_res = float(np.linalg.norm(r_vec)) / denom_rel

        sc = self.config.scheme.strip().lower()
        if sc == "picard":
            omega = float(self.config.omega)
        elif sc == "robbins_monro":
            omega_raw = 1.0 / (float(self._iter - 1) + float(self.config.robbins_monro_offset))
            omega = float(np.clip(omega_raw, self.config.omega_min, self.config.omega_max))
        else:
            # Dynamic Aitken Delta^2
            if self._prev_residual is None or self._prev_residual.shape != r_vec.shape:
                omega = float(self.config.omega)
            else:
                dr = r_vec - self._prev_residual
                dr_norm2 = float(np.dot(dr, dr))
                if dr_norm2 <= 1.0e-30 or not math.isfinite(dr_norm2):
                    omega = float(self.config.omega)
                else:
                    omega_aitken = -self._prev_omega * float(np.dot(self._prev_residual, dr)) / dr_norm2
                    if not math.isfinite(omega_aitken):
                        omega = float(self.config.omega)
                    else:
                        omega = float(np.clip(omega_aitken, self.config.omega_min, self.config.omega_max))

        self._prev_residual = r_vec.copy()
        self._prev_omega = omega
        x_new = np.ascontiguousarray((1.0 - omega) * old_arr + omega * raw_arr, dtype=np.float64)
        return x_new, omega, rel_res
