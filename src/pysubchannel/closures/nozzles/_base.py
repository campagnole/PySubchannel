"""Canonical signature contracts for end-nozzle models (`closures/nozzles/`).

1. Blockage form loss (`category="nozzle_blockage"`):
       (blockage_ratio: float) -> float
   Input: blockage_ratio eps = A_blocked / A_0 in [0, 1) [-]
   Output: K_block [-] (>= 0)

2. RCCA spider proximity (`category="nozzle_spider"`):
       (insertion: float, decay_fraction: float) -> float
   Inputs: insertion in [0, 1] (0=ARO, 1=ARI), decay_fraction > 0 [-]
   Output: dimensionless proximity factor in [0, 1] [-]
"""

from __future__ import annotations

from typing import Protocol


class NozzleBlockageKernel(Protocol):
    def __call__(self, blockage_ratio: float) -> float: ...


class NozzleSpiderKernel(Protocol):
    def __call__(self, insertion: float, decay_fraction: float) -> float: ...
