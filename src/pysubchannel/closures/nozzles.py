from __future__ import annotations

import math

from numba import njit


@njit(cache=True)
def blockage_loss_coefficient(blockage_ratio: float) -> float:
    """Coeficiente de perda localizada de bloqueio (Idelchik / Borda-Carnot) em SI [-].

    Para razão de área bloqueada ``eps = A_bloqueada / A_0`` em ``[0, 1)``:
        K_block(eps) = eps * (0.5 + eps) / (1 - eps)^2

    Reduz-se exatamente a 0.0 para ``eps <= 0.0`` e satura suavemente antes da
    singularidade de bloqueio total (tratado separadamente pela máscara ``blocked``).
    """
    if blockage_ratio <= 0.0:
        return 0.0
    eps = blockage_ratio if blockage_ratio < 0.999999 else 0.999999
    one_minus = 1.0 - eps
    return (eps * (0.5 + eps)) / (one_minus * one_minus)


@njit(cache=True)
def spider_proximity_factor(insertion: float, decay_fraction: float = 0.20) -> float:
    """Fator adimensional [0, 1] de proximidade da aranha (RCCA) ao bocal superior.

    - ``insertion <= 0.0`` (ARO — barras totalmente retiradas): retorna 0.0.
    - ``insertion >= 1.0`` (ARI — aranha assentada no bocal superior): retorna 1.0.
    - Intermediário: decaimento exponencial normalizado com escala ``decay_fraction > 0``.
    """
    if insertion <= 0.0:
        return 0.0
    if insertion >= 1.0:
        return 1.0
    lam = decay_fraction if decay_fraction > 1.0e-6 else 1.0e-6
    e_end = math.exp(-1.0 / lam)
    denom = 1.0 - e_end
    if denom <= 1.0e-15:
        return insertion
    return (math.exp(-(1.0 - insertion) / lam) - e_end) / denom
