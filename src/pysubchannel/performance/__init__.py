"""Módulo de avaliação de desempenho, margens de segurança e PEC (Anel 2)."""

from pysubchannel.performance.metrics import (
    DesignLimits,
    PerformanceReport,
    ReferenceBaseline,
    evaluate_performance,
)

__all__ = [
    "DesignLimits",
    "PerformanceReport",
    "ReferenceBaseline",
    "evaluate_performance",
]
