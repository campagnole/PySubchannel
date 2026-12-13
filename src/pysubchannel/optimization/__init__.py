"""Módulo de otimização, estudos paramétricos e acoplamento com Dakota (Anel 3)."""

from pysubchannel.optimization.case_spec import (
    OptimizationCaseSpec,
    ResponseSpec,
    VariableSpec,
    apply_variables_to_config,
    case_spec_from_dict,
    case_spec_to_dict,
    load_case_spec,
    save_case_spec,
)
from pysubchannel.optimization.dakota_io import (
    DakotaEvaluationRequest,
    generate_dakota_deck,
    parse_dakota_params,
    write_dakota_results,
)
from pysubchannel.optimization.evaluator import DakotaEvaluator, EvaluationRecord
from pysubchannel.optimization.study_runner import (
    StudyResult,
    StudyRunner,
    is_dakota_available,
)

__all__ = [
    "DakotaEvaluationRequest",
    "DakotaEvaluator",
    "EvaluationRecord",
    "OptimizationCaseSpec",
    "ResponseSpec",
    "StudyResult",
    "StudyRunner",
    "VariableSpec",
    "apply_variables_to_config",
    "case_spec_from_dict",
    "case_spec_to_dict",
    "generate_dakota_deck",
    "is_dakota_available",
    "load_case_spec",
    "parse_dakota_params",
    "save_case_spec",
    "write_dakota_results",
]
