"""Módulo de otimização multi-objetivo, Pareto, estudos paramétricos e acoplamento com Dakota (Anel 3)."""

from pysubchannel.optimization.case_spec import (
    VALID_PARETO_SELECTIONS,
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
from pysubchannel.optimization.pareto import (
    ParetoAnalysis,
    compute_normalized_hypervolume,
    compute_pareto_analysis,
    constraint_violation_score,
    crowding_distance,
    dominates,
    non_dominated_sort,
    record_is_feasible,
    write_pareto_csv,
)
from pysubchannel.optimization.study_runner import (
    StudyResult,
    StudyRunner,
    is_dakota_available,
)

__all__ = [
    "VALID_PARETO_SELECTIONS",
    "DakotaEvaluationRequest",
    "DakotaEvaluator",
    "EvaluationRecord",
    "OptimizationCaseSpec",
    "ParetoAnalysis",
    "ResponseSpec",
    "StudyResult",
    "StudyRunner",
    "VariableSpec",
    "apply_variables_to_config",
    "case_spec_from_dict",
    "case_spec_to_dict",
    "compute_normalized_hypervolume",
    "compute_pareto_analysis",
    "constraint_violation_score",
    "crowding_distance",
    "dominates",
    "generate_dakota_deck",
    "is_dakota_available",
    "load_case_spec",
    "non_dominated_sort",
    "parse_dakota_params",
    "record_is_feasible",
    "save_case_spec",
    "write_dakota_results",
    "write_pareto_csv",
]
