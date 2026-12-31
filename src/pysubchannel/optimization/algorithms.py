"""Full Dakota & Native Python algorithm catalog, compatibility checks & budget estimator."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any

from pysubchannel.optimization.case_spec import AlgorithmConfig, OptimizationCaseSpec

_METHOD_ALIASES: dict[str, str] = {
    "pattern_search": "coliny_pattern_search",
    "optpp": "optpp_q_newton",
    "multidim": "multidim_parameter_study",
    "list_param": "list_parameter_study",
    "ego": "efficient_global",
}


def normalize_method_name(method: str) -> str:
    m = str(method).strip().lower()
    return _METHOD_ALIASES.get(m, m)


@dataclass(frozen=True)
class AlgorithmMeta:
    """Descriptor for an optimization, DOE, or UQ algorithm."""

    name: str
    engine: str  # "native" | "dakota"
    label: str
    description: str
    supports_continuous: bool
    supports_discrete_num: bool
    supports_discrete_string: bool
    supports_multi_objective: bool
    supports_constraints: bool
    recommended_params: tuple[str, ...]
    aliases: tuple[str, ...] = ()


_ALGORITHMS: tuple[AlgorithmMeta, ...] = (
    # ---- Native Python ----
    AlgorithmMeta(
        name="nsga2",
        engine="native",
        label="NSGA-II (Multi-Objective, Mixed Vars)",
        description="Constrained Deb (2002) evolutionary algorithm supporting continuous, stepped, list, and linked dict variables.",
        supports_continuous=True,
        supports_discrete_num=True,
        supports_discrete_string=True,
        supports_multi_objective=True,
        supports_constraints=True,
        recommended_params=("samples", "population_size", "crossover_rate", "mutation_rate", "seed"),
    ),
    AlgorithmMeta(
        name="lhs",
        engine="native",
        label="Latin Hypercube Sampling (LHS, Mixed)",
        description="Stratified space-filling DOE/UQ sampling across continuous and discrete/linked variables.",
        supports_continuous=True,
        supports_discrete_num=True,
        supports_discrete_string=True,
        supports_multi_objective=True,
        supports_constraints=True,
        recommended_params=("samples", "seed"),
    ),
    AlgorithmMeta(
        name="full_factorial",
        engine="native",
        label="Full Factorial (Cartesian Grid)",
        description="Exhaustive Cartesian product over stepped/list/dict variables and partitioned continuous axes.",
        supports_continuous=True,
        supports_discrete_num=True,
        supports_discrete_string=True,
        supports_multi_objective=True,
        supports_constraints=True,
        recommended_params=("partitions",),
    ),
    AlgorithmMeta(
        name="sweep_1d",
        engine="native",
        label="1D Parameter Sweep",
        description="Sweeps the first variable across its range/stepped/list/dict values holding others at nominal.",
        supports_continuous=True,
        supports_discrete_num=True,
        supports_discrete_string=True,
        supports_multi_objective=True,
        supports_constraints=True,
        recommended_params=("samples",),
    ),
    AlgorithmMeta(
        name="grid_2d",
        engine="native",
        label="2D Grid Sweep",
        description="2D Cartesian sweep over the first two variables (supports mixed discrete/continuous).",
        supports_continuous=True,
        supports_discrete_num=True,
        supports_discrete_string=True,
        supports_multi_objective=True,
        supports_constraints=True,
        recommended_params=("samples", "partitions"),
    ),
    AlgorithmMeta(
        name="list_study",
        engine="native",
        label="Explicit List Study",
        description="Evaluates an explicit list of design points defined in `points:`.",
        supports_continuous=True,
        supports_discrete_num=True,
        supports_discrete_string=True,
        supports_multi_objective=True,
        supports_constraints=True,
        recommended_params=(),
    ),
    AlgorithmMeta(
        name="scipy_opt",
        engine="native",
        label="SciPy Nelder-Mead (Scalarized)",
        description="Local derivative-free continuous optimizer using weighted-sum scalarization and penalty barriers.",
        supports_continuous=True,
        supports_discrete_num=False,
        supports_discrete_string=False,
        supports_multi_objective=True,
        supports_constraints=True,
        recommended_params=("samples", "convergence_tolerance"),
    ),
    # ---- Dakota External / WSL ----
    AlgorithmMeta(
        name="moga",
        engine="dakota",
        label="Dakota MOGA (Multi-Objective GA)",
        description="Sandia Dakota Multi-Objective Genetic Algorithm supporting mixed continuous/discrete/string variables.",
        supports_continuous=True,
        supports_discrete_num=True,
        supports_discrete_string=True,
        supports_multi_objective=True,
        supports_constraints=True,
        recommended_params=("samples", "population_size", "crossover_rate", "mutation_rate", "fitness_type", "replacement_type", "seed"),
    ),
    AlgorithmMeta(
        name="soga",
        engine="dakota",
        label="Dakota SOGA (Single-Objective GA)",
        description="Sandia Dakota Single-Objective Genetic Algorithm supporting mixed continuous/discrete/string variables.",
        supports_continuous=True,
        supports_discrete_num=True,
        supports_discrete_string=True,
        supports_multi_objective=False,
        supports_constraints=True,
        recommended_params=("samples", "population_size", "crossover_rate", "mutation_rate", "fitness_type", "replacement_type", "seed"),
    ),
    AlgorithmMeta(
        name="pareto_set",
        engine="dakota",
        label="Dakota Pareto Set Meta-Iterator",
        description="Multi-objective scalarization sweep across weight sets wrapping a configurable sub-optimizer.",
        supports_continuous=True,
        supports_discrete_num=True,
        supports_discrete_string=False,
        supports_multi_objective=True,
        supports_constraints=True,
        recommended_params=("samples", "sub_method", "weight_sets", "initial_delta", "threshold_delta"),
    ),
    AlgorithmMeta(
        name="coliny_ea",
        engine="dakota",
        label="Dakota COLINY EA",
        description="Derivative-free evolutionary algorithm supporting continuous and integer-indexed discrete variables.",
        supports_continuous=True,
        supports_discrete_num=True,
        supports_discrete_string=False,
        supports_multi_objective=False,
        supports_constraints=True,
        recommended_params=("samples", "population_size", "crossover_rate", "mutation_rate", "seed"),
    ),
    AlgorithmMeta(
        name="coliny_pattern_search",
        engine="dakota",
        label="Dakota COLINY Pattern Search",
        description="Direct search optimizer for continuous and integer-indexed discrete variables.",
        supports_continuous=True,
        supports_discrete_num=True,
        supports_discrete_string=False,
        supports_multi_objective=False,
        supports_constraints=True,
        recommended_params=("samples", "initial_delta", "threshold_delta"),
        aliases=("pattern_search",),
    ),
    AlgorithmMeta(
        name="efficient_global",
        engine="dakota",
        label="Dakota Efficient Global (EGO / Kriging)",
        description="Gaussian-process surrogate optimizer ideal for expensive continuous studies (e.g., OpenMC / full core).",
        supports_continuous=True,
        supports_discrete_num=False,
        supports_discrete_string=False,
        supports_multi_objective=False,
        supports_constraints=False,
        recommended_params=("samples", "seed"),
        aliases=("ego",),
    ),
    AlgorithmMeta(
        name="optpp_q_newton",
        engine="dakota",
        label="Dakota OPT++ Quasi-Newton",
        description="Gradient-based quasi-Newton optimizer using finite-difference gradients (continuous variables only).",
        supports_continuous=True,
        supports_discrete_num=False,
        supports_discrete_string=False,
        supports_multi_objective=False,
        supports_constraints=True,
        recommended_params=("max_iterations", "convergence_tolerance", "fd_step_size"),
        aliases=("optpp",),
    ),
    AlgorithmMeta(
        name="sampling",
        engine="dakota",
        label="Dakota Sampling (LHS / Random)",
        description="Sandia Dakota LHS or Monte Carlo sampling for DOE and uncertainty quantification.",
        supports_continuous=True,
        supports_discrete_num=True,
        supports_discrete_string=True,
        supports_multi_objective=True,
        supports_constraints=True,
        recommended_params=("samples", "sample_type", "seed"),
    ),
    AlgorithmMeta(
        name="multidim_parameter_study",
        engine="dakota",
        label="Dakota Multidim Parameter Study",
        description="Cartesian grid study over partitioned continuous and discrete variables.",
        supports_continuous=True,
        supports_discrete_num=True,
        supports_discrete_string=True,
        supports_multi_objective=True,
        supports_constraints=True,
        recommended_params=("partitions", "samples"),
        aliases=("multidim",),
    ),
    AlgorithmMeta(
        name="list_parameter_study",
        engine="dakota",
        label="Dakota List Parameter Study",
        description="Explicit evaluation list supporting mixed continuous, stepped, list, and linked dict variables.",
        supports_continuous=True,
        supports_discrete_num=True,
        supports_discrete_string=True,
        supports_multi_objective=True,
        supports_constraints=True,
        recommended_params=(),
    ),
)

_ALGO_BY_NAME: dict[str, AlgorithmMeta] = {a.name: a for a in _ALGORITHMS}


def get_algorithm_meta(method: str) -> AlgorithmMeta | None:
    norm = normalize_method_name(method)
    if norm == "lhs":
        return _ALGO_BY_NAME["lhs"]
    return _ALGO_BY_NAME.get(norm)


def get_algorithms_catalog() -> list[dict[str, Any]]:
    """Return algorithm metadata list for Web GUI & CLI discovery."""
    return [
        {
            "name": a.name,
            "engine": a.engine,
            "label": a.label,
            "description": a.description,
            "supports_continuous": a.supports_continuous,
            "supports_discrete_num": a.supports_discrete_num,
            "supports_discrete_string": a.supports_discrete_string,
            "supports_multi_objective": a.supports_multi_objective,
            "supports_constraints": a.supports_constraints,
            "recommended_params": list(a.recommended_params),
            "aliases": list(a.aliases),
        }
        for a in _ALGORITHMS
    ]


@dataclass(frozen=True)
class CompatibilityIssue:
    """Compatibility diagnostic between chosen algorithm, variables, and objectives."""

    severity: str  # "error" | "warning"
    message: str
    suggestions: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "message": self.message,
            "suggestions": list(self.suggestions),
        }


def check_algorithm_compatibility(
    spec: OptimizationCaseSpec,
    method: str,
    *,
    engine: str = "native",
) -> list[CompatibilityIssue]:
    """Validate whether `method` supports the study's variable types, objectives, and constraints."""
    issues: list[CompatibilityIssue] = []
    norm_method = normalize_method_name(method)
    if engine in ("dakota_external", "dakota_wsl") and norm_method == "lhs":
        norm_method = "sampling"
    meta = _ALGO_BY_NAME.get(norm_method)
    if meta is None:
        issues.append(
            CompatibilityIssue(
                severity="error",
                message=f"Unknown algorithm method '{method}'.",
                suggestions=("nsga2", "moga", "lhs", "sampling"),
            )
        )
        return issues

    has_disc_num = any(v.var_type in ("stepped", "list") for v in spec.variables)
    has_string_or_dict = any(
        v.var_type == "dict" or (v.var_type == "list" and any(isinstance(x, str) for x in v.values))
        for v in spec.variables
    )
    if (has_disc_num or has_string_or_dict) and not meta.supports_discrete_num:
        issues.append(
            CompatibilityIssue(
                severity="error",
                message=(
                    f"Algorithm '{meta.name}' is continuous-only and does not natively support "
                    "stepped, list, or linked dictionary variables."
                ),
                suggestions=("moga", "soga", "coliny_ea", "nsga2", "sampling", "full_factorial"),
            )
        )
    elif has_string_or_dict and not meta.supports_discrete_string:
        issues.append(
            CompatibilityIssue(
                severity="warning",
                message=(
                    f"Algorithm '{meta.name}' does not accept string discrete sets directly; "
                    "linked dict/string variables will be automatically integer-indexed (0..K-1)."
                ),
                suggestions=("moga", "soga", "sampling", "nsga2"),
            )
        )

    if spec.is_multi_objective and not meta.supports_multi_objective:
        issues.append(
            CompatibilityIssue(
                severity="warning",
                message=(
                    f"Algorithm '{meta.name}' is single-objective; multiple objectives will be "
                    "scalarized using normalized weights."
                ),
                suggestions=("moga", "pareto_set", "nsga2"),
            )
        )

    if spec.constraints and not meta.supports_constraints:
        issues.append(
            CompatibilityIssue(
                severity="warning",
                message=(
                    f"Algorithm '{meta.name}' does not handle explicit nonlinear constraints natively; "
                    "constraint feasibility will be checked post-hoc."
                ),
                suggestions=("moga", "soga", "coliny_ea", "nsga2"),
            )
        )

    return issues


@dataclass(frozen=True)
class EvaluationBudget:
    """Estimated evaluation count bounds for a configured optimization/DOE study."""

    min_evals: int
    expected_evals: int
    max_evals: int
    is_exact: bool
    discrete_combinations: int | None
    formula_explanation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_evals": self.min_evals,
            "expected_evals": self.expected_evals,
            "max_evals": self.max_evals,
            "is_exact": self.is_exact,
            "discrete_combinations": self.discrete_combinations,
            "formula_explanation": self.formula_explanation,
        }


def compute_discrete_combinations(spec: OptimizationCaseSpec) -> int | None:
    """Return total Cartesian product of discrete variables (None if no discrete vars)."""
    disc_vars = [v for v in spec.variables if v.is_discrete]
    if not disc_vars:
        return None
    total = 1
    for v in disc_vars:
        n_lvl = v.n_discrete_levels or 1
        total *= max(n_lvl, 1)
    return int(total)


def estimate_evaluation_budget(
    spec: OptimizationCaseSpec,
    method: str,
    algo_cfg: AlgorithmConfig | None = None,
    *,
    engine: str = "native",
) -> EvaluationBudget:
    """Compute `[min, expected, max]` evaluation count for any native or Dakota method."""
    cfg = algo_cfg if algo_cfg is not None else spec.algorithm
    m = normalize_method_name(method)
    if engine in ("dakota_external", "dakota_wsl") and m == "lhs":
        m = "sampling"

    n_vars = max(len(spec.variables), 1)
    n_cont = sum(1 for v in spec.variables if v.is_continuous)
    disc_combo = compute_discrete_combinations(spec)
    samples = max(int(cfg.effective_max_evals), 1)

    if m in ("lhs", "sampling"):
        n_s = max(samples, 2)
        return EvaluationBudget(n_s, n_s, n_s, True, disc_combo, f"Exact LHS/random sample count = {n_s}")

    if m in ("list_study", "list_parameter_study"):
        if spec.explicit_points:
            n_p = len(spec.explicit_points)
            return EvaluationBudget(n_p, n_p, n_p, True, disc_combo, f"Explicit points count = {n_p}")
        n_p = max(disc_combo or samples, 1)
        return EvaluationBudget(n_p, n_p, n_p, True, disc_combo, f"Enumerated discrete/list points = {n_p}")

    if m == "sweep_1d":
        if not spec.variables:
            return EvaluationBudget(1, 1, 1, True, disc_combo, "1 nominal evaluation")
        v0 = spec.variables[0]
        n_p = (v0.n_discrete_levels or 1) if v0.is_discrete else max(samples, 2)
        return EvaluationBudget(n_p, n_p, n_p, True, disc_combo, f"1D sweep over '{v0.name}' ({n_p} points)")

    if m in ("grid_2d", "full_factorial", "multidim_parameter_study"):
        if m == "grid_2d":
            if len(spec.variables) < 2:
                return estimate_evaluation_budget(spec, "sweep_1d", cfg, engine=engine)
            v0, v1 = spec.variables[0], spec.variables[1]
            n_axis = max(2, int(round(math.sqrt(max(samples, 4)))))
            c0 = (v0.n_discrete_levels or 1) if v0.is_discrete else (cfg.partitions + 1 if cfg.partitions else n_axis)
            c1 = (v1.n_discrete_levels or 1) if v1.is_discrete else (cfg.partitions + 1 if cfg.partitions else n_axis)
            n_p = c0 * c1
            return EvaluationBudget(n_p, n_p, n_p, True, disc_combo, f"2D grid ({c0} × {c1} = {n_p})")
        total = 1
        parts_desc: list[str] = []
        default_part = (
            cfg.partitions
            if cfg.partitions is not None
            else max(1, int(round(max(samples, 4) ** (1.0 / max(n_cont, 1)))) - 1)
            if n_cont > 0
            else 1
        )
        for v in spec.variables:
            lvl = (v.n_discrete_levels or 1) if v.is_discrete else (default_part + 1)
            total *= max(lvl, 1)
            parts_desc.append(f"{v.name}:{lvl}")
        return EvaluationBudget(total, total, total, True, disc_combo, "Cartesian product (" + " × ".join(parts_desc) + f") = {total}")

    if m == "optpp_q_newton":
        max_it = max(int(cfg.max_iterations or samples), 5)
        grad_cost = 1 + n_vars
        min_e = max(grad_cost * 2, 2)
        exp_e = max(int(0.6 * max_it) * grad_cost, min_e)
        max_e = max_it * grad_cost
        return EvaluationBudget(min_e, exp_e, max_e, False, disc_combo, f"Up to {max_it} iters × (1 + {n_vars} FD grads) = {max_e}")

    if m in ("nsga2", "moga", "soga", "coliny_ea"):
        pop = int(cfg.population_size) if cfg.population_size else max(6, min(40, max(samples // 3, 6)))
        max_e = max(samples, pop * 2) if m in ("moga", "soga") else max(samples, 4)
        min_e = min(pop * 2, max_e)
        return EvaluationBudget(min_e, max_e, max_e, False, disc_combo, f"Evolutionary budget pop={pop}, max_evals={max_e}")

    if m == "pareto_set":
        n_w = len(cfg.weight_sets) if cfg.weight_sets else max(5, min(11, max(samples // 8, 5)))
        sub_e = max(8, samples // max(n_w, 1))
        total = n_w * sub_e
        return EvaluationBudget(max(n_w * 4, 4), total, total, False, disc_combo, f"{n_w} weight sets × ~{sub_e} sub-evals = {total}")

    if m == "efficient_global":
        init_e = min(samples, max(5, 2 * n_vars + 1))
        return EvaluationBudget(init_e, samples, samples, False, disc_combo, f"EGO initial={init_e}, max_evals={samples}")

    # coliny_pattern_search, scipy_opt, etc.
    max_e = max(samples, 6)
    return EvaluationBudget(max(4, min(max_e, 2 * n_vars + 2)), max_e, max_e, False, disc_combo, f"Iterative search budget max_evals={max_e}")


def enumerate_cartesian_points(
    spec: OptimizationCaseSpec,
    *,
    partitions: int | None = None,
    max_points: int = 5000,
) -> list[dict[str, Any]]:
    """Generate Cartesian product points over mixed continuous/stepped/list/dict variables."""
    if not spec.variables:
        return [{}]
    n_cont = sum(1 for v in spec.variables if v.is_continuous)
    default_part = partitions if partitions is not None else max(1, min(4, int(round(16.0 ** (1.0 / max(n_cont, 1)))) - 1)) if n_cont > 0 else 1

    axes: list[list[Any]] = []
    names: list[str] = []
    for v in spec.variables:
        names.append(v.name)
        if v.is_discrete:
            axes.append(list(v.discrete_levels()))
        else:
            assert v.lower is not None and v.upper is not None
            n_pts = max(default_part + 1, 2)
            axes.append([round(float(v.lower + i * (v.upper - v.lower) / (n_pts - 1)), 12) for i in range(n_pts)])

    pts: list[dict[str, Any]] = []
    for combo in itertools.product(*axes):
        pts.append(dict(zip(names, combo, strict=True)))
        if len(pts) >= max_points:
            break
    return pts
