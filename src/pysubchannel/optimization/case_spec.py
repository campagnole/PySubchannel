from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_VARIABLE_ROLES = frozenset({"design", "uncertain"})
VALID_VARIABLE_TYPES = frozenset({"continuous", "stepped", "list", "dict"})
VALID_RESPONSE_KINDS = frozenset({"objective", "constraint", "response"})
VALID_SENSES = frozenset({"minimize", "maximize", "target"})
VALID_PARETO_SELECTIONS = frozenset({"utopia", "topsis", "knee", "weighted_sum"})
VALID_ARTIFACT_POLICIES = frozenset({"minimal", "pareto_only", "all"})
VALID_ENGINES = frozenset({"native", "dakota_external", "dakota_wsl"})

_VAR_TYPE_ALIASES: dict[str, str] = {
    "continuous": "continuous",
    "real": "continuous",
    "stepped": "stepped",
    "discrete_range": "stepped",
    "list": "list",
    "choice": "list",
    "discrete": "list",
    "dict": "dict",
    "linked": "dict",
    "linked_dict": "dict",
}

VALID_DB_SOURCES = frozenset(
    {
        "spacer_grids.templates",
        "spacer_grids.banks",
        "materials.fuel",
        "materials.clad",
        "materials.rod_presets",
        "assemblies",
        "kinetics",
    }
)


@dataclass(frozen=True)
class DerivedTargetSpec:
    """Secondary YAML path coupled continuously to a primary variable `x`."""

    target: str
    expression: str | None = None
    scale: float = 1.0
    offset: float = 0.0
    unit: str | None = None

    def __post_init__(self) -> None:
        if not self.target.strip():
            raise ValueError("DerivedTargetSpec.target cannot be empty.")
        if not math.isfinite(self.scale) or not math.isfinite(self.offset):
            raise ValueError(f"DerivedTargetSpec '{self.target}': scale and offset must be finite.")


def _freeze_options(
    options: Mapping[str, Mapping[str, Any]] | tuple[tuple[str, tuple[tuple[str, Any], ...]], ...] | None,
) -> tuple[tuple[str, tuple[tuple[str, Any], ...]], ...]:
    if options is None:
        return ()
    if isinstance(options, tuple):
        return options
    frozen: list[tuple[str, tuple[tuple[str, Any], ...]]] = []
    for opt_key, kv_map in options.items():
        if not isinstance(kv_map, Mapping):
            raise ValueError(
                f"Linked dict option '{opt_key}' must map dotted YAML paths to values."
            )
        frozen.append((str(opt_key), tuple((str(p), copy.deepcopy(v)) for p, v in kv_map.items())))
    return tuple(frozen)


def _normalize_var_type(raw_type: str | None, *, step: float | None, values: Sequence[Any], options: Any, db_source: str | None) -> str:
    if raw_type is None or not str(raw_type).strip():
        if options or db_source:
            return "dict"
        if values:
            return "list"
        if step is not None:
            return "stepped"
        return "continuous"
    key = str(raw_type).strip().lower()
    if key == "range":
        return "stepped" if step is not None else "continuous"
    if key not in _VAR_TYPE_ALIASES:
        raise ValueError(
            f"Invalid VariableSpec.var_type: '{raw_type}'. "
            f"Use {sorted(VALID_VARIABLE_TYPES)}."
        )
    return _VAR_TYPE_ALIASES[key]


@dataclass(frozen=True)
class VariableSpec:
    """Specification of a design or uncertain variable mapped via dotted YAML path.

    Supports 4 parameterization types:
      - ``continuous``: real interval ``[lower, upper]``
      - ``stepped``: discrete arithmetic grid ``lower + k * step <= upper``
      - ``list``: explicit discrete numeric or string ``values``
      - ``dict``: linked dictionary ``options: {key: {path: val}}`` or ``db_source`` shortcut
    """

    name: str
    target: str = ""
    lower: float | None = None
    upper: float | None = None
    initial: float | int | str | None = None
    scale: float = 1.0
    role: str = "design"
    var_type: str = "continuous"
    step: float | None = None
    unit: str | None = None
    values: tuple[Any, ...] = ()
    options: tuple[tuple[str, tuple[tuple[str, Any], ...]], ...] = ()
    db_source: str | None = None
    db_target: str | None = None
    derived_targets: tuple[DerivedTargetSpec, ...] = ()
    distribution: str = "uniform"
    mean: float | None = None
    std_dev: float | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("VariableSpec.name cannot be empty.")
        norm_role = self.role.strip().lower()
        if norm_role not in VALID_VARIABLE_ROLES:
            raise ValueError(
                f"Invalid VariableSpec.role: '{self.role}'. Use {sorted(VALID_VARIABLE_ROLES)}."
            )
        object.__setattr__(self, "role", norm_role)

        # Normalize frozen options tuple if caller passed a dict
        if isinstance(self.options, Mapping):
            object.__setattr__(self, "options", _freeze_options(self.options))

        norm_type = _normalize_var_type(
            self.var_type,
            step=self.step,
            values=self.values,
            options=self.options,
            db_source=self.db_source,
        )
        # Preserve backward compatibility if someone explicitly left var_type='continuous'
        # while supplying values/options/db_source/step
        if self.var_type == "continuous":
            if self.options or self.db_source:
                norm_type = "dict"
            elif self.values:
                norm_type = "list"
            elif self.step is not None:
                norm_type = "stepped"
        object.__setattr__(self, "var_type", norm_type)

        if not math.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError(f"Variable '{self.name}': scale must be > 0.")

        if self.db_source is not None:
            ds = str(self.db_source).strip().lower()
            if ds not in VALID_DB_SOURCES:
                raise ValueError(
                    f"Variable '{self.name}': invalid db_source '{self.db_source}'. "
                    f"Use {sorted(VALID_DB_SOURCES)}."
                )
            object.__setattr__(self, "db_source", ds)

        if norm_type in ("continuous", "stepped"):
            if not self.target.strip():
                raise ValueError(f"Variable '{self.name}' ({norm_type}): target cannot be empty.")
            if self.lower is None or self.upper is None:
                raise ValueError(
                    f"Variable '{self.name}' ({norm_type}): lower and upper bounds are required."
                )
            if not (math.isfinite(self.lower) and math.isfinite(self.upper)):
                raise ValueError(f"Bounds for variable '{self.name}' must be finite.")
            if self.lower >= self.upper:
                raise ValueError(
                    f"Variable '{self.name}': lower ({self.lower}) must be < upper ({self.upper})."
                )
            if norm_type == "stepped":
                if self.step is None or not math.isfinite(self.step) or self.step <= 0.0:
                    raise ValueError(
                        f"Variable '{self.name}' (stepped): step must be finite and > 0."
                    )
        elif norm_type == "list":
            if not self.target.strip():
                raise ValueError(f"Variable '{self.name}' (list): target cannot be empty.")
            if len(self.values) == 0:
                raise ValueError(f"Variable '{self.name}' (list): values cannot be empty.")
        elif norm_type == "dict":
            if not self.options and not self.db_source:
                raise ValueError(
                    f"Variable '{self.name}' (dict): provide either `options` or `db_source`."
                )

    @property
    def is_discrete(self) -> bool:
        return self.var_type in ("stepped", "list", "dict")

    @property
    def is_continuous(self) -> bool:
        return self.var_type == "continuous"

    def resolved_options(self) -> dict[str, dict[str, Any]]:
        """Return `{option_key: {dotted_path: value}}` for `dict` variables."""
        if self.options:
            return {k: {p: copy.deepcopy(v) for p, v in items} for k, items in self.options}
        if self.db_source:
            from pysubchannel.optimization.parameterizer import resolve_db_linked_options

            vals = [str(v) for v in self.values] if self.values else None
            return resolve_db_linked_options(self.db_source, vals, db_target=self.db_target)
        return {}

    def discrete_levels(self) -> tuple[Any, ...]:
        """Return exact discrete levels for `stepped`, `list`, or `dict` variables."""
        if self.var_type == "stepped":
            assert self.lower is not None and self.upper is not None and self.step is not None
            levels: list[float | int] = []
            lo = float(self.lower)
            hi = float(self.upper)
            st = float(self.step)
            is_int = (
                abs(lo - round(lo)) < 1e-12
                and abs(hi - round(hi)) < 1e-12
                and abs(st - round(st)) < 1e-12
            )
            k = 0
            while k < 10000:
                val = lo + k * st
                if val > hi + 1e-12 * max(1.0, abs(hi)):
                    break
                if is_int:
                    levels.append(int(round(val)))
                else:
                    levels.append(round(val, 12))
                k += 1
            return tuple(levels)
        if self.var_type == "list":
            return tuple(self.values)
        if self.var_type == "dict":
            return tuple(self.resolved_options().keys())
        return ()

    @property
    def n_discrete_levels(self) -> int | None:
        if not self.is_discrete:
            return None
        return len(self.discrete_levels())

    @property
    def effective_initial(self) -> Any:
        if self.initial is not None:
            if self.var_type in ("continuous", "stepped"):
                return float(self.initial)
            return self.initial
        if self.var_type == "continuous":
            assert self.lower is not None and self.upper is not None
            return 0.5 * (self.lower + self.upper)
        levels = self.discrete_levels()
        if levels:
            return levels[len(levels) // 2] if self.var_type == "stepped" else levels[0]
        return 0.0

    def options_as_dict(self) -> dict[str, dict[str, Any]]:
        return {k: {p: copy.deepcopy(v) for p, v in items} for k, items in self.options}


@dataclass(frozen=True)
class ResponseSpec:
    """Specification of a response, objective, or constraint."""

    name: str
    metric: str = ""
    kind: str = "objective"  # "objective", "constraint", "response"
    sense: str = "minimize"  # "minimize", "maximize", or "target"
    lower_bound: float | None = None
    upper_bound: float | None = None
    weight: float = 1.0
    target_value: float | None = None
    expression: str | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("ResponseSpec.name cannot be empty.")
        if not self.metric.strip():
            object.__setattr__(self, "metric", self.name.strip())
        kind_l = self.kind.strip().lower()
        if kind_l not in VALID_RESPONSE_KINDS:
            raise ValueError(
                f"Invalid ResponseSpec.kind: '{self.kind}'. Use {sorted(VALID_RESPONSE_KINDS)}."
            )
        object.__setattr__(self, "kind", kind_l)
        sense_l = self.sense.strip().lower()
        if sense_l not in VALID_SENSES:
            raise ValueError(
                f"Invalid ResponseSpec.sense: '{self.sense}'. Use {sorted(VALID_SENSES)}."
            )
        object.__setattr__(self, "sense", sense_l)
        if not math.isfinite(self.weight) or self.weight <= 0.0:
            raise ValueError(
                f"ResponseSpec.weight for '{self.name}' must be finite and > 0 (got {self.weight})."
            )
        if kind_l == "objective" and sense_l == "target":
            if self.target_value is None or not math.isfinite(self.target_value):
                raise ValueError(
                    f"ResponseSpec '{self.name}' with sense='target' requires a finite target_value."
                )


@dataclass(frozen=True)
class AlgorithmConfig:
    """Typed algorithm hyperparameters shared by native Python and Dakota decks."""

    method: str = "nsga2"
    dakota_method: str = "moga"
    samples: int = 20
    max_evals: int | None = None
    population_size: int | None = None
    max_iterations: int | None = None
    crossover_rate: float = 0.8
    mutation_rate: float = 0.1
    crossover_type: str = "shuffle_random"
    mutation_type: str = "replace_uniform"
    fitness_type: str = "domination_count"
    replacement_type: str = "below_limit = 6"
    convergence_tolerance: float = 1.0e-4
    partitions: int | None = None
    initial_delta: float = 0.25
    threshold_delta: float = 1.0e-3
    fd_step_size: float = 1.0e-3
    sample_type: str = "lhs"
    sub_method: str = "coliny_pattern_search"
    weight_sets: tuple[tuple[float, ...], ...] = ()
    seed: int = 42
    extra_keywords: tuple[tuple[str, Any], ...] = ()
    raw_method_lines: tuple[str, ...] = ()

    @property
    def effective_max_evals(self) -> int:
        return int(self.max_evals) if self.max_evals is not None else int(self.samples)

    def extra_keywords_dict(self) -> dict[str, Any]:
        return {k: copy.deepcopy(v) for k, v in self.extra_keywords}


@dataclass(frozen=True)
class ExecutionConfig:
    """Execution engine, parallel workers, artifact policy, WSL, MPI, and resume settings."""

    engine: str = "native"  # "native" | "dakota_external" | "dakota_wsl"
    n_workers: int = 1
    threads_per_worker: int | None = None
    mpi_enabled: bool = False
    mpi_ranks: int = 1
    mpi_hostfile: str | None = None
    mpi_oversubscribe: bool = False
    warm_start: bool = True
    artifact_policy: str = "minimal"  # "minimal" | "pareto_only" | "all"
    resume: bool = False
    dakota_executable: str | None = None
    wsl_distro: str | None = None
    external_launcher: str | None = None
    output_dir: str | None = None
    timeout_s: float | None = None

    def __post_init__(self) -> None:
        eng = self.engine.strip().lower()
        if eng not in VALID_ENGINES:
            raise ValueError(
                f"Invalid ExecutionConfig.engine: '{self.engine}'. Use {sorted(VALID_ENGINES)}."
            )
        object.__setattr__(self, "engine", eng)
        pol = self.artifact_policy.strip().lower()
        if pol not in VALID_ARTIFACT_POLICIES:
            raise ValueError(
                f"Invalid ExecutionConfig.artifact_policy: '{self.artifact_policy}'. "
                f"Use {sorted(VALID_ARTIFACT_POLICIES)}."
            )
        object.__setattr__(self, "artifact_policy", pol)
        if self.n_workers < 1:
            raise ValueError("ExecutionConfig.n_workers must be >= 1.")
        if self.threads_per_worker is not None and self.threads_per_worker < 1:
            raise ValueError("ExecutionConfig.threads_per_worker must be >= 1.")
        if self.mpi_ranks < 1:
            raise ValueError("ExecutionConfig.mpi_ranks must be >= 1.")


@dataclass(frozen=True)
class OptimizationCaseSpec:
    """Complete, serializable specification of a universal or legacy Dakota study."""

    name: str
    base_config: dict[str, Any]
    variables: tuple[VariableSpec, ...]
    responses: tuple[ResponseSpec, ...]
    warm_start: bool = True
    log_csv: str | None = None
    log_jsonl: str | None = None
    pareto_selection: str = "utopia"  # "utopia", "topsis", "knee", "weighted_sum"
    reference_case: str | None = None
    reference_yaml: str | None = None
    reference_base_dir: str | None = None
    algorithm: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    explicit_points: tuple[tuple[tuple[str, Any], ...], ...] = ()

    def __post_init__(self) -> None:
        ps = self.pareto_selection.strip().lower()
        if ps not in VALID_PARETO_SELECTIONS:
            raise ValueError(
                f"Invalid OptimizationCaseSpec.pareto_selection: '{self.pareto_selection}'. "
                f"Use {sorted(VALID_PARETO_SELECTIONS)}."
            )
        object.__setattr__(self, "pareto_selection", ps)

    @property
    def is_universal_mode(self) -> bool:
        return True

    @property
    def objectives(self) -> tuple[ResponseSpec, ...]:
        objs = tuple(r for r in self.responses if r.kind == "objective")
        return objs if objs else self.responses[:1]

    @property
    def constraints(self) -> tuple[ResponseSpec, ...]:
        return tuple(r for r in self.responses if r.kind == "constraint")

    @property
    def is_multi_objective(self) -> bool:
        return len(self.objectives) >= 2

    @property
    def has_discrete_variables(self) -> bool:
        return any(v.is_discrete for v in self.variables)

    @property
    def has_continuous_variables(self) -> bool:
        return any(v.is_continuous for v in self.variables)

    def explicit_points_list(self) -> list[dict[str, Any]]:
        return [{k: copy.deepcopy(v) for k, v in items} for items in self.explicit_points]


def _parse_variable_spec(v: Mapping[str, Any]) -> VariableSpec:
    raw_derived = v.get("derived_targets") or ()
    derived_list: list[DerivedTargetSpec] = []
    if isinstance(raw_derived, Sequence) and not isinstance(raw_derived, (str, bytes)):
        for dt in raw_derived:
            if not isinstance(dt, Mapping):
                raise ValueError(f"derived_targets entries must be mappings, got {dt!r}.")
            derived_list.append(
                DerivedTargetSpec(
                    target=str(dt["target"]),
                    expression=None if dt.get("expression") in (None, "") else str(dt["expression"]),
                    scale=float(dt.get("scale", 1.0)),
                    offset=float(dt.get("offset", 0.0)),
                    unit=None if dt.get("unit") in (None, "") else str(dt["unit"]),
                )
            )
    raw_vals = v.get("values") or ()
    vals_tuple = tuple(raw_vals) if isinstance(raw_vals, Sequence) and not isinstance(raw_vals, (str, bytes)) else ()
    raw_opts = v.get("options")
    opts_tuple = _freeze_options(raw_opts) if isinstance(raw_opts, Mapping) else ()
    raw_step = v.get("step")
    step_val = None if raw_step in (None, "") else float(raw_step)
    raw_type = v.get("type", v.get("var_type", None))
    raw_lo = v.get("lower")
    raw_hi = v.get("upper")
    raw_init = v.get("initial")
    init_val: float | int | str | None
    if raw_init in (None, ""):
        init_val = None
    elif isinstance(raw_init, (int, float)) and not isinstance(raw_init, bool):
        init_val = raw_init
    else:
        init_val = str(raw_init)
    return VariableSpec(
        name=str(v["name"]),
        target=str(v.get("target", "")),
        lower=None if raw_lo in (None, "") else float(raw_lo),
        upper=None if raw_hi in (None, "") else float(raw_hi),
        initial=init_val,
        scale=float(v.get("scale", 1.0)),
        role=str(v.get("role", "design")).strip().lower(),
        var_type=str(raw_type) if raw_type is not None else "continuous",
        step=step_val,
        unit=None if v.get("unit") in (None, "") else str(v["unit"]),
        values=vals_tuple,
        options=opts_tuple,
        db_source=None if v.get("db_source") in (None, "") else str(v["db_source"]),
        db_target=None if v.get("db_target") in (None, "") else str(v["db_target"]),
        derived_targets=tuple(derived_list),
        distribution=str(v.get("distribution", "uniform")).strip().lower(),
        mean=None if v.get("mean") in (None, "") else float(v["mean"]),
        std_dev=None if v.get("std_dev") in (None, "") else float(v["std_dev"]),
    )


def _parse_response_spec(r: Mapping[str, Any]) -> ResponseSpec:
    name = str(r["name"])
    raw_expr = r.get("expression")
    expr = None if raw_expr in (None, "") else str(raw_expr)
    metric = str(r.get("metric") or name)
    raw_tv = r.get("target_value")
    return ResponseSpec(
        name=name,
        metric=metric,
        kind=str(r.get("kind", "objective")).strip().lower(),
        sense=str(r.get("sense", "minimize")).strip().lower(),
        lower_bound=None if r.get("lower_bound") in (None, "") else float(r["lower_bound"]),
        upper_bound=None if r.get("upper_bound") in (None, "") else float(r["upper_bound"]),
        weight=float(r.get("weight", 1.0)),
        target_value=None if raw_tv in (None, "") else float(raw_tv),
        expression=expr,
    )


def _parse_algorithm_config(raw: Mapping[str, Any] | None) -> AlgorithmConfig:
    if not raw:
        return AlgorithmConfig()
    wsets_raw = raw.get("weight_sets") or ()
    wsets = tuple(tuple(float(x) for x in ws) for ws in wsets_raw) if isinstance(wsets_raw, Sequence) else ()
    ek_raw = raw.get("extra_keywords") or {}
    ek = tuple((str(k), copy.deepcopy(v)) for k, v in ek_raw.items()) if isinstance(ek_raw, Mapping) else ()
    rl_raw = raw.get("raw_method_lines") or ()
    rl = tuple(str(x) for x in rl_raw) if isinstance(rl_raw, Sequence) and not isinstance(rl_raw, (str, bytes)) else ()
    return AlgorithmConfig(
        method=str(raw.get("method", "nsga2")).strip().lower(),
        dakota_method=str(raw.get("dakota_method", "moga")).strip().lower(),
        samples=int(raw.get("samples", 20)),
        max_evals=None if raw.get("max_evals") in (None, "") else int(raw["max_evals"]),
        population_size=None if raw.get("population_size") in (None, "") else int(raw["population_size"]),
        max_iterations=None if raw.get("max_iterations") in (None, "") else int(raw["max_iterations"]),
        crossover_rate=float(raw.get("crossover_rate", 0.8)),
        mutation_rate=float(raw.get("mutation_rate", 0.1)),
        crossover_type=str(raw.get("crossover_type", "shuffle_random")),
        mutation_type=str(raw.get("mutation_type", "replace_uniform")),
        fitness_type=str(raw.get("fitness_type", "domination_count")),
        replacement_type=str(raw.get("replacement_type", "below_limit = 6")),
        convergence_tolerance=float(raw.get("convergence_tolerance", 1.0e-4)),
        partitions=None if raw.get("partitions") in (None, "") else int(raw["partitions"]),
        initial_delta=float(raw.get("initial_delta", 0.25)),
        threshold_delta=float(raw.get("threshold_delta", 1.0e-3)),
        fd_step_size=float(raw.get("fd_step_size", 1.0e-3)),
        sample_type=str(raw.get("sample_type", "lhs")).strip().lower(),
        sub_method=str(raw.get("sub_method", "coliny_pattern_search")).strip().lower(),
        weight_sets=wsets,
        seed=int(raw.get("seed", 42)),
        extra_keywords=ek,
        raw_method_lines=rl,
    )


def _parse_execution_config(
    raw: Mapping[str, Any] | None,
    *,
    top_level: Mapping[str, Any],
) -> ExecutionConfig:
    d = raw or {}
    warm = d.get("warm_start", top_level.get("warm_start", True))
    policy = d.get("artifact_policy", top_level.get("artifact_policy", "minimal"))
    resume = d.get("resume", top_level.get("resume", False))
    out_dir = d.get("output_dir", top_level.get("output_dir", None))
    raw_timeout = d.get("timeout_s")
    raw_tpw = d.get("threads_per_worker")
    raw_mpi_ranks = d.get("mpi_ranks", 1)
    return ExecutionConfig(
        engine=str(d.get("engine", "native")).strip().lower(),
        n_workers=int(d.get("n_workers", 1)),
        threads_per_worker=None if raw_tpw in (None, "") else int(raw_tpw),
        mpi_enabled=bool(d.get("mpi_enabled", False) or int(raw_mpi_ranks or 1) > 1),
        mpi_ranks=max(1, int(raw_mpi_ranks or 1)),
        mpi_hostfile=None if d.get("mpi_hostfile") in (None, "") else str(d["mpi_hostfile"]),
        mpi_oversubscribe=bool(d.get("mpi_oversubscribe", False)),
        warm_start=bool(warm),
        artifact_policy=str(policy).strip().lower(),
        resume=bool(resume),
        dakota_executable=None if d.get("dakota_executable") in (None, "") else str(d["dakota_executable"]),
        wsl_distro=None if d.get("wsl_distro") in (None, "") else str(d["wsl_distro"]),
        external_launcher=None if d.get("external_launcher") in (None, "") else str(d["external_launcher"]),
        output_dir=None if out_dir in (None, "") else str(out_dir),
        timeout_s=None if raw_timeout in (None, "") else float(raw_timeout),
    )


def case_spec_from_dict(data: Mapping[str, Any]) -> OptimizationCaseSpec:
    """Build an `OptimizationCaseSpec` from a dictionary (unified SimulationInput format)."""
    name = str(data.get("name", "pysubchannel_study"))
    ref_case = None if data.get("reference_case") in (None, "") else str(data["reference_case"])
    ref_yaml = None if data.get("reference_yaml") in (None, "") else str(data["reference_yaml"])
    ref_base_dir = None if data.get("reference_base_dir") in (None, "") else str(data["reference_base_dir"])

    raw_base = data.get("base_config")
    if raw_base is not None and not isinstance(raw_base, Mapping):
        raise ValueError("Field 'base_config' must be a YAML mapping.")
    if isinstance(raw_base, Mapping) and "assembly" in raw_base and "geometry" not in raw_base:
        raise ValueError(
            "Legacy Wave 2 `base_config.assembly` format was removed in v0.6.0. "
            "Use `reference_case:`, `reference_yaml:`, or a unified `SimulationInput` `base_config:` with `geometry:`."
        )
    base_config: dict[str, Any] = copy.deepcopy(dict(raw_base)) if isinstance(raw_base, Mapping) else {}

    raw_vars = data.get("variables", [])
    if not isinstance(raw_vars, Sequence) or isinstance(raw_vars, (str, bytes)):
        raise ValueError("Field 'variables' must be a list.")
    variables = tuple(_parse_variable_spec(v) for v in raw_vars)

    raw_resps = data.get("responses", [])
    if not isinstance(raw_resps, Sequence) or isinstance(raw_resps, (str, bytes)):
        raise ValueError("Field 'responses' must be a list.")
    responses = tuple(_parse_response_spec(r) for r in raw_resps)
    if not responses:
        responses = (
            ResponseSpec(name="min_dnbr", metric="min_dnbr", kind="objective", sense="maximize"),
            ResponseSpec(
                name="delta_p_core_pa", metric="delta_p_core_pa", kind="objective", sense="minimize"
            ),
        )

    algo = _parse_algorithm_config(data.get("algorithm") if isinstance(data.get("algorithm"), Mapping) else None)
    exe = _parse_execution_config(
        data.get("execution") if isinstance(data.get("execution"), Mapping) else None,
        top_level=data,
    )
    raw_pts = data.get("points") or ()
    pts_tuple: tuple[tuple[tuple[str, Any], ...], ...] = ()
    if isinstance(raw_pts, Sequence) and not isinstance(raw_pts, (str, bytes)):
        pts_tuple = tuple(
            tuple((str(k), copy.deepcopy(v)) for k, v in pt.items())
            for pt in raw_pts
            if isinstance(pt, Mapping)
        )

    return OptimizationCaseSpec(
        name=name,
        base_config=base_config,
        variables=variables,
        responses=responses,
        warm_start=bool(exe.warm_start),
        log_csv=None if data.get("log_csv") in (None, "") else str(data["log_csv"]),
        log_jsonl=None if data.get("log_jsonl") in (None, "") else str(data["log_jsonl"]),
        pareto_selection=str(data.get("pareto_selection", "utopia")).strip().lower(),
        reference_case=ref_case,
        reference_yaml=ref_yaml,
        reference_base_dir=ref_base_dir,
        algorithm=algo,
        execution=exe,
        explicit_points=pts_tuple,
    )


def _variable_to_dict(v: VariableSpec) -> dict[str, Any]:
    d: dict[str, Any] = {
        "name": v.name,
        "role": v.role,
    }
    if v.var_type != "continuous" or v.db_source or v.options or v.values or v.step is not None:
        d["type"] = v.var_type
    if v.target:
        d["target"] = v.target
    if v.lower is not None:
        d["lower"] = v.lower
    if v.upper is not None:
        d["upper"] = v.upper
    if v.step is not None:
        d["step"] = v.step
    if v.initial is not None or v.var_type == "continuous":
        d["initial"] = v.effective_initial
    if v.unit:
        d["unit"] = v.unit
    if v.scale != 1.0 or not v.is_discrete:
        d["scale"] = v.scale
    if v.values:
        d["values"] = list(v.values)
    if v.options:
        d["options"] = v.options_as_dict()
    if v.db_source:
        d["db_source"] = v.db_source
    if v.db_target:
        d["db_target"] = v.db_target
    if v.derived_targets:
        d["derived_targets"] = [
            {
                "target": dt.target,
                **({"expression": dt.expression} if dt.expression else {}),
                **({"scale": dt.scale} if dt.scale != 1.0 else {}),
                **({"offset": dt.offset} if dt.offset != 0.0 else {}),
                **({"unit": dt.unit} if dt.unit else {}),
            }
            for dt in v.derived_targets
        ]
    if v.role == "uncertain":
        d["distribution"] = v.distribution
        if v.mean is not None:
            d["mean"] = v.mean
        if v.std_dev is not None:
            d["std_dev"] = v.std_dev
    return d


def case_spec_to_dict(spec: OptimizationCaseSpec) -> dict[str, Any]:
    """Serialize `OptimizationCaseSpec` to a YAML/JSON-compatible dictionary."""
    out: dict[str, Any] = {
        "name": spec.name,
        "warm_start": spec.warm_start,
        "pareto_selection": spec.pareto_selection,
        "log_csv": spec.log_csv,
        "log_jsonl": spec.log_jsonl,
    }
    if spec.reference_case is not None:
        out["reference_case"] = spec.reference_case
    if spec.reference_yaml is not None:
        out["reference_yaml"] = spec.reference_yaml
    if spec.reference_base_dir is not None:
        out["reference_base_dir"] = spec.reference_base_dir
    if spec.base_config:
        out["base_config"] = copy.deepcopy(spec.base_config)
    out["variables"] = [_variable_to_dict(v) for v in spec.variables]
    out["responses"] = [
        {
            "name": r.name,
            "metric": r.metric,
            "kind": r.kind,
            "sense": r.sense,
            "lower_bound": r.lower_bound,
            "upper_bound": r.upper_bound,
            "weight": r.weight,
            **({"target_value": r.target_value} if r.target_value is not None else {}),
            **({"expression": r.expression} if r.expression else {}),
        }
        for r in spec.responses
    ]
    algo = spec.algorithm
    out["algorithm"] = {
        "method": algo.method,
        "dakota_method": algo.dakota_method,
        "samples": algo.samples,
        "max_evals": algo.max_evals,
        "population_size": algo.population_size,
        "max_iterations": algo.max_iterations,
        "crossover_rate": algo.crossover_rate,
        "mutation_rate": algo.mutation_rate,
        "crossover_type": algo.crossover_type,
        "mutation_type": algo.mutation_type,
        "fitness_type": algo.fitness_type,
        "replacement_type": algo.replacement_type,
        "convergence_tolerance": algo.convergence_tolerance,
        "partitions": algo.partitions,
        "initial_delta": algo.initial_delta,
        "threshold_delta": algo.threshold_delta,
        "fd_step_size": algo.fd_step_size,
        "sample_type": algo.sample_type,
        "sub_method": algo.sub_method,
        "weight_sets": [list(ws) for ws in algo.weight_sets],
        "seed": algo.seed,
        "extra_keywords": algo.extra_keywords_dict(),
        "raw_method_lines": list(algo.raw_method_lines),
    }
    exe = spec.execution
    out["execution"] = {
        "engine": exe.engine,
        "n_workers": exe.n_workers,
        "threads_per_worker": exe.threads_per_worker,
        "mpi_enabled": exe.mpi_enabled,
        "mpi_ranks": exe.mpi_ranks,
        "mpi_hostfile": exe.mpi_hostfile,
        "mpi_oversubscribe": exe.mpi_oversubscribe,
        "warm_start": exe.warm_start,
        "artifact_policy": exe.artifact_policy,
        "resume": exe.resume,
        "dakota_executable": exe.dakota_executable,
        "wsl_distro": exe.wsl_distro,
        "external_launcher": exe.external_launcher,
        "output_dir": exe.output_dir,
        "timeout_s": exe.timeout_s,
    }
    if spec.explicit_points:
        out["points"] = spec.explicit_points_list()
    return out


def load_case_spec(path: str | Path) -> OptimizationCaseSpec:
    """Load `OptimizationCaseSpec` from any supported YAML format.

    Auto-detects:
      1. Unified `SimulationInput` YAML containing an embedded `dakota:` / `optimization:` block.
      2. Standalone study YAML pointing to `reference_case: path/to/case.yaml`.
      3. Legacy Wave 2 study YAML containing `base_config:`.
    """
    src = Path(path).resolve()
    raw_text = src.read_text(encoding="utf-8")
    raw = yaml.safe_load(raw_text)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Invalid YAML file at {src}: expected a root mapping.")

    # Format 1: Embedded dakota:/optimization: block inside a SimulationInput YAML
    has_embedded_ref = "geometry" in raw or "preset" in raw
    dk_key = "dakota" if "dakota" in raw else ("optimization" if "optimization" in raw else None)
    if has_embedded_ref and dk_key is not None and isinstance(raw[dk_key], Mapping):
        study_data = copy.deepcopy(dict(raw[dk_key]))
        ref_dict = {k: copy.deepcopy(v) for k, v in raw.items() if k not in ("dakota", "optimization")}
        case_meta = ref_dict.get("case")
        if isinstance(case_meta, dict):
            case_meta.pop("is_example", None)
        study_data.setdefault("name", str((case_meta or {}).get("name") or src.stem) + "_dakota")
        study_data["reference_case"] = str(src)
        study_data["reference_yaml"] = yaml.safe_dump(ref_dict, sort_keys=False, allow_unicode=True)
        study_data["reference_base_dir"] = str(src.parent)
        return case_spec_from_dict(study_data)

    # Format 2: Standalone study YAML with `reference_case:`
    if raw.get("reference_case"):
        study_data = copy.deepcopy(dict(raw))
        ref_raw = Path(str(study_data["reference_case"]))
        ref_path = ref_raw if ref_raw.is_absolute() else (src.parent / ref_raw).resolve()
        if not ref_path.is_file():
            raise FileNotFoundError(
                f"Reference case YAML not found: '{ref_path}' (declared in '{src}')."
            )
        study_data["reference_case"] = str(ref_path)
        study_data.setdefault("reference_yaml", ref_path.read_text(encoding="utf-8"))
        study_data.setdefault("reference_base_dir", str(ref_path.parent))
        return case_spec_from_dict(study_data)

    # Format 3: Inline SimulationInput `base_config:` or `reference_yaml:`
    return case_spec_from_dict(raw)


def save_case_spec(spec: OptimizationCaseSpec, path: str | Path) -> Path:
    """Write `OptimizationCaseSpec` to a readable YAML file."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(case_spec_to_dict(spec), sort_keys=False, allow_unicode=True)
    dst.write_text(text, encoding="utf-8")
    return dst
