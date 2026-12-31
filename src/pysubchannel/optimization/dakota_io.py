from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pysubchannel.optimization.algorithms import (
    enumerate_cartesian_points,
    normalize_method_name,
)
from pysubchannel.optimization.case_spec import (
    AlgorithmConfig,
    OptimizationCaseSpec,
    VariableSpec,
)

_APREPRO_RE = re.compile(r"^\{\s*([A-Za-z0-9_.:/\-]+)\s*=\s*([^\}]+?)\s*\}$")
_STD_RE = re.compile(r"^([^\s]+)\s+([^\s]+)$")


@dataclass(frozen=True)
class DakotaEvaluationRequest:
    """Single evaluation request parsed from a Dakota `params.in` file."""

    eval_id: str
    variables: dict[str, Any]
    asv: tuple[int, ...]
    response_labels: tuple[str, ...]
    dvv: tuple[int, ...]


def _parse_scalar_token(raw_val: str) -> int | float | str:
    """Parse a Dakota variable token preserving floats, ints, and string categories."""
    s = raw_val.strip()
    if (len(s) >= 2) and ((s[0] == "'" and s[-1] == "'") or (s[0] == '"' and s[-1] == '"')):
        return s[1:-1]
    try:
        # Preserve float for tokens with '.' or exponent (backward-compatible with Wave 2 tests)
        if "." in s or "e" in s.lower():
            return float(s)
        return int(s)
    except ValueError:
        try:
            return float(s)
        except ValueError:
            return s


def _parse_single_block(lines: Sequence[str], default_eval_id: str) -> DakotaEvaluationRequest:
    """Parse a single Dakota parameter block (standard or aprepro format)."""
    entries: list[tuple[str, str]] = []
    for raw in lines:
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        m_ap = _APREPRO_RE.match(ln)
        if m_ap:
            entries.append((m_ap.group(1).strip(), m_ap.group(2).strip()))
            continue
        m_std = _STD_RE.match(ln)
        if m_std:
            # In standard Dakota format: "<value> <descriptor>"
            entries.append((m_std.group(2).strip(), m_std.group(1).strip()))
            continue
        raise ValueError(f"Invalid line in Dakota params.in file: {raw!r}")

    if not entries:
        raise ValueError("Empty parameter block in params.in file.")

    idx = 0
    if entries[idx][0].lower() != "variables":
        raise ValueError(
            f"Expected 'variables' header at the start of Dakota block, got {entries[idx]!r}."
        )
    n_vars = int(float(entries[idx][1]))
    idx += 1

    variables: dict[str, Any] = {}
    for _ in range(n_vars):
        if idx >= len(entries):
            raise ValueError("Truncated params.in file while reading variables.")
        label, val_str = entries[idx]
        variables[label] = _parse_scalar_token(val_str)
        idx += 1

    asv: list[int] = []
    response_labels: list[str] = []
    dvv: list[int] = []
    eval_id = default_eval_id

    if idx < len(entries) and entries[idx][0].lower() == "functions":
        n_funcs = int(float(entries[idx][1]))
        idx += 1
        for k in range(n_funcs):
            if idx >= len(entries):
                raise ValueError("Truncated params.in file while reading functions/ASV.")
            raw_key, val_str = entries[idx]
            asv.append(int(float(val_str)))
            if ":" in raw_key:
                response_labels.append(raw_key.split(":", 1)[1].strip())
            else:
                response_labels.append(f"f{k + 1}")
            idx += 1

    if idx < len(entries) and entries[idx][0].lower() == "derivative_variables":
        n_dvv = int(float(entries[idx][1]))
        idx += 1
        for _ in range(n_dvv):
            if idx >= len(entries):
                break
            dvv.append(int(float(entries[idx][1])))
            idx += 1

    while idx < len(entries):
        key_low = entries[idx][0].lower()
        if key_low == "eval_id":
            eval_id = entries[idx][1].strip().strip("'\"")
        idx += 1

    return DakotaEvaluationRequest(
        eval_id=eval_id,
        variables=variables,
        asv=tuple(asv),
        response_labels=tuple(response_labels),
        dvv=tuple(dvv),
    )


def parse_dakota_params(path: str | Path) -> list[DakotaEvaluationRequest]:
    """Read a Dakota `params.in` file (supports standard, aprepro, single, batch, and strings)."""
    src = Path(path)
    raw_lines = src.read_text(encoding="utf-8").splitlines()

    block_starts: list[int] = []
    for i, raw in enumerate(raw_lines):
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        m_ap = _APREPRO_RE.match(ln)
        if m_ap and m_ap.group(1).strip().lower() == "variables":
            block_starts.append(i)
            continue
        m_std = _STD_RE.match(ln)
        if m_std and m_std.group(2).strip().lower() == "variables":
            block_starts.append(i)

    if not block_starts:
        raise ValueError(f"No 'variables' block found in {src}.")

    requests: list[DakotaEvaluationRequest] = []
    for b_idx, start in enumerate(block_starts):
        end = block_starts[b_idx + 1] if b_idx + 1 < len(block_starts) else len(raw_lines)
        requests.append(_parse_single_block(raw_lines[start:end], default_eval_id=str(b_idx + 1)))
    return requests


def write_dakota_results(
    path: str | Path,
    batch_results: Sequence[dict[str, float] | None],
    response_order: Sequence[str] | None = None,
    *,
    batch_mode: bool = False,
) -> Path:
    """Write `results.out` in official Dakota format (with strict `FAIL` emission)."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    is_batch = batch_mode or len(batch_results) > 1

    out_lines: list[str] = []
    for idx, res in enumerate(batch_results, start=1):
        if is_batch:
            out_lines.append(f"# evaluation {idx}")
        if res is None:
            out_lines.append("FAIL")
            continue

        keys = list(response_order) if response_order is not None else list(res.keys())
        block_failed = False
        block_lines: list[str] = []
        for k in keys:
            if k not in res:
                block_failed = True
                break
            v = float(res[k])
            if not math.isfinite(v):
                block_failed = True
                break
            block_lines.append(f"  {v:.12e} {k}")

        if block_failed or not block_lines:
            out_lines.append("FAIL")
        else:
            out_lines.extend(block_lines)

    content = "\n".join(out_lines) + "\n"
    tmp = dst.with_name(f".{dst.name}.tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(dst)
    return dst


def _generate_pareto_weight_sets(n_obj: int, n_sets: int) -> list[tuple[float, ...]]:
    """Generate normalized weight sets on the simplex for the `pareto_set` meta-iterator."""
    if n_obj <= 1:
        return [(1.0,)]
    if n_obj == 2:
        k = max(3, min(n_sets, 15))
        return [(round(1.0 - i / (k - 1), 6), round(i / (k - 1), 6)) for i in range(k)]

    sets: list[tuple[float, ...]] = []
    for i in range(n_obj):
        w = [0.0] * n_obj
        w[i] = 1.0
        sets.append(tuple(w))
    sets.append(tuple(round(1.0 / n_obj, 6) for _ in range(n_obj)))
    for i in range(n_obj):
        for j in range(i + 1, n_obj):
            w = [0.0] * n_obj
            w[i] = 0.5
            w[j] = 0.5
            sets.append(tuple(w))
    return sets[: max(n_obj + 1, n_sets)]


def _format_extra_method_lines(algo: AlgorithmConfig) -> list[str]:
    lines: list[str] = []
    for k, v in algo.extra_keywords:
        if isinstance(v, bool):
            if v:
                lines.append(f"    {k}")
        elif isinstance(v, (list, tuple)):
            lines.append(f"    {k} = " + " ".join(str(x) for x in v))
        else:
            lines.append(f"    {k} = {v}")
    for raw_ln in algo.raw_method_lines:
        s = str(raw_ln).strip()
        if s:
            lines.append(f"    {s}")
    return lines


def _build_variables_block(
    spec: OptimizationCaseSpec,
    mkey: str,
) -> tuple[list[str], list[VariableSpec]]:
    """Build Dakota `variables` block handling continuous, stepped, list, dict & uncertain vars."""
    methods_preferring_int_for_strings = frozenset(
        {"coliny_ea", "coliny_pattern_search", "pareto_set"}
    )
    use_int_for_strings = mkey in methods_preferring_int_for_strings

    cont_design: list[VariableSpec] = []
    disc_range_design: list[VariableSpec] = []
    disc_int_design: list[VariableSpec] = []
    disc_real_design: list[VariableSpec] = []
    disc_str_design: list[VariableSpec] = []
    cont_unc: list[VariableSpec] = []
    norm_unc: list[VariableSpec] = []
    disc_unc_real: list[VariableSpec] = []
    disc_unc_str: list[VariableSpec] = []

    ordered_vars: list[VariableSpec] = []

    for v in spec.variables:
        is_unc = (v.role == "uncertain") or (mkey == "sampling" and v.role == "design")
        if v.is_continuous:
            if is_unc:
                if v.distribution == "normal" and v.mean is not None and v.std_dev is not None:
                    norm_unc.append(v)
                else:
                    cont_unc.append(v)
            else:
                cont_design.append(v)
        elif v.var_type == "stepped":
            lvls = v.discrete_levels()
            if is_unc:
                disc_unc_real.append(v)
            elif (
                lvls
                and all(isinstance(x, int) for x in lvls)
                and v.step is not None
                and abs(v.step - 1.0) < 1e-12
            ):
                disc_range_design.append(v)
            elif lvls and all(isinstance(x, int) for x in lvls):
                disc_int_design.append(v)
            else:
                disc_real_design.append(v)
        elif v.var_type == "list":
            lvls = v.discrete_levels()
            has_str = any(isinstance(x, str) for x in lvls)
            if is_unc:
                (disc_unc_str if has_str else disc_unc_real).append(v)
            elif has_str:
                (disc_int_design if use_int_for_strings else disc_str_design).append(v)
            elif all(isinstance(x, int) and not isinstance(x, bool) for x in lvls):
                disc_int_design.append(v)
            else:
                disc_real_design.append(v)
        else:  # dict / linked
            if is_unc:
                disc_unc_str.append(v)
            elif use_int_for_strings:
                disc_int_design.append(v)
            else:
                disc_str_design.append(v)

    lines = ["variables"]
    if cont_design:
        ordered_vars.extend(cont_design)
        lines.append(f"  continuous_design = {len(cont_design)}")
        lines.append(
            "    initial_point " + " ".join(f"{float(v.effective_initial):.6g}" for v in cont_design)
        )
        lines.append("    lower_bounds  " + " ".join(f"{float(v.lower or 0.0):.6g}" for v in cont_design))
        lines.append("    upper_bounds  " + " ".join(f"{float(v.upper or 1.0):.6g}" for v in cont_design))
        lines.append("    descriptors   " + " ".join(f"'{v.name}'" for v in cont_design))

    if disc_range_design:
        ordered_vars.extend(disc_range_design)
        lines.append(f"  discrete_design_range = {len(disc_range_design)}")
        lines.append(
            "    initial_point " + " ".join(str(int(round(float(v.effective_initial)))) for v in disc_range_design)
        )
        lines.append("    lower_bounds  " + " ".join(str(int(round(float(v.lower or 0.0)))) for v in disc_range_design))
        lines.append("    upper_bounds  " + " ".join(str(int(round(float(v.upper or 1.0)))) for v in disc_range_design))
        lines.append("    descriptors   " + " ".join(f"'{v.name}'" for v in disc_range_design))

    if disc_int_design:
        ordered_vars.extend(disc_int_design)
        lines.append("  discrete_design_set")
        lines.append(f"    integer = {len(disc_int_design)}")
        lines.append("      num_set_values = " + " ".join(str(len(v.discrete_levels())) for v in disc_int_design))
        set_vals: list[str] = []
        inits: list[str] = []
        for v in disc_int_design:
            lvls = v.discrete_levels()
            if v.var_type == "dict" or any(isinstance(x, str) for x in lvls):
                set_vals.extend(str(i) for i in range(len(lvls)))
                inits.append("0")
            else:
                set_vals.extend(str(int(x)) for x in lvls)
                inits.append(str(int(lvls[0])))
        lines.append("      set_values = " + " ".join(set_vals))
        lines.append("      initial_point = " + " ".join(inits))
        lines.append("      descriptors = " + " ".join(f"'{v.name}'" for v in disc_int_design))

    if disc_real_design:
        ordered_vars.extend(disc_real_design)
        lines.append("  discrete_design_set")
        lines.append(f"    real = {len(disc_real_design)}")
        lines.append("      num_set_values = " + " ".join(str(len(v.discrete_levels())) for v in disc_real_design))
        set_vals_r: list[str] = []
        inits_r: list[str] = []
        for v in disc_real_design:
            lvls = v.discrete_levels()
            set_vals_r.extend(f"{float(x):.6g}" for x in lvls)
            inits_r.append(f"{float(lvls[0]):.6g}")
        lines.append("      set_values = " + " ".join(set_vals_r))
        lines.append("      initial_point = " + " ".join(inits_r))
        lines.append("      descriptors = " + " ".join(f"'{v.name}'" for v in disc_real_design))

    if disc_str_design:
        ordered_vars.extend(disc_str_design)
        lines.append("  discrete_design_set")
        lines.append(f"    string = {len(disc_str_design)}")
        lines.append("      num_set_values = " + " ".join(str(len(v.discrete_levels())) for v in disc_str_design))
        set_vals_s: list[str] = []
        inits_s: list[str] = []
        for v in disc_str_design:
            lvls = v.discrete_levels()
            set_vals_s.extend(f"'{x}'" for x in lvls)
            inits_s.append(f"'{lvls[0]}'")
        lines.append("      set_values = " + " ".join(set_vals_s))
        lines.append("      initial_point = " + " ".join(inits_s))
        lines.append("      descriptors = " + " ".join(f"'{v.name}'" for v in disc_str_design))

    if cont_unc:
        ordered_vars.extend(cont_unc)
        lines.append(f"  uniform_uncertain = {len(cont_unc)}")
        lines.append("    lower_bounds  " + " ".join(f"{float(v.lower or 0.0):.6g}" for v in cont_unc))
        lines.append("    upper_bounds  " + " ".join(f"{float(v.upper or 1.0):.6g}" for v in cont_unc))
        lines.append("    descriptors   " + " ".join(f"'{v.name}'" for v in cont_unc))

    if norm_unc:
        ordered_vars.extend(norm_unc)
        lines.append(f"  normal_uncertain = {len(norm_unc)}")
        lines.append("    means         " + " ".join(f"{float(v.mean or 0.0):.6g}" for v in norm_unc))
        lines.append("    std_deviations " + " ".join(f"{float(v.std_dev or 1.0):.6g}" for v in norm_unc))
        lines.append("    descriptors   " + " ".join(f"'{v.name}'" for v in norm_unc))

    if disc_unc_real:
        ordered_vars.extend(disc_unc_real)
        lines.append("  discrete_uncertain_set")
        lines.append(f"    real = {len(disc_unc_real)}")
        lines.append("      num_set_values = " + " ".join(str(len(v.discrete_levels())) for v in disc_unc_real))
        vals_u: list[str] = []
        for v in disc_unc_real:
            vals_u.extend(f"{float(x):.6g}" for x in v.discrete_levels())
        lines.append("      set_values = " + " ".join(vals_u))
        lines.append("      descriptors = " + " ".join(f"'{v.name}'" for v in disc_unc_real))

    if disc_unc_str:
        ordered_vars.extend(disc_unc_str)
        lines.append("  discrete_uncertain_set")
        lines.append(f"    string = {len(disc_unc_str)}")
        lines.append("      num_set_values = " + " ".join(str(len(v.discrete_levels())) for v in disc_unc_str))
        vals_us: list[str] = []
        for v in disc_unc_str:
            vals_us.extend(f"'{x}'" for x in v.discrete_levels())
        lines.append("      set_values = " + " ".join(vals_us))
        lines.append("      descriptors = " + " ".join(f"'{v.name}'" for v in disc_unc_str))

    return lines, ordered_vars


def generate_dakota_deck(
    spec: OptimizationCaseSpec,
    *,
    method: str = "moga",
    samples: int = 20,
    concurrency: int = 1,
    batch: bool = True,
    driver_cmd: str = "pysubchannel-dakota",
    case_file: str = "study.yaml",
    seed: int = 42,
    tabular_file: str = "dakota_tabular.dat",
    algo_config: AlgorithmConfig | None = None,
) -> str:
    """Generate a valid Dakota `.in` input deck from `OptimizationCaseSpec`."""
    algo = algo_config if algo_config is not None else spec.algorithm
    mkey = normalize_method_name(method)
    if mkey == "lhs":
        mkey = "sampling"

    objs = list(spec.objectives)
    cons = list(spec.constraints)
    env_extra = ""
    extra_lines = _format_extra_method_lines(algo)
    eff_samples = max(int(samples), 2)
    eff_seed = int(seed if seed != 42 or algo.seed == 42 else algo.seed)

    var_lines, ordered_vars = _build_variables_block(spec, mkey)

    if mkey == "sampling":
        stype = algo.sample_type if algo.sample_type in ("lhs", "random") else "lhs"
        method_lines = [
            "method",
            "  sampling",
            f"    sample_type {stype}",
            f"    samples = {eff_samples}",
            f"    seed = {eff_seed}",
            *extra_lines,
        ]
    elif mkey == "multidim_parameter_study":
        n_cont = sum(1 for v in spec.variables if v.is_continuous)
        default_part = (
            algo.partitions
            if algo.partitions is not None
            else max(2, int(round(max(eff_samples, 4) ** (1.0 / max(n_cont, 1)))) - 1)
            if n_cont > 0
            else 1
        )
        parts = [
            str(max((v.n_discrete_levels or 2) - 1, 1)) if v.is_discrete else str(default_part)
            for v in ordered_vars
        ]
        method_lines = [
            "method",
            "  multidim_parameter_study",
            f"    partitions = {' '.join(parts) or '1'}",
            *extra_lines,
        ]
    elif mkey == "list_parameter_study":
        if spec.explicit_points:
            pts = spec.explicit_points_list()
        else:
            pts = enumerate_cartesian_points(spec, partitions=algo.partitions, max_points=500)
        flat_vals: list[str] = []
        for pt in pts:
            for v in ordered_vars:
                raw_v = pt.get(v.name, v.effective_initial)
                if isinstance(raw_v, str):
                    flat_vals.append(f"'{raw_v}'")
                elif isinstance(raw_v, (int, float)):
                    flat_vals.append(f"{raw_v:.6g}" if isinstance(raw_v, float) else str(raw_v))
                else:
                    flat_vals.append(f"'{raw_v}'")
        method_lines = [
            "method",
            "  list_parameter_study",
            f"    list_of_points = {' '.join(flat_vals)}",
            *extra_lines,
        ]
    elif mkey == "coliny_pattern_search":
        method_lines = [
            "method",
            "  coliny_pattern_search",
            f"    max_function_evaluations = {max(eff_samples, 10)}",
            f"    initial_delta = {algo.initial_delta:g}",
            f"    threshold_delta = {algo.threshold_delta:g}",
            *extra_lines,
        ]
    elif mkey == "coliny_ea":
        pop = algo.population_size or max(10, min(40, max(eff_samples // 3, 10)))
        max_fev = max(eff_samples, pop * 2)
        method_lines = [
            "method",
            "  coliny_ea",
            f"    seed = {eff_seed}",
            f"    population_size = {pop}",
            f"    max_function_evaluations = {max_fev}",
            f"    crossover_rate = {algo.crossover_rate:g}",
            f"    mutation_rate = {algo.mutation_rate:g}",
            *extra_lines,
        ]
    elif mkey == "moga":
        pop = algo.population_size or max(8, min(40, max(eff_samples // 3, 8)))
        max_fev = max(eff_samples, pop * 2)
        method_lines = [
            "method",
            "  moga",
            f"    seed = {eff_seed}",
            f"    population_size = {pop}",
            f"    max_function_evaluations = {max_fev}",
            "    initialization_type unique_random",
            f"    crossover_type {algo.crossover_type}",
            "      num_offspring = 2 num_parents = 2",
            f"      crossover_rate = {algo.crossover_rate:g}",
            f"    mutation_type {algo.mutation_type}",
            f"      mutation_rate = {algo.mutation_rate:g}",
            f"    fitness_type {algo.fitness_type}",
            f"    replacement_type {algo.replacement_type}",
            "      shrinkage_percentage = 0.9",
            "    convergence_type metric_tracker",
            "      percent_change = 0.05 num_generations = 10",
            *extra_lines,
        ]
    elif mkey == "soga":
        pop = algo.population_size or max(8, min(40, max(eff_samples // 3, 8)))
        max_fev = max(eff_samples, pop * 2)
        soga_fit = algo.fitness_type if algo.fitness_type != "domination_count" else "merit_function"
        soga_rep = algo.replacement_type if algo.replacement_type != "below_limit = 6" else "elitist"
        method_lines = [
            "method",
            "  soga",
            f"    seed = {eff_seed}",
            f"    population_size = {pop}",
            f"    max_function_evaluations = {max_fev}",
            "    initialization_type unique_random",
            f"    crossover_type {algo.crossover_type}",
            "      num_offspring = 2 num_parents = 2",
            f"      crossover_rate = {algo.crossover_rate:g}",
            f"    mutation_type {algo.mutation_type}",
            f"      mutation_rate = {algo.mutation_rate:g}",
            f"    fitness_type {soga_fit}",
            f"    replacement_type {soga_rep}",
            *extra_lines,
        ]
    elif mkey == "pareto_set":
        if algo.weight_sets:
            weight_sets = list(algo.weight_sets)
        else:
            n_weights = max(5, min(11, max(eff_samples // 8, 5)))
            weight_sets = _generate_pareto_weight_sets(len(objs), n_weights)
        sub_evals = max(8, eff_samples // max(len(weight_sets), 1))
        w_lines = ["      " + " ".join(f"{w:.4g}" for w in ws) for ws in weight_sets]
        sub_m = normalize_method_name(algo.sub_method or "coliny_pattern_search")
        env_extra = "  top_method_pointer = 'PARETO'\n"
        method_lines = [
            "method",
            "  id_method = 'PARETO'",
            "  pareto_set",
            "    opt_method_pointer = 'SUB_OPT'",
            "    multi_objective_weight_sets =",
            *w_lines,
            "",
            "method",
            "  id_method = 'SUB_OPT'",
            f"  {sub_m}",
            f"    max_function_evaluations = {sub_evals}",
        ]
        if sub_m == "coliny_pattern_search":
            method_lines.append(f"    initial_delta = {algo.initial_delta:g}")
            method_lines.append(f"    threshold_delta = {algo.threshold_delta:g}")
        method_lines.extend(extra_lines)
    elif mkey == "efficient_global":
        init_s = max(5, min(eff_samples // 2, 2 * max(len(spec.variables), 1) + 1))
        method_lines = [
            "method",
            "  efficient_global",
            f"    initial_samples = {init_s}",
            f"    max_iterations = {max(eff_samples - init_s, 1)}",
            f"    seed = {eff_seed}",
            *extra_lines,
        ]
    elif mkey == "optpp_q_newton":
        max_it = int(algo.max_iterations) if algo.max_iterations else max(eff_samples, 10)
        method_lines = [
            "method",
            "  optpp_q_newton",
            f"    max_iterations = {max_it}",
            f"    convergence_tolerance = {algo.convergence_tolerance:g}",
            *extra_lines,
        ]
    else:
        raise ValueError(
            f"Unknown Dakota method: '{method}'. "
            "Use 'sampling' ('lhs'), 'multidim_parameter_study', 'list_parameter_study', "
            "'coliny_pattern_search', 'coliny_ea', 'moga', 'soga', 'pareto_set', "
            "'efficient_global', or 'optpp_q_newton'."
        )

    # Interface block
    iface_lines = [
        "interface",
        "  fork",
        f"    analysis_driver = '{driver_cmd} --case {case_file}'",
        "    parameters_file = 'params.in'",
        "    results_file    = 'results.out'",
        "    file_tag",
        "    failure_capture recover",
    ]
    if batch:
        iface_lines.append("    batch")
    if concurrency > 1:
        iface_lines.append("  asynchronous")
        iface_lines.append(f"    evaluation_concurrency = {int(concurrency)}")

    # Responses block
    resp_lines = ["responses"]
    if mkey in ("sampling", "multidim_parameter_study", "list_parameter_study"):
        resp_lines.append(f"  response_functions = {len(spec.responses)}")
        resp_lines.append("  descriptors " + " ".join(f"'{r.name}'" for r in spec.responses))
    else:
        resp_lines.append(f"  objective_functions = {len(objs)}")
        # Dakota decks accept only 'minimize'/'maximize'; target objectives are returned as |f - target|
        senses = ["minimize" if r.sense == "target" else r.sense for r in objs]
        resp_lines.append("  sense " + " ".join(f"'{s}'" for s in senses))
        if len(objs) >= 2 and mkey in ("coliny_pattern_search", "optpp_q_newton", "soga", "coliny_ea", "efficient_global"):
            w_sum = sum(r.weight for r in objs)
            w_str = " ".join(f"{r.weight / w_sum:.6g}" for r in objs)
            resp_lines.append(f"  weights = {w_str}")
        if cons:
            resp_lines.append(f"  nonlinear_inequality_constraints = {len(cons)}")
            lbs = [f"{r.lower_bound:.6g}" if r.lower_bound is not None else "-1.0e30" for r in cons]
            ubs = [f"{r.upper_bound:.6g}" if r.upper_bound is not None else "1.0e30" for r in cons]
            resp_lines.append("  lower_bounds " + " ".join(lbs))
            resp_lines.append("  upper_bounds " + " ".join(ubs))
        all_r = [*objs, *cons]
        resp_lines.append("  descriptors " + " ".join(f"'{r.name}'" for r in all_r))

    if mkey == "optpp_q_newton":
        resp_lines.append("  numerical_gradients")
        resp_lines.append("    method_source dakota")
        resp_lines.append("    interval_type forward")
        resp_lines.append(f"    fd_step_size = {algo.fd_step_size:g}")
    else:
        resp_lines.append("  no_gradients")
    resp_lines.append("  no_hessians")

    env_block = (
        f"# Dakota deck auto-generated by PySubchannel — study: {spec.name}\n"
        "environment\n"
        f"{env_extra}"
        "  tabular_data\n"
        f"    tabular_data_file = '{tabular_file}'\n"
    )

    return (
        "\n".join(
            [
                env_block,
                "\n".join(method_lines),
                "\n".join(var_lines),
                "\n".join(iface_lines),
                "\n".join(resp_lines),
            ]
        )
        + "\n"
    )
