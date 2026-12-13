from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pysubchannel.optimization.case_spec import OptimizationCaseSpec

_APREPRO_RE = re.compile(r"^\{\s*([A-Za-z0-9_.:/\-]+)\s*=\s*([^\}]+?)\s*\}$")
_STD_RE = re.compile(r"^([^\s]+)\s+([^\s]+)$")


@dataclass(frozen=True)
class DakotaEvaluationRequest:
    """Uma avaliação individual lida de um arquivo `params.in` do Dakota."""

    eval_id: str
    variables: dict[str, float]
    asv: tuple[int, ...]
    response_labels: tuple[str, ...]
    dvv: tuple[int, ...]


def _parse_single_block(lines: Sequence[str], default_eval_id: str) -> DakotaEvaluationRequest:
    """Interpreta um bloco de parâmetros do Dakota (formato padrão ou aprepro)."""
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
            # No formato padrão do Dakota: "<valor> <descritor>"
            entries.append((m_std.group(2).strip(), m_std.group(1).strip()))
            continue
        raise ValueError(f"Linha inválida no arquivo params.in do Dakota: {raw!r}")

    if not entries:
        raise ValueError("Bloco de parâmetros vazio no arquivo params.in.")

    idx = 0
    if entries[idx][0].lower() != "variables":
        raise ValueError(
            f"Esperado cabeçalho 'variables' no início do bloco Dakota, recebido {entries[idx]!r}."
        )
    n_vars = int(float(entries[idx][1]))
    idx += 1

    variables: dict[str, float] = {}
    for _ in range(n_vars):
        if idx >= len(entries):
            raise ValueError("Arquivo params.in truncado durante leitura de variáveis.")
        label, val_str = entries[idx]
        variables[label] = float(val_str)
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
                raise ValueError("Arquivo params.in truncado durante leitura de functions/ASV.")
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
    """Lê um arquivo `params.in` do Dakota (suporta formato padrão, aprepro, single e batch)."""
    src = Path(path)
    raw_lines = src.read_text(encoding="utf-8").splitlines()

    # Identifica início de cada bloco ("<N> variables" ou "{ variables = <N> }")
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
        raise ValueError(f"Nenhum bloco 'variables' encontrado em {src}.")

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
    """Escreve `results.out` no formato oficial do Dakota (com emissão estrita de `FAIL`).

    Em `batch_mode=True` (ou quando `len(batch_results) > 1`), separa blocos com linhas `#`
    conforme o protocolo oficial `batch` do Dakota. Usa escrita atômica (`.tmp` + replace).
    """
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
    """Gera conjuntos de pesos normalizados no simplex para o meta-iterador `pareto_set`."""
    if n_obj <= 1:
        return [(1.0,)]
    if n_obj == 2:
        k = max(3, min(n_sets, 15))
        return [(round(1.0 - i / (k - 1), 6), round(i / (k - 1), 6)) for i in range(k)]

    # M >= 3: vértices extremos + baricentro + pares intermediários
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
) -> str:
    """Gera um arquivo de entrada `.in` válido do Dakota a partir de `OptimizationCaseSpec`."""
    mkey = method.strip().lower()
    objs = list(spec.objectives)
    cons = list(spec.constraints)
    env_extra = ""

    if mkey == "lhs":
        method_block = (
            "method\n"
            "  sampling\n"
            "    sample_type lhs\n"
            f"    samples = {max(int(samples), 2)}\n"
            f"    seed = {int(seed)}\n"
        )
    elif mkey == "multidim":
        n_vars = max(len(spec.variables), 1)
        part = max(2, int(round(max(samples, 4) ** (1.0 / n_vars))) - 1)
        parts_str = " ".join(str(part) for _ in spec.variables)
        method_block = f"method\n  multidim_parameter_study\n    partitions = {parts_str}\n"
    elif mkey == "pattern_search":
        method_block = (
            "method\n"
            "  coliny_pattern_search\n"
            f"    max_function_evaluations = {max(int(samples), 10)}\n"
            "    initial_delta = 0.25\n"
            "    threshold_delta = 1.0e-3\n"
        )
    elif mkey == "moga":
        pop = max(8, min(40, max(int(samples) // 3, 8)))
        max_fev = max(int(samples), pop * 2)
        method_block = (
            "method\n"
            "  moga\n"
            f"    seed = {int(seed)}\n"
            f"    population_size = {pop}\n"
            f"    max_function_evaluations = {max_fev}\n"
            "    initialization_type unique_random\n"
            "    crossover_type shuffle_random\n"
            "      num_offspring = 2 num_parents = 2\n"
            "      crossover_rate = 0.8\n"
            "    mutation_type replace_uniform\n"
            "      mutation_rate = 0.1\n"
            "    fitness_type domination_count\n"
            "    replacement_type below_limit = 6\n"
            "      shrinkage_percentage = 0.9\n"
            "    convergence_type metric_tracker\n"
            "      percent_change = 0.05 num_generations = 10\n"
        )
    elif mkey == "pareto_set":
        n_weights = max(5, min(11, max(int(samples) // 8, 5)))
        weight_sets = _generate_pareto_weight_sets(len(objs), n_weights)
        sub_evals = max(8, int(samples) // max(len(weight_sets), 1))
        w_lines = "\n".join("      " + " ".join(f"{w:.4g}" for w in ws) for ws in weight_sets)
        env_extra = "  top_method_pointer = 'PARETO'\n"
        method_block = (
            "method\n"
            "  id_method = 'PARETO'\n"
            "  pareto_set\n"
            "    opt_method_pointer = 'SUB_OPT'\n"
            "    multi_objective_weight_sets =\n"
            f"{w_lines}\n\n"
            "method\n"
            "  id_method = 'SUB_OPT'\n"
            "  coliny_pattern_search\n"
            f"    max_function_evaluations = {sub_evals}\n"
            "    initial_delta = 0.25\n"
            "    threshold_delta = 1.0e-3\n"
        )
    elif mkey == "optpp":
        method_block = (
            "method\n"
            "  optpp_q_newton\n"
            f"    max_iterations = {max(int(samples), 10)}\n"
            "    convergence_tolerance = 1.0e-4\n"
        )
    else:
        raise ValueError(
            f"Método Dakota desconhecido: '{method}'. "
            "Use 'lhs', 'multidim', 'pattern_search', 'moga', 'pareto_set' ou 'optpp'."
        )

    # Bloco de variáveis
    design_vars = [v for v in spec.variables if v.role == "design"]
    uncertain_vars = [v for v in spec.variables if v.role == "uncertain"]
    if mkey == "lhs" and not uncertain_vars and design_vars:
        # Em sampling LHS, usa uniform_uncertain para amostrar os intervalos declarados
        uncertain_vars = design_vars
        design_vars = []
    elif mkey != "lhs" and not design_vars and uncertain_vars:
        design_vars = uncertain_vars
        uncertain_vars = []

    var_lines = ["variables"]
    if design_vars:
        var_lines.append(f"  continuous_design = {len(design_vars)}")
        var_lines.append(
            "    initial_point " + " ".join(f"{v.effective_initial:.6g}" for v in design_vars)
        )
        var_lines.append("    lower_bounds  " + " ".join(f"{v.lower:.6g}" for v in design_vars))
        var_lines.append("    upper_bounds  " + " ".join(f"{v.upper:.6g}" for v in design_vars))
        var_lines.append("    descriptors   " + " ".join(f"'{v.name}'" for v in design_vars))
    if uncertain_vars:
        var_lines.append(f"  uniform_uncertain = {len(uncertain_vars)}")
        var_lines.append("    lower_bounds  " + " ".join(f"{v.lower:.6g}" for v in uncertain_vars))
        var_lines.append("    upper_bounds  " + " ".join(f"{v.upper:.6g}" for v in uncertain_vars))
        var_lines.append("    descriptors   " + " ".join(f"'{v.name}'" for v in uncertain_vars))

    # Bloco de interface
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

    # Bloco de respostas
    resp_lines = ["responses"]
    if mkey in ("lhs", "multidim"):
        resp_lines.append(f"  response_functions = {len(spec.responses)}")
        resp_lines.append("  descriptors " + " ".join(f"'{r.name}'" for r in spec.responses))
    else:
        resp_lines.append(f"  objective_functions = {len(objs)}")
        resp_lines.append("  sense " + " ".join(f"'{r.sense}'" for r in objs))
        if len(objs) >= 2 and mkey in ("pattern_search", "optpp"):
            w_sum = sum(r.weight for r in objs)
            w_str = " ".join(f"{r.weight / w_sum:.6g}" for r in objs)
            resp_lines.append(f"  weights = {w_str}")
        if cons:
            resp_lines.append(f"  nonlinear_inequality_constraints = {len(cons)}")
            lbs = [
                f"{r.lower_bound:.6g}" if r.lower_bound is not None else "-1.0e30" for r in cons
            ]
            ubs = [f"{r.upper_bound:.6g}" if r.upper_bound is not None else "1.0e30" for r in cons]
            resp_lines.append("  lower_bounds " + " ".join(lbs))
            resp_lines.append("  upper_bounds " + " ".join(ubs))
        all_r = [*objs, *cons]
        resp_lines.append("  descriptors " + " ".join(f"'{r.name}'" for r in all_r))

    if mkey == "optpp":
        resp_lines.append("  numerical_gradients")
        resp_lines.append("    method_source dakota")
        resp_lines.append("    interval_type forward")
        resp_lines.append("    fd_step_size = 1.0e-3")
    else:
        resp_lines.append("  no_gradients")
    resp_lines.append("  no_hessians")

    env_block = (
        f"# Deck Dakota gerado automaticamente pelo PySubchannel — estudo: {spec.name}\n"
        "environment\n"
        f"{env_extra}"
        "  tabular_data\n"
        f"    tabular_data_file = '{tabular_file}'\n"
    )

    return "\n".join([env_block, method_block.rstrip(), "\n".join(var_lines), "\n".join(iface_lines), "\n".join(resp_lines)]) + "\n"
