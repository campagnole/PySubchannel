from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

VALID_VARIABLE_ROLES = frozenset({"design", "uncertain"})
VALID_RESPONSE_KINDS = frozenset({"objective", "constraint", "response"})
VALID_SENSES = frozenset({"minimize", "maximize"})
VALID_PARETO_SELECTIONS = frozenset({"utopia", "topsis", "knee", "weighted_sum"})


@dataclass(frozen=True)
class VariableSpec:
    """Especificação de uma variável de projeto ou incerteza mapeada via caminho YAML."""

    name: str
    target: str  # Ex.: "assembly.pitch", "spacer_grids.*.vane_angle_deg", "operating.mass_flux"
    lower: float
    upper: float
    initial: float | None = None
    scale: float = 1.0  # Multiplicador opcional para converter unidade do otimizador para SI
    role: str = "design"  # "design" ou "uncertain"

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("VariableSpec.name não pode ser vazio.")
        if not self.target.strip():
            raise ValueError("VariableSpec.target não pode ser vazio.")
        if not (math.isfinite(self.lower) and math.isfinite(self.upper)):
            raise ValueError(f"Limites da variável '{self.name}' devem ser finitos.")
        if self.lower >= self.upper:
            raise ValueError(
                f"Variável '{self.name}': lower ({self.lower}) deve ser < upper ({self.upper})."
            )
        if not math.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError(f"Variável '{self.name}': scale deve ser > 0.")
        if self.role.strip().lower() not in VALID_VARIABLE_ROLES:
            raise ValueError(
                f"VariableSpec.role inválido: '{self.role}'. Use {sorted(VALID_VARIABLE_ROLES)}."
            )

    @property
    def effective_initial(self) -> float:
        if self.initial is not None:
            return float(self.initial)
        return 0.5 * (self.lower + self.upper)


@dataclass(frozen=True)
class ResponseSpec:
    """Especificação de uma resposta, objetivo ou restrição extraída de `PerformanceReport`."""

    name: str
    metric: str  # Nome do campo em PerformanceReport (ex.: "min_dnbr", "delta_p_core_pa")
    kind: str = "objective"  # "objective", "constraint", "response"
    sense: str = "minimize"  # "minimize" ou "maximize" (para objetivos)
    lower_bound: float | None = None
    upper_bound: float | None = None
    weight: float = 1.0  # Peso relativo (> 0) na seleção do ótimo de compromisso / escalarização

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.metric.strip():
            raise ValueError("ResponseSpec.name e metric não podem ser vazios.")
        if self.kind.strip().lower() not in VALID_RESPONSE_KINDS:
            raise ValueError(
                f"ResponseSpec.kind inválido: '{self.kind}'. Use {sorted(VALID_RESPONSE_KINDS)}."
            )
        if self.sense.strip().lower() not in VALID_SENSES:
            raise ValueError(
                f"ResponseSpec.sense inválido: '{self.sense}'. Use {sorted(VALID_SENSES)}."
            )
        if not math.isfinite(self.weight) or self.weight <= 0.0:
            raise ValueError(
                f"ResponseSpec.weight para '{self.name}' deve ser finito e > 0 (recebido {self.weight})."
            )


@dataclass(frozen=True)
class OptimizationCaseSpec:
    """Especificação completa e serializável (YAML) de um estudo paramétrico/Dakota."""

    name: str
    base_config: dict[str, Any]
    variables: tuple[VariableSpec, ...]
    responses: tuple[ResponseSpec, ...]
    warm_start: bool = True
    log_csv: str | None = None
    log_jsonl: str | None = None
    pareto_selection: str = "utopia"  # "utopia", "topsis", "knee", "weighted_sum"

    def __post_init__(self) -> None:
        if self.pareto_selection.strip().lower() not in VALID_PARETO_SELECTIONS:
            raise ValueError(
                f"OptimizationCaseSpec.pareto_selection inválido: '{self.pareto_selection}'. "
                f"Use {sorted(VALID_PARETO_SELECTIONS)}."
            )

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


def _default_base_config() -> dict[str, Any]:
    return {
        "assembly": {
            "n_rods": 3,
            "pitch": 12.6e-3,
            "rod_diameter": 9.5e-3,
            "height": 3.66,
            "n_z": 16,
            "wall_distance": None,
            "boundary_condition": "symmetry",
            "guide_tube_arrangement": "none",
            "guide_tube_positions": [],
            "guide_tube_diameter": None,
            "decay_superposition": "max",
        },
        "spacer_grids": {
            "preset": "uniform_mv",
            "loss_model": "direct",
            "vane_pattern": "checkerboard_swirl",
            "items": [],
        },
        "operating": {
            "pressure_out": 15.5e6,
            "mass_flux": 3200.0,
            "t_inlet_k": 569.15,
            "q_rod_avg": 24.0e3,
            "axial_profile": "sine",
            "radial_profile": "uniform",
            "hot_rod_factor": 1.35,
            "radial_peaking_factor": 1.30,
            "radial_power_map": None,
        },
        "fluid": {
            "source": "auto",  # "auto", "iapws" ou "analytic"
            "cache_path": None,
        },
        "solver": {
            "max_outer_iter": 250,
            "tol_pressure": 1e-7,
            "tol_enthalpy": 1e-7,
            "relax_axial_flow": 0.6,
            "relax_crossflow": 0.4,
            "relax_pressure": 0.4,
            "beta_mixing": 0.01,
            "k_lateral": 0.5,
            "f_turb_momentum": 0.5,
            "two_phase": True,
            "void_model": "chexal_lellouche",
            "subcooled_boiling": True,
            "subcooled_boiling_model": "bowring",
            "two_phase_mixing_model": "beus",
            "beus_theta_m": 5.0,
            "void_drift_model": "none",
            "void_drift_km": 1.4,
            "chf_model": "epri",
            "epri_cold_wall": False,
            "epri_grid_factor": False,
            "vane_crossflow_mode": "momentum",
        },
        "fuel": {
            "enabled": True,
            "h_gap": 10000.0,
            "n_fuel_rings": 8,
            "n_clad_rings": 3,
        },
        "limits": {
            "dnbr_min": 1.30,
            "t_fuel_centerline_max_k": 2800.0,
            "t_clad_outer_max_k": 650.0,
            "delta_p_max_pa": 300.0e3,
            "max_void_limit": 0.70,
            "max_velocity_m_s": 8.0,
        },
    }


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def case_spec_from_dict(data: Mapping[str, Any]) -> OptimizationCaseSpec:
    """Constrói `OptimizationCaseSpec` a partir de um dicionário carregado de YAML/JSON."""
    name = str(data.get("name", "pysubchannel_study"))
    raw_base = data.get("base_config", {})
    if not isinstance(raw_base, Mapping):
        raise ValueError("Campo 'base_config' deve ser um mapeamento YAML.")
    base_config = _deep_merge(_default_base_config(), raw_base)

    raw_vars = data.get("variables", [])
    if not isinstance(raw_vars, Sequence) or isinstance(raw_vars, (str, bytes)):
        raise ValueError("Campo 'variables' deve ser uma lista.")
    variables = tuple(
        VariableSpec(
            name=str(v["name"]),
            target=str(v["target"]),
            lower=float(v["lower"]),
            upper=float(v["upper"]),
            initial=None if v.get("initial") is None else float(v["initial"]),
            scale=float(v.get("scale", 1.0)),
            role=str(v.get("role", "design")).strip().lower(),
        )
        for v in raw_vars
    )

    raw_resps = data.get("responses", [])
    if not isinstance(raw_resps, Sequence) or isinstance(raw_resps, (str, bytes)):
        raise ValueError("Campo 'responses' deve ser uma lista.")
    responses = tuple(
        ResponseSpec(
            name=str(r["name"]),
            metric=str(r.get("metric", r["name"])),
            kind=str(r.get("kind", "objective")).strip().lower(),
            sense=str(r.get("sense", "minimize")).strip().lower(),
            lower_bound=None if r.get("lower_bound") is None else float(r["lower_bound"]),
            upper_bound=None if r.get("upper_bound") is None else float(r["upper_bound"]),
            weight=float(r.get("weight", 1.0)),
        )
        for r in raw_resps
    )
    if not responses:
        responses = (
            ResponseSpec(name="min_dnbr", metric="min_dnbr", kind="objective", sense="maximize"),
            ResponseSpec(
                name="delta_p_core_pa", metric="delta_p_core_pa", kind="objective", sense="minimize"
            ),
        )

    return OptimizationCaseSpec(
        name=name,
        base_config=base_config,
        variables=variables,
        responses=responses,
        warm_start=bool(data.get("warm_start", True)),
        log_csv=None if data.get("log_csv") in (None, "") else str(data["log_csv"]),
        log_jsonl=None if data.get("log_jsonl") in (None, "") else str(data["log_jsonl"]),
        pareto_selection=str(data.get("pareto_selection", "utopia")).strip().lower(),
    )


def case_spec_to_dict(spec: OptimizationCaseSpec) -> dict[str, Any]:
    """Serializa `OptimizationCaseSpec` para dicionário compatível com YAML/JSON."""
    return {
        "name": spec.name,
        "warm_start": spec.warm_start,
        "pareto_selection": spec.pareto_selection,
        "log_csv": spec.log_csv,
        "log_jsonl": spec.log_jsonl,
        "base_config": copy.deepcopy(spec.base_config),
        "variables": [
            {
                "name": v.name,
                "target": v.target,
                "lower": v.lower,
                "upper": v.upper,
                "initial": v.effective_initial,
                "scale": v.scale,
                "role": v.role,
            }
            for v in spec.variables
        ],
        "responses": [
            {
                "name": r.name,
                "metric": r.metric,
                "kind": r.kind,
                "sense": r.sense,
                "lower_bound": r.lower_bound,
                "upper_bound": r.upper_bound,
                "weight": r.weight,
            }
            for r in spec.responses
        ],
    }


def load_case_spec(path: str | Path) -> OptimizationCaseSpec:
    """Carrega `OptimizationCaseSpec` a partir de um arquivo YAML."""
    src = Path(path)
    raw = yaml.safe_load(src.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Arquivo YAML inválido em {src}: esperado objeto raiz.")
    return case_spec_from_dict(raw)


def save_case_spec(spec: OptimizationCaseSpec, path: str | Path) -> Path:
    """Persiste `OptimizationCaseSpec` em arquivo YAML legível."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(case_spec_to_dict(spec), sort_keys=False, allow_unicode=True)
    dst.write_text(text, encoding="utf-8")
    return dst


def apply_variables_to_config(
    base_config: Mapping[str, Any],
    variables: Sequence[VariableSpec],
    values: Mapping[str, float],
) -> dict[str, Any]:
    """Aplica os valores de variáveis ao `base_config` por caminho pontilhado (com curingas).

    Suporta caminhos diretos (`assembly.pitch`, `operating.mass_flux`, `solver.beta_mixing`,
    `fuel.h_gap`) e caminhos de grade (`spacer_grids.2.z_center`, `spacer_grids.*.vane_angle_deg`,
    `spacer_grids.mv.blockage_ratio`).
    """
    cfg = copy.deepcopy(dict(base_config))
    var_by_name = {v.name: v for v in variables}

    # Prepara lista de overrides de grade para aplicação após expansão de catálogo
    grid_overrides: list[tuple[str, str, float]] = []

    for var_name, raw_val in values.items():
        val = float(raw_val)
        if not math.isfinite(val):
            raise ValueError(f"Valor não finito para variável '{var_name}': {raw_val}.")

        if var_name in var_by_name:
            vspec = var_by_name[var_name]
            target = vspec.target
            val_si = val * vspec.scale
        else:
            # Permite também passar diretamente o caminho pontilhado como chave
            target = var_name
            val_si = val

        parts = [p.strip() for p in target.split(".") if p.strip()]
        if len(parts) < 2:
            raise ValueError(f"Caminho alvo inválido '{target}' para variável '{var_name}'.")

        if parts[0] == "spacer_grids" and len(parts) == 3:
            grid_overrides.append((parts[1], parts[2], val_si))
            continue

        node: Any = cfg
        for key in parts[:-1]:
            if isinstance(node, dict):
                if key not in node:
                    node[key] = {}
                node = node[key]
            elif isinstance(node, list):
                idx = int(key)
                node = node[idx]
            else:
                raise ValueError(f"Não é possível navegar em '{target}' (chave '{key}').")

        leaf = parts[-1]
        if isinstance(node, dict):
            node[leaf] = val_si
        elif isinstance(node, list):
            node[int(leaf)] = val_si
        else:
            raise ValueError(f"Alvo final inválido em '{target}'.")

    if grid_overrides:
        sg_sec = cfg.setdefault("spacer_grids", {})
        sg_sec["_overrides"] = grid_overrides

    return cfg
