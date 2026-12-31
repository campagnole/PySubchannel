from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pysubchannel.optimization.case_spec import (
    VALID_PARETO_SELECTIONS,
    OptimizationCaseSpec,
    ResponseSpec,
)
from pysubchannel.optimization.evaluator import EvaluationRecord


def _objective_canonical_value(raw: float, obj: ResponseSpec) -> float:
    """Transform objective scalar into canonical minimization form."""
    sense = obj.sense.strip().lower()
    if sense == "maximize":
        return -raw
    if sense == "target":
        tv = 0.0 if obj.target_value is None else float(obj.target_value)
        return abs(raw - tv)
    return raw


def _extract_response_value(rec: EvaluationRecord, resp: ResponseSpec) -> float | None:
    """Extract a finite scalar response value from `rec.responses` or `rec.metrics`."""
    raw: float | None = None
    if rec.responses is not None and resp.name in rec.responses:
        raw = float(rec.responses[resp.name])
    elif resp.metric in rec.metrics:
        raw = float(rec.metrics[resp.metric])
    elif resp.name in rec.metrics:
        raw = float(rec.metrics[resp.name])
    if raw is None or not math.isfinite(raw):
        return None
    return raw


def constraint_violation_score(rec: EvaluationRecord, spec: OptimizationCaseSpec) -> float:
    """Compute normalized quadratic violation V(x) >= 0 (DesignLimits + ResponseSpec constraints)."""
    if rec.status != "OK":
        return 1.0e9

    viol = 0.0
    # 1. DesignLimits margins (negative when violated)
    for mkey_name, scale_ref in (
        ("margin_dnbr", 1.0),
        ("margin_t_fuel_k", 100.0),
        ("margin_t_clad_k", 50.0),
        ("margin_delta_p_pa", 1.0e4),
        ("margin_void", 0.1),
        ("margin_velocity_m_s", 1.0),
    ):
        mval = rec.metrics.get(mkey_name, 0.0)
        if math.isfinite(mval) and mval < 0.0:
            viol += (abs(mval) / scale_ref) ** 2

    # 2. Explicit constraints declared in spec.responses (kind == "constraint")
    for c in spec.constraints:
        val = _extract_response_value(rec, c)
        if val is None:
            viol += 1.0e4
            continue
        if c.lower_bound is not None and val < c.lower_bound:
            denom = max(abs(c.lower_bound), 1.0)
            viol += ((c.lower_bound - val) / denom) ** 2
        if c.upper_bound is not None and val > c.upper_bound:
            denom = max(abs(c.upper_bound), 1.0)
            viol += ((val - c.upper_bound) / denom) ** 2

    return float(viol)


def record_is_feasible(rec: EvaluationRecord, spec: OptimizationCaseSpec) -> bool:
    """Check whether `rec` is OK and satisfies both `DesignLimits` and `spec.constraints`."""
    if rec.status != "OK" or not rec.all_constraints_satisfied:
        return False
    for c in spec.constraints:
        val = _extract_response_value(rec, c)
        if val is None:
            return False
        if c.lower_bound is not None and val < c.lower_bound - 1e-12:
            return False
        if c.upper_bound is not None and val > c.upper_bound + 1e-12:
            return False
    return True


def dominates(
    a: np.ndarray,
    b: np.ndarray,
    *,
    viol_a: float = 0.0,
    viol_b: float = 0.0,
    tol: float = 1e-12,
) -> bool:
    """Constrained Pareto dominance (Deb, 2002) in canonical minimization form."""
    feas_a = viol_a <= tol
    feas_b = viol_b <= tol
    if feas_a and not feas_b:
        return True
    if not feas_a and feas_b:
        return False
    if not feas_a and not feas_b:
        return viol_a < viol_b - tol

    # Both feasible: classical Pareto dominance
    no_worse = bool(np.all(a <= b + tol))
    strictly_better = bool(np.any(a < b - tol))
    return no_worse and strictly_better


def non_dominated_sort(
    obj_min: np.ndarray,
    violations: np.ndarray | None = None,
    *,
    tol: float = 1e-12,
) -> list[list[int]]:
    """Deb's non-dominated sorting (NSGA-II) returning index lists per front."""
    n = int(obj_min.shape[0])
    if n == 0:
        return []

    viols = np.zeros(n, dtype=np.float64) if violations is None else np.asarray(violations, dtype=np.float64)
    dominated_by: list[list[int]] = [[] for _ in range(n)]
    dom_count = np.zeros(n, dtype=np.int32)
    fronts: list[list[int]] = [[]]

    for p in range(n):
        vp = float(viols[p])
        ap = obj_min[p]
        for q in range(p + 1, n):
            vq = float(viols[q])
            aq = obj_min[q]
            if dominates(ap, aq, viol_a=vp, viol_b=vq, tol=tol):
                dominated_by[p].append(q)
                dom_count[q] += 1
            elif dominates(aq, ap, viol_a=vq, viol_b=vp, tol=tol):
                dominated_by[q].append(p)
                dom_count[p] += 1

    for p in range(n):
        if dom_count[p] == 0:
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        next_front: list[int] = []
        for p in fronts[i]:
            for q in dominated_by[p]:
                dom_count[q] -= 1
                if dom_count[q] == 0:
                    next_front.append(q)
        i += 1
        if next_front:
            fronts.append(next_front)

    return [f for f in fronts if f]


def crowding_distance(obj_min: np.ndarray, front_indices: Sequence[int]) -> np.ndarray:
    """Deb's crowding distance for diversity preservation."""
    k = len(front_indices)
    if k == 0:
        return np.empty(0, dtype=np.float64)
    if k <= 2:
        return np.full(k, math.inf, dtype=np.float64)

    n_obj = int(obj_min.shape[1])
    dist = np.zeros(k, dtype=np.float64)
    sub = obj_min[list(front_indices), :]

    for m in range(n_obj):
        order = np.argsort(sub[:, m], kind="mergesort")
        dist[order[0]] = math.inf
        dist[order[-1]] = math.inf
        span = float(sub[order[-1], m] - sub[order[0], m])
        if span <= 1e-12:
            continue
        for pos in range(1, k - 1):
            if math.isfinite(dist[order[pos]]):
                dist[order[pos]] += float(sub[order[pos + 1], m] - sub[order[pos - 1], m]) / span
    return dist


def _hypervolume_2d_norm(pts: np.ndarray) -> float:
    """Exact hypervolume in [0, 1]^2 dominated by `pts` relative to nadir (1, 1)."""
    if pts.shape[0] == 0:
        return 0.0
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    sorted_pts = pts[order]
    hv = 0.0
    y_min = 1.0
    n = sorted_pts.shape[0]
    for i in range(n):
        x_cur = float(np.clip(sorted_pts[i, 0], 0.0, 1.0))
        y_cur = float(np.clip(sorted_pts[i, 1], 0.0, 1.0))
        if y_cur < y_min:
            y_min = y_cur
        x_next = float(np.clip(sorted_pts[i + 1, 0], 0.0, 1.0)) if i + 1 < n else 1.0
        if x_next > x_cur:
            hv += (x_next - x_cur) * (1.0 - y_min)
    return float(max(0.0, min(1.0, hv)))


def compute_normalized_hypervolume(norm_pts: np.ndarray) -> float:
    """Dominated hypervolume in the normalized cube [0, 1]^M relative to nadir (1, ..., 1)."""
    n_pts, n_obj = norm_pts.shape
    if n_pts == 0 or n_obj < 2:
        return 0.0
    if n_obj == 2:
        return _hypervolume_2d_norm(norm_pts)
    if n_obj == 3:
        # Exact slicing along the 3rd objective, reducing each slice to exact 2D
        order = np.argsort(norm_pts[:, 2], kind="mergesort")
        pts = np.clip(norm_pts[order], 0.0, 1.0)
        hv = 0.0
        for i in range(n_pts):
            z_cur = float(pts[i, 2])
            z_next = float(pts[i + 1, 2]) if i + 1 < n_pts else 1.0
            if z_next > z_cur + 1e-15:
                hv += (z_next - z_cur) * _hypervolume_2d_norm(pts[: i + 1, :2])
        return float(max(0.0, min(1.0, hv)))

    # M >= 4: fixed deterministic sampling in [0, 1]^M
    rng = np.random.default_rng(0)
    samples = rng.random((4096, n_obj))
    dominated = np.zeros(samples.shape[0], dtype=np.bool_)
    for p in np.clip(norm_pts, 0.0, 1.0):
        dominated |= np.all(p[None, :] <= samples, axis=1)
    return float(np.mean(dominated))


@dataclass(frozen=True)
class ParetoAnalysis:
    """Complete result of the multi-objective analysis (Pareto front + recommended optimum)."""

    objectives: tuple[ResponseSpec, ...]
    front: tuple[EvaluationRecord, ...]
    recommended: EvaluationRecord | None
    selection_method: str
    utopia_point: dict[str, float]
    nadir_point: dict[str, float]
    utopia_distances: dict[str, float]
    selection_scores: dict[str, float]
    hypervolume_norm: float
    uses_infeasible_fallback: bool

    @property
    def front_eval_ids(self) -> tuple[str, ...]:
        return tuple(r.eval_id for r in self.front)

    @property
    def n_front(self) -> int:
        return len(self.front)

    def to_dict(self) -> dict[str, Any]:
        return {
            "objectives": [
                {
                    "name": o.name,
                    "metric": o.metric,
                    "sense": o.sense,
                    "weight": o.weight,
                }
                for o in self.objectives
            ],
            "selection_method": self.selection_method,
            "n_front": len(self.front),
            "front_eval_ids": list(self.front_eval_ids),
            "recommended_eval_id": (
                self.recommended.eval_id if self.recommended is not None else None
            ),
            "utopia_point": dict(self.utopia_point),
            "nadir_point": dict(self.nadir_point),
            "utopia_distances": {k: round(v, 6) for k, v in self.utopia_distances.items()},
            "selection_scores": {k: round(v, 6) for k, v in self.selection_scores.items()},
            "hypervolume_norm": round(self.hypervolume_norm, 6),
            "uses_infeasible_fallback": self.uses_infeasible_fallback,
        }


def compute_pareto_analysis(
    spec: OptimizationCaseSpec,
    records: Sequence[EvaluationRecord],
    *,
    selection_method: str | None = None,
    tol: float = 1e-12,
) -> ParetoAnalysis:
    """Extract the non-dominated Pareto front and identify the compromise optimum."""
    method = (selection_method or spec.pareto_selection or "utopia").strip().lower()
    if method not in VALID_PARETO_SELECTIONS:
        raise ValueError(
            f"Invalid Pareto selection criterion: '{method}'. "
            f"Use {sorted(VALID_PARETO_SELECTIONS)}."
        )

    objectives = spec.objectives
    if not objectives:
        return ParetoAnalysis(
            objectives=(),
            front=(),
            recommended=None,
            selection_method=method,
            utopia_point={},
            nadir_point={},
            utopia_distances={},
            selection_scores={},
            hypervolume_norm=0.0,
            uses_infeasible_fallback=False,
        )

    # Filter valid records with finite values for all objectives
    valid_recs: list[EvaluationRecord] = []
    valid_raw: list[list[float]] = []
    for rec in records:
        if rec.status != "OK":
            continue
        vals: list[float] = []
        ok_all = True
        for obj in objectives:
            v = _extract_response_value(rec, obj)
            if v is None:
                ok_all = False
                break
            vals.append(v)
        if ok_all:
            valid_recs.append(rec)
            valid_raw.append(vals)

    if not valid_recs:
        return ParetoAnalysis(
            objectives=objectives,
            front=(),
            recommended=None,
            selection_method=method,
            utopia_point={},
            nadir_point={},
            utopia_distances={},
            selection_scores={},
            hypervolume_norm=0.0,
            uses_infeasible_fallback=False,
        )

    # Strict feasibility priority (Deb): use only feasible points when >= 1 exists
    feas_mask = [record_is_feasible(r, spec) for r in valid_recs]
    uses_fallback = not any(feas_mask)
    if uses_fallback:
        pool_recs = valid_recs
        pool_raw = np.asarray(valid_raw, dtype=np.float64)
    else:
        pool_recs = [r for r, ok in zip(valid_recs, feas_mask, strict=True) if ok]
        pool_raw = np.asarray(
            [row for row, ok in zip(valid_raw, feas_mask, strict=True) if ok],
            dtype=np.float64,
        )

    pool_min = np.empty_like(pool_raw)
    for m_idx, obj in enumerate(objectives):
        for r_idx in range(pool_raw.shape[0]):
            pool_min[r_idx, m_idx] = _objective_canonical_value(float(pool_raw[r_idx, m_idx]), obj)

    fronts = non_dominated_sort(pool_min, tol=tol)
    front_idx = fronts[0] if fronts else []

    # Deterministically sort the front by the raw 1st objective (ideal for 2D plots)
    front_idx.sort(
        key=lambda idx: (
            tuple(float(pool_raw[idx, m]) for m in range(len(objectives))),
            int(pool_recs[idx].eval_id) if pool_recs[idx].eval_id.isdigit() else 0,
            pool_recs[idx].eval_id,
        )
    )

    front_recs = tuple(pool_recs[idx] for idx in front_idx)
    front_min = pool_min[front_idx, :]

    # Utopia (ideal) and Nadir points on the Pareto front
    u_min = np.min(front_min, axis=0)
    n_min = np.max(front_min, axis=0)
    utopia_point: dict[str, float] = {}
    nadir_point: dict[str, float] = {}
    for m, obj in enumerate(objectives):
        sense = obj.sense.strip().lower()
        if sense == "maximize":
            utopia_point[obj.name] = float(-u_min[m])
            nadir_point[obj.name] = float(-n_min[m])
        elif sense == "target":
            utopia_point[obj.name] = float(obj.target_value) if obj.target_value is not None else float(u_min[m])
            nadir_point[obj.name] = float(n_min[m])
        else:
            utopia_point[obj.name] = float(u_min[m])
            nadir_point[obj.name] = float(n_min[m])

    # Normalize to [0, 1]^M (0 = utopia, 1 = nadir)
    spans = n_min - u_min
    norm_pts = np.zeros_like(front_min)
    for m in range(len(objectives)):
        if spans[m] > 1e-12:
            norm_pts[:, m] = (front_min[:, m] - u_min[m]) / spans[m]
        else:
            norm_pts[:, m] = 0.0

    weights = np.array([obj.weight for obj in objectives], dtype=np.float64)
    w_norm = weights / float(np.sum(weights))

    # Weighted L2 distance to Utopia for all points on the front
    d_plus = np.sqrt(np.sum(w_norm[None, :] * np.square(norm_pts), axis=1))
    d_minus = np.sqrt(np.sum(w_norm[None, :] * np.square(1.0 - norm_pts), axis=1))
    utopia_distances = {
        front_recs[i].eval_id: float(d_plus[i]) for i in range(len(front_recs))
    }

    # Selection criterion for the recommended optimum (smaller score is better for utopia/weighted_sum)
    selection_scores: dict[str, float] = {}
    if len(front_recs) == 1:
        best_pos = 0
        selection_scores[front_recs[0].eval_id] = 0.0
    elif method == "utopia":
        best_pos = int(np.argmin(d_plus))
        selection_scores = dict(utopia_distances)
    elif method == "weighted_sum":
        ws = np.sum(w_norm[None, :] * norm_pts, axis=1)
        best_pos = int(np.argmin(ws))
        selection_scores = {front_recs[i].eval_id: float(ws[i]) for i in range(len(front_recs))}
    elif method == "topsis":
        denom = d_plus + d_minus
        closeness = np.where(denom > 1e-15, d_minus / denom, 1.0)
        best_pos = int(np.argmax(closeness))
        selection_scores = {
            front_recs[i].eval_id: float(closeness[i]) for i in range(len(front_recs))
        }
    else:  # "knee"
        if len(front_recs) >= 3 and len(objectives) >= 2:
            if len(objectives) == 2:
                # Chord connecting the extreme anchor points (min norm_0 and min norm_1)
                idx_a = int(np.argmin(norm_pts[:, 0]))
                idx_b = int(np.argmin(norm_pts[:, 1]))
                pa = norm_pts[idx_a]
                pb = norm_pts[idx_b]
                v = pb - pa
                v_norm = float(np.linalg.norm(v))
                if v_norm > 1e-12:
                    # Signed inward distance (toward utopia (0, 0))
                    # In 2D with pa near (0, 1) and pb near (1, 0), v = (+, -)
                    cross = v[0] * (norm_pts[:, 1] - pa[1]) - v[1] * (norm_pts[:, 0] - pa[0])
                    knee_dist = -cross / v_norm
                else:
                    knee_dist = -d_plus
            else:
                # For M >= 3, distance to the normalized hyperplane sum(f_hat) = 1 toward utopia
                knee_dist = (1.0 - np.sum(norm_pts, axis=1)) / math.sqrt(float(len(objectives)))

            if float(np.max(knee_dist)) > 1e-9:
                best_pos = int(np.argmax(knee_dist))
                selection_scores = {
                    front_recs[i].eval_id: float(knee_dist[i]) for i in range(len(front_recs))
                }
            else:
                best_pos = int(np.argmin(d_plus))
                selection_scores = dict(utopia_distances)
        else:
            best_pos = int(np.argmin(d_plus))
            selection_scores = dict(utopia_distances)

    hv_norm = (
        compute_normalized_hypervolume(norm_pts)
        if (len(objectives) >= 2 and len(front_recs) >= 2)
        else 0.0
    )

    return ParetoAnalysis(
        objectives=objectives,
        front=front_recs,
        recommended=front_recs[best_pos],
        selection_method=method,
        utopia_point=utopia_point,
        nadir_point=nadir_point,
        utopia_distances=utopia_distances,
        selection_scores=selection_scores,
        hypervolume_norm=hv_norm,
        uses_infeasible_fallback=uses_fallback,
    )


def write_pareto_csv(
    path: str | Path,
    spec: OptimizationCaseSpec,
    pareto: ParetoAnalysis,
) -> Path:
    """Export the ordered Pareto front to CSV, marking the recommended optimum."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    var_cols = [v.name for v in spec.variables]
    if not var_cols and pareto.front:
        var_cols = sorted(pareto.front[0].variables.keys())
    obj_cols = [o.name for o in pareto.objectives]
    extra_metrics = [
        m
        for m in (
            "min_dnbr",
            "delta_p_core_pa",
            "pumping_power_w",
            "max_t_clad_outer_k",
            "max_t_fuel_centerline_k",
            "pec_index",
            "f_delta_h",
        )
        if m not in obj_cols
    ]

    header = [
        "eval_id",
        "is_recommended",
        "utopia_distance",
        "selection_score",
        "all_constraints_satisfied",
        *var_cols,
        *obj_cols,
        *extra_metrics,
    ]
    rec_id = pareto.recommended.eval_id if pareto.recommended is not None else None

    with dst.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        for r in pareto.front:
            row: dict[str, Any] = {
                "eval_id": r.eval_id,
                "is_recommended": int(r.eval_id == rec_id),
                "utopia_distance": round(pareto.utopia_distances.get(r.eval_id, 0.0), 6),
                "selection_score": round(pareto.selection_scores.get(r.eval_id, 0.0), 6),
                "all_constraints_satisfied": int(record_is_feasible(r, spec)),
            }
            for vc in var_cols:
                row[vc] = r.variables.get(vc, "")
            for o in pareto.objectives:
                v = _extract_response_value(r, o)
                row[o.name] = "" if v is None else v
            for mc in extra_metrics:
                row[mc] = r.metrics.get(mc, "")
            writer.writerow(row)
    return dst
