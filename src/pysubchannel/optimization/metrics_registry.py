"""Canonical multi-level KPI registry for universal Dakota optimization (Ring 3).

Unifies scalar metrics extracted from:
  - Steady-state thermal-hydraulics (`PerformanceReport`),
  - Implicit transients (`TransientRunResult` envelopes),
  - Multi-scale full cores (`AssemblySummary` hot-assembly & per-assembly KPIs),
  - OpenMC bundle/core/depletion coupling (`OpenMCWorkflowResult` / `OpenMCCoreWorkflowResult`),
  - FMI / preCICE / Serpent / 4-way coupling results and external `metrics.json`,
  - Custom safe AST response expressions (`safe_expr.py`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from pysubchannel.optimization.case_spec import OptimizationCaseSpec, ResponseSpec
from pysubchannel.optimization.safe_expr import evaluate_safe_expression


@dataclass(frozen=True)
class MetricMeta:
    """Metadata describing a canonical optimizable/monitorable KPI."""

    name: str
    label: str
    unit: str
    category: str  # "th_steady" | "transient" | "core" | "neutronics" | "coupling"
    default_sense: str = "minimize"  # "minimize" | "maximize" | "target"
    description: str = ""
    modes: tuple[str, ...] = ("bundle", "core", "psbt")


_METRICS_REGISTRY: tuple[MetricMeta, ...] = (
    # Steady-state TH (PerformanceReport)
    MetricMeta("min_dnbr", "Minimum DNBR", "-", "th_steady", "maximize", "Minimum departure from nucleate boiling ratio."),
    MetricMeta("delta_p_core_pa", "Core Pressure Drop", "Pa", "th_steady", "minimize", "Total mixed inlet-to-outlet pressure drop."),
    MetricMeta("delta_p_friction_pa", "Friction Pressure Drop", "Pa", "th_steady", "minimize", "Mixed friction pressure drop."),
    MetricMeta("pumping_power_w", "Pumping Power", "W", "th_steady", "minimize", "Total hydraulic pumping power."),
    MetricMeta("max_t_fuel_centerline_k", "Max Fuel Centerline Temp", "K", "th_steady", "minimize", "Peak UO2 centerline temperature."),
    MetricMeta("max_t_fuel_doppler_k", "Max Fuel Doppler Temp", "K", "th_steady", "minimize", "Peak effective Doppler fuel temperature."),
    MetricMeta("max_t_clad_outer_k", "Max Clad Outer Temp", "K", "th_steady", "minimize", "Peak cladding outer surface temperature."),
    MetricMeta("max_t_coolant_out_k", "Max Outlet Coolant Temp", "K", "th_steady", "minimize", "Peak subchannel outlet coolant temperature."),
    MetricMeta("max_void_fraction", "Max Void Fraction", "-", "th_steady", "minimize", "Peak vapor void fraction."),
    MetricMeta("max_velocity_m_s", "Max Axial Velocity", "m/s", "th_steady", "minimize", "Peak axial coolant velocity."),
    MetricMeta("avg_velocity_out_m_s", "Avg Outlet Velocity", "m/s", "th_steady", "minimize", "Average outlet axial coolant velocity."),
    MetricMeta("f_delta_h", "Enthalpy Rise Factor F_ΔH", "-", "th_steady", "minimize", "Peak-to-average enthalpy rise factor."),
    MetricMeta("f_q", "Heat Flux Peaking Factor F_Q", "-", "th_steady", "minimize", "Peak-to-average linear heat rate factor."),
    MetricMeta("f_radial_max", "Radial Peaking Factor F_R", "-", "th_steady", "minimize", "Maximum radial peaking factor."),
    MetricMeta("pec_index", "Webb PEC Index", "-", "th_steady", "maximize", "Heat transfer vs. pressure drop PEC figure of merit."),
    MetricMeta("thermal_to_pumping_ratio", "Q / W_pump Ratio", "-", "th_steady", "maximize", "Total thermal power divided by pumping power."),
    MetricMeta("dnbr_per_delta_p_kpa", "DNBR / ΔP [1/kPa]", "1/kPa", "th_steady", "maximize", "Minimum DNBR per kPa of pressure drop."),
    MetricMeta("k_loss_total_avg", "Avg Total Loss Coeff K", "-", "th_steady", "minimize", "Flow-weighted average total loss coefficient."),
    MetricMeta("k_loss_total_hot", "Hot Channel Loss Coeff K", "-", "th_steady", "minimize", "Cumulative loss coefficient in hot channel."),
    MetricMeta("htc_mean_w_m2k", "Mean Convective HTC", "W/(m²·K)", "th_steady", "maximize", "Mean fuel-cladding convective HTC."),
    MetricMeta("total_power_w", "Total Thermal Power", "W", "th_steady", "maximize", "Total thermal power deposited in coolant."),
    MetricMeta("margin_dnbr", "DNBR Safety Margin", "-", "th_steady", "maximize", "min_dnbr - dnbr_min (>= 0 feasible)."),
    MetricMeta("margin_t_fuel_k", "Fuel Temp Margin", "K", "th_steady", "maximize", "t_fuel_max - max_t_fuel_centerline_k."),
    MetricMeta("margin_t_clad_k", "Clad Temp Margin", "K", "th_steady", "maximize", "t_clad_max - max_t_clad_outer_k."),
    MetricMeta("margin_delta_p_pa", "ΔP Margin", "Pa", "th_steady", "maximize", "delta_p_max - delta_p_core_pa."),
    MetricMeta("margin_void", "Void Fraction Margin", "-", "th_steady", "maximize", "max_void_limit - max_void_fraction."),
    MetricMeta("margin_velocity_m_s", "Velocity Margin", "m/s", "th_steady", "maximize", "max_velocity_m_s_limit - max_velocity_m_s."),
    # Transient envelopes
    MetricMeta("transient.min_dnbr_overall", "Transient Min DNBR", "-", "transient", "maximize", "Minimum DNBR across all transient steps."),
    MetricMeta("transient.t_min_dnbr_s", "Time of Min DNBR", "s", "transient", "maximize", "Simulation time when min DNBR occurred."),
    MetricMeta("transient.max_t_clad_overall_k", "Transient Peak Clad Temp", "K", "transient", "minimize", "Peak cladding outer temperature during transient."),
    MetricMeta("transient.max_t_fuel_overall_k", "Transient Peak Fuel Temp", "K", "transient", "minimize", "Peak fuel centerline temperature during transient."),
    MetricMeta("transient.max_t_coolant_overall_k", "Transient Peak Coolant Temp", "K", "transient", "minimize", "Peak coolant temperature during transient."),
    MetricMeta("transient.max_void_overall", "Transient Peak Void", "-", "transient", "minimize", "Peak void fraction during transient."),
    MetricMeta("transient.max_delta_p_pa", "Transient Peak ΔP", "Pa", "transient", "minimize", "Peak core pressure drop during transient."),
    MetricMeta("transient.peak_power_w", "Transient Peak Power", "W", "transient", "minimize", "Peak thermal power during transient."),
    MetricMeta("transient.final_power_w", "Transient Final Power", "W", "transient", "minimize", "Final thermal power at t_end."),
    MetricMeta("transient.n_steps", "Transient Steps", "-", "transient", "minimize", "Number of executed transient time steps."),
    MetricMeta("transient.converged_all", "Transient All Converged", "-", "transient", "maximize", "1.0 if every transient step converged."),
    # Full-core summaries
    MetricMeta("core.n_assemblies", "Core Active Assemblies", "-", "core", "maximize", "Number of active assemblies in core model.", modes=("core",)),
    MetricMeta("core.hot_assembly_t_out_k", "Hot Assembly T_out", "K", "core", "minimize", "Peak assembly outlet coolant temperature.", modes=("core",)),
    MetricMeta("core.hot_assembly_min_dnbr", "Hot Assembly Min DNBR", "-", "core", "maximize", "Minimum DNBR across all assemblies.", modes=("core",)),
    MetricMeta("core.hot_assembly_max_void", "Hot Assembly Max Void", "-", "core", "minimize", "Maximum void fraction across all assemblies.", modes=("core",)),
    MetricMeta("core.max_assembly_peaking", "Max Assembly Power Peaking", "-", "core", "minimize", "Peak-to-average assembly power ratio.", modes=("core",)),
    # Neutronics / OpenMC / Depletion
    MetricMeta("neutronics.k_eff", "Effective Multiplication Factor k_eff", "-", "neutronics", "target", "Coupled neutron multiplication factor."),
    MetricMeta("neutronics.k_eff_std", "k_eff Statistical Uncertainty", "-", "neutronics", "minimize", "1-sigma Monte Carlo uncertainty on k_eff."),
    MetricMeta("neutronics.reactivity_pcm", "Reactivity ρ [pcm]", "pcm", "neutronics", "target", "1e5 * (k_eff - 1) / k_eff."),
    MetricMeta("neutronics.coupling_iterations", "Neutronics Coupling Iterations", "-", "neutronics", "minimize", "Number of N-TH Picard/Aitken iterations."),
    MetricMeta("neutronics.power_conservation_err", "Power Mapping Error", "-", "neutronics", "minimize", "Relative integral power conservation error."),
    MetricMeta("neutronics.f_q_mc", "MC Power Peaking F_Q", "-", "neutronics", "minimize", "3D Monte Carlo power peaking factor."),
    MetricMeta("neutronics.f_radial_mc", "MC Radial Peaking F_R", "-", "neutronics", "minimize", "Radial Monte Carlo power peaking factor."),
    MetricMeta("neutronics.depletion_final_keff", "Depletion EOC k_eff", "-", "neutronics", "target", "Final k_eff at end of depletion cycle."),
    MetricMeta("neutronics.depletion_cycle_burnup_mwd_kg", "Cycle Burnup", "MWd/kgHM", "neutronics", "maximize", "Cumulative burnup at end of depletion."),
    # Generic coupling metrics
    MetricMeta("coupling.iterations", "Coupling Iterations", "-", "coupling", "minimize", "Total outer multiphysics coupling iterations."),
    MetricMeta("coupling.final_residual", "Coupling Final Residual", "-", "coupling", "minimize", "Final normalized coupling residual."),
    MetricMeta("coupling.power_conservation_err", "Coupling Power Error", "-", "coupling", "minimize", "Relative power mapping conservation error."),
    MetricMeta("coupling.mass_conservation_err", "Coupling Mass Error", "-", "coupling", "minimize", "Relative mass balance error."),
    MetricMeta("coupling.energy_conservation_err", "Coupling Energy Error", "-", "coupling", "minimize", "Relative energy balance error."),
)

_METRICS_BY_NAME: dict[str, MetricMeta] = {m.name: m for m in _METRICS_REGISTRY}


def get_known_metric_names() -> frozenset[str]:
    return frozenset(_METRICS_BY_NAME.keys())


def get_metrics_catalog(
    *,
    mode: str | None = None,
    is_transient: bool = False,
    coupling_mode: str = "none",
) -> list[dict[str, Any]]:
    """Return canonical KPI metadata filtered for UI/CLI discovery."""
    cm = (coupling_mode or "none").strip().lower()
    out: list[dict[str, Any]] = []
    for m in _METRICS_REGISTRY:
        if mode is not None and mode not in m.modes:
            continue
        if m.category == "transient" and not is_transient and mode is not None:
            continue
        if m.category == "neutronics" and cm not in ("openmc", "serpent", "four_way") and mode is not None:
            continue
        if m.category == "coupling" and cm == "none" and mode is not None:
            continue
        out.append(
            {
                "name": m.name,
                "label": m.label,
                "unit": m.unit,
                "category": m.category,
                "default_sense": m.default_sense,
                "description": m.description,
                "modes": list(m.modes),
            }
        )
    return out


def _flatten_numeric_dict(data: Mapping[str, Any], prefix: str, out: dict[str, float]) -> None:
    for k, v in data.items():
        full_key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, bool):
            out[full_key] = 1.0 if v else 0.0
        elif isinstance(v, (int, float, np.integer, np.floating)):
            fv = float(v)
            if math.isfinite(fv):
                out[full_key] = fv
        elif isinstance(v, Mapping):
            _flatten_numeric_dict(v, full_key, out)


def extract_all_metrics(
    *,
    report: Any = None,
    transient_result: Any = None,
    assembly_summaries: Sequence[Any] | None = None,
    openmc_result: Any = None,
    coupling_result: Any = None,
    extra_metrics: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Consolidate finite SI float metrics from any combination of run results."""
    flat: dict[str, float] = {}

    if report is not None and hasattr(report, "to_flat_dict"):
        for k, v in report.to_flat_dict().items():
            fv = float(v)
            if math.isfinite(fv):
                flat[str(k)] = fv

    if transient_result is not None:
        ts = transient_result.to_summary_dict() if hasattr(transient_result, "to_summary_dict") else {}
        mapping = {
            "min_dnbr_overall": "transient.min_dnbr_overall",
            "t_min_dnbr_s": "transient.t_min_dnbr_s",
            "max_t_clad_overall_k": "transient.max_t_clad_overall_k",
            "max_t_fuel_overall_k": "transient.max_t_fuel_overall_k",
            "max_t_coolant_overall_k": "transient.max_t_coolant_overall_k",
            "max_void_overall": "transient.max_void_overall",
            "max_delta_p_pa": "transient.max_delta_p_pa",
            "peak_power_w": "transient.peak_power_w",
            "final_power_w": "transient.final_power_w",
            "n_steps": "transient.n_steps",
            "converged_all": "transient.converged_all",
        }
        for src_k, dst_k in mapping.items():
            val = ts.get(src_k)
            if isinstance(val, bool):
                flat[dst_k] = 1.0 if val else 0.0
            elif isinstance(val, (int, float)) and math.isfinite(float(val)):
                flat[dst_k] = float(val)
        # Also pull envelope values directly from records if missing from summary
        recs = getattr(transient_result, "records", None)
        if recs:
            if "transient.max_t_coolant_overall_k" not in flat:
                vals = [float(getattr(r, "max_t_coolant_out_k", math.nan)) for r in recs]
                fin = [v for v in vals if math.isfinite(v)]
                if fin:
                    flat["transient.max_t_coolant_overall_k"] = max(fin)
            if "transient.max_void_overall" not in flat:
                vals = [float(getattr(r, "max_void_fraction", math.nan)) for r in recs]
                fin = [v for v in vals if math.isfinite(v)]
                if fin:
                    flat["transient.max_void_overall"] = max(fin)
            if "transient.max_delta_p_pa" not in flat:
                vals = [float(getattr(r, "delta_p_core_pa", math.nan)) for r in recs]
                fin = [v for v in vals if math.isfinite(v)]
                if fin:
                    flat["transient.max_delta_p_pa"] = max(fin)
            if "transient.peak_power_w" not in flat:
                vals = [float(getattr(r, "total_power_w", math.nan)) for r in recs]
                fin = [v for v in vals if math.isfinite(v)]
                if fin:
                    flat["transient.peak_power_w"] = max(fin)
                    flat["transient.final_power_w"] = fin[-1]

    if assembly_summaries:
        flat["core.n_assemblies"] = float(len(assembly_summaries))
        t_outs = [float(s.t_out_max_k) for s in assembly_summaries if math.isfinite(float(s.t_out_max_k))]
        dnbrs = [float(s.min_dnbr) for s in assembly_summaries if math.isfinite(float(s.min_dnbr)) and float(s.min_dnbr) < 1.0e5]
        voids = [float(s.max_void) for s in assembly_summaries if math.isfinite(float(s.max_void))]
        powers = [float(s.power_w) for s in assembly_summaries if math.isfinite(float(s.power_w))]
        if t_outs:
            flat["core.hot_assembly_t_out_k"] = max(t_outs)
        if dnbrs:
            flat["core.hot_assembly_min_dnbr"] = min(dnbrs)
        if voids:
            flat["core.hot_assembly_max_void"] = max(voids)
        if powers and sum(powers) > 0.0:
            avg_p = sum(powers) / len(powers)
            flat["core.max_assembly_peaking"] = max(powers) / max(avg_p, 1.0e-30)
        for s in assembly_summaries:
            pkey = f"core.assembly.{int(s.ay)},{int(s.ax)}"
            if math.isfinite(float(s.min_dnbr)):
                flat[f"{pkey}.min_dnbr"] = float(s.min_dnbr)
            if math.isfinite(float(s.t_out_max_k)):
                flat[f"{pkey}.t_out_max_k"] = float(s.t_out_max_k)
            if math.isfinite(float(s.max_void)):
                flat[f"{pkey}.max_void"] = float(s.max_void)

    if openmc_result is not None:
        keff = getattr(openmc_result, "k_eff", None)
        if keff is not None and math.isfinite(float(keff)) and float(keff) > 0.0:
            kf = float(keff)
            flat["neutronics.k_eff"] = kf
            flat["neutronics.reactivity_pcm"] = 1.0e5 * (kf - 1.0) / kf
        kstd = getattr(openmc_result, "k_eff_std", None)
        if kstd is not None and math.isfinite(float(kstd)):
            flat["neutronics.k_eff_std"] = float(kstd)
        iters = getattr(openmc_result, "iterations", None)
        if iters is not None:
            flat["neutronics.coupling_iterations"] = float(iters)
            flat["coupling.iterations"] = float(iters)
        p_err = getattr(openmc_result, "power_conservation_err", None)
        if p_err is not None and math.isfinite(float(p_err)):
            flat["neutronics.power_conservation_err"] = float(p_err)
            flat["coupling.power_conservation_err"] = float(p_err)
        m_err = getattr(openmc_result, "mass_conservation_err", None)
        if m_err is not None and math.isfinite(float(m_err)):
            flat["coupling.mass_conservation_err"] = float(m_err)
        e_err = getattr(openmc_result, "energy_conservation_err", None)
        if e_err is not None and math.isfinite(float(e_err)):
            flat["coupling.energy_conservation_err"] = float(e_err)
        summ = getattr(openmc_result, "summary", None) or {}
        if isinstance(summ, Mapping):
            _flatten_numeric_dict(summ, "neutronics", flat)
            for fq_key in ("f_q", "f_q_mc", "neutronics.f_q", "neutronics.f_q_mc"):
                if fq_key in flat and "neutronics.f_q_mc" not in flat:
                    flat["neutronics.f_q_mc"] = flat[fq_key]
            for fr_key in ("f_radial", "f_radial_mc", "neutronics.f_radial", "neutronics.f_radial_mc"):
                if fr_key in flat and "neutronics.f_radial_mc" not in flat:
                    flat["neutronics.f_radial_mc"] = flat[fr_key]
        bhist = getattr(openmc_result, "burnup_history", None) or ()
        if bhist:
            last_b = bhist[-1]
            if isinstance(last_b, Mapping):
                if isinstance(last_b.get("k_eff"), (int, float)):
                    flat["neutronics.depletion_final_keff"] = float(last_b["k_eff"])
                if isinstance(last_b.get("burnup_mwd_kghm"), (int, float)):
                    flat["neutronics.depletion_cycle_burnup_mwd_kg"] = float(last_b["burnup_mwd_kghm"])

    if coupling_result is not None:
        if getattr(coupling_result, "k_eff", None) is not None:
            kf = float(coupling_result.k_eff)
            if math.isfinite(kf) and kf > 0.0:
                flat["neutronics.k_eff"] = kf
                flat["neutronics.reactivity_pcm"] = 1.0e5 * (kf - 1.0) / kf
        if getattr(coupling_result, "k_eff_std", None) is not None:
            flat["neutronics.k_eff_std"] = float(coupling_result.k_eff_std)
        if getattr(coupling_result, "iterations", None) is not None:
            flat["coupling.iterations"] = float(coupling_result.iterations)
        if getattr(coupling_result, "final_residual", None) is not None:
            fr = float(coupling_result.final_residual)
            if math.isfinite(fr):
                flat["coupling.final_residual"] = fr
        for attr in ("power_conservation_err", "mass_conservation_err", "energy_conservation_err"):
            val = getattr(coupling_result, attr, None)
            if val is not None and math.isfinite(float(val)):
                flat[f"coupling.{attr}"] = float(val)

    if extra_metrics:
        _flatten_numeric_dict(extra_metrics, "", flat)

    return flat


def evaluate_response_value(
    resp: ResponseSpec,
    flat_metrics: Mapping[str, float],
    *,
    transform_target: bool = False,
) -> float:
    """Resolve a single `ResponseSpec` value (direct metric or safe expression).

    If `transform_target=True` and `resp.kind == 'objective'` and `resp.sense == 'target'`,
    returns `|raw - target_value|` (canonical value minimized by external Dakota).
    """
    if resp.expression:
        raw = evaluate_safe_expression(resp.expression, flat_metrics)
    else:
        if resp.metric not in flat_metrics:
            raise KeyError(f"Unknown metric requested: '{resp.metric}'.")
        raw = float(flat_metrics[resp.metric])
    if not math.isfinite(raw):
        raise ValueError(f"Non-finite response for '{resp.name}': {raw}.")
    if transform_target and resp.kind == "objective" and resp.sense == "target":
        assert resp.target_value is not None
        return abs(raw - float(resp.target_value))
    return raw


def resolve_responses(
    spec: OptimizationCaseSpec,
    flat_metrics: Mapping[str, float],
    *,
    requested_labels: Sequence[str] | None = None,
    transform_target: bool = False,
) -> dict[str, float]:
    """Extract all requested responses into a finite `name -> float` mapping."""
    resp_by_name = {r.name: r for r in spec.responses}
    requested = list(requested_labels) if requested_labels else [r.name for r in spec.responses]
    out: dict[str, float] = {}
    for key in requested:
        if key in resp_by_name:
            out[key] = evaluate_response_value(
                resp_by_name[key], flat_metrics, transform_target=transform_target
            )
        elif key in flat_metrics:
            val = float(flat_metrics[key])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite response for '{key}': {val}.")
            out[key] = val
        else:
            raise KeyError(f"Unknown metric requested: '{key}'.")
    return out
