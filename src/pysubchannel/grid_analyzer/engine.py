"""Core Spacer Grid Analyzer engine (Ring 3, pure NumPy + stdlib, zero pandas/streamlit)."""

from __future__ import annotations

import csv
import math
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysubchannel.closures.spacer_grids import (
    angle_dependent_sfi_params,
    chun_oh_grid_loss_components,
    cigarini_donne_grid_k,
    ctf_paik_grid_k,
    idelchik_grid_k,
    in_2002_vane_grid_k_components,
    rehme_grid_k,
    yang_chung_mixing_ratio,
    yhl_htc_multiplier,
)
from pysubchannel.core.database import DATA_DIR
from pysubchannel.core.grids import SpacerGridSpec

DEFAULT_DATASET_PATH = DATA_DIR / "spacer_grid_dataset.csv"
DEFAULT_CATALOG_PATH = DATA_DIR / "pwr_spacer_grid_literature_catalog.csv"

RHO_REF = 720.0       # kg/m^3 (PWR nominal ~15.5 MPa, 300 C)
MU_REF = 8.8e-5       # Pa.s
DH_REF = 11.78e-3     # m (standard PWR subchannel hydraulic diameter)
PR_REF = 0.90         # PWR water Prandtl number (~300 C)
H_STRAP_REF = 0.0385  # m

SAT_PROPS: dict[str, tuple[float, float]] = {
    "7.0 MPa (BWR ~286°C)": (740.0, 36.5),
    "12.5 MPa (PWR ~328°C)": (645.0, 74.5),
    "15.5 MPa (PWR ~345°C)": (594.0, 102.0),
}

_FLOAT_COLS = frozenset(
    {
        "vane_angle_deg",
        "blockage_ratio_alpha",
        "vane_projected_area_ratio",
        "projected_area_mm2",
        "pitch_to_diameter",
        "strap_height_mm",
        "reynolds_number",
        "bulk_velocity_m_s",
        "axial_distance_x_Dh",
        "sfi_peak",
        "mixing_decay_rate_k",
        "sfi_local",
        "loss_coefficient_K",
        "pressure_drop_Pa",
        "nu_enhancement_Nu_Nu0",
    }
)

_INT_COLS = frozenset({"reference_year"})

FEATURE_LABELS: dict[str, str] = {
    "vane_angle_deg": "phi",
    "blockage_ratio_alpha": "alpha",
    "alpha_sq": "alpha^2",
    "vane_projected_area_ratio": "Av/Af",
    "vane_tan_phi": "(Av/Af)*tan(phi)",
    "reynolds_number": "Re",
    "pitch_to_diameter": "P/D",
    "axial_distance_x_Dh": "x/Dh",
}

REGRESSION_METHODS: tuple[str, ...] = (
    "Multiple Linear (OLS)",
    "Physics-Guided Coupled Correlation",
    "Ridge Regression (L2 Regularized RSM)",
    "Power-Law (Log-Log)",
    "Exponential Decay (vs x/Dh)",
    "Shifted Exponential Decay (1 + a*exp(-k*x/Dh))",
)


def _to_float_or_none(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _parse_dataset_file(path: Path) -> tuple[dict[str, Any], ...]:
    if not path.is_file():
        raise FileNotFoundError(f"Spacer grid dataset CSV not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for raw_row in reader:
            rec: dict[str, Any] = {}
            for k, v in raw_row.items():
                if k in _FLOAT_COLS:
                    rec[k] = _to_float_or_none(v)
                elif k in _INT_COLS:
                    fv = _to_float_or_none(v)
                    rec[k] = int(round(fv)) if fv is not None else None
                else:
                    rec[k] = (v or "").strip()
            a = rec.get("blockage_ratio_alpha")
            av = rec.get("vane_projected_area_ratio")
            phi = rec.get("vane_angle_deg")
            rec["alpha_sq"] = (a * a) if a is not None else None
            rec["vane_tan_phi"] = (
                (av * math.tan(math.radians(phi))) if (av is not None and phi is not None) else None
            )
            rows.append(rec)
    return tuple(rows)


@lru_cache(maxsize=2)
def _cached_dataset(path_str: str) -> tuple[dict[str, Any], ...]:
    return _parse_dataset_file(Path(path_str))


def load_spacer_grid_dataset(csv_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Load the curated spacer-grid experimental & CFD dataset (1,091 rows, 137 grids)."""
    p = Path(csv_path).resolve() if csv_path is not None else DEFAULT_DATASET_PATH.resolve()
    return [dict(r) for r in _cached_dataset(str(p))]


@lru_cache(maxsize=2)
def _cached_catalog(path_str: str) -> tuple[dict[str, Any], ...]:
    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Literature catalog CSV not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for raw_row in csv.DictReader(fh):
            rec = {str(k): (v or "").strip() for k, v in raw_row.items()}
            yr = _to_float_or_none(rec.get("reference_year"))
            rec["reference_year"] = int(round(yr)) if yr is not None else None  # type: ignore[assignment]
            rows.append(rec)
    return tuple(rows)


def load_literature_catalog(csv_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Load the 28-paper curated PWR spacer grid literature catalog."""
    p = Path(csv_path).resolve() if csv_path is not None else DEFAULT_CATALOG_PATH.resolve()
    return [dict(r) for r in _cached_catalog(str(p))]


def filter_dataset(
    rows: Sequence[Mapping[str, Any]],
    *,
    data_origin: str = "All",
    data_source: str = "All",
    grid_types: Sequence[str] | None = None,
    axial_station: float | None = None,
) -> list[dict[str, Any]]:
    """Filter dataset rows by origin, experimental/CFD source, grid architecture, and x/Dh."""
    gset = set(grid_types) if grid_types else None
    out: list[dict[str, Any]] = []
    for r in rows:
        if data_origin and data_origin != "All" and r.get("data_origin") != data_origin:
            continue
        if data_source and data_source != "All" and r.get("data_source") != data_source:
            continue
        if gset is not None and r.get("grid_type") not in gset:
            continue
        if axial_station is not None:
            xd = r.get("axial_distance_x_Dh")
            if xd is None or abs(float(xd) - float(axial_station)) > 1e-3:
                continue
        out.append(dict(r))
    return out


def list_unique_grids(
    rows: Sequence[Mapping[str, Any]],
    *,
    data_origin: str = "All",
    data_source: str = "All",
    grid_types: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Return one summary record per unique `grid_id` matching the filters."""
    filtered = filter_dataset(
        rows, data_origin=data_origin, data_source=data_source, grid_types=grid_types
    )
    by_id: dict[str, list[dict[str, Any]]] = {}
    for r in filtered:
        gid = str(r.get("grid_id", ""))
        by_id.setdefault(gid, []).append(r)

    out: list[dict[str, Any]] = []
    for gid in sorted(by_id.keys()):
        grp = by_id[gid]
        r0 = grp[0]
        nu_vals = [float(x["nu_enhancement_Nu_Nu0"]) for x in grp if x.get("nu_enhancement_Nu_Nu0") is not None]
        k_vals = [float(x["loss_coefficient_K"]) for x in grp if x.get("loss_coefficient_K") is not None]
        sfi_vals = [float(x["sfi_peak"]) for x in grp if x.get("sfi_peak") is not None]
        dec_vals = [float(x["mixing_decay_rate_k"]) for x in grp if x.get("mixing_decay_rate_k") is not None]
        out.append(
            {
                "grid_id": gid,
                "grid_type": r0.get("grid_type", ""),
                "data_source": r0.get("data_source", ""),
                "method_detail": r0.get("method_detail", ""),
                "data_origin": r0.get("data_origin", ""),
                "reference_authors": r0.get("reference_authors", ""),
                "reference_year": r0.get("reference_year"),
                "reference_title": r0.get("reference_title", ""),
                "reference_doi": r0.get("reference_doi", ""),
                "reference_url": r0.get("reference_url", ""),
                "vane_angle_deg": r0.get("vane_angle_deg", 0.0),
                "blockage_ratio_alpha": r0.get("blockage_ratio_alpha", 0.20),
                "vane_projected_area_ratio": r0.get("vane_projected_area_ratio", 0.0),
                "pitch_to_diameter": r0.get("pitch_to_diameter", 1.326),
                "strap_height_mm": r0.get("strap_height_mm", 38.5),
                "reynolds_number": r0.get("reynolds_number", 250000.0),
                "loss_coefficient_K": k_vals[0] if k_vals else None,
                "sfi_peak": sfi_vals[0] if sfi_vals else None,
                "mixing_decay_rate_k": dec_vals[0] if dec_vals else None,
                "nu_max": round(max(nu_vals), 4) if nu_vals else None,
                "n_stations": len(grp),
            }
        )
    return out


# =============================================================================
# 1. SINGLE-PHASE PRESSURE LOSS MODELS (K_SG)
# =============================================================================


def _k_rehme_classic(alpha: NDArray[np.float64], re: NDArray[np.float64], **_kw: Any) -> NDArray[np.float64]:
    cv = 6.5 * np.power(np.maximum(re, 1e3) / 1e5, -0.08)
    return np.asarray(cv * (alpha * alpha), dtype=np.float64)


def _k_pysubchannel_rehme(alpha: NDArray[np.float64], re: NDArray[np.float64], **_kw: Any) -> NDArray[np.float64]:
    return np.array([rehme_grid_k(float(r), float(a * a)) for a, r in zip(alpha, re, strict=True)], dtype=np.float64)


def _k_idelchik(alpha: NDArray[np.float64], **_kw: Any) -> NDArray[np.float64]:
    return np.array([idelchik_grid_k(float(a)) for a in alpha], dtype=np.float64)


def _k_cigarini_donne(alpha: NDArray[np.float64], re: NDArray[np.float64], **_kw: Any) -> NDArray[np.float64]:
    return np.array([cigarini_donne_grid_k(float(r), float(a)) for a, r in zip(alpha, re, strict=True)], dtype=np.float64)


def _k_schikorr(alpha: NDArray[np.float64], re: NDArray[np.float64], **_kw: Any) -> NDArray[np.float64]:
    re_e = np.maximum(re, 1e3)
    c_sg = 3.5 + 73.14 / np.power(re_e, 0.264) + 2.79e10 / np.power(re_e, 2.79)
    return np.asarray(np.minimum(c_sg * (alpha * alpha), 2.6), dtype=np.float64)


def _k_ctf_paik(alpha: NDArray[np.float64], re: NDArray[np.float64], **_kw: Any) -> NDArray[np.float64]:
    return np.array([ctf_paik_grid_k(float(r), float(a)) for a, r in zip(alpha, re, strict=True)], dtype=np.float64)


def _k_pysubchannel_chun_oh(
    alpha: NDArray[np.float64],
    vane_area_ratio: NDArray[np.float64],
    vane_angle_deg: NDArray[np.float64],
    re: NDArray[np.float64],
    strap_height_mm: NDArray[np.float64],
    **_kw: Any,
) -> NDArray[np.float64]:
    out = np.empty(alpha.shape[0], dtype=np.float64)
    for i in range(alpha.shape[0]):
        a = min(max(float(alpha[i]), 0.0), 0.85)
        av = max(float(vane_area_ratio[i]), 0.0)
        phi = max(float(vane_angle_deg[i]), 0.0)
        h_m = max(float(strap_height_mm[i]), 5.0) * 1e-3
        k_fs = 0.90 * a / ((1.0 - a) ** 2) if a > 0.0 else 0.0
        af_a0 = a * (2.0 * h_m / 0.48e-3)
        k_fv = (1.17 * av) if (phi > 0.0 and av > 0.0) else 0.0
        comps = chun_oh_grid_loss_components(float(re[i]), DH_REF, h_m, a, k_fs, 0.0, af_a0, k_fv)
        out[i] = float(comps[0] + comps[1] + comps[2] + comps[3])
    return out


def _k_pysubchannel_in_reynolds(
    alpha: NDArray[np.float64],
    vane_area_ratio: NDArray[np.float64],
    vane_angle_deg: NDArray[np.float64],
    re: NDArray[np.float64],
    strap_height_mm: NDArray[np.float64],
    **_kw: Any,
) -> NDArray[np.float64]:
    out = np.empty(alpha.shape[0], dtype=np.float64)
    for i in range(alpha.shape[0]):
        a = min(max(float(alpha[i]), 0.0), 0.85)
        av = max(float(vane_area_ratio[i]), 0.0)
        phi = max(float(vane_angle_deg[i]), 0.0)
        h_m = max(float(strap_height_mm[i]), 5.0) * 1e-3
        af_a0 = a * (2.0 * h_m / 0.48e-3)
        k_fv = (0.72 * av) if (phi > 0.0 and av > 0.0) else 0.0
        comps = chun_oh_grid_loss_components(float(re[i]), DH_REF, h_m, a, 0.0, 1.0, af_a0, k_fv)
        out[i] = float(comps[0] + comps[1] + comps[2] + comps[3])
    return out


def _k_in_2002_vane(
    alpha: NDArray[np.float64],
    vane_area_ratio: NDArray[np.float64],
    vane_angle_deg: NDArray[np.float64],
    re: NDArray[np.float64],
    strap_height_mm: NDArray[np.float64],
    **_kw: Any,
) -> NDArray[np.float64]:
    out = np.empty(alpha.shape[0], dtype=np.float64)
    for i in range(alpha.shape[0]):
        a = min(max(float(alpha[i]), 0.0), 0.85)
        av = max(float(vane_area_ratio[i]), 0.0)
        phi_r = math.radians(max(float(vane_angle_deg[i]), 0.0))
        h_m = max(float(strap_height_mm[i]), 5.0) * 1e-3
        comps = in_2002_vane_grid_k_components(float(re[i]), DH_REF, h_m, a, av, phi_r)
        out[i] = float(comps[0] + comps[1] + comps[2] + comps[3])
    return out


def _k_lee_split(re: NDArray[np.float64], **_kw: Any) -> NDArray[np.float64]:
    return np.asarray(2.492 * np.power(np.maximum(re, 1e3), -0.0832), dtype=np.float64)


def _k_frontiers_split(re: NDArray[np.float64], **_kw: Any) -> NDArray[np.float64]:
    return np.asarray(10.43 * np.power(np.maximum(re, 1e3), -0.217), dtype=np.float64)


SP_PRESSURE_MODELS: dict[str, Callable[..., NDArray[np.float64]]] = {
    "Chun & Oh (1998) [PySubchannel]": _k_pysubchannel_chun_oh,
    "In et al. (2002) Re-Form [PySubchannel]": _k_pysubchannel_in_reynolds,
    "In et al. (2002) Vaned [PySubchannel]": _k_in_2002_vane,
    "Rehme (1973) [PySubchannel]": _k_pysubchannel_rehme,
    "Rehme (1973) Simplified": _k_rehme_classic,
    "Idel'chik (1986)": _k_idelchik,
    "Cigarini-Donne (1988)": _k_cigarini_donne,
    "Schikorr (2010)": _k_schikorr,
    "CTF / Paik": _k_ctf_paik,
    "Lee et al. (2012) [Split]": _k_lee_split,
    "Frontiers (2021) [Split]": _k_frontiers_split,
}

# Maps analyzer pressure-loss model display names to PySubchannel `loss_model` + `chun_oh_form_mode`
ANALYZER_TO_PYSUBCHANNEL_LOSS: dict[str, tuple[str, str]] = {
    "Chun & Oh (1998) [PySubchannel]": ("chun_oh_in", "component_sum"),
    "In et al. (2002) Re-Form [PySubchannel]": ("chun_oh_in", "in_reynolds"),
    "In et al. (2002) Vaned [PySubchannel]": ("in_2002_vane", "component_sum"),
    "Rehme (1973) [PySubchannel]": ("rehme", "component_sum"),
    "Rehme (1973) Simplified": ("rehme", "component_sum"),
    "Idel'chik (1986)": ("idelchik", "component_sum"),
    "Cigarini-Donne (1988)": ("cigarini_donne", "component_sum"),
    "Schikorr (2010)": ("cigarini_donne", "component_sum"),
    "CTF / Paik": ("ctf_paik", "component_sum"),
}


# =============================================================================
# 2. HEAT TRANSFER ENHANCEMENT MODELS (Nu/Nu0)
# =============================================================================


def _nu_yhl_plain(alpha: NDArray[np.float64], x_dh: NDArray[np.float64], **_kw: Any) -> NDArray[np.float64]:
    return np.asarray(1.0 + 5.55 * (alpha * alpha) * np.exp(-0.13 * x_dh), dtype=np.float64)


def _nu_yhl_pysubchannel(
    alpha: NDArray[np.float64],
    vane_area_ratio: NDArray[np.float64],
    vane_angle_deg: NDArray[np.float64],
    x_dh: NDArray[np.float64],
    **_kw: Any,
) -> NDArray[np.float64]:
    return np.array(
        [
            yhl_htc_multiplier(float(xd) * DH_REF, DH_REF, float(a), float(av), math.radians(max(float(p), 0.0)))
            for a, av, p, xd in zip(alpha, vane_area_ratio, vane_angle_deg, x_dh, strict=True)
        ],
        dtype=np.float64,
    )


def _nu_yhl_vaned_lit(
    alpha: NDArray[np.float64],
    vane_area_ratio: NDArray[np.float64],
    vane_angle_deg: NDArray[np.float64],
    x_dh: NDArray[np.float64],
    **_kw: Any,
) -> NDArray[np.float64]:
    term_grid = _nu_yhl_plain(alpha, x_dh)
    phi_r = np.radians(np.maximum(vane_angle_deg, 0.0))
    a_eff = (np.maximum(vane_area_ratio, 0.0) / 0.22) * 0.78
    term_vane = np.power(1.0 + (a_eff * a_eff) * (np.tan(phi_r) ** 2) * np.exp(-0.034 * x_dh), 0.4)
    return np.asarray(term_grid * term_vane, dtype=np.float64)


def _nu_holloway(
    alpha: NDArray[np.float64],
    vane_area_ratio: NDArray[np.float64],
    vane_angle_deg: NDArray[np.float64],
    x_dh: NDArray[np.float64],
    **_kw: Any,
) -> NDArray[np.float64]:
    phi_r = np.radians(np.maximum(vane_angle_deg, 0.0))
    return np.asarray(
        1.0 + (6.5 * (alpha * alpha) + 0.85 * np.maximum(vane_area_ratio, 0.0) * np.tan(phi_r)) * np.exp(-0.115 * x_dh),
        dtype=np.float64,
    )


def _nu_miller_re(
    alpha: NDArray[np.float64],
    vane_area_ratio: NDArray[np.float64],
    vane_angle_deg: NDArray[np.float64],
    re: NDArray[np.float64],
    x_dh: NDArray[np.float64],
    **_kw: Any,
) -> NDArray[np.float64]:
    phi_r = np.radians(np.maximum(vane_angle_deg, 0.0))
    re_factor = np.power(np.maximum(re, 1e3) / 250000.0, -0.045)
    term_grid = 1.0 + 5.55 * (alpha * alpha) * re_factor * np.exp(-0.13 * x_dh)
    a_eff = (np.maximum(vane_area_ratio, 0.0) / 0.22) * 0.78
    term_vane = np.power(1.0 + (a_eff * a_eff) * (np.tan(phi_r) ** 2) * np.exp(-0.034 * x_dh), 0.4)
    return np.asarray(term_grid * term_vane, dtype=np.float64)


SP_HEAT_TRANSFER_MODELS: dict[str, Callable[..., NDArray[np.float64]]] = {
    "YHL (1982) Mixing Vane [Lit]": _nu_yhl_vaned_lit,
    "YHL (1982) [PySubchannel]": _nu_yhl_pysubchannel,
    "YHL (1982) Plain Grid": _nu_yhl_plain,
    "Holloway et al. (2004) [Swirl]": _nu_holloway,
    "Miller-Cheung-Bajorek (2013)": _nu_miller_re,
}


# =============================================================================
# 3. MIXING / SECONDARY FLOW INTENSITY (SFI) DECAY MODELS
# =============================================================================


def _sfi_angle_dependent(
    vane_angle_deg: NDArray[np.float64],
    alpha: NDArray[np.float64],
    x_dh: NDArray[np.float64],
    **_kw: Any,
) -> NDArray[np.float64]:
    out = np.empty(x_dh.shape[0], dtype=np.float64)
    for i in range(x_dh.shape[0]):
        ang = float(vane_angle_deg[i])
        sfi0, k_dec = angle_dependent_sfi_params(ang, float(alpha[i]), ang > 0.1)
        xd = max(0.0, float(x_dh[i]) - 0.5)
        out[i] = sfi0 * math.exp(-k_dec * xd)
    return out


def _sfi_busco_xiong(x_dh: NDArray[np.float64], **_kw: Any) -> NDArray[np.float64]:
    xd = np.maximum(0.0, x_dh - 0.5)
    return np.asarray(0.36 * np.exp(-0.113 * xd), dtype=np.float64)


def _sfi_frontiers_type_a(x_dh: NDArray[np.float64], **_kw: Any) -> NDArray[np.float64]:
    xd = np.maximum(0.0, x_dh - 0.5)
    return np.asarray(0.38 * np.exp(-0.076 * xd), dtype=np.float64)


def _sfi_no_vane(x_dh: NDArray[np.float64], **_kw: Any) -> NDArray[np.float64]:
    xd = np.maximum(0.0, x_dh - 0.5)
    return np.asarray(0.045 * np.exp(-0.29 * xd), dtype=np.float64)


def _sfi_yang_chung_scaled(x_dh: NDArray[np.float64], **_kw: Any) -> NDArray[np.float64]:
    # Normalized Yang & Chung (1996b) decay curve scaled to nominal 0.22 peak
    out = np.empty(x_dh.shape[0], dtype=np.float64)
    r0 = max(yang_chung_mixing_ratio(0.0, DH_REF) - 1.0, 1e-6)
    for i in range(x_dh.shape[0]):
        dz = max(0.0, float(x_dh[i]) - 0.5) * DH_REF
        out[i] = 0.22 * ((yang_chung_mixing_ratio(dz, DH_REF) - 1.0) / r0)
    return out


SP_SFI_MODELS: dict[str, Callable[..., NDArray[np.float64]]] = {
    "Angle-Dependent (Tas-Koehler) [PySubchannel]": _sfi_angle_dependent,
    "Busco-Hassan / Xiong (2018/2020)": _sfi_busco_xiong,
    "Frontiers Type-A Slow Decay": _sfi_frontiers_type_a,
    "Yang & Chung (1996b) [PySubchannel]": _sfi_yang_chung_scaled,
    "No-Vane Structural Baseline": _sfi_no_vane,
}


# =============================================================================
# 4. TWO-PHASE MULTIPLIERS
# =============================================================================


def phi2_mendler_hem(x: NDArray[np.float64], rho_l: float, rho_v: float) -> NDArray[np.float64]:
    return np.asarray(1.0 + x * ((rho_l / rho_v) - 1.0), dtype=np.float64)


def phi2_romie(x: NDArray[np.float64], rho_l: float, rho_v: float, slip: float = 1.2) -> NDArray[np.float64]:
    xc = np.clip(x, 0.0, 0.999)
    alpha_v = np.where(
        xc <= 1e-9,
        0.0,
        1.0 / (1.0 + ((1.0 - xc) / np.maximum(xc, 1e-9)) * (rho_v / rho_l) * slip),
    )
    term_v = np.where(xc <= 1e-9, 0.0, (rho_l / rho_v) * (xc * xc) / np.maximum(alpha_v, 1e-9))
    term_l = ((1.0 - xc) ** 2) / np.maximum(1.0 - alpha_v, 1e-9)
    return np.asarray(term_v + term_l, dtype=np.float64)


def phi2_beattie(x: NDArray[np.float64], rho_l: float, rho_v: float) -> NDArray[np.float64]:
    dr = rho_l / rho_v
    return np.asarray(
        np.power(1.0 + x * (dr - 1.0), 0.8) * np.power(1.0 + x * (3.5 * dr - 1.0), 0.2),
        dtype=np.float64,
    )


def phi2_chisholm(x: NDArray[np.float64], rho_l: float, rho_v: float, b_param: float = 1.5) -> NDArray[np.float64]:
    dr = rho_l / rho_v
    return np.asarray(1.0 + (dr - 1.0) * (b_param * x * (1.0 - x) + (x * x)), dtype=np.float64)


# =============================================================================
# 5. BENCHMARKING, PARETO ENVELOPE & GRID A-VS-B PROFILER
# =============================================================================


def benchmark_models(
    rows: Sequence[Mapping[str, Any]],
    category: str = "Pressure Loss (K_SG)",
    selected_models: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Benchmark literature & PySubchannel models against filtered experimental/CFD rows."""
    if category == "Pressure Loss (K_SG)":
        model_dict = SP_PRESSURE_MODELS
        y_col = "loss_coefficient_K"
    elif category == "Heat Transfer (Nu/Nu0)":
        model_dict = SP_HEAT_TRANSFER_MODELS
        y_col = "nu_enhancement_Nu_Nu0"
    elif category == "Mixing Decay (SFI)":
        model_dict = SP_SFI_MODELS
        y_col = "sfi_local"
    else:
        raise ValueError(f"Unknown benchmark category: '{category}'.")

    valid = [r for r in rows if r.get(y_col) is not None]
    if category == "Pressure Loss (K_SG)":
        # Deduplicate per grid_id for pressure loss so each grid has equal weight
        seen: set[str] = set()
        dedup: list[Mapping[str, Any]] = []
        for r in valid:
            gid = str(r.get("grid_id", ""))
            if gid not in seen:
                seen.add(gid)
                dedup.append(r)
        valid = dedup

    if not valid:
        return {"category": category, "n_points": 0, "metrics": [], "parity": {}}

    models = list(selected_models) if selected_models else list(model_dict.keys())
    kw = {
        "alpha": np.array([float(r.get("blockage_ratio_alpha") or 0.2) for r in valid], dtype=np.float64),
        "vane_area_ratio": np.array([float(r.get("vane_projected_area_ratio") or 0.0) for r in valid], dtype=np.float64),
        "vane_angle_deg": np.array([float(r.get("vane_angle_deg") or 0.0) for r in valid], dtype=np.float64),
        "re": np.array([float(r.get("reynolds_number") or 250000.0) for r in valid], dtype=np.float64),
        "x_dh": np.array([float(r.get("axial_distance_x_Dh") or 4.0) for r in valid], dtype=np.float64),
        "strap_height_mm": np.array([float(r.get("strap_height_mm") or 38.5) for r in valid], dtype=np.float64),
    }
    y_true = np.array([float(r[y_col]) for r in valid], dtype=np.float64)
    grid_ids = [str(r.get("grid_id", "")) for r in valid]
    sources = [str(r.get("data_source", "")) for r in valid]

    metrics: list[dict[str, Any]] = []
    parity: dict[str, list[dict[str, Any]]] = {}
    ss_tot = float(np.sum((y_true - float(np.mean(y_true))) ** 2))

    for m_name in models:
        fn = model_dict.get(m_name)
        if fn is None:
            continue
        y_pred = np.asarray(fn(**kw), dtype=np.float64)
        err = y_pred - y_true
        rmse = float(np.sqrt(np.mean(err * err)))
        mae = float(np.mean(np.abs(err)))
        rel = err / np.maximum(np.abs(y_true), 1e-6)
        mape = float(np.mean(np.abs(rel)) * 100.0)
        bias = float(np.mean(rel) * 100.0)
        within_15 = float(np.mean(np.abs(rel) <= 0.15) * 100.0)
        r2 = float(1.0 - float(np.sum(err * err)) / ss_tot) if ss_tot > 0.0 else 0.0
        metrics.append(
            {
                "Model": m_name,
                "Category": category,
                "N": int(len(y_true)),
                "RMSE": round(rmse, 4),
                "MAE": round(mae, 4),
                "MAPE_%": round(mape, 2),
                "Bias_%": round(bias, 2),
                "Within_15%": round(within_15, 1),
                "R2": round(r2, 4),
            }
        )
        parity[m_name] = [
            {
                "grid_id": grid_ids[i],
                "data_source": sources[i],
                "y_true": round(float(y_true[i]), 5),
                "y_pred": round(float(y_pred[i]), 5),
            }
            for i in range(len(y_true))
        ]

    metrics.sort(key=lambda m: float(m["RMSE"]))
    return {"category": category, "n_points": int(len(y_true)), "metrics": metrics, "parity": parity}


def compute_pareto_envelope(
    rows: Sequence[Mapping[str, Any]],
    *,
    x_col: str = "loss_coefficient_K",
    y_col: str = "nu_enhancement_Nu_Nu0",
    axial_station: float | None = 4.0,
) -> dict[str, Any]:
    """Extract scatter points and non-dominated Pareto frontier (minimize K, maximize Nu/Nu0)."""
    filt = filter_dataset(rows, axial_station=axial_station) if axial_station is not None else [dict(r) for r in rows]
    clean = [r for r in filt if r.get(x_col) is not None and r.get(y_col) is not None]
    if not clean:
        return {"points": [], "pareto": []}

    clean.sort(key=lambda r: float(r[x_col]))
    pareto: list[dict[str, Any]] = []
    max_y = -math.inf
    for r in clean:
        xv = float(r[x_col])
        yv = float(r[y_col])
        k_val = float(r["loss_coefficient_K"]) if r.get("loss_coefficient_K") is not None else xv
        pec = yv / ((max(k_val, 1e-4) / 0.60) ** (1.0 / 3.0))
        r_out = {
            "grid_id": r.get("grid_id", ""),
            "grid_type": r.get("grid_type", ""),
            "data_source": r.get("data_source", ""),
            "data_origin": r.get("data_origin", ""),
            "reference_authors": r.get("reference_authors", ""),
            "reference_year": r.get("reference_year"),
            "vane_angle_deg": r.get("vane_angle_deg"),
            "blockage_ratio_alpha": r.get("blockage_ratio_alpha"),
            "vane_projected_area_ratio": r.get("vane_projected_area_ratio"),
            "x": round(xv, 5),
            "y": round(yv, 5),
            "PEC": round(pec, 4),
        }
        if yv > max_y:
            pareto.append(r_out)
            max_y = yv

    points = [
        {
            "grid_id": r.get("grid_id", ""),
            "grid_type": r.get("grid_type", ""),
            "data_source": r.get("data_source", ""),
            "x": round(float(r[x_col]), 5),
            "y": round(float(r[y_col]), 5),
        }
        for r in clean
    ]
    return {"points": points, "pareto": pareto}


def evaluate_grid_profile(
    spec: Mapping[str, Any],
    dataset_rows: Sequence[Mapping[str, Any]] | None = None,
    *,
    k_model_name: str = "Chun & Oh (1998) [PySubchannel]",
    re_op: float = 250000.0,
    sat_press_key: str = "15.5 MPa (PWR ~345°C)",
    flow_quality_x: float = 0.15,
    slip_ratio: float = 1.2,
    chisholm_b: float = 1.5,
) -> dict[str, Any]:
    """Evaluate a spacer-grid geometry across K(Re), 4-component drag, Nu/Nu0, SFI, and 2-phase ΔP."""
    alpha = min(max(float(spec.get("blockage_ratio_alpha", 0.24)), 0.01), 0.85)
    phi_deg = max(float(spec.get("vane_angle_deg", 0.0)), 0.0)
    av = max(float(spec.get("vane_projected_area_ratio", 0.0)), 0.0)
    has_vanes = bool(spec.get("has_vanes", phi_deg > 0.1 and av > 0.0))
    if not has_vanes:
        phi_deg = 0.0
        av = 0.0
    h_mm = max(float(spec.get("strap_height_mm", 38.5)), 5.0)
    t_s_mm = float(spec.get("strap_thickness_mm", 0.45))
    pd_r = float(spec.get("pitch_to_diameter", 1.326))
    gid = spec.get("grid_id")
    label = str(spec.get("label", gid or "Custom Grid"))

    ds_rows: list[dict[str, Any]] = []
    if gid and dataset_rows:
        cand = [dict(r) for r in dataset_rows if r.get("grid_id") == gid]
        cand.sort(key=lambda r: float(r.get("axial_distance_x_Dh") or 0.0))
        if cand:
            r0 = cand[0]
            if (
                abs(float(r0.get("vane_angle_deg") or 0.0) - phi_deg) < 0.05
                and abs(float(r0.get("blockage_ratio_alpha") or 0.0) - alpha) < 0.002
                and abs(float(r0.get("vane_projected_area_ratio") or 0.0) - av) < 0.002
            ):
                ds_rows = cand

    re_arr = np.linspace(20000.0, 480000.0, 48, dtype=np.float64)
    x_dh_arr = np.linspace(0.5, 30.0, 60, dtype=np.float64)
    x_q_arr = np.linspace(0.0, 0.50, 51, dtype=np.float64)

    fn_k = SP_PRESSURE_MODELS.get(k_model_name, _k_pysubchannel_chun_oh)

    def _eval_k_vec(re_vec: NDArray[np.float64]) -> NDArray[np.float64]:
        n = re_vec.shape[0]
        return fn_k(
            alpha=np.full(n, alpha, dtype=np.float64),
            vane_area_ratio=np.full(n, av, dtype=np.float64),
            vane_angle_deg=np.full(n, phi_deg, dtype=np.float64),
            re=re_vec,
            strap_height_mm=np.full(n, h_mm, dtype=np.float64),
        )

    k_curve = _eval_k_vec(re_arr)
    k_op = float(_eval_k_vec(np.array([re_op], dtype=np.float64))[0])

    # 4-component mechanistic breakdown (Chun & Oh 1998 or In et al. 2002)
    h_m = h_mm * 1e-3
    k_fs = 0.90 * alpha / ((1.0 - alpha) ** 2)
    af_a0 = alpha * (2.0 * h_m / max(t_s_mm * 1e-3, 1e-6))
    if "Vaned" in k_model_name:
        c_fg, c_frg, c_frb, c_fv = in_2002_vane_grid_k_components(
            re_op, DH_REF, h_m, alpha, av, math.radians(phi_deg) if has_vanes else 0.0
        )
    elif "Re-Form" in k_model_name:
        c_fg, c_frg, c_frb, c_fv = chun_oh_grid_loss_components(
            re_op, DH_REF, h_m, alpha, k_fs, 1.0, af_a0, (0.72 * av) if has_vanes else 0.0
        )
    else:
        c_fg, c_frg, c_frb, c_fv = chun_oh_grid_loss_components(
            re_op, DH_REF, h_m, alpha, k_fs, 0.0, af_a0, (1.17 * av) if has_vanes else 0.0
        )

    k_components = {
        "Form loss (grid)": round(float(c_fg), 4),
        "Form loss (vane)": round(float(c_fv), 4),
        "Friction (grid)": round(float(c_frg), 4),
        "Friction (rod)": round(float(c_frb), 4),
    }

    v_op = re_op * MU_REF / (RHO_REF * DH_REF)
    q_dyn = 0.5 * RHO_REF * v_op * v_op
    dp_1p = k_op * q_dyn

    nu_curve = _nu_yhl_vaned_lit(
        alpha=np.full_like(x_dh_arr, alpha),
        vane_area_ratio=np.full_like(x_dh_arr, av),
        vane_angle_deg=np.full_like(x_dh_arr, phi_deg),
        x_dh=x_dh_arr,
    )
    nu_at_1 = float(np.interp(1.0, x_dh_arr, nu_curve))
    nu_at_4 = float(np.interp(4.0, x_dh_arr, nu_curve))
    nu_at_12 = float(np.interp(12.0, x_dh_arr, nu_curve))
    nu_mean = float(np.mean(nu_curve))
    pec_4 = float(nu_at_4 / ((max(k_op, 1e-4) / 0.60) ** (1.0 / 3.0)))
    pec_mean = float(nu_mean / ((max(k_op, 1e-4) / 0.60) ** (1.0 / 3.0)))

    sfi0, k_dec = angle_dependent_sfi_params(phi_deg, alpha, has_vanes)
    sfi_curve = sfi0 * np.exp(-k_dec * np.maximum(0.0, x_dh_arr - 0.5))
    l_005 = float(0.5 + math.log(sfi0 / 0.05) / max(k_dec, 1e-5)) if sfi0 > 0.05 else 0.5

    rho_l, rho_v = SAT_PROPS.get(sat_press_key, SAT_PROPS["15.5 MPa (PWR ~345°C)"])
    dp2_romie = (dp_1p * phi2_romie(x_q_arr, rho_l, rho_v, slip=slip_ratio)) * 1e-3
    dp2_chis = (dp_1p * phi2_chisholm(x_q_arr, rho_l, rho_v, b_param=chisholm_b)) * 1e-3
    dp2_hem = (dp_1p * phi2_mendler_hem(x_q_arr, rho_l, rho_v)) * 1e-3

    ds_nu_pts = [
        {"x_dh": float(r["axial_distance_x_Dh"]), "y": float(r["nu_enhancement_Nu_Nu0"])}
        for r in ds_rows
        if r.get("axial_distance_x_Dh") is not None and r.get("nu_enhancement_Nu_Nu0") is not None
    ]
    ds_sfi_pts = [
        {"x_dh": float(r["axial_distance_x_Dh"]), "y": float(r["sfi_local"])}
        for r in ds_rows
        if r.get("axial_distance_x_Dh") is not None and r.get("sfi_local") is not None
    ]
    ds_k_val = next((float(r["loss_coefficient_K"]) for r in ds_rows if r.get("loss_coefficient_K") is not None), None)

    return {
        "label": label,
        "grid_id": gid,
        "has_vanes": has_vanes,
        "geometry": {
            "vane_angle_deg": phi_deg,
            "blockage_ratio_alpha": alpha,
            "vane_projected_area_ratio": av,
            "strap_height_mm": h_mm,
            "strap_thickness_mm": t_s_mm,
            "pitch_to_diameter": pd_r,
        },
        "k_model_name": k_model_name,
        "re_op": re_op,
        "k_op": round(k_op, 4),
        "k_dataset": round(ds_k_val, 4) if ds_k_val is not None else None,
        "dp_1p_Pa": round(dp_1p, 2),
        "k_components": k_components,
        "re_arr": [round(float(v), 1) for v in re_arr],
        "k_curve": [round(float(v), 5) for v in k_curve],
        "x_dh_arr": [round(float(v), 3) for v in x_dh_arr],
        "nu_curve": [round(float(v), 5) for v in nu_curve],
        "nu_at_1": round(nu_at_1, 4),
        "nu_at_4": round(nu_at_4, 4),
        "nu_at_12": round(nu_at_12, 4),
        "nu_mean": round(nu_mean, 4),
        "pec_4": round(pec_4, 4),
        "pec_mean": round(pec_mean, 4),
        "sfi_peak": round(float(sfi0), 4),
        "decay_k": round(float(k_dec), 4),
        "decay_length_dh": round(1.0 / max(float(k_dec), 1e-6), 3),
        "L_005_Dh": round(l_005, 3),
        "sfi_curve": [round(float(v), 5) for v in sfi_curve],
        "x_q_arr": [round(float(v), 3) for v in x_q_arr],
        "dp2_romie_kPa": [round(float(v), 4) for v in dp2_romie],
        "dp2_chis_kPa": [round(float(v), 4) for v in dp2_chis],
        "dp2_hem_kPa": [round(float(v), 4) for v in dp2_hem],
        "dataset_nu_points": ds_nu_pts,
        "dataset_sfi_points": ds_sfi_pts,
    }


def compare_grids(prof_a: Mapping[str, Any], prof_b: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Build a side-by-side comparison table between Grid A and Grid B."""
    rows_spec = [
        ("Vane Angle Φ [deg]", prof_a["geometry"]["vane_angle_deg"], prof_b["geometry"]["vane_angle_deg"]),
        ("Blockage Ratio α [-]", prof_a["geometry"]["blockage_ratio_alpha"], prof_b["geometry"]["blockage_ratio_alpha"]),
        ("Vane Area Ratio Av/Af [-]", prof_a["geometry"]["vane_projected_area_ratio"], prof_b["geometry"]["vane_projected_area_ratio"]),
        ("Loss Coefficient K_SG [-]", prof_a["k_op"], prof_b["k_op"]),
        ("1-Phase ΔP_grid [Pa]", prof_a["dp_1p_Pa"], prof_b["dp_1p_Pa"]),
        ("Heat Transfer Nu/Nu0 (1 Dh)", prof_a["nu_at_1"], prof_b["nu_at_1"]),
        ("Heat Transfer Nu/Nu0 (4 Dh)", prof_a["nu_at_4"], prof_b["nu_at_4"]),
        ("Axial-Mean Nu/Nu0", prof_a["nu_mean"], prof_b["nu_mean"]),
        ("Perf. Index PEC (4 Dh)", prof_a["pec_4"], prof_b["pec_4"]),
        ("Peak Mixing SFI [-]", prof_a["sfi_peak"], prof_b["sfi_peak"]),
        ("Decay Rate k [1/Dh]", prof_a["decay_k"], prof_b["decay_k"]),
        ("Persistence L_0.05 [Dh]", prof_a["L_005_Dh"], prof_b["L_005_Dh"]),
    ]
    out: list[dict[str, Any]] = []
    for name, va, vb in rows_spec:
        fa, fb = float(va), float(vb)
        diff = fb - fa
        pct = (diff / abs(fa)) * 100.0 if abs(fa) > 1e-9 else None
        out.append(
            {
                "Metric": name,
                "Grid_A": round(fa, 4),
                "Grid_B": round(fb, 4),
                "Delta": round(diff, 4),
                "Delta_%": round(pct, 2) if pct is not None else None,
            }
        )
    return out


# =============================================================================
# 6. PURE-NUMPY REGRESSION BUILDER
# =============================================================================


def fit_grid_regression(
    rows: Sequence[Mapping[str, Any]],
    *,
    target: str = "loss_coefficient_K",
    features: Sequence[str] = ("alpha_sq", "vane_tan_phi", "reynolds_number"),
    method: str = "Multiple Linear (OLS)",
    ridge_alpha: float = 1.0,
) -> dict[str, Any] | None:
    """Fit a regression correlation on the filtered dataset using pure NumPy."""
    valid = [r for r in rows if r.get(target) is not None]
    if target == "loss_coefficient_K":
        seen: set[str] = set()
        dedup: list[Mapping[str, Any]] = []
        for r in valid:
            gid = str(r.get("grid_id", ""))
            if gid not in seen:
                seen.add(gid)
                dedup.append(r)
        valid = dedup

    if len(valid) < 4:
        return None

    y = np.array([float(r[target]) for r in valid], dtype=np.float64)
    feat_list = list(features)
    n = len(valid)

    if method == "Exponential Decay (vs x/Dh)":
        mask = np.array([float(r[target]) > 1e-6 and r.get("axial_distance_x_Dh") is not None for r in valid])
        if int(np.sum(mask)) < 4:
            return None
        v_sub = [r for r, ok in zip(valid, mask, strict=True) if ok]
        x = np.array([float(r["axial_distance_x_Dh"]) for r in v_sub], dtype=np.float64)
        y_sub = np.array([float(r[target]) for r in v_sub], dtype=np.float64)
        slope, intercept = np.polyfit(x, np.log(y_sub), 1)
        a_c = float(math.exp(intercept))
        k_d = float(-slope)
        y_pred = a_c * np.exp(-k_d * x)
        eq = f"{target} = {a_c:.4f} * exp(-{k_d:.4f} * x/Dh)"
        y = y_sub
        valid = v_sub
        k_p = 2.0
    elif method == "Shifted Exponential Decay (1 + a*exp(-k*x/Dh))":
        mask = np.array([float(r[target]) > 1.0001 and r.get("axial_distance_x_Dh") is not None for r in valid])
        if int(np.sum(mask)) < 4:
            return None
        v_sub = [r for r, ok in zip(valid, mask, strict=True) if ok]
        x = np.array([float(r["axial_distance_x_Dh"]) for r in v_sub], dtype=np.float64)
        y_sub = np.array([float(r[target]) for r in v_sub], dtype=np.float64)
        slope, intercept = np.polyfit(x, np.log(y_sub - 1.0), 1)
        a_c = float(math.exp(intercept))
        k_d = float(-slope)
        y_pred = 1.0 + a_c * np.exp(-k_d * x)
        eq = f"{target} = 1.0 + {a_c:.4f} * exp(-{k_d:.4f} * x/Dh)"
        y = y_sub
        valid = v_sub
        k_p = 2.0
    elif method == "Power-Law (Log-Log)":
        if not feat_list:
            return None
        v_sub = [
            r
            for r in valid
            if float(r[target]) > 1e-6 and all((r.get(f) is not None and float(r[f]) > 1e-6) for f in feat_list)
        ]
        if len(v_sub) < 4:
            return None
        y_sub = np.array([float(r[target]) for r in v_sub], dtype=np.float64)
        x_log = np.column_stack(
            [np.ones(len(v_sub))] + [np.log([float(r[f]) for r in v_sub]) for f in feat_list]
        )
        beta, _, _, _ = np.linalg.lstsq(x_log, np.log(y_sub), rcond=None)
        y_pred = np.exp(x_log @ beta)
        a_c = float(math.exp(beta[0]))
        terms = [f"{a_c:.4g}"] + [f"* ({FEATURE_LABELS.get(f, f)})^{beta[i+1]:.3f}" for i, f in enumerate(feat_list)]
        eq = f"{target} = " + " ".join(terms)
        y = y_sub
        valid = v_sub
        k_p = float(x_log.shape[1])
    elif method == "Physics-Guided Coupled Correlation":
        a_v = np.array([float(r.get("blockage_ratio_alpha") or 0.2) for r in valid], dtype=np.float64)
        av_v = np.array([float(r.get("vane_projected_area_ratio") or 0.0) for r in valid], dtype=np.float64)
        phi_d = np.array([float(r.get("vane_angle_deg") or 0.0) for r in valid], dtype=np.float64)
        phi_r = np.radians(phi_d)
        re_v = np.maximum(np.array([float(r.get("reynolds_number") or 250000.0) for r in valid], dtype=np.float64), 1e3)
        xd_v = np.array([float(r.get("axial_distance_x_Dh") or 4.0) for r in valid], dtype=np.float64)
        gtypes = sorted({str(r.get("grid_type") or "") for r in valid if r.get("grid_type")})
        oh_cols = [
            np.array([1.0 if r.get("grid_type") == gt else 0.0 for r in valid], dtype=np.float64)
            for gt in gtypes[1:]
        ]
        oh_names = [f"I[{gt}]" for gt in gtypes[1:]]
        if target in ("loss_coefficient_K", "pressure_drop_Pa"):
            sep = np.maximum(0.0, (phi_d - 32.0) / 8.0) ** 2
            x_mat = np.column_stack(
                [
                    np.ones(n),
                    (a_v * a_v) * np.power(re_v / 250000.0, -0.07),
                    av_v * np.power(np.tan(phi_r), 1.25),
                    sep,
                    np.power(re_v / 250000.0, -0.07),
                    *oh_cols,
                ]
            )
            names = [
                "1",
                "alpha^2*(Re/2.5e5)^-0.07",
                "(Av/Af)*tan(phi)^1.25",
                "max(0,(phi-32)/8)^2",
                "(Re/2.5e5)^-0.07",
                *oh_names,
            ]
            beta, _, _, _ = np.linalg.lstsq(x_mat, y, rcond=None)
            y_pred = x_mat @ beta
            eq = f"{target} = " + " ".join([f"{beta[0]:.4f}"] + [f"{beta[i]:+.4g}*{names[i]}" for i in range(1, len(beta))])
            k_p = float(x_mat.shape[1])
        elif target == "nu_enhancement_Nu_Nu0":
            t_grid = (a_v * a_v) * np.exp(-0.13 * xd_v) * np.power(re_v / 250000.0, -0.04)
            t_vane = np.power((av_v * av_v) * (np.tan(phi_r) ** 2) * np.exp(-0.034 * xd_v), 0.4)
            x_mat = np.column_stack([np.ones(n), t_grid, t_vane, t_grid * t_vane, *(oh * t_vane for oh in oh_cols)])
            names = [
                "1",
                "alpha^2*exp(-0.13*x/Dh)*Re^-0.04",
                "[(Av/Af)^2*tan^2(phi)*exp(-0.034*x/Dh)]^0.4",
                "Grid*Vane",
                *(f"{nm}*Vane" for nm in oh_names),
            ]
            beta, _, _, _ = np.linalg.lstsq(x_mat, y, rcond=None)
            y_pred = x_mat @ beta
            eq = f"{target} = " + " ".join([f"{beta[0]:.4f}"] + [f"{beta[i]:+.4g}*{names[i]}" for i in range(1, len(beta))])
            k_p = float(x_mat.shape[1])
        else:
            mask = y > 1e-6
            if int(np.sum(mask)) < 6:
                return None
            xd_s = np.maximum(0.0, xd_v[mask] - 0.5)
            sep_s = np.maximum(0.0, (phi_d[mask] - 33.0) / 7.0) ** 2
            oh_m = [c[mask] for c in oh_cols]
            x_mat = np.column_stack(
                [
                    np.ones(int(np.sum(mask))),
                    np.sin(phi_r[mask]),
                    sep_s,
                    xd_s,
                    phi_d[mask] * xd_s,
                    *oh_m,
                    *(c * xd_s for c in oh_m),
                ]
            )
            names = [
                "1",
                "sin(phi)",
                "max(0,(phi-33)/7)^2",
                "(x/Dh-0.5)",
                "phi*(x/Dh-0.5)",
                *oh_names,
                *(f"{nm}*(x/Dh-0.5)" for nm in oh_names),
            ]
            y_sub = y[mask]
            beta, _, _, _ = np.linalg.lstsq(x_mat, np.log(y_sub), rcond=None)
            y_pred = np.exp(x_mat @ beta)
            eq = f"ln({target}) = " + " ".join([f"{beta[0]:.4f}"] + [f"{beta[i]:+.4g}*{names[i]}" for i in range(1, len(beta))])
            y = y_sub
            valid = [r for r, ok in zip(valid, mask, strict=True) if ok]
            k_p = float(x_mat.shape[1])
    elif method == "Ridge Regression (L2 Regularized RSM)":
        if not feat_list:
            return None
        v_sub = [r for r in valid if all(r.get(f) is not None for f in feat_list)]
        if len(v_sub) < 5:
            return None
        y = np.array([float(r[target]) for r in v_sub], dtype=np.float64)
        x_raw = np.column_stack([[float(r[f]) for r in v_sub] for f in feat_list])
        cols = [x_raw[:, i] for i in range(x_raw.shape[1])]
        names = [FEATURE_LABELS.get(f, f) for f in feat_list]
        for i in range(x_raw.shape[1]):
            cols.append(x_raw[:, i] ** 2)
            names.append(f"({FEATURE_LABELS.get(feat_list[i], feat_list[i])})^2")
        x_f = np.column_stack(cols)
        mu = np.mean(x_f, axis=0)
        sd = np.where(np.std(x_f, axis=0) < 1e-12, 1.0, np.std(x_f, axis=0))
        z_mat = (x_f - mu) / sd
        y_mean = float(np.mean(y))
        a_mat = z_mat.T @ z_mat + max(float(ridge_alpha), 1e-6) * np.eye(z_mat.shape[1])
        w_std = np.linalg.solve(a_mat, z_mat.T @ (y - y_mean))
        y_pred = y_mean + z_mat @ w_std
        w_orig = w_std / sd
        b0 = y_mean - float(np.dot(w_orig, mu))
        eq = f"{target} [Ridge λ={ridge_alpha:g}] = " + " ".join(
            [f"{b0:.4f}"] + [f"{w_orig[i]:+.4g}*{names[i]}" for i in range(len(w_orig))]
        )
        valid = v_sub
        k_p = float(np.trace(z_mat @ np.linalg.solve(a_mat, z_mat.T))) + 1.0
    else:
        # Multiple Linear (OLS)
        if not feat_list:
            return None
        v_sub = [r for r in valid if all(r.get(f) is not None for f in feat_list)]
        if len(v_sub) < 4:
            return None
        y = np.array([float(r[target]) for r in v_sub], dtype=np.float64)
        x_mat = np.column_stack([np.ones(len(v_sub))] + [[float(r[f]) for r in v_sub] for f in feat_list])
        beta, _, _, _ = np.linalg.lstsq(x_mat, y, rcond=None)
        y_pred = x_mat @ beta
        eq = f"{target} = " + " ".join(
            [f"{beta[0]:.4f}"] + [f"{beta[i+1]:+.4g}*{FEATURE_LABELS.get(f, f)}" for i, f in enumerate(feat_list)]
        )
        valid = v_sub
        k_p = float(x_mat.shape[1])

    n_used = len(y)
    err = y - y_pred
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else 0.0
    adj_r2 = float(1.0 - (1.0 - r2) * (n_used - 1) / (n_used - k_p)) if (n_used - k_p) > 0 else None
    rmse = float(np.sqrt(ss_res / n_used))
    mae = float(np.mean(np.abs(err)))

    return {
        "method": method,
        "target": target,
        "features": feat_list,
        "n": int(n_used),
        "r2": round(r2, 4),
        "adj_r2": round(adj_r2, 4) if adj_r2 is not None else None,
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "equation": eq,
        "parity": [
            {
                "grid_id": str(valid[i].get("grid_id", "")),
                "data_source": str(valid[i].get("data_source", "")),
                "y_true": round(float(y[i]), 5),
                "y_pred": round(float(y_pred[i]), 5),
            }
            for i in range(n_used)
        ],
    }


# =============================================================================
# 7. BRIDGE TO PYSUBCHANNEL (MODEL RECOMMENDATION, SpacerGridSpec & YAML)
# =============================================================================


def recommend_model_for_grid(
    spec: Mapping[str, Any],
    dataset_rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Recommend the best PySubchannel `loss_model` and `mixing_decay_model` for a grid."""
    phi = max(float(spec.get("vane_angle_deg", 0.0)), 0.0)
    av = max(float(spec.get("vane_projected_area_ratio", 0.0)), 0.0)
    has_vanes = bool(spec.get("has_vanes", phi > 0.1 and av > 0.0))

    best_analyzer_model = "Chun & Oh (1998) [PySubchannel]"
    rationale = (
        "Mechanistic 4-component Chun & Oh (1998) model respects exact strap thickness, height, "
        "blockage, vane area, and dynamic Re_L."
    )
    if dataset_rows:
        g_filter = ["No_Vane_Structural"] if not has_vanes else None
        sub = filter_dataset(dataset_rows, data_origin="Published Literature (Extracted)", grid_types=g_filter)
        if not sub:
            sub = [dict(r) for r in dataset_rows]
        py_models = [
            "Chun & Oh (1998) [PySubchannel]",
            "In et al. (2002) Re-Form [PySubchannel]",
            "In et al. (2002) Vaned [PySubchannel]",
            "Rehme (1973) [PySubchannel]",
            "Idel'chik (1986)",
            "Cigarini-Donne (1988)",
            "CTF / Paik",
        ]
        bm = benchmark_models(sub, "Pressure Loss (K_SG)", py_models)
        if bm["metrics"]:
            top = bm["metrics"][0]
            best_analyzer_model = str(top["Model"])
            rationale = (
                f"Lowest RMSE ({top['RMSE']:.4f}, MAPE {top['MAPE_%']:.1f}%) across "
                f"{top['N']} matching published grids."
            )

    loss_model, chun_oh_mode = ANALYZER_TO_PYSUBCHANNEL_LOSS.get(
        best_analyzer_model, ("chun_oh_in", "component_sum")
    )
    return {
        "analyzer_model": best_analyzer_model,
        "loss_model": loss_model,
        "chun_oh_form_mode": chun_oh_mode,
        "mixing_decay_model": "angle_dependent",
        "vane_pattern": "checkerboard_swirl" if has_vanes else "none",
        "has_vanes": has_vanes,
        "rationale": rationale,
    }


def build_spacer_grid_spec_from_analyzer(
    spec: Mapping[str, Any],
    *,
    z_center: float,
    loss_model: str = "chun_oh_in",
    chun_oh_form_mode: str = "component_sum",
    mixing_decay_model: str = "angle_dependent",
    vane_pattern: str | None = None,
) -> SpacerGridSpec:
    """Construct a validated PySubchannel `SpacerGridSpec` from an analyzer grid specification."""
    alpha = min(max(float(spec.get("blockage_ratio_alpha", 0.22)), 0.01), 0.85)
    phi_deg = max(float(spec.get("vane_angle_deg", 0.0)), 0.0)
    av = max(float(spec.get("vane_projected_area_ratio", 0.0)), 0.0)
    has_vanes = bool(spec.get("has_vanes", phi_deg > 0.1 and av > 0.0))
    if vane_pattern is not None and vane_pattern.strip().lower() == "none":
        has_vanes = False
    if not has_vanes:
        phi_deg = 0.0
        av = 0.0

    h_m = max(float(spec.get("strap_height_mm", 38.5)), 5.0) * 1e-3
    ts_raw = spec.get("strap_thickness_mm")
    ts_m = float(ts_raw) * 1e-3 if ts_raw is not None and float(ts_raw) > 0.0 else None
    k_loss_val = float(spec.get("k_loss", spec.get("loss_coefficient_K") or 0.85))
    sfi0, k_dec = angle_dependent_sfi_params(phi_deg, alpha, has_vanes)
    decay_len = round(1.0 / max(float(k_dec), 1e-6), 3)

    vp_eff = "none" if not has_vanes else (vane_pattern or "checkerboard_swirl")
    eps_strap_val = min(alpha * 0.72, 0.55) if has_vanes else min(alpha * 0.85, 0.55)
    eps_spring_val = max(0.0, alpha - eps_strap_val)

    return SpacerGridSpec(
        z_center=float(z_center),
        strap_height=h_m,
        grid_type="mv" if has_vanes else "nmv",
        loss_model=loss_model,
        k_loss=max(k_loss_val, 0.0),
        blockage_ratio=min(alpha + av, 0.85) if has_vanes else alpha,
        eps_strap=round(eps_strap_val, 5),
        eps_spring=round(eps_spring_val, 5),
        eps_vane=round(av, 5),
        strap_thickness=ts_m,
        vane_drag_type="as_chun_oh_1998" if has_vanes else "none",
        chun_oh_form_mode=chun_oh_form_mode,
        vane_pattern=vp_eff,
        vane_angle_deg=phi_deg,
        delta_beta_mv=0.0 if not has_vanes else round(0.08 * sfi0 * (max(av, 0.01) / 0.14), 5),
        mixing_decay_model=mixing_decay_model,
        decay_length_mix_dh=decay_len,
        decay_length_vane_dh=decay_len,
        tdc=0.038 if has_vanes else 0.0,
    )


def build_spacer_grids_yaml_section(
    spec: Mapping[str, Any],
    *,
    preset: str = "uniform_mv",
    n_grids: int = 5,
    loss_model: str = "chun_oh_in",
    chun_oh_form_mode: str = "component_sum",
    mixing_decay_model: str = "angle_dependent",
    vane_pattern: str | None = None,
) -> dict[str, Any]:
    """Build a declarative `spacer_grids:` YAML mapping directly consumable by PySubchannel."""
    g = build_spacer_grid_spec_from_analyzer(
        spec,
        z_center=1.0,
        loss_model=loss_model,
        chun_oh_form_mode=chun_oh_form_mode,
        mixing_decay_model=mixing_decay_model,
        vane_pattern=vane_pattern,
    )
    sec: dict[str, Any] = {
        "preset": preset,
        "spacing_mode": "uniform",
        "definition_mode": "uniform",
        "grid_type": g.grid_type,
        "loss_model": g.loss_model,
        "vane_pattern": g.vane_pattern,
        "decay_superposition": "max",
        "strap_height": f"{g.strap_height * 1e3:.2f} mm",
        "blockage_ratio": round(g.blockage_ratio, 5),
        "eps_strap": round(g.eps_strap, 5),
        "eps_spring": round(g.eps_spring, 5),
        "eps_vane": round(g.eps_vane, 5),
        "vane_angle_deg": round(g.vane_angle_deg, 2),
        "vane_drag_type": g.vane_drag_type,
        "chun_oh_form_mode": g.chun_oh_form_mode,
        "mixing_decay_model": g.mixing_decay_model,
        "delta_beta_mv": round(g.delta_beta_mv, 5),
        "decay_length_mix_dh": round(g.decay_length_mix_dh, 3),
        "decay_length_vane_dh": round(g.decay_length_vane_dh, 3),
    }
    if preset in ("none", "uniform_mv"):
        sec["n_grids"] = int(max(1, n_grids))
    if g.loss_model == "direct":
        sec["k_loss"] = round(g.k_loss, 4)
    if g.strap_thickness is not None:
        sec["strap_thickness"] = f"{g.strap_thickness * 1e3:.3f} mm"
    return sec
