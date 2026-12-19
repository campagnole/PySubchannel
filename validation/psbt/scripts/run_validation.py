"""Portable OECD/NEA PSBT validation suite runner for PySubchannel.

Reproduces the validation campaign of Imke & Sanchez (2012), *Validation of the
Subchannel Code SUBCHANFLOW Using the NUPEC PWR Tests (PSBT)*, STNI 2012, Art. ID 465059,
comparing the installed PySubchannel version against OECD/NEA PSBT experimental data,
SUBCHANFLOW 2.1 reference results, and any stored PySubchannel baseline (default: v0.2.0).

Usage examples:
    python validation/psbt/scripts/run_validation.py
    python validation/psbt/scripts/run_validation.py --sections quick
    python validation/psbt/scripts/run_validation.py --sections 3.1,3.3 --workers 4
    python validation/psbt/scripts/run_validation.py --compare-baseline validation/psbt/results/v0.2.0/summary.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse.linalg import MatrixRankWarning

SCRIPT_DIR = Path(__file__).resolve().parent
PSBT_ROOT = SCRIPT_DIR.parent
REPO_ROOT = PSBT_ROOT.parent.parent
DEFAULT_DATASET = PSBT_ROOT / "data" / "psbt_reference_dataset.json"
DEFAULT_FLUID_NPZ = PSBT_ROOT / "data" / "iapws_psbt_full.npz"
DEFAULT_BASELINE = PSBT_ROOT / "results" / "v0.2.5" / "summary.json"

# Ensure local src/ is importable even if editable install was not executed
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pysubchannel import __version__  # noqa: E402
from pysubchannel.backends.base import SolverConfig  # noqa: E402
from pysubchannel.backends.numba_cpu import NumbaCPUBackend  # noqa: E402
from pysubchannel.benchmarks.psbt import build_psbt_single_channel_geometry  # noqa: E402
from pysubchannel.core.builders import (  # noqa: E402
    build_pwr_square_bundle,
    map_rod_power_to_subchannels,
)
from pysubchannel.core.fuel import FuelRodSpec  # noqa: E402
from pysubchannel.core.geometry import SubchannelGeometry  # noqa: E402
from pysubchannel.core.grids import SpacerGridSpec  # noqa: E402
from pysubchannel.core.properties import (  # noqa: E402
    build_or_load_iapws_table,
    enthalpy_from_pt,
)
from pysubchannel.core.state import FluidTable2D, SubchannelState  # noqa: E402
from pysubchannel.session import SubchannelSession  # noqa: E402

KGCM2_TO_PA = 98066.5
G_TO_SI = 1.0e6 / 3600.0  # 10^6 kg/(m^2 hr) -> kg/(m^2 s)
ALL_SECTIONS = ("3.1", "3.2", "3.3", "3.4", "3.5", "3.6")
QUICK_SECTIONS = ("3.1", "3.3", "3.4", "3.6")

# Exact Volume I Table 16 cosine axial power shape (24 equal nodes, sum = 24.0)
COSINE_24 = np.array(
    [
        0.42, 0.47, 0.56, 0.67, 0.80, 0.94, 1.08, 1.22,
        1.34, 1.44, 1.51, 1.55, 1.55, 1.51, 1.44, 1.34,
        1.22, 1.08, 0.94, 0.80, 0.67, 0.56, 0.47, 0.42,
    ],
    dtype=np.float64,
)


def build_single_channel_geometry(
    ch_type: str, n_z: int = 32, height: float = 1.555
) -> SubchannelGeometry:
    """Delegate directly to canonical PSBT Volume I Table 13 geometry in pysubchannel.benchmarks.psbt."""
    return build_psbt_single_channel_geometry(ch_type, n_z=n_z, height=height)


def make_psbt_grids(
    mv_locs: tuple[float, ...],
    nmv_locs: tuple[float, ...],
    simple_locs: tuple[float, ...],
    height: float,
    *,
    vane_pattern: str = "none",
    delta_beta_mv: float = 0.0,
    tdc_mv: float = 0.038,
    tdc_nmv: float = 0.019,
) -> tuple[SpacerGridSpec, ...]:
    """Build PSBT spacer grids (Volume I Tables 15, 18, 20, 21, 22)."""
    grids: list[SpacerGridSpec] = []
    for z_bot in nmv_locs:
        strap = 0.038
        zc = z_bot + 0.5 * strap
        if zc > height:
            continue
        if zc + 0.5 * strap > height:
            zc = height - 0.5 * strap
        grids.append(
            SpacerGridSpec(
                z_center=zc,
                strap_height=strap,
                grid_type="nmv",
                loss_model="direct",
                k_loss=0.7,
                blockage_ratio=0.20,
                vane_pattern="none",
                vane_angle_deg=0.0,
                delta_beta_mv=0.003 if delta_beta_mv > 0.0 else 0.0,
                tdc=tdc_nmv,
            )
        )
    for z_bot in mv_locs:
        strap = 0.040
        zc = z_bot + 0.5 * strap
        if zc > height:
            continue
        grids.append(
            SpacerGridSpec(
                z_center=zc,
                strap_height=strap,
                grid_type="mv",
                loss_model="direct",
                k_loss=1.0,
                blockage_ratio=0.25,
                vane_pattern=vane_pattern,
                vane_angle_deg=28.0 if vane_pattern != "none" else 0.0,
                delta_beta_mv=delta_beta_mv,
                tdc=tdc_mv,
            )
        )
    for z_bot in simple_locs:
        strap = 0.013
        zc = z_bot + 0.5 * strap
        if zc > height:
            continue
        grids.append(
            SpacerGridSpec(
                z_center=zc,
                strap_height=strap,
                grid_type="simple",
                loss_model="direct",
                k_loss=0.4,
                blockage_ratio=0.14,
                vane_pattern="none",
                vane_angle_deg=0.0,
                delta_beta_mv=0.0,
                tdc=0.0,
            )
        )
    grids.sort(key=lambda g: g.z_center)
    return tuple(grids)


def build_bundle_geometry(
    bundle: str,
    *,
    n_z: int = 24,
    vane_pattern: str = "none",
    delta_beta_mv: float = 0.0,
    tdc_mv: float = 0.038,
    tdc_nmv: float = 0.019,
) -> tuple[SubchannelGeometry, int, NDArray[np.bool_] | None]:
    """Build exact PSBT rod bundle geometry (A1, B5-B8, A0/A2/A3/A4/A8/A13)."""
    pitch = 12.60e-3
    rod_d = 9.50e-3
    heated_len = 3.658

    if bundle == "A0":
        n_rods, duct = 5, 64.9e-3
        height = heated_len
        mv: tuple[float, ...] = (0.610, 1.219, 1.829, 2.438, 3.048)
        nmv: tuple[float, ...] = (0.0, 3.620)
        ss: tuple[float, ...] = (0.305, 0.914, 1.524, 2.134, 2.743, 3.353)
        gt_pos: tuple[tuple[int, int], ...] = ()
    elif bundle == "A1":
        n_rods, duct = 5, 64.9e-3
        height = heated_len + 0.457  # 4.115 m to exit thermocouples (+457 mm)
        mv = (0.457, 0.914, 1.372, 1.829, 2.286, 2.743, 3.200)
        nmv = (0.0, 3.658)
        ss = (0.229, 0.686, 1.143, 1.600, 2.057, 2.515, 2.972, 3.429)
        gt_pos = ()
    elif bundle in ("A2", "A3"):
        n_rods = 5 if bundle == "A2" else 6
        duct = 64.9e-3 if bundle == "A2" else 77.5e-3
        height = heated_len
        mv = (0.457, 0.914, 1.372, 1.829, 2.286, 2.743, 3.200)
        nmv = (0.0, 3.620)
        ss = (0.229, 0.686, 1.143, 1.600, 2.057, 2.515, 2.972, 3.429)
        gt_pos = ()
    else:
        # B5, B6, B7, B8, A4, A8, A11, A12, A13
        n_rods, duct = 5, 64.9e-3
        height = heated_len
        mv = (0.471, 0.925, 1.378, 1.832, 2.285, 2.739, 3.247)
        nmv = (0.0025,)
        ss = (0.237, 0.698, 1.151, 1.605, 2.059, 2.512, 2.993, 3.501)
        gt_pos = ((2, 2),) if bundle in ("B7", "A8", "A12") else ()

    wall_dist = 0.5 * (duct - (n_rods - 1) * pitch)
    grids = make_psbt_grids(
        mv,
        nmv,
        ss,
        height,
        vane_pattern=vane_pattern,
        delta_beta_mv=delta_beta_mv,
        tdc_mv=tdc_mv,
        tdc_nmv=tdc_nmv,
    )
    geom = build_pwr_square_bundle(
        n_rods=n_rods,
        pitch=pitch,
        rod_diameter=rod_d,
        height=height,
        n_z=n_z,
        wall_distance=wall_dist,
        include_wall_friction=True,
        guide_tube_positions=gt_pos,
        guide_tube_diameter=12.24e-3 if gt_pos else None,
        spacer_grids=grids,
    )
    gt_mask = np.zeros((n_rods, n_rods), dtype=np.bool_)
    for ry, rx in gt_pos:
        gt_mask[ry, rx] = True
    return geom, n_rods, (gt_mask if gt_pos else None)


def build_bundle_power(
    bundle: str,
    geom: SubchannelGeometry,
    total_power_w: float,
    gt_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    """Build exact 2D subchannel linear power (n_z, n_ch) [W/m] conserving total_power_w."""
    heated_len = 3.658
    if bundle == "A1":
        n_rods = 5
        w = np.array(
            [
                [1.00, 1.00, 0.25, 0.25, 0.25],
                [1.00, 1.00, 1.00, 0.25, 0.25],
                [1.00, 1.00, 0.25, 0.25, 0.25],
                [1.00, 1.00, 1.00, 0.25, 0.25],
                [1.00, 1.00, 0.25, 0.25, 0.25],
            ],
            dtype=np.float64,
        )
        axial_type = "uniform_with_unheated"
    elif bundle == "A3":
        n_rods = 6
        w = np.full((6, 6), 0.85, dtype=np.float64)
        w[1:5, 1:5] = 1.00
        axial_type = "uniform"
    elif bundle in ("B7", "A8", "A12"):
        n_rods = 5
        w = np.full((5, 5), 0.85, dtype=np.float64)
        w[1:4, 1:4] = 1.00
        w[2, 2] = 0.00
        axial_type = "cosine"
    elif bundle in ("B6", "A4", "A11", "A13"):
        n_rods = 5
        w = np.full((5, 5), 0.85, dtype=np.float64)
        w[1:4, 1:4] = 1.00
        axial_type = "cosine"
    else:
        n_rods = 5
        w = np.full((5, 5), 0.85, dtype=np.float64)
        w[1:4, 1:4] = 1.00
        axial_type = "uniform"

    w = w / np.sum(w)
    z0 = geom.z_nodes[:-1]
    z1 = geom.z_nodes[1:]
    dz = geom.dz
    n_z = geom.n_z
    ax = np.zeros(n_z, dtype=np.float64)

    if axial_type == "uniform":
        ax[:] = 1.0
    elif axial_type == "uniform_with_unheated":
        for n in range(n_z):
            overlap = max(0.0, min(float(z1[n]), heated_len) - float(z0[n]))
            ax[n] = overlap / float(dz[n])
    else:
        dz_tab = heated_len / 24.0
        for n in range(n_z):
            a_cell, b_cell = float(z0[n]), float(z1[n])
            acc = 0.0
            for k in range(24):
                ak, bk = k * dz_tab, (k + 1) * dz_tab
                ov = max(0.0, min(b_cell, bk) - max(a_cell, ak))
                if ov > 0.0:
                    acc += ov * float(COSINE_24[k])
            ax[n] = acc / float(dz[n])

    integral_ax = float(np.sum(ax * dz))
    ax *= heated_len / integral_ax

    q_rod = (total_power_w / heated_len) * ax[:, None, None] * w[None, :, :]
    q_ch = map_rod_power_to_subchannels(n_rods, q_rod, guide_tube_mask=gt_mask)
    return np.ascontiguousarray(q_ch, dtype=np.float64)


def build_bundle_rod_power(
    bundle: str,
    geom: SubchannelGeometry,
    total_power_w: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build exact 3D rod linear power `(n_z, n_rods, n_rods)` and normalized axial shape."""
    heated_len = 3.658
    if bundle == "A1":
        w = np.array(
            [
                [1.00, 1.00, 0.25, 0.25, 0.25],
                [1.00, 1.00, 1.00, 0.25, 0.25],
                [1.00, 1.00, 0.25, 0.25, 0.25],
                [1.00, 1.00, 1.00, 0.25, 0.25],
                [1.00, 1.00, 0.25, 0.25, 0.25],
            ],
            dtype=np.float64,
        )
        axial_type = "uniform_with_unheated"
    elif bundle == "A3":
        w = np.full((6, 6), 0.85, dtype=np.float64)
        w[1:5, 1:5] = 1.00
        axial_type = "uniform"
    elif bundle in ("B7", "A8", "A12"):
        w = np.full((5, 5), 0.85, dtype=np.float64)
        w[1:4, 1:4] = 1.00
        w[2, 2] = 0.00
        axial_type = "cosine"
    elif bundle in ("B6", "A4", "A11", "A13"):
        w = np.full((5, 5), 0.85, dtype=np.float64)
        w[1:4, 1:4] = 1.00
        axial_type = "cosine"
    else:
        w = np.full((5, 5), 0.85, dtype=np.float64)
        w[1:4, 1:4] = 1.00
        axial_type = "uniform"

    w = w / np.sum(w)
    z0 = geom.z_nodes[:-1]
    z1 = geom.z_nodes[1:]
    dz = geom.dz
    n_z = geom.n_z
    ax = np.zeros(n_z, dtype=np.float64)
    if axial_type == "uniform":
        ax[:] = 1.0
    elif axial_type == "uniform_with_unheated":
        for n in range(n_z):
            overlap = max(0.0, min(float(z1[n]), heated_len) - float(z0[n]))
            ax[n] = overlap / float(dz[n])
    else:
        dz_tab = heated_len / 24.0
        for n in range(n_z):
            a_cell, b_cell = float(z0[n]), float(z1[n])
            acc = 0.0
            for k in range(24):
                ak, bk = k * dz_tab, (k + 1) * dz_tab
                ov = max(0.0, min(b_cell, bk) - max(a_cell, ak))
                if ov > 0.0:
                    acc += ov * float(COSINE_24[k])
            ax[n] = acc / float(dz[n])
    integral_ax = float(np.sum(ax * dz))
    ax *= heated_len / integral_ax
    q_rod = (total_power_w / heated_len) * ax[:, None, None] * w[None, :, :]
    return np.ascontiguousarray(q_rod, dtype=np.float64), ax


def build_psbt_heater_rod_spec(
    bundle: str,
    geom: SubchannelGeometry,
    *,
    n_insulator_rings: int = 4,
) -> FuelRodSpec:
    """PSBT Inconel-600 electric heater tube (OD=9.50 mm, BN filler, cosine wall optional)."""
    r_co = 4.75e-3
    r_ci_ref = 4.10e-3  # 0.65 mm uniform wall reference
    r_ci_z: tuple[float, ...] | None = None
    if bundle in ("B7", "A4", "A8", "B6", "A11", "A12", "A13"):
        _, ax = build_bundle_rod_power(bundle, geom, 1.0)
        a_ref = math.pi * (r_co * r_co - r_ci_ref * r_ci_ref)
        r_ci_list: list[float] = []
        for n in range(geom.n_z):
            f_ax = max(float(ax[n]), 0.15)
            a_z = a_ref / f_ax
            r_in_raw = math.sqrt(max(r_co * r_co - a_z / math.pi, 1.0e-12))
            t_w = min(max(r_co - r_in_raw, 0.25e-3), 2.20e-3)
            r_ci_list.append(r_co - t_w)
        r_ci_z = tuple(r_ci_list)
    return FuelRodSpec(
        rod_type="heater_tube",
        r_fuel=0.0,
        r_clad_inner=r_ci_ref,
        r_clad_outer=r_co,
        r_inner_insulator=0.0,
        h_gap=1.0e9,
        n_fuel_rings=0,
        n_clad_rings=6,
        n_insulator_rings=n_insulator_rings,
        fuel_material="boron_nitride",
        clad_material="inconel_600",
        insulator_material="boron_nitride" if n_insulator_rings > 0 else None,
        r_clad_inner_z=r_ci_z,
    )


def _copy_state(st: SubchannelState) -> SubchannelState:
    out = SubchannelState.allocate(
        st.linear_power.shape[0], st.pressure.shape[1], st.cross_flow.shape[1]
    )
    out.pressure[:] = st.pressure
    out.enthalpy[:] = st.enthalpy
    out.mass_flow[:] = st.mass_flow
    out.cross_flow[:] = st.cross_flow
    return out


def solve_robust(
    backend: NumbaCPUBackend,
    geom: SubchannelGeometry,
    fluid: FluidTable2D,
    m_in: NDArray[np.float64],
    h_in: float,
    p_out: float,
    q_ch: NDArray[np.float64],
    *,
    beta_mixing: float = 0.06,
    two_phase: bool = True,
    void_model: str = "chexal_lellouche",
    subcooled_boiling: bool = True,
    subcooled_boiling_model: str = "bowring",
    two_phase_mixing_model: str = "beus",
    beus_theta_m: float = 5.0,
    void_drift_model: str = "none",
    void_drift_km: float = 1.4,
    chf_model: str = "epri",
    tol: float = 1e-6,
    warm_state: SubchannelState | None = None,
) -> tuple[SubchannelState, dict[str, float], bool]:
    """Run PySubchannel solver with automatic cold-start under-relaxation fallback."""
    attempts = [
        (
            warm_state,
            0.50 if two_phase else 0.45,
            0.30 if two_phase else 0.28,
            0.30 if two_phase else 0.28,
            220,
        ),
        (None, 0.28, 0.14, 0.18, 400),
        (None, 0.16, 0.08, 0.10, 500),
    ]
    last_st = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
    last_m: dict[str, float] = {
        "iterations": 0.0,
        "res_pressure": 1.0,
        "res_enthalpy": 1.0,
        "min_dnbr": float("nan"),
    }

    for w_st, ra, rc, rp, max_it in attempts:
        st = (
            _copy_state(w_st)
            if w_st is not None
            else SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
        )
        st.mass_flow[0, :] = m_in
        st.enthalpy[0, :] = h_in
        st.pressure[-1, :] = p_out
        st.linear_power[:, :] = q_ch
        cfg = SolverConfig(
            max_outer_iter=max_it,
            tol_pressure=tol,
            tol_enthalpy=tol,
            relax_axial_flow=ra,
            relax_crossflow=rc,
            relax_pressure=rp,
            beta_mixing=beta_mixing,
            k_lateral=0.5,
            two_phase=two_phase,
            void_model=void_model,
            subcooled_boiling=subcooled_boiling,
            subcooled_boiling_model=subcooled_boiling_model,
            two_phase_mixing_model=two_phase_mixing_model,
            beus_theta_m=beus_theta_m,
            void_drift_model=void_drift_model,
            void_drift_km=void_drift_km,
            chf_model=chf_model,
        )
        m = backend.solve_steady_state(geom, st, fluid, cfg)
        ok_fin = (
            bool(np.all(np.isfinite(st.pressure)))
            and bool(np.all(np.isfinite(st.enthalpy)))
            and bool(np.all(np.isfinite(st.mass_flow)))
            and bool(np.all(st.mass_flow > 0.0))
        )
        res_p = float(m["res_pressure"])
        res_h = float(m["res_enthalpy"])
        if (
            ok_fin
            and math.isfinite(res_p)
            and math.isfinite(res_h)
            and res_p < max(tol * 20.0, 1e-4)
            and res_h < max(tol * 50.0, 1e-4)
        ):
            return st, m, True
        if ok_fin and (
            not np.all(np.isfinite(last_st.pressure)) or res_p < float(last_m["res_pressure"])
        ):
            last_st, last_m = st, m
    return last_st, last_m, False


def run_section_31_single_channels(
    dataset: dict[str, Any],
    fluid: FluidTable2D,
    backend: NumbaCPUBackend,
    void_model: str = "chexal_lellouche",
    subcooled_model: str = "bowring",
) -> dict[str, Any]:
    """Section 3.1: Flow in a Single Subchannel (S1-S4) — Drift-Flux/CL vs HEM."""
    print(
        f"\n=== Section 3.1: Single Subchannel Void Fraction "
        f"(S1-S4, void={void_model}, sub={subcooled_model}) ===",
        flush=True,
    )
    out: dict[str, Any] = {}
    z_meas = 1.400

    def _stats(e: NDArray[np.float64]) -> dict[str, float]:
        n = len(e)
        return {
            "n": n,
            "mean_err": round(float(np.mean(e)), 4),
            "std_centered": round(float(np.std(e, ddof=1)), 4),
            "rmse_nm1": round(float(np.sqrt(np.sum(e * e) / (n - 1))), 4),
            "within_005_pct": round(100.0 * float(np.mean(np.abs(e) <= 0.05)), 1),
        }

    for ch_type in ("S1", "S2", "S3", "S4"):
        geom = build_single_channel_geometry(ch_type, n_z=32)
        rows = dataset["vol1"][ch_type]
        case_res = []
        for r in rows:
            p_pa = r["p_kgcm2"] * KGCM2_TO_PA
            g_si = r["g_1e6_kghrm2"] * G_TO_SI
            q_w = r["power_kw"] * 1.0e3
            t_in_k = r["t_in_c"] + 273.15
            h_in = enthalpy_from_pt(fluid, p_pa, t_in_k)
            q_lin = q_w / float(geom.z_nodes[-1])

            alphas: dict[str, float] = {}
            x_eq_meas = 0.0
            dp_kgcm2 = 0.0
            for slot, model, use_sub in (
                ("df", void_model, True),
                ("hem", "hem", False),
            ):
                st = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
                st.mass_flow[0, 0] = g_si * geom.area[0]
                st.enthalpy[0, 0] = h_in
                st.pressure[-1, 0] = p_pa
                st.linear_power[:, 0] = q_lin
                cfg = SolverConfig(
                    max_outer_iter=200,
                    tol_pressure=1e-8,
                    tol_enthalpy=1e-8,
                    two_phase=True,
                    void_model=model,
                    subcooled_boiling=use_sub,
                    subcooled_boiling_model=subcooled_model,
                )
                backend.solve_steady_state(geom, st, fluid, cfg)
                alphas[slot] = float(np.interp(z_meas, geom.z_nodes, st.void_fraction[:, 0]))
                if slot == "df":
                    x_eq_meas = float(np.interp(z_meas, geom.z_nodes, st.quality_eq[:, 0]))
                    dp_kgcm2 = float(st.pressure_drop_total[-1, 0]) / KGCM2_TO_PA

            case_res.append(
                {
                    "run_id": r["run_id"],
                    "p_mpa": round(p_pa * 1e-6, 3),
                    "g_si": round(g_si, 1),
                    "power_kw": r["power_kw"],
                    "t_in_c": r["t_in_c"],
                    "oecd_selected": bool(r.get("oecd_selected", False)),
                    "clipped_gt_08": bool(r.get("clipped_gt_08", False)),
                    "alpha_exp": r["alpha_exp"],
                    "alpha_scf": r["alpha_scf"],
                    "alpha_py_df": round(alphas["df"], 5),
                    "alpha_py_hem": round(alphas["hem"], 5),
                    "x_eq_py": round(x_eq_meas, 5),
                    "dp_kgcm2_py": round(dp_kgcm2, 4),
                }
            )

        valid = [c for c in case_res if not c["clipped_gt_08"] and c["alpha_exp"] is not None]
        err_df = np.array([c["alpha_py_df"] - c["alpha_exp"] for c in valid])
        err_hem = np.array([c["alpha_py_hem"] - c["alpha_exp"] for c in valid])
        err_scf = np.array([c["alpha_scf"] - c["alpha_exp"] for c in valid])
        oecd = [c for c in valid if c["oecd_selected"]]
        err_df_oecd = np.array([c["alpha_py_df"] - c["alpha_exp"] for c in oecd])
        err_scf_oecd = np.array([c["alpha_scf"] - c["alpha_exp"] for c in oecd])

        out[ch_type] = {
            "cases": case_res,
            "stats_py_df": _stats(err_df),
            "stats_py_hem": _stats(err_hem),
            "stats_scf": _stats(err_scf),
            "stats_oecd_py_df": _stats(err_df_oecd),
            "stats_oecd_scf": _stats(err_scf_oecd),
        }
        sd = out[ch_type]["stats_py_df"]
        sh = out[ch_type]["stats_py_hem"]
        ss = out[ch_type]["stats_scf"]
        print(
            f"  {ch_type} (N={len(valid):2d}): "
            f"PySub(DF) mean={sd['mean_err']:+.4f} rmse={sd['rmse_nm1']:.4f} (±0.05: {sd['within_005_pct']:4.1f}%) | "
            f"PySub(HEM) rmse={sh['rmse_nm1']:.4f} | "
            f"SCF mean={ss['mean_err']:+.4f} rmse={ss['rmse_nm1']:.4f} (±0.05: {ss['within_005_pct']:4.1f}%)",
            flush=True,
        )
    return out


def run_section_32_mixing_a1(
    dataset: dict[str, Any], fluid: FluidTable2D, backend: NumbaCPUBackend
) -> dict[str, Any]:
    """Section 3.2: Single-Phase Mixing Bundle A1 (59 tests x 36 subchannels = 2,124 pts)."""
    print(
        "\n=== Section 3.2: Single-Phase Mixing Calibration (Assembly A1, 59 tests x 36 ch) ===",
        flush=True,
    )
    rows = dataset["vol1"]["A1"]
    sweep_configs = [
        ("beta_0.10", 0.10, "none", 0.0),
        ("beta_0.08", 0.08, "none", 0.0),
        ("beta_0.06", 0.06, "none", 0.0),
        ("beta_0.05", 0.05, "none", 0.0),
        ("beta_0.04", 0.04, "none", 0.0),
        ("beta_0.03", 0.03, "none", 0.0),
        ("beta_0.02", 0.02, "none", 0.0),
        ("beta_0.01", 0.01, "none", 0.0),
        ("native_mv_b0.02", 0.02, "checkerboard_swirl", 0.015),
        ("native_mv_b0.05", 0.05, "checkerboard_swirl", 0.015),
    ]

    sweep_summary = []
    best_key = ""
    best_rmse = 1e9
    best_t_py_all: list[list[float]] = []
    beta006_t_py_all: list[list[float]] = []

    corners = [0, 5, 30, 35]
    central = [r * 6 + c for r in range(1, 5) for c in range(1, 5)]
    side = [i for i in range(36) if i not in corners and i not in central]

    for label, beta, vpat, db_mv in sweep_configs:
        geom, _, gt_mask = build_bundle_geometry(
            "A1", n_z=27, vane_pattern=vpat, delta_beta_mv=db_mv
        )
        all_err: list[float] = []
        all_t_py: list[list[float]] = []
        max_mass_err = 0.0
        max_energy_err = 0.0
        n_nonconv = 0
        for r in rows:
            p_pa = r["p_kgcm2"] * KGCM2_TO_PA
            g_si = r["g_1e6_kghrm2"] * G_TO_SI
            q_w = r["power_mw"] * 1.0e6
            t_in_k = r["t_in_c"] + 273.15
            h_in = enthalpy_from_pt(fluid, p_pa, t_in_k)
            q_ch = build_bundle_power("A1", geom, q_w, gt_mask)

            st, _, ok = solve_robust(
                backend,
                geom,
                fluid,
                g_si * geom.area,
                h_in,
                p_pa,
                q_ch,
                beta_mixing=beta,
                two_phase=False,
                tol=1e-7,
            )
            if (
                not ok
                or not np.all(np.isfinite(st.temperature[-1, :]))
                or float(np.sum(st.mass_flow[0, :])) <= 0.0
            ):
                n_nonconv += 1
                all_t_py.append([float("nan")] * 36)
                continue
            t_out_c = st.temperature[-1, :] - 273.15
            t_exp = np.asarray(r["t_exp_36"], dtype=np.float64)
            all_err.extend((t_out_c - t_exp).tolist())
            all_t_py.append([round(float(x), 3) for x in t_out_c])

            m_in_tot = float(np.sum(st.mass_flow[0, :]))
            m_err = abs(float(np.sum(st.mass_flow[-1, :])) - m_in_tot) / m_in_tot
            e_in = float(np.sum(st.mass_flow[0, :] * st.enthalpy[0, :]))
            e_out = float(np.sum(st.mass_flow[-1, :] * st.enthalpy[-1, :]))
            e_err = abs((e_out - e_in) - q_w) / max(q_w, e_in)
            max_mass_err = max(max_mass_err, m_err)
            max_energy_err = max(max_energy_err, e_err)

        arr_e = np.asarray(all_err, dtype=np.float64)
        mean_e = float(np.mean(arr_e))
        std_e = float(np.std(arr_e, ddof=1))
        rmse_e = float(np.sqrt(np.sum(arr_e * arr_e) / (len(arr_e) - 1)))
        w10 = 100.0 * float(np.mean(np.abs(arr_e) <= 10.0))
        sweep_summary.append(
            {
                "label": label,
                "beta": beta,
                "vane_pattern": vpat,
                "delta_beta_mv": db_mv,
                "n_conv_tests": len(rows) - n_nonconv,
                "n_points": len(arr_e),
                "mean_err_c": round(mean_e, 3),
                "std_c": round(std_e, 3),
                "rmse_c": round(rmse_e, 3),
                "within_10c_pct": round(w10, 1),
                "max_mass_err": max_mass_err,
                "max_energy_err": max_energy_err,
            }
        )
        print(
            f"  {label:<16s} ({len(rows)-n_nonconv:2d}/59): mean={mean_e:+6.2f} C | "
            f"std={std_e:5.2f} C | rmse={rmse_e:5.2f} C | within ±10C={w10:5.1f}% | "
            f"cons(m={max_mass_err:.1e}, E={max_energy_err:.1e})",
            flush=True,
        )
        if rmse_e < best_rmse and vpat == "none":
            best_rmse = rmse_e
            best_key = label
            best_t_py_all = all_t_py
        if label == "beta_0.06":
            beta006_t_py_all = all_t_py

    scf_err = np.concatenate(
        [np.asarray(r["t_scf_36"]) - np.asarray(r["t_exp_36"]) for r in rows]
    )
    scf_stats = {
        "mean_err_c": round(float(np.mean(scf_err)), 3),
        "std_c": round(float(np.std(scf_err, ddof=1)), 3),
        "rmse_c": round(float(np.sqrt(np.sum(scf_err * scf_err) / (len(scf_err) - 1))), 3),
        "within_10c_pct": round(100.0 * float(np.mean(np.abs(scf_err) <= 10.0)), 1),
    }
    print(
        f"  SUBCHANFLOW(0.06): mean={scf_stats['mean_err_c']:+6.2f} C | "
        f"std={scf_stats['std_c']:5.2f} C | rmse={scf_stats['rmse_c']:5.2f} C | "
        f"within ±10C={scf_stats['within_10c_pct']:5.1f}%",
        flush=True,
    )

    oecd_ids = {
        "01-5343", "01-5342", "01-5215", "01-5125", "01-5237",
        "01-6232", "01-6233", "01-1237", "01-5252",
    }
    oecd_9 = []
    for k, r in enumerate(rows):
        if r["run_id"] in oecd_ids:
            te = np.asarray(r["t_exp_36"])
            ts = np.asarray(r["t_scf_36"])
            tp = np.asarray(beta006_t_py_all[k])
            oecd_9.append(
                {
                    "run_id": r["run_id"],
                    "py_corner": round(float(np.mean((tp - te)[corners])), 3),
                    "py_central": round(float(np.mean((tp - te)[central])), 3),
                    "py_side": round(float(np.mean((tp - te)[side])), 3),
                    "scf_corner": round(float(np.mean((ts - te)[corners])), 3),
                    "scf_central": round(float(np.mean((ts - te)[central])), 3),
                    "scf_side": round(float(np.mean((ts - te)[side])), 3),
                }
            )

    return {
        "sweep": sweep_summary,
        "best_const_beta_label": best_key,
        "scf_stats": scf_stats,
        "oecd_9_breakdown": oecd_9,
        "t_exp_all": [r["t_exp_36"] for r in rows],
        "t_scf_all": [r["t_scf_36"] for r in rows],
        "t_py_beta006_all": beta006_t_py_all,
        "t_py_best_all": best_t_py_all,
    }


def run_section_33_bundle_void(
    dataset: dict[str, Any],
    fluid: FluidTable2D,
    backend: NumbaCPUBackend,
    beta_opt: float = 0.06,
    void_model: str = "chexal_lellouche",
    subcooled_model: str = "bowring",
    two_phase_mixing: str = "beus",
    beus_theta_m: float = 5.0,
    void_drift: str = "none",
    void_drift_km: float = 1.4,
) -> dict[str, Any]:
    """Section 3.3: Steady-State Bundle Void Fraction (B5 N=73 + B5-B8 quality check)."""
    print(
        f"\n=== Section 3.3: Steady-State Bundle Void Fraction "
        f"(void={void_model}, sub={subcooled_model}, tp_mix={two_phase_mixing}({beus_theta_m:.1f}), "
        f"vd={void_drift}({void_drift_km:.2f}), beta={beta_opt}) ===",
        flush=True,
    )
    central4 = [14, 15, 20, 21]
    z_levels = {"lower": 2.216, "middle": 2.669, "upper": 3.177}

    geom_b5, _, gt_b5 = build_bundle_geometry("B5", n_z=24, vane_pattern="none", delta_beta_mv=0.0)
    b5_cases = []
    max_mass_err = 0.0
    max_energy_err = 0.0
    n_fallback_b5 = 0
    dp_series5_oecd = []

    for r in dataset["vol1"]["B5"]:
        p_pa = r["p_kgcm2"] * KGCM2_TO_PA
        g_si = r["g_1e6_kghrm2"] * G_TO_SI
        q_w = r["power_kw"] * 1.0e3
        t_in_k = r["t_in_c"] + 273.15
        h_in = enthalpy_from_pt(fluid, p_pa, t_in_k)
        q_ch = build_bundle_power("B5", geom_b5, q_w, gt_b5)

        st, m, ok = solve_robust(
            backend,
            geom_b5,
            fluid,
            g_si * geom_b5.area,
            h_in,
            p_pa,
            q_ch,
            beta_mixing=beta_opt,
            two_phase=True,
            void_model=void_model,
            subcooled_boiling=True,
            subcooled_boiling_model=subcooled_model,
            two_phase_mixing_model=two_phase_mixing,
            beus_theta_m=beus_theta_m,
            void_drift_model=void_drift,
            void_drift_km=void_drift_km,
            tol=1e-6,
        )
        if not ok:
            n_fallback_b5 += 1
        alpha_c4 = np.mean(st.void_fraction[:, central4], axis=1)
        m_tot = np.sum(st.mass_flow, axis=1)
        x_b_prof = np.sum(st.mass_flow * st.quality_eq, axis=1) / np.maximum(m_tot, 1e-12)
        dp_avg = float(
            np.sum(st.mass_flow[-1, :] * st.pressure_drop_total[-1, :])
            / np.sum(st.mass_flow[-1, :])
        )

        entry: dict[str, Any] = {
            "run_id": r["run_id"],
            "p_mpa": round(p_pa * 1e-6, 3),
            "g_si": round(g_si, 1),
            "power_kw": r["power_kw"],
            "t_in_c": r["t_in_c"],
            "oecd_selected": bool(r.get("oecd_selected", False)),
            "iters": int(m["iterations"]),
            "res_p": float(m["res_pressure"]),
            "dp_kgcm2_py": round(dp_avg / KGCM2_TO_PA, 4),
        }
        for lvl, zm in z_levels.items():
            entry[f"alpha_exp_{lvl}"] = r[f"alpha_exp_{lvl}"]
            entry[f"alpha_scf_{lvl}"] = r[f"alpha_scf_{lvl}"]
            entry[f"alpha_py_{lvl}"] = round(float(np.interp(zm, geom_b5.z_nodes, alpha_c4)), 5)
            entry[f"x_bundle_py_{lvl}"] = round(float(np.interp(zm, geom_b5.z_nodes, x_b_prof)), 5)
        if "x_recalc_aii1" in r:
            entry["x_recalc_aii1"] = r["x_recalc_aii1"]
            dp_series5_oecd.append({"run_id": r["run_id"], "dp_kgcm2_py": entry["dp_kgcm2_py"]})
        b5_cases.append(entry)

        m_in_tot = float(np.sum(st.mass_flow[0, :]))
        m_err = abs(float(np.sum(st.mass_flow[-1, :])) - m_in_tot) / m_in_tot
        e_in = float(np.sum(st.mass_flow[0, :] * st.enthalpy[0, :]))
        e_out = float(np.sum(st.mass_flow[-1, :] * st.enthalpy[-1, :]))
        e_err = abs((e_out - e_in) - q_w) / max(q_w, e_in)
        max_mass_err = max(max_mass_err, m_err)
        max_energy_err = max(max_energy_err, e_err)

    b5_stats: dict[str, Any] = {"max_mass_err": max_mass_err, "max_energy_err": max_energy_err}
    for lvl in ("lower", "middle", "upper"):
        ep = np.array([c[f"alpha_py_{lvl}"] - c[f"alpha_exp_{lvl}"] for c in b5_cases])
        es = np.array([c[f"alpha_scf_{lvl}"] - c[f"alpha_exp_{lvl}"] for c in b5_cases])
        n = len(ep)
        b5_stats[lvl] = {
            "py_mean": round(float(np.mean(ep)), 4),
            "py_std": round(float(np.std(ep, ddof=1)), 4),
            "py_rmse": round(float(np.sqrt(np.sum(ep * ep) / (n - 1))), 4),
            "py_within_005_pct": round(100.0 * float(np.mean(np.abs(ep) <= 0.05)), 1),
            "scf_mean": round(float(np.mean(es)), 4),
            "scf_std": round(float(np.std(es, ddof=1)), 4),
            "scf_rmse": round(float(np.sqrt(np.sum(es * es) / (n - 1))), 4),
            "scf_within_005_pct": round(100.0 * float(np.mean(np.abs(es) <= 0.05)), 1),
        }
        sl = b5_stats[lvl]
        print(
            f"  B5 {lvl:6s} (N={n}): "
            f"PySub mean={sl['py_mean']:+.4f} rmse={sl['py_rmse']:.4f} (±0.05: {sl['py_within_005_pct']:4.1f}%) | "
            f"SCF mean={sl['scf_mean']:+.4f} rmse={sl['scf_rmse']:.4f} (±0.05: {sl['scf_within_005_pct']:4.1f}%)",
            flush=True,
        )
    print(
        f"  B5 conservation: max_mass={max_mass_err:.2e}, max_energy={max_energy_err:.2e}, "
        f"non_strict_conv={n_fallback_b5}",
        flush=True,
    )

    quality_check: dict[str, Any] = {}
    for bname in ("B5", "B6", "B7", "B8"):
        geom_b, _, gt_b = build_bundle_geometry(
            bname, n_z=24, vane_pattern="none", delta_beta_mv=0.0
        )
        q_errs = []
        oecd_rows = [r for r in dataset["vol1"][bname] if "x_recalc_aii1" in r]
        for r in oecd_rows:
            p_pa = r["p_kgcm2"] * KGCM2_TO_PA
            g_si = r["g_1e6_kghrm2"] * G_TO_SI
            q_w = r["power_kw"] * 1.0e3
            t_in_k = r["t_in_c"] + 273.15
            h_in = enthalpy_from_pt(fluid, p_pa, t_in_k)
            q_ch = build_bundle_power(bname, geom_b, q_w, gt_b)
            st, _, _ = solve_robust(
                backend,
                geom_b,
                fluid,
                g_si * geom_b.area,
                h_in,
                p_pa,
                q_ch,
                beta_mixing=beta_opt,
                two_phase=True,
                void_model=void_model,
                subcooled_boiling=True,
                subcooled_boiling_model=subcooled_model,
                two_phase_mixing_model=two_phase_mixing,
                beus_theta_m=beus_theta_m,
                void_drift_model=void_drift,
                void_drift_km=void_drift_km,
                tol=1e-6,
            )
            m_tot = np.sum(st.mass_flow, axis=1)
            x_b_prof = np.sum(st.mass_flow * st.quality_eq, axis=1) / np.maximum(m_tot, 1e-12)
            for idx_z, zm in enumerate((2.216, 2.669, 3.177)):
                x_py = float(np.interp(zm, geom_b.z_nodes, x_b_prof))
                q_errs.append(x_py - float(r["x_recalc_aii1"][idx_z]))
        arr_qe = np.asarray(q_errs)
        quality_check[bname] = {
            "n_points": len(q_errs),
            "mean_x_err": round(float(np.mean(arr_qe)), 5),
            "rmse_x_err": round(float(np.sqrt(np.mean(arr_qe ** 2))), 5),
        }
        print(
            f"  {bname} Table AII-1 Quality Check ({len(q_errs)} pts): "
            f"mean_err={quality_check[bname]['mean_x_err']:+.5f}, "
            f"rmse={quality_check[bname]['rmse_x_err']:.5f}",
            flush=True,
        )

    return {
        "b5_cases": b5_cases,
        "b5_stats": b5_stats,
        "quality_aii1_check": quality_check,
        "dp_series5_oecd": dp_series5_oecd,
    }


def run_section_34_transient_b7_quasi_steady(
    dataset: dict[str, Any],
    fluid: FluidTable2D,
    backend: NumbaCPUBackend,
    beta_opt: float = 0.06,
    void_model: str = "chexal_lellouche",
    subcooled_model: str = "bowring",
    two_phase_mixing: str = "beus",
    beus_theta_m: float = 5.0,
    void_drift: str = "none",
    void_drift_km: float = 1.4,
) -> dict[str, Any]:
    """Section 3.4: Quasi-steady-state evaluation of Bundle B7 transients (7T: PI/FR/DP/TI)."""
    print(
        f"\n=== Section 3.4: Bundle B7 Transients (Quasi-Steady Evaluation, "
        f"void={void_model}, sub={subcooled_model}, tp_mix={two_phase_mixing}({beus_theta_m:.1f}), "
        f"vd={void_drift}({void_drift_km:.2f}), beta={beta_opt}) ===",
        flush=True,
    )
    geom_b7, _, gt_b7 = build_bundle_geometry("B7", n_z=24, vane_pattern="none", delta_beta_mv=0.0)
    central4 = [14, 15, 20, 21]
    z_levels = {"lower": 2.216, "middle": 2.669, "upper": 3.177}

    out: dict[str, Any] = {}
    dp_7t_initial_kgcm2 = 0.0

    for name in ("7T_PI", "7T_FR", "7T_DP", "7T_TI"):
        rows = dataset["vol1"][name]
        st_warm: SubchannelState | None = None
        py_curves: dict[str, list[list[float]]] = {"lower": [], "middle": [], "upper": []}

        for idx, r in enumerate(rows):
            p_pa = r["p_kgcm2"] * KGCM2_TO_PA
            g_si = r["g_1e6_kghrm2"] * G_TO_SI
            q_w = r["power_kw"] * 1.0e3
            t_in_k = r["t_in_c"] + 273.15
            h_in = enthalpy_from_pt(fluid, p_pa, t_in_k)
            q_ch = build_bundle_power("B7", geom_b7, q_w, gt_b7)

            st, _, ok = solve_robust(
                backend,
                geom_b7,
                fluid,
                g_si * geom_b7.area,
                h_in,
                p_pa,
                q_ch,
                beta_mixing=beta_opt,
                two_phase=True,
                void_model=void_model,
                subcooled_boiling=True,
                subcooled_boiling_model=subcooled_model,
                two_phase_mixing_model=two_phase_mixing,
                beus_theta_m=beus_theta_m,
                void_drift_model=void_drift,
                void_drift_km=void_drift_km,
                tol=1e-6,
                warm_state=st_warm,
            )
            if ok:
                st_warm = st
            if name == "7T_PI" and idx == 0:
                dp_7t_initial_kgcm2 = (
                    float(
                        np.sum(st.mass_flow[-1, :] * st.pressure_drop_total[-1, :])
                        / np.sum(st.mass_flow[-1, :])
                    )
                    / KGCM2_TO_PA
                )

            alpha_c4 = np.mean(st.void_fraction[:, central4], axis=1)
            for lvl, zm in z_levels.items():
                py_curves[lvl].append(
                    [r["t_s"], round(float(np.interp(zm, geom_b7.z_nodes, alpha_c4)), 5)]
                )

        svg_tr = dataset["transient_b7_svg"][name]
        tr_stats = {}
        for lvl in ("lower", "middle", "upper"):
            exp_arr = np.asarray(svg_tr["exp"][lvl])
            scf_arr = np.asarray(svg_tr["scf"][lvl])
            py_arr = np.asarray(py_curves[lvl])
            py_at_exp = np.interp(exp_arr[:, 0], py_arr[:, 0], py_arr[:, 1])
            scf_at_exp = np.interp(exp_arr[:, 0], scf_arr[:, 0], scf_arr[:, 1])
            e_py = py_at_exp - exp_arr[:, 1]
            e_scf = scf_at_exp - exp_arr[:, 1]
            tr_stats[lvl] = {
                "py_rmse": round(float(np.sqrt(np.mean(e_py ** 2))), 4),
                "py_bias": round(float(np.mean(e_py)), 4),
                "scf_rmse": round(float(np.sqrt(np.mean(e_scf ** 2))), 4),
                "scf_bias": round(float(np.mean(e_scf)), 4),
            }
        out[name] = {"py_quasi_steady": py_curves, "stats": tr_stats}
        print(
            f"  {name}: RMSE(L/M/U) "
            f"PySub(QS)=({tr_stats['lower']['py_rmse']:.3f}, {tr_stats['middle']['py_rmse']:.3f}, {tr_stats['upper']['py_rmse']:.3f}) | "
            f"SCF=({tr_stats['lower']['scf_rmse']:.3f}, {tr_stats['middle']['scf_rmse']:.3f}, {tr_stats['upper']['scf_rmse']:.3f})",
            flush=True,
        )

    print(
        f"  [Ex I-4] 7T-PI initial bundle pressure drop: "
        f"PySub={dp_7t_initial_kgcm2:.3f} kg/cm^2 (PSBT Ref ~1.60, SCF ~2.02)",
        flush=True,
    )
    out["dp_7t_initial_kgcm2"] = round(dp_7t_initial_kgcm2, 4)
    return out


def _run_one_transient_b7_case(
    task: tuple[
        str,
        list[dict[str, Any]],
        dict[str, Any],
        str,
        float,
        str,
        str,
        str,
        float,
        str,
        float,
        float,
        int,
    ],
) -> tuple[str, dict[str, list[list[float]]], dict[str, dict[str, float]], float, float, float]:
    (
        name,
        rows,
        svg_tr,
        fluid_npz_str,
        beta_opt,
        void_model,
        subcooled_model,
        two_phase_mixing,
        beus_theta_m,
        void_drift,
        void_drift_km,
        transient_dt,
        n_insulator_rings,
    ) = task
    warnings.filterwarnings("ignore", category=MatrixRankWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t0 = time.perf_counter()
    fluid = FluidTable2D.load_npz(fluid_npz_str)
    backend = NumbaCPUBackend()
    geom_b7, n_rods_b7, gt_b7 = build_bundle_geometry(
        "B7", n_z=24, vane_pattern="none", delta_beta_mv=0.0
    )
    heater_spec = build_psbt_heater_rod_spec("B7", geom_b7, n_insulator_rings=n_insulator_rings)
    q_rod_unit, _ = build_bundle_rod_power("B7", geom_b7, 1.0)
    central4 = [14, 15, 20, 21]
    z_levels = {"lower": 2.216, "middle": 2.669, "upper": 3.177}
    cfg = SolverConfig(
        max_outer_iter=300,
        tol_pressure=1.0e-6,
        tol_enthalpy=1.0e-6,
        relax_axial_flow=0.50,
        relax_crossflow=0.30,
        relax_pressure=0.30,
        k_lateral=0.5,
        beta_mixing=beta_opt,
        two_phase=True,
        void_model=void_model,
        subcooled_boiling=True,
        subcooled_boiling_model=subcooled_model,
        two_phase_mixing_model=two_phase_mixing,
        beus_theta_m=beus_theta_m,
        void_drift_model=void_drift,
        void_drift_km=void_drift_km,
        transient_auto_substep=True,
        transient_dt_min=1.0e-4,
        transient_max_picard=20,
        transient_tol_t_clad=1.0e-3,
        transient_tol_q_wall=1.0e-5,
    )

    t_arr = np.asarray([float(r["t_s"]) for r in rows], dtype=np.float64)
    p_arr = np.asarray([float(r["p_kgcm2"]) * KGCM2_TO_PA for r in rows], dtype=np.float64)
    g_arr = np.asarray([float(r["g_1e6_kghrm2"]) * G_TO_SI for r in rows], dtype=np.float64)
    q_arr = np.asarray([float(r["power_kw"]) * 1.0e3 for r in rows], dtype=np.float64)
    tin_arr = np.asarray([float(r["t_in_c"]) + 273.15 for r in rows], dtype=np.float64)

    sess = SubchannelSession(
        geom=geom_b7,
        fluid=fluid,
        backend=backend,
        config=cfg,
        fuel_spec=heater_spec,
        n_rods_side=n_rods_b7,
        guide_tube_mask=gt_b7,
    )
    t_cur = float(t_arr[0])
    h_in0 = enthalpy_from_pt(fluid, float(p_arr[0]), float(tin_arr[0]))
    q_ch0 = build_bundle_power("B7", geom_b7, float(q_arr[0]), gt_b7)
    st0, _, _ = solve_robust(
        backend,
        geom_b7,
        fluid,
        float(g_arr[0]) * geom_b7.area,
        h_in0,
        float(p_arr[0]),
        q_ch0,
        beta_mixing=beta_opt,
        two_phase=True,
        void_model=void_model,
        subcooled_boiling=True,
        subcooled_boiling_model=subcooled_model,
        two_phase_mixing_model=two_phase_mixing,
        beus_theta_m=beus_theta_m,
        void_drift_model=void_drift,
        void_drift_km=void_drift_km,
        chf_model="epri",
        tol=1.0e-6,
    )
    sess.state = st0.copy()
    sess.set_inlet_bc(
        float(g_arr[0]) * geom_b7.area,
        np.full(geom_b7.n_ch, h_in0, dtype=np.float64),
        float(p_arr[0]),
    )
    sess.set_linear_power(float(q_arr[0]) * q_rod_unit)
    m0 = sess.solve_monitored(dt=None)
    if m0.get("converged", 0.0) < 0.5 or not bool(np.all(np.isfinite(sess.state.enthalpy))):
        sess.state = st0.copy()
        sess.config = replace(
            cfg,
            relax_axial_flow=0.16,
            relax_crossflow=0.08,
            relax_pressure=0.10,
            max_outer_iter=500,
        )
        sess.set_inlet_bc(
            float(g_arr[0]) * geom_b7.area,
            np.full(geom_b7.n_ch, h_in0, dtype=np.float64),
            float(p_arr[0]),
        )
        sess.set_linear_power(float(q_arr[0]) * q_rod_unit)
        m0 = sess.solve_monitored(dt=None)
        sess.config = cfg
        if m0.get("converged", 0.0) < 0.5 or not bool(np.all(np.isfinite(sess.state.enthalpy))):
            raise RuntimeError(f"PSBT {name} falhou na inicialização estacionária em t={t_cur:.2f} s.")

    py_curves: dict[str, list[list[float]]] = {"lower": [], "middle": [], "upper": []}

    def _rec(t_val: float) -> None:
        alpha_c4 = np.mean(sess.state.void_fraction[:, central4], axis=1)
        for lvl, zm in z_levels.items():
            py_curves[lvl].append(
                [round(float(t_val), 3), round(float(np.interp(zm, geom_b7.z_nodes, alpha_c4)), 5)]
            )

    _rec(t_cur)
    t_end = float(t_arr[-1])
    next_row_idx = 1
    case_max_mass_err = 0.0
    case_max_energy_err = 0.0
    while t_cur < t_end - 1.0e-9:
        t_target_row = float(t_arr[next_row_idx]) if next_row_idx < len(t_arr) else t_end
        dt_step = min(float(transient_dt), t_target_row - t_cur, t_end - t_cur)
        t_next = t_cur + dt_step
        p_n = float(np.interp(t_next, t_arr, p_arr))
        g_n = float(np.interp(t_next, t_arr, g_arr))
        q_n = float(np.interp(t_next, t_arr, q_arr))
        tin_n = float(np.interp(t_next, t_arr, tin_arr))
        h_in_n = enthalpy_from_pt(fluid, p_n, tin_n)
        sess.set_inlet_bc(
            g_n * geom_b7.area,
            np.full(geom_b7.n_ch, h_in_n, dtype=np.float64),
            p_n,
        )
        sess.set_linear_power(q_n * q_rod_unit)
        met = sess.solve_monitored(dt=dt_step)
        if met.get("converged", 0.0) < 0.5:
            sess.config = replace(
                cfg,
                relax_axial_flow=0.28,
                relax_crossflow=0.14,
                relax_pressure=0.18,
                max_outer_iter=400,
            )
            met = sess.solve_monitored(dt=dt_step)
            sess.config = cfg
        if met.get("converged", 0.0) < 0.5:
            raise RuntimeError(f"PSBT {name} não convergiu em t={t_next:.2f} s.")
        case_max_mass_err = max(case_max_mass_err, float(met.get("mass_balance_error", 0.0)))
        case_max_energy_err = max(case_max_energy_err, float(met.get("energy_balance_error", 0.0)))
        t_cur = t_next
        if t_cur >= t_target_row - 1.0e-9:
            _rec(t_cur)
            next_row_idx += 1

    stats_update: dict[str, dict[str, float]] = {}
    for lvl in ("lower", "middle", "upper"):
        exp_arr = np.asarray(svg_tr["exp"][lvl])
        py_arr = np.asarray(py_curves[lvl])
        py_at_exp = np.interp(exp_arr[:, 0], py_arr[:, 0], py_arr[:, 1])
        e_py = py_at_exp - exp_arr[:, 1]
        stats_update[lvl] = {
            "py_trans_rmse": round(float(np.sqrt(np.mean(e_py ** 2))), 4),
            "py_trans_bias": round(float(np.mean(e_py)), 4),
        }
    return name, py_curves, stats_update, case_max_mass_err, case_max_energy_err, time.perf_counter() - t0


def run_section_34_transient_b7_dynamic(
    dataset: dict[str, Any],
    fluid_npz_path: Path,
    qs_out: dict[str, Any],
    *,
    beta_opt: float = 0.06,
    void_model: str = "chexal_lellouche",
    subcooled_model: str = "bowring",
    two_phase_mixing: str = "beus",
    beus_theta_m: float = 5.0,
    void_drift: str = "none",
    void_drift_km: float = 1.4,
    transient_dt: float = 0.2,
    n_insulator_rings: int = 4,
    workers: int = 0,
) -> dict[str, Any]:
    """Section 3.4 dynamic implicit transient (dt > 0) for Bundle B7 (7T_PI/FR/DP/TI)."""
    n_workers = min(4, max(1, os.cpu_count() or 2)) if workers <= 0 else workers
    print(
        f"\n=== Section 3.4 (Dynamic Transient): Bundle B7 (dt={transient_dt:.2f} s, "
        f"Inconel-600 + BN({n_insulator_rings}), workers={n_workers}) ===",
        flush=True,
    )
    tasks = [
        (
            name,
            dataset["vol1"][name],
            dataset["transient_b7_svg"][name],
            str(fluid_npz_path),
            beta_opt,
            void_model,
            subcooled_model,
            two_phase_mixing,
            beus_theta_m,
            void_drift,
            void_drift_km,
            transient_dt,
            n_insulator_rings,
        )
        for name in ("7T_PI", "7T_FR", "7T_DP", "7T_TI")
    ]
    max_mass_err = 0.0
    max_energy_err = 0.0

    def _consume(
        res: tuple[str, dict[str, list[list[float]]], dict[str, dict[str, float]], float, float, float],
    ) -> None:
        nonlocal max_mass_err, max_energy_err
        name, py_curves, stats_update, cm, ce, elapsed_s = res
        for lvl in ("lower", "middle", "upper"):
            qs_out[name]["stats"][lvl].update(stats_update[lvl])
        qs_out[name]["py_trans"] = py_curves
        max_mass_err = max(max_mass_err, cm)
        max_energy_err = max(max_energy_err, ce)
        st = qs_out[name]["stats"]
        print(
            f"  {name} ({elapsed_s:5.1f}s): RMSE(L/M/U) "
            f"PySub(QS)=({st['lower']['py_rmse']:.3f}, {st['middle']['py_rmse']:.3f}, {st['upper']['py_rmse']:.3f}) | "
            f"PySub(Tr)=({st['lower']['py_trans_rmse']:.3f}, {st['middle']['py_trans_rmse']:.3f}, {st['upper']['py_trans_rmse']:.3f}) | "
            f"SCF=({st['lower']['scf_rmse']:.3f}, {st['middle']['scf_rmse']:.3f}, {st['upper']['scf_rmse']:.3f})",
            flush=True,
        )

    if n_workers == 1:
        for t in tasks:
            _consume(_run_one_transient_b7_case(t))
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for res in pool.map(_run_one_transient_b7_case, tasks):
                _consume(res)

    qs_out["transient_7t_max_mass_err"] = max_mass_err
    qs_out["transient_7t_max_energy_err"] = max_energy_err
    print(
        f"  [Conservação 7T Trans.] max_mass_err={max_mass_err:.2e} | max_energy_err={max_energy_err:.2e}",
        flush=True,
    )
    return qs_out


def find_critical_power_w3(
    bundle: str,
    geom: SubchannelGeometry,
    gt_mask: NDArray[np.bool_] | None,
    fluid: FluidTable2D,
    backend: NumbaCPUBackend,
    p_pa: float,
    g_si: float,
    t_in_k: float,
    beta_opt: float = 0.06,
    q_init_mw: float = 3.5,
    chf_model: str = "epri",
    void_model: str = "chexal_lellouche",
    subcooled_model: str = "bowring",
    two_phase_mixing: str = "beus",
    beus_theta_m: float = 5.0,
    void_drift: str = "none",
    void_drift_km: float = 1.4,
) -> tuple[float, float, str, int]:
    """Find steady-state critical power Q [MW] where min_dnbr == 1.0."""
    h_in = enthalpy_from_pt(fluid, p_pa, t_in_k)
    q_unit = build_bundle_power(bundle, geom, 1.0e6, gt_mask)
    m_in = g_si * geom.area
    n_side = int(round(math.sqrt(geom.n_ch)))
    st_good: SubchannelState | None = None

    m_tot = float(np.sum(m_in))
    q_table_max_mw = max(0.4, min(14.0, m_tot * (fluid.h_max - 0.12e6 - h_in) * 1.0e-6))

    def eval_dnbr(q_mw: float) -> tuple[float, float, str]:
        nonlocal st_good
        st, m, ok = solve_robust(
            backend,
            geom,
            fluid,
            m_in,
            h_in,
            p_pa,
            q_mw * q_unit,
            beta_mixing=beta_opt,
            two_phase=True,
            void_model=void_model,
            subcooled_boiling=True,
            subcooled_boiling_model=subcooled_model,
            two_phase_mixing_model=two_phase_mixing,
            beus_theta_m=beus_theta_m,
            void_drift_model=void_drift,
            void_drift_km=void_drift_km,
            chf_model=chf_model,
            tol=1e-5,
            warm_state=st_good,
        )
        if ok:
            st_good = st
        min_dnbr = float(m["min_dnbr"])
        if not math.isfinite(min_dnbr) or min_dnbr <= 0.0:
            min_dnbr = 0.05
        idx_flat = int(np.argmin(np.where(np.isfinite(st.dnbr), st.dnbr, 1e9)))
        nz_idx, ch_idx = divmod(idx_flat, geom.n_ch)
        z_dnb = 0.5 * float(geom.z_nodes[nz_idx] + geom.z_nodes[nz_idx + 1])
        iy, ix = divmod(ch_idx, n_side)
        is_central = (1 <= ix <= n_side - 2) and (1 <= iy <= n_side - 2)
        return min_dnbr, z_dnb, ("central" if is_central else "peripheral")

    q_a = max(0.25, min(q_init_mw, q_table_max_mw * 0.92))
    d_a, z_dnb, rad_dnb = eval_dnbr(q_a)
    n_evals = 1

    if d_a > 1.0:
        q_lo, f_lo = q_a, math.log(max(d_a, 1e-6))
        q_hi, f_hi = q_a, f_lo
        while f_hi > 0.0 and q_hi < q_table_max_mw - 1e-5:
            step_fac = max(1.15, min(1.8, (d_a ** 0.85) * 1.08))
            q_hi = min(q_hi * step_fac, q_table_max_mw)
            d_hi, z_dnb, rad_dnb = eval_dnbr(q_hi)
            n_evals += 1
            f_hi = math.log(max(d_hi, 1e-6))
            if f_hi > 0.0:
                q_lo, f_lo, d_a = q_hi, f_hi, d_hi
            if n_evals >= 8:
                break
    else:
        q_hi, f_hi = q_a, math.log(max(d_a, 1e-6))
        q_lo, f_lo = q_a, f_hi
        while f_lo < 0.0 and q_lo > 0.08:
            step_fac = min(0.85, max(0.45, (d_a ** 0.85) * 0.92))
            q_lo = max(q_lo * step_fac, 0.08)
            d_lo, z_dnb, rad_dnb = eval_dnbr(q_lo)
            n_evals += 1
            f_lo = math.log(max(d_lo, 1e-6))
            if f_lo < 0.0:
                q_hi, f_hi, d_a = q_lo, f_lo, d_lo
            if n_evals >= 8:
                break

    if f_lo > 0.0 and f_hi < 0.0:
        for it in range(10):
            if q_hi - q_lo < 0.008:
                break
            if it % 3 != 2 and abs(f_lo - f_hi) > 1e-9:
                frac = min(0.85, max(0.15, f_lo / (f_lo - f_hi)))
            else:
                frac = 0.5
            q_mid = q_lo + frac * (q_hi - q_lo)
            d_mid, z_dnb, rad_dnb = eval_dnbr(q_mid)
            n_evals += 1
            f_mid = math.log(max(d_mid, 1e-6))
            if abs(f_mid) < 0.004:
                return q_mid, z_dnb, rad_dnb, n_evals
            if f_mid > 0.0:
                q_lo, f_lo = q_mid, f_mid
            else:
                q_hi, f_hi = q_mid, f_mid
        return 0.5 * (q_lo + q_hi), z_dnb, rad_dnb, n_evals

    return (q_hi if f_hi > 0.0 else q_lo), z_dnb, rad_dnb, n_evals


def _run_one_dnb_assembly(
    args: tuple[str, list[dict[str, Any]], str, float, str, str, str, str, float, str, float],
) -> tuple[str, dict[str, Any]]:
    (
        bname,
        rows,
        fluid_npz_str,
        beta_opt,
        chf_model,
        void_model,
        subcooled_model,
        two_phase_mixing,
        beus_theta_m,
        void_drift,
        void_drift_km,
    ) = args
    warnings.filterwarnings("ignore", category=MatrixRankWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t0 = time.perf_counter()
    fluid = FluidTable2D.load_npz(fluid_npz_str)
    backend = NumbaCPUBackend()
    geom, _, gt_mask = build_bundle_geometry(bname, n_z=24, vane_pattern="none", delta_beta_mv=0.0)
    cases_res = []
    for r in rows:
        p_pa = r["p_kgcm2"] * KGCM2_TO_PA
        g_si = r["g_1e6_kghrm2"] * G_TO_SI
        t_in_k = r["t_in_c"] + 273.15
        q_guess = float(r.get("q_crit_exp_mw") or (5.5 if bname == "A3" else 3.5))
        q_py, z_dnb, rad_dnb, _ = find_critical_power_w3(
            bname,
            geom,
            gt_mask,
            fluid,
            backend,
            p_pa,
            g_si,
            t_in_k,
            beta_opt=beta_opt,
            q_init_mw=q_guess,
            chf_model=chf_model,
            void_model=void_model,
            subcooled_model=subcooled_model,
            two_phase_mixing=two_phase_mixing,
            beus_theta_m=beus_theta_m,
            void_drift=void_drift,
            void_drift_km=void_drift_km,
        )
        cases_res.append(
            {
                "run_id": r["run_id"],
                "p_mpa": round(p_pa * 1e-6, 3),
                "g_si": round(g_si, 1),
                "t_in_c": r["t_in_c"],
                "clipped_gt_8mw": bool(r.get("clipped_gt_8mw", False)),
                "q_crit_exp_mw": r.get("q_crit_exp_mw"),
                "q_crit_scf_mw": r.get("q_crit_scf_mw"),
                "q_crit_py_mw": round(q_py, 4),
                "z_dnb_py_m": round(z_dnb, 3),
                "rad_dnb_py": rad_dnb,
            }
        )

    valid = [c for c in cases_res if c.get("q_crit_exp_mw") is not None]
    q_exp = np.array([c["q_crit_exp_mw"] for c in valid])
    q_py = np.array([c["q_crit_py_mw"] for c in valid])
    q_scf = np.array([c["q_crit_scf_mw"] for c in valid])
    rel_py = (q_py - q_exp) / q_exp
    rel_scf = (q_scf - q_exp) / q_exp
    abs_py = q_py - q_exp
    abs_scf = q_scf - q_exp
    n = len(valid)
    w3_mask = np.array([c["p_mpa"] >= 6.9 for c in valid])
    rel_py_w3 = rel_py[w3_mask] if np.any(w3_mask) else rel_py

    st_summary = {
        "n": n,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "py_mean_err_mw": round(float(np.mean(abs_py)), 4),
        "py_rmse_mw": round(float(np.sqrt(np.sum(abs_py ** 2) / (n - 1))), 4),
        "py_rel_bias_pct": round(100.0 * float(np.mean(rel_py)), 2),
        "py_rel_rmse_pct": round(100.0 * float(np.sqrt(np.sum(rel_py ** 2) / (n - 1))), 2),
        "py_rel_std_pct": round(100.0 * float(np.std(rel_py, ddof=1)), 2),
        "py_within_10pct": round(100.0 * float(np.mean(np.abs(rel_py) <= 0.10)), 1),
        "py_within_20pct": round(100.0 * float(np.mean(np.abs(rel_py) <= 0.20)), 1),
        "py_w3range_n": int(np.sum(w3_mask)),
        "py_w3range_rel_rmse_pct": round(
            100.0 * float(np.sqrt(np.sum(rel_py_w3 ** 2) / max(len(rel_py_w3) - 1, 1))), 2
        ),
        "py_w3range_within_10pct": round(100.0 * float(np.mean(np.abs(rel_py_w3) <= 0.10)), 1),
        "scf_mean_err_mw": round(float(np.mean(abs_scf)), 4),
        "scf_rmse_mw": round(float(np.sqrt(np.sum(abs_scf ** 2) / (n - 1))), 4),
        "scf_rel_bias_pct": round(100.0 * float(np.mean(rel_scf)), 2),
        "scf_rel_rmse_pct": round(100.0 * float(np.sqrt(np.sum(rel_scf ** 2) / (n - 1))), 2),
        "scf_within_10pct": round(100.0 * float(np.mean(np.abs(rel_scf) <= 0.10)), 1),
        "mean_z_dnb_py_m": round(float(np.mean([c["z_dnb_py_m"] for c in valid])), 3),
        "central_dnb_pct": round(
            100.0 * float(np.mean([c["rad_dnb_py"] == "central" for c in valid])), 1
        ),
    }
    return bname, {"cases": cases_res, "stats": st_summary}


def run_section_35_steady_dnb(
    dataset: dict[str, Any],
    fluid_npz_path: Path,
    beta_opt: float = 0.06,
    workers: int = 0,
    chf_model: str = "epri",
    void_model: str = "chexal_lellouche",
    subcooled_model: str = "bowring",
    two_phase_mixing: str = "beus",
    beus_theta_m: float = 5.0,
    void_drift: str = "none",
    void_drift_km: float = 1.4,
) -> dict[str, Any]:
    """Section 3.5: Steady-State Critical Heat Flux (A0, A2, A3, A4, A8, A13)."""
    n_workers = min(6, max(1, os.cpu_count() or 2)) if workers <= 0 else workers
    print(
        f"\n=== Section 3.5: Steady-State DNB / Critical Power "
        f"(A0-A13, chf={chf_model}, void={void_model}, sub={subcooled_model}, "
        f"tp_mix={two_phase_mixing}({beus_theta_m:.1f}), vd={void_drift}({void_drift_km:.2f}), "
        f"beta={beta_opt}, workers={n_workers}) ===",
        flush=True,
    )
    tasks = [
        (
            bname,
            dataset["vol1"][bname],
            str(fluid_npz_path),
            beta_opt,
            chf_model,
            void_model,
            subcooled_model,
            two_phase_mixing,
            beus_theta_m,
            void_drift,
            void_drift_km,
        )
        for bname in ("A0", "A2", "A3", "A4", "A8", "A13")
    ]
    out: dict[str, Any] = {}
    if n_workers == 1:
        results_iter = (_run_one_dnb_assembly(t) for t in tasks)
        for bname, res in results_iter:
            out[bname] = res
            s = res["stats"]
            print(
                f"  {bname:3s} (N={s['n']:2d}, {s['elapsed_s']:4.1f}s): "
                f"PySub bias={s['py_rel_bias_pct']:+5.1f}% rel_rmse={s['py_rel_rmse_pct']:5.1f}% "
                f"(±10%: {s['py_within_10pct']:4.1f}%) | "
                f"SCF bias={s['scf_rel_bias_pct']:+5.1f}% rel_rmse={s['scf_rel_rmse_pct']:5.1f}% "
                f"(±10%: {s['scf_within_10pct']:4.1f}%)",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for bname, res in pool.map(_run_one_dnb_assembly, tasks):
                out[bname] = res
                s = res["stats"]
                print(
                    f"  {bname:3s} (N={s['n']:2d}, {s['elapsed_s']:4.1f}s): "
                    f"PySub bias={s['py_rel_bias_pct']:+5.1f}% rel_rmse={s['py_rel_rmse_pct']:5.1f}% "
                    f"(±10%: {s['py_within_10pct']:4.1f}%) | "
                    f"SCF bias={s['scf_rel_bias_pct']:+5.1f}% rel_rmse={s['scf_rel_rmse_pct']:5.1f}% "
                    f"(±10%: {s['scf_within_10pct']:4.1f}%)",
                    flush=True,
                )
    return out


def run_section_36_transient_dnb_quasi_steady(
    dataset: dict[str, Any],
    fluid: FluidTable2D,
    backend: NumbaCPUBackend,
    beta_opt: float = 0.06,
    chf_model: str = "epri",
    void_model: str = "chexal_lellouche",
    subcooled_model: str = "bowring",
    two_phase_mixing: str = "beus",
    beus_theta_m: float = 5.0,
    void_drift: str = "none",
    void_drift_km: float = 1.4,
) -> list[dict[str, Any]]:
    """Section 3.6: Quasi-steady-state evaluation of Transient DNB (11T [A4] & 12T [A8])."""
    print(
        f"\n=== Section 3.6: Transient DNB (Quasi-Steady Evaluation, "
        f"chf={chf_model}, void={void_model}, sub={subcooled_model}, "
        f"tp_mix={two_phase_mixing}({beus_theta_m:.1f}), vd={void_drift}({void_drift_km:.2f}), "
        f"beta={beta_opt}) ===",
        flush=True,
    )
    geoms = {
        "A4": build_bundle_geometry("A4", n_z=24, vane_pattern="none", delta_beta_mv=0.0),
        "A8": build_bundle_geometry("A8", n_z=24, vane_pattern="none", delta_beta_mv=0.0),
    }
    results = []
    for entry in dataset["transient_dnb_table10"]:
        bname = entry["assembly"]
        geom, _, gt_mask = geoms[bname]
        q_unit = build_bundle_power(bname, geom, 1.0e6, gt_mask)
        rows = dataset["vol1"][entry["series"]]

        st_warm: SubchannelState | None = None
        dnbr_hist: list[list[float]] = []
        t_dnb_py: float | None = None
        q_dnb_py: float | None = None
        for idx, r in enumerate(rows):
            p_pa = r["p_kgcm2"] * KGCM2_TO_PA
            g_si = r["g_1e6_kghrm2"] * G_TO_SI
            q_mw = r["power_mw"]
            t_in_k = r["t_in_c"] + 273.15
            h_in = enthalpy_from_pt(fluid, p_pa, t_in_k)
            st, m, ok = solve_robust(
                backend,
                geom,
                fluid,
                g_si * geom.area,
                h_in,
                p_pa,
                q_mw * q_unit,
                beta_mixing=beta_opt,
                two_phase=True,
                void_model=void_model,
                subcooled_boiling=True,
                subcooled_boiling_model=subcooled_model,
                two_phase_mixing_model=two_phase_mixing,
                beus_theta_m=beus_theta_m,
                void_drift_model=void_drift,
                void_drift_km=void_drift_km,
                chf_model=chf_model,
                tol=1e-6,
                warm_state=st_warm,
            )
            if ok:
                st_warm = st
            d_min = float(m["min_dnbr"])
            dnbr_hist.append([r["t_s"], q_mw, round(d_min, 4)])
            if t_dnb_py is None and d_min <= 1.0:
                if idx > 0 and dnbr_hist[idx - 1][2] > 1.0:
                    t0, q0, d0 = dnbr_hist[idx - 1]
                    frac = (d0 - 1.0) / max(d0 - d_min, 1e-9)
                    t_dnb_py = t0 + frac * (r["t_s"] - t0)
                    q_dnb_py = q0 + frac * (q_mw - q0)
                else:
                    t_dnb_py = r["t_s"]
                    q_dnb_py = q_mw

        last_d = dnbr_hist[-1][2]
        if t_dnb_py is None or q_dnb_py is None:
            r_last = rows[-1]
            q_crit_end, _, _, _ = find_critical_power_w3(
                bname,
                geom,
                gt_mask,
                fluid,
                backend,
                r_last["p_kgcm2"] * KGCM2_TO_PA,
                r_last["g_1e6_kghrm2"] * G_TO_SI,
                r_last["t_in_c"] + 273.15,
                beta_opt=beta_opt,
                q_init_mw=r_last["power_mw"],
                chf_model=chf_model,
                void_model=void_model,
                subcooled_model=subcooled_model,
                two_phase_mixing=two_phase_mixing,
                beus_theta_m=beus_theta_m,
                void_drift=void_drift,
                void_drift_km=void_drift_km,
            )
            q_dnb_py = q_crit_end
            if len(rows) >= 6 and rows[-1]["power_mw"] > rows[-2]["power_mw"] + 1e-4:
                dq_dt = (rows[-1]["power_mw"] - rows[-5]["power_mw"]) / (
                    rows[-1]["t_s"] - rows[-5]["t_s"]
                )
                t_dnb_py = rows[-1]["t_s"] + (q_crit_end - rows[-1]["power_mw"]) / max(dq_dt, 1e-4)
            else:
                t_dnb_py = rows[-1]["t_s"]

        rec = {
            **entry,
            "py_qs_time_s": round(float(t_dnb_py), 2),
            "py_qs_power_mw": round(float(q_dnb_py), 3),
            "min_dnbr_end": round(float(last_d), 4),
            "reached_in_window": bool(last_d <= 1.0),
            "dnbr_history": dnbr_hist,
        }
        results.append(rec)
        print(
            f"  {rec['case']:6s}: Exp=({rec['exp_time_s']:5.1f}s, {rec['exp_power_mw']:.2f} MW) | "
            f"SCF=({rec['scf_time_s']:5.1f}s, {rec['scf_power_mw']:.2f} MW) | "
            f"PySub(QS)=({rec['py_qs_time_s']:5.1f}s, {rec['py_qs_power_mw']:.2f} MW, "
            f"min_dnbr_end={rec['min_dnbr_end']:.3f})",
            flush=True,
        )
    return results


def _run_one_transient_dnb_case(
    task: tuple[
        str,
        str,
        list[dict[str, Any]],
        float,
        float,
        str,
        float,
        str,
        str,
        str,
        str,
        float,
        str,
        float,
        float,
        int,
    ],
) -> tuple[str, float, float, float, float]:
    (
        bname,
        case_name,
        rows,
        py_qs_time_s,
        py_qs_power_mw,
        fluid_npz_str,
        beta_opt,
        chf_model,
        void_model,
        subcooled_model,
        two_phase_mixing,
        beus_theta_m,
        void_drift,
        void_drift_km,
        transient_dt,
        n_insulator_rings,
    ) = task
    warnings.filterwarnings("ignore", category=MatrixRankWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t0 = time.perf_counter()
    fluid = FluidTable2D.load_npz(fluid_npz_str)
    backend = NumbaCPUBackend()
    geom, n_rods_b, gt_mask = build_bundle_geometry(
        bname, n_z=24, vane_pattern="none", delta_beta_mv=0.0
    )
    heater_spec = build_psbt_heater_rod_spec(bname, geom, n_insulator_rings=n_insulator_rings)
    q_rod_unit, _ = build_bundle_rod_power(bname, geom, 1.0e6)
    cfg = SolverConfig(
        max_outer_iter=300,
        tol_pressure=1.0e-6,
        tol_enthalpy=1.0e-6,
        relax_axial_flow=0.50,
        relax_crossflow=0.30,
        relax_pressure=0.30,
        k_lateral=0.5,
        beta_mixing=beta_opt,
        two_phase=True,
        void_model=void_model,
        subcooled_boiling=True,
        subcooled_boiling_model=subcooled_model,
        two_phase_mixing_model=two_phase_mixing,
        beus_theta_m=beus_theta_m,
        void_drift_model=void_drift,
        void_drift_km=void_drift_km,
        chf_model=chf_model,
        transient_auto_substep=True,
        transient_dt_min=1.0e-4,
        transient_max_picard=20,
        transient_tol_t_clad=1.0e-3,
        transient_tol_q_wall=1.0e-5,
    )

    t_arr = np.asarray([float(r["t_s"]) for r in rows], dtype=np.float64)
    p_arr = np.asarray([float(r["p_kgcm2"]) * KGCM2_TO_PA for r in rows], dtype=np.float64)
    g_arr = np.asarray([float(r["g_1e6_kghrm2"]) * G_TO_SI for r in rows], dtype=np.float64)
    q_arr = np.asarray([float(r["power_mw"]) for r in rows], dtype=np.float64)
    tin_arr = np.asarray([float(r["t_in_c"]) + 273.15 for r in rows], dtype=np.float64)

    sess = SubchannelSession(
        geom=geom,
        fluid=fluid,
        backend=backend,
        config=cfg,
        fuel_spec=heater_spec,
        n_rods_side=n_rods_b,
        guide_tube_mask=gt_mask,
    )
    t_cur = float(t_arr[0])
    h_in0 = enthalpy_from_pt(fluid, float(p_arr[0]), float(tin_arr[0]))
    q_ch0 = build_bundle_power(bname, geom, float(q_arr[0]) * 1.0e6, gt_mask)
    st0, _, _ = solve_robust(
        backend,
        geom,
        fluid,
        float(g_arr[0]) * geom.area,
        h_in0,
        float(p_arr[0]),
        q_ch0,
        beta_mixing=beta_opt,
        two_phase=True,
        void_model=void_model,
        subcooled_boiling=True,
        subcooled_boiling_model=subcooled_model,
        two_phase_mixing_model=two_phase_mixing,
        beus_theta_m=beus_theta_m,
        void_drift_model=void_drift,
        void_drift_km=void_drift_km,
        chf_model=chf_model,
        tol=1.0e-6,
    )
    sess.state = st0.copy()
    sess.set_inlet_bc(
        float(g_arr[0]) * geom.area,
        np.full(geom.n_ch, h_in0, dtype=np.float64),
        float(p_arr[0]),
    )
    sess.set_linear_power(float(q_arr[0]) * q_rod_unit)
    m0 = sess.solve_monitored(dt=None)
    if m0.get("converged", 0.0) < 0.5 or not bool(np.all(np.isfinite(sess.state.enthalpy))):
        sess.state = st0.copy()
        sess.config = replace(
            cfg,
            relax_axial_flow=0.16,
            relax_crossflow=0.08,
            relax_pressure=0.10,
            max_outer_iter=500,
        )
        sess.set_inlet_bc(
            float(g_arr[0]) * geom.area,
            np.full(geom.n_ch, h_in0, dtype=np.float64),
            float(p_arr[0]),
        )
        sess.set_linear_power(float(q_arr[0]) * q_rod_unit)
        m0 = sess.solve_monitored(dt=None)
        sess.config = cfg
        if m0.get("converged", 0.0) < 0.5 or not bool(np.all(np.isfinite(sess.state.enthalpy))):
            raise RuntimeError(f"PSBT {case_name} falhou na inicialização estacionária em t={t_cur:.2f} s.")

    d_prev = float(m0.get("min_dnbr", float("inf")))
    t_prev = t_cur
    q_prev = float(q_arr[0])
    t_dnb: float | None = t_cur if d_prev <= 1.0 else None
    q_dnb: float | None = q_prev if d_prev <= 1.0 else None
    d_last = d_prev

    t_end = float(t_arr[-1])
    while t_dnb is None and t_cur < t_end - 1.0e-9:
        dt_step = min(float(transient_dt), t_end - t_cur)
        t_next = t_cur + dt_step
        p_n = float(np.interp(t_next, t_arr, p_arr))
        g_n = float(np.interp(t_next, t_arr, g_arr))
        q_n = float(np.interp(t_next, t_arr, q_arr))
        tin_n = float(np.interp(t_next, t_arr, tin_arr))
        h_in_n = enthalpy_from_pt(fluid, p_n, tin_n)
        sess.set_inlet_bc(
            g_n * geom.area,
            np.full(geom.n_ch, h_in_n, dtype=np.float64),
            p_n,
        )
        sess.set_linear_power(q_n * q_rod_unit)
        try:
            met = sess.solve_monitored(dt=dt_step)
            if met.get("converged", 0.0) < 0.5:
                sess.config = replace(
                    cfg,
                    relax_axial_flow=0.28,
                    relax_crossflow=0.14,
                    relax_pressure=0.18,
                    max_outer_iter=400,
                )
                met = sess.solve_monitored(dt=dt_step)
                sess.config = cfg
        except ValueError:
            sess.config = cfg
            if t_dnb is not None:
                break
            raise
        if met.get("converged", 0.0) < 0.5:
            if t_dnb is not None:
                break
            raise RuntimeError(f"PSBT {case_name} não convergiu em t={t_next:.2f} s.")
        d_curr = float(met.get("min_dnbr", float("inf")))
        d_last = d_curr
        if t_dnb is None and d_curr <= 1.0:
            if d_prev > 1.0 and math.isfinite(d_prev):
                frac = (d_prev - 1.0) / max(d_prev - d_curr, 1.0e-9)
                t_dnb = t_prev + frac * (t_next - t_prev)
                q_dnb = q_prev + frac * (q_n - q_prev)
            else:
                t_dnb = t_next
                q_dnb = q_n
            break
        t_prev, q_prev, d_prev = t_next, q_n, d_curr
        t_cur = t_next

    if t_dnb is None or q_dnb is None:
        t_dnb = float(py_qs_time_s)
        q_dnb = float(py_qs_power_mw)
    return (
        case_name,
        round(float(t_dnb), 2),
        round(float(q_dnb), 3),
        round(float(d_last), 4),
        time.perf_counter() - t0,
    )


def run_section_36_transient_dnb_dynamic(
    dataset: dict[str, Any],
    fluid_npz_path: Path,
    qs_results: list[dict[str, Any]],
    *,
    beta_opt: float = 0.06,
    chf_model: str = "epri",
    void_model: str = "chexal_lellouche",
    subcooled_model: str = "bowring",
    two_phase_mixing: str = "beus",
    beus_theta_m: float = 5.0,
    void_drift: str = "none",
    void_drift_km: float = 1.4,
    transient_dt: float = 0.2,
    n_insulator_rings: int = 4,
    workers: int = 0,
) -> list[dict[str, Any]]:
    """Section 3.6 dynamic implicit transient (dt > 0) for Transient DNB (11T & 12T)."""
    n_workers = min(6, max(1, os.cpu_count() or 2)) if workers <= 0 else workers
    print(
        f"\n=== Section 3.6 (Dynamic Transient): Transient DNB (dt={transient_dt:.2f} s, "
        f"chf={chf_model}, Inconel-600 + BN({n_insulator_rings}), workers={n_workers}) ===",
        flush=True,
    )
    by_case = {rec["case"]: rec for rec in qs_results}
    tasks = [
        (
            rec["assembly"],
            rec["case"],
            dataset["vol1"][rec["series"]],
            float(rec["py_qs_time_s"]),
            float(rec["py_qs_power_mw"]),
            str(fluid_npz_path),
            beta_opt,
            chf_model,
            void_model,
            subcooled_model,
            two_phase_mixing,
            beus_theta_m,
            void_drift,
            void_drift_km,
            transient_dt,
            n_insulator_rings,
        )
        for rec in qs_results
    ]

    def _consume(res: tuple[str, float, float, float, float]) -> None:
        case_name, t_dnb, q_dnb, d_last, elapsed_s = res
        rec = by_case[case_name]
        rec["py_trans_time_s"] = t_dnb
        rec["py_trans_power_mw"] = q_dnb
        rec["py_trans_min_dnbr_end"] = d_last
        print(
            f"  {rec['case']:6s} ({elapsed_s:5.1f}s): "
            f"Exp=({rec['exp_time_s']:5.1f}s, {rec['exp_power_mw']:.2f} MW) | "
            f"SCF=({rec['scf_time_s']:5.1f}s, {rec['scf_power_mw']:.2f} MW) | "
            f"PySub(QS)=({rec['py_qs_time_s']:5.1f}s, {rec['py_qs_power_mw']:.2f} MW) | "
            f"PySub(Tr)=({rec['py_trans_time_s']:5.1f}s, {rec['py_trans_power_mw']:.2f} MW)",
            flush=True,
        )

    if n_workers == 1:
        for t in tasks:
            _consume(_run_one_transient_dnb_case(t))
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for res in pool.map(_run_one_transient_dnb_case, tasks):
                _consume(res)
    return qs_results


def build_summary(out: dict[str, Any]) -> dict[str, Any]:
    """Build compact KPI summary dictionary for executed sections."""
    summary: dict[str, Any] = {
        "pysubchannel_version": out["meta"]["pysubchannel_version"],
        "schema_version": 1,
        "generated_utc": out["meta"]["generated_utc"],
        "sections_run": out["meta"]["sections_run"],
        "beta_used": out["meta"]["beta_used"],
        "models": {
            "void_model": out["meta"].get("void_model", "chexal_lellouche"),
            "subcooled_model": out["meta"].get("subcooled_model", "bowring"),
            "two_phase_mixing": out["meta"].get("two_phase_mixing", "beus"),
            "beus_theta_m": out["meta"].get("beus_theta_m", 5.0),
            "void_drift": out["meta"].get("void_drift", "none"),
            "void_drift_km": out["meta"].get("void_drift_km", 1.4),
            "chf_model": out["meta"].get("chf_model", "epri"),
        },
    }
    conservation: dict[str, float] = {}
    if "sec_32_mixing_a1" in out:
        b06_cons = [s for s in out["sec_32_mixing_a1"]["sweep"] if s["label"] == "beta_0.06"][0]
        conservation["a1_beta006_max_mass_err"] = b06_cons["max_mass_err"]
        conservation["a1_beta006_max_energy_err"] = b06_cons["max_energy_err"]
    if "sec_33_bundle_void" in out:
        conservation["b5_max_mass_err"] = out["sec_33_bundle_void"]["b5_stats"]["max_mass_err"]
        conservation["b5_max_energy_err"] = out["sec_33_bundle_void"]["b5_stats"]["max_energy_err"]
    if "sec_34_transient_b7" in out and "transient_7t_max_mass_err" in out["sec_34_transient_b7"]:
        conservation["transient_7t_max_mass_err"] = out["sec_34_transient_b7"]["transient_7t_max_mass_err"]
        conservation["transient_7t_max_energy_err"] = out["sec_34_transient_b7"]["transient_7t_max_energy_err"]
    if conservation:
        summary["conservation"] = conservation
    if "sec_31_single_channels" in out:
        s31 = out["sec_31_single_channels"]
        summary["sec_31_single_channels"] = {
            ch: {
                "n": s31[ch]["stats_py_df"]["n"],
                "py_df_mean_err": s31[ch]["stats_py_df"]["mean_err"],
                "py_df_rmse": s31[ch]["stats_py_df"]["rmse_nm1"],
                "py_df_within_005_pct": s31[ch]["stats_py_df"]["within_005_pct"],
                "py_hem_rmse": s31[ch]["stats_py_hem"]["rmse_nm1"],
                "scf_rmse": s31[ch]["stats_scf"]["rmse_nm1"],
            }
            for ch in ("S1", "S2", "S3", "S4")
        }
        summary["sec_31_mean_rmse"] = {
            "py_df": round(
                float(np.mean([s31[ch]["stats_py_df"]["rmse_nm1"] for ch in ("S1", "S2", "S3", "S4")])),
                4,
            ),
            "scf": round(
                float(np.mean([s31[ch]["stats_scf"]["rmse_nm1"] for ch in ("S1", "S2", "S3", "S4")])),
                4,
            ),
        }
    if "sec_32_mixing_a1" in out:
        s32 = out["sec_32_mixing_a1"]
        b06 = [s for s in s32["sweep"] if s["label"] == "beta_0.06"][0]
        b05 = [s for s in s32["sweep"] if s["label"] == "beta_0.05"][0]
        summary["sec_32_mixing_a1"] = {
            "py_beta006_rmse_c": b06["rmse_c"],
            "py_beta006_std_c": b06["std_c"],
            "py_beta006_mean_err_c": b06["mean_err_c"],
            "py_beta006_within_10c_pct": b06["within_10c_pct"],
            "py_beta006_conv_tests": b06["n_conv_tests"],
            "py_beta005_rmse_c": b05["rmse_c"],
            "scf_fig5_rmse_c": s32["scf_stats"]["rmse_c"],
        }
    if "sec_33_bundle_void" in out:
        s33 = out["sec_33_bundle_void"]
        summary["sec_33_mean_rmse"] = {
            "py": round(
                float(np.mean([s33["b5_stats"][lvl]["py_rmse"] for lvl in ("lower", "middle", "upper")])),
                4,
            ),
            "scf": round(
                float(np.mean([s33["b5_stats"][lvl]["scf_rmse"] for lvl in ("lower", "middle", "upper")])),
                4,
            ),
        }
        summary["sec_33_quality_aii1_rmse"] = {
            b: s33["quality_aii1_check"][b]["rmse_x_err"] for b in ("B5", "B6", "B7", "B8")
        }
    if "sec_34_transient_b7" in out:
        s34 = out["sec_34_transient_b7"]
        summary["ex_i4_dp_7t_initial_kgcm2"] = {
            "py": s34["dp_7t_initial_kgcm2"],
            "psbt_ref": 1.60,
            "scf": 2.02,
        }
        summary["sec_34_transient_b7_mean_rmse"] = {
            "py_qs": round(
                float(
                    np.mean(
                        [
                            s34[k]["stats"][lvl]["py_rmse"]
                            for k in ("7T_PI", "7T_FR", "7T_DP", "7T_TI")
                            for lvl in ("lower", "middle", "upper")
                        ]
                    )
                ),
                4,
            ),
            "scf_trans": round(
                float(
                    np.mean(
                        [
                            s34[k]["stats"][lvl]["scf_rmse"]
                            for k in ("7T_PI", "7T_FR", "7T_DP", "7T_TI")
                            for lvl in ("lower", "middle", "upper")
                        ]
                    )
                ),
                4,
            ),
        }
        if "py_trans_rmse" in s34["7T_PI"]["stats"]["lower"]:
            summary["sec_34_transient_b7_mean_rmse"]["py_trans"] = round(
                float(
                    np.mean(
                        [
                            s34[k]["stats"][lvl]["py_trans_rmse"]
                            for k in ("7T_PI", "7T_FR", "7T_DP", "7T_TI")
                            for lvl in ("lower", "middle", "upper")
                        ]
                    )
                ),
                4,
            )
    if "sec_35_steady_dnb" in out:
        s35 = out["sec_35_steady_dnb"]
        ep_all, es_all, ep_hi = [], [], []
        for b in ("A0", "A2", "A3", "A4", "A8", "A13"):
            for c in s35[b]["cases"]:
                if c.get("q_crit_exp_mw") is not None:
                    rp = (c["q_crit_py_mw"] - c["q_crit_exp_mw"]) / c["q_crit_exp_mw"]
                    rs = (c["q_crit_scf_mw"] - c["q_crit_exp_mw"]) / c["q_crit_exp_mw"]
                    ep_all.append(rp)
                    es_all.append(rs)
                    if c["p_mpa"] >= 6.9:
                        ep_hi.append(rp)
        a_all, a_scf, a_hi = np.asarray(ep_all), np.asarray(es_all), np.asarray(ep_hi)
        summary["sec_35_steady_dnb"] = {
            "overall_all": {
                "n": len(a_all),
                "py_rel_bias_pct": round(100.0 * float(np.mean(a_all)), 2),
                "py_rel_rmse_pct": round(100.0 * float(np.sqrt(np.mean(a_all ** 2))), 2),
                "py_within_10pct": round(100.0 * float(np.mean(np.abs(a_all) <= 0.10)), 1),
                "scf_rel_rmse_pct": round(100.0 * float(np.sqrt(np.mean(a_scf ** 2))), 2),
            },
            "overall_p_ge_6p9_mpa": {
                "n": len(a_hi),
                "py_rel_bias_pct": round(100.0 * float(np.mean(a_hi)), 2),
                "py_rel_rmse_pct": round(100.0 * float(np.sqrt(np.mean(a_hi ** 2))), 2),
                "py_within_10pct": round(100.0 * float(np.mean(np.abs(a_hi) <= 0.10)), 1),
            },
        }
    if "sec_36_transient_dnb" in out:
        s36 = out["sec_36_transient_dnb"]
        tr_py_q = [(r["py_qs_power_mw"] - r["exp_power_mw"]) / r["exp_power_mw"] for r in s36]
        tr_scf_q = [(r["scf_power_mw"] - r["exp_power_mw"]) / r["exp_power_mw"] for r in s36]
        summary["sec_36_transient_dnb"] = {
            "n": len(s36),
            "py_qs_power_rel_rmse_pct": round(
                100.0 * float(np.sqrt(np.mean(np.square(tr_py_q)))), 2
            ),
            "scf_power_rel_rmse_pct": round(
                100.0 * float(np.sqrt(np.mean(np.square(tr_scf_q)))), 2
            ),
        }
        if s36 and "py_trans_power_mw" in s36[0]:
            tr_py_t = [(r["py_trans_power_mw"] - r["exp_power_mw"]) / r["exp_power_mw"] for r in s36]
            summary["sec_36_transient_dnb"]["py_trans_power_rel_rmse_pct"] = round(
                100.0 * float(np.sqrt(np.mean(np.square(tr_py_t)))), 2
            )
    return summary


def print_baseline_comparison(current: dict[str, Any], baseline_path: Path) -> None:
    """Print side-by-side comparison table against a stored baseline summary.json."""
    if not baseline_path.is_file():
        return
    base = json.loads(baseline_path.read_text(encoding="utf-8"))
    bver = base.get("pysubchannel_version", "baseline")
    cver = current.get("pysubchannel_version", "current")
    print(f"\n=== Comparativo vs. Linha de Base (v{bver} -> v{cver}) ===", flush=True)
    print(f"  {'Métrica':<34s} | {'Base v'+bver:>11s} | {'Atual v'+cver:>11s} | {'Delta':>9s} | {'SCF Ref':>9s}")
    print("  " + "-" * 86)

    def _row(label: str, vb: float | None, vc: float | None, vs: float | None, fmt: str) -> None:
        if vb is None or vc is None:
            return
        delta = vc - vb
        vs_s = fmt.format(vs) if vs is not None else "-"
        print(f"  {label:<34s} | {fmt.format(vb):>11s} | {fmt.format(vc):>11s} | {delta:+9.4f} | {vs_s:>9s}")

    if "sec_31_mean_rmse" in current and "sec_31_mean_rmse" in base:
        _row(
            "3.1 Subcanais S1-S4 RMSE (alpha)",
            base["sec_31_mean_rmse"]["py_df"],
            current["sec_31_mean_rmse"]["py_df"],
            base["sec_31_mean_rmse"]["scf"],
            "{:.4f}",
        )
    if "sec_32_mixing_a1" in current and "sec_32_mixing_a1" in base:
        _row(
            "3.2 Mistura A1 RMSE [degC]",
            base["sec_32_mixing_a1"]["py_beta006_rmse_c"],
            current["sec_32_mixing_a1"]["py_beta006_rmse_c"],
            base["sec_32_mixing_a1"]["scf_fig5_rmse_c"],
            "{:.2f}",
        )
    if "sec_33_mean_rmse" in current and "sec_33_mean_rmse" in base:
        _row(
            "3.3 Feixe B5 RMSE (alpha)",
            base["sec_33_mean_rmse"]["py"],
            current["sec_33_mean_rmse"]["py"],
            base["sec_33_mean_rmse"]["scf"],
            "{:.4f}",
        )
    if "sec_34_transient_b7_mean_rmse" in current and "sec_34_transient_b7_mean_rmse" in base:
        _row(
            "3.4 Transiente 7T RMSE (alpha)",
            base["sec_34_transient_b7_mean_rmse"]["py_qs"],
            current["sec_34_transient_b7_mean_rmse"]["py_qs"],
            base["sec_34_transient_b7_mean_rmse"]["scf_trans"],
            "{:.4f}",
        )
        if "py_trans" in current["sec_34_transient_b7_mean_rmse"]:
            _row(
                "3.4 Transiente 7T (Trans.) (alpha)",
                base["sec_34_transient_b7_mean_rmse"]["py_qs"],
                current["sec_34_transient_b7_mean_rmse"]["py_trans"],
                base["sec_34_transient_b7_mean_rmse"]["scf_trans"],
                "{:.4f}",
            )
    if "ex_i4_dp_7t_initial_kgcm2" in current and "ex_i4_dp_7t_initial_kgcm2" in base:
        _row(
            "Ex I-4 Delta-P 7T-PI [kg/cm2]",
            base["ex_i4_dp_7t_initial_kgcm2"]["py"],
            current["ex_i4_dp_7t_initial_kgcm2"]["py"],
            base["ex_i4_dp_7t_initial_kgcm2"]["psbt_ref"],
            "{:.3f}",
        )
    if "sec_35_steady_dnb" in current and "sec_35_steady_dnb" in base:
        _row(
            "3.5 DNB Todos RMSE rel [%]",
            base["sec_35_steady_dnb"]["overall_all"]["py_rel_rmse_pct"],
            current["sec_35_steady_dnb"]["overall_all"]["py_rel_rmse_pct"],
            base["sec_35_steady_dnb"]["overall_all"]["scf_rel_rmse_pct"],
            "{:.2f}",
        )
        _row(
            "3.5 DNB P>=6.9 MPa RMSE rel [%]",
            base["sec_35_steady_dnb"]["overall_p_ge_6p9_mpa"]["py_rel_rmse_pct"],
            current["sec_35_steady_dnb"]["overall_p_ge_6p9_mpa"]["py_rel_rmse_pct"],
            base["sec_35_steady_dnb"]["overall_all"]["scf_rel_rmse_pct"],
            "{:.2f}",
        )
    if "sec_36_transient_dnb" in current and "sec_36_transient_dnb" in base:
        _row(
            "3.6 DNB Trans. Q_crit RMSE [%]",
            base["sec_36_transient_dnb"]["py_qs_power_rel_rmse_pct"],
            current["sec_36_transient_dnb"]["py_qs_power_rel_rmse_pct"],
            base["sec_36_transient_dnb"]["scf_power_rel_rmse_pct"],
            "{:.2f}",
        )
        if "py_trans_power_rel_rmse_pct" in current["sec_36_transient_dnb"]:
            _row(
                "3.6 DNB Trans. (Trans.) Q_crit [%]",
                base["sec_36_transient_dnb"]["py_qs_power_rel_rmse_pct"],
                current["sec_36_transient_dnb"]["py_trans_power_rel_rmse_pct"],
                base["sec_36_transient_dnb"]["scf_power_rel_rmse_pct"],
                "{:.2f}",
            )


def parse_sections(spec: str) -> tuple[str, ...]:
    key = spec.strip().lower()
    if key == "all":
        return ALL_SECTIONS
    if key == "quick":
        return QUICK_SECTIONS
    chosen = tuple(s.strip() for s in spec.split(",") if s.strip())
    invalid = [s for s in chosen if s not in ALL_SECTIONS]
    if invalid:
        raise ValueError(f"Seções inválidas: {invalid}. Use 'all', 'quick' ou subconjunto de {ALL_SECTIONS}.")
    return chosen


def resolve_output_dir(user_dir: str | None, overwrite_baseline: bool) -> Path:
    if user_dir:
        return Path(user_dir).resolve()
    version_dir = PSBT_ROOT / "results" / f"v{__version__}"
    if (version_dir / "summary.json").is_file() and not overwrite_baseline:
        return PSBT_ROOT / "results" / "local_run"
    return version_dir


def main(argv: list[str] | None = None) -> int:
    warnings.filterwarnings("ignore", category=MatrixRankWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    parser = argparse.ArgumentParser(
        description="Executa a suíte de validação OECD/NEA PSBT para o PySubchannel."
    )
    parser.add_argument(
        "--sections",
        default="all",
        help="Seções a executar: 'all', 'quick' (3.1,3.3,3.4,3.6) ou lista separada por vírgula (ex.: 3.1,3.3).",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.06,
        help="Coeficiente de mistura turbulenta beta usado nas Seções 3.3–3.6 (padrão: 0.06).",
    )
    parser.add_argument(
        "--chf-model",
        default="epri",
        choices=("epri", "w3"),
        help="Correlação de CHF para DNB nas Seções 3.5 e 3.6 (padrão: epri).",
    )
    parser.add_argument(
        "--void-model",
        default="chexal_lellouche",
        choices=("chexal_lellouche", "drift_flux", "hem"),
        help="Modelo de fração de vazio nas Seções 3.1, 3.3–3.6 (padrão: chexal_lellouche).",
    )
    parser.add_argument(
        "--subcooled-model",
        default="bowring",
        choices=("bowring", "saha_zuber"),
        help="Modelo de ebulição sub-resfriada nas Seções 3.1, 3.3–3.6 (padrão: bowring).",
    )
    parser.add_argument(
        "--two-phase-mixing",
        default="beus",
        choices=("beus", "none"),
        help="Multiplicador de mistura turbulenta bifásica nas Seções 3.3–3.6 (padrão: beus).",
    )
    parser.add_argument(
        "--beus-theta-m",
        type=float,
        default=5.0,
        help="Valor de pico Theta_M do multiplicador de Beus na transição slug-anular (padrão: 5.0).",
    )
    parser.add_argument(
        "--void-drift",
        default="none",
        choices=("none", "lahey_moody"),
        help="Modelo de deriva de vazio EMVD nas Seções 3.3–3.6 (padrão: none [EM puro]).",
    )
    parser.add_argument(
        "--void-drift-km",
        type=float,
        default=1.4,
        help="Constante empírica K_M de Lahey & Moody (1977) para EMVD (padrão: 1.4).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Número de processos paralelos na Seção 3.5 DNB (0 = automático até 6).",
    )
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
        help="Caminho para psbt_reference_dataset.json.",
    )
    parser.add_argument(
        "--fluid-table",
        default=str(DEFAULT_FLUID_NPZ),
        help="Caminho para a tabela binária IAPWS-IF97 (.npz).",
    )
    parser.add_argument(
        "--rebuild-fluid-table",
        action="store_true",
        help="Regera a tabela IAPWS-IF97 via CoolProp (salva em validation/psbt/cache/).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Diretório de saída (padrão: results/v<versão> se novo, ou results/local_run se baseline congelada).",
    )
    parser.add_argument(
        "--overwrite-baseline",
        action="store_true",
        help="Permite sobrescrever results/v<versão> mesmo que já exista.",
    )
    parser.add_argument(
        "--compare-baseline",
        default=str(DEFAULT_BASELINE),
        help="Arquivo summary.json de linha de base para comparativo (padrão: v0.2.5).",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Não gera os gráficos comparativos ao final.",
    )
    parser.add_argument(
        "--no-png",
        action="store_true",
        help="Gera apenas gráficos SVG (não tenta renderizar PNG via navegador headless).",
    )
    parser.add_argument(
        "--transient-dt",
        type=float,
        default=0.2,
        help="Passo de tempo [s] para as seções transientes dinâmicas 3.4 e 3.6 (padrão: 0.2 s).",
    )
    args = parser.parse_args(argv)

    sections = parse_sections(args.sections)
    out_dir = resolve_output_dir(args.output_dir, args.overwrite_baseline)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("======================================================================", flush=True)
    print(f" PySubchannel v{__version__} — Validação OECD/NEA PSBT (Modelo SUBCHANFLOW)", flush=True)
    print(f" Seções: {', '.join(sections)} | beta={args.beta} | Saída: {out_dir}", flush=True)
    print("======================================================================", flush=True)

    t_start = time.perf_counter()
    dataset_path = Path(args.dataset).resolve()
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))

    fluid_path = Path(args.fluid_table).resolve()
    if args.rebuild_fluid_table or not fluid_path.is_file():
        cache_path = PSBT_ROOT / "cache" / "iapws_psbt_rebuilt.npz"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Construindo tabela IAPWS-IF97 via CoolProp em {cache_path}...", flush=True)
        fluid = build_or_load_iapws_table(
            cache_path,
            p_min=4.5e6,
            p_max=17.5e6,
            n_p=66,
            h_min=0.30e6,
            h_max=2.90e6,
            n_h=261,
            force_rebuild=args.rebuild_fluid_table,
        )
        fluid_path = cache_path
    else:
        fluid = FluidTable2D.load_npz(fluid_path)

    backend = NumbaCPUBackend()
    out: dict[str, Any] = {
        "meta": {
            "pysubchannel_version": __version__,
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "sections_run": list(sections),
            "beta_used": args.beta,
            "void_model": args.void_model,
            "subcooled_model": args.subcooled_model,
            "two_phase_mixing": args.two_phase_mixing,
            "beus_theta_m": args.beus_theta_m,
            "void_drift": args.void_drift,
            "void_drift_km": args.void_drift_km,
            "chf_model": args.chf_model,
            "transient_dt": args.transient_dt,
            "fluid_table": str(fluid_path.name),
            "dataset_schema": dataset.get("meta", {}).get("schema_version", 1),
        }
    }

    if "3.1" in sections:
        out["sec_31_single_channels"] = run_section_31_single_channels(
            dataset,
            fluid,
            backend,
            void_model=args.void_model,
            subcooled_model=args.subcooled_model,
        )
    if "3.2" in sections:
        out["sec_32_mixing_a1"] = run_section_32_mixing_a1(dataset, fluid, backend)
    if "3.3" in sections:
        out["sec_33_bundle_void"] = run_section_33_bundle_void(
            dataset,
            fluid,
            backend,
            beta_opt=args.beta,
            void_model=args.void_model,
            subcooled_model=args.subcooled_model,
            two_phase_mixing=args.two_phase_mixing,
            beus_theta_m=args.beus_theta_m,
            void_drift=args.void_drift,
            void_drift_km=args.void_drift_km,
        )
    if "3.4" in sections:
        out["sec_34_transient_b7"] = run_section_34_transient_b7_quasi_steady(
            dataset,
            fluid,
            backend,
            beta_opt=args.beta,
            void_model=args.void_model,
            subcooled_model=args.subcooled_model,
            two_phase_mixing=args.two_phase_mixing,
            beus_theta_m=args.beus_theta_m,
            void_drift=args.void_drift,
            void_drift_km=args.void_drift_km,
        )
        run_section_34_transient_b7_dynamic(
            dataset,
            fluid_path,
            out["sec_34_transient_b7"],
            beta_opt=args.beta,
            void_model=args.void_model,
            subcooled_model=args.subcooled_model,
            two_phase_mixing=args.two_phase_mixing,
            beus_theta_m=args.beus_theta_m,
            void_drift=args.void_drift,
            void_drift_km=args.void_drift_km,
            transient_dt=args.transient_dt,
            workers=args.workers,
        )
    if "3.5" in sections:
        out["sec_35_steady_dnb"] = run_section_35_steady_dnb(
            dataset,
            fluid_path,
            beta_opt=args.beta,
            workers=args.workers,
            chf_model=args.chf_model,
            void_model=args.void_model,
            subcooled_model=args.subcooled_model,
            two_phase_mixing=args.two_phase_mixing,
            beus_theta_m=args.beus_theta_m,
            void_drift=args.void_drift,
            void_drift_km=args.void_drift_km,
        )
    if "3.6" in sections:
        out["sec_36_transient_dnb"] = run_section_36_transient_dnb_quasi_steady(
            dataset,
            fluid,
            backend,
            beta_opt=args.beta,
            chf_model=args.chf_model,
            void_model=args.void_model,
            subcooled_model=args.subcooled_model,
            two_phase_mixing=args.two_phase_mixing,
            beus_theta_m=args.beus_theta_m,
            void_drift=args.void_drift,
            void_drift_km=args.void_drift_km,
        )
        run_section_36_transient_dnb_dynamic(
            dataset,
            fluid_path,
            out["sec_36_transient_dnb"],
            beta_opt=args.beta,
            chf_model=args.chf_model,
            void_model=args.void_model,
            subcooled_model=args.subcooled_model,
            two_phase_mixing=args.two_phase_mixing,
            beus_theta_m=args.beus_theta_m,
            void_drift=args.void_drift,
            void_drift_km=args.void_drift_km,
            transient_dt=args.transient_dt,
            workers=args.workers,
        )

    out["meta"]["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    res_path = out_dir / "validation_results.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    summary = build_summary(out)
    sum_path = out_dir / "summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"\nValidação concluída em {out['meta']['total_elapsed_s']:.1f}s -> {res_path}",
        flush=True,
    )
    if args.compare_baseline:
        print_baseline_comparison(summary, Path(args.compare_baseline))

    if not args.skip_plots:
        sys.path.insert(0, str(SCRIPT_DIR))
        import plot_validation  # noqa: E402

        plot_argv = [
            "--results",
            str(res_path),
            "--dataset",
            str(dataset_path),
            "--output-dir",
            str(out_dir / "figures"),
        ]
        if args.no_png:
            plot_argv.append("--no-png")
        plot_validation.main(plot_argv)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
