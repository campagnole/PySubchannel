"""3D serial OpenMC <-> PySubchannel coupling — Test Case 2B: VERA Problem 6 (17×17 PWR HFP).

Implements the international CASL VERA Problem 6 benchmark (and isothermal
VERA Problem 3A pre-verification) while fully preserving the MIT core of
PySubchannel (zero mandatory `openmc`, `h5py`, `matplotlib`, or `pandas` imports on the host):

  - `--openmc-backend auto|docker|native|surrogate`
    * `docker`: runs OpenMC (e.g., `openmc/openmc:latest`) and extracts HDF5 tallies
      inside the container, returning `.npz`/`.json` to PySubchannel on the host.
    * `native`: runs locally installed `openmc` with `OPENMC_CROSS_SECTIONS`.
    * `surrogate`: 3D pin-by-pin physical model calibrated to VERA Problem 6
      (7 active grids with flux depressions, Doppler feedback, and moderator feedback).
  - `--quarter-symmetry` (default) / `--full-assembly`:
    * In 1/4 (`9×9`) mode, OpenMC models only the `x >= 0, y >= 0` quadrant
      (~3.6× fewer materials and 4× more statistics per pin), while PySubchannel
      solves the full 17×17 assembly (`324 × 49`) with exact, conservative
      unfolding/folding (`sum(P_full) == 4 * sum(P_quarter)`).
  - `--mode coupled|vera3a`:
    * `coupled`: full HFP Picard loop with under-relaxation (`omega=0.5`),
      Arnold & Dannels (`T_s + 0.35*(T_c - T_s)`), 3-level hierarchical convergence
      masked to the 264 active fuel pins, and *High-Particle Plateau Fallback*.
    * `vera3a`: isothermal pre-coupling verification at 565 K / 0.743 g/cm³.
  - `--bypass-fraction`: optional fraction of flow bypassed around active subchannels
    (default `0.0`, faithful to MC21/CTF and OpenMC/COBRA-EN; use `0.09` for NECP-X/SUBSC sensitivity).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from pysubchannel.core.properties import build_or_load_iapws_table, enthalpy_from_pt
from pysubchannel.core.state import FluidTable2D
from pysubchannel.coupling import (
    FieldRelaxer,
    FuelFlux2GResult,
    HierarchicalConvergenceReport,
    PinCellFeedback,
    RelaxationConfig,
    detect_convergence_plateau,
    evaluate_hierarchical_convergence,
    extract_pin_cell_feedback,
    fold_full_pin_field_to_quarter,
    fold_full_subchannel_to_quarter,
    map_pin_power_w_to_session,
    normalize_fuel_pellet_flux_2g,
    patch_openmc_materials_xml,
    pysc_pin_to_openmc_lattice_rc,
    synthesize_surrogate_fuel_flux_2g,
    unfold_quarter_pin_power_to_full,
)
from pysubchannel.io import (
    CLIProgressPrinter,
    SimulationInput,
    TeeConsoleLogger,
    build_simulation,
    compute_power_change_metrics,
    extract_global_th_kpis,
    format_openmc_style_banner,
    format_phase_header,
    format_power_update_block,
    format_th_loop_summary,
    plot_coupling_global_evolution,
    save_result_bundle,
)
from pysubchannel.io.runner import export_standard_outputs
from pysubchannel.performance.metrics import evaluate_performance

# ==============================================================================
# 1. OFFICIAL BENCHMARK CONSTANTS (VERA PROBLEM 3A / PROBLEM 6)
# ==============================================================================

RATED_POWER_W = 17.67e6
MASS_FLOW_RATE_KGS = 85.98
SYSTEM_PRESSURE_PA = 1.551e7
INLET_TEMP_K = 565.0
INLET_RHO_GCC = 0.7430
BORON_PPM = 1300.0
FUEL_ENRICHMENT_WT = 3.1
FUEL_DENSITY_GCC = 10.257

PIN_PITCH_CM = 1.26
ASSY_PITCH_CM = 21.50
N_PINS = 17
N_QUARTER = 9
N_AXIAL = 49
N_FUEL_RODS = 264

R_FUEL_CM = 0.4096
R_CLAD_IN_CM = 0.4180
R_CLAD_OUT_CM = 0.4750
R_GT_IN_CM = 0.5610
R_GT_OUT_CM = 0.6020
R_IT_IN_CM = 0.5590
R_IT_OUT_CM = 0.6050

Z_FUEL_BOT_CM = 11.951
Z_FUEL_TOP_CM = 377.711
ACTIVE_HEIGHT_CM = 365.760

LOWER_NOZZLE_MASS_G = 6250.0
UPPER_NOZZLE_MASS_G = 6250.0
SS304_DENSITY_GCC = 8.00

# 8 spacer grids: (name, material, z_mid_cm_abs, height_cm, mass_g, rho_gcc)
SPACER_GRIDS = (
    ("Grid1_END", "inconel", 13.884, 3.866, 1017.0, 8.19),
    ("Grid2_MID", "zirc4", 75.200, 3.810, 875.0, 6.56),
    ("Grid3_MID", "zirc4", 127.400, 3.810, 875.0, 6.56),
    ("Grid4_MID", "zirc4", 179.600, 3.810, 875.0, 6.56),
    ("Grid5_MID", "zirc4", 231.800, 3.810, 875.0, 6.56),
    ("Grid6_MID", "zirc4", 284.000, 3.810, 875.0, 6.56),
    ("Grid7_MID", "zirc4", 336.200, 3.810, 875.0, 6.56),
    ("Grid8_END", "inconel", 388.200, 3.866, 1017.0, 8.19),
)

# Guide tube (GT) and instrumentation tube (IT) positions in 17x17 (r, c) indexing (symmetric)
GT_POSITIONS_17: frozenset[tuple[int, int]] = frozenset(
    {
        (2, 5), (2, 8), (2, 11),
        (3, 3), (3, 13),
        (5, 2), (5, 5), (5, 8), (5, 11), (5, 14),
        (8, 2), (8, 5), (8, 11), (8, 14),
        (11, 2), (11, 5), (11, 8), (11, 11), (11, 14),
        (13, 3), (13, 13),
        (14, 5), (14, 8), (14, 11),
    }
)
IT_POSITION_17 = (8, 8)
NON_FUEL_QUARTER_9: frozenset[tuple[int, int]] = frozenset(
    {(0, 0), (0, 3), (0, 6), (3, 0), (3, 3), (3, 6), (5, 5), (6, 0), (6, 3)}
)

KEFF_REF_MC21_CTF = 1.16424
KEFF_REF_OPENMC_COBRA = 1.16428
KEFF_REF_MPACT_CTF = 1.16360

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VERA_REF_JSON = REPO_ROOT / "validation" / "vera_p6" / "data" / "vera_p6_reference_dataset.json"
DEFAULT_NUCLEAR_DATA_CANDIDATES = (
    Path("/nuclear_data/cross_sections.xml"),
)


def build_vera_49_axial_edges_m() -> tuple[NDArray[np.float64], list[str | None]]:
    """Returns the 50 absolute axial edges [m] (0.11951 → 3.77711 m) and grid type per level."""
    active_grids = SPACER_GRIDS[:7]
    span_counts = (7, 6, 6, 6, 6, 6, 5)
    z_edges_cm = [Z_FUEL_BOT_CM]
    grid_type_per_node: list[str | None] = []

    for idx, (_, mat_key, z_mid, height, _, _) in enumerate(active_grids):
        z_g_bot = round(z_mid - 0.5 * height, 6)
        z_g_top = round(z_mid + 0.5 * height, 6)
        if abs(z_edges_cm[-1] - z_g_bot) >= 1.0e-4:
            raise ValueError(f"Grid alignment error at {z_g_bot} cm (cursor={z_edges_cm[-1]}).")
        z_edges_cm.append(z_g_top)
        grid_type_per_node.append(mat_key)

        if idx < len(active_grids) - 1:
            next_mid, next_h = active_grids[idx + 1][2], active_grids[idx + 1][3]
            z_span_top = round(next_mid - 0.5 * next_h, 6)
        else:
            z_span_top = Z_FUEL_TOP_CM

        sub_edges = np.linspace(z_g_top, z_span_top, span_counts[idx] + 1)[1:]
        z_edges_cm.extend(np.round(sub_edges, 6).tolist())
        grid_type_per_node.extend([None] * span_counts[idx])

    assert len(z_edges_cm) == N_AXIAL + 1
    assert len(grid_type_per_node) == N_AXIAL
    return np.ascontiguousarray(np.asarray(z_edges_cm, dtype=np.float64) * 1.0e-2), grid_type_per_node


def quarter_symmetry_weights_9x9() -> NDArray[np.float64]:
    """Symmetry weights for the 9×9 pin map (half-pins at qr=0/qc=0, quarter-pin at (0,0))."""
    w = np.ones((N_QUARTER, N_QUARTER), dtype=np.float64)
    w[0, :] *= 0.5
    w[:, 0] *= 0.5
    return w


def weighted_pin_mean_9x9(grid_9x9: NDArray[np.float64]) -> float:
    w = quarter_symmetry_weights_9x9()
    mask = np.isfinite(grid_9x9)
    return float(np.sum(w[mask] * grid_9x9[mask]) / max(float(np.sum(w[mask])), 1.0e-30))


def _load_vera_reference_dataset() -> dict[str, Any]:
    if DEFAULT_VERA_REF_JSON.is_file():
        return dict(json.loads(DEFAULT_VERA_REF_JSON.read_text(encoding="utf-8")))
    raise FileNotFoundError(
        f"VERA Problem 6 reference database not found: '{DEFAULT_VERA_REF_JSON}'."
    )


def _json_matrix_to_ndarray(mat: list[list[float | None]]) -> NDArray[np.float64]:
    return np.array(
        [[np.nan if v is None else float(v) for v in row] for row in mat],
        dtype=np.float64,
    )


def _unfold_std_quarter_to_full(
    std_quarter: NDArray[np.float64],
    *,
    half_pin_boundary: bool = True,
) -> NDArray[np.float64]:
    """Unfolds 1/4 (9×9) standard deviation to 17×17 respecting boundary weights."""
    return unfold_quarter_pin_power_to_full(std_quarter, half_pin_boundary=half_pin_boundary)


@dataclass(frozen=True)
class TransportStepResult:
    """Normalized output from a 3D VERA P6 / 3A neutronics run."""

    pin_power_raw: NDArray[np.float64]        # (49, nxy, nxy) in (iz, iy, ix) order
    pin_power_std: NDArray[np.float64] | None
    z_edges_m: NDArray[np.float64]            # (50,) [m] (absolute scale 0.11951 -> 3.77711 m)
    k_eff: float
    k_eff_std: float
    quarter_symmetry: bool = True
    score_used: str = "kappa-fission"
    unit: str = "eV/src"
    flux_th_raw: NDArray[np.float64] | None = None       # (49, nxy, nxy) [cm/src] UO2 pellet
    flux_th_std: NDArray[np.float64] | None = None
    flux_fast_raw: NDArray[np.float64] | None = None     # (49, nxy, nxy) [cm/src] UO2 pellet
    flux_fast_std: NDArray[np.float64] | None = None


class VeraP6TransportDriver(Protocol):
    """Internal protocol for VERA Problem 6 / 3A 3D transport drivers."""

    def initialize(self) -> None: ...

    def update_materials(
        self,
        t_fuel_eff_k: NDArray[np.float64],
        t_cool_k: NDArray[np.float64],
        rho_cool_kg_m3: NDArray[np.float64],
        *,
        t_cool_inlet_k: float,
        rho_cool_inlet_kg_m3: float,
        t_cool_outlet_k: float,
        rho_cool_outlet_kg_m3: float,
    ) -> None: ...

    def run_transport(self, iteration: int) -> TransportStepResult: ...

    def finalize(self) -> None: ...


# ==============================================================================
# 2. OPENMC HELPER SCRIPT GENERATORS (VERA P6 / 3A + HDF5 EXTRACTOR)
# ==============================================================================

def _render_build_vera_p6_coupled_py(
    *,
    quarter_symmetry: bool,
    particles: int,
    batches: int,
    inactive: int,
    unique_active_materials: bool,
    t_inlet_k: float = INLET_TEMP_K,
    rho_inlet_gcc: float = INLET_RHO_GCC,
) -> str:
    return f'''"""Generates 3D OpenMC XMLs for VERA Problem 6 / 3A with material_map.json indexed by (k, ry, rx)."""

from __future__ import annotations

import json
import math
import numpy as np
import openmc

QUARTER_SYMMETRY = {bool(quarter_symmetry)!r}
PARTICLES = {int(particles)}
BATCHES = {int(batches)}
INACTIVE = {int(inactive)}
UNIQUE_ACTIVE_MATERIALS = {bool(unique_active_materials)!r}

INLET_TEMP_K = {float(t_inlet_k)!r}
INLET_RHO_GCC = {float(rho_inlet_gcc)!r}
BORON_PPM = 1300.0
FUEL_ENRICHMENT_WT = 3.1
FUEL_DENSITY_GCC = 10.257

PIN_PITCH = 1.26
ASSY_PITCH = 21.50
N_PINS = 17
N_AXIAL = 49

R_FUEL = 0.4096
R_CLAD_IN = 0.4180
R_CLAD_OUT = 0.4750
R_GT_IN = 0.5610
R_GT_OUT = 0.6020
R_IT_IN = 0.5590
R_IT_OUT = 0.6050

Z_LOWER_REFL_BOT = -35.0
Z_LOWER_PLATE_BOT = -5.0
Z_LOWER_NOZZLE_BOT = 0.0
Z_LOWER_GAP_BOT = 6.053
Z_LOWER_PLUG_BOT = 10.281
Z_FUEL_BOT = 11.951
Z_FUEL_TOP = 377.711
Z_PLENUM_TOP = 393.711
Z_UPPER_PLUG_TOP = 395.381
Z_UPPER_GAP_TOP = 397.510
Z_UPPER_NOZZLE_TOP = 406.337
Z_UPPER_PLATE_TOP = 413.937
Z_UPPER_REFL_TOP = 443.937

LOWER_NOZZLE_MASS_G = 6250.0
UPPER_NOZZLE_MASS_G = 6250.0

SPACER_GRIDS = [
    ("Grid1_END", "inconel", 13.884, 3.866, 1017.0, 8.19),
    ("Grid2_MID", "zirc4",   75.200, 3.810,  875.0, 6.56),
    ("Grid3_MID", "zirc4",  127.400, 3.810,  875.0, 6.56),
    ("Grid4_MID", "zirc4",  179.600, 3.810,  875.0, 6.56),
    ("Grid5_MID", "zirc4",  231.800, 3.810,  875.0, 6.56),
    ("Grid6_MID", "zirc4",  284.000, 3.810,  875.0, 6.56),
    ("Grid7_MID", "zirc4",  336.200, 3.810,  875.0, 6.56),
    ("Grid8_END", "inconel", 388.200, 3.866, 1017.0, 8.19),
]

GT_POSITIONS = {{
    (2, 5), (2, 8), (2, 11),
    (3, 3), (3, 13),
    (5, 2), (5, 5), (5, 8), (5, 11), (5, 14),
    (8, 2), (8, 5), (8, 11), (8, 14),
    (11, 2), (11, 5), (11, 8), (11, 11), (11, 14),
    (13, 3), (13, 13),
    (14, 5), (14, 8), (14, 11),
}}
IT_POSITION = (8, 8)


def build_vera_49_axial_mesh():
    active_grids = SPACER_GRIDS[:7]
    span_counts = [7, 6, 6, 6, 6, 6, 5]
    z_edges = [Z_FUEL_BOT]
    grid_type_per_node = []
    for idx, (_, mat_key, z_mid, height, _, _) in enumerate(active_grids):
        z_g_bot = round(z_mid - 0.5 * height, 6)
        z_g_top = round(z_mid + 0.5 * height, 6)
        assert abs(z_edges[-1] - z_g_bot) < 1e-4
        z_edges.append(z_g_top)
        grid_type_per_node.append(mat_key)
        if idx < len(active_grids) - 1:
            next_mid, next_h = active_grids[idx + 1][2], active_grids[idx + 1][3]
            z_span_top = round(next_mid - 0.5 * next_h, 6)
        else:
            z_span_top = Z_FUEL_TOP
        sub_edges = np.linspace(z_g_top, z_span_top, span_counts[idx] + 1)[1:]
        z_edges.extend(np.round(sub_edges, 6).tolist())
        grid_type_per_node.extend([None] * span_counts[idx])
    return np.array(z_edges, dtype=float), grid_type_per_node


def spacer_grid_inner_half_width(mass_g: float, rho_gcc: float, height_cm: float) -> float:
    vol_per_cell = (mass_g / rho_gcc) / (N_PINS * N_PINS)
    area_strap = vol_per_cell / height_cm
    return 0.5 * math.sqrt(PIN_PITCH**2 - area_strap)


def make_uo2_fuel(temp_k: float, name: str) -> openmc.Material:
    w_u235 = FUEL_ENRICHMENT_WT / 100.0
    w_u234 = 0.0089 * w_u235
    w_u236 = 0.0046 * w_u235
    w_u238 = 1.0 - (w_u235 + w_u234 + w_u236)
    m_u234, m_u235, m_u236, m_u238 = 234.04095, 235.04393, 236.04557, 238.05079
    m_o16 = 15.99491
    m_u_eff = 1.0 / (w_u234 / m_u234 + w_u235 / m_u235 + w_u236 / m_u236 + w_u238 / m_u238)
    m_uo2 = m_u_eff + 2.0 * m_o16
    wf_u = m_u_eff / m_uo2
    wf_o = (2.0 * m_o16) / m_uo2
    mat = openmc.Material(name=name)
    mat.set_density("g/cm3", FUEL_DENSITY_GCC)
    mat.add_nuclide("U234", wf_u * w_u234, "wo")
    mat.add_nuclide("U235", wf_u * w_u235, "wo")
    mat.add_nuclide("U236", wf_u * w_u236, "wo")
    mat.add_nuclide("U238", wf_u * w_u238, "wo")
    mat.add_nuclide("O16", wf_o, "wo")
    mat.temperature = float(temp_k)
    return mat


def make_borated_water(
    temp_k: float,
    density_gcc: float,
    name: str,
    *,
    include_sab: bool = True,
) -> openmc.Material:
    wf_b = BORON_PPM * 1.0e-6
    wf_h2o = 1.0 - wf_b
    m_h, m_o = 1.00794, 15.9994
    wf_h = wf_h2o * (2.0 * m_h) / (2.0 * m_h + m_o)
    wf_o = wf_h2o * m_o / (2.0 * m_h + m_o)
    m_b10, m_b11 = 10.012937, 11.009305
    b_denom = 0.199 * m_b10 + 0.801 * m_b11
    wf_b10 = wf_b * (0.199 * m_b10 / b_denom)
    wf_b11 = wf_b * (0.801 * m_b11 / b_denom)
    mat = openmc.Material(name=name)
    mat.set_density("g/cm3", float(density_gcc))
    mat.add_nuclide("H1", wf_h, "wo")
    mat.add_nuclide("O16", wf_o, "wo")
    mat.add_nuclide("B10", wf_b10, "wo")
    mat.add_nuclide("B11", wf_b11, "wo")
    if include_sab:
        mat.add_s_alpha_beta("c_H_in_H2O")
    mat.temperature = float(temp_k)
    return mat


def make_helium(temp_k: float, name: str) -> openmc.Material:
    mat = openmc.Material(name=name)
    mat.set_density("g/cm3", 0.001598)
    mat.add_nuclide("He4", 1.0, "ao")
    mat.temperature = float(temp_k)
    return mat


def make_zircaloy4(temp_k: float, name: str) -> openmc.Material:
    mat = openmc.Material(name=name)
    mat.set_density("g/cm3", 6.56)
    mat.add_element("Zr", 0.9823, "wo")
    mat.add_element("Sn", 0.0145, "wo")
    mat.add_element("Fe", 0.0021, "wo")
    mat.add_element("Cr", 0.0010, "wo")
    mat.add_element("Hf", 0.0001, "wo")
    mat.temperature = float(temp_k)
    return mat


def make_inconel718(temp_k: float, name: str) -> openmc.Material:
    mat = openmc.Material(name=name)
    mat.set_density("g/cm3", 8.19)
    mat.add_element("Ni", 0.5250, "wo")
    mat.add_element("Cr", 0.1900, "wo")
    mat.add_element("Fe", 0.1815, "wo")
    mat.add_element("Nb", 0.0513, "wo")
    mat.add_element("Mo", 0.0305, "wo")
    mat.add_element("Ti", 0.0090, "wo")
    mat.add_element("Al", 0.0050, "wo")
    mat.add_element("Si", 0.0035, "wo")
    mat.add_element("Mn", 0.0035, "wo")
    mat.add_element("C", 0.0007, "wo")
    mat.temperature = float(temp_k)
    return mat


def make_ss304(temp_k: float, name: str) -> openmc.Material:
    mat = openmc.Material(name=name)
    mat.set_density("g/cm3", 8.00)
    mat.add_element("Fe", 0.68375, "wo")
    mat.add_element("Cr", 0.19000, "wo")
    mat.add_element("Ni", 0.09500, "wo")
    mat.add_element("Mn", 0.02000, "wo")
    mat.add_element("Si", 0.01000, "wo")
    mat.add_element("C", 0.00080, "wo")
    mat.add_element("P", 0.00045, "wo")
    mat.temperature = float(temp_k)
    return mat


def mix_ss304_water(ss304, water_no_sab, vf_ss304, temp_k, name):
    # OpenMC rejects mix_materials when any component already contains S(a,b);
    # mix without S(a,b) and reapply c_H_in_H2O directly to the homogenized material.
    mixed = openmc.Material.mix_materials([ss304, water_no_sab], [vf_ss304, 1.0 - vf_ss304], "vo", name=name)
    mixed.add_s_alpha_beta("c_H_in_H2O")
    mixed.temperature = float(temp_k)
    return mixed


z_active_edges, active_grid_types = build_vera_49_axial_mesh()
materials_list = []

water_inlet = make_borated_water(INLET_TEMP_K, INLET_RHO_GCC, "Water_Inlet")
water_exit = make_borated_water(INLET_TEMP_K, INLET_RHO_GCC, "Water_Exit")
he_inlet = make_helium(INLET_TEMP_K, "Helium_Active")
he_plenum = make_helium(INLET_TEMP_K, "Helium_Plenum")
zirc_inlet = make_zircaloy4(INLET_TEMP_K, "Zircaloy4_Lower")
zirc_active = make_zircaloy4(INLET_TEMP_K, "Zircaloy4_Active")
zirc_upper = make_zircaloy4(INLET_TEMP_K, "Zircaloy4_Upper")
inc_lower = make_inconel718(INLET_TEMP_K, "Inconel718_LowerEndGrid")
inc_upper = make_inconel718(INLET_TEMP_K, "Inconel718_UpperEndGrid")
ss_lower = make_ss304(INLET_TEMP_K, "SS304_Lower")
ss_upper = make_ss304(INLET_TEMP_K, "SS304_Upper")

vf_ss_plate = 0.50
assy_area = ASSY_PITCH**2
vf_ss_lower_noz = (LOWER_NOZZLE_MASS_G / 8.00) / (assy_area * (Z_LOWER_GAP_BOT - Z_LOWER_NOZZLE_BOT))
vf_ss_upper_noz = (UPPER_NOZZLE_MASS_G / 8.00) / (assy_area * (Z_UPPER_NOZZLE_TOP - Z_UPPER_GAP_TOP))

water_mix_base = make_borated_water(INLET_TEMP_K, INLET_RHO_GCC, "Water_Mix_Base", include_sab=False)
mat_lower_plate = mix_ss304_water(ss_lower, water_mix_base, vf_ss_plate, INLET_TEMP_K, "Lower_Core_Plate")
mat_upper_plate = mix_ss304_water(ss_upper, water_mix_base, vf_ss_plate, INLET_TEMP_K, "Upper_Core_Plate")
mat_lower_nozzle = mix_ss304_water(ss_lower, water_mix_base, vf_ss_lower_noz, INLET_TEMP_K, "Bottom_Nozzle")
mat_upper_nozzle = mix_ss304_water(ss_upper, water_mix_base, vf_ss_upper_noz, INLET_TEMP_K, "Top_Nozzle")

materials_list.extend([
    water_inlet, water_exit, he_inlet, he_plenum,
    zirc_inlet, zirc_active, zirc_upper,
    inc_lower, inc_upper,
    mat_lower_plate, mat_upper_plate,
    mat_lower_nozzle, mat_upper_nozzle,
])

fuel_iso = None
if not UNIQUE_ACTIVE_MATERIALS:
    fuel_iso = make_uo2_fuel(INLET_TEMP_K, "UO2_3.1wt_Isothermal")
    materials_list.append(fuel_iso)

s_r_fuel = openmc.ZCylinder(r=R_FUEL)
s_r_clad_in = openmc.ZCylinder(r=R_CLAD_IN)
s_r_clad_out = openmc.ZCylinder(r=R_CLAD_OUT)
s_r_gt_in = openmc.ZCylinder(r=R_GT_IN)
s_r_gt_out = openmc.ZCylinder(r=R_GT_OUT)
s_r_it_in = openmc.ZCylinder(r=R_IT_IN)
s_r_it_out = openmc.ZCylinder(r=R_IT_OUT)

h_in_end = spacer_grid_inner_half_width(1017.0, 8.19, 3.866)
h_in_mid = spacer_grid_inner_half_width(875.0, 6.56, 3.810)


def make_inner_box_region(h_in: float):
    return (
        +openmc.XPlane(x0=-h_in)
        & -openmc.XPlane(x0=+h_in)
        & +openmc.YPlane(y0=-h_in)
        & -openmc.YPlane(y0=+h_in)
    )


box_end = make_inner_box_region(h_in_end)
box_mid = make_inner_box_region(h_in_mid)


def make_fuel_pin_universe(mat_fuel, mat_cool, mat_clad, mat_gap, grid_kind=None, grid_mat=None):
    cells = [
        openmc.Cell(fill=mat_fuel, region=-s_r_fuel),
        openmc.Cell(fill=mat_gap, region=+s_r_fuel & -s_r_clad_in),
        openmc.Cell(fill=mat_clad, region=+s_r_clad_in & -s_r_clad_out),
    ]
    if grid_kind is None:
        cells.append(openmc.Cell(fill=mat_cool, region=+s_r_clad_out))
    else:
        box = box_end if grid_kind == "inconel" else box_mid
        cells.append(openmc.Cell(fill=mat_cool, region=+s_r_clad_out & box))
        cells.append(openmc.Cell(fill=grid_mat, region=~box))
    return openmc.Universe(cells=cells)


def make_tube_universe(r_in, r_out, mat_inner_water, mat_outer_water, mat_tube, grid_kind=None, grid_mat=None):
    cells = [
        openmc.Cell(fill=mat_inner_water, region=-r_in),
        openmc.Cell(fill=mat_tube, region=+r_in & -r_out),
    ]
    if grid_kind is None:
        cells.append(openmc.Cell(fill=mat_outer_water, region=+r_out))
    else:
        box = box_end if grid_kind == "inconel" else box_mid
        cells.append(openmc.Cell(fill=mat_outer_water, region=+r_out & box))
        cells.append(openmc.Cell(fill=grid_mat, region=~box))
    return openmc.Universe(cells=cells)


def make_plug_pin_universe(mat_plug, mat_cool):
    return openmc.Universe(cells=[
        openmc.Cell(fill=mat_plug, region=-s_r_clad_out),
        openmc.Cell(fill=mat_cool, region=+s_r_clad_out),
    ])


def make_plenum_pin_universe(mat_gas, mat_clad, mat_cool, with_end_grid=False):
    cells = [
        openmc.Cell(fill=mat_gas, region=-s_r_clad_in),
        openmc.Cell(fill=mat_clad, region=+s_r_clad_in & -s_r_clad_out),
    ]
    if not with_end_grid:
        cells.append(openmc.Cell(fill=mat_cool, region=+s_r_clad_out))
    else:
        cells.append(openmc.Cell(fill=mat_cool, region=+s_r_clad_out & box_end))
        cells.append(openmc.Cell(fill=inc_upper, region=~box_end))
    return openmc.Universe(cells=cells)


def make_uniform_17x17_lattice(u_fuel_pos, u_gt, u_it, outer_water, name):
    lat = openmc.RectLattice(name=name)
    lat.lower_left = (-0.5 * N_PINS * PIN_PITCH, -0.5 * N_PINS * PIN_PITCH)
    lat.pitch = (PIN_PITCH, PIN_PITCH)
    rows = []
    for r in range(N_PINS):
        row_u = []
        for c in range(N_PINS):
            if (r, c) == IT_POSITION:
                row_u.append(u_it)
            elif (r, c) in GT_POSITIONS:
                row_u.append(u_gt)
            else:
                row_u.append(u_fuel_pos)
        rows.append(row_u)
    lat.universes = rows
    lat.outer = openmc.Universe(cells=[openmc.Cell(fill=outer_water)])
    return lat


u_water_inlet = openmc.Universe(cells=[openmc.Cell(fill=water_inlet)])
u_water_exit = openmc.Universe(cells=[openmc.Cell(fill=water_exit)])

u_gt_lower = make_tube_universe(s_r_gt_in, s_r_gt_out, water_inlet, water_inlet, zirc_inlet)
u_it_lower = make_tube_universe(s_r_it_in, s_r_it_out, water_inlet, water_inlet, zirc_inlet)
u_gt_upper = make_tube_universe(s_r_gt_in, s_r_gt_out, water_exit, water_exit, zirc_upper)
u_it_upper = make_tube_universe(s_r_it_in, s_r_it_out, water_exit, water_exit, zirc_upper)
u_gt_grid8 = make_tube_universe(s_r_gt_in, s_r_gt_out, water_exit, water_exit, zirc_upper, "inconel", inc_upper)
u_it_grid8 = make_tube_universe(s_r_it_in, s_r_it_out, water_exit, water_exit, zirc_upper, "inconel", inc_upper)

lat_lower_gap = make_uniform_17x17_lattice(u_water_inlet, u_gt_lower, u_it_lower, water_inlet, "Lat_LowerGap")
lat_lower_plug = make_uniform_17x17_lattice(make_plug_pin_universe(zirc_inlet, water_inlet), u_gt_lower, u_it_lower, water_inlet, "Lat_LowerPlug")
lat_plenum_plain = make_uniform_17x17_lattice(make_plenum_pin_universe(he_plenum, zirc_upper, water_exit, False), u_gt_upper, u_it_upper, water_exit, "Lat_Plenum")
lat_plenum_grid8 = make_uniform_17x17_lattice(make_plenum_pin_universe(he_plenum, zirc_upper, water_exit, True), u_gt_grid8, u_it_grid8, water_exit, "Lat_Plenum_Grid8")
lat_upper_plug = make_uniform_17x17_lattice(make_plug_pin_universe(zirc_upper, water_exit), u_gt_upper, u_it_upper, water_exit, "Lat_UpperPlug")
lat_upper_gap = make_uniform_17x17_lattice(u_water_exit, u_gt_upper, u_it_upper, water_exit, "Lat_UpperGap")

iso_pin_cache = {{}}
if not UNIQUE_ACTIVE_MATERIALS:
    for gk, gmat in [(None, None), ("inconel", inc_lower), ("zirc4", zirc_active)]:
        iso_pin_cache[gk] = (
            make_fuel_pin_universe(fuel_iso, water_inlet, zirc_active, he_inlet, gk, gmat),
            make_tube_universe(s_r_gt_in, s_r_gt_out, water_inlet, water_inlet, zirc_active, gk, gmat),
            make_tube_universe(s_r_it_in, s_r_it_out, water_inlet, water_inlet, zirc_active, gk, gmat),
        )

# IDs stored in PySubchannel order [k][ry][rx] with ry=0 at -y and ry=16 at +y
fuel_ids = [[[0 for _ in range(N_PINS)] for _ in range(N_PINS)] for _ in range(N_AXIAL)]
cool_ids = [[[0 for _ in range(N_PINS)] for _ in range(N_PINS)] for _ in range(N_AXIAL)]
outer_gap_ids = [0 for _ in range(N_AXIAL)]
active_fuel_mats = []

active_lattices = []
for k in range(N_AXIAL):
    gk = active_grid_types[k]
    gmat = inc_lower if gk == "inconel" else (zirc_active if gk == "zirc4" else None)

    if UNIQUE_ACTIVE_MATERIALS:
        mat_outer_k = make_borated_water(INLET_TEMP_K, INLET_RHO_GCC, f"OuterGap_z{{k:02d}}")
        materials_list.append(mat_outer_k)
        outer_gap_ids[k] = int(mat_outer_k.id)
    else:
        mat_outer_k = water_inlet

    if not UNIQUE_ACTIVE_MATERIALS:
        u_f, u_g, u_i = iso_pin_cache[gk]
        lat_k = make_uniform_17x17_lattice(u_f, u_g, u_i, mat_outer_k, f"Lat_Active_z{{k:02d}}")
    else:
        lat_k = openmc.RectLattice(name=f"Lat_Active_z{{k:02d}}")
        lat_k.lower_left = (-0.5 * N_PINS * PIN_PITCH, -0.5 * N_PINS * PIN_PITCH)
        lat_k.pitch = (PIN_PITCH, PIN_PITCH)
        rows = []
        # openmc.RectLattice: r=0 is +y, r=16 is -y => ry = 16 - r, rx = c
        for r in range(N_PINS):
            ry = (N_PINS - 1) - r
            row_u = []
            for c in range(N_PINS):
                rx = c
                in_active_quad = (not QUARTER_SYMMETRY) or (r <= 8 and c >= 8)
                if not in_active_quad:
                    row_u.append(u_water_inlet)
                    continue
                mat_c = make_borated_water(INLET_TEMP_K, INLET_RHO_GCC, f"Cool_z{{k:02d}}_ry{{ry:02d}}_rx{{rx:02d}}")
                materials_list.append(mat_c)
                cool_ids[k][ry][rx] = int(mat_c.id)
                if (r, c) == IT_POSITION:
                    row_u.append(make_tube_universe(s_r_it_in, s_r_it_out, water_inlet, mat_c, zirc_active, gk, gmat))
                elif (r, c) in GT_POSITIONS:
                    row_u.append(make_tube_universe(s_r_gt_in, s_r_gt_out, water_inlet, mat_c, zirc_active, gk, gmat))
                else:
                    mat_f = make_uo2_fuel(INLET_TEMP_K, f"Fuel_z{{k:02d}}_ry{{ry:02d}}_rx{{rx:02d}}")
                    materials_list.append(mat_f)
                    active_fuel_mats.append(mat_f)
                    fuel_ids[k][ry][rx] = int(mat_f.id)
                    row_u.append(make_fuel_pin_universe(mat_f, mat_c, zirc_active, he_inlet, gk, gmat))
            rows.append(row_u)
        lat_k.universes = rows
        lat_k.outer = openmc.Universe(cells=[openmc.Cell(fill=mat_outer_k)])
    active_lattices.append(lat_k)

half_assy = 0.5 * ASSY_PITCH
x_min = openmc.XPlane(x0=0.0 if QUARTER_SYMMETRY else -half_assy, boundary_type="reflective")
x_max = openmc.XPlane(x0=+half_assy, boundary_type="reflective")
y_min = openmc.YPlane(y0=0.0 if QUARTER_SYMMETRY else -half_assy, boundary_type="reflective")
y_max = openmc.YPlane(y0=+half_assy, boundary_type="reflective")
radial_region = +x_min & -x_max & +y_min & -y_max

z_g8_bot = round(SPACER_GRIDS[7][2] - 0.5 * SPACER_GRIDS[7][3], 6)
z_g8_top = round(SPACER_GRIDS[7][2] + 0.5 * SPACER_GRIDS[7][3], 6)

z_planes_lower = [
    openmc.ZPlane(z0=Z_LOWER_REFL_BOT, boundary_type="vacuum"),
    openmc.ZPlane(z0=Z_LOWER_PLATE_BOT),
    openmc.ZPlane(z0=Z_LOWER_NOZZLE_BOT),
    openmc.ZPlane(z0=Z_LOWER_GAP_BOT),
    openmc.ZPlane(z0=Z_LOWER_PLUG_BOT),
]
z_planes_active = [openmc.ZPlane(z0=float(z)) for z in z_active_edges]
z_planes_upper = [
    openmc.ZPlane(z0=z_g8_bot),
    openmc.ZPlane(z0=z_g8_top),
    openmc.ZPlane(z0=Z_PLENUM_TOP),
    openmc.ZPlane(z0=Z_UPPER_PLUG_TOP),
    openmc.ZPlane(z0=Z_UPPER_GAP_TOP),
    openmc.ZPlane(z0=Z_UPPER_NOZZLE_TOP),
    openmc.ZPlane(z0=Z_UPPER_PLATE_TOP),
    openmc.ZPlane(z0=Z_UPPER_REFL_TOP, boundary_type="vacuum"),
]

root_cells = [
    openmc.Cell(name="Lower_Reflector", fill=water_inlet, region=radial_region & +z_planes_lower[0] & -z_planes_lower[1]),
    openmc.Cell(name="Lower_Core_Plate", fill=mat_lower_plate, region=radial_region & +z_planes_lower[1] & -z_planes_lower[2]),
    openmc.Cell(name="Bottom_Nozzle", fill=mat_lower_nozzle, region=radial_region & +z_planes_lower[2] & -z_planes_lower[3]),
    openmc.Cell(name="Lower_Gap", fill=lat_lower_gap, region=radial_region & +z_planes_lower[3] & -z_planes_lower[4]),
    openmc.Cell(name="Lower_End_Plug", fill=lat_lower_plug, region=radial_region & +z_planes_lower[4] & -z_planes_active[0]),
]
for k in range(N_AXIAL):
    root_cells.append(
        openmc.Cell(name=f"Active_Fuel_Level_{{k + 1:02d}}", fill=active_lattices[k], region=radial_region & +z_planes_active[k] & -z_planes_active[k + 1])
    )
root_cells.extend([
    openmc.Cell(name="Plenum_Below_Grid8", fill=lat_plenum_plain, region=radial_region & +z_planes_active[-1] & -z_planes_upper[0]),
    openmc.Cell(name="Plenum_Grid8_END", fill=lat_plenum_grid8, region=radial_region & +z_planes_upper[0] & -z_planes_upper[1]),
    openmc.Cell(name="Plenum_Above_Grid8", fill=lat_plenum_plain, region=radial_region & +z_planes_upper[1] & -z_planes_upper[2]),
    openmc.Cell(name="Upper_End_Plug", fill=lat_upper_plug, region=radial_region & +z_planes_upper[2] & -z_planes_upper[3]),
    openmc.Cell(name="Upper_Gap", fill=lat_upper_gap, region=radial_region & +z_planes_upper[3] & -z_planes_upper[4]),
    openmc.Cell(name="Top_Nozzle", fill=mat_upper_nozzle, region=radial_region & +z_planes_upper[4] & -z_planes_upper[5]),
    openmc.Cell(name="Upper_Core_Plate", fill=mat_upper_plate, region=radial_region & +z_planes_upper[5] & -z_planes_upper[6]),
    openmc.Cell(name="Upper_Reflector", fill=water_exit, region=radial_region & +z_planes_upper[6] & -z_planes_upper[7]),
])

geometry = openmc.Geometry(openmc.Universe(cells=root_cells))
materials = openmc.Materials(materials_list)

settings = openmc.Settings()
settings.run_mode = "eigenvalue"
settings.batches = BATCHES
settings.inactive = INACTIVE
settings.particles = PARTICLES
settings.temperature = {{
    "method": "interpolation",
    "default": INLET_TEMP_K,
    "range": (294.0, 2500.0),
    "tolerance": 1000.0,
}}

lat_half = 0.5 * N_PINS * PIN_PITCH
src_ll = [0.0 if QUARTER_SYMMETRY else -lat_half, 0.0 if QUARTER_SYMMETRY else -lat_half, Z_FUEL_BOT]
src_ur = [lat_half, lat_half, Z_FUEL_TOP]
try:
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box(src_ll, src_ur), constraints={{"fissionable": True}}
    )
except (AttributeError, TypeError):
    settings.source = openmc.Source(
        space=openmc.stats.Box(src_ll, src_ur, only_fissionable=True)
    )

entropy_mesh = openmc.RegularMesh()
entropy_mesh.lower_left = src_ll
entropy_mesh.upper_right = src_ur
entropy_mesh.dimension = (9, 9, 20) if QUARTER_SYMMETRY else (17, 17, 20)
settings.entropy_mesh = entropy_mesh

power_mesh = openmc.RectilinearMesh(name="VERA_P6_3D_Pin_Mesh")
if QUARTER_SYMMETRY:
    xy_edges = np.array([0.0] + [0.63 + i * PIN_PITCH for i in range(9)], dtype=float)
else:
    xy_edges = np.linspace(-lat_half, lat_half, N_PINS + 1)
power_mesh.x_grid = xy_edges
power_mesh.y_grid = xy_edges
power_mesh.z_grid = z_active_edges

tally_power = openmc.Tally(name="pin_power_3d")
tally_power.filters = [openmc.MeshFilter(power_mesh)]
tally_power.scores = ["kappa-fission", "heating-local"]

# 2-group flux (0.625 eV) restricted strictly to the UO2 pellet volume
energy_2g_filter = openmc.EnergyFilter([0.0, 0.625, 20.0e6])
tally_fuel_flux = openmc.Tally(name="pin_fuel_flux_2g")
if UNIQUE_ACTIVE_MATERIALS:
    tally_fuel_flux.filters = [openmc.MaterialFilter(active_fuel_mats), energy_2g_filter]
else:
    tally_fuel_flux.filters = [
        openmc.MeshFilter(power_mesh),
        openmc.MaterialFilter([fuel_iso]),
        energy_2g_filter,
    ]
tally_fuel_flux.scores = ["flux"]
tallies = openmc.Tallies([tally_power, tally_fuel_flux])

model = openmc.Model(geometry=geometry, materials=materials, settings=settings, tallies=tallies)
model.export_to_xml()

mat_map = {{
    "quarter_symmetry": QUARTER_SYMMETRY,
    "unique_active_materials": UNIQUE_ACTIVE_MATERIALS,
    "n_axial": N_AXIAL,
    "n_pins": N_PINS,
    "index_order": "z_ry_rx_with_ry0_at_minus_y",
    "fuel_ids": fuel_ids,
    "cool_ids": cool_ids,
    "outer_gap_ids": outer_gap_ids,
    "water_exit_id": int(water_exit.id),
    "he_plenum_id": int(he_plenum.id),
    "zirc_active_id": int(zirc_active.id),
    "zirc_upper_id": int(zirc_upper.id),
    "inc_upper_id": int(inc_upper.id),
    "upper_nozzle_id": int(mat_upper_nozzle.id),
    "upper_plate_id": int(mat_upper_plate.id),
    "vf_ss_upper_noz": float(vf_ss_upper_noz),
    "vf_ss_upper_plate": float(vf_ss_plate),
    "pin_power_tally_name": "pin_power_3d",
    "fuel_flux_tally_name": "pin_fuel_flux_2g",
}}
with open("material_map.json", "w", encoding="utf-8") as fh:
    json.dump(mat_map, fh, indent=2)
print(
    f"VERA P6 XMLs generated: {{len(materials_list)}} materials "
    f"(quarter={{QUARTER_SYMMETRY}}, unique={{UNIQUE_ACTIVE_MATERIALS}})."
)
'''


def _render_extract_statepoint_py(
    *,
    quarter_symmetry: bool,
    preferred_score: str = "kappa-fission",
) -> str:
    return f'''"""Extracts 3D tallies from OpenMC HDF5 statepoint to NPZ/JSON (no h5py on host)."""

import glob
import json
import os
import re
import numpy as np
import openmc

QUARTER_SYMMETRY = {bool(quarter_symmetry)!r}
PREFERRED_SCORE = {preferred_score!r}


def find_latest_statepoint(directory: str = ".") -> str:
    candidates = glob.glob(os.path.join(directory, "statepoint.*.h5"))
    if not candidates:
        raise FileNotFoundError(f"No statepoint.*.h5 found in '{{directory}}'.")

    def batch_num(path_str: str) -> int:
        m = re.search(r"statepoint\\.(\\d+)\\.h5$", path_str)
        return int(m.group(1)) if m else -1

    return max(candidates, key=batch_num)


sp_path = find_latest_statepoint(".")
with openmc.StatePoint(sp_path) as sp:
    t_pin = sp.get_tally(name="pin_power_3d")
    score_used = PREFERRED_SCORE if PREFERRED_SCORE in t_pin.scores else t_pin.scores[0]
    mesh = t_pin.find_filter(openmc.MeshFilter).mesh
    nxy = 9 if QUARTER_SYMMETRY else 17
    nz = 49
    # OpenMC RectilinearMesh order: x fastest, then y, then z => reshape (nz, ny, nx)
    pin_mean = np.asarray(
        t_pin.get_values(scores=[score_used], value="mean"), dtype=np.float64
    ).reshape((nz, nxy, nxy))
    pin_std = np.asarray(
        t_pin.get_values(scores=[score_used], value="std_dev"), dtype=np.float64
    ).reshape((nz, nxy, nxy))
    z_edges_m = np.asarray(mesh.z_grid, dtype=np.float64) * 1.0e-2
    keff_val = float(sp.keff.nominal_value)
    keff_std = float(sp.keff.std_dev)
    n_batches = int(sp.n_batches)
    n_inactive = int(sp.n_inactive)
    n_particles = int(sp.n_particles)

    payload = {{
        "pin_mean": pin_mean,
        "pin_std": pin_std,
        "z_edges_m": z_edges_m,
    }}
    try:
        t_ff = sp.get_tally(name="pin_fuel_flux_2g")
        has_mesh_f = any(isinstance(flt, openmc.MeshFilter) for flt in t_ff.filters)
        s_fi = t_ff.get_score_index("flux")
        shapes_ff = [len(flt.bins) for flt in t_ff.filters]
        m_nd = np.asarray(t_ff.mean[:, 0, s_fi], dtype=np.float64).reshape(*shapes_ff)
        sd_nd = np.asarray(t_ff.std_dev[:, 0, s_fi], dtype=np.float64).reshape(*shapes_ff)
        if has_mesh_f:
            mesh_ax = next(i for i, flt in enumerate(t_ff.filters) if isinstance(flt, openmc.MeshFilter))
            en_ax = next(i for i, flt in enumerate(t_ff.filters) if isinstance(flt, openmc.EnergyFilter))
            mat_ax = next(i for i, flt in enumerate(t_ff.filters) if isinstance(flt, openmc.MaterialFilter))
            m_nd = np.moveaxis(m_nd, [mesh_ax, en_ax, mat_ax], [0, 1, 2])[:, :, 0]
            sd_nd = np.moveaxis(sd_nd, [mesh_ax, en_ax, mat_ax], [0, 1, 2])[:, :, 0]
            payload["flux_th_raw"] = m_nd[:, 0].reshape((nz, nxy, nxy))
            payload["flux_th_std"] = sd_nd[:, 0].reshape((nz, nxy, nxy))
            payload["flux_fast_raw"] = m_nd[:, 1].reshape((nz, nxy, nxy))
            payload["flux_fast_std"] = sd_nd[:, 1].reshape((nz, nxy, nxy))
        elif os.path.isfile("material_map.json"):
            with open("material_map.json", "r", encoding="utf-8") as mfh:
                mat_map = json.load(mfh)
            mat_ax = next(i for i, flt in enumerate(t_ff.filters) if isinstance(flt, openmc.MaterialFilter))
            en_ax = next(i for i, flt in enumerate(t_ff.filters) if isinstance(flt, openmc.EnergyFilter))
            mat_bins = [int(b) for b in t_ff.filters[mat_ax].bins]
            if mat_ax != 0:
                m_nd = np.moveaxis(m_nd, [mat_ax, en_ax], [0, 1])
                sd_nd = np.moveaxis(sd_nd, [mat_ax, en_ax], [0, 1])
            fuel_ids = mat_map["fuel_ids"]
            offset = 8 if QUARTER_SYMMETRY else 0
            id_to_pos = {{}}
            for kz in range(nz):
                for ry_i in range(17):
                    for rx_i in range(17):
                        fid = int(fuel_ids[kz][ry_i][rx_i])
                        if fid > 0:
                            iy_q = ry_i - offset
                            ix_q = rx_i - offset
                            if 0 <= iy_q < nxy and 0 <= ix_q < nxy:
                                id_to_pos[fid] = (kz, iy_q, ix_q)
            f_th_raw = np.zeros((nz, nxy, nxy), dtype=np.float64)
            f_th_std = np.zeros((nz, nxy, nxy), dtype=np.float64)
            f_fa_raw = np.zeros((nz, nxy, nxy), dtype=np.float64)
            f_fa_std = np.zeros((nz, nxy, nxy), dtype=np.float64)
            for bi, mid in enumerate(mat_bins):
                pos = id_to_pos.get(mid)
                if pos is not None:
                    f_th_raw[pos] = m_nd[bi, 0]
                    f_th_std[pos] = sd_nd[bi, 0]
                    f_fa_raw[pos] = m_nd[bi, 1]
                    f_fa_std[pos] = sd_nd[bi, 1]
            payload["flux_th_raw"] = f_th_raw
            payload["flux_th_std"] = f_th_std
            payload["flux_fast_raw"] = f_fa_raw
            payload["flux_fast_std"] = f_fa_std
    except Exception:
        pass

np.savez("extracted_tallies.npz", **payload)
meta = {{
    "statepoint": os.path.basename(sp_path),
    "k_eff": keff_val,
    "k_eff_std": keff_std,
    "score_used": score_used,
    "quarter_symmetry": QUARTER_SYMMETRY,
    "batches": n_batches,
    "inactive": n_inactive,
    "particles": n_particles,
    "shape": [nz, nxy, nxy],
}}
with open("extracted_meta.json", "w", encoding="utf-8") as fh:
    json.dump(meta, fh, indent=2)
print(
    f"VERA P6 tallies extracted from {{meta['statepoint']}}: "
    f"k_eff={{keff_val:.5f}} +/- {{keff_std:.5f}} ({{score_used}})."
)
'''


def write_vera_p6_openmc_helper_scripts(
    openmc_dir: Path,
    *,
    quarter_symmetry: bool,
    particles: int,
    batches: int,
    inactive: int,
    unique_active_materials: bool,
    score: str = "kappa-fission",
    t_inlet_k: float = INLET_TEMP_K,
    rho_inlet_gcc: float = INLET_RHO_GCC,
) -> tuple[Path, Path]:
    """Writes `build_vera_p6_coupled.py` and `extract_statepoint.py` to `openmc_dir`."""
    openmc_dir.mkdir(parents=True, exist_ok=True)
    build_py = openmc_dir / "build_vera_p6_coupled.py"
    extract_py = openmc_dir / "extract_statepoint.py"
    build_py.write_text(
        _render_build_vera_p6_coupled_py(
            quarter_symmetry=quarter_symmetry,
            particles=particles,
            batches=batches,
            inactive=inactive,
            unique_active_materials=unique_active_materials,
            t_inlet_k=t_inlet_k,
            rho_inlet_gcc=rho_inlet_gcc,
        ),
        encoding="utf-8",
    )
    extract_py.write_text(
        _render_extract_statepoint_py(
            quarter_symmetry=quarter_symmetry,
            preferred_score=score,
        ),
        encoding="utf-8",
    )
    return build_py, extract_py


def update_vera_p6_materials_xml(
    mat_xml: Path,
    mat_map: dict[str, Any],
    *,
    t_fuel_eff_k: NDArray[np.float64],
    t_cool_k: NDArray[np.float64],
    rho_cool_kg_m3: NDArray[np.float64],
    t_cool_inlet_k: float,
    rho_cool_inlet_kg_m3: float,
    t_cool_outlet_k: float,
    rho_cool_outlet_kg_m3: float,
    t_bounds_k: tuple[float, float] = (294.0, 2500.0),
) -> Path:
    """Updates VERA P6 `materials.xml` respecting `(k, ry, rx)` (`r = 16 - ry`), GT/IT, and upper structures."""
    del rho_cool_inlet_kg_m3
    t_lo, t_hi = float(t_bounds_k[0]), float(t_bounds_k[1])
    fuel_ids = mat_map["fuel_ids"]
    cool_ids = mat_map["cool_ids"]
    n_z = len(fuel_ids)
    n_pins = len(fuel_ids[0])

    tf = np.clip(np.asarray(t_fuel_eff_k, dtype=np.float64), t_lo, t_hi)
    tc = np.clip(np.asarray(t_cool_k, dtype=np.float64), t_lo, t_hi)
    rc_g_cm3 = np.maximum(np.asarray(rho_cool_kg_m3, dtype=np.float64) * 1.0e-3, 1.0e-4)

    rho_map: dict[int, float] = {}
    temp_map: dict[int, float] = {}

    outer_gap_ids = mat_map.get("outer_gap_ids", [])
    for k in range(n_z):
        t_plane_vals: list[float] = []
        r_plane_vals: list[float] = []
        for ry in range(n_pins):
            for rx in range(n_pins):
                fid = int(fuel_ids[k][ry][rx])
                cid = int(cool_ids[k][ry][rx])
                if fid > 0:
                    temp_map[fid] = float(tf[k, ry, rx])
                if cid > 0:
                    t_val = float(tc[k, ry, rx])
                    r_val = float(rc_g_cm3[k, ry, rx])
                    temp_map[cid] = t_val
                    rho_map[cid] = r_val
                    t_plane_vals.append(t_val)
                    r_plane_vals.append(r_val)
        if k < len(outer_gap_ids) and int(outer_gap_ids[k]) > 0 and t_plane_vals:
            oid = int(outer_gap_ids[k])
            temp_map[oid] = float(np.mean(t_plane_vals))
            rho_map[oid] = float(np.mean(r_plane_vals))

    t_in_eff = float(np.clip(t_cool_inlet_k, t_lo, t_hi))
    t_out_eff = float(np.clip(t_cool_outlet_k, t_lo, t_hi))
    rho_out_gcc = float(max(rho_cool_outlet_kg_m3 * 1.0e-3, 1.0e-4))
    t_mid_active = 0.5 * (t_in_eff + t_out_eff)

    if int(mat_map.get("water_exit_id", 0)) > 0:
        wid = int(mat_map["water_exit_id"])
        temp_map[wid] = t_out_eff
        rho_map[wid] = rho_out_gcc
    for key, val in (
        ("he_plenum_id", t_out_eff),
        ("zirc_upper_id", t_out_eff),
        ("inc_upper_id", t_out_eff),
        ("zirc_active_id", t_mid_active),
    ):
        mid = int(mat_map.get(key, 0))
        if mid > 0:
            temp_map[mid] = val

    for id_key, vf_key in (
        ("upper_nozzle_id", "vf_ss_upper_noz"),
        ("upper_plate_id", "vf_ss_upper_plate"),
    ):
        mid = int(mat_map.get(id_key, 0))
        if mid > 0:
            vf_ss = float(mat_map.get(vf_key, 0.5))
            temp_map[mid] = t_out_eff
            rho_map[mid] = vf_ss * SS304_DENSITY_GCC + (1.0 - vf_ss) * rho_out_gcc

    return patch_openmc_materials_xml(mat_xml, rho_map, temp_map)


# ==============================================================================
# 3. TRANSPORT DRIVERS (DOCKER, NATIVE, AND SURROGATE)
# ==============================================================================

def resolve_nuclear_data_path(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
    elif os.environ.get("OPENMC_CROSS_SECTIONS"):
        p = Path(os.environ["OPENMC_CROSS_SECTIONS"]).expanduser().resolve()
    else:
        p = next((c for c in DEFAULT_NUCLEAR_DATA_CANDIDATES if c.exists()), DEFAULT_NUCLEAR_DATA_CANDIDATES[0])
    if p.is_dir():
        p = p / "cross_sections.xml"
    if not p.is_file():
        raise FileNotFoundError(
            f"cross_sections.xml file not found: '{p}'. "
            "Pass --nuclear-data or set OPENMC_CROSS_SECTIONS."
        )
    return p


def _cleanup_old_statepoints(openmc_dir: Path, iteration: int, *, keep: bool) -> None:
    for sp in sorted(openmc_dir.glob("statepoint.*.h5")):
        if keep:
            dst = openmc_dir / f"statepoint_iter_{max(iteration - 1, 0):02d}.h5"
            if not dst.exists():
                shutil.copy2(sp, dst)
        sp.unlink(missing_ok=True)
    for summ in (
        openmc_dir / "summary.h5",
        openmc_dir / "extracted_tallies.npz",
        openmc_dir / "extracted_meta.json",
    ):
        summ.unlink(missing_ok=True)


def _load_extracted_result(openmc_dir: Path) -> TransportStepResult:
    meta = json.loads((openmc_dir / "extracted_meta.json").read_text(encoding="utf-8"))
    with np.load(openmc_dir / "extracted_tallies.npz") as data:
        pin_mean = np.ascontiguousarray(np.asarray(data["pin_mean"], dtype=np.float64))
        pin_std = np.ascontiguousarray(np.asarray(data["pin_std"], dtype=np.float64))
        z_edges_m = np.ascontiguousarray(np.asarray(data["z_edges_m"], dtype=np.float64))
        flux_th = (
            np.ascontiguousarray(np.asarray(data["flux_th_raw"], dtype=np.float64))
            if "flux_th_raw" in data
            else None
        )
        flux_th_std = (
            np.ascontiguousarray(np.asarray(data["flux_th_std"], dtype=np.float64))
            if "flux_th_std" in data
            else None
        )
        flux_fast = (
            np.ascontiguousarray(np.asarray(data["flux_fast_raw"], dtype=np.float64))
            if "flux_fast_raw" in data
            else None
        )
        flux_fast_std = (
            np.ascontiguousarray(np.asarray(data["flux_fast_std"], dtype=np.float64))
            if "flux_fast_std" in data
            else None
        )
    return TransportStepResult(
        pin_power_raw=pin_mean,
        pin_power_std=pin_std,
        z_edges_m=z_edges_m,
        k_eff=float(meta["k_eff"]),
        k_eff_std=float(meta["k_eff_std"]),
        quarter_symmetry=bool(meta.get("quarter_symmetry", True)),
        score_used=str(meta.get("score_used", "kappa-fission")),
        unit="eV/src",
        flux_th_raw=flux_th,
        flux_th_std=flux_th_std,
        flux_fast_raw=flux_fast,
        flux_fast_std=flux_fast_std,
    )


class DockerOpenMCVeraP6Driver:
    """Runs 3D VERA P6 / 3A OpenMC inside the Docker container (`openmc/openmc:latest`)."""

    def __init__(
        self,
        openmc_dir: Path,
        nuclear_data_xs: Path,
        *,
        docker_image: str = "openmc/openmc:latest",
        quarter_symmetry: bool = True,
        unique_active_materials: bool = True,
        particles: int = 2_000_000,
        batches: int = 500,
        inactive: int = 200,
        score: str = "kappa-fission",
        threads: int | None = None,
        keep_statepoints: bool = False,
        logger: TeeConsoleLogger | None = None,
    ) -> None:
        self.openmc_dir = openmc_dir.resolve()
        self.xs_path = nuclear_data_xs.resolve()
        self.docker_image = docker_image
        self.quarter_symmetry = bool(quarter_symmetry)
        self.unique_active_materials = bool(unique_active_materials)
        self.particles = int(particles)
        self.batches = int(batches)
        self.inactive = int(inactive)
        self.score = score
        self.threads = threads
        self.keep_statepoints = keep_statepoints
        self.logger = logger
        self._mat_map: dict[str, Any] = {}

    def _docker_exec(self, inner_cmd: list[str]) -> None:
        xs_dir = self.xs_path.parent.resolve()
        cmd = [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{self.openmc_dir}:/work",
            "-v",
            f"{xs_dir}:/nuclear_data:ro",
            "-e",
            f"OPENMC_CROSS_SECTIONS=/nuclear_data/{self.xs_path.name}",
            "-w",
            "/work",
            self.docker_image,
            *inner_cmd,
        ]
        if self.logger is not None:
            rc = self.logger.run_streaming_subprocess(cmd)
        else:
            proc = subprocess.run(cmd, check=False)
            rc = int(proc.returncode)
        if rc != 0:
            raise RuntimeError(
                f"Docker OpenMC command failed (exit code {rc}): {' '.join(inner_cmd)}"
            )

    def initialize(self) -> None:
        write_vera_p6_openmc_helper_scripts(
            self.openmc_dir,
            quarter_symmetry=self.quarter_symmetry,
            particles=self.particles,
            batches=self.batches,
            inactive=self.inactive,
            unique_active_materials=self.unique_active_materials,
            score=self.score,
        )
        self._docker_exec(["python3", "build_vera_p6_coupled.py"])
        self._mat_map = json.loads((self.openmc_dir / "material_map.json").read_text(encoding="utf-8"))

    def update_materials(
        self,
        t_fuel_eff_k: NDArray[np.float64],
        t_cool_k: NDArray[np.float64],
        rho_cool_kg_m3: NDArray[np.float64],
        *,
        t_cool_inlet_k: float,
        rho_cool_inlet_kg_m3: float,
        t_cool_outlet_k: float,
        rho_cool_outlet_kg_m3: float,
    ) -> None:
        if not self.unique_active_materials:
            return
        update_vera_p6_materials_xml(
            self.openmc_dir / "materials.xml",
            self._mat_map,
            t_fuel_eff_k=t_fuel_eff_k,
            t_cool_k=t_cool_k,
            rho_cool_kg_m3=rho_cool_kg_m3,
            t_cool_inlet_k=t_cool_inlet_k,
            rho_cool_inlet_kg_m3=rho_cool_inlet_kg_m3,
            t_cool_outlet_k=t_cool_outlet_k,
            rho_cool_outlet_kg_m3=rho_cool_outlet_kg_m3,
        )

    def run_transport(self, iteration: int) -> TransportStepResult:
        _cleanup_old_statepoints(self.openmc_dir, iteration, keep=self.keep_statepoints)
        omc_cmd = ["openmc"]
        if self.threads is not None and self.threads > 0:
            omc_cmd.extend(["-s", str(int(self.threads))])
        self._docker_exec(omc_cmd)
        self._docker_exec(["python3", "extract_statepoint.py"])
        return _load_extracted_result(self.openmc_dir)

    def finalize(self) -> None:
        return None


class NativeOpenMCVeraP6Driver:
    """Runs 3D VERA P6 / 3A OpenMC installed locally on the host."""

    def __init__(
        self,
        openmc_dir: Path,
        nuclear_data_xs: Path,
        *,
        executable: str = "openmc",
        quarter_symmetry: bool = True,
        unique_active_materials: bool = True,
        particles: int = 2_000_000,
        batches: int = 500,
        inactive: int = 200,
        score: str = "kappa-fission",
        threads: int | None = None,
        keep_statepoints: bool = False,
        logger: TeeConsoleLogger | None = None,
    ) -> None:
        self.openmc_dir = openmc_dir.resolve()
        self.xs_path = nuclear_data_xs.resolve()
        self.executable = executable
        self.quarter_symmetry = bool(quarter_symmetry)
        self.unique_active_materials = bool(unique_active_materials)
        self.particles = int(particles)
        self.batches = int(batches)
        self.inactive = int(inactive)
        self.score = score
        self.threads = threads
        self.keep_statepoints = keep_statepoints
        self.logger = logger
        self._mat_map: dict[str, Any] = {}

    def _run_local(self, cmd: list[str]) -> None:
        env = dict(os.environ)
        env["OPENMC_CROSS_SECTIONS"] = str(self.xs_path)
        if self.logger is not None:
            rc = self.logger.run_streaming_subprocess(cmd, cwd=self.openmc_dir, env=env)
        else:
            proc = subprocess.run(cmd, cwd=self.openmc_dir, env=env, check=False)
            rc = int(proc.returncode)
        if rc != 0:
            raise RuntimeError(
                f"Native OpenMC command failed (exit code {rc}): {' '.join(cmd)}"
            )

    def initialize(self) -> None:
        write_vera_p6_openmc_helper_scripts(
            self.openmc_dir,
            quarter_symmetry=self.quarter_symmetry,
            particles=self.particles,
            batches=self.batches,
            inactive=self.inactive,
            unique_active_materials=self.unique_active_materials,
            score=self.score,
        )
        self._run_local([sys.executable, "build_vera_p6_coupled.py"])
        self._mat_map = json.loads((self.openmc_dir / "material_map.json").read_text(encoding="utf-8"))

    def update_materials(
        self,
        t_fuel_eff_k: NDArray[np.float64],
        t_cool_k: NDArray[np.float64],
        rho_cool_kg_m3: NDArray[np.float64],
        *,
        t_cool_inlet_k: float,
        rho_cool_inlet_kg_m3: float,
        t_cool_outlet_k: float,
        rho_cool_outlet_kg_m3: float,
    ) -> None:
        if not self.unique_active_materials:
            return
        update_vera_p6_materials_xml(
            self.openmc_dir / "materials.xml",
            self._mat_map,
            t_fuel_eff_k=t_fuel_eff_k,
            t_cool_k=t_cool_k,
            rho_cool_kg_m3=rho_cool_kg_m3,
            t_cool_inlet_k=t_cool_inlet_k,
            rho_cool_inlet_kg_m3=rho_cool_inlet_kg_m3,
            t_cool_outlet_k=t_cool_outlet_k,
            rho_cool_outlet_kg_m3=rho_cool_outlet_kg_m3,
        )

    def run_transport(self, iteration: int) -> TransportStepResult:
        _cleanup_old_statepoints(self.openmc_dir, iteration, keep=self.keep_statepoints)
        omc_cmd = [self.executable]
        if self.threads is not None and self.threads > 0:
            omc_cmd.extend(["-s", str(int(self.threads))])
        self._run_local(omc_cmd)
        self._run_local([sys.executable, "extract_statepoint.py"])
        return _load_extracted_result(self.openmc_dir)

    def finalize(self) -> None:
        return None


class SurrogateVeraP6Driver:
    """3D physical surrogate driver calibrated to VERA Problem 6 / 3A (no OpenMC)."""

    def __init__(
        self,
        *,
        quarter_symmetry: bool = True,
        mode: str = "coupled",
        total_power_w: float = RATED_POWER_W,
        mc_noise_rel: float = 0.0,
        k_eff_noise_pcm: float = 0.0,
        seed: int = 2026,
    ) -> None:
        self.quarter_symmetry = bool(quarter_symmetry)
        self.mode = mode.strip().lower()
        self.total_power_w = float(total_power_w)
        self.mc_noise_rel = max(float(mc_noise_rel), 0.0)
        self.k_eff_noise_pcm = max(float(k_eff_noise_pcm), 0.0)
        self._rng = np.random.default_rng(int(seed))

        self.z_edges_m, grid_types = build_vera_49_axial_edges_m()
        self._dz = np.diff(self.z_edges_m)
        z_mid = 0.5 * (self.z_edges_m[:-1] + self.z_edges_m[1:])
        self._u_z = (z_mid - float(self.z_edges_m[0])) / float(self.z_edges_m[-1] - self.z_edges_m[0])
        self._grid_dip = np.ones(N_AXIAL, dtype=np.float64)
        for k, gt in enumerate(grid_types):
            if gt == "inconel":
                self._grid_dip[k] = 0.935
            elif gt == "zirc4":
                self._grid_dip[k] = 0.955

        ds = _load_vera_reference_dataset()
        if self.mode == "vera3a":
            rad_q = _json_matrix_to_ndarray(ds["radial_pin_power_vera3a_isothermal_9x9"]["VERA_KENO_V"])
        else:
            rad_q = _json_matrix_to_ndarray(ds["radial_pin_power_coupled_9x9"]["MC21_CTF"])
        rad_q_clean = np.where(np.isfinite(rad_q), rad_q, 0.0)
        self._radial_17 = unfold_quarter_pin_power_to_full(rad_q_clean, half_pin_boundary=False)
        self._fuel_mask_17 = self._radial_17 > 0.0

        self._t_fuel = np.full((N_AXIAL, N_PINS, N_PINS), INLET_TEMP_K, dtype=np.float64)
        self._t_cool = np.full((N_AXIAL, N_PINS, N_PINS), INLET_TEMP_K, dtype=np.float64)
        self._rho_cool = np.full((N_AXIAL, N_PINS, N_PINS), INLET_RHO_GCC * 1.0e3, dtype=np.float64)

    def initialize(self) -> None:
        return None

    def update_materials(
        self,
        t_fuel_eff_k: NDArray[np.float64],
        t_cool_k: NDArray[np.float64],
        rho_cool_kg_m3: NDArray[np.float64],
        *,
        t_cool_inlet_k: float,
        rho_cool_inlet_kg_m3: float,
        t_cool_outlet_k: float,
        rho_cool_outlet_kg_m3: float,
    ) -> None:
        del t_cool_inlet_k, rho_cool_inlet_kg_m3, t_cool_outlet_k, rho_cool_outlet_kg_m3
        self._t_fuel = np.asarray(t_fuel_eff_k, dtype=np.float64).copy()
        self._t_cool = np.asarray(t_cool_k, dtype=np.float64).copy()
        self._rho_cool = np.asarray(rho_cool_kg_m3, dtype=np.float64).copy()

    def run_transport(self, iteration: int) -> TransportStepResult:
        del iteration
        if self.mode == "vera3a":
            base_ax = np.sin(math.pi * (0.04 + 0.92 * self._u_z)) * self._grid_dip
            p_17 = (base_ax * self._dz)[:, None, None] * self._radial_17[None, :, :]
            k_eff = 1.17572
        else:
            base_ax = np.sin(math.pi * (0.04 + 0.92 * self._u_z)) * self._grid_dip
            rho_ax = np.mean(self._rho_cool[:, self._fuel_mask_17], axis=1)
            rho_mean = max(float(np.mean(rho_ax)), 1.0)
            density_tilt = np.power(np.clip(rho_ax / rho_mean, 0.7, 1.4), 1.8) * np.exp(-0.22 * (self._u_z - 0.42))
            tf_ref = max(float(np.mean(self._t_fuel[:, self._fuel_mask_17])), 300.0)
            tf_mod = np.where(
                self._fuel_mask_17[None, :, :],
                np.power(np.clip(tf_ref / np.maximum(self._t_fuel, 300.0), 0.7, 1.3), 0.01),
                0.0,
            )
            p_17 = (base_ax * density_tilt * self._dz)[:, None, None] * self._radial_17[None, :, :] * tf_mod
            # Calibrated to converge near MC21/CTF (1.16424) under typical HFP (T_f,eff~914.14 K, rho~700.35 kg/m³)
            d_tf = float(np.mean(self._t_fuel[:, self._fuel_mask_17])) - 914.14
            d_rho = float(np.mean(self._rho_cool[:, self._fuel_mask_17])) - 700.35
            k_eff = KEFF_REF_MC21_CTF + (-2.4 * d_tf + 14.0 * d_rho) * 1.0e-5

        p_17 = np.where(self._fuel_mask_17[None, :, :], np.maximum(p_17, 1.0e-30), 0.0)
        p_17 *= self.total_power_w / max(float(np.sum(p_17)), 1.0e-30)

        k_std = max(self.k_eff_noise_pcm, 0.0) * 1.0e-5
        if k_std > 0.0:
            k_eff += float(self._rng.normal(0.0, k_std))

        if self.quarter_symmetry:
            # Convert to 9×9 quadrant with half-pin weights at qr=0/qc=0 boundaries
            p_out = p_17[:, 8:, 8:].copy()
            p_out[:, 0, :] *= 0.5
            p_out[:, :, 0] *= 0.5
            active_out = p_out > 0.0
        else:
            p_out = p_17.copy()
            active_out = self._fuel_mask_17[None, :, :].repeat(N_AXIAL, axis=0)

        if self.mc_noise_rel > 0.0:
            std_out = np.where(active_out, p_out * self.mc_noise_rel, 0.0)
            p_out = np.where(active_out, np.maximum(p_out + self._rng.normal(0.0, std_out), 1.0e-30), 0.0)
        else:
            std_out = np.zeros_like(p_out)

        syn_flux = synthesize_surrogate_fuel_flux_2g(
            p_17,
            self._rho_cool,
            r_fuel_m=R_FUEL_CM * 1.0e-2,
            dz_m=self._dz,
            guide_tube_mask=~self._fuel_mask_17,
            mc_noise_rel=self.mc_noise_rel,
            seed=2026 + int(self._rng.integers(0, 10_000)),
        )
        if self.quarter_symmetry:
            f_th_si = syn_flux.flux_thermal_n_m2_s[:, 8:, 8:].copy()
            f_fa_si = syn_flux.flux_fast_n_m2_s[:, 8:, 8:].copy()
            f_th_sd_si = (
                syn_flux.flux_thermal_std_n_m2_s[:, 8:, 8:].copy()
                if syn_flux.flux_thermal_std_n_m2_s is not None
                else np.zeros_like(f_th_si)
            )
            f_fa_sd_si = (
                syn_flux.flux_fast_std_n_m2_s[:, 8:, 8:].copy()
                if syn_flux.flux_fast_std_n_m2_s is not None
                else np.zeros_like(f_fa_si)
            )
        else:
            f_th_si = syn_flux.flux_thermal_n_m2_s.copy()
            f_fa_si = syn_flux.flux_fast_n_m2_s.copy()
            f_th_sd_si = (
                syn_flux.flux_thermal_std_n_m2_s.copy()
                if syn_flux.flux_thermal_std_n_m2_s is not None
                else np.zeros_like(f_th_si)
            )
            f_fa_sd_si = (
                syn_flux.flux_fast_std_n_m2_s.copy()
                if syn_flux.flux_fast_std_n_m2_s is not None
                else np.zeros_like(f_fa_si)
            )

        return TransportStepResult(
            pin_power_raw=np.ascontiguousarray(p_out, dtype=np.float64),
            pin_power_std=np.ascontiguousarray(std_out, dtype=np.float64),
            z_edges_m=self.z_edges_m.copy(),
            k_eff=float(k_eff),
            k_eff_std=float(k_std),
            quarter_symmetry=self.quarter_symmetry,
            score_used="surrogate",
            unit="W",
            flux_th_raw=np.ascontiguousarray(f_th_si, dtype=np.float64),
            flux_th_std=np.ascontiguousarray(f_th_sd_si, dtype=np.float64),
            flux_fast_raw=np.ascontiguousarray(f_fa_si, dtype=np.float64),
            flux_fast_std=np.ascontiguousarray(f_fa_sd_si, dtype=np.float64),
        )

    def finalize(self) -> None:
        return None


# ==============================================================================
# 4. ORCHESTRATION HELPERS AND VALIDATION INPUT EXPORT
# ==============================================================================

def _auto_detect_backend(nuclear_data: str | None, docker_image: str, openmc_exe: str) -> str:
    has_native = importlib.util.find_spec("openmc") is not None and shutil.which(openmc_exe) is not None
    if has_native:
        return "native"
    if shutil.which("docker") is not None:
        try:
            resolve_nuclear_data_path(nuclear_data)
            proc = subprocess.run(
                ["docker", "image", "inspect", docker_image],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if proc.returncode == 0:
                return "docker"
        except FileNotFoundError:
            pass
    return "surrogate"


def _build_fluid_for_vera_p6(run_dir: Path, p_out: float, t_inlet: float) -> tuple[FluidTable2D, str]:
    cache = run_dir / "fluid_iapws_vera_p6.npz"
    try:
        tbl = build_or_load_iapws_table(
            cache,
            p_min=13.0e6,
            p_max=17.5e6,
            n_p=30,
            h_min=1.10e6,
            h_max=2.70e6,
            n_h=166,
        )
        label = "iapws_npz"
    except ImportError:
        offline_npz = REPO_ROOT / "validation" / "psbt" / "data" / "iapws_psbt_full.npz"
        if offline_npz.is_file():
            tbl = FluidTable2D.load_npz(offline_npz)
            label = "iapws_offline_npz"
        else:
            from pysubchannel.core.properties import build_analytic_pwr_table

            tbl = build_analytic_pwr_table(constant_properties=False)
            label = "analytic"
    _ = enthalpy_from_pt(tbl, p_out, t_inlet)
    return tbl, label


def _quarter_pin_id_1based(qr: int, qc: int) -> int:
    return qr * N_QUARTER + qc + 1


def _write_postprocess_inputs(
    pp_dir: Path,
    *,
    code_name: str,
    keff: float,
    keff_std: float,
    particles: int,
    batches: int,
    inactive: int,
    omega: float,
    backend_eff: str,
    quarter_symmetry: bool,
    z_edges_active_m: NDArray[np.float64],
    grid_types: list[str | None],
    last_power_w: NDArray[np.float64],
    last_power_std_w: NDArray[np.float64] | None,
    t_out_ch_c_18: NDArray[np.float64],
    t_fuel_eff_17: NDArray[np.float64],
    t_fuel_avg_17: NDArray[np.float64],
    t_fuel_cl_17: NDArray[np.float64],
    t_cool_avg_z: NDArray[np.float64],
    history: list[dict[str, Any]],
    vera3a_radial_9x9: NDArray[np.float64] | None = None,
) -> dict[str, str]:
    """Writes the 6 standardized files compatible with `postprocess_vera_p6.py` and `validate_vera_p6.py`."""
    pp_dir.mkdir(parents=True, exist_ok=True)
    dz_cm = np.diff(z_edges_active_m) * 100.0
    z_centers_rel_cm = 0.5 * (z_edges_active_m[:-1] + z_edges_active_m[1:]) * 100.0 - Z_FUEL_BOT_CM
    active_h_cm = float(np.sum(dz_cm))

    # 1. neutronics_summary.json
    summary_path = pp_dir / "neutronics_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "code_name": code_name,
                "keff": float(keff),
                "keff_std": float(keff_std),
                "particles_per_gen": int(particles),
                "batches": int(batches),
                "inactive": int(inactive),
                "nuclear_data_library": "ENDF/B-VIII.0" if backend_eff in ("docker", "native") else "surrogate",
                "relaxation_factor": float(omega),
                "openmc_backend": backend_eff,
                "quarter_symmetry": bool(quarter_symmetry),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 2. radial_pin_power.csv (9×9 folded from 17×17, weighted mean = 1.0000)
    p_2d_17 = np.sum(last_power_w, axis=0)
    rad_q = fold_full_pin_field_to_quarter(p_2d_17)
    if last_power_std_w is not None:
        s_2d_17 = np.sqrt(np.sum(last_power_std_w**2, axis=0))
        std_q = fold_full_pin_field_to_quarter(s_2d_17) / 2.0
    else:
        std_q = np.zeros_like(rad_q)
    for qr, qc in NON_FUEL_QUARTER_9:
        rad_q[qr, qc] = np.nan
        std_q[qr, qc] = np.nan
    w_mean = weighted_pin_mean_9x9(rad_q)
    rad_q_norm = rad_q / max(w_mean, 1.0e-30)
    std_q_norm = std_q / max(w_mean, 1.0e-30)

    rad_csv = pp_dir / "radial_pin_power.csv"
    with rad_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "col", "pin_id_9x9", "pin_power", "pin_power_std"])
        for qr in range(N_QUARTER):
            for qc in range(N_QUARTER):
                pid = _quarter_pin_id_1based(qr, qc)
                if np.isnan(rad_q_norm[qr, qc]):
                    w.writerow([qr, qc, pid, "", ""])
                else:
                    w.writerow([qr, qc, pid, f"{rad_q_norm[qr, qc]:.5f}", f"{std_q_norm[qr, qc]:.5f}"])

    # 3. axial_pin_power.csv (49 levels: mean, Pin 50 -> (5,4), Pin 81 -> (8,8))
    p_q_3d = fold_full_pin_field_to_quarter(last_power_w)
    p_ax_raw = np.sum(last_power_w, axis=(1, 2)) / dz_cm
    p_ax_avg = p_ax_raw / (float(np.sum(p_ax_raw * dz_cm)) / active_h_cm)
    p50_raw = p_q_3d[:, 5, 4] / dz_cm
    p50_norm = p50_raw / (float(np.sum(p50_raw * dz_cm)) / active_h_cm)
    p81_raw = p_q_3d[:, 8, 8] / dz_cm
    p81_norm = p81_raw / (float(np.sum(p81_raw * dz_cm)) / active_h_cm)

    ax_p_csv = pp_dir / "axial_pin_power.csv"
    with ax_p_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["level", "z_cm", "is_spacer_grid", "p_avg", "p_pin50", "p_pin81"])
        for k in range(N_AXIAL):
            w.writerow(
                [
                    k + 1,
                    f"{z_centers_rel_cm[k]:.4f}",
                    1 if grid_types[k] is not None else 0,
                    f"{p_ax_avg[k]:.5f}",
                    f"{p50_norm[k]:.5f}",
                    f"{p81_norm[k]:.5f}",
                ]
            )

    # 4. coolant_outlet_temp.csv (9×9 folded from 18×18 in °C)
    tout_q_c = fold_full_subchannel_to_quarter(t_out_ch_c_18)
    tout_csv = pp_dir / "coolant_outlet_temp.csv"
    with tout_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "col", "channel_id_9x9", "T_out_C"])
        for qr in range(N_QUARTER):
            for qc in range(N_QUARTER):
                w.writerow([qr, qc, _quarter_pin_id_1based(qr, qc), f"{tout_q_c[qr, qc]:.3f}"])

    # 5. axial_fuel_temp.csv (Pins 11 -> (1,1), 41 -> (4,4), 71 -> (7,7))
    tf_eff_q = fold_full_pin_field_to_quarter(t_fuel_eff_17)
    tf_avg_q = fold_full_pin_field_to_quarter(t_fuel_avg_17)
    tf_cl_q = fold_full_pin_field_to_quarter(t_fuel_cl_17)
    ax_tf_csv = pp_dir / "axial_fuel_temp.csv"
    with ax_tf_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "level",
                "z_cm",
                "T_pin11_K",
                "T_pin41_K",
                "T_pin71_K",
                "T_pin11_avg_K",
                "T_pin41_avg_K",
                "T_pin71_avg_K",
                "T_pin11_cl_K",
                "T_pin41_cl_K",
                "T_pin71_cl_K",
                "T_cool_avg_K",
            ]
        )
        for k in range(N_AXIAL):
            w.writerow(
                [
                    k + 1,
                    f"{z_centers_rel_cm[k]:.4f}",
                    f"{tf_eff_q[k, 1, 1]:.2f}",
                    f"{tf_eff_q[k, 4, 4]:.2f}",
                    f"{tf_eff_q[k, 7, 7]:.2f}",
                    f"{tf_avg_q[k, 1, 1]:.2f}",
                    f"{tf_avg_q[k, 4, 4]:.2f}",
                    f"{tf_avg_q[k, 7, 7]:.2f}",
                    f"{tf_cl_q[k, 1, 1]:.2f}",
                    f"{tf_cl_q[k, 4, 4]:.2f}",
                    f"{tf_cl_q[k, 7, 7]:.2f}",
                    f"{t_cool_avg_z[k]:.2f}",
                ]
            )

    # 6. picard_convergence.csv
    conv_csv = pp_dir / "picard_convergence.csv"
    extra_cols = [
        "t_fuel_cl_max_k",
        "t_fuel_eff_max_k",
        "t_clad_max_k",
        "t_out_mixed_k",
        "t_out_max_k",
        "void_out_avg",
        "void_max",
        "delta_p_core_pa",
        "min_dnbr",
        "f_q",
        "power_rms_rel",
        "power_rms_raw_rel",
        "power_max_rel",
        "power_l2_rel",
    ]
    with conv_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "iteration",
                "keff",
                "keff_std",
                "delta_keff_pcm",
                "rms_S",
                "rms_U",
                "rms_Tf_C",
                "rms_Tc_C",
                *extra_cols,
            ]
        )
        for row in history:
            w.writerow(
                [
                    row["iteration"],
                    f"{row['k_eff']:.6f}",
                    f"{row['k_eff_std']:.6e}",
                    "" if row["delta_keff_pcm"] is None else f"{row['delta_keff_pcm']:.3f}",
                    "" if row["rms_s"] is None else f"{row['rms_s']:.6e}",
                    "" if row["rms_u"] is None else f"{row['rms_u']:.6e}",
                    "" if row["rms_t_fuel_k"] is None else f"{row['rms_t_fuel_k']:.4f}",
                    "" if row["rms_t_cool_k"] is None else f"{row['rms_t_cool_k']:.5f}",
                    *[
                        "" if row.get(col) is None else f"{float(row[col]):.8g}"
                        for col in extra_cols
                    ],
                ]
            )

    out_map = {
        "neutronics_summary_json": str(summary_path),
        "radial_pin_power_csv": str(rad_csv),
        "axial_pin_power_csv": str(ax_p_csv),
        "coolant_outlet_temp_csv": str(tout_csv),
        "axial_fuel_temp_csv": str(ax_tf_csv),
        "picard_convergence_csv": str(conv_csv),
    }

    if vera3a_radial_9x9 is not None:
        v3a_csv = pp_dir / "vera3a_radial_pin_power.csv"
        with v3a_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["row", "col", "pin_id_9x9", "pin_power"])
            for qr in range(N_QUARTER):
                for qc in range(N_QUARTER):
                    val = vera3a_radial_9x9[qr, qc]
                    w.writerow([qr, qc, _quarter_pin_id_1based(qr, qc), "" if np.isnan(val) else f"{val:.5f}"])
        out_map["vera3a_radial_pin_power_csv"] = str(v3a_csv)

    return out_map


# ==============================================================================
# 5. MAIN ORCHESTRATOR (ISOTHERMAL VERA 3A & COUPLED HFP VERA 6)
# ==============================================================================

def _write_history_csv_incremental_2b(history: list[dict[str, Any]], targets: tuple[Path, ...]) -> None:
    if not history:
        return
    fieldnames = list(history[0].keys())
    for h_target in targets:
        h_target.parent.mkdir(parents=True, exist_ok=True)
        with h_target.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(history)


def _write_picard_csv_incremental(history: list[dict[str, Any]], picard_csv: Path) -> None:
    if not history:
        return
    extra_cols = [
        "t_fuel_cl_max_k",
        "t_fuel_eff_max_k",
        "t_clad_max_k",
        "t_out_mixed_k",
        "t_out_max_k",
        "void_out_avg",
        "void_max",
        "delta_p_core_pa",
        "min_dnbr",
        "f_q",
        "power_rms_rel",
        "power_rms_raw_rel",
        "power_max_rel",
        "power_l2_rel",
    ]
    picard_csv.parent.mkdir(parents=True, exist_ok=True)
    with picard_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "iteration",
                "keff",
                "keff_std",
                "delta_keff_pcm",
                "rms_S",
                "rms_U",
                "rms_Tf_C",
                "rms_Tc_C",
                *extra_cols,
            ]
        )
        for row in history:
            w.writerow(
                [
                    row["iteration"],
                    f"{row['k_eff']:.6f}",
                    f"{row['k_eff_std']:.6e}",
                    "" if row["delta_keff_pcm"] is None else f"{row['delta_keff_pcm']:.3f}",
                    "" if row["rms_s"] is None else f"{row['rms_s']:.6e}",
                    "" if row["rms_u"] is None else f"{row['rms_u']:.6e}",
                    "" if row["rms_t_fuel_k"] is None else f"{row['rms_t_fuel_k']:.4f}",
                    "" if row["rms_t_cool_k"] is None else f"{row['rms_t_cool_k']:.5f}",
                    *[
                        "" if row.get(col) is None else f"{float(row[col]):.8g}"
                        for col in extra_cols
                    ],
                ]
            )


def _create_driver(
    backend_eff: str,
    *,
    openmc_dir: Path,
    nuclear_data: str | None,
    docker_image: str,
    openmc_exe: str,
    quarter_symmetry: bool,
    unique_active_materials: bool,
    particles: int,
    batches: int,
    inactive: int,
    score: str,
    threads: int | None,
    keep_statepoints: bool,
    mode: str,
    total_power_w: float,
    mc_noise_rel: float,
    logger: TeeConsoleLogger | None = None,
) -> VeraP6TransportDriver:
    if backend_eff == "docker":
        xs_path = resolve_nuclear_data_path(nuclear_data)
        return DockerOpenMCVeraP6Driver(
            openmc_dir,
            xs_path,
            docker_image=docker_image,
            quarter_symmetry=quarter_symmetry,
            unique_active_materials=unique_active_materials,
            particles=particles,
            batches=batches,
            inactive=inactive,
            score=score,
            threads=threads,
            keep_statepoints=keep_statepoints,
            logger=logger,
        )
    if backend_eff == "native":
        xs_path = resolve_nuclear_data_path(nuclear_data)
        return NativeOpenMCVeraP6Driver(
            openmc_dir,
            xs_path,
            executable=openmc_exe,
            quarter_symmetry=quarter_symmetry,
            unique_active_materials=unique_active_materials,
            particles=particles,
            batches=batches,
            inactive=inactive,
            score=score,
            threads=threads,
            keep_statepoints=keep_statepoints,
            logger=logger,
        )
    if backend_eff == "surrogate":
        return SurrogateVeraP6Driver(
            quarter_symmetry=quarter_symmetry,
            mode=mode,
            total_power_w=total_power_w,
            mc_noise_rel=mc_noise_rel,
            k_eff_noise_pcm=mc_noise_rel * 1000.0,
        )
    raise ValueError(f"Invalid openmc_backend: '{backend_eff}'.")


def run_coupled_test_case_2b_vera_p6(
    *,
    input_yaml: str | Path | None = None,
    run_dir: str | Path = "./test_case_2b_coupled_run",
    mode: str = "coupled",
    quarter_symmetry: bool = True,
    openmc_backend: str = "auto",
    nuclear_data: str | None = None,
    docker_image: str = "openmc/openmc:latest",
    openmc_exe: str = "openmc",
    threads: int | None = None,
    batches: int = 500,
    inactive: int = 200,
    particles: int = 2_000_000,
    max_iterations: int = 12,
    omega: float = 0.5,
    relax_scheme: str = "picard",
    doppler_formula: str = "arnold_dannels",
    bypass_fraction: float = 0.0,
    score: str = "kappa-fission",
    mc_noise_rel: float = 0.0,
    export_vtk: bool = True,
    export_fuel_rods_vtk: bool = True,
    keep_statepoints: bool = False,
    tol_keff_pcm: float = 5.0,
    tol_rms_s: float = 1.0e-3,
    tol_rms_t_fuel_k: float = 0.5,
    tol_rms_t_cool_k: float = 0.1,
    tol_rms_rho_kg_m3: float = 0.5,
    plateau_window: int = 3,
    plateau_max_rms_s: float = 0.015,
    plateau_max_rms_tf_k: float = 3.0,
    plateau_max_rms_tc_k: float = 0.05,
    verbose: bool = True,
) -> dict[str, Any]:
    """Runs the VERA Problem 6 (coupled) or VERA Problem 3A (isothermal) benchmark."""
    run_mode = mode.strip().lower()
    if run_mode not in ("coupled", "vera3a"):
        raise ValueError(f"Invalid mode: '{mode}'. Use 'coupled' or 'vera3a'.")
    if not (0.0 <= bypass_fraction < 0.5):
        raise ValueError(f"bypass_fraction must be in [0.0, 0.5), got {bypass_fraction}.")

    t0 = time.perf_counter()
    yaml_path = (
        Path(input_yaml).resolve()
        if input_yaml is not None
        else (Path(__file__).resolve().parent / "test_case_2b_vera_p6_openmc.yaml")
    )
    out_dir = Path(run_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    openmc_dir = out_dir / "openmc"

    backend_eff = (
        _auto_detect_backend(nuclear_data, docker_image, openmc_exe)
        if openmc_backend == "auto"
        else openmc_backend.strip().lower()
    )

    # ------------------------- VERA 3A MODE (ISOTHERMAL) -------------------------
    if run_mode == "vera3a":
        driver = _create_driver(
            backend_eff,
            openmc_dir=openmc_dir,
            nuclear_data=nuclear_data,
            docker_image=docker_image,
            openmc_exe=openmc_exe,
            quarter_symmetry=quarter_symmetry,
            unique_active_materials=False,
            particles=particles,
            batches=batches,
            inactive=inactive,
            score=score,
            threads=threads,
            keep_statepoints=keep_statepoints,
            mode="vera3a",
            total_power_w=RATED_POWER_W,
            mc_noise_rel=mc_noise_rel,
        )
        driver.initialize()
        try:
            tr = driver.run_transport(1)
        finally:
            driver.finalize()

        raw = np.maximum(np.asarray(tr.pin_power_raw, dtype=np.float64), 0.0)
        if tr.quarter_symmetry:
            p_full = unfold_quarter_pin_power_to_full(raw, half_pin_boundary=True)
        else:
            p_full = raw.copy()
        for r, c in GT_POSITIONS_17 | {IT_POSITION_17}:
            ry = (N_PINS - 1) - r
            p_full[:, ry, c] = 0.0
        p_full *= RATED_POWER_W / max(float(np.sum(p_full)), 1.0e-30)
        rad_q = fold_full_pin_field_to_quarter(np.sum(p_full, axis=0))
        for qr, qc in NON_FUEL_QUARTER_9:
            rad_q[qr, qc] = np.nan
        rad_q /= max(weighted_pin_mean_9x9(rad_q), 1.0e-30)

        ds = _load_vera_reference_dataset()
        ref_v3a = _json_matrix_to_ndarray(ds["radial_pin_power_vera3a_isothermal_9x9"]["VERA_KENO_V"])
        rel_err = 100.0 * (rad_q - ref_v3a) / ref_v3a
        min_e = float(np.nanmin(rel_err))
        max_e = float(np.nanmax(rel_err))
        rms_e = float(np.sqrt(np.nanmean(rel_err**2)))

        v3a_csv = out_dir / "vera3a_radial_pin_power.csv"
        with v3a_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["row", "col", "pin_id_9x9", "pin_power", "ref_VERA_KENO_V", "rel_diff_pct"])
            for qr in range(N_QUARTER):
                for qc in range(N_QUARTER):
                    if np.isnan(rad_q[qr, qc]):
                        w.writerow([qr, qc, _quarter_pin_id_1based(qr, qc), "", "", ""])
                    else:
                        w.writerow(
                            [
                                qr,
                                qc,
                                _quarter_pin_id_1based(qr, qc),
                                f"{rad_q[qr, qc]:.5f}",
                                f"{ref_v3a[qr, qc]:.5f}",
                                f"{rel_err[qr, qc]:+.3f}",
                            ]
                        )

        v3a_summary = {
            "benchmark": "VERA Problem 3A (Isothermal 565 K Single 17x17 PWR Assembly)",
            "mode": "vera3a",
            "openmc_backend": backend_eff,
            "quarter_symmetry": bool(quarter_symmetry),
            "k_eff": float(tr.k_eff),
            "k_eff_std": float(tr.k_eff_std),
            "radial_rel_diff_min_pct": round(min_e, 4),
            "radial_rel_diff_max_pct": round(max_e, 4),
            "radial_rel_diff_rms_pct": round(rms_e, 4),
            "wall_time_s": float(time.perf_counter() - t0),
            "artifacts": {"vera3a_radial_pin_power_csv": str(v3a_csv)},
        }
        v3a_json = out_dir / "vera3a_summary.json"
        v3a_json.write_text(json.dumps(v3a_summary, indent=2), encoding="utf-8")
        if verbose:
            print(
                f"[VERA 3A] backend={backend_eff} | k_eff={tr.k_eff:.5f} +/- {tr.k_eff_std*1e5:.1f} pcm "
                f"| dev=[{min_e:+.2f}%, {max_e:+.2f}%] (RMS={rms_e:.2f}%)"
            )
        return v3a_summary

    # ------------------------- VERA 6 MODE (COUPLED HFP) -------------------------
    sim = SimulationInput.from_file(yaml_path)
    p_out = float(sim.operating.pressure_out)
    t_inlet = float(sim.operating.t_inlet)
    fluid, actual_fluid = _build_fluid_for_vera_p6(out_dir, p_out, t_inlet)
    built = build_simulation(sim, fluid_table=fluid, fluid_source_label=actual_fluid)
    session = built.session

    n_z = int(session.geom.n_z)
    n_pins = int(session.n_rods_side or N_PINS)
    if n_z != N_AXIAL or session.geom.n_ch != (N_PINS + 1) ** 2:
        raise RuntimeError(
            f"Unexpected PySubchannel mesh for VERA P6: n_z={n_z} (expected {N_AXIAL}), "
            f"n_ch={session.geom.n_ch} (expected {(N_PINS + 1) ** 2})."
        )

    p_target_w = float(sim.operating.total_power or RATED_POWER_W)
    base_m_dot = float(sim.operating.total_mass_flow or MASS_FLOW_RATE_KGS)
    active_m_dot = base_m_dot * (1.0 - float(bypass_fraction))
    if bypass_fraction > 0.0:
        h_in = enthalpy_from_pt(fluid, p_out, t_inlet)
        m_in = active_m_dot * (session.geom.area / float(np.sum(session.geom.area)))
        session.set_inlet_bc(m_in, np.full(session.geom.n_ch, h_in, dtype=np.float64), p_out)

    z_edges_abs_m, grid_types = build_vera_49_axial_edges_m()
    z_mid_abs_m = 0.5 * (z_edges_abs_m[:-1] + z_edges_abs_m[1:])
    gt_mask_17 = np.asarray(session.guide_tube_mask, dtype=np.bool_)
    active_mask_17 = ~gt_mask_17
    active_mask_3d = np.broadcast_to(active_mask_17[None, :, :], (N_AXIAL, N_PINS, N_PINS))

    res_dir = out_dir / "test_case_2b_RES"
    res_dir.mkdir(parents=True, exist_ok=True)
    pp_dir = out_dir / "postprocess_inputs"
    pp_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "coupling_run.log"
    hist_csv = out_dir / "coupling_history.csv"
    res_hist_csv = res_dir / "coupling_history.csv"
    picard_csv = pp_dir / "picard_convergence.csv"
    evo_png = out_dir / "coupling_global_evolution.png"
    res_evo_png = res_dir / "coupling_global_evolution.png"
    r_fuel_m = float(built.fuel_spec.r_fuel) if built.fuel_spec is not None else R_FUEL_CM * 1.0e-2

    # Initial power profile for explicit comparison at Iter 1
    if built.q_rod_base is not None:
        p_init_w: NDArray[np.float64] = np.ascontiguousarray(
            np.asarray(built.q_rod_base, dtype=np.float64) * session.geom.dz[:, None, None],
            dtype=np.float64,
        )
    else:
        n_act = max(int(np.sum(active_mask_3d)), 1)
        p_init_w = np.where(active_mask_3d, p_target_w / float(n_act), 0.0)

    logger = TeeConsoleLogger(log_path, enabled=verbose)
    logger.__enter__()

    driver = _create_driver(
        backend_eff,
        openmc_dir=openmc_dir,
        nuclear_data=nuclear_data,
        docker_image=docker_image,
        openmc_exe=openmc_exe,
        quarter_symmetry=quarter_symmetry,
        unique_active_materials=True,
        particles=particles,
        batches=batches,
        inactive=inactive,
        score=score,
        threads=threads,
        keep_statepoints=keep_statepoints,
        mode="coupled",
        total_power_w=p_target_w,
        mc_noise_rel=mc_noise_rel,
        logger=logger,
    )

    rel_cfg = RelaxationConfig(scheme=relax_scheme, omega=omega, omega_min=0.05, omega_max=1.0)
    r_power = FieldRelaxer(rel_cfg)
    r_tf = FieldRelaxer(rel_cfg)
    r_tc = FieldRelaxer(rel_cfg)
    r_rho = FieldRelaxer(rel_cfg)

    history: list[dict[str, Any]] = []
    rms_s_hist: list[float] = []
    rms_tf_hist: list[float] = []
    rms_tc_hist: list[float] = []

    p_prev_w: NDArray[np.float64] | None = None
    tf_prev: NDArray[np.float64] | None = None
    tc_prev: NDArray[np.float64] | None = None
    rho_prev: NDArray[np.float64] | None = None
    keff_prev: float | None = None
    t_top_prev: float | None = None
    rho_top_prev: float | None = None

    last_fb: PinCellFeedback | None = None
    last_power_w: NDArray[np.float64] | None = None
    last_power_std_w: NDArray[np.float64] | None = None
    last_flux_2g: FuelFlux2GResult | None = None
    last_keff = 0.0
    last_keff_std = 0.0
    last_th_metrics: dict[str, float] = {}
    last_conv: HierarchicalConvergenceReport | None = None
    converged = False
    consecutive_tier12 = 0

    sym_lbl = "1/4 (9x9)" if quarter_symmetry else "Full (17x17)"
    logger.print(
        format_openmc_style_banner(
            title="Test Case 2B — Coupled OpenMC <-> PySubchannel (VERA Problem 6, 17x17 HFP)",
            mode=f"coupled ({backend_eff})",
            case_name=sim.case.name,
            metadata={
                "OpenMC Backend": backend_eff,
                "MC Symmetry": sym_lbl,
                "Fluid Source": actual_fluid,
                "Bypass Fraction": f"{bypass_fraction * 100:.1f}%",
                "Total Power": f"{p_target_w * 1e-6:.4f} MW",
                "Active Flow": f"{active_m_dot:.4f} kg/s",
                "Relaxation": f"{relax_scheme} (omega={omega:.2f})",
                "TH Mesh": f"{session.geom.n_ch} subchannels x {n_z} axial levels",
                "Inlet / Outlet": f"T_in={t_inlet:.1f} K | P_out={p_out * 1e-6:.2f} MPa",
                "Unified Log": str(log_path),
            },
        )
    )

    inner_printer = CLIProgressPrinter(mode="coupled_inner", logger=logger)
    driver.initialize()
    try:
        for it in range(1, max_iterations + 1):
            logger.print("")
            logger.print(format_phase_header(f"OPENMC TRANSPORT - ITER {it}/{max_iterations}"))
            tr = driver.run_transport(it)
            raw = np.maximum(np.asarray(tr.pin_power_raw, dtype=np.float64), 0.0)
            raw_std = np.maximum(np.asarray(tr.pin_power_std, dtype=np.float64), 0.0) if tr.pin_power_std is not None else None

            if tr.quarter_symmetry:
                p_full_raw = unfold_quarter_pin_power_to_full(raw, half_pin_boundary=True)
                p_full_std_raw = (
                    _unfold_std_quarter_to_full(raw_std, half_pin_boundary=True)
                    if raw_std is not None
                    else None
                )
            else:
                p_full_raw = raw.copy()
                p_full_std_raw = raw_std.copy() if raw_std is not None else None

            # Ensure zero power in the 25 guide tubes/IT when score includes gamma deposition
            renorm_gt = tr.score_used != "kappa-fission"
            p_full_raw[:, gt_mask_17] = 0.0
            if p_full_std_raw is not None:
                p_full_std_raw[:, gt_mask_17] = 0.0

            raw_sum = float(np.sum(p_full_raw))
            if raw_sum <= 0.0:
                raise RuntimeError("Total OpenMC tally power is zero or negative.")
            scale = p_target_w / raw_sum
            p_raw_w = p_full_raw * scale
            p_raw_std_w = (p_full_std_raw * scale) if p_full_std_raw is not None else None

            if p_prev_w is None:
                p_eff_w = p_raw_w.copy()
                omega_used = 1.0
                p_ref_cmp = p_init_w
                is_init_cmp = True
            else:
                p_eff_w, omega_used, _ = r_power.update(p_prev_w, p_raw_w)
                p_eff_w[:, gt_mask_17] = 0.0
                p_eff_w *= p_target_w / max(float(np.sum(p_eff_w)), 1.0e-30)
                p_ref_cmp = p_prev_w
                is_init_cmp = False

            logger.print(format_phase_header(f"PYSUBCHANNEL THERMAL-HYDRAULICS - ITER {it}/{max_iterations}"))
            pm = compute_power_change_metrics(
                p_eff_w,
                p_ref_cmp,
                p_raw_w=p_raw_w if not is_init_cmp else None,
                active_mask=active_mask_3d,
                z_centers_m=z_mid_abs_m,
                omega_used=omega_used,
                is_initial_comparison=is_init_cmp,
            )
            logger.print(format_power_update_block(pm))

            _, map_err = map_pin_power_w_to_session(
                session,
                p_eff_w,
                z_edges_openmc_m=tr.z_edges_m,
                conservation_tol=1.0e-12,
                renormalize_active_pins=renorm_gt,
            )
            last_th_metrics = dict(session.solve_monitored(dt=None, progress_callback=inner_printer))
            mass_err = float(last_th_metrics.get("mass_balance_error", 0.0))
            energy_err = float(last_th_metrics.get("energy_balance_error", 0.0))
            g_kpis = extract_global_th_kpis(session, doppler_formula=doppler_formula)
            logger.print(
                format_th_loop_summary(
                    g_kpis,
                    th_metrics=last_th_metrics,
                    iteration=it,
                    max_iterations=max_iterations,
                )
            )

            fb = extract_pin_cell_feedback(session, doppler_formula=doppler_formula)
            if tr.flux_th_raw is not None and tr.flux_fast_raw is not None:
                if tr.unit.strip().lower() == "w":
                    # Surrogate mode already provides SI flux in the UO2 pellet
                    f_th_full = (
                        unfold_quarter_pin_power_to_full(tr.flux_th_raw, half_pin_boundary=False)
                        if tr.quarter_symmetry
                        else tr.flux_th_raw.copy()
                    )
                    f_fa_full = (
                        unfold_quarter_pin_power_to_full(tr.flux_fast_raw, half_pin_boundary=False)
                        if tr.quarter_symmetry
                        else tr.flux_fast_raw.copy()
                    )
                    f_th_sd_full = (
                        (
                            unfold_quarter_pin_power_to_full(tr.flux_th_std, half_pin_boundary=False)
                            if tr.quarter_symmetry
                            else tr.flux_th_std.copy()
                        )
                        if tr.flux_th_std is not None
                        else None
                    )
                    f_fa_sd_full = (
                        (
                            unfold_quarter_pin_power_to_full(tr.flux_fast_std, half_pin_boundary=False)
                            if tr.quarter_symmetry
                            else tr.flux_fast_std.copy()
                        )
                        if tr.flux_fast_std is not None
                        else None
                    )
                    f_th_full[:, gt_mask_17] = 0.0
                    f_fa_full[:, gt_mask_17] = 0.0
                    if f_th_sd_full is not None:
                        f_th_sd_full[:, gt_mask_17] = 0.0
                    if f_fa_sd_full is not None:
                        f_fa_sd_full[:, gt_mask_17] = 0.0
                    last_flux_2g = FuelFlux2GResult(
                        flux_thermal_n_m2_s=np.ascontiguousarray(f_th_full, dtype=np.float64),
                        flux_fast_n_m2_s=np.ascontiguousarray(f_fa_full, dtype=np.float64),
                        flux_total_n_m2_s=np.ascontiguousarray(f_th_full + f_fa_full, dtype=np.float64),
                        fast_to_thermal_ratio=np.ascontiguousarray(
                            np.where(f_th_full > 1.0e-30, f_fa_full / np.maximum(f_th_full, 1.0e-30), 0.0),
                            dtype=np.float64,
                        ),
                        flux_thermal_std_n_m2_s=f_th_sd_full,
                        flux_fast_std_n_m2_s=f_fa_sd_full,
                        source_rate_n_s=float(p_target_w / (200.0e6 * 1.602176634e-19)),
                    )
                else:
                    # OpenMC real: cm/src + eV/src -> SI n/(m^2*s)
                    raw_for_src = raw.copy()
                    if tr.quarter_symmetry:
                        for qr, qc in NON_FUEL_QUARTER_9:
                            raw_for_src[:, qr, qc] = 0.0
                    else:
                        raw_for_src[:, gt_mask_17] = 0.0
                    last_flux_2g = normalize_fuel_pellet_flux_2g(
                        tr.flux_th_raw,
                        tr.flux_fast_raw,
                        raw_for_src,
                        total_power_w=p_target_w,
                        r_fuel_m=r_fuel_m,
                        dz_m=session.geom.dz,
                        quarter_symmetry=tr.quarter_symmetry,
                        flux_th_std_cm_src=tr.flux_th_std,
                        flux_fast_std_cm_src=tr.flux_fast_std,
                        guide_tube_mask_full=gt_mask_17,
                    )
            else:
                last_flux_2g = synthesize_surrogate_fuel_flux_2g(
                    p_eff_w,
                    fb.rho_cool_kg_m3,
                    r_fuel_m=r_fuel_m,
                    dz_m=session.geom.dz,
                    guide_tube_mask=gt_mask_17,
                )
            if tf_prev is None or tc_prev is None or rho_prev is None:
                tf_eff = fb.t_fuel_eff_k.copy()
                tc_eff = fb.t_cool_k.copy()
                rho_eff = fb.rho_cool_kg_m3.copy()
                t_top_eff = fb.t_cool_outlet_k
                rho_top_eff = fb.rho_cool_outlet_kg_m3
            else:
                tf_eff, _, _ = r_tf.update(tf_prev, fb.t_fuel_eff_k)
                tc_eff, _, _ = r_tc.update(tc_prev, fb.t_cool_k)
                rho_eff, _, _ = r_rho.update(rho_prev, fb.rho_cool_kg_m3)
                assert t_top_prev is not None and rho_top_prev is not None
                t_top_eff = (1.0 - omega_used) * t_top_prev + omega_used * fb.t_cool_outlet_k
                rho_top_eff = (1.0 - omega_used) * rho_top_prev + omega_used * fb.rho_cool_outlet_kg_m3

            if (
                p_prev_w is not None
                and tf_prev is not None
                and tc_prev is not None
                and rho_prev is not None
                and keff_prev is not None
            ):
                prelim = evaluate_hierarchical_convergence(
                    p_curr_w=p_eff_w,
                    p_prev_w=p_prev_w,
                    p_std_w=p_raw_std_w,
                    t_fuel_curr=tf_eff,
                    t_fuel_prev=tf_prev,
                    t_cool_curr=tc_eff,
                    t_cool_prev=tc_prev,
                    rho_curr=rho_eff,
                    rho_prev=rho_prev,
                    k_eff_curr=tr.k_eff,
                    k_eff_prev=keff_prev,
                    k_eff_std=tr.k_eff_std,
                    tol_keff_pcm=tol_keff_pcm,
                    tol_rms_s=tol_rms_s,
                    tol_rms_t_fuel_k=tol_rms_t_fuel_k,
                    tol_rms_t_cool_k=tol_rms_t_cool_k,
                    tol_rms_rho_kg_m3=tol_rms_rho_kg_m3,
                    use_mc_noise_floor=True,
                    active_mask=active_mask_3d,
                )
                rms_s_hist.append(prelim.rms_s)
                rms_tf_hist.append(prelim.rms_t_fuel_k)
                rms_tc_hist.append(prelim.rms_t_cool_k)
                plat_ok = detect_convergence_plateau(
                    rms_s_hist,
                    rms_tf_hist,
                    rms_tc_hist,
                    window=plateau_window,
                    max_rms_s=plateau_max_rms_s,
                    max_rms_tf_k=plateau_max_rms_tf_k,
                    max_rms_tc_k=plateau_max_rms_tc_k,
                )
                conv = evaluate_hierarchical_convergence(
                    p_curr_w=p_eff_w,
                    p_prev_w=p_prev_w,
                    p_std_w=p_raw_std_w,
                    t_fuel_curr=tf_eff,
                    t_fuel_prev=tf_prev,
                    t_cool_curr=tc_eff,
                    t_cool_prev=tc_prev,
                    rho_curr=rho_eff,
                    rho_prev=rho_prev,
                    k_eff_curr=tr.k_eff,
                    k_eff_prev=keff_prev,
                    k_eff_std=tr.k_eff_std,
                    tol_keff_pcm=tol_keff_pcm,
                    tol_rms_s=tol_rms_s,
                    tol_rms_t_fuel_k=tol_rms_t_fuel_k,
                    tol_rms_t_cool_k=tol_rms_t_cool_k,
                    tol_rms_rho_kg_m3=tol_rms_rho_kg_m3,
                    use_mc_noise_floor=True,
                    active_mask=active_mask_3d,
                    plateau_ok=plat_ok,
                )
            else:
                p_active = p_eff_w[active_mask_3d]
                p_avg_act = max(float(np.mean(p_active)), 1.0e-30)
                rms_u_0 = (
                    float(np.sqrt(np.mean((p_raw_std_w[active_mask_3d] / p_avg_act) ** 2)))
                    if p_raw_std_w is not None
                    else None
                )
                conv = HierarchicalConvergenceReport(
                    delta_keff_pcm=math.inf,
                    rms_s=math.inf,
                    rms_u=rms_u_0,
                    rms_t_fuel_k=math.inf,
                    rms_t_cool_k=math.inf,
                    rms_rho_kg_m3=math.inf,
                    tier1_ok=False,
                    tier2_ok=False,
                    tier3_noise_floor_ok=False,
                    converged=False,
                    plateau_ok=False,
                )

            if conv.tier1_ok and conv.tier2_ok:
                consecutive_tier12 += 1
            else:
                consecutive_tier12 = 0

            row = {
                "iteration": it,
                "k_eff": float(tr.k_eff),
                "k_eff_std": float(tr.k_eff_std),
                "delta_keff_pcm": float(conv.delta_keff_pcm) if math.isfinite(conv.delta_keff_pcm) else None,
                "rms_s": float(conv.rms_s) if math.isfinite(conv.rms_s) else None,
                "rms_u": float(conv.rms_u) if (conv.rms_u is not None and math.isfinite(conv.rms_u)) else None,
                "rms_t_fuel_k": float(conv.rms_t_fuel_k) if math.isfinite(conv.rms_t_fuel_k) else None,
                "rms_t_cool_k": float(conv.rms_t_cool_k) if math.isfinite(conv.rms_t_cool_k) else None,
                "rms_rho_kg_m3": float(conv.rms_rho_kg_m3) if math.isfinite(conv.rms_rho_kg_m3) else None,
                "omega": float(omega_used),
                "map_conservation_err": float(map_err),
                "mass_balance_error": mass_err,
                "energy_balance_error": energy_err,
                "tier1_ok": conv.tier1_ok,
                "tier2_ok": conv.tier2_ok,
                "tier3_noise_floor_ok": conv.tier3_noise_floor_ok,
                "plateau_ok": conv.plateau_ok,
                "converged": conv.converged,
                "score_used": tr.score_used,
                "t_fuel_cl_max_k": g_kpis.get("t_fuel_cl_max_k"),
                "t_fuel_eff_max_k": g_kpis.get("t_fuel_eff_max_k"),
                "t_clad_max_k": g_kpis.get("t_clad_max_k"),
                "t_out_mixed_k": g_kpis.get("t_out_mixed_k"),
                "t_out_max_k": g_kpis.get("t_out_max_k"),
                "void_out_avg": g_kpis.get("void_out_avg"),
                "void_max": g_kpis.get("void_max"),
                "delta_p_core_pa": g_kpis.get("delta_p_core_pa"),
                "min_dnbr": g_kpis.get("min_dnbr"),
                "f_q": pm.fq_curr,
                "power_rms_rel": pm.rms_rel,
                "power_rms_raw_rel": pm.rms_raw_rel,
                "power_max_rel": pm.max_rel,
                "power_l2_rel": pm.l2_rel,
            }
            history.append(row)
            # Incremental persistence of history and global evolution plot at every loop
            _write_history_csv_incremental_2b(history, (hist_csv, res_hist_csv))
            _write_picard_csv_incremental(history, picard_csv)
            plotted = plot_coupling_global_evolution(
                history,
                evo_png,
                title="Test Case 2B (VERA P6, 17x17 HFP) Global Evolution",
                code_name=f"OpenMC/PySubchannel ({backend_eff})",
            )
            if plotted is not None and plotted.is_file():
                shutil.copy2(plotted, res_evo_png)

            dk_s = f"{conv.delta_keff_pcm:8.2f}" if math.isfinite(conv.delta_keff_pcm) else "     ---"
            rs_s = f"{conv.rms_s:10.3e}" if math.isfinite(conv.rms_s) else "       ---"
            ru_s = f"{conv.rms_u:10.3e}" if (conv.rms_u is not None and math.isfinite(conv.rms_u)) else "       ---"
            tf_s = f"{conv.rms_t_fuel_k:9.3f}" if math.isfinite(conv.rms_t_fuel_k) else "      ---"
            tc_s = f"{conv.rms_t_cool_k:9.4f}" if math.isfinite(conv.rms_t_cool_k) else "      ---"
            pl_s = "YES" if conv.plateau_ok else "no"
            logger.print(
                f"  [COUPLING] iter={it:2d} | k_eff={tr.k_eff:.5f} +/- {tr.k_eff_std * 1e5:.1f} pcm "
                f"| dk={dk_s.strip()} pcm | RMS(S)={rs_s.strip()} | RMS(U)={ru_s.strip()} "
                f"| RMS(Tf)={tf_s.strip()} K | RMS(Tc)={tc_s.strip()} K | Plateau={pl_s} "
                f"| T1={conv.tier1_ok} T2={conv.tier2_ok} T3={conv.tier3_noise_floor_ok}"
            )

            last_fb = fb
            last_power_w = p_eff_w.copy()
            last_power_std_w = p_raw_std_w.copy() if p_raw_std_w is not None else None
            last_keff = float(tr.k_eff)
            last_keff_std = float(tr.k_eff_std)
            last_conv = conv

            p_prev_w = p_eff_w.copy()
            tf_prev = tf_eff.copy()
            tc_prev = tc_eff.copy()
            rho_prev = rho_eff.copy()
            keff_prev = tr.k_eff
            t_top_prev = t_top_eff
            rho_top_prev = rho_top_eff

            if conv.converged or consecutive_tier12 >= 2:
                converged = True
                break

            if it < max_iterations:
                driver.update_materials(
                    tf_eff,
                    tc_eff,
                    rho_eff,
                    t_cool_inlet_k=fb.t_cool_inlet_k,
                    rho_cool_inlet_kg_m3=fb.rho_cool_inlet_kg_m3,
                    t_cool_outlet_k=t_top_eff,
                    rho_cool_outlet_kg_m3=rho_top_eff,
                )
    finally:
        driver.finalize()
        if last_fb is None or last_power_w is None or last_conv is None:
            logger.close()

    assert last_fb is not None and last_power_w is not None and last_conv is not None

    try:
        # ------------------------- PERSISTENCE & ARTIFACTS -------------------------
        yaml_text = yaml_path.read_text(encoding="utf-8")
        _write_history_csv_incremental_2b(history, (hist_csv, res_hist_csv))

        z_mid_rel_m = 0.5 * (session.geom.z_nodes[:-1] + session.geom.z_nodes[1:])
        fields_npz = out_dir / "coupled_fields_3d.npz"
        res_fields_npz = res_dir / "coupled_fields_3d.npz"
        npz_payload: dict[str, np.ndarray] = {
            "z_nodes_active_m": session.geom.z_nodes,
            "z_centers_global_m": z_mid_abs_m,
            "pin_power_w": last_power_w,
            "t_fuel_eff_k": last_fb.t_fuel_eff_k,
            "t_cool_pin_k": last_fb.t_cool_k,
            "rho_cool_pin_kg_m3": last_fb.rho_cool_kg_m3,
            "t_cool_ch_k": session.state.temperature,
            "rho_cool_ch_kg_m3": session.state.density,
            "mass_flow_ch_kg_s": session.state.mass_flow,
            "pressure_ch_pa": session.state.pressure,
            "guide_tube_mask": gt_mask_17.astype(np.int8),
        }
        if last_power_std_w is not None:
            npz_payload["pin_power_std_w"] = last_power_std_w
        if last_flux_2g is not None:
            npz_payload["flux_thermal_n_m2_s"] = last_flux_2g.flux_thermal_n_m2_s
            npz_payload["flux_fast_n_m2_s"] = last_flux_2g.flux_fast_n_m2_s
            npz_payload["flux_total_n_m2_s"] = last_flux_2g.flux_total_n_m2_s
            npz_payload["fast_to_thermal_ratio"] = last_flux_2g.fast_to_thermal_ratio
            if last_flux_2g.flux_thermal_std_n_m2_s is not None:
                npz_payload["flux_thermal_std_n_m2_s"] = last_flux_2g.flux_thermal_std_n_m2_s
            if last_flux_2g.flux_fast_std_n_m2_s is not None:
                npz_payload["flux_fast_std_n_m2_s"] = last_flux_2g.flux_fast_std_n_m2_s
        np.savez_compressed(fields_npz, **npz_payload)
        shutil.copy2(fields_npz, res_fields_npz)

        assert session.fuel_state is not None
        tf_avg_17 = session.fuel_state.t_fuel_avg.reshape(N_AXIAL, n_pins, n_pins)
        tf_cl_17 = session.fuel_state.t_fuel_centerline.reshape(N_AXIAL, n_pins, n_pins)
        t_out_ch_c_18 = (session.state.temperature[-1, :] - 273.15).reshape(n_pins + 1, n_pins + 1)
        t_ch_mid = 0.5 * (session.state.temperature[:-1, :] + session.state.temperature[1:, :])
        t_cool_avg_z = np.mean(t_ch_mid, axis=1)

        # Extra fields for ParaView fuel rods VTU
        vol_pin_z = math.pi * r_fuel_m * r_fuel_m * session.geom.dz[:, None]
        n_pins_tot = n_pins * n_pins
        pin_power_2d = np.ascontiguousarray(last_power_w.reshape(N_AXIAL, n_pins_tot), dtype=np.float64)
        active_p_vals = last_power_w[:, active_mask_17]
        p_avg_act = max(float(np.mean(active_p_vals)), 1.0e-30)
        extra_rod_vtk: dict[str, NDArray[np.float64]] = {
            "pin_power_W": pin_power_2d,
            "pin_power_norm": pin_power_2d / p_avg_act,
            "power_density_W_m3": pin_power_2d / vol_pin_z,
            "t_fuel_eff_K": np.ascontiguousarray(last_fb.t_fuel_eff_k.reshape(N_AXIAL, n_pins_tot), dtype=np.float64),
            "t_cool_pin_K": np.ascontiguousarray(last_fb.t_cool_k.reshape(N_AXIAL, n_pins_tot), dtype=np.float64),
            "rho_cool_pin_kg_m3": np.ascontiguousarray(last_fb.rho_cool_kg_m3.reshape(N_AXIAL, n_pins_tot), dtype=np.float64),
            "is_guide_tube": np.broadcast_to(gt_mask_17.reshape(1, n_pins_tot).astype(np.float64), (N_AXIAL, n_pins_tot)).copy(),
        }
        if last_flux_2g is not None:
            extra_rod_vtk["flux_thermal_n_cm2_s"] = np.ascontiguousarray(
                (last_flux_2g.flux_thermal_n_m2_s * 1.0e-4).reshape(N_AXIAL, n_pins_tot), dtype=np.float64
            )
            extra_rod_vtk["flux_fast_n_cm2_s"] = np.ascontiguousarray(
                (last_flux_2g.flux_fast_n_m2_s * 1.0e-4).reshape(N_AXIAL, n_pins_tot), dtype=np.float64
            )
            extra_rod_vtk["flux_total_n_cm2_s"] = np.ascontiguousarray(
                (last_flux_2g.flux_total_n_m2_s * 1.0e-4).reshape(N_AXIAL, n_pins_tot), dtype=np.float64
            )
            extra_rod_vtk["fast_to_thermal_ratio"] = np.ascontiguousarray(
                last_flux_2g.fast_to_thermal_ratio.reshape(N_AXIAL, n_pins_tot), dtype=np.float64
            )
            if last_flux_2g.flux_thermal_std_n_m2_s is not None:
                extra_rod_vtk["flux_thermal_std_n_cm2_s"] = np.ascontiguousarray(
                    (last_flux_2g.flux_thermal_std_n_m2_s * 1.0e-4).reshape(N_AXIAL, n_pins_tot),
                    dtype=np.float64,
                )
            if last_flux_2g.flux_fast_std_n_m2_s is not None:
                extra_rod_vtk["flux_fast_std_n_cm2_s"] = np.ascontiguousarray(
                    (last_flux_2g.flux_fast_std_n_m2_s * 1.0e-4).reshape(N_AXIAL, n_pins_tot),
                    dtype=np.float64,
                )

        wall_dist_eff = (
            built.assembly.wall_distance
            if (built.assembly is not None and built.assembly.wall_distance is not None)
            else 6.70e-3
        )
        pitch_eff = built.assembly.pitch if built.assembly is not None else 12.60e-3
        std_exported = export_standard_outputs(
            res_dir,
            prefix="test_case_2b",
            geom=session.geom,
            state=session.state,
            fuel_spec=built.fuel_spec,
            fuel_state=session.fuel_state,
            n_rods_vtk=n_pins,
            pitch_vtk=pitch_eff,
            wall_distance_vtk=wall_dist_eff,
            guide_tube_mask=gt_mask_17,
            guide_tube_diameter_vtk=built.guide_tube_diameter_vtk,
            write_vtk=bool(export_vtk),
            vtk_binary=True,
            vtk_fuel_rods=bool(export_fuel_rods_vtk),
            write_outlet_csv=True,
            write_axial_csv=True,
            extra_rod_vtk_data=(extra_rod_vtk if export_fuel_rods_vtk else None),
        )

        # Ready-to-inspect axial and 3D CSVs
        ax_prof_csv = res_dir / "test_case_2b_axial_profiles.csv"
        rho_ch_mid = 0.5 * (session.state.density[:-1, :] + session.state.density[1:, :])
        with ax_prof_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(
                [
                    "iz",
                    "z_active_m",
                    "z_global_m",
                    "is_spacer_grid",
                    "total_power_W",
                    "t_fuel_eff_avg_K",
                    "t_fuel_eff_max_K",
                    "t_fuel_cl_max_K",
                    "t_cool_avg_K",
                    "t_cool_min_K",
                    "t_cool_max_K",
                    "rho_cool_avg_kg_m3",
                ]
            )
            for iz in range(N_AXIAL):
                w.writerow(
                    [
                        iz,
                        f"{z_mid_rel_m[iz]:.6f}",
                        f"{z_mid_abs_m[iz]:.6f}",
                        1 if grid_types[iz] is not None else 0,
                        f"{float(np.sum(last_power_w[iz])):.2f}",
                        f"{float(np.mean(last_fb.t_fuel_eff_k[iz, active_mask_17])):.3f}",
                        f"{float(np.max(last_fb.t_fuel_eff_k[iz, active_mask_17])):.3f}",
                        f"{float(np.max(tf_cl_17[iz, active_mask_17])):.3f}",
                        f"{float(np.mean(t_ch_mid[iz])):.3f}",
                        f"{float(np.min(t_ch_mid[iz])):.3f}",
                        f"{float(np.max(t_ch_mid[iz])):.3f}",
                        f"{float(np.mean(rho_ch_mid[iz])):.3f}",
                    ]
                )

        pins_3d_csv = res_dir / "test_case_2b_pins_3d.csv"
        with pins_3d_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(
                [
                    "iz", "z_active_m", "ry", "rx", "openmc_r", "openmc_c", "is_guide_tube",
                    "pin_power_W", "linear_power_W_m", "t_fuel_cl_K", "t_fuel_eff_K",
                    "t_cool_pin_K", "rho_cool_pin_kg_m3",
                    "flux_thermal_n_cm2_s", "flux_fast_n_cm2_s",
                    "flux_total_n_cm2_s", "fast_to_thermal_ratio",
                ]
            )
            for iz in range(N_AXIAL):
                dz_iz = float(session.geom.dz[iz])
                for ry in range(n_pins):
                    for rx in range(n_pins):
                        omc_r, omc_c = pysc_pin_to_openmc_lattice_rc(ry, rx, n_pins)
                        p_w = float(last_power_w[iz, ry, rx])
                        f_th_cm = float(last_flux_2g.flux_thermal_n_m2_s[iz, ry, rx] * 1.0e-4) if last_flux_2g is not None else 0.0
                        f_fa_cm = float(last_flux_2g.flux_fast_n_m2_s[iz, ry, rx] * 1.0e-4) if last_flux_2g is not None else 0.0
                        f_tot_cm = float(last_flux_2g.flux_total_n_m2_s[iz, ry, rx] * 1.0e-4) if last_flux_2g is not None else 0.0
                        f_rat = float(last_flux_2g.fast_to_thermal_ratio[iz, ry, rx]) if last_flux_2g is not None else 0.0
                        w.writerow(
                            [
                                iz,
                                f"{z_mid_rel_m[iz]:.6f}",
                                ry,
                                rx,
                                omc_r,
                                omc_c,
                                int(gt_mask_17[ry, rx]),
                                f"{p_w:.4f}",
                                f"{p_w / dz_iz:.4f}",
                                f"{float(tf_cl_17[iz, ry, rx]):.3f}",
                                f"{float(last_fb.t_fuel_eff_k[iz, ry, rx]):.3f}",
                                f"{float(last_fb.t_cool_k[iz, ry, rx]):.3f}",
                                f"{float(last_fb.rho_cool_kg_m3[iz, ry, rx]):.3f}",
                                f"{f_th_cm:.6e}",
                                f"{f_fa_cm:.6e}",
                                f"{f_tot_cm:.6e}",
                                f"{f_rat:.5f}",
                            ]
                        )

        # 6 standardized files for `postprocess_vera_p6.py` and `validate_vera_p6.py`
        code_label = f"OpenMC/PySubchannel ({backend_eff})"
        pp_files = _write_postprocess_inputs(
            out_dir / "postprocess_inputs",
            code_name=code_label,
            keff=last_keff,
            keff_std=last_keff_std,
            particles=particles,
            batches=batches,
            inactive=inactive,
            omega=omega,
            backend_eff=backend_eff,
            quarter_symmetry=quarter_symmetry,
            z_edges_active_m=z_edges_abs_m,
            grid_types=grid_types,
            last_power_w=last_power_w,
            last_power_std_w=last_power_std_w,
            t_out_ch_c_18=t_out_ch_c_18,
            t_fuel_eff_17=last_fb.t_fuel_eff_k,
            t_fuel_avg_17=tf_avg_17,
            t_fuel_cl_17=tf_cl_17,
            t_cool_avg_z=t_cool_avg_z,
            history=history,
        )

        wall_time_s = float(time.perf_counter() - t0)
        th_summary_json = res_dir / "test_case_2b_summary.json"
        perf_report = evaluate_performance(
            session.geom,
            session.state,
            session.fuel_state,
            last_th_metrics,
            limits=built.limits,
            wall_time_s=wall_time_s,
        )
        artifacts_map: dict[str, str] = {
            "history_csv": str(hist_csv),
            "fields_npz": str(fields_npz),
            "result_bundle": str(res_dir),
            "axial_profiles_csv": str(ax_prof_csv),
            "pins_3d_csv": str(pins_3d_csv),
            "postprocess_inputs_dir": str(out_dir / "postprocess_inputs"),
            "coupling_run_log": str(log_path),
            **pp_files,
        }
        if evo_png.is_file():
            artifacts_map["coupling_global_evolution_png"] = str(evo_png)
        for k, vp in std_exported.items():
            artifacts_map[k] = str(vp)
        if "vtk_multiblock" in std_exported:
            artifacts_map["vtk_paraview"] = str(std_exported["vtk_multiblock"])

        th_summary_doc = {
            "case": {"name": sim.case.name, "mode": sim.mode},
            "performance": perf_report.to_flat_dict(),
            "mass_balance_error": float(last_th_metrics.get("mass_balance_error", 0.0)),
            "energy_balance_error": float(last_th_metrics.get("energy_balance_error", 0.0)),
            "exported_files": dict(artifacts_map),
        }
        th_summary_json.write_text(
            json.dumps(th_summary_doc, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        artifacts_map["th_summary_json"] = str(th_summary_json)

        sys_r = session.get_system_response()
        t_out_q_c = fold_full_subchannel_to_quarter(t_out_ch_c_18)
        summary = {
            "benchmark": "Test Case 2B — VERA Problem 6 (17x17 PWR HFP Single Assembly)",
            "mode": "coupled",
            "openmc_backend": backend_eff,
            "quarter_symmetry": bool(quarter_symmetry),
            "bypass_fraction": float(bypass_fraction),
            "fluid_source": actual_fluid,
            "doppler_formula": doppler_formula,
            "relaxation": {"scheme": relax_scheme, "omega": float(omega)},
            "converged": bool(converged),
            "iterations": len(history),
            "wall_time_s": wall_time_s,
            "k_eff": last_keff,
            "k_eff_std": last_keff_std,
            "delta_keff_vs_mc21_ctf_pcm": (last_keff - KEFF_REF_MC21_CTF) * 1.0e5,
            "delta_keff_vs_openmc_cobra_pcm": (last_keff - KEFF_REF_OPENMC_COBRA) * 1.0e5,
            "delta_keff_vs_mpact_ctf_pcm": (last_keff - KEFF_REF_MPACT_CTF) * 1.0e5,
            "total_power_w": p_target_w,
            "mass_flow_total_kg_s": float(sys_r["mass_flow_total"]),
            "t_inlet_k": t_inlet,
            "t_outlet_mixed_k": float(sys_r["t_out_mixed"]),
            "t_outlet_q_min_c": float(np.min(t_out_q_c)),
            "t_outlet_q_max_c": float(np.max(t_out_q_c)),
            "t_fuel_eff_max_k": float(np.max(last_fb.t_fuel_eff_k[:, active_mask_17])),
            "t_fuel_centerline_max_k": float(np.max(tf_cl_17[:, active_mask_17])),
            "delta_p_core_pa": float(sys_r["delta_p_core"]),
            "mass_balance_error": float(last_th_metrics.get("mass_balance_error", 0.0)),
            "energy_balance_error": float(last_th_metrics.get("energy_balance_error", 0.0)),
            "final_convergence": asdict(last_conv),
            "artifacts": artifacts_map,
            "history": history,
        }

        summary_json = out_dir / "coupling_summary.json"
        res_summary_json = res_dir / "coupling_summary.json"
        summary_text = json.dumps(summary, indent=2, ensure_ascii=False)
        summary_json.write_text(summary_text, encoding="utf-8")
        res_summary_json.write_text(summary_text, encoding="utf-8")

        # Generate gui_result.json for immediate, complete opening in the Web GUI
        from pysubchannel.gui.service import build_gui_result_from_built_session

        gui_payload = build_gui_result_from_built_session(
            sim,
            built,
            metrics=last_th_metrics,
            source_kind="openmc_coupling",
            elapsed_s=wall_time_s,
            converged_override=bool(converged and last_th_metrics.get("converged", 0.0) >= 0.5),
            coupling_payload=summary,
        )
        bundle_extra: dict[str, Path] = {
            **std_exported,
            "coupling_history": res_hist_csv if res_hist_csv.is_file() else hist_csv,
            "coupling_summary": res_summary_json,
            "coupled_fields_3d": res_fields_npz,
            "axial_profiles_csv": ax_prof_csv,
            "pins_3d_csv": pins_3d_csv,
            "th_summary_json": th_summary_json,
            "coupling_run_log": log_path,
        }
        if res_evo_png.is_file():
            bundle_extra["coupling_global_evolution_png"] = res_evo_png
        save_result_bundle(
            res_dir,
            case_stem="test_case_2b",
            case_name=sim.case.name,
            case_file=yaml_path,
            yaml_text=yaml_text,
            session=session,
            mode="bundle",
            is_transient=False,
            converged=bool(converged and last_th_metrics.get("converged", 0.0) >= 0.5),
            gui_payload=gui_payload,
            extra_files=bundle_extra,
        )

        logger.print("")
        logger.print(format_phase_header("TEST CASE 2B (VERA P6) FINAL SUMMARY"))
        logger.print(f"  Converged       : {'YES' if converged else 'NO'} ({len(history)} iters, {wall_time_s:.2f} s)")
        logger.print(
            f"  k_eff final     : {last_keff:.5f} +/- {last_keff_std * 1e5:.1f} pcm "
            f"(d vs MC21/CTF={summary['delta_keff_vs_mc21_ctf_pcm']:+.1f} pcm)"
        )
        logger.print(
            f"  T_cool out 9x9  : [{summary['t_outlet_q_min_c']:.2f}, {summary['t_outlet_q_max_c']:.2f}] C "
            "(ref MC21/CTF: [321.9, 328.5] C)"
        )
        logger.print(
            f"  T_fuel          : T_eff,max={summary['t_fuel_eff_max_k']:.1f} K | "
            f"T_cl,max={summary['t_fuel_centerline_max_k']:.1f} K"
        )
        logger.print(
            f"  Conservation    : mass={summary['mass_balance_error']:.2e} | "
            f"energy={summary['energy_balance_error']:.2e}"
        )
        logger.print(f"  Unified log     : {log_path}")
        if evo_png.is_file():
            logger.print(f"  Evolution plot  : {evo_png}")
        if "vtk_fuel_rods" in std_exported:
            logger.print(f"  Fuel rods VTU   : {std_exported['vtk_fuel_rods']}")
        logger.print(f"  Post-proc. dir  : {out_dir / 'postprocess_inputs'}")
        logger.print(f"  Open in GUI     : {res_dir}")
        logger.print("=" * 86)
    finally:
        logger.close()

    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Runs the coupled OpenMC <-> PySubchannel VERA Problem 6 (Test Case 2B) / Problem 3A benchmark."
    )
    p.add_argument("--input", type=str, default=None, help="PySubchannel YAML (default: test_case_2b_vera_p6_openmc.yaml).")
    p.add_argument("--run-dir", type=str, default="./test_case_2b_coupled_run", help="Output directory.")
    p.add_argument("--mode", choices=("coupled", "vera3a"), default="coupled", help="Coupled HFP mode or isothermal VERA 3A mode.")
    sym_grp = p.add_mutually_exclusive_group()
    sym_grp.add_argument("--quarter-symmetry", dest="quarter_symmetry", action="store_true", help="Symmetric 1/4 9×9 OpenMC (default).")
    sym_grp.add_argument("--full-assembly", dest="quarter_symmetry", action="store_false", help="Full 17×17 OpenMC.")
    p.set_defaults(quarter_symmetry=True)
    p.add_argument("--openmc-backend", choices=("auto", "docker", "native", "surrogate"), default="auto")
    p.add_argument("--nuclear-data", type=str, default=None, help="Path to cross_sections.xml or directory.")
    p.add_argument("--docker-image", type=str, default="openmc/openmc:latest")
    p.add_argument("--openmc-exe", type=str, default="openmc")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--batches", type=int, default=500)
    p.add_argument("--inactive", type=int, default=200)
    p.add_argument("--particles", type=int, default=2_000_000)
    p.add_argument("--max-iterations", type=int, default=12)
    p.add_argument("--omega", type=float, default=0.5)
    p.add_argument("--relax-scheme", choices=("picard", "aitken", "robbins_monro"), default="picard")
    p.add_argument("--doppler-formula", choices=("arnold_dannels", "rowlands", "volume_avg"), default="arnold_dannels")
    p.add_argument("--bypass-fraction", type=float, default=0.0, help="Optional bypass fraction (0.0 MC21/CTF default; 0.09 NECP-X).")
    p.add_argument("--score", choices=("kappa-fission", "heating-local"), default="kappa-fission")
    p.add_argument("--mc-noise-rel", type=float, default=0.0, help="Relative MC noise (surrogate mode only).")
    p.add_argument("--no-vtk", action="store_true", help="Disable ParaView export (.vtu/.vtm).")
    rod_vtk_grp = p.add_mutually_exclusive_group()
    rod_vtk_grp.add_argument(
        "--vtk-fuel-rods",
        dest="vtk_fuel_rods",
        action="store_true",
        help="Export 3D fuel rod mesh (zlib-compressed .vtu with 2-group fluxes, enabled by default).",
    )
    rod_vtk_grp.add_argument(
        "--no-vtk-fuel-rods",
        dest="vtk_fuel_rods",
        action="store_false",
        help="Disable 3D fuel rod mesh export.",
    )
    p.set_defaults(vtk_fuel_rods=True)
    p.add_argument("--keep-statepoints", action="store_true", help="Preserve statepoint_iter_XX.h5 per iteration.")
    p.add_argument("-q", "--quiet", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    run_coupled_test_case_2b_vera_p6(
        input_yaml=args.input,
        run_dir=args.run_dir,
        mode=args.mode,
        quarter_symmetry=bool(args.quarter_symmetry),
        openmc_backend=args.openmc_backend,
        nuclear_data=args.nuclear_data,
        docker_image=args.docker_image,
        openmc_exe=args.openmc_exe,
        threads=args.threads,
        batches=args.batches,
        inactive=args.inactive,
        particles=args.particles,
        max_iterations=args.max_iterations,
        omega=args.omega,
        relax_scheme=args.relax_scheme,
        doppler_formula=args.doppler_formula,
        bypass_fraction=args.bypass_fraction,
        score=args.score,
        mc_noise_rel=args.mc_noise_rel,
        export_vtk=not args.no_vtk,
        export_fuel_rods_vtk=bool(args.vtk_fuel_rods),
        keep_statepoints=args.keep_statepoints,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
