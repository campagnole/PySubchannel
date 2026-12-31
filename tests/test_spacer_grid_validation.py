"""Experimental validation and regression tests for PySubchannel spacer grids & Grid Analyzer.

Validates:
  1. Model selection never silently reverts to fixed K (including `legacy_mid`, presets, and `items`);
  2. No-vane grids have strictly zero vane drag, swirl crossflow, YHL vane boost, and MV mixing;
  3. Actual grid dimensions (`strap_thickness`, `strap_height`, `eps_*`, `vane_angle_deg`,
     `vane_blade_area`) are respected across all geometric loss and mixing models;
  4. GUI YAML bridge preserves all 22 advanced grid parameters, model selection, and no-vane state;
  5. Fuel-assembly simulations validated against the peer-reviewed experimental & CFD database
     incorporated from `spacer-grid-analyzer` (Navarro & Santos 2009/2011, Karoutas 1995,
     Qu et al. 2021, Lee et al. 2012, Holloway et al. 2008, Matozinhos et al. 2021);
  6. Exact mass (< 1e-12), energy (< 1e-11), and 2x2 symmetry (< 1e-12) across all new models;
  7. Integrated `pysubchannel.grid_analyzer` API, CLI, and Web GUI `/api/grid-analyzer/*` routes.
"""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from pysubchannel.backends.base import SolverConfig
from pysubchannel.backends.numba_cpu import NumbaCPUBackend
from pysubchannel.closures.friction import darcy_friction_mcadams
from pysubchannel.closures.spacer_grids import (
    angle_dependent_sfi_params,
    cigarini_donne_grid_k,
    ctf_paik_grid_k,
    idelchik_grid_k,
    in_2002_vane_grid_k_components,
)
from pysubchannel.core.builders import (
    PWRAssembly,
    build_pwr_square_bundle,
    map_rod_power_to_subchannels,
)
from pysubchannel.core.database import (
    BUILTIN_GRID_PRESETS_DIR,
    AssemblyDatabase,
    SpacerGridDatabase,
)
from pysubchannel.core.grids import (
    SpacerGridSpec,
    compute_uniform_grid_positions,
    get_standard_spacer_grid_bank,
    uniform_mv_grids,
    vera_17x17_grids,
)
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.core.state import SubchannelState
from pysubchannel.grid_analyzer import (
    benchmark_models,
    build_spacer_grid_spec_from_analyzer,
    build_spacer_grids_yaml_section,
    compare_grids,
    compute_pareto_envelope,
    evaluate_grid_profile,
    filter_dataset,
    fit_grid_regression,
    list_unique_grids,
    load_literature_catalog,
    load_spacer_grid_dataset,
    recommend_model_for_grid,
)
from pysubchannel.gui.server import create_server
from pysubchannel.gui.service import SimulationService
from pysubchannel.gui.yaml_bridge import parse_yaml_for_gui, patch_yaml_from_form
from pysubchannel.io.input_file import InputValidationError, SimulationInput
from pysubchannel.io.runner import build_simulation


def _run_bundle_single_phase(
    geom,
    *,
    mass_flux: float,
    t_inlet_h: float = 1.25e6,
    p_out: float = 15.5e6,
    q_rod_w_m: float = 0.0,
    n_rods: int = 5,
    constant_properties: bool = True,
) -> tuple[SubchannelState, dict[str, float]]:
    fluid = build_analytic_pwr_table(constant_properties=constant_properties)
    st = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
    st.mass_flow[0, :] = mass_flux * geom.area
    st.enthalpy[0, :] = t_inlet_h
    st.pressure[-1, :] = p_out
    if q_rod_w_m > 0.0:
        q_rod = np.full((geom.n_z, n_rods, n_rods), q_rod_w_m, dtype=np.float64)
        st.linear_power[:, :] = map_rod_power_to_subchannels(n_rods, q_rod)
    metrics = NumbaCPUBackend().solve_steady_state(
        geom,
        st,
        fluid,
        SolverConfig(
            max_outer_iter=200,
            tol_pressure=1e-10,
            tol_enthalpy=1e-10,
            two_phase=False,
        ),
    )
    return st, metrics


# =============================================================================
# 1. REGRESSION TESTS FOR REPORTED SPACER-GRID BUGS
# =============================================================================


@pytest.mark.parametrize(
    "loss_model",
    [
        "direct",
        "rehme",
        "detailed_geometric",
        "chun_oh_in",
        "idelchik",
        "cigarini_donne",
        "ctf_paik",
        "in_2002_vane",
    ],
)
def test_all_eight_loss_models_active_and_conserving_on_count_first_single_grid(
    loss_model: str,
) -> None:
    """Selecting any physical loss model on a count-first single grid must compute that model."""
    k_line = "  k_loss: 0.80\n" if loss_model == "direct" else ""
    yaml_txt = f"""
case:
  name: test_model_{loss_model}
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 1.5 m
  n_z: 10
  boundary_condition: wall
spacer_grids:
  n_grids: 1
  spacing_mode: uniform
  definition_mode: uniform
  loss_model: {loss_model}
{k_line}  vane_pattern: none
  strap_thickness: 0.48 mm
  strap_height: 40 mm
  eps_spring: 0.05
  eps_dimple: 0.02
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3500.0
  t_inlet: 295 C
  q_rod_avg: 18 kW/m
fluid:
  source: analytic
  constant_properties: true
solver:
  two_phase: false
  max_outer_iter: 150
  tol_pressure: 1e-10
  tol_enthalpy: 1e-10
fuel:
  enabled: false
"""
    sim = SimulationInput.from_yaml(yaml_txt)
    built = build_simulation(sim)
    geom = built.session.geom
    st = built.session.state
    metrics = built.session.solve()

    assert metrics["converged"] > 0.5
    # Exact mass & energy conservation and 2x2 symmetry
    m_in = float(np.sum(st.mass_flow[0, :]))
    assert np.allclose(np.sum(st.mass_flow, axis=1), m_in, rtol=1e-12)
    h_in = float(np.sum(st.mass_flow[0, :] * st.enthalpy[0, :]))
    h_out = float(np.sum(st.mass_flow[-1, :] * st.enthalpy[-1, :]))
    q_tot = float(np.sum(st.linear_power * geom.dz[:, None]))
    assert math.isclose(h_out - h_in, q_tot, rel_tol=1e-11)
    for c in (2, 6, 8):
        assert np.allclose(st.pressure[:, c], st.pressure[:, 0], rtol=1e-12)
        assert np.allclose(st.enthalpy[:, c], st.enthalpy[:, 0], rtol=1e-12)

    k_max = float(np.max(st.k_grid_eff))
    assert k_max > 0.0
    if loss_model != "direct":
        assert not math.isclose(k_max, 0.80, abs_tol=1e-3), (
            f"Model '{loss_model}' reverted to fixed K=0.80!"
        )
    else:
        assert math.isclose(k_max, 0.80, rel_tol=1e-12)


def test_no_vane_grid_strips_all_vane_drag_mixing_swirl_and_yhl_boost() -> None:
    """When `vane_pattern='none'` is selected on a bank, ALL vane physics must vanish."""
    grids_mv = uniform_mv_grids(
        height=2.0, n_grids=3, loss_model="chun_oh_in", vane_pattern="checkerboard_swirl"
    )
    grids_nv = uniform_mv_grids(
        height=2.0, n_grids=3, loss_model="chun_oh_in", vane_pattern="none"
    )
    for g in grids_nv:
        assert not g.has_vanes
        assert g.effective_vane_eps == 0.0
        assert g.effective_vane_force_0 == 0.0
        assert g.vane_angle_deg == 0.0
        assert g.delta_beta_mv == 0.0

    geom_mv = build_pwr_square_bundle(
        n_rods=3, pitch=12.6e-3, rod_diameter=9.5e-3, height=2.0, n_z=16, spacer_grids=grids_mv
    )
    geom_nv = build_pwr_square_bundle(
        n_rods=3, pitch=12.6e-3, rod_diameter=9.5e-3, height=2.0, n_z=16, spacer_grids=grids_nv
    )

    # No-vane bank: strictly zero directed crossflow, zero swirl, zero mixing-vane beta increment
    assert float(np.max(np.abs(geom_nv.vane_force_coeff))) == 0.0
    assert float(np.max(np.abs(geom_nv.vane_swirl_divfree))) == 0.0
    assert float(np.max(np.abs(geom_nv.beta_grid_add))) == 0.0
    # Vaned bank: strictly positive mixing and swirl (2*0.06*sin(28)*cos(28) ~= 0.0497)
    assert float(np.max(geom_mv.beta_grid_add)) > 0.01
    assert float(np.max(np.abs(geom_mv.vane_force_coeff))) > 0.04
    # No-vane grid has strictly lower YHL HTC enhancement and strictly lower pressure drop
    assert float(np.max(geom_nv.htc_grid_mult)) < float(np.max(geom_mv.htc_grid_mult))

    st_mv, _ = _run_bundle_single_phase(geom_mv, mass_flux=3500.0, n_rods=3)
    st_nv, _ = _run_bundle_single_phase(geom_nv, mass_flux=3500.0, n_rods=3)
    dp_mv = float(np.mean(st_mv.pressure[0, :] - st_mv.pressure[-1, :]))
    dp_nv = float(np.mean(st_nv.pressure[0, :] - st_nv.pressure[-1, :]))
    assert dp_nv < dp_mv

    # Also verify vera_17x17_grids(vane_pattern="none") strips all vanes
    vera_nv = vera_17x17_grids(loss_model="chun_oh_in", vane_pattern="none")
    assert all(not g.has_vanes for g in vera_nv)
    assert all(g.delta_beta_mv == 0.0 for g in vera_nv)

    # Verify angle_dependent decay distinguishes no-vane structural wake vs vaned swirl
    sfi_nv, k_nv = angle_dependent_sfi_params(0.0, 0.22, False)
    sfi_mv, k_mv = angle_dependent_sfi_params(28.0, 0.22, True)
    assert sfi_nv < 0.06 < sfi_mv
    assert k_nv > 0.25 > k_mv  # Plain grid wake decays much faster than vaned swirl


@pytest.mark.parametrize(
    "loss_model",
    ["rehme", "detailed_geometric", "chun_oh_in", "idelchik", "cigarini_donne", "ctf_paik", "in_2002_vane"],
)
def test_grid_dimensions_monotonically_affect_pressure_drop(loss_model: str) -> None:
    """Increasing strap_thickness must strictly increase K_grid_eff across ALL geometric models."""
    def _eval_k(ts_mm: float) -> float:
        g = SpacerGridSpec(
            z_center=0.75,
            strap_height=0.040,
            loss_model=loss_model,
            strap_thickness=ts_mm * 1e-3,
            eps_spring=0.04,
            eps_dimple=0.02,
            eps_vane=0.08,
            vane_angle_deg=25.0,
            vane_pattern="none",
        )
        geom = build_pwr_square_bundle(
            n_rods=2, pitch=12.6e-3, rod_diameter=9.5e-3, height=1.5, n_z=10, spacer_grids=(g,)
        )
        st, _ = _run_bundle_single_phase(geom, mass_flux=3500.0, n_rods=2)
        return float(np.max(st.k_grid_eff))

    k_thin = _eval_k(0.30)
    k_mid = _eval_k(0.45)
    k_thick = _eval_k(0.65)
    assert 0.0 < k_thin < k_mid < k_thick, (
        f"Model '{loss_model}' did not respond monotonically to strap_thickness: "
        f"{k_thin:.4f}, {k_mid:.4f}, {k_thick:.4f}"
    )


def test_gui_yaml_bridge_preserves_advanced_grid_dimensions_model_and_no_vane(
    tmp_path: Path,
) -> None:
    """End-to-end GUI bridge test: changing model, strap_thickness, and no-vane must stick."""
    base_yaml = """
case:
  name: gui_grid_roundtrip
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 1.8 m
  n_z: 10
  boundary_condition: wall
spacer_grids:
  n_grids: 1
  spacing_mode: uniform
  definition_mode: uniform
  loss_model: direct
  k_loss: 0.8
  vane_pattern: checkerboard_swirl
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3500.0
  t_inlet: 295 C
  q_rod_avg: 18 kW/m
fluid:
  source: analytic
solver:
  two_phase: false
fuel:
  enabled: false
"""
    # User selects chun_oh_in, no vanes, thick strap, angle_dependent mixing in the GUI sidebar
    res_patch_a = patch_yaml_from_form(
        base_yaml,
        {
            "mode": "bundle",
            "sg_n_grids": 1,
            "sg_spacing_mode": "uniform",
            "sg_definition_mode": "uniform",
            "grid_loss_model": "chun_oh_in",
            "vane_pattern": "none",
            "grid_strap_thickness_mm": 0.35,
            "grid_strap_height_mm": 35.0,
            "grid_mixing_decay_model": "angle_dependent",
        },
    )
    assert res_patch_a["ok"] is True
    patched_a = res_patch_a["yaml"]
    parsed_a = parse_yaml_for_gui(patched_a)
    assert parsed_a["ok"] is True
    fs_a = parsed_a["form_state"]
    assert fs_a["sg_n_grids"] == 1
    assert fs_a["grid_loss_model"] == "chun_oh_in"
    assert fs_a["vane_pattern"] == "none"
    assert math.isclose(float(fs_a["grid_strap_thickness_mm"]), 0.35, rel_tol=1e-6)
    assert math.isclose(float(fs_a["grid_strap_height_mm"]), 35.0, rel_tol=1e-6)
    assert fs_a["grid_mixing_decay_model"] == "angle_dependent"

    # Now user thickens the strap to 0.65 mm and adds vanes -> must yield higher ΔP!
    res_patch_b = patch_yaml_from_form(
        patched_a,
        {
            "mode": "bundle",
            "sg_n_grids": 1,
            "sg_spacing_mode": "uniform",
            "sg_definition_mode": "uniform",
            "grid_loss_model": "chun_oh_in",
            "vane_pattern": "checkerboard_swirl",
            "grid_strap_thickness_mm": 0.65,
            "grid_strap_height_mm": 45.0,
            "grid_vane_angle_deg": 28.0,
            "grid_eps_vane": 0.12,
            "grid_mixing_decay_model": "angle_dependent",
        },
    )
    assert res_patch_b["ok"] is True
    patched_b = res_patch_b["yaml"]
    svc = SimulationService(output_dir=tmp_path)
    res_a = svc.run_yaml_text(patched_a, save_results=False)
    res_b = svc.run_yaml_text(patched_b, save_results=False)
    assert res_b["summary"]["delta_p_friction_kPa"] > res_a["summary"]["delta_p_friction_kPa"]
    assert res_b["summary"]["k_loss_total_avg"] > res_a["summary"]["k_loss_total_avg"]


# =============================================================================
# 2. EXPERIMENTAL & PEER-REVIEWED CFD VALIDATION ON 5x5 FUEL ASSEMBLIES
# =============================================================================


def test_validation_navarro_santos_2009_icone17_vane_angle_sweep() -> None:
    """Validate K_SG(phi) on a 5x5 PWR bundle against Navarro & Santos (2009, ICONE17-75354)."""
    rows = load_spacer_grid_dataset()
    icone = [
        g
        for g in list_unique_grids(rows, data_origin="Published Literature (Extracted)")
        if g["grid_id"].startswith("LIT_ICONE09_")
    ]
    icone.sort(key=lambda g: float(g["vane_angle_deg"]))
    assert len(icone) == 7  # 0, 16, 20, 24, 28, 32, 36 deg

    fluid = build_analytic_pwr_table(constant_properties=True)
    mu_const = float(fluid.mu[0, 0])

    k_sim_list: list[float] = []
    rel_errors: list[float] = []
    for rec in icone:
        phi = float(rec["vane_angle_deg"])
        alpha = float(rec["blockage_ratio_alpha"])
        av = float(rec["vane_projected_area_ratio"])
        re_target = float(rec["reynolds_number"])
        k_ref = float(rec["loss_coefficient_K"])
        h_m = float(rec["strap_height_mm"]) * 1e-3

        grid = SpacerGridSpec(
            z_center=0.40,
            strap_height=h_m,
            grid_type="mv" if phi > 0.0 else "nmv",
            loss_model="chun_oh_in",
            strap_thickness=None,
            eps_strap=alpha,
            eps_spring=0.0,
            eps_dimple=0.0,
            eps_vane=av,
            vane_drag_type="as_chun_oh_1998" if phi > 0.0 else "none",
            vane_pattern="none",
            vane_angle_deg=phi,
            mixing_decay_model="angle_dependent",
        )
        geom = build_pwr_square_bundle(
            n_rods=5,
            pitch=12.6e-3,
            rod_diameter=9.5e-3,
            height=0.80,
            n_z=10,
            spacer_grids=(grid,),
        )
        # Choose mass flux matching the published bundle Reynolds number
        dh_int = float(geom.dh[14])  # interior subchannel
        g_flux = re_target * mu_const / dh_int
        st, _ = _run_bundle_single_phase(geom, mass_flux=g_flux, n_rods=5)

        g_cell = int(np.argmax(st.k_grid_eff[:, 14]))
        f_d = float(darcy_friction_mcadams(re_target))
        # Total Chun & Oh K = excess K in solver + bare rod friction over strap height
        k_tot_sim = float(st.k_grid_eff[g_cell, 14]) + f_d * (h_m / dh_int)
        k_sim_list.append(k_tot_sim)
        rel_errors.append(abs(k_tot_sim - k_ref) / k_ref)

    # Strictly monotonic increase from 0° no-vane to 36° split-vane
    assert all(k_sim_list[i] < k_sim_list[i + 1] for i in range(len(k_sim_list) - 1)), (
        f"Expected strictly increasing K(phi), got {k_sim_list}"
    )
    mape_pct = float(np.mean(rel_errors) * 100.0)
    assert mape_pct < 15.0, f"ICONE17 MAPE too high: {mape_pct:.2f}%"


def test_validation_navarro_2011_karoutas_5x5_bundle_dp_and_swirl_decay() -> None:
    """Validate 5x5 Karoutas (1995) AS bundle K_SG and swirl decay against Navarro & Santos (2011)."""
    rows = load_spacer_grid_dataset()
    exp_rows = [r for r in rows if r["grid_id"] == "LIT_NAV2011_EXP25"]
    cfx_rows = [r for r in rows if r["grid_id"] == "LIT_NAV2011_CFX25"]
    assert len(exp_rows) >= 5 and len(cfx_rows) >= 5

    k_exp = float(exp_rows[0]["loss_coefficient_K"])
    k_cfx = float(cfx_rows[0]["loss_coefficient_K"])
    re_target = float(exp_rows[0]["reynolds_number"])

    kdb = AssemblyDatabase.default().get("karoutas_1995_5x5")
    grid = SpacerGridSpec(
        z_center=0.20,
        strap_height=0.040,
        loss_model="chun_oh_in",
        strap_thickness=0.48e-3,
        eps_spring=0.0,
        eps_dimple=0.0,
        eps_vane=float(exp_rows[0]["vane_projected_area_ratio"]),
        vane_drag_type="as_chun_oh_1998",
        vane_pattern="checkerboard_swirl",
        vane_angle_deg=25.0,
        mixing_decay_model="angle_dependent",
    )
    geom = build_pwr_square_bundle(
        n_rods=kdb.n_rods,
        pitch=kdb.pitch,
        rod_diameter=kdb.rod_diameter,
        height=0.80,
        n_z=16,
        wall_distance=kdb.wall_distance,
        boundary_condition=kdb.boundary_condition,
        spacer_grids=(grid,),
    )

    fluid = build_analytic_pwr_table(constant_properties=True)
    mu_const = float(fluid.mu[0, 0])
    dh_int = float(geom.dh[14])
    g_flux = re_target * mu_const / dh_int
    st, metrics = _run_bundle_single_phase(geom, mass_flux=g_flux, n_rods=5)
    assert metrics["converged"] > 0.5

    g_cell = int(np.argmax(st.k_grid_eff[:, 14]))
    f_d = float(darcy_friction_mcadams(re_target))
    k_tot_sim = float(st.k_grid_eff[g_cell, 14]) + f_d * (0.040 / dh_int)
    # Within ±15% of the experimental LDV (0.490) / CFX (0.555) band
    k_band_mid = 0.5 * (k_exp + k_cfx)
    assert abs(k_tot_sim - k_band_mid) / k_band_mid < 0.15, (
        f"Karoutas 5x5 K_sim={k_tot_sim:.4f} outside ±15% of exp/CFX band ({k_exp:.3f}–{k_cfx:.3f})"
    )

    # Monotonic axial decay of swirl & turbulent mixing downstream of grid
    tail_beta = geom.beta_grid_add[g_cell + 1 :, 14]
    assert float(tail_beta[0]) > float(tail_beta[-1]) > 0.0
    assert np.all(np.diff(tail_beta) <= 1e-12)


def test_validation_qu_2021_and_lee_2012_experimental_reynolds_sweeps() -> None:
    """Validate Re-decreasing K_SG(Re) against Qu et al. (2021) & Lee et al. (2012) water loops."""
    rows = load_spacer_grid_dataset()
    pub_grids = list_unique_grids(rows, data_origin="Published Literature (Extracted)")
    fluid = build_analytic_pwr_table(constant_properties=True)
    mu_const = float(fluid.mu[0, 0])

    for prefix, max_mape in (("LIT_QU2021_", 16.0), ("LIT_LEE2012_", 16.0)):
        series = sorted(
            [g for g in pub_grids if g["grid_id"].startswith(prefix)],
            key=lambda g: float(g["reynolds_number"]),
        )
        assert len(series) >= 4
        k_sims: list[float] = []
        rel_errs: list[float] = []
        for rec in series:
            a = float(rec["blockage_ratio_alpha"])
            av = float(rec["vane_projected_area_ratio"])
            phi = float(rec["vane_angle_deg"])
            re_val = float(rec["reynolds_number"])
            k_exp = float(rec["loss_coefficient_K"])
            h_m = float(rec["strap_height_mm"]) * 1e-3

            grid = SpacerGridSpec(
                z_center=0.40,
                strap_height=h_m,
                loss_model="chun_oh_in",
                strap_thickness=None,
                eps_strap=a,
                eps_spring=0.0,
                eps_vane=av,
                vane_drag_type="as_chun_oh_1998",
                vane_pattern="none",
                vane_angle_deg=phi,
            )
            geom = build_pwr_square_bundle(
                n_rods=5, pitch=12.6e-3, rod_diameter=9.5e-3, height=0.80, n_z=8, spacer_grids=(grid,)
            )
            dh_int = float(geom.dh[14])
            g_flux = re_val * mu_const / dh_int
            st, _ = _run_bundle_single_phase(geom, mass_flux=g_flux, n_rods=5)
            g_cell = int(np.argmax(st.k_grid_eff[:, 14]))
            f_d = float(darcy_friction_mcadams(re_val))
            k_tot = float(st.k_grid_eff[g_cell, 14]) + f_d * (h_m / dh_int)
            k_sims.append(k_tot)
            rel_errs.append(abs(k_tot - k_exp) / k_exp)

        # K_SG must decrease monotonically as Re increases
        assert all(k_sims[i] > k_sims[i + 1] for i in range(len(k_sims) - 1)), (
            f"{prefix}: expected strictly decreasing K(Re), got {k_sims}"
        )
        mape = float(np.mean(rel_errs) * 100.0)
        assert mape < max_mape, f"{prefix} MAPE={mape:.2f}% exceeds {max_mape}%"


def test_validation_holloway_2008_plain_vs_split_and_matozinhos_2021_sfi() -> None:
    """Validate Holloway (2008) plain vs split-vane & Matozinhos (2021) TR-PIV SFI decay."""
    rows = load_spacer_grid_dataset()
    mat_exp = [r for r in rows if r["grid_id"] == "LIT_MAT2021_EXP14K"]
    mat_exp.sort(key=lambda r: float(r["axial_distance_x_Dh"]))
    assert len(mat_exp) == 8

    # Evaluate angle-dependent SFI model against Matozinhos 2021 TR-PIV decay
    sfi0, k_dec = angle_dependent_sfi_params(30.0, 0.24, True)
    preds = [sfi0 * math.exp(-k_dec * max(0.0, float(r["axial_distance_x_Dh"]) - 0.5)) for r in mat_exp]
    obs = [float(r["sfi_local"]) for r in mat_exp]
    assert all(preds[i] > preds[i + 1] for i in range(len(preds) - 1))
    # Correlation coefficient > 0.98 between predicted decay shape and TR-PIV experiment
    corr = float(np.corrcoef(obs, preds)[0, 1])
    assert corr > 0.98

    # Holloway 2008: plain grid (0 deg) vs split-vane grid (29 deg)
    hol_std = next(r for r in rows if r["grid_id"] == "LIT_HOL2008_STD_RE28K")
    hol_spl = next(r for r in rows if r["grid_id"] == "LIT_HOL2008_SPLIT_RE42K")
    p_std = evaluate_grid_profile(hol_std, rows, re_op=28000.0)
    p_spl = evaluate_grid_profile(hol_spl, rows, re_op=42000.0)
    assert p_std["has_vanes"] is False
    assert p_spl["has_vanes"] is True
    assert p_std["k_components"]["Form loss (vane)"] == 0.0
    assert p_spl["k_components"]["Form loss (vane)"] > 0.1
    assert p_std["k_op"] < p_spl["k_op"]
    assert p_std["nu_at_4"] < p_spl["nu_at_4"]
    assert abs(p_std["k_op"] - float(hol_std["loss_coefficient_K"])) / float(hol_std["loss_coefficient_K"]) < 0.15


def test_new_closure_functions_analytical_limits() -> None:
    """Validate analytical values and zero-blockage limits of new @njit closures."""
    assert idelchik_grid_k(0.0) == 0.0
    assert math.isclose(idelchik_grid_k(0.25), ((math.sqrt(0.125) + 0.25) / 0.75) ** 2, rel_tol=1e-12)
    assert cigarini_donne_grid_k(1e5, 0.0) == 0.0
    assert cigarini_donne_grid_k(1e3, 0.85) == 2.0  # Upper cap
    assert ctf_paik_grid_k(1e5, 0.0) == 0.0
    assert ctf_paik_grid_k(1e5, 0.25) > 0.0

    # In et al. (2002) vaned: zero vane angle -> strictly zero vane form drag
    c_nv = in_2002_vane_grid_k_components(2e5, 0.012, 0.040, 0.20, 0.14, 0.0)
    c_mv = in_2002_vane_grid_k_components(2e5, 0.012, 0.040, 0.20, 0.14, math.radians(28.0))
    assert c_nv[3] == 0.0
    assert c_mv[3] > 0.0
    assert sum(c_mv) > sum(c_nv)


# =============================================================================
# 3. INTEGRATED SPACER GRID ANALYZER MODULE & WEB GUI API TESTS
# =============================================================================


def test_grid_analyzer_module_end_to_end_and_session_export() -> None:
    """Validate dataset, benchmarking, Pareto, regression, and export into a live PWRAssembly."""
    rows = load_spacer_grid_dataset()
    catalog = load_literature_catalog()
    assert len(rows) == 1091
    assert len(catalog) == 28

    grids = list_unique_grids(rows)
    assert len(grids) == 137
    pub = list_unique_grids(rows, data_origin="Published Literature (Extracted)")
    assert len(pub) == 33

    # Benchmark PySubchannel models against published literature
    bm_k = benchmark_models(
        filter_dataset(rows, data_origin="Published Literature (Extracted)"),
        category="Pressure Loss (K_SG)",
    )
    assert bm_k["n_points"] >= 25
    assert len(bm_k["metrics"]) >= 8

    # Pareto envelope
    par = compute_pareto_envelope(rows, axial_station=4.0)
    assert len(par["pareto"]) >= 5

    # Pure-NumPy regression
    reg = fit_grid_regression(
        rows,
        target="loss_coefficient_K",
        features=("alpha_sq", "vane_tan_phi", "reynolds_number"),
        method="Physics-Guided Coupled Correlation",
    )
    assert reg is not None
    assert reg["r2"] > 0.80

    # Grid A vs Grid B comparison
    prof_a = evaluate_grid_profile(pub[0], rows)
    prof_b = evaluate_grid_profile(pub[1], rows)
    comp = compare_grids(prof_a, prof_b)
    assert len(comp) == 12

    # Export from analyzer directly to SpacerGridSpec and run a PWRAssembly
    rec = recommend_model_for_grid(
        {"blockage_ratio_alpha": 0.22, "vane_angle_deg": 28.0, "vane_projected_area_ratio": 0.13},
        rows,
    )
    grid_spec = build_spacer_grid_spec_from_analyzer(
        {"blockage_ratio_alpha": 0.22, "vane_angle_deg": 28.0, "vane_projected_area_ratio": 0.13, "strap_height_mm": 38.5},
        z_center=0.90,
        loss_model=rec["loss_model"],
        mixing_decay_model=rec["mixing_decay_model"],
    )
    assy = PWRAssembly(
        n_rods=2,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=1.80,
        n_z=12,
        spacer_grids=(grid_spec,),
    )
    geom = assy.build_geometry()
    st, metrics = _run_bundle_single_phase(geom, mass_flux=3400.0, q_rod_w_m=18e3, n_rods=2)
    assert metrics["converged"] > 0.5
    assert np.allclose(np.sum(st.mass_flow, axis=1), float(np.sum(st.mass_flow[0, :])), rtol=1e-12)

    # YAML section export validates cleanly through SimulationInput
    sg_yaml_sec = build_spacer_grids_yaml_section(
        {"blockage_ratio_alpha": 0.20, "vane_angle_deg": 0.0, "vane_projected_area_ratio": 0.0, "has_vanes": False},
        loss_model="chun_oh_in",
        mixing_decay_model="angle_dependent",
    )
    assert sg_yaml_sec["vane_pattern"] == "none"
    assert sg_yaml_sec["vane_angle_deg"] == 0.0


def test_grid_analyzer_http_api_and_apply_to_case(tmp_path: Path) -> None:
    """Test all 5 `/api/grid-analyzer/*` HTTP routes and applying a grid to a live case."""
    server = create_server(host="127.0.0.1", port=0, workdir=tmp_path, persist_state=False)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def _get(path: str) -> dict:
        with urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post(path: str, payload: dict) -> dict:
        req = Request(
            f"http://127.0.0.1:{port}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        summary = _get("/api/grid-analyzer/summary")
        assert summary["n_rows"] == 1091
        assert summary["n_grids"] == 137
        assert summary["n_published_grids"] == 33
        assert len(summary["literature_catalog"]) == 28

        ev = _post(
            "/api/grid-analyzer/evaluate",
            {
                "grid_a": {
                    "grid_id": "LIT_NAV2011_EXP25",
                    "has_vanes": True,
                    "blockage_ratio_alpha": 0.129,
                    "vane_angle_deg": 25.0,
                    "vane_projected_area_ratio": 0.117,
                    "strap_height_mm": 40.0,
                },
                "grid_b": {
                    "grid_id": "LIT_ICONE09_00DEG",
                    "has_vanes": False,
                    "blockage_ratio_alpha": 0.125,
                    "vane_angle_deg": 0.0,
                    "vane_projected_area_ratio": 0.0,
                    "strap_height_mm": 40.0,
                },
            },
        )
        assert ev["ok"] is True
        assert ev["profile_a"]["k_op"] > ev["profile_b"]["k_op"]
        assert ev["profile_b"]["k_components"]["Form loss (vane)"] == 0.0
        assert len(ev["comparison_table"]) == 12
        assert "spacer_grids:" in ev["yaml_preview"]

        bm = _post(
            "/api/grid-analyzer/benchmark",
            {
                "data_origin": "Published Literature (Extracted)",
                "category": "Pressure Loss (K_SG)",
            },
        )
        assert bm["ok"] is True
        assert len(bm["benchmark"]["metrics"]) >= 8

        reg = _post(
            "/api/grid-analyzer/regress",
            {
                "target": "loss_coefficient_K",
                "method": "Physics-Guided Coupled Correlation",
            },
        )
        assert reg["ok"] is True
        assert reg["regression"]["r2"] > 0.80

        base_yaml = """
case:
  name: api_apply_grid
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 1.5 m
  n_z: 8
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3400.0
  t_inlet: 295 C
  q_rod_avg: 18 kW/m
fluid:
  source: analytic
fuel:
  enabled: false
"""
        applied = _post(
            "/api/grid-analyzer/apply-to-case",
            {
                "yaml": base_yaml,
                "grid_spec": {
                    "has_vanes": False,
                    "blockage_ratio_alpha": 0.20,
                    "vane_angle_deg": 0.0,
                    "vane_projected_area_ratio": 0.0,
                    "strap_height_mm": 38.0,
                    "strap_thickness_mm": 0.45,
                },
                "loss_model": "chun_oh_in",
                "mixing_decay_model": "angle_dependent",
                "preset": "uniform_mv",
                "n_grids": 3,
                "vane_pattern": "none",
            },
        )
        assert applied["ok"] is True
        assert applied["spacer_grids"]["loss_model"] == "chun_oh_in"
        assert applied["spacer_grids"]["vane_pattern"] == "none"

        # Execute the patched YAML directly through SimulationService
        run_res = _post("/api/case/run", {"yaml": applied["yaml"], "save_results": False})
        assert run_res["summary"]["converged"] is True
        assert len(run_res["geometry"]["grid_elevations_m"]) == 3
        assert run_res["summary"]["mass_conservation_rel_err"] < 1e-12
    finally:
        server.shutdown()
        server.server_close()


# =============================================================================
# 4. COUNT-FIRST WORKFLOW, END DISTANCES, HETEROGENEOUS MODELS & YAML PRESETS
# =============================================================================


def test_legacy_mid_and_k_grid_mid_removed_everywhere() -> None:
    """`legacy_mid` and `k_grid_mid` must be rejected by YAML, Python API, and absent in GUI."""
    with pytest.raises(InputValidationError, match="legacy_mid"):
        SimulationInput.from_yaml(
            """
case: {name: bad_legacy}
geometry: {type: bundle, n_rods: 2, pitch: 12.6 mm, rod_diameter: 9.5 mm, height: 1.5 m, n_z: 8}
spacer_grids: {preset: legacy_mid}
operating: {pressure_out: 15.5 MPa, mass_flux: 3500.0, t_inlet: 295 C, q_rod_avg: 18 kW/m}
fluid: {source: analytic}
fuel: {enabled: false}
"""
        )

    with pytest.raises(InputValidationError, match="k_grid_mid"):
        SimulationInput.from_yaml(
            """
case: {name: bad_k_mid}
geometry: {type: bundle, n_rods: 2, pitch: 12.6 mm, rod_diameter: 9.5 mm, height: 1.5 m, n_z: 8}
spacer_grids: {n_grids: 1, loss_model: direct, k_grid_mid: 0.85}
operating: {pressure_out: 15.5 MPa, mass_flux: 3500.0, t_inlet: 295 C, q_rod_avg: 18 kW/m}
fluid: {source: analytic}
fuel: {enabled: false}
"""
        )

    with pytest.raises(ValueError, match="legacy_mid"):
        get_standard_spacer_grid_bank("legacy_mid", 3.66)

    html_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "pysubchannel"
        / "gui"
        / "static"
        / "index.html"
    )
    html_txt = html_path.read_text(encoding="utf-8")
    assert "legacy_mid" not in html_txt
    assert "k_grid_mid" not in html_txt


def test_direct_loss_model_requires_mandatory_k_loss() -> None:
    """Choosing `loss_model: direct` without explicit `k_loss` must raise InputValidationError."""
    # 1. Uniform manual grids with direct and missing k_loss -> rejected
    with pytest.raises(InputValidationError, match="k_loss"):
        SimulationInput.from_yaml(
            """
case: {name: direct_missing_k}
geometry: {type: bundle, n_rods: 2, pitch: 12.6 mm, rod_diameter: 9.5 mm, height: 1.5 m, n_z: 8}
spacer_grids:
  n_grids: 2
  spacing_mode: uniform
  definition_mode: uniform
  loss_model: direct
operating: {pressure_out: 15.5 MPa, mass_flux: 3500.0, t_inlet: 295 C, q_rod_avg: 18 kW/m}
fluid: {source: analytic}
fuel: {enabled: false}
"""
        )

    # 2. Individual item with direct and no template/k_loss -> rejected
    with pytest.raises(InputValidationError, match="k_loss"):
        SimulationInput.from_yaml(
            """
case: {name: direct_item_missing_k}
geometry: {type: bundle, n_rods: 2, pitch: 12.6 mm, rod_diameter: 9.5 mm, height: 1.5 m, n_z: 8}
spacer_grids:
  n_grids: 2
  spacing_mode: individual
  definition_mode: individual
  items:
    - {z_center: 0.5, loss_model: chun_oh_in, grid_type: mv}
    - {z_center: 1.0, loss_model: direct, grid_type: nmv}
operating: {pressure_out: 15.5 MPa, mass_flux: 3500.0, t_inlet: 295 C, q_rod_avg: 18 kW/m}
fluid: {source: analytic}
fuel: {enabled: false}
"""
        )

    # 3. Same uniform direct WITH explicit k_loss -> succeeds and applies exact K
    sim_ok = SimulationInput.from_yaml(
        """
case: {name: direct_with_k}
geometry: {type: bundle, n_rods: 2, pitch: 12.6 mm, rod_diameter: 9.5 mm, height: 1.5 m, n_z: 10}
spacer_grids:
  n_grids: 2
  spacing_mode: uniform
  definition_mode: uniform
  loss_model: direct
  k_loss: 1.15
  vane_pattern: none
operating: {pressure_out: 15.5 MPa, mass_flux: 3500.0, t_inlet: 295 C, q_rod_avg: 18 kW/m}
fluid: {source: analytic}
fuel: {enabled: false}
"""
    )
    built = build_simulation(sim_ok)
    metrics = built.session.solve()
    assert metrics["converged"] > 0.5
    assert math.isclose(float(np.max(built.session.state.k_grid_eff)), 1.15, rel_tol=1e-12)

    # 4. Non-direct physical model without k_loss -> succeeds
    sim_phys = SimulationInput.from_yaml(
        """
case: {name: phys_without_k}
geometry: {type: bundle, n_rods: 2, pitch: 12.6 mm, rod_diameter: 9.5 mm, height: 1.5 m, n_z: 10}
spacer_grids:
  n_grids: 2
  spacing_mode: uniform
  definition_mode: uniform
  loss_model: chun_oh_in
  vane_pattern: none
operating: {pressure_out: 15.5 MPa, mass_flux: 3500.0, t_inlet: 295 C, q_rod_avg: 18 kW/m}
fluid: {source: analytic}
fuel: {enabled: false}
"""
    )
    built_p = build_simulation(sim_phys)
    assert built_p.session.solve()["converged"] > 0.5


def test_pwr_3x3_example_grid_consistency_and_zero_grid_bare_bundle(tmp_path: Path) -> None:
    """Verify the 3x3 example never reports 0 grids when 5 exist, and n_grids=0 clears all grids."""
    ex_path = Path(__file__).resolve().parents[1] / "examples" / "bundles" / "pwr_3x3.yaml"
    ex_yaml = ex_path.read_text(encoding="utf-8")

    # 1. GUI parser must faithfully report 5 spacer grids (not 0 / hidden in unmapped_blocks)
    parsed = parse_yaml_for_gui(ex_yaml)
    assert parsed["ok"] is True
    assert "spacer_grids.items" not in parsed["unmapped_blocks"]
    fs = parsed["form_state"]
    assert fs["sg_n_grids"] == 5
    assert fs["grid_loss_model"] == "direct"
    assert math.isclose(float(fs["sg_k_loss"]), 0.90, rel_tol=1e-6)

    svc = SimulationService(output_dir=tmp_path)
    res_with_grids = svc.run_yaml_text(ex_yaml, save_results=False)
    assert res_with_grids["summary"]["converged"] is True
    assert len(res_with_grids["geometry"]["grid_elevations_m"]) == 5
    assert res_with_grids["summary"]["k_loss_total_avg"] > 4.0

    # 2. Setting sg_n_grids=0 in GUI removes ALL spacer grids -> truly bare bundle
    patched_zero = patch_yaml_from_form(ex_yaml, {"mode": "bundle", "sg_n_grids": 0})
    assert patched_zero["ok"] is True
    parsed_zero = parse_yaml_for_gui(patched_zero["yaml"])
    assert parsed_zero["form_state"]["sg_n_grids"] == 0

    res_bare = svc.run_yaml_text(patched_zero["yaml"], save_results=False)
    assert res_bare["summary"]["converged"] is True
    assert res_bare["geometry"]["grid_elevations_m"] == []
    # k_loss_total_avg includes bare-rod friction (~f*L/Dh); removing 5*0.90=4.50 grids drops it by ~4.5
    assert res_bare["summary"]["k_loss_total_avg"] < res_with_grids["summary"]["k_loss_total_avg"] - 3.5
    assert res_bare["summary"]["delta_p_kPa"] < res_with_grids["summary"]["delta_p_kPa"]
    assert res_bare["summary"]["mass_conservation_rel_err"] < 1e-12
    assert res_bare["summary"]["energy_conservation_rel_err"] < 1e-11
    # Verify solver array k_grid_eff is identically zero everywhere
    built_bare = build_simulation(SimulationInput.from_yaml(patched_zero["yaml"]))
    built_bare.session.solve()
    assert float(np.max(built_bare.session.state.k_grid_eff)) == 0.0
    assert float(np.max(built_bare.session.geom.k_grid)) == 0.0

    # 3. Legacy items-only 3x3 YAML (the exact pre-fix regression case!)
    legacy_items_yaml = """
case: {name: legacy_items_3x3}
geometry: {type: bundle, n_rods: 3, pitch: 12.6 mm, rod_diameter: 9.5 mm, height: 3.66 m, n_z: 18}
spacer_grids:
  items:
    - {z_center: 0.61, k_loss: 0.90, loss_model: direct}
    - {z_center: 1.22, k_loss: 0.90, loss_model: direct}
    - {z_center: 1.83, k_loss: 0.90, loss_model: direct}
    - {z_center: 2.44, k_loss: 0.90, loss_model: direct}
    - {z_center: 3.05, k_loss: 0.90, loss_model: direct}
operating: {pressure_out: 15.5 MPa, mass_flux: 3500.0, t_inlet: 295 C, q_rod_avg: 18 kW/m}
fluid: {source: analytic}
fuel: {enabled: false}
"""
    p_leg = parse_yaml_for_gui(legacy_items_yaml)
    assert p_leg["ok"] is True
    assert p_leg["form_state"]["sg_n_grids"] == 5
    assert "spacer_grids.items" not in p_leg["unmapped_blocks"]
    cleared = patch_yaml_from_form(legacy_items_yaml, {"mode": "bundle", "sg_n_grids": 0})
    assert cleared["ok"] is True
    res_cleared = svc.run_yaml_text(cleared["yaml"], save_results=False)
    assert res_cleared["geometry"]["grid_elevations_m"] == []
    built_cl = build_simulation(SimulationInput.from_yaml(cleared["yaml"]))
    built_cl.session.solve()
    assert float(np.max(built_cl.session.state.k_grid_eff)) == 0.0


def test_count_first_uniform_spacing_with_end_distances_and_individual_spacing() -> None:
    """Validate analytical uniform spacing (including asymmetric end distances) and individual spacing."""
    # Analytical unit checks for compute_uniform_grid_positions
    assert compute_uniform_grid_positions(3.66, 0) == ()
    assert compute_uniform_grid_positions(2.0, 1) == (1.0,)
    pos_asym_1 = compute_uniform_grid_positions(
        2.0, 1, bottom_end_distance=0.4, top_end_distance=0.6
    )
    assert len(pos_asym_1) == 1 and math.isclose(pos_asym_1[0], 0.9, rel_tol=1e-12)

    pos_default_4 = compute_uniform_grid_positions(2.5, 4)
    assert np.allclose(pos_default_4, [0.5, 1.0, 1.5, 2.0], atol=1e-12)

    pos_asym_4 = compute_uniform_grid_positions(
        2.5, 4, bottom_end_distance=0.25, top_end_distance=0.45
    )
    # Span = 2.5 - 0.25 - 0.45 = 1.80 -> pitch = 1.80 / 3 = 0.60
    assert np.allclose(pos_asym_4, [0.25, 0.85, 1.45, 2.05], atol=1e-12)

    # Full simulation with asymmetric end distances
    sim_uni = SimulationInput.from_yaml(
        """
case: {name: asym_ends}
geometry: {type: bundle, n_rods: 2, pitch: 12.6 mm, rod_diameter: 9.5 mm, height: 2.5 m, n_z: 25}
spacer_grids:
  n_grids: 4
  spacing_mode: uniform
  bottom_end_distance: 0.25 m
  top_end_distance: 0.45 m
  definition_mode: uniform
  grid_type: mv
  loss_model: rehme
operating: {pressure_out: 15.5 MPa, mass_flux: 3500.0, t_inlet: 295 C, q_rod_avg: 18 kW/m}
fluid: {source: analytic}
fuel: {enabled: false}
"""
    )
    built_u = build_simulation(sim_uni)
    assert built_u.assembly is not None
    assert np.allclose(
        [g.z_center for g in built_u.assembly.spacer_grids],
        [0.25, 0.85, 1.45, 2.05],
        atol=1e-12,
    )
    assert built_u.session.solve()["converged"] > 0.5

    # Full simulation with non-uniform individual spacing
    sim_ind = SimulationInput.from_yaml(
        """
case: {name: indiv_spacing}
geometry: {type: bundle, n_rods: 2, pitch: 12.6 mm, rod_diameter: 9.5 mm, height: 2.0 m, n_z: 20}
spacer_grids:
  n_grids: 3
  spacing_mode: individual
  definition_mode: uniform
  grid_type: nmv
  loss_model: idelchik
  items:
    - {z_center: 0.20}
    - {z_center: 0.55}
    - {z_center: 1.55}
operating: {pressure_out: 15.5 MPa, mass_flux: 3500.0, t_inlet: 295 C, q_rod_avg: 18 kW/m}
fluid: {source: analytic}
fuel: {enabled: false}
"""
    )
    built_i = build_simulation(sim_ind)
    assert built_i.assembly is not None
    assert np.allclose(
        [g.z_center for g in built_i.assembly.spacer_grids],
        [0.20, 0.55, 1.55],
        atol=1e-12,
    )
    assert all(not g.has_vanes for g in built_i.assembly.spacer_grids)
    assert built_i.session.solve()["converged"] > 0.5


def test_heterogeneous_per_grid_types_and_mixed_loss_models_with_symmetry_and_conservation() -> None:
    """Single 2x2 bundle combining nmv(direct) + mv(chun_oh_in) + ifm(in_2002_vane) + simple(rehme)."""
    yaml_txt = """
case:
  name: heterogeneous_4_models
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 2.4 m
  n_z: 24
  boundary_condition: wall
spacer_grids:
  n_grids: 4
  spacing_mode: individual
  definition_mode: individual
  items:
    - z_center: 0.35 m
      grid_type: nmv
      loss_model: direct
      k_loss: 0.72
      vane_pattern: none
    - z_center: 0.95 m
      grid_type: mv
      loss_model: chun_oh_in
      strap_height: 40 mm
      strap_thickness: 0.48 mm
      vane_pattern: checkerboard_swirl
      vane_angle_deg: 28.0
      eps_vane: 0.14
    - z_center: 1.55 m
      grid_type: ifm
      loss_model: in_2002_vane
      strap_height: 15 mm
      strap_thickness: 0.35 mm
      vane_pattern: checkerboard_swirl
      vane_angle_deg: 30.0
      eps_vane: 0.12
    - z_center: 2.05 m
      grid_type: simple
      loss_model: rehme
      blockage_ratio: 0.24
      vane_pattern: none
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3500.0
  t_inlet: 295 C
  q_rod_avg: 18 kW/m
fluid:
  source: analytic
  constant_properties: true
solver:
  two_phase: false
  max_outer_iter: 200
  tol_pressure: 1e-10
  tol_enthalpy: 1e-10
fuel:
  enabled: false
"""
    sim = SimulationInput.from_yaml(yaml_txt)
    built = build_simulation(sim)
    assert built.assembly is not None
    grids = built.assembly.spacer_grids
    assert len(grids) == 4
    assert [g.grid_type for g in grids] == ["nmv", "mv", "ifm", "simple"]
    assert [g.loss_model for g in grids] == ["direct", "chun_oh_in", "in_2002_vane", "rehme"]
    assert [g.has_vanes for g in grids] == [False, True, True, False]

    geom = built.session.geom
    st = built.session.state
    metrics = built.session.solve()
    assert metrics["converged"] > 0.5

    # Exact mass & energy conservation and 2x2 corner symmetry
    m_in = float(np.sum(st.mass_flow[0, :]))
    assert np.allclose(np.sum(st.mass_flow, axis=1), m_in, rtol=1e-12)
    h_in = float(np.sum(st.mass_flow[0, :] * st.enthalpy[0, :]))
    h_out = float(np.sum(st.mass_flow[-1, :] * st.enthalpy[-1, :]))
    q_tot = float(np.sum(st.linear_power * geom.dz[:, None]))
    assert math.isclose(h_out - h_in, q_tot, rel_tol=1e-11)
    for c in (2, 6, 8):
        assert np.allclose(st.pressure[:, c], st.pressure[:, 0], rtol=1e-12)
        assert np.allclose(st.enthalpy[:, c], st.enthalpy[:, 0], rtol=1e-12)

    # Active K_grid_eff at all 4 distinct axial cells; cell of Grid 1 == exact direct k_loss 0.72
    active_cells = [n for n in range(geom.n_z) if float(np.max(st.k_grid_eff[n, :])) > 0.0]
    assert len(active_cells) == 4
    assert math.isclose(float(st.k_grid_eff[active_cells[0], 4]), 0.72, rel_tol=1e-12)
    # Cells 1, 2, 3 have distinct non-zero physical K values
    k_vals = [float(st.k_grid_eff[c, 4]) for c in active_cells]
    assert all(kv > 0.1 for kv in k_vals)
    assert len({round(kv, 3) for kv in k_vals}) == 4

    # No-vane Grid 1 generates zero downstream vane swirl before Grid 2
    assert float(np.max(np.abs(geom.vane_force_coeff[: active_cells[1], :]))) == 0.0
    # Vaned Grid 2 & Grid 3 generate positive vane swirl
    assert float(np.max(np.abs(geom.vane_force_coeff[active_cells[1] :, :]))) > 0.01

    # GUI YAML round-trip preserves heterogeneous items verbatim
    parsed = parse_yaml_for_gui(yaml_txt)
    assert parsed["ok"] is True
    fs = parsed["form_state"]
    assert fs["sg_n_grids"] == 4
    assert fs["sg_spacing_mode"] == "individual"
    assert fs["sg_definition_mode"] == "individual"
    assert [it["loss_model"] for it in fs["sg_items"]] == [
        "direct",
        "chun_oh_in",
        "in_2002_vane",
        "rehme",
    ]
    assert [it["grid_type"] for it in fs["sg_items"]] == ["nmv", "mv", "ifm", "simple"]


def test_file_backed_yaml_grid_presets_and_user_preset_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Built-in presets load from YAML folder; user presets save, load, run, and delete via API."""
    # 1. Verify built-in presets exist as individual YAML files on disk
    yaml_files = sorted(BUILTIN_GRID_PRESETS_DIR.glob("*.yaml"))
    stems = {p.stem for p in yaml_files}
    assert {"uniform_mv", "vera_17x17", "beavrs_17x17", "psbt_b5"}.issubset(stems)

    user_dir = tmp_path / "user_grid_presets"
    monkeypatch.setenv("PYSUBCHANNEL_USER_GRID_PRESETS_DIR", str(user_dir))

    db_init = SpacerGridDatabase.default(user_presets_dir=user_dir)
    for pid in ("uniform_mv", "vera_17x17", "beavrs_17x17", "psbt_b5"):
        rec = db_init.get_bank(pid)
        assert rec.source == "builtin"
        assert rec.file_path is not None and rec.file_path.is_file()

    # 2. Test HTTP API: list, save custom heterogeneous preset, simulate using it, protect built-in, delete
    server = create_server(
        host="127.0.0.1",
        port=0,
        workdir=tmp_path,
        persist_state=False,
        user_presets_dir=user_dir,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def _get(path: str) -> dict:
        with urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post(path: str, payload: dict) -> dict:
        req = Request(
            f"http://127.0.0.1:{port}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        listing = _get("/api/grid-presets")
        assert listing["ok"] is True
        ids_before = {p["id"] for p in listing["presets"]}
        assert {"uniform_mv", "vera_17x17", "beavrs_17x17", "psbt_b5"}.issubset(ids_before)

        # Save a new user preset with mixed grid types & loss models
        saved = _post(
            "/api/grid-presets/save",
            {
                "id": "my_hybrid_bank",
                "name": "My Hybrid 3-Grid Bank",
                "description": "NMV direct + MV Chun-Oh + IFM In-2002",
                "reference_height": 2.0,
                "scale_with_height": True,
                "n_grids": 3,
                "spacing_mode": "individual",
                "bottom_end_distance": 0.30,
                "top_end_distance": 0.35,
                "definition_mode": "individual",
                "decay_superposition": "max",
                "items": [
                    {
                        "name": "Bottom_NMV",
                        "z_center": 0.30,
                        "grid_type": "nmv",
                        "loss_model": "direct",
                        "k_loss": 0.78,
                        "vane_pattern": "none",
                    },
                    {
                        "name": "Mid_MV",
                        "z_center": 1.00,
                        "grid_type": "mv",
                        "loss_model": "chun_oh_in",
                        "strap_height": 0.040,
                        "strap_thickness": 0.00048,
                        "vane_pattern": "checkerboard_swirl",
                        "vane_angle_deg": 28.0,
                        "eps_vane": 0.14,
                    },
                    {
                        "name": "Upper_IFM",
                        "z_center": 1.65,
                        "grid_type": "ifm",
                        "loss_model": "in_2002_vane",
                        "strap_height": 0.015,
                        "strap_thickness": 0.00035,
                        "vane_pattern": "checkerboard_swirl",
                        "vane_angle_deg": 28.0,
                        "eps_vane": 0.12,
                    },
                ],
            },
        )
        assert saved["ok"] is True
        assert saved["preset"]["id"] == "my_hybrid_bank"
        assert saved["preset"]["source"] == "user"
        assert (user_dir / "my_hybrid_bank.yaml").is_file()

        # Verify dynamic discovery returns the new user preset
        listing2 = _get("/api/grid-presets")
        assert "my_hybrid_bank" in {p["id"] for p in listing2["presets"]}

        # Run a live simulation referencing the saved user preset by name
        yaml_using_user_preset = """
case: {name: run_user_preset}
geometry: {type: bundle, n_rods: 2, pitch: 12.6 mm, rod_diameter: 9.5 mm, height: 2.0 m, n_z: 20}
spacer_grids:
  preset: my_hybrid_bank
operating: {pressure_out: 15.5 MPa, mass_flux: 3500.0, t_inlet: 295 C, q_rod_avg: 18 kW/m}
fluid: {source: analytic}
fuel: {enabled: false}
"""
        run_res = _post("/api/case/run", {"yaml": yaml_using_user_preset, "save_results": False})
        assert run_res["summary"]["converged"] is True
        assert len(run_res["geometry"]["grid_elevations_m"]) == 3
        assert run_res["summary"]["mass_conservation_rel_err"] < 1e-12
        assert run_res["summary"]["energy_conservation_rel_err"] < 1e-11

        # Built-in preset cannot be overwritten or deleted
        with pytest.raises(HTTPError) as exc_ov:
            _post(
                "/api/grid-presets/save",
                {
                    "id": "vera_17x17",
                    "name": "Hijack",
                    "reference_height": 3.66,
                    "n_grids": 1,
                    "spacing_mode": "uniform",
                    "definition_mode": "uniform",
                    "uniform_grid": {"loss_model": "rehme"},
                },
            )
        assert exc_ov.value.code == 400

        with pytest.raises(HTTPError) as exc_del:
            _post("/api/grid-presets/delete", {"id": "vera_17x17"})
        assert exc_del.value.code == 400

        # Delete user preset -> file removed and disappears from listing
        deleted = _post("/api/grid-presets/delete", {"id": "my_hybrid_bank"})
        assert deleted["ok"] is True
        assert deleted["deleted"] == "my_hybrid_bank"
        assert not (user_dir / "my_hybrid_bank.yaml").exists()
        listing3 = _get("/api/grid-presets")
        assert "my_hybrid_bank" not in {p["id"] for p in listing3["presets"]}
    finally:
        server.shutdown()
        server.server_close()
