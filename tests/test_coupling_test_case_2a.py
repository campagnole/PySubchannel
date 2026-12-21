"""Testes determinísticos para o benchmark Test Case 2A (5x5 PWR) e acoplamento pino-centrado OpenMC."""

from __future__ import annotations

import importlib.util
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pysubchannel.coupling import (
    build_constant_property_fluid_table,
    compute_pin_effective_fuel_temperature,
    evaluate_hierarchical_convergence,
    extract_pin_cell_feedback,
    map_pin_power_w_to_session,
    pysc_pin_to_openmc_lattice_rc,
)
from pysubchannel.io import SimulationInput, build_simulation
from pysubchannel.io.examples_catalog import resolve_example_path

REPO_ROOT = Path(__file__).resolve().parent.parent
TC2A_YAML = REPO_ROOT / "examples" / "multiphysics_coupling" / "test_case_2a_5x5_openmc.yaml"
TC2A_SCRIPT = REPO_ROOT / "examples" / "multiphysics_coupling" / "run_test_case_2a_openmc.py"


def _load_tc2a_script() -> Any:
    spec = importlib.util.spec_from_file_location("run_test_case_2a_openmc", TC2A_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_test_case_2a_yaml_validates_and_runs_gate2_standalone() -> None:
    """Gate 2 standalone: YAML carrega, resolve alias, conserva massa/energia e preserva simetria."""
    assert TC2A_YAML.is_file()
    assert resolve_example_path("test_case_2a") == TC2A_YAML.resolve()
    assert resolve_example_path("test_case_2a_5x5") == TC2A_YAML.resolve()

    sim = SimulationInput.from_file(TC2A_YAML)
    assert sim.case.is_example is True
    assert sim.mode == "bundle"
    assert sim.bundle is not None
    assert sim.bundle.n_rods == 5
    assert sim.bundle.boundary_condition == "symmetry"
    assert math.isclose(sim.bundle.height, 3.0, rel_tol=1.0e-12)
    assert sim.bundle.n_z == 30

    built = build_simulation(sim)
    sess = built.session
    assert sess.geom.n_ch == 36
    assert sess.geom.n_z == 30
    assert float(np.max(np.abs(sess.geom.k_grid))) == 0.0

    metrics = sess.solve()
    assert bool(metrics["converged"])
    assert metrics["mass_balance_error"] < 1.0e-12
    assert metrics["energy_balance_error"] < 1.0e-11

    # Simetria exata dos 4 cantos do feixe 5x5 em xadrez com fronteira reflexiva
    # (no xadrez com densidade variável IAPWS há cross-flow físico simétrico entre
    # canais de canto [1 pino 4%], borda [1x4%+1x2%] e internos [2x4%+2x2%]).
    t_out = sess.state.temperature[-1, :]
    corners = [t_out[0], t_out[5], t_out[30], t_out[35]]
    assert max(abs(c - corners[0]) for c in corners) < 1.0e-9
    t_grid = t_out.reshape(6, 6)
    assert np.allclose(t_grid, np.flipud(t_grid), atol=1.0e-9)
    assert np.allclose(t_grid, np.fliplr(t_grid), atol=1.0e-9)

    # Faixa térmica de saída aderente ao benchmark (Fig. 30: ~549.7–568.8 K)
    sys_r = sess.get_system_response()
    assert 563.0 <= sys_r["t_out_mixed"] <= 569.0

    # Contraste xadrez 4% vs 2% nas temperaturas do combustível
    assert sess.fuel_state is not None
    tf_eff = compute_pin_effective_fuel_temperature(sess.fuel_state, 5, formula="arnold_dannels")
    iy, ix = np.indices((5, 5))
    mask_4 = ((iy + ix) % 2) == 0
    assert float(np.mean(tf_eff[:, mask_4])) > float(np.mean(tf_eff[:, ~mask_4])) + 50.0


def test_constant_property_table8_analytical_energy_balance() -> None:
    """Tabela 8 (propriedades constantes): ΔT médio bate com Q / (m_dot * cp) em < 1e-10."""
    sim = SimulationInput.from_file(TC2A_YAML)
    fluid = build_constant_property_fluid_table(
        rho=759.85,
        cp=4899.0,
        k=0.5826,
        mu=9.177e-5,
        t_ref=540.0,
        h_ref=1.1671e6,
    )
    built = build_simulation(sim, fluid_table=fluid, fluid_source_label="constant_table8")
    sess = built.session
    metrics = sess.solve()
    assert bool(metrics["converged"])
    assert metrics["mass_balance_error"] < 1.0e-12
    assert metrics["energy_balance_error"] < 1.0e-11

    sys_r = sess.get_system_response()
    dt_sim = sys_r["t_out_mixed"] - 540.0
    dt_ana = 1.25e6 / (sys_r["mass_flow_total"] * 4899.0)
    rel_err = abs(dt_sim - dt_ana) / dt_ana
    assert rel_err < 1.0e-10


def test_pin_cell_feedback_quadrant_averaging_and_arnold_dannels() -> None:
    """Valida inversão Y do RectLattice, Arnold & Dannels e médias por quadrante/refletor."""
    assert pysc_pin_to_openmc_lattice_rc(0, 0, 5) == (4, 0)
    assert pysc_pin_to_openmc_lattice_rc(4, 2, 5) == (0, 2)
    assert pysc_pin_to_openmc_lattice_rc(2, 4, 5) == (2, 4)
    with pytest.raises(ValueError):
        pysc_pin_to_openmc_lattice_rc(5, 0, 5)

    sim = SimulationInput.from_file(TC2A_YAML)
    fluid = build_constant_property_fluid_table(759.85, 4899.0, 0.5826, 9.177e-5)
    built = build_simulation(sim, fluid_table=fluid, fluid_source_label="constant_table8")
    sess = built.session
    sess.solve()
    assert sess.fuel_state is not None

    tf_ad = compute_pin_effective_fuel_temperature(sess.fuel_state, 5, formula="arnold_dannels")
    tf_rw = compute_pin_effective_fuel_temperature(sess.fuel_state, 5, formula="rowlands")
    tf_va = compute_pin_effective_fuel_temperature(sess.fuel_state, 5, formula="volume_avg")
    t_s = sess.fuel_state.t_fuel_surface.reshape(30, 5, 5)
    t_c = sess.fuel_state.t_fuel_centerline.reshape(30, 5, 5)
    assert np.allclose(tf_ad, t_s + 0.35 * (t_c - t_s), rtol=1.0e-13, atol=1.0e-12)
    assert np.allclose(tf_rw, (5.0 / 9.0) * t_s + (4.0 / 9.0) * t_c, rtol=1.0e-13, atol=1.0e-12)
    assert np.all(tf_ad < tf_rw)
    assert np.all(tf_va > t_s)

    # Força estado assimétrico conhecido por fluxo mássico G no subcanal (iy=0, ix=0)
    # -> afeta apenas o pino (ry=0, rx=0), pois cada quadrante de interseção tem área A_ov igual
    sess.state.density[:, :] = 760.0
    sess.state.temperature[:, :] = 550.0
    sess.state.mass_flow[:, :] = 1000.0 * sess.geom.area[None, :]
    sess.state.density[:, 0] = 720.0
    sess.state.temperature[:, 0] = 590.0
    sess.state.mass_flow[:, 0] = 3000.0 * sess.geom.area[0]

    fb = extract_pin_cell_feedback(sess, doppler_formula="arnold_dannels")
    assert fb.t_fuel_eff_k.shape == (30, 5, 5)
    assert fb.t_cool_k.shape == (30, 5, 5)
    assert fb.rho_cool_kg_m3.shape == (30, 5, 5)

    # Pino (0, 0): 4 quadrantes iguais -> rho médio = (720 + 3*760)/4 = 750.0
    assert np.allclose(fb.rho_cool_kg_m3[:, 0, 0], 750.0, rtol=1.0e-12)
    # T média ponderada por m_ov = A_ov * G: (3*590 + 3*1*550) / (3 + 3) = 570.0
    assert np.allclose(fb.t_cool_k[:, 0, 0], 570.0, rtol=1.0e-12)
    # Pino distante (4, 4) não é afetado
    assert np.allclose(fb.rho_cool_kg_m3[:, 4, 4], 760.0, rtol=1.0e-12)
    assert np.allclose(fb.t_cool_k[:, 4, 4], 550.0, rtol=1.0e-12)
    # Refletor de entrada/saída reflete média mássica de T e média em área de rho
    area_tot = float(np.sum(sess.geom.area))
    m0 = float(sess.state.mass_flow[-1, 0])
    m_rest = float(np.sum(sess.state.mass_flow[-1, 1:]))
    rho_expected = (720.0 * sess.geom.area[0] + 760.0 * (area_tot - sess.geom.area[0])) / area_tot
    t_expected = (590.0 * m0 + 550.0 * m_rest) / (m0 + m_rest)
    assert math.isclose(fb.rho_cool_inlet_kg_m3, rho_expected, rel_tol=1.0e-12)
    assert math.isclose(fb.t_cool_outlet_k, t_expected, rel_tol=1.0e-12)


def test_map_pin_power_preserves_checkerboard_and_conservation() -> None:
    """Potência 3D pino-a-pino conserva energia (< 1e-13) e preserva razão exata 4%/2%."""
    sim = SimulationInput.from_file(TC2A_YAML)
    fluid = build_constant_property_fluid_table(759.85, 4899.0, 0.5826, 9.177e-5)
    built = build_simulation(sim, fluid_table=fluid, fluid_source_label="constant_table8")
    sess = built.session

    iy, ix = np.indices((5, 5))
    mask_4 = ((iy + ix) % 2) == 0
    rad = np.where(mask_4, 2.0, 1.0)
    z_mc = np.linspace(0.20, 3.20, 16, dtype=np.float64)  # malha distinta: 15 -> 30
    dz_mc = np.diff(z_mc)
    p_mc = dz_mc[:, None, None] * rad[None, :, :]
    p_mc *= 1.25e6 / float(np.sum(p_mc))

    q_rod, err = map_pin_power_w_to_session(sess, p_mc, z_edges_openmc_m=z_mc, conservation_tol=1.0e-12)
    assert err < 1.0e-13
    assert q_rod.shape == (30, 5, 5)
    # Razão exata 2.0 preservada em cada plano (regressão contra diluição canal->pino)
    ratio = float(np.mean(q_rod[:, mask_4]) / np.mean(q_rod[:, ~mask_4]))
    assert math.isclose(ratio, 2.0, rel_tol=1.0e-12)

    sess.solve()
    assert sess.fuel_state is not None
    tc = sess.fuel_state.t_fuel_centerline.reshape(30, 5, 5)
    dt_4 = float(np.mean(tc[:, mask_4])) - 555.0
    dt_2 = float(np.mean(tc[:, ~mask_4])) - 555.0
    assert dt_4 > 1.7 * dt_2


def test_hierarchical_convergence_three_tiers() -> None:
    """Valida critérios Tier 1 (Δk_eff), Tier 2 (RMS campos) e Tier 3 (piso ruído MC)."""
    p_prev = np.full((10, 5, 5), 1000.0)
    p_curr_small = p_prev * 1.0005  # RMS(S) ~ 0 (renormaliza)
    p_curr_tilt = p_prev.copy()
    p_curr_tilt[:5] *= 1.003
    p_curr_tilt[5:] *= 0.997  # RMS(S) = 0.003
    tf0 = np.full((10, 5, 5), 750.0)
    tc0 = np.full((10, 5, 5), 555.0)
    rh0 = np.full((10, 5, 5), 760.0)

    rep_ok = evaluate_hierarchical_convergence(
        p_curr_w=p_curr_small,
        p_prev_w=p_prev,
        p_std_w=np.full_like(p_prev, 1.0),
        t_fuel_curr=tf0 + 0.1,
        t_fuel_prev=tf0,
        t_cool_curr=tc0 + 0.02,
        t_cool_prev=tc0,
        rho_curr=rh0 + 0.1,
        rho_prev=rh0,
        k_eff_curr=1.17262,
        k_eff_prev=1.17260,
        k_eff_std=1.0e-4,
    )
    assert rep_ok.tier1_ok and rep_ok.tier2_ok and rep_ok.converged

    # Tier 3: RMS(S)=0.003 > tol_rms_s=0.001, mas <= RMS(U)=0.005 -> converge pelo piso MC
    rep_mc = evaluate_hierarchical_convergence(
        p_curr_w=p_curr_tilt,
        p_prev_w=p_prev,
        p_std_w=np.full_like(p_prev, 5.0),
        t_fuel_curr=tf0 + 0.1,
        t_fuel_prev=tf0,
        t_cool_curr=tc0 + 0.02,
        t_cool_prev=tc0,
        rho_curr=rh0 + 0.1,
        rho_prev=rh0,
        k_eff_curr=1.17265,
        k_eff_prev=1.17260,
        k_eff_std=2.0e-4,
        tol_rms_s=1.0e-3,
        use_mc_noise_floor=True,
    )
    assert rep_mc.tier3_noise_floor_ok and rep_mc.converged

    # Falha Tier 2 quando T_fuel varia demais
    rep_bad = evaluate_hierarchical_convergence(
        p_curr_w=p_curr_small,
        p_prev_w=p_prev,
        p_std_w=np.full_like(p_prev, 5.0),
        t_fuel_curr=tf0 + 5.0,
        t_fuel_prev=tf0,
        t_cool_curr=tc0,
        t_cool_prev=tc0,
        rho_curr=rh0,
        rho_prev=rh0,
        k_eff_curr=1.17260,
        k_eff_prev=1.17260,
    )
    assert not rep_bad.tier2_ok and not rep_bad.converged


def test_openmc_xml_patching_respects_lattice_y_flip(tmp_path: Path) -> None:
    """Atualização de `materials.xml` mapeia `ry=0` (-y) em `r=N-1` e `ry=N-1` (+y) em `r=0`."""
    mod = _load_tc2a_script()
    n_z, n_pins = 2, 3
    fuel_ids_ry_rx = [[[0] * n_pins for _ in range(n_pins)] for _ in range(n_z)]
    cool_ids_ry_rx = [[[0] * n_pins for _ in range(n_pins)] for _ in range(n_z)]
    mat_elems: list[str] = []
    next_id = 1
    lattice_fuel_id: dict[tuple[int, int, int], int] = {}
    for k in range(n_z):
        for r in range(n_pins):
            ry = (n_pins - 1) - r
            for c in range(n_pins):
                rx = c
                fid = next_id
                cid = next_id + 1
                next_id += 2
                fuel_ids_ry_rx[k][ry][rx] = fid
                cool_ids_ry_rx[k][ry][rx] = cid
                lattice_fuel_id[(k, r, c)] = fid
                mat_elems.append(f'<material id="{fid}" temperature="600.0"/>')
                mat_elems.append(f'<material id="{cid}" temperature="540.0"><density value="0.76" units="g/cm3"/></material>')
    bot_id, top_id, out_id = next_id, next_id + 1, next_id + 2
    for mid in (bot_id, top_id, out_id):
        mat_elems.append(f'<material id="{mid}" temperature="540.0"><density value="0.76" units="g/cm3"/></material>')

    xml_path = tmp_path / "materials.xml"
    xml_path.write_text('<?xml version="1.0"?><materials>' + "".join(mat_elems) + "</materials>", encoding="utf-8")
    mat_map = {
        "fuel_ids": fuel_ids_ry_rx,
        "cool_ids": cool_ids_ry_rx,
        "bottom_reflector_id": bot_id,
        "top_reflector_id": top_id,
        "outer_coolant_id": out_id,
    }

    tf = np.full((n_z, n_pins, n_pins), 650.0)
    tf[:, 0, 0] = 710.0  # -y (ry=0) -> deve ir para r = n_pins - 1 = 2
    tf[:, 2, 0] = 920.0  # +y (ry=2) -> deve ir para r = 0
    tc = np.full((n_z, n_pins, n_pins), 555.0)
    rho = np.full((n_z, n_pins, n_pins), 740.0)

    mod.update_test_case_2a_materials_xml(
        xml_path,
        mat_map,
        t_fuel_eff_k=tf,
        t_cool_k=tc,
        rho_cool_kg_m3=rho,
        t_cool_inlet_k=540.0,
        rho_cool_inlet_kg_m3=786.0,
        t_cool_outlet_k=566.5,
        rho_cool_outlet_kg_m3=740.0,
    )
    root = ET.parse(xml_path).getroot()
    by_id = {int(el.attrib["id"]): el for el in root.findall("material")}

    # r=0 (+y) recebe ry=2 (920 K); r=2 (-y) recebe ry=0 (710 K)
    assert math.isclose(float(by_id[lattice_fuel_id[(0, 0, 0)]].attrib["temperature"]), 920.0, abs_tol=1e-3)
    assert math.isclose(float(by_id[lattice_fuel_id[(0, 2, 0)]].attrib["temperature"]), 710.0, abs_tol=1e-3)
    assert math.isclose(float(by_id[bot_id].attrib["temperature"]), 540.0, abs_tol=1e-3)
    assert math.isclose(float(by_id[top_id].attrib["temperature"]), 566.5, abs_tol=1e-3)
    bot_dens = by_id[bot_id].find("density")
    assert bot_dens is not None
    assert math.isclose(float(bot_dens.attrib["value"]), 0.786, abs_tol=1e-6)


def test_run_test_case_2a_script_surrogate_end_to_end(tmp_path: Path) -> None:
    """Execução completa do script acoplado em modo surrogate gera todos os artefatos e converge."""
    mod = _load_tc2a_script()
    summary = mod.run_coupled_test_case_2a(
        input_yaml=TC2A_YAML,
        run_dir=tmp_path,
        openmc_backend="surrogate",
        fluid_mode="constant",
        max_iterations=12,
        omega=0.5,
        relax_scheme="picard",
        verbose=False,
    )
    assert summary["converged"] is True
    assert summary["mass_balance_error"] < 1.0e-12
    assert summary["energy_balance_error"] < 1.0e-11
    assert summary["t_fuel_eff_4pct_avg_k"] > summary["t_fuel_eff_2pct_avg_k"] + 50.0
    assert summary["power_ratio_4pct_to_2pct"] > 1.5
    assert summary["z_peak_4pct_global_m"] < 1.70

    for rel in (
        "coupling_history.csv",
        "coupling_summary.json",
        "coupled_fields_3d.npz",
        "test_case_2a_RES/checkpoint.npz",
        "test_case_2a_RES/manifest.json",
        "test_case_2a_RES/gui_result.json",
        "test_case_2a_RES/coupling_history.csv",
        "test_case_2a_RES/coupling_summary.json",
        "test_case_2a_RES/coupled_fields_3d.npz",
        "test_case_2a_RES/test_case_2a_summary.json",
        "test_case_2a_RES/test_case_2a_outlet.csv",
        "test_case_2a_RES/test_case_2a_axial_hot.csv",
        "test_case_2a_RES/test_case_2a_axial_profiles.csv",
        "test_case_2a_RES/test_case_2a_pins_3d.csv",
        "test_case_2a_RES/test_case_2a_subchannels_3d.csv",
        "test_case_2a_RES/vtk/test_case_2a_subchannels.vtu",
        "test_case_2a_RES/vtk/test_case_2a_fuel_rods.vtu",
        "test_case_2a_RES/vtk/test_case_2a_paraview.vtm",
    ):
        assert (tmp_path / rel).is_file(), f"Artefato ausente: {rel}"

    # Verifica campos extras no VTU das varetas e contagem de linhas nos CSVs 3D/axiais
    import csv

    rod_vtu_txt = (tmp_path / "test_case_2a_RES/vtk/test_case_2a_fuel_rods.vtu").read_text(encoding="utf-8")
    for arr_name in ("pin_power_W", "t_fuel_eff_K", "enrichment_wt_pct"):
        assert f'Name="{arr_name}"' in rod_vtu_txt

    with (tmp_path / "test_case_2a_RES/test_case_2a_axial_profiles.csv").open(encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == 30
    with (tmp_path / "test_case_2a_RES/test_case_2a_pins_3d.csv").open(encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == 30 * 25
    with (tmp_path / "test_case_2a_RES/test_case_2a_subchannels_3d.csv").open(encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == 30 * 36
    with (tmp_path / "test_case_2a_RES/test_case_2a_outlet.csv").open(encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == 36

    loaded = json.loads((tmp_path / "coupling_summary.json").read_text(encoding="utf-8"))
    assert loaded["converged"] is True

    # Carregamento na GUI (inclusive passando a pasta pai E sem gui_result.json)
    from pysubchannel.gui.service import SimulationService

    svc = SimulationService(workdir=tmp_path, persist_state=False)
    gui_loaded = svc.load_result_dir(tmp_path)
    assert gui_loaded["ok"] is True
    assert gui_loaded["result"]["coupling"]["k_eff"] == pytest.approx(summary["k_eff"], rel=1e-9)
    assert len(gui_loaded["result"]["coupling"]["history"]) == summary["iterations"]
    assert any(a["filename"].endswith(".vtm") for a in gui_loaded["result"]["meta"]["artifacts"])

    (tmp_path / "test_case_2a_RES/gui_result.json").unlink()
    rebuilt = svc.load_result_dir(tmp_path / "test_case_2a_RES")
    assert rebuilt["ok"] is True
    assert rebuilt["result"]["summary"]["converged"] is True
    assert rebuilt["result"]["fuel"] is not None
    assert rebuilt["result"]["coupling"]["k_eff"] == pytest.approx(summary["k_eff"], rel=1e-9)
