from __future__ import annotations

import base64
import json
import math
import threading
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pytest

from pysubchannel.backends.base import SolverConfig
from pysubchannel.closures.nozzles import blockage_loss_coefficient, spider_proximity_factor
from pysubchannel.core.builders import PWRAssembly
from pysubchannel.core.core_map import (
    CoreBypassSpec,
    LowerNozzleSpec,
    ReactorCoreBuilder,
    SpiderSpec,
    UpperNozzleSpec,
    build_beavrs_core_mask,
    build_beavrs_radial_power_map,
)
from pysubchannel.core.fuel import FuelRodSpec
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.gui.server import create_server
from pysubchannel.gui.service import SimulationService
from pysubchannel.io.examples_catalog import resolve_example_path
from pysubchannel.io.vtk_export import export_core_vtu
from pysubchannel.session import SubchannelSession


def test_nozzle_blockage_and_spider_closures_analytical() -> None:
    """Valida limites analíticos e monotonicidade dos closures @njit de bocais e aranha."""
    # Bloqueio Idelchik/Borda-Carnot: K(eps) = eps * (0.5 + eps) / (1 - eps)^2
    assert blockage_loss_coefficient(0.0) == 0.0
    assert blockage_loss_coefficient(-0.2) == 0.0
    for eps in (0.1, 0.25, 0.5, 0.75):
        expected = eps * (0.5 + eps) / ((1.0 - eps) ** 2)
        assert math.isclose(blockage_loss_coefficient(eps), expected, rel_tol=1e-13)

    # Monotonicidade e proteção numérica perto da singularidade eps -> 1
    vals = [blockage_loss_coefficient(e) for e in (0.0, 0.2, 0.4, 0.6, 0.8, 0.95)]
    assert all(vals[k + 1] > vals[k] for k in range(len(vals) - 1))
    assert math.isfinite(blockage_loss_coefficient(1.0))

    # Fator de proximidade da aranha RCCA: f(0)=0, f(1)=1, estritamente crescente
    assert spider_proximity_factor(0.0, 0.2) == 0.0
    assert spider_proximity_factor(-0.1, 0.2) == 0.0
    assert spider_proximity_factor(1.0, 0.2) == 1.0
    assert spider_proximity_factor(1.5, 0.2) == 1.0
    s_grid = [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]
    f_vals = [spider_proximity_factor(s, 0.20) for s in s_grid]
    assert all(f_vals[k + 1] > f_vals[k] for k in range(len(f_vals) - 1))
    # Concentração próxima ao bocal superior (f(0.5) < 0.5 para lam=0.20)
    assert f_vals[2] < 0.15


def test_core_pin_by_pin_matches_isolated_symmetry_bundle() -> None:
    """Núcleo 2x2 pin-by-pin uniforme sem folga/atrito de parede coincide com PWRAssembly simétrico."""
    fluid = build_analytic_pwr_table(constant_properties=False)
    assy = PWRAssembly(
        n_rods=3,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=2.0,
        n_z=10,
        boundary_condition="symmetry",
    )
    cfg_ref = SolverConfig(
        two_phase=False,
        max_outer_iter=150,
        tol_pressure=1e-10,
        tol_enthalpy=1e-10,
        linear_solver="auto",
    )
    cfg_core = SolverConfig(
        two_phase=False,
        max_outer_iter=150,
        tol_pressure=1e-10,
        tol_enthalpy=1e-10,
        linear_solver="pcg_2level",
    )

    # Referência: elemento isolado com simetria perfeita
    sess_ref = SubchannelSession.from_assembly(assy, fluid, config=cfg_ref)
    m_in_ref = 3000.0 * sess_ref.geom.area
    h_in_ref = np.full(sess_ref.geom.n_ch, 1.28e6, dtype=np.float64)
    sess_ref.set_inlet_bc(m_in_ref, h_in_ref, 15.5e6)
    q_rod_ref = np.full((assy.n_z, assy.n_rods, assy.n_rods), 18.0e3, dtype=np.float64)
    sess_ref.set_linear_power(q_rod_ref)
    m_ref = sess_ref.solve()
    assert m_ref["mass_balance_error"] < 1e-12
    assert m_ref["energy_balance_error"] < 1e-11
    assert float(np.max(np.abs(sess_ref.state.cross_flow))) < 1e-12

    # Núcleo 2x2 pin-by-pin (4 elementos, sem folga inter-elemento nem parede externa)
    core = ReactorCoreBuilder.square_minicore(
        2,
        assy,
        assembly_pitch=assy.n_rods * assy.pitch,
        symmetry="full",
        default_fidelity="pin_by_pin",
        boundary_mode="shared",
        include_baffle_wall_friction=False,
        bypass=None,
    ).build()

    total_power_w = 4.0 * float(np.sum(q_rod_ref) * (assy.height / assy.n_z))
    total_mass_flow = 4.0 * float(np.sum(m_in_ref))
    q_ch, q_rod = core.build_core_power(
        total_power_w, radial_profile="uniform", axial_profile="uniform"
    )
    m_in_core = 3000.0 * core.geometry.area
    assert math.isclose(float(np.sum(m_in_core)), total_mass_flow, rel_tol=1e-12)
    h_in_core = np.full(core.geometry.n_ch, 1.28e6, dtype=np.float64)

    sess_core = SubchannelSession.from_core(core, fluid, config=cfg_core)
    sess_core.set_core_power(q_ch, q_rod)
    sess_core.set_inlet_bc(m_in_core, h_in_core, 15.5e6)
    m_core = sess_core.solve()

    assert m_core["mass_balance_error"] < 1e-12
    assert m_core["energy_balance_error"] < 1e-11
    assert float(np.max(np.abs(sess_core.state.cross_flow))) < 1e-10
    assert math.isclose(
        float(np.mean(sess_core.state.temperature[-1, :])),
        float(np.mean(sess_ref.state.temperature[-1, :])),
        rel_tol=1e-7,
    )
    assert math.isclose(
        float(np.mean(sess_core.state.pressure_drop_total[-1, :])),
        float(np.mean(sess_ref.state.pressure_drop_total[-1, :])),
        rel_tol=1e-6,
    )


def test_core_multiscale_fidelities_boundaries_symmetry_and_3x3_consistency() -> None:
    """Valida Lumped 1ch/4ch, Zooming 2-way (shared/split), Full 3x3 pin-by-pin e simetria 1/4."""
    fluid = build_analytic_pwr_table(constant_properties=False)
    assy = PWRAssembly(
        n_rods=3,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=2.4,
        n_z=8,
        guide_tube_positions=((1, 1),),
        guide_tube_diameter=11.0e-3,
        boundary_condition="symmetry",
    )
    p_assy = assy.n_rods * assy.pitch + 1.0e-3
    power_map_3x3 = np.array(
        [
            [0.92, 0.96, 0.92],
            [0.96, 1.32, 0.96],
            [0.92, 0.96, 0.92],
        ],
        dtype=np.float64,
    )
    p_tot_w = 9.0 * 8.0 * 22.0e3 * assy.height  # ~3.8 MW (9 elementos x 8 varetas aquecidas)
    m_tot_kg_s = 14.5
    t_in_k = 565.0
    p_out_pa = 15.5e6

    cfg = SolverConfig(
        two_phase=True,
        void_model="drift_flux",
        subcooled_boiling=True,
        max_outer_iter=150,
        tol_pressure=1e-7,
        tol_enthalpy=1e-7,
        linear_solver="pcg_2level",
        inlet_bc_mode="uniform_pressure",
    )

    def _run_3x3(
        default_fidelity: str,
        zoom: tuple[tuple[int, int], ...] = (),
        boundary_mode: str = "shared",
        symmetry: str = "full",
        solve_fuel: bool = False,
    ) -> tuple[SubchannelSession, dict[str, float]]:
        core = ReactorCoreBuilder.square_minicore(
            3,
            assy,
            assembly_pitch=p_assy,
            symmetry=symmetry,
            default_fidelity=default_fidelity,
            zoom_assemblies=zoom,
            boundary_mode=boundary_mode,
            bypass=None,
        ).build()
        q_ch, q_rod = core.build_core_power(
            p_tot_w,
            is_full_core_power=True,
            radial_profile="custom",
            assembly_power_map=power_map_3x3,
            axial_profile="sine",
        )
        m_in, h_in, p_o = core.build_inlet_conditions(
            m_tot_kg_s, t_in_k, p_out_pa, fluid, is_full_core_flow=True
        )
        sess = SubchannelSession.from_core(
            core,
            fluid,
            config=cfg,
            fuel_spec=FuelRodSpec(n_fuel_rings=6, n_clad_rings=2) if solve_fuel else None,
        )
        sess.set_core_power(q_ch, q_rod)
        sess.set_inlet_bc(m_in, h_in, p_o)
        metrics = sess.solve()
        assert metrics["mass_balance_error"] < 1e-12
        assert metrics["energy_balance_error"] < 1e-11
        return sess, metrics

    # 1. Lumped 1ch (full vs quarter symmetry)
    s_1ch_full, _ = _run_3x3("lumped_1ch", symmetry="full")
    s_1ch_qtr, _ = _run_3x3("lumped_1ch", symmetry="quarter")
    assert s_1ch_full.core_model is not None and s_1ch_qtr.core_model is not None
    sum_full = {(a.ay, a.ax): a for a in s_1ch_full.core_model.summarize_by_assembly(s_1ch_full.state)}
    sum_qtr = {(a.ay, a.ax): a for a in s_1ch_qtr.core_model.summarize_by_assembly(s_1ch_qtr.state)}
    assert math.isclose(sum_full[(1, 1)].t_out_max_k, sum_qtr[(1, 1)].t_out_max_k, rel_tol=1e-6)
    assert math.isclose(sum_full[(2, 2)].t_out_max_k, sum_qtr[(2, 2)].t_out_max_k, rel_tol=1e-6)

    # 2. Lumped 4ch
    s_4ch, _ = _run_3x3("lumped_4ch")
    assert s_4ch.geom.n_ch == 9 * 4

    # 3. Zooming 2-way monolítico (shared e split) com condução de vareta + contrato Couplable
    s_zoom_shared, m_zs = _run_3x3(
        "lumped_1ch", zoom=((1, 1),), boundary_mode="shared", solve_fuel=True
    )
    s_zoom_split, _ = _run_3x3("lumped_1ch", zoom=((1, 1),), boundary_mode="split")
    assert m_zs["max_t_fuel_centerline"] > m_zs["max_t_clad_outer"] > 580.0

    # Verifica contrato CouplableThermalHydraulics + warm-start na sessão de núcleo
    neut = s_zoom_shared.get_neutronics_feedback()
    struct = s_zoom_shared.get_structural_boundary()
    sys_r = s_zoom_shared.get_system_response()
    assert neut["t_cool"].shape == (assy.n_z, s_zoom_shared.geom.n_ch)
    assert struct["t_clad_outer"].shape == (assy.n_z, s_zoom_shared.core_model.rod_topology.n_rods)  # type: ignore[union-attr]
    assert math.isclose(sys_r["total_power_w"], p_tot_w, rel_tol=1e-11)
    m_warm = s_zoom_shared.solve()
    assert m_warm["iterations"] <= m_zs["iterations"]
    assert m_warm["mass_balance_error"] < 1e-12

    # 4. Full 3x3 pin-by-pin referência
    s_pin, _ = _run_3x3("pin_by_pin", boundary_mode="shared")
    assert s_pin.core_model is not None and s_zoom_shared.core_model is not None
    assert s_zoom_split.core_model is not None

    hot_1ch = next(
        a for a in s_1ch_full.core_model.summarize_by_assembly(s_1ch_full.state)
        if (a.ay, a.ax) == (1, 1)
    )
    hot_zs = next(
        a for a in s_zoom_shared.core_model.summarize_by_assembly(s_zoom_shared.state)
        if (a.ay, a.ax) == (1, 1)
    )
    hot_zsp = next(
        a for a in s_zoom_split.core_model.summarize_by_assembly(s_zoom_split.state)
        if (a.ay, a.ax) == (1, 1)
    )
    hot_pin = next(
        a for a in s_pin.core_model.summarize_by_assembly(s_pin.state)
        if (a.ay, a.ax) == (1, 1)
    )

    # Zooming (shared e split) deve concordar estreitamente com o Full 3x3 pin-by-pin no elemento quente
    assert abs(hot_zs.t_out_max_k - hot_pin.t_out_max_k) < 1.5
    assert abs(hot_zsp.t_out_max_k - hot_pin.t_out_max_k) < 2.0
    assert abs(hot_zs.f_delta_h_max - hot_pin.f_delta_h_max) < 0.08
    # E resolve o pico local do subcanal quente acima da média grosseira 1ch (vazio, F_dH e DNBR)
    assert hot_zs.max_void > hot_1ch.max_void
    assert hot_zs.f_delta_h_max > hot_1ch.f_delta_h_max
    assert hot_zs.min_dnbr < hot_1ch.min_dnbr

    # Sem dupla contagem em summarize_by_assembly (shared boundary)
    all_pin = s_pin.core_model.summarize_by_assembly(s_pin.state)
    assert math.isclose(sum(a.power_w for a in all_pin), p_tot_w, rel_tol=1e-10)
    assert math.isclose(sum(a.mass_flow_out_kg_s for a in all_pin), m_tot_kg_s, rel_tol=1e-10)


def test_nozzles_uniform_plenum_bypass_blockages_and_spider() -> None:
    """Valida bocais inferior/superior, pleno uniforme + bypass, bloqueios parciais/totais e aranha RCCA."""
    fluid_const = build_analytic_pwr_table(constant_properties=True)
    fluid = build_analytic_pwr_table(constant_properties=False)
    assy = PWRAssembly(
        n_rods=3,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=2.0,
        n_z=8,
        guide_tube_positions=((1, 1),),
        guide_tube_diameter=11.0e-3,
        boundary_condition="symmetry",
    )

    # ---- (A) Verificação analítica da perda de carga dos bocais inferior e superior ----
    def _dp_uniform_1ch(k_in: float, k_out: float) -> tuple[float, float, float]:
        core = ReactorCoreBuilder.square_minicore(
            2,
            assy,
            default_fidelity="lumped_1ch",
            include_baffle_wall_friction=False,
            bypass=None,
            lower_nozzle=LowerNozzleSpec.create(k_base=k_in),
            upper_nozzle=UpperNozzleSpec.create(k_base=k_out),
        ).build()
        q_ch, q_rod = core.build_core_power(0.0, radial_profile="uniform", axial_profile="uniform")
        m_in, h_in, p_o = core.build_inlet_conditions(8.0, 560.0, 15.5e6, fluid_const)
        sess = SubchannelSession.from_core(
            core,
            fluid_const,
            config=SolverConfig(two_phase=False, tol_pressure=1e-10, tol_enthalpy=1e-10),
        )
        sess.set_core_power(q_ch, q_rod)
        sess.set_inlet_bc(m_in, h_in, p_o)
        m = sess.solve()
        assert m["mass_balance_error"] < 1e-12
        g_flux = float(m_in[0] / core.geometry.area[0])
        rho_val = float(sess.state.density[0, 0])
        return float(sess.state.pressure_drop_total[-1, 0]), g_flux, rho_val

    dp_base, g_val, rho_val = _dp_uniform_1ch(0.0, 0.0)
    dp_noz, _, _ = _dp_uniform_1ch(2.5, 1.8)
    expected_extra_dp = 0.5 * (2.5 + 1.8) * (g_val * g_val) / rho_val
    assert math.isclose(dp_noz - dp_base, expected_extra_dp, rel_tol=1e-5)

    # ---- (B) Pleno inferior uniforme + canal de bypass + tilt de temperatura de entrada ----
    core_byp = ReactorCoreBuilder.square_minicore(
        2,
        assy,
        default_fidelity="lumped_1ch",
        bypass=CoreBypassSpec(enabled=True, flow_fraction=0.05, gamma_heating_fraction=0.01),
        lower_nozzle=LowerNozzleSpec.create(k_base=1.8),
        upper_nozzle=UpperNozzleSpec.create(k_base=1.4),
    ).build()
    q_ch_b, q_rod_b = core_byp.build_core_power(
        1.2e6,
        radial_profile="custom",
        assembly_power_map={(0, 0): 1.20, (0, 1): 1.0, (1, 0): 1.0, (1, 1): 0.80},
    )
    m_in_b, h_in_b, p_o_b = core_byp.build_inlet_conditions(
        6.0,
        560.0,
        15.5e6,
        fluid,
        assembly_t_inlet_k={(0, 0): 564.0, (1, 1): 556.0},
    )
    sess_b = SubchannelSession.from_core(
        core_byp,
        fluid,
        config=SolverConfig(
            two_phase=False,
            inlet_bc_mode="uniform_pressure",
            tol_pressure=1e-8,
            tol_enthalpy=1e-8,
        ),
    )
    sess_b.set_core_power(q_ch_b, q_rod_b)
    sess_b.set_inlet_bc(m_in_b, h_in_b, p_o_b)
    mb = sess_b.solve()
    assert mb["mass_balance_error"] < 1e-12
    assert mb["energy_balance_error"] < 1e-11
    assert mb["res_plenum"] < 1e-7
    assert math.isclose(float(np.sum(sess_b.state.mass_flow[0, :])), 6.0, rel_tol=1e-12)
    byp_id = core_byp.bypass_channel_id
    assert byp_id is not None
    byp_frac = float(sess_b.state.mass_flow[-1, byp_id] / 6.0)
    assert 0.035 <= byp_frac <= 0.065
    # Tilt térmico de entrada refletido na temperatura de entrada e saída
    ch_hot = core_byp.get_slot(0, 0).channel_ids[0]
    ch_cold = core_byp.get_slot(1, 1).channel_ids[0]
    assert sess_b.state.temperature[0, ch_hot] > sess_b.state.temperature[0, ch_cold] + 7.0
    assert sess_b.state.temperature[-1, ch_hot] > sess_b.state.temperature[-1, ch_cold] + 7.0

    # ---- (C) Bloqueio PARCIAL e TOTAL na entrada e na saída (com redistribuição lateral) ----
    core_blk = ReactorCoreBuilder.square_minicore(
        2,
        assy,
        default_fidelity="pin_by_pin",
        boundary_mode="shared",
        bypass=None,
        lower_nozzle=LowerNozzleSpec.create(
            k_base=1.5,
            subchannel_blockage={
                (0, 0, 1, 1): 1.0,  # bloqueio TOTAL de entrada
                (0, 0, 1, 2): 0.6,  # bloqueio PARCIAL (60%) de entrada
            },
        ),
        upper_nozzle=UpperNozzleSpec.create(
            k_base=1.2,
            subchannel_blockage={
                (1, 1, 1, 1): 1.0,  # bloqueio TOTAL de saída
                (1, 1, 1, 2): 0.6,  # bloqueio PARCIAL (60%) de saída
            },
        ),
    ).build()
    assert int(np.sum(core_blk.geometry.inlet_blocked != 0)) == 1
    assert int(np.sum(core_blk.geometry.outlet_blocked != 0)) == 1
    ch_in_blk = int(np.argmax(core_blk.geometry.inlet_blocked))
    ch_out_blk = int(np.argmax(core_blk.geometry.outlet_blocked))

    q_ch_k, q_rod_k = core_blk.build_core_power(1.0e6, radial_profile="uniform", axial_profile="sine")
    m_in_k, h_in_k, p_o_k = core_blk.build_inlet_conditions(6.0, 560.0, 15.5e6, fluid)
    sess_k = SubchannelSession.from_core(
        core_blk,
        fluid,
        config=SolverConfig(
            two_phase=False,
            inlet_bc_mode="uniform_pressure",
            max_outer_iter=150,
            tol_pressure=1e-7,
            tol_enthalpy=1e-7,
            linear_solver="pcg_2level",
        ),
    )
    sess_k.set_core_power(q_ch_k, q_rod_k)
    sess_k.set_inlet_bc(m_in_k, h_in_k, p_o_k)
    mk = sess_k.solve()
    assert mk["mass_balance_error"] < 1e-12
    assert mk["energy_balance_error"] < 1e-11
    # Canal totalmente bloqueado na entrada: vazão de entrada exata 0 e recarga lateral a jusante
    assert sess_k.state.mass_flow[0, ch_in_blk] == 0.0
    assert sess_k.state.mass_flow[-1, ch_in_blk] > 0.01
    # Canal totalmente bloqueado na saída: vazão de saída exata 0 e desvio 100% lateral antes do topo
    assert sess_k.state.mass_flow[0, ch_out_blk] > 0.01
    assert abs(sess_k.state.mass_flow[-1, ch_out_blk]) < 1e-14

    # Proteção topológica: bloquear 100% da saída de todo o núcleo deve gerar ValueError
    core_bad_out = ReactorCoreBuilder.square_minicore(
        1,
        assy,
        default_fidelity="lumped_1ch",
        upper_nozzle=UpperNozzleSpec.create(assembly_blockage={(0, 0): 1.0}),
    ).build()
    m_bad, h_bad, p_bad = core_bad_out.build_inlet_conditions(2.0, 560.0, 15.5e6, fluid)
    sess_bad = SubchannelSession.from_core(core_bad_out, fluid)
    sess_bad.set_inlet_bc(m_bad, h_bad, p_bad)
    with pytest.raises(ValueError, match="saída aberta"):
        sess_bad.solve()

    # ---- (D) Sensibilidade à posição da aranha (RCCA) no bocal superior ----
    spider_flows: list[float] = []
    spider_dps: list[float] = []
    for ins in (0.0, 0.5, 1.0):
        sp = SpiderSpec.from_map(
            {(0, 0): ins},
            k_seated=3.5,
            blockage_seated=0.35,
            decay_fraction=0.25,
            spatial_mode="guide_tube_channels",
        )
        core_sp = ReactorCoreBuilder.square_minicore(
            2,
            assy,
            default_fidelity="lumped_1ch",
            zoom_assemblies=((0, 0),),
            bypass=None,
            lower_nozzle=LowerNozzleSpec.create(k_base=1.5),
            upper_nozzle=UpperNozzleSpec.create(k_base=1.2, spider=sp),
        ).build()
        q_sp, qr_sp = core_sp.build_core_power(1.0e6, radial_profile="uniform")
        m_sp, h_sp, p_sp = core_sp.build_inlet_conditions(6.0, 560.0, 15.5e6, fluid)
        sess_sp = SubchannelSession.from_core(
            core_sp,
            fluid,
            config=SolverConfig(
                two_phase=False,
                inlet_bc_mode="uniform_pressure",
                tol_pressure=1e-8,
                tol_enthalpy=1e-8,
                linear_solver="pcg_2level",
            ),
        )
        sess_sp.set_core_power(q_sp, qr_sp)
        sess_sp.set_inlet_bc(m_sp, h_sp, p_sp)
        m_res = sess_sp.solve()
        assert m_res["mass_balance_error"] < 1e-12
        assert m_res["energy_balance_error"] < 1e-11
        s00 = next(a for a in core_sp.summarize_by_assembly(sess_sp.state) if (a.ay, a.ax) == (0, 0))
        spider_flows.append(s00.mass_flow_out_kg_s)
        spider_dps.append(s00.delta_p_pa)

    # Inserção crescente da aranha aumenta ΔP e reduz vazão no elemento rodded (0,0)
    assert spider_dps[0] < spider_dps[1] < spider_dps[2]
    assert spider_flows[0] > spider_flows[1] > spider_flows[2]


def test_beavrs_quarter_core_17x17_pin_by_pin_nz12_pcg_2level_and_vtu(tmp_path: Path) -> None:
    """Caso real 1/4 de núcleo BEAVRS 17x17 pin-by-pin (n_z=12, ~14k canais, ~169k incógnitas)."""
    assert int(np.sum(build_beavrs_core_mask())) == 193
    assert build_beavrs_radial_power_map().shape == (15, 15)

    fluid = build_analytic_pwr_table(constant_properties=False)
    spider = SpiderSpec.from_map({(9, 9): 1.0}, k_seated=2.5, blockage_seated=0.25)
    core = ReactorCoreBuilder.beavrs_17x17(
        n_z=12,
        symmetry="quarter",
        default_fidelity="pin_by_pin",
        boundary_mode="shared",
        bypass=CoreBypassSpec(enabled=True, flow_fraction=0.05),
        lower_nozzle=LowerNozzleSpec.create(k_base=1.8),
        upper_nozzle=UpperNozzleSpec.create(k_base=1.4, spider=spider),
    ).build()

    assert core.n_assemblies == 56
    assert core.geometry.n_ch > 14000
    assert core.rod_topology.n_rods > 14000
    assert core.bypass_channel_id is not None

    q_ch, q_rod = core.build_core_power(
        3411e6,
        is_full_core_power=True,
        radial_profile="beavrs",
        axial_profile="sine",
    )
    m_in, h_in, p_out = core.build_inlet_conditions(
        17400.0,
        565.85,
        15.5e6,
        fluid,
        is_full_core_flow=True,
    )

    cfg = SolverConfig(
        two_phase=True,
        void_model="drift_flux",
        subcooled_boiling=True,
        inlet_bc_mode="uniform_pressure",
        linear_solver="pcg_2level",
        parallel=True,
        max_outer_iter=80,
        tol_pressure=1e-6,
        tol_enthalpy=1e-6,
    )
    sess = SubchannelSession.from_core(
        core,
        fluid,
        config=cfg,
        fuel_spec=FuelRodSpec(n_fuel_rings=6, n_clad_rings=2),
    )
    sess.set_core_power(q_ch, q_rod)
    sess.set_inlet_bc(m_in, h_in, p_out)
    metrics = sess.solve()

    assert metrics["used_direct_fallback"] == 0.0
    assert metrics["mass_balance_error"] < 1e-12
    assert metrics["energy_balance_error"] < 1e-11
    assert metrics["res_plenum"] < 1e-6
    assert metrics["max_t_fuel_centerline"] > metrics["max_t_clad_outer"] > 590.0
    assert 0.03 <= float(sess.state.mass_flow[-1, core.bypass_channel_id] / (17400.0 / 4.0)) <= 0.07

    # Integridade dos resumos por elemento (soma das frações == potência ativa do quadrante)
    summaries = core.summarize_by_assembly(sess.state, sess.fuel_state)
    assert len(summaries) == 56
    assert math.isclose(sum(a.power_w for a in summaries), 3411e6 / 4.0, rel_tol=1e-9)

    # Exportação VTK binária base64 multi-escala real (sem dependências externas)
    vtu_path = export_core_vtu(
        tmp_path / "beavrs_quarter_17x17.vtu",
        core,
        sess.state,
        binary=True,
    )
    assert vtu_path.is_file()
    assert vtu_path.stat().st_size > 100_000

    tree = ET.parse(vtu_path)
    root = tree.getroot()
    assert root.tag == "VTKFile"
    assert root.attrib.get("type") == "UnstructuredGrid"
    piece = root.find(".//Piece")
    assert piece is not None
    assert int(piece.attrib["NumberOfCells"]) == core.geometry.n_z * core.geometry.n_ch
    first_da = root.find(".//CellData/DataArray[@Name='temperature_K']")
    assert first_da is not None
    assert first_da.attrib["format"] == "binary"
    raw = base64.b64decode((first_da.text or "").strip())
    n_bytes = int.from_bytes(raw[:4], byteorder="little", signed=False)
    assert n_bytes == 8 * core.geometry.n_z * core.geometry.n_ch


def test_core_linear_solver_pyamg_and_direct_guard() -> None:
    """Valida solver opcional MIT `pyamg` vs `pcg_2level` e a trava contra explosão do spsolve."""
    pytest.importorskip("pyamg")

    fluid = build_analytic_pwr_table(constant_properties=False)
    core = ReactorCoreBuilder.beavrs_17x17(
        n_z=12,
        symmetry="quarter",
        default_fidelity="lumped_1ch",
        zoom_assemblies=((7, 8),),
        bypass=CoreBypassSpec(enabled=True, flow_fraction=0.05),
        lower_nozzle=LowerNozzleSpec.create(k_base=1.8),
        upper_nozzle=UpperNozzleSpec.create(k_base=1.4),
    ).build()
    q_ch, q_rod = core.build_core_power(
        3411e6, is_full_core_power=True, radial_profile="beavrs", axial_profile="sine"
    )
    m_in, h_in, p_out = core.build_inlet_conditions(
        17400.0, 565.85, 15.5e6, fluid, is_full_core_flow=True
    )

    # Trava de segurança do solver direto quando incógnitas > direct_solver_max_unknowns
    sess_guard = SubchannelSession.from_core(
        core,
        fluid,
        config=SolverConfig(linear_solver="direct", direct_solver_max_unknowns=100),
    )
    sess_guard.set_core_power(q_ch, q_rod)
    sess_guard.set_inlet_bc(m_in, h_in, p_out)
    with pytest.raises(ValueError, match="direct_solver_max_unknowns"):
        sess_guard.solve()

    # Compara pcg_2level vs pcg_pyamg no mesmo núcleo BEAVRS 1/4 com zooming
    results: dict[str, tuple[SubchannelSession, dict[str, float]]] = {}
    for lsol in ("pcg_2level", "pcg_pyamg"):
        cfg = SolverConfig(
            two_phase=True,
            inlet_bc_mode="uniform_pressure",
            linear_solver=lsol,
            max_outer_iter=80,
            tol_pressure=1e-7,
            tol_enthalpy=1e-7,
        )
        sess = SubchannelSession.from_core(core, fluid, config=cfg)
        sess.set_core_power(q_ch, q_rod)
        sess.set_inlet_bc(m_in, h_in, p_out)
        met = sess.solve()
        assert met["used_direct_fallback"] == 0.0
        assert met["mass_balance_error"] < 1e-12
        assert met["energy_balance_error"] < 1e-11
        results[lsol] = (sess, met)

    s_2l, _ = results["pcg_2level"]
    s_amg, _ = results["pcg_pyamg"]
    assert np.allclose(s_2l.state.temperature, s_amg.state.temperature, rtol=1e-4, atol=1e-2)
    assert np.allclose(s_2l.state.pressure, s_amg.state.pressure, rtol=1e-5, atol=10.0)
    assert np.allclose(s_2l.state.mass_flow, s_amg.state.mass_flow, rtol=1e-4, atol=1e-3)


def test_gui_core_presets_nozzles_drilldown_and_vtk(tmp_path: Path) -> None:
    """Valida exemplos de núcleo, bocais/bloqueios/aranha, drill-down HTTP e VTK binário na GUI."""
    svc = SimulationService(output_dir=tmp_path)
    mini_yaml = resolve_example_path("full_core/core_minicore_3x3_zooming").read_text(
        encoding="utf-8"
    )
    mini_yaml = (
        mini_yaml.replace("n_z: 12", "n_z: 8")
        .replace("source: auto", "source: analytic")
        .replace(
            "  nozzles:\n    lower:\n      k_base: 1.8\n    upper:\n      k_base: 1.4",
            '  nozzles:\n'
            '    lower:\n'
            '      k_base: 1.8\n'
            '      subchannel_blockage:\n'
            '        "1,1,1,1": 1.0\n'
            '        "1,1,1,2": 0.5\n'
            '    upper:\n'
            '      k_base: 1.4\n'
            '      assembly_blockage:\n'
            '        "0,0": 0.4\n'
            '      spider:\n'
            '        insertions:\n'
            '          "1,1": 0.8',
        )
    )
    res = svc.run_yaml_text(mini_yaml, save_results=False)
    assert res["meta"]["mode"] == "core"
    assert res["summary"]["mass_conservation_rel_err"] < 1e-12
    assert res["summary"]["energy_conservation_rel_err"] < 1e-11
    assert res["core"]["n_assemblies"] == 9
    assert res["core"]["drilldown"] is not None
    assert res["core"]["drilldown"]["ay"] == 1 and res["core"]["drilldown"]["ax"] == 1
    assert any(
        val == 1 for row in res["core"]["drilldown"]["inlet_blocked"] for val in row
    )

    exported = svc.export_last_vtk()
    assert len(exported["files"]) == 1
    assert Path(exported["files"][0]["path"]).is_file()

    # Servidor HTTP: bootstrap/examples + /api/case/run + /api/core/assembly drill-down
    httpd = create_server(host="127.0.0.1", port=0, workdir=tmp_path)
    port = int(httpd.server_address[1])
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"{base}/api/bootstrap") as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            assert "pyamg_available" in payload
        with urlopen(f"{base}/api/examples") as resp:
            ex_payload = json.loads(resp.read().decode("utf-8"))
            ex_ids = [item["id"] for th in ex_payload["themes"] for item in th["items"]]
            assert "full_core/core_beavrs_quarter_zooming" in ex_ids
            assert "full_core/core_minicore_3x3_zooming" in ex_ids

        beavrs_yaml = resolve_example_path("full_core/core_beavrs_quarter_zooming").read_text(
            encoding="utf-8"
        )
        beavrs_yaml = (
            beavrs_yaml.replace("source: auto", "source: analytic")
            .replace("n_z: 12", "n_z: 10")
            .replace("enabled: true", "enabled: false")
        )
        sim_req = Request(
            f"{base}/api/case/run",
            data=json.dumps({"yaml": beavrs_yaml, "save_results": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(sim_req) as resp:
            assert resp.status == 200
            sim_data = json.loads(resp.read().decode("utf-8"))
            assert sim_data["core"]["n_assemblies"] == 56
            assert sim_data["summary"]["mass_conservation_rel_err"] < 1e-12

        with urlopen(f"{base}/api/core/assembly?ay=7&ax=8") as resp:
            assert resp.status == 200
            dd = json.loads(resp.read().decode("utf-8"))
            assert dd["ay"] == 7 and dd["ax"] == 8
            assert dd["fidelity"] == "pin_by_pin"
            # (7, 8) situa-se sobre o plano de simetria horizontal y=0 em 1/4 BEAVRS -> metade em Y (9x18)
            assert dd["ny"] == 9 and dd["nx"] == 18
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3.0)
