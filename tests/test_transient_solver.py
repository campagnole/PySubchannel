from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from pysubchannel.backends.base import SolverConfig
from pysubchannel.core.builders import PWRAssembly, build_pwr_square_bundle
from pysubchannel.core.core_map import (
    LowerNozzleSpec,
    ReactorCoreBuilder,
    SpiderSpec,
    UpperNozzleSpec,
)
from pysubchannel.core.fuel import FuelRodSpec
from pysubchannel.core.kinetics import DecayHeatSpec, KineticsSpec, PointKineticsSpec
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.session import SessionCheckpoint, SubchannelSession


def _make_2x2_session(
    *,
    constant_props: bool = False,
    two_phase: bool = False,
    fuel_spec: FuelRodSpec | None = None,
    kinetics_spec: KineticsSpec | None = None,
    config: SolverConfig | None = None,
    n_z: int = 8,
    power_w_m: float = 15000.0,
    m_ch: float = 0.30,
    h_in: float = 1.30e6,
    p_out: float = 15.5e6,
) -> SubchannelSession:
    geom = build_pwr_square_bundle(
        n_rods=2,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=1.6,
        n_z=n_z,
        boundary_condition="symmetry",
    )
    fluid = build_analytic_pwr_table(constant_properties=constant_props)
    cfg = config if config is not None else SolverConfig(
        two_phase=two_phase, tol_pressure=1e-8, tol_enthalpy=1e-8
    )
    sess = SubchannelSession(
        geom,
        fluid,
        config=cfg,
        fuel_spec=fuel_spec,
        n_rods_side=2,
        kinetics_spec=kinetics_spec,
    )
    sess.set_linear_power(np.full((n_z, 2, 2), power_w_m, dtype=np.float64))
    m_in = (m_ch * geom.n_ch) * (geom.area / float(np.sum(geom.area)))
    sess.set_inlet_bc(m_in, np.full(geom.n_ch, h_in), p_out)
    return sess


def test_transient_steady_invariance_and_symmetry_2x2() -> None:
    # 1. Sem vareta: invariância exata (< 1e-9 relativo) contra o solver estacionário
    cfg_tight = SolverConfig(two_phase=False, tol_pressure=1e-10, tol_enthalpy=1e-10)
    sess_nf = _make_2x2_session(two_phase=False, fuel_spec=None, config=cfg_tight)
    sess_nf.solve(dt=None)
    p0_nf = sess_nf.state.pressure.copy()
    h0_nf = sess_nf.state.enthalpy.copy()
    m0_nf = sess_nf.state.mass_flow.copy()
    ss_w_max_nf = float(np.max(np.abs(sess_nf.state.cross_flow)))
    for _ in range(3):
        met = sess_nf.solve(dt=0.25)
        assert met["converged"] == 1.0
        assert met["mass_balance_error"] < 1e-12
        assert met["energy_balance_error"] < 1e-11
        w_max = float(np.max(np.abs(sess_nf.state.cross_flow)))
        assert w_max < 1e-11
        assert w_max <= max(1e-12, 2.0 * ss_w_max_nf)
    assert float(np.max(np.abs(sess_nf.state.pressure - p0_nf))) / 15.5e6 < 1e-9
    assert float(np.max(np.abs(sess_nf.state.enthalpy - h0_nf))) / 1.3e6 < 1e-9
    assert float(np.max(np.abs(sess_nf.state.mass_flow - m0_nf))) / 0.3 < 1e-9

    # Pequena rampa de potência simétrica preserva simetria 2x2
    sess_nf.set_linear_power(np.full((8, 2, 2), 18000.0, dtype=np.float64))
    met_ramp = sess_nf.solve(dt=0.25)
    assert met_ramp["converged"] == 1.0
    assert float(np.max(np.abs(sess_nf.state.cross_flow))) < 1e-11

    # 2. Com vareta acoplada: simetria exata (< 1e-11), conservação exata e estacionaridade
    sess = _make_2x2_session(
        two_phase=False,
        fuel_spec=FuelRodSpec(n_fuel_rings=6, n_clad_rings=3),
        config=cfg_tight,
    )
    sess.solve(dt=None)
    p0 = sess.state.pressure.copy()
    h0 = sess.state.enthalpy.copy()
    m0 = sess.state.mass_flow.copy()
    t0 = sess.fuel_state.t_clad_outer.copy() if sess.fuel_state is not None else None
    ss_w_max = float(np.max(np.abs(sess.state.cross_flow)))

    for _ in range(3):
        met = sess.solve(dt=0.25)
        assert met["converged"] == 1.0
        assert met["mass_balance_error"] < 1e-12
        assert met["energy_balance_error"] < 1e-11
        w_max = float(np.max(np.abs(sess.state.cross_flow)))
        assert w_max < 1e-11
        assert w_max <= max(1e-12, 2.0 * ss_w_max)

    assert float(np.max(np.abs(sess.state.pressure - p0))) / 15.5e6 < 1e-5
    assert float(np.max(np.abs(sess.state.enthalpy - h0))) / 1.3e6 < 5e-4
    assert float(np.max(np.abs(sess.state.mass_flow - m0))) / 0.3 < 1e-5
    assert t0 is not None and sess.fuel_state is not None
    assert float(np.max(np.abs(sess.fuel_state.t_clad_outer - t0))) < 0.25


def test_transient_analytic_1d_step_power_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    sess = _make_2x2_session(constant_props=True, two_phase=False, n_z=10, power_w_m=10000.0)
    sess.solve(dt=None)
    cp_mem = sess.save_checkpoint()
    npz_path = cp_mem.save_npz(tmp_path / "ckpt_test.npz")
    cp_disk = SessionCheckpoint.load_npz(npz_path)

    # Degrau de potencia 10 -> 20 kW/m; com propriedades constantes, h_out sobe monotonicamente
    q_step = np.full((10, 2, 2), 20000.0, dtype=np.float64)
    sess.set_linear_power(q_step)
    h_prev = float(np.mean(sess.state.enthalpy[-1, :]))
    for _ in range(10):
        met = sess.solve(dt=0.1)
        assert met["converged"] == 1.0
        assert met["mass_balance_error"] < 1e-12
        assert met["energy_balance_error"] < 1e-11
        h_curr = float(np.mean(sess.state.enthalpy[-1, :]))
        assert h_curr >= h_prev - 1e-9
        h_prev = h_curr

    # Confere contra solucao estacionaria assintotica (dH_tot = q'*H/m)
    sess_ss = _make_2x2_session(constant_props=True, two_phase=False, n_z=10, power_w_m=20000.0)
    sess_ss.solve(dt=None)
    h_ss = float(np.mean(sess_ss.state.enthalpy[-1, :]))
    assert abs(h_prev - h_ss) < 0.05 * (h_ss - 1.30e6)

    # Verifica rollback bit-a-bit via memoria e disco (.npz)
    sess.restore_checkpoint(cp_disk)
    assert sess.time == cp_mem.time
    assert np.array_equal(sess.state.enthalpy, cp_mem.state.enthalpy)
    assert np.array_equal(sess.state.pressure, cp_mem.state.pressure)
    assert np.array_equal(sess.state.mass_flow, cp_mem.state.mass_flow)


def test_transient_cold_start_warning_and_two_phase_depressurization() -> None:
    sess = _make_2x2_session(
        two_phase=True,
        fuel_spec=FuelRodSpec(n_fuel_rings=6, n_clad_rings=3),
        power_w_m=22000.0,
        m_ch=0.22,
        h_in=1.50e6,
        p_out=15.5e6,
    )
    with pytest.warns(UserWarning, match="estado frio"):
        met0 = sess.solve(dt=0.2)
    assert met0["auto_initialized_steady"] == 1.0
    assert met0["converged"] == 1.0

    # Despressurizacao suave: 15.5 -> 14.5 MPa em 5 passos (gera flashing bifasico)
    v0 = float(np.max(sess.state.void_fraction))
    for k in range(1, 6):
        p_cur = 15.5e6 - 0.2e6 * k
        sess.set_inlet_bc(np.full(sess.geom.n_ch, 0.22), np.full(sess.geom.n_ch, 1.50e6), p_cur)
        met = sess.solve(dt=0.2)
        assert met["converged"] == 1.0
        assert met["mass_balance_error"] < 1e-12
        assert met["energy_balance_error"] < 1e-11
    assert float(np.max(sess.state.void_fraction)) >= v0


def test_transient_pke_ria_and_scram_decay_heat_coupled() -> None:
    # 1. RIA autolimitado por feedback Doppler negativo (alpha_D < 0)
    kin_ria = KineticsSpec(
        pke=PointKineticsSpec(
            enabled=True,
            preset="u235_thermal_keepin",
            alpha_doppler=-3.0e-5,
            alpha_moderator=-1.0e-4,
        )
    )
    sess_ria = _make_2x2_session(
        two_phase=False,
        fuel_spec=FuelRodSpec(n_fuel_rings=6, n_clad_rings=3),
        kinetics_spec=kin_ria,
        power_w_m=15000.0,
    )
    m0_ria = sess_ria.solve(dt=None)
    p0_ria = float(m0_ria["power_total_w"])
    sess_ria.set_reactivity_external(2.0e-3)  # +200 pcm
    powers = []
    for _ in range(12):
        m = sess_ria.solve(dt=0.1)
        assert m["converged"] == 1.0
        assert m["mass_balance_error"] < 1e-12
        assert m["energy_balance_error"] < 1e-11
        powers.append(m["power_total_w"])
    assert max(powers) > p0_ria
    assert powers[-1] < powers[0]  # feedback Doppler autolimitando a excursão
    assert math.isfinite(powers[-1])
    assert sess_ria.kinetics_state is not None
    assert sess_ria.kinetics_state.reactivity_total < 2.0e-3  # Feedback Doppler atuou

    # 2. SCRAM com calor de decaimento ANSI/ANS-5.1: potencia imediata -> 0, total > 0
    kin_scr = KineticsSpec(
        decay_heat=DecayHeatSpec(
            enabled=True,
            preset="ans51_1979_u235_thermal",
            operating_time_s=math.inf,
            include_actinides=False,
        )
    )
    sess_scr = _make_2x2_session(
        two_phase=False,
        fuel_spec=FuelRodSpec(n_fuel_rings=6, n_clad_rings=3),
        kinetics_spec=kin_scr,
        power_w_m=18000.0,
    )
    m0 = sess_scr.solve(dt=None)
    p0 = m0["power_total_w"]
    sess_scr.set_fission_power_factor(0.0)
    m1 = sess_scr.solve(dt=1.0)
    assert m1["converged"] == 1.0
    assert m1["power_imm_w"] == 0.0
    assert 0.04 * p0 < m1["power_decay_w"] < 0.09 * p0
    # Inercia termica: potencia transferida ao fluido > calor gerado no passo pos-SCRAM
    assert m1["power_wall_to_fluid_w"] > m1["power_total_w"]


def test_transient_multiscale_solvers_and_dynamic_spider() -> None:
    assy = PWRAssembly(
        n_rods=3,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=1.2,
        n_z=6,
    )
    core = ReactorCoreBuilder(
        assembly=assy,
        core_mask=np.ones((2, 2), dtype=bool),
        name="mini_2x2_trans",
        default_fidelity="lumped_4ch",
        lower_nozzle=LowerNozzleSpec(k_base=1.0),
        upper_nozzle=UpperNozzleSpec(
            k_base=1.0,
            spider=SpiderSpec(
                default_insertion=0.0,
                k_seated=8.0,
                blockage_seated=0.0,
                spatial_mode="uniform",
            ),
        ),
    ).build()
    fluid = build_analytic_pwr_table()
    q_ch = np.full((core.geometry.n_z, core.geometry.n_ch), 12000.0, dtype=np.float64)
    m_in = np.full(core.geometry.n_ch, 0.80, dtype=np.float64)
    h_in = np.full(core.geometry.n_ch, 1.30e6, dtype=np.float64)

    ref_h = None
    for solver_name in ("direct", "pcg_ssor", "pcg_2level"):
        cfg = SolverConfig(
            two_phase=False,
            linear_solver=solver_name,
            inlet_bc_mode="uniform_pressure",
            tol_pressure=1e-7,
            tol_enthalpy=1e-7,
        )
        sess = SubchannelSession.from_core(core, fluid, config=cfg)
        sess.set_core_power(q_ch)
        sess.set_inlet_bc(m_in, h_in, 15.5e6)
        sess.solve(dt=None)
        dp_aro = sess.get_system_response()["delta_p_core"]
        sess.set_spider_insertion(1.0)
        m = sess.solve(dt=0.25)
        assert m["converged"] == 1.0
        assert m["mass_balance_error"] < 1e-12
        assert m["energy_balance_error"] < 1e-11
        dp_ari = sess.get_system_response()["delta_p_core"]
        assert dp_ari > dp_aro
        if ref_h is None:
            ref_h = sess.state.enthalpy.copy()
        else:
            assert float(np.max(np.abs(sess.state.enthalpy - ref_h))) / 1.3e6 < 1e-7


def test_transient_envelope_guards_and_rollback() -> None:
    from pysubchannel.backends.numba_cpu import _check_transient_envelope_kernel

    # 1. Vapor superaquecido (h > h_g) dispara ValueError e faz rollback limpo
    cfg_no_sub = SolverConfig(
        two_phase=True,
        transient_auto_substep=False,
        tol_pressure=1e-7,
        tol_enthalpy=1e-7,
    )
    sess = _make_2x2_session(
        two_phase=True,
        fuel_spec=FuelRodSpec(n_fuel_rings=4, n_clad_rings=2),
        config=cfg_no_sub,
        n_z=6,
        power_w_m=20000.0,
        m_ch=0.15,
        h_in=1.50e6,
        p_out=15.5e6,
    )
    sess.solve(dt=None)
    cp = sess.save_checkpoint()
    sess.set_linear_power(np.full((6, 2, 2), 2.0e6, dtype=np.float64))
    with pytest.raises(ValueError, match="Vapor superaquecido"):
        sess.solve(dt=2.0)
    assert sess.time == cp.time
    assert np.array_equal(sess.state.enthalpy, cp.state.enthalpy)
    assert np.array_equal(sess.state.pressure, cp.state.pressure)
    assert sess.fuel_state is not None and cp.fuel_state is not None
    assert np.array_equal(sess.fuel_state.t_clad_outer, cp.fuel_state.t_clad_outer)

    # 2. Guarda de reversão axial (_check_transient_envelope_kernel)
    m_rev = np.ones((4, 2), dtype=np.float64)
    m_rev[2, 1] = -0.05
    p_ok = np.full((4, 2), 15.5e6, dtype=np.float64)
    h_ok = np.full((4, 2), 1.30e6, dtype=np.float64)
    fluid = sess.fluid
    has_rev, min_m, has_sup, _ = _check_transient_envelope_kernel(
        m_rev, p_ok, h_ok, fluid.h_g, fluid.p_min, fluid.dp, True
    )
    assert has_rev and min_m == pytest.approx(-0.05) and not has_sup

    # 3. Não-convergência sem sub-stepping faz rollback limpo e marca rolled_back=1
    cfg_fail = SolverConfig(
        two_phase=False,
        tol_pressure=1e-30,
        tol_enthalpy=1e-30,
        max_outer_iter=5,
        transient_auto_substep=False,
    )
    sess_f = _make_2x2_session(
        two_phase=False,
        config=SolverConfig(two_phase=False, tol_pressure=1e-8, tol_enthalpy=1e-8),
    )
    sess_f.solve(dt=None)
    sess_f.config = cfg_fail
    cp_f = sess_f.save_checkpoint()
    sess_f.set_linear_power(np.full((8, 2, 2), 25000.0, dtype=np.float64))
    m_fail = sess_f.solve(dt=0.25)
    assert m_fail["converged"] == 0.0
    assert m_fail["rolled_back"] == 1.0
    assert sess_f.time == cp_f.time
    assert np.array_equal(sess_f.state.enthalpy, cp_f.state.enthalpy)

    # 4. Auto-substepping habilitado conclui passo com substeps >= 1
    cfg_sub = SolverConfig(
        two_phase=False,
        transient_auto_substep=True,
        transient_dt_max=0.1,
        tol_pressure=1e-7,
        tol_enthalpy=1e-7,
    )
    sess_s = _make_2x2_session(two_phase=False, config=cfg_sub)
    sess_s.solve(dt=None)
    sess_s.set_linear_power(np.full((8, 2, 2), 18000.0, dtype=np.float64))
    m_sub = sess_s.solve(dt=0.25)
    assert m_sub["converged"] == 1.0
    assert m_sub["substeps"] >= 3.0
    assert sess_s.time == pytest.approx(0.25)


def test_transient_dnbr_uses_wall_flux_and_core_gamma_parallel() -> None:
    # 1. DNBR pós-SCRAM usa q''_wall (não q''_gen): permanece finito e cresce suavemente
    sess_dnb = _make_2x2_session(
        two_phase=True,
        fuel_spec=FuelRodSpec(n_fuel_rings=6, n_clad_rings=3),
        n_z=8,
        power_w_m=30000.0,
        m_ch=0.25,
        h_in=1.35e6,
        p_out=15.5e6,
    )
    sess_dnb.solve(dt=None)
    d0 = float(np.min(sess_dnb.state.dnbr))
    assert math.isfinite(d0)
    sess_dnb.set_linear_power(np.zeros((8, 2, 2), dtype=np.float64))
    m1 = sess_dnb.solve(dt=0.2)
    assert m1["converged"] == 1.0
    assert m1["power_wall_to_fluid_w"] > 0.0
    d1 = float(np.min(sess_dnb.state.dnbr))
    assert math.isfinite(d1) and d1 > d0

    # 2. Núcleo com aquecimento gama direto + equivalência parallel=True/False (n_ch >= 64)
    assy = PWRAssembly(n_rods=4, pitch=12.6e-3, rod_diameter=9.5e-3, height=1.0, n_z=4)
    core = ReactorCoreBuilder(
        assembly=assy,
        core_mask=np.ones((2, 2), dtype=bool),
        name="core_gamma_par",
        default_fidelity="pin_by_pin",
    ).build()
    assert core.geometry.n_ch >= 64
    fluid = build_analytic_pwr_table()
    q_rod = np.full((core.geometry.n_z, core.rod_topology.n_rods), 14000.0, dtype=np.float64)
    q_rod[:, core.rod_topology.rod_is_guide_tube] = 0.0
    q_ch_from_rods = core.map_rod_power_to_subchannels(q_rod)
    q_ch_with_gamma = 1.03 * q_ch_from_rods  # 3% aquecimento gama direto
    m_in = (0.25 * core.geometry.n_ch) * (core.geometry.area / float(np.sum(core.geometry.area)))
    h_in = np.full(core.geometry.n_ch, 1.30e6, dtype=np.float64)

    states = {}
    for par in (False, True):
        cfg = SolverConfig(
            two_phase=False,
            parallel=par,
            linear_solver="pcg_2level",
            tol_pressure=1e-8,
            tol_enthalpy=1e-8,
        )
        s = SubchannelSession.from_core(
            core,
            fluid,
            config=cfg,
            fuel_spec=FuelRodSpec(n_fuel_rings=4, n_clad_rings=2),
        )
        s.set_core_power(q_ch_with_gamma, q_rod)
        s.set_inlet_bc(m_in, h_in, 15.5e6)
        s.solve(dt=None)
        s.set_core_power(1.10 * q_ch_with_gamma, 1.10 * q_rod)
        met = s.solve(dt=0.25)
        assert met["converged"] == 1.0
        assert met["mass_balance_error"] < 1e-12
        assert met["energy_balance_error"] < 1e-11
        states[par] = s.state

    assert float(np.max(np.abs(states[True].enthalpy - states[False].enthalpy))) / 1.3e6 < 1e-8
    assert float(np.max(np.abs(states[True].pressure - states[False].pressure))) / 15.5e6 < 1e-8


def test_transient_small_dt_two_phase_subcooled_and_no_warnings() -> None:
    import warnings

    from pysubchannel.core.properties import enthalpy_from_pt

    assy = PWRAssembly(
        n_rods=3,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=3.66,
        n_z=12,
        wall_distance=6.3e-3,
    )
    fluid = build_analytic_pwr_table(
        p_min=4.0e6, p_max=17.5e6, n_p=36, h_min=1.0e6, h_max=2.8e6, n_h=180
    )
    cfg = SolverConfig(two_phase=True, subcooled_boiling=True, max_outer_iter=200)
    sess = SubchannelSession.from_assembly(assy, fluid, config=cfg)
    h_in = enthalpy_from_pt(fluid, 15.5e6, 296.0 + 273.15)
    m_in = 3500.0 * sess.geom.area
    sess.set_inlet_bc(m_in, np.full(sess.geom.n_ch, h_in), 15.5e6)
    sess.set_linear_power(np.full((12, 3, 3), 24.0e3, dtype=np.float64))
    assert sess.solve(dt=None)["converged"] == 1.0
    cp0 = sess.save_checkpoint()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Passos pequenos (incluindo dt=0.001 e dt=0.0001) com ebulicao sub-resfriada
        for dt_val, p_out_new, m_scale in (
            (0.5, 15.5e6, 1.0),
            (0.01, 15.5e6, 1.0),
            (0.001, 15.5e6, 1.0),
            (0.0001, 15.5e6, 1.0),
            (0.01, 14.0e6, 1.0),
            (0.001, 15.0e6, 1.0),
            (0.001, 15.5e6, 0.7),
        ):
            sess.restore_checkpoint(cp0)
            sess.set_inlet_bc(m_scale * m_in, np.full(sess.geom.n_ch, h_in), p_out_new)
            met = sess.solve(dt=dt_val)
            assert met["converged"] == 1.0, f"Falhou em dt={dt_val}, p={p_out_new}, m={m_scale}"
            assert met["mass_balance_error"] < 1e-12
            assert met["energy_balance_error"] < 1e-11

        # Choque acustico extremo (-1.5 GPa/s) falha limpo com rollback e sem RuntimeWarning
        sess.restore_checkpoint(cp0)
        sess.set_inlet_bc(m_in, np.full(sess.geom.n_ch, h_in), 14.0e6)
        met_ext = sess.solve(dt=0.001)
        assert met_ext["converged"] == 0.0
        assert sess.last_failure_reason
        assert sess.time == cp0.time

    bad_warns = [
        w
        for w in caught
        if issubclass(w.category, RuntimeWarning) or "MatrixRankWarning" in w.category.__name__
    ]
    assert not bad_warns


def test_transient_pke_ria_500pcm_converges_and_extreme_pke_fails_cleanly() -> None:
    import warnings

    kin_ria = KineticsSpec(
        pke=PointKineticsSpec(
            enabled=True,
            preset="pwr_uo2_boc",
            alpha_doppler=-3.0e-5,
            alpha_moderator=-1.0e-4,
        )
    )
    sess = _make_2x2_session(
        two_phase=False,
        fuel_spec=FuelRodSpec(n_fuel_rings=6, n_clad_rings=3),
        kinetics_spec=kin_ria,
        power_w_m=15000.0,
    )
    sess.solve(dt=None)
    cp0 = sess.save_checkpoint()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # +500 pcm sub-pronto-critico converge suavemente em dt=0.25 s com relaxacao de feedback
        sess.set_reactivity_external(5.0e-3)
        met = sess.solve(dt=0.25)
        assert met["converged"] == 1.0
        assert met["mass_balance_error"] < 1e-12
        assert met["energy_balance_error"] < 1e-11

        # Reatividade absurda (1.0 dk/k) falha de forma limpa com last_failure_reason e rollback
        sess.restore_checkpoint(cp0)
        sess.set_reactivity_external(1.0)
        met_bad = sess.solve(dt=0.25)
        assert met_bad["converged"] == 0.0
        assert sess.last_failure_reason
        assert sess.time == cp0.time

        # Sem auto-substep, dispara ValueError explicito da cinetica pontual
        sess.restore_checkpoint(cp0)
        sess.config = SolverConfig(
            two_phase=False,
            tol_pressure=1e-8,
            tol_enthalpy=1e-8,
            transient_auto_substep=False,
        )
        sess.set_reactivity_external(1.0)
        with pytest.raises(ValueError, match="cinética pontual"):
            sess.solve(dt=0.25)
        assert sess.last_failure_reason
        assert sess.time == cp0.time

    bad_warns = [
        w
        for w in caught
        if issubclass(w.category, RuntimeWarning) or "MatrixRankWarning" in w.category.__name__
    ]
    assert not bad_warns
