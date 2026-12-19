from __future__ import annotations

import math

import numpy as np

from pysubchannel.backends.base import SolverConfig
from pysubchannel.backends.numba_cpu import NumbaCPUBackend
from pysubchannel.core.builders import build_pwr_square_bundle, map_rod_power_to_subchannels
from pysubchannel.core.fuel import (
    FuelRodSpec,
    compute_rod_stored_energy_j,
    evaluate_effective_cp_kernel,
    evaluate_material_enthalpy_kernel,
    solve_bundle_fuel_rods,
    solve_bundle_fuel_rods_transient,
)
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.core.state import SubchannelState


def _make_2x2_steady(power_per_rod_w_m: float = 15000.0, n_z: int = 8):
    geom = build_pwr_square_bundle(
        n_rods=2,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=1.6,
        n_z=n_z,
        boundary_condition="symmetry",
    )
    fluid = build_analytic_pwr_table()
    state = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
    q_rod = np.full((n_z, 2, 2), power_per_rod_w_m, dtype=np.float64)
    state.linear_power[:, :] = map_rod_power_to_subchannels(2, q_rod)
    state.mass_flow[0, :] = 0.30
    state.enthalpy[0, :] = 1.30e6
    state.pressure[-1, :] = 15.5e6
    NumbaCPUBackend().solve_steady_state(
        geom, state, fluid, SolverConfig(two_phase=False, tol_pressure=1e-9, tol_enthalpy=1e-9)
    )
    return geom, fluid, state, q_rod


def test_solid_enthalpy_and_effective_cp_exact_conservation() -> None:
    spec = FuelRodSpec(fuel_material="uo2_95td", clad_material="zircaloy_4")
    bank = spec.resolve_full_material_bank()
    for mid in (0, 1):
        t_a, t_b = 350.0, 1050.0
        u_a = evaluate_material_enthalpy_kernel(
            t_a, mid, bank.cp_law_codes, bank.cp_params,
            bank.cp_tab_starts, bank.cp_tab_lens, bank.cp_tab_t, bank.cp_tab_v,
        )
        u_b = evaluate_material_enthalpy_kernel(
            t_b, mid, bank.cp_law_codes, bank.cp_params,
            bank.cp_tab_starts, bank.cp_tab_lens, bank.cp_tab_t, bank.cp_tab_v,
        )
        cp_eff = evaluate_effective_cp_kernel(
            t_b, t_a, mid, bank.cp_law_codes, bank.cp_params,
            bank.cp_tab_starts, bank.cp_tab_lens, bank.cp_tab_t, bank.cp_tab_v,
        )
        assert math.isclose(cp_eff * (t_b - t_a), u_b - u_a, rel_tol=1e-13)


def test_transient_rod_energy_conservation_variable_k_cp() -> None:
    geom, fluid, state, q_rod = _make_2x2_steady(18000.0)
    spec = FuelRodSpec(n_fuel_rings=8, n_clad_rings=3, fuel_material="uo2_95td", clad_material="zircaloy_4")
    f0 = solve_bundle_fuel_rods(geom, state, fluid, spec, q_rod, n_rods_side=2)
    u0 = compute_rod_stored_energy_j(geom, spec, f0)

    # Degrau de potencia (SCRAM para 20%) com cp(T) e k(T) variaveis
    q_new = 0.2 * q_rod
    dt = 0.5
    f1 = solve_bundle_fuel_rods_transient(
        geom, state, fluid, spec, q_new, f0, dt, n_rods_side=2, two_phase=False
    )
    u1 = compute_rod_stored_energy_j(geom, spec, f1)

    q_gen_tot = float(np.sum(q_new.reshape(geom.n_z, 4) * geom.dz[:, None]))
    assert f1.wall_linear_power is not None
    q_wall_tot = float(np.sum(f1.wall_linear_power * geom.dz[:, None]))
    err = abs(((u1 - u0) / dt) + q_wall_tot - q_gen_tot) / max(q_gen_tot, abs(q_wall_tot), 1.0)
    assert err < 1e-11
    # Apos queda de potencia, q_wall > q_gen porque a vareta libera energia armazenada
    assert q_wall_tot > q_gen_tot


def test_heater_tube_lumped_capacitance_analytic_and_variable_wall() -> None:
    geom, fluid, state, q_rod = _make_2x2_steady(12000.0, n_z=8)
    # Tubo Inconel-600 uniforme com alta condutividade (Bi << 1) -> resfriamento exponencial exato
    r_ci, r_co = 4.10e-3, 4.75e-3
    rho_c, cp_c = 8470.0, 444.0
    spec_lumped = FuelRodSpec(
        rod_type="heater_tube",
        r_fuel=0.0,
        r_clad_inner=r_ci,
        r_clad_outer=r_co,
        h_gap=1.0e9,
        n_fuel_rings=0,
        n_clad_rings=4,
        constant_k=True,
        k_clad_const=5000.0,
        constant_rho_cp=True,
        rho_clad_const=rho_c,
        cp_clad_const=cp_c,
    )
    f0 = solve_bundle_fuel_rods(geom, state, fluid, spec_lumped, q_rod, n_rods_side=2)
    h_val = float(f0.htc[0, 0])
    t_bulk = float(0.5 * (state.temperature[0, 0] + state.temperature[1, 0]))
    t_init = float(f0.t_clad_outer[0, 0])
    area_wall = math.pi * (r_co * r_co - r_ci * r_ci)
    tau = (rho_c * cp_c * area_wall) / (2.0 * math.pi * r_co * h_val)

    # Desliga potencia (q=0) com dt pequeno (Backward Euler converge ao exponencial)
    q_zero = np.zeros_like(q_rod)
    dt = 0.05
    f_curr = f0
    for _ in range(40):
        f_curr = solve_bundle_fuel_rods_transient(
            geom, state, fluid, spec_lumped, q_zero, f_curr, dt, n_rods_side=2, two_phase=False
        )
    t_num = float(f_curr.t_clad_outer[0, 0])
    t_exact = t_bulk + (t_init - t_bulk) * math.exp(-(40 * dt) / tau)
    assert abs(t_num - t_exact) / (t_init - t_bulk) < 0.03

    # Verifica tubo aquecedor com espessura axialmente variavel (perfil cossenoidal PSBT)
    r_ci_z = tuple(np.linspace(3.80e-3, 4.30e-3, geom.n_z))
    spec_var = FuelRodSpec(
        rod_type="heater_tube",
        r_fuel=0.0,
        r_clad_inner=4.10e-3,
        r_clad_outer=4.75e-3,
        n_fuel_rings=0,
        n_clad_rings=4,
        clad_material="inconel_600",
        r_clad_inner_z=r_ci_z,
    )
    f_var = solve_bundle_fuel_rods(geom, state, fluid, spec_var, q_rod, n_rods_side=2)
    u_var0 = compute_rod_stored_energy_j(geom, spec_var, f_var)
    f_var1 = solve_bundle_fuel_rods_transient(
        geom, state, fluid, spec_var, 0.5 * q_rod, f_var, 0.25, n_rods_side=2, two_phase=False
    )
    u_var1 = compute_rod_stored_energy_j(geom, spec_var, f_var1)
    assert f_var1.wall_linear_power is not None
    q_g = float(np.sum(0.5 * q_rod.reshape(geom.n_z, 4) * geom.dz[:, None]))
    q_w = float(np.sum(f_var1.wall_linear_power * geom.dz[:, None]))
    err = abs(((u_var1 - u_var0) / 0.25) + q_w - q_g) / max(q_g, abs(q_w), 1.0)
    assert err < 1e-11
