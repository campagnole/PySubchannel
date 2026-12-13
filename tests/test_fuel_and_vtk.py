import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from pysubchannel.backends.base import SolverConfig
from pysubchannel.backends.numba_cpu import NumbaCPUBackend
from pysubchannel.core.builders import build_pwr_square_bundle, map_rod_power_to_subchannels
from pysubchannel.core.fuel import (
    FuelRodSpec,
    _solve_single_rod_slice_kernel,
    solve_bundle_fuel_rods,
)
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.core.state import SubchannelState
from pysubchannel.io.vtk_export import export_fuel_rods_vtu, export_subchannels_vtu


def test_fuel_rod_analytical_cylindrical_solution_and_convergence():
    """Valida condução radial 1D contra solução analítica exata e ordem O(dr^2)."""
    q_lin = 30.0e3
    t_bulk = 580.0
    h_conv = 35000.0
    r_f = 4.1e-3
    r_ci = 4.2e-3
    r_co = 4.75e-3
    h_gap = 10000.0
    k_f = 3.0
    k_c = 16.0

    # Solução analítica exata
    t_co_ex = t_bulk + q_lin / (2.0 * math.pi * r_co * h_conv)
    t_ci_ex = t_co_ex + q_lin * math.log(r_co / r_ci) / (2.0 * math.pi * k_c)
    t_fo_ex = t_ci_ex + q_lin / (2.0 * math.pi * r_f * h_gap)
    t_cl_ex = t_fo_ex + q_lin / (4.0 * math.pi * k_f)
    t_avg_ex = t_fo_ex + q_lin / (8.0 * math.pi * k_f)

    errs = []
    for n_f in (8, 16, 32):
        t_out = np.empty(n_f + 3, dtype=np.float64)
        tc, tfs, tfa, _, tci, tco = _solve_single_rod_slice_kernel(
            q_lin, t_bulk, h_conv, r_f, r_ci, r_co, h_gap, n_f, 3, True, k_f, k_c, t_out
        )
        assert np.isclose(tco, t_co_ex, rtol=1e-12)
        assert np.isclose(tci, t_ci_ex, rtol=1e-12)
        assert np.isclose(tfs, t_fo_ex, rtol=1e-12)
        errs.append(abs(tfa - t_avg_ex))
        assert abs(tc - t_cl_ex) < (0.5 if n_f >= 32 else 4.0)

    # Verifica convergência quadrática (erro cai ~4x ao dobrar a malha)
    assert errs[1] < errs[0] / 3.5
    assert errs[2] < errs[1] / 3.5


def test_coupled_3x3_nonlinear_fuel_and_vtk_export(tmp_path: Path):
    """Testa acoplamento 3x3 não-linear (UO2 Fink + Zircaloy) e integridade XML dos .vtu."""
    n_rods = 3
    pitch = 12.6e-3
    spec = FuelRodSpec(n_fuel_rings=8, n_clad_rings=3)
    geom = build_pwr_square_bundle(
        n_rods=n_rods, pitch=pitch, rod_diameter=2.0 * spec.r_clad_outer, height=3.66, n_z=8
    )
    fluid = build_analytic_pwr_table(constant_properties=False)
    state = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)

    state.mass_flow[0, :] = 3500.0 * geom.area
    state.enthalpy[0, :] = 1.29e6
    state.pressure[-1, :] = 15.5e6

    q_rod = np.full((geom.n_z, n_rods, n_rods), 18.0e3)
    q_rod[:, 1, 1] *= 1.35
    state.linear_power[:, :] = map_rod_power_to_subchannels(n_rods, q_rod)

    NumbaCPUBackend().solve_steady_state(
        geom, state, fluid, SolverConfig(max_outer_iter=150, tol_pressure=1e-9, tol_enthalpy=1e-9)
    )
    fstate = solve_bundle_fuel_rods(geom, state, fluid, spec, q_rod, n_rods_side=n_rods)

    # Perfil térmico monotonicamente decrescente do centro para o refrigerante
    assert np.all(fstate.t_fuel_centerline > fstate.t_fuel_doppler)
    assert np.all(fstate.t_fuel_doppler > fstate.t_fuel_surface)
    assert np.all(fstate.t_fuel_surface > fstate.t_clad_inner)
    assert np.all(fstate.t_clad_inner > fstate.t_clad_outer)

    sub_vtu = export_subchannels_vtu(tmp_path / "sub.vtu", geom, state, n_rods, pitch)
    rod_vtu = export_fuel_rods_vtu(tmp_path / "rod.vtu", geom, spec, fstate, n_rods, pitch, n_theta=8)

    for vtu in (sub_vtu, rod_vtu):
        assert vtu.exists()
        tree = ET.parse(vtu)
        assert tree.getroot().tag == "VTKFile"
