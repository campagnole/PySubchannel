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
    """Validate 1D radial conduction against the exact analytical solution and O(dr^2) order."""
    q_lin = 30.0e3
    t_bulk = 580.0
    h_conv = 35000.0
    r_f = 4.1e-3
    r_ci = 4.2e-3
    r_co = 4.75e-3
    h_gap = 10000.0
    k_f = 3.0
    k_c = 16.0

    # Exact analytical solution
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

    # Verify quadratic convergence (error drops ~4x when halving mesh spacing)
    assert errs[1] < errs[0] / 3.5
    assert errs[2] < errs[1] / 3.5


def test_coupled_3x3_nonlinear_fuel_and_vtk_export(tmp_path: Path):
    """Test nonlinear 3x3 coupling (Fink UO2 + Zircaloy) and XML integrity of .vtu outputs."""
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

    # Monotonically decreasing temperature profile from centerline to coolant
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


def test_vtk_zlib_roundtrip_and_shared_vertices_with_neutronics(tmp_path: Path):
    """Validate zlib compression (exact round-trip), shared vertices, and neutronics fields."""
    from pysubchannel.io.vtk_export import _encode_vtk_zlib_binary, decode_vtk_zlib_binary

    # Round-trip for various sizes (including empty, non-multiples of 3, and multiple blocks)
    for n_items, dt in ((0, "<f8"), (1, "<f8"), (3, "<i4"), (17, "<u1"), (10000, "<f8")):
        if n_items == 0:
            arr = np.empty(0, dtype=dt)
        elif np.issubdtype(np.dtype(dt), np.floating):
            arr = np.linspace(1.0, 12345.678, n_items, dtype=dt)
        else:
            arr = np.arange(n_items, dtype=dt) % 250
        enc = _encode_vtk_zlib_binary(arr, dt, block_size=4096)
        dec = decode_vtk_zlib_binary(enc, dt)
        assert np.array_equal(dec, arr)

    n_rods = 3
    pitch = 12.6e-3
    spec = FuelRodSpec(n_fuel_rings=6, n_clad_rings=2)
    geom = build_pwr_square_bundle(
        n_rods=n_rods, pitch=pitch, rod_diameter=2.0 * spec.r_clad_outer, height=1.2, n_z=4
    )
    fluid = build_analytic_pwr_table(constant_properties=False)
    state = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
    state.mass_flow[0, :] = 3200.0 * geom.area
    state.enthalpy[0, :] = 1.28e6
    state.pressure[-1, :] = 15.5e6

    gt_mask = np.zeros((n_rods, n_rods), dtype=bool)
    gt_mask[1, 1] = True
    q_rod = np.full((geom.n_z, n_rods, n_rods), 18.0e3)
    q_rod[:, gt_mask] = 0.0
    state.linear_power[:, :] = map_rod_power_to_subchannels(n_rods, q_rod)
    NumbaCPUBackend().solve_steady_state(
        geom, state, fluid, SolverConfig(max_outer_iter=100, tol_pressure=1e-9, tol_enthalpy=1e-9)
    )
    fstate = solve_bundle_fuel_rods(
        geom, state, fluid, spec, q_rod, n_rods_side=n_rods, guide_tube_mask=gt_mask
    )

    f_th = np.full((geom.n_z, n_rods, n_rods), 3.5e13)
    f_fa = np.full((geom.n_z, n_rods, n_rods), 1.6e14)
    p_w = q_rod * geom.dz[:, None, None]
    f_th[:, gt_mask] = 0.0
    f_fa[:, gt_mask] = 0.0
    extras = {
        "flux_thermal_n_cm2_s": f_th,
        "flux_fast_n_cm2_s": f_fa,
        "pin_power_W": p_w,
    }

    rod_raw = export_fuel_rods_vtu(
        tmp_path / "rods_raw.vtu",
        geom,
        spec,
        fstate,
        n_rods,
        pitch,
        n_theta=8,
        guide_tube_mask=gt_mask,
        binary=True,
        compress=False,
        extra_rod_data=extras,
    )
    rod_zlib = export_fuel_rods_vtu(
        tmp_path / "rods_zlib.vtu",
        geom,
        spec,
        fstate,
        n_rods,
        pitch,
        n_theta=8,
        guide_tube_mask=gt_mask,
        binary=True,
        compress=True,
        extra_rod_data=extras,
    )
    assert rod_zlib.stat().st_size < rod_raw.stat().st_size

    root = ET.parse(rod_zlib).getroot()
    assert root.attrib.get("compressor") == "vtkZLibDataCompressor"
    piece = root.find(".//Piece")
    assert piece is not None
    n_pts = int(piece.attrib["NumberOfPoints"])
    n_cells = int(piece.attrib["NumberOfCells"])
    # Shared vertices drastically reduce point count (< 8 * n_cells / 4)
    assert n_pts * 4 < 8 * n_cells

    cd_map = {el.attrib["Name"]: el.text or "" for el in root.findall(".//CellData/DataArray")}
    for name in (
        "temperature_K",
        "material_id",
        "t_fuel_centerline_K",
        "t_fuel_surface_K",
        "t_fuel_avg_K",
        "t_clad_outer_K",
        "flux_thermal_n_cm2_s",
        "flux_fast_n_cm2_s",
        "pin_power_W",
    ):
        assert name in cd_map

    mat_arr = decode_vtk_zlib_binary(cd_map["material_id"], "<f8")
    th_arr = decode_vtk_zlib_binary(cd_map["flux_thermal_n_cm2_s"], "<f8")
    fa_arr = decode_vtk_zlib_binary(cd_map["flux_fast_n_cm2_s"], "<f8")
    pw_arr = decode_vtk_zlib_binary(cd_map["pin_power_W"], "<f8")

    # Active rods (UO2 = 0 and cladding = 1) receive flux/power; guide tubes (2) stay at 0.0
    assert np.allclose(th_arr[mat_arr < 1.5], 3.5e13)
    assert np.allclose(fa_arr[mat_arr < 1.5], 1.6e14)
    assert np.all(pw_arr[mat_arr < 1.5] > 0.0)
    assert np.all(th_arr[mat_arr == 2.0] == 0.0)
    assert np.all(fa_arr[mat_arr == 2.0] == 0.0)
    assert np.all(pw_arr[mat_arr == 2.0] == 0.0)

    # Valid connectivity in [0, n_pts)
    conn_el = root.find(".//Cells/DataArray[@Name='connectivity']")
    assert conn_el is not None and conn_el.text
    conn_arr = decode_vtk_zlib_binary(conn_el.text, "<i4")
    assert int(conn_arr.min()) == 0
    assert int(conn_arr.max()) == n_pts - 1
