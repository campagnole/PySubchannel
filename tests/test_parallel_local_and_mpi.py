from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from pysubchannel.backends.base import SolverConfig
from pysubchannel.backends.parallel import (
    MPIParallelConfig,
    ParallelConfig,
    SerialCommunicator,
    get_active_communicator,
    is_mpi4py_available,
    local_thread_context,
    run_inprocess_mpi,
)
from pysubchannel.backends.partition import (
    build_subdomain_partition,
    compute_edge_cut,
    partition_rods_balanced,
    partition_subchannels,
)
from pysubchannel.core.builders import PWRAssembly
from pysubchannel.core.core_map import (
    CoreAssemblyTypeSpec,
    CoreBypassSpec,
    LocalAxialBlockageSpec,
    LowerNozzleSpec,
    ReactorCoreBuilder,
    UpperNozzleSpec,
)
from pysubchannel.core.fuel import (
    FuelRodSpec,
    solve_bundle_fuel_rods,
    solve_bundle_fuel_rods_transient,
)
from pysubchannel.core.grids import get_standard_spacer_grid_bank
from pysubchannel.core.properties import build_analytic_pwr_table, enthalpy_from_pt
from pysubchannel.coupling.openmc.runner import (
    build_openmc_docker_command,
    build_openmc_native_command,
)
from pysubchannel.gui.server import create_server
from pysubchannel.gui.service import SimulationService
from pysubchannel.gui.yaml_bridge import parse_yaml_for_gui, patch_yaml_from_form
from pysubchannel.io.cli import main as cli_main
from pysubchannel.io.input_file import SimulationInput
from pysubchannel.io.parallel_launcher import (
    build_mpi_command,
    generate_hpc_job_script,
    get_parallel_environment_report,
    win_to_wsl_path,
)
from pysubchannel.io.runner import execute_from_yaml, run_simulation_input
from pysubchannel.io.schema import InputValidationError
from pysubchannel.optimization.case_spec import (
    AlgorithmConfig,
    ExecutionConfig,
    OptimizationCaseSpec,
    ResponseSpec,
    VariableSpec,
)
from pysubchannel.optimization.study_runner import StudyRunner
from pysubchannel.session import SubchannelSession


def _make_fluid():
    return build_analytic_pwr_table(p_min=10.0e6, p_max=18.0e6, n_p=17, n_h=120)


# =============================================================================
# 1. ParallelConfig, Oversubscription Guard & Local Thread Context
# =============================================================================


def test_parallel_config_oversubscription_and_thread_context() -> None:
    import numba

    cfg_ser = ParallelConfig(mode="serial")
    assert cfg_ser.effective_num_threads(active_mpi_ranks=1) == 1
    assert not cfg_ser.wants_local_threads

    cfg_hyb = ParallelConfig(
        mode="hybrid",
        threads=None,
        mpi=MPIParallelConfig(enabled=True, ranks=4),
    )
    t_eff = cfg_hyb.effective_num_threads(active_mpi_ranks=4)
    assert t_eff >= 1
    assert t_eff <= max(1, (os.cpu_count() or 1) // 4)

    cfg_explicit = ParallelConfig(mode="local", threads=2, guard_blas_threads=True)
    assert cfg_explicit.effective_num_threads(active_mpi_ranks=1) == 2

    prev_nb = int(numba.get_num_threads())
    prev_omp = os.environ.get("OMP_NUM_THREADS")
    prev_oblas = os.environ.get("OPENBLAS_NUM_THREADS")
    with local_thread_context(1, guard_blas=True):
        assert int(numba.get_num_threads()) == 1
        assert os.environ.get("OMP_NUM_THREADS") == "1"
        assert os.environ.get("OPENBLAS_NUM_THREADS") == "1"
        assert os.environ.get("MKL_NUM_THREADS") == "1"
    assert int(numba.get_num_threads()) == prev_nb
    assert os.environ.get("OMP_NUM_THREADS") == prev_omp
    assert os.environ.get("OPENBLAS_NUM_THREADS") == prev_oblas


def test_parallel_config_validation_rejects_bad_values() -> None:
    with pytest.raises(ValueError):
        ParallelConfig(mode="invalid_mode")
    with pytest.raises(ValueError):
        ParallelConfig(threads=0)
    with pytest.raises(ValueError):
        MPIParallelConfig(ranks=0)
    with pytest.raises(ValueError):
        MPIParallelConfig(partitioner="unknown_part")


def test_get_active_communicator_safe_outside_mpi_even_without_mpi_dll() -> None:
    # Even when YAML asks for MPI ranks > 1, running outside mpirun/mpiexec must NOT crash
    # on a missing Windows msmpi.dll / impi.dll runtime library.
    cfg = ParallelConfig(mode="mpi", mpi=MPIParallelConfig(enabled=True, ranks=4))
    comm = get_active_communicator(cfg, require_mpi=False)
    assert comm.size == 1
    assert isinstance(comm, SerialCommunicator)


# =============================================================================
# 2. Local prange Parity (2D Deformed Solver & 1D Fuel Rods)
# =============================================================================


def test_local_prange_parity_deformed_2d_steady_and_transient() -> None:
    fluid = _make_fluid()
    assy = PWRAssembly(
        n_rods=3,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=2.0,
        n_z=10,
        boundary_condition="symmetry",
    )
    anom = CoreAssemblyTypeSpec.create(
        "anom",
        assy,
        lower_nozzle_k=1.8,
        rod_diameter_overrides={(1, 1): 10.4e-3},
        rod_bowing_offsets={(1, 1): (0.45e-3, 0.25e-3)},
        local_blockages=(
            LocalAxialBlockageSpec(
                z_center=1.0,
                length=0.06,
                blockage_ratio=0.40,
                subchannels=((1, 1), (1, 2), (2, 1), (2, 2)),
            ),
        ),
    )
    core = ReactorCoreBuilder(
        assembly=assy,
        core_mask=[[1, 1]],
        assembly_pitch=39.0e-3,
        symmetry="full",
        boundary_mode="shared",
        default_fidelity="pin_by_pin",
        lower_nozzle=LowerNozzleSpec(k_base=1.0),
        upper_nozzle=UpperNozzleSpec(k_base=1.0),
        assembly_types={"anom": anom},
        assembly_type_map={(0, 1): "anom"},
    ).build()
    q_ch, q_rod = core.build_core_power(0.60e6, radial_profile="uniform", axial_profile="sine")
    m_in, h_in, p_out = core.build_inlet_conditions(3.5, 563.15, 15.5e6, fluid)
    fuel_spec = FuelRodSpec(r_fuel=4.095e-3, r_clad_inner=4.18e-3, r_clad_outer=4.75e-3, h_gap=10000.0)

    def _apply_ballooning(sess: SubchannelSession) -> None:
        g = sess.geom
        z_mid = 0.5 * (g.z_nodes[:-1] + g.z_nodes[1:])
        balloon = 1.0 - 0.14 * np.sin(np.pi * z_mid / float(g.z_nodes[-1])) ** 2
        area_z = g.area[None, :] * balloon[:, None]
        pw_z = g.wetted_perim[None, :] * (1.0 + 0.05 * (1.0 - balloon[:, None]))
        ph_z = np.broadcast_to(g.heated_perim[None, :], (g.n_z, g.n_ch)).copy()
        gap_z = g.gap_width[None, :] * (1.0 - 0.10 * (1.0 - balloon[:, None]))
        sess.set_axial_geometry_deformation(
            area_z=area_z,
            wetted_perim_z=pw_z,
            heated_perim_z=ph_z,
            gap_width_z=gap_z,
        )

    def _run(par: bool):
        cfg = SolverConfig(
            two_phase=True,
            inlet_bc_mode="uniform_pressure",
            linear_solver="pcg_2level",
            parallel=par,
            min_channels_parallel=1,
            min_rods_parallel=1,
            num_threads=2 if par else 1,
            max_outer_iter=150,
            tol_pressure=1e-8,
            tol_enthalpy=1e-8,
        )
        sess = SubchannelSession.from_core(core, fluid, config=cfg, fuel_spec=fuel_spec)
        _apply_ballooning(sess)
        assert sess.geom.has_axial_deformation
        sess.set_core_power(q_ch, q_rod_physical=q_rod)
        sess.set_inlet_bc(m_in, h_in, p_out)
        m_ss = sess.solve()
        # 1 transient step with flow drop
        sess.set_inlet_bc(0.85 * m_in, h_in, p_out)
        m_tr = sess.solve(dt=0.25)
        return sess, m_ss, m_tr

    sess_ser, mss_ser, mtr_ser = _run(False)
    sess_par, mss_par, mtr_par = _run(True)

    assert mss_par["converged"] and mtr_par["converged"]
    assert mss_par["mass_balance_error"] < 1e-12
    assert mss_par["energy_balance_error"] < 1e-11
    assert mtr_par["mass_balance_error"] < 1e-12
    assert mtr_par["energy_balance_error"] < 1e-11

    np.testing.assert_allclose(sess_par.state.pressure, sess_ser.state.pressure, rtol=1e-10, atol=1e-5)
    np.testing.assert_allclose(sess_par.state.enthalpy, sess_ser.state.enthalpy, rtol=1e-10, atol=1e-4)
    np.testing.assert_allclose(sess_par.state.mass_flow, sess_ser.state.mass_flow, rtol=1e-10, atol=1e-10)
    assert sess_par.fuel_state is not None and sess_ser.fuel_state is not None
    np.testing.assert_allclose(
        sess_par.fuel_state.t_fuel_centerline,
        sess_ser.fuel_state.t_fuel_centerline,
        rtol=1e-10,
        atol=1e-6,
    )


def test_local_prange_parity_bundle_fuel_rods_steady_and_transient() -> None:
    fluid = _make_fluid()
    assy = PWRAssembly(n_rods=3, pitch=12.6e-3, rod_diameter=9.5e-3, height=2.4, n_z=10)
    cfg = SolverConfig(two_phase=False, max_outer_iter=120, tol_pressure=1e-8, tol_enthalpy=1e-8)
    sess = SubchannelSession.from_assembly(assy, fluid, config=cfg)
    q_rod = assy.build_rod_power(20.0e3, radial_profile="uniform", axial_profile="sine")
    m_in = np.ascontiguousarray(3200.0 * sess.geom.area, dtype=np.float64)
    h_in = np.full(sess.geom.n_ch, enthalpy_from_pt(fluid, 15.5e6, 569.15))
    sess.set_inlet_bc(m_in, h_in, 15.5e6)
    sess.set_linear_power(q_rod)
    assert sess.solve()["converged"]

    fspec = FuelRodSpec()
    fs_ser = solve_bundle_fuel_rods(
        sess.geom, sess.state, fluid, fspec, q_rod, assy.n_rods, parallel=False
    )
    fs_par = solve_bundle_fuel_rods(
        sess.geom, sess.state, fluid, fspec, q_rod, assy.n_rods, parallel=True, min_rods_parallel=1
    )
    np.testing.assert_allclose(
        fs_par.t_fuel_centerline, fs_ser.t_fuel_centerline, rtol=1e-12, atol=1e-8
    )
    np.testing.assert_allclose(fs_par.t_clad_outer, fs_ser.t_clad_outer, rtol=1e-12, atol=1e-8)

    tr_ser = solve_bundle_fuel_rods_transient(
        sess.geom, sess.state, fluid, fspec, 0.7 * q_rod, fs_ser, 0.2, assy.n_rods, parallel=False
    )
    tr_par = solve_bundle_fuel_rods_transient(
        sess.geom,
        sess.state,
        fluid,
        fspec,
        0.7 * q_rod,
        fs_par,
        0.2,
        assy.n_rods,
        parallel=True,
        min_rods_parallel=1,
    )
    np.testing.assert_allclose(
        tr_par.t_fuel_centerline, tr_ser.t_fuel_centerline, rtol=1e-12, atol=1e-8
    )
    np.testing.assert_allclose(tr_par.t_radial, tr_ser.t_radial, rtol=1e-12, atol=1e-8)


# =============================================================================
# 3. Graph Partitioner & Halo Topology
# =============================================================================


@pytest.mark.parametrize("method", ["auto", "graph_bfs", "contiguous"])
def test_partition_subchannels_and_halo_reciprocity(method: str) -> None:
    assy = PWRAssembly(n_rods=4, pitch=12.6e-3, rod_diameter=9.5e-3, height=2.0, n_z=8)
    geom = assy.build_geometry()
    n_ranks = 4
    owners = partition_subchannels(geom, n_ranks, method=method)
    assert owners.shape == (geom.n_ch,)
    assert int(np.min(owners)) >= 0 and int(np.max(owners)) < n_ranks
    assert compute_edge_cut(geom, owners) >= 0

    parts = [build_subdomain_partition(geom, r, n_ranks, owner_rank=owners) for r in range(n_ranks)]
    # Disjoint owned coverage bijection
    all_owned = np.concatenate([p.owned_global for p in parts])
    assert all_owned.size == geom.n_ch
    np.testing.assert_array_equal(np.sort(all_owned), np.arange(geom.n_ch, dtype=np.int32))

    # Every global gap owned by exactly one rank
    n_owned_gaps = sum(int(np.sum(p.local_gap_is_owned)) for p in parts)
    assert n_owned_gaps == geom.n_gap

    # Halo send/recv reciprocity
    for r in range(n_ranks):
        pr = parts[r]
        for peer in pr.send_neighbors:
            send_loc = pr.send_local_indices[peer]
            send_glob = pr.local_to_global_ch[send_loc]
            pp = parts[int(peer)]
            assert r in pp.recv_neighbors
            recv_glob = pp.local_to_global_ch[pp.recv_local_indices[r]]
            np.testing.assert_array_equal(send_glob, recv_glob)


def test_partition_rods_balanced_and_empty_ranks() -> None:
    slices = partition_rods_balanced(3, 5)
    assert len(slices) == 5
    covered = np.concatenate(slices)
    np.testing.assert_array_equal(covered, np.arange(3, dtype=np.int32))
    assert sum(1 for s in slices if s.size == 0) == 2


# =============================================================================
# 4. Distributed OpenMPI Solver Tests (In-Process Concurrent Multi-Rank)
# =============================================================================


def test_mpi_2x2_symmetry_conservation_and_serial_match() -> None:
    fluid = _make_fluid()
    # 1-rod assembly with 4 identical 2x2 symmetric subchannels -> zero crossflow (< 1e-12)
    assy_sym = PWRAssembly(
        n_rods=1,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=2.0,
        n_z=10,
        boundary_condition="symmetry",
    )
    cfg = SolverConfig(two_phase=False, max_outer_iter=150, tol_pressure=1e-9, tol_enthalpy=1e-9)

    geom_sym = assy_sym.build_geometry()
    q_rod_sym = assy_sym.build_rod_power(18.0e3, radial_profile="uniform", axial_profile="uniform")
    m_in_sym = np.ascontiguousarray(3000.0 * geom_sym.area, dtype=np.float64)
    h_in_sym = np.full(geom_sym.n_ch, enthalpy_from_pt(fluid, 15.5e6, 565.15))

    sess_ser = SubchannelSession.from_assembly(assy_sym, fluid, config=cfg)
    sess_ser.set_inlet_bc(m_in_sym, h_in_sym, 15.5e6)
    sess_ser.set_linear_power(q_rod_sym)
    m_ser = sess_ser.solve()
    assert m_ser["converged"]

    def _rank_fn(comm):
        sess = SubchannelSession.from_assembly(assy_sym, fluid, config=cfg, comm=comm)
        sess.set_inlet_bc(m_in_sym, h_in_sym, 15.5e6)
        sess.set_linear_power(q_rod_sym)
        m = sess.solve()
        return m, sess.state.pressure.copy(), sess.state.enthalpy.copy(), sess.state.cross_flow.copy()

    res_ranks = run_inprocess_mpi(4, _rank_fn)
    for m, p, h, w in res_ranks:
        assert m["converged"]
        assert m["mass_balance_error"] < 1e-12
        assert m["energy_balance_error"] < 1e-11
        assert float(np.max(np.abs(w))) < 1e-12
        np.testing.assert_allclose(p, sess_ser.state.pressure, rtol=1e-8, atol=1e-2)
        np.testing.assert_allclose(h, sess_ser.state.enthalpy, rtol=1e-8, atol=1e-2)


def test_mpi_bundle_3x3_two_phase_plenum_grids_and_fuel_4ranks() -> None:
    fluid = _make_fluid()
    grids = get_standard_spacer_grid_bank("uniform_mv", height=3.0)
    assy = PWRAssembly(
        n_rods=3,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=3.0,
        n_z=12,
        spacer_grids=grids,
        lower_nozzle_k=1.8,
        upper_nozzle_k=1.4,
    )
    cfg = SolverConfig(
        two_phase=True,
        subcooled_boiling=True,
        inlet_bc_mode="uniform_pressure",
        linear_solver="pcg_2level",
        max_outer_iter=250,
        tol_pressure=1e-7,
        tol_enthalpy=1e-7,
    )
    fspec = FuelRodSpec()
    geom_3 = assy.build_geometry()
    q_rod = assy.build_rod_power(
        30.0e3, z_nodes=geom_3.z_nodes, hot_rod_factor=1.35, axial_profile="sine"
    )
    m_in = np.ascontiguousarray(2400.0 * geom_3.area, dtype=np.float64)
    h_in = np.full(geom_3.n_ch, enthalpy_from_pt(fluid, 15.5e6, 585.15))

    sess_ser = SubchannelSession.from_assembly(assy, fluid, config=cfg, fuel_spec=fspec)
    sess_ser.set_inlet_bc(m_in, h_in, 15.5e6)
    sess_ser.set_linear_power(q_rod)
    m_ser = sess_ser.solve()
    assert m_ser["converged"]

    def _rank_fn(comm):
        sess = SubchannelSession.from_assembly(assy, fluid, config=cfg, fuel_spec=fspec, comm=comm)
        sess.set_inlet_bc(m_in, h_in, 15.5e6)
        sess.set_linear_power(q_rod)
        m = sess.solve()
        assert sess.fuel_state is not None
        return (
            m,
            sess.state.pressure.copy(),
            sess.state.enthalpy.copy(),
            sess.state.mass_flow.copy(),
            sess.state.void_fraction.copy(),
            sess.fuel_state.t_fuel_centerline.copy(),
            sess.fuel_state.t_clad_outer.copy(),
        )

    res = run_inprocess_mpi(4, _rank_fn)
    m0, p0, h0, mf0, alp0, tcl0, tco0 = res[0]
    assert m0["converged"]
    assert m0["mass_balance_error"] < 1e-12
    assert m0["energy_balance_error"] < 1e-11
    np.testing.assert_allclose(p0, sess_ser.state.pressure, rtol=1e-7, atol=1e-1)
    np.testing.assert_allclose(h0, sess_ser.state.enthalpy, rtol=1e-7, atol=1e-1)
    np.testing.assert_allclose(mf0, sess_ser.state.mass_flow, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(alp0, sess_ser.state.void_fraction, rtol=1e-6, atol=1e-6)
    assert sess_ser.fuel_state is not None
    np.testing.assert_allclose(tcl0, sess_ser.fuel_state.t_fuel_centerline, rtol=1e-7, atol=1e-3)
    np.testing.assert_allclose(tco0, sess_ser.fuel_state.t_clad_outer, rtol=1e-7, atol=1e-3)
    # Verify all ranks hold identical synchronized global state
    for r in range(1, 4):
        np.testing.assert_allclose(res[r][1], p0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(res[r][2], h0, rtol=0, atol=1e-12)


def test_mpi_transient_with_fuel_rods_3ranks() -> None:
    fluid = _make_fluid()
    assy = PWRAssembly(n_rods=3, pitch=12.6e-3, rod_diameter=9.5e-3, height=2.4, n_z=10)
    cfg = SolverConfig(two_phase=True, max_outer_iter=150, tol_pressure=1e-8, tol_enthalpy=1e-8)
    fspec = FuelRodSpec()
    geom_t = assy.build_geometry()
    q_rod = assy.build_rod_power(20.0e3, hot_rod_factor=1.25, axial_profile="sine")
    m_in = np.ascontiguousarray(3200.0 * geom_t.area, dtype=np.float64)
    h_in = np.full(geom_t.n_ch, enthalpy_from_pt(fluid, 15.5e6, 569.15))

    def _run_seq(comm):
        sess = SubchannelSession.from_assembly(assy, fluid, config=cfg, fuel_spec=fspec, comm=comm)
        sess.set_inlet_bc(m_in, h_in, 15.5e6)
        sess.set_linear_power(q_rod)
        m_ss = sess.solve()
        sess.set_inlet_bc(0.85 * m_in, h_in, 15.5e6)
        sess.set_linear_power(0.9 * q_rod)
        m1 = sess.solve(dt=0.2)
        sess.set_inlet_bc(0.75 * m_in, h_in, 15.5e6)
        m2 = sess.solve(dt=0.2)
        assert sess.fuel_state is not None
        return (
            m_ss,
            m1,
            m2,
            sess.state.pressure.copy(),
            sess.state.enthalpy.copy(),
            sess.fuel_state.t_fuel_centerline.copy(),
        )

    ser = _run_seq(SerialCommunicator())
    mpi_res = run_inprocess_mpi(3, _run_seq)[0]

    assert mpi_res[1]["converged"] and mpi_res[2]["converged"]
    assert mpi_res[2]["mass_balance_error"] < 1e-12
    assert mpi_res[2]["energy_balance_error"] < 1e-11
    np.testing.assert_allclose(mpi_res[3], ser[3], rtol=1e-7, atol=5e-1)
    np.testing.assert_allclose(mpi_res[4], ser[4], rtol=1e-7, atol=5e-1)
    np.testing.assert_allclose(mpi_res[5], ser[5], rtol=1e-7, atol=5e-3)


def test_mpi_deformed_2d_and_multiscale_core_steady_and_transient() -> None:
    fluid = _make_fluid()
    assy = PWRAssembly(
        n_rods=3,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=2.0,
        n_z=10,
        boundary_condition="symmetry",
    )
    anom = CoreAssemblyTypeSpec.create(
        "anomalo",
        assy,
        lower_nozzle_k=2.0,
        rod_diameter_overrides={(1, 1): 10.5e-3},
        rod_bowing_offsets={(1, 1): (0.50e-3, 0.30e-3)},
        local_blockages=(
            LocalAxialBlockageSpec(
                z_center=1.0,
                length=0.06,
                blockage_ratio=0.45,
                subchannels=((1, 1), (1, 2), (2, 1), (2, 2)),
            ),
        ),
    )
    core = ReactorCoreBuilder(
        assembly=assy,
        core_mask=[[1, 1, 1]],
        assembly_pitch=39.0e-3,
        symmetry="full",
        boundary_mode="shared",
        default_fidelity="pin_by_pin",
        lower_nozzle=LowerNozzleSpec(k_base=1.2),
        upper_nozzle=UpperNozzleSpec(k_base=1.0),
        bypass=CoreBypassSpec(enabled=True, flow_fraction=0.05),
        assembly_types={"anomalo": anom},
        assembly_type_map={(0, 1): "anomalo"},
    ).build()
    q_ch, q_rod = core.build_core_power(0.9e6, radial_profile="cosine", axial_profile="sine")
    m_in, h_in, p_out = core.build_inlet_conditions(5.5, 563.15, 15.5e6, fluid)
    fspec = FuelRodSpec(r_fuel=4.095e-3, r_clad_inner=4.18e-3, r_clad_outer=4.75e-3, h_gap=10000.0)
    cfg = SolverConfig(
        two_phase=True,
        inlet_bc_mode="uniform_pressure",
        linear_solver="pcg_2level",
        mpi_partitioner="coarse_group",
        max_outer_iter=200,
        tol_pressure=1e-8,
        tol_enthalpy=1e-8,
    )

    def _run(comm):
        sess = SubchannelSession.from_core(core, fluid, config=cfg, fuel_spec=fspec, comm=comm)
        g = sess.geom
        z_mid = 0.5 * (g.z_nodes[:-1] + g.z_nodes[1:])
        balloon = 1.0 - 0.12 * np.sin(np.pi * z_mid / float(g.z_nodes[-1])) ** 2
        sess.set_axial_geometry_deformation(
            area_z=g.area[None, :] * balloon[:, None],
            wetted_perim_z=g.wetted_perim[None, :] * (1.0 + 0.04 * (1.0 - balloon[:, None])),
            heated_perim_z=np.broadcast_to(g.heated_perim[None, :], (g.n_z, g.n_ch)).copy(),
            gap_width_z=g.gap_width[None, :] * (1.0 - 0.08 * (1.0 - balloon[:, None])),
        )
        assert sess.geom.has_axial_deformation
        sess.set_core_power(q_ch, q_rod_physical=q_rod)
        sess.set_inlet_bc(m_in, h_in, p_out)
        m_ss = sess.solve()
        sess.set_inlet_bc(0.85 * m_in, h_in, p_out)
        m_tr = sess.solve(dt=0.25)
        assert sess.fuel_state is not None
        return (
            m_ss,
            m_tr,
            sess.state.pressure.copy(),
            sess.state.enthalpy.copy(),
            sess.fuel_state.t_fuel_centerline.copy(),
        )

    ser = _run(SerialCommunicator())
    mpi_r = run_inprocess_mpi(3, _run)[0]

    assert mpi_r[0]["converged"] and mpi_r[1]["converged"]
    assert mpi_r[0]["mass_balance_error"] < 1e-12
    assert mpi_r[0]["energy_balance_error"] < 1e-11
    assert mpi_r[1]["mass_balance_error"] < 1e-12
    assert mpi_r[1]["energy_balance_error"] < 1e-11
    np.testing.assert_allclose(mpi_r[2], ser[2], rtol=1e-6, atol=1.0)
    np.testing.assert_allclose(mpi_r[3], ser[3], rtol=1e-6, atol=1.0)
    np.testing.assert_allclose(mpi_r[4], ser[4], rtol=1e-6, atol=1e-2)


def test_mpi_more_ranks_than_channels_no_deadlock() -> None:
    fluid = _make_fluid()
    assy = PWRAssembly(n_rods=1, pitch=12.6e-3, rod_diameter=9.5e-3, height=1.5, n_z=8)
    # 1 rod => 4 subchannels; run with 6 ranks so 2 ranks have 0 owned channels
    cfg = SolverConfig(two_phase=False, max_outer_iter=100, tol_pressure=1e-8, tol_enthalpy=1e-8)
    geom_1 = assy.build_geometry()
    q_rod = assy.build_rod_power(15.0e3, radial_profile="uniform", axial_profile="uniform")
    m_in = np.ascontiguousarray(3000.0 * geom_1.area, dtype=np.float64)
    h_in = np.full(geom_1.n_ch, enthalpy_from_pt(fluid, 15.5e6, 565.15))

    def _run(comm):
        sess = SubchannelSession.from_assembly(assy, fluid, config=cfg, comm=comm)
        sess.set_inlet_bc(m_in, h_in, 15.5e6)
        sess.set_linear_power(q_rod)
        m = sess.solve()
        return m, sess.state.pressure.copy(), sess.state.enthalpy.copy()

    ser = _run(SerialCommunicator())
    mpi_all = run_inprocess_mpi(6, _run)
    for r in range(6):
        assert mpi_all[r][0]["converged"]
        np.testing.assert_allclose(mpi_all[r][1], ser[1], rtol=1e-8, atol=1e-1)
        np.testing.assert_allclose(mpi_all[r][2], ser[2], rtol=1e-8, atol=1e-1)


# =============================================================================
# 5. Rank-0 Centralized I/O & Distributed ParaView .pvtu Export
# =============================================================================


def test_mpi_runner_rank0_io_and_distributed_pvtu(tmp_path: Path) -> None:
    yaml_text = """
case:
  name: mpi_pvtu_case
geometry:
  type: bundle
  n_rods: 3
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 2.0 m
  n_z: 8
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3000.0
  t_inlet: 292 C
  q_rod_avg: 18 kW/m
  axial_profile: sine
fluid:
  source: analytic
fuel:
  enabled: false
solver:
  two_phase: false
  max_outer_iter: 120
parallel:
  mode: mpi
  threads: 1
  mpi:
    enabled: true
    ranks: 3
    partitioner: graph_bfs
    vtk_distributed: true
outputs:
  vtk: true
  outlet_csv: true
  summary_json: true
"""
    sim = SimulationInput.from_yaml(yaml_text)
    out_dir = tmp_path / "mpi_out"

    def _run_rank(comm):
        res = run_simulation_input(sim, output_dir=out_dir, save_bundle=False, comm=comm)
        return res.summary_dict(), {k: str(v) for k, v in res.exported_files.items()}

    results = run_inprocess_mpi(3, _run_rank)
    summary0, files0 = results[0]
    assert summary0["parallel"]["mpi_ranks"] == 3
    assert summary0["parallel"]["vtk_distributed"] is True
    assert "vtk_pvtu" in files0
    pvtu_path = Path(files0["vtk_pvtu"])
    assert pvtu_path.is_file()

    # Validate XML structure and piece files
    tree = ET.parse(pvtu_path)
    root = tree.getroot()
    pieces = [el.attrib["Source"] for el in root.findall(".//Piece")]
    assert len(pieces) == 3
    for piece_name in pieces:
        piece_file = pvtu_path.parent / piece_name
        assert piece_file.is_file()
        assert "mpi_rank" in piece_file.read_text(encoding="utf-8", errors="ignore")


# =============================================================================
# 6. Distributed Dakota / NSGA-II MPI Pool & Local Worker Guard
# =============================================================================


def test_dakota_study_mpi_pool_lhs_and_nsga2(tmp_path: Path) -> None:
    ref_yaml = tmp_path / "ref_bundle.yaml"
    ref_yaml.write_text(
        """
case:
  name: ref_mpi_opt
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 1.8 m
  n_z: 8
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3000.0
  t_inlet: 292 C
  q_rod_avg: 18 kW/m
fluid:
  source: analytic
fuel:
  enabled: false
solver:
  two_phase: false
  max_outer_iter: 80
""",
        encoding="utf-8",
    )

    spec = OptimizationCaseSpec(
        name="mpi_opt_test",
        base_config={},
        reference_case=str(ref_yaml),
        variables=(
            VariableSpec(
                name="mass_flux",
                target="operating.mass_flux",
                lower=2600.0,
                upper=3600.0,
                initial=3000.0,
            ),
            VariableSpec(
                name="q_rod",
                target="operating.q_rod_avg",
                lower=14000.0,
                upper=22000.0,
                initial=18000.0,
            ),
        ),
        responses=(
            ResponseSpec(name="min_dnbr", metric="min_dnbr", kind="objective", sense="maximize"),
            ResponseSpec(
                name="delta_p", metric="delta_p_core_pa", kind="objective", sense="minimize"
            ),
        ),
        algorithm=AlgorithmConfig(method="lhs", samples=6, population_size=4, seed=42),
        execution=ExecutionConfig(
            engine="native",
            n_workers=1,
            threads_per_worker=1,
            mpi_enabled=True,
            mpi_ranks=3,
        ),
    )

    def _run_lhs(comm):
        runner = StudyRunner()
        res = runner.run(spec, method="lhs", n_samples=6, seed=42, persist_bundle=False, comm=comm)
        return res.n_total, res.n_ok, res.pareto.n_front

    lhs_out = run_inprocess_mpi(3, _run_lhs)
    assert lhs_out[0][0] == 6
    assert lhs_out[0][1] == 6
    assert lhs_out[0][2] >= 1

    def _run_nsga2(comm):
        runner = StudyRunner()
        res = runner.run(
            spec, method="nsga2", n_samples=8, seed=7, persist_bundle=False, comm=comm
        )
        return res.n_total, res.n_ok, res.pareto.n_front

    nsga_out = run_inprocess_mpi(3, _run_nsga2)
    assert nsga_out[0][0] == 8
    assert nsga_out[0][1] == 8
    assert nsga_out[0][2] >= 1


# =============================================================================
# 7. Hybrid OpenMC MPI + OpenMP Commands & Launcher / Job Scripts
# =============================================================================


def test_openmc_hybrid_mpi_commands_and_hpc_launcher(tmp_path: Path) -> None:
    assert win_to_wsl_path(r"D:\trab\PySubchannel\case.yaml") == "/mnt/d/trab/PySubchannel/case.yaml"

    mpi_native = MPIParallelConfig(
        enabled=True,
        ranks=4,
        launcher="mpirun",
        map_by="ppr:2:socket",
        bind_to="core",
        oversubscribe=True,
    )
    cmd_nat, env_nat = build_openmc_native_command(threads=2, mpi_config=mpi_native, env={})
    assert cmd_nat[0] == "mpirun"
    assert "-np" in cmd_nat and "4" in cmd_nat
    assert "--oversubscribe" in cmd_nat
    assert cmd_nat[-3:] == ["openmc", "-s", "2"]
    assert env_nat["OMP_NUM_THREADS"] == "2"

    mpi_srun = MPIParallelConfig(enabled=True, ranks=8, launcher="srun")
    cmd_srun, _ = build_openmc_native_command(threads=4, mpi_config=mpi_srun, env={})
    assert cmd_srun[:3] == ["srun", "-n", "8"]
    assert cmd_srun[-3:] == ["openmc", "-s", "4"]

    mpi_wsl = MPIParallelConfig(
        enabled=True, ranks=2, launcher="wsl_mpirun", wsl_distro="Ubuntu"
    )
    cmd_wsl, _ = build_openmc_native_command(threads=2, mpi_config=mpi_wsl, env={})
    assert cmd_wsl[:3] == ["wsl", "-d", "Ubuntu"]
    assert "mpirun" in cmd_wsl
    assert "openmc" in cmd_wsl

    cmd_dock = build_openmc_docker_command(
        ["docker", "run", "--rm"],
        "openmc/openmc:latest",
        threads=2,
        mpi_config=mpi_native,
    )
    assert cmd_dock[0] == "docker"
    assert "--allow-run-as-root" in cmd_dock
    assert "mpirun" in cmd_dock
    assert cmd_dock[-3:] == ["openmc", "-s", "2"]

    mpi_cmd, mpi_env = build_mpi_command(
        ["pysubchannel", "run", "case.yaml"],
        mpi_native,
        ranks=4,
        threads_per_rank=2,
    )
    assert mpi_cmd[0] == "mpirun" and "-np" in mpi_cmd and "4" in mpi_cmd
    assert mpi_env["NUMBA_NUM_THREADS"] == "2"

    slurm = generate_hpc_job_script(
        "core.yaml", scheduler="slurm", nodes=2, ntasks_per_node=4, threads_per_task=4
    )
    assert "#SBATCH --nodes=2" in slurm
    assert "#SBATCH --ntasks-per-node=4" in slurm
    assert "#SBATCH --cpus-per-task=4" in slurm
    assert "srun -n 8" in slurm

    pbs = generate_hpc_job_script(
        "core.yaml", scheduler="pbs", nodes=2, ntasks_per_node=4, threads_per_task=2
    )
    assert "#PBS -l select=2:ncpus=8:mpiprocs=4:ompthreads=2" in pbs
    assert "mpirun -np 8" in pbs

    sh = generate_hpc_job_script(
        "core.yaml", scheduler="openmpi", nodes=1, ntasks_per_node=4, threads_per_task=2
    )
    assert "export NUMBA_NUM_THREADS=2" in sh
    assert "mpirun -np 4" in sh

    env_rep = get_parallel_environment_report()
    assert env_rep["runtime"]["cpu_count"] >= 1
    assert "launchers" in env_rep


# =============================================================================
# 8. YAML Round-Trip, Banana Diagnostics, CLI & Web GUI Endpoints
# =============================================================================


def test_yaml_parallel_roundtrip_legacy_alias_and_banana() -> None:
    yaml_txt = """
case:
  name: par_yaml_test
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 1.5 m
  n_z: 8
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3000.0
  t_inlet: 292 C
  q_rod_avg: 15 kW/m
parallel:
  mode: hybrid
  threads: 2
  threading_layer: workqueue
  min_channels_parallel: 16
  min_rods_parallel: 32
  guard_blas_threads: true
  mpi:
    enabled: true
    ranks: 4
    partitioner: coarse_group
    launcher: srun
    oversubscribe: true
    vtk_distributed: true
"""
    sim = SimulationInput.from_yaml(yaml_txt)
    assert sim.parallel.mode == "hybrid"
    assert sim.parallel.threads == 2
    assert sim.parallel.threading_layer == "workqueue"
    assert sim.parallel.min_channels_parallel == 16
    assert sim.parallel.mpi.enabled is True
    assert sim.parallel.mpi.ranks == 4
    assert sim.parallel.mpi.partitioner == "coarse_group"
    assert sim.parallel.mpi.vtk_distributed is True

    d = sim.to_dict()
    assert "parallel" in d
    assert d["parallel"]["mpi"]["ranks"] == 4

    # Legacy solver.parallel: false compatibility
    legacy_yaml = yaml_txt.split("parallel:")[0] + "solver:\n  parallel: false\n"
    sim_leg = SimulationInput.from_yaml(legacy_yaml)
    assert sim_leg.parallel.mode == "serial"
    assert sim_leg.solver.parallel is False

    # Banana diagnostic on bad parallel.mode
    bad_yaml = yaml_txt.replace("mode: hybrid", "mode: banana_mode")
    with pytest.raises(InputValidationError) as exc:
        SimulationInput.from_yaml(bad_yaml)
    assert any("parallel.mode" in issue.path for issue in exc.value.issues)


def test_cli_parallel_subcommands_and_dry_run(tmp_path: Path, capsys) -> None:
    rc = cli_main(["parallel", "info", "--json"])
    assert rc == 0
    info_out = json.loads(capsys.readouterr().out)
    assert info_out["runtime"]["cpu_count"] >= 1
    assert "mpi4py_available" in info_out["runtime"]

    script_file = tmp_path / "job.sbatch"
    rc2 = cli_main(
        [
            "parallel",
            "job-script",
            "bundle.yaml",
            "--scheduler",
            "slurm",
            "--ntasks-per-node",
            "4",
            "--threads",
            "2",
            "--output",
            str(script_file),
        ]
    )
    assert rc2 == 0
    assert script_file.is_file()
    assert "#SBATCH --ntasks-per-node=4" in script_file.read_text(encoding="utf-8")

    case_yaml = tmp_path / "case.yaml"
    case_yaml.write_text(
        """
case:
  name: cli_dry_par
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 1.5 m
  n_z: 6
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3000.0
  t_inlet: 292 C
  q_rod_avg: 15 kW/m
fluid:
  source: analytic
""",
        encoding="utf-8",
    )
    capsys.readouterr()
    rc3 = cli_main(
        [
            "run",
            str(case_yaml),
            "--output-dir",
            str(tmp_path / "out"),
            "--dry-run",
            "--parallel-mode",
            "local",
            "--threads",
            "2",
            "--json",
        ]
    )
    assert rc3 == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["status"] == "dry_run_ok"


def test_gui_parallel_endpoints_and_yaml_bridge_roundtrip(tmp_path: Path) -> None:
    base_yaml = """
case:
  name: gui_par_test
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 1.5 m
  n_z: 6
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3000.0
  t_inlet: 292 C
  q_rod_avg: 15 kW/m
"""
    patched = patch_yaml_from_form(
        base_yaml,
        {
            "mode": "bundle",
            "parallel_mode": "hybrid",
            "parallel_threads": 2,
            "parallel_min_channels": 32,
            "mpi_enabled": True,
            "mpi_ranks": 4,
            "mpi_partitioner": "graph_bfs",
            "mpi_launcher": "mpirun",
            "mpi_vtk_distributed": True,
        },
    )
    assert patched["ok"] is True
    parsed = parse_yaml_for_gui(patched["yaml"])
    assert parsed["ok"] is True
    fs = parsed["form_state"]
    assert fs["parallel_mode"] == "hybrid"
    assert fs["parallel_threads"] == 2
    assert fs["mpi_enabled"] is True
    assert fs["mpi_ranks"] == 4
    assert fs["mpi_partitioner"] == "graph_bfs"
    assert fs["mpi_vtk_distributed"] is True

    # Live HTTP check of /api/parallel/info & /api/parallel/job-script
    httpd = create_server(host="127.0.0.1", port=0, workdir=tmp_path, persist_state=False)
    port = int(httpd.server_address[1])
    import threading

    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/parallel/info", timeout=5) as r:
            info = json.loads(r.read().decode("utf-8"))
        assert info["runtime"]["cpu_count"] >= 1
        assert "launchers" in info

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/parallel/job-script",
            data=json.dumps({"scheduler": "slurm", "ranks": 4, "threads_per_rank": 2}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            js = json.loads(r.read().decode("utf-8"))
        assert js["ok"] is True
        assert "#SBATCH --ntasks-per-node=4" in js["script"]
        assert js["filename"].endswith(".sbatch")
    finally:
        httpd.shutdown()
        httpd.server_close()


# =============================================================================
# 9. Run Log Header (Command Line) & End-of-Log Timing / Parallel Coupling Summary
# =============================================================================


def test_run_log_command_line_header_and_serial_footer(tmp_path: Path, capsys) -> None:
    case_yaml = tmp_path / "serial_log_case.yaml"
    case_yaml.write_text(
        """
case:
  name: serial_log_case
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 1.5 m
  n_z: 8
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3000.0
  t_inlet: 292 C
  q_rod_avg: 16 kW/m
fluid:
  source: analytic
fuel:
  enabled: true
solver:
  two_phase: false
  max_outer_iter: 80
outputs:
  vtk: false
  outlet_csv: false
  axial_csv: false
""",
        encoding="utf-8",
    )
    out_dir = tmp_path / "serial_out"
    rc = cli_main(
        [
            "run",
            str(case_yaml),
            "--output-dir",
            str(out_dir),
            "--parallel-mode",
            "serial",
            "--json",
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "ok"
    assert "timing" in summary
    assert summary["timing"]["total_wall_time_s"] > 0.0
    assert summary["timing"]["iterative_solve_time_s"] > 0.0
    assert summary["timing"]["n_processes"] == 1

    log_path = Path(summary["paths"]["log_file"])
    assert log_path.is_file()
    log_text = log_path.read_text(encoding="utf-8")
    # Command line recorded at the beginning (inside header)
    header_part = log_text.split("======================================================================================")[1]
    assert "Command Line" in header_part
    assert "pysubchannel run" in header_part
    assert "--parallel-mode serial" in header_part
    # Summary recorded at the end of the log
    footer_part = log_text[log_text.rfind("EXECUTION TIMING & PARALLEL PERFORMANCE SUMMARY") :]
    assert "Total Wall Clock Time" in footer_part
    assert "Iterative Solver Time" in footer_part
    assert "Fuel Conduction Time" in footer_part


def test_run_log_parallel_mpi_command_line_per_process_and_coupling_summary(
    tmp_path: Path,
) -> None:
    case_yaml = tmp_path / "mpi_log_case.yaml"
    case_yaml.write_text(
        """
case:
  name: mpi_log_case
geometry:
  type: bundle
  n_rods: 3
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 2.0 m
  n_z: 8
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3000.0
  t_inlet: 292 C
  q_rod_avg: 18 kW/m
  axial_profile: sine
fluid:
  source: analytic
fuel:
  enabled: true
solver:
  two_phase: false
  max_outer_iter: 120
parallel:
  mode: mpi
  threads: 1
  mpi:
    enabled: true
    ranks: 3
    partitioner: graph_bfs
outputs:
  vtk: false
  outlet_csv: false
  axial_csv: false
""",
        encoding="utf-8",
    )
    out_dir = tmp_path / "mpi_log_out"
    cmd_str = f"mpirun -np 3 pysubchannel run {case_yaml.name} --mpi --threads 1"

    def _run_rank(comm):
        res = execute_from_yaml(
            case_yaml,
            output_dir=out_dir,
            save_bundle=False,
            echo_to_console=False,
            command_line=cmd_str,
            comm=comm,
        )
        return res.timing_summary, {k: str(v) for k, v in res.exported_files.items()}

    out = run_inprocess_mpi(3, _run_rank)
    ts0, files0 = out[0]
    assert ts0 is not None
    assert ts0.n_processes == 3
    assert len(ts0.per_process) == 3
    assert ts0.total_wall_time_s > 0.0
    assert ts0.iterative_solve_time_s > 0.0
    assert ts0.parallel_coupling_time_s > 0.0
    assert all(p.wall_time_s > 0.0 for p in ts0.per_process)
    assert all(p.iterative_solve_time_s > 0.0 for p in ts0.per_process)
    assert all(p.halo_exchange_calls > 0 for p in ts0.per_process)
    assert all(p.allreduce_calls > 0 for p in ts0.per_process)

    log_path = Path(files0["run_log"])
    assert log_path.is_file()
    log_text = log_path.read_text(encoding="utf-8")
    # Header starts with the exact executed command line
    assert f"Command Line        : {cmd_str}" in log_text[:3000]
    # Footer summarizes wall clock, iterative solve, processes, per-process times, and parallel coupling
    footer_idx = log_text.rfind("EXECUTION TIMING & PARALLEL PERFORMANCE SUMMARY")
    assert footer_idx > 0
    footer = log_text[footer_idx:]
    assert "Total Wall Clock Time" in footer
    assert "Iterative Solver Time" in footer
    assert "Processes (Ranks)       : 3" in footer
    assert "Parallel Coupling Time" in footer
    assert "Halo Exchanges" in footer
    assert "Allreduce / Sync" in footer
    assert "Gather / Bcast" in footer
    assert "Process 0 (Rank 0)" in footer
    assert "Process 1 (Rank 1)" in footer
    assert "Process 2 (Rank 2)" in footer
    assert "Min / Mean / Max" in footer
    assert "load imbalance" in footer


def test_run_log_local_multithread_and_gui_timing_summary(tmp_path: Path) -> None:
    yaml_txt = """
case:
  name: gui_local_par_log
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 1.5 m
  n_z: 6
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3000.0
  t_inlet: 292 C
  q_rod_avg: 15 kW/m
fluid:
  source: analytic
fuel:
  enabled: false
solver:
  two_phase: false
  max_outer_iter: 80
parallel:
  mode: local
  threads: 2
outputs:
  vtk: false
  outlet_csv: false
  axial_csv: false
"""
    svc = SimulationService(workdir=tmp_path, persist_state=False)
    payload = svc.run_yaml_text(yaml_txt, save_results=False)
    assert "timing" in payload["meta"]
    assert payload["meta"]["timing"]["threads_per_process"] >= 1
    assert payload["meta"]["timing"]["iterative_solve_time_s"] > 0.0

    log_path = Path(payload["meta"]["run_log_file"])
    assert log_path.is_file()
    log_text = log_path.read_text(encoding="utf-8")
    assert "Command Line" in log_text[:3000]
    assert "pysubchannel-gui run" in log_text[:3000]
    assert "EXECUTION TIMING & PARALLEL PERFORMANCE SUMMARY" in log_text
    assert "Total Wall Clock Time" in log_text
    assert "Iterative Solver Time" in log_text
    assert "Process 0 (Rank 0)" in log_text


# =============================================================================
# 10. Optional Live OpenMPI mpirun Subprocess Test (Runs on Linux/HPC with mpi4py)
# =============================================================================


@pytest.mark.skipif(
    not (is_mpi4py_available() and shutil.which("mpirun")),
    reason="Requires mpi4py and mpirun in host Python environment",
)
def test_real_openmpi_mpirun_subprocess(tmp_path: Path) -> None:
    case_yaml = tmp_path / "live_mpi.yaml"
    case_yaml.write_text(
        """
case:
  name: live_openmpi_2rank
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 1.5 m
  n_z: 8
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3000.0
  t_inlet: 292 C
  q_rod_avg: 18 kW/m
fluid:
  source: analytic
fuel:
  enabled: false
solver:
  two_phase: false
parallel:
  mode: mpi
  threads: 1
  mpi:
    enabled: true
    ranks: 2
""",
        encoding="utf-8",
    )
    out_dir = tmp_path / "live_out"
    proc = subprocess.run(
        [
            "mpirun",
            "--oversubscribe",
            "-np",
            "2",
            sys.executable,
            "-m",
            "pysubchannel.io.cli",
            "run",
            str(case_yaml),
            "--output-dir",
            str(out_dir),
            "--mpi",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["converged"] is True
    assert summary["parallel"]["mpi_ranks"] == 2
