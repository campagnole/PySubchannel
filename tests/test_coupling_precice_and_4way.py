from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from pysubchannel.backends.base import SolverConfig
from pysubchannel.core.builders import PWRAssembly
from pysubchannel.core.fuel import FuelRodSpec
from pysubchannel.core.properties import build_analytic_pwr_table, enthalpy_from_pt
from pysubchannel.coupling.base import CouplingDependencyError
from pysubchannel.coupling.openmc_adapter import SurrogateNeutronicsDriver
from pysubchannel.coupling.orchestrator import (
    Multiphysics4WayConfig,
    Multiphysics4WayOrchestrator,
)
from pysubchannel.coupling.precice_adapter import (
    PRECICE_SCENARIOS,
    InMemoryPreciceBroker,
    PreciceCoupler,
    PreciceCouplingConfig,
    PreciceMeshInterface,
    create_precice_participant,
    generate_precice_config_xml,
)
from pysubchannel.coupling.relaxation import RelaxationConfig
from pysubchannel.session import SubchannelSession


def _make_session(n_z: int = 6) -> tuple[SubchannelSession, PWRAssembly]:
    fluid = build_analytic_pwr_table()
    assy = PWRAssembly(n_rods=2, pitch=12.6e-3, rod_diameter=9.5e-3, height=1.8, n_z=n_z)
    cfg = SolverConfig(max_outer_iter=150, tol_pressure=1.0e-6, tol_enthalpy=1.0e-6, two_phase=False)
    sess = SubchannelSession.from_assembly(assy, fluid, config=cfg, fuel_spec=FuelRodSpec())
    p_out = 15.5e6
    m_in = 3200.0 * sess.geom.area
    h_in = np.full(sess.geom.n_ch, enthalpy_from_pt(fluid, p_out, 565.0))
    sess.set_inlet_bc(m_in, h_in, p_out)
    sess.set_linear_power(np.full((n_z, 2, 2), 16.0e3, dtype=np.float64))
    return sess, assy


@pytest.mark.parametrize("scenario", PRECICE_SCENARIOS)
def test_precice_xml_generation_valid_for_all_scenarios(scenario: str) -> None:
    xml_text = generate_precice_config_xml(scenario, time_window_size=0.1, max_time=1.0)
    root = ET.fromstring(xml_text)
    assert root.tag == "precice-configuration"


def test_precice_requires_optional_package() -> None:
    with pytest.raises(CouplingDependencyError):
        create_precice_participant("PySubchannel", "precice-config.xml")


@pytest.mark.parametrize("inlet_mode", ["mass_flow_enthalpy", "velocity_temperature"])
def test_precice_2way_openfoam_and_vectorial_pout(inlet_mode: str) -> None:
    sess, _ = _make_session(n_z=6)
    n_ch = sess.geom.n_ch
    broker = InMemoryPreciceBroker(time_window_size=0.1, max_time=0.1, max_subiterations=1)
    part = broker.register_participant("PySubchannel")
    pos = np.column_stack([np.arange(n_ch) * 12.6e-3, np.zeros(n_ch), np.zeros(n_ch)])

    m0 = 3200.0 * sess._base_geom.area
    h0 = sess.state.enthalpy[0, :].copy()
    p_out_vec = 15.5e6 + np.linspace(-3.0e3, 3.0e3, n_ch)
    if inlet_mode == "mass_flow_enthalpy":
        broker.put_data("CFDInletMesh", "MassFlow", m0)
        broker.put_data("CFDInletMesh", "Enthalpy", h0)
    else:
        rho0 = 735.0
        v0 = m0 / (rho0 * sess._base_geom.area)
        broker.put_data("CFDInletMesh", "Velocity", v0)
        broker.put_data("CFDInletMesh", "Temperature", np.full(n_ch, 565.0))
    broker.put_data("CFDOutletMesh", "Pressure", p_out_vec)

    coupler = PreciceCoupler(
        sess,
        part,
        PreciceCouplingConfig(cfd_inlet_mode=inlet_mode),
        cfd_inlet=PreciceMeshInterface("CFDInletMesh", pos),
        cfd_outlet=PreciceMeshInterface("CFDOutletMesh", pos),
    )
    res = coupler.run()
    assert res.converged is True
    assert res.mass_conservation_err < 1.0e-12
    assert res.energy_conservation_err < 1.0e-11
    assert np.allclose(sess.state.pressure[-1, :], p_out_vec, rtol=0.0, atol=1.0e-6)


@pytest.mark.parametrize("struct_mode", ["robin_neumann", "dirichlet_deformation"])
def test_precice_3way_with_implicit_checkpointing(struct_mode: str) -> None:
    sess, assy = _make_session(n_z=6)
    n_ch = sess.geom.n_ch
    n_rods = assy.n_rods * assy.n_rods
    broker = InMemoryPreciceBroker(time_window_size=0.1, max_time=0.1, max_subiterations=2)
    part = broker.register_participant("PySubchannel")
    pos_ch = np.column_stack([np.arange(n_ch) * 12.6e-3, np.zeros(n_ch), np.zeros(n_ch)])
    pos_rods = np.zeros((6 * n_rods, 3), dtype=np.float64)

    broker.put_data("CFDInletMesh", "MassFlow", 3200.0 * sess._base_geom.area)
    broker.put_data("CFDInletMesh", "Enthalpy", sess.state.enthalpy[0, :].copy())
    broker.put_data("CFDOutletMesh", "Pressure", np.full(n_ch, 15.5e6))
    broker.put_data("StructuralRodsMesh", "CladOuterRadiusDelta", np.full(6 * n_rods, 20.0e-6))
    if struct_mode == "robin_neumann":
        broker.put_data("StructuralRodsMesh", "WallLinearHeatRate", np.full(6 * n_rods, 18.0e3))
        broker.put_data("StructuralRodsMesh", "FuelDopplerTemperature", np.full(6 * n_rods, 940.0))

    coupler = PreciceCoupler(
        sess,
        part,
        PreciceCouplingConfig(structural_mode=struct_mode),
        cfd_inlet=PreciceMeshInterface("CFDInletMesh", pos_ch),
        cfd_outlet=PreciceMeshInterface("CFDOutletMesh", pos_ch),
        structural_rods=PreciceMeshInterface("StructuralRodsMesh", pos_rods),
    )
    res = coupler.run()
    assert res.converged is True
    assert part.checkpoint_writes >= 1
    assert part.checkpoint_reads >= 1
    assert res.mass_conservation_err < 1.0e-12
    assert res.energy_conservation_err < 1.0e-11
    assert sess.geom.has_axial_deformation is True
    if struct_mode == "robin_neumann":
        assert sess._external_fuel_solver is True
        assert sess.fuel_state is None
    else:
        assert sess._external_fuel_solver is False
        assert sess.fuel_state is not None


def test_multiphysics_4way_orchestrator() -> None:
    sess, assy = _make_session(n_z=6)
    n_ch = sess.geom.n_ch
    n_rods = assy.n_rods * assy.n_rods
    tot_p = 4.0 * 18.0e3 * 1.8
    driver = SurrogateNeutronicsDriver(
        n_axial=6, n_lateral=n_ch, z_nodes=sess.geom.z_nodes, total_power_w=tot_p, seed=11
    )
    z_c = 0.5 * (sess.geom.z_nodes[:-1] + sess.geom.z_nodes[1:])
    dr_arr = np.broadcast_to((25.0e-6 * np.sin(math.pi * z_c / 1.8))[:, None], (6, n_rods)).copy()
    p_out_vec = 15.5e6 + np.linspace(-2.0e3, 2.0e3, n_ch)

    def _cfd_fn(out_b: dict) -> dict:
        del out_b
        return {
            "mass_flow_in": 3200.0 * sess._base_geom.area,
            "enthalpy_in": sess.state.enthalpy[0, :].copy(),
            "pressure_out": p_out_vec,
        }

    def _struct_fn(sb: dict, q_ch: np.ndarray) -> dict:
        q_rod_val = float(np.mean(q_ch)) * (n_ch / n_rods)
        return {
            "delta_r_clad": dr_arr,
            "q_wall_rod": np.full((6, n_rods), q_rod_val),
            "t_fuel_doppler": sb["t_bulk"] + 310.0,
        }

    orch = Multiphysics4WayOrchestrator(
        sess,
        driver,
        Multiphysics4WayConfig(
            total_power_w=tot_p,
            max_outer_iterations=15,
            relaxation=RelaxationConfig(scheme="aitken", omega=0.5),
        ),
        cfd_exchange_fn=_cfd_fn,
        structural_exchange_fn=_struct_fn,
    )
    res = orch.run()
    assert res.converged is True
    assert res.power_conservation_err < 1.0e-12
    assert res.mass_conservation_err < 1.0e-12
    assert res.energy_conservation_err < 1.0e-11
    assert sess.geom.has_axial_deformation is True
