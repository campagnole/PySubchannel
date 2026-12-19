from __future__ import annotations

import math
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pytest

from pysubchannel.backends.base import SolverConfig
from pysubchannel.core.builders import PWRAssembly
from pysubchannel.core.fuel import FuelRodSpec
from pysubchannel.core.properties import build_analytic_pwr_table, enthalpy_from_pt
from pysubchannel.coupling.base import CouplingDependencyError
from pysubchannel.coupling.fmi_adapter import (
    FMICoSimMaster,
    FmpySlaveWrapper,
    PySubchannelFMUSlave,
    SimplePrimaryLoopModel,
    export_fmu,
    generate_model_description_xml,
)
from pysubchannel.session import SubchannelSession


def _make_session(n_z: int = 6) -> SubchannelSession:
    fluid = build_analytic_pwr_table()
    assy = PWRAssembly(n_rods=2, pitch=12.6e-3, rod_diameter=9.5e-3, height=1.8, n_z=n_z)
    cfg = SolverConfig(max_outer_iter=150, tol_pressure=1.0e-6, tol_enthalpy=1.0e-6, two_phase=False)
    sess = SubchannelSession.from_assembly(assy, fluid, config=cfg, fuel_spec=FuelRodSpec())
    p_out = 15.5e6
    m_in = 3200.0 * sess.geom.area
    h_in = np.full(sess.geom.n_ch, enthalpy_from_pt(fluid, p_out, 565.0))
    sess.set_inlet_bc(m_in, h_in, p_out)
    sess.set_linear_power(np.full((n_z, 2, 2), 18.0e3, dtype=np.float64))
    return sess


@pytest.mark.parametrize("bc_type", ["enthalpy", "temperature"])
def test_fmu_slave_lifecycle_power_scaling_and_state_serialization(bc_type: str) -> None:
    sess = _make_session(n_z=6)
    slave = PySubchannelFMUSlave(sess, inlet_bc_type=bc_type, steady_step=True)
    slave.setup_experiment(start_time=0.0, stop_time=2.0)
    slave.enter_initialization_mode()
    slave.exit_initialization_mode()

    out0 = slave.get_outputs()
    assert out0["mass_balance_error"] < 1.0e-12
    assert out0["energy_balance_error"] < 1.0e-11
    p0 = out0["total_power_w"]
    assert p0 > 1.0e4

    # Snapshot + serialização
    st_saved = slave.get_fmu_state()
    blob = slave.serialize_fmu_state(st_saved)
    assert isinstance(blob, bytes) and len(blob) > 100

    # Catch A: power_factor sem cinética escala a potência proporcionalmente
    slave.set_inputs({"power_factor": 0.5})
    assert slave.do_step(0.0, 0.5) is True
    out1 = slave.get_outputs()
    assert math.isclose(out1["total_power_w"], 0.5 * p0, rel_tol=1.0e-12)

    # Deserialização e rollback bit-a-bit
    st_restored = slave.deserialize_fmu_state(blob)
    slave.set_fmu_state(st_restored)
    assert math.isclose(slave.get_outputs()["total_power_w"], p0, rel_tol=1.0e-14)

    # Reset e Terminate
    slave.reset()
    slave.terminate()
    with pytest.raises(RuntimeError):
        slave.do_step(0.0, 0.5)


def test_fmu_export_xml_and_optional_dependency_guards(tmp_path: Path) -> None:
    xml_txt = generate_model_description_xml("TestSubFMU", inlet_bc_type="temperature")
    root = ET.fromstring(xml_txt)
    assert root.tag == "fmiModelDescription"
    assert root.attrib["modelName"] == "TestSubFMU"

    yaml_src = tmp_path / "case.yaml"
    yaml_src.write_text("case:\n  name: demo\n", encoding="utf-8")
    fmu_path = export_fmu(yaml_src, tmp_path / "TestSubFMU.fmu", inlet_bc_type="enthalpy")
    assert fmu_path.is_file()
    with zipfile.ZipFile(fmu_path, "r") as zf:
        names = set(zf.namelist())
        assert "modelDescription.xml" in names
        assert "resources/case.yaml" in names

    with pytest.raises(CouplingDependencyError):
        export_fmu(yaml_src, tmp_path / "fail.fmu", build_with_pythonfmu=True)

    with pytest.raises(CouplingDependencyError):
        FmpySlaveWrapper(fmu_path).simulate()


@pytest.mark.parametrize("implicit", [False, True])
def test_fmi_cosim_master_explicit_and_implicit(implicit: bool) -> None:
    sess = _make_session(n_z=6)
    m_nom = float(np.sum(sess.state.mass_flow[0, :]))
    h_nom = float(np.mean(sess.state.enthalpy[0, :]))
    p_nom = float(np.mean(sess.state.pressure[-1, :]))

    slave = PySubchannelFMUSlave(sess, inlet_bc_type="enthalpy", steady_step=True)
    loop = SimplePrimaryLoopModel(
        mass_flow_nom=m_nom,
        h_cold_leg_nom=h_nom,
        pressure_out_nom=p_nom,
        tau_loop_s=4.0,
        pump_coastdown_tau_s=10.0,
    )
    master = FMICoSimMaster(slave, loop, implicit=implicit)
    res = master.run(t_start=0.0, t_end=1.5, dt=0.5)

    assert res.converged_all is True
    assert len(res.times_s) == 4
    assert res.max_mass_err < 1.0e-12
    assert res.max_energy_err < 1.0e-11
    if implicit:
        assert res.implicit_rollbacks >= 1
