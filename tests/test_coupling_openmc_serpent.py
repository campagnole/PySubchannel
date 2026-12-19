from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from pysubchannel.backends.base import SolverConfig
from pysubchannel.core.builders import PWRAssembly
from pysubchannel.core.fuel import FuelRodSpec
from pysubchannel.core.properties import build_analytic_pwr_table, enthalpy_from_pt
from pysubchannel.coupling.base import CouplingDependencyError
from pysubchannel.coupling.openmc_adapter import (
    EV_TO_JOULE,
    OpenMCCoupler,
    OpenMCCouplingConfig,
    OpenMCLibDriver,
    OpenMCSubprocessDriver,
    OpenMCTallyResult,
    SurrogateNeutronicsDriver,
    normalize_heating_to_power_w,
)
from pysubchannel.coupling.relaxation import RelaxationConfig
from pysubchannel.coupling.serpent_adapter import (
    SerpentIFCDriver,
    read_serpent_ifc_power,
    read_serpent_keff,
    write_serpent_ifc_regular_mesh,
    write_serpent_ifc_unstructured_cells,
)
from pysubchannel.session import SubchannelSession


def _make_bundle(n_z: int = 8, *, with_fuel: bool = True, t_in_c: float = 295.0) -> SubchannelSession:
    fluid = build_analytic_pwr_table()
    assy = PWRAssembly(n_rods=2, pitch=12.6e-3, rod_diameter=9.5e-3, height=2.4, n_z=n_z)
    cfg = SolverConfig(max_outer_iter=150, tol_pressure=1.0e-6, tol_enthalpy=1.0e-6, two_phase=True)
    sess = SubchannelSession.from_assembly(
        assy, fluid, config=cfg, fuel_spec=FuelRodSpec() if with_fuel else None
    )
    p_out = 15.5e6
    m_in = 3000.0 * sess.geom.area
    h_in = np.full(sess.geom.n_ch, enthalpy_from_pt(fluid, p_out, t_in_c + 273.15))
    sess.set_inlet_bc(m_in, h_in, p_out)
    return sess


def test_heating_unit_conversion_and_power_normalization() -> None:
    raw_ev = np.array([[1.0e6, 2.0e6], [3.0e6, 4.0e6]], dtype=np.float64)
    tally = OpenMCTallyResult(
        heating_raw=raw_ev,
        heating_std=raw_ev * 0.01,
        k_eff=1.002,
        k_eff_std=2.0e-4,
        unit="eV/src",
        source_rate_n_s=1.0e17,
    )
    p_w, p_std = normalize_heating_to_power_w(tally, 5.0e5, normalize=True)
    assert math.isclose(float(np.sum(p_w)), 5.0e5, rel_tol=1.0e-14)
    assert p_std is not None and p_std.shape == raw_ev.shape

    p_abs, _ = normalize_heating_to_power_w(tally, 5.0e5, normalize=False)
    assert np.allclose(p_abs, raw_ev * EV_TO_JOULE * 1.0e17, rtol=1.0e-14)


@pytest.mark.parametrize("scheme", ["picard", "robbins_monro", "aitken"])
def test_openmc_coupler_convergence_and_real_doppler_feedback(scheme: str) -> None:
    """Testa convergência Picard/Robbins-Monro/Aitken e feedback Doppler real com fuel_spec."""
    sess = _make_bundle(n_z=8, with_fuel=True)
    tot_p = 4.0 * 22.0e3 * 2.4
    drv = SurrogateNeutronicsDriver(
        n_axial=8,
        n_lateral=sess.geom.n_ch,
        z_nodes=sess.geom.z_nodes,
        total_power_w=tot_p,
        mc_noise_rel=0.002 if scheme == "robbins_monro" else 0.0,
        k_eff_noise_pcm=2.0 if scheme == "robbins_monro" else 0.0,
        seed=42,
    )
    cfg = OpenMCCouplingConfig(
        total_power_w=tot_p,
        mapping_mode="one_to_one",
        relaxation=RelaxationConfig(scheme=scheme, omega=0.5),
        max_iterations=25,
        tol_power=1.0e-3 if scheme == "robbins_monro" else 1.0e-4,
        use_mc_sigma_criterion=(scheme == "robbins_monro"),
    )
    coupler = OpenMCCoupler(sess, drv, cfg, z_nodes_neutronics=sess.geom.z_nodes)
    res = coupler.run_steady()

    assert res.converged is True
    assert res.power_conservation_err < 1.0e-12
    assert res.mass_conservation_err < 1.0e-12
    assert res.energy_conservation_err < 1.0e-11
    # Catch B: com fuel_spec, solver 1D de vareta deve rodar e gerar Doppler real (> t_cool + 50 K)
    assert sess.fuel_state is not None
    fb = sess.get_neutronics_feedback()
    assert float(np.mean(fb["t_fuel"])) > float(np.mean(fb["t_cool"])) + 50.0


def test_boiling_causes_downward_axial_power_shift() -> None:
    """Ebulição no topo reduz densidade e desloca centro de massa axial da potência para baixo."""
    s_cold = _make_bundle(n_z=10, with_fuel=True, t_in_c=270.0)
    s_hot = _make_bundle(n_z=10, with_fuel=True, t_in_c=320.0)
    tot_p = 4.0 * 30.0e3 * 2.4

    def _run(sess: SubchannelSession) -> float:
        drv = SurrogateNeutronicsDriver(
            n_axial=10,
            n_lateral=sess.geom.n_ch,
            z_nodes=sess.geom.z_nodes,
            total_power_w=tot_p,
            axial_tilt_sensitivity=0.8,
        )
        cpl = OpenMCCoupler(
            sess,
            drv,
            OpenMCCouplingConfig(
                total_power_w=tot_p,
                relaxation=RelaxationConfig(scheme="aitken", omega=0.5),
                max_iterations=18,
            ),
            z_nodes_neutronics=sess.geom.z_nodes,
        )
        cpl.run_steady()
        zc = 0.5 * (sess.geom.z_nodes[:-1] + sess.geom.z_nodes[1:])
        q_ax = np.sum(sess.state.linear_power, axis=1)
        return float(np.sum(zc * q_ax) / np.sum(q_ax))

    assert _run(s_hot) < _run(s_cold)


def test_openmc_subprocess_driver_and_dependency_guard(tmp_path: Path) -> None:
    mat_xml = tmp_path / "materials.xml"
    mat_xml.write_text(
        '<?xml version="1.0"?><materials>'
        '<material id="1" name="water"><density units="g/cm3" value="0.730"/></material>'
        '<material id="2" name="fuel" temperature="900.0"/>'
        "</materials>",
        encoding="utf-8",
    )
    called: list[list[str]] = []

    def _fake_runner(cmd: list[str], cwd: Path) -> int:
        called.append(cmd)
        (cwd / "statepoint.10.h5").write_bytes(b"fake")
        return 0

    def _fake_reader(sp_path: Path, tally_id: int) -> OpenMCTallyResult:
        del sp_path, tally_id
        return OpenMCTallyResult(
            heating_raw=np.ones(4, dtype=np.float64) * 1.0e5,
            heating_std=np.ones(4, dtype=np.float64) * 1.0e3,
            k_eff=1.001,
            k_eff_std=1.0e-4,
            unit="W",
        )

    drv = OpenMCSubprocessDriver(
        tmp_path,
        cool_material_ids=[1],
        fuel_material_ids=[2],
        runner_fn=_fake_runner,
        statepoint_reader=_fake_reader,
    )
    drv.initialize()
    drv.update_materials(np.array([975.0]), np.array([580.0]), np.array([0.705]))
    xml_txt = mat_xml.read_text(encoding="utf-8")
    assert "0.70500000" in xml_txt
    assert "975.0000" in xml_txt
    tally = drv.run_transport()
    assert len(called) == 1
    assert tally.k_eff == 1.001

    lib_drv = OpenMCLibDriver(
        fuel_cell_ids=[],
        cool_cell_ids=[],
        cool_material_ids=[1],
        heating_tally_id=1,
    )
    with pytest.raises(CouplingDependencyError):
        lib_drv.initialize()


def test_serpent_ifc_regular_unstructured_and_res_parser(tmp_path: Path) -> None:
    # Regular mesh tipo 2 (densidade negativa g/cm³ e coordenadas em cm)
    ifc2 = tmp_path / "water.ifc"
    write_serpent_ifc_regular_mesh(
        ifc2,
        np.array([0.0, 0.1]),
        np.array([0.0, 0.1]),
        np.array([0.0, 0.5, 1.0]),
        np.array([720.0, 680.0]),
        np.array([570.0, 595.0]),
    )
    txt2 = ifc2.read_text(encoding="utf-8").splitlines()
    assert txt2[0].startswith("2 water")
    assert "-0.72000000" in txt2[4]
    assert "100.000000" in txt2[3]

    # Não estruturado tipo 7 (célula-a-célula 1:1)
    ifc7 = tmp_path / "fuel.ifc"
    pts = np.array([[0.01, 0.02, 0.25], [0.01, 0.02, 0.75]])
    write_serpent_ifc_unstructured_cells(
        ifc7, pts, np.array([10400.0, 10350.0]), np.array([920.0, 980.0])
    )
    txt7 = ifc7.read_text(encoding="utf-8").splitlines()
    assert txt7[0].startswith("7 fuel")
    assert "-10.40000000" in txt7[2]

    # Power + IMP_KEFF parser via SerpentIFCDriver
    pow_file = tmp_path / "power.out"
    res_file = tmp_path / "case_res.m"
    pow_file.write_text("12500.0 0.01\n17500.0 0.01\n", encoding="utf-8")
    res_file.write_text("IMP_KEFF (idx, [1: 2]) = [ 1.00325E+00 0.00018 ];\n", encoding="utf-8")
    p_arr, p_std = read_serpent_ifc_power(pow_file)
    assert math.isclose(float(np.sum(p_arr)), 30000.0)
    assert p_std is not None
    k_val, k_std = read_serpent_keff(res_file)
    assert math.isclose(k_val, 1.00325)
    assert k_std > 0.0

    s_drv = SerpentIFCDriver(
        ifc7, pow_file, res_file, cell_centroids_m=pts, runner_fn=lambda cmd, cwd: 0
    )
    s_drv.initialize()
    s_drv.update_materials(np.array([910.0, 950.0]), np.array([580.0, 590.0]), np.array([0.71, 0.69]))
    tally = s_drv.run_transport()
    assert math.isclose(tally.k_eff, 1.00325)
    assert tally.unit == "W"
