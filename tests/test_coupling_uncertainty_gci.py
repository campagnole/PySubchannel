from __future__ import annotations

import math

import numpy as np

from pysubchannel.backends.base import SolverConfig
from pysubchannel.core.builders import PWRAssembly
from pysubchannel.core.properties import build_analytic_pwr_table, enthalpy_from_pt
from pysubchannel.coupling.common.relaxation import RelaxationConfig
from pysubchannel.coupling.common.uncertainty import (
    compute_gci_profile,
    compute_gci_scalar,
    run_gci_discretization_study,
)
from pysubchannel.coupling.openmc import (
    OpenMCCoupler,
    OpenMCCouplingConfig,
    SurrogateNeutronicsDriver,
)
from pysubchannel.session import SubchannelSession


def test_gci_scalar_recovers_exact_second_order() -> None:
    """For f(h) = f0 + C h^2, GCI must recover p = 2.0 and phi_ext = f0 exactly."""
    f0 = 602.5
    c = 120.0
    h_f, h_m, h_c = 0.05, 0.10, 0.20
    res = compute_gci_scalar(
        phi_fine=f0 + c * h_f**2,
        phi_mid=f0 + c * h_m**2,
        phi_coarse=f0 + c * h_c**2,
        h_fine=h_f,
        h_mid=h_m,
        h_coarse=h_c,
        name="T_out",
    )
    assert res.convergence_type == "monotonic"
    assert math.isclose(res.apparent_order_p, 2.0, rel_tol=1.0e-10, abs_tol=1.0e-10)
    assert math.isclose(res.phi_ext_21, f0, rel_tol=1.0e-10, abs_tol=1.0e-10)
    assert res.safety_factor == 1.25


def test_gci_scalar_non_integer_ratio_oscillatory_and_combined_uncertainty() -> None:
    """Test r21 != r32, oscillatory convergence (F_s=3.0), and quadrature sum U_num."""
    f0 = 1.004
    c = 0.5
    h_f, h_m, h_c = 0.1, 0.17, 0.28
    res = compute_gci_scalar(
        phi_fine=f0 + c * h_f**2,
        phi_mid=f0 + c * h_m**2,
        phi_coarse=f0 + c * h_c**2,
        h_fine=h_f,
        h_mid=h_m,
        h_coarse=h_c,
        name="k_eff",
        mc_sigma=1.5e-4,
        mc_coverage_k=2.0,
        u_iter=5.0e-5,
    )
    assert math.isclose(res.apparent_order_p, 2.0, rel_tol=1.0e-7, abs_tol=1.0e-7)
    assert math.isclose(res.phi_ext_21, f0, rel_tol=1.0e-8, abs_tol=1.0e-8)
    expected_u = math.sqrt(res.u_discretization**2 + (2.0 * 1.5e-4) ** 2 + (5.0e-5) ** 2)
    assert math.isclose(res.u_numerical_total, expected_u, rel_tol=1.0e-12)

    osc = compute_gci_scalar(
        phi_fine=10.02,
        phi_mid=9.96,
        phi_coarse=10.10,
        h_fine=0.1,
        h_mid=0.2,
        h_coarse=0.4,
        name="osc_qoi",
    )
    assert osc.convergence_type == "oscillatory"
    assert osc.safety_factor == 3.0


def test_gci_profile_and_coupled_3mesh_study() -> None:
    """Validate compute_gci_profile via MeshMapper and a coupled 3-mesh [4, 8, 16] study."""
    def _prof(n_z: int) -> tuple[np.ndarray, np.ndarray]:
        z = np.linspace(0.0, 1.0, n_z + 1)
        zc = 0.5 * (z[:-1] + z[1:])
        h = 1.0 / n_z
        return z, 580.0 + 25.0 * np.sin(math.pi * zc) + 8.0 * h**2

    zf, yf = _prof(16)
    zm, ym = _prof(8)
    zc, yc = _prof(4)
    p_res = compute_gci_profile(zf, yf, zm, ym, zc, yc, name="T_ax")
    assert p_res.z_common.shape == (16,)
    assert p_res.gci_l2 >= 0.0
    assert np.all(np.isfinite(p_res.gci_local))

    fluid = build_analytic_pwr_table()

    def _run_mesh(n_z: int) -> dict:
        assy = PWRAssembly(n_rods=2, pitch=12.6e-3, rod_diameter=9.5e-3, height=1.8, n_z=n_z)
        cfg = SolverConfig(max_outer_iter=120, tol_pressure=1.0e-6, tol_enthalpy=1.0e-6)
        sess = SubchannelSession.from_assembly(assy, fluid, config=cfg)
        m_in = 3200.0 * sess.geom.area
        h_in = np.full(sess.geom.n_ch, enthalpy_from_pt(fluid, 15.5e6, 565.0))
        sess.set_inlet_bc(m_in, h_in, 15.5e6)
        tot_p = 1.2e5
        drv = SurrogateNeutronicsDriver(
            n_axial=n_z, n_lateral=sess.geom.n_ch, z_nodes=sess.geom.z_nodes, total_power_w=tot_p
        )
        cpl = OpenMCCoupler(
            sess,
            drv,
            OpenMCCouplingConfig(
                total_power_w=tot_p,
                relaxation=RelaxationConfig(scheme="aitken", omega=0.5),
                max_iterations=10,
            ),
            z_nodes_neutronics=sess.geom.z_nodes,
        )
        res = cpl.run_steady()
        return {
            "scalars": {
                "T_out_max_K": float(np.max(sess.state.temperature[-1, :])),
                "k_eff": float(res.k_eff or 1.0),
            },
            "z_nodes": sess.geom.z_nodes.copy(),
            "profiles": {"rho_ax": np.mean(sess.state.density[1:, :], axis=1)},
        }

    report = run_gci_discretization_study(
        _run_mesh,
        [4, 8, 16],
        scalar_keys=("T_out_max_K", "k_eff"),
        profile_keys=("rho_ax",),
        domain_length=1.8,
    )
    assert "T_out_max_K" in report.scalars
    assert "k_eff" in report.scalars
    assert "rho_ax" in report.profiles
    assert report.profiles["rho_ax"].z_common.shape == (16,)
