"""Exemplo didático: acoplamento OpenMC/Serpent (fine-mesh 1:1) + GCI (Vieira et al., 2020).

Executa sem binários externos usando `SurrogateNeutronicsDriver`.
"""

from __future__ import annotations

import numpy as np

from pysubchannel.backends.base import SolverConfig
from pysubchannel.core.builders import PWRAssembly
from pysubchannel.core.fuel import FuelRodSpec
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.coupling import (
    OpenMCCoupler,
    OpenMCCouplingConfig,
    RelaxationConfig,
    SurrogateNeutronicsDriver,
    run_gci_discretization_study,
)
from pysubchannel.session import SubchannelSession


def run_coupled_case(n_z: int, *, scheme: str = "aitken", mc_noise_rel: float = 0.0) -> dict[str, object]:
    assy = PWRAssembly(n_rods=2, pitch=12.6e-3, rod_diameter=9.5e-3, height=3.66, n_z=n_z)
    fluid = build_analytic_pwr_table(constant_properties=False)
    sess = SubchannelSession.from_assembly(
        assy,
        fluid,
        config=SolverConfig(max_outer_iter=150, tol_pressure=1e-9, tol_enthalpy=1e-9, two_phase=True),
        fuel_spec=FuelRodSpec(n_fuel_rings=6, n_clad_rings=2),
    )
    m_in = 3200.0 * sess.geom.area
    h_in = np.full(sess.geom.n_ch, 1.32e6, dtype=np.float64)
    sess.set_inlet_bc(m_in, h_in, pressure_out=15.5e6)

    p_tot = 4.0 * 24.0e3 * 3.66
    driver = SurrogateNeutronicsDriver(
        n_z,
        sess.geom.n_ch,
        z_nodes=sess.geom.z_nodes,
        total_power_w=p_tot,
        axial_tilt_sensitivity=0.45,
        mc_noise_rel=mc_noise_rel,
        seed=42,
    )
    coupler = OpenMCCoupler(
        sess,
        driver,
        OpenMCCouplingConfig(
            total_power_w=p_tot,
            mapping_mode="one_to_one",
            relaxation=RelaxationConfig(scheme=scheme, omega=0.5),
            max_iterations=20,
            tol_power=1.0e-4,
            use_mc_sigma_criterion=(mc_noise_rel > 0.0),
        ),
    )
    res = coupler.run_steady()
    sys_r = sess.get_system_response()
    return {
        "result": res,
        "z_nodes": sess.geom.z_nodes,
        "scalars": {
            "k_eff": float(res.k_eff or 0.0),
            "delta_p_core_pa": float(sys_r["delta_p_core"]),
            "t_out_k": float(sys_r["t_out_mixed"]),
        },
        "profiles": {
            "t_cool_axial_k": np.mean(0.5 * (sess.state.temperature[:-1, :] + sess.state.temperature[1:, :]), axis=1),
        },
    }


def main() -> None:
    print("=== Acoplamento 1:1 OpenMC (surrogate) <-> PySubchannel ===")
    out = run_coupled_case(12, scheme="aitken")
    res = out["result"]
    print(f"Convergido: {res.converged} em {res.iterations} iterações | k_eff = {res.k_eff:.5f}")  # type: ignore[attr-defined]
    print(
        f"Conservação -> potência={res.power_conservation_err:.2e}  "  # type: ignore[attr-defined]
        f"massa={res.mass_conservation_err:.2e}  energia={res.energy_conservation_err:.2e}"  # type: ignore[attr-defined]
    )

    print("\n=== Estudo GCI (Vieira et al., 2020; Celik et al., 2008) — n_z = [6, 12, 24] ===")
    gci = run_gci_discretization_study(lambda nz: run_coupled_case(nz), (6, 12, 24), domain_length=3.66)
    for name, sc in gci.scalars.items():
        print(
            f"  {name:<16}: fine={sc.phi_fine:.6g}  ext={sc.phi_ext_21:.6g}  "
            f"p={sc.apparent_order_p:.2f}  GCI={sc.gci_fine_21 * 100:.3f}% ({sc.convergence_type})"
        )


if __name__ == "__main__":
    main()
