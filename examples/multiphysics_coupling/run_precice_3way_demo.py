"""Exemplo didático: acoplamento 3-way (OpenFOAM + PySubchannel + OFFBEAT) e 4-way."""

from __future__ import annotations

import numpy as np

from pysubchannel.backends.base import SolverConfig
from pysubchannel.core.builders import PWRAssembly
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.coupling import (
    Multiphysics4WayConfig,
    Multiphysics4WayOrchestrator,
    RelaxationConfig,
    SurrogateNeutronicsDriver,
    generate_precice_config_xml,
)
from pysubchannel.session import SubchannelSession


def main() -> None:
    assy = PWRAssembly(n_rods=2, pitch=12.6e-3, rod_diameter=9.5e-3, height=3.66, n_z=10)
    fluid = build_analytic_pwr_table(constant_properties=False)
    sess = SubchannelSession.from_assembly(
        assy, fluid, config=SolverConfig(max_outer_iter=150, tol_pressure=1e-9, tol_enthalpy=1e-9)
    )
    m_in = 3200.0 * sess.geom.area
    h_in = np.full(sess.geom.n_ch, 1.28e6, dtype=np.float64)
    p_out_vec = np.linspace(15.49e6, 15.51e6, sess.geom.n_ch)
    sess.set_inlet_bc(m_in, h_in, pressure_out=p_out_vec)

    n_z = sess.geom.n_z
    n_rods = assy.n_rods * assy.n_rods
    p_tot = 4.0 * 20.0e3 * 3.66
    z_u = (np.arange(n_z) + 0.5) / n_z
    # Perfil de dilatação/ballooning radial realista no centro axial (max +80 um)
    dr_profile = (80.0e-6 * np.sin(np.pi * z_u))[:, None] * np.ones((1, n_rods))

    def cfd_exchange(outlet_bc: dict[str, np.ndarray]) -> dict[str, object]:
        del outlet_bc
        return {"mass_flow_in": m_in, "enthalpy_in": h_in, "pressure_out": p_out_vec}

    def structural_exchange(
        sb: dict[str, np.ndarray], q_ch: np.ndarray
    ) -> dict[str, np.ndarray]:
        t_bulk = sb["t_bulk"]
        q_rod = np.full((n_z, n_rods), float(np.mean(q_ch)), dtype=np.float64)
        # Modelo simples de vareta (Robin-Neumann) devolvendo q'_wall, delta_r e T_Doppler
        t_dopp = t_bulk + 0.015 * q_rod
        return {"delta_r_clad": dr_profile, "q_wall_rod": q_rod, "t_fuel_doppler": t_dopp}

    drv = SurrogateNeutronicsDriver(n_z, sess.geom.n_ch, z_nodes=sess.geom.z_nodes, total_power_w=p_tot)
    orch = Multiphysics4WayOrchestrator(
        sess,
        drv,
        Multiphysics4WayConfig(
            total_power_w=p_tot,
            max_outer_iterations=15,
            relaxation=RelaxationConfig(scheme="aitken", omega=0.6),
        ),
        cfd_exchange_fn=cfd_exchange,
        structural_exchange_fn=structural_exchange,
    )
    res = orch.run()
    print(f"4-Way convergido: {res.converged} em {res.iterations} iterações | k_eff = {res.k_eff:.5f}")
    print(f"Conservação: potência={res.power_conservation_err:.2e}  massa={res.mass_conservation_err:.2e}  energia={res.energy_conservation_err:.2e}")
    xml_len = len(generate_precice_config_xml("three_way_openfoam_subchannel_offbeat"))
    print(f"precice-config.xml v3 gerado ({xml_len} bytes).")


if __name__ == "__main__":
    main()
