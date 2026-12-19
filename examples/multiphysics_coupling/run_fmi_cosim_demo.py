"""Exemplo didático: co-simulação FMI 2.0 CS bidirecional + exportação `.fmu`."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pysubchannel.backends.base import SolverConfig
from pysubchannel.core.builders import PWRAssembly
from pysubchannel.core.fuel import FuelRodSpec
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.coupling import (
    FMICoSimMaster,
    PySubchannelFMUSlave,
    SimplePrimaryLoopModel,
    export_fmu,
)
from pysubchannel.session import SubchannelSession


def main() -> None:
    assy = PWRAssembly(n_rods=2, pitch=12.6e-3, rod_diameter=9.5e-3, height=3.66, n_z=8)
    fluid = build_analytic_pwr_table(constant_properties=False)
    sess = SubchannelSession.from_assembly(
        assy,
        fluid,
        config=SolverConfig(max_outer_iter=120, tol_pressure=1e-8, tol_enthalpy=1e-8),
        fuel_spec=FuelRodSpec(n_fuel_rings=6, n_clad_rings=2),
    )
    m_in = 3200.0 * sess.geom.area
    h_in = np.full(sess.geom.n_ch, 1.28e6, dtype=np.float64)
    sess.set_inlet_bc(m_in, h_in, pressure_out=15.5e6)
    sess.set_linear_power(np.full((assy.n_z, assy.n_rods, assy.n_rods), 20.0e3, dtype=np.float64))

    slave = PySubchannelFMUSlave(sess, inlet_bc_type="enthalpy", model_name="PySubchannelPWR2x2")
    loop = SimplePrimaryLoopModel(
        mass_flow_nom=float(np.sum(m_in)),
        h_cold_leg_nom=1.28e6,
        pressure_out_nom=15.5e6,
        tau_loop_s=4.0,
        pump_coastdown_tau_s=6.0,
    )
    master = FMICoSimMaster(slave, loop, implicit=True, max_iter=4)
    res = master.run(t_start=0.0, t_end=1.0, dt=0.25)
    print(f"FMI Co-Sim convergido: {res.converged_all} ({len(res.times_s)} pontos, {res.implicit_rollbacks} rollbacks)")
    print(f"Erros máx -> massa={res.max_mass_err:.2e}  energia={res.max_energy_err:.2e}")

    sample_yaml = Path("examples/bundles/pwr_3x3.yaml")
    if sample_yaml.is_file():
        fmu_out = export_fmu(sample_yaml, "output_vtk/pwr_3x3_demo.fmu", inlet_bc_type="enthalpy")
        print(f"Pacote FMU portátil exportado em: {fmu_out}")


if __name__ == "__main__":
    main()
