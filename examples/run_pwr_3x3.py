"""Exemplo didático: feixe PWR 3x3 em regime bifásico com condução radial 1D e exportação ParaView."""

from pathlib import Path
import numpy as np

from pysubchannel.backends.base import SolverConfig
from pysubchannel.backends.numba_cpu import NumbaCPUBackend
from pysubchannel.core.builders import build_pwr_square_bundle, map_rod_power_to_subchannels
from pysubchannel.core.fuel import FuelRodSpec, solve_bundle_fuel_rods
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.core.state import SubchannelState
from pysubchannel.io.vtk_export import export_fuel_rods_vtu, export_subchannels_vtu


def main() -> None:
    n_rods = 3
    pitch = 12.6e-3
    height = 3.66
    n_z = 24

    spec = FuelRodSpec(n_fuel_rings=12, n_clad_rings=4)
    geom = build_pwr_square_bundle(
        n_rods=n_rods,
        pitch=pitch,
        rod_diameter=2.0 * spec.r_clad_outer,
        height=height,
        n_z=n_z,
    )
    geom.k_grid[n_z // 2, :] = 0.8

    fluid = build_analytic_pwr_table(constant_properties=False)
    state = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
    state.mass_flow[0, :] = 3200.0 * geom.area
    state.enthalpy[0, :] = 1.32e6   # ~296 °C a 15.5 MPa
    state.pressure[-1, :] = 15.5e6

    z_mid = 0.5 * (geom.z_nodes[:-1] + geom.z_nodes[1:])
    axial = np.sin(np.pi * z_mid / height)
    axial /= np.mean(axial)

    q_rod = np.full((n_z, n_rods, n_rods), 24.0e3) * axial[:, None, None]
    q_rod[:, 1, 1] *= 1.50  # Vareta central quente para induzir ebulição no topo
    state.linear_power[:, :] = map_rod_power_to_subchannels(n_rods, q_rod)

    cfg = SolverConfig(
        max_outer_iter=250,
        tol_pressure=1e-8,
        tol_enthalpy=1e-8,
        relax_axial_flow=0.6,
        relax_crossflow=0.4,
        relax_pressure=0.4,
        two_phase=True,
        void_model="drift_flux",
        subcooled_boiling=True,
    )
    metrics = NumbaCPUBackend().solve_steady_state(geom, state, fluid, cfg)
    fstate = solve_bundle_fuel_rods(geom, state, fluid, spec, q_rod, n_rods_side=n_rods)

    print(f"Convergência: {int(metrics['iterations'])} iterações | res_P={metrics['res_pressure']:.2e}")
    print(f"T_saída máx refrigerante : {np.max(state.temperature[-1, :]):.2f} K")
    print(f"Fração de vazio máxima   : {metrics['max_void']:.4f}")
    print(f"DNBR mínimo (W-3)        : {metrics['min_dnbr']:.3f}")
    print(f"T_revestimento externo   : {np.max(fstate.t_clad_outer):.2f} K")
    print(f"T_centro UO2 (pico)      : {np.max(fstate.t_fuel_centerline):.2f} K")
    print(f"T_Doppler efetiva (pico) : {np.max(fstate.t_fuel_doppler):.2f} K")

    out_dir = Path("output_vtk")
    export_subchannels_vtu(out_dir / "pwr3x3_subchannels.vtu", geom, state, n_rods, pitch)
    export_fuel_rods_vtu(out_dir / "pwr3x3_rods.vtu", geom, spec, fstate, n_rods, pitch, n_theta=16)
    print(f"Arquivos ParaView salvos em: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
