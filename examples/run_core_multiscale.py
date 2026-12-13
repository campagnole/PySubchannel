"""Exemplo Onda 3 — Análise Multi-Escala de Núcleo PWR (BEAVRS 17x17).

Demonstra:
1. Núcleo 1/4 BEAVRS 17x17 em modo Zooming 2-way (elemento quente (7,8) pin-by-pin +
   vizinhos lumped 1ch + canal de bypass + pleno inferior de pressão uniforme).
2. Configuração de bocais inferior/superior, bloqueio local de subcanal e posição da
   aranha de barras de controle (RCCA) no bocal superior.
3. Condução radial 1D em varetas combustíveis (CSR) e exportação VTK binária (.vtu).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from pysubchannel.backends.base import SolverConfig
from pysubchannel.core.core_map import (
    CoreBypassSpec,
    LowerNozzleSpec,
    ReactorCoreBuilder,
    SpiderSpec,
    UpperNozzleSpec,
)
from pysubchannel.core.fuel import FuelRodSpec
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.io.vtk_export import export_core_vtu
from pysubchannel.session import SubchannelSession


def main() -> None:
    fluid = build_analytic_pwr_table(constant_properties=False)

    # Aranha de barras de controle (RCCA) totalmente inserida em (9,9) e meia altura em (8,9)
    spider = SpiderSpec.from_map(
        {(9, 9): 1.0, (8, 9): 0.5},
        k_seated=2.5,
        blockage_seated=0.25,
        decay_fraction=0.20,
        spatial_mode="guide_tube_channels",
    )
    lower_nozzle = LowerNozzleSpec.create(
        k_base=1.8,
        subchannel_blockage={(7, 8, 5, 5): 0.50},  # bloqueio parcial de 50% num subcanal do elemento quente
    )
    upper_nozzle = UpperNozzleSpec.create(k_base=1.4, spider=spider)

    core = ReactorCoreBuilder.beavrs_17x17(
        n_z=12,
        symmetry="quarter",
        default_fidelity="lumped_1ch",
        zoom_assemblies=((7, 8),),
        boundary_mode="shared",
        bypass=CoreBypassSpec(enabled=True, flow_fraction=0.05),
        lower_nozzle=lower_nozzle,
        upper_nozzle=upper_nozzle,
    ).build()

    q_ch, q_rod = core.build_core_power(
        3411e6,
        is_full_core_power=True,
        radial_profile="beavrs",
        axial_profile="sine",
    )
    m_in, h_in, p_out = core.build_inlet_conditions(
        17400.0,
        565.85,
        15.5e6,
        fluid,
        is_full_core_flow=True,
    )

    cfg = SolverConfig(
        two_phase=True,
        void_model="drift_flux",
        subcooled_boiling=True,
        inlet_bc_mode="uniform_pressure",
        linear_solver="pcg_2level",
        parallel=True,
        max_outer_iter=80,
        tol_pressure=1e-6,
        tol_enthalpy=1e-6,
    )

    session = SubchannelSession.from_core(
        core,
        fluid,
        config=cfg,
        fuel_spec=FuelRodSpec(n_fuel_rings=8, n_clad_rings=2),
    )
    session.set_core_power(q_ch, q_rod)
    session.set_inlet_bc(m_in, h_in, p_out)

    t0 = time.perf_counter()
    metrics = session.solve()
    elapsed = time.perf_counter() - t0

    summaries = core.summarize_by_assembly(session.state, session.fuel_state)
    hot = max(summaries, key=lambda s: s.t_out_max_k)
    byp_id = core.bypass_channel_id
    byp_pct = (
        100.0 * float(session.state.mass_flow[-1, byp_id] / np.sum(session.state.mass_flow[-1, :]))
        if byp_id is not None
        else 0.0
    )

    print("=== PySubchannel v0.3.0 — Núcleo 1/4 BEAVRS 17x17 (Zooming 2-way) ===")
    print(f"Elementos: {core.n_assemblies} | Canais: {core.geometry.n_ch} | Gaps: {core.geometry.n_gap}")
    print(f"Tempo: {elapsed:.2f} s | Iterações SIMPLE: {int(metrics['iterations'])}")
    print(
        f"Conservação: massa={metrics['mass_balance_error']:.2e} | "
        f"energia={metrics['energy_balance_error']:.2e}"
    )
    print(f"Bypass: {byp_pct:.2f}% | Resíduo pleno: {metrics['res_plenum']:.2e}")
    print(
        f"Elemento quente ({hot.ay},{hot.ax}) [{hot.fidelity}]: "
        f"T_out,max={hot.t_out_max_k:.2f} K | α_max={hot.max_void:.4f} | "
        f"DNBR_min={hot.min_dnbr:.3f} | T_UO2,max={hot.max_t_fuel_centerline_k:.1f} K"
    )

    out_dir = Path("output_vtk")
    vtu = export_core_vtu(
        out_dir / "beavrs_quarter_zooming.vtu",
        core,
        session.state,
        binary=True,
    )
    print(f"Malha 3D VTK binária salva em: {vtu.resolve()}")


if __name__ == "__main__":
    main()
