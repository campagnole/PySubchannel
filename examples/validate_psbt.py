"""Validação comparativa OECD/NEA PSBT Fase I: Drift-Flux (Zuber-Findlay + Saha-Zuber) vs HEM."""

from pathlib import Path
import numpy as np

from pysubchannel.backends.base import SolverConfig
from pysubchannel.backends.numba_cpu import NumbaCPUBackend
from pysubchannel.benchmarks.psbt import (
    PSBT_B5_RUN_5_1121,
    PSBT_S1_CASES,
    build_psbt_b5_geometry,
    build_psbt_b5_power_type_a,
    build_psbt_s1_geometry,
    enthalpy_from_pt,
)
from pysubchannel.core.properties import build_analytic_pwr_table, build_iapws_table
from pysubchannel.core.state import SubchannelState
from pysubchannel.io.vtk_export import export_subchannels_vtu


def _load_fluid_table():
    try:
        fluid = build_iapws_table(p_min=13.0e6, p_max=17.5e6, n_p=25, h_min=1.05e6, h_max=2.70e6, n_h=166)
        print("[Thermo] Usando propriedades reais IAPWS-IF97 (CoolProp).")
        return fluid
    except ImportError:
        print("[Thermo] CoolProp não instalado — usando tabela analítica PWR calibrada.")
        return build_analytic_pwr_table(p_min=13.0e6, p_max=17.5e6, n_p=25, h_min=1.05e6, h_max=2.70e6, n_h=166)


def main() -> None:
    fluid = _load_fluid_table()
    backend = NumbaCPUBackend()

    print("\n=== OECD/NEA PSBT Fase I — Exercício 1 (Subcanal Central S1, z = 1.400 m) ===")
    print(f"{'Run':<8} {'Regime':<10} {'Exp':>8} {'DriftFlux':>10} {'Err_DF':>9} {'HEM':>10} {'Err_HEM':>9}")

    geom_s1 = build_psbt_s1_geometry(n_z=32)
    z_meas_s1 = 1.400
    errs_df: list[float] = []
    errs_hem: list[float] = []

    for case in PSBT_S1_CASES:
        h_in = enthalpy_from_pt(fluid, case.pressure_pa, case.t_inlet_k)
        q_lin = case.power_w / float(geom_s1.z_nodes[-1])

        res_alpha: dict[str, float] = {}
        for model in ("drift_flux", "hem"):
            st = SubchannelState.allocate(geom_s1.n_z, geom_s1.n_ch, geom_s1.n_gap)
            st.mass_flow[0, 0] = case.mass_flux * geom_s1.area[0]
            st.enthalpy[0, 0] = h_in
            st.pressure[-1, 0] = case.pressure_pa
            st.linear_power[:, 0] = q_lin

            cfg = SolverConfig(
                max_outer_iter=200,
                tol_pressure=1e-8,
                tol_enthalpy=1e-8,
                two_phase=True,
                void_model=model,
                subcooled_boiling=(model == "drift_flux"),
            )
            backend.solve_steady_state(geom_s1, st, fluid, cfg)
            res_alpha[model] = float(np.interp(z_meas_s1, geom_s1.z_nodes, st.void_fraction[:, 0]))

        e_df = res_alpha["drift_flux"] - case.alpha_exp
        e_hem = res_alpha["hem"] - case.alpha_exp
        errs_df.append(e_df)
        errs_hem.append(e_hem)
        print(
            f"{case.run_id:<8} {case.regime:<10} {case.alpha_exp:8.4f} "
            f"{res_alpha['drift_flux']:10.4f} {e_df:+9.4f} {res_alpha['hem']:10.4f} {e_hem:+9.4f}"
        )

    rmse_df = float(np.sqrt(np.mean(np.square(errs_df))))
    rmse_hem = float(np.sqrt(np.mean(np.square(errs_hem))))
    print(f"RMSE S1 -> Drift-Flux: {rmse_df:.4f} | HEM: {rmse_hem:.4f}")

    print("\n=== OECD/NEA PSBT Fase I — Exercício 2 (Feixe 5x5 B5, Run 5.1121, z = 3.177 m) ===")
    geom_b5 = build_psbt_b5_geometry(n_z=36)
    _, q_ch = build_psbt_b5_power_type_a(geom_b5.n_z, PSBT_B5_RUN_5_1121.power_w)
    h_in_b5 = enthalpy_from_pt(fluid, PSBT_B5_RUN_5_1121.pressure_pa, PSBT_B5_RUN_5_1121.t_inlet_k)

    # 4 subcanais centrais da grade 6x6: (2,2)=14, (2,3)=15, (3,2)=20, (3,3)=21
    central4 = [14, 15, 20, 21]
    for model in ("drift_flux", "hem"):
        st = SubchannelState.allocate(geom_b5.n_z, geom_b5.n_ch, geom_b5.n_gap)
        st.mass_flow[0, :] = PSBT_B5_RUN_5_1121.mass_flux * geom_b5.area
        st.enthalpy[0, :] = h_in_b5
        st.pressure[-1, :] = PSBT_B5_RUN_5_1121.pressure_pa
        st.linear_power[:, :] = q_ch

        cfg = SolverConfig(
            max_outer_iter=250,
            tol_pressure=1e-7,
            tol_enthalpy=1e-7,
            relax_axial_flow=0.6,
            relax_crossflow=0.4,
            relax_pressure=0.4,
            beta_mixing=0.02,
            two_phase=True,
            void_model=model,
            subcooled_boiling=(model == "drift_flux"),
        )
        metrics = backend.solve_steady_state(geom_b5, st, fluid, cfg)
        alpha_c4_profile = np.mean(st.void_fraction[:, central4], axis=1)
        alpha_meas = float(np.interp(PSBT_B5_RUN_5_1121.z_meas_m, geom_b5.z_nodes, alpha_c4_profile))
        print(
            f"  {model:<10}: alpha_central4 = {alpha_meas:.4f} "
            f"(exp = {PSBT_B5_RUN_5_1121.alpha_exp_central4:.4f}, err = {alpha_meas - PSBT_B5_RUN_5_1121.alpha_exp_central4:+.4f}) "
            f"| iters={int(metrics['iterations'])}, min_DNBR={metrics['min_dnbr']:.2f}"
        )

        if model == "drift_flux":
            out_path = Path("output_vtk") / "psbt_b5_51121_subchannels.vtu"
            export_subchannels_vtu(
                out_path, geom_b5, st, n_rods=5, pitch=12.60e-3, wall_distance=7.25e-3
            )
            print(f"  Arquivo ParaView salvo em: {out_path.resolve()}")


if __name__ == "__main__":
    main()
