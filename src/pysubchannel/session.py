from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysubchannel.backends.base import SimulationCancelledError, SolverBackend, SolverConfig
from pysubchannel.backends.numba_cpu import NumbaCPUBackend
from pysubchannel.core.builders import (
    PWRAssembly,
    build_guide_tube_mask,
    map_rod_power_to_subchannels,
)
from pysubchannel.core.core_map import CoreModel
from pysubchannel.core.fuel import (
    FuelRodSpec,
    FuelRodState,
    solve_bundle_fuel_rods,
    solve_core_fuel_rods,
)
from pysubchannel.core.geometry import SubchannelGeometry
from pysubchannel.core.state import FluidTable2D, SubchannelState


class SubchannelSession:
    """Sessão de execução que implementa o contrato `CouplableThermalHydraulics`.

    Encapsula geometria SoA, estado termohidráulico, tabela de propriedades,
    backend numérico e (opcionalmente) o solver radial 1D de varetas combustíveis,
    expondo uma interface limpa em SI para acoplamento multifísico (OpenMC,
    preCICE/OpenFOAM/OFFBEAT, FMI) e drivers de otimização (Dakota).
    """

    def __init__(
        self,
        geom: SubchannelGeometry,
        fluid: FluidTable2D,
        *,
        backend: SolverBackend | None = None,
        config: SolverConfig | None = None,
        fuel_spec: FuelRodSpec | None = None,
        n_rods_side: int | None = None,
        guide_tube_mask: NDArray[np.bool_] | None = None,
        core_model: CoreModel | None = None,
    ) -> None:
        self.geom = geom
        self.fluid = fluid
        self.backend: SolverBackend = backend if backend is not None else NumbaCPUBackend()
        self.config: SolverConfig = config if config is not None else SolverConfig()
        self.fuel_spec = fuel_spec
        self.n_rods_side = n_rods_side
        self.core_model = core_model

        if guide_tube_mask is not None:
            if n_rods_side is None:
                raise ValueError("guide_tube_mask requer n_rods_side informado.")
            self.guide_tube_mask: NDArray[np.bool_] | None = build_guide_tube_mask(
                n_rods_side, guide_tube_mask=guide_tube_mask
            )
        else:
            self.guide_tube_mask = None

        self.state = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
        self.fuel_state: FuelRodState | None = None
        self.last_metrics: dict[str, float] = {}
        self._q_rod: NDArray[np.float64] | None = None

    @classmethod
    def from_assembly(
        cls,
        assembly: PWRAssembly,
        fluid: FluidTable2D,
        *,
        backend: SolverBackend | None = None,
        config: SolverConfig | None = None,
        fuel_spec: FuelRodSpec | None = None,
    ) -> SubchannelSession:
        """Constrói uma sessão a partir de um `PWRAssembly` de alto nível."""
        geom = assembly.build_geometry()
        return cls(
            geom=geom,
            fluid=fluid,
            backend=backend,
            config=config,
            fuel_spec=fuel_spec,
            n_rods_side=assembly.n_rods,
            guide_tube_mask=assembly.guide_tube_mask(),
        )

    @classmethod
    def from_core(
        cls,
        core_model: CoreModel,
        fluid: FluidTable2D,
        *,
        backend: SolverBackend | None = None,
        config: SolverConfig | None = None,
        fuel_spec: FuelRodSpec | None = None,
    ) -> SubchannelSession:
        """Constrói uma sessão a partir de um `CoreModel` multi-escala (Onda 3)."""
        return cls(
            geom=core_model.geometry,
            fluid=fluid,
            backend=backend,
            config=config,
            fuel_spec=fuel_spec,
            core_model=core_model,
        )

    def reset_state(self) -> None:
        """Reinicializa os campos SoA da sessão para partida a frio."""
        self.state = SubchannelState.allocate(self.geom.n_z, self.geom.n_ch, self.geom.n_gap)
        self.fuel_state = None
        self.last_metrics = {}
        self._q_rod = None

    def set_linear_power(self, q_prime: NDArray[np.float64]) -> None:
        """Define potência linear [W/m] por subcanal `(n_z, n_ch)` ou por vareta `(n_z, n, n)`."""
        arr = np.asarray(q_prime, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("q_prime contém valores não finitos (NaN ou Inf).")
        if np.any(arr < 0.0):
            raise ValueError("q_prime deve ser não negativo (>= 0 W/m).")

        if (
            self.core_model is not None
            and arr.ndim == 2
            and arr.shape == (self.geom.n_z, self.core_model.rod_topology.n_rods)
            and arr.shape != (self.geom.n_z, self.geom.n_ch)
        ):
            q_rod_core = np.ascontiguousarray(arr, dtype=np.float64).copy()
            q_rod_core[:, self.core_model.rod_topology.rod_is_guide_tube] = 0.0
            self._q_rod = q_rod_core
            self.state.linear_power[:, :] = self.core_model.map_rod_power_to_subchannels(q_rod_core)
            return

        if arr.ndim == 2 and arr.shape == (self.geom.n_z, self.geom.n_ch):
            self.state.linear_power[:, :] = np.ascontiguousarray(arr, dtype=np.float64)
            self._q_rod = None
            return

        if (
            self.n_rods_side is not None
            and arr.ndim == 3
            and arr.shape == (self.geom.n_z, self.n_rods_side, self.n_rods_side)
        ):
            q_rod = np.ascontiguousarray(arr, dtype=np.float64).copy()
            if self.guide_tube_mask is not None:
                q_rod[:, self.guide_tube_mask] = 0.0
            self._q_rod = q_rod
            self.state.linear_power[:, :] = map_rod_power_to_subchannels(
                self.n_rods_side,
                q_rod,
                guide_tube_mask=self.guide_tube_mask,
            )
            return

        expected = f"({self.geom.n_z}, {self.geom.n_ch})"
        if self.core_model is not None:
            expected += f" ou ({self.geom.n_z}, {self.core_model.rod_topology.n_rods})"
        elif self.n_rods_side is not None:
            expected += f" ou ({self.geom.n_z}, {self.n_rods_side}, {self.n_rods_side})"
        raise ValueError(f"Shape inválido para q_prime: recebido {arr.shape}, esperado {expected}.")

    def set_core_power(
        self,
        q_ch: NDArray[np.float64],
        q_rod_physical: NDArray[np.float64] | None = None,
    ) -> None:
        """Define explicitamente potência por subcanal `(n_z, n_ch)` e por vareta `(n_z, n_rods)`."""
        arr_ch = np.asarray(q_ch, dtype=np.float64)
        if arr_ch.shape != (self.geom.n_z, self.geom.n_ch):
            raise ValueError(
                f"q_ch deve ter shape ({self.geom.n_z}, {self.geom.n_ch}), recebido {arr_ch.shape}."
            )
        if not np.all(np.isfinite(arr_ch)) or np.any(arr_ch < 0.0):
            raise ValueError("q_ch deve ser finito e não negativo.")
        self.state.linear_power[:, :] = np.ascontiguousarray(arr_ch, dtype=np.float64)
        if q_rod_physical is not None:
            arr_r = np.asarray(q_rod_physical, dtype=np.float64)
            if not np.all(np.isfinite(arr_r)) or np.any(arr_r < 0.0):
                raise ValueError("q_rod_physical deve ser finito e não negativo.")
            self._q_rod = np.ascontiguousarray(arr_r, dtype=np.float64).copy()
        else:
            self._q_rod = None

    def set_inlet_bc(
        self,
        mass_flow_in: NDArray[np.float64],
        enthalpy_in: NDArray[np.float64],
        pressure_out: float,
    ) -> None:
        """Define vazão mássica de entrada [kg/s], entalpia [J/kg] e pressão de saída [Pa]."""
        m_in = np.asarray(mass_flow_in, dtype=np.float64)
        h_in = np.asarray(enthalpy_in, dtype=np.float64)
        p_out = float(pressure_out)

        if m_in.shape != (self.geom.n_ch,):
            raise ValueError(
                f"mass_flow_in deve ter shape ({self.geom.n_ch},), recebido {m_in.shape}."
            )
        if h_in.shape != (self.geom.n_ch,):
            raise ValueError(
                f"enthalpy_in deve ter shape ({self.geom.n_ch},), recebido {h_in.shape}."
            )
        if not (np.all(np.isfinite(m_in)) and np.all(np.isfinite(h_in)) and np.isfinite(p_out)):
            raise ValueError("Condições de contorno contêm valores não finitos.")
        if np.any(m_in < 0.0):
            raise ValueError("mass_flow_in deve ser não negativo (>= 0 kg/s).")
        if not np.any(self.geom.inlet_blocked != 0) and np.any(m_in <= 0.0):
            raise ValueError("mass_flow_in deve ser estritamente positivo (> 0 kg/s).")
        if float(np.sum(m_in)) <= 0.0:
            raise ValueError("mass_flow_in total de entrada deve ser estritamente positivo (> 0 kg/s).")
        if p_out <= 0.0:
            raise ValueError("pressure_out deve ser estritamente positivo (> 0 Pa).")

        self.state.mass_flow[0, :] = m_in
        self.state.enthalpy[0, :] = h_in
        self.state.pressure[-1, :] = p_out

    def compute_conservation_errors(self) -> tuple[float, float]:
        """Calcula os erros relativos globais de conservação de massa e energia."""
        m_in_tot = float(np.sum(self.state.mass_flow[0, :]))
        m_out_tot = float(np.sum(self.state.mass_flow[-1, :]))
        mass_err = abs(m_out_tot - m_in_tot) / max(abs(m_in_tot), 1e-30)

        e_in = float(np.sum(self.state.mass_flow[0, :] * self.state.enthalpy[0, :]))
        e_out = float(np.sum(self.state.mass_flow[-1, :] * self.state.enthalpy[-1, :]))
        q_tot = float(np.sum(self.state.linear_power * self.geom.dz[:, None]))
        energy_scale = max(abs(q_tot), abs(e_in), 1e-30)
        energy_err = abs((e_out - e_in) - q_tot) / energy_scale
        return mass_err, energy_err

    def solve(self, dt: float | None = None) -> dict[str, float]:
        """Executa solução estacionária (`dt=None`) ou passo transiente (`dt > 0`)."""
        return self.solve_monitored(dt=dt)

    def solve_monitored(
        self,
        dt: float | None = None,
        *,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, float]:
        """Executa solução estacionária com callbacks de progresso e evento de cancelamento."""
        if dt is not None:
            if dt <= 0.0 or not np.isfinite(dt):
                raise ValueError(f"Passo de tempo dt deve ser positivo e finito, recebido {dt}.")
            raise NotImplementedError(
                "O modo transiente (dt > 0) ainda não está implementado (previsto na Onda 4)."
            )

        if float(np.sum(self.state.mass_flow[0, :])) <= 0.0 or np.any(
            self.state.pressure[-1, :] <= 0.0
        ):
            raise ValueError(
                "Condições de contorno não configuradas: chame `set_inlet_bc(...)` antes de "
                "`solve()`."
            )

        metrics = dict(
            self.backend.solve_steady_state(
                self.geom,
                self.state,
                self.fluid,
                self.config,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )
        )
        if cancel_event is not None and cancel_event.is_set():
            raise SimulationCancelledError("Simulação interrompida pelo usuário antes da condução 1D.")
        mass_err, energy_err = self.compute_conservation_errors()
        metrics["mass_balance_error"] = mass_err
        metrics["energy_balance_error"] = energy_err

        if self.fuel_spec is not None and self.core_model is not None and self._q_rod is not None:
            topo = self.core_model.rod_topology
            r_fuel_arr, r_ci_arr, r_co_arr, h_gap_arr = self.core_model.resolve_rod_fuel_arrays(
                self.fuel_spec
            )
            mat_bank, rod_f_mid, rod_c_mid = self.core_model.resolve_rod_material_arrays(
                self.fuel_spec
            )
            self.fuel_state = solve_core_fuel_rods(
                self.geom,
                self.state,
                self.fluid,
                self.fuel_spec,
                self._q_rod,
                topo.rod_ch_ptr,
                topo.rod_ch_indices,
                topo.rod_ch_weights,
                is_guide_tube=topo.rod_is_guide_tube,
                rod_multiplicity=topo.rod_power_scale,
                rod_r_fuel=r_fuel_arr,
                rod_r_clad_inner=r_ci_arr,
                rod_r_clad_outer=r_co_arr,
                rod_h_gap=h_gap_arr,
                material_bank=mat_bank,
                rod_fuel_mat_id=rod_f_mid,
                rod_clad_mat_id=rod_c_mid,
                parallel=self.config.parallel,
            )
            fuel_cols = ~topo.rod_is_guide_tube
            if np.any(fuel_cols):
                metrics["max_t_fuel_centerline"] = float(
                    np.max(self.fuel_state.t_fuel_centerline[:, fuel_cols])
                )
                metrics["max_t_clad_outer"] = float(
                    np.max(self.fuel_state.t_clad_outer[:, fuel_cols])
                )
        elif (
            self.fuel_spec is not None
            and self.n_rods_side is not None
            and self._q_rod is not None
        ):
            self.fuel_state = solve_bundle_fuel_rods(
                self.geom,
                self.state,
                self.fluid,
                self.fuel_spec,
                self._q_rod,
                n_rods_side=self.n_rods_side,
                guide_tube_mask=self.guide_tube_mask,
            )
            metrics["max_t_fuel_centerline"] = float(np.max(self.fuel_state.t_fuel_centerline))
            metrics["max_t_clad_outer"] = float(np.max(self.fuel_state.t_clad_outer))
        else:
            self.fuel_state = None

        self.last_metrics = metrics
        return dict(metrics)

    def get_neutronics_feedback(self) -> dict[str, NDArray[np.float64]]:
        """Retorna campos centrados no volume `{'t_fuel', 't_cool', 'rho_cool'}` em SI."""
        t_cool = np.ascontiguousarray(
            0.5 * (self.state.temperature[:-1, :] + self.state.temperature[1:, :]),
            dtype=np.float64,
        )
        rho_cool = np.ascontiguousarray(
            0.5 * (self.state.density[:-1, :] + self.state.density[1:, :]),
            dtype=np.float64,
        )
        if self.fuel_state is not None:
            t_fuel = np.ascontiguousarray(self.fuel_state.t_fuel_doppler, dtype=np.float64).copy()
        elif np.any(self.state.t_fuel_avg > 0.0):
            t_fuel = np.ascontiguousarray(self.state.t_fuel_avg, dtype=np.float64).copy()
        else:
            t_fuel = t_cool.copy()

        return {
            "t_fuel": t_fuel,
            "t_cool": t_cool,
            "rho_cool": rho_cool,
        }

    def get_structural_boundary(self) -> dict[str, NDArray[np.float64]]:
        """Retorna `{'t_clad_outer', 'pressure', 'htc'}` em SI para acoplamento termo-estrutural."""
        p_mid = 0.5 * (self.state.pressure[:-1, :] + self.state.pressure[1:, :])

        if self.fuel_state is not None and self.n_rods_side is not None:
            n_rods = self.n_rods_side
            n_side_ch = n_rods + 1
            p_rod = np.empty((self.geom.n_z, n_rods * n_rods), dtype=np.float64)
            for ry in range(n_rods):
                for rx in range(n_rods):
                    r_id = ry * n_rods + rx
                    c00 = ry * n_side_ch + rx
                    c10 = ry * n_side_ch + (rx + 1)
                    c01 = (ry + 1) * n_side_ch + rx
                    c11 = (ry + 1) * n_side_ch + (rx + 1)
                    p_rod[:, r_id] = 0.25 * (
                        p_mid[:, c00] + p_mid[:, c10] + p_mid[:, c01] + p_mid[:, c11]
                    )
            return {
                "t_clad_outer": np.ascontiguousarray(
                    self.fuel_state.t_clad_outer, dtype=np.float64
                ).copy(),
                "pressure": p_rod,
                "htc": np.ascontiguousarray(self.fuel_state.htc, dtype=np.float64).copy(),
            }

        if self.fuel_state is not None and self.core_model is not None:
            topo = self.core_model.rod_topology
            n_rods_tot = topo.n_rods
            p_rod = np.zeros((self.geom.n_z, n_rods_tot), dtype=np.float64)
            for r in range(n_rods_tot):
                p_s = int(topo.rod_ch_ptr[r])
                p_e = int(topo.rod_ch_ptr[r + 1])
                if p_e > p_s:
                    chs = topo.rod_ch_indices[p_s:p_e]
                    ws = topo.rod_ch_weights[p_s:p_e]
                    p_rod[:, r] = p_mid[:, chs] @ ws
            return {
                "t_clad_outer": np.ascontiguousarray(
                    self.fuel_state.t_clad_outer, dtype=np.float64
                ).copy(),
                "pressure": np.ascontiguousarray(p_rod, dtype=np.float64),
                "htc": np.ascontiguousarray(self.fuel_state.htc, dtype=np.float64).copy(),
            }

        return {
            "t_clad_outer": np.ascontiguousarray(
                self.state.t_clad_outer, dtype=np.float64
            ).copy(),
            "pressure": np.ascontiguousarray(p_mid, dtype=np.float64),
            "htc": np.zeros((self.geom.n_z, self.geom.n_ch), dtype=np.float64),
        }

    def get_system_response(self) -> dict[str, float]:
        """Retorna resposta integrada do núcleo em SI para códigos de sistema (FMI)."""
        m_in = self.state.mass_flow[0, :]
        m_out = self.state.mass_flow[-1, :]
        m_in_tot = max(float(np.sum(m_in)), 1e-30)
        m_out_tot = max(float(np.sum(m_out)), 1e-30)

        p_in_plenum = self.state.pressure[0, :] + self.state.pressure_drop_total[0, :]
        p_in_mixed = float(np.sum(m_in * p_in_plenum)) / m_in_tot
        p_out_mixed = float(np.sum(m_out * self.state.pressure[-1, :])) / m_out_tot
        h_out_mixed = float(np.sum(m_out * self.state.enthalpy[-1, :])) / m_out_tot
        t_out_mixed = float(np.sum(m_out * self.state.temperature[-1, :])) / m_out_tot
        k_loss_mixed = float(np.sum(m_out * self.state.loss_coeff_cum[-1, :])) / m_out_tot
        max_vel = float(np.max(self.state.axial_velocity))
        total_power_w = float(np.sum(self.state.linear_power * self.geom.dz[:, None]))

        return {
            "delta_p_core": p_in_mixed - p_out_mixed,
            "h_out_mixed": h_out_mixed,
            "t_out_mixed": t_out_mixed,
            "k_loss_total_mixed": k_loss_mixed,
            "max_velocity_m_s": max_vel,
            "mass_flow_total": m_out_tot,
            "total_power_w": total_power_w,
        }
