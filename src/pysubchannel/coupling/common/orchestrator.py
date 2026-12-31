"""4-way multiphysics orchestrator: OpenMC/Serpent + OpenFOAM + PySubchannel + OFFBEAT (v0.5.0).

Closes the full physical cycle:
  1. Monte Carlo neutronics (`OpenMCDriver` / `SerpentIFCDriver` / `SurrogateNeutronicsDriver`)
     provides normalized 3D power (`eV/src` or `W`) -> conservative `MeshMapper` (`< 1e-12`).
  2. OpenFOAM (via preCICE) provides inlet conditions (`m_dot, h` or `v, T`) and vector
     outlet `pressure_out`.
  3. PySubchannel (`SubchannelSession`) solves subchannel flow (1D or 2D deformed),
     exposing `(t_bulk, htc, pressure)` to the rods and `(t_cool, rho_cool)` to neutronics.
  4. OFFBEAT (via preCICE) returns radial deformation `delta_r_clad(z, r)`, wall heat flux
     `q'_wall(z, r)` (Robin-Neumann mode), and Doppler temperature `t_fuel_doppler(z, r)`,
     closing the *Doppler feedback* loop back to OpenMC/Serpent.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysubchannel.coupling.base import CouplingIterationRecord, CouplingResult
from pysubchannel.coupling.common.mesh_mapper import MeshMapper, extract_session_coordinates
from pysubchannel.coupling.common.relaxation import FieldRelaxer, RelaxationConfig
from pysubchannel.coupling.openmc.adapter import (
    OpenMCDriver,
    normalize_heating_to_power_w,
)
from pysubchannel.coupling.registry import register_coupling_adapter


@dataclass(frozen=True)
class Multiphysics4WayConfig:
    """Configuration for the 4-way multiphysics orchestrator."""

    total_power_w: float
    symmetry_factor: float = 1.0
    max_outer_iterations: int = 15
    tol_power: float = 1.0e-4
    tol_t_fuel_k: float = 0.5
    tol_rho_kg_m3: float = 0.5
    tol_delta_r_m: float = 1.0e-7
    power_conservation_tol: float = 1.0e-12
    relaxation: RelaxationConfig = field(
        default_factory=lambda: RelaxationConfig(scheme="aitken", omega=0.5)
    )


@register_coupling_adapter(
    name="four_way",
    display_name="4-Way Multiphysics Orchestrator",
    domain="multiphysics",
    description="4-way coupling (OpenMC/Serpent + OpenFOAM + PySubchannel + OFFBEAT).",
    package="pysubchannel.coupling.common",
    optional_dependencies=(),
    out_of_process=True,
    ui_enabled_by_default=False,
    reference="Vieira et al. (2020); preCICE v3",
)
class Multiphysics4WayOrchestrator:
    """Coordinate 4-way coupling using decoupled callbacks for CFD and fuel performance."""

    def __init__(
        self,
        session: Any,
        neutronics_driver: OpenMCDriver,
        config: Multiphysics4WayConfig,
        *,
        cfd_exchange_fn: Callable[[dict[str, NDArray[np.float64]]], dict[str, Any]] | None = None,
        structural_exchange_fn: Callable[
            [dict[str, NDArray[np.float64]], NDArray[np.float64]], dict[str, NDArray[np.float64]]
        ]
        | None = None,
        mapper_power: MeshMapper | None = None,
    ) -> None:
        self.session = session
        self.neutronics_driver = neutronics_driver
        self.config = config
        self.cfd_exchange_fn = cfd_exchange_fn
        self.structural_exchange_fn = structural_exchange_fn
        self.mapper_power = mapper_power
        self._relaxer = FieldRelaxer(config.relaxation)

    def run(self) -> CouplingResult:
        """Run the 4-way outer loop until simultaneous convergence across all 4 domains."""
        coords = extract_session_coordinates(self.session)
        n_z = int(coords.dz.size)
        n_ch = int(coords.channel_bounds.shape[0])
        dz = coords.dz
        target_p = float(self.config.total_power_w) / float(self.config.symmetry_factor)

        self._relaxer.reset()
        self.neutronics_driver.initialize()
        history: list[CouplingIterationRecord] = []

        p_ch_prev: NDArray[np.float64] | None = None
        tf_prev: NDArray[np.float64] | None = None
        rho_prev: NDArray[np.float64] | None = None
        dr_prev: NDArray[np.float64] | None = None
        converged = False
        last_metrics: dict[str, float] = {}
        last_p_err = 0.0
        last_m_err = 0.0
        last_e_err = 0.0
        last_keff: float | None = None
        last_keff_std: float | None = None
        last_res = math.inf

        try:
            for it in range(1, self.config.max_outer_iterations + 1):
                # 1. Neutronics (OpenMC / Serpent)
                tally = self.neutronics_driver.run_transport()
                p_mc_w, _ = normalize_heating_to_power_w(tally, target_p, normalize=True)
                mp = (
                    self.mapper_power
                    if self.mapper_power is not None
                    else MeshMapper.identity_1to1(n_z * n_ch, n_axial=n_z, n_lateral=n_ch)
                )
                p_raw_ch = mp.map_power_total_w(p_mc_w).reshape((n_z, n_ch))
                last_p_err = mp.verify_conservation(
                    p_mc_w, p_raw_ch, tol=self.config.power_conservation_tol
                )
                q_ch_raw = p_raw_ch / dz[:, None]

                if p_ch_prev is None:
                    q_ch_eff = q_ch_raw
                    omega = 1.0
                    rel_dp = math.inf
                else:
                    q_ch_eff, omega, rel_dp = self._relaxer.update(
                        p_ch_prev / dz[:, None], q_ch_raw
                    )
                self.session.set_linear_power(q_ch_eff)
                p_ch_eff = q_ch_eff * dz[:, None]

                # 2. CFD (OpenFOAM via preCICE) - inlet/outlet boundary conditions
                if self.cfd_exchange_fn is not None:
                    cfd_out = self.cfd_exchange_fn(self.session.get_outlet_boundary())
                    m_in = cfd_out.get("mass_flow_in", self.session.state.mass_flow[0, :])
                    h_in = cfd_out.get("enthalpy_in", self.session.state.enthalpy[0, :])
                    p_out = cfd_out.get("pressure_out", self.session.state.pressure[-1, :])
                    self.session.set_inlet_bc(m_in, h_in, p_out)

                # 3. Subchannel thermal-hydraulics (PySubchannel)
                last_metrics = dict(self.session.solve(dt=None))
                last_m_err = float(last_metrics.get("mass_balance_error", 0.0))
                last_e_err = float(last_metrics.get("energy_balance_error", 0.0))

                # 4. Fuel rod thermomechanics (OFFBEAT via preCICE) -> deformation + q_wall + Doppler
                d_dr_max = 0.0
                if self.structural_exchange_fn is not None:
                    sb = self.session.get_structural_boundary()
                    st_resp = self.structural_exchange_fn(sb, q_ch_eff)
                    if "delta_r_clad" in st_resp:
                        dr_new = np.asarray(st_resp["delta_r_clad"], dtype=np.float64)
                        self.session.apply_rod_radius_deformation(dr_new)
                        d_dr_max = (
                            float(np.max(np.abs(dr_new - dr_prev)))
                            if dr_prev is not None
                            else math.inf
                        )
                        dr_prev = dr_new.copy()
                    if "q_wall_rod" in st_resp:
                        self.session.set_external_rod_wall_heat_flux(
                            st_resp["q_wall_rod"],
                            t_clad_outer=st_resp.get("t_clad_outer"),
                            t_fuel_doppler=st_resp.get("t_fuel_doppler"),
                        )
                    elif "t_fuel_doppler" in st_resp:
                        self.session.set_external_fuel_doppler_temperature(
                            st_resp["t_fuel_doppler"]
                        )
                    # Consistent re-solve after deformation / wall heat-flux update
                    last_metrics = dict(self.session.solve(dt=None))
                    last_m_err = float(last_metrics.get("mass_balance_error", 0.0))
                    last_e_err = float(last_metrics.get("energy_balance_error", 0.0))

                # Feedback back to OpenMC / Serpent (including Doppler temperature from OFFBEAT)
                fb = self.session.get_neutronics_feedback()
                tf_cur = np.asarray(fb["t_fuel"], dtype=np.float64)
                tc_cur = np.asarray(fb["t_cool"], dtype=np.float64)
                rho_cur = np.asarray(fb["rho_cool"], dtype=np.float64)
                self.neutronics_driver.update_materials(tf_cur, tc_cur, rho_cur * 1.0e-3)

                d_tf = (
                    float(np.max(np.abs(tf_cur - tf_prev)))
                    if (tf_prev is not None and tf_prev.shape == tf_cur.shape)
                    else math.inf
                )
                d_rho = float(np.max(np.abs(rho_cur - rho_prev))) if rho_prev is not None else math.inf

                last_keff = float(tally.k_eff)
                last_keff_std = float(tally.k_eff_std)
                last_res = rel_dp

                history.append(
                    CouplingIterationRecord(
                        iteration=it,
                        residual=float(rel_dp) if math.isfinite(rel_dp) else -1.0,
                        relaxation_factor=float(omega),
                        k_eff=last_keff,
                        k_eff_std=last_keff_std,
                        max_delta_t_fuel_k=float(d_tf) if math.isfinite(d_tf) else -1.0,
                        max_delta_rho_kg_m3=float(d_rho) if math.isfinite(d_rho) else -1.0,
                        max_delta_power_rel=float(rel_dp) if math.isfinite(rel_dp) else -1.0,
                        power_conservation_err=float(last_p_err),
                        mass_conservation_err=float(last_m_err),
                        energy_conservation_err=float(last_e_err),
                    )
                )

                p_ch_prev = p_ch_eff.copy()
                tf_prev = tf_cur.copy()
                rho_prev = rho_cur.copy()

                if (
                    it >= 2
                    and rel_dp <= self.config.tol_power
                    and d_tf <= self.config.tol_t_fuel_k
                    and d_rho <= self.config.tol_rho_kg_m3
                    and d_dr_max <= self.config.tol_delta_r_m
                ):
                    converged = True
                    break
        finally:
            self.neutronics_driver.finalize()

        return CouplingResult(
            converged=converged,
            iterations=len(history),
            final_residual=float(last_res) if math.isfinite(last_res) else 0.0,
            history=tuple(history),
            k_eff=last_keff,
            k_eff_std=last_keff_std,
            power_conservation_err=float(last_p_err),
            mass_conservation_err=float(last_m_err),
            energy_conservation_err=float(last_e_err),
            metrics=last_metrics,
        )
