"""preCICE v3 adapter for *out-of-process* coupling with OpenFOAM and OFFBEAT (v0.5.0).

MIT license isolation: GPL codes (**OpenFOAM** and **OFFBEAT**) communicate
exclusively as independent processes (**preCICE**). Importing `precice` is
strictly *lazy* inside `create_precice_participant()`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from pysubchannel import __version__
from pysubchannel.core.properties import enthalpy_from_pt, interp_bilinear
from pysubchannel.coupling.base import CouplingDependencyError, CouplingResult
from pysubchannel.coupling.common.mesh_mapper import MeshMapper
from pysubchannel.coupling.registry import register_coupling_adapter


class PreciceParticipantProtocol(Protocol):
    """Subset compatible with `precice.Participant` (pyprecice >= 3.0)."""

    def set_mesh_vertices(
        self, mesh_name: str, positions: NDArray[np.float64]
    ) -> NDArray[np.int32]:
        ...

    def initialize(self) -> None:
        ...

    def is_coupling_ongoing(self) -> bool:
        ...

    def get_max_time_step_size(self) -> float:
        ...

    def requires_writing_checkpoint(self) -> bool:
        ...

    def requires_reading_checkpoint(self) -> bool:
        ...

    def read_data(
        self,
        mesh_name: str,
        data_name: str,
        vertex_ids: NDArray[np.int32],
        relative_read_time: float,
    ) -> NDArray[np.float64]:
        ...

    def write_data(
        self,
        mesh_name: str,
        data_name: str,
        vertex_ids: NDArray[np.int32],
        values: NDArray[np.float64],
    ) -> None:
        ...

    def advance(self, computed_time_step_size: float) -> None:
        ...

    def finalize(self) -> None:
        ...


def create_precice_participant(
    participant_name: str,
    config_file: str,
    rank: int = 0,
    size: int = 1,
) -> PreciceParticipantProtocol:
    """Create `precice.Participant` (pyprecice >= 3.0) via *lazy import*."""
    try:
        import precice
    except ImportError as exc:
        raise CouplingDependencyError(
            "Library `pyprecice` (`precice`) is not installed. "
            "Install via `pip install -e \".[coupling]\"` (requires libprecice >= 3.0) "
            "or use `InMemoryPreciceBroker` for deterministic tests."
        ) from exc
    return precice.Participant(participant_name, config_file, int(rank), int(size))  # type: ignore[no-any-return]


class InMemoryPreciceBroker:
    """Deterministic in-memory broker (2 or 3 participants, implicit *checkpointing*)."""

    def __init__(
        self,
        *,
        time_window_size: float = 0.1,
        max_time: float = 0.1,
        max_subiterations: int = 1,
    ) -> None:
        self.time_window_size = float(time_window_size)
        self.max_time = float(max_time)
        self.max_subiterations = max(int(max_subiterations), 1)
        self._data: dict[tuple[str, str], NDArray[np.float64]] = {}
        self._meshes: dict[str, NDArray[np.float64]] = {}
        self._participants: dict[str, InMemoryPreciceParticipant] = {}

    def register_participant(self, name: str) -> InMemoryPreciceParticipant:
        part = InMemoryPreciceParticipant(self, name)
        self._participants[name] = part
        return part

    def put_data(self, mesh_name: str, data_name: str, values: NDArray[np.float64]) -> None:
        self._data[(mesh_name, data_name)] = np.ascontiguousarray(values, dtype=np.float64).copy()

    def fetch_data(
        self, mesh_name: str, data_name: str, vertex_ids: NDArray[np.int32]
    ) -> NDArray[np.float64]:
        key = (mesh_name, data_name)
        if key not in self._data:
            return np.zeros(vertex_ids.size, dtype=np.float64)
        arr = self._data[key]
        if arr.size == vertex_ids.size:
            return arr.copy()
        return np.ascontiguousarray(arr[vertex_ids], dtype=np.float64).copy()


class InMemoryPreciceParticipant:
    """Deterministic in-memory participant compatible with `PreciceParticipantProtocol`."""

    def __init__(self, broker: InMemoryPreciceBroker, name: str) -> None:
        self.broker = broker
        self.name = name
        self._t: float = 0.0
        self._subiter: int = 0
        self._need_write_cp: bool = False
        self._need_read_cp: bool = False
        self._finalized: bool = False
        self.checkpoint_writes: int = 0
        self.checkpoint_reads: int = 0

    def trigger_rollback(self) -> None:
        """Force checkpoint re-read on the next implicit sub-iteration."""
        self._need_read_cp = True

    def set_mesh_vertices(
        self, mesh_name: str, positions: NDArray[np.float64]
    ) -> NDArray[np.int32]:
        pos = np.ascontiguousarray(positions, dtype=np.float64)
        self.broker._meshes[mesh_name] = pos
        return np.arange(pos.shape[0], dtype=np.int32)

    def initialize(self) -> None:
        self._t = 0.0
        self._subiter = 0
        if self.broker.max_subiterations > 1:
            self._need_write_cp = True

    def is_coupling_ongoing(self) -> bool:
        return (not self._finalized) and (self._t < self.broker.max_time - 1.0e-12)

    def get_max_time_step_size(self) -> float:
        return min(self.broker.time_window_size, max(self.broker.max_time - self._t, 0.0))

    def requires_writing_checkpoint(self) -> bool:
        if self._need_write_cp:
            self._need_write_cp = False
            self.checkpoint_writes += 1
            return True
        return False

    def requires_reading_checkpoint(self) -> bool:
        if self._need_read_cp:
            self._need_read_cp = False
            self.checkpoint_reads += 1
            return True
        return False

    def read_data(
        self,
        mesh_name: str,
        data_name: str,
        vertex_ids: NDArray[np.int32],
        relative_read_time: float,
    ) -> NDArray[np.float64]:
        return self.broker.fetch_data(mesh_name, data_name, vertex_ids)

    def write_data(
        self,
        mesh_name: str,
        data_name: str,
        vertex_ids: NDArray[np.int32],
        values: NDArray[np.float64],
    ) -> None:
        self.broker.put_data(mesh_name, data_name, values)

    def advance(self, computed_time_step_size: float) -> None:
        self._subiter += 1
        if self._subiter >= self.broker.max_subiterations:
            self._t += float(computed_time_step_size)
            self._subiter = 0
            if self.is_coupling_ongoing() and self.broker.max_subiterations > 1:
                self._need_write_cp = True
        else:
            self._need_read_cp = True

    def finalize(self) -> None:
        self._finalized = True


@dataclass(frozen=True)
class PreciceMeshInterface:
    """Definition of a boundary mesh registered in preCICE."""

    mesh_name: str
    vertex_positions: NDArray[np.float64]  # (n_verts, 3) [m]
    mapper_to_th: MeshMapper | None = None
    mapper_from_th: MeshMapper | None = None


@dataclass(frozen=True)
class PreciceCouplingConfig:
    """preCICE coupling configuration (2-way OpenFOAM, 2-way OFFBEAT, or 3-way)."""

    steady: bool = True
    dt_max: float = 0.1
    cfd_inlet_mode: str = "mass_flow_enthalpy"  # "mass_flow_enthalpy" | "velocity_temperature"
    structural_mode: str = "robin_neumann"  # "robin_neumann" | "dirichlet_deformation"
    read_doppler_from_structural: bool = True
    inlet_pressure_ref_pa: float = 15.5e6
    rod_radius_base_m: float = 4.75e-3
    heat_flux_is_linear: bool = True  # True: W/m | False: W/m² converted via 2*pi*R_co
    min_area_m2: float = 1.0e-7
    min_gap_m: float = 1.0e-5
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.cfd_inlet_mode not in ("mass_flow_enthalpy", "velocity_temperature"):
            raise ValueError(f"Invalid cfd_inlet_mode: '{self.cfd_inlet_mode}'.")
        if self.structural_mode not in ("robin_neumann", "dirichlet_deformation"):
            raise ValueError(f"Invalid structural_mode: '{self.structural_mode}'.")


@register_coupling_adapter(
    name="precice",
    display_name="preCICE v3 (OpenFOAM / OFFBEAT)",
    domain="cfd_structural",
    description="Out-of-process preCICE v3 coupling (OpenFOAM CFD and/or OFFBEAT fuel performance).",
    package="pysubchannel.coupling.precice",
    optional_dependencies=("precice",),
    out_of_process=True,
    ui_enabled_by_default=False,
    reference="Chourdakis et al. (2022) preCICE v3",
)
class PreciceCoupler:
    """Orchestrator for PySubchannel ↔ OpenFOAM (CFD) and/or OFFBEAT (thermomechanics) via preCICE."""

    def __init__(
        self,
        session: Any,
        participant: PreciceParticipantProtocol,
        config: PreciceCouplingConfig | None = None,
        *,
        cfd_inlet: PreciceMeshInterface | None = None,
        cfd_outlet: PreciceMeshInterface | None = None,
        structural_rods: PreciceMeshInterface | None = None,
    ) -> None:
        self.session = session
        self.participant = participant
        self.config = config if config is not None else PreciceCouplingConfig()
        self.cfd_inlet = cfd_inlet
        self.cfd_outlet = cfd_outlet
        self.structural_rods = structural_rods
        self._vids: dict[str, NDArray[np.int32]] = {}
        self._checkpoint: Any = None
        self.checkpoint_writes: int = 0
        self.checkpoint_reads: int = 0

    def _register_meshes(self) -> None:
        for iface in (self.cfd_inlet, self.cfd_outlet, self.structural_rods):
            if iface is not None:
                self._vids[iface.mesh_name] = self.participant.set_mesh_vertices(
                    iface.mesh_name, iface.vertex_positions
                )

    def _apply_cfd_inlet_and_outlet(self, precice_dt: float) -> None:
        n_ch = int(self.session.geom.n_ch)
        m_in = self.session.state.mass_flow[0, :].copy()
        h_in = self.session.state.enthalpy[0, :].copy()
        p_out: float | NDArray[np.float64] = self.session.state.pressure[-1, :].copy()

        if self.cfd_inlet is not None:
            mname = self.cfd_inlet.mesh_name
            vids = self._vids[mname]
            mapper = self.cfd_inlet.mapper_to_th
            if self.config.cfd_inlet_mode == "mass_flow_enthalpy":
                m_raw = self.participant.read_data(mname, "MassFlow", vids, precice_dt)
                h_raw = self.participant.read_data(mname, "Enthalpy", vids, precice_dt)
                if np.any(m_raw > 0.0) and np.any(h_raw > 0.0):
                    if mapper is not None:
                        m_in, h_in = mapper.map_mass_weighted_enthalpy(m_raw, h_raw)
                    else:
                        m_in = np.ascontiguousarray(m_raw[:n_ch], dtype=np.float64)
                        h_in = np.ascontiguousarray(h_raw[:n_ch], dtype=np.float64)
            else:
                v_raw = self.participant.read_data(mname, "Velocity", vids, precice_dt)
                t_raw = self.participant.read_data(mname, "Temperature", vids, precice_dt)
                if np.any(v_raw > 0.0) and np.any(t_raw > 0.0):
                    p_ref = float(
                        np.mean(self.session.state.pressure[0, :])
                        if np.any(self.session.state.pressure[0, :] > 0.0)
                        else self.config.inlet_pressure_ref_pa
                    )
                    fl = self.session.fluid
                    h_raw = np.array(
                        [enthalpy_from_pt(fl, p_ref, float(t)) for t in t_raw],
                        dtype=np.float64,
                    )
                    if mapper is not None:
                        v_ch = mapper.map_intensive_field(v_raw)
                        t_ch = mapper.map_intensive_field(t_raw)
                        h_raw_ch = np.array(
                            [enthalpy_from_pt(fl, p_ref, float(t)) for t in t_ch],
                            dtype=np.float64,
                        )
                        rho_in = np.array(
                            [
                                max(
                                    float(
                                        interp_bilinear(
                                            fl.rho, p_ref, float(hh), fl.p_min, fl.dp, fl.h_min, fl.dh
                                        )
                                    ),
                                    1.0,
                                )
                                for hh in h_raw_ch
                            ],
                            dtype=np.float64,
                        )
                        m_in = rho_in * self.session.geom.effective_area_2d()[0, :] * v_ch
                        h_in = h_raw_ch
                    else:
                        h_ch = h_raw[:n_ch]
                        rho_in = np.array(
                            [
                                max(
                                    float(
                                        interp_bilinear(
                                            fl.rho, p_ref, float(hh), fl.p_min, fl.dp, fl.h_min, fl.dh
                                        )
                                    ),
                                    1.0,
                                )
                                for hh in h_ch
                            ],
                            dtype=np.float64,
                        )
                        m_in = rho_in * self.session.geom.effective_area_2d()[0, :] * v_raw[:n_ch]
                        h_in = h_ch

        if self.cfd_outlet is not None:
            mname_o = self.cfd_outlet.mesh_name
            vids_o = self._vids[mname_o]
            p_raw = self.participant.read_data(mname_o, "Pressure", vids_o, precice_dt)
            if np.any(p_raw > 0.0):
                mapper_o = self.cfd_outlet.mapper_to_th
                p_out = (
                    mapper_o.map_intensive_field(p_raw)
                    if mapper_o is not None
                    else np.ascontiguousarray(p_raw[:n_ch], dtype=np.float64)
                )

        if self.cfd_inlet is not None or self.cfd_outlet is not None:
            self.session.set_inlet_bc(m_in, h_in, p_out)

    def _apply_structural_inputs(self, precice_dt: float) -> None:
        if self.structural_rods is None:
            return
        mname = self.structural_rods.mesh_name
        vids = self._vids[mname]
        n_z = int(self.session.geom.n_z)
        ptr, _, _, _, _, _ = self.session._build_rod_csr_topology()
        n_rods = int(ptr.shape[0] - 1)
        mapper = self.structural_rods.mapper_to_th

        dr_raw = self.participant.read_data(mname, "CladOuterRadiusDelta", vids, precice_dt)
        if np.any(dr_raw != 0.0):
            dr_flat = mapper.map_intensive_field(dr_raw) if mapper is not None else dr_raw
            self.session.apply_rod_radius_deformation(
                dr_flat.reshape((n_z, n_rods)),
                min_area=self.config.min_area_m2,
                min_gap=self.config.min_gap_m,
            )

        if self.config.structural_mode == "robin_neumann":
            q_name = "WallLinearHeatRate" if self.config.heat_flux_is_linear else "WallHeatFlux"
            q_raw = self.participant.read_data(mname, q_name, vids, precice_dt)
            if np.any(q_raw > 0.0):
                q_mapped = mapper.map_intensive_field(q_raw) if mapper is not None else q_raw
                if not self.config.heat_flux_is_linear:
                    q_mapped = q_mapped * (2.0 * math.pi * self.config.rod_radius_base_m)
                t_doppler_opt: NDArray[np.float64] | None = None
                if self.config.read_doppler_from_structural:
                    td_raw = self.participant.read_data(
                        mname, "FuelDopplerTemperature", vids, precice_dt
                    )
                    if np.any(td_raw > 0.0):
                        td_map = mapper.map_intensive_field(td_raw) if mapper is not None else td_raw
                        t_doppler_opt = td_map.reshape((n_z, n_rods))
                self.session.set_external_rod_wall_heat_flux(
                    q_mapped.reshape((n_z, n_rods)),
                    t_fuel_doppler=t_doppler_opt,
                )

    def _write_outputs(self) -> None:
        out_bc = self.session.get_outlet_boundary()
        if self.cfd_inlet is not None:
            mname = self.cfd_inlet.mesh_name
            vids = self._vids[mname]
            mf = self.cfd_inlet.mapper_from_th
            p_in = out_bc["p_plenum_inlet"]
            self.participant.write_data(
                mname, "Pressure", vids, mf.map_intensive_field(p_in) if mf is not None else p_in
            )
        if self.cfd_outlet is not None:
            mname = self.cfd_outlet.mesh_name
            vids = self._vids[mname]
            mf = self.cfd_outlet.mapper_from_th
            for dname, key in (
                ("MassFlow", "mass_flow"),
                ("Temperature", "temperature"),
                ("Enthalpy", "enthalpy"),
                ("Density", "density"),
            ):
                arr = out_bc[key]
                mapped = (
                    (mf.map_mass_flow(arr) if key == "mass_flow" else mf.map_intensive_field(arr))
                    if mf is not None
                    else arr
                )
                self.participant.write_data(mname, dname, vids, mapped)
        if self.structural_rods is not None:
            mname = self.structural_rods.mesh_name
            vids = self._vids[mname]
            mf = self.structural_rods.mapper_from_th
            sb = self.session.get_structural_boundary()
            for dname, key in (
                ("CladOuterTemperature", "t_clad_outer"),
                ("CoolantBulkTemperature", "t_bulk"),
                ("CoolantPressure", "pressure"),
                ("HeatTransferCoefficient", "htc"),
            ):
                arr = sb[key].ravel()
                self.participant.write_data(
                    mname, dname, vids, mf.map_intensive_field(arr) if mf is not None else arr
                )

    def run(self) -> CouplingResult:
        """Run the complete preCICE loop with implicit checkpointing support."""
        self._register_meshes()
        self.participant.initialize()
        steps = 0
        last_metrics: dict[str, float] = {}
        try:
            while self.participant.is_coupling_ongoing():
                if self.participant.requires_writing_checkpoint():
                    self._checkpoint = self.session.save_checkpoint()
                    self.checkpoint_writes += 1

                precice_dt = float(self.participant.get_max_time_step_size())
                self._apply_cfd_inlet_and_outlet(precice_dt)
                self._apply_structural_inputs(precice_dt)

                dt_arg = None if self.config.steady else min(precice_dt, self.config.dt_max)
                last_metrics = dict(self.session.solve(dt=dt_arg))
                self._write_outputs()

                self.participant.advance(precice_dt)
                if self.participant.requires_reading_checkpoint() and self._checkpoint is not None:
                    self.session.restore_checkpoint(self._checkpoint)
                    self.checkpoint_reads += 1
                else:
                    steps += 1
        finally:
            self.participant.finalize()

        return CouplingResult(
            converged=bool(last_metrics.get("converged", 1.0) >= 0.5),
            iterations=steps,
            final_residual=float(last_metrics.get("res_pressure", 0.0)),
            mass_conservation_err=float(last_metrics.get("mass_balance_error", 0.0)),
            energy_conservation_err=float(last_metrics.get("energy_balance_error", 0.0)),
            metrics=last_metrics,
        )


PRECICE_SCENARIOS = (
    "openfoam_subchannel",
    "offbeat_subchannel",
    "three_way_openfoam_subchannel_offbeat",
    "four_way_openmc_openfoam_subchannel_offbeat",
)


def generate_precice_config_xml(
    scenario: str = "three_way_openfoam_subchannel_offbeat",
    *,
    time_window_size: float = 0.1,
    max_time: float = 1.0,
    max_iterations: int = 20,
    convergence_tol: float = 1.0e-5,
    acceleration: str = "IQN-ILS",
) -> str:
    """Generate a valid `precice-config.xml` under the preCICE v3 schema."""
    if scenario not in PRECICE_SCENARIOS:
        raise ValueError(
            f"Invalid preCICE scenario: '{scenario}'. Use one of {list(PRECICE_SCENARIOS)}."
        )
    has_cfd = scenario in (
        "openfoam_subchannel",
        "three_way_openfoam_subchannel_offbeat",
        "four_way_openmc_openfoam_subchannel_offbeat",
    )
    has_offbeat = scenario in (
        "offbeat_subchannel",
        "three_way_openfoam_subchannel_offbeat",
        "four_way_openmc_openfoam_subchannel_offbeat",
    )
    accel_tag = (
        '    <acceleration:IQN-ILS><data name="Pressure" mesh="CFDOutletMesh"/><preconditioner type="residual-sum"/></acceleration:IQN-ILS>\n'
        if acceleration.upper() == "IQN-ILS"
        else '    <acceleration:constant><relaxation value="0.5"/></acceleration:constant>\n'
    )

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<precice-configuration xmlns:data="data" xmlns:mapping="mapping" xmlns:m2n="m2n" xmlns:coupling="coupling" xmlns:coupling-scheme="coupling-scheme" xmlns:acceleration="acceleration">',
        f'  <!-- Scenario: {scenario} (PySubchannel v{__version__}) -->',
        '  <data:scalar name="MassFlow"/>',
        '  <data:scalar name="Enthalpy"/>',
        '  <data:scalar name="Temperature"/>',
        '  <data:scalar name="Density"/>',
        '  <data:scalar name="Pressure"/>',
        '  <data:scalar name="CladOuterTemperature"/>',
        '  <data:scalar name="CoolantBulkTemperature"/>',
        '  <data:scalar name="CoolantPressure"/>',
        '  <data:scalar name="HeatTransferCoefficient"/>',
        '  <data:scalar name="CladOuterRadiusDelta"/>',
        '  <data:scalar name="WallLinearHeatRate"/>',
        '  <data:scalar name="FuelDopplerTemperature"/>',
    ]

    if has_cfd:
        lines.extend([
            '  <mesh name="CFDInletMesh" dimensions="3">',
            '    <use-data name="MassFlow"/>',
            '    <use-data name="Enthalpy"/>',
            '    <use-data name="Pressure"/>',
            '  </mesh>',
            '  <mesh name="CFDOutletMesh" dimensions="3">',
            '    <use-data name="Pressure"/>',
            '    <use-data name="MassFlow"/>',
            '    <use-data name="Temperature"/>',
            '    <use-data name="Enthalpy"/>',
            '    <use-data name="Density"/>',
            '  </mesh>',
        ])
    if has_offbeat:
        lines.extend([
            '  <mesh name="StructuralRodsMesh" dimensions="3">',
            '    <use-data name="CladOuterTemperature"/>',
            '    <use-data name="CoolantBulkTemperature"/>',
            '    <use-data name="CoolantPressure"/>',
            '    <use-data name="HeatTransferCoefficient"/>',
            '    <use-data name="CladOuterRadiusDelta"/>',
            '    <use-data name="WallLinearHeatRate"/>',
            '    <use-data name="FuelDopplerTemperature"/>',
            '  </mesh>',
        ])

    lines.append('  <participant name="PySubchannel">')
    if has_cfd:
        lines.extend([
            '    <provide-mesh name="CFDInletMesh"/>',
            '    <provide-mesh name="CFDOutletMesh"/>',
            '    <read-data name="MassFlow" mesh="CFDInletMesh"/>',
            '    <read-data name="Enthalpy" mesh="CFDInletMesh"/>',
            '    <write-data name="Pressure" mesh="CFDInletMesh"/>',
            '    <read-data name="Pressure" mesh="CFDOutletMesh"/>',
            '    <write-data name="MassFlow" mesh="CFDOutletMesh"/>',
            '    <write-data name="Temperature" mesh="CFDOutletMesh"/>',
            '    <write-data name="Enthalpy" mesh="CFDOutletMesh"/>',
            '    <write-data name="Density" mesh="CFDOutletMesh"/>',
        ])
    if has_offbeat:
        lines.extend([
            '    <provide-mesh name="StructuralRodsMesh"/>',
            '    <write-data name="CladOuterTemperature" mesh="StructuralRodsMesh"/>',
            '    <write-data name="CoolantBulkTemperature" mesh="StructuralRodsMesh"/>',
            '    <write-data name="CoolantPressure" mesh="StructuralRodsMesh"/>',
            '    <write-data name="HeatTransferCoefficient" mesh="StructuralRodsMesh"/>',
            '    <read-data name="CladOuterRadiusDelta" mesh="StructuralRodsMesh"/>',
            '    <read-data name="WallLinearHeatRate" mesh="StructuralRodsMesh"/>',
            '    <read-data name="FuelDopplerTemperature" mesh="StructuralRodsMesh"/>',
        ])
    lines.append('  </participant>')

    if has_cfd:
        lines.extend([
            '  <participant name="OpenFOAM">',
            '    <receive-mesh name="CFDInletMesh" from="PySubchannel"/>',
            '    <receive-mesh name="CFDOutletMesh" from="PySubchannel"/>',
            '    <write-data name="MassFlow" mesh="CFDInletMesh"/>',
            '    <write-data name="Enthalpy" mesh="CFDInletMesh"/>',
            '    <read-data name="Pressure" mesh="CFDInletMesh"/>',
            '    <write-data name="Pressure" mesh="CFDOutletMesh"/>',
            '    <read-data name="MassFlow" mesh="CFDOutletMesh"/>',
            '    <read-data name="Temperature" mesh="CFDOutletMesh"/>',
            '    <read-data name="Enthalpy" mesh="CFDOutletMesh"/>',
            '    <read-data name="Density" mesh="CFDOutletMesh"/>',
            '  </participant>',
            '  <m2n:sockets acceptor="PySubchannel" connector="OpenFOAM"/>',
            '  <coupling-scheme:parallel-implicit>',
            '    <participants first="PySubchannel" second="OpenFOAM"/>',
            f'    <max-time value="{max_time:.6g}"/>',
            f'    <time-window-size value="{time_window_size:.6g}"/>',
            f'    <max-iterations value="{int(max_iterations)}"/>',
            '    <exchange data="MassFlow" mesh="CFDInletMesh" from="OpenFOAM" to="PySubchannel"/>',
            '    <exchange data="Enthalpy" mesh="CFDInletMesh" from="OpenFOAM" to="PySubchannel"/>',
            '    <exchange data="Pressure" mesh="CFDInletMesh" from="PySubchannel" to="OpenFOAM"/>',
            '    <exchange data="Pressure" mesh="CFDOutletMesh" from="OpenFOAM" to="PySubchannel"/>',
            '    <exchange data="MassFlow" mesh="CFDOutletMesh" from="PySubchannel" to="OpenFOAM"/>',
            '    <exchange data="Temperature" mesh="CFDOutletMesh" from="PySubchannel" to="OpenFOAM"/>',
            '    <exchange data="Enthalpy" mesh="CFDOutletMesh" from="PySubchannel" to="OpenFOAM"/>',
            '    <exchange data="Density" mesh="CFDOutletMesh" from="PySubchannel" to="OpenFOAM"/>',
            f'    <relative-convergence-measure limit="{convergence_tol:.3e}" data="Pressure" mesh="CFDOutletMesh"/>',
            accel_tag.rstrip("\n"),
            '  </coupling-scheme:parallel-implicit>',
        ])
    if has_offbeat:
        lines.extend([
            '  <participant name="OFFBEAT">',
            '    <receive-mesh name="StructuralRodsMesh" from="PySubchannel"/>',
            '    <read-data name="CladOuterTemperature" mesh="StructuralRodsMesh"/>',
            '    <read-data name="CoolantBulkTemperature" mesh="StructuralRodsMesh"/>',
            '    <read-data name="CoolantPressure" mesh="StructuralRodsMesh"/>',
            '    <read-data name="HeatTransferCoefficient" mesh="StructuralRodsMesh"/>',
            '    <write-data name="CladOuterRadiusDelta" mesh="StructuralRodsMesh"/>',
            '    <write-data name="WallLinearHeatRate" mesh="StructuralRodsMesh"/>',
            '    <write-data name="FuelDopplerTemperature" mesh="StructuralRodsMesh"/>',
            '  </participant>',
            '  <m2n:sockets acceptor="PySubchannel" connector="OFFBEAT"/>',
            '  <coupling-scheme:parallel-implicit>',
            '    <participants first="PySubchannel" second="OFFBEAT"/>',
            f'    <max-time value="{max_time:.6g}"/>',
            f'    <time-window-size value="{time_window_size:.6g}"/>',
            f'    <max-iterations value="{int(max_iterations)}"/>',
            '    <exchange data="CladOuterTemperature" mesh="StructuralRodsMesh" from="PySubchannel" to="OFFBEAT"/>',
            '    <exchange data="CoolantBulkTemperature" mesh="StructuralRodsMesh" from="PySubchannel" to="OFFBEAT"/>',
            '    <exchange data="CoolantPressure" mesh="StructuralRodsMesh" from="PySubchannel" to="OFFBEAT"/>',
            '    <exchange data="HeatTransferCoefficient" mesh="StructuralRodsMesh" from="PySubchannel" to="OFFBEAT"/>',
            '    <exchange data="CladOuterRadiusDelta" mesh="StructuralRodsMesh" from="OFFBEAT" to="PySubchannel"/>',
            '    <exchange data="WallLinearHeatRate" mesh="StructuralRodsMesh" from="OFFBEAT" to="PySubchannel"/>',
            '    <exchange data="FuelDopplerTemperature" mesh="StructuralRodsMesh" from="OFFBEAT" to="PySubchannel"/>',
            f'    <relative-convergence-measure limit="{convergence_tol:.3e}" data="CladOuterRadiusDelta" mesh="StructuralRodsMesh"/>',
            '  </coupling-scheme:parallel-implicit>',
        ])

    lines.append('</precice-configuration>')
    return "\n".join(lines) + "\n"
