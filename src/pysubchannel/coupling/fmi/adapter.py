"""Bidirectional FMI 2.0 Co-Simulation adapter for PySubchannel (Ring 3, v0.5.0).

Supports:
  - `PySubchannelFMUSlave`: complete FMI 2.0 CS lifecycle (`setup_experiment`, `do_step`,
    `get/set/serialize/deserialize_fmu_state`, `reset`, `terminate`), with fixed parameter
    `inlet_bc_type` (`"enthalpy"` or `"temperature"`) eliminating ambiguity.
  - `generate_model_description_xml`, `generate_pythonfmu_wrapper_script`, and `export_fmu`:
    exports a portable `.fmu` ZIP package or invokes `pythonfmu` (*lazy import*).
  - `FmpySlaveWrapper`: *lazy* wrapper to run external FMUs via `fmpy`.
  - `SimplePrimaryLoopModel` and `FMICoSimMaster`: explicit and implicit co-simulation
    with *rollback* via `FMUstate`.
"""

from __future__ import annotations

import io
import math
import tempfile
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysubchannel import __version__
from pysubchannel.core.properties import enthalpy_from_pt, interp_bilinear
from pysubchannel.coupling.base import CouplingDependencyError
from pysubchannel.coupling.registry import register_coupling_adapter
from pysubchannel.session import SessionCheckpoint, SubchannelSession


@dataclass(frozen=True)
class FMUVariableSpec:
    """Canonical specification of an FMI 2.0 variable (`Real` / `String`, strict SI)."""

    name: str
    value_reference: int
    causality: str  # "input" | "output" | "parameter"
    variability: str  # "continuous" | "fixed"
    unit: str
    description: str
    default: float | str


FMU_VARIABLES: tuple[FMUVariableSpec, ...] = (
    # Fixed parameter
    FMUVariableSpec(
        "inlet_bc_type", 200, "parameter", "fixed", "-",
        "Explicit thermal inlet selection: 'enthalpy' or 'temperature'.",
        "enthalpy",
    ),
    # 7 Continuous inputs (SI)
    FMUVariableSpec("mass_flow_total", 0, "input", "continuous", "kg/s", "Total inlet mass flow rate.", 10.0),
    FMUVariableSpec("h_inlet", 1, "input", "continuous", "J/kg", "Inlet specific enthalpy (when inlet_bc_type='enthalpy').", 1.32e6),
    FMUVariableSpec("t_inlet", 2, "input", "continuous", "K", "Inlet temperature (when inlet_bc_type='temperature').", 569.15),
    FMUVariableSpec("pressure_out", 3, "input", "continuous", "Pa", "Absolute core outlet pressure.", 15.5e6),
    FMUVariableSpec("power_factor", 4, "input", "continuous", "1", "Prompt power multiplication factor.", 1.0),
    FMUVariableSpec("rho_ext", 5, "input", "continuous", "1", "External reactivity [dk/k] for 0D point kinetics.", 0.0),
    FMUVariableSpec("spider_insertion", 6, "input", "continuous", "1", "Fractional RCCA spider insertion [0=ARO, 1=ARI].", 0.0),
    # 13 Continuous outputs (SI)
    FMUVariableSpec("delta_p_core", 100, "output", "continuous", "Pa", "Total core pressure drop (inlet plenum -> outlet).", 0.0),
    FMUVariableSpec("h_out_mixed", 101, "output", "continuous", "J/kg", "Mixed mean outlet enthalpy.", 0.0),
    FMUVariableSpec("t_out_mixed", 102, "output", "continuous", "K", "Mixed mean outlet temperature.", 0.0),
    FMUVariableSpec("mass_flow_out", 103, "output", "continuous", "kg/s", "Total outlet mass flow rate.", 0.0),
    FMUVariableSpec("total_power_w", 104, "output", "continuous", "W", "Thermal power transferred to the fluid.", 0.0),
    FMUVariableSpec("min_dnbr", 105, "output", "continuous", "1", "Minimum DNBR (capped at 1e6 when infinite).", 1.0e6),
    FMUVariableSpec("max_t_fuel_centerline", 106, "output", "continuous", "K", "Maximum fuel centerline temperature.", 0.0),
    FMUVariableSpec("max_t_clad_outer", 107, "output", "continuous", "K", "Maximum outer cladding surface temperature.", 0.0),
    FMUVariableSpec("max_void_fraction", 108, "output", "continuous", "1", "Maximum void fraction.", 0.0),
    FMUVariableSpec("power_rel", 109, "output", "continuous", "1", "Relative total power (P/P0).", 1.0),
    FMUVariableSpec("k_loss_total_mixed", 110, "output", "continuous", "1", "Mixed total pressure loss coefficient.", 0.0),
    FMUVariableSpec("mass_balance_error", 111, "output", "continuous", "1", "Relative mass conservation error.", 0.0),
    FMUVariableSpec("energy_balance_error", 112, "output", "continuous", "1", "Relative energy conservation error.", 0.0),
)

_VAR_BY_NAME: dict[str, FMUVariableSpec] = {v.name: v for v in FMU_VARIABLES}
_VAR_BY_VR: dict[int, FMUVariableSpec] = {v.value_reference: v for v in FMU_VARIABLES}


def _finite_cap(val: float, cap: float = 1.0e6) -> float:
    return float(cap) if (not math.isfinite(val) or val > cap) else float(val)


@register_coupling_adapter(
    name="fmi",
    display_name="FMI 2.0 Co-Simulation (System Codes)",
    domain="system",
    description="FMI 2.0 CS co-simulation (FMU Slave, portable .fmu export, or FMICoSimMaster).",
    package="pysubchannel.coupling.fmi",
    optional_dependencies=("fmpy",),
    out_of_process=False,
    ui_enabled_by_default=False,
    reference="Modelica Association FMI 2.0 Standard",
)
class PySubchannelFMUSlave:
    """FMI 2.0 Co-Simulation slave backed by `SubchannelSession`."""

    def __init__(
        self,
        session: SubchannelSession,
        *,
        inlet_bc_type: str = "enthalpy",
        model_name: str = "PySubchannelFMU",
        steady_step: bool = False,
    ) -> None:
        bc = inlet_bc_type.strip().lower()
        if bc not in ("enthalpy", "temperature"):
            raise ValueError(
                f"Invalid inlet_bc_type: '{inlet_bc_type}'. Use 'enthalpy' or 'temperature'."
            )
        self.session = session
        self.inlet_bc_type = bc
        self.model_name = str(model_name)
        self.steady_step = bool(steady_step)

        self._m_weights = session.state.mass_flow[0, :].copy()
        w_sum = float(np.sum(self._m_weights))
        if w_sum > 0.0:
            self._m_weights /= w_sum
        else:
            area0 = session.geom.effective_area_2d()[0, :]
            self._m_weights = area0 / max(float(np.sum(area0)), 1.0e-30)

        m_tot_init = max(float(np.sum(session.state.mass_flow[0, :])), 1.0e-6)
        h_in_init = float(np.mean(session.state.enthalpy[0, :]))
        p_out_init = float(np.mean(session.state.pressure[-1, :]))
        t_in_init = (
            float(np.mean(session.state.temperature[0, :]))
            if np.any(session.state.temperature[0, :] > 0.0)
            else 569.15
        )
        self._inputs: dict[str, float] = {
            "mass_flow_total": m_tot_init,
            "h_inlet": h_in_init if h_in_init > 0.0 else 1.32e6,
            "t_inlet": t_in_init,
            "pressure_out": p_out_init if p_out_init > 0.0 else 15.5e6,
            "power_factor": 1.0,
            "rho_ext": 0.0,
            "spider_insertion": 0.0,
        }
        self._outputs: dict[str, float] = {
            v.name: float(v.default) for v in FMU_VARIABLES if v.causality == "output"
        }
        self._start_time: float = 0.0
        self._stop_time: float | None = None
        self._current_time: float = 0.0
        self._in_init_mode: bool = False
        self._terminated: bool = False
        self._initial_cp: SessionCheckpoint | None = None
        self._q_rod_init: NDArray[np.float64] | None = (
            session._q_rod.copy() if session._q_rod is not None else None
        )
        self._q_ch_init: NDArray[np.float64] = (
            session._q_ch_gen.copy()
            if np.any(session._q_ch_gen > 0.0)
            else session.state.linear_power.copy()
        )

    @classmethod
    def from_yaml(
        cls,
        yaml_path: str | Path,
        *,
        inlet_bc_type: str = "enthalpy",
        model_name: str = "PySubchannelFMU",
    ) -> PySubchannelFMUSlave:
        from pysubchannel.io.input_file import SimulationInput
        from pysubchannel.io.runner import build_simulation

        sim_in = SimulationInput.from_file(yaml_path)
        built = build_simulation(sim_in)
        return cls(
            built.session,
            inlet_bc_type=inlet_bc_type,
            model_name=model_name,
        )

    def _apply_inputs_to_session(self) -> None:
        p_out = float(self._inputs["pressure_out"])
        if self.inlet_bc_type == "enthalpy":
            h_val = float(self._inputs["h_inlet"])
        else:
            h_val = enthalpy_from_pt(
                self.session.fluid, p_out, float(self._inputs["t_inlet"])
            )
        m_in = self._m_weights * float(self._inputs["mass_flow_total"])
        h_in = np.full(self.session.geom.n_ch, h_val, dtype=np.float64)
        self.session.set_inlet_bc(m_in, h_in, p_out)
        pf = float(self._inputs["power_factor"])
        self.session.set_fission_power_factor(pf)
        if not (self.session.kinetics_spec is not None and self.session.kinetics_spec.is_active):
            if self._q_rod_init is not None:
                self.session.set_linear_power(pf * self._q_rod_init)
            elif np.any(self._q_ch_init > 0.0):
                self.session.set_linear_power(pf * self._q_ch_init)
        self.session.set_reactivity_external(float(self._inputs["rho_ext"]))
        if (
            self.session.core_model is not None
            and self.session.core_model.upper_nozzle is not None
            and self.session.core_model.upper_nozzle.spider is not None
        ):
            self.session.set_spider_insertion(float(np.clip(self._inputs["spider_insertion"], 0.0, 1.0)))

    def _capture_outputs(self, metrics: dict[str, float]) -> None:
        sys_resp = self.session.get_system_response()
        st = self.session.state
        t_fuel_max = float(metrics.get("max_t_fuel_centerline", 0.0))
        t_clad_max = float(metrics.get("max_t_clad_outer", 0.0))
        if t_clad_max <= 0.0 and np.any(st.t_clad_outer > 0.0):
            t_clad_max = float(np.max(st.t_clad_outer))
        min_dnbr = _finite_cap(float(np.min(st.dnbr)) if np.any(np.isfinite(st.dnbr)) else 1.0e6)
        self._outputs = {
            "delta_p_core": float(sys_resp["delta_p_core"]),
            "h_out_mixed": float(sys_resp["h_out_mixed"]),
            "t_out_mixed": float(sys_resp["t_out_mixed"]),
            "mass_flow_out": float(sys_resp["mass_flow_total"]),
            "total_power_w": float(sys_resp["total_power_w"]),
            "min_dnbr": min_dnbr,
            "max_t_fuel_centerline": t_fuel_max,
            "max_t_clad_outer": t_clad_max,
            "max_void_fraction": float(np.max(st.void_fraction)),
            "power_rel": float(metrics.get("power_rel", self._inputs["power_factor"])),
            "k_loss_total_mixed": float(sys_resp["k_loss_total_mixed"]),
            "mass_balance_error": float(metrics.get("mass_balance_error", 0.0)),
            "energy_balance_error": float(metrics.get("energy_balance_error", 0.0)),
        }

    def setup_experiment(
        self,
        *,
        start_time: float = 0.0,
        stop_time: float | None = None,
        tolerance: float | None = None,
    ) -> None:
        del tolerance
        self._start_time = float(start_time)
        self._stop_time = float(stop_time) if stop_time is not None else None
        self._current_time = float(start_time)
        self._terminated = False

    def enter_initialization_mode(self) -> None:
        self._in_init_mode = True

    def exit_initialization_mode(self) -> None:
        self._in_init_mode = False
        if self._q_rod_init is None and self.session._q_rod is not None:
            self._q_rod_init = self.session._q_rod.copy()
        if not np.any(self._q_ch_init > 0.0) and np.any(self.session.state.linear_power > 0.0):
            self._q_ch_init = self.session.state.linear_power.copy()
        self._apply_inputs_to_session()
        metrics = self.session.solve(dt=None)
        self._capture_outputs(metrics)
        self._initial_cp = self.session.save_checkpoint()

    def set_inputs(self, values: dict[str, float]) -> None:
        for name, val in values.items():
            if name not in self._inputs:
                raise KeyError(f"Unknown FMU input: '{name}'.")
            fv = float(val)
            if not math.isfinite(fv):
                raise ValueError(f"Non-finite value for FMU input '{name}': {val}.")
            self._inputs[name] = fv

    def get_outputs(self) -> dict[str, float]:
        return dict(self._outputs)

    def set_real(self, value_references: list[int], values: list[float]) -> None:
        for vr, val in zip(value_references, values, strict=True):
            if vr not in _VAR_BY_VR:
                raise KeyError(f"Invalid FMU valueReference: {vr}.")
            spec = _VAR_BY_VR[vr]
            if spec.causality != "input":
                raise ValueError(f"Variable '{spec.name}' (vr={vr}) is not an input.")
            self.set_inputs({spec.name: val})

    def get_real(self, value_references: list[int]) -> list[float]:
        out: list[float] = []
        for vr in value_references:
            if vr not in _VAR_BY_VR:
                raise KeyError(f"Invalid FMU valueReference: {vr}.")
            spec = _VAR_BY_VR[vr]
            if spec.causality == "input":
                out.append(float(self._inputs[spec.name]))
            elif spec.causality == "output":
                out.append(float(self._outputs[spec.name]))
            else:
                raise ValueError(f"Variable '{spec.name}' (vr={vr}) is not Real.")
        return out

    def do_step(
        self,
        current_communication_point: float,
        communication_step_size: float,
        *,
        no_set_fmu_state_prior_to_current_point: bool = True,
    ) -> bool:
        del no_set_fmu_state_prior_to_current_point
        if self._terminated:
            raise RuntimeError("FMU already terminated (terminate was called).")
        dt = float(communication_step_size)
        if dt <= 0.0 or not math.isfinite(dt):
            raise ValueError(f"communication_step_size must be > 0, got {dt}.")
        self._apply_inputs_to_session()
        if self.steady_step:
            metrics = self.session.solve(dt=None)
        else:
            metrics = self.session.solve(dt=dt)
        ok = bool(metrics.get("converged", 0.0) >= 0.5)
        if ok:
            self._current_time = float(current_communication_point) + dt
            self._capture_outputs(metrics)
        return ok

    def get_fmu_state(self) -> tuple[SessionCheckpoint, dict[str, float], dict[str, float], float]:
        return (
            self.session.save_checkpoint(),
            dict(self._inputs),
            dict(self._outputs),
            float(self._current_time),
        )

    def set_fmu_state(
        self, state: tuple[SessionCheckpoint, dict[str, float], dict[str, float], float]
    ) -> None:
        cp, ins, outs, cur_t = state
        self.session.restore_checkpoint(cp)
        self._inputs = dict(ins)
        self._outputs = dict(outs)
        self._current_time = float(cur_t)

    def serialize_fmu_state(
        self, state: tuple[SessionCheckpoint, dict[str, float], dict[str, float], float]
    ) -> bytes:
        cp, ins, outs, cur_t = state
        import json

        with tempfile.TemporaryDirectory() as td:
            cp_path = cp.save_npz(Path(td) / "cp.npz", compressed=True)
            cp_bytes = cp_path.read_bytes()
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("checkpoint.npz", cp_bytes)
            zf.writestr(
                "meta.json",
                json.dumps({"inputs": ins, "outputs": outs, "current_time": cur_t}),
            )
        return buf.getvalue()

    def deserialize_fmu_state(
        self, serialized: bytes
    ) -> tuple[SessionCheckpoint, dict[str, float], dict[str, float], float]:
        import json

        with zipfile.ZipFile(io.BytesIO(serialized), "r") as zf:
            cp_bytes = zf.read("checkpoint.npz")
            meta = json.loads(zf.read("meta.json").decode("utf-8"))
        with tempfile.TemporaryDirectory() as td:
            cp_path = Path(td) / "cp.npz"
            cp_path.write_bytes(cp_bytes)
            cp = SessionCheckpoint.load_npz(cp_path)
        return (
            cp,
            {k: float(v) for k, v in meta["inputs"].items()},
            {k: float(v) for k, v in meta["outputs"].items()},
            float(meta["current_time"]),
        )

    def reset(self) -> None:
        if self._initial_cp is not None:
            self.session.restore_checkpoint(self._initial_cp)
            self._capture_outputs(self.session.last_metrics)
        else:
            self.session.reset_state()
        self._current_time = self._start_time
        self._terminated = False

    def terminate(self) -> None:
        self._terminated = True


def generate_model_description_xml(
    model_name: str = "PySubchannelFMU",
    *,
    inlet_bc_type: str = "enthalpy",
    guid: str | None = None,
    description: str | None = None,
) -> str:
    """Generate a valid `modelDescription.xml` for FMI 2.0 Co-Simulation."""
    bc = inlet_bc_type.strip().lower()
    if bc not in ("enthalpy", "temperature"):
        raise ValueError(f"Invalid inlet_bc_type: '{inlet_bc_type}'.")
    fmu_guid = guid or f"{{{uuid.uuid4()}}}"
    desc = description or f"PySubchannel v{__version__} PWR subchannel analysis FMU (FMI 2.0 CS)."
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<fmiModelDescription fmiVersion="2.0"',
        f'  modelName="{model_name}"',
        f'  guid="{fmu_guid}"',
        f'  description="{desc}"',
        f'  generationTool="PySubchannel v{__version__}">',
        f'  <CoSimulation modelIdentifier="{model_name}" canHandleVariableCommunicationStepSize="true" canGetAndSetFMUstate="true" canSerializeFMUstate="true"/>',
        '  <ModelVariables>',
    ]
    out_indices: list[int] = []
    for idx, v in enumerate(FMU_VARIABLES, start=1):
        if v.name == "inlet_bc_type":
            lines.append(
                f'    <ScalarVariable name="{v.name}" valueReference="{v.value_reference}" '
                f'causality="{v.causality}" variability="{v.variability}" description="{v.description}">'
            )
            lines.append(f'      <String start="{bc}"/>')
            lines.append("    </ScalarVariable>")
        else:
            lines.append(
                f'    <ScalarVariable name="{v.name}" valueReference="{v.value_reference}" '
                f'causality="{v.causality}" variability="{v.variability}" description="{v.description}">'
            )
            if v.causality == "input":
                lines.append(f'      <Real start="{float(v.default):.8g}" unit="{v.unit}"/>')
            else:
                lines.append(f'      <Real unit="{v.unit}"/>')
                out_indices.append(idx)
            lines.append("    </ScalarVariable>")
    lines.append("  </ModelVariables>")
    lines.append("  <ModelStructure>")
    lines.append("    <Outputs>")
    for oi in out_indices:
        lines.append(f'      <Unknown index="{oi}"/>')
    lines.append("    </Outputs>")
    lines.append("  </ModelStructure>")
    lines.append("</fmiModelDescription>")
    return "\n".join(lines) + "\n"


def generate_pythonfmu_wrapper_script(
    case_filename: str = "case.yaml",
    *,
    model_name: str = "PySubchannelFMU",
    inlet_bc_type: str = "enthalpy",
) -> str:
    """Generate a PythonFMU wrapper script (`Fmi2Slave`) wrapping `PySubchannelFMUSlave`."""
    return f'''"""PythonFMU wrapper automatically generated by PySubchannel v{__version__}."""
from pathlib import Path
from pythonfmu import Fmi2Causality, Fmi2Slave, Fmi2Variability, Real, String
from pysubchannel.coupling.fmi import PySubchannelFMUSlave


class {model_name}(Fmi2Slave):
    author = "PySubchannel"
    description = "PySubchannel FMI 2.0 Co-Simulation slave"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.inlet_bc_type = "{inlet_bc_type}"
        self.mass_flow_total = 10.0
        self.h_inlet = 1.32e6
        self.t_inlet = 569.15
        self.pressure_out = 15.5e6
        self.power_factor = 1.0
        self.rho_ext = 0.0
        self.spider_insertion = 0.0
        self.delta_p_core = 0.0
        self.h_out_mixed = 0.0
        self.t_out_mixed = 0.0
        self.mass_flow_out = 0.0
        self.total_power_w = 0.0
        self.min_dnbr = 1.0e6
        self.max_t_fuel_centerline = 0.0
        self.max_t_clad_outer = 0.0
        self.max_void_fraction = 0.0
        self.power_rel = 1.0
        self.k_loss_total_mixed = 0.0
        self.mass_balance_error = 0.0
        self.energy_balance_error = 0.0
        self._slave = None

        self.register_variable(String("inlet_bc_type", causality=Fmi2Causality.parameter, variability=Fmi2Variability.fixed))
        for name in ("mass_flow_total", "h_inlet", "t_inlet", "pressure_out", "power_factor", "rho_ext", "spider_insertion"):
            self.register_variable(Real(name, causality=Fmi2Causality.input))
        for name in ("delta_p_core", "h_out_mixed", "t_out_mixed", "mass_flow_out", "total_power_w", "min_dnbr", "max_t_fuel_centerline", "max_t_clad_outer", "max_void_fraction", "power_rel", "k_loss_total_mixed", "mass_balance_error", "energy_balance_error"):
            self.register_variable(Real(name, causality=Fmi2Causality.output))

    def exit_initialization_mode(self):
        yaml_path = Path(self.resources) / "{case_filename}"
        self._slave = PySubchannelFMUSlave.from_yaml(yaml_path, inlet_bc_type=self.inlet_bc_type, model_name="{model_name}")
        self._slave.setup_experiment(start_time=0.0)
        self._slave.set_inputs({{
            "mass_flow_total": self.mass_flow_total,
            "h_inlet": self.h_inlet,
            "t_inlet": self.t_inlet,
            "pressure_out": self.pressure_out,
            "power_factor": self.power_factor,
            "rho_ext": self.rho_ext,
            "spider_insertion": self.spider_insertion,
        }})
        self._slave.exit_initialization_mode()
        self._sync_outputs()

    def do_step(self, current_time: float, step_size: float) -> bool:
        self._slave.set_inputs({{
            "mass_flow_total": self.mass_flow_total,
            "h_inlet": self.h_inlet,
            "t_inlet": self.t_inlet,
            "pressure_out": self.pressure_out,
            "power_factor": self.power_factor,
            "rho_ext": self.rho_ext,
            "spider_insertion": self.spider_insertion,
        }})
        ok = self._slave.do_step(current_time, step_size)
        self._sync_outputs()
        return ok

    def _sync_outputs(self):
        for k, v in self._slave.get_outputs().items():
            setattr(self, k, v)
'''


def export_fmu(
    case_yaml_path: str | Path,
    output_fmu_path: str | Path,
    *,
    inlet_bc_type: str = "enthalpy",
    model_name: str = "PySubchannelFMU",
    build_with_pythonfmu: bool = False,
) -> Path:
    """Export an FMI 2.0 CS `.fmu` package (portable ZIP or built via lazy `pythonfmu`)."""
    src = Path(case_yaml_path)
    if not src.is_file():
        raise FileNotFoundError(f"Base YAML file not found: {src}")
    out = Path(output_fmu_path)
    if out.suffix.lower() != ".fmu":
        out = out.with_suffix(".fmu")
    out.parent.mkdir(parents=True, exist_ok=True)

    if build_with_pythonfmu:
        try:
            from pythonfmu.builder import FmuBuilder
        except ImportError as exc:
            raise CouplingDependencyError(
                "Library `pythonfmu` is not installed. "
                "Install via `pip install -e \".[coupling]\"` or use `build_with_pythonfmu=False` "
                "to generate the portable `.fmu` package."
            ) from exc
        with tempfile.TemporaryDirectory() as td:
            wrapper_path = Path(td) / f"{model_name}.py"
            wrapper_path.write_text(
                generate_pythonfmu_wrapper_script(
                    src.name, model_name=model_name, inlet_bc_type=inlet_bc_type
                ),
                encoding="utf-8",
            )
            built_path = FmuBuilder.build_FMU(
                script_file=wrapper_path,
                dest=out.parent,
                project_files=[src],
            )
            if Path(built_path) != out:
                Path(built_path).replace(out)
        return out

    xml_text = generate_model_description_xml(model_name, inlet_bc_type=inlet_bc_type)
    wrapper_text = generate_pythonfmu_wrapper_script(
        src.name, model_name=model_name, inlet_bc_type=inlet_bc_type
    )
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("modelDescription.xml", xml_text)
        zf.writestr(f"resources/{src.name}", src.read_bytes())
        zf.writestr(f"resources/{model_name}.py", wrapper_text)
    return out


class FmpySlaveWrapper:
    """*Lazy* wrapper over `fmpy` for running external FMUs."""

    def __init__(self, fmu_path: str | Path) -> None:
        self.fmu_path = Path(fmu_path)
        self._fmu: Any = None

    def _require_fmpy(self) -> Any:
        try:
            import fmpy
        except ImportError as exc:
            raise CouplingDependencyError(
                "Library `fmpy` is not installed. Install via `pip install -e \".[coupling]\"`."
            ) from exc
        return fmpy

    def simulate(
        self,
        *,
        start_time: float = 0.0,
        stop_time: float = 1.0,
        step_size: float = 0.1,
    ) -> Any:
        fmpy = self._require_fmpy()
        return fmpy.simulate_fmu(
            str(self.fmu_path),
            start_time=start_time,
            stop_time=stop_time,
            output_interval=step_size,
        )


@dataclass
class SimplePrimaryLoopModel:
    """Simplified PWR primary loop model (pump + SG + cold-leg lag)."""

    mass_flow_nom: float
    h_cold_leg_nom: float
    pressure_out_nom: float
    tau_loop_s: float = 4.0
    pump_coastdown_tau_s: float | None = None
    sg_heat_removal_w: float | None = None
    _h_cold_leg: float = field(init=False)

    def __post_init__(self) -> None:
        self._h_cold_leg = float(self.h_cold_leg_nom)

    def step(
        self,
        t_s: float,
        dt_s: float,
        core_outputs: dict[str, float],
    ) -> dict[str, float]:
        """Compute inputs `(mass_flow_total, h_inlet, pressure_out, power_factor)`."""
        m_dot = self.mass_flow_nom
        if self.pump_coastdown_tau_s is not None and self.pump_coastdown_tau_s > 0.0:
            m_dot = max(0.35 * self.mass_flow_nom, self.mass_flow_nom / (1.0 + t_s / self.pump_coastdown_tau_s))

        h_out = float(core_outputs.get("h_out_mixed", self.h_cold_leg_nom))
        q_sg = (
            float(self.sg_heat_removal_w)
            if self.sg_heat_removal_w is not None
            else float(core_outputs.get("total_power_w", 0.0))
        )
        h_target = max(0.5 * self.h_cold_leg_nom, h_out - q_sg / max(m_dot, 1.0e-6))
        alpha = min(1.0, dt_s / max(self.tau_loop_s, 1.0e-6))
        self._h_cold_leg = (1.0 - alpha) * self._h_cold_leg + alpha * h_target
        return {
            "mass_flow_total": float(m_dot),
            "h_inlet": float(self._h_cold_leg),
            "pressure_out": float(self.pressure_out_nom),
        }


@dataclass(frozen=True)
class FMICoSimResult:
    """Consolidated time series produced by `FMICoSimMaster`."""

    times_s: list[float]
    records: list[dict[str, float]]
    max_mass_err: float
    max_energy_err: float
    converged_all: bool
    implicit_rollbacks: int


class FMICoSimMaster:
    """FMI 2.0 Co-Simulation master (explicit or implicit with rollback via `FMUstate`)."""

    def __init__(
        self,
        slave: PySubchannelFMUSlave,
        loop_model: SimplePrimaryLoopModel,
        *,
        implicit: bool = False,
        max_iter: int = 8,
        tol_h_rel: float = 1.0e-5,
    ) -> None:
        self.slave = slave
        self.loop_model = loop_model
        self.implicit = bool(implicit)
        self.max_iter = max(int(max_iter), 1)
        self.tol_h_rel = float(tol_h_rel)

    def _adapt_loop_inputs(self, loop_in: dict[str, float]) -> dict[str, float]:
        if (
            self.slave.inlet_bc_type == "temperature"
            and "h_inlet" in loop_in
            and "t_inlet" not in loop_in
        ):
            fl = self.slave.session.fluid
            p_out = float(loop_in.get("pressure_out", self.loop_model.pressure_out_nom))
            h_in = float(loop_in["h_inlet"])
            t_in = float(
                interp_bilinear(fl.temp, p_out, h_in, fl.p_min, fl.dp, fl.h_min, fl.dh)
            )
            adapted = dict(loop_in)
            adapted["t_inlet"] = t_in
            return adapted
        return loop_in

    def run(
        self,
        *,
        t_start: float = 0.0,
        t_end: float = 2.0,
        dt: float = 0.25,
    ) -> FMICoSimResult:
        self.slave.setup_experiment(start_time=t_start, stop_time=t_end)
        self.slave.enter_initialization_mode()
        self.slave.set_inputs(
            self._adapt_loop_inputs(
                {
                    "mass_flow_total": self.loop_model.mass_flow_nom,
                    "h_inlet": self.loop_model.h_cold_leg_nom,
                    "pressure_out": self.loop_model.pressure_out_nom,
                }
            )
        )
        self.slave.exit_initialization_mode()

        times: list[float] = [float(t_start)]
        out0 = self.slave.get_outputs()
        records: list[dict[str, float]] = [dict(out0)]
        max_m_err = float(out0.get("mass_balance_error", 0.0))
        max_e_err = float(out0.get("energy_balance_error", 0.0))
        rollbacks = 0
        converged_all = True

        t = float(t_start)
        while t < t_end - 1.0e-12:
            step = min(float(dt), t_end - t)
            if not self.implicit:
                loop_in = self.loop_model.step(t + step, step, self.slave.get_outputs())
                self.slave.set_inputs(self._adapt_loop_inputs(loop_in))
                ok = self.slave.do_step(t, step)
                if not ok:
                    converged_all = False
                    break
            else:
                saved_state = self.slave.get_fmu_state()
                saved_h_cold = self.loop_model._h_cold_leg
                h_prev = float(self.slave.get_outputs()["h_out_mixed"])
                step_ok = False
                for it in range(1, self.max_iter + 1):
                    if it > 1:
                        self.slave.set_fmu_state(saved_state)
                        self.loop_model._h_cold_leg = saved_h_cold
                        rollbacks += 1
                    loop_in = self.loop_model.step(t + step, step, self.slave.get_outputs())
                    self.slave.set_inputs(self._adapt_loop_inputs(loop_in))
                    ok = self.slave.do_step(t, step)
                    if not ok:
                        break
                    h_cur = float(self.slave.get_outputs()["h_out_mixed"])
                    rel = abs(h_cur - h_prev) / max(abs(h_cur), 1.0)
                    h_prev = h_cur
                    if rel <= self.tol_h_rel or it == self.max_iter:
                        step_ok = True
                        break
                if not step_ok:
                    converged_all = False
                    break

            t += step
            out_t = self.slave.get_outputs()
            times.append(t)
            records.append(dict(out_t))
            max_m_err = max(max_m_err, float(out_t.get("mass_balance_error", 0.0)))
            max_e_err = max(max_e_err, float(out_t.get("energy_balance_error", 0.0)))

        self.slave.terminate()
        return FMICoSimResult(
            times_s=times,
            records=records,
            max_mass_err=max_m_err,
            max_energy_err=max_e_err,
            converged_all=converged_all,
            implicit_rollbacks=rollbacks,
        )
