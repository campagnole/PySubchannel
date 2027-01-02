from __future__ import annotations

import json
import math
import os
import threading
import time
import uuid
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysubchannel.backends.base import SimulationCancelledError, SolverBackend, SolverConfig
from pysubchannel.backends.numba_cpu import NumbaCPUBackend
from pysubchannel.backends.parallel import (
    ParallelCommunicator,
    SerialCommunicator,
    local_thread_context,
)
from pysubchannel.backends.partition import partition_rods_balanced
from pysubchannel.core.builders import (
    PWRAssembly,
    build_guide_tube_mask,
    map_rod_power_to_subchannels,
)
from pysubchannel.core.core_map import CoreModel
from pysubchannel.core.fuel import (
    FuelRodSpec,
    FuelRodState,
    aggregate_bundle_rods_to_state,
    aggregate_core_rods_to_state,
    compute_rod_coolant_bulk_and_htc,
    compute_rod_stored_energy_j,
    solve_bundle_fuel_rods,
    solve_bundle_fuel_rods_transient,
    solve_core_fuel_rods,
    solve_core_fuel_rods_transient,
)
from pysubchannel.core.geometry import SubchannelGeometry
from pysubchannel.core.kinetics import (
    KineticsSpec,
    KineticsState,
    advance_kinetics,
    initialize_kinetics_state,
)
from pysubchannel.core.state import FluidTable2D, SubchannelState

_CHECKPOINT_FORMAT_VERSION = 1

_STATE_ARRAY_FIELDS: tuple[str, ...] = (
    "pressure",
    "enthalpy",
    "mass_flow",
    "density",
    "temperature",
    "quality_eq",
    "quality_flow",
    "void_fraction",
    "cross_flow",
    "linear_power",
    "t_clad_outer",
    "t_fuel_avg",
    "chf",
    "dnbr",
    "f_chf_grid",
    "f_delta_h",
    "f_q",
    "f_radial",
    "axial_velocity",
    "pressure_drop_total",
    "pressure_drop_local",
    "pressure_drop_friction",
    "loss_coeff_local",
    "loss_coeff_cum",
    "k_grid_eff",
)


_STATE_NODE_FIELDS: tuple[str, ...] = (
    "pressure",
    "enthalpy",
    "mass_flow",
    "density",
    "temperature",
    "quality_eq",
    "quality_flow",
    "void_fraction",
    "cross_flow",
    "f_delta_h",
    "axial_velocity",
    "pressure_drop_total",
    "pressure_drop_friction",
    "loss_coeff_cum",
)

_STATE_CELL_FIELDS: tuple[str, ...] = (
    "linear_power",
    "t_clad_outer",
    "t_fuel_avg",
    "chf",
    "dnbr",
    "f_chf_grid",
    "f_q",
    "pressure_drop_local",
    "loss_coeff_local",
    "k_grid_eff",
)


def _concat_fuel_rod_states(slices: list[FuelRodState]) -> FuelRodState:
    """Concatenate disjoint per-rank `FuelRodState` rod slices along the rod axis (axis=1)."""
    non_empty = [s for s in slices if s.t_radial.shape[1] > 0]
    if not non_empty:
        return slices[0]
    if len(non_empty) == 1:
        return non_empty[0]

    def _cat1(arrs: list[NDArray[np.float64]]) -> NDArray[np.float64]:
        return np.ascontiguousarray(np.concatenate(arrs, axis=1), dtype=np.float64)

    has_gt = all(s.is_guide_tube is not None for s in non_empty)
    has_wall = all(s.wall_linear_power is not None for s in non_empty)
    has_bu = all(s.burnup_j_kg is not None for s in non_empty)
    return FuelRodState(
        t_radial=_cat1([s.t_radial for s in non_empty]),
        t_fuel_centerline=_cat1([s.t_fuel_centerline for s in non_empty]),
        t_fuel_surface=_cat1([s.t_fuel_surface for s in non_empty]),
        t_fuel_avg=_cat1([s.t_fuel_avg for s in non_empty]),
        t_fuel_doppler=_cat1([s.t_fuel_doppler for s in non_empty]),
        t_clad_inner=_cat1([s.t_clad_inner for s in non_empty]),
        t_clad_outer=_cat1([s.t_clad_outer for s in non_empty]),
        htc=_cat1([s.htc for s in non_empty]),
        linear_power=_cat1([s.linear_power for s in non_empty]),
        is_guide_tube=(
            np.ascontiguousarray(
                np.concatenate([s.is_guide_tube for s in non_empty if s.is_guide_tube is not None], axis=0),
                dtype=np.bool_,
            )
            if has_gt
            else None
        ),
        wall_linear_power=(
            _cat1([s.wall_linear_power for s in non_empty if s.wall_linear_power is not None])
            if has_wall
            else None
        ),
        burnup_j_kg=(
            _cat1([s.burnup_j_kg for s in non_empty if s.burnup_j_kg is not None])
            if has_bu
            else None
        ),
    )


def _norm_axial_coords(z_nodes: NDArray[np.float64] | None, n_z: int) -> NDArray[np.float64]:
    if z_nodes is not None and z_nodes.ndim == 1 and z_nodes.shape[0] == n_z + 1:
        z0 = float(z_nodes[0])
        span = float(z_nodes[-1] - z0)
        if span > 1.0e-12 and np.all(np.isfinite(z_nodes)):
            return np.ascontiguousarray((z_nodes - z0) / span, dtype=np.float64)
    return np.linspace(0.0, 1.0, n_z + 1, dtype=np.float64)


def _interp_axis0(
    arr: NDArray[np.float64],
    xi_src: NDArray[np.float64],
    xi_dst: NDArray[np.float64],
    *,
    preserve_inf: bool = False,
) -> NDArray[np.float64]:
    """Linearly interpolate along axis 0 while preserving trailing dimensions and finiteness."""
    src = np.ascontiguousarray(arr, dtype=np.float64)
    orig_tail = src.shape[1:]
    flat = src.reshape(src.shape[0], -1)
    n_dst = xi_dst.shape[0]
    n_cols = flat.shape[1]
    out = np.empty((n_dst, n_cols), dtype=np.float64)

    for c in range(n_cols):
        col = flat[:, c]
        if preserve_inf and not np.all(np.isfinite(col)):
            fin_mask = np.isfinite(col)
            if not np.any(fin_mask):
                out[:, c] = col[0]
                continue
            out[:, c] = np.interp(xi_dst, xi_src[fin_mask], col[fin_mask])
        else:
            out[:, c] = np.interp(xi_dst, xi_src, col)

    return np.ascontiguousarray(out.reshape((n_dst, *orig_tail)), dtype=np.float64)


def _interp_radial_last_axis(
    arr: NDArray[np.float64],
    target_n_r: int,
) -> NDArray[np.float64]:
    """Linearly remap the radial profile `t_radial(n_z, n_rods, n_r)` while preserving endpoints."""
    src_n_r = int(arr.shape[2])
    if src_n_r == target_n_r:
        return np.ascontiguousarray(arr, dtype=np.float64).copy()
    if src_n_r < 2 or target_n_r < 2:
        raise ValueError(
            f"Invalid radial remapping: src_n_r={src_n_r}, target_n_r={target_n_r}."
        )
    eta_src = np.linspace(0.0, 1.0, src_n_r, dtype=np.float64)
    eta_dst = np.linspace(0.0, 1.0, target_n_r, dtype=np.float64)
    n_z, n_rods, _ = arr.shape
    flat = arr.reshape(n_z * n_rods, src_n_r)
    out = np.empty((n_z * n_rods, target_n_r), dtype=np.float64)
    for idx in range(flat.shape[0]):
        out[idx, :] = np.interp(eta_dst, eta_src, flat[idx, :])
    return np.ascontiguousarray(out.reshape(n_z, n_rods, target_n_r), dtype=np.float64)


@dataclass(frozen=True)
class SessionCheckpoint:
    """Immutable snapshot of the full `SubchannelSession` state for rollback/restart/FMI."""

    n_z: int
    n_ch: int
    n_gap: int
    time: float
    initialized: bool
    state: SubchannelState
    fuel_state: FuelRodState | None
    kinetics_state: KineticsState | None
    q_rod: NDArray[np.float64] | None
    q_ch_gen: NDArray[np.float64]
    q_gamma: NDArray[np.float64]
    q_rod_ref: NDArray[np.float64] | None
    q_ch_ref: NDArray[np.float64] | None
    q_gamma_ref: NDArray[np.float64] | None
    outlet_k_loss: NDArray[np.float64]
    outlet_blocked: NDArray[np.int8]
    rho_ext: float
    fission_power_factor: float
    last_metrics: dict[str, float]
    # Optional 2D axial deformation and external coupling extensions (v0.5.0)
    geom_area_z: NDArray[np.float64] | None = None
    geom_wetted_perim_z: NDArray[np.float64] | None = None
    geom_heated_perim_z: NDArray[np.float64] | None = None
    geom_dh_z: NDArray[np.float64] | None = None
    geom_gap_width_z: NDArray[np.float64] | None = None
    external_fuel_solver: bool = False
    external_q_wall_rod: NDArray[np.float64] | None = None
    external_t_fuel_doppler: NDArray[np.float64] | None = None
    external_t_clad_outer: NDArray[np.float64] | None = None
    # Axial nodal elevations (n_z + 1,) [m] for exact remapping between meshes (v0.5.3)
    z_nodes: NDArray[np.float64] | None = None
    fuel_burnup_j_kg: NDArray[np.float64] | None = None

    def save_npz(self, path: str | Path, *, compressed: bool = True) -> Path:
        """Serialize the checkpoint to `.npz` (`allow_pickle=False`) with atomic write."""
        target = Path(path)
        if target.suffix.lower() != ".npz":
            target = target.with_suffix(".npz")
        target.parent.mkdir(parents=True, exist_ok=True)

        meta = {
            "format_version": _CHECKPOINT_FORMAT_VERSION,
            "n_z": int(self.n_z),
            "n_ch": int(self.n_ch),
            "n_gap": int(self.n_gap),
            "time": float(self.time),
            "initialized": bool(self.initialized),
            "rho_ext": float(self.rho_ext),
            "fission_power_factor": float(self.fission_power_factor),
            "has_fuel": self.fuel_state is not None,
            "has_kinetics": self.kinetics_state is not None,
            "external_fuel_solver": bool(self.external_fuel_solver),
            "last_metrics": {k: float(v) for k, v in self.last_metrics.items() if np.isfinite(v)},
        }
        payload: dict[str, np.ndarray] = {
            "meta_json": np.array(json.dumps(meta), dtype="U"),
            "q_ch_gen": np.ascontiguousarray(self.q_ch_gen, dtype=np.float64),
            "q_gamma": np.ascontiguousarray(self.q_gamma, dtype=np.float64),
            "outlet_k_loss": np.ascontiguousarray(self.outlet_k_loss, dtype=np.float64),
            "outlet_blocked": np.ascontiguousarray(self.outlet_blocked, dtype=np.int8),
        }
        for name in _STATE_ARRAY_FIELDS:
            payload[f"state_{name}"] = np.ascontiguousarray(getattr(self.state, name), dtype=np.float64)

        for opt_name, arr in (
            ("q_rod", self.q_rod),
            ("q_rod_ref", self.q_rod_ref),
            ("q_ch_ref", self.q_ch_ref),
            ("q_gamma_ref", self.q_gamma_ref),
            ("geom_area_z", self.geom_area_z),
            ("geom_wetted_perim_z", self.geom_wetted_perim_z),
            ("geom_heated_perim_z", self.geom_heated_perim_z),
            ("geom_dh_z", self.geom_dh_z),
            ("geom_gap_width_z", self.geom_gap_width_z),
            ("external_q_wall_rod", self.external_q_wall_rod),
            ("external_t_fuel_doppler", self.external_t_fuel_doppler),
            ("external_t_clad_outer", self.external_t_clad_outer),
            ("geom_z_nodes", self.z_nodes),
            ("fuel_burnup_j_kg", self.fuel_burnup_j_kg),
        ):
            if arr is not None:
                payload[opt_name] = np.ascontiguousarray(arr, dtype=np.float64)

        if self.fuel_state is not None:
            fs = self.fuel_state
            for fname in (
                "t_radial",
                "t_fuel_centerline",
                "t_fuel_surface",
                "t_fuel_avg",
                "t_fuel_doppler",
                "t_clad_inner",
                "t_clad_outer",
                "htc",
                "linear_power",
            ):
                payload[f"fuel_{fname}"] = np.ascontiguousarray(getattr(fs, fname), dtype=np.float64)
            if fs.is_guide_tube is not None:
                payload["fuel_is_guide_tube"] = np.ascontiguousarray(fs.is_guide_tube, dtype=np.bool_)
            if fs.wall_linear_power is not None:
                payload["fuel_wall_linear_power"] = np.ascontiguousarray(
                    fs.wall_linear_power, dtype=np.float64
                )
            if fs.burnup_j_kg is not None:
                payload["fuel_state_burnup_j_kg"] = np.ascontiguousarray(
                    fs.burnup_j_kg, dtype=np.float64
                )

        if self.kinetics_state is not None:
            ks = self.kinetics_state
            kmeta = {
                "n_rel": float(ks.n_rel),
                "a_u239_w": float(ks.a_u239_w),
                "a_np239_w": float(ks.a_np239_w),
                "reactivity_total": float(ks.reactivity_total),
                "reactivity_ext": float(ks.reactivity_ext),
                "power_imm_w": float(ks.power_imm_w),
                "power_decay_w": float(ks.power_decay_w),
                "power_total_w": float(ks.power_total_w),
                "power_total_rel": float(ks.power_total_rel),
                "t_doppler_ref": float(ks.t_doppler_ref),
                "t_mod_ref": float(ks.t_mod_ref),
                "rho_mod_ref": float(ks.rho_mod_ref),
                "p_total_0_w": float(ks.p_total_0_w),
                "p_imm_0_w": float(ks.p_imm_0_w),
                "q_prompt_mev": float(ks.q_prompt_mev),
            }
            payload["kin_meta_json"] = np.array(json.dumps(kmeta), dtype="U")
            payload["kin_precursors"] = np.ascontiguousarray(ks.precursors, dtype=np.float64)
            payload["kin_decay_groups"] = np.ascontiguousarray(
                ks.decay_power_groups, dtype=np.float64
            )

        tmp_path = target.with_name(f".{target.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.npz")
        saver = np.savez_compressed if compressed else np.savez
        with tmp_path.open("wb") as fh:
            saver(fh, **payload)  # type: ignore[arg-type]
        try:
            tmp_path.replace(target)
        except PermissionError:
            if target.exists():
                tmp_path.unlink(missing_ok=True)
            else:
                raise
        return target

    @classmethod
    def load_npz(cls, path: str | Path) -> SessionCheckpoint:
        """Load a `SessionCheckpoint` from an `.npz` file (`allow_pickle=False`)."""
        src = Path(path)
        if not src.exists():
            raise FileNotFoundError(f"Checkpoint not found: {src}")
        with np.load(src, allow_pickle=False) as data:
            if "meta_json" not in data:
                raise ValueError(f"Invalid `.npz` checkpoint (missing meta_json): {src}")
            meta = json.loads(str(data["meta_json"].item()))
            ver = int(meta.get("format_version", -1))
            if ver != _CHECKPOINT_FORMAT_VERSION:
                raise ValueError(
                    f"Unsupported checkpoint version: {ver} (expected {_CHECKPOINT_FORMAT_VERSION})."
                )
            st_kwargs = {
                name: np.ascontiguousarray(data[f"state_{name}"], dtype=np.float64)
                for name in _STATE_ARRAY_FIELDS
            }
            state = SubchannelState(**st_kwargs)

            fuel_state: FuelRodState | None = None
            if bool(meta.get("has_fuel", False)):
                fuel_state = FuelRodState(
                    t_radial=np.ascontiguousarray(data["fuel_t_radial"], dtype=np.float64),
                    t_fuel_centerline=np.ascontiguousarray(
                        data["fuel_t_fuel_centerline"], dtype=np.float64
                    ),
                    t_fuel_surface=np.ascontiguousarray(
                        data["fuel_t_fuel_surface"], dtype=np.float64
                    ),
                    t_fuel_avg=np.ascontiguousarray(data["fuel_t_fuel_avg"], dtype=np.float64),
                    t_fuel_doppler=np.ascontiguousarray(
                        data["fuel_t_fuel_doppler"], dtype=np.float64
                    ),
                    t_clad_inner=np.ascontiguousarray(data["fuel_t_clad_inner"], dtype=np.float64),
                    t_clad_outer=np.ascontiguousarray(data["fuel_t_clad_outer"], dtype=np.float64),
                    htc=np.ascontiguousarray(data["fuel_htc"], dtype=np.float64),
                    linear_power=np.ascontiguousarray(data["fuel_linear_power"], dtype=np.float64),
                    is_guide_tube=(
                        np.ascontiguousarray(data["fuel_is_guide_tube"], dtype=np.bool_)
                        if "fuel_is_guide_tube" in data
                        else None
                    ),
                    wall_linear_power=(
                        np.ascontiguousarray(data["fuel_wall_linear_power"], dtype=np.float64)
                        if "fuel_wall_linear_power" in data
                        else None
                    ),
                    burnup_j_kg=(
                        np.ascontiguousarray(data["fuel_state_burnup_j_kg"], dtype=np.float64)
                        if "fuel_state_burnup_j_kg" in data
                        else None
                    ),
                )

            kinetics_state: KineticsState | None = None
            if bool(meta.get("has_kinetics", False)) and "kin_meta_json" in data:
                km = json.loads(str(data["kin_meta_json"].item()))
                kinetics_state = KineticsState(
                    n_rel=float(km["n_rel"]),
                    precursors=np.ascontiguousarray(data["kin_precursors"], dtype=np.float64),
                    decay_power_groups=np.ascontiguousarray(
                        data["kin_decay_groups"], dtype=np.float64
                    ),
                    a_u239_w=float(km["a_u239_w"]),
                    a_np239_w=float(km["a_np239_w"]),
                    reactivity_total=float(km["reactivity_total"]),
                    reactivity_ext=float(km["reactivity_ext"]),
                    power_imm_w=float(km["power_imm_w"]),
                    power_decay_w=float(km["power_decay_w"]),
                    power_total_w=float(km["power_total_w"]),
                    power_total_rel=float(km["power_total_rel"]),
                    t_doppler_ref=float(km["t_doppler_ref"]),
                    t_mod_ref=float(km["t_mod_ref"]),
                    rho_mod_ref=float(km["rho_mod_ref"]),
                    p_total_0_w=float(km["p_total_0_w"]),
                    p_imm_0_w=float(km["p_imm_0_w"]),
                    q_prompt_mev=float(km["q_prompt_mev"]),
                )

            def _opt_f64(key: str) -> NDArray[np.float64] | None:
                return (
                    np.ascontiguousarray(data[key], dtype=np.float64) if key in data else None
                )

            return cls(
                n_z=int(meta["n_z"]),
                n_ch=int(meta["n_ch"]),
                n_gap=int(meta["n_gap"]),
                time=float(meta["time"]),
                initialized=bool(meta["initialized"]),
                state=state,
                fuel_state=fuel_state,
                kinetics_state=kinetics_state,
                q_rod=_opt_f64("q_rod"),
                q_ch_gen=np.ascontiguousarray(data["q_ch_gen"], dtype=np.float64),
                q_gamma=np.ascontiguousarray(data["q_gamma"], dtype=np.float64),
                q_rod_ref=_opt_f64("q_rod_ref"),
                q_ch_ref=_opt_f64("q_ch_ref"),
                q_gamma_ref=_opt_f64("q_gamma_ref"),
                outlet_k_loss=np.ascontiguousarray(data["outlet_k_loss"], dtype=np.float64),
                outlet_blocked=np.ascontiguousarray(data["outlet_blocked"], dtype=np.int8),
                rho_ext=float(meta.get("rho_ext", 0.0)),
                fission_power_factor=float(meta.get("fission_power_factor", 1.0)),
                last_metrics={k: float(v) for k, v in meta.get("last_metrics", {}).items()},
                geom_area_z=_opt_f64("geom_area_z"),
                geom_wetted_perim_z=_opt_f64("geom_wetted_perim_z"),
                geom_heated_perim_z=_opt_f64("geom_heated_perim_z"),
                geom_dh_z=_opt_f64("geom_dh_z"),
                geom_gap_width_z=_opt_f64("geom_gap_width_z"),
                external_fuel_solver=bool(meta.get("external_fuel_solver", False)),
                external_q_wall_rod=_opt_f64("external_q_wall_rod"),
                external_t_fuel_doppler=_opt_f64("external_t_fuel_doppler"),
                external_t_clad_outer=_opt_f64("external_t_clad_outer"),
                z_nodes=_opt_f64("geom_z_nodes"),
                fuel_burnup_j_kg=_opt_f64("fuel_burnup_j_kg"),
            )


def remap_checkpoint_axial(
    checkpoint: SessionCheckpoint,
    target_geom: SubchannelGeometry,
    *,
    target_fuel_spec: FuelRodSpec | None = None,
) -> SessionCheckpoint:
    """Axially remap a `SessionCheckpoint` onto `target_geom` in normalized coordinate ξ ∈ [0, 1].

    Requires identical transverse topology `(n_ch, n_gap)`. If `n_z` and `ξ` match
    within `1e-12`, returns an exact copy with no interpolation error.
    """
    if (checkpoint.n_ch, checkpoint.n_gap) != (target_geom.n_ch, target_geom.n_gap):
        raise ValueError(
            f"Incompatible transverse topology for initial condition/checkpoint: "
            f"source has (n_ch={checkpoint.n_ch}, n_gap={checkpoint.n_gap}), "
            f"target requires (n_ch={target_geom.n_ch}, n_gap={target_geom.n_gap})."
        )

    xi_src_node = _norm_axial_coords(checkpoint.z_nodes, checkpoint.n_z)
    xi_dst_node = _norm_axial_coords(target_geom.z_nodes, target_geom.n_z)
    exact_match = (
        checkpoint.n_z == target_geom.n_z
        and bool(np.allclose(xi_src_node, xi_dst_node, atol=1.0e-12, rtol=0.0))
    )

    if exact_match:
        new_fuel = checkpoint.fuel_state.copy() if checkpoint.fuel_state is not None else None
        if new_fuel is not None and target_fuel_spec is not None:
            expected_n_r = (
                (target_fuel_spec.n_insulator_rings + target_fuel_spec.n_clad_rings)
                if target_fuel_spec.rod_type == "heater_tube"
                else (target_fuel_spec.n_fuel_rings + target_fuel_spec.n_clad_rings)
            )
            if new_fuel.t_radial.shape[2] != expected_n_r:
                new_fuel = replace(
                    new_fuel,
                    t_radial=_interp_radial_last_axis(new_fuel.t_radial, expected_n_r),
                )
        return replace(
            checkpoint,
            state=checkpoint.state.copy(),
            fuel_state=new_fuel,
            kinetics_state=(
                checkpoint.kinetics_state.copy() if checkpoint.kinetics_state is not None else None
            ),
            q_rod=checkpoint.q_rod.copy() if checkpoint.q_rod is not None else None,
            q_ch_gen=checkpoint.q_ch_gen.copy(),
            q_gamma=checkpoint.q_gamma.copy(),
            q_rod_ref=checkpoint.q_rod_ref.copy() if checkpoint.q_rod_ref is not None else None,
            q_ch_ref=checkpoint.q_ch_ref.copy() if checkpoint.q_ch_ref is not None else None,
            q_gamma_ref=checkpoint.q_gamma_ref.copy() if checkpoint.q_gamma_ref is not None else None,
            outlet_k_loss=checkpoint.outlet_k_loss.copy(),
            outlet_blocked=checkpoint.outlet_blocked.copy(),
            last_metrics=dict(checkpoint.last_metrics),
            geom_area_z=(
                checkpoint.geom_area_z.copy() if checkpoint.geom_area_z is not None else None
            ),
            geom_wetted_perim_z=(
                checkpoint.geom_wetted_perim_z.copy()
                if checkpoint.geom_wetted_perim_z is not None
                else None
            ),
            geom_heated_perim_z=(
                checkpoint.geom_heated_perim_z.copy()
                if checkpoint.geom_heated_perim_z is not None
                else None
            ),
            geom_dh_z=checkpoint.geom_dh_z.copy() if checkpoint.geom_dh_z is not None else None,
            geom_gap_width_z=(
                checkpoint.geom_gap_width_z.copy()
                if checkpoint.geom_gap_width_z is not None
                else None
            ),
            external_q_wall_rod=(
                checkpoint.external_q_wall_rod.copy()
                if checkpoint.external_q_wall_rod is not None
                else None
            ),
            external_t_fuel_doppler=(
                checkpoint.external_t_fuel_doppler.copy()
                if checkpoint.external_t_fuel_doppler is not None
                else None
            ),
            external_t_clad_outer=(
                checkpoint.external_t_clad_outer.copy()
                if checkpoint.external_t_clad_outer is not None
                else None
            ),
            z_nodes=target_geom.z_nodes.copy(),
            fuel_burnup_j_kg=(
                checkpoint.fuel_burnup_j_kg.copy()
                if checkpoint.fuel_burnup_j_kg is not None
                else None
            ),
        )

    xi_src_cell = 0.5 * (xi_src_node[:-1] + xi_src_node[1:])
    xi_dst_cell = 0.5 * (xi_dst_node[:-1] + xi_dst_node[1:])

    st_kwargs: dict[str, NDArray[np.float64]] = {}
    for fname in _STATE_NODE_FIELDS:
        st_kwargs[fname] = _interp_axis0(
            getattr(checkpoint.state, fname), xi_src_node, xi_dst_node
        )
    for fname in _STATE_CELL_FIELDS:
        st_kwargs[fname] = _interp_axis0(
            getattr(checkpoint.state, fname),
            xi_src_cell,
            xi_dst_cell,
            preserve_inf=(fname in ("dnbr", "chf")),
        )
    st_kwargs["f_radial"] = np.ascontiguousarray(checkpoint.state.f_radial, dtype=np.float64).copy()

    # Post-interpolation physical bounds (Section 12.7 of PHYSICS_SPEC.md)
    st_kwargs["void_fraction"] = np.clip(st_kwargs["void_fraction"], 0.0, 1.0)
    st_kwargs["quality_flow"] = np.maximum(st_kwargs["quality_flow"], 0.0)
    st_kwargs["density"] = np.maximum(st_kwargs["density"], 1.0e-3)
    new_state = SubchannelState(**st_kwargs)

    def _opt_cell(arr: NDArray[np.float64] | None) -> NDArray[np.float64] | None:
        if arr is None:
            return None
        return _interp_axis0(arr, xi_src_cell, xi_dst_cell)

    remapped_fuel: FuelRodState | None = None
    if checkpoint.fuel_state is not None:
        fs = checkpoint.fuel_state
        t_rad = _interp_axis0(fs.t_radial, xi_src_cell, xi_dst_cell)
        if target_fuel_spec is not None:
            expected_n_r = (
                (target_fuel_spec.n_insulator_rings + target_fuel_spec.n_clad_rings)
                if target_fuel_spec.rod_type == "heater_tube"
                else (target_fuel_spec.n_fuel_rings + target_fuel_spec.n_clad_rings)
            )
            if t_rad.shape[2] != expected_n_r:
                t_rad = _interp_radial_last_axis(t_rad, expected_n_r)
        remapped_fuel = FuelRodState(
            t_radial=t_rad,
            t_fuel_centerline=_interp_axis0(fs.t_fuel_centerline, xi_src_cell, xi_dst_cell),
            t_fuel_surface=_interp_axis0(fs.t_fuel_surface, xi_src_cell, xi_dst_cell),
            t_fuel_avg=_interp_axis0(fs.t_fuel_avg, xi_src_cell, xi_dst_cell),
            t_fuel_doppler=_interp_axis0(fs.t_fuel_doppler, xi_src_cell, xi_dst_cell),
            t_clad_inner=_interp_axis0(fs.t_clad_inner, xi_src_cell, xi_dst_cell),
            t_clad_outer=_interp_axis0(fs.t_clad_outer, xi_src_cell, xi_dst_cell),
            htc=_interp_axis0(fs.htc, xi_src_cell, xi_dst_cell),
            linear_power=_interp_axis0(fs.linear_power, xi_src_cell, xi_dst_cell),
            is_guide_tube=fs.is_guide_tube.copy() if fs.is_guide_tube is not None else None,
            wall_linear_power=(
                _interp_axis0(fs.wall_linear_power, xi_src_cell, xi_dst_cell)
                if fs.wall_linear_power is not None
                else None
            ),
            burnup_j_kg=(
                _interp_axis0(fs.burnup_j_kg, xi_src_cell, xi_dst_cell)
                if fs.burnup_j_kg is not None
                else None
            ),
        )

    return SessionCheckpoint(
        n_z=int(target_geom.n_z),
        n_ch=int(target_geom.n_ch),
        n_gap=int(target_geom.n_gap),
        time=float(checkpoint.time),
        initialized=bool(checkpoint.initialized),
        state=new_state,
        fuel_state=remapped_fuel,
        kinetics_state=(
            checkpoint.kinetics_state.copy() if checkpoint.kinetics_state is not None else None
        ),
        q_rod=_opt_cell(checkpoint.q_rod),
        q_ch_gen=_interp_axis0(checkpoint.q_ch_gen, xi_src_cell, xi_dst_cell),
        q_gamma=_interp_axis0(checkpoint.q_gamma, xi_src_cell, xi_dst_cell),
        q_rod_ref=_opt_cell(checkpoint.q_rod_ref),
        q_ch_ref=_opt_cell(checkpoint.q_ch_ref),
        q_gamma_ref=_opt_cell(checkpoint.q_gamma_ref),
        outlet_k_loss=checkpoint.outlet_k_loss.copy(),
        outlet_blocked=checkpoint.outlet_blocked.copy(),
        rho_ext=float(checkpoint.rho_ext),
        fission_power_factor=float(checkpoint.fission_power_factor),
        last_metrics=dict(checkpoint.last_metrics),
        geom_area_z=_opt_cell(checkpoint.geom_area_z),
        geom_wetted_perim_z=_opt_cell(checkpoint.geom_wetted_perim_z),
        geom_heated_perim_z=_opt_cell(checkpoint.geom_heated_perim_z),
        geom_dh_z=_opt_cell(checkpoint.geom_dh_z),
        geom_gap_width_z=_opt_cell(checkpoint.geom_gap_width_z),
        external_fuel_solver=bool(checkpoint.external_fuel_solver),
        external_q_wall_rod=_opt_cell(checkpoint.external_q_wall_rod),
        external_t_fuel_doppler=_opt_cell(checkpoint.external_t_fuel_doppler),
        external_t_clad_outer=_opt_cell(checkpoint.external_t_clad_outer),
        z_nodes=target_geom.z_nodes.copy(),
        fuel_burnup_j_kg=_opt_cell(checkpoint.fuel_burnup_j_kg),
    )


class SubchannelSession:
    """Execution session implementing the `CouplableThermalHydraulics` contract.

    Encapsulates SoA geometry, thermal-hydraulic state, fluid property table,
    numerical backend, 1D radial fuel-rod solver (steady-state and transient), and
    optionally 0D point kinetics and ANSI/ANS-5.1 decay heat.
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
        kinetics_spec: KineticsSpec | None = None,
        assembly: PWRAssembly | None = None,
        comm: ParallelCommunicator | None = None,
    ) -> None:
        self.geom = geom
        self._base_geom = geom
        self.fluid = fluid
        self.backend: SolverBackend = backend if backend is not None else NumbaCPUBackend()
        self.config: SolverConfig = config if config is not None else SolverConfig()
        self.comm: ParallelCommunicator = comm if comm is not None else SerialCommunicator()
        self.fuel_spec = fuel_spec
        self.n_rods_side = n_rods_side
        self.core_model = core_model
        self.kinetics_spec = kinetics_spec
        self.assembly = assembly

        if guide_tube_mask is not None:
            if n_rods_side is None:
                raise ValueError("guide_tube_mask requires n_rods_side to be provided.")
            self.guide_tube_mask: NDArray[np.bool_] | None = build_guide_tube_mask(
                n_rods_side, guide_tube_mask=guide_tube_mask
            )
        else:
            self.guide_tube_mask = None

        self.state = SubchannelState.allocate(geom.n_z, geom.n_ch, geom.n_gap)
        self.fuel_state: FuelRodState | None = None
        self.kinetics_state: KineticsState | None = None
        self.time: float = 0.0
        self.last_metrics: dict[str, float] = {}
        self.last_failure_reason: str = ""
        self.cumulative_iterative_solve_time_s: float = 0.0
        self.cumulative_fuel_solve_time_s: float = 0.0
        self.cumulative_solve_time_s: float = 0.0
        self._initialized: bool = False
        self._q_rod: NDArray[np.float64] | None = None
        self._q_ch_gen: NDArray[np.float64] = np.zeros((geom.n_z, geom.n_ch), dtype=np.float64)
        self._q_gamma: NDArray[np.float64] = np.zeros((geom.n_z, geom.n_ch), dtype=np.float64)
        self._q_rod_ref: NDArray[np.float64] | None = None
        self._q_ch_ref: NDArray[np.float64] | None = None
        self._q_gamma_ref: NDArray[np.float64] | None = None
        self._rho_ext: float = 0.0
        self._fission_power_factor: float = 1.0
        self._external_fuel_solver: bool = False
        self._external_q_wall_rod: NDArray[np.float64] | None = None
        self._external_t_fuel_doppler: NDArray[np.float64] | None = None
        self._external_t_clad_outer: NDArray[np.float64] | None = None
        self._fuel_burnup_j_kg: NDArray[np.float64] | None = None

    def reset_timing_stats(self) -> None:
        """Reset cumulative solver and fuel conduction timing counters on this session."""
        self.cumulative_iterative_solve_time_s = 0.0
        self.cumulative_fuel_solve_time_s = 0.0
        self.cumulative_solve_time_s = 0.0

    def set_fuel_burnup(
        self,
        burnup_j_kg: float | NDArray[np.float64] | None,
    ) -> None:
        """Set local fuel burnup in SI [J/kgHM] for burnup-degraded conductivity k(T, B)."""
        if burnup_j_kg is None:
            self._fuel_burnup_j_kg = None
            return
        n_z = self.geom.n_z
        if self.core_model is not None:
            n_rods_tot = int(self.core_model.rod_topology.n_rods)
        elif self.n_rods_side is not None:
            n_rods_tot = int(self.n_rods_side) * int(self.n_rods_side)
        else:
            raise ValueError("set_fuel_burnup requires a bundle or core session with fuel rods.")

        arr = np.asarray(burnup_j_kg, dtype=np.float64)
        if arr.ndim == 0 or arr.size == 1:
            val = float(arr.ravel()[0])
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"burnup_j_kg must be finite and >= 0, got {val}.")
            self._fuel_burnup_j_kg = np.full((n_z, n_rods_tot), val, dtype=np.float64)
            return
        if arr.size != n_z * n_rods_tot:
            raise ValueError(
                f"burnup_j_kg shape {arr.shape} incompatible with (n_z={n_z}, n_rods_tot={n_rods_tot})."
            )
        out = np.ascontiguousarray(arr.reshape((n_z, n_rods_tot)), dtype=np.float64)
        if not np.all(np.isfinite(out)) or np.any(out < 0.0):
            raise ValueError("burnup_j_kg must contain only finite non-negative values.")
        self._fuel_burnup_j_kg = out

    @classmethod
    def from_assembly(
        cls,
        assembly: PWRAssembly,
        fluid: FluidTable2D,
        *,
        backend: SolverBackend | None = None,
        config: SolverConfig | None = None,
        fuel_spec: FuelRodSpec | None = None,
        kinetics_spec: KineticsSpec | None = None,
        comm: ParallelCommunicator | None = None,
    ) -> SubchannelSession:
        """Build a session from a high-level `PWRAssembly`."""
        geom = assembly.build_geometry()
        return cls(
            geom=geom,
            fluid=fluid,
            backend=backend,
            config=config,
            fuel_spec=fuel_spec,
            n_rods_side=assembly.n_rods,
            guide_tube_mask=assembly.guide_tube_mask(),
            kinetics_spec=kinetics_spec,
            assembly=assembly,
            comm=comm,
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
        kinetics_spec: KineticsSpec | None = None,
        comm: ParallelCommunicator | None = None,
    ) -> SubchannelSession:
        """Build a session from a multi-scale `CoreModel` (Wave 3)."""
        return cls(
            geom=core_model.geometry,
            fluid=fluid,
            backend=backend,
            config=config,
            fuel_spec=fuel_spec,
            core_model=core_model,
            kinetics_spec=kinetics_spec,
            comm=comm,
        )

    def reset_state(self) -> None:
        """Reset session SoA fields to a cold start."""
        self.state = SubchannelState.allocate(self.geom.n_z, self.geom.n_ch, self.geom.n_gap)
        self.fuel_state = None
        self.kinetics_state = None
        self.time = 0.0
        self.last_metrics = {}
        self.last_failure_reason = ""
        self._initialized = False
        self._q_rod = None
        self._q_ch_gen = np.zeros((self.geom.n_z, self.geom.n_ch), dtype=np.float64)
        self._q_gamma = np.zeros((self.geom.n_z, self.geom.n_ch), dtype=np.float64)
        self._q_rod_ref = None
        self._q_ch_ref = None
        self._q_gamma_ref = None
        self._rho_ext = 0.0
        self._fission_power_factor = 1.0
        self._external_fuel_solver = False
        self._external_q_wall_rod = None
        self._external_t_fuel_doppler = None
        self._external_t_clad_outer = None
        self.geom = self._base_geom

    def save_checkpoint(self) -> SessionCheckpoint:
        """Capture an immutable in-memory `SessionCheckpoint` for rollback/restart/FMI."""
        has_def = self.geom.has_axial_deformation
        return SessionCheckpoint(
            n_z=self.geom.n_z,
            n_ch=self.geom.n_ch,
            n_gap=self.geom.n_gap,
            time=float(self.time),
            initialized=bool(self._initialized),
            state=self.state.copy(),
            fuel_state=self.fuel_state.copy() if self.fuel_state is not None else None,
            kinetics_state=self.kinetics_state.copy() if self.kinetics_state is not None else None,
            q_rod=self._q_rod.copy() if self._q_rod is not None else None,
            q_ch_gen=self._q_ch_gen.copy(),
            q_gamma=self._q_gamma.copy(),
            q_rod_ref=self._q_rod_ref.copy() if self._q_rod_ref is not None else None,
            q_ch_ref=self._q_ch_ref.copy() if self._q_ch_ref is not None else None,
            q_gamma_ref=self._q_gamma_ref.copy() if self._q_gamma_ref is not None else None,
            outlet_k_loss=self.geom.outlet_k_loss.copy(),
            outlet_blocked=self.geom.outlet_blocked.copy(),
            rho_ext=float(self._rho_ext),
            fission_power_factor=float(self._fission_power_factor),
            last_metrics=dict(self.last_metrics),
            geom_area_z=self.geom.area_z.copy() if has_def and self.geom.area_z.size else None,
            geom_wetted_perim_z=(
                self.geom.wetted_perim_z.copy() if has_def and self.geom.wetted_perim_z.size else None
            ),
            geom_heated_perim_z=(
                self.geom.heated_perim_z.copy() if has_def and self.geom.heated_perim_z.size else None
            ),
            geom_dh_z=self.geom.dh_z.copy() if has_def and self.geom.dh_z.size else None,
            geom_gap_width_z=(
                self.geom.gap_width_z.copy() if has_def and self.geom.gap_width_z.size else None
            ),
            external_fuel_solver=bool(self._external_fuel_solver),
            external_q_wall_rod=(
                self._external_q_wall_rod.copy() if self._external_q_wall_rod is not None else None
            ),
            external_t_fuel_doppler=(
                self._external_t_fuel_doppler.copy()
                if self._external_t_fuel_doppler is not None
                else None
            ),
            external_t_clad_outer=(
                self._external_t_clad_outer.copy()
                if self._external_t_clad_outer is not None
                else None
            ),
            z_nodes=self.geom.z_nodes.copy(),
            fuel_burnup_j_kg=(
                self._fuel_burnup_j_kg.copy()
                if self._fuel_burnup_j_kg is not None
                else (
                    self.fuel_state.burnup_j_kg.copy()
                    if (self.fuel_state is not None and self.fuel_state.burnup_j_kg is not None)
                    else None
                )
            ),
        )

    def restore_checkpoint(
        self,
        checkpoint: SessionCheckpoint,
        *,
        allow_axial_interpolation: bool = False,
    ) -> None:
        """Fully restore the session from a compatible `SessionCheckpoint`."""
        if (checkpoint.n_ch, checkpoint.n_gap) != (self.geom.n_ch, self.geom.n_gap):
            raise ValueError(
                f"Checkpoint dimensions {(checkpoint.n_z, checkpoint.n_ch, checkpoint.n_gap)} "
                f"are incompatible with session {(self.geom.n_z, self.geom.n_ch, self.geom.n_gap)}."
            )
        if checkpoint.n_z != self.geom.n_z:
            if not allow_axial_interpolation:
                raise ValueError(
                    f"Checkpoint dimensions {(checkpoint.n_z, checkpoint.n_ch, checkpoint.n_gap)} "
                    f"are incompatible with session {(self.geom.n_z, self.geom.n_ch, self.geom.n_gap)}."
                )
            checkpoint = remap_checkpoint_axial(
                checkpoint, self.geom, target_fuel_spec=self.fuel_spec
            )
        self.state = checkpoint.state.copy()
        self.fuel_state = checkpoint.fuel_state.copy() if checkpoint.fuel_state is not None else None
        self.kinetics_state = (
            checkpoint.kinetics_state.copy() if checkpoint.kinetics_state is not None else None
        )
        self.time = float(checkpoint.time)
        self._initialized = bool(checkpoint.initialized)
        self._q_rod = checkpoint.q_rod.copy() if checkpoint.q_rod is not None else None
        self._q_ch_gen = checkpoint.q_ch_gen.copy()
        self._q_gamma = checkpoint.q_gamma.copy()
        self._q_rod_ref = checkpoint.q_rod_ref.copy() if checkpoint.q_rod_ref is not None else None
        self._q_ch_ref = checkpoint.q_ch_ref.copy() if checkpoint.q_ch_ref is not None else None
        self._q_gamma_ref = (
            checkpoint.q_gamma_ref.copy() if checkpoint.q_gamma_ref is not None else None
        )
        empty2d = np.empty((0, 0), dtype=np.float64)
        self.geom = replace(
            self.geom,
            outlet_k_loss=checkpoint.outlet_k_loss.copy(),
            outlet_blocked=checkpoint.outlet_blocked.copy(),
            area_z=(
                checkpoint.geom_area_z.copy()
                if checkpoint.geom_area_z is not None
                else empty2d.copy()
            ),
            wetted_perim_z=(
                checkpoint.geom_wetted_perim_z.copy()
                if checkpoint.geom_wetted_perim_z is not None
                else empty2d.copy()
            ),
            heated_perim_z=(
                checkpoint.geom_heated_perim_z.copy()
                if checkpoint.geom_heated_perim_z is not None
                else empty2d.copy()
            ),
            dh_z=(
                checkpoint.geom_dh_z.copy()
                if checkpoint.geom_dh_z is not None
                else empty2d.copy()
            ),
            gap_width_z=(
                checkpoint.geom_gap_width_z.copy()
                if checkpoint.geom_gap_width_z is not None
                else empty2d.copy()
            ),
        )
        self._rho_ext = float(checkpoint.rho_ext)
        self._fission_power_factor = float(checkpoint.fission_power_factor)
        self._external_fuel_solver = bool(checkpoint.external_fuel_solver)
        self._external_q_wall_rod = (
            checkpoint.external_q_wall_rod.copy()
            if checkpoint.external_q_wall_rod is not None
            else None
        )
        self._external_t_fuel_doppler = (
            checkpoint.external_t_fuel_doppler.copy()
            if checkpoint.external_t_fuel_doppler is not None
            else None
        )
        self._external_t_clad_outer = (
            checkpoint.external_t_clad_outer.copy()
            if checkpoint.external_t_clad_outer is not None
            else None
        )
        self._fuel_burnup_j_kg = (
            checkpoint.fuel_burnup_j_kg.copy()
            if checkpoint.fuel_burnup_j_kg is not None
            else None
        )
        self.last_metrics = dict(checkpoint.last_metrics)

    def _compute_steady_fuel_state(self) -> FuelRodState | None:
        """Solve 1D steady-state radial conduction on the current session state."""
        if self._external_fuel_solver or self.fuel_spec is None:
            return None
        if self.core_model is not None and self._q_rod is not None:
            topo = self.core_model.rod_topology
            r_fuel_arr, r_ci_arr, r_co_arr, h_gap_arr = self.core_model.resolve_rod_fuel_arrays(
                self.fuel_spec
            )
            mat_bank, rod_f_mid, rod_c_mid = self.core_model.resolve_rod_material_arrays(
                self.fuel_spec
            )
            return solve_core_fuel_rods(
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
                two_phase=self.config.two_phase,
                burnup_j_kg=self._fuel_burnup_j_kg,
                heat_transfer_model=self.config.heat_transfer_model,
                boiling_htc_model=self.config.boiling_htc_model,
            )
        if self.n_rods_side is not None and self._q_rod is not None:
            return solve_bundle_fuel_rods(
                self.geom,
                self.state,
                self.fluid,
                self.fuel_spec,
                self._q_rod,
                n_rods_side=self.n_rods_side,
                guide_tube_mask=self.guide_tube_mask,
                two_phase=self.config.two_phase,
                burnup_j_kg=self._fuel_burnup_j_kg,
                heat_transfer_model=self.config.heat_transfer_model,
                boiling_htc_model=self.config.boiling_htc_model,
            )
        return None

    def apply_initial_condition(
        self,
        checkpoint: SessionCheckpoint,
        *,
        allow_axial_interpolation: bool = True,
        reset_time: bool = False,
        for_transient: bool = False,
    ) -> dict[str, Any]:
        """Apply a `SessionCheckpoint` as a steady-state (*warm-start*) or transient initial condition.

        If `n_z` or `z_nodes` differ and `allow_axial_interpolation=True`, interpolates axially
        in normalized coordinate `ξ ∈ [0, 1]`. In transient mode, automatically initializes
        equilibrium `fuel_state` and/or `kinetics_state` when absent from the source checkpoint.
        """
        src_n_z = int(checkpoint.n_z)
        src_n_ch = int(checkpoint.n_ch)
        src_n_gap = int(checkpoint.n_gap)
        if (src_n_ch, src_n_gap) != (self.geom.n_ch, self.geom.n_gap):
            raise ValueError(
                f"Incompatible transverse topology for initial condition: "
                f"source=(n_ch={src_n_ch}, n_gap={src_n_gap}), "
                f"target=(n_ch={self.geom.n_ch}, n_gap={self.geom.n_gap})."
            )

        xi_src = _norm_axial_coords(checkpoint.z_nodes, src_n_z)
        xi_dst = _norm_axial_coords(self.geom.z_nodes, self.geom.n_z)
        needs_interp = not (
            src_n_z == self.geom.n_z and bool(np.allclose(xi_src, xi_dst, atol=1.0e-12, rtol=0.0))
        )
        if needs_interp and not allow_axial_interpolation:
            raise ValueError(
                f"Checkpoint axial mesh (n_z={src_n_z}) differs from session (n_z={self.geom.n_z}) "
                "and `allow_axial_interpolation` is disabled."
            )

        # Validate rod count if FuelRodState is present
        if checkpoint.fuel_state is not None:
            src_n_rods = int(checkpoint.fuel_state.t_radial.shape[1])
            dst_n_rods: int | None = None
            if self.core_model is not None:
                dst_n_rods = int(self.core_model.rod_topology.n_rods)
            elif self.n_rods_side is not None:
                dst_n_rods = int(self.n_rods_side * self.n_rods_side)
            if dst_n_rods is not None and src_n_rods != dst_n_rods:
                raise ValueError(
                    f"Number of rods in checkpoint ({src_n_rods}) is incompatible with session ({dst_n_rods})."
                )

        cp = remap_checkpoint_axial(checkpoint, self.geom, target_fuel_spec=self.fuel_spec)

        # Preserve boundary conditions and power already configured on the new case
        m_in_cur = self.state.mass_flow[0, :].copy()
        h_in_cur = self.state.enthalpy[0, :].copy()
        p_out_cur = self.state.pressure[-1, :].copy()
        q_ch_cur = self._q_ch_gen.copy()
        q_gamma_cur = self._q_gamma.copy()
        q_rod_cur = self._q_rod.copy() if self._q_rod is not None else None
        has_new_bc = bool(np.sum(m_in_cur) > 0.0 and np.all(p_out_cur > 0.0))

        self.state = cp.state.copy()

        # Restore 2D axial deformation only if the new session does not have its own deformation
        if (
            not self.geom.has_axial_deformation
            and cp.geom_area_z is not None
            and cp.geom_wetted_perim_z is not None
            and cp.geom_heated_perim_z is not None
            and cp.geom_dh_z is not None
            and cp.geom_gap_width_z is not None
        ):
            self.set_axial_geometry_deformation(
                area_z=cp.geom_area_z.copy(),
                wetted_perim_z=cp.geom_wetted_perim_z.copy(),
                heated_perim_z=cp.geom_heated_perim_z.copy(),
                dh_z=cp.geom_dh_z.copy(),
                gap_width_z=cp.geom_gap_width_z.copy(),
            )

        initialized_fuel = False
        initialized_kinetics = False

        if not for_transient:
            # Steady-state warm-start: reapply BCs and power of the new case
            if has_new_bc:
                self.state.mass_flow[0, :] = m_in_cur
                self.state.enthalpy[0, :] = h_in_cur
                self.state.pressure[-1, :] = p_out_cur
            self._q_ch_gen[:, :] = q_ch_cur
            self._q_gamma[:, :] = q_gamma_cur
            self._q_rod = q_rod_cur.copy() if q_rod_cur is not None else None
            self.state.linear_power[:, :] = q_ch_cur
            if self.fuel_spec is not None and cp.fuel_state is not None:
                self.fuel_state = cp.fuel_state.copy()
                initialized_fuel = True
            self.time = 0.0
            self._initialized = False
            return {
                "interpolated_axial": needs_interp,
                "src_n_z": src_n_z,
                "dst_n_z": int(self.geom.n_z),
                "n_ch": src_n_ch,
                "n_gap": src_n_gap,
                "t_initial_s": 0.0,
                "initialized_fuel": initialized_fuel,
                "initialized_kinetics": False,
            }

        # Transient mode (restart / continuation)
        self._q_ch_gen = cp.q_ch_gen.copy()
        self._q_gamma = cp.q_gamma.copy()
        self._q_rod = cp.q_rod.copy() if cp.q_rod is not None else (q_rod_cur.copy() if q_rod_cur is not None else None)
        if float(np.sum(self._q_ch_gen)) <= 0.0 and float(np.sum(q_ch_cur)) > 0.0:
            self._q_ch_gen[:, :] = q_ch_cur
            self._q_gamma[:, :] = q_gamma_cur
            self.state.linear_power[:, :] = q_ch_cur

        self._q_ch_ref = (
            cp.q_ch_ref.copy() if cp.q_ch_ref is not None else self._q_ch_gen.copy()
        )
        self._q_gamma_ref = (
            cp.q_gamma_ref.copy() if cp.q_gamma_ref is not None else self._q_gamma.copy()
        )
        self._q_rod_ref = (
            cp.q_rod_ref.copy()
            if cp.q_rod_ref is not None
            else (self._q_rod.copy() if self._q_rod is not None else None)
        )

        if self.fuel_spec is not None and not self._external_fuel_solver:
            if cp.fuel_state is not None:
                self.fuel_state = cp.fuel_state.copy()
            else:
                self.fuel_state = self._compute_steady_fuel_state()
                initialized_fuel = self.fuel_state is not None
        else:
            self.fuel_state = None

        if self.kinetics_spec is not None and self.kinetics_spec.is_active:
            if cp.kinetics_state is not None and not reset_time:
                self.kinetics_state = cp.kinetics_state.copy()
            else:
                p0_w = float(np.sum(self._q_ch_ref * self.geom.dz[:, None]))
                td_ref, tm_ref, rm_ref = self._compute_feedback_averages()
                self.kinetics_state = initialize_kinetics_state(
                    self.kinetics_spec, p0_w, td_ref, tm_ref, rm_ref
                )
                initialized_kinetics = True
        else:
            self.kinetics_state = None

        self._rho_ext = 0.0 if reset_time else float(cp.rho_ext)
        self._fission_power_factor = 1.0 if reset_time else float(cp.fission_power_factor)
        self.last_metrics = dict(cp.last_metrics)
        self.time = 0.0 if reset_time else float(cp.time)
        self._initialized = True
        return {
            "interpolated_axial": needs_interp,
            "src_n_z": src_n_z,
            "dst_n_z": int(self.geom.n_z),
            "n_ch": src_n_ch,
            "n_gap": src_n_gap,
            "t_initial_s": float(self.time),
            "initialized_fuel": initialized_fuel,
            "initialized_kinetics": initialized_kinetics,
        }

    def set_reactivity_external(self, rho_ext: float) -> None:
        """Set external reactivity `rho_ext` [dk/k] for 0D point kinetics."""
        val = float(rho_ext)
        if not np.isfinite(val):
            raise ValueError(f"rho_ext must be finite, got {rho_ext}.")
        self._rho_ext = val

    def set_fission_power_factor(self, factor: float) -> None:
        """Set multiplicative factor for prompt fission power (when PKE is disabled)."""
        val = float(factor)
        if not np.isfinite(val) or val < 0.0:
            raise ValueError(f"fission_power_factor must be finite and >= 0, got {factor}.")
        self._fission_power_factor = val

    def set_spider_insertion(self, insertion: float | Mapping[tuple[int, int], float]) -> None:
        """Dynamically update RCCA spider insertion at the core upper nozzle."""
        if self.core_model is None:
            raise ValueError("set_spider_insertion requires a session created via `from_core(...)`.")
        self.geom = self.core_model.with_spider_insertion(insertion)

    def set_linear_power(self, q_prime: NDArray[np.float64]) -> None:
        """Set linear power [W/m] per subchannel `(n_z, n_ch)` or per rod `(n_z, n, n)`."""
        arr = np.asarray(q_prime, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("q_prime contains non-finite values (NaN or Inf).")
        if np.any(arr < 0.0):
            raise ValueError("q_prime must be non-negative (>= 0 W/m).")

        if (
            self.core_model is not None
            and arr.ndim == 2
            and arr.shape == (self.geom.n_z, self.core_model.rod_topology.n_rods)
            and arr.shape != (self.geom.n_z, self.geom.n_ch)
        ):
            q_rod_core = np.ascontiguousarray(arr, dtype=np.float64).copy()
            q_rod_core[:, self.core_model.rod_topology.rod_is_guide_tube] = 0.0
            self._q_rod = q_rod_core
            self._q_gamma[:, :] = 0.0
            mapped = self.core_model.map_rod_power_to_subchannels(q_rod_core)
            self._q_ch_gen[:, :] = mapped
            self.state.linear_power[:, :] = mapped
            return

        if arr.ndim == 2 and arr.shape == (self.geom.n_z, self.geom.n_ch):
            arr_c = np.ascontiguousarray(arr, dtype=np.float64)
            self.state.linear_power[:, :] = arr_c
            self._q_ch_gen[:, :] = arr_c
            self._q_gamma[:, :] = 0.0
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
            self._q_gamma[:, :] = 0.0
            mapped = map_rod_power_to_subchannels(
                self.n_rods_side,
                q_rod,
                guide_tube_mask=self.guide_tube_mask,
            )
            self._q_ch_gen[:, :] = mapped
            self.state.linear_power[:, :] = mapped
            return

        expected = f"({self.geom.n_z}, {self.geom.n_ch})"
        if self.core_model is not None:
            expected += f" or ({self.geom.n_z}, {self.core_model.rod_topology.n_rods})"
        elif self.n_rods_side is not None:
            expected += f" or ({self.geom.n_z}, {self.n_rods_side}, {self.n_rods_side})"
        raise ValueError(f"Invalid shape for q_prime: got {arr.shape}, expected {expected}.")

    def set_core_power(
        self,
        q_ch: NDArray[np.float64],
        q_rod_physical: NDArray[np.float64] | None = None,
        *,
        allow_negative_net: bool = False,
    ) -> None:
        """Explicitly set power per subchannel `(n_z, n_ch)` and per rod `(n_z, n_rods)`."""
        arr_ch = np.asarray(q_ch, dtype=np.float64)
        if arr_ch.shape != (self.geom.n_z, self.geom.n_ch):
            raise ValueError(
                f"q_ch must have shape ({self.geom.n_z}, {self.geom.n_ch}), got {arr_ch.shape}."
            )
        if not np.all(np.isfinite(arr_ch)) or (not allow_negative_net and np.any(arr_ch < 0.0)):
            raise ValueError("q_ch must be finite and non-negative.")
        arr_ch_c = np.ascontiguousarray(arr_ch, dtype=np.float64)
        self.state.linear_power[:, :] = arr_ch_c
        self._q_ch_gen[:, :] = arr_ch_c
        if q_rod_physical is not None:
            arr_r = np.asarray(q_rod_physical, dtype=np.float64)
            if not np.all(np.isfinite(arr_r)) or np.any(arr_r < 0.0):
                raise ValueError("q_rod_physical must be finite and non-negative.")
            self._q_rod = np.ascontiguousarray(arr_r, dtype=np.float64).copy()
            if self.core_model is not None:
                mapped = self.core_model.map_rod_power_to_subchannels(self._q_rod)
                self._q_gamma[:, :] = arr_ch_c - mapped
            else:
                self._q_gamma[:, :] = 0.0
        else:
            self._q_rod = None
            self._q_gamma[:, :] = 0.0

    def set_inlet_bc(
        self,
        mass_flow_in: NDArray[np.float64],
        enthalpy_in: NDArray[np.float64],
        pressure_out: float | NDArray[np.float64],
    ) -> None:
        """Set inlet mass flow [kg/s], enthalpy [J/kg], and scalar or vector outlet pressure [Pa]."""
        m_in = np.asarray(mass_flow_in, dtype=np.float64)
        h_in = np.asarray(enthalpy_in, dtype=np.float64)

        if m_in.shape != (self.geom.n_ch,):
            raise ValueError(
                f"mass_flow_in must have shape ({self.geom.n_ch},), got {m_in.shape}."
            )
        if h_in.shape != (self.geom.n_ch,):
            raise ValueError(
                f"enthalpy_in must have shape ({self.geom.n_ch},), got {h_in.shape}."
            )
        p_raw = np.asarray(pressure_out, dtype=np.float64)
        p_arr: NDArray[np.float64]
        if p_raw.ndim == 0:
            p_val = float(p_raw)
            if not np.isfinite(p_val) or p_val <= 0.0:
                raise ValueError(f"pressure_out must be finite and > 0 Pa, got {pressure_out}.")
            p_arr = np.full(self.geom.n_ch, p_val, dtype=np.float64)
        elif p_raw.ndim == 1 and p_raw.shape == (self.geom.n_ch,):
            p_arr = np.ascontiguousarray(p_raw, dtype=np.float64)
            if not np.all(np.isfinite(p_arr)) or np.any(p_arr <= 0.0):
                raise ValueError("Vector pressure_out must be finite and strictly > 0 Pa.")
        else:
            raise ValueError(
                f"pressure_out must be scalar or have shape ({self.geom.n_ch},), got {p_raw.shape}."
            )

        if not (np.all(np.isfinite(m_in)) and np.all(np.isfinite(h_in))):
            raise ValueError("Boundary conditions contain non-finite values.")
        if np.any(m_in < 0.0):
            raise ValueError("mass_flow_in must be non-negative (>= 0 kg/s).")
        if not np.any(self.geom.inlet_blocked != 0) and np.any(m_in <= 0.0):
            raise ValueError("mass_flow_in must be strictly positive (> 0 kg/s).")
        if float(np.sum(m_in)) <= 0.0:
            raise ValueError("Total inlet mass_flow_in must be strictly positive (> 0 kg/s).")

        self.state.mass_flow[0, :] = m_in
        self.state.enthalpy[0, :] = h_in
        self.state.pressure[-1, :] = p_arr
        if p_raw.ndim == 1 and bool(np.all(self.state.pressure[:-1, :] == 0.0)):
            # On a cold start with vector pressure_out, initialize the interior to the mean
            # to avoid an artificial lateral shock on axial planes n = 0..n_z-1.
            self.state.pressure[:-1, :] = float(np.mean(p_arr))

    def get_outlet_boundary(self) -> dict[str, NDArray[np.float64]]:
        """Return outlet (`n = n_z`) and inlet (`n = 0`) boundary fields in SI."""
        return {
            "mass_flow": np.ascontiguousarray(self.state.mass_flow[-1, :], dtype=np.float64).copy(),
            "enthalpy": np.ascontiguousarray(self.state.enthalpy[-1, :], dtype=np.float64).copy(),
            "temperature": np.ascontiguousarray(self.state.temperature[-1, :], dtype=np.float64).copy(),
            "density": np.ascontiguousarray(self.state.density[-1, :], dtype=np.float64).copy(),
            "pressure": np.ascontiguousarray(self.state.pressure[-1, :], dtype=np.float64).copy(),
            "void_fraction": np.ascontiguousarray(
                self.state.void_fraction[-1, :], dtype=np.float64
            ).copy(),
            "pressure_inlet": np.ascontiguousarray(self.state.pressure[0, :], dtype=np.float64).copy(),
            "p_plenum_inlet": np.ascontiguousarray(
                self.state.pressure[0, :] + self.state.pressure_drop_total[0, :], dtype=np.float64
            ).copy(),
        }

    def set_axial_geometry_deformation(
        self,
        area_z: NDArray[np.float64],
        wetted_perim_z: NDArray[np.float64] | None = None,
        heated_perim_z: NDArray[np.float64] | None = None,
        dh_z: NDArray[np.float64] | None = None,
        gap_width_z: NDArray[np.float64] | None = None,
    ) -> None:
        """Apply 2D axial geometric deformation from `_base_geom`, preserving nozzle/spider state."""
        deformed = self._base_geom.with_axial_deformation(
            area_z=area_z,
            wetted_perim_z=wetted_perim_z,
            heated_perim_z=heated_perim_z,
            dh_z=dh_z,
            gap_width_z=gap_width_z,
        )
        self.geom = replace(
            deformed,
            outlet_k_loss=self.geom.outlet_k_loss.copy(),
            outlet_blocked=self.geom.outlet_blocked.copy(),
        )

    def clear_axial_geometry_deformation(self) -> None:
        """Clear 2D axial deformation and restore `_base_geom` (preserving nozzle/spider state)."""
        self.geom = replace(
            self._base_geom,
            outlet_k_loss=self.geom.outlet_k_loss.copy(),
            outlet_blocked=self.geom.outlet_blocked.copy(),
        )

    def _build_rod_csr_topology(
        self,
    ) -> tuple[
        NDArray[np.int32],
        NDArray[np.int32],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.bool_],
        NDArray[np.float64],
    ]:
        """Return `(ptr, idx, weights, power_scale, is_gt, r_base)` for bundle or core."""
        if self.core_model is not None:
            topo = self.core_model.rod_topology
            if topo.rod_diameter is not None:
                r_base = 0.5 * np.ascontiguousarray(topo.rod_diameter, dtype=np.float64)
            else:
                r_nom = (
                    float(self.fuel_spec.r_clad_outer)
                    if self.fuel_spec is not None
                    else 0.5 * float(self.core_model.rod_diameter)
                )
                r_base = np.full(topo.n_rods, r_nom, dtype=np.float64)
            return (
                topo.rod_ch_ptr,
                topo.rod_ch_indices,
                topo.rod_ch_weights,
                topo.rod_power_scale,
                topo.rod_is_guide_tube,
                r_base,
            )
        if self.n_rods_side is not None:
            n_r = int(self.n_rods_side)
            n_side = n_r + 1
            n_rods = n_r * n_r
            ptr = np.arange(0, 4 * n_rods + 1, 4, dtype=np.int32)
            idx = np.empty(4 * n_rods, dtype=np.int32)
            w = np.full(4 * n_rods, 0.25, dtype=np.float64)
            for ry in range(n_r):
                for rx in range(n_r):
                    rid = ry * n_r + rx
                    base = 4 * rid
                    idx[base] = ry * n_side + rx
                    idx[base + 1] = ry * n_side + (rx + 1)
                    idx[base + 2] = (ry + 1) * n_side + rx
                    idx[base + 3] = (ry + 1) * n_side + (rx + 1)
            is_gt = (
                np.ascontiguousarray(self.guide_tube_mask.reshape(n_rods), dtype=np.bool_)
                if self.guide_tube_mask is not None
                else np.zeros(n_rods, dtype=np.bool_)
            )
            if self.assembly is not None:
                r_fuel_nom = 0.5 * float(self.assembly.rod_diameter)
                gt_d = (
                    self.assembly.guide_tube_diameter
                    if self.assembly.guide_tube_diameter is not None
                    else self.assembly.rod_diameter
                )
                r_gt_nom = 0.5 * float(gt_d)
                r_base = np.where(is_gt, r_gt_nom, r_fuel_nom).astype(np.float64)
            elif self.fuel_spec is not None:
                r_base = np.full(n_rods, float(self.fuel_spec.r_clad_outer), dtype=np.float64)
            else:
                r_base = np.full(n_rods, 4.75e-3, dtype=np.float64)
            return ptr, idx, w, np.ones(n_rods, dtype=np.float64), is_gt, r_base
        raise ValueError(
            "Rod topology unavailable: use `from_assembly(...)` or `from_core(...)`."
        )

    def apply_rod_radius_deformation(
        self,
        delta_r_clad: NDArray[np.float64],
        *,
        min_area: float = 1.0e-7,
        min_gap: float = 1.0e-5,
    ) -> None:
        """Update 2D axial geometry from `delta_r_clad` [m] relative to `_base_geom`."""
        n_z = self._base_geom.n_z
        n_ch = self._base_geom.n_ch
        n_gap = self._base_geom.n_gap
        ptr, idx, weights, pscale, is_gt, r_base = self._build_rod_csr_topology()
        n_rods = int(ptr.shape[0] - 1)

        dr_arr = np.asarray(delta_r_clad, dtype=np.float64)
        if self.n_rods_side is not None and dr_arr.ndim == 3 and dr_arr.shape == (
            n_z, self.n_rods_side, self.n_rods_side
        ):
            dr = np.ascontiguousarray(dr_arr.reshape(n_z, n_rods), dtype=np.float64)
        elif dr_arr.ndim == 2 and dr_arr.shape == (n_z, n_rods):
            dr = np.ascontiguousarray(dr_arr, dtype=np.float64)
        else:
            raise ValueError(
                f"delta_r_clad must have shape ({n_z}, {n_rods}), got {dr_arr.shape}."
            )
        if not np.all(np.isfinite(dr)):
            raise ValueError("delta_r_clad contains non-finite values (NaN/Inf).")

        r_new = r_base[None, :] + dr
        if np.any(r_new <= 0.0):
            raise ValueError("Invalid deformation: rod outer radius <= 0 m.")

        area_z = np.broadcast_to(self._base_geom.area[None, :], (n_z, n_ch)).copy()
        pw_z = np.broadcast_to(self._base_geom.wetted_perim[None, :], (n_z, n_ch)).copy()
        ph_z = np.broadcast_to(self._base_geom.heated_perim[None, :], (n_z, n_ch)).copy()
        da_rod = math.pi * (r_new * r_new - (r_base * r_base)[None, :])
        dp_rod = 2.0 * math.pi * dr

        for r in range(n_rods):
            if is_gt[r]:
                continue
            sc = float(pscale[r])
            ps = int(ptr[r])
            pe = int(ptr[r + 1])
            for k in range(ps, pe):
                ch = int(idx[k])
                w_rc = float(weights[k]) * sc
                area_z[:, ch] -= w_rc * da_rod[:, r]
                pw_z[:, ch] += w_rc * dp_rod[:, r]
                ph_z[:, ch] += w_rc * dp_rod[:, r]

        if np.any(area_z < min_area):
            raise ValueError(
                f"Subchannel collapse detected: min(area_z) = {float(np.min(area_z)):.3e} m² < {min_area:.3e} m²."
            )
        if np.any(pw_z <= 0.0) or np.any(ph_z < 0.0):
            raise ValueError("Invalid perimeter after radial rod deformation.")
        dh_z = 4.0 * area_z / pw_z

        gw_z = np.broadcast_to(self._base_geom.gap_width[None, :], (n_z, n_gap)).copy()
        if self.n_rods_side is not None and n_gap > 0:
            n_r = int(self.n_rods_side)
            n_side = n_r + 1
            dr_3d = dr.reshape(n_z, n_r, n_r)
            g = 0
            for iy in range(n_side):
                for ix in range(n_side):
                    if ix + 1 < n_side:
                        if iy == 0:
                            gw_z[:, g] -= dr_3d[:, 0, ix]
                        elif iy == n_side - 1:
                            gw_z[:, g] -= dr_3d[:, n_r - 1, ix]
                        else:
                            gw_z[:, g] -= dr_3d[:, iy - 1, ix] + dr_3d[:, iy, ix]
                        g += 1
                    if iy + 1 < n_side:
                        if ix == 0:
                            gw_z[:, g] -= dr_3d[:, iy, 0]
                        elif ix == n_side - 1:
                            gw_z[:, g] -= dr_3d[:, iy, n_r - 1]
                        else:
                            gw_z[:, g] -= dr_3d[:, iy, ix - 1] + dr_3d[:, iy, ix]
                        g += 1
        elif self.core_model is not None and n_gap > 0:
            # Conservative average reduction proportional to adjacent subchannel area variation
            # for gaps in multi-scale cores without an explicit gap->pin-pair mapping.
            gf = self._base_geom.gap_from
            gt = self._base_geom.gap_to
            ratio_i = np.sqrt(np.maximum(area_z[:, gf] / self._base_geom.area[None, gf], 1.0e-6))
            ratio_j = np.sqrt(np.maximum(area_z[:, gt] / self._base_geom.area[None, gt], 1.0e-6))
            gw_z = gw_z * (0.5 * (ratio_i + ratio_j))

        if n_gap > 0 and np.any(gw_z < min_gap):
            raise ValueError(
                f"Gap contact/collapse detected: min(gap_width_z) = {float(np.min(gw_z)):.3e} m < {min_gap:.3e} m."
            )

        self.set_axial_geometry_deformation(
            area_z=area_z,
            wetted_perim_z=pw_z,
            heated_perim_z=ph_z,
            dh_z=dh_z,
            gap_width_z=gw_z,
        )

    def _project_rod_field_to_channels(
        self, rod_field: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Project an intensive per-rod field `(n_z, n_rods)` onto `(n_z, n_ch)` by weighted average."""
        ptr, idx, weights, _, is_gt, _ = self._build_rod_csr_topology()
        n_z = self.geom.n_z
        n_ch = self.geom.n_ch
        ch_acc = np.zeros((n_z, n_ch), dtype=np.float64)
        ch_w = np.zeros(n_ch, dtype=np.float64)
        for r in range(ptr.shape[0] - 1):
            if is_gt[r]:
                continue
            for k in range(int(ptr[r]), int(ptr[r + 1])):
                ch = int(idx[k])
                ww = float(weights[k])
                ch_acc[:, ch] += ww * rod_field[:, r]
                ch_w[ch] += ww
        valid = ch_w > 0.0
        ch_acc[:, valid] /= ch_w[valid]
        if not np.all(valid):
            t_mid = 0.5 * (self.state.temperature[:-1, :] + self.state.temperature[1:, :])
            ch_acc[:, ~valid] = t_mid[:, ~valid]
        return ch_acc

    def set_external_rod_wall_heat_flux(
        self,
        q_wall_rod: NDArray[np.float64] | None,
        *,
        t_clad_outer: NDArray[np.float64] | None = None,
        t_fuel_doppler: NDArray[np.float64] | None = None,
    ) -> None:
        """Enable/disable Robin-Neumann mode where an external solver (OFFBEAT) supplies `q'_wall`."""
        if q_wall_rod is None:
            self._external_fuel_solver = False
            self._external_q_wall_rod = None
            self._external_t_clad_outer = None
            if t_fuel_doppler is None:
                self._external_t_fuel_doppler = None
            return

        ptr, _, _, _, _, _ = self._build_rod_csr_topology()
        n_z = self.geom.n_z
        n_rods = int(ptr.shape[0] - 1)
        q_arr = np.asarray(q_wall_rod, dtype=np.float64)
        if self.n_rods_side is not None and q_arr.ndim == 3 and q_arr.shape == (
            n_z, self.n_rods_side, self.n_rods_side
        ):
            q_flat = np.ascontiguousarray(q_arr.reshape(n_z, n_rods), dtype=np.float64)
        elif q_arr.ndim == 2 and q_arr.shape == (n_z, n_rods):
            q_flat = np.ascontiguousarray(q_arr, dtype=np.float64)
        else:
            raise ValueError(
                f"q_wall_rod must have shape ({n_z}, {n_rods}), got {q_arr.shape}."
            )
        if not np.all(np.isfinite(q_flat)) or np.any(q_flat < 0.0):
            raise ValueError("q_wall_rod must be finite and non-negative (>= 0 W/m).")

        self._external_fuel_solver = True
        self._external_q_wall_rod = q_flat.copy()
        q_ch = self._map_rod_wall_power_to_subchannels(q_flat) + self._q_gamma
        self._q_ch_gen[:, :] = q_ch
        self.state.linear_power[:, :] = q_ch

        if t_clad_outer is not None:
            tc_arr = np.asarray(t_clad_outer, dtype=np.float64).reshape(n_z, n_rods)
            if not np.all(np.isfinite(tc_arr)):
                raise ValueError("External t_clad_outer contains non-finite values.")
            self._external_t_clad_outer = np.ascontiguousarray(tc_arr, dtype=np.float64).copy()
            self.state.t_clad_outer[:, :] = self._project_rod_field_to_channels(
                self._external_t_clad_outer
            )
        if t_fuel_doppler is not None:
            self.set_external_fuel_doppler_temperature(t_fuel_doppler)

    def set_external_fuel_doppler_temperature(
        self, t_fuel_doppler: NDArray[np.float64] | None
    ) -> None:
        """Set external effective Doppler temperature per rod `(n_z, n_rods)` (e.g., OFFBEAT -> OpenMC)."""
        if t_fuel_doppler is None:
            self._external_t_fuel_doppler = None
            return
        ptr, _, _, _, _, _ = self._build_rod_csr_topology()
        n_z = self.geom.n_z
        n_rods = int(ptr.shape[0] - 1)
        tf_arr = np.asarray(t_fuel_doppler, dtype=np.float64)
        if self.n_rods_side is not None and tf_arr.ndim == 3 and tf_arr.shape == (
            n_z, self.n_rods_side, self.n_rods_side
        ):
            tf_flat = np.ascontiguousarray(tf_arr.reshape(n_z, n_rods), dtype=np.float64)
        elif tf_arr.ndim == 2 and tf_arr.shape == (n_z, n_rods):
            tf_flat = np.ascontiguousarray(tf_arr, dtype=np.float64)
        else:
            raise ValueError(
                f"t_fuel_doppler must have shape ({n_z}, {n_rods}), got {tf_arr.shape}."
            )
        if not np.all(np.isfinite(tf_flat)):
            raise ValueError("External t_fuel_doppler contains non-finite values.")
        self._external_t_fuel_doppler = tf_flat.copy()
        self.state.t_fuel_avg[:, :] = self._project_rod_field_to_channels(
            self._external_t_fuel_doppler
        )

    def compute_conservation_errors(self) -> tuple[float, float]:
        """Compute global relative mass and energy conservation errors (steady state)."""
        m_in_tot = float(np.sum(self.state.mass_flow[0, :]))
        m_out_tot = float(np.sum(self.state.mass_flow[-1, :]))
        mass_err = abs(m_out_tot - m_in_tot) / max(abs(m_in_tot), 1e-30)

        e_in = float(np.sum(self.state.mass_flow[0, :] * self.state.enthalpy[0, :]))
        e_out = float(np.sum(self.state.mass_flow[-1, :] * self.state.enthalpy[-1, :]))
        q_tot = float(np.sum(self.state.linear_power * self.geom.dz[:, None]))
        energy_scale = max(abs(q_tot), abs(e_in), 1e-30)
        energy_err = abs((e_out - e_in) - q_tot) / energy_scale
        return mass_err, energy_err

    def _compute_feedback_averages(self) -> tuple[float, float, float]:
        """Compute mean `(T_doppler, T_cool, rho_cool)` for 0D point-kinetics feedback."""
        fb = self.get_neutronics_feedback()
        t_cool_avg = float(np.mean(fb["t_cool"]))
        rho_cool_avg = float(np.mean(fb["rho_cool"]))
        if self.core_model is not None and bool(np.any(~self.core_model.channel_is_bypass)):
            act = ~self.core_model.channel_is_bypass
            t_cool_avg = float(np.mean(fb["t_cool"][:, act]))
            rho_cool_avg = float(np.mean(fb["rho_cool"][:, act]))
        if self.fuel_state is not None:
            if self.fuel_state.is_guide_tube is not None and bool(
                np.any(~self.fuel_state.is_guide_tube)
            ):
                cols = ~self.fuel_state.is_guide_tube
                t_doppler_avg = float(np.mean(self.fuel_state.t_fuel_doppler[:, cols]))
            else:
                t_doppler_avg = float(np.mean(self.fuel_state.t_fuel_doppler))
        else:
            t_doppler_avg = t_cool_avg
        return t_doppler_avg, t_cool_avg, rho_cool_avg

    def _map_rod_wall_power_to_subchannels(
        self, q_wall_rod: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        if self.core_model is not None:
            return self.core_model.map_rod_power_to_subchannels(q_wall_rod)
        if self.n_rods_side is not None:
            n_r = self.n_rods_side
            return map_rod_power_to_subchannels(
                n_r,
                q_wall_rod.reshape(self.geom.n_z, n_r, n_r),
                guide_tube_mask=self.guide_tube_mask,
            )
        raise ValueError("Rod power mapping requires n_rods_side or core_model.")

    def compute_transient_conservation_errors(
        self,
        state_old: SubchannelState,
        fuel_old: FuelRodState | None,
        q_rod_gen: NDArray[np.float64] | None,
        q_gamma: NDArray[np.float64],
        q_ch_gen: NDArray[np.float64],
        dt: float,
    ) -> tuple[float, float, float, float]:
        """Compute `(mass_err, energy_total_err, energy_fluid_err, energy_rod_err)` over step `dt`."""
        inv_dt = 1.0 / float(dt)
        vol = self.geom.dz[:, None] * self.geom.effective_area_2d()
        m_acc_tot = float(
            np.sum(vol * (self.state.density[1:, :] - state_old.density[1:, :]) * inv_dt)
        )
        m_in_tot = float(np.sum(self.state.mass_flow[0, :]))
        m_out_tot = float(np.sum(self.state.mass_flow[-1, :]))
        mass_err = abs(m_acc_tot + m_out_tot - m_in_tot) / max(abs(m_in_tot), 1.0e-30)

        u_acc_fl = float(
            np.sum(
                vol
                * (
                    self.state.density[1:, :] * self.state.enthalpy[1:, :]
                    - state_old.density[1:, :] * state_old.enthalpy[1:, :]
                )
                * inv_dt
            )
        )
        vp_fl = float(
            np.sum(vol * (self.state.pressure[:-1, :] - state_old.pressure[:-1, :]) * inv_dt)
        )
        e_in = float(np.sum(self.state.mass_flow[0, :] * self.state.enthalpy[0, :]))
        e_out = float(np.sum(self.state.mass_flow[-1, :] * self.state.enthalpy[-1, :]))
        q_wall_ch = float(np.sum(self.state.linear_power * self.geom.dz[:, None]))
        scale_fl = max(abs(q_wall_ch), abs(e_in), 1.0e-30)
        e_fl_err = abs(u_acc_fl + (e_out - e_in) - vp_fl - q_wall_ch) / scale_fl

        if (
            self.fuel_spec is not None
            and self.fuel_state is not None
            and fuel_old is not None
            and q_rod_gen is not None
        ):
            if self.core_model is not None:
                topo = self.core_model.rod_topology
                rf, rci, rco, _ = self.core_model.resolve_rod_fuel_arrays(self.fuel_spec)
                mb, fid, cid = self.core_model.resolve_rod_material_arrays(self.fuel_spec)
                u_rod_0 = compute_rod_stored_energy_j(
                    self.geom, self.fuel_spec, fuel_old,
                    rod_multiplicity=topo.rod_power_scale,
                    rod_r_fuel=rf, rod_r_clad_inner=rci, rod_r_clad_outer=rco,
                    material_bank=mb, rod_fuel_mat_id=fid, rod_clad_mat_id=cid,
                )
                u_rod_1 = compute_rod_stored_energy_j(
                    self.geom, self.fuel_spec, self.fuel_state,
                    rod_multiplicity=topo.rod_power_scale,
                    rod_r_fuel=rf, rod_r_clad_inner=rci, rod_r_clad_outer=rco,
                    material_bank=mb, rod_fuel_mat_id=fid, rod_clad_mat_id=cid,
                )
                q_gen_rod_tot = float(
                    np.sum(
                        q_rod_gen
                        * self.geom.dz[:, None]
                        * topo.rod_power_scale[None, :]
                    )
                )
                q_wall_rod_arr = (
                    self.fuel_state.wall_linear_power
                    if self.fuel_state.wall_linear_power is not None
                    else q_rod_gen
                )
                q_wall_rod_tot = float(
                    np.sum(
                        q_wall_rod_arr
                        * self.geom.dz[:, None]
                        * topo.rod_power_scale[None, :]
                    )
                )
            else:
                q_gen_flat = q_rod_gen.reshape(self.geom.n_z, -1)
                u_rod_0 = compute_rod_stored_energy_j(self.geom, self.fuel_spec, fuel_old)
                u_rod_1 = compute_rod_stored_energy_j(self.geom, self.fuel_spec, self.fuel_state)
                q_gen_rod_tot = float(np.sum(q_gen_flat * self.geom.dz[:, None]))
                q_wall_rod_arr = (
                    self.fuel_state.wall_linear_power
                    if self.fuel_state.wall_linear_power is not None
                    else q_gen_flat
                )
                q_wall_rod_tot = float(np.sum(q_wall_rod_arr * self.geom.dz[:, None]))

            q_gamma_tot = float(np.sum(q_gamma * self.geom.dz[:, None]))
            q_gen_tot = q_gen_rod_tot + q_gamma_tot
            u_acc_rod = (u_rod_1 - u_rod_0) * inv_dt
            e_rod_err = abs(u_acc_rod + q_wall_rod_tot - q_gen_rod_tot) / max(
                abs(q_gen_rod_tot), abs(q_wall_rod_tot), 1.0e-30
            )
            e_tot_err = abs(u_acc_fl + u_acc_rod + (e_out - e_in) - vp_fl - q_gen_tot) / max(
                abs(q_gen_tot), abs(e_in), 1.0e-30
            )
        else:
            q_gen_tot = float(np.sum(q_ch_gen * self.geom.dz[:, None]))
            e_rod_err = 0.0
            e_tot_err = abs(u_acc_fl + (e_out - e_in) - vp_fl - q_gen_tot) / max(
                abs(q_gen_tot), abs(e_in), 1.0e-30
            )

        return mass_err, e_tot_err, e_fl_err, e_rod_err

    def _solve_fuel_rods_maybe_distributed(
        self,
        *,
        q_rod: NDArray[np.float64],
        fuel_old: FuelRodState | None,
        dt_s: float | None,
        core_rod_args: tuple[Any, ...] | None,
    ) -> FuelRodState:
        """Solve 1D radial fuel conduction locally or distributed across `self.comm` ranks."""
        assert self.fuel_spec is not None
        t_fuel0 = time.perf_counter()
        is_trans = dt_s is not None
        comm = self.comm
        result_fs: FuelRodState
        with local_thread_context(
            self.config.num_threads,
            threading_layer=self.config.threading_layer,
            guard_blas=self.config.guard_blas_threads,
        ):
            if core_rod_args is not None:
                topo, rf, rci, rco, hg, mb, fid, cid = core_rod_args
                n_rods_tot = int(topo.rod_ch_ptr.shape[0] - 1)
                if comm.size > 1:
                    slices = partition_rods_balanced(n_rods_tot, comm.size)
                    my_idx = slices[comm.rank]
                    r_range = (int(my_idx[0]), int(my_idx[-1]) + 1) if my_idx.size > 0 else (0, 0)
                else:
                    r_range = None

                if is_trans:
                    assert dt_s is not None
                    local_fs = solve_core_fuel_rods_transient(
                        self.geom,
                        self.state,
                        self.fluid,
                        self.fuel_spec,
                        q_rod,
                        fuel_old,
                        dt_s,
                        topo.rod_ch_ptr,
                        topo.rod_ch_indices,
                        topo.rod_ch_weights,
                        is_guide_tube=topo.rod_is_guide_tube,
                        rod_multiplicity=topo.rod_power_scale,
                        rod_r_fuel=rf,
                        rod_r_clad_inner=rci,
                        rod_r_clad_outer=rco,
                        rod_h_gap=hg,
                        material_bank=mb,
                        rod_fuel_mat_id=fid,
                        rod_clad_mat_id=cid,
                        parallel=self.config.parallel,
                        min_rods_parallel=self.config.min_rods_parallel,
                        rod_range=r_range,
                        two_phase=self.config.two_phase,
                        burnup_j_kg=self._fuel_burnup_j_kg,
                        heat_transfer_model=self.config.heat_transfer_model,
                        boiling_htc_model=self.config.boiling_htc_model,
                    )
                else:
                    local_fs = solve_core_fuel_rods(
                        self.geom,
                        self.state,
                        self.fluid,
                        self.fuel_spec,
                        q_rod,
                        topo.rod_ch_ptr,
                        topo.rod_ch_indices,
                        topo.rod_ch_weights,
                        is_guide_tube=topo.rod_is_guide_tube,
                        rod_multiplicity=topo.rod_power_scale,
                        rod_r_fuel=rf,
                        rod_r_clad_inner=rci,
                        rod_r_clad_outer=rco,
                        rod_h_gap=hg,
                        material_bank=mb,
                        rod_fuel_mat_id=fid,
                        rod_clad_mat_id=cid,
                        parallel=self.config.parallel,
                        min_rods_parallel=self.config.min_rods_parallel,
                        rod_range=r_range,
                        two_phase=self.config.two_phase,
                        burnup_j_kg=self._fuel_burnup_j_kg,
                        heat_transfer_model=self.config.heat_transfer_model,
                        boiling_htc_model=self.config.boiling_htc_model,
                    )
                if r_range is not None:
                    full_fs = _concat_fuel_rod_states(comm.allgather(local_fs))
                    aggregate_core_rods_to_state(
                        self.geom,
                        self.state,
                        topo.rod_ch_ptr,
                        topo.rod_ch_indices,
                        topo.rod_ch_weights,
                        topo.rod_power_scale,
                        topo.rod_is_guide_tube,
                        full_fs.t_clad_outer,
                        full_fs.t_fuel_doppler,
                    )
                    result_fs = full_fs
                else:
                    result_fs = local_fs
            else:
                assert self.n_rods_side is not None
                n_rods_tot = int(self.n_rods_side) * int(self.n_rods_side)
                if comm.size > 1:
                    slices = partition_rods_balanced(n_rods_tot, comm.size)
                    my_idx = slices[comm.rank]
                    r_range = (int(my_idx[0]), int(my_idx[-1]) + 1) if my_idx.size > 0 else (0, 0)
                else:
                    r_range = None

                if is_trans:
                    assert dt_s is not None
                    local_fs = solve_bundle_fuel_rods_transient(
                        self.geom,
                        self.state,
                        self.fluid,
                        self.fuel_spec,
                        q_rod,
                        fuel_old,
                        dt_s,
                        n_rods_side=self.n_rods_side,
                        guide_tube_mask=self.guide_tube_mask,
                        parallel=self.config.parallel,
                        min_rods_parallel=self.config.min_rods_parallel,
                        rod_range=r_range,
                        two_phase=self.config.two_phase,
                        burnup_j_kg=self._fuel_burnup_j_kg,
                        heat_transfer_model=self.config.heat_transfer_model,
                        boiling_htc_model=self.config.boiling_htc_model,
                    )
                else:
                    local_fs = solve_bundle_fuel_rods(
                        self.geom,
                        self.state,
                        self.fluid,
                        self.fuel_spec,
                        q_rod,
                        n_rods_side=self.n_rods_side,
                        guide_tube_mask=self.guide_tube_mask,
                        parallel=self.config.parallel,
                        min_rods_parallel=self.config.min_rods_parallel,
                        rod_range=r_range,
                        two_phase=self.config.two_phase,
                        burnup_j_kg=self._fuel_burnup_j_kg,
                        heat_transfer_model=self.config.heat_transfer_model,
                        boiling_htc_model=self.config.boiling_htc_model,
                    )
                if r_range is not None:
                    full_fs = _concat_fuel_rod_states(comm.allgather(local_fs))
                    is_gt = (
                        full_fs.is_guide_tube
                        if full_fs.is_guide_tube is not None
                        else np.zeros(n_rods_tot, dtype=np.bool_)
                    )
                    aggregate_bundle_rods_to_state(
                        self.geom,
                        self.state,
                        self.n_rods_side,
                        full_fs.t_clad_outer,
                        full_fs.t_fuel_doppler,
                        is_gt,
                    )
                    result_fs = full_fs
                else:
                    result_fs = local_fs
        self.cumulative_fuel_solve_time_s += time.perf_counter() - t_fuel0
        return result_fs

    def _solve_single_transient_step(
        self,
        dt_s: float,
        *,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, float]:
        state_old = self.state.copy()
        fuel_old = self.fuel_state.copy() if self.fuel_state is not None else None
        kin_old = self.kinetics_state.copy() if self.kinetics_state is not None else None
        has_kin = bool(
            self.kinetics_spec is not None
            and self.kinetics_spec.is_active
            and kin_old is not None
        )
        has_fuel = bool(
            (not self._external_fuel_solver)
            and self.fuel_spec is not None
            and fuel_old is not None
            and (self._q_rod is not None or self._q_rod_ref is not None)
        )

        q_rod_gen = self._q_rod.copy() if self._q_rod is not None else None
        q_gamma = self._q_gamma.copy()
        q_ch_gen = self._q_ch_gen.copy()

        # Pre-resolve core rod arrays outside the Picard loop
        core_rod_args: tuple[Any, ...] | None = None
        if has_fuel and self.core_model is not None and self.fuel_spec is not None:
            topo = self.core_model.rod_topology
            rf, rci, rco, hg = self.core_model.resolve_rod_fuel_arrays(self.fuel_spec)
            mb, fid, cid = self.core_model.resolve_rod_material_arrays(self.fuel_spec)
            core_rod_args = (topo, rf, rci, rco, hg, mb, fid, cid)

        t_clad_prev: NDArray[np.float64] | None = None
        q_wall_prev: NDArray[np.float64] | None = None
        n_rel_prev = kin_old.n_rel if kin_old is not None else 1.0
        td_eff: float | None = None
        tm_eff: float | None = None
        rm_eff: float | None = None
        fb_err = 0.0
        has_pke = bool(
            has_kin and self.kinetics_spec is not None and self.kinetics_spec.pke.enabled
        )
        max_pic = max(1, int(self.config.transient_max_picard)) if (has_fuel or has_kin) else 1
        pic_it = 0
        pic_converged = not (has_fuel or has_kin)
        metrics: dict[str, float] = {}
        kin_new = kin_old

        for pic_it in range(1, max_pic + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise SimulationCancelledError("Transient simulation cancelled in the Picard loop.")

            # 1. 0D point kinetics and/or decay heat
            if has_kin and self.kinetics_spec is not None and kin_old is not None:
                td_raw, tm_raw, rm_raw = self._compute_feedback_averages()
                if has_pke and pic_it >= 2 and td_eff is not None and tm_eff is not None and rm_eff is not None:
                    w_fb = 0.5
                    td_next = (1.0 - w_fb) * td_eff + w_fb * td_raw
                    tm_next = (1.0 - w_fb) * tm_eff + w_fb * tm_raw
                    rm_next = (1.0 - w_fb) * rm_eff + w_fb * rm_raw
                    fb_err = max(abs(td_raw - td_eff), abs(tm_raw - tm_eff))
                    td_eff, tm_eff, rm_eff = td_next, tm_next, rm_next
                else:
                    td_eff, tm_eff, rm_eff = td_raw, tm_raw, rm_raw
                    fb_err = float("inf") if has_pke else 0.0
                kin_new = advance_kinetics(
                    self.kinetics_spec,
                    kin_old,
                    dt=dt_s,
                    rho_ext=self._rho_ext,
                    t_doppler=td_eff,
                    t_mod=tm_eff,
                    rho_mod=rm_eff,
                    fission_power_factor=self._fission_power_factor,
                )
                self.kinetics_state = kin_new
                p_rel = kin_new.power_total_rel
                if not (math.isfinite(p_rel) and 0.0 <= p_rel <= 1.0e6):
                    raise ValueError(
                        f"Invalid or extreme relative power in point kinetics (p_rel={p_rel}). "
                        "Check the magnitude/unit of rho_ext or reduce dt."
                    )
                if self._q_rod_ref is not None:
                    q_rod_gen = p_rel * self._q_rod_ref
                    self._q_rod = q_rod_gen.copy()
                if self._q_gamma_ref is not None:
                    q_gamma = p_rel * self._q_gamma_ref
                    self._q_gamma[:, :] = q_gamma
                if self._q_ch_ref is not None:
                    q_ch_gen = p_rel * self._q_ch_ref
                    self._q_ch_gen[:, :] = q_ch_gen

            # 2. 1D transient radial rod conduction -> actual heat flux q'_wall
            q_wall_ch_new: NDArray[np.float64]
            if has_fuel and self.fuel_spec is not None and q_rod_gen is not None and fuel_old is not None:
                self.fuel_state = self._solve_fuel_rods_maybe_distributed(
                    q_rod=q_rod_gen,
                    fuel_old=fuel_old,
                    dt_s=dt_s,
                    core_rod_args=core_rod_args,
                )
                q_wall_rod = (
                    self.fuel_state.wall_linear_power
                    if self.fuel_state.wall_linear_power is not None
                    else q_rod_gen.reshape(self.geom.n_z, -1)
                )
                q_wall_ch_new = self._map_rod_wall_power_to_subchannels(q_wall_rod) + q_gamma
                if pic_it > 1 and q_wall_prev is not None and self.config.transient_relax_q_wall < 1.0:
                    rw = float(self.config.transient_relax_q_wall)
                    q_wall_eff = (1.0 - rw) * q_wall_prev + rw * q_wall_ch_new
                else:
                    q_wall_eff = q_wall_ch_new
                self.state.linear_power[:, :] = q_wall_eff
            else:
                q_wall_ch_new = q_ch_gen
                self.state.linear_power[:, :] = q_ch_gen

            # 3. Transient fluid SIMPLE solver
            t_b0 = time.perf_counter()
            metrics = dict(
                self.backend.solve_transient_step(
                    self.geom,
                    self.state,
                    state_old,
                    self.fluid,
                    self.config,
                    dt_s,
                    progress_callback=progress_callback,
                    cancel_event=cancel_event,
                    comm=self.comm,
                )
            )
            t_b_el = time.perf_counter() - t_b0
            self.cumulative_iterative_solve_time_s += float(
                metrics.get("iterative_solve_time_s", t_b_el)
            )
            self.cumulative_solve_time_s += float(metrics.get("solve_time_s", t_b_el))
            if metrics.get("converged", 0.0) < 0.5:
                rp_m = metrics.get("res_pressure", float("nan"))
                rh_m = metrics.get("res_enthalpy", float("nan"))
                it_m = int(metrics.get("iterations", 0.0))
                if not (math.isfinite(rp_m) and math.isfinite(rh_m)):
                    self.last_failure_reason = (
                        f"Numerical divergence (non-finite fields) at step dt={dt_s:.4g} s "
                        f"(iter {it_m})."
                    )
                else:
                    self.last_failure_reason = (
                        f"Transient SIMPLE solver did not converge at dt={dt_s:.4g} s after {it_m} "
                        f"iterations (res_P={rp_m:.2e}, res_H={rh_m:.2e})."
                    )
                return metrics

            if not (has_fuel or has_kin):
                break

            # 4. Picard convergence criterion
            max_dt_clad = 0.0
            rel_dq_wall = 0.0
            if has_fuel and self.fuel_state is not None:
                if t_clad_prev is not None and q_wall_prev is not None:
                    max_dt_clad = float(np.max(np.abs(self.fuel_state.t_clad_outer - t_clad_prev)))
                    q_scale = np.maximum(np.abs(q_wall_ch_new), 1.0)
                    rel_dq_wall = float(np.max(np.abs(q_wall_ch_new - q_wall_prev) / q_scale))
                else:
                    max_dt_clad = float("inf")
                    rel_dq_wall = float("inf")
                t_clad_prev = self.fuel_state.t_clad_outer.copy()
                q_wall_prev = q_wall_ch_new.copy()

            dn_rel = abs(kin_new.n_rel - n_rel_prev) if (has_kin and kin_new is not None) else 0.0
            if has_kin and kin_new is not None:
                n_rel_prev = kin_new.n_rel

            fb_tol = max(self.config.transient_tol_t_clad, 1.0e-3)
            if (
                pic_it >= 2
                and max_dt_clad <= self.config.transient_tol_t_clad
                and rel_dq_wall <= self.config.transient_tol_q_wall
                and dn_rel <= 1.0e-7
                and (not has_pke or fb_err <= fb_tol)
            ):
                pic_converged = True
                break

        metrics["picard_converged"] = 1.0 if pic_converged else 0.0
        if not pic_converged:
            metrics["converged"] = 0.0
            self.last_failure_reason = (
                f"Picard coupling did not converge in {max_pic} iterations (dt={dt_s:.4g} s, "
                f"Δn_rel={dn_rel:.2e}, ΔT_fb={fb_err:.2e} K)."
            )

        mass_err, e_tot_err, e_fl_err, e_rod_err = self.compute_transient_conservation_errors(
            state_old, fuel_old, q_rod_gen, q_gamma, q_ch_gen, dt_s
        )
        metrics["mass_balance_error"] = mass_err
        metrics["energy_balance_error"] = e_tot_err
        metrics["fluid_energy_balance_error"] = e_fl_err
        metrics["rod_energy_balance_error"] = e_rod_err
        metrics["picard_iterations"] = float(pic_it)
        metrics["power_wall_to_fluid_w"] = float(
            np.sum(self.state.linear_power * self.geom.dz[:, None])
        )
        if self.fuel_state is not None:
            if self.fuel_state.is_guide_tube is not None and np.any(~self.fuel_state.is_guide_tube):
                cols = ~self.fuel_state.is_guide_tube
                metrics["max_t_fuel_centerline"] = float(
                    np.max(self.fuel_state.t_fuel_centerline[:, cols])
                )
                metrics["max_t_clad_outer"] = float(
                    np.max(self.fuel_state.t_clad_outer[:, cols])
                )
            else:
                metrics["max_t_fuel_centerline"] = float(np.max(self.fuel_state.t_fuel_centerline))
                metrics["max_t_clad_outer"] = float(np.max(self.fuel_state.t_clad_outer))
        if kin_new is not None:
            metrics["power_total_w"] = kin_new.power_total_w
            metrics["power_imm_w"] = kin_new.power_imm_w
            metrics["power_decay_w"] = kin_new.power_decay_w
            metrics["power_rel"] = kin_new.power_total_rel
            metrics["n_rel"] = kin_new.n_rel
            metrics["reactivity_total"] = kin_new.reactivity_total
            metrics["reactivity_ext"] = kin_new.reactivity_ext
        else:
            p_tot_w = float(np.sum(q_ch_gen * self.geom.dz[:, None]))
            metrics["power_total_w"] = p_tot_w
            metrics["power_imm_w"] = p_tot_w
            metrics["power_decay_w"] = 0.0
        return metrics

    def solve(self, dt: float | None = None) -> dict[str, float]:
        """Run a steady-state solve (`dt=None`) or a transient step (`dt > 0`)."""
        return self.solve_monitored(dt=dt)

    def solve_monitored(
        self,
        dt: float | None = None,
        *,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, float]:
        """Run a steady-state solve or transient step with monitoring and cancellation."""
        if dt is not None and (dt <= 0.0 or not np.isfinite(dt)):
            raise ValueError(f"Time step dt must be positive and finite, got {dt}.")

        if float(np.sum(self.state.mass_flow[0, :])) <= 0.0 or np.any(
            self.state.pressure[-1, :] <= 0.0
        ):
            raise ValueError(
                "Boundary conditions not configured: call `set_inlet_bc(...)` before "
                "`solve()`."
            )

        self.last_failure_reason = ""
        if dt is None:
            t_b0 = time.perf_counter()
            metrics = dict(
                self.backend.solve_steady_state(
                    self.geom,
                    self.state,
                    self.fluid,
                    self.config,
                    progress_callback=progress_callback,
                    cancel_event=cancel_event,
                    comm=self.comm,
                )
            )
            t_b_el = time.perf_counter() - t_b0
            self.cumulative_iterative_solve_time_s += float(
                metrics.get("iterative_solve_time_s", t_b_el)
            )
            self.cumulative_solve_time_s += float(metrics.get("solve_time_s", t_b_el))
            if cancel_event is not None and cancel_event.is_set():
                raise SimulationCancelledError(
                    "Simulation interrupted by the user before 1D conduction."
                )
            mass_err, energy_err = self.compute_conservation_errors()
            metrics["mass_balance_error"] = mass_err
            metrics["energy_balance_error"] = energy_err

            if self._external_fuel_solver:
                self.fuel_state = None
            elif self.fuel_spec is not None and self.core_model is not None and self._q_rod is not None:
                topo = self.core_model.rod_topology
                r_fuel_arr, r_ci_arr, r_co_arr, h_gap_arr = self.core_model.resolve_rod_fuel_arrays(
                    self.fuel_spec
                )
                mat_bank, rod_f_mid, rod_c_mid = self.core_model.resolve_rod_material_arrays(
                    self.fuel_spec
                )
                self.fuel_state = self._solve_fuel_rods_maybe_distributed(
                    q_rod=self._q_rod,
                    fuel_old=None,
                    dt_s=None,
                    core_rod_args=(topo, r_fuel_arr, r_ci_arr, r_co_arr, h_gap_arr, mat_bank, rod_f_mid, rod_c_mid),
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
                self.fuel_state = self._solve_fuel_rods_maybe_distributed(
                    q_rod=self._q_rod,
                    fuel_old=None,
                    dt_s=None,
                    core_rod_args=None,
                )
                metrics["max_t_fuel_centerline"] = float(np.max(self.fuel_state.t_fuel_centerline))
                metrics["max_t_clad_outer"] = float(np.max(self.fuel_state.t_clad_outer))
            else:
                self.fuel_state = None

            self._q_ch_ref = self._q_ch_gen.copy()
            self._q_gamma_ref = self._q_gamma.copy()
            self._q_rod_ref = self._q_rod.copy() if self._q_rod is not None else None

            if self.kinetics_spec is not None and self.kinetics_spec.is_active:
                p0_w = float(np.sum(self._q_ch_ref * self.geom.dz[:, None]))
                td_ref, tm_ref, rm_ref = self._compute_feedback_averages()
                self.kinetics_state = initialize_kinetics_state(
                    self.kinetics_spec, p0_w, td_ref, tm_ref, rm_ref
                )
                metrics["power_total_w"] = self.kinetics_state.power_total_w
                metrics["power_imm_w"] = self.kinetics_state.power_imm_w
                metrics["power_decay_w"] = self.kinetics_state.power_decay_w
                metrics["power_rel"] = 1.0
                metrics["n_rel"] = 1.0
                metrics["reactivity_total"] = 0.0
            else:
                self.kinetics_state = None

            self.time = 0.0
            self._initialized = True
            self.last_metrics = metrics
            return dict(metrics)

        # ---- Transient Mode (dt > 0) ----
        auto_init = 0.0
        if not self._initialized:
            warnings.warn(
                "SubchannelSession.solve(dt > 0) called in a cold state; "
                "running an initial steady-state solve with the current BCs.",
                UserWarning,
                stacklevel=2,
            )
            self.solve_monitored(
                dt=None, progress_callback=progress_callback, cancel_event=cancel_event
            )
            auto_init = 1.0

        cp_outer = self.save_checkpoint()
        t_rem = float(dt)
        dt_max = (
            float(self.config.transient_dt_max)
            if self.config.transient_dt_max is not None
            else t_rem
        )
        dt_min = max(float(self.config.transient_dt_min), 1.0e-12)
        dt_try = min(t_rem, dt_max)
        substeps = 0
        last_m: dict[str, float] = {}

        while t_rem > 1.0e-12 * max(float(dt), 1.0):
            dt_s = min(dt_try, t_rem)
            cp_sub = self.save_checkpoint()
            try:
                last_m = self._solve_single_transient_step(
                    dt_s, progress_callback=progress_callback, cancel_event=cancel_event
                )
            except SimulationCancelledError:
                self.restore_checkpoint(cp_outer)
                raise
            except ValueError as exc:
                # Physical violation (e.g., flow reversal / superheat) during sub-stepping
                self.last_failure_reason = str(exc)
                if self.config.transient_auto_substep and dt_s > dt_min * (1.0 + 1.0e-9):
                    self.restore_checkpoint(cp_sub)
                    dt_try = max(0.5 * dt_s, dt_min)
                    continue
                self.restore_checkpoint(cp_outer)
                raise

            if last_m.get("converged", 0.0) >= 0.5:
                self.time += dt_s
                t_rem -= dt_s
                substeps += 1
                if t_rem <= 1.0e-12 * max(float(dt), 1.0):
                    break
                # Smooth dt recovery after success
                dt_try = min(dt_max, dt_try * 1.25)
                continue

            # Did not converge in this substep
            if self.config.transient_auto_substep and dt_s > dt_min * (1.0 + 1.0e-9):
                self.restore_checkpoint(cp_sub)
                dt_try = max(0.5 * dt_s, dt_min)
                continue

            self.restore_checkpoint(cp_outer)
            if not self.last_failure_reason:
                self.last_failure_reason = (
                    f"Non-convergence in transient step at t={self.time:.3f} s "
                    f"(dt_min={dt_min:.3g} s)."
                )
            last_m["converged"] = 0.0
            last_m["rolled_back"] = 1.0
            last_m["substeps"] = float(substeps)
            last_m["time_s"] = float(self.time)
            last_m["auto_initialized_steady"] = auto_init
            self.last_metrics = last_m
            return dict(last_m)

        last_m["substeps"] = float(substeps)
        last_m["time_s"] = float(self.time)
        last_m["dt_s"] = float(dt)
        last_m["rolled_back"] = 0.0
        last_m["auto_initialized_steady"] = auto_init
        self.last_metrics = last_m
        return dict(last_m)

    def get_neutronics_feedback(self) -> dict[str, NDArray[np.float64]]:
        """Return cell-centered fields `{'t_fuel', 't_cool', 'rho_cool'}` in SI."""
        t_cool = np.ascontiguousarray(
            0.5 * (self.state.temperature[:-1, :] + self.state.temperature[1:, :]),
            dtype=np.float64,
        )
        rho_cool = np.ascontiguousarray(
            0.5 * (self.state.density[:-1, :] + self.state.density[1:, :]),
            dtype=np.float64,
        )
        if self._external_t_fuel_doppler is not None:
            t_fuel = np.ascontiguousarray(self._external_t_fuel_doppler, dtype=np.float64).copy()
        elif self.fuel_state is not None:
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
        """Return `{'t_clad_outer', 'pressure', 'htc', 't_bulk'}` in SI for thermo-structural coupling."""
        p_mid = 0.5 * (self.state.pressure[:-1, :] + self.state.pressure[1:, :])
        t_mid = 0.5 * (self.state.temperature[:-1, :] + self.state.temperature[1:, :])

        if self.n_rods_side is not None or self.core_model is not None:
            ptr, idx, weights, _, _, _ = self._build_rod_csr_topology()
            t_bulk_rod, p_rod, htc_db_rod = compute_rod_coolant_bulk_and_htc(
                self.geom,
                self.state,
                self.fluid,
                ptr,
                idx,
                weights,
                heat_transfer_model=self.config.heat_transfer_model,
            )
            if self.fuel_state is not None and not self._external_fuel_solver:
                t_clad = np.ascontiguousarray(self.fuel_state.t_clad_outer, dtype=np.float64).copy()
                htc_out = np.ascontiguousarray(self.fuel_state.htc, dtype=np.float64).copy()
            else:
                if self._external_t_clad_outer is not None:
                    t_clad = np.ascontiguousarray(
                        self._external_t_clad_outer, dtype=np.float64
                    ).copy()
                else:
                    t_clad = t_bulk_rod.copy()
                htc_out = htc_db_rod
            return {
                "t_clad_outer": t_clad,
                "pressure": np.ascontiguousarray(p_rod, dtype=np.float64),
                "htc": np.ascontiguousarray(htc_out, dtype=np.float64),
                "t_bulk": np.ascontiguousarray(t_bulk_rod, dtype=np.float64),
            }

        return {
            "t_clad_outer": np.ascontiguousarray(
                self.state.t_clad_outer, dtype=np.float64
            ).copy(),
            "pressure": np.ascontiguousarray(p_mid, dtype=np.float64),
            "htc": np.zeros((self.geom.n_z, self.geom.n_ch), dtype=np.float64),
            "t_bulk": np.ascontiguousarray(t_mid, dtype=np.float64),
        }

    def get_system_response(self) -> dict[str, float]:
        """Return integrated core response in SI for system codes (FMI)."""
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
