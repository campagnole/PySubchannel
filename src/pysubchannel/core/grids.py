from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from dataclasses import fields as dataclass_fields
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

from pysubchannel.closures import ModelRegistry
from pysubchannel.closures.nozzles import blockage_loss_coefficient
from pysubchannel.closures.spacer_grids import (
    angle_dependent_sfi_params,
    secondary_flow_decay_factor,
    yhl_htc_multiplier,
)
from pysubchannel.core.database import SpacerGridBankRecord, SpacerGridDatabase
from pysubchannel.core.geometry import N_CHUN_OH_PARAMS, SubchannelGeometry

VALID_VANE_PATTERNS = frozenset({"none", "checkerboard_swirl", "uniform_x", "uniform_y", "custom"})
VALID_DECAY_SUPERPOSITIONS = frozenset({"max", "nearest", "sum"})
VALID_CHUN_OH_FORM_MODES = frozenset({"component_sum", "in_reynolds"})


@dataclass(frozen=True)
class SpacerGridSpec:
    """High-level specification of a PWR spacer grid (Ring 2 — preprocessing).

    Supports three pressure-drop models (`direct`, `rehme`, `detailed_geometric`),
    axially decaying turbulent mixing enhancement, directed mixing-vane pattern
    (split-vane), convective HTC enhancement (Yao-Hochreiter-Leech), and Tong W-3
    CHF spacer factor.
    """

    z_center: float
    strap_height: float = 0.040
    grid_type: str = "mv"  # "simple", "support", "nmv", "mv", "ifm"

    # Localized pressure drop
    loss_model: str = "direct"  # "direct", "rehme", "detailed_geometric", "chun_oh_in"
    k_loss: float = 0.8
    blockage_ratio: float = 0.22
    eps_strap: float = 0.14
    eps_spring: float = 0.05
    eps_vane: float = 0.06
    cd_strap: float = 2.75
    cd_spring: float = 1.40
    cd_vane: float = 1.00
    f_strap: float = 0.02
    # Detailed geometric parameters for Chun & Oh (1998) / In et al. (2002) mechanistic model
    strap_thickness: float | None = None  # Actual strap thickness t_s [m]
    strap_shape: str = "straight"         # "straight" | "rounded" (Table A.1)
    spring_shape: str = "horizontal"      # "horizontal" | "vertical" (Table A.1)
    dimple_shape: str = "horizontal"      # "horizontal" | "oval" (Table A.1)
    eps_dimple: float = 0.0
    eps_weld_up: float = 0.0
    eps_weld_down: float = 0.0
    wetted_area_ratio: float | None = None  # Optional override for A_f / A_0
    vane_blade_area: float | None = None    # Actual area of one vane blade [m^2]
    vanes_per_subchannel: float = 0.0       # Average number of vanes per subchannel
    vane_drag_type: str = "as_chun_oh_1998"  # "as_chun_oh_1998" | "as_in_2002_22deg" | "none"
    cd_vane_override: float | None = None
    chun_oh_form_mode: str = "component_sum"  # "component_sum" (Eq. A.2) | "in_reynolds" (Eq. A.3)
    # Optional multiplicative factors by subchannel type: (("interior", 1.0), ...)
    channel_type_factors: tuple[tuple[str, float], ...] = ()
    # Explicit per-subchannel vector (overrides k_loss or blockage_ratio if provided)
    per_channel_values: tuple[float, ...] | None = None

    # Mixing vanes & post-grid turbulent mixing
    vane_pattern: str = "none"  # "none", "checkerboard_swirl", "uniform_x", "uniform_y", "custom"
    vane_pattern_custom: tuple[float, ...] | None = None
    vane_angle_deg: float = 0.0
    delta_beta_mv: float = 0.0
    mixing_decay_model: str = "exponential"  # "exponential" | "yang_chung_1996"
    decay_length_mix_dh: float = 12.0
    vane_force_strength: float = 0.0
    decay_length_vane_dh: float = 8.0
    vane_decay_near_weight: float = 0.0      # Near-field decay weight in [0, 1]
    decay_length_vane_near_dh: float = 2.0   # Near-field decay length [D_h]

    # CHF spacer factor (Westinghouse W-3 / Tong)
    tdc: float = 0.0
    f_chf_override: float = 0.0

    # Traceability and modular YAML database
    template: str | None = None
    grids_db_path: str | None = None

    def __post_init__(self) -> None:
        if self.strap_height <= 0.0 or not math.isfinite(self.strap_height):
            raise ValueError(f"strap_height must be > 0, got {self.strap_height}.")
        if not math.isfinite(self.z_center):
            raise ValueError(f"z_center must be finite, got {self.z_center}.")
        lm = self.loss_model.strip().lower()
        if not ModelRegistry.has_model("spacer_grid_loss", lm):
            avail = list(ModelRegistry.list_models("spacer_grid_loss"))
            raise ValueError(
                f"Invalid loss_model: '{self.loss_model}'. "
                f"Use one of {avail}."
            )
        vp = self.vane_pattern.strip().lower()
        if vp not in VALID_VANE_PATTERNS:
            raise ValueError(
                f"Invalid vane_pattern: '{self.vane_pattern}'. "
                f"Use one of {sorted(VALID_VANE_PATTERNS)}."
            )
        if vp == "custom" and self.vane_pattern_custom is None:
            raise ValueError("vane_pattern='custom' requires `vane_pattern_custom` to be provided.")
        if self.blockage_ratio < 0.0 or self.blockage_ratio >= 0.9:
            raise ValueError(
                f"blockage_ratio must be in [0, 0.9), got {self.blockage_ratio}."
            )
        if self.k_loss < 0.0:
            raise ValueError(f"k_loss must be >= 0, got {self.k_loss}.")
        if self.vane_angle_deg < 0.0 or self.vane_angle_deg > 60.0:
            raise ValueError(
                f"vane_angle_deg must be in [0, 60] degrees, got {self.vane_angle_deg}."
            )
        if self.decay_length_mix_dh <= 0.0 or self.decay_length_vane_dh <= 0.0:
            raise ValueError("Decay lengths in D_h must be strictly positive.")
        if self.decay_length_vane_near_dh <= 0.0:
            raise ValueError("decay_length_vane_near_dh must be > 0.")
        if not (0.0 <= self.vane_decay_near_weight <= 1.0):
            raise ValueError(
                f"vane_decay_near_weight must be in [0, 1], got {self.vane_decay_near_weight}."
            )
        mdm = self.mixing_decay_model.strip().lower()
        if not ModelRegistry.has_model("spacer_grid_mixing", mdm):
            avail_m = list(ModelRegistry.list_models("spacer_grid_mixing"))
            raise ValueError(
                f"Invalid mixing_decay_model: '{self.mixing_decay_model}'. "
                f"Use one of {avail_m}."
            )
        if self.chun_oh_form_mode.strip().lower() not in VALID_CHUN_OH_FORM_MODES:
            raise ValueError(
                f"Invalid chun_oh_form_mode: '{self.chun_oh_form_mode}'. "
                f"Use one of {sorted(VALID_CHUN_OH_FORM_MODES)}."
            )
        if self.strap_thickness is not None and (
            self.strap_thickness <= 0.0 or not math.isfinite(self.strap_thickness)
        ):
            raise ValueError(f"strap_thickness must be > 0, got {self.strap_thickness}.")
        if self.wetted_area_ratio is not None and (
            self.wetted_area_ratio < 0.0 or not math.isfinite(self.wetted_area_ratio)
        ):
            raise ValueError(f"wetted_area_ratio must be >= 0, got {self.wetted_area_ratio}.")
        if self.vane_blade_area is not None and (
            self.vane_blade_area < 0.0 or not math.isfinite(self.vane_blade_area)
        ):
            raise ValueError(f"vane_blade_area must be >= 0, got {self.vane_blade_area}.")
        if self.eps_dimple < 0.0 or self.eps_weld_up < 0.0 or self.eps_weld_down < 0.0:
            raise ValueError("eps_dimple, eps_weld_up, and eps_weld_down must be >= 0.")
        if self.tdc < 0.0 or self.f_chf_override < 0.0:
            raise ValueError("tdc and f_chf_override must be >= 0.")

    @classmethod
    def from_template(
        cls,
        template_name: str,
        z_center: float,
        *,
        grids_db_path: str | None = None,
        **overrides: object,
    ) -> SpacerGridSpec:
        """Build `SpacerGridSpec` from a template in the modular `spacer_grids.yaml` database."""
        db = SpacerGridDatabase.load(grids_db_path)
        rec = db.get_template(template_name)
        kwargs: dict[str, object] = dict(rec.fields)
        kwargs["z_center"] = float(z_center)
        kwargs["template"] = rec.name
        if grids_db_path is not None:
            kwargs["grids_db_path"] = grids_db_path
        kwargs.update(overrides)
        return cls(**kwargs)  # type: ignore[arg-type]

    @classmethod
    def from_bottom(
        cls,
        z_bottom: float,
        strap_height: float = 0.040,
        **kwargs: object,
    ) -> SpacerGridSpec:
        """Build a grid specifying the bottom face elevation `z_bottom` [m]."""
        return cls(
            z_center=float(z_bottom) + 0.5 * float(strap_height),
            strap_height=float(strap_height),
            **kwargs,  # type: ignore[arg-type]
        )

    @property
    def has_vanes(self) -> bool:
        """True iff this grid physically has active mixing vanes."""
        if self.vane_angle_deg <= 0.0:
            return False
        if self.vane_drag_type.strip().lower() == "none":
            return False
        return self.eps_vane > 0.0 or (
            self.vane_blade_area is not None
            and self.vane_blade_area > 0.0
            and self.vanes_per_subchannel > 0.0
        )

    @property
    def effective_blockage(self) -> float:
        """Effective blockage ratio used in geometric/Rehme/YHL correlations."""
        lm = self.loss_model.lower()
        if lm == "detailed_geometric":
            return min(
                0.85,
                max(
                    0.0,
                    self.eps_strap
                    + self.eps_spring
                    + self.eps_dimple
                    + self.eps_weld_up
                    + self.eps_weld_down
                    + self.effective_vane_eps,
                ),
            )
        if lm in ("chun_oh_in", "in_2002_vane"):
            return min(
                0.85,
                max(
                    0.0,
                    self.eps_strap
                    + self.eps_spring
                    + self.eps_dimple
                    + self.eps_weld_up
                    + self.eps_weld_down,
                ),
            )
        return self.blockage_ratio

    @property
    def effective_vane_eps(self) -> float:
        """Projected blockage of the mixing vanes (strictly 0.0 when the grid has no vanes)."""
        if not self.has_vanes:
            return 0.0
        return max(self.eps_vane, 0.0)

    @property
    def effective_vane_force_0(self) -> float:
        """Dimensionless target lateral deflection ratio C_vane,0 = v_vane / u_ax at grid exit."""
        if self.vane_pattern.strip().lower() == "none" or not self.has_vanes:
            return 0.0
        if self.vane_force_strength > 0.0:
            return self.vane_force_strength
        if self.mixing_decay_model.strip().lower() == "angle_dependent":
            sfi0, _ = angle_dependent_sfi_params(
                self.vane_angle_deg, self.effective_blockage, True
            )
            ev = self.effective_vane_eps
            return float(sfi0 * (ev / 0.14)) if ev > 0.0 else float(sfi0)
        theta = math.radians(self.vane_angle_deg)
        return 2.0 * self.effective_vane_eps * math.sin(theta) * math.cos(theta)


@dataclass(frozen=True)
class GridPlacement:
    """Resolved axial placement of a grid on the non-uniform mesh."""

    grid_index: int
    cell_index: int
    z_bottom: float
    z_top: float


@dataclass(frozen=True)
class GridCellSpan:
    """Resolved axial placement of a grid/blockage across 1 or more contiguous cells."""

    item_index: int
    cell_start: int
    cell_end: int  # inclusive
    z_bottom: float
    z_top: float


@dataclass(frozen=True)
class LocalAxialBlockageSpec:
    """Localized axial blockage in a fuel assembly type (debris, ballooning, deformation).

    Models partial flow area obstruction (`blockage_ratio` in `(0, 0.95)`) over an axial
    interval `[z_center - length/2, z_center + length/2]`, applied to the entire assembly
    (`subchannels=()`) or to specific local subchannels `((iy, ix), ...)`.
    """

    z_center: float
    length: float = 0.040
    blockage_ratio: float = 0.30
    k_loss_override: float | None = None
    subchannels: tuple[tuple[int, int], ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if not math.isfinite(self.z_center) or self.z_center < 0.0:
            raise ValueError(f"LocalAxialBlockageSpec.z_center must be >= 0, got {self.z_center}.")
        if not math.isfinite(self.length) or self.length <= 0.0:
            raise ValueError(f"LocalAxialBlockageSpec.length must be > 0, got {self.length}.")
        if not math.isfinite(self.blockage_ratio) or not (0.0 < self.blockage_ratio < 0.95):
            raise ValueError(
                "LocalAxialBlockageSpec.blockage_ratio must be in (0, 0.95), "
                f"got {self.blockage_ratio}."
            )
        if self.k_loss_override is not None and (
            not math.isfinite(self.k_loss_override) or self.k_loss_override < 0.0
        ):
            raise ValueError(
                "LocalAxialBlockageSpec.k_loss_override must be finite and >= 0, "
                f"got {self.k_loss_override}."
            )
        for coord in self.subchannels:
            if len(coord) != 2 or coord[0] < 0 or coord[1] < 0:
                raise ValueError(
                    f"Invalid subchannel coordinate in LocalAxialBlockageSpec: {coord!r}."
                )

    @property
    def effective_k_loss(self) -> float:
        """Localized loss coefficient K (Idelchik/Borda-Carnot or explicit override)."""
        if self.k_loss_override is not None:
            return float(self.k_loss_override)
        return float(blockage_loss_coefficient(self.blockage_ratio))


def build_grid_aligned_z_nodes(
    height: float,
    n_z: int,
    spacer_grids: Sequence[SpacerGridSpec],
    *,
    edge_snap_tol: float = 5.0e-3,
) -> tuple[NDArray[np.float64], tuple[GridPlacement, ...]]:
    """Build axial mesh `z_nodes` aligned to the bottom and top faces of each grid.

    Without grids (`spacer_grids` empty), returns a uniform mesh with exactly `n_z` volumes.
    With grids, each grid occupies exactly 1 axial volume `[z_bottom, z_top]`, and each free
    span is subdivided proportionally to `dz_target = height / n_z`.
    """
    if height <= 0.0 or not math.isfinite(height):
        raise ValueError(f"height must be positive and finite, got {height}.")
    if n_z < 1:
        raise ValueError(f"n_z must be >= 1, got {n_z}.")

    if not spacer_grids:
        return np.linspace(0.0, height, n_z + 1, dtype=np.float64), ()

    intervals: list[tuple[int, float, float]] = []
    for orig_idx, grid in enumerate(spacer_grids):
        if grid.z_center < 0.0 or grid.z_center > height:
            raise ValueError(
                f"Grid #{orig_idx} with z_center={grid.z_center:.4f} m is outside the active height "
                f"[0, {height:.4f}] m."
            )
        z_bot = max(0.0, grid.z_center - 0.5 * grid.strap_height)
        z_top = min(height, grid.z_center + 0.5 * grid.strap_height)

        if 0.0 < z_bot < edge_snap_tol:
            z_bot = 0.0
            z_top = min(height, max(z_top, grid.strap_height))
        if 0.0 < height - z_top < edge_snap_tol:
            z_top = height
            z_bot = max(0.0, min(z_bot, height - grid.strap_height))

        if z_top - z_bot <= 1.0e-6:
            raise ValueError(
                f"Grid #{orig_idx} produced a degenerate axial interval [{z_bot}, {z_top}]."
            )
        intervals.append((orig_idx, z_bot, z_top))

    intervals.sort(key=lambda item: (item[1], item[2]))

    # Validate no overlap between consecutive grids
    cleaned: list[tuple[int, float, float]] = []
    for k, (orig_idx, z_bot, z_top) in enumerate(intervals):
        if k > 0:
            prev_orig, _, prev_top = cleaned[-1]
            if z_bot < prev_top - 1.0e-9:
                raise ValueError(
                    f"Axial overlap detected between grids #{prev_orig} "
                    f"(z_top={prev_top:.4f} m) and #{orig_idx} (z_bottom={z_bot:.4f} m)."
                )
            if abs(z_bot - prev_top) <= 1.0e-9:
                z_bot = prev_top
        cleaned.append((orig_idx, z_bot, z_top))

    dz_target = height / float(n_z)
    nodes: list[float] = [0.0]
    placements: list[GridPlacement] = []
    cursor = 0.0

    for orig_idx, z_bot, z_top in cleaned:
        span_before = z_bot - cursor
        if span_before > 1.0e-9:
            n_span = max(1, int(round(span_before / dz_target)))
            for s in range(1, n_span + 1):
                nodes.append(cursor + span_before * (s / n_span))
            cursor = z_bot

        cell_idx = len(nodes) - 1
        nodes.append(z_top)
        placements.append(
            GridPlacement(
                grid_index=orig_idx,
                cell_index=cell_idx,
                z_bottom=z_bot,
                z_top=z_top,
            )
        )
        cursor = z_top

    span_after = height - cursor
    if span_after > 1.0e-9:
        n_span = max(1, int(round(span_after / dz_target)))
        for s in range(1, n_span + 1):
            nodes.append(cursor + span_after * (s / n_span))
    nodes[-1] = height

    z_nodes = np.asarray(nodes, dtype=np.float64)
    return z_nodes, tuple(placements)


def _infer_square_side(n_ch: int, n_rods: int | None) -> int | None:
    if n_rods is not None:
        side = n_rods + 1
        if side * side == n_ch:
            return side
        return None
    side_est = int(round(math.sqrt(n_ch)))
    if side_est * side_est == n_ch:
        return side_est
    return None


def _channel_type_labels(n_ch: int, n_rods: int | None) -> list[str]:
    side = _infer_square_side(n_ch, n_rods)
    if side is None:
        return ["interior"] * n_ch
    labels: list[str] = []
    for iy in range(side):
        is_y = iy == 0 or iy == side - 1
        for ix in range(side):
            is_x = ix == 0 or ix == side - 1
            if is_x and is_y:
                labels.append("corner")
            elif is_x or is_y:
                labels.append("edge")
            else:
                labels.append("interior")
    return labels


def build_vane_pattern(
    geom: SubchannelGeometry,
    pattern: str,
    *,
    n_rods: int | None = None,
    custom: Sequence[float] | None = None,
) -> NDArray[np.float64]:
    """Generate the per-gap vane orientation sign/weight vector `(n_gap,)`."""
    n_gap = geom.n_gap
    key = pattern.strip().lower()
    if key == "none" or n_gap == 0:
        return np.zeros(n_gap, dtype=np.float64)

    if key == "custom":
        if custom is None:
            raise ValueError("pattern='custom' requires vector `custom` of length n_gap.")
        arr = np.asarray(custom, dtype=np.float64).ravel()
        if arr.shape != (n_gap,):
            raise ValueError(
                f"vane_pattern_custom must have length {n_gap}, got {arr.shape[0]}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("vane_pattern_custom contains non-finite values.")
        return np.ascontiguousarray(arr, dtype=np.float64)

    side = _infer_square_side(geom.n_ch, n_rods)
    if side is None:
        raise ValueError(
            f"Canonical pattern '{pattern}' requires a square bundle; use 'custom' for general graphs."
        )

    out = np.zeros(n_gap, dtype=np.float64)
    for g in range(n_gap):
        i = int(geom.gap_from[g])
        j = int(geom.gap_to[g])
        iy_i, ix_i = divmod(i, side)
        iy_j, ix_j = divmod(j, side)

        if iy_i == iy_j and ix_j == ix_i + 1:
            # Horizontal gap (ix -> ix + 1)
            if key == "uniform_x":
                out[g] = 1.0
            elif key == "checkerboard_swirl" and 0 < iy_i < side - 1:
                out[g] = 1.0 if ((ix_i + iy_i) % 2 == 0) else -1.0
        elif ix_i == ix_j and iy_j == iy_i + 1:
            # Vertical gap (iy -> iy + 1)
            if key == "uniform_y":
                out[g] = 1.0
            elif key == "checkerboard_swirl" and 0 < ix_i < side - 1:
                out[g] = -1.0 if ((ix_i + iy_i) % 2 == 0) else 1.0

    return out


def project_divergence_free_swirl(
    geom: SubchannelGeometry,
    vane_coeff: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Project `vane_coeff(n_z, n_gap) * gap_width` onto the divergence-free subspace `ker(B)`.

    Supports graphs with multiple disconnected components (e.g., active core + bypass channel),
    pinning exactly one reference node in each connected component with active vanes.
    """
    n_z, n_gap = vane_coeff.shape
    if n_gap == 0 or geom.n_ch <= 1 or not np.any(vane_coeff != 0.0):
        return np.zeros((n_z, n_gap), dtype=np.float64)

    flux_s = vane_coeff * geom.gap_width[None, :]
    n_ch = geom.n_ch
    rows = np.concatenate([geom.gap_from, geom.gap_to]).astype(np.int32)
    cols = np.concatenate([np.arange(n_gap, dtype=np.int32), np.arange(n_gap, dtype=np.int32)])
    vals = np.concatenate([np.ones(n_gap, dtype=np.float64), -np.ones(n_gap, dtype=np.float64)])
    inc = csc_matrix((vals, (rows, cols)), shape=(n_ch, n_gap))

    # Identify connected components (avoids singularity if isolated channels such as bypass exist)
    visited = np.zeros(n_ch, dtype=np.bool_)
    div = inc @ flux_s.T  # shape (n_ch, n_z)
    phi = np.zeros((n_ch, n_z), dtype=np.float64)
    lap = (inc @ inc.T).tocsc()

    for seed in range(n_ch):
        if visited[seed]:
            continue
        if geom.ch_gap_ptr[seed] == geom.ch_gap_ptr[seed + 1]:
            visited[seed] = True
            continue
        comp: list[int] = [seed]
        visited[seed] = True
        head = 0
        while head < len(comp):
            u = comp[head]
            head += 1
            for idx in range(int(geom.ch_gap_ptr[u]), int(geom.ch_gap_ptr[u + 1])):
                g = int(geom.ch_gap_indices[idx])
                ii = int(geom.gap_from[g])
                jj = int(geom.gap_to[g])
                nb = jj if u == ii else ii
                if not visited[nb]:
                    visited[nb] = True
                    comp.append(nb)
        if len(comp) <= 1:
            continue
        comp_arr = np.asarray(comp, dtype=np.int32)
        if not np.any(div[comp_arr, :] != 0.0):
            continue
        free_nodes = comp_arr[1:]
        lap_sub = lap[free_nodes, :][:, free_nodes].tocsc()
        lu = splu(lap_sub)
        phi[free_nodes, :] = lu.solve(div[free_nodes, :])

    grad_phi = inc.T @ phi  # shape (n_gap, n_z)
    swirl = flux_s - grad_phi.T
    return np.ascontiguousarray(swirl, dtype=np.float64)


def _resolve_channel_vector(
    base_scalar: float,
    n_ch: int,
    ch_labels: Sequence[str],
    factors_map: Mapping[str, float],
    per_channel: Sequence[float] | None,
) -> NDArray[np.float64]:
    if per_channel is not None:
        arr = np.asarray(per_channel, dtype=np.float64).ravel()
        if arr.shape != (n_ch,):
            raise ValueError(
                f"per_channel_values must have length {n_ch}, got {arr.shape[0]}."
            )
        return arr
    out = np.full(n_ch, base_scalar, dtype=np.float64)
    if factors_map:
        for i, lbl in enumerate(ch_labels):
            out[i] *= float(factors_map.get(lbl, 1.0))
    return out


def _effective_delta_beta_0(
    grid: SpacerGridSpec,
    eps_mean: float,
    ev_mean: float,
) -> float:
    """Initial post-grid turbulent mixing increment Delta_beta_0 respecting vane presence and geometry."""
    mdm = grid.mixing_decay_model.strip().lower()
    if mdm == "angle_dependent":
        if not grid.has_vanes:
            if grid.delta_beta_mv > 0.0:
                return float(grid.delta_beta_mv)
            return float(0.045 * max(eps_mean, 0.0) * max(eps_mean, 0.0))
        if grid.delta_beta_mv > 0.0:
            return float(grid.delta_beta_mv)
        sfi0, _ = angle_dependent_sfi_params(grid.vane_angle_deg, eps_mean, True)
        return float(0.08 * sfi0 * (max(ev_mean, 0.01) / 0.14))
    return float(max(grid.delta_beta_mv, 0.0))


def _effective_vane_decay_length_dh(grid: SpacerGridSpec) -> float:
    """Effective far-field secondary-flow decay length [D_h]."""
    if grid.mixing_decay_model.strip().lower() == "angle_dependent":
        _, k_dec = angle_dependent_sfi_params(
            grid.vane_angle_deg, grid.effective_blockage, grid.has_vanes
        )
        return 1.0 / max(float(k_dec), 1.0e-6)
    return float(grid.decay_length_vane_dh)


def _mixing_decay_factor(
    grid: SpacerGridSpec,
    dz_down: float,
    dhg: float,
    *,
    yang_chung: Any | None = None,
) -> float:
    """Dimensionless post-grid turbulent mixing axial decay factor."""
    mdm = grid.mixing_decay_model.strip().lower()
    z_dh = max(dz_down, 0.0) / max(dhg, 1.0e-6)
    if mdm == "yang_chung_1996":
        yc = (
            yang_chung
            if yang_chung is not None
            else SpacerGridDatabase.load(grid.grids_db_path).yang_chung
        )
        return math.exp(-yc.decay_rate * (z_dh + yc.z_offset_dh))
    if dz_down <= 0.0:
        return 1.0
    if mdm == "angle_dependent":
        _, k_dec = angle_dependent_sfi_params(
            grid.vane_angle_deg, grid.effective_blockage, grid.has_vanes
        )
        return math.exp(-float(k_dec) * z_dh)
    if mdm == "exponential":
        return math.exp(-z_dh / grid.decay_length_mix_dh)
    mix_fn = ModelRegistry.get_kernel("spacer_grid_mixing", mdm)
    return float(
        mix_fn(
            dz_down,
            max(dhg, 1.0e-6),
            grid.decay_length_mix_dh,
            grid.vane_decay_near_weight,
            grid.decay_length_vane_near_dh,
        )
    )


def _mixing_decay_factor_vec(
    grid: SpacerGridSpec,
    dz_down: float,
    dh_gap_safe: NDArray[np.float64],
    *,
    yang_chung: Any | None = None,
) -> NDArray[np.float64]:
    """Vectorized version of the post-grid turbulent mixing decay factor."""
    mdm = grid.mixing_decay_model.strip().lower()
    z_dh = max(dz_down, 0.0) / dh_gap_safe
    if mdm == "yang_chung_1996":
        yc = (
            yang_chung
            if yang_chung is not None
            else SpacerGridDatabase.load(grid.grids_db_path).yang_chung
        )
        return np.exp(-yc.decay_rate * (z_dh + yc.z_offset_dh))
    if dz_down <= 0.0:
        return np.ones_like(dh_gap_safe)
    if mdm == "angle_dependent":
        _, k_dec = angle_dependent_sfi_params(
            grid.vane_angle_deg, grid.effective_blockage, grid.has_vanes
        )
        return np.exp(-float(k_dec) * z_dh)
    if mdm == "exponential":
        return np.exp(-z_dh / grid.decay_length_mix_dh)
    mix_fn = ModelRegistry.get_kernel("spacer_grid_mixing", mdm)
    return np.array(
        [
            float(
                mix_fn(
                    dz_down,
                    float(dhg),
                    grid.decay_length_mix_dh,
                    grid.vane_decay_near_weight,
                    grid.decay_length_vane_near_dh,
                )
            )
            for dhg in dh_gap_safe
        ],
        dtype=np.float64,
    )


def _vane_decay_factor_vec(
    grid: SpacerGridSpec,
    dz_down: float,
    dh_gap_safe: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Vectorized 1- or 2-scale decay of secondary flow."""
    if dz_down <= 0.0:
        return np.ones_like(dh_gap_safe)
    z_dh = dz_down / dh_gap_safe
    l_far = _effective_vane_decay_length_dh(grid)
    f_far = np.exp(-z_dh / l_far)
    w_near = grid.vane_decay_near_weight
    if w_near > 0.0:
        f_near = np.exp(-z_dh / grid.decay_length_vane_near_dh)
        return w_near * f_near + (1.0 - w_near) * f_far
    return f_far


def _compute_subchannel_blockages(
    grid: SpacerGridSpec,
    geom: SubchannelGeometry,
    scale_vec: NDArray[np.float64],
    active_mask: NDArray[np.bool_] | None = None,
    *,
    n_rods: int | None = None,
    pitch: float | None = None,
    wall_distance: float | None = None,
    boundary_condition: str = "wall",
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    bool,
]:
    """Compute exact per-subchannel component blockages and wetted-area ratios from grid dimensions.

    Returns `(es, esp, ed, ewu, ewd, ev, eps_struct, eps_total, af_ratio, used_exact_strap)`.
    """
    n_ch = geom.n_ch
    db = SpacerGridDatabase.load(grid.grids_db_path)
    side = _infer_square_side(n_ch, n_rods) if pitch is not None else None
    w_dist_eff = (
        (0.5 * pitch if wall_distance is None else float(wall_distance))
        if pitch is not None
        else 0.0
    )
    bc_is_wall = boundary_condition.strip().lower() == "wall"
    t_ref_default = float(db.get_template("uniform_mv_default").fields.get("strap_thickness", 0.45e-3))

    es_vec = np.zeros(n_ch, dtype=np.float64)
    esp_vec = np.zeros(n_ch, dtype=np.float64)
    ed_vec = np.zeros(n_ch, dtype=np.float64)
    ewu_vec = np.zeros(n_ch, dtype=np.float64)
    ewd_vec = np.zeros(n_ch, dtype=np.float64)
    ev_vec = np.zeros(n_ch, dtype=np.float64)
    eps_struct_vec = np.zeros(n_ch, dtype=np.float64)
    eps_total_vec = np.zeros(n_ch, dtype=np.float64)
    af_ratio_vec = np.zeros(n_ch, dtype=np.float64)

    has_vanes = grid.has_vanes
    sin_theta = math.sin(math.radians(grid.vane_angle_deg)) if has_vanes else 0.0
    used_exact_strap = bool(grid.strap_thickness is not None and side is not None and pitch is not None)

    for i in range(n_ch):
        if active_mask is not None and not active_mask[i]:
            continue
        sc = max(float(scale_vec[i]), 0.0)
        if sc <= 0.0:
            continue
        a0 = max(float(geom.area[i]), 1.0e-12)

        is_x_edge = False
        is_y_edge = False
        if used_exact_strap and grid.strap_thickness is not None and side is not None and pitch is not None:
            iy, ix = divmod(i, side)
            is_x_edge = ix == 0 or ix == side - 1
            is_y_edge = iy == 0 or iy == side - 1
            dx_i = w_dist_eff if is_x_edge else pitch
            dy_i = w_dist_eff if is_y_edge else pitch
            ts = grid.strap_thickness
            ts_x = 0.5 * ts if (is_y_edge and not bc_is_wall) else ts
            ts_y = 0.5 * ts if (is_x_edge and not bc_is_wall) else ts
            a_strap_i = max(dx_i * ts_x + dy_i * ts_y - ts_x * ts_y, 0.0)
            es = min((a_strap_i / a0) * sc, 0.60)
            n_faces_x = 1.0 if is_y_edge else 2.0
            n_faces_y = 1.0 if is_x_edge else 2.0
            af_i = (
                n_faces_x * max(dx_i - ts_y, 0.0) + n_faces_y * max(dy_i - ts_x, 0.0)
            ) * grid.strap_height
            af_ratio = (af_i / a0) * sc
        else:
            es = min(grid.eps_strap * sc, 0.60)
            t_eff = grid.strap_thickness if grid.strap_thickness is not None else t_ref_default
            af_ratio = es * (2.0 * grid.strap_height / max(t_eff, 1.0e-6))

        if grid.wetted_area_ratio is not None:
            af_ratio = float(grid.wetted_area_ratio) * sc

        esp = min(grid.eps_spring * sc, 0.30)
        ed = min(grid.eps_dimple * sc, 0.25)
        ewu = min(grid.eps_weld_up * sc, 0.15)
        ewd = min(grid.eps_weld_down * sc, 0.15)
        eps_struct = min(0.85, es + esp + ed + ewu + ewd)

        if not has_vanes:
            ev = 0.0
        elif grid.vane_blade_area is not None and grid.vanes_per_subchannel > 0.0 and sin_theta > 0.0:
            vane_scale = (0.5 if (is_x_edge and not bc_is_wall) else 1.0) * (
                0.5 if (is_y_edge and not bc_is_wall) else 1.0
            )
            a_vane_proj = vane_scale * grid.vanes_per_subchannel * grid.vane_blade_area * sin_theta
            ev = min((a_vane_proj / a0) * sc, 0.60)
        else:
            ev = min(grid.effective_vane_eps * sc, 0.60)

        es_vec[i] = es
        esp_vec[i] = esp
        ed_vec[i] = ed
        ewu_vec[i] = ewu
        ewd_vec[i] = ewd
        ev_vec[i] = ev
        eps_struct_vec[i] = eps_struct
        eps_total_vec[i] = min(0.89, eps_struct + ev)
        af_ratio_vec[i] = af_ratio

    return (
        es_vec,
        esp_vec,
        ed_vec,
        ewu_vec,
        ewd_vec,
        ev_vec,
        eps_struct_vec,
        eps_total_vec,
        af_ratio_vec,
        used_exact_strap,
    )


def _compile_dynamic_grid_params(
    grid: SpacerGridSpec,
    geom: SubchannelGeometry,
    scale_vec: NDArray[np.float64],
    active_mask: NDArray[np.bool_] | None = None,
    *,
    n_rods: int | None = None,
    pitch: float | None = None,
    wall_distance: float | None = None,
    boundary_condition: str = "wall",
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compile per-subchannel SoA parameters for dynamic Re-dependent loss models.

    Supports `chun_oh_in` (modes 0.0 / 1.0), `cigarini_donne` (mode 2.0),
    `ctf_paik` (mode 3.0), and `in_2002_vane` (mode 4.0).
    Returns `(params_ch[n_ch, 10], eps_vec[n_ch], vane_eps_vec[n_ch])`.
    """
    n_ch = geom.n_ch
    lm = grid.loss_model.strip().lower()
    db = SpacerGridDatabase.load(grid.grids_db_path)
    co = db.chun_oh

    (
        es_vec,
        esp_vec,
        ed_vec,
        ewu_vec,
        ewd_vec,
        ev_vec,
        eps_struct_vec,
        eps_total_vec,
        af_ratio_vec,
        used_exact_strap,
    ) = _compute_subchannel_blockages(
        grid,
        geom,
        scale_vec,
        active_mask=active_mask,
        n_rods=n_rods,
        pitch=pitch,
        wall_distance=wall_distance,
        boundary_condition=boundary_condition,
    )

    params_ch = np.zeros((n_ch, N_CHUN_OH_PARAMS), dtype=np.float64)

    if lm in ("cigarini_donne", "ctf_paik"):
        mode_code = 2.0 if lm == "cigarini_donne" else 3.0
        eps_use = (
            eps_total_vec
            if used_exact_strap
            else np.clip(grid.blockage_ratio * np.maximum(scale_vec, 0.0), 0.0, 0.89)
        )
        for i in range(n_ch):
            if active_mask is not None and not active_mask[i]:
                eps_use[i] = 0.0
                continue
            if eps_use[i] <= 0.0:
                continue
            params_ch[i, 0] = 1.0
            params_ch[i, 1] = grid.strap_height
            params_ch[i, 2] = float(eps_use[i])
            params_ch[i, 4] = mode_code
        return params_ch, eps_use, ev_vec

    if lm == "in_2002_vane":
        theta_rad = math.radians(grid.vane_angle_deg) if grid.has_vanes else 0.0
        eps_use = (
            eps_struct_vec
            if (used_exact_strap or float(np.max(eps_struct_vec)) > 0.0)
            else np.clip(grid.blockage_ratio * np.maximum(scale_vec, 0.0), 0.0, 0.85)
        )
        for i in range(n_ch):
            if active_mask is not None and not active_mask[i]:
                eps_use[i] = 0.0
                continue
            if eps_use[i] <= 0.0 and ev_vec[i] <= 0.0:
                continue
            params_ch[i, 0] = 1.0
            params_ch[i, 1] = grid.strap_height
            params_ch[i, 2] = float(eps_use[i])
            params_ch[i, 4] = 4.0
            params_ch[i, 5] = float(ev_vec[i])
            params_ch[i, 6] = theta_rad
        return params_ch, eps_use, ev_vec

    # Default: chun_oh_in (modes 0.0 / 1.0)
    cd_strap = db.drag_coeff("strap", grid.strap_shape)
    cd_spring = db.drag_coeff("spring", grid.spring_shape)
    cd_dimple = db.drag_coeff("dimple", grid.dimple_shape)
    cd_weld_up = db.drag_coeff("weld", "upstream")
    cd_weld_dn = db.drag_coeff("weld", "downstream")
    cd_vane = (
        0.0
        if not grid.has_vanes
        else (
            float(grid.cd_vane_override)
            if grid.cd_vane_override is not None
            else db.drag_coeff("mixing_vane", grid.vane_drag_type)
        )
    )
    form_mode_in_re = 1.0 if grid.chun_oh_form_mode.strip().lower() == "in_reynolds" else 0.0

    def _comp_term(cd: float, eps: float) -> float:
        return cd * eps / ((1.0 - eps) * (1.0 - eps)) if eps > 0.0 else 0.0

    for i in range(n_ch):
        if active_mask is not None and not active_mask[i]:
            continue
        if max(float(scale_vec[i]), 0.0) <= 0.0:
            continue
        es = float(es_vec[i])
        esp = float(esp_vec[i])
        ed = float(ed_vec[i])
        ewu = float(ewu_vec[i])
        ewd = float(ewd_vec[i])
        ev = float(ev_vec[i])
        eps_tot = float(eps_struct_vec[i])

        k_form_static = (
            _comp_term(cd_strap, es)
            + _comp_term(cd_spring, esp)
            + _comp_term(cd_dimple, ed)
            + _comp_term(cd_weld_up, ewu)
            + _comp_term(cd_weld_dn, ewd)
        )
        k_form_vane = cd_vane * ev

        params_ch[i, 0] = 1.0
        params_ch[i, 1] = grid.strap_height
        params_ch[i, 2] = eps_tot
        params_ch[i, 3] = k_form_static
        params_ch[i, 4] = form_mode_in_re
        params_ch[i, 5] = float(af_ratio_vec[i])
        params_ch[i, 6] = k_form_vane
        params_ch[i, 7] = co.re_l_crit
        params_ch[i, 8] = co.in_cd_a
        params_ch[i, 9] = co.in_cd_b

    return params_ch, eps_struct_vec, ev_vec


def _compile_grid_loss_for_channels(
    grid: SpacerGridSpec,
    geom: SubchannelGeometry,
    ch_labels: Sequence[str],
    factors_map: Mapping[str, float],
    *,
    active_mask: NDArray[np.bool_] | None = None,
    n_rods: int | None = None,
    pitch: float | None = None,
    wall_distance: float | None = None,
    boundary_condition: str = "wall",
) -> tuple[
    NDArray[np.float64],
    str | None,
    NDArray[np.float64] | None,
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Compile any registered `spacer_grid_loss` model (built-in or drop-in) per subchannel.

    Returns `(k_static[n_ch], dyn_model_name_or_None, dyn_params[n_ch, 10]_or_None, eps_vec, vane_ev_vec)`.
    """
    n_ch = geom.n_ch
    lm = grid.loss_model.strip().lower()
    meta = ModelRegistry.get_metadata("spacer_grid_loss", lm)
    re_dependent = bool(meta.get_extra("re_dependent", False))
    kernel = meta.kernel

    k_static: NDArray[np.float64] = np.zeros(n_ch, dtype=np.float64)
    params_ch: NDArray[np.float64] = np.zeros((n_ch, N_CHUN_OH_PARAMS), dtype=np.float64)
    eps_vec: NDArray[np.float64]
    vane_ev_vec: NDArray[np.float64]

    if lm == "direct":
        k_vec = _resolve_channel_vector(
            grid.k_loss, n_ch, ch_labels, factors_map, grid.per_channel_values
        )
        eps_vec = np.full(n_ch, grid.effective_blockage, dtype=np.float64)
        vane_ev_vec = np.full(n_ch, grid.effective_vane_eps, dtype=np.float64)
        for i in range(n_ch):
            if active_mask is not None and not active_mask[i]:
                eps_vec[i] = 0.0
                vane_ev_vec[i] = 0.0
                continue
            kv = max(float(k_vec[i]), 0.0)
            k_static[i] = float(
                kernel(0.0, 0.0, float(geom.dh[i]), 1.0, grid.strap_height, float(eps_vec[i]), kv, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            )
        return k_static, None, None, eps_vec, vane_ev_vec

    if lm == "chun_oh_in":
        scale_vec = _resolve_channel_vector(
            1.0, n_ch, ch_labels, factors_map, grid.per_channel_values
        )
        params_ch, eps_vec, vane_ev_vec = _compile_dynamic_grid_params(
            grid,
            geom,
            scale_vec,
            active_mask=active_mask,
            n_rods=n_rods,
            pitch=pitch,
            wall_distance=wall_distance,
            boundary_condition=boundary_condition,
        )
        return k_static, lm, params_ch, eps_vec, vane_ev_vec

    if lm == "in_2002_vane":
        scale_vec = _resolve_channel_vector(
            1.0, n_ch, ch_labels, factors_map, grid.per_channel_values
        )
        params_ch, eps_vec, vane_ev_vec = _compile_dynamic_grid_params(
            grid,
            geom,
            scale_vec,
            active_mask=active_mask,
            n_rods=n_rods,
            pitch=pitch,
            wall_distance=wall_distance,
            boundary_condition=boundary_condition,
        )
        return k_static, lm, params_ch, eps_vec, vane_ev_vec

    if lm == "detailed_geometric":
        scale_vec = _resolve_channel_vector(
            1.0, n_ch, ch_labels, factors_map, grid.per_channel_values
        )
        (
            es_vec,
            esp_vec,
            ed_vec,
            ewu_vec,
            ewd_vec,
            vane_ev_vec,
            _,
            _,
            _,
            _,
        ) = _compute_subchannel_blockages(
            grid,
            geom,
            scale_vec,
            active_mask=active_mask,
            n_rods=n_rods,
            pitch=pitch,
            wall_distance=wall_distance,
            boundary_condition=boundary_condition,
        )
        eps_vec = np.zeros(n_ch, dtype=np.float64)
        for i in range(n_ch):
            if active_mask is not None and not active_mask[i]:
                continue
            es = float(es_vec[i])
            esp_all = min(float(esp_vec[i] + ed_vec[i] + ewu_vec[i] + ewd_vec[i]), 0.35)
            ev = min(float(vane_ev_vec[i]), 0.30)
            eps_vec[i] = min(0.85, es + esp_all + ev)
            k_static[i] = float(
                kernel(
                    0.0,
                    0.0,
                    float(geom.dh[i]),
                    1.0,
                    grid.strap_height,
                    float(eps_vec[i]),
                    es,
                    esp_all,
                    ev,
                    grid.f_strap,
                    grid.cd_strap,
                    grid.cd_spring,
                    grid.cd_vane,
                )
            )
        return k_static, None, None, eps_vec, vane_ev_vec

    # General path for `rehme`, `idelchik`, `cigarini_donne`, `ctf_paik`, AND any drop-in model!
    if grid.per_channel_values is not None:
        eps_vec = np.clip(
            _resolve_channel_vector(
                grid.blockage_ratio, n_ch, ch_labels, factors_map, grid.per_channel_values
            ),
            0.0,
            0.89,
        )
        vane_ev_vec = np.full(n_ch, grid.effective_vane_eps, dtype=np.float64)
        if active_mask is not None:
            eps_vec = np.asarray(np.where(active_mask, eps_vec, 0.0), dtype=np.float64)
            vane_ev_vec = np.asarray(np.where(active_mask, vane_ev_vec, 0.0), dtype=np.float64)
    else:
        scale_vec = _resolve_channel_vector(1.0, n_ch, ch_labels, factors_map, None)
        (
            _,
            _,
            _,
            _,
            _,
            vane_ev_vec,
            _,
            eps_total_vec,
            _,
            used_exact_strap,
        ) = _compute_subchannel_blockages(
            grid,
            geom,
            scale_vec,
            active_mask=active_mask,
            n_rods=n_rods,
            pitch=pitch,
            wall_distance=wall_distance,
            boundary_condition=boundary_condition,
        )
        if used_exact_strap:
            eps_vec = np.clip(eps_total_vec, 0.0, 0.89)
        else:
            eps_vec = np.clip(
                _resolve_channel_vector(grid.blockage_ratio, n_ch, ch_labels, factors_map, None),
                0.0,
                0.89,
            )
        if active_mask is not None:
            eps_vec = np.asarray(np.where(active_mask, eps_vec, 0.0), dtype=np.float64)
            vane_ev_vec = np.asarray(np.where(active_mask, vane_ev_vec, 0.0), dtype=np.float64)

    theta_rad = math.radians(grid.vane_angle_deg) if grid.has_vanes else 0.0
    for i in range(n_ch):
        if active_mask is not None and not active_mask[i]:
            continue
        eps_i = float(eps_vec[i])
        ev_i = float(vane_ev_vec[i])
        if re_dependent:
            if eps_i <= 0.0 and ev_i <= 0.0 and grid.k_loss <= 0.0:
                continue
            params_ch[i, 0] = 1.0
            params_ch[i, 1] = grid.strap_height
            params_ch[i, 2] = eps_i
            params_ch[i, 3] = grid.k_loss
            params_ch[i, 4] = grid.eps_spring
            params_ch[i, 5] = ev_i
            params_ch[i, 6] = theta_rad
            params_ch[i, 7] = grid.cd_strap
            params_ch[i, 8] = grid.cd_spring
            params_ch[i, 9] = grid.cd_vane
        else:
            k_static[i] = float(
                kernel(
                    0.0,
                    0.0,
                    float(geom.dh[i]),
                    1.0,
                    grid.strap_height,
                    eps_i,
                    grid.k_loss,
                    grid.eps_spring,
                    ev_i,
                    theta_rad,
                    grid.cd_strap,
                    grid.cd_spring,
                    grid.cd_vane,
                )
            )

    if re_dependent:
        return k_static, lm, params_ch, eps_vec, vane_ev_vec
    return k_static, None, None, eps_vec, vane_ev_vec


def compile_spacer_grids_into_geometry(
    geom: SubchannelGeometry,
    spacer_grids: Sequence[SpacerGridSpec],
    placements: Sequence[GridPlacement],
    *,
    n_rods: int | None = None,
    pitch: float | None = None,
    wall_distance: float | None = None,
    boundary_condition: str = "wall",
    decay_superposition: str = "max",
) -> SubchannelGeometry:
    """Compile `SpacerGridSpec` into contiguous SoA arrays inside a new `SubchannelGeometry`."""
    sup = decay_superposition.strip().lower()
    if sup not in VALID_DECAY_SUPERPOSITIONS:
        raise ValueError(
            f"Invalid decay_superposition: '{decay_superposition}'. "
            f"Use one of {sorted(VALID_DECAY_SUPERPOSITIONS)}."
        )

    if not spacer_grids:
        return geom

    n_z = geom.n_z
    n_ch = geom.n_ch
    n_gap = geom.n_gap
    z_mid = 0.5 * (geom.z_nodes[:-1] + geom.z_nodes[1:])
    ch_labels = _channel_type_labels(n_ch, n_rods)

    k_grid = geom.k_grid.copy()
    grid_rehme_eps2 = geom.grid_rehme_eps2.copy()
    grid_chun_oh_params = (
        geom.grid_chun_oh_params.copy()
        if geom.grid_chun_oh_params.shape[0] > 0
        else np.empty((0, 0, N_CHUN_OH_PARAMS), dtype=np.float64)
    )
    dyn_models: dict[str, NDArray[np.float64]] = {
        name: arr.copy() for name, arr in geom.grid_dynamic_models
    }
    beta_grid_add = np.zeros((n_z, n_gap), dtype=np.float64)
    vane_force_coeff = np.zeros((n_z, n_gap), dtype=np.float64)
    htc_grid_mult = np.ones((n_z, n_ch), dtype=np.float64)
    grid_tdc_eff = np.zeros((n_z, n_ch), dtype=np.float64)
    f_chf_grid_override = np.zeros((n_z, n_ch), dtype=np.float64)

    dh_gap = (
        0.5 * (geom.dh[geom.gap_from] + geom.dh[geom.gap_to])
        if n_gap > 0
        else np.empty(0, dtype=np.float64)
    )

    ordered = sorted(placements, key=lambda p: p.z_bottom)
    n_grids = len(ordered)

    grid_spacings = np.full(n_grids, 0.6604, dtype=np.float64)
    if n_grids >= 2:
        centers = [0.5 * (p.z_bottom + p.z_top) for p in ordered]
        for idx_g in range(n_grids):
            if idx_g == 0:
                grid_spacings[idx_g] = centers[1] - centers[0]
            elif idx_g == n_grids - 1:
                grid_spacings[idx_g] = centers[-1] - centers[-2]
            else:
                grid_spacings[idx_g] = 0.5 * (centers[idx_g + 1] - centers[idx_g - 1])

    vane_patterns: list[NDArray[np.float64]] = []
    blockage_per_grid: list[NDArray[np.float64]] = []
    vane_eps_per_grid: list[NDArray[np.float64]] = []

    for idx_g, plc in enumerate(ordered):
        grid = spacer_grids[plc.grid_index]
        factors_map = {k.strip().lower(): float(v) for k, v in grid.channel_type_factors}
        cell = plc.cell_index

        k_static, dyn_name, dyn_params, eps_vec, vane_ev_vec = _compile_grid_loss_for_channels(
            grid,
            geom,
            ch_labels,
            factors_map,
            n_rods=n_rods,
            pitch=pitch,
            wall_distance=wall_distance,
            boundary_condition=boundary_condition,
        )
        if dyn_name is None:
            k_grid[cell, :] += k_static
        else:
            assert dyn_params is not None
            arr = dyn_models.setdefault(
                dyn_name, np.zeros((n_z, n_ch, N_CHUN_OH_PARAMS), dtype=np.float64)
            )
            arr[cell, :, :] = dyn_params
            if dyn_name == "rehme":
                grid_rehme_eps2[cell, :] += eps_vec * eps_vec
            elif dyn_name == "chun_oh_in":
                if grid_chun_oh_params.shape[0] == 0:
                    grid_chun_oh_params = np.zeros((n_z, n_ch, N_CHUN_OH_PARAMS), dtype=np.float64)
                grid_chun_oh_params[cell, :, :] = dyn_params

        blockage_per_grid.append(eps_vec)
        vane_eps_per_grid.append(vane_ev_vec)
        vane_patterns.append(
            build_vane_pattern(
                geom,
                grid.vane_pattern,
                n_rods=n_rods,
                custom=grid.vane_pattern_custom,
            )
        )

        # CHF / TDC factor applied in the grid cell and downstream span up to the next grid
        if grid.tdc > 0.0 or grid.f_chf_override > 0.0:
            z_next = ordered[idx_g + 1].z_bottom if idx_g + 1 < n_grids else float(geom.z_nodes[-1])
            g_sp = max(0.10, min(float(grid_spacings[idx_g]), 1.50))
            tdc_eff_val = grid.tdc * ((0.6604 / g_sp) ** 0.8) if grid.tdc > 0.0 else 0.0

            for n in range(cell, n_z):
                if z_mid[n] > z_next + 1.0e-9:
                    break
                if grid.f_chf_override > 0.0:
                    f_chf_grid_override[n, :] = grid.f_chf_override
                elif tdc_eff_val > 0.0:
                    grid_tdc_eff[n, :] = max(float(grid_tdc_eff[n, 0]), tdc_eff_val)

    # Pre-cache Yang-Chung correlation parameters per grid (avoids DB lookup in inner loops)
    yang_chung_per_grid: list[Any] = [
        (
            SpacerGridDatabase.load(spacer_grids[plc.grid_index].grids_db_path).yang_chung
            if spacer_grids[plc.grid_index].mixing_decay_model.strip().lower() == "yang_chung_1996"
            else None
        )
        for plc in ordered
    ]

    # Downstream axial decay for turbulent mixing, vane force, and HTC (YHL)
    for n in range(n_z):
        zn = float(z_mid[n])
        upstream: list[int] = [
            idx_g
            for idx_g, plc in enumerate(ordered)
            if n >= plc.cell_index and zn >= plc.z_bottom - 1.0e-9
        ]
        if not upstream:
            continue

        active_indices = [upstream[-1]] if sup == "nearest" else upstream

        for idx_g in active_indices:
            plc = ordered[idx_g]
            grid = spacer_grids[plc.grid_index]
            yc_params = yang_chung_per_grid[idx_g]
            dz_down = max(0.0, zn - plc.z_top)

            # 1. HTC (Yao-Hochreiter-Leech)
            theta_rad = math.radians(grid.vane_angle_deg) if grid.has_vanes else 0.0
            eps_ch = blockage_per_grid[idx_g]
            ev_ch = vane_eps_per_grid[idx_g]
            for i in range(n_ch):
                mult_k = yhl_htc_multiplier(
                    dz_down,
                    float(geom.dh[i]),
                    float(eps_ch[i]),
                    float(ev_ch[i]),
                    theta_rad,
                )
                if sup == "sum":
                    htc_grid_mult[n, i] += mult_k - 1.0
                else:
                    htc_grid_mult[n, i] = max(float(htc_grid_mult[n, i]), mult_k)

            # 2. Turbulent mixing (beta_grid_add) and directed vane force (vane_force_coeff)
            db_0 = _effective_delta_beta_0(
                grid,
                float(np.mean(eps_ch)) if eps_ch.size > 0 else grid.effective_blockage,
                float(np.mean(ev_ch)) if ev_ch.size > 0 else grid.effective_vane_eps,
            )
            c_vane_0 = grid.effective_vane_force_0
            if n_gap > 0 and (db_0 > 0.0 or c_vane_0 > 0.0):
                pat = vane_patterns[idx_g]
                l_vane_eff = _effective_vane_decay_length_dh(grid)
                for g in range(n_gap):
                    dhg = max(float(dh_gap[g]), 1.0e-6)
                    if db_0 > 0.0:
                        db_k = db_0 * _mixing_decay_factor(
                            grid, dz_down, dhg, yang_chung=yc_params
                        )
                        if sup == "sum":
                            beta_grid_add[n, g] += db_k
                        else:
                            beta_grid_add[n, g] = max(float(beta_grid_add[n, g]), db_k)

                    if c_vane_0 > 0.0 and pat[g] != 0.0:
                        cv_k = (
                            float(pat[g])
                            * c_vane_0
                            * secondary_flow_decay_factor(
                                dz_down,
                                dhg,
                                l_vane_eff,
                                grid.vane_decay_near_weight,
                                grid.decay_length_vane_near_dh,
                            )
                        )
                        if sup == "sum":
                            vane_force_coeff[n, g] += cv_k
                        elif abs(cv_k) > abs(float(vane_force_coeff[n, g])):
                            vane_force_coeff[n, g] = cv_k

    vane_swirl_divfree = project_divergence_free_swirl(geom, vane_force_coeff)

    return SubchannelGeometry(
        z_nodes=geom.z_nodes,
        dz=geom.dz,
        area=geom.area,
        wetted_perim=geom.wetted_perim,
        heated_perim=geom.heated_perim,
        dh=geom.dh,
        gap_from=geom.gap_from,
        gap_to=geom.gap_to,
        gap_width=geom.gap_width,
        gap_length=geom.gap_length,
        ch_gap_ptr=geom.ch_gap_ptr,
        ch_gap_indices=geom.ch_gap_indices,
        ch_gap_sign=geom.ch_gap_sign,
        k_grid=k_grid,
        grid_rehme_eps2=grid_rehme_eps2,
        grid_chun_oh_params=grid_chun_oh_params,
        grid_dynamic_models=tuple((nm, ar) for nm, ar in sorted(dyn_models.items())),
        beta_grid_add=beta_grid_add,
        vane_force_coeff=vane_force_coeff,
        vane_swirl_divfree=vane_swirl_divfree,
        htc_grid_mult=htc_grid_mult,
        grid_tdc_eff=grid_tdc_eff,
        f_chf_grid_override=f_chf_grid_override,
        gap_k_mult=geom.gap_k_mult,
        gap_beta_mult=geom.gap_beta_mult,
        inlet_k_loss=geom.inlet_k_loss,
        outlet_k_loss=geom.outlet_k_loss,
        inlet_blocked=geom.inlet_blocked,
        outlet_blocked=geom.outlet_blocked,
        coarse_group=geom.coarse_group,
    )



def compile_core_spacer_grids(
    geom: SubchannelGeometry,
    spacer_grids: Sequence[SpacerGridSpec],
    placements: Sequence[GridPlacement],
    *,
    channel_active_mask: NDArray[np.bool_],
    channel_labels: Sequence[str],
    gap_active_mask: NDArray[np.bool_],
    gap_swirl_signs: NDArray[np.float64],
    decay_superposition: str = "max",
    compute_divfree_swirl: bool = False,
) -> SubchannelGeometry:
    """Compile spacer grids onto multi-scale core graphs (respecting bypass and coarse cells)."""
    sup = decay_superposition.strip().lower()
    if sup not in VALID_DECAY_SUPERPOSITIONS:
        raise ValueError(
            f"Invalid decay_superposition: '{decay_superposition}'. "
            f"Use one of {sorted(VALID_DECAY_SUPERPOSITIONS)}."
        )
    if not spacer_grids:
        return geom

    n_z = geom.n_z
    n_ch = geom.n_ch
    n_gap = geom.n_gap
    z_mid = 0.5 * (geom.z_nodes[:-1] + geom.z_nodes[1:])
    active_ch = np.asarray(channel_active_mask, dtype=np.bool_)
    active_gap = np.asarray(gap_active_mask, dtype=np.bool_)

    k_grid = geom.k_grid.copy()
    grid_rehme_eps2 = geom.grid_rehme_eps2.copy()
    grid_chun_oh_params = (
        geom.grid_chun_oh_params.copy()
        if geom.grid_chun_oh_params.shape[0] > 0
        else np.empty((0, 0, N_CHUN_OH_PARAMS), dtype=np.float64)
    )
    dyn_models: dict[str, NDArray[np.float64]] = {
        name: arr.copy() for name, arr in geom.grid_dynamic_models
    }
    beta_grid_add = np.zeros((n_z, n_gap), dtype=np.float64)
    vane_force_coeff = np.zeros((n_z, n_gap), dtype=np.float64)
    htc_grid_mult = np.ones((n_z, n_ch), dtype=np.float64)
    grid_tdc_eff = np.zeros((n_z, n_ch), dtype=np.float64)
    f_chf_grid_override = np.zeros((n_z, n_ch), dtype=np.float64)

    dh_gap = (
        0.5 * (geom.dh[geom.gap_from] + geom.dh[geom.gap_to])
        if n_gap > 0
        else np.empty(0, dtype=np.float64)
    )

    ordered = sorted(placements, key=lambda p: p.z_bottom)
    n_grids = len(ordered)
    grid_spacings = np.full(n_grids, 0.6604, dtype=np.float64)
    if n_grids >= 2:
        centers = [0.5 * (p.z_bottom + p.z_top) for p in ordered]
        for idx_g in range(n_grids):
            if idx_g == 0:
                grid_spacings[idx_g] = centers[1] - centers[0]
            elif idx_g == n_grids - 1:
                grid_spacings[idx_g] = centers[-1] - centers[-2]
            else:
                grid_spacings[idx_g] = 0.5 * (centers[idx_g + 1] - centers[idx_g - 1])

    vane_patterns: list[NDArray[np.float64]] = []
    blockage_per_grid: list[NDArray[np.float64]] = []
    vane_eps_per_grid: list[NDArray[np.float64]] = []

    for idx_g, plc in enumerate(ordered):
        grid = spacer_grids[plc.grid_index]
        factors_map = {k.strip().lower(): float(v) for k, v in grid.channel_type_factors}
        cell = plc.cell_index

        k_static, dyn_name, dyn_params, eps_vec, vane_ev_vec = _compile_grid_loss_for_channels(
            grid,
            geom,
            channel_labels,
            factors_map,
            active_mask=active_ch,
        )
        if dyn_name is None:
            k_grid[cell, :] += k_static
        else:
            assert dyn_params is not None
            arr = dyn_models.setdefault(
                dyn_name, np.zeros((n_z, n_ch, N_CHUN_OH_PARAMS), dtype=np.float64)
            )
            arr[cell, :, :] = dyn_params
            if dyn_name == "rehme":
                grid_rehme_eps2[cell, :] += eps_vec * eps_vec
            elif dyn_name == "chun_oh_in":
                if grid_chun_oh_params.shape[0] == 0:
                    grid_chun_oh_params = np.zeros((n_z, n_ch, N_CHUN_OH_PARAMS), dtype=np.float64)
                grid_chun_oh_params[cell, :, :] = dyn_params

        blockage_per_grid.append(eps_vec)
        vane_eps_per_grid.append(vane_ev_vec)

        vp = grid.vane_pattern.strip().lower()
        if vp == "checkerboard_swirl" and n_gap > 0:
            pat = np.where(active_gap, gap_swirl_signs, 0.0)
        elif vp == "custom" and grid.vane_pattern_custom is not None:
            pat = build_vane_pattern(geom, "custom", custom=grid.vane_pattern_custom)
            pat = np.where(active_gap, pat, 0.0)
        else:
            pat = np.zeros(n_gap, dtype=np.float64)
        vane_patterns.append(pat)

        if grid.tdc > 0.0 or grid.f_chf_override > 0.0:
            z_next = ordered[idx_g + 1].z_bottom if idx_g + 1 < n_grids else float(geom.z_nodes[-1])
            g_sp = max(0.10, min(float(grid_spacings[idx_g]), 1.50))
            tdc_eff_val = grid.tdc * ((0.6604 / g_sp) ** 0.8) if grid.tdc > 0.0 else 0.0
            for n in range(cell, n_z):
                if z_mid[n] > z_next + 1.0e-9:
                    break
                if grid.f_chf_override > 0.0:
                    f_chf_grid_override[n, active_ch] = grid.f_chf_override
                elif tdc_eff_val > 0.0:
                    grid_tdc_eff[n, active_ch] = np.maximum(
                        grid_tdc_eff[n, active_ch], tdc_eff_val
                    )

    # Pre-cache Yang-Chung parameters per grid
    yang_chung_per_grid: list[Any] = [
        (
            SpacerGridDatabase.load(spacer_grids[plc.grid_index].grids_db_path).yang_chung
            if spacer_grids[plc.grid_index].mixing_decay_model.strip().lower() == "yang_chung_1996"
            else None
        )
        for plc in ordered
    ]

    # Vectorized axial decay (fast for 10^4–10^5 channels)
    dh_safe = np.maximum(geom.dh, 1.0e-6)
    dh_gap_safe = np.maximum(dh_gap, 1.0e-6) if n_gap > 0 else np.empty(0, dtype=np.float64)
    beta_scale = geom.gap_beta_mult

    for n in range(n_z):
        zn = float(z_mid[n])
        upstream: list[int] = [
            idx_g
            for idx_g, plc in enumerate(ordered)
            if n >= plc.cell_index and zn >= plc.z_bottom - 1.0e-9
        ]
        if not upstream:
            continue
        active_indices = [upstream[-1]] if sup == "nearest" else upstream

        for idx_g in active_indices:
            plc = ordered[idx_g]
            grid = spacer_grids[plc.grid_index]
            yc_params = yang_chung_per_grid[idx_g]
            dz_down = max(0.0, zn - plc.z_top)

            # 1. Vectorized HTC (Yao-Hochreiter-Leech)
            theta_rad = math.radians(grid.vane_angle_deg) if grid.has_vanes else 0.0
            tan_th2 = math.tan(theta_rad) ** 2
            eps_ch = blockage_per_grid[idx_g]
            ev_ch = vane_eps_per_grid[idx_g]
            z_over_dh = dz_down / dh_safe
            f_blk = 1.0 + 5.55 * (eps_ch * eps_ch) * np.exp(-0.13 * z_over_dh)
            if tan_th2 > 0.0:
                f_vn = np.power(
                    1.0 + (ev_ch * ev_ch) * tan_th2 * np.exp(-0.34 * z_over_dh), 0.4
                )
            else:
                f_vn = np.ones_like(f_blk)
            mult_vec = np.where(active_ch, f_blk * f_vn, 1.0)
            if sup == "sum":
                htc_grid_mult[n, :] += mult_vec - 1.0
            else:
                htc_grid_mult[n, :] = np.maximum(htc_grid_mult[n, :], mult_vec)

            # 2. Vectorized turbulent mixing and vane force on active gaps
            eps_mean_act = float(np.mean(eps_ch[active_ch])) if np.any(active_ch) else grid.effective_blockage
            ev_mean_act = float(np.mean(ev_ch[active_ch])) if np.any(active_ch) else grid.effective_vane_eps
            db_0 = _effective_delta_beta_0(grid, eps_mean_act, ev_mean_act)
            c_vane_0 = grid.effective_vane_force_0
            if n_gap > 0 and (db_0 > 0.0 or c_vane_0 > 0.0):
                if db_0 > 0.0:
                    db_vec = (
                        db_0
                        * beta_scale
                        * _mixing_decay_factor_vec(
                            grid, dz_down, dh_gap_safe, yang_chung=yc_params
                        )
                    )
                    db_vec = np.where(active_gap, db_vec, 0.0)
                    if sup == "sum":
                        beta_grid_add[n, :] += db_vec
                    else:
                        beta_grid_add[n, :] = np.maximum(beta_grid_add[n, :], db_vec)

                pat = vane_patterns[idx_g]
                if c_vane_0 > 0.0 and np.any(pat != 0.0):
                    cv_vec = (
                        pat
                        * c_vane_0
                        * _vane_decay_factor_vec(grid, dz_down, dh_gap_safe)
                    )
                    if sup == "sum":
                        vane_force_coeff[n, :] += cv_vec
                    else:
                        take = np.abs(cv_vec) > np.abs(vane_force_coeff[n, :])
                        vane_force_coeff[n, take] = cv_vec[take]

    vane_swirl_divfree = (
        project_divergence_free_swirl(geom, vane_force_coeff)
        if compute_divfree_swirl
        else np.zeros((n_z, n_gap), dtype=np.float64)
    )

    return SubchannelGeometry(
        z_nodes=geom.z_nodes,
        dz=geom.dz,
        area=geom.area,
        wetted_perim=geom.wetted_perim,
        heated_perim=geom.heated_perim,
        dh=geom.dh,
        gap_from=geom.gap_from,
        gap_to=geom.gap_to,
        gap_width=geom.gap_width,
        gap_length=geom.gap_length,
        ch_gap_ptr=geom.ch_gap_ptr,
        ch_gap_indices=geom.ch_gap_indices,
        ch_gap_sign=geom.ch_gap_sign,
        k_grid=k_grid,
        grid_rehme_eps2=grid_rehme_eps2,
        grid_chun_oh_params=grid_chun_oh_params,
        grid_dynamic_models=tuple((nm, ar) for nm, ar in sorted(dyn_models.items())),
        beta_grid_add=beta_grid_add,
        vane_force_coeff=vane_force_coeff,
        vane_swirl_divfree=vane_swirl_divfree,
        htc_grid_mult=htc_grid_mult,
        grid_tdc_eff=grid_tdc_eff,
        f_chf_grid_override=f_chf_grid_override,
        gap_k_mult=geom.gap_k_mult,
        gap_beta_mult=geom.gap_beta_mult,
        inlet_k_loss=geom.inlet_k_loss,
        outlet_k_loss=geom.outlet_k_loss,
        inlet_blocked=geom.inlet_blocked,
        outlet_blocked=geom.outlet_blocked,
        coarse_group=geom.coarse_group,
    )


def _snap_interval(
    z_center: float,
    span_len: float,
    height: float,
    edge_snap_tol: float,
    label: str,
) -> tuple[float, float]:
    if z_center < 0.0 or z_center > height:
        raise ValueError(
            f"{label} with z_center={z_center:.4f} m is outside the active height [0, {height:.4f}] m."
        )
    z_bot = max(0.0, z_center - 0.5 * span_len)
    z_top = min(height, z_center + 0.5 * span_len)
    if 0.0 < z_bot < edge_snap_tol:
        z_bot = 0.0
        z_top = min(height, max(z_top, span_len))
    if 0.0 < height - z_top < edge_snap_tol:
        z_top = height
        z_bot = max(0.0, min(z_bot, height - span_len))
    if z_top - z_bot <= 1.0e-6:
        raise ValueError(
            f"{label} produced a degenerate axial interval [{z_bot:.6f}, {z_top:.6f}]."
        )
    return z_bot, z_top


def build_heterogeneous_grid_aligned_z_nodes(
    height: float,
    n_z: int,
    type_spacer_grids: Sequence[Sequence[SpacerGridSpec]],
    type_local_blockages: Sequence[Sequence[LocalAxialBlockageSpec]] | None = None,
    *,
    edge_snap_tol: float = 5.0e-3,
    face_merge_tol: float = 2.0e-3,
) -> tuple[
    NDArray[np.float64],
    tuple[tuple[GridCellSpan, ...], ...],
    tuple[tuple[GridCellSpan, ...], ...],
]:
    """Build a shared axial mesh `z_nodes` aligned to the union of grids and blockages of all types.

    For homogeneous cores (1 type without axial blockages), delegates directly to
    `build_grid_aligned_z_nodes` preserving 100% bit-for-bit equivalence.
    """
    if height <= 0.0 or not math.isfinite(height):
        raise ValueError(f"height must be positive and finite, got {height}.")
    if n_z < 1:
        raise ValueError(f"n_z must be >= 1, got {n_z}.")

    n_types = len(type_spacer_grids)
    blk_by_type: tuple[tuple[LocalAxialBlockageSpec, ...], ...] = (
        tuple(tuple(b) for b in type_local_blockages)
        if type_local_blockages is not None
        else tuple(() for _ in range(n_types))
    )
    if len(blk_by_type) != n_types:
        raise ValueError(
            f"type_local_blockages must have the same length as type_spacer_grids ({n_types})."
        )

    has_any_grids = any(len(gs) > 0 for gs in type_spacer_grids)
    has_any_blks = any(len(bs) > 0 for bs in blk_by_type)
    if not has_any_grids and not has_any_blks:
        z_uni = np.linspace(0.0, height, n_z + 1, dtype=np.float64)
        empty = tuple(() for _ in range(n_types))
        return z_uni, empty, empty

    # Fast path identical to the classic homogeneous case (1 type without axial blockages)
    if n_types == 1 and not has_any_blks:
        z_nodes, placements = build_grid_aligned_z_nodes(
            height, n_z, type_spacer_grids[0], edge_snap_tol=edge_snap_tol
        )
        spans_0 = tuple(
            GridCellSpan(
                item_index=p.grid_index,
                cell_start=p.cell_index,
                cell_end=p.cell_index,
                z_bottom=p.z_bottom,
                z_top=p.z_top,
            )
            for p in placements
        )
        return z_nodes, (spans_0,), ((),)

    # 1. Validate no intra-type grid overlap and collect all intervals
    raw_grid_intervals: list[list[tuple[int, float, float]]] = []
    raw_blk_intervals: list[list[tuple[int, float, float]]] = []
    raw_faces: list[float] = [0.0, height]

    for t_idx in range(n_types):
        g_ivs: list[tuple[int, float, float]] = []
        for g_idx, grid in enumerate(type_spacer_grids[t_idx]):
            zb, zt = _snap_interval(
                grid.z_center,
                grid.strap_height,
                height,
                edge_snap_tol,
                f"Type #{t_idx} Grid #{g_idx}",
            )
            g_ivs.append((g_idx, zb, zt))
            raw_faces.extend((zb, zt))
        g_ivs.sort(key=lambda it: (it[1], it[2]))
        for k in range(1, len(g_ivs)):
            prev_i, _, prev_top = g_ivs[k - 1]
            cur_i, cur_bot, cur_top = g_ivs[k]
            if cur_bot < prev_top - 1.0e-9:
                raise ValueError(
                    f"Axial overlap detected in type #{t_idx} between grids "
                    f"#{prev_i} (z_top={prev_top:.4f} m) and #{cur_i} (z_bottom={cur_bot:.4f} m)."
                )
            if abs(cur_bot - prev_top) <= 1.0e-9:
                g_ivs[k] = (cur_i, prev_top, cur_top)
        raw_grid_intervals.append(g_ivs)

        b_ivs: list[tuple[int, float, float]] = []
        for b_idx, blk in enumerate(blk_by_type[t_idx]):
            zb, zt = _snap_interval(
                blk.z_center,
                blk.length,
                height,
                edge_snap_tol,
                f"Type #{t_idx} Axial blockage #{b_idx}",
            )
            b_ivs.append((b_idx, zb, zt))
            raw_faces.extend((zb, zt))
        b_ivs.sort(key=lambda it: (it[1], it[2]))
        raw_blk_intervals.append(b_ivs)

    # 2. Merge very close faces (<= face_merge_tol) keeping 0.0 and height fixed
    raw_faces.sort()
    landmarks: list[float] = [0.0]
    cluster: list[float] = []
    for fval in raw_faces:
        if fval <= face_merge_tol:
            continue
        if height - fval <= face_merge_tol:
            continue
        if not cluster:
            cluster = [fval]
        elif fval - cluster[-1] <= face_merge_tol:
            cluster.append(fval)
        else:
            landmarks.append(float(sum(cluster) / len(cluster)))
            cluster = [fval]
    if cluster:
        landmarks.append(float(sum(cluster) / len(cluster)))
    landmarks.append(height)

    def _nearest_landmark(val: float) -> int:
        best_k = 0
        best_d = abs(landmarks[0] - val)
        for k in range(1, len(landmarks)):
            d = abs(landmarks[k] - val)
            if d < best_d:
                best_d = d
                best_k = k
        return best_k

    # Identify which segments between landmarks belong to any grid/blockage
    seg_is_feature = [False] * (len(landmarks) - 1)
    mapped_grids: list[list[tuple[int, int, int]]] = []
    mapped_blks: list[list[tuple[int, int, int]]] = []

    for t_idx in range(n_types):
        mg: list[tuple[int, int, int]] = []
        for g_idx, zb, zt in raw_grid_intervals[t_idx]:
            kb = _nearest_landmark(zb)
            kt = _nearest_landmark(zt)
            if kt <= kb:
                raise ValueError(
                    f"Type #{t_idx} Grid #{g_idx} collapsed after axial alignment "
                    f"[{zb:.4f}, {zt:.4f}] m (increase strap_height or reduce proximity)."
                )
            for sk in range(kb, kt):
                seg_is_feature[sk] = True
            mg.append((g_idx, kb, kt))
        mapped_grids.append(mg)

        mb: list[tuple[int, int, int]] = []
        for b_idx, zb, zt in raw_blk_intervals[t_idx]:
            kb = _nearest_landmark(zb)
            kt = _nearest_landmark(zt)
            if kt <= kb:
                raise ValueError(
                    f"Type #{t_idx} Axial blockage #{b_idx} collapsed after axial alignment "
                    f"[{zb:.4f}, {zt:.4f}] m."
                )
            for sk in range(kb, kt):
                seg_is_feature[sk] = True
            mb.append((b_idx, kb, kt))
        mapped_blks.append(mb)

    # 3. Subdivide each segment between landmarks to form the final z_nodes
    dz_target = height / float(n_z)
    nodes: list[float] = [0.0]
    landmark_to_node: list[int] = [0]
    for sk in range(len(landmarks) - 1):
        za = landmarks[sk]
        zb = landmarks[sk + 1]
        span = zb - za
        if seg_is_feature[sk]:
            n_sub = 1 if span <= 1.5 * dz_target else max(1, int(round(span / dz_target)))
        else:
            n_sub = max(1, int(round(span / dz_target)))
        for s in range(1, n_sub + 1):
            nodes.append(za + span * (s / n_sub))
        landmark_to_node.append(len(nodes) - 1)
    nodes[-1] = height
    z_nodes = np.asarray(nodes, dtype=np.float64)

    # 4. Build final spans (cell_start..cell_end) per type
    out_grid_spans: list[tuple[GridCellSpan, ...]] = []
    out_blk_spans: list[tuple[GridCellSpan, ...]] = []
    for t_idx in range(n_types):
        g_sp = tuple(
            GridCellSpan(
                item_index=g_idx,
                cell_start=landmark_to_node[kb],
                cell_end=landmark_to_node[kt] - 1,
                z_bottom=float(z_nodes[landmark_to_node[kb]]),
                z_top=float(z_nodes[landmark_to_node[kt]]),
            )
            for g_idx, kb, kt in mapped_grids[t_idx]
        )
        b_sp = tuple(
            GridCellSpan(
                item_index=b_idx,
                cell_start=landmark_to_node[kb],
                cell_end=landmark_to_node[kt] - 1,
                z_bottom=float(z_nodes[landmark_to_node[kb]]),
                z_top=float(z_nodes[landmark_to_node[kt]]),
            )
            for b_idx, kb, kt in mapped_blks[t_idx]
        )
        out_grid_spans.append(g_sp)
        out_blk_spans.append(b_sp)

    return z_nodes, tuple(out_grid_spans), tuple(out_blk_spans)


def compile_heterogeneous_core_spacer_grids(
    geom: SubchannelGeometry,
    type_spacer_grids: Sequence[Sequence[SpacerGridSpec]],
    type_grid_spans: Sequence[Sequence[GridCellSpan]],
    *,
    channel_type_weights: NDArray[np.float64],
    channel_labels: Sequence[str],
    gap_type_weights: NDArray[np.float64],
    gap_swirl_signs: NDArray[np.float64],
    gap_same_type_id: NDArray[np.int32],
    local_blockage_k: NDArray[np.float64] | None = None,
    decay_superposition: str = "max",
    compute_divfree_swirl: bool = False,
) -> SubchannelGeometry:
    """Compile heterogeneous per-assembly-type spacer grids and local axial blockages.

    Preserves exact loss coefficient K conservation when a grid spans multiple axial cells
    (proportional distribution `dz[n] / L_grid`) and combines properties in shared subchannels
    at interfaces between distinct types via area weights `channel_type_weights`.
    """
    sup = decay_superposition.strip().lower()
    if sup not in VALID_DECAY_SUPERPOSITIONS:
        raise ValueError(
            f"Invalid decay_superposition: '{decay_superposition}'. "
            f"Use one of {sorted(VALID_DECAY_SUPERPOSITIONS)}."
        )

    n_types = len(type_spacer_grids)
    n_z = geom.n_z
    n_ch = geom.n_ch
    n_gap = geom.n_gap
    z_mid = 0.5 * (geom.z_nodes[:-1] + geom.z_nodes[1:])
    dz = geom.dz

    w_ch = np.asarray(channel_type_weights, dtype=np.float64)
    w_gap = np.asarray(gap_type_weights, dtype=np.float64)
    same_t_gap = np.asarray(gap_same_type_id, dtype=np.int32)

    k_grid = geom.k_grid.copy()
    grid_rehme_eps2 = geom.grid_rehme_eps2.copy()
    grid_chun_oh_params = (
        geom.grid_chun_oh_params.copy()
        if geom.grid_chun_oh_params.shape[0] > 0
        else np.empty((0, 0, N_CHUN_OH_PARAMS), dtype=np.float64)
    )
    dyn_accum: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
    for prev_name, prev_arr in geom.grid_dynamic_models:
        pw = prev_arr[:, :, 0].copy()
        dyn_accum[prev_name] = (pw, pw[:, :, None] * prev_arr[:, :, 1:])
    beta_grid_add = np.zeros((n_z, n_gap), dtype=np.float64)
    vane_force_coeff = np.zeros((n_z, n_gap), dtype=np.float64)
    htc_grid_mult = np.ones((n_z, n_ch), dtype=np.float64)
    grid_tdc_eff = np.zeros((n_z, n_ch), dtype=np.float64)
    f_chf_num = np.zeros((n_z, n_ch), dtype=np.float64)
    f_chf_den = np.zeros((n_z, n_ch), dtype=np.float64)

    dh_safe = np.maximum(geom.dh, 1.0e-6)
    dh_gap = (
        0.5 * (geom.dh[geom.gap_from] + geom.dh[geom.gap_to])
        if n_gap > 0
        else np.empty(0, dtype=np.float64)
    )
    dh_gap_safe = np.maximum(dh_gap, 1.0e-6) if n_gap > 0 else np.empty(0, dtype=np.float64)
    beta_scale = geom.gap_beta_mult

    for t_idx in range(n_types):
        grids_t = type_spacer_grids[t_idx]
        spans_t = type_grid_spans[t_idx]
        if not grids_t or not spans_t:
            continue

        wt_ch = w_ch[:, t_idx]
        active_ch_t = wt_ch > 1.0e-12
        if not np.any(active_ch_t):
            continue
        wt_gap = w_gap[:, t_idx] if n_gap > 0 else np.empty(0, dtype=np.float64)
        active_gap_t = wt_gap > 1.0e-12 if n_gap > 0 else np.empty(0, dtype=np.bool_)
        swirl_gap_t = (same_t_gap == t_idx) if n_gap > 0 else np.empty(0, dtype=np.bool_)

        ordered = sorted(spans_t, key=lambda p: p.z_bottom)
        n_grids_t = len(ordered)
        grid_spacings = np.full(n_grids_t, 0.6604, dtype=np.float64)
        if n_grids_t >= 2:
            centers = [0.5 * (p.z_bottom + p.z_top) for p in ordered]
            for idx_g in range(n_grids_t):
                if idx_g == 0:
                    grid_spacings[idx_g] = centers[1] - centers[0]
                elif idx_g == n_grids_t - 1:
                    grid_spacings[idx_g] = centers[-1] - centers[-2]
                else:
                    grid_spacings[idx_g] = 0.5 * (centers[idx_g + 1] - centers[idx_g - 1])

        k_grid_t = np.zeros((n_z, n_ch), dtype=np.float64)
        rehme_eps2_t = np.zeros((n_z, n_ch), dtype=np.float64)
        htc_mult_t = np.ones((n_z, n_ch), dtype=np.float64)
        tdc_eff_t = np.zeros((n_z, n_ch), dtype=np.float64)
        f_chf_ovr_t = np.zeros((n_z, n_ch), dtype=np.float64)
        beta_add_t = np.zeros((n_z, n_gap), dtype=np.float64)
        vane_force_t = np.zeros((n_z, n_gap), dtype=np.float64)

        vane_patterns: list[NDArray[np.float64]] = []
        blockage_per_grid: list[NDArray[np.float64]] = []
        vane_eps_per_grid: list[NDArray[np.float64]] = []

        for idx_g, spn in enumerate(ordered):
            grid = grids_t[spn.item_index]
            factors_map = {k.strip().lower(): float(v) for k, v in grid.channel_type_factors}
            c0, c1 = spn.cell_start, spn.cell_end
            span_dz = dz[c0 : c1 + 1]
            span_len = max(float(np.sum(span_dz)), 1.0e-12)
            cell_fracs = span_dz / span_len

            k_static, dyn_name, dyn_params, eps_vec, vane_ev_vec = _compile_grid_loss_for_channels(
                grid,
                geom,
                channel_labels,
                factors_map,
                active_mask=active_ch_t,
            )
            if dyn_name is None:
                for off, frac in enumerate(cell_fracs):
                    k_grid_t[c0 + off, :] += float(frac) * k_static
            else:
                assert dyn_params is not None
                if dyn_name not in dyn_accum:
                    dyn_accum[dyn_name] = (
                        np.zeros((n_z, n_ch), dtype=np.float64),
                        np.zeros((n_z, n_ch, N_CHUN_OH_PARAMS - 1), dtype=np.float64),
                    )
                w_arr, num_arr = dyn_accum[dyn_name]
                for off, frac in enumerate(cell_fracs):
                    w_add = wt_ch * float(frac) * dyn_params[:, 0]
                    w_arr[c0 + off, :] += w_add
                    num_arr[c0 + off, :, :] += w_add[:, None] * dyn_params[:, 1:]
                if dyn_name == "rehme":
                    eps2 = eps_vec * eps_vec
                    for off, frac in enumerate(cell_fracs):
                        rehme_eps2_t[c0 + off, :] += float(frac) * eps2

            blockage_per_grid.append(eps_vec)
            vane_eps_per_grid.append(vane_ev_vec)

            vp = grid.vane_pattern.strip().lower()
            if vp == "checkerboard_swirl" and n_gap > 0:
                pat = np.where(swirl_gap_t, gap_swirl_signs, 0.0)
            elif vp == "custom" and grid.vane_pattern_custom is not None:
                pat = build_vane_pattern(geom, "custom", custom=grid.vane_pattern_custom)
                pat = np.where(swirl_gap_t, pat, 0.0)
            else:
                pat = np.zeros(n_gap, dtype=np.float64)
            vane_patterns.append(pat)

            if grid.tdc > 0.0 or grid.f_chf_override > 0.0:
                z_next = ordered[idx_g + 1].z_bottom if idx_g + 1 < n_grids_t else float(geom.z_nodes[-1])
                g_sp = max(0.10, min(float(grid_spacings[idx_g]), 1.50))
                tdc_eff_val = grid.tdc * ((0.6604 / g_sp) ** 0.8) if grid.tdc > 0.0 else 0.0
                for n in range(c0, n_z):
                    if z_mid[n] > z_next + 1.0e-9:
                        break
                    if grid.f_chf_override > 0.0:
                        f_chf_ovr_t[n, active_ch_t] = grid.f_chf_override
                    elif tdc_eff_val > 0.0:
                        tdc_eff_t[n, active_ch_t] = np.maximum(
                            tdc_eff_t[n, active_ch_t], tdc_eff_val
                        )

        # Type-t-specific downstream axial decay
        for n in range(n_z):
            zn = float(z_mid[n])
            upstream: list[int] = [
                idx_g
                for idx_g, spn in enumerate(ordered)
                if n >= spn.cell_start and zn >= spn.z_bottom - 1.0e-9
            ]
            if not upstream:
                continue
            active_indices = [upstream[-1]] if sup == "nearest" else upstream

            for idx_g in active_indices:
                spn = ordered[idx_g]
                grid = grids_t[spn.item_index]
                dz_down = max(0.0, zn - spn.z_top)

                theta_rad = math.radians(grid.vane_angle_deg) if grid.has_vanes else 0.0
                tan_th2 = math.tan(theta_rad) ** 2
                eps_ch = blockage_per_grid[idx_g]
                ev_ch = vane_eps_per_grid[idx_g]
                z_over_dh = dz_down / dh_safe
                f_blk = 1.0 + 5.55 * (eps_ch * eps_ch) * np.exp(-0.13 * z_over_dh)
                if tan_th2 > 0.0:
                    f_vn = np.power(
                        1.0 + (ev_ch * ev_ch) * tan_th2 * np.exp(-0.34 * z_over_dh), 0.4
                    )
                else:
                    f_vn = np.ones_like(f_blk)
                mult_vec = np.where(active_ch_t, f_blk * f_vn, 1.0)
                if sup == "sum":
                    htc_mult_t[n, :] += mult_vec - 1.0
                else:
                    htc_mult_t[n, :] = np.maximum(htc_mult_t[n, :], mult_vec)

                eps_mean_t = float(np.mean(eps_ch[active_ch_t])) if np.any(active_ch_t) else grid.effective_blockage
                ev_mean_t = float(np.mean(ev_ch[active_ch_t])) if np.any(active_ch_t) else grid.effective_vane_eps
                db_0 = _effective_delta_beta_0(grid, eps_mean_t, ev_mean_t)
                c_vane_0 = grid.effective_vane_force_0
                if n_gap > 0 and (db_0 > 0.0 or c_vane_0 > 0.0):
                    if db_0 > 0.0:
                        db_vec = (
                            db_0
                            * beta_scale
                            * _mixing_decay_factor_vec(grid, dz_down, dh_gap_safe)
                        )
                        db_vec = np.where(active_gap_t, db_vec, 0.0)
                        if sup == "sum":
                            beta_add_t[n, :] += db_vec
                        else:
                            beta_add_t[n, :] = np.maximum(beta_add_t[n, :], db_vec)

                    pat = vane_patterns[idx_g]
                    if c_vane_0 > 0.0 and np.any(pat != 0.0):
                        cv_vec = (
                            pat
                            * c_vane_0
                            * _vane_decay_factor_vec(grid, dz_down, dh_gap_safe)
                        )
                        if sup == "sum":
                            vane_force_t[n, :] += cv_vec
                        else:
                            take = np.abs(cv_vec) > np.abs(vane_force_t[n, :])
                            vane_force_t[n, take] = cv_vec[take]

        # Area-weighted convex combination into global SoA arrays
        k_grid += wt_ch[None, :] * k_grid_t
        grid_rehme_eps2 += wt_ch[None, :] * rehme_eps2_t
        htc_grid_mult += wt_ch[None, :] * (htc_mult_t - 1.0)
        grid_tdc_eff += wt_ch[None, :] * tdc_eff_t
        has_ovr = f_chf_ovr_t > 0.0
        if np.any(has_ovr):
            f_chf_num += np.where(has_ovr, wt_ch[None, :] * f_chf_ovr_t, 0.0)
            f_chf_den += np.where(has_ovr, wt_ch[None, :], 0.0)
        if n_gap > 0:
            beta_grid_add += wt_gap[None, :] * beta_add_t
            vane_force_coeff += vane_force_t

    f_chf_grid_override = np.where(f_chf_den > 1.0e-12, f_chf_num / np.maximum(f_chf_den, 1.0e-12), 0.0)

    dyn_models: dict[str, NDArray[np.float64]] = {}
    for dname, (w_arr, num_arr) in dyn_accum.items():
        has_w = w_arr > 1.0e-12
        out_p = np.zeros((n_z, n_ch, N_CHUN_OH_PARAMS), dtype=np.float64)
        out_p[:, :, 0] = np.where(has_w, w_arr, 0.0)
        if np.any(has_w):
            safe_w = np.where(has_w, w_arr, 1.0)
            out_p[:, :, 1:] = np.where(has_w[:, :, None], num_arr / safe_w[:, :, None], 0.0)
        dyn_models[dname] = out_p
        if dname == "chun_oh_in":
            grid_chun_oh_params = out_p.copy()

    if local_blockage_k is not None:
        k_grid += np.asarray(local_blockage_k, dtype=np.float64)

    vane_swirl_divfree = (
        project_divergence_free_swirl(geom, vane_force_coeff)
        if compute_divfree_swirl
        else np.zeros((n_z, n_gap), dtype=np.float64)
    )

    return SubchannelGeometry(
        z_nodes=geom.z_nodes,
        dz=geom.dz,
        area=geom.area,
        wetted_perim=geom.wetted_perim,
        heated_perim=geom.heated_perim,
        dh=geom.dh,
        gap_from=geom.gap_from,
        gap_to=geom.gap_to,
        gap_width=geom.gap_width,
        gap_length=geom.gap_length,
        ch_gap_ptr=geom.ch_gap_ptr,
        ch_gap_indices=geom.ch_gap_indices,
        ch_gap_sign=geom.ch_gap_sign,
        k_grid=k_grid,
        grid_rehme_eps2=grid_rehme_eps2,
        grid_chun_oh_params=grid_chun_oh_params,
        grid_dynamic_models=tuple((nm, ar) for nm, ar in sorted(dyn_models.items())),
        beta_grid_add=beta_grid_add,
        vane_force_coeff=vane_force_coeff,
        vane_swirl_divfree=vane_swirl_divfree,
        htc_grid_mult=htc_grid_mult,
        grid_tdc_eff=grid_tdc_eff,
        f_chf_grid_override=f_chf_grid_override,
        gap_k_mult=geom.gap_k_mult,
        gap_beta_mult=geom.gap_beta_mult,
        inlet_k_loss=geom.inlet_k_loss,
        outlet_k_loss=geom.outlet_k_loss,
        inlet_blocked=geom.inlet_blocked,
        outlet_blocked=geom.outlet_blocked,
        coarse_group=geom.coarse_group,
    )


# ==================== STANDARD PWR GRID CATALOGS (VIA YAML DATABASE) ====================


def _no_vane_overrides(tpl_fields: Mapping[str, Any]) -> dict[str, object]:
    """Return overrides that cleanly strip mixing-vane physics when `vane_pattern='none'`."""
    overrides: dict[str, object] = {
        "vane_pattern": "none",
        "vane_angle_deg": 0.0,
        "eps_vane": 0.0,
        "vane_drag_type": "none",
        "vanes_per_subchannel": 0.0,
        "vane_force_strength": 0.0,
        "delta_beta_mv": 0.0,
        "grid_type": "nmv",
    }
    raw_blk = float(tpl_fields.get("blockage_ratio", 0.22))
    raw_ev = float(tpl_fields.get("eps_vane", 0.0))
    if raw_ev > 0.0 and raw_blk > raw_ev:
        overrides["blockage_ratio"] = round(max(0.05, raw_blk - raw_ev), 5)
    raw_tdc = float(tpl_fields.get("tdc", 0.0))
    if raw_tdc > 0.019:
        overrides["tdc"] = 0.019
    return overrides


def compute_uniform_grid_positions(
    height: float,
    n_grids: int,
    *,
    bottom_end_distance: float | None = None,
    top_end_distance: float | None = None,
) -> tuple[float, ...]:
    """Compute equally spaced axial center elevations `z_center` [m] with end-to-bundle-end distances.

    - `n_grids == 0` -> `()`.
    - `n_grids == 1`:
      - both omitted -> `(0.5 * height,)`
      - only `bottom_end_distance` -> `(bottom_end_distance,)`
      - only `top_end_distance` -> `(height - top_end_distance,)`
      - both provided (`d_bot + d_top <= height`) -> `(0.5 * (d_bot + (height - d_top)),)`
    - `n_grids >= 2`:
      - both omitted -> `d_bot = d_top = height / (n_grids + 1)`
      - one omitted -> symmetric `d_bot = d_top`
      - `span = (height - d_top) - d_bot > 0`, `step = span / (n_grids - 1)`
      - `z_center[k] = d_bot + k * step` for `k = 0 .. n_grids - 1`
    """
    if height <= 0.0 or not math.isfinite(height):
        raise ValueError(f"height must be positive and finite, got {height}.")
    n = int(n_grids)
    if n < 0:
        raise ValueError(f"n_grids must be >= 0, got {n}.")
    if n == 0:
        return ()

    if bottom_end_distance is not None and (
        not math.isfinite(bottom_end_distance) or bottom_end_distance < 0.0
    ):
        raise ValueError(
            f"bottom_end_distance must be finite and >= 0, got {bottom_end_distance}."
        )
    if top_end_distance is not None and (
        not math.isfinite(top_end_distance) or top_end_distance < 0.0
    ):
        raise ValueError(f"top_end_distance must be finite and >= 0, got {top_end_distance}.")

    if n == 1:
        if bottom_end_distance is None and top_end_distance is None:
            return (0.5 * height,)
        if bottom_end_distance is not None and top_end_distance is None:
            if bottom_end_distance > height + 1.0e-9:
                raise ValueError(
                    f"bottom_end_distance ({bottom_end_distance:.4f} m) exceeds height ({height:.4f} m)."
                )
            return (min(height, float(bottom_end_distance)),)
        if bottom_end_distance is None and top_end_distance is not None:
            if top_end_distance > height + 1.0e-9:
                raise ValueError(
                    f"top_end_distance ({top_end_distance:.4f} m) exceeds height ({height:.4f} m)."
                )
            return (max(0.0, height - float(top_end_distance)),)
        assert bottom_end_distance is not None and top_end_distance is not None
        if bottom_end_distance + top_end_distance > height + 1.0e-6:
            raise ValueError(
                f"bottom_end_distance ({bottom_end_distance:.4f} m) + "
                f"top_end_distance ({top_end_distance:.4f} m) exceeds active height ({height:.4f} m)."
            )
        z0 = 0.5 * (float(bottom_end_distance) + (height - float(top_end_distance)))
        return (min(height, max(0.0, z0)),)

    if bottom_end_distance is None and top_end_distance is None:
        d_bot = height / float(n + 1)
        d_top = d_bot
    elif bottom_end_distance is not None and top_end_distance is None:
        d_bot = float(bottom_end_distance)
        d_top = d_bot
    elif bottom_end_distance is None and top_end_distance is not None:
        d_top = float(top_end_distance)
        d_bot = d_top
    else:
        assert bottom_end_distance is not None and top_end_distance is not None
        d_bot = float(bottom_end_distance)
        d_top = float(top_end_distance)

    span = (height - d_top) - d_bot
    if span <= 1.0e-6:
        raise ValueError(
            f"End distances leave no axial span for {n} grids: "
            f"bottom_end_distance={d_bot:.4f} m + top_end_distance={d_top:.4f} m >= height={height:.4f} m."
        )
    step = span / float(n - 1)
    return tuple(d_bot + k * step for k in range(n))


_VALID_SPEC_FIELD_NAMES = frozenset(f.name for f in dataclass_fields(SpacerGridSpec))
_NO_VANE_GRID_TYPES = frozenset({"nmv", "simple", "support"})


def _normalize_spec_kwargs(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Filter and normalize raw YAML/dict fields into valid `SpacerGridSpec` keyword arguments."""
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k not in _VALID_SPEC_FIELD_NAMES or v is None:
            continue
        if k == "channel_type_factors":
            if isinstance(v, Mapping):
                out[k] = tuple(sorted((str(ck).strip().lower(), float(cv)) for ck, cv in v.items()))
            elif isinstance(v, (list, tuple)):
                out[k] = tuple((str(pair[0]).strip().lower(), float(pair[1])) for pair in v)
        elif k in ("per_channel_values", "vane_pattern_custom"):
            out[k] = tuple(float(x) for x in v)
        elif k in (
            "grid_type",
            "loss_model",
            "strap_shape",
            "spring_shape",
            "dimple_shape",
            "vane_drag_type",
            "chun_oh_form_mode",
            "vane_pattern",
            "mixing_decay_model",
            "template",
            "grids_db_path",
        ):
            out[k] = str(v).strip()
        else:
            out[k] = float(v)
    return out


def _apply_no_vane_invariant_dict(
    kwargs: dict[str, Any],
    *,
    force_grid_type_nmv: bool = False,
) -> dict[str, Any]:
    """Ensure a no-vane grid has strictly zero vane blockage, drag, swirl, and MV mixing."""
    g_type = str(kwargs.get("grid_type", "mv")).strip().lower()
    v_pat = str(kwargs.get("vane_pattern", "none")).strip().lower()
    if g_type in _NO_VANE_GRID_TYPES or v_pat == "none":
        raw_blk = float(kwargs.get("blockage_ratio", 0.22))
        raw_ev = float(kwargs.get("eps_vane", 0.0))
        if raw_ev > 0.0 and raw_blk > raw_ev:
            kwargs["blockage_ratio"] = round(max(0.05, raw_blk - raw_ev), 5)
        kwargs["vane_pattern"] = "none"
        kwargs["vane_angle_deg"] = 0.0
        kwargs["eps_vane"] = 0.0
        kwargs["vane_drag_type"] = "none"
        kwargs["vanes_per_subchannel"] = 0.0
        kwargs["vane_force_strength"] = 0.0
        kwargs["delta_beta_mv"] = 0.0
        if force_grid_type_nmv and g_type in ("mv", "ifm"):
            kwargs["grid_type"] = "nmv"
        raw_tdc = float(kwargs.get("tdc", 0.0))
        if raw_tdc > 0.019 and g_type in _NO_VANE_GRID_TYPES:
            kwargs["tdc"] = 0.019
    return kwargs


def build_uniform_grids(
    height: float,
    n_grids: int,
    *,
    bottom_end_distance: float | None = None,
    top_end_distance: float | None = None,
    template: str | None = None,
    grids_db_path: str | None = None,
    **overrides: object,
) -> tuple[SpacerGridSpec, ...]:
    """Build `n_grids` identical spacer grids equally spaced with configurable end distances."""
    positions = compute_uniform_grid_positions(
        height,
        n_grids,
        bottom_end_distance=bottom_end_distance,
        top_end_distance=top_end_distance,
    )
    if not positions:
        return ()

    base_fields: dict[str, Any] = {}
    if template is not None and str(template).strip():
        db = SpacerGridDatabase.load(grids_db_path)
        rec = db.get_template(str(template).strip())
        base_fields.update(_normalize_spec_kwargs(rec.fields))
        base_fields["template"] = rec.name
    base_fields.update(_normalize_spec_kwargs(overrides))
    if "strap_thickness" in overrides and overrides["strap_thickness"] is None:
        base_fields.pop("strap_thickness", None)
    if grids_db_path is not None:
        base_fields["grids_db_path"] = grids_db_path

    _apply_no_vane_invariant_dict(base_fields)

    if len(positions) >= 2:
        min_step = min(positions[k + 1] - positions[k] for k in range(len(positions) - 1))
        if "strap_height" not in overrides:
            sh_base = float(base_fields.get("strap_height", 0.040))
            base_fields["strap_height"] = min(sh_base, max(1.0e-3, 0.45 * min_step))

    return tuple(SpacerGridSpec(z_center=z, **base_fields) for z in positions)


def build_grids_from_bank_record(
    bank: SpacerGridBankRecord,
    *,
    db: SpacerGridDatabase,
    height: float | None = None,
    n_grids: int | None = None,
    loss_model: str | None = None,
    vane_pattern: str | None = None,
    k_loss: float | None = None,
    bottom_end_distance: float | None = None,
    top_end_distance: float | None = None,
    grids_db_path: str | None = None,
    k_overrides_by_type: Mapping[str, float] | None = None,
) -> tuple[SpacerGridSpec, ...]:
    """Compile a file-backed `SpacerGridBankRecord` (built-in or user YAML) into `SpacerGridSpec`s."""
    h_eff = float(height) if height is not None else float(bank.reference_height)
    scale = (
        (h_eff / bank.reference_height)
        if (height is not None and bank.scale_with_height and bank.reference_height > 0.0)
        else 1.0
    )

    # Case 1: Uniform-definition preset (no fixed `entries`, or `definition_mode == "uniform"` with empty entries)
    if not bank.entries:
        n_eff = int(bank.default_n_grids if n_grids is None else n_grids)
        if n_eff <= 0:
            return ()
        base_fields: dict[str, Any] = {}
        tpl_name = bank.uniform_template
        if tpl_name:
            rec = db.get_template(tpl_name)
            base_fields.update(_normalize_spec_kwargs(rec.fields))
            base_fields["template"] = rec.name
        if bank.uniform_fields:
            base_fields.update(_normalize_spec_kwargs(bank.uniform_fields))
        if loss_model is not None:
            base_fields["loss_model"] = loss_model
        if k_loss is not None:
            base_fields["k_loss"] = float(k_loss)
        if vane_pattern is not None:
            vp_key = vane_pattern.strip().lower()
            if vp_key == "none":
                base_fields["vane_pattern"] = "none"
                _apply_no_vane_invariant_dict(base_fields, force_grid_type_nmv=True)
            else:
                base_fields["vane_pattern"] = vane_pattern
        else:
            _apply_no_vane_invariant_dict(base_fields)
        if grids_db_path is not None:
            base_fields["grids_db_path"] = grids_db_path

        # Respect preset end distances when n_grids matches the preset count (or explicit overrides provided)
        if bottom_end_distance is not None:
            d_bot: float | None = float(bottom_end_distance)
        elif n_grids is None or n_eff == bank.default_n_grids:
            d_bot = (
                bank.bottom_end_distance * scale
                if bank.bottom_end_distance is not None
                else None
            )
        else:
            d_bot = None

        if top_end_distance is not None:
            d_top: float | None = float(top_end_distance)
        elif n_grids is None or n_eff == bank.default_n_grids:
            d_top = (
                bank.top_end_distance * scale
                if bank.top_end_distance is not None
                else None
            )
        else:
            d_top = None

        positions = compute_uniform_grid_positions(
            h_eff, n_eff, bottom_end_distance=d_bot, top_end_distance=d_top
        )
        if len(positions) >= 2:
            min_step = min(positions[k + 1] - positions[k] for k in range(len(positions) - 1))
            sh_base = float(base_fields.get("strap_height", 0.040))
            base_fields["strap_height"] = min(sh_base, max(1.0e-3, 0.25 * min_step))
        return tuple(SpacerGridSpec(z_center=z, **base_fields) for z in positions)

    # Case 2: Explicit per-grid entries (potentially heterogeneous types, models, and spacings)
    grids: list[SpacerGridSpec] = []
    for entry in bank.entries:
        kw: dict[str, Any] = {}
        if entry.template:
            rec = db.get_template(entry.template)
            kw.update(_normalize_spec_kwargs(rec.fields))
            kw["template"] = rec.name
        if entry.fields:
            kw.update(_normalize_spec_kwargs(entry.fields))
        g_type = str(kw.get("grid_type", "mv")).strip().lower()
        if loss_model is not None:
            kw["loss_model"] = loss_model
        if vane_pattern is not None and g_type in ("mv", "ifm"):
            vp_key = vane_pattern.strip().lower()
            if vp_key == "none":
                kw["vane_pattern"] = "none"
                _apply_no_vane_invariant_dict(kw, force_grid_type_nmv=True)
            else:
                kw["vane_pattern"] = vane_pattern
        else:
            _apply_no_vane_invariant_dict(kw)
        if k_loss is not None:
            kw["k_loss"] = float(k_loss)
        if k_overrides_by_type and g_type in k_overrides_by_type:
            kw["k_loss"] = float(k_overrides_by_type[g_type])
        if grids_db_path is not None:
            kw["grids_db_path"] = grids_db_path
        grids.append(SpacerGridSpec(z_center=float(entry.z_center) * scale, **kw))

    grids.sort(key=lambda g: g.z_center)
    return tuple(grids)


def _build_bank_from_db(
    bank_name: str,
    *,
    height: float | None = None,
    n_grids: int | None = None,
    loss_model: str | None = "direct",
    vane_pattern: str | None = "checkerboard_swirl",
    k_loss: float | None = None,
    bottom_end_distance: float | None = None,
    top_end_distance: float | None = None,
    grids_db_path: str | None = None,
    user_presets_dir: str | None = None,
    k_overrides_by_type: Mapping[str, float] | None = None,
) -> tuple[SpacerGridSpec, ...]:
    """Build an axial bank of `SpacerGridSpec` from YAML presets or custom `grids_db`."""
    db = SpacerGridDatabase.load(grids_db_path, user_presets_dir=user_presets_dir)
    bank = db.get_bank(bank_name)
    return build_grids_from_bank_record(
        bank,
        db=db,
        height=height,
        n_grids=n_grids,
        loss_model=loss_model,
        vane_pattern=vane_pattern,
        k_loss=k_loss,
        bottom_end_distance=bottom_end_distance,
        top_end_distance=top_end_distance,
        grids_db_path=grids_db_path,
        k_overrides_by_type=k_overrides_by_type,
    )


def vera_17x17_grids(
    height: float = 3.6576,
    *,
    loss_model: str = "direct",
    vane_pattern: str = "checkerboard_swirl",
    grids_db_path: str | None = None,
) -> tuple[SpacerGridSpec, ...]:
    """Bank of 7 active VERA 17x17 Standard grids loaded from `data/spacer_grid_presets/vera_17x17.yaml`."""
    return _build_bank_from_db(
        "vera_17x17",
        height=height,
        loss_model=loss_model,
        vane_pattern=vane_pattern,
        grids_db_path=grids_db_path,
    )


def beavrs_17x17_grids(
    height: float = 3.6576,
    *,
    loss_model: str = "direct",
    vane_pattern: str = "checkerboard_swirl",
    grids_db_path: str | None = None,
) -> tuple[SpacerGridSpec, ...]:
    """Bank of 7 active BEAVRS 17x17 OFA grids loaded from `data/spacer_grid_presets/beavrs_17x17.yaml`."""
    return _build_bank_from_db(
        "beavrs_17x17",
        height=height,
        loss_model=loss_model,
        vane_pattern=vane_pattern,
        grids_db_path=grids_db_path,
    )


def psbt_b5_grids(
    *,
    loss_model: str = "direct",
    k_mv: float = 1.0,
    k_nmv: float = 0.7,
    k_simple: float = 0.4,
    vane_pattern: str = "checkerboard_swirl",
    grids_db_path: str | None = None,
) -> tuple[SpacerGridSpec, ...]:
    """The 17 actual grids of OECD/NEA PSBT Phase I Exercise 2 loaded from `data/spacer_grid_presets/psbt_b5.yaml`."""
    return _build_bank_from_db(
        "psbt_b5",
        height=None,
        loss_model=loss_model,
        vane_pattern=vane_pattern,
        grids_db_path=grids_db_path,
        k_overrides_by_type={"mv": k_mv, "nmv": k_nmv, "simple": k_simple},
    )


def uniform_mv_grids(
    height: float = 3.66,
    n_grids: int = 5,
    *,
    loss_model: str = "direct",
    k_loss: float = 0.9,
    vane_pattern: str = "checkerboard_swirl",
    bottom_end_distance: float | None = None,
    top_end_distance: float | None = None,
    grids_db_path: str | None = None,
) -> tuple[SpacerGridSpec, ...]:
    """Create `n_grids` equally spaced grids from `data/spacer_grid_presets/uniform_mv.yaml`."""
    if n_grids < 1:
        return ()
    return _build_bank_from_db(
        "uniform_mv",
        height=height,
        n_grids=n_grids,
        loss_model=loss_model,
        vane_pattern=vane_pattern,
        k_loss=k_loss,
        bottom_end_distance=bottom_end_distance,
        top_end_distance=top_end_distance,
        grids_db_path=grids_db_path,
    )


def get_standard_spacer_grid_bank(
    preset: str,
    height: float,
    *,
    loss_model: str | None = None,
    vane_pattern: str | None = None,
    n_grids: int | None = None,
    k_loss: float | None = None,
    bottom_end_distance: float | None = None,
    top_end_distance: float | None = None,
    grids_db_path: str | None = None,
    user_presets_dir: str | None = None,
) -> tuple[SpacerGridSpec, ...]:
    """Dynamically resolve a YAML spacer-grid distribution preset (built-in or user) to `SpacerGridSpec`s."""
    key = preset.strip().lower()
    if key == "none":
        return ()
    if key == "legacy_mid":
        raise ValueError(
            "Preset 'legacy_mid' has been removed. Define a single centered grid with "
            "`n_grids: 1`, `spacing_mode: uniform`, `loss_model: direct`, and an explicit `k_loss`."
        )
    db = SpacerGridDatabase.load(grids_db_path, user_presets_dir=user_presets_dir)
    if key in db.list_banks():
        bank = db.get_bank(key)
        return build_grids_from_bank_record(
            bank,
            db=db,
            height=height,
            n_grids=n_grids,
            loss_model=loss_model,
            vane_pattern=vane_pattern,
            k_loss=k_loss,
            bottom_end_distance=bottom_end_distance,
            top_end_distance=top_end_distance,
            grids_db_path=grids_db_path,
        )
    raise ValueError(
        f"Unknown spacer-grid preset: '{preset}'. "
        f"Available YAML presets: {['none', *db.list_banks()]}."
    )
