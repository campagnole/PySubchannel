from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysubchannel.closures.nozzles import blockage_loss_coefficient, spider_proximity_factor
from pysubchannel.core.builders import PWRAssembly, build_axial_power_factors
from pysubchannel.core.database import (
    CompiledMaterialBank,
    MaterialDatabase,
    ThermalConductivitySpec,
)
from pysubchannel.core.fuel import FuelRodSpec
from pysubchannel.core.geometry import SubchannelGeometry, build_channel_gap_csr
from pysubchannel.core.grids import (
    LocalAxialBlockageSpec,
    SpacerGridSpec,
    build_grid_aligned_z_nodes,
    build_heterogeneous_grid_aligned_z_nodes,
    compile_core_spacer_grids,
    compile_heterogeneous_core_spacer_grids,
)
from pysubchannel.core.properties import interp_bilinear
from pysubchannel.core.state import FluidTable2D, SubchannelState

VALID_FIDELITIES = frozenset({"lumped_1ch", "lumped_4ch", "pin_by_pin"})
VALID_SYMMETRIES = frozenset({"full", "quarter"})
VALID_BOUNDARY_MODES = frozenset({"shared", "split"})


def project_axial_field_nearest_shape(
    src_edges: NDArray[np.float64],
    src_values: NDArray[np.float64],
    dst_edges: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Conservatively project a 1D axial linear density field across non-conforming meshes (§12.12.2).

    Uses exact piecewise-linear overlap / shape-function weights:
      W[n, k] = max(0, min(dst_edges[n+1], src_edges[k+1]) - max(dst_edges[n], src_edges[k])) / dz_src[k]
    guaranteeing sum(dst_values * dz_dst) == sum(src_values * dz_src) to machine precision (< 1e-13)
    whenever the source span lies inside the destination span (with nearest-projection fallback for
    boundary overhangs).
    """
    se = np.asarray(src_edges, dtype=np.float64).ravel()
    de = np.asarray(dst_edges, dtype=np.float64).ravel()
    sv = np.asarray(src_values, dtype=np.float64)
    if se.size < 2 or de.size < 2:
        raise ValueError("src_edges and dst_edges must each have at least 2 nodes.")
    n_src = se.size - 1
    n_dst = de.size - 1
    if sv.shape[0] != n_src:
        raise ValueError(f"src_values first axis ({sv.shape[0]}) must match len(src_edges)-1 ({n_src}).")

    dz_src = np.diff(se)
    dz_dst = np.diff(de)
    if np.any(dz_src <= 0.0) or np.any(dz_dst <= 0.0):
        raise ValueError("Axial mesh edges must be strictly increasing.")

    w_mat = np.zeros((n_dst, n_src), dtype=np.float64)
    dst_mid = 0.5 * (de[:-1] + de[1:])
    for k in range(n_src):
        s0, s1 = float(se[k]), float(se[k + 1])
        ov = np.maximum(0.0, np.minimum(de[1:], s1) - np.maximum(de[:-1], s0))
        ov_sum = float(np.sum(ov))
        if ov_sum > 1.0e-15:
            # Conservative overlap projection (normalized so total source integral is preserved)
            w_mat[:, k] = ov / ov_sum
        else:
            # Nearest-projection fallback when source cell lies outside destination bounds
            s_mid = 0.5 * (s0 + s1)
            nearest_n = int(np.argmin(np.abs(dst_mid - s_mid)))
            w_mat[nearest_n, k] = 1.0

    # Source integrated quantity over each source cell: Q_k = sv[k] * dz_src[k]
    if sv.ndim == 1:
        q_src = sv * dz_src
        q_dst = w_mat @ q_src
        return np.ascontiguousarray(q_dst / dz_dst, dtype=np.float64)
    q_src_nd = sv * dz_src.reshape((n_src,) + (1,) * (sv.ndim - 1))
    q_dst_nd = np.tensordot(w_mat, q_src_nd, axes=([1], [0]))
    return np.ascontiguousarray(
        q_dst_nd / dz_dst.reshape((n_dst,) + (1,) * (sv.ndim - 1)),
        dtype=np.float64,
    )


def project_discrete_axial_loss(
    z_center: float,
    strap_height: float,
    k_loss: float,
    dst_edges: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Conservatively distribute a discrete axial form loss K onto non-conforming core cells (§12.12.2)."""
    de = np.asarray(dst_edges, dtype=np.float64).ravel()
    n_dst = de.size - 1
    out = np.zeros(n_dst, dtype=np.float64)
    if k_loss == 0.0 or n_dst <= 0:
        return out
    if strap_height > 1.0e-12:
        g0 = max(float(de[0]), z_center - 0.5 * strap_height)
        g1 = min(float(de[-1]), z_center + 0.5 * strap_height)
        if g1 > g0 + 1.0e-15:
            ov = np.maximum(0.0, np.minimum(de[1:], g1) - np.maximum(de[:-1], g0))
            ov_sum = float(np.sum(ov))
            if ov_sum > 1.0e-15:
                out[:] = k_loss * (ov / ov_sum)
                return out
    # Linear hat shape-function between nearest cell centers
    mids = 0.5 * (de[:-1] + de[1:])
    if z_center <= mids[0]:
        out[0] = k_loss
    elif z_center >= mids[-1]:
        out[-1] = k_loss
    else:
        idx = int(np.searchsorted(mids, z_center) - 1)
        idx = max(0, min(idx, n_dst - 2))
        span = max(float(mids[idx + 1] - mids[idx]), 1.0e-15)
        xi = max(0.0, min(1.0, (z_center - float(mids[idx])) / span))
        out[idx] = k_loss * (1.0 - xi)
        out[idx + 1] = k_loss * xi
    return out
VALID_SPIDER_MODES = frozenset({"guide_tube_channels", "uniform"})

# Official 15x15 map of 193 Westinghouse 4-loop fuel assemblies (BEAVRS / VERA)
_BEAVRS_ROW_RANGES: tuple[tuple[int, int], ...] = (
    (4, 11),  # 7
    (2, 13),  # 11
    (1, 14),  # 13
    (1, 14),  # 13
    (0, 15),  # 15
    (0, 15),  # 15
    (0, 15),  # 15
    (0, 15),  # 15 (center ay=7)
    (0, 15),  # 15
    (0, 15),  # 15
    (0, 15),  # 15
    (1, 14),  # 13
    (1, 14),  # 13
    (2, 13),  # 11
    (4, 11),  # 7
)


def build_beavrs_core_mask() -> NDArray[np.bool_]:
    """Return the canonical (15, 15) boolean mask of 193 Westinghouse 17x17 assemblies (BEAVRS/VERA)."""
    mask = np.zeros((15, 15), dtype=np.bool_)
    for ay, (x0, x1) in enumerate(_BEAVRS_ROW_RANGES):
        mask[ay, x0:x1] = True
    return mask


def build_beavrs_radial_power_map() -> NDArray[np.float64]:
    """Generate a typical BEAVRS radial power map (flattened checkerboard center + cooler periphery)."""
    mask = build_beavrs_core_mask()
    raw = np.zeros((15, 15), dtype=np.float64)
    for ay in range(15):
        for ax in range(15):
            if not mask[ay, ax]:
                continue
            r = math.hypot(ay - 7.0, ax - 7.0) / 7.5
            base = max(0.45, math.cos(0.42 * math.pi * min(r, 1.0)))
            checker = 1.08 if ((ay + ax) % 2 == 0) else 0.94
            raw[ay, ax] = base * checker
    mean_val = float(np.mean(raw[mask]))
    raw[mask] /= max(mean_val, 1e-12)
    return raw


@dataclass(frozen=True)
class SpiderSpec:
    """Specification of the hydraulic effect of the RCCA spider at the assembly outlet (upper nozzle)."""

    k_seated: float = 2.0
    blockage_seated: float = 0.25
    decay_fraction: float = 0.20
    spatial_mode: str = "guide_tube_channels"  # "guide_tube_channels" or "uniform"
    insertion_map: tuple[tuple[tuple[int, int], float], ...] = ()
    default_insertion: float = 0.0

    def __post_init__(self) -> None:
        if self.k_seated < 0.0 or not math.isfinite(self.k_seated):
            raise ValueError(f"k_seated must be finite and >= 0, got {self.k_seated}.")
        if not (0.0 <= self.blockage_seated < 1.0):
            raise ValueError(
                f"blockage_seated must be in [0, 1), got {self.blockage_seated}."
            )
        if self.decay_fraction <= 0.0 or not math.isfinite(self.decay_fraction):
            raise ValueError(f"decay_fraction must be > 0, got {self.decay_fraction}.")
        if self.spatial_mode.strip().lower() not in VALID_SPIDER_MODES:
            raise ValueError(
                f"Invalid spatial_mode: '{self.spatial_mode}'. Use {sorted(VALID_SPIDER_MODES)}."
            )
        if not (0.0 <= self.default_insertion <= 1.0):
            raise ValueError(
                f"default_insertion must be in [0, 1], got {self.default_insertion}."
            )
        for pos, ins in self.insertion_map:
            if not (0.0 <= ins <= 1.0):
                raise ValueError(
                    f"Spider insertion at {pos} out of [0, 1]: {ins}."
                )

    @classmethod
    def from_map(
        cls,
        insertion_map: Mapping[tuple[int, int], float] | None = None,
        *,
        k_seated: float = 2.0,
        blockage_seated: float = 0.25,
        decay_fraction: float = 0.20,
        spatial_mode: str = "guide_tube_channels",
        default_insertion: float = 0.0,
    ) -> SpiderSpec:
        items = tuple(
            sorted(((int(k[0]), int(k[1])), float(v)) for k, v in (insertion_map or {}).items())
        )
        return cls(
            k_seated=k_seated,
            blockage_seated=blockage_seated,
            decay_fraction=decay_fraction,
            spatial_mode=spatial_mode,
            insertion_map=items,
            default_insertion=default_insertion,
        )

    def insertion_for(self, ay: int, ax: int) -> float:
        for (py, px), val in self.insertion_map:
            if py == ay and px == ax:
                return val
        return self.default_insertion


@dataclass(frozen=True)
class LowerNozzleSpec:
    """Specification of the lower nozzle, orificing, and local inlet blockages (partial/total)."""

    k_base: float = 0.0
    blockage_ratio: float = 0.0
    assembly_k_loss: tuple[tuple[tuple[int, int], float], ...] = ()
    assembly_blockage: tuple[tuple[tuple[int, int], float], ...] = ()
    subchannel_k_loss: tuple[tuple[tuple[int, int, int, int], float], ...] = ()
    subchannel_blockage: tuple[tuple[tuple[int, int, int, int], float], ...] = ()
    bypass_k_loss: float | None = None

    def __post_init__(self) -> None:
        if self.k_base < 0.0 or not math.isfinite(self.k_base):
            raise ValueError(f"Lower nozzle k_base must be >= 0, got {self.k_base}.")
        if not (0.0 <= self.blockage_ratio <= 1.0):
            raise ValueError(
                f"Lower nozzle blockage_ratio must be in [0, 1], got {self.blockage_ratio}."
            )
        if self.bypass_k_loss is not None and self.bypass_k_loss < 0.0:
            raise ValueError("bypass_k_loss must be >= 0.")
        for k, v in self.assembly_blockage:
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"Inlet blockage at {k} out of [0, 1]: {v}.")
        for k4, v in self.subchannel_blockage:
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"Inlet subchannel blockage at {k4} out of [0, 1]: {v}.")

    @classmethod
    def create(
        cls,
        *,
        k_base: float = 0.0,
        blockage_ratio: float = 0.0,
        assembly_k_loss: Mapping[tuple[int, int], float] | None = None,
        assembly_blockage: Mapping[tuple[int, int], float] | None = None,
        subchannel_k_loss: Mapping[tuple[int, int, int, int], float] | None = None,
        subchannel_blockage: Mapping[tuple[int, int, int, int], float] | None = None,
        bypass_k_loss: float | None = None,
    ) -> LowerNozzleSpec:
        return cls(
            k_base=k_base,
            blockage_ratio=blockage_ratio,
            assembly_k_loss=tuple(
                sorted(
                    ((int(k[0]), int(k[1])), float(v)) for k, v in (assembly_k_loss or {}).items()
                )
            ),
            assembly_blockage=tuple(
                sorted(
                    ((int(k[0]), int(k[1])), float(v)) for k, v in (assembly_blockage or {}).items()
                )
            ),
            subchannel_k_loss=tuple(
                sorted(
                    ((int(k[0]), int(k[1]), int(k[2]), int(k[3])), float(v))
                    for k, v in (subchannel_k_loss or {}).items()
                )
            ),
            subchannel_blockage=tuple(
                sorted(
                    ((int(k[0]), int(k[1]), int(k[2]), int(k[3])), float(v))
                    for k, v in (subchannel_blockage or {}).items()
                )
            ),
            bypass_k_loss=bypass_k_loss,
        )


@dataclass(frozen=True)
class UpperNozzleSpec:
    """Specification of the upper nozzle, local outlet blockages, and RCCA spider effect."""

    k_base: float = 0.0
    blockage_ratio: float = 0.0
    assembly_k_loss: tuple[tuple[tuple[int, int], float], ...] = ()
    assembly_blockage: tuple[tuple[tuple[int, int], float], ...] = ()
    subchannel_k_loss: tuple[tuple[tuple[int, int, int, int], float], ...] = ()
    subchannel_blockage: tuple[tuple[tuple[int, int, int, int], float], ...] = ()
    bypass_k_loss: float = 0.0
    spider: SpiderSpec | None = None

    def __post_init__(self) -> None:
        if self.k_base < 0.0 or not math.isfinite(self.k_base):
            raise ValueError(f"Upper nozzle k_base must be >= 0, got {self.k_base}.")
        if not (0.0 <= self.blockage_ratio <= 1.0):
            raise ValueError(
                f"Upper nozzle blockage_ratio must be in [0, 1], got {self.blockage_ratio}."
            )
        if self.bypass_k_loss < 0.0:
            raise ValueError("bypass_k_loss must be >= 0.")
        for k, v in self.assembly_blockage:
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"Outlet blockage at {k} out of [0, 1]: {v}.")
        for k4, v in self.subchannel_blockage:
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"Outlet subchannel blockage at {k4} out of [0, 1]: {v}.")

    @classmethod
    def create(
        cls,
        *,
        k_base: float = 0.0,
        blockage_ratio: float = 0.0,
        assembly_k_loss: Mapping[tuple[int, int], float] | None = None,
        assembly_blockage: Mapping[tuple[int, int], float] | None = None,
        subchannel_k_loss: Mapping[tuple[int, int, int, int], float] | None = None,
        subchannel_blockage: Mapping[tuple[int, int, int, int], float] | None = None,
        bypass_k_loss: float = 0.0,
        spider: SpiderSpec | None = None,
    ) -> UpperNozzleSpec:
        return cls(
            k_base=k_base,
            blockage_ratio=blockage_ratio,
            assembly_k_loss=tuple(
                sorted(
                    ((int(k[0]), int(k[1])), float(v)) for k, v in (assembly_k_loss or {}).items()
                )
            ),
            assembly_blockage=tuple(
                sorted(
                    ((int(k[0]), int(k[1])), float(v)) for k, v in (assembly_blockage or {}).items()
                )
            ),
            subchannel_k_loss=tuple(
                sorted(
                    ((int(k[0]), int(k[1]), int(k[2]), int(k[3])), float(v))
                    for k, v in (subchannel_k_loss or {}).items()
                )
            ),
            subchannel_blockage=tuple(
                sorted(
                    ((int(k[0]), int(k[1]), int(k[2]), int(k[3])), float(v))
                    for k, v in (subchannel_blockage or {}).items()
                )
            ),
            bypass_k_loss=bypass_k_loss,
            spider=spider,
        )


@dataclass(frozen=True)
class CoreBypassSpec:
    """Parallel core bypass channel (baffle-barrel gap / leakage)."""

    enabled: bool = True
    area: float | None = None
    area_fraction: float = 0.06
    dh: float = 0.020
    flow_fraction: float = 0.05
    gamma_heating_fraction: float = 0.0

    def __post_init__(self) -> None:
        if self.area is not None and self.area <= 0.0:
            raise ValueError("CoreBypassSpec.area must be > 0.")
        if not (0.0 < self.area_fraction < 1.0):
            raise ValueError("CoreBypassSpec.area_fraction must be in (0, 1).")
        if self.dh <= 0.0:
            raise ValueError("CoreBypassSpec.dh must be > 0.")
        if not (0.0 <= self.flow_fraction < 0.5):
            raise ValueError("CoreBypassSpec.flow_fraction must be in [0, 0.5).")
        if not (0.0 <= self.gamma_heating_fraction < 0.2):
            raise ValueError("CoreBypassSpec.gamma_heating_fraction must be in [0, 0.2).")


def circle_rect_area_and_arc(
    cx: float,
    cy: float,
    r: float,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> tuple[float, float]:
    """Analytically compute `(intersection_area, intersection_arc)` between a circle and a rectangle.

    Used to compute the exact obstructed area and wetted/heated perimeter of pins with
    lateral *bowing* `(dx, dy)` in rectangular subchannels, guaranteeing exact conservation
    `sum(area) == pi * r^2` and `sum(arc) == 2 * pi * r` to machine precision (`< 1e-15`).
    """
    if r <= 0.0 or x1 <= x0 or y1 <= y0:
        return 0.0, 0.0
    if cx + r <= x0 or cx - r >= x1 or cy + r <= y0 or cy - r >= y1:
        return 0.0, 0.0

    a = x0 - cx
    b = x1 - cx
    c = y0 - cy
    d = y1 - cy
    r2 = r * r

    # 1. Exact area via analytical antiderivative F(x) = 0.5 * (x*sqrt(r^2-x^2) + r^2*asin(x/r))
    xl = max(a, -r)
    xr = min(b, r)
    area = 0.0
    if xr > xl:
        x_pts: list[float] = [xl, xr]
        for yv in (c, d):
            if abs(yv) < r:
                x_cut = math.sqrt(max(0.0, r2 - yv * yv))
                if xl + 1.0e-15 < -x_cut < xr - 1.0e-15:
                    x_pts.append(-x_cut)
                if xl + 1.0e-15 < x_cut < xr - 1.0e-15:
                    x_pts.append(x_cut)
        x_pts.sort()

        def _int_sqrt(xv: float) -> float:
            ratio = max(-1.0, min(1.0, xv / r))
            return 0.5 * (xv * math.sqrt(max(0.0, r2 - xv * xv)) + r2 * math.asin(ratio))

        for k in range(len(x_pts) - 1):
            u = x_pts[k]
            v = x_pts[k + 1]
            if v - u <= 1.0e-15:
                continue
            xm = 0.5 * (u + v)
            ym = math.sqrt(max(0.0, r2 - xm * xm))
            top_m = min(d, ym)
            bot_m = max(c, -ym)
            if top_m <= bot_m:
                continue
            if d <= ym:
                int_top = d * (v - u)
            else:
                int_top = _int_sqrt(v) - _int_sqrt(u)
            if c >= -ym:
                int_bot = c * (v - u)
            else:
                int_bot = -(_int_sqrt(v) - _int_sqrt(u))
            area += max(0.0, int_top - int_bot)

    # 2. Exact arc length via angular partitioning at intersections with the 4 edges
    two_pi = 2.0 * math.pi
    angles: list[float] = [0.0, two_pi]
    for xv in (a, b):
        if abs(xv) < r:
            th = math.acos(max(-1.0, min(1.0, xv / r)))
            angles.append(th)
            angles.append(two_pi - th)
    for yv in (c, d):
        if abs(yv) < r:
            th = math.asin(max(-1.0, min(1.0, yv / r)))
            angles.append(th % two_pi)
            angles.append((math.pi - th) % two_pi)
    angles.sort()

    arc = 0.0
    tol_b = 1.0e-12 * max(1.0, r)
    for k in range(len(angles) - 1):
        t0 = angles[k]
        t1 = angles[k + 1]
        if t1 - t0 <= 1.0e-14:
            continue
        tm = 0.5 * (t0 + t1)
        px = r * math.cos(tm)
        py = r * math.sin(tm)
        if (a - tol_b <= px <= b + tol_b) and (c - tol_b <= py <= d + tol_b):
            arc += r * (t1 - t0)

    return max(0.0, area), max(0.0, arc)


@dataclass(frozen=True)
class CoreAssemblyTypeSpec:
    """Specification of a distinct fuel assembly type in a heterogeneous core (v0.3.2).

    Allows combining assemblies from different vendors/designs (LTAs, mixed cores) or
    studying anomalous fuel with rod swelling, lateral bowing, distinct spacer grids,
    distinct nozzles, localized axial blockages, and custom 1D radial rod properties
    within the same core.
    """

    name: str
    assembly: PWRAssembly
    description: str = ""
    # None -> inherit default core grids; () -> no grids on this type
    spacer_grids: tuple[SpacerGridSpec, ...] | None = None
    local_blockages: tuple[LocalAxialBlockageSpec, ...] = ()
    # Base nozzles specific to this type (None -> inherit from core)
    lower_nozzle_k: float | None = None
    lower_nozzle_blockage: float | None = None
    lower_nozzle_length: float | None = None
    upper_nozzle_k: float | None = None
    upper_nozzle_blockage: float | None = None
    upper_nozzle_length: float | None = None
    # Local per-pin deformations (ry, rx): diameter [m] and bowing (dx, dy) [m]
    rod_diameter_overrides: tuple[tuple[tuple[int, int], float], ...] = ()
    rod_bowing_offsets: tuple[tuple[tuple[int, int], tuple[float, float]], ...] = ()
    # 1D conduction specific to this type (None -> inherit default session FuelRodSpec)
    fuel_spec: FuelRodSpec | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("CoreAssemblyTypeSpec.name must be a non-empty string.")
        if self.lower_nozzle_k is not None and (
            not math.isfinite(self.lower_nozzle_k) or self.lower_nozzle_k < 0.0
        ):
            raise ValueError(f"lower_nozzle_k must be >= 0, got {self.lower_nozzle_k}.")
        if self.upper_nozzle_k is not None and (
            not math.isfinite(self.upper_nozzle_k) or self.upper_nozzle_k < 0.0
        ):
            raise ValueError(f"upper_nozzle_k must be >= 0, got {self.upper_nozzle_k}.")
        if self.lower_nozzle_blockage is not None and not (0.0 <= self.lower_nozzle_blockage <= 1.0):
            raise ValueError(
                f"lower_nozzle_blockage must be in [0, 1], got {self.lower_nozzle_blockage}."
            )
        if self.upper_nozzle_blockage is not None and not (0.0 <= self.upper_nozzle_blockage <= 1.0):
            raise ValueError(
                f"upper_nozzle_blockage must be in [0, 1], got {self.upper_nozzle_blockage}."
            )
        n_r = self.assembly.n_rods
        for (ry, rx), d_val in self.rod_diameter_overrides:
            if not (0 <= ry < n_r and 0 <= rx < n_r):
                raise ValueError(
                    f"rod_diameter_overrides position ({ry}, {rx}) out of [0, {n_r - 1}] "
                    f"in type '{self.name}'."
                )
            if not math.isfinite(d_val) or d_val <= 0.0:
                raise ValueError(
                    f"Invalid diameter in rod_diameter_overrides[({ry}, {rx})]: {d_val}."
                )
        for (ry, rx), (dx, dy) in self.rod_bowing_offsets:
            if not (0 <= ry < n_r and 0 <= rx < n_r):
                raise ValueError(
                    f"rod_bowing_offsets position ({ry}, {rx}) out of [0, {n_r - 1}] "
                    f"in type '{self.name}'."
                )
            if not (math.isfinite(dx) and math.isfinite(dy)):
                raise ValueError(
                    f"Invalid bowing offset at ({ry}, {rx}): ({dx}, {dy})."
                )
        n_sub = n_r + 1
        for b_idx, blk in enumerate(self.local_blockages):
            for sy, sx in blk.subchannels:
                if not (0 <= sy < n_sub and 0 <= sx < n_sub):
                    raise ValueError(
                        f"Axial blockage #{b_idx} in type '{self.name}' references subchannel "
                        f"({sy}, {sx}) out of [0, {n_sub - 1}]."
                    )

    @classmethod
    def create(
        cls,
        name: str,
        assembly: PWRAssembly,
        *,
        description: str = "",
        spacer_grids: Sequence[SpacerGridSpec] | None = None,
        local_blockages: Sequence[LocalAxialBlockageSpec] | None = None,
        lower_nozzle_k: float | None = None,
        lower_nozzle_blockage: float | None = None,
        lower_nozzle_length: float | None = None,
        upper_nozzle_k: float | None = None,
        upper_nozzle_blockage: float | None = None,
        upper_nozzle_length: float | None = None,
        rod_diameter_overrides: Mapping[tuple[int, int], float] | None = None,
        rod_bowing_offsets: Mapping[tuple[int, int], tuple[float, float]] | None = None,
        fuel_spec: FuelRodSpec | None = None,
    ) -> CoreAssemblyTypeSpec:
        """Ergonomic constructor accepting Python dicts for pin overrides."""
        d_ovr = tuple(
            sorted(
                ((int(k[0]), int(k[1])), float(v))
                for k, v in (rod_diameter_overrides or {}).items()
            )
        )
        b_ovr = tuple(
            sorted(
                ((int(k[0]), int(k[1])), (float(v[0]), float(v[1])))
                for k, v in (rod_bowing_offsets or {}).items()
            )
        )
        return cls(
            name=name.strip(),
            assembly=assembly,
            description=description,
            spacer_grids=tuple(spacer_grids) if spacer_grids is not None else None,
            local_blockages=tuple(local_blockages) if local_blockages is not None else (),
            lower_nozzle_k=lower_nozzle_k,
            lower_nozzle_blockage=lower_nozzle_blockage,
            lower_nozzle_length=lower_nozzle_length,
            upper_nozzle_k=upper_nozzle_k,
            upper_nozzle_blockage=upper_nozzle_blockage,
            upper_nozzle_length=upper_nozzle_length,
            rod_diameter_overrides=d_ovr,
            rod_bowing_offsets=b_ovr,
            fuel_spec=fuel_spec,
        )


@dataclass(frozen=True)
class RodTopology:
    """Arbitrary SoA rod <-> subchannel topology for 1D radial conduction and mapping."""

    rod_ch_ptr: NDArray[np.int32]         # (n_rods_tot + 1,)
    rod_ch_indices: NDArray[np.int32]     # (nnz,)
    rod_ch_weights: NDArray[np.float64]   # (nnz,) — sums to 1.0 per rod
    rod_power_scale: NDArray[np.float64]  # (n_rods_tot,) — 1.0 pin, 0.5/0.25 sym., N_fuel coarse
    rod_is_guide_tube: NDArray[np.bool_]  # (n_rods_tot,)
    rod_assembly_idx: NDArray[np.int32]   # (n_rods_tot,) — index into CoreModel.assembly_slots
    rod_xy: NDArray[np.float64]           # (n_rods_tot, 2) [m]
    rod_local_ij: NDArray[np.int32]       # (n_rods_tot, 2) — (ry, rx) or (-1, -1) in coarse
    rod_is_coarse: NDArray[np.bool_]      # (n_rods_tot,)
    rod_diameter: NDArray[np.float64] | None = None          # (n_rods_tot,) [m] (v0.3.2)
    rod_has_diameter_override: NDArray[np.bool_] | None = None  # (n_rods_tot,) (v0.3.2)

    @property
    def n_rods(self) -> int:
        return int(self.rod_ch_ptr.shape[0] - 1)


@dataclass(frozen=True)
class AssemblySlotInfo:
    """Metadata for an active fuel assembly present in the simulated domain."""

    slot_index: int
    ay: int
    ax: int
    fidelity: str
    bounds: tuple[float, float, float, float]  # (x0, y0, x1, y1) [m]
    area_fraction: float  # 1.0 full, 0.5 half assembly, 0.25 quarter assembly
    ny_local: int
    nx_local: int
    channel_ids: tuple[int, ...]
    local_grid_channel_ids: tuple[tuple[int, ...], ...]  # (ny_local, nx_local) -> ch_id global
    n_fuel_rods_equiv: float
    spider_insertion: float
    assembly_type: str = "default"
    assembly_type_id: int = 0


@dataclass(frozen=True)
class AssemblySummary:
    """Aggregated thermal-hydraulic summary per fuel assembly (post-processing and GUI)."""

    slot_index: int
    ay: int
    ax: int
    fidelity: str
    power_w: float
    mass_flow_in_kg_s: float
    mass_flow_out_kg_s: float
    t_in_avg_k: float
    t_out_avg_k: float
    t_out_max_k: float
    max_void: float
    min_dnbr: float
    f_delta_h_max: float
    delta_p_pa: float
    max_t_fuel_centerline_k: float
    max_t_clad_outer_k: float
    spider_insertion: float
    has_inlet_blockage: bool
    has_outlet_blockage: bool
    assembly_type: str = "default"
    has_axial_blockage: bool = False


@dataclass(frozen=True)
class CoreModel:
    """Compiled multi-scale core model (Ring 2) ready for SubchannelSession/VTK/GUI."""

    name: str
    symmetry: str
    symmetry_factor: float  # 1.0 for full, 4.0 for quarter
    boundary_mode: str
    assembly_pitch: float
    pin_pitch: float
    rod_diameter: float
    guide_tube_diameter: float
    height: float
    core_grid_shape: tuple[int, int]  # (n_ay, n_ax) of the full core
    core_mask: NDArray[np.bool_]
    geometry: SubchannelGeometry
    rod_topology: RodTopology
    assembly_slots: tuple[AssemblySlotInfo, ...]
    # 2D spatial metadata of subchannels (for multi-scale VTK and GUI)
    channel_bounds: NDArray[np.float64]       # (n_ch, 4) -> x0, y0, x1, y1 [m]
    channel_assembly_idx: NDArray[np.int32]   # (n_ch,) -> index into assembly_slots (-1 for bypass)
    channel_fidelity_code: NDArray[np.int8]   # (n_ch,) -> 0=bypass, 1=lumped_1ch, 2=lumped_4ch, 3=pin
    channel_is_bypass: NDArray[np.bool_]      # (n_ch,)
    bypass_channel_id: int | None
    bypass_spec: CoreBypassSpec | None
    lower_nozzle: LowerNozzleSpec | None
    upper_nozzle: UpperNozzleSpec | None
    _slot_by_coord: dict[tuple[int, int], int] = field(default_factory=dict, repr=False)
    # Per-assembly-type heterogeneity metadata (v0.3.2)
    assembly_type_names: tuple[str, ...] = ("default",)
    channel_assembly_type_id: NDArray[np.int32] | None = None
    type_fuel_specs: tuple[FuelRodSpec | None, ...] = (None,)
    slot_has_axial_blockage: tuple[bool, ...] = ()
    is_heterogeneous: bool = False
    # Base upper-nozzle and RCCA spider metadata for dynamic updates (v0.4.0)
    channel_outlet_k_base: NDArray[np.float64] | None = None
    channel_outlet_eps_base: NDArray[np.float64] | None = None
    channel_spider_weight: NDArray[np.float64] | None = None

    def outer_perimeter_per_channel(self) -> NDArray[np.float64]:
        """Return exposed outer core baffle perimeter [m] for each subchannel (0 for interior/bypass).

        Used by §12.12.3 core lateral heat-loss boundary conditions (convective or fixed flux/power).
        """
        n_ch = self.geometry.n_ch
        p_ext = np.zeros(n_ch, dtype=np.float64)
        n_ay, n_ax = self.core_grid_shape
        quarter = self.symmetry == "quarter"
        tol = 1.0e-7

        for i in range(n_ch):
            if self.channel_is_bypass[i]:
                continue
            s_idx = int(self.channel_assembly_idx[i])
            if s_idx < 0 or s_idx >= len(self.assembly_slots):
                continue
            slot = self.assembly_slots[s_idx]
            ay, ax = slot.ay, slot.ax
            sx0, sy0, sx1, sy1 = slot.bounds
            x0, y0, x1, y1 = (
                float(self.channel_bounds[i, 0]),
                float(self.channel_bounds[i, 1]),
                float(self.channel_bounds[i, 2]),
                float(self.channel_bounds[i, 3]),
            )

            has_left = ax > 0 and bool(self.core_mask[ay, ax - 1])
            has_right = ax + 1 < n_ax and bool(self.core_mask[ay, ax + 1])
            has_bot = ay > 0 and bool(self.core_mask[ay - 1, ax])
            has_top = ay + 1 < n_ay and bool(self.core_mask[ay + 1, ax])

            baffle_left = (not has_left) and not (quarter and abs(sx0) <= tol)
            baffle_right = not has_right
            baffle_bot = (not has_bot) and not (quarter and abs(sy0) <= tol)
            baffle_top = not has_top

            if baffle_left and abs(x0 - sx0) <= tol:
                p_ext[i] += max(y1 - y0, 0.0)
            if baffle_right and abs(x1 - sx1) <= tol:
                p_ext[i] += max(y1 - y0, 0.0)
            if baffle_bot and abs(y0 - sy0) <= tol:
                p_ext[i] += max(x1 - x0, 0.0)
            if baffle_top and abs(y1 - sy1) <= tol:
                p_ext[i] += max(x1 - x0, 0.0)

        return p_ext

    def with_spider_insertion(
        self,
        insertion: float | Mapping[tuple[int, int], float],
    ) -> SubchannelGeometry:
        """Recompute `outlet_k_loss` and `outlet_blocked` for a new RCCA spider insertion."""
        if self.upper_nozzle is None or self.upper_nozzle.spider is None:
            raise ValueError(
                "with_spider_insertion requires `upper_nozzle.spider` to be configured in CoreModel."
            )
        if (
            self.channel_outlet_k_base is None
            or self.channel_outlet_eps_base is None
            or self.channel_spider_weight is None
        ):
            raise ValueError("Base spider metadata missing from this CoreModel.")

        spider = self.upper_nozzle.spider
        n_ch = self.geometry.n_ch
        outlet_k = self.geometry.outlet_k_loss.copy()
        outlet_blk = self.geometry.outlet_blocked.copy()

        ins_map: dict[tuple[int, int], float] | None = None
        ins_scalar = 0.0
        if isinstance(insertion, Mapping):
            ins_map = {(int(k[0]), int(k[1])): float(v) for k, v in insertion.items()}
        else:
            ins_scalar = float(insertion)

        slot_ins: list[float] = []
        for slot in self.assembly_slots:
            if ins_map is not None:
                val = ins_map.get((slot.ay, slot.ax), slot.spider_insertion)
            else:
                val = ins_scalar
            slot_ins.append(min(1.0, max(0.0, float(val))))

        for i in range(n_ch):
            if bool(self.channel_is_bypass[i]):
                continue
            s_idx = int(self.channel_assembly_idx[i])
            sp_factor = 0.0
            if s_idx >= 0:
                sp_factor = float(spider_proximity_factor(slot_ins[s_idx], spider.decay_fraction))
            sp_w = float(self.channel_spider_weight[i])
            sp_eps = sp_factor * sp_w * spider.blockage_seated
            sp_k = sp_factor * sp_w * spider.k_seated
            eps_raw = min(1.0, max(0.0, float(self.channel_outlet_eps_base[i])))
            eps_tot = min(1.0, eps_raw + sp_eps)
            if eps_raw >= 1.0 - 1.0e-6 or eps_tot >= 1.0 - 1.0e-6:
                outlet_blk[i] = 1
                outlet_k[i] = 0.0
            else:
                outlet_blk[i] = 0
                outlet_k[i] = max(
                    0.0,
                    float(self.channel_outlet_k_base[i])
                    + float(blockage_loss_coefficient(eps_tot))
                    + sp_k,
                )

        return replace(self.geometry, outlet_k_loss=outlet_k, outlet_blocked=outlet_blk)

    def resolve_rod_fuel_arrays(
        self, default_spec: FuelRodSpec
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """Resolve contiguous SoA arrays `(r_fuel, r_clad_inner, r_clad_outer, h_gap)` per rod.

        Preserves bit-for-bit equivalence with `default_spec` on homogeneous cores without overrides.
        """
        topo = self.rod_topology
        n_rods = topo.n_rods
        r_fuel = np.full(n_rods, default_spec.r_fuel, dtype=np.float64)
        r_ci = np.full(n_rods, default_spec.r_clad_inner, dtype=np.float64)
        r_co = np.full(n_rods, default_spec.r_clad_outer, dtype=np.float64)
        h_gap = np.full(n_rods, default_spec.h_gap, dtype=np.float64)

        has_custom_specs = any(fs is not None for fs in self.type_fuel_specs)
        has_diam_ovr = (
            topo.rod_has_diameter_override is not None
            and bool(np.any(topo.rod_has_diameter_override))
        )
        if not self.is_heterogeneous and not has_custom_specs and not has_diam_ovr:
            return r_fuel, r_ci, r_co, h_gap

        rod_assy = topo.rod_assembly_idx
        rod_gt = topo.rod_is_guide_tube
        rod_d = topo.rod_diameter
        rod_d_ovr = topo.rod_has_diameter_override

        for r in range(n_rods):
            if rod_gt[r]:
                continue
            s_idx = int(rod_assy[r])
            if s_idx < 0 or s_idx >= len(self.assembly_slots):
                continue
            slot = self.assembly_slots[s_idx]
            t_id = slot.assembly_type_id
            explicit_fs = (
                self.type_fuel_specs[t_id]
                if 0 <= t_id < len(self.type_fuel_specs)
                else None
            )
            fs = explicit_fs if explicit_fs is not None else default_spec
            rf_v = fs.r_fuel
            rci_v = fs.r_clad_inner
            rco_v = fs.r_clad_outer
            hg_v = fs.h_gap

            is_pin_ovr = bool(rod_d_ovr[r]) if rod_d_ovr is not None else False
            if rod_d is not None and (is_pin_ovr or (explicit_fs is None and t_id > 0)):
                rco_target = 0.5 * float(rod_d[r])
                if abs(rco_target - rco_v) > 1.0e-7 and rco_target > 1.0e-5:
                    if is_pin_ovr and rco_target > rco_v:
                        # Ballooning/swelling: pellet keeps r_fuel, cladding shifts outward
                        t_clad = max(rco_v - rci_v, 1.0e-5)
                        rci_new = max(rf_v + 1.0e-5, rco_target - t_clad)
                        if rci_new < rco_target - 1.0e-6:
                            rci_v = rci_new
                            rco_v = rco_target
                    else:
                        # Design rod with different diameter without explicit fuel_spec: proportional scaling
                        sc = rco_target / rco_v
                        rf_v *= sc
                        rci_v *= sc
                        rco_v = rco_target

            r_fuel[r] = rf_v
            r_ci[r] = rci_v
            r_co[r] = rco_v
            h_gap[r] = hg_v

        return r_fuel, r_ci, r_co, h_gap

    def resolve_rod_material_arrays(
        self, default_spec: FuelRodSpec
    ) -> tuple[CompiledMaterialBank, NDArray[np.int32], NDArray[np.int32]]:
        """Resolve `(CompiledMaterialBank, rod_fuel_mat_id, rod_clad_mat_id)` per rod in the core.

        Supports mixed heterogeneous cores (e.g., UO2 + MOX or Zircaloy-4 + FeCrAl in the same core)
        while preserving a pure SoA layout for the `@njit` kernel.
        """
        topo = self.rod_topology
        n_rods = topo.n_rods
        has_custom_specs = any(fs is not None for fs in self.type_fuel_specs)
        if not has_custom_specs:
            return (
                default_spec.resolve_full_material_bank(),
                np.zeros(n_rods, dtype=np.int32),
                np.ones(n_rods, dtype=np.int32),
            )

        specs_list: list[ThermalConductivitySpec] = []
        dens_list: list[float] = []
        cp_list: list[ThermalConductivitySpec] = []
        key_to_id: dict[tuple[object, ...], int] = {}

        def _register(fs: FuelRodSpec, is_fuel: bool) -> int:
            db_path = fs.materials_db_path or default_spec.materials_db_path
            if fs.constant_k:
                k_val = fs.k_fuel_const if is_fuel else fs.k_clad_const
                k_key: tuple[object, ...] = ("const", float(k_val))
            else:
                mat_name = fs.fuel_material if is_fuel else fs.clad_material
                por = fs.fuel_porosity if is_fuel else None
                k_key = ("db", db_path or "", mat_name.strip().lower(), por)
            if fs.constant_rho_cp:
                rho_c = fs.rho_fuel_const if is_fuel else fs.rho_clad_const
                cp_c = fs.cp_fuel_const if is_fuel else fs.cp_clad_const
                c_key: tuple[object, ...] = ("const_rc", float(rho_c), float(cp_c))
            else:
                mat_name = fs.fuel_material if is_fuel else fs.clad_material
                c_key = ("db_rc", db_path or "", mat_name.strip().lower())
            key = k_key + c_key
            if key in key_to_id:
                return key_to_id[key]
            db = MaterialDatabase.load(db_path)
            if is_fuel:
                tc = db.resolve_conductivity_spec(
                    fs.fuel_material,
                    porosity_override=fs.fuel_porosity,
                    constant_k=fs.constant_k,
                    k_const=fs.k_fuel_const,
                )
                if fs.constant_rho_cp:
                    rho_v = float(fs.rho_fuel_const)
                    cp_spec = ThermalConductivitySpec(
                        law="constant", k_const=float(fs.cp_fuel_const)
                    )
                else:
                    rho_v = db.get(fs.fuel_material).density_ref
                    cp_spec = db.resolve_cp_spec(fs.fuel_material)
            else:
                tc = db.resolve_conductivity_spec(
                    fs.clad_material,
                    constant_k=fs.constant_k,
                    k_const=fs.k_clad_const,
                )
                if fs.constant_rho_cp:
                    rho_v = float(fs.rho_clad_const)
                    cp_spec = ThermalConductivitySpec(
                        law="constant", k_const=float(fs.cp_clad_const)
                    )
                else:
                    rho_v = db.get(fs.clad_material).density_ref
                    cp_spec = db.resolve_cp_spec(fs.clad_material)
            mid = len(specs_list)
            specs_list.append(tc)
            dens_list.append(rho_v)
            cp_list.append(cp_spec)
            key_to_id[key] = mid
            return mid

        def_fuel_id = _register(default_spec, True)
        def_clad_id = _register(default_spec, False)
        rod_fuel_ids = np.full(n_rods, def_fuel_id, dtype=np.int32)
        rod_clad_ids = np.full(n_rods, def_clad_id, dtype=np.int32)

        type_ids_map: list[tuple[int, int]] = []
        for fs in self.type_fuel_specs:
            if fs is None:
                type_ids_map.append((def_fuel_id, def_clad_id))
            else:
                type_ids_map.append((_register(fs, True), _register(fs, False)))

        rod_assy = topo.rod_assembly_idx
        for r in range(n_rods):
            s_idx = int(rod_assy[r])
            if 0 <= s_idx < len(self.assembly_slots):
                t_id = self.assembly_slots[s_idx].assembly_type_id
                if 0 <= t_id < len(type_ids_map):
                    rod_fuel_ids[r], rod_clad_ids[r] = type_ids_map[t_id]

        bank = MaterialDatabase.default().compile_thermal_specs(specs_list, dens_list, cp_list)
        return bank, rod_fuel_ids, rod_clad_ids

    @property
    def n_assemblies(self) -> int:
        return len(self.assembly_slots)

    def get_slot(self, ay: int, ax: int) -> AssemblySlotInfo:
        idx = self._slot_by_coord.get((ay, ax))
        if idx is None:
            raise KeyError(f"Assembly ({ay}, {ax}) does not belong to the simulated domain.")
        return self.assembly_slots[idx]

    def map_rod_power_to_subchannels(
        self, q_rod_physical: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Map physical linear rod power (n_z, n_rods_tot) to subchannels (n_z, n_ch)."""
        n_z = self.geometry.n_z
        n_rods = self.rod_topology.n_rods
        arr = np.asarray(q_rod_physical, dtype=np.float64)
        if arr.shape != (n_z, n_rods):
            raise ValueError(
                f"q_rod_physical must have shape ({n_z}, {n_rods}), got {arr.shape}."
            )
        q_ch = np.zeros((n_z, self.geometry.n_ch), dtype=np.float64)
        ptr = self.rod_topology.rod_ch_ptr
        idx_arr = self.rod_topology.rod_ch_indices
        w_arr = self.rod_topology.rod_ch_weights
        scales = self.rod_topology.rod_power_scale
        is_gt = self.rod_topology.rod_is_guide_tube

        for r in range(n_rods):
            if is_gt[r] or scales[r] <= 0.0:
                continue
            q_eff = scales[r] * arr[:, r]
            for k in range(int(ptr[r]), int(ptr[r + 1])):
                q_ch[:, int(idx_arr[k])] += float(w_arr[k]) * q_eff
        return q_ch

    def build_core_power(
        self,
        total_power_w: float,
        *,
        is_full_core_power: bool = False,
        radial_profile: str = "uniform",
        radial_peaking_factor: float = 1.30,
        assembly_power_map: NDArray[np.float64] | Mapping[tuple[int, int], float] | None = None,
        intra_assembly_profile: str = "uniform",
        intra_peaking_factor: float = 1.0,
        axial_profile: str = "sine",
        axial_sine_shift: float = 0.0,
        axial_poly_coeffs: Sequence[float] | None = None,
        axial_poly_coord: str = "normalized",
        assembly_axial_profiles: Mapping[tuple[int, int], Sequence[float]] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Build hierarchical `(q_ch, q_rod_physical)` with exact total power conservation.

        Args:
            total_power_w: Total thermal power [W]. If ``is_full_core_power=True`` in ``quarter``
                symmetry, it is automatically divided by 4.0.
            radial_profile: ``"uniform"``, ``"cosine"``, ``"beavrs"``, or ``"custom"``.
            assembly_power_map: Matrix ``(n_ay, n_ax)`` or dict ``{(ay, ax): factor}``.
            intra_assembly_profile: ``"uniform"`` or ``"cosine"`` in ``pin_by_pin`` blocks.
            axial_profile: ``"sine"``, ``"uniform"``, or ``"polynomial"``.
            axial_sine_shift: Dimensionless peak dislocation ``(z_peak - H/2) / H`` in ``[-0.45, +0.45]``.
            axial_poly_coeffs: Up to 5 coefficients ``[c0..c4]`` for 4th-order polynomial profile.
            axial_poly_coord: ``"normalized"`` (``z/H``) or ``"z_m"`` (physical ``z`` [m]).
        """
        if total_power_w < 0.0 or not math.isfinite(total_power_w):
            raise ValueError(f"total_power_w must be finite and >= 0, got {total_power_w}.")

        domain_power_w = total_power_w / self.symmetry_factor if is_full_core_power else total_power_w
        n_z = self.geometry.n_z
        dz = self.geometry.dz
        z_nodes = self.geometry.z_nodes
        height_eff = float(z_nodes[-1] - z_nodes[0])

        ax_base = build_axial_power_factors(
            z_nodes,
            axial_profile=axial_profile,
            axial_sine_shift=axial_sine_shift,
            axial_poly_coeffs=axial_poly_coeffs,
            axial_poly_coord=axial_poly_coord,
        )

        # Radial factors per assembly (in the simulated domain)
        rad_key = radial_profile.strip().lower()
        n_ay, n_ax = self.core_grid_shape
        assy_factors = np.ones(self.n_assemblies, dtype=np.float64)

        if rad_key == "custom" or assembly_power_map is not None:
            if assembly_power_map is None:
                raise ValueError("radial_profile='custom' requires `assembly_power_map`.")
            if isinstance(assembly_power_map, Mapping):
                for s in self.assembly_slots:
                    assy_factors[s.slot_index] = float(assembly_power_map.get((s.ay, s.ax), 1.0))
            else:
                arr_map = np.asarray(assembly_power_map, dtype=np.float64)
                if arr_map.shape != (n_ay, n_ax):
                    raise ValueError(
                        f"assembly_power_map must have shape {(n_ay, n_ax)}, got {arr_map.shape}."
                    )
                for s in self.assembly_slots:
                    assy_factors[s.slot_index] = float(arr_map[s.ay, s.ax])
        elif rad_key == "beavrs":
            if (n_ay, n_ax) != (15, 15):
                raise ValueError("radial_profile='beavrs' requires a 15x15 grid.")
            bmap = build_beavrs_radial_power_map()
            for s in self.assembly_slots:
                assy_factors[s.slot_index] = float(bmap[s.ay, s.ax])
        elif rad_key == "cosine":
            cy = 0.5 * (n_ay - 1)
            cx = 0.5 * (n_ax - 1)
            r_max = max(
                1.0,
                max(math.hypot(s.ay - cy, s.ax - cx) for s in self.assembly_slots) + 0.5,
            )
            radii = np.array(
                [math.hypot(s.ay - cy, s.ax - cx) / r_max for s in self.assembly_slots],
                dtype=np.float64,
            )
            weights = np.array([s.n_fuel_rods_equiv for s in self.assembly_slots], dtype=np.float64)

            def _eval_r(gamma: float) -> tuple[NDArray[np.float64], float]:
                raw = np.cos(gamma * radii)
                mean_w = float(np.sum(raw * weights) / max(float(np.sum(weights)), 1e-12))
                norm = raw / max(mean_w, 1e-12)
                return norm, float(np.max(norm))

            if radial_peaking_factor <= 1.0 or self.n_assemblies <= 1:
                assy_factors[:] = 1.0
            else:
                g_hi = 0.49 * math.pi
                norm_hi, pk_hi = _eval_r(g_hi)
                if radial_peaking_factor >= pk_hi:
                    assy_factors[:] = norm_hi
                else:
                    lo, hi = 0.0, g_hi
                    for _ in range(50):
                        mid = 0.5 * (lo + hi)
                        _, pk = _eval_r(mid)
                        if pk < radial_peaking_factor:
                            lo = mid
                        else:
                            hi = mid
                    assy_factors[:], _ = _eval_r(0.5 * (lo + hi))
        elif rad_key == "uniform":
            assy_factors[:] = 1.0
        else:
            raise ValueError(
                f"Invalid radial_profile: '{radial_profile}'. "
                "Use 'uniform', 'cosine', 'beavrs', or 'custom'."
            )

        if np.any(assy_factors < 0.0) or not np.all(np.isfinite(assy_factors)):
            raise ValueError("Radial power factors contain invalid/negative values.")

        # Direct gamma heating factor in the bypass channel (if enabled)
        gamma_frac = (
            self.bypass_spec.gamma_heating_fraction
            if (self.bypass_channel_id is not None and self.bypass_spec is not None)
            else 0.0
        )
        active_power_w = domain_power_w * (1.0 - gamma_frac)
        bypass_power_w = domain_power_w * gamma_frac

        # Assemble unnormalized per-rod weights (n_z, n_rods)
        n_rods = self.rod_topology.n_rods
        q_rod_raw = np.zeros((n_z, n_rods), dtype=np.float64)

        intra_key = intra_assembly_profile.strip().lower()
        if intra_key not in ("uniform", "cosine"):
            raise ValueError(
                f"Invalid intra_assembly_profile: '{intra_assembly_profile}'. "
                "Use 'uniform' or 'cosine'."
            )

        # Custom per-assembly axial profiles (if provided)
        slot_axial: dict[int, NDArray[np.float64]] = {}
        if assembly_axial_profiles is not None:
            for (ay, ax), prof in assembly_axial_profiles.items():
                if (ay, ax) in self._slot_by_coord:
                    p_arr = np.asarray(prof, dtype=np.float64).ravel()
                    if p_arr.shape != (n_z,):
                        raise ValueError(
                            f"Axial profile at {(ay, ax)} must have length {n_z}, got {p_arr.shape}."
                        )
                    p_mean = float(np.sum(p_arr * dz) / max(height_eff, 1e-12))
                    slot_axial[self._slot_by_coord[(ay, ax)]] = p_arr / max(p_mean, 1e-12)

        # Pre-compute cosine intra-assembly profile (if requested)
        slot_centers = {
            s.slot_index: (0.5 * (s.bounds[0] + s.bounds[2]), 0.5 * (s.bounds[1] + s.bounds[3]))
            for s in self.assembly_slots
        }
        half_p = 0.5 * self.assembly_pitch
        is_gt = self.rod_topology.rod_is_guide_tube
        rod_assy = self.rod_topology.rod_assembly_idx
        rod_xy = self.rod_topology.rod_xy
        rod_coarse = self.rod_topology.rod_is_coarse
        scales = self.rod_topology.rod_power_scale

        # Compute normalized intra-assembly factor per assembly
        intra_rod_factor = np.ones(n_rods, dtype=np.float64)
        if intra_key == "cosine" and intra_peaking_factor > 1.0:
            for s in self.assembly_slots:
                if s.fidelity != "pin_by_pin":
                    continue
                mask_r = (rod_assy == s.slot_index) & (~is_gt) & (~rod_coarse)
                if not np.any(mask_r):
                    continue
                cx_s, cy_s = slot_centers[s.slot_index]
                ux = np.clip((rod_xy[mask_r, 0] - cx_s) / max(half_p, 1e-9), -1.0, 1.0)
                uy = np.clip((rod_xy[mask_r, 1] - cy_s) / max(half_p, 1e-9), -1.0, 1.0)
                w_r = scales[mask_r]

                def _eval_intra(
                    g: float,
                    ux_v: NDArray[np.float64] = ux,
                    uy_v: NDArray[np.float64] = uy,
                    w_v: NDArray[np.float64] = w_r,
                ) -> tuple[NDArray[np.float64], float]:
                    raw_i = np.cos(g * ux_v) * np.cos(g * uy_v)
                    m_i = float(np.sum(raw_i * w_v) / max(float(np.sum(w_v)), 1e-12))
                    norm_i = raw_i / max(m_i, 1e-12)
                    return norm_i, float(np.max(norm_i))

                lo_i, hi_i = 0.0, 0.49 * math.pi
                norm_hi_i, pk_hi_i = _eval_intra(hi_i)
                if intra_peaking_factor >= pk_hi_i:
                    intra_rod_factor[mask_r] = norm_hi_i
                else:
                    for _ in range(45):
                        mid_i = 0.5 * (lo_i + hi_i)
                        _, pk_i = _eval_intra(mid_i)
                        if pk_i < intra_peaking_factor:
                            lo_i = mid_i
                        else:
                            hi_i = mid_i
                    intra_rod_factor[mask_r], _ = _eval_intra(0.5 * (lo_i + hi_i))

        for r in range(n_rods):
            if is_gt[r]:
                continue
            s_idx = int(rod_assy[r])
            ax_vec = slot_axial.get(s_idx, ax_base)
            q_rod_raw[:, r] = assy_factors[s_idx] * intra_rod_factor[r] * ax_vec

        # Normalize exactly to active_power_w
        raw_total_w = float(np.sum((q_rod_raw * scales[None, :]) * dz[:, None]))
        if raw_total_w > 0.0 and active_power_w > 0.0:
            q_rod_physical = q_rod_raw * (active_power_w / raw_total_w)
        else:
            q_rod_physical = np.zeros_like(q_rod_raw)

        q_ch = self.map_rod_power_to_subchannels(q_rod_physical)
        if self.bypass_channel_id is not None and bypass_power_w > 0.0:
            q_ch[:, self.bypass_channel_id] = (bypass_power_w / height_eff) * ax_base

        return np.ascontiguousarray(q_ch, dtype=np.float64), np.ascontiguousarray(
            q_rod_physical, dtype=np.float64
        )

    def build_inlet_conditions(
        self,
        total_mass_flow_kg_s: float,
        t_inlet_k: float,
        p_out_pa: float,
        fluid: FluidTable2D,
        *,
        is_full_core_flow: bool = False,
        assembly_t_inlet_k: Mapping[tuple[int, int], float] | None = None,
        assembly_flow_factors: Mapping[tuple[int, int], float] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
        """Build `(mass_flow_in, enthalpy_in, pressure_out)` respecting bypass, blockages, and tilt."""
        if total_mass_flow_kg_s <= 0.0 or not math.isfinite(total_mass_flow_kg_s):
            raise ValueError("total_mass_flow_kg_s must be positive and finite.")
        m_dom = (
            total_mass_flow_kg_s / self.symmetry_factor
            if is_full_core_flow
            else total_mass_flow_kg_s
        )
        n_ch = self.geometry.n_ch
        m_in = np.zeros(n_ch, dtype=np.float64)

        byp_id = self.bypass_channel_id
        byp_open = byp_id is not None and self.geometry.inlet_blocked[byp_id] == 0
        byp_frac = (
            self.bypass_spec.flow_fraction
            if (byp_open and self.bypass_spec is not None)
            else 0.0
        )

        if byp_open and byp_id is not None:
            m_in[byp_id] = m_dom * byp_frac

        m_active_tot = m_dom * (1.0 - byp_frac)
        weights = np.zeros(n_ch, dtype=np.float64)
        for i in range(n_ch):
            if self.channel_is_bypass[i] or self.geometry.inlet_blocked[i] != 0:
                continue
            s_idx = int(self.channel_assembly_idx[i])
            factor = 1.0
            if assembly_flow_factors is not None and s_idx >= 0:
                slot = self.assembly_slots[s_idx]
                factor = max(0.0, float(assembly_flow_factors.get((slot.ay, slot.ax), 1.0)))
            weights[i] = float(self.geometry.area[i]) * factor

        w_sum = float(np.sum(weights))
        if w_sum <= 0.0:
            raise ValueError("No active open channel at inlet to receive flow.")
        m_in += m_active_tot * (weights / w_sum)

        # Convert inlet temperatures to enthalpies using FluidTable2D
        h_cache: dict[float, float] = {}

        def _t_to_h(t_target: float) -> float:
            key = round(t_target, 6)
            if key in h_cache:
                return h_cache[key]
            lo = fluid.h_min
            hi = fluid.h_max
            for _ in range(55):
                mid = 0.5 * (lo + hi)
                t_val = float(
                    interp_bilinear(
                        fluid.temp, p_out_pa, mid, fluid.p_min, fluid.dp, fluid.h_min, fluid.dh
                    )
                )
                if t_val < t_target:
                    lo = mid
                else:
                    hi = mid
            h_res = 0.5 * (lo + hi)
            h_cache[key] = h_res
            return h_res

        h_default = _t_to_h(t_inlet_k)
        h_in = np.full(n_ch, h_default, dtype=np.float64)
        if assembly_t_inlet_k:
            for i in range(n_ch):
                s_idx = int(self.channel_assembly_idx[i])
                if s_idx < 0:
                    continue
                slot = self.assembly_slots[s_idx]
                t_loc = assembly_t_inlet_k.get((slot.ay, slot.ax))
                if t_loc is not None:
                    h_in[i] = _t_to_h(float(t_loc))

        return m_in, h_in, float(p_out_pa)

    def summarize_by_assembly(
        self,
        state: SubchannelState,
        fuel_state: Any | None = None,
    ) -> list[AssemblySummary]:
        """Aggregate thermal-hydraulic KPIs per fuel assembly for analysis and GUI."""
        summaries: list[AssemblySummary] = []
        dz = self.geometry.dz
        rod_assy = self.rod_topology.rod_assembly_idx
        rod_gt = self.rod_topology.rod_is_guide_tube

        # Ownership fraction per channel (avoids double-counting shared channels in shared_boundary)
        ch_owners = np.zeros(self.geometry.n_ch, dtype=np.float64)
        for s in self.assembly_slots:
            for cid in s.channel_ids:
                ch_owners[cid] += 1.0
        ch_share = np.where(ch_owners > 0.0, 1.0 / np.maximum(ch_owners, 1.0), 0.0)

        for slot in self.assembly_slots:
            chs = np.asarray(slot.channel_ids, dtype=np.int32)
            sh = ch_share[chs]
            m_in_c = state.mass_flow[0, chs] * sh
            m_out_c = state.mass_flow[-1, chs] * sh
            m_in_sum = float(np.sum(m_in_c))
            m_out_sum = float(np.sum(m_out_c))

            power_w = float(np.sum((state.linear_power[:, chs] * sh[None, :]) * dz[:, None]))
            t_in_avg = (
                float(np.sum(m_in_c * state.temperature[0, chs]) / max(m_in_sum, 1e-30))
                if m_in_sum > 0.0
                else float(np.mean(state.temperature[0, chs]))
            )
            t_out_avg = (
                float(np.sum(m_out_c * state.temperature[-1, chs]) / max(m_out_sum, 1e-30))
                if m_out_sum > 0.0
                else float(np.mean(state.temperature[-1, chs]))
            )
            t_out_max = float(np.max(state.temperature[-1, chs]))
            max_void = float(np.max(state.void_fraction[:, chs]))

            dnbr_sub = state.dnbr[:, chs]
            fin_dnbr = dnbr_sub[np.isfinite(dnbr_sub) & (dnbr_sub < 1.0e6)]
            min_dnbr = float(np.min(fin_dnbr)) if fin_dnbr.size > 0 else 1.0e6
            fdh_max = float(np.max(state.f_delta_h[-1, chs]))
            dp_pa = float(np.mean(state.pressure_drop_total[-1, chs]))

            max_t_fuel = t_out_max
            max_t_clad = t_out_max
            if fuel_state is not None:
                rmask = (rod_assy == slot.slot_index) & (~rod_gt)
                if np.any(rmask):
                    max_t_fuel = float(np.max(fuel_state.t_fuel_centerline[:, rmask]))
                    max_t_clad = float(np.max(fuel_state.t_clad_outer[:, rmask]))
            else:
                tc_sub = state.t_clad_outer[:, chs]
                tf_sub = state.t_fuel_avg[:, chs]
                if np.any(tc_sub > 0.0):
                    max_t_clad = float(np.max(tc_sub))
                if np.any(tf_sub > 0.0):
                    max_t_fuel = float(np.max(tf_sub))

            has_in_blk = bool(
                np.any(self.geometry.inlet_blocked[chs] != 0)
                or np.any(
                    self.geometry.inlet_k_loss[chs]
                    > (self.lower_nozzle.k_base + 1e-9 if self.lower_nozzle else 1e-9)
                )
            )
            has_out_blk = bool(
                np.any(self.geometry.outlet_blocked[chs] != 0)
                or np.any(
                    self.geometry.outlet_k_loss[chs]
                    > (self.upper_nozzle.k_base + 1e-9 if self.upper_nozzle else 1e-9)
                )
            )

            has_ax_blk = (
                bool(self.slot_has_axial_blockage[slot.slot_index])
                if slot.slot_index < len(self.slot_has_axial_blockage)
                else False
            )

            summaries.append(
                AssemblySummary(
                    slot_index=slot.slot_index,
                    ay=slot.ay,
                    ax=slot.ax,
                    fidelity=slot.fidelity,
                    power_w=power_w,
                    mass_flow_in_kg_s=m_in_sum,
                    mass_flow_out_kg_s=m_out_sum,
                    t_in_avg_k=t_in_avg,
                    t_out_avg_k=t_out_avg,
                    t_out_max_k=t_out_max,
                    max_void=max_void,
                    min_dnbr=min_dnbr,
                    f_delta_h_max=fdh_max,
                    delta_p_pa=dp_pa,
                    max_t_fuel_centerline_k=max_t_fuel,
                    max_t_clad_outer_k=max_t_clad,
                    spider_insertion=slot.spider_insertion,
                    has_inlet_blockage=has_in_blk,
                    has_outlet_blockage=has_out_blk,
                    assembly_type=slot.assembly_type,
                    has_axial_blockage=has_ax_blk,
                )
            )
        return summaries

    def extract_assembly_grid(
        self,
        ay: int,
        ax: int,
        state: SubchannelState,
    ) -> dict[str, Any]:
        """Extract local 2D maps `(ny_local, nx_local)` of an assembly for GUI drill-down."""
        slot = self.get_slot(ay, ax)
        ny, nx = slot.ny_local, slot.nx_local
        ch_grid = np.asarray(slot.local_grid_channel_ids, dtype=np.int32)

        t_out_c = (state.temperature[-1, ch_grid] - 273.15).tolist()
        void_out = state.void_fraction[-1, ch_grid].tolist()
        vel_out = state.axial_velocity[-1, ch_grid].tolist()
        fdh_out = state.f_delta_h[-1, ch_grid].tolist()
        dp_tot_kpa = (state.pressure_drop_total[-1, ch_grid] * 1e-3).tolist()
        inlet_k = self.geometry.inlet_k_loss[ch_grid].tolist()
        outlet_k = self.geometry.outlet_k_loss[ch_grid].tolist()
        inlet_blk = self.geometry.inlet_blocked[ch_grid].tolist()
        outlet_blk = self.geometry.outlet_blocked[ch_grid].tolist()

        dnbr_min_2d = np.empty((ny, nx), dtype=np.float64)
        for iy in range(ny):
            for ix in range(nx):
                cid = int(ch_grid[iy, ix])
                vals = state.dnbr[:, cid]
                fin = vals[np.isfinite(vals) & (vals < 1.0e6)]
                dnbr_min_2d[iy, ix] = float(np.min(fin)) if fin.size > 0 else 20.0

        return {
            "ay": ay,
            "ax": ax,
            "fidelity": slot.fidelity,
            "assembly_type": slot.assembly_type,
            "ny": ny,
            "nx": nx,
            "channel_ids": ch_grid.tolist(),
            "t_out_c": t_out_c,
            "void_out": void_out,
            "vel_out_m_s": vel_out,
            "f_delta_h": fdh_out,
            "dnbr_min": dnbr_min_2d.tolist(),
            "delta_p_kpa": dp_tot_kpa,
            "inlet_k_loss": inlet_k,
            "outlet_k_loss": outlet_k,
            "inlet_blocked": inlet_blk,
            "outlet_blocked": outlet_blk,
        }


# ==================== MULTI-SCALE CORE BUILDER ====================


@dataclass
class _CellRec:
    x0: float
    y0: float
    x1: float
    y1: float
    area: float
    wetted_perim: float
    heated_perim: float
    slot_index: int
    ay: int
    ax: int
    fidelity: str  # "lumped_1ch", "lumped_4ch", "pin_by_pin", "bypass"
    label: str     # "interior", "edge", "corner", "coarse", "bypass"
    iy_local: int
    ix_local: int
    spider_weight: float
    is_bypass: bool = False
    # Unclipped lower bounds (preserve exact physical centroid in quarter symmetry)
    x0_phys: float | None = None
    y0_phys: float | None = None
    # Local nozzle/blockage factors (accumulated over all merged positions)
    inlet_k_extra: float = 0.0
    inlet_eps: float = 0.0
    outlet_k_extra: float = 0.0
    outlet_eps: float = 0.0
    coarse_group_hint: int = 0
    local_keys: list[tuple[int, int, int, int]] = field(default_factory=list)
    # Per-assembly-type heterogeneity metadata (v0.3.2)
    assembly_type_id: int = 0
    type_area_contrib: dict[int, float] = field(default_factory=dict)
    slot_orig_cells: dict[int, tuple[int, int]] = field(default_factory=dict)


@dataclass
class _CompiledAssemblyType:
    """Local geometric precomputation `[0, P_assy] x [0, P_assy]` for an assembly type."""

    type_id: int
    spec: CoreAssemblyTypeSpec
    n_rods: int
    n_side: int
    pin_p: float
    w_edge: float
    local_edges: NDArray[np.float64]
    gt_mask: NDArray[np.bool_]
    pin_radii: NDArray[np.float64]
    pin_has_diam_ovr: NDArray[np.bool_]
    pin_x_loc: NDArray[np.float64]
    pin_y_loc: NDArray[np.float64]
    has_bowing: bool
    base_cell_area: NDArray[np.float64]
    base_cell_pw_rod: NDArray[np.float64]
    base_cell_ph: NDArray[np.float64]
    base_cell_has_gt: NDArray[np.bool_]
    base_cell_fuel_equiv: NDArray[np.float64]
    pin_cell_weights: dict[tuple[int, int], list[tuple[int, int, float]]]
    coarse_free_frac: float
    spacer_grids: tuple[SpacerGridSpec, ...]
    local_blockages: tuple[LocalAxialBlockageSpec, ...]


def _compile_assembly_type(
    type_id: int,
    spec: CoreAssemblyTypeSpec,
    p_assy: float,
    default_spacer_grids: tuple[SpacerGridSpec, ...],
) -> _CompiledAssemblyType:
    """Precompute base subchannels, exact bowing, and clearance checks for an assembly type."""
    assy = spec.assembly
    n_rods = assy.n_rods
    pin_p = assy.pitch
    g_inter = p_assy - n_rods * pin_p
    if g_inter < -1.0e-12:
        raise ValueError(
            f"Assembly type '{spec.name}' has n_rods*pitch = {n_rods * pin_p * 1e3:.3f} mm "
            f"> assembly_pitch = {p_assy * 1e3:.3f} mm."
        )
    w_edge = 0.5 * pin_p + 0.5 * max(0.0, g_inter)
    n_side = n_rods + 1
    local_widths = np.full(n_side, pin_p, dtype=np.float64)
    local_widths[0] = w_edge
    local_widths[-1] = w_edge
    local_edges = np.zeros(n_side + 1, dtype=np.float64)
    local_edges[1:] = np.cumsum(local_widths)

    gt_mask = assy.guide_tube_mask()
    r_rod = 0.5 * assy.rod_diameter
    r_gt = 0.5 * assy.effective_guide_tube_diameter
    pin_radii = np.where(gt_mask, r_gt, r_rod).astype(np.float64)
    pin_has_diam_ovr = np.zeros((n_rods, n_rods), dtype=np.bool_)

    for (ry, rx), d_ovr in spec.rod_diameter_overrides:
        pin_radii[ry, rx] = 0.5 * d_ovr
        pin_has_diam_ovr[ry, rx] = True

    pin_x_loc = np.empty((n_rods, n_rods), dtype=np.float64)
    pin_y_loc = np.empty((n_rods, n_rods), dtype=np.float64)
    for ry in range(n_rods):
        y_nom = w_edge + ry * pin_p
        for rx in range(n_rods):
            pin_x_loc[ry, rx] = w_edge + rx * pin_p
            pin_y_loc[ry, rx] = y_nom

    has_bowing = False
    for (ry, rx), (dx, dy) in spec.rod_bowing_offsets:
        if abs(dx) > 1.0e-12 or abs(dy) > 1.0e-12:
            has_bowing = True
            pin_x_loc[ry, rx] += dx
            pin_y_loc[ry, rx] += dy

    # Strict physical guard: no pin may collide with a neighbor or the assembly boundary
    min_clear = 1.0e-5
    for ry in range(n_rods):
        for rx in range(n_rods):
            px = float(pin_x_loc[ry, rx])
            py = float(pin_y_loc[ry, rx])
            rp = float(pin_radii[ry, rx])
            if (
                px - rp < min_clear
                or p_assy - (px + rp) < min_clear
                or py - rp < min_clear
                or p_assy - (py + rp) < min_clear
            ):
                raise ValueError(
                    f"Pin ({ry}, {rx}) of type '{spec.name}' exceeds or touches the assembly "
                    f"boundary after swelling/bowing (center=({px * 1e3:.3f}, {py * 1e3:.3f}) mm, "
                    f"R={rp * 1e3:.3f} mm, P_assy={p_assy * 1e3:.3f} mm)."
                )
            for dry, drx in ((0, 1), (1, 0), (1, 1), (1, -1)):
                ny, nx = ry + dry, rx + drx
                if 0 <= ny < n_rods and 0 <= nx < n_rods:
                    dist = math.hypot(
                        float(pin_x_loc[ny, nx]) - px,
                        float(pin_y_loc[ny, nx]) - py,
                    )
                    clearance = dist - (rp + float(pin_radii[ny, nx]))
                    if clearance < min_clear:
                        raise ValueError(
                            f"Collision/interpenetration between pins ({ry}, {rx}) and ({ny}, {nx}) in type "
                            f"'{spec.name}' after swelling/bowing: clearance = {clearance * 1e3:.4f} mm "
                            f"(minimum allowed = 0.0100 mm)."
                        )

    base_cell_area = np.empty((n_side, n_side), dtype=np.float64)
    base_cell_pw_rod = np.zeros((n_side, n_side), dtype=np.float64)
    base_cell_ph = np.zeros((n_side, n_side), dtype=np.float64)
    base_cell_has_gt = np.zeros((n_side, n_side), dtype=np.bool_)
    base_cell_fuel_equiv = np.zeros((n_side, n_side), dtype=np.float64)
    pin_cell_weights: dict[tuple[int, int], list[tuple[int, int, float]]] = {}

    if not has_bowing:
        quarter_pi = 0.25 * math.pi
        half_pi = 0.5 * math.pi
        for iy in range(n_side):
            ry_cands = [ry for ry in (iy - 1, iy) if 0 <= ry < n_rods]
            for ix in range(n_side):
                rx_cands = [rx for rx in (ix - 1, ix) if 0 <= rx < n_rods]
                s_area = 0.0
                s_pw = 0.0
                s_ph = 0.0
                has_gt = False
                n_f_eq = 0.0
                for ry in ry_cands:
                    for rx in rx_cands:
                        rp = float(pin_radii[ry, rx])
                        s_area += quarter_pi * rp * rp
                        pq = half_pi * rp
                        s_pw += pq
                        if gt_mask[ry, rx]:
                            has_gt = True
                        else:
                            s_ph += pq
                            n_f_eq += 0.25
                a_c = float(local_widths[ix] * local_widths[iy]) - s_area
                if a_c <= 0.0:
                    raise ValueError(
                        f"Non-positive area in base subchannel ({iy}, {ix}) of type '{spec.name}'."
                    )
                base_cell_area[iy, ix] = a_c
                base_cell_pw_rod[iy, ix] = s_pw
                base_cell_ph[iy, ix] = s_ph
                base_cell_has_gt[iy, ix] = has_gt
                base_cell_fuel_equiv[iy, ix] = n_f_eq
        for ry in range(n_rods):
            for rx in range(n_rods):
                pin_cell_weights[(ry, rx)] = [
                    (ry, rx, 0.25),
                    (ry, rx + 1, 0.25),
                    (ry + 1, rx, 0.25),
                    (ry + 1, rx + 1, 0.25),
                ]
    else:
        for iy in range(n_side):
            for ix in range(n_side):
                base_cell_area[iy, ix] = float(local_widths[ix] * local_widths[iy])

        two_pi = 2.0 * math.pi
        for ry in range(n_rods):
            for rx in range(n_rods):
                px = float(pin_x_loc[ry, rx])
                py = float(pin_y_loc[ry, rx])
                rp = float(pin_radii[ry, rx])
                is_gt_pin = bool(gt_mask[ry, rx])
                circ = two_pi * rp
                # Identify all (iy, ix) cells intersected by the displaced circle
                iy_lo = max(0, int(np.searchsorted(local_edges, py - rp, side="right")) - 1)
                iy_hi = min(n_side - 1, int(np.searchsorted(local_edges, py + rp, side="left")))
                ix_lo = max(0, int(np.searchsorted(local_edges, px - rp, side="right")) - 1)
                ix_hi = min(n_side - 1, int(np.searchsorted(local_edges, px + rp, side="left")))

                raw_w: list[tuple[int, int, float]] = []
                w_sum = 0.0
                for iy in range(iy_lo, iy_hi + 1):
                    by0 = float(local_edges[iy])
                    by1 = float(local_edges[iy + 1])
                    for ix in range(ix_lo, ix_hi + 1):
                        bx0 = float(local_edges[ix])
                        bx1 = float(local_edges[ix + 1])
                        a_int, arc_int = circle_rect_area_and_arc(px, py, rp, bx0, by0, bx1, by1)
                        if a_int <= 0.0 and arc_int <= 0.0:
                            continue
                        base_cell_area[iy, ix] -= a_int
                        base_cell_pw_rod[iy, ix] += arc_int
                        if is_gt_pin:
                            base_cell_has_gt[iy, ix] = True
                        else:
                            base_cell_ph[iy, ix] += arc_int
                            frac_arc = arc_int / circ
                            base_cell_fuel_equiv[iy, ix] += frac_arc
                        if arc_int > 1.0e-12:
                            raw_w.append((iy, ix, arc_int))
                            w_sum += arc_int
                if w_sum > 0.0:
                    pin_cell_weights[(ry, rx)] = [
                        (iy, ix, wv / w_sum) for iy, ix, wv in raw_w
                    ]
                else:
                    pin_cell_weights[(ry, rx)] = [
                        (ry, rx, 0.25),
                        (ry, rx + 1, 0.25),
                        (ry + 1, rx, 0.25),
                        (ry + 1, rx + 1, 0.25),
                    ]

        if np.any(base_cell_area <= 0.0):
            bad = np.argwhere(base_cell_area <= 0.0)[0]
            raise ValueError(
                f"Non-positive area in base subchannel ({int(bad[0])}, {int(bad[1])}) of type "
                f"'{spec.name}' after swelling/bowing."
            )

    d_avg = float(np.mean(2.0 * pin_radii))
    coarse_free_frac = max(0.10, (pin_p - d_avg) / pin_p)
    resolved_grids = (
        spec.spacer_grids
        if spec.spacer_grids is not None
        else (tuple(assy.spacer_grids) if assy.spacer_grids else default_spacer_grids)
    )

    return _CompiledAssemblyType(
        type_id=type_id,
        spec=spec,
        n_rods=n_rods,
        n_side=n_side,
        pin_p=pin_p,
        w_edge=w_edge,
        local_edges=local_edges,
        gt_mask=gt_mask,
        pin_radii=pin_radii,
        pin_has_diam_ovr=pin_has_diam_ovr,
        pin_x_loc=pin_x_loc,
        pin_y_loc=pin_y_loc,
        has_bowing=has_bowing,
        base_cell_area=base_cell_area,
        base_cell_pw_rod=base_cell_pw_rod,
        base_cell_ph=base_cell_ph,
        base_cell_has_gt=base_cell_has_gt,
        base_cell_fuel_equiv=base_cell_fuel_equiv,
        pin_cell_weights=pin_cell_weights,
        coarse_free_frac=coarse_free_frac,
        spacer_grids=resolved_grids,
        local_blockages=spec.local_blockages,
    )


def _clip_box_to_quadrant(
    x0: float, y0: float, x1: float, y1: float, tol: float = 1e-11
) -> tuple[float, float, float, float, float, float] | None:
    """Clip `[x0, x1] x [y0, y1]` to the first quadrant `x >= 0, y >= 0`."""
    if x1 <= tol or y1 <= tol:
        return None
    nx0 = max(x0, 0.0)
    ny0 = max(y0, 0.0)
    dx_orig = x1 - x0
    dy_orig = y1 - y0
    dx_new = x1 - nx0
    dy_new = y1 - ny0
    if dx_new <= tol or dy_new <= tol:
        return None
    return nx0, ny0, x1, y1, dx_new / dx_orig, dy_new / dy_orig


class ReactorCoreBuilder:
    """Multi-scale PWR core builder (Lumped, 2-way Zooming, and Full-Core 360°/1/4).

    Compiles any 2D assembly map + `PWRAssembly` + lower/upper nozzles +
    partial/total blockages + RCCA spider position + bypass channel into a
    `CoreModel` containing a standard SoA `SubchannelGeometry` (Ring 0A).
    """

    def __init__(
        self,
        assembly: PWRAssembly,
        core_mask: NDArray[np.bool_] | Sequence[Sequence[bool | int]],
        *,
        name: str = "custom_core",
        assembly_pitch: float | None = None,
        symmetry: str = "full",
        boundary_mode: str = "shared",
        default_fidelity: str = "lumped_1ch",
        assembly_fidelities: Mapping[tuple[int, int], str] | None = None,
        include_baffle_wall_friction: bool = True,
        bypass: CoreBypassSpec | None = None,
        lower_nozzle: LowerNozzleSpec | None = None,
        upper_nozzle: UpperNozzleSpec | None = None,
        spacer_grids: Sequence[SpacerGridSpec] | None = None,
        decay_superposition: str = "max",
        compute_divfree_swirl: bool = False,
        assembly_types: Mapping[str, CoreAssemblyTypeSpec] | Sequence[CoreAssemblyTypeSpec] | None = None,
        assembly_type_map: Sequence[Sequence[str | None]] | Mapping[tuple[int, int], str] | None = None,
    ) -> None:
        mask = np.asarray(core_mask, dtype=np.bool_)
        if mask.ndim != 2 or mask.shape[0] < 1 or mask.shape[1] < 1:
            raise ValueError(f"core_mask must be non-empty 2D, got shape {mask.shape}.")
        if not np.any(mask):
            raise ValueError("core_mask must contain at least 1 active fuel assembly.")

        sym_key = symmetry.strip().lower()
        if sym_key not in VALID_SYMMETRIES:
            raise ValueError(
                f"Invalid symmetry: '{symmetry}'. Use one of {sorted(VALID_SYMMETRIES)}."
            )
        bm_key = boundary_mode.strip().lower()
        if bm_key not in VALID_BOUNDARY_MODES:
            raise ValueError(
                f"Invalid boundary_mode: '{boundary_mode}'. "
                f"Use one of {sorted(VALID_BOUNDARY_MODES)}."
            )
        def_fid = default_fidelity.strip().lower()
        if def_fid not in VALID_FIDELITIES:
            raise ValueError(
                f"Invalid default_fidelity: '{default_fidelity}'. "
                f"Use one of {sorted(VALID_FIDELITIES)}."
            )

        self.assembly = assembly
        self.core_mask = mask.copy()
        self.name = name
        self.symmetry = sym_key
        self.boundary_mode = bm_key
        self.default_fidelity = def_fid
        self.include_baffle_wall_friction = bool(include_baffle_wall_friction)
        self.bypass = bypass
        self.lower_nozzle = lower_nozzle
        self.upper_nozzle = upper_nozzle
        self.spacer_grids: tuple[SpacerGridSpec, ...] = (
            tuple(spacer_grids) if spacer_grids is not None else tuple(assembly.spacer_grids)
        )
        self.decay_superposition = decay_superposition
        self.compute_divfree_swirl = bool(compute_divfree_swirl)

        min_assy_pitch = assembly.n_rods * assembly.pitch
        self.assembly_pitch = (
            float(min_assy_pitch) if assembly_pitch is None else float(assembly_pitch)
        )
        if self.assembly_pitch < min_assy_pitch - 1e-12:
            raise ValueError(
                f"assembly_pitch ({self.assembly_pitch * 1e3:.3f} mm) cannot be smaller than "
                f"n_rods * pitch ({min_assy_pitch * 1e3:.3f} mm)."
            )

        self.assembly_fidelities: dict[tuple[int, int], str] = {}
        if assembly_fidelities:
            for (ay, ax), fid in assembly_fidelities.items():
                fk = fid.strip().lower()
                if fk not in VALID_FIDELITIES:
                    raise ValueError(f"Invalid fidelity at {(ay, ax)}: '{fid}'.")
                self.assembly_fidelities[(int(ay), int(ax))] = fk

        # Optional catalog of distinct fuel assembly types (v0.3.2)
        self.assembly_types: dict[str, CoreAssemblyTypeSpec] = {}
        if assembly_types is not None:
            if isinstance(assembly_types, Mapping):
                for tname, tspec in assembly_types.items():
                    key_t = str(tname).strip()
                    if not key_t:
                        raise ValueError("Type name in `assembly_types` cannot be empty.")
                    self.assembly_types[key_t] = tspec
            else:
                for tspec in assembly_types:
                    self.assembly_types[tspec.name.strip()] = tspec

        ref_total_len = assembly.total_axial_length
        for tname, tspec in self.assembly_types.items():
            low_l = (
                tspec.lower_nozzle_length
                if tspec.lower_nozzle_length is not None
                else tspec.assembly.lower_nozzle_length
            )
            up_l = (
                tspec.upper_nozzle_length
                if tspec.upper_nozzle_length is not None
                else tspec.assembly.upper_nozzle_length
            )
            cur_total_len = float(low_l + tspec.assembly.height + up_l)
            if abs(cur_total_len - ref_total_len) > 1.0e-6:
                raise ValueError(
                    f"Assembly type '{tname}' has total axial length={cur_total_len:.6f} m "
                    f"(active height={tspec.assembly.height:.4f} m), "
                    f"different from the reference core total length ({ref_total_len:.6f} m)."
                )
            if tspec.assembly.n_rods * tspec.assembly.pitch > self.assembly_pitch + 1.0e-6:
                raise ValueError(
                    f"Assembly type '{tname}' has n_rods*pitch = "
                    f"{tspec.assembly.n_rods * tspec.assembly.pitch * 1e3:.3f} mm > "
                    f"assembly_pitch ({self.assembly_pitch * 1e3:.3f} mm)."
                )

        self.assembly_type_map: dict[tuple[int, int], str] = {}
        valid_type_keys = {"default"} | set(self.assembly_types.keys())
        n_ay_m, n_ax_m = mask.shape
        if assembly_type_map is not None:
            if isinstance(assembly_type_map, Mapping):
                for (ay, ax), tname in assembly_type_map.items():
                    if tname is None:
                        continue
                    tk = str(tname).strip()
                    if not tk or tk == ".":
                        continue
                    if tk not in valid_type_keys:
                        raise ValueError(
                            f"Unknown assembly type '{tk}' at {(ay, ax)}. "
                            f"Available types: {sorted(valid_type_keys)}."
                        )
                    self.assembly_type_map[(int(ay), int(ax))] = tk
            else:
                if len(assembly_type_map) != n_ay_m:
                    raise ValueError(
                        f"assembly_type_map must have {n_ay_m} rows (same shape as core_mask), "
                        f"got {len(assembly_type_map)}."
                    )
                for ay, row in enumerate(assembly_type_map):
                    if len(row) != n_ax_m:
                        raise ValueError(
                            f"Row {ay} of assembly_type_map must have {n_ax_m} columns, "
                            f"got {len(row)}."
                        )
                    for ax, cell_val in enumerate(row):
                        if cell_val is None:
                            continue
                        tk = str(cell_val).strip()
                        if not tk or tk == ".":
                            continue
                        if not mask[ay, ax]:
                            continue
                        if tk not in valid_type_keys:
                            raise ValueError(
                                f"Unknown assembly type '{tk}' at ({ay}, {ax}). "
                                f"Available types: {sorted(valid_type_keys)}."
                            )
                        self.assembly_type_map[(ay, ax)] = tk

    @classmethod
    def beavrs_17x17(
        cls,
        *,
        n_z: int = 12,
        symmetry: str = "quarter",
        default_fidelity: str = "lumped_1ch",
        zoom_assemblies: Sequence[tuple[int, int]] | None = None,
        boundary_mode: str = "shared",
        include_bypass: bool = True,
        bypass: CoreBypassSpec | None = None,
        lower_nozzle: LowerNozzleSpec | None = None,
        upper_nozzle: UpperNozzleSpec | None = None,
        spacer_grids: Sequence[SpacerGridSpec] | None = None,
        include_baffle_wall_friction: bool = True,
        assembly_types: Mapping[str, CoreAssemblyTypeSpec] | Sequence[CoreAssemblyTypeSpec] | None = None,
        assembly_type_map: Sequence[Sequence[str | None]] | Mapping[tuple[int, int], str] | None = None,
    ) -> ReactorCoreBuilder:
        """BEAVRS 17x17 OFA reference preset (Horelik et al., 2016: 193 assy., P_assy=215.0364 mm)."""
        assy = PWRAssembly.beavrs_17x17(
            n_z=n_z,
            boundary_condition="symmetry",
        )
        fids = {(int(ay), int(ax)): "pin_by_pin" for (ay, ax) in (zoom_assemblies or ())}
        byp = bypass if bypass is not None else (CoreBypassSpec(enabled=True) if include_bypass else None)
        return cls(
            assembly=assy,
            core_mask=build_beavrs_core_mask(),
            name=f"beavrs_17x17_{symmetry}_{default_fidelity}",
            assembly_pitch=215.0364e-3,
            symmetry=symmetry,
            boundary_mode=boundary_mode,
            default_fidelity=default_fidelity,
            assembly_fidelities=fids,
            include_baffle_wall_friction=include_baffle_wall_friction,
            bypass=byp,
            lower_nozzle=lower_nozzle,
            upper_nozzle=upper_nozzle,
            spacer_grids=spacer_grids,
            assembly_types=assembly_types,
            assembly_type_map=assembly_type_map,
        )

    @classmethod
    def square_minicore(
        cls,
        n_assemblies_side: int,
        assembly: PWRAssembly,
        *,
        assembly_pitch: float | None = None,
        symmetry: str = "full",
        default_fidelity: str = "lumped_1ch",
        zoom_assemblies: Sequence[tuple[int, int]] | None = None,
        boundary_mode: str = "shared",
        include_baffle_wall_friction: bool = True,
        bypass: CoreBypassSpec | None = None,
        lower_nozzle: LowerNozzleSpec | None = None,
        upper_nozzle: UpperNozzleSpec | None = None,
        spacer_grids: Sequence[SpacerGridSpec] | None = None,
        assembly_types: Mapping[str, CoreAssemblyTypeSpec] | Sequence[CoreAssemblyTypeSpec] | None = None,
        assembly_type_map: Sequence[Sequence[str | None]] | Mapping[tuple[int, int], str] | None = None,
    ) -> ReactorCoreBuilder:
        """Build a square N x N mini-core (e.g., 2x2 or 3x3 VERA Prob. 4)."""
        if n_assemblies_side < 1:
            raise ValueError("n_assemblies_side must be >= 1.")
        mask = np.ones((n_assemblies_side, n_assemblies_side), dtype=np.bool_)
        fids = {(int(ay), int(ax)): "pin_by_pin" for (ay, ax) in (zoom_assemblies or ())}
        return cls(
            assembly=assembly,
            core_mask=mask,
            name=f"minicore_{n_assemblies_side}x{n_assemblies_side}_{default_fidelity}",
            assembly_pitch=assembly_pitch,
            symmetry=symmetry,
            boundary_mode=boundary_mode,
            default_fidelity=default_fidelity,
            assembly_fidelities=fids,
            include_baffle_wall_friction=include_baffle_wall_friction,
            bypass=bypass,
            lower_nozzle=lower_nozzle,
            upper_nozzle=upper_nozzle,
            spacer_grids=spacer_grids,
            assembly_types=assembly_types,
            assembly_type_map=assembly_type_map,
        )

    def build(self) -> CoreModel:
        """Compile the multi-scale specification (homogeneous or heterogeneous) into a SoA `CoreModel`."""
        tol = 1.0e-9
        assy = self.assembly
        pin_p = assy.pitch
        p_assy = self.assembly_pitch

        n_ay, n_ax = self.core_mask.shape
        quarter = self.symmetry == "quarter"
        sym_factor = 4.0 if quarter else 1.0

        # Fast lookup dictionaries for nozzles, blockages, and spider
        ln = self.lower_nozzle
        un = self.upper_nozzle
        ln_assy_k = dict(ln.assembly_k_loss) if ln else {}
        ln_assy_blk = dict(ln.assembly_blockage) if ln else {}
        ln_sub_k = dict(ln.subchannel_k_loss) if ln else {}
        ln_sub_blk = dict(ln.subchannel_blockage) if ln else {}

        un_assy_k = dict(un.assembly_k_loss) if un else {}
        un_assy_blk = dict(un.assembly_blockage) if un else {}
        un_sub_k = dict(un.subchannel_k_loss) if un else {}
        un_sub_blk = dict(un.subchannel_blockage) if un else {}
        spider = un.spider if un else None

        # 1. Identify active assemblies in the domain (full or quarter) and their types
        active_coords: list[tuple[int, int]] = []
        active_fid: dict[tuple[int, int], str] = {}
        for ay in range(n_ay):
            ay_y0 = (ay - 0.5 * n_ay) * p_assy
            ay_y1 = ay_y0 + p_assy
            if quarter and ay_y1 <= tol:
                continue
            for ax in range(n_ax):
                if not self.core_mask[ay, ax]:
                    continue
                ax_x0 = (ax - 0.5 * n_ax) * p_assy
                ax_x1 = ax_x0 + p_assy
                if quarter and ax_x1 <= tol:
                    continue
                active_coords.append((ay, ax))
                active_fid[(ay, ax)] = self.assembly_fidelities.get((ay, ax), self.default_fidelity)

        if not active_coords:
            raise ValueError("No active fuel assembly found in the selected sector.")

        # 1b. Compile active catalog of fuel assembly types (type 0 = 'default')
        default_type_spec = self.assembly_types.get(
            "default",
            CoreAssemblyTypeSpec(
                name="default",
                assembly=self.assembly,
                spacer_grids=self.spacer_grids,
            ),
        )
        type_name_to_id: dict[str, int] = {"default": 0}
        ordered_specs: list[CoreAssemblyTypeSpec] = [default_type_spec]
        slot_type_id_list: list[int] = []
        slot_type_name_list: list[str] = []

        for ay, ax in active_coords:
            t_name = self.assembly_type_map.get((ay, ax), "default")
            if t_name not in type_name_to_id:
                type_name_to_id[t_name] = len(ordered_specs)
                ordered_specs.append(self.assembly_types[t_name])
            slot_type_id_list.append(type_name_to_id[t_name])
            slot_type_name_list.append(t_name)

        compiled_types: list[_CompiledAssemblyType] = [
            _compile_assembly_type(tid, spec_t, p_assy, self.spacer_grids)
            for tid, spec_t in enumerate(ordered_specs)
        ]
        n_types = len(compiled_types)
        has_any_local_blk = any(len(ct.local_blockages) > 0 for ct in compiled_types)
        is_heterogeneous = (
            n_types > 1
            or compiled_types[0].has_bowing
            or bool(np.any(compiled_types[0].pin_has_diam_ovr))
            or has_any_local_blk
            or compiled_types[0].spec.lower_nozzle_k is not None
            or compiled_types[0].spec.lower_nozzle_blockage is not None
            or compiled_types[0].spec.upper_nozzle_k is not None
            or compiled_types[0].spec.upper_nozzle_blockage is not None
            or compiled_types[0].spec.fuel_spec is not None
        )

        # 2. Generate initial cell list (before shared_boundary merging) and register rods
        cells: list[_CellRec] = []
        local_cell_map: dict[tuple[int, int, int, int], int] = {}
        slot_bounds_list: list[tuple[float, float, float, float]] = []
        slot_full_origins: list[tuple[float, float]] = []
        slot_area_frac_list: list[float] = []
        slot_ny_nx_list: list[tuple[int, int]] = []
        slot_fuel_equiv_list: list[float] = []
        slot_spider_ins_list: list[float] = []
        slot_local_cell_grid_raw: list[list[list[int]]] = []
        slot_sub_raw_by_orig_list: list[dict[tuple[int, int], int]] = []
        # For axial blockages in coarse modes: (raw_cid, { (iy_fine, ix_fine): area_overlap })
        slot_coarse_overlaps_list: list[list[tuple[int, dict[tuple[int, int], float], float]]] = []

        # (slot_idx, rod_x, rod_y, ry_loc, rx_loc, is_gt, is_coarse, power_scale, rod_diam, has_d_ovr, [(raw_c, w)])
        raw_rods: list[
            tuple[
                int,
                float,
                float,
                int,
                int,
                bool,
                bool,
                float,
                float,
                bool,
                list[tuple[int, float]],
            ]
        ] = []

        # Physical pin positions for exact gap subtraction: snapped x_nom -> [(y_actual, dx_perp, r)]
        pin_centers_x: dict[int, list[tuple[float, float, float]]] = {}
        pin_centers_y: dict[int, list[tuple[float, float, float]]] = {}

        def _snap(val: float) -> int:
            return int(round(val * 1.0e7))

        next_coarse_group = 0

        for s_idx, (ay, ax) in enumerate(active_coords):
            fid = active_fid[(ay, ax)]
            t_id = slot_type_id_list[s_idx]
            ctype = compiled_types[t_id]
            n_rods_t = ctype.n_rods
            n_side_t = ctype.n_side
            local_edges_t = ctype.local_edges
            base_cell_area_t = ctype.base_cell_area
            base_cell_pw_rod_t = ctype.base_cell_pw_rod
            base_cell_ph_t = ctype.base_cell_ph
            base_cell_has_gt_t = ctype.base_cell_has_gt
            base_cell_fuel_equiv_t = ctype.base_cell_fuel_equiv
            gt_mask_t = ctype.gt_mask
            pin_radii_t = ctype.pin_radii

            ax_x0_full = (ax - 0.5 * n_ax) * p_assy
            ay_y0_full = (ay - 0.5 * n_ay) * p_assy
            ax_x1_full = ax_x0_full + p_assy
            ay_y1_full = ay_y0_full + p_assy
            slot_full_origins.append((ax_x0_full, ay_y0_full))

            if quarter:
                clipped_a = _clip_box_to_quadrant(ax_x0_full, ay_y0_full, ax_x1_full, ay_y1_full)
                assert clipped_a is not None
                sx0, sy0, sx1, sy1, afx, afy = clipped_a
                area_frac = afx * afy
            else:
                sx0, sy0, sx1, sy1 = ax_x0_full, ay_y0_full, ax_x1_full, ay_y1_full
                area_frac = 1.0

            slot_bounds_list.append((sx0, sy0, sx1, sy1))
            slot_area_frac_list.append(area_frac)
            sp_ins = spider.insertion_for(ay, ax) if spider is not None else 0.0
            slot_spider_ins_list.append(sp_ins)

            has_left_nb = (ax - 1 >= 0) and bool(self.core_mask[ay, ax - 1])
            has_right_nb = (ax + 1 < n_ax) and bool(self.core_mask[ay, ax + 1])
            has_bot_nb = (ay - 1 >= 0) and bool(self.core_mask[ay - 1, ax])
            has_top_nb = (ay + 1 < n_ay) and bool(self.core_mask[ay + 1, ax])

            baffle_left = (not has_left_nb) and not (quarter and abs(sx0) <= tol)
            baffle_right = not has_right_nb
            baffle_bot = (not has_bot_nb) and not (quarter and abs(sy0) <= tol)
            baffle_top = not has_top_nb

            a_in_k = ln_assy_k.get((ay, ax), 0.0)
            a_in_blk = ln_assy_blk.get((ay, ax), 0.0)
            a_out_k = un_assy_k.get((ay, ax), 0.0)
            a_out_blk = un_assy_blk.get((ay, ax), 0.0)

            if fid == "pin_by_pin":
                n_cg_side = 2 if n_rods_t > 6 else 1
                base_cg = next_coarse_group
                next_coarse_group += n_cg_side * n_cg_side
                xc_slot = 0.5 * (sx0 + sx1)
                yc_slot = 0.5 * (sy0 + sy1)

                kept_iy: list[tuple[int, float, float, float, float]] = []
                for iy in range(n_side_t):
                    cy0_orig = ay_y0_full + float(local_edges_t[iy])
                    cy1 = ay_y0_full + float(local_edges_t[iy + 1])
                    if quarter:
                        if cy1 <= tol:
                            continue
                        ny0 = max(cy0_orig, 0.0)
                        fy = (cy1 - ny0) / (cy1 - cy0_orig)
                        kept_iy.append((iy, ny0, cy1, fy, cy0_orig))
                    else:
                        kept_iy.append((iy, cy0_orig, cy1, 1.0, cy0_orig))

                kept_ix: list[tuple[int, float, float, float, float]] = []
                for ix in range(n_side_t):
                    cx0_orig = ax_x0_full + float(local_edges_t[ix])
                    cx1 = ax_x0_full + float(local_edges_t[ix + 1])
                    if quarter:
                        if cx1 <= tol:
                            continue
                        nx0 = max(cx0_orig, 0.0)
                        fx = (cx1 - nx0) / (cx1 - cx0_orig)
                        kept_ix.append((ix, nx0, cx1, fx, cx0_orig))
                    else:
                        kept_ix.append((ix, cx0_orig, cx1, 1.0, cx0_orig))

                ny_loc = len(kept_iy)
                nx_loc = len(kept_ix)
                slot_ny_nx_list.append((ny_loc, nx_loc))

                grid_raw: list[list[int]] = [[-1] * nx_loc for _ in range(ny_loc)]
                sub_raw_by_orig: dict[tuple[int, int], int] = {}
                fuel_eq_slot = 0.0

                for loc_y, (iy, cy0, cy1, fy, cy0_phys) in enumerate(kept_iy):
                    is_bot_cell = iy == 0
                    is_top_cell = iy == n_side_t - 1
                    for loc_x, (ix, cx0, cx1, fx, cx0_phys) in enumerate(kept_ix):
                        is_left_cell = ix == 0
                        is_right_cell = ix == n_side_t - 1
                        ff = fx * fy

                        wall_p = 0.0
                        if self.include_baffle_wall_friction:
                            if is_left_cell and baffle_left:
                                wall_p += cy1 - cy0
                            if is_right_cell and baffle_right:
                                wall_p += cy1 - cy0
                            if is_bot_cell and baffle_bot:
                                wall_p += cx1 - cx0
                            if is_top_cell and baffle_top:
                                wall_p += cx1 - cx0

                        is_edge_x = is_left_cell or is_right_cell
                        is_edge_y = is_bot_cell or is_top_cell
                        if is_edge_x and is_edge_y:
                            lbl = "corner"
                        elif is_edge_x or is_edge_y:
                            lbl = "edge"
                        else:
                            lbl = "interior"

                        if spider is not None and spider.spatial_mode.strip().lower() == "uniform":
                            sp_w = 1.0
                        else:
                            sp_w = 1.0 if bool(base_cell_has_gt_t[iy, ix]) else 0.0

                        cg_x = 1 if (n_cg_side == 2 and 0.5 * (cx0 + cx1) >= xc_slot) else 0
                        cg_y = 1 if (n_cg_side == 2 and 0.5 * (cy0 + cy1) >= yc_slot) else 0

                        sub_in_k = ln_sub_k.get((ay, ax, iy, ix), 0.0)
                        sub_in_blk = ln_sub_blk.get((ay, ax, iy, ix), 0.0)
                        sub_out_k = un_sub_k.get((ay, ax, iy, ix), 0.0)
                        sub_out_blk = un_sub_blk.get((ay, ax, iy, ix), 0.0)

                        cell_area_v = float(base_cell_area_t[iy, ix]) * ff
                        cid = len(cells)
                        cells.append(
                            _CellRec(
                                x0=cx0,
                                y0=cy0,
                                x1=cx1,
                                y1=cy1,
                                area=cell_area_v,
                                wetted_perim=float(base_cell_pw_rod_t[iy, ix]) * ff + wall_p,
                                heated_perim=float(base_cell_ph_t[iy, ix]) * ff,
                                slot_index=s_idx,
                                ay=ay,
                                ax=ax,
                                fidelity="pin_by_pin",
                                label=lbl,
                                iy_local=loc_y,
                                ix_local=loc_x,
                                spider_weight=sp_w,
                                x0_phys=cx0_phys,
                                y0_phys=cy0_phys,
                                inlet_k_extra=a_in_k + sub_in_k,
                                inlet_eps=a_in_blk + sub_in_blk,
                                outlet_k_extra=a_out_k + sub_out_k,
                                outlet_eps=a_out_blk + sub_out_blk,
                                coarse_group_hint=base_cg + cg_y * n_cg_side + cg_x,
                                local_keys=[(ay, ax, loc_y, loc_x)],
                                assembly_type_id=t_id,
                                type_area_contrib={t_id: cell_area_v},
                                slot_orig_cells={s_idx: (iy, ix)},
                            )
                        )
                        grid_raw[loc_y][loc_x] = cid
                        local_cell_map[(ay, ax, loc_y, loc_x)] = cid
                        sub_raw_by_orig[(iy, ix)] = cid
                        fuel_eq_slot += float(base_cell_fuel_equiv_t[iy, ix]) * ff

                slot_fuel_equiv_list.append(fuel_eq_slot)
                slot_local_cell_grid_raw.append(grid_raw)
                slot_sub_raw_by_orig_list.append(sub_raw_by_orig)
                slot_coarse_overlaps_list.append([])

                # Register actual rods (and guide tubes) inside this assembly domain
                for ry in range(n_rods_t):
                    py_nom = ay_y0_full + ctype.w_edge + ry * ctype.pin_p
                    for rx in range(n_rods_t):
                        px_nom = ax_x0_full + ctype.w_edge + rx * ctype.pin_p
                        px = ax_x0_full + float(ctype.pin_x_loc[ry, rx])
                        py = ay_y0_full + float(ctype.pin_y_loc[ry, rx])
                        if quarter and (py_nom < -tol or px_nom < -tol):
                            continue
                        sym_fy = 0.5 if (quarter and abs(py_nom) <= tol) else 1.0
                        sym_fx = 0.5 if (quarter and abs(px_nom) <= tol) else 1.0
                        rp = float(pin_radii_t[ry, rx])

                        pin_centers_x.setdefault(_snap(px_nom), []).append((py, px - px_nom, rp))
                        pin_centers_y.setdefault(_snap(py_nom), []).append((px, py - py_nom, rp))

                        adj: list[tuple[int, float]] = []
                        w_tot_adj = 0.0
                        for c_iy, c_ix, c_w in ctype.pin_cell_weights[(ry, rx)]:
                            c_raw = sub_raw_by_orig.get((c_iy, c_ix))
                            if c_raw is not None:
                                adj.append((c_raw, c_w))
                                w_tot_adj += c_w
                        if not adj or w_tot_adj <= 0.0:
                            continue
                        inv_w = 1.0 / w_tot_adj
                        adj_w = [(c_id, wv * inv_w) for c_id, wv in adj]
                        raw_rods.append(
                            (
                                s_idx,
                                px,
                                py,
                                ry,
                                rx,
                                bool(gt_mask_t[ry, rx]),
                                False,
                                sym_fx * sym_fy,
                                2.0 * rp,
                                bool(ctype.pin_has_diam_ovr[ry, rx]),
                                adj_w,
                            )
                        )

            else:
                n_q_y = 2 if (fid == "lumped_4ch" and (sy1 - sy0) > 0.6 * p_assy) else 1
                n_q_x = 2 if (fid == "lumped_4ch" and (sx1 - sx0) > 0.6 * p_assy) else 1
                slot_ny_nx_list.append((n_q_y, n_q_x))

                x_splits = np.linspace(sx0, sx1, n_q_x + 1, dtype=np.float64)
                y_splits = np.linspace(sy0, sy1, n_q_y + 1, dtype=np.float64)
                grid_raw = [[-1] * n_q_x for _ in range(n_q_y)]
                fuel_eq_slot = 0.0
                coarse_overlaps: list[tuple[int, dict[tuple[int, int], float], float]] = []

                cg_slot = next_coarse_group
                next_coarse_group += 1

                for qy in range(n_q_y):
                    qy0, qy1 = float(y_splits[qy]), float(y_splits[qy + 1])
                    for qx in range(n_q_x):
                        qx0, qx1 = float(x_splits[qx]), float(x_splits[qx + 1])

                        a_sum = 0.0
                        pw_rod_sum = 0.0
                        ph_sum = 0.0
                        fuel_eq = 0.0
                        gt_hits = 0
                        sub_area_map: dict[tuple[int, int], float] = {}
                        for iy in range(n_side_t):
                            cy0 = ay_y0_full + float(local_edges_t[iy])
                            cy1 = ay_y0_full + float(local_edges_t[iy + 1])
                            oy = min(cy1, qy1) - max(cy0, qy0)
                            if oy <= tol:
                                continue
                            fy = oy / (cy1 - cy0)
                            for ix in range(n_side_t):
                                cx0 = ax_x0_full + float(local_edges_t[ix])
                                cx1 = ax_x0_full + float(local_edges_t[ix + 1])
                                ox = min(cx1, qx1) - max(cx0, qx0)
                                if ox <= tol:
                                    continue
                                ff = fy * (ox / (cx1 - cx0))
                                a_piece = float(base_cell_area_t[iy, ix]) * ff
                                a_sum += a_piece
                                pw_rod_sum += float(base_cell_pw_rod_t[iy, ix]) * ff
                                ph_sum += float(base_cell_ph_t[iy, ix]) * ff
                                fuel_eq += float(base_cell_fuel_equiv_t[iy, ix]) * ff
                                if ctype.local_blockages:
                                    sub_area_map[(iy, ix)] = a_piece
                                if base_cell_has_gt_t[iy, ix]:
                                    gt_hits += 1

                        wall_p = 0.0
                        if self.include_baffle_wall_friction:
                            if qx == 0 and baffle_left:
                                wall_p += qy1 - qy0
                            if qx == n_q_x - 1 and baffle_right:
                                wall_p += qy1 - qy0
                            if qy == 0 and baffle_bot:
                                wall_p += qx1 - qx0
                            if qy == n_q_y - 1 and baffle_top:
                                wall_p += qx1 - qx0

                        if spider is not None and spider.spatial_mode.strip().lower() == "uniform":
                            sp_w = 1.0
                        else:
                            sp_w = 1.0 if gt_hits > 0 else 0.0

                        sub_in_k = ln_sub_k.get((ay, ax, qy, qx), 0.0)
                        sub_in_blk = ln_sub_blk.get((ay, ax, qy, qx), 0.0)
                        sub_out_k = un_sub_k.get((ay, ax, qy, qx), 0.0)
                        sub_out_blk = un_sub_blk.get((ay, ax, qy, qx), 0.0)

                        qx0_phys = ax_x0_full if fid == "lumped_1ch" else qx0
                        qy0_phys = ay_y0_full if fid == "lumped_1ch" else qy0
                        cid = len(cells)
                        cells.append(
                            _CellRec(
                                x0=qx0,
                                y0=qy0,
                                x1=qx1,
                                y1=qy1,
                                area=a_sum,
                                wetted_perim=pw_rod_sum + wall_p,
                                heated_perim=ph_sum,
                                slot_index=s_idx,
                                ay=ay,
                                ax=ax,
                                fidelity=fid,
                                label="coarse",
                                iy_local=qy,
                                ix_local=qx,
                                spider_weight=sp_w,
                                x0_phys=qx0_phys,
                                y0_phys=qy0_phys,
                                inlet_k_extra=a_in_k + sub_in_k,
                                inlet_eps=a_in_blk + sub_in_blk,
                                outlet_k_extra=a_out_k + sub_out_k,
                                outlet_eps=a_out_blk + sub_out_blk,
                                coarse_group_hint=cg_slot,
                                local_keys=[(ay, ax, qy, qx)],
                                assembly_type_id=t_id,
                                type_area_contrib={t_id: a_sum},
                                slot_orig_cells={s_idx: (qy, qx)},
                            )
                        )
                        grid_raw[qy][qx] = cid
                        local_cell_map[(ay, ax, qy, qx)] = cid
                        fuel_eq_slot += fuel_eq
                        if ctype.local_blockages:
                            coarse_overlaps.append((cid, sub_area_map, a_sum))

                        if fuel_eq > 0.0:
                            raw_rods.append(
                                (
                                    s_idx,
                                    0.5 * (qx0 + qx1),
                                    0.5 * (qy0 + qy1),
                                    -1,
                                    -1,
                                    False,
                                    True,
                                    fuel_eq,
                                    ctype.spec.assembly.rod_diameter,
                                    False,
                                    [(cid, 1.0)],
                                )
                            )

                slot_fuel_equiv_list.append(fuel_eq_slot)
                slot_local_cell_grid_raw.append(grid_raw)
                slot_sub_raw_by_orig_list.append({})
                slot_coarse_overlaps_list.append(coarse_overlaps)

        # 3. Inter-assembly subchannel merging in `shared_boundary` mode (2 passes: X then Y)
        n_raw = len(cells)
        parent = list(range(n_raw))

        def _find(u: int) -> int:
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u

        def _merge_pair(a_id: int, b_id: int) -> None:
            ra, rb = _find(a_id), _find(b_id)
            if ra == rb:
                return
            if ra > rb:
                ra, rb = rb, ra
            ca, cb = cells[ra], cells[rb]
            ca.x0 = min(ca.x0, cb.x0)
            ca.y0 = min(ca.y0, cb.y0)
            ca.x1 = max(ca.x1, cb.x1)
            ca.y1 = max(ca.y1, cb.y1)
            ax0p = ca.x0 if ca.x0_phys is None else ca.x0_phys
            bx0p = cb.x0 if cb.x0_phys is None else cb.x0_phys
            ay0p = ca.y0 if ca.y0_phys is None else ca.y0_phys
            by0p = cb.y0 if cb.y0_phys is None else cb.y0_phys
            ca.x0_phys = min(ax0p, bx0p)
            ca.y0_phys = min(ay0p, by0p)
            ca.area += cb.area
            ca.wetted_perim += cb.wetted_perim
            ca.heated_perim += cb.heated_perim
            ca.spider_weight = max(ca.spider_weight, cb.spider_weight)
            ca.inlet_k_extra = max(ca.inlet_k_extra, cb.inlet_k_extra)
            ca.inlet_eps = max(ca.inlet_eps, cb.inlet_eps)
            ca.outlet_k_extra = max(ca.outlet_k_extra, cb.outlet_k_extra)
            ca.outlet_eps = max(ca.outlet_eps, cb.outlet_eps)
            ca.label = "interior"
            ca.local_keys.extend(cb.local_keys)
            for kt, va in cb.type_area_contrib.items():
                ca.type_area_contrib[kt] = ca.type_area_contrib.get(kt, 0.0) + va
            ca.slot_orig_cells.update(cb.slot_orig_cells)
            parent[rb] = ra

        if self.boundary_mode == "shared" and len(active_coords) > 1:
            x_seams: set[int] = set()
            y_seams: set[int] = set()
            for ay, ax in active_coords:
                if active_fid[(ay, ax)] != "pin_by_pin":
                    continue
                if (ay, ax + 1) in active_fid and active_fid[(ay, ax + 1)] == "pin_by_pin":
                    x_seams.add(_snap((ax + 1 - 0.5 * n_ax) * p_assy))
                if (ay + 1, ax) in active_fid and active_fid[(ay + 1, ax)] == "pin_by_pin":
                    y_seams.add(_snap((ay + 1 - 0.5 * n_ay) * p_assy))

            if x_seams:
                left_by_face: dict[tuple[int, int, int], int] = {}
                right_by_face: dict[tuple[int, int, int], int] = {}
                for cid in range(n_raw):
                    c = cells[cid]
                    if c.fidelity != "pin_by_pin":
                        continue
                    sx1_s = _snap(c.x1)
                    sx0_s = _snap(c.x0)
                    sy0_s = _snap(c.y0)
                    sy1_s = _snap(c.y1)
                    if sx1_s in x_seams:
                        left_by_face[(sx1_s, sy0_s, sy1_s)] = cid
                    if sx0_s in x_seams:
                        right_by_face[(sx0_s, sy0_s, sy1_s)] = cid
                for key, cid_l in left_by_face.items():
                    cid_r = right_by_face.get(key)
                    if cid_r is not None:
                        _merge_pair(cid_l, cid_r)

            if y_seams:
                bot_by_face: dict[tuple[int, int, int], int] = {}
                top_by_face: dict[tuple[int, int, int], int] = {}
                seen_roots: set[int] = set()
                for cid in range(n_raw):
                    r_id = _find(cid)
                    if r_id in seen_roots:
                        continue
                    seen_roots.add(r_id)
                    c = cells[r_id]
                    if c.fidelity != "pin_by_pin":
                        continue
                    sy1_s = _snap(c.y1)
                    sy0_s = _snap(c.y0)
                    sx0_s = _snap(c.x0)
                    sx1_s = _snap(c.x1)
                    if sy1_s in y_seams:
                        bot_by_face[(sy1_s, sx0_s, sx1_s)] = r_id
                    if sy0_s in y_seams:
                        top_by_face[(sy0_s, sx0_s, sx1_s)] = r_id
                for key, cid_b in bot_by_face.items():
                    cid_t = top_by_face.get(key)
                    if cid_t is not None:
                        _merge_pair(cid_b, cid_t)

        # Compact final active cells -> global indices 0 .. n_active_ch - 1
        final_cells: list[_CellRec] = []
        raw_to_final: dict[int, int] = {}
        for cid in range(n_raw):
            root = _find(cid)
            if root not in raw_to_final:
                raw_to_final[root] = len(final_cells)
                final_cells.append(cells[root])
            raw_to_final[cid] = raw_to_final[root]

        n_active_ch = len(final_cells)
        total_active_area = sum(c.area for c in final_cells)

        # 4. Parallel bypass channel (if enabled)
        bypass_ch_id: int | None = None
        if self.bypass is not None and self.bypass.enabled:
            byp_area = (
                (self.bypass.area / sym_factor)
                if self.bypass.area is not None
                else (self.bypass.area_fraction * total_active_area)
            )
            byp_pw = 4.0 * byp_area / self.bypass.dh
            max_x = max(c.x1 for c in final_cells)
            min_y = min(c.y0 for c in final_cells)
            max_y = max(c.y1 for c in final_cells)
            byp_w = max(0.02, byp_area / max(max_y - min_y, 0.05))
            byp_x0 = max_x + 0.03
            byp_x1 = byp_x0 + byp_w
            bypass_ch_id = len(final_cells)
            final_cells.append(
                _CellRec(
                    x0=byp_x0,
                    y0=min_y,
                    x1=byp_x1,
                    y1=max_y,
                    area=byp_area,
                    wetted_perim=byp_pw,
                    heated_perim=0.0,
                    slot_index=-1,
                    ay=-1,
                    ax=-1,
                    fidelity="bypass",
                    label="bypass",
                    iy_local=-1,
                    ix_local=-1,
                    spider_weight=0.0,
                    is_bypass=True,
                    coarse_group_hint=next_coarse_group,
                    assembly_type_id=-1,
                )
            )
            next_coarse_group += 1

        n_ch = len(final_cells)

        # Per-type ownership weights (n_ch, n_types): f_{i,t} = A_{i,t} / A_i (0 in bypass)
        ch_type_weights = np.zeros((n_ch, n_types), dtype=np.float64)
        ch_type_id_arr = np.full(n_ch, -1, dtype=np.int32)
        for i, c in enumerate(final_cells):
            if c.is_bypass:
                continue
            tot_w = sum(c.type_area_contrib.values())
            if tot_w > 0.0:
                best_t = c.assembly_type_id
                best_a = -1.0
                for kt, va in c.type_area_contrib.items():
                    ch_type_weights[i, kt] = va / tot_w
                    if va > best_a:
                        best_a = va
                        best_t = kt
                ch_type_id_arr[i] = best_t
            else:
                ch_type_weights[i, c.assembly_type_id] = 1.0
                ch_type_id_arr[i] = c.assembly_type_id

        # 5. Build lateral connectivity (gaps) via O(N log N) shared-face sweep
        x_right_buckets: dict[int, list[int]] = {}
        x_left_buckets: dict[int, list[int]] = {}
        y_top_buckets: dict[int, list[int]] = {}
        y_bot_buckets: dict[int, list[int]] = {}

        for i in range(n_active_ch):
            c = final_cells[i]
            x_right_buckets.setdefault(_snap(c.x1), []).append(i)
            x_left_buckets.setdefault(_snap(c.x0), []).append(i)
            y_top_buckets.setdefault(_snap(c.y1), []).append(i)
            y_bot_buckets.setdefault(_snap(c.y0), []).append(i)

        g_from: list[int] = []
        g_to: list[int] = []
        g_width: list[float] = []
        g_length: list[float] = []
        g_k_mult: list[float] = []
        g_beta_mult: list[float] = []
        g_swirl_sign: list[float] = []
        g_active: list[bool] = []
        g_same_type: list[int] = []

        def _subtract_pins_on_segment(
            pins_on_line: Sequence[tuple[float, float, float]] | None,
            seg_a: float,
            seg_b: float,
        ) -> float:
            """Compute free width s_g by subtracting pin chords (incl. displaced pins) on the segment."""
            seg_len = seg_b - seg_a
            if not pins_on_line:
                return seg_len
            blocked = 0.0
            for p_along, d_perp, p_rad in pins_on_line:
                if abs(d_perp) >= p_rad:
                    continue
                r_chord = math.sqrt(max(0.0, p_rad * p_rad - d_perp * d_perp))
                ov = min(seg_b, p_along + r_chord) - max(seg_a, p_along - r_chord)
                if ov > 0.0:
                    blocked += ov
            return seg_len - blocked

        def _exact_bowed_internal_gap(
            rec_a: _CellRec,
            rec_b: _CellRec,
            ov_a: float,
            ov_b: float,
            is_horizontal: bool,
        ) -> float | None:
            """Exact Euclidean width of a fine gap inside an assembly with lateral bowing."""
            common_slots = set(rec_a.slot_orig_cells.keys()) & set(rec_b.slot_orig_cells.keys())
            for s_com in common_slots:
                ct = compiled_types[slot_type_id_list[s_com]]
                if not ct.has_bowing:
                    continue
                iy_a, ix_a = rec_a.slot_orig_cells[s_com]
                iy_b, ix_b = rec_b.slot_orig_cells[s_com]
                ox_f, oy_f = slot_full_origins[s_com]
                if is_horizontal and iy_a == iy_b and abs(ix_b - ix_a) == 1:
                    iy_g = iy_a
                    rx_g = min(ix_a, ix_b)
                    has_bot_p = iy_g > 0 and ov_a <= oy_f + float(ct.local_edges[iy_g]) + 1.0e-7
                    has_top_p = iy_g < ct.n_rods and ov_b >= oy_f + float(ct.local_edges[iy_g + 1]) - 1.0e-7
                    if has_bot_p and has_top_p:
                        p1x = ox_f + float(ct.pin_x_loc[iy_g - 1, rx_g])
                        p1y = oy_f + float(ct.pin_y_loc[iy_g - 1, rx_g])
                        r1 = float(ct.pin_radii[iy_g - 1, rx_g])
                        p2x = ox_f + float(ct.pin_x_loc[iy_g, rx_g])
                        p2y = oy_f + float(ct.pin_y_loc[iy_g, rx_g])
                        r2 = float(ct.pin_radii[iy_g, rx_g])
                        return max(1.0e-6, math.hypot(p2x - p1x, p2y - p1y) - (r1 + r2))
                    if has_top_p:
                        p2y = oy_f + float(ct.pin_y_loc[iy_g, rx_g])
                        r2 = float(ct.pin_radii[iy_g, rx_g])
                        return max(1.0e-6, (p2y - ov_a) - r2)
                    if has_bot_p:
                        p1y = oy_f + float(ct.pin_y_loc[iy_g - 1, rx_g])
                        r1 = float(ct.pin_radii[iy_g - 1, rx_g])
                        return max(1.0e-6, (ov_b - p1y) - r1)
                elif (not is_horizontal) and ix_a == ix_b and abs(iy_b - iy_a) == 1:
                    ix_g = ix_a
                    ry_g = min(iy_a, iy_b)
                    has_left_p = ix_g > 0 and ov_a <= ox_f + float(ct.local_edges[ix_g]) + 1.0e-7
                    has_right_p = ix_g < ct.n_rods and ov_b >= ox_f + float(ct.local_edges[ix_g + 1]) - 1.0e-7
                    if has_left_p and has_right_p:
                        p1x = ox_f + float(ct.pin_x_loc[ry_g, ix_g - 1])
                        p1y = oy_f + float(ct.pin_y_loc[ry_g, ix_g - 1])
                        r1 = float(ct.pin_radii[ry_g, ix_g - 1])
                        p2x = ox_f + float(ct.pin_x_loc[ry_g, ix_g])
                        p2y = oy_f + float(ct.pin_y_loc[ry_g, ix_g])
                        r2 = float(ct.pin_radii[ry_g, ix_g])
                        return max(1.0e-6, math.hypot(p2x - p1x, p2y - p1y) - (r1 + r2))
                    if has_right_p:
                        p2x = ox_f + float(ct.pin_x_loc[ry_g, ix_g])
                        r2 = float(ct.pin_radii[ry_g, ix_g])
                        return max(1.0e-6, (p2x - ov_a) - r2)
                    if has_left_p:
                        p1x = ox_f + float(ct.pin_x_loc[ry_g, ix_g - 1])
                        r1 = float(ct.pin_radii[ry_g, ix_g - 1])
                        return max(1.0e-6, (ov_b - p1x) - r1)
            return None

        def _register_gap(
            ci: int,
            cj: int,
            ov_a: float,
            ov_b: float,
            is_horizontal: bool,
            face_snapped: int,
        ) -> None:
            i, j = (ci, cj) if ci < cj else (cj, ci)
            rec_i = final_cells[i]
            rec_j = final_cells[j]
            ov_len = ov_b - ov_a
            if ov_len <= tol:
                return

            xi0_p = rec_i.x0 if rec_i.x0_phys is None else rec_i.x0_phys
            yi0_p = rec_i.y0 if rec_i.y0_phys is None else rec_i.y0_phys
            xj0_p = rec_j.x0 if rec_j.x0_phys is None else rec_j.x0_phys
            yj0_p = rec_j.y0 if rec_j.y0_phys is None else rec_j.y0_phys
            xc_i, yc_i = 0.5 * (xi0_p + rec_i.x1), 0.5 * (yi0_p + rec_i.y1)
            xc_j, yc_j = 0.5 * (xj0_p + rec_j.x1), 0.5 * (yj0_p + rec_j.y1)
            l_g = math.hypot(xc_j - xc_i, yc_j - yc_i)
            l_g = max(l_g, 1e-6)

            ct_i = compiled_types[int(ch_type_id_arr[i])]
            ct_j = compiled_types[int(ch_type_id_arr[j])]
            free_frac_ij = 0.5 * (ct_i.coarse_free_frac + ct_j.coarse_free_frac)
            pin_p_ij = 0.5 * (ct_i.pin_p + ct_j.pin_p)

            both_fine = rec_i.fidelity == "pin_by_pin" and rec_j.fidelity == "pin_by_pin"
            same_t = -1
            if both_fine:
                bow_s = _exact_bowed_internal_gap(rec_i, rec_j, ov_a, ov_b, is_horizontal)
                if bow_s is not None:
                    s_g = bow_s
                else:
                    pins_line = (
                        pin_centers_x.get(face_snapped)
                        if is_horizontal
                        else pin_centers_y.get(face_snapped)
                    )
                    s_g = _subtract_pins_on_segment(pins_line, ov_a, ov_b)
                    if s_g <= 1e-7:
                        s_g = ov_len * free_frac_ij
                k_m = 1.0
                b_m = 1.0
                sw_s = 0.0
                if (
                    rec_i.slot_index == rec_j.slot_index
                    and rec_i.label == "interior"
                    and rec_j.label == "interior"
                ):
                    same_t = slot_type_id_list[rec_i.slot_index]
                    parity = (rec_i.ix_local + rec_i.iy_local) % 2
                    if is_horizontal:
                        sw_s = 1.0 if parity == 0 else -1.0
                    else:
                        sw_s = -1.0 if parity == 0 else 1.0
            else:
                s_g = max(1e-6, ov_len * free_frac_ij)
                k_m = max(1.0, l_g / pin_p_ij)
                b_m = min(1.0, pin_p_ij / l_g)
                sw_s = 0.0

            g_from.append(i)
            g_to.append(j)
            g_width.append(s_g)
            g_length.append(l_g)
            g_k_mult.append(k_m)
            g_beta_mult.append(b_m)
            g_swirl_sign.append(sw_s)
            g_active.append(True)
            g_same_type.append(same_t)

        # Vertical face sweep (horizontal gaps)
        for xf_key, left_list in x_right_buckets.items():
            right_list = x_left_buckets.get(xf_key)
            if not right_list:
                continue
            left_sorted = sorted(left_list, key=lambda idx: final_cells[idx].y0)
            right_sorted = sorted(right_list, key=lambda idx: final_cells[idx].y0)
            p_r = 0
            n_r_len = len(right_sorted)
            for ci in left_sorted:
                yi0, yi1 = final_cells[ci].y0, final_cells[ci].y1
                while p_r < n_r_len and final_cells[right_sorted[p_r]].y1 <= yi0 + tol:
                    p_r += 1
                q = p_r
                while q < n_r_len and final_cells[right_sorted[q]].y0 < yi1 - tol:
                    cj = right_sorted[q]
                    ov_a = max(yi0, final_cells[cj].y0)
                    ov_b = min(yi1, final_cells[cj].y1)
                    if ov_b - ov_a > tol:
                        _register_gap(ci, cj, ov_a, ov_b, True, xf_key)
                    q += 1

        # Horizontal face sweep (vertical gaps)
        for yf_key, bot_list in y_top_buckets.items():
            top_list = y_bot_buckets.get(yf_key)
            if not top_list:
                continue
            bot_sorted = sorted(bot_list, key=lambda idx: final_cells[idx].x0)
            top_sorted = sorted(top_list, key=lambda idx: final_cells[idx].x0)
            p_t = 0
            n_t_len = len(top_sorted)
            for ci in bot_sorted:
                xi0, xi1 = final_cells[ci].x0, final_cells[ci].x1
                while p_t < n_t_len and final_cells[top_sorted[p_t]].x1 <= xi0 + tol:
                    p_t += 1
                q = p_t
                while q < n_t_len and final_cells[top_sorted[q]].x0 < xi1 - tol:
                    cj = top_sorted[q]
                    ov_a = max(xi0, final_cells[cj].x0)
                    ov_b = min(xi1, final_cells[cj].x1)
                    if ov_b - ov_a > tol:
                        _register_gap(ci, cj, ov_a, ov_b, False, yf_key)
                    q += 1

        # 6. Compile SoA arrays for channels, lower/upper nozzles (per type!), blockages, and spider
        area_arr = np.empty(n_ch, dtype=np.float64)
        pw_arr = np.empty(n_ch, dtype=np.float64)
        ph_arr = np.empty(n_ch, dtype=np.float64)
        inlet_k = np.zeros(n_ch, dtype=np.float64)
        outlet_k = np.zeros(n_ch, dtype=np.float64)
        inlet_blk = np.zeros(n_ch, dtype=np.int8)
        outlet_blk = np.zeros(n_ch, dtype=np.int8)
        coarse_grp = np.empty(n_ch, dtype=np.int32)
        ch_bounds = np.empty((n_ch, 4), dtype=np.float64)
        ch_assy_idx = np.empty(n_ch, dtype=np.int32)
        ch_fid_code = np.empty(n_ch, dtype=np.int8)
        ch_is_byp = np.zeros(n_ch, dtype=np.bool_)
        ch_labels: list[str] = []

        fid_to_code = {"bypass": 0, "lumped_1ch": 1, "lumped_4ch": 2, "pin_by_pin": 3}

        k_in_core = ln.k_base if ln is not None else 0.0
        eps_in_core = ln.blockage_ratio if ln is not None else 0.0
        k_out_core = un.k_base if un is not None else 0.0
        eps_out_core = un.blockage_ratio if un is not None else 0.0

        type_k_in = np.array(
            [
                ct.spec.lower_nozzle_k if ct.spec.lower_nozzle_k is not None else k_in_core
                for ct in compiled_types
            ],
            dtype=np.float64,
        )
        type_eps_in = np.array(
            [
                ct.spec.lower_nozzle_blockage
                if ct.spec.lower_nozzle_blockage is not None
                else eps_in_core
                for ct in compiled_types
            ],
            dtype=np.float64,
        )
        type_k_out = np.array(
            [
                ct.spec.upper_nozzle_k if ct.spec.upper_nozzle_k is not None else k_out_core
                for ct in compiled_types
            ],
            dtype=np.float64,
        )
        type_eps_out = np.array(
            [
                ct.spec.upper_nozzle_blockage
                if ct.spec.upper_nozzle_blockage is not None
                else eps_out_core
                for ct in compiled_types
            ],
            dtype=np.float64,
        )

        ch_out_k_base = np.zeros(n_ch, dtype=np.float64)
        ch_out_eps_base = np.zeros(n_ch, dtype=np.float64)
        ch_spider_w = np.zeros(n_ch, dtype=np.float64)

        for i, c in enumerate(final_cells):
            area_arr[i] = c.area
            pw_arr[i] = c.wetted_perim
            ph_arr[i] = c.heated_perim
            coarse_grp[i] = c.coarse_group_hint
            ch_bounds[i, 0] = c.x0
            ch_bounds[i, 1] = c.y0
            ch_bounds[i, 2] = c.x1
            ch_bounds[i, 3] = c.y1
            ch_assy_idx[i] = c.slot_index
            ch_fid_code[i] = fid_to_code[c.fidelity]
            ch_is_byp[i] = c.is_bypass
            ch_labels.append(c.label)

            if c.is_bypass:
                outlet_k[i] = un.bypass_k_loss if un is not None else 0.0
                ch_out_k_base[i] = outlet_k[i]
                continue

            wt_i = ch_type_weights[i, :]
            k_in_base_i = float(np.dot(wt_i, type_k_in))
            eps_in_base_i = float(np.dot(wt_i, type_eps_in))
            k_out_base_i = float(np.dot(wt_i, type_k_out))
            eps_out_base_i = float(np.dot(wt_i, type_eps_out))
            ch_out_k_base[i] = k_out_base_i + c.outlet_k_extra
            ch_out_eps_base[i] = min(1.0, max(0.0, eps_out_base_i + c.outlet_eps))
            ch_spider_w[i] = c.spider_weight

            eps_in_tot = min(1.0, max(0.0, eps_in_base_i + c.inlet_eps))
            if eps_in_tot >= 1.0 - 1.0e-6:
                inlet_blk[i] = 1
                inlet_k[i] = 0.0
            else:
                inlet_k[i] = max(
                    0.0,
                    k_in_base_i + c.inlet_k_extra + float(blockage_loss_coefficient(eps_in_tot)),
                )

            sp_factor = 0.0
            if spider is not None and c.slot_index >= 0:
                sp_ins_val = slot_spider_ins_list[c.slot_index]
                sp_factor = float(spider_proximity_factor(sp_ins_val, spider.decay_fraction))
            sp_eps = (sp_factor * c.spider_weight * spider.blockage_seated) if spider is not None else 0.0
            sp_k = (sp_factor * c.spider_weight * spider.k_seated) if spider is not None else 0.0

            eps_out_raw = min(1.0, max(0.0, eps_out_base_i + c.outlet_eps))
            eps_out_tot = min(1.0, eps_out_raw + sp_eps)
            if eps_out_raw >= 1.0 - 1.0e-6 or eps_out_tot >= 1.0 - 1.0e-6:
                outlet_blk[i] = 1
                outlet_k[i] = 0.0
            else:
                outlet_k[i] = max(
                    0.0,
                    k_out_base_i
                    + c.outlet_k_extra
                    + float(blockage_loss_coefficient(eps_out_tot))
                    + sp_k,
                )

        dh_arr = 4.0 * area_arr / np.maximum(pw_arr, 1e-12)

        # Automatic calibration of bypass channel inlet loss (weighted average over types)
        if bypass_ch_id is not None and self.bypass is not None:
            if ln is not None and ln.bypass_k_loss is not None:
                inlet_k[bypass_ch_id] = ln.bypass_k_loss
            elif self.bypass.flow_fraction > 0.0:
                dh_act = float(np.mean(dh_arr[:n_active_ch]))
                type_k_grids = np.array(
                    [sum(g.k_loss for g in ct.spacer_grids) for ct in compiled_types],
                    dtype=np.float64,
                )
                act_w = np.sum(ch_type_weights[:n_active_ch, :] * area_arr[:n_active_ch, None], axis=0)
                act_w_norm = act_w / max(float(np.sum(act_w)), 1e-12)
                k_grids_est = float(np.dot(act_w_norm, type_k_grids))
                k_in_est = float(np.dot(act_w_norm, type_k_in))
                k_out_est = float(np.dot(act_w_norm, type_k_out))
                k_act_est = 0.018 * (assy.height / max(dh_act, 1e-4)) + k_grids_est + k_in_est + k_out_est
                k_byp_pipe = 0.018 * (assy.height / max(self.bypass.dh, 1e-4)) + float(
                    outlet_k[bypass_ch_id]
                )
                r_f = self.bypass.flow_fraction / max(1.0 - self.bypass.flow_fraction, 1e-6)
                r_a = float(area_arr[bypass_ch_id]) / max(total_active_area, 1e-12)
                inlet_k[bypass_ch_id] = max(0.0, k_act_est * ((r_a / max(r_f, 1e-6)) ** 2) - k_byp_pipe)

        gap_from_arr = np.asarray(g_from, dtype=np.int32)
        gap_to_arr = np.asarray(g_to, dtype=np.int32)
        gap_width_arr = np.asarray(g_width, dtype=np.float64)
        gap_length_arr = np.asarray(g_length, dtype=np.float64)
        gap_k_mult_arr = np.asarray(g_k_mult, dtype=np.float64)
        gap_beta_mult_arr = np.asarray(g_beta_mult, dtype=np.float64)
        gap_swirl_arr = np.asarray(g_swirl_sign, dtype=np.float64)
        gap_active_arr = np.asarray(g_active, dtype=np.bool_)
        gap_same_type_arr = np.asarray(g_same_type, dtype=np.int32)

        ch_gap_ptr, ch_gap_indices, ch_gap_sign = build_channel_gap_csr(
            n_ch, gap_from_arr, gap_to_arr
        )

        # Axial mesh aligned to spacer grids and axial blockages (homogeneous or heterogeneous)
        type_grids_all = tuple(ct.spacer_grids for ct in compiled_types)
        type_blks_all = tuple(ct.local_blockages for ct in compiled_types)
        has_any_grids = any(len(gs) > 0 for gs in type_grids_all)

        if n_types == 1 and not has_any_local_blk:
            z_nodes, placements = build_grid_aligned_z_nodes(assy.height, assy.n_z, type_grids_all[0])
            dz = np.diff(z_nodes)
            n_z_eff = int(dz.shape[0])
            k_grid = np.zeros((n_z_eff, n_ch), dtype=np.float64)

            geom = SubchannelGeometry(
                z_nodes=z_nodes,
                dz=dz,
                area=area_arr,
                wetted_perim=pw_arr,
                heated_perim=ph_arr,
                dh=dh_arr,
                gap_from=gap_from_arr,
                gap_to=gap_to_arr,
                gap_width=gap_width_arr,
                gap_length=gap_length_arr,
                ch_gap_ptr=ch_gap_ptr,
                ch_gap_indices=ch_gap_indices,
                ch_gap_sign=ch_gap_sign,
                k_grid=k_grid,
                gap_k_mult=gap_k_mult_arr,
                gap_beta_mult=gap_beta_mult_arr,
                inlet_k_loss=inlet_k,
                outlet_k_loss=outlet_k,
                inlet_blocked=inlet_blk,
                outlet_blocked=outlet_blk,
                coarse_group=coarse_grp,
            )

            if type_grids_all[0]:
                geom = compile_core_spacer_grids(
                    geom,
                    type_grids_all[0],
                    placements,
                    channel_active_mask=~ch_is_byp,
                    channel_labels=ch_labels,
                    gap_active_mask=gap_active_arr,
                    gap_swirl_signs=gap_swirl_arr,
                    decay_superposition=self.decay_superposition,
                    compute_divfree_swirl=self.compute_divfree_swirl,
                )
        else:
            z_nodes, type_grid_spans, type_blk_spans = build_heterogeneous_grid_aligned_z_nodes(
                assy.height,
                assy.n_z,
                type_grids_all,
                type_blks_all,
            )
            dz = np.diff(z_nodes)
            n_z_eff = int(dz.shape[0])
            k_grid = np.zeros((n_z_eff, n_ch), dtype=np.float64)

            geom = SubchannelGeometry(
                z_nodes=z_nodes,
                dz=dz,
                area=area_arr,
                wetted_perim=pw_arr,
                heated_perim=ph_arr,
                dh=dh_arr,
                gap_from=gap_from_arr,
                gap_to=gap_to_arr,
                gap_width=gap_width_arr,
                gap_length=gap_length_arr,
                ch_gap_ptr=ch_gap_ptr,
                ch_gap_indices=ch_gap_indices,
                ch_gap_sign=ch_gap_sign,
                k_grid=k_grid,
                gap_k_mult=gap_k_mult_arr,
                gap_beta_mult=gap_beta_mult_arr,
                inlet_k_loss=inlet_k,
                outlet_k_loss=outlet_k,
                inlet_blocked=inlet_blk,
                outlet_blocked=outlet_blk,
                coarse_group=coarse_grp,
            )

            # Compile localized losses of axial blockages (per assembly or per subchannel)
            local_blk_k = np.zeros((n_z_eff, n_ch), dtype=np.float64)
            if has_any_local_blk:
                for s_idx in range(len(active_coords)):
                    t_id = slot_type_id_list[s_idx]
                    blks_t = type_blks_all[t_id]
                    spans_t = type_blk_spans[t_id]
                    if not blks_t or not spans_t:
                        continue
                    fid_s = active_fid[active_coords[s_idx]]
                    for spn in spans_t:
                        blk = blks_t[spn.item_index]
                        c0, c1 = spn.cell_start, spn.cell_end
                        span_dz = dz[c0 : c1 + 1]
                        fracs = span_dz / max(float(np.sum(span_dz)), 1.0e-12)
                        k_full = blk.effective_k_loss

                        if not blk.subchannels:
                            # Apply to all channels of this assembly (weighted if shared)
                            grid_raw_s = slot_local_cell_grid_raw[s_idx]
                            seen_f: set[int] = set()
                            for row_r in grid_raw_s:
                                for rcid in row_r:
                                    fcid = raw_to_final[rcid]
                                    if fcid in seen_f:
                                        continue
                                    seen_f.add(fcid)
                                    w_own = float(ch_type_weights[fcid, t_id])
                                    for off, fr in enumerate(fracs):
                                        local_blk_k[c0 + off, fcid] += k_full * w_own * float(fr)
                        elif fid_s == "pin_by_pin":
                            sub_map = slot_sub_raw_by_orig_list[s_idx]
                            for sy, sx in blk.subchannels:
                                rcid_opt = sub_map.get((sy, sx))
                                if rcid_opt is None:
                                    continue
                                fcid = raw_to_final[rcid_opt]
                                for off, fr in enumerate(fracs):
                                    local_blk_k[c0 + off, fcid] += k_full * float(fr)
                        else:
                            # Coarse mode (lumped_1ch / lumped_4ch): area weighted by blocked subchannels
                            blk_set = set(blk.subchannels)
                            for rcid, sub_areas, a_tot_c in slot_coarse_overlaps_list[s_idx]:
                                if a_tot_c <= 0.0:
                                    continue
                                a_hit = sum(
                                    av for coord, av in sub_areas.items() if coord in blk_set
                                )
                                if a_hit <= 0.0:
                                    continue
                                area_f = min(1.0, a_hit / a_tot_c)
                                if blk.k_loss_override is not None:
                                    k_eff_c = blk.k_loss_override * area_f
                                else:
                                    eps_eff_c = min(0.94, blk.blockage_ratio * area_f)
                                    k_eff_c = float(blockage_loss_coefficient(eps_eff_c))
                                fcid = raw_to_final[rcid]
                                for off, fr in enumerate(fracs):
                                    local_blk_k[c0 + off, fcid] += k_eff_c * float(fr)

            if has_any_grids or has_any_local_blk:
                n_gap_eff = int(gap_from_arr.shape[0])
                gap_type_weights: NDArray[np.float64] = np.zeros(
                    (n_gap_eff, n_types), dtype=np.float64
                )
                if n_gap_eff > 0:
                    gap_type_weights = 0.5 * (
                        ch_type_weights[gap_from_arr, :] + ch_type_weights[gap_to_arr, :]
                    )
                    gap_type_weights = np.where(gap_active_arr[:, None], gap_type_weights, 0.0)
                geom = compile_heterogeneous_core_spacer_grids(
                    geom,
                    type_grids_all,
                    type_grid_spans,
                    channel_type_weights=ch_type_weights,
                    channel_labels=ch_labels,
                    gap_type_weights=gap_type_weights,
                    gap_swirl_signs=gap_swirl_arr,
                    gap_same_type_id=gap_same_type_arr,
                    local_blockage_k=local_blk_k if has_any_local_blk else None,
                    decay_superposition=self.decay_superposition,
                    compute_divfree_swirl=self.compute_divfree_swirl,
                )

        # 7. Compile RodTopology in CSR with the final post-merge IDs
        n_rods_tot = len(raw_rods)
        rod_ptr = np.zeros(n_rods_tot + 1, dtype=np.int32)
        rod_indices_list: list[int] = []
        rod_weights_list: list[float] = []
        rod_scale = np.empty(n_rods_tot, dtype=np.float64)
        rod_gt_arr = np.empty(n_rods_tot, dtype=np.bool_)
        rod_assy_arr = np.empty(n_rods_tot, dtype=np.int32)
        rod_xy_arr = np.empty((n_rods_tot, 2), dtype=np.float64)
        rod_loc_ij = np.empty((n_rods_tot, 2), dtype=np.int32)
        rod_coarse_arr = np.empty(n_rods_tot, dtype=np.bool_)
        rod_diam_arr = np.empty(n_rods_tot, dtype=np.float64)
        rod_d_ovr_arr = np.empty(n_rods_tot, dtype=np.bool_)

        for r_idx, (
            s_idx,
            px,
            py,
            ry,
            rx,
            is_gt_r,
            is_c_r,
            p_sc,
            r_diam,
            has_d_ovr,
            adj_raw,
        ) in enumerate(raw_rods):
            rod_ptr[r_idx] = len(rod_indices_list)
            merged_w: dict[int, float] = {}
            for raw_c, w_val in adj_raw:
                f_c = raw_to_final[raw_c]
                merged_w[f_c] = merged_w.get(f_c, 0.0) + w_val
            for f_c, w_val in sorted(merged_w.items()):
                rod_indices_list.append(f_c)
                rod_weights_list.append(w_val)

            rod_scale[r_idx] = p_sc
            rod_gt_arr[r_idx] = is_gt_r
            rod_assy_arr[r_idx] = s_idx
            rod_xy_arr[r_idx, 0] = px
            rod_xy_arr[r_idx, 1] = py
            rod_loc_ij[r_idx, 0] = ry
            rod_loc_ij[r_idx, 1] = rx
            rod_coarse_arr[r_idx] = is_c_r
            rod_diam_arr[r_idx] = r_diam
            rod_d_ovr_arr[r_idx] = has_d_ovr
        rod_ptr[n_rods_tot] = len(rod_indices_list)

        rod_topo = RodTopology(
            rod_ch_ptr=rod_ptr,
            rod_ch_indices=np.asarray(rod_indices_list, dtype=np.int32),
            rod_ch_weights=np.asarray(rod_weights_list, dtype=np.float64),
            rod_power_scale=rod_scale,
            rod_is_guide_tube=rod_gt_arr,
            rod_assembly_idx=rod_assy_arr,
            rod_xy=rod_xy_arr,
            rod_local_ij=rod_loc_ij,
            rod_is_coarse=rod_coarse_arr,
            rod_diameter=rod_diam_arr,
            rod_has_diameter_override=rod_d_ovr_arr,
        )

        # 8. Compile final AssemblySlotInfo with local -> global mappings
        slots_info: list[AssemblySlotInfo] = []
        slot_by_coord: dict[tuple[int, int], int] = {}
        slot_has_ax_blk: list[bool] = []
        for s_idx, (ay, ax) in enumerate(active_coords):
            grid_raw = slot_local_cell_grid_raw[s_idx]
            ny_loc, nx_loc = slot_ny_nx_list[s_idx]
            final_grid = tuple(
                tuple(raw_to_final[grid_raw[iy][ix]] for ix in range(nx_loc))
                for iy in range(ny_loc)
            )
            ch_set = sorted({cid for row in final_grid for cid in row})
            t_id_s = slot_type_id_list[s_idx]
            slot_has_ax_blk.append(len(compiled_types[t_id_s].local_blockages) > 0)
            slots_info.append(
                AssemblySlotInfo(
                    slot_index=s_idx,
                    ay=ay,
                    ax=ax,
                    fidelity=active_fid[(ay, ax)],
                    bounds=slot_bounds_list[s_idx],
                    area_fraction=slot_area_frac_list[s_idx],
                    ny_local=ny_loc,
                    nx_local=nx_loc,
                    channel_ids=tuple(ch_set),
                    local_grid_channel_ids=final_grid,
                    n_fuel_rods_equiv=slot_fuel_equiv_list[s_idx],
                    spider_insertion=slot_spider_ins_list[s_idx],
                    assembly_type=slot_type_name_list[s_idx],
                    assembly_type_id=t_id_s,
                )
            )
            slot_by_coord[(ay, ax)] = s_idx

        return CoreModel(
            name=self.name,
            symmetry=self.symmetry,
            symmetry_factor=sym_factor,
            boundary_mode=self.boundary_mode,
            assembly_pitch=p_assy,
            pin_pitch=pin_p,
            rod_diameter=assy.rod_diameter,
            guide_tube_diameter=assy.effective_guide_tube_diameter,
            height=assy.height,
            core_grid_shape=(n_ay, n_ax),
            core_mask=self.core_mask.copy(),
            geometry=geom,
            rod_topology=rod_topo,
            assembly_slots=tuple(slots_info),
            channel_bounds=ch_bounds,
            channel_assembly_idx=ch_assy_idx,
            channel_fidelity_code=ch_fid_code,
            channel_is_bypass=ch_is_byp,
            bypass_channel_id=bypass_ch_id,
            bypass_spec=self.bypass,
            lower_nozzle=self.lower_nozzle,
            upper_nozzle=self.upper_nozzle,
            _slot_by_coord=slot_by_coord,
            assembly_type_names=tuple(ct.spec.name for ct in compiled_types),
            channel_assembly_type_id=ch_type_id_arr,
            type_fuel_specs=tuple(ct.spec.fuel_spec for ct in compiled_types),
            slot_has_axial_blockage=tuple(slot_has_ax_blk),
            is_heterogeneous=is_heterogeneous,
            channel_outlet_k_base=ch_out_k_base,
            channel_outlet_eps_base=ch_out_eps_base,
            channel_spider_weight=ch_spider_w,
        )
