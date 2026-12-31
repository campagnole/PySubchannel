from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pysubchannel.closures.nozzles import blockage_loss_coefficient
from pysubchannel.core.database import AssemblyDatabase
from pysubchannel.core.geometry import SubchannelGeometry, build_channel_gap_csr
from pysubchannel.core.grids import (
    SpacerGridSpec,
    build_grid_aligned_z_nodes,
    compile_spacer_grids_into_geometry,
)

# Canonical 0-indexed (ry, rx) positions loaded from the modular `assemblies.yaml` database
_DEFAULT_ASSEMBLY_DB = AssemblyDatabase.default()
VERA_17X17_GUIDE_TUBES: tuple[tuple[int, int], ...] = (
    _DEFAULT_ASSEMBLY_DB.get("vera_17x17").guide_tube_positions
)
BEAVRS_17X17_GUIDE_TUBES: tuple[tuple[int, int], ...] = (
    _DEFAULT_ASSEMBLY_DB.get("beavrs_17x17").guide_tube_positions
)


def get_standard_guide_tube_positions(
    arrangement: str,
    n_rods: int | None = None,
) -> tuple[tuple[int, int], ...]:
    """Return 0-indexed (ry, rx) coordinates of standard PWR guide tube arrangements."""
    key = arrangement.strip().lower()
    if key == "none":
        return ()
    if key == "vera_17x17":
        if n_rods is not None and n_rods != 17:
            raise ValueError("Arrangement 'vera_17x17' requires n_rods == 17.")
        return VERA_17X17_GUIDE_TUBES
    if key == "beavrs_17x17":
        if n_rods is not None and n_rods != 17:
            raise ValueError("Arrangement 'beavrs_17x17' requires n_rods == 17.")
        return BEAVRS_17X17_GUIDE_TUBES
    if key == "center":
        if n_rods is None or n_rods < 1:
            raise ValueError("Arrangement 'center' requires n_rods >= 1.")
        if n_rods % 2 == 1:
            c = n_rods // 2
            return ((c, c),)
        c = n_rods // 2
        return ((c - 1, c - 1), (c - 1, c), (c, c - 1), (c, c))
    raise ValueError(
        f"Unknown guide tube arrangement: '{arrangement}'. "
        "Use 'none', 'vera_17x17', 'beavrs_17x17', 'center', or 'custom'."
    )


def build_guide_tube_mask(
    n_rods: int,
    guide_tube_positions: Sequence[tuple[int, int]] | None = None,
    guide_tube_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.bool_]:
    """Build and validate the boolean (n_rods, n_rods) guide tube mask."""
    if n_rods < 1:
        raise ValueError("n_rods must be >= 1.")
    if guide_tube_positions is not None and guide_tube_mask is not None:
        raise ValueError("Specify only guide_tube_positions OR guide_tube_mask, not both.")

    if guide_tube_mask is not None:
        mask = np.asarray(guide_tube_mask, dtype=np.bool_)
        if mask.shape != (n_rods, n_rods):
            raise ValueError(
                f"guide_tube_mask must have shape ({n_rods}, {n_rods}), got {mask.shape}."
            )
        return mask.copy()

    mask = np.zeros((n_rods, n_rods), dtype=np.bool_)
    if guide_tube_positions is not None:
        for pos in guide_tube_positions:
            if len(pos) != 2:
                raise ValueError(f"Invalid guide tube position: {pos!r}. Expected (ry, rx).")
            ry, rx = int(pos[0]), int(pos[1])
            if not (0 <= ry < n_rods and 0 <= rx < n_rods):
                raise ValueError(
                    f"Guide tube position ({ry}, {rx}) out of bounds for "
                    f"{n_rods}x{n_rods} arrangement (0..{n_rods - 1})."
                )
            mask[ry, rx] = True
    return mask


VALID_BOUNDARY_CONDITIONS = frozenset({"wall", "symmetry"})
VALID_RADIAL_PROFILES = frozenset({"uniform", "cosine", "custom"})


def build_radial_power_factors(
    n_rods: int,
    radial_profile: str = "uniform",
    *,
    guide_tube_mask: NDArray[np.bool_] | None = None,
    radial_peaking_factor: float = 1.30,
    custom_power_map: NDArray[np.float64] | Sequence[Sequence[float]] | None = None,
    hot_rod_factor: float = 1.0,
    normalize_custom: bool = False,
) -> NDArray[np.float64]:
    """Build the (n_rods, n_rods) matrix of per-rod radial power factors.

    Supports:
      - ``"uniform"``: factor 1.0 on all fuel rods (with optional ``hot_rod_factor``
        applied to the fuel rod closest to the center).
      - ``"cosine"``: symmetric 2D cosine profile ``C * cos(gamma * u_x) * cos(gamma * u_y)``
        normalized to unit mean over fuel rods with peak calibrated by
        ``radial_peaking_factor`` (>= 1.0).
      - ``"custom"``: explicit ``(n_rods, n_rods)`` per-rod matrix.

    Guide tube positions receive a factor of exactly 0.0.
    """
    if n_rods < 1:
        raise ValueError("n_rods must be >= 1.")

    key = radial_profile.strip().lower()
    if key not in VALID_RADIAL_PROFILES:
        raise ValueError(
            f"Invalid radial_profile: '{radial_profile}'. "
            f"Use one of {sorted(VALID_RADIAL_PROFILES)}."
        )

    gt_mask = (
        build_guide_tube_mask(n_rods, guide_tube_mask=guide_tube_mask)
        if guide_tube_mask is not None
        else np.zeros((n_rods, n_rods), dtype=np.bool_)
    )
    fuel_mask = ~gt_mask

    if key == "uniform":
        if not math.isfinite(hot_rod_factor) or hot_rod_factor < 0.0:
            raise ValueError(f"hot_rod_factor must be finite and >= 0, got {hot_rod_factor}.")
        factors = np.where(fuel_mask, 1.0, 0.0).astype(np.float64)
        if hot_rod_factor != 1.0 and np.any(fuel_mask):
            center_f = 0.5 * (n_rods - 1)
            best_pos = (n_rods // 2, n_rods // 2)
            if gt_mask[best_pos]:
                best_dist2 = float("inf")
                for ry in range(n_rods):
                    for rx in range(n_rods):
                        if gt_mask[ry, rx]:
                            continue
                        d2 = (ry - center_f) ** 2 + (rx - center_f) ** 2
                        if d2 < best_dist2:
                            best_dist2 = d2
                            best_pos = (ry, rx)
            factors[best_pos] *= float(hot_rod_factor)
        return factors

    if key == "cosine":
        if not math.isfinite(radial_peaking_factor) or radial_peaking_factor < 1.0:
            raise ValueError(
                f"radial_peaking_factor must be finite and >= 1.0, got {radial_peaking_factor}."
            )
        factors = np.where(fuel_mask, 1.0, 0.0).astype(np.float64)
        if n_rods <= 1 or radial_peaking_factor == 1.0 or not np.any(fuel_mask):
            return factors

        center_f = 0.5 * (n_rods - 1)
        r_max = 0.5 * float(n_rods)
        coords = (np.arange(n_rods, dtype=np.float64) - center_f) / r_max
        uy, ux = np.meshgrid(coords, coords, indexing="ij")

        def _eval_cosine(gamma: float) -> tuple[NDArray[np.float64], float]:
            raw = np.cos(gamma * ux) * np.cos(gamma * uy)
            raw = np.where(fuel_mask, raw, 0.0)
            mean_f = float(np.mean(raw[fuel_mask]))
            norm = raw / max(mean_f, 1e-15)
            peak = float(np.max(norm[fuel_mask]))
            return norm, peak

        gamma_hi = 0.99 * 0.5 * math.pi
        norm_hi, peak_hi = _eval_cosine(gamma_hi)
        if radial_peaking_factor >= peak_hi:
            return norm_hi

        lo = 0.0
        hi = gamma_hi
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            _, pk = _eval_cosine(mid)
            if pk < radial_peaking_factor:
                lo = mid
            else:
                hi = mid
        norm_final, _ = _eval_cosine(0.5 * (lo + hi))
        return norm_final

    # key == "custom"
    if custom_power_map is None:
        raise ValueError("radial_profile='custom' requires `custom_power_map` of shape (n_rods, n_rods).")
    arr = np.asarray(custom_power_map, dtype=np.float64)
    if arr.shape != (n_rods, n_rods):
        raise ValueError(
            f"custom_power_map must have shape ({n_rods}, {n_rods}), got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("custom_power_map contains non-finite values (NaN or Inf).")
    if np.any(arr < 0.0):
        raise ValueError("custom_power_map must contain only non-negative values (>= 0).")

    factors = np.where(fuel_mask, arr, 0.0).astype(np.float64)
    if normalize_custom and np.any(fuel_mask):
        mean_f = float(np.mean(factors[fuel_mask]))
        if mean_f > 0.0:
            factors[fuel_mask] /= mean_f
    return factors


@dataclass(frozen=True)
class PWRAssembly:
    """High-level specification of a PWR fuel assembly (preprocessing layer).

    Supports full 16x16, 17x17, or any square N x N lattice, with configurable
    guide tube placement, spacer grids, and lateral boundary condition
    ('wall' or 'symmetry').
    """

    n_rods: int
    pitch: float
    rod_diameter: float
    height: float
    n_z: int
    wall_distance: float | None = None
    include_wall_friction: bool | None = None
    boundary_condition: str = "wall"
    guide_tube_positions: tuple[tuple[int, int], ...] = ()
    guide_tube_diameter: float | None = None
    control_rod_positions: tuple[tuple[int, int], ...] = ()
    lower_nozzle_k: float = 0.0
    lower_nozzle_blockage: float = 0.0
    lower_nozzle_length: float = 0.0
    upper_nozzle_k: float = 0.0
    upper_nozzle_blockage: float = 0.0
    upper_nozzle_length: float = 0.0
    arrangement_name: str = "custom"
    spacer_grids: tuple[SpacerGridSpec, ...] = ()
    decay_superposition: str = "max"

    @property
    def total_axial_length(self) -> float:
        """Total assembly axial length [m]: lower nozzle + active height + upper nozzle."""
        return float(self.lower_nozzle_length + self.height + self.upper_nozzle_length)

    @property
    def lateral_width(self) -> float:
        """Outer lateral envelope width [m] of the assembly."""
        wd = 0.5 * self.pitch if self.wall_distance is None else float(self.wall_distance)
        return float((self.n_rods - 1) * self.pitch + 2.0 * wd)

    def guide_tube_mask(self) -> NDArray[np.bool_]:
        """Return a boolean (n_rods, n_rods) mask with True at guide tube positions."""
        return build_guide_tube_mask(self.n_rods, guide_tube_positions=self.guide_tube_positions)

    @property
    def n_guide_tubes(self) -> int:
        return int(np.sum(self.guide_tube_mask()))

    @property
    def n_fuel_rods(self) -> int:
        return self.n_rods * self.n_rods - self.n_guide_tubes

    @property
    def effective_guide_tube_diameter(self) -> float:
        return self.rod_diameter if self.guide_tube_diameter is None else self.guide_tube_diameter

    def build_geometry(self) -> SubchannelGeometry:
        """Generate the SoA SubchannelGeometry representation ready for the solver."""
        return build_pwr_square_bundle(
            n_rods=self.n_rods,
            pitch=self.pitch,
            rod_diameter=self.rod_diameter,
            height=self.height,
            n_z=self.n_z,
            wall_distance=self.wall_distance,
            include_wall_friction=self.include_wall_friction,
            boundary_condition=self.boundary_condition,
            guide_tube_positions=self.guide_tube_positions,
            guide_tube_diameter=self.guide_tube_diameter,
            spacer_grids=self.spacer_grids,
            decay_superposition=self.decay_superposition,
            lower_nozzle_k=self.lower_nozzle_k,
            lower_nozzle_blockage=self.lower_nozzle_blockage,
            upper_nozzle_k=self.upper_nozzle_k,
            upper_nozzle_blockage=self.upper_nozzle_blockage,
        )

    def build_rod_power(
        self,
        q_rod_avg: float,
        *,
        z_nodes: NDArray[np.float64] | None = None,
        axial_profile: str = "uniform",
        axial_sine_shift: float = 0.0,
        axial_poly_coeffs: Sequence[float] | None = None,
        axial_poly_coord: str = "normalized",
        radial_profile: str = "uniform",
        radial_peaking_factor: float = 1.30,
        custom_power_map: NDArray[np.float64] | Sequence[Sequence[float]] | None = None,
        hot_rod_factor: float = 1.0,
        normalize_custom: bool = False,
    ) -> NDArray[np.float64]:
        """Build the 3D field `q_rod(n_z, n_rods, n_rods)` [W/m] combining axial and radial profiles."""
        if z_nodes is None:
            z_arr = np.linspace(0.0, self.height, self.n_z + 1, dtype=np.float64)
        else:
            z_arr = np.asarray(z_nodes, dtype=np.float64)

        axial = build_axial_power_factors(
            z_arr,
            axial_profile=axial_profile,
            axial_sine_shift=axial_sine_shift,
            axial_poly_coeffs=axial_poly_coeffs,
            axial_poly_coord=axial_poly_coord,
        )

        radial = build_radial_power_factors(
            self.n_rods,
            radial_profile=radial_profile,
            guide_tube_mask=self.guide_tube_mask(),
            radial_peaking_factor=radial_peaking_factor,
            custom_power_map=custom_power_map,
            hot_rod_factor=hot_rod_factor,
            normalize_custom=normalize_custom,
        )
        return np.ascontiguousarray(
            float(q_rod_avg) * axial[:, None, None] * radial[None, :, :],
            dtype=np.float64,
        )

    def map_rod_power(self, q_rod: NDArray[np.float64]) -> NDArray[np.float64]:
        """Map q_rod (n_z, n_rods, n_rods) to subchannels while zeroing guide tubes."""
        return map_rod_power_to_subchannels(
            self.n_rods, q_rod, guide_tube_mask=self.guide_tube_mask()
        )

    @classmethod
    def from_database(
        cls,
        name: str,
        *,
        n_z: int = 24,
        assemblies_db_path: str | None = None,
        height: float | None = None,
        pitch: float | None = None,
        rod_diameter: float | None = None,
        guide_tube_diameter: float | None = None,
        wall_distance: float | None = None,
        include_wall_friction: bool | None = None,
        boundary_condition: str | None = None,
        spacer_grids: tuple[SpacerGridSpec, ...] = (),
        decay_superposition: str = "max",
    ) -> PWRAssembly:
        """Build a `PWRAssembly` from the modular `assemblies.yaml` database."""
        rec = AssemblyDatabase.load(assemblies_db_path).get(name)
        return cls(
            n_rods=rec.n_rods,
            pitch=rec.pitch if pitch is None else float(pitch),
            rod_diameter=rec.rod_diameter if rod_diameter is None else float(rod_diameter),
            height=rec.height if height is None else float(height),
            n_z=n_z,
            wall_distance=rec.wall_distance if wall_distance is None else float(wall_distance),
            include_wall_friction=include_wall_friction,
            boundary_condition=(
                rec.boundary_condition if boundary_condition is None else boundary_condition
            ),
            guide_tube_positions=rec.guide_tube_positions,
            guide_tube_diameter=(
                rec.guide_tube_diameter
                if guide_tube_diameter is None
                else float(guide_tube_diameter)
            ),
            arrangement_name=rec.name,
            spacer_grids=spacer_grids,
            decay_superposition=decay_superposition,
        )

    @classmethod
    def vera_17x17(
        cls,
        *,
        n_z: int = 24,
        height: float | None = None,
        pitch: float | None = None,
        rod_diameter: float | None = None,
        guide_tube_diameter: float | None = None,
        wall_distance: float | None = None,
        include_wall_friction: bool | None = None,
        boundary_condition: str = "symmetry",
        spacer_grids: tuple[SpacerGridSpec, ...] = (),
        decay_superposition: str = "max",
    ) -> PWRAssembly:
        """VERA 17x17 Standard fuel assembly (Godfrey, 2014) loaded from `assemblies.yaml`."""
        return cls.from_database(
            "vera_17x17",
            n_z=n_z,
            height=height,
            pitch=pitch,
            rod_diameter=rod_diameter,
            guide_tube_diameter=guide_tube_diameter,
            wall_distance=wall_distance,
            include_wall_friction=include_wall_friction,
            boundary_condition=boundary_condition,
            spacer_grids=spacer_grids,
            decay_superposition=decay_superposition,
        )

    @classmethod
    def beavrs_17x17(
        cls,
        *,
        n_z: int = 24,
        height: float | None = None,
        pitch: float | None = None,
        rod_diameter: float | None = None,
        guide_tube_diameter: float | None = None,
        wall_distance: float | None = None,
        include_wall_friction: bool | None = None,
        boundary_condition: str = "symmetry",
        spacer_grids: tuple[SpacerGridSpec, ...] = (),
        decay_superposition: str = "max",
    ) -> PWRAssembly:
        """BEAVRS 17x17 OFA fuel assembly (Horelik et al., 2016) loaded from `assemblies.yaml`."""
        return cls.from_database(
            "beavrs_17x17",
            n_z=n_z,
            height=height,
            pitch=pitch,
            rod_diameter=rod_diameter,
            guide_tube_diameter=guide_tube_diameter,
            wall_distance=wall_distance,
            include_wall_friction=include_wall_friction,
            boundary_condition=boundary_condition,
            spacer_grids=spacer_grids,
            decay_superposition=decay_superposition,
        )


def build_pwr_square_bundle(
    n_rods: int,
    pitch: float,
    rod_diameter: float,
    height: float,
    n_z: int,
    wall_distance: float | None = None,
    include_wall_friction: bool | None = None,
    boundary_condition: str = "wall",
    guide_tube_positions: Sequence[tuple[int, int]] | None = None,
    guide_tube_mask: NDArray[np.bool_] | None = None,
    guide_tube_diameter: float | None = None,
    spacer_grids: Sequence[SpacerGridSpec] | None = None,
    decay_superposition: str = "max",
    lower_nozzle_k: float = 0.0,
    lower_nozzle_blockage: float = 0.0,
    upper_nozzle_k: float = 0.0,
    upper_nozzle_blockage: float = 0.0,
) -> SubchannelGeometry:
    """Generate the SoA geometry of a square PWR bundle with (n_rods x n_rods) positions.

    Supports full 16x16, 17x17, or any N x N arrangement, allowing specification of
    guide tube positions, spacer grids, and lateral boundary condition
    (`"wall"` for duct/wall with friction, or `"symmetry"` for an infinite lattice
    without wall friction and a symmetry plane at `pitch / 2`).
    """
    if n_rods < 1:
        raise ValueError("n_rods must be >= 1.")
    if rod_diameter <= 0.0 or rod_diameter >= pitch:
        raise ValueError("rod_diameter must be positive and strictly less than pitch.")

    bc = boundary_condition.strip().lower()
    if bc not in VALID_BOUNDARY_CONDITIONS:
        raise ValueError(
            f"Invalid boundary_condition: '{boundary_condition}'. "
            f"Use one of {sorted(VALID_BOUNDARY_CONDITIONS)}."
        )
    if bc == "symmetry":
        if include_wall_friction is True:
            raise ValueError(
                "Boundary condition 'symmetry' is incompatible with include_wall_friction=True."
            )
        eff_wall_friction = False
    else:
        eff_wall_friction = True if include_wall_friction is None else bool(include_wall_friction)

    gt_mask = build_guide_tube_mask(
        n_rods, guide_tube_positions=guide_tube_positions, guide_tube_mask=guide_tube_mask
    )
    gt_diam = rod_diameter if guide_tube_diameter is None else float(guide_tube_diameter)
    if gt_diam <= 0.0 or gt_diam >= pitch:
        raise ValueError("guide_tube_diameter must be positive and strictly less than pitch.")

    r_rod = 0.5 * rod_diameter
    r_gt = 0.5 * gt_diam
    if bc == "symmetry" and wall_distance is None:
        w_dist = 0.5 * pitch
    else:
        w_dist = 0.5 * pitch if wall_distance is None else wall_distance
    if w_dist <= r_rod:
        raise ValueError("wall_distance must be greater than the rod radius.")

    pin_radius = np.where(gt_mask, r_gt, r_rod).astype(np.float64)

    n_side = n_rods + 1
    n_ch = n_side * n_side

    # dx/dy widths of each subchannel strip
    widths = np.full(n_side, pitch, dtype=np.float64)
    widths[0] = w_dist
    widths[-1] = w_dist

    # Centroid coordinates of each cell (for centroid-to-centroid distance l_g)
    edges = np.zeros(n_side + 1, dtype=np.float64)
    edges[1:] = np.cumsum(widths)
    centers = 0.5 * (edges[:-1] + edges[1:])

    area = np.empty(n_ch, dtype=np.float64)
    p_heated = np.empty(n_ch, dtype=np.float64)
    p_wetted = np.empty(n_ch, dtype=np.float64)

    quarter_pi = 0.25 * math.pi
    half_pi = 0.5 * math.pi

    for iy in range(n_side):
        ry_candidates = [ry for ry in (iy - 1, iy) if 0 <= ry < n_rods]
        for ix in range(n_side):
            rx_candidates = [rx for rx in (ix - 1, ix) if 0 <= rx < n_rods]
            ch = iy * n_side + ix
            is_x_edge = ix == 0 or ix == n_side - 1
            is_y_edge = iy == 0 or iy == n_side - 1

            if is_x_edge and is_y_edge:
                wall_p = widths[ix] + widths[iy]
            elif is_x_edge:
                wall_p = widths[iy]
            elif is_y_edge:
                wall_p = widths[ix]
            else:
                wall_p = 0.0

            solid_area = 0.0
            rod_wetted = 0.0
            rod_heated = 0.0
            for ry in ry_candidates:
                for rx in rx_candidates:
                    r_pin = float(pin_radius[ry, rx])
                    solid_area += quarter_pi * r_pin * r_pin
                    p_q = half_pi * r_pin
                    rod_wetted += p_q
                    if not gt_mask[ry, rx]:
                        rod_heated += p_q

            a_ch = widths[ix] * widths[iy] - solid_area
            if a_ch <= 0.0:
                raise ValueError(
                    f"Non-positive flow area in subchannel #{ch} (ix={ix}, iy={iy}). "
                    "Check pitch, wall_distance, and guide_tube_diameter."
                )
            area[ch] = a_ch
            p_heated[ch] = rod_heated
            p_wetted[ch] = rod_wetted + (wall_p if eff_wall_friction else 0.0)

    dh = 4.0 * area / p_wetted

    # Gap connectivity (horizontal and vertical) with canonical convention i < j
    g_from: list[int] = []
    g_to: list[int] = []
    g_width: list[float] = []
    g_length: list[float] = []

    for iy in range(n_side):
        for ix in range(n_side):
            ch = iy * n_side + ix
            # Rightward gap (ix -> ix + 1): crosses pin column rx = ix
            if ix + 1 < n_side:
                ch_right = iy * n_side + (ix + 1)
                if iy == 0:
                    s_g = w_dist - float(pin_radius[0, ix])
                elif iy == n_side - 1:
                    s_g = w_dist - float(pin_radius[n_rods - 1, ix])
                else:
                    s_g = pitch - float(pin_radius[iy - 1, ix]) - float(pin_radius[iy, ix])
                if s_g <= 0.0:
                    raise ValueError(
                        f"Non-positive horizontal gap width between subchannels {ch} and {ch_right} "
                        f"(s_g = {s_g * 1e3:.3f} mm). Check guide tube diameter and wall_distance."
                    )
                l_g = centers[ix + 1] - centers[ix]
                g_from.append(ch)
                g_to.append(ch_right)
                g_width.append(s_g)
                g_length.append(l_g)

            # Upward gap (iy -> iy + 1): crosses pin row ry = iy
            if iy + 1 < n_side:
                ch_up = (iy + 1) * n_side + ix
                if ix == 0:
                    s_g = w_dist - float(pin_radius[iy, 0])
                elif ix == n_side - 1:
                    s_g = w_dist - float(pin_radius[iy, n_rods - 1])
                else:
                    s_g = pitch - float(pin_radius[iy, ix - 1]) - float(pin_radius[iy, ix])
                if s_g <= 0.0:
                    raise ValueError(
                        f"Non-positive vertical gap width between subchannels {ch} and {ch_up} "
                        f"(s_g = {s_g * 1e3:.3f} mm). Check guide tube diameter and wall_distance."
                    )
                l_g = centers[iy + 1] - centers[iy]
                g_from.append(ch)
                g_to.append(ch_up)
                g_width.append(s_g)
                g_length.append(l_g)

    gap_from = np.asarray(g_from, dtype=np.int32)
    gap_to = np.asarray(g_to, dtype=np.int32)
    gap_width = np.asarray(g_width, dtype=np.float64)
    gap_length = np.asarray(g_length, dtype=np.float64)

    ch_gap_ptr, ch_gap_indices, ch_gap_sign = build_channel_gap_csr(n_ch, gap_from, gap_to)

    grids_tuple = tuple(spacer_grids) if spacer_grids else ()
    z_nodes, placements = build_grid_aligned_z_nodes(height, n_z, grids_tuple)
    dz = np.diff(z_nodes)
    n_z_eff = int(dz.shape[0])
    k_grid = np.zeros((n_z_eff, n_ch), dtype=np.float64)

    k_in_eff = float(lower_nozzle_k)
    if lower_nozzle_blockage > 0.0:
        k_in_eff += float(blockage_loss_coefficient(float(lower_nozzle_blockage)))
    k_out_eff = float(upper_nozzle_k)
    if upper_nozzle_blockage > 0.0:
        k_out_eff += float(blockage_loss_coefficient(float(upper_nozzle_blockage)))

    inlet_k_arr = (
        np.full(n_ch, k_in_eff, dtype=np.float64) if k_in_eff > 0.0 else np.zeros(n_ch, dtype=np.float64)
    )
    outlet_k_arr = (
        np.full(n_ch, k_out_eff, dtype=np.float64) if k_out_eff > 0.0 else np.zeros(n_ch, dtype=np.float64)
    )

    geom = SubchannelGeometry(
        z_nodes=z_nodes,
        dz=dz,
        area=area,
        wetted_perim=p_wetted,
        heated_perim=p_heated,
        dh=dh,
        gap_from=gap_from,
        gap_to=gap_to,
        gap_width=gap_width,
        gap_length=gap_length,
        ch_gap_ptr=ch_gap_ptr,
        ch_gap_indices=ch_gap_indices,
        ch_gap_sign=ch_gap_sign,
        k_grid=k_grid,
        inlet_k_loss=inlet_k_arr,
        outlet_k_loss=outlet_k_arr,
    )
    if grids_tuple:
        geom = compile_spacer_grids_into_geometry(
            geom,
            grids_tuple,
            placements,
            n_rods=n_rods,
            pitch=pitch,
            wall_distance=w_dist,
            boundary_condition=bc,
            decay_superposition=decay_superposition,
        )
    return geom


def build_axial_power_factors(
    z_nodes: NDArray[np.float64],
    *,
    axial_profile: str = "uniform",
    axial_sine_shift: float = 0.0,
    axial_poly_coeffs: Sequence[float] | None = None,
    axial_poly_coord: str = "normalized",
) -> NDArray[np.float64]:
    """Compute exact length-weighted unit-mean axial power factors (PHYSICS_SPEC §12.13).

    Args:
        z_nodes: Axial cell boundary coordinates [m], shape ``(n_z + 1,)``.
        axial_profile: ``"uniform"``, ``"sine"``, or ``"polynomial"``.
        axial_sine_shift: Dimensionless center shift ``(z_peak - H/2) / H`` in ``[-0.45, +0.45]``
            for ``axial_profile="sine"`` (0.0 reproduces exact centered ``sin(pi * z/H)``).
        axial_poly_coeffs: 1 to 5 polynomial coefficients ``[c0, c1, c2, c3, c4]`` for
            ``P(x) = c0 + c1*x + c2*x^2 + c3*x^3 + c4*x^4`` when ``axial_profile="polynomial"``.
        axial_poly_coord: ``"normalized"`` (``x = (z - z0) / H`` in ``[0, 1]``) or
            ``"z_m"`` (physical ``x = z - z0`` in ``[0, H]`` [m]).

    Returns:
        Contiguous ``float64`` array ``w`` of shape ``(n_z,)`` satisfying
        ``sum(w * dz) / H == 1.0`` to machine precision.
    """
    z_arr = np.asarray(z_nodes, dtype=np.float64)
    if z_arr.ndim != 1 or z_arr.size < 2:
        raise ValueError("z_nodes must be a 1D array with at least 2 entries.")
    dz = np.diff(z_arr)
    if np.any(dz <= 0.0):
        raise ValueError("z_nodes must be strictly increasing.")
    height_eff = float(z_arr[-1] - z_arr[0])
    z_mid = 0.5 * (z_arr[:-1] + z_arr[1:])
    xi = (z_mid - z_arr[0]) / height_eff

    ax_key = axial_profile.strip().lower()
    if ax_key == "uniform":
        return np.ones(dz.shape[0], dtype=np.float64)

    if ax_key == "sine":
        shift = float(axial_sine_shift)
        if not np.isfinite(shift) or not (-0.45 <= shift <= 0.45):
            raise ValueError(
                f"axial_sine_shift must be in [-0.45, +0.45], got {axial_sine_shift}."
            )
        if abs(shift) <= 1.0e-15:
            raw = np.sin(np.pi * xi)
        else:
            xi_peak = 0.5 + shift
            gamma = float(np.log(0.5) / np.log(xi_peak))
            eta = np.power(np.clip(xi, 0.0, 1.0), gamma)
            raw = np.sin(np.pi * eta)
        mean_ax = float(np.sum(raw * dz) / max(height_eff, 1.0e-15))
        if mean_ax <= 0.0:
            raise ValueError("Shifted sine axial profile integrated to a non-positive value.")
        return np.ascontiguousarray(raw / mean_ax, dtype=np.float64)

    if ax_key == "polynomial":
        if axial_poly_coeffs is None or len(axial_poly_coeffs) == 0:
            raise ValueError(
                "axial_profile='polynomial' requires 1 to 5 coefficients [c0, c1, c2, c3, c4]."
            )
        if len(axial_poly_coeffs) > 5:
            raise ValueError(
                f"axial_poly_coeffs supports up to 4th order (at most 5 coefficients), got {len(axial_poly_coeffs)}."
            )
        coeffs = [float(c) for c in axial_poly_coeffs]
        if any(not np.isfinite(c) for c in coeffs):
            raise ValueError("All axial_poly_coeffs must be finite numbers.")
        coord_key = axial_poly_coord.strip().lower()
        if coord_key == "normalized":
            x = xi
        elif coord_key in ("z_m", "physical", "z"):
            x = z_mid - z_arr[0]
        else:
            raise ValueError(
                f"Invalid axial_poly_coord: '{axial_poly_coord}'. Use 'normalized' or 'z_m'."
            )
        # Horner evaluation: c0 + x*(c1 + x*(c2 + x*(c3 + x*c4)))
        raw = np.zeros_like(x, dtype=np.float64)
        for c in reversed(coeffs):
            raw = raw * x + c
        min_v = float(np.min(raw))
        if min_v < -1.0e-12:
            raise ValueError(
                f"Polynomial axial power profile produced negative power (min={min_v:.6g}) along z. "
                "Adjust coefficients [c0..c4] so P(z) >= 0 everywhere."
            )
        raw = np.maximum(raw, 0.0)
        mean_ax = float(np.sum(raw * dz) / max(height_eff, 1.0e-15))
        if mean_ax <= 1.0e-15:
            raise ValueError(
                "Polynomial axial power profile has zero integral power along z. "
                "Provide non-zero positive coefficients."
            )
        return np.ascontiguousarray(raw / mean_ax, dtype=np.float64)

    raise ValueError(
        f"Invalid axial_profile: '{axial_profile}'. Use 'uniform', 'sine', or 'polynomial'."
    )


def map_rod_power_to_subchannels(
    n_rods: int,
    q_rod: NDArray[np.float64],
    guide_tube_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    """Map rod linear power [W/m] of shape (n_z, n_rods, n_rods)
    to subchannel linear power of shape (n_z, (n_rods+1)^2).

    Each fuel rod (ry, rx) contributes exactly 1/4 of its power to each of the
    4 surrounding subchannels, preserving exact energy conservation.
    Positions marked in ``guide_tube_mask`` contribute no thermal power.
    """
    if q_rod.ndim != 3 or q_rod.shape[1] != n_rods or q_rod.shape[2] != n_rods:
        raise ValueError(
            f"q_rod must have shape (n_z, {n_rods}, {n_rods}), got {q_rod.shape}."
        )

    gt_mask = (
        build_guide_tube_mask(n_rods, guide_tube_mask=guide_tube_mask)
        if guide_tube_mask is not None
        else None
    )

    n_z = q_rod.shape[0]
    n_side = n_rods + 1
    q_ch = np.zeros((n_z, n_side * n_side), dtype=np.float64)

    for ry in range(n_rods):
        for rx in range(n_rods):
            if gt_mask is not None and gt_mask[ry, rx]:
                continue
            q_quarter = 0.25 * q_rod[:, ry, rx]
            c00 = ry * n_side + rx
            c10 = ry * n_side + (rx + 1)
            c01 = (ry + 1) * n_side + rx
            c11 = (ry + 1) * n_side + (rx + 1)
            q_ch[:, c00] += q_quarter
            q_ch[:, c10] += q_quarter
            q_ch[:, c01] += q_quarter
            q_ch[:, c11] += q_quarter
    return q_ch
