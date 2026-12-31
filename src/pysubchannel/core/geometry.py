from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray

N_CHUN_OH_PARAMS = 10


def _empty_2d() -> NDArray[np.float64]:
    return np.empty((0, 0), dtype=np.float64)


def _empty_3d_chun_oh() -> NDArray[np.float64]:
    return np.empty((0, 0, N_CHUN_OH_PARAMS), dtype=np.float64)


def _empty_1d_f64() -> NDArray[np.float64]:
    return np.empty(0, dtype=np.float64)


def _empty_1d_i8() -> NDArray[np.int8]:
    return np.empty(0, dtype=np.int8)


def _empty_1d_i32() -> NDArray[np.int32]:
    return np.empty(0, dtype=np.int32)


@dataclass(frozen=True)
class SubchannelGeometry:
    """SoA representation of the axial geometry and lateral connectivity of a PWR bundle."""

    # Axial mesh: z_nodes has size (n_z + 1), dz has size (n_z,)
    z_nodes: NDArray[np.float64]
    dz: NDArray[np.float64]

    # Subchannel geometric properties: size (n_ch,)
    area: NDArray[np.float64]            # Flow area A_i [m^2]
    wetted_perim: NDArray[np.float64]    # Wetted perimeter P_w,i [m]
    heated_perim: NDArray[np.float64]    # Heated perimeter P_h,i [m]
    dh: NDArray[np.float64]              # Hydraulic diameter D_h,i [m]

    # Gap connectivity: size (n_gap,)
    gap_from: NDArray[np.int32]          # Index i (< j)
    gap_to: NDArray[np.int32]            # Index j (> i)
    gap_width: NDArray[np.float64]       # Gap width s_g [m]
    gap_length: NDArray[np.float64]      # Centroid-to-centroid distance l_g [m]

    # CSR index for fast traversal of gaps incident to each subchannel i
    ch_gap_ptr: NDArray[np.int32]        # Size (n_ch + 1,)
    ch_gap_indices: NDArray[np.int32]    # Size (2 * n_gap,)
    ch_gap_sign: NDArray[np.int8]        # +1 if i == from[g], -1 if i == to[g]

    # Direct/detailed localized spacer grid loss: shape (n_z, n_ch)
    k_grid: NDArray[np.float64]

    # Pre-compiled spacer grid SoA fields (Wave 1)
    # Squared blockage eps^2 for Rehme dynamic loss C_v(Re) * eps^2: (n_z, n_ch)
    grid_rehme_eps2: NDArray[np.float64] = field(default_factory=_empty_2d)
    # SoA parameters for the mechanistic grid model (Chun & Oh, 1998; In et al., 2002):
    # shape (0, 0, 10) when inactive or (n_z, n_ch, 10) when active
    grid_chun_oh_params: NDArray[np.float64] = field(default_factory=_empty_3d_chun_oh)
    # Pluggable Re-dependent spacer-grid loss models: tuple of (model_name, params[n_z, n_ch, 10])
    grid_dynamic_models: tuple[tuple[str, NDArray[np.float64]], ...] = ()
    # Turbulent mixing increment Delta_beta(z, g) with axial decay: (n_z, n_gap)
    beta_grid_add: NDArray[np.float64] = field(default_factory=_empty_2d)
    # Directed vane force coefficient C_vane(z, g) for SIMPLE lateral momentum: (n_z, n_gap)
    vane_force_coeff: NDArray[np.float64] = field(default_factory=_empty_2d)
    # Divergence-free projection of C_vane(z, g) for didactic thermal mode: (n_z, n_gap)
    vane_swirl_divfree: NDArray[np.float64] = field(default_factory=_empty_2d)
    # Convective HTC multiplier (Yao-Hochreiter-Leech) Nu/Nu_0: (n_z, n_ch)
    htc_grid_mult: NDArray[np.float64] = field(default_factory=_empty_2d)
    # Effective upstream grid TDC for Tong W-3 spacer factor (F_s): (n_z, n_ch)
    grid_tdc_eff: NDArray[np.float64] = field(default_factory=_empty_2d)
    # Explicit override for grid CHF multiplier (<= 0 uses Tong F_s): (n_z, n_ch)
    f_chf_grid_override: NDArray[np.float64] = field(default_factory=_empty_2d)

    # Multi-scale SoA fields, lower/upper nozzles, blockages, and aggregation (Wave 3)
    # Lateral loss multiplier K_G per gap (1.0 pin-by-pin; >= 1.0 in coarse gaps): (n_gap,)
    gap_k_mult: NDArray[np.float64] = field(default_factory=_empty_1d_f64)
    # Turbulent mixing multiplier beta per gap (1.0 pin-by-pin; P_pin/l_g in coarse): (n_gap,)
    gap_beta_mult: NDArray[np.float64] = field(default_factory=_empty_1d_f64)
    # Localized inlet loss (lower nozzle + orificing + partial blockage): (n_ch,)
    inlet_k_loss: NDArray[np.float64] = field(default_factory=_empty_1d_f64)
    # Localized outlet loss (upper nozzle + RCCA spider + partial blockage): (n_ch,)
    outlet_k_loss: NDArray[np.float64] = field(default_factory=_empty_1d_f64)
    # Total inlet blockage mask (0=open, 1=fully blocked): (n_ch,)
    inlet_blocked: NDArray[np.int8] = field(default_factory=_empty_1d_i8)
    # Total outlet blockage mask (0=open, 1=fully blocked): (n_ch,)
    outlet_blocked: NDArray[np.int8] = field(default_factory=_empty_1d_i8)
    # Coarse group index per subchannel for 2-level preconditioner (empty = automatic aggregation): (n_ch,)
    coarse_group: NDArray[np.int32] = field(default_factory=_empty_1d_i32)

    # Optional 2D axial geometric deformation fields (Wave 5, v0.5.0)
    # shape (0, 0) when inactive or (n_z, n_ch) / (n_z, n_gap) when active
    area_z: NDArray[np.float64] = field(default_factory=_empty_2d)
    wetted_perim_z: NDArray[np.float64] = field(default_factory=_empty_2d)
    heated_perim_z: NDArray[np.float64] = field(default_factory=_empty_2d)
    dh_z: NDArray[np.float64] = field(default_factory=_empty_2d)
    gap_width_z: NDArray[np.float64] = field(default_factory=_empty_2d)

    def __post_init__(self) -> None:
        n_z = int(self.dz.shape[0])
        n_ch = int(self.area.shape[0])
        n_gap = int(self.gap_from.shape[0])

        ch_fields: tuple[tuple[str, float], ...] = (
            ("grid_rehme_eps2", 0.0),
            ("htc_grid_mult", 1.0),
            ("grid_tdc_eff", 0.0),
            ("f_chf_grid_override", 0.0),
        )
        for name, fill_val in ch_fields:
            arr = getattr(self, name)
            if arr.shape == (0, 0):
                filled = (
                    np.ones((n_z, n_ch), dtype=np.float64)
                    if fill_val == 1.0
                    else np.zeros((n_z, n_ch), dtype=np.float64)
                )
                object.__setattr__(self, name, filled)
            else:
                if arr.shape != (n_z, n_ch):
                    raise ValueError(
                        f"Field '{name}' must have shape ({n_z}, {n_ch}), got {arr.shape}."
                    )
                object.__setattr__(self, name, np.ascontiguousarray(arr, dtype=np.float64))

        gap_fields = ("beta_grid_add", "vane_force_coeff", "vane_swirl_divfree")
        for name in gap_fields:
            arr = getattr(self, name)
            if arr.shape == (0, 0):
                object.__setattr__(self, name, np.zeros((n_z, n_gap), dtype=np.float64))
            else:
                if arr.shape != (n_z, n_gap):
                    raise ValueError(
                        f"Field '{name}' must have shape ({n_z}, {n_gap}), got {arr.shape}."
                    )
                object.__setattr__(self, name, np.ascontiguousarray(arr, dtype=np.float64))

        gap_1d_fields: tuple[tuple[str, float], ...] = (
            ("gap_k_mult", 1.0),
            ("gap_beta_mult", 1.0),
        )
        for name, fill_val in gap_1d_fields:
            arr = getattr(self, name)
            if arr.size == 0 and arr.shape == (0,):
                filled_1d = (
                    np.ones(n_gap, dtype=np.float64)
                    if fill_val == 1.0
                    else np.zeros(n_gap, dtype=np.float64)
                )
                object.__setattr__(self, name, filled_1d)
            else:
                if arr.shape != (n_gap,):
                    raise ValueError(
                        f"Field '{name}' must have shape ({n_gap},), got {arr.shape}."
                    )
                object.__setattr__(self, name, np.ascontiguousarray(arr, dtype=np.float64))

        ch_1d_f64_fields = ("inlet_k_loss", "outlet_k_loss")
        for name in ch_1d_f64_fields:
            arr = getattr(self, name)
            if arr.size == 0 and arr.shape == (0,):
                object.__setattr__(self, name, np.zeros(n_ch, dtype=np.float64))
            else:
                if arr.shape != (n_ch,):
                    raise ValueError(
                        f"Field '{name}' must have shape ({n_ch},), got {arr.shape}."
                    )
                object.__setattr__(self, name, np.ascontiguousarray(arr, dtype=np.float64))

        ch_1d_i8_fields = ("inlet_blocked", "outlet_blocked")
        for name in ch_1d_i8_fields:
            arr = getattr(self, name)
            if arr.size == 0 and arr.shape == (0,):
                object.__setattr__(self, name, np.zeros(n_ch, dtype=np.int8))
            else:
                if arr.shape != (n_ch,):
                    raise ValueError(
                        f"Field '{name}' must have shape ({n_ch},), got {arr.shape}."
                    )
                object.__setattr__(
                    self, name, np.ascontiguousarray(arr != 0, dtype=np.int8)
                )

        if self.grid_chun_oh_params.shape == (0, 0, N_CHUN_OH_PARAMS):
            object.__setattr__(
                self,
                "grid_chun_oh_params",
                np.empty((0, 0, N_CHUN_OH_PARAMS), dtype=np.float64),
            )
        else:
            if self.grid_chun_oh_params.shape != (n_z, n_ch, N_CHUN_OH_PARAMS):
                raise ValueError(
                    f"Field 'grid_chun_oh_params' must have shape ({n_z}, {n_ch}, {N_CHUN_OH_PARAMS}) "
                    f"or (0, 0, {N_CHUN_OH_PARAMS}), got {self.grid_chun_oh_params.shape}."
                )
            object.__setattr__(
                self,
                "grid_chun_oh_params",
                np.ascontiguousarray(self.grid_chun_oh_params, dtype=np.float64),
            )

        if self.grid_dynamic_models:
            norm_dyn: list[tuple[str, NDArray[np.float64]]] = []
            for m_name, m_arr in self.grid_dynamic_models:
                arr_d = np.ascontiguousarray(m_arr, dtype=np.float64)
                if arr_d.shape != (n_z, n_ch, N_CHUN_OH_PARAMS):
                    raise ValueError(
                        f"Dynamic spacer-grid model '{m_name}' must have shape "
                        f"({n_z}, {n_ch}, {N_CHUN_OH_PARAMS}), got {arr_d.shape}."
                    )
                norm_dyn.append((str(m_name).strip().lower(), arr_d))
            object.__setattr__(self, "grid_dynamic_models", tuple(norm_dyn))

        if self.coarse_group.size == 0 and self.coarse_group.shape == (0,):
            object.__setattr__(self, "coarse_group", np.empty(0, dtype=np.int32))
        else:
            if self.coarse_group.shape != (n_ch,):
                raise ValueError(
                    f"Field 'coarse_group' must have shape ({n_ch},), got {self.coarse_group.shape}."
                )
            object.__setattr__(
                self, "coarse_group", np.ascontiguousarray(self.coarse_group, dtype=np.int32)
            )

        # Validation of optional 2D axial deformation fields (v0.5.0)
        ch_2d_pos = ("area_z", "wetted_perim_z", "dh_z")
        ch_2d_nonneg = ("heated_perim_z",)
        for name in (*ch_2d_pos, *ch_2d_nonneg):
            arr = getattr(self, name)
            if arr.shape == (0, 0):
                object.__setattr__(self, name, np.empty((0, 0), dtype=np.float64))
            else:
                if arr.shape != (n_z, n_ch):
                    raise ValueError(
                        f"Field '{name}' must have shape ({n_z}, {n_ch}) or (0, 0), got {arr.shape}."
                    )
                arr_c = np.ascontiguousarray(arr, dtype=np.float64)
                if not np.all(np.isfinite(arr_c)):
                    raise ValueError(f"Field '{name}' contains non-finite values (NaN/Inf).")
                if name in ch_2d_pos and np.any(arr_c <= 0.0):
                    raise ValueError(f"Field '{name}' must be strictly positive (> 0).")
                if name in ch_2d_nonneg and np.any(arr_c < 0.0):
                    raise ValueError(f"Field '{name}' must be non-negative (>= 0).")
                object.__setattr__(self, name, arr_c)

        if self.gap_width_z.shape == (0, 0):
            object.__setattr__(self, "gap_width_z", np.empty((0, 0), dtype=np.float64))
        else:
            if self.gap_width_z.shape != (n_z, n_gap):
                raise ValueError(
                    f"Field 'gap_width_z' must have shape ({n_z}, {n_gap}) or (0, 0), "
                    f"got {self.gap_width_z.shape}."
                )
            gw_c = np.ascontiguousarray(self.gap_width_z, dtype=np.float64)
            if not np.all(np.isfinite(gw_c)) or np.any(gw_c <= 0.0):
                raise ValueError("Field 'gap_width_z' must be finite and strictly positive (> 0).")
            object.__setattr__(self, "gap_width_z", gw_c)

    @property
    def has_axial_deformation(self) -> bool:
        """Indicate whether 2D axially deformed geometry is active."""
        return (
            self.area_z.shape == (self.n_z, self.n_ch)
            or self.wetted_perim_z.shape == (self.n_z, self.n_ch)
            or self.heated_perim_z.shape == (self.n_z, self.n_ch)
            or self.dh_z.shape == (self.n_z, self.n_ch)
            or self.gap_width_z.shape == (self.n_z, self.n_gap)
        )

    def has_spacer_grid_at_cell(self, n: int, channels: object = slice(None)) -> bool:
        """Return True if axial cell ``n`` carries any static or Re-dependent spacer grid loss."""
        if float(np.max(self.k_grid[n, channels])) > 0.0:  # type: ignore[index]
            return True
        if float(np.max(self.grid_rehme_eps2[n, channels])) > 0.0:  # type: ignore[index]
            return True
        if (
            self.grid_chun_oh_params.shape[0] > 0
            and float(np.max(self.grid_chun_oh_params[n, channels, 0])) > 0.0  # type: ignore[index]
        ):
            return True
        for _, params in self.grid_dynamic_models:
            if float(np.max(params[n, channels, 0])) > 0.0:  # type: ignore[index]
                return True
        return False

    def effective_area_2d(self) -> NDArray[np.float64]:
        """Return C-contiguous 2D flow area `(n_z, n_ch)` in SI [m²]."""
        if self.area_z.shape == (self.n_z, self.n_ch):
            return np.ascontiguousarray(self.area_z, dtype=np.float64)
        return np.ascontiguousarray(
            np.broadcast_to(self.area[None, :], (self.n_z, self.n_ch)), dtype=np.float64
        )

    def effective_wetted_perim_2d(self) -> NDArray[np.float64]:
        """Return C-contiguous 2D wetted perimeter `(n_z, n_ch)` in SI [m]."""
        if self.wetted_perim_z.shape == (self.n_z, self.n_ch):
            return np.ascontiguousarray(self.wetted_perim_z, dtype=np.float64)
        return np.ascontiguousarray(
            np.broadcast_to(self.wetted_perim[None, :], (self.n_z, self.n_ch)), dtype=np.float64
        )

    def effective_heated_perim_2d(self) -> NDArray[np.float64]:
        """Return C-contiguous 2D heated perimeter `(n_z, n_ch)` in SI [m]."""
        if self.heated_perim_z.shape == (self.n_z, self.n_ch):
            return np.ascontiguousarray(self.heated_perim_z, dtype=np.float64)
        return np.ascontiguousarray(
            np.broadcast_to(self.heated_perim[None, :], (self.n_z, self.n_ch)), dtype=np.float64
        )

    def effective_dh_2d(self) -> NDArray[np.float64]:
        """Return C-contiguous 2D hydraulic diameter `(n_z, n_ch)` in SI [m]."""
        if self.dh_z.shape == (self.n_z, self.n_ch):
            return np.ascontiguousarray(self.dh_z, dtype=np.float64)
        return np.ascontiguousarray(
            np.broadcast_to(self.dh[None, :], (self.n_z, self.n_ch)), dtype=np.float64
        )

    def effective_gap_width_2d(self) -> NDArray[np.float64]:
        """Return C-contiguous 2D gap width `(n_z, n_gap)` in SI [m]."""
        if self.gap_width_z.shape == (self.n_z, self.n_gap):
            return np.ascontiguousarray(self.gap_width_z, dtype=np.float64)
        return np.ascontiguousarray(
            np.broadcast_to(self.gap_width[None, :], (self.n_z, self.n_gap)), dtype=np.float64
        )

    def with_axial_deformation(
        self,
        area_z: NDArray[np.float64],
        wetted_perim_z: NDArray[np.float64] | None = None,
        heated_perim_z: NDArray[np.float64] | None = None,
        dh_z: NDArray[np.float64] | None = None,
        gap_width_z: NDArray[np.float64] | None = None,
    ) -> SubchannelGeometry:
        """Return a new `SubchannelGeometry` with validated 2D axial fields (SI)."""
        a2 = np.ascontiguousarray(area_z, dtype=np.float64)
        pw2 = (
            np.ascontiguousarray(wetted_perim_z, dtype=np.float64)
            if wetted_perim_z is not None
            else self.effective_wetted_perim_2d().copy()
        )
        ph2 = (
            np.ascontiguousarray(heated_perim_z, dtype=np.float64)
            if heated_perim_z is not None
            else self.effective_heated_perim_2d().copy()
        )
        if dh_z is not None:
            dh2 = np.ascontiguousarray(dh_z, dtype=np.float64)
        else:
            if pw2.shape != (self.n_z, self.n_ch) or np.any(pw2 <= 0.0):
                raise ValueError(
                    "wetted_perim_z must have shape (n_z, n_ch) and be > 0 to compute dh_z."
                )
            dh2 = np.ascontiguousarray(4.0 * a2 / pw2, dtype=np.float64)
        gw2 = (
            np.ascontiguousarray(gap_width_z, dtype=np.float64)
            if gap_width_z is not None
            else self.effective_gap_width_2d().copy()
        )
        return replace(
            self,
            area_z=a2,
            wetted_perim_z=pw2,
            heated_perim_z=ph2,
            dh_z=dh2,
            gap_width_z=gw2,
        )

    @property
    def n_z(self) -> int:
        return int(self.dz.shape[0])

    @property
    def n_ch(self) -> int:
        return int(self.area.shape[0])

    @property
    def n_gap(self) -> int:
        return int(self.gap_from.shape[0])


def build_channel_gap_csr(
    n_ch: int,
    gap_from: NDArray[np.int32],
    gap_to: NDArray[np.int32],
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int8]]:
    """Build the subchannel <-> gap CSR incidence structure from the gap list."""
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n_ch)]
    for g in range(gap_from.shape[0]):
        i, j = int(gap_from[g]), int(gap_to[g])
        if i >= j:
            raise ValueError(
                f"Convention violated at gap {g}: expected from < to, got ({i}, {j})."
            )
        adj[i].append((g, 1))
        adj[j].append((g, -1))

    ptr = np.zeros(n_ch + 1, dtype=np.int32)
    indices = np.empty(2 * gap_from.shape[0], dtype=np.int32)
    signs = np.empty(2 * gap_from.shape[0], dtype=np.int8)

    cursor = 0
    for i in range(n_ch):
        ptr[i] = cursor
        for g, s in adj[i]:
            indices[cursor] = g
            signs[cursor] = s
            cursor += 1
    ptr[n_ch] = cursor
    return ptr, indices, signs
