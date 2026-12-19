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
    """Representação SoA da geometria axial e conectividade lateral de um feixe PWR."""

    # Malha axial: z_nodes tem tamanho (n_z + 1), dz tem tamanho (n_z,)
    z_nodes: NDArray[np.float64]
    dz: NDArray[np.float64]

    # Propriedades geométricas dos subcanais: tamanho (n_ch,)
    area: NDArray[np.float64]            # Área de escoamento A_i [m^2]
    wetted_perim: NDArray[np.float64]    # Perímetro molhado P_w,i [m]
    heated_perim: NDArray[np.float64]    # Perímetro aquecido P_h,i [m]
    dh: NDArray[np.float64]              # Diâmetro hidráulico D_h,i [m]

    # Conectividade dos gaps: tamanho (n_gap,)
    gap_from: NDArray[np.int32]          # Índice i (< j)
    gap_to: NDArray[np.int32]            # Índice j (> i)
    gap_width: NDArray[np.float64]       # Largura do gap s_g [m]
    gap_length: NDArray[np.float64]      # Distância centroide-centroide l_g [m]

    # Índice CSR para percorrer rapidamente os gaps incidentes em cada subcanal i
    ch_gap_ptr: NDArray[np.int32]        # Tamanho (n_ch + 1,)
    ch_gap_indices: NDArray[np.int32]    # Tamanho (2 * n_gap,)
    ch_gap_sign: NDArray[np.int8]        # +1 se i == from[g], -1 se i == to[g]

    # Perda localizada direta/detalhada de grades espaçadoras: shape (n_z, n_ch)
    k_grid: NDArray[np.float64]

    # Campos SoA pré-compilados de grades espaçadoras (Onda 1)
    # Bloqueio quadrático eps^2 para perda dinâmica de Rehme C_v(Re) * eps^2: (n_z, n_ch)
    grid_rehme_eps2: NDArray[np.float64] = field(default_factory=_empty_2d)
    # Parâmetros SoA do modelo mecanístico Anexo A (Chun & Oh / In / Santos 2012):
    # shape (0, 0, 10) quando inativo ou (n_z, n_ch, 10) quando ativo
    grid_chun_oh_params: NDArray[np.float64] = field(default_factory=_empty_3d_chun_oh)
    # Acréscimo de mistura turbulenta Delta_beta(z, g) com decaimento axial: (n_z, n_gap)
    beta_grid_add: NDArray[np.float64] = field(default_factory=_empty_2d)
    # Coeficiente direcionado de aleta C_vane(z, g) para momento lateral SIMPLE: (n_z, n_gap)
    vane_force_coeff: NDArray[np.float64] = field(default_factory=_empty_2d)
    # Projeção de divergência nula de C_vane(z, g) para modo térmico didático: (n_z, n_gap)
    vane_swirl_divfree: NDArray[np.float64] = field(default_factory=_empty_2d)
    # Multiplicador convectivo de HTC (Yao-Hochreiter-Leech) Nu/Nu_0: (n_z, n_ch)
    htc_grid_mult: NDArray[np.float64] = field(default_factory=_empty_2d)
    # TDC efetivo da grade a montante para fator de espaçador W-3 de Tong (F_s): (n_z, n_ch)
    grid_tdc_eff: NDArray[np.float64] = field(default_factory=_empty_2d)
    # Override explícito do multiplicador CHF de grade (<= 0 indica usar F_s de Tong): (n_z, n_ch)
    f_chf_grid_override: NDArray[np.float64] = field(default_factory=_empty_2d)

    # Campos SoA multi-escala, bocais inferior/superior, bloqueios e agregação (Onda 3)
    # Multiplicador de perda lateral K_G por gap (1.0 no pino-a-pino; >= 1.0 em gaps coarse): (n_gap,)
    gap_k_mult: NDArray[np.float64] = field(default_factory=_empty_1d_f64)
    # Multiplicador de mistura turbulenta beta por gap (1.0 no pino-a-pino; P_pin/l_g em coarse): (n_gap,)
    gap_beta_mult: NDArray[np.float64] = field(default_factory=_empty_1d_f64)
    # Perda localizada de entrada (bocal inferior + orificing + bloqueio parcial): (n_ch,)
    inlet_k_loss: NDArray[np.float64] = field(default_factory=_empty_1d_f64)
    # Perda localizada de saída (bocal superior + aranha RCCA + bloqueio parcial): (n_ch,)
    outlet_k_loss: NDArray[np.float64] = field(default_factory=_empty_1d_f64)
    # Máscara de bloqueio total na entrada (0=aberto, 1=bloqueado totalmente): (n_ch,)
    inlet_blocked: NDArray[np.int8] = field(default_factory=_empty_1d_i8)
    # Máscara de bloqueio total na saída (0=aberto, 1=bloqueado totalmente): (n_ch,)
    outlet_blocked: NDArray[np.int8] = field(default_factory=_empty_1d_i8)
    # Índice de grupo grosso por subcanal para pré-condicionador de 2 níveis (vazio = agregação automática): (n_ch,)
    coarse_group: NDArray[np.int32] = field(default_factory=_empty_1d_i32)

    # Campos opcionais de deformação geométrica axial 2D (Onda 5, v0.5.0)
    # shape (0, 0) quando inativo ou (n_z, n_ch) / (n_z, n_gap) quando ativo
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
                        f"Campo '{name}' deve ter shape ({n_z}, {n_ch}), recebido {arr.shape}."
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
                        f"Campo '{name}' deve ter shape ({n_z}, {n_gap}), recebido {arr.shape}."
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
                        f"Campo '{name}' deve ter shape ({n_gap},), recebido {arr.shape}."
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
                        f"Campo '{name}' deve ter shape ({n_ch},), recebido {arr.shape}."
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
                        f"Campo '{name}' deve ter shape ({n_ch},), recebido {arr.shape}."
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
                    f"Campo 'grid_chun_oh_params' deve ter shape ({n_z}, {n_ch}, {N_CHUN_OH_PARAMS}) "
                    f"ou (0, 0, {N_CHUN_OH_PARAMS}), recebido {self.grid_chun_oh_params.shape}."
                )
            object.__setattr__(
                self,
                "grid_chun_oh_params",
                np.ascontiguousarray(self.grid_chun_oh_params, dtype=np.float64),
            )

        if self.coarse_group.size == 0 and self.coarse_group.shape == (0,):
            object.__setattr__(self, "coarse_group", np.empty(0, dtype=np.int32))
        else:
            if self.coarse_group.shape != (n_ch,):
                raise ValueError(
                    f"Campo 'coarse_group' deve ter shape ({n_ch},), recebido {self.coarse_group.shape}."
                )
            object.__setattr__(
                self, "coarse_group", np.ascontiguousarray(self.coarse_group, dtype=np.int32)
            )

        # Validação dos campos opcionais de deformação axial 2D (v0.5.0)
        ch_2d_pos = ("area_z", "wetted_perim_z", "dh_z")
        ch_2d_nonneg = ("heated_perim_z",)
        for name in (*ch_2d_pos, *ch_2d_nonneg):
            arr = getattr(self, name)
            if arr.shape == (0, 0):
                object.__setattr__(self, name, np.empty((0, 0), dtype=np.float64))
            else:
                if arr.shape != (n_z, n_ch):
                    raise ValueError(
                        f"Campo '{name}' deve ter shape ({n_z}, {n_ch}) ou (0, 0), recebido {arr.shape}."
                    )
                arr_c = np.ascontiguousarray(arr, dtype=np.float64)
                if not np.all(np.isfinite(arr_c)):
                    raise ValueError(f"Campo '{name}' contém valores não finitos (NaN/Inf).")
                if name in ch_2d_pos and np.any(arr_c <= 0.0):
                    raise ValueError(f"Campo '{name}' deve ser estritamente positivo (> 0).")
                if name in ch_2d_nonneg and np.any(arr_c < 0.0):
                    raise ValueError(f"Campo '{name}' deve ser não negativo (>= 0).")
                object.__setattr__(self, name, arr_c)

        if self.gap_width_z.shape == (0, 0):
            object.__setattr__(self, "gap_width_z", np.empty((0, 0), dtype=np.float64))
        else:
            if self.gap_width_z.shape != (n_z, n_gap):
                raise ValueError(
                    f"Campo 'gap_width_z' deve ter shape ({n_z}, {n_gap}) ou (0, 0), "
                    f"recebido {self.gap_width_z.shape}."
                )
            gw_c = np.ascontiguousarray(self.gap_width_z, dtype=np.float64)
            if not np.all(np.isfinite(gw_c)) or np.any(gw_c <= 0.0):
                raise ValueError("Campo 'gap_width_z' deve ser finito e estritamente positivo (> 0).")
            object.__setattr__(self, "gap_width_z", gw_c)

    @property
    def has_axial_deformation(self) -> bool:
        """Indica se há geometria axialmente deformada 2D ativa."""
        return (
            self.area_z.shape == (self.n_z, self.n_ch)
            or self.wetted_perim_z.shape == (self.n_z, self.n_ch)
            or self.heated_perim_z.shape == (self.n_z, self.n_ch)
            or self.dh_z.shape == (self.n_z, self.n_ch)
            or self.gap_width_z.shape == (self.n_z, self.n_gap)
        )

    def effective_area_2d(self) -> NDArray[np.float64]:
        """Retorna área de escoamento 2D `(n_z, n_ch)` C-contígua em SI [m²]."""
        if self.area_z.shape == (self.n_z, self.n_ch):
            return np.ascontiguousarray(self.area_z, dtype=np.float64)
        return np.ascontiguousarray(
            np.broadcast_to(self.area[None, :], (self.n_z, self.n_ch)), dtype=np.float64
        )

    def effective_wetted_perim_2d(self) -> NDArray[np.float64]:
        """Retorna perímetro molhado 2D `(n_z, n_ch)` C-contíguo em SI [m]."""
        if self.wetted_perim_z.shape == (self.n_z, self.n_ch):
            return np.ascontiguousarray(self.wetted_perim_z, dtype=np.float64)
        return np.ascontiguousarray(
            np.broadcast_to(self.wetted_perim[None, :], (self.n_z, self.n_ch)), dtype=np.float64
        )

    def effective_heated_perim_2d(self) -> NDArray[np.float64]:
        """Retorna perímetro aquecido 2D `(n_z, n_ch)` C-contíguo em SI [m]."""
        if self.heated_perim_z.shape == (self.n_z, self.n_ch):
            return np.ascontiguousarray(self.heated_perim_z, dtype=np.float64)
        return np.ascontiguousarray(
            np.broadcast_to(self.heated_perim[None, :], (self.n_z, self.n_ch)), dtype=np.float64
        )

    def effective_dh_2d(self) -> NDArray[np.float64]:
        """Retorna diâmetro hidráulico 2D `(n_z, n_ch)` C-contíguo em SI [m]."""
        if self.dh_z.shape == (self.n_z, self.n_ch):
            return np.ascontiguousarray(self.dh_z, dtype=np.float64)
        return np.ascontiguousarray(
            np.broadcast_to(self.dh[None, :], (self.n_z, self.n_ch)), dtype=np.float64
        )

    def effective_gap_width_2d(self) -> NDArray[np.float64]:
        """Retorna largura de gap 2D `(n_z, n_gap)` C-contígua em SI [m]."""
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
        """Retorna nova `SubchannelGeometry` com campos axiais 2D validados (SI)."""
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
                    "wetted_perim_z deve ter shape (n_z, n_ch) e ser > 0 para calcular dh_z."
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
    """Constrói a estrutura CSR de incidência subcanal <-> gap a partir da lista de gaps."""
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n_ch)]
    for g in range(gap_from.shape[0]):
        i, j = int(gap_from[g]), int(gap_to[g])
        if i >= j:
            raise ValueError(
                f"Convenção violada no gap {g}: esperado from < to, recebido ({i}, {j})."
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
