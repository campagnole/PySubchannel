from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

from pysubchannel.closures.nozzles import blockage_loss_coefficient
from pysubchannel.closures.spacer_grids import (
    in_detailed_grid_k,
    secondary_flow_decay_factor,
    yhl_htc_multiplier,
)
from pysubchannel.core.database import SpacerGridDatabase
from pysubchannel.core.geometry import N_CHUN_OH_PARAMS, SubchannelGeometry

VALID_LOSS_MODELS = frozenset({"direct", "rehme", "detailed_geometric", "chun_oh_in"})
VALID_VANE_PATTERNS = frozenset({"none", "checkerboard_swirl", "uniform_x", "uniform_y", "custom"})
VALID_DECAY_SUPERPOSITIONS = frozenset({"max", "nearest", "sum"})
VALID_MIXING_DECAY_MODELS = frozenset({"exponential", "yang_chung_1996"})
VALID_CHUN_OH_FORM_MODES = frozenset({"component_sum", "in_reynolds"})


@dataclass(frozen=True)
class SpacerGridSpec:
    """Especificação de alto nível de uma grade espaçadora PWR (Anel 2 — pré-processamento).

    Suporta três modelos de perda de carga (`direct`, `rehme`, `detailed_geometric`),
    intensificação de mistura turbulenta com decaimento axial, padrão de aletas misturadoras
    direcionadas (split-vane), intensificação de HTC (Yao-Hochreiter-Leech) e fator de
    espaçador no CHF W-3 (Tong).
    """

    z_center: float
    strap_height: float = 0.040
    grid_type: str = "mv"  # "simple", "support", "nmv", "mv", "ifm"

    # Perda de carga localizada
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
    # Parâmetros geométricos detalhados para modelo mecanístico Anexo A (Santos, 2012)
    strap_thickness: float | None = None  # Espessura real da tira t_s [m]
    strap_shape: str = "straight"         # "straight" | "rounded" (Tabela A.1)
    spring_shape: str = "horizontal"      # "horizontal" | "vertical" (Tabela A.1)
    dimple_shape: str = "horizontal"      # "horizontal" | "oval" (Tabela A.1)
    eps_dimple: float = 0.0
    eps_weld_up: float = 0.0
    eps_weld_down: float = 0.0
    wetted_area_ratio: float | None = None  # Override opcional de A_f / A_0
    vane_blade_area: float | None = None    # Área real de uma aleta [m^2]
    vanes_per_subchannel: float = 0.0       # Número médio de aletas por subcanal
    vane_drag_type: str = "as_chun_oh_1998"  # "as_chun_oh_1998" | "as_in_2002_22deg" | "none"
    cd_vane_override: float | None = None
    chun_oh_form_mode: str = "component_sum"  # "component_sum" (Eq. A.2) | "in_reynolds" (Eq. A.3)
    # Fatores multiplicativos opcionais por tipo de subcanal: (("interior", 1.0), ...)
    channel_type_factors: tuple[tuple[str, float], ...] = ()
    # Vetor explícito por subcanal (sobrepõe k_loss ou blockage_ratio se informado)
    per_channel_values: tuple[float, ...] | None = None

    # Aletas misturadoras & mistura turbulenta pós-grade
    vane_pattern: str = "none"  # "none", "checkerboard_swirl", "uniform_x", "uniform_y", "custom"
    vane_pattern_custom: tuple[float, ...] | None = None
    vane_angle_deg: float = 0.0
    delta_beta_mv: float = 0.0
    mixing_decay_model: str = "exponential"  # "exponential" | "yang_chung_1996"
    decay_length_mix_dh: float = 12.0
    vane_force_strength: float = 0.0
    decay_length_vane_dh: float = 8.0
    vane_decay_near_weight: float = 0.0      # Peso de decaimento de campo próximo em [0, 1]
    decay_length_vane_near_dh: float = 2.0   # Comprimento de decaimento próximo [D_h]

    # Fator de espaçador no CHF (Westinghouse W-3 / Tong)
    tdc: float = 0.0
    f_chf_override: float = 0.0

    # Rastreabilidade e banco modular YAML
    template: str | None = None
    grids_db_path: str | None = None

    def __post_init__(self) -> None:
        if self.strap_height <= 0.0 or not math.isfinite(self.strap_height):
            raise ValueError(f"strap_height deve ser > 0, recebido {self.strap_height}.")
        if not math.isfinite(self.z_center):
            raise ValueError(f"z_center deve ser finito, recebido {self.z_center}.")
        lm = self.loss_model.strip().lower()
        if lm not in VALID_LOSS_MODELS:
            raise ValueError(
                f"loss_model inválido: '{self.loss_model}'. "
                f"Use um de {sorted(VALID_LOSS_MODELS)}."
            )
        vp = self.vane_pattern.strip().lower()
        if vp not in VALID_VANE_PATTERNS:
            raise ValueError(
                f"vane_pattern inválido: '{self.vane_pattern}'. "
                f"Use um de {sorted(VALID_VANE_PATTERNS)}."
            )
        if vp == "custom" and self.vane_pattern_custom is None:
            raise ValueError("vane_pattern='custom' requer `vane_pattern_custom` preenchido.")
        if self.blockage_ratio < 0.0 or self.blockage_ratio >= 0.9:
            raise ValueError(
                f"blockage_ratio deve estar em [0, 0.9), recebido {self.blockage_ratio}."
            )
        if self.k_loss < 0.0:
            raise ValueError(f"k_loss deve ser >= 0, recebido {self.k_loss}.")
        if self.vane_angle_deg < 0.0 or self.vane_angle_deg > 60.0:
            raise ValueError(
                f"vane_angle_deg deve estar em [0, 60] graus, recebido {self.vane_angle_deg}."
            )
        if self.decay_length_mix_dh <= 0.0 or self.decay_length_vane_dh <= 0.0:
            raise ValueError("Comprimentos de decaimento em D_h devem ser estritamente positivos.")
        if self.decay_length_vane_near_dh <= 0.0:
            raise ValueError("decay_length_vane_near_dh deve ser > 0.")
        if not (0.0 <= self.vane_decay_near_weight <= 1.0):
            raise ValueError(
                f"vane_decay_near_weight deve estar em [0, 1], recebido {self.vane_decay_near_weight}."
            )
        if self.mixing_decay_model.strip().lower() not in VALID_MIXING_DECAY_MODELS:
            raise ValueError(
                f"mixing_decay_model inválido: '{self.mixing_decay_model}'. "
                f"Use um de {sorted(VALID_MIXING_DECAY_MODELS)}."
            )
        if self.chun_oh_form_mode.strip().lower() not in VALID_CHUN_OH_FORM_MODES:
            raise ValueError(
                f"chun_oh_form_mode inválido: '{self.chun_oh_form_mode}'. "
                f"Use um de {sorted(VALID_CHUN_OH_FORM_MODES)}."
            )
        if self.strap_thickness is not None and (
            self.strap_thickness <= 0.0 or not math.isfinite(self.strap_thickness)
        ):
            raise ValueError(f"strap_thickness deve ser > 0, recebido {self.strap_thickness}.")
        if self.wetted_area_ratio is not None and (
            self.wetted_area_ratio < 0.0 or not math.isfinite(self.wetted_area_ratio)
        ):
            raise ValueError(f"wetted_area_ratio deve ser >= 0, recebido {self.wetted_area_ratio}.")
        if self.vane_blade_area is not None and (
            self.vane_blade_area < 0.0 or not math.isfinite(self.vane_blade_area)
        ):
            raise ValueError(f"vane_blade_area deve ser >= 0, recebido {self.vane_blade_area}.")
        if self.eps_dimple < 0.0 or self.eps_weld_up < 0.0 or self.eps_weld_down < 0.0:
            raise ValueError("eps_dimple, eps_weld_up e eps_weld_down devem ser >= 0.")
        if self.tdc < 0.0 or self.f_chf_override < 0.0:
            raise ValueError("tdc e f_chf_override devem ser >= 0.")

    @classmethod
    def from_template(
        cls,
        template_name: str,
        z_center: float,
        *,
        grids_db_path: str | None = None,
        **overrides: object,
    ) -> SpacerGridSpec:
        """Constrói `SpacerGridSpec` a partir de um template do banco modular `spacer_grids.yaml`."""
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
        """Constrói uma grade especificando a elevação da face inferior `z_bottom` [m]."""
        return cls(
            z_center=float(z_bottom) + 0.5 * float(strap_height),
            strap_height=float(strap_height),
            **kwargs,  # type: ignore[arg-type]
        )

    @property
    def effective_blockage(self) -> float:
        """Razão de bloqueio total efetiva usada em Rehme/YHL."""
        lm = self.loss_model.lower()
        if lm == "detailed_geometric":
            return min(0.85, max(0.0, self.eps_strap + self.eps_spring + self.effective_vane_eps))
        if lm == "chun_oh_in":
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
        """Bloqueio projetado das aletas misturadoras."""
        if self.vane_angle_deg <= 0.0 and self.vane_pattern.lower() == "none":
            return 0.0
        return max(self.eps_vane, 0.0)

    @property
    def effective_vane_force_0(self) -> float:
        """Razão adimensional de deflexão lateral alvo C_vane,0 = v_vane / u_ax na saída da grade."""
        if self.vane_pattern.lower() == "none":
            return 0.0
        if self.vane_force_strength > 0.0:
            return self.vane_force_strength
        if self.vane_angle_deg <= 0.0:
            return 0.0
        theta = math.radians(self.vane_angle_deg)
        return 2.0 * max(self.eps_vane, 0.06) * math.sin(theta) * math.cos(theta)


@dataclass(frozen=True)
class GridPlacement:
    """Posicionamento axial resolvido de uma grade na malha não-uniforme."""

    grid_index: int
    cell_index: int
    z_bottom: float
    z_top: float


@dataclass(frozen=True)
class GridCellSpan:
    """Posicionamento axial resolvido de uma grade/bloqueio em 1 ou mais células contíguas."""

    item_index: int
    cell_start: int
    cell_end: int  # inclusivo
    z_bottom: float
    z_top: float


@dataclass(frozen=True)
class LocalAxialBlockageSpec:
    """Bloqueio axial localizado em um tipo de elemento combustível (detrito, ballooning, deformação).

    Modela obstrução parcial de área de escoamento (`blockage_ratio` em `(0, 0.95)`) em um trecho
    axial `[z_center - length/2, z_center + length/2]`, aplicada a todo o elemento (`subchannels=()`)
    ou a subcanais locais específicos `((iy, ix), ...)`.
    """

    z_center: float
    length: float = 0.040
    blockage_ratio: float = 0.30
    k_loss_override: float | None = None
    subchannels: tuple[tuple[int, int], ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if not math.isfinite(self.z_center) or self.z_center < 0.0:
            raise ValueError(f"LocalAxialBlockageSpec.z_center deve ser >= 0, recebido {self.z_center}.")
        if not math.isfinite(self.length) or self.length <= 0.0:
            raise ValueError(f"LocalAxialBlockageSpec.length deve ser > 0, recebido {self.length}.")
        if not math.isfinite(self.blockage_ratio) or not (0.0 < self.blockage_ratio < 0.95):
            raise ValueError(
                "LocalAxialBlockageSpec.blockage_ratio deve estar em (0, 0.95), "
                f"recebido {self.blockage_ratio}."
            )
        if self.k_loss_override is not None and (
            not math.isfinite(self.k_loss_override) or self.k_loss_override < 0.0
        ):
            raise ValueError(
                "LocalAxialBlockageSpec.k_loss_override deve ser finito e >= 0, "
                f"recebido {self.k_loss_override}."
            )
        for coord in self.subchannels:
            if len(coord) != 2 or coord[0] < 0 or coord[1] < 0:
                raise ValueError(
                    f"Coordenada de subcanal inválida em LocalAxialBlockageSpec: {coord!r}."
                )

    @property
    def effective_k_loss(self) -> float:
        """Coeficiente de perda localizada K (Idelchik/Borda-Carnot ou override explícito)."""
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
    """Constrói malha axial `z_nodes` alinhada às faces inferior e superior de cada grade.

    Sem grades (`spacer_grids` vazio), retorna malha uniforme com exatamente `n_z` volumes.
    Com grades, cada grade ocupa exatamente 1 volume axial `[z_bottom, z_top]`, e cada vão
    livre é subdividido proporcionalmente a `dz_target = height / n_z`.
    """
    if height <= 0.0 or not math.isfinite(height):
        raise ValueError(f"height deve ser positivo e finito, recebido {height}.")
    if n_z < 1:
        raise ValueError(f"n_z deve ser >= 1, recebido {n_z}.")

    if not spacer_grids:
        return np.linspace(0.0, height, n_z + 1, dtype=np.float64), ()

    intervals: list[tuple[int, float, float]] = []
    for orig_idx, grid in enumerate(spacer_grids):
        if grid.z_center < 0.0 or grid.z_center > height:
            raise ValueError(
                f"Grade #{orig_idx} com z_center={grid.z_center:.4f} m fora da altura ativa "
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
                f"Grade #{orig_idx} produziu intervalo axial degenerado [{z_bot}, {z_top}]."
            )
        intervals.append((orig_idx, z_bot, z_top))

    intervals.sort(key=lambda item: (item[1], item[2]))

    # Valida ausência de sobreposição entre grades consecutivas
    cleaned: list[tuple[int, float, float]] = []
    for k, (orig_idx, z_bot, z_top) in enumerate(intervals):
        if k > 0:
            prev_orig, _, prev_top = cleaned[-1]
            if z_bot < prev_top - 1.0e-9:
                raise ValueError(
                    f"Sobreposição axial detectada entre grades #{prev_orig} "
                    f"(z_top={prev_top:.4f} m) e #{orig_idx} (z_bottom={z_bot:.4f} m)."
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
    """Gera o vetor de sinais/pesos de orientação de aletas por gap `(n_gap,)`."""
    n_gap = geom.n_gap
    key = pattern.strip().lower()
    if key == "none" or n_gap == 0:
        return np.zeros(n_gap, dtype=np.float64)

    if key == "custom":
        if custom is None:
            raise ValueError("pattern='custom' requer vetor `custom` de tamanho n_gap.")
        arr = np.asarray(custom, dtype=np.float64).ravel()
        if arr.shape != (n_gap,):
            raise ValueError(
                f"vane_pattern_custom deve ter tamanho {n_gap}, recebido {arr.shape[0]}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("vane_pattern_custom contém valores não finitos.")
        return np.ascontiguousarray(arr, dtype=np.float64)

    side = _infer_square_side(geom.n_ch, n_rods)
    if side is None:
        raise ValueError(
            f"Padrão canônico '{pattern}' requer feixe quadrado; use 'custom' para grafos gerais."
        )

    out = np.zeros(n_gap, dtype=np.float64)
    for g in range(n_gap):
        i = int(geom.gap_from[g])
        j = int(geom.gap_to[g])
        iy_i, ix_i = divmod(i, side)
        iy_j, ix_j = divmod(j, side)

        if iy_i == iy_j and ix_j == ix_i + 1:
            # Gap horizontal (ix -> ix + 1)
            if key == "uniform_x":
                out[g] = 1.0
            elif key == "checkerboard_swirl" and 0 < iy_i < side - 1:
                out[g] = 1.0 if ((ix_i + iy_i) % 2 == 0) else -1.0
        elif ix_i == ix_j and iy_j == iy_i + 1:
            # Gap vertical (iy -> iy + 1)
            if key == "uniform_y":
                out[g] = 1.0
            elif key == "checkerboard_swirl" and 0 < ix_i < side - 1:
                out[g] = -1.0 if ((ix_i + iy_i) % 2 == 0) else 1.0

    return out


def project_divergence_free_swirl(
    geom: SubchannelGeometry,
    vane_coeff: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Projeta `vane_coeff(n_z, n_gap) * gap_width` no subespaço de divergência nula `ker(B)`.

    Suporta grafos com múltiplos componentes desconexos (ex.: núcleo ativo + canal de bypass),
    fixando exatamente um nó de referência em cada componente conexo com aletas ativas.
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

    # Identifica componentes conexos (evita singularidade se houver canais isolados como bypass)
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
                f"per_channel_values deve ter tamanho {n_ch}, recebido {arr.shape[0]}."
            )
        return arr
    out = np.full(n_ch, base_scalar, dtype=np.float64)
    if factors_map:
        for i, lbl in enumerate(ch_labels):
            out[i] *= float(factors_map.get(lbl, 1.0))
    return out


def _mixing_decay_factor(grid: SpacerGridSpec, dz_down: float, dhg: float) -> float:
    """Fator adimensional de decaimento axial da mistura turbulenta pós-grade."""
    if dz_down <= 0.0:
        return 1.0
    if grid.mixing_decay_model.strip().lower() == "yang_chung_1996":
        yc = SpacerGridDatabase.load(grid.grids_db_path).yang_chung
        return math.exp(-yc.decay_rate * (dz_down / max(dhg, 1.0e-6)))
    return math.exp(-dz_down / (grid.decay_length_mix_dh * max(dhg, 1.0e-6)))


def _mixing_decay_factor_vec(
    grid: SpacerGridSpec,
    dz_down: float,
    dh_gap_safe: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Versão vetorizada do fator de decaimento da mistura turbulenta pós-grade."""
    if dz_down <= 0.0:
        return np.ones_like(dh_gap_safe)
    if grid.mixing_decay_model.strip().lower() == "yang_chung_1996":
        yc = SpacerGridDatabase.load(grid.grids_db_path).yang_chung
        return np.exp(-yc.decay_rate * (dz_down / dh_gap_safe))
    return np.exp(-dz_down / (grid.decay_length_mix_dh * dh_gap_safe))


def _vane_decay_factor_vec(
    grid: SpacerGridSpec,
    dz_down: float,
    dh_gap_safe: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Versão vetorizada do decaimento em 1 ou 2 escalas do escoamento secundário (Santos, 2012)."""
    if dz_down <= 0.0:
        return np.ones_like(dh_gap_safe)
    z_dh = dz_down / dh_gap_safe
    f_far = np.exp(-z_dh / grid.decay_length_vane_dh)
    w_near = grid.vane_decay_near_weight
    if w_near > 0.0:
        f_near = np.exp(-z_dh / grid.decay_length_vane_near_dh)
        return w_near * f_near + (1.0 - w_near) * f_far
    return f_far


def _compile_chun_oh_channel_params(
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
    """Compila parâmetros SoA do modelo mecanístico Anexo A (Santos, 2012) por subcanal.

    Retorna `(params_ch[n_ch, 10], eps_vec[n_ch], vane_eps_vec[n_ch])`.
    """
    n_ch = geom.n_ch
    db = SpacerGridDatabase.load(grid.grids_db_path)
    co = db.chun_oh

    cd_strap = db.drag_coeff("strap", grid.strap_shape)
    cd_spring = db.drag_coeff("spring", grid.spring_shape)
    cd_dimple = db.drag_coeff("dimple", grid.dimple_shape)
    cd_weld_up = db.drag_coeff("weld", "upstream")
    cd_weld_dn = db.drag_coeff("weld", "downstream")
    cd_vane = (
        float(grid.cd_vane_override)
        if grid.cd_vane_override is not None
        else db.drag_coeff("mixing_vane", grid.vane_drag_type)
    )
    form_mode_in_re = 1.0 if grid.chun_oh_form_mode.strip().lower() == "in_reynolds" else 0.0

    side = _infer_square_side(n_ch, n_rods) if pitch is not None else None
    w_dist_eff = (
        (0.5 * pitch if wall_distance is None else float(wall_distance))
        if pitch is not None
        else 0.0
    )
    bc_is_wall = boundary_condition.strip().lower() == "wall"
    t_ref_default = float(db.get_template("uniform_mv_default").fields.get("strap_thickness", 0.45e-3))

    params_ch = np.zeros((n_ch, N_CHUN_OH_PARAMS), dtype=np.float64)
    eps_vec = np.zeros(n_ch, dtype=np.float64)
    vane_eps_vec = np.zeros(n_ch, dtype=np.float64)
    has_vanes = not (grid.vane_pattern.strip().lower() == "none" and grid.vane_angle_deg <= 0.0)
    sin_theta = math.sin(math.radians(grid.vane_angle_deg)) if grid.vane_angle_deg > 0.0 else 0.0

    def _comp_term(cd: float, eps: float) -> float:
        return cd * eps / ((1.0 - eps) * (1.0 - eps)) if eps > 0.0 else 0.0

    for i in range(n_ch):
        if active_mask is not None and not active_mask[i]:
            continue
        sc = max(float(scale_vec[i]), 0.0)
        if sc <= 0.0:
            continue
        a0 = max(float(geom.area[i]), 1.0e-12)

        is_x_edge = False
        is_y_edge = False
        if grid.strap_thickness is not None and side is not None and pitch is not None:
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
        eps_tot = min(0.85, es + esp + ed + ewu + ewd)

        k_form_static = (
            _comp_term(cd_strap, es)
            + _comp_term(cd_spring, esp)
            + _comp_term(cd_dimple, ed)
            + _comp_term(cd_weld_up, ewu)
            + _comp_term(cd_weld_dn, ewd)
        )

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

        k_form_vane = cd_vane * ev

        eps_vec[i] = eps_tot
        vane_eps_vec[i] = ev
        params_ch[i, 0] = 1.0
        params_ch[i, 1] = grid.strap_height
        params_ch[i, 2] = eps_tot
        params_ch[i, 3] = k_form_static
        params_ch[i, 4] = form_mode_in_re
        params_ch[i, 5] = af_ratio
        params_ch[i, 6] = k_form_vane
        params_ch[i, 7] = co.re_l_crit
        params_ch[i, 8] = co.in_cd_a
        params_ch[i, 9] = co.in_cd_b

    return params_ch, eps_vec, vane_eps_vec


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
    """Compila `SpacerGridSpec` em arrays SoA contíguos dentro de uma nova `SubchannelGeometry`."""
    sup = decay_superposition.strip().lower()
    if sup not in VALID_DECAY_SUPERPOSITIONS:
        raise ValueError(
            f"decay_superposition inválido: '{decay_superposition}'. "
            f"Use um de {sorted(VALID_DECAY_SUPERPOSITIONS)}."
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
    has_chun_oh = geom.grid_chun_oh_params.shape[0] > 0 or any(
        g.loss_model.strip().lower() == "chun_oh_in" for g in spacer_grids
    )
    grid_chun_oh_params = (
        geom.grid_chun_oh_params.copy()
        if geom.grid_chun_oh_params.shape[0] > 0
        else (
            np.zeros((n_z, n_ch, N_CHUN_OH_PARAMS), dtype=np.float64)
            if has_chun_oh
            else np.empty((0, 0, N_CHUN_OH_PARAMS), dtype=np.float64)
        )
    )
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

    # Ordena posicionamentos axialmente (de baixo para cima)
    ordered = sorted(placements, key=lambda p: p.z_bottom)
    n_grids = len(ordered)

    # Espaçamento local entre grades consecutivas para ajuste do TDC de Tong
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

    # Pré-computa padrões de aletas e bloqueios por grade
    vane_patterns: list[NDArray[np.float64]] = []
    blockage_per_grid: list[NDArray[np.float64]] = []
    vane_eps_per_grid: list[NDArray[np.float64]] = []

    for idx_g, plc in enumerate(ordered):
        grid = spacer_grids[plc.grid_index]
        factors_map = {k.strip().lower(): float(v) for k, v in grid.channel_type_factors}
        lm = grid.loss_model.strip().lower()
        cell = plc.cell_index

        eps_vec: NDArray[np.float64]
        vane_ev_vec: NDArray[np.float64]
        if lm == "direct":
            k_vec = _resolve_channel_vector(
                grid.k_loss, n_ch, ch_labels, factors_map, grid.per_channel_values
            )
            k_grid[cell, :] += np.maximum(k_vec, 0.0)
            eps_vec = np.full(n_ch, grid.effective_blockage, dtype=np.float64)
            vane_ev_vec = np.full(n_ch, grid.effective_vane_eps, dtype=np.float64)
        elif lm == "rehme":
            eps_vec = _resolve_channel_vector(
                grid.blockage_ratio, n_ch, ch_labels, factors_map, grid.per_channel_values
            )
            eps_vec = np.clip(eps_vec, 0.0, 0.89)
            grid_rehme_eps2[cell, :] += eps_vec * eps_vec
            vane_ev_vec = np.full(n_ch, grid.effective_vane_eps, dtype=np.float64)
        elif lm == "chun_oh_in":
            scale_vec = _resolve_channel_vector(
                1.0, n_ch, ch_labels, factors_map, grid.per_channel_values
            )
            params_ch, eps_vec, vane_ev_vec = _compile_chun_oh_channel_params(
                grid,
                geom,
                scale_vec,
                n_rods=n_rods,
                pitch=pitch,
                wall_distance=wall_distance,
                boundary_condition=boundary_condition,
            )
            grid_chun_oh_params[cell, :, :] = params_ch
        else:
            # detailed_geometric (In 2001 / Chun & Oh 1998)
            scale_vec = _resolve_channel_vector(
                1.0, n_ch, ch_labels, factors_map, grid.per_channel_values
            )
            eps_vec = np.empty(n_ch, dtype=np.float64)
            vane_ev_vec = np.full(n_ch, grid.effective_vane_eps, dtype=np.float64)
            for i in range(n_ch):
                sc = max(float(scale_vec[i]), 0.0)
                es = min(grid.eps_strap * sc, 0.60)
                esp = min(grid.eps_spring * sc, 0.30)
                ev = min(grid.effective_vane_eps * sc, 0.30)
                eps_vec[i] = min(0.85, es + esp + ev)
                k_grid[cell, i] += in_detailed_grid_k(
                    es,
                    esp,
                    ev,
                    grid.strap_height,
                    float(geom.dh[i]),
                    grid.cd_strap,
                    grid.cd_spring,
                    grid.cd_vane,
                    grid.f_strap,
                )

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

        # Fator CHF / TDC aplicado no volume da grade e no vão a jusante até a próxima grade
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

    # Decaimento axial a jusante para mistura turbulenta, força de aleta e HTC (YHL)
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
            dz_down = max(0.0, zn - plc.z_top)

            # 1. HTC (Yao-Hochreiter-Leech)
            theta_rad = math.radians(grid.vane_angle_deg)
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

            # 2. Mistura turbulenta (beta_grid_add) e força direcionada de aleta (vane_force_coeff)
            if n_gap > 0 and (grid.delta_beta_mv > 0.0 or grid.effective_vane_force_0 > 0.0):
                pat = vane_patterns[idx_g]
                c_vane_0 = grid.effective_vane_force_0
                for g in range(n_gap):
                    dhg = max(float(dh_gap[g]), 1.0e-6)
                    if grid.delta_beta_mv > 0.0:
                        db_k = grid.delta_beta_mv * _mixing_decay_factor(grid, dz_down, dhg)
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
                                grid.decay_length_vane_dh,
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
    """Compila grades espaçadoras em grafos multi-escala de núcleo (respeitando bypass e coarse)."""
    sup = decay_superposition.strip().lower()
    if sup not in VALID_DECAY_SUPERPOSITIONS:
        raise ValueError(
            f"decay_superposition inválido: '{decay_superposition}'. "
            f"Use um de {sorted(VALID_DECAY_SUPERPOSITIONS)}."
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
    has_chun_oh = geom.grid_chun_oh_params.shape[0] > 0 or any(
        g.loss_model.strip().lower() == "chun_oh_in" for g in spacer_grids
    )
    grid_chun_oh_params = (
        geom.grid_chun_oh_params.copy()
        if geom.grid_chun_oh_params.shape[0] > 0
        else (
            np.zeros((n_z, n_ch, N_CHUN_OH_PARAMS), dtype=np.float64)
            if has_chun_oh
            else np.empty((0, 0, N_CHUN_OH_PARAMS), dtype=np.float64)
        )
    )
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
        lm = grid.loss_model.strip().lower()
        cell = plc.cell_index

        if lm == "direct":
            k_vec = _resolve_channel_vector(
                grid.k_loss, n_ch, channel_labels, factors_map, grid.per_channel_values
            )
            k_vec = np.where(active_ch, np.maximum(k_vec, 0.0), 0.0)
            k_grid[cell, :] += k_vec
            eps_vec = np.where(active_ch, grid.effective_blockage, 0.0)
            vane_ev_vec = np.where(active_ch, grid.effective_vane_eps, 0.0)
        elif lm == "rehme":
            eps_vec = _resolve_channel_vector(
                grid.blockage_ratio, n_ch, channel_labels, factors_map, grid.per_channel_values
            )
            eps_vec = np.where(active_ch, np.clip(eps_vec, 0.0, 0.89), 0.0)
            grid_rehme_eps2[cell, :] += eps_vec * eps_vec
            vane_ev_vec = np.where(active_ch, grid.effective_vane_eps, 0.0)
        elif lm == "chun_oh_in":
            scale_vec = _resolve_channel_vector(
                1.0, n_ch, channel_labels, factors_map, grid.per_channel_values
            )
            params_ch, eps_vec, vane_ev_vec = _compile_chun_oh_channel_params(
                grid,
                geom,
                scale_vec,
                active_mask=active_ch,
            )
            grid_chun_oh_params[cell, :, :] = params_ch
        else:
            scale_vec = _resolve_channel_vector(
                1.0, n_ch, channel_labels, factors_map, grid.per_channel_values
            )
            eps_vec = np.zeros(n_ch, dtype=np.float64)
            vane_ev_vec = np.where(active_ch, grid.effective_vane_eps, 0.0)
            for i in range(n_ch):
                if not active_ch[i]:
                    continue
                sc = max(float(scale_vec[i]), 0.0)
                es = min(grid.eps_strap * sc, 0.60)
                esp = min(grid.eps_spring * sc, 0.30)
                ev = min(grid.effective_vane_eps * sc, 0.30)
                eps_vec[i] = min(0.85, es + esp + ev)
                k_grid[cell, i] += in_detailed_grid_k(
                    es,
                    esp,
                    ev,
                    grid.strap_height,
                    float(geom.dh[i]),
                    grid.cd_strap,
                    grid.cd_spring,
                    grid.cd_vane,
                    grid.f_strap,
                )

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

    # Decaimento axial vetorizado (rápido para 10^4–10^5 canais)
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
            dz_down = max(0.0, zn - plc.z_top)

            # 1. HTC vetorizado (Yao-Hochreiter-Leech)
            theta_rad = math.radians(grid.vane_angle_deg)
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

            # 2. Mistura turbulenta e força de aleta vetorizadas nos gaps ativos
            if n_gap > 0 and (grid.delta_beta_mv > 0.0 or grid.effective_vane_force_0 > 0.0):
                if grid.delta_beta_mv > 0.0:
                    db_vec = (
                        grid.delta_beta_mv
                        * beta_scale
                        * _mixing_decay_factor_vec(grid, dz_down, dh_gap_safe)
                    )
                    db_vec = np.where(active_gap, db_vec, 0.0)
                    if sup == "sum":
                        beta_grid_add[n, :] += db_vec
                    else:
                        beta_grid_add[n, :] = np.maximum(beta_grid_add[n, :], db_vec)

                c_vane_0 = grid.effective_vane_force_0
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
            f"{label} com z_center={z_center:.4f} m fora da altura ativa [0, {height:.4f}] m."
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
            f"{label} produziu intervalo axial degenerado [{z_bot:.6f}, {z_top:.6f}]."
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
    """Constrói malha axial compartilhada `z_nodes` alinhada à união de grades e bloqueios de todos os tipos.

    Para núcleos homogêneos (1 tipo sem bloqueios axiais), delega exatamente a
    `build_grid_aligned_z_nodes` preservando 100% a equivalência bit-a-bit.
    """
    if height <= 0.0 or not math.isfinite(height):
        raise ValueError(f"height deve ser positivo e finito, recebido {height}.")
    if n_z < 1:
        raise ValueError(f"n_z deve ser >= 1, recebido {n_z}.")

    n_types = len(type_spacer_grids)
    blk_by_type: tuple[tuple[LocalAxialBlockageSpec, ...], ...] = (
        tuple(tuple(b) for b in type_local_blockages)
        if type_local_blockages is not None
        else tuple(() for _ in range(n_types))
    )
    if len(blk_by_type) != n_types:
        raise ValueError(
            f"type_local_blockages deve ter o mesmo tamanho de type_spacer_grids ({n_types})."
        )

    has_any_grids = any(len(gs) > 0 for gs in type_spacer_grids)
    has_any_blks = any(len(bs) > 0 for bs in blk_by_type)
    if not has_any_grids and not has_any_blks:
        z_uni = np.linspace(0.0, height, n_z + 1, dtype=np.float64)
        empty = tuple(() for _ in range(n_types))
        return z_uni, empty, empty

    # Caminho rápido idêntico ao caso homogêneo clássico (1 tipo sem bloqueios axiais)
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

    # 1. Valida ausência de sobreposição intra-tipo de grades e coleta todos os intervalos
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
                f"Tipo #{t_idx} Grade #{g_idx}",
            )
            g_ivs.append((g_idx, zb, zt))
            raw_faces.extend((zb, zt))
        g_ivs.sort(key=lambda it: (it[1], it[2]))
        for k in range(1, len(g_ivs)):
            prev_i, _, prev_top = g_ivs[k - 1]
            cur_i, cur_bot, cur_top = g_ivs[k]
            if cur_bot < prev_top - 1.0e-9:
                raise ValueError(
                    f"Sobreposição axial detectada no tipo #{t_idx} entre grades "
                    f"#{prev_i} (z_top={prev_top:.4f} m) e #{cur_i} (z_bottom={cur_bot:.4f} m)."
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
                f"Tipo #{t_idx} Bloqueio axial #{b_idx}",
            )
            b_ivs.append((b_idx, zb, zt))
            raw_faces.extend((zb, zt))
        b_ivs.sort(key=lambda it: (it[1], it[2]))
        raw_blk_intervals.append(b_ivs)

    # 2. Agrupa faces muito próximas (<= face_merge_tol) mantendo 0.0 e height fixos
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

    # Identifica quais segmentos entre marcos pertencem a alguma grade/bloqueio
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
                    f"Tipo #{t_idx} Grade #{g_idx} colapsou após alinhamento axial "
                    f"[{zb:.4f}, {zt:.4f}] m (aumente strap_height ou reduza proximidade)."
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
                    f"Tipo #{t_idx} Bloqueio axial #{b_idx} colapsou após alinhamento axial "
                    f"[{zb:.4f}, {zt:.4f}] m."
                )
            for sk in range(kb, kt):
                seg_is_feature[sk] = True
            mb.append((b_idx, kb, kt))
        mapped_blks.append(mb)

    # 3. Subdivide cada segmento entre marcos para formar z_nodes final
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

    # 4. Constrói os spans finais (cell_start..cell_end) por tipo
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
    """Compila grades espaçadoras heterogêneas por tipo de elemento e bloqueios axiais locais.

    Preserva conservação exata da perda de carga K quando uma grade abrange múltiplas células
    axiais (distribuição proporcional a `dz[n] / L_grid`) e combina propriedades em subcanais
    compartilhados na interface entre tipos distintos via pesos de área `channel_type_weights`.
    """
    sup = decay_superposition.strip().lower()
    if sup not in VALID_DECAY_SUPERPOSITIONS:
        raise ValueError(
            f"decay_superposition inválido: '{decay_superposition}'. "
            f"Use um de {sorted(VALID_DECAY_SUPERPOSITIONS)}."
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
    has_chun_oh = geom.grid_chun_oh_params.shape[0] > 0 or any(
        g.loss_model.strip().lower() == "chun_oh_in"
        for gs in type_spacer_grids
        for g in gs
    )
    grid_chun_oh_params = (
        geom.grid_chun_oh_params.copy()
        if geom.grid_chun_oh_params.shape[0] > 0
        else (
            np.zeros((n_z, n_ch, N_CHUN_OH_PARAMS), dtype=np.float64)
            if has_chun_oh
            else np.empty((0, 0, N_CHUN_OH_PARAMS), dtype=np.float64)
        )
    )
    chun_oh_num = (
        np.zeros((n_z, n_ch, N_CHUN_OH_PARAMS - 1), dtype=np.float64)
        if has_chun_oh
        else np.empty((0, 0, 0), dtype=np.float64)
    )
    chun_oh_w = (
        np.zeros((n_z, n_ch), dtype=np.float64)
        if has_chun_oh
        else np.empty((0, 0), dtype=np.float64)
    )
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
            lm = grid.loss_model.strip().lower()
            c0, c1 = spn.cell_start, spn.cell_end
            span_dz = dz[c0 : c1 + 1]
            span_len = max(float(np.sum(span_dz)), 1.0e-12)
            cell_fracs = span_dz / span_len

            if lm == "direct":
                k_vec = _resolve_channel_vector(
                    grid.k_loss, n_ch, channel_labels, factors_map, grid.per_channel_values
                )
                k_vec = np.where(active_ch_t, np.maximum(k_vec, 0.0), 0.0)
                for off, frac in enumerate(cell_fracs):
                    k_grid_t[c0 + off, :] += float(frac) * k_vec
                eps_vec = np.where(active_ch_t, grid.effective_blockage, 0.0)
                vane_ev_vec = np.where(active_ch_t, grid.effective_vane_eps, 0.0)
            elif lm == "rehme":
                eps_vec = _resolve_channel_vector(
                    grid.blockage_ratio, n_ch, channel_labels, factors_map, grid.per_channel_values
                )
                eps_vec = np.where(active_ch_t, np.clip(eps_vec, 0.0, 0.89), 0.0)
                eps2 = eps_vec * eps_vec
                for off, frac in enumerate(cell_fracs):
                    rehme_eps2_t[c0 + off, :] += float(frac) * eps2
                vane_ev_vec = np.where(active_ch_t, grid.effective_vane_eps, 0.0)
            elif lm == "chun_oh_in":
                scale_vec = _resolve_channel_vector(
                    1.0, n_ch, channel_labels, factors_map, grid.per_channel_values
                )
                params_ch, eps_vec, vane_ev_vec = _compile_chun_oh_channel_params(
                    grid,
                    geom,
                    scale_vec,
                    active_mask=active_ch_t,
                )
                for off, frac in enumerate(cell_fracs):
                    w_add = wt_ch * float(frac) * params_ch[:, 0]
                    chun_oh_w[c0 + off, :] += w_add
                    chun_oh_num[c0 + off, :, :] += w_add[:, None] * params_ch[:, 1:]
            else:
                scale_vec = _resolve_channel_vector(
                    1.0, n_ch, channel_labels, factors_map, grid.per_channel_values
                )
                eps_vec = np.zeros(n_ch, dtype=np.float64)
                vane_ev_vec = np.where(active_ch_t, grid.effective_vane_eps, 0.0)
                k_det = np.zeros(n_ch, dtype=np.float64)
                for i in range(n_ch):
                    if not active_ch_t[i]:
                        continue
                    sc = max(float(scale_vec[i]), 0.0)
                    es = min(grid.eps_strap * sc, 0.60)
                    esp = min(grid.eps_spring * sc, 0.30)
                    ev = min(grid.effective_vane_eps * sc, 0.30)
                    eps_vec[i] = min(0.85, es + esp + ev)
                    k_det[i] = in_detailed_grid_k(
                        es,
                        esp,
                        ev,
                        grid.strap_height,
                        float(geom.dh[i]),
                        grid.cd_strap,
                        grid.cd_spring,
                        grid.cd_vane,
                        grid.f_strap,
                    )
                for off, frac in enumerate(cell_fracs):
                    k_grid_t[c0 + off, :] += float(frac) * k_det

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

        # Decaimento axial a jusante específico do tipo t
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

                theta_rad = math.radians(grid.vane_angle_deg)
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

                if n_gap > 0 and (grid.delta_beta_mv > 0.0 or grid.effective_vane_force_0 > 0.0):
                    if grid.delta_beta_mv > 0.0:
                        db_vec = (
                            grid.delta_beta_mv
                            * beta_scale
                            * _mixing_decay_factor_vec(grid, dz_down, dh_gap_safe)
                        )
                        db_vec = np.where(active_gap_t, db_vec, 0.0)
                        if sup == "sum":
                            beta_add_t[n, :] += db_vec
                        else:
                            beta_add_t[n, :] = np.maximum(beta_add_t[n, :], db_vec)

                    c_vane_0 = grid.effective_vane_force_0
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

        # Combinação convexa ponderada por área nos arrays globais SoA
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

    if has_chun_oh:
        has_w = chun_oh_w > 1.0e-12
        grid_chun_oh_params[:, :, 0] = np.where(has_w, chun_oh_w, grid_chun_oh_params[:, :, 0])
        if np.any(has_w):
            safe_w = np.where(has_w, chun_oh_w, 1.0)
            avg_p = chun_oh_num / safe_w[:, :, None]
            grid_chun_oh_params[:, :, 1:] = np.where(
                has_w[:, :, None], avg_p, grid_chun_oh_params[:, :, 1:]
            )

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


# ==================== CATÁLOGOS PADRÃO DE GRADES PWR (VIA BANCO YAML) ====================


def _build_bank_from_db(
    bank_name: str,
    *,
    height: float | None = None,
    loss_model: str = "direct",
    vane_pattern: str = "checkerboard_swirl",
    grids_db_path: str | None = None,
    k_overrides_by_type: Mapping[str, float] | None = None,
) -> tuple[SpacerGridSpec, ...]:
    """Constrói um banco axial de `SpacerGridSpec` diretamente de `spacer_grids.yaml`."""
    db = SpacerGridDatabase.load(grids_db_path)
    bank = db.get_bank(bank_name)
    scale = (
        (float(height) / bank.reference_height)
        if (height is not None and bank.scale_with_height)
        else 1.0
    )
    grids: list[SpacerGridSpec] = []
    for entry in bank.entries:
        rec = db.get_template(entry.template)
        g_type = str(rec.fields.get("grid_type", "mv")).strip().lower()
        overrides: dict[str, object] = {"loss_model": loss_model}
        if g_type in ("mv", "ifm"):
            overrides["vane_pattern"] = vane_pattern
        if k_overrides_by_type and g_type in k_overrides_by_type:
            overrides["k_loss"] = float(k_overrides_by_type[g_type])
        grids.append(
            SpacerGridSpec.from_template(
                entry.template,
                z_center=entry.z_center * scale,
                grids_db_path=grids_db_path,
                **overrides,
            )
        )
    grids.sort(key=lambda g: g.z_center)
    return tuple(grids)


def westinghouse_17x17_grids(
    height: float = 3.66,
    *,
    loss_model: str = "direct",
    include_ifm: bool = True,
    vane_pattern: str = "checkerboard_swirl",
    grids_db_path: str | None = None,
) -> tuple[SpacerGridSpec, ...]:
    """Banco típico Westinghouse 17x17 carregado de `spacer_grids.yaml`."""
    bank_name = "westinghouse_17x17" if include_ifm else "westinghouse_17x17_no_ifm"
    return _build_bank_from_db(
        bank_name,
        height=height,
        loss_model=loss_model,
        vane_pattern=vane_pattern,
        grids_db_path=grids_db_path,
    )


def kwu_16x16_grids(
    height: float = 3.90,
    *,
    loss_model: str = "direct",
    vane_pattern: str = "checkerboard_swirl",
    grids_db_path: str | None = None,
) -> tuple[SpacerGridSpec, ...]:
    """Banco típico Siemens/KWU 16x16-20 carregado de `spacer_grids.yaml`."""
    return _build_bank_from_db(
        "kwu_16x16",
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
    """As 17 grades reais do OECD/NEA PSBT Fase I Exercício 2 carregadas de `spacer_grids.yaml`."""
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
    grids_db_path: str | None = None,
) -> tuple[SpacerGridSpec, ...]:
    """Cria `n_grids` grades misturadoras igualmente espaçadas a partir de `spacer_grids.yaml`."""
    if n_grids < 1:
        return ()
    db = SpacerGridDatabase.load(grids_db_path)
    bank = db.get_bank("uniform_mv")
    tpl_name = bank.uniform_template or "uniform_mv_default"
    tpl_height = float(db.get_template(tpl_name).fields.get("strap_height", 0.040))
    step = height / float(n_grids + 1)
    return tuple(
        SpacerGridSpec.from_template(
            tpl_name,
            z_center=(k + 1) * step,
            grids_db_path=grids_db_path,
            strap_height=min(tpl_height, 0.25 * step),
            loss_model=loss_model,
            k_loss=k_loss,
            vane_pattern=vane_pattern,
        )
        for k in range(n_grids)
    )


def get_standard_spacer_grid_bank(
    preset: str,
    height: float,
    *,
    loss_model: str = "direct",
    vane_pattern: str = "checkerboard_swirl",
    grids_db_path: str | None = None,
) -> tuple[SpacerGridSpec, ...]:
    """Resolve um nome de catálogo padrão de `spacer_grids.yaml` para sua tupla de `SpacerGridSpec`."""
    key = preset.strip().lower()
    if key in ("none", "legacy_mid"):
        return ()
    if key == "westinghouse_17x17":
        return westinghouse_17x17_grids(
            height=height,
            loss_model=loss_model,
            include_ifm=True,
            vane_pattern=vane_pattern,
            grids_db_path=grids_db_path,
        )
    if key == "westinghouse_17x17_no_ifm":
        return westinghouse_17x17_grids(
            height=height,
            loss_model=loss_model,
            include_ifm=False,
            vane_pattern=vane_pattern,
            grids_db_path=grids_db_path,
        )
    if key == "kwu_16x16":
        return kwu_16x16_grids(
            height=height,
            loss_model=loss_model,
            vane_pattern=vane_pattern,
            grids_db_path=grids_db_path,
        )
    if key == "psbt_b5":
        return psbt_b5_grids(
            loss_model=loss_model,
            vane_pattern=vane_pattern,
            grids_db_path=grids_db_path,
        )
    if key == "uniform_mv":
        db = SpacerGridDatabase.load(grids_db_path)
        n_def = db.get_bank("uniform_mv").default_n_grids
        return uniform_mv_grids(
            height=height,
            n_grids=n_def,
            loss_model=loss_model,
            vane_pattern=vane_pattern,
            grids_db_path=grids_db_path,
        )
    # Suporte direto a qualquer banco extra definido pelo usuario em YAML customizado
    db = SpacerGridDatabase.load(grids_db_path)
    if key in db.list_banks():
        return _build_bank_from_db(
            key,
            height=height,
            loss_model=loss_model,
            vane_pattern=vane_pattern,
            grids_db_path=grids_db_path,
        )
    raise ValueError(
        f"Catálogo de grades desconhecido: '{preset}'. "
        f"Disponíveis: {['none', 'legacy_mid', *db.list_banks()]}."
    )
