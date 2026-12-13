from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysubchannel.closures.nozzles import blockage_loss_coefficient, spider_proximity_factor
from pysubchannel.core.builders import PWRAssembly
from pysubchannel.core.geometry import SubchannelGeometry, build_channel_gap_csr
from pysubchannel.core.grids import (
    SpacerGridSpec,
    build_grid_aligned_z_nodes,
    compile_core_spacer_grids,
)
from pysubchannel.core.properties import interp_bilinear
from pysubchannel.core.state import FluidTable2D, SubchannelState

VALID_FIDELITIES = frozenset({"lumped_1ch", "lumped_4ch", "pin_by_pin"})
VALID_SYMMETRIES = frozenset({"full", "quarter"})
VALID_BOUNDARY_MODES = frozenset({"shared", "split"})
VALID_SPIDER_MODES = frozenset({"guide_tube_channels", "uniform"})

# Mapa oficial 15x15 de 193 elementos combustíveis Westinghouse 4-loop (BEAVRS / VERA)
_BEAVRS_ROW_RANGES: tuple[tuple[int, int], ...] = (
    (4, 11),  # 7
    (2, 13),  # 11
    (1, 14),  # 13
    (1, 14),  # 13
    (0, 15),  # 15
    (0, 15),  # 15
    (0, 15),  # 15
    (0, 15),  # 15 (centro ay=7)
    (0, 15),  # 15
    (0, 15),  # 15
    (0, 15),  # 15
    (1, 14),  # 13
    (1, 14),  # 13
    (2, 13),  # 11
    (4, 11),  # 7
)


def build_beavrs_core_mask() -> NDArray[np.bool_]:
    """Retorna a máscara booleana (15, 15) canônica de 193 elementos Westinghouse 17x17 (BEAVRS/VERA)."""
    mask = np.zeros((15, 15), dtype=np.bool_)
    for ay, (x0, x1) in enumerate(_BEAVRS_ROW_RANGES):
        mask[ay, x0:x1] = True
    return mask


def build_beavrs_radial_power_map() -> NDArray[np.float64]:
    """Gera mapa radial típico BEAVRS (padrão xadrez achatado no centro + periferia mais fria)."""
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
    """Especificação do efeito hidráulico da aranha (RCCA) na saída do elemento (bocal superior)."""

    k_seated: float = 2.0
    blockage_seated: float = 0.25
    decay_fraction: float = 0.20
    spatial_mode: str = "guide_tube_channels"  # "guide_tube_channels" ou "uniform"
    insertion_map: tuple[tuple[tuple[int, int], float], ...] = ()
    default_insertion: float = 0.0

    def __post_init__(self) -> None:
        if self.k_seated < 0.0 or not math.isfinite(self.k_seated):
            raise ValueError(f"k_seated deve ser finito e >= 0, recebido {self.k_seated}.")
        if not (0.0 <= self.blockage_seated < 1.0):
            raise ValueError(
                f"blockage_seated deve estar em [0, 1), recebido {self.blockage_seated}."
            )
        if self.decay_fraction <= 0.0 or not math.isfinite(self.decay_fraction):
            raise ValueError(f"decay_fraction deve ser > 0, recebido {self.decay_fraction}.")
        if self.spatial_mode.strip().lower() not in VALID_SPIDER_MODES:
            raise ValueError(
                f"spatial_mode inválido: '{self.spatial_mode}'. Use {sorted(VALID_SPIDER_MODES)}."
            )
        if not (0.0 <= self.default_insertion <= 1.0):
            raise ValueError(
                f"default_insertion deve estar em [0, 1], recebido {self.default_insertion}."
            )
        for pos, ins in self.insertion_map:
            if not (0.0 <= ins <= 1.0):
                raise ValueError(
                    f"Inserção da aranha em {pos} fora de [0, 1]: {ins}."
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
    """Especificação do bocal inferior, orificing e bloqueios locais (parciais/totais) na entrada."""

    k_base: float = 0.0
    blockage_ratio: float = 0.0
    assembly_k_loss: tuple[tuple[tuple[int, int], float], ...] = ()
    assembly_blockage: tuple[tuple[tuple[int, int], float], ...] = ()
    subchannel_k_loss: tuple[tuple[tuple[int, int, int, int], float], ...] = ()
    subchannel_blockage: tuple[tuple[tuple[int, int, int, int], float], ...] = ()
    bypass_k_loss: float | None = None

    def __post_init__(self) -> None:
        if self.k_base < 0.0 or not math.isfinite(self.k_base):
            raise ValueError(f"k_base do bocal inferior deve ser >= 0, recebido {self.k_base}.")
        if not (0.0 <= self.blockage_ratio <= 1.0):
            raise ValueError(
                f"blockage_ratio do bocal inferior deve estar em [0, 1], recebido {self.blockage_ratio}."
            )
        if self.bypass_k_loss is not None and self.bypass_k_loss < 0.0:
            raise ValueError("bypass_k_loss deve ser >= 0.")
        for k, v in self.assembly_blockage:
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"Bloqueio de entrada em {k} fora de [0, 1]: {v}.")
        for k4, v in self.subchannel_blockage:
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"Bloqueio de subcanal de entrada em {k4} fora de [0, 1]: {v}.")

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
    """Especificação do bocal superior, bloqueios locais de saída e efeito da aranha (RCCA)."""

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
            raise ValueError(f"k_base do bocal superior deve ser >= 0, recebido {self.k_base}.")
        if not (0.0 <= self.blockage_ratio <= 1.0):
            raise ValueError(
                f"blockage_ratio do bocal superior deve estar em [0, 1], recebido {self.blockage_ratio}."
            )
        if self.bypass_k_loss < 0.0:
            raise ValueError("bypass_k_loss deve ser >= 0.")
        for k, v in self.assembly_blockage:
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"Bloqueio de saída em {k} fora de [0, 1]: {v}.")
        for k4, v in self.subchannel_blockage:
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"Bloqueio de subcanal de saída em {k4} fora de [0, 1]: {v}.")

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
    """Canal paralelo de bypass do núcleo (folga baffle-barrel / vazamentos)."""

    enabled: bool = True
    area: float | None = None
    area_fraction: float = 0.06
    dh: float = 0.020
    flow_fraction: float = 0.05
    gamma_heating_fraction: float = 0.0

    def __post_init__(self) -> None:
        if self.area is not None and self.area <= 0.0:
            raise ValueError("CoreBypassSpec.area deve ser > 0.")
        if not (0.0 < self.area_fraction < 1.0):
            raise ValueError("CoreBypassSpec.area_fraction deve estar em (0, 1).")
        if self.dh <= 0.0:
            raise ValueError("CoreBypassSpec.dh deve ser > 0.")
        if not (0.0 <= self.flow_fraction < 0.5):
            raise ValueError("CoreBypassSpec.flow_fraction deve estar em [0, 0.5).")
        if not (0.0 <= self.gamma_heating_fraction < 0.2):
            raise ValueError("CoreBypassSpec.gamma_heating_fraction deve estar em [0, 0.2).")


@dataclass(frozen=True)
class RodTopology:
    """Topologia SoA arbitrária vareta <-> subcanais para condução radial 1D e mapeamento."""

    rod_ch_ptr: NDArray[np.int32]         # (n_rods_tot + 1,)
    rod_ch_indices: NDArray[np.int32]     # (nnz,)
    rod_ch_weights: NDArray[np.float64]   # (nnz,) — soma 1.0 por vareta
    rod_power_scale: NDArray[np.float64]  # (n_rods_tot,) — 1.0 pino, 0.5/0.25 sim., N_fuel coarse
    rod_is_guide_tube: NDArray[np.bool_]  # (n_rods_tot,)
    rod_assembly_idx: NDArray[np.int32]   # (n_rods_tot,) — índice em CoreModel.assembly_slots
    rod_xy: NDArray[np.float64]           # (n_rods_tot, 2) [m]
    rod_local_ij: NDArray[np.int32]       # (n_rods_tot, 2) — (ry, rx) ou (-1, -1) em coarse
    rod_is_coarse: NDArray[np.bool_]      # (n_rods_tot,)

    @property
    def n_rods(self) -> int:
        return int(self.rod_ch_ptr.shape[0] - 1)


@dataclass(frozen=True)
class AssemblySlotInfo:
    """Metadados de um elemento combustível ativo presente no domínio simulado."""

    slot_index: int
    ay: int
    ax: int
    fidelity: str
    bounds: tuple[float, float, float, float]  # (x0, y0, x1, y1) [m]
    area_fraction: float  # 1.0 completo, 0.5 meio-elemento, 0.25 quarto de elemento
    ny_local: int
    nx_local: int
    channel_ids: tuple[int, ...]
    local_grid_channel_ids: tuple[tuple[int, ...], ...]  # (ny_local, nx_local) -> ch_id global
    n_fuel_rods_equiv: float
    spider_insertion: float


@dataclass(frozen=True)
class AssemblySummary:
    """Resumo termohidráulico agregado por elemento combustível (pós-processamento e GUI)."""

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


@dataclass(frozen=True)
class CoreModel:
    """Modelo compilado de núcleo multi-escala (Anel 2) pronto para SubchannelSession/VTK/GUI."""

    name: str
    symmetry: str
    symmetry_factor: float  # 1.0 para full, 4.0 para quarter
    boundary_mode: str
    assembly_pitch: float
    pin_pitch: float
    rod_diameter: float
    guide_tube_diameter: float
    height: float
    core_grid_shape: tuple[int, int]  # (n_ay, n_ax) do núcleo completo
    core_mask: NDArray[np.bool_]
    geometry: SubchannelGeometry
    rod_topology: RodTopology
    assembly_slots: tuple[AssemblySlotInfo, ...]
    # Metadados espaciais 2D dos subcanais (para VTK multi-escala e GUI)
    channel_bounds: NDArray[np.float64]       # (n_ch, 4) -> x0, y0, x1, y1 [m]
    channel_assembly_idx: NDArray[np.int32]   # (n_ch,) -> índice em assembly_slots (-1 para bypass)
    channel_fidelity_code: NDArray[np.int8]   # (n_ch,) -> 0=bypass, 1=lumped_1ch, 2=lumped_4ch, 3=pin
    channel_is_bypass: NDArray[np.bool_]      # (n_ch,)
    bypass_channel_id: int | None
    bypass_spec: CoreBypassSpec | None
    lower_nozzle: LowerNozzleSpec | None
    upper_nozzle: UpperNozzleSpec | None
    _slot_by_coord: dict[tuple[int, int], int] = field(default_factory=dict, repr=False)

    @property
    def n_assemblies(self) -> int:
        return len(self.assembly_slots)

    def get_slot(self, ay: int, ax: int) -> AssemblySlotInfo:
        idx = self._slot_by_coord.get((ay, ax))
        if idx is None:
            raise KeyError(f"Elemento ({ay}, {ax}) não pertence ao domínio simulado.")
        return self.assembly_slots[idx]

    def map_rod_power_to_subchannels(
        self, q_rod_physical: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Mapeia potência linear física por vareta (n_z, n_rods_tot) para subcanais (n_z, n_ch)."""
        n_z = self.geometry.n_z
        n_rods = self.rod_topology.n_rods
        arr = np.asarray(q_rod_physical, dtype=np.float64)
        if arr.shape != (n_z, n_rods):
            raise ValueError(
                f"q_rod_physical deve ter shape ({n_z}, {n_rods}), recebido {arr.shape}."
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
        assembly_axial_profiles: Mapping[tuple[int, int], Sequence[float]] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Constrói `(q_ch, q_rod_physical)` hierárquicos com conservação exata da potência total.

        Args:
            total_power_w: Potência térmica total [W]. Se ``is_full_core_power=True`` em simetria
                ``quarter``, é dividida automaticamente por 4.0.
            radial_profile: ``"uniform"``, ``"cosine"``, ``"beavrs"`` ou ``"custom"``.
            assembly_power_map: Matriz ``(n_ay, n_ax)`` ou dicionário ``{(ay, ax): fator}``.
            intra_assembly_profile: ``"uniform"`` ou ``"cosine"`` nos blocos ``pin_by_pin``.
            axial_profile: ``"sine"`` ou ``"uniform"``.
        """
        if total_power_w < 0.0 or not math.isfinite(total_power_w):
            raise ValueError(f"total_power_w deve ser finito e >= 0, recebido {total_power_w}.")

        domain_power_w = total_power_w / self.symmetry_factor if is_full_core_power else total_power_w
        n_z = self.geometry.n_z
        dz = self.geometry.dz
        z_nodes = self.geometry.z_nodes
        z_mid = 0.5 * (z_nodes[:-1] + z_nodes[1:])
        height_eff = float(z_nodes[-1] - z_nodes[0])

        ax_key = axial_profile.strip().lower()
        if ax_key == "sine":
            ax_base = np.sin(np.pi * (z_mid - z_nodes[0]) / height_eff)
            ax_mean = float(np.sum(ax_base * dz) / max(height_eff, 1e-12))
            ax_base = ax_base / max(ax_mean, 1e-12)
        elif ax_key == "uniform":
            ax_base = np.ones(n_z, dtype=np.float64)
        else:
            raise ValueError(f"axial_profile inválido: '{axial_profile}'. Use 'sine' ou 'uniform'.")

        # Fatores radiais por elemento (no domínio simulado)
        rad_key = radial_profile.strip().lower()
        n_ay, n_ax = self.core_grid_shape
        assy_factors = np.ones(self.n_assemblies, dtype=np.float64)

        if rad_key == "custom" or assembly_power_map is not None:
            if assembly_power_map is None:
                raise ValueError("radial_profile='custom' requer `assembly_power_map`.")
            if isinstance(assembly_power_map, Mapping):
                for s in self.assembly_slots:
                    assy_factors[s.slot_index] = float(assembly_power_map.get((s.ay, s.ax), 1.0))
            else:
                arr_map = np.asarray(assembly_power_map, dtype=np.float64)
                if arr_map.shape != (n_ay, n_ax):
                    raise ValueError(
                        f"assembly_power_map deve ter shape {(n_ay, n_ax)}, recebido {arr_map.shape}."
                    )
                for s in self.assembly_slots:
                    assy_factors[s.slot_index] = float(arr_map[s.ay, s.ax])
        elif rad_key == "beavrs":
            if (n_ay, n_ax) != (15, 15):
                raise ValueError("radial_profile='beavrs' requer grade 15x15.")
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
                f"radial_profile inválido: '{radial_profile}'. "
                "Use 'uniform', 'cosine', 'beavrs' ou 'custom'."
            )

        if np.any(assy_factors < 0.0) or not np.all(np.isfinite(assy_factors)):
            raise ValueError("Fatores radiais de potência contêm valores inválidos/negativos.")

        # Fator de aquecimento gama direto no canal de bypass (se habilitado)
        gamma_frac = (
            self.bypass_spec.gamma_heating_fraction
            if (self.bypass_channel_id is not None and self.bypass_spec is not None)
            else 0.0
        )
        active_power_w = domain_power_w * (1.0 - gamma_frac)
        bypass_power_w = domain_power_w * gamma_frac

        # Monta pesos não-normalizados por vareta (n_z, n_rods)
        n_rods = self.rod_topology.n_rods
        q_rod_raw = np.zeros((n_z, n_rods), dtype=np.float64)

        intra_key = intra_assembly_profile.strip().lower()
        if intra_key not in ("uniform", "cosine"):
            raise ValueError(
                f"intra_assembly_profile inválido: '{intra_assembly_profile}'. "
                "Use 'uniform' ou 'cosine'."
            )

        # Perfis axiais customizados por elemento (se fornecidos)
        slot_axial: dict[int, NDArray[np.float64]] = {}
        if assembly_axial_profiles is not None:
            for (ay, ax), prof in assembly_axial_profiles.items():
                if (ay, ax) in self._slot_by_coord:
                    p_arr = np.asarray(prof, dtype=np.float64).ravel()
                    if p_arr.shape != (n_z,):
                        raise ValueError(
                            f"Perfil axial em {(ay, ax)} deve ter tamanho {n_z}, recebido {p_arr.shape}."
                        )
                    p_mean = float(np.sum(p_arr * dz) / max(height_eff, 1e-12))
                    slot_axial[self._slot_by_coord[(ay, ax)]] = p_arr / max(p_mean, 1e-12)

        # Pré-computa perfil intra-elemento cossenoidal (se solicitado)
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

        # Calcula fator intra-elemento normalizado por elemento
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

        # Normaliza exatamente para active_power_w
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
        """Constrói `(mass_flow_in, enthalpy_in, pressure_out)` respeitando bypass, bloqueios e tilt."""
        if total_mass_flow_kg_s <= 0.0 or not math.isfinite(total_mass_flow_kg_s):
            raise ValueError("total_mass_flow_kg_s deve ser positivo e finito.")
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
            raise ValueError("Nenhum canal ativo aberto na entrada para receber vazão.")
        m_in += m_active_tot * (weights / w_sum)

        # Converte temperaturas de entrada em entalpias usando a FluidTable2D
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
        """Agrega KPIs termohidráulicos por elemento combustível para análise e GUI."""
        summaries: list[AssemblySummary] = []
        dz = self.geometry.dz
        rod_assy = self.rod_topology.rod_assembly_idx
        rod_gt = self.rod_topology.rod_is_guide_tube

        # Fração de pertencimento por canal (evita dupla contagem de canais compartilhados em shared_boundary)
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
                )
            )
        return summaries

    def extract_assembly_grid(
        self,
        ay: int,
        ax: int,
        state: SubchannelState,
    ) -> dict[str, Any]:
        """Extrai os mapas 2D locais `(ny_local, nx_local)` de um elemento para drill-down na GUI."""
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


# ==================== CONSTRUTOR MULTI-ESCALA DE NÚCLEO ====================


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
    # Limites inferiores não-recortados (preservam o centroide físico exato em simetria 1/4)
    x0_phys: float | None = None
    y0_phys: float | None = None
    # Fatores locais de bocal/bloqueio (acumulados sobre todas as posições fundidas)
    inlet_k_extra: float = 0.0
    inlet_eps: float = 0.0
    outlet_k_extra: float = 0.0
    outlet_eps: float = 0.0
    coarse_group_hint: int = 0
    local_keys: list[tuple[int, int, int, int]] = field(default_factory=list)


def _clip_box_to_quadrant(
    x0: float, y0: float, x1: float, y1: float, tol: float = 1e-11
) -> tuple[float, float, float, float, float, float] | None:
    """Recorta `[x0, x1] x [y0, y1]` para o primeiro quadrante `x >= 0, y >= 0`."""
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
    """Construtor multi-escala de núcleo PWR (Lumped, Zooming 2-way e Full-Core 360°/1/4).

    Compila qualquer mapa 2D de elementos + `PWRAssembly` + bocais inferior/superior +
    bloqueios parciais/totais + posição da aranha (RCCA) + canal de bypass para um
    `CoreModel` contendo uma `SubchannelGeometry` SoA padrão (Anel 0A).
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
    ) -> None:
        mask = np.asarray(core_mask, dtype=np.bool_)
        if mask.ndim != 2 or mask.shape[0] < 1 or mask.shape[1] < 1:
            raise ValueError(f"core_mask deve ser 2D não vazia, recebido shape {mask.shape}.")
        if not np.any(mask):
            raise ValueError("core_mask deve conter ao menos 1 elemento combustível ativo.")

        sym_key = symmetry.strip().lower()
        if sym_key not in VALID_SYMMETRIES:
            raise ValueError(
                f"symmetry inválida: '{symmetry}'. Use um de {sorted(VALID_SYMMETRIES)}."
            )
        bm_key = boundary_mode.strip().lower()
        if bm_key not in VALID_BOUNDARY_MODES:
            raise ValueError(
                f"boundary_mode inválido: '{boundary_mode}'. "
                f"Use um de {sorted(VALID_BOUNDARY_MODES)}."
            )
        def_fid = default_fidelity.strip().lower()
        if def_fid not in VALID_FIDELITIES:
            raise ValueError(
                f"default_fidelity inválida: '{default_fidelity}'. "
                f"Use um de {sorted(VALID_FIDELITIES)}."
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
                f"assembly_pitch ({self.assembly_pitch * 1e3:.3f} mm) não pode ser menor que "
                f"n_rods * pitch ({min_assy_pitch * 1e3:.3f} mm)."
            )

        self.assembly_fidelities: dict[tuple[int, int], str] = {}
        if assembly_fidelities:
            for (ay, ax), fid in assembly_fidelities.items():
                fk = fid.strip().lower()
                if fk not in VALID_FIDELITIES:
                    raise ValueError(f"Fidelidade inválida em {(ay, ax)}: '{fid}'.")
                self.assembly_fidelities[(int(ay), int(ax))] = fk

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
    ) -> ReactorCoreBuilder:
        """Preset de referência Westinghouse 17x17 VERA/BEAVRS (193 elementos, P_assy=215.036 mm)."""
        assy = PWRAssembly.westinghouse_17x17(
            n_z=n_z,
            height=3.6576,
            pitch=12.60e-3,
            rod_diameter=9.50e-3,
            guide_tube_diameter=12.24e-3,
            boundary_condition="symmetry",
        )
        fids = {(int(ay), int(ax)): "pin_by_pin" for (ay, ax) in (zoom_assemblies or ())}
        byp = bypass if bypass is not None else (CoreBypassSpec(enabled=True) if include_bypass else None)
        return cls(
            assembly=assy,
            core_mask=build_beavrs_core_mask(),
            name=f"beavrs_17x17_{symmetry}_{default_fidelity}",
            assembly_pitch=215.036e-3,
            symmetry=symmetry,
            boundary_mode=boundary_mode,
            default_fidelity=default_fidelity,
            assembly_fidelities=fids,
            include_baffle_wall_friction=include_baffle_wall_friction,
            bypass=byp,
            lower_nozzle=lower_nozzle,
            upper_nozzle=upper_nozzle,
            spacer_grids=spacer_grids,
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
    ) -> ReactorCoreBuilder:
        """Constrói um mini-núcleo quadrado N x N elementos (ex.: 2x2 ou 3x3 VERA Prob. 4)."""
        if n_assemblies_side < 1:
            raise ValueError("n_assemblies_side deve ser >= 1.")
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
        )

    def build(self) -> CoreModel:
        """Compila a especificação multi-escala em um `CoreModel` com `SubchannelGeometry` SoA."""
        tol = 1.0e-9
        assy = self.assembly
        n_rods = assy.n_rods
        pin_p = assy.pitch
        r_rod = 0.5 * assy.rod_diameter
        r_gt = 0.5 * assy.effective_guide_tube_diameter
        gt_mask = assy.guide_tube_mask()
        pin_radii = np.where(gt_mask, r_gt, r_rod).astype(np.float64)
        p_assy = self.assembly_pitch
        g_inter = p_assy - n_rods * pin_p
        w_edge = 0.5 * pin_p + 0.5 * g_inter

        n_ay, n_ax = self.core_mask.shape
        quarter = self.symmetry == "quarter"
        sym_factor = 4.0 if quarter else 1.0

        # Dicionários rápidos de consulta para bocais, bloqueios e aranha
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

        # Pré-computa grades locais do elemento (1 elemento completo)
        n_side = n_rods + 1
        local_widths = np.full(n_side, pin_p, dtype=np.float64)
        local_widths[0] = w_edge
        local_widths[-1] = w_edge
        local_edges = np.zeros(n_side + 1, dtype=np.float64)
        local_edges[1:] = np.cumsum(local_widths)

        quarter_pi = 0.25 * math.pi
        half_pi = 0.5 * math.pi

        # Pré-computa propriedades das (n_side x n_side) células base de 1 elemento completo
        base_cell_area = np.empty((n_side, n_side), dtype=np.float64)
        base_cell_pw_rod = np.empty((n_side, n_side), dtype=np.float64)
        base_cell_ph = np.empty((n_side, n_side), dtype=np.float64)
        base_cell_has_gt = np.zeros((n_side, n_side), dtype=np.bool_)
        base_cell_fuel_equiv = np.zeros((n_side, n_side), dtype=np.float64)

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
                        f"Área não positiva no subcanal base ({iy}, {ix}) do elemento."
                    )
                base_cell_area[iy, ix] = a_c
                base_cell_pw_rod[iy, ix] = s_pw
                base_cell_ph[iy, ix] = s_ph
                base_cell_has_gt[iy, ix] = has_gt
                base_cell_fuel_equiv[iy, ix] = n_f_eq

        # 1. Identifica os elementos ativos no domínio (full ou quarter)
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
            raise ValueError("Nenhum elemento combustível ativo encontrado no setor selecionado.")

        # 2. Gera lista inicial de células (antes da fusão shared_boundary) e registra varetas
        cells: list[_CellRec] = []
        # Mapa (ay, ax, iy_loc, ix_loc) -> índice atual em `cells`
        local_cell_map: dict[tuple[int, int, int, int], int] = {}
        slot_bounds_list: list[tuple[float, float, float, float]] = []
        slot_area_frac_list: list[float] = []
        slot_ny_nx_list: list[tuple[int, int]] = []
        slot_fuel_equiv_list: list[float] = []
        slot_spider_ins_list: list[float] = []
        slot_local_cell_grid_raw: list[list[list[int]]] = []

        # Armazena registros temporários de varetas (antes de resolver índices finais pós-fusão)
        # (slot_idx, rod_x, rod_y, ry_loc, rx_loc, is_gt, is_coarse, power_scale, [(raw_cell_id, w), ...])
        raw_rods: list[
            tuple[int, float, float, int, int, bool, bool, float, list[tuple[int, float]]]
        ] = []

        # Armazena todas as posições físicas de pinos para subtração exata em gaps
        # (x_pin, y_pin, r_pin) em elementos pin_by_pin
        pin_centers_x: dict[int, list[tuple[float, float]]] = {}  # snapped x -> [(y, r)]
        pin_centers_y: dict[int, list[tuple[float, float]]] = {}  # snapped y -> [(x, r)]

        def _snap(val: float) -> int:
            return int(round(val * 1.0e7))

        next_coarse_group = 0

        for s_idx, (ay, ax) in enumerate(active_coords):
            fid = active_fid[(ay, ax)]
            ax_x0_full = (ax - 0.5 * n_ax) * p_assy
            ay_y0_full = (ay - 0.5 * n_ay) * p_assy
            ax_x1_full = ax_x0_full + p_assy
            ay_y1_full = ay_y0_full + p_assy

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

            # Verifica quais faces externas do elemento tocam o baffle (parede sem vizinho e sem simetria)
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
                # Particiona o elemento fino em até 2x2 blocos grossos (se n_rods > 6) para o 2-level PCG
                n_cg_side = 2 if n_rods > 6 else 1
                base_cg = next_coarse_group
                next_coarse_group += n_cg_side * n_cg_side
                xc_slot = 0.5 * (sx0 + sx1)
                yc_slot = 0.5 * (sy0 + sy1)

                # Seleciona faixas (iy, ix) que intersectam o domínio (full ou quarter)
                kept_iy: list[tuple[int, float, float, float, float]] = []
                for iy in range(n_side):
                    cy0_orig = ay_y0_full + float(local_edges[iy])
                    cy1 = ay_y0_full + float(local_edges[iy + 1])
                    if quarter:
                        if cy1 <= tol:
                            continue
                        ny0 = max(cy0_orig, 0.0)
                        fy = (cy1 - ny0) / (cy1 - cy0_orig)
                        kept_iy.append((iy, ny0, cy1, fy, cy0_orig))
                    else:
                        kept_iy.append((iy, cy0_orig, cy1, 1.0, cy0_orig))

                kept_ix: list[tuple[int, float, float, float, float]] = []
                for ix in range(n_side):
                    cx0_orig = ax_x0_full + float(local_edges[ix])
                    cx1 = ax_x0_full + float(local_edges[ix + 1])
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
                    is_top_cell = iy == n_side - 1
                    for loc_x, (ix, cx0, cx1, fx, cx0_phys) in enumerate(kept_ix):
                        is_left_cell = ix == 0
                        is_right_cell = ix == n_side - 1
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
                            sp_w = 1.0 if bool(base_cell_has_gt[iy, ix]) else 0.0

                        cg_x = 1 if (n_cg_side == 2 and 0.5 * (cx0 + cx1) >= xc_slot) else 0
                        cg_y = 1 if (n_cg_side == 2 and 0.5 * (cy0 + cy1) >= yc_slot) else 0

                        sub_in_k = ln_sub_k.get((ay, ax, iy, ix), 0.0)
                        sub_in_blk = ln_sub_blk.get((ay, ax, iy, ix), 0.0)
                        sub_out_k = un_sub_k.get((ay, ax, iy, ix), 0.0)
                        sub_out_blk = un_sub_blk.get((ay, ax, iy, ix), 0.0)

                        cid = len(cells)
                        cells.append(
                            _CellRec(
                                x0=cx0,
                                y0=cy0,
                                x1=cx1,
                                y1=cy1,
                                area=float(base_cell_area[iy, ix]) * ff,
                                wetted_perim=float(base_cell_pw_rod[iy, ix]) * ff + wall_p,
                                heated_perim=float(base_cell_ph[iy, ix]) * ff,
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
                            )
                        )
                        grid_raw[loc_y][loc_x] = cid
                        local_cell_map[(ay, ax, loc_y, loc_x)] = cid
                        sub_raw_by_orig[(iy, ix)] = cid
                        fuel_eq_slot += float(base_cell_fuel_equiv[iy, ix]) * ff

                slot_fuel_equiv_list.append(fuel_eq_slot)
                slot_local_cell_grid_raw.append(grid_raw)

                # Registra varetas reais (e tubos guias) dentro do domínio deste elemento
                for ry in range(n_rods):
                    py = ay_y0_full + w_edge + ry * pin_p
                    if quarter and py < -tol:
                        continue
                    sym_fy = 0.5 if (quarter and abs(py) <= tol) else 1.0
                    for rx in range(n_rods):
                        px = ax_x0_full + w_edge + rx * pin_p
                        if quarter and px < -tol:
                            continue
                        sym_fx = 0.5 if (quarter and abs(px) <= tol) else 1.0
                        rp = float(pin_radii[ry, rx])

                        pin_centers_x.setdefault(_snap(px), []).append((py, rp))
                        pin_centers_y.setdefault(_snap(py), []).append((px, rp))

                        adj: list[tuple[int, float]] = []
                        for dy_i in (0, 1):
                            for dx_i in (0, 1):
                                c_raw = sub_raw_by_orig.get((ry + dy_i, rx + dx_i))
                                if c_raw is not None:
                                    adj.append((c_raw, 1.0))
                        if not adj:
                            continue
                        inv_n = 1.0 / float(len(adj))
                        adj_w = [(c_id, inv_n) for c_id, _ in adj]
                        raw_rods.append(
                            (
                                s_idx,
                                px,
                                py,
                                ry,
                                rx,
                                bool(gt_mask[ry, rx]),
                                False,
                                sym_fx * sym_fy,
                                adj_w,
                            )
                        )

            else:
                # Modo coarse: lumped_1ch (1x1) ou lumped_4ch (2x2 quadrantes sobre o elemento)
                n_q_y = 2 if (fid == "lumped_4ch" and (sy1 - sy0) > 0.6 * p_assy) else 1
                n_q_x = 2 if (fid == "lumped_4ch" and (sx1 - sx0) > 0.6 * p_assy) else 1
                slot_ny_nx_list.append((n_q_y, n_q_x))

                x_splits = np.linspace(sx0, sx1, n_q_x + 1, dtype=np.float64)
                y_splits = np.linspace(sy0, sy1, n_q_y + 1, dtype=np.float64)
                grid_raw = [[-1] * n_q_x for _ in range(n_q_y)]
                fuel_eq_slot = 0.0

                cg_slot = next_coarse_group
                next_coarse_group += 1

                for qy in range(n_q_y):
                    qy0, qy1 = float(y_splits[qy]), float(y_splits[qy + 1])
                    for qx in range(n_q_x):
                        qx0, qx1 = float(x_splits[qx]), float(x_splits[qx + 1])

                        # Integra exatamente as células-base de pinos que caem neste bloco [qx0,qx1]x[qy0,qy1]
                        a_sum = 0.0
                        pw_rod_sum = 0.0
                        ph_sum = 0.0
                        fuel_eq = 0.0
                        gt_hits = 0
                        cell_hits = 0
                        for iy in range(n_side):
                            cy0 = ay_y0_full + float(local_edges[iy])
                            cy1 = ay_y0_full + float(local_edges[iy + 1])
                            oy = min(cy1, qy1) - max(cy0, qy0)
                            if oy <= tol:
                                continue
                            fy = oy / (cy1 - cy0)
                            for ix in range(n_side):
                                cx0 = ax_x0_full + float(local_edges[ix])
                                cx1 = ax_x0_full + float(local_edges[ix + 1])
                                ox = min(cx1, qx1) - max(cx0, qx0)
                                if ox <= tol:
                                    continue
                                ff = fy * (ox / (cx1 - cx0))
                                a_sum += float(base_cell_area[iy, ix]) * ff
                                pw_rod_sum += float(base_cell_pw_rod[iy, ix]) * ff
                                ph_sum += float(base_cell_ph[iy, ix]) * ff
                                fuel_eq += float(base_cell_fuel_equiv[iy, ix]) * ff
                                cell_hits += 1
                                if base_cell_has_gt[iy, ix]:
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
                            # Fração de subcanais com tubos guias (em 17x17 simétrico é ~0.3-1.0; normaliza a 1.0 se há GT)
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
                            )
                        )
                        grid_raw[qy][qx] = cid
                        local_cell_map[(ay, ax, qy, qx)] = cid
                        fuel_eq_slot += fuel_eq

                        # Vareta representativa média do bloco coarse (para T_fuel/Doppler)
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
                                    [(cid, 1.0)],
                                )
                            )

                slot_fuel_equiv_list.append(fuel_eq_slot)
                slot_local_cell_grid_raw.append(grid_raw)

        # 3. Fusão de subcanais inter-elementos no modo `shared_boundary` (2 passes: X depois Y)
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
            parent[rb] = ra

        if self.boundary_mode == "shared" and len(active_coords) > 1:
            # Costuras verticais entre dois elementos pin_by_pin adjacentes em X
            x_seams: set[int] = set()
            y_seams: set[int] = set()
            for ay, ax in active_coords:
                if active_fid[(ay, ax)] != "pin_by_pin":
                    continue
                if (ay, ax + 1) in active_fid and active_fid[(ay, ax + 1)] == "pin_by_pin":
                    x_seams.add(_snap((ax + 1 - 0.5 * n_ax) * p_assy))
                if (ay + 1, ax) in active_fid and active_fid[(ay + 1, ax)] == "pin_by_pin":
                    y_seams.add(_snap((ay + 1 - 0.5 * n_ay) * p_assy))

            # Passe 1: fusão horizontal através de costuras verticais x_seams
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

            # Passe 2: fusão vertical através de costuras horizontais y_seams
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

        # Compacta células ativas finais -> índices globais 0 .. n_active_ch - 1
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

        # 4. Canal de bypass paralelo (se habilitado)
        bypass_ch_id: int | None = None
        if self.bypass is not None and self.bypass.enabled:
            byp_area = (
                (self.bypass.area / sym_factor)
                if self.bypass.area is not None
                else (self.bypass.area_fraction * total_active_area)
            )
            byp_pw = 4.0 * byp_area / self.bypass.dh
            # Posiciona o prisma de bypass adjacente à borda externa do núcleo (para visualização VTK)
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
                )
            )
            next_coarse_group += 1

        n_ch = len(final_cells)

        # 5. Constrói conectividade lateral (gaps) por varredura de faces compartilhadas O(N log N)
        # Apenas sobre canais ativos (bypass não tem gaps laterais atravessando o baffle)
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

        # Fração média de passagem livre através de fileiras de varetas para gaps coarse
        d_avg = (
            (assy.n_fuel_rods * assy.rod_diameter + assy.n_guide_tubes * assy.effective_guide_tube_diameter)
            / max(n_rods * n_rods, 1)
        )
        coarse_free_frac = max(0.10, (pin_p - d_avg) / pin_p)

        def _subtract_pins_on_segment(
            pins_on_line: Sequence[tuple[float, float]] | None,
            seg_a: float,
            seg_b: float,
        ) -> float:
            """Calcula largura livre s_g subtraindo diâmetros/raios de pinos sobre o segmento."""
            seg_len = seg_b - seg_a
            if not pins_on_line:
                return seg_len
            blocked = 0.0
            for p_coord, p_rad in pins_on_line:
                # Interseção do intervalo [p_coord - p_rad, p_coord + p_rad] com [seg_a, seg_b]
                ov = min(seg_b, p_coord + p_rad) - max(seg_a, p_coord - p_rad)
                if ov > 0.0:
                    blocked += ov
            return seg_len - blocked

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

            both_fine = rec_i.fidelity == "pin_by_pin" and rec_j.fidelity == "pin_by_pin"
            if both_fine:
                pins_line = (
                    pin_centers_x.get(face_snapped)
                    if is_horizontal
                    else pin_centers_y.get(face_snapped)
                )
                s_g = _subtract_pins_on_segment(pins_line, ov_a, ov_b)
                if s_g <= 1e-7:
                    s_g = ov_len * coarse_free_frac
                k_m = 1.0
                b_m = 1.0
                # Padrão checkerboard_swirl apenas em gaps internos do mesmo elemento fino
                sw_s = 0.0
                if (
                    rec_i.slot_index == rec_j.slot_index
                    and rec_i.label == "interior"
                    and rec_j.label == "interior"
                ):
                    parity = (rec_i.ix_local + rec_i.iy_local) % 2
                    if is_horizontal:
                        sw_s = 1.0 if parity == 0 else -1.0
                    else:
                        sw_s = -1.0 if parity == 0 else 1.0
            else:
                # Gap coarse-coarse ou fine-coarse (zooming 1-para-N)
                s_g = max(1e-6, ov_len * coarse_free_frac)
                k_m = max(1.0, l_g / pin_p)
                b_m = min(1.0, pin_p / l_g)
                sw_s = 0.0

            g_from.append(i)
            g_to.append(j)
            g_width.append(s_g)
            g_length.append(l_g)
            g_k_mult.append(k_m)
            g_beta_mult.append(b_m)
            g_swirl_sign.append(sw_s)
            g_active.append(True)

        # Varredura de faces verticais (gaps horizontais)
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

        # Varredura de faces horizontais (gaps verticais)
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

        # 6. Compila arrays SoA de canais, bocais inferior/superior, bloqueios e aranha (RCCA)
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

        k_in_base = ln.k_base if ln is not None else 0.0
        eps_in_base = ln.blockage_ratio if ln is not None else 0.0
        k_out_base = un.k_base if un is not None else 0.0
        eps_out_base = un.blockage_ratio if un is not None else 0.0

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
                continue

            # Bocal inferior + orificing + bloqueio de entrada
            eps_in_tot = min(1.0, max(0.0, eps_in_base + c.inlet_eps))
            if eps_in_tot >= 1.0 - 1.0e-6:
                inlet_blk[i] = 1
                inlet_k[i] = 0.0
            else:
                inlet_k[i] = max(
                    0.0, k_in_base + c.inlet_k_extra + float(blockage_loss_coefficient(eps_in_tot))
                )

            # Bocal superior + bloqueio de saída + efeito da posição da aranha (RCCA)
            sp_factor = 0.0
            if spider is not None and c.slot_index >= 0:
                sp_ins_val = slot_spider_ins_list[c.slot_index]
                sp_factor = float(spider_proximity_factor(sp_ins_val, spider.decay_fraction))
            sp_eps = (sp_factor * c.spider_weight * spider.blockage_seated) if spider is not None else 0.0
            sp_k = (sp_factor * c.spider_weight * spider.k_seated) if spider is not None else 0.0

            eps_out_raw = min(1.0, max(0.0, eps_out_base + c.outlet_eps))
            eps_out_tot = min(1.0, eps_out_raw + sp_eps)
            if eps_out_raw >= 1.0 - 1.0e-6 or eps_out_tot >= 1.0 - 1.0e-6:
                outlet_blk[i] = 1
                outlet_k[i] = 0.0
            else:
                outlet_k[i] = max(
                    0.0,
                    k_out_base
                    + c.outlet_k_extra
                    + float(blockage_loss_coefficient(eps_out_tot))
                    + sp_k,
                )

        dh_arr = 4.0 * area_arr / np.maximum(pw_arr, 1e-12)

        # Calibração automática da perda de entrada do canal de bypass (se não informada)
        if bypass_ch_id is not None and self.bypass is not None:
            if ln is not None and ln.bypass_k_loss is not None:
                inlet_k[bypass_ch_id] = ln.bypass_k_loss
            elif self.bypass.flow_fraction > 0.0:
                dh_act = float(np.mean(dh_arr[:n_active_ch]))
                k_grids_est = sum(g.k_loss for g in self.spacer_grids)
                k_act_est = 0.018 * (assy.height / max(dh_act, 1e-4)) + k_grids_est + k_in_base + k_out_base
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

        ch_gap_ptr, ch_gap_indices, ch_gap_sign = build_channel_gap_csr(
            n_ch, gap_from_arr, gap_to_arr
        )

        # Malha axial alinhada às grades espaçadoras (ou uniforme sem grades)
        z_nodes, placements = build_grid_aligned_z_nodes(assy.height, assy.n_z, self.spacer_grids)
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

        if self.spacer_grids:
            geom = compile_core_spacer_grids(
                geom,
                self.spacer_grids,
                placements,
                channel_active_mask=~ch_is_byp,
                channel_labels=ch_labels,
                gap_active_mask=gap_active_arr,
                gap_swirl_signs=gap_swirl_arr,
                decay_superposition=self.decay_superposition,
                compute_divfree_swirl=self.compute_divfree_swirl,
            )

        # 7. Compila RodTopology em CSR com os IDs finais pós-fusão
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

        for r_idx, (s_idx, px, py, ry, rx, is_gt_r, is_c_r, p_sc, adj_raw) in enumerate(raw_rods):
            rod_ptr[r_idx] = len(rod_indices_list)
            # Agrega pesos caso dois subcanais adjacentes tenham sido fundidos (mantém CSR sem duplicatas)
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
        )

        # 8. Compila AssemblySlotInfo finais com mapeamentos locais -> globais
        slots_info: list[AssemblySlotInfo] = []
        slot_by_coord: dict[tuple[int, int], int] = {}
        for s_idx, (ay, ax) in enumerate(active_coords):
            grid_raw = slot_local_cell_grid_raw[s_idx]
            ny_loc, nx_loc = slot_ny_nx_list[s_idx]
            final_grid = tuple(
                tuple(raw_to_final[grid_raw[iy][ix]] for ix in range(nx_loc))
                for iy in range(ny_loc)
            )
            ch_set = sorted({cid for row in final_grid for cid in row})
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
        )
