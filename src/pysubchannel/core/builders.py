from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pysubchannel.core.database import AssemblyDatabase
from pysubchannel.core.geometry import SubchannelGeometry, build_channel_gap_csr
from pysubchannel.core.grids import (
    SpacerGridSpec,
    build_grid_aligned_z_nodes,
    compile_spacer_grids_into_geometry,
)

# Posições canônicas (ry, rx) 0-indexadas carregadas do banco modular `assemblies.yaml`
_DEFAULT_ASSEMBLY_DB = AssemblyDatabase.default()
WESTINGHOUSE_17X17_GUIDE_TUBES: tuple[tuple[int, int], ...] = (
    _DEFAULT_ASSEMBLY_DB.get("westinghouse_17x17").guide_tube_positions
)
KWU_16X16_GUIDE_TUBES: tuple[tuple[int, int], ...] = (
    _DEFAULT_ASSEMBLY_DB.get("kwu_16x16").guide_tube_positions
)
WESTINGHOUSE_16X16_GUIDE_TUBES: tuple[tuple[int, int], ...] = (
    _DEFAULT_ASSEMBLY_DB.get("westinghouse_16x16").guide_tube_positions
)


def get_standard_guide_tube_positions(
    arrangement: str,
    n_rods: int | None = None,
) -> tuple[tuple[int, int], ...]:
    """Retorna as coordenadas (ry, rx) 0-indexadas de arranjos padrão de tubos guias PWR."""
    key = arrangement.strip().lower()
    if key == "none":
        return ()
    if key == "westinghouse_17x17":
        if n_rods is not None and n_rods != 17:
            raise ValueError("O arranjo 'westinghouse_17x17' requer n_rods == 17.")
        return WESTINGHOUSE_17X17_GUIDE_TUBES
    if key == "kwu_16x16":
        if n_rods is not None and n_rods != 16:
            raise ValueError("O arranjo 'kwu_16x16' requer n_rods == 16.")
        return KWU_16X16_GUIDE_TUBES
    if key == "westinghouse_16x16":
        if n_rods is not None and n_rods != 16:
            raise ValueError("O arranjo 'westinghouse_16x16' requer n_rods == 16.")
        return WESTINGHOUSE_16X16_GUIDE_TUBES
    if key == "center":
        if n_rods is None or n_rods < 1:
            raise ValueError("O arranjo 'center' requer n_rods >= 1.")
        if n_rods % 2 == 1:
            c = n_rods // 2
            return ((c, c),)
        c = n_rods // 2
        return ((c - 1, c - 1), (c - 1, c), (c, c - 1), (c, c))
    raise ValueError(
        f"Arranjo de tubos guias desconhecido: '{arrangement}'. "
        "Use 'none', 'westinghouse_17x17', 'kwu_16x16', 'westinghouse_16x16', 'center' ou 'custom'."
    )


def build_guide_tube_mask(
    n_rods: int,
    guide_tube_positions: Sequence[tuple[int, int]] | None = None,
    guide_tube_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.bool_]:
    """Constrói e valida a máscara booleana (n_rods, n_rods) de tubos guias."""
    if n_rods < 1:
        raise ValueError("n_rods deve ser >= 1.")
    if guide_tube_positions is not None and guide_tube_mask is not None:
        raise ValueError("Informe apenas guide_tube_positions OU guide_tube_mask, não ambos.")

    if guide_tube_mask is not None:
        mask = np.asarray(guide_tube_mask, dtype=np.bool_)
        if mask.shape != (n_rods, n_rods):
            raise ValueError(
                f"guide_tube_mask deve ter shape ({n_rods}, {n_rods}), recebido {mask.shape}."
            )
        return mask.copy()

    mask = np.zeros((n_rods, n_rods), dtype=np.bool_)
    if guide_tube_positions is not None:
        for pos in guide_tube_positions:
            if len(pos) != 2:
                raise ValueError(f"Posição de tubo guia inválida: {pos!r}. Esperado (ry, rx).")
            ry, rx = int(pos[0]), int(pos[1])
            if not (0 <= ry < n_rods and 0 <= rx < n_rods):
                raise ValueError(
                    f"Posição de tubo guia ({ry}, {rx}) fora dos limites para arranjo "
                    f"{n_rods}x{n_rods} (0..{n_rods - 1})."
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
    """Constrói a matriz (n_rods, n_rods) de fatores radiais de potência por vareta.

    Suporta:
      - ``"uniform"``: fator 1.0 em todas as varetas combustíveis (com ``hot_rod_factor``
        opcional aplicado na vareta combustível mais próxima do centro).
      - ``"cosine"``: perfil cossenoidal 2D simétrico ``C * cos(gamma * u_x) * cos(gamma * u_y)``
        normalizado à média unitária nas varetas combustíveis com pico calibrado por
        ``radial_peaking_factor`` (>= 1.0).
      - ``"custom"``: matriz explícita ``(n_rods, n_rods)`` fornecida por vareta.

    Posições de tubos guias recebem fator exatamente 0.0.
    """
    if n_rods < 1:
        raise ValueError("n_rods deve ser >= 1.")

    key = radial_profile.strip().lower()
    if key not in VALID_RADIAL_PROFILES:
        raise ValueError(
            f"radial_profile inválido: '{radial_profile}'. "
            f"Use um de {sorted(VALID_RADIAL_PROFILES)}."
        )

    gt_mask = (
        build_guide_tube_mask(n_rods, guide_tube_mask=guide_tube_mask)
        if guide_tube_mask is not None
        else np.zeros((n_rods, n_rods), dtype=np.bool_)
    )
    fuel_mask = ~gt_mask

    if key == "uniform":
        if not math.isfinite(hot_rod_factor) or hot_rod_factor < 0.0:
            raise ValueError(f"hot_rod_factor deve ser finito e >= 0, recebido {hot_rod_factor}.")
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
                f"radial_peaking_factor deve ser finito e >= 1.0, recebido {radial_peaking_factor}."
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
        raise ValueError("radial_profile='custom' requer `custom_power_map` de shape (n_rods, n_rods).")
    arr = np.asarray(custom_power_map, dtype=np.float64)
    if arr.shape != (n_rods, n_rods):
        raise ValueError(
            f"custom_power_map deve ter shape ({n_rods}, {n_rods}), recebido {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("custom_power_map contém valores não finitos (NaN ou Inf).")
    if np.any(arr < 0.0):
        raise ValueError("custom_power_map deve conter apenas valores não negativos (>= 0).")

    factors = np.where(fuel_mask, arr, 0.0).astype(np.float64)
    if normalize_custom and np.any(fuel_mask):
        mean_f = float(np.mean(factors[fuel_mask]))
        if mean_f > 0.0:
            factors[fuel_mask] /= mean_f
    return factors


@dataclass(frozen=True)
class PWRAssembly:
    """Especificação de alto nível de um elemento combustível PWR (camada de pré-processamento).

    Suporta arranjos completos 16x16, 17x17 ou qualquer grade quadrada N x N, com
    posicionamento configurável de tubos guias, grades espaçadoras e condição de
    contorno lateral ('wall' ou 'symmetry').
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
    arrangement_name: str = "custom"
    spacer_grids: tuple[SpacerGridSpec, ...] = ()
    decay_superposition: str = "max"

    def guide_tube_mask(self) -> NDArray[np.bool_]:
        """Retorna máscara booleana (n_rods, n_rods) com True nas posições de tubos guias."""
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
        """Gera a representação SoA SubchannelGeometry pronta para o solver."""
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
        )

    def build_rod_power(
        self,
        q_rod_avg: float,
        *,
        z_nodes: NDArray[np.float64] | None = None,
        axial_profile: str = "uniform",
        radial_profile: str = "uniform",
        radial_peaking_factor: float = 1.30,
        custom_power_map: NDArray[np.float64] | Sequence[Sequence[float]] | None = None,
        hot_rod_factor: float = 1.0,
        normalize_custom: bool = False,
    ) -> NDArray[np.float64]:
        """Constrói o campo 3D `q_rod(n_z, n_rods, n_rods)` [W/m] combinando perfis axial e radial."""
        if z_nodes is None:
            z_arr = np.linspace(0.0, self.height, self.n_z + 1, dtype=np.float64)
        else:
            z_arr = np.asarray(z_nodes, dtype=np.float64)
        dz = np.diff(z_arr)
        z_mid = 0.5 * (z_arr[:-1] + z_arr[1:])
        height_eff = float(z_arr[-1] - z_arr[0])

        ax_key = axial_profile.strip().lower()
        if ax_key == "sine":
            axial = np.sin(np.pi * (z_mid - z_arr[0]) / height_eff)
            mean_ax = float(np.sum(axial * dz) / max(height_eff, 1e-12))
            axial = axial / max(mean_ax, 1e-12)
        elif ax_key == "uniform":
            axial = np.ones(dz.shape[0], dtype=np.float64)
        else:
            raise ValueError(
                f"axial_profile inválido: '{axial_profile}'. Use 'uniform' ou 'sine'."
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
        """Mapeia q_rod (n_z, n_rods, n_rods) para subcanais zerando tubos guias."""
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
        """Constrói um `PWRAssembly` a partir do banco modular `assemblies.yaml`."""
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
    def westinghouse_17x17(
        cls,
        *,
        n_z: int = 24,
        height: float | None = None,
        pitch: float | None = None,
        rod_diameter: float | None = None,
        guide_tube_diameter: float | None = None,
        wall_distance: float | None = None,
        include_wall_friction: bool | None = None,
        boundary_condition: str = "wall",
        spacer_grids: tuple[SpacerGridSpec, ...] = (),
        decay_superposition: str = "max",
    ) -> PWRAssembly:
        """Elemento combustível padrão Westinghouse 17x17 carregado de `assemblies.yaml`."""
        return cls.from_database(
            "westinghouse_17x17",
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
    def kwu_16x16(
        cls,
        *,
        n_z: int = 24,
        height: float | None = None,
        pitch: float | None = None,
        rod_diameter: float | None = None,
        guide_tube_diameter: float | None = None,
        wall_distance: float | None = None,
        include_wall_friction: bool | None = None,
        boundary_condition: str = "wall",
        spacer_grids: tuple[SpacerGridSpec, ...] = (),
        decay_superposition: str = "max",
    ) -> PWRAssembly:
        """Elemento combustível padrão Siemens/KWU 16x16-20 carregado de `assemblies.yaml`."""
        return cls.from_database(
            "kwu_16x16",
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
    def westinghouse_16x16(
        cls,
        *,
        n_z: int = 24,
        height: float | None = None,
        pitch: float | None = None,
        rod_diameter: float | None = None,
        guide_tube_diameter: float | None = None,
        wall_distance: float | None = None,
        include_wall_friction: bool | None = None,
        boundary_condition: str = "wall",
        spacer_grids: tuple[SpacerGridSpec, ...] = (),
        decay_superposition: str = "max",
    ) -> PWRAssembly:
        """Elemento combustível padrão Westinghouse 16x16-21 (16STD) carregado de `assemblies.yaml`."""
        return cls.from_database(
            "westinghouse_16x16",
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
    def westinghouse_16x16_ngf(
        cls,
        *,
        n_z: int = 24,
        height: float | None = None,
        pitch: float | None = None,
        rod_diameter: float | None = None,
        guide_tube_diameter: float | None = None,
        wall_distance: float | None = None,
        include_wall_friction: bool | None = None,
        boundary_condition: str = "wall",
        spacer_grids: tuple[SpacerGridSpec, ...] = (),
        decay_superposition: str = "max",
    ) -> PWRAssembly:
        """Elemento avançado Westinghouse/INB 16x16-21 16NGF (Angra 1, D=9,144 mm, ZIRLO) de `assemblies.yaml`."""
        return cls.from_database(
            "westinghouse_16x16_ngf",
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
) -> SubchannelGeometry:
    """Gera a geometria SoA de um feixe quadrado PWR de (n_rods x n_rods) posições.

    Suporta elementos completos 16x16, 17x17 ou qualquer arranjo N x N, permitindo
    especificar posições de tubos guias, grades espaçadoras e condição de contorno
    lateral (`"wall"` para duto/parede com atrito ou `"symmetry"` para rede infinita
    sem atrito de parede e plano de simetria em `pitch / 2`).
    """
    if n_rods < 1:
        raise ValueError("n_rods deve ser >= 1.")
    if rod_diameter <= 0.0 or rod_diameter >= pitch:
        raise ValueError("rod_diameter deve ser positivo e estritamente menor que pitch.")

    bc = boundary_condition.strip().lower()
    if bc not in VALID_BOUNDARY_CONDITIONS:
        raise ValueError(
            f"boundary_condition inválida: '{boundary_condition}'. "
            f"Use um de {sorted(VALID_BOUNDARY_CONDITIONS)}."
        )
    if bc == "symmetry":
        if include_wall_friction is True:
            raise ValueError(
                "Condição de contorno 'symmetry' é incompatível com include_wall_friction=True."
            )
        eff_wall_friction = False
    else:
        eff_wall_friction = True if include_wall_friction is None else bool(include_wall_friction)

    gt_mask = build_guide_tube_mask(
        n_rods, guide_tube_positions=guide_tube_positions, guide_tube_mask=guide_tube_mask
    )
    gt_diam = rod_diameter if guide_tube_diameter is None else float(guide_tube_diameter)
    if gt_diam <= 0.0 or gt_diam >= pitch:
        raise ValueError("guide_tube_diameter deve ser positivo e estritamente menor que pitch.")

    r_rod = 0.5 * rod_diameter
    r_gt = 0.5 * gt_diam
    if bc == "symmetry" and wall_distance is None:
        w_dist = 0.5 * pitch
    else:
        w_dist = 0.5 * pitch if wall_distance is None else wall_distance
    if w_dist <= r_rod:
        raise ValueError("wall_distance deve ser maior que o raio da vareta.")

    pin_radius = np.where(gt_mask, r_gt, r_rod).astype(np.float64)

    n_side = n_rods + 1
    n_ch = n_side * n_side

    # Larguras dx/dy de cada faixa de subcanal
    widths = np.full(n_side, pitch, dtype=np.float64)
    widths[0] = w_dist
    widths[-1] = w_dist

    # Coordenadas dos centroides de cada célula (para distância centroide-a-centroide l_g)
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
                    f"Área de escoamento não positiva no subcanal #{ch} (ix={ix}, iy={iy}). "
                    "Verifique pitch, wall_distance e guide_tube_diameter."
                )
            area[ch] = a_ch
            p_heated[ch] = rod_heated
            p_wetted[ch] = rod_wetted + (wall_p if eff_wall_friction else 0.0)

    dh = 4.0 * area / p_wetted

    # Conectividade dos gaps (horizontais e verticais) com convenção canônica i < j
    g_from: list[int] = []
    g_to: list[int] = []
    g_width: list[float] = []
    g_length: list[float] = []

    for iy in range(n_side):
        for ix in range(n_side):
            ch = iy * n_side + ix
            # Gap para a direita (ix -> ix + 1): cruza a coluna de pinos rx = ix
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
                        f"Largura de gap horizontal não positiva entre subcanais {ch} e {ch_right} "
                        f"(s_g = {s_g * 1e3:.3f} mm). Verifique diâmetro dos tubos guias e wall_distance."
                    )
                l_g = centers[ix + 1] - centers[ix]
                g_from.append(ch)
                g_to.append(ch_right)
                g_width.append(s_g)
                g_length.append(l_g)

            # Gap para cima (iy -> iy + 1): cruza a linha de pinos ry = iy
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
                        f"Largura de gap vertical não positiva entre subcanais {ch} e {ch_up} "
                        f"(s_g = {s_g * 1e3:.3f} mm). Verifique diâmetro dos tubos guias e wall_distance."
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


def map_rod_power_to_subchannels(
    n_rods: int,
    q_rod: NDArray[np.float64],
    guide_tube_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    """Mapeia potência linear de varetas [W/m] de shape (n_z, n_rods, n_rods)
    para potência linear por subcanal de shape (n_z, (n_rods+1)^2).

    Cada vareta combustível (ry, rx) contribui exatamente 1/4 de sua potência para cada
    um dos 4 subcanais que a cercam, preservando conservação exata de energia.
    Posições marcadas em ``guide_tube_mask`` não contribuem com potência térmica.
    """
    if q_rod.ndim != 3 or q_rod.shape[1] != n_rods or q_rod.shape[2] != n_rods:
        raise ValueError(
            f"q_rod deve ter shape (n_z, {n_rods}, {n_rods}), recebido {q_rod.shape}."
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
