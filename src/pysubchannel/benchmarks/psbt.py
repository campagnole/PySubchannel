from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pysubchannel.core.builders import build_pwr_square_bundle, map_rod_power_to_subchannels
from pysubchannel.core.geometry import SubchannelGeometry, build_channel_gap_csr
from pysubchannel.core.grids import psbt_b5_grids
from pysubchannel.core.state import FluidTable2D


@dataclass(frozen=True)
class PSBTSingleChannelCase:
    """Caso experimental do OECD/NEA PSBT Fase I, Exercício 1 (Subcanal Central S1)."""

    run_id: str
    pressure_pa: float        # Pressão de saída [Pa]
    mass_flux: float          # Fluxo mássico G [kg/(m^2.s)]
    power_w: float            # Potência térmica total no subcanal [W]
    t_inlet_k: float          # Temperatura de entrada [K]
    alpha_exp: float          # Fração de vazio medida em z = 1.400 m [-]
    regime: str               # "subcooled" ou "saturated"


@dataclass(frozen=True)
class PSBTBundleCase:
    """Caso experimental do OECD/NEA PSBT Fase I, Exercício 2 (Feixe 5x5 B5)."""

    run_id: str
    pressure_pa: float        # Pressão de saída [Pa]
    mass_flux: float          # Fluxo mássico médio G [kg/(m^2.s)]
    power_w: float            # Potência total do feixe [W]
    t_inlet_k: float          # Temperatura de entrada [K]
    z_meas_m: float           # Elevação do plano de medição [m]
    alpha_exp_central4: float # Fração de vazio média nos 4 subcanais centrais [-]


# Casos de referência publicados do PSBT Exercício 1-1 (S1, ~14.7 MPa / 150 kg/cm^2a)
PSBT_S1_CASES: tuple[PSBTSingleChannelCase, ...] = (
    PSBTSingleChannelCase(
        run_id="1.2211",
        pressure_pa=150.1 * 98066.5,   # 14.72 MPa
        mass_flux=3030.6,
        power_w=90.0e3,
        t_inlet_k=295.4 + 273.15,
        alpha_exp=0.038,
        regime="subcooled",
    ),
    PSBTSingleChannelCase(
        run_id="1.2223",
        pressure_pa=150.1 * 98066.5,   # 14.72 MPa
        mass_flux=3030.6,
        power_w=69.8e3,
        t_inlet_k=319.6 + 273.15,
        alpha_exp=0.311,
        regime="saturated",
    ),
    PSBTSingleChannelCase(
        run_id="1.2237",
        pressure_pa=150.3 * 98066.5,   # 14.74 MPa
        mass_flux=3036.1,
        power_w=60.0e3,
        t_inlet_k=329.6 + 273.15,
        alpha_exp=0.440,
        regime="saturated",
    ),
)

# Caso de referência do PSBT Exercício 2 (Feixe 5x5 B5, distribuição radial Tipo A)
PSBT_B5_RUN_5_1121 = PSBTBundleCase(
    run_id="5.1121",
    pressure_pa=167.39 * 98066.5,      # 16.415 MPa
    mass_flux=14.96e6 / 3600.0,        # 4155.6 kg/(m^2.s)
    power_w=2990.0e3,
    t_inlet_k=316.9 + 273.15,
    z_meas_m=3.177,
    alpha_exp_central4=0.1791,
)


# Geometrias experimentais oficiais do OECD/NEA PSBT Vol. I, Tabela 13 (SI: A [m^2], P_h [m], P_w [m])
PSBT_SINGLE_CHANNEL_TABLE13: dict[str, tuple[float, float, float]] = {
    "S1": (107.098e-6, 29.845e-3, 54.645e-3),  # Central típico (4 x 1/4 aquecido)
    "S2": (107.098e-6, 22.384e-3, 54.645e-3),  # Central com tubo guia (3 x 1/4 aquecido)
    "S3": (68.464e-6, 14.923e-3, 44.923e-3),   # Lateral (2 x 1/4 aquecido)
    "S4": (42.592e-6, 7.461e-3, 33.161e-3),    # Canto (1 x 1/4 aquecido)
}


def build_psbt_single_channel_geometry(
    channel_type: str = "S1",
    n_z: int = 32,
    height: float = 1.555,
) -> SubchannelGeometry:
    """Constrói a geometria SoA experimental do PSBT Vol. I, Tabela 13 (S1–S4; 1 canal, 0 gaps)."""
    key = channel_type.strip().upper()
    if key not in PSBT_SINGLE_CHANNEL_TABLE13:
        raise ValueError(
            f"Tipo de subcanal PSBT inválido: '{channel_type}'. "
            f"Use um de {sorted(PSBT_SINGLE_CHANNEL_TABLE13)}."
        )
    if n_z < 1:
        raise ValueError(f"n_z deve ser >= 1, recebido {n_z}.")
    if height <= 0.0:
        raise ValueError(f"height deve ser > 0, recebido {height}.")

    a_val, p_h_val, p_w_val = PSBT_SINGLE_CHANNEL_TABLE13[key]
    area = np.array([a_val], dtype=np.float64)
    p_heated = np.array([p_h_val], dtype=np.float64)
    p_wetted = np.array([p_w_val], dtype=np.float64)
    dh = 4.0 * area / p_wetted

    z_nodes = np.linspace(0.0, height, n_z + 1, dtype=np.float64)
    dz = np.diff(z_nodes)

    gap_from = np.empty(0, dtype=np.int32)
    gap_to = np.empty(0, dtype=np.int32)
    gap_width = np.empty(0, dtype=np.float64)
    gap_length = np.empty(0, dtype=np.float64)
    ch_gap_ptr, ch_gap_indices, ch_gap_sign = build_channel_gap_csr(1, gap_from, gap_to)

    return SubchannelGeometry(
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
        k_grid=np.zeros((n_z, 1), dtype=np.float64),
    )


def build_psbt_s1_geometry(n_z: int = 32) -> SubchannelGeometry:
    """Constrói a geometria SoA experimental do subcanal central S1 (PSBT Vol. I, Tabela 13)."""
    return build_psbt_single_channel_geometry("S1", n_z=n_z, height=1.555)


def build_psbt_b5_geometry(
    n_z: int = 36,
    k_mv: float = 1.0,
    k_nmv: float = 0.7,
    k_simple: float = 0.4,
    *,
    loss_model: str = "direct",
    vane_pattern: str = "checkerboard_swirl",
    decay_superposition: str = "max",
) -> SubchannelGeometry:
    """Constrói o feixe 5x5 PSBT B5 (36 subcanais) com as 17 grades reais via `SpacerGridSpec`."""
    pitch = 12.60e-3
    rod_d = 9.50e-3
    height = 3.658
    duct_width = 64.9e-3
    wall_dist = 0.5 * (duct_width - 4.0 * pitch)  # 7.25 mm

    grids = psbt_b5_grids(
        loss_model=loss_model,
        k_mv=k_mv,
        k_nmv=k_nmv,
        k_simple=k_simple,
        vane_pattern=vane_pattern,
    )

    return build_pwr_square_bundle(
        n_rods=5,
        pitch=pitch,
        rod_diameter=rod_d,
        height=height,
        n_z=n_z,
        wall_distance=wall_dist,
        include_wall_friction=True,
        spacer_grids=grids,
        decay_superposition=decay_superposition,
    )


def build_psbt_b5_power_type_a(
    n_z: int,
    total_power_w: float,
    height: float = 3.658,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Distribuição radial Tipo A (3x3 centrais = 1.00, 16 periféricas = 0.85) e axial uniforme."""
    weights = np.full((5, 5), 0.85, dtype=np.float64)
    weights[1:4, 1:4] = 1.00
    weights /= np.sum(weights)

    q_rod_lin = (total_power_w / height) * weights[None, :, :]
    q_rod = np.broadcast_to(q_rod_lin, (n_z, 5, 5)).copy()
    q_subchannel = map_rod_power_to_subchannels(5, q_rod)
    return q_rod, q_subchannel


def enthalpy_from_pt(fluid: FluidTable2D, pressure_pa: float, temp_k: float) -> float:
    """Inverte T(P, h) na FluidTable2D para obter h_in [J/kg] consistente com a tabela."""
    p_grid = fluid.p_min + np.arange(fluid.temp.shape[0], dtype=np.float64) * fluid.dp
    h_grid = fluid.h_min + np.arange(fluid.temp.shape[1], dtype=np.float64) * fluid.dh

    ip = int(np.clip(np.floor((pressure_pa - fluid.p_min) / fluid.dp), 0, len(p_grid) - 2))
    tp = float(np.clip((pressure_pa - p_grid[ip]) / fluid.dp, 0.0, 1.0))
    t_profile = (1.0 - tp) * fluid.temp[ip, :] + tp * fluid.temp[ip + 1, :]
    h_f = (1.0 - tp) * fluid.h_f[ip] + tp * fluid.h_f[ip + 1]

    mask = h_grid <= h_f
    return float(np.interp(temp_k, t_profile[mask], h_grid[mask]))
