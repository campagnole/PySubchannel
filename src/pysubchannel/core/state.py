from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

_FLUID_TABLE_FORMAT_VERSION = 1
_FLUID_TABLE_2D_FIELDS = ("rho", "temp", "mu", "k", "cp")
_FLUID_TABLE_1D_FIELDS = ("t_sat", "h_f", "h_g", "rho_f", "rho_g", "mu_f", "mu_g", "sigma")


@dataclass
class FluidTable2D:
    """Tabela 2D (P, h) + curvas 1D de saturação (P) para consulta O(1) em Numba/C++."""

    p_min: float
    p_max: float
    dp: float
    h_min: float
    h_max: float
    dh: float
    # Campos 2D (P, h): shape (n_p, n_h)
    rho: NDArray[np.float64]
    temp: NDArray[np.float64]
    mu: NDArray[np.float64]
    k: NDArray[np.float64]
    cp: NDArray[np.float64]
    # Curvas de saturação 1D (P): shape (n_p,)
    t_sat: NDArray[np.float64]     # [K]
    h_f: NDArray[np.float64]       # [J/kg]
    h_g: NDArray[np.float64]       # [J/kg]
    rho_f: NDArray[np.float64]     # [kg/m^3]
    rho_g: NDArray[np.float64]     # [kg/m^3]
    mu_f: NDArray[np.float64]      # [Pa.s]
    mu_g: NDArray[np.float64]      # [Pa.s]
    sigma: NDArray[np.float64]     # Tensão superficial [N/m]

    def save_npz(self, path: str | Path, *, compressed: bool = False) -> Path:
        """Serializa a tabela em formato binário `.npz` para carregamento rápido (< 5 ms)."""
        target = Path(path)
        if target.suffix.lower() != ".npz":
            target = target.with_suffix(".npz")
        target.parent.mkdir(parents=True, exist_ok=True)

        bounds = np.array(
            [self.p_min, self.p_max, self.dp, self.h_min, self.h_max, self.dh],
            dtype=np.float64,
        )
        tmp_path = target.with_name(
            f".{target.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.npz"
        )
        saver = np.savez_compressed if compressed else np.savez
        with tmp_path.open("wb") as fh:
            saver(
                fh,
                format_version=np.array([_FLUID_TABLE_FORMAT_VERSION], dtype=np.int32),
                bounds=bounds,
                rho=np.ascontiguousarray(self.rho, dtype=np.float64),
                temp=np.ascontiguousarray(self.temp, dtype=np.float64),
                mu=np.ascontiguousarray(self.mu, dtype=np.float64),
                k=np.ascontiguousarray(self.k, dtype=np.float64),
                cp=np.ascontiguousarray(self.cp, dtype=np.float64),
                t_sat=np.ascontiguousarray(self.t_sat, dtype=np.float64),
                h_f=np.ascontiguousarray(self.h_f, dtype=np.float64),
                h_g=np.ascontiguousarray(self.h_g, dtype=np.float64),
                rho_f=np.ascontiguousarray(self.rho_f, dtype=np.float64),
                rho_g=np.ascontiguousarray(self.rho_g, dtype=np.float64),
                mu_f=np.ascontiguousarray(self.mu_f, dtype=np.float64),
                mu_g=np.ascontiguousarray(self.mu_g, dtype=np.float64),
                sigma=np.ascontiguousarray(self.sigma, dtype=np.float64),
            )
        try:
            tmp_path.replace(target)
        except PermissionError:
            # No Windows, dois workers paralelos podem criar o mesmo cache simultaneamente.
            if target.exists():
                tmp_path.unlink(missing_ok=True)
            else:
                raise
        return target

    @classmethod
    def load_npz(cls, path: str | Path) -> FluidTable2D:
        """Carrega uma tabela termodinâmica binária `.npz` garantindo arrays float64 contíguos."""
        src = Path(path)
        if not src.exists():
            raise FileNotFoundError(f"Arquivo de tabela termodinâmica não encontrado: {src}")

        with np.load(src, allow_pickle=False) as data:
            if "format_version" not in data or "bounds" not in data:
                raise ValueError(f"Arquivo `.npz` inválido ou incompleto: {src}")

            version = int(np.asarray(data["format_version"]).ravel()[0])
            if version != _FLUID_TABLE_FORMAT_VERSION:
                raise ValueError(
                    f"Versão de formato FluidTable2D não suportada: {version} "
                    f"(esperado {_FLUID_TABLE_FORMAT_VERSION})."
                )

            bounds = np.asarray(data["bounds"], dtype=np.float64).ravel()
            if bounds.shape != (6,):
                raise ValueError(f"Metadados 'bounds' inválidos em {src}: shape {bounds.shape}.")

            missing = [
                k for k in (*_FLUID_TABLE_2D_FIELDS, *_FLUID_TABLE_1D_FIELDS) if k not in data
            ]
            if missing:
                raise ValueError(f"Campos ausentes em {src}: {', '.join(missing)}")

            arrays_2d = {
                k: np.ascontiguousarray(data[k], dtype=np.float64) for k in _FLUID_TABLE_2D_FIELDS
            }
            arrays_1d = {
                k: np.ascontiguousarray(data[k], dtype=np.float64) for k in _FLUID_TABLE_1D_FIELDS
            }

        shape_2d = arrays_2d["rho"].shape
        if len(shape_2d) != 2 or shape_2d[0] < 2 or shape_2d[1] < 2:
            raise ValueError(f"Shape 2D inválido para FluidTable2D: {shape_2d}.")
        for name, arr in arrays_2d.items():
            if arr.shape != shape_2d:
                raise ValueError(f"Campo 2D '{name}' tem shape {arr.shape}, esperado {shape_2d}.")
        for name, arr in arrays_1d.items():
            if arr.shape != (shape_2d[0],):
                raise ValueError(
                    f"Campo 1D '{name}' tem shape {arr.shape}, esperado ({shape_2d[0]},)."
                )

        return cls(
            p_min=float(bounds[0]),
            p_max=float(bounds[1]),
            dp=float(bounds[2]),
            h_min=float(bounds[3]),
            h_max=float(bounds[4]),
            dh=float(bounds[5]),
            **arrays_2d,
            **arrays_1d,
        )


@dataclass
class SubchannelState:
    """Campos termohidráulicos monofásicos e bifásicos em layout SoA."""

    # Shape: (n_z + 1, n_ch)
    pressure: NDArray[np.float64]
    enthalpy: NDArray[np.float64]
    mass_flow: NDArray[np.float64]
    density: NDArray[np.float64]
    temperature: NDArray[np.float64]
    quality_eq: NDArray[np.float64]     # Título termodinâmico de equilíbrio x_eq
    quality_flow: NDArray[np.float64]   # Título real de escoamento x >= 0
    void_fraction: NDArray[np.float64]  # Fração de vazio alpha in [0, 1]

    # Shape: (n_z + 1, n_gap)
    cross_flow: NDArray[np.float64]

    # Shape: (n_z, n_ch)
    linear_power: NDArray[np.float64]
    t_clad_outer: NDArray[np.float64]
    t_fuel_avg: NDArray[np.float64]
    chf: NDArray[np.float64]            # Fluxo crítico de calor efetivo [W/m^2]
    dnbr: NDArray[np.float64]           # Razão DNBR = q''_CHF,eff / q''_local
    f_chf_grid: NDArray[np.float64]     # Fator de espaçador aplicado ao CHF (F_s) [-]

    # Fatores de canal quente dos subcanais
    f_delta_h: NDArray[np.float64]      # Shape: (n_z + 1, n_ch) — F_dH(z_n, i) [-]
    f_q: NDArray[np.float64]            # Shape: (n_z, n_ch)     — F_Q(z_n, i) [-]
    f_radial: NDArray[np.float64]       # Shape: (n_ch,)         — F_R(i) [-]

    # Diagnósticos hidráulicos axiais (velocidade e perda de carga)
    axial_velocity: NDArray[np.float64]          # Shape: (n_z + 1, n_ch) — u(z_n, i) [m/s]
    pressure_drop_total: NDArray[np.float64]     # Shape: (n_z + 1, n_ch) — P_0 - P_n [Pa]
    pressure_drop_local: NDArray[np.float64]     # Shape: (n_z, n_ch)     — P_n - P_{n+1} [Pa]
    pressure_drop_friction: NDArray[np.float64]  # Shape: (n_z + 1, n_ch) — DeltaP_irr acum. [Pa]
    loss_coeff_local: NDArray[np.float64]        # Shape: (n_z, n_ch)     — K_loss local [-]
    loss_coeff_cum: NDArray[np.float64]          # Shape: (n_z + 1, n_ch) — K_loss acum. [-]
    k_grid_eff: NDArray[np.float64]              # Shape: (n_z, n_ch)     — K_grid efetivo [-]

    @classmethod
    def allocate(cls, n_z: int, n_ch: int, n_gap: int) -> SubchannelState:
        return cls(
            pressure=np.zeros((n_z + 1, n_ch), dtype=np.float64),
            enthalpy=np.zeros((n_z + 1, n_ch), dtype=np.float64),
            mass_flow=np.zeros((n_z + 1, n_ch), dtype=np.float64),
            density=np.zeros((n_z + 1, n_ch), dtype=np.float64),
            temperature=np.zeros((n_z + 1, n_ch), dtype=np.float64),
            quality_eq=np.zeros((n_z + 1, n_ch), dtype=np.float64),
            quality_flow=np.zeros((n_z + 1, n_ch), dtype=np.float64),
            void_fraction=np.zeros((n_z + 1, n_ch), dtype=np.float64),
            cross_flow=np.zeros((n_z + 1, n_gap), dtype=np.float64),
            linear_power=np.zeros((n_z, n_ch), dtype=np.float64),
            t_clad_outer=np.zeros((n_z, n_ch), dtype=np.float64),
            t_fuel_avg=np.zeros((n_z, n_ch), dtype=np.float64),
            chf=np.full((n_z, n_ch), np.inf, dtype=np.float64),
            dnbr=np.full((n_z, n_ch), np.inf, dtype=np.float64),
            f_chf_grid=np.ones((n_z, n_ch), dtype=np.float64),
            f_delta_h=np.ones((n_z + 1, n_ch), dtype=np.float64),
            f_q=np.zeros((n_z, n_ch), dtype=np.float64),
            f_radial=np.zeros(n_ch, dtype=np.float64),
            axial_velocity=np.zeros((n_z + 1, n_ch), dtype=np.float64),
            pressure_drop_total=np.zeros((n_z + 1, n_ch), dtype=np.float64),
            pressure_drop_local=np.zeros((n_z, n_ch), dtype=np.float64),
            pressure_drop_friction=np.zeros((n_z + 1, n_ch), dtype=np.float64),
            loss_coeff_local=np.zeros((n_z, n_ch), dtype=np.float64),
            loss_coeff_cum=np.zeros((n_z + 1, n_ch), dtype=np.float64),
            k_grid_eff=np.zeros((n_z, n_ch), dtype=np.float64),
        )

    def copy(self) -> SubchannelState:
        """Retorna cópia profunda e contígua de todos os campos SoA do estado."""
        return SubchannelState(
            pressure=np.ascontiguousarray(self.pressure, dtype=np.float64).copy(),
            enthalpy=np.ascontiguousarray(self.enthalpy, dtype=np.float64).copy(),
            mass_flow=np.ascontiguousarray(self.mass_flow, dtype=np.float64).copy(),
            density=np.ascontiguousarray(self.density, dtype=np.float64).copy(),
            temperature=np.ascontiguousarray(self.temperature, dtype=np.float64).copy(),
            quality_eq=np.ascontiguousarray(self.quality_eq, dtype=np.float64).copy(),
            quality_flow=np.ascontiguousarray(self.quality_flow, dtype=np.float64).copy(),
            void_fraction=np.ascontiguousarray(self.void_fraction, dtype=np.float64).copy(),
            cross_flow=np.ascontiguousarray(self.cross_flow, dtype=np.float64).copy(),
            linear_power=np.ascontiguousarray(self.linear_power, dtype=np.float64).copy(),
            t_clad_outer=np.ascontiguousarray(self.t_clad_outer, dtype=np.float64).copy(),
            t_fuel_avg=np.ascontiguousarray(self.t_fuel_avg, dtype=np.float64).copy(),
            chf=np.ascontiguousarray(self.chf, dtype=np.float64).copy(),
            dnbr=np.ascontiguousarray(self.dnbr, dtype=np.float64).copy(),
            f_chf_grid=np.ascontiguousarray(self.f_chf_grid, dtype=np.float64).copy(),
            f_delta_h=np.ascontiguousarray(self.f_delta_h, dtype=np.float64).copy(),
            f_q=np.ascontiguousarray(self.f_q, dtype=np.float64).copy(),
            f_radial=np.ascontiguousarray(self.f_radial, dtype=np.float64).copy(),
            axial_velocity=np.ascontiguousarray(self.axial_velocity, dtype=np.float64).copy(),
            pressure_drop_total=np.ascontiguousarray(self.pressure_drop_total, dtype=np.float64).copy(),
            pressure_drop_local=np.ascontiguousarray(self.pressure_drop_local, dtype=np.float64).copy(),
            pressure_drop_friction=np.ascontiguousarray(self.pressure_drop_friction, dtype=np.float64).copy(),
            loss_coeff_local=np.ascontiguousarray(self.loss_coeff_local, dtype=np.float64).copy(),
            loss_coeff_cum=np.ascontiguousarray(self.loss_coeff_cum, dtype=np.float64).copy(),
            k_grid_eff=np.ascontiguousarray(self.k_grid_eff, dtype=np.float64).copy(),
        )
