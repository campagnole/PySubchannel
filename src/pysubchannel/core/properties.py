from __future__ import annotations

from pathlib import Path

import numpy as np
from numba import njit

from pysubchannel.core.state import FluidTable2D


@njit(cache=True)
def interp_1d(table: np.ndarray, p: float, p_min: float, dp: float) -> float:
    """Interpolação linear O(1) para curvas de saturação 1D em função de P."""
    n = table.shape[0]
    fp = (p - p_min) / dp
    ip = int(np.floor(fp))
    ip = max(0, min(ip, n - 2))
    tp = min(1.0, max(0.0, fp - ip))
    return (1.0 - tp) * table[ip] + tp * table[ip + 1]


@njit(cache=True)
def interp_bilinear(
    table: np.ndarray,
    p: float,
    h: float,
    p_min: float,
    dp: float,
    h_min: float,
    dh: float,
) -> float:
    """Interpolação bilinear O(1) com clamping seguro dentro da tabela termodinâmica."""
    n_p, n_h = table.shape
    fp = (p - p_min) / dp
    fh = (h - h_min) / dh

    ip = int(np.floor(fp))
    ih = int(np.floor(fh))
    ip = max(0, min(ip, n_p - 2))
    ih = max(0, min(ih, n_h - 2))

    tp = min(1.0, max(0.0, fp - ip))
    th = min(1.0, max(0.0, fh - ih))

    return (
        (1.0 - tp) * (1.0 - th) * table[ip, ih]
        + tp * (1.0 - th) * table[ip + 1, ih]
        + (1.0 - tp) * th * table[ip, ih + 1]
        + tp * th * table[ip + 1, ih + 1]
    )


def save_fluid_table(
    table: FluidTable2D,
    path: str | Path,
    *,
    compressed: bool = False,
) -> Path:
    """Salva uma `FluidTable2D` em arquivo binário `.npz`."""
    return table.save_npz(path, compressed=compressed)


def load_fluid_table(path: str | Path) -> FluidTable2D:
    """Carrega uma `FluidTable2D` a partir de arquivo binário `.npz`."""
    return FluidTable2D.load_npz(path)


def enthalpy_from_pt(fluid: FluidTable2D, pressure_pa: float, temp_k: float) -> float:
    """Inverte T(P, h) na `FluidTable2D` para obter a entalpia de líquido `h` [J/kg]."""
    n_p, n_h = fluid.temp.shape
    h_grid = fluid.h_min + np.arange(n_h, dtype=np.float64) * fluid.dh
    fp = (pressure_pa - fluid.p_min) / fluid.dp
    ip = int(np.clip(np.floor(fp), 0, n_p - 2))
    tp = float(np.clip(fp - ip, 0.0, 1.0))

    t_row = (1.0 - tp) * fluid.temp[ip, :] + tp * fluid.temp[ip + 1, :]
    h_f = (1.0 - tp) * float(fluid.h_f[ip]) + tp * float(fluid.h_f[ip + 1])

    # Restringe a inversão ao ramo estritamente sub-resfriado/monotônico (h <= h_f)
    valid = h_grid <= h_f + 1.0e-6
    t_sub = t_row[valid]
    h_sub = h_grid[valid]
    if t_sub.size < 2:
        t_sub = t_row
        h_sub = h_grid

    return float(np.interp(temp_k, t_sub, h_sub))


def build_or_load_iapws_table(
    cache_path: str | Path,
    *,
    p_min: float = 12.0e6,
    p_max: float = 17.5e6,
    n_p: int = 30,
    h_min: float = 1.05e6,
    h_max: float = 2.70e6,
    n_h: int = 166,
    force_rebuild: bool = False,
) -> FluidTable2D:
    """Carrega tabela IAPWS-IF97 em cache `.npz` (sem CoolProp) ou constrói e persiste uma vez."""
    path = Path(cache_path)
    if path.suffix.lower() != ".npz":
        path = path.with_suffix(".npz")
    if path.exists() and not force_rebuild:
        return FluidTable2D.load_npz(path)

    table = build_iapws_table(
        p_min=p_min,
        p_max=p_max,
        n_p=n_p,
        h_min=h_min,
        h_max=h_max,
        n_h=n_h,
    )
    table.save_npz(path)
    return table


def build_iapws_table(
    p_min: float = 12.0e6,
    p_max: float = 17.5e6,
    n_p: int = 30,
    h_min: float = 1.05e6,
    h_max: float = 2.70e6,
    n_h: int = 166,
) -> FluidTable2D:
    """Gera tabela 2D (P, h) + curvas 1D de saturação via CoolProp (IAPWS-IF97)."""
    try:
        from CoolProp.CoolProp import PropsSI
    except ImportError as exc:
        raise ImportError(
            "CoolProp não encontrado. Instale com `pip install CoolProp` ou use "
            "`build_analytic_pwr_table()` para testes didáticos."
        ) from exc

    p_grid = np.linspace(p_min, p_max, n_p, dtype=np.float64)
    h_grid = np.linspace(h_min, h_max, n_h, dtype=np.float64)

    rho = np.empty((n_p, n_h), dtype=np.float64)
    temp = np.empty((n_p, n_h), dtype=np.float64)
    mu = np.empty((n_p, n_h), dtype=np.float64)
    k = np.empty((n_p, n_h), dtype=np.float64)
    cp = np.empty((n_p, n_h), dtype=np.float64)

    t_sat = np.empty(n_p, dtype=np.float64)
    h_f = np.empty(n_p, dtype=np.float64)
    h_g = np.empty(n_p, dtype=np.float64)
    rho_f = np.empty(n_p, dtype=np.float64)
    rho_g = np.empty(n_p, dtype=np.float64)
    mu_f = np.empty(n_p, dtype=np.float64)
    mu_g = np.empty(n_p, dtype=np.float64)
    sigma = np.empty(n_p, dtype=np.float64)

    for ip, p in enumerate(p_grid):
        t_sat[ip] = PropsSI("T", "P", p, "Q", 0.0, "IF97::Water")
        h_f[ip] = PropsSI("H", "P", p, "Q", 0.0, "IF97::Water")
        h_g[ip] = PropsSI("H", "P", p, "Q", 1.0, "IF97::Water")
        rho_f[ip] = PropsSI("D", "P", p, "Q", 0.0, "IF97::Water")
        rho_g[ip] = PropsSI("D", "P", p, "Q", 1.0, "IF97::Water")
        mu_f[ip] = PropsSI("V", "P", p, "Q", 0.0, "IF97::Water")
        mu_g[ip] = PropsSI("V", "P", p, "Q", 1.0, "IF97::Water")
        sigma[ip] = PropsSI("I", "P", p, "Q", 0.0, "IF97::Water")

        # Propriedades de líquido saturado para clamping suave na tabela 2D quando h >= h_f
        k_f = PropsSI("L", "P", p, "Q", 0.0, "IF97::Water")
        cp_f = PropsSI("C", "P", p, "Q", 0.0, "IF97::Water")

        for ih, h in enumerate(h_grid):
            if h < h_f[ip] - 500.0:
                rho[ip, ih] = PropsSI("D", "P", p, "H", h, "IF97::Water")
                temp[ip, ih] = PropsSI("T", "P", p, "H", h, "IF97::Water")
                mu[ip, ih] = PropsSI("V", "P", p, "H", h, "IF97::Water")
                k[ip, ih] = PropsSI("L", "P", p, "H", h, "IF97::Water")
                cp[ip, ih] = PropsSI("C", "P", p, "H", h, "IF97::Water")
            else:
                rho[ip, ih] = rho_f[ip]
                temp[ip, ih] = t_sat[ip]
                mu[ip, ih] = mu_f[ip]
                k[ip, ih] = k_f
                cp[ip, ih] = cp_f

    return FluidTable2D(
        p_min=p_min,
        p_max=p_max,
        dp=float(p_grid[1] - p_grid[0]),
        h_min=h_min,
        h_max=h_max,
        dh=float(h_grid[1] - h_grid[0]),
        rho=rho,
        temp=temp,
        mu=mu,
        k=k,
        cp=cp,
        t_sat=t_sat,
        h_f=h_f,
        h_g=h_g,
        rho_f=rho_f,
        rho_g=rho_g,
        mu_f=mu_f,
        mu_g=mu_g,
        sigma=sigma,
    )


def build_analytic_pwr_table(
    p_min: float = 12.0e6,
    p_max: float = 17.5e6,
    n_p: int = 24,
    h_min: float = 1.05e6,
    h_max: float = 2.70e6,
    n_h: int = 132,
    constant_properties: bool = False,
) -> FluidTable2D:
    """Tabela sintética suave calibrada em água PWR (~14-17 MPa) incluindo curvas de saturação.

    Se `constant_properties=True`, produz fluido incompressível de propriedades fixas
    para validação exata contra soluções analíticas 1D.
    """
    p_grid = np.linspace(p_min, p_max, n_p, dtype=np.float64)
    h_grid = np.linspace(h_min, h_max, n_h, dtype=np.float64)
    P, H = np.meshgrid(p_grid, h_grid, indexing="ij")

    # Ponto de referência PWR típico: P_ref = 15.5 MPa
    p_ref = 15.5e6
    h_ref = 1.38e6
    t_ref = 580.0
    cp_ref = 5600.0

    # Curvas de saturação 1D calibradas na faixa 12-17.5 MPa em torno de 15.5 MPa
    dp_mpa = (p_grid - p_ref) * 1.0e-6
    t_sat = 617.95 + 5.15 * dp_mpa - 0.12 * (dp_mpa ** 2)
    h_f = 1.630e6 + 0.047e6 * dp_mpa + 0.002e6 * (dp_mpa ** 2)
    h_g = 2.596e6 - 0.055e6 * dp_mpa - 0.005e6 * (dp_mpa ** 2)
    rho_f = np.maximum(594.0 - 21.5 * dp_mpa - 1.2 * (dp_mpa ** 2), 350.0)
    rho_g = np.maximum(101.9 + 11.8 * dp_mpa + 0.6 * (dp_mpa ** 2), 40.0)
    mu_f = np.maximum(6.85e-5 - 2.4e-6 * dp_mpa, 4.0e-5)
    mu_g = np.maximum(2.30e-5 + 1.0e-6 * dp_mpa, 1.5e-5)
    sigma = np.maximum(4.60e-3 - 1.05e-3 * dp_mpa, 0.5e-3)

    if constant_properties:
        rho = np.full_like(P, 710.0)
        temp = t_ref + (H - h_ref) / cp_ref
        mu = np.full_like(P, 8.6e-5)
        k = np.full_like(P, 0.54)
        cp = np.full_like(P, cp_ref)
    else:
        dp_rel = P - p_ref
        # Clampa propriedades líquidas em h_f(P) para evitar temperaturas > T_sat na tabela 2D
        h_eff = np.minimum(H, h_f[:, None])
        dh_eff = h_eff - h_ref
        temp = np.minimum(t_ref + dh_eff / cp_ref, t_sat[:, None])
        rho = np.maximum(710.0 - 4.5e-4 * dh_eff + 1.4e-6 * dp_rel, rho_f[:, None])
        mu = np.maximum(8.6e-5 * np.exp(-1.2e-6 * dh_eff), mu_f[:, None])
        k = np.maximum(0.54 - 2.0e-7 * dh_eff, 0.42)
        cp = np.clip(cp_ref + 4.0e-3 * dh_eff, 4500.0, 9500.0)

    return FluidTable2D(
        p_min=p_min,
        p_max=p_max,
        dp=float(p_grid[1] - p_grid[0]),
        h_min=h_min,
        h_max=h_max,
        dh=float(h_grid[1] - h_grid[0]),
        rho=rho,
        temp=temp,
        mu=mu,
        k=k,
        cp=cp,
        t_sat=t_sat,
        h_f=h_f,
        h_g=h_g,
        rho_f=rho_f,
        rho_g=rho_g,
        mu_f=mu_f,
        mu_g=mu_g,
        sigma=sigma,
    )
