from __future__ import annotations

from pathlib import Path

import numpy as np
from numba import njit

from pysubchannel.core.state import FluidTable2D


@njit(cache=True)
def interp_1d(table: np.ndarray, p: float, p_min: float, dp: float) -> float:
    """O(1) linear interpolation for 1D saturation curves as a function of P."""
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
    """O(1) bilinear interpolation with safe clamping inside the thermodynamic table."""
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
    """Save a `FluidTable2D` to a binary `.npz` file."""
    return table.save_npz(path, compressed=compressed)


def load_fluid_table(path: str | Path) -> FluidTable2D:
    """Load a `FluidTable2D` from a binary `.npz` file."""
    return FluidTable2D.load_npz(path)


def enthalpy_from_pt(fluid: FluidTable2D, pressure_pa: float, temp_k: float) -> float:
    """Invert T(P, h) on `FluidTable2D` to obtain the liquid enthalpy `h` [J/kg]."""
    n_p, n_h = fluid.temp.shape
    h_grid = fluid.h_min + np.arange(n_h, dtype=np.float64) * fluid.dh
    fp = (pressure_pa - fluid.p_min) / fluid.dp
    ip = int(np.clip(np.floor(fp), 0, n_p - 2))
    tp = float(np.clip(fp - ip, 0.0, 1.0))

    t_row = (1.0 - tp) * fluid.temp[ip, :] + tp * fluid.temp[ip + 1, :]
    h_f = (1.0 - tp) * float(fluid.h_f[ip]) + tp * float(fluid.h_f[ip + 1])

    # Restrict inversion to the strictly subcooled/monotonic branch (h <= h_f)
    valid = h_grid <= h_f + 1.0e-6
    t_sub = t_row[valid]
    h_sub = h_grid[valid]
    if t_sub.size < 2:
        t_sub = t_row
        h_sub = h_grid

    return float(np.interp(temp_k, t_sub, h_sub))


COOLANT_COOLPROP_SPECS: dict[str, tuple[str, bool]] = {
    "light_water": ("IF97::Water", False),
    "heavy_water": ("HEOS::HeavyWater", False),
    "helium": ("HEOS::Helium", True),
    "co2": ("HEOS::CarbonDioxide", True),
    "nitrogen": ("HEOS::Nitrogen", True),
    "air": ("HEOS::Air", True),
    "ammonia": ("HEOS::Ammonia", True),
}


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
    coolant: str = "light_water",
) -> FluidTable2D:
    """Load a cached CoolProp `.npz` table (without CoolProp) or build and persist it once."""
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
        coolant=coolant,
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
    coolant: str = "light_water",
) -> FluidTable2D:
    """Generate a 2D (P, h) table + 1D saturation curves via CoolProp (`IF97::Water`, `HEOS::HeavyWater`, or single-phase fluid)."""
    try:
        from CoolProp.CoolProp import PropsSI
    except ImportError as exc:
        raise ImportError(
            "CoolProp not found. Install it with `pip install CoolProp` or use "
            "`build_analytic_pwr_table()` for didactic tests."
        ) from exc

    coolant_key = coolant.strip().lower()
    if coolant_key not in COOLANT_COOLPROP_SPECS:
        raise ValueError(
            f"Unsupported CoolProp coolant '{coolant}'. Supported: {sorted(COOLANT_COOLPROP_SPECS)}."
        )
    fluid_backend, single_phase_only = COOLANT_COOLPROP_SPECS[coolant_key]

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
        if single_phase_only:
            for ih, h in enumerate(h_grid):
                rho[ip, ih] = PropsSI("D", "P", p, "H", h, fluid_backend)
                temp[ip, ih] = PropsSI("T", "P", p, "H", h, fluid_backend)
                mu[ip, ih] = PropsSI("V", "P", p, "H", h, fluid_backend)
                k[ip, ih] = PropsSI("L", "P", p, "H", h, fluid_backend)
                cp[ip, ih] = PropsSI("C", "P", p, "H", h, fluid_backend)
            # Single-phase sentinel saturation bounds strictly above the enthalpy/temperature grid
            t_sat[ip] = float(np.max(temp[ip, :])) + 1000.0
            h_f[ip] = float(h_max) + 1.0e6
            h_g[ip] = float(h_max) + 2.0e6
            rho_f[ip] = float(np.min(rho[ip, :]))
            rho_g[ip] = max(0.1 * rho_f[ip], 1.0e-3)
            mu_f[ip] = float(np.min(mu[ip, :]))
            mu_g[ip] = mu_f[ip]
            sigma[ip] = 1.0e-2
        else:
            t_sat[ip] = PropsSI("T", "P", p, "Q", 0.0, fluid_backend)
            h_f[ip] = PropsSI("H", "P", p, "Q", 0.0, fluid_backend)
            h_g[ip] = PropsSI("H", "P", p, "Q", 1.0, fluid_backend)
            rho_f[ip] = PropsSI("D", "P", p, "Q", 0.0, fluid_backend)
            rho_g[ip] = PropsSI("D", "P", p, "Q", 1.0, fluid_backend)
            mu_f[ip] = PropsSI("V", "P", p, "Q", 0.0, fluid_backend)
            mu_g[ip] = PropsSI("V", "P", p, "Q", 1.0, fluid_backend)
            sigma[ip] = PropsSI("I", "P", p, "Q", 0.0, fluid_backend)

            # Saturated liquid properties for smooth clamping in the 2D table when h >= h_f
            k_f = PropsSI("L", "P", p, "Q", 0.0, fluid_backend)
            cp_f = PropsSI("C", "P", p, "Q", 0.0, fluid_backend)

            for ih, h in enumerate(h_grid):
                if h < h_f[ip] - 500.0:
                    rho[ip, ih] = PropsSI("D", "P", p, "H", h, fluid_backend)
                    temp[ip, ih] = PropsSI("T", "P", p, "H", h, fluid_backend)
                    mu[ip, ih] = PropsSI("V", "P", p, "H", h, fluid_backend)
                    k[ip, ih] = PropsSI("L", "P", p, "H", h, fluid_backend)
                    cp[ip, ih] = PropsSI("C", "P", p, "H", h, fluid_backend)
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
    """Smooth synthetic table calibrated for PWR water (~14-17 MPa) including saturation curves.

    If `constant_properties=True`, produces an incompressible fluid with fixed properties
    for exact validation against 1D analytical solutions.
    """
    p_grid = np.linspace(p_min, p_max, n_p, dtype=np.float64)
    h_grid = np.linspace(h_min, h_max, n_h, dtype=np.float64)
    P, H = np.meshgrid(p_grid, h_grid, indexing="ij")

    # Typical PWR reference point: P_ref = 15.5 MPa
    p_ref = 15.5e6
    h_ref = 1.38e6
    t_ref = 580.0
    cp_ref = 5600.0

    # 1D saturation curves calibrated over 12-17.5 MPa around 15.5 MPa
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
        # Clamp liquid properties at h_f(P) to avoid temperatures > T_sat in the 2D table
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
