"""EPRI-1 / Columbia Critical Heat Flux (CHF) correlation (Reddy & Fighetti, 1983)."""

from __future__ import annotations

from numba import njit

from pysubchannel.closures.base import ParameterSpec
from pysubchannel.closures.registry import register_model


@njit(cache=True)
def chf_epri_si(
    pressure: float,
    mass_flux: float,
    x_eq: float,
    x_in: float,
    q_flux: float,
    is_cold_wall: bool = False,
    y_axial: float = 1.0,
    grid_loss_k: float = 1.0,
) -> float:
    """Critical Heat Flux (CHF) [W/m^2] via EPRI-1 / Columbia (Reddy & Fighetti, 1983).

    Strictly SI signature (`Pa`, `kg/(m^2.s)`, `-`, `-`, `W/m^2` -> `W/m^2`),
    with imperial conversions encapsulated internally. Nominal range:
    P in [1.38, 16.9] MPa, G in [271, 5560] kg/(m^2.s), x_eq in [-0.25, 0.75].
    """
    p_crit_pa = 22.120e6  # 3208.2 psia (EPRI-NP-2609)
    p_r = min(max(pressure / p_crit_pa, 0.01), 0.99)
    g_m = max(abs(mass_flux) * 737.3381e-6, 0.05)  # Mlbm/(hr.ft^2)
    q_m = q_flux / 3.15459075e6  # MBtu/(hr.ft^2)

    p1 = 0.5328
    p2 = 0.1212
    p3 = 1.6151
    p4 = 1.4066
    p5 = -0.3040
    p6 = 0.4843
    p7 = -0.3285
    p8 = -2.0749

    a_val = p1 * (p_r ** p2) * (g_m ** (p5 + p7 * p_r))
    c_val = p3 * (p_r ** p4) * (g_m ** (p6 + p8 * p_r))

    if is_cold_wall:
        g_pow = g_m ** 0.1
        f_a = g_pow
        f_c = 1.183 * g_pow
    else:
        f_a = 1.0
        f_c = 1.0

    f_g = min(max(1.3 - 0.3 * grid_loss_k, 0.55), 1.30)
    c_nu = max(0.25, 1.0 + (y_axial - 1.0) / (1.0 + g_m))
    c_eff = max(c_val * f_c * f_g * c_nu, 1e-6)

    if q_m > 1e-6:
        denom = c_eff + (x_eq - x_in) / q_m
        if denom > 1e-6:
            q_chf_m = (a_val * f_a - x_in) / denom
        else:
            q_chf_m = max(a_val * f_a - x_eq, 0.0) / c_eff
    else:
        q_chf_m = max(a_val * f_a - x_eq, 0.0) / c_eff

    return max(q_chf_m * 3.15459075e6, 1.0e4)


@register_model(
    category="chf",
    name="epri",
    display_name="EPRI-1 / Columbia (1983)",
    description="Wide-range PWR/BWR subchannel CHF correlation (P in 1.38–16.9 MPa).",
    reference="Reddy & Fighetti (1983), EPRI-NP-2609",
    params_schema=(
        ParameterSpec(
            name="epri_cold_wall",
            type="bool",
            default=False,
            unit="-",
            description="Apply cold-wall factors (F_A, F_C) in channels with unheated walls",
        ),
        ParameterSpec(
            name="epri_grid_factor",
            type="bool",
            default=False,
            unit="-",
            description="Apply explicit spacer-grid factor F_g = 1.3 - 0.3 * K_g",
        ),
    ),
    default=True,
)
@njit(cache=True)
def chf_epri_kernel(
    pressure: float,
    mass_flux: float,
    x_eq: float,
    x_in: float,
    dh: float,
    h_f: float,
    h_in: float,
    q_flux: float,
    is_cold_wall: bool,
    y_axial: float,
    grid_loss_k: float,
    use_grid_factor: bool,
    tdc_eff: float,
    f_chf_override: float,
) -> tuple[float, float]:
    """Unified CHF kernel wrapper for EPRI-1 / Columbia returning `(q_chf_eff, f_s)`."""
    _ = (dh, h_f, h_in, tdc_eff)
    k_fg = grid_loss_k if use_grid_factor else 1.0
    q_chf_base = chf_epri_si(
        pressure, mass_flux, x_eq, x_in, q_flux, is_cold_wall, y_axial, k_fg
    )
    if f_chf_override > 0.0:
        return q_chf_base * f_chf_override, f_chf_override
    f_g = min(max(1.3 - 0.3 * k_fg, 0.55), 1.30)
    f_s = 1.0 / f_g if use_grid_factor else 1.0
    return q_chf_base, f_s
