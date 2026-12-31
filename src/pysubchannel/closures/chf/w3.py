"""Westinghouse W-3 CHF correlation (Tong, 1967) with Tong (1972) spacer factor F_s."""

from __future__ import annotations

import math

from numba import njit

from pysubchannel.closures.registry import register_model


@njit(cache=True)
def w3_spacer_factor_tong(mass_flux: float, tdc_eff: float) -> float:
    """Tong (1972) spacer factor F_s applied to Westinghouse W-3 CHF (SI units)."""
    if tdc_eff <= 0.0:
        return 1.0
    g_m = abs(mass_flux) * 737.3381e-6
    return 1.0 + 0.03 * g_m * ((tdc_eff / 0.019) ** 0.35)


@njit(cache=True)
def chf_westinghouse_w3_si(
    pressure: float,
    mass_flux: float,
    x_eq: float,
    dh: float,
    h_f: float,
    h_in: float,
) -> float:
    """Critical Heat Flux (CHF) [W/m^2] using the Westinghouse W-3 correlation (Tong, 1967)."""
    p_psia = pressure * 1.450377377e-4
    g_m = abs(mass_flux) * 737.3381e-6
    de_in = dh * 39.37007874
    dh_sub_in = max(h_f - h_in, 0.0) * 4.29922614e-4

    xe = min(max(x_eq, -0.25), 0.30)

    term1 = (2.022 - 0.0004302 * p_psia) + (0.1722 - 0.0000984 * p_psia) * math.exp(
        (18.177 - 0.004129 * p_psia) * xe
    )
    term2 = (0.1484 - 1.596 * xe + 0.1729 * xe * abs(xe)) * g_m + 1.037
    term3 = 1.157 - 0.869 * xe
    term4 = 0.2664 + 0.8357 * math.exp(-3.151 * de_in)
    term5 = 0.8258 + 0.000794 * dh_sub_in

    q_chf_mb = term1 * term2 * term3 * term4 * term5
    q_chf_si = q_chf_mb * 3.15459075e6
    return max(q_chf_si, 1.0e4)


@register_model(
    category="chf",
    name="w3",
    display_name="Westinghouse W-3 (Tong, 1967)",
    description="Classic PWR DNB correlation with Tong (1972) spacer-grid factor F_s.",
    reference="Tong (1967), J. Nucl. Energy 21:241–248",
)
@njit(cache=True)
def chf_w3_kernel(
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
    """Unified CHF kernel wrapper for Westinghouse W-3 + Tong F_s returning `(q_chf_eff, f_s)`."""
    _ = (x_in, q_flux, is_cold_wall, y_axial, grid_loss_k, use_grid_factor)
    f_s = f_chf_override if f_chf_override > 0.0 else w3_spacer_factor_tong(mass_flux, tdc_eff)
    q_chf = chf_westinghouse_w3_si(pressure, mass_flux, x_eq, dh, h_f, h_in) * f_s
    return q_chf, f_s
