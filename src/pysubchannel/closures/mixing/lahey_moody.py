"""Lahey & Moody (1977) Equal-Mass Void-Drift (EMVD) enthalpy offset."""

from __future__ import annotations

from numba import njit

from pysubchannel.closures.base import ParameterSpec
from pysubchannel.closures.registry import register_model


@register_model(
    category="void_drift",
    name="lahey_moody",
    display_name="Lahey & Moody (1977) EMVD",
    description="Preferential void-drift enthalpy offset proportional to mass-flux difference.",
    reference="Lahey & Moody (1977)",
    params_schema=(
        ParameterSpec(
            name="void_drift_km",
            type="float",
            default=1.4,
            unit="-",
            min_val=0.0,
            max_val=10.0,
            description="Empirical void-drift proportionality constant K_M",
        ),
    ),
)
@njit(cache=True)
def lahey_moody_emvd_enthalpy_offset(
    alpha_i: float,
    alpha_j: float,
    g_i: float,
    g_j: float,
    h_i: float,
    h_j: float,
    rho_f: float,
    rho_g: float,
    h_fg: float,
    k_m: float = 1.4,
) -> float:
    """Equilibrium enthalpy offset Delta h_eq^VD [J/kg] (EMVD — Lahey & Moody, 1977).

    Maps the equilibrium void-fraction offset (alpha_i - alpha_j)_eq into bounded
    saturated qualities x(alpha_eq) in [0, 1] (with smooth attenuation in the annular
    regime alpha_bar > 0.75), ensuring |Delta h_eq^VD| <= h_fg, exact antisymmetry in
    (i <-> j), and reduction to zero in single-phase (alpha_bar = 0) or pure vapor (alpha_bar = 1).
    """
    alpha_bar = 0.5 * (alpha_i + alpha_j)
    if alpha_bar <= 0.0 or alpha_bar >= 1.0 or k_m <= 0.0 or h_fg <= 1e-6:
        return 0.0

    g_bar = 0.5 * (abs(g_i) + abs(g_j))
    if g_bar <= 1e-9:
        return 0.0

    f_ann = 1.0 if alpha_bar <= 0.75 else (1.0 - alpha_bar) / 0.25
    dalpha_eq = f_ann * k_m * alpha_bar * ((g_i - g_j) / g_bar)
    a_eq_i = min(1.0, max(0.0, alpha_bar + 0.5 * dalpha_eq))
    a_eq_j = min(1.0, max(0.0, alpha_bar - 0.5 * dalpha_eq))

    rho_f_s = max(rho_f, 1e-6)
    rho_g_s = max(rho_g, 1e-6)
    x_eq_i = (a_eq_i * rho_g_s) / (a_eq_i * rho_g_s + (1.0 - a_eq_i) * rho_f_s)
    x_eq_j = (a_eq_j * rho_g_s) / (a_eq_j * rho_g_s + (1.0 - a_eq_j) * rho_f_s)
    dh_eq = h_fg * (x_eq_i - x_eq_j)

    if dh_eq > 0.0 and alpha_j <= 0.0:
        dh_lim = max(h_i - h_j, 0.0)
        if dh_eq > dh_lim:
            dh_eq = dh_lim
    elif dh_eq < 0.0 and alpha_i <= 0.0:
        dh_lim = min(h_i - h_j, 0.0)
        if dh_eq < dh_lim:
            dh_eq = dh_lim

    return dh_eq
