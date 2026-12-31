"""Müller-Steinhagen & Heck (1986) two-phase wall friction multiplier phi_lo^2."""

from __future__ import annotations

from numba import njit

from pysubchannel.closures.registry import register_model


@register_model(
    category="two_phase_friction",
    name="muller_steinhagen_heck",
    display_name="Müller-Steinhagen & Heck (1986)",
    description="Liquid-only two-phase wall friction multiplier phi_lo^2 across full quality range [0, 1].",
    reference="Müller-Steinhagen & Heck (1986), Chem. Eng. Process. 20(6):297–308",
    default=True,
)
@njit(cache=True)
def phi2_muller_steinhagen_heck(
    x: float,
    mass_flux: float,
    dh: float,
    rho_f: float,
    rho_g: float,
    mu_f: float,
    mu_g: float,
) -> float:
    """Two-phase friction multiplier phi_lo^2 of Müller-Steinhagen & Heck (1986)."""
    if x <= 0.0:
        return 1.0

    g_abs = max(abs(mass_flux), 1e-6)
    re_lo = g_abs * dh / max(mu_f, 1e-12)
    re_go = g_abs * dh / max(mu_g, 1e-12)

    f_lo = 64.0 / max(re_lo, 1.0) if re_lo < 2300.0 else 0.184 * (re_lo ** -0.2)
    f_go = 64.0 / max(re_go, 1.0) if re_go < 2300.0 else 0.184 * (re_go ** -0.2)

    ratio_b_a = (f_go * rho_f) / max(f_lo * rho_g, 1e-12)
    if x >= 1.0:
        return ratio_b_a

    return (1.0 + 2.0 * (ratio_b_a - 1.0) * x) * ((1.0 - x) ** (1.0 / 3.0)) + ratio_b_a * (x ** 3)
