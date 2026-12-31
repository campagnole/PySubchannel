"""Template for adding a new CHF / DNB correlation (`category="chf"`)."""

from __future__ import annotations

from numba import njit

from pysubchannel.closures.registry import register_model


@register_model(
    category="chf",
    name="my_chf_model",
    display_name="My CHF Correlation (Year)",
    description="Critical heat flux correlation returning (q''_CHF [W/m^2], f_chf_grid [-]).",
    reference="Author et al. (Year)",
)
@njit(cache=True)
def my_chf_kernel(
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
    """Return `(q_chf_eff [W/m^2], f_chf_grid [-])` in strict SI."""
    _ = (pressure, mass_flux, x_eq, x_in, dh, h_f, h_in, q_flux, is_cold_wall, y_axial, grid_loss_k, use_grid_factor, tdc_eff)
    f_s = f_chf_override if f_chf_override > 0.0 else 1.0
    return 2.5e6 * f_s, f_s
