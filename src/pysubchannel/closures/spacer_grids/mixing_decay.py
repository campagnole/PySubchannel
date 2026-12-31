"""Post-grid turbulent mixing and secondary-flow axial decay models (`category="spacer_grid_mixing"`)."""

from __future__ import annotations

import math

from numba import njit

from pysubchannel.closures.registry import register_model


@register_model(
    category="spacer_grid_mixing",
    name="exponential",
    display_name="Standard Exponential",
    description="Single- or two-scale exponential post-grid mixing and swirl decay.",
    reference="Karoutas et al. (1995)",
    default=True,
)
@njit(cache=True)
def secondary_flow_decay_factor(
    dz_downstream: float,
    dh: float,
    decay_length_dh: float,
    near_weight: float = 0.0,
    decay_length_near_dh: float = 2.0,
) -> float:
    """Dimensionless axial decay factor in `(0, 1]` for post-grid secondary flow.

    Supports single-exponential decay (*swirl-dominated* default, e.g., Karoutas et al., 1995 AS)
    and two-scale decay (fast near-field + persistent far-field vortex).
    """
    if dz_downstream <= 0.0 or dh <= 0.0:
        return 1.0
    z_dh = dz_downstream / dh
    l_far = max(decay_length_dh, 1.0e-6)
    f_far = math.exp(-z_dh / l_far)
    w_near = min(max(near_weight, 0.0), 1.0)
    if w_near > 0.0:
        l_near = max(decay_length_near_dh, 1.0e-6)
        f_near = math.exp(-z_dh / l_near)
        return w_near * f_near + (1.0 - w_near) * f_far
    return f_far


@register_model(
    category="spacer_grid_mixing",
    name="yang_chung_1996",
    display_name="Yang & Chung (1996b)",
    description="Shifted exponential post-grid turbulent mixing ratio w'/w'_0 = 1 + A * exp(-B*(z/Dh + z0)).",
    reference="Yang & Chung (1996b), J. Korean Nucl. Soc. 28(1):56–71",
)
@njit(cache=True)
def yang_chung_mixing_ratio(
    dz_downstream: float,
    dh: float,
    amplitude: float = 3.97558,
    decay_rate: float = 0.387,
    z_offset_dh: float = 0.57,
) -> float:
    """Post-grid turbulent mixing ratio `w' / w'_0` of Yang & Chung (1996b)."""
    if dz_downstream < 0.0 or dh <= 0.0:
        return 1.0
    z_dh = dz_downstream / dh
    return 1.0 + amplitude * math.exp(-decay_rate * (z_dh + z_offset_dh))


@njit(cache=True)
def angle_dependent_sfi_params(
    vane_angle_deg: float,
    eps_struct: float,
    has_vanes: bool,
) -> tuple[float, float]:
    """Geometry- and angle-dependent post-grid swirl/mixing parameters `(sfi0, k_decay_per_dh)`.

    Based on Tas-Koehler et al. (2020) / Navarro & Santos (2009) / Busco-Xiong (2018/2020):
      - No-vane structural grids (`has_vanes=False` or angle <= 0.1 deg): fast structural
        wake decay `k_dec = 0.29 / D_h` (lambda ~ 3.45 D_h) and small baseline `sfi0 = 0.045`.
      - Mixing-vane grids (`has_vanes=True` and angle > 0.1 deg): angle-dependent swirl
        intensity and persistence decay `k_dec(phi) = 0.092 + 0.0030 * (phi - 15)`.
    """
    _ = eps_struct
    if (not has_vanes) or vane_angle_deg <= 0.1:
        return 0.045, 0.29
    ang = min(max(vane_angle_deg, 0.0), 60.0)
    phi = math.radians(ang)
    sep = max(0.0, (ang - 33.0) / 7.0)
    sfi0 = 0.12 + 0.48 * math.sin(phi) - 0.08 * sep * sep
    sfi0 = min(max(sfi0, 0.14), 0.44)
    k_dec = max(0.03, 0.092 + 0.0030 * (ang - 15.0))
    return sfi0, k_dec


@register_model(
    category="spacer_grid_mixing",
    name="angle_dependent",
    display_name="Angle-Dependent (Tas-Koehler / No-Vane)",
    description="Vane-angle-dependent post-grid swirl decay (Tas-Koehler 2020 / Navarro & Santos 2009 / No-Vane).",
    reference="Tas-Koehler et al. (2020); Navarro & Santos (2009)",
)
@njit(cache=True)
def angle_dependent_mixing_decay(
    dz_downstream: float,
    dh: float,
    vane_angle_deg: float,
    eps_struct: float = 0.22,
    has_vanes_flag: float = 1.0,
) -> float:
    """Dimensionless axial decay factor using `angle_dependent_sfi_params`."""
    if dz_downstream <= 0.0 or dh <= 0.0:
        return 1.0
    _sfi0, k_dec = angle_dependent_sfi_params(vane_angle_deg, eps_struct, has_vanes_flag > 0.5)
    return math.exp(-k_dec * (dz_downstream / dh))
