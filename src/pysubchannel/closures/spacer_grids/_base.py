"""Canonical signature contracts for spacer-grid closures (`closures/spacer_grids/`).

1. Spacer-grid pressure-loss models (`category="spacer_grid_loss"`):
   Both static (`re_dependent=False`) and Re-dependent (`re_dependent=True`) models
   implement the unified 13-argument `@njit(cache=True)` SI signature:
       (
           re: float,            # Subchannel Reynolds number Re [-] (0.0 for static eval)
           f_darcy: float,       # Bare-rod Darcy friction factor [-] (0.0 for static eval)
           dh: float,            # Subchannel hydraulic diameter [m]
           cell_frac: float,     # Axial cell overlap fraction in [0, 1] [-]
           strap_height: float,  # Axial strap height L_strap [m]
           eps_struct: float,    # Structural/total blockage ratio eps [-]
           p3: float,            # Model slot 3 (default: k_loss or eps_strap)
           p4: float,            # Model slot 4 (default: eps_spring or form_mode)
           p5: float,            # Model slot 5 (default: eps_vane or A_f/A_0)
           p6: float,            # Model slot 6 (default: vane_angle_rad or k_form_vane)
           p7: float,            # Model slot 7 (default: cd_strap or re_l_crit)
           p8: float,            # Model slot 8 (default: cd_spring or in_cd_a)
           p9: float,            # Model slot 9 (default: cd_vane or in_cd_b)
       ) -> float                # Localized excess loss coefficient Delta K [-]

2. Post-grid mixing decay (`category="spacer_grid_mixing"`):
       (dz_downstream: float, dh: float, param0: float, param1: float, param2: float) -> float

3. Post-grid convective HTC enhancement (`category="spacer_grid_htc"`):
       (dz_downstream: float, dh: float, blockage: float, vane_blockage: float, vane_angle_rad: float) -> float
"""

from __future__ import annotations

from typing import Protocol


class SpacerGridLossKernel(Protocol):
    def __call__(
        self,
        re: float,
        f_darcy: float,
        dh: float,
        cell_frac: float,
        strap_height: float,
        eps_struct: float,
        p3: float,
        p4: float,
        p5: float,
        p6: float,
        p7: float,
        p8: float,
        p9: float,
    ) -> float: ...


class SpacerGridHTCKernel(Protocol):
    def __call__(
        self,
        dz_downstream: float,
        dh: float,
        blockage: float,
        vane_blockage: float,
        vane_angle_rad: float,
    ) -> float: ...
