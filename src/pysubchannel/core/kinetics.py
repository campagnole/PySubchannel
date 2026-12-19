from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numba import njit
from numpy.typing import NDArray

from pysubchannel.core.database import KineticsDatabase


@dataclass(frozen=True)
class PointKineticsSpec:
    """Especificacao de cinetica pontual 0D (6 grupos) em unidades SI."""

    enabled: bool = False
    preset: str = "u235_thermal_keepin"
    beta_i: tuple[float, ...] | None = None
    lambda_i: tuple[float, ...] | None = None
    lambda_gen: float | None = None
    alpha_doppler: float = 0.0      # [dk/k / K] (tipicamente negativo em PWR)
    alpha_moderator: float = 0.0    # [dk/k / K]
    alpha_density: float = 0.0      # [dk/k / (kg/m^3)] (tipicamente positivo em PWR)
    kinetics_db_path: str | None = None

    def resolve_arrays(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
        """Resolve `(beta_i, lambda_i, lambda_gen)` a partir de `kinetics.yaml` e overrides."""
        db = KineticsDatabase.load(self.kinetics_db_path)
        rec = db.get_delayed_preset(self.preset)
        beta_t = self.beta_i if self.beta_i is not None else rec.beta_i
        lam_t = self.lambda_i if self.lambda_i is not None else rec.lambda_i
        gen = float(self.lambda_gen) if self.lambda_gen is not None else rec.lambda_gen

        if len(beta_t) == 0 or len(beta_t) != len(lam_t):
            raise ValueError("beta_i e lambda_i devem ser nao vazios e ter o mesmo comprimento.")
        if gen <= 0.0 or not math.isfinite(gen):
            raise ValueError(f"lambda_gen deve ser finito e > 0 s, recebido {gen}.")

        beta_arr = np.ascontiguousarray(np.asarray(beta_t, dtype=np.float64))
        lam_arr = np.ascontiguousarray(np.asarray(lam_t, dtype=np.float64))
        if np.any(beta_arr < 0.0) or np.any(~np.isfinite(beta_arr)):
            raise ValueError("beta_i deve conter valores finitos >= 0.")
        if np.any(lam_arr <= 0.0) or np.any(~np.isfinite(lam_arr)):
            raise ValueError("lambda_i deve conter valores finitos > 0.")
        return beta_arr, lam_arr, gen

    @property
    def beta_effective(self) -> float:
        beta_arr, _, _ = self.resolve_arrays()
        return float(np.sum(beta_arr))


@dataclass(frozen=True)
class DecayHeatSpec:
    """Especificacao de calor de decaimento dinamico (ANSI/ANS-5.1 / ANS-73 / custom) em SI."""

    enabled: bool = False
    preset: str = "ans51_1979_u235_thermal"
    operating_time_s: float = 3.1536e7   # 1 ano em segundos (aceita math.inf)
    safety_factor: float = 1.0           # Fator multiplicativo conservativo (ex.: 1.2)
    include_actinides: bool = True       # Cadeia U-239 -> Np-239
    capture_ratio: float | None = None   # None usa default_capture_ratio de kinetics.yaml
    custom_alpha: tuple[float, ...] | None = None
    custom_fraction: tuple[float, ...] | None = None
    custom_lambda: tuple[float, ...] | None = None
    q_fission_mev: float | None = None
    kinetics_db_path: str | None = None

    def __post_init__(self) -> None:
        if math.isnan(self.operating_time_s) or self.operating_time_s <= 0.0:
            raise ValueError(
                f"operating_time_s deve ser > 0 (ou inf), recebido {self.operating_time_s}."
            )
        if not math.isfinite(self.safety_factor) or self.safety_factor < 0.0:
            raise ValueError(
                f"safety_factor deve ser finito e >= 0, recebido {self.safety_factor}."
            )
        if self.capture_ratio is not None and (
            not math.isfinite(self.capture_ratio) or self.capture_ratio < 0.0
        ):
            raise ValueError(f"capture_ratio deve ser finito e >= 0, recebido {self.capture_ratio}.")
        if self.custom_alpha is not None and self.custom_fraction is not None:
            raise ValueError("Informe custom_alpha OU custom_fraction, nunca ambos.")

    def resolve_arrays(
        self,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        float,
        float,
        float,
        float,
        float,
        float,
    ]:
        """Resolve grupos de decaimento e constantes de actinideos em arrays contiguos SI."""
        db = KineticsDatabase.load(self.kinetics_db_path)
        act = db.actinides
        cap_ratio = act.default_capture_ratio if self.capture_ratio is None else float(self.capture_ratio)

        if self.custom_alpha is not None or self.custom_fraction is not None:
            if self.custom_lambda is None or len(self.custom_lambda) == 0:
                raise ValueError("Grupos custom de calor de decaimento requerem custom_lambda.")
            lam_arr = np.ascontiguousarray(np.asarray(self.custom_lambda, dtype=np.float64))
            if np.any(lam_arr <= 0.0) or np.any(~np.isfinite(lam_arr)):
                raise ValueError("custom_lambda deve ser finito e > 0 s^-1.")
            q_mev = float(self.q_fission_mev) if self.q_fission_mev is not None else 200.0
            if q_mev <= 0.0 or not math.isfinite(q_mev):
                raise ValueError(f"q_fission_mev deve ser > 0, recebido {q_mev}.")
            if self.custom_alpha is not None:
                if len(self.custom_alpha) != lam_arr.shape[0]:
                    raise ValueError("custom_alpha e custom_lambda devem ter o mesmo tamanho.")
                alpha_arr = np.ascontiguousarray(np.asarray(self.custom_alpha, dtype=np.float64))
            else:
                assert self.custom_fraction is not None
                if len(self.custom_fraction) != lam_arr.shape[0]:
                    raise ValueError("custom_fraction e custom_lambda devem ter o mesmo tamanho.")
                frac_arr = np.asarray(self.custom_fraction, dtype=np.float64)
                alpha_arr = np.ascontiguousarray(frac_arr * lam_arr * q_mev, dtype=np.float64)
        else:
            alpha_arr, lam_arr, q_mev = db.compile_decay_groups(
                self.preset, q_fission_mev_override=self.q_fission_mev
            )

        return (
            alpha_arr,
            lam_arr,
            q_mev,
            cap_ratio,
            act.lambda_u239,
            act.lambda_np239,
            act.energy_u239_mev,
            act.energy_np239_mev,
        )


@dataclass(frozen=True)
class KineticsSpec:
    """Agrega configuracao opcional de cinetica pontual 0D e calor de decaimento."""

    pke: PointKineticsSpec = field(default_factory=PointKineticsSpec)
    decay_heat: DecayHeatSpec = field(default_factory=DecayHeatSpec)

    @property
    def is_active(self) -> bool:
        return bool(self.pke.enabled or self.decay_heat.enabled)


@dataclass
class KineticsState:
    """Estado interno da cinetica pontual 0D e dos grupos de calor de decaimento."""

    n_rel: float
    precursors: NDArray[np.float64]          # Shape: (n_pke_groups,)
    decay_power_groups: NDArray[np.float64]  # Shape: (n_decay_groups,) [W]
    a_u239_w: float                          # Potencia U-239 [W] (sem safety_factor)
    a_np239_w: float                         # Potencia Np-239 [W] (sem safety_factor)
    reactivity_total: float                  # [dk/k]
    reactivity_ext: float                    # [dk/k]
    power_imm_w: float                       # Potencia de fissao imediata [W]
    power_decay_w: float                     # Potencia de decaimento efetiva [W]
    power_total_w: float                     # power_imm_w + power_decay_w [W]
    power_total_rel: float                   # power_total_w / p_total_0_w [-]
    t_doppler_ref: float                     # [K]
    t_mod_ref: float                         # [K]
    rho_mod_ref: float                       # [kg/m^3]
    p_total_0_w: float                       # Potencia total nominal em t=0 [W]
    p_imm_0_w: float                         # Potencia imediata nominal em t=0 [W]
    q_prompt_mev: float                      # Energia pronta por fissao [MeV]

    def copy(self) -> KineticsState:
        return KineticsState(
            n_rel=float(self.n_rel),
            precursors=np.ascontiguousarray(self.precursors, dtype=np.float64).copy(),
            decay_power_groups=np.ascontiguousarray(self.decay_power_groups, dtype=np.float64).copy(),
            a_u239_w=float(self.a_u239_w),
            a_np239_w=float(self.a_np239_w),
            reactivity_total=float(self.reactivity_total),
            reactivity_ext=float(self.reactivity_ext),
            power_imm_w=float(self.power_imm_w),
            power_decay_w=float(self.power_decay_w),
            power_total_w=float(self.power_total_w),
            power_total_rel=float(self.power_total_rel),
            t_doppler_ref=float(self.t_doppler_ref),
            t_mod_ref=float(self.t_mod_ref),
            rho_mod_ref=float(self.rho_mod_ref),
            p_total_0_w=float(self.p_total_0_w),
            p_imm_0_w=float(self.p_imm_0_w),
            q_prompt_mev=float(self.q_prompt_mev),
        )


@njit(cache=True)
def step_point_kinetics_kernel(
    n_in: float,
    c_in: np.ndarray,
    rho: float,
    beta_i: np.ndarray,
    lambda_i: np.ndarray,
    lambda_gen: float,
    dt: float,
    max_substeps: int = 200000,
) -> tuple[float, np.ndarray]:
    """Integra as EDOs de cinetica pontual 0D via Backward Euler com eliminacao escalar exata.

    Como os precursores dependem linearmente de `n^{k+1}`, o sistema `(1+G)x(1+G)`
    reduz-se a uma equacao escalar `O(G)` por subpasso com sub-stepping adaptativo
    mantendo `|(rho - beta) * h / Lambda| <= 0.25`.
    """
    n_grp = beta_i.shape[0]
    c_val = c_in.copy()
    if (
        not math.isfinite(n_in)
        or n_in < 0.0
        or not math.isfinite(rho)
        or not math.isfinite(lambda_gen)
        or lambda_gen <= 0.0
        or not math.isfinite(dt)
        or dt <= 0.0
    ):
        return math.nan, c_val

    beta_tot = 0.0
    max_lam = 0.0
    for i in range(n_grp):
        beta_tot += beta_i[i]
        if lambda_i[i] > max_lam:
            max_lam = lambda_i[i]

    prompt_rate = abs(rho - beta_tot) / lambda_gen
    rate_scale = prompt_rate if prompt_rate > max_lam else max_lam
    n_sub = 1
    if rate_scale * dt > 0.25:
        n_sub = int(math.ceil(rate_scale * dt / 0.25))
    # Garante resolucao minima em transientes muito rapidos sem exceder o teto
    if n_sub < 1:
        n_sub = 1
    if n_sub > max_substeps:
        n_sub = max_substeps

    h = dt / float(n_sub)
    # Verifica estabilidade/positividade do denominador mesmo em rho >> beta
    for _ in range(16):
        denom_test = 1.0 - h * (rho - beta_tot) / lambda_gen
        for i in range(n_grp):
            li = lambda_i[i]
            bi = beta_i[i]
            denom_test -= (h * bi / lambda_gen) * (h * li) / (1.0 + h * li)
        if denom_test > 0.5 or n_sub >= max_substeps:
            break
        n_sub = min(n_sub * 2, max_substeps)
        h = dt / float(n_sub)

    n_val = n_in
    rho_minus_beta_over_l = (rho - beta_tot) / lambda_gen

    for _ in range(n_sub):
        denom = 1.0 - h * rho_minus_beta_over_l
        num = n_val
        for i in range(n_grp):
            li = lambda_i[i]
            bi = beta_i[i]
            h_li = h * li
            inv_1p = 1.0 / (1.0 + h_li)
            denom -= (h * bi / lambda_gen) * (h_li * inv_1p)
            num += h_li * inv_1p * c_val[i]
        if not math.isfinite(denom) or denom <= 1.0e-12:
            return math.nan, c_val
        n_new = num / denom
        if not math.isfinite(n_new) or n_new < 0.0 or n_new > 1.0e12:
            return math.nan, c_val
        for i in range(n_grp):
            li = lambda_i[i]
            bi = beta_i[i]
            c_new_i = (c_val[i] + (h * bi / lambda_gen) * n_new) / (1.0 + h * li)
            if not math.isfinite(c_new_i) or c_new_i < 0.0:
                return math.nan, c_val
            c_val[i] = c_new_i
        n_val = n_new

    return n_val, c_val


@njit(cache=True)
def step_decay_heat_kernel(
    d_in: np.ndarray,
    alpha_i: np.ndarray,
    lambda_i: np.ndarray,
    q_prompt_mev: float,
    p_imm_w: float,
    dt: float,
    a_u_in: float,
    a_np_in: float,
    include_actinides: bool,
    capture_ratio: float,
    lam_u: float,
    lam_np: float,
    e_u: float,
    e_np: float,
) -> tuple[np.ndarray, float, float, float]:
    """Integracao exponencial exata para calor de decaimento (N grupos + cadeia U-239 -> Np-239).

    Usa `-expm1(-lam * dt)` para preservar precisao e positividade em qualquer passo `dt`.
    Se `dt` for infinito (flag negativa `dt < 0.0`), retorna o equilibrio assintotico `t -> inf`.
    """
    n_grp = alpha_i.shape[0]
    d_out = np.empty(n_grp, dtype=np.float64)
    p_sum = 0.0

    is_inf = dt < 0.0
    for j in range(n_grp):
        lam = lambda_i[j]
        eq_j = (alpha_i[j] / (q_prompt_mev * lam)) * p_imm_w
        if is_inf:
            val = eq_j
        else:
            x = lam * dt
            ex = math.exp(-x)
            om = -math.expm1(-x)
            val = d_in[j] * ex + eq_j * om
        d_out[j] = val
        p_sum += val

    a_u_out = 0.0
    a_np_out = 0.0
    if include_actinides:
        s_u = (capture_ratio * e_u / q_prompt_mev) * p_imm_w
        if is_inf:
            a_u_out = s_u
            a_np_out = (e_np / e_u) * s_u
        else:
            xu = lam_u * dt
            xn = lam_np * dt
            ex_u = math.exp(-xu)
            om_u = -math.expm1(-xu)
            ex_n = math.exp(-xn)
            om_n = -math.expm1(-xn)
            a_u_out = a_u_in * ex_u + s_u * om_u

            if abs(lam_np - lam_u) * dt < 1.0e-8:
                cross = lam_np * dt * ex_u
            else:
                cross = (lam_np / (lam_np - lam_u)) * (math.expm1(-xu) - math.expm1(-xn))
            a_np_out = a_np_in * ex_n + (e_np / e_u) * (s_u * om_n + (a_u_in - s_u) * cross)
        p_sum += a_u_out + a_np_out

    return d_out, a_u_out, a_np_out, p_sum


def initialize_kinetics_state(
    spec: KineticsSpec,
    p_total_0_w: float,
    t_doppler_ref: float,
    t_mod_ref: float,
    rho_mod_ref: float,
) -> KineticsState:
    """Inicializa estado estacionario de cinetica 0D e calor de decaimento em t = 0."""
    p0 = float(p_total_0_w)
    if p0 < 0.0 or not math.isfinite(p0):
        raise ValueError(f"Potencia inicial p_total_0_w deve ser finita e >= 0, recebido {p0}.")

    if spec.pke.enabled:
        beta_arr, lam_arr, lam_gen = spec.pke.resolve_arrays()
        precursors = np.ascontiguousarray(beta_arr / (lam_gen * lam_arr), dtype=np.float64)
    else:
        precursors = np.empty(0, dtype=np.float64)

    if spec.decay_heat.enabled:
        alpha_arr, d_lam_arr, q_mev, cap_ratio, lam_u, lam_np, e_u, e_np = (
            spec.decay_heat.resolve_arrays()
        )
        t_op = -1.0 if math.isinf(spec.decay_heat.operating_time_s) else float(spec.decay_heat.operating_time_s)
        d_zeros = np.zeros(alpha_arr.shape[0], dtype=np.float64)
        d_unit, au_unit, anp_unit, p_dec_unit = step_decay_heat_kernel(
            d_zeros,
            alpha_arr,
            d_lam_arr,
            q_mev,
            1.0,
            t_op,
            0.0,
            0.0,
            spec.decay_heat.include_actinides,
            cap_ratio,
            lam_u,
            lam_np,
            e_u,
            e_np,
        )
        f_dec_eq = spec.decay_heat.safety_factor * p_dec_unit
        p_imm_0 = p0 / (1.0 + f_dec_eq)
        d_groups = np.ascontiguousarray(d_unit * p_imm_0, dtype=np.float64)
        a_u_0 = float(au_unit * p_imm_0)
        a_np_0 = float(anp_unit * p_imm_0)
        p_decay_0 = float(spec.decay_heat.safety_factor * p_dec_unit * p_imm_0)
    else:
        q_mev = 200.0
        p_imm_0 = p0
        d_groups = np.empty(0, dtype=np.float64)
        a_u_0 = 0.0
        a_np_0 = 0.0
        p_decay_0 = 0.0

    return KineticsState(
        n_rel=1.0,
        precursors=precursors,
        decay_power_groups=d_groups,
        a_u239_w=a_u_0,
        a_np239_w=a_np_0,
        reactivity_total=0.0,
        reactivity_ext=0.0,
        power_imm_w=p_imm_0,
        power_decay_w=p_decay_0,
        power_total_w=p_imm_0 + p_decay_0,
        power_total_rel=1.0,
        t_doppler_ref=float(t_doppler_ref),
        t_mod_ref=float(t_mod_ref),
        rho_mod_ref=float(rho_mod_ref),
        p_total_0_w=p0,
        p_imm_0_w=p_imm_0,
        q_prompt_mev=float(q_mev),
    )


def advance_kinetics(
    spec: KineticsSpec,
    state_old: KineticsState,
    *,
    dt: float,
    rho_ext: float,
    t_doppler: float,
    t_mod: float,
    rho_mod: float,
    fission_power_factor: float = 1.0,
) -> KineticsState:
    """Avanca cinetica pontual 0D e/ou calor de decaimento em um passo `dt` [s]."""
    if dt <= 0.0 or not math.isfinite(dt):
        raise ValueError(f"dt deve ser finito e > 0 s, recebido {dt}.")
    if not (
        math.isfinite(rho_ext)
        and math.isfinite(t_doppler)
        and math.isfinite(t_mod)
        and math.isfinite(rho_mod)
        and math.isfinite(fission_power_factor)
    ):
        raise ValueError(
            "Entradas não finitas na cinética pontual "
            f"(rho_ext={rho_ext}, T_D={t_doppler}, T_M={t_mod}, rho_M={rho_mod}, "
            f"fission_power_factor={fission_power_factor})."
        )

    if spec.pke.enabled:
        beta_arr, lam_arr, lam_gen = spec.pke.resolve_arrays()
        rho_tot = (
            float(rho_ext)
            + spec.pke.alpha_doppler * (float(t_doppler) - state_old.t_doppler_ref)
            + spec.pke.alpha_moderator * (float(t_mod) - state_old.t_mod_ref)
            + spec.pke.alpha_density * (float(rho_mod) - state_old.rho_mod_ref)
        )
        if not math.isfinite(rho_tot):
            raise ValueError(f"Reatividade total não finita (rho_tot={rho_tot}).")
        n_new, c_new = step_point_kinetics_kernel(
            state_old.n_rel,
            state_old.precursors,
            rho_tot,
            beta_arr,
            lam_arr,
            lam_gen,
            float(dt),
        )
        if not (math.isfinite(n_new) and 0.0 <= n_new <= 1.0e12) or not bool(
            np.all(np.isfinite(c_new))
        ):
            raise ValueError(
                "Excursão ou overflow numérico na cinética pontual 0D "
                f"(rho_tot={rho_tot * 1.0e5:.1f} pcm, dt={dt:.4g} s). "
                "Verifique se a unidade de rho_ext está em pcm/$ (e não dk/k) ou reduza dt."
            )
        p_imm_new = float(n_new * state_old.p_imm_0_w)
    else:
        rho_tot = 0.0
        n_new = float(fission_power_factor)
        c_new = np.empty(0, dtype=np.float64)
        p_imm_new = float(n_new * state_old.p_imm_0_w)

    if spec.decay_heat.enabled:
        alpha_arr, d_lam_arr, q_mev, cap_ratio, lam_u, lam_np, e_u, e_np = (
            spec.decay_heat.resolve_arrays()
        )
        d_new, au_new, anp_new, p_dec_raw = step_decay_heat_kernel(
            state_old.decay_power_groups,
            alpha_arr,
            d_lam_arr,
            q_mev,
            p_imm_new,
            float(dt),
            state_old.a_u239_w,
            state_old.a_np239_w,
            spec.decay_heat.include_actinides,
            cap_ratio,
            lam_u,
            lam_np,
            e_u,
            e_np,
        )
        p_decay_new = float(spec.decay_heat.safety_factor * p_dec_raw)
    else:
        q_mev = state_old.q_prompt_mev
        d_new = np.empty(0, dtype=np.float64)
        au_new = 0.0
        anp_new = 0.0
        p_decay_new = 0.0

    p_tot_new = p_imm_new + p_decay_new
    p_rel_new = (p_tot_new / state_old.p_total_0_w) if state_old.p_total_0_w > 0.0 else 0.0
    if not (math.isfinite(p_tot_new) and math.isfinite(p_rel_new)):
        raise ValueError(
            "Potência total não finita calculada pela cinética "
            f"(p_imm={p_imm_new}, p_decay={p_decay_new}, dt={dt:.4g} s)."
        )

    return KineticsState(
        n_rel=float(n_new),
        precursors=np.ascontiguousarray(c_new, dtype=np.float64),
        decay_power_groups=np.ascontiguousarray(d_new, dtype=np.float64),
        a_u239_w=float(au_new),
        a_np239_w=float(anp_new),
        reactivity_total=float(rho_tot),
        reactivity_ext=float(rho_ext),
        power_imm_w=p_imm_new,
        power_decay_w=p_decay_new,
        power_total_w=p_tot_new,
        power_total_rel=float(p_rel_new),
        t_doppler_ref=state_old.t_doppler_ref,
        t_mod_ref=state_old.t_mod_ref,
        rho_mod_ref=state_old.rho_mod_ref,
        p_total_0_w=state_old.p_total_0_w,
        p_imm_0_w=state_old.p_imm_0_w,
        q_prompt_mev=float(q_mev),
    )
