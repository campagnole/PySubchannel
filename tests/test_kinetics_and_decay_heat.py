from __future__ import annotations

import math

import numpy as np

from pysubchannel.core.database import KineticsDatabase, MaterialDatabase
from pysubchannel.core.kinetics import (
    DecayHeatSpec,
    KineticsSpec,
    PointKineticsSpec,
    advance_kinetics,
    initialize_kinetics_state,
    step_decay_heat_kernel,
    step_point_kinetics_kernel,
)


def _solve_inhour_positive_root(
    rho: float, beta_i: np.ndarray, lambda_i: np.ndarray, lambda_gen: float
) -> float:
    """Numerically solve for the largest real root omega of the inhour equation."""
    # For rho > 0, omega > 0; for rho < 0, -min(lambda_i) < omega < 0
    def f(om: float) -> float:
        return rho - om * lambda_gen - float(np.sum((om * beta_i) / (om + lambda_i)))

    if rho > 0.0:
        lo, hi = 1.0e-12, 1.0
        while f(hi) > 0.0:
            hi *= 2.0
    else:
        lo = -float(np.min(lambda_i)) + 1.0e-12
        hi = -1.0e-12
        # Ensure f(lo) > 0
        eps = 1.0e-9
        while f(-float(np.min(lambda_i)) + eps) < 0.0 and eps > 1.0e-15:
            eps *= 0.1
        lo = -float(np.min(lambda_i)) + eps

    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def test_kinetics_and_materials_databases_integrity() -> None:
    kdb = KineticsDatabase.default()
    for p in ("u235_thermal_keepin", "pu239_thermal_keepin", "pwr_uo2_boc", "pwr_uo2_eoc"):
        rec = kdb.get_delayed_preset(p)
        assert rec.citation
        assert math.isclose(sum(rec.beta_i), rec.beta_total, rel_tol=1e-6)
        assert len(rec.beta_i) == 6 and len(rec.lambda_i) == 6

    ans79 = kdb.get_decay_preset("ans51_1979_u235_thermal")
    assert len(ans79.lambda_s_inv) == 23
    ans73 = kdb.get_decay_preset("ans73_11g")
    assert len(ans73.lambda_s_inv) == 11

    mdb = MaterialDatabase.default()
    inc600 = mdb.get("inconel_600")
    assert math.isclose(inc600.density_ref, 8470.0, rel_tol=1e-12)
    assert math.isclose(inc600.cp(293.0), 444.0, rel_tol=1e-6)
    assert math.isclose(inc600.conductivity(293.0), 14.9, rel_tol=1e-6)
    assert math.isclose(inc600.conductivity(700.0), 20.9, rel_tol=1e-6)
    assert mdb.get("boron_nitride").cp(500.0) > 0.0
    assert mdb.get("alumina").conductivity(500.0) > 0.0
    assert mdb.get_fuel_rod_preset("psbt_heater_uniform").rod_type == "heater_tube"
    # Dynamic cp(T) active for UO2 and Zircaloy-4
    assert mdb.get("uo2_95td").cp(1000.0) > mdb.get("uo2_95td").cp(300.0)
    assert mdb.get("zircaloy_4").cp(800.0) > mdb.get("zircaloy_4").cp(300.0)


def test_pke_steady_equilibrium_exact() -> None:
    pke = PointKineticsSpec(enabled=True, preset="u235_thermal_keepin")
    beta, lam, gen = pke.resolve_arrays()
    c0 = beta / (gen * lam)
    n_val, c_val = 1.0, c0.copy()
    for _ in range(50):
        n_val, c_val = step_point_kinetics_kernel(n_val, c_val, 0.0, beta, lam, gen, 0.5)
    assert abs(n_val - 1.0) < 1e-11
    assert np.max(np.abs(c_val - c0) / c0) < 1e-11


def test_pke_reactivity_steps_inhour_and_prompt_supercritical() -> None:
    pke = PointKineticsSpec(enabled=True, preset="u235_thermal_keepin")
    beta, lam, gen = pke.resolve_arrays()
    c0 = beta / (gen * lam)

    # 1. Delayed supercritical step (+100 pcm) compared to the dominant root of the inhour equation
    rho_pos = 1.0e-3
    om_pos = _solve_inhour_positive_root(rho_pos, beta, lam, gen)
    n_val, c_val = 1.0, c0.copy()
    dt = 0.1
    t_tot = 120.0
    n_steps = int(round(t_tot / dt))
    n_hist = np.empty(n_steps, dtype=np.float64)
    for k in range(n_steps):
        n_val, c_val = step_point_kinetics_kernel(n_val, c_val, rho_pos, beta, lam, gen, dt)
        n_hist[k] = n_val
    # Asymptotic rate d(ln n)/dt between t=100 s and t=120 s (after fast modes decay)
    om_num = (math.log(n_hist[-1]) - math.log(n_hist[int(100.0 / dt) - 1])) / (t_tot - 100.0)
    assert abs(om_num - om_pos) / abs(om_pos) < 0.01

    # 2. Subcritical step (-200 pcm): decays monotonically and approaches the inhour root at long t
    rho_neg = -2.0e-3
    n_sub, c_sub = 1.0, c0.copy()
    n_sub_prev = n_sub
    for _ in range(200):
        n_sub, c_sub = step_point_kinetics_kernel(n_sub, c_sub, rho_neg, beta, lam, gen, 0.1)
        assert 0.0 < n_sub <= n_sub_prev
        n_sub_prev = n_sub

    # 3. Prompt supercritical step (1.2 * beta): positivity and strict growth
    rho_prompt = 1.2 * float(np.sum(beta))
    n_pr, c_pr = step_point_kinetics_kernel(1.0, c0, rho_prompt, beta, lam, gen, 0.02)
    assert math.isfinite(n_pr) and n_pr > 1.0
    assert np.all(np.isfinite(c_pr)) and np.all(c_pr > 0.0)


def test_decay_heat_analytic_single_group_and_dt_invariance() -> None:
    # Analytical 1-group case without actinides
    lam = np.array([0.05], dtype=np.float64)
    frac = np.array([0.04], dtype=np.float64)
    q_mev = 200.0
    alpha = frac * lam * q_mev
    spec = KineticsSpec(
        decay_heat=DecayHeatSpec(
            enabled=True,
            operating_time_s=math.inf,
            include_actinides=False,
            custom_alpha=tuple(alpha),
            custom_lambda=tuple(lam),
            q_fission_mev=q_mev,
        )
    )
    p0 = 100.0e6
    st0 = initialize_kinetics_state(spec, p0, 800.0, 580.0, 720.0)
    assert math.isclose(st0.power_imm_w + st0.power_decay_w, p0, rel_tol=1e-14)
    assert math.isclose(st0.power_decay_w / st0.power_imm_w, 0.04, rel_tol=1e-14)

    # SCRAM (fission_power_factor = 0): 100 x 0.1 s == 1 x 10.0 s == analytic exp(-lam*10)
    st_small = st0.copy()
    for _ in range(100):
        st_small = advance_kinetics(
            spec, st_small, dt=0.1, rho_ext=0.0, t_doppler=800.0, t_mod=580.0, rho_mod=720.0,
            fission_power_factor=0.0,
        )
    st_big = advance_kinetics(
        spec, st0, dt=10.0, rho_ext=0.0, t_doppler=800.0, t_mod=580.0, rho_mod=720.0,
        fission_power_factor=0.0,
    )
    p_exact = st0.power_decay_w * math.exp(-0.05 * 10.0)
    assert math.isclose(st_small.power_decay_w, p_exact, rel_tol=1e-13)
    assert math.isclose(st_big.power_decay_w, p_exact, rel_tol=1e-13)


def test_decay_heat_ans51_1979_reference_and_bateman_actinides() -> None:
    # Verify U-239 -> Np-239 Bateman chain against the exact analytical solution
    lam_u, lam_np = 4.91e-4, 3.41e-6
    e_u, e_np = 0.474, 0.419
    cap = 0.6
    q_mev = 200.0
    p_imm = 1.0e6
    s_u = (cap * e_u / q_mev) * p_imm
    t_test = 3600.0
    # Starting from t_op = inf equilibrium and switching off P_imm = 0
    au0 = s_u
    anp0 = (e_np / e_u) * s_u
    _, au_t, anp_t, _ = step_decay_heat_kernel(
        np.zeros(1), np.zeros(1), np.ones(1), q_mev, 0.0, t_test,
        au0, anp0, True, cap, lam_u, lam_np, e_u, e_np,
    )
    au_exact = au0 * math.exp(-lam_u * t_test)
    anp_exact = anp0 * math.exp(-lam_np * t_test) + (e_np / e_u) * au0 * (
        lam_np / (lam_np - lam_u)
    ) * (math.exp(-lam_u * t_test) - math.exp(-lam_np * t_test))
    assert math.isclose(au_t, au_exact, rel_tol=1e-13)
    assert math.isclose(anp_t, anp_exact, rel_tol=1e-13)

    # Verify ANSI/ANS-5.1-1979 curve (without actinides) post-SCRAM at t = 1, 10, 100, 1000, 1e4 s
    spec = KineticsSpec(
        decay_heat=DecayHeatSpec(
            enabled=True,
            preset="ans51_1979_u235_thermal",
            operating_time_s=math.inf,
            include_actinides=False,
        )
    )
    st0 = initialize_kinetics_state(spec, 1.0, 800.0, 580.0, 720.0)
    # Reference values F(t, inf) / 200 MeV (ANSI/ANS-5.1-1979 Table 9)
    ref_pct = {1.0: 6.159, 10.0: 4.750, 100.0: 3.102, 1000.0: 1.901, 10000.0: 0.957}
    for t_s, pct_exp in ref_pct.items():
        st_t = advance_kinetics(
            spec, st0, dt=t_s, rho_ext=0.0, t_doppler=800.0, t_mod=580.0, rho_mod=720.0,
            fission_power_factor=0.0,
        )
        pct_sim = 100.0 * st_t.power_decay_w / st0.power_imm_w
        assert abs(pct_sim - pct_exp) / pct_exp < 0.01


def test_pke_extreme_reactivity_guard_no_overflow_or_sign_flip() -> None:
    import warnings

    import pytest

    pke = PointKineticsSpec(enabled=True, preset="pwr_uo2_boc")
    beta, lam, gen = pke.resolve_arrays()
    c0 = beta / (gen * lam)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # 1.0 dk/k (+100000 pcm) and 200.0 dk/k must not produce inf or flip sign
        for rho_bad in (1.0, 200.0, float("nan"), float("inf")):
            n_val, _ = step_point_kinetics_kernel(1.0, c0, rho_bad, beta, lam, gen, 0.25)
            assert math.isnan(n_val)

        spec = KineticsSpec(pke=pke)
        st0 = initialize_kinetics_state(spec, 1.0e6, 800.0, 580.0, 720.0)
        for rho_bad in (1.0, 200.0):
            with pytest.raises(ValueError, match="point kinetics"):
                advance_kinetics(
                    spec,
                    st0,
                    dt=0.25,
                    rho_ext=rho_bad,
                    t_doppler=800.0,
                    t_mod=580.0,
                    rho_mod=720.0,
                )

    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not runtime_warns
