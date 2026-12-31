---
name: dakota-study
description: >-
  Runbook for building or running performance evaluators and Dakota optimization
  or UQ drivers in PySubchannel with fast .npz FluidTable2D caching, warm-start,
  batch evaluation, and safe FAIL handling.
---

# Performance Module and Dakota Optimization Drivers

Use this procedure when implementing or extending performance metrics (`performance/`) and Dakota drivers (`optimization/`).

## 1. Separation of Layers
1. **Engineering KPIs (`src/pysubchannel/performance/`, Ring 2):** pure functions over `(SubchannelGeometry, SubchannelState, FuelRodState | None, metrics)` returning finite scalars in SI (`min_dnbr`, `max_t_fuel_centerline`, `max_t_clad_outer`, `delta_p_core`, `pumping_power_w`, `f_delta_h`, `f_q`, `converged`).
2. **Dakota Driver (`src/pysubchannel/optimization/`, Ring 3):** parsing of `params.in`, writing of `results.out`, and orchestration of parametric/optimization/UQ campaigns.

## 2. Performance Requirements for Thousands of Evaluations
1. **Binary Thermodynamic Table Cache:** load `FluidTable2D` via `FluidTable2D.load_npz(...)` or `build_or_load_iapws_table(...)` (avoiding ~2–4 s of CoolProp reconstruction per evaluation).
2. **Numba Cache:** ensure all invoked kernels have `@njit(cache=True)`.
3. **Batch / Persistent Mode:** prefer processing multiple design points in the same Python process reusing `FluidTable2D` and taking advantage of `SubchannelSession` *warm-start* when topology does not change.

## 3. Optimization Robustness (`FAIL`)
1. If a combination of candidate variables produces invalid geometry (`s_g <= 0`, `A_i <= 0`) or convergence failure (`res_pressure` / `res_enthalpy` above tolerance or `NaN`), **never** exit with a silent unhandled traceback: log the reason and write exactly `FAIL` to `results.out` per the Dakota specification.

## 4. Final Gates
```bash
ruff check src tests
mypy src/pysubchannel
pytest -v
```
