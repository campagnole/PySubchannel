"""Tests for burnup-dependent UO2 thermal conductivity k(T, B) (Section 4.1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pysubchannel.core.database import BURNUP_J_PER_MWD_KG, MaterialDatabase
from pysubchannel.core.fuel import (
    evaluate_material_conductivity_burnup_kernel,
    evaluate_material_conductivity_kernel,
)
from pysubchannel.io.input_file import SimulationInput
from pysubchannel.io.runner import build_simulation
from pysubchannel.io.units import parse_quantity
from pysubchannel.session import SessionCheckpoint


def test_burnup_conductivity_zero_equivalence_and_degradation() -> None:
    db = MaterialDatabase.default()
    uo2 = db.get("uo2_95td")
    bank = db.compile_specs([uo2.thermal_conductivity])
    mid = 0

    # Zero-burnup exact equivalence (< 1e-15) between Python and @njit kernels
    for t_k in (500.0, 800.0, 1200.0, 1800.0, 2200.0):
        k_fink = uo2.conductivity(t_k)
        k_bu0 = uo2.conductivity(t_k, burnup_j_kg=0.0)
        assert abs(k_bu0 - k_fink) < 1.0e-15

        k_jit_base = evaluate_material_conductivity_kernel(
            t_k, mid, bank.law_codes, bank.params, bank.tab_starts, bank.tab_lens, bank.tab_t, bank.tab_k
        )
        k_jit_bu0 = evaluate_material_conductivity_burnup_kernel(
            t_k,
            0.0,
            mid,
            bank.law_codes,
            bank.params,
            bank.burnup_params,
            bank.tab_starts,
            bank.tab_lens,
            bank.tab_t,
            bank.tab_k,
        )
        assert abs(k_jit_bu0 - k_jit_base) < 1.0e-15
        assert abs(k_jit_bu0 - k_fink) < 1.0e-12

    # Monotonic degradation with burnup
    t_test = 1000.0
    k0 = uo2.conductivity(t_test, burnup_j_kg=0.0)
    k30 = uo2.conductivity(t_test, burnup_j_kg=30.0 * BURNUP_J_PER_MWD_KG)
    k60 = uo2.conductivity(t_test, burnup_j_kg=60.0 * BURNUP_J_PER_MWD_KG)
    assert k0 > k30 > k60 > 0.0

    # High-temperature annealing: relative degradation smaller at 1800 K than at 800 K
    bu_val = 40.0 * BURNUP_J_PER_MWD_KG
    rel_drop_800 = 1.0 - (uo2.conductivity(800.0, burnup_j_kg=bu_val) / uo2.conductivity(800.0, burnup_j_kg=0.0))
    rel_drop_1800 = 1.0 - (uo2.conductivity(1800.0, burnup_j_kg=bu_val) / uo2.conductivity(1800.0, burnup_j_kg=0.0))
    assert rel_drop_800 > rel_drop_1800 > 0.0


def test_burnup_unit_parsing() -> None:
    expected = 30.0 * BURNUP_J_PER_MWD_KG
    for raw in ("30 MWd/kgHM", "30 GWd/tHM", f"{expected:.12e} J/kg", "30 MWd/kg"):
        val, err = parse_quantity(raw, "burnup")
        assert err is None and val is not None
        assert val == pytest.approx(expected, rel=1.0e-10)


def test_2x2_symmetric_bundle_burnup_rise_conservation_and_checkpoint(tmp_path: Path) -> None:
    yaml_tpl = """
case:
  name: bu_sym_2x2
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  wall_distance: 6.3 mm
  height: 1.5 m
  n_z: 8
  boundary_condition: wall
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3200.0
  t_inlet: 295 C
  q_rod_avg: 22 kW/m
  axial_profile: uniform
  radial_profile: uniform
fluid:
  source: analytic
fuel:
  enabled: true
  fuel_material: uo2_95td
  clad_material: zircaloy_4
  burnup: {bu}
solver:
  two_phase: false
  max_outer_iter: 120
  tol_pressure: 1.0e-10
  tol_enthalpy: 1.0e-10
"""
    sim0 = SimulationInput.from_yaml(yaml_tpl.format(bu="0 MWd/kgHM"))
    built0 = build_simulation(sim0)
    m0 = built0.session.solve(dt=None)
    assert m0["converged"] == 1.0
    assert m0["mass_balance_error"] < 1.0e-12
    assert m0["energy_balance_error"] < 1.0e-11
    assert built0.session.fuel_state is not None
    t_cl_0 = built0.session.fuel_state.t_fuel_centerline.copy()
    assert float(np.max(np.ptp(t_cl_0, axis=1) / np.mean(t_cl_0, axis=1))) < 1.0e-12

    sim40 = SimulationInput.from_yaml(yaml_tpl.format(bu="40 MWd/kgHM"))
    built40 = build_simulation(sim40)
    m40 = built40.session.solve(dt=None)
    assert m40["converged"] == 1.0
    assert m40["mass_balance_error"] < 1.0e-12
    assert m40["energy_balance_error"] < 1.0e-11
    assert built40.session.fuel_state is not None
    t_cl_40 = built40.session.fuel_state.t_fuel_centerline.copy()
    # Centerline temperature increases with burnup due to k(T, B) degradation
    assert float(np.mean(t_cl_40)) > float(np.mean(t_cl_0)) + 50.0
    # 2x2 symmetry preserved tightly (corners [0,2,6,8] and edges [1,3,5,7] match identically)
    assert float(np.max(np.ptp(t_cl_40, axis=1) / np.mean(t_cl_40, axis=1))) < 1.0e-12
    t_out = built40.session.state.temperature[-1, :]
    assert float(np.ptp(t_out[[0, 2, 6, 8]]) / np.mean(t_out[[0, 2, 6, 8]])) < 1.0e-12
    assert float(np.ptp(t_out[[1, 3, 5, 7]]) / np.mean(t_out[[1, 3, 5, 7]])) < 1.0e-12

    # SessionCheckpoint round-trip preserves fuel_burnup_j_kg
    ckpt = built40.session.save_checkpoint()
    assert ckpt.fuel_burnup_j_kg is not None
    assert float(np.mean(ckpt.fuel_burnup_j_kg)) == pytest.approx(40.0 * BURNUP_J_PER_MWD_KG, rel=1.0e-12)
    npz_path = tmp_path / "ckpt_bu.npz"
    ckpt.save_npz(npz_path)
    loaded_ckpt = SessionCheckpoint.load_npz(npz_path)
    assert loaded_ckpt.fuel_burnup_j_kg is not None
    np.testing.assert_allclose(loaded_ckpt.fuel_burnup_j_kg, ckpt.fuel_burnup_j_kg, rtol=1.0e-13)

    # Axial remapping preserves burnup shape & mean
    built_fine = build_simulation(SimulationInput.from_yaml(yaml_tpl.format(bu="0 MWd/kgHM").replace("n_z: 8", "n_z: 16")))
    built_fine.session.restore_checkpoint(loaded_ckpt, allow_axial_interpolation=True)
    assert built_fine.session._fuel_burnup_j_kg is not None
    assert built_fine.session._fuel_burnup_j_kg.shape[0] == 16
    assert float(np.mean(built_fine.session._fuel_burnup_j_kg)) == pytest.approx(
        40.0 * BURNUP_J_PER_MWD_KG, rel=1.0e-10
    )
