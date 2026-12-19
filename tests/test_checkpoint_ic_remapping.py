"""Testes de remapeamento axial de checkpoints e reaproveitamento como Condição Inicial (v0.5.3).

Valida:
  - Persistência de `SessionCheckpoint.z_nodes` (`geom_z_nodes`) e retrocompatibilidade sem o campo;
  - Precisão analítica 1D da interpolação axial (`12 → 24` e `24 → 12`), perfil suave senoidal
    e preservação de `inf` em `dnbr`/`chf` sem gerar `NaN`;
  - Conservação exata de massa (`< 1e-12`), energia (`< 1e-11`) e simetria 2×2 (`max |w'| < 1e-12`)
    em: (a) warm-start estacionário, (b) partida transiente de `*_RES` estacionário (com auto-init
    de `fuel_state` e cinética 0D + decaimento) e (c) continuação transiente `0..0.5 s → 0.5..1.0 s`;
  - Rejeição clara quando `(n_ch, n_gap)` difere ou `allow_axial_interpolation: false` com `n_z` distinto.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from pysubchannel.backends.base import SolverConfig
from pysubchannel.core.builders import PWRAssembly
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.io import InputValidationError, run_input_file
from pysubchannel.session import (
    SessionCheckpoint,
    SubchannelSession,
    remap_checkpoint_axial,
)


def _solve_sym_2x2(n_z: int, *, q_lin: float = 18.0e3, solve_fuel: bool = False) -> SubchannelSession:
    assy = PWRAssembly(
        n_rods=2,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=2.0,
        n_z=n_z,
        boundary_condition="symmetry",
    )
    fluid = build_analytic_pwr_table()
    sess = SubchannelSession.from_assembly(
        assy,
        fluid,
        config=SolverConfig(tol_pressure=1.0e-9, tol_enthalpy=1.0e-9, max_outer_iter=200),
    )
    sess.set_inlet_bc(
        3000.0 * sess.geom.area,
        np.full(sess.geom.n_ch, 1.30e6, dtype=np.float64),
        15.5e6,
    )
    q_rod = np.full((n_z, 2, 2), q_lin, dtype=np.float64)
    sess.set_linear_power(assy.map_rod_power(q_rod))
    if solve_fuel:
        from pysubchannel.core.fuel import FuelRodSpec

        sess.enable_fuel_rods(FuelRodSpec(n_fuel_rings=4, n_clad_rings=2))
    metrics = sess.solve()
    assert bool(metrics["converged"])
    assert metrics["mass_balance_error"] < 1e-12
    assert metrics["energy_balance_error"] < 1e-11
    assert float(np.max(np.abs(sess.state.cross_flow))) < 1e-10
    return sess


def test_checkpoint_z_nodes_roundtrip_and_legacy_compat(tmp_path: Path) -> None:
    """`geom_z_nodes` sobrevive a save_npz/load_npz; checkpoints legados sem o campo carregam limpo."""
    sess = _solve_sym_2x2(n_z=8)
    ckpt = sess.save_checkpoint()
    assert ckpt.z_nodes is not None
    assert np.allclose(ckpt.z_nodes, sess.geom.z_nodes, rtol=0.0, atol=1e-15)

    npz_path = tmp_path / "ckpt_v053.npz"
    ckpt.save_npz(npz_path)
    loaded = SessionCheckpoint.load_npz(npz_path)
    assert loaded.z_nodes is not None
    assert np.allclose(loaded.z_nodes, sess.geom.z_nodes, rtol=0.0, atol=1e-15)

    # Simula checkpoint legado removendo `geom_z_nodes`
    legacy_path = tmp_path / "ckpt_legacy.npz"
    with np.load(npz_path, allow_pickle=False) as raw:
        filtered = {k: raw[k] for k in raw.files if k != "geom_z_nodes"}
    np.savez(legacy_path, **filtered)

    legacy_ckpt = SessionCheckpoint.load_npz(legacy_path)
    assert legacy_ckpt.z_nodes is None
    sess_target = _solve_sym_2x2(n_z=8)
    sess_target.restore_checkpoint(legacy_ckpt)
    assert np.allclose(sess_target.state.temperature, sess.state.temperature, rtol=1e-14)


def test_remap_checkpoint_axial_analytical_linear_sin_and_inf_safe() -> None:
    """Interpolação axial 1D é exata para campo linear (`12→24`, `24→12`), suave e preserva `inf`."""
    src_12 = _solve_sym_2x2(n_z=12)
    src_24 = _solve_sym_2x2(n_z=24)

    ckpt_12 = src_12.save_checkpoint()
    xi_n12 = np.linspace(0.0, 1.0, 13)
    xi_c12 = 0.5 * (xi_n12[:-1] + xi_n12[1:])
    ckpt_12.state.enthalpy[:, :] = (1.2e6 + 3.0e5 * xi_n12)[:, None]
    ckpt_12.state.temperature[:, :] = (560.0 + 40.0 * xi_n12)[:, None]
    ckpt_12.state.void_fraction[:, :] = (0.0 + 0.35 * xi_n12)[:, None]
    ckpt_12.state.linear_power[:, :] = (10.0e3 + 8.0e3 * xi_c12)[:, None]
    ckpt_12.state.dnbr[:, :] = np.inf
    ckpt_12.state.chf[:, :] = np.inf
    ckpt_12.state.dnbr[2, 0] = 2.0

    # Refinamento 12 -> 24
    rem_24 = remap_checkpoint_axial(ckpt_12, src_24.geom)
    xi_n24 = np.linspace(0.0, 1.0, 25)
    xi_c24 = 0.5 * (xi_n24[:-1] + xi_n24[1:])
    assert np.allclose(
        rem_24.state.enthalpy,
        (1.2e6 + 3.0e5 * xi_n24)[:, None],
        rtol=0.0,
        atol=1e-9,
    )
    assert np.allclose(
        rem_24.state.temperature,
        (560.0 + 40.0 * xi_n24)[:, None],
        rtol=0.0,
        atol=1e-11,
    )
    assert np.allclose(
        rem_24.state.void_fraction,
        (0.0 + 0.35 * xi_n24)[:, None],
        rtol=0.0,
        atol=1e-12,
    )
    # Células interiores [1:-1] interpolam linear exato; extremos clamped em xi_c12[0]/[-1] sem extrapolar
    assert np.allclose(
        rem_24.state.linear_power[1:-1],
        (10.0e3 + 8.0e3 * xi_c24[1:-1])[:, None],
        rtol=0.0,
        atol=1e-10,
    )
    assert np.allclose(rem_24.state.linear_power[0], ckpt_12.state.linear_power[0], rtol=0.0, atol=1e-12)
    assert np.allclose(rem_24.state.linear_power[-1], ckpt_12.state.linear_power[-1], rtol=0.0, atol=1e-12)
    assert not np.any(np.isnan(rem_24.state.dnbr))
    assert not np.any(np.isnan(rem_24.state.chf))
    # Coluna 0 mistura finito (2.0) e inf -> interpola sem NaN sobre pontos finitos (2.0)
    assert np.allclose(rem_24.state.dnbr[:, 0], 2.0, rtol=0.0, atol=1e-12)
    # Coluna 1 totalmente inf -> preserva inf
    assert bool(np.all(np.isinf(rem_24.state.dnbr[:, 1])))
    assert bool(np.all(np.isinf(rem_24.state.chf[:, 0])))

    # Engrossamento 24 -> 12 (perfil senoidal suave)
    ckpt_24 = src_24.save_checkpoint()
    ckpt_24.state.enthalpy[:, :] = (1.2e6 + 1.0e5 * np.sin(math.pi * xi_n24))[:, None]
    rem_12 = remap_checkpoint_axial(ckpt_24, src_12.geom)
    expected_sin = (1.2e6 + 1.0e5 * np.sin(math.pi * xi_n12))[:, None]
    assert np.allclose(rem_12.state.enthalpy, expected_sin, rtol=1e-6, atol=1e-3)

    # Topologia incompatível (n_ch, n_gap diferente) levanta ValueError
    assy_3x3 = PWRAssembly(n_rods=3, pitch=12.6e-3, rod_diameter=9.5e-3, height=2.0, n_z=12)
    geom_3x3 = assy_3x3.build_geometry()
    with pytest.raises(ValueError, match="n_ch|n_gap|topologia|Compatibilidade|incompat"):
        remap_checkpoint_axial(ckpt_12, geom_3x3)


def test_steady_warm_start_and_transient_from_steady_and_continuation(tmp_path: Path) -> None:
    """Valida warm-start estacionário, partida transiente de estacionário (PKE/decaimento) e continuação."""
    # 1. Caso estacionário base (n_z = 8, sem vareta, sem cinética) -> salva em steady_base_RES/
    steady_yaml = tmp_path / "steady_base.yaml"
    steady_yaml.write_text(
        """
case:
  name: steady_base
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 2.0 m
  n_z: 8
  boundary_condition: symmetry
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3000.0
  t_inlet: 292 C
  q_rod_avg: 18 kW/m
fluid:
  source: analytic
fuel:
  enabled: false
solver:
  two_phase: false
""",
        encoding="utf-8",
    )
    res_base = run_input_file(steady_yaml, workdir=tmp_path, save_bundle=True)
    res_base_dir = tmp_path / "steady_base_RES"
    assert (res_base_dir / "checkpoint.npz").is_file()
    assert res_base.report.mass_balance_error < 1e-12
    assert res_base.report.energy_balance_error < 1e-11

    # 2. Warm-start estacionário com n_z=12 e NOVA potência (20 kW/m): preserva nova potência e simetria 2×2
    warm_yaml = tmp_path / "steady_warm_12.yaml"
    warm_yaml.write_text(
        f"""
case:
  name: steady_warm_12
initial_condition:
  enabled: true
  source: "{res_base_dir.as_posix()}"
  allow_axial_interpolation: true
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 2.0 m
  n_z: 12
  boundary_condition: symmetry
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3000.0
  t_inlet: 292 C
  q_rod_avg: 20 kW/m
fluid:
  source: analytic
fuel:
  enabled: true
  n_fuel_rings: 4
  n_clad_rings: 2
solver:
  two_phase: false
""",
        encoding="utf-8",
    )
    res_warm = run_input_file(warm_yaml, workdir=tmp_path, save_bundle=True)
    assert res_warm.report.converged
    assert res_warm.report.mass_balance_error < 1e-12
    assert res_warm.report.energy_balance_error < 1e-11
    assert float(np.max(np.abs(res_warm.session.state.cross_flow))) < 1e-12
    # Temperatura de saída sobe com o aumento de 18 -> 20 kW/m (nova CC preservada)
    assert float(np.mean(res_warm.session.state.temperature[-1, :])) > float(
        np.mean(res_base.session.state.temperature[-1, :])
    )

    # 3. Transiente partindo de `steady_base_RES` (sem fuel/kinetics no checkpoint) + n_z=10 (interpolado)
    tr1_yaml = tmp_path / "tr_part1.yaml"
    tr1_yaml.write_text(
        f"""
case:
  name: tr_part1
initial_condition:
  enabled: true
  source: "{res_base_dir.as_posix()}"
  allow_axial_interpolation: true
  reset_time: true
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 2.0 m
  n_z: 10
  boundary_condition: symmetry
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3000.0
  t_inlet: 292 C
  q_rod_avg: 18 kW/m
fluid:
  source: analytic
fuel:
  enabled: true
  n_fuel_rings: 4
  n_clad_rings: 2
solver:
  two_phase: false
transient:
  enabled: true
  t_start: 0.0
  t_end: 0.5
  dt: 0.25
  interpolation: linear
  kinetics:
    enabled: true
    preset: pwr_uo2_boc
    rho_ext:
      - [0.0, "0 pcm"]
      - [0.5, "-10 pcm"]
  decay_heat:
    enabled: true
    preset: ans51_1979_u235_thermal
""",
        encoding="utf-8",
    )
    res_tr1 = run_input_file(tr1_yaml, workdir=tmp_path, save_bundle=True)
    tr1_res_dir = tmp_path / "tr_part1_RES"
    assert (tr1_res_dir / "checkpoint.npz").is_file()
    assert res_tr1.session.fuel_state is not None
    assert res_tr1.session.kinetics_state is not None
    assert res_tr1.transient is not None
    assert res_tr1.transient.converged_all is True
    assert res_tr1.transient.max_mass_balance_error < 1e-12
    assert res_tr1.transient.max_energy_balance_error < 1e-11
    assert float(np.max(np.abs(res_tr1.session.state.cross_flow))) < 1e-12
    assert res_tr1.session.time == pytest.approx(0.5)

    # 4. Continuação transiente 0.5 -> 1.0 s (reset_time: false)
    tr2_yaml = tmp_path / "tr_part2.yaml"
    tr2_yaml.write_text(
        f"""
case:
  name: tr_part2
initial_condition:
  enabled: true
  source: "{tr1_res_dir.as_posix()}"
  allow_axial_interpolation: true
  reset_time: false
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 2.0 m
  n_z: 10
  boundary_condition: symmetry
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3000.0
  t_inlet: 292 C
  q_rod_avg: 18 kW/m
fluid:
  source: analytic
fuel:
  enabled: true
  n_fuel_rings: 4
  n_clad_rings: 2
solver:
  two_phase: false
transient:
  enabled: true
  t_start: 0.5
  t_end: 1.0
  dt: 0.25
  interpolation: linear
  kinetics:
    enabled: true
    preset: pwr_uo2_boc
    rho_ext:
      - [0.5, "-10 pcm"]
      - [1.0, "-20 pcm"]
  decay_heat:
    enabled: true
    preset: ans51_1979_u235_thermal
""",
        encoding="utf-8",
    )
    res_tr2 = run_input_file(tr2_yaml, workdir=tmp_path, save_bundle=True)
    assert res_tr2.session.time == pytest.approx(1.0)
    assert res_tr2.transient is not None
    assert res_tr2.transient.converged_all is True
    assert res_tr2.transient.max_mass_balance_error < 1e-12
    assert res_tr2.transient.max_energy_balance_error < 1e-11
    assert float(np.max(np.abs(res_tr2.session.state.cross_flow))) < 1e-12

    # 5. Rejeição quando allow_axial_interpolation: false com n_z distinto
    bad_interp_yaml = tmp_path / "bad_no_interp.yaml"
    bad_interp_yaml.write_text(
        warm_yaml.read_text(encoding="utf-8").replace(
            "allow_axial_interpolation: true", "allow_axial_interpolation: false"
        ),
        encoding="utf-8",
    )
    with pytest.raises((ValueError, InputValidationError)):
        run_input_file(bad_interp_yaml, workdir=tmp_path, save_bundle=False)

    # 6. Rejeição quando (n_ch, n_gap) difere (n_rods 2 -> 3)
    bad_topo_yaml = tmp_path / "bad_topo.yaml"
    bad_topo_yaml.write_text(
        warm_yaml.read_text(encoding="utf-8").replace("n_rods: 2", "n_rods: 3"),
        encoding="utf-8",
    )
    with pytest.raises((ValueError, InputValidationError)):
        run_input_file(bad_topo_yaml, workdir=tmp_path, save_bundle=False)
