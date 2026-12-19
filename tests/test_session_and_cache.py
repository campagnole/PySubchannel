from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from pysubchannel.backends.base import SolverConfig
from pysubchannel.core.builders import PWRAssembly
from pysubchannel.core.fuel import FuelRodSpec
from pysubchannel.core.properties import (
    build_analytic_pwr_table,
    build_or_load_iapws_table,
    load_fluid_table,
    save_fluid_table,
)
from pysubchannel.core.state import FluidTable2D
from pysubchannel.coupling.base import CouplableThermalHydraulics
from pysubchannel.session import SubchannelSession


def test_fluid_table_npz_roundtrip_and_fast_load(tmp_path: Path) -> None:
    """Valida serialização binária `.npz` bit-a-bit e carregamento rápido de FluidTable2D."""
    fluid = build_analytic_pwr_table(n_p=30, n_h=166)
    cache_file = save_fluid_table(fluid, tmp_path / "pwr_table")
    assert cache_file.suffix == ".npz"
    assert cache_file.exists()

    t0 = time.perf_counter()
    loaded = load_fluid_table(cache_file)
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    assert loaded.p_min == fluid.p_min
    assert loaded.p_max == fluid.p_max
    assert loaded.dp == fluid.dp
    assert loaded.h_min == fluid.h_min
    assert loaded.h_max == fluid.h_max
    assert loaded.dh == fluid.dh

    for field_name in (
        "rho",
        "temp",
        "mu",
        "k",
        "cp",
        "t_sat",
        "h_f",
        "h_g",
        "rho_f",
        "rho_g",
        "mu_f",
        "mu_g",
        "sigma",
    ):
        arr_orig = getattr(fluid, field_name)
        arr_load = getattr(loaded, field_name)
        assert arr_load.dtype == np.float64
        assert arr_load.flags["C_CONTIGUOUS"]
        assert np.array_equal(arr_orig, arr_load)

    # Limite folgado para CI sob carga; tipicamente < 2 ms localmente
    assert elapsed_ms < 250.0


def test_build_or_load_iapws_table_uses_cache_without_coolprop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Garante que `build_or_load_iapws_table` carrega cache existente sem invocar CoolProp."""
    fluid = build_analytic_pwr_table(n_p=12, n_h=40)
    cache_path = fluid.save_npz(tmp_path / "cached_iapws.npz")

    def _forbid_build(*args: object, **kwargs: object) -> FluidTable2D:
        raise AssertionError("build_iapws_table não deveria ser chamado quando o cache existe.")

    monkeypatch.setattr("pysubchannel.core.properties.build_iapws_table", _forbid_build)
    loaded = build_or_load_iapws_table(cache_path)
    assert np.array_equal(loaded.rho, fluid.rho)


def test_fluid_table_load_npz_rejects_corrupt_or_wrong_version(tmp_path: Path) -> None:
    """Valida proteção contra arquivos ausentes, incompletos ou com versão incompatível."""
    with pytest.raises(FileNotFoundError):
        FluidTable2D.load_npz(tmp_path / "inexistente.npz")

    bad_ver = tmp_path / "bad_ver.npz"
    np.savez(bad_ver, format_version=np.array([99], dtype=np.int32), bounds=np.zeros(6))
    with pytest.raises(ValueError, match="não suportada"):
        FluidTable2D.load_npz(bad_ver)


def test_session_couplable_lifecycle_two_phase_and_conservation() -> None:
    """Valida `SubchannelSession` em modo bifásico + vareta 1D e contratos multifísicos."""
    assembly = PWRAssembly(
        n_rods=3,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=3.66,
        n_z=12,
        guide_tube_positions=((1, 1),),
        guide_tube_diameter=11.0e-3,
    )
    fluid = build_analytic_pwr_table(constant_properties=False)
    config = SolverConfig(
        max_outer_iter=200,
        tol_pressure=1e-9,
        tol_enthalpy=1e-9,
        two_phase=True,
        void_model="drift_flux",
        subcooled_boiling=True,
    )
    session: CouplableThermalHydraulics = SubchannelSession.from_assembly(
        assembly,
        fluid,
        config=config,
        fuel_spec=FuelRodSpec(n_fuel_rings=8, n_clad_rings=3),
    )

    m_in = 3200.0 * session.geom.area  # type: ignore[attr-defined]
    h_in = np.full(session.geom.n_ch, 1.38e6, dtype=np.float64)  # type: ignore[attr-defined]
    session.set_inlet_bc(m_in, h_in, pressure_out=15.5e6)

    q_rod = np.full((assembly.n_z, assembly.n_rods, assembly.n_rods), 24.0e3, dtype=np.float64)
    q_rod[:, 0, 0] *= 1.30
    session.set_linear_power(q_rod)

    metrics = session.solve()
    assert metrics["mass_balance_error"] < 1e-12
    assert metrics["energy_balance_error"] < 1e-11
    assert metrics["max_t_fuel_centerline"] > metrics["max_t_clad_outer"] > 580.0

    # Feedback neutrônico (SI, cópias seguras)
    neut = session.get_neutronics_feedback()
    assert set(neut.keys()) == {"t_fuel", "t_cool", "rho_cool"}
    assert neut["t_fuel"].shape == (assembly.n_z, assembly.n_rods * assembly.n_rods)
    assert neut["t_cool"].shape == (assembly.n_z, (assembly.n_rods + 1) ** 2)
    assert neut["rho_cool"].shape == neut["t_cool"].shape
    assert np.all(neut["rho_cool"] > 100.0)

    # Mutar o retorno externo não pode corromper o estado interno da sessão
    original_t_fuel = neut["t_fuel"][0, 0]
    neut["t_fuel"][:, :] = -1.0
    assert session.get_neutronics_feedback()["t_fuel"][0, 0] == original_t_fuel

    # Fronteira termo-estrutural com shapes consistentes por vareta
    struct = session.get_structural_boundary()
    assert set(struct.keys()) == {"t_clad_outer", "pressure", "htc", "t_bulk"}
    assert (
        struct["t_clad_outer"].shape
        == struct["pressure"].shape
        == struct["htc"].shape
        == struct["t_bulk"].shape
    )
    assert struct["pressure"].shape == (assembly.n_z, assembly.n_rods * assembly.n_rods)
    assert np.all(struct["pressure"] > 15.0e6)
    assert np.all(struct["htc"] > 1000.0)
    assert np.all(struct["t_bulk"] > 500.0)

    # Resposta para códigos de sistema (FMI)
    sys_resp = session.get_system_response()
    assert sys_resp["delta_p_core"] > 0.0
    assert sys_resp["h_out_mixed"] > 1.38e6
    dz_uniform = assembly.height / assembly.n_z
    q_expected = float(np.sum(q_rod[:, ~assembly.guide_tube_mask()] * dz_uniform))
    assert np.isclose(sys_resp["total_power_w"], q_expected, rtol=1e-12)

    # Warm-start: segunda resolução converge em menos iterações preservando o resultado
    metrics_warm = session.solve()
    assert metrics_warm["iterations"] <= metrics["iterations"]
    assert metrics_warm["mass_balance_error"] < 1e-12
    assert metrics_warm["energy_balance_error"] < 1e-11


def test_session_validation_and_transient_guard() -> None:
    """Garante mensagens claras para entradas inválidas e contrato de passo transiente."""
    assembly = PWRAssembly(n_rods=2, pitch=12.6e-3, rod_diameter=9.5e-3, height=1.0, n_z=4)
    session = SubchannelSession.from_assembly(assembly, build_analytic_pwr_table())

    with pytest.raises(ValueError, match="Condições de contorno"):
        session.solve()

    with pytest.raises(ValueError, match="positivo"):
        session.solve(dt=0.0)

    with pytest.raises(ValueError, match="Condições de contorno"):
        session.solve(dt=0.01)

    with pytest.raises(ValueError, match="não negativo"):
        session.set_linear_power(np.full((4, 9), -1.0))

    with pytest.raises(ValueError, match="estritamente positivo"):
        session.set_inlet_bc(np.zeros(9), np.full(9, 1.3e6), 15.5e6)
