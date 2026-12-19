from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pytest

from pysubchannel.backends.base import SolverConfig
from pysubchannel.core.builders import build_pwr_square_bundle
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.gui.server import create_server
from pysubchannel.io.cli import main as cli_main
from pysubchannel.io.input_file import SimulationInput
from pysubchannel.io.runner import run_simulation_input
from pysubchannel.io.schedules import PowerField3DSchedule, TimeSchedule
from pysubchannel.io.schema import InputValidationError
from pysubchannel.io.transient_runner import TransientRunner, TransientScheduleBundle
from pysubchannel.session import SubchannelSession


def test_transient_yaml_parsing_banana_and_roundtrip(tmp_path: Path) -> None:
    # 1. Round-trip válido com unidades (pcm, $, min, yr)
    yaml_ok = """
case:
  name: test_tr_ok
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 1.2 m
  n_z: 6
operating:
  pressure_out: 15.5 MPa
  mass_flux: 2800.0
  t_inlet: 295 C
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
  t_start: 0.0 s
  t_end: 1 min
  dt: 0.5 s
  kinetics:
    enabled: true
    preset: u235_thermal_keepin
    alpha_doppler: -3.0 pcm/K
    rho_ext:
      - [0.0, "$0.0"]
      - [0.5, "+$0.25"]
      - [1.0, "-$0.50"]
  decay_heat:
    enabled: true
    preset: ans51_1979_u235_thermal
    operating_time_s: 1 yr
"""
    sim = SimulationInput.from_yaml(yaml_ok)
    assert sim.transient is not None
    assert sim.transient.t_end == pytest.approx(60.0)
    assert sim.transient.decay_heat.operating_time_s == pytest.approx(365.0 * 86400.0, rel=1e-2)
    assert sim.transient.kinetics.rho_ext is not None
    assert sim.transient.kinetics.rho_ext[1][1] == pytest.approx(0.25 * 0.0065)
    assert sim.transient.kinetics.rho_ext[2][1] == pytest.approx(-0.50 * 0.0065)
    # Round-trip
    sim2 = SimulationInput.from_dict(sim.to_dict())
    assert sim2.transient is not None
    assert sim2.transient.kinetics.enabled is True
    assert sim2.transient.decay_heat.enabled is True

    # 2. Exclusividade mútua: kinetics.enabled vs power_factor
    bad_kin = yaml_ok.replace("  decay_heat:", "  power_factor: [[0.0, 1.0], [1.0, 0.5]]\n  decay_heat:")
    with pytest.raises(InputValidationError, match="Exclusividade mútua"):
        SimulationInput.from_yaml(bad_kin)

    # 3. Exclusividade mútua: decay_heat (sem PKE) vs power_3d_file
    bad_dh = """
geometry: {type: bundle, n_rods: 2, pitch: 12.6 mm, rod_diameter: 9.5 mm, height: 1.0 m, n_z: 4}
operating: {pressure_out: 15.5 MPa, mass_flux: 2500.0, t_inlet: 295 C, q_rod_avg: 15 kW/m}
transient:
  enabled: true
  t_end: 2 s
  dt: 0.5 s
  power_3d_file: p.npz
  decay_heat: {enabled: true}
"""
    with pytest.raises(InputValidationError, match="power_3d_file"):
        SimulationInput.from_yaml(bad_dh)

    # 4. spider_position sem core/spider
    bad_sp = """
geometry: {type: bundle, n_rods: 2, pitch: 12.6 mm, rod_diameter: 9.5 mm, height: 1.0 m, n_z: 4}
operating: {pressure_out: 15.5 MPa, mass_flux: 2500.0, t_inlet: 295 C, q_rod_avg: 15 kW/m}
transient:
  enabled: true
  t_end: 2 s
  dt: 0.5 s
  spider_position: [[0, 0], [2, 1]]
"""
    with pytest.raises(InputValidationError, match="spider"):
        SimulationInput.from_yaml(bad_sp)

    # 5. heater_tube com n_insulator_rings > 0 sem insulator_material
    bad_ht = """
geometry: {type: bundle, n_rods: 2, pitch: 12.6 mm, rod_diameter: 9.5 mm, height: 1.0 m, n_z: 4}
operating: {pressure_out: 15.5 MPa, mass_flux: 2500.0, t_inlet: 295 C, q_rod_avg: 15 kW/m}
fuel:
  enabled: true
  rod_type: heater_tube
  r_clad_inner: 4.1 mm
  r_clad_outer: 4.75 mm
  n_insulator_rings: 4
"""
    with pytest.raises(InputValidationError, match="insulator_material"):
        SimulationInput.from_yaml(bad_ht)


def test_schedules_and_power_field_3d(tmp_path: Path) -> None:
    s_lin = TimeSchedule.from_pairs([[0.0, 1.0], [2.0, 3.0]], interpolation="linear")
    assert s_lin.evaluate(-1.0) == pytest.approx(1.0)
    assert s_lin.evaluate(1.0) == pytest.approx(2.0)
    assert s_lin.evaluate(5.0) == pytest.approx(3.0)

    s_step = TimeSchedule.from_pairs([[0.0, 1.0], [2.0, 3.0]], interpolation="step")
    assert s_step.evaluate(1.5) == pytest.approx(1.0)
    assert s_step.evaluate(2.0) == pytest.approx(3.0)

    csv_p = tmp_path / "curve.csv"
    csv_p.write_text("time,value\n0.0 s,100 pcm\n1.0 s,200 pcm\n", encoding="utf-8")
    s_csv = TimeSchedule.from_csv(csv_p, value_quantity="reactivity")
    assert s_csv.evaluate(0.5) == pytest.approx(150.0e-5)

    # .npz PowerField3DSchedule
    npz_p = tmp_path / "p3d.npz"
    p_arr = np.stack([np.full((4, 2, 2), 10000.0), np.full((4, 2, 2), 20000.0)], axis=0)
    np.savez(npz_p, times=np.array([0.0, 2.0]), power=p_arr)
    with PowerField3DSchedule(npz_p, interpolation="linear") as ps:
        assert float(np.mean(ps.evaluate(1.0))) == pytest.approx(15000.0)

    # mismatch shape
    bad_npz = tmp_path / "bad_p3d.npz"
    np.savez(bad_npz, times=np.array([0.0, 1.0, 2.0]), power=p_arr)
    with pytest.raises(ValueError, match="instantes"):
        PowerField3DSchedule(bad_npz)

    # .h5 fatiado (skip se h5py ausente)
    h5py = pytest.importorskip("h5py")
    h5_p = tmp_path / "p3d.h5"
    with h5py.File(h5_p, "w") as hf:
        hf.create_dataset("times", data=np.array([0.0, 2.0]))
        hf.create_dataset("power", data=p_arr)
    with PowerField3DSchedule(h5_p, interpolation="linear") as ps_h5:
        assert float(np.mean(ps_h5.evaluate(0.5))) == pytest.approx(12500.0)


def test_transient_runner_exports_rollback_and_cli(tmp_path: Path) -> None:
    yaml_text = f"""
case:
  name: cli_tr_smoke
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 1.0 m
  n_z: 6
operating:
  pressure_out: 15.5 MPa
  mass_flux: 2500.0
  t_inlet: 295 C
  q_rod_avg: 12 kW/m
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
  t_start: 0.0 s
  t_end: 1.0 s
  dt: 0.5 s
  power_factor: [[0.0, 1.0], [1.0, 1.15]]
outputs:
  directory: "{(tmp_path / 'out').as_posix()}"
  summary_json: true
  timeseries_csv: true
  vtk_pvd: true
  checkpoint_interval: 0.5 s
"""
    sim = SimulationInput.from_yaml(yaml_text)
    res = run_simulation_input(sim)
    assert res.transient is not None
    assert res.transient.converged_all is True
    assert res.transient.max_mass_balance_error < 1e-12
    assert res.transient.max_energy_balance_error < 1e-11

    out_dir = tmp_path / "out"
    csv_path = out_dir / "cli_tr_smoke_timeseries.csv"
    pvd_path = out_dir / "cli_tr_smoke.pvd"
    json_path = out_dir / "cli_tr_smoke_summary.json"
    assert csv_path.is_file()
    assert pvd_path.is_file()
    assert json_path.is_file()
    assert ET.parse(pvd_path).getroot().tag == "VTKFile"
    summary_data = json.loads(json_path.read_text(encoding="utf-8"))
    assert "transient" in summary_data
    assert "timeseries_csv" in summary_data["exported_files"]
    assert "vtk_pvd" in summary_data["exported_files"]
    assert any(p.suffix == ".npz" for p in out_dir.iterdir())

    # CLI db kinetics
    assert cli_main(["db", "kinetics"]) == 0
    assert cli_main(["db", "kinetics", "ans73_11g"]) == 0

    # Rollback em não-convergência termina imediatamente (sem loop infinito)
    geom = build_pwr_square_bundle(n_rods=2, pitch=12.6e-3, rod_diameter=9.5e-3, height=1.0, n_z=4)
    fluid = build_analytic_pwr_table()
    cfg = SolverConfig(
        two_phase=False,
        tol_pressure=1e-8,
        tol_enthalpy=1e-8,
        transient_auto_substep=False,
    )
    sess = SubchannelSession(geom, fluid, config=cfg, n_rods_side=2)
    q_rod = np.full((4, 2, 2), 10000.0)
    m_in = np.full(geom.n_ch, 0.25)
    h_in = np.full(geom.n_ch, 1.30e6)
    sess.set_linear_power(q_rod)
    sess.set_inlet_bc(m_in, h_in, 15.5e6)
    sess.solve_monitored(dt=None)
    sess.config = SolverConfig(
        two_phase=False,
        tol_pressure=1e-30,
        tol_enthalpy=1e-30,
        transient_auto_substep=False,
    )
    rb_res = TransientRunner.run(
        sess,
        TransientScheduleBundle(t_start=0.0, t_end=2.0, dt=0.5),
        m_in_base=m_in,
        h_in_base=h_in,
        p_out_base=15.5e6,
        q_ch_base=sess.state.linear_power.copy(),
        q_rod_base=q_rod,
    )
    assert rb_res.converged_all is False
    assert len(rb_res.records) == 2  # t=0 e apenas 1 tentativa falha


def _http_json(url: str, *, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return int(err.code), json.loads(err.read().decode("utf-8"))


def _read_sse_final_event(url: str, timeout: float = 60.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            ev = json.loads(line.removeprefix("data:").strip())
            if ev.get("type") in ("done", "error", "cancelled"):
                return ev
    raise AssertionError("Stream SSE encerrou sem evento final.")


def test_gui_transient_endpoints_and_roundtrip(tmp_path: Path) -> None:
    workdir = tmp_path / "work"
    workdir.mkdir()
    server = create_server(host="127.0.0.1", port=0, workdir=workdir)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        st, ex_payload = _http_json(f"{base}/api/examples")
        assert st == 200
        tr_theme = next(t for t in ex_payload["themes"] if t["theme"] == "transients")
        assert len(tr_theme["items"]) >= 4

        st, dbs = _http_json(f"{base}/api/databases")
        assert st == 200
        assert "kinetics" in dbs
        assert len(dbs["kinetics"]["delayed_presets"]) >= 4

        good_yaml = """
case:
  name: tr_http_test
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 1.2 m
  n_z: 6
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3500.0
  t_inlet: 296 C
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
  t_end: 1.0
  dt: 0.5
  interpolation: linear
  power_factor:
    - [0.0, 1.0]
    - [1.0, 1.1]
outputs:
  vtk_pvd: true
"""
        st, started = _http_json(
            f"{base}/api/case/start",
            method="POST",
            body={"yaml": good_yaml, "case_file": str(workdir / "tr_http_test.yaml")},
        )
        assert st == 200
        job_id = started["job_id"]

        final_ev = _read_sse_final_event(f"{base}/api/simulate/stream/{job_id}")
        assert final_ev["type"] == "done"
        final_result = final_ev["result"]
        assert final_result["summary"]["converged"] is True
        res_dir = workdir / "tr_http_test_RES"
        assert (res_dir / "transient_frames.json").is_file()
        assert (res_dir / "checkpoint.npz").is_file()

        st, frame0 = _http_json(f"{base}/api/transient/frame/0")
        assert st == 200
        assert frame0["t_s"] == pytest.approx(0.0)
        assert frame0["fields_cell"] is not None
        assert frame0["fields_node"] is not None
        assert frame0["fuel"] is not None

        n_fr = final_result["transient"]["n_frames"]
        assert n_fr >= 2
        st, frame_last = _http_json(f"{base}/api/transient/frame/{n_fr - 1}")
        assert st == 200
        assert frame_last["t_s"] == pytest.approx(1.0)
        t0_out = np.asarray(frame0["fields_cell"]["temperature_K"], dtype=np.float64)
        tl_out = np.asarray(frame_last["fields_cell"]["temperature_K"], dtype=np.float64)
        assert float(np.max(np.abs(tl_out - t0_out))) > 1e-2
        f0_cl = np.asarray(frame0["fuel"]["t_fuel_centerline_K"], dtype=np.float64)
        fl_cl = np.asarray(frame_last["fuel"]["t_fuel_centerline_K"], dtype=np.float64)
        assert float(np.max(np.abs(fl_cl - f0_cl))) > 1.0

        # Transiente não convergido (ex.: PKE extremo) reporta erro ou converged=False com failure_reason
        bad_yaml = good_yaml.replace(
            "  power_factor:\n    - [0.0, 1.0]\n    - [1.0, 1.1]",
            "  dt_min: 0.5\n  kinetics:\n    enabled: true\n    preset: pwr_uo2_boc\n"
            "    alpha_doppler: \"-3.0 pcm/K\"\n    rho_ext:\n      - [0.0, \"1.0 dk/k\"]\n      - [1.0, \"1.0 dk/k\"]",
        )
        st, bad_started = _http_json(f"{base}/api/case/start", method="POST", body={"yaml": bad_yaml})
        assert st == 200
        bad_ev = _read_sse_final_event(f"{base}/api/simulate/stream/{bad_started['job_id']}")
        if bad_ev["type"] == "done":
            res_bad = bad_ev["result"]
            assert res_bad["summary"]["converged"] is False
            assert res_bad["transient"]["summary"]["converged_all"] is False
            assert res_bad["transient"]["summary"]["failure_reason"]
        else:
            assert bad_ev["type"] == "error"
            assert "cinética pontual" in bad_ev["error"]

        # Recarrega o resultado salvo em tr_http_test_RES e valida playback + exportação CSV/.pvd
        st, loaded = _http_json(
            f"{base}/api/results/load",
            method="POST",
            body={"result_dir": str(res_dir)},
        )
        assert st == 200
        assert loaded["result"]["transient"]["n_frames"] == n_fr

        st, fr_reloaded = _http_json(f"{base}/api/transient/frame/{n_fr - 1}")
        assert st == 200
        assert fr_reloaded["t_s"] == pytest.approx(1.0)

        st, exp = _http_json(f"{base}/api/export-transient", method="POST", body={"include_pvd": True})
        assert st == 200
        by_kind = {f["kind"]: f for f in exp["files"]}
        assert "timeseries_csv" in by_kind and "vtk_pvd_zip" in by_kind

        with urllib.request.urlopen(f"{base}{by_kind['timeseries_csv']['download_url']}") as r:
            assert r.status == 200
            assert "min_dnbr" in r.read().decode("utf-8")

        zip_bytes = urllib.request.urlopen(f"{base}{by_kind['vtk_pvd_zip']['download_url']}").read()
        zpath = tmp_path / "dl.zip"
        zpath.write_bytes(zip_bytes)
        with zipfile.ZipFile(zpath) as zf:
            names = zf.namelist()
            assert any(n.endswith(".pvd") for n in names)
            assert any(n.endswith(".vtu") for n in names)

        # Proteção contra path traversal em /api/download-artifact
        st_bad, _ = _http_json(f"{base}/api/download-artifact?path=..%2Fsecret.csv")
        assert st_bad in (400, 403, 404)
    finally:
        server.shutdown()
        server.server_close()
