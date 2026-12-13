import json
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from pysubchannel.gui.server import create_server
from pysubchannel.gui.service import SimulationRequest, SimulationService


def test_gui_service_pwr_3x3_conservation_and_fuel(tmp_path: Path):
    """Valida execução via SimulationService no preset PWR 3x3 com conservação exata e vareta 1D."""
    svc = SimulationService(output_dir=tmp_path)
    req = SimulationRequest.from_dict(
        {
            "preset": "pwr_3x3",
            "n_z": 12,
            "fluid_source": "analytic",
            "solve_fuel": True,
        }
    )
    res = svc.run_simulation(req)

    assert res["meta"]["n_rods"] == 3
    assert res["meta"]["n_ch"] == 16
    assert res["meta"]["n_z"] == 12
    assert res["meta"]["solve_fuel"] is True
    assert res["summary"]["mass_conservation_rel_err"] < 1e-12
    assert res["summary"]["energy_conservation_rel_err"] < 1e-11
    assert res["summary"]["max_void"] > 0.0
    assert res["summary"]["f_delta_h"] > 1.0
    assert res["summary"]["f_q"] > 1.0
    assert "f_delta_h" in res["fields_cell"]
    assert "f_q" in res["fields_cell"]
    assert "f_delta_h" in res["fields_node"]
    assert "f_delta_h" in res["outlet_table"][0]
    assert res["fuel"] is not None
    assert len(res["fuel"]["t_radial_K"]) == 12
    assert len(res["outlet_table"]) == 16

    # Testa exportação VTK via serviço
    exported = svc.export_last_vtk()
    assert len(exported["files"]) == 2
    for item in exported["files"]:
        assert Path(item["path"]).is_file()


def test_gui_service_psbt_presets(tmp_path: Path):
    """Valida presets PSBT S1 e B5 retornando métricas de benchmark e conservação exata."""
    svc = SimulationService(output_dir=tmp_path)

    res_s1 = svc.run_simulation(
        SimulationRequest.from_dict(
            {"preset": "psbt_s1_12223", "n_z": 16, "fluid_source": "analytic"}
        )
    )
    assert res_s1["meta"]["mode"] == "psbt_s1"
    assert res_s1["benchmark"] is not None
    assert res_s1["benchmark"]["run_id"] == "1.2223"
    assert res_s1["summary"]["mass_conservation_rel_err"] < 1e-12
    assert res_s1["summary"]["energy_conservation_rel_err"] < 1e-11

    res_b5 = svc.run_simulation(
        SimulationRequest.from_dict(
            {"preset": "psbt_b5_51121", "n_z": 16, "fluid_source": "analytic", "solve_fuel": False}
        )
    )
    assert res_b5["meta"]["mode"] == "psbt_b5"
    assert res_b5["meta"]["n_ch"] == 36
    assert res_b5["benchmark"]["run_id"] == "5.1121"
    assert res_b5["summary"]["mass_conservation_rel_err"] < 1e-12
    assert res_b5["summary"]["energy_conservation_rel_err"] < 1e-11


def test_gui_http_endpoints(tmp_path: Path):
    """Testa servidor HTTP local (HTML, /api/presets, /api/simulate, /api/export-vtk e download)."""
    httpd = create_server(host="127.0.0.1", port=0, output_dir=tmp_path)
    port = int(httpd.server_address[1])
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        # 1. Página inicial HTML
        with urlopen(f"{base}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "PySubchannel" in html
            assert "view-select" in html

        # 2. Catálogo de presets
        with urlopen(f"{base}/api/presets") as resp:
            assert resp.status == 200
            presets_payload = json.loads(resp.read().decode("utf-8"))
            ids = [p["id"] for p in presets_payload["presets"]]
            assert "pwr_3x3" in ids
            assert "pwr_17x17_westinghouse" in ids
            assert "pwr_16x16_kwu" in ids
            assert "pwr_16x16_westinghouse" in ids
            assert "psbt_b5_51121" in ids
            assert "psbt_s1_12223" in ids
            arr_ids = [a["id"] for a in presets_payload["guide_tube_arrangements"]]
            assert "westinghouse_17x17" in arr_ids
            assert "kwu_16x16" in arr_ids
            assert "custom" in arr_ids

        # 3. Simulação POST /api/simulate
        req = Request(
            f"{base}/api/simulate",
            data=json.dumps(
                {"preset": "pwr_3x3", "n_z": 10, "fluid_source": "analytic", "solve_fuel": True}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as resp:
            assert resp.status == 200
            sim_data = json.loads(resp.read().decode("utf-8"))
            assert sim_data["summary"]["mass_conservation_rel_err"] < 1e-12
            assert sim_data["summary"]["energy_conservation_rel_err"] < 1e-11

        # 4. Exportação e download VTK
        vtk_req = Request(f"{base}/api/export-vtk", data=b"{}", method="POST")
        with urlopen(vtk_req) as resp:
            assert resp.status == 200
            vtk_data = json.loads(resp.read().decode("utf-8"))
            assert len(vtk_data["files"]) == 2
            dl_url = vtk_data["files"][0]["download_url"]

        with urlopen(f"{base}{dl_url}") as resp:
            assert resp.status == 200
            vtu_content = resp.read().decode("utf-8")
            assert "<VTKFile" in vtu_content

        # 5. Validação de entrada inválida retorna 400
        bad_req = Request(
            f"{base}/api/simulate",
            data=json.dumps({"preset": "pwr_custom", "pitch_mm": 8.0, "rod_diameter_mm": 9.5}).encode(
                "utf-8"
            ),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as exc_info:
            urlopen(bad_req)
        assert exc_info.value.code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3.0)


def test_gui_service_full_16x16_17x17_and_custom_guide_tubes(tmp_path: Path):
    """Valida elementos completos 17x17, 16x16 e posições customizadas de tubos guias via GUI."""
    svc = SimulationService(output_dir=tmp_path)

    # 1. Westinghouse 17x17 completo (264 varetas + 25 tubos guias)
    res_17 = svc.run_simulation(
        SimulationRequest.from_dict(
            {
                "preset": "pwr_17x17_westinghouse",
                "n_z": 10,
                "fluid_source": "analytic",
                "solve_fuel": True,
            }
        )
    )
    assert res_17["meta"]["n_rods"] == 17
    assert res_17["meta"]["n_fuel_rods"] == 264
    assert res_17["meta"]["n_guide_tubes"] == 25
    assert res_17["meta"]["n_ch"] == 324
    assert res_17["summary"]["mass_conservation_rel_err"] < 1e-12
    assert res_17["summary"]["energy_conservation_rel_err"] < 1e-11
    # A vareta quente não pode ser um tubo guia
    hot_rod_17 = res_17["fuel"]["hot_rod"]
    assert res_17["geometry"]["pin_types"][hot_rod_17] == "fuel"

    # 2. KWU 16x16-20 completo (236 varetas + 20 tubos guias)
    res_16 = svc.run_simulation(
        SimulationRequest.from_dict(
            {
                "preset": "pwr_16x16_kwu",
                "n_z": 10,
                "fluid_source": "analytic",
                "solve_fuel": False,
            }
        )
    )
    assert res_16["meta"]["n_rods"] == 16
    assert res_16["meta"]["n_fuel_rods"] == 236
    assert res_16["meta"]["n_guide_tubes"] == 20
    assert res_16["meta"]["n_ch"] == 289
    assert res_16["summary"]["mass_conservation_rel_err"] < 1e-12
    assert res_16["summary"]["energy_conservation_rel_err"] < 1e-11

    # 3. Arranjo personalizado com posições de tubos guias escolhidas pelo usuário
    custom_gt = [[1, 1], [1, 4], [4, 1], [4, 4]]
    res_custom = svc.run_simulation(
        SimulationRequest.from_dict(
            {
                "preset": "pwr_custom",
                "n_rods": 6,
                "n_z": 8,
                "guide_tube_arrangement": "custom",
                "guide_tube_positions": custom_gt,
                "guide_tube_diameter_mm": 12.0,
                "fluid_source": "analytic",
                "solve_fuel": True,
            }
        )
    )
    assert res_custom["meta"]["n_rods"] == 6
    assert res_custom["meta"]["n_guide_tubes"] == 4
    assert res_custom["meta"]["n_fuel_rods"] == 32
    assert res_custom["geometry"]["guide_tube_positions"] == custom_gt
    assert res_custom["summary"]["mass_conservation_rel_err"] < 1e-12
    assert res_custom["summary"]["energy_conservation_rel_err"] < 1e-11

    # 4. Posição fora dos limites deve falhar na validação
    with pytest.raises(ValueError):
        svc.run_simulation(
            SimulationRequest.from_dict(
                {
                    "preset": "pwr_custom",
                    "n_rods": 6,
                    "guide_tube_arrangement": "custom",
                    "guide_tube_positions": [[6, 0]],
                    "fluid_source": "analytic",
                }
            )
        )


def test_gui_master_tabs_console_sse_streaming_warnings_and_cancel(tmp_path: Path):
    """Valida 3 abas master (Subcanal/Reator/Acoplamento Soon), Console SSE, aviso AMG e Parar."""
    import time

    from pysubchannel.backends.base import SimulationCancelledError
    from pysubchannel.core.builders import PWRAssembly
    from pysubchannel.core.properties import build_analytic_pwr_table
    from pysubchannel.session import SubchannelSession

    # 1. Cancelamento direto no backend via threading.Event
    assy = PWRAssembly(n_rods=2, pitch=12.6e-3, rod_diameter=9.5e-3, height=1.0, n_z=4)
    sess = SubchannelSession.from_assembly(assy, build_analytic_pwr_table())
    sess.set_inlet_bc(
        3000.0 * sess.geom.area,
        [1.3e6] * sess.geom.n_ch,  # type: ignore[arg-type]
        15.5e6,
    )
    cancel_now = threading.Event()
    cancel_now.set()
    with pytest.raises(SimulationCancelledError):
        sess.solve_monitored(cancel_event=cancel_now)

    # 2. Servidor HTTP: 3 abas master, SSE de convergência + aviso pyamg + botão Parar (/cancel)
    httpd = create_server(host="127.0.0.1", port=0, output_dir=tmp_path)
    port = int(httpd.server_address[1])
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        # HTML contém 3 abas master, badge Soon, Dakota sob Subcanal, Console e botão Parar
        with urlopen(f"{base}/") as resp:
            html = resp.read().decode("utf-8")
            assert 'data-master="subchannel"' in html
            assert 'data-master="core"' in html
            assert 'data-master="coupling"' in html
            assert "Subcanal" in html
            assert "Reator Completo" in html
            assert "Acoplamento" in html
            assert "Soon" in html
            assert 'id="pill-opt"' in html and 'data-master-scope="subchannel"' in html
            assert 'id="view-console"' in html
            assert 'id="console-conv-canvas"' in html
            assert 'id="stop-btn"' in html
            assert 'id="pyamg-inline-warn"' in html

        # 3. Execução assíncrona com streaming SSE e aviso proativo do pyamg
        from pysubchannel.gui.service import is_pyamg_available

        chosen_solver = "pcg_pyamg" if is_pyamg_available() else "pcg_2level"
        start_req = Request(
            f"{base}/api/simulate/start",
            data=json.dumps(
                {
                    "preset": "core_beavrs_quarter_zooming",
                    "n_z": 10,
                    "fluid_source": "analytic",
                    "solve_fuel": False,
                    "core_linear_solver": chosen_solver,
                    "core_zoom_assemblies": "7,8",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(start_req) as resp:
            assert resp.status == 200
            started = json.loads(resp.read().decode("utf-8"))
            job_id = started["job_id"]
            assert started["status"] == "running"

        events: list[dict[str, object]] = []
        with urlopen(f"{base}/api/simulate/stream/{job_id}", timeout=30) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if line.startswith("data:"):
                    ev = json.loads(line[5:].strip())
                    events.append(ev)
                    if ev.get("type") in ("done", "cancelled", "error"):
                        break

        types = [ev.get("type") for ev in events]
        assert "log" in types
        assert "progress" in types
        assert "done" in types
        if chosen_solver == "pcg_pyamg":
            warn_msgs = [
                str(ev.get("message", ""))
                for ev in events
                if ev.get("type") == "log" and ev.get("level") == "warn"
            ]
            assert any("pcg_pyamg" in m for m in warn_msgs)
        done_ev = next(ev for ev in events if ev.get("type") == "done")
        res_payload = done_ev["result"]
        assert isinstance(res_payload, dict)
        assert res_payload["summary"]["mass_conservation_rel_err"] < 1e-12

        with urlopen(f"{base}/api/simulate/status/{job_id}") as resp:
            st = json.loads(resp.read().decode("utf-8"))
            assert st["status"] == "done"
            assert st["has_result"] is True

        # 4. Parada (STOP) de uma simulação pesada em andamento (1/4 BEAVRS pin-by-pin)
        heavy_req = Request(
            f"{base}/api/simulate/start",
            data=json.dumps(
                {
                    "preset": "core_beavrs_quarter_pin_by_pin",
                    "n_z": 12,
                    "fluid_source": "analytic",
                    "solve_fuel": False,
                    "max_outer_iter": 80,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(heavy_req) as resp:
            heavy_job = json.loads(resp.read().decode("utf-8"))["job_id"]

        # Dispara cancelamento assim que o worker inicia
        t_cancel = time.perf_counter()
        cancel_sent = False
        terminal_type = None
        with urlopen(f"{base}/api/simulate/stream/{heavy_job}", timeout=30) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                ev = json.loads(line[5:].strip())
                if not cancel_sent and ev.get("type") in ("log", "progress"):
                    cancel_req = Request(
                        f"{base}/api/simulate/cancel",
                        data=json.dumps({"job_id": heavy_job}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlopen(cancel_req) as c_resp:
                        assert c_resp.status == 200
                        c_data = json.loads(c_resp.read().decode("utf-8"))
                        assert c_data["cancelling"] is True
                    cancel_sent = True
                if ev.get("type") in ("done", "cancelled", "error"):
                    terminal_type = ev.get("type")
                    break

        assert cancel_sent is True
        assert terminal_type == "cancelled"
        assert (time.perf_counter() - t_cancel) < 15.0

        with urlopen(f"{base}/api/simulate/status/{heavy_job}") as resp:
            st_c = json.loads(resp.read().decode("utf-8"))
            assert st_c["status"] == "cancelled"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3.0)
