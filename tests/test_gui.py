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
            assert "pwr_16x16_angra1_ngf" in ids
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


def test_gui_new_core_presets_nuscale_custom_and_heterogeneous(tmp_path: Path):
    """Valida os novos presets NuScale, SMR Customizado, Núcleo Heterogêneo e controles sidebar v0.3.2."""
    svc = SimulationService(output_dir=tmp_path)

    # 1. Núcleo 3x3 Heterogêneo + Anômalo (v0.3.2)
    res_het = svc.run_simulation(
        SimulationRequest.from_dict(
            {
                "preset": "core_heterogeneous_mixed",
                "n_z": 12,
                "fluid_source": "analytic",
                "solve_fuel": True,
                "max_outer_iter": 100,
            }
        )
    )
    assert res_het["meta"]["mode"] == "core"
    assert res_het["summary"]["mass_conservation_rel_err"] < 1e-12
    assert res_het["summary"]["energy_conservation_rel_err"] < 1e-11
    assert res_het["core"]["is_heterogeneous"] is True
    assert res_het["core"]["assembly_type_counts"] == {
        "default": 4,
        "lta_fino_ifm": 4,
        "anomalo_deformado": 1,
    }
    center_row = next(a for a in res_het["core"]["assemblies"] if a["ay"] == 1 and a["ax"] == 1)
    assert center_row["assembly_type"] == "anomalo_deformado"
    assert center_row["has_axial_blockage"] is True

    dd_center = svc.get_last_core_assembly_drilldown(1, 1)
    assert dd_center["assembly_type"] == "anomalo_deformado"
    assert dd_center["has_axial_blockage"] is True
    assert dd_center["fidelity"] == "pin_by_pin"

    vtk_het = svc.export_last_vtk()
    assert len(vtk_het["files"]) == 1
    vtu_bytes = Path(vtk_het["files"][0]["path"]).read_bytes()
    assert b"assembly_type_id" in vtu_bytes

    # 2. Reator SMR NuScale NPM-160 (37 elementos, H = 2,00 m)
    res_nu = svc.run_simulation(
        SimulationRequest.from_dict(
            {
                "preset": "core_nuscale",
                "n_z": 10,
                "fluid_source": "analytic",
                "solve_fuel": False,
                "core_fidelity": "lumped_1ch",
            }
        )
    )
    assert res_nu["core"]["n_assemblies"] == 37
    assert pytest.approx(res_nu["meta"]["height_m"], abs=1e-4) == 2.00
    assert res_nu["summary"]["mass_conservation_rel_err"] < 1e-12
    assert res_nu["summary"]["energy_conservation_rel_err"] < 1e-11

    # 3. Reator SMR Customizado (21 elementos 7x7, H = 2,40 m)
    res_smr = svc.run_simulation(
        SimulationRequest.from_dict(
            {
                "preset": "core_custom_reactor",
                "n_z": 10,
                "fluid_source": "analytic",
                "solve_fuel": False,
                "core_fidelity": "lumped_1ch",
            }
        )
    )
    assert res_smr["core"]["n_assemblies"] == 21
    assert pytest.approx(res_smr["meta"]["height_m"], abs=1e-4) == 2.40
    assert res_smr["summary"]["mass_conservation_rel_err"] < 1e-12
    assert res_smr["summary"]["energy_conservation_rel_err"] < 1e-11

    # 4. Habilitando elementos distintos manualmente na sidebar sobre o mini-núcleo 3x3
    res_ovr = svc.run_simulation(
        SimulationRequest.from_dict(
            {
                "preset": "core_minicore_3x3_zooming",
                "n_z": 8,
                "fluid_source": "analytic",
                "solve_fuel": False,
                "core_fidelity": "lumped_1ch",
                "core_heterogeneous_enabled": True,
                "core_assembly_types_yaml": "lta_teste:\n  rod_diameter: 9.14 mm\n  lower_nozzle_k: 2.5",
                "core_assembly_type_map_spec": "1,1: lta_teste",
            }
        )
    )
    assert res_ovr["core"]["is_heterogeneous"] is True
    assert res_ovr["core"]["assembly_type_counts"] == {"default": 8, "lta_teste": 1}
    assert res_ovr["summary"]["mass_conservation_rel_err"] < 1e-12
    assert res_ovr["summary"]["energy_conservation_rel_err"] < 1e-11


def test_gui_yaml_studio_and_banana_http_endpoints(tmp_path: Path):
    """Valida aba Arquivo YAML, validador Banana, exportação da GUI e execução SSE via HTTP."""
    httpd = create_server(host="127.0.0.1", port=0, output_dir=tmp_path)
    port = int(httpd.server_address[1])
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        # 1. HTML inclui novos controles heterogêneos e Studio Arquivo YAML
        with urlopen(f"{base}/") as resp:
            html = resp.read().decode("utf-8")
            assert 'id="core_heterogeneous_enabled"' in html
            assert 'id="core-types-badge"' in html
            assert 'value="assembly_type_id"' in html
            assert 'id="pill-yaml"' in html
            assert 'id="view-yaml"' in html
            assert 'id="yaml-editor"' in html

        # 2. /api/presets inclui os 3 novos presets de núcleo e catálogo YAML
        with urlopen(f"{base}/api/presets") as resp:
            presets_data = json.loads(resp.read().decode("utf-8"))
            core_ids = {p["id"] for p in presets_data["presets"] if p["mode"] == "core"}
            assert {"core_heterogeneous_mixed", "core_nuscale", "core_custom_reactor"} <= core_ids
            yaml_ids = {p["id"] for p in presets_data["yaml_presets"]}
            assert {"core_heterogeneous_mixed", "core_nuscale", "core_custom_reactor", "pwr_3x3"} <= yaml_ids

        # 3. GET /api/yaml/presets e GET /api/yaml/preset/<id>
        with urlopen(f"{base}/api/yaml/preset/core_nuscale") as resp:
            assert resp.status == 200
            nu_yaml = json.loads(resp.read().decode("utf-8"))
            assert "NuFuel-HTP2" in nu_yaml["yaml"]

        with urlopen(f"{base}/api/yaml/preset/core_heterogeneous_mixed") as resp:
            assert resp.status == 200
            het_yaml_txt = json.loads(resp.read().decode("utf-8"))["yaml"]
            assert "anomalo_deformado" in het_yaml_txt

        # 4. POST /api/yaml/validate — válido e modo Banana
        val_ok_req = Request(
            f"{base}/api/yaml/validate",
            data=json.dumps({"yaml": het_yaml_txt}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(val_ok_req) as resp:
            v_ok = json.loads(resp.read().decode("utf-8"))
            assert v_ok["ok"] is True
            assert v_ok["mode"] == "core"
            assert any("Heterogêneo" in ln for ln in v_ok["summary_lines"])

        banana_yaml = "preset: pwr_3x3\nsolver:\n  void_model: banana\n"
        val_ban_req = Request(
            f"{base}/api/yaml/validate",
            data=json.dumps({"yaml": banana_yaml}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(val_ban_req) as resp:
            v_ban = json.loads(resp.read().decode("utf-8"))
            assert v_ban["ok"] is False
            assert v_ban["has_banana"] is True
            assert "Ops! Isso não está certo" in v_ban["error"]
            assert "Esperamos por algo assim:" in v_ban["error"]
            assert "chexal_lellouche" in v_ban["error"]

        # 5. POST /api/yaml/export gera YAML executável da configuração GUI (round-trip válido)
        exp_req = Request(
            f"{base}/api/yaml/export",
            data=json.dumps(
                {
                    "preset": "core_nuscale",
                    "n_z": 10,
                    "fluid_source": "analytic",
                    "core_fidelity": "lumped_1ch",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(exp_req) as resp:
            exp_data = json.loads(resp.read().decode("utf-8"))
            assert exp_data["mode"] == "core"
            assert exp_data["filename"].endswith(".yaml")
            exported_yaml = exp_data["yaml"]

        reval_req = Request(
            f"{base}/api/yaml/validate",
            data=json.dumps({"yaml": exported_yaml}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(reval_req) as resp:
            assert json.loads(resp.read().decode("utf-8"))["ok"] is True

        # 6. POST /api/yaml/run — modo bundle síncrono e erro 400 Banana
        fast_bundle_yaml = (
            "preset: pwr_3x3\n"
            "geometry:\n  n_z: 8\n"
            "fluid:\n  source: analytic\n"
            "fuel:\n  enabled: false\n"
        )
        run_req = Request(
            f"{base}/api/yaml/run",
            data=json.dumps({"yaml": fast_bundle_yaml}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(run_req) as resp:
            assert resp.status == 200
            run_data = json.loads(resp.read().decode("utf-8"))
            assert run_data["meta"]["source"] == "yaml"
            assert run_data["meta"]["mode"] == "bundle"
            assert run_data["summary"]["mass_conservation_rel_err"] < 1e-12
            assert run_data["summary"]["energy_conservation_rel_err"] < 1e-11

        bad_run_req = Request(
            f"{base}/api/yaml/run",
            data=json.dumps({"yaml": banana_yaml}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as exc_info:
            urlopen(bad_run_req)
        assert exc_info.value.code == 400
        err_body = json.loads(exc_info.value.read().decode("utf-8"))
        assert err_body["banana"] is True
        assert "Ops! Isso não está certo" in err_body["error"]

        # 7. POST /api/yaml/start + SSE streaming em núcleo heterogêneo + VTK export
        fast_het_yaml = (
            "preset: core_heterogeneous_mixed\n"
            "geometry:\n  n_z: 8\n  default_fidelity: lumped_1ch\n  zoom_assemblies: []\n"
            "  assembly_fidelities: {}\n"
            "fluid:\n  source: analytic\n"
            "fuel:\n  enabled: false\n"
        )
        start_req = Request(
            f"{base}/api/yaml/start",
            data=json.dumps({"yaml": fast_het_yaml}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(start_req) as resp:
            started = json.loads(resp.read().decode("utf-8"))
            assert started["status"] == "running"
            assert started["mode"] == "core"
            job_id = started["job_id"]

        sse_events: list[dict[str, object]] = []
        with urlopen(f"{base}/api/simulate/stream/{job_id}", timeout=30) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if line.startswith("data:"):
                    ev = json.loads(line[5:].strip())
                    sse_events.append(ev)
                    if ev.get("type") in ("done", "cancelled", "error"):
                        break

        done_ev = next(ev for ev in sse_events if ev.get("type") == "done")
        het_res = done_ev["result"]
        assert isinstance(het_res, dict)
        assert het_res["meta"]["source"] == "yaml"
        assert het_res["core"]["is_heterogeneous"] is True
        assert het_res["summary"]["mass_conservation_rel_err"] < 1e-12

        vtk_req = Request(f"{base}/api/export-vtk", data=b"{}", method="POST")
        with urlopen(vtk_req) as resp:
            vtk_out = json.loads(resp.read().decode("utf-8"))
            assert len(vtk_out["files"]) == 1
            assert Path(vtk_out["files"][0]["path"]).is_file()
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3.0)


def test_gui_advanced_options_databases_chun_oh_in_materials_and_templates(tmp_path: Path):
    """Valida menu de Opções Avançadas, /api/databases, templates de banco YAML e simulação Anexo A + ATF."""
    httpd = create_server(host="127.0.0.1", port=0, output_dir=tmp_path)
    port = int(httpd.server_address[1])
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        # 1. HTML inclui o menu de Opções Avançadas (Materiais, Grade Anexo A, Física, Solver)
        with urlopen(f"{base}/") as resp:
            html = resp.read().decode("utf-8")
            assert 'id="advanced-options-panel"' in html
            assert 'id="fuel_material"' in html
            assert 'id="clad_material"' in html
            assert 'id="grid_template"' in html
            assert 'value="chun_oh_in"' in html
            assert 'id="grid_strap_thickness_mm"' in html
            assert 'id="grid_mixing_decay_model"' in html
            assert 'id="material-audit-card"' in html
            assert 'id="grid-audit-card"' in html

        # 2. /api/databases e /api/presets expõem bancos YAML modulares e templates de banco
        with urlopen(f"{base}/api/databases") as resp:
            assert resp.status == 200
            db_payload = json.loads(resp.read().decode("utf-8"))
            mat_names = {m["name"] for m in db_payload["materials"]}
            assert {"uo2_95td", "u3si2", "zircaloy_4", "fecral", "m5"} <= mat_names
            tpl_names = {t["name"] for t in db_payload["grid_templates"]}
            assert {"santos_2012_cdtn_asc", "karoutas_1995_as"} <= tpl_names
            assert db_payload["drag_coefficients"]["strap"]["straight"] == 0.90

        with urlopen(f"{base}/api/presets") as resp:
            presets_payload = json.loads(resp.read().decode("utf-8"))
            assert "databases" in presets_payload
            assert "santos_2012_cdtn_5x5" in {p["id"] for p in presets_payload["presets"]}
            yaml_ids = {p["id"] for p in presets_payload["yaml_presets"]}
            assert {"grade_detalhada_materiais", "db:materials_db", "db:grids_db"} <= yaml_ids

        # 3. Templates de bancos YAML carregam e validam no YAML Studio
        for db_id, expected_mode in (("db:materials_db", "materials_db"), ("db:grids_db", "grids_db")):
            with urlopen(f"{base}/api/yaml/preset/{db_id}") as resp:
                tpl_data = json.loads(resp.read().decode("utf-8"))
                assert tpl_data["kind"] == "database"
                tpl_yaml = tpl_data["yaml"]
            val_req = Request(
                f"{base}/api/yaml/validate",
                data=json.dumps({"yaml": tpl_yaml}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(val_req) as resp:
                val_res = json.loads(resp.read().decode("utf-8"))
                assert val_res["ok"] is True
                assert val_res["mode"] == expected_mode

        # 4. Simulação GUI usando Opções Avançadas: Anexo A (chun_oh_in) + Yang-Chung + ATF vs UO2
        common_adv = {
            "preset": "santos_2012_cdtn_5x5",
            "n_z": 10,
            "fluid_source": "analytic",
            "solve_fuel": True,
            "grid_loss_model": "chun_oh_in",
            "grid_strap_thickness_mm": 0.48,
            "grid_strap_shape": "rounded",
            "grid_mixing_decay_model": "yang_chung_1996",
            "max_outer_iter": 150,
        }
        req_uo2 = Request(
            f"{base}/api/simulate",
            data=json.dumps({**common_adv, "fuel_material": "uo2_95td", "clad_material": "zircaloy_4"}).encode(
                "utf-8"
            ),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_uo2) as resp:
            res_uo2 = json.loads(resp.read().decode("utf-8"))
            assert res_uo2["summary"]["mass_conservation_rel_err"] < 1e-12
            assert res_uo2["summary"]["energy_conservation_rel_err"] < 1e-11
            assert res_uo2["meta"]["fuel_material"] == "uo2_95td"

        req_atf = Request(
            f"{base}/api/simulate",
            data=json.dumps({**common_adv, "fuel_material": "u3si2", "clad_material": "fecral"}).encode(
                "utf-8"
            ),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_atf) as resp:
            res_atf = json.loads(resp.read().decode("utf-8"))
            assert res_atf["summary"]["mass_conservation_rel_err"] < 1e-12
            assert res_atf["summary"]["energy_conservation_rel_err"] < 1e-11
            assert res_atf["meta"]["fuel_material"] == "u3si2"
            assert res_atf["meta"]["clad_material"] == "fecral"
            assert res_atf["fuel"]["fuel_material"] == "u3si2"
            # U3Si2 possui condutividade bem maior que UO2 -> T_centro muito menor
            assert (
                res_atf["summary"]["max_t_fuel_centerline_K"]
                < res_uo2["summary"]["max_t_fuel_centerline_K"] - 150.0
            )

        # 5. Exportação YAML a partir das Opções Avançadas faz round-trip limpo
        exp_req = Request(
            f"{base}/api/yaml/export",
            data=json.dumps({**common_adv, "fuel_material": "u3si2", "clad_material": "fecral"}).encode(
                "utf-8"
            ),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(exp_req) as resp:
            exp_data = json.loads(resp.read().decode("utf-8"))
            yml_txt = exp_data["yaml"]
            assert "u3si2" in yml_txt
            assert "fecral" in yml_txt
            assert "chun_oh_in" in yml_txt
            assert "yang_chung_1996" in yml_txt
            assert "rounded" in yml_txt

        reval_req = Request(
            f"{base}/api/yaml/validate",
            data=json.dumps({"yaml": yml_txt}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(reval_req) as resp:
            assert json.loads(resp.read().decode("utf-8"))["ok"] is True
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3.0)
