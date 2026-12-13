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
