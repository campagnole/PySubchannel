"""Testes da interface gráfica web (v0.5.3): paradigma de arquivos, proteção `is_example`, `<NOME>_RES/` e acoplamento."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from pysubchannel import __version__
from pysubchannel.gui.server import create_server
from pysubchannel.gui.service import SimulationService, is_pyamg_available
from pysubchannel.io.examples_catalog import (
    get_examples_root,
    is_example_file,
    resolve_example_path,
)
from pysubchannel.io.schema import InputValidationError


def _http_json(
    url: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, {"raw": raw}


def _read_example_fast(example_id: str, *, n_z: int = 8, solve_fuel: bool | None = None) -> str:
    txt = resolve_example_path(example_id).read_text(encoding="utf-8")
    txt = txt.replace("source: auto", "source: analytic")
    for old in ("n_z: 24", "n_z: 20", "n_z: 16", "n_z: 12"):
        txt = txt.replace(old, f"n_z: {n_z}")
    if solve_fuel is False:
        txt = txt.replace("enabled: true", "enabled: false", 1)
    return txt


def test_gui_service_pwr_3x3_conservation_and_fuel(tmp_path: Path) -> None:
    """Valida execução via YAML no exemplo PWR 3x3 com conservação exata, vareta 1D e VTK."""
    svc = SimulationService(workdir=tmp_path)
    yml = _read_example_fast("bundles/pwr_3x3", n_z=12)
    res = svc.run_yaml_text(yml, save_results=False)

    assert res["meta"]["n_rods"] == 3
    assert res["meta"]["n_ch"] == 16
    assert res["meta"]["n_z"] >= 12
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
    assert len(res["fuel"]["t_radial_K"]) == res["meta"]["n_z"]
    assert len(res["outlet_table"]) == 16

    exported = svc.export_last_vtk()
    assert len(exported["files"]) == 3
    kinds = {item["kind"] for item in exported["files"]}
    assert kinds == {"vtk_multiblock", "subchannels", "fuel_rods"}
    for item in exported["files"]:
        assert Path(item["path"]).is_file()


def test_gui_service_psbt_examples(tmp_path: Path) -> None:
    """Valida exemplos PSBT S1 e B5 retornando métricas de benchmark e conservação exata."""
    svc = SimulationService(workdir=tmp_path)

    res_s1 = svc.run_yaml_text(_read_example_fast("benchmarks_psbt/psbt_s1_12223", n_z=16), save_results=False)
    assert res_s1["meta"]["mode"] == "psbt_s1"
    assert res_s1["benchmark"] is not None
    assert res_s1["benchmark"]["run_id"] == "1.2223"
    assert res_s1["summary"]["mass_conservation_rel_err"] < 1e-12
    assert res_s1["summary"]["energy_conservation_rel_err"] < 1e-11

    yml_b5 = _read_example_fast("benchmarks_psbt/psbt_b5_51121", n_z=16).replace(
        "fuel:\n  enabled: true", "fuel:\n  enabled: false"
    )
    res_b5 = svc.run_yaml_text(yml_b5, save_results=False)
    assert res_b5["meta"]["mode"] == "psbt_b5"
    assert res_b5["meta"]["n_ch"] == 36
    assert res_b5["benchmark"]["run_id"] == "5.1121"
    assert res_b5["summary"]["mass_conservation_rel_err"] < 1e-12
    assert res_b5["summary"]["energy_conservation_rel_err"] < 1e-11


def test_gui_service_full_16x16_17x17_and_custom_guide_tubes(tmp_path: Path) -> None:
    """Valida elementos completos 17x17, 16x16 e posições customizadas de tubos guias via YAML."""
    svc = SimulationService(workdir=tmp_path)

    res_17 = svc.run_yaml_text(_read_example_fast("bundles/westinghouse_17x17", n_z=10), save_results=False)
    assert res_17["meta"]["n_rods"] == 17
    assert res_17["meta"]["n_fuel_rods"] == 264
    assert res_17["meta"]["n_guide_tubes"] == 25
    assert res_17["meta"]["n_ch"] == 324
    assert res_17["summary"]["mass_conservation_rel_err"] < 1e-12
    assert res_17["summary"]["energy_conservation_rel_err"] < 1e-11
    hot_rod_17 = res_17["fuel"]["hot_rod"]
    assert res_17["geometry"]["pin_types"][hot_rod_17] == "fuel"

    yml_16 = _read_example_fast("bundles/kwu_16x16_angra2", n_z=10).replace(
        "fuel:\n  enabled: true", "fuel:\n  enabled: false"
    )
    res_16 = svc.run_yaml_text(yml_16, save_results=False)
    assert res_16["meta"]["n_rods"] == 16
    assert res_16["meta"]["n_fuel_rods"] == 236
    assert res_16["meta"]["n_guide_tubes"] == 20
    assert res_16["meta"]["n_ch"] == 289
    assert res_16["summary"]["mass_conservation_rel_err"] < 1e-12
    assert res_16["summary"]["energy_conservation_rel_err"] < 1e-11

    custom_yaml = """
case:
  name: custom_gt_6x6
geometry:
  type: bundle
  n_rods: 6
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 3.66 m
  n_z: 8
  guide_tube_arrangement: custom
  guide_tube_positions: [[1, 1], [1, 4], [4, 1], [4, 4]]
  guide_tube_diameter: 12.0 mm
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3500.0
  t_inlet: 296 C
  q_rod_avg: 18 kW/m
fluid:
  source: analytic
fuel:
  enabled: true
"""
    res_custom = svc.run_yaml_text(custom_yaml, save_results=False)
    assert res_custom["meta"]["n_rods"] == 6
    assert res_custom["meta"]["n_guide_tubes"] == 4
    assert res_custom["meta"]["n_fuel_rods"] == 32
    assert res_custom["geometry"]["guide_tube_positions"] == [[1, 1], [1, 4], [4, 1], [4, 4]]
    assert res_custom["summary"]["mass_conservation_rel_err"] < 1e-12
    assert res_custom["summary"]["energy_conservation_rel_err"] < 1e-11

    bad_gt = custom_yaml.replace("[[1, 1], [1, 4], [4, 1], [4, 4]]", "[[6, 0]]")
    with pytest.raises((InputValidationError, ValueError)):
        svc.run_yaml_text(bad_gt, save_results=False)


def test_gui_http_v053_file_workflow_example_protection_and_res_autoload(tmp_path: Path) -> None:
    """Valida paradigma de arquivos v0.5.3: proteção is_example, NOME_RES, stale, patch-form e IC."""
    workdir = tmp_path / "work"
    workdir.mkdir()
    httpd = create_server(host="127.0.0.1", port=0, workdir=workdir)
    port = int(httpd.server_address[1])
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        # 0. file_dialogs.py (subprocesso tkinter) foi removido completamente
        assert (
            Path(__file__).resolve().parent.parent
            / "src"
            / "pysubchannel"
            / "gui"
            / "file_dialogs.py"
        ).exists() is False

        # 1. HTML v0.5.3 contém barra de projeto fixa, welcome screen, navegador leve e drag-and-drop
        with urlopen(f"{base}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "PySubchannel" in html
            assert 'id="project-bar"' in html
            assert 'id="examples-modal"' in html
            assert 'id="results-modal"' in html
            assert 'id="fs-browser-modal"' in html
            assert 'id="fs-shortcuts"' in html
            assert 'id="fs-filter-input"' in html
            assert 'id="fs-browser-upload-btn"' in html
            assert 'id="browser-case-file-input"' in html
            assert 'id="drop-overlay"' in html
            assert 'id="ic-panel"' in html
            assert 'id="preset"' not in html
            assert 'id="tr_preset"' not in html

        # /api/fs/dialog foi removido (404)
        st_dlg, _ = _http_json(f"{base}/api/fs/dialog", method="POST", body={"kind": "open_file"})
        assert st_dlg == 404

        # 2. Bootstrap, examples, workspace e fs/list
        st, boot = _http_json(f"{base}/api/bootstrap")
        assert st == 200
        assert boot["version"] == __version__
        assert "guide_tube_arrangements" in boot
        assert "optimization_variables" in boot
        assert "databases" in boot

        st, ex_cat = _http_json(f"{base}/api/examples")
        assert st == 200
        all_ids = {item["id"] for th in ex_cat["themes"] for item in th["items"]}
        assert {
            "bundles/pwr_3x3",
            "bundles/westinghouse_17x17",
            "full_core/core_beavrs_quarter_zooming",
            "full_core/core_heterogeneous_mixed",
            "benchmarks_psbt/psbt_b5_51121",
        } <= all_ids

        st, ex_read = _http_json(f"{base}/api/examples/read?id=bundles/pwr_3x3")
        assert st == 200
        assert ex_read["is_example"] is True

        st, fs_data = _http_json(f"{base}/api/fs/list?path={workdir}&filter=yaml")
        assert st == 200
        assert "dirs" in fs_data and "files" in fs_data
        shortcut_labels = {s["label"] for s in fs_data["shortcuts"]}
        assert {"Pasta de Trabalho", "Exemplos"} <= shortcut_labels

        # /api/fs/mkdir: válido dentro de workdir, bloqueia '..' e dentro de examples/
        st_mk, mk_ok = _http_json(
            f"{base}/api/fs/mkdir",
            method="POST",
            body={"parent": str(workdir), "name": "subpasta_teste"},
        )
        assert st_mk == 200 and mk_ok["ok"] is True
        assert (workdir / "subpasta_teste").is_dir()

        st_mk_trav, _ = _http_json(
            f"{base}/api/fs/mkdir",
            method="POST",
            body={"parent": str(workdir), "name": "../fora"},
        )
        assert st_mk_trav == 400

        st_mk_ex, _ = _http_json(
            f"{base}/api/fs/mkdir",
            method="POST",
            body={"parent": str(get_examples_root()), "name": "_nao_criar"},
        )
        assert st_mk_ex == 400
        assert not (get_examples_root() / "_nao_criar").exists()

        # 3. Proteção is_example: abrir exemplo oficial e tentar Save / Save As dentro de examples/
        ex_path = resolve_example_path("bundles/pwr_3x3")
        st, opened_ex = _http_json(f"{base}/api/case/open", method="POST", body={"path": str(ex_path)})
        assert st == 200
        assert opened_ex["is_example"] is True

        st, save_ex = _http_json(f"{base}/api/case/save", method="POST", body={"yaml": opened_ex["yaml"]})
        assert st == 200
        assert save_ex["ok"] is False
        assert save_ex["requires_save_as"] is True
        assert save_ex["is_example_protected"] is True

        forbidden_dst = get_examples_root() / "bundles" / "_should_not_write.yaml"
        st, save_into_ex = _http_json(
            f"{base}/api/case/save-as",
            method="POST",
            body={"yaml": opened_ex["yaml"], "path": str(forbidden_dst)},
        )
        assert st == 200
        assert save_into_ex["ok"] is False
        assert save_into_ex["is_example_protected"] is True
        assert not forbidden_dst.exists()

        # 4. Save As com keep_as_example=False remove flag e libera Save normal
        copy_path = workdir / "copy.yaml"
        fast_copy_yaml = (
            opened_ex["yaml"]
            .replace("source: auto", "source: analytic")
            .replace("n_z: 24", "n_z: 8")
            .replace("n_z: 16", "n_z: 8")
            .replace("n_z: 12", "n_z: 8")
        )
        st, saved_copy = _http_json(
            f"{base}/api/case/save-as",
            method="POST",
            body={"yaml": fast_copy_yaml, "path": str(copy_path), "keep_as_example": False},
        )
        assert st == 200
        assert saved_copy["ok"] is True
        assert saved_copy["is_example"] is False
        assert not is_example_file(copy_path.read_text(encoding="utf-8"), copy_path)

        st, save_ok = _http_json(f"{base}/api/case/save", method="POST", body={"yaml": saved_copy["yaml"]})
        assert st == 200
        assert save_ok["ok"] is True

        # 5. Save As com keep_as_example=True cria exemplo protegido do usuário fora de examples/
        user_ex = workdir / "my_example.yaml"
        st, saved_uex = _http_json(
            f"{base}/api/case/save-as",
            method="POST",
            body={"yaml": fast_copy_yaml, "path": str(user_ex), "keep_as_example": True},
        )
        assert st == 200
        assert saved_uex["ok"] is True
        assert saved_uex["is_example"] is True
        assert is_example_file(user_ex.read_text(encoding="utf-8"), user_ex)

        # Save direto em my_example.yaml é bloqueado
        st, blk_save = _http_json(f"{base}/api/case/save", method="POST", body={"yaml": saved_uex["yaml"]})
        assert st == 200
        assert blk_save["ok"] is False
        assert blk_save["requires_save_as"] is True
        assert blk_save["is_example_protected"] is True

        # Sobrescrever my_example.yaml via Save As também é bloqueado
        st, blk_save_as = _http_json(
            f"{base}/api/case/save-as",
            method="POST",
            body={"yaml": fast_copy_yaml, "path": str(user_ex)},
        )
        assert st == 200
        assert blk_save_as["ok"] is False
        assert blk_save_as["is_example_protected"] is True

        # 6. Auto-carregamento <workdir>/caso_a_RES/, detecção de `stale` e Save As -> caso_b_RES/
        caso_a = workdir / "caso_a.yaml"
        caso_b = workdir / "caso_b.yaml"
        st, sa = _http_json(
            f"{base}/api/case/save-as",
            method="POST",
            body={"yaml": fast_copy_yaml, "path": str(caso_a), "keep_as_example": False},
        )
        assert st == 200 and sa["ok"] is True

        st, run_a = _http_json(
            f"{base}/api/case/run",
            method="POST",
            body={"yaml": sa["yaml"], "case_file": str(caso_a), "save_results": True},
        )
        assert st == 200
        assert run_a["summary"]["mass_conservation_rel_err"] < 1e-12
        assert run_a["summary"]["energy_conservation_rel_err"] < 1e-11
        res_a_dir = workdir / "caso_a_RES"
        for fname in ("manifest.json", "input_snapshot.yaml", "checkpoint.npz", "gui_result.json"):
            assert (res_a_dir / fname).is_file()
        assert (res_a_dir / "vtk").is_dir()
        assert any(p.suffix == ".vtm" for p in (res_a_dir / "vtk").iterdir())
        assert any(a["group"] == "paraview" for a in run_a["meta"].get("artifacts", []))

        # Download de artefato VTK em caso_a_RES/vtk/ + proteção contra path traversal
        st, vtk_exp = _http_json(f"{base}/api/export-vtk", method="POST", body={})
        assert st == 200 and len(vtk_exp["files"]) >= 1
        with urlopen(f"{base}{vtk_exp['files'][0]['download_url']}") as resp:
            assert resp.status == 200
            assert b"<VTKFile" in resp.read()

        st_trav, _ = _http_json(f"{base}/api/download-artifact?path=..%2Fsecret.xml")
        assert st_trav in (400, 403, 404)

        st, res_list = _http_json(f"{base}/api/results/list")
        assert st == 200
        assert any(r["dir_name"] == "caso_a_RES" for r in res_list["results"])

        # Reabre caso_a.yaml -> auto-load `loaded`
        st, open_loaded = _http_json(f"{base}/api/case/open", method="POST", body={"path": str(caso_a)})
        assert st == 200
        assert open_loaded["result_status"] == "loaded"
        assert open_loaded["result"] is not None

        # Modifica YAML, salva e reabre -> `stale`
        mod_yaml = open_loaded["yaml"].replace("18", "19", 1)
        if mod_yaml == open_loaded["yaml"]:
            mod_yaml = open_loaded["yaml"] + "\n# modificado\n"
        st, _ = _http_json(f"{base}/api/case/save", method="POST", body={"yaml": mod_yaml})
        assert st == 200
        st, open_stale = _http_json(f"{base}/api/case/open", method="POST", body={"path": str(caso_a)})
        assert st == 200
        assert open_stale["result_status"] == "stale"

        # Save As para caso_b.yaml -> troca pasta alvo para caso_b_RES (`none`)
        st, saved_b = _http_json(
            f"{base}/api/case/save-as",
            method="POST",
            body={"yaml": mod_yaml, "path": str(caso_b)},
        )
        assert st == 200 and saved_b["ok"] is True
        assert Path(saved_b["result_dir"]) == (workdir / "caso_b_RES").resolve()
        assert saved_b["result_status"] == "none"

        # 6b. Importação nativa do navegador (/api/case/open-content):
        # auto-carrega caso_a_RES/, exige Save As e detecta is_example sem caminho em disco
        st, imp_a = _http_json(
            f"{base}/api/case/open-content",
            method="POST",
            body={"filename": "caso_a.yaml", "yaml": sa["yaml"]},
        )
        assert st == 200 and imp_a["ok"] is True
        assert imp_a["imported_from_browser"] is True
        assert imp_a["path"] is None
        assert imp_a["result_status"] == "loaded"
        assert imp_a["result"] is not None

        st, imp_save = _http_json(
            f"{base}/api/case/save",
            method="POST",
            body={"yaml": imp_a["yaml"]},
        )
        assert st == 200 and imp_save["ok"] is False and imp_save["requires_save_as"] is True

        st, imp_ex = _http_json(
            f"{base}/api/case/open-content",
            method="POST",
            body={"filename": "externo_exemplo.yaml", "yaml": opened_ex["yaml"]},
        )
        assert st == 200 and imp_ex["ok"] is True and imp_ex["is_example"] is True

        # 7. Verificação de compatibilidade IC (/api/results/check-ic): exact, axial_interpolation, incompatible
        st, ic_exact = _http_json(
            f"{base}/api/results/check-ic",
            method="POST",
            body={"source": str(res_a_dir), "yaml": sa["yaml"]},
        )
        assert st == 200 and ic_exact["ok"] is True and ic_exact["status"] == "exact"

        yml_nz16 = sa["yaml"].replace("n_z: 8", "n_z: 16")
        st, ic_interp = _http_json(
            f"{base}/api/results/check-ic",
            method="POST",
            body={"source": str(res_a_dir), "yaml": yml_nz16},
        )
        assert st == 200 and ic_interp["ok"] is True and ic_interp["status"] == "axial_interpolation"

        yml_diff_rods = sa["yaml"].replace("n_rods: 3", "n_rods: 4")
        st, ic_bad = _http_json(
            f"{base}/api/results/check-ic",
            method="POST",
            body={"source": str(res_a_dir), "yaml": yml_diff_rods},
        )
        assert st == 200 and ic_bad["ok"] is False and ic_bad["status"] == "incompatible"

        # 8. /api/case/patch-form preserva blocos avançados não mapeados (limits, spacer_grids.items, coupling)
        adv_yaml = """
case:
  name: adv_preserve
geometry:
  type: bundle
  n_rods: 3
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 3.66 m
  n_z: 10
spacer_grids:
  items:
    - z_center: 1.0 m
      k_loss: 0.9
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3200.0
  t_inlet: 295 C
  q_rod_avg: 18 kW/m
fluid:
  source: analytic
limits:
  dnbr_min: 1.30
coupling:
  mode: openmc
"""
        st, patched = _http_json(
            f"{base}/api/case/patch-form",
            method="POST",
            body={"yaml": adv_yaml, "form_state": {"n_z": 12, "q_rod_kw_m": 20.0}},
        )
        assert st == 200 and patched["ok"] is True
        p_txt = patched["yaml"]
        assert "limits:" in p_txt and "1.3" in p_txt
        assert "spacer_grids:" in p_txt and "k_loss: 0.9" in p_txt
        assert "coupling:" in p_txt and "openmc" in p_txt
        assert "n_z: 12" in p_txt

        # 9. /api/workspace/workdir e /api/case/new
        new_wd = tmp_path / "work2"
        st, wd_res = _http_json(f"{base}/api/workspace/workdir", method="POST", body={"path": str(new_wd)})
        assert st == 200
        assert Path(wd_res["workspace"]["workdir"]) == new_wd.resolve()

        st, new_c = _http_json(f"{base}/api/case/new", method="POST", body={"kind": "bundle"})
        assert st == 200 and new_c["is_example"] is False and "geometry:" in new_c["yaml"]
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3.0)


def test_gui_core_reload_drilldown_from_disk_and_cancel(tmp_path: Path) -> None:
    """Valida SSE + STOP, gravação de core_drilldowns.json e recarga do drill-down em novo servidor."""
    workdir = tmp_path / "core_wd"
    workdir.mkdir()
    httpd = create_server(host="127.0.0.1", port=0, workdir=workdir)
    port = int(httpd.server_address[1])
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. HTML inclui abas master, console, botão Parar e aviso pyamg
        with urlopen(f"{base}/") as resp:
            html = resp.read().decode("utf-8")
            assert 'data-master="subchannel"' in html
            assert 'data-master="core"' in html
            assert 'data-master="coupling"' in html
            assert 'id="view-coupling"' in html
            assert 'id="view-console"' in html
            assert 'id="stop-btn"' in html
            assert 'id="pyamg-inline-warn"' in html

        # 2. Execução SSE de mini-núcleo 3x3 heterogêneo e gravação em mini_het_RES/
        het_yaml = _read_example_fast("full_core/core_heterogeneous_mixed", n_z=8, solve_fuel=False)
        case_file = workdir / "mini_het.yaml"
        st, started = _http_json(
            f"{base}/api/case/start",
            method="POST",
            body={"yaml": het_yaml, "case_file": str(case_file)},
        )
        assert st == 200 and started["status"] == "running"
        job_id = started["job_id"]

        events: list[dict[str, Any]] = []
        with urlopen(f"{base}/api/simulate/stream/{job_id}", timeout=30) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if line.startswith("data:"):
                    ev = json.loads(line[5:].strip())
                    events.append(ev)
                    if ev.get("type") in ("done", "cancelled", "error"):
                        break
        done_ev = next(ev for ev in events if ev.get("type") == "done")
        assert done_ev["result"]["core"]["is_heterogeneous"] is True
        res_dir = workdir / "mini_het_RES"
        assert (res_dir / "core_drilldowns.json").is_file()

        # 3. Cancelamento (STOP) de uma simulação pesada BEAVRS pin-by-pin
        solver_choice = "pcg_pyamg" if is_pyamg_available() else "pcg_2level"
        heavy_yaml = (
            _read_example_fast("full_core/core_beavrs_quarter_pin_by_pin", n_z=12, solve_fuel=False)
            .replace("max_outer_iter: 120", "max_outer_iter: 80")
            .replace("pcg_2level", solver_choice)
        )
        st, h_started = _http_json(f"{base}/api/case/start", method="POST", body={"yaml": heavy_yaml})
        assert st == 200
        heavy_job = h_started["job_id"]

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
                    st_c, c_data = _http_json(
                        f"{base}/api/simulate/cancel",
                        method="POST",
                        body={"job_id": heavy_job},
                    )
                    assert st_c == 200 and c_data["cancelling"] is True
                    cancel_sent = True
                if ev.get("type") in ("done", "cancelled", "error"):
                    terminal_type = ev.get("type")
                    break
        assert cancel_sent is True
        assert terminal_type == "cancelled"
        assert (time.perf_counter() - t_cancel) < 15.0
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3.0)

    # 4. Novo servidor recarrega mini_het_RES/ do disco e serve /api/core/assembly?ay=1&ax=1
    httpd2 = create_server(host="127.0.0.1", port=0, workdir=workdir)
    port2 = int(httpd2.server_address[1])
    base2 = f"http://127.0.0.1:{port2}"
    thread2 = threading.Thread(target=httpd2.serve_forever, daemon=True)
    thread2.start()
    try:
        st, loaded = _http_json(
            f"{base2}/api/results/load",
            method="POST",
            body={"result_dir": str(workdir / "mini_het_RES")},
        )
        assert st == 200 and loaded["ok"] is True

        st, dd = _http_json(f"{base2}/api/core/assembly?ay=1&ax=1")
        assert st == 200
        assert dd["ay"] == 1 and dd["ax"] == 1
        assert dd["assembly_type"] == "anomalo_deformado"
        assert dd["has_axial_blockage"] is True
    finally:
        httpd2.shutdown()
        httpd2.server_close()
        thread2.join(timeout=3.0)


def test_gui_new_core_examples_nuscale_custom_and_heterogeneous(tmp_path: Path) -> None:
    """Valida NuScale, SMR Customizado e Núcleo Heterogêneo via YAML no SimulationService."""
    svc = SimulationService(workdir=tmp_path)

    res_het = svc.run_yaml_text(_read_example_fast("full_core/core_heterogeneous_mixed", n_z=12), save_results=False)
    assert res_het["meta"]["mode"] == "core"
    assert res_het["summary"]["mass_conservation_rel_err"] < 1e-12
    assert res_het["summary"]["energy_conservation_rel_err"] < 1e-11
    assert res_het["core"]["is_heterogeneous"] is True
    assert res_het["core"]["assembly_type_counts"] == {
        "default": 4,
        "lta_fino_ifm": 4,
        "anomalo_deformado": 1,
    }
    vtk_het = svc.export_last_vtk()
    assert len(vtk_het["files"]) == 1
    assert b"assembly_type_id" in Path(vtk_het["files"][0]["path"]).read_bytes()

    nu_yml = _read_example_fast("full_core/core_nuscale_smr", n_z=10, solve_fuel=False).replace(
        "pin_by_pin", "lumped_1ch"
    ).replace("lumped_4ch", "lumped_1ch")
    res_nu = svc.run_yaml_text(nu_yml, save_results=False)
    assert res_nu["core"]["n_assemblies"] == 37
    assert pytest.approx(res_nu["meta"]["height_m"], abs=1e-4) == 2.00
    assert res_nu["summary"]["mass_conservation_rel_err"] < 1e-12
    assert res_nu["summary"]["energy_conservation_rel_err"] < 1e-11

    smr_yml = _read_example_fast("full_core/core_custom_reactor_7x7", n_z=10, solve_fuel=False).replace(
        "pin_by_pin", "lumped_1ch"
    ).replace("lumped_4ch", "lumped_1ch")
    res_smr = svc.run_yaml_text(smr_yml, save_results=False)
    assert res_smr["core"]["n_assemblies"] == 21
    assert pytest.approx(res_smr["meta"]["height_m"], abs=1e-4) == 2.40
    assert res_smr["summary"]["mass_conservation_rel_err"] < 1e-12
    assert res_smr["summary"]["energy_conservation_rel_err"] < 1e-11


def test_gui_databases_banana_and_atf_vs_uo2(tmp_path: Path) -> None:
    """Valida /api/databases, validação Banana e comparação Anexo A + ATF (U3Si2/FeCrAl) vs UO2."""
    httpd = create_server(host="127.0.0.1", port=0, workdir=tmp_path)
    port = int(httpd.server_address[1])
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        st, db_payload = _http_json(f"{base}/api/databases")
        assert st == 200
        assert {"uo2_95td", "u3si2", "zircaloy_4", "fecral", "m5"} <= {
            m["name"] for m in db_payload["materials"]
        }
        assert {"santos_2012_cdtn_asc", "karoutas_1995_as"} <= {
            t["name"] for t in db_payload["grid_templates"]
        }

        banana_yaml = "preset: bundles/pwr_3x3\nsolver:\n  void_model: banana\n"
        st, v_ban = _http_json(f"{base}/api/case/validate", method="POST", body={"yaml": banana_yaml})
        assert st == 200 and v_ban["ok"] is False and v_ban["has_banana"] is True
        assert "Ops! Isso não está certo" in v_ban["error"]
        assert "chexal_lellouche" in v_ban["error"]

        st, bad_run = _http_json(f"{base}/api/case/run", method="POST", body={"yaml": banana_yaml})
        assert st == 400 and bad_run["banana"] is True

        base_santos = _read_example_fast("grids_and_materials/santos_2012_cdtn_5x5", n_z=10)
        yml_uo2 = (
            base_santos.replace("fuel_material: u3si2", "fuel_material: uo2_95td")
            .replace("clad_material: fecral", "clad_material: zircaloy_4")
        )
        yml_atf = (
            base_santos.replace("fuel_material: uo2_95td", "fuel_material: u3si2")
            .replace("clad_material: zircaloy_4", "clad_material: fecral")
        )
        st, res_uo2 = _http_json(f"{base}/api/case/run", method="POST", body={"yaml": yml_uo2, "save_results": False})
        assert st == 200 and res_uo2["summary"]["mass_conservation_rel_err"] < 1e-12
        st, res_atf = _http_json(f"{base}/api/case/run", method="POST", body={"yaml": yml_atf, "save_results": False})
        assert st == 200 and res_atf["summary"]["mass_conservation_rel_err"] < 1e-12
        assert res_atf["summary"]["max_t_fuel_centerline_K"] < res_uo2["summary"]["max_t_fuel_centerline_K"] - 150.0
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3.0)


def test_gui_coupling_studio_endpoints(tmp_path: Path) -> None:
    """Valida todas as rotas HTTP do Estúdio de Acoplamento Multifísico e downloads via /api/download-artifact."""
    httpd = create_server(host="127.0.0.1", port=0, workdir=tmp_path)
    port = int(httpd.server_address[1])
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        st, cstat = _http_json(f"{base}/api/coupling/status")
        assert st == 200 and "dependencies" in cstat and "precice_scenarios" in cstat

        st, omc = _http_json(
            f"{base}/api/coupling/openmc/run",
            method="POST",
            body={
                "n_z": 6,
                "relaxation_scheme": "aitken",
                "omega": 0.5,
                "max_iterations": 12,
                "run_gci": True,
                "gci_levels": [4, 6, 8],
            },
        )
        assert st == 200
        assert omc["mass_conservation_err"] < 1e-12
        assert omc["energy_conservation_err"] < 1e-11
        assert omc["power_conservation_err"] < 1e-12
        assert len(omc["gci"]) == 4

        st, cfg = _http_json(
            f"{base}/api/coupling/precice/config",
            method="POST",
            body={"scenario": "three_way_openfoam_subchannel_offbeat", "time_window_size": 0.1},
        )
        assert st == 200 and "precice-configuration" in cfg["xml"]
        with urlopen(f"{base}{cfg['download_url']}") as resp:
            assert resp.status == 200 and b"precice-configuration" in resp.read()

        st_trav, _ = _http_json(f"{base}/api/download-artifact?path=..%2Fsecret.xml")
        assert st_trav in (400, 403, 404)

        st, prc3 = _http_json(
            f"{base}/api/coupling/precice/demo",
            method="POST",
            body={
                "scenario": "three_way_openfoam_subchannel_offbeat",
                "cfd_inlet_mode": "velocity_temperature",
                "structural_mode": "robin_neumann",
                "n_z": 6,
            },
        )
        assert st == 200 and prc3["mass_conservation_err"] < 1e-12 and prc3["energy_conservation_err"] < 1e-11

        st, prc4 = _http_json(
            f"{base}/api/coupling/precice/demo",
            method="POST",
            body={
                "scenario": "four_way_openmc_openfoam_subchannel_offbeat",
                "n_z": 6,
                "clad_creep_um": 25.0,
            },
        )
        assert st == 200 and prc4["mass_conservation_err"] < 1e-12 and prc4["energy_conservation_err"] < 1e-11
        assert prc4["max_delta_r_um"] > 20.0

        st, fmi_exp = _http_json(
            f"{base}/api/coupling/fmi/export",
            method="POST",
            body={"inlet_bc_type": "temperature", "model_name": "TestFMU"},
        )
        assert st == 200 and "fmiModelDescription" in fmi_exp["model_description_xml"]
        with urlopen(f"{base}{fmi_exp['download_url']}") as resp:
            assert resp.status == 200 and len(resp.read()) > 100

        st, fmi_sim = _http_json(
            f"{base}/api/coupling/fmi/demo",
            method="POST",
            body={"inlet_bc_type": "enthalpy", "t_end": 1.0, "dt": 0.5, "n_z": 6, "implicit": True},
        )
        assert st == 200 and fmi_sim["converged"] is True
        assert fmi_sim["max_mass_err"] < 1e-12 and fmi_sim["max_energy_err"] < 1e-11
        assert len(fmi_sim["times_s"]) == 3
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3.0)


def test_gui_loads_cli_and_external_res_without_gui_result_json(tmp_path: Path) -> None:
    """GUI carrega `*_RES/` externo gerado pela CLI (sem `gui_result.json`), reconstrói e baixa VTK."""
    from pysubchannel.io.cli import main as cli_main

    ext_dir = tmp_path / "external_cli"
    ext_dir.mkdir()
    case_yaml = ext_dir / "ext_case.yaml"
    case_yaml.write_text(
        """
case:
  name: ext_case
geometry:
  type: bundle
  n_rods: 2
  pitch: 12.6 mm
  rod_diameter: 9.5 mm
  height: 1.5 m
  n_z: 6
operating:
  pressure_out: 15.5 MPa
  mass_flux: 3000.0
  t_inlet: 292 C
  q_rod_avg: 18 kW/m
fluid:
  source: analytic
fuel:
  enabled: true
solver:
  two_phase: false
""",
        encoding="utf-8",
    )
    assert cli_main(["run", str(case_yaml), "--workdir", str(ext_dir), "-q"]) == 0
    res_dir = ext_dir / "ext_case_RES"
    assert (res_dir / "checkpoint.npz").is_file()
    assert not (res_dir / "gui_result.json").exists()

    gui_wd = tmp_path / "gui_workdir"
    gui_wd.mkdir()
    httpd = create_server(host="127.0.0.1", port=0, workdir=gui_wd, persist_state=False)
    port = int(httpd.server_address[1])
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        st, loaded = _http_json(
            f"{base}/api/results/load",
            method="POST",
            body={"result_dir": str(res_dir)},
        )
        assert st == 200 and loaded["ok"] is True
        res = loaded["result"]
        assert res["summary"]["converged"] is True
        assert res["summary"]["mass_conservation_rel_err"] < 1e-12
        assert res["fields_cell"] and res["fields_node"] and res["fuel"]
        assert len(res["outlet_table"]) == 9
        artifacts = res["meta"]["artifacts"]
        pv_arts = [a for a in artifacts if a["group"] == "paraview"]
        assert any(a["filename"].endswith(".vtm") for a in pv_arts)
        assert any(a["filename"].endswith(".vtu") for a in pv_arts)

        # Download de arquivo ParaView externo do resultado carregado funciona
        vtm_art = next(a for a in pv_arts if a["filename"].endswith(".vtm"))
        with urlopen(f"{base}{vtm_art['download_url']}") as resp:
            assert resp.status == 200
            assert b"vtkMultiBlockDataSet" in resp.read()

        # Exportar VTK novamente a partir do resultado carregado funciona sem re-simular
        st_vtk, vtk_exp = _http_json(f"{base}/api/export-vtk", method="POST", body={})
        assert st_vtk == 200
        assert any(f["filename"].endswith(".vtm") for f in vtk_exp["files"])

        # Proteção contra path traversal continua ativa
        st_trav, _ = _http_json(f"{base}/api/download-artifact?path=..%2Fsecret.xml")
        assert st_trav in (400, 403, 404)
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3.0)
