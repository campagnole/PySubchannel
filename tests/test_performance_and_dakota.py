from __future__ import annotations

import json
import math
import sys
import threading
from dataclasses import replace
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from pysubchannel.backends.base import SolverConfig
from pysubchannel.core.builders import PWRAssembly
from pysubchannel.core.fuel import FuelRodSpec
from pysubchannel.core.grids import uniform_mv_grids
from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.gui.server import create_server
from pysubchannel.optimization.case_spec import (
    OptimizationCaseSpec,
    case_spec_from_dict,
    load_case_spec,
    save_case_spec,
)
from pysubchannel.optimization.cli import main as dakota_cli_main
from pysubchannel.optimization.dakota_io import (
    generate_dakota_deck,
    parse_dakota_params,
    write_dakota_results,
)
from pysubchannel.optimization.evaluator import DakotaEvaluator
from pysubchannel.optimization.study_runner import StudyRunner
from pysubchannel.performance.metrics import (
    DesignLimits,
    ReferenceBaseline,
    evaluate_performance,
)
from pysubchannel.session import SubchannelSession


def test_performance_evaluator_analytical_pumping_power_margins_and_pec() -> None:
    """Valida W_pump, Q/W_pump, PEC de Webb (=1.0 em feixe liso) e margens de DesignLimits."""
    fluid = build_analytic_pwr_table(constant_properties=True)
    cfg = SolverConfig(max_outer_iter=150, tol_pressure=1e-10, tol_enthalpy=1e-10, two_phase=True)

    # 1. Feixe liso (sem grades) -> PEC intrínseco == 1.0 e W_pump analítico exato
    assy_bare = PWRAssembly(
        n_rods=2,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=2.0,
        n_z=10,
        boundary_condition="symmetry",
    )
    sess_bare = SubchannelSession.from_assembly(
        assy_bare, fluid, config=cfg, fuel_spec=FuelRodSpec(n_fuel_rings=6, n_clad_rings=2)
    )
    m_in = 3200.0 * sess_bare.geom.area
    h_in = np.full(sess_bare.geom.n_ch, 1.28e6, dtype=np.float64)
    sess_bare.set_inlet_bc(m_in, h_in, 15.5e6)
    q_rod = assy_bare.build_rod_power(20.0e3, z_nodes=sess_bare.geom.z_nodes)
    sess_bare.set_linear_power(q_rod)
    m_bare = sess_bare.solve()

    rep_bare = evaluate_performance(
        sess_bare.geom,
        sess_bare.state,
        sess_bare.fuel_state,
        m_bare,
        limits=DesignLimits(dnbr_min=1.30, delta_p_max_pa=200.0e3),
    )
    assert rep_bare.converged is True
    assert rep_bare.all_constraints_satisfied is True
    assert math.isclose(rep_bare.pec_index, 1.0, rel_tol=1e-12)

    rho_const = 710.0
    w_pump_exact = float(np.sum((m_in / rho_const) * sess_bare.state.pressure_drop_total[-1, :]))
    assert math.isclose(rep_bare.pumping_power_w, w_pump_exact, rel_tol=1e-11)
    assert math.isclose(
        rep_bare.thermal_to_pumping_ratio,
        rep_bare.total_power_w / w_pump_exact,
        rel_tol=1e-11,
    )

    # 2. Feixe com grades MV comparado à referência explícita (Webb PEC) e violação de margem
    assy_grid = PWRAssembly(
        n_rods=2,
        pitch=12.6e-3,
        rod_diameter=9.5e-3,
        height=2.0,
        n_z=10,
        boundary_condition="symmetry",
        spacer_grids=uniform_mv_grids(height=2.0, n_grids=3, loss_model="rehme"),
    )
    sess_g = SubchannelSession.from_assembly(
        assy_grid, fluid, config=cfg, fuel_spec=FuelRodSpec(n_fuel_rings=6, n_clad_rings=2)
    )
    sess_g.set_inlet_bc(3200.0 * sess_g.geom.area, np.full(sess_g.geom.n_ch, 1.28e6), 15.5e6)
    sess_g.set_linear_power(assy_grid.build_rod_power(20.0e3, z_nodes=sess_g.geom.z_nodes))
    m_g = sess_g.solve()

    baseline = ReferenceBaseline(
        htc_ref_w_m2k=rep_bare.htc_mean_w_m2k,
        k_loss_ref=rep_bare.k_loss_total_avg,
    )
    rep_g = evaluate_performance(
        sess_g.geom,
        sess_g.state,
        sess_g.fuel_state,
        m_g,
        limits=DesignLimits(delta_p_max_pa=1000.0),  # Força violação de ΔP
        baseline=baseline,
    )
    expected_pec = (rep_g.htc_mean_w_m2k / baseline.htc_ref_w_m2k) / (
        (rep_g.k_loss_total_avg / baseline.k_loss_ref) ** (1.0 / 3.0)
    )
    assert math.isclose(rep_g.pec_index, expected_pec, rel_tol=1e-12)
    assert rep_g.margin_delta_p_pa < 0.0
    assert rep_g.all_constraints_satisfied is False


def test_dakota_params_parser_standard_aprepro_batch_and_fail_writer(tmp_path: Path) -> None:
    """Valida leitura Dakota (padrão, aprepro e batch) e escrita com token estrito FAIL."""
    std_file = tmp_path / "params_std.in"
    std_file.write_text(
        "  2 variables\n"
        "    28.5 vane_angle_deg\n"
        "    0.22 blockage_ratio\n"
        "  2 functions\n"
        "    1 ASV_1:min_dnbr\n"
        "    1 ASV_2:delta_p_core_pa\n"
        "  1 eval_id\n",
        encoding="utf-8",
    )
    reqs_std = parse_dakota_params(std_file)
    assert len(reqs_std) == 1
    assert reqs_std[0].eval_id == "1"
    assert reqs_std[0].variables == {"vane_angle_deg": 28.5, "blockage_ratio": 0.22}
    assert reqs_std[0].response_labels == ("min_dnbr", "delta_p_core_pa")

    aprepro_file = tmp_path / "params_aprepro.in"
    aprepro_file.write_text(
        "{ variables = 2 }\n"
        "{ vane_angle_deg = 24.0 }\n"
        "{ blockage_ratio = 0.20 }\n"
        "{ functions = 1 }\n"
        "{ ASV_1:min_dnbr = 1 }\n"
        "{ eval_id = 7 }\n",
        encoding="utf-8",
    )
    reqs_ap = parse_dakota_params(aprepro_file)
    assert len(reqs_ap) == 1
    assert reqs_ap[0].eval_id == "7"
    assert reqs_ap[0].variables["vane_angle_deg"] == 24.0

    batch_file = tmp_path / "params_batch.in"
    batch_file.write_text(
        std_file.read_text(encoding="utf-8") + "\n" + aprepro_file.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    reqs_batch = parse_dakota_params(batch_file)
    assert len(reqs_batch) == 2

    res_out = write_dakota_results(
        tmp_path / "results_batch.out",
        [{"min_dnbr": 2.15, "delta_p_core_pa": 85000.0}, None],
        response_order=("min_dnbr", "delta_p_core_pa"),
        batch_mode=True,
    )
    txt = res_out.read_text(encoding="utf-8")
    assert "# evaluation 1" in txt
    assert "min_dnbr" in txt
    assert "# evaluation 2\nFAIL" in txt


def _make_fast_study_spec(tmp_path: Path) -> OptimizationCaseSpec:
    return case_spec_from_dict(
        {
            "name": "fast_dakota_test",
            "warm_start": True,
            "log_csv": str(tmp_path / "history.csv"),
            "log_jsonl": str(tmp_path / "history.jsonl"),
            "base_config": {
                "assembly": {
                    "n_rods": 2,
                    "pitch": 12.6e-3,
                    "rod_diameter": 9.5e-3,
                    "height": 2.0,
                    "n_z": 8,
                    "boundary_condition": "symmetry",
                },
                "spacer_grids": {
                    "preset": "uniform_mv",
                    "loss_model": "rehme",
                    "vane_pattern": "checkerboard_swirl",
                },
                "operating": {
                    "pressure_out": 15.5e6,
                    "mass_flux": 3200.0,
                    "t_inlet_k": 569.15,
                    "q_rod_avg": 20.0e3,
                    "axial_profile": "sine",
                    "radial_profile": "uniform",
                    "hot_rod_factor": 1.25,
                },
                "fluid": {
                    "source": "analytic",
                    "cache_path": str(tmp_path / "fluid_cache.npz"),
                },
                "solver": {
                    "max_outer_iter": 150,
                    "tol_pressure": 1e-7,
                    "tol_enthalpy": 1e-7,
                    "two_phase": True,
                },
                "fuel": {"enabled": True, "n_fuel_rings": 6, "n_clad_rings": 2},
            },
            "variables": [
                {
                    "name": "vane_angle_deg",
                    "target": "spacer_grids.mv.vane_angle_deg",
                    "lower": 15.0,
                    "upper": 35.0,
                    "initial": 25.0,
                },
                {
                    "name": "blockage_ratio",
                    "target": "spacer_grids.mv.blockage_ratio",
                    "lower": 0.16,
                    "upper": 0.30,
                    "initial": 0.22,
                },
            ],
            "responses": [
                {"name": "min_dnbr", "metric": "min_dnbr", "kind": "objective", "sense": "maximize"},
                {
                    "name": "delta_p_core_pa",
                    "metric": "delta_p_core_pa",
                    "kind": "constraint",
                    "upper_bound": 250000.0,
                },
                {"name": "pec_index", "metric": "pec_index", "kind": "response"},
            ],
        }
    )


def test_dakota_evaluator_cache_warm_start_logs_fail_and_cli(tmp_path: Path) -> None:
    """Valida YAML roundtrip, cache .npz, warm-start, FAIL limpo e CLI pysubchannel-dakota."""
    spec = _make_fast_study_spec(tmp_path)
    yaml_path = save_case_spec(spec, tmp_path / "case.yaml")
    loaded = load_case_spec(yaml_path)
    assert loaded.name == spec.name
    assert len(loaded.variables) == 2

    ev = DakotaEvaluator(loaded)
    assert (tmp_path / "fluid_cache.npz").is_file()

    recs = ev.evaluate_batch(
        [
            {"vane_angle_deg": 20.0, "blockage_ratio": 0.20},
            {"vane_angle_deg": 30.0, "blockage_ratio": 0.24},
            {"vane_angle_deg": 25.0, "blockage_ratio": 0.95},  # Inválido (>= 0.9) -> FAIL
        ],
        eval_ids=["1", "2", "3"],
    )
    assert recs[0].status == "OK"
    assert recs[1].status == "OK"
    assert recs[2].status == "FAIL"
    assert recs[2].responses is None
    assert (tmp_path / "history.csv").is_file()
    assert (tmp_path / "history.jsonl").is_file()

    # Gerador de decks Dakota para todos os métodos
    for dmethod in ("lhs", "multidim", "pattern_search", "moga", "optpp"):
        deck = generate_dakota_deck(loaded, method=dmethod, samples=12, concurrency=2)
        assert "failure_capture recover" in deck
        assert "evaluation_concurrency = 2" in deck
        assert "vane_angle_deg" in deck

    # CLI em modo batch (1 válida + 1 inválida -> FAIL)
    params_in = tmp_path / "cli_params.in"
    params_in.write_text(
        "2 variables\n22.0 vane_angle_deg\n0.20 blockage_ratio\n"
        "2 functions\n1 ASV_1:min_dnbr\n1 ASV_2:delta_p_core_pa\n1 eval_id\n"
        "2 variables\n22.0 vane_angle_deg\n0.95 blockage_ratio\n"
        "2 functions\n1 ASV_1:min_dnbr\n1 ASV_2:delta_p_core_pa\n2 eval_id\n",
        encoding="utf-8",
    )
    results_out = tmp_path / "cli_results.out"
    rc = dakota_cli_main(["--case", str(yaml_path), str(params_in), str(results_out)])
    assert rc == 0
    out_txt = results_out.read_text(encoding="utf-8")
    assert "# evaluation 1" in out_txt
    assert "min_dnbr" in out_txt
    assert "# evaluation 2\nFAIL" in out_txt

    # Exemplo oficial em examples/dakota/ carrega sem erros
    example_yaml = Path(__file__).resolve().parent.parent / "examples" / "dakota" / "spacer_grid_study.yaml"
    ex_spec = load_case_spec(example_yaml)
    assert ex_spec.name == "spacer_grid_mv_optimization"
    assert len(ex_spec.variables) == 3


def test_study_runner_sweep_lhs_scipy_and_mocked_dakota_binary(tmp_path: Path) -> None:
    """Valida StudyRunner (sweep_1d, LHS paralelo, SciPy e binário Dakota mockado)."""
    spec = replace(_make_fast_study_spec(tmp_path), log_csv=None, log_jsonl=None)
    fluid = build_analytic_pwr_table()
    runner = StudyRunner(fluid=fluid)

    # 1. Varredura 1D com callback de progresso
    seen_events: list[dict[str, object]] = []
    res_1d = runner.run(spec, method="sweep_1d", n_samples=3, on_progress=seen_events.append)
    assert res_1d.n_total == 3
    assert res_1d.n_ok == 3
    assert len(seen_events) == 3
    assert res_1d.best_record is not None

    # 2. LHS com 2 workers paralelos
    res_lhs = runner.run(spec, method="lhs", n_samples=4, n_workers=2, seed=7)
    assert res_lhs.n_total == 4
    assert res_lhs.n_ok == 4

    # 3. Otimização SciPy
    res_opt = runner.run(spec, method="scipy_opt", n_samples=6)
    assert res_opt.n_total >= 4
    assert res_opt.n_ok >= 4
    assert res_opt.best_record is not None

    # 4. Execução via binário externo Dakota (mockado por script Python que chama o driver real)
    mock_dakota = tmp_path / "mock_dakota.py"
    mock_dakota.write_text(
        "import re, subprocess, sys\n"
        "from pathlib import Path\n"
        "deck_path = Path(sys.argv[2])\n"
        "txt = deck_path.read_text(encoding='utf-8')\n"
        "m = re.search(r\"analysis_driver\\s*=\\s*'([^']+)'\", txt)\n"
        "driver = m.group(1)\n"
        "p_in = deck_path.parent / 'params.in'\n"
        "r_out = deck_path.parent / 'results.out'\n"
        "p_in.write_text('2 variables\\n24.0 vane_angle_deg\\n0.21 blockage_ratio\\n"
        "2 functions\\n1 ASV_1:min_dnbr\\n1 ASV_2:delta_p_core_pa\\n1 eval_id\\n', encoding='utf-8')\n"
        "subprocess.run(f'{driver} \"{p_in}\" \"{r_out}\"', shell=True, check=True)\n"
        "print('Mock Dakota OK:', r_out.read_text(encoding='utf-8').strip())\n",
        encoding="utf-8",
    )
    mock_cmd = tmp_path / ("mock_dakota.cmd" if sys.platform.startswith("win") else "mock_dakota.sh")
    if sys.platform.startswith("win"):
        mock_cmd.write_text(f'@echo off\n"{sys.executable}" "{mock_dakota}" %*\n', encoding="utf-8")
    else:
        mock_cmd.write_text(f'#!/bin/sh\n"{sys.executable}" "{mock_dakota}" "$@"\n', encoding="utf-8")
        mock_cmd.chmod(0o755)

    dak_events: list[dict[str, object]] = []
    res_dak = runner.run(
        spec,
        method="dakota_external",
        n_samples=1,
        on_progress=dak_events.append,
        work_dir=tmp_path / "dak_run",
        dakota_executable=str(mock_cmd),
    )
    assert res_dak.n_ok == 1
    assert res_dak.best_record is not None
    assert len(dak_events) == 1
    assert "Mock Dakota OK" in res_dak.dakota_stdout


def test_gui_optimization_tab_http_sse_and_dakota_export(tmp_path: Path) -> None:
    """Valida endpoints HTTP, streaming SSE em tempo real e exportação Dakota/CSV na GUI."""
    httpd = create_server(host="127.0.0.1", port=0, output_dir=tmp_path)
    port = int(httpd.server_address[1])
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        # 1. /api/presets expõe catálogo de variáveis e status do binário Dakota
        with urlopen(f"{base}/api/presets") as resp:
            presets_data = json.loads(resp.read().decode("utf-8"))
            assert "dakota_available" in presets_data
            assert len(presets_data["optimization_variables"]) >= 10

        # 2. /api/simulate retorna bloco `performance` com PEC e margens
        sim_req = Request(
            f"{base}/api/simulate",
            data=json.dumps(
                {"preset": "pwr_3x3", "n_z": 8, "fluid_source": "analytic", "solve_fuel": True}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(sim_req) as resp:
            sim_res = json.loads(resp.read().decode("utf-8"))
            assert "performance" in sim_res
            assert sim_res["performance"]["pumping_power_w"] > 0.0
            assert sim_res["performance"]["pec_index"] > 0.0

        # 3. Inicia varredura 1D de 3 pontos via POST /api/study/start
        study_payload = {
            "name": "gui_http_test",
            "base_request": {
                "preset": "pwr_3x3",
                "n_rods": 2,
                "n_z": 6,
                "boundary_condition": "symmetry",
                "spacer_grid_preset": "none",
                "fluid_source": "analytic",
                "solve_fuel": False,
            },
            "method": "sweep_1d",
            "dakota_method": "lhs",
            "n_samples": 3,
            "n_workers": 1,
            "objective": "min_dnbr",
            "sense": "maximize",
            "variables": [{"name": "mass_flux", "lower": 2800.0, "upper": 3600.0}],
        }
        start_req = Request(
            f"{base}/api/study/start",
            data=json.dumps(study_payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(start_req) as resp:
            started = json.loads(resp.read().decode("utf-8"))
            job_id = started["job_id"]

        # 4. Consome streaming SSE real em GET /api/study/stream/<job_id>
        sse_events: list[dict[str, object]] = []
        with urlopen(f"{base}/api/study/stream/{job_id}", timeout=30) as resp:
            assert "text/event-stream" in resp.headers.get("Content-Type", "")
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if line.startswith("data:"):
                    ev = json.loads(line.removeprefix("data:").strip())
                    sse_events.append(ev)
                    if ev.get("type") in ("done", "error"):
                        break

        eval_evs = [e for e in sse_events if e.get("type") == "evaluation"]
        done_evs = [e for e in sse_events if e.get("type") == "done"]
        assert len(eval_evs) == 3
        assert len(done_evs) == 1
        assert done_evs[0]["n_ok"] == 3

        # 5. Exporta e baixa .yaml, .in e .csv
        exp_req = Request(
            f"{base}/api/study/export",
            data=json.dumps({"job_id": job_id}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(exp_req) as resp:
            exp_data = json.loads(resp.read().decode("utf-8"))
            assert len(exp_data["files"]) == 3
            for item in exp_data["files"]:
                with urlopen(f"{base}{item['download_url']}") as dl:
                    assert dl.status == 200
                    assert len(dl.read()) > 20
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3.0)
