"""Testes do catálogo temático `examples/`, proteção `is_example`, `result_store` e CLI v0.5.3."""

from __future__ import annotations

from pathlib import Path

import pytest

from pysubchannel.core.database import MaterialDatabase, SpacerGridDatabase
from pysubchannel.io import (
    SimulationInput,
    build_simulation,
    compute_yaml_sha256,
    get_examples_root,
    inspect_checkpoint_compatibility,
    inspect_result_dir,
    is_example_file,
    list_examples,
    list_result_dirs,
    load_result_bundle,
    resolve_checkpoint_path,
    resolve_result_dir,
    sanitize_case_stem,
    save_result_bundle,
    strip_example_flag_from_yaml,
)
from pysubchannel.io.cli import main as cli_main
from pysubchannel.optimization.case_spec import load_case_spec


def test_all_examples_have_header_flag_and_validate() -> None:
    """Todo `.yaml` em `examples/` possui flag de exemplo no cabeçalho e carrega no módulo correto."""
    root = get_examples_root()
    assert root.is_dir()
    entries = list_examples()
    assert len(entries) >= 25

    themes_seen: set[str] = set()
    for entry in entries:
        themes_seen.add(entry.theme)
        text = entry.path.read_text(encoding="utf-8")
        # Flag independente do caminho: mesmo se copiado para fora de examples/, segue protegido
        assert is_example_file(text, None) is True, f"Sem flag de exemplo no cabeçalho: {entry.rel_path}"

        if entry.kind == "simulation":
            sim = SimulationInput.from_file(entry.path)
            assert sim.case.is_example is True
            assert sim.mode in ("bundle", "core", "psbt")
        elif entry.kind == "materials_db":
            mdb = MaterialDatabase.load(entry.path)
            assert len(mdb.list_names()) > 0
        elif entry.kind == "grids_db":
            gdb = SpacerGridDatabase.load(entry.path)
            assert len(gdb.list_templates()) > 0 or len(gdb.list_banks()) > 0
        elif entry.kind == "optimization":
            spec = load_case_spec(entry.path)
            assert len(spec.variables) > 0

    assert {
        "bundles",
        "grids_and_materials",
        "full_core",
        "transients",
        "benchmarks_psbt",
        "optimization_dakota",
        "multiphysics_coupling",
    } <= themes_seen

    # Smoke test de compilação (`build_simulation`) em 1 exemplo por tema de simulação
    for eid in (
        "bundles/pwr_3x3",
        "grids_and_materials/santos_2012_cdtn_5x5",
        "full_core/core_minicore_3x3_zooming",
        "transients/transient_lofa_pwr3x3",
        "benchmarks_psbt/psbt_b5_51121",
        "multiphysics_coupling/multiphysics_coupling_demo",
    ):
        sim = SimulationInput.from_file(root / f"{eid}.yaml")
        sim_fast = SimulationInput.from_yaml(
            (root / f"{eid}.yaml").read_text(encoding="utf-8").replace("source: auto", "source: analytic")
        )
        assert sim.mode == sim_fast.mode
        built = build_simulation(sim_fast)
        assert built.session.geom.n_z > 0


def test_strip_example_flag_case_and_comment_directive(tmp_path: Path) -> None:
    """`strip_example_flag_from_yaml` manipula `case.is_example` e `# pysubchannel-example: true`."""
    yaml_with_case = "case:\n  is_example: true\n  name: demo\ngeometry:\n  type: bundle\n"
    stripped = strip_example_flag_from_yaml(yaml_with_case, keep_as_example=False)
    assert "is_example" not in stripped
    assert not is_example_file(stripped, tmp_path / "user.yaml")

    kept = strip_example_flag_from_yaml(stripped, keep_as_example=True)
    assert "is_example: true" in kept
    assert is_example_file(kept, tmp_path / "user_ex.yaml")

    db_tpl = "# pysubchannel-example: true\nmaterials:\n  foo: {}\n"
    db_stripped = strip_example_flag_from_yaml(db_tpl, keep_as_example=False)
    assert not is_example_file(db_stripped, tmp_path / "db.yaml")

    db_kept = strip_example_flag_from_yaml(db_stripped, keep_as_example=True)
    assert is_example_file(db_kept, tmp_path / "db_ex.yaml")


def test_result_store_lifecycle_and_sha256_stale(tmp_path: Path) -> None:
    """Ciclo completo de `result_store`: salvar bundle, listar, carregar, stale via SHA-256 e IC."""
    assert sanitize_case_stem("meu caso (v1).yaml") == "meu_caso_v1"
    assert sanitize_case_stem("caso_RES") == "caso"
    assert resolve_result_dir("alpha.yaml", tmp_path) == (tmp_path / "alpha_RES").resolve()

    case_yaml = """
case:
  name: alpha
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
  enabled: false
solver:
  two_phase: false
"""
    sim = SimulationInput.from_yaml(case_yaml)
    built = build_simulation(sim)
    metrics = built.session.solve()
    assert bool(metrics["converged"])

    res_dir = resolve_result_dir("alpha.yaml", tmp_path)
    written = save_result_bundle(
        res_dir,
        case_stem="alpha",
        case_name="alpha",
        case_file=tmp_path / "alpha.yaml",
        yaml_text=case_yaml,
        session=built.session,
        mode="bundle",
        is_transient=False,
        converged=True,
        gui_payload={"summary": {"converged": True}},
        transient_frames=[{"t_s": 0.0}],
        core_drilldowns={"0,0": {"ay": 0, "ax": 0}},
    )
    for k in ("manifest", "input_snapshot", "checkpoint", "gui_result", "transient_frames", "core_drilldowns"):
        assert written[k].is_file()

    meta = inspect_result_dir(res_dir)
    assert meta is not None
    assert meta["input_sha256"] == compute_yaml_sha256(case_yaml)
    assert len(list_result_dirs(tmp_path)) == 1

    fresh = load_result_bundle(res_dir, current_yaml_text=case_yaml)
    assert fresh["is_stale"] is False
    assert fresh["gui_result"] == {"summary": {"converged": True}}

    stale = load_result_bundle(res_dir, current_yaml_text=case_yaml + "\n# editado\n")
    assert stale["is_stale"] is True

    assert resolve_checkpoint_path(res_dir) == (res_dir / "checkpoint.npz").resolve()
    compat_exact = inspect_checkpoint_compatibility(res_dir, 6, built.session.geom.n_ch, built.session.geom.n_gap)
    assert compat_exact["ok"] is True and compat_exact["status"] == "exact"

    compat_interp = inspect_checkpoint_compatibility(res_dir, 12, built.session.geom.n_ch, built.session.geom.n_gap)
    assert compat_interp["ok"] is True and compat_interp["status"] == "axial_interpolation"

    compat_bad = inspect_checkpoint_compatibility(res_dir, 6, built.session.geom.n_ch + 1, built.session.geom.n_gap)
    assert compat_bad["ok"] is False and compat_bad["status"] == "incompatible"


def test_cli_examples_init_and_run_workdir_res(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI v0.5.3: `examples`, alias `presets`, `init` sem flag e `run --workdir` gravando `<STEM>_RES/`."""
    assert cli_main(["examples"]) == 0
    out_list = capsys.readouterr().out
    assert "bundles/pwr_3x3" in out_list

    assert cli_main(["examples", "bundles/pwr_3x3"]) == 0
    out_show = capsys.readouterr().out
    assert "geometry:" in out_show

    assert cli_main(["presets"]) == 0
    assert "bundles/pwr_3x3" in capsys.readouterr().out

    out_yaml = tmp_path / "meu_caso.yaml"
    assert cli_main(["init", "bundles/pwr_3x3", "-o", str(out_yaml)]) == 0
    assert out_yaml.is_file()
    txt = out_yaml.read_text(encoding="utf-8")
    assert not is_example_file(txt, out_yaml)

    # Ajusta para analytic e malha rápida
    txt = txt.replace("source: auto", "source: analytic").replace("n_z: 24", "n_z: 8").replace("n_z: 16", "n_z: 8")
    out_yaml.write_text(txt, encoding="utf-8")

    wd = tmp_path / "workspace"
    wd.mkdir()
    assert cli_main(["run", str(out_yaml), "--workdir", str(wd)]) == 0
    res_dir = wd / "meu_caso_RES"
    for fname in ("manifest.json", "input_snapshot.yaml", "checkpoint.npz"):
        assert (res_dir / fname).is_file()
