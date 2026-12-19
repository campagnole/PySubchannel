"""Interface de linha de comando (CLI) unificada do PySubchannel (estilo OpenMC + 'banana').

Comandos:
  - ``pysubchannel run <caso.yaml>`` (ou diretamente ``pysubchannel <caso.yaml>``)
  - ``pysubchannel validate <caso.yaml>``
  - ``pysubchannel init [template] [-o caso.yaml]``
  - ``pysubchannel schema [caminho]`` (aliases: ``banana``, ``help-input``)
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from pysubchannel import __version__
from pysubchannel.core.database import (
    AssemblyDatabase,
    KineticsDatabase,
    MaterialDatabase,
    SpacerGridDatabase,
    load_santos2012_benchmark_data,
)
from pysubchannel.io.input_file import (
    SimulationInput,
    generate_template,
    get_preset_path,
    list_templates,
)
from pysubchannel.io.presets import list_presets
from pysubchannel.io.runner import build_simulation, run_simulation_input
from pysubchannel.io.schema import InputValidationError, describe_schema

_SUBCOMMANDS = frozenset(
    {"run", "validate", "init", "presets", "preset", "schema", "banana", "help-input", "db", "database"}
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pysubchannel",
        description=(
            "PySubchannel — Interface por arquivo único de entrada (estilo OpenMC) "
            "com diagnóstico interativo 'banana' (estilo OpenFOAM)."
        ),
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"pysubchannel {__version__}",
    )

    sub = parser.add_subparsers(dest="command", metavar="COMANDO")

    # 1. run
    p_run = sub.add_parser(
        "run",
        help="Valida e executa uma simulação a partir de um arquivo único YAML/JSON.",
    )
    p_run.add_argument("input_file", type=str, help="Caminho do arquivo YAML/JSON de entrada.")
    p_run.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default=None,
        help="Sobrepõe `outputs.directory` para salvar arquivos exportados.",
    )
    p_run.add_argument(
        "--vtk",
        action="store_true",
        help="Força exportação de malhas 3D VTK (.vtu) mesmo se `outputs.vtk: false`.",
    )
    p_run.add_argument(
        "--no-vtk",
        action="store_true",
        help="Desativa exportação VTK mesmo se habilitada no arquivo.",
    )
    p_run.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suprime saída detalhada no terminal.",
    )

    # 2. validate
    p_val = sub.add_parser(
        "validate",
        help="Valida o arquivo de entrada (incluindo consultas 'banana') sem executar o solver.",
    )
    p_val.add_argument("input_file", type=str, help="Caminho do arquivo YAML/JSON de entrada.")
    p_val.add_argument(
        "--check-build",
        action="store_true",
        help="Além da sintaxe/schema, compila geometria e valida T_inlet < T_sat na FluidTable2D.",
    )

    # 3. init
    p_init = sub.add_parser(
        "init",
        help="Gera um arquivo YAML modelo pronto para edição e execução.",
    )
    p_init.add_argument(
        "template",
        nargs="?",
        default="bundle",
        help=(
            f"Nome do template ({', '.join(list_templates().keys())}) "
            "ou `banana` para listar todos com descrição."
        ),
    )
    p_init.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Caminho do arquivo de saída (se omitido, imprime no terminal).",
    )
    p_init.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Sobrescreve o arquivo de destino caso já exista.",
    )

    # 4. presets / preset
    p_presets = sub.add_parser(
        "presets",
        aliases=["preset"],
        help="Lista os arquivos YAML de presets oficiais (ou exibe o conteúdo legível de um preset).",
    )
    p_presets.add_argument(
        "name",
        nargs="?",
        default=None,
        help="Nome opcional do preset para exibir o arquivo YAML completo (ou `banana` para listar opções).",
    )

    # 5. schema / banana / help-input
    p_schema = sub.add_parser(
        "schema",
        aliases=["banana", "help-input"],
        help="Inspeciona opções válidas, unidades e exemplos de qualquer seção ou variável.",
    )
    p_schema.add_argument(
        "path",
        nargs="?",
        default=None,
        help="Caminho pontilhado opcional (ex.: `solver.void_model`, `geometry.nozzles.upper.spider`).",
    )

    # 6. db / database
    p_db = sub.add_parser(
        "db",
        aliases=["database"],
        help="Inspeciona os bancos de dados YAML modulares (materials, grids, assemblies, kinetics, benchmarks).",
    )
    p_db.add_argument(
        "section",
        nargs="?",
        default="summary",
        choices=["summary", "materials", "grids", "assemblies", "kinetics", "benchmarks"],
        help="Banco a inspecionar: `materials`, `grids`, `assemblies`, `kinetics`, `benchmarks` ou `summary`.",
    )
    p_db.add_argument(
        "name",
        nargs="?",
        default=None,
        help="Nome opcional de uma entrada específica para exibir detalhes e referências.",
    )
    p_db.add_argument(
        "--db-file",
        type=str,
        default=None,
        help="Arquivo YAML customizado opcional para mesclar sobre o banco padrão.",
    )

    return parser


def _format_db_output(section: str, name: str | None, db_file: str | None) -> str:
    lines: list[str] = []
    if section == "summary":
        mdb = MaterialDatabase.default()
        gdb = SpacerGridDatabase.default()
        adb = AssemblyDatabase.default()
        kdb = KineticsDatabase.default()
        lines.append("=== Bancos de Dados Modulares YAML — PySubchannel ===")
        lines.append(f"  • materials  ({len(mdb.list_names())} materiais, {len(mdb.list_fuel_rod_presets())} presets de vareta)")
        lines.append(f"  • grids      ({len(gdb.list_templates())} templates, {len(gdb.list_banks())} bancos axiais, Tabela A.1 Santos 2012)")
        lines.append(f"  • assemblies ({len(adb.list_names())} arranjos PWR / feixes experimentais)")
        lines.append(f"  • kinetics   ({len(kdb.list_delayed_presets())} presets PKE, {len(kdb.list_decay_presets())} presets calor de decaimento)")
        lines.append("  • benchmarks (Santos 2012 & Karoutas et al. 1995: perda de carga + LDV SF)")
        lines.append("")
        lines.append("Use `pysubchannel db materials|grids|assemblies|kinetics|benchmarks [nome]` para auditar os valores.")
        return "\n".join(lines)

    if section == "materials":
        mdb = MaterialDatabase.load(db_file)
        if name is not None:
            mat = mdb.get(name)
            tc = mat.thermal_conductivity
            lines.append(f"=== Material: {mat.name} ({mat.display_name}) ===")
            lines.append(f"  Categoria      : {mat.category}")
            lines.append(f"  Lei k(T)       : {tc.law}  (valido em [{tc.t_min:.1f}, {tc.t_max:.1f}] K)")
            lines.append(f"  k(600 K)       : {mat.conductivity(600.0):.4f} W/(m·K)")
            lines.append(f"  k(1200 K)      : {mat.conductivity(1200.0):.4f} W/(m·K)")
            lines.append(f"  rho_ref / cp   : {mat.density_ref:.1f} kg/m³ | {mat.cp_ref:.1f} J/(kg·K)")
            lines.append(f"  alpha_linear   : {mat.alpha_linear:.3e} 1/K")
            lines.append(f"  Fonte          : {mat.citation}")
            return "\n".join(lines)
        lines.append("=== Banco de Materiais Sólidos (`materials.yaml`) ===")
        for mname in mdb.list_names():
            mat = mdb.get(mname)
            lines.append(
                f"  • {mname:<15} [{mat.category:<10}] lei={mat.thermal_conductivity.law:<20} "
                f"k(600K)={mat.conductivity(600.0):6.2f} W/(m·K) | {mat.display_name}"
            )
        lines.append("")
        lines.append("Presets de vareta combustível:")
        for pname in mdb.list_fuel_rod_presets():
            pr = mdb.get_fuel_rod_preset(pname)
            lines.append(
                f"  • {pname:<22} r_f={pr.r_fuel * 1e3:.3f} mm, r_ci={pr.r_clad_inner * 1e3:.3f} mm, "
                f"r_co={pr.r_clad_outer * 1e3:.3f} mm ({pr.fuel_material} / {pr.clad_material})"
            )
        return "\n".join(lines)

    if section == "grids":
        gdb = SpacerGridDatabase.load(db_file)
        if name is not None:
            rec = gdb.get_template(name)
            lines.append(f"=== Template de Grade: {rec.name} ===")
            lines.append(f"  Descrição : {rec.description}")
            lines.append(f"  Fonte     : {rec.citation}")
            for fk, fv in rec.fields.items():
                lines.append(f"  {fk:<26}: {fv}")
            return "\n".join(lines)
        lines.append("=== Banco de Grades Espaçadoras (`spacer_grids.yaml`) ===")
        lines.append("Tabela A.1 — Coeficientes de Arrasto C_d (Chun & Oh 1998; In et al. 2002; Santos 2012):")
        for comp, shapes in gdb.list_drag_table().items():
            pairs = ", ".join(f"{sh}={cd:.2f}" for sh, cd in shapes.items())
            lines.append(f"  • {comp:<12}: {pairs}")
        lines.append("")
        lines.append("Templates de grade:")
        for tname in gdb.list_templates():
            rec = gdb.get_template(tname)
            lines.append(f"  • {tname:<24} — {rec.description}")
        lines.append("")
        lines.append("Bancos axiais padrão:")
        for bname in gdb.list_banks():
            bk = gdb.get_bank(bname)
            lines.append(f"  • {bname:<24} ({len(bk.entries) or bk.default_n_grids} grades) — {bk.description}")
        return "\n".join(lines)

    if section == "assemblies":
        adb = AssemblyDatabase.load(db_file)
        if name is not None:
            a = adb.get(name)
            lines.append(f"=== Elemento Combustível / Feixe: {a.name} ===")
            lines.append(f"  Descrição      : {a.description}")
            lines.append(f"  Grade          : {a.n_rods}x{a.n_rods} | P={a.pitch * 1e3:.2f} mm | d={a.rod_diameter * 1e3:.2f} mm | H={a.height:.3f} m")
            lines.append(f"  Tubos guia     : {len(a.guide_tube_positions)} (d_gt={a.guide_tube_diameter * 1e3:.2f} mm)")
            lines.append(f"  Fonte          : {a.citation}")
            return "\n".join(lines)
        lines.append("=== Banco de Elementos Combustíveis (`assemblies.yaml`) ===")
        for aname in adb.list_names():
            a = adb.get(aname)
            lines.append(
                f"  • {aname:<22} {a.n_rods:2d}x{a.n_rods:<2d} P={a.pitch * 1e3:5.2f} mm "
                f"d={a.rod_diameter * 1e3:5.2f} mm H={a.height:5.3f} m — {a.description}"
            )
        return "\n".join(lines)

    if section == "kinetics":
        kdb = KineticsDatabase.load(db_file)
        if name is not None:
            if name in kdb.list_delayed_presets():
                dp = kdb.get_delayed_preset(name)
                lines.append(f"=== Cinética Pontual (Nêutrons Atrasados): {dp.name} ===")
                lines.append(f"  Nome      : {dp.display_name}")
                lines.append(f"  beta_eff  : {dp.beta_total:.6f} ({dp.beta_total * 1e5:.1f} pcm)")
                lines.append(f"  Lambda    : {dp.lambda_gen:.3e} s")
                lines.append(f"  Grupos    : {len(dp.beta_i)}")
                for i, (b, lam) in enumerate(zip(dp.beta_i, dp.lambda_i, strict=True), start=1):
                    lines.append(f"    g{i}: beta={b:.6e}, lambda={lam:.5f} 1/s")
                lines.append(f"  Fonte     : {dp.citation}")
                return "\n".join(lines)
            dh = kdb.get_decay_preset(name)
            lines.append(f"=== Calor de Decaimento: {dh.name} ===")
            lines.append(f"  Nome      : {dh.display_name}")
            lines.append(f"  Grupos    : {len(dh.lambda_s_inv)} | Q_fiss={dh.q_fission_mev:.1f} MeV")
            lines.append(f"  Fonte     : {dh.citation}")
            return "\n".join(lines)
        lines.append("=== Banco de Cinética 0D e Calor de Decaimento (`kinetics.yaml`) ===")
        lines.append("Presets de nêutrons atrasados (6 grupos):")
        for kname in kdb.list_delayed_presets():
            dp = kdb.get_delayed_preset(kname)
            lines.append(
                f"  • {kname:<24} beta_eff={dp.beta_total * 1e5:5.1f} pcm  Lambda={dp.lambda_gen:.2e} s — {dp.display_name}"
            )
        lines.append("")
        lines.append("Presets de calor de decaimento:")
        for dname in kdb.list_decay_presets():
            dh = kdb.get_decay_preset(dname)
            lines.append(
                f"  • {dname:<28} ({len(dh.lambda_s_inv):2d} grupos) — {dh.display_name}"
            )
        lines.append("")
        lines.append("Actinídeos (captura U-238):")
        act = kdb.actinides
        lines.append(
            f"  • U-239  : lambda={act.lambda_u239:.3e} 1/s, E={act.energy_u239_mev:.3f} MeV"
        )
        lines.append(
            f"  • Np-239 : lambda={act.lambda_np239:.3e} 1/s, E={act.energy_np239_mev:.3f} MeV "
            f"(R padrão = {act.default_capture_ratio:.2f})"
        )
        return "\n".join(lines)

    bench = load_santos2012_benchmark_data(db_file)
    lines.append("=== Benchmarks Tese Santos (2012) & Karoutas et al. (1995) ===")
    for key in ("karoutas_1995_as", "santos_2012_cdtn_asc"):
        sec_b = bench[key]
        lines.append(f"  • {key}: {sec_b['description']}")
        lines.append(f"    Estações LDV SF : {len(sec_b['secondary_flow_ldv']['stations'])} pontos")
    return "\n".join(lines)


def _normalize_argv(argv: Sequence[str]) -> list[str]:
    """Permite atalho direto `pysubchannel caso.yaml` equivalente a `pysubchannel run caso.yaml`."""
    args = list(argv)
    if args and not args[0].startswith("-") and args[0] not in _SUBCOMMANDS:
        return ["run", *args]
    return args


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = _build_parser()
    if not raw_argv:
        parser.print_help()
        return 0

    args = parser.parse_args(_normalize_argv(raw_argv))

    try:
        if args.command in ("presets", "preset"):
            if args.name is None:
                print("=== Presets Oficiais PySubchannel (arquivos YAML legíveis) ===")
                for p in list_presets().values():
                    al = f" (aliases: {', '.join(p.aliases)})" if p.aliases else ""
                    print(f"  • {p.name:<22} [{p.mode:<6}] — {p.description}{al}")
                    print(f"    Arquivo: {p.path}")
                print("")
                print(
                    "Use `pysubchannel presets <nome>` para ler o arquivo completo, "
                    "`pysubchannel init <nome> -o caso.yaml` para copiar ou "
                    "`preset: <nome>` no topo do seu YAML para herdar."
                )
                return 0
            preset_path = get_preset_path(args.name)
            print(f"# Arquivo do preset: {preset_path}")
            print(preset_path.read_text(encoding="utf-8"), end="")
            return 0

        if args.command in ("schema", "banana", "help-input"):
            print(describe_schema(args.path))
            return 0

        if args.command in ("db", "database"):
            print(_format_db_output(args.section, args.name, args.db_file))
            return 0

        if args.command == "init":
            content = generate_template(args.template)
            if args.output is None:
                print(content, end="")
                return 0
            dst = Path(args.output)
            if dst.exists() and not args.force:
                print(
                    f"Ops! Isso não está certo — o arquivo '{dst}' já existe. "
                    "Use `--force` para sobrescrever ou escolha outro caminho com `-o`.",
                    file=sys.stderr,
                )
                return 2
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(content, encoding="utf-8")
            print(f"Template '{args.template}' salvo em: {dst.resolve()}")
            return 0

        if args.command == "validate":
            sim = SimulationInput.from_file(args.input_file)
            if args.check_build:
                built = build_simulation(sim)
                geom = built.session.geom
                print(
                    f"[OK] Arquivo válido e malha compilada com sucesso: '{sim.case.name}' "
                    f"(modo={sim.mode}, canais={geom.n_ch}, gaps={geom.n_gap}, "
                    f"planos={geom.n_z}, fluido={built.actual_fluid_source.upper()})."
                )
            else:
                print(
                    f"[OK] Arquivo de entrada válido: '{sim.case.name}' "
                    f"(modo={sim.mode}, P_out={sim.operating.pressure_out * 1e-6:.3f} MPa, "
                    f"T_in={sim.operating.t_inlet - 273.15:.2f} °C)."
                )
            return 0

        if args.command == "run":
            sim = SimulationInput.from_file(args.input_file)
            if args.vtk and not args.no_vtk:
                sim = replace(sim, outputs=replace(sim.outputs, vtk=True))
            elif args.no_vtk:
                sim = replace(sim, outputs=replace(sim.outputs, vtk=False))

            result = run_simulation_input(sim, output_dir=args.output_dir)
            if not args.quiet and sim.outputs.print_summary:
                print(result.format_report())
            return 0

        parser.print_help()
        return 0
    except InputValidationError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nSimulação interrompida pelo usuário.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Erro durante execução: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
