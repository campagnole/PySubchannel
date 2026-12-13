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
from pysubchannel.io.input_file import (
    SimulationInput,
    generate_template,
    get_preset_path,
    list_templates,
)
from pysubchannel.io.presets import list_presets
from pysubchannel.io.runner import build_simulation, run_simulation_input
from pysubchannel.io.schema import InputValidationError, describe_schema

_SUBCOMMANDS = frozenset({"run", "validate", "init", "presets", "preset", "schema", "banana", "help-input"})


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

    return parser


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
