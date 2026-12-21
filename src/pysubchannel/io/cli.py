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
from pysubchannel.io.examples_catalog import list_examples_by_theme
from pysubchannel.io.input_file import (
    SimulationInput,
    generate_template,
    get_preset_path,
    list_templates,
)
from pysubchannel.io.runner import build_simulation, run_simulation_input
from pysubchannel.io.schema import InputValidationError, describe_schema

_SUBCOMMANDS = frozenset(
    {
        "run",
        "validate",
        "init",
        "examples",
        "example",
        "presets",
        "preset",
        "schema",
        "banana",
        "help-input",
        "db",
        "database",
        "coupling",
    }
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
        "--workdir",
        type=str,
        default=None,
        help="Pasta de trabalho onde será criada `<NOME>_RES/` (padrão: diretório atual).",
    )
    p_run.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default=None,
        help="Sobrepõe o diretório de saída (`<workdir>/<NOME>_RES/`).",
    )
    p_run.add_argument(
        "--vtk",
        action="store_true",
        help="Garante exportação de malhas 3D ParaView (.vtu/.vtm) (já habilitado por padrão).",
    )
    p_run.add_argument(
        "--no-vtk",
        action="store_true",
        help="Desativa exportação ParaView VTK (.vtu/.vtm) mesmo se habilitada no arquivo.",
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

    # 4. examples / presets (alias retrocompatível)
    p_examples = sub.add_parser(
        "examples",
        aliases=["example", "presets", "preset"],
        help="Lista os arquivos YAML de exemplo organizados por tema em `examples/` (ou exibe um arquivo).",
    )
    p_examples.add_argument(
        "name",
        nargs="?",
        default=None,
        help="Nome, ID temático (ex.: `bundles/pwr_3x3`) ou tema para inspecionar.",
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

    # 7. coupling (Onda 5, v0.5.0)
    p_coup = sub.add_parser(
        "coupling",
        help="Ferramentas de acoplamento multifísico (status, preCICE XML, FMI FMU, GCI).",
    )
    coup_sub = p_coup.add_subparsers(dest="coupling_action", metavar="AÇÃO")
    coup_sub.add_parser("status", help="Exibe disponibilidade de openmc, precice, fmpy, pythonfmu.")

    p_pcfg = coup_sub.add_parser("precice-config", help="Gera `precice-config.xml` (v3).")
    p_pcfg.add_argument(
        "scenario",
        choices=[
            "openfoam_subchannel",
            "offbeat_subchannel",
            "three_way_openfoam_subchannel_offbeat",
            "four_way_openmc_openfoam_subchannel_offbeat",
        ],
    )
    p_pcfg.add_argument("-o", "--output", type=str, default=None, help="Arquivo XML de saída.")
    p_pcfg.add_argument("--time-window", type=float, default=0.1)
    p_pcfg.add_argument("--max-time", type=float, default=1.0)

    p_fmu = coup_sub.add_parser("export-fmu", help="Exporta pacote `.fmu` FMI 2.0 CS.")
    p_fmu.add_argument("input_file", type=str, help="Arquivo YAML base do caso.")
    p_fmu.add_argument("-o", "--output", type=str, required=True, help="Caminho `.fmu` de saída.")
    p_fmu.add_argument("--inlet-bc", choices=["enthalpy", "temperature"], default="enthalpy")
    p_fmu.add_argument("--model-name", type=str, default="PySubchannelFMU")
    p_fmu.add_argument("--pythonfmu", action="store_true", help="Compila usando `pythonfmu` (lazy).")

    p_man = coup_sub.add_parser("fmi-manifest", help="Exibe variáveis SI ou `modelDescription.xml`.")
    p_man.add_argument("--xml", action="store_true", help="Imprime `modelDescription.xml`.")
    p_man.add_argument("--inlet-bc", choices=["enthalpy", "temperature"], default="enthalpy")
    p_man.add_argument("--model-name", type=str, default="PySubchannelFMU")

    p_gci = coup_sub.add_parser("gci-demo", help="Demonstração GCI 3 malhas (Vieira et al., 2020).")
    p_gci.add_argument("--n-z", type=str, default="6,12,24", help="Três resoluções axiais (ex.: 6,12,24).")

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


def _handle_coupling_cli(args: argparse.Namespace) -> int:
    from pysubchannel.coupling.base import get_coupling_availability
    from pysubchannel.coupling.fmi_adapter import (
        FMU_VARIABLES,
        export_fmu,
        generate_model_description_xml,
    )
    from pysubchannel.coupling.precice_adapter import generate_precice_config_xml

    act = getattr(args, "coupling_action", None)
    if act == "status" or act is None:
        avail = get_coupling_availability()
        print("=== Acoplamento Multifísico — PySubchannel v0.5.0 ===")
        for pkg, ok in avail.items():
            mark = "INSTALADO" if ok else "ausente (mock/lazy)"
            print(f"  • {pkg:<12}: {mark}")
        print("")
        print("Contrato único: CouplableThermalHydraulics / SubchannelSession (SI estrito)")
        print("Instale extras opcionais via: pip install -e \".[coupling]\"")
        return 0

    if act == "precice-config":
        xml_text = generate_precice_config_xml(
            args.scenario,
            time_window_size=float(args.time_window),
            max_time=float(args.max_time),
        )
        if args.output:
            dst = Path(args.output)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(xml_text, encoding="utf-8")
            print(f"preCICE config salvo em: {dst.resolve()}")
        else:
            print(xml_text, end="")
        return 0

    if act == "export-fmu":
        out = export_fmu(
            args.input_file,
            args.output,
            inlet_bc_type=args.inlet_bc,
            model_name=args.model_name,
            build_with_pythonfmu=bool(args.pythonfmu),
        )
        print(f"FMU exportado em: {out.resolve()}")
        return 0

    if act == "fmi-manifest":
        if args.xml:
            print(
                generate_model_description_xml(
                    args.model_name, inlet_bc_type=args.inlet_bc
                ),
                end="",
            )
            return 0
        print("=== Manifesto FMI 2.0 CS — Variáveis SI ===")
        for v in FMU_VARIABLES:
            print(
                f"  vr={v.value_reference:<3} {v.causality:<9} {v.name:<22} [{v.unit:<5}] — {v.description}"
            )
        return 0

    if act == "gci-demo":
        import numpy as np

        from pysubchannel.backends.base import SolverConfig
        from pysubchannel.core.builders import PWRAssembly
        from pysubchannel.core.properties import build_analytic_pwr_table
        from pysubchannel.coupling.openmc_adapter import (
            OpenMCCoupler,
            OpenMCCouplingConfig,
            SurrogateNeutronicsDriver,
        )
        from pysubchannel.coupling.relaxation import RelaxationConfig
        from pysubchannel.coupling.uncertainty import run_gci_discretization_study
        from pysubchannel.session import SubchannelSession

        levels = [int(x.strip()) for x in str(args.n_z).split(",") if x.strip()]
        if len(levels) != 3:
            print("Erro: --n-z requer exatamente 3 inteiros separados por vírgula (ex.: 6,12,24).", file=sys.stderr)
            return 2
        fluid = build_analytic_pwr_table(constant_properties=False)

        def _run_lvl(nz: int) -> dict[str, object]:
            assy = PWRAssembly(n_rods=2, pitch=12.6e-3, rod_diameter=9.5e-3, height=3.66, n_z=nz)
            sess = SubchannelSession.from_assembly(
                assy, fluid, config=SolverConfig(max_outer_iter=150, tol_pressure=1e-9, tol_enthalpy=1e-9)
            )
            m_in = 3200.0 * sess.geom.area
            h_in = np.full(sess.geom.n_ch, 1.28e6, dtype=np.float64)
            sess.set_inlet_bc(m_in, h_in, pressure_out=15.5e6)
            p_tot = 4.0 * 20.0e3 * 3.66
            drv = SurrogateNeutronicsDriver(nz, sess.geom.n_ch, z_nodes=sess.geom.z_nodes, total_power_w=p_tot)
            cpl = OpenMCCoupler(
                sess,
                drv,
                OpenMCCouplingConfig(
                    total_power_w=p_tot,
                    relaxation=RelaxationConfig(scheme="aitken", omega=0.5),
                    max_iterations=15,
                    tol_power=1.0e-4,
                ),
            )
            res = cpl.run_steady()
            return {
                "scalars": {
                    "k_eff": float(res.k_eff or 0.0),
                    "delta_p_core_pa": float(sess.get_system_response()["delta_p_core"]),
                    "t_out_k": float(sess.get_system_response()["t_out_mixed"]),
                }
            }

        rep = run_gci_discretization_study(_run_lvl, levels, domain_length=3.66)
        print(f"=== Estudo GCI (Vieira et al., 2020) — malhas {levels} ===")
        for name, sc in rep.scalars.items():
            print(
                f"  • {name:<16}: fine={sc.phi_fine:.6g}  ext={sc.phi_ext_21:.6g}  "
                f"p={sc.apparent_order_p:.2f}  GCI={sc.gci_fine_21 * 100:.3f}%  ({sc.convergence_type})"
            )
        return 0

    return 2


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
        if args.command in ("examples", "example", "presets", "preset"):
            if args.name is None:
                print("=== Exemplos YAML PySubchannel (organizados por tema em `examples/`) ===")
                for grp in list_examples_by_theme():
                    print(f"\n[{grp['theme']}] {grp['label']}")
                    for item in grp["items"]:
                        tr_tag = " [transiente]" if item["is_transient"] else ""
                        print(f"  • {item['id']:<42} [{item['mode']:<12}]{tr_tag} — {item['description']}")
                        print(f"    Arquivo: {item['rel_path']}")
                print("")
                print(
                    "Use `pysubchannel examples <id_ou_nome>` para ler o arquivo completo, "
                    "`pysubchannel init <id_ou_nome> -o caso.yaml` para criar uma cópia editável "
                    "ou `pysubchannel run <caminho.yaml>` para executar."
                )
                return 0
            # Permite filtrar por tema
            groups = list_examples_by_theme()
            match_grp = next((g for g in groups if g["theme"].lower() == args.name.strip().lower()), None)
            if match_grp is not None:
                print(f"=== [{match_grp['theme']}] {match_grp['label']} ===")
                for item in match_grp["items"]:
                    print(f"  • {item['id']:<42} — {item['description']}")
                    print(f"    Arquivo: {item['rel_path']}")
                return 0
            preset_path = get_preset_path(args.name)
            print(f"# Arquivo de exemplo: {preset_path}")
            print(preset_path.read_text(encoding="utf-8"), end="")
            return 0

        if args.command in ("schema", "banana", "help-input"):
            print(describe_schema(args.path))
            return 0

        if args.command in ("db", "database"):
            print(_format_db_output(args.section, args.name, args.db_file))
            return 0

        if args.command == "coupling":
            return _handle_coupling_cli(args)

        if args.command == "init":
            content = generate_template(args.template, strip_example_flag=(args.output is not None))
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

            result = run_simulation_input(
                sim,
                output_dir=args.output_dir,
                workdir=None if args.output_dir is not None else (args.workdir or Path.cwd()),
                save_bundle=True,
            )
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
