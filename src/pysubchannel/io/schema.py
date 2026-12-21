"""Registro declarativo do schema de entrada e motor de diagnóstico 'banana' (OpenFOAM).

Fornece:
  - ``FieldSpec`` e ``INPUT_SCHEMA``: fonte única da verdade para todas as seções,
    variáveis, opções válidas, unidades SI/aceitas, faixas físicas e exemplos.
  - ``load_yaml_with_lines``: leitura YAML segura com rastreamento exato do número da
    linha de cada chave/item e detecção de chaves duplicadas.
  - ``InputIssue`` e ``InputValidationError``: formatação consistente no padrão
    *"Ops! Isso não está certo — esperamos por algo assim:"*, incluindo o recurso
    ``banana`` / ``?`` / ``help``, sugestões de typo e bloco mínimo para rodar.
  - ``describe_schema``: consulta direta do schema (CLI ``pysubchannel schema``).
"""

from __future__ import annotations

import difflib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from pysubchannel.io.examples_catalog import list_example_choices_with_files
from pysubchannel.io.units import QUANTITIES

# Tokens que ativam explicitamente o recurso "banana" do OpenFOAM
BANANA_TOKENS: frozenset[str] = frozenset(
    {"banana", "?", "help", "ajuda", "options", "opcoes", "opções"}
)


def is_banana_token(value: Any) -> bool:
    """Retorna True se ``value`` é uma palavra-chave de consulta 'banana' (estilo OpenFOAM)."""
    return isinstance(value, str) and value.strip().lower() in BANANA_TOKENS


@dataclass(frozen=True)
class FieldSpec:
    """Metadados descritivos de um campo ou seção do arquivo único de entrada."""

    name: str
    kind: str  # "section", "enum", "float", "int", "bool", "string", "path", "list", "matrix", "coord_list", "coord_map"
    summary: str
    example: str
    choices: dict[str, str] | None = None
    quantity: str | None = None
    unit_si: str | None = None
    min_val: float | None = None
    max_val: float | None = None
    exclusive_min: bool = False
    exclusive_max: bool = False
    typical_range: str | None = None
    default: Any = None
    required_hint: str | None = None
    structure_hint: str | None = None
    children: dict[str, FieldSpec] | None = None


@dataclass(frozen=True)
class InputIssue:
    """Um problema estruturado detectado durante a leitura/validação do arquivo de entrada."""

    path: str
    received: Any
    reason: str
    summary: str
    expected_lines: tuple[str, ...]
    example: str | None = None
    line: int | None = None
    suggestion: str | None = None
    is_missing: bool = False
    is_banana: bool = False


class InputValidationError(ValueError):
    """Erro de validação com diagnóstico detalhado no estilo 'banana' do OpenFOAM."""

    def __init__(
        self,
        issues: Sequence[InputIssue],
        *,
        source_name: str | Path | None = None,
        minimal_hint: str | None = None,
        mode_hint: str | None = None,
    ) -> None:
        self.issues: tuple[InputIssue, ...] = tuple(issues)
        self.source_name: str | None = None if source_name is None else str(source_name)
        self.minimal_hint: str | None = minimal_hint
        self.mode_hint: str | None = mode_hint
        super().__init__(
            format_validation_error(
                self.issues,
                source_name=self.source_name,
                minimal_hint=self.minimal_hint,
                mode_hint=self.mode_hint,
            )
        )


def _format_value_repr(val: Any) -> str:
    if val is None:
        return "null (vazio)"
    if isinstance(val, str):
        return f"{val!r}"
    if isinstance(val, (dict, list)):
        if len(val) > 6:
            return f"<{type(val).__name__} com {len(val)} itens>"
        return repr(val)
    return repr(val)


def format_field_expectation(spec: FieldSpec) -> tuple[str, ...]:
    """Gera linhas legíveis descrevendo o que é esperado para ``spec``."""
    lines: list[str] = []

    if spec.kind == "enum" and spec.choices:
        max_k = max((len(k) for k in spec.choices), default=10)
        for opt, desc in spec.choices.items():
            default_tag = (
                " [padrão]"
                if isinstance(spec.default, str) and spec.default.lower() == opt.lower()
                else ""
            )
            lines.append(f"  • {opt:<{max_k}} — {desc}{default_tag}")
        return tuple(lines)

    if spec.kind == "section" and spec.children:
        max_k = max((len(k) for k in spec.children), default=12)
        for cname, cspec in spec.children.items():
            tag = _compact_type_tag(cspec)
            lines.append(f"  • {cname:<{max_k}} — {cspec.summary} [{tag}]")
        return tuple(lines)

    if spec.kind in ("float", "int"):
        tipo = "Número inteiro (int)" if spec.kind == "int" else "Número real (float)"
        bounds: list[str] = []
        if spec.min_val is not None:
            op = ">" if spec.exclusive_min else ">="
            bounds.append(f"{op} {_fmt_num(spec.min_val)}")
        if spec.max_val is not None:
            op = "<" if spec.exclusive_max else "<="
            bounds.append(f"{op} {_fmt_num(spec.max_val)}")
        bound_str = f" ({', '.join(bounds)})" if bounds else ""

        unit_part = ""
        if spec.quantity and spec.quantity in QUANTITIES:
            qspec = QUANTITIES[spec.quantity]
            units_str = ", ".join(qspec.display_units)
            unit_part = f" em {qspec.unit_si} (SI) — ou com unidade explícita: {units_str}"
        elif spec.unit_si:
            unit_part = f" em {spec.unit_si}"

        lines.append(f"  • {tipo}{bound_str}{unit_part}")
        if spec.typical_range:
            lines.append(f"  • Faixa típica: {spec.typical_range}")
        if spec.default is not None:
            lines.append(f"  • Padrão se omitido: {spec.default}")
        return tuple(lines)

    if spec.kind == "bool":
        def_str = f" (padrão: {str(spec.default).lower()})" if spec.default is not None else ""
        lines.append(f"  • Booleano YAML: true ou false{def_str}")
        return tuple(lines)

    if spec.kind in ("string", "path"):
        tipo = "Caminho de arquivo/diretório (string)" if spec.kind == "path" else "Texto (string)"
        def_str = f" (padrão: {spec.default!r})" if spec.default is not None else ""
        lines.append(f"  • {tipo}{def_str}")
        if spec.structure_hint:
            lines.append(f"  • {spec.structure_hint}")
        return tuple(lines)

    # Estruturas compostas: list, matrix, coord_list, coord_map
    if spec.structure_hint:
        lines.append(f"  • {spec.structure_hint}")
    else:
        lines.append(f"  • Estrutura esperada do tipo '{spec.kind}'.")
    if spec.children:
        lines.append("  • Campos aceitos em cada item:")
        max_k = max((len(k) for k in spec.children), default=12)
        for cname, cspec in spec.children.items():
            tag = _compact_type_tag(cspec)
            lines.append(f"      - {cname:<{max_k}} — {cspec.summary} [{tag}]")
    return tuple(lines)


def _fmt_num(v: float) -> str:
    if float(v).is_integer() and abs(v) < 1e6:
        return str(int(v))
    return f"{v:g}"


def _compact_type_tag(spec: FieldSpec) -> str:
    if spec.kind == "enum" and spec.choices:
        opts = " | ".join(spec.choices.keys())
        return opts
    if spec.kind in ("float", "int"):
        unit = f" {spec.unit_si}" if spec.unit_si else ""
        req = ", obrigatório" if spec.required_hint == "always" else ""
        return f"{spec.kind}{unit}{req}"
    if spec.kind == "bool":
        if spec.default is not None:
            return f"bool, padrão: {str(spec.default).lower()}"
        return "bool"
    if spec.kind == "section":
        return "seção YAML"
    return spec.kind


def format_validation_error(
    issues: Sequence[InputIssue],
    *,
    source_name: str | None = None,
    minimal_hint: str | None = None,
    mode_hint: str | None = None,
) -> str:
    """Formata todas as inconsistências no padrão amigável 'Ops! Isso não está certo'."""
    src_part = f" no arquivo '{source_name}'" if source_name else ""
    n = len(issues)
    plural = "problema encontrado" if n == 1 else "problemas encontrados"
    bar = "=" * 76
    out: list[str] = [
        bar,
        f"Ops! Isso não está certo{src_part} ({n} {plural}):",
        bar,
    ]

    for idx, issue in enumerate(issues, start=1):
        loc = f"`{issue.path}`" if issue.path else "raiz do arquivo"
        line_tag = f" (linha {issue.line})" if issue.line is not None else ""
        banana_tag = '  [modo "banana"]' if issue.is_banana else ""
        out.append("")
        if issue.is_missing:
            out.append(
                f"[{idx}] Ops! Isso não está certo — faltando {loc}{line_tag}:{banana_tag}"
            )
        else:
            out.append(
                f"[{idx}] Ops! Isso não está certo em {loc}{line_tag}:{banana_tag}"
            )
            out.append(f"    Recebido : {_format_value_repr(issue.received)}")
        if issue.reason:
            out.append(f"    Motivo   : {issue.reason}")
        if issue.summary:
            out.append(f"    O que é  : {issue.summary}")
        if issue.suggestion:
            out.append(f"    Sugestão : {issue.suggestion}")
        out.append("    Esperamos por algo assim:")
        for line in issue.expected_lines:
            out.append(f"    {line}")
        if issue.example:
            ex_lines = issue.example.splitlines()
            if len(ex_lines) == 1:
                out.append(f"    Exemplo  : {ex_lines[0]}")
            else:
                out.append("    Exemplo  :")
                for el in ex_lines:
                    out.append(f"      {el}")

    if minimal_hint:
        mode_lbl = f" (modo `{mode_hint}`)" if mode_hint else ""
        out.append("")
        out.append("-" * 76)
        out.append(f"Mínimo necessário para rodar{mode_lbl}:")
        out.append("-" * 76)
        out.append(minimal_hint.rstrip())

    out.append("")
    out.append(
        'Dica: coloque `banana` (ou `?`) em qualquer variável ou seção e rode '
        '`pysubchannel validate <arquivo.yaml>` para listar todas as opções aceitas.'
    )
    return "\n".join(out)


def suggest_closest(received: str, valid_keys: Sequence[str]) -> str | None:
    """Retorna sugestão 'Você quis dizer `...`?' se houver correspondência aproximada."""
    if not received or is_banana_token(received):
        return None
    matches = difflib.get_close_matches(received.strip().lower(), list(valid_keys), n=2, cutoff=0.55)
    if not matches:
        return None
    if len(matches) == 1:
        return f"Você quis dizer `{matches[0]}`?"
    return f"Você quis dizer `{matches[0]}` ou `{matches[1]}`?"


# ==================== LEITOR YAML COM RASTREAMENTO DE LINHAS ====================


def _collect_node_lines(
    node: yaml.Node,
    prefix: str,
    line_map: dict[str, int],
    duplicates: list[tuple[str, int, int]],
) -> None:
    """Percorre a árvore AST do PyYAML registrando números de linha (1-based) e duplicatas."""
    if isinstance(node, yaml.MappingNode):
        seen_keys: dict[str, int] = {}
        for k_node, v_node in node.value:
            key_str = str(k_node.value)
            child_path = f"{prefix}.{key_str}" if prefix else key_str
            line_no = k_node.start_mark.line + 1
            if key_str in seen_keys:
                duplicates.append((child_path, seen_keys[key_str], line_no))
            else:
                seen_keys[key_str] = line_no
            line_map[child_path] = line_no
            _collect_node_lines(v_node, child_path, line_map, duplicates)
    elif isinstance(node, yaml.SequenceNode):
        for idx, item_node in enumerate(node.value):
            item_path = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
            line_map[item_path] = item_node.start_mark.line + 1
            _collect_node_lines(item_node, item_path, line_map, duplicates)


def load_yaml_with_lines(
    text: str,
    *,
    source_name: str | Path | None = None,
) -> tuple[Any, dict[str, int]]:
    """Carrega YAML com rastreamento de linhas e detecção de chaves duplicadas."""
    try:
        root_node = yaml.compose(text, Loader=yaml.SafeLoader)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        line_no = int(mark.line) + 1 if mark is not None else None
        problem = str(getattr(exc, "problem", exc))
        issue = InputIssue(
            path="",
            received="<erro de sintaxe YAML>",
            reason=f"Não foi possível ler o YAML: {problem}.",
            summary="Arquivo de entrada declarativo em formato YAML (indentação por espaços, chave: valor).",
            expected_lines=(
                "  • Sintaxe YAML válida: use espaços (não TABs) e `chave: valor` com espaço após `:`.",
                "  • Strings com caracteres especiais devem ficar entre aspas.",
            ),
            example=minimal_yaml_snippet("bundle"),
            line=line_no,
        )
        raise InputValidationError([issue], source_name=source_name) from exc

    if root_node is None:
        return None, {}

    line_map: dict[str, int] = {"": root_node.start_mark.line + 1}
    duplicates: list[tuple[str, int, int]] = []
    _collect_node_lines(root_node, "", line_map, duplicates)

    if duplicates:
        issues: list[InputIssue] = []
        for dup_path, first_line, second_line in duplicates:
            issues.append(
                InputIssue(
                    path=dup_path,
                    received=f"chave repetida (linhas {first_line} e {second_line})",
                    reason=f"A chave `{dup_path}` foi declarada mais de uma vez (primeiro na linha {first_line}).",
                    summary="Cada chave deve aparecer apenas uma vez dentro da mesma seção YAML.",
                    expected_lines=(
                        "  • Remova a duplicata e mantenha apenas uma definição para esta variável.",
                    ),
                    line=second_line,
                )
            )
        raise InputValidationError(issues, source_name=source_name)

    data = yaml.safe_load(text)
    return data, line_map


# ==================== REGISTRO CANÔNICO DO SCHEMA (FONTE ÚNICA) ====================


CASE_FIELDS: dict[str, FieldSpec] = {
    "name": FieldSpec(
        name="name",
        kind="string",
        summary="Nome identificador curto do caso de simulação (usado nos logs e prefixo de arquivos de saída).",
        default="pysubchannel_case",
        example="name: pwr_3x3_didatico",
    ),
    "description": FieldSpec(
        name="description",
        kind="string",
        summary="Descrição livre em texto para documentar o objetivo da simulação.",
        default="",
        example='description: "Análise estacionária bifásica com grade misturadora"',
    ),
    "schema_version": FieldSpec(
        name="schema_version",
        kind="int",
        summary="Versão do formato do arquivo de entrada PySubchannel.",
        min_val=1,
        max_val=1,
        default=1,
        example="schema_version: 1",
    ),
    "is_example": FieldSpec(
        name="is_example",
        kind="bool",
        summary=(
            "Protege o arquivo contra sobrescrita direta na GUI (Save redireciona para Save As). "
            "Pode ser usado também em arquivos de exemplo próprios do usuário em qualquer pasta."
        ),
        default=False,
        example="is_example: true",
    ),
}

INITIAL_CONDITION_FIELDS: dict[str, FieldSpec] = {
    "enabled": FieldSpec(
        name="enabled",
        kind="bool",
        summary="Ativa o uso de um resultado salvo (`*_RES` ou `checkpoint.npz`) como condição inicial.",
        default=True,
        example="enabled: true",
    ),
    "source": FieldSpec(
        name="source",
        kind="path",
        summary=(
            "Caminho para uma pasta de resultados `<NOME>_RES/` ou diretamente para um arquivo "
            "`checkpoint.npz` gerado pelo PySubchannel."
        ),
        structure_hint="Caminho relativo ao arquivo YAML ou absoluto (ex.: ./caso_base_RES ou ./checkpoint.npz).",
        example="source: ./caso_base_RES",
    ),
    "allow_axial_interpolation": FieldSpec(
        name="allow_axial_interpolation",
        kind="bool",
        summary=(
            "Permite interpolar axialmente os campos em coordenada normalizada ξ ∈ [0, 1] quando "
            "`n_z` ou `z_nodes` diferirem do checkpoint de origem (exige mesmo `n_ch` e `n_gap`)."
        ),
        default=True,
        example="allow_axial_interpolation: true",
    ),
    "reset_time": FieldSpec(
        name="reset_time",
        kind="bool",
        summary=(
            "Se `true`, reinicia `t = t_start` (e cinética/decaimento de equilíbrio) ao partir de um "
            "checkpoint transiente. Se `false`, continua a partir do tempo salvo no checkpoint."
        ),
        default=False,
        example="reset_time: false",
    ),
}

SPACER_GRID_ITEM_FIELDS: dict[str, FieldSpec] = {
    "z_center": FieldSpec(
        name="z_center",
        kind="float",
        summary="Elevação axial do centro da grade espaçadora a partir da entrada (z = 0).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        typical_range="0 a height (ex.: 1.83 m)",
        example="z_center: 1.83 m   # ou use z_bottom",
    ),
    "z_bottom": FieldSpec(
        name="z_bottom",
        kind="float",
        summary="Alternativa a `z_center`: elevação axial da face inferior da grade espaçadora.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        example="z_bottom: 1.81 m",
    ),
    "strap_height": FieldSpec(
        name="strap_height",
        kind="float",
        summary="Altura axial da cinta (strap) da grade espaçadora.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        typical_range="25 a 45 mm (0.025 a 0.045 m)",
        default=0.040,
        example="strap_height: 40 mm   # ou 0.040",
    ),
    "grid_type": FieldSpec(
        name="grid_type",
        kind="enum",
        summary="Categoria construtiva da grade espaçadora.",
        choices={
            "mv": "Grade estrutural com aletas misturadoras (Mixing Vane)",
            "nmv": "Grade estrutural sem aletas (Non-Mixing Vane)",
            "ifm": "Grade misturadora intermediária (Intermediate Flow Mixer)",
            "simple": "Grade de suporte simples (ex.: PSBT B5)",
            "support": "Grade de suporte nas extremidades",
        },
        default="mv",
        example="grid_type: mv",
    ),
    "loss_model": FieldSpec(
        name="loss_model",
        kind="enum",
        summary="Modelo físico para o coeficiente de perda de carga localizada K da grade.",
        choices={
            "direct": "Coeficiente K informado diretamente em `k_loss` (padrão)",
            "rehme": "Correlação de Rehme (1973): K = C_v(Re) * blockage_ratio^2",
            "detailed_geometric": "Modelo geométrico detalhado In (2001) / Chun-Oh (cinta + molas + aletas)",
            "chun_oh_in": "Modelo mecanístico completo Chun & Oh (1998) / In et al. (2002) / Santos (2012) Anexo A com área projetada e Re_L dinâmico",
        },
        default="direct",
        example="loss_model: chun_oh_in",
    ),
    "k_loss": FieldSpec(
        name="k_loss",
        kind="float",
        summary="Coeficiente adimensional de perda de carga da grade (usado em `loss_model: direct`).",
        min_val=0.0,
        typical_range="0.4 a 1.3",
        default=0.8,
        example="k_loss: 1.05",
    ),
    "blockage_ratio": FieldSpec(
        name="blockage_ratio",
        kind="float",
        summary="Fração de bloqueio frontal ε = A_grade / A_canal (usada em Rehme e HTC YHL).",
        min_val=0.0,
        max_val=0.9,
        exclusive_max=True,
        typical_range="0.14 a 0.30",
        default=0.22,
        example="blockage_ratio: 0.25",
    ),
    "eps_strap": FieldSpec(
        name="eps_strap",
        kind="float",
        summary="Bloqueio parcial devido às cintas da grade (para `detailed_geometric`).",
        min_val=0.0,
        max_val=0.6,
        default=0.14,
        example="eps_strap: 0.14",
    ),
    "eps_spring": FieldSpec(
        name="eps_spring",
        kind="float",
        summary="Bloqueio parcial devido às molas e dimples (para `detailed_geometric`).",
        min_val=0.0,
        max_val=0.3,
        default=0.05,
        example="eps_spring: 0.05",
    ),
    "eps_vane": FieldSpec(
        name="eps_vane",
        kind="float",
        summary="Bloqueio projetado das aletas misturadoras (para `detailed_geometric`, `chun_oh_in` e YHL).",
        min_val=0.0,
        max_val=0.6,
        default=0.06,
        example="eps_vane: 0.06",
    ),
    "cd_strap": FieldSpec(
        name="cd_strap",
        kind="float",
        summary="Coeficiente de arrasto de forma das cintas da grade.",
        min_val=0.0,
        default=2.75,
        example="cd_strap: 2.75",
    ),
    "cd_spring": FieldSpec(
        name="cd_spring",
        kind="float",
        summary="Coeficiente de arrasto das molas e dimples da grade.",
        min_val=0.0,
        default=1.40,
        example="cd_spring: 1.40",
    ),
    "cd_vane": FieldSpec(
        name="cd_vane",
        kind="float",
        summary="Coeficiente de arrasto das aletas misturadoras.",
        min_val=0.0,
        default=1.00,
        example="cd_vane: 1.00",
    ),
    "f_strap": FieldSpec(
        name="f_strap",
        kind="float",
        summary="Fator de atrito de parede sobre a superfície das cintas.",
        min_val=0.0,
        default=0.02,
        example="f_strap: 0.02",
    ),
    "template": FieldSpec(
        name="template",
        kind="str",
        summary="Nome de um template em `spacer_grids.yaml` (ex.: `karoutas_1995_as`, `santos_2012_cdtn_asc`, `westinghouse_17x17_mv`).",
        example="template: karoutas_1995_as",
    ),
    "strap_thickness": FieldSpec(
        name="strap_thickness",
        kind="float",
        summary="Espessura real da tira metálica da grade `t_s` (calcula projeção exata em `chun_oh_in`).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        typical_range="0.30 a 0.60 mm",
        example="strap_thickness: 0.48 mm",
    ),
    "strap_shape": FieldSpec(
        name="strap_shape",
        kind="enum",
        summary="Formato da borda da tira (Tabela A.1 de Santos, 2012).",
        choices={"straight": "Tira reta (C_d = 0.90)", "rounded": "Tira arredondada (C_d = 0.45)"},
        default="straight",
        example="strap_shape: straight",
    ),
    "spring_shape": FieldSpec(
        name="spring_shape",
        kind="enum",
        summary="Orientação das molas (Tabela A.1 de Santos, 2012).",
        choices={"horizontal": "Mola horizontal (C_d = 0.45)", "vertical": "Mola vertical (C_d = 1.20)"},
        default="horizontal",
        example="spring_shape: vertical",
    ),
    "dimple_shape": FieldSpec(
        name="dimple_shape",
        kind="enum",
        summary="Formato dos apoios/dimples (Tabela A.1 de Santos, 2012).",
        choices={"horizontal": "Apoio horizontal (C_d = 0.45)", "oval": "Apoio oval (C_d = 0.76)"},
        default="horizontal",
        example="dimple_shape: oval",
    ),
    "eps_dimple": FieldSpec(
        name="eps_dimple",
        kind="float",
        summary="Fração de área projetada dos apoios/dimples (Anexo A).",
        min_val=0.0,
        max_val=0.25,
        default=0.0,
        example="eps_dimple: 0.045",
    ),
    "eps_weld_up": FieldSpec(
        name="eps_weld_up",
        kind="float",
        summary="Fração de área projetada das soldas a montante (Anexo A).",
        min_val=0.0,
        max_val=0.15,
        default=0.0,
        example="eps_weld_up: 0.020",
    ),
    "eps_weld_down": FieldSpec(
        name="eps_weld_down",
        kind="float",
        summary="Fração de área projetada das soldas a jusante (Anexo A).",
        min_val=0.0,
        max_val=0.15,
        default=0.0,
        example="eps_weld_down: 0.020",
    ),
    "wetted_area_ratio": FieldSpec(
        name="wetted_area_ratio",
        kind="float",
        summary="Razão explícita área molhada da grade / área livre `A_f / A_0` (Anexo A; opcional).",
        min_val=0.0,
        example="wetted_area_ratio: 21.73",
    ),
    "vane_blade_area": FieldSpec(
        name="vane_blade_area",
        kind="float",
        summary="Área superficial de uma pá de aleta misturadora [m²] (projeta via `sin(vane_angle_deg)`).",
        min_val=0.0,
        example="vane_blade_area: 32.4e-6",
    ),
    "vanes_per_subchannel": FieldSpec(
        name="vanes_per_subchannel",
        kind="float",
        summary="Número médio de aletas misturadoras por subcanal interno.",
        min_val=0.0,
        default=0.0,
        example="vanes_per_subchannel: 2.0",
    ),
    "vane_drag_type": FieldSpec(
        name="vane_drag_type",
        kind="enum",
        summary="Coeficiente de arrasto das aletas misturadoras (Tabela A.1).",
        choices={
            "as_chun_oh_1998": "Split-vane Chun & Oh (1998) / Santos (2012) (C_dm = 1.17)",
            "as_in_2002_22deg": "Split-vane 22° In et al. (2002) (C_dm = 0.72)",
            "none": "Sem arrasto de aletas (C_dm = 0.0)",
        },
        default="as_chun_oh_1998",
        example="vane_drag_type: as_chun_oh_1998",
    ),
    "cd_vane_override": FieldSpec(
        name="cd_vane_override",
        kind="float",
        summary="Sobreposição explícita de `C_dm` para aletas misturadoras em `chun_oh_in`.",
        min_val=0.0,
        example="cd_vane_override: 1.17",
    ),
    "chun_oh_form_mode": FieldSpec(
        name="chun_oh_form_mode",
        kind="enum",
        summary="Formulação do termo de forma da grade estrutural no Anexo A.",
        choices={
            "component_sum": "Soma explícita por componente via Tabela A.1 (Eq. A.2)",
            "in_reynolds": "Correlação dependente de Re de In et al. (2002) (Eq. A.3)",
        },
        default="component_sum",
        example="chun_oh_form_mode: component_sum",
    ),
    "mixing_decay_model": FieldSpec(
        name="mixing_decay_model",
        kind="enum",
        summary="Lei de decaimento axial da mistura turbulenta pós-grade `Delta_beta(z)`.",
        choices={
            "exponential": "Decaimento exponencial clássico com escala `decay_length_mix_dh`",
            "yang_chung_1996": "Correlação de Yang & Chung (1996b) / Santos (2012) Eq. (2.22)",
        },
        default="exponential",
        example="mixing_decay_model: yang_chung_1996",
    ),
    "vane_decay_near_weight": FieldSpec(
        name="vane_decay_near_weight",
        kind="float",
        summary="Peso em [0, 1] da escala rápida de campo próximo no decaimento do escoamento secundário.",
        min_val=0.0,
        max_val=1.0,
        default=0.0,
        example="vane_decay_near_weight: 0.558",
    ),
    "decay_length_vane_near_dh": FieldSpec(
        name="decay_length_vane_near_dh",
        kind="float",
        summary="Comprimento de decaimento rápido de campo próximo em múltiplos de D_h.",
        min_val=0.0,
        exclusive_min=True,
        default=2.0,
        example="decay_length_vane_near_dh: 1.16",
    ),
    "grids_db": FieldSpec(
        name="grids_db",
        kind="path",
        summary="Arquivo YAML opcional de extensão/override do banco de grades espaçadoras.",
        example="grids_db: custom_grids.yaml",
    ),
    "channel_type_factors": FieldSpec(
        name="channel_type_factors",
        kind="coord_map",
        summary="Multiplicadores opcionais da perda/bloqueio por tipo de subcanal (`interior`, `edge`, `corner`).",
        structure_hint="Mapeamento `{interior: 1.0, edge: 0.9, corner: 0.8}` com valores >= 0.",
        example="channel_type_factors: {interior: 1.0, edge: 0.9, corner: 0.8}",
    ),
    "per_channel_values": FieldSpec(
        name="per_channel_values",
        kind="list",
        summary="Lista explícita com um valor de k_loss/bloqueio por subcanal (tamanho n_ch).",
        structure_hint="Lista de números >= 0 com exatamente n_ch elementos.",
        example="per_channel_values: [0.8, 0.8, 1.0, 1.0]",
    ),
    "vane_pattern": FieldSpec(
        name="vane_pattern",
        kind="enum",
        summary="Padrão espacial de orientação das aletas misturadoras (split-vane) nos gaps.",
        choices={
            "none": "Sem deflexão direcionada por aletas (apenas mistura isotrópica)",
            "checkerboard_swirl": "Padrão xadrez Westinghouse/PSBT com vórtices balanceados",
            "uniform_x": "Deflexão lateral uniforme na direção X",
            "uniform_y": "Deflexão lateral uniforme na direção Y",
            "custom": "Vetor explícito por gap informado em `vane_pattern_custom`",
        },
        default="none",
        example="vane_pattern: checkerboard_swirl",
    ),
    "vane_pattern_custom": FieldSpec(
        name="vane_pattern_custom",
        kind="list",
        summary="Vetor de orientação das aletas por gap (obrigatório quando `vane_pattern: custom`).",
        structure_hint="Lista de números em [-1, 1] com tamanho n_gap.",
        example="vane_pattern_custom: [1.0, -1.0, 1.0, -1.0]",
    ),
    "vane_angle_deg": FieldSpec(
        name="vane_angle_deg",
        kind="float",
        summary="Ângulo de dobra das aletas misturadoras em relação ao eixo axial.",
        quantity="angle_deg",
        unit_si="°",
        min_val=0.0,
        max_val=60.0,
        typical_range="20° a 35° para grades MV",
        default=0.0,
        example="vane_angle_deg: 28.0",
    ),
    "delta_beta_mv": FieldSpec(
        name="delta_beta_mv",
        kind="float",
        summary="Incremento Δβ₀ na mistura turbulenta na saída da grade.",
        min_val=0.0,
        typical_range="0.004 (NMV) a 0.025 (MV/IFM)",
        default=0.0,
        example="delta_beta_mv: 0.020",
    ),
    "decay_length_mix_dh": FieldSpec(
        name="decay_length_mix_dh",
        kind="float",
        summary="Comprimento característico de decaimento axial da mistura turbulenta (em múltiplos de D_h).",
        min_val=0.0,
        exclusive_min=True,
        typical_range="8 a 20 D_h",
        default=12.0,
        example="decay_length_mix_dh: 12.0",
    ),
    "vane_force_strength": FieldSpec(
        name="vane_force_strength",
        kind="float",
        summary="Override explícito da intensidade C_vane,0 = v_vane/u_ax (0 = calcula automaticamente pelo ângulo).",
        min_val=0.0,
        default=0.0,
        example="vane_force_strength: 0.0",
    ),
    "decay_length_vane_dh": FieldSpec(
        name="decay_length_vane_dh",
        kind="float",
        summary="Comprimento característico de decaimento axial do vórtice das aletas (em múltiplos de D_h).",
        min_val=0.0,
        exclusive_min=True,
        typical_range="6 a 12 D_h",
        default=8.0,
        example="decay_length_vane_dh: 8.0",
    ),
    "tdc": FieldSpec(
        name="tdc",
        kind="float",
        summary="Coeficiente de difusão térmica (TDC) para o fator de espaçador F_s de Tong no CHF W-3.",
        min_val=0.0,
        typical_range="0.019 (NMV) a 0.052 (IFM)",
        default=0.0,
        example="tdc: 0.038",
    ),
    "f_chf_override": FieldSpec(
        name="f_chf_override",
        kind="float",
        summary="Multiplicador explícito de CHF a jusante da grade (0 = usa correlação padrão).",
        min_val=0.0,
        default=0.0,
        example="f_chf_override: 0.0",
    ),
}

SPACER_GRIDS_FIELDS: dict[str, FieldSpec] = {
    "preset": FieldSpec(
        name="preset",
        kind="enum",
        summary="Catálogo pré-definido de banco de grades espaçadoras (ignorado se `items` for preenchido).",
        choices={
            "none": "Sem grades espaçadoras (feixe liso)",
            "legacy_mid": "Grade central única com perda constante `k_grid_mid`",
            "uniform_mv": "Grades misturadoras (MV) uniformemente espaçadas ao longo da altura",
            "westinghouse_17x17": "Westinghouse 17×17 (2 NMV + 6 MV + 3 IFM = 11 grades)",
            "westinghouse_17x17_no_ifm": "Westinghouse 17×17 sem IFM (2 NMV + 6 MV = 8 grades)",
            "kwu_16x16": "Siemens/KWU 16×16-20 Angra 2 (2 NMV + 7 MV = 9 grades)",
            "psbt_b5": "OECD/NEA PSBT B5 (17 grades reais: 7 MV, 2 NMV, 8 simples)",
            "santos_2012_cdtn_5x5": "Feixe experimental 5×5 CDTN com grade protótipo ASC (Santos, 2012)",
        },
        default="none",
        example="preset: uniform_mv",
    ),
    "k_grid_mid": FieldSpec(
        name="k_grid_mid",
        kind="float",
        summary="Coeficiente de perda K aplicado no plano médio quando `preset: legacy_mid`.",
        min_val=0.0,
        typical_range="0.5 a 1.2",
        default=0.8,
        example="k_grid_mid: 0.8",
    ),
    "n_grids": FieldSpec(
        name="n_grids",
        kind="int",
        summary="Número de grades quando `preset: uniform_mv`.",
        min_val=1,
        max_val=50,
        default=5,
        example="n_grids: 5",
    ),
    "k_loss": FieldSpec(
        name="k_loss",
        kind="float",
        summary="Coeficiente K por grade quando `preset: uniform_mv` e `loss_model: direct`.",
        min_val=0.0,
        default=0.9,
        example="k_loss: 0.9",
    ),
    "loss_model": FieldSpec(
        name="loss_model",
        kind="enum",
        summary="Modelo de perda de carga aplicado ao catálogo `preset`.",
        choices=SPACER_GRID_ITEM_FIELDS["loss_model"].choices,
        default="direct",
        example="loss_model: direct",
    ),
    "vane_pattern": FieldSpec(
        name="vane_pattern",
        kind="enum",
        summary="Padrão de aletas misturadoras aplicado às grades MV/IFM do catálogo `preset`.",
        choices=SPACER_GRID_ITEM_FIELDS["vane_pattern"].choices,
        default="checkerboard_swirl",
        example="vane_pattern: checkerboard_swirl",
    ),
    "decay_superposition": FieldSpec(
        name="decay_superposition",
        kind="enum",
        summary="Regra de superposição axial do decaimento a jusante de múltiplas grades.",
        choices={
            "max": "Envelope máximo entre todas as grades a montante (padrão)",
            "nearest": "Considera apenas a grade imediatamente a montante",
            "sum": "Soma linear dos incrementos de todas as grades a montante",
        },
        default="max",
        example="decay_superposition: max",
    ),
    "grids_db": FieldSpec(
        name="grids_db",
        kind="path",
        summary="Caminho opcional de banco YAML customizado de grades espaçadoras (mesclado sobre `spacer_grids.yaml`).",
        example="grids_db: my_grids.yaml",
    ),
    "items": FieldSpec(
        name="items",
        kind="list",
        summary="Lista explícita de grades espaçadoras customizadas (substitui `preset` quando informada).",
        structure_hint="Lista de objetos de grade espaçadora (cada item deve informar `z_center` ou `z_bottom`).",
        children=SPACER_GRID_ITEM_FIELDS,
        example=(
            "items:\n"
            "  - z_center: 0.90 m\n"
            "    grid_type: mv\n"
            "    k_loss: 1.0\n"
            "    vane_pattern: checkerboard_swirl\n"
            "    vane_angle_deg: 28.0"
        ),
    ),
}

BUNDLE_GEOMETRY_FIELDS: dict[str, FieldSpec] = {
    "type": FieldSpec(
        name="type",
        kind="enum",
        summary="Tipo de modelo geométrico da simulação.",
        choices={
            "bundle": "Feixe quadrado ou elemento combustível PWR completo (N × N pinos)",
            "core": "Núcleo PWR completo ou mini-núcleo multi-escala (Onda 3: Lumped, Zooming, Pin-by-Pin)",
            "psbt": "Benchmark oficial OECD/NEA PSBT Fase I (subcanais S1–S4 ou feixe 5×5 B5)",
        },
        required_hint="always",
        example="type: bundle",
    ),
    "preset": FieldSpec(
        name="preset",
        kind="enum",
        summary=(
            "Arquivo YAML de elemento combustível em `examples/` "
            "(ou caminho `.yaml` do usuário) que preenche n_rods, pitch, diâmetros, altura e tubos guias."
        ),
        choices={
            "none": "Geometria manual (informe n_rods, pitch, rod_diameter, height e n_z)",
            "pwr_3x3": "Feixe PWR 3×3 didático [examples/bundles/pwr_3x3.yaml]",
            "westinghouse_17x17": "Westinghouse 17×17 (264 varetas + 25 tubos guias) [examples/bundles/westinghouse_17x17.yaml]",
            "kwu_16x16": "Siemens/KWU 16×16-20 Angra 2 (236 varetas + 20 tubos guias) [examples/bundles/kwu_16x16_angra2.yaml]",
            "westinghouse_16x16": "Westinghouse 16×16-21 16STD Angra 1 original (235 varetas D=9,50 mm + 21 tubos guias) [examples/bundles/westinghouse_16x16_angra1_16std.yaml]",
            "westinghouse_16x16_ngf": "Westinghouse/INB 16×16-21 16NGF Angra 1 avançado (235 varetas D=9,144 mm ZIRLO + 21 tubos + IFMs) [examples/bundles/westinghouse_16x16_angra1_16ngf.yaml]",
        },
        default="none",
        example="preset: westinghouse_17x17   # ou ./meu_elemento.yaml",
    ),
    "n_rods": FieldSpec(
        name="n_rods",
        kind="int",
        summary="Número de posições de pinos por lado na grade quadrada N × N (gera (N+1)² subcanais).",
        min_val=1,
        max_val=30,
        typical_range="2 a 17 (ex.: 3 para didático 3×3, 17 para Westinghouse 17×17)",
        example="n_rods: 3",
    ),
    "pitch": FieldSpec(
        name="pitch",
        kind="float",
        summary="Passo (distância centro-a-centro) entre varetas adjacentes.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        typical_range="12.3 a 14.3 mm (0.0123 a 0.0143 m)",
        example="pitch: 12.6 mm   # ou 0.0126 (SI em m)",
    ),
    "rod_diameter": FieldSpec(
        name="rod_diameter",
        kind="float",
        summary="Diâmetro externo das varetas combustíveis (deve ser estritamente menor que `pitch`).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        typical_range="9.14 a 10.75 mm (0.00914 a 0.01075 m)",
        example="rod_diameter: 9.5 mm   # ou 0.0095 (SI em m)",
    ),
    "height": FieldSpec(
        name="height",
        kind="float",
        summary="Altura axial ativa aquecida do feixe/elemento.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        typical_range="1.5 a 4.2 m (PWR típico: 3.66 m)",
        example="height: 3.66 m   # ou 3.66",
    ),
    "n_z": FieldSpec(
        name="n_z",
        kind="int",
        summary="Número alvo de volumes de controle axiais ao longo da altura ativa.",
        min_val=1,
        max_val=500,
        typical_range="12 a 48 volumes",
        default=24,
        example="n_z: 24",
    ),
    "boundary_condition": FieldSpec(
        name="boundary_condition",
        kind="enum",
        summary="Condição de contorno nas fronteiras laterais externas do feixe.",
        choices={
            "wall": "Duto/parede externa sólida com atrito de parede (seção de testes encaixotada)",
            "symmetry": "Rede infinita / plano de simetria reflexivo sem atrito de parede (PWR open-lattice)",
        },
        default="wall",
        example="boundary_condition: symmetry",
    ),
    "wall_distance": FieldSpec(
        name="wall_distance",
        kind="float",
        summary="Distância do centro da vareta periférica até a parede externa (padrão: pitch / 2).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        typical_range="pitch / 2 (ex.: 6.3 mm)",
        example="wall_distance: 6.3 mm",
    ),
    "include_wall_friction": FieldSpec(
        name="include_wall_friction",
        kind="bool",
        summary="Inclui o perímetro molhado da parede externa no cálculo de D_h (incompatível com `symmetry`).",
        default=None,
        example="include_wall_friction: true",
    ),
    "guide_tube_arrangement": FieldSpec(
        name="guide_tube_arrangement",
        kind="enum",
        summary="Arranjo padrão de posições dos tubos guias / tubo de instrumentação não aquecidos.",
        choices={
            "none": "Sem tubos guias (todas as posições são varetas combustíveis)",
            "westinghouse_17x17": "25 tubos guias/inst. oficiais Westinghouse 17×17 (requer n_rods=17)",
            "kwu_16x16": "20 tubos guias oficiais Siemens/KWU 16×16-20 (requer n_rods=16)",
            "westinghouse_16x16": "21 tubos guias/inst. oficiais Westinghouse 16×16-21 (requer n_rods=16)",
            "center": "Tubo(s) guia(s) na(s) posição(ões) central(is) da grade",
            "custom": "Posições explícitas informadas em `guide_tube_positions`",
        },
        default="none",
        example="guide_tube_arrangement: westinghouse_17x17",
    ),
    "guide_tube_positions": FieldSpec(
        name="guide_tube_positions",
        kind="coord_list",
        summary="Lista de coordenadas 0-indexadas `[ry, rx]` dos tubos guias (usada quando `custom`).",
        structure_hint="Lista de pares inteiros `[ry, rx]` ou strings `'ry,rx'` dentro de `0 .. n_rods-1`.",
        example="guide_tube_positions: [[2, 2], [4, 4]]",
    ),
    "guide_tube_diameter": FieldSpec(
        name="guide_tube_diameter",
        kind="float",
        summary="Diâmetro externo dos tubos guias (se omitido, usa `rod_diameter`).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        typical_range="12.0 a 13.7 mm (menor que `pitch`)",
        example="guide_tube_diameter: 12.24 mm",
    ),
}

BYPASS_FIELDS: dict[str, FieldSpec] = {
    "enabled": FieldSpec(
        name="enabled",
        kind="bool",
        summary="Habilita o canal paralelo de bypass do núcleo (folga baffle-barrel / vazamentos).",
        default=True,
        example="enabled: true",
    ),
    "area": FieldSpec(
        name="area",
        kind="float",
        summary="Área explícita do canal de bypass (se omitida, usa `area_fraction` da área ativa).",
        quantity="area",
        unit_si="m²",
        min_val=0.0,
        exclusive_min=True,
        example="area: 0.25 m^2",
    ),
    "area_fraction": FieldSpec(
        name="area_fraction",
        kind="float",
        summary="Fração da área ativa de escoamento atribuída ao bypass quando `area` não é informada.",
        min_val=0.0,
        max_val=1.0,
        exclusive_min=True,
        exclusive_max=True,
        typical_range="0.04 a 0.10",
        default=0.06,
        example="area_fraction: 0.06",
    ),
    "dh": FieldSpec(
        name="dh",
        kind="float",
        summary="Diâmetro hidráulico equivalente do canal de bypass.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        typical_range="15 a 30 mm (0.020 m)",
        default=0.020,
        example="dh: 20 mm   # ou 0.020",
    ),
    "flow_fraction": FieldSpec(
        name="flow_fraction",
        kind="float",
        summary="Fração alvo da vazão total do núcleo desviada pelo bypass (calibra perda de entrada).",
        min_val=0.0,
        max_val=0.5,
        exclusive_max=True,
        typical_range="0.03 a 0.08 (PWR típico: 5% = 0.05)",
        default=0.05,
        example="flow_fraction: 0.05",
    ),
    "gamma_heating_fraction": FieldSpec(
        name="gamma_heating_fraction",
        kind="float",
        summary="Fração da potência térmica total depositada diretamente no canal de bypass (aquecimento gama).",
        min_val=0.0,
        max_val=0.2,
        exclusive_max=True,
        typical_range="0.0 a 0.02",
        default=0.0,
        example="gamma_heating_fraction: 0.0",
    ),
}

SPIDER_FIELDS: dict[str, FieldSpec] = {
    "k_seated": FieldSpec(
        name="k_seated",
        kind="float",
        summary="Coeficiente de perda adicional K da aranha RCCA quando totalmente inserida (ARI = 1.0).",
        min_val=0.0,
        typical_range="1.5 a 3.5",
        default=2.0,
        example="k_seated: 2.5",
    ),
    "blockage_seated": FieldSpec(
        name="blockage_seated",
        kind="float",
        summary="Fração de bloqueio geométrico da aranha no bocal superior quando assentada (ARI = 1.0).",
        min_val=0.0,
        max_val=1.0,
        exclusive_max=True,
        typical_range="0.15 a 0.35",
        default=0.25,
        example="blockage_seated: 0.25",
    ),
    "decay_fraction": FieldSpec(
        name="decay_fraction",
        kind="float",
        summary="Constante exponencial λ_spider de decaimento da obstrução ao retirar a aranha.",
        min_val=0.0,
        exclusive_min=True,
        typical_range="0.10 a 0.30",
        default=0.20,
        example="decay_fraction: 0.20",
    ),
    "spatial_mode": FieldSpec(
        name="spatial_mode",
        kind="enum",
        summary="Distribuição espacial da obstrução da aranha sobre os subcanais do elemento.",
        choices={
            "guide_tube_channels": "Concentra a perda nos subcanais adjacentes aos tubos guias (padrão)",
            "uniform": "Distribui uniformemente sobre todos os subcanais do elemento",
        },
        default="guide_tube_channels",
        example="spatial_mode: guide_tube_channels",
    ),
    "default_insertion": FieldSpec(
        name="default_insertion",
        kind="float",
        summary="Inserção fracionária padrão da aranha em elementos não listados em `insertions` (0=ARO, 1=ARI).",
        min_val=0.0,
        max_val=1.0,
        default=0.0,
        example="default_insertion: 0.0",
    ),
    "insertions": FieldSpec(
        name="insertions",
        kind="coord_map",
        summary="Mapa de inserção fracionária da aranha por elemento combustível `(ay, ax) -> [0, 1]`.",
        structure_hint="Mapeamento YAML `'ay,ax': insercao` com `insercao` entre 0.0 (ARO) e 1.0 (ARI).",
        example='insertions:\n  "7,7": 1.0\n  "9,9": 0.5',
    ),
}

LOWER_NOZZLE_FIELDS: dict[str, FieldSpec] = {
    "k_base": FieldSpec(
        name="k_base",
        kind="float",
        summary="Coeficiente base de perda de carga localizada K do bocal inferior (z = 0).",
        min_val=0.0,
        typical_range="1.0 a 2.5",
        default=0.0,
        example="k_base: 1.8",
    ),
    "blockage_ratio": FieldSpec(
        name="blockage_ratio",
        kind="float",
        summary="Bloqueio fracionário uniforme na entrada de todos os elementos ativos [0, 1].",
        min_val=0.0,
        max_val=1.0,
        default=0.0,
        example="blockage_ratio: 0.0",
    ),
    "assembly_k_loss": FieldSpec(
        name="assembly_k_loss",
        kind="coord_map",
        summary="Perdas extras (orificing) na entrada por elemento combustível `'ay,ax': K`.",
        structure_hint="Mapeamento YAML `'ay,ax': K` com `K >= 0`.",
        example='assembly_k_loss:\n  "7,8": 0.5',
    ),
    "assembly_blockage": FieldSpec(
        name="assembly_blockage",
        kind="coord_map",
        summary="Bloqueios parciais ou totais (ε = 1.0) na entrada por elemento `'ay,ax': eps`.",
        structure_hint="Mapeamento YAML `'ay,ax': eps` com `eps` em [0.0, 1.0] (1.0 = bloqueio total).",
        example='assembly_blockage:\n  "7,8": 0.40',
    ),
    "subchannel_k_loss": FieldSpec(
        name="subchannel_k_loss",
        kind="coord_map",
        summary="Perdas extras na entrada em subcanais específicos `'ay,ax,iy,ix': K`.",
        structure_hint="Mapeamento YAML `'ay,ax,iy,ix': K` com `K >= 0`.",
        example='subchannel_k_loss:\n  "7,8,5,5": 2.0',
    ),
    "subchannel_blockage": FieldSpec(
        name="subchannel_blockage",
        kind="coord_map",
        summary="Bloqueios parciais ou totais na entrada em subcanais específicos `'ay,ax,iy,ix': eps`.",
        structure_hint="Mapeamento YAML `'ay,ax,iy,ix': eps` com `eps` em [0.0, 1.0].",
        example='subchannel_blockage:\n  "7,8,5,5": 0.50',
    ),
    "bypass_k_loss": FieldSpec(
        name="bypass_k_loss",
        kind="float",
        summary="Override manual da perda de entrada do canal de bypass (se omitido, é auto-calibrada).",
        min_val=0.0,
        default=None,
        example="bypass_k_loss: 25.0",
    ),
}

UPPER_NOZZLE_FIELDS: dict[str, FieldSpec] = {
    "k_base": FieldSpec(
        name="k_base",
        kind="float",
        summary="Coeficiente base de perda de carga localizada K do bocal superior (z = H).",
        min_val=0.0,
        typical_range="0.8 a 2.0",
        default=0.0,
        example="k_base: 1.4",
    ),
    "blockage_ratio": FieldSpec(
        name="blockage_ratio",
        kind="float",
        summary="Bloqueio fracionário uniforme na saída de todos os elementos ativos [0, 1].",
        min_val=0.0,
        max_val=1.0,
        default=0.0,
        example="blockage_ratio: 0.0",
    ),
    "assembly_k_loss": FieldSpec(
        name="assembly_k_loss",
        kind="coord_map",
        summary="Perdas extras na saída por elemento combustível `'ay,ax': K`.",
        structure_hint="Mapeamento YAML `'ay,ax': K` com `K >= 0`.",
        example='assembly_k_loss:\n  "7,8": 0.4',
    ),
    "assembly_blockage": FieldSpec(
        name="assembly_blockage",
        kind="coord_map",
        summary="Bloqueios parciais ou totais (ε = 1.0) na saída por elemento `'ay,ax': eps`.",
        structure_hint="Mapeamento YAML `'ay,ax': eps` com `eps` em [0.0, 1.0].",
        example='assembly_blockage:\n  "7,8": 0.30',
    ),
    "subchannel_k_loss": FieldSpec(
        name="subchannel_k_loss",
        kind="coord_map",
        summary="Perdas extras na saída em subcanais específicos `'ay,ax,iy,ix': K`.",
        structure_hint="Mapeamento YAML `'ay,ax,iy,ix': K` com `K >= 0`.",
        example='subchannel_k_loss:\n  "7,8,5,5": 1.5',
    ),
    "subchannel_blockage": FieldSpec(
        name="subchannel_blockage",
        kind="coord_map",
        summary="Bloqueios parciais ou totais na saída em subcanais específicos `'ay,ax,iy,ix': eps`.",
        structure_hint="Mapeamento YAML `'ay,ax,iy,ix': eps` com `eps` em [0.0, 1.0].",
        example='subchannel_blockage:\n  "7,8,5,5": 1.0',
    ),
    "bypass_k_loss": FieldSpec(
        name="bypass_k_loss",
        kind="float",
        summary="Perda localizada K na saída do canal de bypass.",
        min_val=0.0,
        default=0.0,
        example="bypass_k_loss: 0.0",
    ),
    "spider": FieldSpec(
        name="spider",
        kind="section",
        summary="Efeito hidráulico da posição da aranha de barras de controle (RCCA) no bocal superior.",
        children=SPIDER_FIELDS,
        example='spider:\n  k_seated: 2.5\n  blockage_seated: 0.25\n  insertions:\n    "7,7": 1.0',
    ),
}

NOZZLES_FIELDS: dict[str, FieldSpec] = {
    "lower": FieldSpec(
        name="lower",
        kind="section",
        summary="Especificação do bocal inferior (z = 0), orificing e bloqueios de entrada.",
        children=LOWER_NOZZLE_FIELDS,
        example='lower:\n  k_base: 1.8\n  subchannel_blockage:\n    "7,8,5,5": 0.5',
    ),
    "upper": FieldSpec(
        name="upper",
        kind="section",
        summary="Especificação do bocal superior (z = H), bloqueios de saída e aranha RCCA.",
        children=UPPER_NOZZLE_FIELDS,
        example='upper:\n  k_base: 1.4\n  spider:\n    insertions:\n      "7,7": 1.0',
    ),
}

# Subconjunto de `assembly` aninhado dentro de `geometry` no modo `core` (sem `type`)
CORE_ASSEMBLY_FIELDS: dict[str, FieldSpec] = {
    k: v for k, v in BUNDLE_GEOMETRY_FIELDS.items() if k != "type"
}

LOCAL_BLOCKAGE_ITEM_FIELDS: dict[str, FieldSpec] = {
    "z_center": FieldSpec(
        name="z_center",
        kind="float",
        summary="Elevação axial central do bloqueio localizado dentro do elemento.",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        required_hint="always",
        example="z_center: 1.85 m",
    ),
    "length": FieldSpec(
        name="length",
        kind="float",
        summary="Extensão axial do trecho bloqueado (detrito, ballooning, deformação).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        default=0.040,
        example="length: 60 mm",
    ),
    "blockage_ratio": FieldSpec(
        name="blockage_ratio",
        kind="float",
        summary="Fração de área de escoamento obstruída ε = A_bloq / A_0 (0 < ε < 0.95).",
        min_val=0.0,
        exclusive_min=True,
        max_val=0.95,
        exclusive_max=True,
        default=0.30,
        example="blockage_ratio: 0.45",
    ),
    "k_loss_override": FieldSpec(
        name="k_loss_override",
        kind="float",
        summary="Override opcional do coeficiente K localizado (se omitido, usa Idelchik/Borda-Carnot).",
        min_val=0.0,
        example="k_loss_override: 2.5",
    ),
    "subchannels": FieldSpec(
        name="subchannels",
        kind="coord_list",
        summary="Lista opcional de subcanais locais `[iy, ix]` bloqueados (vazio = elemento inteiro).",
        structure_hint="Lista de pares `[iy, ix]` ou strings `'iy,ix'` em `0 .. n_rods`.",
        example="subchannels: [[8, 7], [8, 8], [9, 7], [9, 8]]",
    ),
    "description": FieldSpec(
        name="description",
        kind="string",
        summary="Descrição curta da anomalia ou bloqueio axial.",
        default="",
        example='description: "Ballooning/detrito no meio do núcleo"',
    ),
}

CORE_ASSEMBLY_TYPE_FIELDS: dict[str, FieldSpec] = {
    "description": FieldSpec(
        name="description",
        kind="string",
        summary="Descrição didática deste tipo de elemento combustível (LTA, anômalo, etc.).",
        default="",
        example='description: "Elemento LTA com varetas 9.14 mm e filtro anti-detritos"',
    ),
    **CORE_ASSEMBLY_FIELDS,
    "spacer_grids": FieldSpec(
        name="spacer_grids",
        kind="section",
        summary=(
            "Grades espaçadoras específicas deste tipo de elemento (mesmo formato da seção "
            "`spacer_grids`; se omitido, herda as grades padrão do núcleo; use `preset: none` para remover)."
        ),
        children=SPACER_GRIDS_FIELDS,
        example="spacer_grids:\n  preset: westinghouse_17x17\n  loss_model: rehme",
    ),
    "local_blockages": FieldSpec(
        name="local_blockages",
        kind="list",
        summary="Lista de bloqueios axiais localizados neste tipo de elemento (detrito, ballooning, deformação).",
        children=LOCAL_BLOCKAGE_ITEM_FIELDS,
        structure_hint="Lista de dicionários com `z_center`, `length`, `blockage_ratio` e opcional `subchannels`.",
        example="local_blockages:\n  - z_center: 1.85 m\n    length: 60 mm\n    blockage_ratio: 0.45\n    subchannels: [[8, 7], [8, 8]]",
    ),
    "lower_nozzle_k": FieldSpec(
        name="lower_nozzle_k",
        kind="float",
        summary="Perda de carga base K no bocal inferior específica deste tipo (sobrescreve `nozzles.lower.k_base`).",
        min_val=0.0,
        example="lower_nozzle_k: 2.60",
    ),
    "lower_nozzle_blockage": FieldSpec(
        name="lower_nozzle_blockage",
        kind="float",
        summary="Bloqueio fracionário base no bocal inferior específico deste tipo (0 a 1).",
        min_val=0.0,
        max_val=1.0,
        example="lower_nozzle_blockage: 0.10",
    ),
    "upper_nozzle_k": FieldSpec(
        name="upper_nozzle_k",
        kind="float",
        summary="Perda de carga base K no bocal superior específica deste tipo (sobrescreve `nozzles.upper.k_base`).",
        min_val=0.0,
        example="upper_nozzle_k: 1.55",
    ),
    "upper_nozzle_blockage": FieldSpec(
        name="upper_nozzle_blockage",
        kind="float",
        summary="Bloqueio fracionário base no bocal superior específico deste tipo (0 a 1).",
        min_val=0.0,
        max_val=1.0,
        example="upper_nozzle_blockage: 0.05",
    ),
    "rod_diameter_overrides": FieldSpec(
        name="rod_diameter_overrides",
        kind="coord_map",
        summary=(
            "Dilatação/swelling ou diâmetro específico de pinos individuais `'ry,rx': diâmetro` "
            "(aceita unidades como `10.5 mm` ou metros em SI)."
        ),
        quantity="length",
        unit_si="m",
        structure_hint="Mapeamento `'ry,rx': comprimento` com `0 <= ry, rx < n_rods`.",
        example='rod_diameter_overrides:\n  "8,7": 10.4 mm',
    ),
    "rod_bowing_offsets": FieldSpec(
        name="rod_bowing_offsets",
        kind="coord_map",
        summary=(
            "Envergamento lateral (bowing) de pinos individuais `'ry,rx': [dx, dy]` "
            "(aceita unidades como `[0.65 mm, -0.30 mm]` ou metros em SI)."
        ),
        quantity="length",
        unit_si="m",
        structure_hint="Mapeamento `'ry,rx': [dx, dy]` com `0 <= ry, rx < n_rods`.",
        example='rod_bowing_offsets:\n  "8,7": [0.65 mm, 0.30 mm]',
    ),
}

CORE_GEOMETRY_FIELDS: dict[str, FieldSpec] = {
    "type": BUNDLE_GEOMETRY_FIELDS["type"],
    "preset": FieldSpec(
        name="preset",
        kind="enum",
        summary=(
            "Arquivo YAML de geometria de núcleo em `examples/` "
            "(ou `custom` para definir `core_mask` + `assembly` do zero, ou caminho `.yaml`)."
        ),
        choices={
            "beavrs_17x17": "Núcleo Westinghouse 17×17 BEAVRS/VERA (193 elem.) [examples/full_core/core_beavrs_quarter_zooming.yaml]",
            "minicore": "Mini-núcleo quadrado N × N elementos [examples/full_core/core_minicore_3x3_zooming.yaml]",
            "nuscale": "Reator SMR NuScale NPM-160 (37 elem. 17×17, H=2,0 m, circulação natural) [examples/full_core/core_nuscale_smr.yaml]",
            "heterogeneous_mixed": "Núcleo PWR 3×3 heterogêneo (padrão + LTA + elemento anômalo com bowing/swelling) [examples/full_core/core_heterogeneous_mixed.yaml]",
            "custom_reactor": "Reator SMR/PWR 21 elem. (7×7) criado do zero [examples/full_core/core_custom_reactor_7x7.yaml]",
            "custom": "Mapa 2D arbitrário informado em `core_mask` + `assembly` no próprio arquivo",
        },
        default="beavrs_17x17",
        example="preset: beavrs_17x17   # ou custom com core_mask + assembly",
    ),
    "name": FieldSpec(
        name="name",
        kind="string",
        summary="Nome descritivo do modelo de núcleo compilado.",
        default="",
        example="name: beavrs_quarter_zooming",
    ),
    "n_z": FieldSpec(
        name="n_z",
        kind="int",
        summary="Número alvo de planos/volumes axiais ao longo da altura ativa do núcleo.",
        min_val=1,
        max_val=500,
        typical_range="10 a 36 volumes",
        default=12,
        example="n_z: 12",
    ),
    "n_assemblies_side": FieldSpec(
        name="n_assemblies_side",
        kind="int",
        summary="Número de elementos combustíveis por lado no modo `preset: minicore` (ex.: 2 ou 3).",
        min_val=1,
        max_val=25,
        default=3,
        example="n_assemblies_side: 3",
    ),
    "core_mask": FieldSpec(
        name="core_mask",
        kind="matrix",
        summary="Mapa 2D dos elementos ativos do núcleo (matriz 0/1 ou lista de strings ASCII com 'X' e '.').",
        structure_hint="Matriz 2D de 0/1 ou lista de linhas ASCII ('X'/'1' = ativo, '.'/'0' = vazio).",
        example='core_mask:\n  - ".X."\n  - "XXX"\n  - ".X."',
    ),
    "assembly": FieldSpec(
        name="assembly",
        kind="section",
        summary="Especificação do elemento combustível usado para preencher cada posição ativa do núcleo.",
        children=CORE_ASSEMBLY_FIELDS,
        example="assembly:\n  preset: westinghouse_17x17\n  n_z: 12",
    ),
    "assembly_pitch": FieldSpec(
        name="assembly_pitch",
        kind="float",
        summary="Passo entre centros de elementos combustíveis adjacentes (deve ser >= n_rods * pitch).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        typical_range="215.036 mm (Westinghouse 17×17)",
        example="assembly_pitch: 215.036 mm",
    ),
    "symmetry": FieldSpec(
        name="symmetry",
        kind="enum",
        summary="Setor de simetria do núcleo simulado.",
        choices={
            "quarter": "Quarto de núcleo (1/4, quadrante superior direito com planos reflexivos)",
            "full": "Núcleo completo 360°",
        },
        default="quarter",
        example="symmetry: quarter",
    ),
    "default_fidelity": FieldSpec(
        name="default_fidelity",
        kind="enum",
        summary="Nível de discretização padrão aplicado aos elementos do núcleo.",
        choices={
            "lumped_1ch": "1 canal agrupado por elemento combustível (rápido / base para zooming)",
            "lumped_4ch": "4 quadrantes (2×2) por elemento combustível",
            "pin_by_pin": "Resolução completa pino-a-pino em todos os elementos",
        },
        default="lumped_1ch",
        example="default_fidelity: lumped_1ch",
    ),
    "zoom_assemblies": FieldSpec(
        name="zoom_assemblies",
        kind="coord_list",
        summary="Lista de elementos `[ay, ax]` promovidos para resolução `pin_by_pin` (Zooming 2-way).",
        structure_hint="Lista de pares `[ay, ax]` ou strings `'ay,ax'` presentes no mapa ativo.",
        example="zoom_assemblies: [[7, 8]]",
    ),
    "assembly_fidelities": FieldSpec(
        name="assembly_fidelities",
        kind="coord_map",
        summary="Override explícito de fidelidade por elemento `'ay,ax': lumped_1ch | lumped_4ch | pin_by_pin`.",
        structure_hint="Mapeamento YAML `'ay,ax': fidelidade`.",
        example='assembly_fidelities:\n  "7,8": pin_by_pin\n  "7,7": lumped_4ch',
    ),
    "boundary_mode": FieldSpec(
        name="boundary_mode",
        kind="enum",
        summary="Tratamento da interface lateral entre elementos adjacentes em resolução `pin_by_pin`.",
        choices={
            "shared": "Canais de borda fundidos com a folga inter-elementos (padrão CTF/SUBCHANFLOW)",
            "split": "Cada elemento mantém seus (N+1)² subcanais conectados por gaps explícitos",
        },
        default="shared",
        example="boundary_mode: shared",
    ),
    "include_baffle_wall_friction": FieldSpec(
        name="include_baffle_wall_friction",
        kind="bool",
        summary="Inclui atrito de parede do baffle externo nos subcanais periféricos do núcleo.",
        default=True,
        example="include_baffle_wall_friction: true",
    ),
    "bypass": FieldSpec(
        name="bypass",
        kind="section",
        summary="Especificação do canal paralelo de bypass do núcleo.",
        children=BYPASS_FIELDS,
        example="bypass:\n  enabled: true\n  flow_fraction: 0.05",
    ),
    "nozzles": FieldSpec(
        name="nozzles",
        kind="section",
        summary="Bocais inferior e superior, orificing, bloqueios parciais/totais e aranha RCCA.",
        children=NOZZLES_FIELDS,
        example="nozzles:\n  lower:\n    k_base: 1.8\n  upper:\n    k_base: 1.4",
    ),
    "compute_divfree_swirl": FieldSpec(
        name="compute_divfree_swirl",
        kind="bool",
        summary="Pré-calcula projeção de vórtice divergência-nula das aletas para o modo `thermal`.",
        default=False,
        example="compute_divfree_swirl: false",
    ),
    "assembly_types": FieldSpec(
        name="assembly_types",
        kind="section",
        summary=(
            "Catálogo opcional de tipos distintos de elementos combustíveis no mesmo núcleo "
            "(diâmetros, tubos guias, grades espaçadoras, bocais, swelling, bowing, bloqueios axiais e vareta 1D)."
        ),
        children=CORE_ASSEMBLY_TYPE_FIELDS,
        structure_hint="Mapeamento YAML `<nome_tipo>: { ... }` (campos omitidos herdam de `geometry.assembly`).",
        example=(
            "assembly_types:\n"
            "  lta_fino:\n"
            "    rod_diameter: 9.14 mm\n"
            "    lower_nozzle_k: 2.6\n"
            "  anomalo_bowing:\n"
            '    rod_bowing_offsets: {"4,4": [0.65 mm, 0.0 mm]}'
        ),
    ),
    "assembly_type_map": FieldSpec(
        name="assembly_type_map",
        kind="matrix",
        summary=(
            "Mapa 2D opcional com mesmo shape de `core_mask` atribuindo o nome do tipo de elemento "
            "a cada posição (use `'default'` para o elemento padrão ou `.` em posições vazias)."
        ),
        structure_hint="Lista de strings separadas por espaço (`- \"default lta default\"`) ou matriz 2D de nomes.",
        example='assembly_type_map:\n  - "default  lta_fino       default"\n  - "lta_fino anomalo_bowing lta_fino"\n  - "default  lta_fino       default"',
    ),
    "assembly_type_overrides": FieldSpec(
        name="assembly_type_overrides",
        kind="coord_map",
        summary="Atribuição pontual opcional de tipo de elemento por coordenada `'ay,ax': nome_tipo`.",
        structure_hint="Mapeamento YAML `'ay,ax': <nome_em_assembly_types>`.",
        example='assembly_type_overrides:\n  "1,1": anomalo_bowing\n  "0,1": lta_fino',
    ),
}

PSBT_GEOMETRY_FIELDS: dict[str, FieldSpec] = {
    "type": BUNDLE_GEOMETRY_FIELDS["type"],
    "benchmark": FieldSpec(
        name="benchmark",
        kind="enum",
        summary="Geometria experimental oficial OECD/NEA PSBT Fase I.",
        choices={
            "s1": "Exercício 1 — Subcanal central típico S1 (Tabela 13, 1 canal)",
            "s2": "Exercício 1 — Subcanal central com tubo guia S2 (Tabela 13, 1 canal)",
            "s3": "Exercício 1 — Subcanal lateral S3 (Tabela 13, 1 canal)",
            "s4": "Exercício 1 — Subcanal de canto S4 (Tabela 13, 1 canal)",
            "b5": "Exercício 2 — Feixe 5×5 B5 (36 subcanais, 17 grades espaçadoras reais)",
        },
        required_hint="always",
        example="benchmark: b5",
    ),
    "run_id": FieldSpec(
        name="run_id",
        kind="string",
        summary="ID de caso experimental embutido (preenche `operating` automaticamente: S1 `'1.2211'`, `'1.2223'`, `'1.2237'`; B5 `'5.1121'`).",
        structure_hint="Para S1: '1.2211', '1.2223' ou '1.2237'. Para B5: '5.1121'. Opcional para casos livres.",
        example='run_id: "5.1121"',
    ),
    "n_z": FieldSpec(
        name="n_z",
        kind="int",
        summary="Número alvo de volumes axiais na malha PSBT.",
        min_val=4,
        max_val=300,
        default=32,
        example="n_z: 36",
    ),
    "height": FieldSpec(
        name="height",
        kind="float",
        summary="Altura aquecida (padrão oficial: 1.555 m para S1–S4, 3.658 m para B5).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        example="height: 1.555 m",
    ),
    "k_mv": FieldSpec(
        name="k_mv",
        kind="float",
        summary="Perda de carga K das 7 grades MV no feixe B5 (quando `loss_model: direct`).",
        min_val=0.0,
        default=1.0,
        example="k_mv: 1.0",
    ),
    "k_nmv": FieldSpec(
        name="k_nmv",
        kind="float",
        summary="Perda de carga K das 2 grades NMV no feixe B5.",
        min_val=0.0,
        default=0.7,
        example="k_nmv: 0.7",
    ),
    "k_simple": FieldSpec(
        name="k_simple",
        kind="float",
        summary="Perda de carga K das 8 grades simples no feixe B5.",
        min_val=0.0,
        default=0.4,
        example="k_simple: 0.4",
    ),
}

OPERATING_COMMON_FIELDS: dict[str, FieldSpec] = {
    "pressure_out": FieldSpec(
        name="pressure_out",
        kind="float",
        summary="Pressão estática de referência no plano de saída (z = H).",
        quantity="pressure",
        unit_si="Pa",
        min_val=0.0,
        exclusive_min=True,
        typical_range="4.9 a 17.4 MPa (PWR nominal: 15.5 MPa = 15.5e6 Pa)",
        required_hint="always",
        example="pressure_out: 15.5 MPa   # ou 15.5e6 (SI em Pa)",
    ),
    "t_inlet": FieldSpec(
        name="t_inlet",
        kind="float",
        summary="Temperatura do refrigerante na entrada (z = 0), deve estar abaixo de T_sat(pressure_out).",
        quantity="temperature",
        unit_si="K",
        min_val=273.15,
        exclusive_min=True,
        typical_range="550 a 600 K (277 a 327 °C; PWR nominal: 292–296 °C)",
        required_hint="always",
        example="t_inlet: 296 C   # ou 569.15 (SI em K)",
    ),
    "axial_profile": FieldSpec(
        name="axial_profile",
        kind="enum",
        summary="Formato da distribuição axial de geração de potência térmica ao longo de z.",
        choices={
            "sine": "Perfil senoidal sen(π z / H) normalizado à média unitária (padrão PWR)",
            "uniform": "Perfil axial uniforme constante ao longo da altura",
        },
        default="sine",
        example="axial_profile: sine",
    ),
}

OPERATING_BUNDLE_FIELDS: dict[str, FieldSpec] = {
    **OPERATING_COMMON_FIELDS,
    "mass_flux": FieldSpec(
        name="mass_flux",
        kind="float",
        summary="Fluxo mássico nominal na entrada G = m_dot / A_tot (informe `mass_flux` OU `total_mass_flow`).",
        quantity="mass_flux",
        unit_si="kg/(m²·s)",
        min_val=0.0,
        exclusive_min=True,
        typical_range="1000 a 4500 kg/(m²·s) (PWR típico: 3200–3500)",
        example="mass_flux: 3200.0",
    ),
    "total_mass_flow": FieldSpec(
        name="total_mass_flow",
        kind="float",
        summary="Alternativa a `mass_flux`: vazão mássica total na entrada do feixe.",
        quantity="mass_flow",
        unit_si="kg/s",
        min_val=0.0,
        exclusive_min=True,
        example="total_mass_flow: 4.5 kg/s",
    ),
    "q_rod_avg": FieldSpec(
        name="q_rod_avg",
        kind="float",
        summary="Potência linear média por vareta combustível (informe `q_rod_avg` OU `total_power`).",
        quantity="linear_power",
        unit_si="W/m",
        min_val=0.0,
        typical_range="15 a 30 kW/m (15000 a 30000 W/m)",
        example="q_rod_avg: 24 kW/m   # ou 24000.0 (SI em W/m)",
    ),
    "total_power": FieldSpec(
        name="total_power",
        kind="float",
        summary="Alternativa a `q_rod_avg`: potência térmica total depositada no feixe.",
        quantity="power",
        unit_si="W",
        min_val=0.0,
        example="total_power: 790 kW   # ou 790000.0 (SI em W)",
    ),
    "radial_profile": FieldSpec(
        name="radial_profile",
        kind="enum",
        summary="Distribuição radial de fatores de potência entre as varetas do feixe.",
        choices={
            "uniform": "Todas as varetas combustíveis com fator 1.0 (opcionalmente aplicando `hot_rod_factor` no centro)",
            "cosine": "Perfil cossenoidal 2D simétrico calibrado por `radial_peaking_factor`",
            "custom": "Matriz explícita `(n_rods, n_rods)` fornecida em `radial_power_map`",
        },
        default="uniform",
        example="radial_profile: uniform",
    ),
    "hot_rod_factor": FieldSpec(
        name="hot_rod_factor",
        kind="float",
        summary="Fator multiplicador aplicado na vareta combustível central quando `radial_profile: uniform`.",
        min_val=0.0,
        typical_range="1.0 a 1.6",
        default=1.0,
        example="hot_rod_factor: 1.50",
    ),
    "radial_peaking_factor": FieldSpec(
        name="radial_peaking_factor",
        kind="float",
        summary="Fator de pico radial F_R alvo quando `radial_profile: cosine`.",
        min_val=1.0,
        typical_range="1.05 a 1.60",
        default=1.30,
        example="radial_peaking_factor: 1.30",
    ),
    "radial_power_map": FieldSpec(
        name="radial_power_map",
        kind="matrix",
        summary="Matriz 2D `(n_rods, n_rods)` de fatores de potência por vareta (para `radial_profile: custom`).",
        structure_hint="Matriz 2D `(n_rods, n_rods)` com números >= 0.",
        example="radial_power_map:\n  - [0.9, 1.0, 0.9]\n  - [1.0, 1.4, 1.0]\n  - [0.9, 1.0, 0.9]",
    ),
    "normalize_custom": FieldSpec(
        name="normalize_custom",
        kind="bool",
        summary="Normaliza `radial_power_map` para média unitária nas varetas combustíveis.",
        default=False,
        example="normalize_custom: false",
    ),
}

OPERATING_CORE_FIELDS: dict[str, FieldSpec] = {
    **OPERATING_COMMON_FIELDS,
    "total_power": FieldSpec(
        name="total_power",
        kind="float",
        summary="Potência térmica total do núcleo (ou do setor simulado se `is_full_core_power: false`).",
        quantity="power",
        unit_si="W",
        min_val=0.0,
        typical_range="3411 MW (BEAVRS 4-loop) ou 160 MW (mini-núcleo 3×3)",
        required_hint="always",
        example="total_power: 3411 MW   # ou 3411.0e6 (SI em W)",
    ),
    "total_mass_flow": FieldSpec(
        name="total_mass_flow",
        kind="float",
        summary="Vazão mássica total na entrada do núcleo (ou do setor se `is_full_core_flow: false`).",
        quantity="mass_flow",
        unit_si="kg/s",
        min_val=0.0,
        exclusive_min=True,
        typical_range="17400 kg/s (BEAVRS 4-loop) ou 810 kg/s (mini-núcleo 3×3)",
        required_hint="always",
        example="total_mass_flow: 17400 kg/s",
    ),
    "is_full_core_power": FieldSpec(
        name="is_full_core_power",
        kind="bool",
        summary="Se true em simetria `quarter`, divide `total_power` por 4 automaticamente.",
        default=True,
        example="is_full_core_power: true",
    ),
    "is_full_core_flow": FieldSpec(
        name="is_full_core_flow",
        kind="bool",
        summary="Se true em simetria `quarter`, divide `total_mass_flow` por 4 automaticamente.",
        default=True,
        example="is_full_core_flow: true",
    ),
    "radial_profile": FieldSpec(
        name="radial_profile",
        kind="enum",
        summary="Distribuição radial de potência entre os elementos combustíveis do núcleo.",
        choices={
            "beavrs": "Mapa radial típico BEAVRS 15×15 (requer núcleo 15×15)",
            "cosine": "Perfil cossenoidal radial calibrado por `radial_peaking_factor`",
            "uniform": "Potência uniforme em todos os elementos combustíveis",
            "custom": "Mapa explícito por elemento informado em `assembly_power_map`",
        },
        default="cosine",
        example="radial_profile: beavrs",
    ),
    "radial_peaking_factor": FieldSpec(
        name="radial_peaking_factor",
        kind="float",
        summary="Fator de pico radial entre elementos quando `radial_profile: cosine`.",
        min_val=1.0,
        typical_range="1.10 a 1.50",
        default=1.30,
        example="radial_peaking_factor: 1.30",
    ),
    "assembly_power_map": FieldSpec(
        name="assembly_power_map",
        kind="coord_map",
        summary="Fatores de potência por elemento (dicionário `'ay,ax': fator` ou matriz 2D `(n_ay, n_ax)`).",
        structure_hint="Mapeamento `'ay,ax': fator` ou matriz 2D `(n_ay, n_ax)` com valores >= 0.",
        example='assembly_power_map:\n  "7,8": 1.35\n  "7,7": 1.15',
    ),
    "intra_assembly_profile": FieldSpec(
        name="intra_assembly_profile",
        kind="enum",
        summary="Perfil de potência pino-a-pino dentro de elementos com fidelidade `pin_by_pin`.",
        choices={
            "uniform": "Potência uniforme entre as varetas de um mesmo elemento (padrão)",
            "cosine": "Perfil cossenoidal intra-elemento calibrado por `intra_peaking_factor`",
        },
        default="uniform",
        example="intra_assembly_profile: uniform",
    ),
    "intra_peaking_factor": FieldSpec(
        name="intra_peaking_factor",
        kind="float",
        summary="Fator de pico intra-elemento quando `intra_assembly_profile: cosine`.",
        min_val=1.0,
        default=1.0,
        example="intra_peaking_factor: 1.15",
    ),
    "assembly_axial_profiles": FieldSpec(
        name="assembly_axial_profiles",
        kind="coord_map",
        summary="Perfis axiais customizados por elemento `'ay,ax': [f_0, ..., f_{n_z-1}]`.",
        structure_hint="Mapeamento `'ay,ax': lista_de_n_z_fatores`.",
        example='assembly_axial_profiles:\n  "7,8": [0.7, 1.0, 1.3, 1.0]',
    ),
    "assembly_t_inlet": FieldSpec(
        name="assembly_t_inlet",
        kind="coord_map",
        summary="Desequilíbrio (tilt) de temperatura de entrada por elemento `'ay,ax': T`.",
        structure_hint="Mapeamento `'ay,ax': temperatura` (em K ou com unidade `C`).",
        example='assembly_t_inlet:\n  "7,8": 295 C',
    ),
    "assembly_flow_factors": FieldSpec(
        name="assembly_flow_factors",
        kind="coord_map",
        summary="Fatores relativos de distribuição inicial de vazão de entrada por elemento `'ay,ax': fator`.",
        structure_hint="Mapeamento `'ay,ax': fator >= 0`.",
        example='assembly_flow_factors:\n  "7,8": 0.95',
    ),
}

OPERATING_PSBT_FIELDS: dict[str, FieldSpec] = {
    "pressure_out": OPERATING_COMMON_FIELDS["pressure_out"],
    "t_inlet": OPERATING_COMMON_FIELDS["t_inlet"],
    "mass_flux": OPERATING_BUNDLE_FIELDS["mass_flux"],
    "total_power": FieldSpec(
        name="total_power",
        kind="float",
        summary="Potência térmica total aplicada ao subcanal/feixe PSBT.",
        quantity="power",
        unit_si="W",
        min_val=0.0,
        typical_range="60–90 kW (S1) ou ~3 MW (B5)",
        example="total_power: 2990 kW   # ou 2990.0e3 (SI em W)",
    ),
}

FLUID_FIELDS: dict[str, FieldSpec] = {
    "source": FieldSpec(
        name="source",
        kind="enum",
        summary="Origem da tabela termodinâmica 2D (P, h) da água (`FluidTable2D`).",
        choices={
            "auto": "Carrega `cache_path` se existir; senão usa IAPWS-IF97 (CoolProp) com fallback analítico (padrão)",
            "iapws": "Exige propriedades reais IAPWS-IF97 via CoolProp (ou carrega `cache_path`)",
            "analytic": "Tabela analítica suave calibrada em água PWR (rápida, sem CoolProp)",
            "file": "Carrega diretamente uma tabela `.npz` existente em `cache_path`",
        },
        default="auto",
        example="source: auto",
    ),
    "cache_path": FieldSpec(
        name="cache_path",
        kind="path",
        summary="Caminho de arquivo binário `.npz` da `FluidTable2D` (para carregar rápido ou salvar cache).",
        structure_hint="Relativo à pasta do arquivo YAML de entrada ou caminho absoluto.",
        default=None,
        example="cache_path: validation/psbt/data/iapws_psbt_full.npz",
    ),
    "constant_properties": FieldSpec(
        name="constant_properties",
        kind="bool",
        summary="Se true com `source: analytic`, usa fluido incompressível constante (verificação analítica 1D).",
        default=False,
        example="constant_properties: false",
    ),
    "p_min": FieldSpec(
        name="p_min",
        kind="float",
        summary="Pressão mínima da malha da tabela termodinâmica (ajustada automaticamente se omitida).",
        quantity="pressure",
        unit_si="Pa",
        min_val=0.1e6,
        example="p_min: 12.0 MPa",
    ),
    "p_max": FieldSpec(
        name="p_max",
        kind="float",
        summary="Pressão máxima da malha da tabela termodinâmica.",
        quantity="pressure",
        unit_si="Pa",
        min_val=0.2e6,
        example="p_max: 17.5 MPa",
    ),
    "n_p": FieldSpec(
        name="n_p",
        kind="int",
        summary="Número de pontos de pressão na tabela 2D.",
        min_val=4,
        max_val=300,
        default=28,
        example="n_p: 28",
    ),
    "h_min": FieldSpec(
        name="h_min",
        kind="float",
        summary="Entalpia específica mínima da tabela termodinâmica.",
        quantity="enthalpy",
        unit_si="J/kg",
        min_val=0.0,
        example="h_min: 1.05 MJ/kg",
    ),
    "h_max": FieldSpec(
        name="h_max",
        kind="float",
        summary="Entalpia específica máxima da tabela termodinâmica.",
        quantity="enthalpy",
        unit_si="J/kg",
        min_val=0.1e6,
        example="h_max: 2.70 MJ/kg",
    ),
    "n_h": FieldSpec(
        name="n_h",
        kind="int",
        summary="Número de pontos de entalpia na tabela 2D.",
        min_val=10,
        max_val=1000,
        default=166,
        example="n_h: 166",
    ),
}

FUEL_FIELDS: dict[str, FieldSpec] = {
    "enabled": FieldSpec(
        name="enabled",
        kind="bool",
        summary="Ativa o solver de condução radial 1D nas varetas combustíveis (UO₂ + gap He + Zry-4).",
        default=True,
        example="enabled: true",
    ),
    "r_fuel": FieldSpec(
        name="r_fuel",
        kind="float",
        summary="Raio externo da pastilha de UO₂ (se omitido, escala automaticamente com `rod_diameter`).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        typical_range="4.095 mm (Westinghouse 17×17)",
        example="r_fuel: 4.095 mm",
    ),
    "r_clad_inner": FieldSpec(
        name="r_clad_inner",
        kind="float",
        summary="Raio interno do revestimento de Zircaloy-4 (deve ser > `r_fuel` e < `r_clad_outer`).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        typical_range="4.180 mm (Westinghouse 17×17)",
        example="r_clad_inner: 4.180 mm",
    ),
    "r_clad_outer": FieldSpec(
        name="r_clad_outer",
        kind="float",
        summary="Raio externo do revestimento (padrão: `rod_diameter / 2`).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        exclusive_min=True,
        typical_range="4.750 mm (Westinghouse 17×17)",
        example="r_clad_outer: 4.750 mm",
    ),
    "h_gap": FieldSpec(
        name="h_gap",
        kind="float",
        summary="Condutância térmica do gap de hélio pastilha–revestimento.",
        quantity="htc",
        unit_si="W/(m²·K)",
        min_val=0.0,
        exclusive_min=True,
        typical_range="5000 a 15000 W/(m²·K) (padrão: 10000)",
        default=10000.0,
        example="h_gap: 10000 W/(m^2*K)",
    ),
    "n_fuel_rings": FieldSpec(
        name="n_fuel_rings",
        kind="int",
        summary="Número de anéis radiais de volumes finitos na pastilha de UO₂.",
        min_val=2,
        max_val=60,
        default=10,
        example="n_fuel_rings: 10",
    ),
    "n_clad_rings": FieldSpec(
        name="n_clad_rings",
        kind="int",
        summary="Número de anéis radiais no revestimento Zircaloy-4.",
        min_val=1,
        max_val=30,
        default=3,
        example="n_clad_rings: 3",
    ),
    "constant_k": FieldSpec(
        name="constant_k",
        kind="bool",
        summary="Usa condutividades constantes `k_fuel_const`/`k_clad_const` em vez de Fink/MATPRO (verificação).",
        default=False,
        example="constant_k: false",
    ),
    "k_fuel_const": FieldSpec(
        name="k_fuel_const",
        kind="float",
        summary="Condutividade térmica constante do UO₂ usada quando `constant_k: true`.",
        quantity="conductivity",
        unit_si="W/(m·K)",
        min_val=0.0,
        exclusive_min=True,
        default=3.0,
        example="k_fuel_const: 3.0",
    ),
    "k_clad_const": FieldSpec(
        name="k_clad_const",
        kind="float",
        summary="Condutividade térmica constante do revestimento usada quando `constant_k: true`.",
        quantity="conductivity",
        unit_si="W/(m·K)",
        min_val=0.0,
        exclusive_min=True,
        default=16.0,
        example="k_clad_const: 16.0",
    ),
    "preset": FieldSpec(
        name="preset",
        kind="str",
        summary="Preset de vareta carregado de `materials.yaml` (ex.: `westinghouse_17x17`, `kwu_16x16`, `westinghouse_16x16_std`, `westinghouse_16x16_ngf`).",
        example="preset: westinghouse_17x17",
    ),
    "fuel_material": FieldSpec(
        name="fuel_material",
        kind="str",
        summary="Chave do material combustível em `materials.yaml` (ex.: `uo2_95td`, `uo2_100td`, `mox_95td`, `u3si2`).",
        default="uo2_95td",
        example="fuel_material: uo2_95td",
    ),
    "clad_material": FieldSpec(
        name="clad_material",
        kind="str",
        summary="Chave do material do revestimento em `materials.yaml` (ex.: `zircaloy_4`, `zirlo`, `m5`, `fecral`, `ss316`).",
        default="zircaloy_4",
        example="clad_material: zircaloy_4",
    ),
    "fuel_porosity": FieldSpec(
        name="fuel_porosity",
        kind="float",
        summary="Override opcional da porosidade fracional `p` em [0, 0.5) para combustíveis cerâmicos (Maxwell-Eucken).",
        min_val=0.0,
        max_val=0.5,
        exclusive_max=True,
        example="fuel_porosity: 0.05",
    ),
    "materials_db": FieldSpec(
        name="materials_db",
        kind="path",
        summary="Caminho opcional de arquivo YAML customizado para estender ou sobrescrever `materials.yaml`.",
        example="materials_db: custom_materials.yaml",
    ),
    "rod_type": FieldSpec(
        name="rod_type",
        kind="enum",
        summary="Tipo de vareta radial 1D: pastilha PWR (`pwr_pellet`) ou tubo aquecedor elétrico oco/isolado (`heater_tube`, ex.: PSBT).",
        choices={"pwr_pellet": "Pastilha UO₂/MOX + gap + revestimento.", "heater_tube": "Tubo aquecedor Inconel/aço + isolante interno opcional."},
        default="pwr_pellet",
        example="rod_type: heater_tube",
    ),
    "insulator_material": FieldSpec(
        name="insulator_material",
        kind="str",
        summary="Chave do material isolante interno em `materials.yaml` para `rod_type: heater_tube` (ex.: `boron_nitride`, `alumina`).",
        example="insulator_material: boron_nitride",
    ),
    "n_insulator_rings": FieldSpec(
        name="n_insulator_rings",
        kind="int",
        summary="Número de anéis radiais no isolante interno (`rod_type: heater_tube`; `0` = tubo oco adiabático).",
        min_val=0,
        max_val=30,
        default=0,
        example="n_insulator_rings: 4",
    ),
    "r_inner_insulator": FieldSpec(
        name="r_inner_insulator",
        kind="float",
        summary="Raio interno do isolante em `heater_tube` (`0.0` = preenchimento sólido até o eixo).",
        quantity="length",
        unit_si="m",
        min_val=0.0,
        default=0.0,
        example="r_inner_insulator: 0.0",
    ),
    "wall_thickness_z": FieldSpec(
        name="wall_thickness_z",
        kind="list",
        summary="Lista opcional de espessuras de parede por plano axial `n_z` para tubos aquecedores variáveis (ex.: PSBT cossenoidal).",
        structure_hint="Lista de comprimentos em SI (`m`) ou strings com unidade (ex.: `0.65 mm`).",
        example="wall_thickness_z: [0.65 mm, 0.55 mm, ...]",
    ),
}

CORE_ASSEMBLY_TYPE_FIELDS["fuel"] = FieldSpec(
    name="fuel",
    kind="section",
    summary=(
        "Parâmetros radiais 1D de vareta específicos deste tipo de elemento "
        "(ex.: raios distintos de pastilha/revestimento ou `h_gap` degradado em combustível anômalo)."
    ),
    children=FUEL_FIELDS,
    example="fuel:\n  r_fuel: 3.922 mm\n  r_clad_inner: 4.001 mm\n  r_clad_outer: 4.572 mm\n  h_gap: 5000 W/(m^2*K)",
)

SOLVER_FIELDS: dict[str, FieldSpec] = {
    "max_outer_iter": FieldSpec(
        name="max_outer_iter",
        kind="int",
        summary="Número máximo de iterações externas do algoritmo SIMPLE.",
        min_val=1,
        max_val=5000,
        typical_range="80 a 300 iterações",
        default=200,
        example="max_outer_iter: 200",
    ),
    "tol_pressure": FieldSpec(
        name="tol_pressure",
        kind="float",
        summary="Critério de convergência relativa da correção de pressão P'.",
        min_val=0.0,
        exclusive_min=True,
        typical_range="1e-8 a 1e-6",
        default=1.0e-7,
        example="tol_pressure: 1.0e-7",
    ),
    "tol_enthalpy": FieldSpec(
        name="tol_enthalpy",
        kind="float",
        summary="Critério de convergência relativa do campo de entalpia h.",
        min_val=0.0,
        exclusive_min=True,
        typical_range="1e-8 a 1e-6",
        default=1.0e-7,
        example="tol_enthalpy: 1.0e-7",
    ),
    "relax_axial_flow": FieldSpec(
        name="relax_axial_flow",
        kind="float",
        summary="Fator de sub-relaxação da vazão mássica axial m_dot.",
        min_val=0.0,
        max_val=1.0,
        exclusive_min=True,
        typical_range="0.4 a 0.8",
        default=0.7,
        example="relax_axial_flow: 0.7",
    ),
    "relax_crossflow": FieldSpec(
        name="relax_crossflow",
        kind="float",
        summary="Fator de sub-relaxação do fluxo cruzado lateral w'_g.",
        min_val=0.0,
        max_val=1.0,
        exclusive_min=True,
        typical_range="0.3 a 0.6",
        default=0.5,
        example="relax_crossflow: 0.5",
    ),
    "relax_pressure": FieldSpec(
        name="relax_pressure",
        kind="float",
        summary="Fator de sub-relaxação da correção de pressão P'.",
        min_val=0.0,
        max_val=1.0,
        exclusive_min=True,
        typical_range="0.3 a 0.6",
        default=0.5,
        example="relax_pressure: 0.5",
    ),
    "beta_mixing": FieldSpec(
        name="beta_mixing",
        kind="float",
        summary="Coeficiente de mistura turbulenta lateral β de feixe liso.",
        min_val=0.0,
        typical_range="0.005 a 0.06 (PWR típico: 0.01; PSBT A1: 0.06)",
        default=0.01,
        example="beta_mixing: 0.01",
    ),
    "k_lateral": FieldSpec(
        name="k_lateral",
        kind="float",
        summary="Coeficiente de perda de carga de escoamento cruzado K_G nos gaps laterais.",
        min_val=0.0,
        exclusive_min=True,
        typical_range="0.5 (padrão CTF/COBRA)",
        default=0.5,
        example="k_lateral: 0.5",
    ),
    "f_turb_momentum": FieldSpec(
        name="f_turb_momentum",
        kind="float",
        summary="Fator f_T de eficiência da troca turbulenta de quantidade de movimento axial.",
        min_val=0.0,
        max_val=2.0,
        default=0.5,
        example="f_turb_momentum: 0.5",
    ),
    "gravity": FieldSpec(
        name="gravity",
        kind="float",
        summary="Aceleração gravitacional axial g₀ (0.0 desliga o termo hidrostático).",
        quantity="acceleration",
        unit_si="m/s²",
        min_val=0.0,
        default=9.80665,
        example="gravity: 9.80665",
    ),
    "two_phase": FieldSpec(
        name="two_phase",
        kind="bool",
        summary="Ativa os fechamentos de escoamento bifásico (fração de vazio, atrito bifásico, Thom e CHF/DNBR).",
        default=True,
        example="two_phase: true",
    ),
    "void_model": FieldSpec(
        name="void_model",
        kind="enum",
        summary="Correlação de fração de vazio α(x) no escoamento bifásico.",
        choices={
            "chexal_lellouche": "Chexal-Lellouche (1992): drift-flux independente de regime (validado PSBT)",
            "drift_flux": "Zuber-Findlay (1965): modelo drift-flux clássico",
            "hem": "Modelo Homogêneo de Equilíbrio (C₀ = 1, v_gj = 0)",
        },
        default="chexal_lellouche",
        example="void_model: chexal_lellouche",
    ),
    "subcooled_boiling": FieldSpec(
        name="subcooled_boiling",
        kind="bool",
        summary="Ativa ebulição sub-resfriada (ponto NVG + perfil de título real de Levy).",
        default=True,
        example="subcooled_boiling: true",
    ),
    "subcooled_boiling_model": FieldSpec(
        name="subcooled_boiling_model",
        kind="enum",
        summary="Critério de destacamento de bolhas (NVG) para ebulição sub-resfriada.",
        choices={
            "bowring": "Bowring (1962, HPR-10) + Levy (1967) — melhor acordo PSBT",
            "saha_zuber": "Saha-Zuber (1974) + Levy (1967) — clássico por número de Peclet",
        },
        default="bowring",
        example="subcooled_boiling_model: bowring",
    ),
    "two_phase_mixing_model": FieldSpec(
        name="two_phase_mixing_model",
        kind="enum",
        summary="Multiplicador bifásico de mistura turbulenta lateral Θ_TP.",
        choices={
            "beus": "Multiplicador de Beus (1970, WAPD-T-2438) com pico Θ_M na transição slug–anular",
            "none": "Sem intensificação bifásica da mistura turbulenta (Θ_TP = 1.0)",
        },
        default="beus",
        example="two_phase_mixing_model: beus",
    ),
    "beus_theta_m": FieldSpec(
        name="beus_theta_m",
        kind="float",
        summary="Pico adimensional Θ_M do multiplicador de mistura bifásica de Beus.",
        min_val=1.0,
        max_val=20.0,
        typical_range="3.0 a 6.0 (padrão: 5.0)",
        default=5.0,
        example="beus_theta_m: 5.0",
    ),
    "void_drift_model": FieldSpec(
        name="void_drift_model",
        kind="enum",
        summary="Modelo de deriva preferencial de vazio (void drift) entre subcanais de tamanhos distintos.",
        choices={
            "none": "Mistura turbulenta de equilíbrio pura EM (padrão SUBCHANFLOW/PSBT)",
            "lahey_moody": "EMVD de Lahey & Moody (1977) com constante empírica `void_drift_km`",
        },
        default="none",
        example="void_drift_model: none",
    ),
    "void_drift_km": FieldSpec(
        name="void_drift_km",
        kind="float",
        summary="Constante empírica K_M da deriva de vazio EMVD de Lahey & Moody (1977).",
        min_val=0.0,
        max_val=10.0,
        typical_range="1.2 a 1.6 (padrão: 1.4)",
        default=1.4,
        example="void_drift_km: 1.4",
    ),
    "chf_model": FieldSpec(
        name="chf_model",
        kind="enum",
        summary="Correlação de Fluxo Crítico de Calor (CHF) para o cálculo da margem DNBR.",
        choices={
            "epri": "EPRI-1 / Columbia (Reddy & Fighetti, 1983) — faixa ampla 1.38–16.9 MPa",
            "w3": "Westinghouse W-3 (Tong, 1967) com fator de espaçador F_s de Tong",
        },
        default="epri",
        example="chf_model: epri",
    ),
    "epri_cold_wall": FieldSpec(
        name="epri_cold_wall",
        kind="bool",
        summary="Aplica fatores de parede fria (F_A, F_C) na correlação CHF EPRI-1.",
        default=False,
        example="epri_cold_wall: false",
    ),
    "epri_grid_factor": FieldSpec(
        name="epri_grid_factor",
        kind="bool",
        summary="Aplica fator explícito de grade F_g na correlação CHF EPRI-1.",
        default=False,
        example="epri_grid_factor: false",
    ),
    "vane_crossflow_mode": FieldSpec(
        name="vane_crossflow_mode",
        kind="enum",
        summary="Modo de acoplamento do fluxo cruzado direcionado pelas aletas das grades espaçadoras.",
        choices={
            "momentum": "Fonte física de deflexão no momento lateral acoplada ao SIMPLE (conservativo)",
            "thermal": "Troca térmica direcionada (projeção divergência-nula) sem alterar P' (didático)",
        },
        default="momentum",
        example="vane_crossflow_mode: momentum",
    ),
    "inlet_bc_mode": FieldSpec(
        name="inlet_bc_mode",
        kind="enum",
        summary="Condição de contorno hidráulica no plano de entrada (z = 0).",
        choices={
            "mass_flow": "Vazão mássica prescrita diretamente em cada subcanal na entrada",
            "uniform_pressure": "Pleno inferior de pressão uniforme equalizando ΔP entre canais e bypass",
        },
        default="mass_flow",
        example="inlet_bc_mode: uniform_pressure",
    ),
    "relax_inlet_flow": FieldSpec(
        name="relax_inlet_flow",
        kind="float",
        summary="Sub-relaxação da redistribuição iterativa da vazão de entrada no modo `uniform_pressure`.",
        min_val=0.0,
        max_val=1.0,
        exclusive_min=True,
        default=0.5,
        example="relax_inlet_flow: 0.5",
    ),
    "linear_solver": FieldSpec(
        name="linear_solver",
        kind="enum",
        summary="Solver linear para o sistema esparso SPD de correção de pressão P'.",
        choices={
            "auto": "Seleciona automaticamente `direct` (malhas pequenas) ou `pcg_2level` (núcleos grandes)",
            "direct": "Fatoração esparsa direta SuperLU (ideal até ~12k incógnitas)",
            "pcg_ssor": "Gradiente Conjugado Pré-condicionado (PCG) com SSOR",
            "pcg_2level": "PCG matrix-free paralelo com pré-condicionador 2 níveis (Line-TDMA + Galerkin)",
            "pcg_pyamg": "PCG com pré-condicionador AMG via `pyamg` opcional (fallback automático para 2 níveis)",
        },
        default="auto",
        example="linear_solver: auto",
    ),
    "parallel": FieldSpec(
        name="parallel",
        kind="bool",
        summary="Ativa paralelismo Numba (`prange`) nos kernels de momento, energia e vareta acima de 64 canais.",
        default=True,
        example="parallel: true",
    ),
    "direct_solver_max_unknowns": FieldSpec(
        name="direct_solver_max_unknowns",
        kind="int",
        summary="Limite máximo de incógnitas para o solver direto SuperLU (trava contra explosão de RAM).",
        min_val=100,
        max_val=200000,
        default=12000,
        example="direct_solver_max_unknowns: 12000",
    ),
}

LIMITS_FIELDS: dict[str, FieldSpec] = {
    "dnbr_min": FieldSpec(
        name="dnbr_min",
        kind="float",
        summary="Limite mínimo admissível de projeto para a margem DNBR.",
        min_val=0.0,
        exclusive_min=True,
        typical_range="1.30 (W-3/EPRI típico PWR)",
        default=1.30,
        example="dnbr_min: 1.30",
    ),
    "t_fuel_centerline_max": FieldSpec(
        name="t_fuel_centerline_max",
        kind="float",
        summary="Temperatura máxima admissível na linha de centro da pastilha de UO₂.",
        quantity="temperature",
        unit_si="K",
        min_val=273.15,
        exclusive_min=True,
        typical_range="2800 K (~2527 °C)",
        default=2800.0,
        example="t_fuel_centerline_max: 2800 K",
    ),
    "t_clad_outer_max": FieldSpec(
        name="t_clad_outer_max",
        kind="float",
        summary="Temperatura máxima admissível na superfície externa do revestimento Zry-4.",
        quantity="temperature",
        unit_si="K",
        min_val=273.15,
        exclusive_min=True,
        typical_range="650 K (~377 °C)",
        default=650.0,
        example="t_clad_outer_max: 650 K",
    ),
    "delta_p_max": FieldSpec(
        name="delta_p_max",
        kind="float",
        summary="Queda de pressão total máxima admissível no núcleo/elemento.",
        quantity="pressure",
        unit_si="Pa",
        min_val=0.0,
        exclusive_min=True,
        typical_range="300 kPa (300000 Pa)",
        default=300.0e3,
        example="delta_p_max: 300 kPa",
    ),
    "max_void_limit": FieldSpec(
        name="max_void_limit",
        kind="float",
        summary="Fração de vazio máxima admissível no escoamento.",
        min_val=0.0,
        max_val=1.0,
        exclusive_min=True,
        default=0.70,
        example="max_void_limit: 0.70",
    ),
    "max_velocity": FieldSpec(
        name="max_velocity",
        kind="float",
        summary="Velocidade axial máxima admissível do refrigerante.",
        quantity="velocity",
        unit_si="m/s",
        min_val=0.0,
        exclusive_min=True,
        default=8.0,
        example="max_velocity: 8.0 m/s",
    ),
}

OUTPUTS_FIELDS: dict[str, FieldSpec] = {
    "directory": FieldSpec(
        name="directory",
        kind="path",
        summary="Diretório onde os arquivos exportados (JSON, CSV, VTK) serão salvos.",
        structure_hint="Relativo à pasta do arquivo de entrada YAML ou caminho absoluto.",
        default="results",
        example="directory: results/caso_3x3",
    ),
    "prefix": FieldSpec(
        name="prefix",
        kind="string",
        summary="Prefixo dos arquivos gerados (se omitido, usa `case.name`).",
        default=None,
        example="prefix: pwr_3x3",
    ),
    "summary_json": FieldSpec(
        name="summary_json",
        kind="bool",
        summary="Exporta resumo estruturado `<prefix>_summary.json` com KPIs, margens e conservação.",
        default=True,
        example="summary_json: true",
    ),
    "outlet_csv": FieldSpec(
        name="outlet_csv",
        kind="bool",
        summary="Exporta tabela CSV de saída por subcanal (ou resumo por elemento no modo `core`).",
        default=True,
        example="outlet_csv: true",
    ),
    "axial_csv": FieldSpec(
        name="axial_csv",
        kind="bool",
        summary="Exporta perfil axial CSV do canal quente (`z`, `T`, `h`, `P`, `alpha`, `DNBR`, `u`).",
        default=True,
        example="axial_csv: true",
    ),
    "vtk": FieldSpec(
        name="vtk",
        kind="bool",
        summary="Exporta malha 3D `.vtu` e conjunto `.vtm` em `vtk/` para o ParaView (padrão: true; use `vtk: false` ou `--no-vtk` para desativar).",
        default=True,
        example="vtk: true",
    ),
    "vtk_binary": FieldSpec(
        name="vtk_binary",
        kind="bool",
        summary="Usa codificação VTK XML binária base64 (mais rápida e compacta no ParaView).",
        default=True,
        example="vtk_binary: true",
    ),
    "vtk_fuel_rods": FieldSpec(
        name="vtk_fuel_rods",
        kind="bool",
        summary="Exporta também o `.vtu` 3D das varetas combustíveis quando `vtk: true` no modo `bundle`.",
        default=True,
        example="vtk_fuel_rods: true",
    ),
    "print_summary": FieldSpec(
        name="print_summary",
        kind="bool",
        summary="Exibe o relatório resumido no terminal ao executar via CLI.",
        default=True,
        example="print_summary: true",
    ),
    "timeseries_csv": FieldSpec(
        name="timeseries_csv",
        kind="bool",
        summary="Exporta `<prefix>_timeseries.csv` com KPIs escalares por passo no modo transiente.",
        default=True,
        example="timeseries_csv: true",
    ),
    "vtk_pvd": FieldSpec(
        name="vtk_pvd",
        kind="bool",
        summary="Exporta coleção ParaView `<prefix>.pvd` referenciando frames `.vtu` no modo transiente.",
        default=False,
        example="vtk_pvd: true",
    ),
    "vtk_interval": FieldSpec(
        name="vtk_interval",
        kind="float",
        summary="Intervalo temporal entre frames `.vtu` da coleção `.pvd` (padrão: cadência dos snapshots).",
        quantity="time",
        unit_si="s",
        min_val=0.0,
        exclusive_min=True,
        example="vtk_interval: 1.0 s",
    ),
    "checkpoint_interval": FieldSpec(
        name="checkpoint_interval",
        kind="float",
        summary="Intervalo temporal para salvar checkpoints atômicos `<prefix>_ckpt_XXXX.npz`.",
        quantity="time",
        unit_si="s",
        min_val=0.0,
        exclusive_min=True,
        example="checkpoint_interval: 5.0 s",
    ),
}

DECAY_HEAT_FIELDS: dict[str, FieldSpec] = {
    "enabled": FieldSpec(
        name="enabled",
        kind="bool",
        summary="Ativa o modelo dinâmico de calor de decaimento (ANSI/ANS-5.1 + cadeia opcional U-239/Np-239).",
        default=False,
        example="enabled: true",
    ),
    "preset": FieldSpec(
        name="preset",
        kind="str",
        summary="Nome do preset em `kinetics.yaml` (`ans51_1979_u235_thermal`, `ans73_11g`).",
        default="ans51_1979_u235_thermal",
        example="preset: ans51_1979_u235_thermal",
    ),
    "operating_time_s": FieldSpec(
        name="operating_time_s",
        kind="float",
        summary="Tempo prévio de operação em potência nominal para equilíbrio inicial (suporta `inf`).",
        quantity="time",
        unit_si="s",
        min_val=0.0,
        default=3.1536e7,
        example="operating_time_s: 365 d",
    ),
    "safety_factor": FieldSpec(
        name="safety_factor",
        kind="float",
        summary="Fator multiplicativo conservador sobre o calor de decaimento (ex.: `1.0` nominal, `1.2` App. K).",
        min_val=0.0,
        default=1.0,
        example="safety_factor: 1.0",
    ),
    "include_actinides": FieldSpec(
        name="include_actinides",
        kind="bool",
        summary="Inclui a cadeia de captura em U-238 (`U-239 -> Np-239`).",
        default=True,
        example="include_actinides: true",
    ),
    "capture_ratio": FieldSpec(
        name="capture_ratio",
        kind="float",
        summary="Razão de captura R = capturas U-238 / fissões (padrão do banco: `0.6`).",
        min_val=0.0,
        example="capture_ratio: 0.6",
    ),
}

KINETICS_FIELDS: dict[str, FieldSpec] = {
    "enabled": FieldSpec(
        name="enabled",
        kind="bool",
        summary="Ativa cinética pontual 0D (6 grupos de nêutrons atrasados). Exclusiva com `power`/`power_factor`/`power_3d_file`.",
        default=False,
        example="enabled: true",
    ),
    "preset": FieldSpec(
        name="preset",
        kind="str",
        summary="Preset de nêutrons atrasados em `kinetics.yaml` (`u235_thermal_keepin`, `pu239_thermal_keepin`, `pwr_uo2_boc`, `pwr_uo2_eoc`).",
        default="pwr_uo2_boc",
        example="preset: pwr_uo2_boc",
    ),
    "lambda_gen": FieldSpec(
        name="lambda_gen",
        kind="float",
        summary="Override opcional do tempo de geração de nêutrons prontos `Λ` [s].",
        quantity="time",
        unit_si="s",
        min_val=0.0,
        exclusive_min=True,
        example="lambda_gen: 2.0e-5 s",
    ),
    "alpha_doppler": FieldSpec(
        name="alpha_doppler",
        kind="float",
        summary="Coeficiente de reatividade Doppler `α_D` [dk/k/K] (ou `pcm/K`).",
        quantity="reactivity_per_temp",
        unit_si="dk/k/K",
        default=0.0,
        example="alpha_doppler: -3.0 pcm/K",
    ),
    "alpha_moderator": FieldSpec(
        name="alpha_moderator",
        kind="float",
        summary="Coeficiente de temperatura do moderador `α_M` [dk/k/K] (ou `pcm/K`).",
        quantity="reactivity_per_temp",
        unit_si="dk/k/K",
        default=0.0,
        example="alpha_moderator: -10.0 pcm/K",
    ),
    "alpha_density": FieldSpec(
        name="alpha_density",
        kind="float",
        summary="Coeficiente de densidade do moderador `α_ρ` [dk/k/(kg/m³)].",
        quantity="reactivity_per_density",
        unit_si="dk/k/(kg/m³)",
        default=0.0,
        example="alpha_density: 0.0",
    ),
    "rho_ext": FieldSpec(
        name="rho_ext",
        kind="any",
        summary="Cronograma de reatividade externa (`dk/k`, `pcm`, ou `$`/`dollar` escalado por `β_eff`).",
        structure_hint="Escalar, lista `[[t, val], ...]`, dict `{points|file, interpolation}` ou caminho CSV.",
        example="rho_ext:\n  - [0.0, 0 pcm]\n  - [0.2, 200 pcm]",
    ),
}

TRANSIENT_FIELDS: dict[str, FieldSpec] = {
    "enabled": FieldSpec(
        name="enabled",
        kind="bool",
        summary="Ativa o modo de simulação transiente implícita (`dt > 0`).",
        default=True,
        example="enabled: true",
    ),
    "t_start": FieldSpec(
        name="t_start",
        kind="float",
        summary="Instante inicial do transiente.",
        quantity="time",
        unit_si="s",
        default=0.0,
        example="t_start: 0.0 s",
    ),
    "t_end": FieldSpec(
        name="t_end",
        kind="float",
        summary="Instante final do transiente (`t_end > t_start`).",
        quantity="time",
        unit_si="s",
        default=10.0,
        example="t_end: 10.0 s",
    ),
    "dt": FieldSpec(
        name="dt",
        kind="float",
        summary="Passo de tempo nominal Backward Euler (`dt > 0`).",
        quantity="time",
        unit_si="s",
        min_val=0.0,
        exclusive_min=True,
        default=0.25,
        example="dt: 0.25 s",
    ),
    "dt_min": FieldSpec(
        name="dt_min",
        kind="float",
        summary="Passo mínimo permitido no sub-stepping automático.",
        quantity="time",
        unit_si="s",
        min_val=0.0,
        exclusive_min=True,
        default=1.0e-5,
        example="dt_min: 1.0e-5 s",
    ),
    "dt_max": FieldSpec(
        name="dt_max",
        kind="float",
        summary="Passo máximo opcional no sub-stepping automático.",
        quantity="time",
        unit_si="s",
        min_val=0.0,
        exclusive_min=True,
        example="dt_max: 0.5 s",
    ),
    "auto_substep": FieldSpec(
        name="auto_substep",
        kind="bool",
        summary="Habilita redução automática de `dt` (divisão por 2) em caso de falha ou não-convergência.",
        default=True,
        example="auto_substep: true",
    ),
    "max_picard": FieldSpec(
        name="max_picard",
        kind="int",
        summary="Número máximo de iterações Picard `cinética ↔ vareta ↔ fluido` por passo.",
        min_val=1,
        max_val=200,
        default=20,
        example="max_picard: 20",
    ),
    "tol_t_clad": FieldSpec(
        name="tol_t_clad",
        kind="float",
        summary="Tolerância de convergência Picard em `max |ΔT_clad|` [K].",
        min_val=0.0,
        exclusive_min=True,
        default=1.0e-4,
        example="tol_t_clad: 1.0e-4",
    ),
    "tol_q_wall": FieldSpec(
        name="tol_q_wall",
        kind="float",
        summary="Tolerância relativa de convergência Picard em `q'_wall`.",
        min_val=0.0,
        exclusive_min=True,
        default=1.0e-6,
        example="tol_q_wall: 1.0e-6",
    ),
    "relax_q_wall": FieldSpec(
        name="relax_q_wall",
        kind="float",
        summary="Fator de sub-relaxação em `q'_wall` no laço Picard `(0, 1]`.",
        min_val=0.0,
        exclusive_min=True,
        max_val=1.0,
        default=1.0,
        example="relax_q_wall: 1.0",
    ),
    "relax_rho": FieldSpec(
        name="relax_rho",
        kind="float",
        summary="Fator de sub-relaxação em `rho` no regime bifásico transiente `(0, 1]`.",
        min_val=0.0,
        exclusive_min=True,
        max_val=1.0,
        default=0.7,
        example="relax_rho: 0.7",
    ),
    "compressibility_stab": FieldSpec(
        name="compressibility_stab",
        kind="bool",
        summary="Ativa estabilização `d_comp = V max(∂ρ/∂P, 0) / Δt` nas iterações externas iniciais.",
        default=True,
        example="compressibility_stab: true",
    ),
    "init_checkpoint": FieldSpec(
        name="init_checkpoint",
        kind="path",
        summary="Caminho opcional de checkpoint `.npz` inicial em vez de resolver o estacionário em `t_start`.",
        example="init_checkpoint: ckpt_0000.npz",
    ),
    "interpolation": FieldSpec(
        name="interpolation",
        kind="enum",
        summary="Interpolação padrão das curvas temporais.",
        choices={"linear": "Linear por partes.", "step": "Degrau (zero-order hold)."},
        default="linear",
        example="interpolation: linear",
    ),
    "power": FieldSpec(
        name="power",
        kind="any",
        summary="Cronograma da potência térmica total [W] (exclusivo com `power_factor`, `power_3d_file` e `kinetics`).",
        example="power: [[0.0, 1.0 MW], [5.0, 0.5 MW]]",
    ),
    "power_factor": FieldSpec(
        name="power_factor",
        kind="any",
        summary="Fator adimensional sobre a potência nominal (ou potência imediata quando `decay_heat.enabled: true`).",
        example="power_factor: [[0.0, 1.0], [0.5, 0.0]]",
    ),
    "power_3d_file": FieldSpec(
        name="power_3d_file",
        kind="path",
        summary="Arquivo `.npz` ou `.h5` com campo `q'(t, z, ...)` (lido por fatias em `.h5`).",
        example="power_3d_file: power_hist.npz",
    ),
    "mass_flow": FieldSpec(
        name="mass_flow",
        kind="any",
        summary="Cronograma da vazão mássica total de entrada [kg/s] (exclusivo com `mass_flow_factor`).",
        example="mass_flow: [[0.0, 100 kg/s], [5.0, 40 kg/s]]",
    ),
    "mass_flow_factor": FieldSpec(
        name="mass_flow_factor",
        kind="any",
        summary="Fator adimensional sobre a vazão mássica nominal de entrada.",
        example="mass_flow_factor: [[0.0, 1.0], [5.0, 0.4]]",
    ),
    "t_inlet": FieldSpec(
        name="t_inlet",
        kind="any",
        summary="Cronograma da temperatura de entrada (exclusivo com `h_inlet`).",
        example="t_inlet: [[0.0, 296 C], [5.0, 290 C]]",
    ),
    "h_inlet": FieldSpec(
        name="h_inlet",
        kind="any",
        summary="Cronograma da entalpia específica de entrada [J/kg] (exclusivo com `t_inlet`).",
        example="h_inlet: [[0.0, 1.30 MJ/kg], [5.0, 1.25 MJ/kg]]",
    ),
    "pressure_out": FieldSpec(
        name="pressure_out",
        kind="any",
        summary="Cronograma da pressão de saída [Pa].",
        example="pressure_out: [[0.0, 15.5 MPa], [5.0, 12.0 MPa]]",
    ),
    "spider_position": FieldSpec(
        name="spider_position",
        kind="any",
        summary="Cronograma de inserção da aranha RCCA no bocal superior `[0.0, 1.0]` (requer `core` + `upper.spider`).",
        example="spider_position: [[0.0, 0.0], [1.0, 1.0]]",
    ),
    "kinetics": FieldSpec(
        name="kinetics",
        kind="section",
        summary="Configuração opcional de cinética pontual 0D (6 grupos).",
        children=KINETICS_FIELDS,
        example="kinetics:\n  enabled: true\n  preset: pwr_uo2_boc",
    ),
    "decay_heat": FieldSpec(
        name="decay_heat",
        kind="section",
        summary="Configuração opcional de calor de decaimento ANSI/ANS-5.1.",
        children=DECAY_HEAT_FIELDS,
        example="decay_heat:\n  enabled: true\n  preset: ans51_1979_u235_thermal",
    ),
}

# União completa para documentação geral de `geometry` e `operating`
ALL_GEOMETRY_FIELDS: dict[str, FieldSpec] = {
    **BUNDLE_GEOMETRY_FIELDS,
    **{k: v for k, v in CORE_GEOMETRY_FIELDS.items() if k not in BUNDLE_GEOMETRY_FIELDS},
    **{k: v for k, v in PSBT_GEOMETRY_FIELDS.items() if k not in BUNDLE_GEOMETRY_FIELDS},
}

COUPLING_RELAXATION_FIELDS: dict[str, FieldSpec] = {
    "scheme": FieldSpec(
        name="scheme",
        kind="enum",
        summary="Esquema de sub-relaxação ou aceleração dinâmica entre códigos acoplados.",
        choices={
            "picard": "Sub-relaxação constante x = (1 - ω)x_old + ω x_raw (padrão).",
            "robbins_monro": "Amortecimento estocástico ω_k = 1/(k - 1 + k_0) para ruído Monte Carlo.",
            "aitken": "Aceleração dinâmica de Aitken Δ² com guarda de denominador nulo.",
        },
        default="picard",
        example="scheme: aitken",
    ),
    "omega": FieldSpec(
        name="omega",
        kind="float",
        summary="Fator de relaxação inicial / constante ω em (0, 1].",
        min_val=0.0,
        max_val=1.0,
        exclusive_min=True,
        default=0.5,
        example="omega: 0.5",
    ),
    "omega_min": FieldSpec(
        name="omega_min",
        kind="float",
        summary="Limite inferior de ω para esquemas adaptativos (Robbins-Monro / Aitken).",
        min_val=0.0,
        max_val=1.0,
        exclusive_min=True,
        default=0.05,
        example="omega_min: 0.05",
    ),
    "omega_max": FieldSpec(
        name="omega_max",
        kind="float",
        summary="Limite superior de ω para esquemas adaptativos.",
        min_val=0.0,
        max_val=1.0,
        exclusive_min=True,
        default=1.0,
        example="omega_max: 1.0",
    ),
    "robbins_monro_offset": FieldSpec(
        name="robbins_monro_offset",
        kind="float",
        summary="Deslocamento k_0 > 0 na regra ω_k = 1/(k - 1 + k_0).",
        min_val=0.0,
        exclusive_min=True,
        default=1.0,
        example="robbins_monro_offset: 1.0",
    ),
}

COUPLING_MAPPING_FIELDS: dict[str, FieldSpec] = {
    "mode": FieldSpec(
        name="mode",
        kind="enum",
        summary="Estratégia espacial de transferência de campos entre malhas (MeshMapper).",
        choices={
            "one_to_one": "Correspondência exata fine-mesh 1:1 (Vieira et al., 2020; zero erro de interpolação).",
            "conservative_mesh": "Sobreposição geométrica conservativa (1D axial / 2D CSR / 3D RegularMesh).",
            "unstructured": "Mapeamento célula-a-célula / não-estruturado (OpenMC UnstructuredMesh / Serpent IFC).",
        },
        default="one_to_one",
        example="mode: one_to_one",
    ),
    "power_tol": FieldSpec(
        name="power_tol",
        kind="float",
        summary="Tolerância máxima de erro relativo integral de potência no MeshMapper.",
        min_val=0.0,
        exclusive_min=True,
        default=1.0e-12,
        example="power_tol: 1.0e-12",
    ),
}

COUPLING_GCI_FIELDS: dict[str, FieldSpec] = {
    "enabled": FieldSpec(
        name="enabled",
        kind="bool",
        summary="Habilita estudo de 3 malhas GCI / extrapolação de Richardson (Vieira et al., 2020; Celik et al., 2008).",
        default=False,
        example="enabled: true",
    ),
    "mesh_levels": FieldSpec(
        name="mesh_levels",
        kind="list",
        summary="Lista com exatamente 3 resoluções axiais distintas [grossa, média, fina].",
        structure_hint="[int, int, int]",
        default=[6, 12, 24],
        example="mesh_levels: [6, 12, 24]",
    ),
    "safety_factor": FieldSpec(
        name="safety_factor",
        kind="float",
        summary="Fator de segurança F_s do GCI para convergência monotônica (padrão Celik 2008: 1.25).",
        min_val=1.0,
        default=1.25,
        example="safety_factor: 1.25",
    ),
    "mc_coverage_k": FieldSpec(
        name="mc_coverage_k",
        kind="float",
        summary="Fator de abrangência k para incerteza estatística U_MC = k * sigma_MC.",
        min_val=0.0,
        default=2.0,
        example="mc_coverage_k: 2.0",
    ),
}

COUPLING_OPENMC_FIELDS: dict[str, FieldSpec] = {
    "driver": FieldSpec(
        name="driver",
        kind="enum",
        summary="Driver neutrônico para acoplamento OpenMC.",
        choices={
            "surrogate": "Modelo difusivo/analítico físico embutido (zero dependências externas).",
            "lib": "API C em memória `openmc.lib` (import lazy).",
            "subprocess": "Execução externa `openmc` via XML patching + statepoint H5 (import lazy).",
        },
        default="surrogate",
        example="driver: surrogate",
    ),
    "max_iterations": FieldSpec(
        name="max_iterations",
        kind="int",
        summary="Número máximo de iterações externas OpenMC ↔ PySubchannel.",
        min_val=1,
        default=20,
        example="max_iterations: 20",
    ),
    "tol_power": FieldSpec(
        name="tol_power",
        kind="float",
        summary="Tolerância relativa L2 na potência mapeada.",
        min_val=0.0,
        exclusive_min=True,
        default=1.0e-4,
        example="tol_power: 1.0e-4",
    ),
    "tol_t_fuel_k": FieldSpec(
        name="tol_t_fuel_k",
        kind="float",
        summary="Tolerância absoluta [K] na temperatura efetiva do combustível.",
        min_val=0.0,
        exclusive_min=True,
        default=0.5,
        example="tol_t_fuel_k: 0.5",
    ),
    "tol_rho_kg_m3": FieldSpec(
        name="tol_rho_kg_m3",
        kind="float",
        summary="Tolerância absoluta [kg/m³] na densidade do refrigerante.",
        min_val=0.0,
        exclusive_min=True,
        default=0.5,
        example="tol_rho_kg_m3: 0.5",
    ),
    "tol_keff_pcm": FieldSpec(
        name="tol_keff_pcm",
        kind="float",
        summary="Tolerância absoluta [pcm] em k_eff.",
        min_val=0.0,
        exclusive_min=True,
        default=10.0,
        example="tol_keff_pcm: 10.0",
    ),
    "use_mc_sigma": FieldSpec(
        name="use_mc_sigma",
        kind="bool",
        summary="Permite parada estatística quando |Δk_eff| <= k*sigma(k_eff) e ||ΔP|| <= k*sigma(P).",
        default=False,
        example="use_mc_sigma: false",
    ),
    "mc_noise_rel": FieldSpec(
        name="mc_noise_rel",
        kind="float",
        summary="Ruído gaussiano relativo opcional no modo `surrogate` (emula estatística MC).",
        min_val=0.0,
        max_val=0.5,
        default=0.0,
        example="mc_noise_rel: 0.01",
    ),
    "working_dir": FieldSpec(
        name="working_dir",
        kind="string",
        summary="Diretório de trabalho OpenMC (obrigatório apenas para driver `subprocess`).",
        default=None,
        example="working_dir: ./openmc_case",
    ),
}

COUPLING_SERPENT_FIELDS: dict[str, FieldSpec] = {
    "ifc_file": FieldSpec(
        name="ifc_file",
        kind="string",
        summary="Caminho do arquivo Serpent 2 IFC (saída TH -> Serpent).",
        default=None,
        example="ifc_file: core.ifc",
    ),
    "power_file": FieldSpec(
        name="power_file",
        kind="string",
        summary="Caminho do arquivo de potência IFC gerado pelo Serpent [W].",
        default=None,
        example="power_file: core_power.ifc",
    ),
    "res_file": FieldSpec(
        name="res_file",
        kind="string",
        summary="Caminho do arquivo `*_res.m` do Serpent para leitura de IMP_KEFF.",
        default=None,
        example="res_file: case_res.m",
    ),
    "material_name": FieldSpec(
        name="material_name",
        kind="string",
        summary="Nome do material Serpent referenciado no cabeçalho IFC.",
        default="water",
        example="material_name: water",
    ),
}

COUPLING_PRECICE_FIELDS: dict[str, FieldSpec] = {
    "scenario": FieldSpec(
        name="scenario",
        kind="enum",
        summary="Topologia de participantes preCICE v3 (isolamento GPL out-of-process).",
        choices={
            "openfoam_subchannel": "2-way: OpenFOAM (plenos CFD) ↔ PySubchannel.",
            "offbeat_subchannel": "2-way: OFFBEAT (vareta termo-mecânica) ↔ PySubchannel.",
            "three_way_openfoam_subchannel_offbeat": "3-way: OpenFOAM + PySubchannel + OFFBEAT.",
            "four_way_openmc_openfoam_subchannel_offbeat": "4-way: OpenMC/Serpent + OpenFOAM + PySubchannel + OFFBEAT.",
        },
        default="three_way_openfoam_subchannel_offbeat",
        example="scenario: three_way_openfoam_subchannel_offbeat",
    ),
    "config_file": FieldSpec(
        name="config_file",
        kind="string",
        summary="Caminho do arquivo `precice-config.xml`.",
        default="precice-config.xml",
        example="config_file: precice-config.xml",
    ),
    "participant_name": FieldSpec(
        name="participant_name",
        kind="string",
        summary="Nome do participante PySubchannel no XML preCICE.",
        default="PySubchannel",
        example="participant_name: PySubchannel",
    ),
    "cfd_inlet_mode": FieldSpec(
        name="cfd_inlet_mode",
        kind="enum",
        summary="Par de variáveis lidas de OpenFOAM na interface `cfd_inlet`.",
        choices={
            "mass_flow_enthalpy": "Lê (MassFlow [kg/s], Enthalpy [J/kg]) com mapeamento conservativo m_dot e m_dot*h.",
            "velocity_temperature": "Lê (Velocity [m/s], Temperature [K]) e converte via FluidTable2D na borda.",
        },
        default="mass_flow_enthalpy",
        example="cfd_inlet_mode: mass_flow_enthalpy",
    ),
    "structural_mode": FieldSpec(
        name="structural_mode",
        kind="enum",
        summary="Modo de fronteira termo-mecânica PySubchannel ↔ OFFBEAT/FEniCSx.",
        choices={
            "robin_neumann": "OFFBEAT substitui solver 1D interno (devolve q'_wall + delta_r_clad + t_fuel_doppler).",
            "dirichlet_deformation": "Mantém solver 1D interno ativo e aplica apenas delta_r_clad.",
        },
        default="robin_neumann",
        example="structural_mode: robin_neumann",
    ),
    "time_window_size": FieldSpec(
        name="time_window_size",
        kind="float",
        quantity="time",
        unit_si="s",
        summary="Tamanho da janela temporal preCICE [s].",
        min_val=0.0,
        exclusive_min=True,
        default=0.1,
        example="time_window_size: 0.1 s",
    ),
    "max_time": FieldSpec(
        name="max_time",
        kind="float",
        quantity="time",
        unit_si="s",
        summary="Tempo máximo de acoplamento preCICE [s].",
        min_val=0.0,
        exclusive_min=True,
        default=1.0,
        example="max_time: 1.0 s",
    ),
}

COUPLING_FMI_FIELDS: dict[str, FieldSpec] = {
    "inlet_bc_type": FieldSpec(
        name="inlet_bc_type",
        kind="enum",
        summary="Parâmetro fixo FMI 2.0 que seleciona sem ambiguidade a entrada térmica.",
        choices={
            "enthalpy": "Usa entrada `h_inlet` [J/kg] (ignora `t_inlet`).",
            "temperature": "Usa entrada `t_inlet` [K] convertida via FluidTable2D (ignora `h_inlet`).",
        },
        default="enthalpy",
        example="inlet_bc_type: enthalpy",
    ),
    "model_name": FieldSpec(
        name="model_name",
        kind="string",
        summary="Identificador do modelo FMU exportado em `modelDescription.xml`.",
        default="PySubchannelFMU",
        example="model_name: PySubchannelFMU",
    ),
    "step_size": FieldSpec(
        name="step_size",
        kind="float",
        quantity="time",
        unit_si="s",
        summary="Passo de comunicação FMI Co-Simulation [s].",
        min_val=0.0,
        exclusive_min=True,
        default=0.1,
        example="step_size: 0.1 s",
    ),
    "implicit_coupling": FieldSpec(
        name="implicit_coupling",
        kind="bool",
        summary="Habilita sub-iterações implícitas com rollback via FMUstate no FMICoSimMaster.",
        default=False,
        example="implicit_coupling: false",
    ),
}

COUPLING_FIELDS: dict[str, FieldSpec] = {
    "mode": FieldSpec(
        name="mode",
        kind="enum",
        summary="Modo de acoplamento multifísico (Onda 5, v0.5.0).",
        choices={
            "none": "Desabilitado (execução termo-hidráulica isolada).",
            "openmc": "Neutrônica OpenMC ↔ PySubchannel (Picard / Robbins-Monro / Aitken).",
            "serpent": "Neutrônica Serpent 2 IFC ↔ PySubchannel.",
            "precice": "Acoplamento out-of-process preCICE v3 (OpenFOAM e/ou OFFBEAT).",
            "fmi": "Co-simulação FMI 2.0 CS (FMU Slave ou FMICoSimMaster).",
            "four_way": "Acoplamento 4-way (OpenMC/Serpent + OpenFOAM + PySubchannel + OFFBEAT).",
        },
        default="none",
        example="mode: openmc",
    ),
    "relaxation": FieldSpec(
        name="relaxation",
        kind="section",
        summary="Esquema de sub-relaxação ou aceleração (Picard, Robbins-Monro, Aitken Δ²).",
        children=COUPLING_RELAXATION_FIELDS,
        example="relaxation:\n  scheme: aitken\n  omega: 0.5",
    ),
    "mapping": FieldSpec(
        name="mapping",
        kind="section",
        summary="Configuração de mapeamento espacial conservativo (`MeshMapper`).",
        children=COUPLING_MAPPING_FIELDS,
        example="mapping:\n  mode: one_to_one\n  power_tol: 1.0e-12",
    ),
    "uncertainty_gci": FieldSpec(
        name="uncertainty_gci",
        kind="section",
        summary="Estimativa de incerteza de discretização GCI / Richardson (Vieira et al., 2020).",
        children=COUPLING_GCI_FIELDS,
        example="uncertainty_gci:\n  enabled: true\n  mesh_levels: [6, 12, 24]",
    ),
    "openmc": FieldSpec(
        name="openmc",
        kind="section",
        summary="Parâmetros do adaptador OpenMC.",
        children=COUPLING_OPENMC_FIELDS,
        example="openmc:\n  driver: surrogate\n  max_iterations: 20",
    ),
    "serpent": FieldSpec(
        name="serpent",
        kind="section",
        summary="Parâmetros do adaptador Serpent 2 IFC (tipo 2 regular / tipo 7 célula-a-célula).",
        children=COUPLING_SERPENT_FIELDS,
        example='serpent:\n  ifc_file: core.ifc\n  material_name: water',
    ),
    "precice": FieldSpec(
        name="precice",
        kind="section",
        summary="Parâmetros do adaptador preCICE v3 (OpenFOAM / OFFBEAT out-of-process).",
        children=COUPLING_PRECICE_FIELDS,
        example="precice:\n  scenario: three_way_openfoam_subchannel_offbeat",
    ),
    "fmi": FieldSpec(
        name="fmi",
        kind="section",
        summary="Parâmetros do adaptador FMI 2.0 Co-Simulation.",
        children=COUPLING_FMI_FIELDS,
        example="fmi:\n  inlet_bc_type: enthalpy\n  model_name: PySubchannelFMU",
    ),
}


ALL_OPERATING_FIELDS: dict[str, FieldSpec] = {
    **OPERATING_BUNDLE_FIELDS,
    **{k: v for k, v in OPERATING_CORE_FIELDS.items() if k not in OPERATING_BUNDLE_FIELDS},
}

TOP_LEVEL_SCHEMA: dict[str, FieldSpec] = {
    "preset": FieldSpec(
        name="preset",
        kind="enum",
        summary=(
            "Opcional: herda todas as seções de um arquivo YAML de exemplo em `examples/` "
            "(ou de qualquer caminho `.yaml` do usuário), permitindo sobrescrever parâmetros."
        ),
        choices=list_example_choices_with_files(),
        example="preset: ./meu_caso_base.yaml   # ou bundles/pwr_3x3",
    ),
    "case": FieldSpec(
        name="case",
        kind="section",
        summary="Metadados opcionais de identificação do caso (`name`, `description`, `schema_version`, `is_example`).",
        children=CASE_FIELDS,
        example='case:\n  name: meu_caso\n  description: "Análise PWR"',
    ),
    "initial_condition": FieldSpec(
        name="initial_condition",
        kind="section",
        summary=(
            "Condição inicial opcional (warm-start estacionário ou restart transiente) a partir de "
            "uma pasta `*_RES/` ou arquivo `checkpoint.npz` (com interpolação axial automática)."
        ),
        children=INITIAL_CONDITION_FIELDS,
        example="initial_condition:\n  enabled: true\n  source: ./caso_base_RES\n  allow_axial_interpolation: true",
    ),
    "geometry": FieldSpec(
        name="geometry",
        kind="section",
        summary="Geometria obrigatória da simulação (`type`: `bundle`, `core` ou `psbt`).",
        required_hint="always",
        children=ALL_GEOMETRY_FIELDS,
        example=(
            "geometry:\n"
            "  type: bundle\n"
            "  n_rods: 3\n"
            "  pitch: 12.6 mm\n"
            "  rod_diameter: 9.5 mm\n"
            "  height: 3.66 m\n"
            "  n_z: 24"
        ),
    ),
    "operating": FieldSpec(
        name="operating",
        kind="section",
        summary="Condições de contorno termohidráulicas e distribuição de potência.",
        required_hint="always",
        children=ALL_OPERATING_FIELDS,
        example=(
            "operating:\n"
            "  pressure_out: 15.5 MPa\n"
            "  mass_flux: 3200.0\n"
            "  t_inlet: 296 C\n"
            "  q_rod_avg: 24 kW/m"
        ),
    ),
    "spacer_grids": FieldSpec(
        name="spacer_grids",
        kind="section",
        summary="Grades espaçadoras opcionais (catálogo `preset` ou lista explícita `items`).",
        children=SPACER_GRIDS_FIELDS,
        example="spacer_grids:\n  preset: uniform_mv\n  loss_model: direct",
    ),
    "fluid": FieldSpec(
        name="fluid",
        kind="section",
        summary="Configuração opcional da tabela termodinâmica `FluidTable2D` (IAPWS-IF97, `.npz` ou analítica).",
        children=FLUID_FIELDS,
        example="fluid:\n  source: auto",
    ),
    "fuel": FieldSpec(
        name="fuel",
        kind="section",
        summary="Configuração opcional da condução radial 1D na vareta combustível (UO₂ + gap + Zry-4).",
        children=FUEL_FIELDS,
        example="fuel:\n  enabled: true\n  h_gap: 10000 W/(m^2*K)",
    ),
    "solver": FieldSpec(
        name="solver",
        kind="section",
        summary="Configuração opcional do solver SIMPLE, fechamentos bifásicos e solver linear.",
        children=SOLVER_FIELDS,
        example="solver:\n  two_phase: true\n  void_model: chexal_lellouche\n  chf_model: epri",
    ),
    "limits": FieldSpec(
        name="limits",
        kind="section",
        summary="Limites de projeto opcionais para cálculo de margens de segurança (`PerformanceReport`).",
        children=LIMITS_FIELDS,
        example="limits:\n  dnbr_min: 1.30\n  t_clad_outer_max: 650 K",
    ),
    "outputs": FieldSpec(
        name="outputs",
        kind="section",
        summary="Configuração opcional de arquivos exportados (JSON, CSV e VTK `.vtu`).",
        children=OUTPUTS_FIELDS,
        example="outputs:\n  directory: results\n  summary_json: true\n  vtk: true",
    ),
    "transient": FieldSpec(
        name="transient",
        kind="section",
        summary="Configuração opcional da simulação transiente implícita (`dt > 0`), cinética 0D e calor de decaimento.",
        children=TRANSIENT_FIELDS,
        example="transient:\n  enabled: true\n  t_end: 10 s\n  dt: 0.25 s",
    ),
    "coupling": FieldSpec(
        name="coupling",
        kind="section",
        summary="Configuração opcional de acoplamento multifísico (OpenMC, Serpent IFC, preCICE, FMI 2.0, GCI).",
        children=COUPLING_FIELDS,
        example="coupling:\n  mode: openmc\n  relaxation:\n    scheme: aitken",
    ),
}

ROOT_SPEC = FieldSpec(
    name="root",
    kind="section",
    summary="Arquivo único declarativo de entrada do PySubchannel (estilo OpenMC).",
    children=TOP_LEVEL_SCHEMA,
    example="",
)


def minimal_yaml_snippet(mode: str | None = None) -> str:
    """Retorna o bloco YAML mínimo necessário para rodar o modo informado."""
    key = (mode or "bundle").strip().lower()
    if key == "core":
        return (
            "geometry:\n"
            "  type: core\n"
            "  preset: beavrs_17x17       # ou `minicore` / `custom` com `core_mask`\n"
            "  symmetry: quarter          # `quarter` ou `full`\n"
            "  default_fidelity: lumped_1ch\n"
            "  n_z: 12\n"
            "operating:\n"
            "  pressure_out: 15.5 MPa     # pressão de saída (SI: 15.5e6)\n"
            "  t_inlet: 292.7 C           # temperatura de entrada (SI: 565.85 K)\n"
            "  total_power: 3411 MW       # potência total do núcleo (SI: 3411e6 W)\n"
            "  total_mass_flow: 17400 kg/s"
        )
    if key == "psbt":
        return (
            "geometry:\n"
            "  type: psbt\n"
            "  benchmark: b5              # `s1`, `s2`, `s3`, `s4` ou `b5`\n"
            '  run_id: "5.1121"           # opcional: preenche `operating` automaticamente\n'
            "  n_z: 36"
        )
    return (
        "geometry:\n"
        "  type: bundle               # `bundle`, `core` ou `psbt`\n"
        "  n_rods: 3                  # (ou use `preset: westinghouse_17x17`)\n"
        "  pitch: 12.6 mm             # passo entre varetas (SI: 0.0126)\n"
        "  rod_diameter: 9.5 mm       # diâmetro externo (SI: 0.0095)\n"
        "  height: 3.66 m             # altura ativa aquecida\n"
        "  n_z: 24                    # volumes axiais\n"
        "operating:\n"
        "  pressure_out: 15.5 MPa     # pressão de saída (SI: 15.5e6)\n"
        "  mass_flux: 3200.0          # fluxo mássico G [kg/(m²·s)] (ou `total_mass_flow`)\n"
        "  t_inlet: 296 C             # temperatura de entrada (SI: 569.15 K)\n"
        "  q_rod_avg: 24 kW/m         # potência linear média (ou `total_power`)"
    )


def get_field_spec(path: str | None) -> FieldSpec | None:
    """Resolve um caminho pontilhado (ex.: `solver.void_model`, `geometry.nozzles.upper.spider`) no schema."""
    if path is None or not path.strip():
        return ROOT_SPEC
    parts = [p.strip() for p in path.strip().split(".") if p.strip()]
    node: FieldSpec = ROOT_SPEC
    for part in parts:
        # Suporta notação `spacer_grids.items[0].k_loss` ou `spacer_grids.items.k_loss`
        clean = part.split("[", 1)[0]
        if node.children and clean in node.children:
            node = node.children[clean]
        else:
            return None
    return node


def describe_schema(path: str | None = None) -> str:
    """Retorna a documentação formatada estilo 'banana' para qualquer seção ou variável."""
    spec = get_field_spec(path)
    if spec is None:
        parts = [p.strip() for p in (path or "").split(".") if p.strip()]
        parent_path = ".".join(parts[:-1])
        parent = get_field_spec(parent_path)
        valid_children = list(parent.children.keys()) if (parent and parent.children) else list(TOP_LEVEL_SCHEMA.keys())
        sugg = suggest_closest(parts[-1] if parts else "", valid_children)
        lines = [
            f"Ops! Isso não está certo — caminho desconhecido no schema: `{path}`.",
        ]
        if sugg:
            lines.append(f"  Sugestão: {sugg}")
        lines.append("  Esperamos por algo assim:")
        target = parent if (parent and parent.children) else ROOT_SPEC
        for line in format_field_expectation(target):
            lines.append(f"  {line}")
        return "\n".join(lines)

    title = f"`{path}`" if path and path.strip() else "Arquivo de Entrada PySubchannel (raiz)"
    lines = [
        f"=== Schema PySubchannel — {title} ===",
        f"O que é : {spec.summary}",
        "Esperamos por algo assim:",
        *format_field_expectation(spec),
    ]
    if spec.example:
        lines.append("Exemplo :")
        for el in spec.example.splitlines():
            lines.append(f"  {el}")
    if not path or not path.strip():
        lines.append("")
        lines.append("Mínimo necessário para rodar (modo `bundle`):")
        lines.append(minimal_yaml_snippet("bundle"))
    return "\n".join(lines)


def unknown_keys_issues(
    mapping: Mapping[str, Any],
    allowed: Mapping[str, FieldSpec],
    section_path: str,
    line_map: Mapping[str, int],
) -> list[InputIssue]:
    """Gera `InputIssue` estilo banana para chaves desconhecidas ou `banana:` dentro de uma seção."""
    issues: list[InputIssue] = []
    allowed_names = list(allowed.keys())
    section_spec = FieldSpec(
        name=section_path or "root",
        kind="section",
        summary=f"Seção `{section_path}`" if section_path else "Raiz do arquivo de entrada",
        children=dict(allowed),
        example="",
    )
    expected_all = format_field_expectation(section_spec)

    for raw_key in mapping:
        key = str(raw_key)
        if key in allowed:
            continue
        full_path = f"{section_path}.{key}" if section_path else key
        line_no = line_map.get(full_path, line_map.get(section_path))
        banana = is_banana_token(key)
        reason = (
            "Consulta 'banana' de chaves válidas nesta seção."
            if banana
            else f"Chave desconhecida `{key}` em `{section_path or 'raiz'}`."
        )
        issues.append(
            InputIssue(
                path=full_path,
                received=key,
                reason=reason,
                summary=f"Chaves reconhecidas nesta seção ({len(allowed_names)} disponíveis).",
                expected_lines=expected_all,
                suggestion=suggest_closest(key, allowed_names),
                line=line_no,
                is_banana=banana,
            )
        )
    return issues
