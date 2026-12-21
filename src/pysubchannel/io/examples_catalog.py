"""Catálogo temático de exemplos YAML autocontidos (`examples/`) e proteção `is_example`.

Na versão `v0.5.3`, os antigos presets em `src/pysubchannel/io/presets/` foram
unificados em `examples/` (organizados em subpastas temáticas). Todos os arquivos
de exemplo são YAML legíveis, autocontidos e protegidos contra sobrescrita direta
via flag `case.is_example: true` (ou diretiva de comentário
`# pysubchannel-example: true` para templates de bancos sem seção `case:`) e/ou
localização dentro de `examples/`.
"""

from __future__ import annotations

import copy
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DB_TEMPLATES_DIR: Path = Path(__file__).resolve().parent.parent / "data" / "templates"

_EXAMPLE_COMMENT_RE = re.compile(
    r"^\s*#\s*@?pysubchannel-example\s*:\s*(true|yes|1)\s*$",
    re.IGNORECASE,
)
_EXAMPLE_COMMENT_ANY_RE = re.compile(
    r"^\s*#\s*@?pysubchannel-example\s*:\s*(?:true|false|yes|no|1|0)\s*$",
    re.IGNORECASE,
)
_HEADER_SCAN_LINES = 15

# Taxonomia temática oficial de `examples/` (ordem exibida na GUI e CLI)
EXAMPLE_THEMES: tuple[tuple[str, str, str], ...] = (
    ("bundles", "Feixes & Elementos PWR", "Feixes didáticos e elementos completos 16×16 / 17×17"),
    (
        "grids_and_materials",
        "Grades & Materiais",
        "Grades Anexo A (Santos 2012), materiais ATF e templates YAML de bancos",
    ),
    (
        "full_core",
        "Núcleo Completo & SMR",
        "Núcleos multi-escala (BEAVRS, mini-núcleo, heterogêneo, NuScale, SMR customizado)",
    ),
    (
        "transients",
        "Transientes (Pré-CHF)",
        "LOFA, SCRAM + decaimento ANS-5.1, RIA cinética 0D, rampas, despressurização e PSBT 7T",
    ),
    ("benchmarks_psbt", "Benchmarks PSBT", "Validação OECD/NEA PSBT (Subcanal S1 e Feixe B5)"),
    (
        "optimization_dakota",
        "Otimização & Dakota",
        "Estudos paramétricos e decks Dakota para otimização de grades espaçadoras",
    ),
    (
        "multiphysics_coupling",
        "Acoplamento Multifísico",
        "OpenMC/Serpent, preCICE 2/3/4-way, FMI 2.0 Co-Sim e incerteza GCI",
    ),
)

_THEME_META: dict[str, tuple[str, str]] = {k: (lbl, desc) for k, lbl, desc in EXAMPLE_THEMES}

# Aliases de compatibilidade para scripts externos e `preset:` legados
_COMPAT_ALIASES: dict[str, str] = {
    "bundle": "bundles/pwr_3x3.yaml",
    "pwr_3x3": "bundles/pwr_3x3.yaml",
    "westinghouse_17x17": "bundles/westinghouse_17x17.yaml",
    "pwr_17x17_westinghouse": "bundles/westinghouse_17x17.yaml",
    "kwu_16x16": "bundles/kwu_16x16_angra2.yaml",
    "pwr_16x16_kwu": "bundles/kwu_16x16_angra2.yaml",
    "westinghouse_16x16": "bundles/westinghouse_16x16_angra1_16std.yaml",
    "pwr_16x16_westinghouse": "bundles/westinghouse_16x16_angra1_16std.yaml",
    "angra1_16std": "bundles/westinghouse_16x16_angra1_16std.yaml",
    "16std": "bundles/westinghouse_16x16_angra1_16std.yaml",
    "westinghouse_16x16_ngf": "bundles/westinghouse_16x16_angra1_16ngf.yaml",
    "pwr_16x16_angra1_ngf": "bundles/westinghouse_16x16_angra1_16ngf.yaml",
    "angra1_16ngf": "bundles/westinghouse_16x16_angra1_16ngf.yaml",
    "16ngf": "bundles/westinghouse_16x16_angra1_16ngf.yaml",
    "pwr_custom": "bundles/pwr_custom_bundle.yaml",
    "grade_detalhada_materiais": "grids_and_materials/grade_anexo_a_materiais_atf.yaml",
    "grid_materials": "grids_and_materials/grade_anexo_a_materiais_atf.yaml",
    "santos2012_grid": "grids_and_materials/grade_anexo_a_materiais_atf.yaml",
    "grade_anexo_a": "grids_and_materials/grade_anexo_a_materiais_atf.yaml",
    "atf_grid": "grids_and_materials/grade_anexo_a_materiais_atf.yaml",
    "santos_2012_cdtn_5x5": "grids_and_materials/santos_2012_cdtn_5x5.yaml",
    "core_beavrs_17x17": "full_core/core_beavrs_quarter_zooming.yaml",
    "core_beavrs": "full_core/core_beavrs_quarter_zooming.yaml",
    "beavrs_17x17": "full_core/core_beavrs_quarter_zooming.yaml",
    "core_minicore_3x3": "full_core/core_minicore_3x3_zooming.yaml",
    "core_minicore": "full_core/core_minicore_3x3_zooming.yaml",
    "minicore": "full_core/core_minicore_3x3_zooming.yaml",
    "core_nuscale": "full_core/core_nuscale_smr.yaml",
    "nuscale": "full_core/core_nuscale_smr.yaml",
    "nuscale_smr": "full_core/core_nuscale_smr.yaml",
    "npm160": "full_core/core_nuscale_smr.yaml",
    "core_heterogeneous_mixed": "full_core/core_heterogeneous_mixed.yaml",
    "heterogeneous_mixed": "full_core/core_heterogeneous_mixed.yaml",
    "heterogeneous_core": "full_core/core_heterogeneous_mixed.yaml",
    "mixed_core": "full_core/core_heterogeneous_mixed.yaml",
    "anomalous_fuel": "full_core/core_heterogeneous_mixed.yaml",
    "core_custom_reactor": "full_core/core_custom_reactor_7x7.yaml",
    "custom_reactor": "full_core/core_custom_reactor_7x7.yaml",
    "reator_customizado": "full_core/core_custom_reactor_7x7.yaml",
    "psbt_b5_51121": "benchmarks_psbt/psbt_b5_51121.yaml",
    "psbt_b5": "benchmarks_psbt/psbt_b5_51121.yaml",
    "psbt_s1_12223": "benchmarks_psbt/psbt_s1_12223.yaml",
    "psbt_s1": "benchmarks_psbt/psbt_s1_12223.yaml",
    "transiente_lofa_pwr3x3": "transients/transient_lofa_pwr3x3.yaml",
    "transiente_scram_decaimento": "transients/transient_scram_decay.yaml",
    "transiente_ria_cinetica": "transients/transient_ria_kinetics.yaml",
    "transiente_psbt_7t_dp": "transients/transient_psbt_7t_dp.yaml",
    "acoplamento_multifisico_demo": "multiphysics_coupling/multiphysics_coupling_demo.yaml",
    "test_case_2a": "multiphysics_coupling/test_case_2a_5x5_openmc.yaml",
    "test_case_2a_5x5": "multiphysics_coupling/test_case_2a_5x5_openmc.yaml",
}


@dataclass(frozen=True)
class DbTemplateInfo:
    """Metadados de um template YAML para bancos de dados customizados (materiais ou grades)."""

    name: str
    filename: str
    kind: str  # "materials_db" ou "grids_db"
    description: str
    aliases: tuple[str, ...] = ()

    @property
    def path(self) -> Path:
        return DB_TEMPLATES_DIR / self.filename


@dataclass(frozen=True)
class ExampleEntry:
    """Metadados de um arquivo YAML de exemplo em `examples/<tema>/`."""

    id: str  # ex.: "bundles/pwr_3x3"
    name: str  # stem do arquivo
    theme: str
    theme_label: str
    path: Path
    rel_path: str  # ex.: "examples/bundles/pwr_3x3.yaml"
    mode: str  # "bundle" | "core" | "psbt" | "materials_db" | "grids_db" | "optimization"
    kind: str  # "simulation" | "materials_db" | "grids_db" | "optimization"
    is_transient: bool
    description: str


_DB_TEMPLATES: tuple[DbTemplateInfo, ...] = (
    DbTemplateInfo(
        name="materials_db",
        filename="materials_custom_template.yaml",
        kind="materials_db",
        description=(
            "Template de banco YAML customizado de materiais sólidos (leis Fink/Maxwell-Eucken, "
            "polinomial, tabulada e constante + presets de vareta)"
        ),
        aliases=("materials", "materiais", "custom_materials", "propriedades"),
    ),
    DbTemplateInfo(
        name="grids_db",
        filename="spacer_grids_custom_template.yaml",
        kind="grids_db",
        description=(
            "Template de banco YAML customizado de grades espaçadoras (Tabela A.1 de arrasto, "
            "espessura/perfis Anexo A Santos 2012, decaimento pós-grade e bancos axiais)"
        ),
        aliases=("grids", "spacer_grids", "grades", "custom_grids"),
    ),
)
_DB_TEMPLATES_BY_NAME: dict[str, DbTemplateInfo] = {t.name: t for t in _DB_TEMPLATES}
_DB_ALIAS_TO_CANONICAL: dict[str, str] = {}
for _t in _DB_TEMPLATES:
    _DB_ALIAS_TO_CANONICAL[_t.name.lower()] = _t.name
    for _al in _t.aliases:
        _DB_ALIAS_TO_CANONICAL[_al.lower()] = _t.name


def get_examples_root() -> Path:
    """Resolve o diretório raiz `examples/` (env var, repo editável, cwd ou wheel)."""
    env_dir = os.environ.get("PYSUBCHANNEL_EXAMPLES_DIR", "").strip()
    if env_dir:
        p = Path(env_dir).expanduser().resolve()
        if p.is_dir():
            return p

    repo_cand = (Path(__file__).resolve().parents[3] / "examples").resolve()
    if repo_cand.is_dir():
        return repo_cand

    cwd_cand = (Path.cwd() / "examples").resolve()
    if cwd_cand.is_dir():
        return cwd_cand

    # Fallback para shared-data instalado via wheel (sys.prefix/share/pysubchannel/examples)
    import sys

    wheel_cand = (Path(sys.prefix) / "share" / "pysubchannel" / "examples").resolve()
    if wheel_cand.is_dir():
        return wheel_cand

    return repo_cand


def _inspect_example_yaml(path: Path, theme: str) -> ExampleEntry:
    text = path.read_text(encoding="utf-8")
    raw: Any = None
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError:
        raw = None

    desc = ""
    mode = "bundle"
    kind = "simulation"
    is_transient = False

    if isinstance(raw, Mapping):
        case_d = raw.get("case")
        if isinstance(case_d, Mapping) and case_d.get("description"):
            desc = str(case_d["description"]).strip()

        if "geometry" not in raw:
            if "materials" in raw or "fuel_rod_presets" in raw:
                mode = "materials_db"
                kind = "materials_db"
                if not desc:
                    desc = "Template YAML de banco customizado de materiais sólidos."
            elif any(k in raw for k in ("drag_coefficients", "grid_templates", "grid_banks")):
                mode = "grids_db"
                kind = "grids_db"
                if not desc:
                    desc = "Template YAML de banco customizado de grades espaçadoras."
            elif "variables" in raw and ("responses" in raw or "objectives" in raw):
                mode = "optimization"
                kind = "optimization"
                if not desc:
                    desc = "Especificação de estudo de otimização paramétrica / Dakota."
        else:
            geom_d = raw.get("geometry")
            if isinstance(geom_d, Mapping):
                gtype = str(geom_d.get("type", "bundle")).strip().lower()
                if gtype in ("bundle", "core", "psbt"):
                    mode = gtype
            tr_d = raw.get("transient")
            if isinstance(tr_d, Mapping) and bool(tr_d.get("enabled", False)):
                is_transient = True

    if not desc:
        desc = f"Arquivo de exemplo em examples/{theme}/{path.name}."

    theme_label = _THEME_META.get(theme, (theme.replace("_", " ").title(), ""))[0]
    return ExampleEntry(
        id=f"{theme}/{path.stem}",
        name=path.stem,
        theme=theme,
        theme_label=theme_label,
        path=path.resolve(),
        rel_path=f"examples/{theme}/{path.name}",
        mode=mode,
        kind=kind,
        is_transient=is_transient,
        description=desc,
    )


def list_examples(*, theme: str | None = None) -> list[ExampleEntry]:
    """Lista todos os arquivos YAML de exemplo em `examples/<tema>/`."""
    root = get_examples_root()
    if not root.is_dir():
        return []

    theme_order = [t[0] for t in EXAMPLE_THEMES]
    discovered: list[str] = []
    if theme is not None:
        discovered = [theme]
    else:
        for t in theme_order:
            if (root / t).is_dir():
                discovered.append(t)
        for child in sorted(root.iterdir()):
            if (
                child.is_dir()
                and child.name not in discovered
                and child.name != "scripts"
                and not child.name.startswith(".")
            ):
                discovered.append(child.name)

    entries: list[ExampleEntry] = []
    for tname in discovered:
        tdir = root / tname
        if not tdir.is_dir():
            continue
        for ypath in sorted(tdir.glob("*.yaml")):
            entries.append(_inspect_example_yaml(ypath, tname))
    return entries


def list_examples_by_theme() -> list[dict[str, Any]]:
    """Retorna catálogo agrupado por tema (pronto para serialização JSON na GUI/CLI)."""
    all_entries = list_examples()
    by_theme: dict[str, list[ExampleEntry]] = {}
    for entry in all_entries:
        by_theme.setdefault(entry.theme, []).append(entry)

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tkey, tlabel, tdesc in EXAMPLE_THEMES:
        items = by_theme.get(tkey, [])
        if not items:
            continue
        seen.add(tkey)
        out.append(
            {
                "theme": tkey,
                "label": tlabel,
                "description": tdesc,
                "items": [
                    {
                        "id": e.id,
                        "name": e.name,
                        "theme": e.theme,
                        "theme_label": e.theme_label,
                        "path": str(e.path),
                        "rel_path": e.rel_path,
                        "mode": e.mode,
                        "kind": e.kind,
                        "is_transient": e.is_transient,
                        "description": e.description,
                    }
                    for e in items
                ],
            }
        )

    for tkey, items in sorted(by_theme.items()):
        if tkey in seen:
            continue
        out.append(
            {
                "theme": tkey,
                "label": tkey.replace("_", " ").title(),
                "description": "",
                "items": [
                    {
                        "id": e.id,
                        "name": e.name,
                        "theme": e.theme,
                        "theme_label": e.theme_label,
                        "path": str(e.path),
                        "rel_path": e.rel_path,
                        "mode": e.mode,
                        "kind": e.kind,
                        "is_transient": e.is_transient,
                        "description": e.description,
                    }
                    for e in items
                ],
            }
        )
    return out


def list_db_templates() -> dict[str, DbTemplateInfo]:
    """Retorna os templates YAML de bancos de dados customizados (`materials_db`, `grids_db`)."""
    return dict(_DB_TEMPLATES_BY_NAME)


def resolve_db_template_path(name: str) -> Path | None:
    """Resolve um nome ou alias de template de banco de dados YAML customizado."""
    key = name.strip().lower()
    if not key:
        return None
    canonical = _DB_ALIAS_TO_CANONICAL.get(key)
    if canonical is None:
        return None
    path = _DB_TEMPLATES_BY_NAME[canonical].path
    return path if path.is_file() else None


def read_db_template_text(name: str) -> tuple[str, Path]:
    """Lê o texto YAML comentado de um template de banco de dados (`materials_db` ou `grids_db`)."""
    path = resolve_db_template_path(name)
    if path is None or not path.is_file():
        raise FileNotFoundError(f"Template de banco de dados não encontrado: {name!r}")
    return path.read_text(encoding="utf-8"), path


def resolve_example_path(
    name_or_path: str,
    *,
    base_dir: Path | None = None,
) -> Path | None:
    """Resolve um caminho `.yaml`, ID temático (`bundles/pwr_3x3`), stem ou alias legado."""
    key = name_or_path.strip()
    if not key:
        return None

    # 1. Caminho direto (relativo a `base_dir` ou absoluto)
    cand = Path(key)
    if not cand.is_absolute() and base_dir is not None:
        rel_cand = (base_dir / cand).resolve()
        if rel_cand.is_file():
            return rel_cand
    if cand.is_file():
        return cand.resolve()

    root = get_examples_root()
    norm = key.replace("\\", "/").lstrip("./")
    if norm.startswith("examples/"):
        norm = norm.removeprefix("examples/")

    # 2. ID temático direto dentro de `examples/` (com ou sem `.yaml`)
    for rel in (norm, f"{norm}.yaml" if not norm.lower().endswith((".yaml", ".yml")) else norm):
        ecand = (root / rel).resolve()
        if ecand.is_file() and root.resolve() in ecand.parents:
            return ecand

    # 3. Alias de compatibilidade
    alias_rel = _COMPAT_ALIASES.get(key.lower())
    if alias_rel is not None:
        acand = (root / alias_rel).resolve()
        if acand.is_file():
            return acand

    # 4. Stem exato em qualquer subpasta temática de `examples/`
    low_stem = Path(norm).stem.lower()
    for entry in list_examples():
        if entry.name.lower() == low_stem or entry.id.lower() == norm.lower():
            return entry.path
    return None


def read_example_text(
    name_or_path: str,
    *,
    base_dir: Path | None = None,
) -> tuple[str, Path]:
    """Lê o conteúdo YAML comentado de um arquivo de exemplo ou caminho informado."""
    path = resolve_example_path(name_or_path, base_dir=base_dir)
    if path is None or not path.is_file():
        raise FileNotFoundError(f"Exemplo não encontrado: {name_or_path!r}")
    return path.read_text(encoding="utf-8"), path


def list_example_choices_with_files() -> dict[str, str]:
    """Retorna `{id_temático: descrição [arquivo: examples/...]}` para mensagens 'banana' e CLI."""
    return {
        e.id: f"{e.description} [arquivo: {e.rel_path}]"
        for e in list_examples()
        if e.kind == "simulation"
    }


def list_template_names_map() -> dict[str, str]:
    """Retorna mapa `{nome_template: descrição}` compatível com `pysubchannel init`."""
    out: dict[str, str] = {}
    for e in list_examples():
        if e.kind == "simulation":
            out[e.id] = f"{e.description} [{e.rel_path}]"
    for t in _DB_TEMPLATES:
        alias_part = f" (aliases: {', '.join(t.aliases)})" if t.aliases else ""
        out[t.name] = f"{t.description}{alias_part} [data/templates/{t.filename}]"
    return out


# ==================== PROTEÇÃO CONTRA SOBRESCRITA DE EXEMPLOS ====================


def is_path_inside_examples(path: Path | None) -> bool:
    """Retorna `True` se `path` estiver localizado dentro da pasta oficial `examples/`."""
    if path is None:
        return False
    try:
        resolved = path.resolve()
        root = get_examples_root().resolve()
        return resolved == root or root in resolved.parents
    except OSError:
        return False


def is_example_file(yaml_text: str, path: Path | None = None) -> bool:
    """Determina se um arquivo é um exemplo protegido contra sobrescrita direta.

    Retorna `True` se qualquer condição for satisfeita:
      1. `path` está dentro do diretório oficial `examples/`.
      2. As primeiras 15 linhas contêm `# pysubchannel-example: true` (útil para bancos/templates).
      3. O documento YAML define `case.is_example: true`.
    """
    if is_path_inside_examples(path):
        return True

    if yaml_text:
        lines = yaml_text.splitlines()[:_HEADER_SCAN_LINES]
        if any(_EXAMPLE_COMMENT_RE.match(ln) for ln in lines):
            return True
        try:
            raw = yaml.safe_load(yaml_text)
        except yaml.YAMLError:
            return False
        if isinstance(raw, Mapping):
            case_d = raw.get("case")
            if isinstance(case_d, Mapping) and bool(case_d.get("is_example", False)):
                return True
    return False


def strip_example_flag_from_yaml(
    yaml_text: str,
    *,
    keep_as_example: bool = False,
) -> str:
    """Remove ou define o flag de proteção `is_example` preservando comentários e layout."""
    lines = yaml_text.splitlines(keepends=True)
    had_trailing_nl = yaml_text.endswith("\n")

    if not keep_as_example:
        out_lines: list[str] = []
        in_case_block = False
        case_indent = -1
        for line in lines:
            stripped = line.strip()
            if _EXAMPLE_COMMENT_ANY_RE.match(stripped):
                continue
            indent = len(line) - len(line.lstrip(" "))
            if re.match(r"^case\s*:\s*(#.*)?$", line):
                in_case_block = True
                case_indent = indent
                out_lines.append(line)
                continue
            if in_case_block:
                if stripped and not stripped.startswith("#") and indent <= case_indent:
                    in_case_block = False
                elif re.match(r"^\s+is_example\s*:", line):
                    continue
            out_lines.append(line)
        result = "".join(out_lines)
        if had_trailing_nl and result and not result.endswith("\n"):
            result += "\n"
        return result

    # keep_as_example=True: garante proteção explícita no cabeçalho
    try:
        raw = yaml.safe_load(yaml_text)
    except yaml.YAMLError:
        raw = None

    has_case_section = isinstance(raw, Mapping) and isinstance(raw.get("case"), Mapping)
    if has_case_section:
        if any(re.match(r"^\s+is_example\s*:", ln) for ln in lines):
            out_lines = [
                re.sub(r"(^\s+is_example\s*:\s*).*$", r"\1true", ln.rstrip("\r\n")) + ("\n" if ln.endswith("\n") else "")
                for ln in lines
            ]
            return "".join(out_lines)
        out_lines = []
        inserted = False
        for ln in lines:
            out_lines.append(ln)
            if not inserted and re.match(r"^case\s*:\s*(#.*)?$", ln):
                out_lines.append("  is_example: true\n")
                inserted = True
        return "".join(out_lines)

    # Arquivo sem seção `case:` (ex.: template de banco): adiciona diretiva de comentário no topo
    if any(_EXAMPLE_COMMENT_RE.match(ln.strip()) for ln in lines[:_HEADER_SCAN_LINES]):
        return yaml_text
    cleaned = [ln for ln in lines if not _EXAMPLE_COMMENT_ANY_RE.match(ln.strip())]
    return "# pysubchannel-example: true\n" + "".join(cleaned)


# ==================== HERANÇA OPCIONAL DE ARQUIVO BASE (`preset:`) ====================


def deep_merge_input_dicts(
    base: Mapping[str, Any],
    override: Mapping[str, Any],
) -> dict[str, Any]:
    """Mescla recursivamente um arquivo YAML base com os overrides do usuário."""
    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for k, v in override.items():
        if k == "preset":
            continue
        if isinstance(v, Mapping) and isinstance(merged.get(k), Mapping):
            sub = deep_merge_input_dicts(merged[k], v)
            if k == "operating":
                if "total_power" in v and "q_rod_avg" not in v:
                    sub.pop("q_rod_avg", None)
                elif "q_rod_avg" in v and "total_power" not in v:
                    sub.pop("total_power", None)
                if "total_mass_flow" in v and "mass_flux" not in v:
                    sub.pop("mass_flux", None)
                elif "mass_flux" in v and "total_mass_flow" not in v:
                    sub.pop("total_mass_flow", None)
            elif k == "spacer_grids":
                if "preset" in v and "items" not in v:
                    sub.pop("items", None)
                elif "items" in v and "preset" not in v:
                    sub.pop("preset", None)
            elif k == "geometry":
                if (
                    "guide_tube_arrangement" in v
                    and str(v["guide_tube_arrangement"]).strip().lower() != "custom"
                ):
                    if "guide_tube_positions" not in v:
                        sub.pop("guide_tube_positions", None)
            # Não herda automaticamente flag is_example do arquivo base ao customizar um caso
            if k == "case" and "is_example" not in v:
                sub.pop("is_example", None)
            merged[k] = sub
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def load_base_input_mapping(
    name_or_path: str,
    *,
    base_dir: Path | None = None,
    _seen: frozenset[Path] = frozenset(),
) -> tuple[dict[str, Any], Path]:
    """Carrega e resolve recursivamente (sem ciclos) o dicionário YAML de um arquivo base ou exemplo."""
    text, path = read_example_text(name_or_path, base_dir=base_dir)
    resolved = path.resolve()
    if resolved in _seen:
        raise ValueError(f"Referência circular detectada entre arquivos YAML envolvendo '{resolved}'.")
    raw = yaml.safe_load(text)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Arquivo base inválido '{resolved}': esperado mapeamento YAML.")

    data = dict(raw)
    if "preset" in data and data["preset"] is not None:
        parent_ref = str(data["preset"])
        parent_data, _ = load_base_input_mapping(
            parent_ref,
            base_dir=resolved.parent,
            _seen=_seen | {resolved},
        )
        data = deep_merge_input_dicts(parent_data, data)
    return data, resolved
