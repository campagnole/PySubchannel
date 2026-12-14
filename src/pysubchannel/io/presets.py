"""Catálogo de presets oficiais baseados em arquivos YAML legíveis (`src/pysubchannel/io/presets/`).

Todos os presets do PySubchannel existem como arquivos `.yaml` reais, autocontidos,
comentados e imediatamente executáveis. Tanto a CLI (`pysubchannel init`,
`pysubchannel presets`) quanto a herança `preset: ...` nos arquivos de entrada
leem diretamente desses arquivos legíveis (ou de arquivos `.yaml` do próprio usuário).
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PRESETS_DIR: Path = Path(__file__).resolve().parent / "presets"
DB_TEMPLATES_DIR: Path = Path(__file__).resolve().parent.parent / "data" / "templates"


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
class PresetInfo:
    """Metadados de um arquivo YAML de preset oficial."""

    name: str
    filename: str
    mode: str  # "bundle", "core" ou "psbt"
    description: str
    aliases: tuple[str, ...] = ()

    @property
    def path(self) -> Path:
        return PRESETS_DIR / self.filename


_OFFICIAL_PRESETS: tuple[PresetInfo, ...] = (
    PresetInfo(
        name="pwr_3x3",
        filename="pwr_3x3.yaml",
        mode="bundle",
        description="Feixe PWR 3×3 didático bifásico com vareta central quente (+50%) e 5 grades MV",
        aliases=("bundle",),
    ),
    PresetInfo(
        name="grade_detalhada_materiais",
        filename="grade_detalhada_materiais.yaml",
        mode="bundle",
        description=(
            "Template completo: grade Anexo A (Santos 2012, chun_oh_in + Yang-Chung 2 escalas) "
            "e materiais modulares da vareta (U3Si2 + FeCrAl)"
        ),
        aliases=("grid_materials", "santos2012_grid", "grade_anexo_a", "atf_grid"),
    ),
    PresetInfo(
        name="westinghouse_17x17",
        filename="westinghouse_17x17.yaml",
        mode="bundle",
        description="Elemento Westinghouse 17×17 completo (264 varetas, 25 tubos guias explícitos, 11 grades)",
    ),
    PresetInfo(
        name="kwu_16x16",
        filename="kwu_16x16.yaml",
        mode="bundle",
        description="Elemento Siemens/KWU 16×16-20 Angra 2 (236 varetas, 20 tubos guias explícitos, 9 grades)",
    ),
    PresetInfo(
        name="westinghouse_16x16",
        filename="westinghouse_16x16.yaml",
        mode="bundle",
        description="Elemento Westinghouse 16×16-21 16STD Angra 1 original (235 varetas D=9,50 mm Zry-4, 21 tubos)",
        aliases=("angra1_16std", "16std"),
    ),
    PresetInfo(
        name="westinghouse_16x16_ngf",
        filename="westinghouse_16x16_ngf.yaml",
        mode="bundle",
        description="Elemento avançado Westinghouse/INB 16×16-21 16NGF Angra 1 (235 varetas D=9,144 mm ZIRLO, 21 tubos, IFMs)",
        aliases=("angra1_16ngf", "16ngf"),
    ),
    PresetInfo(
        name="core_beavrs_17x17",
        filename="core_beavrs_17x17.yaml",
        mode="core",
        description="Núcleo 1/4 BEAVRS 17×17 (mapa 15×15 com 193 elem., Zooming 2-way, bocais, bloqueio e aranha)",
        aliases=("core_beavrs", "beavrs_17x17"),
    ),
    PresetInfo(
        name="core_minicore_3x3",
        filename="core_minicore_3x3.yaml",
        mode="core",
        description="Mini-núcleo 3×3 PWR (VERA Prob. 4) com elemento central pino-a-pino e bocais",
        aliases=("core_minicore", "minicore"),
    ),
    PresetInfo(
        name="core_nuscale",
        filename="core_nuscale.yaml",
        mode="core",
        description="Reator SMR NuScale NPM-160 (37 elem. NuFuel-HTP2 17×17, H=2,0 m, 5 grades, circulação natural)",
        aliases=("nuscale", "nuscale_smr", "npm160"),
    ),
    PresetInfo(
        name="core_heterogeneous_mixed",
        filename="core_heterogeneous_mixed.yaml",
        mode="core",
        description="Núcleo PWR 3×3 heterogêneo (padrão + LTA 9,14 mm/IFM/bocal + anômalo com swelling, bowing e bloqueio axial)",
        aliases=("heterogeneous_mixed", "heterogeneous_core", "mixed_core", "anomalous_fuel"),
    ),
    PresetInfo(
        name="core_custom_reactor",
        filename="core_custom_reactor.yaml",
        mode="core",
        description="Reator SMR/PWR 100% criado do zero (21 elem., 7×7 custom, tubos guias, grades, bocais e aranha)",
        aliases=("custom_reactor", "reator_customizado"),
    ),
    PresetInfo(
        name="psbt_b5_51121",
        filename="psbt_b5_51121.yaml",
        mode="psbt",
        description="Benchmark OECD/NEA PSBT Ex. 2 — Feixe 5×5 B5 (Run 5.1121, 17 grades, α_exp = 0.1791)",
        aliases=("psbt_b5",),
    ),
    PresetInfo(
        name="psbt_s1_12223",
        filename="psbt_s1_12223.yaml",
        mode="psbt",
        description="Benchmark OECD/NEA PSBT Ex. 1 — Subcanal central S1 (Run 1.2223, α_exp = 0.311)",
        aliases=("psbt_s1",),
    ),
)

_PRESETS_BY_NAME: dict[str, PresetInfo] = {p.name: p for p in _OFFICIAL_PRESETS}
_ALIAS_TO_CANONICAL: dict[str, str] = {}
for _p in _OFFICIAL_PRESETS:
    _ALIAS_TO_CANONICAL[_p.name.lower()] = _p.name
    for _al in _p.aliases:
        _ALIAS_TO_CANONICAL[_al.lower()] = _p.name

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


def list_presets() -> dict[str, PresetInfo]:
    """Retorna todos os presets oficiais mapeados por nome canônico."""
    return dict(_PRESETS_BY_NAME)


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


def list_preset_choices_with_files() -> dict[str, str]:
    """Retorna `{nome: descrição + arquivo .yaml}` para mensagens 'banana' e CLI."""
    return {
        p.name: f"{p.description} [arquivo: io/presets/{p.filename}]"
        for p in _OFFICIAL_PRESETS
    }


def list_template_names_map() -> dict[str, str]:
    """Retorna mapa amigável `{nome_template: descrição}` compatível com `pysubchannel init`."""
    out: dict[str, str] = {}
    for p in _OFFICIAL_PRESETS:
        alias_part = f" (aliases: {', '.join(p.aliases)})" if p.aliases else ""
        out[p.name] = f"{p.description}{alias_part} [io/presets/{p.filename}]"
    for t in _DB_TEMPLATES:
        alias_part = f" (aliases: {', '.join(t.aliases)})" if t.aliases else ""
        out[t.name] = f"{t.description}{alias_part} [data/templates/{t.filename}]"
    return out


def resolve_preset_path(
    name_or_path: str,
    *,
    base_dir: Path | None = None,
) -> Path | None:
    """Resolve um nome de preset oficial (ou alias) ou um caminho de arquivo `.yaml`."""
    key = name_or_path.strip()
    if not key:
        return None
    canonical = _ALIAS_TO_CANONICAL.get(key.lower())
    if canonical is not None:
        return _PRESETS_BY_NAME[canonical].path

    # Permite referenciar diretamente qualquer arquivo .yaml/.yml/.json do usuário
    candidate = Path(key)
    if not candidate.is_absolute() and base_dir is not None:
        rel_cand = (base_dir / candidate).resolve()
        if rel_cand.is_file():
            return rel_cand
    if candidate.is_file():
        return candidate.resolve()
    return None


def read_preset_text(name_or_path: str, *, base_dir: Path | None = None) -> tuple[str, Path]:
    """Lê o texto YAML legível e comentado do preset oficial ou caminho informado."""
    path = resolve_preset_path(name_or_path, base_dir=base_dir)
    if path is None or not path.is_file():
        raise FileNotFoundError(f"Preset não encontrado: {name_or_path!r}")
    return path.read_text(encoding="utf-8"), path


def deep_merge_input_dicts(
    base: Mapping[str, Any],
    override: Mapping[str, Any],
) -> dict[str, Any]:
    """Mescla recursivamente um preset YAML base com os overrides do usuário.

    Trata chaves mutuamente exclusivas de forma inteligente (ex.: sobrescrever
    `operating.q_rod_avg` com `operating.total_power`, ou `spacer_grids.items`
    com `spacer_grids.preset`) para evitar conflitos artificiais na herança.
    """
    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for k, v in override.items():
        if k == "preset":
            continue
        if isinstance(v, Mapping) and isinstance(merged.get(k), Mapping):
            sub = deep_merge_input_dicts(merged[k], v)
            # Limpeza inteligente de pares mutuamente exclusivos quando o usuário sobrescreve um deles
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
                if "guide_tube_arrangement" in v and str(v["guide_tube_arrangement"]).strip().lower() != "custom":
                    if "guide_tube_positions" not in v:
                        sub.pop("guide_tube_positions", None)
            merged[k] = sub
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def load_preset_mapping(
    name_or_path: str,
    *,
    base_dir: Path | None = None,
    _seen: frozenset[Path] = frozenset(),
) -> tuple[dict[str, Any], Path]:
    """Carrega e resolve recursivamente (sem ciclos) o dicionário YAML de um preset."""
    text, path = read_preset_text(name_or_path, base_dir=base_dir)
    resolved = path.resolve()
    if resolved in _seen:
        raise ValueError(f"Referência circular detectada entre presets envolvendo '{resolved}'.")
    raw = yaml.safe_load(text)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Arquivo de preset inválido '{resolved}': esperado mapeamento YAML.")

    data = dict(raw)
    if "preset" in data and data["preset"] is not None:
        parent_ref = str(data["preset"])
        parent_data, _ = load_preset_mapping(
            parent_ref,
            base_dir=resolved.parent,
            _seen=_seen | {resolved},
        )
        data = deep_merge_input_dicts(parent_data, data)
    return data, resolved
