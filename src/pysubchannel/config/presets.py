"""Reusable Preset Manager for Assembly, Full Core, and Coupling presets (Ring 3).

User presets live under `<workdir>/presets/{assemblies,full_cores,couplings}/`.
Built-in library presets live under `src/pysubchannel/data/presets/{assemblies,full_cores,couplings}/`
and are protected from accidental deletion or overwrite.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml

from pysubchannel.config.schema import (
    AssemblyPresetConfig,
    CouplingPresetConfig,
    FullCorePresetConfig,
)

PresetCategory = Literal["assemblies", "full_cores", "couplings"]
VALID_PRESET_CATEGORIES: tuple[PresetCategory, ...] = ("assemblies", "full_cores", "couplings")

BUILTIN_PRESETS_ROOT: Path = Path(__file__).resolve().parent.parent / "data" / "presets"

_CATEGORY_SINGULAR: dict[str, PresetCategory] = {
    "assembly": "assemblies",
    "assemblies": "assemblies",
    "full_core": "full_cores",
    "full_cores": "full_cores",
    "core": "full_cores",
    "cores": "full_cores",
    "coupling": "couplings",
    "couplings": "couplings",
}


def normalize_preset_category(category: str) -> PresetCategory:
    key = category.strip().lower().replace("-", "_")
    if key not in _CATEGORY_SINGULAR:
        raise ValueError(
            f"Unknown preset category '{category}'. Expected one of {VALID_PRESET_CATEGORIES}."
        )
    return _CATEGORY_SINGULAR[key]


def sanitize_preset_id(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip()).strip("_.")
    if not cleaned:
        raise ValueError(f"Invalid preset name: {name!r}.")
    if cleaned.lower().endswith((".yaml", ".yml")):
        cleaned = Path(cleaned).stem
    return cleaned


def validate_preset_payload(category: PresetCategory, data: Mapping[str, Any]) -> dict[str, Any]:
    """Validate preset data against the corresponding Pydantic schema and return canonical dict."""
    raw = dict(data)
    if category == "assemblies":
        model_a = AssemblyPresetConfig.model_validate(raw)
        return model_a.model_dump(mode="python")
    if category == "full_cores":
        model_c = FullCorePresetConfig.model_validate(raw)
        return model_c.model_dump(mode="python")
    model_cp = CouplingPresetConfig.model_validate(raw)
    return model_cp.model_dump(mode="python")


class PresetManager:
    """Manages user and built-in YAML presets across Assembly, Full Core, and Coupling."""

    def __init__(
        self,
        workdir: str | Path,
        *,
        builtin_dir: str | Path | None = None,
    ) -> None:
        self.workdir = Path(workdir).resolve()
        self.user_root = (self.workdir / "presets").resolve()
        self.builtin_root = (
            Path(builtin_dir).resolve() if builtin_dir is not None else BUILTIN_PRESETS_ROOT.resolve()
        )

    def category_dir(self, category: str, *, builtin: bool = False) -> Path:
        cat = normalize_preset_category(category)
        root = self.builtin_root if builtin else self.user_root
        return root / cat

    def ensure_user_dirs(self) -> None:
        for cat in VALID_PRESET_CATEGORIES:
            (self.user_root / cat).mkdir(parents=True, exist_ok=True)

    def list_presets(self, category: str) -> list[dict[str, Any]]:
        """List all presets (user presets shadow built-in presets of the same ID)."""
        cat = normalize_preset_category(category)
        entries: dict[str, dict[str, Any]] = {}

        for is_builtin in (True, False):
            folder = self.category_dir(cat, builtin=is_builtin)
            if not folder.is_dir():
                continue
            for p in sorted(folder.glob("*.y*ml")):
                if p.suffix.lower() not in (".yaml", ".yml"):
                    continue
                try:
                    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                except Exception:  # noqa: BLE001
                    continue
                if not isinstance(raw, Mapping):
                    continue
                pid = p.stem
                meta: dict[str, Any] = {
                    "id": pid,
                    "name": str(raw.get("name") or pid),
                    "description": str(raw.get("description") or ""),
                    "category": cat,
                    "path": str(p.resolve()),
                    "source": "builtin" if is_builtin else "user",
                    "is_builtin": is_builtin,
                }
                if cat == "assemblies":
                    try:
                        assy = AssemblyPresetConfig.model_validate(dict(raw))
                        meta["n_rods"] = assy.n_rods
                        meta["total_axial_length_m"] = round(assy.total_axial_length_m, 6)
                        meta["active_height_m"] = round(assy.active_height_m, 6)
                        meta["lateral_width_m"] = round(assy.lateral_width_m, 6)
                        meta["coolant_type"] = assy.coolant.coolant_type
                    except Exception:  # noqa: BLE001
                        pass
                elif cat == "couplings":
                    meta["engine"] = str(raw.get("engine") or "openmc")
                entries[pid] = meta

        return sorted(entries.values(), key=lambda x: (x["is_builtin"], x["name"].lower()))

    def resolve_preset_path(
        self,
        category: str,
        name_or_path: str | Path,
        *,
        base_dir: Path | None = None,
    ) -> Path:
        """Resolve a preset reference by direct path, relative path, user ID, or built-in ID."""
        cat = normalize_preset_category(category)
        raw_str = str(name_or_path).strip()
        if not raw_str:
            raise FileNotFoundError(f"Empty preset reference for category '{cat}'.")

        cand = Path(raw_str)
        if cand.is_file():
            return cand.resolve()
        if base_dir is not None and not cand.is_absolute():
            rel_cand = (base_dir / cand).resolve()
            if rel_cand.is_file():
                return rel_cand

        pid = sanitize_preset_id(raw_str)
        for is_builtin in (False, True):
            folder = self.category_dir(cat, builtin=is_builtin)
            for ext in (".yaml", ".yml"):
                fp = folder / f"{pid}{ext}"
                if fp.is_file():
                    return fp.resolve()

        raise FileNotFoundError(
            f"Preset '{name_or_path}' not found in category '{cat}' "
            f"(searched user dir '{self.category_dir(cat, builtin=False)}' and built-in library)."
        )

    def load_preset(
        self,
        category: str,
        name_or_path: str | Path,
        *,
        base_dir: Path | None = None,
    ) -> tuple[dict[str, Any], Path]:
        """Load, validate, and return `(preset_dict, resolved_path)`."""
        cat = normalize_preset_category(category)
        path = self.resolve_preset_path(cat, name_or_path, base_dir=base_dir)
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"Preset file '{path}' must contain a YAML mapping.")
        validated = validate_preset_payload(cat, raw)
        return validated, path

    def load_assembly_preset(
        self,
        name_or_path: str | Path,
        *,
        base_dir: Path | None = None,
    ) -> tuple[AssemblyPresetConfig, Path]:
        data, path = self.load_preset("assemblies", name_or_path, base_dir=base_dir)
        return AssemblyPresetConfig.model_validate(data), path

    def load_full_core_preset(
        self,
        name_or_path: str | Path,
        *,
        base_dir: Path | None = None,
    ) -> tuple[FullCorePresetConfig, Path]:
        data, path = self.load_preset("full_cores", name_or_path, base_dir=base_dir)
        return FullCorePresetConfig.model_validate(data), path

    def load_coupling_preset(
        self,
        name_or_path: str | Path,
        *,
        base_dir: Path | None = None,
    ) -> tuple[CouplingPresetConfig, Path]:
        data, path = self.load_preset("couplings", name_or_path, base_dir=base_dir)
        return CouplingPresetConfig.model_validate(data), path

    def save_preset(
        self,
        category: str,
        name: str,
        data: Mapping[str, Any],
        *,
        overwrite: bool = True,
    ) -> Path:
        """Validate and persist a reusable YAML preset into `<workdir>/presets/<category>/`."""
        cat = normalize_preset_category(category)
        pid = sanitize_preset_id(name)
        payload = dict(data)
        payload.setdefault("name", name.strip() or pid)
        validated = validate_preset_payload(cat, payload)

        folder = self.category_dir(cat, builtin=False)
        folder.mkdir(parents=True, exist_ok=True)
        dst = (folder / f"{pid}.yaml").resolve()
        if dst.exists() and not overwrite:
            raise FileExistsError(f"Preset '{pid}' already exists at '{dst}'.")

        header_comment = (
            f"# PySubchannel {cat[:-1].replace('_', ' ').title()} Preset: {validated.get('name', pid)}\n"
        )
        text = header_comment + yaml.safe_dump(
            validated,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        )
        dst.write_text(text, encoding="utf-8")
        return dst

    def delete_preset(self, category: str, name: str) -> bool:
        """Delete a user preset (built-in presets cannot be deleted)."""
        cat = normalize_preset_category(category)
        pid = sanitize_preset_id(name)
        folder = self.category_dir(cat, builtin=False)
        for ext in (".yaml", ".yml"):
            fp = folder / f"{pid}{ext}"
            if fp.is_file():
                fp.unlink()
                return True
        return False
