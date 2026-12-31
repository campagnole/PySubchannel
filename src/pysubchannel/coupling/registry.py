"""Central `CouplingRegistry`, `@register_coupling_adapter`, and `pkgutil` auto-discovery (Ring 3).

Mirrors `pysubchannel.closures.registry` so every external multiphysics code lives in its
own self-contained subpackage under `src/pysubchannel/coupling/<code_name>/` (e.g.,
`openmc/`, `serpent/`, `precice/`, `fmi/`) and is discovered automatically on import.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TypeVar

from pysubchannel.coupling.base import CouplingAdapterMetadata

_T = TypeVar("_T", bound=type[Any])

_CANONICAL_ADAPTER_ORDER: tuple[str, ...] = (
    "openmc",
    "serpent",
    "precice",
    "fmi",
    "four_way",
)


class CouplingRegistry:
    """Central registry for pluggable multiphysics coupling adapters."""

    _adapters: dict[str, CouplingAdapterMetadata] = {}
    _discovered: bool = False

    @classmethod
    def ensure_discovered(cls) -> None:
        """Auto-discover and import all non-underscore subpackages inside `pysubchannel.coupling`."""
        if cls._discovered:
            return
        cls._discovered = True
        pkg_root = Path(__file__).resolve().parent
        for _finder, mod_name, is_pkg in pkgutil.iter_modules(
            [str(pkg_root)], prefix="pysubchannel.coupling."
        ):
            leaf = mod_name.rsplit(".", 1)[-1]
            if leaf.startswith("_") or leaf in ("base", "registry"):
                continue
            if is_pkg:
                importlib.import_module(mod_name)

    @classmethod
    def register(
        cls,
        metadata: CouplingAdapterMetadata,
        *,
        overwrite: bool = False,
    ) -> CouplingAdapterMetadata:
        """Register a `CouplingAdapterMetadata` record under its canonical lowercase `name`."""
        key = metadata.name.strip().lower()
        if not key:
            raise ValueError("Coupling adapter name must be a non-empty string.")
        if key in cls._adapters and not overwrite:
            existing = cls._adapters[key]
            if existing.adapter_cls is metadata.adapter_cls and existing.package == metadata.package:
                return existing
            raise ValueError(
                f"Coupling adapter '{key}' is already registered. "
                "Pass overwrite=True to replace it explicitly."
            )
        norm = CouplingAdapterMetadata(
            name=key,
            display_name=metadata.display_name,
            domain=metadata.domain,
            description=metadata.description,
            package=metadata.package,
            optional_dependencies=tuple(metadata.optional_dependencies),
            out_of_process=bool(metadata.out_of_process),
            ui_enabled_by_default=bool(metadata.ui_enabled_by_default),
            reference=metadata.reference,
            adapter_cls=metadata.adapter_cls,
        )
        cls._adapters[key] = norm
        return norm

    @classmethod
    def unregister(cls, name: str) -> bool:
        """Remove a registered adapter (primarily for deterministic drop-in unit tests)."""
        cls.ensure_discovered()
        key = name.strip().lower()
        if key in cls._adapters:
            del cls._adapters[key]
            return True
        return False

    @classmethod
    def list_adapters(cls) -> tuple[str, ...]:
        """Return canonical registered adapter names (canonical order first)."""
        cls.ensure_discovered()
        ordered: list[str] = [n for n in _CANONICAL_ADAPTER_ORDER if n in cls._adapters]
        for n in sorted(cls._adapters):
            if n not in ordered:
                ordered.append(n)
        return tuple(ordered)

    @classmethod
    def has_adapter(cls, name: str) -> bool:
        cls.ensure_discovered()
        return name.strip().lower() in cls._adapters

    @classmethod
    def get_metadata(cls, name: str | None = None) -> Any:
        """Return a single `CouplingAdapterMetadata` (if `name` is set) or all adapters as a tuple."""
        cls.ensure_discovered()
        if name is None:
            return tuple(cls._adapters[k] for k in cls.list_adapters())
        key = name.strip().lower()
        if key not in cls._adapters:
            avail = list(cls.list_adapters())
            raise ValueError(
                f"Unknown coupling adapter '{name}'. Available adapters: {avail}."
            )
        return cls._adapters[key]

    @classmethod
    def get_choices(cls) -> dict[str, str]:
        """Return `{name: description}` mapping for dynamic YAML/JSON-Schema validation."""
        metas: tuple[CouplingAdapterMetadata, ...] = cls.get_metadata()
        return {m.name: m.description for m in metas}

    @classmethod
    def to_catalog_dict(cls) -> list[dict[str, Any]]:
        """Return a JSON-serializable catalog of all registered coupling adapters."""
        metas: tuple[CouplingAdapterMetadata, ...] = cls.get_metadata()
        return [m.to_dict() for m in metas]


def register_coupling_adapter(
    *,
    name: str,
    display_name: str,
    domain: str,
    description: str,
    package: str,
    optional_dependencies: Sequence[str] = (),
    out_of_process: bool = False,
    ui_enabled_by_default: bool = True,
    reference: str = "",
    overwrite: bool = False,
) -> Callable[[_T], _T]:
    """Class decorator registering a multiphysics coupling adapter in `CouplingRegistry`."""

    def _decorator(cls_obj: _T) -> _T:
        CouplingRegistry.register(
            CouplingAdapterMetadata(
                name=name,
                display_name=display_name,
                domain=domain,
                description=description,
                package=package,
                optional_dependencies=tuple(optional_dependencies),
                out_of_process=out_of_process,
                ui_enabled_by_default=ui_enabled_by_default,
                reference=reference,
                adapter_cls=cls_obj,
            ),
            overwrite=overwrite,
        )
        return cls_obj

    return _decorator
