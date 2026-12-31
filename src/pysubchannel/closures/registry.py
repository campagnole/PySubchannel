"""Central `ModelRegistry`, `@register_model` decorator, and `pkgutil` auto-discovery (Ring 0B).

Adding any new physical correlation requires creating a single file inside the
corresponding category folder (e.g., `src/pysubchannel/closures/two_phase/my_model.py`)
decorated with `@register_model(...)` and `@njit(cache=True)`. Importing
`pysubchannel.closures` discovers it automatically across:
  - Numba solver kernels (`backends/numba_cpu.py`, `backends/numba_cpu_deformed.py`, `core/fuel.py`)
  - Spacer-grid compilation (`core/grids.py`)
  - YAML / Pydantic validation and JSON Schema (`io/schema.py`, `config/schema.py`)
  - CLI (`pysubchannel list-models`, `pysubchannel schema`, `pysubchannel validate`)
  - Web GUI model selectors (`/api/bootstrap`, `/api/models`)
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pysubchannel.closures.base import (
    CLOSURE_CATEGORIES,
    ModelMetadata,
    ParameterSpec,
    coerce_params_schema,
)


class ModelRegistry:
    """Thread-safe, zero-dependency central registry for pluggable physical closures."""

    _models: dict[str, dict[str, ModelMetadata]] = {}
    _discovered: bool = False

    @classmethod
    def ensure_discovered(cls) -> None:
        """Auto-discover and import all non-underscore modules inside `pysubchannel.closures`."""
        if cls._discovered:
            return
        cls._discovered = True
        pkg_root = Path(__file__).resolve().parent
        for _finder, mod_name, is_pkg in pkgutil.walk_packages(
            [str(pkg_root)], prefix="pysubchannel.closures."
        ):
            leaf = mod_name.rsplit(".", 1)[-1]
            if leaf.startswith("_") or leaf in ("base", "registry"):
                continue
            if is_pkg:
                continue
            importlib.import_module(mod_name)

    @classmethod
    def register(
        cls,
        metadata: ModelMetadata,
        *,
        overwrite: bool = False,
    ) -> ModelMetadata:
        """Register a `ModelMetadata` record under `(category, name)`."""
        cat = metadata.category.strip().lower()
        name = metadata.name.strip().lower()
        if not cat:
            raise ValueError("Model category must be a non-empty string.")
        if not name:
            raise ValueError("Model name must be a non-empty string.")

        cat_bucket = cls._models.setdefault(cat, {})
        if name in cat_bucket and not overwrite:
            existing = cat_bucket[name]
            if existing.kernel is metadata.kernel:
                return existing
            raise ValueError(
                f"Closure model '{name}' is already registered in category '{cat}'. "
                "Pass overwrite=True to replace it explicitly."
            )
        norm = ModelMetadata(
            category=cat,
            name=name,
            display_name=metadata.display_name,
            description=metadata.description,
            reference=metadata.reference,
            kernel=metadata.kernel,
            params_schema=metadata.params_schema,
            default=metadata.default,
            extra=metadata.extra,
        )
        cat_bucket[name] = norm
        return norm

    @classmethod
    def unregister(cls, category: str, name: str) -> bool:
        """Remove a registered model (primarily for deterministic drop-in unit tests)."""
        cls.ensure_discovered()
        cat = category.strip().lower()
        key = name.strip().lower()
        bucket = cls._models.get(cat)
        if bucket is not None and key in bucket:
            del bucket[key]
            return True
        return False

    @classmethod
    def list_categories(cls) -> tuple[str, ...]:
        """Return all categories with registered models (canonical order first)."""
        cls.ensure_discovered()
        ordered: list[str] = [c for c in CLOSURE_CATEGORIES if cls._models.get(c)]
        for c in sorted(cls._models):
            if c not in ordered and cls._models[c]:
                ordered.append(c)
        return tuple(ordered)

    @classmethod
    def list_models(cls, category: str) -> tuple[str, ...]:
        """Return canonical model keys registered in `category` (default first)."""
        cls.ensure_discovered()
        cat = category.strip().lower()
        bucket = cls._models.get(cat)
        if not bucket:
            return ()
        items = list(bucket.values())
        items.sort(key=lambda m: (0 if m.default else 1, m.name))
        return tuple(m.name for m in items)

    @classmethod
    def has_model(cls, category: str, name: str) -> bool:
        cls.ensure_discovered()
        return name.strip().lower() in cls._models.get(category.strip().lower(), {})

    @classmethod
    def get_metadata(cls, category: str, name: str | None = None) -> Any:
        """Return a single `ModelMetadata` (if `name` is set) or all category entries as a tuple."""
        cls.ensure_discovered()
        cat = category.strip().lower()
        bucket = cls._models.get(cat, {})
        if name is None:
            items = list(bucket.values())
            items.sort(key=lambda m: (0 if m.default else 1, m.name))
            return tuple(items)
        key = name.strip().lower()
        if key not in bucket:
            avail = sorted(bucket.keys())
            raise ValueError(
                f"Unknown model '{name}' in category '{cat}'. Available models: {avail}."
            )
        return bucket[key]

    @classmethod
    def get_kernel(cls, category: str, name: str) -> Callable[..., Any]:
        """Resolve and return the `@njit(cache=True)` computational kernel for `(category, name)`."""
        meta: ModelMetadata = cls.get_metadata(category, name)
        return meta.kernel

    @classmethod
    def get_default_name(cls, category: str) -> str:
        """Return the canonical default model name in `category`."""
        metas: tuple[ModelMetadata, ...] = cls.get_metadata(category)
        if not metas:
            raise ValueError(f"No models registered in category '{category}'.")
        for m in metas:
            if m.default:
                return m.name
        return metas[0].name

    @classmethod
    def get_choices(cls, category: str) -> dict[str, str]:
        """Return `{name: description}` mapping for dynamic schema/banana/JSON-Schema validation."""
        metas: tuple[ModelMetadata, ...] = cls.get_metadata(category)
        out: dict[str, str] = {}
        for m in metas:
            ref_suffix = f" ({m.reference})" if m.reference else ""
            out[m.name] = f"{m.display_name}{ref_suffix}: {m.description}"
        return out

    @classmethod
    def to_catalog_dict(cls, category: str | None = None) -> dict[str, list[dict[str, Any]]]:
        """Return a JSON-serializable catalog of all registered models (or one category)."""
        cls.ensure_discovered()
        cats = (category.strip().lower(),) if category else cls.list_categories()
        out: dict[str, list[dict[str, Any]]] = {}
        for cat in cats:
            metas: tuple[ModelMetadata, ...] = cls.get_metadata(cat)
            if metas or category is not None:
                out[cat] = [m.to_dict() for m in metas]
        return out


def register_model(
    *,
    category: str,
    name: str,
    display_name: str,
    description: str,
    reference: str = "",
    params_schema: Mapping[str, Any] | Sequence[ParameterSpec] | None = None,
    default: bool = False,
    overwrite: bool = False,
    **extra: Any,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator that registers a `@njit(cache=True)` physical kernel into `ModelRegistry`.

    Place `@register_model(...)` **above** `@njit(cache=True)` so the registered
    callable is the compiled Numba dispatcher (zero Python overhead inside loops):

        @register_model(
            category="friction",
            name="blasius",
            display_name="Blasius (1913)",
            description="Smooth-pipe turbulent friction factor f = 0.316 * Re^-0.25",
            reference="Blasius (1913)",
        )
        @njit(cache=True)
        def blasius_friction(re: float) -> float:
            ...
    """
    params = coerce_params_schema(
        tuple(params_schema) if isinstance(params_schema, Sequence) else params_schema
    )
    extra_items = tuple(extra.items())

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        ModelRegistry.register(
            ModelMetadata(
                category=category,
                name=name,
                display_name=display_name,
                description=description,
                reference=reference,
                kernel=fn,
                params_schema=params,
                default=default,
                extra=extra_items,
            ),
            overwrite=overwrite,
        )
        return fn

    return _decorator
