from __future__ import annotations

import copy
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
BUILTIN_GRID_PRESETS_DIR = DATA_DIR / "spacer_grid_presets"
_RESERVED_GRID_PRESET_IDS = frozenset({"none", "custom", "legacy_mid"})
_PRESET_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def get_builtin_grid_presets_dir() -> Path:
    """Return the built-in spacer-grid YAML presets directory (`data/spacer_grid_presets`)."""
    return BUILTIN_GRID_PRESETS_DIR


def get_user_grid_presets_dir(custom_dir: Path | str | None = None) -> Path:
    """Return the user spacer-grid YAML presets directory (env override or `~/.pysubchannel/spacer_grid_presets`)."""
    if custom_dir is not None:
        return Path(custom_dir).expanduser().resolve()
    env_dir = os.environ.get("PYSUBCHANNEL_USER_GRID_PRESETS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path.home() / ".pysubchannel" / "spacer_grid_presets").resolve()


def sanitize_grid_preset_id(raw_id: str) -> str:
    """Validate and normalize a spacer-grid preset identifier for safe YAML filenames."""
    key = re.sub(r"[\s]+", "_", str(raw_id or "").strip().lower())
    key = re.sub(r"[^a-z0-9_-]", "_", key).strip("_-")
    if not key or not _PRESET_ID_RE.match(key):
        raise ValueError(
            f"Invalid spacer-grid preset ID: {raw_id!r}. "
            "Use letters, digits, '_' or '-' (starting with a letter or digit)."
        )
    if key in _RESERVED_GRID_PRESET_IDS:
        raise ValueError(f"Preset ID '{key}' is reserved; choose a different preset name.")
    return key

# Integer thermal conductivity law codes for @njit kernels (Ring 0A -> 0B)
K_LAW_CONSTANT = 0
K_LAW_POLYNOMIAL = 1
K_LAW_FINK_MAXWELL_EUCKEN = 2
K_LAW_TABULATED = 3

N_MAT_PARAMS = 10
N_BURNUP_PARAMS = 8
BURNUP_J_PER_MWD_KG = 8.64e10  # Exact SI: 1 MWd/kgHM = 1e6 * 86400 J/kgHM

VALID_K_LAWS = frozenset({"constant", "polynomial", "fink_maxwell_eucken", "tabulated"})


@dataclass(frozen=True)
class BurnupDegradationSpec:
    """NFI / FRAPCON-4 burnup-dependent UO2 thermal conductivity degradation parameters."""

    model: str = "none"
    c_bu1: float = 0.0
    c_bu2: float = 0.0
    bu_exp: float = 0.28
    c_h: float = 396.0
    q_h_k: float = 6380.0
    trans_amp: float = 0.9
    trans_rate: float = 0.04
    citation: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BurnupDegradationSpec:
        return cls(
            model=str(data.get("model", "nfi_frapcon4")).strip().lower(),
            c_bu1=float(data.get("c_bu1", 0.0)),
            c_bu2=float(data.get("c_bu2", 0.0)),
            bu_exp=float(data.get("bu_exp", 0.28)),
            c_h=float(data.get("c_h", 396.0)),
            q_h_k=float(data.get("q_h_k", 6380.0)),
            trans_amp=float(data.get("trans_amp", 0.9)),
            trans_rate=float(data.get("trans_rate", 0.04)),
            citation=str(data.get("citation", "")),
        )

    def pack_soa(self) -> NDArray[np.float64]:
        arr = np.zeros(N_BURNUP_PARAMS, dtype=np.float64)
        if self.model not in ("", "none"):
            arr[0] = 1.0
            arr[1] = float(self.c_bu1)
            arr[2] = float(self.c_bu2)
            arr[3] = float(self.bu_exp)
            arr[4] = float(self.c_h)
            arr[5] = float(self.q_h_k)
            arr[6] = float(self.trans_amp)
            arr[7] = float(self.trans_rate)
        return arr


@dataclass(frozen=True)
class NeutronicsCompositionSpec:
    """Isotopic/elemental composition metadata for OpenMC material generation (Ring 0A, pure)."""

    composition_kind: str = "elements"  # "uo2_enriched" | "elements" | "nuclides"
    elements: tuple[tuple[str, float, str], ...] = ()
    nuclides: tuple[tuple[str, float, str], ...] = ()
    s_alpha_beta: tuple[str, ...] = ()
    u234_to_u235: float = 0.0
    u236_to_u235: float = 0.0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NeutronicsCompositionSpec:
        elems = tuple(
            (str(item[0]), float(item[1]), str(item[2]) if len(item) > 2 else "wo")
            for item in (data.get("elements") or ())
        )
        nucs = tuple(
            (str(item[0]), float(item[1]), str(item[2]) if len(item) > 2 else "wo")
            for item in (data.get("nuclides") or ())
        )
        sab_raw = data.get("s_alpha_beta") or ()
        sab = (sab_raw,) if isinstance(sab_raw, str) else tuple(str(s) for s in sab_raw)
        kind = str(data.get("composition_kind", "nuclides" if nucs and not elems else "elements")).strip().lower()
        return cls(
            composition_kind=kind,
            elements=elems,
            nuclides=nucs,
            s_alpha_beta=sab,
            u234_to_u235=float(data.get("u234_to_u235", 0.0)),
            u236_to_u235=float(data.get("u236_to_u235", 0.0)),
        )


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"YAML database file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"YAML database '{path}' must have a mapping at the root level.")
    return dict(raw)


def deep_merge_dicts(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` onto ``base`` without mutating either input."""
    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for k, v in override.items():
        if k in merged and isinstance(merged[k], Mapping) and isinstance(v, Mapping):
            merged[k] = deep_merge_dicts(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


_deep_merge = deep_merge_dicts


# ============================================================================
# 1. MODULAR SOLID MATERIALS DATABASE & FUEL ROD PRESETS
# ============================================================================


@dataclass(frozen=True)
class ThermalConductivitySpec:
    """Parametric specification of thermal conductivity k(T) [W/(m.K)] in SI."""

    law: str
    t_min: float = 300.0
    t_max: float = 3000.0
    k_const: float = 0.0
    coeffs: tuple[float, ...] = ()
    a0: float = 0.0
    a1: float = 0.0
    a2: float = 0.0
    b0: float = 0.0
    b1: float = 0.0
    b2: float = 0.0
    porosity: float = 0.0
    porosity_beta: float = 0.5
    t_k: tuple[float, ...] = ()
    k_w_mk: tuple[float, ...] = ()
    burnup_degradation: BurnupDegradationSpec | None = None

    def __post_init__(self) -> None:
        law_key = self.law.strip().lower()
        if law_key not in VALID_K_LAWS:
            raise ValueError(
                f"Invalid conductivity law: '{self.law}'. Use one of {sorted(VALID_K_LAWS)}."
            )
        if not math.isfinite(self.t_min) or not math.isfinite(self.t_max) or self.t_max <= self.t_min:
            raise ValueError(
                f"Invalid validity interval [t_min, t_max]: [{self.t_min}, {self.t_max}]."
            )
        if law_key == "constant" and (not math.isfinite(self.k_const) or self.k_const <= 0.0):
            raise ValueError(f"Constant conductivity must be > 0, got {self.k_const}.")
        if law_key == "polynomial":
            if not self.coeffs or len(self.coeffs) > (N_MAT_PARAMS - 2):
                raise ValueError(
                    f"Polynomial law requires between 1 and {N_MAT_PARAMS - 2} coefficients, "
                    f"got {len(self.coeffs)}."
                )
        if law_key == "fink_maxwell_eucken":
            if not (0.0 <= self.porosity < 0.5):
                raise ValueError(f"Porosity must be in [0, 0.5), got {self.porosity}.")
        if law_key == "tabulated":
            if len(self.t_k) < 2 or len(self.t_k) != len(self.k_w_mk):
                raise ValueError("Tabulated law requires arrays t_k and k_w_mk of the same length >= 2.")
            for i in range(1, len(self.t_k)):
                if self.t_k[i] <= self.t_k[i - 1]:
                    raise ValueError("Table t_k must be strictly increasing.")
            if any(k <= 0.0 or not math.isfinite(k) for k in self.k_w_mk):
                raise ValueError("All k_w_mk values in the table must be finite and > 0.")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ThermalConductivitySpec:
        law = str(data.get("law", "")).strip().lower()
        t_min = float(data.get("t_min", 300.0))
        t_max = float(data.get("t_max", 3000.0))
        if law == "constant":
            val = data.get("k", data.get("cp", data.get("value")))
            if val is None:
                raise ValueError("Constant law requires key 'k', 'cp', or 'value'.")
            return cls(
                law="constant",
                t_min=t_min,
                t_max=t_max,
                k_const=float(val),
            )
        if law == "polynomial":
            coeffs = tuple(float(c) for c in data["coeffs"])
            return cls(law="polynomial", t_min=t_min, t_max=t_max, coeffs=coeffs)
        if law == "fink_maxwell_eucken":
            return cls(
                law="fink_maxwell_eucken",
                t_min=t_min,
                t_max=t_max,
                a0=float(data["a0"]),
                a1=float(data["a1"]),
                a2=float(data["a2"]),
                b0=float(data["b0"]),
                b1=float(data["b1"]),
                b2=float(data["b2"]),
                porosity=float(data.get("porosity", 0.0)),
                porosity_beta=float(data.get("porosity_beta", 0.5)),
            )
        if law == "tabulated":
            t_k = tuple(float(v) for v in data["t_k"])
            raw_vals = data.get("k_w_mk", data.get("cp_j_kgk", data.get("values")))
            if raw_vals is None:
                raise ValueError("Tabulated law requires 'k_w_mk', 'cp_j_kgk', or 'values'.")
            k_w_mk = tuple(float(v) for v in raw_vals)
            return cls(
                law="tabulated",
                t_min=float(data.get("t_min", t_k[0])),
                t_max=float(data.get("t_max", t_k[-1])),
                t_k=t_k,
                k_w_mk=k_w_mk,
            )
        raise ValueError(f"Unknown thermal property law in YAML: '{law}'.")

    def with_porosity(self, porosity: float) -> ThermalConductivitySpec:
        """Return a copy with adjusted porosity (for fink_maxwell_eucken laws)."""
        if self.law.strip().lower() != "fink_maxwell_eucken":
            return self
        return ThermalConductivitySpec(
            law=self.law,
            t_min=self.t_min,
            t_max=self.t_max,
            a0=self.a0,
            a1=self.a1,
            a2=self.a2,
            b0=self.b0,
            b1=self.b1,
            b2=self.b2,
            porosity=float(porosity),
            porosity_beta=self.porosity_beta,
            burnup_degradation=self.burnup_degradation,
        )

    def with_burnup_degradation(
        self,
        burnup_degradation: BurnupDegradationSpec | None,
    ) -> ThermalConductivitySpec:
        """Return a copy with attached burnup-degradation specification."""
        return ThermalConductivitySpec(
            law=self.law,
            t_min=self.t_min,
            t_max=self.t_max,
            k_const=self.k_const,
            coeffs=self.coeffs,
            a0=self.a0,
            a1=self.a1,
            a2=self.a2,
            b0=self.b0,
            b1=self.b1,
            b2=self.b2,
            porosity=self.porosity,
            porosity_beta=self.porosity_beta,
            t_k=self.t_k,
            k_w_mk=self.k_w_mk,
            burnup_degradation=burnup_degradation,
        )

    def evaluate(
        self,
        t_k: float,
        *,
        porosity_override: float | None = None,
        burnup_j_kg: float = 0.0,
    ) -> float:
        """Evaluate k(T, B) [W/(m.K)] in pure Python (identical to the @njit kernel)."""
        law_key = self.law.strip().lower()
        if law_key == "constant":
            return float(self.k_const)

        t = max(self.t_min, min(float(t_k), self.t_max))
        if law_key == "polynomial":
            val = 0.0
            t_pow = 1.0
            for c in self.coeffs:
                val += c * t_pow
                t_pow *= t
            return float(val)

        if law_key == "fink_maxwell_eucken":
            tau = t * 1.0e-3
            denom = self.a0 + self.a1 * tau + self.a2 * tau * tau
            bd = self.burnup_degradation
            if bd is not None and bd.model not in ("", "none") and burnup_j_kg > 0.0:
                bu = float(burnup_j_kg) / BURNUP_J_PER_MWD_KG
                anneal = 1.0 / (1.0 + bd.c_h * math.exp(-bd.q_h_k / t))
                trans = 1.0 - bd.trans_amp * math.exp(-bd.trans_rate * bu)
                denom += bd.c_bu1 * bu + trans * bd.c_bu2 * (bu ** bd.bu_exp) * anneal
            k100 = 100.0 / denom + (self.b0 / (tau ** self.b1)) * math.exp(-self.b2 / tau)
            p = self.porosity if porosity_override is None else float(porosity_override)
            return float(k100 * (1.0 - p) / (1.0 + self.porosity_beta * p))

        # tabulated
        if t <= self.t_k[0]:
            return float(self.k_w_mk[0])
        if t >= self.t_k[-1]:
            return float(self.k_w_mk[-1])
        for i in range(len(self.t_k) - 1):
            t0 = self.t_k[i]
            t1 = self.t_k[i + 1]
            if t0 <= t <= t1:
                frac = (t - t0) / (t1 - t0)
                return float(self.k_w_mk[i] + frac * (self.k_w_mk[i + 1] - self.k_w_mk[i]))
        return float(self.k_w_mk[-1])

    def pack_soa(
        self,
        *,
        porosity_override: float | None = None,
    ) -> tuple[int, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Pack this law into `(law_code, params[10], tab_t, tab_k)` for `@njit` kernels."""
        law_key = self.law.strip().lower()
        params = np.zeros(N_MAT_PARAMS, dtype=np.float64)
        empty = np.empty(0, dtype=np.float64)

        if law_key == "constant":
            params[0] = float(self.k_const)
            return K_LAW_CONSTANT, params, empty, empty

        params[0] = float(self.t_min)
        params[1] = float(self.t_max)
        if law_key == "polynomial":
            for j, c in enumerate(self.coeffs):
                params[2 + j] = float(c)
            return K_LAW_POLYNOMIAL, params, empty, empty

        if law_key == "fink_maxwell_eucken":
            p = self.porosity if porosity_override is None else float(porosity_override)
            params[2] = float(self.a0)
            params[3] = float(self.a1)
            params[4] = float(self.a2)
            params[5] = float(self.b0)
            params[6] = float(self.b1)
            params[7] = float(self.b2)
            params[8] = float(p)
            params[9] = float(self.porosity_beta)
            return K_LAW_FINK_MAXWELL_EUCKEN, params, empty, empty

        # tabulated
        return (
            K_LAW_TABULATED,
            params,
            np.asarray(self.t_k, dtype=np.float64),
            np.asarray(self.k_w_mk, dtype=np.float64),
        )


TemperaturePropertySpec = ThermalConductivitySpec


def _empty_f64_1d() -> NDArray[np.float64]:
    return np.empty(0, dtype=np.float64)


def _empty_i32_1d() -> NDArray[np.int32]:
    return np.empty(0, dtype=np.int32)


def _empty_params_2d() -> NDArray[np.float64]:
    return np.empty((0, N_MAT_PARAMS), dtype=np.float64)


def _empty_burnup_params_2d() -> NDArray[np.float64]:
    return np.empty((0, N_BURNUP_PARAMS), dtype=np.float64)


@dataclass(frozen=True)
class MaterialSpec:
    """Thermophysical properties of a solid material / gap gas loaded from the YAML database."""

    name: str
    category: str
    display_name: str
    citation: str
    density_ref: float
    cp_ref: float
    alpha_linear: float
    thermal_conductivity: ThermalConductivitySpec
    specific_heat: ThermalConductivitySpec | None = None
    neutronics: NeutronicsCompositionSpec | None = None

    def conductivity(
        self,
        t_k: float,
        *,
        porosity_override: float | None = None,
        burnup_j_kg: float = 0.0,
    ) -> float:
        return self.thermal_conductivity.evaluate(
            t_k,
            porosity_override=porosity_override,
            burnup_j_kg=burnup_j_kg,
        )

    def cp(self, t_k: float) -> float:
        """Evaluate specific heat cp(T) [J/(kg.K)] or return constant `cp_ref`."""
        if self.specific_heat is not None:
            return self.specific_heat.evaluate(t_k)
        return float(self.cp_ref)

    def linear_expansion_factor(self, delta_t_k: float) -> float:
        """Linear thermal expansion factor `1 + alpha * dT`."""
        return 1.0 + self.alpha_linear * float(delta_t_k)


@dataclass(frozen=True)
class FuelRodPresetSpec:
    """PWR fuel rod or heater tube preset loaded from `materials.yaml`."""

    name: str
    description: str
    r_fuel: float
    r_clad_inner: float
    r_clad_outer: float
    h_gap: float
    n_fuel_rings: int
    n_clad_rings: int
    fuel_material: str
    clad_material: str
    rod_type: str = "pwr_pellet"
    insulator_material: str | None = None
    n_insulator_rings: int = 0
    r_inner_insulator: float = 0.0


@dataclass(frozen=True)
class CompiledMaterialBank:
    """Thermal property bank packed into contiguous SoA arrays for `@njit` kernels."""

    law_codes: NDArray[np.int32]    # Shape: (n_entries,)
    params: NDArray[np.float64]     # Shape: (n_entries, N_MAT_PARAMS)
    tab_starts: NDArray[np.int32]   # Shape: (n_entries,)
    tab_lens: NDArray[np.int32]     # Shape: (n_entries,)
    tab_t: NDArray[np.float64]      # Shape: (n_tab_total,) >= 1
    tab_k: NDArray[np.float64]      # Shape: (n_tab_total,) >= 1
    # Optional calorimetric properties (v0.4.0 — populated by compile_thermal_specs)
    density: NDArray[np.float64] = field(default_factory=_empty_f64_1d)
    cp_law_codes: NDArray[np.int32] = field(default_factory=_empty_i32_1d)
    cp_params: NDArray[np.float64] = field(default_factory=_empty_params_2d)
    cp_tab_starts: NDArray[np.int32] = field(default_factory=_empty_i32_1d)
    cp_tab_lens: NDArray[np.int32] = field(default_factory=_empty_i32_1d)
    cp_tab_t: NDArray[np.float64] = field(default_factory=_empty_f64_1d)
    cp_tab_v: NDArray[np.float64] = field(default_factory=_empty_f64_1d)
    burnup_params: NDArray[np.float64] = field(default_factory=_empty_burnup_params_2d)


class MaterialDatabase:
    """Modular database of materials and fuel rod presets (Ring 0A)."""

    def __init__(
        self,
        materials: Mapping[str, MaterialSpec],
        fuel_rod_presets: Mapping[str, FuelRodPresetSpec],
        source_paths: tuple[Path, ...] = (),
    ) -> None:
        self._materials: dict[str, MaterialSpec] = {
            k.strip().lower(): v for k, v in materials.items()
        }
        self._presets: dict[str, FuelRodPresetSpec] = {
            k.strip().lower(): v for k, v in fuel_rod_presets.items()
        }
        self.source_paths = source_paths

    @classmethod
    def from_raw_dict(
        cls,
        raw: Mapping[str, Any],
        source_paths: tuple[Path, ...] = (),
    ) -> MaterialDatabase:
        materials: dict[str, MaterialSpec] = {}
        for name, entry in raw.get("materials", {}).items():
            key = str(name).strip().lower()
            tc = ThermalConductivitySpec.from_dict(entry["thermal_conductivity"])
            bu_raw = entry.get("burnup_degradation")
            if bu_raw is not None:
                tc = tc.with_burnup_degradation(BurnupDegradationSpec.from_dict(bu_raw))
            cp_raw = entry.get("specific_heat")
            cp_spec = ThermalConductivitySpec.from_dict(cp_raw) if cp_raw is not None else None
            neut_raw = entry.get("neutronics")
            neut_spec = (
                NeutronicsCompositionSpec.from_dict(neut_raw) if neut_raw is not None else None
            )
            materials[key] = MaterialSpec(
                name=key,
                category=str(entry.get("category", "other")).strip().lower(),
                display_name=str(entry.get("display_name", key)),
                citation=str(entry.get("citation", "")),
                density_ref=float(entry.get("density_ref", 0.0)),
                cp_ref=float(entry.get("cp_ref", 0.0)),
                alpha_linear=float(entry.get("alpha_linear", 0.0)),
                thermal_conductivity=tc,
                specific_heat=cp_spec,
                neutronics=neut_spec,
            )

        presets: dict[str, FuelRodPresetSpec] = {}
        for name, entry in raw.get("fuel_rod_presets", {}).items():
            key = str(name).strip().lower()
            ins_raw = entry.get("insulator_material")
            ins_mat = str(ins_raw).strip().lower() if ins_raw not in (None, "", "null") else None
            presets[key] = FuelRodPresetSpec(
                name=key,
                description=str(entry.get("description", key)),
                r_fuel=float(entry["r_fuel"]),
                r_clad_inner=float(entry["r_clad_inner"]),
                r_clad_outer=float(entry["r_clad_outer"]),
                h_gap=float(entry.get("h_gap", 10000.0)),
                n_fuel_rings=int(entry.get("n_fuel_rings", 10)),
                n_clad_rings=int(entry.get("n_clad_rings", 3)),
                fuel_material=str(entry.get("fuel_material", "uo2_95td")).strip().lower(),
                clad_material=str(entry.get("clad_material", "zircaloy_4")).strip().lower(),
                rod_type=str(entry.get("rod_type", "pwr_pellet")).strip().lower(),
                insulator_material=ins_mat,
                n_insulator_rings=int(entry.get("n_insulator_rings", 0)),
                r_inner_insulator=float(entry.get("r_inner_insulator", 0.0)),
            )

        return cls(materials=materials, fuel_rod_presets=presets, source_paths=source_paths)

    @classmethod
    def from_yaml(cls, path: Path | str) -> MaterialDatabase:
        p = Path(path).resolve()
        raw = _load_yaml_mapping(p)
        return cls.from_raw_dict(raw, source_paths=(p,))

    @classmethod
    def default(cls) -> MaterialDatabase:
        return _default_material_db()

    @classmethod
    def load(cls, override_path: Path | str | None = None) -> MaterialDatabase:
        """Load the default database and optionally merge a user-provided custom YAML."""
        if override_path is None:
            return cls.default()
        base_path = DATA_DIR / "materials.yaml"
        ovr_path = Path(override_path).resolve()
        merged = _deep_merge(_load_yaml_mapping(base_path), _load_yaml_mapping(ovr_path))
        return cls.from_raw_dict(merged, source_paths=(base_path, ovr_path))

    def get(self, name: str) -> MaterialSpec:
        key = name.strip().lower()
        if key not in self._materials:
            raise KeyError(
                f"Material '{name}' not found in the database. "
                f"Available: {sorted(self._materials.keys())}."
            )
        return self._materials[key]

    def list_names(self, category: str | None = None) -> tuple[str, ...]:
        if category is None:
            return tuple(sorted(self._materials.keys()))
        cat = category.strip().lower()
        return tuple(sorted(k for k, v in self._materials.items() if v.category == cat))

    def get_fuel_rod_preset(self, name: str) -> FuelRodPresetSpec:
        key = name.strip().lower()
        if key not in self._presets:
            raise KeyError(
                f"Rod preset '{name}' not found in the database. "
                f"Available: {sorted(self._presets.keys())}."
            )
        return self._presets[key]

    def list_fuel_rod_presets(self) -> tuple[str, ...]:
        return tuple(sorted(self._presets.keys()))

    @staticmethod
    def _pack_spec_list(
        specs: Sequence[ThermalConductivitySpec],
    ) -> tuple[
        NDArray[np.int32],
        NDArray[np.float64],
        NDArray[np.int32],
        NDArray[np.int32],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        n = len(specs)
        law_codes = np.empty(n, dtype=np.int32)
        params = np.zeros((n, N_MAT_PARAMS), dtype=np.float64)
        tab_starts = np.zeros(n, dtype=np.int32)
        tab_lens = np.zeros(n, dtype=np.int32)
        tab_t_chunks: list[NDArray[np.float64]] = []
        tab_v_chunks: list[NDArray[np.float64]] = []
        cursor = 0

        for idx, spec in enumerate(specs):
            code, p_row, t_arr, v_arr = spec.pack_soa()
            law_codes[idx] = code
            params[idx, :] = p_row
            if t_arr.size > 0:
                tab_starts[idx] = cursor
                tab_lens[idx] = int(t_arr.size)
                tab_t_chunks.append(t_arr)
                tab_v_chunks.append(v_arr)
                cursor += int(t_arr.size)

        if tab_t_chunks:
            tab_t = np.ascontiguousarray(np.concatenate(tab_t_chunks), dtype=np.float64)
            tab_v = np.ascontiguousarray(np.concatenate(tab_v_chunks), dtype=np.float64)
        else:
            tab_t = np.zeros(1, dtype=np.float64)
            tab_v = np.ones(1, dtype=np.float64)

        return (
            np.ascontiguousarray(law_codes),
            np.ascontiguousarray(params),
            np.ascontiguousarray(tab_starts),
            np.ascontiguousarray(tab_lens),
            tab_t,
            tab_v,
        )

    def compile_specs(
        self,
        specs: Sequence[ThermalConductivitySpec],
    ) -> CompiledMaterialBank:
        """Compile a sequence of `ThermalConductivitySpec` laws into contiguous SoA arrays."""
        if not specs:
            raise ValueError("compile_specs requires at least 1 conductivity specification.")
        law_codes, params, tab_starts, tab_lens, tab_t, tab_k = self._pack_spec_list(specs)
        bu_params = np.zeros((len(specs), N_BURNUP_PARAMS), dtype=np.float64)
        for idx, spec in enumerate(specs):
            if spec.burnup_degradation is not None:
                bu_params[idx, :] = spec.burnup_degradation.pack_soa()
        return CompiledMaterialBank(
            law_codes=law_codes,
            params=params,
            tab_starts=tab_starts,
            tab_lens=tab_lens,
            tab_t=tab_t,
            tab_k=tab_k,
            burnup_params=np.ascontiguousarray(bu_params, dtype=np.float64),
        )

    def compile_thermal_specs(
        self,
        k_specs: Sequence[ThermalConductivitySpec],
        densities: Sequence[float],
        cp_specs: Sequence[ThermalConductivitySpec],
    ) -> CompiledMaterialBank:
        """Compile `k(T)`, `rho`, and `cp(T)` into a complete SoA `CompiledMaterialBank`."""
        n = len(k_specs)
        if n == 0:
            raise ValueError("compile_thermal_specs requires at least 1 material.")
        if len(densities) != n or len(cp_specs) != n:
            raise ValueError("k_specs, densities, and cp_specs must have the same length.")
        rho_arr = np.ascontiguousarray(np.asarray(densities, dtype=np.float64))
        if np.any(~np.isfinite(rho_arr)) or np.any(rho_arr <= 0.0):
            raise ValueError("Solid material densities must be finite and > 0 kg/m^3.")
        k_laws, k_params, k_starts, k_lens, k_tt, k_tk = self._pack_spec_list(k_specs)
        c_laws, c_params, c_starts, c_lens, c_tt, c_tv = self._pack_spec_list(cp_specs)
        bu_params = np.zeros((n, N_BURNUP_PARAMS), dtype=np.float64)
        for idx, spec in enumerate(k_specs):
            if spec.burnup_degradation is not None:
                bu_params[idx, :] = spec.burnup_degradation.pack_soa()
        return CompiledMaterialBank(
            law_codes=k_laws,
            params=k_params,
            tab_starts=k_starts,
            tab_lens=k_lens,
            tab_t=k_tt,
            tab_k=k_tk,
            density=rho_arr,
            cp_law_codes=c_laws,
            cp_params=c_params,
            cp_tab_starts=c_starts,
            cp_tab_lens=c_lens,
            cp_tab_t=c_tt,
            cp_tab_v=c_tv,
            burnup_params=np.ascontiguousarray(bu_params, dtype=np.float64),
        )

    def resolve_conductivity_spec(
        self,
        material_name: str,
        *,
        porosity_override: float | None = None,
        constant_k: bool = False,
        k_const: float = 1.0,
    ) -> ThermalConductivitySpec:
        """Resolve a database material (or constant conductivity) into a `ThermalConductivitySpec`."""
        if constant_k:
            return ThermalConductivitySpec(law="constant", k_const=float(k_const))
        mat = self.get(material_name)
        tc = mat.thermal_conductivity
        if porosity_override is not None:
            tc = tc.with_porosity(float(porosity_override))
        return tc

    def resolve_cp_spec(
        self,
        material_name: str,
        *,
        constant_cp: bool = False,
        cp_const: float = 300.0,
    ) -> ThermalConductivitySpec:
        """Resolve the specific heat `cp(T)` from the database (falling back to constant `cp_ref`)."""
        if constant_cp:
            return ThermalConductivitySpec(law="constant", k_const=float(cp_const))
        mat = self.get(material_name)
        if mat.specific_heat is not None:
            return mat.specific_heat
        return ThermalConductivitySpec(law="constant", k_const=float(mat.cp_ref))


@lru_cache(maxsize=1)
def _default_material_db() -> MaterialDatabase:
    return MaterialDatabase.from_yaml(DATA_DIR / "materials.yaml")


# ============================================================================
# 2. MODULAR SPACER GRIDS, DRAG COEFFICIENTS (TABLE A.1), AND CORRELATIONS DATABASE
# ============================================================================


@dataclass(frozen=True)
class ChunOhCorrelationParams:
    """Constants for the Chun & Oh (1998) and In et al. (2002) correlation."""

    citation: str
    re_l_crit: float
    cf_lam_coeff: float
    cf_turb_coeff: float
    cf_turb_exp: float
    in_cd_a: float
    in_cd_b: float
    bundle_re_crit: float
    bundle_lam_a: float
    bundle_lam_exp: float
    bundle_turb_a: float
    bundle_turb_exp: float


@dataclass(frozen=True)
class YangChungCorrelationParams:
    """Constants for the Yang & Chung (1996b, Eq. 2.22) turbulent mixing correlation."""

    citation: str
    amplitude: float
    decay_rate: float
    z_offset_dh: float


@dataclass(frozen=True)
class SpacerGridTemplateRecord:
    """Spacer grid template record read from `spacer_grids.yaml`."""

    name: str
    description: str
    citation: str
    fields: Mapping[str, Any]


@dataclass(frozen=True)
class SpacerGridBankEntry:
    """Elevation and optional per-grid overrides within a spacer-grid distribution preset."""

    template: str | None = None
    z_center: float = 0.0
    fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SpacerGridBankRecord:
    """Spacer-grid axial distribution preset loaded from YAML (built-in, user, or custom DB)."""

    name: str
    description: str
    reference_height: float
    scale_with_height: bool
    entries: tuple[SpacerGridBankEntry, ...]
    uniform_template: str | None = None
    default_n_grids: int = 5
    display_name: str = ""
    citation: str = ""
    spacing_mode: str = "individual"       # "uniform" | "individual"
    definition_mode: str = "individual"    # "uniform" | "individual"
    bottom_end_distance: float | None = None
    top_end_distance: float | None = None
    decay_superposition: str = "max"
    uniform_fields: Mapping[str, Any] = field(default_factory=dict)
    source: str = "builtin"                # "builtin" | "user" | "custom_db"
    file_path: Path | None = None

    @property
    def n_grids(self) -> int:
        if self.entries:
            return len(self.entries)
        return max(0, int(self.default_n_grids))

    def to_preset_dict(self) -> dict[str, Any]:
        """Serialize this preset record to a clean, YAML/JSON-friendly mapping."""
        items_list: list[dict[str, Any]] = []
        for ent in self.entries:
            row: dict[str, Any] = {"z_center": float(ent.z_center)}
            if ent.template:
                row["template"] = ent.template
            for k, v in ent.fields.items():
                if k not in ("z_center", "template") and v is not None:
                    row[k] = v
            items_list.append(row)
        out: dict[str, Any] = {
            "id": self.name,
            "name": self.display_name or self.name,
            "description": self.description,
            "citation": self.citation,
            "source": self.source,
            "file_path": str(self.file_path) if self.file_path is not None else None,
            "reference_height": float(self.reference_height),
            "scale_with_height": bool(self.scale_with_height),
            "n_grids": self.n_grids,
            "spacing_mode": self.spacing_mode,
            "bottom_end_distance": self.bottom_end_distance,
            "top_end_distance": self.top_end_distance,
            "definition_mode": self.definition_mode,
            "decay_superposition": self.decay_superposition,
            "uniform_template": self.uniform_template,
            "uniform_grid": dict(self.uniform_fields),
            "items": items_list,
        }
        return out


def _parse_bank_record(
    key: str,
    entry: Mapping[str, Any],
    *,
    source: str,
    file_path: Path | None = None,
) -> SpacerGridBankRecord:
    raw_items = entry.get("items")
    if raw_items is None:
        raw_items = entry.get("entries", ())
    entries_list: list[SpacerGridBankEntry] = []
    if isinstance(raw_items, Sequence) and not isinstance(raw_items, (str, bytes)):
        for item in raw_items:
            if not isinstance(item, Mapping):
                continue
            tpl_raw = item.get("template")
            tpl_s = str(tpl_raw).strip().lower() if tpl_raw not in (None, "") else None
            z_val = float(item.get("z_center", 0.0))
            extra_fields = {
                str(fk): fv
                for fk, fv in item.items()
                if fk not in ("template", "z_center") and fv is not None
            }
            entries_list.append(
                SpacerGridBankEntry(
                    template=tpl_s,
                    z_center=z_val,
                    fields=extra_fields,
                )
            )
    entries = tuple(entries_list)

    ref_h = float(entry.get("reference_height", 3.66))
    raw_uni_tpl = entry.get("uniform_template")
    uni_grid_raw = entry.get("uniform_grid")
    uni_fields: dict[str, Any] = {}
    if isinstance(uni_grid_raw, Mapping):
        for fk, fv in uni_grid_raw.items():
            if fv is not None:
                uni_fields[str(fk)] = fv
        if raw_uni_tpl is None and uni_grid_raw.get("template") not in (None, ""):
            raw_uni_tpl = uni_grid_raw.get("template")
    uni_tpl = str(raw_uni_tpl).strip().lower() if raw_uni_tpl not in (None, "") else None

    default_n = int(entry.get("n_grids", entry.get("default_n_grids", len(entries) if entries else 5)))
    spacing_mode = str(
        entry.get("spacing_mode", "individual" if entries else "uniform")
    ).strip().lower()
    if spacing_mode not in ("uniform", "individual"):
        spacing_mode = "individual" if entries else "uniform"
    definition_mode = str(
        entry.get("definition_mode", "individual" if entries else "uniform")
    ).strip().lower()
    if definition_mode not in ("uniform", "individual"):
        definition_mode = "individual" if entries else "uniform"

    bot_raw = entry.get("bottom_end_distance")
    top_raw = entry.get("top_end_distance")
    bot_d = float(bot_raw) if bot_raw not in (None, "") else (
        float(entries[0].z_center) if entries else None
    )
    top_d = float(top_raw) if top_raw not in (None, "") else (
        max(0.0, ref_h - float(entries[-1].z_center)) if entries else None
    )

    return SpacerGridBankRecord(
        name=key,
        description=str(entry.get("description", key)),
        reference_height=ref_h,
        scale_with_height=bool(entry.get("scale_with_height", True)),
        entries=entries,
        uniform_template=uni_tpl,
        default_n_grids=default_n,
        display_name=str(entry.get("name", entry.get("display_name", key))),
        citation=str(entry.get("citation", "")),
        spacing_mode=spacing_mode,
        definition_mode=definition_mode,
        bottom_end_distance=bot_d,
        top_end_distance=top_d,
        decay_superposition=str(entry.get("decay_superposition", "max")).strip().lower(),
        uniform_fields=uni_fields,
        source=source,
        file_path=file_path,
    )


def _dir_yaml_signature(directory: Path) -> tuple[tuple[str, int, int], ...]:
    """Cheap filesystem signature for YAML files in a preset directory."""
    if not directory.is_dir():
        return ()
    sig: list[tuple[str, int, int]] = []
    for p in sorted(directory.iterdir()):
        if p.is_file() and p.suffix.lower() in (".yaml", ".yml") and not p.name.startswith("."):
            try:
                st = p.stat()
            except OSError:
                continue
            sig.append((p.name, int(st.st_mtime_ns), int(st.st_size)))
    return tuple(sig)


@lru_cache(maxsize=32)
def _scan_grid_preset_dir_cached(
    directory_str: str,
    source: str,
    signature: tuple[tuple[str, int, int], ...],
) -> tuple[tuple[str, SpacerGridBankRecord], ...]:
    """Cached parser for a directory of YAML spacer-grid distribution preset files."""
    if not signature:
        return ()
    directory = Path(directory_str)
    found: dict[str, SpacerGridBankRecord] = {}
    for fname, _mtime_ns, _size in signature:
        ypath = directory / fname
        try:
            raw = _load_yaml_mapping(ypath)
        except (OSError, ValueError, yaml.YAMLError):
            continue
        if not raw:
            continue
        raw_id = str(raw.get("id") or ypath.stem).strip().lower()
        if not raw_id or raw_id in _RESERVED_GRID_PRESET_IDS:
            continue
        try:
            found[raw_id] = _parse_bank_record(
                raw_id, raw, source=source, file_path=ypath.resolve()
            )
        except (KeyError, TypeError, ValueError):
            continue
    return tuple(found.items())


def _scan_grid_preset_dir(
    directory: Path,
    *,
    source: str,
) -> dict[str, SpacerGridBankRecord]:
    """Scan a directory of YAML spacer-grid distribution preset files (mtime-cached)."""
    resolved = directory.resolve()
    sig = _dir_yaml_signature(resolved)
    return dict(_scan_grid_preset_dir_cached(str(resolved), source, sig))


@lru_cache(maxsize=32)
def _load_spacer_grid_db_cached(
    override_str: str,
    override_sig: tuple[int, int] | None,
    builtin_dir_str: str,
    builtin_sig: tuple[tuple[str, int, int], ...],
    user_dir_str: str,
    user_sig: tuple[tuple[str, int, int], ...],
    include_user_presets: bool,
) -> SpacerGridDatabase:
    base_path = DATA_DIR / "spacer_grids.yaml"
    base_raw = _default_spacer_grid_raw()
    extra: dict[str, SpacerGridBankRecord] = dict(
        _scan_grid_preset_dir_cached(builtin_dir_str, "builtin", builtin_sig)
    )
    paths: list[Path] = [base_path]
    paths.extend(rec.file_path for rec in extra.values() if rec.file_path is not None)

    if include_user_presets and user_dir_str:
        user_banks = dict(_scan_grid_preset_dir_cached(user_dir_str, "user", user_sig))
        for uid, urec in user_banks.items():
            if uid not in extra:
                extra[uid] = urec
                if urec.file_path is not None:
                    paths.append(urec.file_path)

    if not override_str:
        return SpacerGridDatabase.from_raw_dict(
            base_raw, source_paths=tuple(paths), extra_banks=extra
        )

    ovr_path = Path(override_str)
    merged = _deep_merge(base_raw, _load_yaml_mapping(ovr_path))
    paths.append(ovr_path)
    return SpacerGridDatabase.from_raw_dict(
        merged,
        source_paths=tuple(paths),
        extra_banks=extra,
        inline_bank_source="custom_db",
    )


class SpacerGridDatabase:
    """Modular database of spacer grids, drag coefficients, and file-backed YAML presets (Ring 0A)."""

    def __init__(
        self,
        drag_coefficients: Mapping[str, Mapping[str, float]],
        chun_oh: ChunOhCorrelationParams,
        yang_chung: YangChungCorrelationParams,
        secondary_flow_refs: Mapping[str, Mapping[str, Any]],
        templates: Mapping[str, SpacerGridTemplateRecord],
        banks: Mapping[str, SpacerGridBankRecord],
        source_paths: tuple[Path, ...] = (),
    ) -> None:
        self._drag: dict[str, dict[str, float]] = {
            comp.strip().lower(): {sh.strip().lower(): float(val) for sh, val in shapes.items()}
            for comp, shapes in drag_coefficients.items()
        }
        self.chun_oh = chun_oh
        self.yang_chung = yang_chung
        self.secondary_flow_refs = {
            k.strip().lower(): dict(v) for k, v in secondary_flow_refs.items()
        }
        self._templates: dict[str, SpacerGridTemplateRecord] = {
            k.strip().lower(): v for k, v in templates.items()
        }
        self._banks: dict[str, SpacerGridBankRecord] = {
            k.strip().lower(): v for k, v in banks.items()
        }
        self.source_paths = source_paths

    @classmethod
    def from_raw_dict(
        cls,
        raw: Mapping[str, Any],
        source_paths: tuple[Path, ...] = (),
        *,
        extra_banks: Mapping[str, SpacerGridBankRecord] | None = None,
        inline_bank_source: str = "custom_db",
    ) -> SpacerGridDatabase:
        drag_raw = raw.get("drag_coefficients", {})
        drag: dict[str, dict[str, float]] = {}
        for comp, val in drag_raw.items():
            if comp == "citation" or not isinstance(val, Mapping):
                continue
            drag[str(comp).strip().lower()] = {
                str(sh).strip().lower(): float(cd) for sh, cd in val.items()
            }

        corrs = raw.get("correlations", {})
        co_raw = corrs["chun_oh_in"]
        chun_oh = ChunOhCorrelationParams(
            citation=str(co_raw.get("citation", "")),
            re_l_crit=float(co_raw["re_l_crit"]),
            cf_lam_coeff=float(co_raw["cf_lam_coeff"]),
            cf_turb_coeff=float(co_raw["cf_turb_coeff"]),
            cf_turb_exp=float(co_raw["cf_turb_exp"]),
            in_cd_a=float(co_raw["in_cd_a"]),
            in_cd_b=float(co_raw["in_cd_b"]),
            bundle_re_crit=float(co_raw["bundle_re_crit"]),
            bundle_lam_a=float(co_raw["bundle_lam_a"]),
            bundle_lam_exp=float(co_raw["bundle_lam_exp"]),
            bundle_turb_a=float(co_raw["bundle_turb_a"]),
            bundle_turb_exp=float(co_raw["bundle_turb_exp"]),
        )
        yc_raw = corrs["yang_chung_1996b"]
        yang_chung = YangChungCorrelationParams(
            citation=str(yc_raw.get("citation", "")),
            amplitude=float(yc_raw["amplitude"]),
            decay_rate=float(yc_raw["decay_rate"]),
            z_offset_dh=float(yc_raw["z_offset_dh"]),
        )
        sf_refs = corrs.get("secondary_flow_reference", {})

        templates: dict[str, SpacerGridTemplateRecord] = {}
        for name, entry in raw.get("grid_templates", {}).items():
            key = str(name).strip().lower()
            fields = {
                str(fk): fv
                for fk, fv in entry.items()
                if fk not in ("description", "citation")
            }
            templates[key] = SpacerGridTemplateRecord(
                name=key,
                description=str(entry.get("description", key)),
                citation=str(entry.get("citation", "")),
                fields=fields,
            )

        banks: dict[str, SpacerGridBankRecord] = {}
        if extra_banks:
            for bname, brec in extra_banks.items():
                banks[bname.strip().lower()] = brec
        for name, entry in (raw.get("grid_banks") or {}).items():
            if not isinstance(entry, Mapping):
                continue
            key = str(name).strip().lower()
            banks[key] = _parse_bank_record(
                key,
                entry,
                source=inline_bank_source,
                file_path=source_paths[-1] if source_paths else None,
            )

        return cls(
            drag_coefficients=drag,
            chun_oh=chun_oh,
            yang_chung=yang_chung,
            secondary_flow_refs=sf_refs,
            templates=templates,
            banks=banks,
            source_paths=source_paths,
        )

    @classmethod
    def from_yaml(
        cls,
        path: Path | str,
        *,
        include_preset_dirs: bool = False,
        user_presets_dir: Path | str | None = None,
    ) -> SpacerGridDatabase:
        p = Path(path).resolve()
        extra: dict[str, SpacerGridBankRecord] = {}
        extra_paths: list[Path] = [p]
        if include_preset_dirs:
            builtin = _scan_grid_preset_dir(BUILTIN_GRID_PRESETS_DIR, source="builtin")
            extra.update(builtin)
            extra_paths.extend(
                rec.file_path for rec in builtin.values() if rec.file_path is not None
            )
            u_dir = get_user_grid_presets_dir(user_presets_dir)
            user_presets = _scan_grid_preset_dir(u_dir, source="user")
            for uid, urec in user_presets.items():
                if uid not in builtin:
                    extra[uid] = urec
                    if urec.file_path is not None:
                        extra_paths.append(urec.file_path)
        return cls.from_raw_dict(
            _load_yaml_mapping(p),
            source_paths=tuple(extra_paths),
            extra_banks=extra,
        )

    @classmethod
    def default(cls, *, user_presets_dir: Path | str | None = None) -> SpacerGridDatabase:
        return cls.load(None, user_presets_dir=user_presets_dir)

    @classmethod
    def load(
        cls,
        override_path: Path | str | None = None,
        *,
        user_presets_dir: Path | str | None = None,
        include_user_presets: bool = True,
    ) -> SpacerGridDatabase:
        """Load base `spacer_grids.yaml`, built-in presets dir, user presets dir, and optional custom DB."""
        builtin_dir = BUILTIN_GRID_PRESETS_DIR.resolve()
        builtin_sig = _dir_yaml_signature(builtin_dir)

        user_dir_str = ""
        user_sig: tuple[tuple[str, int, int], ...] = ()
        if include_user_presets:
            u_dir = get_user_grid_presets_dir(user_presets_dir).resolve()
            user_dir_str = str(u_dir)
            user_sig = _dir_yaml_signature(u_dir)

        override_str = ""
        override_sig: tuple[int, int] | None = None
        if override_path is not None:
            ovr_path = Path(override_path).resolve()
            override_str = str(ovr_path)
            try:
                st = ovr_path.stat()
                override_sig = (int(st.st_mtime_ns), int(st.st_size))
            except OSError:
                override_sig = None

        return _load_spacer_grid_db_cached(
            override_str,
            override_sig,
            str(builtin_dir),
            builtin_sig,
            user_dir_str,
            user_sig,
            bool(include_user_presets),
        )

    @classmethod
    def save_user_preset(
        cls,
        preset_id: str,
        payload: Mapping[str, Any],
        *,
        user_presets_dir: Path | str | None = None,
        overwrite: bool = True,
    ) -> SpacerGridBankRecord:
        """Save a custom spacer-grid axial distribution as a YAML file in the user presets folder."""
        clean_id = sanitize_grid_preset_id(preset_id)
        builtin = _scan_grid_preset_dir(BUILTIN_GRID_PRESETS_DIR, source="builtin")
        if clean_id in builtin:
            raise ValueError(
                f"Cannot overwrite built-in spacer-grid preset '{clean_id}'. "
                "Please choose a distinct user preset name."
            )

        u_dir = get_user_grid_presets_dir(user_presets_dir)
        u_dir.mkdir(parents=True, exist_ok=True)
        target = (u_dir / f"{clean_id}.yaml").resolve()
        if u_dir.resolve() not in target.parents:
            raise ValueError("Invalid target path for user spacer-grid preset.")
        if target.exists() and not overwrite:
            raise FileExistsError(f"User spacer-grid preset '{clean_id}' already exists.")

        ref_h = float(payload.get("reference_height", 3.66))
        if not math.isfinite(ref_h) or ref_h <= 0.0:
            raise ValueError(f"reference_height must be positive and finite, got {ref_h}.")

        n_grids = int(payload.get("n_grids", 0))
        if n_grids < 0 or n_grids > 50:
            raise ValueError(f"n_grids must be in [0, 50], got {n_grids}.")

        spacing_mode = str(payload.get("spacing_mode", "uniform")).strip().lower()
        if spacing_mode not in ("uniform", "individual"):
            raise ValueError(f"Invalid spacing_mode: {spacing_mode!r}.")
        definition_mode = str(payload.get("definition_mode", "uniform")).strip().lower()
        if definition_mode not in ("uniform", "individual"):
            raise ValueError(f"Invalid definition_mode: {definition_mode!r}.")
        decay_sup = str(payload.get("decay_superposition", "max")).strip().lower()
        if decay_sup not in ("max", "nearest", "sum"):
            raise ValueError(f"Invalid decay_superposition: {decay_sup!r}.")

        raw_items = payload.get("items") or ()
        items_clean: list[dict[str, Any]] = []
        if isinstance(raw_items, Sequence) and not isinstance(raw_items, (str, bytes)):
            for idx, it in enumerate(raw_items):
                if not isinstance(it, Mapping):
                    raise ValueError(f"Preset item #{idx} must be a mapping.")
                item_d: dict[str, Any] = {}
                for k, v in it.items():
                    if v is None or v == "":
                        continue
                    item_d[str(k)] = v
                if "z_center" not in item_d:
                    raise ValueError(f"Preset item #{idx} is missing 'z_center'.")
                lm_it = str(item_d.get("loss_model", "direct")).strip().lower()
                if lm_it == "direct" and "k_loss" not in item_d and "template" not in item_d:
                    raise ValueError(
                        f"Preset item #{idx} uses loss_model='direct' and must define 'k_loss'."
                    )
                items_clean.append(item_d)

        uni_clean: dict[str, Any] = {}
        raw_uni = payload.get("uniform_grid")
        if isinstance(raw_uni, Mapping):
            for k, v in raw_uni.items():
                if v is None or v == "":
                    continue
                uni_clean[str(k)] = v
            if n_grids > 0 and definition_mode == "uniform":
                lm_u = str(uni_clean.get("loss_model", "direct")).strip().lower()
                if lm_u == "direct" and "k_loss" not in uni_clean and "template" not in uni_clean:
                    raise ValueError(
                        "Uniform grid definition with loss_model='direct' must define 'k_loss'."
                    )

        doc: dict[str, Any] = {
            "schema_version": 1,
            "id": clean_id,
            "name": str(payload.get("name") or clean_id).strip(),
            "description": str(payload.get("description") or "").strip(),
            "citation": str(payload.get("citation") or "User-defined spacer-grid distribution").strip(),
            "reference_height": ref_h,
            "scale_with_height": bool(payload.get("scale_with_height", True)),
            "n_grids": n_grids,
            "spacing_mode": spacing_mode,
            "definition_mode": definition_mode,
            "decay_superposition": decay_sup,
        }
        bot_d = payload.get("bottom_end_distance")
        top_d = payload.get("top_end_distance")
        if bot_d not in (None, ""):
            doc["bottom_end_distance"] = float(bot_d)
        if top_d not in (None, ""):
            doc["top_end_distance"] = float(top_d)
        if uni_clean:
            doc["uniform_grid"] = uni_clean
            if "template" in uni_clean:
                doc["uniform_template"] = str(uni_clean["template"]).strip().lower()
        if items_clean:
            doc["items"] = items_clean

        header = (
            f"# User Spacer Grid Distribution Preset: {doc['name']}\n"
            "# Saved by PySubchannel (strict SI units: m, m^2, degrees, dimensionless)\n"
        )
        yaml_txt = header + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)
        target.write_text(yaml_txt, encoding="utf-8")
        return _parse_bank_record(clean_id, doc, source="user", file_path=target)

    @classmethod
    def delete_user_preset(
        cls,
        preset_id: str,
        *,
        user_presets_dir: Path | str | None = None,
    ) -> bool:
        """Delete a user-saved spacer-grid YAML preset (built-in presets cannot be deleted)."""
        clean_id = sanitize_grid_preset_id(preset_id)
        builtin = _scan_grid_preset_dir(BUILTIN_GRID_PRESETS_DIR, source="builtin")
        if clean_id in builtin:
            raise ValueError(f"Built-in spacer-grid preset '{clean_id}' cannot be deleted.")
        u_dir = get_user_grid_presets_dir(user_presets_dir)
        deleted = False
        for ext in (".yaml", ".yml"):
            cand = (u_dir / f"{clean_id}{ext}").resolve()
            if cand.is_file() and u_dir.resolve() in cand.parents:
                cand.unlink()
                deleted = True
        return deleted

    def drag_coeff(self, component: str, shape: str) -> float:
        comp_key = component.strip().lower()
        shape_key = shape.strip().lower()
        if comp_key not in self._drag:
            raise KeyError(
                f"Unknown grid component '{component}'. "
                f"Available: {sorted(self._drag.keys())}."
            )
        shapes = self._drag[comp_key]
        if shape_key not in shapes:
            raise KeyError(
                f"Unknown shape '{shape}' for component '{component}'. "
                f"Available: {sorted(shapes.keys())}."
            )
        return float(shapes[shape_key])

    def list_drag_table(self) -> dict[str, dict[str, float]]:
        return {k: dict(v) for k, v in self._drag.items()}

    def get_template(self, name: str) -> SpacerGridTemplateRecord:
        key = name.strip().lower()
        if key not in self._templates:
            raise KeyError(
                f"Grid template '{name}' not found in the database. "
                f"Available: {sorted(self._templates.keys())}."
            )
        return self._templates[key]

    def list_templates(self) -> tuple[str, ...]:
        return tuple(sorted(self._templates.keys()))

    def get_bank(self, name: str) -> SpacerGridBankRecord:
        key = name.strip().lower()
        if key not in self._banks:
            raise KeyError(
                f"Grid bank '{name}' not found. "
                f"Available: {sorted(self._banks.keys())}."
            )
        return self._banks[key]

    def list_banks(self) -> tuple[str, ...]:
        return tuple(sorted(self._banks.keys()))

    def list_bank_records(self) -> tuple[SpacerGridBankRecord, ...]:
        """Return all available spacer-grid distribution presets (built-in first, then user/custom)."""
        order = {"builtin": 0, "user": 1, "custom_db": 2}
        return tuple(
            sorted(
                self._banks.values(),
                key=lambda r: (order.get(r.source, 9), r.name),
            )
        )


@lru_cache(maxsize=1)
def _default_spacer_grid_raw() -> dict[str, Any]:
    return _load_yaml_mapping(DATA_DIR / "spacer_grids.yaml")


# ============================================================================
# 3. MODULAR FUEL ASSEMBLIES & EXPERIMENTAL BUNDLES DATABASE
# ============================================================================


@dataclass(frozen=True)
class AssemblySpecRecord:
    """Geometric record of a fuel assembly / bundle loaded from `assemblies.yaml`."""

    name: str
    description: str
    citation: str
    n_rods: int
    pitch: float
    rod_diameter: float
    guide_tube_diameter: float
    height: float
    boundary_condition: str
    wall_distance: float | None
    guide_tube_positions: tuple[tuple[int, int], ...]
    fuel_rod_preset: str | None = None
    default_grid_bank: str | None = None


class AssemblyDatabase:
    """Modular database of fuel assemblies and bundles (Ring 0A)."""

    def __init__(
        self,
        assemblies: Mapping[str, AssemblySpecRecord],
        source_paths: tuple[Path, ...] = (),
    ) -> None:
        self._assemblies: dict[str, AssemblySpecRecord] = {
            k.strip().lower(): v for k, v in assemblies.items()
        }
        self.source_paths = source_paths

    @classmethod
    def from_raw_dict(
        cls,
        raw: Mapping[str, Any],
        source_paths: tuple[Path, ...] = (),
    ) -> AssemblyDatabase:
        assemblies: dict[str, AssemblySpecRecord] = {}
        for name, entry in raw.get("assemblies", {}).items():
            key = str(name).strip().lower()
            gt_pos = tuple((int(p[0]), int(p[1])) for p in entry.get("guide_tube_positions", ()))
            wd = entry.get("wall_distance")
            assemblies[key] = AssemblySpecRecord(
                name=key,
                description=str(entry.get("description", key)),
                citation=str(entry.get("citation", "")),
                n_rods=int(entry["n_rods"]),
                pitch=float(entry["pitch"]),
                rod_diameter=float(entry["rod_diameter"]),
                guide_tube_diameter=float(entry.get("guide_tube_diameter", entry["rod_diameter"])),
                height=float(entry["height"]),
                boundary_condition=str(entry.get("boundary_condition", "wall")).strip().lower(),
                wall_distance=float(wd) if wd is not None else None,
                guide_tube_positions=gt_pos,
                fuel_rod_preset=(
                    str(entry["fuel_rod_preset"]).strip().lower()
                    if entry.get("fuel_rod_preset") is not None
                    else None
                ),
                default_grid_bank=(
                    str(entry["default_grid_bank"]).strip().lower()
                    if entry.get("default_grid_bank") is not None
                    else None
                ),
            )
        return cls(assemblies=assemblies, source_paths=source_paths)

    @classmethod
    def from_yaml(cls, path: Path | str) -> AssemblyDatabase:
        p = Path(path).resolve()
        return cls.from_raw_dict(_load_yaml_mapping(p), source_paths=(p,))

    @classmethod
    def default(cls) -> AssemblyDatabase:
        return _default_assembly_db()

    @classmethod
    def load(cls, override_path: Path | str | None = None) -> AssemblyDatabase:
        if override_path is None:
            return cls.default()
        base_path = DATA_DIR / "assemblies.yaml"
        ovr_path = Path(override_path).resolve()
        merged = _deep_merge(_load_yaml_mapping(base_path), _load_yaml_mapping(ovr_path))
        return cls.from_raw_dict(merged, source_paths=(base_path, ovr_path))

    def get(self, name: str) -> AssemblySpecRecord:
        key = name.strip().lower()
        if key not in self._assemblies:
            raise KeyError(
                f"Fuel assembly '{name}' not found in the database. "
                f"Available: {sorted(self._assemblies.keys())}."
            )
        return self._assemblies[key]

    def list_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._assemblies.keys()))


@lru_cache(maxsize=1)
def _default_assembly_db() -> AssemblyDatabase:
    return AssemblyDatabase.from_yaml(DATA_DIR / "assemblies.yaml")


# ============================================================================
# 4. MODULAR 0D POINT KINETICS & DECAY HEAT DATABASE (v0.4.0)
# ============================================================================


@dataclass(frozen=True)
class DelayedNeutronPresetSpec:
    """Delayed neutron group preset (Keepin 1965 / PWR) loaded from `kinetics.yaml`."""

    name: str
    display_name: str
    citation: str
    beta_total: float
    lambda_gen: float
    beta_i: tuple[float, ...]
    lambda_i: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.beta_i or len(self.beta_i) != len(self.lambda_i):
            raise ValueError("beta_i and lambda_i must be non-empty and have the same size.")
        if self.lambda_gen <= 0.0 or not math.isfinite(self.lambda_gen):
            raise ValueError(f"lambda_gen must be > 0 s, got {self.lambda_gen}.")
        if any(b < 0.0 or not math.isfinite(b) for b in self.beta_i):
            raise ValueError("All beta_i values must be finite and >= 0.")
        if any(lam <= 0.0 or not math.isfinite(lam) for lam in self.lambda_i):
            raise ValueError("All lambda_i values must be finite and > 0.")


@dataclass(frozen=True)
class DecayHeatPresetSpec:
    """Decay heat preset (ANSI/ANS-5.1 / ANS-73) loaded from `kinetics.yaml`."""

    name: str
    display_name: str
    citation: str
    format: str  # "alpha_lambda" or "fraction_lambda"
    q_fission_mev: float
    lambda_s_inv: tuple[float, ...]
    alpha_mev_per_fission_s: tuple[float, ...] = ()
    fraction: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        fmt = self.format.strip().lower()
        if fmt not in ("alpha_lambda", "fraction_lambda"):
            raise ValueError(f"Invalid decay_heat format: '{self.format}'.")
        if self.q_fission_mev <= 0.0 or not math.isfinite(self.q_fission_mev):
            raise ValueError(f"q_fission_mev must be > 0, got {self.q_fission_mev}.")
        n = len(self.lambda_s_inv)
        if n == 0 or any(lam <= 0.0 or not math.isfinite(lam) for lam in self.lambda_s_inv):
            raise ValueError("lambda_s_inv must be non-empty and strictly positive.")
        if fmt == "alpha_lambda" and len(self.alpha_mev_per_fission_s) != n:
            raise ValueError("alpha_mev_per_fission_s and lambda_s_inv must have the same size.")
        if fmt == "fraction_lambda" and len(self.fraction) != n:
            raise ValueError("fraction and lambda_s_inv must have the same size.")


@dataclass(frozen=True)
class ActinideDecaySpec:
    """Decay constants for capture actinides U-239 -> Np-239 (ANSI/ANS-5.1)."""

    citation: str
    default_capture_ratio: float
    lambda_u239: float
    energy_u239_mev: float
    lambda_np239: float
    energy_np239_mev: float


class KineticsDatabase:
    """Modular database for 0D point kinetics and decay heat (Ring 0A)."""

    def __init__(
        self,
        delayed_presets: Mapping[str, DelayedNeutronPresetSpec],
        decay_presets: Mapping[str, DecayHeatPresetSpec],
        actinides: ActinideDecaySpec,
        source_paths: tuple[Path, ...] = (),
    ) -> None:
        self._delayed: dict[str, DelayedNeutronPresetSpec] = {
            k.strip().lower(): v for k, v in delayed_presets.items()
        }
        self._decay: dict[str, DecayHeatPresetSpec] = {
            k.strip().lower(): v for k, v in decay_presets.items()
        }
        self._actinides = actinides
        self.source_paths = source_paths

    @property
    def actinides(self) -> ActinideDecaySpec:
        return self._actinides

    @classmethod
    def from_raw_dict(
        cls,
        raw: Mapping[str, Any],
        source_paths: tuple[Path, ...] = (),
    ) -> KineticsDatabase:
        delayed: dict[str, DelayedNeutronPresetSpec] = {}
        for name, entry in raw.get("delayed_neutron_presets", {}).items():
            key = str(name).strip().lower()
            beta_i = tuple(float(v) for v in entry["beta_i"])
            lambda_i = tuple(float(v) for v in entry["lambda_i"])
            delayed[key] = DelayedNeutronPresetSpec(
                name=key,
                display_name=str(entry.get("display_name", key)),
                citation=str(entry.get("citation", "")),
                beta_total=float(entry.get("beta_total", sum(beta_i))),
                lambda_gen=float(entry["lambda_gen"]),
                beta_i=beta_i,
                lambda_i=lambda_i,
            )

        decay: dict[str, DecayHeatPresetSpec] = {}
        for name, entry in raw.get("decay_heat_presets", {}).items():
            key = str(name).strip().lower()
            fmt = str(entry.get("format", "alpha_lambda")).strip().lower()
            alpha_t = tuple(float(v) for v in entry.get("alpha_mev_per_fission_s", ()))
            frac_t = tuple(float(v) for v in entry.get("fraction", ()))
            decay[key] = DecayHeatPresetSpec(
                name=key,
                display_name=str(entry.get("display_name", key)),
                citation=str(entry.get("citation", "")),
                format=fmt,
                q_fission_mev=float(entry.get("q_fission_mev", 200.0)),
                lambda_s_inv=tuple(float(v) for v in entry["lambda_s_inv"]),
                alpha_mev_per_fission_s=alpha_t,
                fraction=frac_t,
            )

        act_raw = raw["actinides"]
        actinides = ActinideDecaySpec(
            citation=str(act_raw.get("citation", "")),
            default_capture_ratio=float(act_raw.get("default_capture_ratio", 0.6)),
            lambda_u239=float(act_raw["u239"]["lambda_s_inv"]),
            energy_u239_mev=float(act_raw["u239"]["energy_mev"]),
            lambda_np239=float(act_raw["np239"]["lambda_s_inv"]),
            energy_np239_mev=float(act_raw["np239"]["energy_mev"]),
        )
        return cls(
            delayed_presets=delayed,
            decay_presets=decay,
            actinides=actinides,
            source_paths=source_paths,
        )

    @classmethod
    def from_yaml(cls, path: Path | str) -> KineticsDatabase:
        p = Path(path).resolve()
        return cls.from_raw_dict(_load_yaml_mapping(p), source_paths=(p,))

    @classmethod
    def default(cls) -> KineticsDatabase:
        return _default_kinetics_db()

    @classmethod
    def load(cls, override_path: Path | str | None = None) -> KineticsDatabase:
        if override_path is None:
            return cls.default()
        base_path = DATA_DIR / "kinetics.yaml"
        ovr_path = Path(override_path).resolve()
        merged = _deep_merge(_load_yaml_mapping(base_path), _load_yaml_mapping(ovr_path))
        return cls.from_raw_dict(merged, source_paths=(base_path, ovr_path))

    def get_delayed_preset(self, name: str) -> DelayedNeutronPresetSpec:
        key = name.strip().lower()
        if key not in self._delayed:
            raise KeyError(
                f"Delayed neutron preset '{name}' not found. "
                f"Available: {sorted(self._delayed.keys())}."
            )
        return self._delayed[key]

    def list_delayed_presets(self) -> tuple[str, ...]:
        return tuple(sorted(self._delayed.keys()))

    def get_decay_preset(self, name: str) -> DecayHeatPresetSpec:
        key = name.strip().lower()
        if key not in self._decay:
            raise KeyError(
                f"Decay heat preset '{name}' not found. "
                f"Available: {sorted(self._decay.keys())}."
            )
        return self._decay[key]

    def list_decay_presets(self) -> tuple[str, ...]:
        return tuple(sorted(self._decay.keys()))

    def compile_decay_groups(
        self,
        preset_name: str,
        *,
        q_fission_mev_override: float | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
        """Return `(alpha_mev_per_fission_s, lambda_s_inv, q_fission_mev)` as contiguous arrays."""
        rec = self.get_decay_preset(preset_name)
        q_mev = float(q_fission_mev_override) if q_fission_mev_override is not None else rec.q_fission_mev
        lam = np.ascontiguousarray(np.asarray(rec.lambda_s_inv, dtype=np.float64))
        if rec.format == "alpha_lambda":
            alpha = np.ascontiguousarray(np.asarray(rec.alpha_mev_per_fission_s, dtype=np.float64))
        else:
            frac = np.asarray(rec.fraction, dtype=np.float64)
            alpha = np.ascontiguousarray(frac * lam * q_mev, dtype=np.float64)
        return alpha, lam, q_mev


@lru_cache(maxsize=1)
def _default_kinetics_db() -> KineticsDatabase:
    return KineticsDatabase.from_yaml(DATA_DIR / "kinetics.yaml")
