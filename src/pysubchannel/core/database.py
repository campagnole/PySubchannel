from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Codigos inteiros de leis de condutividade termica para kernels @njit (Anel 0A -> 0B)
K_LAW_CONSTANT = 0
K_LAW_POLYNOMIAL = 1
K_LAW_FINK_MAXWELL_EUCKEN = 2
K_LAW_TABULATED = 3

N_MAT_PARAMS = 10

VALID_K_LAWS = frozenset({"constant", "polynomial", "fink_maxwell_eucken", "tabulated"})


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo de banco de dados YAML nao encontrado: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Banco YAML '{path}' deve ter um mapeamento no nivel raiz.")
    return dict(raw)


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for k, v in override.items():
        if k in merged and isinstance(merged[k], Mapping) and isinstance(v, Mapping):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


# ============================================================================
# 1. BANCO MODULAR DE MATERIAIS SOLIDOS & PRESETS DE VARETA COMBUSTIVEL
# ============================================================================


@dataclass(frozen=True)
class ThermalConductivitySpec:
    """Especificacao parametrica de condutividade termica k(T) [W/(m.K)] em SI."""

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

    def __post_init__(self) -> None:
        law_key = self.law.strip().lower()
        if law_key not in VALID_K_LAWS:
            raise ValueError(
                f"Lei de condutividade invalida: '{self.law}'. Use uma de {sorted(VALID_K_LAWS)}."
            )
        if not math.isfinite(self.t_min) or not math.isfinite(self.t_max) or self.t_max <= self.t_min:
            raise ValueError(
                f"Intervalo de validade [t_min, t_max] invalido: [{self.t_min}, {self.t_max}]."
            )
        if law_key == "constant" and (not math.isfinite(self.k_const) or self.k_const <= 0.0):
            raise ValueError(f"Condutividade constante deve ser > 0, recebido {self.k_const}.")
        if law_key == "polynomial":
            if not self.coeffs or len(self.coeffs) > (N_MAT_PARAMS - 2):
                raise ValueError(
                    f"Lei polynomial requer entre 1 e {N_MAT_PARAMS - 2} coeficientes, "
                    f"recebido {len(self.coeffs)}."
                )
        if law_key == "fink_maxwell_eucken":
            if not (0.0 <= self.porosity < 0.5):
                raise ValueError(f"Porosidade deve estar em [0, 0.5), recebido {self.porosity}.")
        if law_key == "tabulated":
            if len(self.t_k) < 2 or len(self.t_k) != len(self.k_w_mk):
                raise ValueError("Lei tabulated requer arrays t_k e k_w_mk de mesmo tamanho >= 2.")
            for i in range(1, len(self.t_k)):
                if self.t_k[i] <= self.t_k[i - 1]:
                    raise ValueError("Tabela t_k deve ser estritamente crescente.")
            if any(k <= 0.0 or not math.isfinite(k) for k in self.k_w_mk):
                raise ValueError("Todos os valores k_w_mk na tabela devem ser finitos e > 0.")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ThermalConductivitySpec:
        law = str(data.get("law", "")).strip().lower()
        t_min = float(data.get("t_min", 300.0))
        t_max = float(data.get("t_max", 3000.0))
        if law == "constant":
            val = data.get("k", data.get("cp", data.get("value")))
            if val is None:
                raise ValueError("Lei constant requer chave 'k', 'cp' ou 'value'.")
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
                raise ValueError("Lei tabulated requer 'k_w_mk', 'cp_j_kgk' ou 'values'.")
            k_w_mk = tuple(float(v) for v in raw_vals)
            return cls(
                law="tabulated",
                t_min=float(data.get("t_min", t_k[0])),
                t_max=float(data.get("t_max", t_k[-1])),
                t_k=t_k,
                k_w_mk=k_w_mk,
            )
        raise ValueError(f"Lei de propriedade termica desconhecida no YAML: '{law}'.")

    def with_porosity(self, porosity: float) -> ThermalConductivitySpec:
        """Retorna copia com porosidade ajustada (para leis fink_maxwell_eucken)."""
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
        )

    def evaluate(self, t_k: float, *, porosity_override: float | None = None) -> float:
        """Avalia k(T) [W/(m.K)] em Python puro (identico ao kernel @njit)."""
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
            k100 = 100.0 / (self.a0 + self.a1 * tau + self.a2 * tau * tau) + (
                self.b0 / (tau ** self.b1)
            ) * math.exp(-self.b2 / tau)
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
        """Empacota esta lei em `(law_code, params[10], tab_t, tab_k)` para kernels `@njit`."""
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


@dataclass(frozen=True)
class MaterialSpec:
    """Propriedades termofisicas de um material solido/gas de gap carregado do banco YAML."""

    name: str
    category: str
    display_name: str
    citation: str
    density_ref: float
    cp_ref: float
    alpha_linear: float
    thermal_conductivity: ThermalConductivitySpec
    specific_heat: ThermalConductivitySpec | None = None

    def conductivity(self, t_k: float, *, porosity_override: float | None = None) -> float:
        return self.thermal_conductivity.evaluate(t_k, porosity_override=porosity_override)

    def cp(self, t_k: float) -> float:
        """Avalia calor especifico cp(T) [J/(kg.K)] ou retorna `cp_ref` constante."""
        if self.specific_heat is not None:
            return self.specific_heat.evaluate(t_k)
        return float(self.cp_ref)

    def linear_expansion_factor(self, delta_t_k: float) -> float:
        """Fator de dilatacao termica linear `1 + alpha * dT` (Santos, 2012, Eq. 3.15)."""
        return 1.0 + self.alpha_linear * float(delta_t_k)


@dataclass(frozen=True)
class FuelRodPresetSpec:
    """Preset de vareta combustivel PWR ou tubo aquecedor carregado de `materials.yaml`."""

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
    """Banco de propriedades termicas empacotado em arrays SoA contiguos para kernels `@njit`."""

    law_codes: NDArray[np.int32]    # Shape: (n_entries,)
    params: NDArray[np.float64]     # Shape: (n_entries, N_MAT_PARAMS)
    tab_starts: NDArray[np.int32]   # Shape: (n_entries,)
    tab_lens: NDArray[np.int32]     # Shape: (n_entries,)
    tab_t: NDArray[np.float64]      # Shape: (n_tab_total,) >= 1
    tab_k: NDArray[np.float64]      # Shape: (n_tab_total,) >= 1
    # Propriedades calorimetricas opcionais (v0.4.0 — preenchidas por compile_thermal_specs)
    density: NDArray[np.float64] = field(default_factory=_empty_f64_1d)
    cp_law_codes: NDArray[np.int32] = field(default_factory=_empty_i32_1d)
    cp_params: NDArray[np.float64] = field(default_factory=_empty_params_2d)
    cp_tab_starts: NDArray[np.int32] = field(default_factory=_empty_i32_1d)
    cp_tab_lens: NDArray[np.int32] = field(default_factory=_empty_i32_1d)
    cp_tab_t: NDArray[np.float64] = field(default_factory=_empty_f64_1d)
    cp_tab_v: NDArray[np.float64] = field(default_factory=_empty_f64_1d)


class MaterialDatabase:
    """Banco de dados modular de materiais e presets de vareta (Anel 0A)."""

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
            cp_raw = entry.get("specific_heat")
            cp_spec = ThermalConductivitySpec.from_dict(cp_raw) if cp_raw is not None else None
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
        """Carrega o banco padrao e opcionalmente mescla um YAML customizado do usuario."""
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
                f"Material '{name}' nao encontrado no banco. "
                f"Disponiveis: {sorted(self._materials.keys())}."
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
                f"Preset de vareta '{name}' nao encontrado no banco. "
                f"Disponiveis: {sorted(self._presets.keys())}."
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
        """Compila uma sequencia de leis `ThermalConductivitySpec` em arrays SoA contiguos."""
        if not specs:
            raise ValueError("compile_specs requer ao menos 1 especificacao de condutividade.")
        law_codes, params, tab_starts, tab_lens, tab_t, tab_k = self._pack_spec_list(specs)
        return CompiledMaterialBank(
            law_codes=law_codes,
            params=params,
            tab_starts=tab_starts,
            tab_lens=tab_lens,
            tab_t=tab_t,
            tab_k=tab_k,
        )

    def compile_thermal_specs(
        self,
        k_specs: Sequence[ThermalConductivitySpec],
        densities: Sequence[float],
        cp_specs: Sequence[ThermalConductivitySpec],
    ) -> CompiledMaterialBank:
        """Compila `k(T)`, `rho` e `cp(T)` em um `CompiledMaterialBank` SoA completo."""
        n = len(k_specs)
        if n == 0:
            raise ValueError("compile_thermal_specs requer ao menos 1 material.")
        if len(densities) != n or len(cp_specs) != n:
            raise ValueError("k_specs, densities e cp_specs devem ter o mesmo comprimento.")
        rho_arr = np.ascontiguousarray(np.asarray(densities, dtype=np.float64))
        if np.any(~np.isfinite(rho_arr)) or np.any(rho_arr <= 0.0):
            raise ValueError("Densidades de materiais solidos devem ser finitas e > 0 kg/m^3.")
        k_laws, k_params, k_starts, k_lens, k_tt, k_tk = self._pack_spec_list(k_specs)
        c_laws, c_params, c_starts, c_lens, c_tt, c_tv = self._pack_spec_list(cp_specs)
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
        )

    def resolve_conductivity_spec(
        self,
        material_name: str,
        *,
        porosity_override: float | None = None,
        constant_k: bool = False,
        k_const: float = 1.0,
    ) -> ThermalConductivitySpec:
        """Resolve um material do banco (ou condutividade constante) em `ThermalConductivitySpec`."""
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
        """Resolve o calor especifico `cp(T)` do banco (com fallback para `cp_ref` constante)."""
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
# 2. BANCO MODULAR DE GRADES ESPACADORAS, ARRASTO (TABELA A.1) E CORRELACOES
# ============================================================================


@dataclass(frozen=True)
class ChunOhCorrelationParams:
    """Constantes da correlacao de Chun & Oh (1998) / In et al. (2002) / Santos (2012) Anexo A."""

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
    """Constantes da correlacao de mistura turbulenta Yang & Chung (1996b, Eq. 2.22)."""

    citation: str
    amplitude: float
    decay_rate: float
    z_offset_dh: float


@dataclass(frozen=True)
class SpacerGridTemplateRecord:
    """Registro de template de grade espaçadora lido de `spacer_grids.yaml`."""

    name: str
    description: str
    citation: str
    fields: Mapping[str, Any]


@dataclass(frozen=True)
class SpacerGridBankEntry:
    """Entrada de elevacao de uma grade dentro de um banco axial padrao."""

    template: str
    z_center: float


@dataclass(frozen=True)
class SpacerGridBankRecord:
    """Banco axial padrao de grades espaçadoras lido de `spacer_grids.yaml`."""

    name: str
    description: str
    reference_height: float
    scale_with_height: bool
    entries: tuple[SpacerGridBankEntry, ...]
    uniform_template: str | None = None
    default_n_grids: int = 5


class SpacerGridDatabase:
    """Banco de dados modular de grades espaçadoras e coeficientes de arrasto (Anel 0A)."""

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
        for name, entry in raw.get("grid_banks", {}).items():
            key = str(name).strip().lower()
            entries = tuple(
                SpacerGridBankEntry(
                    template=str(item["template"]).strip().lower(),
                    z_center=float(item["z_center"]),
                )
                for item in entry.get("entries", ())
            )
            banks[key] = SpacerGridBankRecord(
                name=key,
                description=str(entry.get("description", key)),
                reference_height=float(entry.get("reference_height", 3.66)),
                scale_with_height=bool(entry.get("scale_with_height", True)),
                entries=entries,
                uniform_template=(
                    str(entry["uniform_template"]).strip().lower()
                    if entry.get("uniform_template") is not None
                    else None
                ),
                default_n_grids=int(entry.get("default_n_grids", 5)),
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
    def from_yaml(cls, path: Path | str) -> SpacerGridDatabase:
        p = Path(path).resolve()
        return cls.from_raw_dict(_load_yaml_mapping(p), source_paths=(p,))

    @classmethod
    def default(cls) -> SpacerGridDatabase:
        return _default_spacer_grid_db()

    @classmethod
    def load(cls, override_path: Path | str | None = None) -> SpacerGridDatabase:
        if override_path is None:
            return cls.default()
        base_path = DATA_DIR / "spacer_grids.yaml"
        ovr_path = Path(override_path).resolve()
        merged = _deep_merge(_load_yaml_mapping(base_path), _load_yaml_mapping(ovr_path))
        return cls.from_raw_dict(merged, source_paths=(base_path, ovr_path))

    def drag_coeff(self, component: str, shape: str) -> float:
        comp_key = component.strip().lower()
        shape_key = shape.strip().lower()
        if comp_key not in self._drag:
            raise KeyError(
                f"Componente de grade '{component}' desconhecido. "
                f"Disponiveis: {sorted(self._drag.keys())}."
            )
        shapes = self._drag[comp_key]
        if shape_key not in shapes:
            raise KeyError(
                f"Formato '{shape}' desconhecido para componente '{component}'. "
                f"Disponiveis: {sorted(shapes.keys())}."
            )
        return float(shapes[shape_key])

    def list_drag_table(self) -> dict[str, dict[str, float]]:
        return {k: dict(v) for k, v in self._drag.items()}

    def get_template(self, name: str) -> SpacerGridTemplateRecord:
        key = name.strip().lower()
        if key not in self._templates:
            raise KeyError(
                f"Template de grade '{name}' nao encontrado no banco. "
                f"Disponiveis: {sorted(self._templates.keys())}."
            )
        return self._templates[key]

    def list_templates(self) -> tuple[str, ...]:
        return tuple(sorted(self._templates.keys()))

    def get_bank(self, name: str) -> SpacerGridBankRecord:
        key = name.strip().lower()
        if key not in self._banks:
            raise KeyError(
                f"Banco de grades '{name}' nao encontrado. "
                f"Disponiveis: {sorted(self._banks.keys())}."
            )
        return self._banks[key]

    def list_banks(self) -> tuple[str, ...]:
        return tuple(sorted(self._banks.keys()))


@lru_cache(maxsize=1)
def _default_spacer_grid_db() -> SpacerGridDatabase:
    return SpacerGridDatabase.from_yaml(DATA_DIR / "spacer_grids.yaml")


# ============================================================================
# 3. BANCO MODULAR DE ELEMENTOS COMBUSTIVEIS & FEIXES EXPERIMENTAIS
# ============================================================================


@dataclass(frozen=True)
class AssemblySpecRecord:
    """Registro geometrico de elemento combustivel / feixe carregado de `assemblies.yaml`."""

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
    """Banco de dados modular de elementos combustiveis e feixes (Anel 0A)."""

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
                f"Elemento combustivel '{name}' nao encontrado no banco. "
                f"Disponiveis: {sorted(self._assemblies.keys())}."
            )
        return self._assemblies[key]

    def list_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._assemblies.keys()))


@lru_cache(maxsize=1)
def _default_assembly_db() -> AssemblyDatabase:
    return AssemblyDatabase.from_yaml(DATA_DIR / "assemblies.yaml")


# ============================================================================
# 4. BANCO DE DADOS DE BENCHMARK — SANTOS (2012) & KAROUTAS ET AL. (1995)
# ============================================================================


@lru_cache(maxsize=4)
def load_santos2012_benchmark_data(path: Path | str | None = None) -> dict[str, Any]:
    """Carrega os dados experimentais e de referencia da tese Santos (2012)."""
    target = Path(path).resolve() if path is not None else (DATA_DIR / "benchmarks_santos2012.yaml")
    return _load_yaml_mapping(target)


# ============================================================================
# 5. BANCO MODULAR DE CINETICA PONTUAL 0D E CALOR DE DECAIMENTO (v0.4.0)
# ============================================================================


@dataclass(frozen=True)
class DelayedNeutronPresetSpec:
    """Preset de grupos de neutrons atrasados (Keepin 1965 / PWR) carregado de `kinetics.yaml`."""

    name: str
    display_name: str
    citation: str
    beta_total: float
    lambda_gen: float
    beta_i: tuple[float, ...]
    lambda_i: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.beta_i or len(self.beta_i) != len(self.lambda_i):
            raise ValueError("beta_i e lambda_i devem ser nao vazios e de mesmo tamanho.")
        if self.lambda_gen <= 0.0 or not math.isfinite(self.lambda_gen):
            raise ValueError(f"lambda_gen deve ser > 0 s, recebido {self.lambda_gen}.")
        if any(b < 0.0 or not math.isfinite(b) for b in self.beta_i):
            raise ValueError("Todos os valores beta_i devem ser finitos e >= 0.")
        if any(lam <= 0.0 or not math.isfinite(lam) for lam in self.lambda_i):
            raise ValueError("Todos os valores lambda_i devem ser finitos e > 0.")


@dataclass(frozen=True)
class DecayHeatPresetSpec:
    """Preset de calor de decaimento (ANSI/ANS-5.1 / ANS-73) carregado de `kinetics.yaml`."""

    name: str
    display_name: str
    citation: str
    format: str  # "alpha_lambda" ou "fraction_lambda"
    q_fission_mev: float
    lambda_s_inv: tuple[float, ...]
    alpha_mev_per_fission_s: tuple[float, ...] = ()
    fraction: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        fmt = self.format.strip().lower()
        if fmt not in ("alpha_lambda", "fraction_lambda"):
            raise ValueError(f"Formato invalido de decay_heat: '{self.format}'.")
        if self.q_fission_mev <= 0.0 or not math.isfinite(self.q_fission_mev):
            raise ValueError(f"q_fission_mev deve ser > 0, recebido {self.q_fission_mev}.")
        n = len(self.lambda_s_inv)
        if n == 0 or any(lam <= 0.0 or not math.isfinite(lam) for lam in self.lambda_s_inv):
            raise ValueError("lambda_s_inv deve ser nao vazio e estritamente positivo.")
        if fmt == "alpha_lambda" and len(self.alpha_mev_per_fission_s) != n:
            raise ValueError("alpha_mev_per_fission_s e lambda_s_inv devem ter o mesmo tamanho.")
        if fmt == "fraction_lambda" and len(self.fraction) != n:
            raise ValueError("fraction e lambda_s_inv devem ter o mesmo tamanho.")


@dataclass(frozen=True)
class ActinideDecaySpec:
    """Constantes de decaimento dos actinideos de captura U-239 -> Np-239 (ANSI/ANS-5.1)."""

    citation: str
    default_capture_ratio: float
    lambda_u239: float
    energy_u239_mev: float
    lambda_np239: float
    energy_np239_mev: float


class KineticsDatabase:
    """Banco de dados modular de cinetica pontual 0D e calor de decaimento (Anel 0A)."""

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
                f"Preset de neutrons atrasados '{name}' nao encontrado. "
                f"Disponiveis: {sorted(self._delayed.keys())}."
            )
        return self._delayed[key]

    def list_delayed_presets(self) -> tuple[str, ...]:
        return tuple(sorted(self._delayed.keys()))

    def get_decay_preset(self, name: str) -> DecayHeatPresetSpec:
        key = name.strip().lower()
        if key not in self._decay:
            raise KeyError(
                f"Preset de calor de decaimento '{name}' nao encontrado. "
                f"Disponiveis: {sorted(self._decay.keys())}."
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
        """Retorna `(alpha_mev_per_fission_s, lambda_s_inv, q_fission_mev)` em arrays contiguos."""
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
