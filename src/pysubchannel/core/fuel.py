from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from pysubchannel.closures.two_phase import thom_boiling_wall_superheat
from pysubchannel.core.database import (
    K_LAW_CONSTANT,
    K_LAW_FINK_MAXWELL_EUCKEN,
    K_LAW_POLYNOMIAL,
    N_MAT_PARAMS,
    CompiledMaterialBank,
    MaterialDatabase,
    ThermalConductivitySpec,
)
from pysubchannel.core.geometry import SubchannelGeometry
from pysubchannel.core.properties import interp_1d
from pysubchannel.core.properties import interp_bilinear as _interp_bilinear
from pysubchannel.core.state import FluidTable2D, SubchannelState


@dataclass(frozen=True)
class FuelRodSpec:
    """Especificação geométrica e térmica de uma vareta combustível PWR.

    Propriedades termofísicas (combustível e revestimento) são carregadas do banco
    modular `materials.yaml` via `fuel_material` e `clad_material`, sem constantes
    hardcoded no núcleo numérico.
    """

    r_fuel: float = 4.095e-3         # Raio da pastilha [m]
    r_clad_inner: float = 4.180e-3   # Raio interno do revestimento [m]
    r_clad_outer: float = 4.750e-3   # Raio externo do revestimento [m]
    h_gap: float = 10000.0           # Condutância térmica do gap de He [W/(m^2.K)]
    n_fuel_rings: int = 10           # Anéis radiais na pastilha
    n_clad_rings: int = 3            # Anéis radiais no revestimento
    constant_k: bool = False         # Se True, usa condutividades constantes (testes analíticos)
    k_fuel_const: float = 3.0        # [W/(m.K)]
    k_clad_const: float = 16.0       # [W/(m.K)]
    fuel_material: str = "uo2_95td"  # Chave no banco modular `materials.yaml`
    clad_material: str = "zircaloy_4"  # Chave no banco modular `materials.yaml`
    fuel_porosity: float | None = None  # Override opcional de porosidade p em [0, 0.5)
    materials_db_path: str | None = None  # YAML opcional de extensao/override de materiais
    # Extensoes transientes e tubo aquecedor PSBT (v0.4.0)
    rod_type: str = "pwr_pellet"  # "pwr_pellet" ou "heater_tube"
    r_inner_insulator: float = 0.0  # Raio interno do isolante (heater_tube; 0 = solido) [m]
    insulator_material: str | None = None  # Material isolante opcional (ex.: "boron_nitride")
    n_insulator_rings: int = 0  # Aneis radiais no isolante (heater_tube)
    r_clad_inner_z: tuple[float, ...] | None = None  # Raio interno axialmente variavel [m]
    constant_rho_cp: bool = False  # Se True, usa rho e cp constantes (testes analiticos)
    rho_fuel_const: float = 10412.0  # [kg/m^3]
    cp_fuel_const: float = 300.0  # [J/(kg.K)]
    rho_clad_const: float = 6560.0  # [kg/m^3]
    cp_clad_const: float = 330.0  # [J/(kg.K)]
    rho_ins_const: float = 2100.0  # [kg/m^3]
    cp_ins_const: float = 1200.0  # [J/(kg.K)]

    def __post_init__(self) -> None:
        rt = self.rod_type.strip().lower()
        if rt not in ("pwr_pellet", "heater_tube"):
            raise ValueError(f"rod_type invalido: '{self.rod_type}'. Use 'pwr_pellet' ou 'heater_tube'.")
        if rt == "heater_tube":
            if self.n_clad_rings < 1:
                raise ValueError("heater_tube requer n_clad_rings >= 1.")
            if not (0.0 < self.r_clad_inner < self.r_clad_outer):
                raise ValueError("heater_tube requer 0 < r_clad_inner < r_clad_outer.")
            if self.n_insulator_rings > 0:
                if not (0.0 <= self.r_inner_insulator < self.r_clad_inner):
                    raise ValueError(
                        "heater_tube com isolante requer 0 <= r_inner_insulator < r_clad_inner."
                    )
                if self.insulator_material is None and not (self.constant_k and self.constant_rho_cp):
                    raise ValueError(
                        "heater_tube com n_insulator_rings > 0 requer insulator_material "
                        "(ou constant_k=True e constant_rho_cp=True)."
                    )
            if self.r_clad_inner_z is not None:
                for val in self.r_clad_inner_z:
                    if not (0.0 <= val < self.r_clad_outer):
                        raise ValueError(
                            f"r_clad_inner_z contem valor fora de [0, r_clad_outer): {val}."
                        )

    @property
    def n_inner_rings(self) -> int:
        if self.rod_type.strip().lower() == "heater_tube":
            return self.n_insulator_rings
        return self.n_fuel_rings

    @property
    def n_radial(self) -> int:
        return self.n_inner_rings + self.n_clad_rings

    @classmethod
    def from_preset(
        cls,
        preset: str,
        *,
        materials_db_path: str | None = None,
        **overrides: object,
    ) -> FuelRodSpec:
        """Constrói uma `FuelRodSpec` a partir de um preset em `materials.yaml`."""
        db = MaterialDatabase.load(materials_db_path)
        rec = db.get_fuel_rod_preset(preset)
        kwargs: dict[str, object] = {
            "r_fuel": rec.r_fuel,
            "r_clad_inner": rec.r_clad_inner,
            "r_clad_outer": rec.r_clad_outer,
            "h_gap": rec.h_gap,
            "n_fuel_rings": rec.n_fuel_rings,
            "n_clad_rings": rec.n_clad_rings,
            "fuel_material": rec.fuel_material,
            "clad_material": rec.clad_material,
            "rod_type": rec.rod_type,
            "insulator_material": rec.insulator_material,
            "n_insulator_rings": rec.n_insulator_rings,
            "r_inner_insulator": rec.r_inner_insulator,
            "materials_db_path": materials_db_path,
        }
        kwargs.update(overrides)
        return cls(**kwargs)  # type: ignore[arg-type]

    def resolve_material_bank(self) -> CompiledMaterialBank:
        """Compila o par `(combustível, revestimento)` em arrays SoA contíguos para `@njit`."""
        db = MaterialDatabase.load(self.materials_db_path)
        fuel_tc = db.resolve_conductivity_spec(
            self.fuel_material,
            porosity_override=self.fuel_porosity,
            constant_k=self.constant_k,
            k_const=self.k_fuel_const,
        )
        clad_tc = db.resolve_conductivity_spec(
            self.clad_material,
            constant_k=self.constant_k,
            k_const=self.k_clad_const,
        )
        return db.compile_specs((fuel_tc, clad_tc))

    def resolve_full_material_bank(self) -> CompiledMaterialBank:
        """Compila `k(T)`, `rho` e `cp(T)` do par `(interno/combustivel, revestimento)` em SoA."""
        db = MaterialDatabase.load(self.materials_db_path)
        is_heater = self.rod_type.strip().lower() == "heater_tube"
        clad_tc = db.resolve_conductivity_spec(
            self.clad_material,
            constant_k=self.constant_k,
            k_const=self.k_clad_const,
        )
        if self.constant_rho_cp:
            clad_rho = float(self.rho_clad_const)
            clad_cp = ThermalConductivitySpec(law="constant", k_const=float(self.cp_clad_const))
        else:
            clad_rho = db.get(self.clad_material).density_ref
            clad_cp = db.resolve_cp_spec(self.clad_material)

        if is_heater:
            if self.n_insulator_rings > 0 and self.insulator_material is not None:
                in_tc = db.resolve_conductivity_spec(
                    self.insulator_material,
                    constant_k=self.constant_k,
                    k_const=self.k_fuel_const,
                )
                if self.constant_rho_cp:
                    in_rho = float(self.rho_ins_const)
                    in_cp = ThermalConductivitySpec(
                        law="constant", k_const=float(self.cp_ins_const)
                    )
                else:
                    in_rho = db.get(self.insulator_material).density_ref
                    in_cp = db.resolve_cp_spec(self.insulator_material)
            else:
                in_tc = (
                    ThermalConductivitySpec(law="constant", k_const=float(self.k_fuel_const))
                    if self.constant_k
                    else clad_tc
                )
                in_rho = float(self.rho_ins_const) if self.constant_rho_cp else clad_rho
                in_cp = (
                    ThermalConductivitySpec(law="constant", k_const=float(self.cp_ins_const))
                    if self.constant_rho_cp
                    else clad_cp
                )
        else:
            in_tc = db.resolve_conductivity_spec(
                self.fuel_material,
                porosity_override=self.fuel_porosity,
                constant_k=self.constant_k,
                k_const=self.k_fuel_const,
            )
            if self.constant_rho_cp:
                in_rho = float(self.rho_fuel_const)
                in_cp = ThermalConductivitySpec(
                    law="constant", k_const=float(self.cp_fuel_const)
                )
            else:
                in_rho = db.get(self.fuel_material).density_ref
                in_cp = db.resolve_cp_spec(self.fuel_material)

        return db.compile_thermal_specs(
            (in_tc, clad_tc),
            (in_rho, clad_rho),
            (in_cp, clad_cp),
        )


@dataclass
class FuelRodState:
    """Campos térmicos 3D das varetas em layout SoA (planos axiais x varetas x anéis)."""

    t_radial: NDArray[np.float64]           # Shape: (n_z, n_rods_tot, n_radial) [K]
    t_fuel_centerline: NDArray[np.float64]  # Shape: (n_z, n_rods_tot) [K]
    t_fuel_surface: NDArray[np.float64]     # Shape: (n_z, n_rods_tot) [K]
    t_fuel_avg: NDArray[np.float64]         # Shape: (n_z, n_rods_tot) [K]
    t_fuel_doppler: NDArray[np.float64]     # Shape: (n_z, n_rods_tot) [K] (Rowlands)
    t_clad_inner: NDArray[np.float64]       # Shape: (n_z, n_rods_tot) [K]
    t_clad_outer: NDArray[np.float64]       # Shape: (n_z, n_rods_tot) [K]
    htc: NDArray[np.float64]                # Shape: (n_z, n_rods_tot) [W/(m^2.K)]
    linear_power: NDArray[np.float64]       # Shape: (n_z, n_rods_tot) [W/m] (q'_gen)
    is_guide_tube: NDArray[np.bool_] | None = None  # Shape: (n_rods_tot,)
    wall_linear_power: NDArray[np.float64] | None = None  # Shape: (n_z, n_rods_tot) [W/m] (q'_wall)

    def copy(self) -> FuelRodState:
        return FuelRodState(
            t_radial=np.ascontiguousarray(self.t_radial, dtype=np.float64).copy(),
            t_fuel_centerline=np.ascontiguousarray(self.t_fuel_centerline, dtype=np.float64).copy(),
            t_fuel_surface=np.ascontiguousarray(self.t_fuel_surface, dtype=np.float64).copy(),
            t_fuel_avg=np.ascontiguousarray(self.t_fuel_avg, dtype=np.float64).copy(),
            t_fuel_doppler=np.ascontiguousarray(self.t_fuel_doppler, dtype=np.float64).copy(),
            t_clad_inner=np.ascontiguousarray(self.t_clad_inner, dtype=np.float64).copy(),
            t_clad_outer=np.ascontiguousarray(self.t_clad_outer, dtype=np.float64).copy(),
            htc=np.ascontiguousarray(self.htc, dtype=np.float64).copy(),
            linear_power=np.ascontiguousarray(self.linear_power, dtype=np.float64).copy(),
            is_guide_tube=(
                np.ascontiguousarray(self.is_guide_tube, dtype=np.bool_).copy()
                if self.is_guide_tube is not None
                else None
            ),
            wall_linear_power=(
                np.ascontiguousarray(self.wall_linear_power, dtype=np.float64).copy()
                if self.wall_linear_power is not None
                else None
            ),
        )


@njit(cache=True)
def evaluate_material_conductivity_kernel(
    t_k: float,
    mat_id: int,
    law_codes: np.ndarray,
    params: np.ndarray,
    tab_starts: np.ndarray,
    tab_lens: np.ndarray,
    tab_t: np.ndarray,
    tab_k: np.ndarray,
) -> float:
    """Avalia `k(T)` [W/(m.K)] de qualquer material compilado do banco YAML (SoA puro)."""
    law = law_codes[mat_id]
    if law == K_LAW_CONSTANT:
        return float(params[mat_id, 0])

    t_min = params[mat_id, 0]
    t_max = params[mat_id, 1]
    t = t_k
    if t < t_min:
        t = t_min
    elif t > t_max:
        t = t_max

    if law == K_LAW_POLYNOMIAL:
        val = params[mat_id, 2]
        t_pow = t
        n_cols = params.shape[1]
        for j in range(3, n_cols):
            c_j = params[mat_id, j]
            if c_j != 0.0:
                val += c_j * t_pow
            t_pow *= t
        return float(val)

    if law == K_LAW_FINK_MAXWELL_EUCKEN:
        tau = t * 1.0e-3
        a0 = params[mat_id, 2]
        a1 = params[mat_id, 3]
        a2 = params[mat_id, 4]
        b0 = params[mat_id, 5]
        b1 = params[mat_id, 6]
        b2 = params[mat_id, 7]
        por = params[mat_id, 8]
        beta = params[mat_id, 9]
        k100 = 100.0 / (a0 + a1 * tau + a2 * tau * tau) + (
            b0 / (tau ** b1)
        ) * math.exp(-b2 / tau)
        return float(k100 * (1.0 - por) / (1.0 + beta * por))

    # K_LAW_TABULATED: interpolacao linear por partes com busca binaria
    start = tab_starts[mat_id]
    length = tab_lens[mat_id]
    end = start + length - 1
    if t <= tab_t[start]:
        return float(tab_k[start])
    if t >= tab_t[end]:
        return float(tab_k[end])
    lo = start
    hi = end
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if tab_t[mid] <= t:
            lo = mid
        else:
            hi = mid
    frac = (t - tab_t[lo]) / (tab_t[hi] - tab_t[lo])
    return float(tab_k[lo] + frac * (tab_k[hi] - tab_k[lo]))


@njit(cache=True)
def _dittus_boelter_htc(
    mass_flow: float,
    area: float,
    dh: float,
    mu: float,
    k_fluid: float,
    cp: float,
) -> float:
    """Coeficiente convectivo monofásico [W/(m^2.K)] via Dittus-Boelter (aquecimento)."""
    re = abs(mass_flow) * dh / max(area * mu, 1e-12)
    if re < 2300.0:
        nu = 4.36
    else:
        pr = cp * mu / max(k_fluid, 1e-12)
        nu = 0.023 * (re ** 0.8) * (pr ** 0.4)
    return nu * k_fluid / dh


@njit(cache=True)
def _solve_tdma(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    x: np.ndarray,
) -> None:
    """Algoritmo de Thomas (TDMA) in-place para sistemas tridiagonais."""
    n = b.shape[0]
    c_star = np.empty(n, dtype=np.float64)
    d_star = np.empty(n, dtype=np.float64)

    inv_b0 = 1.0 / b[0]
    c_star[0] = c[0] * inv_b0
    d_star[0] = d[0] * inv_b0

    for i in range(1, n):
        denom = b[i] - a[i] * c_star[i - 1]
        inv_denom = 1.0 / denom
        c_star[i] = c[i] * inv_denom if i < n - 1 else 0.0
        d_star[i] = (d[i] - a[i] * d_star[i - 1]) * inv_denom

    x[n - 1] = d_star[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = d_star[i] - c_star[i] * x[i + 1]


@njit(cache=True)
def _solve_single_rod_slice_db_kernel(
    q_linear: float,
    t_bulk: float,
    h_conv: float,
    r_fuel: float,
    r_ci: float,
    r_co: float,
    h_gap: float,
    n_fuel: int,
    n_clad: int,
    fuel_mat_id: int,
    clad_mat_id: int,
    mat_law_codes: np.ndarray,
    mat_params: np.ndarray,
    mat_tab_starts: np.ndarray,
    mat_tab_lens: np.ndarray,
    mat_tab_t: np.ndarray,
    mat_tab_k: np.ndarray,
    t_out: np.ndarray,
    max_picard: int = 40,
    tol_k: float = 1e-7,
) -> tuple[float, float, float, float, float, float]:
    """Resolve condução radial 1D cilíndrica (combustível + gap + revestimento) via banco SoA.

    Retorna: (t_centerline, t_fuel_surf, t_fuel_avg, t_fuel_doppler, t_clad_in, t_clad_out).
    """
    dr_f = r_fuel / n_fuel
    dr_c = (r_co - r_ci) / n_clad
    two_pi = 2.0 * math.pi

    r_f_cent = np.empty(n_fuel, dtype=np.float64)
    vol_f = np.empty(n_fuel, dtype=np.float64)
    for k in range(n_fuel):
        r0 = k * dr_f
        r1 = (k + 1) * dr_f
        r_f_cent[k] = 0.5 * (r0 + r1)
        vol_f[k] = math.pi * (r1 * r1 - r0 * r0)

    q_vol = q_linear / (math.pi * r_fuel * r_fuel)

    # Temperatura externa do revestimento (condição de contorno convectiva exata)
    t_co = t_bulk + q_linear / (two_pi * r_co * h_conv)

    # Perfil no revestimento via resistência cilíndrica logarítmica exata (iterativo para k(T))
    t_clad_nodes = np.full(n_clad, t_co, dtype=np.float64)
    t_ci = t_co
    for _ in range(15):
        t_ci_prev = t_ci
        t_face_out = t_co
        for k in range(n_clad - 1, -1, -1):
            r0 = r_ci + k * dr_c
            r1 = r_ci + (k + 1) * dr_c
            kc = evaluate_material_conductivity_kernel(
                t_clad_nodes[k],
                clad_mat_id,
                mat_law_codes,
                mat_params,
                mat_tab_starts,
                mat_tab_lens,
                mat_tab_t,
                mat_tab_k,
            )
            dt_ring = q_linear * math.log(r1 / r0) / (two_pi * kc)
            t_face_in = t_face_out + dt_ring
            t_clad_nodes[k] = 0.5 * (t_face_in + t_face_out)
            t_face_out = t_face_in
        t_ci = t_face_out
        if abs(t_ci - t_ci_prev) < tol_k:
            break

    # Salto térmico exato no gap de gás (baseado na área externa da pastilha)
    t_fo = t_ci + q_linear / (two_pi * r_fuel * h_gap)

    # Perfil radial na pastilha via Volumes Finitos harmônicos + TDMA/Picard
    t_fuel = np.full(n_fuel, t_fo + 50.0, dtype=np.float64)
    a = np.zeros(n_fuel, dtype=np.float64)
    b = np.zeros(n_fuel, dtype=np.float64)
    c = np.zeros(n_fuel, dtype=np.float64)
    d = np.zeros(n_fuel, dtype=np.float64)
    k_val = np.empty(n_fuel, dtype=np.float64)

    for _ in range(max_picard):
        t_prev = t_fuel.copy()
        for k in range(n_fuel):
            k_val[k] = evaluate_material_conductivity_kernel(
                t_fuel[k],
                fuel_mat_id,
                mat_law_codes,
                mat_params,
                mat_tab_starts,
                mat_tab_lens,
                mat_tab_t,
                mat_tab_k,
            )

        for k in range(n_fuel):
            a[k] = 0.0
            c[k] = 0.0
            b[k] = 0.0
            d[k] = q_vol * vol_f[k]

            if k > 0:
                r_face = k * dr_f
                k_harm = 2.0 * k_val[k - 1] * k_val[k] / (k_val[k - 1] + k_val[k])
                g_left = two_pi * r_face * k_harm / dr_f
                a[k] = -g_left
                b[k] += g_left

            if k < n_fuel - 1:
                r_face = (k + 1) * dr_f
                k_harm = 2.0 * k_val[k] * k_val[k + 1] / (k_val[k] + k_val[k + 1])
                g_right = two_pi * r_face * k_harm / dr_f
                c[k] = -g_right
                b[k] += g_right
            else:
                g_surf = two_pi * r_fuel * k_val[k] / (0.5 * dr_f)
                b[k] += g_surf
                d[k] += g_surf * t_fo

        _solve_tdma(a, b, c, d, t_fuel)

        max_diff = 0.0
        for k in range(n_fuel):
            df = abs(t_fuel[k] - t_prev[k])
            if df > max_diff:
                max_diff = df
        if max_diff < tol_k:
            break

    vol_tot = math.pi * r_fuel * r_fuel
    t_avg = 0.0
    for k in range(n_fuel):
        t_avg += t_fuel[k] * vol_f[k]
    t_avg /= vol_tot

    if n_fuel >= 2:
        r0 = r_f_cent[0]
        r1 = r_f_cent[1]
        t_center = t_fuel[0] + (t_fuel[0] - t_fuel[1]) * (r0 * r0) / (r1 * r1 - r0 * r0)
    else:
        t_center = t_fuel[0]

    t_doppler = (4.0 / 9.0) * t_center + (5.0 / 9.0) * t_fo

    for k in range(n_fuel):
        t_out[k] = t_fuel[k]
    for k in range(n_clad):
        t_out[n_fuel + k] = t_clad_nodes[k]

    return t_center, t_fo, t_avg, t_doppler, t_ci, t_co


@njit(cache=True)
def _solve_single_rod_slice_kernel(
    q_linear: float,
    t_bulk: float,
    h_conv: float,
    r_fuel: float,
    r_ci: float,
    r_co: float,
    h_gap: float,
    n_fuel: int,
    n_clad: int,
    constant_k: bool,
    k_fuel_const: float,
    k_clad_const: float,
    t_out: np.ndarray,
    max_picard: int = 40,
    tol_k: float = 1e-7,
) -> tuple[float, float, float, float, float, float]:
    """Wrapper analítico de fatia radial 1D para condutividades constantes explícitas.

    Para propriedades variáveis k(T), utilize `solve_bundle_fuel_rods`, `solve_core_fuel_rods`
    ou `_solve_single_rod_slice_db_kernel` com um `CompiledMaterialBank` oriundo de `materials.yaml`.
    """
    if not constant_k:
        raise ValueError(
            "Propriedades k(T) variaveis devem ser fornecidas via MaterialDatabase e "
            "_solve_single_rod_slice_db_kernel (sem constantes hardcoded no codigo)."
        )
    law_codes = np.zeros(2, dtype=np.int32)
    params = np.zeros((2, N_MAT_PARAMS), dtype=np.float64)
    params[0, 0] = k_fuel_const
    params[1, 0] = k_clad_const
    tab_starts = np.zeros(2, dtype=np.int32)
    tab_lens = np.zeros(2, dtype=np.int32)
    tab_t = np.zeros(1, dtype=np.float64)
    tab_k = np.ones(1, dtype=np.float64)
    return _solve_single_rod_slice_db_kernel(
        q_linear,
        t_bulk,
        h_conv,
        r_fuel,
        r_ci,
        r_co,
        h_gap,
        n_fuel,
        n_clad,
        0,
        1,
        law_codes,
        params,
        tab_starts,
        tab_lens,
        tab_t,
        tab_k,
        t_out,
        max_picard,
        tol_k,
    )


@njit(cache=True)
def _solve_bundle_rods_kernel(
    n_z: int,
    rod_channels: np.ndarray,
    rod_weights: np.ndarray,
    is_guide_tube: np.ndarray,
    q_rod_flat: np.ndarray,
    area: np.ndarray,
    dh: np.ndarray,
    htc_grid_mult: np.ndarray,
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    mass_flow: np.ndarray,
    temperature: np.ndarray,
    mu_tab: np.ndarray,
    k_tab: np.ndarray,
    cp_tab: np.ndarray,
    t_sat_tab: np.ndarray,
    p_min: float,
    dp: float,
    h_min: float,
    dh_tab: float,
    r_fuel: float,
    r_ci: float,
    r_co: float,
    h_gap: float,
    n_fuel: int,
    n_clad: int,
    mat_law_codes: np.ndarray,
    mat_params: np.ndarray,
    mat_tab_starts: np.ndarray,
    mat_tab_lens: np.ndarray,
    mat_tab_t: np.ndarray,
    mat_tab_k: np.ndarray,
    t_radial: np.ndarray,
    t_centerline: np.ndarray,
    t_fuel_surf: np.ndarray,
    t_fuel_avg: np.ndarray,
    t_fuel_doppler: np.ndarray,
    t_clad_in: np.ndarray,
    t_clad_out: np.ndarray,
    htc_out: np.ndarray,
) -> None:
    """Resolve todas as varetas do feixe em todas as fatias axiais via banco SoA de materiais."""
    n_rods_tot = rod_channels.shape[0]
    n_adj = rod_channels.shape[1]
    two_pi_rco = 2.0 * math.pi * r_co
    n_radial = n_fuel + n_clad

    for n in range(n_z):
        for r in range(n_rods_tot):
            t_bulk = 0.0
            h_conv = 0.0
            p_avg_rod = 0.0

            for m in range(n_adj):
                ch = rod_channels[r, m]
                w = rod_weights[r, m]
                p_mid = 0.5 * (pressure[n, ch] + pressure[n + 1, ch])
                h_mid = 0.5 * (enthalpy[n, ch] + enthalpy[n + 1, ch])
                m_mid = 0.5 * (mass_flow[n, ch] + mass_flow[n + 1, ch])
                t_mid = 0.5 * (temperature[n, ch] + temperature[n + 1, ch])

                mu_f = _interp_bilinear(mu_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                k_f = _interp_bilinear(k_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                cp_f = _interp_bilinear(cp_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)

                h_ch = _dittus_boelter_htc(m_mid, area[ch], dh[ch], mu_f, k_f, cp_f)
                h_ch *= htc_grid_mult[n, ch]
                t_bulk += w * t_mid
                h_conv += w * h_ch
                p_avg_rod += w * p_mid

            if is_guide_tube[r] != 0:
                htc_out[n, r] = h_conv
                for k in range(n_radial):
                    t_radial[n, r, k] = t_bulk
                t_centerline[n, r] = t_bulk
                t_fuel_surf[n, r] = t_bulk
                t_fuel_avg[n, r] = t_bulk
                t_fuel_doppler[n, r] = t_bulk
                t_clad_in[n, r] = t_bulk
                t_clad_out[n, r] = t_bulk
                continue

            q_lin = q_rod_flat[n, r]
            q_flux_rod = q_lin / two_pi_rco
            if q_flux_rod > 0.0:
                t_sat_rod = interp_1d(t_sat_tab, p_avg_rod, p_min, dp)
                t_w_1ph = t_bulk + q_flux_rod / max(h_conv, 1e-6)
                t_w_nb = t_sat_rod + thom_boiling_wall_superheat(q_flux_rod, p_avg_rod)
                if t_w_1ph > t_w_nb:
                    h_conv = q_flux_rod / max(t_w_nb - t_bulk, 0.5)

            htc_out[n, r] = h_conv
            tc, tfs, tfa, tfd, tci, tco = _solve_single_rod_slice_db_kernel(
                q_lin,
                t_bulk,
                h_conv,
                r_fuel,
                r_ci,
                r_co,
                h_gap,
                n_fuel,
                n_clad,
                0,
                1,
                mat_law_codes,
                mat_params,
                mat_tab_starts,
                mat_tab_lens,
                mat_tab_t,
                mat_tab_k,
                t_radial[n, r, :],
            )
            t_centerline[n, r] = tc
            t_fuel_surf[n, r] = tfs
            t_fuel_avg[n, r] = tfa
            t_fuel_doppler[n, r] = tfd
            t_clad_in[n, r] = tci
            t_clad_out[n, r] = tco


def solve_bundle_fuel_rods(
    geom: SubchannelGeometry,
    state: SubchannelState,
    fluid: FluidTable2D,
    spec: FuelRodSpec,
    q_rod: NDArray[np.float64],
    n_rods_side: int,
    guide_tube_mask: NDArray[np.bool_] | None = None,
    *,
    two_phase: bool = False,
) -> FuelRodState:
    """Resolve a condução radial 1D para todas as varetas combustíveis de um feixe PWR."""
    n_z = geom.n_z
    n_rods_tot = n_rods_side * n_rods_side
    n_side_ch = n_rods_side + 1

    if guide_tube_mask is not None:
        gt_bool = np.asarray(guide_tube_mask, dtype=np.bool_)
        if gt_bool.shape != (n_rods_side, n_rods_side):
            raise ValueError(
                f"guide_tube_mask deve ter shape ({n_rods_side}, {n_rods_side}), "
                f"recebido {gt_bool.shape}."
            )
        is_gt_bool_flat = np.ascontiguousarray(gt_bool.reshape(n_rods_tot), dtype=np.bool_)
    else:
        is_gt_bool_flat = np.zeros(n_rods_tot, dtype=np.bool_)

    is_gt_i8 = np.ascontiguousarray(is_gt_bool_flat.astype(np.int8))

    rod_channels = np.empty((n_rods_tot, 4), dtype=np.int32)
    rod_weights = np.full((n_rods_tot, 4), 0.25, dtype=np.float64)
    for ry in range(n_rods_side):
        for rx in range(n_rods_side):
            r_id = ry * n_rods_side + rx
            rod_channels[r_id, 0] = ry * n_side_ch + rx
            rod_channels[r_id, 1] = ry * n_side_ch + (rx + 1)
            rod_channels[r_id, 2] = (ry + 1) * n_side_ch + rx
            rod_channels[r_id, 3] = (ry + 1) * n_side_ch + (rx + 1)

    q_flat = np.ascontiguousarray(q_rod.reshape(n_z, n_rods_tot), dtype=np.float64).copy()
    if np.any(is_gt_bool_flat):
        q_flat[:, is_gt_bool_flat] = 0.0

    if spec.rod_type.strip().lower() == "heater_tube":
        return solve_bundle_fuel_rods_transient(
            geom,
            state,
            fluid,
            spec,
            q_flat,
            None,
            0.0,
            n_rods_side,
            guide_tube_mask=guide_tube_mask,
            two_phase=two_phase,
        )

    mat_bank = spec.resolve_material_bank()

    t_radial = np.empty((n_z, n_rods_tot, spec.n_radial), dtype=np.float64)
    t_centerline = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_fuel_surf = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_fuel_avg = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_fuel_doppler = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_clad_in = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_clad_out = np.empty((n_z, n_rods_tot), dtype=np.float64)
    htc_out = np.empty((n_z, n_rods_tot), dtype=np.float64)

    if geom.has_axial_deformation:
        _solve_bundle_rods_2d_geom_kernel(
            n_z,
            rod_channels,
            rod_weights,
            is_gt_i8,
            q_flat,
            geom.effective_area_2d(),
            geom.effective_dh_2d(),
            geom.htc_grid_mult,
            state.pressure,
            state.enthalpy,
            state.mass_flow,
            state.temperature,
            fluid.mu,
            fluid.k,
            fluid.cp,
            fluid.t_sat,
            fluid.p_min,
            fluid.dp,
            fluid.h_min,
            fluid.dh,
            spec.r_fuel,
            spec.r_clad_inner,
            spec.r_clad_outer,
            spec.h_gap,
            spec.n_fuel_rings,
            spec.n_clad_rings,
            mat_bank.law_codes,
            mat_bank.params,
            mat_bank.tab_starts,
            mat_bank.tab_lens,
            mat_bank.tab_t,
            mat_bank.tab_k,
            t_radial,
            t_centerline,
            t_fuel_surf,
            t_fuel_avg,
            t_fuel_doppler,
            t_clad_in,
            t_clad_out,
            htc_out,
        )
    else:
        _solve_bundle_rods_kernel(
            n_z,
            rod_channels,
            rod_weights,
            is_gt_i8,
            q_flat,
            geom.area,
            geom.dh,
            geom.htc_grid_mult,
            state.pressure,
            state.enthalpy,
            state.mass_flow,
            state.temperature,
            fluid.mu,
            fluid.k,
            fluid.cp,
            fluid.t_sat,
            fluid.p_min,
            fluid.dp,
            fluid.h_min,
            fluid.dh,
            spec.r_fuel,
            spec.r_clad_inner,
            spec.r_clad_outer,
            spec.h_gap,
            spec.n_fuel_rings,
            spec.n_clad_rings,
            mat_bank.law_codes,
            mat_bank.params,
            mat_bank.tab_starts,
            mat_bank.tab_lens,
            mat_bank.tab_t,
            mat_bank.tab_k,
            t_radial,
            t_centerline,
            t_fuel_surf,
            t_fuel_avg,
            t_fuel_doppler,
            t_clad_in,
            t_clad_out,
            htc_out,
        )

    ch_counts = np.zeros(geom.n_ch, dtype=np.float64)
    state.t_clad_outer.fill(0.0)
    state.t_fuel_avg.fill(0.0)
    for r_id in range(n_rods_tot):
        if is_gt_bool_flat[r_id]:
            continue
        for m in range(4):
            ch = int(rod_channels[r_id, m])
            state.t_clad_outer[:, ch] += t_clad_out[:, r_id]
            state.t_fuel_avg[:, ch] += t_fuel_doppler[:, r_id]
            ch_counts[ch] += 1.0
    valid = ch_counts > 0.0
    state.t_clad_outer[:, valid] /= ch_counts[valid]
    state.t_fuel_avg[:, valid] /= ch_counts[valid]
    if not np.all(valid):
        t_mid = 0.5 * (state.temperature[:-1, :] + state.temperature[1:, :])
        state.t_clad_outer[:, ~valid] = t_mid[:, ~valid]
        state.t_fuel_avg[:, ~valid] = t_mid[:, ~valid]

    return FuelRodState(
        t_radial=t_radial,
        t_fuel_centerline=t_centerline,
        t_fuel_surface=t_fuel_surf,
        t_fuel_avg=t_fuel_avg,
        t_fuel_doppler=t_fuel_doppler,
        t_clad_inner=t_clad_in,
        t_clad_outer=t_clad_out,
        htc=htc_out,
        linear_power=q_flat,
        is_guide_tube=is_gt_bool_flat,
        wall_linear_power=q_flat.copy(),
    )


@njit(cache=True)
def _solve_core_rods_csr_kernel(
    n_z: int,
    rod_ch_ptr: np.ndarray,
    rod_ch_indices: np.ndarray,
    rod_ch_weights: np.ndarray,
    is_guide_tube: np.ndarray,
    q_rod_flat: np.ndarray,
    area: np.ndarray,
    dh: np.ndarray,
    htc_grid_mult: np.ndarray,
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    mass_flow: np.ndarray,
    temperature: np.ndarray,
    mu_tab: np.ndarray,
    k_tab: np.ndarray,
    cp_tab: np.ndarray,
    t_sat_tab: np.ndarray,
    p_min: float,
    dp: float,
    h_min: float,
    dh_tab: float,
    r_fuel_arr: np.ndarray,
    r_ci_arr: np.ndarray,
    r_co_arr: np.ndarray,
    h_gap_arr: np.ndarray,
    rod_fuel_mat_id: np.ndarray,
    rod_clad_mat_id: np.ndarray,
    n_fuel: int,
    n_clad: int,
    mat_law_codes: np.ndarray,
    mat_params: np.ndarray,
    mat_tab_starts: np.ndarray,
    mat_tab_lens: np.ndarray,
    mat_tab_t: np.ndarray,
    mat_tab_k: np.ndarray,
    t_radial: np.ndarray,
    t_centerline: np.ndarray,
    t_fuel_surf: np.ndarray,
    t_fuel_avg: np.ndarray,
    t_fuel_doppler: np.ndarray,
    t_clad_in: np.ndarray,
    t_clad_out: np.ndarray,
    htc_out: np.ndarray,
) -> None:
    """Resolve condução radial 1D em topologia CSR arbitrária vareta <-> subcanais."""
    n_rods_tot = rod_ch_ptr.shape[0] - 1
    n_radial = n_fuel + n_clad

    for r in range(n_rods_tot):
        p0 = rod_ch_ptr[r]
        p1 = rod_ch_ptr[r + 1]
        r_fuel = r_fuel_arr[r]
        r_ci = r_ci_arr[r]
        r_co = r_co_arr[r]
        h_gap = h_gap_arr[r]
        f_mid = int(rod_fuel_mat_id[r])
        c_mid = int(rod_clad_mat_id[r])
        two_pi_rco = 2.0 * math.pi * r_co
        for n in range(n_z):
            t_bulk = 0.0
            h_conv = 0.0
            p_avg_rod = 0.0
            for idx in range(p0, p1):
                ch = rod_ch_indices[idx]
                w = rod_ch_weights[idx]
                p_mid = 0.5 * (pressure[n, ch] + pressure[n + 1, ch])
                h_mid = 0.5 * (enthalpy[n, ch] + enthalpy[n + 1, ch])
                m_mid = 0.5 * (mass_flow[n, ch] + mass_flow[n + 1, ch])
                t_mid = 0.5 * (temperature[n, ch] + temperature[n + 1, ch])

                mu_f = _interp_bilinear(mu_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                k_f = _interp_bilinear(k_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                cp_f = _interp_bilinear(cp_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)

                h_ch = _dittus_boelter_htc(m_mid, area[ch], dh[ch], mu_f, k_f, cp_f)
                h_ch *= htc_grid_mult[n, ch]
                t_bulk += w * t_mid
                h_conv += w * h_ch
                p_avg_rod += w * p_mid

            if is_guide_tube[r] != 0:
                htc_out[n, r] = h_conv
                for k in range(n_radial):
                    t_radial[n, r, k] = t_bulk
                t_centerline[n, r] = t_bulk
                t_fuel_surf[n, r] = t_bulk
                t_fuel_avg[n, r] = t_bulk
                t_fuel_doppler[n, r] = t_bulk
                t_clad_in[n, r] = t_bulk
                t_clad_out[n, r] = t_bulk
                continue

            q_lin = q_rod_flat[n, r]
            q_flux_rod = q_lin / two_pi_rco
            if q_flux_rod > 0.0:
                t_sat_rod = interp_1d(t_sat_tab, p_avg_rod, p_min, dp)
                t_w_1ph = t_bulk + q_flux_rod / max(h_conv, 1e-6)
                t_w_nb = t_sat_rod + thom_boiling_wall_superheat(q_flux_rod, p_avg_rod)
                if t_w_1ph > t_w_nb:
                    h_conv = q_flux_rod / max(t_w_nb - t_bulk, 0.5)

            htc_out[n, r] = h_conv
            tc, tfs, tfa, tfd, tci, tco = _solve_single_rod_slice_db_kernel(
                q_lin,
                t_bulk,
                h_conv,
                r_fuel,
                r_ci,
                r_co,
                h_gap,
                n_fuel,
                n_clad,
                f_mid,
                c_mid,
                mat_law_codes,
                mat_params,
                mat_tab_starts,
                mat_tab_lens,
                mat_tab_t,
                mat_tab_k,
                t_radial[n, r, :],
            )
            t_centerline[n, r] = tc
            t_fuel_surf[n, r] = tfs
            t_fuel_avg[n, r] = tfa
            t_fuel_doppler[n, r] = tfd
            t_clad_in[n, r] = tci
            t_clad_out[n, r] = tco


@njit(cache=True, parallel=True)
def _solve_core_rods_csr_kernel_parallel(
    n_z: int,
    rod_ch_ptr: np.ndarray,
    rod_ch_indices: np.ndarray,
    rod_ch_weights: np.ndarray,
    is_guide_tube: np.ndarray,
    q_rod_flat: np.ndarray,
    area: np.ndarray,
    dh: np.ndarray,
    htc_grid_mult: np.ndarray,
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    mass_flow: np.ndarray,
    temperature: np.ndarray,
    mu_tab: np.ndarray,
    k_tab: np.ndarray,
    cp_tab: np.ndarray,
    t_sat_tab: np.ndarray,
    p_min: float,
    dp: float,
    h_min: float,
    dh_tab: float,
    r_fuel_arr: np.ndarray,
    r_ci_arr: np.ndarray,
    r_co_arr: np.ndarray,
    h_gap_arr: np.ndarray,
    rod_fuel_mat_id: np.ndarray,
    rod_clad_mat_id: np.ndarray,
    n_fuel: int,
    n_clad: int,
    mat_law_codes: np.ndarray,
    mat_params: np.ndarray,
    mat_tab_starts: np.ndarray,
    mat_tab_lens: np.ndarray,
    mat_tab_t: np.ndarray,
    mat_tab_k: np.ndarray,
    t_radial: np.ndarray,
    t_centerline: np.ndarray,
    t_fuel_surf: np.ndarray,
    t_fuel_avg: np.ndarray,
    t_fuel_doppler: np.ndarray,
    t_clad_in: np.ndarray,
    t_clad_out: np.ndarray,
    htc_out: np.ndarray,
) -> None:
    """Versão paralela (prange sobre N_rods) da condução radial 1D em topologia CSR."""
    n_rods_tot = rod_ch_ptr.shape[0] - 1
    n_radial = n_fuel + n_clad

    for r in prange(n_rods_tot):
        p0 = rod_ch_ptr[r]
        p1 = rod_ch_ptr[r + 1]
        r_fuel = r_fuel_arr[r]
        r_ci = r_ci_arr[r]
        r_co = r_co_arr[r]
        h_gap = h_gap_arr[r]
        f_mid = int(rod_fuel_mat_id[r])
        c_mid = int(rod_clad_mat_id[r])
        two_pi_rco = 2.0 * math.pi * r_co
        for n in range(n_z):
            t_bulk = 0.0
            h_conv = 0.0
            p_avg_rod = 0.0
            for idx in range(p0, p1):
                ch = rod_ch_indices[idx]
                w = rod_ch_weights[idx]
                p_mid = 0.5 * (pressure[n, ch] + pressure[n + 1, ch])
                h_mid = 0.5 * (enthalpy[n, ch] + enthalpy[n + 1, ch])
                m_mid = 0.5 * (mass_flow[n, ch] + mass_flow[n + 1, ch])
                t_mid = 0.5 * (temperature[n, ch] + temperature[n + 1, ch])

                mu_f = _interp_bilinear(mu_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                k_f = _interp_bilinear(k_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                cp_f = _interp_bilinear(cp_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)

                h_ch = _dittus_boelter_htc(m_mid, area[ch], dh[ch], mu_f, k_f, cp_f)
                h_ch *= htc_grid_mult[n, ch]
                t_bulk += w * t_mid
                h_conv += w * h_ch
                p_avg_rod += w * p_mid

            if is_guide_tube[r] != 0:
                htc_out[n, r] = h_conv
                for k in range(n_radial):
                    t_radial[n, r, k] = t_bulk
                t_centerline[n, r] = t_bulk
                t_fuel_surf[n, r] = t_bulk
                t_fuel_avg[n, r] = t_bulk
                t_fuel_doppler[n, r] = t_bulk
                t_clad_in[n, r] = t_bulk
                t_clad_out[n, r] = t_bulk
                continue

            q_lin = q_rod_flat[n, r]
            q_flux_rod = q_lin / two_pi_rco
            if q_flux_rod > 0.0:
                t_sat_rod = interp_1d(t_sat_tab, p_avg_rod, p_min, dp)
                t_w_1ph = t_bulk + q_flux_rod / max(h_conv, 1e-6)
                t_w_nb = t_sat_rod + thom_boiling_wall_superheat(q_flux_rod, p_avg_rod)
                if t_w_1ph > t_w_nb:
                    h_conv = q_flux_rod / max(t_w_nb - t_bulk, 0.5)

            htc_out[n, r] = h_conv
            tc, tfs, tfa, tfd, tci, tco = _solve_single_rod_slice_db_kernel(
                q_lin,
                t_bulk,
                h_conv,
                r_fuel,
                r_ci,
                r_co,
                h_gap,
                n_fuel,
                n_clad,
                f_mid,
                c_mid,
                mat_law_codes,
                mat_params,
                mat_tab_starts,
                mat_tab_lens,
                mat_tab_t,
                mat_tab_k,
                t_radial[n, r, :],
            )
            t_centerline[n, r] = tc
            t_fuel_surf[n, r] = tfs
            t_fuel_avg[n, r] = tfa
            t_fuel_doppler[n, r] = tfd
            t_clad_in[n, r] = tci
            t_clad_out[n, r] = tco


@njit(cache=True)
def _aggregate_rods_to_channels_kernel(
    n_z: int,
    n_ch: int,
    rod_ch_ptr: np.ndarray,
    rod_ch_indices: np.ndarray,
    rod_ch_weights: np.ndarray,
    rod_multiplicity: np.ndarray,
    is_guide_tube: np.ndarray,
    t_clad_out_rod: np.ndarray,
    t_fuel_doppler_rod: np.ndarray,
    temperature: np.ndarray,
    t_clad_ch_out: np.ndarray,
    t_fuel_ch_out: np.ndarray,
) -> None:
    """Agrega temperaturas das varetas combustíveis de volta para os subcanais."""
    n_rods_tot = rod_ch_ptr.shape[0] - 1
    ch_w_sum = np.zeros(n_ch, dtype=np.float64)
    t_clad_ch_out.fill(0.0)
    t_fuel_ch_out.fill(0.0)

    for r in range(n_rods_tot):
        if is_guide_tube[r] != 0:
            continue
        mult = rod_multiplicity[r]
        if mult <= 0.0:
            continue
        for idx in range(rod_ch_ptr[r], rod_ch_ptr[r + 1]):
            ch = rod_ch_indices[idx]
            w = mult * rod_ch_weights[idx]
            ch_w_sum[ch] += w
            for n in range(n_z):
                t_clad_ch_out[n, ch] += w * t_clad_out_rod[n, r]
                t_fuel_ch_out[n, ch] += w * t_fuel_doppler_rod[n, r]

    for ch in range(n_ch):
        ws = ch_w_sum[ch]
        if ws > 0.0:
            inv_w = 1.0 / ws
            for n in range(n_z):
                t_clad_ch_out[n, ch] *= inv_w
                t_fuel_ch_out[n, ch] *= inv_w
        else:
            for n in range(n_z):
                t_mid = 0.5 * (temperature[n, ch] + temperature[n + 1, ch])
                t_clad_ch_out[n, ch] = t_mid
                t_fuel_ch_out[n, ch] = t_mid


def solve_core_fuel_rods(
    geom: SubchannelGeometry,
    state: SubchannelState,
    fluid: FluidTable2D,
    spec: FuelRodSpec,
    q_rod_flat: NDArray[np.float64],
    rod_ch_ptr: NDArray[np.int32],
    rod_ch_indices: NDArray[np.int32],
    rod_ch_weights: NDArray[np.float64],
    *,
    is_guide_tube: NDArray[np.bool_] | None = None,
    rod_multiplicity: NDArray[np.float64] | None = None,
    rod_r_fuel: NDArray[np.float64] | None = None,
    rod_r_clad_inner: NDArray[np.float64] | None = None,
    rod_r_clad_outer: NDArray[np.float64] | None = None,
    rod_h_gap: NDArray[np.float64] | None = None,
    material_bank: CompiledMaterialBank | None = None,
    rod_fuel_mat_id: NDArray[np.int32] | None = None,
    rod_clad_mat_id: NDArray[np.int32] | None = None,
    parallel: bool = True,
    two_phase: bool = False,
) -> FuelRodState:
    """Resolve condução radial 1D para varetas em topologia SoA arbitrária (núcleo multi-escala)."""
    n_z = geom.n_z
    n_rods_tot = int(rod_ch_ptr.shape[0] - 1)
    q_arr = np.ascontiguousarray(q_rod_flat, dtype=np.float64).copy()
    if q_arr.shape != (n_z, n_rods_tot):
        raise ValueError(
            f"q_rod_flat deve ter shape ({n_z}, {n_rods_tot}), recebido {q_arr.shape}."
        )

    if is_guide_tube is not None:
        is_gt_bool = np.ascontiguousarray(is_guide_tube, dtype=np.bool_)
        if is_gt_bool.shape != (n_rods_tot,):
            raise ValueError(
                f"is_guide_tube deve ter shape ({n_rods_tot},), recebido {is_gt_bool.shape}."
            )
    else:
        is_gt_bool = np.zeros(n_rods_tot, dtype=np.bool_)

    if rod_multiplicity is not None:
        mult_arr = np.ascontiguousarray(rod_multiplicity, dtype=np.float64)
        if mult_arr.shape != (n_rods_tot,):
            raise ValueError(
                f"rod_multiplicity deve ter shape ({n_rods_tot},), recebido {mult_arr.shape}."
            )
    else:
        mult_arr = np.ones(n_rods_tot, dtype=np.float64)

    r_fuel_arr = (
        np.ascontiguousarray(rod_r_fuel, dtype=np.float64)
        if rod_r_fuel is not None
        else np.full(n_rods_tot, spec.r_fuel, dtype=np.float64)
    )
    r_ci_arr = (
        np.ascontiguousarray(rod_r_clad_inner, dtype=np.float64)
        if rod_r_clad_inner is not None
        else np.full(n_rods_tot, spec.r_clad_inner, dtype=np.float64)
    )
    r_co_arr = (
        np.ascontiguousarray(rod_r_clad_outer, dtype=np.float64)
        if rod_r_clad_outer is not None
        else np.full(n_rods_tot, spec.r_clad_outer, dtype=np.float64)
    )
    h_gap_arr = (
        np.ascontiguousarray(rod_h_gap, dtype=np.float64)
        if rod_h_gap is not None
        else np.full(n_rods_tot, spec.h_gap, dtype=np.float64)
    )
    for arr_name, arr_v in (
        ("rod_r_fuel", r_fuel_arr),
        ("rod_r_clad_inner", r_ci_arr),
        ("rod_r_clad_outer", r_co_arr),
        ("rod_h_gap", h_gap_arr),
    ):
        if arr_v.shape != (n_rods_tot,):
            raise ValueError(
                f"{arr_name} deve ter shape ({n_rods_tot},), recebido {arr_v.shape}."
            )
    if spec.rod_type.strip().lower() != "heater_tube":
        if (
            np.any(r_fuel_arr <= 0.0)
            or np.any(r_ci_arr <= r_fuel_arr)
            or np.any(r_co_arr <= r_ci_arr)
        ):
            raise ValueError(
                "Raios por vareta devem satisfazer 0 < r_fuel < r_clad_inner < r_clad_outer."
            )
    else:
        if np.any(r_ci_arr <= 0.0) or np.any(r_co_arr <= r_ci_arr):
            raise ValueError(
                "Raios do tubo aquecedor devem satisfazer 0 < r_clad_inner < r_clad_outer."
            )
    if np.any(h_gap_arr <= 0.0):
        raise ValueError("rod_h_gap deve ser estritamente positivo (> 0 W/(m^2*K)).")

    mat_bank = material_bank if material_bank is not None else spec.resolve_material_bank()
    if spec.rod_type.strip().lower() == "heater_tube":
        return solve_core_fuel_rods_transient(
            geom,
            state,
            fluid,
            spec,
            q_arr,
            None,
            0.0,
            rod_ch_ptr,
            rod_ch_indices,
            rod_ch_weights,
            is_guide_tube=is_guide_tube,
            rod_multiplicity=rod_multiplicity,
            rod_r_fuel=rod_r_fuel,
            rod_r_clad_inner=rod_r_clad_inner,
            rod_r_clad_outer=rod_r_clad_outer,
            rod_h_gap=rod_h_gap,
            material_bank=(
                material_bank
                if (material_bank is not None and material_bank.density.size > 0)
                else spec.resolve_full_material_bank()
            ),
            rod_fuel_mat_id=rod_fuel_mat_id,
            rod_clad_mat_id=rod_clad_mat_id,
            parallel=parallel,
            two_phase=two_phase,
        )
    fuel_mat_ids = (
        np.ascontiguousarray(rod_fuel_mat_id, dtype=np.int32)
        if rod_fuel_mat_id is not None
        else np.zeros(n_rods_tot, dtype=np.int32)
    )
    clad_mat_ids = (
        np.ascontiguousarray(rod_clad_mat_id, dtype=np.int32)
        if rod_clad_mat_id is not None
        else np.ones(n_rods_tot, dtype=np.int32)
    )
    if fuel_mat_ids.shape != (n_rods_tot,) or clad_mat_ids.shape != (n_rods_tot,):
        raise ValueError(
            f"rod_fuel_mat_id e rod_clad_mat_id devem ter shape ({n_rods_tot},)."
        )

    if np.any(is_gt_bool):
        q_arr[:, is_gt_bool] = 0.0
    is_gt_i8 = np.ascontiguousarray(is_gt_bool.astype(np.int8))

    ptr_c = np.ascontiguousarray(rod_ch_ptr, dtype=np.int32)
    idx_c = np.ascontiguousarray(rod_ch_indices, dtype=np.int32)
    w_c = np.ascontiguousarray(rod_ch_weights, dtype=np.float64)

    t_radial = np.empty((n_z, n_rods_tot, spec.n_radial), dtype=np.float64)
    t_centerline = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_fuel_surf = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_fuel_avg = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_fuel_doppler = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_clad_in = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_clad_out = np.empty((n_z, n_rods_tot), dtype=np.float64)
    htc_out = np.empty((n_z, n_rods_tot), dtype=np.float64)

    if geom.has_axial_deformation:
        _solve_core_rods_csr_2d_geom_kernel(
            n_z,
            ptr_c,
            idx_c,
            w_c,
            is_gt_i8,
            q_arr,
            geom.effective_area_2d(),
            geom.effective_dh_2d(),
            geom.htc_grid_mult,
            state.pressure,
            state.enthalpy,
            state.mass_flow,
            state.temperature,
            fluid.mu,
            fluid.k,
            fluid.cp,
            fluid.t_sat,
            fluid.p_min,
            fluid.dp,
            fluid.h_min,
            fluid.dh,
            r_fuel_arr,
            r_ci_arr,
            r_co_arr,
            h_gap_arr,
            fuel_mat_ids,
            clad_mat_ids,
            spec.n_fuel_rings,
            spec.n_clad_rings,
            mat_bank.law_codes,
            mat_bank.params,
            mat_bank.tab_starts,
            mat_bank.tab_lens,
            mat_bank.tab_t,
            mat_bank.tab_k,
            t_radial,
            t_centerline,
            t_fuel_surf,
            t_fuel_avg,
            t_fuel_doppler,
            t_clad_in,
            t_clad_out,
            htc_out,
        )
    else:
        kernel = (
            _solve_core_rods_csr_kernel_parallel
            if (parallel and n_rods_tot >= 64)
            else _solve_core_rods_csr_kernel
        )
        kernel(
            n_z,
            ptr_c,
            idx_c,
            w_c,
            is_gt_i8,
            q_arr,
            geom.area,
            geom.dh,
            geom.htc_grid_mult,
            state.pressure,
            state.enthalpy,
            state.mass_flow,
            state.temperature,
            fluid.mu,
            fluid.k,
            fluid.cp,
            fluid.t_sat,
            fluid.p_min,
            fluid.dp,
            fluid.h_min,
            fluid.dh,
            r_fuel_arr,
            r_ci_arr,
            r_co_arr,
            h_gap_arr,
            fuel_mat_ids,
            clad_mat_ids,
            spec.n_fuel_rings,
            spec.n_clad_rings,
            mat_bank.law_codes,
            mat_bank.params,
            mat_bank.tab_starts,
            mat_bank.tab_lens,
            mat_bank.tab_t,
            mat_bank.tab_k,
            t_radial,
            t_centerline,
            t_fuel_surf,
            t_fuel_avg,
            t_fuel_doppler,
            t_clad_in,
            t_clad_out,
            htc_out,
        )

    _aggregate_rods_to_channels_kernel(
        n_z,
        geom.n_ch,
        ptr_c,
        idx_c,
        w_c,
        mult_arr,
        is_gt_i8,
        t_clad_out,
        t_fuel_doppler,
        state.temperature,
        state.t_clad_outer,
        state.t_fuel_avg,
    )

    return FuelRodState(
        t_radial=t_radial,
        t_fuel_centerline=t_centerline,
        t_fuel_surface=t_fuel_surf,
        t_fuel_avg=t_fuel_avg,
        t_fuel_doppler=t_fuel_doppler,
        t_clad_inner=t_clad_in,
        t_clad_outer=t_clad_out,
        htc=htc_out,
        linear_power=q_arr,
        is_guide_tube=is_gt_bool,
        wall_linear_power=q_arr.copy(),
    )


# ============================================================================
# CONDUCAO RADIAL 1D TRANSIENTE ACOPLADA & TUBO AQUECEDOR PSBT (v0.4.0)
# ============================================================================


@njit(cache=True)
def evaluate_material_enthalpy_kernel(
    t_k: float,
    mat_id: int,
    law_codes: np.ndarray,
    params: np.ndarray,
    tab_starts: np.ndarray,
    tab_lens: np.ndarray,
    tab_t: np.ndarray,
    tab_v: np.ndarray,
) -> float:
    """Antiderivada exata `u(T) = int_0^T cp(s) ds` [J/kg] consistente com `evaluate_material_conductivity_kernel`."""
    law = law_codes[mat_id]
    if law == K_LAW_CONSTANT:
        return float(params[mat_id, 0] * t_k)

    t_min = params[mat_id, 0]
    t_max = params[mat_id, 1]

    if law == K_LAW_POLYNOMIAL:
        n_cols = params.shape[1]
        # Integral analitica de cp(s) = sum c_m s^m com extrapolacao constante fora de [t_min, t_max]
        if t_k <= t_min:
            cp_min = params[mat_id, 2]
            t_pow = t_min
            for j in range(3, n_cols):
                cj = params[mat_id, j]
                if cj != 0.0:
                    cp_min += cj * t_pow
                t_pow *= t_min
            return float(cp_min * t_k)
        tc = t_k if t_k <= t_max else t_max
        cp_min = params[mat_id, 2]
        t_pow = t_min
        for j in range(3, n_cols):
            cj = params[mat_id, j]
            if cj != 0.0:
                cp_min += cj * t_pow
            t_pow *= t_min
        # int_{t_min}^{tc} cp(s) ds
        integral = 0.0
        p_tc = tc
        p_tm = t_min
        for j in range(2, n_cols):
            cj = params[mat_id, j]
            deg = j - 1
            if cj != 0.0:
                integral += cj * (p_tc - p_tm) / float(deg)
            p_tc *= tc
            p_tm *= t_min
        u_val = cp_min * t_min + integral
        if t_k > t_max:
            cp_max = params[mat_id, 2]
            t_pow = t_max
            for j in range(3, n_cols):
                cj = params[mat_id, j]
                if cj != 0.0:
                    cp_max += cj * t_pow
                t_pow *= t_max
            u_val += cp_max * (t_k - t_max)
        return float(u_val)

    # K_LAW_TABULATED: integral trapezoidal exata por partes com extrapolacao constante
    start = tab_starts[mat_id]
    length = tab_lens[mat_id]
    end = start + length - 1
    t0_tab = tab_t[start]
    v0_tab = tab_v[start]
    if t_k <= t0_tab:
        return float(v0_tab * t_k)
    u_val = v0_tab * t0_tab
    for i in range(start, end):
        ta = tab_t[i]
        tb = tab_t[i + 1]
        va = tab_v[i]
        vb = tab_v[i + 1]
        if t_k <= tb:
            frac = (t_k - ta) / (tb - ta)
            vk = va + frac * (vb - va)
            u_val += 0.5 * (va + vk) * (t_k - ta)
            return float(u_val)
        u_val += 0.5 * (va + vb) * (tb - ta)
    u_val += tab_v[end] * (t_k - tab_t[end])
    return float(u_val)


@njit(cache=True)
def evaluate_effective_cp_kernel(
    t_new: float,
    t_old: float,
    mat_id: int,
    law_codes: np.ndarray,
    params: np.ndarray,
    tab_starts: np.ndarray,
    tab_lens: np.ndarray,
    tab_t: np.ndarray,
    tab_v: np.ndarray,
) -> float:
    """Calor especifico efetivo `cp_eff = (u(T_new) - u(T_old)) / (T_new - T_old)` [J/(kg.K)]."""
    dt_k = t_new - t_old
    if abs(dt_k) < 1.0e-9:
        return evaluate_material_conductivity_kernel(
            0.5 * (t_new + t_old),
            mat_id,
            law_codes,
            params,
            tab_starts,
            tab_lens,
            tab_t,
            tab_v,
        )
    u_new = evaluate_material_enthalpy_kernel(
        t_new, mat_id, law_codes, params, tab_starts, tab_lens, tab_t, tab_v
    )
    u_old = evaluate_material_enthalpy_kernel(
        t_old, mat_id, law_codes, params, tab_starts, tab_lens, tab_t, tab_v
    )
    cp_eff = (u_new - u_old) / dt_k
    return cp_eff if cp_eff > 1.0e-6 else 1.0e-6


@njit(cache=True)
def _evaluate_wall_bc_kernel(
    t_co: float,
    t_bulk: float,
    t_sat: float,
    p_pa: float,
    h_db: float,
    two_phase: bool,
    mode: int = 0,
) -> tuple[float, float, float]:
    """Condicao de contorno externa Robin nao-linear `(q_flux, dq_dT, h_eff)`.

    `mode == 0`: regime pre-CHF (Dittus-Boelter + ebulicao nucleada de Thom 1965 invertida).
    Gancho `mode` reservado para a curva pos-CHF em v0.6.0.
    """
    _ = mode
    h_safe = h_db if h_db > 1.0e-6 else 1.0e-6
    q_1ph = h_safe * (t_co - t_bulk)
    dq_1ph = h_safe

    if two_phase and t_co > t_sat:
        s_thom = 22.65 * math.exp(-p_pa / 8.7e6)
        c_thom = 1.0e6 / max(s_thom * s_thom, 1.0e-12)
        d_sat = t_co - t_sat
        q_nb = c_thom * d_sat * d_sat
        dq_nb = 2.0 * c_thom * d_sat
        if q_nb > q_1ph:
            h_eff = q_nb / max(t_co - t_bulk, 0.5)
            return q_nb, dq_nb, h_eff

    return q_1ph, dq_1ph, h_safe


@njit(cache=True)
def _solve_single_rod_slice_coupled_kernel(
    q_gen_linear: float,
    t_bulk: float,
    t_sat: float,
    p_pa: float,
    h_db: float,
    two_phase: bool,
    rod_type_code: int,  # 0 = pwr_pellet, 1 = heater_tube
    r_inner: float,  # r_fuel (pwr_pellet) ou r_inner_insulator (heater_tube)
    r_ci: float,
    r_co: float,
    h_gap: float,
    n_in: int,  # n_fuel (pwr_pellet) ou n_insulator (heater_tube)
    n_clad: int,
    inv_dt: float,  # 0.0 para estacionario
    t_old_rad: np.ndarray,
    in_mat_id: int,
    clad_mat_id: int,
    mat_law_codes: np.ndarray,
    mat_params: np.ndarray,
    mat_tab_starts: np.ndarray,
    mat_tab_lens: np.ndarray,
    mat_tab_t: np.ndarray,
    mat_tab_k: np.ndarray,
    mat_density: np.ndarray,
    cp_law_codes: np.ndarray,
    cp_params: np.ndarray,
    cp_tab_starts: np.ndarray,
    cp_tab_lens: np.ndarray,
    cp_tab_t: np.ndarray,
    cp_tab_v: np.ndarray,
    t_out: np.ndarray,
    max_picard: int = 60,
    tol_k: float = 1.0e-8,
) -> tuple[float, float, float, float, float, float, float, float]:
    """TDMA radial unico acoplado (`pwr_pellet` ou `heater_tube`, estacionario ou transiente).

    Retorna:
    `(t_center, t_inner_surf, t_inner_avg, t_doppler, t_clad_in, t_clad_out, h_eff, q_wall_lin)`.
    """
    n_tot = n_in + n_clad
    two_pi = 2.0 * math.pi

    r0_arr = np.empty(n_tot, dtype=np.float64)
    r1_arr = np.empty(n_tot, dtype=np.float64)
    rc_arr = np.empty(n_tot, dtype=np.float64)
    vol_arr = np.empty(n_tot, dtype=np.float64)
    q_src = np.zeros(n_tot, dtype=np.float64)
    mat_ids = np.empty(n_tot, dtype=np.int32)

    if rod_type_code == 0:
        # pwr_pellet: pastilha [0, r_inner] + gap + revestimento [r_ci, r_co]
        dr_in = r_inner / float(n_in)
        q_vol_f = q_gen_linear / max(math.pi * r_inner * r_inner, 1.0e-18)
        for k in range(n_in):
            ra = float(k) * dr_in
            rb = float(k + 1) * dr_in
            r0_arr[k] = ra
            r1_arr[k] = rb
            rc_arr[k] = 0.5 * (ra + rb)
            vol_arr[k] = math.pi * (rb * rb - ra * ra)
            q_src[k] = q_vol_f * vol_arr[k]
            mat_ids[k] = in_mat_id
    else:
        # heater_tube: isolante opcional [r_inner, r_ci] + parede aquecida [r_ci, r_co]
        if n_in > 0:
            dr_in = (r_ci - r_inner) / float(n_in)
            for k in range(n_in):
                ra = r_inner + float(k) * dr_in
                rb = r_inner + float(k + 1) * dr_in
                r0_arr[k] = ra
                r1_arr[k] = rb
                rc_arr[k] = 0.5 * (ra + rb)
                vol_arr[k] = math.pi * (rb * rb - ra * ra)
                q_src[k] = 0.0
                mat_ids[k] = in_mat_id

    dr_c = (r_co - r_ci) / float(n_clad)
    area_clad = math.pi * (r_co * r_co - r_ci * r_ci)
    q_vol_c = (q_gen_linear / max(area_clad, 1.0e-18)) if rod_type_code == 1 else 0.0
    for j in range(n_clad):
        k = n_in + j
        ra = r_ci + float(j) * dr_c
        rb = r_ci + float(j + 1) * dr_c
        r0_arr[k] = ra
        r1_arr[k] = rb
        rc_arr[k] = 0.5 * (ra + rb)
        vol_arr[k] = math.pi * (rb * rb - ra * ra)
        q_src[k] = q_vol_c * vol_arr[k]
        mat_ids[k] = clad_mat_id

    t_rad = np.empty(n_tot, dtype=np.float64)
    if inv_dt > 0.0:
        for k in range(n_tot):
            t_rad[k] = t_old_rad[k]
    else:
        for k in range(n_tot):
            t_rad[k] = t_bulk + 20.0

    # Estimativa inicial de T_co
    t_co_star = t_rad[n_tot - 1]
    if t_co_star < t_bulk:
        t_co_star = t_bulk

    a = np.empty(n_tot, dtype=np.float64)
    b = np.empty(n_tot, dtype=np.float64)
    c = np.empty(n_tot, dtype=np.float64)
    d = np.empty(n_tot, dtype=np.float64)
    k_val = np.empty(n_tot, dtype=np.float64)

    q_wall_lin = 0.0
    h_eff = h_db
    g_surf = 1.0

    for _ in range(max_picard):
        t_prev = t_rad.copy()
        t_co_prev = t_co_star

        for k in range(n_tot):
            k_val[k] = evaluate_material_conductivity_kernel(
                t_rad[k],
                mat_ids[k],
                mat_law_codes,
                mat_params,
                mat_tab_starts,
                mat_tab_lens,
                mat_tab_t,
                mat_tab_k,
            )
            a[k] = 0.0
            b[k] = 0.0
            c[k] = 0.0
            d[k] = q_src[k]
            if inv_dt > 0.0:
                mid = mat_ids[k]
                rho_k = mat_density[mid]
                cp_eff = evaluate_effective_cp_kernel(
                    t_rad[k],
                    t_old_rad[k],
                    mid,
                    cp_law_codes,
                    cp_params,
                    cp_tab_starts,
                    cp_tab_lens,
                    cp_tab_t,
                    cp_tab_v,
                )
                cap = rho_k * cp_eff * vol_arr[k] * inv_dt
                b[k] += cap
                d[k] += cap * t_old_rad[k]

        # Acoplamento interno entre aneis via resistencia cilindrica logaritmica exata
        for k in range(n_tot - 1):
            if n_in > 0 and k == n_in - 1:
                # Interface gap (pwr_pellet) ou contato isolante-parede (heater_tube)
                r_face_in = r1_arr[k]
                r_res_l = math.log(r_face_in / rc_arr[k]) / max(two_pi * k_val[k], 1.0e-18)
                r_res_r = math.log(rc_arr[k + 1] / r_ci) / max(two_pi * k_val[k + 1], 1.0e-18)
                r_res_gap = 1.0 / max(two_pi * r_face_in * h_gap, 1.0e-18)
                g_if = 1.0 / (r_res_l + r_res_gap + r_res_r)
            else:
                r_face = r1_arr[k]
                r_res_l = math.log(r_face / rc_arr[k]) / max(two_pi * k_val[k], 1.0e-18)
                r_res_r = math.log(rc_arr[k + 1] / r_face) / max(two_pi * k_val[k + 1], 1.0e-18)
                g_if = 1.0 / (r_res_l + r_res_r)
            b[k] += g_if
            c[k] -= g_if
            a[k + 1] -= g_if
            b[k + 1] += g_if

        # Contorno externo Robin nao-linear eliminado diretamente na ultima linha do TDMA
        last = n_tot - 1
        g_surf = (two_pi * k_val[last]) / max(math.log(r_co / rc_arr[last]), 1.0e-18)
        q_flux_star, dq_dt_star, h_eff = _evaluate_wall_bc_kernel(
            t_co_star, t_bulk, t_sat, p_pa, h_db, two_phase, 0
        )
        q_lin_star = two_pi * r_co * q_flux_star
        g_bc = max(two_pi * r_co * dq_dt_star, 1.0e-12)
        denom_bc = g_surf + g_bc
        b[last] += (g_surf * g_bc) / denom_bc
        d[last] += (g_surf * (g_bc * t_co_star - q_lin_star)) / denom_bc

        _solve_tdma(a, b, c, d, t_rad)

        t_co_new = (g_surf * t_rad[last] + g_bc * t_co_star - q_lin_star) / denom_bc
        # Damping suave em mudanca de regime DB <-> Thom
        t_co_star = 0.5 * t_co_star + 0.5 * t_co_new if abs(t_co_new - t_co_star) > 25.0 else t_co_new
        q_wall_lin = g_surf * (t_rad[last] - t_co_new)

        max_dt = abs(t_co_new - t_co_prev)
        for k in range(n_tot):
            df = abs(t_rad[k] - t_prev[k])
            if df > max_dt:
                max_dt = df
        q_flux_chk, _, h_eff = _evaluate_wall_bc_kernel(
            t_co_new, t_bulk, t_sat, p_pa, h_db, two_phase, 0
        )
        q_chk = two_pi * r_co * q_flux_chk
        rel_dq = abs(q_wall_lin - q_chk) / max(abs(q_chk), 1.0)
        if max_dt < tol_k and rel_dq < 1.0e-8:
            t_co_star = t_co_new
            break

    t_co = t_co_star
    # Reconstrucao consistente de t_ci, t_inner_surf, t_center, t_inner_avg e t_doppler
    k_c0 = k_val[n_in]
    if n_in > 0:
        r_face_in = r1_arr[n_in - 1]
        r_res_l = math.log(r_face_in / rc_arr[n_in - 1]) / max(two_pi * k_val[n_in - 1], 1.0e-18)
        r_res_r = math.log(rc_arr[n_in] / r_ci) / max(two_pi * k_c0, 1.0e-18)
        r_res_gap = 1.0 / max(two_pi * r_face_in * h_gap, 1.0e-18)
        q_if = (t_rad[n_in - 1] - t_rad[n_in]) / (r_res_l + r_res_gap + r_res_r)
        t_inner_surf = t_rad[n_in - 1] - q_if * r_res_l
        t_ci = t_rad[n_in] + q_if * r_res_r

        vol_in_tot = 0.0
        t_in_avg = 0.0
        for k in range(n_in):
            vol_in_tot += vol_arr[k]
            t_in_avg += t_rad[k] * vol_arr[k]
        t_in_avg /= max(vol_in_tot, 1.0e-18)
        if rod_type_code == 0 and n_in >= 2:
            rc0 = rc_arr[0]
            rc1 = rc_arr[1]
            t_center = t_rad[0] + (t_rad[0] - t_rad[1]) * (rc0 * rc0) / (rc1 * rc1 - rc0 * rc0)
        else:
            t_center = t_rad[0]
        t_doppler = (
            (4.0 / 9.0) * t_center + (5.0 / 9.0) * t_inner_surf
            if rod_type_code == 0
            else t_in_avg
        )
    else:
        # heater_tube oco adiabatico interno
        t_ci = t_rad[0]
        vol_c_tot = 0.0
        t_in_avg = 0.0
        for k in range(n_clad):
            vol_c_tot += vol_arr[k]
            t_in_avg += t_rad[k] * vol_arr[k]
        t_in_avg /= max(vol_c_tot, 1.0e-18)
        t_center = t_ci
        t_inner_surf = t_ci
        t_doppler = t_in_avg

    for k in range(n_tot):
        t_out[k] = t_rad[k]

    return t_center, t_inner_surf, t_in_avg, t_doppler, t_ci, t_co, h_eff, q_wall_lin


@njit(cache=True)
def _solve_bundle_rods_transient_kernel(
    n_z: int,
    rod_channels: np.ndarray,
    rod_weights: np.ndarray,
    is_guide_tube: np.ndarray,
    q_rod_flat: np.ndarray,
    area: np.ndarray,
    dh: np.ndarray,
    htc_grid_mult: np.ndarray,
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    mass_flow: np.ndarray,
    temperature: np.ndarray,
    mu_tab: np.ndarray,
    k_tab: np.ndarray,
    cp_tab: np.ndarray,
    t_sat_tab: np.ndarray,
    p_min: float,
    dp: float,
    h_min: float,
    dh_tab: float,
    rod_type_code: int,
    r_inner: float,
    r_ci_const: float,
    r_ci_z: np.ndarray,
    r_co: float,
    h_gap: float,
    n_in: int,
    n_clad: int,
    inv_dt: float,
    two_phase: bool,
    t_old_radial: np.ndarray,
    mat_law_codes: np.ndarray,
    mat_params: np.ndarray,
    mat_tab_starts: np.ndarray,
    mat_tab_lens: np.ndarray,
    mat_tab_t: np.ndarray,
    mat_tab_k: np.ndarray,
    mat_density: np.ndarray,
    cp_law_codes: np.ndarray,
    cp_params: np.ndarray,
    cp_tab_starts: np.ndarray,
    cp_tab_lens: np.ndarray,
    cp_tab_t: np.ndarray,
    cp_tab_v: np.ndarray,
    t_radial: np.ndarray,
    t_centerline: np.ndarray,
    t_fuel_surf: np.ndarray,
    t_fuel_avg: np.ndarray,
    t_fuel_doppler: np.ndarray,
    t_clad_in: np.ndarray,
    t_clad_out: np.ndarray,
    htc_out: np.ndarray,
    q_wall_out: np.ndarray,
) -> None:
    """Resolve conducao radial 1D acoplada (transiente ou estacionaria) em feixe."""
    n_rods_tot = rod_channels.shape[0]
    n_adj = rod_channels.shape[1]
    n_radial = n_in + n_clad
    has_r_ci_z = r_ci_z.shape[0] == n_z

    for n in range(n_z):
        r_ci = r_ci_z[n] if has_r_ci_z else r_ci_const
        for r in range(n_rods_tot):
            t_bulk = 0.0
            h_db = 0.0
            p_avg_rod = 0.0
            for m in range(n_adj):
                ch = rod_channels[r, m]
                w = rod_weights[r, m]
                p_mid = 0.5 * (pressure[n, ch] + pressure[n + 1, ch])
                h_mid = 0.5 * (enthalpy[n, ch] + enthalpy[n + 1, ch])
                m_mid = 0.5 * (mass_flow[n, ch] + mass_flow[n + 1, ch])
                t_mid = 0.5 * (temperature[n, ch] + temperature[n + 1, ch])
                mu_f = _interp_bilinear(mu_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                k_f = _interp_bilinear(k_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                cp_f = _interp_bilinear(cp_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                h_ch = _dittus_boelter_htc(m_mid, area[ch], dh[ch], mu_f, k_f, cp_f)
                h_ch *= htc_grid_mult[n, ch]
                t_bulk += w * t_mid
                h_db += w * h_ch
                p_avg_rod += w * p_mid

            if is_guide_tube[r] != 0:
                htc_out[n, r] = h_db
                q_wall_out[n, r] = 0.0
                for k in range(n_radial):
                    t_radial[n, r, k] = t_bulk
                t_centerline[n, r] = t_bulk
                t_fuel_surf[n, r] = t_bulk
                t_fuel_avg[n, r] = t_bulk
                t_fuel_doppler[n, r] = t_bulk
                t_clad_in[n, r] = t_bulk
                t_clad_out[n, r] = t_bulk
                continue

            t_sat_rod = interp_1d(t_sat_tab, p_avg_rod, p_min, dp)
            tc, tfs, tfa, tfd, tci, tco, h_eff, qw = _solve_single_rod_slice_coupled_kernel(
                q_rod_flat[n, r],
                t_bulk,
                t_sat_rod,
                p_avg_rod,
                h_db,
                two_phase,
                rod_type_code,
                r_inner,
                r_ci,
                r_co,
                h_gap,
                n_in,
                n_clad,
                inv_dt,
                t_old_radial[n, r, :],
                0,
                1,
                mat_law_codes,
                mat_params,
                mat_tab_starts,
                mat_tab_lens,
                mat_tab_t,
                mat_tab_k,
                mat_density,
                cp_law_codes,
                cp_params,
                cp_tab_starts,
                cp_tab_lens,
                cp_tab_t,
                cp_tab_v,
                t_radial[n, r, :],
            )
            t_centerline[n, r] = tc
            t_fuel_surf[n, r] = tfs
            t_fuel_avg[n, r] = tfa
            t_fuel_doppler[n, r] = tfd
            t_clad_in[n, r] = tci
            t_clad_out[n, r] = tco
            htc_out[n, r] = h_eff
            q_wall_out[n, r] = qw


@njit(cache=True)
def _solve_core_rods_csr_transient_kernel(
    n_z: int,
    rod_ch_ptr: np.ndarray,
    rod_ch_indices: np.ndarray,
    rod_ch_weights: np.ndarray,
    is_guide_tube: np.ndarray,
    q_rod_flat: np.ndarray,
    area: np.ndarray,
    dh: np.ndarray,
    htc_grid_mult: np.ndarray,
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    mass_flow: np.ndarray,
    temperature: np.ndarray,
    mu_tab: np.ndarray,
    k_tab: np.ndarray,
    cp_tab: np.ndarray,
    t_sat_tab: np.ndarray,
    p_min: float,
    dp: float,
    h_min: float,
    dh_tab: float,
    rod_type_code: int,
    r_inner_arr: np.ndarray,
    r_ci_arr: np.ndarray,
    r_ci_z: np.ndarray,
    r_co_arr: np.ndarray,
    h_gap_arr: np.ndarray,
    rod_in_mat_id: np.ndarray,
    rod_clad_mat_id: np.ndarray,
    n_in: int,
    n_clad: int,
    inv_dt: float,
    two_phase: bool,
    t_old_radial: np.ndarray,
    mat_law_codes: np.ndarray,
    mat_params: np.ndarray,
    mat_tab_starts: np.ndarray,
    mat_tab_lens: np.ndarray,
    mat_tab_t: np.ndarray,
    mat_tab_k: np.ndarray,
    mat_density: np.ndarray,
    cp_law_codes: np.ndarray,
    cp_params: np.ndarray,
    cp_tab_starts: np.ndarray,
    cp_tab_lens: np.ndarray,
    cp_tab_t: np.ndarray,
    cp_tab_v: np.ndarray,
    t_radial: np.ndarray,
    t_centerline: np.ndarray,
    t_fuel_surf: np.ndarray,
    t_fuel_avg: np.ndarray,
    t_fuel_doppler: np.ndarray,
    t_clad_in: np.ndarray,
    t_clad_out: np.ndarray,
    htc_out: np.ndarray,
    q_wall_out: np.ndarray,
) -> None:
    """Resolve conducao radial 1D acoplada transiente em topologia CSR (serial)."""
    n_rods_tot = rod_ch_ptr.shape[0] - 1
    n_radial = n_in + n_clad
    has_r_ci_z = r_ci_z.shape[0] == n_z

    for r in range(n_rods_tot):
        p0 = rod_ch_ptr[r]
        p1 = rod_ch_ptr[r + 1]
        r_in_r = r_inner_arr[r]
        r_ci_r = r_ci_arr[r]
        r_co_r = r_co_arr[r]
        h_gap_r = h_gap_arr[r]
        i_mid = int(rod_in_mat_id[r])
        c_mid = int(rod_clad_mat_id[r])
        for n in range(n_z):
            t_bulk = 0.0
            h_db = 0.0
            p_avg_rod = 0.0
            for idx in range(p0, p1):
                ch = rod_ch_indices[idx]
                w = rod_ch_weights[idx]
                p_mid = 0.5 * (pressure[n, ch] + pressure[n + 1, ch])
                h_mid = 0.5 * (enthalpy[n, ch] + enthalpy[n + 1, ch])
                m_mid = 0.5 * (mass_flow[n, ch] + mass_flow[n + 1, ch])
                t_mid = 0.5 * (temperature[n, ch] + temperature[n + 1, ch])
                mu_f = _interp_bilinear(mu_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                k_f = _interp_bilinear(k_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                cp_f = _interp_bilinear(cp_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                h_ch = _dittus_boelter_htc(m_mid, area[ch], dh[ch], mu_f, k_f, cp_f)
                h_ch *= htc_grid_mult[n, ch]
                t_bulk += w * t_mid
                h_db += w * h_ch
                p_avg_rod += w * p_mid

            if is_guide_tube[r] != 0:
                htc_out[n, r] = h_db
                q_wall_out[n, r] = 0.0
                for k in range(n_radial):
                    t_radial[n, r, k] = t_bulk
                t_centerline[n, r] = t_bulk
                t_fuel_surf[n, r] = t_bulk
                t_fuel_avg[n, r] = t_bulk
                t_fuel_doppler[n, r] = t_bulk
                t_clad_in[n, r] = t_bulk
                t_clad_out[n, r] = t_bulk
                continue

            r_ci = r_ci_z[n] if has_r_ci_z else r_ci_r
            t_sat_rod = interp_1d(t_sat_tab, p_avg_rod, p_min, dp)
            tc, tfs, tfa, tfd, tci, tco, h_eff, qw = _solve_single_rod_slice_coupled_kernel(
                q_rod_flat[n, r],
                t_bulk,
                t_sat_rod,
                p_avg_rod,
                h_db,
                two_phase,
                rod_type_code,
                r_in_r,
                r_ci,
                r_co_r,
                h_gap_r,
                n_in,
                n_clad,
                inv_dt,
                t_old_radial[n, r, :],
                i_mid,
                c_mid,
                mat_law_codes,
                mat_params,
                mat_tab_starts,
                mat_tab_lens,
                mat_tab_t,
                mat_tab_k,
                mat_density,
                cp_law_codes,
                cp_params,
                cp_tab_starts,
                cp_tab_lens,
                cp_tab_t,
                cp_tab_v,
                t_radial[n, r, :],
            )
            t_centerline[n, r] = tc
            t_fuel_surf[n, r] = tfs
            t_fuel_avg[n, r] = tfa
            t_fuel_doppler[n, r] = tfd
            t_clad_in[n, r] = tci
            t_clad_out[n, r] = tco
            htc_out[n, r] = h_eff
            q_wall_out[n, r] = qw


@njit(cache=True, parallel=True)
def _solve_core_rods_csr_transient_kernel_parallel(
    n_z: int,
    rod_ch_ptr: np.ndarray,
    rod_ch_indices: np.ndarray,
    rod_ch_weights: np.ndarray,
    is_guide_tube: np.ndarray,
    q_rod_flat: np.ndarray,
    area: np.ndarray,
    dh: np.ndarray,
    htc_grid_mult: np.ndarray,
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    mass_flow: np.ndarray,
    temperature: np.ndarray,
    mu_tab: np.ndarray,
    k_tab: np.ndarray,
    cp_tab: np.ndarray,
    t_sat_tab: np.ndarray,
    p_min: float,
    dp: float,
    h_min: float,
    dh_tab: float,
    rod_type_code: int,
    r_inner_arr: np.ndarray,
    r_ci_arr: np.ndarray,
    r_ci_z: np.ndarray,
    r_co_arr: np.ndarray,
    h_gap_arr: np.ndarray,
    rod_in_mat_id: np.ndarray,
    rod_clad_mat_id: np.ndarray,
    n_in: int,
    n_clad: int,
    inv_dt: float,
    two_phase: bool,
    t_old_radial: np.ndarray,
    mat_law_codes: np.ndarray,
    mat_params: np.ndarray,
    mat_tab_starts: np.ndarray,
    mat_tab_lens: np.ndarray,
    mat_tab_t: np.ndarray,
    mat_tab_k: np.ndarray,
    mat_density: np.ndarray,
    cp_law_codes: np.ndarray,
    cp_params: np.ndarray,
    cp_tab_starts: np.ndarray,
    cp_tab_lens: np.ndarray,
    cp_tab_t: np.ndarray,
    cp_tab_v: np.ndarray,
    t_radial: np.ndarray,
    t_centerline: np.ndarray,
    t_fuel_surf: np.ndarray,
    t_fuel_avg: np.ndarray,
    t_fuel_doppler: np.ndarray,
    t_clad_in: np.ndarray,
    t_clad_out: np.ndarray,
    htc_out: np.ndarray,
    q_wall_out: np.ndarray,
) -> None:
    """Resolve conducao radial 1D acoplada transiente em topologia CSR (paralelo prange)."""
    n_rods_tot = rod_ch_ptr.shape[0] - 1
    n_radial = n_in + n_clad
    has_r_ci_z = r_ci_z.shape[0] == n_z

    for r in prange(n_rods_tot):
        p0 = rod_ch_ptr[r]
        p1 = rod_ch_ptr[r + 1]
        r_in_r = r_inner_arr[r]
        r_ci_r = r_ci_arr[r]
        r_co_r = r_co_arr[r]
        h_gap_r = h_gap_arr[r]
        i_mid = int(rod_in_mat_id[r])
        c_mid = int(rod_clad_mat_id[r])
        for n in range(n_z):
            t_bulk = 0.0
            h_db = 0.0
            p_avg_rod = 0.0
            for idx in range(p0, p1):
                ch = rod_ch_indices[idx]
                w = rod_ch_weights[idx]
                p_mid = 0.5 * (pressure[n, ch] + pressure[n + 1, ch])
                h_mid = 0.5 * (enthalpy[n, ch] + enthalpy[n + 1, ch])
                m_mid = 0.5 * (mass_flow[n, ch] + mass_flow[n + 1, ch])
                t_mid = 0.5 * (temperature[n, ch] + temperature[n + 1, ch])
                mu_f = _interp_bilinear(mu_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                k_f = _interp_bilinear(k_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                cp_f = _interp_bilinear(cp_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                h_ch = _dittus_boelter_htc(m_mid, area[ch], dh[ch], mu_f, k_f, cp_f)
                h_ch *= htc_grid_mult[n, ch]
                t_bulk += w * t_mid
                h_db += w * h_ch
                p_avg_rod += w * p_mid

            if is_guide_tube[r] != 0:
                htc_out[n, r] = h_db
                q_wall_out[n, r] = 0.0
                for k in range(n_radial):
                    t_radial[n, r, k] = t_bulk
                t_centerline[n, r] = t_bulk
                t_fuel_surf[n, r] = t_bulk
                t_fuel_avg[n, r] = t_bulk
                t_fuel_doppler[n, r] = t_bulk
                t_clad_in[n, r] = t_bulk
                t_clad_out[n, r] = t_bulk
                continue

            r_ci = r_ci_z[n] if has_r_ci_z else r_ci_r
            t_sat_rod = interp_1d(t_sat_tab, p_avg_rod, p_min, dp)
            tc, tfs, tfa, tfd, tci, tco, h_eff, qw = _solve_single_rod_slice_coupled_kernel(
                q_rod_flat[n, r],
                t_bulk,
                t_sat_rod,
                p_avg_rod,
                h_db,
                two_phase,
                rod_type_code,
                r_in_r,
                r_ci,
                r_co_r,
                h_gap_r,
                n_in,
                n_clad,
                inv_dt,
                t_old_radial[n, r, :],
                i_mid,
                c_mid,
                mat_law_codes,
                mat_params,
                mat_tab_starts,
                mat_tab_lens,
                mat_tab_t,
                mat_tab_k,
                mat_density,
                cp_law_codes,
                cp_params,
                cp_tab_starts,
                cp_tab_lens,
                cp_tab_t,
                cp_tab_v,
                t_radial[n, r, :],
            )
            t_centerline[n, r] = tc
            t_fuel_surf[n, r] = tfs
            t_fuel_avg[n, r] = tfa
            t_fuel_doppler[n, r] = tfd
            t_clad_in[n, r] = tci
            t_clad_out[n, r] = tco
            htc_out[n, r] = h_eff
            q_wall_out[n, r] = qw


@njit(cache=True)
def _compute_rod_stored_energy_kernel(
    dz: np.ndarray,
    is_guide_tube: np.ndarray,
    rod_multiplicity: np.ndarray,
    rod_type_code: int,
    r_inner_arr: np.ndarray,
    r_ci_arr: np.ndarray,
    r_ci_z: np.ndarray,
    r_co_arr: np.ndarray,
    rod_in_mat_id: np.ndarray,
    rod_clad_mat_id: np.ndarray,
    n_in: int,
    n_clad: int,
    t_radial: np.ndarray,
    mat_density: np.ndarray,
    cp_law_codes: np.ndarray,
    cp_params: np.ndarray,
    cp_tab_starts: np.ndarray,
    cp_tab_lens: np.ndarray,
    cp_tab_t: np.ndarray,
    cp_tab_v: np.ndarray,
) -> float:
    """Energia interna total armazenada nas varetas [J] consistente com `evaluate_effective_cp_kernel`."""
    n_z = dz.shape[0]
    n_rods = is_guide_tube.shape[0]
    has_r_ci_z = r_ci_z.shape[0] == n_z
    u_tot = 0.0

    for r in range(n_rods):
        if is_guide_tube[r] != 0:
            continue
        mult = rod_multiplicity[r]
        if mult <= 0.0:
            continue
        r_in_r = r_inner_arr[r]
        r_ci_r = r_ci_arr[r]
        r_co_r = r_co_arr[r]
        i_mid = int(rod_in_mat_id[r])
        c_mid = int(rod_clad_mat_id[r])
        rho_in = mat_density[i_mid]
        rho_cl = mat_density[c_mid]

        for n in range(n_z):
            dzn = dz[n]
            r_ci = r_ci_z[n] if has_r_ci_z else r_ci_r
            e_slice = 0.0
            if n_in > 0:
                ra_start = 0.0 if rod_type_code == 0 else r_in_r
                ra_end = r_in_r if rod_type_code == 0 else r_ci
                dr_in = (ra_end - ra_start) / float(n_in)
                for k in range(n_in):
                    ra = ra_start + float(k) * dr_in
                    rb = ra_start + float(k + 1) * dr_in
                    vol_k = math.pi * (rb * rb - ra * ra)
                    u_k = evaluate_material_enthalpy_kernel(
                        t_radial[n, r, k],
                        i_mid,
                        cp_law_codes,
                        cp_params,
                        cp_tab_starts,
                        cp_tab_lens,
                        cp_tab_t,
                        cp_tab_v,
                    )
                    e_slice += rho_in * vol_k * u_k

            dr_c = (r_co_r - r_ci) / float(n_clad)
            for j in range(n_clad):
                ra = r_ci + float(j) * dr_c
                rb = r_ci + float(j + 1) * dr_c
                vol_k = math.pi * (rb * rb - ra * ra)
                u_k = evaluate_material_enthalpy_kernel(
                    t_radial[n, r, n_in + j],
                    c_mid,
                    cp_law_codes,
                    cp_params,
                    cp_tab_starts,
                    cp_tab_lens,
                    cp_tab_t,
                    cp_tab_v,
                )
                e_slice += rho_cl * vol_k * u_k

            u_tot += mult * dzn * e_slice

    return u_tot


def _resolve_r_ci_z_array(spec: FuelRodSpec, n_z: int) -> NDArray[np.float64]:
    if spec.r_clad_inner_z is None:
        return np.empty(0, dtype=np.float64)
    arr = np.ascontiguousarray(np.asarray(spec.r_clad_inner_z, dtype=np.float64))
    if arr.shape != (n_z,):
        raise ValueError(
            f"r_clad_inner_z deve ter comprimento n_z={n_z}, recebido {arr.shape[0]}."
        )
    return arr


def solve_bundle_fuel_rods_transient(
    geom: SubchannelGeometry,
    state: SubchannelState,
    fluid: FluidTable2D,
    spec: FuelRodSpec,
    q_rod: NDArray[np.float64],
    fuel_old: FuelRodState | None,
    dt: float,
    n_rods_side: int,
    guide_tube_mask: NDArray[np.bool_] | None = None,
    *,
    two_phase: bool = True,
) -> FuelRodState:
    """Resolve conducao radial 1D acoplada transiente (ou estacionaria se `dt == 0`)."""
    n_z = geom.n_z
    n_rods_tot = n_rods_side * n_rods_side
    n_side_ch = n_rods_side + 1
    inv_dt = 0.0 if dt <= 0.0 else (1.0 / float(dt))

    if guide_tube_mask is not None:
        gt_bool = np.asarray(guide_tube_mask, dtype=np.bool_)
        is_gt_bool_flat = np.ascontiguousarray(gt_bool.reshape(n_rods_tot), dtype=np.bool_)
    else:
        is_gt_bool_flat = np.zeros(n_rods_tot, dtype=np.bool_)
    is_gt_i8 = np.ascontiguousarray(is_gt_bool_flat.astype(np.int8))

    rod_channels = np.empty((n_rods_tot, 4), dtype=np.int32)
    rod_weights = np.full((n_rods_tot, 4), 0.25, dtype=np.float64)
    for ry in range(n_rods_side):
        for rx in range(n_rods_side):
            r_id = ry * n_rods_side + rx
            rod_channels[r_id, 0] = ry * n_side_ch + rx
            rod_channels[r_id, 1] = ry * n_side_ch + (rx + 1)
            rod_channels[r_id, 2] = (ry + 1) * n_side_ch + rx
            rod_channels[r_id, 3] = (ry + 1) * n_side_ch + (rx + 1)

    q_flat = np.ascontiguousarray(q_rod.reshape(n_z, n_rods_tot), dtype=np.float64).copy()
    if np.any(is_gt_bool_flat):
        q_flat[:, is_gt_bool_flat] = 0.0

    mat_bank = spec.resolve_full_material_bank()
    rod_type_code = 1 if spec.rod_type.strip().lower() == "heater_tube" else 0
    r_inner = spec.r_inner_insulator if rod_type_code == 1 else spec.r_fuel
    r_ci_z = _resolve_r_ci_z_array(spec, n_z)

    if fuel_old is not None and inv_dt > 0.0:
        t_old_rad = np.ascontiguousarray(fuel_old.t_radial, dtype=np.float64)
    else:
        t_old_rad = np.empty((n_z, n_rods_tot, spec.n_radial), dtype=np.float64)

    t_radial = np.empty((n_z, n_rods_tot, spec.n_radial), dtype=np.float64)
    t_centerline = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_fuel_surf = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_fuel_avg = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_fuel_doppler = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_clad_in = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_clad_out = np.empty((n_z, n_rods_tot), dtype=np.float64)
    htc_out = np.empty((n_z, n_rods_tot), dtype=np.float64)
    q_wall_out = np.empty((n_z, n_rods_tot), dtype=np.float64)

    trans_bundle_kernel = (
        _solve_bundle_rods_transient_2d_geom_kernel
        if geom.has_axial_deformation
        else _solve_bundle_rods_transient_kernel
    )
    area_b_arg = geom.effective_area_2d() if geom.has_axial_deformation else geom.area
    dh_b_arg = geom.effective_dh_2d() if geom.has_axial_deformation else geom.dh
    trans_bundle_kernel(
        n_z,
        rod_channels,
        rod_weights,
        is_gt_i8,
        q_flat,
        area_b_arg,
        dh_b_arg,
        geom.htc_grid_mult,
        state.pressure,
        state.enthalpy,
        state.mass_flow,
        state.temperature,
        fluid.mu,
        fluid.k,
        fluid.cp,
        fluid.t_sat,
        fluid.p_min,
        fluid.dp,
        fluid.h_min,
        fluid.dh,
        rod_type_code,
        r_inner,
        spec.r_clad_inner,
        r_ci_z,
        spec.r_clad_outer,
        spec.h_gap,
        spec.n_inner_rings,
        spec.n_clad_rings,
        inv_dt,
        bool(two_phase),
        t_old_rad,
        mat_bank.law_codes,
        mat_bank.params,
        mat_bank.tab_starts,
        mat_bank.tab_lens,
        mat_bank.tab_t,
        mat_bank.tab_k,
        mat_bank.density,
        mat_bank.cp_law_codes,
        mat_bank.cp_params,
        mat_bank.cp_tab_starts,
        mat_bank.cp_tab_lens,
        mat_bank.cp_tab_t,
        mat_bank.cp_tab_v,
        t_radial,
        t_centerline,
        t_fuel_surf,
        t_fuel_avg,
        t_fuel_doppler,
        t_clad_in,
        t_clad_out,
        htc_out,
        q_wall_out,
    )

    ch_counts = np.zeros(geom.n_ch, dtype=np.float64)
    state.t_clad_outer.fill(0.0)
    state.t_fuel_avg.fill(0.0)
    for r_id in range(n_rods_tot):
        if is_gt_bool_flat[r_id]:
            continue
        for m in range(4):
            ch = int(rod_channels[r_id, m])
            state.t_clad_outer[:, ch] += t_clad_out[:, r_id]
            state.t_fuel_avg[:, ch] += t_fuel_doppler[:, r_id]
            ch_counts[ch] += 1.0
    valid = ch_counts > 0.0
    state.t_clad_outer[:, valid] /= ch_counts[valid]
    state.t_fuel_avg[:, valid] /= ch_counts[valid]
    if not np.all(valid):
        t_mid = 0.5 * (state.temperature[:-1, :] + state.temperature[1:, :])
        state.t_clad_outer[:, ~valid] = t_mid[:, ~valid]
        state.t_fuel_avg[:, ~valid] = t_mid[:, ~valid]

    return FuelRodState(
        t_radial=t_radial,
        t_fuel_centerline=t_centerline,
        t_fuel_surface=t_fuel_surf,
        t_fuel_avg=t_fuel_avg,
        t_fuel_doppler=t_fuel_doppler,
        t_clad_inner=t_clad_in,
        t_clad_outer=t_clad_out,
        htc=htc_out,
        linear_power=q_flat,
        is_guide_tube=is_gt_bool_flat,
        wall_linear_power=q_wall_out,
    )


def solve_core_fuel_rods_transient(
    geom: SubchannelGeometry,
    state: SubchannelState,
    fluid: FluidTable2D,
    spec: FuelRodSpec,
    q_rod_flat: NDArray[np.float64],
    fuel_old: FuelRodState | None,
    dt: float,
    rod_ch_ptr: NDArray[np.int32],
    rod_ch_indices: NDArray[np.int32],
    rod_ch_weights: NDArray[np.float64],
    *,
    is_guide_tube: NDArray[np.bool_] | None = None,
    rod_multiplicity: NDArray[np.float64] | None = None,
    rod_r_fuel: NDArray[np.float64] | None = None,
    rod_r_clad_inner: NDArray[np.float64] | None = None,
    rod_r_clad_outer: NDArray[np.float64] | None = None,
    rod_h_gap: NDArray[np.float64] | None = None,
    material_bank: CompiledMaterialBank | None = None,
    rod_fuel_mat_id: NDArray[np.int32] | None = None,
    rod_clad_mat_id: NDArray[np.int32] | None = None,
    parallel: bool = True,
    two_phase: bool = True,
) -> FuelRodState:
    """Resolve conducao radial 1D acoplada transiente em topologia CSR de nucleo."""
    n_z = geom.n_z
    n_rods_tot = int(rod_ch_ptr.shape[0] - 1)
    inv_dt = 0.0 if dt <= 0.0 else (1.0 / float(dt))

    q_arr = np.ascontiguousarray(q_rod_flat, dtype=np.float64).copy()
    is_gt_bool = (
        np.ascontiguousarray(is_guide_tube, dtype=np.bool_)
        if is_guide_tube is not None
        else np.zeros(n_rods_tot, dtype=np.bool_)
    )
    if np.any(is_gt_bool):
        q_arr[:, is_gt_bool] = 0.0
    is_gt_i8 = np.ascontiguousarray(is_gt_bool.astype(np.int8))
    mult_arr = (
        np.ascontiguousarray(rod_multiplicity, dtype=np.float64)
        if rod_multiplicity is not None
        else np.ones(n_rods_tot, dtype=np.float64)
    )

    rod_type_code = 1 if spec.rod_type.strip().lower() == "heater_tube" else 0
    r_inner_arr = (
        np.full(n_rods_tot, spec.r_inner_insulator, dtype=np.float64)
        if rod_type_code == 1
        else (
            np.ascontiguousarray(rod_r_fuel, dtype=np.float64)
            if rod_r_fuel is not None
            else np.full(n_rods_tot, spec.r_fuel, dtype=np.float64)
        )
    )
    r_ci_arr = (
        np.ascontiguousarray(rod_r_clad_inner, dtype=np.float64)
        if rod_r_clad_inner is not None
        else np.full(n_rods_tot, spec.r_clad_inner, dtype=np.float64)
    )
    r_co_arr = (
        np.ascontiguousarray(rod_r_clad_outer, dtype=np.float64)
        if rod_r_clad_outer is not None
        else np.full(n_rods_tot, spec.r_clad_outer, dtype=np.float64)
    )
    h_gap_arr = (
        np.ascontiguousarray(rod_h_gap, dtype=np.float64)
        if rod_h_gap is not None
        else np.full(n_rods_tot, spec.h_gap, dtype=np.float64)
    )
    r_ci_z = _resolve_r_ci_z_array(spec, n_z)

    mat_bank = (
        material_bank
        if (material_bank is not None and material_bank.density.size > 0)
        else spec.resolve_full_material_bank()
    )
    fuel_mat_ids = (
        np.ascontiguousarray(rod_fuel_mat_id, dtype=np.int32)
        if rod_fuel_mat_id is not None
        else np.zeros(n_rods_tot, dtype=np.int32)
    )
    clad_mat_ids = (
        np.ascontiguousarray(rod_clad_mat_id, dtype=np.int32)
        if rod_clad_mat_id is not None
        else np.ones(n_rods_tot, dtype=np.int32)
    )

    ptr_c = np.ascontiguousarray(rod_ch_ptr, dtype=np.int32)
    idx_c = np.ascontiguousarray(rod_ch_indices, dtype=np.int32)
    w_c = np.ascontiguousarray(rod_ch_weights, dtype=np.float64)
    if fuel_old is not None and inv_dt > 0.0:
        t_old_rad = np.ascontiguousarray(fuel_old.t_radial, dtype=np.float64)
    else:
        t_old_rad = np.empty((n_z, n_rods_tot, spec.n_radial), dtype=np.float64)

    t_radial = np.empty((n_z, n_rods_tot, spec.n_radial), dtype=np.float64)
    t_centerline = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_fuel_surf = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_fuel_avg = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_fuel_doppler = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_clad_in = np.empty((n_z, n_rods_tot), dtype=np.float64)
    t_clad_out = np.empty((n_z, n_rods_tot), dtype=np.float64)
    htc_out = np.empty((n_z, n_rods_tot), dtype=np.float64)
    q_wall_out = np.empty((n_z, n_rods_tot), dtype=np.float64)

    if geom.has_axial_deformation:
        _solve_core_rods_csr_transient_2d_geom_kernel(
            n_z,
            ptr_c,
            idx_c,
            w_c,
            is_gt_i8,
            q_arr,
            geom.effective_area_2d(),
            geom.effective_dh_2d(),
            geom.htc_grid_mult,
            state.pressure,
            state.enthalpy,
            state.mass_flow,
            state.temperature,
            fluid.mu,
            fluid.k,
            fluid.cp,
            fluid.t_sat,
            fluid.p_min,
            fluid.dp,
            fluid.h_min,
            fluid.dh,
            rod_type_code,
            r_inner_arr,
            r_ci_arr,
            r_ci_z,
            r_co_arr,
            h_gap_arr,
            fuel_mat_ids,
            clad_mat_ids,
            spec.n_inner_rings,
            spec.n_clad_rings,
            inv_dt,
            bool(two_phase),
            t_old_rad,
            mat_bank.law_codes,
            mat_bank.params,
            mat_bank.tab_starts,
            mat_bank.tab_lens,
            mat_bank.tab_t,
            mat_bank.tab_k,
            mat_bank.density,
            mat_bank.cp_law_codes,
            mat_bank.cp_params,
            mat_bank.cp_tab_starts,
            mat_bank.cp_tab_lens,
            mat_bank.cp_tab_t,
            mat_bank.cp_tab_v,
            t_radial,
            t_centerline,
            t_fuel_surf,
            t_fuel_avg,
            t_fuel_doppler,
            t_clad_in,
            t_clad_out,
            htc_out,
            q_wall_out,
        )
    else:
        kernel = (
            _solve_core_rods_csr_transient_kernel_parallel
            if (parallel and n_rods_tot >= 64)
            else _solve_core_rods_csr_transient_kernel
        )
        kernel(
            n_z,
            ptr_c,
            idx_c,
            w_c,
            is_gt_i8,
            q_arr,
            geom.area,
            geom.dh,
            geom.htc_grid_mult,
            state.pressure,
            state.enthalpy,
            state.mass_flow,
            state.temperature,
            fluid.mu,
            fluid.k,
            fluid.cp,
            fluid.t_sat,
            fluid.p_min,
            fluid.dp,
            fluid.h_min,
            fluid.dh,
            rod_type_code,
            r_inner_arr,
            r_ci_arr,
            r_ci_z,
            r_co_arr,
            h_gap_arr,
            fuel_mat_ids,
            clad_mat_ids,
            spec.n_inner_rings,
            spec.n_clad_rings,
            inv_dt,
            bool(two_phase),
            t_old_rad,
            mat_bank.law_codes,
            mat_bank.params,
            mat_bank.tab_starts,
            mat_bank.tab_lens,
            mat_bank.tab_t,
            mat_bank.tab_k,
            mat_bank.density,
            mat_bank.cp_law_codes,
            mat_bank.cp_params,
            mat_bank.cp_tab_starts,
            mat_bank.cp_tab_lens,
            mat_bank.cp_tab_t,
            mat_bank.cp_tab_v,
            t_radial,
            t_centerline,
            t_fuel_surf,
            t_fuel_avg,
            t_fuel_doppler,
            t_clad_in,
            t_clad_out,
            htc_out,
            q_wall_out,
        )

    _aggregate_rods_to_channels_kernel(
        n_z,
        geom.n_ch,
        ptr_c,
        idx_c,
        w_c,
        mult_arr,
        is_gt_i8,
        t_clad_out,
        t_fuel_doppler,
        state.temperature,
        state.t_clad_outer,
        state.t_fuel_avg,
    )

    return FuelRodState(
        t_radial=t_radial,
        t_fuel_centerline=t_centerline,
        t_fuel_surface=t_fuel_surf,
        t_fuel_avg=t_fuel_avg,
        t_fuel_doppler=t_fuel_doppler,
        t_clad_inner=t_clad_in,
        t_clad_outer=t_clad_out,
        htc=htc_out,
        linear_power=q_arr,
        is_guide_tube=is_gt_bool,
        wall_linear_power=q_wall_out,
    )


def compute_rod_stored_energy_j(
    geom: SubchannelGeometry,
    spec: FuelRodSpec,
    fuel_state: FuelRodState,
    *,
    rod_multiplicity: NDArray[np.float64] | None = None,
    rod_r_fuel: NDArray[np.float64] | None = None,
    rod_r_clad_inner: NDArray[np.float64] | None = None,
    rod_r_clad_outer: NDArray[np.float64] | None = None,
    material_bank: CompiledMaterialBank | None = None,
    rod_fuel_mat_id: NDArray[np.int32] | None = None,
    rod_clad_mat_id: NDArray[np.int32] | None = None,
) -> float:
    """Calcula a energia interna total acumulada nas varetas [J] para balanco energetico exato."""
    n_z = geom.n_z
    n_rods = int(fuel_state.t_radial.shape[1])
    rod_type_code = 1 if spec.rod_type.strip().lower() == "heater_tube" else 0
    is_gt_i8 = (
        np.ascontiguousarray(fuel_state.is_guide_tube.astype(np.int8))
        if fuel_state.is_guide_tube is not None
        else np.zeros(n_rods, dtype=np.int8)
    )
    mult_arr = (
        np.ascontiguousarray(rod_multiplicity, dtype=np.float64)
        if rod_multiplicity is not None
        else np.ones(n_rods, dtype=np.float64)
    )
    r_inner_arr = (
        np.full(n_rods, spec.r_inner_insulator, dtype=np.float64)
        if rod_type_code == 1
        else (
            np.ascontiguousarray(rod_r_fuel, dtype=np.float64)
            if rod_r_fuel is not None
            else np.full(n_rods, spec.r_fuel, dtype=np.float64)
        )
    )
    r_ci_arr = (
        np.ascontiguousarray(rod_r_clad_inner, dtype=np.float64)
        if rod_r_clad_inner is not None
        else np.full(n_rods, spec.r_clad_inner, dtype=np.float64)
    )
    r_co_arr = (
        np.ascontiguousarray(rod_r_clad_outer, dtype=np.float64)
        if rod_r_clad_outer is not None
        else np.full(n_rods, spec.r_clad_outer, dtype=np.float64)
    )
    r_ci_z = _resolve_r_ci_z_array(spec, n_z)
    mat_bank = (
        material_bank
        if (material_bank is not None and material_bank.density.size > 0)
        else spec.resolve_full_material_bank()
    )
    in_ids = (
        np.ascontiguousarray(rod_fuel_mat_id, dtype=np.int32)
        if rod_fuel_mat_id is not None
        else np.zeros(n_rods, dtype=np.int32)
    )
    cl_ids = (
        np.ascontiguousarray(rod_clad_mat_id, dtype=np.int32)
        if rod_clad_mat_id is not None
        else np.ones(n_rods, dtype=np.int32)
    )
    return float(
        _compute_rod_stored_energy_kernel(
            geom.dz,
            is_gt_i8,
            mult_arr,
            rod_type_code,
            r_inner_arr,
            r_ci_arr,
            r_ci_z,
            r_co_arr,
            in_ids,
            cl_ids,
            spec.n_inner_rings,
            spec.n_clad_rings,
            np.ascontiguousarray(fuel_state.t_radial, dtype=np.float64),
            mat_bank.density,
            mat_bank.cp_law_codes,
            mat_bank.cp_params,
            mat_bank.cp_tab_starts,
            mat_bank.cp_tab_lens,
            mat_bank.cp_tab_t,
            mat_bank.cp_tab_v,
        )
    )


# ==================== HELPERS 2D DEFORMADOS & HTC/T_BULK (Onda 5, v0.5.0) ====================


@njit(cache=True)
def _solve_bundle_rods_2d_geom_kernel(
    n_z: int,
    rod_channels: np.ndarray,
    rod_weights: np.ndarray,
    is_guide_tube: np.ndarray,
    q_rod_flat: np.ndarray,
    area_2d: np.ndarray,
    dh_2d: np.ndarray,
    htc_grid_mult: np.ndarray,
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    mass_flow: np.ndarray,
    temperature: np.ndarray,
    mu_tab: np.ndarray,
    k_tab: np.ndarray,
    cp_tab: np.ndarray,
    t_sat_tab: np.ndarray,
    p_min: float,
    dp: float,
    h_min: float,
    dh_tab: float,
    r_fuel: float,
    r_ci: float,
    r_co: float,
    h_gap: float,
    n_fuel: int,
    n_clad: int,
    mat_law_codes: np.ndarray,
    mat_params: np.ndarray,
    mat_tab_starts: np.ndarray,
    mat_tab_lens: np.ndarray,
    mat_tab_t: np.ndarray,
    mat_tab_k: np.ndarray,
    t_radial: np.ndarray,
    t_centerline: np.ndarray,
    t_fuel_surf: np.ndarray,
    t_fuel_avg: np.ndarray,
    t_fuel_doppler: np.ndarray,
    t_clad_in: np.ndarray,
    t_clad_out: np.ndarray,
    htc_out: np.ndarray,
) -> None:
    """Resolve varetas de feixe usando area(z, ch) e Dh(z, ch) axiais 2D."""
    n_rods_tot = rod_channels.shape[0]
    n_adj = rod_channels.shape[1]
    two_pi_rco = 2.0 * math.pi * r_co
    n_radial = n_fuel + n_clad
    for n in range(n_z):
        for r in range(n_rods_tot):
            t_bulk = 0.0
            h_conv = 0.0
            p_avg_rod = 0.0
            for m in range(n_adj):
                ch = rod_channels[r, m]
                w = rod_weights[r, m]
                p_mid = 0.5 * (pressure[n, ch] + pressure[n + 1, ch])
                h_mid = 0.5 * (enthalpy[n, ch] + enthalpy[n + 1, ch])
                m_mid = 0.5 * (mass_flow[n, ch] + mass_flow[n + 1, ch])
                t_mid = 0.5 * (temperature[n, ch] + temperature[n + 1, ch])
                mu_f = _interp_bilinear(mu_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                k_f = _interp_bilinear(k_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                cp_f = _interp_bilinear(cp_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                h_ch = _dittus_boelter_htc(m_mid, area_2d[n, ch], dh_2d[n, ch], mu_f, k_f, cp_f)
                h_ch *= htc_grid_mult[n, ch]
                t_bulk += w * t_mid
                h_conv += w * h_ch
                p_avg_rod += w * p_mid
            if is_guide_tube[r] != 0:
                htc_out[n, r] = h_conv
                for k in range(n_radial):
                    t_radial[n, r, k] = t_bulk
                t_centerline[n, r] = t_bulk
                t_fuel_surf[n, r] = t_bulk
                t_fuel_avg[n, r] = t_bulk
                t_fuel_doppler[n, r] = t_bulk
                t_clad_in[n, r] = t_bulk
                t_clad_out[n, r] = t_bulk
                continue
            q_lin = q_rod_flat[n, r]
            q_flux_rod = q_lin / two_pi_rco
            if q_flux_rod > 0.0:
                t_sat_rod = interp_1d(t_sat_tab, p_avg_rod, p_min, dp)
                t_w_1ph = t_bulk + q_flux_rod / max(h_conv, 1e-6)
                t_w_nb = t_sat_rod + thom_boiling_wall_superheat(q_flux_rod, p_avg_rod)
                if t_w_1ph > t_w_nb:
                    h_conv = q_flux_rod / max(t_w_nb - t_bulk, 0.5)
            htc_out[n, r] = h_conv
            tc, tfs, tfa, tfd, tci, tco = _solve_single_rod_slice_db_kernel(
                q_lin, t_bulk, h_conv, r_fuel, r_ci, r_co, h_gap, n_fuel, n_clad, 0, 1,
                mat_law_codes, mat_params, mat_tab_starts, mat_tab_lens, mat_tab_t, mat_tab_k,
                t_radial[n, r, :],
            )
            t_centerline[n, r] = tc
            t_fuel_surf[n, r] = tfs
            t_fuel_avg[n, r] = tfa
            t_fuel_doppler[n, r] = tfd
            t_clad_in[n, r] = tci
            t_clad_out[n, r] = tco


@njit(cache=True)
def _solve_core_rods_csr_2d_geom_kernel(
    n_z: int,
    rod_ch_ptr: np.ndarray,
    rod_ch_indices: np.ndarray,
    rod_ch_weights: np.ndarray,
    is_guide_tube: np.ndarray,
    q_rod_flat: np.ndarray,
    area_2d: np.ndarray,
    dh_2d: np.ndarray,
    htc_grid_mult: np.ndarray,
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    mass_flow: np.ndarray,
    temperature: np.ndarray,
    mu_tab: np.ndarray,
    k_tab: np.ndarray,
    cp_tab: np.ndarray,
    t_sat_tab: np.ndarray,
    p_min: float,
    dp: float,
    h_min: float,
    dh_tab: float,
    r_fuel_arr: np.ndarray,
    r_ci_arr: np.ndarray,
    r_co_arr: np.ndarray,
    h_gap_arr: np.ndarray,
    fuel_mat_ids: np.ndarray,
    clad_mat_ids: np.ndarray,
    n_fuel: int,
    n_clad: int,
    mat_law_codes: np.ndarray,
    mat_params: np.ndarray,
    mat_tab_starts: np.ndarray,
    mat_tab_lens: np.ndarray,
    mat_tab_t: np.ndarray,
    mat_tab_k: np.ndarray,
    t_radial: np.ndarray,
    t_centerline: np.ndarray,
    t_fuel_surf: np.ndarray,
    t_fuel_avg: np.ndarray,
    t_fuel_doppler: np.ndarray,
    t_clad_in: np.ndarray,
    t_clad_out: np.ndarray,
    htc_out: np.ndarray,
) -> None:
    """Resolve varetas em topologia CSR de núcleo usando area(z, ch) e Dh(z, ch) 2D."""
    n_rods_tot = rod_ch_ptr.shape[0] - 1
    n_radial = n_fuel + n_clad
    for n in range(n_z):
        for r in range(n_rods_tot):
            t_bulk = 0.0
            h_conv = 0.0
            p_avg_rod = 0.0
            for idx in range(rod_ch_ptr[r], rod_ch_ptr[r + 1]):
                ch = rod_ch_indices[idx]
                w = rod_ch_weights[idx]
                p_mid = 0.5 * (pressure[n, ch] + pressure[n + 1, ch])
                h_mid = 0.5 * (enthalpy[n, ch] + enthalpy[n + 1, ch])
                m_mid = 0.5 * (mass_flow[n, ch] + mass_flow[n + 1, ch])
                t_mid = 0.5 * (temperature[n, ch] + temperature[n + 1, ch])
                mu_f = _interp_bilinear(mu_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                k_f = _interp_bilinear(k_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                cp_f = _interp_bilinear(cp_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                h_ch = _dittus_boelter_htc(m_mid, area_2d[n, ch], dh_2d[n, ch], mu_f, k_f, cp_f)
                h_ch *= htc_grid_mult[n, ch]
                t_bulk += w * t_mid
                h_conv += w * h_ch
                p_avg_rod += w * p_mid
            if is_guide_tube[r] != 0:
                htc_out[n, r] = h_conv
                for k in range(n_radial):
                    t_radial[n, r, k] = t_bulk
                t_centerline[n, r] = t_bulk
                t_fuel_surf[n, r] = t_bulk
                t_fuel_avg[n, r] = t_bulk
                t_fuel_doppler[n, r] = t_bulk
                t_clad_in[n, r] = t_bulk
                t_clad_out[n, r] = t_bulk
                continue
            r_co = r_co_arr[r]
            q_lin = q_rod_flat[n, r]
            q_flux_rod = q_lin / (2.0 * math.pi * r_co)
            if q_flux_rod > 0.0:
                t_sat_rod = interp_1d(t_sat_tab, p_avg_rod, p_min, dp)
                t_w_1ph = t_bulk + q_flux_rod / max(h_conv, 1e-6)
                t_w_nb = t_sat_rod + thom_boiling_wall_superheat(q_flux_rod, p_avg_rod)
                if t_w_1ph > t_w_nb:
                    h_conv = q_flux_rod / max(t_w_nb - t_bulk, 0.5)
            htc_out[n, r] = h_conv
            tc, tfs, tfa, tfd, tci, tco = _solve_single_rod_slice_db_kernel(
                q_lin, t_bulk, h_conv, r_fuel_arr[r], r_ci_arr[r], r_co, h_gap_arr[r],
                n_fuel, n_clad, fuel_mat_ids[r], clad_mat_ids[r],
                mat_law_codes, mat_params, mat_tab_starts, mat_tab_lens, mat_tab_t, mat_tab_k,
                t_radial[n, r, :],
            )
            t_centerline[n, r] = tc
            t_fuel_surf[n, r] = tfs
            t_fuel_avg[n, r] = tfa
            t_fuel_doppler[n, r] = tfd
            t_clad_in[n, r] = tci
            t_clad_out[n, r] = tco


@njit(cache=True)
def _solve_bundle_rods_transient_2d_geom_kernel(
    n_z: int,
    rod_channels: np.ndarray,
    rod_weights: np.ndarray,
    is_guide_tube: np.ndarray,
    q_rod_flat: np.ndarray,
    area_2d: np.ndarray,
    dh_2d: np.ndarray,
    htc_grid_mult: np.ndarray,
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    mass_flow: np.ndarray,
    temperature: np.ndarray,
    mu_tab: np.ndarray,
    k_tab: np.ndarray,
    cp_tab: np.ndarray,
    t_sat_tab: np.ndarray,
    p_min: float,
    dp: float,
    h_min: float,
    dh_tab: float,
    rod_type_code: int,
    r_inner: float,
    r_ci_const: float,
    r_ci_z: np.ndarray,
    r_co: float,
    h_gap: float,
    n_in: int,
    n_clad: int,
    inv_dt: float,
    two_phase: bool,
    t_old_radial: np.ndarray,
    mat_law_codes: np.ndarray,
    mat_params: np.ndarray,
    mat_tab_starts: np.ndarray,
    mat_tab_lens: np.ndarray,
    mat_tab_t: np.ndarray,
    mat_tab_k: np.ndarray,
    mat_density: np.ndarray,
    cp_law_codes: np.ndarray,
    cp_params: np.ndarray,
    cp_tab_starts: np.ndarray,
    cp_tab_lens: np.ndarray,
    cp_tab_t: np.ndarray,
    cp_tab_v: np.ndarray,
    t_radial: np.ndarray,
    t_centerline: np.ndarray,
    t_fuel_surf: np.ndarray,
    t_fuel_avg: np.ndarray,
    t_fuel_doppler: np.ndarray,
    t_clad_in: np.ndarray,
    t_clad_out: np.ndarray,
    htc_out: np.ndarray,
    q_wall_out: np.ndarray,
) -> None:
    n_rods_tot = rod_channels.shape[0]
    n_adj = rod_channels.shape[1]
    n_radial = n_in + n_clad
    has_r_ci_z = r_ci_z.shape[0] == n_z
    for n in range(n_z):
        r_ci = r_ci_z[n] if has_r_ci_z else r_ci_const
        for r in range(n_rods_tot):
            t_bulk = 0.0
            h_db = 0.0
            p_avg_rod = 0.0
            for m in range(n_adj):
                ch = rod_channels[r, m]
                w = rod_weights[r, m]
                p_mid = 0.5 * (pressure[n, ch] + pressure[n + 1, ch])
                h_mid = 0.5 * (enthalpy[n, ch] + enthalpy[n + 1, ch])
                m_mid = 0.5 * (mass_flow[n, ch] + mass_flow[n + 1, ch])
                t_mid = 0.5 * (temperature[n, ch] + temperature[n + 1, ch])
                mu_f = _interp_bilinear(mu_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                k_f = _interp_bilinear(k_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                cp_f = _interp_bilinear(cp_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                h_ch = _dittus_boelter_htc(m_mid, area_2d[n, ch], dh_2d[n, ch], mu_f, k_f, cp_f)
                h_ch *= htc_grid_mult[n, ch]
                t_bulk += w * t_mid
                h_db += w * h_ch
                p_avg_rod += w * p_mid
            if is_guide_tube[r] != 0:
                htc_out[n, r] = h_db
                q_wall_out[n, r] = 0.0
                for k in range(n_radial):
                    t_radial[n, r, k] = t_bulk
                t_centerline[n, r] = t_bulk
                t_fuel_surf[n, r] = t_bulk
                t_fuel_avg[n, r] = t_bulk
                t_fuel_doppler[n, r] = t_bulk
                t_clad_in[n, r] = t_bulk
                t_clad_out[n, r] = t_bulk
                continue
            t_sat_rod = interp_1d(t_sat_tab, p_avg_rod, p_min, dp)
            tc, tfs, tfa, tfd, tci, tco, h_eff, qw = _solve_single_rod_slice_coupled_kernel(
                q_rod_flat[n, r], t_bulk, t_sat_rod, p_avg_rod, h_db, two_phase,
                rod_type_code, r_inner, r_ci, r_co, h_gap, n_in, n_clad, inv_dt,
                t_old_radial[n, r, :], 0, 1,
                mat_law_codes, mat_params, mat_tab_starts, mat_tab_lens, mat_tab_t, mat_tab_k,
                mat_density, cp_law_codes, cp_params, cp_tab_starts, cp_tab_lens, cp_tab_t, cp_tab_v,
                t_radial[n, r, :],
            )
            t_centerline[n, r] = tc
            t_fuel_surf[n, r] = tfs
            t_fuel_avg[n, r] = tfa
            t_fuel_doppler[n, r] = tfd
            t_clad_in[n, r] = tci
            t_clad_out[n, r] = tco
            htc_out[n, r] = h_eff
            q_wall_out[n, r] = qw


@njit(cache=True)
def _solve_core_rods_csr_transient_2d_geom_kernel(
    n_z: int,
    rod_ch_ptr: np.ndarray,
    rod_ch_indices: np.ndarray,
    rod_ch_weights: np.ndarray,
    is_guide_tube: np.ndarray,
    q_rod_flat: np.ndarray,
    area_2d: np.ndarray,
    dh_2d: np.ndarray,
    htc_grid_mult: np.ndarray,
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    mass_flow: np.ndarray,
    temperature: np.ndarray,
    mu_tab: np.ndarray,
    k_tab: np.ndarray,
    cp_tab: np.ndarray,
    t_sat_tab: np.ndarray,
    p_min: float,
    dp: float,
    h_min: float,
    dh_tab: float,
    rod_type_code: int,
    r_inner_arr: np.ndarray,
    r_ci_arr: np.ndarray,
    r_ci_z: np.ndarray,
    r_co_arr: np.ndarray,
    h_gap_arr: np.ndarray,
    fuel_mat_ids: np.ndarray,
    clad_mat_ids: np.ndarray,
    n_in: int,
    n_clad: int,
    inv_dt: float,
    two_phase: bool,
    t_old_radial: np.ndarray,
    mat_law_codes: np.ndarray,
    mat_params: np.ndarray,
    mat_tab_starts: np.ndarray,
    mat_tab_lens: np.ndarray,
    mat_tab_t: np.ndarray,
    mat_tab_k: np.ndarray,
    mat_density: np.ndarray,
    cp_law_codes: np.ndarray,
    cp_params: np.ndarray,
    cp_tab_starts: np.ndarray,
    cp_tab_lens: np.ndarray,
    cp_tab_t: np.ndarray,
    cp_tab_v: np.ndarray,
    t_radial: np.ndarray,
    t_centerline: np.ndarray,
    t_fuel_surf: np.ndarray,
    t_fuel_avg: np.ndarray,
    t_fuel_doppler: np.ndarray,
    t_clad_in: np.ndarray,
    t_clad_out: np.ndarray,
    htc_out: np.ndarray,
    q_wall_out: np.ndarray,
) -> None:
    n_rods_tot = rod_ch_ptr.shape[0] - 1
    n_radial = n_in + n_clad
    has_r_ci_z = r_ci_z.shape[0] == n_z
    for n in range(n_z):
        for r in range(n_rods_tot):
            t_bulk = 0.0
            h_db = 0.0
            p_avg_rod = 0.0
            for idx in range(rod_ch_ptr[r], rod_ch_ptr[r + 1]):
                ch = rod_ch_indices[idx]
                w = rod_ch_weights[idx]
                p_mid = 0.5 * (pressure[n, ch] + pressure[n + 1, ch])
                h_mid = 0.5 * (enthalpy[n, ch] + enthalpy[n + 1, ch])
                m_mid = 0.5 * (mass_flow[n, ch] + mass_flow[n + 1, ch])
                t_mid = 0.5 * (temperature[n, ch] + temperature[n + 1, ch])
                mu_f = _interp_bilinear(mu_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                k_f = _interp_bilinear(k_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                cp_f = _interp_bilinear(cp_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                h_ch = _dittus_boelter_htc(m_mid, area_2d[n, ch], dh_2d[n, ch], mu_f, k_f, cp_f)
                h_ch *= htc_grid_mult[n, ch]
                t_bulk += w * t_mid
                h_db += w * h_ch
                p_avg_rod += w * p_mid
            if is_guide_tube[r] != 0:
                htc_out[n, r] = h_db
                q_wall_out[n, r] = 0.0
                for k in range(n_radial):
                    t_radial[n, r, k] = t_bulk
                t_centerline[n, r] = t_bulk
                t_fuel_surf[n, r] = t_bulk
                t_fuel_avg[n, r] = t_bulk
                t_fuel_doppler[n, r] = t_bulk
                t_clad_in[n, r] = t_bulk
                t_clad_out[n, r] = t_bulk
                continue
            r_ci = r_ci_z[n] if has_r_ci_z else r_ci_arr[r]
            t_sat_rod = interp_1d(t_sat_tab, p_avg_rod, p_min, dp)
            tc, tfs, tfa, tfd, tci, tco, h_eff, qw = _solve_single_rod_slice_coupled_kernel(
                q_rod_flat[n, r], t_bulk, t_sat_rod, p_avg_rod, h_db, two_phase,
                rod_type_code, r_inner_arr[r], r_ci, r_co_arr[r], h_gap_arr[r],
                n_in, n_clad, inv_dt, t_old_radial[n, r, :],
                fuel_mat_ids[r], clad_mat_ids[r],
                mat_law_codes, mat_params, mat_tab_starts, mat_tab_lens, mat_tab_t, mat_tab_k,
                mat_density, cp_law_codes, cp_params, cp_tab_starts, cp_tab_lens, cp_tab_t, cp_tab_v,
                t_radial[n, r, :],
            )
            t_centerline[n, r] = tc
            t_fuel_surf[n, r] = tfs
            t_fuel_avg[n, r] = tfa
            t_fuel_doppler[n, r] = tfd
            t_clad_in[n, r] = tci
            t_clad_out[n, r] = tco
            htc_out[n, r] = h_eff
            q_wall_out[n, r] = qw


@njit(cache=True)
def _compute_rod_coolant_bulk_htc_csr_kernel(
    n_z: int,
    rod_ch_ptr: np.ndarray,
    rod_ch_indices: np.ndarray,
    rod_ch_weights: np.ndarray,
    area_2d: np.ndarray,
    dh_2d: np.ndarray,
    htc_grid_mult: np.ndarray,
    pressure: np.ndarray,
    enthalpy: np.ndarray,
    mass_flow: np.ndarray,
    temperature: np.ndarray,
    mu_tab: np.ndarray,
    k_tab: np.ndarray,
    cp_tab: np.ndarray,
    p_min: float,
    dp: float,
    h_min: float,
    dh_tab: float,
    t_bulk_out: np.ndarray,
    p_out: np.ndarray,
    htc_out: np.ndarray,
) -> None:
    """Calcula `(t_bulk, pressure, htc_DB)` por vareta para contorno Robin-Neumann (OFFBEAT)."""
    n_rods = rod_ch_ptr.shape[0] - 1
    for n in range(n_z):
        for r in range(n_rods):
            tb = 0.0
            pm = 0.0
            hc = 0.0
            for idx in range(rod_ch_ptr[r], rod_ch_ptr[r + 1]):
                ch = rod_ch_indices[idx]
                w = rod_ch_weights[idx]
                p_mid = 0.5 * (pressure[n, ch] + pressure[n + 1, ch])
                h_mid = 0.5 * (enthalpy[n, ch] + enthalpy[n + 1, ch])
                m_mid = 0.5 * (mass_flow[n, ch] + mass_flow[n + 1, ch])
                t_mid = 0.5 * (temperature[n, ch] + temperature[n + 1, ch])
                mu_f = _interp_bilinear(mu_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                k_f = _interp_bilinear(k_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                cp_f = _interp_bilinear(cp_tab, p_mid, h_mid, p_min, dp, h_min, dh_tab)
                h_ch = _dittus_boelter_htc(m_mid, area_2d[n, ch], dh_2d[n, ch], mu_f, k_f, cp_f)
                h_ch *= htc_grid_mult[n, ch]
                tb += w * t_mid
                pm += w * p_mid
                hc += w * h_ch
            t_bulk_out[n, r] = tb
            p_out[n, r] = pm
            htc_out[n, r] = hc


def compute_rod_coolant_bulk_and_htc(
    geom: SubchannelGeometry,
    state: SubchannelState,
    fluid: FluidTable2D,
    rod_ch_ptr: NDArray[np.int32],
    rod_ch_indices: NDArray[np.int32],
    rod_ch_weights: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Retorna `(t_bulk, pressure, htc)` [K, Pa, W/(m^2*K)] por `(n_z, n_rods)` em SI."""
    n_z = geom.n_z
    n_rods = int(rod_ch_ptr.shape[0] - 1)
    t_bulk_out = np.empty((n_z, n_rods), dtype=np.float64)
    p_out = np.empty((n_z, n_rods), dtype=np.float64)
    htc_out = np.empty((n_z, n_rods), dtype=np.float64)
    _compute_rod_coolant_bulk_htc_csr_kernel(
        n_z,
        np.ascontiguousarray(rod_ch_ptr, dtype=np.int32),
        np.ascontiguousarray(rod_ch_indices, dtype=np.int32),
        np.ascontiguousarray(rod_ch_weights, dtype=np.float64),
        geom.effective_area_2d(),
        geom.effective_dh_2d(),
        np.ascontiguousarray(geom.htc_grid_mult, dtype=np.float64),
        np.ascontiguousarray(state.pressure, dtype=np.float64),
        np.ascontiguousarray(state.enthalpy, dtype=np.float64),
        np.ascontiguousarray(state.mass_flow, dtype=np.float64),
        np.ascontiguousarray(state.temperature, dtype=np.float64),
        np.ascontiguousarray(fluid.mu, dtype=np.float64),
        np.ascontiguousarray(fluid.k, dtype=np.float64),
        np.ascontiguousarray(fluid.cp, dtype=np.float64),
        float(fluid.p_min),
        float(fluid.dp),
        float(fluid.h_min),
        float(fluid.dh),
        t_bulk_out,
        p_out,
        htc_out,
    )
    return t_bulk_out, p_out, htc_out
