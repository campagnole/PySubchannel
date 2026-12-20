"""Adaptador multifísico OpenMC ↔ PySubchannel (Anel 3, v0.5.0).

Suporta:
  - `OpenMCLibDriver`: acoplamento em memória via `openmc.lib` (*import lazy*).
  - `OpenMCSubprocessDriver`: execução *out-of-process* com atualização XML e leitura H5 (*lazy*).
  - `SurrogateNeutronicsDriver`: modelo difusivo/analítico físico com feedback Doppler + densidade
    de moderador, deslocamento axial sob ebulição e ruído estocástico Monte Carlo opcional.
  - `OpenMCCoupler`: iteração Picard / Robbins-Monro / Aitken, modo **fine-mesh 1:1** (Vieira et al.,
    2020) ou conservativo via `MeshMapper`, critério estatístico opcional via sigma(k_eff)/sigma(P)
    e integração direta com `uncertainty.run_gci_discretization_study`.
"""

from __future__ import annotations

import math
import subprocess
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from pysubchannel.coupling.base import (
    CouplableThermalHydraulics,
    CouplingDependencyError,
    CouplingIterationRecord,
    CouplingResult,
)
from pysubchannel.coupling.mesh_mapper import MeshMapper, extract_session_coordinates
from pysubchannel.coupling.relaxation import FieldRelaxer, RelaxationConfig
from pysubchannel.coupling.uncertainty import (
    DiscretizationUncertaintyReport,
    run_gci_discretization_study,
)

# Conversão exata: 1 eV = 1.602176634e-19 J (CODATA 2018 / SI)
EV_TO_JOULE = 1.602176634e-19


@dataclass(frozen=True)
class OpenMCTallyResult:
    """Resultado de uma execução de transporte Monte Carlo (unidades explícitas)."""

    heating_raw: NDArray[np.float64]
    heating_std: NDArray[np.float64] | None
    k_eff: float
    k_eff_std: float
    unit: str = "eV/src"  # "eV/src" | "W" | "W/m"
    source_rate_n_s: float | None = None


class OpenMCDriver(Protocol):
    """Protocolo unificado para drivers Monte Carlo (OpenMC lib, subprocess, Serpent IFC, surrogate)."""

    def initialize(self) -> None:
        ...

    def update_materials(
        self,
        t_fuel_k: NDArray[np.float64],
        t_cool_k: NDArray[np.float64],
        rho_cool_g_cm3: NDArray[np.float64],
    ) -> None:
        ...

    def run_transport(self) -> OpenMCTallyResult:
        ...

    def finalize(self) -> None:
        ...


@dataclass(frozen=True)
class OpenMCCouplingConfig:
    """Configuração da iteração acoplada neutrônica Monte Carlo ↔ termo-hidráulica."""

    total_power_w: float
    symmetry_factor: float = 1.0
    mapping_mode: str = "one_to_one"  # "one_to_one" | "conservative_mesh" | "unstructured"
    relaxation: RelaxationConfig = field(default_factory=RelaxationConfig)
    relax_target: str = "power"  # "power" | "feedback" | "both"
    max_iterations: int = 25
    tol_power: float = 1.0e-4
    tol_t_fuel_k: float = 0.5
    tol_rho_kg_m3: float = 0.5
    tol_keff_pcm: float = 10.0
    use_mc_sigma_criterion: bool = False
    mc_sigma_multiplier: float = 2.0
    power_conservation_tol: float = 1.0e-12
    t_fuel_bounds_k: tuple[float, float] = (293.6, 2500.0)
    t_cool_bounds_k: tuple[float, float] = (293.6, 900.0)
    normalize_power: bool = True

    def __post_init__(self) -> None:
        if not (math.isfinite(self.total_power_w) and self.total_power_w > 0.0):
            raise ValueError(f"total_power_w deve ser finito e > 0 W, recebido {self.total_power_w}.")
        if not (math.isfinite(self.symmetry_factor) and self.symmetry_factor > 0.0):
            raise ValueError(f"symmetry_factor deve ser > 0, recebido {self.symmetry_factor}.")
        if self.mapping_mode not in ("one_to_one", "conservative_mesh", "unstructured"):
            raise ValueError(f"mapping_mode inválido: '{self.mapping_mode}'.")
        if self.relax_target not in ("power", "feedback", "both"):
            raise ValueError(f"relax_target inválido: '{self.relax_target}'.")
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations deve ser >= 1, recebido {self.max_iterations}.")


def normalize_heating_to_power_w(
    tally: OpenMCTallyResult,
    target_power_w: float,
    *,
    normalize: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Converte tally de aquecimento (`eV/src`, `W` ou `W/m`) em potência total por célula [W]."""
    raw = np.maximum(np.asarray(tally.heating_raw, dtype=np.float64), 0.0)
    std = (
        np.maximum(np.asarray(tally.heating_std, dtype=np.float64), 0.0)
        if tally.heating_std is not None
        else None
    )
    unit_key = tally.unit.strip().lower()
    if unit_key == "ev/src":
        if tally.source_rate_n_s is not None and not normalize:
            scale = EV_TO_JOULE * float(tally.source_rate_n_s)
            p_w = raw * scale
            p_std = std * scale if std is not None else None
            return p_w, p_std
        # Normalização conservativa exata em target_power_w
        raw_j = raw * EV_TO_JOULE
        total_j = float(np.sum(raw_j))
        if total_j <= 0.0:
            raise ValueError("Tally de aquecimento OpenMC possui soma total nula ou negativa.")
        scale = float(target_power_w) / total_j
        p_w = raw_j * scale
        p_std = (std * EV_TO_JOULE * scale) if std is not None else None
        return p_w, p_std
    if unit_key in ("w", "w/m"):
        if normalize:
            total = float(np.sum(raw))
            if total <= 0.0:
                raise ValueError("Tally de potência possui soma total nula ou negativa.")
            scale = float(target_power_w) / total
            p_w = raw * scale
            p_std = std * scale if std is not None else None
            return p_w, p_std
        return raw.copy(), (std.copy() if std is not None else None)
    raise ValueError(f"Unidade de tally não suportada: '{tally.unit}'. Use 'eV/src', 'W' ou 'W/m'.")


class OpenMCLibDriver:
    """Driver OpenMC em memória via `openmc.lib` (import estritamente lazy)."""

    def __init__(
        self,
        *,
        fuel_cell_ids: NDArray[np.int32] | list[int],
        cool_cell_ids: NDArray[np.int32] | list[int],
        cool_material_ids: NDArray[np.int32] | list[int],
        heating_tally_id: int,
        argv: list[str] | None = None,
    ) -> None:
        self.fuel_cell_ids = [int(v) for v in fuel_cell_ids]
        self.cool_cell_ids = [int(v) for v in cool_cell_ids]
        self.cool_material_ids = [int(v) for v in cool_material_ids]
        self.heating_tally_id = int(heating_tally_id)
        self.argv = list(argv) if argv is not None else []
        self._openmc_lib: Any = None

    def _require_openmc_lib(self) -> Any:
        if self._openmc_lib is None:
            try:
                import openmc.lib as openmc_lib
            except ImportError as exc:
                raise CouplingDependencyError(
                    "OpenMC (`openmc.lib`) não está instalado neste ambiente. "
                    "Instale OpenMC via conda-forge (`conda install -c conda-forge openmc`) "
                    "ou utilize `SurrogateNeutronicsDriver` para testes/demonstrações."
                ) from exc
            self._openmc_lib = openmc_lib
        return self._openmc_lib

    def initialize(self) -> None:
        lib = self._require_openmc_lib()
        lib.init(args=self.argv)

    def update_materials(
        self,
        t_fuel_k: NDArray[np.float64],
        t_cool_k: NDArray[np.float64],
        rho_cool_g_cm3: NDArray[np.float64],
    ) -> None:
        lib = self._require_openmc_lib()
        tf = np.asarray(t_fuel_k, dtype=np.float64).ravel()
        tc = np.asarray(t_cool_k, dtype=np.float64).ravel()
        rc = np.asarray(rho_cool_g_cm3, dtype=np.float64).ravel()
        for cid, val in zip(self.fuel_cell_ids, tf, strict=False):
            lib.cells[cid].set_temperature(float(val))
        for cid, val in zip(self.cool_cell_ids, tc, strict=False):
            lib.cells[cid].set_temperature(float(val))
        for mid, val in zip(self.cool_material_ids, rc, strict=False):
            lib.materials[mid].set_density("g/cm3", float(val))

    def run_transport(self) -> OpenMCTallyResult:
        lib = self._require_openmc_lib()
        lib.run()
        keff_val, keff_std = lib.keff()
        tally = lib.tallies[self.heating_tally_id]
        mean = np.ascontiguousarray(np.asarray(tally.mean, dtype=np.float64).ravel())
        std = np.ascontiguousarray(np.asarray(tally.std_dev, dtype=np.float64).ravel())
        return OpenMCTallyResult(
            heating_raw=mean,
            heating_std=std,
            k_eff=float(keff_val),
            k_eff_std=float(keff_std),
            unit="eV/src",
        )

    def finalize(self) -> None:
        if self._openmc_lib is not None:
            self._openmc_lib.finalize()
            self._openmc_lib = None


def patch_openmc_materials_xml(
    xml_path: str | Path,
    rho_by_material_id_g_cm3: dict[int, float],
    temp_by_material_id_k: dict[int, float] | None = None,
) -> Path:
    """Atualiza densidades (`g/cm^3`) e temperaturas (`K`) em `materials.xml` do OpenMC."""
    target = Path(xml_path)
    tree = ET.parse(target)
    root = tree.getroot()
    for mat_el in root.findall("material"):
        mid_raw = mat_el.attrib.get("id")
        if mid_raw is None:
            continue
        mid = int(mid_raw)
        if mid in rho_by_material_id_g_cm3:
            dens_el = mat_el.find("density")
            if dens_el is None:
                dens_el = ET.SubElement(mat_el, "density")
            dens_el.attrib["units"] = "g/cm3"
            dens_el.attrib["value"] = f"{float(rho_by_material_id_g_cm3[mid]):.8f}"
        if temp_by_material_id_k is not None and mid in temp_by_material_id_k:
            mat_el.attrib["temperature"] = f"{float(temp_by_material_id_k[mid]):.4f}"
    tree.write(target, encoding="utf-8", xml_declaration=True)
    return target


class OpenMCSubprocessDriver:
    """Driver OpenMC *out-of-process* (XML patching + subprocess + statepoint H5 lazy)."""

    def __init__(
        self,
        working_dir: str | Path,
        *,
        cool_material_ids: list[int],
        fuel_material_ids: list[int] | None = None,
        heating_tally_id: int = 1,
        executable: str = "openmc",
        runner_fn: Callable[[list[str], Path], int] | None = None,
        statepoint_reader: Callable[[Path, int], OpenMCTallyResult] | None = None,
    ) -> None:
        self.working_dir = Path(working_dir)
        self.cool_material_ids = [int(v) for v in cool_material_ids]
        self.fuel_material_ids = [int(v) for v in (fuel_material_ids or [])]
        self.heating_tally_id = int(heating_tally_id)
        self.executable = str(executable)
        self._runner_fn = runner_fn
        self._statepoint_reader = statepoint_reader

    def initialize(self) -> None:
        if not self.working_dir.exists():
            raise FileNotFoundError(f"Diretório OpenMC não encontrado: {self.working_dir}")

    def update_materials(
        self,
        t_fuel_k: NDArray[np.float64],
        t_cool_k: NDArray[np.float64],
        rho_cool_g_cm3: NDArray[np.float64],
    ) -> None:
        mat_xml = self.working_dir / "materials.xml"
        if not mat_xml.is_file():
            raise FileNotFoundError(f"Arquivo materials.xml ausente em {self.working_dir}")
        rc = np.asarray(rho_cool_g_cm3, dtype=np.float64).ravel()
        tc = np.asarray(t_cool_k, dtype=np.float64).ravel()
        tf = np.asarray(t_fuel_k, dtype=np.float64).ravel()
        rho_map = {
            mid: float(rc[idx % rc.size]) for idx, mid in enumerate(self.cool_material_ids)
        }
        temp_map = {
            mid: float(tc[idx % tc.size]) for idx, mid in enumerate(self.cool_material_ids)
        }
        for idx, mid in enumerate(self.fuel_material_ids):
            temp_map[mid] = float(tf[idx % tf.size])
        patch_openmc_materials_xml(mat_xml, rho_map, temp_map)

    def _read_statepoint_default(self, sp_path: Path, tally_id: int) -> OpenMCTallyResult:
        try:
            import openmc
        except ImportError as exc:
            raise CouplingDependencyError(
                "Pacote `openmc` não instalado para leitura de statepoint HDF5. "
                "Instale OpenMC ou forneça `statepoint_reader` customizado."
            ) from exc
        with openmc.StatePoint(str(sp_path)) as sp:
            tally = sp.get_tally(id=tally_id)
            mean = np.ascontiguousarray(np.asarray(tally.mean, dtype=np.float64).ravel())
            std = np.ascontiguousarray(np.asarray(tally.std_dev, dtype=np.float64).ravel())
            return OpenMCTallyResult(
                heating_raw=mean,
                heating_std=std,
                k_eff=float(sp.keff.nominal_value),
                k_eff_std=float(sp.keff.std_dev),
                unit="eV/src",
            )

    def run_transport(self) -> OpenMCTallyResult:
        cmd = [self.executable]
        if self._runner_fn is not None:
            rc = int(self._runner_fn(cmd, self.working_dir))
        else:
            proc = subprocess.run(cmd, cwd=self.working_dir, check=False)
            rc = int(proc.returncode)
        if rc != 0:
            raise RuntimeError(f"Execução OpenMC falhou com código {rc} em {self.working_dir}.")
        candidates = sorted(self.working_dir.glob("statepoint.*.h5"))
        if not candidates:
            raise FileNotFoundError(f"Nenhum statepoint.*.h5 encontrado em {self.working_dir}.")
        sp_path = candidates[-1]
        if self._statepoint_reader is not None:
            return self._statepoint_reader(sp_path, self.heating_tally_id)
        return self._read_statepoint_default(sp_path, self.heating_tally_id)

    def finalize(self) -> None:
        return None


class SurrogateNeutronicsDriver:
    """Driver neutrônico difusivo/analítico físico para testes, exemplos e GUI.

    Modela:
      - Feedback Doppler (`alpha_doppler_pcm_k`) na temperatura efetiva do combustível.
      - Feedback de densidade de moderador (`alpha_rho_pcm_kg_m3`) deslocando o pico axial
        de potência em direção à base (mais densa) quando há aquecimento/ebulição.
      - Ruído estocástico Monte Carlo gaussiano opcional e reproduzível via `seed`.
    """

    def __init__(
        self,
        n_axial: int,
        n_lateral: int,
        *,
        z_nodes: NDArray[np.float64] | None = None,
        total_power_w: float = 1.0e6,
        k_eff_ref: float = 1.005,
        t_fuel_ref_k: float = 900.0,
        rho_cool_ref_kg_m3: float = 720.0,
        alpha_doppler_pcm_k: float = -3.0,
        alpha_rho_pcm_kg_m3: float = 15.0,
        axial_tilt_sensitivity: float = 0.35,
        mc_noise_rel: float = 0.0,
        k_eff_noise_pcm: float = 0.0,
        seed: int = 42,
        radial_shape: NDArray[np.float64] | None = None,
    ) -> None:
        if n_axial < 1 or n_lateral < 1:
            raise ValueError("n_axial e n_lateral devem ser >= 1.")
        self.n_axial = int(n_axial)
        self.n_lateral = int(n_lateral)
        self.total_power_w = float(total_power_w)
        self.k_eff_ref = float(k_eff_ref)
        self.t_fuel_ref_k = float(t_fuel_ref_k)
        self.rho_cool_ref_kg_m3 = float(rho_cool_ref_kg_m3)
        self.alpha_doppler_pcm_k = float(alpha_doppler_pcm_k)
        self.alpha_rho_pcm_kg_m3 = float(alpha_rho_pcm_kg_m3)
        self.axial_tilt_sensitivity = float(axial_tilt_sensitivity)
        self.mc_noise_rel = float(max(mc_noise_rel, 0.0))
        self.k_eff_noise_pcm = float(max(k_eff_noise_pcm, 0.0))
        self._rng = np.random.default_rng(int(seed))

        if z_nodes is not None:
            zn = np.asarray(z_nodes, dtype=np.float64).ravel()
            zc = 0.5 * (zn[:-1] + zn[1:])
            height = max(float(zn[-1] - zn[0]), 1.0e-12)
            self._u_z = (zc - float(zn[0])) / height
            self._dz = np.diff(zn)
        else:
            self._u_z = (np.arange(self.n_axial, dtype=np.float64) + 0.5) / float(self.n_axial)
            self._dz = np.full(self.n_axial, 1.0 / float(self.n_axial), dtype=np.float64)

        if radial_shape is not None:
            rs = np.maximum(np.asarray(radial_shape, dtype=np.float64).ravel(), 0.0)
            if rs.size != self.n_lateral:
                raise ValueError("radial_shape incompatível com n_lateral.")
            self._radial = rs / max(float(np.mean(rs)), 1.0e-30)
        else:
            self._radial = np.ones(self.n_lateral, dtype=np.float64)

        self._t_fuel = np.full((self.n_axial, self.n_lateral), self.t_fuel_ref_k, dtype=np.float64)
        self._rho_cool = np.full(
            (self.n_axial, self.n_lateral), self.rho_cool_ref_kg_m3, dtype=np.float64
        )
        self._initialized = False

    def initialize(self) -> None:
        self._initialized = True

    def update_materials(
        self,
        t_fuel_k: NDArray[np.float64],
        t_cool_k: NDArray[np.float64],
        rho_cool_g_cm3: NDArray[np.float64],
    ) -> None:
        tf = np.asarray(t_fuel_k, dtype=np.float64)
        rc_si = np.asarray(rho_cool_g_cm3, dtype=np.float64) * 1.0e3  # g/cm³ -> kg/m³
        self._t_fuel = (
            tf.reshape((self.n_axial, self.n_lateral)).copy()
            if tf.size == self.n_axial * self.n_lateral
            else np.full((self.n_axial, self.n_lateral), float(np.mean(tf)), dtype=np.float64)
        )
        self._rho_cool = (
            rc_si.reshape((self.n_axial, self.n_lateral)).copy()
            if rc_si.size == self.n_axial * self.n_lateral
            else np.full((self.n_axial, self.n_lateral), float(np.mean(rc_si)), dtype=np.float64)
        )

    def run_transport(self) -> OpenMCTallyResult:
        # Perfil base cossenoidal simétrico
        base_ax = np.maximum(np.sin(math.pi * self._u_z), 0.05)
        rho_ax = np.mean(self._rho_cool, axis=1)
        rho_mean = max(float(np.mean(rho_ax)), 1.0)
        # Razão de densidade local desloca potência para regiões mais densas (base do núcleo)
        density_mod = np.power(np.clip(rho_ax / rho_mean, 0.25, 2.5), self.axial_tilt_sensitivity)
        p_2d = (base_ax * density_mod)[:, None] * self._radial[None, :] * self._dz[:, None]
        # Acoplamento radial local por densidade
        p_2d *= np.power(np.clip(self._rho_cool / rho_mean, 0.3, 2.0), 0.15 * self.axial_tilt_sensitivity)
        p_2d = np.maximum(p_2d, 1.0e-15)
        p_w = p_2d * (self.total_power_w / float(np.sum(p_2d)))

        # Feedback de reatividade (Doppler + moderador)
        d_tf = float(np.mean(self._t_fuel)) - self.t_fuel_ref_k
        d_rho = float(np.mean(self._rho_cool)) - self.rho_cool_ref_kg_m3
        d_rho_pcm = self.alpha_doppler_pcm_k * d_tf + self.alpha_rho_pcm_kg_m3 * d_rho
        k_eff = self.k_eff_ref + d_rho_pcm * 1.0e-5
        k_std = self.k_eff_noise_pcm * 1.0e-5
        if k_std > 0.0:
            k_eff += float(self._rng.normal(0.0, k_std))

        # Converte para eV/src (1e17 n/s escala didática) para exercitar conversão real na borda
        src_rate = 1.0e17
        raw_ev = p_w / (EV_TO_JOULE * src_rate)
        if self.mc_noise_rel > 0.0:
            std_ev = raw_ev * self.mc_noise_rel
            raw_ev = np.maximum(raw_ev + self._rng.normal(0.0, std_ev), 1.0e-30)
        else:
            std_ev = None

        return OpenMCTallyResult(
            heating_raw=np.ascontiguousarray(raw_ev, dtype=np.float64),
            heating_std=np.ascontiguousarray(std_ev, dtype=np.float64) if std_ev is not None else None,
            k_eff=float(k_eff),
            k_eff_std=float(k_std),
            unit="eV/src",
            source_rate_n_s=src_rate,
        )

    def finalize(self) -> None:
        self._initialized = False


class OpenMCCoupler:
    """Orquestrador Picard / Robbins-Monro / Aitken entre neutrônica MC e PySubchannel."""

    def __init__(
        self,
        session: CouplableThermalHydraulics,
        driver: OpenMCDriver,
        config: OpenMCCouplingConfig,
        *,
        mapper_power: MeshMapper | None = None,
        mapper_feedback: MeshMapper | None = None,
        z_nodes_neutronics: NDArray[np.float64] | None = None,
    ) -> None:
        self.session = session
        self.driver = driver
        self.config = config
        self.z_nodes_neutronics = (
            np.asarray(z_nodes_neutronics, dtype=np.float64)
            if z_nodes_neutronics is not None
            else None
        )
        self.mapper_power = mapper_power
        self.mapper_feedback = mapper_feedback
        self._power_relaxer = FieldRelaxer(config.relaxation)
        self._tf_relaxer = FieldRelaxer(config.relaxation)
        self._rho_relaxer = FieldRelaxer(config.relaxation)

    def _build_default_mappers(
        self,
        p_shape_mc: tuple[int, ...],
    ) -> tuple[MeshMapper, MeshMapper]:
        sess: Any = self.session
        coords = extract_session_coordinates(sess)
        n_z_th = int(coords.dz.size)
        n_ch_th = int(coords.channel_bounds.shape[0])
        n_cells_th = n_z_th * n_ch_th
        n_cells_mc = int(np.prod(p_shape_mc))

        if self.mapper_power is not None and self.mapper_feedback is not None:
            return self.mapper_power, self.mapper_feedback

        if self.config.mapping_mode == "one_to_one" or (
            n_cells_mc == n_cells_th and self.z_nodes_neutronics is None
        ):
            mp = MeshMapper.identity_1to1(n_cells_th, n_axial=n_z_th, n_lateral=n_ch_th)
            return mp, mp

        if self.z_nodes_neutronics is not None:
            n_lat = max(n_cells_mc // max(int(self.z_nodes_neutronics.size - 1), 1), 1)
            if n_lat == n_ch_th:
                mp = MeshMapper.from_axial_grids(
                    self.z_nodes_neutronics, coords.z_nodes, n_lateral=n_ch_th
                )
                mf = MeshMapper.from_axial_grids(
                    coords.z_nodes, self.z_nodes_neutronics, n_lateral=n_ch_th
                )
                return mp, mf

        # Fallback: sobreposição axial com distribuição uniforme lateral
        z_mc: NDArray[np.float64] = (
            self.z_nodes_neutronics
            if self.z_nodes_neutronics is not None
            else np.linspace(
                float(coords.z_nodes[0]),
                float(coords.z_nodes[-1]),
                n_cells_mc + 1,
                dtype=np.float64,
            )
        )
        mp = MeshMapper.from_axial_grids(z_mc, coords.z_nodes, n_lateral=1)
        mf = MeshMapper.from_axial_grids(coords.z_nodes, z_mc, n_lateral=1)
        return mp, mf

    def _apply_power_to_session(self, q_prime_ch: NDArray[np.float64]) -> None:
        sess: Any = self.session
        if sess.fuel_spec is not None and not getattr(sess, "_external_fuel_solver", False):
            n_z_th = int(q_prime_ch.shape[0])
            if sess.core_model is not None:
                topo = sess.core_model.rod_topology
                n_rods = int(topo.n_rods)
                q_rod_est: NDArray[np.float64] = np.zeros((n_z_th, n_rods), dtype=np.float64)
                for r in range(n_rods):
                    if bool(topo.rod_is_guide_tube[r]):
                        continue
                    s_ptr = int(topo.rod_ch_ptr[r])
                    e_ptr = int(topo.rod_ch_ptr[r + 1])
                    if e_ptr > s_ptr:
                        idxs = topo.rod_ch_indices[s_ptr:e_ptr]
                        wts = topo.rod_ch_weights[s_ptr:e_ptr]
                        w_sum = float(np.sum(wts))
                        if w_sum > 0.0:
                            q_rod_est[:, r] = (q_prime_ch[:, idxs] @ wts) / w_sum
                scale_arr = np.asarray(topo.rod_power_scale, dtype=np.float64)
                for n in range(n_z_th):
                    p_ch_n = float(np.sum(q_prime_ch[n, :]))
                    p_rod_n = float(np.sum(q_rod_est[n, :] * scale_arr))
                    if p_ch_n > 0.0 and p_rod_n > 0.0:
                        q_rod_est[n, :] *= p_ch_n / p_rod_n
                sess.set_core_power(q_prime_ch, q_rod_est)
                return
            if sess.n_rods_side is not None:
                n_r = int(sess.n_rods_side)
                n_ch_side = n_r + 1
                q_rod_est = np.zeros((n_z_th, n_r, n_r), dtype=np.float64)
                gt_mask = getattr(sess, "guide_tube_mask", None)
                for r in range(n_r):
                    for c in range(n_r):
                        if gt_mask is not None and bool(gt_mask[r, c]):
                            continue
                        ch_ids = [
                            r * n_ch_side + c,
                            r * n_ch_side + (c + 1),
                            (r + 1) * n_ch_side + c,
                            (r + 1) * n_ch_side + (c + 1),
                        ]
                        q_rod_est[:, r, c] = np.mean(q_prime_ch[:, ch_ids], axis=1)
                for n in range(n_z_th):
                    p_ch_n = float(np.sum(q_prime_ch[n, :]))
                    p_rod_n = float(np.sum(q_rod_est[n, :, :]))
                    if p_ch_n > 0.0 and p_rod_n > 0.0:
                        q_rod_est[n, :, :] *= p_ch_n / p_rod_n
                sess.set_core_power(q_prime_ch, q_rod_est)
                return
        self.session.set_linear_power(q_prime_ch)

    def run_steady(
        self,
        *,
        progress_callback: Callable[[CouplingIterationRecord], None] | None = None,
    ) -> CouplingResult:
        """Executa iteração acoplada estacionária com warm-start e verificação de conservação."""
        sess: Any = self.session
        coords = extract_session_coordinates(sess)
        n_z_th = int(coords.dz.size)
        n_ch_th = int(coords.channel_bounds.shape[0])
        dz_th = coords.dz
        target_p_w = float(self.config.total_power_w) / float(self.config.symmetry_factor)

        self._power_relaxer.reset()
        self._tf_relaxer.reset()
        self._rho_relaxer.reset()

        self.driver.initialize()
        history: list[CouplingIterationRecord] = []
        p_ch_prev: NDArray[np.float64] | None = None
        tf_prev: NDArray[np.float64] | None = None
        rho_prev: NDArray[np.float64] | None = None
        keff_prev: float | None = None
        last_keff: float | None = None
        last_keff_std: float | None = None
        last_p_err = 0.0
        last_m_err = 0.0
        last_e_err = 0.0
        last_res = math.inf
        converged = False
        last_metrics: dict[str, float] = {}

        try:
            for it in range(1, self.config.max_iterations + 1):
                tally = self.driver.run_transport()
                p_mc_w, p_mc_std_w = normalize_heating_to_power_w(
                    tally, target_p_w, normalize=self.config.normalize_power
                )
                mp, mf = self._build_default_mappers(p_mc_w.shape)

                p_th_w: NDArray[np.float64]
                if mp.n_src == p_mc_w.size and mp.n_dst == n_z_th * n_ch_th:
                    p_th_w = mp.map_power_total_w(p_mc_w).reshape((n_z_th, n_ch_th))
                elif mp.n_dst_lateral == 1 and mp.n_dst_axial == n_z_th:
                    p_ax_src = p_mc_w.reshape(mp.n_src_axial or p_mc_w.size, -1).sum(axis=1)
                    p_ax_dst = mp.map_power_total_w(p_ax_src).ravel()
                    p_th_w = np.broadcast_to(
                        (p_ax_dst / float(n_ch_th))[:, None], (n_z_th, n_ch_th)
                    ).copy()
                else:
                    p_th_w = mp.map_power_total_w(p_mc_w.ravel()).reshape((n_z_th, n_ch_th))

                last_p_err = mp.verify_conservation(
                    p_mc_w, p_th_w, tol=self.config.power_conservation_tol
                )
                q_prime_raw = p_th_w / dz_th[:, None]

                if p_ch_prev is None:
                    q_prime_eff = q_prime_raw
                    omega_used = 1.0
                    rel_dp = math.inf
                elif self.config.relax_target in ("power", "both"):
                    q_prime_eff, omega_used, rel_dp = self._power_relaxer.update(
                        p_ch_prev / dz_th[:, None], q_prime_raw
                    )
                else:
                    q_prime_eff = q_prime_raw
                    omega_used = 1.0
                    rel_dp = float(
                        np.linalg.norm((q_prime_raw - p_ch_prev / dz_th[:, None]).ravel())
                        / max(float(np.linalg.norm(q_prime_raw.ravel())), 1.0e-30)
                    )

                p_ch_eff = q_prime_eff * dz_th[:, None]
                self._apply_power_to_session(q_prime_eff)
                last_metrics = dict(self.session.solve(dt=None))
                last_m_err = float(last_metrics.get("mass_balance_error", 0.0))
                last_e_err = float(last_metrics.get("energy_balance_error", 0.0))

                fb = self.session.get_neutronics_feedback()
                t_fuel_th = np.clip(
                    np.asarray(fb["t_fuel"], dtype=np.float64),
                    self.config.t_fuel_bounds_k[0],
                    self.config.t_fuel_bounds_k[1],
                )
                t_cool_th = np.clip(
                    np.asarray(fb["t_cool"], dtype=np.float64),
                    self.config.t_cool_bounds_k[0],
                    self.config.t_cool_bounds_k[1],
                )
                rho_cool_th = np.maximum(np.asarray(fb["rho_cool"], dtype=np.float64), 1.0)

                if tf_prev is not None and rho_prev is not None:
                    d_tf_max = float(np.max(np.abs(t_fuel_th - tf_prev))) if t_fuel_th.shape == tf_prev.shape else math.inf
                    d_rho_max = float(np.max(np.abs(rho_cool_th - rho_prev)))
                else:
                    d_tf_max = math.inf
                    d_rho_max = math.inf

                if tf_prev is not None and rho_prev is not None and self.config.relax_target in ("feedback", "both"):
                    tf_use, omega_used, _ = self._tf_relaxer.update(tf_prev, t_fuel_th)
                    rho_use, _, _ = self._rho_relaxer.update(rho_prev, rho_cool_th)
                else:
                    tf_use = t_fuel_th
                    rho_use = rho_cool_th

                # Mapeamento do feedback TH -> neutrônica + conversão kg/m³ -> g/cm³ na borda
                if mf.n_src == rho_use.size and mf.n_dst == p_mc_w.size:
                    rho_mc_si = mf.map_intensive_field(rho_use)
                    tc_mc = mf.map_intensive_field(t_cool_th)
                else:
                    rho_mc_si = np.full(p_mc_w.shape, float(np.mean(rho_use)), dtype=np.float64)
                    tc_mc = np.full(p_mc_w.shape, float(np.mean(t_cool_th)), dtype=np.float64)
                if tf_use.size == mf.n_src and mf.n_dst == p_mc_w.size:
                    tf_mc = mf.map_intensive_field(tf_use)
                elif (
                    hasattr(sess, "_project_rod_field_to_channels")
                    and tf_use.ndim == 2
                    and tf_use.shape[0] == n_z_th
                ):
                    tf_ch = np.asarray(sess._project_rod_field_to_channels(tf_use), dtype=np.float64)
                    if tf_ch.size == mf.n_src and mf.n_dst == p_mc_w.size:
                        tf_mc = mf.map_intensive_field(tf_ch)
                    elif p_mc_w.ndim >= 2 and tf_use.shape[0] == p_mc_w.shape[0]:
                        tf_mc = np.broadcast_to(
                            np.mean(tf_use, axis=1)[:, None], p_mc_w.shape
                        ).copy()
                    else:
                        tf_mc = np.full(p_mc_w.shape, float(np.mean(tf_use)), dtype=np.float64)
                elif tf_use.ndim >= 2 and p_mc_w.ndim >= 2 and tf_use.shape[0] == p_mc_w.shape[0]:
                    tf_mc = np.broadcast_to(
                        np.mean(tf_use, axis=1)[:, None], p_mc_w.shape
                    ).copy()
                else:
                    tf_mc = np.full(p_mc_w.shape, float(np.mean(tf_use)), dtype=np.float64)

                self.driver.update_materials(tf_mc, tc_mc, rho_mc_si * 1.0e-3)

                d_keff_pcm = (
                    abs(tally.k_eff - keff_prev) * 1.0e5 if keff_prev is not None else math.inf
                )
                mc_stat_ok = False
                if self.config.use_mc_sigma_criterion and it >= 2:
                    sig_k = max(tally.k_eff_std * 1.0e5, 0.0)
                    k_ok = d_keff_pcm <= max(self.config.tol_keff_pcm, self.config.mc_sigma_multiplier * sig_k)
                    if p_mc_std_w is not None:
                        sig_p_rel = float(
                            np.linalg.norm(p_mc_std_w.ravel())
                            / max(float(np.linalg.norm(p_mc_w.ravel())), 1.0e-30)
                        )
                        p_ok = rel_dp <= max(
                            self.config.tol_power, self.config.mc_sigma_multiplier * sig_p_rel
                        )
                    else:
                        p_ok = rel_dp <= self.config.tol_power
                    mc_stat_ok = bool(k_ok and p_ok)

                det_ok = bool(
                    it >= 2
                    and rel_dp <= self.config.tol_power
                    and d_tf_max <= self.config.tol_t_fuel_k
                    and d_rho_max <= self.config.tol_rho_kg_m3
                    and d_keff_pcm <= self.config.tol_keff_pcm
                )
                last_res = rel_dp
                last_keff = float(tally.k_eff)
                last_keff_std = float(tally.k_eff_std)

                rec = CouplingIterationRecord(
                    iteration=it,
                    residual=float(rel_dp),
                    relaxation_factor=float(omega_used),
                    k_eff=last_keff,
                    k_eff_std=last_keff_std,
                    max_delta_t_fuel_k=float(d_tf_max) if math.isfinite(d_tf_max) else -1.0,
                    max_delta_rho_kg_m3=float(d_rho_max) if math.isfinite(d_rho_max) else -1.0,
                    max_delta_power_rel=float(rel_dp) if math.isfinite(rel_dp) else -1.0,
                    power_conservation_err=float(last_p_err),
                    mass_conservation_err=float(last_m_err),
                    energy_conservation_err=float(last_e_err),
                    mc_converged_statistically=mc_stat_ok,
                )
                history.append(rec)
                if progress_callback is not None:
                    progress_callback(rec)

                p_ch_prev = p_ch_eff.copy()
                tf_prev = tf_use.copy()
                rho_prev = rho_use.copy()
                keff_prev = tally.k_eff

                if det_ok or mc_stat_ok:
                    converged = True
                    break
        finally:
            self.driver.finalize()

        return CouplingResult(
            converged=converged,
            iterations=len(history),
            final_residual=float(last_res) if math.isfinite(last_res) else 0.0,
            history=tuple(history),
            k_eff=last_keff,
            k_eff_std=last_keff_std,
            power_conservation_err=float(last_p_err),
            mass_conservation_err=float(last_m_err),
            energy_conservation_err=float(last_e_err),
            metrics=last_metrics,
        )

    @staticmethod
    def run_gci_study(
        run_mesh_fn: Callable[[int], dict[str, Any]],
        mesh_levels: tuple[int, int, int],
        *,
        domain_length: float = 1.0,
        safety_factor: float = 1.25,
        mc_coverage_k: float = 2.0,
    ) -> DiscretizationUncertaintyReport:
        """Executa estudo sistemático de 3 malhas GCI (Vieira et al., 2020; Celik et al., 2008)."""
        return run_gci_discretization_study(
            run_mesh_fn,
            mesh_levels,
            domain_length=domain_length,
            safety_factor=safety_factor,
            mc_coverage_k=mc_coverage_k,
        )
