"""Multiphysics adapter OpenMC ↔ PySubchannel (Ring 3, v0.5.0).

Supports:
  - `OpenMCLibDriver`: in-memory coupling via `openmc.lib` (*lazy import*).
  - `OpenMCSubprocessDriver`: *out-of-process* execution with XML patching and H5 reading (*lazy*).
  - `SurrogateNeutronicsDriver`: physical diffusive/analytic model with Doppler + moderator
    density feedback, axial power shift under boiling, and optional Monte Carlo stochastic noise.
  - `OpenMCCoupler`: Picard / Robbins-Monro / Aitken iteration, **fine-mesh 1:1** mode
    (Vieira et al., 2020) or conservative mode via `MeshMapper`, optional statistical criterion
    using sigma(k_eff)/sigma(P), and direct integration with `uncertainty.run_gci_discretization_study`.
"""

from __future__ import annotations

import math
import subprocess
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from pysubchannel.core.properties import build_analytic_pwr_table
from pysubchannel.core.state import FluidTable2D
from pysubchannel.coupling.base import (
    CouplableThermalHydraulics,
    CouplingDependencyError,
    CouplingIterationRecord,
    CouplingResult,
)
from pysubchannel.coupling.common.mesh_mapper import MeshMapper, extract_session_coordinates
from pysubchannel.coupling.common.relaxation import FieldRelaxer, RelaxationConfig
from pysubchannel.coupling.common.uncertainty import (
    DiscretizationUncertaintyReport,
    run_gci_discretization_study,
)
from pysubchannel.coupling.registry import register_coupling_adapter

# Exact conversion: 1 eV = 1.602176634e-19 J (CODATA 2018 / SI)
EV_TO_JOULE = 1.602176634e-19


@dataclass(frozen=True)
class OpenMCTallyResult:
    """Result of a Monte Carlo transport run (explicit units)."""

    heating_raw: NDArray[np.float64]
    heating_std: NDArray[np.float64] | None
    k_eff: float
    k_eff_std: float
    unit: str = "eV/src"  # "eV/src" | "W" | "W/m"
    source_rate_n_s: float | None = None


class OpenMCDriver(Protocol):
    """Unified protocol for Monte Carlo drivers (OpenMC lib, subprocess, Serpent IFC, surrogate)."""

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
    """Configuration for coupled Monte Carlo neutronics ↔ thermal-hydraulics iteration."""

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
            raise ValueError(f"total_power_w must be finite and > 0 W, got {self.total_power_w}.")
        if not (math.isfinite(self.symmetry_factor) and self.symmetry_factor > 0.0):
            raise ValueError(f"symmetry_factor must be > 0, got {self.symmetry_factor}.")
        if self.mapping_mode not in ("one_to_one", "conservative_mesh", "unstructured"):
            raise ValueError(f"Invalid mapping_mode: '{self.mapping_mode}'.")
        if self.relax_target not in ("power", "feedback", "both"):
            raise ValueError(f"Invalid relax_target: '{self.relax_target}'.")
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations must be >= 1, got {self.max_iterations}.")


def normalize_heating_to_power_w(
    tally: OpenMCTallyResult,
    target_power_w: float,
    *,
    normalize: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Convert heating tally (`eV/src`, `W`, or `W/m`) to total power per cell [W]."""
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
        # Exact conservative normalization to target_power_w
        raw_j = raw * EV_TO_JOULE
        total_j = float(np.sum(raw_j))
        if total_j <= 0.0:
            raise ValueError("OpenMC heating tally has zero or negative total sum.")
        scale = float(target_power_w) / total_j
        p_w = raw_j * scale
        p_std = (std * EV_TO_JOULE * scale) if std is not None else None
        return p_w, p_std
    if unit_key in ("w", "w/m"):
        if normalize:
            total = float(np.sum(raw))
            if total <= 0.0:
                raise ValueError("Power tally has zero or negative total sum.")
            scale = float(target_power_w) / total
            p_w = raw * scale
            p_std = std * scale if std is not None else None
            return p_w, p_std
        return raw.copy(), (std.copy() if std is not None else None)
    raise ValueError(f"Unsupported tally unit: '{tally.unit}'. Use 'eV/src', 'W', or 'W/m'.")


class OpenMCLibDriver:
    """In-memory OpenMC driver via `openmc.lib` (strictly lazy import)."""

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
                    "OpenMC (`openmc.lib`) is not installed in this environment. "
                    "Install OpenMC via conda-forge (`conda install -c conda-forge openmc`) "
                    "or use `SurrogateNeutronicsDriver` for tests/demos."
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
    """Update densities (`g/cm^3`) and temperatures (`K`) in OpenMC `materials.xml`."""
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
    """*Out-of-process* OpenMC driver (XML patching + subprocess + lazy H5 statepoint)."""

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
            raise FileNotFoundError(f"OpenMC directory not found: {self.working_dir}")

    def update_materials(
        self,
        t_fuel_k: NDArray[np.float64],
        t_cool_k: NDArray[np.float64],
        rho_cool_g_cm3: NDArray[np.float64],
    ) -> None:
        mat_xml = self.working_dir / "materials.xml"
        if not mat_xml.is_file():
            raise FileNotFoundError(f"Missing materials.xml in {self.working_dir}")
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
                "Package `openmc` is not installed for reading HDF5 statepoints. "
                "Install OpenMC or supply a custom `statepoint_reader`."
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
            raise RuntimeError(f"OpenMC execution failed with exit code {rc} in {self.working_dir}.")
        candidates = sorted(self.working_dir.glob("statepoint.*.h5"))
        if not candidates:
            raise FileNotFoundError(f"No statepoint.*.h5 found in {self.working_dir}.")
        sp_path = candidates[-1]
        if self._statepoint_reader is not None:
            return self._statepoint_reader(sp_path, self.heating_tally_id)
        return self._read_statepoint_default(sp_path, self.heating_tally_id)

    def finalize(self) -> None:
        return None


class SurrogateNeutronicsDriver:
    """Physical diffusive/analytic neutronics driver for tests, examples, and GUI.

    Models:
      - Doppler feedback (`alpha_doppler_pcm_k`) on the effective fuel temperature.
      - Moderator density feedback (`alpha_rho_pcm_kg_m3`) shifting the axial power peak
        toward the bottom (denser region) under heating/boiling.
      - Optional reproducible Gaussian Monte Carlo stochastic noise via `seed`.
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
            raise ValueError("n_axial and n_lateral must be >= 1.")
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
                raise ValueError("radial_shape is incompatible with n_lateral.")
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
        # Symmetric cosine baseline profile
        base_ax = np.maximum(np.sin(math.pi * self._u_z), 0.05)
        rho_ax = np.mean(self._rho_cool, axis=1)
        rho_mean = max(float(np.mean(rho_ax)), 1.0)
        # Local density ratio shifts power toward denser regions (bottom of the core)
        density_mod = np.power(np.clip(rho_ax / rho_mean, 0.25, 2.5), self.axial_tilt_sensitivity)
        p_2d = (base_ax * density_mod)[:, None] * self._radial[None, :] * self._dz[:, None]
        # Local radial density coupling
        p_2d *= np.power(np.clip(self._rho_cool / rho_mean, 0.3, 2.0), 0.15 * self.axial_tilt_sensitivity)
        p_2d = np.maximum(p_2d, 1.0e-15)
        p_w = p_2d * (self.total_power_w / float(np.sum(p_2d)))

        # Reactivity feedback (Doppler + moderator)
        d_tf = float(np.mean(self._t_fuel)) - self.t_fuel_ref_k
        d_rho = float(np.mean(self._rho_cool)) - self.rho_cool_ref_kg_m3
        d_rho_pcm = self.alpha_doppler_pcm_k * d_tf + self.alpha_rho_pcm_kg_m3 * d_rho
        k_eff = self.k_eff_ref + d_rho_pcm * 1.0e-5
        k_std = self.k_eff_noise_pcm * 1.0e-5
        if k_std > 0.0:
            k_eff += float(self._rng.normal(0.0, k_std))

        # Convert to eV/src (1e17 n/s reference scale) to exercise boundary unit conversion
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


@register_coupling_adapter(
    name="openmc",
    display_name="OpenMC (Monte Carlo Neutronics)",
    domain="neutronics",
    description="OpenMC neutronics <-> PySubchannel (Picard / Robbins-Monro / Aitken; bundle & multi-scale core).",
    package="pysubchannel.coupling.openmc",
    optional_dependencies=("openmc",),
    out_of_process=False,
    ui_enabled_by_default=True,
    reference="Romano et al. (2015); Vieira et al. (2020)",
)
class OpenMCCoupler:
    """Picard / Robbins-Monro / Aitken orchestrator between MC neutronics and PySubchannel."""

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

        # Fallback: axial overlap with uniform lateral distribution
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
        verbose: bool = False,
    ) -> CouplingResult:
        """Run steady-state coupled iteration with warm-start and conservation verification."""
        sess: Any = self.session
        coords = extract_session_coordinates(sess)
        n_z_th = int(coords.dz.size)
        n_ch_th = int(coords.channel_bounds.shape[0])
        dz_th = coords.dz
        target_p_w = float(self.config.total_power_w) / float(self.config.symmetry_factor)

        if verbose:
            from pysubchannel.io.console import (
                compute_power_change_metrics,
                extract_global_th_kpis,
                format_openmc_style_banner,
                format_phase_header,
                format_power_update_block,
                format_th_loop_summary,
            )

            print(
                format_openmc_style_banner(
                    title="PySubchannel — OpenMC Coupled Solver",
                    mode=f"coupled ({self.config.relaxation.scheme})",
                    metadata={
                        "Total Power": f"{target_p_w * 1e-6:.4f} MW",
                        "Max Iterations": str(self.config.max_iterations),
                        "TH Mesh": f"{n_ch_th} channels x {n_z_th} axial levels",
                    },
                ),
                flush=True,
            )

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
                if verbose:
                    print(
                        format_phase_header(f"OPENMC TRANSPORT - ITER {it}/{self.config.max_iterations}"),
                        flush=True,
                    )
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
                if verbose:
                    print(
                        format_phase_header(
                            f"PYSUBCHANNEL THERMAL-HYDRAULICS - ITER {it}/{self.config.max_iterations}"
                        ),
                        flush=True,
                    )
                p_ref_cmp = p_ch_prev if p_ch_prev is not None else np.asarray(sess.state.linear_power * dz_th[:, None], dtype=np.float64)
                p_chg_rms: float | None = None
                p_chg_max: float | None = None
                if float(np.sum(p_ref_cmp)) > 0.0:
                    from pysubchannel.io.console import compute_power_change_metrics

                    pm = compute_power_change_metrics(
                        p_ch_eff,
                        p_ref_cmp,
                        p_raw_w=p_th_w if p_ch_prev is not None else None,
                        z_centers_m=0.5 * (coords.z_nodes[:-1] + coords.z_nodes[1:]),
                        omega_used=omega_used,
                        is_initial_comparison=(p_ch_prev is None),
                    )
                    p_chg_rms = pm.rms_rel
                    p_chg_max = pm.max_rel
                    if verbose:
                        print(format_power_update_block(pm), flush=True)

                self._apply_power_to_session(q_prime_eff)
                last_metrics = dict(self.session.solve(dt=None))
                last_m_err = float(last_metrics.get("mass_balance_error", 0.0))
                last_e_err = float(last_metrics.get("energy_balance_error", 0.0))

                from pysubchannel.io.console import extract_global_th_kpis

                g_kpis = extract_global_th_kpis(sess)
                if verbose:
                    print(
                        format_th_loop_summary(
                            g_kpis,
                            th_metrics=last_metrics,
                            iteration=it,
                            max_iterations=self.config.max_iterations,
                        ),
                        flush=True,
                    )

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

                # Map TH -> neutronics feedback + convert kg/m³ -> g/cm³ at the boundary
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
                    t_fuel_cl_max_k=g_kpis.get("t_fuel_cl_max_k"),
                    t_out_mixed_k=g_kpis.get("t_out_mixed_k"),
                    void_out_avg=g_kpis.get("void_out_avg"),
                    power_rms_rel=p_chg_rms,
                    power_max_rel=p_chg_max,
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
        """Run a systematic 3-mesh GCI study (Vieira et al., 2020; Celik et al., 2008)."""
        return run_gci_discretization_study(
            run_mesh_fn,
            mesh_levels,
            domain_length=domain_length,
            safety_factor=safety_factor,
            mc_coverage_k=mc_coverage_k,
        )


# =============================================================================
# PIN-CENTERED OPENMC ↔ SUBCHANNEL COUPLING UTILITIES (Section 12.8)
# =============================================================================


@dataclass(frozen=True)
class PinCellFeedback:
    """Thermal-hydraulic and Doppler feedback mapped onto pin-centered cells `(n_z, N, N)` [SI]."""

    t_fuel_eff_k: NDArray[np.float64]     # (n_z, n_rods, n_rods) [K]
    t_cool_k: NDArray[np.float64]         # (n_z, n_rods, n_rods) [K]
    rho_cool_kg_m3: NDArray[np.float64]   # (n_z, n_rods, n_rods) [kg/m^3]
    t_cool_inlet_k: float                 # Mass-flow-weighted inlet temperature (lower reflector) [K]
    rho_cool_inlet_kg_m3: float           # Area-weighted inlet density (lower reflector) [kg/m^3]
    t_cool_outlet_k: float                # Mass-flow-weighted outlet temperature (upper reflector) [K]
    rho_cool_outlet_kg_m3: float          # Area-weighted outlet density (upper reflector) [kg/m^3]


@dataclass(frozen=True)
class HierarchicalConvergenceReport:
    """3-tier hierarchical convergence diagnostic for MC-subchannel coupling."""

    delta_keff_pcm: float
    rms_s: float
    rms_u: float | None
    rms_t_fuel_k: float
    rms_t_cool_k: float
    rms_rho_kg_m3: float
    tier1_ok: bool
    tier2_ok: bool
    tier3_noise_floor_ok: bool
    converged: bool
    plateau_ok: bool = False


def pysc_pin_to_openmc_lattice_rc(ry: int, rx: int, n_rods: int) -> tuple[int, int]:
    """Convert PySubchannel/`RegularMesh` pin index `(ry, rx)` (`ry=0` at `-y`)
    to `openmc.RectLattice` index `(r, c)` (`r=0` at `+y`, `c=0` at `-x`).
    """
    n = int(n_rods)
    if n < 1:
        raise ValueError(f"n_rods must be >= 1, got {n_rods}.")
    iy = int(ry)
    ix = int(rx)
    if not (0 <= iy < n and 0 <= ix < n):
        raise ValueError(
            f"Pin index (ry={iy}, rx={ix}) out of range [0, {n - 1}] for {n}x{n} array."
        )
    return (n - 1 - iy, ix)


def compute_pin_effective_fuel_temperature(
    fuel_state: Any,
    n_rods_side: int,
    *,
    formula: str = "arnold_dannels",
) -> NDArray[np.float64]:
    """Compute `T_f,eff` `(n_z, N, N)` [K] from `FuelRodState`.

    Supported formulas:
      - ``"arnold_dannels"``: ``T_s + 0.35 * (T_c - T_s)`` (OpenMC/COBRA-EN/SUBSC standard).
      - ``"rowlands"``: ``(5/9) * T_s + (4/9) * T_c``.
      - ``"volume_avg"``: ``t_fuel_avg``.
    """
    n_r = int(n_rods_side)
    if n_r < 1:
        raise ValueError(f"n_rods_side must be >= 1, got {n_rods_side}.")
    key = formula.strip().lower()
    t_s = np.asarray(fuel_state.t_fuel_surface, dtype=np.float64)
    t_c = np.asarray(fuel_state.t_fuel_centerline, dtype=np.float64)
    n_z = int(t_s.shape[0])
    if key == "arnold_dannels":
        t_eff = t_s + 0.35 * (t_c - t_s)
    elif key == "rowlands":
        t_eff = (5.0 / 9.0) * t_s + (4.0 / 9.0) * t_c
    elif key == "volume_avg":
        t_eff = np.asarray(fuel_state.t_fuel_avg, dtype=np.float64)
    else:
        raise ValueError(
            f"Invalid Doppler formula: '{formula}'. "
            "Use 'arnold_dannels', 'rowlands', or 'volume_avg'."
        )
    if t_eff.size != n_z * n_r * n_r:
        raise ValueError(
            f"fuel_state shape incompatible with n_rods_side={n_r}: "
            f"size={t_eff.size}, expected {n_z * n_r * n_r}."
        )
    return np.ascontiguousarray(t_eff.reshape((n_z, n_r, n_r)), dtype=np.float64)


def extract_pin_cell_feedback(
    session: Any,
    *,
    doppler_formula: str = "arnold_dannels",
) -> PinCellFeedback:
    """Extract pin-centered feedback `(n_z, N, N)` [SI] by quadrant overlap.

    - Moderator density: average weighted by overlap area/volume `A_ov,q`.
    - Moderator temperature: average weighted by overlap mass flow rate `A_ov,q * G_q`.
    - Effective fuel temperature: `compute_pin_effective_fuel_temperature(...)`.
    - Lower/upper reflectors: inlet (`n=0`) and outlet (`n=-1`) averages.
    """
    if getattr(session, "n_rods_side", None) is None:
        raise ValueError(
            "extract_pin_cell_feedback requires a bundle session with `n_rods_side` defined."
        )
    n_r = int(session.n_rods_side)
    n_side = n_r + 1
    geom = session.geom
    state = session.state
    n_z = int(geom.n_z)

    rho_mid = 0.5 * (state.density[:-1, :] + state.density[1:, :])
    t_mid = 0.5 * (state.temperature[:-1, :] + state.temperature[1:, :])
    m_abs_mid = 0.5 * (np.abs(state.mass_flow[:-1, :]) + np.abs(state.mass_flow[1:, :]))
    g_mid = m_abs_mid / np.maximum(geom.area[None, :], 1.0e-30)

    assy = getattr(session, "assembly", None)
    gt_mask_raw = getattr(session, "guide_tube_mask", None)
    gt_mask: NDArray[np.bool_] | None = (
        np.asarray(gt_mask_raw, dtype=np.bool_)
        if gt_mask_raw is not None and np.asarray(gt_mask_raw).shape == (n_r, n_r)
        else None
    )
    if assy is not None:
        pitch = float(assy.pitch)
        w_dist = float(assy.wall_distance) if assy.wall_distance is not None else 0.5 * pitch
        r_pin_fuel = 0.5 * float(assy.rod_diameter)
        r_pin_gt = 0.5 * float(assy.effective_guide_tube_diameter)
        half_p = 0.5 * pitch
        quarter_fuel_area = 0.25 * math.pi * r_pin_fuel * r_pin_fuel
        quarter_gt_area = 0.25 * math.pi * r_pin_gt * r_pin_gt
    else:
        pitch = 1.0
        w_dist = 0.5
        half_p = 0.5
        quarter_fuel_area = 0.0
        quarter_gt_area = 0.0

    # X and Y edges of the subchannel bands and pin-centered cells
    widths = np.full(n_side, pitch, dtype=np.float64)
    widths[0] = w_dist
    widths[-1] = w_dist
    ch_edges = np.zeros(n_side + 1, dtype=np.float64)
    ch_edges[1:] = np.cumsum(widths)
    pin_pos = ch_edges[1:-1]

    rho_pin = np.empty((n_z, n_r, n_r), dtype=np.float64)
    t_pin = np.empty((n_z, n_r, n_r), dtype=np.float64)

    for ry in range(n_r):
        py0 = float(pin_pos[ry]) - half_p
        py1 = float(pin_pos[ry]) + half_p
        for rx in range(n_r):
            px0 = float(pin_pos[rx]) - half_p
            px1 = float(pin_pos[rx]) + half_p
            quarter_pin_area = (
                quarter_gt_area if (gt_mask is not None and bool(gt_mask[ry, rx])) else quarter_fuel_area
            )
            quad_ch = (
                ry * n_side + rx,
                ry * n_side + (rx + 1),
                (ry + 1) * n_side + rx,
                (ry + 1) * n_side + (rx + 1),
            )
            quad_ix = (rx, rx + 1, rx, rx + 1)
            quad_iy = (ry, ry, ry + 1, ry + 1)

            a_ov = np.empty(4, dtype=np.float64)
            for q in range(4):
                ix_q = quad_ix[q]
                iy_q = quad_iy[q]
                ox = max(0.0, min(px1, float(ch_edges[ix_q + 1])) - max(px0, float(ch_edges[ix_q])))
                oy = max(0.0, min(py1, float(ch_edges[iy_q + 1])) - max(py0, float(ch_edges[iy_q])))
                ov_net = ox * oy - quarter_pin_area
                a_ov[q] = max(ov_net, 0.0)
            a_sum = float(np.sum(a_ov))
            if a_sum <= 1.0e-30:
                a_ov[:] = 0.25
                a_sum = 1.0

            ch_idx = list(quad_ch)
            rho_q = rho_mid[:, ch_idx]
            t_q = t_mid[:, ch_idx]
            g_q = g_mid[:, ch_idx]

            rho_pin[:, ry, rx] = (rho_q @ a_ov) / a_sum
            m_ov = g_q * a_ov[None, :]
            m_sum = np.sum(m_ov, axis=1)
            fb_w = rho_q * a_ov[None, :]
            fb_sum = np.maximum(np.sum(fb_w, axis=1), 1.0e-30)
            t_pin[:, ry, rx] = np.where(
                m_sum > 1.0e-30,
                np.sum(m_ov * t_q, axis=1) / np.maximum(m_sum, 1.0e-30),
                np.sum(fb_w * t_q, axis=1) / fb_sum,
            )

    if session.fuel_state is not None:
        t_fuel_eff = compute_pin_effective_fuel_temperature(
            session.fuel_state, n_r, formula=doppler_formula
        )
    else:
        t_fuel_eff = t_pin.copy()

    area_tot = max(float(np.sum(geom.area)), 1.0e-30)
    m_in = np.maximum(state.mass_flow[0, :], 0.0)
    m_out = np.maximum(state.mass_flow[-1, :], 0.0)
    m_in_sum = float(np.sum(m_in))
    m_out_sum = float(np.sum(m_out))

    t_in = (
        float(np.sum(m_in * state.temperature[0, :]) / m_in_sum)
        if m_in_sum > 1.0e-30
        else float(np.mean(state.temperature[0, :]))
    )
    t_out = (
        float(np.sum(m_out * state.temperature[-1, :]) / m_out_sum)
        if m_out_sum > 1.0e-30
        else float(np.mean(state.temperature[-1, :]))
    )
    rho_in = float(np.sum(geom.area * state.density[0, :]) / area_tot)
    rho_out = float(np.sum(geom.area * state.density[-1, :]) / area_tot)

    return PinCellFeedback(
        t_fuel_eff_k=np.ascontiguousarray(t_fuel_eff, dtype=np.float64),
        t_cool_k=np.ascontiguousarray(t_pin, dtype=np.float64),
        rho_cool_kg_m3=np.ascontiguousarray(rho_pin, dtype=np.float64),
        t_cool_inlet_k=t_in,
        rho_cool_inlet_kg_m3=rho_in,
        t_cool_outlet_k=t_out,
        rho_cool_outlet_kg_m3=rho_out,
    )


def map_pin_power_w_to_session(
    session: Any,
    pin_power_w: NDArray[np.float64],
    *,
    z_edges_openmc_m: NDArray[np.float64] | None = None,
    conservation_tol: float = 1.0e-12,
    renormalize_active_pins: bool = False,
) -> tuple[NDArray[np.float64], float]:
    """Apply nodal pin power `(n_z_mc, N, N)` [W] directly to the session.

    Preserves the exact pin-by-pin radial contrast (e.g., 4%/2% checkerboard pattern)
    in `session._q_rod` and conservatively maps 1/4 to each of the 4 adjacent subchannels
    via `session.set_linear_power(q_rod)`.

    When ``renormalize_active_pins=True`` and the session defines ``guide_tube_mask`` with
    any residual deposition in guide/instrumentation tubes (e.g., ``heating-local`` tally),
    zeros those positions and rescales only active fuel rods to conserve the total source
    power identically.
    """
    if getattr(session, "n_rods_side", None) is None:
        raise ValueError(
            "map_pin_power_w_to_session requires a bundle session with `n_rods_side` defined."
        )
    n_r = int(session.n_rods_side)
    p_arr = np.asarray(pin_power_w, dtype=np.float64)
    if p_arr.ndim != 3 or p_arr.shape[1:] != (n_r, n_r):
        raise ValueError(
            f"pin_power_w must have shape (n_z_mc, {n_r}, {n_r}), got {p_arr.shape}."
        )
    if not np.all(np.isfinite(p_arr)):
        raise ValueError("pin_power_w contains non-finite values (NaN/Inf).")
    if np.any(p_arr < 0.0):
        raise ValueError("pin_power_w must be non-negative (>= 0 W).")

    geom = session.geom
    z_dst = np.asarray(geom.z_nodes, dtype=np.float64)
    dz_dst = np.asarray(geom.dz, dtype=np.float64)
    n_z_th = int(dz_dst.size)
    n_z_mc = int(p_arr.shape[0])

    if z_edges_openmc_m is not None:
        z_mc = np.asarray(z_edges_openmc_m, dtype=np.float64).ravel()
        if z_mc.size != n_z_mc + 1:
            raise ValueError(
                f"z_edges_openmc_m must have length {n_z_mc + 1}, got {z_mc.size}."
            )
        z_src = z_mc - float(z_mc[0])
        needs_remap = (
            n_z_mc != n_z_th
            or not bool(np.allclose(z_src, z_dst, atol=1.0e-12, rtol=0.0))
        )
    else:
        if n_z_mc != n_z_th:
            raise ValueError(
                f"n_z_mc ({n_z_mc}) differs from n_z_th ({n_z_th}): provide `z_edges_openmc_m` "
                "for conservative axial remapping."
            )
        z_src = z_dst
        needs_remap = False

    p_th_rod: NDArray[np.float64]
    if needs_remap:
        mapper = MeshMapper.from_axial_grids(z_src, z_dst, n_lateral=n_r * n_r)
        p_th_rod = mapper.map_power_total_w(p_arr.reshape((n_z_mc, n_r * n_r))).reshape(
            (n_z_th, n_r, n_r)
        )
    else:
        p_th_rod = np.ascontiguousarray(p_arr, dtype=np.float64).copy()

    p_src_tot = float(np.sum(p_arr))
    if renormalize_active_pins:
        gt_mask_raw = getattr(session, "guide_tube_mask", None)
        if gt_mask_raw is not None:
            gt_mask = np.asarray(gt_mask_raw, dtype=np.bool_)
            if gt_mask.shape == (n_r, n_r) and bool(np.any(p_th_rod[:, gt_mask] > 0.0)):
                p_th_rod[:, gt_mask] = 0.0
                active_sum = float(np.sum(p_th_rod[:, ~gt_mask]))
                if active_sum <= 0.0:
                    raise ValueError(
                        "renormalize_active_pins=True failed: active-pin power sum is zero."
                    )
                p_th_rod[:, ~gt_mask] *= p_src_tot / active_sum

    q_rod = np.ascontiguousarray(p_th_rod / dz_dst[:, None, None], dtype=np.float64)
    session.set_linear_power(q_rod)

    p_rod_tot = float(np.sum(q_rod * dz_dst[:, None, None]))
    p_ch_tot = float(np.sum(session.state.linear_power * dz_dst[:, None]))
    scale = max(abs(p_src_tot), 1.0e-30)
    err_rod = abs(p_rod_tot - p_src_tot) / scale
    err_ch = abs(p_ch_tot - p_src_tot) / scale
    max_err = max(err_rod, err_ch)
    if max_err > conservation_tol:
        raise ValueError(
            f"Conservation violation in pin->subchannel mapping: "
            f"rod_err={err_rod:.3e}, ch_err={err_ch:.3e} > tol={conservation_tol:.3e}."
        )
    return q_rod, float(max_err)


def unfold_quarter_pin_power_to_full(
    p_quarter: NDArray[np.float64],
    *,
    half_pin_boundary: bool = True,
) -> NDArray[np.float64]:
    """Unfold a quarter-symmetric power field `(..., n_q, n_q)` to `(..., 2*n_q-1, 2*n_q-1)`.

    Quadrant coordinate convention `(qr, qc)`:
      - `(0, 0)` is the assembly center (e.g., central IT in 17x17 with `n_q=9`).
      - `(n_q - 1, n_q - 1)` is the outer corner of the assembly.

    When ``half_pin_boundary=True`` (`RectilinearMesh` in `x >= 0, y >= 0`), cells on the
    symmetry axes (`qr=0` or `qc=0`) represent half-pins and `(0, 0)` represents a quarter-pin;
    their values are scaled by `2` (or `4` at the center) before mirroring, guaranteeing exact
    conservation `sum(full) == 4 * sum(p_quarter)`.
    """
    arr = np.asarray(p_quarter, dtype=np.float64)
    if arr.ndim not in (2, 3) or arr.shape[-1] != arr.shape[-2] or arr.shape[-1] < 1:
        raise ValueError(
            f"p_quarter must have shape (n_q, n_q) or (n_z, n_q, n_q), got {arr.shape}."
        )
    n_q = int(arr.shape[-1])
    n_full = 2 * n_q - 1
    c = n_q - 1

    work = arr.copy()
    if half_pin_boundary:
        work[..., 0, :] *= 2.0
        work[..., :, 0] *= 2.0

    out_shape = (*arr.shape[:-2], n_full, n_full)
    full = np.empty(out_shape, dtype=np.float64)
    # Quadrant +x, +y (ry >= c, rx >= c)
    full[..., c:, c:] = work
    # Quadrant -x, +y (ry >= c, rx <= c)
    full[..., c:, :c] = work[..., :, n_q - 1 : 0 : -1]
    # Quadrant +x, -y (ry <= c, rx >= c)
    full[..., :c, c:] = work[..., n_q - 1 : 0 : -1, :]
    # Quadrant -x, -y (ry <= c, rx <= c)
    full[..., :c, :c] = work[..., n_q - 1 : 0 : -1, n_q - 1 : 0 : -1]
    return np.ascontiguousarray(full, dtype=np.float64)


def fold_full_pin_field_to_quarter(field_full: NDArray[np.float64]) -> NDArray[np.float64]:
    """Fold a full pin-centered field `(..., N, N)` (odd `N`) to quadrant `(..., n_q, n_q)`.

    `(0, 0)` in the output corresponds to the center `(c, c)` (`c = N // 2`) and `(n_q-1, n_q-1)`
    to the outer corner.
    """
    arr = np.asarray(field_full, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-1] != arr.shape[-2] or arr.shape[-1] % 2 != 1:
        raise ValueError(
            f"field_full must have square, odd trailing dimensions (N, N), got {arr.shape}."
        )
    c = int(arr.shape[-1]) // 2
    q1 = arr[..., c:, c:]
    q2 = arr[..., c:, c::-1]
    q3 = arr[..., c::-1, c:]
    q4 = arr[..., c::-1, c::-1]
    return np.ascontiguousarray(0.25 * (q1 + q2 + q3 + q4), dtype=np.float64)


def fold_full_subchannel_to_quarter(field_ch: NDArray[np.float64]) -> NDArray[np.float64]:
    """Fold a subchannel field `(..., 2*n_q, 2*n_q)` (e.g., 18x18) to quadrant `(..., n_q, n_q)`.

    `(0, 0)` in the output corresponds to the interior subchannel adjacent to the center and
    `(n_q-1, n_q-1)` to the outer corner.
    """
    arr = np.asarray(field_ch, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-1] != arr.shape[-2] or arr.shape[-1] % 2 != 0:
        raise ValueError(
            f"field_ch must have square, even trailing dimensions (2*n_q, 2*n_q), got {arr.shape}."
        )
    n_q = int(arr.shape[-1]) // 2
    q1 = arr[..., n_q:, n_q:]
    q2 = arr[..., n_q:, n_q - 1 :: -1]
    q3 = arr[..., n_q - 1 :: -1, n_q:]
    q4 = arr[..., n_q - 1 :: -1, n_q - 1 :: -1]
    return np.ascontiguousarray(0.25 * (q1 + q2 + q3 + q4), dtype=np.float64)


def detect_convergence_plateau(
    rms_s_hist: Sequence[float] | NDArray[np.float64],
    rms_tf_hist: Sequence[float] | NDArray[np.float64],
    rms_tc_hist: Sequence[float] | NDArray[np.float64],
    *,
    window: int = 3,
    max_rms_s: float = 0.015,
    max_rms_tf_k: float = 3.0,
    max_rms_tc_k: float = 0.05,
    max_rel_variation: float = 0.35,
) -> bool:
    """Detect plateau stabilization for high-statistics MC simulations (Test Case 2B).

    Prevents infinite loops when ``RMS(U) ~ 1e-4`` makes ``RMS(S) <= RMS(U)`` overly strict,
    requiring a consecutive window ``window >= 2`` with all fields below the caps and no
    divergent oscillatory growth.
    """
    w = int(window)
    if w < 2:
        raise ValueError(f"window must be >= 2, got {window}.")

    def _window_ok(seq: Sequence[float] | NDArray[np.float64], cap: float) -> bool:
        vals = [float(v) for v in seq]
        if len(vals) < w:
            return False
        tail = vals[-w:]
        if not all(math.isfinite(v) and v >= 0.0 for v in tail):
            return False
        if any(v > cap for v in tail):
            return False
        # Reject abrupt growth on the latest step (divergent oscillation)
        if tail[-2] > 0.0 and tail[-1] > 1.15 * tail[-2]:
            return False
        hi = max(tail)
        lo = min(tail)
        if hi <= 1.0e-12:
            return True
        monotone_decay = all(tail[i] <= tail[i - 1] * 1.05 for i in range(1, w))
        rel_spread = (hi - lo) / hi
        return monotone_decay or (rel_spread <= max_rel_variation)

    return bool(
        _window_ok(rms_s_hist, float(max_rms_s))
        and _window_ok(rms_tf_hist, float(max_rms_tf_k))
        and _window_ok(rms_tc_hist, float(max_rms_tc_k))
    )


def evaluate_hierarchical_convergence(
    *,
    p_curr_w: NDArray[np.float64],
    p_prev_w: NDArray[np.float64],
    p_std_w: NDArray[np.float64] | None,
    t_fuel_curr: NDArray[np.float64],
    t_fuel_prev: NDArray[np.float64],
    t_cool_curr: NDArray[np.float64],
    t_cool_prev: NDArray[np.float64],
    rho_curr: NDArray[np.float64],
    rho_prev: NDArray[np.float64],
    k_eff_curr: float,
    k_eff_prev: float,
    k_eff_std: float = 0.0,
    tol_keff_pcm: float = 5.0,
    tol_rms_s: float = 1.0e-3,
    tol_rms_t_fuel_k: float = 0.5,
    tol_rms_t_cool_k: float = 0.1,
    tol_rms_rho_kg_m3: float = 0.5,
    mc_sigma_multiplier: float = 2.0,
    use_mc_noise_floor: bool = True,
    active_mask: NDArray[np.bool_] | None = None,
    plateau_ok: bool = False,
) -> HierarchicalConvergenceReport:
    """Evaluate the 3-tier hierarchical convergence criteria (OpenMC/COBRA-EN, Section 12.8)."""
    pc_arr = np.asarray(p_curr_w, dtype=np.float64)
    pp_arr = np.asarray(p_prev_w, dtype=np.float64)
    if pc_arr.shape != pp_arr.shape:
        raise ValueError(f"Incompatible power shapes: {pc_arr.shape} vs {pp_arr.shape}.")

    tf_c_arr = np.asarray(t_fuel_curr, dtype=np.float64)
    tf_p_arr = np.asarray(t_fuel_prev, dtype=np.float64)
    tc_c_arr = np.asarray(t_cool_curr, dtype=np.float64)
    tc_p_arr = np.asarray(t_cool_prev, dtype=np.float64)
    rh_c_arr = np.asarray(rho_curr, dtype=np.float64)
    rh_p_arr = np.asarray(rho_prev, dtype=np.float64)

    mask_3d: NDArray[np.bool_] | None = None
    if active_mask is not None:
        am = np.asarray(active_mask, dtype=np.bool_)
        if am.ndim == 2 and pc_arr.ndim == 3 and am.shape == pc_arr.shape[1:]:
            mask_3d = np.broadcast_to(am[None, :, :], pc_arr.shape)
        elif am.shape == pc_arr.shape:
            mask_3d = am
        else:
            raise ValueError(
                f"active_mask incompatible with p_curr_w {pc_arr.shape}: got {am.shape}."
            )
        if not bool(np.any(mask_3d)):
            raise ValueError("active_mask has no active cells.")

    if mask_3d is not None:
        pc = pc_arr[mask_3d]
        pp = pp_arr[mask_3d]
        tf_c = tf_c_arr[mask_3d] if tf_c_arr.shape == pc_arr.shape else tf_c_arr.ravel()
        tf_p = tf_p_arr[mask_3d] if tf_p_arr.shape == pp_arr.shape else tf_p_arr.ravel()
    else:
        pc = pc_arr.ravel()
        pp = pp_arr.ravel()
        tf_c = tf_c_arr.ravel()
        tf_p = tf_p_arr.ravel()

    p_mean_c = max(float(np.mean(pc)), 1.0e-30)
    p_mean_p = max(float(np.mean(pp)), 1.0e-30)
    s_curr = pc / p_mean_c
    s_prev = pp / p_mean_p
    rms_s = float(np.sqrt(np.mean((s_curr - s_prev) ** 2)))

    rms_u: float | None = None
    if p_std_w is not None:
        ps_arr = np.asarray(p_std_w, dtype=np.float64)
        if ps_arr.shape != pc_arr.shape:
            raise ValueError(f"Incompatible p_std_w shape: {ps_arr.shape} vs {pc_arr.shape}.")
        ps = ps_arr[mask_3d] if mask_3d is not None else ps_arr.ravel()
        u_vec = ps / p_mean_c
        rms_u = float(np.sqrt(np.mean(u_vec ** 2)))

    tc_c = tc_c_arr.ravel()
    tc_p = tc_p_arr.ravel()
    rh_c = rh_c_arr.ravel()
    rh_p = rh_p_arr.ravel()

    rms_tf = float(np.sqrt(np.mean((tf_c - tf_p) ** 2)))
    rms_tc = float(np.sqrt(np.mean((tc_c - tc_p) ** 2)))
    rms_rho = float(np.sqrt(np.mean((rh_c - rh_p) ** 2)))
    d_keff_pcm = abs(float(k_eff_curr) - float(k_eff_prev)) * 1.0e5

    sig_k_pcm = max(float(k_eff_std), 0.0) * 1.0e5
    k_tol_eff = (
        max(float(tol_keff_pcm), float(mc_sigma_multiplier) * sig_k_pcm)
        if (use_mc_noise_floor and sig_k_pcm > 0.0)
        else float(tol_keff_pcm)
    )
    tier1_ok = bool(d_keff_pcm <= k_tol_eff)
    tier2_ok = bool(
        rms_tf <= float(tol_rms_t_fuel_k)
        and rms_tc <= float(tol_rms_t_cool_k)
        and rms_rho <= float(tol_rms_rho_kg_m3)
    )
    tier3_ok = bool(rms_u is not None and rms_s <= rms_u)
    plateau_flag = bool(plateau_ok)
    converged = bool(
        tier1_ok
        and (
            (tier2_ok and ((rms_s <= float(tol_rms_s)) or (use_mc_noise_floor and tier3_ok)))
            or plateau_flag
        )
    )

    return HierarchicalConvergenceReport(
        delta_keff_pcm=d_keff_pcm,
        rms_s=rms_s,
        rms_u=rms_u,
        rms_t_fuel_k=rms_tf,
        rms_t_cool_k=rms_tc,
        rms_rho_kg_m3=rms_rho,
        tier1_ok=tier1_ok,
        tier2_ok=tier2_ok,
        tier3_noise_floor_ok=tier3_ok,
        converged=converged,
        plateau_ok=plateau_flag,
    )


def build_constant_property_fluid_table(
    rho: float,
    cp: float,
    k: float,
    mu: float,
    *,
    t_ref: float = 540.0,
    h_ref: float = 1.1671e6,
    p_min: float = 12.0e6,
    p_max: float = 17.5e6,
    n_p: int = 24,
    h_min: float = 0.80e6,
    h_max: float = 2.70e6,
    n_h: int = 191,
) -> FluidTable2D:
    """Build a `FluidTable2D` with strictly constant liquid properties (SI).

    Useful for reproducing constant-property benchmarks directly (e.g., Table 8
    of Test Case 2A: ``rho=759.85, cp=4899.0, k=0.5826, mu=9.177e-5``).
    """
    if rho <= 0.0 or cp <= 0.0 or k <= 0.0 or mu <= 0.0:
        raise ValueError("rho, cp, k, and mu must be strictly positive.")
    if p_max <= p_min or h_max <= h_min:
        raise ValueError("Invalid pressure and enthalpy bounds.")

    base = build_analytic_pwr_table(
        p_min=p_min,
        p_max=p_max,
        n_p=n_p,
        h_min=h_min,
        h_max=h_max,
        n_h=n_h,
        constant_properties=True,
    )
    p_grid = np.linspace(p_min, p_max, n_p, dtype=np.float64)
    h_grid = np.linspace(h_min, h_max, n_h, dtype=np.float64)
    _, h_mesh = np.meshgrid(p_grid, h_grid, indexing="ij")

    temp = float(t_ref) + (h_mesh - float(h_ref)) / float(cp)
    return FluidTable2D(
        p_min=p_min,
        p_max=p_max,
        dp=float(p_grid[1] - p_grid[0]),
        h_min=h_min,
        h_max=h_max,
        dh=float(h_grid[1] - h_grid[0]),
        rho=np.full_like(h_mesh, float(rho)),
        temp=np.ascontiguousarray(temp, dtype=np.float64),
        mu=np.full_like(h_mesh, float(mu)),
        k=np.full_like(h_mesh, float(k)),
        cp=np.full_like(h_mesh, float(cp)),
        t_sat=base.t_sat.copy(),
        h_f=base.h_f.copy(),
        h_g=base.h_g.copy(),
        rho_f=base.rho_f.copy(),
        rho_g=base.rho_g.copy(),
        mu_f=base.mu_f.copy(),
        mu_g=base.mu_g.copy(),
        sigma=base.sigma.copy(),
    )


# =============================================================================
# 2-GROUP NEUTRON FLUX IN UO2 FUEL PELLETS (Section 12.8.6)
# =============================================================================

DEFAULT_ENERGY_CUTOFF_EV = 0.625


@dataclass(frozen=True)
class FuelFlux2GResult:
    """Mean 2-group neutron flux in UO2 fuel pellets in SI units (`n/(m^2*s)`)."""

    flux_thermal_n_m2_s: NDArray[np.float64]       # (n_z, N, N)
    flux_fast_n_m2_s: NDArray[np.float64]          # (n_z, N, N)
    flux_total_n_m2_s: NDArray[np.float64]         # (n_z, N, N)
    fast_to_thermal_ratio: NDArray[np.float64]     # (n_z, N, N)
    flux_thermal_std_n_m2_s: NDArray[np.float64] | None
    flux_fast_std_n_m2_s: NDArray[np.float64] | None
    source_rate_n_s: float
    energy_cutoff_ev: float = DEFAULT_ENERGY_CUTOFF_EV


def normalize_fuel_pellet_flux_2g(
    flux_th_raw_cm_src: NDArray[np.float64],
    flux_fast_raw_cm_src: NDArray[np.float64],
    pin_power_raw_ev_src: NDArray[np.float64],
    *,
    total_power_w: float,
    r_fuel_m: float,
    dz_m: NDArray[np.float64],
    quarter_symmetry: bool = False,
    flux_th_std_cm_src: NDArray[np.float64] | None = None,
    flux_fast_std_cm_src: NDArray[np.float64] | None = None,
    guide_tube_mask_full: NDArray[np.bool_] | None = None,
    energy_cutoff_ev: float = DEFAULT_ENERGY_CUTOFF_EV,
) -> FuelFlux2GResult:
    """Convert 2-group UO2 pellet flux tally (`cm/src`) to SI units (`n/(m^2*s)`).

    Enforces:
      - `S_model = P_model / (H_model * e)` [s^-1], invariant between 1/4 and full symmetry;
      - exact pellet volume `V_fuel = w_sym * pi * r_fuel^2 * dz` [m^3];
      - intensive `1/4 -> full` unfolding with `half_pin_boundary=False`;
      - strictly zero flux in guide/instrumentation tubes.
    """
    th_raw = np.maximum(np.asarray(flux_th_raw_cm_src, dtype=np.float64), 0.0)
    fa_raw = np.maximum(np.asarray(flux_fast_raw_cm_src, dtype=np.float64), 0.0)
    p_raw = np.maximum(np.asarray(pin_power_raw_ev_src, dtype=np.float64), 0.0)
    dz = np.asarray(dz_m, dtype=np.float64).ravel()

    if th_raw.ndim != 3 or th_raw.shape != fa_raw.shape or th_raw.shape != p_raw.shape:
        raise ValueError(
            f"Incompatible flux/power shapes: th={th_raw.shape}, fast={fa_raw.shape}, p={p_raw.shape}."
        )
    n_z, n_y, n_x = th_raw.shape
    if n_y != n_x or dz.size != n_z:
        raise ValueError(
            f"Invalid dimensions: flux={th_raw.shape}, dz={dz.shape}."
        )
    if r_fuel_m <= 0.0 or total_power_w <= 0.0:
        raise ValueError("r_fuel_m and total_power_w must be strictly positive.")

    sym_factor = 4.0 if quarter_symmetry else 1.0
    p_model_w = float(total_power_w) / sym_factor
    h_model_ev = float(np.sum(p_raw))
    if h_model_ev <= 0.0:
        raise ValueError("Total raw heating (eV/src) must be positive to normalize flux.")
    source_rate = p_model_w / (h_model_ev * EV_TO_JOULE)

    # Symmetry volume weights for half/quarter pellets on reflective 1/4 axes
    w_sym = np.ones((n_y, n_x), dtype=np.float64)
    if quarter_symmetry:
        w_sym[0, :] *= 0.5
        w_sym[:, 0] *= 0.5

    area_pellet_m2 = math.pi * float(r_fuel_m) * float(r_fuel_m)
    vol_fuel_m3 = w_sym[None, :, :] * (area_pellet_m2 * dz[:, None, None])
    conv_factor = (source_rate * 1.0e-2) / np.maximum(vol_fuel_m3, 1.0e-30)

    th_si = th_raw * conv_factor
    fa_si = fa_raw * conv_factor
    th_std_si = (
        np.maximum(np.asarray(flux_th_std_cm_src, dtype=np.float64), 0.0) * conv_factor
        if flux_th_std_cm_src is not None
        else None
    )
    fa_std_si = (
        np.maximum(np.asarray(flux_fast_std_cm_src, dtype=np.float64), 0.0) * conv_factor
        if flux_fast_std_cm_src is not None
        else None
    )

    if quarter_symmetry:
        th_full = unfold_quarter_pin_power_to_full(th_si, half_pin_boundary=False)
        fa_full = unfold_quarter_pin_power_to_full(fa_si, half_pin_boundary=False)
        th_std_full = (
            unfold_quarter_pin_power_to_full(th_std_si, half_pin_boundary=False)
            if th_std_si is not None
            else None
        )
        fa_std_full = (
            unfold_quarter_pin_power_to_full(fa_std_si, half_pin_boundary=False)
            if fa_std_si is not None
            else None
        )
    else:
        th_full = np.ascontiguousarray(th_si, dtype=np.float64)
        fa_full = np.ascontiguousarray(fa_si, dtype=np.float64)
        th_std_full = np.ascontiguousarray(th_std_si, dtype=np.float64) if th_std_si is not None else None
        fa_std_full = np.ascontiguousarray(fa_std_si, dtype=np.float64) if fa_std_si is not None else None

    if guide_tube_mask_full is not None:
        gt = np.asarray(guide_tube_mask_full, dtype=np.bool_)
        if gt.shape != th_full.shape[1:]:
            raise ValueError(
                f"guide_tube_mask_full shape {gt.shape} incompatible with {th_full.shape[1:]}."
            )
        th_full[:, gt] = 0.0
        fa_full[:, gt] = 0.0
        if th_std_full is not None:
            th_std_full[:, gt] = 0.0
        if fa_std_full is not None:
            fa_std_full[:, gt] = 0.0

    tot_full = th_full + fa_full
    ratio_full = np.where(th_full > 1.0e-30, fa_full / np.maximum(th_full, 1.0e-30), 0.0)
    return FuelFlux2GResult(
        flux_thermal_n_m2_s=np.ascontiguousarray(th_full, dtype=np.float64),
        flux_fast_n_m2_s=np.ascontiguousarray(fa_full, dtype=np.float64),
        flux_total_n_m2_s=np.ascontiguousarray(tot_full, dtype=np.float64),
        fast_to_thermal_ratio=np.ascontiguousarray(ratio_full, dtype=np.float64),
        flux_thermal_std_n_m2_s=th_std_full,
        flux_fast_std_n_m2_s=fa_std_full,
        source_rate_n_s=float(source_rate),
        energy_cutoff_ev=float(energy_cutoff_ev),
    )


def synthesize_surrogate_fuel_flux_2g(
    pin_power_w: NDArray[np.float64],
    rho_cool_kg_m3: NDArray[np.float64],
    r_fuel_m: float,
    dz_m: NDArray[np.float64],
    *,
    guide_tube_mask: NDArray[np.bool_] | None = None,
    enrichment_wt_pct: NDArray[np.float64] | None = None,
    mc_noise_rel: float = 0.0,
    seed: int = 42,
    energy_cutoff_ev: float = DEFAULT_ENERGY_CUTOFF_EV,
) -> FuelFlux2GResult:
    """Synthesize physically plausible 2-group UO2 pellet flux for `surrogate` mode [SI].

    Typical PWR scale:
      - `flux_thermal` ~ 2-6e13 n/(cm^2*s) = 2-6e17 n/(m^2*s)
      - `flux_fast / flux_thermal` ~ 4-6, hardening as moderator density drops
      - strictly `0.0` in guide/instrumentation tubes.
    """
    p_w = np.maximum(np.asarray(pin_power_w, dtype=np.float64), 0.0)
    rho = np.maximum(np.asarray(rho_cool_kg_m3, dtype=np.float64), 100.0)
    dz = np.asarray(dz_m, dtype=np.float64).ravel()
    if p_w.ndim != 3 or rho.shape != p_w.shape or dz.size != p_w.shape[0]:
        raise ValueError(
            f"Incompatible shapes in synthesize_surrogate_fuel_flux_2g: p={p_w.shape}, rho={rho.shape}, dz={dz.shape}."
        )
    if r_fuel_m <= 0.0:
        raise ValueError("r_fuel_m must be positive.")

    area_pellet_m2 = math.pi * float(r_fuel_m) * float(r_fuel_m)
    vol_m3 = area_pellet_m2 * dz[:, None, None]
    q_vol_w_m3 = p_w / np.maximum(vol_m3, 1.0e-30)

    # Energy per fission ~200 MeV and effective macroscopic cross section Sigma_f [1/m]
    kappa_j = 200.0e6 * EV_TO_JOULE
    if enrichment_wt_pct is not None:
        enr = np.maximum(np.asarray(enrichment_wt_pct, dtype=np.float64), 0.5)
        if enr.ndim == 2:
            enr = enr[None, :, :]
        sigma_f_m_inv = 1.65 * (enr / 3.1)
    else:
        sigma_f_m_inv = np.full_like(p_w, 1.65)

    flux_th = q_vol_w_m3 / np.maximum(kappa_j * sigma_f_m_inv, 1.0e-30)
    rho_ref = 720.0
    # Spectral hardening (fast/thermal) with decreasing moderator density
    ratio = 4.6 * np.power(np.clip(rho_ref / rho, 0.65, 2.2), 0.8)
    flux_fast = flux_th * ratio

    if guide_tube_mask is not None:
        gt = np.asarray(guide_tube_mask, dtype=np.bool_)
        flux_th[:, gt] = 0.0
        flux_fast[:, gt] = 0.0
        ratio[:, gt] = 0.0

    noise = max(float(mc_noise_rel), 0.0)
    if noise > 0.0:
        rng = np.random.default_rng(int(seed))
        th_std = flux_th * noise
        fa_std = flux_fast * noise
        active = flux_th > 0.0
        flux_th = np.where(active, np.maximum(flux_th + rng.normal(0.0, th_std), 0.0), 0.0)
        flux_fast = np.where(active, np.maximum(flux_fast + rng.normal(0.0, fa_std), 0.0), 0.0)
        ratio = np.where(flux_th > 1.0e-30, flux_fast / np.maximum(flux_th, 1.0e-30), 0.0)
    else:
        th_std = np.zeros_like(flux_th)
        fa_std = np.zeros_like(flux_fast)

    p_tot = float(np.sum(p_w))
    src_est = p_tot / (200.0e6 * EV_TO_JOULE) if p_tot > 0.0 else 0.0
    return FuelFlux2GResult(
        flux_thermal_n_m2_s=np.ascontiguousarray(flux_th, dtype=np.float64),
        flux_fast_n_m2_s=np.ascontiguousarray(flux_fast, dtype=np.float64),
        flux_total_n_m2_s=np.ascontiguousarray(flux_th + flux_fast, dtype=np.float64),
        fast_to_thermal_ratio=np.ascontiguousarray(ratio, dtype=np.float64),
        flux_thermal_std_n_m2_s=np.ascontiguousarray(th_std, dtype=np.float64),
        flux_fast_std_n_m2_s=np.ascontiguousarray(fa_std, dtype=np.float64),
        source_rate_n_s=float(src_est),
        energy_cutoff_ev=float(energy_cutoff_ev),
    )
