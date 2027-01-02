"""Unified core-mode single-file OpenMC ↔ PySubchannel runner (Ring 3).

Supports:
  - Prepare-only (`run_immediately=False`) -> writes core scripts/XMLs in `<NAME>_RES/openmc/`.
  - Isothermal pre-check (`run_mode="isothermal"`).
  - Steady-state multi-scale core coupling (`lumped_1ch`, `lumped_4ch`, `zooming`,
    `pin_by_pin`, heterogeneous `assembly_types`, `full` & `quarter` symmetry).
  - Burnup/depletion coupling (`th_coupling: per_step | boc_fixed`) with burnup-degraded
    UO2 conductivity `k(T, B)` and optional `boron_ppm_schedule`.
  - Backends: `auto | docker | native | lib | surrogate` (strictly lazy optional imports).
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from pysubchannel.backends.parallel import MPIParallelConfig
from pysubchannel.core.database import BURNUP_J_PER_MWD_KG
from pysubchannel.coupling.base import CouplingDependencyError
from pysubchannel.coupling.common.mesh_mapper import MeshMapper
from pysubchannel.coupling.common.relaxation import FieldRelaxer, RelaxationConfig
from pysubchannel.coupling.openmc.adapter import (
    EV_TO_JOULE,
    detect_convergence_plateau,
    evaluate_hierarchical_convergence,
    patch_openmc_materials_xml,
)
from pysubchannel.coupling.openmc.core_builder import OpenMCCoreModelSpec
from pysubchannel.io.input_file import SimulationInput
from pysubchannel.io.result_store import sanitize_case_stem, save_result_bundle
from pysubchannel.io.runner import BuiltSimulation, export_standard_outputs
from pysubchannel.performance.metrics import evaluate_performance
from pysubchannel.session import SubchannelSession


@dataclass(frozen=True)
class CoreTransportStepResult:
    """Normalized 3D core transport output in ``(n_axial, n_zones)`` order."""

    zone_power_raw: NDArray[np.float64]
    zone_power_std: NDArray[np.float64] | None
    z_edges_m: NDArray[np.float64]
    k_eff: float
    k_eff_std: float
    score_used: str = "heating-local"
    flux_th_raw: NDArray[np.float64] | None = None
    flux_th_std: NDArray[np.float64] | None = None
    flux_fast_raw: NDArray[np.float64] | None = None
    flux_fast_std: NDArray[np.float64] | None = None


@dataclass(frozen=True)
class CoreZoneFeedback:
    """Thermal-hydraulic and Doppler feedback mapped to OpenMC core zones ``(n_z, n_zones)``."""

    t_fuel_eff_k: NDArray[np.float64]
    t_cool_k: NDArray[np.float64]
    rho_cool_kg_m3: NDArray[np.float64]
    t_cool_inlet_k: float
    rho_cool_inlet_kg_m3: float
    t_cool_outlet_k: float
    rho_cool_outlet_kg_m3: float
    t_radial_refl_k: float
    rho_radial_refl_kg_m3: float


class CoreOpenMCDriver(Protocol):
    """Protocol for core-mode OpenMC transport & depletion drivers."""

    def initialize(self) -> None: ...

    def update_materials(
        self,
        t_fuel_eff_k: NDArray[np.float64],
        t_cool_k: NDArray[np.float64],
        rho_cool_kg_m3: NDArray[np.float64],
        *,
        t_cool_inlet_k: float,
        rho_cool_inlet_kg_m3: float,
        t_cool_outlet_k: float,
        rho_cool_outlet_kg_m3: float,
        t_radial_refl_k: float,
        rho_radial_refl_kg_m3: float,
        boron_ppm: float | None = None,
    ) -> None: ...

    def run_transport(self, iteration: int) -> CoreTransportStepResult: ...

    def run_depletion_step(
        self,
        step_index: int | None,
        *,
        zone_power_w: NDArray[np.float64],
        dt_mwd_kghm: float,
        boron_ppm: float | None = None,
    ) -> dict[str, Any]: ...

    def finalize(self) -> None: ...


def _patch_core_materials_xml(
    mat_xml: Path,
    mat_map: dict[str, Any],
    *,
    t_fuel_eff_k: NDArray[np.float64],
    t_cool_k: NDArray[np.float64],
    rho_cool_kg_m3: NDArray[np.float64],
    t_cool_inlet_k: float,
    rho_cool_inlet_kg_m3: float,
    t_cool_outlet_k: float,
    rho_cool_outlet_kg_m3: float,
    t_radial_refl_k: float,
    rho_radial_refl_kg_m3: float,
    t_bounds_k: tuple[float, float] = (300.0, 2500.0),
    boron_ppm: float | None = None,
    b10_atom_fraction: float = 0.199,
) -> Path:
    from pysubchannel.coupling.openmc.runner import _update_boron_in_materials_xml

    t_lo, t_hi = float(t_bounds_k[0]), float(t_bounds_k[1])
    fuel_ids = mat_map["fuel_ids"]
    cool_ids = mat_map["cool_ids"]
    n_z = len(fuel_ids)
    n_zones = len(fuel_ids[0]) if n_z > 0 else 0
    tf = np.clip(np.asarray(t_fuel_eff_k, dtype=np.float64), t_lo, t_hi)
    tc = np.clip(np.asarray(t_cool_k, dtype=np.float64), t_lo, t_hi)
    rc_gcc = np.maximum(np.asarray(rho_cool_kg_m3, dtype=np.float64) * 1.0e-3, 1.0e-4)

    rho_map: dict[int, float] = {}
    temp_map: dict[int, float] = {}
    cool_id_set: set[int] = set()
    for k in range(n_z):
        for z in range(n_zones):
            fid = int(fuel_ids[k][z])
            cid = int(cool_ids[k][z])
            if fid > 0:
                temp_map[fid] = float(tf[k, z])
            if cid > 0:
                temp_map[cid] = float(tc[k, z])
                rho_map[cid] = float(rc_gcc[k, z])
                cool_id_set.add(cid)

    bot_id = int(mat_map["bottom_reflector_id"])
    top_id = int(mat_map["top_reflector_id"])
    rad_id = int(mat_map["radial_reflector_id"])
    cool_id_set.update((bot_id, top_id, rad_id))
    temp_map[bot_id] = float(np.clip(t_cool_inlet_k, t_lo, t_hi))
    rho_map[bot_id] = float(max(rho_cool_inlet_kg_m3 * 1.0e-3, 1.0e-4))
    temp_map[top_id] = float(np.clip(t_cool_outlet_k, t_lo, t_hi))
    rho_map[top_id] = float(max(rho_cool_outlet_kg_m3 * 1.0e-3, 1.0e-4))
    temp_map[rad_id] = float(np.clip(t_radial_refl_k, t_lo, t_hi))
    rho_map[rad_id] = float(max(rho_radial_refl_kg_m3 * 1.0e-3, 1.0e-4))

    out = patch_openmc_materials_xml(mat_xml, rho_map, temp_map)
    if boron_ppm is not None:
        _update_boron_in_materials_xml(
            out,
            cool_id_set,
            boron_ppm=float(boron_ppm),
            b10_atom_fraction=float(b10_atom_fraction),
        )
    return out


def _load_core_extracted_step(openmc_dir: Path) -> CoreTransportStepResult:
    meta = json.loads((openmc_dir / "extracted_meta.json").read_text(encoding="utf-8"))
    with np.load(openmc_dir / "extracted_tallies.npz", allow_pickle=False) as data:
        z_mean = np.ascontiguousarray(np.asarray(data["zone_mean"], dtype=np.float64))
        z_std = np.ascontiguousarray(np.asarray(data["zone_std"], dtype=np.float64))
        z_edges_m = np.ascontiguousarray(np.asarray(data["z_edges_m"], dtype=np.float64))
        f_th = np.ascontiguousarray(data["flux_th_raw"], dtype=np.float64) if "flux_th_raw" in data else None
        f_th_s = np.ascontiguousarray(data["flux_th_std"], dtype=np.float64) if "flux_th_std" in data else None
        f_fa = np.ascontiguousarray(data["flux_fast_raw"], dtype=np.float64) if "flux_fast_raw" in data else None
        f_fa_s = np.ascontiguousarray(data["flux_fast_std"], dtype=np.float64) if "flux_fast_std" in data else None
    return CoreTransportStepResult(
        zone_power_raw=z_mean,
        zone_power_std=z_std,
        z_edges_m=z_edges_m,
        k_eff=float(meta["k_eff"]),
        k_eff_std=float(meta["k_eff_std"]),
        score_used=str(meta.get("score_used", "heating-local")),
        flux_th_raw=f_th,
        flux_th_std=f_th_s,
        flux_fast_raw=f_fa,
        flux_fast_std=f_fa_s,
    )


class _SubprocessCoreDriverBase:
    """Shared XML patching / cleanup helper for Native and Docker core drivers."""

    def __init__(
        self,
        openmc_dir: Path,
        spec: OpenMCCoreModelSpec,
        *,
        threads: int | None = None,
        mpi_config: MPIParallelConfig | None = None,
        keep_statepoints: bool = False,
        runner_fn: Callable[[list[str], Path], int] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        self.openmc_dir = openmc_dir.resolve()
        self.spec = spec
        self.threads = threads if threads is not None else spec.threads
        self.mpi_config = mpi_config
        self.keep_statepoints = keep_statepoints
        self._runner_fn = runner_fn
        self._cancel_event = cancel_event
        self._mat_map: dict[str, Any] = {}

    def initialize(self) -> None:
        mm_path = self.openmc_dir / "material_map.json"
        if not mm_path.is_file():
            raise FileNotFoundError(f"Missing material_map.json in '{self.openmc_dir}'.")
        self._mat_map = dict(json.loads(mm_path.read_text(encoding="utf-8")))

    def update_materials(
        self,
        t_fuel_eff_k: NDArray[np.float64],
        t_cool_k: NDArray[np.float64],
        rho_cool_kg_m3: NDArray[np.float64],
        *,
        t_cool_inlet_k: float,
        rho_cool_inlet_kg_m3: float,
        t_cool_outlet_k: float,
        rho_cool_outlet_kg_m3: float,
        t_radial_refl_k: float,
        rho_radial_refl_kg_m3: float,
        boron_ppm: float | None = None,
    ) -> None:
        _patch_core_materials_xml(
            self.openmc_dir / "materials.xml",
            self._mat_map,
            t_fuel_eff_k=t_fuel_eff_k,
            t_cool_k=t_cool_k,
            rho_cool_kg_m3=rho_cool_kg_m3,
            t_cool_inlet_k=t_cool_inlet_k,
            rho_cool_inlet_kg_m3=rho_cool_inlet_kg_m3,
            t_cool_outlet_k=t_cool_outlet_k,
            rho_cool_outlet_kg_m3=rho_cool_outlet_kg_m3,
            t_radial_refl_k=t_radial_refl_k,
            rho_radial_refl_kg_m3=rho_radial_refl_kg_m3,
            t_bounds_k=self.spec.temperature_range_k,
            boron_ppm=boron_ppm,
            b10_atom_fraction=self.spec.b10_atom_fraction,
        )

    def _cleanup(self, iteration: int) -> None:
        for sp in sorted(self.openmc_dir.glob("statepoint.*.h5")):
            if self.keep_statepoints:
                dst = self.openmc_dir / f"statepoint_iter_{max(iteration - 1, 0):02d}.h5"
                if not dst.exists():
                    shutil.copy2(sp, dst)
            sp.unlink(missing_ok=True)
        for p in ("summary.h5", "extracted_tallies.npz", "extracted_meta.json"):
            (self.openmc_dir / p).unlink(missing_ok=True)

    def _exec(self, cmd: list[str], env: dict[str, str] | None = None) -> int:
        if self._runner_fn is not None:
            return int(self._runner_fn(cmd, self.openmc_dir))
        proc = subprocess.Popen(cmd, cwd=self.openmc_dir, env=env)
        while proc.poll() is None:
            if self._cancel_event is not None and self._cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise InterruptedError("OpenMC core execution cancelled by user.")
            time.sleep(0.1)
        return int(proc.returncode)

    def finalize(self) -> None:
        return None


class NativeOpenMCCoreDriver(_SubprocessCoreDriverBase):
    """Runs locally installed `openmc` executable + core `extract_statepoint.py`."""

    def run_transport(self, iteration: int) -> CoreTransportStepResult:
        from pysubchannel.coupling.openmc.runner import build_openmc_native_command

        self._cleanup(iteration)
        env = dict(os.environ)
        if self.spec.cross_sections:
            env["OPENMC_CROSS_SECTIONS"] = self.spec.cross_sections
        cmd, run_env = build_openmc_native_command(
            threads=self.threads,
            mpi_config=self.mpi_config,
            env=env,
        )
        rc = self._exec(cmd, env=run_env)
        if rc != 0:
            raise RuntimeError(f"Native OpenMC core run failed with exit code {rc}.")
        rc2 = self._exec([sys.executable, "extract_statepoint.py"], env=env)
        if rc2 != 0:
            raise RuntimeError(f"Core extract_statepoint.py failed with exit code {rc2}.")
        return _load_core_extracted_step(self.openmc_dir)

    def run_depletion_step(
        self,
        step_index: int | None,
        *,
        zone_power_w: NDArray[np.float64],
        dt_mwd_kghm: float,
        boron_ppm: float | None = None,
    ) -> dict[str, Any]:
        del zone_power_w, dt_mwd_kghm, boron_ppm
        env = dict(os.environ)
        if self.spec.cross_sections:
            env["OPENMC_CROSS_SECTIONS"] = self.spec.cross_sections
        cmd = [sys.executable, "step_depletion.py"]
        if step_index is None:
            cmd.append("--all-steps")
        else:
            cmd.extend(["--step-index", str(int(step_index))])
        if self.spec.chain_file:
            cmd.extend(["--chain-file", self.spec.chain_file])
        rc = self._exec(cmd, env=env)
        if rc != 0:
            raise RuntimeError(f"Native core step_depletion.py failed with exit code {rc}.")
        return dict(json.loads((self.openmc_dir / "burnup_step.json").read_text(encoding="utf-8")))


class DockerOpenMCCoreDriver(_SubprocessCoreDriverBase):
    """Runs core OpenMC inside a Docker container (zero host `openmc`/`h5py` required)."""

    def __init__(
        self,
        openmc_dir: Path,
        spec: OpenMCCoreModelSpec,
        *,
        docker_image: str = "openmc/openmc:latest",
        threads: int | None = None,
        mpi_config: MPIParallelConfig | None = None,
        keep_statepoints: bool = False,
        runner_fn: Callable[[list[str], Path], int] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        super().__init__(
            openmc_dir,
            spec,
            threads=threads,
            mpi_config=mpi_config,
            keep_statepoints=keep_statepoints,
            runner_fn=runner_fn,
            cancel_event=cancel_event,
        )
        self.docker_image = docker_image

    def _base_docker_cmd(self) -> list[str]:
        cmd = ["docker", "run", "--rm", "-v", f"{self.openmc_dir}:/work", "-w", "/work"]
        if self.spec.cross_sections:
            xs_p = Path(self.spec.cross_sections)
            if xs_p.parent.exists():
                cmd.extend(["-v", f"{xs_p.parent.resolve()}:/nuclear_data:ro"])
                cmd.extend(["-e", f"OPENMC_CROSS_SECTIONS=/nuclear_data/{xs_p.name}"])
        if self.spec.chain_file:
            ch_p = Path(self.spec.chain_file)
            if ch_p.parent.exists():
                cmd.extend(["-v", f"{ch_p.parent.resolve()}:/chain_data:ro"])
        return cmd

    def run_transport(self, iteration: int) -> CoreTransportStepResult:
        from pysubchannel.coupling.openmc.runner import build_openmc_docker_command

        self._cleanup(iteration)
        omc_cmd = build_openmc_docker_command(
            self._base_docker_cmd(),
            self.docker_image,
            threads=self.threads,
            mpi_config=self.mpi_config,
        )
        rc = self._exec(omc_cmd)
        if rc != 0:
            raise RuntimeError(f"Docker OpenMC core run failed with exit code {rc}.")
        ext_cmd = [*self._base_docker_cmd(), self.docker_image, "python3", "extract_statepoint.py"]
        rc2 = self._exec(ext_cmd)
        if rc2 != 0:
            raise RuntimeError(f"Docker core extract_statepoint.py failed with exit code {rc2}.")
        return _load_core_extracted_step(self.openmc_dir)

    def run_depletion_step(
        self,
        step_index: int | None,
        *,
        zone_power_w: NDArray[np.float64],
        dt_mwd_kghm: float,
        boron_ppm: float | None = None,
    ) -> dict[str, Any]:
        del zone_power_w, dt_mwd_kghm, boron_ppm
        cmd = [*self._base_docker_cmd(), self.docker_image, "python3", "step_depletion.py"]
        if step_index is None:
            cmd.append("--all-steps")
        else:
            cmd.extend(["--step-index", str(int(step_index))])
        if self.spec.chain_file:
            cmd.extend(["--chain-file", f"/chain_data/{Path(self.spec.chain_file).name}"])
        rc = self._exec(cmd)
        if rc != 0:
            raise RuntimeError(f"Docker core step_depletion.py failed with exit code {rc}.")
        return dict(json.loads((self.openmc_dir / "burnup_step.json").read_text(encoding="utf-8")))


class OpenMCLibCoreDriver:
    """In-memory `openmc.lib` core driver (strictly lazy import)."""

    def __init__(self, openmc_dir: Path, spec: OpenMCCoreModelSpec) -> None:
        self.openmc_dir = openmc_dir.resolve()
        self.spec = spec
        self._lib: Any = None
        self._mat_map: dict[str, Any] = {}

    def _require_lib(self) -> Any:
        if self._lib is None:
            try:
                import openmc.lib as openmc_lib
            except ImportError as exc:
                raise CouplingDependencyError(
                    "OpenMC (`openmc.lib`) is not installed. Use `backend: docker`, "
                    "`native`, or `surrogate`, or install OpenMC."
                ) from exc
            self._lib = openmc_lib
        return self._lib

    def initialize(self) -> None:
        lib = self._require_lib()
        self._mat_map = dict(json.loads((self.openmc_dir / "material_map.json").read_text(encoding="utf-8")))
        lib.init(args=[str(self.openmc_dir)])

    def update_materials(
        self,
        t_fuel_eff_k: NDArray[np.float64],
        t_cool_k: NDArray[np.float64],
        rho_cool_kg_m3: NDArray[np.float64],
        *,
        t_cool_inlet_k: float,
        rho_cool_inlet_kg_m3: float,
        t_cool_outlet_k: float,
        rho_cool_outlet_kg_m3: float,
        t_radial_refl_k: float,
        rho_radial_refl_kg_m3: float,
        boron_ppm: float | None = None,
    ) -> None:
        del t_fuel_eff_k, t_cool_k, t_cool_inlet_k, rho_cool_inlet_kg_m3, t_cool_outlet_k, rho_cool_outlet_kg_m3, t_radial_refl_k, rho_radial_refl_kg_m3, boron_ppm
        lib = self._require_lib()
        cool_ids = self._mat_map["cool_ids"]
        rc_gcc = np.maximum(np.asarray(rho_cool_kg_m3, dtype=np.float64) * 1.0e-3, 1.0e-4)
        for k, row in enumerate(cool_ids):
            for z, cid in enumerate(row):
                if int(cid) > 0:
                    lib.materials[int(cid)].set_density("g/cm3", float(rc_gcc[k, z]))

    def run_transport(self, iteration: int) -> CoreTransportStepResult:
        del iteration
        lib = self._require_lib()
        lib.run()
        k_val, k_std = lib.keff()
        tid = int(self._mat_map["zone_power_tally_id"])
        t = lib.tallies[tid]
        n_z = int(self._mat_map["n_axial"])
        n_zones = int(self._mat_map["n_zones"])
        mean = np.ascontiguousarray(np.asarray(t.mean, dtype=np.float64).ravel()[: n_z * n_zones].reshape((n_z, n_zones)))
        std = np.ascontiguousarray(np.asarray(t.std_dev, dtype=np.float64).ravel()[: n_z * n_zones].reshape((n_z, n_zones)))
        return CoreTransportStepResult(
            zone_power_raw=mean,
            zone_power_std=std,
            z_edges_m=np.asarray(self._mat_map["z_edges_active_m"], dtype=np.float64),
            k_eff=float(k_val),
            k_eff_std=float(k_std),
            score_used=self.spec.power_score,
        )

    def run_depletion_step(
        self,
        step_index: int | None,
        *,
        zone_power_w: NDArray[np.float64],
        dt_mwd_kghm: float,
        boron_ppm: float | None = None,
    ) -> dict[str, Any]:
        del step_index, zone_power_w, dt_mwd_kghm, boron_ppm
        raise NotImplementedError("In-memory openmc.lib core depletion is not yet supported; use native or docker.")

    def finalize(self) -> None:
        if self._lib is not None:
            self._lib.finalize()
            self._lib = None


class SurrogateCoreDriver:
    """Physics-inspired 3D multi-scale core surrogate matching any ``OpenMCCoreModelSpec``."""

    def __init__(
        self,
        spec: OpenMCCoreModelSpec,
        *,
        mc_noise_rel: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.spec = spec
        self.mc_noise_rel = max(0.0, float(mc_noise_rel))
        self._rng = np.random.default_rng(int(seed if spec.seed is None else spec.seed))
        self._z_edges = np.asarray(spec.z_edges_active_m, dtype=np.float64)
        self._dz = np.diff(self._z_edges)
        self._u_z = (0.5 * (self._z_edges[:-1] + self._z_edges[1:]) - self._z_edges[0]) / max(
            float(self._z_edges[-1] - self._z_edges[0]), 1.0e-12
        )
        n_ay, n_ax = spec.core_grid_shape
        cy, cx = 0.5 * (n_ay - 1), 0.5 * (n_ax - 1)
        r_max = max(math.hypot(0.5 * n_ay, 0.5 * n_ax), 1.0)
        slot_by_idx = {s.slot_index: s for s in spec.slots}

        self._zone_enr = np.array([z.enrichment_wt for z in spec.zones], dtype=np.float64)
        self._zone_vol_m3 = np.asarray(spec.zone_volumes_cm3, dtype=np.float64) * 1.0e-6
        self._zone_feq = np.array([z.n_fuel_equiv for z in spec.zones], dtype=np.float64)
        self._zone_rad_fac = np.ones(spec.n_zones, dtype=np.float64)
        self._zone_rcca_ins = np.zeros(spec.n_zones, dtype=np.float64)
        self._zone_enr_mean = max(float(np.average(self._zone_enr, weights=np.maximum(self._zone_feq, 1.0e-12))), 0.1)

        for z in spec.zones:
            r_norm = math.hypot(z.ay - cy, z.ax - cx) / r_max
            helm = max(0.35, math.cos(0.42 * math.pi * min(r_norm, 1.0)))
            self._zone_rad_fac[z.zone_id] = helm * math.pow(max(z.enrichment_wt, 0.1) / self._zone_enr_mean, 0.75)
            self._zone_rcca_ins[z.zone_id] = float(slot_by_idx[z.slot_index].rcca_insertion) if spec.control_rods_enabled else 0.0

        self._t_fuel: NDArray[np.float64] = np.full(
            (spec.n_axial, spec.n_zones), spec.t_fuel_init_k, dtype=np.float64
        )
        self._rho_cool: NDArray[np.float64] = np.full(
            (spec.n_axial, spec.n_zones), spec.rho_cool_init_g_cm3 * 1.0e3, dtype=np.float64
        )
        self._boron_ppm = float(spec.boron_ppm)
        self._burnup_mwd_kg = 0.0

    def initialize(self) -> None:
        return None

    def update_materials(
        self,
        t_fuel_eff_k: NDArray[np.float64],
        t_cool_k: NDArray[np.float64],
        rho_cool_kg_m3: NDArray[np.float64],
        *,
        t_cool_inlet_k: float,
        rho_cool_inlet_kg_m3: float,
        t_cool_outlet_k: float,
        rho_cool_outlet_kg_m3: float,
        t_radial_refl_k: float,
        rho_radial_refl_kg_m3: float,
        boron_ppm: float | None = None,
    ) -> None:
        del t_cool_k, t_cool_inlet_k, rho_cool_inlet_kg_m3, t_cool_outlet_k, rho_cool_outlet_kg_m3, t_radial_refl_k, rho_radial_refl_kg_m3
        self._t_fuel = np.asarray(t_fuel_eff_k, dtype=np.float64).copy()
        self._rho_cool = np.asarray(rho_cool_kg_m3, dtype=np.float64).copy()
        if boron_ppm is not None:
            self._boron_ppm = float(boron_ppm)

    def run_transport(self, iteration: int) -> CoreTransportStepResult:
        del iteration
        rho_mean = max(float(np.mean(self._rho_cool)), 1.0)
        base_ax = np.maximum(np.sin(math.pi * self._u_z), 0.08)
        mod_tilt = np.power(np.clip(self._rho_cool / rho_mean, 0.3, 2.2), 0.38)

        # Control rod absorber suppression above withdrawal elevation (1 - ins) * H
        rcca_fac = np.ones((self.spec.n_axial, self.spec.n_zones), dtype=np.float64)
        if self.spec.control_rods_enabled:
            ins_row = self._zone_rcca_ins[None, :]
            inside = (ins_row > 0.0) & (self._u_z[:, None] >= (1.0 - ins_row))
            rcca_fac[inside] *= 0.42

        p_2d = (
            base_ax[:, None]
            * mod_tilt
            * rcca_fac
            * self._dz[:, None]
            * self._zone_rad_fac[None, :]
            * self._zone_feq[None, :]
        )
        p_tot = float(np.sum(p_2d))
        if p_tot <= 0.0:
            raise ValueError("Surrogate core power distribution sum is zero.")
        p_active_w = self.spec.model_power_w * (1.0 - self.spec.bypass_gamma_heating_fraction)
        p_w = p_2d * (p_active_w / p_tot)

        src_rate = 1.0e19
        raw_ev = p_w / (EV_TO_JOULE * src_rate)
        if self.mc_noise_rel > 0.0:
            std_ev = raw_ev * self.mc_noise_rel
            raw_ev = np.where(raw_ev > 0.0, np.maximum(raw_ev + self._rng.normal(0.0, std_ev), 1.0e-30), 0.0)
        else:
            std_ev = np.zeros_like(raw_ev)

        w_vol = np.maximum(self._zone_vol_m3, 1.0e-30)
        d_tf = float(np.average(self._t_fuel, weights=w_vol)) - self.spec.t_fuel_init_k
        d_rho = float(np.average(self._rho_cool, weights=w_vol)) - self.spec.rho_cool_init_g_cm3 * 1.0e3
        # Reactivity worth of inserted RCCA rods weighted by fuel volume fraction
        rcca_frac = float(np.average(np.broadcast_to(self._zone_rcca_ins[None, :], w_vol.shape), weights=w_vol))
        k_eff = (
            1.14
            + 0.045 * (self._zone_enr_mean - 3.1)
            - 2.8e-5 * d_tf
            + 1.6e-4 * d_rho
            - 9.5e-5 * (self._boron_ppm - 1000.0)
            - 0.065 * rcca_frac
            - 0.0085 * self._burnup_mwd_kg
        )
        k_std = max(1.0e-5, self.mc_noise_rel * 0.005)
        if self.mc_noise_rel > 0.0:
            k_eff += float(self._rng.normal(0.0, k_std))

        # 2G track-length integral [cm/src] consistent with zone volumes
        kappa_j = 200.0e6 * EV_TO_JOULE
        sigma_f = 1.65 * np.maximum(self._zone_enr[None, :] / 3.1, 0.2)
        q_vol = p_w / np.maximum(self._zone_vol_m3, 1.0e-30)
        phi_th = q_vol / (kappa_j * sigma_f)
        ratio = 4.6 * np.power(np.clip(720.0 / np.maximum(self._rho_cool, 100.0), 0.65, 2.2), 0.8)
        phi_fa = phi_th * ratio
        s_model = p_active_w / max(float(np.sum(raw_ev)) * EV_TO_JOULE, 1.0e-30)
        th_cm = phi_th * self._zone_vol_m3 * 100.0 / max(s_model, 1.0e-30)
        fa_cm = phi_fa * self._zone_vol_m3 * 100.0 / max(s_model, 1.0e-30)

        return CoreTransportStepResult(
            zone_power_raw=np.ascontiguousarray(raw_ev, dtype=np.float64),
            zone_power_std=np.ascontiguousarray(std_ev, dtype=np.float64),
            z_edges_m=self._z_edges.copy(),
            k_eff=float(k_eff),
            k_eff_std=float(k_std),
            score_used=self.spec.power_score,
            flux_th_raw=np.ascontiguousarray(th_cm, dtype=np.float64),
            flux_th_std=np.zeros_like(th_cm),
            flux_fast_raw=np.ascontiguousarray(fa_cm, dtype=np.float64),
            flux_fast_std=np.zeros_like(fa_cm),
        )

    def run_depletion_step(
        self,
        step_index: int | None,
        *,
        zone_power_w: NDArray[np.float64],
        dt_mwd_kghm: float,
        boron_ppm: float | None = None,
    ) -> dict[str, Any]:
        del zone_power_w
        if boron_ppm is not None:
            self._boron_ppm = float(boron_ppm)
        if step_index is None:
            k_hist: list[float] = []
            ks_hist: list[float] = []
            t_hist: list[float] = []
            cum = 0.0
            for dt_b in self.spec.depletion_timesteps:
                t_hist.append(cum)
                res = self.run_transport(0)
                k_hist.append(res.k_eff)
                ks_hist.append(res.k_eff_std)
                self._burnup_mwd_kg += float(dt_b)
                cum += float(dt_b)
            t_hist.append(cum)
            res = self.run_transport(0)
            k_hist.append(res.k_eff)
            ks_hist.append(res.k_eff_std)
            return {"times_s": t_hist, "k_eff": k_hist, "k_eff_std": ks_hist}
        self._burnup_mwd_kg += float(dt_mwd_kghm)
        res = self.run_transport(step_index + 1)
        return {"k_eff": [res.k_eff], "k_eff_std": [res.k_eff_std], "burnup_mwd_kghm": self._burnup_mwd_kg}

    def finalize(self) -> None:
        return None


def _extract_core_zone_feedback(
    sess: SubchannelSession,
    spec: OpenMCCoreModelSpec,
    *,
    doppler_formula: str = "arnold_dannels",
) -> CoreZoneFeedback:
    core_m = sess.core_model
    assert core_m is not None
    topo = core_m.rod_topology
    st = sess.state
    n_z = int(sess.geom.n_z)
    n_rods = topo.n_rods
    n_zones = spec.n_zones

    t_mid = 0.5 * (st.temperature[:-1, :] + st.temperature[1:, :])
    rho_mid = 0.5 * (st.density[:-1, :] + st.density[1:, :])
    m_mid = np.maximum(0.5 * (st.mass_flow[:-1, :] + st.mass_flow[1:, :]), 0.0)

    if sess.fuel_state is not None:
        key = doppler_formula.strip().lower()
        t_s = sess.fuel_state.t_fuel_surface
        t_c = sess.fuel_state.t_fuel_centerline
        if key == "rowlands":
            t_f_rod = (5.0 / 9.0) * t_s + (4.0 / 9.0) * t_c
        elif key == "volume_avg":
            t_f_rod = sess.fuel_state.t_fuel_avg
        else:
            t_f_rod = t_s + 0.35 * (t_c - t_s)
    else:
        t_f_rod = np.broadcast_to(np.mean(t_mid, axis=1, keepdims=True) + 40.0, (n_z, n_rods)).copy()

    # CSR-weighted coolant feedback per rod
    ptr = topo.rod_ch_ptr
    idxs = topo.rod_ch_indices
    ws = topo.rod_ch_weights
    t_c_rod = np.empty((n_z, n_rods), dtype=np.float64)
    rho_c_rod = np.empty((n_z, n_rods), dtype=np.float64)
    for r in range(n_rods):
        s0, s1 = int(ptr[r]), int(ptr[r + 1])
        if s1 <= s0:
            t_c_rod[:, r] = float(np.mean(t_mid))
            rho_c_rod[:, r] = float(np.mean(rho_mid))
            continue
        chs = idxs[s0:s1]
        wv = ws[s0:s1]
        w_sum = max(float(np.sum(wv)), 1.0e-30)
        rho_c_rod[:, r] = (rho_mid[:, chs] @ wv) / w_sum
        mw = m_mid[:, chs] * wv[None, :]
        mw_sum = np.sum(mw, axis=1)
        t_c_rod[:, r] = np.where(
            mw_sum > 1.0e-30,
            np.sum(mw * t_mid[:, chs], axis=1) / np.maximum(mw_sum, 1.0e-30),
            (t_mid[:, chs] @ wv) / w_sum,
        )

    tf_z = np.empty((n_z, n_zones), dtype=np.float64)
    tc_z = np.empty((n_z, n_zones), dtype=np.float64)
    rc_z = np.empty((n_z, n_zones), dtype=np.float64)
    for z in spec.zones:
        r_arr = np.asarray(z.rod_indices, dtype=np.int32)
        rw = np.asarray(z.rod_weights, dtype=np.float64)
        rw = rw / max(float(np.sum(rw)), 1.0e-30)
        tf_z[:, z.zone_id] = t_f_rod[:, r_arr] @ rw
        tc_z[:, z.zone_id] = t_c_rod[:, r_arr] @ rw
        rc_z[:, z.zone_id] = rho_c_rod[:, r_arr] @ rw

    # Boundary averages for axial & radial reflectors
    area = sess.geom.area
    act_ch = ~core_m.channel_is_bypass
    m_in_tot = max(float(np.sum(st.mass_flow[0, act_ch])), 1.0e-30)
    m_out_tot = max(float(np.sum(st.mass_flow[-1, act_ch])), 1.0e-30)
    a_tot = max(float(np.sum(area[act_ch])), 1.0e-30)
    t_in = float(np.sum(st.mass_flow[0, act_ch] * st.temperature[0, act_ch]) / m_in_tot)
    t_out = float(np.sum(st.mass_flow[-1, act_ch] * st.temperature[-1, act_ch]) / m_out_tot)
    r_in = float(np.sum(area[act_ch] * st.density[0, act_ch]) / a_tot)
    r_out = float(np.sum(area[act_ch] * st.density[-1, act_ch]) / a_tot)

    if core_m.bypass_channel_id is not None:
        bid = int(core_m.bypass_channel_id)
        t_rad = float(np.mean(t_mid[:, bid]))
        r_rad = float(np.mean(rho_mid[:, bid]))
    else:
        t_rad = float(np.mean(t_mid[:, act_ch]))
        r_rad = float(np.mean(rho_mid[:, act_ch]))

    return CoreZoneFeedback(
        t_fuel_eff_k=np.ascontiguousarray(tf_z, dtype=np.float64),
        t_cool_k=np.ascontiguousarray(tc_z, dtype=np.float64),
        rho_cool_kg_m3=np.ascontiguousarray(rc_z, dtype=np.float64),
        t_cool_inlet_k=t_in,
        rho_cool_inlet_kg_m3=r_in,
        t_cool_outlet_k=t_out,
        rho_cool_outlet_kg_m3=r_out,
        t_radial_refl_k=t_rad,
        rho_radial_refl_kg_m3=r_rad,
    )


def _map_core_zone_power_to_session(
    sess: SubchannelSession,
    spec: OpenMCCoreModelSpec,
    p_zone_w: NDArray[np.float64],
    z_edges_openmc_m: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Conservatively map ``(n_z_mc, n_zones)`` power [W] onto CoreModel rods & channels."""
    core_m = sess.core_model
    assert core_m is not None
    topo = core_m.rod_topology
    n_z_th = int(sess.geom.n_z)
    dz_th = sess.geom.dz
    n_rods = topo.n_rods
    z_dst = np.asarray(sess.geom.z_nodes, dtype=np.float64) - float(sess.geom.z_nodes[0])
    z_src = np.asarray(z_edges_openmc_m, dtype=np.float64) - float(z_edges_openmc_m[0])

    p_arr = np.maximum(np.asarray(p_zone_w, dtype=np.float64), 0.0)
    if p_arr.shape[0] != n_z_th or (z_src.size == z_dst.size and float(np.max(np.abs(z_src - z_dst))) > 1.0e-9):
        mapper = MeshMapper.from_axial_grids(z_src, z_dst, n_lateral=spec.n_zones)
        p_th_zone = mapper.map_power_total_w(p_arr)
    else:
        p_th_zone = p_arr.copy()

    p_active_target = spec.model_power_w * (1.0 - spec.bypass_gamma_heating_fraction)
    p_sum = float(np.sum(p_th_zone))
    if p_sum <= 0.0:
        raise ValueError("Core zone power sum is zero.")
    p_th_zone *= p_active_target / p_sum

    # Accumulate physical power [W] per CoreModel rod, then divide by scale_r * dz
    p_rod_total_w = np.zeros((n_z_th, n_rods), dtype=np.float64)
    for z in spec.zones:
        pz = p_th_zone[:, z.zone_id]
        for r_idx, rw in zip(z.rod_indices, z.rod_weights, strict=True):
            p_rod_total_w[:, r_idx] += pz * float(rw)

    scales = topo.rod_power_scale
    is_gt = topo.rod_is_guide_tube
    q_rod = np.zeros((n_z_th, n_rods), dtype=np.float64)
    active_r = (~is_gt) & (scales > 0.0)
    q_rod[:, active_r] = p_rod_total_w[:, active_r] / (scales[None, active_r] * dz_th[:, None])

    q_ch = core_m.map_rod_power_to_subchannels(q_rod)
    bypass_pow_w = spec.model_power_w * spec.bypass_gamma_heating_fraction
    if core_m.bypass_channel_id is not None and bypass_pow_w > 0.0:
        ax_prof = np.sum(p_th_zone, axis=1)
        ax_tot = max(float(np.sum(ax_prof)), 1.0e-30)
        q_ch[:, int(core_m.bypass_channel_id)] = (bypass_pow_w * (ax_prof / ax_tot)) / dz_th

    # Always use set_core_power (never set_linear_power) for CoreModel!
    sess.set_core_power(q_ch, q_rod_physical=q_rod)
    p_applied = float(np.sum(q_ch * dz_th[:, None]))
    err = abs(p_applied - spec.model_power_w) / max(abs(spec.model_power_w), 1.0e-30)
    return q_rod, p_th_zone, float(err)


def _normalize_core_zone_flux(
    flux_th_cm: NDArray[np.float64],
    flux_fa_cm: NDArray[np.float64],
    p_raw_ev: NDArray[np.float64],
    spec: OpenMCCoreModelSpec,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    h_tot = float(np.sum(np.maximum(p_raw_ev, 0.0)))
    p_active_w = spec.model_power_w * (1.0 - spec.bypass_gamma_heating_fraction)
    s_model = p_active_w / max(h_tot * EV_TO_JOULE, 1.0e-30)
    vols_m3 = np.asarray(spec.zone_volumes_cm3, dtype=np.float64) * 1.0e-6
    conv = (s_model * 1.0e-2) / np.maximum(vols_m3, 1.0e-30)
    f_th = np.maximum(flux_th_cm, 0.0) * conv
    f_fa = np.maximum(flux_fa_cm, 0.0) * conv
    ratio = np.where(f_th > 1.0e-30, f_fa / np.maximum(f_th, 1.0e-30), 0.0)
    return (
        np.ascontiguousarray(f_th, dtype=np.float64),
        np.ascontiguousarray(f_fa, dtype=np.float64),
        np.ascontiguousarray(ratio, dtype=np.float64),
    )


def _build_core_vtk_neutronics(
    sess: SubchannelSession,
    spec: OpenMCCoreModelSpec,
    p_zone_w: NDArray[np.float64],
    flux_th: NDArray[np.float64] | None,
    flux_fa: NDArray[np.float64] | None,
    burnup_rod_j_kg: NDArray[np.float64] | None,
) -> dict[str, NDArray[np.float64]]:
    """Map core neutronics fields onto ``(n_z, n_ch)`` cell arrays for ``core.vtu``."""
    core_m = sess.core_model
    assert core_m is not None
    topo = core_m.rod_topology
    n_z = int(sess.geom.n_z)
    n_ch = int(sess.geom.n_ch)
    dz = sess.geom.dz

    # Channel power [W] directly from linear_power * dz
    out: dict[str, NDArray[np.float64]] = {
        "coupled_power_w": np.ascontiguousarray(sess.state.linear_power * dz[:, None], dtype=np.float64),
    }

    ptr = topo.rod_ch_ptr
    idxs = topo.rod_ch_indices
    ws = topo.rod_ch_weights
    vols_m3 = np.asarray(spec.zone_volumes_cm3, dtype=np.float64) * 1.0e-6

    def _zone_to_ch_intensive(z_arr: NDArray[np.float64]) -> NDArray[np.float64]:
        # Aggregate zone -> rod (volume-weighted) -> channel (CSR-weighted)
        r_num = np.zeros((n_z, topo.n_rods), dtype=np.float64)
        r_den = np.zeros((n_z, topo.n_rods), dtype=np.float64)
        for z in spec.zones:
            vz = vols_m3[:, z.zone_id] if z_arr.shape[0] == n_z else np.ones(n_z, dtype=np.float64)
            za = z_arr[:, z.zone_id] if z_arr.shape[0] == n_z else np.interp(
                np.linspace(0.0, 1.0, n_z), np.linspace(0.0, 1.0, z_arr.shape[0]), z_arr[:, z.zone_id]
            )
            for r_idx, rw in zip(z.rod_indices, z.rod_weights, strict=True):
                w_eff = vz * float(rw)
                r_num[:, r_idx] += za * w_eff
                r_den[:, r_idx] += w_eff
        r_val = np.where(r_den > 1.0e-30, r_num / np.maximum(r_den, 1.0e-30), 0.0)
        c_num = np.zeros((n_z, n_ch), dtype=np.float64)
        c_den = np.zeros((n_z, n_ch), dtype=np.float64)
        for r in range(topo.n_rods):
            if bool(topo.rod_is_guide_tube[r]):
                continue
            s0, s1 = int(ptr[r]), int(ptr[r + 1])
            for p_i in range(s0, s1):
                cid = int(idxs[p_i])
                cw = float(ws[p_i]) * float(topo.rod_power_scale[r])
                c_num[:, cid] += r_val[:, r] * cw
                c_den[:, cid] += cw
        return np.where(c_den > 1.0e-30, c_num / np.maximum(c_den, 1.0e-30), 0.0)

    del p_zone_w
    if flux_th is not None and flux_fa is not None:
        fth_ch = _zone_to_ch_intensive(flux_th)
        ffa_ch = _zone_to_ch_intensive(flux_fa)
        rat_ch = np.where(fth_ch > 1.0e-30, ffa_ch / np.maximum(fth_ch, 1.0e-30), 0.0)
        out["flux_thermal_n_m2_s"] = np.ascontiguousarray(fth_ch, dtype=np.float64)
        out["flux_fast_n_m2_s"] = np.ascontiguousarray(ffa_ch, dtype=np.float64)
        out["fast_to_thermal_ratio"] = np.ascontiguousarray(rat_ch, dtype=np.float64)

    if burnup_rod_j_kg is not None:
        bu_mwd = burnup_rod_j_kg / BURNUP_J_PER_MWD_KG
        c_num = np.zeros((n_z, n_ch), dtype=np.float64)
        c_den = np.zeros((n_z, n_ch), dtype=np.float64)
        for r in range(topo.n_rods):
            if bool(topo.rod_is_guide_tube[r]):
                continue
            for p_i in range(int(ptr[r]), int(ptr[r + 1])):
                cid = int(idxs[p_i])
                cw = float(ws[p_i]) * float(topo.rod_power_scale[r])
                c_num[:, cid] += bu_mwd[:, r] * cw
                c_den[:, cid] += cw
        out["burnup_mwd_kghm"] = np.ascontiguousarray(
            np.where(c_den > 1.0e-30, c_num / np.maximum(c_den, 1.0e-30), 0.0), dtype=np.float64
        )
    return out


def _timestep_to_mwd_kghm_core(dt_val: float, units: str, spec: OpenMCCoreModelSpec) -> float:
    u = units.strip().lower()
    if u in ("mwd/kg", "mwd/kgu", "mwd/kghm"):
        return float(dt_val)
    total_hm_kg = float(np.sum(np.asarray(spec.zone_hm_mass_g, dtype=np.float64))) * 1.0e-3
    if total_hm_kg <= 0.0:
        return float(dt_val)
    sec_mult = {"d": 86400.0, "h": 3600.0, "s": 1.0}.get(u, 86400.0)
    energy_j = spec.model_power_w * (1.0 - spec.bypass_gamma_heating_fraction) * float(dt_val) * sec_mult
    return energy_j / (total_hm_kg * BURNUP_J_PER_MWD_KG)


def _create_core_driver(
    prepared: Any,
    *,
    sim: SimulationInput,
    threads: int | None,
    docker_image: str,
    cancel_event: threading.Event | None,
    driver_override: CoreOpenMCDriver | None,
    mpi_config: MPIParallelConfig | None = None,
) -> CoreOpenMCDriver:
    if driver_override is not None:
        return driver_override
    cp = sim.coupling
    eff_mpi = mpi_config if mpi_config is not None else sim.parallel.mpi
    bk = prepared.backend_resolved
    if bk == "surrogate":
        return SurrogateCoreDriver(
            prepared.spec,
            mc_noise_rel=(cp.openmc_mc_noise_rel if cp is not None else 0.0),
            seed=(sim.neutronics.seed if sim.neutronics and sim.neutronics.seed is not None else 42),
        )
    if bk == "docker":
        return DockerOpenMCCoreDriver(
            prepared.openmc_dir,
            prepared.spec,
            docker_image=docker_image,
            threads=threads,
            mpi_config=eff_mpi,
            keep_statepoints=(cp.openmc_keep_statepoints if cp is not None else False),
            cancel_event=cancel_event,
        )
    if bk == "native":
        return NativeOpenMCCoreDriver(
            prepared.openmc_dir,
            prepared.spec,
            threads=threads,
            mpi_config=eff_mpi,
            keep_statepoints=(cp.openmc_keep_statepoints if cp is not None else False),
            cancel_event=cancel_event,
        )
    if bk == "lib":
        return OpenMCLibCoreDriver(prepared.openmc_dir, prepared.spec)
    raise CouplingDependencyError(
        "No OpenMC backend available (neither native `openmc` nor `docker` found). "
        f"Scripts were prepared cleanly in '{prepared.openmc_dir}'. "
        "Install OpenMC/Docker or pass `--backend surrogate`."
    )


def _run_core_coupled_inner_loop(
    *,
    built: BuiltSimulation,
    spec: OpenMCCoreModelSpec,
    driver: CoreOpenMCDriver,
    sim: SimulationInput,
    max_iter: int,
    boron_ppm: float | None,
    burnup_step_idx: int | None,
    progress_callback: Callable[[dict[str, Any]], None] | None,
    cancel_event: threading.Event | None,
) -> tuple[
    bool,
    list[dict[str, Any]],
    NDArray[np.float64],
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    float,
    float,
    float,
    float,
    float,
    dict[str, float],
]:
    cp = sim.coupling
    sess = built.session
    core_m = built.core_model
    assert core_m is not None
    doppler_f = cp.openmc_doppler_formula if cp is not None else "arnold_dannels"
    rel_cfg = RelaxationConfig(
        scheme=(cp.relaxation_scheme if cp is not None else "aitken"),
        omega=(cp.relaxation_omega if cp is not None else 0.5),
        omega_min=(cp.relaxation_omega_min if cp is not None else 0.1),
        omega_max=(cp.relaxation_omega_max if cp is not None else 1.0),
    )
    relaxer = FieldRelaxer(rel_cfg)
    tol_keff = cp.openmc_tol_keff_pcm if cp is not None else 25.0
    tol_pow = cp.openmc_tol_power if cp is not None else 5.0e-3
    tol_tf = cp.openmc_tol_t_fuel_k if cp is not None else 1.0
    tol_tc = cp.openmc_tol_rms_t_cool_k if cp is not None else 0.2
    tol_rho = cp.openmc_tol_rho_kg_m3 if cp is not None else 1.0
    use_mc_sigma = cp.openmc_use_mc_sigma if cp is not None else True
    plat_en = cp.openmc_plateau_enabled if cp is not None else True
    plat_win = cp.openmc_plateau_window if cp is not None else 3
    p_active_target = spec.model_power_w * (1.0 - spec.bypass_gamma_heating_fraction)

    # Initial TH solve to populate starting feedback
    last_metrics = sess.solve(dt=None)
    fb_prev = _extract_core_zone_feedback(sess, spec, doppler_formula=doppler_f)
    tf_prev = fb_prev.t_fuel_eff_k.copy()
    tc_prev = fb_prev.t_cool_k.copy()
    rho_prev = fb_prev.rho_cool_kg_m3.copy()
    p_prev: NDArray[np.float64] | None = None
    k_prev: float | None = None
    rms_s_hist: list[float] = []
    rms_tf_hist: list[float] = []
    rms_tc_hist: list[float] = []

    history: list[dict[str, Any]] = []
    last_p_zone: NDArray[np.float64] = np.zeros((spec.n_axial, spec.n_zones), dtype=np.float64)
    last_fth: NDArray[np.float64] | None = None
    last_ffa: NDArray[np.float64] | None = None
    last_frat: NDArray[np.float64] | None = None
    last_k = 0.0
    last_k_std = 0.0
    last_p_err = 0.0
    last_m_err = float(last_metrics.get("mass_balance_error", 0.0))
    last_e_err = float(last_metrics.get("energy_balance_error", 0.0))
    converged = False

    for it in range(1, max_iter + 1):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("OpenMC core coupling cancelled by user.")

        driver.update_materials(
            tf_prev,
            tc_prev,
            rho_prev,
            t_cool_inlet_k=fb_prev.t_cool_inlet_k,
            rho_cool_inlet_kg_m3=fb_prev.rho_cool_inlet_kg_m3,
            t_cool_outlet_k=fb_prev.t_cool_outlet_k,
            rho_cool_outlet_kg_m3=fb_prev.rho_cool_outlet_kg_m3,
            t_radial_refl_k=fb_prev.t_radial_refl_k,
            rho_radial_refl_kg_m3=fb_prev.rho_radial_refl_kg_m3,
            boron_ppm=boron_ppm,
        )
        step = driver.run_transport(it)
        last_k = float(step.k_eff)
        last_k_std = float(step.k_eff_std)

        raw_pos = np.maximum(np.asarray(step.zone_power_raw, dtype=np.float64), 0.0)
        tot_raw = float(np.sum(raw_pos))
        if tot_raw <= 0.0:
            raise ValueError("OpenMC core zone power tally sum is zero.")
        scale = p_active_target / tot_raw
        p_new = raw_pos * scale
        p_std_w = (np.maximum(step.zone_power_std, 0.0) * scale) if step.zone_power_std is not None else None

        if p_prev is None:
            p_eff = p_new.copy()
            omega_eff = 1.0
        else:
            p_eff, omega_used, _ = relaxer.update(p_prev, p_new)
            p_eff = np.maximum(p_eff, 0.0)
            eff_tot = float(np.sum(p_eff))
            if eff_tot > 0.0:
                p_eff *= p_active_target / eff_tot
            omega_eff = float(omega_used)

        _, p_th_zone, last_p_err = _map_core_zone_power_to_session(sess, spec, p_eff, step.z_edges_m)
        last_p_zone = p_th_zone
        if step.flux_th_raw is not None and step.flux_fast_raw is not None:
            last_fth, last_ffa, last_frat = _normalize_core_zone_flux(
                step.flux_th_raw, step.flux_fast_raw, step.zone_power_raw, spec
            )

        last_metrics = sess.solve(dt=None)
        last_m_err = float(last_metrics.get("mass_balance_error", 0.0))
        last_e_err = float(last_metrics.get("energy_balance_error", 0.0))
        fb = _extract_core_zone_feedback(sess, spec, doppler_formula=doppler_f)

        p_cmp_prev = p_prev if p_prev is not None else p_eff
        k_cmp_prev = k_prev if k_prev is not None else last_k
        rep = evaluate_hierarchical_convergence(
            p_curr_w=p_eff,
            p_prev_w=p_cmp_prev,
            p_std_w=p_std_w,
            t_fuel_curr=fb.t_fuel_eff_k,
            t_fuel_prev=tf_prev,
            t_cool_curr=fb.t_cool_k,
            t_cool_prev=tc_prev,
            rho_curr=fb.rho_cool_kg_m3,
            rho_prev=rho_prev,
            k_eff_curr=last_k,
            k_eff_prev=k_cmp_prev,
            k_eff_std=last_k_std,
            tol_keff_pcm=tol_keff,
            tol_rms_s=tol_pow,
            tol_rms_t_fuel_k=tol_tf,
            tol_rms_t_cool_k=tol_tc,
            tol_rms_rho_kg_m3=tol_rho,
            use_mc_noise_floor=use_mc_sigma,
        )
        rms_s_hist.append(rep.rms_s)
        rms_tf_hist.append(rep.rms_t_fuel_k)
        rms_tc_hist.append(rep.rms_t_cool_k)
        plateau_ok = False
        if plat_en and it >= plat_win and rep.tier1_ok:
            plateau_ok = detect_convergence_plateau(
                rms_s_hist,
                rms_tf_hist,
                rms_tc_hist,
                window=plat_win,
                max_rms_s=max(3.0 * tol_pow, 0.015),
                max_rms_tf_k=max(3.0 * tol_tf, 3.0),
                max_rms_tc_k=max(3.0 * tol_tc, 0.2),
            )
        conv_flag = bool(it >= 2 and (rep.converged or plateau_ok))

        active_r = ~core_m.rod_topology.rod_is_guide_tube
        t_f_cl_max = (
            float(np.max(sess.fuel_state.t_fuel_centerline[:, active_r]))
            if (sess.fuel_state is not None and np.any(active_r))
            else float(np.max(fb.t_fuel_eff_k))
        )
        rec = {
            "iteration": it,
            "burnup_step": burnup_step_idx if burnup_step_idx is not None else 0,
            "omega": omega_eff,
            "k_eff": last_k,
            "k_eff_std": last_k_std,
            "delta_keff_pcm": rep.delta_keff_pcm,
            "rms_s": rep.rms_s,
            "residual": rep.rms_s,
            "rms_t_fuel_k": rep.rms_t_fuel_k,
            "rms_t_cool_k": rep.rms_t_cool_k,
            "rms_rho_kg_m3": rep.rms_rho_kg_m3,
            "max_t_fuel_cl_k": t_f_cl_max,
            "t_out_mixed_k": fb.t_cool_outlet_k,
            "power_conservation_err": last_p_err,
            "mass_conservation_err": last_m_err,
            "energy_conservation_err": last_e_err,
            "plateau_ok": plateau_ok,
            "converged": conv_flag,
        }
        history.append(rec)
        if progress_callback is not None:
            progress_callback(
                {
                    "type": "progress",
                    "phase": "th",
                    **rec,
                    "message": (
                        f"Core iter {it}/{max_iter}: k_eff={last_k:.5f}±{last_k_std:.5f}, "
                        f"RMS(S)={rep.rms_s:.4g}, T_f,max={t_f_cl_max:.1f} K"
                    ),
                }
            )

        p_prev = p_eff.copy()
        tf_prev = fb.t_fuel_eff_k.copy()
        tc_prev = fb.t_cool_k.copy()
        rho_prev = fb.rho_cool_kg_m3.copy()
        fb_prev = fb
        k_prev = last_k
        if conv_flag:
            converged = True
            break

    return (
        converged,
        history,
        last_p_zone,
        last_fth,
        last_ffa,
        last_frat,
        last_k,
        last_k_std,
        last_p_err,
        last_m_err,
        last_e_err,
        last_metrics,
    )


def _write_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_openmc_core_workflow(
    sim: SimulationInput,
    built: BuiltSimulation,
    prepared: Any,
    *,
    t0: float,
    eff_run_mode: str,
    eff_docker_img: str,
    threads: int | None,
    progress_callback: Callable[[dict[str, Any]], None] | None,
    cancel_event: threading.Event | None,
    driver_override: CoreOpenMCDriver | None,
    mpi_config: MPIParallelConfig | None = None,
) -> Any:
    """Execute the core-mode single-file OpenMC workflow (called by ``run_openmc_workflow``)."""
    from pysubchannel.coupling.openmc.runner import OpenMCWorkflowResult

    spec: OpenMCCoreModelSpec = prepared.spec
    cp = sim.coupling
    sess = built.session
    core_m = built.core_model
    assert core_m is not None
    res_dir: Path = prepared.result_dir
    res_dir.mkdir(parents=True, exist_ok=True)
    max_iter = cp.openmc_max_iterations if cp is not None else 20

    driver = _create_core_driver(
        prepared,
        sim=sim,
        threads=threads,
        docker_image=eff_docker_img,
        cancel_event=cancel_event,
        driver_override=driver_override,
        mpi_config=mpi_config,
    )

    all_coupling_hist: list[dict[str, Any]] = []
    burnup_hist: list[dict[str, Any]] = []
    last_p_zone: NDArray[np.float64] = np.zeros((spec.n_axial, spec.n_zones), dtype=np.float64)
    last_fth: NDArray[np.float64] | None = None
    last_ffa: NDArray[np.float64] | None = None
    last_frat: NDArray[np.float64] | None = None
    burnup_rod_j_kg: NDArray[np.float64] | None = None
    converged = False
    last_k = 0.0
    last_k_std = 0.0
    last_p_err = 0.0
    last_m_err = 0.0
    last_e_err = 0.0
    last_metrics: dict[str, float] = {}

    driver.initialize()
    try:
        if eff_run_mode == "isothermal":
            step = driver.run_transport(1)
            _, last_p_zone, last_p_err = _map_core_zone_power_to_session(
                sess, spec, step.zone_power_raw, step.z_edges_m
            )
            if float(np.max(sess.state.temperature)) <= 0.0:
                sess.state.temperature[:] = float(spec.t_cool_init_k)
                sess.state.density[:] = float(spec.rho_cool_init_g_cm3 * 1.0e3)
                sess.state.pressure[:] = float(sim.operating.pressure_out)
            if step.flux_th_raw is not None and step.flux_fast_raw is not None:
                last_fth, last_ffa, last_frat = _normalize_core_zone_flux(
                    step.flux_th_raw, step.flux_fast_raw, step.zone_power_raw, spec
                )
            last_k = float(step.k_eff)
            last_k_std = float(step.k_eff_std)
            converged = True
            all_coupling_hist.append(
                {
                    "iteration": 1,
                    "burnup_step": 0,
                    "k_eff": last_k,
                    "k_eff_std": last_k_std,
                    "power_conservation_err": last_p_err,
                    "converged": True,
                }
            )
        elif spec.depletion_enabled and spec.depletion_timesteps:
            dep_in = sim.neutronics.depletion if sim.neutronics is not None else None
            use_bu_k = bool(dep_in.burnup_k_degradation) if dep_in is not None else True
            b_sched = spec.boron_ppm_schedule
            inner_cap = (
                int(dep_in.th_iterations_per_step)
                if (dep_in is not None and dep_in.th_iterations_per_step is not None)
                else max_iter
            )
            n_z_th = int(sess.geom.n_z)
            n_rods = core_m.rod_topology.n_rods
            burnup_rod_j_kg = np.zeros((n_z_th, n_rods), dtype=np.float64)
            hm_mass_rod_kg = np.zeros((n_z_th, n_rods), dtype=np.float64)
            hm_zone_kg = np.asarray(spec.zone_hm_mass_g, dtype=np.float64) * 1.0e-3
            for z in spec.zones:
                hm_z_col = (
                    hm_zone_kg[:, z.zone_id]
                    if hm_zone_kg.shape[0] == n_z_th
                    else np.full(n_z_th, float(np.sum(hm_zone_kg[:, z.zone_id])) / max(n_z_th, 1))
                )
                for r_idx, rw in zip(z.rod_indices, z.rod_weights, strict=True):
                    hm_mass_rod_kg[:, r_idx] += hm_z_col * float(rw)

            if spec.depletion_th_coupling == "boc_fixed":
                b0 = float(b_sched[0]) if b_sched else spec.boron_ppm
                (
                    converged,
                    ch,
                    last_p_zone,
                    last_fth,
                    last_ffa,
                    last_frat,
                    last_k,
                    last_k_std,
                    last_p_err,
                    last_m_err,
                    last_e_err,
                    last_metrics,
                ) = _run_core_coupled_inner_loop(
                    built=built,
                    spec=spec,
                    driver=driver,
                    sim=sim,
                    max_iter=max_iter,
                    boron_ppm=b0,
                    burnup_step_idx=0,
                    progress_callback=progress_callback,
                    cancel_event=cancel_event,
                )
                all_coupling_hist.extend(ch)
                dep_out = driver.run_depletion_step(
                    None, zone_power_w=last_p_zone, dt_mwd_kghm=0.0, boron_ppm=b0
                )
                cum_bu = 0.0
                k_list = dep_out.get("k_eff", [last_k])
                ks_list = dep_out.get("k_eff_std", [last_k_std])
                for s_idx in range(len(k_list)):
                    if s_idx > 0 and s_idx - 1 < len(spec.depletion_timesteps):
                        cum_bu += _timestep_to_mwd_kghm_core(spec.depletion_timesteps[s_idx - 1], spec.depletion_units, spec)
                    burnup_hist.append(
                        {
                            "step": s_idx,
                            "burnup_mwd_kghm": cum_bu,
                            "k_eff": float(k_list[s_idx]),
                            "k_eff_std": float(ks_list[s_idx]) if s_idx < len(ks_list) else 0.0,
                            "boron_ppm": float(b_sched[min(s_idx, len(b_sched) - 1)]) if b_sched else spec.boron_ppm,
                            "th_coupling": "boc_fixed",
                            "converged": converged,
                        }
                    )
                last_k = float(k_list[-1])
                last_k_std = float(ks_list[-1]) if ks_list else 0.0
            else:
                cum_bu = 0.0
                n_ts = len(spec.depletion_timesteps)
                active_r = ~core_m.rod_topology.rod_is_guide_tube
                for s_idx in range(n_ts + 1):
                    b_cur = float(b_sched[min(s_idx, len(b_sched) - 1)]) if b_sched else spec.boron_ppm
                    if use_bu_k:
                        sess.set_fuel_burnup(burnup_rod_j_kg)
                    if progress_callback is not None:
                        progress_callback(
                            {
                                "type": "progress",
                                "phase": "depletion",
                                "burnup_step": s_idx,
                                "burnup_mwd_kghm": cum_bu,
                                "message": f"Core depletion step {s_idx}/{n_ts} (BU={cum_bu:.2f} MWd/kgHM, B={b_cur:.0f} ppm)",
                            }
                        )
                    (
                        step_conv,
                        ch,
                        last_p_zone,
                        last_fth,
                        last_ffa,
                        last_frat,
                        last_k,
                        last_k_std,
                        last_p_err,
                        last_m_err,
                        last_e_err,
                        last_metrics,
                    ) = _run_core_coupled_inner_loop(
                        built=built,
                        spec=spec,
                        driver=driver,
                        sim=sim,
                        max_iter=inner_cap,
                        boron_ppm=b_cur,
                        burnup_step_idx=s_idx,
                        progress_callback=progress_callback,
                        cancel_event=cancel_event,
                    )
                    all_coupling_hist.extend(ch)
                    converged = bool(step_conv)
                    fb_s = _extract_core_zone_feedback(sess, spec)
                    t_f_cl_max = (
                        float(np.max(sess.fuel_state.t_fuel_centerline[:, active_r]))
                        if (sess.fuel_state is not None and np.any(active_r))
                        else float(np.max(fb_s.t_fuel_eff_k))
                    )
                    t_clad_max = (
                        float(np.max(sess.fuel_state.t_clad_outer[:, active_r]))
                        if (sess.fuel_state is not None and np.any(active_r))
                        else float(np.max(fb_s.t_cool_k))
                    )
                    burnup_hist.append(
                        {
                            "step": s_idx,
                            "burnup_mwd_kghm": cum_bu,
                            "k_eff": last_k,
                            "k_eff_std": last_k_std,
                            "max_t_fuel_cl_k": t_f_cl_max,
                            "max_t_clad_k": t_clad_max,
                            "t_out_mixed_k": fb_s.t_cool_outlet_k,
                            "boron_ppm": b_cur,
                            "th_coupling": "per_step",
                            "converged": step_conv,
                        }
                    )
                    if s_idx < n_ts:
                        dt_bu = _timestep_to_mwd_kghm_core(spec.depletion_timesteps[s_idx], spec.depletion_units, spec)
                        driver.run_depletion_step(
                            s_idx, zone_power_w=last_p_zone, dt_mwd_kghm=dt_bu, boron_ppm=b_cur
                        )
                        cum_bu += dt_bu
                        # Energy-proportional burnup increment per CoreModel rod [J/kgHM]
                        p_rod_w = np.zeros((n_z_th, n_rods), dtype=np.float64)
                        for z in spec.zones:
                            pz = last_p_zone[:, z.zone_id]
                            for r_idx, rw in zip(z.rod_indices, z.rod_weights, strict=True):
                                p_rod_w[:, r_idx] += pz * float(rw)
                        p_tot_act = max(float(np.sum(p_rod_w)), 1.0e-30)
                        energy_step_j = float(np.sum(hm_mass_rod_kg)) * dt_bu * BURNUP_J_PER_MWD_KG
                        dt_eq_s = energy_step_j / p_tot_act
                        ok_m = hm_mass_rod_kg > 0.0
                        burnup_rod_j_kg[ok_m] += (p_rod_w[ok_m] * dt_eq_s) / hm_mass_rod_kg[ok_m]
        else:
            (
                converged,
                all_coupling_hist,
                last_p_zone,
                last_fth,
                last_ffa,
                last_frat,
                last_k,
                last_k_std,
                last_p_err,
                last_m_err,
                last_e_err,
                last_metrics,
            ) = _run_core_coupled_inner_loop(
                built=built,
                spec=spec,
                driver=driver,
                sim=sim,
                max_iter=max_iter,
                boron_ppm=spec.boron_ppm,
                burnup_step_idx=None,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )
    except InterruptedError:
        return OpenMCWorkflowResult(
            status="cancelled",
            prepared=prepared,
            converged=False,
            coupling_history=tuple(all_coupling_hist),
            burnup_history=tuple(burnup_hist),
            message="OpenMC core coupled workflow cancelled by user.",
        )
    finally:
        driver.finalize()

    wall_s = time.perf_counter() - t0
    exported: dict[str, Path] = {}

    fields_payload: dict[str, np.ndarray] = {
        "zone_power_w": np.ascontiguousarray(last_p_zone, dtype=np.float64),
        "z_nodes_m": np.ascontiguousarray(sess.geom.z_nodes, dtype=np.float64),
    }
    if last_fth is not None and last_ffa is not None and last_frat is not None:
        fields_payload["flux_thermal_n_m2_s"] = last_fth
        fields_payload["flux_fast_n_m2_s"] = last_ffa
        fields_payload["fast_to_thermal_ratio"] = last_frat
    if burnup_rod_j_kg is not None:
        fields_payload["burnup_rod_j_kg"] = burnup_rod_j_kg
        fields_payload["burnup_rod_mwd_kghm"] = burnup_rod_j_kg / BURNUP_J_PER_MWD_KG
    npz_path = res_dir / "coupled_fields_3d.npz"
    np.savez_compressed(npz_path, **fields_payload)  # type: ignore[arg-type]
    exported["coupled_fields_npz"] = npz_path

    if all_coupling_hist:
        hist_csv = res_dir / "coupling_history.csv"
        _write_csv_rows(hist_csv, all_coupling_hist)
        exported["coupling_history_csv"] = hist_csv
    if burnup_hist:
        bu_csv = res_dir / "burnup_history.csv"
        _write_csv_rows(bu_csv, burnup_hist)
        exported["burnup_history_csv"] = bu_csv

    assy_summaries = core_m.summarize_by_assembly(sess.state, sess.fuel_state)
    assy_rows = [asdict(s) for s in assy_summaries]
    if assy_rows:
        assy_csv = res_dir / "assembly_coupling_summary.csv"
        _write_csv_rows(assy_csv, assy_rows)
        exported["assembly_coupling_summary_csv"] = assy_csv

    extra_core_vtk = _build_core_vtk_neutronics(
        sess, spec, last_p_zone, last_fth, last_ffa, burnup_rod_j_kg
    )
    if sim.outputs.vtk or sim.outputs.outlet_csv or sim.outputs.axial_csv:
        exported.update(
            export_standard_outputs(
                res_dir,
                prefix=sim.outputs.prefix or sim.case.name,
                geom=sess.geom,
                state=sess.state,
                fuel_spec=built.fuel_spec,
                fuel_state=sess.fuel_state,
                core_model=core_m,
                assembly_summaries=assy_summaries,
                write_vtk=sim.outputs.vtk,
                vtk_binary=sim.outputs.vtk_binary,
                vtk_fuel_rods=False,
                write_outlet_csv=sim.outputs.outlet_csv,
                write_axial_csv=sim.outputs.axial_csv,
                extra_subchannel_vtk_data=extra_core_vtk,
            )
        )

    summary_payload: dict[str, Any] = {
        "case_name": spec.case_name,
        "mode": "core",
        "status": "completed",
        "run_mode": eff_run_mode,
        "openmc_backend": prepared.backend_resolved,
        "fluid_source": built.actual_fluid_source,
        "coupling_granularity": spec.coupling_granularity,
        "n_zones": spec.n_zones,
        "n_assemblies": len(spec.slots),
        "converged": bool(converged),
        "iterations": len(all_coupling_hist),
        "k_eff": float(last_k),
        "k_eff_std": float(last_k_std),
        "quarter_symmetry": spec.quarter_symmetry,
        "power_conservation_err": float(last_p_err),
        "mass_conservation_err": float(last_m_err),
        "energy_conservation_err": float(last_e_err),
        "wall_time_s": float(wall_s),
        "openmc_dir": str(prepared.openmc_dir),
        "depletion_enabled": spec.depletion_enabled,
        "depletion_th_coupling": spec.depletion_th_coupling,
        "history": all_coupling_hist,
        "burnup_history": burnup_hist,
    }
    if eff_run_mode != "isothermal":
        perf = evaluate_performance(
            sess.geom, sess.state, sess.fuel_state, last_metrics, limits=built.limits, wall_time_s=wall_s
        )
        summary_payload["performance"] = asdict(perf)

    sum_json = res_dir / "coupling_summary.json"
    sum_json.write_text(json.dumps(summary_payload, indent=2, allow_nan=True), encoding="utf-8")
    exported["coupling_summary_json"] = sum_json

    yaml_snap = (
        sim.source_path.read_text(encoding="utf-8")
        if (sim.source_path is not None and sim.source_path.is_file())
        else sim.to_yaml()
    )
    bundle_files = save_result_bundle(
        res_dir,
        case_stem=sanitize_case_stem(sim.source_path or sim.case.name),
        case_name=sim.case.name,
        case_file=sim.source_path,
        yaml_text=yaml_snap,
        session=sess,
        mode=sim.mode,
        is_transient=False,
        converged=bool(converged),
        t_final_s=float(sess.time),
        extra_files=exported,
    )
    for k, p in bundle_files.items():
        exported.setdefault(k, p)

    msg = (
        f"OpenMC core {eff_run_mode} finished ({prepared.backend_resolved}): "
        f"k_eff={last_k:.5f}±{last_k_std:.5f}, zones={spec.n_zones}, "
        f"converged={converged}, iters={len(all_coupling_hist)}, wall={wall_s:.2f}s"
    )
    return OpenMCWorkflowResult(
        status="completed",
        prepared=prepared,
        converged=bool(converged),
        iterations=len(all_coupling_hist),
        k_eff=float(last_k),
        k_eff_std=float(last_k_std),
        power_conservation_err=float(last_p_err),
        mass_conservation_err=float(last_m_err),
        energy_conservation_err=float(last_e_err),
        burnup_history=tuple(burnup_hist),
        coupling_history=tuple(all_coupling_hist),
        exported_files=exported,
        summary=summary_payload,
        message=msg,
    )
