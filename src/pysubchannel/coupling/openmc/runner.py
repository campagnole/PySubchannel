"""Unified single-file OpenMC ↔ PySubchannel runner (Ring 3).

Supports:
  - Prepare-only (`run_immediately=False`) -> writes scripts/XMLs in `<NAME>_RES/openmc/`.
  - Isothermal pre-check (`run_mode="isothermal"`).
  - Steady-state 3D pin-centered coupling (`run_mode="coupled"`).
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
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from pysubchannel.backends.parallel import MPIParallelConfig
from pysubchannel.core.database import BURNUP_J_PER_MWD_KG
from pysubchannel.coupling.base import CouplingDependencyError
from pysubchannel.coupling.common.relaxation import FieldRelaxer, RelaxationConfig
from pysubchannel.coupling.openmc.adapter import (
    EV_TO_JOULE,
    FuelFlux2GResult,
    detect_convergence_plateau,
    evaluate_hierarchical_convergence,
    extract_pin_cell_feedback,
    fold_full_pin_field_to_quarter,
    map_pin_power_w_to_session,
    normalize_fuel_pellet_flux_2g,
    patch_openmc_materials_xml,
    synthesize_surrogate_fuel_flux_2g,
    unfold_quarter_pin_power_to_full,
)
from pysubchannel.coupling.openmc.builder import (
    OpenMCModelSpec,
    OpenMCPreparedCase,
    prepare_openmc_case,
)
from pysubchannel.io.input_file import SimulationInput
from pysubchannel.io.parallel_launcher import build_mpi_command
from pysubchannel.io.result_store import sanitize_case_stem, save_result_bundle
from pysubchannel.io.runner import BuiltSimulation, build_simulation, export_standard_outputs
from pysubchannel.performance.metrics import evaluate_performance


@dataclass(frozen=True)
class BundleTransportStepResult:
    """Normalized 3D transport output in `(n_z, n_xy, n_xy)` `(z, my, mx)` order."""

    pin_power_raw: NDArray[np.float64]
    pin_power_std: NDArray[np.float64] | None
    z_edges_m: NDArray[np.float64]
    k_eff: float
    k_eff_std: float
    quarter_symmetry: bool = False
    score_used: str = "heating-local"
    flux_th_raw: NDArray[np.float64] | None = None
    flux_th_std: NDArray[np.float64] | None = None
    flux_fast_raw: NDArray[np.float64] | None = None
    flux_fast_std: NDArray[np.float64] | None = None


class BundleOpenMCDriver(Protocol):
    """Protocol for single-file 3D bundle OpenMC transport & depletion drivers."""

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
        boron_ppm: float | None = None,
    ) -> None: ...

    def run_transport(self, iteration: int) -> BundleTransportStepResult: ...

    def run_depletion_step(
        self,
        step_index: int | None,
        *,
        pin_power_full_w: NDArray[np.float64],
        dt_mwd_kghm: float,
        boron_ppm: float | None = None,
    ) -> dict[str, Any]: ...

    def finalize(self) -> None: ...


@dataclass(frozen=True)
class OpenMCWorkflowResult:
    """Consolidated result returned by `run_openmc_workflow`."""

    status: str  # "prepared" | "completed" | "cancelled"
    prepared: OpenMCPreparedCase
    converged: bool = False
    iterations: int = 0
    k_eff: float | None = None
    k_eff_std: float | None = None
    power_conservation_err: float = 0.0
    mass_conservation_err: float = 0.0
    energy_conservation_err: float = 0.0
    burnup_history: tuple[dict[str, Any], ...] = ()
    coupling_history: tuple[dict[str, Any], ...] = ()
    exported_files: dict[str, Path] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
    message: str = ""


def _load_extracted_step(openmc_dir: Path, *, quarter_symmetry: bool) -> BundleTransportStepResult:
    meta = json.loads((openmc_dir / "extracted_meta.json").read_text(encoding="utf-8"))
    with np.load(openmc_dir / "extracted_tallies.npz", allow_pickle=False) as data:
        pin_mean = np.ascontiguousarray(np.asarray(data["pin_mean"], dtype=np.float64))
        pin_std = np.ascontiguousarray(np.asarray(data["pin_std"], dtype=np.float64))
        z_edges_m = np.ascontiguousarray(np.asarray(data["z_edges_m"], dtype=np.float64))
        f_th = np.ascontiguousarray(data["flux_th_raw"], dtype=np.float64) if "flux_th_raw" in data else None
        f_th_s = np.ascontiguousarray(data["flux_th_std"], dtype=np.float64) if "flux_th_std" in data else None
        f_fa = np.ascontiguousarray(data["flux_fast_raw"], dtype=np.float64) if "flux_fast_raw" in data else None
        f_fa_s = np.ascontiguousarray(data["flux_fast_std"], dtype=np.float64) if "flux_fast_std" in data else None
    return BundleTransportStepResult(
        pin_power_raw=pin_mean,
        pin_power_std=pin_std,
        z_edges_m=z_edges_m,
        k_eff=float(meta["k_eff"]),
        k_eff_std=float(meta["k_eff_std"]),
        quarter_symmetry=quarter_symmetry,
        score_used=str(meta.get("score_used", "heating-local")),
        flux_th_raw=f_th,
        flux_th_std=f_th_s,
        flux_fast_raw=f_fa,
        flux_fast_std=f_fa_s,
    )


def _update_boron_in_materials_xml(
    mat_xml: Path,
    cool_material_ids: set[int],
    *,
    boron_ppm: float,
    b10_atom_fraction: float = 0.199,
) -> Path:
    """Update `H1`, `O16`, `B10`, `B11` weight fractions on coolant materials in `materials.xml`."""
    ppm = max(float(boron_ppm), 0.0)
    b10_af = min(max(float(b10_atom_fraction), 0.0), 1.0)
    wf_b = ppm * 1.0e-6
    wf_h2o = 1.0 - wf_b
    mh, mo = 1.00794, 15.9994
    wf_h = wf_h2o * (2.0 * mh) / (2.0 * mh + mo)
    wf_o = wf_h2o * mo / (2.0 * mh + mo)
    mb10, mb11 = 10.012937, 11.009305
    b_denom = b10_af * mb10 + (1.0 - b10_af) * mb11
    target_wo: dict[str, float] = {"H1": wf_h, "O16": wf_o}
    if wf_b > 0.0:
        target_wo["B10"] = wf_b * (b10_af * mb10 / b_denom)
        target_wo["B11"] = wf_b * ((1.0 - b10_af) * mb11 / b_denom)

    tree = ET.parse(mat_xml)
    root = tree.getroot()
    for mat_el in root.findall("material"):
        mid_raw = mat_el.attrib.get("id")
        if mid_raw is None or int(mid_raw) not in cool_material_ids:
            continue
        existing: dict[str, ET.Element] = {}
        for nuc_el in list(mat_el.findall("nuclide")):
            name = nuc_el.attrib.get("name", "")
            if name in ("H1", "O16", "B10", "B11"):
                existing[name] = nuc_el
        for nuc_name in ("B10", "B11"):
            if nuc_name not in target_wo and nuc_name in existing:
                mat_el.remove(existing[nuc_name])
                del existing[nuc_name]
        for nuc_name, wo_val in target_wo.items():
            el = existing.get(nuc_name)
            if el is None:
                el = ET.SubElement(mat_el, "nuclide")
                el.attrib["name"] = nuc_name
            el.attrib.pop("ao", None)
            el.attrib["wo"] = f"{wo_val:.12e}"
    tree.write(mat_xml, encoding="utf-8", xml_declaration=True)
    return mat_xml


def _patch_bundle_materials_xml(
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
    t_bounds_k: tuple[float, float] = (300.0, 2500.0),
    boron_ppm: float | None = None,
    b10_atom_fraction: float = 0.199,
) -> Path:
    t_lo, t_hi = float(t_bounds_k[0]), float(t_bounds_k[1])
    fuel_ids = mat_map["fuel_ids"]
    cool_ids = mat_map["cool_ids"]
    nz = len(fuel_ids)
    nxy = len(fuel_ids[0])
    tf = np.clip(np.asarray(t_fuel_eff_k, dtype=np.float64), t_lo, t_hi)
    tc = np.clip(np.asarray(t_cool_k, dtype=np.float64), t_lo, t_hi)
    rc_gcc = np.maximum(np.asarray(rho_cool_kg_m3, dtype=np.float64) * 1.0e-3, 1.0e-4)

    rho_map: dict[int, float] = {}
    temp_map: dict[int, float] = {}
    cool_id_set: set[int] = set()
    for k in range(nz):
        for my in range(nxy):
            for mx in range(nxy):
                fid = int(fuel_ids[k][my][mx])
                cid = int(cool_ids[k][my][mx])
                if fid > 0:
                    temp_map[fid] = float(tf[k, my, mx])
                if cid > 0:
                    temp_map[cid] = float(tc[k, my, mx])
                    rho_map[cid] = float(rc_gcc[k, my, mx])
                    cool_id_set.add(cid)

    bot_id = int(mat_map["bottom_reflector_id"])
    top_id = int(mat_map["top_reflector_id"])
    cool_id_set.add(bot_id)
    cool_id_set.add(top_id)
    temp_map[bot_id] = float(np.clip(t_cool_inlet_k, t_lo, t_hi))
    rho_map[bot_id] = float(max(rho_cool_inlet_kg_m3 * 1.0e-3, 1.0e-4))
    temp_map[top_id] = float(np.clip(t_cool_outlet_k, t_lo, t_hi))
    rho_map[top_id] = float(max(rho_cool_outlet_kg_m3 * 1.0e-3, 1.0e-4))
    if "outer_coolant_id" in mat_map:
        oid = int(mat_map["outer_coolant_id"])
        cool_id_set.add(oid)
        temp_map[oid] = float(np.clip(np.mean(tc), t_lo, t_hi))
        rho_map[oid] = float(np.mean(rc_gcc))
    out = patch_openmc_materials_xml(mat_xml, rho_map, temp_map)
    if boron_ppm is not None:
        _update_boron_in_materials_xml(
            out,
            cool_id_set,
            boron_ppm=float(boron_ppm),
            b10_atom_fraction=float(b10_atom_fraction),
        )
    return out


def build_openmc_native_command(
    *,
    threads: int | None,
    mpi_config: MPIParallelConfig | None,
    env: dict[str, str],
) -> tuple[list[str], dict[str, str]]:
    """Build native `openmc` command (standalone or hybrid OpenMPI `mpirun -np R openmc -s T`)."""
    base_cmd = ["openmc"]
    if threads is not None:
        base_cmd.extend(["-s", str(int(threads))])
        env["OMP_NUM_THREADS"] = str(int(threads))

    if mpi_config is not None:
        eff_ranks = int(mpi_config.openmc_ranks if mpi_config.openmc_ranks is not None else mpi_config.ranks)
        use_mpi = bool(mpi_config.openmc_mpi or (mpi_config.enabled and eff_ranks > 1))
        if use_mpi and eff_ranks > 1:
            extra_env: dict[str, str] = {}
            if "OPENMC_CROSS_SECTIONS" in env:
                extra_env["OPENMC_CROSS_SECTIONS"] = env["OPENMC_CROSS_SECTIONS"]
            cmd, mpi_env = build_mpi_command(
                base_cmd,
                mpi_config,
                ranks=eff_ranks,
                threads_per_rank=threads,
                env_overrides=extra_env,
            )
            merged_env = dict(env)
            merged_env.update(mpi_env)
            return cmd, merged_env
    return base_cmd, env


def build_openmc_docker_command(
    base_docker_cmd: list[str],
    docker_image: str,
    *,
    threads: int | None,
    mpi_config: MPIParallelConfig | None,
) -> list[str]:
    """Build Docker OpenMC command (standalone or in-container `mpirun --allow-run-as-root`)."""
    cmd = list(base_docker_cmd)
    if threads is not None:
        cmd.extend(["-e", f"OMP_NUM_THREADS={int(threads)}"])
    cmd.append(docker_image)

    if mpi_config is not None:
        eff_ranks = int(mpi_config.openmc_ranks if mpi_config.openmc_ranks is not None else mpi_config.ranks)
        use_mpi = bool(mpi_config.openmc_mpi or (mpi_config.enabled and eff_ranks > 1))
        if use_mpi and eff_ranks > 1:
            cmd.extend(["mpirun", "--allow-run-as-root", "-np", str(eff_ranks)])
            if mpi_config.map_by:
                cmd.extend(["--map-by", str(mpi_config.map_by)])
            if mpi_config.bind_to:
                cmd.extend(["--bind-to", str(mpi_config.bind_to)])
            if mpi_config.oversubscribe:
                cmd.append("--oversubscribe")
            for ea in mpi_config.extra_args:
                cmd.append(str(ea))

    cmd.append("openmc")
    if threads is not None:
        cmd.extend(["-s", str(int(threads))])
    return cmd


class _SubprocessBundleDriverBase:
    """Shared XML patching / cleanup helper for Native and Docker bundle drivers."""

    def __init__(
        self,
        openmc_dir: Path,
        spec: OpenMCModelSpec,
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
        boron_ppm: float | None = None,
    ) -> None:
        _patch_bundle_materials_xml(
            self.openmc_dir / "materials.xml",
            self._mat_map,
            t_fuel_eff_k=t_fuel_eff_k,
            t_cool_k=t_cool_k,
            rho_cool_kg_m3=rho_cool_kg_m3,
            t_cool_inlet_k=t_cool_inlet_k,
            rho_cool_inlet_kg_m3=rho_cool_inlet_kg_m3,
            t_cool_outlet_k=t_cool_outlet_k,
            rho_cool_outlet_kg_m3=rho_cool_outlet_kg_m3,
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
                raise InterruptedError("OpenMC execution cancelled by user.")
            time.sleep(0.1)
        return int(proc.returncode)

    def finalize(self) -> None:
        return None


class NativeOpenMCBundleDriver(_SubprocessBundleDriverBase):
    """Runs locally installed `openmc` executable + `extract_statepoint.py`."""

    def run_transport(self, iteration: int) -> BundleTransportStepResult:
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
            raise RuntimeError(f"Native OpenMC failed with exit code {rc}.")
        rc2 = self._exec([sys.executable, "extract_statepoint.py"], env=env)
        if rc2 != 0:
            raise RuntimeError(f"extract_statepoint.py failed with exit code {rc2}.")
        return _load_extracted_step(self.openmc_dir, quarter_symmetry=self.spec.quarter_symmetry)

    def run_depletion_step(
        self,
        step_index: int | None,
        *,
        pin_power_full_w: NDArray[np.float64],
        dt_mwd_kghm: float,
        boron_ppm: float | None = None,
    ) -> dict[str, Any]:
        del pin_power_full_w, dt_mwd_kghm, boron_ppm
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
            raise RuntimeError(f"Native step_depletion.py failed with exit code {rc}.")
        return dict(json.loads((self.openmc_dir / "burnup_step.json").read_text(encoding="utf-8")))


class DockerOpenMCBundleDriver(_SubprocessBundleDriverBase):
    """Runs OpenMC inside a Docker container (zero host `openmc`/`h5py` required)."""

    def __init__(
        self,
        openmc_dir: Path,
        spec: OpenMCModelSpec,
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

    def run_transport(self, iteration: int) -> BundleTransportStepResult:
        self._cleanup(iteration)
        omc_cmd = build_openmc_docker_command(
            self._base_docker_cmd(),
            self.docker_image,
            threads=self.threads,
            mpi_config=self.mpi_config,
        )
        rc = self._exec(omc_cmd)
        if rc != 0:
            raise RuntimeError(f"Docker OpenMC failed with exit code {rc}.")
        ext_cmd = [*self._base_docker_cmd(), self.docker_image, "python3", "extract_statepoint.py"]
        rc2 = self._exec(ext_cmd)
        if rc2 != 0:
            raise RuntimeError(f"Docker extract_statepoint.py failed with exit code {rc2}.")
        return _load_extracted_step(self.openmc_dir, quarter_symmetry=self.spec.quarter_symmetry)

    def run_depletion_step(
        self,
        step_index: int | None,
        *,
        pin_power_full_w: NDArray[np.float64],
        dt_mwd_kghm: float,
        boron_ppm: float | None = None,
    ) -> dict[str, Any]:
        del pin_power_full_w, dt_mwd_kghm, boron_ppm
        cmd = [*self._base_docker_cmd(), self.docker_image, "python3", "step_depletion.py"]
        if step_index is None:
            cmd.append("--all-steps")
        else:
            cmd.extend(["--step-index", str(int(step_index))])
        if self.spec.chain_file:
            cmd.extend(["--chain-file", f"/chain_data/{Path(self.spec.chain_file).name}"])
        rc = self._exec(cmd)
        if rc != 0:
            raise RuntimeError(f"Docker step_depletion.py failed with exit code {rc}.")
        return dict(json.loads((self.openmc_dir / "burnup_step.json").read_text(encoding="utf-8")))


class OpenMCLibBundleDriver:
    """In-memory `openmc.lib` driver (strictly lazy import)."""

    def __init__(self, openmc_dir: Path, spec: OpenMCModelSpec) -> None:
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
        boron_ppm: float | None = None,
    ) -> None:
        del t_fuel_eff_k, t_cool_k, t_cool_inlet_k, rho_cool_inlet_kg_m3, t_cool_outlet_k, rho_cool_outlet_kg_m3, boron_ppm
        lib = self._require_lib()
        cool_ids = self._mat_map["cool_ids"]
        rc_gcc = np.maximum(np.asarray(rho_cool_kg_m3, dtype=np.float64) * 1.0e-3, 1.0e-4)
        for k, plane in enumerate(cool_ids):
            for my, row in enumerate(plane):
                for mx, cid in enumerate(row):
                    if int(cid) > 0:
                        lib.materials[int(cid)].set_density("g/cm3", float(rc_gcc[k, my, mx]))

    def run_transport(self, iteration: int) -> BundleTransportStepResult:
        del iteration
        lib = self._require_lib()
        lib.run()
        k_val, k_std = lib.keff()
        tid = int(self._mat_map["pin_power_tally_id"])
        t = lib.tallies[tid]
        nz, nxy = int(self._mat_map["n_axial"]), int(self._mat_map["n_xy"])
        mean = np.ascontiguousarray(np.asarray(t.mean, dtype=np.float64).ravel()[: nz * nxy * nxy].reshape((nz, nxy, nxy)))
        std = np.ascontiguousarray(np.asarray(t.std_dev, dtype=np.float64).ravel()[: nz * nxy * nxy].reshape((nz, nxy, nxy)))
        return BundleTransportStepResult(
            pin_power_raw=mean,
            pin_power_std=std,
            z_edges_m=np.asarray(self._mat_map["z_edges_active_m"], dtype=np.float64),
            k_eff=float(k_val),
            k_eff_std=float(k_std),
            quarter_symmetry=bool(self._mat_map.get("quarter_symmetry", False)),
            score_used=self.spec.power_score,
        )

    def run_depletion_step(
        self,
        step_index: int | None,
        *,
        pin_power_full_w: NDArray[np.float64],
        dt_mwd_kghm: float,
        boron_ppm: float | None = None,
    ) -> dict[str, Any]:
        del step_index, pin_power_full_w, dt_mwd_kghm, boron_ppm
        raise NotImplementedError("In-memory openmc.lib depletion is not yet supported; use native or docker.")

    def finalize(self) -> None:
        if self._lib is not None:
            self._lib.finalize()
            self._lib = None


class SurrogateBundleDriver:
    """Generic 3D pin-by-pin surrogate matching any `OpenMCModelSpec` (full or quarter)."""

    def __init__(
        self,
        spec: OpenMCModelSpec,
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
        enr_full = np.asarray(spec.pin_enrichment_full, dtype=np.float64)
        self._enr_full = enr_full
        self._gt_full = enr_full <= 0.0
        self._center = spec.n_rods // 2
        if spec.quarter_symmetry:
            self._enr_m = enr_full[self._center :, self._center :]
        else:
            self._enr_m = enr_full
        self._t_fuel: NDArray[np.float64] = np.full(
            (spec.n_axial, spec.n_xy, spec.n_xy), spec.t_fuel_init_k, dtype=np.float64
        )
        self._rho_cool: NDArray[np.float64] = np.full(
            (spec.n_axial, spec.n_xy, spec.n_xy), spec.rho_cool_init_g_cm3 * 1.0e3, dtype=np.float64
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
        boron_ppm: float | None = None,
    ) -> None:
        del t_cool_k, t_cool_inlet_k, rho_cool_inlet_kg_m3, t_cool_outlet_k, rho_cool_outlet_kg_m3
        self._t_fuel = np.asarray(t_fuel_eff_k, dtype=np.float64).copy()
        self._rho_cool = np.asarray(rho_cool_kg_m3, dtype=np.float64).copy()
        if boron_ppm is not None:
            self._boron_ppm = float(boron_ppm)

    def run_transport(self, iteration: int) -> BundleTransportStepResult:
        del iteration
        rho_ax = np.mean(self._rho_cool, axis=(1, 2))
        rho_mean = max(float(np.mean(rho_ax)), 1.0)
        base_ax = np.maximum(np.sin(math.pi * self._u_z), 0.08)
        tilt = np.power(np.clip(rho_ax / rho_mean, 0.3, 2.5), 0.45)

        # Spacer grid local flux depression (~2%)
        grid_dip = np.ones(self.spec.n_axial, dtype=np.float64)
        z_act_bot = self.spec.z_edges_active_cm[0]
        zc_cm = z_act_bot + 0.5 * (self._z_edges[:-1] + self._z_edges[1:]) * 1.0e2
        for g in self.spec.spacer_grids:
            if not g.out_of_core:
                inside = (zc_cm >= g.z_bot_cm) & (zc_cm <= g.z_top_cm)
                grid_dip[inside] *= 0.98

        rad = np.where(self._enr_m > 0.0, np.power(self._enr_m / max(float(np.mean(self._enr_m[self._enr_m > 0.0])), 0.1), 0.85), 0.0)
        if self.spec.quarter_symmetry:
            rad = rad.copy()
            rad[0, :] *= 0.5
            rad[:, 0] *= 0.5

        p_3d = (base_ax * tilt * grid_dip * self._dz)[:, None, None] * rad[None, :, :]
        p_3d *= np.power(np.clip(self._rho_cool / rho_mean, 0.3, 2.0), 0.12)
        p_tot = float(np.sum(p_3d))
        if p_tot <= 0.0:
            raise ValueError("Surrogate power distribution sum is zero.")
        p_w = p_3d * (self.spec.model_power_w / p_tot)

        src_rate = 1.0e17
        raw_ev = p_w / (EV_TO_JOULE * src_rate)
        if self.mc_noise_rel > 0.0:
            std_ev = raw_ev * self.mc_noise_rel
            raw_ev = np.where(raw_ev > 0.0, np.maximum(raw_ev + self._rng.normal(0.0, std_ev), 1.0e-30), 0.0)
        else:
            std_ev = np.zeros_like(raw_ev)

        # Physics-inspired criticality: enrichment + Doppler + moderator density + boron + burnup
        enr_avg = float(np.mean(self._enr_full[~self._gt_full])) if np.any(~self._gt_full) else 3.1
        d_tf = float(np.mean(self._t_fuel)) - self.spec.t_fuel_init_k
        d_rho = float(np.mean(self._rho_cool)) - self.spec.rho_cool_init_g_cm3 * 1.0e3
        k_eff = (
            1.155
            + 0.045 * (enr_avg - 3.1)
            - 2.8e-5 * d_tf
            + 1.6e-4 * d_rho
            - 9.5e-5 * (self._boron_ppm - 1000.0)
            - 0.0085 * self._burnup_mwd_kg
        )
        k_std = max(1.0e-5, self.mc_noise_rel * 0.005)
        if self.mc_noise_rel > 0.0:
            k_eff += float(self._rng.normal(0.0, k_std))

        # Synthetic 2G UO2 pellet flux [cm/src] consistent with normalize_fuel_pellet_flux_2g
        p_full_est = (
            unfold_quarter_pin_power_to_full(p_w, half_pin_boundary=True)
            if self.spec.quarter_symmetry
            else p_w
        )
        rho_full_est = (
            unfold_quarter_pin_power_to_full(self._rho_cool, half_pin_boundary=False)
            if self.spec.quarter_symmetry
            else self._rho_cool
        )
        flux_2g = synthesize_surrogate_fuel_flux_2g(
            p_full_est,
            rho_full_est,
            self.spec.r_fuel_cm * 1.0e-2,
            self._dz,
            guide_tube_mask=self._gt_full,
            enrichment_wt_pct=self._enr_full,
            energy_cutoff_ev=self.spec.energy_cutoff_ev,
        )
        if self.spec.quarter_symmetry:
            th_m = flux_2g.flux_thermal_n_m2_s[:, self._center :, self._center :]
            fa_m = flux_2g.flux_fast_n_m2_s[:, self._center :, self._center :]
        else:
            th_m = flux_2g.flux_thermal_n_m2_s
            fa_m = flux_2g.flux_fast_n_m2_s
        vols_m3 = np.asarray(self.spec.fuel_volumes_cm3, dtype=np.float64) * 1.0e-6
        s_model = self.spec.model_power_w / max(float(np.sum(raw_ev)) * EV_TO_JOULE, 1.0e-30)
        # Convert SI n/(m^2*s) back to track-length integral cm/src
        th_cm = th_m * vols_m3 * 100.0 / max(s_model, 1.0e-30)
        fa_cm = fa_m * vols_m3 * 100.0 / max(s_model, 1.0e-30)

        return BundleTransportStepResult(
            pin_power_raw=np.ascontiguousarray(raw_ev, dtype=np.float64),
            pin_power_std=np.ascontiguousarray(std_ev, dtype=np.float64),
            z_edges_m=self._z_edges.copy(),
            k_eff=float(k_eff),
            k_eff_std=float(k_std),
            quarter_symmetry=self.spec.quarter_symmetry,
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
        pin_power_full_w: NDArray[np.float64],
        dt_mwd_kghm: float,
        boron_ppm: float | None = None,
    ) -> dict[str, Any]:
        del pin_power_full_w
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


def _convert_step_to_full_power_w(
    step: BundleTransportStepResult,
    target_total_power_w: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    raw = np.maximum(np.asarray(step.pin_power_raw, dtype=np.float64), 0.0)
    std = np.maximum(np.asarray(step.pin_power_std, dtype=np.float64), 0.0) if step.pin_power_std is not None else None
    p_full_raw = (
        unfold_quarter_pin_power_to_full(raw, half_pin_boundary=True)
        if step.quarter_symmetry
        else raw
    )
    p_full_std = (
        unfold_quarter_pin_power_to_full(std, half_pin_boundary=True)
        if (std is not None and step.quarter_symmetry)
        else std
    )
    tot = float(np.sum(p_full_raw))
    if tot <= 0.0:
        raise ValueError("OpenMC pin power tally sum is zero.")
    scale = float(target_total_power_w) / tot
    return p_full_raw * scale, (p_full_std * scale if p_full_std is not None else None)


def _timestep_to_mwd_kghm(dt_val: float, units: str, spec: OpenMCModelSpec) -> float:
    u = units.strip().lower()
    if u in ("mwd/kg", "mwd/kgu", "mwd/kghm"):
        return float(dt_val)
    total_hm_kg = float(np.sum(np.asarray(spec.heavy_metal_mass_g, dtype=np.float64))) * 1.0e-3
    if total_hm_kg <= 0.0:
        return float(dt_val)
    sec_mult = {"d": 86400.0, "h": 3600.0, "s": 1.0}.get(u, 86400.0)
    energy_j = spec.model_power_w * float(dt_val) * sec_mult
    return energy_j / (total_hm_kg * BURNUP_J_PER_MWD_KG)


def _build_rod_vtk_neutronics(
    p_full_w: NDArray[np.float64],
    flux_2g: FuelFlux2GResult | None,
    burnup_j_kg: NDArray[np.float64] | None,
    n_z: int,
    n_rods: int,
) -> dict[str, NDArray[np.float64]]:
    n_tot = n_rods * n_rods
    data: dict[str, NDArray[np.float64]] = {
        "pin_power_w": np.ascontiguousarray(p_full_w.reshape((n_z, n_tot)), dtype=np.float64)
    }
    if flux_2g is not None:
        data["flux_thermal_n_m2_s"] = np.ascontiguousarray(
            flux_2g.flux_thermal_n_m2_s.reshape((n_z, n_tot)), dtype=np.float64
        )
        data["flux_fast_n_m2_s"] = np.ascontiguousarray(
            flux_2g.flux_fast_n_m2_s.reshape((n_z, n_tot)), dtype=np.float64
        )
        data["fast_to_thermal_ratio"] = np.ascontiguousarray(
            flux_2g.fast_to_thermal_ratio.reshape((n_z, n_tot)), dtype=np.float64
        )
    if burnup_j_kg is not None:
        data["burnup_mwd_kghm"] = np.ascontiguousarray(
            (burnup_j_kg / BURNUP_J_PER_MWD_KG).reshape((n_z, n_tot)), dtype=np.float64
        )
    return data


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _create_driver(
    prepared: OpenMCPreparedCase,
    *,
    sim: SimulationInput,
    threads: int | None,
    docker_image: str,
    cancel_event: threading.Event | None,
    driver_override: BundleOpenMCDriver | None,
    mpi_config: MPIParallelConfig | None = None,
) -> BundleOpenMCDriver:
    if driver_override is not None:
        return driver_override
    cp = sim.coupling
    eff_mpi = mpi_config if mpi_config is not None else sim.parallel.mpi
    bk = prepared.backend_resolved
    if bk == "surrogate":
        return SurrogateBundleDriver(
            prepared.spec,
            mc_noise_rel=(cp.openmc_mc_noise_rel if cp is not None else 0.0),
            seed=(sim.neutronics.seed if sim.neutronics and sim.neutronics.seed is not None else 42),
        )
    if bk == "docker":
        return DockerOpenMCBundleDriver(
            prepared.openmc_dir,
            prepared.spec,
            docker_image=docker_image,
            threads=threads,
            mpi_config=eff_mpi,
            keep_statepoints=(cp.openmc_keep_statepoints if cp is not None else False),
            cancel_event=cancel_event,
        )
    if bk == "native":
        return NativeOpenMCBundleDriver(
            prepared.openmc_dir,
            prepared.spec,
            threads=threads,
            mpi_config=eff_mpi,
            keep_statepoints=(cp.openmc_keep_statepoints if cp is not None else False),
            cancel_event=cancel_event,
        )
    if bk == "lib":
        return OpenMCLibBundleDriver(prepared.openmc_dir, prepared.spec)
    raise CouplingDependencyError(
        "No OpenMC backend available (neither native `openmc` nor `docker` found). "
        "Scripts were prepared cleanly in "
        f"'{prepared.openmc_dir}'. Install OpenMC/Docker or pass `--backend surrogate`."
    )


def _run_coupled_inner_loop(
    *,
    built: BuiltSimulation,
    spec: OpenMCModelSpec,
    driver: BundleOpenMCDriver,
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
    FuelFlux2GResult | None,
    float,
    float,
    float,
    float,
    float,
    dict[str, float],
]:
    cp = sim.coupling
    sess = built.session
    n_rods = spec.n_rods
    n_z_th = int(sess.geom.n_z)
    gt_mask = sess.guide_tube_mask
    active_mask = ~gt_mask if gt_mask is not None else None
    target_p_w = spec.total_power_w
    scheme = cp.relaxation_scheme if cp is not None else "picard"
    omega = cp.relaxation_omega if cp is not None else 0.5
    relaxer = FieldRelaxer(RelaxationConfig(scheme=scheme, omega=omega))
    doppler_formula = cp.openmc_doppler_formula if cp is not None else "arnold_dannels"
    conv_mode = cp.openmc_convergence_mode if cp is not None else "hierarchical"
    tol_p = cp.openmc_tol_power if cp is not None else 1.0e-3
    tol_tf = cp.openmc_tol_t_fuel_k if cp is not None else 0.5
    tol_tc = cp.openmc_tol_rms_t_cool_k if cp is not None else 0.1
    tol_rho = cp.openmc_tol_rho_kg_m3 if cp is not None else 0.5
    tol_k_pcm = cp.openmc_tol_keff_pcm if cp is not None else 5.0
    use_mc_sig = cp.openmc_use_mc_sigma if cp is not None else True
    plat_en = cp.openmc_plateau_enabled if cp is not None else True
    plat_win = cp.openmc_plateau_window if cp is not None else 3

    history: list[dict[str, Any]] = []
    rms_s_hist: list[float] = []
    rms_tf_hist: list[float] = []
    rms_tc_hist: list[float] = []

    p_prev: NDArray[np.float64] | None = None
    tf_prev: NDArray[np.float64] | None = None
    tc_prev: NDArray[np.float64] | None = None
    rho_prev: NDArray[np.float64] | None = None
    k_prev: float | None = None
    last_k = 0.0
    last_k_std = 0.0
    last_p_err = 0.0
    last_m_err = 0.0
    last_e_err = 0.0
    last_metrics: dict[str, float] = {}
    last_p_full: NDArray[np.float64] = np.zeros((n_z_th, n_rods, n_rods), dtype=np.float64)
    last_flux_2g: FuelFlux2GResult | None = None
    converged = False

    for it in range(1, max_iter + 1):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Coupled OpenMC run cancelled by user.")
        if progress_callback is not None:
            progress_callback(
                {
                    "type": "progress",
                    "phase": "openmc",
                    "iteration": it,
                    "max_iterations": max_iter,
                    "burnup_step": burnup_step_idx,
                    "message": f"Running OpenMC transport (iter {it}/{max_iter})...",
                }
            )
        step = driver.run_transport(it)
        p_full_raw, p_full_std = _convert_step_to_full_power_w(step, target_p_w)

        if p_prev is None:
            p_eff = p_full_raw
            omega_used = 1.0
        else:
            p_eff, omega_used, _ = relaxer.update(p_prev, p_full_raw)

        _, p_err = map_pin_power_w_to_session(
            sess,
            p_eff,
            z_edges_openmc_m=step.z_edges_m,
            renormalize_active_pins=True,
        )
        last_p_err = float(p_err)
        last_p_full = np.ascontiguousarray(sess._q_rod * sess.geom.dz[:, None, None], dtype=np.float64) if sess._q_rod is not None else p_eff

        if step.flux_th_raw is not None and step.flux_fast_raw is not None:
            last_flux_2g = normalize_fuel_pellet_flux_2g(
                step.flux_th_raw,
                step.flux_fast_raw,
                step.pin_power_raw,
                total_power_w=target_p_w,
                r_fuel_m=spec.r_fuel_cm * 1.0e-2,
                dz_m=np.diff(step.z_edges_m),
                quarter_symmetry=step.quarter_symmetry,
                flux_th_std_cm_src=step.flux_th_std,
                flux_fast_std_cm_src=step.flux_fast_std,
                guide_tube_mask_full=gt_mask,
                energy_cutoff_ev=spec.energy_cutoff_ev,
            )

        last_metrics = dict(sess.solve(dt=None))
        last_m_err = float(last_metrics.get("mass_balance_error", 0.0))
        last_e_err = float(last_metrics.get("energy_balance_error", 0.0))
        fb = extract_pin_cell_feedback(sess, doppler_formula=doppler_formula)

        if spec.quarter_symmetry:
            tf_drv = fold_full_pin_field_to_quarter(fb.t_fuel_eff_k)
            tc_drv = fold_full_pin_field_to_quarter(fb.t_cool_k)
            rc_drv = fold_full_pin_field_to_quarter(fb.rho_cool_kg_m3)
        else:
            tf_drv = fb.t_fuel_eff_k
            tc_drv = fb.t_cool_k
            rc_drv = fb.rho_cool_kg_m3

        driver.update_materials(
            tf_drv,
            tc_drv,
            rc_drv,
            t_cool_inlet_k=fb.t_cool_inlet_k,
            rho_cool_inlet_kg_m3=fb.rho_cool_inlet_kg_m3,
            t_cool_outlet_k=fb.t_cool_outlet_k,
            rho_cool_outlet_kg_m3=fb.rho_cool_outlet_kg_m3,
            boron_ppm=boron_ppm,
        )

        last_k = float(step.k_eff)
        last_k_std = float(step.k_eff_std)
        t_fuel_cl_max = (
            float(np.max(sess.fuel_state.t_fuel_centerline[:, ~gt_mask.ravel()]))
            if (sess.fuel_state is not None and gt_mask is not None and np.any(~gt_mask))
            else (float(np.max(sess.fuel_state.t_fuel_centerline)) if sess.fuel_state is not None else float(np.max(fb.t_fuel_eff_k)))
        )

        conv_flag = False
        d_keff_pcm = abs(last_k - k_prev) * 1.0e5 if k_prev is not None else math.inf
        rms_s = math.inf
        rms_tf = math.inf
        rms_tc = math.inf
        rms_rho = math.inf
        plateau_ok = False

        if it >= 2 and p_prev is not None and tf_prev is not None and tc_prev is not None and rho_prev is not None and k_prev is not None:
            if conv_mode == "hierarchical":
                rep = evaluate_hierarchical_convergence(
                    p_curr_w=p_eff,
                    p_prev_w=p_prev,
                    p_std_w=p_full_std,
                    t_fuel_curr=fb.t_fuel_eff_k,
                    t_fuel_prev=tf_prev,
                    t_cool_curr=fb.t_cool_k,
                    t_cool_prev=tc_prev,
                    rho_curr=fb.rho_cool_kg_m3,
                    rho_prev=rho_prev,
                    k_eff_curr=last_k,
                    k_eff_prev=k_prev,
                    k_eff_std=last_k_std,
                    tol_keff_pcm=tol_k_pcm,
                    tol_rms_s=tol_p,
                    tol_rms_t_fuel_k=tol_tf,
                    tol_rms_t_cool_k=tol_tc,
                    tol_rms_rho_kg_m3=tol_rho,
                    use_mc_noise_floor=use_mc_sig,
                    active_mask=active_mask,
                )
                rms_s_hist.append(rep.rms_s)
                rms_tf_hist.append(rep.rms_t_fuel_k)
                rms_tc_hist.append(rep.rms_t_cool_k)
                if plat_en:
                    plateau_ok = detect_convergence_plateau(
                        rms_s_hist, rms_tf_hist, rms_tc_hist, window=plat_win
                    )
                conv_flag = bool(rep.converged or (rep.tier1_ok and plateau_ok))
                rms_s, rms_tf, rms_tc, rms_rho = rep.rms_s, rep.rms_t_fuel_k, rep.rms_t_cool_k, rep.rms_rho_kg_m3
                d_keff_pcm = rep.delta_keff_pcm
            else:
                rms_s = float(np.linalg.norm((p_eff - p_prev).ravel()) / max(float(np.linalg.norm(p_eff.ravel())), 1.0e-30))
                rms_tf = float(np.max(np.abs(fb.t_fuel_eff_k - tf_prev)))
                rms_tc = float(np.max(np.abs(fb.t_cool_k - tc_prev)))
                rms_rho = float(np.max(np.abs(fb.rho_cool_kg_m3 - rho_prev)))
                conv_flag = bool(
                    rms_s <= tol_p and rms_tf <= tol_tf and rms_rho <= tol_rho and d_keff_pcm <= tol_k_pcm
                )

        rec: dict[str, Any] = {
            "iteration": it,
            "burnup_step": burnup_step_idx if burnup_step_idx is not None else 0,
            "k_eff": last_k,
            "k_eff_std": last_k_std,
            "delta_keff_pcm": d_keff_pcm if math.isfinite(d_keff_pcm) else None,
            "residual": rms_s if math.isfinite(rms_s) else None,
            "rms_s": rms_s if math.isfinite(rms_s) else None,
            "rms_t_fuel_k": rms_tf if math.isfinite(rms_tf) else None,
            "rms_t_cool_k": rms_tc if math.isfinite(rms_tc) else None,
            "rms_rho_kg_m3": rms_rho if math.isfinite(rms_rho) else None,
            "omega": float(omega_used),
            "t_fuel_cl_max_k": t_fuel_cl_max,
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
                        f"Iter {it}/{max_iter}: k_eff={last_k:.5f}±{last_k_std:.5f}, "
                        f"T_f,max={t_fuel_cl_max:.1f} K"
                    ),
                }
            )

        p_prev = p_eff.copy()
        tf_prev = fb.t_fuel_eff_k.copy()
        tc_prev = fb.t_cool_k.copy()
        rho_prev = fb.rho_cool_kg_m3.copy()
        k_prev = last_k

        if conv_flag:
            converged = True
            break

    return (
        converged,
        history,
        last_p_full,
        last_flux_2g,
        last_k,
        last_k_std,
        last_p_err,
        last_m_err,
        last_e_err,
        last_metrics,
    )


def run_openmc_workflow(
    sim: SimulationInput,
    *,
    run_immediately: bool | None = None,
    run_mode: str | None = None,
    backend: str | None = None,
    workdir: str | Path | None = None,
    output_dir: str | Path | None = None,
    nuclear_data: str | Path | None = None,
    docker_image: str | None = None,
    threads: int | None = None,
    mpi_config: MPIParallelConfig | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
    driver_override: Any | None = None,
    prep_runner_fn: Callable[[list[str], Path], int] | None = None,
) -> OpenMCWorkflowResult:
    """Prepare OpenMC input files from a single YAML and optionally run the coupled workflow."""
    t0 = time.perf_counter()
    cp = sim.coupling
    built = build_simulation(sim)

    # Optional bypass flow fraction (e.g., VERA P6 NECP-X sensitivity)
    bypass_frac = float(cp.openmc_bypass_fraction) if cp is not None else 0.0
    if bypass_frac > 0.0 and built.m_in_base is not None and built.h_in_base is not None:
        m_scaled = built.m_in_base * (1.0 - bypass_frac)
        built.session.set_inlet_bc(m_scaled, built.h_in_base, built.p_out_base)

    eff_docker_img = docker_image or (cp.openmc_docker_image if cp is not None else "openmc/openmc:latest")
    prepared = prepare_openmc_case(
        sim,
        built=built,
        output_dir=output_dir,
        workdir=workdir,
        backend_override=backend,
        nuclear_data_override=nuclear_data,
        docker_image_override=eff_docker_img,
        runner_fn=prep_runner_fn,
    )
    if progress_callback is not None:
        progress_callback(
            {
                "type": "progress",
                "phase": "prepare",
                "message": prepared.message,
                "openmc_dir": str(prepared.openmc_dir),
                "xml_generated": prepared.xml_generated,
            }
        )

    eff_run_imm = (
        bool(run_immediately)
        if run_immediately is not None
        else (bool(cp.openmc_run_immediately) if cp is not None else False)
    )
    eff_run_mode = (run_mode or (cp.openmc_run_mode if cp is not None else "coupled")).strip().lower()
    if eff_run_mode not in ("coupled", "isothermal"):
        raise ValueError(f"Invalid run_mode: '{eff_run_mode}'. Use 'coupled' or 'isothermal'.")

    if not eff_run_imm:
        manifest_path = prepared.result_dir / "openmc_prepare_manifest.json"
        manifest_payload = {
            "case_name": prepared.case_name,
            "status": "prepared",
            "xml_generated": prepared.xml_generated,
            "backend_requested": prepared.backend_requested,
            "backend_resolved": prepared.backend_resolved,
            "openmc_dir": str(prepared.openmc_dir),
            "generated_files": [str(p) for p in prepared.generated_files],
            "message": prepared.message,
        }
        manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
        return OpenMCWorkflowResult(
            status="prepared",
            prepared=prepared,
            exported_files={"prepare_manifest": manifest_path},
            summary=manifest_payload,
            message=prepared.message,
        )

    # Ensure backend is runnable
    if driver_override is None and prepared.backend_resolved == "none":
        # Check if user explicitly requested fallback; otherwise fail cleanly with guidance
        raise CouplingDependencyError(
            "Cannot run immediately: neither native `openmc` nor `docker` is available. "
            f"Prepared scripts remain in '{prepared.openmc_dir}'. "
            "Pass `--backend surrogate` to test without OpenMC binaries."
        )
    if (
        driver_override is None
        and prepared.backend_resolved in ("native", "docker")
        and not prepared.xml_generated
        and not (prepared.openmc_dir / "material_map.json").is_file()
    ):
        raise FileNotFoundError(
            f"OpenMC XML files were not materialized in '{prepared.openmc_dir}'. {prepared.message}"
        )

    if sim.mode == "core":
        from pysubchannel.coupling.openmc.core_runner import run_openmc_core_workflow

        core_res: OpenMCWorkflowResult = run_openmc_core_workflow(
            sim,
            built,
            prepared,
            t0=t0,
            eff_run_mode=eff_run_mode,
            eff_docker_img=eff_docker_img,
            threads=threads,
            mpi_config=mpi_config,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
            driver_override=driver_override,
        )
        return core_res

    driver = _create_driver(
        prepared,
        sim=sim,
        threads=threads,
        docker_image=eff_docker_img,
        cancel_event=cancel_event,
        driver_override=driver_override,
        mpi_config=mpi_config,
    )
    spec = prepared.spec
    sess = built.session
    res_dir = prepared.result_dir
    res_dir.mkdir(parents=True, exist_ok=True)
    max_iter = cp.openmc_max_iterations if cp is not None else 20

    all_coupling_hist: list[dict[str, Any]] = []
    burnup_hist: list[dict[str, Any]] = []
    last_p_full: NDArray[np.float64] = np.zeros((sess.geom.n_z, spec.n_rods, spec.n_rods), dtype=np.float64)
    last_flux_2g: FuelFlux2GResult | None = None
    burnup_arr_j_kg: NDArray[np.float64] | None = None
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
            last_p_full, _ = _convert_step_to_full_power_w(step, spec.total_power_w)
            _, last_p_err = map_pin_power_w_to_session(
                sess, last_p_full, z_edges_openmc_m=step.z_edges_m, renormalize_active_pins=True
            )
            if float(np.max(sess.state.temperature)) <= 0.0:
                sess.state.temperature[:] = float(spec.t_cool_init_k)
                sess.state.density[:] = float(spec.rho_cool_init_g_cm3 * 1.0e3)
                sess.state.pressure[:] = float(sim.operating.pressure_out)
            if step.flux_th_raw is not None and step.flux_fast_raw is not None:
                last_flux_2g = normalize_fuel_pellet_flux_2g(
                    step.flux_th_raw,
                    step.flux_fast_raw,
                    step.pin_power_raw,
                    total_power_w=spec.total_power_w,
                    r_fuel_m=spec.r_fuel_cm * 1.0e-2,
                    dz_m=np.diff(step.z_edges_m),
                    quarter_symmetry=step.quarter_symmetry,
                    energy_cutoff_ev=spec.energy_cutoff_ev,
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
            gt_mask = sess.guide_tube_mask
            n_z_th = int(sess.geom.n_z)
            n_rods = spec.n_rods
            burnup_arr_j_kg = np.zeros((n_z_th, n_rods, n_rods), dtype=np.float64)
            hm_mass_kg_full = np.full((n_z_th, n_rods, n_rods), 1.0, dtype=np.float64)
            r_f_m = spec.r_fuel_cm * 1.0e-2
            hm_mass_kg_full = (
                spec.fuel_density_g_cm3 * 1.0e3 * (238.03 / (238.03 + 2.0 * 15.999))
                * math.pi * r_f_m * r_f_m * sess.geom.dz[:, None, None]
            )
            hm_mass_kg_full = np.broadcast_to(hm_mass_kg_full, (n_z_th, n_rods, n_rods)).copy()
            if gt_mask is not None:
                hm_mass_kg_full[:, gt_mask] = 0.0

            if spec.depletion_th_coupling == "boc_fixed":
                b0 = float(b_sched[0]) if b_sched else None
                (
                    converged,
                    ch,
                    last_p_full,
                    last_flux_2g,
                    last_k,
                    last_k_std,
                    last_p_err,
                    last_m_err,
                    last_e_err,
                    last_metrics,
                ) = _run_coupled_inner_loop(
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
                    None,
                    pin_power_full_w=last_p_full,
                    dt_mwd_kghm=0.0,
                    boron_ppm=b0,
                )
                cum_bu = 0.0
                k_list = dep_out.get("k_eff", [last_k])
                ks_list = dep_out.get("k_eff_std", [last_k_std])
                for s_idx in range(len(k_list)):
                    if s_idx > 0 and s_idx - 1 < len(spec.depletion_timesteps):
                        cum_bu += _timestep_to_mwd_kghm(spec.depletion_timesteps[s_idx - 1], spec.depletion_units, spec)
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
                # per_step: converge TH + update k(T, B) at every burnup step
                cum_bu = 0.0
                n_ts = len(spec.depletion_timesteps)
                for s_idx in range(n_ts + 1):
                    b_cur = float(b_sched[min(s_idx, len(b_sched) - 1)]) if b_sched else spec.boron_ppm
                    if use_bu_k:
                        sess.set_fuel_burnup(burnup_arr_j_kg)
                    if progress_callback is not None:
                        progress_callback(
                            {
                                "type": "progress",
                                "phase": "depletion",
                                "burnup_step": s_idx,
                                "burnup_mwd_kghm": cum_bu,
                                "message": f"Depletion step {s_idx}/{n_ts} (BU={cum_bu:.2f} MWd/kgHM, B={b_cur:.0f} ppm)",
                            }
                        )
                    (
                        step_conv,
                        ch,
                        last_p_full,
                        last_flux_2g,
                        last_k,
                        last_k_std,
                        last_p_err,
                        last_m_err,
                        last_e_err,
                        last_metrics,
                    ) = _run_coupled_inner_loop(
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
                    fb_s = extract_pin_cell_feedback(sess)
                    t_f_cl_max = (
                        float(np.max(sess.fuel_state.t_fuel_centerline[:, ~gt_mask.ravel()]))
                        if (sess.fuel_state is not None and gt_mask is not None and np.any(~gt_mask))
                        else (float(np.max(sess.fuel_state.t_fuel_centerline)) if sess.fuel_state is not None else float(np.max(fb_s.t_fuel_eff_k)))
                    )
                    t_clad_max = float(np.max(sess.fuel_state.t_clad_outer)) if sess.fuel_state is not None else float(np.max(fb_s.t_cool_k))
                    dnbr_fin = sess.state.dnbr[np.isfinite(sess.state.dnbr) & (sess.state.dnbr < 1.0e6)]
                    burnup_hist.append(
                        {
                            "step": s_idx,
                            "burnup_mwd_kghm": cum_bu,
                            "k_eff": last_k,
                            "k_eff_std": last_k_std,
                            "max_t_fuel_cl_k": t_f_cl_max,
                            "max_t_clad_k": t_clad_max,
                            "t_out_mixed_k": fb_s.t_cool_outlet_k,
                            "min_dnbr": float(np.min(dnbr_fin)) if dnbr_fin.size > 0 else None,
                            "boron_ppm": b_cur,
                            "th_coupling": "per_step",
                            "converged": step_conv,
                        }
                    )
                    if s_idx < n_ts:
                        dt_bu = _timestep_to_mwd_kghm(spec.depletion_timesteps[s_idx], spec.depletion_units, spec)
                        driver.run_depletion_step(
                            s_idx,
                            pin_power_full_w=last_p_full,
                            dt_mwd_kghm=dt_bu,
                            boron_ppm=b_cur,
                        )
                        cum_bu += dt_bu
                        # Local energy-proportional burnup increment [J/kgHM]
                        p_tot_full = max(float(np.sum(last_p_full)), 1.0e-30)
                        total_hm_kg = float(np.sum(hm_mass_kg_full))
                        energy_step_j = total_hm_kg * dt_bu * BURNUP_J_PER_MWD_KG
                        active_b = hm_mass_kg_full > 0.0
                        dt_equiv_s = energy_step_j / p_tot_full
                        burnup_arr_j_kg[active_b] += (last_p_full[active_b] * dt_equiv_s) / hm_mass_kg_full[active_b]
        else:
            (
                converged,
                all_coupling_hist,
                last_p_full,
                last_flux_2g,
                last_k,
                last_k_std,
                last_p_err,
                last_m_err,
                last_e_err,
                last_metrics,
            ) = _run_coupled_inner_loop(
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
            message="OpenMC coupled workflow cancelled by user.",
        )
    finally:
        driver.finalize()

    wall_s = time.perf_counter() - t0
    exported: dict[str, Path] = {}

    # Export 3D neutronics fields NPZ
    fields_payload: dict[str, np.ndarray] = {
        "pin_power_w": np.ascontiguousarray(last_p_full, dtype=np.float64),
        "z_nodes_m": np.ascontiguousarray(sess.geom.z_nodes, dtype=np.float64),
    }
    if last_flux_2g is not None:
        fields_payload["flux_thermal_n_m2_s"] = last_flux_2g.flux_thermal_n_m2_s
        fields_payload["flux_fast_n_m2_s"] = last_flux_2g.flux_fast_n_m2_s
        fields_payload["fast_to_thermal_ratio"] = last_flux_2g.fast_to_thermal_ratio
    if burnup_arr_j_kg is not None:
        fields_payload["burnup_j_kg"] = burnup_arr_j_kg
        fields_payload["burnup_mwd_kghm"] = burnup_arr_j_kg / BURNUP_J_PER_MWD_KG
    npz_path = res_dir / "coupled_fields_3d.npz"
    np.savez_compressed(npz_path, **fields_payload)  # type: ignore[arg-type]
    exported["coupled_fields_npz"] = npz_path

    # CSV histories
    if all_coupling_hist:
        hist_csv = res_dir / "coupling_history.csv"
        _write_csv(hist_csv, all_coupling_hist)
        exported["coupling_history_csv"] = hist_csv
    if burnup_hist:
        bu_csv = res_dir / "burnup_history.csv"
        _write_csv(bu_csv, burnup_hist)
        exported["burnup_history_csv"] = bu_csv

    # Standard TH outputs + 3D neutronics VTK fields
    extra_rod_vtk = _build_rod_vtk_neutronics(
        last_p_full, last_flux_2g, burnup_arr_j_kg, int(sess.geom.n_z), spec.n_rods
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
                n_rods_vtk=built.n_rods_vtk,
                pitch_vtk=built.pitch_vtk,
                wall_distance_vtk=built.wall_distance_vtk,
                guide_tube_mask=sess.guide_tube_mask,
                guide_tube_diameter_vtk=built.guide_tube_diameter_vtk,
                write_vtk=sim.outputs.vtk,
                vtk_binary=sim.outputs.vtk_binary,
                vtk_fuel_rods=sim.outputs.vtk_fuel_rods,
                write_outlet_csv=sim.outputs.outlet_csv,
                write_axial_csv=sim.outputs.axial_csv,
                extra_rod_vtk_data=extra_rod_vtk,
            )
        )

    summary_payload: dict[str, Any] = {
        "case_name": spec.case_name,
        "status": "completed",
        "run_mode": eff_run_mode,
        "openmc_backend": prepared.backend_resolved,
        "fluid_source": built.actual_fluid_source,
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
        f"OpenMC {eff_run_mode} finished ({prepared.backend_resolved}): "
        f"k_eff={last_k:.5f}±{last_k_std:.5f}, converged={converged}, "
        f"iters={len(all_coupling_hist)}, wall={wall_s:.2f}s"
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
