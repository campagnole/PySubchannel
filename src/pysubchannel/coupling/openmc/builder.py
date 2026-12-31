"""Single-file OpenMC model compiler and script generator (Ring 3).

Compiles a validated ``SimulationInput`` + ``BuiltSimulation`` + ``MaterialDatabase``
into a self-contained OpenMC model specification (``OpenMCModelSpec``) with zero
geometry mismatch between thermal-hydraulics and neutronics.

Generates clean Python scripts (``build_model.py``, ``extract_statepoint.py``,
and optionally ``step_depletion.py``) using OpenMC's official Python API, then
executes ``build_model.py`` via native Python or Docker when available to
materialize ``geometry.xml``, ``materials.xml``, ``settings.xml``, ``tallies.xml``,
and ``material_map.json``. Zero mandatory ``openmc`` or ``h5py`` imports on the host.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysubchannel.core.database import MaterialDatabase
from pysubchannel.io.input_file import (
    NeutronicsCustomCompositionInput,
    NeutronicsInput,
    SimulationInput,
)
from pysubchannel.io.result_store import resolve_result_dir
from pysubchannel.io.runner import BuiltSimulation, build_simulation
from pysubchannel.io.units import parse_quantity

# Approximate heavy-metal mass fraction in UO2 (U / UO2)
_UO2_HM_MASS_FRACTION = 238.03 / (238.03 + 2.0 * 15.999)


def _parse_grid_mass_g(raw: Any) -> float:
    if isinstance(raw, str):
        val, err = parse_quantity(raw, "mass")
        if val is None:
            raise ValueError(err or f"Invalid spacer grid mass: {raw!r}")
        return float(val) * 1.0e3
    m_val = float(raw)
    return m_val * 1.0e3 if 0.0 < m_val < 100.0 else m_val


def _parse_grid_density_gcc(raw: Any, default_gcc: float) -> float:
    if raw is None:
        return float(default_gcc)
    if isinstance(raw, str):
        val, err = parse_quantity(raw, "density")
        if val is None:
            raise ValueError(err or f"Invalid spacer grid density: {raw!r}")
        return float(val) * 1.0e-3
    d_val = float(raw)
    return d_val * 1.0e-3 if d_val > 50.0 else d_val


def _parse_grid_length_cm(raw: Any) -> float:
    if isinstance(raw, str):
        val, err = parse_quantity(raw, "length")
        if val is None:
            raise ValueError(err or f"Invalid spacer grid length: {raw!r}")
        return float(val) * 1.0e2
    return float(raw) * 1.0e2


@dataclass(frozen=True)
class OpenMCMaterialSpec:
    """Resolved OpenMC material recipe (units in OpenMC conventions: g/cm^3)."""

    role: str
    name: str
    density_g_cm3: float
    composition_kind: str  # "uo2_enriched" | "elements" | "nuclides"
    elements: tuple[tuple[str, float, str], ...] = ()
    nuclides: tuple[tuple[str, float, str], ...] = ()
    s_alpha_beta: tuple[str, ...] = ()
    u234_to_u235: float = 0.0
    u236_to_u235: float = 0.0


@dataclass(frozen=True)
class OpenMCSpacerGridSleeve:
    """Homogenized spacer-grid metal sleeve aligned with active axial nodes [cm, g/cm^3]."""

    name: str
    z_bot_cm: float
    z_top_cm: float
    inner_half_width_cm: float
    material_role: str
    density_g_cm3: float
    out_of_core: bool = False


@dataclass(frozen=True)
class OpenMCModelSpec:
    """Complete single-source OpenMC specification derived from PySubchannel TH geometry."""

    case_name: str
    n_rods: int
    n_xy: int  # n_rods (full) or (n_rods // 2 + 1) (quarter)
    quarter_symmetry: bool
    pitch_cm: float
    wall_distance_cm: float
    half_width_cm: float
    r_fuel_cm: float
    r_clad_in_cm: float
    r_clad_out_cm: float
    r_gt_in_cm: float
    r_gt_out_cm: float
    r_it_in_cm: float
    r_it_out_cm: float
    guide_tube_positions: tuple[tuple[int, int], ...]  # (r, c) OpenMC lattice order or (ry, rx)? Always stored (ry, rx)
    it_position: tuple[int, int] | None  # (ry, rx)
    z_edges_active_m: tuple[float, ...]  # Active region edges relative to 0 (len = n_axial + 1)
    z_edges_active_cm: tuple[float, ...]  # Absolute OpenMC z edges [cm]
    n_axial: int
    axial_mesh_mode: str  # "match_th" | "uniform"
    # Axial structural heights [cm]
    bottom_reflector_cm: float
    lower_core_plate_cm: float
    lower_nozzle_cm: float
    lower_nozzle_mass_g: float
    lower_gap_cm: float
    lower_end_plug_cm: float
    gas_plenum_cm: float
    upper_end_plug_cm: float
    upper_gap_cm: float
    upper_nozzle_cm: float
    upper_nozzle_mass_g: float
    upper_core_plate_cm: float
    top_reflector_cm: float
    spacer_grids: tuple[OpenMCSpacerGridSleeve, ...]
    # Per-pin enrichments [wt%] in full (ry, rx) order (0.0 for guide/instrument tubes)
    pin_enrichment_full: tuple[tuple[float, ...], ...]
    # Materials
    fuel_density_g_cm3: float
    gap_density_g_cm3: float
    boron_ppm: float
    b10_atom_fraction: float
    coolant_s_alpha_beta: str | None
    t_fuel_init_k: float
    t_cool_init_k: float
    t_clad_init_k: float
    t_gap_init_k: float
    rho_cool_init_g_cm3: float
    materials: dict[str, OpenMCMaterialSpec]
    # Exact fuel pellet volumes [cm^3] and heavy metal masses [g] in (k, my, mx) model order
    fuel_volumes_cm3: tuple[tuple[tuple[float, ...], ...], ...]
    heavy_metal_mass_g: tuple[tuple[tuple[float, ...], ...], ...]
    # Boundary conditions
    bc_x_min: str
    bc_x_max: str
    bc_y_min: str
    bc_y_max: str
    bc_z_min: str
    bc_z_max: str
    # MC settings
    batches: int
    inactive: int
    particles: int
    seed: int | None
    threads: int | None
    temperature_method: str
    temperature_range_k: tuple[float, float]
    temperature_tolerance_k: float
    entropy_mesh_enabled: bool
    entropy_mesh_dimension: tuple[int, int, int]
    # Tallies
    power_score: str
    fuel_flux_2g: bool
    energy_cutoff_ev: float
    axial_flux_central_pin: bool
    radial_flux_midplane: bool
    # Operating power (for depletion normalization)
    total_power_w: float
    model_power_w: float
    # Depletion
    depletion_enabled: bool = False
    chain_file: str | None = None
    depletion_timesteps: tuple[float, ...] = ()
    depletion_units: str = "MWd/kg"
    depletion_integrator: str = "predictor"
    depletion_normalization_mode: str = "fission-q"
    depletion_th_coupling: str = "per_step"
    boron_ppm_schedule: tuple[float, ...] = ()
    cross_sections: str | None = None
    extra_meta: dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OpenMCPreparedCase:
    """Artifacts generated by preparing a single-file OpenMC coupled case."""

    case_name: str
    result_dir: Path
    openmc_dir: Path
    spec: Any  # OpenMCModelSpec | OpenMCCoreModelSpec
    backend_requested: str
    backend_resolved: str
    xml_generated: bool
    status: str  # "xml_ready" | "scripts_ready"
    generated_files: tuple[Path, ...]
    message: str


def _resolve_material_recipe(
    role: str,
    mat_key: str,
    db: MaterialDatabase,
    override: NeutronicsCustomCompositionInput | None,
    *,
    density_override_g_cm3: float | None = None,
) -> OpenMCMaterialSpec:
    if override is not None:
        if override.density is not None:
            dens_gcc = float(override.density) * 1.0e-3
        else:
            try:
                dens_gcc = float(db.get(mat_key).density_ref) * 1.0e-3
            except KeyError:
                dens_gcc = 1.0
        kind = "nuclides" if (override.nuclides and not override.elements) else "elements"
        return OpenMCMaterialSpec(
            role=role,
            name=f"{role}_custom",
            density_g_cm3=dens_gcc,
            composition_kind=kind,
            elements=override.elements,
            nuclides=override.nuclides,
            s_alpha_beta=override.s_alpha_beta,
        )

    mat = db.get(mat_key)
    dens_gcc = (
        float(density_override_g_cm3)
        if density_override_g_cm3 is not None
        else float(mat.density_ref) * 1.0e-3
    )
    if mat.neutronics is not None:
        nc = mat.neutronics
        return OpenMCMaterialSpec(
            role=role,
            name=f"{role}_{mat.name}",
            density_g_cm3=dens_gcc,
            composition_kind=nc.composition_kind,
            elements=nc.elements,
            nuclides=nc.nuclides,
            s_alpha_beta=nc.s_alpha_beta,
            u234_to_u235=nc.u234_to_u235,
            u236_to_u235=nc.u236_to_u235,
        )
    # Safe fallback for user-defined materials lacking a `neutronics:` block
    return OpenMCMaterialSpec(
        role=role,
        name=f"{role}_{mat.name}",
        density_g_cm3=dens_gcc,
        composition_kind="elements",
        elements=(("Zr", 1.0, "wo"),) if mat.category == "cladding" else (("Fe", 1.0, "wo"),),
    )


def resolve_effective_backend(
    requested: str,
    *,
    fallback_driver: str | None = None,
) -> str:
    """Resolve `auto | docker | native | lib | surrogate` without importing heavy packages."""
    raw = (requested or "").strip().lower()
    if not raw and fallback_driver:
        d = fallback_driver.strip().lower()
        raw = "auto" if d == "subprocess" else d
    if raw == "subprocess":
        raw = "auto"
    if raw == "auto":
        if importlib.util.find_spec("openmc") is not None and shutil.which("openmc") is not None:
            return "native"
        if shutil.which("docker") is not None:
            return "docker"
        return "none"
    if raw in ("docker", "native", "lib", "surrogate", "none"):
        return raw
    raise ValueError(
        f"Unsupported OpenMC backend: '{requested}'. Use 'auto', 'docker', 'native', 'lib', or 'surrogate'."
    )


def resolve_openmc_dirs(
    sim: SimulationInput,
    *,
    output_dir: str | Path | None = None,
    workdir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Return `(result_dir, openmc_dir)` with `<NAME>_RES/openmc/` as the default."""
    if output_dir is not None:
        res_dir = Path(output_dir).resolve()
    elif workdir is not None:
        res_dir = resolve_result_dir(sim.source_path or sim.case.name, workdir)
    else:
        base = sim.base_dir if sim.base_dir is not None else Path.cwd()
        res_dir = resolve_result_dir(sim.source_path or sim.case.name, base)

    wdir_raw = sim.coupling.openmc_working_dir if sim.coupling is not None else None
    if wdir_raw:
        p = Path(wdir_raw)
        if p.is_absolute():
            omc_dir = p.resolve()
        else:
            if workdir is not None:
                anchor = Path(workdir).resolve()
            elif output_dir is not None:
                anchor = res_dir.parent
            elif sim.base_dir is not None:
                anchor = sim.base_dir
            else:
                anchor = res_dir.parent
            omc_dir = (anchor / p).resolve()
    else:
        omc_dir = (res_dir / "openmc").resolve()
    return res_dir, omc_dir


def resolve_nuclear_data_file(
    explicit: str | Path | None,
    sim_neutronics: NeutronicsInput | None,
    *,
    base_dir: Path | None = None,
) -> Path | None:
    raw = str(explicit) if explicit else (sim_neutronics.cross_sections if sim_neutronics else None)
    if not raw:
        raw = os.environ.get("OPENMC_CROSS_SECTIONS")
    if not raw:
        return None
    p = Path(raw).expanduser()
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    p = p.resolve()
    if p.is_dir():
        p = p / "cross_sections.xml"
    return p


def _resolve_pin_enrichment_matrix(
    n_rods: int,
    neut: NeutronicsInput,
    gt_mask: NDArray[np.bool_],
) -> tuple[tuple[float, ...], ...]:
    fm = neut.materials.fuel
    if fm.pin_enrichment_map is not None:
        arr = np.asarray(fm.pin_enrichment_map, dtype=np.float64)
        arr = np.where(gt_mask, 0.0, arr)
    elif fm.pin_map is not None and fm.pin_types:
        pt_map = {k: dict(v) for k, v in fm.pin_types}
        arr = np.zeros((n_rods, n_rods), dtype=np.float64)
        for ry in range(n_rods):
            for rx in range(n_rods):
                if gt_mask[ry, rx]:
                    continue
                tname = fm.pin_map[ry][rx]
                tdict = pt_map.get(tname, {})
                arr[ry, rx] = float(tdict.get("enrichment_wt", fm.enrichment_wt))
    else:
        arr = np.where(gt_mask, 0.0, float(fm.enrichment_wt))
    return tuple(tuple(float(v) for v in row) for row in arr)


def compile_openmc_model_spec(
    sim: SimulationInput,
    built: BuiltSimulation,
    *,
    nuclear_data_override: str | Path | None = None,
) -> OpenMCModelSpec:
    """Compile TH `BuiltSimulation` + `NeutronicsInput` into `OpenMCModelSpec` (zero mismatch)."""
    if sim.mode != "bundle" or built.assembly is None or sim.bundle is None:
        raise ValueError(
            "Single-file OpenMC model generation currently supports `geometry.type: bundle`."
        )
    neut = sim.neutronics or NeutronicsInput()
    assy = built.assembly
    geom = built.session.geom
    fspec = built.fuel_spec
    n_rods = int(assy.n_rods)
    quarter = neut.symmetry.strip().lower() == "quarter"
    if quarter and n_rods % 2 == 0:
        raise ValueError(f"Quarter symmetry requires odd `geometry.n_rods`, got {n_rods}.")
    n_xy = (n_rods // 2 + 1) if quarter else n_rods

    pitch_cm = float(assy.pitch) * 1.0e2
    wall_dist_cm = float(assy.wall_distance if assy.wall_distance is not None else 0.5 * assy.pitch) * 1.0e2
    half_width_cm = 0.5 * (n_rods - 1) * pitch_cm + wall_dist_cm

    scale = float(assy.rod_diameter) / 9.50e-3
    if fspec is not None:
        r_fuel_cm = float(fspec.r_fuel) * 1.0e2
        r_clad_in_cm = float(fspec.r_clad_inner) * 1.0e2
        r_clad_out_cm = float(fspec.r_clad_outer) * 1.0e2
    else:
        r_fuel_cm = 4.096e-3 * scale * 1.0e2
        r_clad_in_cm = 4.180e-3 * scale * 1.0e2
        r_clad_out_cm = 0.5 * float(assy.rod_diameter) * 1.0e2

    ax = neut.axial_structures
    r_gt_out_cm = float(assy.effective_guide_tube_diameter) * 0.5 * 1.0e2
    r_gt_in_cm = (
        float(ax.guide_tube_inner_diameter) * 0.5 * 1.0e2
        if ax.guide_tube_inner_diameter is not None
        else 0.93 * r_gt_out_cm
    )
    it_pos = ax.instrument_tube_position
    r_it_out_cm = (
        float(ax.instrument_tube_outer_diameter) * 0.5 * 1.0e2
        if ax.instrument_tube_outer_diameter is not None
        else r_gt_out_cm
    )
    r_it_in_cm = (
        float(ax.instrument_tube_inner_diameter) * 0.5 * 1.0e2
        if ax.instrument_tube_inner_diameter is not None
        else r_gt_in_cm
    )

    gt_mask = assy.guide_tube_mask()
    gt_positions = tuple(
        (int(ry), int(rx))
        for ry in range(n_rods)
        for rx in range(n_rods)
        if bool(gt_mask[ry, rx])
    )

    # Axial structures offset [cm]
    bot_refl_cm = float(ax.bottom_reflector) * 1.0e2
    lo_plate_cm = float(ax.lower_core_plate_height) * 1.0e2
    lo_noz_cm = float(ax.lower_nozzle_height) * 1.0e2
    lo_noz_mass_g = float(ax.lower_nozzle_mass) * 1.0e3
    lo_gap_cm = float(ax.lower_gap_height) * 1.0e2
    lo_plug_cm = float(ax.lower_end_plug_height) * 1.0e2
    plenum_cm = float(ax.gas_plenum_height) * 1.0e2
    up_plug_cm = float(ax.upper_end_plug_height) * 1.0e2
    up_gap_cm = float(ax.upper_gap_height) * 1.0e2
    up_noz_cm = float(ax.upper_nozzle_height) * 1.0e2
    up_noz_mass_g = float(ax.upper_nozzle_mass) * 1.0e3
    up_plate_cm = float(ax.upper_core_plate_height) * 1.0e2
    top_refl_cm = float(ax.top_reflector) * 1.0e2

    z_act_bot_cm = bot_refl_cm + lo_plate_cm + lo_noz_cm + lo_gap_cm + lo_plug_cm
    if neut.axial_mesh.strip().lower() == "uniform" and neut.n_axial is not None:
        n_axial = int(neut.n_axial)
        z_edges_active_m = np.linspace(0.0, float(assy.height), n_axial + 1, dtype=np.float64)
    else:
        z_edges_active_m = np.asarray(geom.z_nodes, dtype=np.float64) - float(geom.z_nodes[0])
        n_axial = int(z_edges_active_m.size - 1)
    z_edges_active_cm = z_act_bot_cm + z_edges_active_m * 1.0e2
    dz_cm = np.diff(z_edges_active_cm)

    # Material database lookup (Ring 0A)
    mat_db_path = (
        (sim.base_dir / sim.fuel.materials_db).resolve()
        if (sim.fuel.materials_db and sim.base_dir and not Path(sim.fuel.materials_db).is_absolute())
        else (Path(sim.fuel.materials_db).resolve() if sim.fuel.materials_db else None)
    )
    db = MaterialDatabase.load(mat_db_path)
    ov_map = {k: v for k, v in neut.materials.overrides}

    fuel_mat_key = fspec.fuel_material if fspec is not None else sim.fuel.fuel_material
    clad_mat_key = neut.materials.cladding or (fspec.clad_material if fspec is not None else sim.fuel.clad_material)
    gt_mat_key = neut.materials.guide_tube or clad_mat_key
    it_mat_key = neut.materials.instrument_tube or gt_mat_key

    fuel_db_spec = db.get(fuel_mat_key)
    if neut.materials.fuel.density is not None:
        fuel_dens_gcc = float(neut.materials.fuel.density) * 1.0e-3
    elif sim.fuel.fuel_porosity is not None and fuel_db_spec.thermal_conductivity.law == "fink_maxwell_eucken":
        p_ref = fuel_db_spec.thermal_conductivity.porosity
        p_new = float(sim.fuel.fuel_porosity)
        rho_td = float(fuel_db_spec.density_ref) / max(1.0 - p_ref, 1.0e-6)
        fuel_dens_gcc = rho_td * (1.0 - p_new) * 1.0e-3
    else:
        fuel_dens_gcc = float(fuel_db_spec.density_ref) * 1.0e-3

    gap_dens_gcc = (
        float(neut.materials.gap_density) * 1.0e-3
        if neut.materials.gap_density is not None
        else float(db.get(neut.materials.gap).density_ref) * 1.0e-3
    )

    fuel_recipe = _resolve_material_recipe(
        "fuel",
        fuel_mat_key,
        db,
        neut.materials.fuel.custom_composition or ov_map.get("fuel"),
        density_override_g_cm3=fuel_dens_gcc,
    )
    if neut.materials.fuel.u234_to_u235 is not None or neut.materials.fuel.u236_to_u235 is not None:
        fuel_recipe = OpenMCMaterialSpec(
            role=fuel_recipe.role,
            name=fuel_recipe.name,
            density_g_cm3=fuel_recipe.density_g_cm3,
            composition_kind=fuel_recipe.composition_kind,
            elements=fuel_recipe.elements,
            nuclides=fuel_recipe.nuclides,
            s_alpha_beta=fuel_recipe.s_alpha_beta,
            u234_to_u235=(
                float(neut.materials.fuel.u234_to_u235)
                if neut.materials.fuel.u234_to_u235 is not None
                else fuel_recipe.u234_to_u235
            ),
            u236_to_u235=(
                float(neut.materials.fuel.u236_to_u235)
                if neut.materials.fuel.u236_to_u235 is not None
                else fuel_recipe.u236_to_u235
            ),
        )

    materials_dict: dict[str, OpenMCMaterialSpec] = {
        "fuel": fuel_recipe,
        "cladding": _resolve_material_recipe("cladding", clad_mat_key, db, ov_map.get("cladding")),
        "gap": _resolve_material_recipe(
            "gap", neut.materials.gap, db, ov_map.get("gap"), density_override_g_cm3=gap_dens_gcc
        ),
        "guide_tube": _resolve_material_recipe("guide_tube", gt_mat_key, db, ov_map.get("guide_tube")),
        "instrument_tube": _resolve_material_recipe("instrument_tube", it_mat_key, db, ov_map.get("instrument_tube")),
        "spacer_grid_default": _resolve_material_recipe(
            "spacer_grid_default", neut.materials.spacer_grid_default, db, ov_map.get("spacer_grid_default")
        ),
        "spacer_grid_end": _resolve_material_recipe(
            "spacer_grid_end", neut.materials.spacer_grid_end, db, ov_map.get("spacer_grid_end")
        ),
        "nozzle": _resolve_material_recipe("nozzle", neut.materials.nozzle, db, ov_map.get("nozzle")),
        "core_plate": _resolve_material_recipe("core_plate", neut.materials.core_plate, db, ov_map.get("core_plate")),
    }

    # Spacer-grid sleeves inherited directly from TH `assembly.spacer_grids`
    sleeves: list[OpenMCSpacerGridSleeve] = []
    if ax.include_spacer_grids and assy.spacer_grids:
        sg_overrides = {int(s["index"]): s for s in ax.spacer_grid_specs if "index" in s}
        for idx, g in enumerate(assy.spacer_grids):
            ovr = sg_overrides.get(idx, {})
            z_bot_cm = z_act_bot_cm + (float(g.z_center) - 0.5 * float(g.strap_height)) * 1.0e2
            z_top_cm = z_act_bot_cm + (float(g.z_center) + 0.5 * float(g.strap_height)) * 1.0e2
            h_cm = max(z_top_cm - z_bot_cm, 1.0e-4)
            is_end = g.grid_type.strip().lower() in ("support", "end") or idx == 0
            role = "spacer_grid_end" if is_end else "spacer_grid_default"
            if "material" in ovr:
                mkey = str(ovr["material"]).strip().lower()
                crole = f"grid_mat_{idx}"
                materials_dict[crole] = _resolve_material_recipe(crole, mkey, db, None)
                role = crole
            dens_g = _parse_grid_density_gcc(ovr.get("density"), materials_dict[role].density_g_cm3)
            if "mass" in ovr:
                m_g = _parse_grid_mass_g(ovr["mass"])
                vol_cell = (m_g / max(dens_g, 1.0e-6)) / float(n_rods * n_rods)
                area_strap = min(vol_cell / h_cm, 0.9 * pitch_cm * pitch_cm)
            elif g.strap_thickness is not None and g.strap_thickness > 0.0:
                t_cm = float(g.strap_thickness) * 1.0e2
                area_strap = min(2.0 * pitch_cm * t_cm - t_cm * t_cm, 0.9 * pitch_cm * pitch_cm)
            else:
                eps = min(max(float(g.blockage_ratio), 0.01), 0.5)
                a_free_cell = pitch_cm * pitch_cm - math.pi * r_clad_out_cm * r_clad_out_cm
                area_strap = eps * max(a_free_cell, 0.1 * pitch_cm * pitch_cm)
            inner_hw_cm = 0.5 * math.sqrt(max(pitch_cm * pitch_cm - area_strap, 4.0 * r_clad_out_cm * r_clad_out_cm))
            sleeves.append(
                OpenMCSpacerGridSleeve(
                    name=f"grid_{idx + 1}_{g.grid_type}",
                    z_bot_cm=z_bot_cm,
                    z_top_cm=z_top_cm,
                    inner_half_width_cm=inner_hw_cm,
                    material_role=role,
                    density_g_cm3=dens_g,
                    out_of_core=False,
                )
            )
        # Optional out-of-core plenum grids
        for s_idx, s in enumerate(ax.spacer_grid_specs):
            if bool(s.get("out_of_core", False)) and "z_center" in s and "height" in s:
                zc_cm = _parse_grid_length_cm(s["z_center"]) + bot_refl_cm + lo_plate_cm + lo_noz_cm + lo_gap_cm
                h_cm = _parse_grid_length_cm(s["height"])
                role = "spacer_grid_end"
                if "material" in s:
                    crole = f"grid_extra_{s_idx}"
                    materials_dict[crole] = _resolve_material_recipe(crole, str(s["material"]).lower(), db, None)
                    role = crole
                dens_g = _parse_grid_density_gcc(s.get("density"), materials_dict[role].density_g_cm3)
                m_g = _parse_grid_mass_g(s["mass"]) if "mass" in s and s["mass"] is not None else 0.0
                if m_g > 0.0:
                    vol_cell = (m_g / max(dens_g, 1.0e-6)) / float(n_rods * n_rods)
                    area_strap = min(vol_cell / max(h_cm, 1.0e-4), 0.9 * pitch_cm * pitch_cm)
                else:
                    area_strap = 0.2 * (pitch_cm * pitch_cm - math.pi * r_clad_out_cm * r_clad_out_cm)
                inner_hw_cm = 0.5 * math.sqrt(max(pitch_cm * pitch_cm - area_strap, 4.0 * r_clad_out_cm * r_clad_out_cm))
                sleeves.append(
                    OpenMCSpacerGridSleeve(
                        name=f"grid_plenum_{s_idx + 1}",
                        z_bot_cm=zc_cm - 0.5 * h_cm,
                        z_top_cm=zc_cm + 0.5 * h_cm,
                        inner_half_width_cm=inner_hw_cm,
                        material_role=role,
                        density_g_cm3=dens_g,
                        out_of_core=True,
                    )
                )

    pin_enr_full = _resolve_pin_enrichment_matrix(n_rods, neut, gt_mask)

    # Exact per-node pellet volumes [cm^3] and heavy metal mass [g]
    center = n_rods // 2
    area_pellet_cm2 = math.pi * r_fuel_cm * r_fuel_cm
    fuel_vols: list[tuple[tuple[float, ...], ...]] = []
    hm_masses: list[tuple[tuple[float, ...], ...]] = []
    for k in range(n_axial):
        layer_v: list[tuple[float, ...]] = []
        layer_m: list[tuple[float, ...]] = []
        for my in range(n_xy):
            row_v: list[float] = []
            row_m: list[float] = []
            ry_full = (center + my) if quarter else my
            for mx in range(n_xy):
                rx_full = (center + mx) if quarter else mx
                if gt_mask[ry_full, rx_full]:
                    row_v.append(0.0)
                    row_m.append(0.0)
                    continue
                w_sym = 1.0
                if quarter:
                    if my == 0:
                        w_sym *= 0.5
                    if mx == 0:
                        w_sym *= 0.5
                v_cm3 = w_sym * area_pellet_cm2 * float(dz_cm[k])
                m_hm_g = v_cm3 * fuel_dens_gcc * _UO2_HM_MASS_FRACTION
                row_v.append(float(v_cm3))
                row_m.append(float(m_hm_g))
            layer_v.append(tuple(row_v))
            layer_m.append(tuple(row_m))
        fuel_vols.append(tuple(layer_v))
        hm_masses.append(tuple(layer_m))

    # Initial temperatures & coolant density from TH operating point
    t_cool_init = float(neut.materials.t_cool_init if neut.materials.t_cool_init is not None else sim.operating.t_inlet)
    t_clad_init = float(neut.materials.t_clad_init if neut.materials.t_clad_init is not None else t_cool_init)
    t_gap_init = float(neut.materials.t_gap_init if neut.materials.t_gap_init is not None else t_cool_init)
    t_fuel_init = float(neut.materials.t_fuel_init if neut.materials.t_fuel_init is not None else max(t_cool_init + 40.0, 600.0))
    if neut.materials.rho_cool_init is not None:
        rho_cool_init_gcc = float(neut.materials.rho_cool_init) * 1.0e-3
    else:
        p_out = float(sim.operating.pressure_out)
        p_g = built.fluid.p_min + np.arange(built.fluid.rho.shape[0], dtype=np.float64) * built.fluid.dp
        h_g = built.fluid.h_min + np.arange(built.fluid.rho.shape[1], dtype=np.float64) * built.fluid.dh
        ip = int(np.clip(np.searchsorted(p_g, p_out), 0, built.fluid.rho.shape[0] - 1))
        h_in = float(built.h_in_base[0]) if built.h_in_base is not None else float(h_g[len(h_g) // 4])
        ih = int(np.clip(np.searchsorted(h_g, h_in), 0, built.fluid.rho.shape[1] - 1))
        rho_cool_init_gcc = max(float(built.fluid.rho[ip, ih]) * 1.0e-3, 0.1)

    total_power_w = (
        float(np.sum(built.q_ch_base * geom.dz[:, None]))
        if built.q_ch_base is not None
        else float(sim.operating.total_power or 1.0e6)
    )
    model_power_w = total_power_w * (0.25 if quarter else 1.0)

    ent_dim = neut.entropy_mesh_dimension or (n_xy, n_xy, min(max(n_axial, 10), 25))
    xs_file = resolve_nuclear_data_file(nuclear_data_override, neut, base_dir=sim.base_dir)
    chain_raw = neut.depletion.chain_file or os.environ.get("OPENMC_CHAIN_FILE")
    chain_resolved = (
        str((sim.base_dir / chain_raw).resolve())
        if (chain_raw and sim.base_dir and not Path(chain_raw).is_absolute())
        else (str(Path(chain_raw).expanduser().resolve()) if chain_raw else None)
    )

    bc = neut.boundary_conditions
    return OpenMCModelSpec(
        case_name=sim.case.name,
        n_rods=n_rods,
        n_xy=n_xy,
        quarter_symmetry=quarter,
        pitch_cm=pitch_cm,
        wall_distance_cm=wall_dist_cm,
        half_width_cm=half_width_cm,
        r_fuel_cm=r_fuel_cm,
        r_clad_in_cm=r_clad_in_cm,
        r_clad_out_cm=r_clad_out_cm,
        r_gt_in_cm=r_gt_in_cm,
        r_gt_out_cm=r_gt_out_cm,
        r_it_in_cm=r_it_in_cm,
        r_it_out_cm=r_it_out_cm,
        guide_tube_positions=gt_positions,
        it_position=it_pos,
        z_edges_active_m=tuple(float(v) for v in z_edges_active_m),
        z_edges_active_cm=tuple(float(v) for v in z_edges_active_cm),
        n_axial=n_axial,
        axial_mesh_mode=neut.axial_mesh,
        bottom_reflector_cm=bot_refl_cm,
        lower_core_plate_cm=lo_plate_cm,
        lower_nozzle_cm=lo_noz_cm,
        lower_nozzle_mass_g=lo_noz_mass_g,
        lower_gap_cm=lo_gap_cm,
        lower_end_plug_cm=lo_plug_cm,
        gas_plenum_cm=plenum_cm,
        upper_end_plug_cm=up_plug_cm,
        upper_gap_cm=up_gap_cm,
        upper_nozzle_cm=up_noz_cm,
        upper_nozzle_mass_g=up_noz_mass_g,
        upper_core_plate_cm=up_plate_cm,
        top_reflector_cm=top_refl_cm,
        spacer_grids=tuple(sleeves),
        pin_enrichment_full=pin_enr_full,
        fuel_density_g_cm3=fuel_dens_gcc,
        gap_density_g_cm3=gap_dens_gcc,
        boron_ppm=float(neut.materials.coolant.boron_ppm),
        b10_atom_fraction=float(neut.materials.coolant.b10_atom_fraction),
        coolant_s_alpha_beta=neut.materials.coolant.s_alpha_beta,
        t_fuel_init_k=t_fuel_init,
        t_cool_init_k=t_cool_init,
        t_clad_init_k=t_clad_init,
        t_gap_init_k=t_gap_init,
        rho_cool_init_g_cm3=rho_cool_init_gcc,
        materials=materials_dict,
        fuel_volumes_cm3=tuple(fuel_vols),
        heavy_metal_mass_g=tuple(hm_masses),
        bc_x_min=bc.x_min,
        bc_x_max=bc.x_max,
        bc_y_min=bc.y_min,
        bc_y_max=bc.y_max,
        bc_z_min=bc.z_min,
        bc_z_max=bc.z_max,
        batches=int(neut.batches),
        inactive=int(neut.inactive),
        particles=int(neut.particles),
        seed=neut.seed,
        threads=neut.threads,
        temperature_method=neut.temperature_method,
        temperature_range_k=(float(neut.temperature_range[0]), float(neut.temperature_range[1])),
        temperature_tolerance_k=float(neut.temperature_tolerance),
        entropy_mesh_enabled=bool(neut.entropy_mesh_enabled),
        entropy_mesh_dimension=(int(ent_dim[0]), int(ent_dim[1]), int(ent_dim[2])),
        power_score=neut.tallies.power_score,
        fuel_flux_2g=bool(neut.tallies.fuel_flux_2g),
        energy_cutoff_ev=float(neut.tallies.energy_cutoff_ev),
        axial_flux_central_pin=bool(neut.tallies.axial_flux_central_pin),
        radial_flux_midplane=bool(neut.tallies.radial_flux_midplane),
        total_power_w=total_power_w,
        model_power_w=model_power_w,
        depletion_enabled=bool(neut.depletion.enabled),
        chain_file=chain_resolved,
        depletion_timesteps=tuple(float(x) for x in neut.depletion.timesteps),
        depletion_units=neut.depletion.timestep_units,
        depletion_integrator=neut.depletion.integrator,
        depletion_normalization_mode=neut.depletion.normalization_mode,
        depletion_th_coupling=neut.depletion.th_coupling,
        boron_ppm_schedule=(
            tuple(float(x) for x in neut.depletion.boron_ppm_schedule)
            if neut.depletion.boron_ppm_schedule is not None
            else ()
        ),
        cross_sections=str(xs_file) if xs_file is not None else None,
        extra_meta={"fluid_source": built.actual_fluid_source},
    )


def render_build_model_py(spec: OpenMCModelSpec) -> str:
    """Render a self-contained `build_model.py` reading `openmc_case_spec.json`."""
    return f'''"""Auto-generated single-file OpenMC model builder for case '{spec.case_name}'.

Geometry, axial nodes, spacer grids, and material recipes are inherited directly
from PySubchannel's declarative YAML file to guarantee zero geometry mismatch.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import openmc

SPEC = json.loads(Path("openmc_case_spec.json").read_text(encoding="utf-8"))


def make_material_from_recipe(recipe: dict, temp_k: float, name: str | None = None, density_override: float | None = None) -> openmc.Material:
    mat = openmc.Material(name=name or recipe["name"], temperature=float(temp_k))
    mat.set_density("g/cm3", float(density_override if density_override is not None else recipe["density_g_cm3"]))
    for sym, frac, unit in recipe.get("elements", []):
        mat.add_element(sym, float(frac), unit)
    for nuc, frac, unit in recipe.get("nuclides", []):
        mat.add_nuclide(nuc, float(frac), unit)
    for sab in recipe.get("s_alpha_beta", []):
        mat.add_s_alpha_beta(sab)
    return mat


def make_uo2_fuel(recipe: dict, enrichment_wt: float, temp_k: float, name: str) -> openmc.Material:
    if recipe["composition_kind"] != "uo2_enriched":
        return make_material_from_recipe(recipe, temp_k, name=name)
    w_u235 = float(enrichment_wt) / 100.0
    w_u234 = float(recipe.get("u234_to_u235", 0.0)) * w_u235
    w_u236 = float(recipe.get("u236_to_u235", 0.0)) * w_u235
    w_u238 = max(0.0, 1.0 - (w_u235 + w_u234 + w_u236))
    mat = openmc.Material(name=name, temperature=float(temp_k))
    mat.set_density("g/cm3", float(recipe["density_g_cm3"]))
    if w_u234 > 0.0 or w_u236 > 0.0:
        m234, m235, m236, m238, mo16 = 234.04095, 235.04393, 236.04557, 238.05079, 15.99491
        m_u = 1.0 / (w_u234 / m234 + w_u235 / m235 + w_u236 / m236 + w_u238 / m238)
        m_uo2 = m_u + 2.0 * mo16
        wu = m_u / m_uo2
        wo = 2.0 * mo16 / m_uo2
        if w_u234 > 0.0:
            mat.add_nuclide("U234", wu * w_u234, "wo")
        mat.add_nuclide("U235", wu * w_u235, "wo")
        if w_u236 > 0.0:
            mat.add_nuclide("U236", wu * w_u236, "wo")
        mat.add_nuclide("U238", wu * w_u238, "wo")
        mat.add_nuclide("O16", wo, "wo")
    else:
        mat.add_element("U", 1.0, enrichment=float(enrichment_wt))
        mat.add_element("O", 2.0)
    return mat


def make_borated_water(temp_k: float, density_gcc: float, name: str) -> openmc.Material:
    boron_ppm = float(SPEC["boron_ppm"])
    b10_af = float(SPEC["b10_atom_fraction"])
    wf_b = boron_ppm * 1.0e-6
    wf_h2o = 1.0 - wf_b
    mh, mo = 1.00794, 15.9994
    wf_h = wf_h2o * (2.0 * mh) / (2.0 * mh + mo)
    wf_o = wf_h2o * mo / (2.0 * mh + mo)
    mb10, mb11 = 10.012937, 11.009305
    b_denom = b10_af * mb10 + (1.0 - b10_af) * mb11
    mat = openmc.Material(name=name, temperature=float(temp_k))
    mat.set_density("g/cm3", float(density_gcc))
    mat.add_nuclide("H1", wf_h, "wo")
    mat.add_nuclide("O16", wf_o, "wo")
    if wf_b > 0.0:
        mat.add_nuclide("B10", wf_b * (b10_af * mb10 / b_denom), "wo")
        mat.add_nuclide("B11", wf_b * ((1.0 - b10_af) * mb11 / b_denom), "wo")
    sab = SPEC.get("coolant_s_alpha_beta")
    if sab:
        mat.add_s_alpha_beta(sab)
    return mat


def main() -> None:
    n_rods = int(SPEC["n_rods"])
    n_xy = int(SPEC["n_xy"])
    quarter = bool(SPEC["quarter_symmetry"])
    center = n_rods // 2
    pitch = float(SPEC["pitch_cm"])
    half_w = float(SPEC["half_width_cm"])
    z_edges = [float(z) for z in SPEC["z_edges_active_cm"]]
    n_z = len(z_edges) - 1

    r_fuel = float(SPEC["r_fuel_cm"])
    r_clad_in = float(SPEC["r_clad_in_cm"])
    r_clad_out = float(SPEC["r_clad_out_cm"])
    r_gt_in = float(SPEC["r_gt_in_cm"])
    r_gt_out = float(SPEC["r_gt_out_cm"])
    r_it_in = float(SPEC["r_it_in_cm"])
    r_it_out = float(SPEC["r_it_out_cm"])

    t_fuel0 = float(SPEC["t_fuel_init_k"])
    t_cool0 = float(SPEC["t_cool_init_k"])
    t_clad0 = float(SPEC["t_clad_init_k"])
    t_gap0 = float(SPEC["t_gap_init_k"])
    rho_cool0 = float(SPEC["rho_cool_init_g_cm3"])

    recipes = SPEC["materials"]
    clad_mat = make_material_from_recipe(recipes["cladding"], t_clad0, name="cladding")
    gap_mat = make_material_from_recipe(recipes["gap"], t_gap0, name="gap_gas")
    gt_mat = make_material_from_recipe(recipes["guide_tube"], t_cool0, name="guide_tube")
    it_mat = make_material_from_recipe(recipes["instrument_tube"], t_cool0, name="instrument_tube")
    cool_bot = make_borated_water(t_cool0, rho_cool0, name="coolant_bottom_reflector")
    cool_top = make_borated_water(t_cool0, rho_cool0, name="coolant_top_reflector")
    cool_outer = make_borated_water(t_cool0, rho_cool0, name="coolant_outer")
    all_mats = [clad_mat, gap_mat, gt_mat, it_mat, cool_bot, cool_top, cool_outer]

    # Grid materials
    grid_mats = {{}}
    for g in SPEC["spacer_grids"]:
        m = make_material_from_recipe(recipes[g["material_role"]], t_cool0, name=g["name"], density_override=g["density_g_cm3"])
        grid_mats[g["name"]] = m
        all_mats.append(m)

    gt_set = {{(int(p[0]), int(p[1])) for p in SPEC["guide_tube_positions"]}}
    it_pos = tuple(SPEC["it_position"]) if SPEC.get("it_position") is not None else None
    pin_enr = SPEC["pin_enrichment_full"]
    vols_cm3 = SPEC["fuel_volumes_cm3"]

    # Shared radial surfaces
    s_rf = openmc.ZCylinder(r=r_fuel)
    s_rci = openmc.ZCylinder(r=r_clad_in)
    s_rco = openmc.ZCylinder(r=r_clad_out)
    s_rgti = openmc.ZCylinder(r=r_gt_in)
    s_rgto = openmc.ZCylinder(r=r_gt_out)
    s_riti = openmc.ZCylinder(r=r_it_in)
    s_rito = openmc.ZCylinder(r=r_it_out)

    # Box surfaces for radial domain
    x_min_val = 0.0 if quarter else -half_w
    x_max_val = half_w
    y_min_val = 0.0 if quarter else -half_w
    y_max_val = half_w

    s_xmin = openmc.XPlane(x0=x_min_val, boundary_type=SPEC["bc_x_min"])
    s_xmax = openmc.XPlane(x0=x_max_val, boundary_type=SPEC["bc_x_max"])
    s_ymin = openmc.YPlane(y0=y_min_val, boundary_type=SPEC["bc_y_min"])
    s_ymax = openmc.YPlane(y0=y_max_val, boundary_type=SPEC["bc_y_max"])
    radial_box = +s_xmin & -s_xmax & +s_ymin & -s_ymax

    # Active region z-planes + pin-by-pin cells per axial band
    z_act_bot = z_edges[0]
    z_act_top = z_edges[-1]
    z_planes_act = [openmc.ZPlane(z0=z) for z in z_edges]

    fuel_ids = [[[0 for _ in range(n_xy)] for _ in range(n_xy)] for _ in range(n_z)]
    cool_ids = [[[0 for _ in range(n_xy)] for _ in range(n_xy)] for _ in range(n_z)]
    active_fuel_mats = []
    active_cells = []
    outer_univ = openmc.Universe(name="outer_coolant", cells=[openmc.Cell(fill=cool_outer)])

    # Helper to find active spacer grid overlapping an axial level
    active_grids = [g for g in SPEC["spacer_grids"] if not g.get("out_of_core", False)]
    grid_box_cache = {{}}

    for k in range(n_z):
        z0, z1 = z_edges[k], z_edges[k + 1]
        z_mid = 0.5 * (z0 + z1)
        ov_grid = None
        for g in active_grids:
            if float(g["z_bot_cm"]) <= z_mid <= float(g["z_top_cm"]):
                ov_grid = g
                break
        if ov_grid is not None:
            hw = float(ov_grid["inner_half_width_cm"])
            if hw not in grid_box_cache:
                grid_box_cache[hw] = -openmc.model.RectangularPrism(2.0 * hw, 2.0 * hw)
            g_inside = grid_box_cache[hw]
            g_mat = grid_mats[ov_grid["name"]]
        else:
            g_inside = None
            g_mat = None

        lat = openmc.RectLattice(name=f"lat_z{{k:02d}}")
        lat.outer = outer_univ
        lat.lower_left = (-0.5 * pitch, -0.5 * pitch) if quarter else (-0.5 * n_rods * pitch, -0.5 * n_rods * pitch)
        lat.pitch = (pitch, pitch)

        # OpenMC RectLattice: r=0 is +y (top), r=n_xy-1 is -y (bottom).
        # PySubchannel / RectilinearMesh: my=0 is -y, my=n_xy-1 is +y.
        univ_rows = []
        for r in range(n_xy):
            my = (n_xy - 1) - r
            ry_full = (center + my) if quarter else my
            row_u = []
            for c in range(n_xy):
                mx = c
                rx_full = (center + mx) if quarter else mx
                tag = f"z{{k:02d}}_my{{my}}_mx{{mx}}"
                w_mat = cool_outer.clone()
                w_mat.name = f"cool_{{tag}}"
                all_mats.append(w_mat)
                cool_ids[k][my][mx] = int(w_mat.id)

                if (ry_full, rx_full) in gt_set:
                    is_it = it_pos is not None and (ry_full, rx_full) == it_pos
                    ri = s_riti if is_it else s_rgti
                    ro = s_rito if is_it else s_rgto
                    tm = it_mat if is_it else gt_mat
                    c_in = openmc.Cell(name=f"gt_in_{{tag}}", fill=w_mat, region=-ri)
                    c_tube = openmc.Cell(name=f"gt_{{tag}}", fill=tm, region=+ri & -ro)
                    if g_inside is not None:
                        c_co = openmc.Cell(name=f"cool_{{tag}}", fill=w_mat, region=+ro & g_inside)
                        c_gr = openmc.Cell(name=f"grid_{{tag}}", fill=g_mat, region=~g_inside)
                        u = openmc.Universe(cells=[c_in, c_tube, c_co, c_gr])
                    else:
                        c_co = openmc.Cell(name=f"cool_{{tag}}", fill=w_mat, region=+ro)
                        u = openmc.Universe(cells=[c_in, c_tube, c_co])
                else:
                    enr = float(pin_enr[ry_full][rx_full])
                    f_mat = make_uo2_fuel(recipes["fuel"], enr, t_fuel0, name=f"fuel_{{tag}}")
                    f_mat.volume = float(vols_cm3[k][my][mx])
                    f_mat.depletable = bool(SPEC["depletion_enabled"])
                    all_mats.append(f_mat)
                    active_fuel_mats.append(f_mat)
                    fuel_ids[k][my][mx] = int(f_mat.id)
                    c_f = openmc.Cell(name=f"fuel_{{tag}}", fill=f_mat, region=-s_rf)
                    c_g = openmc.Cell(name=f"gap_{{tag}}", fill=gap_mat, region=+s_rf & -s_rci)
                    c_c = openmc.Cell(name=f"clad_{{tag}}", fill=clad_mat, region=+s_rci & -s_rco)
                    if g_inside is not None:
                        c_co = openmc.Cell(name=f"cool_{{tag}}", fill=w_mat, region=+s_rco & g_inside)
                        c_gr = openmc.Cell(name=f"grid_{{tag}}", fill=g_mat, region=~g_inside)
                        u = openmc.Universe(cells=[c_f, c_g, c_c, c_co, c_gr])
                    else:
                        c_co = openmc.Cell(name=f"cool_{{tag}}", fill=w_mat, region=+s_rco)
                        u = openmc.Universe(cells=[c_f, c_g, c_c, c_co])
                row_u.append(u)
            univ_rows.append(row_u)
        lat.universes = univ_rows
        active_cells.append(
            openmc.Cell(
                name=f"active_band_{{k:02d}}",
                fill=lat,
                region=radial_box & +z_planes_act[k] & -z_planes_act[k + 1],
            )
        )

    # Lower & upper axial structural stacks
    extra_cells = []
    z_cursor = 0.0
    if float(SPEC["bottom_reflector_cm"]) > 0.0:
        z_next = z_cursor + float(SPEC["bottom_reflector_cm"])
        s0 = openmc.ZPlane(z0=z_cursor, boundary_type=SPEC["bc_z_min"])
        s1 = openmc.ZPlane(z0=z_next)
        extra_cells.append(openmc.Cell(name="bottom_reflector", fill=cool_bot, region=radial_box & +s0 & -s1))
        z_cursor = z_next
        z_bot_surface_set = True
    else:
        z_bot_surface_set = False

    def _add_homog_slab(name: str, height_cm: float, mat_role: str, metal_vf: float) -> None:
        nonlocal z_cursor, z_bot_surface_set
        if height_cm <= 0.0:
            return
        z_next = z_cursor + height_cm
        s0 = openmc.ZPlane(z0=z_cursor, boundary_type=SPEC["bc_z_min"]) if not z_bot_surface_set else openmc.ZPlane(z0=z_cursor)
        z_bot_surface_set = True
        s1 = openmc.ZPlane(z0=z_next)
        metal_m = make_material_from_recipe(recipes[mat_role], t_cool0, name=f"{{name}}_metal")
        water_vf = max(0.0, 1.0 - metal_vf)
        mix = openmc.Material.mix_materials([metal_m, cool_bot], [metal_vf, water_vf], "vo", name=f"{{name}}_mix")
        all_mats.append(mix)
        extra_cells.append(openmc.Cell(name=name, fill=mix, region=radial_box & +s0 & -s1))
        z_cursor = z_next

    if float(SPEC["lower_core_plate_cm"]) > 0.0:
        _add_homog_slab("lower_core_plate", float(SPEC["lower_core_plate_cm"]), "core_plate", 0.5)
    if float(SPEC["lower_nozzle_cm"]) > 0.0:
        h_n = float(SPEC["lower_nozzle_cm"])
        rho_n = float(recipes["nozzle"]["density_g_cm3"])
        m_n = float(SPEC["lower_nozzle_mass_g"])
        v_tot = (2.0 * half_w) ** 2 * h_n
        vf = min(max((m_n / max(rho_n, 1e-6)) / max(v_tot, 1e-6), 0.05), 0.95) if m_n > 0.0 else 0.35
        _add_homog_slab("lower_nozzle", h_n, "nozzle", vf)
    lo_rem = z_act_bot - z_cursor
    if lo_rem > 1.0e-5:
        s0 = openmc.ZPlane(z0=z_cursor, boundary_type=SPEC["bc_z_min"]) if not z_bot_surface_set else openmc.ZPlane(z0=z_cursor)
        z_bot_surface_set = True
        extra_cells.append(openmc.Cell(name="lower_gap_and_plugs", fill=cool_bot, region=radial_box & +s0 & -z_planes_act[0]))
    elif not z_bot_surface_set:
        z_planes_act[0].boundary_type = SPEC["bc_z_min"]

    z_cursor = z_act_top
    up_stack_cm = (
        float(SPEC["gas_plenum_cm"])
        + float(SPEC["upper_end_plug_cm"])
        + float(SPEC["upper_gap_cm"])
    )
    if up_stack_cm > 0.0:
        z_next = z_cursor + up_stack_cm
        s1 = openmc.ZPlane(z0=z_next)
        extra_cells.append(openmc.Cell(name="upper_plenum_and_gap", fill=cool_top, region=radial_box & +z_planes_act[-1] & -s1))
        z_cursor = z_next
        z_prev_s = s1
    else:
        z_prev_s = z_planes_act[-1]

    if float(SPEC["upper_nozzle_cm"]) > 0.0:
        h_n = float(SPEC["upper_nozzle_cm"])
        z_next = z_cursor + h_n
        s1 = openmc.ZPlane(z0=z_next)
        rho_n = float(recipes["nozzle"]["density_g_cm3"])
        m_n = float(SPEC["upper_nozzle_mass_g"])
        v_tot = (2.0 * half_w) ** 2 * h_n
        vf = min(max((m_n / max(rho_n, 1e-6)) / max(v_tot, 1e-6), 0.05), 0.95) if m_n > 0.0 else 0.35
        metal_m = make_material_from_recipe(recipes["nozzle"], t_cool0, name="upper_nozzle_metal")
        mix = openmc.Material.mix_materials([metal_m, cool_top], [vf, 1.0 - vf], "vo", name="upper_nozzle_mix")
        all_mats.append(mix)
        extra_cells.append(openmc.Cell(name="upper_nozzle", fill=mix, region=radial_box & +z_prev_s & -s1))
        z_cursor = z_next
        z_prev_s = s1

    if float(SPEC["upper_core_plate_cm"]) > 0.0:
        h_p = float(SPEC["upper_core_plate_cm"])
        z_next = z_cursor + h_p
        s1 = openmc.ZPlane(z0=z_next)
        metal_m = make_material_from_recipe(recipes["core_plate"], t_cool0, name="upper_plate_metal")
        mix = openmc.Material.mix_materials([metal_m, cool_top], [0.5, 0.5], "vo", name="upper_plate_mix")
        all_mats.append(mix)
        extra_cells.append(openmc.Cell(name="upper_core_plate", fill=mix, region=radial_box & +z_prev_s & -s1))
        z_cursor = z_next
        z_prev_s = s1

    if float(SPEC["top_reflector_cm"]) > 0.0:
        z_next = z_cursor + float(SPEC["top_reflector_cm"])
        s1 = openmc.ZPlane(z0=z_next, boundary_type=SPEC["bc_z_max"])
        extra_cells.append(openmc.Cell(name="top_reflector", fill=cool_top, region=radial_box & +z_prev_s & -s1))
    else:
        z_prev_s.boundary_type = SPEC["bc_z_max"]

    geometry = openmc.Geometry(openmc.Universe(name="root", cells=extra_cells + active_cells))
    materials = openmc.Materials(all_mats)

    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.batches = int(SPEC["batches"])
    settings.inactive = int(SPEC["inactive"])
    settings.particles = int(SPEC["particles"])
    if SPEC.get("seed") is not None:
        settings.seed = int(SPEC["seed"])
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box(
            lower_left=(x_min_val, y_min_val, z_act_bot),
            upper_right=(x_max_val, y_max_val, z_act_top),
        ),
        constraints={{"fissionable": True}},
    )
    settings.temperature = {{
        "default": t_cool0,
        "method": SPEC["temperature_method"],
        "range": tuple(float(v) for v in SPEC["temperature_range_k"]),
        "tolerance": float(SPEC["temperature_tolerance_k"]),
    }}
    if SPEC.get("entropy_mesh_enabled", True):
        em = openmc.RegularMesh()
        em.lower_left = (x_min_val, y_min_val, z_act_bot)
        em.upper_right = (x_max_val, y_max_val, z_act_top)
        em.dimension = tuple(int(v) for v in SPEC["entropy_mesh_dimension"])
        settings.entropy_mesh = em

    tallies = openmc.Tallies()
    if quarter:
        x_grid = (
            [0.0, 0.5 * pitch] + [0.5 * pitch + i * pitch for i in range(1, n_xy - 1)] + [half_w]
            if n_xy > 1
            else [0.0, half_w]
        )
    else:
        x_grid = (
            [-half_w] + [-0.5 * n_rods * pitch + i * pitch for i in range(1, n_xy)] + [half_w]
            if n_xy > 1
            else [-half_w, half_w]
        )
    y_grid = list(x_grid)
    pin_mesh = openmc.RectilinearMesh(name="pin_power_3d_mesh")
    pin_mesh.x_grid = x_grid
    pin_mesh.y_grid = y_grid
    pin_mesh.z_grid = z_edges

    t_pin = openmc.Tally(name="pin_power_3d")
    t_pin.filters = [openmc.MeshFilter(pin_mesh)]
    scores = [SPEC["power_score"]]
    if "kappa-fission" not in scores:
        scores.append("kappa-fission")
    t_pin.scores = scores
    tallies.append(t_pin)

    if SPEC.get("fuel_flux_2g", True) and active_fuel_mats:
        e_flt = openmc.EnergyFilter([0.0, float(SPEC["energy_cutoff_ev"]), 20.0e6])
        t_ff = openmc.Tally(name="pin_fuel_flux_2g")
        t_ff.filters = [openmc.MaterialFilter(active_fuel_mats), e_flt]
        t_ff.scores = ["flux"]
        tallies.append(t_ff)

    if SPEC.get("axial_flux_central_pin", False):
        e_flt = openmc.EnergyFilter([0.0, float(SPEC["energy_cutoff_ev"]), 20.0e6])
        ax_m = openmc.RegularMesh(name="axial_flux_central_mesh")
        ax_m.lower_left = (0.0 if quarter else -0.5 * pitch, 0.0 if quarter else -0.5 * pitch, 0.0)
        ax_m.upper_right = (0.5 * pitch, 0.5 * pitch, z_act_top + float(SPEC["top_reflector_cm"]))
        ax_m.dimension = (1, 1, max(n_z, 50))
        t_ax = openmc.Tally(name="axial_flux_central_pin")
        t_ax.filters = [openmc.MeshFilter(ax_m), e_flt]
        t_ax.scores = ["flux"]
        tallies.append(t_ax)

    if SPEC.get("radial_flux_midplane", False):
        e_flt = openmc.EnergyFilter([0.0, float(SPEC["energy_cutoff_ev"]), 20.0e6])
        zm = 0.5 * (z_act_bot + z_act_top)
        rm = openmc.RegularMesh(name="radial_midplane_mesh")
        rm.lower_left = (x_min_val, y_min_val, zm - 5.0)
        rm.upper_right = (x_max_val, y_max_val, zm + 5.0)
        rm.dimension = (40, 40, 1)
        t_rad = openmc.Tally(name="radial_flux_midplane")
        t_rad.filters = [openmc.MeshFilter(rm), e_flt]
        t_rad.scores = ["flux"]
        tallies.append(t_rad)

    model = openmc.Model(geometry=geometry, materials=materials, settings=settings, tallies=tallies)
    model.export_to_xml()

    mat_map = {{
        "n_axial": n_z,
        "n_xy": n_xy,
        "n_rods": n_rods,
        "quarter_symmetry": quarter,
        "index_order": "z_my_mx_with_my0_at_center_or_minus_y",
        "z_edges_active_m": [float(v) for v in SPEC["z_edges_active_m"]],
        "fuel_ids": fuel_ids,
        "cool_ids": cool_ids,
        "bottom_reflector_id": int(cool_bot.id),
        "top_reflector_id": int(cool_top.id),
        "outer_coolant_id": int(cool_outer.id),
        "pin_power_tally_id": int(t_pin.id),
        "fuel_flux_tally_name": "pin_fuel_flux_2g",
        "fuel_volumes_cm3": vols_cm3,
        "heavy_metal_mass_g": SPEC["heavy_metal_mass_g"],
    }}
    Path("material_map.json").write_text(json.dumps(mat_map, indent=2), encoding="utf-8")
    print(f"OpenMC XMLs built: {{len(all_mats)}} materials, n_z={{n_z}}, n_xy={{n_xy}}, quarter={{quarter}}.")


if __name__ == "__main__":
    main()
'''


def render_extract_statepoint_py(spec: OpenMCModelSpec) -> str:
    """Render `extract_statepoint.py` to convert HDF5 tallies into host-friendly `.npz`/`.json`."""
    return f'''"""Auto-generated OpenMC statepoint extractor (zero host h5py dependency)."""

from __future__ import annotations

import glob
import json
import os
import re
from pathlib import Path

import numpy as np
import openmc

PREFERRED_SCORE = {spec.power_score!r}


def find_latest_statepoint(directory: str = ".") -> str:
    candidates = glob.glob(os.path.join(directory, "statepoint.*.h5"))
    if not candidates:
        raise FileNotFoundError(f"No statepoint.*.h5 found in '{{directory}}'.")

    def batch_num(path_str: str) -> int:
        m = re.search(r"statepoint\\.(\\d+)\\.h5$", path_str)
        return int(m.group(1)) if m else -1

    return max(candidates, key=batch_num)


def main() -> None:
    sp_path = find_latest_statepoint(".")
    mat_map = json.loads(Path("material_map.json").read_text(encoding="utf-8"))
    with openmc.StatePoint(sp_path) as sp:
        t_pin = sp.get_tally(name="pin_power_3d")
        score_used = PREFERRED_SCORE if PREFERRED_SCORE in t_pin.scores else t_pin.scores[0]
        s_idx = t_pin.get_score_index(score_used)
        mesh = t_pin.find_filter(openmc.MeshFilter).mesh
        nx, ny, nz = (int(d) for d in mesh.dimension)
        pin_mean = np.asarray(t_pin.mean[:, 0, s_idx], dtype=np.float64).reshape((nz, ny, nx))
        pin_std = np.asarray(t_pin.std_dev[:, 0, s_idx], dtype=np.float64).reshape((nz, ny, nx))
        z_edges_m = np.asarray(mat_map["z_edges_active_m"], dtype=np.float64)

        payload = {{"pin_mean": pin_mean, "pin_std": pin_std, "z_edges_m": z_edges_m}}

        try:
            t_ff = sp.get_tally(name=mat_map.get("fuel_flux_tally_name", "pin_fuel_flux_2g"))
            mat_axis = en_axis = None
            mat_bins = None
            for idx_f, flt in enumerate(t_ff.filters):
                if isinstance(flt, openmc.MaterialFilter):
                    mat_axis = idx_f
                    mat_bins = [int(b) for b in flt.bins]
                elif isinstance(flt, openmc.EnergyFilter):
                    en_axis = idx_f
            if mat_axis is not None and en_axis is not None and mat_bins is not None:
                s_fi = t_ff.get_score_index("flux")
                shapes_ff = [len(f.bins) for f in t_ff.filters]
                m_nd = np.asarray(t_ff.mean[:, 0, s_fi], dtype=np.float64).reshape(*shapes_ff)
                sd_nd = np.asarray(t_ff.std_dev[:, 0, s_fi], dtype=np.float64).reshape(*shapes_ff)
                if mat_axis != 0:
                    m_nd = np.moveaxis(m_nd, [mat_axis, en_axis], [0, 1])
                    sd_nd = np.moveaxis(sd_nd, [mat_axis, en_axis], [0, 1])
                id_to_pos = {{}}
                for kz in range(nz):
                    for my_i in range(ny):
                        for mx_i in range(nx):
                            fid = int(mat_map["fuel_ids"][kz][my_i][mx_i])
                            if fid > 0:
                                id_to_pos[fid] = (kz, my_i, mx_i)
                f_th = np.zeros((nz, ny, nx), dtype=np.float64)
                f_th_s = np.zeros((nz, ny, nx), dtype=np.float64)
                f_fa = np.zeros((nz, ny, nx), dtype=np.float64)
                f_fa_s = np.zeros((nz, ny, nx), dtype=np.float64)
                for bi, mid in enumerate(mat_bins):
                    pos = id_to_pos.get(mid)
                    if pos is not None:
                        f_th[pos] = m_nd[bi, 0]
                        f_th_s[pos] = sd_nd[bi, 0]
                        f_fa[pos] = m_nd[bi, 1]
                        f_fa_s[pos] = sd_nd[bi, 1]
                payload["flux_th_raw"] = f_th
                payload["flux_th_std"] = f_th_s
                payload["flux_fast_raw"] = f_fa
                payload["flux_fast_std"] = f_fa_s
        except Exception:
            pass

        keff_val = float(sp.keff.nominal_value)
        keff_std = float(sp.keff.std_dev)

    np.savez("extracted_tallies.npz", **payload)
    meta = {{
        "statepoint": os.path.basename(sp_path),
        "k_eff": keff_val,
        "k_eff_std": keff_std,
        "score_used": score_used,
        "shape": [nz, ny, nx],
    }}
    Path("extracted_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Extracted {{meta['statepoint']}}: k_eff={{keff_val:.5f}} +/- {{keff_std:.5f}}")


if __name__ == "__main__":
    main()
'''


def render_step_depletion_py(spec: OpenMCModelSpec) -> str:
    """Render `step_depletion.py` using `openmc.deplete` for `per_step` and `boc_fixed` modes."""
    return f'''"""Auto-generated OpenMC depletion step runner for case '{spec.case_name}'."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import openmc
import openmc.deplete as deplete

INTEGRATORS = {{
    "predictor": deplete.PredictorIntegrator,
    "cecm": deplete.CECMIntegrator,
    "epc_rk4": deplete.EPCRK4Integrator,
    "cf4": deplete.CF4Integrator,
    "si_celi": deplete.SICELIIntegrator,
}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step-index", type=int, default=None, help="Run a single step (per_step TH coupling).")
    parser.add_argument("--all-steps", action="store_true", help="Run all depletion steps (boc_fixed TH).")
    parser.add_argument("--chain-file", type=str, default=None)
    args = parser.parse_args()

    spec = json.loads(Path("openmc_case_spec.json").read_text(encoding="utf-8"))
    chain_file = args.chain_file or spec.get("chain_file")
    if not chain_file:
        raise FileNotFoundError("Depletion chain_file not specified.")

    model = openmc.Model.from_xml()
    timesteps = [float(x) for x in spec["depletion_timesteps"]]
    units = spec.get("depletion_units", "MWd/kg")
    power_w = float(spec["model_power_w"])
    integrator_cls = INTEGRATORS[spec.get("depletion_integrator", "predictor")]

    prev = deplete.Results("depletion_results.h5") if (args.step_index is not None and args.step_index > 0 and Path("depletion_results.h5").is_file()) else None
    op = deplete.CoupledOperator(
        model,
        chain_file=chain_file,
        normalization_mode=spec.get("depletion_normalization_mode", "fission-q"),
        prev_results=prev,
    )
    if args.all_steps or args.step_index is None:
        integ = integrator_cls(op, timesteps, power=power_w, timestep_units=units)
    else:
        idx = int(args.step_index)
        integ = integrator_cls(op, [timesteps[idx]], power=power_w, timestep_units=units)
    integ.integrate()

    res = deplete.Results("depletion_results.h5")
    times_s, keff_arr = res.get_keff()
    out = {{
        "times_s": [float(t) for t in times_s],
        "k_eff": [float(k[0]) for k in keff_arr],
        "k_eff_std": [float(k[1]) for k in keff_arr],
    }}
    Path("burnup_step.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    # Export depleted material compositions back to materials.xml for next TH-coupled step
    final_mats = res.export_to_materials(-1)
    final_mats.export_to_xml("materials.xml")
    print(f"Depletion complete: final k_eff={{out['k_eff'][-1]:.5f}} +/- {{out['k_eff_std'][-1]:.5f}}")


if __name__ == "__main__":
    main()
'''


def _run_build_model_script(
    openmc_dir: Path,
    backend: str,
    *,
    docker_image: str,
    nuclear_data_xs: Path | None,
    runner_fn: Any | None = None,
) -> tuple[bool, str]:
    """Execute `build_model.py` using native Python or Docker."""
    if backend == "native":
        cmd = [sys.executable, "build_model.py"]
        env = dict(os.environ)
        if nuclear_data_xs is not None:
            env["OPENMC_CROSS_SECTIONS"] = str(nuclear_data_xs)
        if runner_fn is not None:
            rc = int(runner_fn(cmd, openmc_dir))
        else:
            proc = subprocess.run(cmd, cwd=openmc_dir, env=env, capture_output=True, text=True, check=False)
            rc = int(proc.returncode)
            if rc != 0:
                return False, f"Native build_model.py failed (exit {rc}): {proc.stderr.strip()}"
        return rc == 0, "XML files materialized via native OpenMC."

    if backend == "docker":
        cmd = ["docker", "run", "--rm", "-v", f"{openmc_dir.resolve()}:/work", "-w", "/work"]
        if nuclear_data_xs is not None and nuclear_data_xs.parent.exists():
            cmd.extend(["-v", f"{nuclear_data_xs.parent.resolve()}:/nuclear_data:ro"])
            cmd.extend(["-e", f"OPENMC_CROSS_SECTIONS=/nuclear_data/{nuclear_data_xs.name}"])
        cmd.extend([docker_image, "python3", "build_model.py"])
        if runner_fn is not None:
            rc = int(runner_fn(cmd, openmc_dir))
        else:
            proc = subprocess.run(cmd, cwd=openmc_dir, capture_output=True, text=True, check=False)
            rc = int(proc.returncode)
            if rc != 0:
                return False, f"Docker build_model.py failed (exit {rc}): {proc.stderr.strip()}"
        return rc == 0, f"XML files materialized via Docker ({docker_image})."

    return False, (
        "OpenMC scripts generated and ready for HPC transfer "
        "(neither native `openmc` nor `docker` was selected/available to materialize XMLs)."
    )


def prepare_openmc_case(
    sim: SimulationInput,
    *,
    built: BuiltSimulation | None = None,
    output_dir: str | Path | None = None,
    workdir: str | Path | None = None,
    backend_override: str | None = None,
    nuclear_data_override: str | Path | None = None,
    docker_image_override: str | None = None,
    runner_fn: Any | None = None,
) -> OpenMCPreparedCase:
    """Compile TH geometry + neutronics into OpenMC scripts (and XMLs when backend allows)."""
    built_eff = built if built is not None else build_simulation(sim)
    res_dir, omc_dir = resolve_openmc_dirs(sim, output_dir=output_dir, workdir=workdir)
    res_dir.mkdir(parents=True, exist_ok=True)
    omc_dir.mkdir(parents=True, exist_ok=True)

    spec: Any
    build_py_text: str
    extract_py_text: str
    if sim.mode == "core":
        from pysubchannel.coupling.openmc.core_builder import (
            compile_openmc_core_model_spec,
            render_core_build_model_py,
            render_core_extract_statepoint_py,
        )

        spec = compile_openmc_core_model_spec(sim, built_eff, nuclear_data_override=nuclear_data_override)
        build_py_text = render_core_build_model_py(spec)
        extract_py_text = render_core_extract_statepoint_py(spec)
    else:
        spec = compile_openmc_model_spec(sim, built_eff, nuclear_data_override=nuclear_data_override)
        build_py_text = render_build_model_py(spec)
        extract_py_text = render_extract_statepoint_py(spec)

    spec_path = omc_dir / "openmc_case_spec.json"
    build_py = omc_dir / "build_model.py"
    extract_py = omc_dir / "extract_statepoint.py"
    spec_path.write_text(json.dumps(spec.to_json_dict(), indent=2), encoding="utf-8")
    build_py.write_text(build_py_text, encoding="utf-8")
    extract_py.write_text(extract_py_text, encoding="utf-8")
    generated: list[Path] = [spec_path, build_py, extract_py]

    if spec.depletion_enabled:
        dep_py = omc_dir / "step_depletion.py"
        dep_py.write_text(render_step_depletion_py(spec), encoding="utf-8")
        generated.append(dep_py)

    cp = sim.coupling
    req_backend = backend_override or (cp.openmc_backend if cp is not None else None) or ""
    fallback_drv = cp.openmc_driver if cp is not None else "auto"
    resolved_backend = resolve_effective_backend(req_backend, fallback_driver=fallback_drv)
    docker_img = docker_image_override or (cp.openmc_docker_image if cp is not None else "openmc/openmc:latest")
    xs_path = Path(spec.cross_sections) if spec.cross_sections else None

    xml_ok = False
    msg = (
        "OpenMC Python scripts generated and ready for execution/HPC transfer "
        f"(backend={resolved_backend})."
    )
    if resolved_backend in ("native", "docker") and (xs_path is not None or runner_fn is not None):
        xml_ok, msg = _run_build_model_script(
            omc_dir,
            resolved_backend,
            docker_image=docker_img,
            nuclear_data_xs=xs_path,
            runner_fn=runner_fn,
        )
        for xml_name in ("geometry.xml", "materials.xml", "settings.xml", "tallies.xml", "material_map.json"):
            xp = omc_dir / xml_name
            if xp.is_file():
                generated.append(xp)
    elif resolved_backend in ("native", "docker") and xs_path is None:
        msg = (
            "OpenMC scripts generated cleanly. Set `neutronics.cross_sections` or "
            "`OPENMC_CROSS_SECTIONS` to materialize XMLs automatically."
        )

    return OpenMCPreparedCase(
        case_name=spec.case_name,
        result_dir=res_dir,
        openmc_dir=omc_dir,
        spec=spec,
        backend_requested=req_backend or fallback_drv,
        backend_resolved=resolved_backend,
        xml_generated=xml_ok,
        status="xml_ready" if xml_ok else "scripts_ready",
        generated_files=tuple(generated),
        message=msg,
    )
