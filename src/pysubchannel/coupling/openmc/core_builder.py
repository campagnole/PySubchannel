"""Core-mode single-file OpenMC model compiler and script generator (Ring 3).

Compiles a validated core ``SimulationInput`` + ``BuiltSimulation`` (containing a
multi-scale ``CoreModel``) into a self-contained ``OpenMCCoreModelSpec`` with zero
geometry mismatch between thermal-hydraulics and neutronics.

Supports:
  - ``lumped_1ch``, ``lumped_4ch``, 2-way ``zoom_assemblies``, ``pin_by_pin``
  - Heterogeneous ``assembly_types`` (distinct pin pitches, radii, grids, fuel specs)
  - ``full`` and ``quarter`` symmetry (both odd and even core grids)
  - ``coupling_granularity``: ``match_th`` | ``assembly`` | ``pin_by_pin``
  - Steel baffle plates, radial water reflector, optional cylindrical core barrel
  - RCCA control-rod absorber cylinders synchronized with ``upper_nozzle.spider``
  - Exact per-zone fuel volumes and heavy-metal masses for 2G flux & depletion
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pysubchannel.core.database import MaterialDatabase
from pysubchannel.coupling.openmc.builder import (
    _UO2_HM_MASS_FRACTION,
    OpenMCMaterialSpec,
    OpenMCSpacerGridSleeve,
    _parse_grid_density_gcc,
    _parse_grid_mass_g,
    _resolve_material_recipe,
    resolve_nuclear_data_file,
)
from pysubchannel.io.input_file import (
    NeutronicsInput,
    SimulationInput,
)
from pysubchannel.io.runner import BuiltSimulation


@dataclass(frozen=True)
class OpenMCCoreAssemblyTypeSpec:
    """Resolved per-assembly-type geometry and material metadata (OpenMC cm / g/cm^3)."""

    type_id: int
    name: str
    n_rods: int
    pitch_cm: float
    wall_distance_cm: float
    r_fuel_cm: float
    r_clad_in_cm: float
    r_clad_out_cm: float
    r_gt_in_cm: float
    r_gt_out_cm: float
    r_it_in_cm: float
    r_it_out_cm: float
    guide_tube_positions: tuple[tuple[int, int], ...]  # (ry, rx)
    it_position: tuple[int, int] | None
    spacer_grids: tuple[OpenMCSpacerGridSleeve, ...]
    fuel_material_role: str
    clad_material_role: str
    fuel_density_g_cm3: float
    pin_enrichment_override: tuple[tuple[float, ...], ...] | None = None


@dataclass(frozen=True)
class OpenMCCoreZoneSpec:
    """Single OpenMC fuel/coolant feedback zone mapped conservatively to CoreModel rods."""

    zone_id: int
    slot_index: int
    ay: int
    ax: int
    assembly_type_id: int
    enrichment_wt: float
    n_fuel_equiv: float
    r_fuel_cm: float
    fuel_density_g_cm3: float
    fuel_material_role: str
    # CoreModel rod_topology indices receiving power / providing feedback for this zone
    rod_indices: tuple[int, ...]
    # Relative weights summing to 1.0 matching rod_indices
    rod_weights: tuple[float, ...]
    # If pin_by_pin granularity splits a coarse rod across pins, record (ry, rx)
    local_pin_rc: tuple[int, int] | None = None


@dataclass(frozen=True)
class OpenMCCoreSlotSpec:
    """Active assembly slot placed inside the outer core OpenMC RectLattice."""

    slot_index: int
    ay: int
    ax: int
    lat_r: int  # OpenMC RectLattice row (0 = +y)
    lat_c: int  # OpenMC RectLattice col (0 = -x)
    fidelity: str
    assembly_type_id: int
    assembly_type_name: str
    enrichment_wt: float
    rcca_insertion: float
    area_fraction: float
    n_fuel_equiv: float
    # (n_rods_t, n_rods_t) in (ry, rx): >=0 zone_id, -1 guide/IT, -2 clipped quarter
    pin_to_zone_map: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class OpenMCCoreModelSpec:
    """Complete single-source OpenMC full/quarter/multi-scale core specification."""

    case_name: str
    mode: str  # always "core"
    core_grid_shape: tuple[int, int]  # (n_ay, n_ax)
    core_mask: tuple[tuple[bool, ...], ...]
    quarter_symmetry: bool
    symmetry_factor: float  # 1.0 or 4.0
    lat_ay_start: int
    lat_ax_start: int
    n_lat_y: int
    n_lat_x: int
    assembly_pitch_cm: float
    lat_lower_left_cm: tuple[float, float]
    outer_half_width_x_cm: float
    outer_half_width_y_cm: float
    baffle_thickness_cm: float
    baffle_material_role: str
    radial_reflector_thickness_cm: float
    core_barrel_inner_radius_cm: float | None
    core_barrel_outer_radius_cm: float | None
    coupling_granularity: str  # "match_th" | "assembly" | "pin_by_pin"
    active_height_m: float
    z_edges_active_m: tuple[float, ...]
    z_edges_active_cm: tuple[float, ...]
    n_axial: int
    axial_mesh_mode: str
    # Axial structures [cm]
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
    # Control rods
    control_rods_enabled: bool
    control_rods_sync_with_spider: bool
    absorber_material_role: str
    absorber_radius_cm: float
    # Types, slots, zones
    assembly_types: tuple[OpenMCCoreAssemblyTypeSpec, ...]
    slots: tuple[OpenMCCoreSlotSpec, ...]
    zones: tuple[OpenMCCoreZoneSpec, ...]
    n_zones: int
    # Exact volumes [cm^3] and HM masses [g] in (n_axial, n_zones)
    zone_volumes_cm3: tuple[tuple[float, ...], ...]
    zone_hm_mass_g: tuple[tuple[float, ...], ...]
    # Materials & coolant
    boron_ppm: float
    b10_atom_fraction: float
    coolant_s_alpha_beta: str | None
    t_fuel_init_k: float
    t_cool_init_k: float
    t_clad_init_k: float
    t_gap_init_k: float
    rho_cool_init_g_cm3: float
    materials: dict[str, OpenMCMaterialSpec]
    # BCs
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
    # Powers [W]
    total_power_w: float
    model_power_w: float
    bypass_gamma_heating_fraction: float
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


def _build_type_sleeves(
    grids: tuple[Any, ...],
    z_act_bot_cm: float,
    n_rods: int,
    pitch_cm: float,
    r_clad_out_cm: float,
    materials_dict: dict[str, OpenMCMaterialSpec],
    db: MaterialDatabase,
    include_spacer_grids: bool,
    sg_overrides: dict[int, dict[str, Any]],
    type_prefix: str,
) -> tuple[OpenMCSpacerGridSleeve, ...]:
    if not include_spacer_grids or not grids:
        return ()
    sleeves: list[OpenMCSpacerGridSleeve] = []
    for idx, g in enumerate(grids):
        ovr = sg_overrides.get(idx, {})
        z_bot_cm = z_act_bot_cm + (float(g.z_center) - 0.5 * float(g.strap_height)) * 1.0e2
        z_top_cm = z_act_bot_cm + (float(g.z_center) + 0.5 * float(g.strap_height)) * 1.0e2
        h_cm = max(z_top_cm - z_bot_cm, 1.0e-4)
        is_end = g.grid_type.strip().lower() in ("support", "end") or idx == 0
        role = "spacer_grid_end" if is_end else "spacer_grid_default"
        if "material" in ovr:
            crole = f"{type_prefix}_grid_mat_{idx}"
            materials_dict[crole] = _resolve_material_recipe(crole, str(ovr["material"]).strip().lower(), db, None)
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
            a_free = pitch_cm * pitch_cm - math.pi * r_clad_out_cm * r_clad_out_cm
            area_strap = eps * max(a_free, 0.1 * pitch_cm * pitch_cm)
        inner_hw_cm = 0.5 * math.sqrt(max(pitch_cm * pitch_cm - area_strap, 4.0 * r_clad_out_cm * r_clad_out_cm))
        sleeves.append(
            OpenMCSpacerGridSleeve(
                name=f"{type_prefix}_grid_{idx + 1}_{g.grid_type}",
                z_bot_cm=z_bot_cm,
                z_top_cm=z_top_cm,
                inner_half_width_cm=inner_hw_cm,
                material_role=role,
                density_g_cm3=dens_g,
                out_of_core=False,
            )
        )
    return tuple(sleeves)


def compile_openmc_core_model_spec(
    sim: SimulationInput,
    built: BuiltSimulation,
    *,
    nuclear_data_override: str | Path | None = None,
) -> OpenMCCoreModelSpec:
    """Compile a multi-scale core ``BuiltSimulation`` + ``NeutronicsInput`` with zero mismatch."""
    if sim.mode != "core" or built.core_model is None or sim.core is None:
        raise ValueError("compile_openmc_core_model_spec requires `geometry.type: core`.")
    neut = sim.neutronics or NeutronicsInput()
    core_m = built.core_model
    core_in = sim.core
    geom = built.session.geom
    fspec = built.fuel_spec
    topo = core_m.rod_topology
    n_ay, n_ax = core_m.core_grid_shape
    quarter = core_m.symmetry == "quarter"
    if neut.symmetry != core_m.symmetry:
        raise ValueError(
            f"`neutronics.symmetry` ('{neut.symmetry}') must match `geometry.symmetry` ('{core_m.symmetry}')."
        )
    lat_ay_start = n_ay // 2 if quarter else 0
    lat_ax_start = n_ax // 2 if quarter else 0
    n_lat_y = n_ay - lat_ay_start
    n_lat_x = n_ax - lat_ax_start

    p_assy_m = float(core_m.assembly_pitch)
    p_assy_cm = p_assy_m * 1.0e2
    lat_ll_x_cm = (lat_ax_start - 0.5 * n_ax) * p_assy_cm
    lat_ll_y_cm = (lat_ay_start - 0.5 * n_ay) * p_assy_cm

    ncore = neut.core
    baffle_t_cm = float(ncore.baffle_thickness) * 1.0e2
    rad_refl_cm = float(ncore.radial_reflector_thickness) * 1.0e2
    outer_hw_x_cm = 0.5 * n_ax * p_assy_cm + rad_refl_cm
    outer_hw_y_cm = 0.5 * n_ay * p_assy_cm + rad_refl_cm
    cb_ir_cm = float(ncore.core_barrel_inner_radius) * 1.0e2 if ncore.core_barrel_inner_radius is not None else None
    cb_or_cm = float(ncore.core_barrel_outer_radius) * 1.0e2 if ncore.core_barrel_outer_radius is not None else None

    # Axial structures
    ax = neut.axial_structures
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
        z_edges_active_m = np.linspace(0.0, float(core_m.height), n_axial + 1, dtype=np.float64)
    else:
        z_edges_active_m = np.asarray(geom.z_nodes, dtype=np.float64) - float(geom.z_nodes[0])
        n_axial = int(z_edges_active_m.size - 1)
    z_edges_active_cm = z_act_bot_cm + z_edges_active_m * 1.0e2
    dz_cm = np.diff(z_edges_active_cm)

    # Material DB lookup (Ring 0A)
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
        def_fuel_dens_gcc = float(neut.materials.fuel.density) * 1.0e-3
    elif sim.fuel.fuel_porosity is not None and fuel_db_spec.thermal_conductivity.law == "fink_maxwell_eucken":
        p_ref = fuel_db_spec.thermal_conductivity.porosity
        rho_td = float(fuel_db_spec.density_ref) / max(1.0 - p_ref, 1.0e-6)
        def_fuel_dens_gcc = rho_td * (1.0 - float(sim.fuel.fuel_porosity)) * 1.0e-3
    else:
        def_fuel_dens_gcc = float(fuel_db_spec.density_ref) * 1.0e-3

    gap_dens_gcc = (
        float(neut.materials.gap_density) * 1.0e-3
        if neut.materials.gap_density is not None
        else float(db.get(neut.materials.gap).density_ref) * 1.0e-3
    )

    def _build_fuel_recipe(role: str, mat_k: str, dens_gcc: float) -> OpenMCMaterialSpec:
        rec = _resolve_material_recipe(
            role,
            mat_k,
            db,
            neut.materials.fuel.custom_composition or ov_map.get(role) or ov_map.get("fuel"),
            density_override_g_cm3=dens_gcc,
        )
        if neut.materials.fuel.u234_to_u235 is not None or neut.materials.fuel.u236_to_u235 is not None:
            rec = OpenMCMaterialSpec(
                role=rec.role,
                name=rec.name,
                density_g_cm3=rec.density_g_cm3,
                composition_kind=rec.composition_kind,
                elements=rec.elements,
                nuclides=rec.nuclides,
                s_alpha_beta=rec.s_alpha_beta,
                u234_to_u235=float(neut.materials.fuel.u234_to_u235) if neut.materials.fuel.u234_to_u235 is not None else rec.u234_to_u235,
                u236_to_u235=float(neut.materials.fuel.u236_to_u235) if neut.materials.fuel.u236_to_u235 is not None else rec.u236_to_u235,
            )
        return rec

    materials_dict: dict[str, OpenMCMaterialSpec] = {
        "fuel": _build_fuel_recipe("fuel", fuel_mat_key, def_fuel_dens_gcc),
        "cladding": _resolve_material_recipe("cladding", clad_mat_key, db, ov_map.get("cladding")),
        "gap": _resolve_material_recipe("gap", neut.materials.gap, db, ov_map.get("gap"), density_override_g_cm3=gap_dens_gcc),
        "guide_tube": _resolve_material_recipe("guide_tube", gt_mat_key, db, ov_map.get("guide_tube")),
        "instrument_tube": _resolve_material_recipe("instrument_tube", it_mat_key, db, ov_map.get("instrument_tube")),
        "spacer_grid_default": _resolve_material_recipe("spacer_grid_default", neut.materials.spacer_grid_default, db, ov_map.get("spacer_grid_default")),
        "spacer_grid_end": _resolve_material_recipe("spacer_grid_end", neut.materials.spacer_grid_end, db, ov_map.get("spacer_grid_end")),
        "nozzle": _resolve_material_recipe("nozzle", neut.materials.nozzle, db, ov_map.get("nozzle")),
        "core_plate": _resolve_material_recipe("core_plate", neut.materials.core_plate, db, ov_map.get("core_plate")),
        "baffle": _resolve_material_recipe("baffle", ncore.baffle_material, db, ov_map.get("baffle")),
    }
    cr = neut.control_rods
    if cr.enabled:
        materials_dict["absorber"] = _resolve_material_recipe("absorber", cr.absorber_material, db, ov_map.get("absorber"))

    # Per-assembly-type definitions from sim.core & core_m
    sg_overrides = {int(s["index"]): s for s in ax.spacer_grid_specs if "index" in s}
    type_in_by_name = {t.name: t for t in core_in.assembly_types}
    type_pin_enr_by_name = {k: v for k, v in neut.materials.fuel.assembly_pin_enrichment_maps}
    type_enr_by_name = {k: v for k, v in neut.materials.fuel.assembly_type_enrichments}
    assy_enr_dict = {k: v for k, v in (neut.materials.fuel.assembly_enrichment_map or ())}
    assy_enr_mat = neut.materials.fuel.assembly_enrichment_matrix

    type_specs_out: list[OpenMCCoreAssemblyTypeSpec] = []
    for tid, tname in enumerate(core_m.assembly_type_names):
        t_in = type_in_by_name.get(tname)
        b_in = t_in.assembly if t_in is not None else core_in.assembly
        t_fspec = core_m.type_fuel_specs[tid] if tid < len(core_m.type_fuel_specs) else None
        eff_fspec = t_fspec if t_fspec is not None else fspec
        n_r_t = int(b_in.n_rods)
        p_t_cm = float(b_in.pitch) * 1.0e2
        wd_t_cm = float(b_in.wall_distance if b_in.wall_distance is not None else 0.5 * b_in.pitch) * 1.0e2
        scale_t = float(b_in.rod_diameter) / 9.50e-3
        if eff_fspec is not None:
            rf_cm = float(eff_fspec.r_fuel) * 1.0e2
            rci_cm = float(eff_fspec.r_clad_inner) * 1.0e2
            rco_cm = float(eff_fspec.r_clad_outer) * 1.0e2
        else:
            rf_cm = 4.096e-3 * scale_t * 1.0e2
            rci_cm = 4.180e-3 * scale_t * 1.0e2
            rco_cm = 0.5 * float(b_in.rod_diameter) * 1.0e2
        gt_d = float(b_in.guide_tube_diameter) if b_in.guide_tube_diameter is not None else float(b_in.rod_diameter)
        r_gt_out_cm = 0.5 * gt_d * 1.0e2
        r_gt_in_cm = float(ax.guide_tube_inner_diameter) * 0.5 * 1.0e2 if ax.guide_tube_inner_diameter is not None else 0.93 * r_gt_out_cm
        r_it_out_cm = float(ax.instrument_tube_outer_diameter) * 0.5 * 1.0e2 if ax.instrument_tube_outer_diameter is not None else r_gt_out_cm
        r_it_in_cm = float(ax.instrument_tube_inner_diameter) * 0.5 * 1.0e2 if ax.instrument_tube_inner_diameter is not None else r_gt_in_cm

        if t_fspec is not None:
            fm_role = f"fuel_type_{tid}"
            cm_role = f"clad_type_{tid}"
            t_dens = float(db.get(t_fspec.fuel_material).density_ref) * 1.0e-3
            materials_dict[fm_role] = _build_fuel_recipe(fm_role, t_fspec.fuel_material, t_dens)
            materials_dict[cm_role] = _resolve_material_recipe(cm_role, t_fspec.clad_material, db, None)
        else:
            fm_role = "fuel"
            cm_role = "cladding"
            t_dens = def_fuel_dens_gcc

        gt_pos = tuple((int(ry), int(rx)) for ry, rx in b_in.guide_tube_positions)
        if not gt_pos and b_in.guide_tube_arrangement == "center":
            gt_pos = ((n_r_t // 2, n_r_t // 2),)
        elif not gt_pos and built.assembly is not None and tid == 0:
            gt_m = built.assembly.guide_tube_mask()
            gt_pos = tuple(
                (int(ry), int(rx)) for ry in range(n_r_t) for rx in range(n_r_t) if bool(gt_m[ry, rx])
            )
        it_pos = ax.instrument_tube_position
        if it_pos is None and n_r_t == 17 and (8, 8) in gt_pos:
            it_pos = (8, 8)

        t_grids = built.assembly.spacer_grids if (tid == 0 and built.assembly is not None) else ()
        sleeves_t = _build_type_sleeves(
            t_grids,
            z_act_bot_cm,
            n_r_t,
            p_t_cm,
            rco_cm,
            materials_dict,
            db,
            ax.include_spacer_grids,
            sg_overrides,
            f"t{tid}",
        )
        type_specs_out.append(
            OpenMCCoreAssemblyTypeSpec(
                type_id=tid,
                name=tname,
                n_rods=n_r_t,
                pitch_cm=p_t_cm,
                wall_distance_cm=wd_t_cm,
                r_fuel_cm=rf_cm,
                r_clad_in_cm=rci_cm,
                r_clad_out_cm=rco_cm,
                r_gt_in_cm=r_gt_in_cm,
                r_gt_out_cm=r_gt_out_cm,
                r_it_in_cm=r_it_in_cm,
                r_it_out_cm=r_it_out_cm,
                guide_tube_positions=gt_pos,
                it_position=it_pos,
                spacer_grids=sleeves_t,
                fuel_material_role=fm_role,
                clad_material_role=cm_role,
                fuel_density_g_cm3=t_dens,
                pin_enrichment_override=type_pin_enr_by_name.get(tname),
            )
        )

    # Resolve per-rod fuel radius for exact volume calculation
    if fspec is not None:
        r_fuel_rod_m, _, _, _ = core_m.resolve_rod_fuel_arrays(fspec)
    else:
        r_fuel_rod_m = np.full(topo.n_rods, type_specs_out[0].r_fuel_cm * 1.0e-2, dtype=np.float64)

    # Build enrichment & RCCA insertion per slot
    cr_ins_dict = {k: v for k, v in cr.insertions}
    gran = ncore.coupling_granularity.strip().lower()
    tol = 1.0e-9

    # Index active TH rods per slot
    rods_by_slot: dict[int, list[int]] = {}
    for r_idx in range(topo.n_rods):
        if bool(topo.rod_is_guide_tube[r_idx]) or float(topo.rod_power_scale[r_idx]) <= 0.0:
            continue
        s_idx = int(topo.rod_assembly_idx[r_idx])
        rods_by_slot.setdefault(s_idx, []).append(r_idx)

    zones: list[OpenMCCoreZoneSpec] = []
    slots_out: list[OpenMCCoreSlotSpec] = []

    for slot in core_m.assembly_slots:
        ts = type_specs_out[slot.assembly_type_id]
        n_r_t = ts.n_rods
        gt_set = set(ts.guide_tube_positions)
        if (slot.ay, slot.ax) in assy_enr_dict:
            slot_enr = float(assy_enr_dict[(slot.ay, slot.ax)])
        elif assy_enr_mat is not None:
            slot_enr = float(assy_enr_mat[slot.ay][slot.ax])
        elif slot.assembly_type in type_enr_by_name:
            slot_enr = float(type_enr_by_name[slot.assembly_type])
        else:
            slot_enr = float(neut.materials.fuel.enrichment_wt)

        if cr.enabled:
            if (slot.ay, slot.ax) in cr_ins_dict:
                rcca_ins = float(cr_ins_dict[(slot.ay, slot.ax)])
            elif cr.sync_with_spider:
                rcca_ins = float(slot.spider_insertion)
            else:
                rcca_ins = float(cr.default_insertion)
        else:
            rcca_ins = 0.0

        ay_y0_full = (slot.ay - 0.5 * n_ay) * p_assy_m
        ax_x0_full = (slot.ax - 0.5 * n_ax) * p_assy_m
        p_t_m = ts.pitch_cm * 1.0e-2
        wd_t_m = ts.wall_distance_cm * 1.0e-2
        pin_map_2d: list[list[int]] = [[-1] * n_r_t for _ in range(n_r_t)]
        slot_rods = rods_by_slot.get(slot.slot_index, [])

        # Determine clipped vs active pins in full/quarter domain
        pin_weights: dict[tuple[int, int], float] = {}
        for ry in range(n_r_t):
            py_nom = ay_y0_full + wd_t_m + ry * p_t_m
            for rx in range(n_r_t):
                px_nom = ax_x0_full + wd_t_m + rx * p_t_m
                if quarter and (py_nom < -tol or px_nom < -tol):
                    pin_map_2d[ry][rx] = -2
                    continue
                if (ry, rx) in gt_set:
                    pin_map_2d[ry][rx] = -1
                    continue
                fy = 0.5 if (quarter and abs(py_nom) <= tol) else 1.0
                fx = 0.5 if (quarter and abs(px_nom) <= tol) else 1.0
                pin_weights[(ry, rx)] = fx * fy

        def _pin_enr(ry_i: int, rx_i: int, s_enr: float = slot_enr, t_spec: OpenMCCoreAssemblyTypeSpec = ts) -> float:
            if t_spec.pin_enrichment_override is not None:
                return float(t_spec.pin_enrichment_override[ry_i][rx_i])
            return float(s_enr)

        if gran == "assembly" or (gran == "match_th" and slot.fidelity == "lumped_1ch"):
            n_feq = float(sum(float(topo.rod_power_scale[r]) for r in slot_rods))
            if n_feq <= 0.0:
                n_feq = float(sum(pin_weights.values()))
            w_r = tuple(float(topo.rod_power_scale[r]) / max(n_feq, 1.0e-30) for r in slot_rods)
            zid = len(zones)
            zones.append(
                OpenMCCoreZoneSpec(
                    zone_id=zid,
                    slot_index=slot.slot_index,
                    ay=slot.ay,
                    ax=slot.ax,
                    assembly_type_id=slot.assembly_type_id,
                    enrichment_wt=slot_enr,
                    n_fuel_equiv=n_feq,
                    r_fuel_cm=ts.r_fuel_cm,
                    fuel_density_g_cm3=ts.fuel_density_g_cm3,
                    fuel_material_role=ts.fuel_material_role,
                    rod_indices=tuple(slot_rods),
                    rod_weights=w_r,
                )
            )
            for ry, rx in pin_weights:
                pin_map_2d[ry][rx] = zid

        elif gran == "match_th" and slot.fidelity == "pin_by_pin":
            rod_by_ij: dict[tuple[int, int], int] = {
                (int(topo.rod_local_ij[r, 0]), int(topo.rod_local_ij[r, 1])): r for r in slot_rods
            }
            for (ry, rx), _pw_sym in sorted(pin_weights.items()):
                r_found = rod_by_ij.get((ry, rx))
                if r_found is None:
                    pin_map_2d[ry][rx] = -2
                    continue
                zid = len(zones)
                zones.append(
                    OpenMCCoreZoneSpec(
                        zone_id=zid,
                        slot_index=slot.slot_index,
                        ay=slot.ay,
                        ax=slot.ax,
                        assembly_type_id=slot.assembly_type_id,
                        enrichment_wt=_pin_enr(ry, rx),
                        n_fuel_equiv=float(topo.rod_power_scale[r_found]),
                        r_fuel_cm=float(r_fuel_rod_m[r_found]) * 1.0e2,
                        fuel_density_g_cm3=ts.fuel_density_g_cm3,
                        fuel_material_role=ts.fuel_material_role,
                        rod_indices=(r_found,),
                        rod_weights=(1.0,),
                        local_pin_rc=(ry, rx),
                    )
                )
                pin_map_2d[ry][rx] = zid

        elif gran == "match_th" and slot.fidelity == "lumped_4ch":
            # Assign each active pin to the nearest coarse rod in slot_rods
            rod_xy = topo.rod_xy
            pins_by_rod: dict[int, list[tuple[int, int]]] = {r: [] for r in slot_rods}
            for ry, rx in sorted(pin_weights.keys()):
                px = ax_x0_full + wd_t_m + rx * p_t_m
                py = ay_y0_full + wd_t_m + ry * p_t_m
                best_r = min(
                    slot_rods,
                    key=lambda r_i: (float(rod_xy[r_i, 0]) - px) ** 2 + (float(rod_xy[r_i, 1]) - py) ** 2,
                )
                pins_by_rod[best_r].append((ry, rx))
            for r_idx in slot_rods:
                zid = len(zones)
                zones.append(
                    OpenMCCoreZoneSpec(
                        zone_id=zid,
                        slot_index=slot.slot_index,
                        ay=slot.ay,
                        ax=slot.ax,
                        assembly_type_id=slot.assembly_type_id,
                        enrichment_wt=slot_enr,
                        n_fuel_equiv=float(topo.rod_power_scale[r_idx]),
                        r_fuel_cm=float(r_fuel_rod_m[r_idx]) * 1.0e2,
                        fuel_density_g_cm3=ts.fuel_density_g_cm3,
                        fuel_material_role=ts.fuel_material_role,
                        rod_indices=(r_idx,),
                        rod_weights=(1.0,),
                    )
                )
                for ry, rx in pins_by_rod[r_idx]:
                    pin_map_2d[ry][rx] = zid

        else:
            # gran == "pin_by_pin" over a lumped_1ch / lumped_4ch / pin_by_pin slot
            if slot.fidelity == "pin_by_pin":
                rod_by_ij = {
                    (int(topo.rod_local_ij[r, 0]), int(topo.rod_local_ij[r, 1])): r for r in slot_rods
                }
                for (ry, rx), _pw_sym in sorted(pin_weights.items()):
                    r_found = rod_by_ij.get((ry, rx))
                    if r_found is None:
                        pin_map_2d[ry][rx] = -2
                        continue
                    zid = len(zones)
                    zones.append(
                        OpenMCCoreZoneSpec(
                            zone_id=zid,
                            slot_index=slot.slot_index,
                            ay=slot.ay,
                            ax=slot.ax,
                            assembly_type_id=slot.assembly_type_id,
                            enrichment_wt=_pin_enr(ry, rx),
                            n_fuel_equiv=float(topo.rod_power_scale[r_found]),
                            r_fuel_cm=float(r_fuel_rod_m[r_found]) * 1.0e2,
                            fuel_density_g_cm3=ts.fuel_density_g_cm3,
                            fuel_material_role=ts.fuel_material_role,
                            rod_indices=(r_found,),
                            rod_weights=(1.0,),
                            local_pin_rc=(ry, rx),
                        )
                    )
                    pin_map_2d[ry][rx] = zid
            else:
                rod_xy = topo.rod_xy
                for (ry, rx), pw_sym in sorted(pin_weights.items()):
                    px = ax_x0_full + wd_t_m + rx * p_t_m
                    py = ay_y0_full + wd_t_m + ry * p_t_m
                    best_r = min(
                        slot_rods,
                        key=lambda r_i: (float(rod_xy[r_i, 0]) - px) ** 2 + (float(rod_xy[r_i, 1]) - py) ** 2,
                    )
                    zid = len(zones)
                    zones.append(
                        OpenMCCoreZoneSpec(
                            zone_id=zid,
                            slot_index=slot.slot_index,
                            ay=slot.ay,
                            ax=slot.ax,
                            assembly_type_id=slot.assembly_type_id,
                            enrichment_wt=_pin_enr(ry, rx),
                            n_fuel_equiv=float(pw_sym),
                            r_fuel_cm=ts.r_fuel_cm,
                            fuel_density_g_cm3=ts.fuel_density_g_cm3,
                            fuel_material_role=ts.fuel_material_role,
                            rod_indices=(best_r,),
                            rod_weights=(1.0,),
                            local_pin_rc=(ry, rx),
                        )
                    )
                    pin_map_2d[ry][rx] = zid

        lat_r = (n_lat_y - 1) - (slot.ay - lat_ay_start)
        lat_c = slot.ax - lat_ax_start
        slots_out.append(
            OpenMCCoreSlotSpec(
                slot_index=slot.slot_index,
                ay=slot.ay,
                ax=slot.ax,
                lat_r=int(lat_r),
                lat_c=int(lat_c),
                fidelity=slot.fidelity,
                assembly_type_id=slot.assembly_type_id,
                assembly_type_name=slot.assembly_type,
                enrichment_wt=slot_enr,
                rcca_insertion=rcca_ins,
                area_fraction=float(slot.area_fraction),
                n_fuel_equiv=float(slot.n_fuel_rods_equiv),
                pin_to_zone_map=tuple(tuple(row) for row in pin_map_2d),
            )
        )

    # Exact per-zone fuel volumes [cm^3] and heavy metal mass [g] in (n_axial, n_zones)
    zone_vols: list[tuple[float, ...]] = []
    zone_hm: list[tuple[float, ...]] = []
    for k in range(n_axial):
        dz_k = float(dz_cm[k])
        row_v: list[float] = []
        row_m: list[float] = []
        for z in zones:
            v_cm3 = z.n_fuel_equiv * math.pi * z.r_fuel_cm * z.r_fuel_cm * dz_k
            m_g = v_cm3 * z.fuel_density_g_cm3 * _UO2_HM_MASS_FRACTION
            row_v.append(float(v_cm3))
            row_m.append(float(m_g))
        zone_vols.append(tuple(row_v))
        zone_hm.append(tuple(row_m))

    # Initial temperatures and coolant density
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

    model_power_w = (
        float(np.sum(built.q_ch_base * geom.dz[:, None]))
        if built.q_ch_base is not None
        else float(sim.operating.total_power or 1.0e6) / core_m.symmetry_factor
    )
    total_power_w = model_power_w * float(core_m.symmetry_factor)
    bypass_gamma = (
        float(core_m.bypass_spec.gamma_heating_fraction)
        if (core_m.bypass_spec is not None and core_m.bypass_channel_id is not None)
        else 0.0
    )

    ent_dim = neut.entropy_mesh_dimension or (min(max(n_lat_x * 2, 4), 20), min(max(n_lat_y * 2, 4), 20), min(max(n_axial, 8), 20))
    xs_file = resolve_nuclear_data_file(nuclear_data_override, neut, base_dir=sim.base_dir)
    chain_raw = neut.depletion.chain_file or os.environ.get("OPENMC_CHAIN_FILE")
    chain_resolved = (
        str((sim.base_dir / chain_raw).resolve())
        if (chain_raw and sim.base_dir and not Path(chain_raw).is_absolute())
        else (str(Path(chain_raw).expanduser().resolve()) if chain_raw else None)
    )

    bc = neut.boundary_conditions
    return OpenMCCoreModelSpec(
        case_name=sim.case.name,
        mode="core",
        core_grid_shape=(int(n_ay), int(n_ax)),
        core_mask=tuple(tuple(bool(v) for v in row) for row in core_m.core_mask),
        quarter_symmetry=quarter,
        symmetry_factor=float(core_m.symmetry_factor),
        lat_ay_start=int(lat_ay_start),
        lat_ax_start=int(lat_ax_start),
        n_lat_y=int(n_lat_y),
        n_lat_x=int(n_lat_x),
        assembly_pitch_cm=p_assy_cm,
        lat_lower_left_cm=(float(lat_ll_x_cm), float(lat_ll_y_cm)),
        outer_half_width_x_cm=float(outer_hw_x_cm),
        outer_half_width_y_cm=float(outer_hw_y_cm),
        baffle_thickness_cm=baffle_t_cm,
        baffle_material_role="baffle",
        radial_reflector_thickness_cm=rad_refl_cm,
        core_barrel_inner_radius_cm=cb_ir_cm,
        core_barrel_outer_radius_cm=cb_or_cm,
        coupling_granularity=gran,
        active_height_m=float(core_m.height),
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
        control_rods_enabled=bool(cr.enabled),
        control_rods_sync_with_spider=bool(cr.sync_with_spider),
        absorber_material_role="absorber",
        absorber_radius_cm=float(cr.absorber_radius) * 1.0e2,
        assembly_types=tuple(type_specs_out),
        slots=tuple(slots_out),
        zones=tuple(zones),
        n_zones=len(zones),
        zone_volumes_cm3=tuple(zone_vols),
        zone_hm_mass_g=tuple(zone_hm),
        boron_ppm=float(neut.materials.coolant.boron_ppm),
        b10_atom_fraction=float(neut.materials.coolant.b10_atom_fraction),
        coolant_s_alpha_beta=neut.materials.coolant.s_alpha_beta,
        t_fuel_init_k=t_fuel_init,
        t_cool_init_k=t_cool_init,
        t_clad_init_k=t_clad_init,
        t_gap_init_k=t_gap_init,
        rho_cool_init_g_cm3=rho_cool_init_gcc,
        materials=materials_dict,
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
        total_power_w=total_power_w,
        model_power_w=model_power_w,
        bypass_gamma_heating_fraction=bypass_gamma,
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


def render_core_build_model_py(spec: OpenMCCoreModelSpec) -> str:
    """Render a self-contained core ``build_model.py`` reading ``openmc_case_spec.json``."""
    return f'''"""Auto-generated single-file OpenMC core model builder for '{spec.case_name}'.

Geometry, nested assembly lattices, heterogeneous types, baffle/reflector, and
RCCA control rods are inherited directly from PySubchannel's CoreModel (zero mismatch).
"""

from __future__ import annotations

import json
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
    quarter = bool(SPEC["quarter_symmetry"])
    n_ay, n_ax = (int(v) for v in SPEC["core_grid_shape"])
    core_mask = SPEC["core_mask"]
    ay0 = int(SPEC["lat_ay_start"])
    ax0 = int(SPEC["lat_ax_start"])
    n_lat_y = int(SPEC["n_lat_y"])
    n_lat_x = int(SPEC["n_lat_x"])
    p_assy = float(SPEC["assembly_pitch_cm"])
    hw_x = float(SPEC["outer_half_width_x_cm"])
    hw_y = float(SPEC["outer_half_width_y_cm"])
    baffle_t = float(SPEC["baffle_thickness_cm"])
    z_edges = [float(z) for z in SPEC["z_edges_active_cm"]]
    n_z = len(z_edges) - 1
    n_zones = int(SPEC["n_zones"])
    h_act_cm = z_edges[-1] - z_edges[0]

    t_fuel0 = float(SPEC["t_fuel_init_k"])
    t_cool0 = float(SPEC["t_cool_init_k"])
    t_clad0 = float(SPEC["t_clad_init_k"])
    t_gap0 = float(SPEC["t_gap_init_k"])
    rho_cool0 = float(SPEC["rho_cool_init_g_cm3"])

    recipes = SPEC["materials"]
    gap_mat = make_material_from_recipe(recipes["gap"], t_gap0, name="gap_gas")
    gt_mat = make_material_from_recipe(recipes["guide_tube"], t_cool0, name="guide_tube")
    it_mat = make_material_from_recipe(recipes["instrument_tube"], t_cool0, name="instrument_tube")
    baffle_mat = make_material_from_recipe(recipes[SPEC["baffle_material_role"]], t_cool0, name="core_baffle")
    cool_bot = make_borated_water(t_cool0, rho_cool0, name="coolant_bottom_reflector")
    cool_top = make_borated_water(t_cool0, rho_cool0, name="coolant_top_reflector")
    cool_rad = make_borated_water(t_cool0, rho_cool0, name="coolant_radial_reflector")
    all_mats = [gap_mat, gt_mat, it_mat, baffle_mat, cool_bot, cool_top, cool_rad]

    abs_mat = None
    s_rabs = None
    if SPEC.get("control_rods_enabled", False):
        abs_mat = make_material_from_recipe(recipes[SPEC["absorber_material_role"]], t_cool0, name="rcca_absorber")
        all_mats.append(abs_mat)
        s_rabs = openmc.ZCylinder(r=float(SPEC["absorber_radius_cm"]))

    # Per-type surfaces, cladding, and grid materials
    type_objs = {{}}
    for ts in SPEC["assembly_types"]:
        tid = int(ts["type_id"])
        c_mat = make_material_from_recipe(recipes[ts["clad_material_role"]], t_clad0, name=f"clad_t{{tid}}")
        all_mats.append(c_mat)
        g_mats = {{}}
        for g in ts["spacer_grids"]:
            gm = make_material_from_recipe(recipes[g["material_role"]], t_cool0, name=g["name"], density_override=g["density_g_cm3"])
            g_mats[g["name"]] = gm
            all_mats.append(gm)
        type_objs[tid] = {{
            "spec": ts,
            "clad": c_mat,
            "grid_mats": g_mats,
            "s_rf": openmc.ZCylinder(r=float(ts["r_fuel_cm"])),
            "s_rci": openmc.ZCylinder(r=float(ts["r_clad_in_cm"])),
            "s_rco": openmc.ZCylinder(r=float(ts["r_clad_out_cm"])),
            "s_rgti": openmc.ZCylinder(r=float(ts["r_gt_in_cm"])),
            "s_rgto": openmc.ZCylinder(r=float(ts["r_gt_out_cm"])),
            "s_riti": openmc.ZCylinder(r=float(ts["r_it_in_cm"])),
            "s_rito": openmc.ZCylinder(r=float(ts["r_it_out_cm"])),
            "gt_set": {{(int(p[0]), int(p[1])) for p in ts["guide_tube_positions"]}},
            "it_pos": tuple(ts["it_position"]) if ts.get("it_position") is not None else None,
        }}

    x_min_val = 0.0 if quarter else -hw_x
    x_max_val = hw_x
    y_min_val = 0.0 if quarter else -hw_y
    y_max_val = hw_y
    s_xmin = openmc.XPlane(x0=x_min_val, boundary_type=SPEC["bc_x_min"])
    s_xmax = openmc.XPlane(x0=x_max_val, boundary_type=SPEC["bc_x_max"])
    s_ymin = openmc.YPlane(y0=y_min_val, boundary_type=SPEC["bc_y_min"])
    s_ymax = openmc.YPlane(y0=y_max_val, boundary_type=SPEC["bc_y_max"])
    radial_box = +s_xmin & -s_xmax & +s_ymin & -s_ymax

    # Optional cylindrical core barrel planes
    cb_ir = SPEC.get("core_barrel_inner_radius_cm")
    cb_or = SPEC.get("core_barrel_outer_radius_cm")
    barrel_reg = None
    if cb_ir is not None and cb_or is not None:
        s_bir = openmc.ZCylinder(r=float(cb_ir))
        s_bor = openmc.ZCylinder(r=float(cb_or))
        barrel_reg = +s_bir & -s_bor

    # Pre-build reflector + baffle plate universes for inactive mask slots
    rad_refl_univ = openmc.Universe(name="radial_reflector", cells=[openmc.Cell(fill=cool_rad)])

    def _make_inactive_univ(ay_i: int, ax_i: int) -> openmc.Universe:
        if baffle_t <= 0.0:
            return rad_refl_univ
        has_l = ax_i - 1 >= 0 and bool(core_mask[ay_i][ax_i - 1])
        has_r = ax_i + 1 < n_ax and bool(core_mask[ay_i][ax_i + 1])
        has_b = ay_i - 1 >= 0 and bool(core_mask[ay_i - 1][ax_i])
        has_t = ay_i + 1 < n_ay and bool(core_mask[ay_i + 1][ax_i])
        if not (has_l or has_r or has_b or has_t):
            return rad_refl_univ
        hp = 0.5 * p_assy
        plate_regs = []
        if has_l:
            plate_regs.append(-openmc.XPlane(x0=-hp + baffle_t))
        if has_r:
            plate_regs.append(+openmc.XPlane(x0=hp - baffle_t))
        if has_b:
            plate_regs.append(-openmc.YPlane(y0=-hp + baffle_t))
        if has_t:
            plate_regs.append(+openmc.YPlane(y0=hp - baffle_t))
        u_reg = plate_regs[0]
        for pr in plate_regs[1:]:
            u_reg = u_reg | pr
        c_b = openmc.Cell(name=f"baffle_{{ay_i}}_{{ax_i}}", fill=baffle_mat, region=u_reg)
        c_w = openmc.Cell(name=f"refl_{{ay_i}}_{{ax_i}}", fill=cool_rad, region=~u_reg)
        return openmc.Universe(cells=[c_b, c_w])

    # Pre-build fuel/coolant materials for each (k, zone_id)
    zones = SPEC["zones"]
    zone_vols = SPEC["zone_volumes_cm3"]
    fuel_ids = [[0 for _ in range(n_zones)] for _ in range(n_z)]
    cool_ids = [[0 for _ in range(n_zones)] for _ in range(n_z)]
    fuel_mats_kz = [[None for _ in range(n_zones)] for _ in range(n_z)]
    cool_mats_kz = [[None for _ in range(n_zones)] for _ in range(n_z)]
    active_fuel_mats = []
    for k in range(n_z):
        for z in zones:
            zid = int(z["zone_id"])
            fm = make_uo2_fuel(recipes[z["fuel_material_role"]], float(z["enrichment_wt"]), t_fuel0, name=f"fuel_z{{k:02d}}_Z{{zid:04d}}")
            fm.volume = float(zone_vols[k][zid])
            fm.depletable = bool(SPEC["depletion_enabled"])
            cm = cool_rad.clone()
            cm.name = f"cool_z{{k:02d}}_Z{{zid:04d}}"
            all_mats.extend([fm, cm])
            active_fuel_mats.append(fm)
            fuel_ids[k][zid] = int(fm.id)
            cool_ids[k][zid] = int(cm.id)
            fuel_mats_kz[k][zid] = fm
            cool_mats_kz[k][zid] = cm

    slot_by_rc = {{(int(s["lat_r"]), int(s["lat_c"])): s for s in SPEC["slots"]}}
    z_planes_act = [openmc.ZPlane(z0=z) for z in z_edges]
    z_act_bot = z_edges[0]
    z_act_top = z_edges[-1]
    grid_box_cache = {{}}
    active_cells = []

    for k in range(n_z):
        z_mid_act = 0.5 * (z_edges[k] + z_edges[k + 1]) - z_act_bot
        core_lat = openmc.RectLattice(name=f"core_lat_z{{k:02d}}")
        core_lat.outer = rad_refl_univ
        core_lat.lower_left = tuple(float(v) for v in SPEC["lat_lower_left_cm"])
        core_lat.pitch = (p_assy, p_assy)

        rows_u = []
        for lr in range(n_lat_y):
            ay_i = ay0 + (n_lat_y - 1 - lr)
            row_u = []
            for lc in range(n_lat_x):
                ax_i = ax0 + lc
                slot = slot_by_rc.get((lr, lc))
                if slot is None:
                    row_u.append(_make_inactive_univ(ay_i, ax_i))
                    continue

                to = type_objs[int(slot["assembly_type_id"])]
                ts = to["spec"]
                n_r = int(ts["n_rods"])
                p_pin = float(ts["pitch_cm"])
                rcca_ins = float(slot["rcca_insertion"])
                rod_in_band = (
                    abs_mat is not None
                    and s_rabs is not None
                    and rcca_ins > 0.0
                    and z_mid_act >= (1.0 - rcca_ins) * h_act_cm
                )
                ov_grid = None
                for g in ts["spacer_grids"]:
                    if float(g["z_bot_cm"]) <= 0.5 * (z_edges[k] + z_edges[k + 1]) <= float(g["z_top_cm"]):
                        ov_grid = g
                        break
                if ov_grid is not None:
                    hw_g = float(ov_grid["inner_half_width_cm"])
                    if hw_g not in grid_box_cache:
                        grid_box_cache[hw_g] = -openmc.model.RectangularPrism(2.0 * hw_g, 2.0 * hw_g)
                    g_inside = grid_box_cache[hw_g]
                    g_mat = to["grid_mats"][ov_grid["name"]]
                else:
                    g_inside = None
                    g_mat = None

                # Representative coolant material for guide tubes in this slot
                pin_map = slot["pin_to_zone_map"]
                rep_zid = next((int(v) for rr in pin_map for v in rr if int(v) >= 0), 0)
                w_gt = cool_mats_kz[k][rep_zid]

                pin_lat = openmc.RectLattice(name=f"pinlat_z{{k:02d}}_s{{slot['slot_index']}}")
                pin_lat.outer = openmc.Universe(cells=[openmc.Cell(fill=w_gt)])
                pin_lat.lower_left = (-0.5 * n_r * p_pin, -0.5 * n_r * p_pin)
                pin_lat.pitch = (p_pin, p_pin)

                p_rows = []
                for pr in range(n_r):
                    ry = (n_r - 1) - pr
                    p_row = []
                    for pc in range(n_r):
                        rx = pc
                        zid = int(pin_map[ry][rx])
                        if (ry, rx) in to["gt_set"]:
                            is_it = to["it_pos"] is not None and (ry, rx) == to["it_pos"]
                            ri = to["s_riti"] if is_it else to["s_rgti"]
                            ro = to["s_rito"] if is_it else to["s_rgto"]
                            tm = it_mat if is_it else gt_mat
                            cells_gt = []
                            if rod_in_band and not is_it:
                                cells_gt.append(openmc.Cell(fill=abs_mat, region=-s_rabs))
                                cells_gt.append(openmc.Cell(fill=w_gt, region=+s_rabs & -ri))
                            else:
                                cells_gt.append(openmc.Cell(fill=w_gt, region=-ri))
                            cells_gt.append(openmc.Cell(fill=tm, region=+ri & -ro))
                            if g_inside is not None:
                                cells_gt.append(openmc.Cell(fill=w_gt, region=+ro & g_inside))
                                cells_gt.append(openmc.Cell(fill=g_mat, region=~g_inside))
                            else:
                                cells_gt.append(openmc.Cell(fill=w_gt, region=+ro))
                            p_row.append(openmc.Universe(cells=cells_gt))
                        elif zid >= 0:
                            fm = fuel_mats_kz[k][zid]
                            cm = cool_mats_kz[k][zid]
                            cells_p = [
                                openmc.Cell(fill=fm, region=-to["s_rf"]),
                                openmc.Cell(fill=gap_mat, region=+to["s_rf"] & -to["s_rci"]),
                                openmc.Cell(fill=to["clad"], region=+to["s_rci"] & -to["s_rco"]),
                            ]
                            if g_inside is not None:
                                cells_p.append(openmc.Cell(fill=cm, region=+to["s_rco"] & g_inside))
                                cells_p.append(openmc.Cell(fill=g_mat, region=~g_inside))
                            else:
                                cells_p.append(openmc.Cell(fill=cm, region=+to["s_rco"]))
                            p_row.append(openmc.Universe(cells=cells_p))
                        else:
                            # Clipped outside quarter symmetry plane
                            p_row.append(openmc.Universe(cells=[openmc.Cell(fill=cool_rad)]))
                    p_rows.append(p_row)
                pin_lat.universes = p_rows
                row_u.append(openmc.Universe(cells=[openmc.Cell(fill=pin_lat)]))
            rows_u.append(row_u)
        core_lat.universes = rows_u
        if barrel_reg is not None:
            b_band = radial_box & barrel_reg & +z_planes_act[k] & -z_planes_act[k + 1]
            c_band = radial_box & ~barrel_reg & +z_planes_act[k] & -z_planes_act[k + 1]
            active_cells.append(openmc.Cell(name=f"core_barrel_z{{k:02d}}", fill=baffle_mat, region=b_band))
            active_cells.append(openmc.Cell(name=f"active_core_z{{k:02d}}", fill=core_lat, region=c_band))
        else:
            active_cells.append(
                openmc.Cell(
                    name=f"active_core_z{{k:02d}}",
                    fill=core_lat,
                    region=radial_box & +z_planes_act[k] & -z_planes_act[k + 1],
                )
            )

    extra_cells = []
    if float(SPEC["bottom_reflector_cm"]) > 0.0:
        s0 = openmc.ZPlane(z0=0.0, boundary_type=SPEC["bc_z_min"])
        extra_cells.append(openmc.Cell(name="bottom_reflector", fill=cool_bot, region=radial_box & +s0 & -z_planes_act[0]))
    else:
        z_planes_act[0].boundary_type = SPEC["bc_z_min"]

    z_top_tot = z_act_top + float(SPEC["gas_plenum_cm"]) + float(SPEC["upper_end_plug_cm"]) + float(SPEC["upper_gap_cm"]) + float(SPEC["upper_nozzle_cm"]) + float(SPEC["upper_core_plate_cm"]) + float(SPEC["top_reflector_cm"])
    if z_top_tot > z_act_top + 1.0e-6:
        s_top = openmc.ZPlane(z0=z_top_tot, boundary_type=SPEC["bc_z_max"])
        extra_cells.append(openmc.Cell(name="top_reflector", fill=cool_top, region=radial_box & +z_planes_act[-1] & -s_top))
    else:
        z_planes_act[-1].boundary_type = SPEC["bc_z_max"]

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
    t_pow = openmc.Tally(name="zone_power_3d")
    t_pow.filters = [openmc.MaterialFilter(active_fuel_mats)]
    scores = [SPEC["power_score"]]
    if "kappa-fission" not in scores:
        scores.append("kappa-fission")
    t_pow.scores = scores
    tallies.append(t_pow)

    if SPEC.get("fuel_flux_2g", True) and active_fuel_mats:
        e_flt = openmc.EnergyFilter([0.0, float(SPEC["energy_cutoff_ev"]), 20.0e6])
        t_ff = openmc.Tally(name="zone_fuel_flux_2g")
        t_ff.filters = [openmc.MaterialFilter(active_fuel_mats), e_flt]
        t_ff.scores = ["flux"]
        tallies.append(t_ff)

    model = openmc.Model(geometry=geometry, materials=materials, settings=settings, tallies=tallies)
    model.export_to_xml()

    mat_map = {{
        "mode": "core",
        "n_axial": n_z,
        "n_zones": n_zones,
        "z_edges_active_m": [float(v) for v in SPEC["z_edges_active_m"]],
        "fuel_ids": fuel_ids,
        "cool_ids": cool_ids,
        "bottom_reflector_id": int(cool_bot.id),
        "top_reflector_id": int(cool_top.id),
        "radial_reflector_id": int(cool_rad.id),
        "zone_power_tally_id": int(t_pow.id),
        "fuel_flux_tally_name": "zone_fuel_flux_2g",
        "zone_volumes_cm3": zone_vols,
        "zone_hm_mass_g": SPEC["zone_hm_mass_g"],
    }}
    Path("material_map.json").write_text(json.dumps(mat_map, indent=2), encoding="utf-8")
    print(f"OpenMC core XMLs built: {{len(all_mats)}} materials, n_z={{n_z}}, n_zones={{n_zones}}, quarter={{quarter}}.")


if __name__ == "__main__":
    main()
'''


def render_core_extract_statepoint_py(spec: OpenMCCoreModelSpec) -> str:
    """Render core ``extract_statepoint.py`` mapping ``MaterialFilter`` bins to ``(n_z, n_zones)``."""
    return f'''"""Auto-generated OpenMC core statepoint extractor (zero host h5py dependency)."""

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
    n_z = int(mat_map["n_axial"])
    n_zones = int(mat_map["n_zones"])
    fuel_ids = mat_map["fuel_ids"]
    id_to_kz = {{int(fuel_ids[k][z]): (k, z) for k in range(n_z) for z in range(n_zones)}}

    with openmc.StatePoint(sp_path) as sp:
        t_pow = sp.get_tally(name="zone_power_3d")
        score_used = PREFERRED_SCORE if PREFERRED_SCORE in t_pow.scores else t_pow.scores[0]
        s_idx = t_pow.get_score_index(score_used)
        mat_flt = t_pow.find_filter(openmc.MaterialFilter)
        z_mean = np.zeros((n_z, n_zones), dtype=np.float64)
        z_std = np.zeros((n_z, n_zones), dtype=np.float64)
        for bi, mid in enumerate(mat_flt.bins):
            pos = id_to_kz.get(int(mid))
            if pos is not None:
                z_mean[pos] = float(t_pow.mean[bi, 0, s_idx])
                z_std[pos] = float(t_pow.std_dev[bi, 0, s_idx])

        payload = {{
            "zone_mean": z_mean,
            "zone_std": z_std,
            "z_edges_m": np.asarray(mat_map["z_edges_active_m"], dtype=np.float64),
        }}

        try:
            t_ff = sp.get_tally(name=mat_map.get("fuel_flux_tally_name", "zone_fuel_flux_2g"))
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
                f_th = np.zeros((n_z, n_zones), dtype=np.float64)
                f_th_s = np.zeros((n_z, n_zones), dtype=np.float64)
                f_fa = np.zeros((n_z, n_zones), dtype=np.float64)
                f_fa_s = np.zeros((n_z, n_zones), dtype=np.float64)
                for bi, mid in enumerate(mat_bins):
                    pos = id_to_kz.get(mid)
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
        "shape": [n_z, n_zones],
    }}
    Path("extracted_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Extracted {{meta['statepoint']}}: k_eff={{keff_val:.5f}} +/- {{keff_std:.5f}}")


if __name__ == "__main__":
    main()
'''
