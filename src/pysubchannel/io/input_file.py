"""OpenMC-style single-file declarative input layer with 'banana' diagnostics.

Loads, validates, and serializes complete simulation specifications (``bundle``,
multi-scale ``core``, and ``psbt``) in a single YAML/JSON file, converting
optional explicit units to strict SI (``float64``) at the Ring 3 boundary.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import yaml

from pysubchannel.backends.base import SolverConfig
from pysubchannel.backends.parallel import MPIParallelConfig, ParallelConfig
from pysubchannel.benchmarks.psbt import PSBT_B5_RUN_5_1121, PSBT_S1_CASES
from pysubchannel.core.builders import get_standard_guide_tube_positions
from pysubchannel.core.core_map import VALID_FIDELITIES
from pysubchannel.core.database import KineticsDatabase, MaterialDatabase, SpacerGridDatabase
from pysubchannel.core.grids import (
    LocalAxialBlockageSpec,
    SpacerGridSpec,
    compute_uniform_grid_positions,
)
from pysubchannel.io.examples_catalog import (
    deep_merge_input_dicts,
    list_db_templates,
    list_example_choices_with_files,
    list_examples,
    list_template_names_map,
    load_base_input_mapping,
    read_example_text,
    resolve_db_template_path,
    resolve_example_path,
    strip_example_flag_from_yaml,
)
from pysubchannel.io.schedules import TimeSchedule
from pysubchannel.io.schema import (
    BUNDLE_GEOMETRY_FIELDS,
    BYPASS_FIELDS,
    CASE_FIELDS,
    CORE_ASSEMBLY_FIELDS,
    CORE_ASSEMBLY_TYPE_FIELDS,
    CORE_GEOMETRY_FIELDS,
    COUPLING_FIELDS,
    COUPLING_FMI_FIELDS,
    COUPLING_GCI_FIELDS,
    COUPLING_MAPPING_FIELDS,
    COUPLING_OPENMC_FIELDS,
    COUPLING_PRECICE_FIELDS,
    COUPLING_RELAXATION_FIELDS,
    COUPLING_SERPENT_FIELDS,
    DAKOTA_ALGORITHM_FIELDS,
    DAKOTA_EXECUTION_FIELDS,
    DAKOTA_FIELDS,
    DAKOTA_RESPONSE_FIELDS,
    DAKOTA_VARIABLE_FIELDS,
    DECAY_HEAT_FIELDS,
    FLUID_FIELDS,
    FUEL_FIELDS,
    INITIAL_CONDITION_FIELDS,
    KINETICS_FIELDS,
    LIMITS_FIELDS,
    LOCAL_BLOCKAGE_ITEM_FIELDS,
    LOWER_NOZZLE_FIELDS,
    NEUTRONICS_AXIAL_STRUCTURES_FIELDS,
    NEUTRONICS_BC_FIELDS,
    NEUTRONICS_CONTROL_RODS_FIELDS,
    NEUTRONICS_COOLANT_MAT_FIELDS,
    NEUTRONICS_CORE_FIELDS,
    NEUTRONICS_CUSTOM_MATERIAL_FIELDS,
    NEUTRONICS_DEPLETION_FIELDS,
    NEUTRONICS_FIELDS,
    NEUTRONICS_FUEL_MAT_FIELDS,
    NEUTRONICS_MATERIALS_FIELDS,
    NEUTRONICS_TALLIES_FIELDS,
    NOZZLES_FIELDS,
    OPERATING_BUNDLE_FIELDS,
    OPERATING_CORE_FIELDS,
    OPERATING_PSBT_FIELDS,
    OUTPUTS_FIELDS,
    PARALLEL_FIELDS,
    PARALLEL_MPI_FIELDS,
    PSBT_GEOMETRY_FIELDS,
    ROOT_SPEC,
    SOLVER_FIELDS,
    SPACER_GRID_ITEM_FIELDS,
    SPACER_GRIDS_FIELDS,
    SPIDER_FIELDS,
    TOP_LEVEL_SCHEMA,
    TRANSIENT_FIELDS,
    UPPER_NOZZLE_FIELDS,
    FieldSpec,
    InputIssue,
    InputValidationError,
    format_field_expectation,
    get_field_choices,
    is_banana_token,
    load_yaml_with_lines,
    minimal_yaml_snippet,
    suggest_closest,
    unknown_keys_issues,
)
from pysubchannel.io.units import parse_quantity

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable

    from pysubchannel.io.runner import BuiltSimulation, SimulationRunResult


# ==================== TYPED MODELS (STRICT SI) ====================


@dataclass(frozen=True)
class CaseMetadata:
    name: str = "pysubchannel_case"
    description: str = ""
    schema_version: int = 1
    is_example: bool = False


@dataclass(frozen=True)
class InitialConditionInput:
    """Optional initial condition from a `*_RES/` folder or `checkpoint.npz` (v0.5.3)."""

    enabled: bool = True
    source: str | None = None
    allow_axial_interpolation: bool = True
    reset_time: bool = False


@dataclass(frozen=True)
class BundleGeometryInput:
    preset: str = "none"
    n_rods: int = 3
    pitch: float = 12.6e-3
    rod_diameter: float = 9.5e-3
    height: float = 3.66
    n_z: int = 24
    wall_distance: float | None = None
    include_wall_friction: bool | None = None
    boundary_condition: str = "wall"
    guide_tube_arrangement: str = "none"
    guide_tube_positions: tuple[tuple[int, int], ...] = ()
    guide_tube_diameter: float | None = None
    control_rod_positions: tuple[tuple[int, int], ...] = ()
    assembly_width: float | None = None
    lower_nozzle_k: float = 0.0
    lower_nozzle_blockage: float = 0.0
    lower_nozzle_length: float = 0.0
    lower_nozzle_geometry_type: str = "standard"
    upper_nozzle_k: float = 0.0
    upper_nozzle_blockage: float = 0.0
    upper_nozzle_length: float = 0.0
    upper_nozzle_geometry_type: str = "standard"

    @property
    def total_axial_length(self) -> float:
        return float(self.lower_nozzle_length + self.height + self.upper_nozzle_length)


@dataclass(frozen=True)
class CoreThermalBCInput:
    """Core outer-perimeter thermal boundary condition (§12.12.3)."""

    mode: str = "adiabatic"
    loss_model: str = "convective"
    u_ext_w_m2k: float = 0.0
    t_amb_k: float = 323.15
    q_flux_w_m2: float = 0.0
    total_loss_w: float = 0.0
    loss_fraction: float | None = None
    max_picard_iter: int = 12
    tol_rel: float = 1.0e-6


@dataclass(frozen=True)
class BypassInput:
    enabled: bool = True
    area: float | None = None
    area_fraction: float = 0.06
    dh: float = 0.020
    flow_fraction: float = 0.05
    gamma_heating_fraction: float = 0.0


@dataclass(frozen=True)
class SpiderInput:
    k_seated: float = 2.0
    blockage_seated: float = 0.25
    decay_fraction: float = 0.20
    spatial_mode: str = "guide_tube_channels"
    default_insertion: float = 0.0
    insertions: tuple[tuple[tuple[int, int], float], ...] = ()


@dataclass(frozen=True)
class LowerNozzleInput:
    k_base: float = 0.0
    blockage_ratio: float = 0.0
    assembly_k_loss: tuple[tuple[tuple[int, int], float], ...] = ()
    assembly_blockage: tuple[tuple[tuple[int, int], float], ...] = ()
    subchannel_k_loss: tuple[tuple[tuple[int, int, int, int], float], ...] = ()
    subchannel_blockage: tuple[tuple[tuple[int, int, int, int], float], ...] = ()
    bypass_k_loss: float | None = None


@dataclass(frozen=True)
class UpperNozzleInput:
    k_base: float = 0.0
    blockage_ratio: float = 0.0
    assembly_k_loss: tuple[tuple[tuple[int, int], float], ...] = ()
    assembly_blockage: tuple[tuple[tuple[int, int], float], ...] = ()
    subchannel_k_loss: tuple[tuple[tuple[int, int, int, int], float], ...] = ()
    subchannel_blockage: tuple[tuple[tuple[int, int, int, int], float], ...] = ()
    bypass_k_loss: float = 0.0
    spider: SpiderInput | None = None


@dataclass(frozen=True)
class CoreAssemblyTypeInput:
    """Distinct fuel assembly type within a heterogeneous core (v0.3.2)."""

    name: str
    assembly: BundleGeometryInput
    description: str = ""
    spacer_grids: SpacerGridsInput | None = None
    local_blockages: tuple[LocalAxialBlockageSpec, ...] = ()
    lower_nozzle_k: float | None = None
    lower_nozzle_blockage: float | None = None
    lower_nozzle_length: float | None = None
    upper_nozzle_k: float | None = None
    upper_nozzle_blockage: float | None = None
    upper_nozzle_length: float | None = None
    rod_diameter_overrides: tuple[tuple[tuple[int, int], float], ...] = ()
    rod_bowing_offsets: tuple[tuple[tuple[int, int], tuple[float, float]], ...] = ()
    fuel: FuelInput | None = None


@dataclass(frozen=True)
class CoreGeometryInput:
    preset: str = "beavrs_17x17"
    name: str = ""
    n_z: int = 12
    n_assemblies_side: int | None = None
    core_mask: tuple[tuple[bool, ...], ...] = ()
    assembly: BundleGeometryInput = field(default_factory=BundleGeometryInput)
    assembly_pitch: float | None = None
    symmetry: str = "quarter"
    boundary_mode: str = "shared"
    default_fidelity: str = "lumped_1ch"
    zoom_assemblies: tuple[tuple[int, int], ...] = ()
    assembly_fidelities: tuple[tuple[tuple[int, int], str], ...] = ()
    include_baffle_wall_friction: bool = True
    bypass: BypassInput | None = None
    lower_nozzle: LowerNozzleInput | None = None
    upper_nozzle: UpperNozzleInput | None = None
    compute_divfree_swirl: bool = False
    assembly_types: tuple[CoreAssemblyTypeInput, ...] = ()
    assembly_type_map: tuple[tuple[tuple[int, int], str], ...] = ()
    thermal_bc: CoreThermalBCInput = field(default_factory=CoreThermalBCInput)
    total_axial_length: float | None = None
    axial_coupling_method: str = "conforming"


@dataclass(frozen=True)
class PSBTGeometryInput:
    benchmark: str = "b5"  # "s1", "s2", "s3", "s4", "b5"
    run_id: str | None = None
    n_z: int = 32
    height: float | None = None
    k_mv: float = 1.0
    k_nmv: float = 0.7
    k_simple: float = 0.4


@dataclass(frozen=True)
class SpacerGridsInput:
    preset: str = "none"
    n_grids: int = 0
    n_grids_explicit: bool = False
    spacing_mode: str = "uniform"       # "uniform" | "individual"
    bottom_end_distance: float | None = None
    top_end_distance: float | None = None
    definition_mode: str = "uniform"    # "uniform" | "individual"
    grid_type: str | None = None
    k_loss: float | None = None
    loss_model: str = "direct"
    loss_model_explicit: bool = False
    vane_pattern: str = "checkerboard_swirl"
    vane_pattern_explicit: bool = False
    decay_superposition: str = "max"
    grids_db: str | None = None
    # Optional section-level geometric & mixing overrides applied to uniform grids / selected preset
    template: str | None = None
    strap_thickness: float | None = None
    strap_height: float | None = None
    strap_shape: str | None = None
    spring_shape: str | None = None
    dimple_shape: str | None = None
    blockage_ratio: float | None = None
    eps_strap: float | None = None
    eps_spring: float | None = None
    eps_dimple: float | None = None
    eps_weld_up: float | None = None
    eps_weld_down: float | None = None
    eps_vane: float | None = None
    vane_angle_deg: float | None = None
    vane_blade_area: float | None = None
    vanes_per_subchannel: float | None = None
    vane_drag_type: str | None = None
    chun_oh_form_mode: str | None = None
    mixing_decay_model: str | None = None
    delta_beta_mv: float | None = None
    decay_length_mix_dh: float | None = None
    decay_length_vane_dh: float | None = None
    vane_decay_near_weight: float | None = None
    decay_length_vane_near_dh: float | None = None
    tdc: float | None = None
    items: tuple[SpacerGridSpec, ...] = ()

    @property
    def has_overrides(self) -> bool:
        """True if any section-level template, geometry, or mixing override is specified."""
        return any(
            v is not None
            for v in (
                self.template,
                self.grid_type,
                self.strap_thickness,
                self.strap_height,
                self.strap_shape,
                self.spring_shape,
                self.dimple_shape,
                self.blockage_ratio,
                self.eps_strap,
                self.eps_spring,
                self.eps_dimple,
                self.eps_weld_up,
                self.eps_weld_down,
                self.eps_vane,
                self.vane_angle_deg,
                self.vane_blade_area,
                self.vanes_per_subchannel,
                self.vane_drag_type,
                self.chun_oh_form_mode,
                self.mixing_decay_model,
                self.delta_beta_mv,
                self.decay_length_mix_dh,
                self.decay_length_vane_dh,
                self.vane_decay_near_weight,
                self.decay_length_vane_near_dh,
                self.tdc,
            )
        )


@dataclass(frozen=True)
class OperatingInput:
    pressure_out: float
    t_inlet: float
    mass_flux: float | None = None
    total_mass_flow: float | None = None
    q_rod_avg: float | None = None
    total_power: float | None = None
    axial_profile: str = "sine"
    axial_sine_shift: float = 0.0
    axial_poly_coeffs: tuple[float, ...] = ()
    axial_poly_coord: str = "normalized"
    radial_profile: str = "uniform"
    hot_rod_factor: float = 1.0
    radial_peaking_factor: float = 1.30
    radial_power_map: tuple[tuple[float, ...], ...] | None = None
    normalize_custom: bool = False
    is_full_core_power: bool = True
    is_full_core_flow: bool = True
    assembly_power_map: tuple[tuple[tuple[int, int], float], ...] | None = None
    assembly_power_matrix: tuple[tuple[float, ...], ...] | None = None
    intra_assembly_profile: str = "uniform"
    intra_peaking_factor: float = 1.0
    assembly_axial_profiles: tuple[tuple[tuple[int, int], tuple[float, ...]], ...] = ()
    assembly_t_inlet: tuple[tuple[tuple[int, int], float], ...] = ()
    assembly_flow_factors: tuple[tuple[tuple[int, int], float], ...] = ()
    inlet_flow: dict[str, Any] | None = None


@dataclass(frozen=True)
class FluidInput:
    coolant: str = "light_water"
    source: str = "auto"
    cache_path: str | None = None
    constant_properties: bool = False
    p_min: float | None = None
    p_max: float | None = None
    n_p: int = 28
    h_min: float | None = None
    h_max: float | None = None
    n_h: int = 166


@dataclass(frozen=True)
class FuelInput:
    enabled: bool = True
    r_fuel: float | None = None
    r_clad_inner: float | None = None
    r_clad_outer: float | None = None
    h_gap: float = 10000.0
    n_fuel_rings: int = 10
    n_clad_rings: int = 3
    constant_k: bool = False
    k_fuel_const: float = 3.0
    k_clad_const: float = 16.0
    preset: str | None = None
    fuel_material: str = "uo2_95td"
    clad_material: str = "zircaloy_4"
    fuel_porosity: float | None = None
    materials_db: str | None = None
    rod_type: str = "pwr_pellet"
    insulator_material: str | None = None
    n_insulator_rings: int = 0
    r_inner_insulator: float = 0.0
    wall_thickness_z: tuple[float, ...] | None = None
    burnup_j_kg: float = 0.0


@dataclass(frozen=True)
class DecayHeatInput:
    enabled: bool = False
    preset: str = "ans51_1979_u235_thermal"
    operating_time_s: float = 3.1536e7
    safety_factor: float = 1.0
    include_actinides: bool = True
    capture_ratio: float | None = None


@dataclass(frozen=True)
class PointKineticsInput:
    enabled: bool = False
    preset: str = "pwr_uo2_boc"
    lambda_gen: float | None = None
    alpha_doppler: float = 0.0
    alpha_moderator: float = 0.0
    alpha_density: float = 0.0
    rho_ext: tuple[tuple[float, float], ...] | None = None
    rho_ext_interpolation: str = "linear"


@dataclass(frozen=True)
class TransientInput:
    enabled: bool = True
    t_start: float = 0.0
    t_end: float = 10.0
    dt: float = 0.25
    dt_min: float = 1.0e-5
    dt_max: float | None = None
    auto_substep: bool = True
    max_picard: int = 20
    tol_t_clad: float = 1.0e-4
    tol_q_wall: float = 1.0e-6
    relax_q_wall: float = 1.0
    relax_rho: float = 0.7
    compressibility_stab: bool = True
    init_checkpoint: str | None = None
    interpolation: str = "linear"
    power: tuple[tuple[float, float], ...] | None = None
    power_interpolation: str = "linear"
    power_factor: tuple[tuple[float, float], ...] | None = None
    power_factor_interpolation: str = "linear"
    power_3d_file: str | None = None
    power_3d_interpolation: str = "linear"
    mass_flow: tuple[tuple[float, float], ...] | None = None
    mass_flow_interpolation: str = "linear"
    mass_flow_factor: tuple[tuple[float, float], ...] | None = None
    mass_flow_factor_interpolation: str = "linear"
    t_inlet: tuple[tuple[float, float], ...] | None = None
    t_inlet_interpolation: str = "linear"
    h_inlet: tuple[tuple[float, float], ...] | None = None
    h_inlet_interpolation: str = "linear"
    pressure_out: tuple[tuple[float, float], ...] | None = None
    pressure_out_interpolation: str = "linear"
    spider_position: tuple[tuple[float, float], ...] | None = None
    spider_position_interpolation: str = "linear"
    kinetics: PointKineticsInput = field(default_factory=PointKineticsInput)
    decay_heat: DecayHeatInput = field(default_factory=DecayHeatInput)


@dataclass(frozen=True)
class LimitsInput:
    dnbr_min: float = 1.30
    t_fuel_centerline_max: float = 2800.0
    t_clad_outer_max: float = 650.0
    delta_p_max: float = 300.0e3
    max_void_limit: float = 0.70
    max_velocity: float = 8.0


@dataclass(frozen=True)
class OutputsInput:
    directory: str = "results"
    prefix: str | None = None
    summary_json: bool = True
    outlet_csv: bool = True
    axial_csv: bool = True
    vtk: bool = True
    vtk_binary: bool = True
    vtk_fuel_rods: bool = True
    print_summary: bool = True
    timeseries_csv: bool = True
    vtk_pvd: bool = False
    vtk_interval: float | None = None
    checkpoint_interval: float | None = None


@dataclass(frozen=True)
class CouplingInput:
    """Optional declarative multiphysics coupling specification (Wave 5, v0.5.0)."""

    mode: str = "none"
    relaxation_scheme: str = "picard"
    relaxation_omega: float = 0.5
    relaxation_omega_min: float = 0.05
    relaxation_omega_max: float = 1.0
    robbins_monro_offset: float = 1.0
    mapping_mode: str = "one_to_one"
    power_tol: float = 1.0e-12
    gci_enabled: bool = False
    gci_mesh_levels: tuple[int, int, int] = (6, 12, 24)
    gci_safety_factor: float = 1.25
    gci_mc_coverage_k: float = 2.0
    openmc_driver: str = "surrogate"
    openmc_backend: str | None = None
    openmc_run_immediately: bool = False
    openmc_run_mode: str = "coupled"
    openmc_docker_image: str = "openmc/openmc:latest"
    openmc_doppler_formula: str = "arnold_dannels"
    openmc_convergence_mode: str = "hierarchical"
    openmc_tol_rms_t_cool_k: float = 0.1
    openmc_plateau_enabled: bool = True
    openmc_plateau_window: int = 3
    openmc_bypass_fraction: float = 0.0
    openmc_keep_statepoints: bool = False
    openmc_max_iterations: int = 20
    openmc_tol_power: float = 1.0e-4
    openmc_tol_t_fuel_k: float = 0.5
    openmc_tol_rho_kg_m3: float = 0.5
    openmc_tol_keff_pcm: float = 10.0
    openmc_use_mc_sigma: bool = False
    openmc_mc_noise_rel: float = 0.0
    openmc_working_dir: str | None = None
    serpent_ifc_file: str | None = None
    serpent_power_file: str | None = None
    serpent_res_file: str | None = None
    serpent_material_name: str = "water"
    precice_scenario: str = "three_way_openfoam_subchannel_offbeat"
    precice_config_file: str = "precice-config.xml"
    precice_participant_name: str = "PySubchannel"
    precice_cfd_inlet_mode: str = "mass_flow_enthalpy"
    precice_structural_mode: str = "robin_neumann"
    precice_time_window_size: float = 0.1
    precice_max_time: float = 1.0
    fmi_inlet_bc_type: str = "enthalpy"
    fmi_model_name: str = "PySubchannelFMU"
    fmi_step_size: float = 0.1
    fmi_implicit_coupling: bool = False


@dataclass(frozen=True)
class NeutronicsBoundaryConditionsInput:
    """Explicit neutronics boundary conditions on all 6 domain faces."""

    x_min: str = "reflective"
    x_max: str = "reflective"
    y_min: str = "reflective"
    y_max: str = "reflective"
    z_min: str = "vacuum"
    z_max: str = "vacuum"


@dataclass(frozen=True)
class NeutronicsCustomCompositionInput:
    """Raw custom OpenMC material composition override (SI density)."""

    density: float | None = None  # kg/m^3
    elements: tuple[tuple[str, float, str], ...] = ()
    nuclides: tuple[tuple[str, float, str], ...] = ()
    s_alpha_beta: tuple[str, ...] = ()


@dataclass(frozen=True)
class NeutronicsFuelMaterialInput:
    """Parametric fuel composition and optional pin-by-pin enrichment/type map."""

    enrichment_wt: float = 3.1
    pin_enrichment_map: tuple[tuple[float, ...], ...] | None = None
    pin_types: tuple[tuple[str, dict[str, Any]], ...] = ()
    pin_map: tuple[tuple[str, ...], ...] | None = None
    assembly_enrichment_map: tuple[tuple[tuple[int, int], float], ...] | None = None
    assembly_enrichment_matrix: tuple[tuple[float, ...], ...] | None = None
    assembly_type_enrichments: tuple[tuple[str, float], ...] = ()
    assembly_pin_enrichment_maps: tuple[tuple[str, tuple[tuple[float, ...], ...]], ...] = ()
    density: float | None = None  # kg/m^3
    u234_to_u235: float | None = None
    u236_to_u235: float | None = None
    custom_composition: NeutronicsCustomCompositionInput | None = None


@dataclass(frozen=True)
class NeutronicsCoolantMaterialInput:
    """Borated coolant neutronics composition."""

    boron_ppm: float = 1000.0
    s_alpha_beta: str | None = "c_H_in_H2O"
    b10_atom_fraction: float = 0.199
    custom_composition: NeutronicsCustomCompositionInput | None = None


@dataclass(frozen=True)
class NeutronicsMaterialsInput:
    """Hybrid material specification referencing `materials.yaml` + optional overrides."""

    fuel: NeutronicsFuelMaterialInput = field(default_factory=NeutronicsFuelMaterialInput)
    coolant: NeutronicsCoolantMaterialInput = field(default_factory=NeutronicsCoolantMaterialInput)
    cladding: str | None = None
    gap: str = "helium"
    gap_density: float | None = None  # kg/m^3
    guide_tube: str | None = None
    instrument_tube: str | None = None
    spacer_grid_default: str = "zircaloy_4"
    spacer_grid_end: str = "inconel_718"
    nozzle: str = "ss304"
    core_plate: str = "ss304"
    overrides: tuple[tuple[str, NeutronicsCustomCompositionInput], ...] = ()
    t_fuel_init: float | None = None  # K
    t_cool_init: float | None = None  # K
    t_clad_init: float | None = None  # K
    t_gap_init: float | None = None  # K
    rho_cool_init: float | None = None  # kg/m^3


@dataclass(frozen=True)
class NeutronicsAxialStructuresInput:
    """Axial reflectors, plates, nozzles, end plugs, plenum, GT/IT radii, and grid sleeves."""

    bottom_reflector: float = 0.0
    top_reflector: float = 0.0
    lower_core_plate_height: float = 0.0
    upper_core_plate_height: float = 0.0
    lower_nozzle_height: float = 0.0
    lower_nozzle_mass: float = 0.0
    upper_nozzle_height: float = 0.0
    upper_nozzle_mass: float = 0.0
    lower_gap_height: float = 0.0
    lower_end_plug_height: float = 0.0
    gas_plenum_height: float = 0.0
    upper_end_plug_height: float = 0.0
    upper_gap_height: float = 0.0
    guide_tube_inner_diameter: float | None = None
    instrument_tube_position: tuple[int, int] | None = None
    instrument_tube_inner_diameter: float | None = None
    instrument_tube_outer_diameter: float | None = None
    include_spacer_grids: bool = True
    spacer_grid_specs: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class NeutronicsTalliesInput:
    """OpenMC tally options."""

    power_score: str = "heating-local"
    fuel_flux_2g: bool = True
    energy_cutoff_ev: float = 0.625
    axial_flux_central_pin: bool = False
    radial_flux_midplane: bool = False


@dataclass(frozen=True)
class NeutronicsDepletionInput:
    """OpenMC burnup / depletion coupling options."""

    enabled: bool = False
    chain_file: str | None = None
    timesteps: tuple[float, ...] = ()
    timestep_units: str = "MWd/kg"
    integrator: str = "predictor"
    normalization_mode: str = "fission-q"
    th_coupling: str = "per_step"
    th_iterations_per_step: int | None = None
    boron_ppm_schedule: tuple[float, ...] | None = None
    burnup_k_degradation: bool = True


@dataclass(frozen=True)
class NeutronicsCoreInput:
    """Core-mode OpenMC coupling granularity and outer vessel structures (SI)."""

    coupling_granularity: str = "match_th"
    baffle_thickness: float = 0.0222
    baffle_material: str = "ss304"
    radial_reflector_thickness: float = 0.20
    core_barrel_inner_radius: float | None = None
    core_barrel_outer_radius: float | None = None


@dataclass(frozen=True)
class NeutronicsControlRodsInput:
    """Core-mode RCCA control-rod absorber configuration (SI)."""

    enabled: bool = False
    sync_with_spider: bool = True
    absorber_material: str = "ag_in_cd"
    absorber_radius: float = 4.33e-3
    default_insertion: float = 0.0
    insertions: tuple[tuple[tuple[int, int], float], ...] = ()


@dataclass(frozen=True)
class NeutronicsInput:
    """Top-level declarative neutronics specification for single-file OpenMC coupling."""

    cross_sections: str | None = None
    batches: int = 100
    inactive: int = 20
    particles: int = 10000
    seed: int | None = None
    threads: int | None = None
    symmetry: str = "full"
    axial_mesh: str = "match_th"
    n_axial: int | None = None
    temperature_method: str = "interpolation"
    temperature_range: tuple[float, float] = (300.0, 2500.0)
    temperature_tolerance: float = 1000.0
    entropy_mesh_enabled: bool = True
    entropy_mesh_dimension: tuple[int, int, int] | None = None
    boundary_conditions: NeutronicsBoundaryConditionsInput = field(
        default_factory=NeutronicsBoundaryConditionsInput
    )
    materials: NeutronicsMaterialsInput = field(default_factory=NeutronicsMaterialsInput)
    axial_structures: NeutronicsAxialStructuresInput = field(
        default_factory=NeutronicsAxialStructuresInput
    )
    tallies: NeutronicsTalliesInput = field(default_factory=NeutronicsTalliesInput)
    depletion: NeutronicsDepletionInput = field(default_factory=NeutronicsDepletionInput)
    core: NeutronicsCoreInput = field(default_factory=NeutronicsCoreInput)
    control_rods: NeutronicsControlRodsInput = field(default_factory=NeutronicsControlRodsInput)


@dataclass(frozen=True)
class SimulationInput:
    """Single validated declarative model of a PySubchannel simulation (OpenMC-style)."""

    case: CaseMetadata
    mode: Literal["bundle", "core", "psbt"]
    operating: OperatingInput
    bundle: BundleGeometryInput | None = None
    core: CoreGeometryInput | None = None
    psbt: PSBTGeometryInput | None = None
    spacer_grids: SpacerGridsInput = field(default_factory=SpacerGridsInput)
    fluid: FluidInput = field(default_factory=FluidInput)
    fuel: FuelInput = field(default_factory=FuelInput)
    solver: SolverConfig = field(default_factory=SolverConfig)
    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    limits: LimitsInput = field(default_factory=LimitsInput)
    outputs: OutputsInput = field(default_factory=OutputsInput)
    transient: TransientInput | None = None
    neutronics: NeutronicsInput | None = None
    coupling: CouplingInput | None = None
    initial_condition: InitialConditionInput | None = None
    dakota: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    source_path: Path | None = None
    base_dir: Path | None = None

    @classmethod
    def from_file(cls, path: str | Path) -> SimulationInput:
        """Read and validate a single YAML/JSON input file with 'banana' diagnostics."""
        src = Path(path)
        if not src.is_file():
            issue = InputIssue(
                path="",
                received=str(src),
                reason=f"Input file not found: '{src}'.",
                summary="Path to a PySubchannel YAML/JSON input file.",
                expected_lines=(
                    "  • Provide an existing `.yaml` / `.yml` / `.json` file path.",
                    "  • To create a ready-to-use template, run: `pysubchannel init bundle -o case.yaml`",
                ),
                example="pysubchannel run examples/bundles/pwr_3x3.yaml",
            )
            raise InputValidationError([issue], source_name=src)

        text = src.read_text(encoding="utf-8")
        return cls.from_yaml(
            text,
            source_name=src,
            base_dir=src.resolve().parent,
            source_path=src.resolve(),
        )

    @classmethod
    def from_yaml(
        cls,
        text: str,
        *,
        source_name: str | Path | None = "<yaml>",
        base_dir: Path | None = None,
        source_path: Path | None = None,
    ) -> SimulationInput:
        """Parse and validate an in-memory YAML document with line tracking."""
        data, line_map = load_yaml_with_lines(text, source_name=source_name)
        return cls._parse_root(
            data,
            line_map=line_map,
            source_name=source_name,
            base_dir=base_dir,
            source_path=source_path,
        )

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        source_name: str | Path | None = "<dict>",
        base_dir: Path | None = None,
    ) -> SimulationInput:
        """Validate and construct ``SimulationInput`` directly from a Python dictionary."""
        return cls._parse_root(
            data,
            line_map={},
            source_name=source_name,
            base_dir=base_dir,
            source_path=None,
        )

    @classmethod
    def from_template(cls, template_name: str = "bundle") -> SimulationInput:
        """Create a ready-to-use ``SimulationInput`` from an official template."""
        return cls.from_yaml(
            generate_template(template_name),
            source_name=f"<template:{template_name}>",
        )

    @classmethod
    def _parse_root(
        cls,
        data: Any,
        *,
        line_map: Mapping[str, int],
        source_name: str | Path | None,
        base_dir: Path | None,
        source_path: Path | None,
    ) -> SimulationInput:
        return _parse_and_validate_input(
            data,
            line_map=line_map,
            source_name=source_name,
            base_dir=base_dir,
            source_path=source_path,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the validated model to a canonical dictionary (SI units) for YAML/JSON."""
        return _simulation_input_to_dict(self)

    def to_yaml(self, path: str | Path | None = None) -> str:
        """Serialize to clean YAML and optionally write to ``path`` (OpenMC-style)."""
        text = yaml.safe_dump(
            self.to_dict(),
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        )
        if path is not None:
            dst = Path(path)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(text, encoding="utf-8")
        return text

    def build(self) -> BuiltSimulation:
        """Build geometry/core, fluid, and ``SubchannelSession`` without running the solver yet."""
        from pysubchannel.io.runner import build_simulation

        return build_simulation(self)

    def run(
        self,
        *,
        output_dir: str | Path | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> SimulationRunResult:
        """Run the full simulation, compute KPIs, and export configured outputs."""
        from pysubchannel.io.runner import run_simulation_input

        return run_simulation_input(
            self,
            output_dir=output_dir,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )


# ==================== 'BANANA' VALIDATION UTILITIES ====================


def _make_missing_issue(spec: FieldSpec, path: str, *, reason: str | None = None) -> InputIssue:
    return InputIssue(
        path=path,
        received=None,
        reason=reason or f"Required field `{path}` was not provided.",
        summary=spec.summary,
        expected_lines=format_field_expectation(spec),
        example=spec.example,
        is_missing=True,
    )


def _make_banana_or_invalid_issue(
    spec: FieldSpec,
    path: str,
    received: Any,
    reason: str,
    line_map: Mapping[str, int],
    *,
    suggestion: str | None = None,
) -> InputIssue:
    banana = is_banana_token(received)
    final_reason = (
        f'"banana" query received ({received!r}) — showing what is expected for this variable.'
        if banana
        else reason
    )
    return InputIssue(
        path=path,
        received=received,
        reason=final_reason,
        summary=spec.summary,
        expected_lines=format_field_expectation(spec),
        example=spec.example,
        line=line_map.get(path),
        suggestion=suggestion,
        is_banana=banana,
    )


def _validate_enum(
    mapping: Mapping[str, Any],
    key: str,
    spec: FieldSpec,
    path: str,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
    *,
    default: str | None = None,
    required: bool = False,
) -> str | None:
    if key not in mapping or mapping[key] is None:
        if required:
            issues.append(_make_missing_issue(spec, path))
            return None
        return default

    raw = mapping[key]
    choices = get_field_choices(spec) or {}
    if is_banana_token(raw):
        issues.append(_make_banana_or_invalid_issue(spec, path, raw, "", line_map))
        return None
    if not isinstance(raw, str):
        issues.append(
            _make_banana_or_invalid_issue(
                spec,
                path,
                raw,
                f"Expected one of the text options, but got type `{type(raw).__name__}`.",
                line_map,
            )
        )
        return None

    val = raw.strip().lower()
    choices_lower = {k.lower(): k for k in choices}
    if val not in choices_lower:
        sugg = suggest_closest(val, list(choices.keys()))
        issues.append(
            _make_banana_or_invalid_issue(
                spec,
                path,
                raw,
                f"Invalid option {raw!r} for `{path}`.",
                line_map,
                suggestion=sugg,
            )
        )
        return None
    return choices_lower[val]


def _validate_float(
    mapping: Mapping[str, Any],
    key: str,
    spec: FieldSpec,
    path: str,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
    *,
    default: float | None = None,
    required: bool = False,
) -> float | None:
    if key not in mapping or mapping[key] is None:
        if required:
            issues.append(_make_missing_issue(spec, path))
            return None
        return default

    raw = mapping[key]
    if is_banana_token(raw):
        issues.append(_make_banana_or_invalid_issue(spec, path, raw, "", line_map))
        return None

    val, err = parse_quantity(raw, spec.quantity)
    if err is not None or val is None:
        issues.append(
            _make_banana_or_invalid_issue(
                spec,
                path,
                raw,
                err or f"Expected a valid number for `{path}`.",
                line_map,
            )
        )
        return None

    if spec.min_val is not None:
        too_low = (val <= spec.min_val) if spec.exclusive_min else (val < spec.min_val)
        if too_low:
            op = ">" if spec.exclusive_min else ">="
            issues.append(
                _make_banana_or_invalid_issue(
                    spec,
                    path,
                    raw,
                    f"Converted value ({val:g} {spec.unit_si or ''}) is below the allowed minimum ({op} {spec.min_val:g}).".strip(),
                    line_map,
                )
            )
            return None

    if spec.max_val is not None:
        too_high = (val >= spec.max_val) if spec.exclusive_max else (val > spec.max_val)
        if too_high:
            op = "<" if spec.exclusive_max else "<="
            issues.append(
                _make_banana_or_invalid_issue(
                    spec,
                    path,
                    raw,
                    f"Converted value ({val:g} {spec.unit_si or ''}) is above the allowed maximum ({op} {spec.max_val:g}).".strip(),
                    line_map,
                )
            )
            return None

    return float(val)


def _validate_int(
    mapping: Mapping[str, Any],
    key: str,
    spec: FieldSpec,
    path: str,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
    *,
    default: int | None = None,
    required: bool = False,
) -> int | None:
    if key not in mapping or mapping[key] is None:
        if required:
            issues.append(_make_missing_issue(spec, path))
            return None
        return default

    raw = mapping[key]
    if is_banana_token(raw):
        issues.append(_make_banana_or_invalid_issue(spec, path, raw, "", line_map))
        return None
    if isinstance(raw, bool):
        issues.append(
            _make_banana_or_invalid_issue(
                spec,
                path,
                raw,
                f"Expected an integer, but got boolean {raw!r}.",
                line_map,
            )
        )
        return None
    if isinstance(raw, int):
        val = int(raw)
    elif isinstance(raw, float) and math.isfinite(raw) and raw.is_integer():
        val = int(raw)
    else:
        issues.append(
            _make_banana_or_invalid_issue(
                spec,
                path,
                raw,
                f"Expected an integer for `{path}`.",
                line_map,
            )
        )
        return None

    if spec.min_val is not None and val < int(spec.min_val):
        issues.append(
            _make_banana_or_invalid_issue(
                spec,
                path,
                raw,
                f"Value {val} is below the allowed minimum (>= {int(spec.min_val)}).",
                line_map,
            )
        )
        return None
    if spec.max_val is not None and val > int(spec.max_val):
        issues.append(
            _make_banana_or_invalid_issue(
                spec,
                path,
                raw,
                f"Value {val} is above the allowed maximum (<= {int(spec.max_val)}).",
                line_map,
            )
        )
        return None
    return val


def _validate_bool(
    mapping: Mapping[str, Any],
    key: str,
    spec: FieldSpec,
    path: str,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
    *,
    default: bool | None = None,
) -> bool | None:
    if key not in mapping or mapping[key] is None:
        return default
    raw = mapping[key]
    if is_banana_token(raw):
        issues.append(_make_banana_or_invalid_issue(spec, path, raw, "", line_map))
        return None
    if not isinstance(raw, bool):
        issues.append(
            _make_banana_or_invalid_issue(
                spec,
                path,
                raw,
                f"Expected YAML boolean (`true` or `false`), got `{type(raw).__name__}`.",
                line_map,
            )
        )
        return None
    return bool(raw)


def _validate_string(
    mapping: Mapping[str, Any],
    key: str,
    spec: FieldSpec,
    path: str,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
    *,
    default: str | None = None,
    allow_numeric_as_str: bool = False,
) -> str | None:
    if key not in mapping or mapping[key] is None:
        return default
    raw = mapping[key]
    if is_banana_token(raw):
        issues.append(_make_banana_or_invalid_issue(spec, path, raw, "", line_map))
        return None
    if isinstance(raw, bool):
        issues.append(
            _make_banana_or_invalid_issue(
                spec, path, raw, "Expected text (string), got boolean.", line_map
            )
        )
        return None
    if isinstance(raw, str):
        return raw.strip()
    if allow_numeric_as_str and isinstance(raw, (int, float)):
        return str(raw)
    issues.append(
        _make_banana_or_invalid_issue(
            spec,
            path,
            raw,
            f"Expected text (string), got `{type(raw).__name__}`.",
            line_map,
        )
    )
    return None


def _extract_section(
    parent: Mapping[str, Any],
    key: str,
    spec: FieldSpec,
    section_path: str,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
    *,
    required: bool = False,
    allowed_override: Mapping[str, FieldSpec] | None = None,
) -> Mapping[str, Any] | None:
    allowed = allowed_override if allowed_override is not None else (spec.children or {})
    section_spec = FieldSpec(
        name=spec.name,
        kind="section",
        summary=spec.summary,
        example=spec.example,
        children=dict(allowed),
    )

    if key not in parent:
        if required:
            issues.append(_make_missing_issue(section_spec, section_path))
        return None

    raw = parent[key]
    if raw is None:
        if required:
            issues.append(
                _make_missing_issue(
                    section_spec,
                    section_path,
                    reason=f"Required section `{section_path}` is empty.",
                )
            )
            return None
        return {}

    if is_banana_token(raw):
        issues.append(_make_banana_or_invalid_issue(section_spec, section_path, raw, "", line_map))
        return None

    if not isinstance(raw, Mapping):
        issues.append(
            _make_banana_or_invalid_issue(
                section_spec,
                section_path,
                raw,
                f"Section `{section_path}` must be a YAML mapping (key: value), got `{type(raw).__name__}`.",
                line_map,
            )
        )
        return None

    issues.extend(unknown_keys_issues(raw, allowed, section_path, line_map))
    return raw


def _parse_coord_tuple(raw: Any, arity: int) -> tuple[int, ...] | None:
    """Parse coordinate `(ay, ax)` or `(ay, ax, iy, ix)` from a string or list/tuple."""
    if isinstance(raw, str):
        cleaned = raw.strip().strip("()[]")
        parts = [p.strip() for p in cleaned.split(",") if p.strip()]
        if len(parts) != arity:
            return None
        try:
            return tuple(int(p) for p in parts)
        except ValueError:
            return None
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        if len(raw) != arity:
            return None
        out: list[int] = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, int):
                return None
            out.append(int(item))
        return tuple(out)
    return None


def _validate_coord_list(
    mapping: Mapping[str, Any],
    key: str,
    spec: FieldSpec,
    path: str,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
    *,
    arity: int = 2,
) -> tuple[tuple[int, ...], ...]:
    if key not in mapping or mapping[key] is None:
        return ()
    raw = mapping[key]
    if is_banana_token(raw):
        issues.append(_make_banana_or_invalid_issue(spec, path, raw, "", line_map))
        return ()
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        issues.append(
            _make_banana_or_invalid_issue(
                spec,
                path,
                raw,
                f"Expected a list of {arity}-integer coordinates in `{path}`.",
                line_map,
            )
        )
        return ()

    coords: list[tuple[int, ...]] = []
    for idx, item in enumerate(raw):
        parsed = _parse_coord_tuple(item, arity)
        if parsed is None:
            issues.append(
                _make_banana_or_invalid_issue(
                    spec,
                    f"{path}[{idx}]",
                    item,
                    f"Invalid coordinate at item #{idx}: expected pair `[y, x]` or `'y,x'` with {arity} integers.",
                    line_map,
                )
            )
        else:
            coords.append(parsed)
    return tuple(coords)


def _validate_coord_float_map(
    mapping: Mapping[str, Any],
    key: str,
    spec: FieldSpec,
    path: str,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
    *,
    arity: int = 2,
    quantity: str | None = None,
    min_val: float | None = None,
    max_val: float | None = None,
) -> tuple[tuple[tuple[int, ...], float], ...]:
    if key not in mapping or mapping[key] is None:
        return ()
    raw = mapping[key]
    if is_banana_token(raw):
        issues.append(_make_banana_or_invalid_issue(spec, path, raw, "", line_map))
        return ()
    if not isinstance(raw, Mapping):
        issues.append(
            _make_banana_or_invalid_issue(
                spec,
                path,
                raw,
                f"Expected YAML mapping `'coord': value` in `{path}`.",
                line_map,
            )
        )
        return ()

    items: list[tuple[tuple[int, ...], float]] = []
    for raw_k, raw_v in raw.items():
        k_path = f"{path}.{raw_k}"
        if is_banana_token(raw_k) or is_banana_token(raw_v):
            issues.append(
                _make_banana_or_invalid_issue(spec, k_path, raw_v, "", line_map)
            )
            continue
        coord = _parse_coord_tuple(raw_k, arity)
        if coord is None:
            issues.append(
                _make_banana_or_invalid_issue(
                    spec,
                    k_path,
                    raw_k,
                    f"Invalid coordinate key {raw_k!r}: expected {arity} comma-separated integer indices.",
                    line_map,
                )
            )
            continue
        val, err = parse_quantity(raw_v, quantity)
        if err is not None or val is None:
            issues.append(
                _make_banana_or_invalid_issue(
                    spec,
                    k_path,
                    raw_v,
                    err or "Expected a numeric value.",
                    line_map,
                )
            )
            continue
        if min_val is not None and val < min_val:
            issues.append(
                _make_banana_or_invalid_issue(
                    spec,
                    k_path,
                    raw_v,
                    f"Value {val:g} is below the allowed minimum (>= {min_val:g}).",
                    line_map,
                )
            )
            continue
        if max_val is not None and val > max_val:
            issues.append(
                _make_banana_or_invalid_issue(
                    spec,
                    k_path,
                    raw_v,
                    f"Value {val:g} is above the allowed maximum (<= {max_val:g}).",
                    line_map,
                )
            )
            continue
        items.append((coord, float(val)))
    return tuple(sorted(items, key=lambda pair: pair[0]))


def _validate_core_mask(
    raw: Any,
    spec: FieldSpec,
    path: str,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
) -> tuple[tuple[bool, ...], ...] | None:
    if is_banana_token(raw):
        issues.append(_make_banana_or_invalid_issue(spec, path, raw, "", line_map))
        return None
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) == 0:
        issues.append(
            _make_banana_or_invalid_issue(
                spec,
                path,
                raw,
                "core_mask must be a non-empty list of rows (ASCII strings or 0/1 lists).",
                line_map,
            )
        )
        return None

    rows: list[tuple[bool, ...]] = []
    width: int | None = None
    for idx, row in enumerate(raw):
        if isinstance(row, str):
            r_clean = row.strip()
            if not r_clean:
                issues.append(
                    _make_banana_or_invalid_issue(
                        spec, f"{path}[{idx}]", row, "Empty row in core_mask.", line_map
                    )
                )
                return None
            # Allow compact strings ("..XXX..") or space-separated ("0 1 1")
            tokens = r_clean.split() if (" " in r_clean and set(r_clean.split()) <= {"0", "1", ".", "X", "x", "#"}) else list(r_clean)
            bool_row: list[bool] = []
            for ch in tokens:
                if ch in ("X", "x", "1", "#"):
                    bool_row.append(True)
                elif ch in (".", "0", "_"):
                    bool_row.append(False)
                else:
                    issues.append(
                        _make_banana_or_invalid_issue(
                            spec,
                            f"{path}[{idx}]",
                            row,
                            f"Invalid character {ch!r} in row {idx} of core_mask (use 'X'/'1' for active and '.'/'0' for empty).",
                            line_map,
                        )
                    )
                    return None
        elif isinstance(row, Sequence) and not isinstance(row, (str, bytes)):
            bool_row = []
            for cell in row:
                if isinstance(cell, bool):
                    bool_row.append(cell)
                elif isinstance(cell, int) and cell in (0, 1):
                    bool_row.append(bool(cell))
                else:
                    issues.append(
                        _make_banana_or_invalid_issue(
                            spec,
                            f"{path}[{idx}]",
                            cell,
                            f"Invalid element {cell!r} in core_mask (use 0/1 or true/false).",
                            line_map,
                        )
                    )
                    return None
        else:
            issues.append(
                _make_banana_or_invalid_issue(
                    spec,
                    f"{path}[{idx}]",
                    row,
                    f"Row {idx} of core_mask must be a string or a list of 0/1.",
                    line_map,
                )
            )
            return None

        if width is None:
            width = len(bool_row)
            if width == 0:
                issues.append(
                    _make_banana_or_invalid_issue(
                        spec, f"{path}[{idx}]", row, "Empty row in core_mask.", line_map
                    )
                )
                return None
        elif len(bool_row) != width:
            issues.append(
                _make_banana_or_invalid_issue(
                    spec,
                    f"{path}[{idx}]",
                    row,
                    f"core_mask must be rectangular: row 0 has {width} columns, row {idx} has {len(bool_row)}.",
                    line_map,
                )
            )
            return None
        rows.append(tuple(bool_row))

    if not any(any(r) for r in rows):
        issues.append(
            _make_banana_or_invalid_issue(
                spec,
                path,
                raw,
                "core_mask must contain at least 1 active fuel assembly (`X` or `1`).",
                line_map,
            )
        )
        return None
    return tuple(rows)


def _validate_float_matrix(
    raw: Any,
    spec: FieldSpec,
    path: str,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
    *,
    expected_shape: tuple[int, int] | None = None,
    min_val: float = 0.0,
) -> tuple[tuple[float, ...], ...] | None:
    if is_banana_token(raw):
        issues.append(_make_banana_or_invalid_issue(spec, path, raw, "", line_map))
        return None
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) == 0:
        issues.append(
            _make_banana_or_invalid_issue(
                spec, path, raw, f"Expected a 2D numeric matrix in `{path}`.", line_map
            )
        )
        return None

    rows: list[tuple[float, ...]] = []
    width: int | None = None
    for r_idx, row in enumerate(raw):
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) == 0:
            issues.append(
                _make_banana_or_invalid_issue(
                    spec, f"{path}[{r_idx}]", row, f"Row {r_idx} must be a list of numbers.", line_map
                )
            )
            return None
        if width is None:
            width = len(row)
        elif len(row) != width:
            issues.append(
                _make_banana_or_invalid_issue(
                    spec,
                    f"{path}[{r_idx}]",
                    row,
                    f"Non-rectangular matrix: row 0 has {width} values, row {r_idx} has {len(row)}.",
                    line_map,
                )
            )
            return None
        f_row: list[float] = []
        for c_idx, cell in enumerate(row):
            val, err = parse_quantity(cell, None)
            if err is not None or val is None or val < min_val:
                issues.append(
                    _make_banana_or_invalid_issue(
                        spec,
                        f"{path}[{r_idx}][{c_idx}]",
                        cell,
                        err or f"Value must be >= {min_val:g}.",
                        line_map,
                    )
                )
                return None
            f_row.append(float(val))
        rows.append(tuple(f_row))

    if expected_shape is not None and (len(rows), width or 0) != expected_shape:
        issues.append(
            _make_banana_or_invalid_issue(
                spec,
                path,
                f"matrix {len(rows)}x{width or 0}",
                f"Incompatible shape: expected {expected_shape[0]}×{expected_shape[1]}, got {len(rows)}×{width or 0}.",
                line_map,
            )
        )
        return None
    return tuple(rows)


# ==================== SECTION PARSERS ====================


_BUNDLE_PRESET_NAMES = frozenset({"none", "pwr_3x3", "vera_17x17", "beavrs_17x17"})
_CORE_PRESET_NAMES = frozenset(
    {
        "beavrs_17x17",
        "core_beavrs_17x17",
        "minicore",
        "core_minicore_3x3",
        "heterogeneous_mixed",
        "core_heterogeneous_mixed",
        "heterogeneous_core",
        "mixed_core",
        "anomalous_fuel",
        "custom_reactor",
        "core_custom_reactor",
        "custom",
    }
)


def _load_geometry_preset_section(
    raw_preset: Any,
    expected_mode: str,
    spec: FieldSpec,
    path: str,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
    *,
    base_dir: Path | None,
) -> tuple[str | None, Mapping[str, Any] | None]:
    """Load the `geometry` section from a preset YAML file (official or user-provided)."""
    if is_banana_token(raw_preset):
        issues.append(_make_banana_or_invalid_issue(spec, path, raw_preset, "", line_map))
        return None, None
    if not isinstance(raw_preset, str):
        issues.append(
            _make_banana_or_invalid_issue(
                spec,
                path,
                raw_preset,
                f"Expected a preset name or `.yaml` path, got `{type(raw_preset).__name__}`.",
                line_map,
            )
        )
        return None, None

    key = raw_preset.strip()
    key_l = key.lower()
    if expected_mode == "bundle" and key_l == "none":
        return "none", None
    if expected_mode == "core" and key_l == "custom":
        return "custom", None

    resolved = resolve_example_path(key, base_dir=base_dir, expected_mode=expected_mode)
    if resolved is None:
        valid_names = list((spec.choices or {}).keys())
        issues.append(
            _make_banana_or_invalid_issue(
                spec,
                path,
                raw_preset,
                f"Base/example file {raw_preset!r} not found (neither in `examples/` nor as a `.yaml` path).",
                line_map,
                suggestion=suggest_closest(key_l, valid_names),
            )
        )
        return None, None

    try:
        doc, _ = load_base_input_mapping(str(resolved), base_dir=resolved.parent)
    except (FileNotFoundError, ValueError) as exc:
        issues.append(_make_banana_or_invalid_issue(spec, path, raw_preset, str(exc), line_map))
        return None, None

    geom_sec = doc.get("geometry")
    if not isinstance(geom_sec, Mapping) or str(geom_sec.get("type", "")).strip().lower() != expected_mode:
        issues.append(
            _make_banana_or_invalid_issue(
                spec,
                path,
                raw_preset,
                f"Preset file '{resolved.name}' has `geometry.type={geom_sec.get('type') if isinstance(geom_sec, Mapping) else None!r}`, "
                f"but `type: {expected_mode}` is expected here.",
                line_map,
            )
        )
        return None, None

    norm_name = (
        "beavrs_17x17"
        if key_l in ("beavrs_17x17", "core_beavrs_17x17", "core_beavrs")
        else (
            "minicore"
            if key_l in ("minicore", "core_minicore_3x3", "core_minicore")
            else (
                "heterogeneous_mixed"
                if key_l
                in (
                    "heterogeneous_mixed",
                    "core_heterogeneous_mixed",
                    "heterogeneous_core",
                    "mixed_core",
                    "anomalous_fuel",
                )
                else (
                    "custom_reactor"
                    if key_l in ("custom_reactor", "core_custom_reactor", "reator_customizado")
                    else key_l
                )
            )
        )
    )
    return norm_name, geom_sec


def _parse_bundle_geometry(
    sec: Mapping[str, Any],
    prefix: str,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
    *,
    default_n_z: int = 24,
    default_preset: str = "none",
    base_dir: Path | None = None,
) -> BundleGeometryInput | None:
    raw_preset = sec.get("preset", default_preset)
    if raw_preset is None:
        raw_preset = "none"

    preset, preset_geom = _load_geometry_preset_section(
        raw_preset,
        "bundle",
        BUNDLE_GEOMETRY_FIELDS["preset"],
        f"{prefix}.preset",
        line_map,
        issues,
        base_dir=base_dir,
    )
    if preset is None:
        return None

    # Merge the `geometry` section read directly from the preset `.yaml` file with local overrides
    if preset_geom is not None:
        base_g = {k: v for k, v in preset_geom.items() if k not in ("type", "preset")}
        user_g = {k: v for k, v in sec.items() if k != "preset"}
        eff_sec: Mapping[str, Any] = deep_merge_input_dicts(base_g, user_g)
        if (
            "guide_tube_arrangement" in user_g
            and str(user_g["guide_tube_arrangement"]).strip().lower() != "custom"
            and "guide_tube_positions" not in user_g
        ):
            eff_sec = {k: v for k, v in eff_sec.items() if k != "guide_tube_positions"}
        if "n_z" not in user_g and default_n_z != 24:
            eff_sec = {**eff_sec, "n_z": default_n_z}
    else:
        eff_sec = sec

    req_geom = preset == "none"

    n_rods = _validate_int(
        eff_sec, "n_rods", BUNDLE_GEOMETRY_FIELDS["n_rods"], f"{prefix}.n_rods", line_map, issues,
        required=req_geom,
    )
    pitch = _validate_float(
        eff_sec, "pitch", BUNDLE_GEOMETRY_FIELDS["pitch"], f"{prefix}.pitch", line_map, issues,
        required=req_geom,
    )
    rod_d = _validate_float(
        eff_sec, "rod_diameter", BUNDLE_GEOMETRY_FIELDS["rod_diameter"], f"{prefix}.rod_diameter", line_map, issues,
        required=req_geom,
    )
    height = _validate_float(
        eff_sec, "height", BUNDLE_GEOMETRY_FIELDS["height"], f"{prefix}.height", line_map, issues,
        required=req_geom,
    )
    n_z = _validate_int(
        eff_sec, "n_z", BUNDLE_GEOMETRY_FIELDS["n_z"], f"{prefix}.n_z", line_map, issues,
        default=default_n_z,
    )
    bc = _validate_enum(
        eff_sec,
        "boundary_condition",
        BUNDLE_GEOMETRY_FIELDS["boundary_condition"],
        f"{prefix}.boundary_condition",
        line_map,
        issues,
        default="wall",
    )
    wall_dist = _validate_float(
        eff_sec, "wall_distance", BUNDLE_GEOMETRY_FIELDS["wall_distance"], f"{prefix}.wall_distance", line_map, issues,
        default=None,
    )
    inc_wf = _validate_bool(
        eff_sec, "include_wall_friction", BUNDLE_GEOMETRY_FIELDS["include_wall_friction"], f"{prefix}.include_wall_friction",
        line_map, issues, default=None,
    )

    # Guide tubes (read directly from the preset YAML or user file)
    has_explicit_gt_pos = "guide_tube_positions" in eff_sec and eff_sec["guide_tube_positions"] is not None
    gt_arr_default = (
        "custom"
        if (has_explicit_gt_pos and "guide_tube_arrangement" not in eff_sec)
        else "none"
    )
    gt_arr = _validate_enum(
        eff_sec,
        "guide_tube_arrangement",
        BUNDLE_GEOMETRY_FIELDS["guide_tube_arrangement"],
        f"{prefix}.guide_tube_arrangement",
        line_map,
        issues,
        default=gt_arr_default,
    )
    gt_pos_raw = _validate_coord_list(
        eff_sec,
        "guide_tube_positions",
        BUNDLE_GEOMETRY_FIELDS["guide_tube_positions"],
        f"{prefix}.guide_tube_positions",
        line_map,
        issues,
        arity=2,
    )
    gt_diam = _validate_float(
        eff_sec,
        "guide_tube_diameter",
        BUNDLE_GEOMETRY_FIELDS["guide_tube_diameter"],
        f"{prefix}.guide_tube_diameter",
        line_map,
        issues,
        default=None,
    )

    if n_rods is None or pitch is None or rod_d is None or height is None or n_z is None or bc is None or gt_arr is None:
        return None

    # Cross-geometry validations
    if rod_d >= pitch:
        issues.append(
            _make_banana_or_invalid_issue(
                BUNDLE_GEOMETRY_FIELDS["rod_diameter"],
                f"{prefix}.rod_diameter",
                sec.get("rod_diameter", rod_d),
                f"rod_diameter ({rod_d * 1e3:.3f} mm) must be strictly less than pitch ({pitch * 1e3:.3f} mm).",
                line_map,
            )
        )
    if wall_dist is not None and wall_dist <= 0.5 * rod_d:
        issues.append(
            _make_banana_or_invalid_issue(
                BUNDLE_GEOMETRY_FIELDS["wall_distance"],
                f"{prefix}.wall_distance",
                sec.get("wall_distance", wall_dist),
                f"wall_distance ({wall_dist * 1e3:.3f} mm) must be greater than the rod radius ({0.5 * rod_d * 1e3:.3f} mm).",
                line_map,
            )
        )
    if gt_diam is not None and gt_diam >= pitch:
        issues.append(
            _make_banana_or_invalid_issue(
                BUNDLE_GEOMETRY_FIELDS["guide_tube_diameter"],
                f"{prefix}.guide_tube_diameter",
                sec.get("guide_tube_diameter", gt_diam),
                f"guide_tube_diameter ({gt_diam * 1e3:.3f} mm) must be strictly less than pitch ({pitch * 1e3:.3f} mm).",
                line_map,
            )
        )
    if bc == "symmetry" and inc_wf is True:
        issues.append(
            _make_banana_or_invalid_issue(
                BUNDLE_GEOMETRY_FIELDS["include_wall_friction"],
                f"{prefix}.include_wall_friction",
                True,
                "boundary_condition='symmetry' is incompatible with include_wall_friction=true (symmetry has no wall friction).",
                line_map,
            )
        )

    gt_positions: tuple[tuple[int, int], ...] = ()
    if gt_arr == "custom":
        gt_positions = tuple((int(p[0]), int(p[1])) for p in gt_pos_raw)
        for ry, rx in gt_positions:
            if not (0 <= ry < n_rods and 0 <= rx < n_rods):
                issues.append(
                    _make_banana_or_invalid_issue(
                        BUNDLE_GEOMETRY_FIELDS["guide_tube_positions"],
                        f"{prefix}.guide_tube_positions",
                        [ry, rx],
                        f"Guide tube position ({ry}, {rx}) is out of bounds for {n_rods}×{n_rods} lattice (0..{n_rods - 1}).",
                        line_map,
                    )
                )
    else:
        try:
            gt_positions = get_standard_guide_tube_positions(gt_arr, n_rods=n_rods)
        except ValueError as exc:
            issues.append(
                _make_banana_or_invalid_issue(
                    BUNDLE_GEOMETRY_FIELDS["guide_tube_arrangement"],
                    f"{prefix}.guide_tube_arrangement",
                    sec.get("guide_tube_arrangement", gt_arr),
                    str(exc),
                    line_map,
                )
            )

    cr_pos_raw = _validate_coord_list(
        eff_sec,
        "control_rod_positions",
        BUNDLE_GEOMETRY_FIELDS["control_rod_positions"],
        f"{prefix}.control_rod_positions",
        line_map,
        issues,
        arity=2,
    )
    cr_positions = tuple((int(p[0]), int(p[1])) for p in cr_pos_raw)
    gt_set_chk = set(gt_positions)
    for ry, rx in cr_positions:
        if not (0 <= ry < n_rods and 0 <= rx < n_rods):
            issues.append(
                _make_banana_or_invalid_issue(
                    BUNDLE_GEOMETRY_FIELDS["control_rod_positions"],
                    f"{prefix}.control_rod_positions",
                    [ry, rx],
                    f"Control rod position ({ry}, {rx}) is out of bounds for {n_rods}x{n_rods} lattice.",
                    line_map,
                )
            )
        elif gt_set_chk and (ry, rx) not in gt_set_chk:
            issues.append(
                _make_banana_or_invalid_issue(
                    BUNDLE_GEOMETRY_FIELDS["control_rod_positions"],
                    f"{prefix}.control_rod_positions",
                    [ry, rx],
                    f"Control rod position ({ry}, {rx}) must coincide with an existing guide tube position.",
                    line_map,
                )
            )

    assy_width = _validate_float(
        eff_sec,
        "assembly_width",
        BUNDLE_GEOMETRY_FIELDS["assembly_width"],
        f"{prefix}.assembly_width",
        line_map,
        issues,
        default=None,
    )

    ln_k_b, ln_blk_b, ln_len_b, ln_gt_b = 0.0, 0.0, 0.0, "standard"
    un_k_b, un_blk_b, un_len_b, un_gt_b = 0.0, 0.0, 0.0, "standard"
    raw_b_noz = eff_sec.get("nozzles")
    if isinstance(raw_b_noz, Mapping):
        raw_lo = raw_b_noz.get("lower")
        if isinstance(raw_lo, Mapping):
            kv = _validate_float(raw_lo, "k_base", LOWER_NOZZLE_FIELDS["k_base"], f"{prefix}.nozzles.lower.k_base", line_map, issues, default=None)
            if kv is None:
                kv = _validate_float(raw_lo, "k_loss", LOWER_NOZZLE_FIELDS["k_loss"], f"{prefix}.nozzles.lower.k_loss", line_map, issues, default=0.0)
            ln_k_b = 0.0 if kv is None else kv
            bv = _validate_float(raw_lo, "blockage_ratio", LOWER_NOZZLE_FIELDS["blockage_ratio"], f"{prefix}.nozzles.lower.blockage_ratio", line_map, issues, default=0.0)
            ln_blk_b = 0.0 if bv is None else bv
            lv = _validate_float(raw_lo, "length", LOWER_NOZZLE_FIELDS["length"], f"{prefix}.nozzles.lower.length", line_map, issues, default=0.0)
            ln_len_b = 0.0 if lv is None else lv
            gv = _validate_string(raw_lo, "geometry_type", LOWER_NOZZLE_FIELDS["geometry_type"], f"{prefix}.nozzles.lower.geometry_type", line_map, issues, default="standard")
            ln_gt_b = "standard" if gv is None else gv
        raw_up = raw_b_noz.get("upper")
        if isinstance(raw_up, Mapping):
            kv = _validate_float(raw_up, "k_base", UPPER_NOZZLE_FIELDS["k_base"], f"{prefix}.nozzles.upper.k_base", line_map, issues, default=None)
            if kv is None:
                kv = _validate_float(raw_up, "k_loss", UPPER_NOZZLE_FIELDS["k_loss"], f"{prefix}.nozzles.upper.k_loss", line_map, issues, default=0.0)
            un_k_b = 0.0 if kv is None else kv
            bv = _validate_float(raw_up, "blockage_ratio", UPPER_NOZZLE_FIELDS["blockage_ratio"], f"{prefix}.nozzles.upper.blockage_ratio", line_map, issues, default=0.0)
            un_blk_b = 0.0 if bv is None else bv
            lv = _validate_float(raw_up, "length", UPPER_NOZZLE_FIELDS["length"], f"{prefix}.nozzles.upper.length", line_map, issues, default=0.0)
            un_len_b = 0.0 if lv is None else lv
            gv = _validate_string(raw_up, "geometry_type", UPPER_NOZZLE_FIELDS["geometry_type"], f"{prefix}.nozzles.upper.geometry_type", line_map, issues, default="standard")
            un_gt_b = "standard" if gv is None else gv

    return BundleGeometryInput(
        preset=preset,
        n_rods=n_rods,
        pitch=pitch,
        rod_diameter=rod_d,
        height=height,
        n_z=n_z,
        wall_distance=wall_dist,
        include_wall_friction=inc_wf,
        boundary_condition=bc,
        guide_tube_arrangement=gt_arr,
        guide_tube_positions=gt_positions,
        guide_tube_diameter=gt_diam,
        control_rod_positions=cr_positions,
        assembly_width=assy_width,
        lower_nozzle_k=ln_k_b,
        lower_nozzle_blockage=ln_blk_b,
        lower_nozzle_length=ln_len_b,
        lower_nozzle_geometry_type=ln_gt_b,
        upper_nozzle_k=un_k_b,
        upper_nozzle_blockage=un_blk_b,
        upper_nozzle_length=un_len_b,
        upper_nozzle_geometry_type=un_gt_b,
    )


def _parse_bypass(
    sec: Mapping[str, Any],
    prefix: str,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
) -> BypassInput:
    enabled = _validate_bool(sec, "enabled", BYPASS_FIELDS["enabled"], f"{prefix}.enabled", line_map, issues, default=True)
    area = _validate_float(sec, "area", BYPASS_FIELDS["area"], f"{prefix}.area", line_map, issues, default=None)
    area_frac = _validate_float(
        sec, "area_fraction", BYPASS_FIELDS["area_fraction"], f"{prefix}.area_fraction", line_map, issues, default=0.06
    )
    dh = _validate_float(sec, "dh", BYPASS_FIELDS["dh"], f"{prefix}.dh", line_map, issues, default=0.020)
    flow_frac = _validate_float(
        sec, "flow_fraction", BYPASS_FIELDS["flow_fraction"], f"{prefix}.flow_fraction", line_map, issues, default=0.05
    )
    gamma_frac = _validate_float(
        sec,
        "gamma_heating_fraction",
        BYPASS_FIELDS["gamma_heating_fraction"],
        f"{prefix}.gamma_heating_fraction",
        line_map,
        issues,
        default=0.0,
    )
    return BypassInput(
        enabled=True if enabled is None else enabled,
        area=area,
        area_fraction=0.06 if area_frac is None else area_frac,
        dh=0.020 if dh is None else dh,
        flow_fraction=0.05 if flow_frac is None else flow_frac,
        gamma_heating_fraction=0.0 if gamma_frac is None else gamma_frac,
    )


def _parse_spider(
    sec: Mapping[str, Any],
    prefix: str,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
) -> SpiderInput:
    k_seated = _validate_float(sec, "k_seated", SPIDER_FIELDS["k_seated"], f"{prefix}.k_seated", line_map, issues, default=2.0)
    blk_seated = _validate_float(
        sec, "blockage_seated", SPIDER_FIELDS["blockage_seated"], f"{prefix}.blockage_seated", line_map, issues, default=0.25
    )
    decay = _validate_float(
        sec, "decay_fraction", SPIDER_FIELDS["decay_fraction"], f"{prefix}.decay_fraction", line_map, issues, default=0.20
    )
    smode = _validate_enum(
        sec, "spatial_mode", SPIDER_FIELDS["spatial_mode"], f"{prefix}.spatial_mode", line_map, issues, default="guide_tube_channels"
    )
    def_ins = _validate_float(
        sec, "default_insertion", SPIDER_FIELDS["default_insertion"], f"{prefix}.default_insertion", line_map, issues, default=0.0
    )
    ins_map = _validate_coord_float_map(
        sec, "insertions", SPIDER_FIELDS["insertions"], f"{prefix}.insertions", line_map, issues,
        arity=2, min_val=0.0, max_val=1.0,
    )
    return SpiderInput(
        k_seated=2.0 if k_seated is None else k_seated,
        blockage_seated=0.25 if blk_seated is None else blk_seated,
        decay_fraction=0.20 if decay is None else decay,
        spatial_mode="guide_tube_channels" if smode is None else smode,
        default_insertion=0.0 if def_ins is None else def_ins,
        insertions=tuple(((int(c[0]), int(c[1])), v) for c, v in ins_map),
    )


def _parse_nozzles(
    sec: Mapping[str, Any],
    prefix: str,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
) -> tuple[LowerNozzleInput | None, UpperNozzleInput | None]:
    lower_out: LowerNozzleInput | None = None
    upper_out: UpperNozzleInput | None = None

    low_sec = _extract_section(sec, "lower", NOZZLES_FIELDS["lower"], f"{prefix}.lower", line_map, issues)
    if low_sec:
        k_base = _validate_float(low_sec, "k_base", LOWER_NOZZLE_FIELDS["k_base"], f"{prefix}.lower.k_base", line_map, issues, default=0.0)
        blk_r = _validate_float(
            low_sec, "blockage_ratio", LOWER_NOZZLE_FIELDS["blockage_ratio"], f"{prefix}.lower.blockage_ratio", line_map, issues, default=0.0
        )
        ak = _validate_coord_float_map(
            low_sec, "assembly_k_loss", LOWER_NOZZLE_FIELDS["assembly_k_loss"], f"{prefix}.lower.assembly_k_loss", line_map, issues, arity=2, min_val=0.0
        )
        ab = _validate_coord_float_map(
            low_sec, "assembly_blockage", LOWER_NOZZLE_FIELDS["assembly_blockage"], f"{prefix}.lower.assembly_blockage", line_map, issues, arity=2, min_val=0.0, max_val=1.0
        )
        sk = _validate_coord_float_map(
            low_sec, "subchannel_k_loss", LOWER_NOZZLE_FIELDS["subchannel_k_loss"], f"{prefix}.lower.subchannel_k_loss", line_map, issues, arity=4, min_val=0.0
        )
        sb = _validate_coord_float_map(
            low_sec, "subchannel_blockage", LOWER_NOZZLE_FIELDS["subchannel_blockage"], f"{prefix}.lower.subchannel_blockage", line_map, issues, arity=4, min_val=0.0, max_val=1.0
        )
        bk = _validate_float(
            low_sec, "bypass_k_loss", LOWER_NOZZLE_FIELDS["bypass_k_loss"], f"{prefix}.lower.bypass_k_loss", line_map, issues, default=None
        )
        lower_out = LowerNozzleInput(
            k_base=0.0 if k_base is None else k_base,
            blockage_ratio=0.0 if blk_r is None else blk_r,
            assembly_k_loss=tuple(((int(c[0]), int(c[1])), v) for c, v in ak),
            assembly_blockage=tuple(((int(c[0]), int(c[1])), v) for c, v in ab),
            subchannel_k_loss=tuple(((int(c[0]), int(c[1]), int(c[2]), int(c[3])), v) for c, v in sk),
            subchannel_blockage=tuple(((int(c[0]), int(c[1]), int(c[2]), int(c[3])), v) for c, v in sb),
            bypass_k_loss=bk,
        )

    up_sec = _extract_section(sec, "upper", NOZZLES_FIELDS["upper"], f"{prefix}.upper", line_map, issues)
    if up_sec:
        k_base = _validate_float(up_sec, "k_base", UPPER_NOZZLE_FIELDS["k_base"], f"{prefix}.upper.k_base", line_map, issues, default=0.0)
        blk_r = _validate_float(
            up_sec, "blockage_ratio", UPPER_NOZZLE_FIELDS["blockage_ratio"], f"{prefix}.upper.blockage_ratio", line_map, issues, default=0.0
        )
        ak = _validate_coord_float_map(
            up_sec, "assembly_k_loss", UPPER_NOZZLE_FIELDS["assembly_k_loss"], f"{prefix}.upper.assembly_k_loss", line_map, issues, arity=2, min_val=0.0
        )
        ab = _validate_coord_float_map(
            up_sec, "assembly_blockage", UPPER_NOZZLE_FIELDS["assembly_blockage"], f"{prefix}.upper.assembly_blockage", line_map, issues, arity=2, min_val=0.0, max_val=1.0
        )
        sk = _validate_coord_float_map(
            up_sec, "subchannel_k_loss", UPPER_NOZZLE_FIELDS["subchannel_k_loss"], f"{prefix}.upper.subchannel_k_loss", line_map, issues, arity=4, min_val=0.0
        )
        sb = _validate_coord_float_map(
            up_sec, "subchannel_blockage", UPPER_NOZZLE_FIELDS["subchannel_blockage"], f"{prefix}.upper.subchannel_blockage", line_map, issues, arity=4, min_val=0.0, max_val=1.0
        )
        bk = _validate_float(
            up_sec, "bypass_k_loss", UPPER_NOZZLE_FIELDS["bypass_k_loss"], f"{prefix}.upper.bypass_k_loss", line_map, issues, default=0.0
        )
        sp_sec = _extract_section(up_sec, "spider", UPPER_NOZZLE_FIELDS["spider"], f"{prefix}.upper.spider", line_map, issues)
        spider = _parse_spider(sp_sec, f"{prefix}.upper.spider", line_map, issues) if sp_sec else None
        upper_out = UpperNozzleInput(
            k_base=0.0 if k_base is None else k_base,
            blockage_ratio=0.0 if blk_r is None else blk_r,
            assembly_k_loss=tuple(((int(c[0]), int(c[1])), v) for c, v in ak),
            assembly_blockage=tuple(((int(c[0]), int(c[1])), v) for c, v in ab),
            subchannel_k_loss=tuple(((int(c[0]), int(c[1]), int(c[2]), int(c[3])), v) for c, v in sk),
            subchannel_blockage=tuple(((int(c[0]), int(c[1]), int(c[2]), int(c[3])), v) for c, v in sb),
            bypass_k_loss=0.0 if bk is None else bk,
            spider=spider,
        )

    return lower_out, upper_out


def _check_core_coord(
    ay: int,
    ax: int,
    mask: tuple[tuple[bool, ...], ...],
    spec: FieldSpec,
    path: str,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
) -> None:
    n_ay = len(mask)
    n_ax = len(mask[0]) if n_ay > 0 else 0
    if not (0 <= ay < n_ay and 0 <= ax < n_ax):
        issues.append(
            _make_banana_or_invalid_issue(
                spec,
                path,
                [ay, ax],
                f"Assembly ({ay}, {ax}) is outside the core grid ({n_ay}×{n_ax}, indices 0..{n_ay - 1} and 0..{n_ax - 1}).",
                line_map,
            )
        )
    elif not mask[ay][ax]:
        issues.append(
            _make_banana_or_invalid_issue(
                spec,
                path,
                [ay, ax],
                f"Position ({ay}, {ax}) is empty (no fuel assembly) in `core_mask`.",
                line_map,
            )
        )


def _parse_core_geometry(
    sec: Mapping[str, Any],
    line_map: Mapping[str, int],
    issues: list[InputIssue],
    *,
    base_dir: Path | None = None,
) -> CoreGeometryInput | None:
    has_mask = "core_mask" in sec and sec["core_mask"] is not None
    if "preset" not in sec or sec["preset"] is None:
        if has_mask:
            preset: str | None = "custom"
            preset_geom: Mapping[str, Any] | None = None
        else:
            issues.append(_make_missing_issue(CORE_GEOMETRY_FIELDS["preset"], "geometry.preset"))
            preset = None
            preset_geom = None
    else:
        preset, preset_geom = _load_geometry_preset_section(
            sec["preset"],
            "core",
            CORE_GEOMETRY_FIELDS["preset"],
            "geometry.preset",
            line_map,
            issues,
            base_dir=base_dir,
        )

    name = _validate_string(sec, "name", CORE_GEOMETRY_FIELDS["name"], "geometry.name", line_map, issues, default="")
    n_z = _validate_int(sec, "n_z", CORE_GEOMETRY_FIELDS["n_z"], "geometry.n_z", line_map, issues, default=12)
    def_sym = (
        str(preset_geom.get("symmetry", "quarter")).strip().lower()
        if preset_geom is not None
        else ("full" if preset == "minicore" else "quarter")
    )
    sym = _validate_enum(
        sec, "symmetry", CORE_GEOMETRY_FIELDS["symmetry"], "geometry.symmetry", line_map, issues,
        default=def_sym,
    )
    bmode = _validate_enum(
        sec, "boundary_mode", CORE_GEOMETRY_FIELDS["boundary_mode"], "geometry.boundary_mode", line_map, issues, default="shared"
    )
    def_fid = _validate_enum(
        sec, "default_fidelity", CORE_GEOMETRY_FIELDS["default_fidelity"], "geometry.default_fidelity", line_map, issues, default="lumped_1ch"
    )
    inc_baffle = _validate_bool(
        sec,
        "include_baffle_wall_friction",
        CORE_GEOMETRY_FIELDS["include_baffle_wall_friction"],
        "geometry.include_baffle_wall_friction",
        line_map,
        issues,
        default=True,
    )
    divfree = _validate_bool(
        sec,
        "compute_divfree_swirl",
        CORE_GEOMETRY_FIELDS["compute_divfree_swirl"],
        "geometry.compute_divfree_swirl",
        line_map,
        issues,
        default=False,
    )
    zoom_raw = _validate_coord_list(
        sec, "zoom_assemblies", CORE_GEOMETRY_FIELDS["zoom_assemblies"], "geometry.zoom_assemblies", line_map, issues, arity=2
    )
    zoom_list = tuple((int(c[0]), int(c[1])) for c in zoom_raw)

    # assembly_fidelities: coord -> fidelity mapping
    assy_fids: list[tuple[tuple[int, int], str]] = []
    if "assembly_fidelities" in sec and sec["assembly_fidelities"] is not None:
        raw_af = sec["assembly_fidelities"]
        af_spec = CORE_GEOMETRY_FIELDS["assembly_fidelities"]
        if is_banana_token(raw_af) or not isinstance(raw_af, Mapping):
            issues.append(
                _make_banana_or_invalid_issue(
                    af_spec,
                    "geometry.assembly_fidelities",
                    raw_af,
                    "Expected YAML mapping `'ay,ax': lumped_1ch | lumped_4ch | pin_by_pin`.",
                    line_map,
                )
            )
        else:
            for rk, rv in raw_af.items():
                kpath = f"geometry.assembly_fidelities.{rk}"
                coord = _parse_coord_tuple(rk, 2)
                if coord is None:
                    issues.append(
                        _make_banana_or_invalid_issue(
                            af_spec, kpath, rk, f"Invalid coordinate {rk!r}: use `'ay,ax'`.", line_map
                        )
                    )
                    continue
                if is_banana_token(rv) or not isinstance(rv, str) or rv.strip().lower() not in VALID_FIDELITIES:
                    sugg = suggest_closest(str(rv), sorted(VALID_FIDELITIES)) if isinstance(rv, str) else None
                    issues.append(
                        _make_banana_or_invalid_issue(
                            CORE_GEOMETRY_FIELDS["default_fidelity"],
                            kpath,
                            rv,
                            f"Invalid fidelity {rv!r} for assembly {coord}.",
                            line_map,
                            suggestion=sugg,
                        )
                    )
                    continue
                assy_fids.append(((int(coord[0]), int(coord[1])), rv.strip().lower()))

    # core_mask + assembly + assembly_pitch loaded from the preset YAML file (or defined by the user)
    core_mask: tuple[tuple[bool, ...], ...] | None = None
    n_side_core: int | None = None
    if has_mask:
        core_mask = _validate_core_mask(
            sec["core_mask"], CORE_GEOMETRY_FIELDS["core_mask"], "geometry.core_mask", line_map, issues
        )
    elif preset == "minicore":
        n_side_core = _validate_int(
            sec, "n_assemblies_side", CORE_GEOMETRY_FIELDS["n_assemblies_side"], "geometry.n_assemblies_side",
            line_map, issues, default=3,
        )
        if n_side_core is not None:
            core_mask = tuple(tuple(True for _ in range(n_side_core)) for _ in range(n_side_core))
    elif preset_geom is not None and "core_mask" in preset_geom:
        core_mask = _validate_core_mask(
            preset_geom["core_mask"], CORE_GEOMETRY_FIELDS["core_mask"], "geometry.core_mask", line_map, issues
        )
    elif preset == "custom":
        issues.append(_make_missing_issue(CORE_GEOMETRY_FIELDS["core_mask"], "geometry.core_mask"))

    # Base fuel assembly of the core (read from the preset YAML if not overridden)
    preset_assy_sec = (
        preset_geom.get("assembly")
        if (preset_geom is not None and isinstance(preset_geom.get("assembly"), Mapping))
        else None
    )
    assy_sec = _extract_section(
        sec,
        "assembly",
        CORE_GEOMETRY_FIELDS["assembly"],
        "geometry.assembly",
        line_map,
        issues,
        required=(preset == "custom" and preset_assy_sec is None),
        allowed_override=CORE_ASSEMBLY_FIELDS,
    )
    eff_n_z = 12 if n_z is None else n_z
    if assy_sec is not None:
        merged_assy: Mapping[str, Any] = (
            deep_merge_input_dicts(preset_assy_sec, assy_sec)
            if preset_assy_sec is not None
            else assy_sec
        )
        assy_in = _parse_bundle_geometry(
            merged_assy,
            "geometry.assembly",
            line_map,
            issues,
            default_n_z=eff_n_z,
            base_dir=base_dir,
        )
    elif preset_assy_sec is not None:
        assy_with_nz = {**preset_assy_sec, "n_z": eff_n_z}
        assy_in = _parse_bundle_geometry(
            assy_with_nz,
            "geometry.assembly",
            line_map,
            issues,
            default_n_z=eff_n_z,
            base_dir=base_dir,
        )
    else:
        assy_in = None

    preset_ap_raw = preset_geom.get("assembly_pitch") if preset_geom is not None else None
    ap_source: Mapping[str, Any] = (
        sec
        if ("assembly_pitch" in sec and sec["assembly_pitch"] is not None)
        else ({"assembly_pitch": preset_ap_raw} if preset_ap_raw is not None else {})
    )
    assy_pitch = _validate_float(
        ap_source,
        "assembly_pitch",
        CORE_GEOMETRY_FIELDS["assembly_pitch"],
        "geometry.assembly_pitch",
        line_map,
        issues,
        default=None,
    )
    if assy_in is not None and assy_pitch is not None:
        min_ap = assy_in.n_rods * assy_in.pitch
        if assy_pitch < min_ap - 1e-12:
            issues.append(
                _make_banana_or_invalid_issue(
                    CORE_GEOMETRY_FIELDS["assembly_pitch"],
                    "geometry.assembly_pitch",
                    sec.get("assembly_pitch", assy_pitch),
                    f"assembly_pitch ({assy_pitch * 1e3:.3f} mm) cannot be less than n_rods * pitch ({min_ap * 1e3:.3f} mm).",
                    line_map,
                )
            )

    byp_sec = _extract_section(sec, "bypass", CORE_GEOMETRY_FIELDS["bypass"], "geometry.bypass", line_map, issues)
    if byp_sec is not None:
        byp_parsed = _parse_bypass(byp_sec, "geometry.bypass", line_map, issues)
        bypass_in: BypassInput | None = byp_parsed if byp_parsed.enabled else None
    elif preset_geom is not None and isinstance(preset_geom.get("bypass"), Mapping):
        byp_parsed = _parse_bypass(preset_geom["bypass"], "geometry.bypass", line_map, issues)
        bypass_in = byp_parsed if byp_parsed.enabled else None
    else:
        bypass_in = None

    noz_sec = _extract_section(sec, "nozzles", CORE_GEOMETRY_FIELDS["nozzles"], "geometry.nozzles", line_map, issues)
    lower_noz, upper_noz = _parse_nozzles(noz_sec, "geometry.nozzles", line_map, issues) if noz_sec else (None, None)

    # Distinct fuel assembly types and core layout (v0.3.2 — optional)
    parsed_assy_types: tuple[CoreAssemblyTypeInput, ...] = ()
    if assy_in is not None:
        raw_types_val = sec.get("assembly_types")
        if raw_types_val is None and preset_geom is not None:
            raw_types_val = preset_geom.get("assembly_types")
        if raw_types_val is not None:
            parsed_assy_types = _parse_core_assembly_types(
                raw_types_val,
                assy_in,
                assy_pitch,
                line_map,
                issues,
                base_dir=base_dir,
            )

    parsed_type_map: tuple[tuple[tuple[int, int], str], ...] = ()
    if core_mask is not None:
        valid_type_names = {"default"} | {t.name for t in parsed_assy_types}
        has_user_tmap = ("assembly_type_map" in sec and sec["assembly_type_map"] is not None) or (
            "assembly_type_overrides" in sec and sec["assembly_type_overrides"] is not None
        )
        tmap_src: Mapping[str, Any] = (
            sec
            if has_user_tmap
            else (
                preset_geom
                if (
                    preset_geom is not None
                    and (
                        preset_geom.get("assembly_type_map") is not None
                        or preset_geom.get("assembly_type_overrides") is not None
                    )
                )
                else {}
            )
        )
        if tmap_src:
            parsed_type_map = _parse_assembly_type_assignments(
                tmap_src, core_mask, valid_type_names, line_map, issues
            )

    # Validate coordinates against core_mask
    if core_mask is not None:
        for ay, ax in zoom_list:
            _check_core_coord(ay, ax, core_mask, CORE_GEOMETRY_FIELDS["zoom_assemblies"], "geometry.zoom_assemblies", line_map, issues)
        for (ay, ax), _ in assy_fids:
            _check_core_coord(ay, ax, core_mask, CORE_GEOMETRY_FIELDS["assembly_fidelities"], "geometry.assembly_fidelities", line_map, issues)
        if lower_noz is not None:
            for (ay, ax), _ in (*lower_noz.assembly_k_loss, *lower_noz.assembly_blockage):
                _check_core_coord(ay, ax, core_mask, LOWER_NOZZLE_FIELDS["assembly_blockage"], "geometry.nozzles.lower", line_map, issues)
            for (ay, ax, _, _), _ in (*lower_noz.subchannel_k_loss, *lower_noz.subchannel_blockage):
                _check_core_coord(ay, ax, core_mask, LOWER_NOZZLE_FIELDS["subchannel_blockage"], "geometry.nozzles.lower", line_map, issues)
        if upper_noz is not None:
            for (ay, ax), _ in (*upper_noz.assembly_k_loss, *upper_noz.assembly_blockage):
                _check_core_coord(ay, ax, core_mask, UPPER_NOZZLE_FIELDS["assembly_blockage"], "geometry.nozzles.upper", line_map, issues)
            for (ay, ax, _, _), _ in (*upper_noz.subchannel_k_loss, *upper_noz.subchannel_blockage):
                _check_core_coord(ay, ax, core_mask, UPPER_NOZZLE_FIELDS["subchannel_blockage"], "geometry.nozzles.upper", line_map, issues)
            if upper_noz.spider is not None:
                for (ay, ax), _ in upper_noz.spider.insertions:
                    _check_core_coord(ay, ax, core_mask, SPIDER_FIELDS["insertions"], "geometry.nozzles.upper.spider.insertions", line_map, issues)

    if preset is None or core_mask is None or assy_in is None or sym is None or bmode is None or def_fid is None:
        return None

    # Optional core lateral thermal boundary condition (§12.12.3)
    tbc_in = CoreThermalBCInput()
    raw_tbc = sec.get("thermal_bc")
    if isinstance(raw_tbc, Mapping):
        try:
            from pysubchannel.config.schema import CoreLateralThermalBCConfig

            tbc_cfg = CoreLateralThermalBCConfig.model_validate(dict(raw_tbc))
            tbc_in = CoreThermalBCInput(
                mode=tbc_cfg.mode,
                loss_model=tbc_cfg.loss_model,
                u_ext_w_m2k=tbc_cfg.u_ext_w_m2k,
                t_amb_k=tbc_cfg.t_amb_k,
                q_flux_w_m2=tbc_cfg.q_flux_w_m2,
                total_loss_w=tbc_cfg.total_loss_w,
                loss_fraction=tbc_cfg.loss_fraction,
                max_picard_iter=tbc_cfg.max_picard_iter,
                tol_rel=tbc_cfg.tol_rel,
            )
        except Exception as exc:  # noqa: BLE001
            issues.append(
                _make_banana_or_invalid_issue(
                    CORE_GEOMETRY_FIELDS["thermal_bc"],
                    "geometry.thermal_bc",
                    raw_tbc,
                    str(exc),
                    line_map,
                )
            )
    tot_ax_len = _validate_float(
        sec,
        "total_axial_length",
        CORE_GEOMETRY_FIELDS["total_axial_length"],
        "geometry.total_axial_length",
        line_map,
        issues,
        default=None,
    )
    ax_coup_meth = _validate_enum(
        sec,
        "axial_coupling_method",
        CORE_GEOMETRY_FIELDS["axial_coupling_method"],
        "geometry.axial_coupling_method",
        line_map,
        issues,
        default="conforming",
    )

    return CoreGeometryInput(
        preset=preset,
        name=name or f"{preset}_{sym}_{def_fid}",
        n_z=assy_in.n_z,
        n_assemblies_side=n_side_core,
        core_mask=core_mask,
        assembly=assy_in,
        assembly_pitch=assy_pitch,
        symmetry=sym,
        boundary_mode=bmode,
        default_fidelity=def_fid,
        zoom_assemblies=zoom_list,
        assembly_fidelities=tuple(sorted(assy_fids, key=lambda x: x[0])),
        include_baffle_wall_friction=True if inc_baffle is None else inc_baffle,
        bypass=bypass_in,
        lower_nozzle=lower_noz,
        upper_nozzle=upper_noz,
        compute_divfree_swirl=False if divfree is None else divfree,
        assembly_types=parsed_assy_types,
        assembly_type_map=parsed_type_map,
        thermal_bc=tbc_in,
        total_axial_length=tot_ax_len,
        axial_coupling_method=ax_coup_meth or "conforming",
    )


def _parse_local_blockages(
    raw_list: Any,
    path: str,
    n_rods: int,
    height: float,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
) -> tuple[LocalAxialBlockageSpec, ...]:
    """Validate and build `local_blockages` for a fuel assembly type."""
    list_spec = CORE_ASSEMBLY_TYPE_FIELDS["local_blockages"]
    if is_banana_token(raw_list) or not isinstance(raw_list, Sequence) or isinstance(raw_list, (str, bytes)):
        issues.append(
            _make_banana_or_invalid_issue(
                list_spec,
                path,
                raw_list,
                f"`{path}` must be a YAML list of localized axial blockages.",
                line_map,
            )
        )
        return ()

    out: list[LocalAxialBlockageSpec] = []
    n_sub = n_rods + 1
    for idx, raw_item in enumerate(raw_list):
        ipref = f"{path}[{idx}]"
        if is_banana_token(raw_item) or not isinstance(raw_item, Mapping):
            issues.append(
                _make_banana_or_invalid_issue(
                    list_spec,
                    ipref,
                    raw_item,
                    f"Item #{idx} of `{path}` must be a YAML mapping with `z_center`, `length`, and `blockage_ratio`.",
                    line_map,
                )
            )
            continue
        issues.extend(unknown_keys_issues(raw_item, LOCAL_BLOCKAGE_ITEM_FIELDS, ipref, line_map))
        zc = _validate_float(
            raw_item,
            "z_center",
            LOCAL_BLOCKAGE_ITEM_FIELDS["z_center"],
            f"{ipref}.z_center",
            line_map,
            issues,
            required=True,
        )
        length = _validate_float(
            raw_item,
            "length",
            LOCAL_BLOCKAGE_ITEM_FIELDS["length"],
            f"{ipref}.length",
            line_map,
            issues,
            default=0.040,
        )
        br = _validate_float(
            raw_item,
            "blockage_ratio",
            LOCAL_BLOCKAGE_ITEM_FIELDS["blockage_ratio"],
            f"{ipref}.blockage_ratio",
            line_map,
            issues,
            default=0.30,
        )
        k_ovr = _validate_float(
            raw_item,
            "k_loss_override",
            LOCAL_BLOCKAGE_ITEM_FIELDS["k_loss_override"],
            f"{ipref}.k_loss_override",
            line_map,
            issues,
            default=None,
        )
        desc = _validate_string(
            raw_item,
            "description",
            LOCAL_BLOCKAGE_ITEM_FIELDS["description"],
            f"{ipref}.description",
            line_map,
            issues,
            default="",
        )
        subs_raw = _validate_coord_list(
            raw_item,
            "subchannels",
            LOCAL_BLOCKAGE_ITEM_FIELDS["subchannels"],
            f"{ipref}.subchannels",
            line_map,
            issues,
            arity=2,
        )
        subs: list[tuple[int, int]] = []
        for sc in subs_raw:
            sy, sx = int(sc[0]), int(sc[1])
            if not (0 <= sy < n_sub and 0 <= sx < n_sub):
                issues.append(
                    _make_banana_or_invalid_issue(
                        LOCAL_BLOCKAGE_ITEM_FIELDS["subchannels"],
                        f"{ipref}.subchannels",
                        [sy, sx],
                        f"Local subchannel ({sy}, {sx}) is outside valid bounds [0, {n_sub - 1}].",
                        line_map,
                    )
                )
            else:
                subs.append((sy, sx))

        if zc is not None and (zc < 0.0 or zc > height):
            issues.append(
                _make_banana_or_invalid_issue(
                    LOCAL_BLOCKAGE_ITEM_FIELDS["z_center"],
                    f"{ipref}.z_center",
                    raw_item.get("z_center", zc),
                    f"z_center ({zc:.4f} m) is outside active core height [0, {height:.4f}] m.",
                    line_map,
                )
            )
            continue

        if zc is not None and length is not None and br is not None:
            try:
                out.append(
                    LocalAxialBlockageSpec(
                        z_center=zc,
                        length=length,
                        blockage_ratio=br,
                        k_loss_override=k_ovr,
                        subchannels=tuple(subs),
                        description=desc or "",
                    )
                )
            except ValueError as exc:
                issues.append(
                    _make_banana_or_invalid_issue(
                        list_spec, ipref, raw_item, str(exc), line_map
                    )
                )
    return tuple(out)


def _validate_pin_clearances(
    type_name: str,
    type_path: str,
    assy_t: BundleGeometryInput,
    p_assy: float,
    d_overrides: Sequence[tuple[tuple[int, int], float]],
    bow_offsets: Sequence[tuple[tuple[int, int], tuple[float, float]]],
    line_map: Mapping[str, int],
    issues: list[InputIssue],
) -> None:
    """Validate physical clearances upfront after swelling/bowing ('banana' diagnostics)."""
    if not d_overrides and not bow_offsets:
        return
    n_r = assy_t.n_rods
    pin_p = assy_t.pitch
    g_inter = p_assy - n_r * pin_p
    if g_inter < -1.0e-12:
        return
    w_edge = 0.5 * pin_p + 0.5 * max(0.0, g_inter)
    gt_set = set(assy_t.guide_tube_positions)
    r_rod = 0.5 * assy_t.rod_diameter
    r_gt = 0.5 * (assy_t.guide_tube_diameter if assy_t.guide_tube_diameter is not None else assy_t.rod_diameter)

    radii = [[r_gt if (ry, rx) in gt_set else r_rod for rx in range(n_r)] for ry in range(n_r)]
    px = [[w_edge + rx * pin_p for rx in range(n_r)] for ry in range(n_r)]
    py = [[w_edge + ry * pin_p for rx in range(n_r)] for ry in range(n_r)]

    for (ry, rx), d_val in d_overrides:
        if 0 <= ry < n_r and 0 <= rx < n_r:
            radii[ry][rx] = 0.5 * d_val
    for (ry, rx), (dx, dy) in bow_offsets:
        if 0 <= ry < n_r and 0 <= rx < n_r:
            px[ry][rx] += dx
            py[ry][rx] += dy

    min_clear = 1.0e-5
    for ry in range(n_r):
        for rx in range(n_r):
            cx, cy, rp = px[ry][rx], py[ry][rx], radii[ry][rx]
            if (
                cx - rp < min_clear
                or p_assy - (cx + rp) < min_clear
                or cy - rp < min_clear
                or p_assy - (cy + rp) < min_clear
            ):
                issues.append(
                    _make_banana_or_invalid_issue(
                        CORE_ASSEMBLY_TYPE_FIELDS["rod_bowing_offsets"],
                        f"{type_path}.rod_bowing_offsets",
                        f"({ry},{rx})",
                        f"Rod ({ry}, {rx}) of type '{type_name}' touches or crosses the assembly boundary "
                        f"after swelling/bowing (minimum clearance = 0.01 mm).",
                        line_map,
                    )
                )
                return
            for dry, drx in ((0, 1), (1, 0), (1, 1), (1, -1)):
                ny, nx = ry + dry, rx + drx
                if 0 <= ny < n_r and 0 <= nx < n_r:
                    dist = math.hypot(px[ny][nx] - cx, py[ny][nx] - cy)
                    clear = dist - (rp + radii[ny][nx])
                    if clear < min_clear:
                        issues.append(
                            _make_banana_or_invalid_issue(
                                CORE_ASSEMBLY_TYPE_FIELDS["rod_bowing_offsets"],
                                f"{type_path}.rod_bowing_offsets",
                                f"({ry},{rx})<->({ny},{nx})",
                                f"Physical collision between rods ({ry}, {rx}) and ({ny}, {nx}) in type '{type_name}': "
                                f"clearance = {clear * 1e3:.3f} mm (< 0.01 mm). Reduce bowing or diameter.",
                                line_map,
                            )
                        )
                        return


def _parse_core_assembly_types(
    raw_types: Any,
    base_assy_in: BundleGeometryInput,
    assy_pitch: float | None,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
    *,
    base_dir: Path | None,
) -> tuple[CoreAssemblyTypeInput, ...]:
    """Validate the optional `geometry.assembly_types` catalog for heterogeneous cores."""
    types_spec = CORE_GEOMETRY_FIELDS["assembly_types"]
    if is_banana_token(raw_types) or not isinstance(raw_types, Mapping):
        issues.append(
            _make_banana_or_invalid_issue(
                types_spec,
                "geometry.assembly_types",
                raw_types,
                "`geometry.assembly_types` must be a YAML mapping `<type_name>: { ... }`.",
                line_map,
            )
        )
        return ()

    base_assy_dict = _bundle_to_dict(base_assy_in, include_type=False)
    p_assy_eff = assy_pitch if assy_pitch is not None else base_assy_in.n_rods * base_assy_in.pitch
    parsed_types: list[CoreAssemblyTypeInput] = []

    for raw_name, raw_body in raw_types.items():
        tname = str(raw_name).strip()
        tpath = f"geometry.assembly_types.{tname}"
        if not tname or tname == ".":
            issues.append(
                _make_banana_or_invalid_issue(
                    types_spec,
                    tpath,
                    raw_name,
                    f"Invalid assembly type name: {raw_name!r}.",
                    line_map,
                )
            )
            continue
        if is_banana_token(raw_body) or not isinstance(raw_body, Mapping):
            issues.append(
                _make_banana_or_invalid_issue(
                    types_spec,
                    tpath,
                    raw_body,
                    f"`{tpath}` must be a YAML mapping containing parameters that differ from `geometry.assembly`.",
                    line_map,
                )
            )
            continue

        issues.extend(unknown_keys_issues(raw_body, CORE_ASSEMBLY_TYPE_FIELDS, tpath, line_map))

        desc = _validate_string(
            raw_body,
            "description",
            CORE_ASSEMBLY_TYPE_FIELDS["description"],
            f"{tpath}.description",
            line_map,
            issues,
            default="",
        )

        # Inherit geometry from `geometry.assembly` unless the type specifies its own `preset`
        assy_keys = {k: v for k, v in raw_body.items() if k in CORE_ASSEMBLY_FIELDS}
        if "preset" in assy_keys and assy_keys["preset"] is not None:
            merged_assy_dict: dict[str, Any] = dict(assy_keys)
            merged_assy_dict.setdefault("height", base_assy_in.height)
            merged_assy_dict.setdefault("n_z", base_assy_in.n_z)
            merged_assy_dict.setdefault("boundary_condition", base_assy_in.boundary_condition)
        else:
            merged_assy_dict = deep_merge_input_dicts(base_assy_dict, assy_keys)
            if "guide_tube_arrangement" in assy_keys and str(assy_keys["guide_tube_arrangement"]).strip().lower() != "custom":
                if "guide_tube_positions" not in assy_keys:
                    merged_assy_dict.pop("guide_tube_positions", None)

        assy_t = _parse_bundle_geometry(
            merged_assy_dict,
            tpath,
            line_map,
            issues,
            default_n_z=base_assy_in.n_z,
            base_dir=base_dir,
        )
        if assy_t is None:
            continue

        # Type-specific nozzles
        ln_k = _validate_float(raw_body, "lower_nozzle_k", CORE_ASSEMBLY_TYPE_FIELDS["lower_nozzle_k"], f"{tpath}.lower_nozzle_k", line_map, issues, default=None)
        ln_blk = _validate_float(raw_body, "lower_nozzle_blockage", CORE_ASSEMBLY_TYPE_FIELDS["lower_nozzle_blockage"], f"{tpath}.lower_nozzle_blockage", line_map, issues, default=None)
        ln_len = _validate_float(raw_body, "lower_nozzle_length", CORE_ASSEMBLY_TYPE_FIELDS["lower_nozzle_length"], f"{tpath}.lower_nozzle_length", line_map, issues, default=None)
        un_k = _validate_float(raw_body, "upper_nozzle_k", CORE_ASSEMBLY_TYPE_FIELDS["upper_nozzle_k"], f"{tpath}.upper_nozzle_k", line_map, issues, default=None)
        un_blk = _validate_float(raw_body, "upper_nozzle_blockage", CORE_ASSEMBLY_TYPE_FIELDS["upper_nozzle_blockage"], f"{tpath}.upper_nozzle_blockage", line_map, issues, default=None)
        un_len = _validate_float(raw_body, "upper_nozzle_length", CORE_ASSEMBLY_TYPE_FIELDS["upper_nozzle_length"], f"{tpath}.upper_nozzle_length", line_map, issues, default=None)

        ref_total_len = base_assy_in.total_axial_length
        cur_low_l = ln_len if ln_len is not None else assy_t.lower_nozzle_length
        cur_up_l = un_len if un_len is not None else assy_t.upper_nozzle_length
        cur_total_len = float(cur_low_l + assy_t.height + cur_up_l)
        if abs(cur_total_len - ref_total_len) > 1.0e-6:
            issues.append(
                _make_banana_or_invalid_issue(
                    CORE_ASSEMBLY_TYPE_FIELDS["height"],
                    f"{tpath}.height",
                    raw_body.get("height", assy_t.height),
                    f"Type '{tname}' has total axial length={cur_total_len:.6f} m "
                    f"(active height={assy_t.height:.4f} m), which differs from the reference total "
                    f"core length ({ref_total_len:.6f} m). All assemblies in a core must share exact total axial length.",
                    line_map,
                )
            )
        if assy_t.n_rods * assy_t.pitch > p_assy_eff + 1.0e-6:
            issues.append(
                _make_banana_or_invalid_issue(
                    CORE_ASSEMBLY_TYPE_FIELDS["pitch"],
                    f"{tpath}.pitch",
                    raw_body.get("pitch", assy_t.pitch),
                    f"Type '{tname}' has n_rods*pitch = {assy_t.n_rods * assy_t.pitch * 1e3:.3f} mm > "
                    f"assembly_pitch ({p_assy_eff * 1e3:.3f} mm).",
                    line_map,
                )
            )

        # Type-specific spacer grids (None -> inherit from core)
        sg_t: SpacerGridsInput | None = None
        if "spacer_grids" in raw_body and raw_body["spacer_grids"] is not None:
            sg_sub = _extract_section(
                raw_body,
                "spacer_grids",
                CORE_ASSEMBLY_TYPE_FIELDS["spacer_grids"],
                f"{tpath}.spacer_grids",
                line_map,
                issues,
            )
            if sg_sub is not None:
                sg_t = _parse_spacer_grids({"spacer_grids": sg_sub}, assy_t.height, line_map, issues, base_dir=base_dir)

        # Type-specific localized axial blockages
        blks_t: tuple[LocalAxialBlockageSpec, ...] = ()
        if "local_blockages" in raw_body and raw_body["local_blockages"] is not None:
            blks_t = _parse_local_blockages(
                raw_body["local_blockages"],
                f"{tpath}.local_blockages",
                assy_t.n_rods,
                assy_t.height,
                line_map,
                issues,
            )

        # Local rod swelling: "ry,rx": <length>
        d_ovrs: list[tuple[tuple[int, int], float]] = []
        if "rod_diameter_overrides" in raw_body and raw_body["rod_diameter_overrides"] is not None:
            raw_do = raw_body["rod_diameter_overrides"]
            do_spec = CORE_ASSEMBLY_TYPE_FIELDS["rod_diameter_overrides"]
            if is_banana_token(raw_do) or not isinstance(raw_do, Mapping):
                issues.append(
                    _make_banana_or_invalid_issue(
                        do_spec,
                        f"{tpath}.rod_diameter_overrides",
                        raw_do,
                        "Expected YAML mapping `'ry,rx': diameter` (e.g., `\"8,7\": 10.4 mm`).",
                        line_map,
                    )
                )
            else:
                for rk, rv in raw_do.items():
                    kpath = f"{tpath}.rod_diameter_overrides.{rk}"
                    coord = _parse_coord_tuple(rk, 2)
                    if coord is None:
                        issues.append(
                            _make_banana_or_invalid_issue(
                                do_spec, kpath, rk, f"Invalid rod coordinate {rk!r}: use `'ry,rx'`.", line_map
                            )
                        )
                        continue
                    ry, rx = int(coord[0]), int(coord[1])
                    if not (0 <= ry < assy_t.n_rods and 0 <= rx < assy_t.n_rods):
                        issues.append(
                            _make_banana_or_invalid_issue(
                                do_spec,
                                kpath,
                                rk,
                                f"Rod ({ry}, {rx}) is outside bounds [0, {assy_t.n_rods - 1}] for type '{tname}'.",
                                line_map,
                            )
                        )
                        continue
                    if is_banana_token(rv):
                        issues.append(_make_banana_or_invalid_issue(do_spec, kpath, rv, "", line_map))
                        continue
                    dv, derr = parse_quantity(rv, "length")
                    if derr or dv is None or dv <= 0.0:
                        issues.append(
                            _make_banana_or_invalid_issue(
                                do_spec, kpath, rv, derr or "Diameter must be > 0.", line_map
                            )
                        )
                        continue
                    d_ovrs.append(((ry, rx), float(dv)))

        # Local lateral rod bowing: "ry,rx": [dx, dy]
        bow_ovrs: list[tuple[tuple[int, int], tuple[float, float]]] = []
        if "rod_bowing_offsets" in raw_body and raw_body["rod_bowing_offsets"] is not None:
            raw_bo = raw_body["rod_bowing_offsets"]
            bo_spec = CORE_ASSEMBLY_TYPE_FIELDS["rod_bowing_offsets"]
            if is_banana_token(raw_bo) or not isinstance(raw_bo, Mapping):
                issues.append(
                    _make_banana_or_invalid_issue(
                        bo_spec,
                        f"{tpath}.rod_bowing_offsets",
                        raw_bo,
                        "Expected YAML mapping `'ry,rx': [dx, dy]` (e.g., `\"8,7\": [0.65 mm, 0.30 mm]`).",
                        line_map,
                    )
                )
            else:
                for rk, rv in raw_bo.items():
                    kpath = f"{tpath}.rod_bowing_offsets.{rk}"
                    coord = _parse_coord_tuple(rk, 2)
                    if coord is None:
                        issues.append(
                            _make_banana_or_invalid_issue(
                                bo_spec, kpath, rk, f"Invalid rod coordinate {rk!r}: use `'ry,rx'`.", line_map
                            )
                        )
                        continue
                    ry, rx = int(coord[0]), int(coord[1])
                    if not (0 <= ry < assy_t.n_rods and 0 <= rx < assy_t.n_rods):
                        issues.append(
                            _make_banana_or_invalid_issue(
                                bo_spec,
                                kpath,
                                rk,
                                f"Rod ({ry}, {rx}) is outside bounds [0, {assy_t.n_rods - 1}] for type '{tname}'.",
                                line_map,
                            )
                        )
                        continue
                    if (
                        is_banana_token(rv)
                        or not isinstance(rv, Sequence)
                        or isinstance(rv, (str, bytes))
                        or len(rv) != 2
                    ):
                        issues.append(
                            _make_banana_or_invalid_issue(
                                bo_spec,
                                kpath,
                                rv,
                                "Expected pair `[dx, dy]` of bowing displacements (e.g., `[0.65 mm, -0.30 mm]`).",
                                line_map,
                            )
                        )
                        continue
                    dx_v, dx_err = parse_quantity(rv[0], "length")
                    dy_v, dy_err = parse_quantity(rv[1], "length")
                    if dx_err or dy_err or dx_v is None or dy_v is None:
                        issues.append(
                            _make_banana_or_invalid_issue(
                                bo_spec,
                                kpath,
                                rv,
                                dx_err or dy_err or "Components `[dx, dy]` must be finite lengths.",
                                line_map,
                            )
                        )
                        continue
                    bow_ovrs.append(((ry, rx), (float(dx_v), float(dy_v))))

        # Type-specific 1D fuel rod (None -> inherit from global `fuel` section)
        fuel_t: FuelInput | None = None
        if "fuel" in raw_body and raw_body["fuel"] is not None:
            fuel_sub = _extract_section(
                raw_body,
                "fuel",
                CORE_ASSEMBLY_TYPE_FIELDS["fuel"],
                f"{tpath}.fuel",
                line_map,
                issues,
            )
            if fuel_sub is not None:
                fuel_t = _parse_fuel(
                    {"fuel": fuel_sub}, "core", None, assy_t.rod_diameter, line_map, issues
                )

        _validate_pin_clearances(
            tname, tpath, assy_t, p_assy_eff, d_ovrs, bow_ovrs, line_map, issues
        )

        parsed_types.append(
            CoreAssemblyTypeInput(
                name=tname,
                assembly=assy_t,
                description=desc or "",
                spacer_grids=sg_t,
                local_blockages=blks_t,
                lower_nozzle_k=ln_k,
                lower_nozzle_blockage=ln_blk,
                lower_nozzle_length=ln_len,
                upper_nozzle_k=un_k,
                upper_nozzle_blockage=un_blk,
                upper_nozzle_length=un_len,
                rod_diameter_overrides=tuple(sorted(d_ovrs, key=lambda x: x[0])),
                rod_bowing_offsets=tuple(sorted(bow_ovrs, key=lambda x: x[0])),
                fuel=fuel_t,
            )
        )

    return tuple(parsed_types)


def _parse_assembly_type_assignments(
    sec: Mapping[str, Any],
    core_mask: tuple[tuple[bool, ...], ...],
    valid_type_names: set[str],
    line_map: Mapping[str, int],
    issues: list[InputIssue],
) -> tuple[tuple[tuple[int, int], str], ...]:
    """Parse `assembly_type_map` (2D matrix / strings) and/or `assembly_type_overrides` (`'ay,ax': type`)."""
    assignments: dict[tuple[int, int], str] = {}
    n_ay = len(core_mask)
    n_ax = len(core_mask[0]) if n_ay > 0 else 0
    sorted_valid = sorted(valid_type_names)

    # 1. assembly_type_map (optional): list of space-separated strings or 2D matrix of names
    if "assembly_type_map" in sec and sec["assembly_type_map"] is not None:
        raw_map = sec["assembly_type_map"]
        map_spec = CORE_GEOMETRY_FIELDS["assembly_type_map"]
        if is_banana_token(raw_map) or not isinstance(raw_map, Sequence) or isinstance(raw_map, (str, bytes)):
            issues.append(
                _make_banana_or_invalid_issue(
                    map_spec,
                    "geometry.assembly_type_map",
                    raw_map,
                    f"Expected a list of {n_ay} rows with {n_ax} tokens each (names in {sorted_valid} or `.`).",
                    line_map,
                )
            )
        elif len(raw_map) != n_ay:
            issues.append(
                _make_banana_or_invalid_issue(
                    map_spec,
                    "geometry.assembly_type_map",
                    raw_map,
                    f"`assembly_type_map` must have {n_ay} rows (same shape as `core_mask`), got {len(raw_map)}.",
                    line_map,
                )
            )
        else:
            for ay, raw_row in enumerate(raw_map):
                rpath = f"geometry.assembly_type_map[{ay}]"
                if isinstance(raw_row, str):
                    tokens = raw_row.split()
                elif isinstance(raw_row, Sequence) and not isinstance(raw_row, bytes):
                    tokens = ["." if v is None else str(v).strip() for v in raw_row]
                else:
                    issues.append(
                        _make_banana_or_invalid_issue(
                            map_spec, rpath, raw_row, "Row of `assembly_type_map` must be a string or a list.", line_map
                        )
                    )
                    continue
                if len(tokens) != n_ax:
                    issues.append(
                        _make_banana_or_invalid_issue(
                            map_spec,
                            rpath,
                            raw_row,
                            f"Row {ay} of `assembly_type_map` must have {n_ax} columns, got {len(tokens)}.",
                            line_map,
                        )
                    )
                    continue
                for ax, tok in enumerate(tokens):
                    if not tok or tok == ".":
                        continue
                    if not core_mask[ay][ax]:
                        continue
                    if is_banana_token(tok) or tok not in valid_type_names:
                        sugg = suggest_closest(tok, sorted_valid)
                        issues.append(
                            _make_banana_or_invalid_issue(
                                map_spec,
                                rpath,
                                tok,
                                f"Unknown assembly type {tok!r} at ({ay}, {ax}). "
                                f"Available types: {', '.join(sorted_valid)}.",
                                line_map,
                                suggestion=sugg,
                            )
                        )
                        continue
                    if tok != "default":
                        assignments[(ay, ax)] = tok

    # 2. assembly_type_overrides (optional): mapping "'ay,ax': type_name"
    if "assembly_type_overrides" in sec and sec["assembly_type_overrides"] is not None:
        raw_ovr = sec["assembly_type_overrides"]
        ovr_spec = CORE_GEOMETRY_FIELDS["assembly_type_overrides"]
        if is_banana_token(raw_ovr) or not isinstance(raw_ovr, Mapping):
            issues.append(
                _make_banana_or_invalid_issue(
                    ovr_spec,
                    "geometry.assembly_type_overrides",
                    raw_ovr,
                    f"Expected YAML mapping `'ay,ax': <type>` with types in {sorted_valid}.",
                    line_map,
                )
            )
        else:
            for rk, rv in raw_ovr.items():
                kpath = f"geometry.assembly_type_overrides.{rk}"
                coord = _parse_coord_tuple(rk, 2)
                if coord is None:
                    issues.append(
                        _make_banana_or_invalid_issue(
                            ovr_spec, kpath, rk, f"Invalid coordinate {rk!r}: use `'ay,ax'`.", line_map
                        )
                    )
                    continue
                ay, ax = int(coord[0]), int(coord[1])
                _check_core_coord(ay, ax, core_mask, ovr_spec, kpath, line_map, issues)
                if is_banana_token(rv) or not isinstance(rv, str) or rv.strip() not in valid_type_names:
                    sugg = suggest_closest(str(rv), sorted_valid) if isinstance(rv, str) else None
                    issues.append(
                        _make_banana_or_invalid_issue(
                            ovr_spec,
                            kpath,
                            rv,
                            f"Unknown assembly type {rv!r} at ({ay}, {ax}). "
                            f"Available types: {', '.join(sorted_valid)}.",
                            line_map,
                            suggestion=sugg,
                        )
                    )
                    continue
                tname = rv.strip()
                if tname == "default":
                    assignments.pop((ay, ax), None)
                else:
                    assignments[(ay, ax)] = tname

    return tuple(sorted(assignments.items(), key=lambda it: it[0]))


def _parse_psbt_geometry(
    sec: Mapping[str, Any],
    line_map: Mapping[str, int],
    issues: list[InputIssue],
) -> PSBTGeometryInput | None:
    bench = _validate_enum(
        sec, "benchmark", PSBT_GEOMETRY_FIELDS["benchmark"], "geometry.benchmark", line_map, issues, required=True
    )
    run_id = _validate_string(
        sec,
        "run_id",
        PSBT_GEOMETRY_FIELDS["run_id"],
        "geometry.run_id",
        line_map,
        issues,
        default=None,
        allow_numeric_as_str=True,
    )
    def_nz = 36 if bench == "b5" else 32
    n_z = _validate_int(sec, "n_z", PSBT_GEOMETRY_FIELDS["n_z"], "geometry.n_z", line_map, issues, default=def_nz)
    height = _validate_float(sec, "height", PSBT_GEOMETRY_FIELDS["height"], "geometry.height", line_map, issues, default=None)
    k_mv = _validate_float(sec, "k_mv", PSBT_GEOMETRY_FIELDS["k_mv"], "geometry.k_mv", line_map, issues, default=1.0)
    k_nmv = _validate_float(sec, "k_nmv", PSBT_GEOMETRY_FIELDS["k_nmv"], "geometry.k_nmv", line_map, issues, default=0.7)
    k_simple = _validate_float(sec, "k_simple", PSBT_GEOMETRY_FIELDS["k_simple"], "geometry.k_simple", line_map, issues, default=0.4)

    if bench is None or n_z is None:
        return None

    # Validate run_id against built-in cases when provided
    if run_id is not None:
        s1_ids = [c.run_id for c in PSBT_S1_CASES]
        b5_ids = [PSBT_B5_RUN_5_1121.run_id]
        valid_ids = b5_ids if bench == "b5" else (s1_ids if bench == "s1" else [])
        if run_id not in valid_ids:
            opts_text = (
                f"Built-in cases for `{bench}`: {', '.join(valid_ids)}"
                if valid_ids
                else f"No built-in `run_id` for `{bench}` — omit `run_id` and provide `operating`."
            )
            issues.append(
                InputIssue(
                    path="geometry.run_id",
                    received=run_id,
                    reason=f"`run_id` {run_id!r} not found in the built-in catalog for `{bench}`.",
                    summary=PSBT_GEOMETRY_FIELDS["run_id"].summary,
                    expected_lines=(f"  • {opts_text}",),
                    example=f'run_id: "{valid_ids[0]}"' if valid_ids else "# omit run_id and define operating",
                    line=line_map.get("geometry.run_id"),
                    suggestion=suggest_closest(run_id, valid_ids) if valid_ids else None,
                )
            )
            return None

    return PSBTGeometryInput(
        benchmark=bench,
        run_id=run_id,
        n_z=n_z,
        height=height,
        k_mv=1.0 if k_mv is None else k_mv,
        k_nmv=0.7 if k_nmv is None else k_nmv,
        k_simple=0.4 if k_simple is None else k_simple,
    )


def _resolve_db_override_path(raw: str | None, base_dir: Path | None) -> str | None:
    if not raw:
        return None
    p = Path(raw)
    if not p.is_absolute() and base_dir is not None:
        return str((base_dir / p).resolve())
    return str(p)


def _parse_spacer_grids(
    root: Mapping[str, Any],
    height: float | None,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
    *,
    base_dir: Path | None = None,
) -> SpacerGridsInput:
    raw_sg_section = root.get("spacer_grids")
    if isinstance(raw_sg_section, Mapping) and "k_grid_mid" in raw_sg_section:
        issues.append(
            InputIssue(
                path="spacer_grids.k_grid_mid",
                received=raw_sg_section.get("k_grid_mid"),
                reason=(
                    "`k_grid_mid` (legacy mid-grid K) has been removed. "
                    "Set `n_grids: 1`, `spacing_mode: uniform`, `loss_model: direct`, and an explicit `k_loss`."
                ),
                summary=SPACER_GRIDS_FIELDS["k_loss"].summary,
                expected_lines=format_field_expectation(SPACER_GRIDS_FIELDS["k_loss"]),
                example="n_grids: 1\nloss_model: direct\nk_loss: 0.80",
                line=line_map.get("spacer_grids.k_grid_mid"),
            )
        )
        raw_sg_clean = {k: v for k, v in raw_sg_section.items() if k != "k_grid_mid"}
        root = {**root, "spacer_grids": raw_sg_clean}

    sec = _extract_section(root, "spacer_grids", TOP_LEVEL_SCHEMA["spacer_grids"], "spacer_grids", line_map, issues)
    if sec is None or not sec:
        return SpacerGridsInput()

    grids_db_sec = _validate_string(sec, "grids_db", SPACER_GRIDS_FIELDS["grids_db"], "spacer_grids.grids_db", line_map, issues, default=None)
    resolved_db_sec = _resolve_db_override_path(grids_db_sec, base_dir)
    try:
        gdb_sec = SpacerGridDatabase.load(resolved_db_sec)
    except (FileNotFoundError, ValueError, OSError):
        gdb_sec = SpacerGridDatabase.default()

    # Dynamic validation of `preset` against YAML preset folders (built-in + user + custom grids_db)
    preset = "none"
    if "preset" in sec and sec["preset"] is not None:
        raw_preset = sec["preset"]
        dyn_choices: dict[str, str] = {"none": "No preset (configure manually via `n_grids` or `items`)"}
        for rec in gdb_sec.list_bank_records():
            tag = "built-in YAML" if rec.source == "builtin" else (
                "user YAML" if rec.source == "user" else "custom DB"
            )
            dyn_choices[rec.name] = f"{rec.display_name or rec.name} [{tag}] — {rec.description}"
        dyn_preset_spec = FieldSpec(
            name="preset",
            kind="enum",
            summary=SPACER_GRIDS_FIELDS["preset"].summary,
            choices=dyn_choices,
            default="none",
            example=SPACER_GRIDS_FIELDS["preset"].example,
        )
        if is_banana_token(raw_preset) or not isinstance(raw_preset, str):
            issues.append(
                _make_banana_or_invalid_issue(
                    dyn_preset_spec,
                    "spacer_grids.preset",
                    raw_preset,
                    "Specify a YAML preset ID from the built-in or user presets folder, or `none`.",
                    line_map,
                )
            )
        else:
            p_key = raw_preset.strip().lower()
            if p_key == "legacy_mid":
                issues.append(
                    _make_banana_or_invalid_issue(
                        dyn_preset_spec,
                        "spacer_grids.preset",
                        raw_preset,
                        (
                            "`preset: legacy_mid` has been removed. "
                            "Use `n_grids: 1`, `spacing_mode: uniform`, `loss_model: direct`, and an explicit `k_loss`."
                        ),
                        line_map,
                    )
                )
            elif p_key not in dyn_choices:
                avail = ", ".join(sorted(dyn_choices.keys()))
                issues.append(
                    _make_banana_or_invalid_issue(
                        dyn_preset_spec,
                        "spacer_grids.preset",
                        raw_preset,
                        f"Spacer-grid preset '{raw_preset}' was not found in built-in or user YAML preset folders.",
                        line_map,
                        suggestion=f"Available presets: {avail}",
                    )
                )
            else:
                preset = p_key

    n_grids_explicit = "n_grids" in sec and sec["n_grids"] is not None
    n_grids_parsed = _validate_int(sec, "n_grids", SPACER_GRIDS_FIELDS["n_grids"], "spacer_grids.n_grids", line_map, issues, default=0)
    spacing_mode_explicit = "spacing_mode" in sec and sec["spacing_mode"] is not None
    spacing_mode = _validate_enum(sec, "spacing_mode", SPACER_GRIDS_FIELDS["spacing_mode"], "spacer_grids.spacing_mode", line_map, issues, default="uniform")
    bottom_end_dist = _validate_float(sec, "bottom_end_distance", SPACER_GRIDS_FIELDS["bottom_end_distance"], "spacer_grids.bottom_end_distance", line_map, issues, default=None)
    top_end_dist = _validate_float(sec, "top_end_distance", SPACER_GRIDS_FIELDS["top_end_distance"], "spacer_grids.top_end_distance", line_map, issues, default=None)
    definition_mode_explicit = "definition_mode" in sec and sec["definition_mode"] is not None
    definition_mode = _validate_enum(sec, "definition_mode", SPACER_GRIDS_FIELDS["definition_mode"], "spacer_grids.definition_mode", line_map, issues, default="uniform")
    sec_grid_type = _validate_enum(sec, "grid_type", SPACER_GRIDS_FIELDS["grid_type"], "spacer_grids.grid_type", line_map, issues, default=None)

    k_loss_explicit = "k_loss" in sec and sec["k_loss"] is not None
    k_loss = _validate_float(sec, "k_loss", SPACER_GRIDS_FIELDS["k_loss"], "spacer_grids.k_loss", line_map, issues, default=None)
    l_model_explicit = "loss_model" in sec and sec["loss_model"] is not None
    l_model = _validate_enum(sec, "loss_model", SPACER_GRIDS_FIELDS["loss_model"], "spacer_grids.loss_model", line_map, issues, default="direct")
    v_pat_explicit = "vane_pattern" in sec and sec["vane_pattern"] is not None
    v_pat = _validate_enum(sec, "vane_pattern", SPACER_GRIDS_FIELDS["vane_pattern"], "spacer_grids.vane_pattern", line_map, issues, default="checkerboard_swirl")
    d_sup = _validate_enum(sec, "decay_superposition", SPACER_GRIDS_FIELDS["decay_superposition"], "spacer_grids.decay_superposition", line_map, issues, default="max")

    # Optional section-level geometric & mixing overrides
    sec_template = _validate_string(sec, "template", SPACER_GRIDS_FIELDS["template"], "spacer_grids.template", line_map, issues, default=None)
    sec_strap_thickness = _validate_float(sec, "strap_thickness", SPACER_GRIDS_FIELDS["strap_thickness"], "spacer_grids.strap_thickness", line_map, issues, default=None)
    sec_strap_height = _validate_float(sec, "strap_height", SPACER_GRIDS_FIELDS["strap_height"], "spacer_grids.strap_height", line_map, issues, default=None)
    sec_strap_shape = _validate_enum(sec, "strap_shape", SPACER_GRIDS_FIELDS["strap_shape"], "spacer_grids.strap_shape", line_map, issues, default=None)
    sec_spring_shape = _validate_enum(sec, "spring_shape", SPACER_GRIDS_FIELDS["spring_shape"], "spacer_grids.spring_shape", line_map, issues, default=None)
    sec_dimple_shape = _validate_enum(sec, "dimple_shape", SPACER_GRIDS_FIELDS["dimple_shape"], "spacer_grids.dimple_shape", line_map, issues, default=None)
    sec_blockage_ratio = _validate_float(sec, "blockage_ratio", SPACER_GRIDS_FIELDS["blockage_ratio"], "spacer_grids.blockage_ratio", line_map, issues, default=None)
    sec_eps_strap = _validate_float(sec, "eps_strap", SPACER_GRIDS_FIELDS["eps_strap"], "spacer_grids.eps_strap", line_map, issues, default=None)
    sec_eps_spring = _validate_float(sec, "eps_spring", SPACER_GRIDS_FIELDS["eps_spring"], "spacer_grids.eps_spring", line_map, issues, default=None)
    sec_eps_dimple = _validate_float(sec, "eps_dimple", SPACER_GRIDS_FIELDS["eps_dimple"], "spacer_grids.eps_dimple", line_map, issues, default=None)
    sec_eps_weld_up = _validate_float(sec, "eps_weld_up", SPACER_GRIDS_FIELDS["eps_weld_up"], "spacer_grids.eps_weld_up", line_map, issues, default=None)
    sec_eps_weld_down = _validate_float(sec, "eps_weld_down", SPACER_GRIDS_FIELDS["eps_weld_down"], "spacer_grids.eps_weld_down", line_map, issues, default=None)
    sec_eps_vane = _validate_float(sec, "eps_vane", SPACER_GRIDS_FIELDS["eps_vane"], "spacer_grids.eps_vane", line_map, issues, default=None)
    sec_vane_angle_deg = _validate_float(sec, "vane_angle_deg", SPACER_GRIDS_FIELDS["vane_angle_deg"], "spacer_grids.vane_angle_deg", line_map, issues, default=None)
    sec_vane_blade_area = _validate_float(sec, "vane_blade_area", SPACER_GRIDS_FIELDS["vane_blade_area"], "spacer_grids.vane_blade_area", line_map, issues, default=None)
    sec_vanes_per_subch = _validate_float(sec, "vanes_per_subchannel", SPACER_GRIDS_FIELDS["vanes_per_subchannel"], "spacer_grids.vanes_per_subchannel", line_map, issues, default=None)
    sec_vane_drag_type = _validate_enum(sec, "vane_drag_type", SPACER_GRIDS_FIELDS["vane_drag_type"], "spacer_grids.vane_drag_type", line_map, issues, default=None)
    sec_chun_oh_form_mode = _validate_enum(sec, "chun_oh_form_mode", SPACER_GRIDS_FIELDS["chun_oh_form_mode"], "spacer_grids.chun_oh_form_mode", line_map, issues, default=None)
    sec_mixing_decay_model = _validate_enum(sec, "mixing_decay_model", SPACER_GRIDS_FIELDS["mixing_decay_model"], "spacer_grids.mixing_decay_model", line_map, issues, default=None)
    sec_delta_beta_mv = _validate_float(sec, "delta_beta_mv", SPACER_GRIDS_FIELDS["delta_beta_mv"], "spacer_grids.delta_beta_mv", line_map, issues, default=None)
    sec_decay_length_mix_dh = _validate_float(sec, "decay_length_mix_dh", SPACER_GRIDS_FIELDS["decay_length_mix_dh"], "spacer_grids.decay_length_mix_dh", line_map, issues, default=None)
    sec_decay_length_vane_dh = _validate_float(sec, "decay_length_vane_dh", SPACER_GRIDS_FIELDS["decay_length_vane_dh"], "spacer_grids.decay_length_vane_dh", line_map, issues, default=None)
    sec_vane_decay_near_w = _validate_float(sec, "vane_decay_near_weight", SPACER_GRIDS_FIELDS["vane_decay_near_weight"], "spacer_grids.vane_decay_near_weight", line_map, issues, default=None)
    sec_decay_length_vane_near = _validate_float(sec, "decay_length_vane_near_dh", SPACER_GRIDS_FIELDS["decay_length_vane_near_dh"], "spacer_grids.decay_length_vane_near_dh", line_map, issues, default=None)
    sec_tdc = _validate_float(sec, "tdc", SPACER_GRIDS_FIELDS["tdc"], "spacer_grids.tdc", line_map, issues, default=None)

    sec_loss_default = "direct" if l_model is None else l_model

    items_out: list[SpacerGridSpec] = []
    has_raw_items = False
    if "items" in sec and sec["items"] is not None:
        raw_items = sec["items"]
        items_spec = SPACER_GRIDS_FIELDS["items"]
        if is_banana_token(raw_items) or not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
            issues.append(
                _make_banana_or_invalid_issue(
                    items_spec,
                    "spacer_grids.items",
                    raw_items,
                    "spacer_grids.items must be a YAML list of spacer grid definitions.",
                    line_map,
                )
            )
        else:
            has_raw_items = len(raw_items) > 0
            for idx, raw_item in enumerate(raw_items):
                ipref = f"spacer_grids.items[{idx}]"
                if is_banana_token(raw_item) or not isinstance(raw_item, Mapping):
                    issues.append(
                        _make_banana_or_invalid_issue(
                            items_spec,
                            ipref,
                            raw_item,
                            f"Item #{idx} of `spacer_grids.items` must be a YAML mapping of grid fields.",
                            line_map,
                        )
                    )
                    continue
                issues.extend(unknown_keys_issues(raw_item, SPACER_GRID_ITEM_FIELDS, ipref, line_map))

                item_tpl = _validate_string(raw_item, "template", SPACER_GRID_ITEM_FIELDS["template"], f"{ipref}.template", line_map, issues, default=None)
                item_db = _validate_string(raw_item, "grids_db", SPACER_GRID_ITEM_FIELDS["grids_db"], f"{ipref}.grids_db", line_map, issues, default=grids_db_sec)
                tpl_defaults: dict[str, Any] = {}
                if item_tpl is not None:
                    try:
                        gdb = SpacerGridDatabase.load(_resolve_db_override_path(item_db, base_dir))
                        tpl_defaults = dict(gdb.get_template(item_tpl).fields)
                    except (KeyError, FileNotFoundError, ValueError) as exc:
                        issues.append(
                            _make_banana_or_invalid_issue(
                                SPACER_GRID_ITEM_FIELDS["template"],
                                f"{ipref}.template",
                                item_tpl,
                                str(exc),
                                line_map,
                            )
                        )
                merged_item: dict[str, Any] = {**tpl_defaults, **dict(raw_item)}

                zc = _validate_float(raw_item, "z_center", SPACER_GRID_ITEM_FIELDS["z_center"], f"{ipref}.z_center", line_map, issues)
                zb = _validate_float(raw_item, "z_bottom", SPACER_GRID_ITEM_FIELDS["z_bottom"], f"{ipref}.z_bottom", line_map, issues)
                gtype = _validate_enum(merged_item, "grid_type", SPACER_GRID_ITEM_FIELDS["grid_type"], f"{ipref}.grid_type", line_map, issues, default="mv")
                is_no_vane_type = gtype in ("nmv", "simple", "support")
                is_ifm_type = gtype == "ifm"

                sh_default = 0.025 if is_ifm_type else 0.040
                sh = _validate_float(merged_item, "strap_height", SPACER_GRID_ITEM_FIELDS["strap_height"], f"{ipref}.strap_height", line_map, issues, default=sh_default)

                if zc is None and zb is None:
                    issues.append(
                        _make_missing_issue(
                            SPACER_GRID_ITEM_FIELDS["z_center"],
                            f"{ipref}.z_center",
                            reason=f"Grid #{idx} must specify `z_center` OR `z_bottom`.",
                        )
                    )
                    continue
                if zc is not None and zb is not None:
                    issues.append(
                        _make_banana_or_invalid_issue(
                            SPACER_GRID_ITEM_FIELDS["z_center"],
                            f"{ipref}.z_center",
                            raw_item.get("z_center"),
                            "Specify only `z_center` OR `z_bottom` on the same grid, not both.",
                            line_map,
                        )
                    )
                    continue

                sh_eff = sh_default if sh is None else sh
                z_center_eff = zc if zc is not None else (float(zb) + 0.5 * sh_eff)  # type: ignore[arg-type]
                if height is not None and (z_center_eff < 0.0 or z_center_eff > height):
                    issues.append(
                        _make_banana_or_invalid_issue(
                            SPACER_GRID_ITEM_FIELDS["z_center"],
                            f"{ipref}.z_center",
                            z_center_eff,
                            f"Grid axial position ({z_center_eff:.4f} m) is outside active height [0, {height:.4f}] m.",
                            line_map,
                        )
                    )

                glm = _validate_enum(merged_item, "loss_model", SPACER_GRID_ITEM_FIELDS["loss_model"], f"{ipref}.loss_model", line_map, issues, default=sec_loss_default)
                if glm == "direct":
                    if "k_loss" not in merged_item or merged_item.get("k_loss") is None:
                        if k_loss_explicit and k_loss is not None:
                            gk: float | None = float(k_loss)
                        else:
                            issues.append(
                                _make_missing_issue(
                                    SPACER_GRID_ITEM_FIELDS["k_loss"],
                                    f"{ipref}.k_loss",
                                    reason=(
                                        f"Grid #{idx} uses `loss_model: direct`, which requires an explicit "
                                        "`k_loss` value (or a template providing `k_loss`)."
                                    ),
                                )
                            )
                            gk = None
                    else:
                        gk = _validate_float(merged_item, "k_loss", SPACER_GRID_ITEM_FIELDS["k_loss"], f"{ipref}.k_loss", line_map, issues, default=None)
                else:
                    gk = _validate_float(merged_item, "k_loss", SPACER_GRID_ITEM_FIELDS["k_loss"], f"{ipref}.k_loss", line_map, issues, default=0.0)

                gblk = _validate_float(merged_item, "blockage_ratio", SPACER_GRID_ITEM_FIELDS["blockage_ratio"], f"{ipref}.blockage_ratio", line_map, issues, default=0.16 if is_ifm_type else (0.20 if is_no_vane_type else 0.22))
                es = _validate_float(merged_item, "eps_strap", SPACER_GRID_ITEM_FIELDS["eps_strap"], f"{ipref}.eps_strap", line_map, issues, default=0.09 if is_ifm_type else 0.14)
                esp = _validate_float(merged_item, "eps_spring", SPACER_GRID_ITEM_FIELDS["eps_spring"], f"{ipref}.eps_spring", line_map, issues, default=0.0 if is_ifm_type else 0.05)
                ev = _validate_float(merged_item, "eps_vane", SPACER_GRID_ITEM_FIELDS["eps_vane"], f"{ipref}.eps_vane", line_map, issues, default=0.0 if is_no_vane_type else 0.06)
                cds = _validate_float(merged_item, "cd_strap", SPACER_GRID_ITEM_FIELDS["cd_strap"], f"{ipref}.cd_strap", line_map, issues, default=2.75)
                cdsp = _validate_float(merged_item, "cd_spring", SPACER_GRID_ITEM_FIELDS["cd_spring"], f"{ipref}.cd_spring", line_map, issues, default=1.40)
                cdv = _validate_float(merged_item, "cd_vane", SPACER_GRID_ITEM_FIELDS["cd_vane"], f"{ipref}.cd_vane", line_map, issues, default=1.00)
                fs = _validate_float(merged_item, "f_strap", SPACER_GRID_ITEM_FIELDS["f_strap"], f"{ipref}.f_strap", line_map, issues, default=0.02)
                sthick = _validate_float(merged_item, "strap_thickness", SPACER_GRID_ITEM_FIELDS["strap_thickness"], f"{ipref}.strap_thickness", line_map, issues, default=None)
                sshape = _validate_enum(merged_item, "strap_shape", SPACER_GRID_ITEM_FIELDS["strap_shape"], f"{ipref}.strap_shape", line_map, issues, default="straight")
                spshape = _validate_enum(merged_item, "spring_shape", SPACER_GRID_ITEM_FIELDS["spring_shape"], f"{ipref}.spring_shape", line_map, issues, default="horizontal")
                dshape = _validate_enum(merged_item, "dimple_shape", SPACER_GRID_ITEM_FIELDS["dimple_shape"], f"{ipref}.dimple_shape", line_map, issues, default="horizontal")
                edimp = _validate_float(merged_item, "eps_dimple", SPACER_GRID_ITEM_FIELDS["eps_dimple"], f"{ipref}.eps_dimple", line_map, issues, default=0.0)
                ewup = _validate_float(merged_item, "eps_weld_up", SPACER_GRID_ITEM_FIELDS["eps_weld_up"], f"{ipref}.eps_weld_up", line_map, issues, default=0.0)
                ewdn = _validate_float(merged_item, "eps_weld_down", SPACER_GRID_ITEM_FIELDS["eps_weld_down"], f"{ipref}.eps_weld_down", line_map, issues, default=0.0)
                war = _validate_float(merged_item, "wetted_area_ratio", SPACER_GRID_ITEM_FIELDS["wetted_area_ratio"], f"{ipref}.wetted_area_ratio", line_map, issues, default=None)
                vba = _validate_float(merged_item, "vane_blade_area", SPACER_GRID_ITEM_FIELDS["vane_blade_area"], f"{ipref}.vane_blade_area", line_map, issues, default=None)
                vps = _validate_float(merged_item, "vanes_per_subchannel", SPACER_GRID_ITEM_FIELDS["vanes_per_subchannel"], f"{ipref}.vanes_per_subchannel", line_map, issues, default=0.0)
                vdt = _validate_enum(merged_item, "vane_drag_type", SPACER_GRID_ITEM_FIELDS["vane_drag_type"], f"{ipref}.vane_drag_type", line_map, issues, default="none" if is_no_vane_type else "as_chun_oh_1998")
                cdvo = _validate_float(merged_item, "cd_vane_override", SPACER_GRID_ITEM_FIELDS["cd_vane_override"], f"{ipref}.cd_vane_override", line_map, issues, default=None)
                co_fm = _validate_enum(merged_item, "chun_oh_form_mode", SPACER_GRID_ITEM_FIELDS["chun_oh_form_mode"], f"{ipref}.chun_oh_form_mode", line_map, issues, default="component_sum")
                gvp = _validate_enum(merged_item, "vane_pattern", SPACER_GRID_ITEM_FIELDS["vane_pattern"], f"{ipref}.vane_pattern", line_map, issues, default="none")
                vang = _validate_float(merged_item, "vane_angle_deg", SPACER_GRID_ITEM_FIELDS["vane_angle_deg"], f"{ipref}.vane_angle_deg", line_map, issues, default=0.0)
                dbmv = _validate_float(merged_item, "delta_beta_mv", SPACER_GRID_ITEM_FIELDS["delta_beta_mv"], f"{ipref}.delta_beta_mv", line_map, issues, default=0.0)
                mdm = _validate_enum(merged_item, "mixing_decay_model", SPACER_GRID_ITEM_FIELDS["mixing_decay_model"], f"{ipref}.mixing_decay_model", line_map, issues, default="exponential")
                dlmix = _validate_float(merged_item, "decay_length_mix_dh", SPACER_GRID_ITEM_FIELDS["decay_length_mix_dh"], f"{ipref}.decay_length_mix_dh", line_map, issues, default=12.0)
                vf = _validate_float(merged_item, "vane_force_strength", SPACER_GRID_ITEM_FIELDS["vane_force_strength"], f"{ipref}.vane_force_strength", line_map, issues, default=0.0)
                dlv = _validate_float(merged_item, "decay_length_vane_dh", SPACER_GRID_ITEM_FIELDS["decay_length_vane_dh"], f"{ipref}.decay_length_vane_dh", line_map, issues, default=8.0)
                vnw = _validate_float(merged_item, "vane_decay_near_weight", SPACER_GRID_ITEM_FIELDS["vane_decay_near_weight"], f"{ipref}.vane_decay_near_weight", line_map, issues, default=0.0)
                dlvn = _validate_float(merged_item, "decay_length_vane_near_dh", SPACER_GRID_ITEM_FIELDS["decay_length_vane_near_dh"], f"{ipref}.decay_length_vane_near_dh", line_map, issues, default=2.0)
                tdc = _validate_float(merged_item, "tdc", SPACER_GRID_ITEM_FIELDS["tdc"], f"{ipref}.tdc", line_map, issues, default=0.0)
                fchf = _validate_float(merged_item, "f_chf_override", SPACER_GRID_ITEM_FIELDS["f_chf_override"], f"{ipref}.f_chf_override", line_map, issues, default=0.0)

                if is_no_vane_type:
                    ev = 0.0
                    vang = 0.0
                    vdt = "none"
                    gvp = "none"
                    vf = 0.0
                    vps = 0.0

                ctf: tuple[tuple[str, float], ...] = ()
                if "channel_type_factors" in raw_item and raw_item["channel_type_factors"] is not None:
                    raw_ctf = raw_item["channel_type_factors"]
                    if not isinstance(raw_ctf, Mapping):
                        issues.append(
                            _make_banana_or_invalid_issue(
                                SPACER_GRID_ITEM_FIELDS["channel_type_factors"],
                                f"{ipref}.channel_type_factors",
                                raw_ctf,
                                "Expected mapping `{interior: ..., edge: ..., corner: ...}`.",
                                line_map,
                            )
                        )
                    else:
                        ctf_list: list[tuple[str, float]] = []
                        for ck, cv in raw_ctf.items():
                            cval, cerr = parse_quantity(cv, None)
                            if cerr or cval is None or cval < 0.0:
                                issues.append(
                                    _make_banana_or_invalid_issue(
                                        SPACER_GRID_ITEM_FIELDS["channel_type_factors"],
                                        f"{ipref}.channel_type_factors.{ck}",
                                        cv,
                                        cerr or "Factor must be >= 0.",
                                        line_map,
                                    )
                                )
                            else:
                                ctf_list.append((str(ck).strip().lower(), float(cval)))
                        ctf = tuple(sorted(ctf_list))

                pcv: tuple[float, ...] | None = None
                if "per_channel_values" in raw_item and raw_item["per_channel_values"] is not None:
                    raw_pcv = raw_item["per_channel_values"]
                    if not isinstance(raw_pcv, Sequence) or isinstance(raw_pcv, (str, bytes)):
                        issues.append(
                            _make_banana_or_invalid_issue(
                                SPACER_GRID_ITEM_FIELDS["per_channel_values"],
                                f"{ipref}.per_channel_values",
                                raw_pcv,
                                "Expected a list of numeric values per subchannel.",
                                line_map,
                            )
                        )
                    else:
                        pcv_vals: list[float] = []
                        for val_i in raw_pcv:
                            fv, ferr = parse_quantity(val_i, None)
                            if ferr or fv is None or fv < 0.0:
                                issues.append(
                                    _make_banana_or_invalid_issue(
                                        SPACER_GRID_ITEM_FIELDS["per_channel_values"],
                                        f"{ipref}.per_channel_values",
                                        val_i,
                                        ferr or "Values must be >= 0.",
                                        line_map,
                                    )
                                )
                                pcv_vals = []
                                break
                            pcv_vals.append(float(fv))
                        if pcv_vals:
                            pcv = tuple(pcv_vals)

                vpc: tuple[float, ...] | None = None
                if "vane_pattern_custom" in raw_item and raw_item["vane_pattern_custom"] is not None:
                    raw_vpc = raw_item["vane_pattern_custom"]
                    if not isinstance(raw_vpc, Sequence) or isinstance(raw_vpc, (str, bytes)):
                        issues.append(
                            _make_banana_or_invalid_issue(
                                SPACER_GRID_ITEM_FIELDS["vane_pattern_custom"],
                                f"{ipref}.vane_pattern_custom",
                                raw_vpc,
                                "Expected a list of numbers per gap.",
                                line_map,
                            )
                        )
                    else:
                        vpc_vals: list[float] = []
                        for val_i in raw_vpc:
                            fv, ferr = parse_quantity(val_i, None)
                            if ferr or fv is None:
                                issues.append(
                                    _make_banana_or_invalid_issue(
                                        SPACER_GRID_ITEM_FIELDS["vane_pattern_custom"],
                                        f"{ipref}.vane_pattern_custom",
                                        val_i,
                                        ferr or "Expected a finite number.",
                                        line_map,
                                    )
                                )
                                vpc_vals = []
                                break
                            vpc_vals.append(float(fv))
                        if vpc_vals:
                            vpc = tuple(vpc_vals)

                if gvp == "custom" and vpc is None:
                    issues.append(
                        _make_missing_issue(
                            SPACER_GRID_ITEM_FIELDS["vane_pattern_custom"],
                            f"{ipref}.vane_pattern_custom",
                            reason="`vane_pattern: custom` requires `vane_pattern_custom` to be provided.",
                        )
                    )
                    continue

                if all(
                    x is not None
                    for x in (
                        gtype, glm, gk, gblk, es, esp, ev, cds, cdsp, cdv, fs,
                        sshape, spshape, dshape, edimp, ewup, ewdn, vps, vdt, co_fm,
                        gvp, vang, dbmv, mdm, dlmix, vf, dlv, vnw, dlvn, tdc, fchf,
                    )
                ):
                    try:
                        items_out.append(
                            SpacerGridSpec(
                                z_center=float(z_center_eff),
                                strap_height=float(sh_eff),
                                grid_type=str(gtype),
                                loss_model=str(glm),
                                k_loss=float(gk),  # type: ignore[arg-type]
                                blockage_ratio=float(gblk),  # type: ignore[arg-type]
                                eps_strap=float(es),  # type: ignore[arg-type]
                                eps_spring=float(esp),  # type: ignore[arg-type]
                                eps_vane=float(ev),  # type: ignore[arg-type]
                                cd_strap=float(cds),  # type: ignore[arg-type]
                                cd_spring=float(cdsp),  # type: ignore[arg-type]
                                cd_vane=float(cdv),  # type: ignore[arg-type]
                                f_strap=float(fs),  # type: ignore[arg-type]
                                strap_thickness=sthick,
                                strap_shape=str(sshape),
                                spring_shape=str(spshape),
                                dimple_shape=str(dshape),
                                eps_dimple=float(edimp),  # type: ignore[arg-type]
                                eps_weld_up=float(ewup),  # type: ignore[arg-type]
                                eps_weld_down=float(ewdn),  # type: ignore[arg-type]
                                wetted_area_ratio=war,
                                vane_blade_area=vba,
                                vanes_per_subchannel=float(vps),  # type: ignore[arg-type]
                                vane_drag_type=str(vdt),
                                cd_vane_override=cdvo,
                                chun_oh_form_mode=str(co_fm),
                                channel_type_factors=ctf,
                                per_channel_values=pcv,
                                vane_pattern=str(gvp),
                                vane_pattern_custom=vpc,
                                vane_angle_deg=float(vang),  # type: ignore[arg-type]
                                delta_beta_mv=float(dbmv),  # type: ignore[arg-type]
                                mixing_decay_model=str(mdm),
                                decay_length_mix_dh=float(dlmix),  # type: ignore[arg-type]
                                vane_force_strength=float(vf),  # type: ignore[arg-type]
                                decay_length_vane_dh=float(dlv),  # type: ignore[arg-type]
                                vane_decay_near_weight=float(vnw),  # type: ignore[arg-type]
                                decay_length_vane_near_dh=float(dlvn),  # type: ignore[arg-type]
                                tdc=float(tdc),  # type: ignore[arg-type]
                                f_chf_override=float(fchf),  # type: ignore[arg-type]
                                template=item_tpl,
                                grids_db_path=item_db,
                            )
                        )
                    except ValueError as exc:
                        issues.append(
                            _make_banana_or_invalid_issue(items_spec, ipref, raw_item, str(exc), line_map)
                        )

            # Check axial overlap between explicit grids
            if len(items_out) >= 2:
                ordered = sorted(
                    enumerate(items_out),
                    key=lambda pair: pair[1].z_center - 0.5 * pair[1].strap_height,
                )
                for k in range(1, len(ordered)):
                    prev_i, prev_g = ordered[k - 1]
                    cur_i, cur_g = ordered[k]
                    prev_top = prev_g.z_center + 0.5 * prev_g.strap_height
                    cur_bot = cur_g.z_center - 0.5 * cur_g.strap_height
                    if cur_bot < prev_top - 1e-9:
                        issues.append(
                            _make_banana_or_invalid_issue(
                                SPACER_GRID_ITEM_FIELDS["z_center"],
                                f"spacer_grids.items[{cur_i}].z_center",
                                cur_g.z_center,
                                f"Axial overlap between grid #{prev_i} (top {prev_top:.4f} m) and grid #{cur_i} (bottom {cur_bot:.4f} m).",
                                line_map,
                            )
                        )

    # Resolve effective n_grids, spacing_mode, definition_mode, and section-level validation
    n_grids_eff = 0 if n_grids_parsed is None else int(n_grids_parsed)
    if has_raw_items:
        if n_grids_explicit and n_grids_eff != len(sec["items"]):
            issues.append(
                _make_banana_or_invalid_issue(
                    SPACER_GRIDS_FIELDS["n_grids"],
                    "spacer_grids.n_grids",
                    n_grids_eff,
                    f"`n_grids` ({n_grids_eff}) must match the number of entries in `spacer_grids.items` ({len(sec['items'])}).",
                    line_map,
                )
            )
        else:
            n_grids_eff = len(items_out)
    elif preset != "none" and not n_grids_explicit:
        if preset in gdb_sec.list_banks():
            n_grids_eff = gdb_sec.get_bank(preset).n_grids

    # Section-level mandatory k_loss validation when defining grids manually with loss_model == direct
    if not has_raw_items and preset == "none" and n_grids_eff > 0:
        tpl_has_k = False
        if sec_template is not None:
            try:
                tpl_has_k = "k_loss" in gdb_sec.get_template(sec_template).fields
            except KeyError:
                issues.append(
                    _make_banana_or_invalid_issue(
                        SPACER_GRIDS_FIELDS["template"],
                        "spacer_grids.template",
                        sec_template,
                        f"Grid template '{sec_template}' not found in spacer-grid database.",
                        line_map,
                    )
                )
        if sec_loss_default == "direct" and not k_loss_explicit and not tpl_has_k:
            issues.append(
                _make_missing_issue(
                    SPACER_GRIDS_FIELDS["k_loss"],
                    "spacer_grids.k_loss",
                    reason=(
                        "`k_loss` is required when `loss_model: direct` and `n_grids > 0` "
                        "(unless inherited from a YAML preset or template)."
                    ),
                )
            )

    # Validate end distances for uniform spacing when height is known
    spacing_mode_eff = "uniform" if spacing_mode is None else spacing_mode
    if (
        not has_raw_items
        and height is not None
        and n_grids_eff > 0
        and spacing_mode_eff == "uniform"
        and (bottom_end_dist is not None or top_end_dist is not None)
    ):
        try:
            compute_uniform_grid_positions(
                height,
                n_grids_eff,
                bottom_end_distance=bottom_end_dist,
                top_end_distance=top_end_dist,
            )
        except ValueError as exc:
            issues.append(
                _make_banana_or_invalid_issue(
                    SPACER_GRIDS_FIELDS["bottom_end_distance"],
                    "spacer_grids.bottom_end_distance",
                    bottom_end_dist if bottom_end_dist is not None else top_end_dist,
                    str(exc),
                    line_map,
                )
            )

    def_mode_eff = (
        ("individual" if has_raw_items else "uniform")
        if not definition_mode_explicit
        else ("uniform" if definition_mode is None else definition_mode)
    )
    sp_mode_eff = (
        ("individual" if has_raw_items else "uniform")
        if not spacing_mode_explicit
        else spacing_mode_eff
    )

    return SpacerGridsInput(
        preset=preset,
        n_grids=n_grids_eff,
        n_grids_explicit=n_grids_explicit,
        spacing_mode=sp_mode_eff,
        bottom_end_distance=bottom_end_dist,
        top_end_distance=top_end_dist,
        definition_mode=def_mode_eff,
        grid_type=sec_grid_type,
        k_loss=k_loss,
        loss_model=sec_loss_default,
        loss_model_explicit=l_model_explicit,
        vane_pattern="checkerboard_swirl" if v_pat is None else v_pat,
        vane_pattern_explicit=v_pat_explicit,
        decay_superposition="max" if d_sup is None else d_sup,
        grids_db=grids_db_sec,
        template=sec_template,
        strap_thickness=sec_strap_thickness,
        strap_height=sec_strap_height,
        strap_shape=sec_strap_shape,
        spring_shape=sec_spring_shape,
        dimple_shape=sec_dimple_shape,
        blockage_ratio=sec_blockage_ratio,
        eps_strap=sec_eps_strap,
        eps_spring=sec_eps_spring,
        eps_dimple=sec_eps_dimple,
        eps_weld_up=sec_eps_weld_up,
        eps_weld_down=sec_eps_weld_down,
        eps_vane=sec_eps_vane,
        vane_angle_deg=sec_vane_angle_deg,
        vane_blade_area=sec_vane_blade_area,
        vanes_per_subchannel=sec_vanes_per_subch,
        vane_drag_type=sec_vane_drag_type,
        chun_oh_form_mode=sec_chun_oh_form_mode,
        mixing_decay_model=sec_mixing_decay_model,
        delta_beta_mv=sec_delta_beta_mv,
        decay_length_mix_dh=sec_decay_length_mix_dh,
        decay_length_vane_dh=sec_decay_length_vane_dh,
        vane_decay_near_weight=sec_vane_decay_near_w,
        decay_length_vane_near_dh=sec_decay_length_vane_near,
        tdc=sec_tdc,
        items=tuple(items_out),
    )


def _lookup_psbt_case_defaults(psbt: PSBTGeometryInput | None) -> dict[str, float]:
    if psbt is None or psbt.run_id is None:
        return {}
    if psbt.benchmark == "b5" and psbt.run_id == PSBT_B5_RUN_5_1121.run_id:
        c = PSBT_B5_RUN_5_1121
        return {
            "pressure_out": c.pressure_pa,
            "mass_flux": c.mass_flux,
            "t_inlet": c.t_inlet_k,
            "total_power": c.power_w,
        }
    if psbt.benchmark == "s1":
        for sc in PSBT_S1_CASES:
            if sc.run_id == psbt.run_id:
                return {
                    "pressure_out": sc.pressure_pa,
                    "mass_flux": sc.mass_flux,
                    "t_inlet": sc.t_inlet_k,
                    "total_power": sc.power_w,
                }
    return {}


def _parse_operating(
    root: Mapping[str, Any],
    mode: str,
    bundle: BundleGeometryInput | None,
    core: CoreGeometryInput | None,
    psbt: PSBTGeometryInput | None,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
) -> OperatingInput | None:
    if mode == "core":
        allowed = OPERATING_CORE_FIELDS
    elif mode == "psbt":
        allowed = OPERATING_PSBT_FIELDS
    else:
        allowed = OPERATING_BUNDLE_FIELDS

    psbt_defs = _lookup_psbt_case_defaults(psbt) if mode == "psbt" else {}
    req_section = not bool(psbt_defs)

    sec = _extract_section(
        root,
        "operating",
        TOP_LEVEL_SCHEMA["operating"],
        "operating",
        line_map,
        issues,
        required=req_section,
        allowed_override=allowed,
    )
    if sec is None:
        if psbt_defs:
            return OperatingInput(
                pressure_out=psbt_defs["pressure_out"],
                t_inlet=psbt_defs["t_inlet"],
                mass_flux=psbt_defs["mass_flux"],
                total_power=psbt_defs["total_power"],
                axial_profile="uniform",
            )
        return None

    p_out = _validate_float(
        sec, "pressure_out", allowed["pressure_out"], "operating.pressure_out", line_map, issues,
        default=psbt_defs.get("pressure_out"), required=("pressure_out" not in psbt_defs),
    )
    t_in = _validate_float(
        sec, "t_inlet", allowed["t_inlet"], "operating.t_inlet", line_map, issues,
        default=psbt_defs.get("t_inlet"), required=("t_inlet" not in psbt_defs),
    )

    if mode == "psbt":
        g_flux = _validate_float(
            sec, "mass_flux", allowed["mass_flux"], "operating.mass_flux", line_map, issues,
            default=psbt_defs.get("mass_flux"), required=("mass_flux" not in psbt_defs),
        )
        t_pow = _validate_float(
            sec, "total_power", allowed["total_power"], "operating.total_power", line_map, issues,
            default=psbt_defs.get("total_power"), required=("total_power" not in psbt_defs),
        )
        if p_out is None or t_in is None or g_flux is None or t_pow is None:
            return None
        return OperatingInput(
            pressure_out=p_out,
            t_inlet=t_in,
            mass_flux=g_flux,
            total_power=t_pow,
            axial_profile="uniform",
        )

    if mode == "bundle":
        has_g = "mass_flux" in sec and sec["mass_flux"] is not None
        has_m = "total_mass_flow" in sec and sec["total_mass_flow"] is not None
        g_flux = _validate_float(sec, "mass_flux", allowed["mass_flux"], "operating.mass_flux", line_map, issues) if has_g else None
        m_tot = _validate_float(sec, "total_mass_flow", allowed["total_mass_flow"], "operating.total_mass_flow", line_map, issues) if has_m else None
        if not has_g and not has_m:
            issues.append(
                _make_missing_issue(
                    allowed["mass_flux"],
                    "operating.mass_flux",
                    reason="Specify `operating.mass_flux` OR `operating.total_mass_flow` to define the inlet flow rate.",
                )
            )
        elif has_g and has_m:
            issues.append(
                _make_banana_or_invalid_issue(
                    allowed["total_mass_flow"],
                    "operating.total_mass_flow",
                    sec["total_mass_flow"],
                    "Specify only `mass_flux` OR `total_mass_flow` (both were provided and may conflict).",
                    line_map,
                )
            )

        has_q = "q_rod_avg" in sec and sec["q_rod_avg"] is not None
        has_p = "total_power" in sec and sec["total_power"] is not None
        q_rod = _validate_float(sec, "q_rod_avg", allowed["q_rod_avg"], "operating.q_rod_avg", line_map, issues) if has_q else None
        p_tot = _validate_float(sec, "total_power", allowed["total_power"], "operating.total_power", line_map, issues) if has_p else None
        if not has_q and not has_p:
            issues.append(
                _make_missing_issue(
                    allowed["q_rod_avg"],
                    "operating.q_rod_avg",
                    reason="Specify `operating.q_rod_avg` OR `operating.total_power` to define the thermal power.",
                )
            )
        elif has_q and has_p:
            issues.append(
                _make_banana_or_invalid_issue(
                    allowed["total_power"],
                    "operating.total_power",
                    sec["total_power"],
                    "Specify only `q_rod_avg` OR `total_power` (both were provided and may conflict).",
                    line_map,
                )
            )

        ax_p = _validate_enum(sec, "axial_profile", allowed["axial_profile"], "operating.axial_profile", line_map, issues, default="sine")
        ax_shift = _validate_float(sec, "axial_sine_shift", allowed["axial_sine_shift"], "operating.axial_sine_shift", line_map, issues, default=0.0)
        ax_coord = _validate_enum(sec, "axial_poly_coord", allowed["axial_poly_coord"], "operating.axial_poly_coord", line_map, issues, default="normalized")
        ax_poly: tuple[float, ...] = ()
        if "axial_poly_coeffs" in sec and sec["axial_poly_coeffs"] is not None:
            raw_poly = sec["axial_poly_coeffs"]
            if (
                not isinstance(raw_poly, Sequence)
                or isinstance(raw_poly, (str, bytes))
                or not (1 <= len(raw_poly) <= 5)
            ):
                issues.append(
                    _make_banana_or_invalid_issue(
                        allowed["axial_poly_coeffs"],
                        "operating.axial_poly_coeffs",
                        raw_poly,
                        "Expected a list of 1 to 5 numeric coefficients [c0, c1, c2, c3, c4] (up to 4th order).",
                        line_map,
                    )
                )
            else:
                try:
                    coeffs_f = tuple(float(v) for v in raw_poly)
                    if any(not math.isfinite(v) for v in coeffs_f):
                        raise ValueError("Coefficients must be finite.")
                    ax_poly = coeffs_f
                except (TypeError, ValueError) as exc:
                    issues.append(
                        _make_banana_or_invalid_issue(
                            allowed["axial_poly_coeffs"],
                            "operating.axial_poly_coeffs",
                            raw_poly,
                            f"Invalid polynomial coefficients: {exc}",
                            line_map,
                        )
                    )
        if ax_p == "polynomial":
            if not ax_poly:
                issues.append(
                    _make_missing_issue(
                        allowed["axial_poly_coeffs"],
                        "operating.axial_poly_coeffs",
                        reason="`axial_profile: polynomial` requires 1 to 5 coefficients `operating.axial_poly_coeffs: [c0..c4]`.",
                    )
                )
            elif bundle is not None:
                from pysubchannel.core.builders import build_axial_power_factors

                try:
                    build_axial_power_factors(
                        np.linspace(0.0, bundle.height, max(bundle.n_z, 2) + 1, dtype=np.float64),
                        axial_profile="polynomial",
                        axial_poly_coeffs=ax_poly,
                        axial_poly_coord=ax_coord or "normalized",
                    )
                except ValueError as exc:
                    issues.append(
                        _make_banana_or_invalid_issue(
                            allowed["axial_poly_coeffs"],
                            "operating.axial_poly_coeffs",
                            list(ax_poly),
                            str(exc),
                            line_map,
                        )
                    )
        rad_p = _validate_enum(sec, "radial_profile", allowed["radial_profile"], "operating.radial_profile", line_map, issues, default="uniform")
        hrf = _validate_float(sec, "hot_rod_factor", allowed["hot_rod_factor"], "operating.hot_rod_factor", line_map, issues, default=1.0)
        rpf = _validate_float(sec, "radial_peaking_factor", allowed["radial_peaking_factor"], "operating.radial_peaking_factor", line_map, issues, default=1.30)
        norm_c = _validate_bool(sec, "normalize_custom", allowed["normalize_custom"], "operating.normalize_custom", line_map, issues, default=False)

        rpm: tuple[tuple[float, ...], ...] | None = None
        if "radial_power_map" in sec and sec["radial_power_map"] is not None:
            exp_shape = (bundle.n_rods, bundle.n_rods) if bundle is not None else None
            rpm = _validate_float_matrix(
                sec["radial_power_map"],
                allowed["radial_power_map"],
                "operating.radial_power_map",
                line_map,
                issues,
                expected_shape=exp_shape,
                min_val=0.0,
            )
        if rad_p == "custom" and rpm is None:
            issues.append(
                _make_missing_issue(
                    allowed["radial_power_map"],
                    "operating.radial_power_map",
                    reason="`radial_profile: custom` requires the 2D matrix `operating.radial_power_map` of shape `(n_rods, n_rods)`.",
                )
            )

        if p_out is None or t_in is None or ax_p is None or rad_p is None:
            return None
        return OperatingInput(
            pressure_out=p_out,
            t_inlet=t_in,
            mass_flux=g_flux,
            total_mass_flow=m_tot,
            q_rod_avg=q_rod,
            total_power=p_tot,
            axial_profile=ax_p,
            axial_sine_shift=0.0 if ax_shift is None else ax_shift,
            axial_poly_coeffs=ax_poly,
            axial_poly_coord="normalized" if ax_coord is None else ax_coord,
            radial_profile=rad_p,
            hot_rod_factor=1.0 if hrf is None else hrf,
            radial_peaking_factor=1.30 if rpf is None else rpf,
            radial_power_map=rpm,
            normalize_custom=False if norm_c is None else norm_c,
        )

    # mode == "core"
    p_tot = _validate_float(sec, "total_power", allowed["total_power"], "operating.total_power", line_map, issues, required=True)
    m_tot = _validate_float(sec, "total_mass_flow", allowed["total_mass_flow"], "operating.total_mass_flow", line_map, issues, required=True)
    is_fc_p = _validate_bool(sec, "is_full_core_power", allowed["is_full_core_power"], "operating.is_full_core_power", line_map, issues, default=True)
    is_fc_m = _validate_bool(sec, "is_full_core_flow", allowed["is_full_core_flow"], "operating.is_full_core_flow", line_map, issues, default=True)
    ax_p = _validate_enum(sec, "axial_profile", allowed["axial_profile"], "operating.axial_profile", line_map, issues, default="sine")
    ax_shift_c = _validate_float(sec, "axial_sine_shift", allowed["axial_sine_shift"], "operating.axial_sine_shift", line_map, issues, default=0.0)
    ax_coord_c = _validate_enum(sec, "axial_poly_coord", allowed["axial_poly_coord"], "operating.axial_poly_coord", line_map, issues, default="normalized")
    ax_poly_c: tuple[float, ...] = ()
    if "axial_poly_coeffs" in sec and sec["axial_poly_coeffs"] is not None:
        raw_poly_c = sec["axial_poly_coeffs"]
        if (
            not isinstance(raw_poly_c, Sequence)
            or isinstance(raw_poly_c, (str, bytes))
            or not (1 <= len(raw_poly_c) <= 5)
        ):
            issues.append(
                _make_banana_or_invalid_issue(
                    allowed["axial_poly_coeffs"],
                    "operating.axial_poly_coeffs",
                    raw_poly_c,
                    "Expected a list of 1 to 5 numeric coefficients [c0, c1, c2, c3, c4] (up to 4th order).",
                    line_map,
                )
            )
        else:
            try:
                coeffs_fc = tuple(float(v) for v in raw_poly_c)
                if any(not math.isfinite(v) for v in coeffs_fc):
                    raise ValueError("Coefficients must be finite.")
                ax_poly_c = coeffs_fc
            except (TypeError, ValueError) as exc:
                issues.append(
                    _make_banana_or_invalid_issue(
                        allowed["axial_poly_coeffs"],
                        "operating.axial_poly_coeffs",
                        raw_poly_c,
                        f"Invalid polynomial coefficients: {exc}",
                        line_map,
                    )
                )
    if ax_p == "polynomial":
        if not ax_poly_c:
            issues.append(
                _make_missing_issue(
                    allowed["axial_poly_coeffs"],
                    "operating.axial_poly_coeffs",
                    reason="`axial_profile: polynomial` requires 1 to 5 coefficients `operating.axial_poly_coeffs: [c0..c4]`.",
                )
            )
        elif core is not None:
            from pysubchannel.core.builders import build_axial_power_factors

            try:
                build_axial_power_factors(
                    np.linspace(0.0, core.assembly.height, max(core.n_z, 2) + 1, dtype=np.float64),
                    axial_profile="polynomial",
                    axial_poly_coeffs=ax_poly_c,
                    axial_poly_coord=ax_coord_c or "normalized",
                )
            except ValueError as exc:
                issues.append(
                    _make_banana_or_invalid_issue(
                        allowed["axial_poly_coeffs"],
                        "operating.axial_poly_coeffs",
                        list(ax_poly_c),
                        str(exc),
                        line_map,
                    )
                )

    default_core_rad = "beavrs" if (core is not None and core.preset == "beavrs_17x17") else "cosine"
    rad_p = _validate_enum(sec, "radial_profile", allowed["radial_profile"], "operating.radial_profile", line_map, issues, default=default_core_rad)
    rpf = _validate_float(sec, "radial_peaking_factor", allowed["radial_peaking_factor"], "operating.radial_peaking_factor", line_map, issues, default=1.30)
    intra_p = _validate_enum(sec, "intra_assembly_profile", allowed["intra_assembly_profile"], "operating.intra_assembly_profile", line_map, issues, default="uniform")
    intra_pk = _validate_float(sec, "intra_peaking_factor", allowed["intra_peaking_factor"], "operating.intra_peaking_factor", line_map, issues, default=1.0)

    if rad_p == "beavrs" and core is not None:
        shape = (len(core.core_mask), len(core.core_mask[0]) if core.core_mask else 0)
        if shape != (15, 15):
            issues.append(
                _make_banana_or_invalid_issue(
                    allowed["radial_profile"],
                    "operating.radial_profile",
                    sec.get("radial_profile", "beavrs"),
                    f"`radial_profile: beavrs` requires a 15×15 core grid, but this core has a {shape[0]}×{shape[1]} grid.",
                    line_map,
                )
            )

    assy_pmap: tuple[tuple[tuple[int, int], float], ...] | None = None
    assy_pmat: tuple[tuple[float, ...], ...] | None = None
    if "assembly_power_map" in sec and sec["assembly_power_map"] is not None:
        raw_apm = sec["assembly_power_map"]
        if isinstance(raw_apm, Mapping):
            parsed_apm = _validate_coord_float_map(
                sec, "assembly_power_map", allowed["assembly_power_map"], "operating.assembly_power_map",
                line_map, issues, arity=2, min_val=0.0,
            )
            assy_pmap = tuple(((int(c[0]), int(c[1])), v) for c, v in parsed_apm)
            if core is not None:
                for (ay, ax), _ in assy_pmap:
                    _check_core_coord(ay, ax, core.core_mask, allowed["assembly_power_map"], "operating.assembly_power_map", line_map, issues)
        else:
            exp_sh = (len(core.core_mask), len(core.core_mask[0])) if (core is not None and core.core_mask) else None
            assy_pmat = _validate_float_matrix(
                raw_apm,
                allowed["assembly_power_map"],
                "operating.assembly_power_map",
                line_map,
                issues,
                expected_shape=exp_sh,
                min_val=0.0,
            )

    if rad_p == "custom" and assy_pmap is None and assy_pmat is None:
        issues.append(
            _make_missing_issue(
                allowed["assembly_power_map"],
                "operating.assembly_power_map",
                reason="`radial_profile: custom` requires `operating.assembly_power_map` (dictionary `'ay,ax': factor` or 2D matrix).",
            )
        )

    assy_t_in = _validate_coord_float_map(
        sec, "assembly_t_inlet", allowed["assembly_t_inlet"], "operating.assembly_t_inlet",
        line_map, issues, arity=2, quantity="temperature", min_val=273.15,
    )
    assy_flow = _validate_coord_float_map(
        sec, "assembly_flow_factors", allowed["assembly_flow_factors"], "operating.assembly_flow_factors",
        line_map, issues, arity=2, min_val=0.0,
    )

    assy_ax_list: list[tuple[tuple[int, int], tuple[float, ...]]] = []
    if "assembly_axial_profiles" in sec and sec["assembly_axial_profiles"] is not None:
        raw_aax = sec["assembly_axial_profiles"]
        aax_spec = allowed["assembly_axial_profiles"]
        if is_banana_token(raw_aax) or not isinstance(raw_aax, Mapping):
            issues.append(
                _make_banana_or_invalid_issue(
                    aax_spec, "operating.assembly_axial_profiles", raw_aax, "Expected mapping `'ay,ax': [list]`.", line_map
                )
            )
        else:
            for rk, rv in raw_aax.items():
                kpath = f"operating.assembly_axial_profiles.{rk}"
                coord = _parse_coord_tuple(rk, 2)
                if coord is None:
                    issues.append(_make_banana_or_invalid_issue(aax_spec, kpath, rk, "Invalid coordinate.", line_map))
                    continue
                if not isinstance(rv, Sequence) or isinstance(rv, (str, bytes)) or len(rv) == 0:
                    issues.append(_make_banana_or_invalid_issue(aax_spec, kpath, rv, "Expected a list of axial factors.", line_map))
                    continue
                vals: list[float] = []
                ok = True
                for item in rv:
                    fv, ferr = parse_quantity(item, None)
                    if ferr or fv is None or fv < 0.0:
                        issues.append(_make_banana_or_invalid_issue(aax_spec, kpath, item, ferr or "Factor must be >= 0.", line_map))
                        ok = False
                        break
                    vals.append(float(fv))
                if ok:
                    assy_ax_list.append(((int(coord[0]), int(coord[1])), tuple(vals)))

    if core is not None:
        for (ay, ax), _ in assy_t_in:
            _check_core_coord(ay, ax, core.core_mask, allowed["assembly_t_inlet"], "operating.assembly_t_inlet", line_map, issues)
        for (ay, ax), _ in assy_flow:
            _check_core_coord(ay, ax, core.core_mask, allowed["assembly_flow_factors"], "operating.assembly_flow_factors", line_map, issues)
        for (ay, ax), _ in assy_ax_list:
            _check_core_coord(ay, ax, core.core_mask, allowed["assembly_axial_profiles"], "operating.assembly_axial_profiles", line_map, issues)

    if p_out is None or t_in is None or p_tot is None or m_tot is None or ax_p is None or rad_p is None:
        return None

    inlet_flow_dict: dict[str, Any] | None = None
    eff_assy_flow: tuple[tuple[tuple[int, int], float], ...] = tuple(
        ((int(c[0]), int(c[1])), v) for c, v in assy_flow
    )
    raw_inlet_flow = sec.get("inlet_flow")
    if isinstance(raw_inlet_flow, Mapping):
        inlet_flow_dict = dict(raw_inlet_flow)
        if not eff_assy_flow and core is not None:
            try:
                from pysubchannel.config.flow_profile import (
                    generate_center_deviation_flow_factors,
                    parse_imported_flow_profile,
                )
                from pysubchannel.config.schema import CoreInletFlowConfig

                icfg = CoreInletFlowConfig.model_validate(inlet_flow_dict)
                n_ay_c = len(core.core_mask)
                n_ax_c = len(core.core_mask[0]) if n_ay_c > 0 else 0
                active_c: list[tuple[int, int]] = []
                for ay_i in range(n_ay_c):
                    if core.symmetry == "quarter" and (ay_i - 0.5 * n_ay_c + 1.0) <= 1.0e-9:
                        continue
                    for ax_i in range(n_ax_c):
                        if not core.core_mask[ay_i][ax_i]:
                            continue
                        if core.symmetry == "quarter" and (ax_i - 0.5 * n_ax_c + 1.0) <= 1.0e-9:
                            continue
                        active_c.append((ay_i, ax_i))
                if icfg.mode == "center_deviation" and active_c:
                    gen_f = generate_center_deviation_flow_factors(
                        active_c,
                        core_shape=(n_ay_c, n_ax_c),
                        deviation_pct=icfg.center_deviation_pct,
                        shape=icfg.center_deviation_shape,
                    )
                    eff_assy_flow = tuple(((int(k[0]), int(k[1])), float(v)) for k, v in gen_f.items())
                elif icfg.mode == "imported" and active_c:
                    imp_src: Any = icfg.imported_text or icfg.imported_factors
                    if imp_src:
                        gen_f = parse_imported_flow_profile(imp_src, active_c)
                        eff_assy_flow = tuple(((int(k[0]), int(k[1])), float(v)) for k, v in gen_f.items())
            except Exception as exc:  # noqa: BLE001
                issues.append(
                    _make_banana_or_invalid_issue(
                        OPERATING_CORE_FIELDS["inlet_flow"],
                        "operating.inlet_flow",
                        raw_inlet_flow,
                        str(exc),
                        line_map,
                    )
                )

    return OperatingInput(
        pressure_out=p_out,
        t_inlet=t_in,
        total_power=p_tot,
        total_mass_flow=m_tot,
        axial_profile=ax_p,
        axial_sine_shift=0.0 if ax_shift_c is None else ax_shift_c,
        axial_poly_coeffs=ax_poly_c,
        axial_poly_coord="normalized" if ax_coord_c is None else ax_coord_c,
        radial_profile=rad_p,
        radial_peaking_factor=1.30 if rpf is None else rpf,
        is_full_core_power=True if is_fc_p is None else is_fc_p,
        is_full_core_flow=True if is_fc_m is None else is_fc_m,
        assembly_power_map=assy_pmap,
        assembly_power_matrix=assy_pmat,
        intra_assembly_profile="uniform" if intra_p is None else intra_p,
        intra_peaking_factor=1.0 if intra_pk is None else intra_pk,
        assembly_axial_profiles=tuple(sorted(assy_ax_list, key=lambda x: x[0])),
        assembly_t_inlet=tuple(((int(c[0]), int(c[1])), v) for c, v in assy_t_in),
        assembly_flow_factors=eff_assy_flow,
        inlet_flow=inlet_flow_dict,
    )


def _parse_fluid(
    root: Mapping[str, Any],
    line_map: Mapping[str, int],
    issues: list[InputIssue],
) -> FluidInput:
    sec = _extract_section(root, "fluid", TOP_LEVEL_SCHEMA["fluid"], "fluid", line_map, issues)
    if not sec:
        return FluidInput()

    coolant_raw = _validate_string(sec, "coolant", FLUID_FIELDS["coolant"], "fluid.coolant", line_map, issues, default="light_water")
    coolant_name = "light_water"
    if coolant_raw is not None:
        from pysubchannel.config.schema import ALL_COOLANTS, canonicalize_coolant_name

        coolant_name = canonicalize_coolant_name(coolant_raw)
        if coolant_name not in ALL_COOLANTS:
            issues.append(
                _make_banana_or_invalid_issue(
                    FLUID_FIELDS["coolant"],
                    "fluid.coolant",
                    coolant_raw,
                    f"Unknown coolant '{coolant_raw}'.",
                    line_map,
                )
            )
    source = _validate_enum(sec, "source", FLUID_FIELDS["source"], "fluid.source", line_map, issues, default="auto")
    cache_path = _validate_string(sec, "cache_path", FLUID_FIELDS["cache_path"], "fluid.cache_path", line_map, issues, default=None)
    const_p = _validate_bool(sec, "constant_properties", FLUID_FIELDS["constant_properties"], "fluid.constant_properties", line_map, issues, default=False)
    p_min = _validate_float(sec, "p_min", FLUID_FIELDS["p_min"], "fluid.p_min", line_map, issues, default=None)
    p_max = _validate_float(sec, "p_max", FLUID_FIELDS["p_max"], "fluid.p_max", line_map, issues, default=None)
    n_p = _validate_int(sec, "n_p", FLUID_FIELDS["n_p"], "fluid.n_p", line_map, issues, default=28)
    h_min = _validate_float(sec, "h_min", FLUID_FIELDS["h_min"], "fluid.h_min", line_map, issues, default=None)
    h_max = _validate_float(sec, "h_max", FLUID_FIELDS["h_max"], "fluid.h_max", line_map, issues, default=None)
    n_h = _validate_int(sec, "n_h", FLUID_FIELDS["n_h"], "fluid.n_h", line_map, issues, default=166)

    if source == "file" and not cache_path:
        issues.append(
            _make_missing_issue(
                FLUID_FIELDS["cache_path"],
                "fluid.cache_path",
                reason="`fluid.source: file` requires specifying the `.npz` file path in `fluid.cache_path`.",
            )
        )
    if p_min is not None and p_max is not None and p_min >= p_max:
        issues.append(
            _make_banana_or_invalid_issue(
                FLUID_FIELDS["p_max"],
                "fluid.p_max",
                sec.get("p_max"),
                f"fluid.p_max ({p_max:g} Pa) must be strictly greater than fluid.p_min ({p_min:g} Pa).",
                line_map,
            )
        )
    if h_min is not None and h_max is not None and h_min >= h_max:
        issues.append(
            _make_banana_or_invalid_issue(
                FLUID_FIELDS["h_max"],
                "fluid.h_max",
                sec.get("h_max"),
                f"fluid.h_max ({h_max:g} J/kg) must be strictly greater than fluid.h_min ({h_min:g} J/kg).",
                line_map,
            )
        )

    return FluidInput(
        coolant=coolant_name,
        source="auto" if source is None else source,
        cache_path=cache_path,
        constant_properties=False if const_p is None else const_p,
        p_min=p_min,
        p_max=p_max,
        n_p=28 if n_p is None else n_p,
        h_min=h_min,
        h_max=h_max,
        n_h=166 if n_h is None else n_h,
    )


def _parse_fuel(
    root: Mapping[str, Any],
    mode: str,
    psbt: PSBTGeometryInput | None,
    rod_diameter: float | None,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
) -> FuelInput:
    default_enabled = not (mode == "psbt" and psbt is not None and psbt.benchmark != "b5")
    sec = _extract_section(root, "fuel", TOP_LEVEL_SCHEMA["fuel"], "fuel", line_map, issues)
    if not sec:
        return FuelInput(enabled=default_enabled)

    enabled = _validate_bool(sec, "enabled", FUEL_FIELDS["enabled"], "fuel.enabled", line_map, issues, default=default_enabled)
    rf = _validate_float(sec, "r_fuel", FUEL_FIELDS["r_fuel"], "fuel.r_fuel", line_map, issues, default=None)
    rci = _validate_float(sec, "r_clad_inner", FUEL_FIELDS["r_clad_inner"], "fuel.r_clad_inner", line_map, issues, default=None)
    rco = _validate_float(sec, "r_clad_outer", FUEL_FIELDS["r_clad_outer"], "fuel.r_clad_outer", line_map, issues, default=None)
    hgap = _validate_float(sec, "h_gap", FUEL_FIELDS["h_gap"], "fuel.h_gap", line_map, issues, default=10000.0)
    nfr = _validate_int(sec, "n_fuel_rings", FUEL_FIELDS["n_fuel_rings"], "fuel.n_fuel_rings", line_map, issues, default=10)
    ncr = _validate_int(sec, "n_clad_rings", FUEL_FIELDS["n_clad_rings"], "fuel.n_clad_rings", line_map, issues, default=3)
    ck = _validate_bool(sec, "constant_k", FUEL_FIELDS["constant_k"], "fuel.constant_k", line_map, issues, default=False)
    kfc = _validate_float(sec, "k_fuel_const", FUEL_FIELDS["k_fuel_const"], "fuel.k_fuel_const", line_map, issues, default=3.0)
    kcc = _validate_float(sec, "k_clad_const", FUEL_FIELDS["k_clad_const"], "fuel.k_clad_const", line_map, issues, default=16.0)
    f_preset = _validate_string(sec, "preset", FUEL_FIELDS["preset"], "fuel.preset", line_map, issues, default=None)
    f_mat_db = _validate_string(sec, "materials_db", FUEL_FIELDS["materials_db"], "fuel.materials_db", line_map, issues, default=None)
    f_mat = _validate_string(sec, "fuel_material", FUEL_FIELDS["fuel_material"], "fuel.fuel_material", line_map, issues, default="uo2_95td")
    c_mat = _validate_string(sec, "clad_material", FUEL_FIELDS["clad_material"], "fuel.clad_material", line_map, issues, default="zircaloy_4")
    f_por = _validate_float(sec, "fuel_porosity", FUEL_FIELDS["fuel_porosity"], "fuel.fuel_porosity", line_map, issues, default=None)
    f_bu = _validate_float(sec, "burnup", FUEL_FIELDS["burnup"], "fuel.burnup", line_map, issues, default=0.0)
    rod_type = _validate_enum(sec, "rod_type", FUEL_FIELDS["rod_type"], "fuel.rod_type", line_map, issues, default="pwr_pellet")
    ins_mat = _validate_string(sec, "insulator_material", FUEL_FIELDS["insulator_material"], "fuel.insulator_material", line_map, issues, default=None)
    n_ins = _validate_int(sec, "n_insulator_rings", FUEL_FIELDS["n_insulator_rings"], "fuel.n_insulator_rings", line_map, issues, default=0)
    r_in_ins = _validate_float(sec, "r_inner_insulator", FUEL_FIELDS["r_inner_insulator"], "fuel.r_inner_insulator", line_map, issues, default=0.0)
    wt_z_tuple: tuple[float, ...] | None = None
    if "wall_thickness_z" in sec and sec["wall_thickness_z"] is not None:
        raw_wt = sec["wall_thickness_z"]
        if is_banana_token(raw_wt) or not isinstance(raw_wt, Sequence) or isinstance(raw_wt, (str, bytes)):
            issues.append(
                _make_banana_or_invalid_issue(
                    FUEL_FIELDS["wall_thickness_z"],
                    "fuel.wall_thickness_z",
                    raw_wt,
                    "wall_thickness_z must be a list of thicknesses (in m or with a length unit).",
                    line_map,
                )
            )
        else:
            parsed_wt: list[float] = []
            for idx, item in enumerate(raw_wt):
                v_wt, err_wt = parse_quantity(item, "length")
                if v_wt is None or v_wt <= 0.0:
                    issues.append(
                        _make_banana_or_invalid_issue(
                            FUEL_FIELDS["wall_thickness_z"],
                            f"fuel.wall_thickness_z[{idx}]",
                            item,
                            err_wt or "Wall thickness must be strictly positive.",
                            line_map,
                        )
                    )
                else:
                    parsed_wt.append(float(v_wt))
            if parsed_wt and len(parsed_wt) == len(raw_wt):
                wt_z_tuple = tuple(parsed_wt)

    # Validate material names and preset against the modular database (when not using a relative materials_db that does not yet exist)
    mat_db_obj: MaterialDatabase | None = None
    if f_mat_db is None:
        mat_db_obj = MaterialDatabase.default()
    elif Path(f_mat_db).is_file():
        try:
            mat_db_obj = MaterialDatabase.load(f_mat_db)
        except Exception as exc:
            issues.append(
                _make_banana_or_invalid_issue(
                    FUEL_FIELDS["materials_db"], "fuel.materials_db", f_mat_db, str(exc), line_map
                )
            )
    if mat_db_obj is not None:
        if f_preset is not None:
            try:
                p_rec = mat_db_obj.get_fuel_rod_preset(f_preset)
                if "r_fuel" not in sec and rf is None:
                    rf = p_rec.r_fuel
                if "r_clad_inner" not in sec and rci is None:
                    rci = p_rec.r_clad_inner
                if "r_clad_outer" not in sec and rco is None:
                    rco = p_rec.r_clad_outer
                if "fuel_material" not in sec:
                    f_mat = p_rec.fuel_material
                if "clad_material" not in sec:
                    c_mat = p_rec.clad_material
                if "rod_type" not in sec and p_rec.rod_type:
                    rod_type = p_rec.rod_type
                if "insulator_material" not in sec and ins_mat is None:
                    ins_mat = p_rec.insulator_material
                if "n_insulator_rings" not in sec and p_rec.n_insulator_rings > 0:
                    n_ins = p_rec.n_insulator_rings
                if "r_inner_insulator" not in sec and p_rec.r_inner_insulator > 0.0:
                    r_in_ins = p_rec.r_inner_insulator
            except KeyError as exc:
                issues.append(
                    _make_banana_or_invalid_issue(
                        FUEL_FIELDS["preset"], "fuel.preset", f_preset, str(exc), line_map
                    )
                )
        eff_rt = (rod_type or "pwr_pellet").strip().lower()
        if not ck:
            if eff_rt != "heater_tube" and f_mat is not None:
                try:
                    mat_db_obj.get(f_mat)
                except KeyError as exc:
                    issues.append(
                        _make_banana_or_invalid_issue(
                            FUEL_FIELDS["fuel_material"], "fuel.fuel_material", f_mat, str(exc), line_map
                        )
                    )
            if c_mat is not None:
                try:
                    mat_db_obj.get(c_mat)
                except KeyError as exc:
                    issues.append(
                        _make_banana_or_invalid_issue(
                            FUEL_FIELDS["clad_material"], "fuel.clad_material", c_mat, str(exc), line_map
                        )
                    )
            if eff_rt == "heater_tube" and ins_mat is not None:
                try:
                    mat_db_obj.get(ins_mat)
                except KeyError as exc:
                    issues.append(
                        _make_banana_or_invalid_issue(
                            FUEL_FIELDS["insulator_material"], "fuel.insulator_material", ins_mat, str(exc), line_map
                        )
                    )

    # Verify radial hierarchy
    if enabled:
        rd = rod_diameter if rod_diameter is not None else 9.50e-3
        sc = rd / 9.50e-3
        eff_rt = (rod_type or "pwr_pellet").strip().lower()
        rci_eff = 4.180e-3 * sc if rci is None else rci
        rco_eff = 0.5 * rd if rco is None else rco
        if eff_rt == "heater_tube":
            if not (0.0 < rci_eff < rco_eff):
                issues.append(
                    _make_banana_or_invalid_issue(
                        FUEL_FIELDS["r_clad_inner"],
                        "fuel.r_clad_inner",
                        sec.get("r_clad_inner", rci_eff),
                        f"In heater_tube, 0 < r_clad_inner ({rci_eff * 1e3:.3f} mm) < "
                        f"r_clad_outer ({rco_eff * 1e3:.3f} mm).",
                        line_map,
                    )
                )
            if wt_z_tuple is not None and any(w >= rco_eff for w in wt_z_tuple):
                issues.append(
                    _make_banana_or_invalid_issue(
                        FUEL_FIELDS["wall_thickness_z"],
                        "fuel.wall_thickness_z",
                        sec.get("wall_thickness_z"),
                        f"Every thickness in wall_thickness_z must be < r_clad_outer ({rco_eff * 1e3:.3f} mm).",
                        line_map,
                    )
                )
            if (n_ins or 0) > 0 and ins_mat is None and not ck:
                issues.append(
                    _make_banana_or_invalid_issue(
                        FUEL_FIELDS["insulator_material"],
                        "fuel.insulator_material",
                        sec.get("insulator_material"),
                        "heater_tube with n_insulator_rings > 0 requires insulator_material "
                        "(e.g., `boron_nitride`, `alumina`).",
                        line_map,
                    )
                )
        else:
            rf_eff = 4.096e-3 * sc if rf is None else rf
            if not (rf_eff < rci_eff < rco_eff):
                issues.append(
                    _make_banana_or_invalid_issue(
                        FUEL_FIELDS["r_fuel"],
                        "fuel.r_fuel",
                        sec.get("r_fuel", rf_eff),
                        f"Rod radii must satisfy 0 < r_fuel ({rf_eff * 1e3:.3f} mm) < "
                        f"r_clad_inner ({rci_eff * 1e3:.3f} mm) < r_clad_outer ({rco_eff * 1e3:.3f} mm).",
                        line_map,
                    )
                )

    return FuelInput(
        enabled=default_enabled if enabled is None else enabled,
        r_fuel=rf,
        r_clad_inner=rci,
        r_clad_outer=rco,
        h_gap=10000.0 if hgap is None else hgap,
        n_fuel_rings=10 if nfr is None else nfr,
        n_clad_rings=3 if ncr is None else ncr,
        constant_k=False if ck is None else ck,
        k_fuel_const=3.0 if kfc is None else kfc,
        k_clad_const=16.0 if kcc is None else kcc,
        preset=f_preset,
        fuel_material="uo2_95td" if f_mat is None else f_mat,
        clad_material="zircaloy_4" if c_mat is None else c_mat,
        fuel_porosity=f_por,
        materials_db=f_mat_db,
        rod_type="pwr_pellet" if rod_type is None else rod_type,
        insulator_material=ins_mat,
        n_insulator_rings=0 if n_ins is None else n_ins,
        r_inner_insulator=0.0 if r_in_ins is None else r_in_ins,
        wall_thickness_z=wt_z_tuple,
        burnup_j_kg=0.0 if f_bu is None else float(f_bu),
    )


def _parse_solver(
    root: Mapping[str, Any],
    mode: str,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
) -> SolverConfig:
    sec = _extract_section(root, "solver", TOP_LEVEL_SCHEMA["solver"], "solver", line_map, issues)
    def_inlet_bc = "uniform_pressure" if mode == "core" else "mass_flow"
    if not sec:
        return SolverConfig(
            max_outer_iter=200,
            tol_pressure=1.0e-7,
            tol_enthalpy=1.0e-7,
            two_phase=True,
            inlet_bc_mode=def_inlet_bc,
        )

    def _f(k: str, default: float) -> float:
        v = _validate_float(sec, k, SOLVER_FIELDS[k], f"solver.{k}", line_map, issues, default=default)
        return default if v is None else v

    def _i(k: str, default: int) -> int:
        v = _validate_int(sec, k, SOLVER_FIELDS[k], f"solver.{k}", line_map, issues, default=default)
        return default if v is None else v

    def _b(k: str, default: bool) -> bool:
        v = _validate_bool(sec, k, SOLVER_FIELDS[k], f"solver.{k}", line_map, issues, default=default)
        return default if v is None else v

    def _e(k: str, default: str) -> str:
        v = _validate_enum(sec, k, SOLVER_FIELDS[k], f"solver.{k}", line_map, issues, default=default)
        return default if v is None else v

    return SolverConfig(
        max_outer_iter=_i("max_outer_iter", 200),
        tol_pressure=_f("tol_pressure", 1.0e-7),
        tol_enthalpy=_f("tol_enthalpy", 1.0e-7),
        relax_axial_flow=_f("relax_axial_flow", 0.7),
        relax_crossflow=_f("relax_crossflow", 0.5),
        relax_pressure=_f("relax_pressure", 0.5),
        beta_mixing=_f("beta_mixing", 0.01),
        k_lateral=_f("k_lateral", 0.5),
        f_turb_momentum=_f("f_turb_momentum", 0.5),
        gravity=_f("gravity", 9.80665),
        friction_model=_e("friction_model", "mcadams"),
        heat_transfer_model=_e("heat_transfer_model", "dittus_boelter"),
        boiling_htc_model=_e("boiling_htc_model", "thom"),
        two_phase=_b("two_phase", True),
        void_model=_e("void_model", "chexal_lellouche"),
        subcooled_boiling=_b("subcooled_boiling", True),
        subcooled_boiling_model=_e("subcooled_boiling_model", "bowring"),
        two_phase_friction_model=_e("two_phase_friction_model", "muller_steinhagen_heck"),
        two_phase_mixing_model=_e("two_phase_mixing_model", "beus"),
        beus_theta_m=_f("beus_theta_m", 5.0),
        void_drift_model=_e("void_drift_model", "none"),
        void_drift_km=_f("void_drift_km", 1.4),
        chf_model=_e("chf_model", "epri"),
        epri_cold_wall=_b("epri_cold_wall", False),
        epri_grid_factor=_b("epri_grid_factor", False),
        vane_crossflow_mode=_e("vane_crossflow_mode", "momentum"),
        inlet_bc_mode=_e("inlet_bc_mode", def_inlet_bc),
        relax_inlet_flow=_f("relax_inlet_flow", 0.5),
        linear_solver=_e("linear_solver", "auto"),
        parallel=_b("parallel", True),
        direct_solver_max_unknowns=_i("direct_solver_max_unknowns", 12000),
    )


def _parse_parallel(
    root: Mapping[str, Any],
    solver_cfg: SolverConfig,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
) -> tuple[ParallelConfig, SolverConfig]:
    sec = _extract_section(root, "parallel", TOP_LEVEL_SCHEMA["parallel"], "parallel", line_map, issues)
    if not sec:
        # Preserve backwards compatibility with legacy `solver.parallel: false`
        if not solver_cfg.parallel:
            return ParallelConfig(mode="serial"), solver_cfg
        return ParallelConfig(), solver_cfg

    mode = _validate_enum(sec, "mode", PARALLEL_FIELDS["mode"], "parallel.mode", line_map, issues, default="auto") or "auto"
    threads = _validate_int(sec, "threads", PARALLEL_FIELDS["threads"], "parallel.threads", line_map, issues, default=None)
    t_layer = _validate_enum(
        sec,
        "threading_layer",
        PARALLEL_FIELDS["threading_layer"],
        "parallel.threading_layer",
        line_map,
        issues,
        default="default",
    ) or "default"
    min_ch = _validate_int(
        sec,
        "min_channels_parallel",
        PARALLEL_FIELDS["min_channels_parallel"],
        "parallel.min_channels_parallel",
        line_map,
        issues,
        default=64,
    )
    min_rods = _validate_int(
        sec,
        "min_rods_parallel",
        PARALLEL_FIELDS["min_rods_parallel"],
        "parallel.min_rods_parallel",
        line_map,
        issues,
        default=64,
    )
    guard_blas = _validate_bool(
        sec,
        "guard_blas_threads",
        PARALLEL_FIELDS["guard_blas_threads"],
        "parallel.guard_blas_threads",
        line_map,
        issues,
        default=True,
    )

    mpi_sec = _extract_section(sec, "mpi", PARALLEL_FIELDS["mpi"], "parallel.mpi", line_map, issues)
    mpi_cfg = MPIParallelConfig()
    if mpi_sec:
        mpi_en = _validate_bool(mpi_sec, "enabled", PARALLEL_MPI_FIELDS["enabled"], "parallel.mpi.enabled", line_map, issues, default=False)
        mpi_ranks = _validate_int(mpi_sec, "ranks", PARALLEL_MPI_FIELDS["ranks"], "parallel.mpi.ranks", line_map, issues, default=1)
        mpi_part = _validate_enum(mpi_sec, "partitioner", PARALLEL_MPI_FIELDS["partitioner"], "parallel.mpi.partitioner", line_map, issues, default="auto") or "auto"
        mpi_lnch = _validate_enum(mpi_sec, "launcher", PARALLEL_MPI_FIELDS["launcher"], "parallel.mpi.launcher", line_map, issues, default="auto") or "auto"
        mpi_exe = _validate_string(mpi_sec, "executable", PARALLEL_MPI_FIELDS["executable"], "parallel.mpi.executable", line_map, issues, default=None)
        mpi_wsl = _validate_string(mpi_sec, "wsl_distro", PARALLEL_MPI_FIELDS["wsl_distro"], "parallel.mpi.wsl_distro", line_map, issues, default=None)
        mpi_hf = _validate_string(mpi_sec, "hostfile", PARALLEL_MPI_FIELDS["hostfile"], "parallel.mpi.hostfile", line_map, issues, default=None)
        mpi_mb = _validate_string(mpi_sec, "map_by", PARALLEL_MPI_FIELDS["map_by"], "parallel.mpi.map_by", line_map, issues, default=None)
        mpi_bt = _validate_string(mpi_sec, "bind_to", PARALLEL_MPI_FIELDS["bind_to"], "parallel.mpi.bind_to", line_map, issues, default=None)
        mpi_over = _validate_bool(mpi_sec, "oversubscribe", PARALLEL_MPI_FIELDS["oversubscribe"], "parallel.mpi.oversubscribe", line_map, issues, default=False)
        mpi_auto = _validate_bool(mpi_sec, "auto_launch", PARALLEL_MPI_FIELDS["auto_launch"], "parallel.mpi.auto_launch", line_map, issues, default=False)
        mpi_pvtu = _validate_bool(mpi_sec, "vtk_distributed", PARALLEL_MPI_FIELDS["vtk_distributed"], "parallel.mpi.vtk_distributed", line_map, issues, default=False)
        mpi_omc = _validate_bool(mpi_sec, "openmc_mpi", PARALLEL_MPI_FIELDS["openmc_mpi"], "parallel.mpi.openmc_mpi", line_map, issues, default=False)
        mpi_omc_r = _validate_int(mpi_sec, "openmc_ranks", PARALLEL_MPI_FIELDS["openmc_ranks"], "parallel.mpi.openmc_ranks", line_map, issues, default=None)
        mpi_dak = _validate_bool(mpi_sec, "dakota_mpi", PARALLEL_MPI_FIELDS["dakota_mpi"], "parallel.mpi.dakota_mpi", line_map, issues, default=False)

        extra_args_tuple: tuple[str, ...] = ()
        if "extra_args" in mpi_sec and mpi_sec["extra_args"] is not None:
            raw_ea = mpi_sec["extra_args"]
            if is_banana_token(raw_ea) or not isinstance(raw_ea, Sequence) or isinstance(raw_ea, (str, bytes)):
                issues.append(
                    _make_banana_or_invalid_issue(
                        PARALLEL_MPI_FIELDS["extra_args"],
                        "parallel.mpi.extra_args",
                        raw_ea,
                        "`parallel.mpi.extra_args` must be a YAML list of CLI argument strings.",
                        line_map,
                    )
                )
            else:
                extra_args_tuple = tuple(str(x) for x in raw_ea)

        eff_ranks = 1 if mpi_ranks is None else max(int(mpi_ranks), 1)
        eff_enabled = bool(mpi_en) or eff_ranks > 1 or mode in ("mpi", "hybrid")
        mpi_cfg = MPIParallelConfig(
            enabled=eff_enabled,
            ranks=eff_ranks,
            partitioner=mpi_part,
            launcher=mpi_lnch,
            executable=mpi_exe,
            wsl_distro=mpi_wsl,
            hostfile=mpi_hf,
            map_by=mpi_mb,
            bind_to=mpi_bt,
            oversubscribe=bool(mpi_over),
            extra_args=extra_args_tuple,
            auto_launch=bool(mpi_auto),
            vtk_distributed=bool(mpi_pvtu),
            openmc_mpi=bool(mpi_omc),
            openmc_ranks=mpi_omc_r,
            dakota_mpi=bool(mpi_dak),
        )
    elif mode in ("mpi", "hybrid"):
        mpi_cfg = MPIParallelConfig(enabled=True, ranks=1)

    par_cfg = ParallelConfig(
        mode=mode,
        threads=threads,
        threading_layer=t_layer,
        min_channels_parallel=64 if min_ch is None else int(min_ch),
        min_rods_parallel=64 if min_rods is None else int(min_rods),
        guard_blas_threads=True if guard_blas is None else bool(guard_blas),
        mpi=mpi_cfg,
    )
    from dataclasses import replace as _dc_replace

    eff_solver_parallel = bool(solver_cfg.parallel and par_cfg.wants_local_threads)
    if par_cfg.mode in ("local", "hybrid"):
        eff_solver_parallel = par_cfg.wants_local_threads
    merged_solver = _dc_replace(
        solver_cfg,
        parallel=eff_solver_parallel,
        num_threads=par_cfg.threads,
        threading_layer=par_cfg.threading_layer,
        min_channels_parallel=par_cfg.min_channels_parallel,
        min_rods_parallel=par_cfg.min_rods_parallel,
        guard_blas_threads=par_cfg.guard_blas_threads,
        mpi_partitioner=par_cfg.mpi.partitioner,
    )
    return par_cfg, merged_solver


def _parse_limits(
    root: Mapping[str, Any],
    line_map: Mapping[str, int],
    issues: list[InputIssue],
) -> LimitsInput:
    sec = _extract_section(root, "limits", TOP_LEVEL_SCHEMA["limits"], "limits", line_map, issues)
    if not sec:
        return LimitsInput()
    dnbr = _validate_float(sec, "dnbr_min", LIMITS_FIELDS["dnbr_min"], "limits.dnbr_min", line_map, issues, default=1.30)
    tf = _validate_float(sec, "t_fuel_centerline_max", LIMITS_FIELDS["t_fuel_centerline_max"], "limits.t_fuel_centerline_max", line_map, issues, default=2800.0)
    tc = _validate_float(sec, "t_clad_outer_max", LIMITS_FIELDS["t_clad_outer_max"], "limits.t_clad_outer_max", line_map, issues, default=650.0)
    dp = _validate_float(sec, "delta_p_max", LIMITS_FIELDS["delta_p_max"], "limits.delta_p_max", line_map, issues, default=300.0e3)
    vd = _validate_float(sec, "max_void_limit", LIMITS_FIELDS["max_void_limit"], "limits.max_void_limit", line_map, issues, default=0.70)
    vel = _validate_float(sec, "max_velocity", LIMITS_FIELDS["max_velocity"], "limits.max_velocity", line_map, issues, default=8.0)
    return LimitsInput(
        dnbr_min=1.30 if dnbr is None else dnbr,
        t_fuel_centerline_max=2800.0 if tf is None else tf,
        t_clad_outer_max=650.0 if tc is None else tc,
        delta_p_max=300.0e3 if dp is None else dp,
        max_void_limit=0.70 if vd is None else vd,
        max_velocity=8.0 if vel is None else vel,
    )


def _parse_outputs(
    root: Mapping[str, Any],
    line_map: Mapping[str, int],
    issues: list[InputIssue],
) -> OutputsInput:
    sec = _extract_section(root, "outputs", TOP_LEVEL_SCHEMA["outputs"], "outputs", line_map, issues)
    if not sec:
        return OutputsInput()
    directory = _validate_string(sec, "directory", OUTPUTS_FIELDS["directory"], "outputs.directory", line_map, issues, default="results")
    prefix = _validate_string(sec, "prefix", OUTPUTS_FIELDS["prefix"], "outputs.prefix", line_map, issues, default=None)
    sjson = _validate_bool(sec, "summary_json", OUTPUTS_FIELDS["summary_json"], "outputs.summary_json", line_map, issues, default=True)
    ocsv = _validate_bool(sec, "outlet_csv", OUTPUTS_FIELDS["outlet_csv"], "outputs.outlet_csv", line_map, issues, default=True)
    acsv = _validate_bool(sec, "axial_csv", OUTPUTS_FIELDS["axial_csv"], "outputs.axial_csv", line_map, issues, default=True)
    vtk = _validate_bool(sec, "vtk", OUTPUTS_FIELDS["vtk"], "outputs.vtk", line_map, issues, default=True)
    vtk_bin = _validate_bool(sec, "vtk_binary", OUTPUTS_FIELDS["vtk_binary"], "outputs.vtk_binary", line_map, issues, default=True)
    vtk_rods = _validate_bool(sec, "vtk_fuel_rods", OUTPUTS_FIELDS["vtk_fuel_rods"], "outputs.vtk_fuel_rods", line_map, issues, default=True)
    ps = _validate_bool(sec, "print_summary", OUTPUTS_FIELDS["print_summary"], "outputs.print_summary", line_map, issues, default=True)
    ts_csv = _validate_bool(sec, "timeseries_csv", OUTPUTS_FIELDS["timeseries_csv"], "outputs.timeseries_csv", line_map, issues, default=True)
    vtk_pvd = _validate_bool(sec, "vtk_pvd", OUTPUTS_FIELDS["vtk_pvd"], "outputs.vtk_pvd", line_map, issues, default=False)
    vtk_iv = _validate_float(sec, "vtk_interval", OUTPUTS_FIELDS["vtk_interval"], "outputs.vtk_interval", line_map, issues, default=None)
    ckpt_iv = _validate_float(sec, "checkpoint_interval", OUTPUTS_FIELDS["checkpoint_interval"], "outputs.checkpoint_interval", line_map, issues, default=None)
    return OutputsInput(
        directory="results" if directory is None else directory,
        prefix=prefix,
        summary_json=True if sjson is None else sjson,
        outlet_csv=True if ocsv is None else ocsv,
        axial_csv=True if acsv is None else acsv,
        vtk=True if vtk is None else vtk,
        vtk_binary=True if vtk_bin is None else vtk_bin,
        vtk_fuel_rods=True if vtk_rods is None else vtk_rods,
        print_summary=True if ps is None else ps,
        timeseries_csv=True if ts_csv is None else ts_csv,
        vtk_pvd=False if vtk_pvd is None else vtk_pvd,
        vtk_interval=vtk_iv,
        checkpoint_interval=ckpt_iv,
    )


def _parse_schedule_field(
    sec: Mapping[str, Any],
    key: str,
    spec: FieldSpec,
    path: str,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
    *,
    default_interp: str = "linear",
    value_quantity: str | None = None,
    beta_eff: float | None = None,
    base_dir: Path | None = None,
) -> tuple[tuple[tuple[float, float], ...] | None, str]:
    if key not in sec or sec[key] is None:
        return None, default_interp
    raw = sec[key]
    if is_banana_token(raw):
        issues.append(
            _make_banana_or_invalid_issue(
                spec, path, raw, f'"banana" query in `{path}`.', line_map
            )
        )
        return None, default_interp
    interp = default_interp
    try:
        if isinstance(raw, Mapping):
            bad_k = [k for k in raw if k not in ("points", "file", "interpolation")]
            if bad_k:
                raise ValueError(f"Unknown keys in `{path}`: {bad_k}. Use 'points', 'file', and 'interpolation'.")
            if "interpolation" in raw and raw["interpolation"] is not None:
                interp = str(raw["interpolation"]).strip().lower()
            if "file" in raw and raw["file"] is not None:
                fp = Path(str(raw["file"]))
                if not fp.is_absolute() and base_dir is not None:
                    fp = (base_dir / fp).resolve()
                sched = TimeSchedule.from_csv(
                    fp, interpolation=interp, value_quantity=value_quantity, beta_eff=beta_eff
                )
            elif "points" in raw and raw["points"] is not None:
                sched = TimeSchedule.from_pairs(
                    raw["points"], interpolation=interp, value_quantity=value_quantity, beta_eff=beta_eff
                )
            else:
                raise ValueError(f"Provide 'points' or 'file' in `{path}`.")
        elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            sched = TimeSchedule.from_pairs(
                raw, interpolation=interp, value_quantity=value_quantity, beta_eff=beta_eff
            )
        elif isinstance(raw, str) and (
            raw.strip().lower().endswith(".csv") or "/" in raw or "\\" in raw
        ):
            fp = Path(raw.strip())
            if not fp.is_absolute() and base_dir is not None:
                fp = (base_dir / fp).resolve()
            sched = TimeSchedule.from_csv(
                fp, interpolation=interp, value_quantity=value_quantity, beta_eff=beta_eff
            )
        else:
            sched = TimeSchedule.from_pairs(
                [[0.0, raw]], interpolation=interp, value_quantity=value_quantity, beta_eff=beta_eff
            )
        pairs = tuple((float(t), float(v)) for t, v in zip(sched.times, sched.values, strict=True))
        return pairs, sched.interpolation
    except Exception as exc:
        issues.append(_make_banana_or_invalid_issue(spec, path, raw, str(exc), line_map))
        return None, default_interp


def _parse_transient(
    root: Mapping[str, Any],
    mode: str,
    core_in: CoreGeometryInput | None,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
    *,
    base_dir: Path | None = None,
) -> TransientInput | None:
    if "transient" not in root or root["transient"] is None:
        return None
    sec = _extract_section(
        root, "transient", TOP_LEVEL_SCHEMA["transient"], "transient", line_map, issues
    )
    if not sec:
        return None

    enabled = _validate_bool(sec, "enabled", TRANSIENT_FIELDS["enabled"], "transient.enabled", line_map, issues, default=True)
    t_start = _validate_float(sec, "t_start", TRANSIENT_FIELDS["t_start"], "transient.t_start", line_map, issues, default=0.0)
    t_end = _validate_float(sec, "t_end", TRANSIENT_FIELDS["t_end"], "transient.t_end", line_map, issues, default=10.0)
    dt = _validate_float(sec, "dt", TRANSIENT_FIELDS["dt"], "transient.dt", line_map, issues, default=0.25)
    dt_min = _validate_float(sec, "dt_min", TRANSIENT_FIELDS["dt_min"], "transient.dt_min", line_map, issues, default=1.0e-5)
    dt_max = _validate_float(sec, "dt_max", TRANSIENT_FIELDS["dt_max"], "transient.dt_max", line_map, issues, default=None)
    auto_sub = _validate_bool(sec, "auto_substep", TRANSIENT_FIELDS["auto_substep"], "transient.auto_substep", line_map, issues, default=True)
    max_pic = _validate_int(sec, "max_picard", TRANSIENT_FIELDS["max_picard"], "transient.max_picard", line_map, issues, default=20)
    tol_tc = _validate_float(sec, "tol_t_clad", TRANSIENT_FIELDS["tol_t_clad"], "transient.tol_t_clad", line_map, issues, default=1.0e-4)
    tol_qw = _validate_float(sec, "tol_q_wall", TRANSIENT_FIELDS["tol_q_wall"], "transient.tol_q_wall", line_map, issues, default=1.0e-6)
    rel_qw = _validate_float(sec, "relax_q_wall", TRANSIENT_FIELDS["relax_q_wall"], "transient.relax_q_wall", line_map, issues, default=1.0)
    rel_rho = _validate_float(sec, "relax_rho", TRANSIENT_FIELDS["relax_rho"], "transient.relax_rho", line_map, issues, default=0.7)
    comp_stab = _validate_bool(sec, "compressibility_stab", TRANSIENT_FIELDS["compressibility_stab"], "transient.compressibility_stab", line_map, issues, default=True)
    init_ckpt = _validate_string(sec, "init_checkpoint", TRANSIENT_FIELDS["init_checkpoint"], "transient.init_checkpoint", line_map, issues, default=None)
    interp = _validate_enum(sec, "interpolation", TRANSIENT_FIELDS["interpolation"], "transient.interpolation", line_map, issues, default="linear") or "linear"
    p3d_file = _validate_string(sec, "power_3d_file", TRANSIENT_FIELDS["power_3d_file"], "transient.power_3d_file", line_map, issues, default=None)

    kdb = KineticsDatabase.default()

    # Decay heat
    dh_in = DecayHeatInput()
    dh_sec = _extract_section(
        sec, "decay_heat", TRANSIENT_FIELDS["decay_heat"], "transient.decay_heat", line_map, issues
    )
    if dh_sec:
        dh_en = _validate_bool(dh_sec, "enabled", DECAY_HEAT_FIELDS["enabled"], "transient.decay_heat.enabled", line_map, issues, default=False)
        dh_preset = _validate_string(dh_sec, "preset", DECAY_HEAT_FIELDS["preset"], "transient.decay_heat.preset", line_map, issues, default="ans51_1979_u235_thermal") or "ans51_1979_u235_thermal"
        dh_top: float | None = 3.1536e7
        if "operating_time_s" in dh_sec and dh_sec["operating_time_s"] is not None:
            raw_top = dh_sec["operating_time_s"]
            if isinstance(raw_top, str) and raw_top.strip().lower() in ("inf", "infinity", "+inf"):
                dh_top = math.inf
            elif isinstance(raw_top, (int, float)) and math.isinf(float(raw_top)) and float(raw_top) > 0:
                dh_top = math.inf
            else:
                dh_top = _validate_float(dh_sec, "operating_time_s", DECAY_HEAT_FIELDS["operating_time_s"], "transient.decay_heat.operating_time_s", line_map, issues, default=3.1536e7)
        dh_sf = _validate_float(dh_sec, "safety_factor", DECAY_HEAT_FIELDS["safety_factor"], "transient.decay_heat.safety_factor", line_map, issues, default=1.0)
        dh_act = _validate_bool(dh_sec, "include_actinides", DECAY_HEAT_FIELDS["include_actinides"], "transient.decay_heat.include_actinides", line_map, issues, default=True)
        dh_cr = _validate_float(dh_sec, "capture_ratio", DECAY_HEAT_FIELDS["capture_ratio"], "transient.decay_heat.capture_ratio", line_map, issues, default=None)
        if dh_en:
            try:
                kdb.get_decay_preset(dh_preset)
            except KeyError as exc:
                issues.append(
                    _make_banana_or_invalid_issue(
                        DECAY_HEAT_FIELDS["preset"], "transient.decay_heat.preset", dh_preset, str(exc), line_map
                    )
                )
        dh_in = DecayHeatInput(
            enabled=bool(dh_en),
            preset=dh_preset,
            operating_time_s=3.1536e7 if dh_top is None else dh_top,
            safety_factor=1.0 if dh_sf is None else dh_sf,
            include_actinides=True if dh_act is None else dh_act,
            capture_ratio=dh_cr,
        )

    # Point kinetics 0D
    kin_in = PointKineticsInput()
    beta_eff_val: float | None = None
    kin_sec = _extract_section(
        sec, "kinetics", TRANSIENT_FIELDS["kinetics"], "transient.kinetics", line_map, issues
    )
    if kin_sec:
        k_en = _validate_bool(kin_sec, "enabled", KINETICS_FIELDS["enabled"], "transient.kinetics.enabled", line_map, issues, default=False)
        k_preset = _validate_string(kin_sec, "preset", KINETICS_FIELDS["preset"], "transient.kinetics.preset", line_map, issues, default="pwr_uo2_boc") or "pwr_uo2_boc"
        k_lam = _validate_float(kin_sec, "lambda_gen", KINETICS_FIELDS["lambda_gen"], "transient.kinetics.lambda_gen", line_map, issues, default=None)
        k_ad = _validate_float(kin_sec, "alpha_doppler", KINETICS_FIELDS["alpha_doppler"], "transient.kinetics.alpha_doppler", line_map, issues, default=0.0)
        k_am = _validate_float(kin_sec, "alpha_moderator", KINETICS_FIELDS["alpha_moderator"], "transient.kinetics.alpha_moderator", line_map, issues, default=0.0)
        k_ar = _validate_float(kin_sec, "alpha_density", KINETICS_FIELDS["alpha_density"], "transient.kinetics.alpha_density", line_map, issues, default=0.0)
        try:
            dp = kdb.get_delayed_preset(k_preset)
            beta_eff_val = float(dp.beta_total)
        except KeyError as exc:
            if k_en:
                issues.append(
                    _make_banana_or_invalid_issue(
                        KINETICS_FIELDS["preset"], "transient.kinetics.preset", k_preset, str(exc), line_map
                    )
                )
        rho_pairs, rho_interp = _parse_schedule_field(
            kin_sec,
            "rho_ext",
            KINETICS_FIELDS["rho_ext"],
            "transient.kinetics.rho_ext",
            line_map,
            issues,
            default_interp=interp,
            value_quantity="reactivity",
            beta_eff=beta_eff_val,
            base_dir=base_dir,
        )
        kin_in = PointKineticsInput(
            enabled=bool(k_en),
            preset=k_preset,
            lambda_gen=k_lam,
            alpha_doppler=0.0 if k_ad is None else k_ad,
            alpha_moderator=0.0 if k_am is None else k_am,
            alpha_density=0.0 if k_ar is None else k_ar,
            rho_ext=rho_pairs,
            rho_ext_interpolation=rho_interp,
        )

    pow_pairs, pow_interp = _parse_schedule_field(sec, "power", TRANSIENT_FIELDS["power"], "transient.power", line_map, issues, default_interp=interp, value_quantity="power", base_dir=base_dir)
    pf_pairs, pf_interp = _parse_schedule_field(sec, "power_factor", TRANSIENT_FIELDS["power_factor"], "transient.power_factor", line_map, issues, default_interp=interp, base_dir=base_dir)
    mf_pairs, mf_interp = _parse_schedule_field(sec, "mass_flow", TRANSIENT_FIELDS["mass_flow"], "transient.mass_flow", line_map, issues, default_interp=interp, value_quantity="mass_flow", base_dir=base_dir)
    mff_pairs, mff_interp = _parse_schedule_field(sec, "mass_flow_factor", TRANSIENT_FIELDS["mass_flow_factor"], "transient.mass_flow_factor", line_map, issues, default_interp=interp, base_dir=base_dir)
    tin_pairs, tin_interp = _parse_schedule_field(sec, "t_inlet", TRANSIENT_FIELDS["t_inlet"], "transient.t_inlet", line_map, issues, default_interp=interp, value_quantity="temperature", base_dir=base_dir)
    hin_pairs, hin_interp = _parse_schedule_field(sec, "h_inlet", TRANSIENT_FIELDS["h_inlet"], "transient.h_inlet", line_map, issues, default_interp=interp, value_quantity="enthalpy", base_dir=base_dir)
    pout_pairs, pout_interp = _parse_schedule_field(sec, "pressure_out", TRANSIENT_FIELDS["pressure_out"], "transient.pressure_out", line_map, issues, default_interp=interp, value_quantity="pressure", base_dir=base_dir)
    sp_pairs, sp_interp = _parse_schedule_field(sec, "spider_position", TRANSIENT_FIELDS["spider_position"], "transient.spider_position", line_map, issues, default_interp=interp, base_dir=base_dir)

    ts_v = 0.0 if t_start is None else t_start
    te_v = 10.0 if t_end is None else t_end
    dt_v = 0.25 if dt is None else dt
    dmin_v = 1.0e-5 if dt_min is None else dt_min

    if enabled:
        if te_v <= ts_v:
            issues.append(_make_banana_or_invalid_issue(TRANSIENT_FIELDS["t_end"], "transient.t_end", te_v, f"t_end ({te_v}) must be > t_start ({ts_v}).", line_map))
        if dt_max is not None and dt_max < dmin_v:
            issues.append(_make_banana_or_invalid_issue(TRANSIENT_FIELDS["dt_max"], "transient.dt_max", dt_max, f"dt_max ({dt_max}) must be >= dt_min ({dmin_v}).", line_map))
        if kin_in.enabled:
            for bad_k in ("power", "power_factor", "power_3d_file"):
                if bad_k in sec and sec[bad_k] is not None:
                    issues.append(
                        _make_banana_or_invalid_issue(
                            TRANSIENT_FIELDS[bad_k],
                            f"transient.{bad_k}",
                            sec[bad_k],
                            "Mutual exclusivity: with `kinetics.enabled: true`, do not use "
                            "`power`, `power_factor`, or `power_3d_file` (use `kinetics.rho_ext`).",
                            line_map,
                        )
                    )
        elif dh_in.enabled and p3d_file is not None:
            issues.append(
                _make_banana_or_invalid_issue(
                    TRANSIENT_FIELDS["power_3d_file"],
                    "transient.power_3d_file",
                    p3d_file,
                    "With `decay_heat.enabled: true` and `kinetics.enabled: false`, use `power` or "
                    "`power_factor` to scale the fixed spatial profile (not `power_3d_file`).",
                    line_map,
                )
            )
        if pow_pairs is not None and pf_pairs is not None:
            issues.append(_make_banana_or_invalid_issue(TRANSIENT_FIELDS["power"], "transient.power", sec.get("power"), "Specify only `power` OR `power_factor`.", line_map))
        if mf_pairs is not None and mff_pairs is not None:
            issues.append(_make_banana_or_invalid_issue(TRANSIENT_FIELDS["mass_flow"], "transient.mass_flow", sec.get("mass_flow"), "Specify only `mass_flow` OR `mass_flow_factor`.", line_map))
        if tin_pairs is not None and hin_pairs is not None:
            issues.append(_make_banana_or_invalid_issue(TRANSIENT_FIELDS["t_inlet"], "transient.t_inlet", sec.get("t_inlet"), "Specify only `t_inlet` OR `h_inlet`.", line_map))
        if sp_pairs is not None:
            has_spider = (
                mode == "core"
                and core_in is not None
                and core_in.upper_nozzle is not None
                and core_in.upper_nozzle.spider is not None
            )
            if not has_spider:
                issues.append(
                    _make_banana_or_invalid_issue(
                        TRANSIENT_FIELDS["spider_position"],
                        "transient.spider_position",
                        sec.get("spider_position"),
                        "`spider_position` requires `geometry.type: core` with `geometry.nozzles.upper.spider` configured.",
                        line_map,
                    )
                )

    return TransientInput(
        enabled=True if enabled is None else enabled,
        t_start=ts_v,
        t_end=te_v,
        dt=dt_v,
        dt_min=dmin_v,
        dt_max=dt_max,
        auto_substep=True if auto_sub is None else auto_sub,
        max_picard=20 if max_pic is None else max_pic,
        tol_t_clad=1.0e-4 if tol_tc is None else tol_tc,
        tol_q_wall=1.0e-6 if tol_qw is None else tol_qw,
        relax_q_wall=1.0 if rel_qw is None else rel_qw,
        relax_rho=0.7 if rel_rho is None else rel_rho,
        compressibility_stab=True if comp_stab is None else comp_stab,
        init_checkpoint=init_ckpt,
        interpolation=interp,
        power=pow_pairs,
        power_interpolation=pow_interp,
        power_factor=pf_pairs,
        power_factor_interpolation=pf_interp,
        power_3d_file=p3d_file,
        power_3d_interpolation=interp,
        mass_flow=mf_pairs,
        mass_flow_interpolation=mf_interp,
        mass_flow_factor=mff_pairs,
        mass_flow_factor_interpolation=mff_interp,
        t_inlet=tin_pairs,
        t_inlet_interpolation=tin_interp,
        h_inlet=hin_pairs,
        h_inlet_interpolation=hin_interp,
        pressure_out=pout_pairs,
        pressure_out_interpolation=pout_interp,
        spider_position=sp_pairs,
        spider_position_interpolation=sp_interp,
        kinetics=kin_in,
        decay_heat=dh_in,
    )


def _parse_and_validate_input(
    data: Any,
    *,
    line_map: Mapping[str, int],
    source_name: str | Path | None,
    base_dir: Path | None,
    source_path: Path | None,
) -> SimulationInput:
    # Empty root or 'banana' at the top of the file
    if data is None or is_banana_token(data):
        banana = is_banana_token(data)
        reason = (
            '"banana" query at file root — listing all accepted sections and the minimum required to run.'
            if banana
            else "Input file is empty — missing minimum required sections `geometry` and `operating`."
        )
        issue = InputIssue(
            path="",
            received=data,
            reason=reason,
            summary=ROOT_SPEC.summary,
            expected_lines=format_field_expectation(ROOT_SPEC),
            line=line_map.get(""),
            is_missing=(data is None),
            is_banana=banana,
        )
        raise InputValidationError(
            [issue],
            source_name=source_name,
            minimal_hint=minimal_yaml_snippet("bundle"),
            mode_hint="bundle",
        )

    if not isinstance(data, Mapping):
        issue = InputIssue(
            path="",
            received=data,
            reason=f"File root must be a YAML mapping (sections), but got `{type(data).__name__}`.",
            summary=ROOT_SPEC.summary,
            expected_lines=format_field_expectation(ROOT_SPEC),
            line=line_map.get(""),
        )
        raise InputValidationError(
            [issue],
            source_name=source_name,
            minimal_hint=minimal_yaml_snippet("bundle"),
            mode_hint="bundle",
        )

    issues: list[InputIssue] = []
    issues.extend(unknown_keys_issues(data, TOP_LEVEL_SCHEMA, "", line_map))

    # 0. Optional inheritance from a root-level preset YAML file (`preset: ...`)
    if "preset" in data and data["preset"] is not None:
        raw_top_preset = data["preset"]
        p_spec = TOP_LEVEL_SCHEMA["preset"]
        if is_banana_token(raw_top_preset):
            issues.append(_make_banana_or_invalid_issue(p_spec, "preset", raw_top_preset, "", line_map))
            raise InputValidationError(issues, source_name=source_name)
        if not isinstance(raw_top_preset, str):
            issues.append(
                _make_banana_or_invalid_issue(
                    p_spec,
                    "preset",
                    raw_top_preset,
                    f"`preset` must be the name of an official preset or a `.yaml` path, got `{type(raw_top_preset).__name__}`.",
                    line_map,
                )
            )
            raise InputValidationError(issues, source_name=source_name)

        resolved_top = resolve_example_path(raw_top_preset, base_dir=base_dir)
        if resolved_top is None:
            valid_top = list(list_example_choices_with_files().keys())
            issues.append(
                _make_banana_or_invalid_issue(
                    p_spec,
                    "preset",
                    raw_top_preset,
                    f"Base/example file {raw_top_preset!r} not found in `examples/` or as a `.yaml` path.",
                    line_map,
                    suggestion=suggest_closest(raw_top_preset.strip().lower(), valid_top),
                )
            )
            raise InputValidationError(issues, source_name=source_name)
        try:
            preset_doc, _ = load_base_input_mapping(str(resolved_top), base_dir=resolved_top.parent)
        except (FileNotFoundError, ValueError) as exc:
            issues.append(_make_banana_or_invalid_issue(p_spec, "preset", raw_top_preset, str(exc), line_map))
            raise InputValidationError(issues, source_name=source_name) from exc
        data = deep_merge_input_dicts(preset_doc, data)

    # 0b. Optional modular preset expansion (`assembly_preset`, `full_core_preset`, `coupling_preset`, `assembly_presets`)
    if any(k in data and data[k] is not None for k in ("assembly_preset", "full_core_preset", "coupling_preset", "assembly_presets")):
        try:
            from pysubchannel.config.resolver import resolve_input_mapping

            resolved_m = resolve_input_mapping(data, workdir=base_dir, base_dir=base_dir)
            data = resolved_m.merged_dict
        except Exception as exc:  # noqa: BLE001
            issues.append(
                InputIssue(
                    path="",
                    received=None,
                    reason=str(exc),
                    summary="Preset resolution and compatibility validation.",
                    expected_lines=(
                        "  • Ensure referenced preset IDs/paths exist and all multi-assembly dimensions match.",
                    ),
                )
            )
            raise InputValidationError(issues, source_name=source_name) from exc

    # 1. Case metadata
    default_name = source_path.stem if source_path is not None else "pysubchannel_case"
    case_sec = _extract_section(data, "case", TOP_LEVEL_SCHEMA["case"], "case", line_map, issues)
    if case_sec:
        cname = _validate_string(case_sec, "name", CASE_FIELDS["name"], "case.name", line_map, issues, default=default_name)
        cdesc = _validate_string(case_sec, "description", CASE_FIELDS["description"], "case.description", line_map, issues, default="")
        cver = _validate_int(case_sec, "schema_version", CASE_FIELDS["schema_version"], "case.schema_version", line_map, issues, default=1)
        cex = _validate_bool(case_sec, "is_example", CASE_FIELDS["is_example"], "case.is_example", line_map, issues, default=False)
        case_meta = CaseMetadata(
            name=default_name if not cname else cname,
            description="" if cdesc is None else cdesc,
            schema_version=1 if cver is None else cver,
            is_example=bool(cex),
        )
    else:
        case_meta = CaseMetadata(name=default_name)

    # 2. Geometry (determines mode: bundle / core / psbt)
    mode: Literal["bundle", "core", "psbt"] | None = None
    bundle_in: BundleGeometryInput | None = None
    core_in: CoreGeometryInput | None = None
    psbt_in: PSBTGeometryInput | None = None
    active_height: float | None = None
    rod_diameter: float | None = None

    raw_geom = data.get("geometry", None)
    if "geometry" not in data or raw_geom is None:
        issues.append(
            _make_missing_issue(
                TOP_LEVEL_SCHEMA["geometry"],
                "geometry",
                reason="Required section `geometry` was not provided.",
            )
        )
    elif is_banana_token(raw_geom) or not isinstance(raw_geom, Mapping):
        issues.append(
            _make_banana_or_invalid_issue(
                TOP_LEVEL_SCHEMA["geometry"],
                "geometry",
                raw_geom,
                "Section `geometry` must be a YAML mapping starting with `type: bundle | core | psbt`.",
                line_map,
            )
        )
    else:
        gtype = _validate_enum(
            raw_geom,
            "type",
            BUNDLE_GEOMETRY_FIELDS["type"],
            "geometry.type",
            line_map,
            issues,
            required=True,
        )
        if gtype == "bundle":
            mode = "bundle"
            issues.extend(unknown_keys_issues(raw_geom, BUNDLE_GEOMETRY_FIELDS, "geometry", line_map))
            bundle_in = _parse_bundle_geometry(raw_geom, "geometry", line_map, issues, base_dir=base_dir)
            if bundle_in is not None:
                active_height = bundle_in.height
                rod_diameter = bundle_in.rod_diameter
        elif gtype == "core":
            mode = "core"
            issues.extend(unknown_keys_issues(raw_geom, CORE_GEOMETRY_FIELDS, "geometry", line_map))
            core_in = _parse_core_geometry(raw_geom, line_map, issues, base_dir=base_dir)
            if core_in is not None:
                active_height = core_in.assembly.height
                rod_diameter = core_in.assembly.rod_diameter
        elif gtype == "psbt":
            mode = "psbt"
            issues.extend(unknown_keys_issues(raw_geom, PSBT_GEOMETRY_FIELDS, "geometry", line_map))
            psbt_in = _parse_psbt_geometry(raw_geom, line_map, issues)
            if psbt_in is not None:
                active_height = psbt_in.height or (3.658 if psbt_in.benchmark == "b5" else 1.555)
                rod_diameter = 9.50e-3 if psbt_in.benchmark == "b5" else None

    eff_mode: Literal["bundle", "core", "psbt"] = mode if mode is not None else "bundle"

    # 3. Remaining sections (always validated to report all errors at once)
    operating_in = _parse_operating(data, eff_mode, bundle_in, core_in, psbt_in, line_map, issues)
    grids_in = _parse_spacer_grids(data, active_height, line_map, issues, base_dir=base_dir)
    fluid_in = _parse_fluid(data, line_map, issues)
    fuel_in = _parse_fuel(data, eff_mode, psbt_in, rod_diameter, line_map, issues)
    solver_cfg = _parse_solver(data, eff_mode, line_map, issues)
    parallel_cfg, solver_cfg = _parse_parallel(data, solver_cfg, line_map, issues)
    limits_in = _parse_limits(data, line_map, issues)
    outputs_in = _parse_outputs(data, line_map, issues)
    transient_in = _parse_transient(data, eff_mode, core_in, line_map, issues, base_dir=base_dir)
    neutronics_in = _parse_neutronics(data, eff_mode, bundle_in, core_in, line_map, issues)
    coupling_in = _parse_coupling(data, line_map, issues)
    dakota_in = _parse_dakota(data, line_map, issues)

    ic_in: InitialConditionInput | None = None
    ic_sec = _extract_section(
        data,
        "initial_condition",
        TOP_LEVEL_SCHEMA["initial_condition"],
        "initial_condition",
        line_map,
        issues,
    )
    if ic_sec is not None:
        ic_en = _validate_bool(
            ic_sec,
            "enabled",
            INITIAL_CONDITION_FIELDS["enabled"],
            "initial_condition.enabled",
            line_map,
            issues,
            default=True,
        )
        ic_src = _validate_string(
            ic_sec,
            "source",
            INITIAL_CONDITION_FIELDS["source"],
            "initial_condition.source",
            line_map,
            issues,
            default=None,
        )
        ic_interp = _validate_bool(
            ic_sec,
            "allow_axial_interpolation",
            INITIAL_CONDITION_FIELDS["allow_axial_interpolation"],
            "initial_condition.allow_axial_interpolation",
            line_map,
            issues,
            default=True,
        )
        ic_reset = _validate_bool(
            ic_sec,
            "reset_time",
            INITIAL_CONDITION_FIELDS["reset_time"],
            "initial_condition.reset_time",
            line_map,
            issues,
            default=False,
        )
        if ic_en and not (ic_src and ic_src.strip()):
            issues.append(
                _make_missing_issue(
                    INITIAL_CONDITION_FIELDS["source"],
                    "initial_condition.source",
                    reason="`initial_condition.enabled: true` requires specifying `source` (`*_RES` folder or `checkpoint.npz`).",
                )
            )
        ic_in = InitialConditionInput(
            enabled=bool(ic_en),
            source=ic_src.strip() if ic_src else None,
            allow_axial_interpolation=bool(ic_interp),
            reset_time=bool(ic_reset),
        )

    if issues or mode is None or operating_in is None:
        has_missing = any(i.is_missing for i in issues)
        raise InputValidationError(
            issues,
            source_name=source_name,
            minimal_hint=minimal_yaml_snippet(eff_mode) if has_missing else None,
            mode_hint=eff_mode,
        )

    return SimulationInput(
        case=case_meta,
        mode=mode,
        operating=operating_in,
        bundle=bundle_in,
        core=core_in,
        psbt=psbt_in,
        spacer_grids=grids_in,
        fluid=fluid_in,
        fuel=fuel_in,
        solver=solver_cfg,
        parallel=parallel_cfg,
        limits=limits_in,
        outputs=outputs_in,
        transient=transient_in,
        neutronics=neutronics_in,
        coupling=coupling_in,
        initial_condition=ic_in,
        dakota=dakota_in,
        metadata=dict(data["metadata"]) if isinstance(data.get("metadata"), Mapping) else None,
        source_path=source_path,
        base_dir=base_dir,
    )


# ==================== CANONICAL SERIALIZATION (ROUND-TRIP) ====================


def _coord_key(c: tuple[int, ...]) -> str:
    return ",".join(str(x) for x in c)


def _bundle_to_dict(b: BundleGeometryInput, *, include_type: bool) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if include_type:
        out["type"] = "bundle"
    out.update(
        {
            "n_rods": b.n_rods,
            "pitch": b.pitch,
            "rod_diameter": b.rod_diameter,
            "height": b.height,
            "n_z": b.n_z,
            "boundary_condition": b.boundary_condition,
        }
    )
    if b.wall_distance is not None:
        out["wall_distance"] = b.wall_distance
    if b.include_wall_friction is not None:
        out["include_wall_friction"] = b.include_wall_friction
    if b.guide_tube_arrangement != "none":
        out["guide_tube_arrangement"] = b.guide_tube_arrangement
    if b.guide_tube_arrangement == "custom" and b.guide_tube_positions:
        out["guide_tube_positions"] = [list(p) for p in b.guide_tube_positions]
    if b.guide_tube_diameter is not None:
        out["guide_tube_diameter"] = b.guide_tube_diameter
    if b.control_rod_positions:
        out["control_rod_positions"] = [list(p) for p in b.control_rod_positions]
    if b.assembly_width is not None:
        out["assembly_width"] = b.assembly_width
    if (
        b.lower_nozzle_k > 0.0
        or b.lower_nozzle_blockage > 0.0
        or b.lower_nozzle_length > 0.0
        or b.upper_nozzle_k > 0.0
        or b.upper_nozzle_blockage > 0.0
        or b.upper_nozzle_length > 0.0
    ):
        out["nozzles"] = {
            "lower": {
                "k_base": b.lower_nozzle_k,
                "blockage_ratio": b.lower_nozzle_blockage,
                "length": b.lower_nozzle_length,
                "geometry_type": b.lower_nozzle_geometry_type,
            },
            "upper": {
                "k_base": b.upper_nozzle_k,
                "blockage_ratio": b.upper_nozzle_blockage,
                "length": b.upper_nozzle_length,
                "geometry_type": b.upper_nozzle_geometry_type,
            },
        }
    return out


def _simulation_input_to_dict(sim: SimulationInput) -> dict[str, Any]:
    case_d: dict[str, Any] = {
        "name": sim.case.name,
        "description": sim.case.description,
        "schema_version": sim.case.schema_version,
    }
    if sim.case.is_example:
        case_d["is_example"] = True
    doc: dict[str, Any] = {}
    if sim.metadata:
        doc["metadata"] = dict(sim.metadata)
    doc["case"] = case_d
    if sim.initial_condition is not None:
        ic = sim.initial_condition
        ic_d: dict[str, Any] = {
            "enabled": ic.enabled,
            "allow_axial_interpolation": ic.allow_axial_interpolation,
            "reset_time": ic.reset_time,
        }
        if ic.source is not None:
            ic_d["source"] = ic.source
        doc["initial_condition"] = ic_d

    if sim.mode == "bundle" and sim.bundle is not None:
        doc["geometry"] = _bundle_to_dict(sim.bundle, include_type=True)
    elif sim.mode == "core" and sim.core is not None:
        c = sim.core
        g: dict[str, Any] = {
            "type": "core",
            "name": c.name,
            "core_mask": ["".join("X" if cell else "." for cell in row) for row in c.core_mask],
            "n_z": c.n_z,
            "symmetry": c.symmetry,
            "default_fidelity": c.default_fidelity,
            "boundary_mode": c.boundary_mode,
            "include_baffle_wall_friction": c.include_baffle_wall_friction,
            "compute_divfree_swirl": c.compute_divfree_swirl,
        }
        g["assembly"] = _bundle_to_dict(c.assembly, include_type=False)
        if c.assembly_pitch is not None:
            g["assembly_pitch"] = c.assembly_pitch
        if c.zoom_assemblies:
            g["zoom_assemblies"] = [list(p) for p in c.zoom_assemblies]
        if c.assembly_fidelities:
            g["assembly_fidelities"] = {_coord_key(k): v for k, v in c.assembly_fidelities}
        if c.bypass is not None:
            byp_d: dict[str, Any] = {
                "enabled": c.bypass.enabled,
                "area_fraction": c.bypass.area_fraction,
                "dh": c.bypass.dh,
                "flow_fraction": c.bypass.flow_fraction,
                "gamma_heating_fraction": c.bypass.gamma_heating_fraction,
            }
            if c.bypass.area is not None:
                byp_d["area"] = c.bypass.area
            g["bypass"] = byp_d
        else:
            g["bypass"] = {"enabled": False}
        if c.lower_nozzle is not None or c.upper_nozzle is not None:
            noz_d: dict[str, Any] = {}
            if c.lower_nozzle is not None:
                ln = c.lower_nozzle
                ld: dict[str, Any] = {"k_base": ln.k_base, "blockage_ratio": ln.blockage_ratio}
                if ln.assembly_k_loss:
                    ld["assembly_k_loss"] = {_coord_key(k): v for k, v in ln.assembly_k_loss}
                if ln.assembly_blockage:
                    ld["assembly_blockage"] = {_coord_key(k): v for k, v in ln.assembly_blockage}
                if ln.subchannel_k_loss:
                    ld["subchannel_k_loss"] = {_coord_key(k): v for k, v in ln.subchannel_k_loss}
                if ln.subchannel_blockage:
                    ld["subchannel_blockage"] = {_coord_key(k): v for k, v in ln.subchannel_blockage}
                if ln.bypass_k_loss is not None:
                    ld["bypass_k_loss"] = ln.bypass_k_loss
                noz_d["lower"] = ld
            if c.upper_nozzle is not None:
                un = c.upper_nozzle
                ud: dict[str, Any] = {
                    "k_base": un.k_base,
                    "blockage_ratio": un.blockage_ratio,
                    "bypass_k_loss": un.bypass_k_loss,
                }
                if un.assembly_k_loss:
                    ud["assembly_k_loss"] = {_coord_key(k): v for k, v in un.assembly_k_loss}
                if un.assembly_blockage:
                    ud["assembly_blockage"] = {_coord_key(k): v for k, v in un.assembly_blockage}
                if un.subchannel_k_loss:
                    ud["subchannel_k_loss"] = {_coord_key(k): v for k, v in un.subchannel_k_loss}
                if un.subchannel_blockage:
                    ud["subchannel_blockage"] = {_coord_key(k): v for k, v in un.subchannel_blockage}
                if un.spider is not None:
                    sp = un.spider
                    ud["spider"] = {
                        "k_seated": sp.k_seated,
                        "blockage_seated": sp.blockage_seated,
                        "decay_fraction": sp.decay_fraction,
                        "spatial_mode": sp.spatial_mode,
                        "default_insertion": sp.default_insertion,
                        "insertions": {_coord_key(k): v for k, v in sp.insertions},
                    }
                noz_d["upper"] = ud
            g["nozzles"] = noz_d
        if c.assembly_types:
            types_d: dict[str, Any] = {}
            for at in c.assembly_types:
                td = _bundle_to_dict(at.assembly, include_type=False)
                if at.description:
                    td["description"] = at.description
                if at.lower_nozzle_k is not None:
                    td["lower_nozzle_k"] = at.lower_nozzle_k
                if at.lower_nozzle_blockage is not None:
                    td["lower_nozzle_blockage"] = at.lower_nozzle_blockage
                if at.upper_nozzle_k is not None:
                    td["upper_nozzle_k"] = at.upper_nozzle_k
                if at.upper_nozzle_blockage is not None:
                    td["upper_nozzle_blockage"] = at.upper_nozzle_blockage
                if at.rod_diameter_overrides:
                    td["rod_diameter_overrides"] = {
                        _coord_key(k): v for k, v in at.rod_diameter_overrides
                    }
                if at.rod_bowing_offsets:
                    td["rod_bowing_offsets"] = {
                        _coord_key(k): [dx, dy] for k, (dx, dy) in at.rod_bowing_offsets
                    }
                if at.local_blockages:
                    td["local_blockages"] = [
                        {
                            "z_center": blk.z_center,
                            "length": blk.length,
                            "blockage_ratio": blk.blockage_ratio,
                            **(
                                {"k_loss_override": blk.k_loss_override}
                                if blk.k_loss_override is not None
                                else {}
                            ),
                            **(
                                {"subchannels": [[sy, sx] for sy, sx in blk.subchannels]}
                                if blk.subchannels
                                else {}
                            ),
                            **({"description": blk.description} if blk.description else {}),
                        }
                        for blk in at.local_blockages
                    ]
                if at.spacer_grids is not None:
                    sg_t = at.spacer_grids
                    sg_td: dict[str, Any] = {
                        "preset": sg_t.preset,
                        "n_grids": sg_t.n_grids,
                        "spacing_mode": sg_t.spacing_mode,
                        "definition_mode": sg_t.definition_mode,
                        "decay_superposition": sg_t.decay_superposition,
                    }
                    if sg_t.loss_model_explicit or not sg_t.items:
                        sg_td["loss_model"] = sg_t.loss_model
                    if sg_t.vane_pattern_explicit or not sg_t.items:
                        sg_td["vane_pattern"] = sg_t.vane_pattern
                    if sg_t.bottom_end_distance is not None:
                        sg_td["bottom_end_distance"] = sg_t.bottom_end_distance
                    if sg_t.top_end_distance is not None:
                        sg_td["top_end_distance"] = sg_t.top_end_distance
                    if sg_t.grid_type is not None:
                        sg_td["grid_type"] = sg_t.grid_type
                    if sg_t.k_loss is not None:
                        sg_td["k_loss"] = sg_t.k_loss
                    if sg_t.items:
                        sg_td["items"] = [
                            {
                                "z_center": gr.z_center,
                                "strap_height": gr.strap_height,
                                "grid_type": gr.grid_type,
                                "loss_model": gr.loss_model,
                                "k_loss": gr.k_loss,
                                "blockage_ratio": gr.blockage_ratio,
                                "eps_strap": gr.eps_strap,
                                "eps_spring": gr.eps_spring,
                                "eps_vane": gr.eps_vane,
                                "cd_strap": gr.cd_strap,
                                "cd_spring": gr.cd_spring,
                                "cd_vane": gr.cd_vane,
                                "f_strap": gr.f_strap,
                                "vane_pattern": gr.vane_pattern,
                                "vane_angle_deg": gr.vane_angle_deg,
                                "delta_beta_mv": gr.delta_beta_mv,
                                "decay_length_mix_dh": gr.decay_length_mix_dh,
                                "vane_force_strength": gr.vane_force_strength,
                                "decay_length_vane_dh": gr.decay_length_vane_dh,
                                "tdc": gr.tdc,
                                "f_chf_override": gr.f_chf_override,
                                **(
                                    {"channel_type_factors": dict(gr.channel_type_factors)}
                                    if gr.channel_type_factors
                                    else {}
                                ),
                                **(
                                    {"per_channel_values": list(gr.per_channel_values)}
                                    if gr.per_channel_values is not None
                                    else {}
                                ),
                                **(
                                    {"vane_pattern_custom": list(gr.vane_pattern_custom)}
                                    if gr.vane_pattern_custom is not None
                                    else {}
                                ),
                            }
                            for gr in sg_t.items
                        ]
                    td["spacer_grids"] = sg_td
                if at.fuel is not None:
                    ft = at.fuel
                    ft_d: dict[str, Any] = {
                        "enabled": ft.enabled,
                        "h_gap": ft.h_gap,
                        "n_fuel_rings": ft.n_fuel_rings,
                        "n_clad_rings": ft.n_clad_rings,
                        "constant_k": ft.constant_k,
                        "k_fuel_const": ft.k_fuel_const,
                        "k_clad_const": ft.k_clad_const,
                        "fuel_material": ft.fuel_material,
                        "clad_material": ft.clad_material,
                    }
                    if ft.preset is not None:
                        ft_d["preset"] = ft.preset
                    if ft.fuel_porosity is not None:
                        ft_d["fuel_porosity"] = ft.fuel_porosity
                    if ft.materials_db is not None:
                        ft_d["materials_db"] = ft.materials_db
                    if ft.r_fuel is not None and (ft.rod_type != "heater_tube" or ft.r_fuel > 0.0):
                        ft_d["r_fuel"] = ft.r_fuel
                    if ft.r_clad_inner is not None:
                        ft_d["r_clad_inner"] = ft.r_clad_inner
                    if ft.r_clad_outer is not None:
                        ft_d["r_clad_outer"] = ft.r_clad_outer
                    td["fuel"] = ft_d
                types_d[at.name] = td
            g["assembly_types"] = types_d
        if c.assembly_type_map:
            g["assembly_type_overrides"] = {_coord_key(k): v for k, v in c.assembly_type_map}
        if c.thermal_bc.mode != "adiabatic":
            g["thermal_bc"] = {
                "mode": c.thermal_bc.mode,
                "loss_model": c.thermal_bc.loss_model,
                "u_ext_w_m2k": c.thermal_bc.u_ext_w_m2k,
                "t_amb_k": c.thermal_bc.t_amb_k,
                "q_flux_w_m2": c.thermal_bc.q_flux_w_m2,
                "total_loss_w": c.thermal_bc.total_loss_w,
                **({"loss_fraction": c.thermal_bc.loss_fraction} if c.thermal_bc.loss_fraction is not None else {}),
            }
        if c.total_axial_length is not None:
            g["total_axial_length"] = c.total_axial_length
        if c.axial_coupling_method != "conforming":
            g["axial_coupling_method"] = c.axial_coupling_method
        doc["geometry"] = g
    elif sim.mode == "psbt" and sim.psbt is not None:
        p = sim.psbt
        pg: dict[str, Any] = {
            "type": "psbt",
            "benchmark": p.benchmark,
            "n_z": p.n_z,
        }
        if p.run_id is not None:
            pg["run_id"] = p.run_id
        if p.height is not None:
            pg["height"] = p.height
        if p.benchmark == "b5":
            pg["k_mv"] = p.k_mv
            pg["k_nmv"] = p.k_nmv
            pg["k_simple"] = p.k_simple
        doc["geometry"] = pg

    # Operating
    op = sim.operating
    op_d: dict[str, Any] = {
        "pressure_out": op.pressure_out,
        "t_inlet": op.t_inlet,
    }
    if sim.mode == "bundle":
        if op.mass_flux is not None:
            op_d["mass_flux"] = op.mass_flux
        elif op.total_mass_flow is not None:
            op_d["total_mass_flow"] = op.total_mass_flow
        if op.q_rod_avg is not None:
            op_d["q_rod_avg"] = op.q_rod_avg
        elif op.total_power is not None:
            op_d["total_power"] = op.total_power
        op_d["axial_profile"] = op.axial_profile
        if abs(op.axial_sine_shift) > 0.0 or op.axial_profile == "sine":
            op_d["axial_sine_shift"] = op.axial_sine_shift
        if op.axial_poly_coeffs:
            op_d["axial_poly_coeffs"] = list(op.axial_poly_coeffs)
            op_d["axial_poly_coord"] = op.axial_poly_coord
        op_d["radial_profile"] = op.radial_profile
        op_d["hot_rod_factor"] = op.hot_rod_factor
        op_d["radial_peaking_factor"] = op.radial_peaking_factor
        if op.radial_power_map is not None:
            op_d["radial_power_map"] = [list(r) for r in op.radial_power_map]
            op_d["normalize_custom"] = op.normalize_custom
    elif sim.mode == "core":
        op_d["total_power"] = op.total_power
        op_d["total_mass_flow"] = op.total_mass_flow
        op_d["is_full_core_power"] = op.is_full_core_power
        op_d["is_full_core_flow"] = op.is_full_core_flow
        op_d["axial_profile"] = op.axial_profile
        if abs(op.axial_sine_shift) > 0.0 or op.axial_profile == "sine":
            op_d["axial_sine_shift"] = op.axial_sine_shift
        if op.axial_poly_coeffs:
            op_d["axial_poly_coeffs"] = list(op.axial_poly_coeffs)
            op_d["axial_poly_coord"] = op.axial_poly_coord
        op_d["radial_profile"] = op.radial_profile
        op_d["radial_peaking_factor"] = op.radial_peaking_factor
        op_d["intra_assembly_profile"] = op.intra_assembly_profile
        op_d["intra_peaking_factor"] = op.intra_peaking_factor
        if op.assembly_power_map is not None:
            op_d["assembly_power_map"] = {_coord_key(k): v for k, v in op.assembly_power_map}
        elif op.assembly_power_matrix is not None:
            op_d["assembly_power_map"] = [list(r) for r in op.assembly_power_matrix]
        if op.assembly_axial_profiles:
            op_d["assembly_axial_profiles"] = {
                _coord_key(k): list(v) for k, v in op.assembly_axial_profiles
            }
        if op.assembly_t_inlet:
            op_d["assembly_t_inlet"] = {_coord_key(k): v for k, v in op.assembly_t_inlet}
        if op.assembly_flow_factors:
            op_d["assembly_flow_factors"] = {_coord_key(k): v for k, v in op.assembly_flow_factors}
        if op.inlet_flow:
            op_d["inlet_flow"] = dict(op.inlet_flow)
    else:
        op_d["mass_flux"] = op.mass_flux
        op_d["total_power"] = op.total_power
    doc["operating"] = op_d

    # Spacer grids
    sg = sim.spacer_grids
    sg_d: dict[str, Any] = {
        "preset": sg.preset,
        "n_grids": sg.n_grids,
        "spacing_mode": sg.spacing_mode,
        "definition_mode": sg.definition_mode,
        "decay_superposition": sg.decay_superposition,
    }
    if sg.loss_model_explicit or (not sg.items and sg.preset == "none" and sg.n_grids > 0):
        sg_d["loss_model"] = sg.loss_model
    if sg.vane_pattern_explicit or (not sg.items and sg.preset == "none" and sg.n_grids > 0):
        sg_d["vane_pattern"] = sg.vane_pattern
    if sg.bottom_end_distance is not None:
        sg_d["bottom_end_distance"] = sg.bottom_end_distance
    if sg.top_end_distance is not None:
        sg_d["top_end_distance"] = sg.top_end_distance
    if sg.grid_type is not None:
        sg_d["grid_type"] = sg.grid_type
    if sg.k_loss is not None:
        sg_d["k_loss"] = sg.k_loss
    if sg.grids_db is not None:
        sg_d["grids_db"] = sg.grids_db
    for _ovr_k in (
        "template",
        "strap_thickness",
        "strap_height",
        "strap_shape",
        "spring_shape",
        "dimple_shape",
        "blockage_ratio",
        "eps_strap",
        "eps_spring",
        "eps_dimple",
        "eps_weld_up",
        "eps_weld_down",
        "eps_vane",
        "vane_angle_deg",
        "vane_blade_area",
        "vanes_per_subchannel",
        "vane_drag_type",
        "chun_oh_form_mode",
        "mixing_decay_model",
        "delta_beta_mv",
        "decay_length_mix_dh",
        "decay_length_vane_dh",
        "vane_decay_near_weight",
        "decay_length_vane_near_dh",
        "tdc",
    ):
        _ovr_v = getattr(sg, _ovr_k)
        if _ovr_v is not None:
            sg_d[_ovr_k] = _ovr_v
    if sg.items:
        sg_d["items"] = [
            {
                "z_center": g.z_center,
                "strap_height": g.strap_height,
                "grid_type": g.grid_type,
                "loss_model": g.loss_model,
                "k_loss": g.k_loss,
                "blockage_ratio": g.blockage_ratio,
                "eps_strap": g.eps_strap,
                "eps_spring": g.eps_spring,
                "eps_vane": g.eps_vane,
                "cd_strap": g.cd_strap,
                "cd_spring": g.cd_spring,
                "cd_vane": g.cd_vane,
                "f_strap": g.f_strap,
                "strap_shape": g.strap_shape,
                "spring_shape": g.spring_shape,
                "dimple_shape": g.dimple_shape,
                "eps_dimple": g.eps_dimple,
                "eps_weld_up": g.eps_weld_up,
                "eps_weld_down": g.eps_weld_down,
                "vanes_per_subchannel": g.vanes_per_subchannel,
                "vane_drag_type": g.vane_drag_type,
                "chun_oh_form_mode": g.chun_oh_form_mode,
                "vane_pattern": g.vane_pattern,
                "vane_angle_deg": g.vane_angle_deg,
                "delta_beta_mv": g.delta_beta_mv,
                "mixing_decay_model": g.mixing_decay_model,
                "decay_length_mix_dh": g.decay_length_mix_dh,
                "vane_force_strength": g.vane_force_strength,
                "decay_length_vane_dh": g.decay_length_vane_dh,
                "vane_decay_near_weight": g.vane_decay_near_weight,
                "decay_length_vane_near_dh": g.decay_length_vane_near_dh,
                "tdc": g.tdc,
                "f_chf_override": g.f_chf_override,
                **({"strap_thickness": g.strap_thickness} if g.strap_thickness is not None else {}),
                **({"wetted_area_ratio": g.wetted_area_ratio} if g.wetted_area_ratio is not None else {}),
                **({"vane_blade_area": g.vane_blade_area} if g.vane_blade_area is not None else {}),
                **({"cd_vane_override": g.cd_vane_override} if g.cd_vane_override is not None else {}),
                **({"template": g.template} if g.template is not None else {}),
                **({"grids_db": g.grids_db_path} if g.grids_db_path is not None else {}),
                **({"channel_type_factors": dict(g.channel_type_factors)} if g.channel_type_factors else {}),
                **({"per_channel_values": list(g.per_channel_values)} if g.per_channel_values is not None else {}),
                **({"vane_pattern_custom": list(g.vane_pattern_custom)} if g.vane_pattern_custom is not None else {}),
            }
            for g in sg.items
        ]
    doc["spacer_grids"] = sg_d

    # Fluid
    fl = sim.fluid
    fl_d: dict[str, Any] = {
        "coolant": fl.coolant,
        "source": fl.source,
        "constant_properties": fl.constant_properties,
        "n_p": fl.n_p,
        "n_h": fl.n_h,
    }
    if fl.cache_path is not None:
        fl_d["cache_path"] = fl.cache_path
    if fl.p_min is not None:
        fl_d["p_min"] = fl.p_min
    if fl.p_max is not None:
        fl_d["p_max"] = fl.p_max
    if fl.h_min is not None:
        fl_d["h_min"] = fl.h_min
    if fl.h_max is not None:
        fl_d["h_max"] = fl.h_max
    doc["fluid"] = fl_d

    # Fuel
    fu = sim.fuel
    fu_d: dict[str, Any] = {
        "enabled": fu.enabled,
        "h_gap": fu.h_gap,
        "n_fuel_rings": fu.n_fuel_rings,
        "n_clad_rings": fu.n_clad_rings,
        "constant_k": fu.constant_k,
        "k_fuel_const": fu.k_fuel_const,
        "k_clad_const": fu.k_clad_const,
        "fuel_material": fu.fuel_material,
        "clad_material": fu.clad_material,
    }
    if fu.preset is not None:
        fu_d["preset"] = fu.preset
    if fu.fuel_porosity is not None:
        fu_d["fuel_porosity"] = fu.fuel_porosity
    if fu.materials_db is not None:
        fu_d["materials_db"] = fu.materials_db
    if fu.r_fuel is not None and (fu.rod_type != "heater_tube" or fu.r_fuel > 0.0):
        fu_d["r_fuel"] = fu.r_fuel
    if fu.r_clad_inner is not None:
        fu_d["r_clad_inner"] = fu.r_clad_inner
    if fu.r_clad_outer is not None:
        fu_d["r_clad_outer"] = fu.r_clad_outer
    if fu.rod_type != "pwr_pellet":
        fu_d["rod_type"] = fu.rod_type
    if fu.insulator_material is not None:
        fu_d["insulator_material"] = fu.insulator_material
    if fu.n_insulator_rings > 0:
        fu_d["n_insulator_rings"] = fu.n_insulator_rings
    if fu.r_inner_insulator > 0.0:
        fu_d["r_inner_insulator"] = fu.r_inner_insulator
    if fu.wall_thickness_z is not None:
        fu_d["wall_thickness_z"] = list(fu.wall_thickness_z)
    if fu.burnup_j_kg > 0.0:
        fu_d["burnup"] = fu.burnup_j_kg
    doc["fuel"] = fu_d

    # Solver
    s = sim.solver
    doc["solver"] = {
        "max_outer_iter": s.max_outer_iter,
        "tol_pressure": s.tol_pressure,
        "tol_enthalpy": s.tol_enthalpy,
        "relax_axial_flow": s.relax_axial_flow,
        "relax_crossflow": s.relax_crossflow,
        "relax_pressure": s.relax_pressure,
        "beta_mixing": s.beta_mixing,
        "k_lateral": s.k_lateral,
        "f_turb_momentum": s.f_turb_momentum,
        "gravity": s.gravity,
        "friction_model": s.friction_model,
        "heat_transfer_model": s.heat_transfer_model,
        "boiling_htc_model": s.boiling_htc_model,
        "two_phase": s.two_phase,
        "void_model": s.void_model,
        "subcooled_boiling": s.subcooled_boiling,
        "subcooled_boiling_model": s.subcooled_boiling_model,
        "two_phase_friction_model": s.two_phase_friction_model,
        "two_phase_mixing_model": s.two_phase_mixing_model,
        "beus_theta_m": s.beus_theta_m,
        "void_drift_model": s.void_drift_model,
        "void_drift_km": s.void_drift_km,
        "chf_model": s.chf_model,
        "epri_cold_wall": s.epri_cold_wall,
        "epri_grid_factor": s.epri_grid_factor,
        "vane_crossflow_mode": s.vane_crossflow_mode,
        "inlet_bc_mode": s.inlet_bc_mode,
        "relax_inlet_flow": s.relax_inlet_flow,
        "linear_solver": s.linear_solver,
        "parallel": s.parallel,
        "direct_solver_max_unknowns": s.direct_solver_max_unknowns,
    }

    # Parallel (emit section whenever non-default)
    if sim.parallel != ParallelConfig():
        doc["parallel"] = sim.parallel.to_dict()

    # Limits
    lm = sim.limits
    doc["limits"] = {
        "dnbr_min": lm.dnbr_min,
        "t_fuel_centerline_max": lm.t_fuel_centerline_max,
        "t_clad_outer_max": lm.t_clad_outer_max,
        "delta_p_max": lm.delta_p_max,
        "max_void_limit": lm.max_void_limit,
        "max_velocity": lm.max_velocity,
    }

    # Outputs
    o = sim.outputs
    o_d: dict[str, Any] = {
        "directory": o.directory,
        "summary_json": o.summary_json,
        "outlet_csv": o.outlet_csv,
        "axial_csv": o.axial_csv,
        "vtk": o.vtk,
        "vtk_binary": o.vtk_binary,
        "vtk_fuel_rods": o.vtk_fuel_rods,
        "print_summary": o.print_summary,
    }
    if o.prefix is not None:
        o_d["prefix"] = o.prefix
    if not o.timeseries_csv:
        o_d["timeseries_csv"] = o.timeseries_csv
    if o.vtk_pvd:
        o_d["vtk_pvd"] = o.vtk_pvd
    if o.vtk_interval is not None:
        o_d["vtk_interval"] = o.vtk_interval
    if o.checkpoint_interval is not None:
        o_d["checkpoint_interval"] = o.checkpoint_interval
    doc["outputs"] = o_d

    if sim.transient is not None:
        tr = sim.transient
        tr_d: dict[str, Any] = {
            "enabled": tr.enabled,
            "t_start": tr.t_start,
            "t_end": tr.t_end,
            "dt": tr.dt,
            "dt_min": tr.dt_min,
            "auto_substep": tr.auto_substep,
            "max_picard": tr.max_picard,
            "tol_t_clad": tr.tol_t_clad,
            "tol_q_wall": tr.tol_q_wall,
            "relax_q_wall": tr.relax_q_wall,
            "relax_rho": tr.relax_rho,
            "compressibility_stab": tr.compressibility_stab,
            "interpolation": tr.interpolation,
        }
        if tr.dt_max is not None:
            tr_d["dt_max"] = tr.dt_max
        if tr.init_checkpoint is not None:
            tr_d["init_checkpoint"] = tr.init_checkpoint
        if tr.power_3d_file is not None:
            tr_d["power_3d_file"] = tr.power_3d_file
        for name, pairs, ip in (
            ("power", tr.power, tr.power_interpolation),
            ("power_factor", tr.power_factor, tr.power_factor_interpolation),
            ("mass_flow", tr.mass_flow, tr.mass_flow_interpolation),
            ("mass_flow_factor", tr.mass_flow_factor, tr.mass_flow_factor_interpolation),
            ("t_inlet", tr.t_inlet, tr.t_inlet_interpolation),
            ("h_inlet", tr.h_inlet, tr.h_inlet_interpolation),
            ("pressure_out", tr.pressure_out, tr.pressure_out_interpolation),
            ("spider_position", tr.spider_position, tr.spider_position_interpolation),
        ):
            if pairs is not None:
                pts = [[t, v] for t, v in pairs]
                tr_d[name] = pts if ip == tr.interpolation else {"points": pts, "interpolation": ip}
        if tr.kinetics.enabled or tr.kinetics.rho_ext is not None:
            k = tr.kinetics
            kd: dict[str, Any] = {
                "enabled": k.enabled,
                "preset": k.preset,
                "alpha_doppler": k.alpha_doppler,
                "alpha_moderator": k.alpha_moderator,
                "alpha_density": k.alpha_density,
            }
            if k.lambda_gen is not None:
                kd["lambda_gen"] = k.lambda_gen
            if k.rho_ext is not None:
                rpts = [[t, v] for t, v in k.rho_ext]
                kd["rho_ext"] = (
                    rpts
                    if k.rho_ext_interpolation == tr.interpolation
                    else {"points": rpts, "interpolation": k.rho_ext_interpolation}
                )
            tr_d["kinetics"] = kd
        if tr.decay_heat.enabled:
            dh = tr.decay_heat
            dhd: dict[str, Any] = {
                "enabled": dh.enabled,
                "preset": dh.preset,
                "operating_time_s": "inf" if math.isinf(dh.operating_time_s) else dh.operating_time_s,
                "safety_factor": dh.safety_factor,
                "include_actinides": dh.include_actinides,
            }
            if dh.capture_ratio is not None:
                dhd["capture_ratio"] = dh.capture_ratio
            tr_d["decay_heat"] = dhd
        doc["transient"] = tr_d

    if sim.neutronics is not None:
        doc["neutronics"] = _neutronics_to_dict(sim.neutronics)

    if sim.coupling is not None:
        cp = sim.coupling
        omc_doc: dict[str, Any] = {
            "driver": cp.openmc_driver,
            "run_immediately": cp.openmc_run_immediately,
            "run_mode": cp.openmc_run_mode,
            "docker_image": cp.openmc_docker_image,
            "doppler_formula": cp.openmc_doppler_formula,
            "convergence_mode": cp.openmc_convergence_mode,
            "tol_rms_t_cool_k": cp.openmc_tol_rms_t_cool_k,
            "plateau_enabled": cp.openmc_plateau_enabled,
            "plateau_window": cp.openmc_plateau_window,
            "bypass_fraction": cp.openmc_bypass_fraction,
            "keep_statepoints": cp.openmc_keep_statepoints,
            "max_iterations": cp.openmc_max_iterations,
            "tol_power": cp.openmc_tol_power,
            "tol_t_fuel_k": cp.openmc_tol_t_fuel_k,
            "tol_rho_kg_m3": cp.openmc_tol_rho_kg_m3,
            "tol_keff_pcm": cp.openmc_tol_keff_pcm,
            "use_mc_sigma": cp.openmc_use_mc_sigma,
            "mc_noise_rel": cp.openmc_mc_noise_rel,
            "working_dir": cp.openmc_working_dir,
        }
        if cp.openmc_backend is not None:
            omc_doc["backend"] = cp.openmc_backend
        doc["coupling"] = {
            "mode": cp.mode,
            "relaxation": {
                "scheme": cp.relaxation_scheme,
                "omega": cp.relaxation_omega,
                "omega_min": cp.relaxation_omega_min,
                "omega_max": cp.relaxation_omega_max,
                "robbins_monro_offset": cp.robbins_monro_offset,
            },
            "mapping": {
                "mode": cp.mapping_mode,
                "power_tol": cp.power_tol,
            },
            "uncertainty_gci": {
                "enabled": cp.gci_enabled,
                "mesh_levels": list(cp.gci_mesh_levels),
                "safety_factor": cp.gci_safety_factor,
                "mc_coverage_k": cp.gci_mc_coverage_k,
            },
            "openmc": omc_doc,
            "serpent": {
                "ifc_file": cp.serpent_ifc_file,
                "power_file": cp.serpent_power_file,
                "res_file": cp.serpent_res_file,
                "material_name": cp.serpent_material_name,
            },
            "precice": {
                "scenario": cp.precice_scenario,
                "config_file": cp.precice_config_file,
                "participant_name": cp.precice_participant_name,
                "cfd_inlet_mode": cp.precice_cfd_inlet_mode,
                "structural_mode": cp.precice_structural_mode,
                "time_window_size": cp.precice_time_window_size,
                "max_time": cp.precice_max_time,
            },
            "fmi": {
                "inlet_bc_type": cp.fmi_inlet_bc_type,
                "model_name": cp.fmi_model_name,
                "step_size": cp.fmi_step_size,
                "implicit_coupling": cp.fmi_implicit_coupling,
            },
        }

    if sim.dakota is not None:
        doc["dakota"] = copy.deepcopy(sim.dakota)

    return doc


def _parse_custom_composition(
    raw: Any,
    path_prefix: str,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
) -> NeutronicsCustomCompositionInput | None:
    if raw is None:
        return None
    if is_banana_token(raw) or not isinstance(raw, Mapping):
        issues.append(
            _make_banana_or_invalid_issue(
                NEUTRONICS_FUEL_MAT_FIELDS["custom_composition"],
                path_prefix,
                raw,
                f"Section `{path_prefix}` must be a YAML mapping.",
                line_map,
            )
        )
        return None
    issues.extend(unknown_keys_issues(raw, NEUTRONICS_CUSTOM_MATERIAL_FIELDS, path_prefix, line_map))
    dens = _validate_float(
        raw,
        "density",
        NEUTRONICS_CUSTOM_MATERIAL_FIELDS["density"],
        f"{path_prefix}.density",
        line_map,
        issues,
        default=None,
    )

    def _parse_pairs(key: str) -> tuple[tuple[str, float, str], ...]:
        val = raw.get(key)
        if val is None:
            return ()
        if not isinstance(val, Sequence) or isinstance(val, (str, bytes)):
            issues.append(
                _make_banana_or_invalid_issue(
                    NEUTRONICS_CUSTOM_MATERIAL_FIELDS[key],
                    f"{path_prefix}.{key}",
                    val,
                    f"`{path_prefix}.{key}` must be a list of [name, fraction, 'wo'|'ao'] entries.",
                    line_map,
                )
            )
            return ()
        out: list[tuple[str, float, str]] = []
        for idx, item in enumerate(val):
            if (
                not isinstance(item, Sequence)
                or isinstance(item, (str, bytes))
                or len(item) < 2
                or len(item) > 3
            ):
                issues.append(
                    _make_banana_or_invalid_issue(
                        NEUTRONICS_CUSTOM_MATERIAL_FIELDS[key],
                        f"{path_prefix}.{key}[{idx}]",
                        item,
                        "Each entry must be `[symbol_or_nuclide, fraction, 'wo'|'ao']`.",
                        line_map,
                    )
                )
                continue
            sym = str(item[0]).strip()
            try:
                frac = float(item[1])
            except (TypeError, ValueError):
                frac = -1.0
            unit = str(item[2]).strip().lower() if len(item) == 3 else "wo"
            if not sym or frac <= 0.0 or unit not in ("wo", "ao"):
                issues.append(
                    _make_banana_or_invalid_issue(
                        NEUTRONICS_CUSTOM_MATERIAL_FIELDS[key],
                        f"{path_prefix}.{key}[{idx}]",
                        item,
                        "Expected non-empty symbol, fraction > 0, and unit 'wo' or 'ao'.",
                        line_map,
                    )
                )
                continue
            out.append((sym, frac, unit))
        return tuple(out)

    elems = _parse_pairs("elements")
    nucs = _parse_pairs("nuclides")
    sab_raw = raw.get("s_alpha_beta")
    sab: tuple[str, ...] = ()
    if sab_raw is not None:
        if isinstance(sab_raw, str):
            sab = (sab_raw.strip(),) if sab_raw.strip() else ()
        elif isinstance(sab_raw, Sequence) and not isinstance(sab_raw, bytes):
            sab = tuple(str(x).strip() for x in sab_raw if str(x).strip())
        else:
            issues.append(
                _make_banana_or_invalid_issue(
                    NEUTRONICS_CUSTOM_MATERIAL_FIELDS["s_alpha_beta"],
                    f"{path_prefix}.s_alpha_beta",
                    sab_raw,
                    "Provide a string or list of S(α,β) table names.",
                    line_map,
                )
            )
    return NeutronicsCustomCompositionInput(
        density=dens,
        elements=elems,
        nuclides=nucs,
        s_alpha_beta=sab,
    )


def _parse_neutronics(
    root: Mapping[str, Any],
    mode: str,
    bundle: BundleGeometryInput | None,
    core: CoreGeometryInput | None,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
) -> NeutronicsInput | None:
    if "neutronics" not in root or root["neutronics"] is None:
        return None
    raw = root["neutronics"]
    if is_banana_token(raw):
        issues.append(
            _make_banana_or_invalid_issue(
                TOP_LEVEL_SCHEMA["neutronics"],
                "neutronics",
                raw,
                "'banana' query for section `neutronics`.",
                line_map,
            )
        )
        return None
    if not isinstance(raw, Mapping):
        issues.append(
            _make_banana_or_invalid_issue(
                TOP_LEVEL_SCHEMA["neutronics"],
                "neutronics",
                raw,
                "Section `neutronics` must be a YAML mapping.",
                line_map,
            )
        )
        return None

    issues.extend(unknown_keys_issues(raw, NEUTRONICS_FIELDS, "neutronics", line_map))

    def _sub(sec_key: str, fields_map: Mapping[str, FieldSpec]) -> Mapping[str, Any]:
        val = raw.get(sec_key)
        if val is None:
            return {}
        if is_banana_token(val) or not isinstance(val, Mapping):
            issues.append(
                _make_banana_or_invalid_issue(
                    NEUTRONICS_FIELDS[sec_key],
                    f"neutronics.{sec_key}",
                    val,
                    f"'banana' query or invalid type in `neutronics.{sec_key}`.",
                    line_map,
                )
            )
            return {}
        issues.extend(unknown_keys_issues(val, fields_map, f"neutronics.{sec_key}", line_map))
        return val

    xs_path = _validate_string(
        raw, "cross_sections", NEUTRONICS_FIELDS["cross_sections"], "neutronics.cross_sections", line_map, issues, default=None
    )
    batches = _validate_int(
        raw, "batches", NEUTRONICS_FIELDS["batches"], "neutronics.batches", line_map, issues, default=100
    ) or 100
    inactive = _validate_int(
        raw, "inactive", NEUTRONICS_FIELDS["inactive"], "neutronics.inactive", line_map, issues, default=20
    ) or 20
    particles = _validate_int(
        raw, "particles", NEUTRONICS_FIELDS["particles"], "neutronics.particles", line_map, issues, default=10000
    ) or 10000
    if inactive >= batches:
        issues.append(
            _make_banana_or_invalid_issue(
                NEUTRONICS_FIELDS["inactive"],
                "neutronics.inactive",
                inactive,
                f"inactive ({inactive}) must be strictly less than batches ({batches}).",
                line_map,
            )
        )
    seed = _validate_int(
        raw, "seed", NEUTRONICS_FIELDS["seed"], "neutronics.seed", line_map, issues, default=None
    )
    threads = _validate_int(
        raw, "threads", NEUTRONICS_FIELDS["threads"], "neutronics.threads", line_map, issues, default=None
    )
    default_sym = core.symmetry if (mode == "core" and core is not None) else "full"
    explicit_sym = "symmetry" in raw and raw["symmetry"] is not None
    symmetry = _validate_enum(
        raw, "symmetry", NEUTRONICS_FIELDS["symmetry"], "neutronics.symmetry", line_map, issues, default=default_sym
    ) or default_sym
    if mode == "core" and core is not None and explicit_sym and symmetry != core.symmetry:
        issues.append(
            _make_banana_or_invalid_issue(
                NEUTRONICS_FIELDS["symmetry"],
                "neutronics.symmetry",
                symmetry,
                f"In core mode, `neutronics.symmetry` ('{symmetry}') must match `geometry.symmetry` ('{core.symmetry}').",
                line_map,
            )
        )
    if symmetry == "quarter" and mode == "bundle" and bundle is not None and bundle.n_rods % 2 == 0:
        issues.append(
            _make_banana_or_invalid_issue(
                NEUTRONICS_FIELDS["symmetry"],
                "neutronics.symmetry",
                symmetry,
                f"Quarter symmetry requires odd `geometry.n_rods`, got {bundle.n_rods}.",
                line_map,
            )
        )
    axial_mesh = _validate_enum(
        raw, "axial_mesh", NEUTRONICS_FIELDS["axial_mesh"], "neutronics.axial_mesh", line_map, issues, default="match_th"
    ) or "match_th"
    n_axial = _validate_int(
        raw, "n_axial", NEUTRONICS_FIELDS["n_axial"], "neutronics.n_axial", line_map, issues, default=None
    )
    temp_method = _validate_enum(
        raw, "temperature_method", NEUTRONICS_FIELDS["temperature_method"], "neutronics.temperature_method", line_map, issues, default="interpolation"
    ) or "interpolation"
    temp_range: tuple[float, float] = (300.0, 2500.0)
    if "temperature_range" in raw and raw["temperature_range"] is not None:
        tr_raw = raw["temperature_range"]
        if (
            is_banana_token(tr_raw)
            or not isinstance(tr_raw, Sequence)
            or isinstance(tr_raw, (str, bytes))
            or len(tr_raw) != 2
        ):
            issues.append(
                _make_banana_or_invalid_issue(
                    NEUTRONICS_FIELDS["temperature_range"],
                    "neutronics.temperature_range",
                    tr_raw,
                    "Expected `[t_min_k, t_max_k]`.",
                    line_map,
                )
            )
        else:
            t0, e0 = parse_quantity(tr_raw[0], "temperature")
            t1, e1 = parse_quantity(tr_raw[1], "temperature")
            if t0 is None or t1 is None or t0 >= t1:
                issues.append(
                    _make_banana_or_invalid_issue(
                        NEUTRONICS_FIELDS["temperature_range"],
                        "neutronics.temperature_range",
                        tr_raw,
                        e0 or e1 or "t_min_k must be strictly less than t_max_k.",
                        line_map,
                    )
                )
            else:
                temp_range = (float(t0), float(t1))
    temp_tol = _validate_float(
        raw, "temperature_tolerance", NEUTRONICS_FIELDS["temperature_tolerance"], "neutronics.temperature_tolerance", line_map, issues, default=1000.0
    ) or 1000.0
    ent_en = _validate_bool(
        raw, "entropy_mesh_enabled", NEUTRONICS_FIELDS["entropy_mesh_enabled"], "neutronics.entropy_mesh_enabled", line_map, issues, default=True
    )
    ent_dim: tuple[int, int, int] | None = None
    if "entropy_mesh_dimension" in raw and raw["entropy_mesh_dimension"] is not None:
        ed_raw = raw["entropy_mesh_dimension"]
        if (
            not isinstance(ed_raw, Sequence)
            or isinstance(ed_raw, (str, bytes))
            or len(ed_raw) != 3
            or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in ed_raw)
        ):
            issues.append(
                _make_banana_or_invalid_issue(
                    NEUTRONICS_FIELDS["entropy_mesh_dimension"],
                    "neutronics.entropy_mesh_dimension",
                    ed_raw,
                    "Expected `[nx, ny, nz]` integers >= 1.",
                    line_map,
                )
            )
        else:
            ent_dim = (int(ed_raw[0]), int(ed_raw[1]), int(ed_raw[2]))

    # Boundary conditions (core mode defaults to vacuum outer faces + reflective quarter symmetry axes)
    bc_m = _sub("boundary_conditions", NEUTRONICS_BC_FIELDS)
    radial_bc = _validate_enum(
        bc_m, "radial", NEUTRONICS_BC_FIELDS["radial"], "neutronics.boundary_conditions.radial", line_map, issues, default=None
    )
    if mode == "core":
        def_xmin = radial_bc or ("reflective" if symmetry == "quarter" else "vacuum")
        def_ymin = radial_bc or ("reflective" if symmetry == "quarter" else "vacuum")
        def_xmax = radial_bc or "vacuum"
        def_ymax = radial_bc or "vacuum"
    else:
        r_def = radial_bc or "reflective"
        def_xmin = def_xmax = def_ymin = def_ymax = r_def
    bc_in = NeutronicsBoundaryConditionsInput(
        x_min=_validate_enum(bc_m, "x_min", NEUTRONICS_BC_FIELDS["x_min"], "neutronics.boundary_conditions.x_min", line_map, issues, default=def_xmin) or def_xmin,
        x_max=_validate_enum(bc_m, "x_max", NEUTRONICS_BC_FIELDS["x_max"], "neutronics.boundary_conditions.x_max", line_map, issues, default=def_xmax) or def_xmax,
        y_min=_validate_enum(bc_m, "y_min", NEUTRONICS_BC_FIELDS["y_min"], "neutronics.boundary_conditions.y_min", line_map, issues, default=def_ymin) or def_ymin,
        y_max=_validate_enum(bc_m, "y_max", NEUTRONICS_BC_FIELDS["y_max"], "neutronics.boundary_conditions.y_max", line_map, issues, default=def_ymax) or def_ymax,
        z_min=_validate_enum(bc_m, "z_min", NEUTRONICS_BC_FIELDS["z_min"], "neutronics.boundary_conditions.z_min", line_map, issues, default="vacuum") or "vacuum",
        z_max=_validate_enum(bc_m, "z_max", NEUTRONICS_BC_FIELDS["z_max"], "neutronics.boundary_conditions.z_max", line_map, issues, default="vacuum") or "vacuum",
    )

    # Materials
    mat_m = _sub("materials", NEUTRONICS_MATERIALS_FIELDS)
    fuel_m_raw = mat_m.get("fuel")
    fuel_m: Mapping[str, Any] = fuel_m_raw if isinstance(fuel_m_raw, Mapping) else {}
    if fuel_m_raw is not None and not isinstance(fuel_m_raw, Mapping):
        issues.append(
            _make_banana_or_invalid_issue(
                NEUTRONICS_MATERIALS_FIELDS["fuel"], "neutronics.materials.fuel", fuel_m_raw, "Must be a YAML mapping.", line_map
            )
        )
    elif fuel_m:
        issues.extend(unknown_keys_issues(fuel_m, NEUTRONICS_FUEL_MAT_FIELDS, "neutronics.materials.fuel", line_map))

    enr_wt = _validate_float(
        fuel_m, "enrichment_wt", NEUTRONICS_FUEL_MAT_FIELDS["enrichment_wt"], "neutronics.materials.fuel.enrichment_wt", line_map, issues, default=3.1
    ) or 3.1
    pin_enr_map: tuple[tuple[float, ...], ...] | None = None
    if "pin_enrichment_map" in fuel_m and fuel_m["pin_enrichment_map"] is not None:
        pm_raw = fuel_m["pin_enrichment_map"]
        if not isinstance(pm_raw, Sequence) or isinstance(pm_raw, (str, bytes)) or not pm_raw:
            issues.append(
                _make_banana_or_invalid_issue(
                    NEUTRONICS_FUEL_MAT_FIELDS["pin_enrichment_map"],
                    "neutronics.materials.fuel.pin_enrichment_map",
                    pm_raw,
                    "Expected a square N×N matrix of U-235 wt% values.",
                    line_map,
                )
            )
        else:
            rows_f: list[tuple[float, ...]] = []
            expected_n = bundle.n_rods if (mode == "bundle" and bundle is not None) else len(pm_raw)
            ok_shape = len(pm_raw) == expected_n
            for r_idx, row in enumerate(pm_raw):
                if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != expected_n:
                    ok_shape = False
                    break
                rvals: list[float] = []
                for c_idx, cell in enumerate(row):
                    if cell is None:
                        rvals.append(0.0)
                    elif isinstance(cell, bool):
                        ok_shape = False
                        break
                    else:
                        fv = float(cell)
                        if not (0.0 <= fv < 100.0):
                            issues.append(
                                _make_banana_or_invalid_issue(
                                    NEUTRONICS_FUEL_MAT_FIELDS["pin_enrichment_map"],
                                    f"neutronics.materials.fuel.pin_enrichment_map[{r_idx}][{c_idx}]",
                                    cell,
                                    "Enrichment must be in [0, 100) wt%.",
                                    line_map,
                                )
                            )
                        rvals.append(fv)
                rows_f.append(tuple(rvals))
            if not ok_shape:
                issues.append(
                    _make_banana_or_invalid_issue(
                        NEUTRONICS_FUEL_MAT_FIELDS["pin_enrichment_map"],
                        "neutronics.materials.fuel.pin_enrichment_map",
                        pm_raw,
                        f"pin_enrichment_map must be {expected_n}×{expected_n} matching geometry.n_rods.",
                        line_map,
                    )
                )
            else:
                pin_enr_map = tuple(rows_f)

    pin_types_tuple: tuple[tuple[str, dict[str, Any]], ...] = ()
    if isinstance(fuel_m.get("pin_types"), Mapping):
        pin_types_tuple = tuple(
            (str(k), dict(v) if isinstance(v, Mapping) else {})
            for k, v in fuel_m["pin_types"].items()
        )
    pin_map_tuple: tuple[tuple[str, ...], ...] | None = None
    if "pin_map" in fuel_m and fuel_m["pin_map"] is not None:
        pm_s = fuel_m["pin_map"]
        expected_n = bundle.n_rods if (mode == "bundle" and bundle is not None) else (len(pm_s) if isinstance(pm_s, Sequence) else 0)
        if (
            not isinstance(pm_s, Sequence)
            or isinstance(pm_s, (str, bytes))
            or len(pm_s) != expected_n
            or any(not isinstance(r, Sequence) or isinstance(r, (str, bytes)) or len(r) != expected_n for r in pm_s)
        ):
            issues.append(
                _make_banana_or_invalid_issue(
                    NEUTRONICS_FUEL_MAT_FIELDS["pin_map"],
                    "neutronics.materials.fuel.pin_map",
                    pm_s,
                    f"pin_map must be a {expected_n}×{expected_n} matrix of pin type names.",
                    line_map,
                )
            )
        else:
            pin_map_tuple = tuple(tuple(str(c).strip() for c in r) for r in pm_s)

    # Core-mode fuel enrichment maps
    assy_enr_map: tuple[tuple[tuple[int, int], float], ...] | None = None
    assy_enr_matrix: tuple[tuple[float, ...], ...] | None = None
    if "assembly_enrichment_map" in fuel_m and fuel_m["assembly_enrichment_map"] is not None:
        aem_raw = fuel_m["assembly_enrichment_map"]
        if isinstance(aem_raw, Mapping):
            parsed_m = _validate_coord_float_map(
                fuel_m,
                "assembly_enrichment_map",
                NEUTRONICS_FUEL_MAT_FIELDS["assembly_enrichment_map"],
                "neutronics.materials.fuel.assembly_enrichment_map",
                line_map,
                issues,
                arity=2,
                min_val=0.0,
                max_val=99.99,
            )
            assy_enr_map = tuple(((int(c[0]), int(c[1])), float(v)) for c, v in parsed_m)
        elif isinstance(aem_raw, Sequence) and not isinstance(aem_raw, (str, bytes)) and len(aem_raw) > 0:
            exp_ny = len(core.core_mask) if (mode == "core" and core is not None and core.core_mask) else len(aem_raw)
            exp_nx = len(core.core_mask[0]) if (mode == "core" and core is not None and core.core_mask) else (len(aem_raw[0]) if isinstance(aem_raw[0], Sequence) else 0)
            ok_mat = len(aem_raw) == exp_ny
            rows_a: list[tuple[float, ...]] = []
            for r_idx, row in enumerate(aem_raw):
                if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != exp_nx:
                    ok_mat = False
                    break
                rv: list[float] = []
                for c_idx, cell in enumerate(row):
                    if cell is None:
                        rv.append(0.0)
                    elif isinstance(cell, bool) or not isinstance(cell, (int, float)):
                        ok_mat = False
                        break
                    else:
                        fv = float(cell)
                        if not (0.0 <= fv < 100.0):
                            issues.append(
                                _make_banana_or_invalid_issue(
                                    NEUTRONICS_FUEL_MAT_FIELDS["assembly_enrichment_map"],
                                    f"neutronics.materials.fuel.assembly_enrichment_map[{r_idx}][{c_idx}]",
                                    cell,
                                    "Assembly enrichment must be in [0, 100) wt%.",
                                    line_map,
                                )
                            )
                        rv.append(fv)
                rows_a.append(tuple(rv))
            if not ok_mat:
                issues.append(
                    _make_banana_or_invalid_issue(
                        NEUTRONICS_FUEL_MAT_FIELDS["assembly_enrichment_map"],
                        "neutronics.materials.fuel.assembly_enrichment_map",
                        aem_raw,
                        f"Expected {exp_ny}×{exp_nx} matrix matching `geometry.core_mask` or a dict {{'ay,ax': wt%}}.",
                        line_map,
                    )
                )
            else:
                assy_enr_matrix = tuple(rows_a)
        else:
            issues.append(
                _make_banana_or_invalid_issue(
                    NEUTRONICS_FUEL_MAT_FIELDS["assembly_enrichment_map"],
                    "neutronics.materials.fuel.assembly_enrichment_map",
                    aem_raw,
                    "Expected a 2D matrix matching `core_mask` or a mapping `{'ay,ax': wt%}`.",
                    line_map,
                )
            )

    valid_core_types = {"default"} | ({t.name for t in core.assembly_types} if (mode == "core" and core is not None) else set())
    assy_type_enr: list[tuple[str, float]] = []
    if "assembly_type_enrichments" in fuel_m and fuel_m["assembly_type_enrichments"] is not None:
        ate_raw = fuel_m["assembly_type_enrichments"]
        if not isinstance(ate_raw, Mapping):
            issues.append(
                _make_banana_or_invalid_issue(
                    NEUTRONICS_FUEL_MAT_FIELDS["assembly_type_enrichments"],
                    "neutronics.materials.fuel.assembly_type_enrichments",
                    ate_raw,
                    "Expected mapping `{type_name: enrichment_wt}`.",
                    line_map,
                )
            )
        else:
            for tname, val in ate_raw.items():
                tk = str(tname).strip()
                if mode == "core" and core is not None and tk not in valid_core_types:
                    issues.append(
                        _make_banana_or_invalid_issue(
                            NEUTRONICS_FUEL_MAT_FIELDS["assembly_type_enrichments"],
                            f"neutronics.materials.fuel.assembly_type_enrichments.{tk}",
                            tk,
                            f"Unknown assembly type '{tk}'. Valid types: {sorted(valid_core_types)}.",
                            line_map,
                        )
                    )
                elif isinstance(val, bool) or not isinstance(val, (int, float)) or not (0.0 < float(val) < 100.0):
                    issues.append(
                        _make_banana_or_invalid_issue(
                            NEUTRONICS_FUEL_MAT_FIELDS["assembly_type_enrichments"],
                            f"neutronics.materials.fuel.assembly_type_enrichments.{tk}",
                            val,
                            "Enrichment must be a float in (0, 100) wt%.",
                            line_map,
                        )
                    )
                else:
                    assy_type_enr.append((tk, float(val)))

    assy_pin_enr_maps: list[tuple[str, tuple[tuple[float, ...], ...]]] = []
    if "assembly_pin_enrichment_maps" in fuel_m and fuel_m["assembly_pin_enrichment_maps"] is not None:
        apem_raw = fuel_m["assembly_pin_enrichment_maps"]
        if not isinstance(apem_raw, Mapping):
            issues.append(
                _make_banana_or_invalid_issue(
                    NEUTRONICS_FUEL_MAT_FIELDS["assembly_pin_enrichment_maps"],
                    "neutronics.materials.fuel.assembly_pin_enrichment_maps",
                    apem_raw,
                    "Expected mapping `{type_name: N×N matrix}`.",
                    line_map,
                )
            )
        else:
            type_n_rods: dict[str, int] = {}
            if mode == "core" and core is not None:
                type_n_rods["default"] = core.assembly.n_rods
                for ct in core.assembly_types:
                    type_n_rods[ct.name] = ct.assembly.n_rods
            for tname, mat_raw in apem_raw.items():
                tk = str(tname).strip()
                if mode == "core" and core is not None and tk not in valid_core_types:
                    issues.append(
                        _make_banana_or_invalid_issue(
                            NEUTRONICS_FUEL_MAT_FIELDS["assembly_pin_enrichment_maps"],
                            f"neutronics.materials.fuel.assembly_pin_enrichment_maps.{tk}",
                            tk,
                            f"Unknown assembly type '{tk}'. Valid types: {sorted(valid_core_types)}.",
                            line_map,
                        )
                    )
                    continue
                exp_nr = type_n_rods.get(tk, len(mat_raw) if isinstance(mat_raw, Sequence) else 0)
                if (
                    not isinstance(mat_raw, Sequence)
                    or isinstance(mat_raw, (str, bytes))
                    or len(mat_raw) != exp_nr
                    or any(not isinstance(r, Sequence) or isinstance(r, (str, bytes)) or len(r) != exp_nr for r in mat_raw)
                ):
                    issues.append(
                        _make_banana_or_invalid_issue(
                            NEUTRONICS_FUEL_MAT_FIELDS["assembly_pin_enrichment_maps"],
                            f"neutronics.materials.fuel.assembly_pin_enrichment_maps.{tk}",
                            mat_raw,
                            f"Expected {exp_nr}×{exp_nr} matrix matching type '{tk}' n_rods.",
                            line_map,
                        )
                    )
                else:
                    assy_pin_enr_maps.append(
                        (tk, tuple(tuple(0.0 if c is None else float(c) for c in r) for r in mat_raw))
                    )

    fuel_mat_in = NeutronicsFuelMaterialInput(
        enrichment_wt=float(enr_wt),
        pin_enrichment_map=pin_enr_map,
        pin_types=pin_types_tuple,
        pin_map=pin_map_tuple,
        assembly_enrichment_map=assy_enr_map,
        assembly_enrichment_matrix=assy_enr_matrix,
        assembly_type_enrichments=tuple(assy_type_enr),
        assembly_pin_enrichment_maps=tuple(assy_pin_enr_maps),
        density=_validate_float(fuel_m, "density", NEUTRONICS_FUEL_MAT_FIELDS["density"], "neutronics.materials.fuel.density", line_map, issues, default=None),
        u234_to_u235=_validate_float(fuel_m, "u234_to_u235", NEUTRONICS_FUEL_MAT_FIELDS["u234_to_u235"], "neutronics.materials.fuel.u234_to_u235", line_map, issues, default=None),
        u236_to_u235=_validate_float(fuel_m, "u236_to_u235", NEUTRONICS_FUEL_MAT_FIELDS["u236_to_u235"], "neutronics.materials.fuel.u236_to_u235", line_map, issues, default=None),
        custom_composition=_parse_custom_composition(fuel_m.get("custom_composition"), "neutronics.materials.fuel.custom_composition", line_map, issues),
    )

    cool_m_raw = mat_m.get("coolant")
    cool_m: Mapping[str, Any] = cool_m_raw if isinstance(cool_m_raw, Mapping) else {}
    if cool_m_raw is not None and not isinstance(cool_m_raw, Mapping):
        issues.append(
            _make_banana_or_invalid_issue(
                NEUTRONICS_MATERIALS_FIELDS["coolant"], "neutronics.materials.coolant", cool_m_raw, "Must be a YAML mapping.", line_map
            )
        )
    elif cool_m:
        issues.extend(unknown_keys_issues(cool_m, NEUTRONICS_COOLANT_MAT_FIELDS, "neutronics.materials.coolant", line_map))

    sab_val = _validate_string(
        cool_m, "s_alpha_beta", NEUTRONICS_COOLANT_MAT_FIELDS["s_alpha_beta"], "neutronics.materials.coolant.s_alpha_beta", line_map, issues, default="c_H_in_H2O"
    )
    if sab_val is not None and sab_val.lower() in ("none", ""):
        sab_val = None
    cool_mat_in = NeutronicsCoolantMaterialInput(
        boron_ppm=float(_validate_float(cool_m, "boron_ppm", NEUTRONICS_COOLANT_MAT_FIELDS["boron_ppm"], "neutronics.materials.coolant.boron_ppm", line_map, issues, default=1000.0) or 0.0),
        s_alpha_beta=sab_val,
        b10_atom_fraction=float(_validate_float(cool_m, "b10_atom_fraction", NEUTRONICS_COOLANT_MAT_FIELDS["b10_atom_fraction"], "neutronics.materials.coolant.b10_atom_fraction", line_map, issues, default=0.199) or 0.199),
        custom_composition=_parse_custom_composition(cool_m.get("custom_composition"), "neutronics.materials.coolant.custom_composition", line_map, issues),
    )

    overrides_list: list[tuple[str, NeutronicsCustomCompositionInput]] = []
    if isinstance(mat_m.get("overrides"), Mapping):
        for role, spec_r in mat_m["overrides"].items():
            parsed_ov = _parse_custom_composition(
                spec_r, f"neutronics.materials.overrides.{role}", line_map, issues
            )
            if parsed_ov is not None:
                overrides_list.append((str(role).strip().lower(), parsed_ov))

    mats_in = NeutronicsMaterialsInput(
        fuel=fuel_mat_in,
        coolant=cool_mat_in,
        cladding=_validate_string(mat_m, "cladding", NEUTRONICS_MATERIALS_FIELDS["cladding"], "neutronics.materials.cladding", line_map, issues, default=None),
        gap=_validate_string(mat_m, "gap", NEUTRONICS_MATERIALS_FIELDS["gap"], "neutronics.materials.gap", line_map, issues, default="helium") or "helium",
        gap_density=_validate_float(mat_m, "gap_density", NEUTRONICS_MATERIALS_FIELDS["gap_density"], "neutronics.materials.gap_density", line_map, issues, default=None),
        guide_tube=_validate_string(mat_m, "guide_tube", NEUTRONICS_MATERIALS_FIELDS["guide_tube"], "neutronics.materials.guide_tube", line_map, issues, default=None),
        instrument_tube=_validate_string(mat_m, "instrument_tube", NEUTRONICS_MATERIALS_FIELDS["instrument_tube"], "neutronics.materials.instrument_tube", line_map, issues, default=None),
        spacer_grid_default=_validate_string(mat_m, "spacer_grid_default", NEUTRONICS_MATERIALS_FIELDS["spacer_grid_default"], "neutronics.materials.spacer_grid_default", line_map, issues, default="zircaloy_4") or "zircaloy_4",
        spacer_grid_end=_validate_string(mat_m, "spacer_grid_end", NEUTRONICS_MATERIALS_FIELDS["spacer_grid_end"], "neutronics.materials.spacer_grid_end", line_map, issues, default="inconel_718") or "inconel_718",
        nozzle=_validate_string(mat_m, "nozzle", NEUTRONICS_MATERIALS_FIELDS["nozzle"], "neutronics.materials.nozzle", line_map, issues, default="ss304") or "ss304",
        core_plate=_validate_string(mat_m, "core_plate", NEUTRONICS_MATERIALS_FIELDS["core_plate"], "neutronics.materials.core_plate", line_map, issues, default="ss304") or "ss304",
        overrides=tuple(overrides_list),
        t_fuel_init=_validate_float(mat_m, "t_fuel_init", NEUTRONICS_MATERIALS_FIELDS["t_fuel_init"], "neutronics.materials.t_fuel_init", line_map, issues, default=None),
        t_cool_init=_validate_float(mat_m, "t_cool_init", NEUTRONICS_MATERIALS_FIELDS["t_cool_init"], "neutronics.materials.t_cool_init", line_map, issues, default=None),
        t_clad_init=_validate_float(mat_m, "t_clad_init", NEUTRONICS_MATERIALS_FIELDS["t_clad_init"], "neutronics.materials.t_clad_init", line_map, issues, default=None),
        t_gap_init=_validate_float(mat_m, "t_gap_init", NEUTRONICS_MATERIALS_FIELDS["t_gap_init"], "neutronics.materials.t_gap_init", line_map, issues, default=None),
        rho_cool_init=_validate_float(mat_m, "rho_cool_init", NEUTRONICS_MATERIALS_FIELDS["rho_cool_init"], "neutronics.materials.rho_cool_init", line_map, issues, default=None),
    )

    # Axial structures
    ax_m = _sub("axial_structures", NEUTRONICS_AXIAL_STRUCTURES_FIELDS)
    it_pos: tuple[int, int] | None = None
    if "instrument_tube_position" in ax_m and ax_m["instrument_tube_position"] is not None:
        itp_raw = ax_m["instrument_tube_position"]
        if (
            isinstance(itp_raw, Sequence)
            and not isinstance(itp_raw, (str, bytes))
            and len(itp_raw) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) for v in itp_raw)
        ):
            it_pos = (int(itp_raw[0]), int(itp_raw[1]))
        else:
            issues.append(
                _make_banana_or_invalid_issue(
                    NEUTRONICS_AXIAL_STRUCTURES_FIELDS["instrument_tube_position"],
                    "neutronics.axial_structures.instrument_tube_position",
                    itp_raw,
                    "Expected `[row, col]` integer pair.",
                    line_map,
                )
            )
    sg_specs_raw = ax_m.get("spacer_grid_specs")
    sg_specs: tuple[dict[str, Any], ...] = ()
    if isinstance(sg_specs_raw, Sequence) and not isinstance(sg_specs_raw, (str, bytes)):
        sg_specs = tuple(dict(item) for item in sg_specs_raw if isinstance(item, Mapping))

    ax_in = NeutronicsAxialStructuresInput(
        bottom_reflector=float(_validate_float(ax_m, "bottom_reflector", NEUTRONICS_AXIAL_STRUCTURES_FIELDS["bottom_reflector"], "neutronics.axial_structures.bottom_reflector", line_map, issues, default=0.0) or 0.0),
        top_reflector=float(_validate_float(ax_m, "top_reflector", NEUTRONICS_AXIAL_STRUCTURES_FIELDS["top_reflector"], "neutronics.axial_structures.top_reflector", line_map, issues, default=0.0) or 0.0),
        lower_core_plate_height=float(_validate_float(ax_m, "lower_core_plate_height", NEUTRONICS_AXIAL_STRUCTURES_FIELDS["lower_core_plate_height"], "neutronics.axial_structures.lower_core_plate_height", line_map, issues, default=0.0) or 0.0),
        upper_core_plate_height=float(_validate_float(ax_m, "upper_core_plate_height", NEUTRONICS_AXIAL_STRUCTURES_FIELDS["upper_core_plate_height"], "neutronics.axial_structures.upper_core_plate_height", line_map, issues, default=0.0) or 0.0),
        lower_nozzle_height=float(_validate_float(ax_m, "lower_nozzle_height", NEUTRONICS_AXIAL_STRUCTURES_FIELDS["lower_nozzle_height"], "neutronics.axial_structures.lower_nozzle_height", line_map, issues, default=0.0) or 0.0),
        lower_nozzle_mass=float(_validate_float(ax_m, "lower_nozzle_mass", NEUTRONICS_AXIAL_STRUCTURES_FIELDS["lower_nozzle_mass"], "neutronics.axial_structures.lower_nozzle_mass", line_map, issues, default=0.0) or 0.0),
        upper_nozzle_height=float(_validate_float(ax_m, "upper_nozzle_height", NEUTRONICS_AXIAL_STRUCTURES_FIELDS["upper_nozzle_height"], "neutronics.axial_structures.upper_nozzle_height", line_map, issues, default=0.0) or 0.0),
        upper_nozzle_mass=float(_validate_float(ax_m, "upper_nozzle_mass", NEUTRONICS_AXIAL_STRUCTURES_FIELDS["upper_nozzle_mass"], "neutronics.axial_structures.upper_nozzle_mass", line_map, issues, default=0.0) or 0.0),
        lower_gap_height=float(_validate_float(ax_m, "lower_gap_height", NEUTRONICS_AXIAL_STRUCTURES_FIELDS["lower_gap_height"], "neutronics.axial_structures.lower_gap_height", line_map, issues, default=0.0) or 0.0),
        lower_end_plug_height=float(_validate_float(ax_m, "lower_end_plug_height", NEUTRONICS_AXIAL_STRUCTURES_FIELDS["lower_end_plug_height"], "neutronics.axial_structures.lower_end_plug_height", line_map, issues, default=0.0) or 0.0),
        gas_plenum_height=float(_validate_float(ax_m, "gas_plenum_height", NEUTRONICS_AXIAL_STRUCTURES_FIELDS["gas_plenum_height"], "neutronics.axial_structures.gas_plenum_height", line_map, issues, default=0.0) or 0.0),
        upper_end_plug_height=float(_validate_float(ax_m, "upper_end_plug_height", NEUTRONICS_AXIAL_STRUCTURES_FIELDS["upper_end_plug_height"], "neutronics.axial_structures.upper_end_plug_height", line_map, issues, default=0.0) or 0.0),
        upper_gap_height=float(_validate_float(ax_m, "upper_gap_height", NEUTRONICS_AXIAL_STRUCTURES_FIELDS["upper_gap_height"], "neutronics.axial_structures.upper_gap_height", line_map, issues, default=0.0) or 0.0),
        guide_tube_inner_diameter=_validate_float(ax_m, "guide_tube_inner_diameter", NEUTRONICS_AXIAL_STRUCTURES_FIELDS["guide_tube_inner_diameter"], "neutronics.axial_structures.guide_tube_inner_diameter", line_map, issues, default=None),
        instrument_tube_position=it_pos,
        instrument_tube_inner_diameter=_validate_float(ax_m, "instrument_tube_inner_diameter", NEUTRONICS_AXIAL_STRUCTURES_FIELDS["instrument_tube_inner_diameter"], "neutronics.axial_structures.instrument_tube_inner_diameter", line_map, issues, default=None),
        instrument_tube_outer_diameter=_validate_float(ax_m, "instrument_tube_outer_diameter", NEUTRONICS_AXIAL_STRUCTURES_FIELDS["instrument_tube_outer_diameter"], "neutronics.axial_structures.instrument_tube_outer_diameter", line_map, issues, default=None),
        include_spacer_grids=bool(_validate_bool(ax_m, "include_spacer_grids", NEUTRONICS_AXIAL_STRUCTURES_FIELDS["include_spacer_grids"], "neutronics.axial_structures.include_spacer_grids", line_map, issues, default=True)),
        spacer_grid_specs=sg_specs,
    )

    # Tallies
    tl_m = _sub("tallies", NEUTRONICS_TALLIES_FIELDS)
    tallies_in = NeutronicsTalliesInput(
        power_score=_validate_enum(tl_m, "power_score", NEUTRONICS_TALLIES_FIELDS["power_score"], "neutronics.tallies.power_score", line_map, issues, default="heating-local") or "heating-local",
        fuel_flux_2g=bool(_validate_bool(tl_m, "fuel_flux_2g", NEUTRONICS_TALLIES_FIELDS["fuel_flux_2g"], "neutronics.tallies.fuel_flux_2g", line_map, issues, default=True)),
        energy_cutoff_ev=float(_validate_float(tl_m, "energy_cutoff_ev", NEUTRONICS_TALLIES_FIELDS["energy_cutoff_ev"], "neutronics.tallies.energy_cutoff_ev", line_map, issues, default=0.625) or 0.625),
        axial_flux_central_pin=bool(_validate_bool(tl_m, "axial_flux_central_pin", NEUTRONICS_TALLIES_FIELDS["axial_flux_central_pin"], "neutronics.tallies.axial_flux_central_pin", line_map, issues, default=False)),
        radial_flux_midplane=bool(_validate_bool(tl_m, "radial_flux_midplane", NEUTRONICS_TALLIES_FIELDS["radial_flux_midplane"], "neutronics.tallies.radial_flux_midplane", line_map, issues, default=False)),
    )

    # Depletion
    dep_m = _sub("depletion", NEUTRONICS_DEPLETION_FIELDS)
    dep_enabled = bool(
        _validate_bool(dep_m, "enabled", NEUTRONICS_DEPLETION_FIELDS["enabled"], "neutronics.depletion.enabled", line_map, issues, default=False)
    )
    dep_steps: list[float] = []
    if "timesteps" in dep_m and dep_m["timesteps"] is not None:
        ts_raw = dep_m["timesteps"]
        if not isinstance(ts_raw, Sequence) or isinstance(ts_raw, (str, bytes)):
            issues.append(
                _make_banana_or_invalid_issue(
                    NEUTRONICS_DEPLETION_FIELDS["timesteps"],
                    "neutronics.depletion.timesteps",
                    ts_raw,
                    "Expected a list of positive burnup/time step increments.",
                    line_map,
                )
            )
        else:
            for idx, v in enumerate(ts_raw):
                if isinstance(v, bool) or not isinstance(v, (int, float)) or float(v) <= 0.0:
                    issues.append(
                        _make_banana_or_invalid_issue(
                            NEUTRONICS_DEPLETION_FIELDS["timesteps"],
                            f"neutronics.depletion.timesteps[{idx}]",
                            v,
                            "Each timestep must be a finite number > 0.",
                            line_map,
                        )
                    )
                else:
                    dep_steps.append(float(v))
    if dep_enabled and not dep_steps:
        issues.append(
            _make_banana_or_invalid_issue(
                NEUTRONICS_DEPLETION_FIELDS["timesteps"],
                "neutronics.depletion.timesteps",
                dep_m.get("timesteps"),
                "`neutronics.depletion.enabled: true` requires a non-empty list of positive `timesteps`.",
                line_map,
            )
        )
    b_sched: tuple[float, ...] | None = None
    if "boron_ppm_schedule" in dep_m and dep_m["boron_ppm_schedule"] is not None:
        bs_raw = dep_m["boron_ppm_schedule"]
        if not isinstance(bs_raw, Sequence) or isinstance(bs_raw, (str, bytes)):
            issues.append(
                _make_banana_or_invalid_issue(
                    NEUTRONICS_DEPLETION_FIELDS["boron_ppm_schedule"],
                    "neutronics.depletion.boron_ppm_schedule",
                    bs_raw,
                    "Expected a list of boron concentrations [ppmw] >= 0.",
                    line_map,
                )
            )
        else:
            bvals = [float(x) for x in bs_raw if not isinstance(x, bool) and isinstance(x, (int, float)) and float(x) >= 0.0]
            if len(bvals) != len(bs_raw) or (dep_steps and len(bvals) not in (len(dep_steps), len(dep_steps) + 1)):
                issues.append(
                    _make_banana_or_invalid_issue(
                        NEUTRONICS_DEPLETION_FIELDS["boron_ppm_schedule"],
                        "neutronics.depletion.boron_ppm_schedule",
                        bs_raw,
                        f"boron_ppm_schedule must have length {len(dep_steps)} or {len(dep_steps) + 1} with values >= 0.",
                        line_map,
                    )
                )
            else:
                b_sched = tuple(bvals)

    dep_in = NeutronicsDepletionInput(
        enabled=dep_enabled,
        chain_file=_validate_string(dep_m, "chain_file", NEUTRONICS_DEPLETION_FIELDS["chain_file"], "neutronics.depletion.chain_file", line_map, issues, default=None),
        timesteps=tuple(dep_steps),
        timestep_units=_validate_enum(dep_m, "timestep_units", NEUTRONICS_DEPLETION_FIELDS["timestep_units"], "neutronics.depletion.timestep_units", line_map, issues, default="MWd/kg") or "MWd/kg",
        integrator=_validate_enum(dep_m, "integrator", NEUTRONICS_DEPLETION_FIELDS["integrator"], "neutronics.depletion.integrator", line_map, issues, default="predictor") or "predictor",
        normalization_mode=_validate_enum(dep_m, "normalization_mode", NEUTRONICS_DEPLETION_FIELDS["normalization_mode"], "neutronics.depletion.normalization_mode", line_map, issues, default="fission-q") or "fission-q",
        th_coupling=_validate_enum(dep_m, "th_coupling", NEUTRONICS_DEPLETION_FIELDS["th_coupling"], "neutronics.depletion.th_coupling", line_map, issues, default="per_step") or "per_step",
        th_iterations_per_step=_validate_int(dep_m, "th_iterations_per_step", NEUTRONICS_DEPLETION_FIELDS["th_iterations_per_step"], "neutronics.depletion.th_iterations_per_step", line_map, issues, default=None),
        boron_ppm_schedule=b_sched,
        burnup_k_degradation=bool(_validate_bool(dep_m, "burnup_k_degradation", NEUTRONICS_DEPLETION_FIELDS["burnup_k_degradation"], "neutronics.depletion.burnup_k_degradation", line_map, issues, default=True)),
    )

    # Core structures & RCCA control rods
    ncore_m = _sub("core", NEUTRONICS_CORE_FIELDS)
    cb_ir = _validate_float(ncore_m, "core_barrel_inner_radius", NEUTRONICS_CORE_FIELDS["core_barrel_inner_radius"], "neutronics.core.core_barrel_inner_radius", line_map, issues, default=None)
    cb_or = _validate_float(ncore_m, "core_barrel_outer_radius", NEUTRONICS_CORE_FIELDS["core_barrel_outer_radius"], "neutronics.core.core_barrel_outer_radius", line_map, issues, default=None)
    if (cb_ir is None) != (cb_or is None):
        issues.append(
            _make_banana_or_invalid_issue(
                NEUTRONICS_CORE_FIELDS["core_barrel_outer_radius"],
                "neutronics.core.core_barrel_outer_radius",
                cb_or,
                "Specify both `core_barrel_inner_radius` and `core_barrel_outer_radius`, or neither.",
                line_map,
            )
        )
    elif cb_ir is not None and cb_or is not None and cb_or <= cb_ir:
        issues.append(
            _make_banana_or_invalid_issue(
                NEUTRONICS_CORE_FIELDS["core_barrel_outer_radius"],
                "neutronics.core.core_barrel_outer_radius",
                cb_or,
                f"core_barrel_outer_radius ({cb_or:g} m) must be strictly greater than core_barrel_inner_radius ({cb_ir:g} m).",
                line_map,
            )
        )
    baffle_t_val = _validate_float(ncore_m, "baffle_thickness", NEUTRONICS_CORE_FIELDS["baffle_thickness"], "neutronics.core.baffle_thickness", line_map, issues, default=0.0222)
    rad_refl_val = _validate_float(ncore_m, "radial_reflector_thickness", NEUTRONICS_CORE_FIELDS["radial_reflector_thickness"], "neutronics.core.radial_reflector_thickness", line_map, issues, default=0.20)
    ncore_in = NeutronicsCoreInput(
        coupling_granularity=_validate_enum(ncore_m, "coupling_granularity", NEUTRONICS_CORE_FIELDS["coupling_granularity"], "neutronics.core.coupling_granularity", line_map, issues, default="match_th") or "match_th",
        baffle_thickness=0.0222 if baffle_t_val is None else float(baffle_t_val),
        baffle_material=_validate_string(ncore_m, "baffle_material", NEUTRONICS_CORE_FIELDS["baffle_material"], "neutronics.core.baffle_material", line_map, issues, default="ss304") or "ss304",
        radial_reflector_thickness=0.20 if rad_refl_val is None else float(rad_refl_val),
        core_barrel_inner_radius=cb_ir,
        core_barrel_outer_radius=cb_or,
    )

    cr_m = _sub("control_rods", NEUTRONICS_CONTROL_RODS_FIELDS)
    cr_ins_raw = _validate_coord_float_map(
        cr_m,
        "insertions",
        NEUTRONICS_CONTROL_RODS_FIELDS["insertions"],
        "neutronics.control_rods.insertions",
        line_map,
        issues,
        arity=2,
        min_val=0.0,
        max_val=1.0,
    )
    cr_rad_val = _validate_float(cr_m, "absorber_radius", NEUTRONICS_CONTROL_RODS_FIELDS["absorber_radius"], "neutronics.control_rods.absorber_radius", line_map, issues, default=4.33e-3)
    cr_def_ins = _validate_float(cr_m, "default_insertion", NEUTRONICS_CONTROL_RODS_FIELDS["default_insertion"], "neutronics.control_rods.default_insertion", line_map, issues, default=0.0)
    cr_in = NeutronicsControlRodsInput(
        enabled=bool(_validate_bool(cr_m, "enabled", NEUTRONICS_CONTROL_RODS_FIELDS["enabled"], "neutronics.control_rods.enabled", line_map, issues, default=False)),
        sync_with_spider=bool(_validate_bool(cr_m, "sync_with_spider", NEUTRONICS_CONTROL_RODS_FIELDS["sync_with_spider"], "neutronics.control_rods.sync_with_spider", line_map, issues, default=True)),
        absorber_material=_validate_string(cr_m, "absorber_material", NEUTRONICS_CONTROL_RODS_FIELDS["absorber_material"], "neutronics.control_rods.absorber_material", line_map, issues, default="ag_in_cd") or "ag_in_cd",
        absorber_radius=4.33e-3 if cr_rad_val is None else float(cr_rad_val),
        default_insertion=0.0 if cr_def_ins is None else float(cr_def_ins),
        insertions=tuple(((int(c[0]), int(c[1])), float(v)) for c, v in cr_ins_raw),
    )

    return NeutronicsInput(
        cross_sections=xs_path,
        batches=int(batches),
        inactive=int(inactive),
        particles=int(particles),
        seed=seed,
        threads=threads,
        symmetry=symmetry,
        axial_mesh=axial_mesh,
        n_axial=n_axial,
        temperature_method=temp_method,
        temperature_range=temp_range,
        temperature_tolerance=float(temp_tol),
        entropy_mesh_enabled=bool(ent_en) if ent_en is not None else True,
        entropy_mesh_dimension=ent_dim,
        boundary_conditions=bc_in,
        materials=mats_in,
        axial_structures=ax_in,
        tallies=tallies_in,
        depletion=dep_in,
        core=ncore_in,
        control_rods=cr_in,
    )


def _custom_comp_to_dict(cc: NeutronicsCustomCompositionInput) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if cc.density is not None:
        out["density"] = cc.density
    if cc.elements:
        out["elements"] = [[s, f, u] for s, f, u in cc.elements]
    if cc.nuclides:
        out["nuclides"] = [[s, f, u] for s, f, u in cc.nuclides]
    if cc.s_alpha_beta:
        out["s_alpha_beta"] = list(cc.s_alpha_beta)
    return out


def _neutronics_to_dict(n: NeutronicsInput) -> dict[str, Any]:
    fuel_d: dict[str, Any] = {"enrichment_wt": n.materials.fuel.enrichment_wt}
    if n.materials.fuel.pin_enrichment_map is not None:
        fuel_d["pin_enrichment_map"] = [list(r) for r in n.materials.fuel.pin_enrichment_map]
    if n.materials.fuel.pin_types:
        fuel_d["pin_types"] = {k: dict(v) for k, v in n.materials.fuel.pin_types}
    if n.materials.fuel.pin_map is not None:
        fuel_d["pin_map"] = [list(r) for r in n.materials.fuel.pin_map]
    if n.materials.fuel.assembly_enrichment_matrix is not None:
        fuel_d["assembly_enrichment_map"] = [list(r) for r in n.materials.fuel.assembly_enrichment_matrix]
    elif n.materials.fuel.assembly_enrichment_map is not None:
        fuel_d["assembly_enrichment_map"] = {f"{ay},{ax}": v for (ay, ax), v in n.materials.fuel.assembly_enrichment_map}
    if n.materials.fuel.assembly_type_enrichments:
        fuel_d["assembly_type_enrichments"] = {k: v for k, v in n.materials.fuel.assembly_type_enrichments}
    if n.materials.fuel.assembly_pin_enrichment_maps:
        fuel_d["assembly_pin_enrichment_maps"] = {
            k: [list(r) for r in mat] for k, mat in n.materials.fuel.assembly_pin_enrichment_maps
        }
    if n.materials.fuel.density is not None:
        fuel_d["density"] = n.materials.fuel.density
    if n.materials.fuel.u234_to_u235 is not None:
        fuel_d["u234_to_u235"] = n.materials.fuel.u234_to_u235
    if n.materials.fuel.u236_to_u235 is not None:
        fuel_d["u236_to_u235"] = n.materials.fuel.u236_to_u235
    if n.materials.fuel.custom_composition is not None:
        fuel_d["custom_composition"] = _custom_comp_to_dict(n.materials.fuel.custom_composition)

    cool_d: dict[str, Any] = {
        "boron_ppm": n.materials.coolant.boron_ppm,
        "s_alpha_beta": n.materials.coolant.s_alpha_beta,
        "b10_atom_fraction": n.materials.coolant.b10_atom_fraction,
    }
    if n.materials.coolant.custom_composition is not None:
        cool_d["custom_composition"] = _custom_comp_to_dict(n.materials.coolant.custom_composition)

    mats_d: dict[str, Any] = {
        "fuel": fuel_d,
        "coolant": cool_d,
        "gap": n.materials.gap,
        "spacer_grid_default": n.materials.spacer_grid_default,
        "spacer_grid_end": n.materials.spacer_grid_end,
        "nozzle": n.materials.nozzle,
        "core_plate": n.materials.core_plate,
    }
    for k, v in (
        ("cladding", n.materials.cladding),
        ("gap_density", n.materials.gap_density),
        ("guide_tube", n.materials.guide_tube),
        ("instrument_tube", n.materials.instrument_tube),
        ("t_fuel_init", n.materials.t_fuel_init),
        ("t_cool_init", n.materials.t_cool_init),
        ("t_clad_init", n.materials.t_clad_init),
        ("t_gap_init", n.materials.t_gap_init),
        ("rho_cool_init", n.materials.rho_cool_init),
    ):
        if v is not None:
            mats_d[k] = v
    if n.materials.overrides:
        mats_d["overrides"] = {role: _custom_comp_to_dict(cc) for role, cc in n.materials.overrides}

    ax = n.axial_structures
    ax_d: dict[str, Any] = {
        "bottom_reflector": ax.bottom_reflector,
        "top_reflector": ax.top_reflector,
        "include_spacer_grids": ax.include_spacer_grids,
    }
    for k, v in (
        ("lower_core_plate_height", ax.lower_core_plate_height),
        ("upper_core_plate_height", ax.upper_core_plate_height),
        ("lower_nozzle_height", ax.lower_nozzle_height),
        ("lower_nozzle_mass", ax.lower_nozzle_mass),
        ("upper_nozzle_height", ax.upper_nozzle_height),
        ("upper_nozzle_mass", ax.upper_nozzle_mass),
        ("lower_gap_height", ax.lower_gap_height),
        ("lower_end_plug_height", ax.lower_end_plug_height),
        ("gas_plenum_height", ax.gas_plenum_height),
        ("upper_end_plug_height", ax.upper_end_plug_height),
        ("upper_gap_height", ax.upper_gap_height),
    ):
        if v > 0.0:
            ax_d[k] = v
    if ax.guide_tube_inner_diameter is not None:
        ax_d["guide_tube_inner_diameter"] = ax.guide_tube_inner_diameter
    if ax.instrument_tube_position is not None:
        ax_d["instrument_tube_position"] = list(ax.instrument_tube_position)
    if ax.instrument_tube_inner_diameter is not None:
        ax_d["instrument_tube_inner_diameter"] = ax.instrument_tube_inner_diameter
    if ax.instrument_tube_outer_diameter is not None:
        ax_d["instrument_tube_outer_diameter"] = ax.instrument_tube_outer_diameter
    if ax.spacer_grid_specs:
        ax_d["spacer_grid_specs"] = [dict(x) for x in ax.spacer_grid_specs]

    dep = n.depletion
    dep_d: dict[str, Any] = {
        "enabled": dep.enabled,
        "chain_file": dep.chain_file,
        "timesteps": list(dep.timesteps),
        "timestep_units": dep.timestep_units,
        "integrator": dep.integrator,
        "normalization_mode": dep.normalization_mode,
        "th_coupling": dep.th_coupling,
        "burnup_k_degradation": dep.burnup_k_degradation,
    }
    if dep.th_iterations_per_step is not None:
        dep_d["th_iterations_per_step"] = dep.th_iterations_per_step
    if dep.boron_ppm_schedule is not None:
        dep_d["boron_ppm_schedule"] = list(dep.boron_ppm_schedule)

    out: dict[str, Any] = {
        "cross_sections": n.cross_sections,
        "batches": n.batches,
        "inactive": n.inactive,
        "particles": n.particles,
        "symmetry": n.symmetry,
        "axial_mesh": n.axial_mesh,
        "temperature_method": n.temperature_method,
        "temperature_range": list(n.temperature_range),
        "temperature_tolerance": n.temperature_tolerance,
        "entropy_mesh_enabled": n.entropy_mesh_enabled,
        "boundary_conditions": {
            "x_min": n.boundary_conditions.x_min,
            "x_max": n.boundary_conditions.x_max,
            "y_min": n.boundary_conditions.y_min,
            "y_max": n.boundary_conditions.y_max,
            "z_min": n.boundary_conditions.z_min,
            "z_max": n.boundary_conditions.z_max,
        },
        "materials": mats_d,
        "axial_structures": ax_d,
        "tallies": {
            "power_score": n.tallies.power_score,
            "fuel_flux_2g": n.tallies.fuel_flux_2g,
            "energy_cutoff_ev": n.tallies.energy_cutoff_ev,
            "axial_flux_central_pin": n.tallies.axial_flux_central_pin,
            "radial_flux_midplane": n.tallies.radial_flux_midplane,
        },
        "depletion": dep_d,
    }
    if n.seed is not None:
        out["seed"] = n.seed
    if n.threads is not None:
        out["threads"] = n.threads
    if n.n_axial is not None:
        out["n_axial"] = n.n_axial
    if n.entropy_mesh_dimension is not None:
        out["entropy_mesh_dimension"] = list(n.entropy_mesh_dimension)
    core_d: dict[str, Any] = {
        "coupling_granularity": n.core.coupling_granularity,
        "baffle_thickness": n.core.baffle_thickness,
        "baffle_material": n.core.baffle_material,
        "radial_reflector_thickness": n.core.radial_reflector_thickness,
    }
    if n.core.core_barrel_inner_radius is not None:
        core_d["core_barrel_inner_radius"] = n.core.core_barrel_inner_radius
    if n.core.core_barrel_outer_radius is not None:
        core_d["core_barrel_outer_radius"] = n.core.core_barrel_outer_radius
    out["core"] = core_d
    cr_d: dict[str, Any] = {
        "enabled": n.control_rods.enabled,
        "sync_with_spider": n.control_rods.sync_with_spider,
        "absorber_material": n.control_rods.absorber_material,
        "absorber_radius": n.control_rods.absorber_radius,
        "default_insertion": n.control_rods.default_insertion,
    }
    if n.control_rods.insertions:
        cr_d["insertions"] = {f"{ay},{ax}": v for (ay, ax), v in n.control_rods.insertions}
    out["control_rods"] = cr_d
    return out


def _parse_coupling(
    root: Mapping[str, Any],
    line_map: Mapping[str, int],
    issues: list[InputIssue],
) -> CouplingInput | None:
    if "coupling" not in root or root["coupling"] is None:
        return None
    raw = root["coupling"]
    if is_banana_token(raw):
        issues.append(
            _make_banana_or_invalid_issue(
                TOP_LEVEL_SCHEMA["coupling"],
                "coupling",
                raw,
                "'banana' query for section `coupling`.",
                line_map,
            )
        )
        return None
    if not isinstance(raw, Mapping):
        issues.append(
            _make_banana_or_invalid_issue(
                TOP_LEVEL_SCHEMA["coupling"],
                "coupling",
                raw,
                "Section `coupling` must be a YAML mapping.",
                line_map,
            )
        )
        return None

    issues.extend(unknown_keys_issues(raw, COUPLING_FIELDS, "coupling", line_map))

    def _sub(sec_key: str, fields_map: Mapping[str, FieldSpec]) -> Mapping[str, Any]:
        val = raw.get(sec_key)
        if val is None:
            return {}
        if is_banana_token(val) or not isinstance(val, Mapping):
            issues.append(
                _make_banana_or_invalid_issue(
                    COUPLING_FIELDS[sec_key],
                    f"coupling.{sec_key}",
                    val,
                    f"'banana' query or invalid type in `coupling.{sec_key}`.",
                    line_map,
                )
            )
            return {}
        issues.extend(unknown_keys_issues(val, fields_map, f"coupling.{sec_key}", line_map))
        return val

    mode = (
        _validate_enum(
            raw,
            "mode",
            COUPLING_FIELDS["mode"],
            "coupling.mode",
            line_map,
            issues,
            default="none",
        )
        or "none"
    )

    rel_m = _sub("relaxation", COUPLING_RELAXATION_FIELDS)
    map_m = _sub("mapping", COUPLING_MAPPING_FIELDS)
    gci_m = _sub("uncertainty_gci", COUPLING_GCI_FIELDS)
    omc_m = _sub("openmc", COUPLING_OPENMC_FIELDS)
    srp_m = _sub("serpent", COUPLING_SERPENT_FIELDS)
    prc_m = _sub("precice", COUPLING_PRECICE_FIELDS)
    fmi_m = _sub("fmi", COUPLING_FMI_FIELDS)

    rel_scheme = _validate_enum(
        rel_m,
        "scheme",
        COUPLING_RELAXATION_FIELDS["scheme"],
        "coupling.relaxation.scheme",
        line_map,
        issues,
        default="picard",
    )
    rel_omega = _validate_float(
        rel_m,
        "omega",
        COUPLING_RELAXATION_FIELDS["omega"],
        "coupling.relaxation.omega",
        line_map,
        issues,
        default=0.5,
    )
    rel_omin = _validate_float(
        rel_m,
        "omega_min",
        COUPLING_RELAXATION_FIELDS["omega_min"],
        "coupling.relaxation.omega_min",
        line_map,
        issues,
        default=0.05,
    )
    rel_omax = _validate_float(
        rel_m,
        "omega_max",
        COUPLING_RELAXATION_FIELDS["omega_max"],
        "coupling.relaxation.omega_max",
        line_map,
        issues,
        default=1.0,
    )
    rel_off = _validate_float(
        rel_m,
        "robbins_monro_offset",
        COUPLING_RELAXATION_FIELDS["robbins_monro_offset"],
        "coupling.relaxation.robbins_monro_offset",
        line_map,
        issues,
        default=1.0,
    )
    if rel_omin is not None and rel_omax is not None and rel_omin > rel_omax:
        issues.append(
            _make_banana_or_invalid_issue(
                COUPLING_RELAXATION_FIELDS["omega_max"],
                "coupling.relaxation.omega_max",
                rel_omax,
                f"omega_max ({rel_omax}) must be >= omega_min ({rel_omin}).",
                line_map,
            )
        )

    map_mode = _validate_enum(
        map_m,
        "mode",
        COUPLING_MAPPING_FIELDS["mode"],
        "coupling.mapping.mode",
        line_map,
        issues,
        default="one_to_one",
    )
    power_tol = _validate_float(
        map_m,
        "power_tol",
        COUPLING_MAPPING_FIELDS["power_tol"],
        "coupling.mapping.power_tol",
        line_map,
        issues,
        default=1.0e-12,
    )

    gci_enabled = _validate_bool(
        gci_m,
        "enabled",
        COUPLING_GCI_FIELDS["enabled"],
        "coupling.uncertainty_gci.enabled",
        line_map,
        issues,
        default=False,
    )
    gci_levels: tuple[int, int, int] = (6, 12, 24)
    if "mesh_levels" in gci_m:
        ml_raw = gci_m["mesh_levels"]
        if (
            is_banana_token(ml_raw)
            or not isinstance(ml_raw, Sequence)
            or isinstance(ml_raw, (str, bytes))
            or len(ml_raw) != 3
            or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in ml_raw)
            or len(set(ml_raw)) != 3
        ):
            issues.append(
                _make_banana_or_invalid_issue(
                    COUPLING_GCI_FIELDS["mesh_levels"],
                    "coupling.uncertainty_gci.mesh_levels",
                    ml_raw,
                    "Provide exactly 3 distinct integers >= 1 (e.g., [6, 12, 24]).",
                    line_map,
                )
            )
        else:
            s_lv = sorted(int(v) for v in ml_raw)
            gci_levels = (s_lv[0], s_lv[1], s_lv[2])
    gci_fs = _validate_float(
        gci_m,
        "safety_factor",
        COUPLING_GCI_FIELDS["safety_factor"],
        "coupling.uncertainty_gci.safety_factor",
        line_map,
        issues,
        default=1.25,
    )
    gci_k = _validate_float(
        gci_m,
        "mc_coverage_k",
        COUPLING_GCI_FIELDS["mc_coverage_k"],
        "coupling.uncertainty_gci.mc_coverage_k",
        line_map,
        issues,
        default=2.0,
    )

    omc_backend = _validate_enum(
        omc_m,
        "backend",
        COUPLING_OPENMC_FIELDS["backend"],
        "coupling.openmc.backend",
        line_map,
        issues,
        default=None,
    )
    omc_driver = _validate_enum(
        omc_m,
        "driver",
        COUPLING_OPENMC_FIELDS["driver"],
        "coupling.openmc.driver",
        line_map,
        issues,
        default="surrogate",
    )
    omc_run_imm = _validate_bool(
        omc_m,
        "run_immediately",
        COUPLING_OPENMC_FIELDS["run_immediately"],
        "coupling.openmc.run_immediately",
        line_map,
        issues,
        default=False,
    )
    omc_run_mode = _validate_enum(
        omc_m,
        "run_mode",
        COUPLING_OPENMC_FIELDS["run_mode"],
        "coupling.openmc.run_mode",
        line_map,
        issues,
        default="coupled",
    )
    omc_docker_img = (
        _validate_string(
            omc_m,
            "docker_image",
            COUPLING_OPENMC_FIELDS["docker_image"],
            "coupling.openmc.docker_image",
            line_map,
            issues,
            default="openmc/openmc:latest",
        )
        or "openmc/openmc:latest"
    )
    omc_doppler = _validate_enum(
        omc_m,
        "doppler_formula",
        COUPLING_OPENMC_FIELDS["doppler_formula"],
        "coupling.openmc.doppler_formula",
        line_map,
        issues,
        default="arnold_dannels",
    )
    omc_conv_mode = _validate_enum(
        omc_m,
        "convergence_mode",
        COUPLING_OPENMC_FIELDS["convergence_mode"],
        "coupling.openmc.convergence_mode",
        line_map,
        issues,
        default="hierarchical",
    )
    omc_tol_tc = _validate_float(
        omc_m,
        "tol_rms_t_cool_k",
        COUPLING_OPENMC_FIELDS["tol_rms_t_cool_k"],
        "coupling.openmc.tol_rms_t_cool_k",
        line_map,
        issues,
        default=0.1,
    )
    omc_plat_en = _validate_bool(
        omc_m,
        "plateau_enabled",
        COUPLING_OPENMC_FIELDS["plateau_enabled"],
        "coupling.openmc.plateau_enabled",
        line_map,
        issues,
        default=True,
    )
    omc_plat_win = _validate_int(
        omc_m,
        "plateau_window",
        COUPLING_OPENMC_FIELDS["plateau_window"],
        "coupling.openmc.plateau_window",
        line_map,
        issues,
        default=3,
    )
    omc_bypass = _validate_float(
        omc_m,
        "bypass_fraction",
        COUPLING_OPENMC_FIELDS["bypass_fraction"],
        "coupling.openmc.bypass_fraction",
        line_map,
        issues,
        default=0.0,
    )
    omc_keep_sp = _validate_bool(
        omc_m,
        "keep_statepoints",
        COUPLING_OPENMC_FIELDS["keep_statepoints"],
        "coupling.openmc.keep_statepoints",
        line_map,
        issues,
        default=False,
    )
    omc_max_it = _validate_int(
        omc_m,
        "max_iterations",
        COUPLING_OPENMC_FIELDS["max_iterations"],
        "coupling.openmc.max_iterations",
        line_map,
        issues,
        default=20,
    )
    omc_tol_p = _validate_float(
        omc_m,
        "tol_power",
        COUPLING_OPENMC_FIELDS["tol_power"],
        "coupling.openmc.tol_power",
        line_map,
        issues,
        default=1.0e-4,
    )
    omc_tol_tf = _validate_float(
        omc_m,
        "tol_t_fuel_k",
        COUPLING_OPENMC_FIELDS["tol_t_fuel_k"],
        "coupling.openmc.tol_t_fuel_k",
        line_map,
        issues,
        default=0.5,
    )
    omc_tol_r = _validate_float(
        omc_m,
        "tol_rho_kg_m3",
        COUPLING_OPENMC_FIELDS["tol_rho_kg_m3"],
        "coupling.openmc.tol_rho_kg_m3",
        line_map,
        issues,
        default=0.5,
    )
    omc_tol_k = _validate_float(
        omc_m,
        "tol_keff_pcm",
        COUPLING_OPENMC_FIELDS["tol_keff_pcm"],
        "coupling.openmc.tol_keff_pcm",
        line_map,
        issues,
        default=10.0,
    )
    omc_use_sig = _validate_bool(
        omc_m,
        "use_mc_sigma",
        COUPLING_OPENMC_FIELDS["use_mc_sigma"],
        "coupling.openmc.use_mc_sigma",
        line_map,
        issues,
        default=False,
    )
    omc_noise = _validate_float(
        omc_m,
        "mc_noise_rel",
        COUPLING_OPENMC_FIELDS["mc_noise_rel"],
        "coupling.openmc.mc_noise_rel",
        line_map,
        issues,
        default=0.0,
    )
    omc_wdir = _validate_string(
        omc_m,
        "working_dir",
        COUPLING_OPENMC_FIELDS["working_dir"],
        "coupling.openmc.working_dir",
        line_map,
        issues,
        default=None,
    )

    srp_ifc = _validate_string(
        srp_m,
        "ifc_file",
        COUPLING_SERPENT_FIELDS["ifc_file"],
        "coupling.serpent.ifc_file",
        line_map,
        issues,
        default=None,
    )
    srp_pow = _validate_string(
        srp_m,
        "power_file",
        COUPLING_SERPENT_FIELDS["power_file"],
        "coupling.serpent.power_file",
        line_map,
        issues,
        default=None,
    )
    srp_res = _validate_string(
        srp_m,
        "res_file",
        COUPLING_SERPENT_FIELDS["res_file"],
        "coupling.serpent.res_file",
        line_map,
        issues,
        default=None,
    )
    srp_mat = (
        _validate_string(
            srp_m,
            "material_name",
            COUPLING_SERPENT_FIELDS["material_name"],
            "coupling.serpent.material_name",
            line_map,
            issues,
            default="water",
        )
        or "water"
    )

    prc_scen = _validate_enum(
        prc_m,
        "scenario",
        COUPLING_PRECICE_FIELDS["scenario"],
        "coupling.precice.scenario",
        line_map,
        issues,
        default="three_way_openfoam_subchannel_offbeat",
    )
    prc_cfg = (
        _validate_string(
            prc_m,
            "config_file",
            COUPLING_PRECICE_FIELDS["config_file"],
            "coupling.precice.config_file",
            line_map,
            issues,
            default="precice-config.xml",
        )
        or "precice-config.xml"
    )
    prc_name = (
        _validate_string(
            prc_m,
            "participant_name",
            COUPLING_PRECICE_FIELDS["participant_name"],
            "coupling.precice.participant_name",
            line_map,
            issues,
            default="PySubchannel",
        )
        or "PySubchannel"
    )
    prc_in = _validate_enum(
        prc_m,
        "cfd_inlet_mode",
        COUPLING_PRECICE_FIELDS["cfd_inlet_mode"],
        "coupling.precice.cfd_inlet_mode",
        line_map,
        issues,
        default="mass_flow_enthalpy",
    )
    prc_st = _validate_enum(
        prc_m,
        "structural_mode",
        COUPLING_PRECICE_FIELDS["structural_mode"],
        "coupling.precice.structural_mode",
        line_map,
        issues,
        default="robin_neumann",
    )
    prc_tw = _validate_float(
        prc_m,
        "time_window_size",
        COUPLING_PRECICE_FIELDS["time_window_size"],
        "coupling.precice.time_window_size",
        line_map,
        issues,
        default=0.1,
    )
    prc_mt = _validate_float(
        prc_m,
        "max_time",
        COUPLING_PRECICE_FIELDS["max_time"],
        "coupling.precice.max_time",
        line_map,
        issues,
        default=1.0,
    )

    fmi_bc = _validate_enum(
        fmi_m,
        "inlet_bc_type",
        COUPLING_FMI_FIELDS["inlet_bc_type"],
        "coupling.fmi.inlet_bc_type",
        line_map,
        issues,
        default="enthalpy",
    )
    fmi_name = (
        _validate_string(
            fmi_m,
            "model_name",
            COUPLING_FMI_FIELDS["model_name"],
            "coupling.fmi.model_name",
            line_map,
            issues,
            default="PySubchannelFMU",
        )
        or "PySubchannelFMU"
    )
    fmi_dt = _validate_float(
        fmi_m,
        "step_size",
        COUPLING_FMI_FIELDS["step_size"],
        "coupling.fmi.step_size",
        line_map,
        issues,
        default=0.1,
    )
    fmi_imp = _validate_bool(
        fmi_m,
        "implicit_coupling",
        COUPLING_FMI_FIELDS["implicit_coupling"],
        "coupling.fmi.implicit_coupling",
        line_map,
        issues,
        default=False,
    )

    return CouplingInput(
        mode=mode,
        relaxation_scheme=rel_scheme or "picard",
        relaxation_omega=0.5 if rel_omega is None else float(rel_omega),
        relaxation_omega_min=0.05 if rel_omin is None else float(rel_omin),
        relaxation_omega_max=1.0 if rel_omax is None else float(rel_omax),
        robbins_monro_offset=1.0 if rel_off is None else float(rel_off),
        mapping_mode=map_mode or "one_to_one",
        power_tol=1.0e-12 if power_tol is None else float(power_tol),
        gci_enabled=bool(gci_enabled) if gci_enabled is not None else False,
        gci_mesh_levels=gci_levels,
        gci_safety_factor=1.25 if gci_fs is None else float(gci_fs),
        gci_mc_coverage_k=2.0 if gci_k is None else float(gci_k),
        openmc_driver=omc_driver or "surrogate",
        openmc_backend=omc_backend,
        openmc_run_immediately=bool(omc_run_imm) if omc_run_imm is not None else False,
        openmc_run_mode=omc_run_mode or "coupled",
        openmc_docker_image=omc_docker_img,
        openmc_doppler_formula=omc_doppler or "arnold_dannels",
        openmc_convergence_mode=omc_conv_mode or "hierarchical",
        openmc_tol_rms_t_cool_k=0.1 if omc_tol_tc is None else float(omc_tol_tc),
        openmc_plateau_enabled=bool(omc_plat_en) if omc_plat_en is not None else True,
        openmc_plateau_window=3 if omc_plat_win is None else int(omc_plat_win),
        openmc_bypass_fraction=0.0 if omc_bypass is None else float(omc_bypass),
        openmc_keep_statepoints=bool(omc_keep_sp) if omc_keep_sp is not None else False,
        openmc_max_iterations=20 if omc_max_it is None else int(omc_max_it),
        openmc_tol_power=1.0e-4 if omc_tol_p is None else float(omc_tol_p),
        openmc_tol_t_fuel_k=0.5 if omc_tol_tf is None else float(omc_tol_tf),
        openmc_tol_rho_kg_m3=0.5 if omc_tol_r is None else float(omc_tol_r),
        openmc_tol_keff_pcm=10.0 if omc_tol_k is None else float(omc_tol_k),
        openmc_use_mc_sigma=bool(omc_use_sig) if omc_use_sig is not None else False,
        openmc_mc_noise_rel=0.0 if omc_noise is None else float(omc_noise),
        openmc_working_dir=omc_wdir,
        serpent_ifc_file=srp_ifc,
        serpent_power_file=srp_pow,
        serpent_res_file=srp_res,
        serpent_material_name=srp_mat,
        precice_scenario=prc_scen or "three_way_openfoam_subchannel_offbeat",
        precice_config_file=prc_cfg,
        precice_participant_name=prc_name,
        precice_cfd_inlet_mode=prc_in or "mass_flow_enthalpy",
        precice_structural_mode=prc_st or "robin_neumann",
        precice_time_window_size=0.1 if prc_tw is None else float(prc_tw),
        precice_max_time=1.0 if prc_mt is None else float(prc_mt),
        fmi_inlet_bc_type=fmi_bc or "enthalpy",
        fmi_model_name=fmi_name,
        fmi_step_size=0.1 if fmi_dt is None else float(fmi_dt),
        fmi_implicit_coupling=bool(fmi_imp) if fmi_imp is not None else False,
    )


# ==================== YAML-BACKED PRESETS & TEMPLATES ====================


OPENMC_BUNDLE_TEMPLATE_YAML = """\
# PySubchannel — Single-File OpenMC Coupled 5x5 PWR Bundle Template
#
# Run thermal-hydraulics only:
#   pysubchannel run <this_file>.yaml
# Prepare OpenMC input files (and run coupled if run_immediately: true or --run):
#   pysubchannel-openmc <this_file>.yaml
#   pysubchannel-openmc <this_file>.yaml --run --backend surrogate

case:
  name: openmc_pwr_5x5
  description: "Single-file 5x5 PWR bundle coupled with OpenMC"
  schema_version: 1

geometry:
  type: bundle
  n_rods: 5
  pitch: 12.60 mm
  rod_diameter: 9.50 mm
  wall_distance: 6.30 mm
  height: 3.60 m
  n_z: 20
  boundary_condition: symmetry
  guide_tube_arrangement: none

spacer_grids:
  preset: none

operating:
  pressure_out: 15.5 MPa
  t_inlet: 560.0 K
  mass_flux: 3500.0 kg/(m^2*s)
  total_power: 1.50 MW
  axial_profile: sine
  radial_profile: uniform

fluid:
  source: auto

fuel:
  enabled: true
  fuel_material: uo2_95td
  clad_material: zircaloy_4
  r_fuel: 4.096 mm
  r_clad_inner: 4.180 mm
  r_clad_outer: 4.750 mm
  h_gap: 10000 W/(m^2*K)
  n_fuel_rings: 10
  n_clad_rings: 3

solver:
  two_phase: true
  void_model: chexal_lellouche
  subcooled_boiling: true
  chf_model: epri
  beta_mixing: 0.01
  max_outer_iter: 200
  tol_pressure: 1.0e-7
  tol_enthalpy: 1.0e-7

outputs:
  summary_json: true
  outlet_csv: true
  axial_csv: true
  vtk: true
  vtk_binary: true
  vtk_fuel_rods: true
  print_summary: true

neutronics:
  cross_sections: null
  batches: 100
  inactive: 20
  particles: 10000
  symmetry: full
  axial_mesh: match_th
  temperature_method: interpolation
  temperature_range: [500.0, 2200.0]
  temperature_tolerance: 1000.0
  entropy_mesh_enabled: true
  boundary_conditions:
    x_min: reflective
    x_max: reflective
    y_min: reflective
    y_max: reflective
    z_min: vacuum
    z_max: vacuum
  materials:
    fuel:
      enrichment_wt: 3.1
    coolant:
      boron_ppm: 1000.0
      s_alpha_beta: c_H_in_H2O
    gap: helium
    spacer_grid_default: zircaloy_4
    spacer_grid_end: inconel_718
    nozzle: ss304
    core_plate: ss304
  axial_structures:
    bottom_reflector: 20 cm
    top_reflector: 20 cm
    include_spacer_grids: true
  tallies:
    power_score: heating-local
    fuel_flux_2g: true
    energy_cutoff_ev: 0.625 eV
  depletion:
    enabled: false
    chain_file: null
    timesteps: []
    timestep_units: MWd/kg
    integrator: predictor
    th_coupling: per_step
    burnup_k_degradation: true

coupling:
  mode: openmc
  relaxation:
    scheme: picard
    omega: 0.5
    omega_min: 0.1
    omega_max: 1.0
  mapping:
    mode: one_to_one
    power_tol: 1.0e-12
  openmc:
    backend: auto
    run_immediately: false
    run_mode: coupled
    docker_image: openmc/openmc:latest
    doppler_formula: arnold_dannels
    convergence_mode: hierarchical
    max_iterations: 15
    tol_power: 1.0e-3
    tol_t_fuel_k: 0.5
    tol_rho_kg_m3: 0.5
    tol_keff_pcm: 5.0
    tol_rms_t_cool_k: 0.1
    use_mc_sigma: true
    plateau_enabled: true
    plateau_window: 3
    bypass_fraction: 0.0
    keep_statepoints: false
"""


OPENMC_CORE_TEMPLATE_YAML = """\
# ==============================================================================
# PySubchannel — Single-File OpenMC Coupled 3x3 Zooming Mini-Core Template
# ==============================================================================
# Prepare OpenMC files:   pysubchannel-openmc <this_file.yaml>
# Prepare & run coupled:  pysubchannel-openmc <this_file.yaml> --run [--backend surrogate]
# Standalone TH only:     pysubchannel run <this_file.yaml>

case:
  name: openmc_core_3x3_zooming
  description: "Single-file 3x3 PWR zooming mini-core coupled with OpenMC (baffle, reflector, RCCA)"
  schema_version: 1

geometry:
  type: core
  name: openmc_core_3x3_zooming
  core_mask:
    - "XXX"
    - "XXX"
    - "XXX"
  assembly_pitch: 215.0 mm
  n_z: 12
  symmetry: full
  default_fidelity: lumped_1ch
  zoom_assemblies:
    - [1, 1]
  boundary_mode: shared
  include_baffle_wall_friction: true
  assembly:
    preset: vera_17x17
    n_z: 12
    boundary_condition: symmetry
  bypass:
    enabled: true
    area_fraction: 0.06
    dh: 20 mm
    flow_fraction: 0.05
    gamma_heating_fraction: 0.01
  nozzles:
    lower:
      k_base: 1.8
    upper:
      k_base: 1.4
      spider:
        k_seated: 2.0
        blockage_seated: 0.25
        decay_fraction: 0.20
        spatial_mode: guide_tube_channels
        default_insertion: 0.0
        insertions:
          "1,1": 0.0

spacer_grids:
  preset: vera_17x17
  loss_model: rehme
  vane_pattern: checkerboard_swirl
  decay_superposition: max

operating:
  pressure_out: 15.513 MPa
  t_inlet: 565.0 K
  total_power: 160 MW
  total_mass_flow: 810 kg/s
  is_full_core_power: true
  is_full_core_flow: true
  radial_profile: cosine
  radial_peaking_factor: 1.25
  axial_profile: sine

fluid:
  source: auto

fuel:
  enabled: true
  fuel_material: uo2_vera
  clad_material: zircaloy_4
  r_fuel: 4.096 mm
  r_clad_inner: 4.180 mm
  r_clad_outer: 4.750 mm
  h_gap: 5678.3 W/(m^2*K)
  n_fuel_rings: 6
  n_clad_rings: 2

solver:
  two_phase: true
  void_model: chexal_lellouche
  inlet_bc_mode: uniform_pressure
  linear_solver: auto
  max_outer_iter: 100
  tol_pressure: 1.0e-6
  tol_enthalpy: 1.0e-6

outputs:
  summary_json: true
  outlet_csv: true
  vtk: true
  vtk_binary: true
  print_summary: true

neutronics:
  cross_sections: null
  batches: 100
  inactive: 25
  particles: 20000
  axial_mesh: match_th
  temperature_method: interpolation
  temperature_range: [500.0, 2200.0]
  temperature_tolerance: 1000.0
  entropy_mesh_enabled: true
  boundary_conditions:
    x_min: vacuum
    x_max: vacuum
    y_min: vacuum
    y_max: vacuum
    z_min: vacuum
    z_max: vacuum
  materials:
    fuel:
      enrichment_wt: 3.1
      assembly_enrichment_map:
        - [2.1, 2.6, 2.1]
        - [2.6, 3.1, 2.6]
        - [2.1, 2.6, 2.1]
    coolant:
      boron_ppm: 1000.0
      s_alpha_beta: c_H_in_H2O
    gap: helium
    spacer_grid_default: zircaloy_4
    spacer_grid_end: inconel_718
    nozzle: ss304
    core_plate: ss304
  core:
    coupling_granularity: match_th
    baffle_thickness: 2.22 cm
    baffle_material: ss304
    radial_reflector_thickness: 20 cm
  control_rods:
    enabled: true
    sync_with_spider: true
    absorber_material: ag_in_cd
    absorber_radius: 4.33 mm
    default_insertion: 0.0
  axial_structures:
    bottom_reflector: 20 cm
    top_reflector: 20 cm
    include_spacer_grids: true
  tallies:
    power_score: heating-local
    fuel_flux_2g: true
    energy_cutoff_ev: 0.625 eV
  depletion:
    enabled: false
    chain_file: null
    timesteps: []
    timestep_units: MWd/kg
    integrator: predictor
    th_coupling: per_step
    burnup_k_degradation: true

coupling:
  mode: openmc
  relaxation:
    scheme: aitken
    omega: 0.5
    omega_min: 0.1
    omega_max: 1.0
  openmc:
    backend: auto
    run_immediately: false
    run_mode: coupled
    docker_image: openmc/openmc:latest
    doppler_formula: arnold_dannels
    convergence_mode: hierarchical
    max_iterations: 15
    tol_power: 5.0e-3
    tol_t_fuel_k: 1.0
    tol_rho_kg_m3: 1.0
    tol_keff_pcm: 25.0
    tol_rms_t_cool_k: 0.2
    use_mc_sigma: true
    plateau_enabled: true
    plateau_window: 3
    bypass_fraction: 0.0
    keep_statepoints: false
"""


def list_templates() -> dict[str, str]:
    """Return `{preset_name: description + .yaml file}` for all official presets."""
    out = dict(list_template_names_map())
    out["openmc_bundle"] = "Single-file 5x5 PWR bundle coupled with OpenMC (neutronics + coupling sections)"
    out["openmc_core"] = "Single-file 3x3 zooming PWR mini-core coupled with OpenMC (baffle, reflector, RCCA)"
    return out


def get_preset_path(name: str) -> Path:
    """Return the filesystem path of an example `.yaml` file in `examples/` (supports 'banana')."""
    if not is_banana_token(name):
        path = resolve_example_path(name)
        if path is not None and path.is_file():
            return path

    spec = FieldSpec(
        name="example",
        kind="enum",
        summary=(
            "Example YAML file in `examples/<topic>/` or modular database template "
            "(`materials_db`, `grids_db`) in `src/pysubchannel/data/templates/`."
        ),
        choices=list_templates(),
        default="bundles/pwr_3x3",
        example="pysubchannel init bundles/pwr_3x3 -o case.yaml",
    )
    all_keys: list[str] = ["openmc_bundle", "openmc_core"]
    for e in list_examples():
        all_keys.append(e.id)
        all_keys.append(e.name)
    for t in list_db_templates().values():
        all_keys.append(t.name)
        all_keys.extend(t.aliases)
    issue = _make_banana_or_invalid_issue(
        spec,
        "example",
        name,
        f"Unknown example/template {name!r}.",
        {},
        suggestion=suggest_closest(name.strip().lower(), all_keys),
    )
    raise InputValidationError([issue])


def _parse_dakota(
    root: Mapping[str, Any],
    line_map: Mapping[str, int],
    issues: list[InputIssue],
) -> dict[str, Any] | None:
    """Validate optional top-level `dakota:` (or `optimization:` alias) study block.

    Keeps zero imports from `pysubchannel.optimization` to avoid circular dependencies.
    """
    has_dk = "dakota" in root and root["dakota"] is not None
    has_opt = "optimization" in root and root["optimization"] is not None
    if not has_dk and not has_opt:
        return None
    if has_dk and has_opt:
        issues.append(
            _make_banana_or_invalid_issue(
                TOP_LEVEL_SCHEMA["dakota"],
                "dakota",
                root["dakota"],
                "Specify either `dakota:` or its alias `optimization:`, not both simultaneously.",
                line_map,
            )
        )
        return None

    key = "dakota" if has_dk else "optimization"
    raw = root[key]
    if is_banana_token(raw):
        issues.append(
            _make_banana_or_invalid_issue(
                TOP_LEVEL_SCHEMA[key],
                key,
                raw,
                f"'banana' query for section `{key}`.",
                line_map,
            )
        )
        return None
    if not isinstance(raw, Mapping):
        issues.append(
            _make_banana_or_invalid_issue(
                TOP_LEVEL_SCHEMA[key],
                key,
                raw,
                f"Section `{key}` must be a YAML mapping.",
                line_map,
            )
        )
        return None

    issues.extend(unknown_keys_issues(raw, DAKOTA_FIELDS, key, line_map))

    # Banana checks & enum validation for key top-level scalar fields
    for enum_key in ("pareto_selection", "artifact_policy"):
        if enum_key in raw and raw[enum_key] is not None:
            val = raw[enum_key]
            spec = DAKOTA_FIELDS[enum_key]
            if is_banana_token(val):
                issues.append(
                    _make_banana_or_invalid_issue(
                        spec, f"{key}.{enum_key}", val, f"'banana' query for `{key}.{enum_key}`.", line_map
                    )
                )
            elif spec.choices and str(val).strip().lower() not in spec.choices:
                issues.append(
                    _make_banana_or_invalid_issue(
                        spec,
                        f"{key}.{enum_key}",
                        val,
                        f"Invalid value for `{key}.{enum_key}`: {val!r}.",
                        line_map,
                        suggestion=suggest_closest(str(val).strip().lower(), list(spec.choices.keys())),
                    )
                )

    # Validate algorithm section
    if "algorithm" in raw and raw["algorithm"] is not None:
        algo = raw["algorithm"]
        if is_banana_token(algo) or not isinstance(algo, Mapping):
            issues.append(
                _make_banana_or_invalid_issue(
                    DAKOTA_FIELDS["algorithm"], f"{key}.algorithm", algo, f"Section `{key}.algorithm` must be a mapping.", line_map
                )
            )
        else:
            issues.extend(unknown_keys_issues(algo, DAKOTA_ALGORITHM_FIELDS, f"{key}.algorithm", line_map))
            if "method" in algo and algo["method"] is not None:
                mval = algo["method"]
                mspec = DAKOTA_ALGORITHM_FIELDS["method"]
                if is_banana_token(mval):
                    issues.append(
                        _make_banana_or_invalid_issue(
                            mspec, f"{key}.algorithm.method", mval, f"'banana' query for `{key}.algorithm.method`.", line_map
                        )
                    )
                elif mspec.choices and str(mval).strip().lower() not in mspec.choices:
                    issues.append(
                        _make_banana_or_invalid_issue(
                            mspec,
                            f"{key}.algorithm.method",
                            mval,
                            f"Unknown method {mval!r} in `{key}.algorithm.method`.",
                            line_map,
                            suggestion=suggest_closest(str(mval).strip().lower(), list(mspec.choices.keys())),
                        )
                    )

    # Validate execution section
    if "execution" in raw and raw["execution"] is not None:
        exe = raw["execution"]
        if is_banana_token(exe) or not isinstance(exe, Mapping):
            issues.append(
                _make_banana_or_invalid_issue(
                    DAKOTA_FIELDS["execution"], f"{key}.execution", exe, f"Section `{key}.execution` must be a mapping.", line_map
                )
            )
        else:
            issues.extend(unknown_keys_issues(exe, DAKOTA_EXECUTION_FIELDS, f"{key}.execution", line_map))
            for ekey in ("engine", "artifact_policy"):
                if ekey in exe and exe[ekey] is not None:
                    ev = exe[ekey]
                    espec = DAKOTA_EXECUTION_FIELDS[ekey]
                    if is_banana_token(ev):
                        issues.append(
                            _make_banana_or_invalid_issue(
                                espec, f"{key}.execution.{ekey}", ev, f"'banana' query for `{key}.execution.{ekey}`.", line_map
                            )
                        )
                    elif espec.choices and str(ev).strip().lower() not in espec.choices:
                        issues.append(
                            _make_banana_or_invalid_issue(
                                espec,
                                f"{key}.execution.{ekey}",
                                ev,
                                f"Invalid value {ev!r} for `{key}.execution.{ekey}`.",
                                line_map,
                                suggestion=suggest_closest(str(ev).strip().lower(), list(espec.choices.keys())),
                            )
                        )

    # Validate variables list
    if "variables" in raw and raw["variables"] is not None:
        vlist = raw["variables"]
        if is_banana_token(vlist) or not isinstance(vlist, Sequence) or isinstance(vlist, (str, bytes)):
            issues.append(
                _make_banana_or_invalid_issue(
                    DAKOTA_FIELDS["variables"], f"{key}.variables", vlist, f"`{key}.variables` must be a list.", line_map
                )
            )
        else:
            for idx, vitem in enumerate(vlist):
                vpath = f"{key}.variables[{idx}]"
                if not isinstance(vitem, Mapping):
                    issues.append(
                        _make_banana_or_invalid_issue(
                            DAKOTA_FIELDS["variables"], vpath, vitem, f"`{vpath}` must be a mapping.", line_map
                        )
                    )
                    continue
                issues.extend(unknown_keys_issues(vitem, DAKOTA_VARIABLE_FIELDS, vpath, line_map))
                if not str(vitem.get("name", "")).strip():
                    issues.append(
                        _make_missing_issue(DAKOTA_VARIABLE_FIELDS["name"], f"{vpath}.name")
                    )
                for ekey in ("type", "role", "db_source", "distribution"):
                    if ekey in vitem and vitem[ekey] is not None:
                        ev = vitem[ekey]
                        espec = DAKOTA_VARIABLE_FIELDS[ekey]
                        if is_banana_token(ev) or (
                            espec.choices and str(ev).strip().lower() not in espec.choices
                        ):
                            issues.append(
                                _make_banana_or_invalid_issue(
                                    espec,
                                    f"{vpath}.{ekey}",
                                    ev,
                                    f"Invalid or 'banana' value {ev!r} for `{vpath}.{ekey}`.",
                                    line_map,
                                )
                            )

    # Validate responses list
    if "responses" in raw and raw["responses"] is not None:
        rlist = raw["responses"]
        if is_banana_token(rlist) or not isinstance(rlist, Sequence) or isinstance(rlist, (str, bytes)):
            issues.append(
                _make_banana_or_invalid_issue(
                    DAKOTA_FIELDS["responses"], f"{key}.responses", rlist, f"`{key}.responses` must be a list.", line_map
                )
            )
        else:
            for idx, ritem in enumerate(rlist):
                rpath = f"{key}.responses[{idx}]"
                if not isinstance(ritem, Mapping):
                    issues.append(
                        _make_banana_or_invalid_issue(
                            DAKOTA_FIELDS["responses"], rpath, ritem, f"`{rpath}` must be a mapping.", line_map
                        )
                    )
                    continue
                issues.extend(unknown_keys_issues(ritem, DAKOTA_RESPONSE_FIELDS, rpath, line_map))
                if not str(ritem.get("name", "")).strip():
                    issues.append(
                        _make_missing_issue(DAKOTA_RESPONSE_FIELDS["name"], f"{rpath}.name")
                    )
                for ekey in ("kind", "sense"):
                    if ekey in ritem and ritem[ekey] is not None:
                        ev = ritem[ekey]
                        espec = DAKOTA_RESPONSE_FIELDS[ekey]
                        if is_banana_token(ev) or (
                            espec.choices and str(ev).strip().lower() not in espec.choices
                        ):
                            issues.append(
                                _make_banana_or_invalid_issue(
                                    espec,
                                    f"{rpath}.{ekey}",
                                    ev,
                                    f"Invalid or 'banana' value {ev!r} for `{rpath}.{ekey}`.",
                                    line_map,
                                )
                            )

    return copy.deepcopy(dict(raw))


def generate_template(template_name: str = "bundles/pwr_3x3", *, strip_example_flag: bool = False) -> str:
    """Read and return the commented YAML text of an example in `examples/` or database template."""
    if not is_banana_token(template_name):
        if template_name.strip().lower() == "openmc_bundle":
            return OPENMC_BUNDLE_TEMPLATE_YAML
        if template_name.strip().lower() == "openmc_core":
            return OPENMC_CORE_TEMPLATE_YAML
        db_path = resolve_db_template_path(template_name)
        if db_path is not None and db_path.is_file():
            text = db_path.read_text(encoding="utf-8")
            return strip_example_flag_from_yaml(text, keep_as_example=False) if strip_example_flag else text
    path = get_preset_path(template_name)
    text, _ = read_example_text(str(path))
    return strip_example_flag_from_yaml(text, keep_as_example=False) if strip_example_flag else text


def load_input(path: str | Path) -> SimulationInput:
    """High-level shortcut to load and validate a single YAML/JSON input file."""
    return SimulationInput.from_file(path)


def validate_input(source: str | Path | Mapping[str, Any]) -> SimulationInput:
    """Validate a file path or dictionary, returning ``SimulationInput`` or raising ``InputValidationError``."""
    if isinstance(source, Mapping):
        return SimulationInput.from_dict(source)
    return SimulationInput.from_file(source)


def resolve_core_mask_array(core: CoreGeometryInput) -> np.ndarray:
    """Convert immutable ``core.core_mask`` into a 2D boolean NumPy array."""
    return np.asarray(core.core_mask, dtype=np.bool_)
