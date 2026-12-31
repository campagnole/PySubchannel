"""Pydantic v2 configuration schemas and deterministic physics/geometry validators (Ring 3).

Models mirror the sequential PySubchannel workflow:
  AssemblyPresetConfig -> FullCorePresetConfig -> CouplingPresetConfig -> ResolvedRunConfig
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from pysubchannel.closures import ModelRegistry
from pysubchannel.config.feature_flags import FeatureFlags, get_feature_flags

_SOLVER_MODEL_FIELDS: dict[str, str] = {
    "friction_model": "friction",
    "heat_transfer_model": "heat_transfer",
    "boiling_htc_model": "boiling_heat_transfer",
    "void_model": "void_fraction",
    "subcooled_boiling_model": "subcooled_boiling",
    "two_phase_friction_model": "two_phase_friction",
    "two_phase_mixing_model": "two_phase_mixing",
    "void_drift_model": "void_drift",
    "chf_model": "chf",
}


def _validate_registered_model_selections(
    solver: Mapping[str, Any] | None,
    spacer_grids: Mapping[str, Any] | None = None,
) -> None:
    """Validate closure model names dynamically against ``ModelRegistry``."""
    if isinstance(solver, Mapping):
        for field_name, category in _SOLVER_MODEL_FIELDS.items():
            raw = solver.get(field_name)
            if raw is None or raw == "":
                continue
            key = str(raw).strip().lower()
            valid = ModelRegistry.list_models(category)
            if key not in valid:
                raise ValueError(
                    f"Invalid solver.{field_name}='{raw}'. Registered '{category}' models: {valid}."
                )

    if isinstance(spacer_grids, Mapping):
        for field_name, category in (
            ("loss_model", "spacer_grid_loss"),
            ("mixing_decay_model", "spacer_grid_mixing"),
        ):
            raw = spacer_grids.get(field_name)
            if raw is None or raw == "":
                continue
            key = str(raw).strip().lower()
            valid = ModelRegistry.list_models(category)
            if key not in valid:
                raise ValueError(
                    f"Invalid spacer_grids.{field_name}='{raw}'. "
                    f"Registered '{category}' models: {valid}."
                )
        items = spacer_grids.get("items")
        if isinstance(items, list):
            for idx, item in enumerate(items):
                if not isinstance(item, Mapping):
                    continue
                for field_name, category in (
                    ("loss_model", "spacer_grid_loss"),
                    ("mixing_decay_model", "spacer_grid_mixing"),
                ):
                    raw = item.get(field_name)
                    if raw is None or raw == "":
                        continue
                    key = str(raw).strip().lower()
                    valid = ModelRegistry.list_models(category)
                    if key not in valid:
                        raise ValueError(
                            f"Invalid spacer_grids.items[{idx}].{field_name}='{raw}'. "
                            f"Registered '{category}' models: {valid}."
                        )

STANDARD_COOLANTS: frozenset[str] = frozenset({"light_water", "heavy_water", "custom_npz"})
EXPERIMENTAL_COOLANTS: frozenset[str] = frozenset({"helium", "co2", "nitrogen", "air", "ammonia"})
ALL_COOLANTS: frozenset[str] = STANDARD_COOLANTS | EXPERIMENTAL_COOLANTS

COOLANT_ALIASES: dict[str, str] = {
    "h2o": "light_water",
    "water": "light_water",
    "light_water": "light_water",
    "pwr_water": "light_water",
    "d2o": "heavy_water",
    "heavy_water": "heavy_water",
    "heavywater": "heavy_water",
    "custom": "custom_npz",
    "custom_npz": "custom_npz",
    "npz": "custom_npz",
    "file": "custom_npz",
    "he": "helium",
    "helium": "helium",
    "co2": "co2",
    "carbondioxide": "co2",
    "carbon_dioxide": "co2",
    "n2": "nitrogen",
    "nitrogen": "nitrogen",
    "air": "air",
    "nh3": "ammonia",
    "ammonia": "ammonia",
}


def canonicalize_coolant_name(raw: str) -> str:
    key = raw.strip().lower().replace("-", "_").replace(" ", "_")
    return COOLANT_ALIASES.get(key, key)


class AssemblyCompatibilityError(ValueError):
    """Raised when multiple assemblies in a core fail exact envelope compatibility checks."""


class NozzleConfig(BaseModel):
    """Lower or upper fuel assembly end-nozzle specification (strict SI)."""

    model_config = ConfigDict(extra="allow")

    k_loss: float = Field(default=0.0, ge=0.0, description="Base form loss coefficient K [-]")
    blockage_ratio: float = Field(default=0.0, ge=0.0, lt=1.0, description="Nozzle blockage ratio [-]")
    length_m: float = Field(default=0.0, ge=0.0, description="Axial nozzle length [m]")
    geometry_type: str = Field(default="standard", description="Nozzle geometry identifier")
    mass_kg: float = Field(default=0.0, ge=0.0, description="Homogenized structural mass [kg] (for neutronics)")
    bypass_k_loss: float | None = Field(default=None, ge=0.0)


class CoolantConfig(BaseModel):
    """Coolant definition with optional experimental single-phase CoolProp support."""

    model_config = ConfigDict(extra="allow")

    coolant_type: str = Field(default="light_water", description="Coolant medium identifier")
    source: Literal["auto", "iapws", "analytic", "file"] = Field(default="auto")
    cache_path: str | None = Field(default=None)
    constant_properties: bool = Field(default=False)
    boron_ppm: float = Field(default=0.0, ge=0.0, le=10000.0)
    p_min: float | None = Field(default=None, gt=0.0)
    p_max: float | None = Field(default=None, gt=0.0)
    h_min: float | None = Field(default=None)
    h_max: float | None = Field(default=None)

    @field_validator("coolant_type", mode="before")
    @classmethod
    def _normalize_coolant(cls, v: Any) -> str:
        name = canonicalize_coolant_name(str(v or "light_water"))
        if name not in ALL_COOLANTS:
            raise ValueError(
                f"Unknown coolant '{v}'. Valid standard coolants: {sorted(STANDARD_COOLANTS)}."
            )
        return name

    @model_validator(mode="after")
    def _validate_coolant_constraints(self) -> CoolantConfig:
        if self.coolant_type == "custom_npz" and not self.cache_path and self.source == "file":
            raise ValueError("`cache_path` (.npz FluidTable2D path) is required when coolant_type='custom_npz' and source='file'.")
        if self.p_min is not None and self.p_max is not None and self.p_min >= self.p_max:
            raise ValueError(f"fluid p_min ({self.p_min}) must be strictly less than p_max ({self.p_max}).")
        if self.h_min is not None and self.h_max is not None and self.h_min >= self.h_max:
            raise ValueError(f"fluid h_min ({self.h_min}) must be strictly less than h_max ({self.h_max}).")
        return self

    def is_experimental(self) -> bool:
        return self.coolant_type in EXPERIMENTAL_COOLANTS

    def requires_single_phase(self) -> bool:
        return self.coolant_type in EXPERIMENTAL_COOLANTS

    def validate_against_flags(self, flags: FeatureFlags | None = None) -> None:
        eff = flags if flags is not None else get_feature_flags()
        if self.is_experimental() and not eff.enable_experimental_coolants:
            raise ValueError(
                f"Coolant '{self.coolant_type}' is an experimental single-phase CoolProp coolant "
                "disabled by default. Set PYSUBCHANNEL_ENABLE_EXPERIMENTAL_COOLANTS=1 to enable it."
            )


class AssemblyPresetConfig(BaseModel):
    """Complete reusable Fuel Assembly preset (geometry, nozzles, grids, lattice, materials)."""

    model_config = ConfigDict(extra="allow")

    preset_type: Literal["assembly"] = "assembly"
    name: str = Field(..., min_length=1)
    description: str = ""

    # Lattice & envelope geometry (SI)
    n_rods: int = Field(default=17, ge=1, le=25)
    pitch_m: float = Field(default=12.6e-3, gt=0.0)
    rod_diameter_m: float = Field(default=9.5e-3, gt=0.0)
    active_height_m: float = Field(default=3.6576, gt=0.0)
    n_z: int = Field(default=24, ge=1, le=500)
    wall_distance_m: float | None = Field(default=None, gt=0.0)
    assembly_width_m: float | None = Field(default=None, gt=0.0)
    boundary_condition: Literal["wall", "symmetry"] = "wall"

    # End nozzles
    lower_nozzle: NozzleConfig = Field(default_factory=NozzleConfig)
    upper_nozzle: NozzleConfig = Field(default_factory=NozzleConfig)

    # Guide tubes & explicit control rods
    guide_tube_arrangement: str = Field(default="none")
    guide_tube_positions: list[tuple[int, int]] = Field(default_factory=list)
    guide_tube_diameter_m: float | None = Field(default=None, gt=0.0)
    control_rod_positions: list[tuple[int, int]] = Field(default_factory=list)

    # Spacer grids (full PySubchannel spacer_grids dict)
    spacer_grids: dict[str, Any] = Field(default_factory=lambda: {"preset": "none", "n_grids": 0})

    # Materials
    coolant: CoolantConfig = Field(default_factory=CoolantConfig)
    fuel_material: str = Field(default="uo2_95td")
    clad_material: str = Field(default="zircaloy_4")
    fuel: dict[str, Any] = Field(default_factory=lambda: {"enabled": True})

    # Standalone execution defaults
    operating: dict[str, Any] = Field(default_factory=dict)
    solver: dict[str, Any] = Field(default_factory=dict)
    transient: dict[str, Any] | None = None

    @property
    def effective_wall_distance_m(self) -> float:
        if self.wall_distance_m is not None:
            return float(self.wall_distance_m)
        return 0.5 * float(self.pitch_m)

    @property
    def lateral_width_m(self) -> float:
        """Outer lateral envelope width [m] of the fuel assembly."""
        if self.assembly_width_m is not None:
            return float(self.assembly_width_m)
        return float((self.n_rods - 1) * self.pitch_m + 2.0 * self.effective_wall_distance_m)

    @property
    def total_axial_length_m(self) -> float:
        """Total assembly axial length [m]: lower nozzle + active height + upper nozzle."""
        return float(
            self.lower_nozzle.length_m + self.active_height_m + self.upper_nozzle.length_m
        )

    @model_validator(mode="after")
    def _validate_geometry_invariants(self) -> AssemblyPresetConfig:
        if self.rod_diameter_m >= self.pitch_m:
            raise ValueError(
                f"rod_diameter_m ({self.rod_diameter_m}) must be strictly less than pitch_m ({self.pitch_m})."
            )
        if self.guide_tube_diameter_m is not None and self.guide_tube_diameter_m >= self.pitch_m:
            raise ValueError(
                f"guide_tube_diameter_m ({self.guide_tube_diameter_m}) must be < pitch_m ({self.pitch_m})."
            )
        gt_set: set[tuple[int, int]] = set()
        for r, c in self.guide_tube_positions:
            if not (0 <= r < self.n_rods and 0 <= c < self.n_rods):
                raise ValueError(
                    f"Guide tube position ({r}, {c}) is out of bounds for {self.n_rods}x{self.n_rods} lattice."
                )
            gt_set.add((int(r), int(c)))
        for r, c in self.control_rod_positions:
            coord = (int(r), int(c))
            if not (0 <= r < self.n_rods and 0 <= c < self.n_rods):
                raise ValueError(
                    f"Control rod position {coord} is out of bounds for {self.n_rods}x{self.n_rods} lattice."
                )
            if gt_set and coord not in gt_set:
                raise ValueError(
                    f"Control rod position {coord} must be designated on an existing guide tube position."
                )
        _validate_registered_model_selections(self.solver, self.spacer_grids)
        return self


class CoreLateralThermalBCConfig(BaseModel):
    """Full-core outer-perimeter thermal boundary condition (§12.12.3)."""

    model_config = ConfigDict(extra="allow")

    mode: Literal["adiabatic", "lateral_heat_loss"] = "adiabatic"
    loss_model: Literal["convective", "fixed_flux", "fixed_power"] = "convective"
    u_ext_w_m2k: float = Field(default=0.0, ge=0.0)
    t_amb_k: float = Field(default=323.15, gt=0.0)
    q_flux_w_m2: float = Field(default=0.0, ge=0.0)
    total_loss_w: float = Field(default=0.0, ge=0.0)
    loss_fraction: float | None = Field(default=None, ge=0.0, lt=1.0)
    max_picard_iter: int = Field(default=12, ge=1, le=100)
    tol_rel: float = Field(default=1.0e-6, gt=0.0)

    @model_validator(mode="after")
    def _validate_heat_loss_params(self) -> CoreLateralThermalBCConfig:
        if self.mode == "lateral_heat_loss":
            if self.loss_model == "convective" and self.u_ext_w_m2k <= 0.0:
                raise ValueError(
                    "Convective lateral_heat_loss requires u_ext_w_m2k > 0 W/(m^2*K)."
                )
            if self.loss_model == "fixed_flux" and self.q_flux_w_m2 <= 0.0:
                raise ValueError(
                    "Fixed-flux lateral_heat_loss requires q_flux_w_m2 > 0 W/m^2."
                )
            if self.loss_model == "fixed_power":
                has_w = self.total_loss_w > 0.0
                has_f = self.loss_fraction is not None and self.loss_fraction > 0.0
                if not (has_w or has_f):
                    raise ValueError(
                        "Fixed-power lateral_heat_loss requires total_loss_w > 0 W or loss_fraction > 0."
                    )
        return self


class CoreInletFlowConfig(BaseModel):
    """Full-core inlet flow distribution specification (§12.12.4)."""

    model_config = ConfigDict(extra="allow")

    mode: Literal["uniform", "imported", "center_deviation"] = "uniform"
    center_deviation_pct: float = Field(default=0.0, gt=-100.0, lt=100.0)
    center_deviation_shape: Literal["linear", "parabolic", "cosine"] = "linear"
    imported_factors: dict[str, float] = Field(default_factory=dict)
    imported_text: str | None = None
    imported_file: str | None = None


class FullCorePresetConfig(BaseModel):
    """Reusable Full Reactor core configuration referencing one or more Assembly Presets."""

    model_config = ConfigDict(extra="allow")

    preset_type: Literal["full_core"] = "full_core"
    name: str = Field(..., min_length=1)
    description: str = ""

    # Core layout & multi-assembly references
    assembly_presets: dict[str, str | dict[str, Any]] = Field(default_factory=dict)
    core_mask: list[str] | list[list[int]] | None = None
    n_assemblies_side: int | None = Field(default=None, ge=1, le=25)
    assembly_type_map: dict[str, str] | list[str] | None = None
    symmetry: Literal["quarter", "full"] = "quarter"
    default_fidelity: Literal["lumped_1ch", "lumped_4ch", "pin_by_pin"] = "lumped_1ch"
    zoom_assemblies: list[tuple[int, int]] = Field(default_factory=list)
    boundary_mode: Literal["shared", "split"] = "shared"
    n_z: int = Field(default=12, ge=1, le=500)

    # Core-level physical conditions (explicitly overriding assembly coolant)
    coolant_override: CoolantConfig = Field(default_factory=CoolantConfig)
    pressure_out_pa: float = Field(default=15.5e6, gt=0.0)
    t_inlet_k: float = Field(default=565.0, gt=0.0)
    total_power_w: float = Field(default=3411.0e6, ge=0.0)
    total_mass_flow_kg_s: float = Field(default=17400.0, gt=0.0)
    thermal_bc: CoreLateralThermalBCConfig = Field(default_factory=CoreLateralThermalBCConfig)
    inlet_flow: CoreInletFlowConfig = Field(default_factory=CoreInletFlowConfig)
    radial_profile: str = Field(default="cosine")
    axial_profile: str = Field(default="sine")
    axial_sine_shift: float = Field(default=0.0, ge=-0.45, le=0.45)
    axial_poly_coeffs: list[float] | None = Field(default=None)
    axial_poly_coord: Literal["normalized", "z_m"] = "normalized"
    nozzles: dict[str, Any] = Field(default_factory=dict)
    bypass: dict[str, Any] = Field(default_factory=dict)
    solver: dict[str, Any] = Field(default_factory=dict)
    transient: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _validate_core_models(self) -> FullCorePresetConfig:
        _validate_registered_model_selections(self.solver)
        return self


class FuelComponentFraction(BaseModel):
    """Single component inside a multi-material fuel mixture (e.g., UO2 + Gd2O3)."""

    model_config = ConfigDict(extra="allow")

    material: str = Field(..., min_length=1)
    fraction: float = Field(..., gt=0.0, le=100.0)
    unit: Literal["wt_pct", "at_pct", "fraction"] = "wt_pct"
    enrichment_wt: float | None = Field(default=None, ge=0.0, le=100.0)


class FuelMaterialZoneConfig(BaseModel):
    """Named fuel material zone supporting single or multi-component blends."""

    model_config = ConfigDict(extra="allow")

    name: str = Field(..., min_length=1)
    enrichment_wt: float | None = Field(default=None, ge=0.0, le=100.0)
    density_g_cm3: float | None = Field(default=None, gt=0.0)
    components: list[FuelComponentFraction] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_component_fractions_sum(self) -> FuelMaterialZoneConfig:
        if not self.components:
            return self
        units = {c.unit for c in self.components}
        if len(units) > 1:
            raise ValueError(
                f"Fuel material zone '{self.name}' mixes incompatible fraction units {sorted(units)}. "
                "Use a single unit ('wt_pct', 'at_pct', or 'fraction') across all components."
            )
        unit = next(iter(units))
        total = sum(float(c.fraction) for c in self.components)
        expected = 1.0 if unit == "fraction" else 100.0
        tol = 1.0e-5 if unit == "fraction" else 1.0e-3
        if abs(total - expected) > tol:
            raise ValueError(
                f"Fuel material zone '{self.name}' component fractions sum to {total:.6g} "
                f"(expected {expected:g} for unit='{unit}')."
            )
        return self


class TransportSettingsConfig(BaseModel):
    """Monte Carlo transport batch/particle settings shared by OpenMC and Serpent."""

    model_config = ConfigDict(extra="allow")

    inactive_batches: int = Field(default=20, ge=1)
    total_batches: int = Field(default=100, ge=2)
    particles_per_batch: int = Field(default=10000, ge=100)
    seed: int | None = None
    threads: int | None = Field(default=None, ge=1)
    temperature_method: Literal["interpolation", "nearest"] = "interpolation"
    temperature_range: tuple[float, float] = (300.0, 2500.0)
    boundary_conditions: dict[str, str] = Field(
        default_factory=lambda: {
            "x_min": "reflective",
            "x_max": "reflective",
            "y_min": "reflective",
            "y_max": "reflective",
            "z_min": "vacuum",
            "z_max": "vacuum",
        }
    )

    @property
    def active_batches(self) -> int:
        return self.total_batches - self.inactive_batches

    @model_validator(mode="after")
    def _validate_batches(self) -> TransportSettingsConfig:
        if self.inactive_batches >= self.total_batches:
            raise ValueError(
                f"inactive_batches ({self.inactive_batches}) must be strictly less than "
                f"total_batches ({self.total_batches})."
            )
        return self


class DepletionSettingsConfig(BaseModel):
    """Burnup / depletion configuration for coupled neutronics runs."""

    model_config = ConfigDict(extra="allow")

    enabled: bool = False
    chain_file: str | None = None
    timesteps: list[float] = Field(default_factory=list)
    timestep_units: Literal["MWd/kg", "d", "h", "s"] = "MWd/kg"
    normalization_mode: Literal["fission-q", "energy-deposition"] = "fission-q"
    integrator: Literal["predictor", "cecm", "epc_rk4", "cf4", "si_celi"] = "predictor"
    th_coupling: Literal["per_step", "boc_fixed"] = "per_step"
    boron_ppm_schedule: list[float] | None = None
    burnup_k_degradation: bool = True

    @model_validator(mode="after")
    def _validate_depletion(self) -> DepletionSettingsConfig:
        if self.enabled:
            if not self.timesteps:
                raise ValueError("Depletion is enabled but `timesteps` is empty.")
            if any(not math.isfinite(t) or t <= 0.0 for t in self.timesteps):
                raise ValueError("All depletion `timesteps` must be finite and strictly positive.")
        return self


class CouplingPresetConfig(BaseModel):
    """Complete reusable OpenMC / Serpent neutronics-TH coupling preset."""

    model_config = ConfigDict(extra="allow")

    preset_type: Literal["coupling"] = "coupling"
    name: str = Field(..., min_length=1)
    description: str = ""

    engine: Literal["openmc", "serpent"] = "openmc"
    cross_sections: str | None = None
    mapping_strategy: Literal["one_to_one", "lumped"] = "one_to_one"

    # Multi-material fuel zones & lattice assignments
    fuel_materials: list[FuelMaterialZoneConfig] = Field(default_factory=list)
    pin_material_map: list[list[str]] | None = None
    assembly_material_map: dict[str, str] = Field(default_factory=dict)

    # Monte Carlo transport & burnup
    transport: TransportSettingsConfig = Field(default_factory=TransportSettingsConfig)
    depletion: DepletionSettingsConfig = Field(default_factory=DepletionSettingsConfig)

    # Relaxation & convergence
    relaxation_scheme: Literal["picard", "robbins_monro", "aitken"] = "aitken"
    relaxation_omega: float = Field(default=0.5, gt=0.0, le=1.0)
    max_iterations: int = Field(default=20, ge=1, le=500)
    tol_keff_pcm: float = Field(default=25.0, gt=0.0)
    tol_power: float = Field(default=5.0e-3, gt=0.0)
    tol_t_fuel_k: float = Field(default=1.0, gt=0.0)
    tol_t_cool_k: float = Field(default=0.1, gt=0.0)

    # Engine-specific sections
    openmc: dict[str, Any] = Field(default_factory=dict)
    serpent: dict[str, Any] = Field(default_factory=dict)
    materials: dict[str, Any] = Field(default_factory=dict)
    axial_structures: dict[str, Any] = Field(default_factory=dict)
    tallies: dict[str, Any] = Field(default_factory=dict)


def validate_multi_assembly_compatibility(
    assemblies: Mapping[str, AssemblyPresetConfig],
    *,
    tol_m: float = 1.0e-6,
) -> dict[str, Any]:
    """Strictly validate that all selected assemblies share exact total axial length and outer box width.

    Internal characteristics (rod count, pitch, rod diameter, active height, spacer grids,
    guide tubes, control rods, fuel/cladding materials) are explicitly allowed to differ;
    differing active heights or spacer-grid elevations are flagged so the core builder
    applies conservative Nearest-Projection / Shape-Function axial coupling.
    """
    if not assemblies:
        raise AssemblyCompatibilityError("At least one assembly preset is required for Full Reactor validation.")

    items = list(assemblies.items())
    ref_name, ref_assy = items[0]
    ref_len = ref_assy.total_axial_length_m
    ref_width = ref_assy.lateral_width_m
    ref_active_h = ref_assy.active_height_m
    ref_grids_sig = _spacer_grid_signature(ref_assy.spacer_grids)

    mismatches: list[str] = []
    non_conforming_axial = False
    per_assembly: dict[str, dict[str, float]] = {}

    for name, assy in items:
        cur_len = assy.total_axial_length_m
        cur_width = assy.lateral_width_m
        per_assembly[name] = {
            "total_axial_length_m": cur_len,
            "active_height_m": assy.active_height_m,
            "lower_nozzle_length_m": assy.lower_nozzle.length_m,
            "upper_nozzle_length_m": assy.upper_nozzle.length_m,
            "lateral_width_m": cur_width,
        }
        d_len = abs(cur_len - ref_len)
        d_wid = abs(cur_width - ref_width)
        if d_len > tol_m:
            mismatches.append(
                f"Total axial length mismatch for assembly '{name}': "
                f"{cur_len:.6f} m vs reference '{ref_name}' {ref_len:.6f} m "
                f"(|ΔL| = {d_len * 1e3:.4f} mm > tolerance {tol_m * 1e3:.4f} mm)."
            )
        if d_wid > tol_m:
            mismatches.append(
                f"Outer lateral width mismatch for assembly '{name}': "
                f"{cur_width * 1e3:.4f} mm vs reference '{ref_name}' {ref_width * 1e3:.4f} mm "
                f"(|ΔW| = {d_wid * 1e3:.4f} mm > tolerance {tol_m * 1e3:.4f} mm)."
            )
        if abs(assy.active_height_m - ref_active_h) > tol_m:
            non_conforming_axial = True
        if _spacer_grid_signature(assy.spacer_grids) != ref_grids_sig:
            non_conforming_axial = True

    if mismatches:
        raise AssemblyCompatibilityError(
            "Incompatible multi-assembly core geometry — execution blocked:\n  - "
            + "\n  - ".join(mismatches)
        )

    return {
        "compatible": True,
        "reference_assembly": ref_name,
        "total_axial_length_m": ref_len,
        "lateral_width_m": ref_width,
        "non_conforming_axial_mesh": non_conforming_axial,
        "axial_coupling_method": (
            "nearest_projection_shape_function" if non_conforming_axial else "conforming"
        ),
        "assemblies": per_assembly,
    }


def _spacer_grid_signature(sg: Mapping[str, Any] | None) -> tuple[Any, ...]:
    if not sg:
        return ()
    preset = str(sg.get("preset", "none")).lower()
    n_grids = int(sg.get("n_grids", 0) or 0)
    items = sg.get("items") or []
    z_list = tuple(
        round(float(it.get("z_center", 0.0)), 6)
        for it in items
        if isinstance(it, Mapping) and it.get("z_center") is not None
    )
    return (preset, n_grids, z_list)
