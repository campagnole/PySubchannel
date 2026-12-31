"""Unified configuration schema, preset manager, flow generators, and single-file compiler (Ring 3)."""

from __future__ import annotations

from pysubchannel.config.feature_flags import FeatureFlags, get_feature_flags
from pysubchannel.config.flow_profile import (
    VALID_DEVIATION_SHAPES,
    generate_center_deviation_flow_factors,
    parse_imported_flow_profile,
)
from pysubchannel.config.presets import (
    BUILTIN_PRESETS_ROOT,
    VALID_PRESET_CATEGORIES,
    PresetCategory,
    PresetManager,
    normalize_preset_category,
    sanitize_preset_id,
    validate_preset_payload,
)
from pysubchannel.config.resolver import (
    CompiledRunInput,
    RunFilePaths,
    allocate_run_paths,
    compile_resolved_input,
    deep_merge_dicts,
    sanitize_run_name,
)
from pysubchannel.config.schema import (
    ALL_COOLANTS,
    EXPERIMENTAL_COOLANTS,
    STANDARD_COOLANTS,
    AssemblyCompatibilityError,
    AssemblyPresetConfig,
    CoolantConfig,
    CoreInletFlowConfig,
    CoreLateralThermalBCConfig,
    CouplingPresetConfig,
    DepletionSettingsConfig,
    FuelComponentFraction,
    FuelMaterialZoneConfig,
    FullCorePresetConfig,
    NozzleConfig,
    TransportSettingsConfig,
    canonicalize_coolant_name,
    validate_multi_assembly_compatibility,
)

__all__ = [
    "ALL_COOLANTS",
    "BUILTIN_PRESETS_ROOT",
    "EXPERIMENTAL_COOLANTS",
    "STANDARD_COOLANTS",
    "VALID_DEVIATION_SHAPES",
    "VALID_PRESET_CATEGORIES",
    "AssemblyCompatibilityError",
    "AssemblyPresetConfig",
    "CompiledRunInput",
    "CoolantConfig",
    "CoreInletFlowConfig",
    "CoreLateralThermalBCConfig",
    "CouplingPresetConfig",
    "DepletionSettingsConfig",
    "FeatureFlags",
    "FullCorePresetConfig",
    "FuelComponentFraction",
    "FuelMaterialZoneConfig",
    "NozzleConfig",
    "PresetCategory",
    "PresetManager",
    "RunFilePaths",
    "TransportSettingsConfig",
    "allocate_run_paths",
    "canonicalize_coolant_name",
    "compile_resolved_input",
    "deep_merge_dicts",
    "generate_center_deviation_flow_factors",
    "get_feature_flags",
    "normalize_preset_category",
    "parse_imported_flow_profile",
    "sanitize_preset_id",
    "sanitize_run_name",
    "validate_multi_assembly_compatibility",
    "validate_preset_payload",
]
