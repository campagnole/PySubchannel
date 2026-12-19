"""Camada declarativa de arquivo único de entrada estilo OpenMC + diagnóstico 'banana'.

Carrega, valida e serializa especificações completas de simulação (``bundle``,
``core`` multi-escala e ``psbt``) em um único arquivo YAML/JSON, convertendo
unidades explícitas opcionais para SI estrito (``float64``) na fronteira do Anel 3.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import yaml

from pysubchannel.backends.base import SolverConfig
from pysubchannel.benchmarks.psbt import PSBT_B5_RUN_5_1121, PSBT_S1_CASES
from pysubchannel.core.builders import get_standard_guide_tube_positions
from pysubchannel.core.core_map import VALID_FIDELITIES
from pysubchannel.core.database import KineticsDatabase, MaterialDatabase, SpacerGridDatabase
from pysubchannel.core.grids import LocalAxialBlockageSpec, SpacerGridSpec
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
    DECAY_HEAT_FIELDS,
    FLUID_FIELDS,
    FUEL_FIELDS,
    INITIAL_CONDITION_FIELDS,
    KINETICS_FIELDS,
    LIMITS_FIELDS,
    LOCAL_BLOCKAGE_ITEM_FIELDS,
    LOWER_NOZZLE_FIELDS,
    NOZZLES_FIELDS,
    OPERATING_BUNDLE_FIELDS,
    OPERATING_CORE_FIELDS,
    OPERATING_PSBT_FIELDS,
    OUTPUTS_FIELDS,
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


# ==================== MODELOS TIPADOS (SI ESTRITO) ====================


@dataclass(frozen=True)
class CaseMetadata:
    name: str = "pysubchannel_case"
    description: str = ""
    schema_version: int = 1
    is_example: bool = False


@dataclass(frozen=True)
class InitialConditionInput:
    """Condição inicial opcional a partir de pasta `*_RES/` ou `checkpoint.npz` (v0.5.3)."""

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
    """Tipo distinto de elemento combustível dentro de um núcleo heterogêneo (v0.3.2)."""

    name: str
    assembly: BundleGeometryInput
    description: str = ""
    spacer_grids: SpacerGridsInput | None = None
    local_blockages: tuple[LocalAxialBlockageSpec, ...] = ()
    lower_nozzle_k: float | None = None
    lower_nozzle_blockage: float | None = None
    upper_nozzle_k: float | None = None
    upper_nozzle_blockage: float | None = None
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
    k_grid_mid: float = 0.8
    n_grids: int = 5
    k_loss: float = 0.9
    loss_model: str = "direct"
    vane_pattern: str = "checkerboard_swirl"
    decay_superposition: str = "max"
    grids_db: str | None = None
    items: tuple[SpacerGridSpec, ...] = ()


@dataclass(frozen=True)
class OperatingInput:
    pressure_out: float
    t_inlet: float
    mass_flux: float | None = None
    total_mass_flow: float | None = None
    q_rod_avg: float | None = None
    total_power: float | None = None
    axial_profile: str = "sine"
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


@dataclass(frozen=True)
class FluidInput:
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
    summary_json: bool = False
    outlet_csv: bool = False
    axial_csv: bool = False
    vtk: bool = False
    vtk_binary: bool = True
    vtk_fuel_rods: bool = True
    print_summary: bool = True
    timeseries_csv: bool = True
    vtk_pvd: bool = False
    vtk_interval: float | None = None
    checkpoint_interval: float | None = None


@dataclass(frozen=True)
class CouplingInput:
    """Especificação declarativa opcional de acoplamento multifísico (Onda 5, v0.5.0)."""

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
class SimulationInput:
    """Modelo declarativo único e validado de uma simulação PySubchannel (estilo OpenMC)."""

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
    limits: LimitsInput = field(default_factory=LimitsInput)
    outputs: OutputsInput = field(default_factory=OutputsInput)
    transient: TransientInput | None = None
    coupling: CouplingInput | None = None
    initial_condition: InitialConditionInput | None = None
    source_path: Path | None = None
    base_dir: Path | None = None

    @classmethod
    def from_file(cls, path: str | Path) -> SimulationInput:
        """Lê e valida um arquivo único de entrada YAML/JSON com diagnóstico 'banana'."""
        src = Path(path)
        if not src.is_file():
            issue = InputIssue(
                path="",
                received=str(src),
                reason=f"Arquivo de entrada não encontrado: '{src}'.",
                summary="Caminho de um arquivo YAML/JSON de entrada do PySubchannel.",
                expected_lines=(
                    "  • Informe um caminho existente de arquivo `.yaml` / `.yml` / `.json`.",
                    "  • Para criar um modelo pronto, execute: `pysubchannel init bundle -o caso.yaml`",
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
        """Interpreta e valida um documento YAML em memória com rastreamento de linhas."""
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
        """Valida e constrói ``SimulationInput`` diretamente de um dicionário Python."""
        return cls._parse_root(
            data,
            line_map={},
            source_name=source_name,
            base_dir=base_dir,
            source_path=None,
        )

    @classmethod
    def from_template(cls, template_name: str = "bundle") -> SimulationInput:
        """Cria um ``SimulationInput`` pronto a partir de um template oficial."""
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
        """Serializa o modelo validado em dicionário canônico (unidades SI) para YAML/JSON."""
        return _simulation_input_to_dict(self)

    def to_yaml(self, path: str | Path | None = None) -> str:
        """Serializa para YAML limpo e, opcionalmente, grava em ``path`` (estilo OpenMC)."""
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
        """Compila geometria/núcleo, fluido e ``SubchannelSession`` sem ainda rodar o solver."""
        from pysubchannel.io.runner import build_simulation

        return build_simulation(self)

    def run(
        self,
        *,
        output_dir: str | Path | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> SimulationRunResult:
        """Executa a simulação completa, calcula KPIs e exporta as saídas configuradas."""
        from pysubchannel.io.runner import run_simulation_input

        return run_simulation_input(
            self,
            output_dir=output_dir,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )


# ==================== UTILITÁRIOS DE VALIDAÇÃO 'BANANA' ====================


def _make_missing_issue(spec: FieldSpec, path: str, *, reason: str | None = None) -> InputIssue:
    return InputIssue(
        path=path,
        received=None,
        reason=reason or f"Campo obrigatório `{path}` não foi informado.",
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
        f'Consulta "banana" recebida ({received!r}) — exibindo o que é esperado nesta variável.'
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
    choices = spec.choices or {}
    if is_banana_token(raw):
        issues.append(_make_banana_or_invalid_issue(spec, path, raw, "", line_map))
        return None
    if not isinstance(raw, str):
        issues.append(
            _make_banana_or_invalid_issue(
                spec,
                path,
                raw,
                f"Esperada uma das opções de texto, mas foi recebido tipo `{type(raw).__name__}`.",
                line_map,
            )
        )
        return None

    val = raw.strip().lower()
    if val not in choices:
        sugg = suggest_closest(val, list(choices.keys()))
        issues.append(
            _make_banana_or_invalid_issue(
                spec,
                path,
                raw,
                f"Opção inválida {raw!r} para `{path}`.",
                line_map,
                suggestion=sugg,
            )
        )
        return None
    return val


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
                err or f"Esperado um número válido para `{path}`.",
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
                    f"Valor convertido ({val:g} {spec.unit_si or ''}) está abaixo do mínimo permitido ({op} {spec.min_val:g}).".strip(),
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
                    f"Valor convertido ({val:g} {spec.unit_si or ''}) está acima do máximo permitido ({op} {spec.max_val:g}).".strip(),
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
                f"Esperado um número inteiro, mas foi recebido booleano {raw!r}.",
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
                f"Esperado um número inteiro para `{path}`.",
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
                f"Valor {val} está abaixo do mínimo permitido (>= {int(spec.min_val)}).",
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
                f"Valor {val} está acima do máximo permitido (<= {int(spec.max_val)}).",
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
                f"Esperado booleano YAML (`true` ou `false`), recebido `{type(raw).__name__}`.",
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
                spec, path, raw, "Esperado texto (string), recebido booleano.", line_map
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
            f"Esperado texto (string), recebido `{type(raw).__name__}`.",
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
                    reason=f"Seção obrigatória `{section_path}` está vazia.",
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
                f"A seção `{section_path}` deve ser um mapeamento YAML (chave: valor), recebido `{type(raw).__name__}`.",
                line_map,
            )
        )
        return None

    issues.extend(unknown_keys_issues(raw, allowed, section_path, line_map))
    return raw


def _parse_coord_tuple(raw: Any, arity: int) -> tuple[int, ...] | None:
    """Interpreta coordenada `(ay, ax)` ou `(ay, ax, iy, ix)` de string ou lista/tupla."""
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
                f"Esperada lista de coordenadas de {arity} inteiros em `{path}`.",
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
                    f"Coordenada inválida no item #{idx}: esperado par `[y, x]` ou `'y,x'` com {arity} inteiros.",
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
                f"Esperado mapeamento YAML `'coord': valor` em `{path}`.",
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
                    f"Chave de coordenada inválida {raw_k!r}: esperados {arity} índices inteiros separados por vírgula.",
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
                    err or "Esperado valor numérico.",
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
                    f"Valor {val:g} abaixo do mínimo permitido (>= {min_val:g}).",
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
                    f"Valor {val:g} acima do máximo permitido (<= {max_val:g}).",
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
                "core_mask deve ser uma lista não vazia de linhas (strings ASCII ou listas 0/1).",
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
                        spec, f"{path}[{idx}]", row, "Linha vazia em core_mask.", line_map
                    )
                )
                return None
            # Permite strings compactas ("..XXX..") ou separadas por espaço ("0 1 1")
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
                            f"Caractere inválido {ch!r} na linha {idx} de core_mask (use 'X'/'1' para ativo e '.'/'0' para vazio).",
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
                            f"Elemento inválido {cell!r} em core_mask (use 0/1 ou true/false).",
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
                    f"Linha {idx} de core_mask deve ser string ou lista de 0/1.",
                    line_map,
                )
            )
            return None

        if width is None:
            width = len(bool_row)
            if width == 0:
                issues.append(
                    _make_banana_or_invalid_issue(
                        spec, f"{path}[{idx}]", row, "Linha vazia em core_mask.", line_map
                    )
                )
                return None
        elif len(bool_row) != width:
            issues.append(
                _make_banana_or_invalid_issue(
                    spec,
                    f"{path}[{idx}]",
                    row,
                    f"core_mask deve ser retangular: linha 0 tem {width} colunas, linha {idx} tem {len(bool_row)}.",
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
                "core_mask deve conter ao menos 1 elemento combustível ativo (`X` ou `1`).",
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
                spec, path, raw, f"Esperada matriz 2D de números em `{path}`.", line_map
            )
        )
        return None

    rows: list[tuple[float, ...]] = []
    width: int | None = None
    for r_idx, row in enumerate(raw):
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) == 0:
            issues.append(
                _make_banana_or_invalid_issue(
                    spec, f"{path}[{r_idx}]", row, f"Linha {r_idx} deve ser uma lista de números.", line_map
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
                    f"Matriz não retangular: linha 0 tem {width} valores, linha {r_idx} tem {len(row)}.",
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
                        err or f"Valor deve ser >= {min_val:g}.",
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
                f"matriz {len(rows)}x{width or 0}",
                f"Dimensão incompatível: esperado {expected_shape[0]}×{expected_shape[1]}, recebido {len(rows)}×{width or 0}.",
                line_map,
            )
        )
        return None
    return tuple(rows)


# ==================== PARSER DAS SEÇÕES ====================


_BUNDLE_PRESET_NAMES = frozenset(
    {"none", "pwr_3x3", "westinghouse_17x17", "kwu_16x16", "westinghouse_16x16", "westinghouse_16x16_ngf"}
)
_CORE_PRESET_NAMES = frozenset(
    {
        "beavrs_17x17",
        "core_beavrs_17x17",
        "minicore",
        "core_minicore_3x3",
        "nuscale",
        "core_nuscale",
        "nuscale_smr",
        "npm160",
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
    """Carrega a seção `geometry` de um arquivo YAML de preset (oficial ou do usuário)."""
    if is_banana_token(raw_preset):
        issues.append(_make_banana_or_invalid_issue(spec, path, raw_preset, "", line_map))
        return None, None
    if not isinstance(raw_preset, str):
        issues.append(
            _make_banana_or_invalid_issue(
                spec,
                path,
                raw_preset,
                f"Esperado nome de preset ou caminho `.yaml`, recebido `{type(raw_preset).__name__}`.",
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

    resolved = resolve_example_path(key, base_dir=base_dir)
    if resolved is None:
        valid_names = list((spec.choices or {}).keys())
        issues.append(
            _make_banana_or_invalid_issue(
                spec,
                path,
                raw_preset,
                f"Arquivo base/exemplo {raw_preset!r} não encontrado (nem em `examples/` nem como caminho `.yaml`).",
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
                f"O arquivo de preset '{resolved.name}' tem `geometry.type={geom_sec.get('type') if isinstance(geom_sec, Mapping) else None!r}`, "
                f"mas aqui é esperado `type: {expected_mode}`.",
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
                "nuscale"
                if key_l in ("nuscale", "core_nuscale", "nuscale_smr", "npm160")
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

    # Mescla a seção `geometry` lida diretamente do arquivo `.yaml` do preset com overrides locais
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

    # Tubos guias (lidos diretamente do YAML do preset ou do arquivo do usuário)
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

    # Validações geométricas cruzadas
    if rod_d >= pitch:
        issues.append(
            _make_banana_or_invalid_issue(
                BUNDLE_GEOMETRY_FIELDS["rod_diameter"],
                f"{prefix}.rod_diameter",
                sec.get("rod_diameter", rod_d),
                f"rod_diameter ({rod_d * 1e3:.3f} mm) deve ser estritamente menor que pitch ({pitch * 1e3:.3f} mm).",
                line_map,
            )
        )
    if wall_dist is not None and wall_dist <= 0.5 * rod_d:
        issues.append(
            _make_banana_or_invalid_issue(
                BUNDLE_GEOMETRY_FIELDS["wall_distance"],
                f"{prefix}.wall_distance",
                sec.get("wall_distance", wall_dist),
                f"wall_distance ({wall_dist * 1e3:.3f} mm) deve ser maior que o raio da vareta ({0.5 * rod_d * 1e3:.3f} mm).",
                line_map,
            )
        )
    if gt_diam is not None and gt_diam >= pitch:
        issues.append(
            _make_banana_or_invalid_issue(
                BUNDLE_GEOMETRY_FIELDS["guide_tube_diameter"],
                f"{prefix}.guide_tube_diameter",
                sec.get("guide_tube_diameter", gt_diam),
                f"guide_tube_diameter ({gt_diam * 1e3:.3f} mm) deve ser estritamente menor que pitch ({pitch * 1e3:.3f} mm).",
                line_map,
            )
        )
    if bc == "symmetry" and inc_wf is True:
        issues.append(
            _make_banana_or_invalid_issue(
                BUNDLE_GEOMETRY_FIELDS["include_wall_friction"],
                f"{prefix}.include_wall_friction",
                True,
                "boundary_condition='symmetry' é incompatível com include_wall_friction=true (simetria não tem atrito de parede).",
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
                        f"Posição de tubo guia ({ry}, {rx}) fora dos limites para grade {n_rods}×{n_rods} (0..{n_rods - 1}).",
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
                f"Elemento ({ay}, {ax}) está fora da grade do núcleo ({n_ay}×{n_ax}, índices 0..{n_ay - 1} e 0..{n_ax - 1}).",
                line_map,
            )
        )
    elif not mask[ay][ax]:
        issues.append(
            _make_banana_or_invalid_issue(
                spec,
                path,
                [ay, ax],
                f"Posição ({ay}, {ax}) está vazia (sem elemento combustível) no `core_mask`.",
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

    # assembly_fidelities: mapa coord -> fidelidade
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
                    "Esperado mapeamento YAML `'ay,ax': lumped_1ch | lumped_4ch | pin_by_pin`.",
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
                            af_spec, kpath, rk, f"Coordenada inválida {rk!r}: use `'ay,ax'`.", line_map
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
                            f"Fidelidade inválida {rv!r} para elemento {coord}.",
                            line_map,
                            suggestion=sugg,
                        )
                    )
                    continue
                assy_fids.append(((int(coord[0]), int(coord[1])), rv.strip().lower()))

    # core_mask + assembly + assembly_pitch carregados do arquivo YAML do preset (ou definidos pelo usuário)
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

    # Elemento combustível base do núcleo (lido do YAML do preset se não sobrescrito)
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
                    f"assembly_pitch ({assy_pitch * 1e3:.3f} mm) não pode ser menor que n_rods * pitch ({min_ap * 1e3:.3f} mm).",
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

    # Tipos distintos de elementos combustíveis e distribuição no núcleo (v0.3.2 — opcional)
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

    # Valida coordenadas contra core_mask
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
    )


def _parse_local_blockages(
    raw_list: Any,
    path: str,
    n_rods: int,
    height: float,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
) -> tuple[LocalAxialBlockageSpec, ...]:
    """Valida e compila `local_blockages` de um tipo de elemento combustível."""
    list_spec = CORE_ASSEMBLY_TYPE_FIELDS["local_blockages"]
    if is_banana_token(raw_list) or not isinstance(raw_list, Sequence) or isinstance(raw_list, (str, bytes)):
        issues.append(
            _make_banana_or_invalid_issue(
                list_spec,
                path,
                raw_list,
                f"`{path}` deve ser uma lista YAML de bloqueios axiais localizados.",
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
                    f"Item #{idx} de `{path}` deve ser um mapeamento YAML com `z_center`, `length` e `blockage_ratio`.",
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
                        f"Subcanal local ({sy}, {sx}) fora dos limites válidos [0, {n_sub - 1}].",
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
                    f"z_center ({zc:.4f} m) fora da altura ativa do núcleo [0, {height:.4f}] m.",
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
    """Valida antecipadamente folgas físicas após dilatação/bowing (diagnóstico 'banana')."""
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
                        f"Pino ({ry}, {rx}) do tipo '{type_name}' toca ou ultrapassa a borda do elemento "
                        f"após dilatação/bowing (folga mínima = 0.01 mm).",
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
                                f"Colisão física entre pinos ({ry}, {rx}) e ({ny}, {nx}) no tipo '{type_name}': "
                                f"folga = {clear * 1e3:.3f} mm (< 0.01 mm). Reduza o bowing ou o diâmetro.",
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
    """Valida o catálogo opcional `geometry.assembly_types` para núcleos heterogêneos."""
    types_spec = CORE_GEOMETRY_FIELDS["assembly_types"]
    if is_banana_token(raw_types) or not isinstance(raw_types, Mapping):
        issues.append(
            _make_banana_or_invalid_issue(
                types_spec,
                "geometry.assembly_types",
                raw_types,
                "`geometry.assembly_types` deve ser um mapeamento YAML `<nome_tipo>: { ... }`.",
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
                    f"Nome de tipo de elemento inválido: {raw_name!r}.",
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
                    f"`{tpath}` deve ser um mapeamento YAML com os parâmetros que diferem de `geometry.assembly`.",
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

        # Herda geometria de `geometry.assembly` salvo se o tipo especificar seu próprio `preset`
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

        if abs(assy_t.height - base_assy_in.height) > 1.0e-6:
            issues.append(
                _make_banana_or_invalid_issue(
                    CORE_ASSEMBLY_TYPE_FIELDS["height"],
                    f"{tpath}.height",
                    raw_body.get("height", assy_t.height),
                    f"Tipo '{tname}' tem height={assy_t.height:.4f} m, diferente da altura ativa do núcleo "
                    f"({base_assy_in.height:.4f} m). Todos os elementos de um núcleo devem ter a mesma altura.",
                    line_map,
                )
            )
        if assy_t.n_rods * assy_t.pitch > p_assy_eff + 1.0e-12:
            issues.append(
                _make_banana_or_invalid_issue(
                    CORE_ASSEMBLY_TYPE_FIELDS["pitch"],
                    f"{tpath}.pitch",
                    raw_body.get("pitch", assy_t.pitch),
                    f"Tipo '{tname}' tem n_rods*pitch = {assy_t.n_rods * assy_t.pitch * 1e3:.3f} mm > "
                    f"assembly_pitch ({p_assy_eff * 1e3:.3f} mm).",
                    line_map,
                )
            )

        # Bocais específicos do tipo
        ln_k = _validate_float(raw_body, "lower_nozzle_k", CORE_ASSEMBLY_TYPE_FIELDS["lower_nozzle_k"], f"{tpath}.lower_nozzle_k", line_map, issues, default=None)
        ln_blk = _validate_float(raw_body, "lower_nozzle_blockage", CORE_ASSEMBLY_TYPE_FIELDS["lower_nozzle_blockage"], f"{tpath}.lower_nozzle_blockage", line_map, issues, default=None)
        un_k = _validate_float(raw_body, "upper_nozzle_k", CORE_ASSEMBLY_TYPE_FIELDS["upper_nozzle_k"], f"{tpath}.upper_nozzle_k", line_map, issues, default=None)
        un_blk = _validate_float(raw_body, "upper_nozzle_blockage", CORE_ASSEMBLY_TYPE_FIELDS["upper_nozzle_blockage"], f"{tpath}.upper_nozzle_blockage", line_map, issues, default=None)

        # Grades espaçadoras específicas do tipo (None -> herda do núcleo)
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
                sg_t = _parse_spacer_grids({"spacer_grids": sg_sub}, assy_t.height, line_map, issues)

        # Bloqueios axiais localizados específicos do tipo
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

        # Dilatação/swelling local de pinos: "ry,rx": <comprimento>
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
                        "Esperado mapeamento YAML `'ry,rx': diâmetro` (ex.: `\"8,7\": 10.4 mm`).",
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
                                do_spec, kpath, rk, f"Coordenada de pino inválida {rk!r}: use `'ry,rx'`.", line_map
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
                                f"Pino ({ry}, {rx}) fora dos limites [0, {assy_t.n_rods - 1}] do tipo '{tname}'.",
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
                                do_spec, kpath, rv, derr or "Diâmetro deve ser > 0.", line_map
                            )
                        )
                        continue
                    d_ovrs.append(((ry, rx), float(dv)))

        # Bowing lateral local de pinos: "ry,rx": [dx, dy]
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
                        "Esperado mapeamento YAML `'ry,rx': [dx, dy]` (ex.: `\"8,7\": [0.65 mm, 0.30 mm]`).",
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
                                bo_spec, kpath, rk, f"Coordenada de pino inválida {rk!r}: use `'ry,rx'`.", line_map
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
                                f"Pino ({ry}, {rx}) fora dos limites [0, {assy_t.n_rods - 1}] do tipo '{tname}'.",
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
                                "Esperado par `[dx, dy]` de deslocamentos de bowing (ex.: `[0.65 mm, -0.30 mm]`).",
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
                                dx_err or dy_err or "Componentes `[dx, dy]` devem ser comprimentos finitos.",
                                line_map,
                            )
                        )
                        continue
                    bow_ovrs.append(((ry, rx), (float(dx_v), float(dy_v))))

        # Vareta 1D específica do tipo (None -> herda da seção `fuel` global)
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
                upper_nozzle_k=un_k,
                upper_nozzle_blockage=un_blk,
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
    """Lê `assembly_type_map` (matriz 2D / strings) e/ou `assembly_type_overrides` (`'ay,ax': tipo`)."""
    assignments: dict[tuple[int, int], str] = {}
    n_ay = len(core_mask)
    n_ax = len(core_mask[0]) if n_ay > 0 else 0
    sorted_valid = sorted(valid_type_names)

    # 1. assembly_type_map (opcional): lista de strings separadas por espaço ou matriz 2D de nomes
    if "assembly_type_map" in sec and sec["assembly_type_map"] is not None:
        raw_map = sec["assembly_type_map"]
        map_spec = CORE_GEOMETRY_FIELDS["assembly_type_map"]
        if is_banana_token(raw_map) or not isinstance(raw_map, Sequence) or isinstance(raw_map, (str, bytes)):
            issues.append(
                _make_banana_or_invalid_issue(
                    map_spec,
                    "geometry.assembly_type_map",
                    raw_map,
                    f"Esperada lista de {n_ay} linhas com {n_ax} tokens cada (nomes em {sorted_valid} ou `.`).",
                    line_map,
                )
            )
        elif len(raw_map) != n_ay:
            issues.append(
                _make_banana_or_invalid_issue(
                    map_spec,
                    "geometry.assembly_type_map",
                    raw_map,
                    f"`assembly_type_map` deve ter {n_ay} linhas (mesmo shape de `core_mask`), recebido {len(raw_map)}.",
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
                            map_spec, rpath, raw_row, "Linha de `assembly_type_map` deve ser string ou lista.", line_map
                        )
                    )
                    continue
                if len(tokens) != n_ax:
                    issues.append(
                        _make_banana_or_invalid_issue(
                            map_spec,
                            rpath,
                            raw_row,
                            f"Linha {ay} de `assembly_type_map` deve ter {n_ax} colunas, recebido {len(tokens)}.",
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
                                f"Tipo de elemento desconhecido {tok!r} em ({ay}, {ax}). "
                                f"Tipos disponíveis: {', '.join(sorted_valid)}.",
                                line_map,
                                suggestion=sugg,
                            )
                        )
                        continue
                    if tok != "default":
                        assignments[(ay, ax)] = tok

    # 2. assembly_type_overrides (opcional): mapeamento "'ay,ax': nome_tipo"
    if "assembly_type_overrides" in sec and sec["assembly_type_overrides"] is not None:
        raw_ovr = sec["assembly_type_overrides"]
        ovr_spec = CORE_GEOMETRY_FIELDS["assembly_type_overrides"]
        if is_banana_token(raw_ovr) or not isinstance(raw_ovr, Mapping):
            issues.append(
                _make_banana_or_invalid_issue(
                    ovr_spec,
                    "geometry.assembly_type_overrides",
                    raw_ovr,
                    f"Esperado mapeamento YAML `'ay,ax': <tipo>` com tipos em {sorted_valid}.",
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
                            ovr_spec, kpath, rk, f"Coordenada inválida {rk!r}: use `'ay,ax'`.", line_map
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
                            f"Tipo de elemento desconhecido {rv!r} em ({ay}, {ax}). "
                            f"Tipos disponíveis: {', '.join(sorted_valid)}.",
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

    # Valida run_id contra casos embutidos quando informado
    if run_id is not None:
        s1_ids = [c.run_id for c in PSBT_S1_CASES]
        b5_ids = [PSBT_B5_RUN_5_1121.run_id]
        valid_ids = b5_ids if bench == "b5" else (s1_ids if bench == "s1" else [])
        if run_id not in valid_ids:
            opts_text = (
                f"Casos embutidos para `{bench}`: {', '.join(valid_ids)}"
                if valid_ids
                else f"Não há `run_id` embutido para `{bench}` — omita `run_id` e informe `operating`."
            )
            issues.append(
                InputIssue(
                    path="geometry.run_id",
                    received=run_id,
                    reason=f"`run_id` {run_id!r} não encontrado no catálogo embutido de `{bench}`.",
                    summary=PSBT_GEOMETRY_FIELDS["run_id"].summary,
                    expected_lines=(f"  • {opts_text}",),
                    example=f'run_id: "{valid_ids[0]}"' if valid_ids else "# omita run_id e defina operating",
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


def _parse_spacer_grids(
    root: Mapping[str, Any],
    height: float | None,
    line_map: Mapping[str, int],
    issues: list[InputIssue],
) -> SpacerGridsInput:
    sec = _extract_section(root, "spacer_grids", TOP_LEVEL_SCHEMA["spacer_grids"], "spacer_grids", line_map, issues)
    if sec is None or not sec:
        return SpacerGridsInput()

    preset = _validate_enum(sec, "preset", SPACER_GRIDS_FIELDS["preset"], "spacer_grids.preset", line_map, issues, default="none")
    k_mid = _validate_float(sec, "k_grid_mid", SPACER_GRIDS_FIELDS["k_grid_mid"], "spacer_grids.k_grid_mid", line_map, issues, default=0.8)
    n_grids = _validate_int(sec, "n_grids", SPACER_GRIDS_FIELDS["n_grids"], "spacer_grids.n_grids", line_map, issues, default=5)
    k_loss = _validate_float(sec, "k_loss", SPACER_GRIDS_FIELDS["k_loss"], "spacer_grids.k_loss", line_map, issues, default=0.9)
    l_model = _validate_enum(sec, "loss_model", SPACER_GRIDS_FIELDS["loss_model"], "spacer_grids.loss_model", line_map, issues, default="direct")
    v_pat = _validate_enum(sec, "vane_pattern", SPACER_GRIDS_FIELDS["vane_pattern"], "spacer_grids.vane_pattern", line_map, issues, default="checkerboard_swirl")
    d_sup = _validate_enum(sec, "decay_superposition", SPACER_GRIDS_FIELDS["decay_superposition"], "spacer_grids.decay_superposition", line_map, issues, default="max")
    grids_db_sec = _validate_string(sec, "grids_db", SPACER_GRIDS_FIELDS["grids_db"], "spacer_grids.grids_db", line_map, issues, default=None)

    items_out: list[SpacerGridSpec] = []
    if "items" in sec and sec["items"] is not None:
        raw_items = sec["items"]
        items_spec = SPACER_GRIDS_FIELDS["items"]
        if is_banana_token(raw_items) or not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
            issues.append(
                _make_banana_or_invalid_issue(
                    items_spec,
                    "spacer_grids.items",
                    raw_items,
                    "spacer_grids.items deve ser uma lista YAML de definições de grades espaçadoras.",
                    line_map,
                )
            )
        else:
            for idx, raw_item in enumerate(raw_items):
                ipref = f"spacer_grids.items[{idx}]"
                if is_banana_token(raw_item) or not isinstance(raw_item, Mapping):
                    issues.append(
                        _make_banana_or_invalid_issue(
                            items_spec,
                            ipref,
                            raw_item,
                            f"Item #{idx} de `spacer_grids.items` deve ser um mapeamento YAML de campos da grade.",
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
                        gdb = SpacerGridDatabase.load(item_db)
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
                sh = _validate_float(merged_item, "strap_height", SPACER_GRID_ITEM_FIELDS["strap_height"], f"{ipref}.strap_height", line_map, issues, default=0.040)

                if zc is None and zb is None:
                    issues.append(
                        _make_missing_issue(
                            SPACER_GRID_ITEM_FIELDS["z_center"],
                            f"{ipref}.z_center",
                            reason=f"Grade #{idx} deve informar `z_center` OU `z_bottom`.",
                        )
                    )
                    continue
                if zc is not None and zb is not None:
                    issues.append(
                        _make_banana_or_invalid_issue(
                            SPACER_GRID_ITEM_FIELDS["z_center"],
                            f"{ipref}.z_center",
                            raw_item.get("z_center"),
                            "Informe apenas `z_center` OU `z_bottom` na mesma grade, não ambos.",
                            line_map,
                        )
                    )
                    continue

                sh_eff = 0.040 if sh is None else sh
                z_center_eff = zc if zc is not None else (float(zb) + 0.5 * sh_eff)  # type: ignore[arg-type]
                if height is not None and (z_center_eff < 0.0 or z_center_eff > height):
                    issues.append(
                        _make_banana_or_invalid_issue(
                            SPACER_GRID_ITEM_FIELDS["z_center"],
                            f"{ipref}.z_center",
                            z_center_eff,
                            f"Posição axial da grade ({z_center_eff:.4f} m) está fora da altura ativa [0, {height:.4f}] m.",
                            line_map,
                        )
                    )

                gtype = _validate_enum(merged_item, "grid_type", SPACER_GRID_ITEM_FIELDS["grid_type"], f"{ipref}.grid_type", line_map, issues, default="mv")
                glm = _validate_enum(merged_item, "loss_model", SPACER_GRID_ITEM_FIELDS["loss_model"], f"{ipref}.loss_model", line_map, issues, default="direct")
                gk = _validate_float(merged_item, "k_loss", SPACER_GRID_ITEM_FIELDS["k_loss"], f"{ipref}.k_loss", line_map, issues, default=0.8)
                gblk = _validate_float(merged_item, "blockage_ratio", SPACER_GRID_ITEM_FIELDS["blockage_ratio"], f"{ipref}.blockage_ratio", line_map, issues, default=0.22)
                es = _validate_float(merged_item, "eps_strap", SPACER_GRID_ITEM_FIELDS["eps_strap"], f"{ipref}.eps_strap", line_map, issues, default=0.14)
                esp = _validate_float(merged_item, "eps_spring", SPACER_GRID_ITEM_FIELDS["eps_spring"], f"{ipref}.eps_spring", line_map, issues, default=0.05)
                ev = _validate_float(merged_item, "eps_vane", SPACER_GRID_ITEM_FIELDS["eps_vane"], f"{ipref}.eps_vane", line_map, issues, default=0.06)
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
                vdt = _validate_enum(merged_item, "vane_drag_type", SPACER_GRID_ITEM_FIELDS["vane_drag_type"], f"{ipref}.vane_drag_type", line_map, issues, default="as_chun_oh_1998")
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

                ctf: tuple[tuple[str, float], ...] = ()
                if "channel_type_factors" in raw_item and raw_item["channel_type_factors"] is not None:
                    raw_ctf = raw_item["channel_type_factors"]
                    if not isinstance(raw_ctf, Mapping):
                        issues.append(
                            _make_banana_or_invalid_issue(
                                SPACER_GRID_ITEM_FIELDS["channel_type_factors"],
                                f"{ipref}.channel_type_factors",
                                raw_ctf,
                                "Esperado mapeamento `{interior: ..., edge: ..., corner: ...}`.",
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
                                        cerr or "Fator deve ser >= 0.",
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
                                "Esperada lista de valores numéricos por subcanal.",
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
                                        ferr or "Valores devem ser >= 0.",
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
                                "Esperada lista de números por gap.",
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
                                        ferr or "Esperado número finito.",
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
                            reason="`vane_pattern: custom` exige `vane_pattern_custom` preenchido.",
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

            # Checa sobreposição axial entre grades explícitas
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
                                f"Sobreposição axial entre grade #{prev_i} (topo {prev_top:.4f} m) e grade #{cur_i} (base {cur_bot:.4f} m).",
                                line_map,
                            )
                        )

    return SpacerGridsInput(
        preset="none" if preset is None else preset,
        k_grid_mid=0.8 if k_mid is None else k_mid,
        n_grids=5 if n_grids is None else n_grids,
        k_loss=0.9 if k_loss is None else k_loss,
        loss_model="direct" if l_model is None else l_model,
        vane_pattern="checkerboard_swirl" if v_pat is None else v_pat,
        decay_superposition="max" if d_sup is None else d_sup,
        grids_db=grids_db_sec,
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
                    reason="Informe `operating.mass_flux` OU `operating.total_mass_flow` para definir a vazão de entrada.",
                )
            )
        elif has_g and has_m:
            issues.append(
                _make_banana_or_invalid_issue(
                    allowed["total_mass_flow"],
                    "operating.total_mass_flow",
                    sec["total_mass_flow"],
                    "Informe apenas `mass_flux` OU `total_mass_flow` (ambos foram fornecidos e podem conflitar).",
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
                    reason="Informe `operating.q_rod_avg` OU `operating.total_power` para definir a potência térmica.",
                )
            )
        elif has_q and has_p:
            issues.append(
                _make_banana_or_invalid_issue(
                    allowed["total_power"],
                    "operating.total_power",
                    sec["total_power"],
                    "Informe apenas `q_rod_avg` OU `total_power` (ambos foram fornecidos e podem conflitar).",
                    line_map,
                )
            )

        ax_p = _validate_enum(sec, "axial_profile", allowed["axial_profile"], "operating.axial_profile", line_map, issues, default="sine")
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
                    reason="`radial_profile: custom` requer a matriz 2D `operating.radial_power_map` de shape `(n_rods, n_rods)`.",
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
                    f"`radial_profile: beavrs` requer grade de núcleo 15×15, mas este núcleo tem grade {shape[0]}×{shape[1]}.",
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
                reason="`radial_profile: custom` requer `operating.assembly_power_map` (dicionário `'ay,ax': fator` ou matriz 2D).",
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
                    aax_spec, "operating.assembly_axial_profiles", raw_aax, "Esperado mapeamento `'ay,ax': [lista]`.", line_map
                )
            )
        else:
            for rk, rv in raw_aax.items():
                kpath = f"operating.assembly_axial_profiles.{rk}"
                coord = _parse_coord_tuple(rk, 2)
                if coord is None:
                    issues.append(_make_banana_or_invalid_issue(aax_spec, kpath, rk, "Coordenada inválida.", line_map))
                    continue
                if not isinstance(rv, Sequence) or isinstance(rv, (str, bytes)) or len(rv) == 0:
                    issues.append(_make_banana_or_invalid_issue(aax_spec, kpath, rv, "Esperada lista de fatores axiais.", line_map))
                    continue
                vals: list[float] = []
                ok = True
                for item in rv:
                    fv, ferr = parse_quantity(item, None)
                    if ferr or fv is None or fv < 0.0:
                        issues.append(_make_banana_or_invalid_issue(aax_spec, kpath, item, ferr or "Fator deve ser >= 0.", line_map))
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

    return OperatingInput(
        pressure_out=p_out,
        t_inlet=t_in,
        total_power=p_tot,
        total_mass_flow=m_tot,
        axial_profile=ax_p,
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
        assembly_flow_factors=tuple(((int(c[0]), int(c[1])), v) for c, v in assy_flow),
    )


def _parse_fluid(
    root: Mapping[str, Any],
    line_map: Mapping[str, int],
    issues: list[InputIssue],
) -> FluidInput:
    sec = _extract_section(root, "fluid", TOP_LEVEL_SCHEMA["fluid"], "fluid", line_map, issues)
    if not sec:
        return FluidInput()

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
                reason="`fluid.source: file` exige informar o caminho do arquivo `.npz` em `fluid.cache_path`.",
            )
        )
    if p_min is not None and p_max is not None and p_min >= p_max:
        issues.append(
            _make_banana_or_invalid_issue(
                FLUID_FIELDS["p_max"],
                "fluid.p_max",
                sec.get("p_max"),
                f"fluid.p_max ({p_max:g} Pa) deve ser estritamente maior que fluid.p_min ({p_min:g} Pa).",
                line_map,
            )
        )
    if h_min is not None and h_max is not None and h_min >= h_max:
        issues.append(
            _make_banana_or_invalid_issue(
                FLUID_FIELDS["h_max"],
                "fluid.h_max",
                sec.get("h_max"),
                f"fluid.h_max ({h_max:g} J/kg) deve ser estritamente maior que fluid.h_min ({h_min:g} J/kg).",
                line_map,
            )
        )

    return FluidInput(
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
                    "wall_thickness_z deve ser uma lista de espessuras (em m ou com unidade de comprimento).",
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
                            err_wt or "Espessura de parede deve ser estritamente positiva.",
                            line_map,
                        )
                    )
                else:
                    parsed_wt.append(float(v_wt))
            if parsed_wt and len(parsed_wt) == len(raw_wt):
                wt_z_tuple = tuple(parsed_wt)

    # Valida nomes de materiais e preset contra o banco modular (quando não usa materials_db relativo inexistente ainda)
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

    # Verifica hierarquia radial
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
                        f"Em heater_tube, 0 < r_clad_inner ({rci_eff * 1e3:.3f} mm) < "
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
                        f"Toda espessura em wall_thickness_z deve ser < r_clad_outer ({rco_eff * 1e3:.3f} mm).",
                        line_map,
                    )
                )
            if (n_ins or 0) > 0 and ins_mat is None and not ck:
                issues.append(
                    _make_banana_or_invalid_issue(
                        FUEL_FIELDS["insulator_material"],
                        "fuel.insulator_material",
                        sec.get("insulator_material"),
                        "heater_tube com n_insulator_rings > 0 requer insulator_material "
                        "(ex.: `boron_nitride`, `alumina`).",
                        line_map,
                    )
                )
        else:
            rf_eff = 4.095e-3 * sc if rf is None else rf
            if not (rf_eff < rci_eff < rco_eff):
                issues.append(
                    _make_banana_or_invalid_issue(
                        FUEL_FIELDS["r_fuel"],
                        "fuel.r_fuel",
                        sec.get("r_fuel", rf_eff),
                        f"Os raios da vareta devem obedecer 0 < r_fuel ({rf_eff * 1e3:.3f} mm) < "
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
        two_phase=_b("two_phase", True),
        void_model=_e("void_model", "chexal_lellouche"),
        subcooled_boiling=_b("subcooled_boiling", True),
        subcooled_boiling_model=_e("subcooled_boiling_model", "bowring"),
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
    sjson = _validate_bool(sec, "summary_json", OUTPUTS_FIELDS["summary_json"], "outputs.summary_json", line_map, issues, default=False)
    ocsv = _validate_bool(sec, "outlet_csv", OUTPUTS_FIELDS["outlet_csv"], "outputs.outlet_csv", line_map, issues, default=False)
    acsv = _validate_bool(sec, "axial_csv", OUTPUTS_FIELDS["axial_csv"], "outputs.axial_csv", line_map, issues, default=False)
    vtk = _validate_bool(sec, "vtk", OUTPUTS_FIELDS["vtk"], "outputs.vtk", line_map, issues, default=False)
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
        summary_json=False if sjson is None else sjson,
        outlet_csv=False if ocsv is None else ocsv,
        axial_csv=False if acsv is None else acsv,
        vtk=False if vtk is None else vtk,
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
                spec, path, raw, f'Consulta "banana" em `{path}`.', line_map
            )
        )
        return None, default_interp
    interp = default_interp
    try:
        if isinstance(raw, Mapping):
            bad_k = [k for k in raw if k not in ("points", "file", "interpolation")]
            if bad_k:
                raise ValueError(f"Chaves desconhecidas em `{path}`: {bad_k}. Use 'points', 'file' e 'interpolation'.")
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
                raise ValueError(f"Informe 'points' ou 'file' em `{path}`.")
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
            issues.append(_make_banana_or_invalid_issue(TRANSIENT_FIELDS["t_end"], "transient.t_end", te_v, f"t_end ({te_v}) deve ser > t_start ({ts_v}).", line_map))
        if dt_max is not None and dt_max < dmin_v:
            issues.append(_make_banana_or_invalid_issue(TRANSIENT_FIELDS["dt_max"], "transient.dt_max", dt_max, f"dt_max ({dt_max}) deve ser >= dt_min ({dmin_v}).", line_map))
        if kin_in.enabled:
            for bad_k in ("power", "power_factor", "power_3d_file"):
                if bad_k in sec and sec[bad_k] is not None:
                    issues.append(
                        _make_banana_or_invalid_issue(
                            TRANSIENT_FIELDS[bad_k],
                            f"transient.{bad_k}",
                            sec[bad_k],
                            "Exclusividade mútua: com `kinetics.enabled: true`, não use "
                            "`power`, `power_factor` nem `power_3d_file` (use `kinetics.rho_ext`).",
                            line_map,
                        )
                    )
        elif dh_in.enabled and p3d_file is not None:
            issues.append(
                _make_banana_or_invalid_issue(
                    TRANSIENT_FIELDS["power_3d_file"],
                    "transient.power_3d_file",
                    p3d_file,
                    "Com `decay_heat.enabled: true` e `kinetics.enabled: false`, use `power` ou "
                    "`power_factor` para escalar o perfil espacial fixo (não `power_3d_file`).",
                    line_map,
                )
            )
        if pow_pairs is not None and pf_pairs is not None:
            issues.append(_make_banana_or_invalid_issue(TRANSIENT_FIELDS["power"], "transient.power", sec.get("power"), "Informe apenas `power` OU `power_factor`.", line_map))
        if mf_pairs is not None and mff_pairs is not None:
            issues.append(_make_banana_or_invalid_issue(TRANSIENT_FIELDS["mass_flow"], "transient.mass_flow", sec.get("mass_flow"), "Informe apenas `mass_flow` OU `mass_flow_factor`.", line_map))
        if tin_pairs is not None and hin_pairs is not None:
            issues.append(_make_banana_or_invalid_issue(TRANSIENT_FIELDS["t_inlet"], "transient.t_inlet", sec.get("t_inlet"), "Informe apenas `t_inlet` OU `h_inlet`.", line_map))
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
                        "`spider_position` requer `geometry.type: core` com `geometry.nozzles.upper.spider` configurado.",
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
    # Raiz vazia ou 'banana' no topo do arquivo
    if data is None or is_banana_token(data):
        banana = is_banana_token(data)
        reason = (
            'Consulta "banana" na raiz do arquivo — listando todas as seções aceitas e o mínimo para rodar.'
            if banana
            else "Arquivo de entrada está vazio — faltam as seções mínimas `geometry` e `operating`."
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
            reason=f"A raiz do arquivo deve ser um mapeamento YAML (seções), mas foi recebido `{type(data).__name__}`.",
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

    # 0. Herança opcional de arquivo YAML de preset no nível raiz (`preset: ...`)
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
                    f"`preset` deve ser o nome de um preset oficial ou caminho `.yaml`, recebido `{type(raw_top_preset).__name__}`.",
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
                    f"Arquivo base/exemplo {raw_top_preset!r} não encontrado em `examples/` nem como caminho `.yaml`.",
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

    # 1. Metadados do caso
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

    # 2. Geometria (determina o modo: bundle / core / psbt)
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
                reason="A seção obrigatória `geometry` não foi informada.",
            )
        )
    elif is_banana_token(raw_geom) or not isinstance(raw_geom, Mapping):
        issues.append(
            _make_banana_or_invalid_issue(
                TOP_LEVEL_SCHEMA["geometry"],
                "geometry",
                raw_geom,
                "A seção `geometry` deve ser um mapeamento YAML começando com `type: bundle | core | psbt`.",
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

    # 3. Demais seções (sempre validadas para reportar todos os erros de uma só vez)
    operating_in = _parse_operating(data, eff_mode, bundle_in, core_in, psbt_in, line_map, issues)
    grids_in = _parse_spacer_grids(data, active_height, line_map, issues)
    fluid_in = _parse_fluid(data, line_map, issues)
    fuel_in = _parse_fuel(data, eff_mode, psbt_in, rod_diameter, line_map, issues)
    solver_cfg = _parse_solver(data, eff_mode, line_map, issues)
    limits_in = _parse_limits(data, line_map, issues)
    outputs_in = _parse_outputs(data, line_map, issues)
    transient_in = _parse_transient(data, eff_mode, core_in, line_map, issues, base_dir=base_dir)
    coupling_in = _parse_coupling(data, line_map, issues)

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
                    reason="`initial_condition.enabled: true` exige informar `source` (pasta `*_RES` ou `checkpoint.npz`).",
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
        limits=limits_in,
        outputs=outputs_in,
        transient=transient_in,
        coupling=coupling_in,
        initial_condition=ic_in,
        source_path=source_path,
        base_dir=base_dir,
    )


# ==================== SERIALIZAÇÃO CANÔNICA (ROUND-TRIP) ====================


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
    return out


def _simulation_input_to_dict(sim: SimulationInput) -> dict[str, Any]:
    case_d: dict[str, Any] = {
        "name": sim.case.name,
        "description": sim.case.description,
        "schema_version": sim.case.schema_version,
    }
    if sim.case.is_example:
        case_d["is_example"] = True
    doc: dict[str, Any] = {"case": case_d}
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
                        "loss_model": sg_t.loss_model,
                        "vane_pattern": sg_t.vane_pattern,
                        "decay_superposition": sg_t.decay_superposition,
                    }
                    if sg_t.preset == "legacy_mid":
                        sg_td["k_grid_mid"] = sg_t.k_grid_mid
                    if sg_t.preset == "uniform_mv":
                        sg_td["n_grids"] = sg_t.n_grids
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
    else:
        op_d["mass_flux"] = op.mass_flux
        op_d["total_power"] = op.total_power
    doc["operating"] = op_d

    # Spacer grids
    sg = sim.spacer_grids
    sg_d: dict[str, Any] = {
        "preset": sg.preset,
        "loss_model": sg.loss_model,
        "vane_pattern": sg.vane_pattern,
        "decay_superposition": sg.decay_superposition,
    }
    if sg.preset == "legacy_mid":
        sg_d["k_grid_mid"] = sg.k_grid_mid
    if sg.preset == "uniform_mv":
        sg_d["n_grids"] = sg.n_grids
        sg_d["k_loss"] = sg.k_loss
    if sg.grids_db is not None:
        sg_d["grids_db"] = sg.grids_db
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
        "two_phase": s.two_phase,
        "void_model": s.void_model,
        "subcooled_boiling": s.subcooled_boiling,
        "subcooled_boiling_model": s.subcooled_boiling_model,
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

    if sim.coupling is not None:
        cp = sim.coupling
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
            "openmc": {
                "driver": cp.openmc_driver,
                "max_iterations": cp.openmc_max_iterations,
                "tol_power": cp.openmc_tol_power,
                "tol_t_fuel_k": cp.openmc_tol_t_fuel_k,
                "tol_rho_kg_m3": cp.openmc_tol_rho_kg_m3,
                "tol_keff_pcm": cp.openmc_tol_keff_pcm,
                "use_mc_sigma": cp.openmc_use_mc_sigma,
                "mc_noise_rel": cp.openmc_mc_noise_rel,
                "working_dir": cp.openmc_working_dir,
            },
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

    return doc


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
                "Consulta 'banana' para a seção `coupling`.",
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
                "A seção `coupling` deve ser um mapeamento YAML.",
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
                    f"Consulta 'banana' ou tipo inválido em `coupling.{sec_key}`.",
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
                f"omega_max ({rel_omax}) deve ser >= omega_min ({rel_omin}).",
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
                    "Informe exatamente 3 inteiros distintos >= 1 (ex.: [6, 12, 24]).",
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

    omc_driver = _validate_enum(
        omc_m,
        "driver",
        COUPLING_OPENMC_FIELDS["driver"],
        "coupling.openmc.driver",
        line_map,
        issues,
        default="surrogate",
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


# ==================== PRESETS & TEMPLATES BASEADOS EM ARQUIVOS YAML ====================


def list_templates() -> dict[str, str]:
    """Retorna `{nome_preset: descrição + arquivo .yaml}` de todos os presets oficiais."""
    return list_template_names_map()


def get_preset_path(name: str) -> Path:
    """Retorna o caminho físico do arquivo `.yaml` de um exemplo em `examples/` (suporta 'banana')."""
    if not is_banana_token(name):
        path = resolve_example_path(name)
        if path is not None and path.is_file():
            return path

    spec = FieldSpec(
        name="example",
        kind="enum",
        summary=(
            "Arquivo YAML de exemplo em `examples/<tema>/` ou template de banco modular "
            "(`materials_db`, `grids_db`) em `src/pysubchannel/data/templates/`."
        ),
        choices=list_template_names_map(),
        default="bundles/pwr_3x3",
        example="pysubchannel init bundles/pwr_3x3 -o caso.yaml",
    )
    all_keys: list[str] = []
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
        f"Exemplo/template desconhecido {name!r}.",
        {},
        suggestion=suggest_closest(name.strip().lower(), all_keys),
    )
    raise InputValidationError([issue])


def generate_template(template_name: str = "bundle", *, strip_example_flag: bool = False) -> str:
    """Lê e retorna o texto YAML comentado de um exemplo em `examples/` ou template de banco."""
    if not is_banana_token(template_name):
        db_path = resolve_db_template_path(template_name)
        if db_path is not None and db_path.is_file():
            text = db_path.read_text(encoding="utf-8")
            return strip_example_flag_from_yaml(text, keep_as_example=False) if strip_example_flag else text
    path = get_preset_path(template_name)
    text, _ = read_example_text(str(path))
    return strip_example_flag_from_yaml(text, keep_as_example=False) if strip_example_flag else text


def load_input(path: str | Path) -> SimulationInput:
    """Atalho de alto nível para carregar e validar um arquivo único YAML/JSON."""
    return SimulationInput.from_file(path)


def validate_input(source: str | Path | Mapping[str, Any]) -> SimulationInput:
    """Valida um caminho de arquivo ou dicionário, retornando ``SimulationInput`` ou lançando ``InputValidationError``."""
    if isinstance(source, Mapping):
        return SimulationInput.from_dict(source)
    return SimulationInput.from_file(source)


def resolve_core_mask_array(core: CoreGeometryInput) -> np.ndarray:
    """Converte ``core.core_mask`` imutável em array booleano 2D NumPy."""
    return np.asarray(core.core_mask, dtype=np.bool_)
