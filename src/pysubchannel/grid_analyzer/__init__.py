"""Integrated Spacer Grid Thermal-Hydraulic Analyzer & Experimental Database (Ring 3).

Incorporates the curated experimental/CFD spacer-grid database (1,091 rows, 137 grids,
including 33 peer-reviewed configurations from 10 papers + 28-paper literature catalog),
single-phase & two-phase model benchmarking, Pareto envelope extraction, pure-NumPy
regression builder, and direct export to PySubchannel `SpacerGridSpec` / YAML.
"""

from pysubchannel.grid_analyzer.engine import (
    DEFAULT_CATALOG_PATH,
    DEFAULT_DATASET_PATH,
    REGRESSION_METHODS,
    SAT_PROPS,
    SP_HEAT_TRANSFER_MODELS,
    SP_PRESSURE_MODELS,
    SP_SFI_MODELS,
    benchmark_models,
    build_spacer_grid_spec_from_analyzer,
    build_spacer_grids_yaml_section,
    compare_grids,
    compute_pareto_envelope,
    evaluate_grid_profile,
    filter_dataset,
    fit_grid_regression,
    list_unique_grids,
    load_literature_catalog,
    load_spacer_grid_dataset,
    recommend_model_for_grid,
)

__all__ = [
    "DEFAULT_CATALOG_PATH",
    "DEFAULT_DATASET_PATH",
    "REGRESSION_METHODS",
    "SAT_PROPS",
    "SP_HEAT_TRANSFER_MODELS",
    "SP_PRESSURE_MODELS",
    "SP_SFI_MODELS",
    "benchmark_models",
    "build_spacer_grid_spec_from_analyzer",
    "build_spacer_grids_yaml_section",
    "compare_grids",
    "compute_pareto_envelope",
    "evaluate_grid_profile",
    "filter_dataset",
    "fit_grid_regression",
    "list_unique_grids",
    "load_literature_catalog",
    "load_spacer_grid_dataset",
    "recommend_model_for_grid",
]
