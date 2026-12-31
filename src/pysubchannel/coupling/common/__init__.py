"""Code-agnostic multiphysics coupling utilities (`MeshMapper`, `FieldRelaxer`, GCI, 4-way)."""

from pysubchannel.coupling.common.mesh_mapper import (
    MeshMapper,
    SessionCoordinates,
    build_axial_overlap_matrix,
    build_box_overlap_matrix,
    extract_session_coordinates,
)
from pysubchannel.coupling.common.orchestrator import (
    Multiphysics4WayConfig,
    Multiphysics4WayOrchestrator,
)
from pysubchannel.coupling.common.relaxation import FieldRelaxer, RelaxationConfig
from pysubchannel.coupling.common.uncertainty import (
    DiscretizationUncertaintyReport,
    GCIProfileResult,
    GCIScalarResult,
    compute_gci_profile,
    compute_gci_scalar,
    run_gci_discretization_study,
)

__all__ = [
    "DiscretizationUncertaintyReport",
    "FieldRelaxer",
    "GCIProfileResult",
    "GCIScalarResult",
    "MeshMapper",
    "Multiphysics4WayConfig",
    "Multiphysics4WayOrchestrator",
    "RelaxationConfig",
    "SessionCoordinates",
    "build_axial_overlap_matrix",
    "build_box_overlap_matrix",
    "compute_gci_profile",
    "compute_gci_scalar",
    "extract_session_coordinates",
    "run_gci_discretization_study",
]
