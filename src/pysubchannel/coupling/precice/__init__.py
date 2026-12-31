"""preCICE v3 out-of-process multiphysics coupling subpackage (OpenFOAM / OFFBEAT)."""

from pysubchannel.coupling.precice.adapter import (
    PRECICE_SCENARIOS,
    InMemoryPreciceBroker,
    InMemoryPreciceParticipant,
    PreciceCoupler,
    PreciceCouplingConfig,
    PreciceMeshInterface,
    PreciceParticipantProtocol,
    create_precice_participant,
    generate_precice_config_xml,
)

__all__ = [
    "InMemoryPreciceBroker",
    "InMemoryPreciceParticipant",
    "PRECICE_SCENARIOS",
    "PreciceCoupler",
    "PreciceCouplingConfig",
    "PreciceMeshInterface",
    "PreciceParticipantProtocol",
    "create_precice_participant",
    "generate_precice_config_xml",
]
