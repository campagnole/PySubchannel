# Local Guidelines — Numerical Backends (`src/pysubchannel/backends/`)

- **Import Boundary (Ring 1):** import only from `pysubchannel.core.{geometry,state,properties,fuel}` and `pysubchannel.closures.*`. Never import from `core.builders`, `session`, `coupling`, `optimization`, `performance`, `gui`, `io`, or `benchmarks`.
- **SoA & Numba Contracts:** every numerical kernel must use `@njit(cache=True)`, accept only scalars and contiguous arrays (`float64`, `int32`, `int8`), and avoid Python allocations inside the outer iterations of the SIMPLE scheme.
- **Units and Conservation:** all quantities are strictly SI (`float64`). Any modification to the linear solver, lateral mixing, or pressure-velocity coupling must preserve global mass error `< 1e-12`, energy `< 1e-11`, and symmetry `< 1e-12`.
- **Multi-Scale Scalability:** new sparse matrix (`P'`) routines must avoid dense assemblies and fallbacks that blow up RAM above `10^5` unknowns (preparation for full core).
