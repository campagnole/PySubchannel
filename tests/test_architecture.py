from __future__ import annotations

import ast
import inspect
from pathlib import Path

from pysubchannel.coupling.base import CouplableThermalHydraulics
from pysubchannel.session import SubchannelSession

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src" / "pysubchannel"

# Heavy, GPL, or external coupling dependencies forbidden in the core layers
FORBIDDEN_CORE_THIRD_PARTY = frozenset(
    {
        "CoolProp",
        "iapws",
        "openmc",
        "pyprecice",
        "precice",
        "fmpy",
        "pythonfmu",
        "pyvista",
        "vtk",
        "dakota",
        "matplotlib",
        "fastapi",
        "flask",
        "PyQt5",
        "PySide6",
        "pyamg",
        "pydantic",
    }
)

# High-level Python types forbidden in @njit function signatures
FORBIDDEN_NJIT_PARAM_TYPES = frozenset(
    {
        "dict",
        "Dict",
        "list",
        "List",
        "set",
        "Set",
        "tuple",
        "Tuple",
        "Any",
        "object",
        "SubchannelGeometry",
        "SubchannelState",
        "FluidTable2D",
        "PWRAssembly",
        "FuelRodSpec",
        "FuelRodState",
        "SolverConfig",
        "SubchannelSession",
        "KineticsSpec",
        "PointKineticsSpec",
        "DecayHeatSpec",
        "KineticsState",
        "SessionCheckpoint",
    }
)


def _module_name_from_path(py_file: Path) -> str:
    rel = py_file.relative_to(REPO_ROOT / "src").with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _resolve_import_target(current_module: str, node: ast.ImportFrom) -> str:
    if node.level == 0:
        return node.module or ""
    parts = current_module.split(".")
    base = parts[: max(0, len(parts) - node.level)]
    if node.module:
        base.append(node.module)
    return ".".join(base)


def _iter_imports_with_scope(
    tree: ast.AST, current_module: str
) -> list[tuple[str, str | None, bool]]:
    """Return `(imported_module, function_name_or_None, inside_njit)`."""
    results: list[tuple[str, str | None, bool]] = []

    def _is_njit_decorator(dec: ast.expr) -> bool:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Name):
            return target.id == "njit"
        if isinstance(target, ast.Attribute):
            return target.attr == "njit"
        return False

    def _visit(node: ast.AST, func_name: str | None, in_njit: bool) -> None:
        if isinstance(node, ast.FunctionDef):
            fn_njit = in_njit or any(_is_njit_decorator(d) for d in node.decorator_list)
            for child in ast.iter_child_nodes(node):
                _visit(child, node.name, fn_njit)
            return

        if isinstance(node, ast.Import):
            for alias in node.names:
                results.append((alias.name, func_name, in_njit))
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_import_target(current_module, node)
            if base:
                results.append((base, func_name, in_njit))
                for alias in node.names:
                    results.append((f"{base}.{alias.name}", func_name, in_njit))

        for child in ast.iter_child_nodes(node):
            _visit(child, func_name, in_njit)

    _visit(tree, None, False)
    return results


def _has_prefix(module: str, forbidden_prefixes: tuple[str, ...]) -> bool:
    return any(module == p or module.startswith(f"{p}.") for p in forbidden_prefixes)


def test_layer_dag_import_boundaries() -> None:
    """Strictly enforce the layer DAG: lower layers never import upper layers."""
    layer_forbidden: dict[str, tuple[str, ...]] = {
        # Ring 0A: pure SoA & property tables
        "pysubchannel.core.state": (
            "pysubchannel.closures",
            "pysubchannel.core.fuel",
            "pysubchannel.core.builders",
            "pysubchannel.core.grids",
            "pysubchannel.core.core_map",
            "pysubchannel.backends",
            "pysubchannel.session",
            "pysubchannel.performance",
            "pysubchannel.coupling",
            "pysubchannel.optimization",
            "pysubchannel.gui",
            "pysubchannel.io",
            "pysubchannel.config",
            "pysubchannel.logging_utils",
            "pysubchannel.benchmarks",
        ),
        "pysubchannel.core.geometry": (
            "pysubchannel.closures",
            "pysubchannel.core.fuel",
            "pysubchannel.core.builders",
            "pysubchannel.core.grids",
            "pysubchannel.core.core_map",
            "pysubchannel.backends",
            "pysubchannel.session",
            "pysubchannel.performance",
            "pysubchannel.coupling",
            "pysubchannel.optimization",
            "pysubchannel.gui",
            "pysubchannel.io",
            "pysubchannel.config",
            "pysubchannel.logging_utils",
            "pysubchannel.benchmarks",
        ),
        "pysubchannel.core.properties": (
            "pysubchannel.closures",
            "pysubchannel.core.fuel",
            "pysubchannel.core.builders",
            "pysubchannel.core.grids",
            "pysubchannel.core.core_map",
            "pysubchannel.backends",
            "pysubchannel.session",
            "pysubchannel.performance",
            "pysubchannel.coupling",
            "pysubchannel.optimization",
            "pysubchannel.gui",
            "pysubchannel.io",
            "pysubchannel.config",
            "pysubchannel.logging_utils",
            "pysubchannel.benchmarks",
        ),
        "pysubchannel.core.database": (
            "pysubchannel.closures",
            "pysubchannel.core.fuel",
            "pysubchannel.core.builders",
            "pysubchannel.core.grids",
            "pysubchannel.core.core_map",
            "pysubchannel.backends",
            "pysubchannel.session",
            "pysubchannel.performance",
            "pysubchannel.coupling",
            "pysubchannel.optimization",
            "pysubchannel.gui",
            "pysubchannel.io",
            "pysubchannel.config",
            "pysubchannel.logging_utils",
            "pysubchannel.benchmarks",
        ),
        # Ring 0B: physical closures & 1D radial conduction
        "pysubchannel.closures": (
            "pysubchannel.core.builders",
            "pysubchannel.core.grids",
            "pysubchannel.core.core_map",
            "pysubchannel.backends",
            "pysubchannel.session",
            "pysubchannel.performance",
            "pysubchannel.coupling",
            "pysubchannel.optimization",
            "pysubchannel.gui",
            "pysubchannel.io",
            "pysubchannel.config",
            "pysubchannel.logging_utils",
            "pysubchannel.benchmarks",
        ),
        "pysubchannel.core.fuel": (
            "pysubchannel.core.builders",
            "pysubchannel.core.grids",
            "pysubchannel.core.core_map",
            "pysubchannel.backends",
            "pysubchannel.session",
            "pysubchannel.performance",
            "pysubchannel.coupling",
            "pysubchannel.optimization",
            "pysubchannel.gui",
            "pysubchannel.io",
            "pysubchannel.config",
            "pysubchannel.logging_utils",
            "pysubchannel.benchmarks",
        ),
        "pysubchannel.core.kinetics": (
            "pysubchannel.core.builders",
            "pysubchannel.core.grids",
            "pysubchannel.core.core_map",
            "pysubchannel.backends",
            "pysubchannel.session",
            "pysubchannel.performance",
            "pysubchannel.coupling",
            "pysubchannel.optimization",
            "pysubchannel.gui",
            "pysubchannel.io",
            "pysubchannel.config",
            "pysubchannel.logging_utils",
            "pysubchannel.benchmarks",
        ),
        # Ring 1: numerical backends
        "pysubchannel.backends": (
            "pysubchannel.core.builders",
            "pysubchannel.core.grids",
            "pysubchannel.core.core_map",
            "pysubchannel.session",
            "pysubchannel.performance",
            "pysubchannel.coupling",
            "pysubchannel.optimization",
            "pysubchannel.gui",
            "pysubchannel.io",
            "pysubchannel.config",
            "pysubchannel.logging_utils",
            "pysubchannel.benchmarks",
        ),
        # Ring 2: builders, session & performance
        "pysubchannel.core.builders": (
            "pysubchannel.backends",
            "pysubchannel.session",
            "pysubchannel.performance",
            "pysubchannel.coupling",
            "pysubchannel.optimization",
            "pysubchannel.gui",
            "pysubchannel.io",
            "pysubchannel.config",
            "pysubchannel.logging_utils",
            "pysubchannel.benchmarks",
        ),
        "pysubchannel.core.grids": (
            "pysubchannel.backends",
            "pysubchannel.session",
            "pysubchannel.performance",
            "pysubchannel.coupling",
            "pysubchannel.optimization",
            "pysubchannel.gui",
            "pysubchannel.io",
            "pysubchannel.config",
            "pysubchannel.logging_utils",
            "pysubchannel.benchmarks",
        ),
        "pysubchannel.core.core_map": (
            "pysubchannel.backends",
            "pysubchannel.session",
            "pysubchannel.performance",
            "pysubchannel.coupling",
            "pysubchannel.optimization",
            "pysubchannel.gui",
            "pysubchannel.io",
            "pysubchannel.config",
            "pysubchannel.logging_utils",
            "pysubchannel.benchmarks",
        ),
        "pysubchannel.session": (
            "pysubchannel.coupling",
            "pysubchannel.optimization",
            "pysubchannel.gui",
            "pysubchannel.io",
            "pysubchannel.config",
            "pysubchannel.logging_utils",
            "pysubchannel.benchmarks",
        ),
        "pysubchannel.performance": (
            "pysubchannel.coupling",
            "pysubchannel.optimization",
            "pysubchannel.gui",
            "pysubchannel.io",
            "pysubchannel.config",
            "pysubchannel.logging_utils",
            "pysubchannel.benchmarks",
        ),
    }

    violations: list[str] = []
    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        mod_name = _module_name_from_path(py_file)
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        imports = _iter_imports_with_scope(tree, mod_name)

        for layer_prefix, forbidden in layer_forbidden.items():
            if mod_name == layer_prefix or mod_name.startswith(f"{layer_prefix}."):
                for target, _, _ in imports:
                    if _has_prefix(target, forbidden):
                        violations.append(f"{mod_name} imports forbidden module '{target}'")

    assert not violations, "Layer DAG violations:\n" + "\n".join(violations)


def test_no_forbidden_third_party_dependencies_in_core() -> None:
    """Ensure a pure MIT core and forbid CoolProp/GPL/couplings inside numerical loops."""
    protected_prefixes = (
        "pysubchannel.core",
        "pysubchannel.closures",
        "pysubchannel.backends",
        "pysubchannel.session",
        "pysubchannel.performance",
    )
    violations: list[str] = []

    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        mod_name = _module_name_from_path(py_file)
        if not _has_prefix(mod_name, protected_prefixes):
            continue

        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for target, func_name, in_njit in _iter_imports_with_scope(tree, mod_name):
            root_pkg = target.split(".")[0]
            if root_pkg not in FORBIDDEN_CORE_THIRD_PARTY:
                continue

            # Only sanctioned exceptions:
            # 1) lazy import of CoolProp in the offline 2D table builder;
            # 2) optional lazy import of pyamg (MIT) in the backend AMG preconditioner.
            is_sanctioned_coolprop = (
                mod_name == "pysubchannel.core.properties"
                and root_pkg == "CoolProp"
                and func_name == "build_iapws_table"
                and not in_njit
            )
            is_sanctioned_pyamg = (
                mod_name
                in (
                    "pysubchannel.backends.numba_cpu",
                    "pysubchannel.backends.linear_solvers",
                )
                and root_pkg == "pyamg"
                and func_name is not None
                and not in_njit
            )
            if not (is_sanctioned_coolprop or is_sanctioned_pyamg):
                violations.append(
                    f"{mod_name} (scope={func_name or 'top-level'}, njit={in_njit}) "
                    f"imports forbidden dependency '{target}'"
                )

    assert not violations, "Forbidden external dependencies in core:\n" + "\n".join(violations)


def test_njit_kernels_strict_soa_and_caching() -> None:
    """Verify that every `@njit` kernel uses `cache=True` and accepts only scalars/arrays."""
    violations: list[str] = []

    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        mod_name = _module_name_from_path(py_file)
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue

            njit_decs: list[ast.expr] = []
            for dec in node.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                if (isinstance(target, ast.Name) and target.id == "njit") or (
                    isinstance(target, ast.Attribute) and target.attr == "njit"
                ):
                    njit_decs.append(dec)

            if not njit_decs:
                continue

            # 1. Require cache=True (essential for fast startups in Dakota campaigns)
            has_cache_true = False
            for dec in njit_decs:
                if isinstance(dec, ast.Call):
                    for kw in dec.keywords:
                        if (
                            kw.arg == "cache"
                            and isinstance(kw.value, ast.Constant)
                            and kw.value.value is True
                        ):
                            has_cache_true = True
            if not has_cache_true:
                violations.append(f"{mod_name}.{node.name}: @njit must specify cache=True")

            # 2. Forbid Python objects/containers in parameter annotations
            all_args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
            for arg in all_args:
                if arg.annotation is None:
                    continue
                for sub in ast.walk(arg.annotation):
                    if isinstance(sub, ast.Name) and sub.id in FORBIDDEN_NJIT_PARAM_TYPES:
                        violations.append(
                            f"{mod_name}.{node.name}({arg.arg}: {ast.unparse(arg.annotation)}): "
                            f"type '{sub.id}' forbidden in @njit kernel"
                        )

    assert not violations, "@njit/SoA contract violations:\n" + "\n".join(violations)


def test_session_conforms_to_couplable_protocol() -> None:
    """Ensure `SubchannelSession` fully implements `CouplableThermalHydraulics`."""
    protocol_methods = {
        name: member
        for name, member in inspect.getmembers(CouplableThermalHydraulics)
        if not name.startswith("_") and callable(member)
    }
    assert protocol_methods, "CouplableThermalHydraulics protocol has no public methods."

    for name, proto_fn in protocol_methods.items():
        assert hasattr(SubchannelSession, name), f"SubchannelSession does not implement '{name}'."
        impl_fn = getattr(SubchannelSession, name)
        proto_params = list(inspect.signature(proto_fn).parameters.keys())
        impl_params = list(inspect.signature(impl_fn).parameters.keys())
        assert impl_params == proto_params, (
            f"Incompatible signature in '{name}': expected {proto_params}, got {impl_params}"
        )


def test_core_governance_documents_exist() -> None:
    """Ensure normative physics, architecture, and AI guideline documents exist."""
    for rel_path in ("AGENTS.md", "docs/PHYSICS_SPEC.md", "docs/ARCHITECTURE.md"):
        assert (REPO_ROOT / rel_path).is_file(), f"Missing normative document: {rel_path}"


def test_no_hardcoded_material_properties_in_fuel_module() -> None:
    """Ensure modular philosophy: UO2/Zircaloy properties live only in `data/materials.yaml`."""
    fuel_src = (SRC_ROOT / "core" / "fuel.py").read_text(encoding="utf-8")
    tree = ast.parse(fuel_src)
    func_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "_k_uo2_fink" not in func_names
    assert "_k_zircaloy_matpro" not in func_names
    for forbidden_literal in ("7.5408", "17.692", "3.6142", "16.35", "7.51", "2.09e-2", "1.45e-5", "7.67e-9"):
        assert forbidden_literal not in fuel_src, (
            f"Hardcoded material constant found in core/fuel.py: {forbidden_literal}"
        )

    for yaml_name in (
        "materials.yaml",
        "kinetics.yaml",
        "spacer_grids.yaml",
        "assemblies.yaml",
    ):
        assert (SRC_ROOT / "data" / yaml_name).is_file(), f"Missing YAML database: {yaml_name}"


def test_no_hardcoded_kinetics_constants_in_kinetics_module() -> None:
    """Ensure Keepin/ANS-5.1 parameters live exclusively in `data/kinetics.yaml`."""
    kin_path = SRC_ROOT / "core" / "kinetics.py"
    if not kin_path.is_file():
        return
    kin_src = kin_path.read_text(encoding="utf-8")
    for forbidden_literal in ("0.65057", "0.51264", "22.138", "0.0124", "0.0305", "0.00299"):
        assert forbidden_literal not in kin_src, (
            f"Hardcoded nuclear constant found in core/kinetics.py: {forbidden_literal}"
        )


def test_coupling_optional_imports_are_lazy() -> None:
    """Ensure optional coupling dependencies are never imported at module level."""
    optional_pkgs = frozenset({"openmc", "precice", "pyprecice", "fmpy", "pythonfmu", "h5py"})
    coupling_dir = SRC_ROOT / "coupling"
    violations: list[str] = []
    for py_file in sorted(coupling_dir.rglob("*.py")):
        if py_file.name.startswith("_") and py_file.name != "__init__.py":
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        mod_name = _module_name_from_path(py_file)
        for target, func_name, _ in _iter_imports_with_scope(tree, mod_name):
            root_pkg = target.split(".")[0]
            if func_name is None and root_pkg in optional_pkgs:
                violations.append(f"{py_file.relative_to(coupling_dir)}: forbidden top-level import '{target}'")
    assert not violations, "Non-lazy optional imports in coupling/:\n" + "\n".join(violations)


def test_mpi_optional_imports_are_lazy() -> None:
    """Ensure optional MPI/partitioner dependencies (`mpi4py`, `pymetis`) are strictly lazy."""
    optional_mpi_pkgs = frozenset({"mpi4py", "pymetis"})
    violations: list[str] = []
    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        mod_name = _module_name_from_path(py_file)
        for target, func_name, in_njit in _iter_imports_with_scope(tree, mod_name):
            root_pkg = target.split(".")[0]
            if root_pkg in optional_mpi_pkgs and (func_name is None or in_njit):
                violations.append(
                    f"{mod_name} (scope={func_name or 'top-level'}, njit={in_njit}): "
                    f"forbidden non-lazy optional import '{target}'"
                )
    assert not violations, "Non-lazy optional MPI imports:\n" + "\n".join(violations)
