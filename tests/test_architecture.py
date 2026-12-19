from __future__ import annotations

import ast
import inspect
from pathlib import Path

from pysubchannel.coupling.base import CouplableThermalHydraulics
from pysubchannel.session import SubchannelSession

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src" / "pysubchannel"

# Dependências pesadas, GPL ou de acoplamento externo proibidas nas camadas do núcleo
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
    }
)

# Tipos Python de alto nível proibidos em assinaturas de funções @njit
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
    """Retorna `(modulo_importado, nome_funcao_ou_None, dentro_de_njit)`."""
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
    """Enforce estrito do DAG de camadas: camadas inferiores nunca importam superiores."""
    layer_forbidden: dict[str, tuple[str, ...]] = {
        # Anel 0A: SoA puro & tabelas de propriedades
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
            "pysubchannel.benchmarks",
        ),
        # Anel 0B: Fechamentos físicos & condução radial 1D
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
            "pysubchannel.benchmarks",
        ),
        # Anel 1: Backends numéricos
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
            "pysubchannel.benchmarks",
        ),
        # Anel 2: Builders, Sessão & Desempenho
        "pysubchannel.core.builders": (
            "pysubchannel.backends",
            "pysubchannel.session",
            "pysubchannel.performance",
            "pysubchannel.coupling",
            "pysubchannel.optimization",
            "pysubchannel.gui",
            "pysubchannel.io",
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
            "pysubchannel.benchmarks",
        ),
        "pysubchannel.session": (
            "pysubchannel.coupling",
            "pysubchannel.optimization",
            "pysubchannel.gui",
            "pysubchannel.io",
            "pysubchannel.benchmarks",
        ),
        "pysubchannel.performance": (
            "pysubchannel.coupling",
            "pysubchannel.optimization",
            "pysubchannel.gui",
            "pysubchannel.io",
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
                        violations.append(f"{mod_name} importa módulo proibido '{target}'")

    assert not violations, "Violações do DAG de camadas:\n" + "\n".join(violations)


def test_no_forbidden_third_party_dependencies_in_core() -> None:
    """Garante núcleo MIT puro e proíbe CoolProp/GPL/acoplamentos dentro dos loops numéricos."""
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

            # Únicas exceções sancionadas:
            # 1) import lazy do CoolProp no construtor offline da tabela 2D;
            # 2) import lazy opcional do pyamg (MIT) no pré-condicionador AMG do backend.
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
                    f"{mod_name} (escopo={func_name or 'top-level'}, njit={in_njit}) "
                    f"importa dependência proibida '{target}'"
                )

    assert not violations, "Dependências externas proibidas no núcleo:\n" + "\n".join(violations)


def test_njit_kernels_strict_soa_and_caching() -> None:
    """Verifica que todo kernel `@njit` usa `cache=True` e aceita apenas escalares/arrays."""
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

            # 1. Exigir cache=True (essencial para partidas rápidas em campanhas Dakota)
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
                violations.append(f"{mod_name}.{node.name}: @njit deve especificar cache=True")

            # 2. Proibir objetos/containers Python nas anotações de parâmetros
            all_args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
            for arg in all_args:
                if arg.annotation is None:
                    continue
                for sub in ast.walk(arg.annotation):
                    if isinstance(sub, ast.Name) and sub.id in FORBIDDEN_NJIT_PARAM_TYPES:
                        violations.append(
                            f"{mod_name}.{node.name}({arg.arg}: {ast.unparse(arg.annotation)}): "
                            f"tipo '{sub.id}' proibido em kernel @njit"
                        )

    assert not violations, "Violações de contrato @njit/SoA:\n" + "\n".join(violations)


def test_session_conforms_to_couplable_protocol() -> None:
    """Garante que `SubchannelSession` cumpre integralmente `CouplableThermalHydraulics`."""
    protocol_methods = {
        name: member
        for name, member in inspect.getmembers(CouplableThermalHydraulics)
        if not name.startswith("_") and callable(member)
    }
    assert protocol_methods, "Protocolo CouplableThermalHydraulics não possui métodos públicos."

    for name, proto_fn in protocol_methods.items():
        assert hasattr(SubchannelSession, name), f"SubchannelSession não implementa '{name}'."
        impl_fn = getattr(SubchannelSession, name)
        proto_params = list(inspect.signature(proto_fn).parameters.keys())
        impl_params = list(inspect.signature(impl_fn).parameters.keys())
        assert impl_params == proto_params, (
            f"Assinatura incompatível em '{name}': esperado {proto_params}, obtido {impl_params}"
        )


def test_core_governance_documents_exist() -> None:
    """Assegura presença dos documentos normativos de física, arquitetura e diretrizes IA."""
    for rel_path in ("AGENTS.md", "docs/PHYSICS_SPEC.md", "docs/ARCHITECTURE.md"):
        assert (REPO_ROOT / rel_path).is_file(), f"Documento normativo ausente: {rel_path}"


def test_no_hardcoded_material_properties_in_fuel_module() -> None:
    """Garante filosofia modular: propriedades de UO2/Zircaloy vivem apenas em `data/materials.yaml`."""
    fuel_src = (SRC_ROOT / "core" / "fuel.py").read_text(encoding="utf-8")
    tree = ast.parse(fuel_src)
    func_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "_k_uo2_fink" not in func_names
    assert "_k_zircaloy_matpro" not in func_names
    for forbidden_literal in ("7.5408", "17.692", "3.6142", "16.35", "7.51", "2.09e-2", "1.45e-5", "7.67e-9"):
        assert forbidden_literal not in fuel_src, (
            f"Constante de material hardcoded encontrada em core/fuel.py: {forbidden_literal}"
        )

    for yaml_name in (
        "materials.yaml",
        "kinetics.yaml",
        "spacer_grids.yaml",
        "assemblies.yaml",
        "benchmarks_santos2012.yaml",
    ):
        assert (SRC_ROOT / "data" / yaml_name).is_file(), f"Banco YAML ausente: {yaml_name}"


def test_no_hardcoded_kinetics_constants_in_kinetics_module() -> None:
    """Garante que parâmetros Keepin/ANS-5.1 vivam exclusivamente em `data/kinetics.yaml`."""
    kin_path = SRC_ROOT / "core" / "kinetics.py"
    if not kin_path.is_file():
        return
    kin_src = kin_path.read_text(encoding="utf-8")
    for forbidden_literal in ("0.65057", "0.51264", "22.138", "0.0124", "0.0305", "0.00299"):
        assert forbidden_literal not in kin_src, (
            f"Constante nuclear hardcoded encontrada em core/kinetics.py: {forbidden_literal}"
        )


def test_coupling_optional_imports_are_lazy() -> None:
    """Garante que dependências opcionais de acoplamento nunca sejam importadas no nível de módulo."""
    optional_pkgs = frozenset({"openmc", "precice", "pyprecice", "fmpy", "pythonfmu", "h5py"})
    coupling_dir = SRC_ROOT / "coupling"
    violations: list[str] = []
    for py_file in sorted(coupling_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        mod_name = _module_name_from_path(py_file)
        for target, func_name, _ in _iter_imports_with_scope(tree, mod_name):
            root_pkg = target.split(".")[0]
            if func_name is None and root_pkg in optional_pkgs:
                violations.append(f"{py_file.name}: import top-level proibido '{target}'")
    assert not violations, "Imports opcionais não-lazy em coupling/:\n" + "\n".join(violations)
