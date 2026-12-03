"""Provider profiles and registry schemas stay in step with component consumption."""

from __future__ import annotations

import dataclasses
import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fake_engine import FakeEngine

from chemrefine.engines.api import (
    ENGINES,
    BackendRequirement,
    ComponentCatalogDeclaring,
    ComponentCategory,
    ComponentDescriptor,
    get_engine,
)
from chemrefine.engines.qiskit import components
from chemrefine.engines.qiskit.backend import (
    BACKEND_PROFILES,
    BackendProfileRegistry,
    QiskitBackend,
)
from chemrefine.engines.qiskit.options import QiskitOptions
from chemrefine.engines.qiskit.registry import (
    ANSATZE,
    INITIAL_STATES,
    OPTIMIZERS,
    REGISTRIES,
    SAMPLERS,
    ComponentRegistry,
    ComponentSpec,
    NoComponentOptions,
    consumed_component_categories,
    validate_component_graph,
)
from chemrefine.errors import ConfigError
from chemrefine.introspect import schema_document


def test_catalog_matches_all_registered_models_and_defaults():
    """Every runtime selection is discoverable with precisely its validating schema."""
    engine = get_engine("qiskit")
    assert isinstance(engine, ComponentCatalogDeclaring)
    catalog = engine.component_catalog()
    defaults = QiskitOptions().component_selections()
    assert set(catalog) == set(REGISTRIES)
    for category, registry in REGISTRIES.items():
        assert catalog[category].default == defaults[category].name
        assert list(catalog[category].components) == sorted(registry.names())
        for name in registry.names():
            spec = registry.spec(name)
            described = catalog[category].components[name]
            assert described.options_schema == spec.options_cls.model_json_schema()
            assert described.requires == tuple(sorted(spec.requires))
            assert described.capabilities == tuple(sorted(spec.capabilities))
            assert described.status == spec.status
            assert described.supported_domains == spec.supported_domains
            assert described.backend_extra == (
                spec.backend_requirement.extra if spec.backend_requirement else None
            )
    document = schema_document()
    assert document["engines"]["qiskit"]["component_catalog"] == {
        name: dataclasses.asdict(category) for name, category in catalog.items()
    }
    assert document["engines"]["orca"]["component_catalog"] is None
    json.dumps(document)
    for name in ("skqd", "extended_sqd", "vqd", "qeom"):
        assert catalog["algorithm"].components[name].status == "experimental"
        assert catalog["algorithm"].components[name].supported_domains


def test_catalog_is_generic_and_reflects_registration(monkeypatch):
    """Introspection detects the capability rather than naming Qiskit specially."""
    category = ComponentCategory("demo", {"demo": ComponentDescriptor({"type": "object"})})

    class CatalogEngine(FakeEngine):
        """A third-party engine with its own nested selection."""

        def component_catalog(self):
            """Supply an ordinary public catalog declaration."""
            return {"solver": category}

    monkeypatch.setitem(ENGINES, "catalog_test", CatalogEngine)
    assert schema_document()["engines"]["catalog_test"]["component_catalog"] == {
        "solver": dataclasses.asdict(category)
    }
    registry = ComponentRegistry("demo")
    registry.register("new", requires=frozenset({"sampler"}))(lambda: pytest.fail("not built"))
    assert registry.describe("new").components["new"].requires == ("sampler",)


def test_drop_in_circuit_ansatz_is_discovered_and_validated(tmp_path, monkeypatch):
    """A single declaration supplies the catalog, schema and solver compatibility."""
    name = "drop_in_ansatz"
    (tmp_path / f"{name}.py").write_text(
        "from pydantic import Field\n"
        "from chemrefine.engines.qiskit.components.ansatze import FixedCircuitAnsatz\n"
        "class Demo(FixedCircuitAnsatz):\n"
        "    reps: int = Field(2, ge=1)\n"
        "    def layers(self, context): raise AssertionError('built during preflight')\n"
        f"Demo.register({name!r})\n"
    )
    (tmp_path / "_private.py").write_text("raise AssertionError('private helper loaded')")
    monkeypatch.setattr(ANSATZE, "_specs", ANSATZE._specs.copy())
    monkeypatch.setattr(components, "__path__", [str(tmp_path)])
    try:
        assert components._load_components() == [name]
        entry = get_engine("qiskit").component_catalog()["ansatz"].components[name]
        assert entry.options_schema["properties"]["reps"]["default"] == 2
        validate_component_graph(QiskitOptions(algorithm="vqe", ansatz=name))
        with pytest.raises(ConfigError, match="reps"):
            validate_component_graph(QiskitOptions(ansatz={"name": name, "options": {"reps": 0}}))
        with pytest.raises(ConfigError, match="operator_pool"):
            validate_component_graph(QiskitOptions(algorithm="adapt_vqe", ansatz=name))
    finally:
        sys.modules.pop(f"{components.__name__}.{name}", None)
        if hasattr(components, name):
            delattr(components, name)


def test_solver_discovery_loads_a_public_extension_once(tmp_path, monkeypatch):
    """Both the CLI catalog and worker can discover the same named extension."""
    from chemrefine.engines.qiskit import solvers
    from chemrefine.engines.qiskit.registry import ALGORITHMS

    name = "custom_solver"
    (tmp_path / "custom_solver.py").write_text(
        "from chemrefine.engines.qiskit.registry import ALGORITHMS\n"
        "@ALGORITHMS.register('custom_solver', execution='native')\n"
        "def build_custom_solver(**kwargs): raise AssertionError('called during discovery')\n"
    )
    (tmp_path / "_private.py").write_text("raise AssertionError('private module imported')")
    monkeypatch.setattr(solvers, "__path__", [str(tmp_path)])
    monkeypatch.setattr(ALGORITHMS, "_specs", ALGORITHMS._specs.copy())
    try:
        solvers.load_solvers()
        solvers.load_solvers()
        assert name in get_engine("qiskit").component_catalog()["algorithm"].components
        validate_component_graph(QiskitOptions(algorithm=name))
    finally:
        sys.modules.pop(f"{solvers.__name__}.{name}", None)
        vars(solvers).pop(name, None)


@pytest.mark.parametrize(
    "former, current",
    [
        ("active_space", "problem"),
        ("integral_source", "problem"),
        ("data", "integrals"),
        ("integral_io", "integrals"),
        ("profiles", "backend"),
        ("operators", "context"),
        ("reporting", "result"),
        ("metrics", "result"),
        ("bundles", "artifacts.bundles"),
        ("circuit_io", "artifacts.circuit_io"),
        ("circuit_storage", "artifacts.circuit_io"),
        ("qpy_validation", "artifacts.qpy_validation"),
        ("state_io", "artifacts.state_io"),
        ("components.estimators", "components.primitives"),
        ("components.samplers", "components.primitives"),
        ("aer_diagnostics", "components.primitives"),
        ("execution", "components.primitives"),
        ("runtime", "components.runtime"),
        ("journal", "components.journal"),
        ("runtime_options", "components.runtime_options"),
        ("sampling", "components.sampling"),
        ("components.qnspsa", "components.optimizers"),
        ("components.initial_points", "components.initialization"),
        ("components.initial_states", "components.initialization"),
        ("mapping", "components.mappers"),
        ("tapering", "components.tapering"),
        ("encodings", "components.encodings"),
    ],
)
def test_legacy_components_share_module_state(former, current):
    """Patches, provider hooks and class identities reach the canonical implementation."""
    prefix = "chemrefine.engines.qiskit."
    assert importlib.import_module(prefix + former) is importlib.import_module(prefix + current)


def test_split_modules_preserve_scientific_imports():
    """Historical imports still return the same class or function across module splits."""
    from chemrefine.engines.qiskit import context, fermionic, integrals, native, problem, result
    from chemrefine.engines.qiskit.components import krylov, subspace_algorithms
    from chemrefine.engines.qiskit.solvers import extended_sqd, skqd, sqd, sqdrift

    assert fermionic.PreparedProblem is problem.PreparedProblem
    assert fermionic.to_ffsim_hamiltonian is integrals.to_ffsim_hamiltonian
    assert fermionic._chemist_tensor is integrals._chemist_tensor
    assert native.NativeSolveRequest is context.NativeSolveRequest
    assert native.summarize_native is result.summarize_native
    assert krylov.ExtendedSQDOptions is extended_sqd.ExtendedSQDOptions
    assert krylov.build_skqd is skqd.build_skqd
    assert subspace_algorithms.SQDOptions is sqd.SQDOptions
    assert subspace_algorithms.build_sqdrift is sqdrift.build_sqdrift


def test_discovered_extension_and_old_pickles_can_import_legacy_modules(tmp_path):
    """Existing extensions can import renamed modules during the first discovery pass."""
    package = Path(__file__).resolve().parents[1] / "src/chemrefine"
    clone = tmp_path / "chemrefine"
    shutil.copytree(package, clone, ignore=shutil.ignore_patterns("__pycache__"))
    extension = clone / "engines/qiskit/components/a_custom_ansatz.py"
    extension.write_text(
        "from chemrefine.engines.qiskit.components.ansatze_extended import RealAmplitudesOptions\n"
        "RealAmplitudesOptions.register('legacy_extension')\n"
    )
    script = r"""
import pickle
import sys
from importlib import reload
from importlib.util import find_spec

assert 'chemrefine' not in sys.modules
assert find_spec('chemrefine.engines.qiskit.components.krylov') is not None
from chemrefine.engines.qiskit import components
assert 'estimators' in dir(components)
assert 'chemrefine.engines.qiskit.components.estimators' not in sys.modules

import chemrefine.engines.qiskit.data as data
import chemrefine.engines.qiskit.components.krylov as krylov
from chemrefine.engines import qiskit
from chemrefine.engines.qiskit.components import subspace_algorithms
from chemrefine.engines.qiskit.components.krylov import *
from chemrefine.engines.qiskit.registry import ANSATZE
from chemrefine.engines.qiskit.solvers import extended_sqd, skqd

assert 'legacy_extension' in ANSATZE.names()
assert qiskit.data is data is qiskit.integrals
assert qiskit.components.krylov is krylov
assert SKQDOptions is skqd.SKQDOptions
assert ExtendedSQDOptions is extended_sqd.ExtendedSQDOptions

# Protocol 0 GLOBAL refers to the class by its original module and name.
old_data = b'cchemrefine.engines.qiskit.data\nElectronicStructureData\n.'
old_krylov = b'cchemrefine.engines.qiskit.components.krylov\nSKQDOptions\n.'
assert pickle.loads(old_data) is data.ElectronicStructureData
assert pickle.loads(old_krylov) is SKQDOptions

krylov.SKQDOptions = object()
sentinel = subspace_algorithms.SQDOptions = object()
assert reload(krylov) is krylov
assert krylov.SKQDOptions is skqd.SKQDOptions
assert subspace_algorithms.SQDOptions is sentinel

root_path = list(qiskit.__path__)
component_path = list(components.__path__)
exports = list(components.__all__)
reload(qiskit)
reload(components)
assert qiskit.__path__ == root_path and components.__path__ == component_path
assert components.__all__ == exports and 'estimators' in exports
assert components.krylov is krylov and qiskit.data is data
"""
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True)


def test_legacy_lookup_stays_on_the_package_path():
    """Repeated setup preserves the search path and only the historical names resolve."""
    from chemrefine.engines import qiskit

    original_path = list(qiskit.__path__)
    qiskit.install_legacy_imports(qiskit.__name__, qiskit.__path__)
    assert qiskit.__path__ == original_path
    assert importlib.util.find_spec(f"{qiskit.__name__}.missing_feature") is None
    assert set(components.__all__).issubset(dir(components))


def test_legacy_solver_names_remain_available_on_the_component_package(monkeypatch):
    """Existing attribute lookups and star imports survive the separate solver discovery pass."""
    assert "algorithms" in components.__all__
    # The module may have been imported directly by another test or extension.
    monkeypatch.delitem(vars(components), "algorithms", raising=False)
    assert (
        components.algorithms.build_exact
        is importlib.import_module("chemrefine.engines.qiskit.solvers.ground_state").build_exact
    )
    with pytest.raises(AttributeError, match="unknown_component"):
        _ = components.unknown_component


def test_schema_discovery_never_imports_compute_providers():
    """Even an SDK-free wheel can publish complete component schemas."""
    script = """
import importlib.abc
import sys
class NoCompute(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'qiskit', 'qiskit_nature', 'qiskit_algorithms',
                                      'qiskit_aer', 'ffsim', 'qiskit_fermions', 'pyscf'}:
            raise AssertionError('optional import: ' + fullname)
sys.meta_path.insert(0, NoCompute())
from chemrefine.introspect import schema_document
assert schema_document()['engines']['qiskit']['component_catalog']['algorithm']['components']
from chemrefine.engines.qiskit.components import *
original_names = {
    'adaptive', 'algorithms', 'ansatze', 'ansatze_extended', 'estimators',
    'fermionic_algorithms', 'initial_points', 'initial_states', 'initial_states_extended',
    'krylov', 'mappers', 'optimizers', 'optimizers_extended', 'qnspsa', 'runtime',
    'samplers', 'spectra', 'subspace_algorithms',
}
assert original_names <= globals().keys()
from chemrefine.engines.qiskit.solvers.ground_state import build_exact
assert algorithms.build_exact is build_exact
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_profiles_resolve_transitive_combination_without_selection_of_the_profile():
    """Two required providers resolve through a separately registered compatible superset."""
    profiles = BackendProfileRegistry()
    base = BackendRequirement("qiskit", "qiskit_nature")
    aer = BackendRequirement("aer", "qiskit_aer")
    remote = BackendRequirement("remote", "remote")
    shared = BackendRequirement("shared", "shared")
    profiles.register(base)
    profiles.register(aer, includes=frozenset({"qiskit"}))
    profiles.register(remote, includes=frozenset({"qiskit"}))
    profiles.register(shared, includes=frozenset({"aer", "remote"}))
    assert profiles.provided_extras("leaf") == {"leaf"}
    assert profiles.provided_extras("shared") == {"shared", "aer", "remote", "qiskit"}
    assert profiles.resolve([]) == base
    assert profiles.resolve([aer]) == aer
    assert profiles.resolve([remote, aer]) == shared
    assert profiles.resolve([aer, remote]) == shared
    with pytest.raises(ValueError, match="already registered"):
        profiles.register(shared)


def test_profiles_reject_undeclared_combinations_and_cycles():
    """A fallback custom provider cannot silently absorb unrelated dependencies."""
    profiles = BackendProfileRegistry()
    left = BackendRequirement("left", "left")
    right = BackendRequirement("right", "right")
    assert profiles.resolve([left]) == left
    with pytest.raises(ConfigError, match="incompatible managed environments"):
        profiles.resolve([left, right])
    profiles.register(left, includes=frozenset({"right"}))
    profiles.register(right, includes=frozenset({"left"}))
    with pytest.raises(ConfigError, match="cyclic"):
        profiles.resolve([left])


def test_combined_profiles_are_discoverable(monkeypatch):
    """The provisioner's engine extra roster includes registered shared profiles."""
    from chemrefine.engines._provision import known_backend_extras

    monkeypatch.setattr(BACKEND_PROFILES, "_profiles", dict(BACKEND_PROFILES._profiles))
    BACKEND_PROFILES.register(
        BackendRequirement("qiskit-shared-test", "shared"),
        includes=frozenset({"qiskit-fermionic"}),
    )
    assert "qiskit-shared-test" in QiskitBackend().backend_extras()
    assert "qiskit-shared-test" in known_backend_extras()


def test_provider_dependencies_follow_optimizer_sampler_and_reference(monkeypatch):
    """Indirect resource requirements are charged to the same selected worker."""
    sampler_requirement = BackendRequirement("qiskit-test-sampler", "sampler_test")
    monkeypatch.setitem(
        OPTIMIZERS._specs,
        "indirect_test",
        ComponentSpec(NoComponentOptions, lambda: None, requires=frozenset({"sampler"})),
    )
    monkeypatch.setitem(
        SAMPLERS._specs,
        "indirect_test",
        ComponentSpec(
            NoComponentOptions,
            lambda: None,
            requires=frozenset({"optimizer"}),
            backend_requirement=sampler_requirement,
        ),
    )
    options = QiskitOptions(algorithm="vqe", optimizer="indirect_test", sampler="indirect_test")
    assert consumed_component_categories(options) == {
        "algorithm",
        "mapper",
        "estimator",
        "optimizer",
        "sampler",
        "initial_point",
        "initial_state",
        "ansatz",
    }
    assert QiskitBackend().backend_requirement(options.as_job_spec()) == sampler_requirement
    reference_requirement = BackendRequirement("qiskit-test-reference", "reference_test")
    monkeypatch.setitem(
        INITIAL_STATES._specs,
        "custom_test",
        ComponentSpec(NoComponentOptions, lambda: None, backend_requirement=reference_requirement),
    )
    assert (
        QiskitBackend().backend_requirement({"algorithm": "vqe", "initial_state": "custom_test"})
        == reference_requirement
    )


def test_unused_components_and_supplied_counts_add_no_resources():
    """Exact and supplied-count execution do not provision unused sampler components."""
    assert consumed_component_categories(QiskitOptions()) == {"algorithm", "mapper"}
    assert consumed_component_categories(QiskitOptions(algorithm="sqd")) == {
        "algorithm",
        "mapper",
        "sampler",
        "ansatz",
        "initial_state",
        "initial_point",
    }
    supplied = QiskitOptions(algorithm={"name": "sqd", "options": {"counts": {"11": 4}}})
    assert consumed_component_categories(supplied) == {"algorithm"}


def test_indirect_component_capabilities_fail_during_preflight(monkeypatch):
    """An optimizer's requirements cannot bypass the graph's capability checks."""
    monkeypatch.setitem(
        OPTIMIZERS._specs,
        "requires_pool",
        ComponentSpec(NoComponentOptions, lambda: None, requires=frozenset({"operator_pool"})),
    )
    with pytest.raises(ConfigError, match="optimizer 'requires_pool' requires ansatz"):
        QiskitBackend().backend_requirement(
            {"algorithm": "vqe", "ansatz": "efficient_su2", "optimizer": "requires_pool"}
        )
