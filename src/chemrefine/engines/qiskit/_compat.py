"""Keep historical Qiskit imports and serialized Python objects working after module moves."""

import sys
from functools import partial
from importlib import import_module
from importlib.abc import Loader, PathEntryFinder
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType

# Each implementation owns the module state for all of its former import paths.
_MODULE_ALIASES = {
    "artifacts.bundles": ("bundles",),
    "artifacts.circuit_io": ("circuit_io", "circuit_storage"),
    "artifacts.qpy_validation": ("qpy_validation",),
    "artifacts.state_io": ("state_io",),
    "backend": ("profiles",),
    "components.encodings": ("encodings",),
    "components.initialization": ("components.initial_points", "components.initial_states"),
    "components.journal": ("journal",),
    "components.mappers": ("mapping",),
    "components.optimizers": ("components.qnspsa",),
    "components.primitives": (
        "aer_diagnostics",
        "execution",
        "components.estimators",
        "components.samplers",
    ),
    "components.runtime": ("runtime",),
    "components.runtime_options": ("runtime_options",),
    "components.sampling": ("sampling",),
    "components.tapering": ("tapering",),
    "context": ("operators",),
    "experiments.cutting": ("cutting", "experiment_cutting"),
    "experiments.double_factorized": ("double_factorized", "experiment_double_factorized"),
    "experiments.dynamics": ("dynamics", "experiment_dynamics"),
    "experiments.factorized_resources": ("factorized_resources",),
    "experiments.flow": ("flow",),
    "experiments.lattice": ("lattice",),
    "experiments.measurement": ("measurement", "experiment_measurement"),
    "experiments.measurement_validation": ("measurement_validation",),
    "experiments.rdm_reconstruction": ("rdm_reconstruction", "experiment_rdm"),
    "experiments.resources": ("resources",),
    "experiments.shadows": ("shadows", "experiment_shadows"),
    "experiments.spacetime": ("spacetime", "experiment_spacetime"),
    "integrals": ("data", "integral_io"),
    "problem": ("active_space", "integral_source"),
    "result": ("metrics", "reporting"),
    "solvers.adaptive": ("adaptive", "components.adaptive"),
    "solvers.ceo": ("ceo",),
    "solvers.determinants": ("determinants",),
    "solvers.ffsim_vqe": ("components.fermionic_algorithms",),
    "solvers.ground_state": ("adapt", "components.algorithms"),
    "solvers.orbitals": ("orbitals",),
    "solvers.spectra": ("components.spectra",),
    "solvers.spectral_math": ("spectra",),
    "solvers.sqdrift": ("sqdrift",),
}


# Only these old modules exposed a selection of names from their implementations.
_SQD_EXPORTS = (
    "SpinSector SQDOptions SubspaceOptions build_sqd check_sampling_memory "
    "solve_explicit_samples validate_subspace_options"
)
_NAMESPACES = {
    "fermionic": {
        "problem": "PreparedProblem",
        "integrals": "FermionicIntegrals fermionic_integrals "
        "to_fermion_operator to_ffsim_hamiltonian",
    },
    "native": {
        "context": "NativeOutcome NativeSolveRequest",
        "options": "QiskitOptions",
        "problem": "PreparedProblem",
        "provenance": "molecular_provenance",
        "registry": "REGISTRIES",
        "result": "QiskitRunResult real_energy summarize_native",
    },
    "experiment_resources": {
        "experiment_outputs": "EXPERIMENTS ExperimentResult",
        "experiments.factorized_resources": "FactorizedResourceExperimentOptions "
        "FactorizedResourceOptions estimate_factorized_resources factorized_resource_experiment "
        "load_thc_factors",
        "experiments.resources": "PauliResourceOptions SurfaceCodeOptions estimate_pauli_resources "
        "estimate_surface_code pauli_resource_experiment surface_code_resource_experiment",
    },
    "components.krylov": {
        "solvers.sqd": _SQD_EXPORTS,
        "registry": "ALGORITHMS INITIAL_STATES",
        "solvers.determinants": "apply_operators",
        "solvers.extended_sqd": "ExtendedSQDOptions build_extended_sqd _reference_excitations",
        "solvers.skqd": "SKQDOptions build_skqd krylov_circuits",
    },
    "components.subspace_algorithms": {
        "solvers.sqd": _SQD_EXPORTS + " _checked_counts _chemistry _retained_state "
        "_solve_samples _spin_diagnostics",
        "registry": "ALGORITHMS ANSATZE INITIAL_POINTS INITIAL_STATES SAMPLERS",
        "solvers.orbitals": "OrbitalOptimizationOptions",
        "solvers.sqdrift": "SqDRIFTOptions build_sqdrift",
    },
    "components.ansatze_extended": {
        "components.ansatze": "Entanglement ExcitationPreservingOptions RealAmplitudesOptions "
        "UCCRanksOptions build_excitation_preserving build_real_amplitudes build_ucc_ranks",
    },
    "components.initial_states_extended": {
        "components.initialization": "REFERENCE_OCCUPATIONS_KEY DeterminantOptions "
        "build_determinant",
    },
    "components.optimizers_extended": {
        "components.optimizers": "DeterministicOptimizerOptions GradientOptimizerOptions "
        "LBFGSBOptions NelderMeadOptions PowellOptions build_bfgs build_cg build_l_bfgs_b "
        "build_nelder_mead build_powell",
    },
}
_RENAMED_EXPORTS = {
    "_reference_excitations": "reference_excitations",
    "_checked_counts": "validate_sample_counts",
    "_chemistry": "prepare_sqd_integrals",
    "_retained_state": "retained_determinant_state",
    "_solve_samples": "solve_sampled_subspace",
    "_spin_diagnostics": "spin_diagnostics",
}
_TARGETS: dict[str, str | dict[str, str]] = {
    f"{__package__}.{old}": current
    for current, former_names in _MODULE_ALIASES.items()
    for old in former_names
}
_TARGETS.update({f"{__package__}.{name}": sources for name, sources in _NAMESPACES.items()})


class _LegacyImporter(PathEntryFinder, Loader):
    """Resolve only historical names on the two Qiskit package search paths."""

    def find_spec(self, fullname: str, target: ModuleType | None = None) -> ModuleSpec | None:
        """Describe a legacy module without importing its implementation."""
        if fullname in _TARGETS:
            spec = ModuleSpec(fullname, self, origin=__file__)
            spec.has_location = True
            return spec
        return None

    def exec_module(self, module: ModuleType) -> None:
        """Return the shared implementation or assemble this module's original exports."""
        target = _TARGETS[module.__name__]
        if isinstance(target, str):
            sys.modules[module.__name__] = import_module(f".{target}", __package__)
            return

        exports = {}
        for source, names in target.items():
            implementation = import_module(f".{source}", __package__)
            for name in names.split():
                exports[name] = getattr(implementation, _RENAMED_EXPORTS.get(name, name))
        vars(module).update(exports, __all__=sorted(exports))
        if module.__name__ == f"{__package__}.fermionic":
            integrals = import_module(".integrals", __package__)
            vars(module).update(integrals=integrals, __getattr__=partial(getattr, integrals))


def legacy_module(package: str, name: str) -> ModuleType:
    """Resolve a historical child accessed as an attribute before its first import."""
    fullname = f"{package}.{name}"
    if fullname in _TARGETS:
        return import_module(fullname)
    raise AttributeError(f"module {package!r} has no attribute {name!r}")


def install_legacy_imports(package: str, path: list[str]) -> list[str]:
    """Enable this package's historical imports and return the names it can export."""
    if package == __package__:
        # Earlier developer guides imported the file helpers from the engine
        # subsystem. Preserve that exact spelling without a core import of
        # this plugin or a finder on the parent package's search path.
        from chemrefine.engines.qiskit import inputs

        engines = sys.modules["chemrefine.engines"]
        legacy = sys.modules.setdefault("chemrefine.engines._input_files", inputs)
        vars(engines).setdefault("_input_files", legacy)

    # Use an absolute path so importlib.invalidate_caches() keeps the registered finder.
    entry = str(Path(__file__).resolve())
    sys.path_importer_cache[entry] = _LegacyImporter()
    if entry not in path:
        path.append(entry)
    children = []
    for name in _TARGETS:
        parent, _, child = name.rpartition(".")
        if parent == package:
            children.append(child)
    return children
