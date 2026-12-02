"""Compatibility imports for the sampled molecular solvers."""

from chemrefine.engines.qiskit.registry import ALGORITHMS, INITIAL_STATES
from chemrefine.engines.qiskit.solvers.determinants import (
    apply_operators,
)
from chemrefine.engines.qiskit.solvers.extended_sqd import (
    ExtendedSQDOptions,
    build_extended_sqd,
)
from chemrefine.engines.qiskit.solvers.extended_sqd import (
    reference_excitations as _reference_excitations,
)
from chemrefine.engines.qiskit.solvers.skqd import (
    SKQDOptions,
    build_skqd,
    krylov_circuits,
)
from chemrefine.engines.qiskit.solvers.sqd import (
    SpinSector,
    SQDOptions,
    SubspaceOptions,
    build_sqd,
    check_sampling_memory,
    solve_explicit_samples,
    validate_subspace_options,
)

__all__ = [
    "ALGORITHMS",
    "INITIAL_STATES",
    "ExtendedSQDOptions",
    "SKQDOptions",
    "SQDOptions",
    "SpinSector",
    "SubspaceOptions",
    "_reference_excitations",
    "apply_operators",
    "build_extended_sqd",
    "build_skqd",
    "build_sqd",
    "check_sampling_memory",
    "krylov_circuits",
    "solve_explicit_samples",
    "validate_subspace_options",
]
