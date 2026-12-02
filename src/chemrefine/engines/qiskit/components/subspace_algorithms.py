"""Compatibility imports for the sampled molecular solvers."""

from chemrefine.engines.qiskit.registry import (
    ALGORITHMS,
    ANSATZE,
    INITIAL_POINTS,
    INITIAL_STATES,
    SAMPLERS,
)
from chemrefine.engines.qiskit.solvers.orbitals import (
    OrbitalOptimizationOptions,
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
from chemrefine.engines.qiskit.solvers.sqd import (
    prepare_sqd_integrals as _chemistry,
)
from chemrefine.engines.qiskit.solvers.sqd import (
    retained_determinant_state as _retained_state,
)
from chemrefine.engines.qiskit.solvers.sqd import (
    solve_sampled_subspace as _solve_samples,
)
from chemrefine.engines.qiskit.solvers.sqd import (
    spin_diagnostics as _spin_diagnostics,
)
from chemrefine.engines.qiskit.solvers.sqd import (
    validate_sample_counts as _checked_counts,
)
from chemrefine.engines.qiskit.solvers.sqdrift import (
    SqDRIFTOptions,
    build_sqdrift,
)

__all__ = [
    "ALGORITHMS",
    "ANSATZE",
    "INITIAL_POINTS",
    "INITIAL_STATES",
    "SAMPLERS",
    "OrbitalOptimizationOptions",
    "SQDOptions",
    "SpinSector",
    "SqDRIFTOptions",
    "SubspaceOptions",
    "_checked_counts",
    "_chemistry",
    "_retained_state",
    "_solve_samples",
    "_spin_diagnostics",
    "build_sqd",
    "build_sqdrift",
    "check_sampling_memory",
    "solve_explicit_samples",
    "validate_subspace_options",
]
