"""Problem context, operator pools, and values exchanged by solver and component builders."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from chemrefine.engines.qiskit.options import QiskitOptions
from chemrefine.errors import ConfigError

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.artifacts.circuit_io import BoundCircuit
    from chemrefine.engines.qiskit.problem import PreparedProblem
    from chemrefine.engines.qiskit.solvers.determinants import DeterminantState


@dataclass(frozen=True)
class ElectronicStructureContext:
    """Problem facts available after driver, transformer, and mapper construction."""

    problem: Any
    mapper: Any
    qubit_hamiltonian: Any
    num_spatial_orbitals: int
    num_particles: tuple[int, int]
    num_qubits: int
    multiplicity: int
    fermionic_hamiltonian: Any | None = None
    num_qubits_before_reduction: int | None = None
    num_pauli_terms: int | None = None
    mapping_metadata: dict[str, Any] = field(default_factory=dict)
    active_space_metadata: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AnsatzArtifacts:
    """The fixed-circuit and adaptive-pool forms an ansatz may provide."""

    circuit: Any | None = None
    operator_pool: Sequence[Any] | None = None
    pool_metadata: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class SolverComponents:
    """Optional component products consumed by an algorithm builder."""

    estimator: Any | None = None
    optimizer: Any | None = None
    initial_state: Any | None = None
    ansatz: AnsatzArtifacts = field(default_factory=AnsatzArtifacts)
    initial_point: NDArray[np.float64] | None = None
    callback: Callable[[int, NDArray[np.float64], float, dict[str, Any]], None] | None = None
    transpiler: Any | None = None
    transpiler_options: dict[str, Any] | None = None
    sampler: Any | None = None
    sampler_transpiler: Any | None = None
    sampler_transpiler_options: dict[str, Any] | None = None


@dataclass(frozen=True)
class AlgorithmArtifacts:
    """A minimum eigensolver produced by an algorithm factory."""

    solver: Any
    diagnostics: Any | None = None


@dataclass
class EstimatorResource:
    """A V2 estimator and an optional cleanup callback for provider sessions."""

    estimator: Any
    close: Callable[[], None] = field(default=lambda: None)
    transpiler: Any | None = None
    transpiler_options: dict[str, Any] | None = None

    def __enter__(self) -> Any:
        """Return the estimator to the solver assembly context."""
        return self.estimator

    def __exit__(self, *_exc: object) -> None:
        """Release a provider session when the builder supplied one."""
        self.close()


@dataclass
class SamplerResource:
    """A V2 sampler with optional target compilation and reliable cleanup."""

    sampler: Any
    close: Callable[[], None] = field(default=lambda: None)
    transpiler: Any | None = None
    transpiler_options: dict[str, Any] | None = None
    set_sampling_seed: Callable[[int], None] | None = None

    def __enter__(self) -> Any:
        """Return the sampler while its provider resource is open."""
        return self.sampler

    def __exit__(self, *_exc: object) -> None:
        """Close the provider even when compilation or sampling fails."""
        self.close()


Excitation = tuple[tuple[int, ...], tuple[int, ...]]


@dataclass(frozen=True)
class OperatorPool:
    """Mapped Hermitian generators, with parallel JSON-compatible descriptions.

    Operators use the prepared problem's qubit ordering and mapper. Their origin
    is deliberately unrestricted: callers may supply any externally selected
    pool without changing the ADAPT implementation. Validation checks dimensions
    and Hermiticity; preserving a particle or spin sector remains the caller's
    responsibility for arbitrary qubit operators.
    """

    operators: tuple[Any, ...]
    metadata: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        """Normalize sequences and assign stable indices without importing Qiskit."""
        object.__setattr__(self, "operators", tuple(self.operators))
        if self.metadata and len(self.metadata) != len(self.operators):
            raise ConfigError("qiskit operator-pool metadata must match the number of operators")
        descriptions = []
        for index in range(len(self.operators)):
            description = dict(self.metadata[index]) if self.metadata else {}
            description["pool_index"] = index
            description.setdefault("label", f"operator_{index}")
            descriptions.append(description)
        try:
            json.dumps(descriptions, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ConfigError("qiskit operator-pool metadata must be finite JSON data") from exc
        object.__setattr__(self, "metadata", tuple(descriptions))

    def validate(self, num_qubits: int) -> None:
        """Check that every generator can evolve this prepared qubit problem."""
        from qiskit.quantum_info import SparsePauliOp

        if not self.operators:
            raise ConfigError("qiskit ADAPT-VQE requires a non-empty operator pool")
        for index, operator in enumerate(self.operators):
            prefix = f"qiskit operator pool entry {index}"
            if not isinstance(operator, SparsePauliOp):
                raise ConfigError(f"{prefix} must be a mapped SparsePauliOp")
            if operator.num_qubits != num_qubits:
                raise ConfigError(f"{prefix} must act on {num_qubits} qubits")
            coefficients = np.asarray(operator.simplify().coeffs, dtype=complex)
            if not np.all(np.isfinite(coefficients)):
                raise ConfigError(f"{prefix} must have finite coefficients")
            if not np.allclose(coefficients.imag, 0, rtol=0, atol=1e-12):
                raise ConfigError(f"{prefix} must be Hermitian (real Pauli coefficients)")
            if not np.any(np.abs(coefficients) > 0):
                raise ConfigError(f"{prefix} must not be the zero operator")


def ucc_pool_metadata(
    circuit: Any, *, include_imaginary: bool = False
) -> tuple[dict[str, Any], ...]:
    """Describe Nature's already mapped UCC operators in their actual pool order.

    Reading ``operators`` first lets Nature align excitation metadata with any
    mapper filtering. Calling ``excitation_ops`` again would mutate cached
    imaginary-excitation metadata in the supported Nature version.
    """
    operators = tuple(circuit.operators)
    excitations = getattr(circuit, "excitation_list", None)
    descriptions: list[dict[str, Any]] = []
    for index in range(len(operators)):
        description: dict[str, Any] = {"pool_index": index, "label": f"excitation_{index}"}
        if excitations is not None:
            occupied, unoccupied = excitations[index]
            description["excitation"] = {
                "occupied": list(occupied),
                "unoccupied": list(unoccupied),
            }
            description["generator"] = (
                "symmetric" if include_imaginary and index % 2 else "antisymmetric"
            )
        descriptions.append(description)
    return tuple(descriptions)


@dataclass(frozen=True)
class NativeSolveRequest:
    """Prepared chemistry and caller controls, without mandatory Pauli mapping."""

    prepared: PreparedProblem
    options: QiskitOptions
    initial_point: Sequence[float] | None = None
    callback: Callable[[dict[str, Any]], None] | None = None
    reference_energy_hartree: float | None = None
    operator_pool: OperatorPool | None = None


@dataclass(frozen=True)
class NativeOutcome:
    """An active-Hamiltonian energy with algorithm-specific diagnostics.

    The energy excludes every scalar constant in ``PreparedProblem.energy_offsets``.
    The workflow restores those constants exactly once. ``converged`` describes the
    numerical stopping criterion, never a guarantee of chemical accuracy.
    """

    active_energy_hartree: float
    diagnostics: dict[str, Any] = field(default_factory=dict)
    converged: bool | None = None
    termination_reason: str | None = None
    num_qubits: int | None = None
    ansatz: str | None = None
    optimizer: str | None = None
    parameter_count: int | None = None
    optimizer_evaluations: int | None = None
    evaluations: list[dict[str, Any]] = field(default_factory=list)
    states: tuple[DeterminantState, ...] = ()
    active_energies_hartree: tuple[float, ...] = ()
    target_root: int = 0
    circuits: tuple[BoundCircuit, ...] = ()
