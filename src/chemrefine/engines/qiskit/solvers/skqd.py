"""Sample-based Krylov quantum diagonalization on a bounded determinant space."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any, Literal, Self

from pydantic import Field, model_validator

from chemrefine.engines.api import BackendRequirement
from chemrefine.engines.qiskit.registry import ALGORITHMS, INITIAL_STATES
from chemrefine.engines.qiskit.solvers.sqd import (
    SpinSector,
    SubspaceOptions,
    check_sampling_memory,
    solve_explicit_samples,
    validate_subspace_options,
)
from chemrefine.errors import ConfigError

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.context import NativeOutcome, NativeSolveRequest


class SKQDOptions(SubspaceOptions):
    """Sample powers of one fixed product-formula step, including the zero-time state."""

    projection: Literal["explicit"] = "explicit"
    time_step: float = Field(0.1, gt=0)
    num_steps: int = Field(4, ge=1)
    product_formula: Literal["lie", "suzuki"] = "suzuki"
    suzuki_order: Literal[2, 4, 6] = 2
    repetitions: int = Field(1, ge=1)
    max_circuits: int = Field(256, ge=2)

    @model_validator(mode="after")
    def _circuit_budget(self) -> Self:
        """Account for every evolution power and refuse an ignored formula order."""
        if self.num_steps + 1 > self.max_circuits:
            raise ValueError("SKQD circuit count exceeds max_circuits")
        if (self.num_steps + 1) * self.shots > self.max_total_shots:
            raise ValueError("SKQD shots exceed max_total_shots")
        if self.product_formula == "lie" and self.suzuki_order != 2:
            raise ValueError("suzuki_order is not consumed by the Lie formula")
        return self


def krylov_circuits(request: NativeSolveRequest, options: SKQDOptions) -> tuple[Any, ...]:
    """Synthesize one approximate unitary once, then repeat exactly that circuit."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.synthesis import LieTrotter, SuzukiTrotter

    from chemrefine.engines.qiskit.components.mappers import map_problem

    context = map_problem(
        request.prepared, request.options.mapper, initial_state=request.options.initial_state
    )
    reference = INITIAL_STATES.build(request.options.initial_state, context=context)
    synthesis = (
        LieTrotter(reps=options.repetitions)
        if options.product_formula == "lie"
        else SuzukiTrotter(order=options.suzuki_order, reps=options.repetitions)
    )
    step = QuantumCircuit(context.num_qubits)
    step.append(
        PauliEvolutionGate(context.qubit_hamiltonian, time=options.time_step, synthesis=synthesis),
        range(context.num_qubits),
    )
    # Explicit synthesis prevents a simulator from substituting an exact matrix
    # exponential for the fixed approximate evolution gate.
    step = step.decompose()
    circuit_bytes = options.num_steps * (options.num_steps + 1) // 2 * step.size() * 256
    if circuit_bytes > options.max_memory_mb * 1024**2:
        raise ConfigError("SKQD circuit storage estimate exceeds max_memory_mb")
    circuits = []
    current = reference.copy()
    for power in range(options.num_steps + 1):
        circuits.append(current.copy())
        if power < options.num_steps:
            current.compose(step, inplace=True)
    return tuple(circuits)


@ALGORITHMS.register(
    "skqd",
    SKQDOptions,
    check_selection=validate_subspace_options,
    status="experimental",
    supported_domains=(
        "number-conserving molecular Hamiltonians",
        "fixed alpha/beta sector",
        "complex integrals",
    ),
    execution="native",
    requires=frozenset({"sampler", "initial_state", "mapper"}),
    backend_requirement=BackendRequirement(
        extra="qiskit-fermionic", import_name="qiskit_addon_sqd"
    ),
)
def build_skqd(*, options: SKQDOptions, request: NativeSolveRequest) -> NativeOutcome:
    """Acquire Krylov samples and diagonalize the original active Hamiltonian."""
    from chemrefine.engines.qiskit.components.sampling import SamplingSession

    validate_subspace_options(request.options)
    if request.initial_point is not None:
        raise ConfigError("SKQD does not accept variational initial parameters")
    data = SpinSector(request.prepared.num_spatial_orbitals, request.prepared.num_particles)
    check_sampling_memory(
        request, data, options, total_shots=(options.num_steps + 1) * options.shots
    )
    counts: Counter[str] = Counter()
    records = []
    circuits = krylov_circuits(request, options)
    with SamplingSession(
        request.options.sampler, device=request.options.device, cores=request.options.cores
    ) as session:
        for power, circuit in enumerate(circuits):
            batch = session.sample(circuit, shots=options.shots)
            counts.update(batch.counts)
            records.append(
                {
                    "power": power,
                    "time": power * options.time_step,
                    "shots": batch.shots,
                    "sampling": batch.metadata,
                }
            )
    return solve_explicit_samples(
        request,
        dict(counts),
        options,
        {
            "source": "skqd",
            "experimental": True,
            "fixed_step_operator": True,
            "time_step": options.time_step,
            "product_formula": options.product_formula,
            "suzuki_order": options.suzuki_order if options.product_formula == "suzuki" else None,
            "repetitions": options.repetitions,
            "includes_time_zero": True,
            "circuits": records,
        },
    )
