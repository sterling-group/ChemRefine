"""Seeded, number-conserving SqDRIFT circuits using Qiskit Fermions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from pydantic import Field, field_validator, model_validator

from chemrefine.engines.api import BackendRequirement
from chemrefine.engines.qiskit.registry import ALGORITHMS
from chemrefine.engines.qiskit.solvers.sqd import (
    SubspaceOptions,
    check_sampling_memory,
    prepare_sqd_integrals,
    solve_explicit_samples,
    solve_sampled_subspace,
    validate_subspace_options,
)
from chemrefine.errors import ConfigError

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.context import NativeOutcome, NativeSolveRequest
    from chemrefine.engines.qiskit.integrals import FermionicIntegrals


class SqDRIFTOptions(SubspaceOptions):
    """Experimental grouped-qDRIFT sampler followed by the ordinary SQD solver."""

    times: tuple[float, ...] = (0.1, 0.2, 0.3)
    num_groups: int = Field(10, ge=1)
    randomizations: int = Field(10, ge=1)
    max_circuits: int = Field(256, ge=1)

    @field_validator("times")
    @classmethod
    def _nonempty_times(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        """Require at least one finite nonnegative propagation time."""
        if not value or any(time < 0 or not np.isfinite(time) for time in value):
            raise ValueError("times must contain finite nonnegative evolution times")
        return value

    @model_validator(mode="after")
    def _sampling_budget(self) -> Self:
        """Reject excessive circuit and shot requests before any execution."""
        circuits = len(self.times) * self.randomizations
        if circuits > self.max_circuits:
            raise ValueError("SqDRIFT circuit count exceeds max_circuits")
        if circuits * self.shots > self.max_total_shots:
            raise ValueError("SqDRIFT total shots exceed max_total_shots")
        return self


def sqdrift_circuits(
    data: FermionicIntegrals,
    *,
    times: Sequence[float],
    num_groups: int,
    randomizations: int,
    seed: int | None,
) -> Iterator[tuple[Any, dict[str, Any]]]:
    """Yield independent grouped-qDRIFT realizations in canonical JW mode order.

    Diagonal terms are retained: phases accumulated between excitations can affect
    subsequent occupation probabilities. No state-dependent rejection sampling or
    mode relabeling is applied. Each circuit starts from the prepared problem's
    declared alpha/beta occupations.
    """
    from qiskit_fermions.circuit import FermionicCircuit
    from qiskit_fermions.circuit.library import Evolution, InitializeModes
    from qiskit_fermions.operators.terms.grouping import group_terms_by_electronic_structure
    from qiskit_fermions.operators.terms.ordering import canonical_order
    from qiskit_fermions.transpiler import FermionicPassManager
    from qiskit_fermions.transpiler.passes import QDriftTrotterization
    from qiskit_fermions.transpiler.presets import generate_preset_jw_pass_manager

    from chemrefine.engines.qiskit.integrals import to_fermion_operator

    modes = 2 * data.norb
    operator: Any = canonical_order(to_fermion_operator(data).normal_ordered().simplify(atol=0))
    group_terms_by_electronic_structure(operator, modes, two_body_physicist_order=False)
    coefficients = np.asarray(operator.get_coeffs())
    if not np.all(np.isfinite(coefficients)):
        raise ConfigError("SqDRIFT Hamiltonian contains non-finite coefficients")
    nonzero = bool(np.any(np.abs(coefficients) > 0))
    occupation = np.zeros(modes, dtype=bool)
    occupation[list(data.occupations[0])] = True
    occupation[[data.norb + i for i in data.occupations[1]]] = True
    rng = np.random.default_rng(seed)
    for time_index, time in enumerate(times):
        for realization in range(randomizations):
            circuit_seed = int(rng.integers(0, 2**31 - 1))
            circuit = FermionicCircuit(modes)
            circuit.append(InitializeModes(occupation.tolist()), circuit.modes)
            if nonzero and time != 0:
                circuit.append(Evolution(modes, operator, time=float(time)), circuit.modes)
            manager = generate_preset_jw_pass_manager(
                optimization_level=1, seed_transpiler=circuit_seed
            )
            manager.optimization = FermionicPassManager(
                [QDriftTrotterization(num_groups, rng=circuit_seed)]
            )
            yield (
                manager.run(circuit),
                {
                    "time_index": time_index,
                    "time": float(time),
                    "randomization": realization,
                    "seed": circuit_seed,
                    "num_groups": num_groups if nonzero and time != 0 else 0,
                },
            )


@ALGORITHMS.register(
    "sqdrift",
    SqDRIFTOptions,
    check_selection=validate_subspace_options,
    execution="native",
    requires=frozenset({"sampler"}),
    backend_requirement=BackendRequirement(
        extra="qiskit-fermionic", import_name="qiskit_addon_sqd"
    ),
)
def build_sqdrift(*, options: SqDRIFTOptions, request: NativeSolveRequest) -> NativeOutcome:
    """Execute seeded Qiskit Fermions qDRIFT circuits and diagonalize their samples."""
    from chemrefine.engines.qiskit.components.sampling import SamplingSession

    validate_subspace_options(request.options)
    if request.initial_point is not None:
        raise ConfigError("SqDRIFT does not accept variational initial parameters")
    data = prepare_sqd_integrals(request)
    check_sampling_memory(
        request,
        data,
        options,
        total_shots=options.shots * len(options.times) * options.randomizations,
    )
    counts: Counter[str] = Counter()
    records = []
    circuits = sqdrift_circuits(
        data,
        times=options.times,
        num_groups=options.num_groups,
        randomizations=options.randomizations,
        seed=options.seed,
    )
    with SamplingSession(
        request.options.sampler, device=request.options.device, cores=request.options.cores
    ) as session:
        for circuit, info in circuits:
            batch = session.sample(circuit, shots=options.shots)
            counts.update(batch.counts)
            records.append({**info, "shots": batch.shots, "sampling": batch.metadata})
    if options.projection == "explicit":
        return solve_explicit_samples(
            request,
            dict(counts),
            options,
            {
                "source": "sqdrift",
                "experimental": True,
                "diagonal_terms_retained": True,
                "mode_order": "alpha_then_beta",
                "circuits": records,
            },
        )
    return solve_sampled_subspace(
        request,
        data,
        dict(counts),
        options,
        {
            "source": "sqdrift",
            "experimental": True,
            "diagonal_terms_retained": True,
            "mode_order": "alpha_then_beta",
            "circuits": records,
        },
    )
