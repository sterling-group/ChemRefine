"""Commuting Pauli measurements with pilot allocation and joint-shot uncertainty."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from chemrefine.engines.qiskit.artifacts.circuit_io import read_circuit
from chemrefine.engines.qiskit.components.sampling import (
    SampleBatch,
    SamplingSession,
    check_sampler_budget,
)
from chemrefine.engines.qiskit.experiment_outputs import EXPERIMENTS as EXPERIMENTS
from chemrefine.engines.qiskit.experiment_outputs import (
    ExperimentResult,
    PauliCircuitInput,
    register_experiment,
)
from chemrefine.engines.qiskit.experiments.measurement_validation import (
    BIT_ORDER,
    TABLEAU_CONVENTION,
    validate_measurement,
)
from chemrefine.engines.qiskit.options import ComponentSelection
from chemrefine.engines.qiskit.registry import SAMPLERS
from chemrefine.errors import ConfigError


class MeasurementOptions(BaseModel):
    """Total shot budget, independent pilots and the chosen commuting partition."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    grouping: Literal["none", "qwc", "commuting"] = "qwc"
    shots: StrictInt = Field(4096, ge=1)
    pilot_shots: StrictInt = Field(64, ge=2)
    seed: StrictInt = Field(0, ge=0)
    max_terms: StrictInt = Field(4096, ge=1)
    max_memory_mb: StrictInt = Field(512, ge=1)


@dataclass(frozen=True)
class MeasurementGroup:
    """A simultaneous diagonalizing circuit and each Pauli's signed Z image."""

    circuit: Any
    labels: tuple[str, ...]
    coefficients: NDArray[np.float64]
    z_masks: tuple[int, ...]
    signs: tuple[int, ...]
    tableau: NDArray[np.uint8]


def measurement_group_count(observable: Mapping[str, float], options: MeasurementOptions) -> int:
    """Estimate the worker's group count for a validated Pauli map without importing Qiskit.

    Color the incompatibility graph in decreasing degree order, breaking ties in
    input order. Each column contributes conflicts between distinct nonidentity
    axes. QWC forbids any conflict, while full commutation allows even parity.
    The worker checks its actual SDK grouping before opening a provider.
    """
    terms = [label for label, value in observable.items() if value]
    if len(terms) > options.max_terms:
        raise ConfigError("observable exceeds measurement max_terms")
    labels = [label for label in terms if set(label) != {"I"}]
    if options.grouping == "none" or not labels:
        return len(labels)
    if 24 * len(labels) ** 2 > options.max_memory_mb * 1024**2:
        raise ConfigError("measurement storage estimate exceeds max_memory_mb")

    # Bit sets avoid a (terms x terms x qubits) temporary array during preview.
    conflicts = [0] * len(labels)
    for column in zip(*labels, strict=True):
        masks = dict.fromkeys("IXYZ", 0)
        for index, axis in enumerate(column):
            masks[axis] |= 1 << index
        active = masks["X"] | masks["Y"] | masks["Z"]
        for index, axis in enumerate(column):
            if axis == "I":
                continue
            different = active ^ masks[axis]
            if options.grouping == "qwc":
                conflicts[index] |= different
            else:
                conflicts[index] ^= different
    groups: list[int] = []
    for term in sorted(range(len(labels)), key=lambda i: -conflicts[i].bit_count()):
        for index, members in enumerate(groups):
            if not members & conflicts[term]:
                groups[index] |= 1 << term
                break
        else:
            groups.append(1 << term)
    return len(groups)


def check_measurement_budget(
    groups: int, options: MeasurementOptions, sampler: ComponentSelection
) -> None:
    """Reserve the full pilot and production budget before the first acquisition."""
    if not groups:
        return
    if options.shots < groups * (options.pilot_shots + 2):
        raise ConfigError(
            "measurement shot budget requires pilots plus two production shots per group"
        )
    check_sampler_budget(sampler, jobs=2 * groups, shots=options.shots)


def _independent(paulis: Any) -> list[str]:
    """Choose independent symplectic vectors before asking for a stabilizer frame."""
    pivots: dict[int, int] = {}
    labels = []
    for pauli in paulis:
        value = sum(int(bit) << index for index, bit in enumerate(np.r_[pauli.x, pauli.z]))
        while value:
            pivot = value.bit_length() - 1
            if pivot in pivots:
                value ^= pivots[pivot]
            else:
                pivots[pivot] = value
                labels.append(pauli.to_label())
                break
    return labels


def measurement_groups(
    observable: Any, options: MeasurementOptions
) -> tuple[float, tuple[MeasurementGroup, ...]]:
    """Separate constants and synthesize actual joint measurement rotations."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Clifford, SparsePauliOp, StabilizerState

    operator = observable.simplify(atol=0)
    if len(operator) > options.max_terms:
        raise ConfigError("observable exceeds measurement max_terms")
    if not np.isfinite(operator.coeffs).all() or np.any(np.abs(operator.coeffs.imag) > 1e-12):
        raise ConfigError("measurement observable must be finite and Hermitian")
    constants = 0.0
    terms = []
    for label, coefficient in operator.to_list():
        if set(label) <= {"I"}:
            constants += float(coefficient.real)
        else:
            terms.append((label, coefficient))
    if not terms:
        return constants, ()
    nonconstant = SparsePauliOp.from_list(terms)
    groups = (
        [SparsePauliOp.from_list([term]) for term in terms]
        if options.grouping == "none"
        else nonconstant.group_commuting(qubit_wise=options.grouping == "qwc")
    )
    result = []
    for group in groups:
        if options.grouping == "commuting":
            frame = StabilizerState.from_stabilizer_list(
                _independent(group.paulis), allow_underconstrained=True
            ).clifford
            rotation = frame.adjoint().to_circuit()
        else:
            rotation = QuantumCircuit(operator.num_qubits)
            for qubit in range(operator.num_qubits):
                axes = {label[-1 - qubit] for label in group.paulis.to_labels()} - {"I"}
                if "Y" in axes:
                    rotation.sdg(qubit)
                    rotation.h(qubit)
                elif "X" in axes:
                    rotation.h(qubit)
            frame = Clifford(rotation).adjoint()
        diagonal = group.paulis.evolve(frame, frame="h")
        if np.any(diagonal.x) or any(int(phase) not in (0, 2) for phase in diagonal.phase):
            raise ConfigError("commuting measurement synthesis did not produce signed Z operators")
        result.append(
            MeasurementGroup(
                rotation,
                tuple(group.paulis.to_labels()),
                np.asarray(group.coeffs.real, dtype=float),
                tuple(
                    sum(int(bit) << index for index, bit in enumerate(row)) for row in diagonal.z
                ),
                tuple(1 if phase == 0 else -1 for phase in diagonal.phase),
                np.asarray(Clifford(rotation).tableau, dtype=np.uint8),
            )
        )
    return constants, tuple(result)


def group_statistics(
    group: MeasurementGroup, samples: SampleBatch
) -> tuple[float, float, NDArray[np.float64]]:
    """Estimate a weighted observable using the covariance of jointly measured terms."""
    if samples.shots < 2:
        raise ConfigError("measurement covariance requires at least two shots")
    means = np.zeros(len(group.labels))
    for bits, count in samples.counts.items():
        values = np.asarray(
            [
                sign * (-1 if (int(bits, 2) & mask).bit_count() % 2 else 1)
                for mask, sign in zip(group.z_masks, group.signs, strict=True)
            ],
            dtype=float,
        )
        means += count * values
    means /= samples.shots
    covariance = np.zeros((len(means), len(means)))
    for bits, count in samples.counts.items():
        centered = (
            np.asarray(
                [
                    sign * (-1 if (int(bits, 2) & mask).bit_count() % 2 else 1)
                    for mask, sign in zip(group.z_masks, group.signs, strict=True)
                ],
                dtype=float,
            )
            - means
        )
        covariance += count * np.outer(centered, centered) / (samples.shots - 1)
    variance = float(group.coefficients @ covariance @ group.coefficients)
    return float(group.coefficients @ means), max(0.0, variance), covariance


def measure_observable(
    circuit: Any,
    observable: Any,
    *,
    options: MeasurementOptions | None = None,
    sampler: ComponentSelection | None = None,
    cores: int = 1,
    device: Literal["cpu", "cuda"] = "cpu",
) -> dict[str, Any]:
    """Measure with independent pilots, variance allocation and covariance-aware errors.

    Pilots determine production allocations and are not reused in the final mean:
    adaptive sample counts otherwise couple pilot fluctuations to their own weight.
    Reported errors are empirical standard errors, not confidence guarantees.
    """
    options = options or MeasurementOptions()
    sampler = sampler or ComponentSelection.named("statevector")
    if circuit.num_qubits != observable.num_qubits or circuit.num_clbits or circuit.num_parameters:
        raise ConfigError(
            "measurement requires a bound, unmeasured circuit matching the observable"
        )
    width = int(circuit.num_qubits)
    storage = (
        24 * len(observable) ** 2
        + options.shots * (width + 32)
        + len(observable) * 2 * width * (2 * width + 1)
    )
    if sampler.name in {"statevector", "basic_backend", "aer"}:
        method = SAMPLERS.options_for(sampler).model_dump().get("method", "statevector")
        if method in {"automatic", "statevector", "density_matrix"}:
            storage += 64 * (1 << (width * (2 if method == "density_matrix" else 1)))
    if storage > options.max_memory_mb * 1024**2:
        raise ConfigError("measurement storage estimate exceeds max_memory_mb")
    constant, groups = measurement_groups(observable, options)
    if not groups:
        return {
            "measurement_format_version": 2,
            "expectation": constant,
            "standard_error": 0.0,
            "shots": 0,
            "grouping": options.grouping,
            "pilot_policy": "independent_allocation_only",
            "groups": [],
        }
    check_measurement_budget(len(groups), options, sampler)
    remaining = options.shots - len(groups) * options.pilot_shots
    pilots, pilot_metadata = [], []
    records = []
    expectation, variance_of_mean = constant, 0.0
    with SamplingSession(sampler, cores=cores, device=device, seed=options.seed) as session:
        for group in groups:
            pilot = session.sample(circuit.compose(group.circuit), shots=options.pilot_shots)
            pilots.append(group_statistics(group, pilot)[1])
            pilot_metadata.append(pilot.metadata)
        scale = np.sqrt(pilots)
        if not np.any(scale):
            scale = np.ones(len(groups))
        else:
            # A pilot can miss rare outcomes. Floor its allocation weight at
            # the group's half-range bound times 1/sqrt(n), the fluctuation
            # scale of an outcome with probability of order 1/n. Leave both
            # the recorded pilot variance and production covariance untouched.
            floors = np.array([np.sum(np.abs(g.coefficients)) for g in groups]) / np.sqrt(
                options.pilot_shots
            )
            scale = np.maximum(scale, floors)
        fractional = (remaining - 2 * len(groups)) * scale / scale.sum()
        allocation = np.floor(fractional).astype(int) + 2
        for index in np.argsort(-(fractional - np.floor(fractional)), kind="stable")[
            : remaining - sum(allocation)
        ]:
            allocation[index] += 1
        for index, (group, shots) in enumerate(zip(groups, allocation, strict=True)):
            samples = session.sample(circuit.compose(group.circuit), shots=int(shots))
            mean, variance, covariance = group_statistics(group, samples)
            expectation += mean
            variance_of_mean += variance / int(shots)
            records.append(
                {
                    "paulis": list(group.labels),
                    "coefficients": group.coefficients.tolist(),
                    "shots": int(shots),
                    "pilot_shots": options.pilot_shots,
                    "pilot_variance": pilots[index],
                    "pilot_sampling": pilot_metadata[index],
                    "sampling": samples.metadata,
                    "expectation": mean,
                    "covariance": covariance.tolist(),
                    "counts": samples.counts,
                    "z_masks": list(group.z_masks),
                    "signs": list(group.signs),
                    "clifford_tableau": group.tableau.tolist(),
                    "basis_gate_counts": dict(group.circuit.count_ops()),
                    "basis_depth": group.circuit.depth(),
                }
            )
    return {
        "measurement_format_version": 2,
        "expectation": expectation,
        "standard_error": float(np.sqrt(variance_of_mean)),
        "shots": options.shots,
        "grouping": options.grouping,
        "pilot_policy": "independent_allocation_only",
        "groups": records,
    }


class MolecularPauliInput(PauliCircuitInput):
    """A Pauli observable that can also be supplied by a molecular checkpoint."""

    @field_validator(
        "observable",
        mode="before",
        json_schema_input_type=Annotated[dict[str, float], Field(min_length=1)]
        | Literal["hamiltonian"],
    )
    @classmethod
    def _resolved_observable(cls, value: Any) -> Any:
        """Only the pipeline can resolve a molecular Hamiltonian from a linked source."""
        if value == "hamiltonian":
            raise ValueError("observable: hamiltonian requires options.source in a linked step")
        return value

    def preparation(self, source: dict[str, Any] | None) -> Any:
        """Read the selected preparation and verify any linked Hamiltonian and offsets."""
        circuit = read_circuit(Path(self.circuit_path), max_bytes=self.max_circuit_bytes)
        if source is not None:
            preparation = (circuit.metadata or {}).get("chemrefine_preparation")
            if (
                not isinstance(preparation, dict)
                or preparation.get("root") != source["root"]
                or preparation.get("active_hamiltonian") != self.observable
                or preparation.get("energy_offsets") != source["energy_offsets"]
            ):
                raise ConfigError("molecular preparation no longer matches the linked Hamiltonian")
        return circuit


class MeasurementExperimentOptions(MolecularPauliInput):
    """A QPY state-preparation circuit, Hermitian Pauli observable and shot controls."""

    measurement: MeasurementOptions = Field(default_factory=MeasurementOptions)
    sampler: ComponentSelection = Field(
        default_factory=lambda: ComponentSelection.named("statevector")
    )

    @field_validator("sampler", mode="before")
    @classmethod
    def _sampler_name(cls, value: Any) -> Any:
        """Use the molecular engine's short component spelling."""
        return {"name": value} if isinstance(value, str) else value


@register_experiment(
    "pauli_measurement",
    MeasurementExperimentOptions,
    operation="properties",
    kind="pauli_measurement",
    validator=validate_measurement,
    requires=frozenset({"sampler"}),
    capabilities=frozenset({"cuda"}),
)
def measurement_experiment(
    *, options: MeasurementExperimentOptions, **context: Any
) -> ExperimentResult:
    """Measure using the configured sampler, returning counts separately from estimates."""
    from qiskit.quantum_info import SparsePauliOp

    source = context.get("molecular_source")
    circuit = options.preparation(source)
    observable = SparsePauliOp.from_list(list(options.observable.items()))
    result = measure_observable(
        circuit,
        observable,
        options=options.measurement,
        sampler=options.sampler,
        cores=context["cores"],
        device=context["device"],
    )
    arrays = {}
    for index, group in enumerate(result["groups"]):
        prefix = f"group_{index}"
        arrays[prefix + "_covariance"] = np.asarray(group.pop("covariance"), dtype=float)
        arrays[prefix + "_clifford_tableau"] = np.asarray(
            group.pop("clifford_tableau"), dtype=np.uint8
        )
        counts = group.pop("counts")
        arrays[prefix + "_bitstrings"] = np.packbits(
            np.asarray([[int(bit) for bit in bits] for bits in counts], dtype=np.uint8), axis=1
        )
        arrays[prefix + "_counts"] = np.asarray(list(counts.values()), dtype=np.uint64)
        group.update(
            covariance_array=prefix + "_covariance",
            bitstrings_array=prefix + "_bitstrings",
            counts_array=prefix + "_counts",
            clifford_tableau_array=prefix + "_clifford_tableau",
        )
    result.update(
        num_qubits=circuit.num_qubits,
        bit_order=BIT_ORDER,
        units="observable_coefficient_units",
        clifford_tableau_convention=TABLEAU_CONVENTION,
    )
    if source is not None:
        # The identity Pauli coefficient is already in the measured active expectation.
        # Only the separately stored nuclear and inactive terms remain to be restored.
        offsets = source["energy_offsets"]
        active = result["expectation"]
        result.update(
            units="hartree",
            active_energy_hartree=active,
            energy_offsets=offsets,
            total_energy_hartree=math.fsum([active, *offsets.values()]),
        )
    return ExperimentResult(kind="pauli_measurement", arrays=arrays, metadata=result)
