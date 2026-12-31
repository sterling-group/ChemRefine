"""Experimental endpoint Pauli checks with physical, conditional shot statistics."""

from __future__ import annotations

import io
import warnings
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any, Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from chemrefine.engines.qiskit.artifacts.bundles import QuantumBundle
from chemrefine.engines.qiskit.artifacts.circuit_io import read_circuit
from chemrefine.engines.qiskit.experiment_outputs import EXPERIMENTS as EXPERIMENTS
from chemrefine.engines.qiskit.experiment_outputs import (
    ExperimentResult,
    packed_counts,
    register_experiment,
    require_fields,
    require_output,
    validate_circuit_array,
)
from chemrefine.engines.qiskit.options import ComponentSelection
from chemrefine.engines.qiskit.registry import SAMPLERS
from chemrefine.errors import ConfigError


def _label(value: str, *, diagonal: bool = False) -> tuple[int, str]:
    """Parse a real signed Pauli without discarding its controlled phase."""
    sign = -1 if value.startswith("-") else 1
    bare = value[1:] if value.startswith(("-", "+")) else value
    if not bare or set(bare) - set("IZ" if diagonal else "IXYZ"):
        raise ValueError("Pauli labels require an optional real sign and I/X/Y/Z letters")
    return sign, bare


class SpacetimeOptions(BaseModel):
    """Chosen endpoint checks and finite-shot conditional estimation controls."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    checks: tuple[str, ...] = Field(min_length=1)
    diagonal_observables: tuple[str, ...] = ()
    shots: StrictInt = Field(10000, ge=1, le=10000000)
    confidence: float = Field(0.95, gt=0, lt=1)
    max_qubits: StrictInt = Field(128, ge=2)
    max_circuit_operations: StrictInt = Field(100000, ge=1)
    max_memory_mb: StrictInt = Field(512, ge=1)

    @model_validator(mode="after")
    def _paulis(self) -> Self:
        """Reject ambiguous widths, empty checks and non-diagonal readout requests."""
        labels = [_label(value)[1] for value in self.checks]
        if len({len(value) for value in labels}) != 1:
            raise ValueError("spacetime checks must have equal widths")
        if any(set(value) == {"I"} for value in labels):
            raise ValueError("spacetime checks must act on at least one data qubit")
        for value in self.diagonal_observables:
            if len(_label(value, diagonal=True)[1]) != len(labels[0]):
                raise ValueError("spacetime observables must match the check width")
        return self


@dataclass(frozen=True)
class CheckedCircuit:
    """A unitary checked payload with explicit data and syndrome qubit locations."""

    circuit: Any
    num_data_qubits: int
    input_checks: tuple[str, ...]
    output_checks: tuple[str, ...]


@dataclass(frozen=True)
class SpacetimeResult:
    """Physical joint counts and conditional data counts, without signed weights."""

    raw_counts: dict[str, int]
    accepted_counts: dict[str, int]
    rejected_counts: dict[str, int]
    metadata: dict[str, Any]


def _controlled_pauli(circuit: Any, label: str, control: int) -> None:
    """Implement a signed tensor Pauli controlled on one check ancilla."""
    sign, bare = _label(label)
    if sign == -1:
        circuit.z(control)
    for qubit, letter in enumerate(reversed(bare)):
        if letter != "I":
            getattr(circuit, "c" + letter.lower())(control, qubit)


def build_spacetime_circuit(payload: Any, options: SpacetimeOptions) -> CheckedCircuit:
    """Sandwich a bound Clifford unitary without projecting its arbitrary input.

    If input checks do not commute, their conjugated output checks must be
    applied in reverse order. The signs in U P U† remain controlled phases.
    This endpoint construction does not perform distributed-check optimization.
    """
    from qiskit import QuantumCircuit, QuantumRegister
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info import Clifford, Pauli

    modes, count = payload.num_qubits, len(options.checks)
    if modes < 1 or modes != len(_label(options.checks[0])[1]):
        raise ConfigError("spacetime check width must equal the nonempty payload width")
    if modes + count > options.max_qubits:
        raise ConfigError("spacetime data and check qubits exceed max_qubits")
    if payload.num_clbits or payload.num_parameters:
        raise ConfigError("spacetime payload must be fully bound without classical bits")
    if any(
        instruction.operation.name in {"reset", "measure", "initialize", "delay"}
        or hasattr(instruction.operation, "blocks")
        for instruction in payload.data
    ):
        raise ConfigError("spacetime payload must be a Clifford unitary without control flow")
    estimated = len(payload.data) + 2 * count * (modes + 2) + 2
    if estimated > options.max_circuit_operations:
        raise ConfigError("spacetime checked circuit exceeds max_circuit_operations")
    try:
        clifford = Clifford(payload)
    except QiskitError as exc:
        raise ConfigError("spacetime payload must contain supported Clifford operations") from exc
    outgoing = tuple(
        Pauli(label).evolve(clifford, frame="s").to_label() for label in options.checks
    )
    circuit = QuantumCircuit(QuantumRegister(modes, "data"), QuantumRegister(count, "checks"))
    circuit.h(range(modes, modes + count))
    for index, label in enumerate(options.checks):
        _controlled_pauli(circuit, label, modes + index)
    circuit.barrier(label="spacetime_payload_start")
    circuit.compose(payload, qubits=range(modes), inplace=True)
    circuit.barrier(label="spacetime_payload_end")
    for index in reversed(range(count)):
        _controlled_pauli(circuit, outgoing[index], modes + index)
    circuit.h(range(modes, modes + count))
    return CheckedCircuit(circuit, modes, options.checks, outgoing)


def _acceptance(accepted: int, shots: int, confidence: float) -> dict[str, Any]:
    """Return binomial rate, plug-in standard error and Wilson score interval."""
    rate = accepted / shots
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    divisor = 1 + z * z / shots
    midpoint = (rate + z * z / (2 * shots)) / divisor
    half = z * (rate * (1 - rate) / shots + z * z / (4 * shots * shots)) ** 0.5 / divisor
    return {
        "accepted_shots": accepted,
        "raw_shots": shots,
        "acceptance_rate": rate,
        "acceptance_standard_error": (rate * (1 - rate) / shots) ** 0.5,
        "acceptance_confidence": confidence,
        "acceptance_wilson_interval": [max(0.0, midpoint - half), min(1.0, midpoint + half)],
        "sampling_overhead": shots / accepted if accepted else None,
    }


def postselect_spacetime_counts(
    counts: dict[str, int], checked: CheckedCircuit, options: SpacetimeOptions
) -> SpacetimeResult:
    """Condition physical joint counts on zero syndrome, preserving rejected shots.

    Keys have the explicit form ``syndrome data``, each in Qiskit display order.
    The function never interprets quasiprobabilities as physical counts.
    """
    accepted: Counter[str] = Counter()
    rejected: dict[str, int] = {}
    width, checks = checked.num_data_qubits, len(checked.input_checks)
    if options.checks != checked.input_checks:
        raise ConfigError("spacetime options must match the circuit checks")
    for bits, frequency in counts.items():
        parts = bits.split(" ") if isinstance(bits, str) else []
        if (
            len(parts) != 2
            or len(parts[0]) != checks
            or len(parts[1]) != width
            or set("".join(parts)) - {"0", "1"}
            or isinstance(frequency, bool)
            or not isinstance(frequency, int)
            or frequency < 1
        ):
            raise ConfigError(
                "spacetime requires positive integer physical counts with syndrome data keys"
            )
        if "1" in parts[0]:
            rejected[bits] = frequency
        else:
            accepted[parts[1]] += frequency
    shots = sum(counts.values())
    if shots != options.shots:
        raise ConfigError("spacetime physical counts do not sum to the requested shots")
    kept = sum(accepted.values())
    estimates = {}
    for label in options.diagonal_observables:
        sign, bare = _label(label, diagonal=True)
        total = sum(
            sign
            * (-1)
            ** sum(bit == "1" and pauli == "Z" for bit, pauli in zip(bits, bare, strict=True))
            * frequency
            for bits, frequency in accepted.items()
        )
        mean = total / kept if kept else None
        estimates[label] = {
            "conditional_mean": mean,
            "conditional_standard_error": (
                (max(0.0, 1 - mean * mean) / (kept - 1)) ** 0.5
                if mean is not None and kept > 1
                else None
            ),
            "accepted_shots": kept,
        }
    return SpacetimeResult(
        dict(counts),
        dict(accepted),
        rejected,
        {
            **_acceptance(kept, shots, options.confidence),
            "conditional_observables": estimates,
            "input_checks": list(checked.input_checks),
            "output_checks": list(checked.output_checks),
            "output_check_order": "reverse input order",
            "num_data_qubits": width,
            "num_check_qubits": checks,
            "joint_count_order": "syndrome data; qubit zero right within each register",
            "method": "experimental endpoint coherent Pauli checks",
            "estimate_semantics": "conditional on zero measured syndrome; may be biased",
            "uncertainty_semantics": (
                "independent-shot binomial sampling only; excludes noise-model error"
            ),
        },
    )


def _noise_applies(noise: dict[str, Any], circuit: Any) -> bool:
    """Match global/local serialized channels against the final physical instructions."""
    operations: dict[str, set[tuple[int, ...]]] = {}
    for item in circuit.data:
        positions = tuple(circuit.find_bit(bit).index for bit in item.qubits)
        operations.setdefault(item.operation.name, set()).add(positions)
    measured = {position[0] for position in operations.get("measure", ())}
    for error in noise["errors"]:
        for name in error["operations"]:
            if name not in operations:
                continue
            targets = error.get("gate_qubits")
            if targets is None:
                return True
            if error["type"] == "roerror":
                if any(set(group) <= measured for group in targets):
                    return True
            elif any(tuple(group) in operations[name] for group in targets):
                return True
    return False


def collect_spacetime_counts(
    payload: Any,
    selection: ComponentSelection,
    options: SpacetimeOptions,
    *,
    preparation: Any | None = None,
    device: Literal["cpu", "cuda"] = "cpu",
    cores: int = 1,
) -> SpacetimeResult:
    """Compile and sample the complete checked circuit with explicit nonideal Aer noise."""
    from qiskit import ClassicalRegister
    from qiskit_aer import AerError
    from qiskit_aer.noise import NoiseModel

    sampler_options = SAMPLERS.options_for(selection)
    noise = getattr(sampler_options, "noise_model", None)
    if selection.name != "aer" or not isinstance(noise, dict) or not noise:
        raise ConfigError(
            "spacetime postselection requires sampler aer and a serialized nonideal noise_model"
        )
    try:
        # Aer <0.18 retains this established serialized-model boundary.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=r".*from_dict.*deprecated.*", category=DeprecationWarning
            )
            model = NoiseModel.from_dict(noise)
    except (AerError, ValueError, TypeError, KeyError) as exc:
        raise ConfigError("spacetime noise_model is not a serialized Aer NoiseModel") from exc
    if model.is_ideal():
        raise ConfigError("spacetime postselection requires a nonideal noise_model")
    checked = build_spacetime_circuit(payload, options)
    circuit = checked.circuit
    width, count = checked.num_data_qubits, len(checked.input_checks)
    if preparation is not None:
        if preparation.num_qubits != width or preparation.num_clbits or preparation.num_parameters:
            raise ConfigError(
                "spacetime preparation must be bound, width-matched and without classical bits"
            )
        circuit = circuit.copy_empty_like()
        circuit.compose(preparation, qubits=range(width), inplace=True)
        circuit.compose(checked.circuit, inplace=True)
    if len(circuit.data) + width + count > options.max_circuit_operations:
        raise ConfigError("spacetime prepared circuit exceeds max_circuit_operations")
    if options.shots * (width + count + 128) > options.max_memory_mb * 1024**2:
        raise ConfigError("spacetime acquisition exceeds max_memory_mb")
    circuit.add_register(
        ClassicalRegister(width, "data_bits"), ClassicalRegister(count, "check_bits")
    )
    circuit.measure(range(width), circuit.cregs[0])
    circuit.measure(range(width, width + count), circuit.cregs[1])
    resource = SAMPLERS.build(selection, cores=cores, device=device)
    with resource as sampler:
        if resource.transpiler is not None:
            circuit = resource.transpiler.run(circuit)
        if not _noise_applies(model.to_dict(serializable=True), circuit):
            raise ConfigError(
                "spacetime noise_model has no channel applicable to the compiled circuit"
            )
        result = sampler.run([circuit], shots=options.shots).result()
        try:
            data = result[0].data
            words = data.data_bits.get_bitstrings()
            syndromes = data.check_bits.get_bitstrings()
            if len(words) != len(syndromes):
                raise ValueError("unequal register shot counts")
            counts = Counter(
                syndrome + " " + word for syndrome, word in zip(syndromes, words, strict=True)
            )
        except (AttributeError, IndexError, TypeError, ValueError) as exc:
            raise ConfigError(
                "spacetime sampler returned invalid data/check measurement registers"
            ) from exc
    outcome = postselect_spacetime_counts(dict(counts), checked, options)
    outcome.metadata.update(
        {
            "sampler": selection.name,
            "noise_model": noise,
            "sampler_options": sampler_options.model_dump(mode="json"),
            "compiled_qubits": circuit.num_qubits,
            "compiled_depth": circuit.depth(),
            "compiled_operations": dict(circuit.count_ops()),
            "preparation_is_checked": False,
        }
    )
    return outcome


def validate_output(bundle: QuantumBundle, options: Mapping[str, Any]) -> None:
    """Require joint/syndrome count accounting and the retained check circuit."""
    metadata, controls = bundle.metadata, options["spacetime"]
    require_fields(
        metadata,
        {
            "num_data_qubits": int,
            "num_check_qubits": int,
            "raw_shots": int,
            "accepted_shots": int,
            "input_checks": list,
            "output_checks": list,
        },
    )
    modes, checks = metadata["num_data_qubits"], metadata["num_check_qubits"]
    require_output(checks == len(controls["checks"]) and checks > 0, "check register disagrees")
    require_output(
        metadata["input_checks"] == controls["checks"] and len(metadata["output_checks"]) == checks,
        "missing Pauli check identities",
    )
    validate_circuit_array(
        bundle, "checked_circuit_qpy", 1, num_qubits=modes + checks, num_clbits=0
    )
    totals = {}
    for name, width in (("raw", modes + checks), ("accepted", modes), ("rejected", modes + checks)):
        totals[name] = sum(
            map(int, packed_counts(bundle, name + "_bitstrings", name + "_counts", width))
        )
    require_output(
        totals["raw"] == controls["shots"] == metadata["raw_shots"], "raw shot total disagrees"
    )
    require_output(
        totals["accepted"] == metadata["accepted_shots"]
        and totals["raw"] == totals["accepted"] + totals["rejected"],
        "postselection shot totals disagree",
    )
    require_output(
        np.isclose(metadata["acceptance_rate"], totals["accepted"] / totals["raw"]),
        "acceptance rate disagrees",
    )


class SpacetimeExperimentOptions(BaseModel):
    """A Clifford QPY payload, optional initial preparation and explicitly noisy sampler."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    circuit_path: str = Field(
        min_length=1, json_schema_extra={"input_file": True, "file_format": "quantum_circuit"}
    )
    preparation_path: str | None = Field(
        None,
        min_length=1,
        json_schema_extra={"input_file": True, "file_format": "quantum_circuit"},
    )
    max_circuit_bytes: int = Field(33554432, ge=1)
    spacetime: SpacetimeOptions
    sampler: ComponentSelection

    @field_validator("sampler", mode="before")
    @classmethod
    def _sampler_name(cls, value: Any) -> Any:
        """Retain the registry shorthand while requiring explicit noise options."""
        return {"name": value} if isinstance(value, str) else value

    @model_validator(mode="after")
    def _explicit_noise(self) -> Self:
        """Refuse ideal or remote execution in this local noisy research domain."""
        noise = self.sampler.options.get("noise_model")
        if self.sampler.name != "aer" or not isinstance(noise, dict) or not noise.get("errors"):
            raise ValueError(
                "spacetime requires sampler aer with a serialized nonideal noise_model"
            )
        return self


@register_experiment(
    "spacetime_postselection",
    SpacetimeExperimentOptions,
    operation="circuit_analysis",
    kind="spacetime_postselection",
    validator=validate_output,
    requires=frozenset({"sampler"}),
    capabilities=frozenset({"cuda"}),
    status="experimental",
    supported_domains=(
        "bound Clifford-unitary payloads with user-chosen endpoint Pauli checks",
        "explicit noisy Aer simulation and arbitrary unchecked input preparations",
        "physical zero-syndrome counts and conditional diagonal-Pauli estimates",
    ),
)
def spacetime_experiment(
    *, options: SpacetimeExperimentOptions, **context: Any
) -> ExperimentResult:
    """Keep circuit checks and physical joint/accepted/rejected records in one bundle."""
    from qiskit import qpy

    payload = read_circuit(Path(options.circuit_path), max_bytes=options.max_circuit_bytes)
    preparation = (
        read_circuit(Path(options.preparation_path), max_bytes=options.max_circuit_bytes)
        if options.preparation_path is not None
        else None
    )
    checked = build_spacetime_circuit(payload, options.spacetime)
    modes, checks = checked.num_data_qubits, len(checked.input_checks)
    stream = io.BytesIO()
    qpy.dump(checked.circuit, stream, version=13)
    circuit_bytes = stream.getvalue()
    joint_bytes = (modes + checks + 7) // 8
    bound = len(circuit_bytes) + 2 * options.spacetime.shots * (joint_bytes + 8)
    if bound > context["max_output_bytes"]:
        raise ConfigError("spacetime physical-count artifact exceeds max_output_bytes")
    result = collect_spacetime_counts(
        payload,
        options.sampler,
        options.spacetime,
        preparation=preparation,
        cores=context["cores"],
        device=context["device"],
    )
    arrays = {"checked_circuit_qpy": np.frombuffer(circuit_bytes, dtype=np.uint8)}
    for name, counts, width in (
        ("raw", result.raw_counts, modes + checks),
        ("accepted", result.accepted_counts, modes),
        ("rejected", result.rejected_counts, modes + checks),
    ):
        strings = np.asarray(
            [[int(bit) for bit in bits.replace(" ", "")] for bits in counts], dtype=np.uint8
        ).reshape((-1, width))
        arrays[name + "_bitstrings"] = np.packbits(strings, axis=1)
        arrays[name + "_counts"] = np.asarray(list(counts.values()), dtype=np.uint64)
    return ExperimentResult(
        kind="spacetime_postselection",
        arrays=arrays,
        metadata={
            **result.metadata,
            "units": "dimensionless",
            "packed_count_order": "syndrome then data, each qubit zero right; big-endian packing",
            "accepted_count_order": "data only; big-endian packing with trailing zero padding",
            "checked_circuit_semantics": (
                "uncompiled unitary checks and payload; excludes input preparation"
            ),
            "qpy_version": 13,
        },
    )
