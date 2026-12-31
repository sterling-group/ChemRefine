"""Portable bound preparations and parameterized ansätze with molecular interpretation."""

from __future__ import annotations

import io
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from struct import error as StructError
from typing import Any, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from chemrefine.engines.qiskit.artifacts.bundles import (
    ArrayDescription,
    BundleDescription,
    QuantumBundle,
    bundle_dependencies,
    encode_bundle_descriptor,
    read_bundle,
    write_bundle,
)
from chemrefine.engines.qiskit.artifacts.qpy_validation import validate_qpy_payload
from chemrefine.engines.qiskit.context import ElectronicStructureContext
from chemrefine.errors import ConfigError, OutputParseError


class _CircuitSpace(BaseModel):
    """Scientific interpretation of one logical, bound state-preparation circuit."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    representation: Literal["logical"] = "logical"
    orbital_order: Literal["alpha_then_beta"] = "alpha_then_beta"
    bit_order: Literal["qubit_0_right"] = "qubit_0_right"
    units: Literal["hartree"] = "hartree"
    root: StrictInt = Field(ge=0)
    num_qubits: StrictInt = Field(ge=1)
    num_spin_orbitals: StrictInt = Field(ge=1)
    num_particles: tuple[StrictInt, StrictInt]
    mapping: dict[str, Any]
    active_space: dict[str, Any]
    energy_offsets: dict[str, float]
    provenance: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _space(self) -> Self:
        """Require a mapper and physically possible spin populations."""
        if not self.mapping:
            raise ValueError("circuit bundle requires mapping and active Hamiltonian metadata")
        if self.num_spin_orbitals % 2 or any(
            count < 0 or count > self.num_spin_orbitals // 2 for count in self.num_particles
        ):
            raise ValueError("circuit particle populations do not fit its spin orbitals")
        return self


class CircuitDescription(_CircuitSpace):
    """Scientific interpretation, shared by legacy and numeric circuit bundles."""

    version: Literal[1] = 1
    parameter_order: tuple[str, ...]
    parameter_values: tuple[float, ...]
    active_hamiltonian: dict[str, float]

    @model_validator(mode="after")
    def _dimensions(self) -> Self:
        """Require coherent bindings and register-sized nonempty Pauli operators."""
        if len(self.parameter_order) != len(self.parameter_values):
            raise ValueError("circuit parameter names and values differ in length")
        if not self.active_hamiltonian:
            raise ValueError("circuit bundle requires mapping and active Hamiltonian metadata")
        if any(
            len(label) != self.num_qubits or set(label) - set("IXYZ")
            for label in self.active_hamiltonian
        ):
            raise ValueError("circuit Hamiltonian labels must match the logical register")
        return self


class _StoredCircuit(_CircuitSpace):
    """Version two references with explicit text and Pauli-array conventions."""

    version: Literal[2] = 2
    pauli_encoding: Literal["ascii_IXYZ_qubit_0_right"] = "ascii_IXYZ_qubit_0_right"
    parameter_encoding: Literal["utf8_offsets"] = "utf8_offsets"
    pauli_labels: Literal["pauli_labels"] = "pauli_labels"
    pauli_coefficients: Literal["pauli_coefficients"] = "pauli_coefficients"
    parameter_names: Literal["parameter_names"] = "parameter_names"
    parameter_offsets: Literal["parameter_offsets"] = "parameter_offsets"
    parameter_values: Literal["parameter_values"] = "parameter_values"


def _compact(description: CircuitDescription) -> _StoredCircuit:
    """Retain common interpretation while moving variable-size data to arrays."""
    return _StoredCircuit.model_validate(
        description.model_dump(
            mode="json",
            exclude={"version", "active_hamiltonian", "parameter_order", "parameter_values"},
        )
    )


def storage_specs(description: CircuitDescription) -> dict[str, ArrayDescription]:
    """Describe array allocations without materializing the Hamiltonian payload."""
    terms = len(description.active_hamiltonian)
    parameters = len(description.parameter_order)
    name_bytes = sum(len(name.encode("utf-8")) for name in description.parameter_order)
    return {
        "pauli_labels": ArrayDescription(shape=(terms, description.num_qubits), dtype="|u1"),
        "pauli_coefficients": ArrayDescription(shape=(terms,), dtype="<f8"),
        "parameter_names": ArrayDescription(shape=(name_bytes,), dtype="|u1"),
        "parameter_offsets": ArrayDescription(shape=(parameters + 1,), dtype="<u8"),
        "parameter_values": ArrayDescription(shape=(parameters,), dtype="<f8"),
    }


def preflight_storage(
    description: CircuitDescription, *, max_bytes: int, path: Path | None = None
) -> int:
    """Check known metadata and numeric size, returning remaining QPY capacity.

    The common pre-solve check reserves the worst-case JSON escaping of a
    255-byte payload filename; the writer checks its actual name. Final adaptive
    circuit size remains a runtime guard.
    """
    specs = storage_specs(description)
    used = sum(math.prod(spec.shape) * np.dtype(spec.dtype).itemsize for spec in specs.values())
    remaining = max_bytes - used
    if remaining < 1:
        raise ConfigError("circuit export exceeds max_bytes before QPY serialization")
    payload = "\uffff" * 255 if path is None else f"{path.stem}.{'0' * 32}.npz"
    encode_bundle_descriptor(
        BundleDescription(
            kind="bound_circuit",
            payload=payload,
            sha256="0" * 64,
            arrays=specs | {"qpy": ArrayDescription(shape=(remaining,), dtype="|u1")},
            metadata=_compact(description).model_dump(mode="json"),
        )
    )
    return remaining


def encode_circuit_data(
    description: CircuitDescription,
) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    """Encode large interpretation fields as portable, pickle-free numeric arrays."""
    names = [name.encode("utf-8") for name in description.parameter_order]
    offsets = np.zeros(len(names) + 1, dtype="<u8")
    offsets[1:] = np.cumsum([len(name) for name in names], dtype="<u8")
    labels = "".join(description.active_hamiltonian).encode("ascii")
    return _compact(description).model_dump(mode="json"), {
        "pauli_labels": np.frombuffer(labels, dtype=np.uint8).reshape(-1, description.num_qubits),
        "pauli_coefficients": np.asarray(
            list(description.active_hamiltonian.values()), dtype="<f8"
        ),
        "parameter_names": np.frombuffer(b"".join(names), dtype=np.uint8),
        "parameter_offsets": offsets,
        "parameter_values": np.asarray(description.parameter_values, dtype="<f8"),
    }


def decode_circuit_data(bundle: QuantumBundle) -> CircuitDescription:
    """Read legacy JSON or v2 arrays into the stable public interpretation object."""
    metadata = bundle.metadata
    if metadata.get("version", 1) == 1:
        if set(bundle.arrays) != {"qpy"}:
            raise ValueError("legacy circuit bundle requires one QPY payload")
        return CircuitDescription.model_validate(metadata)
    stored = _StoredCircuit.model_validate(metadata)
    expected = {
        "qpy",
        "pauli_labels",
        "pauli_coefficients",
        "parameter_names",
        "parameter_offsets",
        "parameter_values",
    }
    if set(bundle.arrays) != expected:
        raise ValueError("numeric circuit bundle has missing or unknown arrays")
    labels = bundle.arrays[stored.pauli_labels]
    coefficients = bundle.arrays[stored.pauli_coefficients]
    names = bundle.arrays[stored.parameter_names]
    offsets = bundle.arrays[stored.parameter_offsets]
    values = bundle.arrays[stored.parameter_values]
    for array, dtype, rank in (
        (labels, "uint8", 2),
        (coefficients, "<f8", 1),
        (names, "uint8", 1),
        (offsets, "<u8", 1),
        (values, "<f8", 1),
    ):
        if array.dtype != np.dtype(dtype) or array.ndim != rank:
            raise ValueError("invalid numeric circuit array dtype or rank")
    if (
        labels.shape != (len(coefficients), stored.num_qubits)
        or not len(coefficients)
        or not np.isin(labels, [73, 88, 89, 90]).all()
    ):
        raise ValueError("invalid numeric circuit Pauli labels")
    if (
        len(offsets) != len(values) + 1
        or offsets[0] != 0
        or offsets[-1] != len(names)
        or np.any(offsets[1:] < offsets[:-1])
    ):
        raise ValueError("invalid circuit parameter offsets")
    hamiltonian = {
        row.tobytes().decode("ascii"): float(coefficient)
        for row, coefficient in zip(labels, coefficients, strict=True)
    }
    if len(hamiltonian) != len(coefficients):
        raise ValueError("duplicate numeric circuit Pauli labels")
    order = tuple(
        names[int(start) : int(end)].tobytes().decode("utf-8") for start, end in pairwise(offsets)
    )
    common = {name: getattr(stored, name) for name in _CircuitSpace.model_fields}
    return CircuitDescription(
        **common,
        parameter_order=order,
        parameter_values=tuple(values),
        active_hamiltonian=hamiltonian,
    )


@dataclass(frozen=True)
class BoundCircuit:
    """Transient SDK circuit plus owned metadata, excluded from scalar result JSON."""

    circuit: Any
    description: CircuitDescription
    parameterized: Any | None = None


def _description(
    context: ElectronicStructureContext,
    order: tuple[str, ...],
    values: tuple[float, ...],
    *,
    root: int,
) -> CircuitDescription:
    """Collect the same mapped scientific interpretation before and after solving."""
    if any(abs(complex(value).imag) > 1e-10 for _, value in context.qubit_hamiltonian.to_list()):
        raise ConfigError("circuit export requires a Hermitian Pauli Hamiltonian")
    return CircuitDescription(
        root=root,
        num_qubits=context.num_qubits,
        num_spin_orbitals=2 * context.num_spatial_orbitals,
        num_particles=context.num_particles,
        mapping=context.mapping_metadata,
        active_space=context.active_space_metadata,
        parameter_order=order,
        parameter_values=values,
        energy_offsets={
            name: float(value) for name, value in context.problem.hamiltonian.constants.items()
        },
        active_hamiltonian={
            label: float(np.real(coefficient))
            for label, coefficient in context.qubit_hamiltonian.simplify().to_list()
        },
        provenance=context.provenance,
    )


def preflight_circuit_export(
    context: ElectronicStructureContext, *, max_bytes: int, circuit: Any | None = None
) -> None:
    """Reject predictable export-budget failures before acquiring provider resources.

    Fixed parameter storage and metadata are known before solving. Adaptive growth
    and final serialized QPY bytes remain subject to the bounded writer.
    """
    order = () if circuit is None else tuple(str(parameter) for parameter in circuit.parameters)
    description = _description(context, order, (0.0,) * len(order), root=0)
    preflight_storage(description, max_bytes=max_bytes)


def bound_circuit(
    context: ElectronicStructureContext,
    circuit: Any,
    parameters: Mapping[Any, float] | Iterable[float],
    *,
    root: int = 0,
) -> BoundCircuit:
    """Bind in the original logical parameter order and retain mapping/offset facts."""
    order = tuple(circuit.parameters)
    values = (
        tuple(float(parameters[parameter]) for parameter in order)
        if isinstance(parameters, Mapping)
        else tuple(float(value) for value in parameters)
    )
    description = _description(
        context, tuple(str(parameter) for parameter in order), values, root=root
    )
    if circuit.num_qubits != description.num_qubits or circuit.num_clbits:
        raise ConfigError("circuit export requires a logical preparation without measurements")
    bound = circuit.assign_parameters(values)
    bound.metadata = {}
    return BoundCircuit(bound, description)


class _BoundedStream(io.BytesIO):
    """Stop QPY serialization before its configured byte budget is exceeded."""

    def __init__(self, limit: int) -> None:
        super().__init__()
        self.limit = limit

    def write(self, data: Any) -> int:
        """Check each provider write without allocating a second large payload."""
        if self.tell() + len(data) > self.limit:
            raise ConfigError("circuit export exceeds max_bytes")
        return super().write(data)


def save_circuit(path: Path, value: BoundCircuit, *, max_bytes: int = 33554432) -> Path:
    """Publish QPY bytes inside a hashed NPZ bundle, preserving its logical conventions."""
    if (
        value.circuit.num_parameters
        or value.circuit.num_clbits
        or value.circuit.num_qubits != value.description.num_qubits
    ):
        raise ConfigError("circuit export requires one bound, unmeasured logical preparation")
    return _write_circuit(path, value.circuit, value.description, "bound_circuit", max_bytes)


def save_logical_circuit(
    path: Path, circuit: Any, description: CircuitDescription, *, max_bytes: int
) -> Path:
    """Keep an unbound ansatz together with its solved point for subsequent evolution."""
    if (
        not circuit.num_parameters
        or tuple(map(str, circuit.parameters)) != description.parameter_order
    ):
        raise ConfigError("parameterized circuit has inconsistent parameter order")
    if circuit.num_clbits or circuit.num_qubits != description.num_qubits:
        raise ConfigError("parameterized circuit does not match the unmeasured logical register")
    return _write_circuit(path, circuit, description, "parameterized_circuit", max_bytes)


def _write_circuit(
    path: Path, circuit: Any, description: CircuitDescription, kind: str, max_bytes: int
) -> Path:
    """Apply identical storage limits to both logical circuit representations."""
    from qiskit import qpy

    remaining = preflight_storage(description, max_bytes=max_bytes, path=path)
    metadata, arrays = encode_circuit_data(description)
    stream = _BoundedStream(remaining)
    qpy.dump(circuit, stream, version=13)
    return write_bundle(
        path,
        kind=kind,
        arrays=arrays | {"qpy": np.frombuffer(stream.getvalue(), dtype=np.uint8)},
        metadata=metadata,
        max_bytes=max_bytes,
    )


def validate_circuit_bundle(
    bundle: QuantumBundle, *, parameterized: bool = False
) -> CircuitDescription:
    """Check a circuit artifact locally without importing Qiskit or contacting a provider."""
    try:
        description = decode_circuit_data(bundle)
        kind = "parameterized_circuit" if parameterized else "bound_circuit"
        if bundle.description.kind != kind or (parameterized and not description.parameter_order):
            raise ValueError(f"expected a {kind} artifact with one QPY payload")
        validate_qpy_payload(
            bundle.arrays["qpy"],
            circuits=1,
            num_qubits=description.num_qubits,
            num_clbits=0,
        )
        return description
    except (ValueError, TypeError) as exc:
        form = "parameterized" if parameterized else "bound"
        raise OutputParseError(f"invalid {form} circuit bundle: {exc}") from exc


def load_circuit(path: Path, *, max_bytes: int = 33554432) -> BoundCircuit:
    """Deserialize one validated bound preparation inside a selected worker environment."""
    circuit, description = load_logical_circuit(path, max_bytes=max_bytes, parameterized=False)
    circuit.metadata = {"chemrefine_preparation": description.model_dump(mode="json")}
    return BoundCircuit(circuit, description)


def load_logical_circuit(
    path: Path, *, max_bytes: int, parameterized: bool
) -> tuple[Any, CircuitDescription]:
    """Use the SDK to verify a checkpoint's actual circuit register and free parameters."""
    from qiskit import qpy
    from qiskit.exceptions import QiskitError

    bundle = read_bundle(path, max_bytes=max_bytes)
    description = validate_circuit_bundle(bundle, parameterized=parameterized)
    try:
        circuits = qpy.load(io.BytesIO(bundle.arrays["qpy"].tobytes()))
        if len(circuits) != 1:
            raise ValueError("expected exactly one logical circuit")
        circuit = circuits[0]
        if circuit.num_clbits or circuit.num_qubits != description.num_qubits:
            raise ValueError("QPY contents differ from the logical register")
        expected = description.parameter_order if parameterized else ()
        if tuple(map(str, circuit.parameters)) != expected:
            raise ValueError("QPY contents differ from the expected parameter order")
        return circuit, description
    except (QiskitError, ValueError, TypeError, EOFError, StructError) as exc:
        raise OutputParseError(f"invalid circuit QPY in {path}: {exc}") from exc


def circuit_input_dependencies(path: Path) -> dict[str, Path]:
    """Discover a declared QPY-or-bundle input's payload without importing an SDK."""
    try:
        with path.open("rb") as stream:
            if stream.read(6) == b"QISKIT":
                return {}
        return bundle_dependencies(path)
    except OSError as exc:
        raise ConfigError(f"cannot read circuit input {path}: {exc}") from exc


def read_circuit(path: Path, *, max_bytes: int = 33554432) -> Any:
    """Read one QPY circuit or a bound preparation bundle with bounded input storage."""
    from qiskit import qpy
    from qiskit.exceptions import QiskitError

    try:
        if path.stat().st_size > max_bytes:
            raise ValueError("QPY circuit exceeds its input byte limit")
        with path.open("rb") as stream:
            signature = stream.read(6)
            stream.seek(0)
            if signature != b"QISKIT":
                return load_circuit(path, max_bytes=max_bytes).circuit
            circuits = qpy.load(stream)
        if len(circuits) != 1:
            raise ValueError("circuit input must contain exactly one QPY circuit")
    except (
        OSError,
        ValueError,
        TypeError,
        EOFError,
        StructError,
        QiskitError,
        OutputParseError,
    ) as exc:
        raise ConfigError(f"cannot load circuit {path}: {exc}") from exc
    return circuits[0]
