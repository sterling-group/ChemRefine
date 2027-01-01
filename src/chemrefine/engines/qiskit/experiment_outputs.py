"""Experiment declarations and provider-free checks for recoverable scientific products.

Bundle integrity establishes that stored bytes agree with their descriptor. These
contracts additionally establish that the selected experiment produced its expected
product. They inspect only the output and resolved options, never mutable input
files, optional providers, or remote services.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from chemrefine.engines.qiskit.artifacts.bundles import QuantumBundle
from chemrefine.engines.qiskit.artifacts.qpy_validation import validate_qpy_payload
from chemrefine.engines.qiskit.registry import ALGORITHMS, ComponentBuilder, ComponentRegistry
from chemrefine.errors import ConfigError, OutputParseError

REPORT_OPERATIONS = ("properties", "dynamics", "circuit_analysis", "resources")
EXPERIMENTS = ComponentRegistry("experiment", operations=REPORT_OPERATIONS, disjoint=ALGORITHMS)


@dataclass(frozen=True)
class ExperimentResult:
    """Provider-independent arrays and provenance ready for durable publication."""

    kind: str
    arrays: Mapping[str, NDArray[Any]]
    metadata: Mapping[str, Any]


class PauliCircuitInput(BaseModel):
    """A bounded QPY circuit and SDK-free Hermitian Pauli input validation."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    circuit_path: str = Field(
        min_length=1, json_schema_extra={"input_file": True, "file_format": "quantum_circuit"}
    )
    max_circuit_bytes: int = Field(33554432, ge=1)
    observable: dict[str, float] = Field(min_length=1)

    @model_validator(mode="after")
    def _observable_labels(self) -> Self:
        """Validate Pauli vocabulary and width before optional SDK loading."""
        widths = {len(label) for label in self.observable}
        if (
            len(widths) != 1
            or 0 in widths
            or any(set(label) - set("IXYZ") for label in self.observable)
        ):
            raise ValueError("observable requires equal-width nonempty I/X/Y/Z Pauli labels")
        return self


OutputValidator = Callable[[QuantumBundle, Mapping[str, Any]], None]
_CONTRACTS: dict[str, tuple[str, OutputValidator]] = {}


def _available_output_name(name: str, kind: str) -> str:
    """Normalize a new declaration and refuse a conflicting product contract."""
    key = name.strip().lower().replace("-", "_")
    if not key or not kind or key in _CONTRACTS:
        raise ValueError("experiment output contracts require unique names and nonempty kinds")
    return key


def register_experiment(
    name: str,
    options: type[BaseModel],
    *,
    kind: str,
    validator: OutputValidator,
    **declaration: Any,
) -> Callable[[ComponentBuilder], ComponentBuilder]:
    """Declare a worker and its provider-free recovery check under one YAML name."""

    def register(builder: ComponentBuilder) -> ComponentBuilder:
        key = _available_output_name(name, kind)
        registered = EXPERIMENTS.register(key, options, **declaration)(builder)
        _CONTRACTS[key] = (kind, validator)
        return registered

    return register


def register_experiment_output(name: str, kind: str, validator: OutputValidator) -> None:
    """Declare a custom experiment's product kind and local semantic validator.

    Register in both orchestrator and worker alongside the scientific component.
    The callback receives a validated numerical bundle and fully defaulted component
    options. Raise ``ValueError`` for malformed products; no provider calls belong
    in this contract. Existing declarations cannot be silently replaced.
    """
    _CONTRACTS[_available_output_name(name, kind)] = (kind, validator)


def _contract(name: str) -> tuple[str, OutputValidator]:
    """Resolve the declared local contract without executing a provider or callback."""
    name = name.strip().lower().replace("-", "_")
    if name not in _CONTRACTS:
        raise ValueError(f"experiment {name!r} must declare register_experiment_output")
    return _CONTRACTS[name]


def require_experiment_output(name: str) -> None:
    """Refuse an undeclared extension contract during SDK-free configuration preflight."""
    try:
        _contract(name)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc


def validate_experiment_output(
    name: str, bundle: QuantumBundle, options: Mapping[str, Any]
) -> None:
    """Validate selected scientific output after generic integrity checks."""
    try:
        kind, validator = _contract(name)
        require_output(bundle.description.kind == kind, f"expected bundle kind {kind!r}")
        validator(bundle, options)
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise OutputParseError(f"invalid {name} experiment product: {exc}") from exc


def require_output(condition: Any, message: str) -> None:
    """Reject a scientific output that fails a required condition."""
    if not condition:
        raise ValueError(message)


def output_array(
    bundle: QuantumBundle, name: str, shape: tuple[int | None, ...], kinds: str = "fc"
) -> NDArray[Any]:
    """Require numerical rank, compatible dimensions and storage semantics."""
    value = bundle.arrays[name]
    require_output(value.dtype.kind in kinds, f"{name} has an incompatible dtype")
    require_output(value.ndim == len(shape), f"{name} has an incompatible rank")
    require_output(
        all(
            expected is None or actual == expected
            for actual, expected in zip(value.shape, shape, strict=True)
        ),
        f"{name} has incompatible dimensions",
    )
    return value


def require_fields(record: Mapping[str, Any], fields: Mapping[str, type]) -> None:
    """Require critical metadata types, keeping booleans distinct from integer counters."""
    for name, expected in fields.items():
        require_output(
            type(record[name]) is expected, f"metadata {name} must be {expected.__name__}"
        )


def trajectory_size(bundle: QuantumBundle, expected: Any) -> int:
    """Validate the stored time grid against the requested grid and return its length."""
    times = np.asarray(expected, dtype=float)
    values = output_array(bundle, "times", times.shape, "f")
    require_output(np.allclose(values, times, rtol=1e-12, atol=1e-14), "trajectory times disagree")
    return len(times)


def packed_counts(
    bundle: QuantumBundle, bits_name: str, counts_name: str, width: int
) -> NDArray[Any]:
    """Return the positive integer frequencies after validating packed outcomes and padding."""
    counts = output_array(bundle, counts_name, (None,), "iu")
    bits = output_array(bundle, bits_name, (len(counts), (width + 7) // 8), "u")
    require_output(bits.dtype.itemsize == 1 and width > 0, "packed outcomes require byte storage")
    require_output(np.all(counts > 0), "physical counts must be positive")
    padding = (-width) % 8
    require_output(
        not padding or np.all((bits[:, -1] & ((1 << padding) - 1)) == 0), "nonzero bit padding"
    )
    return counts


def validate_circuit_array(
    bundle: QuantumBundle,
    name: str,
    circuits: int,
    *,
    num_qubits: int | None = None,
    num_clbits: int | None = None,
) -> None:
    """Apply shared local QPY structural checks without importing the SDK decoder."""
    value = output_array(bundle, name, (None,), "u")
    validate_qpy_payload(value, circuits=circuits, num_qubits=num_qubits, num_clbits=num_clbits)
