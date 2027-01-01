"""Pauli expectations shared by observables of a single bound one-qubit state."""

from __future__ import annotations

from typing import Any

import numpy as np

from chemrefine.errors import ConfigError


def one_qubit_expectation(
    estimator: Any,
    circuit: Any,
    operator: Any,
    moments: dict[str, float],
    remaining: int,
) -> tuple[complex, int]:
    """Acquire missing logical axes in one vector PUB and return its publication count.

    The state belongs to a single ExpectationSession. Reusing a sampled axis
    correlates all sums that use it and preserves exact linear relations, for
    example the opposite signs of paired qEOM metric entries. No state is
    reconstructed, projected or normalized.
    """
    from qiskit.quantum_info import SparsePauliOp

    if operator.num_qubits != 1:
        raise ConfigError("expected a single logical qubit for Runtime moments")
    terms = operator.to_list()
    missing = sorted({label for label, coeff in terms if coeff and label not in moments})
    if missing:
        if remaining < 1:
            raise ConfigError("qiskit spectrum exceeds max_measurements")
        axes = [SparsePauliOp(label).apply_layout(circuit.layout) for label in missing]
        result = estimator.run([(circuit, axes)]).result()
        if len(result) != 1:
            raise ConfigError("qiskit spectrum estimator returned an incompatible result count")
        values = np.asarray(result[0].data.evs)
        if (
            values.shape != (len(missing),)
            or values.dtype.kind not in "fiu"
            or not np.isfinite(values).all()
        ):
            raise ConfigError("invalid Runtime one-qubit Pauli expectations")
        moments.update(zip(missing, values.tolist(), strict=True))
    value = sum(coeff * moments[label] for label, coeff in terms if coeff)
    return complex(value), int(bool(missing))
