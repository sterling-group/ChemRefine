"""Joint Pauli measurements reproduce observables and retain shot covariance."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli, SparsePauliOp, Statevector

from chemrefine.engines.qiskit.components.sampling import SampleBatch
from chemrefine.engines.qiskit.experiments.measurement import (
    MeasurementOptions,
    group_statistics,
    measure_observable,
    measurement_groups,
)
from chemrefine.engines.qiskit.options import ComponentSelection
from chemrefine.errors import ConfigError


def test_measurement_memory_guard_precedes_sampling():
    """Storage guards account for shots, covariance and simulator state arrays."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import SparsePauliOp

    circuit = QuantumCircuit(20)
    with pytest.raises(ConfigError, match="max_memory_mb"):
        measure_observable(
            circuit, SparsePauliOp("Z" * 20), options=MeasurementOptions(max_memory_mb=1)
        )
    circuit = QuantumCircuit(1)
    with pytest.raises(ConfigError, match="max_memory_mb"):
        measure_observable(
            circuit,
            SparsePauliOp("Z"),
            options=MeasurementOptions(shots=1_000_000, max_memory_mb=1),
        )
    measure_observable(
        circuit,
        SparsePauliOp("I"),
        sampler=ComponentSelection(name="aer", options={"method": "matrix_product_state"}),
    )
    measure_observable(
        circuit,
        SparsePauliOp("I"),
        sampler=ComponentSelection(name="aer", options={"method": "density_matrix"}),
    )
    measure_observable(circuit, SparsePauliOp("I"), sampler=ComponentSelection(name="custom"))


@pytest.mark.parametrize("grouping", ["none", "qwc", "commuting"])
def test_bell_correlators_and_dependent_pauli_signs(grouping):
    """XX*ZZ=-YY must be respected when selecting independent stabilizers."""
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    operator = SparsePauliOp.from_list([("XX", 1), ("YY", 1), ("ZZ", 1), ("II", 0.3)])
    result = measure_observable(circuit, operator, options=MeasurementOptions(grouping=grouping))
    assert result["expectation"] == pytest.approx(1.3)
    assert result["standard_error"] == 0
    assert len(result["groups"]) == (1 if grouping == "commuting" else 3)
    assert sum(group["shots"] + group["pilot_shots"] for group in result["groups"]) == 4096


def test_joint_covariance_prevents_understating_uncertainty():
    """Perfectly correlated Z outcomes have twice the error of independent terms."""
    _, groups = measurement_groups(
        SparsePauliOp.from_list([("ZI", 1), ("IZ", 1)]), MeasurementOptions()
    )
    mean, variance, covariance = group_statistics(
        groups[0], SampleBatch({"00": 50, "11": 50}, 2, 100)
    )
    assert mean == 0
    assert variance == pytest.approx(400 / 99)
    np.testing.assert_allclose(covariance, np.full((2, 2), 100 / 99))
    with pytest.raises(ConfigError, match="two shots"):
        group_statistics(groups[0], SampleBatch({"00": 1}, 2, 1))


@pytest.mark.parametrize("sampler", ["statevector", "basic_backend"])
def test_adaptive_allocation_uses_independent_reproducible_production(sampler):
    """Random expectation estimates agree with an independent exact statevector."""
    circuit = QuantumCircuit(2)
    circuit.ry(0.7, 0)
    circuit.rx(0.4, 1)
    circuit.cx(0, 1)
    operator = SparsePauliOp.from_list([("XI", 0.1), ("YZ", 0.8), ("ZI", 1.2)])
    options = MeasurementOptions(shots=20000, pilot_shots=64, seed=53)
    selected = ComponentSelection.named(sampler)
    first = measure_observable(circuit, operator, options=options, sampler=selected)
    second = measure_observable(circuit, operator, options=options, sampler=selected)
    assert first == second
    exact = Statevector(circuit).expectation_value(operator).real
    assert abs(first["expectation"] - exact) < 5 * first["standard_error"]
    assert first["pilot_policy"] == "independent_allocation_only"


def test_constant_pilot_does_not_starve_a_rare_outcome(monkeypatch):
    """A small all-zero pilot can miss an event that matters to the final energy."""
    from chemrefine.engines.qiskit.components.sampling import SamplingSession

    requests = []

    def sample(self, circuit, *, shots):
        requests.append(shots)
        if len(requests) == 1:
            return SampleBatch({"0": shots}, 1, shots)
        if len(requests) == 3:
            # One percent of production measurements give the opposite sign.
            rare = max(1, shots // 100)
            return SampleBatch({"0": shots - rare, "1": rare}, 1, shots)
        return SampleBatch({"0": shots // 2, "1": shots - shots // 2}, 1, shots)

    monkeypatch.setattr(SamplingSession, "sample", sample)
    observable = SparsePauliOp.from_list([("Z", 1.0), ("X", 1.0)])
    result = measure_observable(
        QuantumCircuit(1),
        observable,
        options=MeasurementOptions(grouping="none", shots=6144, pilot_shots=32),
    )
    rare_group, other = result["groups"]
    assert requests[:2] == [32, 32] and sum(requests) == result["shots"] == 6144
    assert rare_group["pilot_variance"] == 0 and other["pilot_variance"] > 0
    assert 800 < rare_group["shots"] < other["shots"]
    assert rare_group["expectation"] == pytest.approx(0.98, abs=0.003)
    assert sum(rare_group["counts"].values()) == rare_group["shots"]


def test_diagonalizing_circuit_conjugates_each_general_commuting_term():
    """The synthesized rotation itself, not just ideal statistics, is correct."""
    operator = SparsePauliOp.from_list([("XZX", 0.4), ("YZY", 0.2), ("ZIZ", -0.7)])
    _, groups = measurement_groups(operator, MeasurementOptions(grouping="commuting"))
    assert len(groups) == 1
    group = groups[0]
    from qiskit.quantum_info import Operator

    rotation = Operator(group.circuit).data
    for label, mask, sign in zip(group.labels, group.z_masks, group.signs, strict=True):
        diagonal = Pauli("".join("Z" if mask >> i & 1 else "I" for i in reversed(range(3))))
        np.testing.assert_allclose(
            rotation @ Pauli(label).to_matrix() @ rotation.conj().T,
            sign * diagonal.to_matrix(),
            atol=1e-12,
        )


def test_constants_need_no_shots_and_invalid_requests_fail():
    """No sampler is built for a constant; invalid budgets and circuits fail early."""
    circuit = QuantumCircuit(1)
    constant = SparsePauliOp.from_list([("I", 2)])
    assert measure_observable(circuit, constant)["shots"] == 0
    with pytest.raises(ConfigError, match="shot budget"):
        measure_observable(circuit, SparsePauliOp("X"), options=MeasurementOptions(shots=1))
    with pytest.raises(ConfigError, match="Hermitian"):
        measure_observable(circuit, SparsePauliOp.from_list([("X", 1j)]))
    with pytest.raises(ConfigError, match="max_terms"):
        measure_observable(
            circuit,
            SparsePauliOp.from_list([("X", 1), ("Z", 1)]),
            options=MeasurementOptions(max_terms=1),
        )
    with pytest.raises(ConfigError, match="matching"):
        measure_observable(QuantumCircuit(2), constant)
    circuit.measure_all()
    with pytest.raises(ConfigError, match="unmeasured"):
        measure_observable(circuit, constant)


def test_incorrect_provider_diagonalization_is_rejected(monkeypatch):
    """A compiler regression cannot silently label X measurements as Z outcomes."""
    from types import SimpleNamespace

    from qiskit.quantum_info import Clifford, StabilizerState

    monkeypatch.setattr(
        StabilizerState,
        "from_stabilizer_list",
        lambda *args, **kwargs: SimpleNamespace(clifford=Clifford(QuantumCircuit(1))),
    )
    with pytest.raises(ConfigError, match="synthesis"):
        measurement_groups(SparsePauliOp("X"), MeasurementOptions(grouping="commuting"))


@pytest.mark.parametrize("grouping", ["qwc", "commuting", "none"])
def test_group_preview_counts_only_nonconstant_terms(grouping):
    """Preview excludes zero and identity terms before assigning compatible measurements."""
    from chemrefine.engines.qiskit.experiments.measurement import measurement_group_count

    terms = {"XX": 0.7, "YY": 0.4, "ZZ": 1.0, "ZI": 0.2, "IZ": -0.3, "II": 0.5, "XZ": 0.0}
    options = MeasurementOptions(grouping=grouping)
    operator = SparsePauliOp.from_list(list(terms.items()))
    assert measurement_group_count(terms, options) == len(measurement_groups(operator, options)[1])
    assert measurement_group_count({"II": 1.0}, options) == 0


def test_group_preview_checks_term_and_memory_limits():
    from chemrefine.engines.qiskit.experiments.measurement import measurement_group_count

    terms = {f"{index:08b}".translate(str.maketrans("01", "IX")): 1.0 for index in range(256)}
    with pytest.raises(ConfigError, match="max_terms"):
        measurement_group_count(terms, MeasurementOptions(max_terms=64))
    with pytest.raises(ConfigError, match="max_memory_mb"):
        measurement_group_count(terms, MeasurementOptions(max_memory_mb=1))


@pytest.mark.parametrize(
    ("max_jobs", "max_shots", "reason"),
    [(3, 256, "max_jobs"), (4, 255, "max_nominal_shots")],
)
def test_runtime_budget_covers_all_groups_before_opening_provider(
    monkeypatch, max_jobs, max_shots, reason
):
    """Two incompatible terms need four calls, with all pilots inside the shot budget."""
    from chemrefine.engines.qiskit.experiments.measurement import check_measurement_budget
    from chemrefine.engines.qiskit.registry import SAMPLERS

    def fail(*args, **kwargs):
        pytest.fail("acquisition must be refused before opening a Runtime resource")

    monkeypatch.setattr(SAMPLERS, "build", fail)
    circuit = QuantumCircuit(1)
    sampler = ComponentSelection(
        name="ibm_runtime",
        options={
            "fake_backend": "FakeManilaV2",
            "max_jobs": max_jobs,
            "max_nominal_shots": max_shots,
        },
    )
    controls = MeasurementOptions(shots=256, pilot_shots=8)
    check_measurement_budget(0, controls, sampler)
    with pytest.raises(ConfigError, match=reason):
        measure_observable(
            circuit,
            SparsePauliOp.from_list([("X", 0.1), ("Z", 0.2)]),
            options=controls,
            sampler=sampler,
        )


def test_runtime_exact_measurement_budget_completes_with_local_fake_provider(tmp_path):
    """The preflight limit includes pilots and production, exactly once per group."""
    pytest.importorskip("qiskit_ibm_runtime")
    from chemrefine.engines.qiskit.components.journal import read_journal

    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    sampler = ComponentSelection(
        name="ibm_runtime",
        options={
            "fake_backend": "FakeManilaV2",
            "seed_simulator": 7,
            "seed_transpiler": 7,
            "journal_dir": str(tmp_path),
            "max_jobs": 4,
            "max_nominal_shots": 256,
        },
    )
    report = measure_observable(
        circuit,
        SparsePauliOp.from_list([("XX", 1.0), ("ZZ", 1.0)]),
        sampler=sampler,
        options=MeasurementOptions(grouping="qwc", shots=256, pilot_shots=16),
    )
    assert len(report["groups"]) == 2
    assert np.isfinite(report["expectation"]) and np.isfinite(report["standard_error"])
    records = read_journal(tmp_path)
    assert len(records) == 4 and all(record.state == "completed" for record in records)
    assert sum(record.summary.nominal_shots for record in records) == report["shots"] == 256
