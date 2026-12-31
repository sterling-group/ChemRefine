"""One logical qubit on Runtime shares sampled Pauli values within a bound state."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from chemrefine.engines.qiskit.components.runtime import RuntimePrimitive
from chemrefine.engines.qiskit.context import SolverComponents
from chemrefine.engines.qiskit.solvers.spectral_math import ExpectationSession
from chemrefine.errors import ConfigError
from chemrefine.hardware_access import allow_hardware

pytest.importorskip("qiskit")
from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager


def _response(payload):
    """Return the compatible PUB result shape without instantiating a service."""
    return [SimpleNamespace(data=SimpleNamespace(evs=payload))]


def test_linear_moments_follow_logical_layout_and_are_state_local():
    """Complex coefficients including tiny values use the same sampled logical axes."""
    circuit = QuantumCircuit(1)
    circuit.ry(0.79, 0)
    circuit.rz(-0.26, 0)
    device = Mock(spec=RuntimePrimitive)
    device.run.side_effect = StatevectorEstimator().run
    manager = generate_preset_pass_manager(
        optimization_level=0, basis_gates=["u", "cx"], initial_layout=[3]
    )
    components = SolverComponents(estimator=device, transpiler=manager)
    session = ExpectationSession(None, components, circuit, 2, 4)
    assert session.mapped(SparsePauliOp("I", 2 + 4j)) == 2 + 4j
    assert session.mapped(SparsePauliOp("X", 0)) == 0
    assert session.measurements == 0 and not device.run.called
    op = SparsePauliOp.from_list([("I", 1j), ("Z", -0.2 + 0.3j), ("X", 0.8)])
    expected = Statevector.from_instruction(circuit).expectation_value(op)
    assert session.mapped(op) == pytest.approx(expected)
    ((pubs,), _) = device.run.call_args
    [(physical, axes)] = pubs
    assert physical.num_qubits == 4
    assert [axis.to_list() for axis in axes] == [[("XIII", 1.0)], [("ZIII", 1.0)]]
    assert session.mapped(-2j * op) == pytest.approx(-2j * expected)
    assert session.measurements == 1
    tiny = SparsePauliOp("Y", 1.3e-10 + 3e-12j)
    assert session.mapped(tiny) == pytest.approx(
        Statevector.from_instruction(circuit).expectation_value(tiny), rel=0, abs=1e-21
    )
    assert device.run.call_count == session.measurements == 2
    # A new session with a different preparation must request its own Z value.
    other = ExpectationSession(None, components, QuantumCircuit(1), 1, 4)
    assert other.mapped(SparsePauliOp("Z")) == pytest.approx(1)
    assert device.run.call_count == 3 and other.measurements == 1


def test_reuse_preserves_budgets_and_single_qubit_scope():
    """Constants and known axes cost zero. Wider Runtime inputs retain scalar semantics."""
    device = Mock(spec=RuntimePrimitive)
    device.run.return_value.result.return_value = _response([0.52])
    components = SolverComponents(estimator=device)
    session = ExpectationSession(None, components, QuantumCircuit(1), 1, 1)
    assert session.mapped(SparsePauliOp("Z")) == 0.52
    assert session.mapped(SparsePauliOp("Z", -1)) == -0.52
    with pytest.raises(ConfigError, match="max_measurements"):
        session.mapped(SparsePauliOp("X"))
    with pytest.raises(ConfigError, match="max_pauli_terms"):
        session.mapped(SparsePauliOp.from_list([("X", 1), ("Z", 1)]))
    with pytest.raises(ConfigError, match="logical qubit"):
        session.mapped(SparsePauliOp("ZZ"))
    assert session.measurements == 1 and device.run.call_count == 1
    wider = ExpectationSession(None, components, QuantumCircuit(2), 2, 1)
    device.run.return_value.result.side_effect = [_response(0.2), _response(0.25)]
    assert wider.mapped(SparsePauliOp("ZZ")) == 0.2
    assert wider.mapped(SparsePauliOp("ZZ")) == 0.25
    assert wider.measurements == 2


@pytest.mark.parametrize("payload", [[], _response(0.1), _response([np.nan]), _response([1j])])
def test_runtime_moments_refuse_malformed_vectors(payload):
    """An invalid axis batch cannot populate the session's cache."""
    device = Mock(spec=RuntimePrimitive)
    device.run.return_value.result.return_value = payload
    session = ExpectationSession(None, SolverComponents(estimator=device), QuantumCircuit(1), 2, 4)
    with pytest.raises(ConfigError, match=r"result count|Pauli expectations"):
        session.mapped(SparsePauliOp("Y"))


@pytest.mark.filterwarnings("ignore:.*:DeprecationWarning:qiskit.*")
@pytest.mark.filterwarnings("ignore:.*:scipy.sparse.SparseEfficiencyWarning")
def test_tapered_h2_qeom_reuses_pauli_axes_on_fake_runtime(tmp_path, monkeypatch):
    """A single measured state respects strict response and sector algebra with finite shots."""
    sdk = pytest.importorskip("qiskit_ibm_runtime")
    for name in ("qiskit_algorithms", "qiskit_nature", "qiskit_aer", "qiskit_mitigation"):
        pytest.importorskip(name)
    from chemrefine.engines.qiskit.components.journal import read_journal
    from chemrefine.engines.qiskit.integrals import load_integrals
    from chemrefine.engines.qiskit.problem import prepare_problem
    from chemrefine.engines.qiskit.workflow import run_problem

    monkeypatch.setattr(sdk.QiskitRuntimeService, "__init__", Mock(side_effect=AssertionError))
    path = Path(__file__).resolve().parents[1] / "examples/tutorials/qiskit_sp/h2_mo.json"
    settings = {
        "algorithm": {
            "name": "qeom",
            "options": {"excitation_ranks": [2], "target_root": 1, "max_measurements": 2},
        },
        "mapper": {"name": "z2_tapered", "options": {"base_mapper": "jordan_wigner"}},
        "ansatz": {"name": "ucc", "options": {"excitations": [[[0, 2], [1, 3]]]}},
        "optimizer": {
            "name": "spsa",
            "options": {"maxiter": 1, "learning_rate": 0.2, "perturbation": 0.12, "seed": 4},
        },
        "estimator": {
            "name": "ibm_runtime",
            "options": {
                "fake_backend": "FakeManilaV2",
                "initial_layout": [3],
                "default_shots": 512,
                "seed_transpiler": 7,
                "seed_simulator": 7,
                "max_jobs": 4,
                "max_nominal_shots": 3072,
                "journal_dir": str(tmp_path),
            },
        },
    }
    with allow_hardware(None):
        result = run_problem(prepare_problem(load_integrals(path)), options=settings)
    diagnostics = result.metadata["solver"]
    assert diagnostics["post_optimization_measurements"] == 2
    assert diagnostics["root_sectors"][1]["ParticleNumber"] == pytest.approx(2)
    assert np.isfinite(result.energy_hartree)
    records = read_journal(tmp_path)
    assert len(records) == 4 and all(j.state == "completed" for j in records)
    assert sum(j.summary.nominal_shots for j in records) == 3072
