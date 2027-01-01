"""Local Runtime estimator execution, including SDK and synthetic response checks."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from chemrefine.engines.qiskit.components import estimator_execution
from chemrefine.engines.qiskit.components.estimator_execution import run_estimation
from chemrefine.engines.qiskit.components.journal import read_journal
from chemrefine.engines.qiskit.components.runtime_options import RuntimeEstimatorOptions
from chemrefine.engines.qiskit.context import EstimatorResource
from chemrefine.errors import ConfigError
from chemrefine.hardware_access import allow_hardware

pytest.importorskip("qiskit")
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

_LABELS = ("IZ", "ZI", "ZZ", "XX")


def _options(**changes):
    return RuntimeEstimatorOptions.model_validate(
        {"fake_backend": "FakeManilaV2", "default_shots": 512, "max_jobs": 1, **changes}
    )


def _circuit():
    """Keep the two Z moments distinct so an axis swap fails the numerical test."""
    circuit = QuantumCircuit(2)
    circuit.ry(0.7, 0)
    circuit.cx(0, 1)
    circuit.x(0)
    return circuit


@pytest.fixture(autouse=True)
def offline_only(monkeypatch):
    """Never grant a hardware submission, even from an inherited worker environment."""
    monkeypatch.delenv("CHEMREFINE_WORKER_HARDWARE_TARGET", raising=False)
    with allow_hardware(None):
        yield


@pytest.mark.parametrize("trex,zne", [(False, False), (True, False), (False, True), (True, True)])
def test_one_fake_estimator_job_shares_bases_and_calibration(tmp_path, monkeypatch, trex, zne):
    """Validate moments after routing, actual expansion, and the one-PUB journal budget."""
    sdk = pytest.importorskip("qiskit_ibm_runtime")
    pytest.importorskip("qiskit_aer")
    pytest.importorskip("qiskit_mitigation")
    monkeypatch.setattr(
        sdk.QiskitRuntimeService, "__init__", lambda *a, **kw: pytest.fail("service opened")
    )
    shots = 1024
    options = _options(
        default_shots=shots,
        journal_dir=str(tmp_path),
        seed_simulator=7,
        seed_transpiler=7,
        initial_layout=[3, 4],
        max_nominal_shots=4 * shots,
        trex=trex,
        zne={"enable": zne},
        twirling={
            "enable_gates": False,
            "enable_measure": trex,
            "num_randomizations": 8,
            "shots_per_randomization": shots // 8,
        }
        if zne
        else {},
    )
    result = run_estimation(_circuit(), _LABELS, options, device="cpu")
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["trex"] is trex and result["zne"] is zne
    assert result["provider_backend"] == "fake_manila"
    assert result["measurement_bases"] == 2
    assert result["noise_factors"] == ([1, 3, 5] if zne else [])
    assert result["shots_per_basis"] == shots
    assert result["twirling_randomizations"] == ((8 if zne else 32) if trex else 1)
    assert result["calibration_shots"] == (shots if trex else 0)
    assert result["shots"] == shots * (2 * (3 if zne else 1) + int(trex))
    iz, zi, zz, xx = result["moments"]
    assert iz < -0.4 and zi > 0.4 and zz < -0.6 and xx > 0.25
    assert len(result["term_stds"]) == 4 and min(result["term_stds"]) >= 0
    (record,) = read_journal(tmp_path)
    assert record.state == "completed" and record.summary.pub_count == 1
    assert record.summary.nominal_shots == result["nominal_shots"] == 4 * shots
    assert result["provider_job_ids"] == [record.job_id]


@pytest.mark.parametrize(
    ("labels", "settings", "reason"),
    [
        ((), {}, "distinct"),
        (("IZ", "IZ"), {}, "distinct"),
        (("XI", "II"), {}, "nonidentity"),
        (("IZ", "ZZX"), {}, "matching"),
        (("AA",), {}, "Pauli"),
        (_LABELS, {"default_shots": None}, "default_shots"),
        (_LABELS, {"implementation": "legacy_v2"}, "executor"),
        (_LABELS, {"zne": {"enable": True, "noise_factors": [1, 3]}}, "linear"),
        (_LABELS, {"max_nominal_shots": 2047}, "max_nominal_shots"),
        (
            _LABELS,
            {"trex": True, "twirling": {"num_randomizations": 4, "shots_per_randomization": 256}},
            "exactly divide",
        ),
    ],
)
def test_invalid_requests_never_open_a_provider(monkeypatch, labels, settings, reason):
    monkeypatch.setattr(
        estimator_execution, "build_runtime_resource", Mock(side_effect=AssertionError)
    )
    with pytest.raises(ConfigError, match=reason):
        run_estimation(_circuit(), labels, _options(**settings), device="cpu")


@pytest.mark.parametrize("invalid", ["unbound", "measured", "nonfinite"])
def test_invalid_preparations_never_open_a_provider(monkeypatch, invalid):
    circuit = _circuit()
    if invalid == "measured":
        circuit.measure_all()
    else:
        circuit.ry(Parameter("phi") if invalid == "unbound" else np.nan, 0)
    monkeypatch.setattr(
        estimator_execution, "build_runtime_resource", Mock(side_effect=AssertionError)
    )
    with pytest.raises(ConfigError, match="circuit"):
        run_estimation(circuit, _LABELS, _options(), device="cpu")


@pytest.fixture
def synthetic(monkeypatch):
    """Represent the serialized executor v2 inputs and decoded result, with no transport."""
    item = {"shape": [8, 2]}
    program = {"shots": 64, "items": [item, item, item, {"shape": [8]}]}
    backend = SimpleNamespace(name="fake_manila")
    job = SimpleNamespace(inputs={"quantum_program": program}, backend=lambda: backend)
    flags = {
        "measure_mitigation": True,
        "zne_mitigation": True,
        "pec_mitigation": False,
        "zne": {"amplifier": "gate_folding", "noise_factors": [1, 3, 5]},
    }
    twirl = {"enable_gates": False, "enable_measure": True}
    metadata = {"options": {"resilience": flags, "twirling": twirl}, "shots": 512}
    data = SimpleNamespace(
        evs=np.array([-0.75, 0.8, -1.02, 0.65]),
        stds=np.array([0.02, 0.015, 0.003, 0.07]),
        evs_noise_factors=np.zeros((4, 3)),
    )
    selected = ["linear"] * 4
    pub = SimpleNamespace(data=data, metadata={"resilience": {"zne": {"extrapolators": selected}}})

    class Results(list):
        """One SDK-shaped PUB result with separate execution metadata."""

    result = Results([pub])
    result.metadata = {"jobs": [metadata]}
    batch = SimpleNamespace(jobs=[job], job_ids=["fixture-id"], result=lambda: result)
    estimator = SimpleNamespace(backend=backend, run=Mock(return_value=batch))
    resource = EstimatorResource(
        estimator, close=Mock(), transpiler=SimpleNamespace(run=lambda c: c)
    )
    monkeypatch.setattr(estimator_execution, "build_runtime_resource", Mock(return_value=resource))
    return SimpleNamespace(
        resource=resource,
        flags=flags,
        twirl=twirl,
        fit=selected,
        data=data,
        program=program,
        batch=batch,
        options=_options(
            trex=True,
            zne={"enable": True},
            twirling={"num_randomizations": 8, "shots_per_randomization": 64},
        ),
    )


def test_serialized_executor_inputs_recover_exact_shots_without_clipping(synthetic):
    result = run_estimation(_circuit(), _LABELS, synthetic.options, device="cpu")
    assert result["shots"] == 7 * 512
    assert result["moments"][2] == -1.02
    assert result["provider_job_ids"] == ["fixture-id"]
    ((pubs,), _) = synthetic.resource.estimator.run.call_args
    assert len(pubs) == 1 and len(pubs[0][1]) == len(_LABELS)
    synthetic.resource.close.assert_called_once_with()


@pytest.mark.parametrize(
    ("corrupt", "reason"),
    [
        (lambda s: s.flags.update(measure_mitigation=False), "mitigation"),
        (lambda s: s.twirl.update(enable_measure=False), "twirling"),
        (lambda s: s.fit.clear(), "gate-folding"),
        (lambda s: s.flags["zne"].update(noise_factors=[1, 2, 3]), "gate-folding"),
        (lambda s: s.program.update(shots=63), "shots per randomization"),
        (lambda s: s.program["items"].pop(), "dimensions"),
        (lambda s: s.program["items"][0].update(shape=[4, 4]), "dimensions"),
        (lambda s: s.batch.job_ids.clear(), "incomplete"),
        (lambda s: s.batch.jobs.clear(), "incomplete"),
        (lambda s: setattr(s.batch, "job_ids", [""]), "invalid job"),
        (lambda s: setattr(s.data, "evs", [np.nan] * 4), "moments"),
        (lambda s: setattr(s.data, "evs", [[0.1] * 4]), "moments"),
        (lambda s: setattr(s.data, "evs_noise_factors", np.zeros((3, 4))), "noise-factor"),
        (lambda s: setattr(s.data, "stds", [-1] * 4), "negative"),
        (lambda s: setattr(s.data, "stds", [np.inf] * 4), "standard errors"),
    ],
)
def test_malformed_results_never_trigger_unmitigated_resubmission(synthetic, corrupt, reason):
    corrupt(synthetic)
    with pytest.raises(ConfigError, match=reason):
        run_estimation(_circuit(), _LABELS, synthetic.options, device="cpu")
    synthetic.resource.close.assert_called_once_with()
    synthetic.resource.estimator.run.assert_called_once()


@pytest.mark.parametrize("missing", ["compiler", "foldable_gate"])
def test_compilation_must_support_the_requested_execution(synthetic, missing):
    if missing == "compiler":
        synthetic.resource.transpiler = None
    with pytest.raises(ConfigError, match=r"transpiler|two-qubit"):
        run_estimation(QuantumCircuit(2), _LABELS, synthetic.options, device="cpu")
    synthetic.resource.estimator.run.assert_not_called()
    synthetic.resource.close.assert_called_once_with()


def test_executor_program_round_trip_offline():
    """Check both wire and decoded job inputs with the IBM SDK's local converters."""
    pytest.importorskip("qiskit_ibm_runtime")
    pytest.importorskip("qiskit_mitigation")
    from qiskit import transpile
    from qiskit_ibm_runtime.executor_estimator.prepare import prepare
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2
    from qiskit_ibm_runtime.json import RuntimeDecoder
    from qiskit_ibm_runtime.options_models.estimator import EstimatorOptions
    from qiskit_ibm_runtime.quantum_program.params_converters import (
        QUANTUM_PROGRAM_PARAMS_CONVERTERS,
    )

    from chemrefine.engines.qiskit.components.runtime import sdk_options

    backend = FakeManilaV2()
    circuit = transpile(_circuit(), backend, initial_layout=[3, 4], optimization_level=1)
    runtime = estimator_execution.normalize_estimator(
        _options(default_shots=1152, trex=True, zne={"enable": True})
    )
    program, settings = prepare(
        [(circuit, ["IZIII", "ZIIII", "ZZIII", "XXIII"])],
        EstimatorOptions(**sdk_options(runtime)),
        None,
        add_tags=False,
        backend=backend,
    )
    converter = QUANTUM_PROGRAM_PARAMS_CONVERTERS["v2.0"]
    payload = converter.encoder(program, settings).model_dump(mode="json")
    envelope = json.dumps({"program": {"id": "executor"}, "params": payload})
    decoded = json.loads(envelope, cls=RuntimeDecoder)["params"]
    for inputs in (program, payload, decoded):
        assert estimator_execution._check_program(inputs, 2, 3, True, 1152) == (8064, 32)
