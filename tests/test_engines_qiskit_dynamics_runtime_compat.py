"""Runtime executor precision metadata and local gradient-based trajectory regression."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from chemrefine.engines.qiskit.artifacts.bundles import read_bundle
from chemrefine.engines.qiskit.components.journal import read_journal
from chemrefine.engines.qiskit.components.runtime import RuntimeBatchJob
from chemrefine.engines.qiskit.experiment import run_experiment
from chemrefine.hardware_access import allow_hardware


def test_runtime_precision_stays_with_its_own_publications():
    """Respect PUB overrides and missing metadata, including custom result objects."""
    pytest.importorskip("qiskit")
    from qiskit.primitives.containers import PrimitiveResult

    def job(name, result):
        return SimpleNamespace(job_id=lambda: name, result=lambda: result)

    chunk = PrimitiveResult(
        [SimpleNamespace(metadata={}), SimpleNamespace(metadata={"target_precision": 0.03})],
        metadata={"target_precision": 0.01},
    )
    shots = PrimitiveResult(
        [SimpleNamespace(metadata={}), object()], metadata={"target_precision": None, "shots": 512}
    )
    other = PrimitiveResult([SimpleNamespace(metadata={"existing": 7})], metadata={})
    custom = [SimpleNamespace(metadata={})]
    result = RuntimeBatchJob(
        [job("a", chunk), job("b", shots), job("c", other), job("d", custom)]
    ).result()
    assert result[0].metadata == {"target_precision": 0.01}
    assert result[1].metadata == {"target_precision": 0.03}
    assert result[2].metadata == {"target_precision": None}
    assert result[3] is shots[1]
    assert result[4].metadata == {"existing": 7}
    assert result[5].metadata == {}
    assert result.metadata["jobs"] == [chunk.metadata, shots.metadata, {}, None]
    assert result.metadata["provider_job_ids"] == ("a", "b", "c", "d")


def test_fake_executor_varqite_uses_the_requested_shot_budget(tmp_path, monkeypatch):
    """A one-parameter gradient and QGT run without changing precision or adding requests."""
    sdk = pytest.importorskip("qiskit_ibm_runtime")
    pytest.importorskip("qiskit_mitigation")
    pytest.importorskip("qiskit_aer")
    pytest.importorskip("qiskit_algorithms")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(
        sdk.QiskitRuntimeService, "__init__", lambda *a, **kw: pytest.fail("opened IBM service")
    )
    root = Path(__file__).resolve().parents[1] / "examples/tutorials/qiskit_experiment"
    settings = {
        "circuit_path": str(root / "ry.qpy"),
        "observable": {"Z": 1.0},
        "initial_parameters": [np.pi / 2],
        "dynamics": {"method": "varqite", "time": 0.1, "steps": 1, "integrator": "euler"},
        "estimator": {
            "name": "ibm_runtime",
            "options": {
                "implementation": "executor",
                "fake_backend": "FakeManilaV2",
                "seed_transpiler": 7,
                "seed_simulator": 7,
                "journal_dir": str(tmp_path / "journal"),
                "default_shots": 512,
                "max_jobs": 5,
                "max_pubs_per_job": 2,
                "max_parameter_sets": 2,
                "max_nominal_shots": 3072,
                "resilience_level": 0,
                "trex": False,
                "zne": {"enable": False},
                "twirling": {"enable_measure": False, "enable_gates": False},
            },
        },
    }
    with allow_hardware(None):
        path = run_experiment(
            {"experiment": {"name": "variational_dynamics", "options": settings}},
            tmp_path / "artifact.json",
        )
    result = read_bundle(path)
    assert result.metadata["publications"] == 6
    assert result.arrays["times"] == pytest.approx([0.0, 0.1])
    assert result.arrays["parameters"][-1, 0] == pytest.approx(np.pi / 2 + 0.2, abs=0.1)
    assert result.arrays["expectations"][-1, 0] < result.arrays["expectations"][0, 0]
    records = read_journal(tmp_path / "journal")
    assert len(records) == 5
    assert all(j.state == "completed" and j.summary.backend == "fake_manila" for j in records)
    assert sorted(j.summary.nominal_shots for j in records) == [512, 512, 512, 512, 1024]


def test_direct_estimator_grant_follows_only_its_active_invocation(monkeypatch):
    """SDK worker threads retain scope and expiry without any real service or hardware."""
    from concurrent.futures import ThreadPoolExecutor

    pytest.importorskip("qiskit")
    from qiskit import QuantumCircuit

    from chemrefine.engines.qiskit.components.primitives import logical_estimator
    from chemrefine.engines.qiskit.context import EstimatorResource
    from chemrefine.errors import ConfigError
    from chemrefine.hardware_access import require_hardware

    monkeypatch.delenv("CHEMREFINE_WORKER_HARDWARE_TARGET", raising=False)
    monkeypatch.delenv("CHEMREFINE_PROVIDER_JOURNAL_DIR", raising=False)
    target = "mock_device"

    def checked(pubs):
        require_hardware(target, worker=True)
        return len(pubs)

    resource = EstimatorResource(SimpleNamespace(run=checked))
    request = [(QuantumCircuit(1), "Z")]
    with ThreadPoolExecutor(max_workers=1) as pool:
        unapproved = logical_estimator(resource, max_publications=10)
        with allow_hardware(target):
            wrapped = logical_estimator(resource, max_publications=10)
            assert pool.submit(wrapped.run, request).result() == 1
            with pytest.raises(ConfigError, match="disabled"):
                pool.submit(unapproved.run, request).result()
            with allow_hardware(None), pytest.raises(ConfigError, match="disabled"):
                wrapped.run(request)
            with allow_hardware("unrelated"), pytest.raises(ConfigError, match="disabled"):
                wrapped.run(request)
            # The callback must never authorize another call on the same pooled thread.
            with pytest.raises(ConfigError, match="disabled"):
                pool.submit(checked, request).result()
        with pytest.raises(ConfigError, match="disabled"):
            pool.submit(wrapped.run, request).result()
