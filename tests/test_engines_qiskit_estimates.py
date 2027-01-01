"""Read-only Qiskit previews and device commands. No IBM service or account is opened."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from chemrefine import pipeline
from chemrefine.cli import app
from chemrefine.config import Config, MinSample, StepConfig, load_config
from chemrefine.engines.qiskit import estimates, hardware
from chemrefine.errors import ConfigError
from chemrefine.state import PipelineState

_TUTORIAL = Path(__file__).resolve().parents[1] / "examples/tutorials/qiskit_hardware"
_SHOTS = {"shots": 128, "pilot_shots": 8, "grouping": "qwc"}


@pytest.fixture(autouse=True)
def discovery(monkeypatch):
    """Fail any unexpected attempt to access account storage or open a provider service."""
    query = Mock(side_effect=AssertionError("unexpected hardware discovery"))
    monkeypatch.setattr(hardware, "list_devices", query)
    return query


def _runtime(**options):
    return {"name": "ibm_runtime", "options": options}


def _step(index, operation=None, **options):
    return StepConfig(step=index, engine="qiskit", operation=operation, options=options)


def _measurement(index, observable, sampler, source=None):
    settings = {"observable": observable, "measurement": _SHOTS, "sampler": sampler}
    if source is None:
        settings["circuit_path"] = "provided.qpy"
    return _step(
        index,
        "properties",
        source=source,
        algorithm={"name": "pauli_measurement", "options": settings},
    )


def _workflow(tmp_path, *steps, count=3):
    """Use an isolated output path so estimates cannot inherit an existing benchmark."""
    path = tmp_path / "input.yaml"
    (tmp_path / "seed.xyz").write_text("1\nH\nH 0 0 0\n" * count)
    path.write_text(
        json.dumps(
            {
                "input": "seed.xyz",
                "output_dir": "outputs",
                "steps": [s.model_dump(mode="json") for s in steps],
            }
        )
    )
    return path


def _cli(*args):
    reply = CliRunner().invoke(app, ["qiskit", *map(str, args)])
    assert reply.exit_code == 0, (reply.output, reply.exception)
    return reply.output


def test_estimate_primitives_and_unknown_work_without_provisioning(
    tmp_path, discovery, monkeypatch
):
    """Count only consumed Runtime providers, including a fidelity optimizer's sampler."""
    monkeypatch.setattr(pipeline, "preflight_backends", lambda *a, **kw: pytest.fail("provisioned"))
    remote = _runtime(
        backend_name="ibm_test", account_name="private-account", instance="private-crn"
    )
    exact = _step(1, estimator=remote)
    vqe = _step(
        2,
        "sp",
        algorithm="vqe",
        estimator=remote,
        optimizer="qnspsa",
        sampler=_runtime(fake_backend="FakeManilaV2"),
    )
    path = _workflow(tmp_path, exact, vqe)
    text = _cli("estimate", path)
    assert "Allocation not queried" in text and "No jobs submitted" in text
    assert "unknown" in text and "FakeManilaV2" in text and "ibm_test" in text
    encoded = _cli("estimate", path, "--json")
    for output in (text, encoded):
        assert "private-account" not in output and "private-crn" not in output
    result = json.loads(encoded)
    first, second = result["rows"]
    assert first["operation"] == "sp" and first["method"] == "exact"
    assert first["workers"] == 3 and first["providers"] == []
    assert first["circuits"] == first["nominal_shots"] == 0
    assert second["hardware"] and second["runtime_jobs"] is None
    assert [(p["primitive"], p["placement"]) for p in second["providers"]] == [
        ("estimator", "hardware"),
        ("sampler", "fake"),
    ]
    assert all(value is None for value in result["hardware"].values())
    assert result["usage"] is None
    assert not (tmp_path / "outputs").exists()
    discovery.assert_not_called()


def test_fresh_work_totals_exclude_fake_local_and_retrieved_jobs(tmp_path):
    """A standalone measurement runs once, even with multiple input structures."""
    remote = _runtime(backend_name="ibm_test", max_jobs=4, max_nominal_shots=128)
    path = _workflow(
        tmp_path,
        _measurement(1, {"XX": 1, "ZZ": 1}, remote),
        _measurement(2, {"ZI": 1, "ZZ": 2}, remote),
        _measurement(3, {"II": 1, "XX": 0}, remote),
        _measurement(4, {"XX": 1}, _runtime(fake_backend="FakeManilaV2")),
        _measurement(
            5, {"XX": 1}, _runtime(backend_name="ibm_test", retrieve_job_ids=["saved-1", "saved-2"])
        ),
        _step(
            6,
            "resources",
            algorithm={
                "name": "pauli_resources",
                "options": {"hamiltonian": {"X": 1}, "budget": {"energy_error_hartree": 0.1}},
            },
        ),
        _step(7, "dynamics", algorithm="lattice_dynamics"),
    )
    output = _cli("estimate", path, "--json")
    assert "saved-1" not in output and "saved-2" not in output
    result = json.loads(output)
    assert all(row["workers"] == 1 for row in result["rows"])
    first, second, identity, fake, replay, resources, lattice = result["rows"]
    assert (first["circuits"], second["circuits"], identity["circuits"]) == (2, 1, 0)
    assert identity["runtime_jobs"] == identity["nominal_shots"] == 0
    assert fake["runtime_jobs"] == 2 and not fake["hardware"]
    assert replay["providers"][0]["placement"] == "retrieve"
    assert replay["runtime_jobs"] == 0 and not replay["hardware"]
    assert resources["circuits"] == resources["nominal_shots"] == 0
    assert lattice["circuits"] is None
    assert result["hardware"] == {
        "circuits": 3,
        "circuit_executions": 6,
        "runtime_jobs": 6,
        "nominal_shots": 256,
    }


def test_linked_reports_respect_survivor_bound_and_source_availability(tmp_path):
    """A pending solve leaves the Hamiltonian width and number of groups unknown."""
    solve = _step(1, algorithm="vqe").model_copy(
        update={"sample": MinSample(method="min", count=2)}
    )
    remote = _runtime(backend_name="ibm_test")
    shadow = _step(
        4,
        "properties",
        source={"step": 1},
        algorithm={
            "name": "fermionic_shadows",
            "options": {
                "shadows": {"num_particles": 1, "num_settings": 5, "shots_per_setting": 7},
                "sampler": remote,
            },
        },
    )
    path = _workflow(
        tmp_path,
        solve,
        _measurement(2, {"Z": 1}, remote, source="previous"),
        _measurement(3, "hamiltonian", remote, source={"step": 1}),
        shadow,
    )
    first, manual, automatic, shadows = estimates.estimate_work(load_config(path))["rows"]
    assert first["workers"] == 3 and manual["workers"] == 2
    assert manual["circuits"] == 2 and manual["runtime_jobs"] == 4
    assert automatic["circuits"] is None and automatic["runtime_jobs"] is None
    assert automatic["nominal_shots"] == 256
    assert shadows["circuits"] == shadows["runtime_jobs"] == 10
    assert shadows["nominal_shots"] == 70


def test_unknown_seed_or_other_engine_never_fabricates_a_job_count(tmp_path, monkeypatch):
    """Estimating from CSV must not create seed files or provision chemistry."""
    monkeypatch.setattr(pipeline, "bootstrap", lambda *a: pytest.fail("converted CSV"))
    csv = tmp_path / "seed.csv"
    csv.write_text("smiles\nO\n")
    report = _measurement(2, {"Z": 1}, _runtime(backend_name="ibm_test"), source="previous")
    cfg = Config(input=csv, steps=[_step(1, algorithm="vqe"), report], output_dir=tmp_path / "out")
    planned = estimates.estimate_work(cfg)
    assert planned["rows"][1]["workers"] is None
    assert planned["rows"][1]["runtime_jobs"] is None
    assert planned["hardware"]["nominal_shots"] is None and not cfg.output_dir.exists()
    other = Config(steps=[StepConfig(step=1, engine="orca"), _step(2)])
    result = estimates.estimate_work(other)
    assert len(result["rows"]) == 1 and result["rows"][0]["workers"] is None


def test_estimate_stops_when_a_verified_filter_has_no_survivors(tmp_path, monkeypatch):
    path = _workflow(tmp_path, _step(1), _step(2))
    inspected = Mock(return_value=(SimpleNamespace(row_inputs={}), PipelineState()))
    monkeypatch.setattr(estimates, "inspect_step", inspected)
    result = estimates.estimate_work(load_config(path))
    assert len(result["rows"]) == 1 and result["rows"][0]["cache"] == "verified"
    inspected.assert_called_once()


def test_cached_h2_estimate_reads_a_verified_solve_without_submitting_hardware(
    tmp_path, monkeypatch
):
    """Run only exact and ideal VQE, then preview a linked measurement using the saved circuit."""
    pytest.importorskip("qiskit_nature")
    pytest.importorskip("qiskit_algorithms")
    offline = load_config(_TUTORIAL / "input.yaml")
    steps = offline.steps[:2]
    assert [s.name for s in steps] == ["exact", "vqe"]
    assert all(not estimates.runtime_controls(s) for s in steps)
    for step in steps:
        step.options["backend_python"] = sys.executable
    offline = offline.model_copy(update={"steps": steps, "output_dir": tmp_path / "outputs"})
    outcomes = pipeline.run(offline)
    assert outcomes[-1].state.structures[0].energy_hartree == pytest.approx(-1.137306, abs=1e-6)

    def forbidden(*args, **kwargs):
        pytest.fail("estimating a QPU request must not run, submit or provision")

    monkeypatch.setattr(pipeline, "run", forbidden)
    monkeypatch.setattr(pipeline, "preflight_backends", forbidden)
    monkeypatch.setattr("chemrefine.engines._execution.run_batch", forbidden)
    preview = load_config(_TUTORIAL / "hardware.yaml").model_copy(
        update={"output_dir": offline.output_dir}
    )
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}
    result = estimates.estimate_work(preview)
    # The two intermediate measurements have not executed. Both leave the source intact.
    assert [r["cache"] for r in result["rows"]] == [
        "verified",
        "verified",
        "missing",
        "missing",
        "missing",
    ]
    assert [r["circuits"] for r in result["rows"][2:]] == [2, 2, 2]
    assert result["hardware"] == {
        "circuits": 2,
        "circuit_executions": 4,
        "runtime_jobs": 4,
        "nominal_shots": 8192,
    }
    assert {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")} == before
    checkpoint = next(offline.step_dir(steps[1]).glob("0/*.circuit.json"))
    checkpoint.unlink()
    stale = estimates.estimate_work(preview)
    assert stale["rows"][1]["cache"] == "unusable"
    assert stale["hardware"]["runtime_jobs"] is None


def _devices(*, fake=False, remaining=0):
    return {
        "mode": "fake" if fake else "hardware",
        "backends": [
            {
                "name": "fake_manila" if fake else "ibm_test",
                "num_qubits": 5,
                "status": "active",
                "operational": True,
                "pending_jobs": None if fake else 0,
            }
        ],
        "unavailable_status_count": 0,
        "usage": {
            "scope": "offline" if fake else "active_instance",
            "plan": None if fake else "open",
            "allocation_ru": None,
            "limit_ru": 10.0,
            "consumed_ru": 10.0 - remaining if remaining is not None else None,
            "remaining_ru": remaining,
            "limit_reached": remaining == 0,
        },
    }


def test_devices_cli_formats_fake_and_explicit_account_queries(discovery):
    """Only mocked selector arguments cross the CLI boundary, never an IBM service."""
    discovery.side_effect = None
    discovery.return_value = _devices(fake=True)
    text = _cli("devices", "--fake-backend", "FakeManilaV2")
    discovery.assert_called_once_with(fake_backend="FakeManilaV2", account_name=None, instance=None)
    assert "Offline simulator" in text and "queue=unknown" in text
    assert "Active instance" not in text
    discovery.return_value = _devices()
    text = _cli("devices", "--account-name", "mock-account", "--instance", "mock-instance")
    discovery.assert_called_with(
        account_name="mock-account", instance="mock-instance", fake_backend=None
    )
    assert "IBM Quantum hardware" in text and "queue=0" in text
    assert "allocation=unknown" in text and "remaining=0" in text and "limit reached" in text
    assert "resource units (RU)" in text and "seconds" not in text and "plan=open" in text
    assert json.loads(_cli("devices", "--account-name", "mock-account", "--json")) == _devices()
    discovery.return_value = {
        **_devices(remaining=None),
        "backends": [],
        "unavailable_status_count": 2,
    }
    empty = _cli("devices", "--account-name", "mock-account")
    assert "No operational devices" in empty and "Unavailable status for 2" in empty
    assert "limit reached" not in empty


def test_estimate_account_usage_is_explicit_and_separate_from_workload(tmp_path, discovery):
    path = _workflow(tmp_path, _step(1))
    discovery.side_effect = None
    discovery.return_value = _devices()
    output = _cli("estimate", path, "--account-name", "mock-account", "--instance", "mock-instance")
    discovery.assert_called_once_with(
        account_name="mock-account", instance="mock-instance", include_binding=False
    )
    assert "remaining=0" in output and "usage limit reached" in output
    discovery.return_value = _devices(remaining=3.85217)
    text = _cli("estimate", path, "--account-name", "mock-account")
    assert "remaining=3.85217" in text and "usage limit reached" not in text
    discovery.return_value = _devices()
    assert "mock-account" not in output and "mock-instance" not in output
    result = json.loads(_cli("estimate", path, "--account-name", "mock-account", "--json"))
    assert result["usage"] == _devices()["usage"]
    assert result["hardware"]["runtime_jobs"] == 0


def test_inspection_commands_return_typed_errors_without_fallback(tmp_path, discovery):
    discovery.side_effect = ConfigError("discovery unavailable")
    failed = CliRunner().invoke(app, ["qiskit", "devices", "--account-name", "mock-account"])
    assert failed.exit_code == ConfigError.exit_code and "discovery unavailable" in failed.output
    no_quantum = _workflow(tmp_path, StepConfig(step=1, engine="orca"))
    refused = CliRunner().invoke(app, ["qiskit", "estimate", str(no_quantum)])
    assert refused.exit_code == ConfigError.exit_code and "no Qiskit steps" in refused.output
    discovery.assert_called_once()


@pytest.mark.parametrize(("limit", "value"), [("max_jobs", 4), ("max_nominal_shots", 34)])
def test_refuse_partial_shadow_acquisition(tmp_path, limit, value):
    """The per-worker limit applies to the full set of settings before any shot."""
    shadow = _step(
        1,
        "properties",
        algorithm={
            "name": "fermionic_shadows",
            "options": {
                "circuit_path": "input.qpy",
                "shadows": {"num_particles": 1, "num_settings": 5, "shots_per_setting": 7},
                "sampler": _runtime(fake_backend="FakeManilaV2", **{limit: value}),
            },
        },
    )
    with pytest.raises(ConfigError, match=limit):
        estimates.estimate_work(load_config(_workflow(tmp_path, shadow)))


def test_live_estimate_matches_named_target_and_inherits_configured_instance(tmp_path, discovery):
    """Use the exact account/instance requested by the step without publishing selectors."""
    remote = _runtime(backend_name="ibm_test", account_name="lab", instance="selected-instance")
    path = _workflow(tmp_path, _measurement(1, {"Z": 1}, remote))
    discovery.side_effect = None
    discovery.return_value = _devices(remaining=3.85217)
    text = _cli("estimate", path, "--account-name", "lab")
    discovery.assert_called_once_with(
        account_name="lab", instance="selected-instance", include_binding=False
    )
    assert "Open Plan only" in text and "remaining=3.85217" in text
    assert "selected-instance" not in text
    data = json.loads(
        _cli("estimate", path, "--account-name", "lab", "--instance", "selected-instance", "--json")
    )
    assert data["usage"]["limit_ru"] == 10 and data["usage"]["remaining_ru"] == 3.85217
    assert data["rows"][0]["providers"][0]["free_only"] is True


@pytest.mark.parametrize(
    "mismatch", ["account", "instance", "mixed", "no-account", "no-yaml-account"]
)
def test_disagreeing_estimate_refuses_before_provider_lookup(tmp_path, discovery, mismatch):
    account = None if mismatch == "no-yaml-account" else "configured-A"
    providers = [_runtime(backend_name="ibm_test", account_name=account, instance="selected")]
    if mismatch == "mixed":
        providers.append(
            _runtime(backend_name="ibm_test", account_name=account, instance="different")
        )
    path = _workflow(tmp_path, *[_measurement(i, {"Z": 1}, p) for i, p in enumerate(providers, 1)])
    args = (
        []
        if mismatch == "no-account"
        else ["--account-name", "configured-B" if mismatch == "account" else "configured-A"]
    )
    result = CliRunner().invoke(
        app,
        [
            "qiskit",
            "estimate",
            str(path),
            *args,
            "--instance",
            "different" if mismatch == "instance" else "selected",
        ],
    )
    assert result.exit_code == ConfigError.exit_code
    assert "same" in result.output and "configured-" not in result.output
    discovery.assert_not_called()


@pytest.mark.parametrize("problem", ["backend", "paused", "exhausted", "unknown", "paid"])
def test_estimate_never_implies_unavailable_hardware_is_eligible(tmp_path, discovery, problem):
    remote = _runtime(backend_name="ibm_test", account_name="lab")
    path = _workflow(tmp_path, _step(1, algorithm="vqe", estimator=remote))
    discovery.side_effect = None
    data = _devices(remaining=0 if problem == "exhausted" else 1)
    if problem == "backend":
        data["backends"] = []
    if problem == "paused":
        data["backends"][0]["status"] = "internal"
    if problem == "unknown":
        data["usage"]["remaining_ru"] = None
    if problem == "paid":
        data["usage"]["plan"] = "non-open"
    discovery.return_value = data
    result = CliRunner().invoke(app, ["qiskit", "estimate", str(path), "--account-name", "lab"])
    assert result.exit_code == ConfigError.exit_code and "remaining=" not in result.output


def test_paid_plan_opt_out_visible_in_workload_and_dry_run(tmp_path):
    from chemrefine.engines.api import preview_work

    control = _runtime(backend_name="ibm_test", account_name="lab", free_only=False)
    workflow = load_config(_workflow(tmp_path, _step(1, algorithm="vqe", estimator=control)))
    assert "paid plans permitted" in preview_work(workflow)[1]
    assert "paid plans permitted" in estimates.format_estimate(estimates.estimate_work(workflow))
