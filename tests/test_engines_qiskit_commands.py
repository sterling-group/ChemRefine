"""Exercise account handling with stand-ins and validate offline inspection commands."""

import getpass
import json
import subprocess
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from chemrefine.cli import app
from chemrefine.engines import _provision
from chemrefine.engines.qiskit import ibm, qualification
from chemrefine.engines.qiskit.components.journal import RequestJournal, RequestSummary
from chemrefine.engines.qiskit.engine import QiskitEngine
from chemrefine.errors import ConfigError


def _run(*args):
    return CliRunner().invoke(app, ["qiskit", *map(str, args)])


def test_journal_inspects_pending_intent_without_opening_service(tmp_path, monkeypatch):
    assert "No provider jobs" in _run("journal", tmp_path).output
    journal = RequestJournal(tmp_path)
    pending = journal.begin(
        "a" * 64, RequestSummary(kind="estimator", implementation="executor", backend="ibm_test")
    )
    record = _run("journal", tmp_path, "--json")
    assert json.loads(record.output) == [pending.model_dump(mode="json")]
    summary = _run("journal", tmp_path)
    assert pending.request_id in summary.output and "intent  job=unknown" in summary.output
    (tmp_path / "bad.json").write_text("broken")
    assert _run("journal", tmp_path).exit_code == ConfigError.exit_code
    monkeypatch.setattr(QiskitEngine, "provider_journal", Mock(side_effect=OSError))
    assert "Cannot read" in _run("journal", tmp_path).output


def test_instance_discovery_and_keyring_controls(monkeypatch):
    rows = [{"name": "research", "region": "eu-de", "crn": "sample-crn"}]
    prompt = Mock(return_value="sample-key")
    discover = Mock(return_value=rows)
    connect = Mock(return_value=["ibm_test"])
    disconnect = Mock()
    monkeypatch.setattr(getpass, "getpass", prompt)
    monkeypatch.setattr(ibm, "discover", discover)
    monkeypatch.setattr(ibm, "connect", connect)
    monkeypatch.setattr(ibm, "disconnect", disconnect)
    assert json.loads(_run("instances", "--json").output) == rows
    assert "research  eu-de  sample-crn" in _run("instances").output
    discover.assert_called_with("sample-key")
    discover.return_value = []
    assert "No supported" in _run("instances").output
    linked = _run("connect", "test", "--instance", "sample-crn")
    assert "chemrefine:test" in linked.output and "sample-key" not in linked.output
    connect.assert_called_once_with("test", "sample-key", "sample-crn")
    assert "chemrefine:test" in _run("disconnect", "test").output
    disconnect.assert_called_once_with("test")
    disconnect.side_effect = ConfigError("locked")
    assert _run("disconnect", "test").exit_code == ConfigError.exit_code
    prompt.side_effect = getpass.GetPassWarning()
    assert "private interactive terminal" in _run("instances").output
    assert "private interactive terminal" in _run("connect", "test", "--instance", "x").output
    connect.assert_called_once()


def test_qualification_checks_worker_response_and_numerical_verdict(monkeypatch):
    monkeypatch.setattr(_provision, "require_backend", lambda _: None)
    monkeypatch.setattr(_provision, "resolve_launcher", lambda _: "test-python")
    values = {mapper: ref for mapper, (_, _, ref, _) in qualification.REFERENCE.items()}
    run = Mock(return_value=subprocess.CompletedProcess([], 0, json.dumps(values).encode()))
    monkeypatch.setattr(subprocess, "run", run)
    assert "PASS" in _run("qualify").output
    assert run.call_args.args[0][0] == "test-python"
    report = json.loads(_run("qualify", "--json").output)
    assert report["energies_hartree"] == values and all(report["passed"].values())
    values["parity"] += 1e-4
    run.return_value.stdout = json.dumps(values).encode()
    response = _run("qualify")
    assert response.exit_code == 1 and "FAIL" in response.output
    for bad in (b"{}", b"null", b"not json"):
        run.return_value.stdout = bad
        assert _run("qualify").exit_code == ConfigError.exit_code
    run.side_effect = subprocess.TimeoutExpired("test-python", 120)
    with pytest.raises(ConfigError, match="qualification failed"):
        qualification.check_worker()


@pytest.mark.parametrize("report", [False, True])
def test_provider_option_errors_do_not_echo_rejected_credentials(report):
    """Reject pasted secrets while retaining the field name for the user."""
    from chemrefine.config import StepConfig
    from chemrefine.engines.api import preflight_steps

    provider = {
        "name": "ibm_runtime",
        "options": {"backend_name": "ibm_test", "token": "DUMMY-CREDENTIAL"},
    }
    method = {
        "name": "pauli_estimation",
        "options": {"circuit_path": "test.qpy", "observable": {"Z": 1}, "estimator": provider},
    }
    step = StepConfig(
        step=1,
        engine="qiskit",
        operation="properties" if report else "sp",
        options={"algorithm": method} if report else {"algorithm": "vqe", "estimator": provider},
    )
    with pytest.raises(ConfigError, match="token") as error:
        preflight_steps([step], charge=0, multiplicity=1)
    assert "DUMMY-CREDENTIAL" not in str(error.value)


@pytest.mark.parametrize(
    "count,choice,index", [(0, None, None), (1, None, 0), (2, 2, 1), (2, 3, None), (2, 0, None)]
)
def test_connection_wizard_reuses_one_hidden_prompt_without_writing_on_bad_selection(
    monkeypatch, count, choice, index
):
    rows = [
        {"name": "Lab", "region": "us-east", "crn": f"private-instance-{i}"} for i in range(count)
    ]
    prompt = Mock(return_value="secret-key")
    save = Mock(return_value=["ibm_test"])
    monkeypatch.setattr(getpass, "getpass", prompt)
    monkeypatch.setattr(ibm, "discover", lambda key: rows)
    monkeypatch.setattr(ibm, "connect", save)
    result = CliRunner().invoke(
        app, ["qiskit", "connect", "lab"], input=f"{choice}\n" if choice is not None else ""
    )
    prompt.assert_called_once()
    assert "secret-key" not in result.output and "private-instance-" not in result.output
    if index is None:
        assert result.exit_code == ConfigError.exit_code
        save.assert_not_called()
    else:
        assert result.exit_code == 0
        assert "devices --account-name chemrefine:lab" in result.output
        save.assert_called_once_with("lab", "secret-key", rows[index]["crn"])
