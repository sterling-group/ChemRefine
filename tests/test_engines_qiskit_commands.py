"""Exercise account handling with stand-ins and validate offline inspection commands."""

import getpass
import json
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from chemrefine.cli import app
from chemrefine.engines.qiskit import ibm
from chemrefine.errors import ConfigError


def _run(*args):
    return CliRunner().invoke(app, ["qiskit", *map(str, args)])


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
