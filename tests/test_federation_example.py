"""Only the forced-command example's local policy boundary. No SSH or jobs."""

import runpy
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from chemrefine import federation
from chemrefine.errors import ConfigError


@pytest.fixture
def example(monkeypatch, tmp_path):
    path = Path(__file__).resolve().parents[1] / "examples/federation_site.py"
    monkeypatch.setattr(subprocess, "Popen", Mock(side_effect=AssertionError("unexpected process")))
    monkeypatch.setattr(federation, "Institution", Mock())
    monkeypatch.setattr(federation, "Publication", Mock())
    monkeypatch.setattr(federation, "Ledger", Mock())
    monkeypatch.setenv("SSH_ORIGINAL_COMMAND", "chemrefine-federation-v1")
    monkeypatch.setenv("USER", "wrong-principal")
    args = [
        "--ledger",
        str(tmp_path / "state"),
        "--institution",
        "chem-lab",
        "--principal",
        "member-7",
        "--service",
        "water",
        "--reference-run",
        "f" * 20,
    ]
    return runpy.run_path(str(path))["main"], args


@pytest.mark.parametrize("opt_in", [False, True])
def test_only_operator_arguments_select_the_principal_and_permission(example, opt_in, capsys):
    main, args = example
    assert main([*args, *(["--allow-submit"] if opt_in else [])]) == 0
    federation.Publication.water.assert_called_once_with("water", "f" * 20)
    federation.Ledger.assert_called_once_with(Path(args[1]))
    federation.Institution.assert_called_once_with(
        "chem-lab",
        federation.Ledger.return_value,
        (federation.Publication.water.return_value,),
        allow_submit=opt_in,
    )
    site = federation.Institution.return_value
    site.serve.assert_called_once_with("member-7")
    site.grant.assert_not_called()
    federation.Ledger.return_value.initialize.assert_not_called()
    assert not capsys.readouterr().out


@pytest.mark.parametrize(
    "suffix", [None, " ", " --principal owner", " --allow-submit", "; echo private"]
)
def test_exact_ssh_command_required(example, monkeypatch, capsys, suffix):
    main, args = example
    if suffix is None:
        monkeypatch.delenv("SSH_ORIGINAL_COMMAND")
    else:
        monkeypatch.setenv("SSH_ORIGINAL_COMMAND", "chemrefine-federation-v1" + suffix)
    assert main(args) == 2
    captured = capsys.readouterr()
    assert not captured.out and "private" not in captured.err
    federation.Publication.water.assert_not_called()
    federation.Institution.assert_not_called()


def test_no_grant_commands_relative_paths_or_abbreviations(example, capsys):
    main, args = example
    for options in ([*args, "--grant"], [*args, "--allow"], ["--ledger", "relative", *args[2:]]):
        with pytest.raises(SystemExit) as error:
            main(options)
        assert error.value.code == 2
    federation.Institution.assert_not_called()
    federation.Publication.water.side_effect = ConfigError("private")
    assert main(args) == 1
    captured = capsys.readouterr()
    assert not captured.out and "private" not in captured.err
