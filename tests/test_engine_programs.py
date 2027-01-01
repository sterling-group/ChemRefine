"""Check external program discovery with disposable files and a simulated SSH transport."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest

from chemrefine import compute, remote
from chemrefine import engine_programs as ep
from chemrefine.errors import ConfigError


@pytest.fixture
def files(tmp_path, monkeypatch):
    folder = tmp_path / "External tools"
    folder.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(folder))
    monkeypatch.delenv("QC", raising=False)
    monkeypatch.delenv("QCAUX", raising=False)
    for name in ("orca", "orca_2json", "qchem"):
        exe = folder / name
        exe.write_text(f"#!/bin/sh\n: > '{tmp_path}/executed'\n")
        exe.chmod(0o700)
    return folder


def test_registered_fields_and_local_lookup(files, tmp_path):
    fields = ep.override_fields()
    assert {"name": "orca", "kind": "executable", "program": "orca"} in fields
    assert {"name": "qc", "kind": "root", "program": "qchem"} in fields
    assert {"name": "qcaux", "kind": "auxiliary", "program": "qchem"} in fields
    found = {v["name"]: v for v in ep.inspect_programs("local", "", {"orca": ""})}
    assert found["orca"]["path"] == str(files / "orca")
    assert found["qchem"]["available"]
    assert "License not checked" in found["qchem"]["note"]
    assert "executables.qcaux" in found["qchem"]["note"]
    assert not (tmp_path / "executed").exists()
    (files / "orca_2json").chmod(0o600)
    (files / "qchem").unlink()
    found = {v["name"]: v for v in ep.inspect_programs("here", "", {})}
    assert not found["orca"]["available"]
    assert "orca_2json" in found["orca"]["note"]
    assert found["qchem"]["path"] == "" and not found["qchem"]["available"]


def test_explicit_override_and_auxiliary_folders(files, tmp_path, monkeypatch):
    def locate(**options):
        rows = ep.inspect_programs("local", "", {k: str(v) for k, v in options.items()})
        return next(v for v in rows if v["name"] == "qchem")

    absolute = files / "other wrapper"
    absolute.touch(mode=0o700)
    assert locate(qchem=absolute)["path"] == str(absolute)
    assert "executables.qc" in locate(qc=tmp_path / "missing")["note"]
    assert not locate(qchem=tmp_path / "missing")["available"]
    assert not locate(qc=tmp_path)["available"]
    (tmp_path / "bin").mkdir()
    program = tmp_path / "bin/qchem"
    program.touch(mode=0o700)
    assert "executables.qcaux" in locate(qc=tmp_path)["note"]
    assert locate(qc=tmp_path, qcaux=files)["path"] == str(program)
    assert locate(qc=tmp_path, qchem=absolute, qcaux=files)["path"] == str(absolute)
    (tmp_path / "qcaux").mkdir()
    assert locate(qc=tmp_path)["available"]
    (files / "qchem").unlink()
    monkeypatch.setenv("QC", str(tmp_path))
    assert locate()["path"] == str(program)
    monkeypatch.setenv("QCAUX", str(tmp_path / "wrong"))
    assert not locate()["available"]


@pytest.mark.parametrize("kind", ["ssh", "cluster", "cloud"])
def test_ssh_only_saved_target_fixed_command_and_data_on_stdin(files, monkeypatch, kind):
    alias = "g2" if kind == "cluster" else "workstation"
    profile = compute.Target(name="lab", host=alias, kind=kind, max_cores=2)
    monkeypatch.setattr(compute, "get_target", Mock(return_value=profile))
    value = str(files / "wrapper;not-a-command")
    Path(value).touch(mode=0o700)
    ssh = Mock(return_value=[sys.executable, "-I", "-B", "-S", "-c", ep._LOOKUP])
    monkeypatch.setattr(remote, "ssh_command", ssh)
    monkeypatch.setattr(remote, "ssh_environment", lambda: {"PATH": str(files)})
    for stale in ("", "changed"):
        with pytest.raises(ConfigError, match="saved host"):
            ep.inspect_programs("lab", stale, {})
    ssh.assert_not_called()
    rows = ep.inspect_programs("lab", alias, {"qchem": value})
    assert ssh.call_args.args[0] == alias
    command = ssh.call_args.args[1]
    assert ("module load miniconda" in command) == (kind == "cluster")
    assert value not in command
    assert any(r["path"] == value and r["available"] for r in rows)


def test_bad_overrides_and_untrusted_responses_hidden(monkeypatch):
    call = Mock(side_effect=AssertionError("unexpected program lookup"))
    monkeypatch.setattr(ep, "_query", call)
    for opts in (
        {"other": "/abc"},
        ["orca"],
        {"orca": None},
        {"qc": "x"},
        {"qcaux": "/root/../tmp"},
        {"qc": "/foo\nbar"},
        {"qchem": "/work/$HOME"},
    ):
        with pytest.raises(ConfigError):
            ep.inspect_programs("local", "", opts)
    with monkeypatch.context() as patcher:
        patcher.setattr(ep, "_LIMIT", 1)
        with pytest.raises(ConfigError, match="too large"):
            ep.inspect_programs("local", "", {})
    call.assert_not_called()
    spec = {"qchem": ((), ("qc", "qcaux"))}
    token = "fixed"
    for data in (
        {},
        {"qchem": 42},
        {"qchem": ["", "secret"]},
        {"qchem": ["", "found"]},
        {"qchem": ["/wrong", "found"]},
        {"qchem": ["/a\nsecret", "found"]},
    ):
        raw = b"private banner\nfixed " + json.dumps(data).encode()
        with pytest.raises(ConfigError, match="program lookup") as exc:
            ep._rows(raw, token, spec, {}, False)
        assert "secret" not in str(exc.value)
    with pytest.raises(ConfigError):
        ep._rows(b"fixed {}\nfixed {}\n", token, spec, {}, False)
    rows = ep._rows(
        b'private banner\nfixed {"qchem":["/lab/qchem", "found"]}', token, spec, {}, False
    )
    assert "private" not in str(rows)
    with pytest.raises(ConfigError):
        ep._rows(
            b'fixed {"qchem":["/lab/qchem", "found"]}', token, spec, {"qchem": "/different"}, False
        )


def test_target_cannot_substitute_different_install_root():
    with pytest.raises(ConfigError, match="lookup response"):
        ep._rows(
            b'fixed {"qchem":["/wrong/bin/qchem", "found"]}',
            "fixed",
            {"qchem": ((), ("qc", "qcaux"))},
            {"qc": "/expected"},
            False,
        )


def test_unavailable_transport_and_output_bounds(monkeypatch):
    fake = MagicMock()
    proc = fake.return_value.__enter__.return_value
    monkeypatch.setattr(subprocess, "Popen", fake)
    proc.stdin = None
    proc.poll.return_value = None
    with pytest.raises(ConfigError, match="failed"):
        ep._query([], {}, b"")
    proc.kill.assert_called_once()
    proc.stdin = io.BytesIO()
    proc.stdout = io.BytesIO(b"x" * (ep._LIMIT + 10))
    with pytest.raises(ConfigError, match="program lookup"):
        ep._query([], {}, b"")
    assert proc.stdout.tell() == ep._LIMIT + 1
    proc.stdin = io.BytesIO()
    proc.stdout = io.BytesIO()
    proc.wait.side_effect = subprocess.TimeoutExpired("private", 40)
    with pytest.raises(ConfigError, match="failed") as exc:
        ep._query([], {}, b"")
    assert "private" not in str(exc.value)


def _located(**options):
    rows = ep.inspect_programs("local", "", {key: str(value) for key, value in options.items()})
    return {row["name"]: row for row in rows}


def test_directory_or_program_override_including_wrapper_root(files, tmp_path):
    root = tmp_path / "Q-Chem"
    (root / "bin").mkdir(parents=True)
    exe = root / "bin/qchem"
    exe.touch(mode=0o700)
    data = root / "qcaux"
    data.mkdir()
    for choice in (root, root / "bin", exe):
        rows = _located(orca=files, qchem=choice)
        assert rows["orca"]["paths"] == {"orca": str(files / "orca")}
        assert rows["qchem"]["paths"] == {
            "qchem": str(exe),
            "qc": str(root),
            "qcaux": str(data),
        }
    rows = _located(orca=tmp_path / "missing", qc=f"{root}/", qcaux=f"{files}/")
    assert not rows["orca"]["available"]
    assert "paths" not in rows["orca"]
    assert rows["qchem"]["paths"] == {"qchem": str(exe), "qc": str(root), "qcaux": str(files)}
    assert not (tmp_path / "executed").exists()


def test_common_folders_versioned_discovery_and_selection(files, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    first = tmp_path / "Library/Orca"
    first.mkdir(parents=True)
    for name in ("orca", "orca_2json"):
        (first / name).touch(mode=0o700)
    root = tmp_path / "software/QChem-7.2.1"
    (root / "bin").mkdir(parents=True)
    root.parent.chmod(0o700)
    (root / "bin/qchem").touch(mode=0o700)
    (root / "qcaux").mkdir()
    rows = _located()
    assert rows["orca"]["paths"] == {"orca": str(first / "orca")}
    assert rows["qchem"]["paths"] == {
        "qchem": str(root / "bin/qchem"),
        "qc": str(root),
        "qcaux": str(root / "qcaux"),
    }
    other = tmp_path / "software/orca_7_0_arm64"
    other.mkdir()
    for name in ("orca", "orca_2json"):
        (other / name).touch(mode=0o700)
    ambiguous = _located()["orca"]
    assert not ambiguous["available"] and not ambiguous["path"] and "paths" not in ambiguous
    assert "Multiple installations" in ambiguous["note"]
    assert _located(orca=other)["orca"]["path"] == str(other / "orca")
    monkeypatch.setenv("PATH", f"{first}:{other}")
    assert not _located()["orca"]["available"]
    monkeypatch.setenv("PATH", f"{first}:{first}")
    assert _located()["orca"]["path"] == str(first / "orca")


def test_no_nested_or_shared_folder_scan_and_bad_path_match(files, tmp_path):
    # A screen reader on PATH also goes by "orca" and lacks the helper.
    (files / "orca_2json").unlink()
    software = tmp_path / "software"
    nested = software / "unrelated/orca"
    nested.mkdir(parents=True)
    for name in ("orca", "orca_2json"):
        (nested / name).touch(mode=0o700)
    assert not _located()["orca"]["available"]
    direct = software / "orca_7_0_dist"
    nested.rename(direct)
    software.chmod(0o770)
    assert not _located()["orca"]["available"]
    software.chmod(0o700)
    assert _located()["orca"]["path"] == str(direct / "orca")
    assert not (tmp_path / "executed").exists()


def test_never_accept_substituted_or_malformed_paths():
    spec = {"qchem": ((), ("qc", "qcaux"))}
    path = "/lab/bin/qchem"
    good = {"qchem": path, "qc": "/lab", "qcaux": "/lab/qcaux"}
    for fields, overrides in (
        (None, {}),
        (dict(good, other="/abc"), {}),
        (dict(good, qchem="/other/bin/qchem"), {}),
        (dict(good, qcaux="/other"), {}),
        (dict(good, qc="/other"), {}),
        (dict(good, qcaux=""), {}),
        (dict(good, qcaux="relative"), {}),
        (dict(good, qcaux=["/aux"]), {}),
        (dict(good, qcaux="/x/../aux"), {}),
        (dict(good, qcaux="/aux\nsecret"), {}),
        ({"qchem": path, "qc": "/lab"}, {}),
        ({"qchem": path, "qcaux": "/lab/qcaux"}, {}),
        (good, {"qcaux": "/different"}),
        (good, {"qchem": "/lab/bin/qchem", "qc": "/different"}),
    ):
        raw = b"fixed " + json.dumps({"qchem": [path, "found", fields]}).encode()
        with pytest.raises(ConfigError, match="lookup response"):
            ep._rows(raw, "fixed", spec, overrides, False)
    with pytest.raises(ConfigError, match="lookup response"):
        ep._rows(b'fixed {"qchem":["","missing",{}]}', "fixed", spec, {}, False)
