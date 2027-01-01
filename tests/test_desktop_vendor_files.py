"""Inert fixtures for private staging, native download protections and review binding."""

from __future__ import annotations

import hashlib
import io
import os
import ssl
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from chemrefine.engines.api import ENGINES
from chemrefine.errors import ConfigError
from chemrefine.gui import vendor_files as vf

_RUN = "orca_6_1_0_linux_x86-64_shared_openmpi416.run"
_MAC = "orca_6_1_0_macosx_arm64_shared_openmpi416.run"
_BYTES = b"#!/bin/sh\n# This script was generated using Makeself 2.5.0\n" + bytes(range(256))
_SCRIPT = b"#!/bin/bash\n# inert test fixture\n"


@pytest.fixture(autouse=True)
def isolation(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(vf.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(subprocess, "Popen", Mock(side_effect=AssertionError("execution")))
    monkeypatch.setattr(os, "system", Mock(side_effect=AssertionError("shell")))
    monkeypatch.setattr(vf.http.client, "HTTPSConnection", Mock(side_effect=AssertionError("HTTP")))
    monkeypatch.setattr(vf.ctypes, "CDLL", Mock(side_effect=AssertionError("native call")))


@pytest.fixture
def work(tmp_path):
    folder = tmp_path.resolve() / "for review"
    folder.mkdir(mode=0o700)
    return folder


@pytest.fixture
def archive(tmp_path):
    downloads = tmp_path.resolve() / "My Downloads"
    downloads.mkdir(mode=0o700)
    path = downloads / _RUN
    path.write_bytes(_BYTES)
    path.chmod(0o644)
    return path


@pytest.fixture
def selected():
    return ENGINES["orca"].desktop_setup["orca"]


@pytest.fixture
def download(monkeypatch):
    guide = dict(ENGINES["qchem"].desktop_setup["qchem"])
    guide["sha256"] = hashlib.sha256(_SCRIPT).hexdigest()
    monkeypatch.setattr(ENGINES["qchem"], "desktop_setup", {"qchem": guide})
    fake = Mock()
    response = fake.return_value.getresponse.return_value
    response.status = 200
    response.read1.side_effect = [_SCRIPT[:4], _SCRIPT[4:], b""]
    monkeypatch.setattr(vf.http.client, "HTTPSConnection", fake)
    return guide, fake, response


def test_https_only_with_exact_declared_endpoint_and_pinned_reviewed_bytes(work, download):
    guide, fake, response = download
    artifact = vf.prepare(guide, None, work)
    assert fake.call_args.args == ("downloads.q-chem.com",)
    assert fake.call_args.kwargs["timeout"] <= 10
    context = fake.call_args.kwargs["context"]
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
    fake.return_value.request.assert_called_once_with(
        "GET", "/qcinstall.sh", headers={"Accept-Encoding": "identity"}
    )
    response.close.assert_called_once()
    fake.return_value.close.assert_called_once()
    assert artifact.filename == "qcinstall.sh"
    assert artifact.path == work / "qcinstall.sh"
    assert artifact.path.read_bytes() == _SCRIPT
    assert artifact.path.stat().st_mode & 0o777 == 0o700
    assert artifact.digest == guide["sha256"]
    assert artifact.size == len(_SCRIPT)
    artifact.verify()


def test_never_substitute_filenames_urls_or_sources(work, download, selected, archive, monkeypatch):
    guide, fake, _ = download
    for changed in (dict(guide, download="https://other.invalid/x"), dict(guide, sha256="1" * 64)):
        with pytest.raises(ConfigError, match="supported installer"):
            vf.prepare(changed, None, work)
    with pytest.raises(ConfigError, match="chooser"):
        vf.prepare(selected, None, work)
    with pytest.raises(ConfigError, match="processor"):
        vf.prepare(guide, archive, work)
    for field, value in (
        ("download", "http://invalid.invalid/x.sh"),
        ("sha256", ""),
        ("installer", "../x"),
        ("pattern", "wrong"),
    ):
        with monkeypatch.context() as patch:
            patch.setitem(guide, field, value)
            with pytest.raises(ConfigError, match="download information"):
                vf.prepare(guide, None, work)
    fake.assert_not_called()
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(ConfigError, match="supported installer"):
        vf.prepare(selected, archive, work)


@pytest.mark.parametrize(
    ("status", "data", "message"),
    [
        (302, [], "vendor did not"),
        (503, [], "vendor did not"),
        (200, [b"wrong", b""], "checksum"),
        (200, [b"1" * 200], "expected size"),
        (200, [OSError("private token and path")], "secure connection"),
    ],
)
def test_refuse_http_errors_redirects_oversize_and_changed_scripts(
    work, download, monkeypatch, status, data, message
):
    guide, fake, response = download
    monkeypatch.setattr(vf, "_BOOTSTRAP_LIMIT", 100)
    response.status = status
    response.read1.side_effect = data
    with pytest.raises(ConfigError, match=message) as exc:
        vf.prepare(guide, None, work)
    assert not any(value in str(exc.value) for value in ("private token", "https:", str(work)))
    assert fake.call_count == 1
    assert list(work.iterdir()) == []
    response.close.assert_called_once()


def test_http_download_deadline(work, download, monkeypatch):
    guide, _, _ = download
    monkeypatch.setattr(vf, "time", SimpleNamespace(monotonic=Mock(side_effect=[0, 31])))
    with pytest.raises(ConfigError, match="secure connection"):
        vf.prepare(guide, None, work)


def test_selected_local_archive_staged_without_changing_original(
    work, selected, archive, monkeypatch
):
    monkeypatch.setattr(vf, "_BLOCK", 17)
    before = archive.stat()
    artifact = vf.prepare(dict(selected), archive, work)
    assert artifact.path == work / _RUN
    assert artifact.path.stat().st_mode & 0o777 == 0o700
    assert artifact.path.read_bytes() == archive.read_bytes() == _BYTES
    assert artifact.filename == archive.name and artifact.size == len(_BYTES)
    assert artifact.digest == hashlib.sha256(_BYTES).hexdigest()
    assert archive.stat().st_mode == before.st_mode
    assert archive.stat().st_mtime_ns == before.st_mtime_ns
    archive.unlink()
    artifact.verify()
    with pytest.raises(ConfigError, match="changed"):
        replace(artifact, digest="0" * 64).verify()
    with pytest.raises(ConfigError, match="changed"):
        replace(artifact, filename="other.run").verify()
    artifact.path.chmod(0o600)
    with pytest.raises(ConfigError, match="changed"):
        artifact.verify()
    artifact.path.unlink()
    with pytest.raises(ConfigError, match="changed"):
        artifact.verify()


def test_binding_rejects_replacement_even_with_identical_bytes(work, selected, archive):
    artifact = vf.prepare(selected, archive, work)
    artifact.path.rename(work / "old")
    artifact.path.write_bytes(_BYTES)
    artifact.path.chmod(0o700)
    with pytest.raises(ConfigError, match="changed"):
        artifact.verify()


def test_refuse_insecure_directories_files_and_non_archives(work, selected, archive, monkeypatch):
    def refused(pattern, file=archive):
        with pytest.raises(ConfigError, match=pattern) as exc:
            vf.prepare(selected, file, work)
        assert str(file) not in str(exc.value)
        assert list(work.iterdir()) == []

    work.chmod(0o755)
    refused("private installer")
    work.chmod(0o700)
    archive.parent.chmod(0o770)
    refused("shared")
    archive.parent.chmod(0o700)
    archive.chmod(0o666)
    refused("shared")
    archive.chmod(0o600)
    alias = archive.with_name("orca_linux_x86_64.run")
    alias.symlink_to(archive)
    refused("shared", alias)
    alias.unlink()
    alias.hardlink_to(archive)
    refused("shared")
    alias.unlink()
    archive.write_bytes(b"#!/bin/sh\n# no wrapper here")
    refused("self-extracting")
    archive.write_bytes(b"")
    refused("shared")
    archive.unlink()
    refused("private installer")
    archive.write_bytes(_BYTES)
    archive.chmod(0o600)
    monkeypatch.setattr(vf, "_ARCHIVE_LIMIT", 12)
    refused("shared")


def test_wrong_or_ambiguous_build(work, selected, archive):
    for name in (
        _MAC,
        "other_linux_x86-64.run",
        "orca_linux_x64_arm64.run",
        "orca_linux_x86_64_windows.run",
        "orca_linux.run",
        "orca_linux_x86_64.run.sh",
    ):
        with pytest.raises(ConfigError, match="processor"):
            vf.prepare(selected, archive.with_name(name), work)
    existing = work / _RUN
    existing.write_bytes(b"keep")
    with pytest.raises(ConfigError, match="private installer"):
        vf.prepare(selected, archive, work)
    assert existing.read_bytes() == b"keep"


def test_detect_short_long_and_replaced_sources(work, selected, archive, monkeypatch):
    for n in (1, 3):
        with pytest.raises(ConfigError, match="changed"):
            vf._stream(io.BytesIO(b"ab"), n)
    original = vf._stream

    def replaced(*args):
        digest = original(*args)
        archive.unlink()
        archive.write_bytes(_BYTES)
        return digest

    monkeypatch.setattr(vf, "_stream", replaced)
    with pytest.raises(ConfigError, match="changed"):
        vf.prepare(selected, archive, work)
    assert list(work.iterdir()) == []


@pytest.fixture
def mac(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(vf.platform, "machine", lambda: "arm64")
    lib = Mock()
    lib.fcopyfile.return_value = 0
    monkeypatch.setattr(vf.ctypes, "CDLL", Mock(return_value=lib))
    return lib


def test_copy_and_recheck_native_quarantine(mac, work, selected, archive):
    assert vf._compatible("orca_macos_apple_silicon.run")
    assert vf._compatible("orca_macosx_aarch64.run")
    assert not vf._compatible("orca_linux_arm64.run")
    assert not vf._compatible("orca_macosx_intel.run")
    source = archive.rename(archive.with_name(_MAC))
    mac.fgetxattr.return_value = 4
    artifact = vf.prepare(selected, source, work)
    assert mac.fcopyfile.call_args.args[-2:] == (None, 4)
    assert mac.fgetxattr.call_args.args[1] == b"com.apple.quarantine"
    artifact.verify()
    mac.fgetxattr.return_value = 2
    with pytest.raises(ConfigError, match="changed"):
        artifact.verify()


def test_preservation_failures_abort(mac, work, selected, archive, monkeypatch):
    source = archive.rename(archive.with_name(_MAC))
    for calls in ([5, 3], [-1], [OSError("private")]):
        monkeypatch.setattr(vf.ctypes, "get_errno", lambda: 1)
        mac.fgetxattr.side_effect = calls
        with pytest.raises(ConfigError, match="macOS protections"):
            vf.prepare(selected, source, work)
        assert list(work.iterdir()) == []
    monkeypatch.setattr(vf.ctypes, "get_errno", lambda: 93)
    mac.fgetxattr.side_effect = None
    mac.fgetxattr.return_value = -1
    vf.prepare(selected, source, work).verify()
