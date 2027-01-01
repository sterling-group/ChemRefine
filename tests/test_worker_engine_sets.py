"""Exercise remote Tools groups, dependency checks, and selection with no network or jobs."""

from __future__ import annotations

import hashlib
import io
import json
import os
import runpy
import shlex
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from chemrefine import __version__, cluster, compute, remote, worker_registry
from chemrefine import worker_setup as setup
from chemrefine import worker_wheels as wheels
from chemrefine.errors import ConfigError


class RemotePython(NamedTuple):
    major: int
    minor: int


EXTRAS = ("pyscf", "qiskit")
ALL_MINORS = "11,12,13,14"
METADATA = """Metadata-Version: 2.2
Name: chemrefine
Version: 2.0.0.dev4
Provides-Extra: pyscf
Provides-Extra: qiskit
Provides-Extra: qiskit-resources
Provides-Extra: mlip-orb
Requires-Dist: example
Requires-Dist: win-only; sys_platform == "win32"
Requires-Dist: pyscf; extra == "pyscf"
Requires-Dist: qiskit; extra == "qiskit"
Requires-Dist: openfermion; python_version >= "3.12" and extra == "qiskit-resources"
Requires-Dist: orb-models; python_version == "3.12" and extra == "mlip-orb"
Requires-Dist: flask; extra == "mlip-orb"
"""


def wheel(metadata=METADATA):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as bundle:
        bundle.writestr(zipfile.ZipInfo("chemrefine-2.0.0.dev4.dist-info/METADATA"), metadata)
    return stream.getvalue()


def digest(body):
    return hashlib.sha256(body).hexdigest()


def test_markers_are_applied_per_extra_against_the_actual_bundled_wheel():
    data = wheel()
    assert wheels.supported_minors(data, EXTRAS) == (11, 12, 13, 14)
    assert wheels.supported_minors(data, ("core",)) == (11, 12, 13, 14)
    assert wheels.supported_minors(data, ("qiskit-resources",)) == (12, 13, 14)
    assert wheels.supported_minors(data, ("mlip-orb", *EXTRAS)) == (12,)
    with pytest.raises(ConfigError, match="missing"):
        wheels.supported_minors(data, ("unknown",))
    with pytest.raises(ConfigError, match="Invalid bundled"):
        wheels.supported_minors(b"not a wheel", EXTRAS)


@pytest.mark.parametrize("extra", ["pyscf,pyscf", "qiskit,pyscf", "core,pyscf", "../x", "a,,b"])
def test_invalid_membership_is_never_a_binding(extra):
    with pytest.raises(ValidationError):
        worker_registry.Runtime(wheel="0" * 64, extra=extra)


@pytest.fixture
def desktop(tmp_path, monkeypatch):
    for key in ("CONFIG", "STATE", "DATA"):
        monkeypatch.setenv(f"XDG_{key}_HOME", str(tmp_path / key))
    compute.add({"name": "G2", "host": "g2", "kind": "cluster", "max_cores": 8})
    compute.add({"name": "QUAC", "host": "quac", "kind": "ssh", "max_cores": 8})
    data = wheel()
    monkeypatch.setattr(setup, "_wheel", lambda: (data, digest(data)))
    monkeypatch.setattr(remote.shutil, "which", lambda name: str(tmp_path / "ssh"))
    calls: list[tuple[str, list[str], str]] = []
    fixture = SimpleNamespace(calls=calls, ack=None, rc=0, data=data, progress=[])

    def transport(argv, **kwargs):
        assert argv[0] == str(tmp_path / "ssh")
        assert "sbatch" not in argv[-1]
        if "worker-platform" in argv[-1]:
            return subprocess.CompletedProcess(argv, 0, b"worker-platform 3.12\n", b"")
        _, _, command = shlex.split(argv[-1])
        words = shlex.split(command)
        args = words[words.index("-c") + 2 :]
        args = args[: args.index("fi;")]
        assert args[-1].endswith(";")
        args[-1] = args[-1][:-1]
        calls.append((argv[-2], args, command))
        status = fixture.ack or ("compatible" if "check" in args else "ready")
        os.write(
            kwargs["stdout"],
            f"CR4 {args[4]} {status} 0 0\nchemrefine-worker {__version__}\n".encode(),
        )
        return subprocess.CompletedProcess(argv, fixture.rc, b"", b"private text")

    monkeypatch.setattr(subprocess, "run", transport)
    return fixture


def drive(d, extras=EXTRAS, check=False, *, name="G2", host="g2", mode="online"):
    return setup.manage_set(name, host, extras, mode, 60, d.progress.append, check=check)


def test_explicit_combined_set_and_separate_worker_selection(desktop):
    d = desktop
    target = compute.get_target("G2")
    assert drive(d, check=True) == ""
    assert worker_registry.current(target).wheel is None
    assert any("No worker was installed" in line for line in d.progress)
    alias, args, cmd = d.calls[0]
    assert alias == "g2" and "module load miniconda" in cmd
    assert args[2] == "pyscf,qiskit"
    assert args[-3:] == ["check", "pyscf,qiskit_nature", ALL_MINORS]
    path = drive(d)
    selected = worker_registry.current(target)
    assert selected.python == path
    assert selected.extra == "pyscf,qiskit" and "-set-" in selected.key and "," not in path
    assert cluster.Connection(name="G2", python=path).python == path
    assert d.calls[-1][1][-3:] == ["engines", "pyscf,qiskit_nature", ALL_MINORS]
    assert drive(d, ("pyscf",)) != path
    assert drive(d, ("qiskit",)) != path
    assert len(worker_registry.options(target)) == 4
    worker_registry.choose("G2", "g2", selected.key)
    assert worker_registry.current(target) == selected
    assert drive(d, name="QUAC", host="quac") == path
    assert "module load" not in d.calls[-1][-1]
    assert setup.probe_command(True, "print(1)") == setup._command(True, "print(1)")
    installer = setup.DesktopSetup()
    assert not installer.running()
    installer._task = Mock()
    installer._task.snapshot.return_value = {"state": "running"}
    assert installer.running()
    installer._task.snapshot.return_value = {"state": "complete"}
    assert not installer.running()


def test_offline_one_group_and_reject_mixed_source(desktop, monkeypatch):
    assemble = Mock(return_value="1" * 64)
    monkeypatch.setattr(wheels, "assemble", assemble)
    assert not drive(desktop, ("pyscf",), check=True, mode="offline")
    assert desktop.calls[-1][1][6] == "1" * 64
    assert assemble.call_args.args[:2] == ("3.12", "pyscf")
    with pytest.raises(ConfigError, match="Offline"):
        drive(desktop, check=True, mode="offline")
    assert assemble.call_count == 1


@pytest.mark.parametrize(
    "extras",
    [
        (),
        ("qiskit,pyscf",),
        ("core", "pyscf"),
        ("qiskit", "pyscf"),
        ("pyscf", "pyscf"),
        ("pyscf", "unlisted"),
        ("pyscf", "qiskit;id"),
        (42,),
    ],
)
def test_invalid_sets_rejected_before_connecting(desktop, extras):
    with pytest.raises(ConfigError, match="registered"):
        drive(desktop, extras)
    assert not desktop.calls


def test_wrong_target_changed_profile_and_missing_acknowledgement(desktop, monkeypatch):
    with pytest.raises(ConfigError, match="alias changed"):
        drive(desktop, host="wrong")
    assert not desktop.calls
    desktop.ack = "ready"
    with pytest.raises(ConfigError, match="acknowledgement"):
        drive(desktop, check=True)
    desktop.ack = "compatible"
    with pytest.raises(ConfigError, match="acknowledgement"):
        drive(desktop)
    desktop.ack = None
    original = compute.get_target("G2")
    alternate = original.model_copy(update={"max_cores": 4})
    monkeypatch.setattr(compute, "get_target", Mock(side_effect=[original, original, alternate]))
    with pytest.raises(ConfigError, match="profile changed"):
        drive(desktop)
    assert worker_registry.current(original).wheel is None


def test_profile_changes_while_caching_prevent_any_upload(desktop, monkeypatch):
    original = compute.get_target("G2")
    alternate = original.model_copy(update={"max_cores": 2})
    monkeypatch.setattr(compute, "get_target", Mock(side_effect=[original, original, alternate]))
    monkeypatch.setattr(wheels, "assemble", Mock(return_value="1" * 64))
    with pytest.raises(ConfigError, match="profile changed"):
        drive(desktop, ("pyscf",), mode="offline")
    assert not desktop.calls
    assert worker_registry.current(original).wheel is None


@pytest.mark.parametrize(
    ("status", "msg"),
    [
        (52, "Package download failed"),
        (54, "No compatible binary distribution"),
        (56, "Dependency conflict"),
        (57, "Dependency check failed"),
        (58, "No compatible binary distribution"),
    ],
)
def test_no_ambiguous_failure_or_publication(desktop, status, msg):
    desktop.rc = status
    with pytest.raises(ConfigError, match=msg) as exc:
        drive(desktop, check=True)
    assert "private text" not in str(exc.value)
    assert worker_registry.current(compute.get_target("G2")).wheel is None


@pytest.fixture
def host(tmp_path, monkeypatch):
    """Run the actual on-host installer with only the subprocess children replaced."""
    if not sys.platform.startswith("linux"):
        pytest.skip("POSIX worker")
    state = SimpleNamespace(args=[], error="", n=0, home=tmp_path)
    popen = subprocess.Popen

    def fake(cmd, **kwargs):
        state.args.append((cmd, kwargs["env"].get("PIP_CONFIG_FILE")))
        if "venv" in cmd:
            folder = Path(cmd[-1])
            (folder / "bin").mkdir(parents=True)
            (folder / "bin/python").touch()
        code = "pass"
        if "install" in cmd and state.error:
            code = f"import sys;print({state.error!r});sys.exit(2)"
        return popen([sys.executable, "-I", "-B", "-c", code], **kwargs)

    def run(
        extra="pyscf,qiskit",
        layout="check",
        probes="pyscf,qiskit_nature",
        minors=ALL_MINORS,
        pinned=None,
    ):
        data = wheel()
        state.n += 1
        proof = "-"
        body = data
        if pinned:
            heading = (
                json.dumps(
                    ["3.12", [["pyscf-1-py3-none-any.whl", len(pinned), digest(pinned)]]]
                ).encode()
                + b"\n"
            )
            proof = digest(heading)
            body += heading + pinned
        args = [
            str(setup.SCRIPT),
            __version__,
            digest(data),
            extra,
            "5",
            f"{state.n:024x}",
            str(len(data)),
            proof,
            layout,
            probes,
            minors,
        ]
        mask = os.umask(0o077)
        try:
            with monkeypatch.context() as m:
                m.setenv("HOME", str(tmp_path))
                m.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(body)))
                m.setattr(sys, "argv", args)
                m.setattr(subprocess, "Popen", fake)
                if pinned:
                    m.setattr(sys, "version_info", RemotePython(3, 12))
                runpy.run_path(str(setup.SCRIPT), run_name="__main__")
        finally:
            os.umask(mask)

    state.run = run
    return state


def test_actual_temporary_resolution_install_verification_and_reuse(host, capsys):
    host.run()
    assert "compatible 0 0" in capsys.readouterr().out
    assert not (host.home / ".local").exists()
    args = host.args[1][0]
    assert "--dry-run" in args and "--ignore-installed" in args and "--only-binary=:all:" in args
    assert args[-1].endswith(".whl[pyscf,qiskit]")
    assert not Path(host.args[0][0][-1]).exists()
    host.run(layout="engines")
    selected = worker_registry.Runtime(wheel=digest(wheel()), extra="pyscf,qiskit")
    path = host.home / ".local/share/chemrefine/workers" / selected.key
    assert (path / ".ready").read_text() == "pyscf,qiskit"
    assert len(host.args) == 6
    assert "install" in host.args[3][0] and "--dry-run" not in host.args[3][0]
    assert "check" in host.args[4][0] and host.args[5][0][-2:] == ["pyscf", "qiskit_nature"]
    host.run(layout="engines")
    assert len(host.args) == 8
    (path / ".ready").write_text("qiskit")
    with pytest.raises(SystemExit) as err:
        host.run(layout="engines")
    assert err.value.code == 44


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("ResolutionImpossible: conflicting dependencies", 56),
        ("Could not find a version", 54),
        ("certificate verify failed", 52),
        ("other", 57),
    ],
)
def test_remote_dry_run_classifies_conflicts(host, capsys, message, expected):
    host.error = message + " private-text"
    with pytest.raises(SystemExit) as err:
        host.run()
    assert err.value.code == expected
    assert "private-text" not in capsys.readouterr().out
    assert not (host.home / ".local").exists()


def test_remote_offline_resolution_has_no_index_or_direct_urls(host):
    host.run(extra="pyscf", probes="pyscf", pinned=wheel())
    cmd, config = host.args[-1]
    assert "--dry-run" in cmd and "--no-index" in cmd and config == os.devnull
    for raw in (wheel("Requires-Dist: abc @ https://example.invalid/test.whl\n"), b"invalid"):
        with pytest.raises(SystemExit) as err:
            host.run(extra="pyscf", probes="pyscf", pinned=raw)
        assert err.value.code == 40


def test_remote_argument_checks(host):
    for kwargs in (
        {"extra": "pyscf,,test"},
        {"extra": "qiskit,pyscf"},
        {"extra": "pyscf,pyscf"},
        {"probes": "x;id"},
        {"pinned": wheel()},
    ):
        with pytest.raises(SystemExit) as err:
            host.run(**kwargs)
        assert err.value.code == 40
    with pytest.raises(SystemExit) as err:
        host.run(minors="1")
    assert err.value.code == 58 and not host.args


def test_combined_selector_is_readable_by_older_desktops_and_verifies_membership(desktop):
    target = compute.get_target("G2")
    drive(desktop)
    selected = worker_registry.current(target)
    folder = worker_registry._directory(target)
    for record in folder.glob("*.json"):
        assert json.loads(record.read_bytes())["extra"] == selected.label
    members = folder / (selected.key + ".engines")
    members.write_text(selected.model_copy(update={"extra": "mlip-orb,pyscf"}).model_dump_json())
    with pytest.raises(ConfigError, match="engines"):
        worker_registry.current(target)


def test_offline_resolution_reads_only_the_top_level_wheel_metadata(host):
    # Real setuptools wheels include vendored libraries with their own .dist-info folders.
    data = io.BytesIO(wheel())
    with zipfile.ZipFile(data, "a") as bundle:
        bundle.writestr("setuptools/_vendor/packaging-26.dist-info/METADATA", "Name: packaging")
    assert wheels.supported_minors(data.getvalue(), EXTRAS) == (11, 12, 13, 14)
    host.run(extra="pyscf", probes="pyscf", pinned=data.getvalue())
    with zipfile.ZipFile(data, "a") as bundle:
        bundle.writestr("ambiguous-1.dist-info/METADATA", "Name: ambiguous")
    with pytest.raises(SystemExit) as err:
        host.run(extra="pyscf", probes="pyscf", pinned=data.getvalue())
    assert err.value.code == 40
