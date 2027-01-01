"""Local multi-engine installs, resolver checks and previous-copy selection."""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from chemrefine import __version__, runtime
from chemrefine import environments as env
from chemrefine.engines import _provision
from chemrefine.errors import ConfigError

PAIR = ("pyscf", "qiskit")


@pytest.fixture
def desktop(tmp_path, monkeypatch):
    """Emulate a verified app with a small, genuine metadata set and no network."""
    home = tmp_path / "private"
    python = tmp_path / "App Support" / "python"
    wheel = python / "chemrefine-wheel" / f"chemrefine-{__version__}-py3-none-any.whl"
    wheel.parent.mkdir(parents=True)
    metadata = (
        f"Metadata-Version: 2.3\nName: chemrefine\nVersion: {__version__}\n"
        "Provides-Extra: pyscf\nProvides-Extra: qiskit\nProvides-Extra: mlip-orb\n"
        "Requires-Dist: numpy; extra == 'pyscf'\n"
        "Requires-Dist: scipy; extra == 'qiskit'\n"
        "Requires-Dist: flask; extra == 'mlip-orb'\n"
        "Requires-Dist: orb-models; extra == 'mlip-orb' and python_version >= '3.13'\n"
    )
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr(f"chemrefine-{__version__}.dist-info/METADATA", metadata)
    manifest = {
        "version": __version__,
        "application": {
            "wheel": wheel.name,
            "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        },
    }
    (python.parent / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setenv("CHEMREFINE_PYTHON", sys.executable)
    monkeypatch.setenv("CHEMREFINE_HOME", str(home))
    monkeypatch.setenv("PIP_INDEX_URL", "https://forbidden.invalid/secret")
    monkeypatch.setattr(env.runtime, "require_execution", lambda: None)
    monkeypatch.setattr(env.runtime, "windows", lambda: False)
    monkeypatch.setattr(
        env,
        "sys",
        SimpleNamespace(
            platform="linux", version_info=(3, 12), executable=sys.executable, prefix=str(python)
        ),
    )
    monkeypatch.setattr(env, "_pinned", lambda _: False)
    state = SimpleNamespace(
        home=home, wheel=wheel, cmds=[], events=[], error=b"", fail_verify=False
    )

    def run(args, **kw):
        state.cmds.append(args)
        assert "PIP_INDEX_URL" not in kw["env"]
        if "venv" in args:
            py = runtime.env_python(Path(args[-1]))
            py.parent.mkdir()
            py.touch()
        if "--dry-run" in args and state.error:
            return SimpleNamespace(returncode=1, stderr=state.error)
        return SimpleNamespace(returncode=int(state.fail_verify and "-c" in args))

    monkeypatch.setattr(env.subprocess, "run", run)
    return state


def test_combined_check_does_not_select_or_install(desktop):
    env.check_set(PAIR, desktop.events.append)
    create, check = desktop.cmds
    assert "venv" in create and not Path(create[-1]).exists()
    assert {"--ignore-installed", "--dry-run", "--only-binary=:all:", "--isolated"} <= set(check)
    assert check[-1] == f"chemrefine[pyscf,qiskit] @ {desktop.wheel.as_uri()}"
    assert not desktop.home.exists()


def test_shared_selection_repair_restore_and_verify(desktop):
    home = desktop.home
    notify = desktop.events.append
    original = Path(env.install_set(("pyscf",), notify))
    assert (original.parent.parent / "active").read_text() == original.parent.name
    desktop.cmds.clear()
    shared = Path(env.install_set(PAIR, notify))
    create, install, check, imports = desktop.cmds
    assert "venv" in create
    assert "chemrefine[pyscf,qiskit] @" in install[-1] and "--dry-run" not in install
    assert check[-1] == "check" and imports[-2:] == ["pyscf", "qiskit_nature"]
    assert all(_provision.backend_env_path(name) == shared for name in PAIR)
    assert (shared / ".ready").read_text() == __version__
    for name in PAIR:
        env.manage("verify", name, "", notify)
        assert desktop.cmds[-1][0] == str(runtime.env_python(shared))
    rows = {r["extra"]: r for r in env.inventory()["packages"]}
    assert {rows[n]["path"] for n in PAIR} == {str(shared)}
    assert rows["pyscf"]["previous"] == [original.parent.name]
    assert rows["qiskit"]["previous"] == []
    env.manage("install", "pyscf", "", notify)
    assert env.selected(home, "pyscf") != shared
    assert env.selected(home, "qiskit") == shared
    assert (
        shared.parent.name
        in next(r for r in env.inventory()["packages"] if r["extra"] == "pyscf")["previous"]
    )
    env.manage("restore", "pyscf", shared.parent.name, notify)
    assert env.selected(home, "pyscf") == shared
    env.manage("restore", "pyscf", original.parent.name, notify)
    assert env.selected(home, "pyscf") == original
    assert env.selected(home, "qiskit") == shared
    with pytest.raises(ConfigError, match="unsafe"):
        env.manage("restore", "mlip-mace", shared.parent.name, notify)


def test_failed_import_or_publication_never_switches_a_member(desktop, monkeypatch):
    saved = Path(env.install_set(PAIR, desktop.events.append))
    desktop.fail_verify = True
    with pytest.raises(ConfigError, match="import"):
        env.install_set(PAIR, desktop.events.append)
    assert all(env.selected(desktop.home, name) == saved for name in PAIR)
    assert not Path(desktop.cmds[-4][-1]).exists()
    with pytest.raises(ConfigError, match="import"):
        env.manage("restore", "qiskit", saved.parent.name, desktop.events.append)
    assert saved.is_dir()
    desktop.fail_verify = False
    original = env.io.write_tree_file

    def fail_index(path, *args, **kwargs):
        if path.name == "selections.json":
            raise ConfigError("publication failed")
        original(path, *args, **kwargs)

    monkeypatch.setattr(env.io, "write_tree_file", fail_index)
    with pytest.raises(ConfigError, match="publication failed"):
        env.install_set(PAIR, desktop.events.append)
    assert all(env.selected(desktop.home, name) == saved for name in PAIR)


def test_check_uses_locked_wheels_without_online_fallback(desktop, monkeypatch):
    monkeypatch.setattr(env, "_pinned", lambda extra: extra == "pyscf")

    def locked(extra, folder, notify):
        assert extra == "pyscf"
        notify("verified", 1, 1)
        return [str(folder / "numpy.whl")]

    monkeypatch.setattr(env.worker_wheels, "prepare_local", locked)
    env.check_set(("pyscf",), desktop.events.append)
    args = desktop.cmds[-1]
    assert "--no-index" in args and "--no-deps" not in args and "--index-url" not in args
    assert args[-1].endswith("numpy.whl") and "--dry-run" in args
    env.check_set(PAIR, desktop.events.append)
    assert "--index-url" in desktop.cmds[-1] and "--no-index" not in desktop.cmds[-1]


@pytest.mark.parametrize(
    ("detail", "message"),
    [
        (b"resolutionimpossible", "Dependency conflict"),
        (b"no matching distribution", "No compatible binary"),
        (b"no space left", "Insufficient space"),
        (b"certificate error No matching distribution", "network"),
        (b"unknown", "Dependency check failed"),
    ],
)
def test_sanitized_pip_failure(desktop, detail, message):
    desktop.error = b"ERROR: " + detail + b" https://forbidden.invalid/secret"
    with pytest.raises(ConfigError, match=message) as err:
        env.check_set(PAIR, desktop.events.append)
    assert "forbidden" not in str(err.value)
    assert not Path(desktop.cmds[0][-1]).exists() and not desktop.home.exists()


@pytest.mark.parametrize(
    "value", [(), ("pyscf", "pyscf"), ("../fake",), ("qiskit", "pyscf"), ("missing",)]
)
def test_reject_untrusted_or_noncanonical_groups(desktop, value):
    with pytest.raises(ConfigError, match="registered"):
        env.check_set(value, desktop.events.append)
    assert not desktop.cmds


def test_macos_venv_and_metadata_checks(desktop, monkeypatch):
    monkeypatch.setattr(env.sys, "platform", "darwin")

    def build(folder, notify):
        py = runtime.env_python(folder)
        py.parent.mkdir()
        py.symlink_to(sys.executable)

    spy = Mock(side_effect=build)
    monkeypatch.setattr(env, "prepare_macos", spy)
    env.check_set(PAIR, desktop.events.append)
    folder = Path(env.install_set(PAIR, desktop.events.append))
    assert spy.call_count == 2 and runtime.env_python(folder).is_symlink()
    with pytest.raises(ConfigError, match="Python version"):
        env.check_set(("mlip-orb",), desktop.events.append)
    desktop.wheel.write_bytes(b"changed")
    with pytest.raises(ConfigError, match="wheel changed"):
        env.check_set(PAIR, desktop.events.append)


def test_unsafe_selections_are_rejected(desktop, tmp_path):
    folder = Path(env.install_set(PAIR, desktop.events.append))
    index = folder.parents[2] / "selections.json"
    index.write_text('{"active":{"pyscf":"../../elsewhere"}}')
    with pytest.raises(ConfigError, match="permissions"):
        env.selected(desktop.home, "pyscf")
    index.unlink()
    index.symlink_to(tmp_path / "no-target")
    with pytest.raises(ConfigError, match="permissions"):
        env.selected(desktop.home, "pyscf")
    index.unlink()
    index.parent.joinpath(".combined").rename(tmp_path / "old")
    index.parent.joinpath(".combined").symlink_to(tmp_path / "old", target_is_directory=True)
    with pytest.raises(ConfigError, match="without links"):
        env.install_set(PAIR, desktop.events.append)
