"""Native-only license placement using synthetic files and a temporary profile store."""

from __future__ import annotations

import os
import stat
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from flask import Flask

from chemrefine import compute
from chemrefine.errors import ConfigError
from chemrefine.gui import program_links, program_picker, vendor_license

_NAME = "qchem.license.dat"
_GUIDE = {"license_name": _NAME}
_DATA = b"synthetic private bytes\n"
pytestmark = pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="POSIX picker")


@pytest.fixture
def copy(tmp_path, monkeypatch):
    home = tmp_path.resolve()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / "settings"))
    here = compute.get_target("here")
    base = home / "ChemRefine-Programs"
    base.mkdir(mode=0o700)
    root = base / ("qchem-" + "b" * 24)
    root.mkdir(mode=0o700)
    aux = root / "qcaux"
    aux.mkdir(mode=0o755)
    (aux / "license").mkdir(mode=0o755)
    wrapper = root / "bin/qchem"
    wrapper.parent.mkdir(mode=0o755)
    wrapper.touch(mode=0o700)
    paths = {"qchem": str(wrapper), "qc": str(root), "qcaux": str(aux)}
    program_links.save(here, "qchem", paths)
    source = home / "Downloads" / _NAME
    source.parent.mkdir(mode=0o700)
    source.write_bytes(_DATA)
    source.chmod(0o644)
    picker = Mock(return_value=str(source))
    monkeypatch.setattr(program_picker, "pick", picker)
    return SimpleNamespace(
        here=here,
        paths=paths,
        root=root,
        wrapper=wrapper,
        source=source,
        dest=aux / "license" / _NAME,
        picker=picker,
        place=lambda: vendor_license.place(here, "qchem", _GUIDE, paths),
    )


@pytest.mark.parametrize("mode", [0o400, 0o600, 0o644])
def test_copies_selected_local_file_privately_only_once(copy, mode):
    copy.source.chmod(mode)
    assert copy.place() is True
    copy.picker.assert_called_once_with("license")
    assert copy.dest.read_bytes() == copy.source.read_bytes() == _DATA
    assert stat.S_IMODE(copy.source.stat().st_mode) == mode
    assert stat.S_IMODE(copy.dest.stat().st_mode) == 0o600
    assert copy.dest.stat().st_nlink == 1 and not copy.dest.samefile(copy.source)
    assert list(copy.dest.parent.iterdir()) == [copy.dest]
    assert program_links.links(copy.here) == {"qchem": copy.paths}
    if mode != 0o400:
        copy.source.write_bytes(b"changed")
    with pytest.raises(ConfigError, match="already"):
        copy.place()
    copy.picker.assert_called_once()
    assert copy.dest.read_bytes() == _DATA


def test_native_selection_cancel_and_unavailable(copy):
    copy.picker.return_value = ""
    assert copy.place() is False
    copy.picker.return_value = None
    with pytest.raises(ConfigError, match="native"):
        copy.place()
    assert not list(copy.dest.parent.iterdir())


def test_picker_only_allows_one_native_license_file(monkeypatch):
    app = Flask(__name__)
    app.config["CHEMREFINE_NATIVE"] = True
    window = Mock()
    window.events.shown.is_set.return_value = True
    window.events.closed.is_set.return_value = False
    window.get_current_url.return_value = "http://localhost/"
    window.create_file_dialog.return_value = ("/Downloads/" + _NAME,)
    view = SimpleNamespace(windows=[window], FileDialog=SimpleNamespace(OPEN=7, FOLDER=9))
    monkeypatch.setitem(sys.modules, "webview", view)
    assert program_picker.pick("license") is None
    with app.test_request_context():
        assert program_picker.pick("license") == "/Downloads/" + _NAME
    window.create_file_dialog.assert_called_once_with(
        7, allow_multiple=False, file_types=("License (*.dat)",)
    )


def test_must_match_local_profile_and_complete_managed_install(copy):
    cluster = compute.Target(name="lab", kind="cluster", host="g2", max_cores=1)
    for target, program, guide, paths in (
        (cluster, "qchem", _GUIDE, copy.paths),
        (copy.here, "qchem", {}, copy.paths),
        (copy.here, "qchem", {"license_name": "../elsewhere"}, copy.paths),
        (copy.here, "orca", {"license_name": "orca.license.dat"}, copy.paths),
        (copy.here, "qchem", _GUIDE, {"qchem": str(copy.wrapper)}),
        (copy.here, "qchem", _GUIDE, dict(copy.paths, qcaux="/wrong")),
        (copy.here, "qchem", _GUIDE, dict(copy.paths, qchem="/wrong")),
    ):
        with pytest.raises(ConfigError):
            vendor_license.place(target, program, guide, paths)
    program_links.forget(copy.here, "qchem")
    with pytest.raises(ConfigError):
        copy.place()
    copy.picker.assert_not_called()
    assert not copy.dest.exists()


@pytest.mark.parametrize("name", ["qchem", "qchem-old", "qchem-" + "d" * 25])
def test_even_a_linked_prior_install_is_never_modified(copy, name):
    old = copy.root.rename(copy.root.with_name(name))
    paths = {"qchem": str(old / "bin/qchem"), "qc": str(old), "qcaux": str(old / "qcaux")}
    program_links.save(copy.here, "qchem", paths)
    with pytest.raises(ConfigError):
        vendor_license.place(copy.here, "qchem", _GUIDE, paths)
    copy.picker.assert_not_called()
    assert not list((old / "qcaux/license").iterdir())


@pytest.mark.parametrize("part", ["wrapper", "bin", "root", "aux", "licenses", "base", "dest"])
def test_destination_never_follows_links(copy, part):
    path = {
        "wrapper": copy.wrapper,
        "bin": copy.wrapper.parent,
        "root": copy.root,
        "aux": copy.dest.parent.parent,
        "licenses": copy.dest.parent,
        "base": copy.root.parent,
        "dest": copy.dest,
    }[part]
    other = path.with_name("other")
    if part != "dest":
        path.rename(other)
    path.symlink_to(other)
    with pytest.raises(ConfigError):
        copy.place()
    copy.picker.assert_not_called()
    assert not copy.dest.exists()


@pytest.mark.parametrize("part", ["base", "root", "aux", "licenses", "wrapper"])
def test_permission_guards(copy, part):
    path = {
        "base": copy.root.parent,
        "root": copy.root,
        "aux": copy.dest.parent.parent,
        "licenses": copy.dest.parent,
        "wrapper": copy.wrapper,
    }[part]
    path.chmod(0o755 if part == "base" else 0o600 if part == "wrapper" else 0o770)
    with pytest.raises(ConfigError):
        copy.place()
    copy.picker.assert_not_called()


@pytest.mark.parametrize(
    "problem",
    ["link", "parent", "name", "relative", "shared", "hardlink", "fifo", "empty", "oversize"],
)
def test_invalid_sources_are_never_read_or_disclosed(copy, problem):
    source = copy.source
    if problem == "link":
        source.rename(source.with_name("real"))
        source.symlink_to(source.with_name("real"))
    elif problem == "parent":
        source.parent.rename(source.parent.with_name("real"))
        source.parent.symlink_to(source.parent.with_name("real"))
    elif problem == "name":
        copy.picker.return_value = str(source.rename(source.with_name("secret.dat")))
    elif problem == "relative":
        copy.picker.return_value = _NAME
    elif problem == "shared":
        source.chmod(0o664)
    elif problem == "hardlink":
        source.with_name("second").hardlink_to(source)
    elif problem == "fifo":
        source.unlink()
        os.mkfifo(source)
    elif problem == "empty":
        source.write_bytes(b"")
    elif problem == "oversize":
        source.write_bytes(b"X" * (vendor_license._LIMIT + 1))
    with pytest.raises(ConfigError) as exc:
        copy.place()
    assert _DATA.decode() not in str(exc.value) and str(source.parent) not in str(exc.value)
    assert not list(copy.dest.parent.iterdir())


@pytest.mark.parametrize("kind", ["folder", "link", "existing"])
def test_recheck_after_native_dialog(copy, kind):
    def changed(_kind):
        if kind == "link":
            program_links.forget(copy.here, "qchem")
        elif kind == "folder":
            copy.dest.parent.rename(copy.root / "original")
            copy.dest.parent.mkdir(mode=0o700)
        else:
            copy.dest.write_bytes(b"existing")
        return str(copy.source)

    copy.picker.side_effect = changed
    with pytest.raises(ConfigError):
        copy.place()
    if kind == "existing":
        assert copy.dest.read_bytes() == b"existing"
    else:
        assert not copy.dest.exists()


def test_publication_does_not_replace_a_racing_writer(copy, monkeypatch):
    link = os.link

    def race(*args, **kwargs):
        copy.dest.write_bytes(b"racing writer")
        return link(*args, **kwargs)

    monkeypatch.setattr(os, "link", race)
    with pytest.raises(ConfigError, match="already"):
        copy.place()
    assert copy.dest.read_bytes() == b"racing writer"
    assert list(copy.dest.parent.iterdir()) == [copy.dest]


def test_full_disk_leaves_no_partial_license_or_ui_leak(copy, monkeypatch):
    monkeypatch.setattr(os, "fsync", Mock(side_effect=OSError("synthetic private bytes")))
    with pytest.raises(ConfigError) as exc:
        copy.place()
    assert "private bytes" not in str(exc.value)
    assert not list(copy.dest.parent.iterdir())


def test_source_changed_during_copy_is_rejected(copy, monkeypatch):
    fdopen = os.fdopen

    def replace_before_read(*args, **kwargs):
        reader = fdopen(*args, **kwargs)
        if os.path.samestat(os.fstat(args[0]), copy.source.stat()):
            copy.source.rename(copy.source.with_name("original"))
            copy.source.write_bytes(b"substituted")
        return reader

    monkeypatch.setattr(os, "fdopen", replace_before_read)
    with pytest.raises(ConfigError):
        copy.place()
    assert not list(copy.dest.parent.iterdir())


def test_substituted_staging_entry_is_never_published_or_removed(copy, monkeypatch):
    def changed(_fd):
        staged = next(copy.dest.parent.iterdir())
        staged.unlink()
        staged.write_bytes(b"substituted")

    monkeypatch.setattr(os, "fsync", changed)
    with pytest.raises(ConfigError):
        copy.place()
    assert not copy.dest.exists()
    assert [f.read_bytes() for f in copy.dest.parent.iterdir()] == [b"substituted"]
