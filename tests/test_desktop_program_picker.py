"""Exercise native selection with a fake window and previews with inert local files."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from flask import Flask

from chemrefine.errors import ConfigError
from chemrefine.gui import program_picker as picker

_ORIGIN = "http://127.0.0.1:37811/"
_SCRIPT = r"qcinstall\.sh"


@pytest.fixture
def window(monkeypatch):
    app = Flask(__name__)
    app.config["CHEMREFINE_NATIVE"] = True
    window = Mock()
    window.events.shown.is_set.return_value = True
    window.events.closed.is_set.return_value = False
    window.get_current_url.return_value = _ORIGIN + "#launch=private"
    view = SimpleNamespace(windows=[window], FileDialog=SimpleNamespace(OPEN=10, FOLDER=20))
    monkeypatch.setitem(sys.modules, "webview", view)
    with app.test_request_context("/api/compute/tools", method="POST", base_url=_ORIGIN):
        yield app, view, window


def test_dialog_requires_a_native_request_and_an_already_loaded_renderer(window, monkeypatch):
    app, _, w = window
    app.config["CHEMREFINE_NATIVE"] = False
    assert picker.pick("folder") is None
    app.config["CHEMREFINE_NATIVE"] = True
    with monkeypatch.context() as patch:
        patch.setattr(sys, "platform", "win32")
        assert picker.pick("installer") is None
        with pytest.raises(ConfigError, match="macOS"):
            picker.installer_preview("/tmp/qcinstall.sh", _SCRIPT)
    monkeypatch.delitem(sys.modules, "webview")
    assert picker.pick("installer") is None
    assert "webview" not in sys.modules
    assert not w.mock_calls


def test_background_or_wrong_window_never_opens_a_dialog(window):
    _, view, w = window
    with pytest.raises(ConfigError):
        picker.pick("save")
    for view.windows in ([], [w, w]):
        assert picker.pick("folder") is None
    view.windows = [w]
    w.events.shown.is_set.return_value = False
    assert picker.pick("folder") is None
    w.events.shown.is_set.return_value = True
    w.events.closed.is_set.return_value = True
    assert picker.pick("folder") is None
    w.events.closed.is_set.return_value = False
    for origin in (None, "https://example.org/", _ORIGIN + "elsewhere", "http://127.0.0.1:9/"):
        w.get_current_url.return_value = origin
        assert picker.pick("folder") is None
    w.create_file_dialog.assert_not_called()


def test_one_choice_cancel_navigation_and_backend_failure(window):
    _, _, w = window
    dialog = w.create_file_dialog
    dialog.return_value = ["/Applications/ORCA 6"]
    assert picker.pick("folder") == "/Applications/ORCA 6"
    dialog.assert_called_once_with(20, allow_multiple=False, file_types=())
    dialog.return_value = ("/Downloads/qcinstall.sh",)
    assert picker.pick("installer") == "/Downloads/qcinstall.sh"
    dialog.assert_called_with(10, allow_multiple=False, file_types=("Installer (*.run;*.sh)",))
    w.get_current_url.side_effect = [_ORIGIN, "https://elsewhere.example/"]
    assert picker.pick("installer") == ""
    w.get_current_url.side_effect = None
    dialog.side_effect = [OSError("private path"), None, ()]
    assert picker.pick("installer") is None
    assert picker.pick("installer") == ""
    assert picker.pick("folder") == ""


def test_single_modal_and_sanitized_errors(window):
    _, _, w = window

    def second_dialog(*args, **kwargs):
        with pytest.raises(ConfigError, match="Finish"):
            picker.pick("folder")
        return ("/Downloads/qcinstall.sh",)

    w.create_file_dialog.side_effect = second_dialog
    assert picker.pick("installer") == "/Downloads/qcinstall.sh"
    assert w.create_file_dialog.call_count == 1
    w.create_file_dialog.side_effect = None
    for invalid in (["/private", "/other"], ["private"], ["/private\nx"], "/private", [None]):
        w.create_file_dialog.return_value = invalid
        with pytest.raises(ConfigError, match="Choose one") as exc:
            picker.pick("folder")
        assert "private" not in str(exc.value)


@pytest.fixture
def downloads(tmp_path):
    folder = tmp_path.resolve() / "Vendor downloads (1)"
    folder.mkdir(mode=0o700)
    return folder


@pytest.mark.parametrize(
    ("platform", "name", "pattern"),
    [
        ("linux", "qcinstall.sh", _SCRIPT),
        ("darwin", "orca_6_1_0_arm64 (1).run", r"(?i:orca[0-9a-z._+() -]*\.run)"),
    ],
)
def test_command_is_only_quoted_text_for_the_reviewed_file(
    downloads, monkeypatch, platform, name, pattern
):
    installer = downloads / name
    installer.write_text("inert sample")
    installer.chmod(0o644)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(subprocess, "Popen", Mock(side_effect=AssertionError))
    monkeypatch.setattr(os, "system", Mock(side_effect=AssertionError))
    text = picker.installer_preview(str(installer), pattern)
    assert shlex.split(text) == [
        "cd",
        str(downloads),
        "&&",
        "/bin/chmod",
        "u+x",
        str(installer),
        "&&",
        str(installer),
    ]
    assert text.count(shlex.quote(str(installer))) == 2
    assert installer.stat().st_mode & 0o777 == 0o644
    assert installer.read_text() == "inert sample"
    assert list(downloads.iterdir()) == [installer]


def test_preview_rejects_shell_and_pattern_mismatches(downloads):
    for invalid in (
        "qcinstall.sh",
        "~/qcinstall.sh",
        "https://example.org/qcinstall.sh",
        "/private/../qcinstall.sh",
        "/private\n/qcinstall.sh",
        "/private;echo/qcinstall.sh",
        "/private/$(date)/qcinstall.sh",
        "/private//qcinstall.sh",
        "/private/'/qcinstall.sh",
        "/private/\u202e/qcinstall.sh",
    ):
        with pytest.raises(ConfigError) as exc:
            picker.installer_preview(invalid, _SCRIPT)
        assert "private" not in str(exc.value)
    for name, pattern in (
        ("qcinstall.sh.sh", _SCRIPT),
        ("wrongqcinstall.sh", _SCRIPT),
        ("qcinstall.py", r".*"),
        ("qcinstall.sh", r"orca.*\.run"),
    ):
        p = downloads / name
        p.touch(mode=0o600)
        with pytest.raises(ConfigError, match="filename"):
            picker.installer_preview(str(p), pattern)


def test_preview_rejects_shared_changed_and_linked_files(downloads, monkeypatch):
    installer = downloads / "qcinstall.sh"

    def refused(file=installer):
        with pytest.raises(ConfigError, match="own") as exc:
            picker.installer_preview(str(file), _SCRIPT)
        assert str(downloads) not in str(exc.value)

    refused()
    installer.mkdir()
    refused()
    installer.rmdir()
    installer.touch(mode=0o600)
    alias = downloads.parent / "alias"
    alias.symlink_to(downloads, target_is_directory=True)
    refused(alias / installer.name)
    other = downloads / "original"
    other.hardlink_to(installer)
    refused()
    installer.unlink()
    installer.symlink_to(other)
    refused()
    installer.unlink()
    installer.touch(mode=0o600)
    for mode in (0o620, 0o602):
        installer.chmod(mode)
        refused()
    installer.chmod(0o600)
    downloads.chmod(0o770)
    refused()
    downloads.chmod(0o700)
    monkeypatch.setattr(os, "geteuid", lambda: installer.stat().st_uid + 1)
    refused()
