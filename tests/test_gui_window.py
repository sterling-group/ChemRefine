"""Exercise GUI mode selection without opening windows, sockets or browser sessions."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from chemrefine import desktop
from chemrefine.cli import app
from chemrefine.gui import serve


@pytest.fixture
def launchers(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock]:
    """Keep the real CLI and environment checks, intercept both launch routes."""
    window, builder = Mock(return_value=0), Mock(return_value=None)
    monkeypatch.setattr(desktop, "main", window)
    monkeypatch.setattr(serve, "launch", builder)
    return window, builder


@pytest.mark.parametrize("browser", [False, True])
@pytest.mark.parametrize("preload", [False, True])
def test_local_gui_opens_desktop(launchers, browser, preload, tmp_path: Path, monkeypatch):
    """Both window modes preserve a literal tilde and spaces in relative config paths."""
    window, builder = launchers
    monkeypatch.chdir(tmp_path)
    args = ["gui"]
    config = None
    if preload:
        config = tmp_path / "~" / "my study.yaml"
        config.parent.mkdir()
        config.write_text("steps: []\n", encoding="utf-8")
        args.append("./~/my study.yaml")
    if browser:
        args.append("--browser")
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    window.assert_called_once_with(config_path=config, browser=browser)
    builder.assert_not_called()


def test_gui_propagates_desktop_failure(launchers):
    """An unsuccessful desktop startup must not silently launch another server."""
    window, builder = launchers
    window.return_value = 1
    result = CliRunner().invoke(app, ["gui"])
    assert result.exit_code == 1
    window.assert_called_once_with(config_path=None, browser=False)
    builder.assert_not_called()


@pytest.mark.parametrize(
    ("args", "port", "open_browser"),
    [
        (["--no-browser"], None, False),
        (["--port", "0"], 0, True),
        (["--port", "8312"], 8312, True),
        (["--port", "8312", "--no-browser"], 8312, False),
    ],
)
def test_server_flags_keep_the_builder(launchers, args, port, open_browser):
    """Even port zero is an explicit request for the ordinary loopback server."""
    window, builder = launchers
    result = CliRunner().invoke(app, ["gui", *args])
    assert result.exit_code == 0, result.output
    window.assert_not_called()
    builder.assert_called_once_with(None, port=port, open_browser=open_browser)


@pytest.mark.parametrize("option", ["--no-browser", "--port"])
def test_browser_rejects_server_flags(launchers, option, caplog):
    window, builder = launchers
    args = [option, "0"] if option == "--port" else [option]
    result = CliRunner().invoke(app, ["gui", "--browser", *args], color=False)
    assert result.exit_code == 2
    message = result.output + caplog.text
    assert "--browser" in message and option in message
    window.assert_not_called()
    builder.assert_not_called()


@pytest.mark.parametrize("context", ["SSH_CONNECTION", "SSH_TTY", "headless"])
@pytest.mark.parametrize("browser", [False, True])
def test_remote_or_headless_gui_never_starts_desktop(
    launchers, context, browser, monkeypatch, caplog
):
    """SSH with display forwarding must retain the restricted builder's privileges."""
    window, builder = launchers
    if context == "headless":
        monkeypatch.setattr(desktop, "sys", SimpleNamespace(platform="linux"))
        monkeypatch.delenv("DISPLAY", raising=False)
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    else:
        monkeypatch.setenv(context, "remote")
    args = ["gui", "--browser"] if browser else ["gui"]
    result = CliRunner().invoke(app, args, color=False)
    window.assert_not_called()
    if browser:
        assert result.exit_code == 2
        assert "--browser" in result.output + caplog.text
        builder.assert_not_called()
    else:
        assert result.exit_code == 0, result.output
        # Keep the builder's display detection and automatic SSH instructions.
        builder.assert_called_once_with(None, port=None, open_browser=True)


@pytest.mark.parametrize(
    ("platform", "wayland"),
    [("darwin", False), ("win32", False), ("linux", True)],
)
def test_local_desktop_without_x11(launchers, monkeypatch, platform, wayland):
    """A missing DISPLAY must not divert Mac, Windows or Wayland to the web builder."""
    window, builder = launchers
    monkeypatch.setattr(desktop, "sys", SimpleNamespace(platform=platform))
    monkeypatch.delenv("DISPLAY", raising=False)
    if wayland:
        monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    result = CliRunner().invoke(app, ["gui"])
    assert result.exit_code == 0, result.output
    window.assert_called_once_with(config_path=None, browser=False)
    builder.assert_not_called()
