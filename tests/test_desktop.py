"""Local desktop bootstrap, renderer guards and browser fallback without a native display."""

from __future__ import annotations

import http.client
import json
import logging
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import urlsplit

import pytest

from chemrefine import desktop, platforms
from chemrefine.gui import app, serve

_TOKEN = {"X-ChemRefine-Token": "session-secret"}
_CODE = {"X-ChemRefine-Launch": "temporary"}


def test_bootstrap_code_is_single_use_and_confined_to_one_route(monkeypatch):
    client = app.create_app(token="session-secret", launch_code="temporary").test_client()
    with client.get("/") as response:
        assert "session-secret" not in response.text
    assert client.get("/api/compute", headers=_CODE).status_code == 401
    assert client.head("/api/bootstrap", headers=_CODE).status_code == 401
    wrong = {"X-ChemRefine-Launch": "bad"}
    assert client.get("/api/bootstrap", headers=wrong).status_code == 401
    response = client.get("/api/bootstrap", headers=_CODE)
    assert response.status_code == 200
    assert response.cache_control.no_store
    assert response.get_json()["session_token"] == "session-secret"
    assert client.get("/api/bootstrap", headers=_CODE).status_code == 401
    assert "session_token" not in client.get("/api/bootstrap", headers=_TOKEN).get_json()
    assert client.post("/api/desktop/ping", headers=_TOKEN).status_code == 204
    assert client.post("/api/desktop/ping", headers=_CODE).status_code == 401

    clock = Mock(return_value=0)
    monkeypatch.setattr(app, "time", SimpleNamespace(monotonic=clock))
    stale = app.create_app(token="session-secret", launch_code="temporary").test_client()
    clock.return_value = 121
    assert stale.get("/api/bootstrap", headers=_CODE).status_code == 401


@pytest.mark.parametrize("browser", [False, True])
def test_ephemeral_server_owns_its_socket_and_never_logs_secrets(caplog, tmp_path, browser):
    """Run the actual loopback server with no external network calls."""
    config = tmp_path / "study with spaces.yaml"
    config.write_text("steps: []\n", encoding="utf-8")
    with serve.desktop_session(browser=browser, config_path=config) as (url, pulse):
        parsed = urlsplit(url)
        assert parsed.hostname == "127.0.0.1" and parsed.port and not parsed.query
        code = parsed.fragment.removeprefix("launch=")
        connection = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=4)
        try:
            connection.request("GET", "/")
            index = connection.getresponse()
            assert (
                index.status == 200
                and "object-src 'none'" in index.headers["Content-Security-Policy"]
            )
            assert index.headers["Referrer-Policy"] == "no-referrer"
            assert code.encode() not in index.read() and not pulse.is_set()
            connection.request("GET", "/api/bootstrap", headers={"X-ChemRefine-Launch": code})
            response = connection.getresponse()
            payload = json.loads(response.read())
            assert response.status == 200 and pulse.is_set() is browser
            assert payload["desktop"] and payload["heartbeat"] is browser
            assert payload["initial"]["path"] == str(config)
            assert payload["initial"]["yaml_text"] == "steps: []\n"
            assert payload["capabilities"] == platforms.capabilities()
            assert payload["session_token"] not in url
            assert code not in caplog.text and payload["session_token"] not in caplog.text
        finally:
            connection.close()
    with pytest.raises(OSError):
        connection.connect()


def test_windows_routes_refuse_before_dispatch_and_leave_editing_available(monkeypatch):
    flags = {
        "system": "Windows",
        "native_windows": True,
        "run": False,
        "slurm": False,
        "pools": False,
        "cloud": False,
        "remote": False,
        "wsl": True,
        "message": "Use WSL.",
    }
    monkeypatch.setattr(platforms, "capabilities", lambda: flags)
    client = app.create_app(token="session-secret").test_client()
    assert client.get("/api/bootstrap", headers=_TOKEN).get_json()["capabilities"] == flags
    assert (
        client.post("/api/parse", headers=_TOKEN, json={"yaml_text": "steps: []"}).status_code
        == 200
    )
    for route in (
        "run",
        "compute/launch",
        "compute/recover",
        "compute/down",
        "compute/check-cloud",
        "compute/plan",
        "pools/plan",
        "pools/launch",
        "pools/recover",
        "pools/stop",
        "remote/launch",
        "remote/recover",
    ):
        response = client.post("/api/" + route, headers=_TOKEN, json={})
        assert response.status_code == 400 and response.get_json()["error"] == "Use WSL."
    flags["message"] = ""
    failure = client.post("/api/remote/launch", headers=_TOKEN, json={})
    assert "host tools" in failure.get_json()["error"]


def test_windows_exclusive_socket_and_browser_error(monkeypatch):
    sock = Mock()
    monkeypatch.setattr(serve, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(serve.socket, "SO_EXCLUSIVEADDRUSE", -1, raising=False)
    monkeypatch.setattr(serve.socket, "socket", Mock(return_value=sock))
    assert serve._listener(0) is sock
    sock.setsockopt.assert_called_once_with(serve.socket.SOL_SOCKET, -1, 1)
    sock.bind.assert_called_once_with(("127.0.0.1", 0))
    monkeypatch.setattr(serve.webbrowser, "open", Mock(side_effect=OSError("PRIVATE")))
    assert not serve.open_browser_window("http://127.0.0.1:3001/")


class _Loaded:
    """Minimal callback registration surface of a native window."""

    def __iadd__(self, callback):
        self.callback = callback
        return self


@pytest.fixture
def ui(monkeypatch):
    """Make every window and process an explicit test double."""
    urls: list[str] = []
    pulse = Mock()
    pulse.wait.side_effect = [True, False]

    @contextmanager
    def session(*, browser, config_path):
        urls.append(f"http://127.0.0.1:{3000 + len(urls)}/#launch=PRIVATE")
        yield urls[-1], pulse

    monkeypatch.setenv("DISPLAY", ":1")
    monkeypatch.setattr(serve, "desktop_session", session)
    opener = Mock(return_value=True)
    monkeypatch.setattr(serve, "open_browser_window", opener)
    view = Mock(settings={})
    native = view.create_window.return_value
    native.events.loaded = _Loaded()
    monkeypatch.setattr(desktop, "import_module", lambda name: view)
    return view, native, opener, pulse, urls


def test_one_private_window_no_bridge_and_foreign_navigation_closes(ui):
    view, native, opener, _, urls = ui
    assert desktop.main() == 0
    assert len(urls) == 1
    view.create_window.assert_called_once()
    assert view.create_window.call_args.kwargs["js_api"] is None
    assert view.create_window.call_args.kwargs["url"] == urls[0]
    view.start.assert_called_once_with(debug=False, private_mode=True, http_server=False)
    assert view.settings["ALLOW_FILE_URLS"] is False
    assert view.settings["REMOTE_DEBUGGING_PORT"] is None
    assert view.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] is True
    native.get_current_url.return_value = urls[0].partition("#")[0]
    native.events.loaded.callback()
    native.destroy.assert_not_called()
    native.get_current_url.return_value = "http://127.0.0.1:3000.invalid/"
    native.events.loaded.callback()
    native.destroy.assert_called_once()
    opener.assert_not_called()


def test_explicit_browser_skips_native_renderer(ui, monkeypatch, tmp_path):
    """Opening the full desktop directly in the browser keeps the requested config."""
    view, _, opener, pulse, urls = ui
    session = Mock(wraps=serve.desktop_session)
    monkeypatch.setattr(serve, "desktop_session", session)
    config = tmp_path / "input.yaml"
    assert desktop.main(config_path=config, browser=True) == 0
    session.assert_called_once_with(browser=True, config_path=config)
    view.create_window.assert_not_called()
    opener.assert_called_once_with(urls[0])
    assert pulse.wait.call_count == 2


def test_renderer_failure_has_a_new_session_and_idle_listener_expires(ui, caplog, capsys):
    view, _, opener, pulse, urls = ui
    view.start.side_effect = RuntimeError("PRIVATE")
    before = logging.getLogger("pywebview").disabled
    assert desktop.main() == 0
    assert logging.getLogger("pywebview").disabled == before
    assert urls[0] != urls[1]
    opener.assert_called_once_with(urls[1])
    pulse.clear.assert_called_once()
    assert pulse.wait.call_count == 2
    assert "PRIVATE" not in caplog.text + capsys.readouterr().err


def test_missing_renderer_and_no_browser_or_server(monkeypatch, ui, capsys):
    _, _, opener, _, _ = ui
    monkeypatch.setattr(desktop, "import_module", Mock(side_effect=ImportError))
    opener.return_value = False
    assert desktop.main() == 1
    assert "--no-browser" in capsys.readouterr().err
    monkeypatch.setattr(serve, "desktop_session", Mock(side_effect=OSError))
    assert desktop.main() == 1
    assert "loopback" in capsys.readouterr().err


def test_terminal_free_launch_errors_and_headless_linux(monkeypatch, caplog):
    messagebox = Mock()
    monkeypatch.setattr(desktop, "sys", SimpleNamespace(platform="win32", stderr=None))
    monkeypatch.setattr(desktop, "import_module", lambda name: messagebox)
    assert desktop._notify("No browser") == 1
    messagebox.windll.user32.MessageBoxW.assert_called_once_with(
        None, "No browser", "ChemRefine", 16
    )
    monkeypatch.setattr(desktop, "sys", SimpleNamespace(platform="linux", stderr=None))
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert desktop.main() == 1
    assert "No graphical display" in caplog.text


def test_missing_extra_is_actionable(without_extra, capsys):
    without_extra("flask", "waitress", "werkzeug", purge=("chemrefine.gui",))
    assert desktop.main() == 1
    assert "chemrefine[desktop]" in capsys.readouterr().err
