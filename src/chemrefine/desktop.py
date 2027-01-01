"""Single-window ChemRefine launcher. No Python bridge or remote web content is needed."""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import Any


def _notify(message: str) -> int:
    """Report startup failures even when a desktop shortcut has no console attached."""
    if sys.stderr is not None:
        print(message, file=sys.stderr)
    elif sys.platform == "win32":
        import_module("ctypes").windll.user32.MessageBoxW(None, message, "ChemRefine", 0x10)
    else:
        logging.getLogger(__name__).error(message)
    return 1


def _window(view: Any, url: str, closing: Callable[[bool], None] | None = None) -> None:
    """Expose no native API, keep external links outside and reject foreign documents."""
    origin = url.partition("#")[0]
    view.settings["ALLOW_FILE_URLS"] = False
    view.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
    view.settings["OPEN_DEVTOOLS_IN_DEBUG"] = False
    view.settings["REMOTE_DEBUGGING_PORT"] = None
    window = view.create_window(
        "ChemRefine",
        url=url,
        width=1280,
        height=850,
        min_size=(480, 480),
        background_color="#f6f7f9",
        text_select=True,
        js_api=None,
    )

    def check_document() -> None:
        """Close the webview if the renderer allowed a navigation outside the GUI."""
        if (window.get_current_url() or "").partition("#")[0] != origin:
            if closing:
                closing(False)
            window.destroy()

    window.events.loaded += check_document
    if closing:
        window.events.closing += lambda: closing(True)
    view.start(debug=False, private_mode=True, http_server=False)


def _native(serve: Any, config_path: Path | None) -> None:
    """Start the optional renderer on the main thread without logging the launch code."""
    logger = logging.getLogger("pywebview")
    disabled = logger.disabled
    logger.disabled = True
    try:
        view = import_module("webview")
        with serve.desktop_session(browser=False, config_path=config_path) as (url, pulse):
            closing = pulse.closing if isinstance(pulse, serve.DesktopPulse) else None
            _window(view, url, closing)
    finally:
        logger.disabled = disabled


def _browser(serve: Any, config_path: Path | None) -> int:
    """Give fallback its own session. Stop the listener when the tab stops checking in."""
    with serve.desktop_session(browser=True, config_path=config_path) as (url, heartbeat):
        if not serve.open_browser_window(url):
            return _notify("No graphical browser opened. Try chemrefine gui --no-browser.")
        while heartbeat.wait(timeout=180):
            heartbeat.clear()
    return 0


def has_display() -> bool:
    """Recognize a graphical login without importing a native renderer."""
    return not sys.platform.startswith("linux") or bool(
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    )


def main(*, config_path: Path | None = None, browser: bool = False) -> int:
    """Open the desktop in a private window, or in the browser on request or failure."""
    try:
        from chemrefine.gui import serve
    except ImportError:
        return _notify("Install the desktop dependencies with pip install 'chemrefine[desktop]'.")
    if not has_display():
        return _notify("No graphical display. Use chemrefine gui --no-browser for SSH access.")
    if not browser:
        try:
            _native(serve, config_path)
        except (Exception, SystemExit):
            # Renderer startup can raise SystemExit. Discard the private URL and
            # give the browser a fresh session without logging the exception.
            logging.getLogger(__name__).info("Window unavailable. Trying the default browser.")
        else:
            return 0
    try:
        return _browser(serve, config_path)
    except OSError:
        return _notify("Cannot start the local ChemRefine server. Check loopback access.")
