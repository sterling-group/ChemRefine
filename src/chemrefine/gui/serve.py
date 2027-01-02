"""Launch ChemRefine on loopback with a fresh per-session authorization token.

Automatic launches receive a short-lived code in a URL fragment. Only the
first authenticated bootstrap can exchange it for an API token. A manual
launch prints its connection link directly to the terminal for SSH forwarding.
The server logs never need the connection URL or the session credentials.

Import waitress here so the CLI can give an install hint for a missing GUI extra.
"""

from __future__ import annotations

import hashlib
import logging
import os
import secrets
import socket
import sys
import threading
import webbrowser
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from waitress import wasyncore
from waitress.server import create_server

from chemrefine.gui.app import create_app
from chemrefine.slurm import current_user

logger = logging.getLogger(__name__)

_PORT_BASE = 20000
"""Bottom of the personal-port window — below Linux's ephemeral range (32768-60999), so
a long-lived listener never trips over a transient outgoing socket."""

_PORT_SPAN = 10000
"""Width of the personal-port window: hashed ports land in [20000, 29999]."""


def _personal_port() -> int:
    """A stable per-user port, so a forwarding stanza written once keeps working.

    Hashed rather than configured: every user on a shared login node gets their own
    default without coordination, and the same user gets the same port everywhere.
    """
    digest = hashlib.sha1(current_user().encode(), usedforsecurity=False).hexdigest()
    return _PORT_BASE + int(digest[:8], 16) % _PORT_SPAN


def _opens_a_window() -> bool:
    """Whether handing the URL to ``webbrowser`` opens a window rather than seizing this
    terminal.

    ``DISPLAY`` alone is the wrong question. ``ssh -X`` sets it on a login node that has no
    graphical browser at all, and ``webbrowser`` registers the console browsers — lynx,
    w3m, links — whenever ``TERM`` is set, so it would hand the URL to one of those. Their
    ``open()`` *waits* for the child, so a text browser would draw over the user's shell and
    the server would not start until they quit it.

    :class:`webbrowser.BackgroundBrowser` is the discriminator. It is the class every
    windowed launcher registers as, and the only one whose ``open()`` returns without
    waiting; the console browsers are plain :class:`~webbrowser.GenericBrowser`. The
    ``DISPLAY`` test is kept ahead of it because it is free and certain — no display, no
    window — and because it answers before ``webbrowser`` builds its whole try-order.

    What this does **not** settle, stated so nobody reads more into it: ``xdg-open`` and
    friends are ``BackgroundBrowser`` and answer yes here, but they *delegate* — on a node
    where nothing graphical is installed they go on to hand the URL to a console browser
    anyway. Predicting that would mean asking the desktop's MIME associations, which is not
    portable. It is bounded rather than solved: those launchers run with
    ``start_new_session=True`` so the child has no controlling terminal, and the realistic
    instance of it — a login node reached over SSH — takes the recipe branch through
    :func:`is_remote_session` regardless of what the launcher claims.
    """
    if sys.platform in ("darwin", "win32"):
        return True
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    try:
        return isinstance(webbrowser.get(), webbrowser.BackgroundBrowser)
    except webbrowser.Error:  # nothing registered at all
        return False


def is_remote_session() -> bool:
    """Keep the CLI's SSH forwarding mode even when a display is forwarded."""
    return bool(os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"))


def _log_forwarding_recipe(port: int) -> None:
    """The copy-paste route from the machine with the browser to this loopback port."""
    # SSH_CONNECTION's third field is the address the user's ssh client actually
    # connected to — gethostname() is usually an internal node name a laptop can't
    # resolve, so it is only mentioned, never prescribed.
    fields = os.environ.get("SSH_CONNECTION", "").split()
    host = fields[2] if len(fields) == 4 else "<the host you ssh to>"
    # Worded for both callers: this prints when nothing opened here *and* when something
    # did but the session is remote, where a tunnel still beats a forwarded display.
    # "no browser here" is true only of the first.
    logger.info("to reach it from your machine: ssh -L %d:127.0.0.1:%d %s", port, port, host)
    logger.info(
        "or once in ~/.ssh/config on your machine — Host %s / LocalForward %d 127.0.0.1:%d — "
        "and every future login carries the tunnel",
        host,
        port,
        port,
    )
    logger.info(
        "then open the URL above in your local browser (this node is %s)", socket.gethostname()
    )


def _listener(port: int | None) -> socket.socket:
    """Bind a private loopback socket. Only the personal default may fall back."""
    # Bound here, not by waitress: a create_server that dies on a taken port leaves its
    # already-started handler threads behind, and the pre-bound socket is what waitress's
    # documented ``sockets=`` parameter exists for (same pattern as the ExtOpt server).
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    # Windows uses exclusive bind semantics. Reuse there would allow another
    # listener to intercept traffic to the live socket.
    if sys.platform == "win32":
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    else:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if port is None:
        try:
            sock.bind(("127.0.0.1", _personal_port()))
        except OSError:  # a live listener squats the port, or the hash collides — any
            sock.bind(("127.0.0.1", 0))  # free port instead, and the printed URL says so
    else:
        sock.bind(("127.0.0.1", port))
    return sock


def _url(port: int, code: str) -> str:
    """Send no authorization material in an HTTP request path, query or referrer."""
    return f"http://127.0.0.1:{port}/#launch={code}"


def open_browser_window(url: str) -> bool:
    """Avoid console browsers and convert launcher failures to a manual choice."""
    try:
        return _opens_a_window() and webbrowser.open(url)
    except (OSError, webbrowser.Error):
        return False


def launch(
    config_path: Path | None = None, *, port: int | None = None, open_browser: bool = True
) -> None:
    """Serve the CLI GUI using the stable personal port and an optional desktop browser."""
    token, code = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
    app = create_app(token=token, config_path=config_path, launch_code=code)
    sock = _listener(port)
    bound_port = sock.getsockname()[1]
    server = create_server(app, sockets=[sock])
    opened = open_browser and open_browser_window(_url(bound_port, code))
    if not opened or is_remote_session():
        print(f"ChemRefine GUI: http://127.0.0.1:{bound_port}/#token={token}", file=sys.stderr)
        if open_browser:
            _log_forwarding_recipe(bound_port)
    server.run()


def _serve(channels: dict[int, object], stop: threading.Event) -> None:
    """Drive only this window's sockets and return promptly after the window closes."""
    while not stop.is_set():
        wasyncore.loop(timeout=0.15, map=channels, count=1)


class DesktopPulse(threading.Event):
    """Local session lifetime, without exposing a JavaScript bridge."""

    closing: Callable[[bool], None] | None = None


@contextmanager
def desktop_session(
    *, browser: bool, config_path: Path | None = None
) -> Iterator[tuple[str, threading.Event]]:
    """Run a disposable server for one desktop window or its browser fallback."""
    code = secrets.token_urlsafe(32)
    pulse, stop = DesktopPulse(), threading.Event()
    app = create_app(
        token=secrets.token_urlsafe(32),
        config_path=config_path,
        launch_code=code,
        desktop=True,
        heartbeat=pulse.set if browser else None,
    )
    if not browser and sys.platform == "darwin":
        # AppKit may terminate without returning from the main loop on Cmd-Q.
        # Handle that notification too. Session.shutdown consumes approval once.
        pulse.closing = lambda ok: app.extensions["desktop_tools"].shutdown(normal=ok)
    channels: dict[int, object] = {}
    with _listener(0) as sock:
        port = sock.getsockname()[1]
        server = create_server(app, sockets=[sock], map=channels)
        thread = threading.Thread(target=_serve, args=(channels, stop), daemon=True)
        thread.start()
        normal = False
        try:
            yield _url(port, code), pulse
            normal = True
        finally:
            stop.set()
            thread.join()
            try:
                server.task_dispatcher.shutdown()
                app.extensions["desktop_tools"].shutdown(normal=normal and not browser)
            finally:
                app.extensions["vendor_setup"].close()
                app.extensions["campaign_jobs"].close()
                app.extensions["mechanism_jobs"].close()
                app.extensions["flow_jobs"].close()
                app.extensions["metal_lab_jobs"].close()
                app.extensions["atomistic_jobs"].close()
                app.extensions["transfer_study"].close()
                app.extensions["electronic_jobs"].close()
                wasyncore.close_all(channels)
