"""Desktop file selection and text-only previews for downloaded vendor installers."""

from __future__ import annotations

import re
import shlex
import sys
import threading
from pathlib import Path

from flask import current_app, has_request_context, request

from chemrefine import engine_programs, portable_files
from chemrefine.errors import ConfigError

_DIALOG = threading.Lock()


def pick(kind: str) -> str | None:
    """Choose one path from the active native window. Return None for browser fallback.

    The authenticated Tools route calls this on a request thread. Only the launcher
    imports pywebview, which dispatches the dialog to its own UI thread. An empty
    string means the user cancelled and should not see a second chooser.
    """
    filters = {
        "folder": (),
        "installer": ("Installer (*.run;*.sh)",),
        "license": ("License (*.dat)",),
    }
    if kind not in filters:
        raise ConfigError("Choose an installation folder, installer or license file.")
    if (
        sys.platform not in ("darwin", "linux")
        or not has_request_context()
        or not current_app.config.get("CHEMREFINE_NATIVE")
    ):
        return None
    view = sys.modules.get("webview")
    if view is None:
        return None
    if not _DIALOG.acquire(blocking=False):
        raise ConfigError("Finish the open file dialog before choosing another path.")
    try:
        if len(view.windows) != 1:
            return None
        window = view.windows[0]

        def active() -> bool:
            """Discard any selection made during navigation or window shutdown."""
            return (
                window.events.shown.is_set()
                and not window.events.closed.is_set()
                and (window.get_current_url() or "").partition("#")[0] == request.host_url
            )

        if not active():
            return None
        folder = kind == "folder"
        selection = window.create_file_dialog(
            view.FileDialog.FOLDER if folder else view.FileDialog.OPEN,
            allow_multiple=False,
            file_types=filters[kind],
        )
        if not active() or not selection:
            return ""
    except Exception:  # Optional native backends have different failure types.
        return None
    finally:
        _DIALOG.release()
    if (
        not isinstance(selection, (tuple, list))
        or len(selection) != 1
        or not engine_programs.valid_path(selection[0], local=True)
    ):
        raise ConfigError("Choose one local path without special shell characters.")
    return str(selection[0])


def installer_preview(path: str, pattern: str) -> str:
    """Format one command for the user to review, without modifying or running the file.

    The caller supplies the vendor filename pattern from trusted engine metadata.
    A matching filename and permissions cannot establish the origin of a download.
    """
    if sys.platform not in ("darwin", "linux"):
        raise ConfigError("Installer commands are available on macOS and Linux.")
    if not engine_programs.valid_path(path, local=True) or not re.fullmatch(r"[\w ./()+@-]+", path):
        raise ConfigError("Choose a local installer with a plain absolute path.")
    file = Path(path)
    if (
        str(file) != path
        or file.suffix.lower() not in (".run", ".sh")
        or not re.fullmatch(pattern, file.name)
    ):
        raise ConfigError("Choose the original installer filename from the vendor.")
    try:
        safe = (
            file.resolve(strict=True) == file
            and portable_files.is_private(file.parent, directory=True, relaxed=True)
            and portable_files.is_private(file, relaxed=True)
        )
    except (OSError, RuntimeError):
        safe = False
    if not safe:
        raise ConfigError(
            "Choose an installer you own in your Downloads folder. Avoid links and "
            "files or folders other users can change."
        )
    quoted = shlex.quote(path)
    return f"cd {shlex.quote(str(file.parent))} && /bin/chmod u+x {quoted} && {quoted}"
