"""A single local preference independent of the desktop WebView's ephemeral origin."""

from __future__ import annotations

import os

from chemrefine import compute, io, paths, portable_files
from chemrefine.errors import ChemRefineError, ConfigError
from chemrefine.gui.visuals import desktop_body

_THEMES = {"light": b"light", "dark": b"dark"}


def preferred() -> str | None:
    """Fall back to the OS preference on first use or after a refused read."""
    try:
        base = paths.config_home()
        compute.check_config_directory(base)
        with io.readonly_fd(base / "theme") as fd:
            if not portable_files.is_private(fd):
                return None
            raw = os.read(fd, 6)
        return next((name for name, value in _THEMES.items() if value == raw), None)
    except (OSError, ChemRefineError):
        return None


def save() -> dict[str, str]:
    """Accept only a theme from this desktop. Never persist arbitrary browser data."""
    data = desktop_body(64)
    name = data.get("theme")
    if data.keys() != {"theme"} or not isinstance(name, str) or name not in _THEMES:
        raise ConfigError("Choose light or dark mode.")
    base = paths.config_home()
    path = base / "theme"
    try:
        compute.check_config_directory(base, create=True)
        with io.user_write(path):
            io.atomic_write(path, _THEMES[name], mode=0o600)
    except (OSError, ChemRefineError):
        raise ConfigError("Could not save the theme. Check your configuration folder.") from None
    return {"theme": name}
