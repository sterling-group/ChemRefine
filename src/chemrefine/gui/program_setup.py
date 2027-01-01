"""Vendor guidance, local file selection and explicit links to checked installations."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import Field, ValidationError

from chemrefine import compute, engine_programs
from chemrefine import remote_wire as wire
from chemrefine.errors import ConfigError
from chemrefine.gui import engine_setup, program_links, program_picker

Row = dict[str, Any]


def _guides() -> dict[str, dict[str, str]]:
    """Only built-in engine declarations supply vendor pages and installer names."""
    from chemrefine.engines.api import ENGINES, get_engine

    result: dict[str, dict[str, str]] = {}
    for key in sorted(ENGINES):
        engine = get_engine(key)
        result.update(getattr(engine, "desktop_setup", {}))
    return result


def installer_guide(name: str) -> dict[str, str]:
    """Resolve the built-in installer policy independently of any client metadata."""
    guide = _guides().get(name)
    if not guide or guide.get("destination_mode") not in ("prefix", "prompt"):
        raise ConfigError("Select a supported program.")
    return guide


def guides() -> list[dict[str, str]]:
    """Never accept links from profiles, discovered hosts or a workflow."""
    items = []
    for name, data in sorted(_guides().items()):
        item = {k: v for k, v in data.items() if k not in ("pattern", "sha256", "folder_prompt")}
        for key in ("url", "alternative_url", "guide", "download", "terms"):
            if key in ("download", "terms") and key not in item:
                continue
            url = urlsplit(item[key])
            if url.scheme != "https" or not url.hostname or url.username or url.password:
                raise ConfigError("Check the vendor setup links in your desktop installation.")
        items.append(dict(item, name=name))
    return items


class PickRequest(wire.Record):
    """The UI can ask for a local picker or a preview, never an installer launch."""

    kind: Literal["folder", "installer"]
    program: str
    target: engine_setup.Destination
    path: str = Field(default="", max_length=4096)


def choose(body: Row) -> Row:
    """Keep preview generation local. A cancelled picker never produces a command."""
    try:
        query = PickRequest.model_validate(body)
    except ValidationError:
        raise ConfigError("Choose a program on this computer.") from None
    guide = _guides().get(query.program)
    if not guide or query.target.kind != "local" or query.target.resolve().host:
        raise ConfigError("Choose a program on this computer.")
    if query.kind == "installer" and sys.platform not in ("darwin", "linux"):
        raise ConfigError("Follow the vendor's installation instructions for this computer.")
    path = query.path or program_picker.pick(query.kind)
    if path is None:
        return {"browse": True}
    if not path:
        return {"cancelled": True}
    if query.kind == "installer":
        return {"preview": program_picker.installer_preview(path, guide["pattern"])}
    if not engine_programs.valid_path(path, local=True):
        raise ConfigError("Choose a local installation folder.")
    return {"folder": path}


class LinkRequest(wire.Record):
    """The caller confirms the paths shown on screen, including optional directories."""

    action: Literal["list", "link", "forget"]
    target: engine_setup.Destination
    program: str = ""
    paths: dict[str, str] = Field(default_factory=dict, max_length=8)
    confirm: bool = False


@dataclass(frozen=True)
class CheckedPrograms:
    """A link can be created only for an inspected program on the unchanged target."""

    target: compute.Target
    rows: list[Row]
    checked: float

    def verified(self, target: compute.Target, name: str, paths: dict[str, str]) -> bool:
        """Never let a stale page silently point to a different installation."""
        return (
            target == self.target
            and time.monotonic() - self.checked < 1800
            and any(
                row["name"] == name
                and row["available"]
                and row.get("paths") == paths
                and row["path"] == paths.get(name)
                for row in self.rows
            )
        )


def connections(body: Row, checked: CheckedPrograms | None) -> Row:
    """Changing saved paths only affects the local desktop's connection list."""
    try:
        query = LinkRequest.model_validate(body)
    except ValidationError:
        raise ConfigError("Check the selected program and computer.") from None
    target = query.target.resolve()
    if query.action == "list":
        if query.program or query.paths or query.confirm:
            raise ConfigError("Choose a saved computer.")
    elif not query.confirm or query.program not in _guides() or not query.paths:
        raise ConfigError("Review the program paths before continuing.")
    elif query.action == "link":
        if not checked or not checked.verified(target, query.program, query.paths):
            raise ConfigError("Find the installation again before linking this program.")
        program_links.save(target, query.program, query.paths)
    else:
        program_links.forget(target, query.program, expected=query.paths)
    return {"links": program_links.links(target)}
