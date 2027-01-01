"""Private, side-by-side workers. Selection is independent of outstanding job receipts."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator

from chemrefine import __version__, compute, io, paths, portable_files
from chemrefine import remote_wire as wire
from chemrefine.errors import ConfigError

VERSION = r"[0-9]+\.[0-9]+\.[0-9]+(?:(?:\.dev|a|b|rc|\.post)[0-9]+)?"
Package = Annotated[str, Field(pattern="^" + VERSION + "$", max_length=64)]
BASE = "~/.local/share/chemrefine/workers/"
LEGACY = "2.0.0.dev4"


class Runtime(wire.Record):
    """Pin each run's original protocol, package and optional managed environment."""

    protocol: Literal["chemrefine.worker/1"] = "chemrefine.worker/1"
    version: Package = __version__
    wheel: wire.Digest | None = None
    extra: str = Field(default="core", max_length=2079)
    generation: str = Field(default="", pattern="^([0-9a-f]{24})?$")

    @field_validator("extra")
    @classmethod
    def canonical_engines(cls, value: str) -> str:
        """Retain readable membership without letting it supply a path or duplicate group."""
        names = value.split(",")
        if (
            len(names) > 32
            or names != sorted(set(names))
            or (len(names) > 1 and "core" in names)
            or not all(re.fullmatch("[a-z][a-z0-9-]{0,63}", name) for name in names)
        ):
            raise ValueError("Expected a canonical engine selection.")
        return value

    @property
    def label(self) -> str:
        """Keep registry selectors readable to desktops that support only single names."""
        if "," in self.extra:
            return "set-" + hashlib.sha256(self.extra.encode()).hexdigest()[:24]
        return self.extra

    @property
    def key(self) -> str:
        """No runtime accepts a user-supplied command or directory."""
        if not self.wheel:
            return self.version
        tail = "-" + self.generation if self.generation else ""
        return f"{self.version}-{self.wheel}-{self.label}{tail}"

    @property
    def python(self) -> str:
        """The same path layout is checked independently by the login installer."""
        return BASE + self.key + "/bin/python"


def legacy(python: str = "") -> Runtime:
    """Infer pre-registry worker versions from the original path, never the upgraded app."""
    match = re.fullmatch(re.escape(BASE) + "(" + VERSION + ")/bin/python", python)
    return Runtime(version=match[1] if match else LEGACY)


def _directory(target: compute.Target) -> Path:
    """Namespace selectors by the saved profile, exact worker build and package."""
    try:
        manifest = json.loads((Path(sys.prefix).parent / "manifest.json").read_bytes())
        seed = str(manifest["worker_sha256"])
    except (OSError, ValueError, TypeError, KeyError):
        seed = "source"
    identity = [target.model_dump_json(), __version__, seed]
    token = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    return paths.state_home() / "worker-environments" / token


def current(target: compute.Target) -> Runtime:
    """A missing selector uses the original installation. A damaged selector is an error."""
    file = _directory(target) / "active.json"
    if io.absent(file):
        return Runtime()
    return _load(file)


def _load(file: Path) -> Runtime:
    """Check the controller-owned binding before consulting an environment."""
    if file.resolve() != file or not portable_files.is_private(file.parent, directory=True):
        raise ConfigError("Check permissions on the private worker registry.")
    runtime = wire.load(file, Runtime)
    if runtime.version != __version__:
        raise ConfigError("This worker selection belongs to a different desktop version.")
    if runtime.wheel and re.fullmatch(r"set-[0-9a-f]{24}", runtime.extra):
        members = wire.load(file.parent / (runtime.key + ".engines"), Runtime)
        if "," not in members.extra or members.key != runtime.key:
            raise ConfigError("Check the engines in this worker selection.")
        return members
    return runtime


def remember(target: compute.Target, runtime: Runtime) -> None:
    """Commit the selection only after a verified install. Old environments remain available."""
    folder = _directory(target)
    with io.user_write(folder):
        portable_files.mkdir_private(folder, parents=True, exist_ok=True)
        if folder.resolve() != folder or not portable_files.is_private(folder, directory=True):
            raise ConfigError("Use a private worker registry without links.")
        if "," in runtime.extra:
            # Older clients enumerate every .json file and expect a single short extra.
            # The membership record and short selector must identify the same interpreter.
            wire.save(folder / (runtime.key + ".engines"), runtime)
            runtime = runtime.model_copy(update={"extra": runtime.label})
        wire.save(folder / (runtime.key + ".json"), runtime)
        wire.save(folder / "active.json", runtime)


def options(target: compute.Target) -> list[Runtime]:
    """List this profile's previously acknowledged environments, without any SSH request."""
    folder = _directory(target)
    items = [Runtime()]
    if not io.absent(folder):
        for file, is_dir in io.tree_entries(folder):
            if not is_dir and file.suffix == ".json" and file.name != "active.json":
                item = _load(file)
                if item.wheel and file.stem == item.key:
                    items.append(item)
    return items


def choose(name: str, host: str, key: str) -> None:
    """Switch future work only. Refuse stale profiles and invented environment identifiers."""
    target = compute.get_target(name)
    if host and host == target.host:
        for item in options(target):
            if item.key == key:
                remember(target, item)
                return
    raise ConfigError("Choose a saved worker for the unchanged profile.")


class Binding(wire.Record):
    """Keep run.json readable by earlier desktops without changing the remote protocol."""

    run_id: wire.ID
    nonce: wire.Digest
    runtime: Runtime


def bind(folder: Path, ticket: wire.Ticket, worker: Runtime) -> None:
    """Commit the original launcher's environment before the first transfer."""
    wire.save(
        folder / "worker.json",
        Binding(
            run_id=ticket.run_id,
            nonce=hashlib.sha256(ticket.nonce.encode()).hexdigest(),
            runtime=worker,
        ),
    )


def bound(folder: Path, ticket: wire.Ticket) -> Runtime | None:
    """Never use another job's environment, even if two workflows are identical."""
    file = folder / "worker.json"
    if io.absent(file):
        return None
    item = wire.load(file, Binding)
    if (
        item.run_id != ticket.run_id
        or item.nonce != hashlib.sha256(ticket.nonce.encode()).hexdigest()
    ):
        raise ConfigError("Worker identity does not match the saved job.")
    return item.runtime
