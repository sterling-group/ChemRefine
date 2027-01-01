"""Private executable paths for one desktop and one exact saved compute profile."""

from __future__ import annotations

import hashlib
import json
import os
import socket
from pathlib import Path

from chemrefine import compute, engine_programs, io, portable_files
from chemrefine.errors import ConfigError, WriteRefusedError

_SCHEMA = "chemrefine.program-links/1"
_LIMIT = 128 * 1024
_INVALID = "Check the saved program links and their file permissions."


def _file(target: compute.Target) -> Path:
    """Scope SSH aliases to this desktop. Store no hostnames in the file identity."""
    if target.kind not in ("ssh", "cloud", "cluster") and not (
        target.kind == "local" and target.name == "here"
    ):
        raise ConfigError("Select this computer or a saved remote target.")
    # A changing CPU affinity mask does not create a different local machine.
    profile = target.model_dump(mode="json")
    if target.kind == "local":
        profile = {"name": "here", "kind": "local"}
    identity = [socket.gethostname(), profile]
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return compute.config_directory() / "program-links" / f"{key}.json"


def _check(program: str, values: object, *, local: bool) -> dict[str, str]:
    """Allow only the engine's executable and its own declared directory overrides."""
    fields = {
        field["name"] for field in engine_programs.override_fields() if field["program"] == program
    }
    if (
        not isinstance(program, str)
        or program not in fields
        or not isinstance(values, dict)
        or program not in values
        or not values.keys() <= fields
        or any(not engine_programs.valid_path(v, local) for v in values.values())
    ):
        raise ConfigError("Choose a registered program and its verified absolute paths.")
    return dict(values)


def links(target: compute.Target) -> dict[str, dict[str, str]]:
    """Read and validate the complete private snapshot, without probing any programs."""
    path = _file(target)
    try:
        if path.parent.resolve() != path.parent or not portable_files.is_private(
            path.parent, directory=True
        ):
            raise ConfigError(_INVALID)
        with io.readonly_fd(path) as fd, os.fdopen(fd, "rb", closefd=False) as stream:
            if not portable_files.is_private(fd) or not 0 < os.fstat(fd).st_size <= _LIMIT:
                raise ConfigError(_INVALID)
            data = compute.decode_object(stream.read(_LIMIT + 1))
    except FileNotFoundError:
        return {}
    except (ConfigError, OSError, RuntimeError):
        raise ConfigError(_INVALID) from None
    if (
        data.keys() != {"schema", "target", "links"}
        or data["schema"] != _SCHEMA
        or data["target"] != path.stem
        or not isinstance(data["links"], dict)
    ):
        raise ConfigError(_INVALID)
    return {
        key: _check(key, values, local=target.kind == "local")
        for key, values in data["links"].items()
    }


def _update(
    target: compute.Target,
    program: str,
    values: dict[str, str] | None,
    expected: dict[str, str] | None = None,
    *,
    new: bool = False,
) -> None:
    """Serialize edits with the profile store so alias changes cannot redirect a save."""
    path = _file(target)
    base = path.parent.parent
    try:
        with io.user_write(path):
            if path.parent.resolve() != path.parent:
                raise ConfigError(_INVALID)
            compute.check_config_directory(base, create=True)
            fd = portable_files.open_private(base / "compute.lock")
            with os.fdopen(fd, "r+b") as lock:
                portable_files.lock(lock.fileno())
                if _file(compute.get_target(target.name)) != path:
                    raise ConfigError("The compute profile changed. Check the destination again.")
                existing = links(target)
                if new and program in existing:
                    raise ConfigError("A link already exists. Review this installation in Tools.")
                if expected is not None and existing.get(program) != expected:
                    raise ConfigError("The saved program changed. Refresh Tools first.")
                if values is not None:
                    existing[program] = values
                elif existing.pop(program, None) is None:
                    return
                data = {"schema": _SCHEMA, "target": path.stem, "links": existing}
                payload = json.dumps(data, sort_keys=True, ensure_ascii=False).encode()
                if len(payload) > _LIMIT:
                    raise ConfigError("The saved program links exceed the size limit.")
                portable_files.mkdir_private(path.parent, exist_ok=True)
                io.atomic_write(path, payload, mode=0o600)
    except (OSError, WriteRefusedError, RuntimeError):
        raise ConfigError("Cannot save program links. Check permissions and storage.") from None


def save(target: compute.Target, program: str, paths: dict[str, str]) -> None:
    """Remember only verified path strings, independently from all other programs."""
    _update(target, program, _check(program, paths, local=target.kind == "local"))


def link_new(target: compute.Target, program: str, paths: dict[str, str]) -> None:
    """A background installer must never replace an existing or concurrently saved link."""
    _update(target, program, _check(program, paths, local=target.kind == "local"), new=True)


def forget(target: compute.Target, program: str, *, expected: dict[str, str] | None = None) -> None:
    """Remove one saved association. Never touch an executable or a workflow."""
    if not any(row["program"] == program for row in engine_programs.override_fields()):
        raise ConfigError("Choose a registered external program.")
    _update(target, program, None, expected)
