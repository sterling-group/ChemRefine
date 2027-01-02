"""Local desktop recovery. Persist only inert data and never replay an operation."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import secrets
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from chemrefine import io, paths, portable_files
from chemrefine.catalog_models import canonical
from chemrefine.errors import ChemRefineError, ConfigError

Row = dict[str, Any]
_LOCK = threading.RLock()
_LIMIT = 48 * 1024**2
_VALID = re.compile("[a-f0-9]{24}")


def _base(kind: str) -> Path:
    """Restrict file selectors to application-owned recovery records."""
    if kind not in {
        "draft",
        "electronic",
        "transfer",
        "preference",
        "investigation",
        "calculation",
        "campaign",
        "interface",
    }:
        raise ConfigError("Unknown recovery collection.")
    return paths.state_home() / "desktop-records-v1" / kind


def new_id() -> str:
    """Return a local opaque record identifier."""
    return secrets.token_hex(12)


def _path(kind: str, key: str) -> Path:
    """Reject directory traversal even for a hand-written HTTP request."""
    if not _VALID.fullmatch(key):
        raise ConfigError("Invalid recovery identifier.")
    return _base(kind) / (key + ".json")


def _read(path: Path, limit: int = _LIMIT) -> Row:
    """Bound every read and verify content before display."""
    if path.resolve() != path:
        raise ConfigError("Recovery storage must not be redirected.")
    with io.readonly_fd(path) as fd, os.fdopen(os.dup(fd), "rb") as stream:
        if not portable_files.is_private(fd):
            raise ConfigError("Recovery data must belong to this user.")
        body = stream.read(limit + 1)
    try:
        if len(body) > limit:
            raise ValueError
        data = json.loads(body)
        payload = data["payload"]
        if (
            not isinstance(payload, dict)
            or hashlib.sha256(canonical(payload)).hexdigest() != data["checksum"]
        ):
            raise ValueError
        return payload
    except (ValueError, KeyError, TypeError, RecursionError) as exc:
        raise ConfigError("This save is incomplete or damaged. Choose an earlier one.") from exc


def _write(path: Path, obj: Row) -> None:
    """Publish a complete record or leave the last complete one intact."""
    b = canonical(obj)
    if len(b) > _LIMIT - 1024:
        raise ConfigError("This session is too large. Export the figures separately.")
    with io.user_write(path):
        io.atomic_write(
            path, canonical({"payload": obj, "checksum": hashlib.sha256(b).hexdigest()}), mode=0o600
        )


@contextlib.contextmanager
def draft_edit(kind: str = "draft") -> Iterator[None]:
    """Serialize read-compare-publish across independently opened desktop windows."""
    folder = _base(kind)
    with _LOCK, io.user_write(folder):
        portable_files.mkdir_private(folder, parents=True, exist_ok=True)
        if folder.resolve() != folder:
            raise ConfigError("Recovery storage must not be redirected.")
        with portable_files.directory_lock(folder, exclusive=True):
            yield


def store(kind: str, key: str, data: Row, summary: Row) -> None:
    """Keep a small index per record. An interrupted draft save retains one previous copy."""
    path = _path(kind, key)
    with _LOCK, io.user_write(path):
        portable_files.mkdir_private(path.parent, parents=True, exist_ok=True)
        if path.parent.resolve() != path.parent or not portable_files.is_private(
            path.parent, directory=True
        ):
            raise ConfigError("Use a private recovery directory.")
        if kind in {"draft", "investigation"} and not io.absent(path):
            try:
                prior = _read(path)
            except ConfigError:
                prior = None
            if prior is not None:
                _write(path.with_suffix(".previous"), prior)
        info = {
            **summary,
            "id": key,
            "saved": int(time.time()),
            "previous": kind == "draft" and not io.absent(path.with_suffix(".previous")),
        }
        _write(path, {"id": key, "kind": kind, "data": data, "summary": info})
        # The payload is authoritative. An absent or older index is recoverable.
        try:
            _write(path.with_suffix(".index"), info)
        except (OSError, ChemRefineError):
            if kind not in ("campaign", "investigation"):
                raise


def read(kind: str, key: str, *, previous: bool = False) -> Row:
    """Load a completed save, checking that its name and collection still match."""
    path = _path(kind, key)
    if previous and kind not in {"draft", "investigation"}:
        raise ConfigError("Only drafts have a prior edit.")
    with _LOCK:
        try:
            obj = _read(path.with_suffix(".previous") if previous else path)
            if (
                obj.get("id") == key
                and obj.get("kind") == kind
                and isinstance(obj.get("data"), dict)
            ):
                return dict(obj["data"])
        except (OSError, ChemRefineError) as exc:
            raise ConfigError("Cannot open this local record. Try a previous save.") from exc
        raise ConfigError("The local record belongs to a different save.")


def listing(kind: str, limit: int | None = 100) -> list[Row]:
    """Return summaries ordered by last save. A damaged entry cannot hide another."""
    rows = []
    with _LOCK:
        for f, d in io.tree_entries(_base(kind)):
            if d or f.suffix != ".json" or not _VALID.fullmatch(f.stem):
                continue
            try:
                index = f.with_suffix(".index")
                try:
                    if index.stat().st_mtime_ns < f.stat().st_mtime_ns:
                        raise ValueError
                    info = _read(index, 16384)
                except (OSError, ChemRefineError, ValueError):
                    info = _read(f).get("summary", {})
                if info.get("id") == f.stem and isinstance(info.get("saved"), int):
                    rows.append(info)
            except (OSError, ChemRefineError):
                continue
    return sorted(rows, key=lambda r: r["saved"], reverse=True)[:limit]


def forget(kind: str, key: str) -> None:
    """Remove this exact local copy only, leaving the original project and exports alone."""
    path = _path(kind, key)
    with _LOCK, io.user_write(path):
        if path.parent.resolve() != path.parent:
            raise ConfigError("Recovery storage must not be redirected.")
        for suffix in (".index", ".previous", ".json"):
            path.with_suffix(suffix).unlink(missing_ok=True)


def enabled() -> bool:
    """Skip persistence on a fresh profile until the user turns it on."""
    try:
        return read("preference", "0" * 24)["enabled"] is True
    except (KeyError, OSError, ChemRefineError):
        return False
