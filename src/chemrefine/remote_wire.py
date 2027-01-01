"""Versioned SSH messages and bounded, deterministic streams of regular files."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from typing import Annotated, BinaryIO, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from chemrefine import __version__, compute, input_tree, io, paths, portable_files
from chemrefine.errors import ConfigError

ID = Annotated[str, Field(pattern=r"^[0-9a-f]{20}$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
MAX_BYTES = 16 * 1024**3
MAX_FILES = 100_000
_CHUNK = 1024**2


class Record(BaseModel):
    """Only known fields and exact types can cross the wire or be read back."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", hide_input_in_errors=True)


class Ticket(Record):
    """Proof of the submitted input set, retained by both parties."""

    run_id: ID
    digest: Digest
    payload: Digest
    nonce: Digest
    workflows: int = Field(ge=1, le=1000)


class Request(Record):
    """A launch supplies a ticket. Recovery asks only about a previously assigned ID."""

    protocol: Literal["chemrefine.remote/1"]
    version: str
    run_id: ID
    start: Ticket | None = None


class Receipt(Record):
    """A terminal receipt commits the digest before the client can collect any results."""

    ticket: Ticket
    state: Literal["running", "complete", "failed", "unknown"]
    checksum: Digest | None = None


T = TypeVar("T", bound=Record)


def request(run_id: str, start: Ticket | None = None) -> Request:
    """Request the same installed ChemRefine version on both hosts."""
    return Request(protocol="chemrefine.remote/1", version=__version__, run_id=run_id, start=start)


def line(record: Record) -> bytes:
    """Prefix a binary payload with a single structured line."""
    return record.model_dump_json().encode() + b"\n"


def read(stream: BinaryIO, model: type[T]) -> T:
    """Reject oversized or ambiguous messages without echoing untrusted text."""
    return model.model_validate(compute.decode_object(stream.readline(4096)))


Side = Literal["client", "worker", "cluster-client", "cluster-worker", "portable"]


def home(side: Side) -> Path:
    """Resolve the configured state root without creating it."""
    return paths.state_home() / "remote" / side


def directory(side: Side, run_id: str = "", *, create: bool = False) -> Path:
    """Locate or exclusively claim a run under the user's private state directory."""
    if run_id and not re.fullmatch(r"[0-9a-f]{20}", run_id):
        raise ConfigError("Invalid SSH run ID.")
    root = home(side)
    try:
        for path in (root, root / run_id) if run_id else (root,):
            if create:
                with io.user_write(path):
                    try:
                        portable_files.mkdir_private(
                            path, exist_ok=path == root, parents=path == root
                        )
                    except FileExistsError:
                        raise ConfigError(
                            "SSH run already claimed. Recover the existing run."
                        ) from None
            if path.resolve() != path or not portable_files.is_private(path, directory=True):
                raise ConfigError("Use a private, user-owned SSH run directory without links.")
    except OSError:
        raise ConfigError("Unknown or inaccessible SSH run.") from None
    return root / run_id


def load(path: Path, model: type[T]) -> T:
    """Load a private receipt. Never interpret corrupt state as permission to launch."""
    try:
        if not portable_files.is_private(path):
            raise ValueError
        return model.model_validate(compute.decode_object(path.read_bytes()))
    except (OSError, ValueError, ConfigError):
        raise ConfigError("Invalid SSH run record. Check the original run directory.") from None


def save(path: Path, record: Record) -> None:
    """Commit a complete receipt privately before relying on it."""
    io.write_tree_file(path, record.model_dump_json(), mode=0o600)


def _parts(name: str) -> Path:
    """Require a canonical relative path before joining it to a private empty tree."""
    path = Path(name)
    if (
        not path.parts
        or path.is_absolute()
        or any(not input_tree.portable(part) for part in path.parts)
        or path.as_posix() != name
        or ".." in path.parts
        or not name.isprintable()
        or "\\" in name
        or len(path.parts) > 32
    ):
        raise ValueError("Invalid transfer path.")
    return path


def _files(
    root: Path, folder: Path, parent: input_tree.Directory | None = None
) -> Iterator[tuple[str, input_tree.Directory, int]]:
    """Reject devices and links before streaming any child of the pinned directory."""
    base = root if parent is None else Path(folder.name)
    with input_tree.directory(base, parent) as fd:
        with os.scandir(fd) as entries:
            names = sorted(entry.name for entry in islice(entries, MAX_FILES + 1))
        if len(names) > MAX_FILES:
            raise ValueError("Too many files in one directory.")
        for name in names:
            relative = _parts((folder / name).as_posix())
            info = input_tree.entry(fd, name)
            if stat.S_ISDIR(info.st_mode):
                yield from _files(root, relative, fd)
            elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                yield relative.as_posix(), fd, info.st_size
            else:
                raise ValueError("Only unlinked regular files may be transferred.")


def _copy(source: BinaryIO, dest: BinaryIO | None, size: int) -> bytes:
    """Stream an exact byte count and return the content fingerprint for the manifest."""
    digest = hashlib.sha256()
    while size:
        block = source.read(min(_CHUNK, size))
        if not block:
            raise ValueError("Truncated transfer.")
        size -= len(block)
        digest.update(block)
        if dest is not None:
            dest.write(block)
    return digest.digest()


def file_count(root: Path) -> int:
    """Count the same regular files used by the verified transfer manifest."""
    return sum(1 for _ in _files(root, Path()))


def pack(root: Path, stream: BinaryIO | None = None) -> str:
    """Emit framed paths and bytes or just compute the exact same manifest offline."""
    digest = hashlib.sha256()
    total = 0
    for count, (name, parent, size) in enumerate(_files(root, Path()), 1):
        header = json.dumps([name, size]).encode() + b"\n"
        total += size
        if total > MAX_BYTES or count > MAX_FILES or len(header) > 4096:
            raise ValueError("Transfer exceeds the size limit.")
        if stream is not None:
            stream.write(header)
        digest.update(header)
        with input_tree.file(parent, Path(name).name) as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != size:
                raise ValueError("File changed during transfer.")
            digest.update(_copy(source, stream, size))
    if stream is not None:
        stream.write(b"[]\n")
    return digest.hexdigest()


def unpack(stream: BinaryIO, root: Path, expected: str) -> None:
    """Create a new isolated tree and verify every filename, size and byte before publication."""
    digest = hashlib.sha256()
    with io.user_write(root):
        portable_files.mkdir_private(root)
        total = count = 0
        while (header := stream.readline(4096)) != b"[]\n":
            entry = json.loads(header)
            if not isinstance(entry, list) or len(entry) != 2 or not isinstance(entry[0], str):
                raise ValueError("Invalid transfer header.")
            name, size = entry
            count += 1
            if type(size) is not int or not 0 <= size <= MAX_BYTES - total or count > MAX_FILES:
                raise ValueError("Invalid transfer size.")
            total += size
            path = root / _parts(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            digest.update(header)
            fd = portable_files.open_private(path, exclusive=True)
            with os.fdopen(fd, "wb") as dest:
                digest.update(_copy(stream, dest, size))
        if stream.read(1) or digest.hexdigest() != expected:
            raise ValueError("The transferred files do not match the receipt.")
