"""One bounded, correlated exchange at a time over a trusted session.

The SSH operator binds the authenticated principal to a forced command. The
protocol carries only application requests. A broken exchange is never replayed.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import select
import stat
import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, suppress
from threading import Lock
from types import TracebackType
from typing import Any, BinaryIO, Protocol, Self, cast

from pydantic import TypeAdapter

from chemrefine import compute, remote
from chemrefine.errors import ConfigError
from chemrefine.resources import HostAlias

_PROTOCOL = "chemrefine.federation/1"
_LIMIT = 2 * 1024**2
_TIMEOUT = 600
_RESERVED = {"principal", "identity"}


class Exchange(Protocol):
    """A synchronous exchange without any automatic reconnection or retry."""

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        """Return one correlated reply or raise a sanitized error."""
        ...


def _encode(key: str, field: str, body: dict[str, Any] | None) -> bytes:
    """Bound the entire JSON line, including its envelope and newline."""
    if body is not None and not isinstance(body, dict):
        raise ValueError
    data = {"protocol": _PROTOCOL, "id": key, field: body}
    line = json.dumps(data, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    if len(line) > _LIMIT:
        raise ValueError
    return line


def _decode(line: bytes, field: str) -> tuple[str, dict[str, Any] | None]:
    """Reject truncation, unsupported protocols, ambiguous fields and malformed IDs."""
    if len(line) > _LIMIT or not line.endswith(b"\n"):
        raise ValueError
    data = compute.decode_object(line)
    if set(data) != {"protocol", "id", field} or data["protocol"] != _PROTOCOL:
        raise ValueError
    key, body = data["id"], data[field]
    if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{32}", key):
        raise ValueError
    # The JSON decoder accepts NaN, infinity and overflowing exponents.
    _encode(key, field, body)
    return key, body


def _pipe(stream: BinaryIO) -> int | None:
    """Use descriptors only for POSIX pipes. Memory streams have no descriptor."""
    if os.name == "posix":
        with suppress(OSError):
            fd = stream.fileno()
            if stat.S_ISFIFO(os.fstat(fd).st_mode):
                return fd
    return None


def _ready(fd: int, deadline: float, *, write: bool) -> None:
    """Limit the whole exchange, including a slow partial read or write."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    ready, writable, _ = select.select([] if write else [fd], [fd] if write else [], [], remaining)
    if not (ready or writable):
        raise TimeoutError


class _Lines:
    """Handle OS pipes directly so Python buffering never hides a complete line."""

    def __init__(self, reader: BinaryIO, writer: BinaryIO):
        self.reader = reader
        self.writer = writer
        self.pending = bytearray()

    def read(self, deadline: float) -> bytes:
        """Keep any bytes beyond the first newline for the next exchange."""
        fd = _pipe(self.reader)
        if fd is None:
            return self.reader.readline(_LIMIT + 1)
        offset = 0
        while True:
            end = self.pending.find(b"\n", offset)
            if end >= 0:
                line = bytes(self.pending[: end + 1])
                del self.pending[: end + 1]
                return line
            if len(self.pending) >= _LIMIT:
                raise ValueError
            _ready(fd, deadline, write=False)
            chunk = os.read(fd, min(65536, _LIMIT - len(self.pending)))
            if not chunk:
                if self.pending:
                    raise ValueError
                return b""
            offset = len(self.pending)
            self.pending.extend(chunk)

    def write(self, line: bytes, deadline: float) -> None:
        """A writable pipe accepts at least PIPE_BUF bytes without blocking."""
        fd = _pipe(self.writer)
        if fd is None:
            if self.writer.write(line) != len(line):
                raise OSError
            self.writer.flush()
            return
        remaining = memoryview(line)
        while remaining:
            _ready(fd, deadline, write=True)
            size = os.write(fd, remaining[: select.PIPE_BUF])
            if not size:
                raise OSError
            remaining = remaining[size:]


class JsonChannel:
    """Reuse a pair of binary streams until one exchange has an uncertain outcome."""

    def __init__(self, reader: BinaryIO, writer: BinaryIO):
        self._stream = _Lines(reader, writer)
        self._busy = Lock()
        self._broken = False

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        """Send once. Refusals preserve the session, ambiguous replies retire it."""
        with self._busy:
            if self._broken:
                raise ConfigError("Federation session closed. Check the existing request.")
            try:
                if not isinstance(request, dict) or _RESERVED.intersection(request):
                    raise ValueError
                key = secrets.token_hex(16)
                line = _encode(key, "request", request)
            except Exception:
                raise ConfigError("Invalid or oversized federation request.") from None
            deadline = time.monotonic() + _TIMEOUT
            self._broken = True
            try:
                self._stream.write(line, deadline)
                reply_id, reply = _decode(self._stream.read(deadline), "response")
                if reply_id != key:
                    raise ValueError
            except Exception:
                raise ConfigError(
                    "Federation exchange interrupted. Check the original request before retrying."
                ) from None
            self._broken = False
            if reply is None:
                raise ConfigError("The federation service refused the request.")
            return reply


def serve(
    handle: Callable[[dict[str, Any]], dict[str, Any]], reader: BinaryIO, writer: BinaryIO
) -> None:
    """Serve one authenticated session. Never disclose a handler's error text."""
    stream = _Lines(reader, writer)
    while True:
        try:
            line = stream.read(time.monotonic() + _TIMEOUT)
            if not line:
                return
            key, request = _decode(line, "request")
        except Exception:
            return
        try:
            if request is None or _RESERVED.intersection(request):
                raise ValueError
            response = _encode(key, "response", handle(request))
        except Exception:
            response = _encode(key, "response", None)
        try:
            stream.write(response, time.monotonic() + _TIMEOUT)
        except Exception:
            return


@contextmanager
def channel_for_process(process: subprocess.Popen[bytes]) -> Iterator[JsonChannel]:
    """Own the responder's fresh pipes, signal EOF and wait briefly for session exit."""
    reader, writer = process.stdout, process.stdin
    try:
        if reader is None or writer is None:
            raise ConfigError("Federation requires binary stdin and stdout pipes.")
        yield JsonChannel(cast(BinaryIO, reader), cast(BinaryIO, writer))
    finally:
        for stream in (writer, reader, process.stderr):
            if stream is not None:
                with suppress(OSError):
                    stream.close()
        # The responder may still be handling a request. Never signal its process group.
        with suppress(OSError, subprocess.TimeoutExpired):
            process.wait(timeout=5)


class SSHConnection:
    """Open a named SSH session with the operator's fixed federation command."""

    def __init__(self, alias: str):
        try:
            self._alias = TypeAdapter(HostAlias).validate_python(alias, strict=True)
        except ValueError:
            raise ConfigError("Choose a saved SSH alias.") from None
        self._stack = ExitStack()
        self._channel: JsonChannel | None = None

    def __enter__(self) -> Self:
        if self._channel is not None or self._alias not in remote.aliases():
            raise ConfigError("Open one session with a saved SSH alias.")
        argv = remote.ssh_command(self._alias, "chemrefine-federation-v1")
        try:
            process = subprocess.Popen(  # noqa: S603 - fixed command and saved OpenSSH alias
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=remote.ssh_environment(),
                bufsize=0,
            )
        except OSError:
            raise ConfigError("Could not open the federation SSH session.") from None
        self._channel = self._stack.enter_context(channel_for_process(process))
        return self

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        """Send one request through the already-open session."""
        if self._channel is None:
            raise ConfigError("Open the SSH connection in a with block first.")
        return self._channel.call(request)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._channel = None
        self._stack.close()
