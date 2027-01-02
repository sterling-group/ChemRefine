"""Reviewed electronic-structure jobs belonging to one local desktop session.

Only the latest outstanding review can launch a calculation. The eight newest
launches, including failures, remain addressable until the window closes.
Polling and replaying the same confirmed request never start a second worker.
"""

from __future__ import annotations

import atexit
import importlib
import os
import secrets
import selectors
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Literal, cast

from pydantic import Field

from chemrefine import compute, io, runtime
from chemrefine import remote_wire as wire
from chemrefine.catalog_models import canonical, digest
from chemrefine.engines.api import ENGINES
from chemrefine.errors import ChemRefineError, ConfigError
from chemrefine.gui import orbital_run, session_store

Row = dict[str, Any]
_RETAIN = 8
_TTL = 300
_REVIEW_SECONDS = 45
_RUN_SECONDS = 1800
_LINE_LIMIT = 16 * 1024**2
_OUTPUT_LIMIT = 32 * 1024**2
_INVALID = "The electronic worker returned an invalid response. Check the local installation."
_BUSY = "Another local electronic calculation is in progress."


class _Progress(wire.Record):
    """Only bounded structured progress crosses into the dashboard."""

    event: Literal["progress"]
    index: int = Field(ge=0)
    step: int = Field(ge=0)
    phase: str = Field(min_length=1, max_length=96, pattern=r"^[^\x00-\x1f]+$")
    energy: float | None = Field(default=None, allow_inf_nan=False)
    fmax: float | None = Field(default=None, ge=0, allow_inf_nan=False)


@dataclass(frozen=True)
class _Review:
    """Immutable private input and engine identity for one review."""

    spec: bytes
    binding: str
    approval: str
    expires: float
    version: str
    command: tuple[str, ...]
    source: bytes
    info: bytes
    mode: str
    method: str


@dataclass
class _Activity:
    """A cancellation handle for a running review or calculation."""

    stop: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    progress: Row = field(default_factory=dict)


@dataclass
class _Job(_Activity):
    """Publish the final result only after a clean process exit."""

    id: str = field(default_factory=lambda: secrets.token_hex(12))
    started: float = field(default_factory=time.monotonic)
    ended: float | None = None
    phase: str = "running"
    error: str = ""
    output: bytes | None = None
    saved: bool = False
    save_warning: str = ""


def _command() -> tuple[str, ...]:
    """Resolve only the registered engine, without installing or provisioning it."""
    runtime.require_execution()
    modules = [cls.states_module for cls in ENGINES.values() if hasattr(cls, "states_module")]
    if len(modules) != 1:
        raise ConfigError("A single registered electronic structure engine is required.")
    module = importlib.import_module(modules[0])
    if not module.__file__:
        raise ConfigError("The electronic worker is missing. Repair the local installation.")
    return module.launcher(), "-I", "-B", module.__file__


def _event(line: bytes, activity: _Activity) -> bytes | None:
    """Accept one NDJSON event; never forward raw output lines or tracebacks."""
    data = compute.decode_object(line)
    if data.get("event") == "progress":
        progress = _Progress.model_validate(data)
        activity.progress = progress.model_dump(exclude_none=True, exclude={"event"})
        return None
    if data.get("event") == "error":
        error = data.get("error")
        if isinstance(error, str) and 0 < len(error) <= 512 and error.isprintable():
            # Only the trusted worker's dedicated user-facing error field.
            raise ConfigError(error)
    if data.get("event") == "result" and isinstance(data.get("result"), dict):
        # This also rejects non-finite numbers anywhere in the payload.
        return canonical(data["result"])
    raise ConfigError(_INVALID)


def _receive(proc: subprocess.Popen[bytes], activity: _Activity, seconds: int) -> Row:
    """Read bounded records without a blocking readline, including at partial EOF."""
    deadline = time.monotonic() + seconds
    stream = cast(IO[bytes], proc.stdout)
    output = None
    received = 0
    buf = bytearray()
    eof = False
    with selectors.DefaultSelector() as selector:
        selector.register(stream, selectors.EVENT_READ)
        while not eof or proc.poll() is None:
            if activity.stop.is_set():
                raise ConfigError("The electronic calculation was cancelled.")
            if time.monotonic() >= deadline:
                raise ConfigError(f"The electronic worker exceeded its {seconds} second limit.")
            if eof:
                activity.stop.wait(0.1)
                continue
            if not selector.select(0.1):
                continue
            chunk = os.read(stream.fileno(), 65536)
            if not chunk:
                eof = True
                continue
            received += len(chunk)
            if received > _OUTPUT_LIMIT:
                raise ConfigError(_INVALID)
            for part in chunk.splitlines(keepends=True):
                buf.extend(part)
                if output is not None or len(buf) > _LINE_LIMIT:
                    raise ConfigError(_INVALID)
                if buf.endswith(b"\n"):
                    output = _event(bytes(buf), activity)
                    buf.clear()
    if proc.returncode or output is None or buf:
        raise ConfigError(_INVALID)
    return compute.decode_object(output)


def _worker(command: tuple[str, ...], spec: bytes, version: str | None, activity: _Activity) -> Row:
    """Run one isolated CPU worker and reap it on timeout, cancellation or protocol error."""
    timeout = _REVIEW_SECONDS if version is None else _RUN_SECONDS
    try:
        # A private seekable stream avoids blocking a pipe write when the
        # worker stalls on imports or exits before reading the request.
        with (
            io.user_write(Path(tempfile.gettempdir())),
            tempfile.TemporaryDirectory() as folder,
            tempfile.TemporaryFile(dir=folder) as payload,
        ):
            payload.write(canonical({"spec": compute.decode_object(spec), "version": version}))
            payload.seek(0)
            env = {
                "HOME": folder,
                "TMPDIR": folder,
                "CHEMREFINE_DESKTOP_PARENT": str(os.getpid()),
                "CUDA_VISIBLE_DEVICES": "",
                "OMP_NUM_THREADS": "2",
                "OPENBLAS_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                "BLIS_NUM_THREADS": "2",
                "NUMEXPR_NUM_THREADS": "2",
                "VECLIB_MAXIMUM_THREADS": "2",
            }
            if activity.stop.is_set():
                raise ConfigError("The electronic calculation was cancelled.")
            try:
                with subprocess.Popen(  # noqa: S603 - registered isolated script, data on stdin
                    command,
                    cwd=folder,
                    env=env,
                    stdin=payload,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                ) as proc:
                    try:
                        return _receive(proc, activity, timeout)
                    finally:
                        if proc.poll() is None:
                            proc.kill()
            except (OSError, subprocess.SubprocessError):
                raise ConfigError("The local electronic worker could not run.") from None
    except (ValueError, RecursionError):
        raise ConfigError(_INVALID) from None


class Session:
    """Per-window state; only the process-wide CPU slot is shared across sessions."""

    def __init__(self, *, desktop_history: bool = False) -> None:
        self.desktop_history = desktop_history
        self._lock = threading.RLock()
        self._closed = False
        self._active: _Activity | None = None
        self._pending: _Review | None = None
        self._jobs: dict[str, tuple[_Review, _Job]] = {}

    def command(self) -> tuple[str, ...]:
        """Select the registered worker for this session, also used by path searches."""
        return _command()

    def code_digest(self) -> str:
        """Bind reusable results to the installed scientific worker implementation."""
        import hashlib

        file = Path(self.command()[-1])
        with file.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    def _acquire(self, activity: _Activity) -> None:
        """Acquire before spawning anything, including a validation process."""
        if self._closed:
            raise ConfigError("This desktop session has ended.")
        if not orbital_run.WORKER_LOCK.acquire(blocking=False):
            raise ConfigError(_BUSY)
        self._active = activity
        atexit.register(self.close)

    def _release(self, activity: _Activity) -> None:
        """Release only after all private worker resources have been cleaned up."""
        atexit.unregister(self.close)
        self._active = None
        orbital_run.WORKER_LOCK.release()
        activity.done.set()

    def running(self) -> bool:
        """Keep a desktop upgrade from interrupting review or execution."""
        with self._lock:
            return self._active is not None

    def close(self) -> None:
        """Cancel this window's work, including any review racing with shutdown."""
        with self._lock:
            self._closed = True
            self._pending = None
            self._jobs.clear()
            current = self._active
            if current is not None:
                current.stop.set()
        if current is not None:
            current.done.wait(2)

    def review(self, spec: Row, binding: str, source: Row | None = None) -> Row:
        """Validate without solving, binding a five-minute ticket to private input bytes."""
        activity = _Activity()
        raw = canonical(spec)
        context = canonical(source or {})
        with self._lock:
            self._acquire(activity)
            self._pending = None
        try:
            command = self.command()
            info = _worker(command, raw, None, activity)
            version = info.get("engine_version")
            if not isinstance(version, str) or not version:
                raise ConfigError(_INVALID)
            with self._lock:
                if self._closed:
                    raise ConfigError("This desktop session has ended.")
                token = secrets.token_hex(32)
                self._pending = _Review(
                    raw,
                    binding,
                    token,
                    time.monotonic() + _TTL,
                    version,
                    command,
                    context,
                    canonical(info),
                    str(spec.get("mode", "")),
                    str(spec.get("method", "")),
                )
                return {**info, "approval": token}
        finally:
            with self._lock:
                self._release(activity)

    def start(self, spec: Row, binding: str, approval: str) -> Row:
        """Consume one reviewed run. Replays of that same run only return its status."""
        raw = canonical(spec)
        with self._lock:
            for ticket, job in self._jobs.values():
                if (approval, binding, raw) == (ticket.approval, ticket.binding, ticket.spec):
                    return self._snapshot(ticket, job)
            pending = self._pending
            if (
                not pending
                or (pending.approval, pending.binding, pending.spec) != (approval, binding, raw)
                or pending.expires <= time.monotonic()
            ):
                raise ConfigError("Review the exact settings and confirm within five minutes.")
            job = _Job()
            self._acquire(job)
            self._pending = None
            try:
                if self.command() != pending.command:
                    raise ConfigError("The local engine changed. Review this calculation again.")
                threading.Thread(target=self._execute, args=(pending, job), daemon=True).start()
            except ConfigError:
                self._release(job)
                raise
            except Exception:
                self._release(job)
                raise ConfigError("Could not start the local electronic job.") from None
            self._jobs[job.id] = (pending, job)
            if len(self._jobs) > _RETAIN:
                del self._jobs[next(iter(self._jobs))]
            return self._snapshot(pending, job)

    def _execute(self, ticket: _Review, job: _Job) -> None:
        """Run outside the request; commit the terminal state in one critical section."""
        output, error = None, ""
        try:
            data = _worker(ticket.command, ticket.spec, ticket.version, job)
            if not isinstance(data.get("rows"), list) or not data["rows"]:
                raise ConfigError(_INVALID)
            output = canonical(data)
        except ConfigError as exc:
            error = str(exc)
        except Exception:
            error = "The electronic worker stopped unexpectedly."
        finally:
            with self._lock:
                job.ended = time.monotonic()
                if job.stop.is_set():
                    job.phase = "cancelled"
                elif output is None:
                    job.phase, job.error = "failed", error
                else:
                    job.phase, job.output = "complete", output
                    if self.desktop_history and session_store.enabled():
                        self._persist(ticket, job)
                self._release(job)

    def _persist(self, ticket: _Review, job: _Job) -> None:
        """Keep completed data without any launcher, launch authority or pending state."""
        try:
            source = compute.decode_object(ticket.source)
            if hints := source.get("graph", {}).get("hints"):
                hints["identity"] = "0" * 64
            snapshot = self._snapshot(ticket, job)
            data = {
                "source": source,
                "settings": compute.decode_object(ticket.info),
                "result": compute.decode_object(job.output or b"{}"),
                "summary": snapshot,
            }
            session_store.store("electronic", job.id, data, {**snapshot, "persisted": True})
            job.saved = True
        except (ValueError, TypeError, OSError, ChemRefineError, KeyError, AttributeError):
            job.save_warning = (
                "Local history could not be written. Export this result before closing."
            )

    def _get(self, job_id: str) -> tuple[_Review, _Job]:
        """Resolve opaque handles only in this session's retained history."""
        if self.desktop_history and not self._closed and job_id not in self._jobs:
            saved = session_store.read("electronic", job_id)
            source, info, summary = saved["source"], saved["settings"], saved["summary"]
            if summary["id"] != job_id or summary["phase"] != "complete":
                raise ConfigError("Incomplete saved calculation.")
            restored = _Review(
                b"{}",
                digest(source),
                "",
                0,
                info["engine_version"],
                (),
                canonical(source),
                canonical(info),
                summary["mode"],
                summary["method"],
            )
            job = _Job(id=job_id, phase="complete", output=canonical(saved["result"]), saved=True)
            job.started = 0
            job.ended = summary["elapsed_s"]
            job.progress = summary["progress"]
            job.done.set()
            return restored, job
        if job_id not in self._jobs:
            raise ConfigError("This electronic job is not available in the current session.")
        return self._jobs[job_id]

    def _snapshot(self, ticket: _Review, job: _Job) -> Row:
        """Return no approval, raw stdout, command or input to the browser."""
        return {
            "id": job.id,
            "mode": ticket.mode,
            "method": ticket.method,
            "phase": job.phase,
            "progress": job.progress.copy(),
            "cancelling": job.phase == "running" and job.stop.is_set(),
            "error": job.error,
            "elapsed_s": int((job.ended or time.monotonic()) - job.started),
            **({"persisted": True} if job.saved else {}),
            **({"save_warning": job.save_warning} if job.save_warning else {}),
        }

    def status(self, job_id: str) -> Row:
        """Look up a job without changing it."""
        with self._lock:
            return self._snapshot(*self._get(job_id))

    def recent(self) -> list[Row]:
        """Include private history after live sessions. Never replay a saved job."""
        with self._lock:
            rows = [self._snapshot(*entry) for entry in reversed(self._jobs.values())]
            if self.desktop_history and not self._closed:
                rows.extend(
                    r for r in session_store.listing("electronic") if r["id"] not in self._jobs
                )
            return rows

    def cancel(self, job_id: str) -> Row:
        """Request cancellation only for the exact run; terminal states are permanent."""
        with self._lock:
            job = self._get(job_id)[1]
            if job.phase == "running":
                job.stop.set()
        job.done.wait(0.4)
        return self.status(job_id)

    def result(self, job_id: str) -> Row:
        """Decode an independent copy only after successful completion."""
        with self._lock:
            data = self._get(job_id)[1].output
        if data is None:
            raise ConfigError("Only a completed calculation has results.")
        return compute.decode_object(data)

    def binding_for(self, job_id: str) -> str:
        """Allow the API to verify the original graph before applying or exporting."""
        with self._lock:
            return self._get(job_id)[0].binding

    def source_for(self, job_id: str) -> Row:
        """Return a fresh copy of the reviewed graph context, never sent to the worker."""
        with self._lock:
            return compute.decode_object(self._get(job_id)[0].source)

    def review_for(self, job_id: str) -> Row:
        """Return the engine's review metadata without its one-use launch ticket."""
        with self._lock:
            return compute.decode_object(self._get(job_id)[0].info)
