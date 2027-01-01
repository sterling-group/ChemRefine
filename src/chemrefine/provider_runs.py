"""Durable receipts for one approved external workflow. Recovery never submits work."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import field_validator

from chemrefine import io, portable_files
from chemrefine import remote_wire as wire
from chemrefine.errors import ConfigError
from chemrefine.provider_conformance import validate_quote, validate_receipt
from chemrefine.provider_plugins import (
    API_VERSION,
    Cancellable,
    ComputeProvider,
    Quote,
    QuoteRequest,
    Receipt,
    Submission,
    plugins,
    provider_identity,
)
from chemrefine.provider_sdk import unpack_inputs
from chemrefine.resources import ResourceName

if TYPE_CHECKING:
    from chemrefine.portable import Job

_ACTIVE = {"queued", "running"}
_COLLECT = {"transfer_pending", "transfer_failed", "complete"}


class _Run(wire.Record):
    """Preserve the reviewed terms, deployment identity and last accepted state."""

    api_version: str
    identity: ResourceName
    profile: ResourceName
    digest: wire.Digest
    request: QuoteRequest
    quote: Quote
    acknowledge_previous: bool
    environment_sha256: wire.Digest | None = None
    provider_job_id: ResourceName | None = None
    result_sha256: wire.Digest | None = None
    state: Literal[
        "unknown",
        "queued",
        "running",
        "cancelling",
        "cancelled",
        "failed",
        "transfer_pending",
        "transfer_failed",
        "complete",
    ] = "unknown"

    @field_validator("request", mode="before")
    @classmethod
    def _request(cls, value: object) -> object:
        """Decode the strict manifest tuple from the JSON array read by wire.load."""
        if isinstance(value, dict):
            return QuoteRequest.model_validate_json(json.dumps(value))
        return value


@contextmanager
def _claim(job: Job) -> Iterator[Path]:
    """Fence mutations across processes. Offline status remains available while busy."""
    root = wire.directory("portable", job.id)
    with io.user_write(root), os.fdopen(portable_files.open_private(root / "update"), "r+b") as fd:
        try:
            portable_files.lock(fd.fileno(), blocking=False)
        except BlockingIOError:
            raise ConfigError("An update is in progress for this provider run.") from None
        yield root


def _matches_calculation(job: Job, request: QuoteRequest) -> bool:
    """A scientific job must agree with the engine and operation reviewed by the provider."""
    science = job.calculation
    requirements = request.requirements
    return science is None or (
        requirements.operation == science.operation
        and requirements.engine == science.engine.lower()
    )


def _read(root: Path, job: Job) -> _Run:
    """Require the original client ID, provider, manifest and protocol on every read."""
    run = wire.load(root / "provider.json", _Run)
    if (
        job.route != "provider"
        or run.api_version != API_VERSION
        or run.profile != job.profile
        or run.digest != job.digest
        or run.request.run_id != job.id
        or run.quote.run_id != job.id
        or run.request.payload_sha256 != job.payload_sha256
        or not _matches_calculation(job, run.request)
        or run.quote.payload_sha256 != job.payload_sha256
        or (run.state in _COLLECT) != bool(run.result_sha256)
        or (run.state != "unknown" and not run.provider_job_id)
    ):
        raise ConfigError("Provider receipt does not match this run.")
    return run


def _bound(run: _Run) -> ComputeProvider:
    """Resolve only an explicitly registered adapter for the original deployment."""
    provider = plugins.get(run.profile)
    if provider_identity(provider) != run.identity:
        raise ConfigError("Restore the original provider registration for this job.")
    return provider


def _observe(run: _Run, provider: ComputeProvider, action: Callable[[], Receipt]) -> _Run:
    """Check replies before pinning the first provider job ID and terminal digest."""
    try:
        response = action()
    except Exception:
        raise ConfigError("Provider request interrupted. Recover this run by ID.") from None
    receipt = validate_receipt(run.request, response, provider_job_id=run.provider_job_id)
    if (
        _bound(run) is not provider
        or (run.result_sha256 and receipt.result_sha256 != run.result_sha256)
        # A transient loss of status cannot erase the last confirmed active
        # state. Otherwise running -> unknown -> queued bypasses the next guard.
        or (run.state in _ACTIVE and receipt.state == "unknown")
        or (run.state == "running" and receipt.state == "queued")
    ):
        raise ConfigError("Provider identity, completion evidence or state changed unexpectedly.")
    state: str = receipt.state
    if state == "complete":
        state = "transfer_pending"
    elif run.state == "cancelling" and state in _ACTIVE | {"unknown"}:
        state = "cancelling"
    return run.model_copy(
        update={
            "state": state,
            "provider_job_id": receipt.provider_job_id,
            "result_sha256": receipt.result_sha256,
        }
    )


def submit(
    job: Job,
    submission: Submission,
    provider: ComputeProvider,
    *,
    environment_sha256: str | None = None,
) -> None:
    """Commit the binding before the one possible handoff, including on lost replies."""
    with _claim(job) as root:
        path = root / "provider.json"
        request = submission.request
        if (
            job.route != "provider"
            or request.run_id != job.id
            or request.payload_sha256 != job.payload_sha256
            or not _matches_calculation(job, request)
            or not io.absent(path)
            or path.is_symlink()
        ):
            raise ConfigError("Invalid or previously claimed provider submission.")
        run = _Run(
            api_version=API_VERSION,
            identity=provider_identity(provider),
            profile=job.profile,
            digest=job.digest,
            request=request.model_copy(deep=True),
            quote=validate_quote(request, submission.quote),
            acknowledge_previous=submission.acknowledge_previous,
            environment_sha256=environment_sha256,
        )
        if _bound(run) is not provider:
            raise ConfigError("The selected provider changed before submission.")
        try:
            unpack_inputs(submission, root / "inputs")
        except (OSError, ValueError):
            raise ConfigError("Invalid or unverified provider input stream.") from None
        wire.save(path, run)
        portable_files.sync_directory(root)
        try:
            accepted = _observe(run, provider, lambda: provider.submit(submission))
        except ConfigError:
            # A missing or invalid acknowledgement cannot establish rejection.
            return
        wire.save(path, accepted)


def status(job: Job) -> dict[str, Any]:
    """Show local evidence even if the adapter is missing or another process is polling."""
    root = wire.directory("portable", job.id)
    run = _read(root, job)
    return {
        "run_id": job.id,
        "profile": run.profile,
        "provider_job_id": run.provider_job_id,
        "state": run.state,
        "digest": run.digest,
        "payload_sha256": run.request.payload_sha256,
        "workflows": 1,
        "results": str(root / "results"),
        "result_sha256": run.result_sha256,
    }


def _verify(root: Path, tree: Path, run: _Run) -> None:
    """Require one successful workflow and every original file, byte for byte."""
    inputs = root / "inputs"
    folder = tree / "000000"
    if (
        wire.pack(tree) != run.result_sha256
        or wire.pack(inputs) != run.request.payload_sha256
        or io.tree_entries(tree) != [(folder, True)]
        or not io.file_there(folder / "success")
        or (folder / "status").stat().st_size > 16
        or (folder / "status").read_bytes().strip() != b"0"
    ):
        raise ValueError
    for name in run.request.files:
        original = inputs / "000000" / name
        returned = folder / name
        if (
            returned.stat().st_size != original.stat().st_size
            or returned.read_bytes() != original.read_bytes()
        ):
            raise ValueError


def _collect(root: Path, run: _Run, provider: ComputeProvider) -> _Run:
    """Publish only a verified private tree. Never replace a pre-existing destination."""
    destination = root / "results"
    try:
        with io.tree_write(root), tempfile.TemporaryDirectory(dir=root) as tmp:
            tree = Path(tmp) / "snapshot"
            body = provider.results(run.request.run_id)
            if type(body) is not bytes or _bound(run) is not provider:
                raise ValueError
            wire.unpack(BytesIO(body), tree, str(run.result_sha256))
            _verify(root, tree, run)
            # os.rename can silently replace an empty directory on POSIX. Claim
            # results exclusively, then publish the single verified workflow in
            # one move. A competing destination is never adopted or removed.
            portable_files.mkdir_private(destination)
            try:
                (tree / "000000").rename(destination / "000000")
            except BaseException:
                with io.cleanup():
                    destination.rmdir()
                raise
            portable_files.sync_directory(destination)
            portable_files.sync_directory(root)
    except Exception:
        return run.model_copy(update={"state": "transfer_failed"})
    return run.model_copy(update={"state": "complete"})


def recover(job: Job) -> dict[str, Any]:
    """Poll the original ID and collect a complete result without ever replaying submit."""
    with _claim(job) as root:
        path = root / "provider.json"
        run = _read(root, job)
        destination = root / "results"
        if run.state in {"failed", "cancelled"}:
            return status(job)
        if run.state in _COLLECT and (destination.is_symlink() or not io.absent(destination)):
            try:
                _verify(root, destination, run)
            except Exception:
                raise ConfigError("Existing provider results failed verification.") from None
            if run.state == "complete":
                return status(job)
            run = run.model_copy(update={"state": "complete"})
        else:
            provider = _bound(run)
            run = _observe(run, provider, lambda: provider.status(job.id))
            if run.state == "transfer_pending":
                wire.save(path, run)
                run = _collect(root, run, provider)
        wire.save(path, run)
        return status(job)


def cancel(job: Job, *, confirm: bool) -> dict[str, Any]:
    """Request cancellation once, after a fresh match to the pinned active job."""
    if confirm is not True:
        raise ConfigError("Explicit confirmation is required to cancel a provider job.")
    with _claim(job) as root:
        path = root / "provider.json"
        run = _read(root, job)
        if run.state not in _ACTIVE:
            raise ConfigError("Only a known active provider job can be cancelled.")
        provider = _bound(run)
        if not isinstance(provider, Cancellable):
            raise ConfigError("This provider does not support cancellation.")
        run = _observe(run, provider, lambda: provider.status(job.id))
        if run.state not in _ACTIVE:
            wire.save(path, run)
            raise ConfigError("The provider no longer confirms an active job.")
        run = run.model_copy(update={"state": "cancelling"})
        wire.save(path, run)
        reply = _observe(run, provider, lambda: provider.cancel(job.id))
        wire.save(path, reply)
        return status(job)
