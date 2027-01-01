"""Explicit, process-local registration of trusted Python compute providers.

Listing installed entry points reads metadata only. Loading a named provider
executes third-party code in this process and requires an explicit call.
"""

from __future__ import annotations

import inspect
import re
from dataclasses import dataclass, field
from importlib import metadata
from threading import RLock
from typing import Literal, Protocol, Self, runtime_checkable

from pydantic import Field, TypeAdapter, model_validator

from chemrefine import input_tree
from chemrefine import remote_wire as wire
from chemrefine.broker import ResourceRequirements
from chemrefine.errors import ConfigError
from chemrefine.providers import ProviderCapabilities
from chemrefine.resources import ResourceName

API_VERSION = "chemrefine.provider/1"
ENTRY_POINT_GROUP = "chemrefine.providers.v1"
_NAME = TypeAdapter(ResourceName)


class QuoteRequest(wire.Record):
    """Metadata for a single staged workflow. Files are relative names only."""

    run_id: wire.ID
    payload_sha256: wire.Digest
    requirements: ResourceRequirements
    files: tuple[str, ...] = Field(min_length=1, max_length=10_000)
    partition: ResourceName | None = None

    @model_validator(mode="after")
    def check_manifest(self) -> Self:
        """Reject duplicate names, absolute paths and nonportable path components."""
        if len(set(self.files)) != len(self.files):
            raise ValueError("Duplicate file in workflow manifest.")
        for name in self.files:
            if len(name) > 4096 or any(
                not input_tree.portable(part)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}", part)
                for part in name.split("/")
            ):
                raise ValueError("Expected a relative portable workflow filename.")
        if self.partition and self.requirements.partition not in (None, self.partition):
            raise ValueError("Partition conflicts with the resource request.")
        return self


class Quote(wire.Record):
    """Provider terms for an exact run. Expiry is UTC epoch seconds and unknown cost is None."""

    run_id: wire.ID
    payload_sha256: wire.Digest
    quote_id: ResourceName
    expires_at: int = Field(ge=0, le=253402300799)
    cost_usd: float | None = Field(None, ge=0, allow_inf_nan=False)
    currency: Literal["USD"] = "USD"
    repeat: bool = False
    review_only: bool = False


@dataclass(frozen=True)
class Submission:
    """The reviewed request, its quote and the staged wire stream. Omit bytes from logs."""

    request: QuoteRequest
    quote: Quote
    payload: bytes = field(repr=False)
    acknowledge_previous: bool = False

    def __post_init__(self) -> None:
        """Reject a cross-run quote or mutable payload before handing it to an adapter."""
        if (
            not isinstance(self.request, QuoteRequest)
            or not isinstance(self.quote, Quote)
            or not isinstance(self.payload, bytes)
            or self.request.run_id != self.quote.run_id
            or self.request.payload_sha256 != self.quote.payload_sha256
        ):
            raise ValueError("Expected matching submission metadata and immutable bytes.")
        if self.quote.review_only:
            raise ValueError("Review-only quotes cannot authorize execution.")
        if type(self.acknowledge_previous) is not bool or (
            self.quote.repeat and self.acknowledge_previous is not True
        ):
            raise ValueError("A repeat submission needs explicit acknowledgement.")


class Receipt(wire.Record):
    """Provider job identity and execution state for one portable run."""

    run_id: wire.ID
    payload_sha256: wire.Digest
    provider_job_id: ResourceName
    state: Literal["queued", "running", "complete", "failed", "cancelled", "unknown"]
    result_sha256: wire.Digest | None = None

    @model_validator(mode="after")
    def check_result(self) -> Self:
        """Only successful completion binds a verified result manifest."""
        if (self.state == "complete") != (self.result_sha256 is not None):
            raise ValueError("A result checksum is required only for complete receipts.")
        return self


@runtime_checkable
class ComputeProvider(Protocol):
    """Synchronous provider for one stable, publicly named deployment."""

    @property
    def api_version(self) -> str:
        """Protocol implemented by this adapter."""
        ...

    @property
    def identity(self) -> str:
        """Stable non-secret identifier for the deployment, independent of the local alias."""
        ...

    def capabilities(self) -> ProviderCapabilities:
        """Describe one worker using the provider discovery schema."""
        ...

    def quote(self, request: QuoteRequest, /) -> Quote:
        """Review the manifest without receiving inputs or starting work."""
        ...

    def submit(self, submission: Submission, /) -> Receipt:
        """Accept an approved submission once, keyed by its portable run ID."""
        ...

    def status(self, run_id: str, /) -> Receipt:
        """Report the original attempt without resubmission."""
        ...

    def results(self, run_id: str, /) -> bytes:
        """Return the exact wire.pack stream for the completed result tree."""
        ...


@runtime_checkable
class Cancellable(Protocol):
    """Optional cancellation support, separate from inspection and collection."""

    def cancel(self, run_id: str, /) -> Receipt:
        """Request cancellation of the matching run and return the observed state."""
        ...


def _name(value: object) -> str:
    """Reject unsafe names without including the input in diagnostics."""
    try:
        return _NAME.validate_python(value, strict=True)
    except ValueError:
        raise ConfigError("Expected a public provider name.") from None


def provider_identity(provider: ComputeProvider) -> str:
    """Check protocol shape, positional call signatures and deployment name without running jobs."""
    try:
        if (
            isinstance(provider, type)
            or not isinstance(provider, ComputeProvider)
            or provider.api_version != API_VERSION
        ):
            raise ValueError
        methods = ["capabilities", "quote", "submit", "status", "results"]
        if isinstance(provider, Cancellable):
            methods.append("cancel")
        for name in methods:
            method = getattr(provider, name)
            if inspect.iscoroutinefunction(method):
                raise ValueError
            inspect.signature(method).bind(*(() if name == "capabilities" else (None,)))
        return _name(provider.identity)
    except Exception:
        raise ConfigError("Invalid compute provider or incompatible API version.") from None


def _installed() -> tuple[metadata.EntryPoint, ...]:
    """Read the versioned group only when the caller requests entry point discovery."""
    try:
        return tuple(metadata.entry_points(group=ENTRY_POINT_GROUP))
    except Exception:
        raise ConfigError("Cannot read installed compute provider metadata.") from None


class ProviderPlugins:
    """An explicit registry. Importing the SDK never inspects or loads installed adapters."""

    def __init__(self) -> None:
        self._providers: dict[str, tuple[str, ComputeProvider]] = {}
        self._lock = RLock()

    def register(self, name: str, provider: ComputeProvider) -> ComputeProvider:
        """Bind a trusted adapter without changing any other registration."""
        key = _name(name)
        identity = provider_identity(provider)
        with self._lock:
            if key in self._providers:
                raise ConfigError("Provider name is already registered.")
            self._providers[key] = (identity, provider)
        return provider

    def get(self, name: str) -> ComputeProvider:
        """Resolve a registered adapter and reject a changed public identity."""
        with self._lock:
            record = self._providers.get(_name(name))
        if record is None:
            raise ConfigError("Unknown compute provider.")
        identity, provider = record
        if provider_identity(provider) != identity:
            raise ConfigError("Registered provider identity changed.")
        return provider

    def unregister(self, name: str) -> None:
        """Forget a local alias. Existing jobs and stored receipts remain unchanged."""
        with self._lock:
            if self._providers.pop(_name(name), None) is None:
                raise ConfigError("Unknown compute provider.")

    def names(self) -> tuple[str, ...]:
        """Return only aliases already registered in this process."""
        with self._lock:
            return tuple(sorted(self._providers))

    def available(self) -> tuple[str, ...]:
        """List installed entry point names without importing any implementation."""
        names = tuple(sorted(_name(item.name) for item in _installed()))
        if len(set(names)) != len(names):
            raise ConfigError("Duplicate compute provider entry point.")
        return names

    def load(self, name: str) -> ComputeProvider:
        """Import one unambiguous trusted entry point and call its zero-argument factory."""
        key = _name(name)
        if key in self.names():
            raise ConfigError("Provider name is already registered.")
        matches = [item for item in _installed() if item.name == key]
        if len(matches) != 1:
            raise ConfigError("Expected exactly one installed compute provider with this name.")
        try:
            provider = matches[0].load()()
        except Exception:
            raise ConfigError("Cannot load the selected compute provider factory.") from None
        return self.register(key, provider)


plugins = ProviderPlugins()
