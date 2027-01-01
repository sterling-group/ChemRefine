"""Institutional compute services over an operator-authenticated session.

Only the site operator chooses a principal, a private profile, an immutable
workflow and the accounting limits. No request accepts a shell command,
credentials, an input upload, a private path, or a native job identifier.
"""

from __future__ import annotations

import base64
import hashlib
import io as streams
import json
import secrets
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import Field, TypeAdapter, model_validator

from chemrefine import (
    cloud_plan,
    cluster,
    compute,
    federation_results,
    io,
    portable,
    worker_registry,
    workflows,
)
from chemrefine import provider_sdk as sdk
from chemrefine import remote_wire as wire
from chemrefine.broker import Offer, ResourceRequirements, find
from chemrefine.calculation_request import Operation
from chemrefine.config import load_config
from chemrefine.errors import ConfigError
from chemrefine.federation_ledger import Ledger, Limits, Permit, Usage
from chemrefine.federation_transport import Exchange, SSHConnection, serve
from chemrefine.resources import ResourceName

__all__ = [
    "FederatedProvider",
    "Institution",
    "Ledger",
    "Limits",
    "Listing",
    "Partner",
    "Publication",
    "SSHConnection",
]


class Publication(wire.Record):
    """A site-owned CPU study pinned to its normalized manifest and execution limits."""

    name: ResourceName
    profile: ResourceName
    source: Path
    payload_sha256: wire.Digest
    engine: ResourceName
    cpus: int = Field(ge=1, le=1024)
    memory_gb: int = Field(ge=1, le=16384)
    minutes: int = Field(ge=1, le=10080)
    partition: ResourceName | None = None
    reference_run: wire.ID | None = None
    # Existing grant keys include the exact serialized publication.
    operation: Operation = Field(default="energy", exclude_if=lambda v: v == "energy")

    @model_validator(mode="after")
    def validate_source(self) -> Self:
        """Never publish the reference through a less restrictive release path."""
        if not self.source.is_absolute() or self.source.name != "input.yaml":
            raise ValueError("Choose an absolute path to the site's input.yaml.")
        ref = workflows.slurm_reference()
        if self.payload_sha256 == ref["payload"]:
            if (
                self.operation != "energy"
                or not self.reference_run
                or self.engine != ref["extra"]
                or (self.cpus, self.memory_gb, self.minutes) != (4, 8, 15)
            ):
                raise ValueError("The water service needs the sealed allocation and evidence.")
        elif self.reference_run:
            raise ValueError("Reference evidence cannot qualify a different study.")
        return self

    @classmethod
    def from_plan(cls, name: str, plan: portable.Plan, *, memory_gb: int, minutes: int) -> Self:
        """Pin a reviewed native scientific plan without submitting it or issuing a grant."""
        if not plan.calculation or plan.route == "provider":
            raise ConfigError("Review a native calculation at the publishing site.")
        if plan.payload_sha256 == workflows.slurm_reference()["payload"]:
            raise ConfigError(
                "Publish the water reference with Publication.water and its native receipt."
            )
        allocation = plan.allocation
        if allocation and (
            allocation.memory_gb,
            allocation.minutes,
            allocation.cpus,
            allocation.gpus,
        ) != (memory_gb, minutes, plan.cpus_per_job[0], 0):
            raise ConfigError("Use the reviewed Slurm allocation.")
        return cls(
            name=name,
            profile=plan.profile,
            source=plan.source / "input.yaml",
            payload_sha256=plan.payload_sha256,
            engine=plan.calculation.engine.lower(),
            operation=plan.calculation.operation,
            cpus=plan.cpus_per_job[0],
            memory_gb=memory_gb,
            minutes=minutes,
            partition=allocation.partition if allocation else None,
        )

    @classmethod
    def water(cls, name: str, run_id: str) -> Self:
        """Publish the exact CPU reference using a previously verified native receipt."""
        job = portable.job(run_id)
        status = job.status()
        if not job.water or job.route == "provider" or status["state"] != "complete":
            raise ConfigError("Choose a completed native water reference.")
        return cls(
            name=name,
            profile=job.profile,
            source=portable.water_reference(),
            payload_sha256=job.payload_sha256,
            engine=workflows.slurm_reference()["extra"],
            cpus=4,
            memory_gb=8,
            minutes=15,
            partition=status.get("partition"),
            reference_run=run_id,
        )

    @property
    def charge(self) -> int:
        """Admission is charged for the full requested CPU allocation."""
        return self.cpus * self.minutes


class Listing(wire.Record):
    """Only the public service identifier and terms cross the trust boundary."""

    institution: ResourceName
    service: ResourceName
    binding: wire.Digest
    payload_sha256: wire.Digest
    engine: ResourceName
    cpus: int = Field(ge=1, le=1024)
    memory_gb: int = Field(ge=1, le=16384)
    minutes: int = Field(ge=1, le=10080)
    expires_at: int
    allow_submit: bool
    allow_results: bool
    operation: Operation = Field(default="energy", exclude_if=lambda v: v == "energy")


class _Catalog(wire.Record):
    """Collect service listings visible to one authenticated principal."""

    institution: ResourceName
    services: tuple[Listing, ...]


class _List(wire.Record):
    """Request the accessible service catalog."""

    action: Literal["list"]


class _Selected(wire.Record):
    """Identify a particular published service and its binding."""

    service: ResourceName
    binding: wire.Digest


class _Inspect(_Selected):
    """Request live capacity for the selected publication."""

    action: Literal["inspect"]


class _Lookup(_Selected):
    """Request status or an authorized result by portable run ID."""

    action: Literal["status", "results"]
    run_id: wire.ID


class _Review(_Selected):
    """Ask the site to review an exact published input digest."""

    action: Literal["quote"]
    run_id: wire.ID
    payload_sha256: wire.Digest


class _Launch(_Selected):
    """Approve one current quote and any required repeat."""

    action: Literal["submit"]
    run_id: wire.ID
    quote_id: ResourceName
    acknowledge_previous: bool


class _Release(wire.Record):
    """Bind a bounded release to its verified digest."""

    digest: wire.Digest
    body: str = Field(max_length=1400000)


_REQUEST = TypeAdapter(
    Annotated[_List | _Inspect | _Lookup | _Review | _Launch, Field(discriminator="action")]
)
_NAME = TypeAdapter(ResourceName)


def _digest(*items: object) -> str:
    """Bind the service configuration without disclosing connection details."""
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class _Pending:
    """Retain the native plan and grant snapshot behind a quote."""

    request: _Review
    quote: sdk.Quote
    plan: portable.Plan
    permit: Permit


class Institution:
    """Owner-side catalog. Keep the ledger and every execution profile on the serving host."""

    def __init__(
        self,
        name: str,
        ledger: Ledger,
        services: tuple[Publication, ...],
        *,
        allow_submit: bool = False,
    ):
        self.name = _NAME.validate_python(name, strict=True)
        self.ledger = ledger
        self.services = {p.name: p for p in services}
        if len(self.services) != len(services):
            raise ConfigError("Duplicate service name.")
        self.allow_submit = allow_submit is True

    def key(self, service: str) -> str:
        """Grant scope changes if the deployment, study or private profile changes."""
        p = self.services[service]
        target = compute.get_target(p.profile)
        if target.kind not in ("local", "ssh", "cluster") or bool(p.partition) != (
            target.kind == "cluster"
        ):
            raise ConfigError("Use a local, SSH workstation or remote Slurm publication.")
        return _digest(
            self.name,
            p.model_dump_json(),
            target.model_dump_json(),
            worker_registry.current(target).key,
        )

    def grant(
        self, member: str | None, service: str, limits: Limits | None, *, hours: int = 24
    ) -> int:
        """Set or revoke a member grant. A None member selects the service-wide grant."""
        return self.ledger.grant(member, self.key(service), limits, hours=hours)

    def usage(self, member: str | None, service: str) -> Usage:
        """Read the owner's usage ledger without contacting a scheduler."""
        return self.ledger.usage(member, self.key(service))

    def session(self, member: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
        """Create a fresh conversation bound to a principal authenticated by the operator."""
        return _Session(self, _NAME.validate_python(member, strict=True)).handle

    def serve(self, member: str) -> None:
        """Serve one trusted SSH forced command. Never obtain member from client input."""
        serve(self.session(member), sys.stdin.buffer, sys.stdout.buffer)


def _offer(p: Publication) -> Offer:
    """Require the site broker to inspect its own worker and enforce its own review."""
    request = ResourceRequirements(
        engine=p.engine,
        cpus=p.cpus,
        memory_gb=p.memory_gb,
        partition=p.partition,
        walltime_minutes=p.minutes if p.partition else None,
        qualified=p.reference_run is not None,
    )
    offers = find(
        request, on=p.profile, runs={p.profile: p.reference_run} if p.reference_run else None
    )
    if not offers:
        raise ConfigError("The requested service is unavailable.")
    return offers[0]


def _advertise(p: Publication) -> sdk.ProviderCapabilities:
    """Describe just the offered service slot. No scheduler, hostname or private run IDs."""
    observed = _offer(p).provider.observed
    if not observed:
        raise ConfigError("Missing provider observation.")
    engines = tuple(engine for engine in observed.engines if engine.name == p.engine)
    public = sdk.Observation(
        system=observed.system,
        architecture=observed.architecture,
        python_version=observed.python_version,
        chemrefine_version=observed.chemrefine_version,
        usable_cpus=p.cpus,
        memory_mb=p.memory_gb * 1000,
        engines=engines,
    )
    return sdk.ProviderCapabilities(
        status="observed",
        observed_at=int(time.time()),
        observed=public,
        resource=sdk.ComputeResource(
            name=p.name, kind="ssh", cpus=p.cpus, gpus=0, memory_gb=p.memory_gb
        ),
    )


def _check_study(p: Publication) -> None:
    """Check one normalized operator-owned study before any worker review or admission."""
    shape = sdk.ComputeResource(name=p.name, kind="ssh", cpus=p.cpus, memory_gb=p.memory_gb, gpus=0)
    folder = p.source.parent
    summary = cloud_plan.transport_plan(shape, folder)
    if summary["sources"] != ["."] or summary["needs_gpu"]:
        raise ConfigError("Publish one CPU workflow.")
    with io.user_write(folder), tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp).resolve()
        cloud_plan.transport_stage(shape, folder, tree, summary["digest"])
        stream = streams.BytesIO()
        if (
            wire.pack(tree, stream) != p.payload_sha256
            or stream.tell() + 2048 > federation_results.MAX_RELEASE_BYTES
        ):
            raise ConfigError("Catalog inputs changed or exceed the release limit.")
        cfg = load_config(tree / "000000" / "input.yaml")
        seed = cfg.input or cfg.default_input()
        if (
            len(cfg.steps) != 1
            or cfg.steps[0].step != 1
            or cfg.steps[0].operation != ("sp" if p.operation == "energy" else p.operation)
            or cfg.steps[0].engine != p.engine
            or cfg.max_cores != p.cpus
            or seed.suffix != ".xyz"
            or len(io.read_xyz_frames(seed)) != 1
        ):
            raise ConfigError("Publish one explicit CPU calculation on one geometry.")
        if p.operation != "energy":
            federation_results.verify_calculation_inputs(
                tree / "000000", p.operation, summary["files"]
            )


def _plan(p: Publication) -> portable.Plan:
    """Prepare a native plan with the published resource limits."""
    if not p.reference_run:
        _check_study(p)
    offer = _offer(p)
    allocation = None
    if p.partition and not p.reference_run:
        allocation = cluster.Allocation(
            name=p.profile,
            partition=p.partition,
            cpus=p.cpus,
            python=worker_registry.current(compute.get_target(p.profile)).python,
            gpus=0,
            memory_gb=p.memory_gb,
            minutes=p.minutes,
        )
    plan = portable.plan(p.source, on=offer, partition=p.partition, allocation=allocation)
    if plan.payload_sha256 != p.payload_sha256 or plan.cpus_per_job != (p.cpus,):
        raise ConfigError("Published study has changed.")
    return plan


class _Session:
    """Quotes live only in this authenticated session. Admitted jobs survive disconnection."""

    def __init__(self, site: Institution, member: str):
        self.site = site
        self.member = member
        self.quotes: dict[str, _Pending] = {}

    def _listing(self, p: Publication, key: str, permit: Permit) -> Listing:
        """Construct public terms for the current grant pair."""
        return Listing(
            institution=self.site.name,
            service=p.name,
            binding=_digest(key, self.member, permit.service_revision, permit.principal_revision),
            payload_sha256=p.payload_sha256,
            engine=p.engine,
            cpus=p.cpus,
            memory_gb=p.memory_gb,
            minutes=p.minutes,
            expires_at=permit.expires_at,
            allow_submit=self.site.allow_submit and permit.allow_submit,
            allow_results=permit.allow_results,
            operation=p.operation,
        )

    def _catalog(self) -> _Catalog:
        """Expose only services with active access for this member."""
        visible = []
        for p in self.site.services.values():
            try:
                key = self.site.key(p.name)
                permit = self.site.ledger.access(self.member, key, action="status")
            except ConfigError:
                continue
            visible.append(self._listing(p, key, permit))
        return _Catalog(institution=self.site.name, services=tuple(visible))

    def _review(
        self, request: _Review, p: Publication, listing: Listing, permit: Permit
    ) -> sdk.Quote:
        """Check the payload and bind a short-lived quote to this session."""
        if request.payload_sha256 != p.payload_sha256:
            raise ConfigError("This workflow is not published here.")
        now = int(time.time())
        self.quotes = {k: v for k, v in self.quotes.items() if v.quote.expires_at > now}
        existing = self.quotes.get(request.run_id)
        if existing:
            if existing.request != request or existing.permit != permit:
                raise ConfigError("Request or authorization changed.")
            return existing.quote
        if len(self.quotes) >= 32:
            raise ConfigError("Too many outstanding reviews.")
        plan = _plan(p)
        terms = sdk.Quote(
            run_id=request.run_id,
            payload_sha256=p.payload_sha256,
            quote_id=secrets.token_hex(16),
            expires_at=min(now + 600, permit.expires_at),
            repeat=plan.repeat,
            review_only=not listing.allow_submit,
        )
        self.quotes[request.run_id] = _Pending(request, terms, plan, permit)
        return terms

    def _submit(self, request: _Launch, key: str, p: Publication, listing: Listing) -> None:
        """Recheck consent and reserve capacity before a single dispatch."""
        pending = self.quotes.get(request.run_id)
        if (
            not pending
            or pending.request.service != p.name
            or pending.request.binding != request.binding
            or pending.quote.quote_id != request.quote_id
            or not listing.allow_submit
            or pending.quote.review_only
            or pending.quote.expires_at <= time.time()
            or (pending.quote.repeat and not request.acknowledge_previous)
        ):
            raise ConfigError("A current, explicitly approved quote is required.")
        self.site.ledger.admit(
            self.member,
            key,
            pending.permit,
            request.run_id,
            pending.plan.id,
            p.payload_sha256,
            cpu_minutes=p.charge,
            quote_expires_at=pending.quote.expires_at,
        )
        del self.quotes[request.run_id]
        pending.plan.submit(acknowledge_previous=request.acknowledge_previous)

    def _receipt(
        self, p: Publication, key: str, run_id: str, release: bool
    ) -> sdk.Receipt | _Release:
        """Reconcile the recorded attempt and restrict its public result."""
        ledger = self.site.ledger
        action: Literal["status", "results"] = "results" if release else "status"
        admission = ledger.lookup(self.member, key, run_id, action=action)
        try:
            job = portable.job(admission.native_id)
        except ConfigError:
            # A crash between admission and writing the native intent cannot
            # establish that it is safe to submit a replacement.
            if release:
                raise ConfigError("Results unavailable.") from None
            return sdk.Receipt(
                run_id=run_id,
                payload_sha256=p.payload_sha256,
                provider_job_id=run_id,
                state="unknown",
            )
        if (
            job.profile != p.profile
            or job.route == "provider"
            or admission.payload_sha256 != job.payload_sha256
            or job.payload_sha256 != p.payload_sha256
        ):
            raise ConfigError("Original identity unavailable.")
        state = job.status()["state"]
        if state not in ("complete", "cancelled", "failed"):
            state = job.recover()["state"]
        if state in ("complete", "cancelled", "failed"):
            ledger.finish(self.member, key, run_id, state)
        elif state not in ("queued", "running"):
            state = "unknown"
        digest = None
        if state == "complete":
            digest, body = (
                federation_results.export_result(job)
                if job.water
                else federation_results.export_table(job, operation=p.operation)
            )
            if release:
                return _Release(digest=digest, body=base64.b64encode(body).decode("ascii"))
        if release:
            raise ConfigError("Results unavailable.")
        return sdk.Receipt(
            run_id=run_id,
            payload_sha256=p.payload_sha256,
            provider_job_id=run_id,
            state=state,
            result_sha256=digest,
        )

    def handle(self, data: dict[str, Any]) -> dict[str, Any]:
        """The complete request allowlist. No caller-specified authority or native paths."""
        request = _REQUEST.validate_python(data, strict=True)
        if isinstance(request, _List):
            return self._catalog().model_dump(mode="json")
        if request.service not in self.site.services:
            raise ConfigError("Unknown publication.")
        p = self.site.services[request.service]
        key = self.site.key(p.name)
        review = isinstance(request, (_Inspect, _Review))
        permit = self.site.ledger.access(
            self.member, key, action="review" if review else "status", cpu_minutes=p.charge
        )
        listing = self._listing(p, key, permit)
        if listing.binding != request.binding:
            raise ConfigError("This listing has expired or changed.")
        response: wire.Record
        if isinstance(request, _Inspect):
            response = _advertise(p)
        elif isinstance(request, _Review):
            response = self._review(request, p, listing, permit)
        else:
            if isinstance(request, _Launch):
                self._submit(request, key, p, listing)
            response = self._receipt(
                p, key, request.run_id, isinstance(request, _Lookup) and request.action == "results"
            )
            self.site.ledger.lookup(
                self.member,
                key,
                request.run_id,
                action="results" if isinstance(response, _Release) else "status",
            )
        if self.site.key(p.name) != key or (
            review and self.site.ledger.access(self.member, key, cpu_minutes=p.charge) != permit
        ):
            raise ConfigError("Grant changed while preparing the response.")
        return response.model_dump(mode="json")


class Partner:
    """Member-side session pinned to one institution's public name and trusted exchange."""

    def __init__(self, institution: str, connection: Exchange):
        self.institution = _NAME.validate_python(institution, strict=True)
        self.connection = connection

    def catalog(self) -> tuple[Listing, ...]:
        """List only publications visible to the authenticated principal."""
        try:
            body = self.connection.call({"action": "list"})
            catalog = _Catalog.model_validate_json(json.dumps(body, allow_nan=False))
            names = {item.service for item in catalog.services}
            if (
                catalog.institution != self.institution
                or len(names) != len(catalog.services)
                or any(item.institution != self.institution for item in catalog.services)
            ):
                raise ValueError
            return catalog.services
        except (ValueError, TypeError):
            raise ConfigError("Unexpected institution catalog.") from None

    def provider(self, service: str) -> FederatedProvider:
        """Create a Phase 5 adapter for one authorized service."""
        for entry in self.catalog():
            if entry.service == service:
                return FederatedProvider(self.connection, entry)
        raise ConfigError("No accessible publication by that name.")


class FederatedProvider:
    """Provider SDK adapter. Only an exact catalog reference is sent across the connection."""

    api_version = sdk.API_VERSION

    def __init__(self, connection: Exchange, listing: Listing):
        self.connection = connection
        self.listing = listing
        self.identity = listing.binding

    def _call(self, action: str, **fields: Any) -> dict[str, Any]:
        """Send one operation with the original service binding."""
        if time.time() >= self.listing.expires_at:
            raise ConfigError("Grant expired.")
        return self.connection.call(
            dict(
                action=action, service=self.listing.service, binding=self.listing.binding, **fields
            )
        )

    def capabilities(self) -> sdk.ProviderCapabilities:
        """Only service capacity and the published engine are visible."""
        row = sdk.ProviderCapabilities.model_validate_json(json.dumps(self._call("inspect")))
        listing = self.listing
        if (
            row.name != listing.service
            or row.resource.kind != "ssh"
            or row.resource.cpus != listing.cpus
            or row.resource.memory_gb != listing.memory_gb
            or row.resource.gpus != 0
            or row.qualification
            or not row.observed
            or [e.name for e in row.observed.engines] != [listing.engine]
        ):
            raise ConfigError("Unexpected publication capabilities.")
        capability = sdk.CalculationCapability(
            engine=listing.engine, operations=(listing.operation,)
        )
        return row.model_copy(update={"calculations": (capability,)})

    def quote(self, request: sdk.QuoteRequest) -> sdk.Quote:
        """Match the published digest on the client before sending a review request."""
        item = self.listing
        r = request.requirements
        if (
            request.payload_sha256 != item.payload_sha256
            or request.partition
            or r.partition
            or r.walltime_minutes
            or r.gpus
            or r.cpus > item.cpus
            or (r.memory_gb or 0) > item.memory_gb
            or r.engine not in (None, item.engine)
            or r.operation not in (None, item.operation)
        ):
            raise ConfigError("The requested workflow or resources are outside this publication.")
        quote = sdk.Quote.model_validate(
            self._call("quote", run_id=request.run_id, payload_sha256=item.payload_sha256)
        )
        if quote.review_only == item.allow_submit or quote.cost_usd is not None:
            raise ConfigError("Unexpected federation terms.")
        return sdk.validate_quote(request, quote)

    def submit(self, submission: sdk.Submission) -> sdk.Receipt:
        """No uploaded code. The operator executes only the site's own immutable study."""
        if not self.listing.allow_submit or self.quote(submission.request) != submission.quote:
            raise ConfigError("Submission refused.")
        return sdk.Receipt.model_validate(
            self._call(
                "submit",
                run_id=submission.request.run_id,
                quote_id=submission.quote.quote_id,
                acknowledge_previous=submission.acknowledge_previous,
            )
        )

    def status(self, run_id: str) -> sdk.Receipt:
        """Query only this principal's original receipt."""
        return sdk.Receipt.model_validate(self._call("status", run_id=run_id))

    def results(self, run_id: str) -> bytes:
        """Accept only the bounded, canonical result format of the approved publication."""
        if not self.listing.allow_results:
            raise ConfigError("No result release grant.")
        reply = _Release.model_validate(self._call("results", run_id=run_id))
        body = base64.b64decode(reply.body, validate=True)
        digest = self.listing.payload_sha256
        if digest == workflows.slurm_reference()["payload"]:
            if self.listing.operation != "energy":
                raise ConfigError("The sealed reference is an energy service.")
            federation_results.validate_release(body, reply.digest)
        else:
            federation_results.validate_table(
                body, reply.digest, digest, operation=self.listing.operation
            )
        return body
