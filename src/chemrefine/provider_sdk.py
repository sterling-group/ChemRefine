"""Public SDK for explicitly trusted, versioned compute provider adapters.

The broker matches declarations. Only Plan.submit passes the reviewed file bytes
to a provider, after the controller has durably claimed the portable run ID.
"""

from __future__ import annotations

import io as streams
import math
import re
import secrets
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from chemrefine import cloud_plan, io, paths, portable, workflows
from chemrefine import remote_wire as wire
from chemrefine.broker import Offer, Offers, Rejection, ResourceBroker, ResourceRequirements
from chemrefine.errors import ConfigError
from chemrefine.provider_conformance import (
    ConformanceReport,
    check_provider,
    validate_capabilities,
    validate_quote,
    validate_receipt,
)
from chemrefine.provider_plugins import (
    API_VERSION,
    ENTRY_POINT_GROUP,
    Cancellable,
    ComputeProvider,
    ProviderPlugins,
    Quote,
    QuoteRequest,
    Receipt,
    Submission,
    plugins,
    provider_identity,
)
from chemrefine.provider_probe import GPU, Engine, Observation, Partition
from chemrefine.providers import (
    CalculationCapability,
    ProviderCapabilities,
    ProviderRegistry,
    QualificationSuite,
)
from chemrefine.resources import ComputeResource

__all__ = [
    "API_VERSION",
    "ENTRY_POINT_GROUP",
    "GPU",
    "CalculationCapability",
    "Cancellable",
    "ComputeProvider",
    "ComputeResource",
    "ConfigError",
    "ConformanceReport",
    "Engine",
    "Observation",
    "Partition",
    "ProviderCapabilities",
    "ProviderPlugins",
    "ProviderReview",
    "Quote",
    "QuoteRequest",
    "Receipt",
    "ResourceRequirements",
    "Submission",
    "check_provider",
    "pack_results",
    "plugins",
    "result_digest",
    "unpack_inputs",
    "validate_capabilities",
    "validate_quote",
    "validate_receipt",
]


def unpack_inputs(submission: Submission, destination: Path) -> None:
    """Unpack a verified transfer into a fresh private tree containing 000000/input.yaml."""
    wire.unpack(streams.BytesIO(submission.payload), destination, submission.request.payload_sha256)
    files = submission.request.files
    if wire.file_count(destination) != len(files) or not all(
        io.file_there(destination / "000000" / name) for name in files
    ):
        raise ConfigError("Submitted files differ from the quote manifest.")


def result_digest(root: Path) -> str:
    """Calculate the portable manifest for the complete numbered result tree."""
    return wire.pack(root)


def pack_results(root: Path) -> bytes:
    """Return the same framed, link-free result tree used by portable workers."""
    stream = streams.BytesIO()
    wire.pack(root, stream)
    return stream.getvalue()


def refresh(name: str, identity: str | None, run_id: str | None = None) -> ProviderCapabilities:
    """Recheck one deployment and corroborate any qualification against local evidence."""
    provider = plugins.get(name)
    if provider_identity(provider) != identity:
        raise ConfigError("Registered provider changed. Repeat provider selection.")
    row = validate_capabilities(provider)
    q = row.qualification
    if run_id is not None:
        from chemrefine.provider_execution_evidence import external_qualification

        evidence = external_qualification(name, row, run_id)
        return ProviderCapabilities(
            resource=row.resource,
            observed=row.observed,
            status="observed",
            observed_at=row.observed_at,
            calculations=row.calculations,
            provider_identity=identity,
            qualification=evidence,
            configured_hourly_usd=row.configured_hourly_usd,
        )
    # A native bridge must explicitly bind the existing deployment and original run.
    if q and (
        q.route == "provider"
        or row.observed is None
        or getattr(provider, "profile", None) != row.resource.name
        or getattr(provider, "run_id", None) != q.run_id
        or QualificationSuite.water().verify(row.resource, row.observed, q.run_id) != q
    ):
        raise ConfigError("Unverified provider evidence.")
    return row


def find(
    names: str | Sequence[str],
    requirements: ResourceRequirements,
    *,
    runs: Mapping[str, str] | None = None,
) -> Offers:
    """Match only explicitly registered providers. Never load code from a search."""
    selected = (names,) if isinstance(names, str) else tuple(names)
    if not selected or len(selected) != len(set(selected)):
        raise ConfigError("Select distinct registered provider names.")
    ids = dict(runs or {})
    if not ids.keys() <= set(selected) or not all(
        isinstance(k, str) and re.fullmatch("[0-9a-f]{20}", k) for k in ids.values()
    ):
        raise ConfigError("Provide a portable ID for a selected provider.")
    identities = {name: provider_identity(plugins.get(name)) for name in selected}
    offers = []
    rejected = []
    for name, identity in identities.items():
        try:
            row = refresh(name, identity, ids.get(name))
        except ConfigError:
            rejected.append(Rejection(name, ("Provider inspection or qualification failed.",)))
            continue
        result = ResourceBroker(ProviderRegistry(providers=(row,))).find(requirements)
        if result:
            offers.append(result[0].for_plugin(name, identity))
        else:
            rejected.append(Rejection(name, result.rejected[0].reasons))
    return Offers(tuple(offers), tuple(rejected))


def _quote(provider: ComputeProvider, request: QuoteRequest) -> Quote:
    """Call an adapter without echoing arbitrary provider diagnostics."""
    try:
        terms = provider.quote(request.model_copy(deep=True))
    except Exception:
        raise ConfigError("Provider could not quote this workflow.") from None
    return validate_quote(request, terms)


def _cost(quote: Quote, maximum: float | None, unknown: bool) -> None:
    """Require explicit consent for a charge or an unpriced submission."""
    if maximum is not None and (
        type(maximum) not in (int, float) or not math.isfinite(maximum) or maximum < 0
    ):
        raise ConfigError("Use a finite nonnegative USD ceiling.")
    if quote.cost_usd is None:
        if unknown is not True or maximum is not None:
            raise ConfigError("Unknown cost. Review terms and set accept_unknown_cost=True.")
    elif quote.cost_usd > (maximum or 0):
        raise ConfigError("Provider charge exceeds the approved max_cost_usd.")


@dataclass(frozen=True)
class ProviderReview:
    """The exact request, quote and in-process adapter selected during planning."""

    request: QuoteRequest
    quote: Quote
    identity: str
    offer: Offer
    adapter: ComputeProvider = field(repr=False, compare=False)

    def show(self) -> None:
        """Display public deployment and quote terms without provider credentials."""
        amount = "unknown" if self.quote.cost_usd is None else f"{self.quote.cost_usd} USD"
        print("Quoted requirements", self.request.requirements.model_dump(exclude_none=True))
        print(f"Provider {self.identity} · quote {self.quote.quote_id} · {amount}")
        print(
            "Quote expires",
            time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(self.quote.expires_at)),
        )
        if self.request.partition:
            print("Partition", self.request.partition)
        if self.quote.review_only:
            print("Review only · execution disabled")
        if self.quote.repeat:
            print("The provider reports a previous match. Explicit acknowledgement required.")

    def submit(
        self, plan: portable.Plan, acknowledge: bool, maximum: float | None, unknown: bool
    ) -> portable.Job:
        """Revalidate the plan and dispatch the exact approved bytes once."""
        from chemrefine import provider_runs

        request = self.request
        if (
            plan.route != "provider"
            or plan.profile != self.offer.name
            or plan.id != request.run_id
            or plan.payload_sha256 != request.payload_sha256
            or plan.files != request.files
            or plugins.get(plan.profile) is not self.adapter
        ):
            raise ConfigError("Provider plan or registration changed.")
        validate_quote(request, self.quote)
        if self.quote.review_only:
            raise ConfigError("This quote is for review only. No submission is permitted.")
        _cost(self.quote, maximum, unknown)
        row = self.offer.recheck()
        _partition(self.offer, row, request.partition, request.requirements)
        if plugins.get(plan.profile) is not self.adapter:
            raise ConfigError("Provider changed before requoting.")
        if _quote(self.adapter, request) != self.quote:
            raise ConfigError("Provider terms changed. Review a fresh plan.")
        with io.user_write(plan.source), tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp).resolve()
            cloud_plan.transport_stage(row.resource, plan.source, tree, plan.digest)
            packed = streams.BytesIO()
            if wire.pack(tree, packed) != request.payload_sha256:
                raise ConfigError("Workflow changed after provider review.")
        if (
            plugins.get(plan.profile) is not self.adapter
            or provider_identity(self.adapter) != self.identity
        ):
            raise ConfigError("Provider changed during review.")
        submission = Submission(
            request, validate_quote(request, self.quote), packed.getvalue(), acknowledge
        )
        job = portable.Job(
            id=plan.id,
            profile=plan.profile,
            route="provider",
            digest=plan.digest,
            payload_sha256=request.payload_sha256,
            created=time.time_ns(),
            calculation=plan.calculation,
        )
        root = wire.directory("portable", job.id, create=True)
        wire.save(root / "intent.json", job)
        observed = row.observed
        fingerprint = (
            QualificationSuite.water().fingerprint(row.resource, observed) if observed else None
        )
        provider_runs.submit(job, submission, self.adapter, environment_sha256=fingerprint)
        return job


def _partition(
    offer: Offer,
    row: ProviderCapabilities,
    partition: str | None,
    requirements: ResourceRequirements,
) -> str | None:
    """Keep the selected partition within both the offered and refreshed capacity."""
    selected = partition or offer.requirements.partition
    if not selected and len(offer.partitions) == 1:
        selected = offer.partitions[0]
    current = ResourceBroker(ProviderRegistry(providers=(row,))).find(requirements)
    if not current:
        raise ConfigError("Provider cannot meet the effective workflow layout.")
    if offer.partitions:
        if selected not in offer.partitions or selected not in current[0].partitions:
            raise ConfigError("Select a matching provider partition.")
    elif selected is not None:
        raise ConfigError("This provider did not offer a partition.")
    return selected


def review(offer: Offer, workflow: Path, partition: str | None, min_cpus: int) -> portable.Plan:
    """Create a metadata-only provider quote for a locally validated single workflow."""
    if min_cpus > offer.requirements.cpus or offer.requirements.accelerator:
        raise ConfigError("Select the required CPU count in find. GPU models are inventory only.")
    provider = plugins.get(offer.name)
    identity = provider_identity(provider)
    row = offer.recheck()
    summary = cloud_plan.transport_plan(row.resource, workflow.parent)
    if summary["sources"] != ["."]:
        raise ConfigError("Provider plans require one self-contained input.yaml.")
    payload, cpus, memory_mb = portable.inspect_workflow(
        workflow.parent,
        row.resource,
        summary["digest"],
        offer.requirements.cpus,
        local=False,
        offer=offer,
    )
    if (
        workflow.parent == paths.data_home() / "slurm-examples" / "water-v1"
        and payload != workflows.slurm_reference()["payload"]
    ):
        raise ConfigError("Staged inputs do not match the sealed water reference.")
    effective = offer.requirements.model_dump()
    effective["cpus"] = max(cpus)
    effective["memory_gb"] = max(effective["memory_gb"] or 0, math.ceil(memory_mb / 1000)) or None
    requirements = ResourceRequirements.model_validate(effective)
    chosen = _partition(offer, row, partition, requirements)
    request = QuoteRequest(
        run_id=secrets.token_hex(10),
        payload_sha256=payload,
        requirements=requirements,
        files=tuple(summary["files"]),
        partition=chosen,
    )
    if plugins.get(offer.name) is not provider or provider_identity(provider) != identity:
        raise ConfigError("Provider changed before quote review.")
    quote = _quote(provider, request)
    if (
        provider_identity(plugins.get(offer.name)) != identity
        or plugins.get(offer.name) is not provider
    ):
        raise ConfigError("Provider changed during quote review.")
    return portable.Plan(
        id=request.run_id,
        profile=offer.name,
        route="provider",
        source=workflow.parent,
        files=request.files,
        changes=tuple(summary["normalizations"]),
        cpus_per_job=cpus,
        digest=summary["digest"],
        payload_sha256=payload,
        destination=identity,
        _approval="",
        _review=None,
        _expires=time.monotonic() + 900,
        _offer=offer,
        provider_review=ProviderReview(request, quote, identity, offer, provider),
    )
