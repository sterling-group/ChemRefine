"""Match resource requirements and bind a live offer to one reviewed workflow."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Self

from pydantic import Field, model_validator

from chemrefine import (
    __version__,
    cluster,
    compute,
    pool_store,
    portable,
    providers,
    runtime,
    worker_registry,
    worker_setup,
)
from chemrefine import remote_wire as wire
from chemrefine.broker_capacity import assess_capacity
from chemrefine.calculation_request import Operation
from chemrefine.config import Config
from chemrefine.engines.api import ExecutablesDeclaring, ProvisionableEngine, get_step_engine
from chemrefine.errors import ConfigError
from chemrefine.pool_policy import ComputePool
from chemrefine.providers import ProviderCapabilities, ProviderRegistry, QualificationSuite
from chemrefine.resources import ResourceName, ResourceRequest


class ResourceRequirements(wire.Record):
    """Hard requirements for one workflow on a single worker. CPUs are a per-job minimum."""

    engine: ResourceName | None = None
    operation: Operation | None = Field(default=None, exclude_if=lambda v: v is None)
    engine_version: str | None = Field(None, pattern=r"^[0-9][a-zA-Z0-9.+_-]{0,79}$")
    cpus: int = Field(1, ge=1, le=262144)
    memory_gb: int | None = Field(None, ge=1, le=16384)
    gpus: int = Field(0, ge=0, le=4096)
    accelerator: str | None = Field(None, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9 .+_()-]{0,127}$")
    partition: ResourceName | None = None
    walltime_minutes: int | None = Field(None, ge=1, le=10080)
    qualified: bool = False
    scope: ResourceName | None = None

    @model_validator(mode="after")
    def check_requirements(self) -> Self:
        """Reject ambiguous combinations before contacting a worker."""
        if self.operation and not self.engine:
            raise ValueError("A scientific operation requires an engine.")
        if self.engine_version and not self.engine:
            raise ValueError("An engine version requires an engine name.")
        if self.accelerator and not self.gpus:
            raise ValueError("An accelerator model requires a positive GPU count.")
        return self

    @property
    def needs_evidence(self) -> bool:
        """An explicit workload scope always requires a verified run."""
        return self.qualified or self.scope is not None


@dataclass(frozen=True)
class Rejection:
    """One provider that could not meet the request."""

    name: str
    reasons: tuple[str, ...]


def _binding(name: str) -> str:
    """Keep the selected private profile out of displays and serialized reports."""
    target = compute.get_target(name)
    return hashlib.sha256(target.model_dump_json().encode()).hexdigest()


def _check_pool(pool: ComputePool, name: str, cpus: int, gpus: int) -> str | None:
    """Conserve the aggregate ceilings even when selecting only a single member."""
    member = next(m for m in pool.members if m.profile == name)
    if member.hourly_usd:
        return "A metered member needs an explicit profile or the batch budget review."
    if cpus > pool.policy.max_cpus or gpus > pool.policy.max_gpus:
        return "The request exceeds the saved pool limits."
    return None


@dataclass(frozen=True)
class Offer:
    """A compatible provider. Only a live, explicitly scoped search can lead to a plan."""

    provider: ProviderCapabilities
    requirements: ResourceRequirements
    partitions: tuple[str, ...]
    _binding: str | None = field(default=None, repr=False)
    _pool: ComputePool | None = field(default=None, repr=False)
    _expires: float = field(default=0, repr=False)
    plugin: str | None = None

    @property
    def name(self) -> str:
        """The display name including a controller prefix for combined snapshots."""
        return self.plugin or self.provider.name

    @property
    def live(self) -> bool:
        """Indicate the source of the offer. A live offer is still subject to review."""
        return self._binding is not None

    def for_plugin(self, name: str, identity: str) -> Offer:
        """Bind a validated adapter to this match, leaving the underlying snapshot inert."""
        return replace(self, plugin=name, _binding=identity, _expires=time.monotonic() + 900)

    def _check_current(self) -> None:
        """Bracket blocking discovery with checks of the offer and its saved limits."""
        if time.monotonic() >= self._expires:
            raise ConfigError("Offer expired. Search again.")
        if self._pool and pool_store.load(self._pool.name) != self._pool:
            raise ConfigError("Saved pool changed. Search again.")

    def recheck(self) -> ProviderCapabilities:
        """Refresh just the selected destination. Reject drift without trying another target."""
        if not self.live or self.provider.controller is not None:
            raise ConfigError(
                "Snapshot offers are read-only. Search live on the original controller."
            )
        self._check_current()
        q = self.provider.qualification
        if self.plugin is not None:
            from chemrefine.provider_sdk import refresh

            fresh = refresh(
                self.plugin, self._binding, q.run_id if q and q.route == "provider" else None
            )
        else:
            if _binding(self.name) != self._binding:
                raise ConfigError("Selected profile changed. Search again.")
            runs = {self.name: q.run_id} if q else None
            fresh = providers.discover(on=[self.name], live=True, runs=runs)[self.name]
        old = self.provider.observed
        obs = fresh.observed
        if (
            fresh.resource != self.provider.resource
            or fresh.calculations != self.provider.calculations
            or not obs
            or not old
            or old.hostname_sha256 != obs.hostname_sha256
            or obs.worker_sha256 != old.worker_sha256
            or obs.architecture != old.architecture
            or obs.system != old.system
            or obs.chemrefine_version != old.chemrefine_version
            or obs.python_version != old.python_version
            or obs.engines != old.engines
            or obs.usable_cpus != old.usable_cpus
            or obs.memory_mb != old.memory_mb
            or obs.gpus != old.gpus
            or fresh.qualification != q
            or (self.plugin is None and _binding(self.name) != self._binding)
        ):
            raise ConfigError("Provider or qualification changed. Review a new offer.")
        updated = _match(fresh, self.requirements)
        if isinstance(updated, Rejection):
            raise ConfigError("Selected capacity changed. " + " ".join(updated.reasons))
        if self.partitions and set(self.partitions).isdisjoint(updated.partitions):
            raise ConfigError("No offered Slurm partition is still available. Search again.")
        self._check_current()
        return fresh

    def resolve(
        self,
        partition: str | None,
        allocation: cluster.Allocation | None,
        worker_sha256: str | None,
    ) -> tuple[str | None, cluster.Allocation | None, str | None]:
        """Resolve only reviewed resource choices and pin verified Slurm worker evidence."""
        fresh = self.recheck()
        request = self.requirements
        if request.accelerator:
            raise ConfigError(
                "GPU model matching is inventory only. Portable dispatch cannot pin a model."
            )
        if fresh.resource.kind != "cluster":
            return partition, allocation, worker_sha256
        chosen = partition or (allocation.partition if allocation else request.partition)
        if chosen is None and len(self.partitions) == 1:
            chosen = self.partitions[0]
        if chosen not in self.partitions:
            raise ConfigError("Select one of the offered Slurm partitions.")
        self.check_allocation(fresh, chosen, allocation)
        q = fresh.qualification
        if request.needs_evidence and q:
            if worker_sha256 is not None and worker_sha256 != q.worker_sha256:
                raise ConfigError("Worker pin differs from the qualified worker.")
            if runtime.bundled():
                if worker_setup.desktop_identity()[1] != q.worker_sha256:
                    raise ConfigError("Desktop worker differs from the qualified worker.")
                worker_sha256 = None
            else:
                worker_sha256 = q.worker_sha256
        return chosen, allocation, worker_sha256

    def check_allocation(
        self, row: ProviderCapabilities, partition: str, allocation: cluster.Allocation | None
    ) -> None:
        """Check the actual reservation, including defaults for the sealed water case."""
        r = self.requirements
        cpus, gpus, gb, minutes = (
            (4, 0, 8, 15)
            if allocation is None
            else (allocation.cpus, allocation.gpus, allocation.memory_gb, allocation.minutes)
        )
        if (
            cpus < r.cpus
            or gpus != r.gpus
            or gb < (r.memory_gb or 0)
            or (r.walltime_minutes and minutes != r.walltime_minutes)
            or (
                allocation
                and (
                    allocation.name != self.name
                    or allocation.partition != partition
                    or allocation.python
                    != worker_registry.current(compute.get_target(self.name)).python
                )
            )
        ):
            raise ConfigError("Slurm allocation does not match the offer.")
        fit = assess_capacity(
            row,
            cpus=cpus,
            memory_gb=gb,
            gpus=gpus,
            accelerator=None,
            partition=partition,
            walltime_minutes=minutes,
        )
        if fit.reasons:
            raise ConfigError(" ".join(fit.reasons))
        self.check_limits(cpus, gpus)

    def check_limits(self, cpus: int, gpus: int) -> None:
        """Prevent a workflow from exceeding the pool limits used for selection."""
        if self._pool:
            problem = _check_pool(self._pool, self.name, cpus, gpus)
            if problem:
                raise ConfigError(problem)

    def check_workflow(self, payload: str, fit: dict[str, Any], config: Config) -> None:
        """Bind the search to actual normalized workflow bytes and job layouts."""
        req = self.requirements
        q = self.provider.qualification
        if req.needs_evidence and (not q or q.payload_sha256 != payload):
            raise ConfigError("The qualified workflow must match the verified input payload.")
        observed = self.provider.observed
        available = {item.name for item in observed.engines} if observed else set()
        if req.operation:
            expected = "sp" if req.operation == "energy" else req.operation
            if len(config.steps) != 1 or config.steps[0].operation != expected:
                raise ConfigError("The selected operation differs from the submitted workflow.")
        engines = {step.engine for step in config.steps}
        needed = set()
        for step in config.steps:
            engine = get_step_engine(step)
            if isinstance(engine, ProvisionableEngine):
                needed.add(engine.backend_requirement(step.options or {}).extra)
            if isinstance(engine, ExecutablesDeclaring):
                needed.add(engine.executable_keys[0])
        if not needed <= available:
            raise ConfigError("Missing workflow software: " + ", ".join(sorted(needed - available)))
        if req.engine and req.engine not in engines | needed:
            raise ConfigError("The selected engine does not occur in the workflow.")
        peak = max((step["gpus"] for step in fit["steps"]), default=0)
        if peak != req.gpus:
            raise ConfigError("The workflow GPU requirement differs from the offer.")
        if peak and self._pool and fit["max_gpus"] is None:
            raise ConfigError("A pool GPU workflow needs an explicit concurrent GPU limit.")
        self.check_limits(fit["max_cores"], (fit["max_gpus"] or 0) if peak else 0)
        if self.provider.resource.kind != "cluster" and observed:
            # A smaller search minimum must not hide a larger actual job.
            for row in fit["steps"]:
                request = ResourceRequest.model_validate(
                    {k: row[k] for k in ResourceRequest.model_fields}
                )
                cores = min(fit["max_cores"], observed.usable_cpus or 0)
                if request.cpus > cores:
                    raise ConfigError("Workflow job exceeds observed CPU capacity.")
                cards = len(observed.gpus or ())
                gpu_limit = cards if fit["max_gpus"] is None else min(fit["max_gpus"], cards)
                demand = request.concurrent_memory_mb(cores, gpu_limit)
                if demand and demand > (observed.memory_mb or 0):
                    raise ConfigError(
                        "Observed memory cannot support the concurrent workflow jobs."
                    )


@dataclass(frozen=True)
class Offers:
    """Matches in the requested order and an explanation for each excluded provider."""

    matches: tuple[Offer, ...]
    rejected: tuple[Rejection, ...]

    def __len__(self) -> int:
        """Return the number of matching providers."""
        return len(self.matches)

    def __getitem__(self, index: int) -> Offer:
        """Select one offer without launching work."""
        return self.matches[index]

    def __iter__(self) -> Iterator[Offer]:
        """Iterate in declared preference order."""
        return iter(self.matches)

    def show(self) -> None:
        """Display matches and exclusions without exposing credentials or routes."""
        for item in self:
            site = ", ".join(item.partitions) or item.provider.resource.kind
            mode = "live" if item.live else "snapshot"
            print(f"{item.name} · {mode} · {site}")
        for row in self.rejected:
            print(f"{row.name} · excluded · {' '.join(row.reasons)}")

    def plan(self, workflow: str | Path, **options: Any) -> portable.Plan:
        """Review the first match. Never silently switch destinations on review failure."""
        if not self:
            raise ConfigError("No matching providers. Inspect the rejected offers.")
        return portable.plan(workflow, on=self[0], **options)


def _match(row: ProviderCapabilities, request: ResourceRequirements) -> Offer | Rejection:
    """Require explicit positive evidence for every requested property."""
    r = request
    obs = row.observed
    reference = r.needs_evidence and row.resource.kind == "cluster"
    # Older exports lack time limits. A live review always checks the precise allocation.
    limit = r.walltime_minutes
    if reference and obs and any(p.max_minutes is not None for p in obs.partitions):
        limit = 15
    capacity = assess_capacity(
        row,
        cpus=max(4, r.cpus) if r.needs_evidence else r.cpus,
        memory_gb=8 if reference else r.memory_gb,
        gpus=r.gpus,
        accelerator=r.accelerator,
        partition=r.partition,
        walltime_minutes=limit,
    )
    reasons = list(capacity.reasons)
    if r.operation and not row.supports(r.engine or "", r.operation):
        reasons.append("The requested scientific operation is not advertised.")
    if r.needs_evidence and r.operation not in (None, "energy"):
        reasons.append("The reference qualifies only an energy calculation.")

    if obs and obs.chemrefine_version != __version__:
        reasons.append("The worker ChemRefine version differs from this controller.")
    if r.engine and obs:
        if not any(e.name == r.engine for e in obs.engines):
            reasons.append(f"Engine {r.engine} was not detected.")
        elif r.engine_version and r.engine_version != obs.engine_version(r.engine):
            reasons.append(f"Engine version {r.engine_version} was not confirmed.")
    if r.needs_evidence:
        scope = r.scope or QualificationSuite.water().scope
        q = row.qualification
        if not q or q.scope != scope or (r.engine and q.engine != r.engine):
            reasons.append(f"Missing verified evidence for {scope} and the requested engine.")
        elif r.gpus or r.cpus > 4:
            reasons.append("The reference covers only four CPU cores and no GPUs.")
        elif row.resource.kind == "cluster" and (
            (r.memory_gb or 0) > 8 or r.walltime_minutes not in (None, 15)
        ):
            reasons.append("The reference Slurm allocation is 8 GB and 15 minutes.")
    if reasons:
        return Rejection(row.name, tuple(reasons))
    return Offer(row, r, capacity.partitions)


@dataclass(frozen=True)
class ResourceBroker:
    """Read-only matching over trusted single- or multi-controller snapshots."""

    registry: ProviderRegistry

    def find(self, requirements: ResourceRequirements) -> Offers:
        """Filter all rows without probing or granting execution authority."""
        return _filter(self.registry, requirements)


def _filter(registry: ProviderRegistry, requirements: ResourceRequirements) -> Offers:
    """Preserve provider order and keep explicit rejection reasons."""
    selected = []
    rejected = []
    for row in registry.providers:
        match = _match(row, requirements)
        if isinstance(match, Rejection):
            rejected.append(match)
        else:
            selected.append(match)
    return Offers(tuple(selected), tuple(rejected))


def find(
    requirements: ResourceRequirements,
    *,
    on: str | Sequence[str] | None = None,
    pool: str | None = None,
    runs: Mapping[str, str] | None = None,
) -> Offers:
    """Discover only approved profiles. Newest matching evidence wins unless pinned."""
    group = None
    if pool is not None:
        if on is not None:
            raise ConfigError("Select either a saved pool or explicit providers.")
        group = pool_store.load(pool)
        names = tuple(m.profile for m in group.members)
    else:
        names = ("here",) if on is None else ((on,) if isinstance(on, str) else tuple(on))
    ids = dict(runs or {})
    if requirements.needs_evidence:
        for job in portable.jobs():
            if job.profile in names and job.route != "provider" and job.water:
                ids.setdefault(job.profile, job.id)
    # Avoid connecting to a metered or cloud VM implicitly through a pool.
    excluded = []
    if group:
        for name in names:
            reason = _check_pool(
                group,
                name,
                max(4, requirements.cpus) if requirements.needs_evidence else requirements.cpus,
                requirements.gpus,
            )
            if compute.get_resource(name).kind in {"cloud", "elastic"}:
                reason = "Select a VM explicitly or use the separate cloud review."
            if reason:
                excluded.append(Rejection(name, (reason,)))
        names = tuple(n for n in names if not any(row.name == n for row in excluded))
        if set(ids) - {m.profile for m in group.members}:
            raise ConfigError("Receipt outside the selected pool.")
        ids = {n: ids[n] for n in names if n in ids}
        if not names:
            return Offers((), tuple(excluded))
    # Take the binding before the probes. A concurrent edit must invalidate
    # the offer even if the replacement profile has the same public limits.
    bindings = {
        r.name: _binding(r.name)
        for r in compute.resource_inventory().resources
        if r.name in names and r.kind != "elastic"
    }
    snapshot = providers.discover(on=names, live=True, runs=ids)
    result = _filter(snapshot, requirements)
    if any(_binding(o.name) != bindings.get(o.name) for o in result):
        raise ConfigError("Target changed during discovery. Search again.")
    expires = time.monotonic() + 900
    return Offers(
        tuple(
            replace(item, _binding=bindings[item.name], _pool=group, _expires=expires)
            for item in result
        ),
        (*result.rejected, *excluded),
    )
