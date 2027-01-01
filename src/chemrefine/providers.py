"""Provider discovery and verification over the same saved profiles as portable execution.

An inventory is an observation, never a reservation, permission to transfer inputs,
or a source of executable commands. Only named, live checks can contact a worker.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal, Self

from packaging.utils import canonicalize_name
from pydantic import Field, model_validator

from chemrefine import compute, provider_evidence, provider_probe, workflows
from chemrefine import remote_wire as wire
from chemrefine.calculation_request import Operation
from chemrefine.errors import ChemRefineError, ConfigError
from chemrefine.provider_evidence import Qualification
from chemrefine.provider_probe import Observation
from chemrefine.resources import ComputeResource, ResourceName

if TYPE_CHECKING:
    from chemrefine.provider_plugins import ComputeProvider


class CalculationCapability(wire.Record):
    """Scientific operations accepted by one engine, independent of qualification."""

    engine: ResourceName
    operations: tuple[Operation, ...] = Field(min_length=1)


class ProviderCapabilities(wire.Record):
    """A saved ceiling, an optional observation and one independently checked receipt."""

    resource: ComputeResource
    controller: ResourceName | None = None
    status: Literal["declared", "on_demand", "observed", "unreachable"]
    observed: Observation | None = None
    observed_at: int | None = None
    configured_hourly_usd: float | None = Field(None, gt=0, allow_inf_nan=False)
    qualification: Qualification | None = None
    provider_identity: ResourceName | None = None
    calculations: tuple[CalculationCapability, ...] = Field(
        default=(), exclude_if=lambda rows: not rows
    )
    issue: Literal["probe_failed", "engine_not_observed", "evidence_rejected"] | None = None

    @model_validator(mode="after")
    def check_observation(self) -> Self:
        """Refuse a snapshot mixing an engine result with another observation."""
        active = self.status == "observed"
        if active != (self.observed is not None) or active != (self.observed_at is not None):
            raise ValueError("Observation and timestamp must match the inspection status.")
        if self.calculations:
            engines = {item.name for item in self.observed.engines} if self.observed else set()
            for item in self.calculations:
                if item.engine not in engines or len(set(item.operations)) != len(item.operations):
                    raise ValueError("Expected unique operations on each observed engine.")
                engines.remove(item.engine)
        q = self.qualification
        if (self.provider_identity is not None) != (q is not None and q.route == "provider"):
            raise ValueError("External evidence needs the registered deployment identity.")
        if q is None:
            return self
        ref = workflows.slurm_reference()
        suite = QualificationSuite.water()
        if (
            q.scope != suite.scope
            or q.workflow_version != suite.version
            or q.payload_sha256 != suite.payload_sha256
            or q.engine != suite.engine
            or q.reference_hartree != ref["energy_hartree"]
            or q.tolerance_hartree != ref["tolerance_hartree"]
            or q.method != ref["title"].split(" · ")[-1]
            or (q.route == "cluster") != (q.scheduler_job_id is not None)
            or (q.route == "cluster" and q.worker_sha256 is None)
            or (q.environment_at_run == "worker_wheel") != (q.worker_sha256 is not None)
            or self.observed is None
            or self.issue is not None
            or (q.route != "provider" and q.route != self.resource.route)
            or q.engine_version != suite.engine_version(self.observed)
            or q.environment_sha256 != suite.fingerprint(self.resource, self.observed)
            or (q.worker_sha256 is not None and q.worker_sha256 != self.observed.worker_sha256)
            or q.absolute_difference_hartree != abs(q.energy_hartree - q.reference_hartree)
            or q.absolute_difference_hartree > q.tolerance_hartree
        ):
            raise ValueError("Inconsistent qualification evidence.")
        return self

    def supports(self, engine: str, operation: Operation) -> bool:
        """A declaration of compatibility, never a claim of scientific agreement."""
        return any(
            item.engine == engine and operation in item.operations for item in self.calculations
        )

    @property
    def name(self) -> str:
        """Keep the original profile name when grouping reports from different controllers."""
        return f"{self.controller}:{self.resource.name}" if self.controller else self.resource.name


class ProviderRegistry(wire.Record):
    """An immutable provider snapshot. Names are local to the reporting controller."""

    schema_version: Literal["chemrefine.providers/1"] = "chemrefine.providers/1"
    providers: tuple[ProviderCapabilities, ...]

    @model_validator(mode="after")
    def distinct_names(self) -> Self:
        """Keep profile lookup unambiguous in imported reports."""
        if len({row.name for row in self.providers}) != len(self.providers):
            raise ValueError("Duplicate provider name.")
        return self

    def __getitem__(self, name: str) -> ProviderCapabilities:
        """Find one row by display name."""
        for row in self.providers:
            if row.name == name:
                return row
        raise KeyError(name)

    @classmethod
    def combine(cls, **registries: ProviderRegistry) -> ProviderRegistry:
        """Group trusted controller snapshots for display. No profiles are registered."""
        rows: list[ProviderCapabilities] = []
        for controller, registry in registries.items():
            if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}", controller):
                raise ConfigError("Choose a simple controller name.")
            for row in registry.providers:
                if row.controller is not None:
                    raise ConfigError("Combine original controller snapshots only.")
                rows.append(row.model_copy(update={"controller": controller}))
        return cls(providers=tuple(rows))

    def qualified_for(self, scope: str) -> tuple[ProviderCapabilities, ...]:
        """Return rows with verified results for this exact workflow, without scheduling."""
        return tuple(
            row
            for row in self.providers
            if row.qualification is not None and row.qualification.scope == scope
        )

    def show(self) -> None:
        """Print profile limits separately from observed capacity and prior evidence."""
        print("Provider | Kind | CPU limit | GPU limit | Status | Engines | Verified workflow")
        for row in self.providers:
            resource = row.resource
            engines = (
                ", ".join(
                    e.name + (" " + e.version if e.version else "") for e in row.observed.engines
                )
                if row.observed
                else ""
            )
            scope = row.qualification.scope if row.qualification else row.issue
            gpu = resource.gpus if resource.gpus is not None else "?"
            print(
                f"{row.name} | {resource.kind} | {resource.cpus} | {gpu} | "
                f"{row.status} | {engines or '—'} | {scope or '—'}"
            )
            obs = row.observed
            if obs and obs.partitions:
                print("  Slurm partitions", ", ".join(sorted({p.name for p in obs.partitions})))
            elif obs:
                devices = ", ".join(device.model for device in (obs.gpus or ()))
                print(
                    f"  {obs.system} {obs.architecture} · {obs.usable_cpus or '?'} usable CPUs"
                    f" · {obs.memory_mb or '?'} MB RAM · GPU {devices or 'unknown'}"
                )


class QualificationSuite(wire.Record):
    """The sealed CPU reference. This suite verifies a completed run without rerunning it."""

    scope: str
    version: str
    engine: ResourceName
    payload_sha256: wire.Digest

    @classmethod
    def water(cls) -> QualificationSuite:
        """Use the versioned reference shipped with this installation."""
        ref = workflows.slurm_reference()
        return cls(
            scope=ref["id"],
            version=ref["version"],
            engine=ref["extra"],
            payload_sha256=ref["payload"],
        )

    def engine_version(self, observed: Observation) -> str | None:
        """The CPU suite requires the distribution of the same name as its engine."""
        for item in observed.engines:
            if item.name == self.engine and canonicalize_name(item.package or "") == self.engine:
                return observed.engine_version(item.name)
        return None

    def fingerprint(self, resource: ComputeResource, observed: Observation) -> str:
        """Identify the observed profile and engine without free space or queue state."""
        identity = {
            "resource": resource.model_dump(mode="json"),
            "runtime": observed.model_dump(
                mode="json",
                include={
                    "system",
                    "architecture",
                    "python_version",
                    "chemrefine_version",
                    "worker_sha256",
                },
            ),
            "engine": [
                e.model_dump(mode="json") for e in observed.engines if e.name == self.engine
            ],
        }
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def verify(
        self, resource: ComputeResource, observed: Observation, run_id: str
    ) -> Qualification:
        """Bind current engine evidence to the verified run without folding in transient load."""
        version = self.engine_version(observed)
        if not version or self != self.water():
            raise ConfigError("The required engine or reference version is unavailable.")
        return provider_evidence.qualify(
            resource,
            run_id,
            engine_version=version,
            environment_sha256=self.fingerprint(resource, observed),
            hostname_sha256=observed.hostname_sha256,
            worker_sha256=observed.worker_sha256,
        )


def _inspect(resource: ComputeResource, live: bool, run_id: str | None) -> ProviderCapabilities:
    """Keep one inaccessible provider or rejected receipt from hiding the rest."""
    if resource.kind == "elastic":
        return ProviderCapabilities(
            resource=resource,
            status="on_demand",
            configured_hourly_usd=compute.get_cloud(resource.name).hourly_usd,
            issue="evidence_rejected" if run_id else None,
        )
    if not live:
        return ProviderCapabilities(resource=resource, status="declared")
    try:
        observed = provider_probe.probe(resource)
    except (ChemRefineError, OSError):
        return ProviderCapabilities(resource=resource, status="unreachable", issue="probe_failed")
    from chemrefine.calculation_sdk import capabilities

    recipes = capabilities()
    operations = tuple(
        CalculationCapability.model_validate({"engine": e.name, "operations": recipes[e.name]})
        for e in observed.engines
        if e.name in recipes
    )
    row = ProviderCapabilities(
        resource=resource,
        status="observed",
        observed=observed,
        observed_at=int(time.time()),
        calculations=operations,
    )
    if run_id is None:
        return row
    suite = QualificationSuite.water()
    if not suite.engine_version(observed):
        return row.model_copy(update={"issue": "engine_not_observed"})
    try:
        evidence = suite.verify(resource, observed, run_id)
    except (ChemRefineError, ValueError, OSError):
        return row.model_copy(update={"issue": "evidence_rejected"})
    return ProviderCapabilities(
        resource=resource,
        status="observed",
        observed=observed,
        observed_at=row.observed_at,
        calculations=row.calculations,
        qualification=evidence,
    )


def discover(
    *,
    on: str | Sequence[str] | None = None,
    live: bool = False,
    runs: Mapping[str, str] | None = None,
) -> ProviderRegistry:
    """List local and saved worker profiles. Live inspection requires explicit names.

    Each runs entry maps a selected profile to a portable ID on this controller.
    There is no implicit fallback, deployment, submission or recovery.
    """
    if type(live) is not bool or (live and on is None) or (runs and not live):
        raise ConfigError("Name the profiles to inspect and use live=True to check a receipt.")
    available = {r.name: r for r in compute.resource_inventory().resources}
    names = tuple(available) if on is None else ((on,) if isinstance(on, str) else tuple(on))
    if not names or len(set(names)) != len(names) or not set(names) <= available.keys():
        raise ConfigError("Choose distinct saved compute profile names.")
    evidence = dict(runs or {})
    if not evidence.keys() <= set(names) or not all(
        isinstance(v, str) and re.fullmatch("[0-9a-f]{20}", v) for v in evidence.values()
    ):
        raise ConfigError("Supply a valid portable run ID for each named evidence source.")
    return ProviderRegistry(
        providers=tuple(_inspect(available[name], live, evidence.get(name)) for name in names)
    )


def qualify(run_id: str, *, on: str = "here") -> Qualification:
    """Inspect one named provider and verify one completed CPU reference receipt."""
    row = discover(on=on, live=True, runs={on: run_id})[on]
    if row.qualification is None:
        raise ConfigError(f"Qualification unavailable for {on} ({row.issue}).")
    return row.qualification


def register(name: str, provider: ComputeProvider) -> ComputeProvider:
    """Register a trusted Python adapter for this process only."""
    from chemrefine.provider_plugins import plugins

    return plugins.register(name, provider)


def available() -> tuple[str, ...]:
    """List installed provider entry points without loading their code."""
    from chemrefine.provider_plugins import plugins

    return plugins.available()


def load(name: str) -> ComputeProvider:
    """Load one explicitly named, trusted entry point into the current process."""
    from chemrefine.provider_plugins import plugins

    return plugins.load(name)
