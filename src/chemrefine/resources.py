"""Immutable compute descriptions and job requirements, independent of provider SDKs.

These values describe declared limits. They do not open accounts, allocate hardware,
write state or authorize a job. The scheduler still owns live admission.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from chemrefine.broker import Offers
    from chemrefine.calculation_request import Operation
    from chemrefine.provider_evidence import Qualification
    from chemrefine.providers import ProviderRegistry

ResourceName = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")]
HostAlias = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,252}$")]
WorkerKind = Literal["local", "slurm", "ssh", "cloud", "elastic", "cluster"]


class _Value(BaseModel):
    """Closed records never accept a credential, command, or undeclared capability."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", hide_input_in_errors=True)


class ResourceRequest(_Value):
    """One job's parallel layout, GPU demand and optional declared per-job memory in MB."""

    ntasks: int = Field(1, ge=1)
    cpus_per_task: int = Field(1, ge=1)
    gpus: int = Field(0, ge=0)
    memory_mb: int | None = Field(None, ge=1)
    accelerator: ResourceName | None = None

    @model_validator(mode="after")
    def _validate_model(self) -> Self:
        """A GPU model is a requirement only for jobs that request a GPU."""
        if self.accelerator and not self.gpus:
            raise ValueError("An accelerator model needs a positive GPU count.")
        return self

    @property
    def cpus(self) -> int:
        """Total CPU charge, including every thread of every task."""
        return self.ntasks * self.cpus_per_task

    def concurrent_memory_mb(self, max_cores: int, max_gpus: int | None) -> int | None:
        """Declared memory when all slots for this job are busy, using scheduler units."""
        if self.memory_mb is None:
            return None
        slots = max_cores // self.cpus
        if self.gpus and max_gpus is not None:
            slots = min(slots, max_gpus // self.gpus)
        return self.memory_mb * slots


class ResourceFit(_Value):
    """Capacity comparison for one request, with all independent reasons retained."""

    issues: tuple[str, ...] = ()
    unknowns: tuple[str, ...] = ()

    @property
    def status(self) -> Literal["fits", "unknown", "blocked"]:
        """A known conflict takes precedence over any missing information."""
        if self.issues:
            return "blocked"
        return "unknown" if self.unknowns else "fits"


class ComputeResource(_Value):
    """A worker or scheduler with concurrent limits, separate from the private profile.

    For elastic capacity the numbers describe one requested worker. A saved local
    or Slurm profile supplies limits for one run. An optional host is a private SSH
    alias and is excluded from serialization and display. These descriptions cannot
    substitute for the provider's authenticated, reviewed deployment request.
    """

    name: ResourceName
    cpus: int = Field(ge=1)
    gpus: int | None = Field(None, ge=0)
    memory_gb: int | None = Field(None, ge=1)
    host: HostAlias | None = Field(None, repr=False, exclude=True)
    kind: WorkerKind = Field(default_factory=lambda data: "ssh" if data.get("host") else "local")
    accelerator: ResourceName | None = None
    provider: ResourceName | None = None
    region: ResourceName | None = None
    max_workers: int = Field(1, ge=1)
    max_minutes: int | None = Field(None, ge=1)
    prepared_image: bool = False

    @model_validator(mode="after")
    def _check_shape(self) -> Self:
        """Keep existing hosts and provisioned capacity mutually exclusive."""
        if self.host and self.kind not in ("ssh", "cloud", "cluster"):
            raise ValueError("A host alias requires an SSH workstation or existing VM.")
        if self.accelerator and not self.gpus:
            raise ValueError("A GPU model needs a positive GPU count.")
        if self.kind == "elastic":
            if self.provider is None or self.region is None:
                raise ValueError("Elastic workers require a provider and region.")
        elif (
            self.provider
            or self.region
            or self.max_workers != 1
            or self.max_minutes is not None
            or self.prepared_image
        ):
            raise ValueError("Provider, region and fleet settings require an elastic resource.")
        return self

    @property
    def route(self) -> Literal["run", "remote", "cloud", "cluster"]:
        """How to use this resource. Only the run route permits direct dispatch."""
        if self.kind == "elastic":
            return "cloud"
        if self.kind == "cluster":
            return "cluster"
        return "remote" if self.kind in ("ssh", "cloud") else "run"

    def limits(self, max_cores: int, max_gpus: int | None) -> tuple[int, int | None]:
        """Intersect validated run limits with this resource. Preserve automatic GPU mode."""
        gpus = max_gpus
        if self.gpus is not None:
            gpus = self.gpus if gpus is None else min(gpus, self.gpus)
        return min(max_cores, self.cpus), gpus

    def assess(self, request: ResourceRequest) -> ResourceFit:
        """Compare one job with declared capacity only. Ignore unrequested dimensions."""
        issues: list[str] = []
        unknowns: list[str] = []
        if request.cpus > self.cpus:
            issues.append(f"Needs {request.cpus} CPUs, limit {self.cpus}.")
        if request.gpus:
            if self.gpus is None:
                unknowns.append("GPU count is unspecified.")
            elif request.gpus > self.gpus:
                issues.append(f"GPU demand {request.gpus} exceeds the limit of {self.gpus}.")
        if request.accelerator:
            if self.accelerator is None:
                unknowns.append("GPU model is unspecified.")
            elif request.accelerator != self.accelerator:
                issues.append(f"Needs {request.accelerator}, configured {self.accelerator}.")
        if request.memory_mb is not None:
            if self.memory_gb is None:
                unknowns.append("Worker memory is unspecified.")
            elif request.memory_mb > self.memory_gb * 1000:
                issues.append(f"Needs {request.memory_mb} MB, limit {self.memory_gb * 1000} MB.")
        return ResourceFit(issues=tuple(issues), unknowns=tuple(unknowns))


def discover(
    *,
    on: str | Sequence[str] | None = None,
    live: bool = False,
    runs: Mapping[str, str] | None = None,
) -> ProviderRegistry:
    """List saved workers offline or inspect named machines and past results explicitly."""
    from chemrefine import providers

    return providers.discover(on=on, live=live, runs=runs)


def qualify(run_id: str, *, on: str = "here") -> Qualification:
    """Verify the sealed reference on a named provider without launching new work."""
    from chemrefine import providers

    return providers.qualify(run_id, on=on)


def find(
    *,
    on: str | Sequence[str] | None = None,
    pool: str | None = None,
    provider: str | Sequence[str] | None = None,
    runs: Mapping[str, str] | None = None,
    engine: str | None = None,
    engine_version: str | None = None,
    operation: Operation | None = None,
    cpus: int = 1,
    memory_gb: int | None = None,
    gpus: int = 0,
    accelerator: str | None = None,
    partition: str | None = None,
    walltime_minutes: int | None = None,
    qualified: bool = False,
    scope: str | None = None,
) -> Offers:
    """Find live offers on this computer or an explicit ordered list or saved pool.

    Only selected profiles are probed. Searches do not transfer study files,
    allocate workers or start jobs. Use a ResourceBroker for offline comparisons.
    """
    from chemrefine import broker

    request = broker.ResourceRequirements(
        engine=engine,
        engine_version=engine_version,
        operation=operation,
        cpus=cpus,
        memory_gb=memory_gb,
        gpus=gpus,
        accelerator=accelerator,
        partition=partition,
        walltime_minutes=walltime_minutes,
        qualified=qualified,
        scope=scope,
    )
    if provider is not None:
        from chemrefine import provider_sdk
        from chemrefine.errors import ConfigError

        if on is not None or pool is not None:
            raise ConfigError("Choose registered providers separately from profiles or pools.")
        return provider_sdk.find(provider, request, runs=runs)
    return broker.find(request, on=on, pool=pool, runs=runs)
