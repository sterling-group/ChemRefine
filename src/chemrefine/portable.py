"""One reviewed, recoverable workflow on this host, an SSH worker or remote Slurm."""

from __future__ import annotations

import json
import math
import re
import secrets
import socket
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field, field_validator

from chemrefine import (
    __version__,
    cloud_plan,
    cluster,
    compute,
    io,
    paths,
    remote,
    remote_worker,
    resource_report,
    runtime,
    slurm_review,
    worker_registry,
    workflows,
)
from chemrefine import remote_wire as wire
from chemrefine._portable_result import Result, read_result
from chemrefine.calculation_request import Calculation
from chemrefine.config import load_config
from chemrefine.engines import preflight_backends
from chemrefine.errors import ConfigError
from chemrefine.resources import ComputeResource, ResourceName, ResourceRequest

if TYPE_CHECKING:
    from chemrefine.broker import Offer
    from chemrefine.provider_sdk import ProviderReview

Route = Literal["run", "remote", "cluster", "provider"]
_SIDES: dict[Route, wire.Side] = {
    "run": "worker",
    "remote": "client",
    "cluster": "cluster-client",
    "provider": "portable",
}
_ACTIVE = {"pending", "running", "queued", "cancelling"}


def water_reference() -> Path:
    """Materialize the bundled, versioned water reference in private storage."""
    return slurm_review.reference_study() / "input.yaml"


def validate_wait(timeout: float | None, poll_interval: float = 5) -> None:
    """Reject invalid durations before submission or the first remote status call."""
    try:
        if (
            type(poll_interval) not in (float, int)
            or not math.isfinite(poll_interval)
            or poll_interval <= 0
            or (
                timeout is not None
                and (type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout < 0)
            )
        ):
            raise ValueError
    except (ValueError, OverflowError):
        raise ValueError(
            "Use a finite positive polling interval and a finite nonnegative timeout."
        ) from None


class Job(wire.Record):
    """A durable link to a native execution receipt on this controller."""

    id: wire.ID
    profile: ResourceName
    route: Route
    digest: wire.Digest
    payload_sha256: wire.Digest
    created: int
    calculation: Calculation | None = Field(default=None, exclude_if=lambda value: value is None)

    @field_validator("calculation", mode="before")
    @classmethod
    def decode_calculation(cls, value: object) -> object:
        """Restore strict molecular tuples from an existing portable JSON intent."""
        if isinstance(value, dict):
            return Calculation.model_validate_json(json.dumps(value, allow_nan=False))
        return value

    @property
    def water(self) -> bool:
        """Only the sealed, normalized input manifest qualifies for comparison."""
        return self.payload_sha256 == str(workflows.slurm_reference()["payload"])

    def status(self) -> dict[str, Any]:
        """Read local evidence. No SSH, scheduler queries or submission."""
        try:
            row = self._status()
        except (ConfigError, OSError):
            side = _SIDES[self.route]
            marker = {"run": "ticket.json", "provider": "provider.json"}.get(self.route, "run.json")
            if not io.absent(wire.home(side) / self.id / marker):
                raise
            return {
                "run_id": self.id,
                "profile": self.profile,
                "route": self.route,
                "state": "unknown",
                "missing_receipt": True,
                "message": "No native receipt. Verify the original launch before retrying.",
            }

        if (
            row["digest"] != self.digest
            or row["profile"] != self.profile
            or row["run_id"] != self.id
            or row["workflows"] != 1
            or row["payload_sha256"] != self.payload_sha256
        ):
            raise ConfigError("Execution receipt does not match the approved plan.")
        return {**row, "route": self.route}

    def _status(self) -> dict[str, Any]:
        """Match the native receipt to the saved input and provider identity."""
        if self.route == "run":
            root = wire.directory("worker", self.id)
            receipt = remote_worker.poll(root)
            row = {
                "run_id": receipt.ticket.run_id,
                "state": receipt.state,
                "workflows": receipt.ticket.workflows,
                "payload_sha256": receipt.ticket.payload,
                "profile": self.profile,
                "digest": receipt.ticket.digest,
                "results": str(root / "work"),
                "result_sha256": receipt.checksum,
            }
        elif self.route == "provider":
            from chemrefine import provider_runs

            row = provider_runs.status(self)
        elif self.route == "remote":
            row = remote.status(self.id)
        else:
            row = cluster.status(self.id)
        return row

    def recover(self) -> dict[str, Any]:
        """Contact the original worker if needed and collect without resubmitting."""
        saved = self.status()
        if saved.get("missing_receipt") or self.route == "run":
            return saved
        if self.route == "provider":
            from chemrefine import provider_runs

            provider_runs.recover(self)
        elif self.route == "remote":
            remote.recover(self.id)
        else:
            cluster.recover(self.id)
        return self.status()

    def cancel(self, *, confirm: bool = False) -> dict[str, Any]:
        """Request explicit cancellation on a provider that implements this operation."""
        if self.route != "provider":
            raise ConfigError("Use the original execution route to manage a native run.")
        from chemrefine import provider_runs

        return provider_runs.cancel(self, confirm=confirm)

    def result(self, *, timeout: float | None = None, poll_interval: float = 5) -> Result:
        """Wait for, verify and read one result. A timeout leaves the run alone."""
        validate_wait(timeout, poll_interval)
        until = None if timeout is None else time.monotonic() + timeout
        while True:
            row = self.recover()
            if row["state"] not in _ACTIVE:
                break
            delay = poll_interval if until is None else min(poll_interval, until - time.monotonic())
            if delay <= 0:
                raise TimeoutError(f"Stopped waiting. Reconnect with job({self.id!r}).")
            time.sleep(delay)
        if row["state"] != "complete":
            raise ConfigError(
                f"Job {self.id} is {row['state']}. Check this receipt before retrying."
            )
        root = Path(row["results"])
        folder = root / "000000"
        if (
            wire.pack(root) != row["result_sha256"]
            or not io.file_there(folder / "success")
            or (folder / "status").read_bytes().strip() != b"0"
        ):
            raise ConfigError("Result checksum or worker success marker did not verify.")
        result = read_result(folder, water=self.water, electronic=self.calculation is not None)
        if self.calculation is None:
            return result
        from chemrefine.calculation_result import scientific_result

        return scientific_result(self, self.calculation, result, row["result_sha256"])


def job(run_id: str) -> Job:
    """Reconnect by portable ID on the submitting host, without starting any work."""
    if not isinstance(run_id, str) or not re.fullmatch("[0-9a-f]{20}", run_id):
        raise ConfigError("Expected a 20-character portable run ID.")
    saved = wire.load(wire.directory("portable", run_id) / "intent.json", Job)
    if saved.id != run_id:
        raise ConfigError("Portable job ID mismatch.")
    return saved


def jobs() -> tuple[Job, ...]:
    """List portable submissions, newest first, including any interrupted launch."""
    if io.absent(wire.home("portable")):
        return ()
    entries = io.tree_entries(wire.directory("portable"))
    found = [
        job(p.name) for p, folder in entries if folder and re.fullmatch("[0-9a-f]{20}", p.name)
    ]
    return tuple(sorted(found, key=lambda j: j.created, reverse=True))


def _local_runtime() -> None:
    """Check the isolated worker interpreter before the one-time submission."""
    runtime.require_execution()
    if socket.gethostname().lower().split(".")[0].startswith(("g2-l-", "ganymede2")):
        raise ConfigError("Use Remote Slurm on Ganymede login hosts.")
    probe = subprocess.run(  # noqa: S603 - fixed probe in the configured runtime
        [
            runtime.python(),
            "-I",
            "-B",
            "-c",
            "from chemrefine import __version__, remote_worker; print(__version__)",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
        timeout=30,
    )
    if probe.returncode or probe.stdout.strip() != __version__.encode():
        raise ConfigError("Install the matching ChemRefine version in the worker Python.")


@dataclass(frozen=True)
class Plan:
    """Review of the exact staged inputs. Each plan can be submitted once."""

    id: str
    profile: str
    source: Path
    route: Route
    files: tuple[str, ...]
    changes: tuple[str, ...]
    cpus_per_job: tuple[int, ...]
    digest: str
    payload_sha256: str
    destination: str
    _approval: str = field(repr=False)
    _review: slurm_review.Review | None = field(repr=False)
    _expires: float = field(repr=False)
    _offer: Offer | None = field(default=None, repr=False)
    provider_review: ProviderReview | None = field(default=None, repr=False)
    calculation: Calculation | None = field(default=None, repr=False)

    @property
    def allocation(self) -> cluster.Allocation | None:
        """Expose reviewed resources without the private submission credential."""
        return self._review.job if self._review else None

    @property
    def repeat(self) -> bool:
        """Whether Slurm review found a completed matching submission."""
        if self.provider_review is not None:
            return self.provider_review.quote.repeat
        return self._review is not None and self._review.repeat

    def show(self) -> None:
        """Print the destination, allocation and transfer manifest without a launch token."""
        print(f"{self.id} · {self.profile} ({self.route}) · {self.source}")
        if self.calculation:
            c = self.calculation
            print(
                c.operation,
                c.engine,
                c.method,
                c.basis,
                "charge",
                c.molecule.charge,
                "multiplicity",
                c.molecule.multiplicity,
            )
        print("Destination", self.destination)
        if self._offer:
            print("Resource requirements", self._offer.requirements.model_dump(exclude_none=True))
        print("Planned CPUs per job by step", self.cpus_per_job)
        if self.provider_review is not None:
            self.provider_review.show()
        print("Files", *self.files, sep="\n  ")
        print(*self.changes, sep="\n")
        if self._review:
            print(self._review.job.model_dump())
            if self.repeat:
                print("Previous matches", self._review.summary["previous"])

    def submit(
        self,
        *,
        acknowledge_previous: bool = False,
        max_cost_usd: float | None = None,
        accept_unknown_cost: bool = False,
    ) -> Job:
        """Approve exactly this plan. An existing ID can only be recovered."""
        if time.monotonic() >= self._expires:
            raise ConfigError("Review expired. Create a fresh plan.")
        if self.repeat and acknowledge_previous is not True:
            if self.provider_review:
                raise ConfigError("Review the provider's previous match before approving a repeat.")
            raise ConfigError("Previous Slurm match. Review it before approving a distinct run.")
        if self.provider_review is not None:
            return self.provider_review.submit(
                self, acknowledge_previous, max_cost_usd, accept_unknown_cost
            )
        if max_cost_usd is not None or accept_unknown_cost:
            raise ConfigError("Cost acknowledgement applies only to provider quotes.")
        resource = compute.get_resource(self.profile)
        if resource.route != self.route or (self.route == "run" and resource.kind != "local"):
            raise ConfigError("Compute route changed. Review a fresh plan.")
        if self._offer:
            current = self._offer.recheck()
            if self._review:
                self._offer.check_allocation(current, self._review.job.partition, self._review.job)
        record = Job(
            id=self.id,
            profile=self.profile,
            route=self.route,
            digest=self.digest,
            payload_sha256=self.payload_sha256,
            created=time.time_ns(),
            calculation=self.calculation,
        )
        if self.route == "run":
            _local_runtime()
        if (
            self._review is None
            and cloud_plan.transport_plan(resource, self.source)["digest"] != self.digest
        ):
            raise ConfigError("Inputs or resource limits changed. Review a fresh plan.")
        root = wire.directory("portable", self.id, create=True)
        wire.save(root / "intent.json", record)
        if self._review:
            self._review.submit(acknowledge_previous)
        elif self.route == "remote":
            remote.launch(self.profile, str(self.source), self._approval)
        else:
            _start_local(record, self.source, resource)
        return record


def _start_local(record: Job, source: Path, resource: ComputeResource) -> None:
    """Reuse the isolated SSH supervisor and receipt format without a network connection."""
    with (
        io.user_write(source),
        tempfile.TemporaryDirectory() as tmp,
        tempfile.TemporaryFile() as stream,
    ):
        tree = Path(tmp).resolve()
        cloud_plan.transport_stage(resource, source, tree, record.digest)
        if wire.pack(tree, stream) != record.payload_sha256:
            raise ConfigError("Local input changed after review.")
        ticket = wire.Ticket(
            run_id=record.id,
            digest=record.digest,
            payload=record.payload_sha256,
            workflows=1,
            nonce=secrets.token_hex(32),
        )
        stream.seek(0)
        remote_worker.start(ticket, stream)


def inspect_workflow(
    source: Path,
    resource: ComputeResource,
    digest: str,
    minimum: int,
    *,
    local: bool,
    offer: Offer | None = None,
) -> tuple[str, tuple[int, ...], int]:
    """Read actual engine layouts from a private, normalized copy of the reviewed bytes."""
    with io.user_write(source), tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp).resolve()
        cloud_plan.transport_stage(resource, source, tree, digest)
        config = load_config(tree / "000000" / "input.yaml")
        fit = resource_report.workflow_fit(config, resource, sbatch=False)
        if fit["issues"]:
            raise ConfigError(" ".join(fit["issues"]))
        cpus = tuple(row["ntasks"] * row["cpus_per_task"] for row in fit["steps"])
        if minimum and (len(cpus) != len(config.steps) or min(cpus, default=0) < minimum):
            raise ConfigError(f"Cannot guarantee at least {minimum} CPUs per job for every step.")
        payload = wire.pack(tree)
        if offer:
            offer.check_workflow(payload, fit, config)
        if local:
            preflight_backends(config.steps)
        memory_mb = 0
        for step in fit["steps"]:
            layout = ResourceRequest.model_validate(
                {k: step[k] for k in ResourceRequest.model_fields}
            )
            memory_mb = max(
                memory_mb, layout.concurrent_memory_mb(fit["max_cores"], fit["max_gpus"]) or 0
            )
        return payload, cpus, memory_mb


def plan(
    workflow: str | Path | Calculation,
    *,
    on: str | Offer = "here",
    min_cpus: int = 0,
    partition: str | None = None,
    allocation: cluster.Allocation | None = None,
    worker_sha256: str | None = None,
) -> Plan:
    """Review one self-contained input.yaml without launching it.

    For a profile name, local and SSH planning stay offline. A broker offer rechecks
    just its chosen destination live. Remote Slurm requires a worker, history
    and scheduler review. Supply a partition for the desktop water reference or a
    complete single-node allocation for a custom workflow. Standalone Python
    must pin a trusted worker wheel SHA-256 for the Slurm reference.
    """
    if isinstance(workflow, Calculation):
        if type(min_cpus) is not int or min_cpus < 0:
            raise ConfigError("Specify a nonnegative integer CPU minimum.")
        return workflow.plan(
            provider=on,
            cpus=min_cpus or 4,
            partition=partition,
            allocation=allocation,
            worker_sha256=worker_sha256,
        )
    source = io.expand_user_path(str(workflow)).absolute()
    if source.name != "input.yaml" or type(min_cpus) is not int or min_cpus < 0:
        raise ConfigError("Specify input.yaml and a nonnegative integer CPU minimum.")
    offer = None
    if not isinstance(on, str):
        from chemrefine.broker import Offer

        if not isinstance(on, Offer):
            raise ConfigError("Select a profile name or one live broker offer.")
        offer = on
        if offer.plugin is not None:
            from chemrefine.provider_sdk import review as provider_plan

            if allocation is not None or worker_sha256 is not None:
                raise ConfigError("Plugin offers cannot override the native worker or allocation.")
            return provider_plan(offer, source, partition, min_cpus)
        partition, allocation, worker_sha256 = offer.resolve(partition, allocation, worker_sha256)
        on = offer.name
        min_cpus = max(min_cpus, offer.requirements.cpus)
    source = source.parent
    resource = compute.get_resource(on)
    route = resource.route
    review = None
    water = source == paths.data_home() / "slurm-examples" / "water-v1"
    if route == "cluster":
        if allocation is None and water and partition:
            allocation = cluster.Allocation(
                name=on,
                partition=partition,
                python=worker_registry.current(compute.get_target(on)).python,
                cpus=4,
                gpus=0,
                memory_gb=8,
                minutes=15,
            )
        if (
            not allocation
            or allocation.name != on
            or (partition and partition != allocation.partition)
        ):
            raise ConfigError("Supply a matching Slurm allocation or reference partition.")
        choice = slurm_review.Selection(
            job=allocation, directory="" if water else str(source), scratch=True, water=water
        )
        review = slurm_review.prepare(choice, lambda _: None, worker_sha256=worker_sha256)
        summary = review.summary
        resource = ComputeResource(
            name=on,
            kind="local",
            cpus=allocation.cpus,
            gpus=allocation.gpus,
            memory_gb=allocation.memory_gb,
        )
    elif partition is not None or allocation is not None or worker_sha256 is not None:
        raise ConfigError("Only remote Slurm targets accept a partition or allocation.")
    elif route == "remote":
        summary = remote.preview(on, str(source))
    elif resource.kind == "local":
        route = "run"
        summary = cloud_plan.transport_plan(resource, source)
    else:
        raise ConfigError("Use a local, SSH or remote Slurm profile for portable runs.")
    if summary["sources"] != ["."]:
        raise ConfigError("Provide one input.yaml. Use Pools for a batch.")
    payload, cpus, _ = inspect_workflow(
        source, resource, summary["digest"], min_cpus, local=route == "run", offer=offer
    )
    if water and payload != workflows.slurm_reference()["payload"]:
        raise ConfigError("Staged inputs do not match the sealed water reference.")
    return Plan(
        id=summary.get("run_id") or secrets.token_hex(10),
        profile=on,
        source=source,
        route=route,
        files=tuple(summary["files"]),
        changes=tuple(summary["normalizations"]),
        cpus_per_job=cpus,
        digest=summary["digest"],
        payload_sha256=payload,
        destination=compute.get_target(on).host or socket.gethostname(),
        _approval=summary.get("approval", ""),
        _review=review,
        _expires=time.monotonic() + 900,
        _offer=offer,
    )
