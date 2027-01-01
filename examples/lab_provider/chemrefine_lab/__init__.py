"""Example external provider for one previously qualified, sealed lab workflow."""

from __future__ import annotations

import os
import re
import tempfile
import time
from pathlib import Path
from threading import RLock
from typing import Any

import chemrefine as cr
from chemrefine import cluster, io, paths, portable, portable_files, providers, runtime, workflows
from chemrefine import provider_sdk as sdk
from chemrefine import remote_wire as wire
from chemrefine.broker import ResourceBroker
from chemrefine.resources import ResourceName


class _Link(wire.Record):
    """Private idempotency record. This never contains inputs or launch authority."""

    identity: ResourceName
    run_id: wire.ID
    native_id: wire.ID


def _root() -> Path:
    """Keep the example's state private and independent of the working directory."""
    root = paths.state_home() / "lab-provider-v1"
    if not io.absent(root) and (
        root.resolve() != root or not portable_files.is_private(root, directory=True)
    ):
        raise sdk.ConfigError("Invalid lab provider state directory.")
    return root


class LabProvider:
    """Serve the reference through a native profile and its original qualification."""

    api_version = sdk.API_VERSION

    def __init__(self, profile: str, run_id: str, identity: str):
        self.profile = profile
        self.run_id = run_id
        self.identity = identity
        self._lock = RLock()
        self._quotes: dict[str, tuple[sdk.QuoteRequest, sdk.Quote, portable.Plan]] = {}

    def capabilities(self) -> sdk.ProviderCapabilities:
        """Verify the original evidence against the current machine."""
        row = providers.discover(on=[self.profile], live=True, runs={self.profile: self.run_id})[
            self.profile
        ]
        if (
            not row.qualification
            or row.qualification.run_id != self.run_id
            or row.resource.kind not in ("local", "cluster")
        ):
            raise sdk.ConfigError("The native profile needs a verified water run.")
        # This adapter publishes just the sealed energy even when the
        # underlying machine can run more than one molecular operation.
        capability = sdk.CalculationCapability(
            engine=row.qualification.engine, operations=("energy",)
        )
        return row.model_copy(update={"calculations": (capability,)})

    def quote(self, request: sdk.QuoteRequest) -> sdk.Quote:
        """Prepare one native plan, leaving all scheduler safeguards in effect."""
        with self._lock:
            cached = self._quotes.get(request.run_id)
            if cached:
                if cached[0] != request:
                    raise sdk.ConfigError("The request changed for an existing run ID.")
                if cached[1].expires_at > time.time():
                    return cached[1]
            if request.payload_sha256 != workflows.slurm_reference()["payload"] or sorted(
                request.files
            ) != sorted(workflows.water_inputs()):
                raise sdk.ConfigError("Only the exact bundled water inputs are supported.")
            row = self.capabilities()
            broker = ResourceBroker(providers.ProviderRegistry(providers=(row,)))
            offers = broker.find(request.requirements.model_copy(update={"qualified": True}))
            partition = request.partition or request.requirements.partition
            if not offers or (offers[0].partitions and partition not in offers[0].partitions):
                raise sdk.ConfigError("The reference cannot meet the requested resource limits.")
            pin = None
            if row.resource.kind == "cluster" and not runtime.bundled():
                _, _, workspace = cluster.result_identity(self.run_id)
                if not workspace or not workspace.worker_sha256:
                    raise sdk.ConfigError("Missing original cluster worker pin.")
                pin = workspace.worker_sha256
            plan = cr.plan(
                cr.water_reference(),
                on=self.profile,
                min_cpus=4,
                partition=partition,
                worker_sha256=pin,
            )
            if plan.payload_sha256 != request.payload_sha256 or plan.route != row.resource.route:
                raise sdk.ConfigError("Native reference inputs or target changed.")
            quote = sdk.Quote(
                run_id=request.run_id,
                payload_sha256=request.payload_sha256,
                quote_id=plan.id,
                expires_at=int(time.time()) + 600,
                cost_usd=None,
                repeat=plan.repeat,
            )
            self._quotes[request.run_id] = (request, quote, plan)
            return quote

    def submit(self, submission: sdk.Submission) -> sdk.Receipt:
        """Validate the approved bytes and commit an exclusive link before native dispatch."""
        key = submission.request.run_id
        with self._lock:
            cached = self._quotes.get(key)
            if (
                not cached
                or cached[:2] != (submission.request, submission.quote)
                or submission.quote.expires_at <= time.time()
            ):
                raise sdk.ConfigError("A current matching quote is required.")
            with tempfile.TemporaryDirectory() as tmp:
                sdk.unpack_inputs(submission, Path(tmp) / "inputs")
            plan = cached[2]
            link = _Link(identity=self.identity, run_id=key, native_id=plan.id)
            root = _root()
            portable_files.mkdir_private(root, parents=True, exist_ok=True)
            try:
                fd = portable_files.open_private(root / f"{key}.json", exclusive=True)
            except FileExistsError:
                raise sdk.ConfigError("Already submitted. Check the original run ID.") from None
            with os.fdopen(fd, "wb") as stream:
                stream.write(wire.line(link))
                stream.flush()
                os.fsync(stream.fileno())
            portable_files.sync_directory(root)
            del self._quotes[key]
        # Execute only our sealed native plan. Customer-provided files never run.
        job = plan.submit(acknowledge_previous=submission.acknowledge_previous)
        return self._receipt(key, job, job.status())

    def _original(self, run_id: str) -> portable.Job:
        """Resolve an existing native job without submitting anything."""
        if not re.fullmatch("[0-9a-f]{20}", run_id):
            raise sdk.ConfigError("Invalid provider run ID.")
        link = wire.load(_root() / f"{run_id}.json", _Link)
        if link.run_id != run_id or link.identity != self.identity:
            raise sdk.ConfigError("Provider binding changed.")
        job = cr.job(link.native_id)
        if not job.water or job.profile != self.profile or job.route not in ("run", "cluster"):
            raise sdk.ConfigError("Mismatched native worker.")
        return job

    @staticmethod
    def _receipt(run_id: str, job: portable.Job, state: dict[str, Any]) -> sdk.Receipt:
        """Use the stable native ID even before the scheduler number is known."""
        status = {"pending": "queued", "cancelling": "running", "transfer_failed": "unknown"}.get(
            state["state"], state["state"]
        )
        return sdk.Receipt(
            run_id=run_id,
            payload_sha256=job.payload_sha256,
            provider_job_id=job.id,
            state=status,
            result_sha256=state.get("result_sha256") if status == "complete" else None,
        )

    def status(self, run_id: str) -> sdk.Receipt:
        """Ask only the original job for status and collection."""
        job = self._original(run_id)
        return self._receipt(run_id, job, job.recover())

    def results(self, run_id: str) -> bytes:
        """Package the verified native result tree after collection."""
        job = self._original(run_id)
        if job.status()["state"] != "complete":
            raise sdk.ConfigError("Results are not ready.")
        result = job.result(timeout=0)
        if not result.agrees or not result.converged:
            raise sdk.ConfigError("Reference verification failed.")
        return sdk.pack_results(result.folder.parent)


def _factory(route: str) -> LabProvider:
    """Keep generated children from displacing the evidence used to identify the service."""
    root = _root()
    children = set()
    if not io.absent(root):
        children = {
            wire.load(p, _Link).native_id
            for p, is_dir in io.tree_entries(root)
            if not is_dir and p.suffix == ".json"
        }
    for job in cr.jobs():
        if (
            job.route == route
            and job.water
            and job.id not in children
            and (route == "cluster" or job.profile == "here")
        ):
            return LabProvider(job.profile, job.id, f"lab-{job.profile[:38]}-{job.id}")
    raise sdk.ConfigError(
        "Run and collect the native water reference before loading this provider."
    )


def demo_local() -> LabProvider:
    """Bind the latest native reference on this machine."""
    return _factory("run")


def demo_slurm() -> LabProvider:
    """Bind the latest native remote scheduler reference."""
    return _factory("cluster")
