"""Offline scientific evidence for one sealed reference evaluation on one resource."""

from __future__ import annotations

import hashlib
import os
import socket
from pathlib import Path
from typing import Any, Literal

from packaging.utils import parse_wheel_filename
from pydantic import ConfigDict, Field, FiniteFloat

from chemrefine import (
    cluster,
    compute,
    io,
    portable,
    remote,
    slurm_results,
    worker_registry,
    worker_wheels,
    workflows,
)
from chemrefine import remote_wire as wire
from chemrefine._portable_result import read_result
from chemrefine.errors import ConfigError, WriteRefusedError
from chemrefine.resources import ComputeResource, ResourceName


class Qualification(wire.Record):
    """Evidence for one run. Version and environment describe the verification context.

    An older receipt can identify a pinned worker wheel, but does not record
    the full environment fingerprint. Neither case certifies future runs.
    """

    status: Literal["verified_run"] = "verified_run"
    scope: ResourceName
    workflow_version: worker_registry.Package
    engine: ResourceName
    engine_version: worker_registry.Package
    method: str
    environment_sha256: wire.Digest
    environment_at_run: Literal["unrecorded", "worker_wheel"]
    run_id: wire.ID
    created_ns: int = Field(gt=0)
    route: portable.Route
    worker_sha256: wire.Digest | None
    payload_sha256: wire.Digest
    result_sha256: wire.Digest
    energy_hartree: FiniteFloat
    reference_hartree: FiniteFloat
    tolerance_hartree: FiniteFloat
    absolute_difference_hartree: FiniteFloat
    converged: Literal[True] = True
    scheduler_job_id: cluster.JobID | None


class _SSHBinding(wire.Record):
    """Project only binding fields after portable status validates the full SSH receipt."""

    model_config = ConfigDict(extra="ignore")
    ticket: wire.Ticket
    binding: wire.Digest


def _check_ssh(root: Path, job: portable.Job, wheel: str | None) -> str | None:
    """Check the exact SSH profile without connecting to the host."""
    target = compute.get_target(job.profile)
    saved = wire.load(root / "run.json", _SSHBinding)
    runtime = worker_registry.bound(root, saved.ticket)
    if (
        saved.binding != hashlib.sha256(target.model_dump_json().encode()).hexdigest()
        or runtime is None
        or runtime != worker_registry.current(target)
        or (runtime.wheel is not None and runtime.wheel != wheel)
    ):
        raise ConfigError("The saved SSH target or worker differs from this run.")
    return runtime.wheel


def _check_cluster(
    root: Path, job: portable.Job, row: dict[str, Any], wheel: str | None, engine: str, version: str
) -> None:
    """Require the pinned worker and cached final allocation, without a scheduler query."""
    name, binding, workspace = cluster.result_identity(job.id)
    host = cluster.bound_host(job.profile, binding)
    if (
        not wheel
        or not workspace
        or not workspace.water
        or workspace.payload != job.payload_sha256
        or workspace.worker_sha256 != wheel
    ):
        raise ConfigError("The reference needs a matching pinned Slurm worker.")
    pins = {
        str(package)
        for abi in worker_wheels.SUPPORTED
        for archive in worker_wheels.catalog(abi, engine)
        for distribution, package, _, _ in [parse_wheel_filename(archive.filename)]
        if distribution == engine
    }
    if pins != {version}:
        raise ConfigError("Engine version differs from the reference worker catalog.")
    accounting = wire.load(root / "accounting.json", slurm_results.Accounting)
    if (
        accounting.job_name != name
        or accounting.job_id != row["job_id"]
        or accounting.partition != row["partition"]
        or accounting.cpus != "4"
        or (row["cpus"], row["gpus"], row["memory_gb"], row["minutes"]) != (4, 0, 8, 15)
        or accounting.state != "COMPLETED"
        or accounting.exit != "0:0"
        or (remote.scheduler_host(host) and accounting.cluster != "g2")
    ):
        raise ConfigError("Slurm accounting does not confirm this reference allocation.")


def _check_runlog(
    folder: Path, route: portable.Route, engine: str, hostname_sha256: str | None
) -> None:
    """Read the same bounded runlog already checked for explicit SCF convergence."""
    path = folder / "outputs/step1/0/step1_0.runlog"
    with io.readonly_fd(path) as fd, os.fdopen(fd, "rb", closefd=False) as stream:
        lines = stream.read(1024**2).decode("utf-8").splitlines()
    fields = [line.strip().partition("=") for line in lines]
    (host,) = [value for key, _, value in fields if key == "host"]
    expected = {"engine": engine, "operation": "sp", "step": "1", "cores": "4", "exit_code": "0"}
    if (
        not host
        or (route == "run" and host.lower() != socket.gethostname().lower())
        or (
            route == "remote"
            and hashlib.sha256(host.lower().encode()).hexdigest() != hostname_sha256
        )
        or any([v for k, _, v in fields if k == key] != [value] for key, value in expected.items())
    ):
        raise ConfigError("Execution host or runlog differs from the reference job.")


def qualify(
    resource: ComputeResource,
    run_id: str,
    *,
    engine_version: str,
    environment_sha256: str,
    worker_sha256: str | None = None,
    hostname_sha256: str | None = None,
) -> Qualification:
    """Verify retained records only. Never recover, transfer or submit a calculation."""
    try:
        job = portable.job(run_id)
        if (
            not job.water
            or job.profile != resource.name
            or job.route != resource.route
            or resource != compute.get_resource(job.profile)
        ):
            raise ConfigError("Select a sealed water run on the current resource.")
        row = job.status()
        if row["state"] != "complete":
            raise ConfigError("A complete, previously collected run is required.")
        ref = workflows.slurm_reference()
        root = Path(row["results"])
        folder = root / "000000"
        if job.route == "run":
            ticket = wire.load(root.parent / "ticket.json", wire.Ticket)
            finished = wire.load(root.parent / "finished.json", wire.Receipt)
            worker_sha256 = None  # Local tickets do not bind a worker wheel.
            if resource.kind != "local" or finished.ticket != ticket:
                raise ConfigError("Local reference receipt does not match the original ticket.")
        else:
            if wire.pack(root.parent / "inputs") != job.payload_sha256:
                raise ConfigError("Saved reference inputs have changed.")
            if job.route == "remote":
                worker_sha256 = _check_ssh(root.parent, job, worker_sha256)
            else:
                _check_cluster(root.parent, job, row, worker_sha256, ref["extra"], engine_version)
        if (
            wire.pack(root) != row["result_sha256"]
            or not io.file_there(folder / "success")
            or (folder / "status").read_bytes().strip() != b"0"
        ):
            raise ConfigError("Reference result checksum or worker status failed verification.")
        result = read_result(folder, water=True)
        energy = result.energy_hartree
        if not result.agrees or not result.converged or energy is None:
            raise ConfigError("Reference energy agreement and explicit SCF convergence required.")
        _check_runlog(folder, job.route, ref["extra"], hostname_sha256)
        return Qualification(
            scope=ref["id"],
            workflow_version=ref["version"],
            engine=ref["extra"],
            engine_version=engine_version,
            method=ref["title"].split(" · ")[-1],
            environment_sha256=environment_sha256,
            environment_at_run="worker_wheel" if worker_sha256 else "unrecorded",
            run_id=job.id,
            created_ns=job.created,
            route=job.route,
            worker_sha256=worker_sha256,
            payload_sha256=job.payload_sha256,
            result_sha256=row["result_sha256"],
            energy_hartree=energy,
            reference_hartree=ref["energy_hartree"],
            tolerance_hartree=ref["tolerance_hartree"],
            absolute_difference_hartree=abs(energy - ref["energy_hartree"]),
            scheduler_job_id=row.get("job_id"),
        )
    except (OSError, WriteRefusedError, ValueError):
        raise ConfigError("Missing or invalid provider reference evidence.") from None
