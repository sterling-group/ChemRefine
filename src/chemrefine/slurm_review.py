"""Preflight a desktop Slurm submission against the installed worker and previous jobs."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from packaging.utils import parse_wheel_filename
from pydantic import Field, ValidationError, model_validator

from chemrefine import (
    __version__,
    cluster,
    compute,
    io,
    paths,
    portable_files,
    remote,
    runtime,
    worker_registry,
    worker_setup,
    worker_wheels,
    workflows,
)
from chemrefine import remote_wire as wire
from chemrefine.errors import ConfigError


class Selection(wire.Record):
    """Select one immutable built-in study or a user-selected workflow or batch."""

    job: cluster.Allocation
    directory: str = Field(max_length=4096)
    water: bool
    scratch: bool

    @model_validator(mode="after")
    def check_selection(self) -> Selection:
        """Use a fixed allocation for reproducibility of the CPU acceptance test."""
        if self.water:
            job = self.job
            if (
                self.directory
                or (job.cpus, job.gpus, job.memory_gb, job.minutes)
                != (
                    4,
                    0,
                    8,
                    15,
                )
                or (
                    job.python != cluster.DEFAULT_PYTHON
                    and job.python != worker_registry.current(compute.get_target(job.name)).python
                )
            ):
                raise ValueError("Choose the reference allocation.")
        elif not self.directory.strip() or not self.directory.isprintable():
            raise ValueError("Choose a workflow directory.")
        return self


class History(wire.Record):
    """The host can supply counts and a short scheduler identifier, never commands."""

    cursor: wire.Digest
    previous: cluster.JobID | None
    count: int = Field(ge=0)
    available_mb: int = Field(ge=0)


@dataclass(frozen=True)
class Review:
    """Only the desktop holds the submission credential and the matched host snapshot."""

    job: cluster.Allocation
    source: Path
    workspace: cluster.Workspace
    approval: str
    repeat: bool
    summary: dict[str, Any]

    def submit(self, acknowledge: bool) -> dict[str, Any]:
        """A completed match requires separate acknowledgement and a new run ID."""
        if self.repeat and not acknowledge:
            raise ConfigError("Review the completed match before starting a distinct run.")
        verify_alias(self.summary["host"])
        return cluster.launch(self.job, str(self.source), self.approval, workspace=self.workspace)


def reference_study() -> Path:
    """Create the private template once. Validate its exact payload on every review."""
    folder = paths.data_home() / "slurm-examples" / "water-v1"
    with io.user_write(folder):
        if io.absent(folder):
            portable_files.mkdir_private(folder, parents=True)
            for name, body in workflows.water_inputs().items():
                io.write_user_file(folder / name, body)
        if folder.resolve() != folder or not portable_files.is_private(folder, directory=True):
            raise ConfigError("Use a private, unlinked water study folder.")
    return folder


def _pins(extra: str) -> dict[str, list[tuple[str, str]]]:
    """Build the installed-version check from the same approved offline manifest."""
    expected = {}
    for abi in worker_wheels.SUPPORTED:
        packages = []
        for archive in worker_wheels.catalog(abi, extra):
            name, version, _, _ = parse_wheel_filename(archive.filename)
            packages.append((str(name), str(version)))
        expected[abi] = packages
    return expected


def verify_alias(host: str) -> None:
    """Validate the reserved G2 shortcut without logging raw SSH configuration."""
    if host.lower() not in ("g2", "ganymede2"):
        return
    executable = remote.ssh_command(host, "true")[0]
    result = subprocess.run(  # noqa: S603 - fixed OpenSSH check for a saved alias
        [executable, "-G", "-T", "--", host],
        stdin=subprocess.DEVNULL,
        env=remote.ssh_environment(),
        capture_output=True,
        check=False,
        timeout=15,
    )
    targets = [
        line.removeprefix(b"hostname ").strip().lower().rstrip(b".")
        for line in result.stdout.splitlines()
        if line.startswith(b"hostname ")
    ]
    if (
        result.returncode
        or len(targets) != 1
        or targets[0] not in (b"ganymede2.circ.utdallas.edu", b"ganymede2.utdallas.edu")
    ):
        raise ConfigError(
            "The SSH alias did not resolve to Ganymede 2. Check the spelling and case of "
            "the saved alias. Use the exact SSH alias or a trusted full login hostname."
        )


def _check_local(name: str, payload: str) -> list[str]:
    """Look beyond the twenty recent jobs and fail closed on unresolved matches."""
    previous = []
    for row in cluster.recent(limit=None):
        if row["profile"] != name or row["payload_sha256"] != payload:
            continue
        if row["state"] not in ("complete", "failed", "cancelled"):
            raise ConfigError("Matching job found. Check and collect the existing run first.")
        if row["job_id"]:
            previous.append(row["job_id"])
    return previous


def prepare(
    choice: Selection, stage: Callable[[str], None], *, worker_sha256: str | None = None
) -> Review:
    """Check inputs, worker, scheduler, storage and prior jobs without submitting."""
    # Standalone Python has no desktop manifest. Pin an independently verified
    # worker wheel while retaining all package, history and allocation checks.
    if worker_sha256 is not None and (
        not choice.water or runtime.bundled() or not re.fullmatch("[0-9a-f]{64}", worker_sha256)
    ):
        raise ConfigError("A worker checksum is only valid for standalone water review.")
    job = choice.job
    ref = workflows.slurm_reference()
    stage("Checking the input files and allocation")
    folder = reference_study() if choice.water else io.expand_user_path(choice.directory)
    plan, key, target = cluster.preview(job, folder)
    host = str(target.host)
    g2 = remote.scheduler_host(host)
    if g2 and not choice.scratch:
        raise ConfigError("Use ~/scratch on Ganymede 2.")
    if choice.water and key != ref["payload"]:
        raise ConfigError("The reference inputs changed. Check the local water example.")
    verify_alias(host)
    prior = _check_local(job.name, key)
    stage("Checking the Slurm partition and worker")
    info = cluster.check(cluster.Connection(name=job.name, python=job.python))
    if not info["ready"]:
        raise ConfigError(info["message"])
    if job.partition not in info["partitions"]:
        raise ConfigError("Choose a partition reported by this scheduler.")
    stage("Verifying software, storage and previous submissions")
    checks: dict[str, Any] = {
        "action": "review",
        "python": job.python,
        "version": __version__,
        "water": choice.water,
        "scratch": choice.scratch,
        "key": key,
        "g2": g2,
    }
    revision = None
    if choice.water:
        if worker_sha256 is None:
            revision, seed = worker_setup.desktop_identity()
        else:
            seed = worker_sha256
        checks.update(extra=ref["extra"], wheel=seed, pins=_pins(ref["extra"]))
    data = cluster.inspect(host, checks)
    try:
        history = History.model_validate(data)
    except ValidationError:
        raise ConfigError("Unrecognized Slurm history. Review was stopped.") from None
    if history.available_mb < 1:
        raise ConfigError("The remote workspace reports no free storage.")
    if history.previous and history.previous not in prior:
        prior.append(history.previous)
    repeat = bool(prior or history.count)
    context = cluster.Workspace(
        scratch=choice.scratch,
        water=choice.water,
        payload=key,
        cursor=history.cursor,
        worker_sha256=checks.get("wheel"),
        desktop_revision=revision,
        desktop_build=worker_setup.desktop_build() if worker_sha256 is None else "",
    )
    token = plan.pop("approval")
    summary = {
        **plan,
        "water": choice.water,
        "scratch": choice.scratch,
        "previous": prior[:10],
        "repeat": repeat,
        "host": host,
        "payload": key,
        "free_mb": history.available_mb,
        "checked_ms": info["worker_check_ms"],
        "worker_version": info["version"],
        "partitions": info["partitions"],
        "reference": ref if choice.water else None,
        "packages": min(map(len, checks["pins"].values())) if choice.water else 0,
    }
    return Review(job, folder, context, token, repeat, summary)
