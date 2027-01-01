"""Opt-in resource measurements from the local host or an existing saved target."""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from flask import Blueprint, current_app, request
from pydantic import Field, ValidationError, model_validator

from chemrefine import compute, io, provider_probe, remote
from chemrefine import remote_wire as wire
from chemrefine.errors import ConfigError, WriteRefusedError
from chemrefine.resources import ResourceName

routes = Blueprint("telemetry", __name__, url_prefix="/api/monitor")
_SAMPLE = Path(__file__).parents[1] / "data" / "desktop_usage.py.txt"
_MiB = Annotated[int, Field(ge=0, le=2**44)]
_Text = Annotated[str, Field(max_length=100, pattern=r"^[^\x00-\x1f\x7f]*$")]
_MAX = 192 * 1024


class _Memory(wire.Record):
    """A missing or impossible measurement must never be shown as free capacity."""

    total: _MiB | None
    used: _MiB | None

    @model_validator(mode="after")
    def _valid(self) -> Self:
        """Allow a driver to omit a metric but reject impossible totals."""
        if self.total == 0 or (
            self.used is not None and (self.total is None or self.used > self.total)
        ):
            raise ValueError("Inconsistent memory counters.")
        return self


class _Card(_Memory):
    """One device, without serial numbers or process details."""

    name: _Text
    util: int | None = Field(ge=0, le=100)


class _Machine(_Memory):
    """System-wide observations, not per-run usage."""

    system: ResourceName
    cpu: float | None = Field(ge=0, le=100)
    cores: int | None = Field(gt=0, le=2**20)
    gpus: list[_Card] = Field(max_length=64)


class _Job(wire.Record):
    """Saved scheduler IDs are informative and never authorize controls."""

    id: _Text
    partition: _Text
    state: _Text
    cpus: _Text
    memory: _Text
    gres: _Text
    elapsed: _Text
    limit: _Text
    nodes: _Text
    reason: _Text


class _Queue(wire.Record):
    """Jobs reported for this login only."""

    system: Literal["Slurm"]
    jobs: list[_Job] = Field(max_length=100)
    truncated: bool


class _Watch(wire.Record):
    """Bind the request to a saved compute target, never a command or SSH address."""

    name: ResourceName
    connect: bool = False


def sample(name: str, *, connect: bool = False) -> dict[str, Any]:
    """Inspect the same saved worker used by discovery, with a fixed program and timeout."""
    target = compute.get_resource(name)
    if target.kind not in {"local", "slurm", "ssh", "cluster"}:
        raise ConfigError("Choose this computer, a workstation or a saved Slurm profile.")
    if target.route != "run" and not connect:
        raise ConfigError("Choose Connect to inspect a remote profile.")
    scheduler = target.kind in {"slurm", "cluster"}
    program = f"SCHEDULER={scheduler!r}\n" + io.read_utf8(_SAMPLE, what="desktop usage probe")
    try:
        args, _ = provider_probe.probe_command(target)
        with io.user_write(Path(tempfile.gettempdir())), tempfile.TemporaryFile() as stream:
            process = subprocess.run(  # noqa: S603 - fixed read-only program via a saved target
                args,
                input=program.encode(),
                stdout=stream,
                stderr=subprocess.DEVNULL,
                timeout=25 if target.route != "run" else 14,
                check=False,
                env=remote.ssh_environment() if target.route != "run" else None,
            )
            if process.returncode or not 0 < stream.tell() <= _MAX:
                raise ValueError
            stream.seek(0)
            raw = compute.decode_object(stream.read(_MAX))
        model = _Queue if scheduler else _Machine
        reading = model.model_validate_json(json.dumps(raw, allow_nan=False))
    except (OSError, ValueError, subprocess.TimeoutExpired, WriteRefusedError):
        raise ConfigError(
            "No current sample. Check the profile, connection and available tools."
        ) from None
    return dict(name=name, at=time.time(), kind=target.kind, **reading.model_dump())


@routes.post("/resources")
def resources() -> dict[str, Any]:
    """A live sample is available only through the local desktop."""
    if (
        not current_app.config["CHEMREFINE_DESKTOP"]
        or request.remote_addr != "127.0.0.1"
        or not request.host.startswith("127.0.0.1:")
        or request.origin != f"http://{request.host}"
        or request.mimetype != "application/json"
        or request.args
        or not 0 < (request.content_length or 0) <= 1024
    ):
        raise ConfigError("Open Monitor in the local desktop.")
    try:
        watch = _Watch.model_validate(compute.decode_object(request.get_data(cache=False)))
    except ValidationError:
        raise ConfigError("Select a saved compute profile.") from None
    return sample(watch.name, connect=watch.connect)
