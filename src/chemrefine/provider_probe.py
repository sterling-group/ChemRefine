"""Opt-in provider observations, collected without uploads of scientific inputs or allocations."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from chemrefine import compute, environments, io, remote, runtime, slurm_review, worker_registry
from chemrefine import remote_wire as wire
from chemrefine.engines.api import ENGINES, get_engine
from chemrefine.errors import ConfigError, WriteRefusedError
from chemrefine.resources import ComputeResource, ResourceName

_SCRIPT = Path(__file__).with_name("data") / "provider_probe.py.txt"
_MAX = 256 * 1024
_Count = Annotated[int, Field(gt=0, le=2**48)]
_Version = Annotated[str, Field(pattern=r"^[0-9][a-zA-Z0-9.+_-]{0,79}$")]


class Engine(wire.Record):
    """Version refers to the named package only. Executables are found without invoking them."""

    name: ResourceName
    source: Literal["package", "executable"]
    version: _Version | None = None
    package: ResourceName | None = None
    managed: bool = False

    @model_validator(mode="after")
    def _check_package(self) -> Self:
        """An executable lookup gives no distribution, version or managed-environment evidence."""
        if self.source == "executable" and (self.version or self.package or self.managed):
            raise ValueError("Executable detection cannot attest to package metadata.")
        if self.version is not None and self.package is None:
            raise ValueError("A version must identify its distribution.")
        return self


class GPU(wire.Record):
    """One reported device. Scheduler resources are described by partition instead."""

    model: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9 .+_()-]{0,127}$")
    memory_mb: _Count | None = None


class Partition(wire.Record):
    """One hardware/state group from sinfo. Partitions can overlap and repeat."""

    name: ResourceName
    state: ResourceName
    node_state: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_*~#+!$%@^\-]{0,31}$")
    nodes: int = Field(ge=0, le=10**7)
    cpus_per_node: _Count | None = None
    memory_mb_per_node: _Count | None = None
    # Whole minutes available to a portable job, capped by the seven-day API limit.
    max_minutes: int | None = Field(default=None, ge=0, le=10080)
    gres: str | None = Field(pattern=r"^[a-zA-Z0-9:_.+,()\- ]{1,256}$", default=None)


class Observation(wire.Record):
    """Snapshot of the inspected runtime. Host capacity is omitted for scheduler logins."""

    system: ResourceName
    architecture: ResourceName
    python_version: _Version
    chemrefine_version: _Version
    worker_sha256: wire.Digest | None = None
    hostname_sha256: wire.Digest | None = Field(default=None, exclude=True, repr=False)
    cpus: _Count | None = None
    usable_cpus: _Count | None = None
    memory_mb: _Count | None = None
    free_disk_mb: int | None = Field(ge=0, le=2**48, default=None)
    gpus: tuple[GPU, ...] | None = Field(default=None, max_length=256)
    engines: tuple[Engine, ...] = Field(default=(), max_length=256)
    partitions: tuple[Partition, ...] = Field(default=(), max_length=1024)

    @model_validator(mode="after")
    def _check_engines(self) -> Self:
        """One name identifies exactly one observed engine."""
        if len({item.name for item in self.engines}) != len(self.engines):
            raise ValueError("Duplicate engine observation.")
        return self

    def engine_version(self, name: str) -> str | None:
        """Return the version of the reported primary distribution, if known."""
        return next(
            (
                item.version
                for item in self.engines
                if item.name == name and item.source == "package" and item.package
            ),
            None,
        )


def probe_command(resource: ComputeResource) -> tuple[list[str], str | None]:
    """Only use a saved SSH alias and the environment selected for actual execution."""
    if resource.kind == "elastic":
        raise ConfigError("Discovery cannot provision temporary workers.")
    if resource.route == "run":
        return [runtime.python(), "-I", "-B", "-"], None
    target = compute.get_target(resource.name)
    host = target.host
    if not host or target.kind != resource.kind:
        raise ConfigError("The saved worker profile changed. Refresh discovery.")
    if resource.kind == "cluster":
        slurm_review.verify_alias(host)
    elif remote.scheduler_host(host):
        raise ConfigError("Use a remote Slurm profile on scheduler login hosts.")
    selected = worker_registry.current(target)
    # Runtime.python is generated from validated version, digest and extra fields only.
    launcher = 'worker="$HOME/' + selected.python.removeprefix("~/") + '"; '
    if resource.kind != "cluster" and not selected.wheel:
        launcher += '[ -x "$worker" ] || worker=python3; '
    return remote.ssh_command(host, launcher + 'exec "$worker" -I -B -'), selected.wheel


def probe(resource: ComputeResource) -> Observation:
    """Query a single worker with fixed commands, never run an engine or reserve resources."""
    scheduler = resource.kind in {"cluster", "slurm"}
    programs: dict[str, tuple[str, ...]] = {}
    for key in sorted(ENGINES):
        programs.update(getattr(get_engine(key), "desktop_programs", {}))
    spec = json.dumps([scheduler, environments.probes(), programs])
    body = (
        "import json; SPEC = json.loads("
        + repr(spec)
        + ")"
        + "\n"
        + io.read_utf8(_SCRIPT, what="provider probe")
    )
    try:
        args, expected = probe_command(resource)
        with io.user_write(Path(tempfile.gettempdir())), tempfile.TemporaryFile() as output:
            proc = subprocess.run(  # noqa: S603 - controller-owned code and a saved target
                args,
                input=body.encode(),
                env=None if resource.route == "run" else remote.ssh_environment(),
                stdout=output,
                stderr=subprocess.DEVNULL,
                timeout=120,
                check=False,
            )
            if proc.returncode or output.tell() > _MAX:
                raise ValueError
            output.seek(0)
            data = compute.decode_object(output.read(_MAX))
        result = Observation.model_validate_json(json.dumps(data, allow_nan=False))
        if bool(result.partitions) != scheduler or (expected and expected != result.worker_sha256):
            raise ValueError
        if scheduler and any(
            value is not None
            for value in (
                result.hostname_sha256,
                result.cpus,
                result.usable_cpus,
                result.memory_mb,
                result.free_disk_mb,
                result.gpus,
            )
        ):
            raise ValueError
        return result
    except (OSError, ValueError, subprocess.TimeoutExpired, WriteRefusedError):
        raise ConfigError(
            "Provider inspection failed. Check access and worker configuration."
        ) from None
