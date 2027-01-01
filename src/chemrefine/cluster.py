"""Review a remote Slurm allocation, submit it once and reconnect by local receipt."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import shlex
import subprocess
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, BinaryIO, Literal, Self, TypeVar

from pydantic import Field, ValidationError, field_validator, model_validator

from chemrefine import __version__, cloud_plan, compute, io, portable_files, remote, worker_registry
from chemrefine import remote_wire as wire
from chemrefine.errors import ChemRefineError, ConfigError
from chemrefine.resources import ComputeResource, ResourceName

DEFAULT_PYTHON = f"~/.local/share/chemrefine/workers/{__version__}/bin/python"
_PARTITION = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
JobID = Annotated[str, Field(pattern=r"^[1-9][0-9]{0,18}$")]
State = Literal[
    "pending",
    "queued",
    "running",
    "cancelling",
    "cancelled",
    "complete",
    "failed",
    "unknown",
    "transfer_failed",
]
Action = Literal["launch", "recover", "cancel"]


class Connection(wire.Record):
    """Transport through a saved SSH alias with a trusted, explicit worker environment."""

    name: ResourceName
    python: str = DEFAULT_PYTHON

    @field_validator("python")
    @classmethod
    def absolute_interpreter(cls, path: str) -> str:
        """Accept one unambiguous absolute or home-relative Python path."""
        location = PurePosixPath(path)
        if (
            not re.fullmatch(r"(?:/|~/)[A-Za-z0-9 ._+/-]{1,512}", path)
            or path.startswith("//")
            or str(location) != path
            or ".." in location.parts
            or not re.fullmatch(r"python(?:3(?:\.1[1-4])?)?", location.name)
        ):
            raise ValueError("Choose a Python executable on the cluster.")
        return path


class Allocation(Connection):
    """One reviewed single-node batch job. Memory and time are totals for all workflows."""

    partition: str = Field(pattern=_PARTITION)
    account: str = Field("", pattern=r"^([A-Za-z0-9][A-Za-z0-9._-]{0,63})?$")
    cpus: int = Field(ge=1, le=1024)
    gpus: int = Field(ge=0, le=16)
    memory_gb: int = Field(ge=1, le=16384)
    minutes: int = Field(ge=1, le=10080)

    @model_validator(mode="after")
    def matching_partition(self) -> Self:
        """Catch inconsistent GPU settings for the two shared G2 partitions."""
        if (self.partition == "cpu-preempt" and self.gpus) or (
            self.partition == "gpu-preempt" and not self.gpus
        ):
            raise ValueError("The selected partition and GPU count do not match.")
        return self


class Request(wire.Record):
    """The immutable ticket and scheduling settings accompany every operation."""

    version: str
    action: Action
    ticket: wire.Ticket
    allocation: Allocation


class Reply(wire.Record):
    """Only trusted status codes, a validated job number and an optional manifest digest."""

    ticket: wire.Ticket
    job_id: JobID | None = None
    state: State
    checksum: wire.Digest | None = None
    reason: Literal["", "rejected", "interrupted", "unconfirmed"] = ""


class Workspace(wire.Record):
    """Controller-owned staging policy. Never add these fields to the dev4 worker wire."""

    scratch: bool
    water: bool
    payload: wire.Digest
    cursor: wire.Digest
    worker_sha256: wire.Digest | None = None
    desktop_build: str = Field(max_length=64, pattern="^[0-9a-zA-Z.+-]*$")
    desktop_revision: Annotated[str, Field(pattern=r"^[a-f0-9]{40}$")] | None = None


class _Run(wire.Record):
    """Durable local state contains no SSH credentials and never authorizes a fresh job."""

    ticket: wire.Ticket
    binding: wire.Digest
    allocation: Allocation
    created: int
    sources: list[str]
    job_id: JobID | None = None
    state: State = "pending"
    checksum: wire.Digest | None = None
    message: str = ""
    workspace: Workspace | None = None
    runtime: worker_registry.Runtime | None = Field(default=None, exclude=True)

    @property
    def package(self) -> str:
        """A recovery request speaks the protocol that created the job."""
        return (self.runtime or worker_registry.legacy(self.allocation.python)).version


# A read-only login probe written for stock Python 3. The selected interpreter
# is passed as data over stdin, never parsed as part of a login-shell command.
_IMPORT_SECONDS = 120
_CHECK_SECONDS = 180
_PROBE = """import json, os, shutil, subprocess, sys, time
tools = ('sbatch', 'squeue', 'scancel', 'sinfo')
if not all(shutil.which(tool) for tool in tools):
    sys.exit(20)
env = {k:v for k,v in os.environ.items() if k != 'SLURM_CLUSTERS' and not k.startswith('SINFO_')}
try:
    partitions = subprocess.check_output(['sinfo', '-h', '-o', '%P'], timeout=10, env=env).decode()
except subprocess.TimeoutExpired:
    sys.exit(21)
except (OSError, subprocess.SubprocessError):
    sys.exit(22)
python = os.path.expanduser(json.load(sys.stdin)['python'])
version = None
status = 'ok'
started = time.monotonic()
try:
    version = subprocess.check_output([python, '-I', '-B', '-c',
        'import chemrefine.cluster_worker, chemrefine; print(chemrefine.__version__)'],
        stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        timeout=IMPORT_SECONDS).decode().strip()
except subprocess.TimeoutExpired:
    status = 'timeout'
except FileNotFoundError:
    status = 'missing'
except PermissionError:
    status = 'permission_denied'
except subprocess.CalledProcessError:
    status = 'import_failed'
except (OSError, subprocess.SubprocessError):
    status = 'start_failed'
elapsed = int((time.monotonic() - started) * 1000)
print(json.dumps(dict(version=version, partitions=partitions.split(),
                      worker_status=status, worker_check_ms=elapsed)))
""".replace("IMPORT_SECONDS", str(_IMPORT_SECONDS))

_PROBLEMS = {
    "timeout": f"Slurm connected. Worker import exceeded {_IMPORT_SECONDS} seconds. "
    "Check shared storage and login-node load. No installation was attempted.",
    "missing": f"Slurm connected. The worker Python was not found. Select its path or "
    f"install ChemRefine {__version__} on this cluster.",
    "permission_denied": "Slurm connected. Permission denied starting the selected worker Python.",
    "import_failed": "Slurm connected. Worker Python ran but the ChemRefine import failed. "
    "Check the environment and its shared libraries.",
    "start_failed": "Slurm connected. The worker interpreter could not start. Check its path.",
}


def _target(name: str) -> compute.Target:
    """Disallow accidental use of a workstation or local dispatcher for this path."""
    target = compute.get_target(name)
    if target.kind != "cluster" or not target.host:
        raise ConfigError("Choose a saved remote Slurm profile.")
    return target


def _binding(target: compute.Target) -> str:
    """Detect alias and limit changes, without giving those settings to the job."""
    return hashlib.sha256(target.model_dump_json().encode()).hexdigest()


def _ssh(host: str, command: str, request: BinaryIO, response: BinaryIO, *, timeout: int) -> None:
    """Use the workstation transport's trust policy for reviewed cluster operations."""
    try:
        result = subprocess.run(  # noqa: S603 - strict saved alias and fixed command
            remote.ssh_command(host, command),
            env=remote.ssh_environment(),
            stdin=request,
            stdout=response,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise ConfigError(
            f"Slurm SSH request interrupted after {timeout} seconds. "
            "Check the connection and login-node load."
        ) from None
    except OSError:
        raise ConfigError("Slurm SSH request interrupted. Check your network and VPN.") from None
    if result.returncode == 255:
        raise ConfigError(remote.ssh_error(result.stderr or b""))
    if result.returncode == 30:
        raise ConfigError(
            "Cluster scratch is unavailable or unsafe. Verify writable, private ~/scratch."
        )
    if result.returncode == 31:
        raise ConfigError(
            "A matching job or reservation needs review. Check saved runs before submitting."
        )
    if result.returncode == 32:
        raise ConfigError(
            "Cannot verify remote receipts and scheduler history. Check access before review."
        )
    if result.returncode == 33:
        raise ConfigError("Worker or package verification failed. Check the selected environment.")
    if result.returncode == 20:
        raise ConfigError("The login shell needs sbatch, squeue, scancel and sinfo on PATH.")
    if result.returncode == 21:
        raise ConfigError("Slurm partition discovery timed out before checking the worker.")
    if result.returncode == 22:
        raise ConfigError("Slurm could not list partitions. Check sinfo on the login host.")
    if result.returncode:
        raise ConfigError(
            "Check the login Python, Slurm tools and configured worker. "
            "Use Test connection to check the environment."
        )


def workspace_command(data: dict[str, Any]) -> str:
    """Pass a fixed script and quoted data, leaving stdin for the existing transfer protocol."""
    script = io.read_utf8(
        Path(__file__).with_name("data") / "slurm_desk.py.txt", what="desktop Slurm tools"
    )
    return (
        "python3 -I -B -c "
        + shlex.quote(script)
        + " "
        + shlex.quote(json.dumps(data, separators=(",", ":")))
    )


def inspect(host: str, data: dict[str, Any]) -> dict[str, Any]:
    """Query a verified target without transferring files or issuing a scheduler request."""
    with tempfile.TemporaryFile() as source, tempfile.TemporaryFile() as response:
        _ssh(
            host,
            workspace_command(data),
            source,
            response,
            timeout=270 if data["action"] == "review" else 60,
        )
        response.seek(0)
        return compute.decode_object(response.read(65536))


def check(connection: Connection) -> dict[str, Any]:
    """Discover partitions and diagnose the selected worker without uploading or submitting."""
    target = _target(connection.name)
    with tempfile.TemporaryFile() as source, tempfile.TemporaryFile() as response:
        source.write(wire.line(connection))
        source.seek(0)
        _ssh(
            str(target.host),
            "python3 -I -B -c " + shlex.quote(_PROBE),
            source,
            response,
            timeout=_CHECK_SECONDS,
        )
        response.seek(0)
        try:
            data = compute.decode_object(response.read(65536))
            partitions = data["partitions"]
            if not isinstance(partitions, list) or not all(isinstance(p, str) for p in partitions):
                raise ValueError
            parts = sorted(
                {p.rstrip("*") for p in partitions if re.fullmatch(_PARTITION, p.rstrip("*"))}
            )
            version = data["version"]
            status = data["worker_status"]
            elapsed = data["worker_check_ms"]
            if (
                not isinstance(status, str)
                or (status != "ok" and status not in _PROBLEMS)
                or (status == "ok") != (version is not None)
                or type(elapsed) is not int
                or not 0 <= elapsed <= 86_400_000
            ):
                raise ValueError
            if version is not None and (
                not isinstance(version, str)
                or not re.fullmatch(r"[0-9][a-zA-Z0-9.+-]{0,79}", version)
            ):
                raise ValueError
        except (KeyError, ValueError, ConfigError):
            raise ConfigError(
                "Unexpected Slurm probe output. Remove login banners from noninteractive stdout."
            ) from None
    if status != "ok":
        message = _PROBLEMS[status]
    elif version != __version__:
        status = "version_mismatch"
        message = (
            f"Worker version {version} differs from desktop {__version__}. "
            "Select a matching environment."
        )
    elif not parts:
        message = "No partitions reported. Check your cluster account."
    else:
        message = (
            f"Slurm and worker ready. ChemRefine {version} verified in {elapsed / 1000:.1f}s. "
            "Review the partition and account before submitting."
        )
    return {
        "partitions": parts,
        "version": version,
        "ready": status == "ok" and bool(parts),
        "worker_status": status,
        "worker_check_ms": elapsed,
        "message": message,
    }


def _review(
    job: Allocation, folder: Path, nonce: str
) -> tuple[ComputeResource, compute.Target, dict[str, Any]]:
    """Stage for local execution *within* an allocation and bind every scheduling option."""
    target = _target(job.name)
    if job.cpus > target.max_cores or (target.max_gpus is not None and job.gpus > target.max_gpus):
        raise ConfigError("The allocation exceeds the saved profile's CPU or GPU limit.")
    resource = ComputeResource(
        name=job.name,
        kind="local",
        cpus=job.cpus,
        gpus=job.gpus,
        memory_gb=job.memory_gb,
    )
    plan = cloud_plan.transport_plan(resource, folder)
    plan["normalizations"].append(
        "Slurm runs one node. The numbered workflows run sequentially inside that allocation."
    )
    data = json.dumps(
        [nonce, _binding(target), str(folder), job.model_dump(), plan["digest"], __version__],
        sort_keys=True,
    )
    approval = nonce + hashlib.sha256(data.encode()).hexdigest()[:44]
    return (
        resource,
        target,
        {**plan, **job.model_dump(), "profile": job.name, "run_id": nonce, "approval": approval},
    )


def plan(job: Allocation, directory: str) -> dict[str, Any]:
    """Return an offline, one-use review, without touching the cluster."""
    return _review(job, io.expand_user_path(directory), secrets.token_hex(10))[2]


def preview(job: Allocation, folder: Path) -> tuple[dict[str, Any], str, compute.Target]:
    """Fingerprint the exact normalized bytes when checking for similar desktop submissions."""
    resource, target, review = _review(job, folder, secrets.token_hex(10))
    with io.user_write(folder), tempfile.TemporaryDirectory() as staging:
        inputs = Path(staging).resolve() / "inputs"
        portable_files.mkdir_private(inputs)
        cloud_plan.transport_stage(resource, folder, inputs, review["digest"])
        return review, wire.pack(inputs), target


def _read(root: Path) -> _Run:
    """Check path-to-record identity before any attempt to contact a host."""
    run = wire.load(root / "run.json", _Run)
    if run.ticket.run_id != root.name or run.ticket.workflows != len(run.sources):
        raise ConfigError("Invalid local Slurm receipt.")
    return run.model_copy(update={"runtime": worker_registry.bound(root, run.ticket)})


def status(run_id: str) -> dict[str, Any]:
    """Read local receipt and result location without making a network request."""
    path = wire.directory("cluster-client", run_id)
    run = _read(path)
    return {
        **run.allocation.model_dump(),
        "worker_version": run.package,
        "run_id": run_id,
        "state": run.state,
        "profile": run.allocation.name,
        "job_id": run.job_id,
        "created": run.created,
        "digest": run.ticket.digest,
        "sources": run.sources,
        "workflows": run.ticket.workflows,
        "results": str(path / "results"),
        "result_sha256": run.checksum,
        "payload_sha256": run.ticket.payload,
        "scratch": run.workspace.scratch if run.workspace else None,
        "water": run.workspace.water if run.workspace else False,
        "message": run.message,
    }


def recent(*, limit: int | None = 20) -> list[dict[str, Any]]:
    """Show the latest local Slurm submissions or scan all receipts for conflicts."""
    if io.absent(wire.home("cluster-client")):
        return []
    runs = [
        status(path.name)
        for path, folder in io.tree_entries(wire.directory("cluster-client"))
        if folder and re.fullmatch(r"[0-9a-f]{20}", path.name) and io.file_there(path / "run.json")
    ]
    return sorted(runs, key=lambda r: r["created"], reverse=True)[:limit]


def _worker(python: str) -> str:
    """Quote the validated remote Python including spaces, expanding only a leading ~/."""
    path = '"$HOME"/' + shlex.quote(python[2:]) if python.startswith("~/") else shlex.quote(python)
    return f"exec {path} -I -B -m chemrefine.cluster_worker"


def _receive(root: Path, source: BinaryIO, run: _Run) -> _Run:
    """Bind the peer's response to the original ticket and collect only verified snapshots."""
    reply = wire.read(source, Reply)
    if (
        reply.ticket != run.ticket
        or (run.job_id and reply.job_id != run.job_id)
        or (run.checksum and reply.checksum != run.checksum)
    ):
        raise ValueError("Unexpected Slurm job receipt.")
    if reply.checksum:
        if reply.state not in ("complete", "failed") or not reply.job_id:
            raise ValueError("Wrong Slurm collection state.")
        finished = wire.Receipt(ticket=run.ticket, state=reply.state, checksum=reply.checksum)
        try:
            remote.publish(root, source, finished)
        except (ChemRefineError, OSError, ValueError, RecursionError):
            return run.model_copy(
                update={
                    "state": "transfer_failed",
                    "message": "Results failed verification. Check and collect again.",
                    "job_id": reply.job_id,
                }
            )
    elif source.read(1) or reply.state == "complete":
        raise ValueError("Missing or unexpected Slurm output.")
    message = {
        "": "",
        "rejected": "Slurm rejected the submission. Check the allocation, account and partition.",
        "interrupted": "No verified snapshot. Inspect scheduler logs on the cluster.",
        "unconfirmed": "Scheduler state is uncertain. Check the same run again. Do not resubmit.",
    }[reply.reason]
    return run.model_copy(
        update={
            "job_id": reply.job_id,
            "state": reply.state,
            "message": message,
            "checksum": reply.checksum,
        }
    )


def _exchange(root: Path, host: str, run: _Run, action: Action) -> None:
    """Persist an uncertain outcome if a response is lost. Never replay a launch."""
    request = Request(
        action=action, version=run.package, ticket=run.ticket, allocation=run.allocation
    )
    message = "No verified response. Check this run again before submitting any new work."
    result = None
    try:
        with (
            tempfile.TemporaryFile(dir=root) as source,
            tempfile.TemporaryFile(dir=root) as response,
        ):
            source.write(wire.line(request))
            if action == "launch" and wire.pack(root / "inputs", source) != run.ticket.payload:
                raise ValueError("Changed upload.")
            source.seek(0)
            try:
                command = _worker(run.allocation.python)
                if run.workspace:
                    command = workspace_command(
                        {
                            "action": action,
                            "python": run.allocation.python,
                            "scratch": run.workspace.scratch,
                            "water": run.workspace.water,
                            "key": run.ticket.payload,
                            "version": run.package,
                            "wheel": run.workspace.worker_sha256,
                            "cursor": run.workspace.cursor,
                            "run_id": run.ticket.run_id,
                            "g2": remote.scheduler_host(host),
                        }
                    )
                _ssh(host, command, source, response, timeout=1800)
            except ConfigError as exc:
                message = f"{exc} {message}"
                raise
            response.seek(0)
            result = _receive(root, response, run)
    except (ChemRefineError, OSError, ValueError, RecursionError):
        result = run.model_copy(update={"state": "unknown", "message": message})
    wire.save(root / "run.json", result)


def launch(
    job: Allocation, directory: str, approve: str, *, workspace: Workspace | None = None
) -> dict[str, Any]:
    """Claim a reviewed job exactly once and transfer the staged snapshot through SSH."""
    if not re.fullmatch(r"[0-9a-f]{64}", approve):
        raise ConfigError("Review the Slurm plan before submission.")
    source = io.expand_user_path(directory)
    run_id = approve[:20]
    resource, target, review = _review(job, source, run_id)
    if not secrets.compare_digest(review["approval"], approve):
        raise ConfigError("The workflow, target or allocation changed. Review a fresh Slurm plan.")
    selected = worker_registry.current(target)
    if selected.python != job.python:
        # The operator can explicitly choose a different interpreter for this allocation.
        selected = worker_registry.legacy(job.python)
    root = wire.directory("cluster-client", run_id, create=True)
    with io.user_write(root), (root / "update").open("xb") as lock:
        portable_files.lock(lock.fileno())
        inputs = root / "inputs"
        portable_files.mkdir_private(inputs)
        cloud_plan.transport_stage(resource, source, inputs, review["digest"])
        ticket = wire.Ticket(
            run_id=run_id,
            digest=review["digest"],
            payload=wire.pack(inputs),
            nonce=secrets.token_hex(32),
            workflows=review["workflows"],
        )
        if workspace and workspace.payload != ticket.payload:
            raise ConfigError("Staged data changed after the desktop review.")
        run = _Run(
            ticket=ticket,
            workspace=workspace,
            allocation=job,
            runtime=selected,
            sources=review["sources"],
            binding=_binding(target),
            created=int(time.time()),
        )
        worker_registry.bind(root, ticket, selected)
        wire.save(root / "run.json", run)
        _exchange(root, str(target.host), run, "launch")
    return status(run_id)


def result_identity(run_id: str) -> tuple[str, str, Workspace | None]:
    """Derive the expected Slurm job name without exposing the submission nonce."""
    run = _read(wire.directory("cluster-client", run_id))
    return "cr-" + run_id + "-" + run.ticket.nonce[:8], run.binding, run.workspace


def bound_host(name: str, expected: str) -> str:
    """Do not request accounting from a replacement target."""
    target = _target(name)
    if _binding(target) != expected:
        raise ConfigError("Restore the original Slurm profile before querying accounting.")
    return str(target.host)


def recover(run_id: str, *, cancel: bool = False) -> dict[str, Any]:
    """Poll, verify and collect a saved run, or request cancellation of its matched job."""
    root = wire.directory("cluster-client", run_id)
    with io.user_write(root), (root / "update").open("r+b") as lock:
        portable_files.lock(lock.fileno())
        run = _read(root)
        if run.checksum and not io.absent(root / "results"):
            if wire.pack(root / "results") != run.checksum:
                raise ConfigError("Local results changed. Move the copy aside before collecting.")
        else:
            target = _target(run.allocation.name)
            if _binding(target) != run.binding:
                raise ConfigError("Restore the original Slurm profile before reconnecting.")
            _exchange(root, str(target.host), run, "cancel" if cancel else "recover")
    return status(run_id)


T = TypeVar("T", bound=wire.Record)


def parse(model: type[T], body: dict[str, Any]) -> T:
    """Hide raw GUI or command-line values from validation errors."""
    try:
        return model.model_validate(body)
    except ValidationError:
        raise ConfigError(
            "Check the profile, partition, CPU/GPU counts, memory, time and remote Python path."
        ) from None
