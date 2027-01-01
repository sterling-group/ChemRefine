"""Submit a reviewed workflow batch once and collect it over authenticated OpenSSH."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, BinaryIO, Literal

from pydantic import Field

from chemrefine import (
    __version__,
    cloud_plan,
    compute,
    io,
    portable_files,
    runtime,
    worker_registry,
)
from chemrefine import remote_wire as wire
from chemrefine.errors import ChemRefineError, ConfigError
from chemrefine.resources import ComputeResource, ResourceName

_OPTIONS = (
    "BatchMode=yes",
    "StrictHostKeyChecking=yes",
    "VerifyHostKeyDNS=no",
    "UpdateHostKeys=no",
    "NoHostAuthenticationForLocalhost=no",
    "ControlPath=none",
    "ClearAllForwardings=yes",
    "ForwardAgent=no",
    "PermitLocalCommand=no",
    "ConnectTimeout=15",
    "ServerAliveInterval=30",
    "ServerAliveCountMax=3",
)
_State = Literal["pending", "running", "complete", "failed", "unknown", "transfer_failed"]


class _Run(wire.Record):
    """Private receipt. No alias, credential, or remote shell command is persisted."""

    profile: ResourceName
    binding: wire.Digest
    ticket: wire.Ticket
    sources: list[str]
    created: int
    state: _State = "pending"
    checksum: wire.Digest | None = None
    worker: worker_registry.Runtime | None = Field(default=None, exclude=True)


def _target(name: str) -> tuple[compute.Target, ComputeResource]:
    """Require a saved SSH alias for a workstation or existing VM."""
    target = compute.get_target(name)
    resource = compute.get_resource(name)
    if not target.host or resource.route != "remote" or resource.kind != target.kind:
        raise ConfigError("Select a saved SSH workstation or existing cloud VM.")
    if scheduler_host(target.host):
        raise ConfigError("Ganymede 2 requires Remote Slurm. Add the g2 alias as a cluster.")
    return target, resource


def _binding(target: compute.Target) -> str:
    """Pin the alias, kind, name and limits without publishing connection details."""
    return hashlib.sha256(target.model_dump_json().encode()).hexdigest()


def _approval(nonce: str, binding: str, directory: Path, digest: str) -> str:
    """Bind the review to the source, target and exact staged content."""
    data = json.dumps([nonce, binding, str(directory), digest], sort_keys=True)
    return nonce + hashlib.sha256(data.encode()).hexdigest()[:44]


def preview(name: str, directory: str) -> dict[str, Any]:
    """Inspect the exact input set offline. No SSH or credential probe is performed."""
    target, resource = _target(name)
    source = io.expand_user_path(directory)
    plan = cloud_plan.transport_plan(resource, source)
    worker = worker_registry.current(target)
    code = _approval(secrets.token_hex(10), _binding(target) + worker.key, source, plan["digest"])
    return {
        **plan,
        "profile": name,
        "worker_python": worker.python,
        "approval": code,
        "run_id": code[:20],
    }


def _read(path: Path) -> _Run:
    """Refuse to associate the wrong record with a run directory."""
    run = wire.load(path / "run.json", _Run)
    if run.ticket.run_id != path.name or run.ticket.workflows != len(run.sources):
        raise ConfigError("Inconsistent SSH run record.")
    return run.model_copy(update={"worker": worker_registry.bound(path, run.ticket)})


def status(run_id: str) -> dict[str, Any]:
    """Return local evidence only. Use recover to poll the original worker."""
    path = wire.directory("client", run_id)
    run = _read(path)
    return {
        "run_id": run_id,
        "state": run.state,
        "profile": run.profile,
        "worker_version": (run.worker or worker_registry.legacy()).version,
        "created": run.created,
        "digest": run.ticket.digest,
        "payload_sha256": run.ticket.payload,
        "workflows": run.ticket.workflows,
        "sources": run.sources,
        "results": str(path / "results"),
        "result_sha256": run.checksum,
    }


def recent(*, limit: int | None = 20) -> list[dict[str, Any]]:
    """Show the newest local run receipts without contacting any worker."""
    if io.absent(wire.home("client")):
        return []
    entries = io.tree_entries(wire.directory("client"))
    runs = [
        status(path.name)
        for path, folder in entries
        if folder and re.fullmatch("[0-9a-f]{20}", path.name) and io.file_there(path / "run.json")
    ]
    return sorted(runs, key=lambda run: run["created"], reverse=True)[:limit]


def aliases() -> list[str]:
    """Read literal Host entries, never expanding patterns, includes or executable directives."""
    path = Path.home() / ".ssh" / "config"
    try:
        with io.readonly_fd(path) as fd, os.fdopen(fd, "rb", closefd=False) as stream:
            lines = stream.read(262144).decode("utf-8", "replace").splitlines()
    except OSError:
        return []
    names: set[str] = set()
    for line in lines:
        parts = re.sub(r"(?i)^\s*host\s*=", "Host ", line.partition("#")[0]).split()
        if parts and parts[0].lower() == "host":
            names.update(
                name
                for name in parts[1:]
                if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,252}", name)
            )
    return sorted(names)[:256]


def ssh_command(host: str, action: str) -> list[str]:
    """Both probes and transfers use the same strict OpenSSH trust and forwarding options."""
    executable = shutil.which("ssh")
    if executable is None or not Path(executable).is_absolute():
        raise ConfigError("Install OpenSSH and make ssh available on PATH.")
    return [executable, "-T", "-x", *[f"-o{item}" for item in _OPTIONS], "--", host, action]


def ssh_environment() -> dict[str, str]:
    """Do not forward service keys or workflow variables to the SSH client."""
    env = {
        k: os.environ[k]
        for k in (
            ("HOME", "USER", "PATH", "SSH_AUTH_SOCK")
            + (("SystemRoot", "USERPROFILE", "PROGRAMDATA", "TEMP") if runtime.windows() else ())
        )
        if k in os.environ
    }
    # Finder often starts with /usr/bin:/bin. The remote user's existing
    # ProxyCommand may rely on the Homebrew installation of cloudflared.
    if sys.platform == "darwin":
        env["PATH"] = os.pathsep.join(
            dict.fromkeys(
                ["/opt/homebrew/bin", "/usr/local/bin", *env.get("PATH", os.defpath).split(":")]
            )
        )
    env["LC_ALL"] = "C"
    return env


def scheduler_host(host: str) -> bool:
    """Protect known G2 aliases and login hosts from direct execution."""
    return host.lower().rstrip(".") in {
        "g2",
        "ganymede2",
        "ganymede2.utdallas.edu",
        "ganymede2.circ.utdallas.edu",
        "g2-l-01",
        "g2-l-02",
    }


def ssh_error(stderr: bytes) -> str:
    """Translate typical OpenSSH failures without disclosing raw diagnostics."""
    detail = stderr.lower()
    for fragments, message in (
        (
            (b"remote host identification has changed",),
            "Host key changed. Stop and verify the fingerprint with the host administrator.",
        ),
        (
            (b"host key verification failed", b"no ed25519 host key", b"no ecdsa host key"),
            "Unknown SSH host key. Verify its fingerprint with the administrator first.",
        ),
        (
            (b"cloudflared", b"websocket: bad handshake"),
            "Check Cloudflare Access and use the full cloudflared path in ProxyCommand.",
        ),
        (
            (
                b"permission denied",
                b"sign_and_send_pubkey",
                b"agent refused",
                b"too many authentication failures",
            ),
            "SSH authentication failed. Check User and IdentityFile and unlock your key.",
        ),
        (
            (b"could not resolve", b"name or service not known"),
            "Unknown host. Check the alias in ~/.ssh/config and connect to the required VPN.",
        ),
        (
            (b"connection refused", b"no route", b"timed out", b"unreachable"),
            "Host is unreachable. Check VPN, network and SSH port.",
        ),
        (
            (b"bad configuration", b"bad configuration option", b"bad owner or permissions"),
            "Check the SSH configuration syntax and file permissions.",
        ),
    ):
        if any(fragment in detail for fragment in fragments):
            return message
    return "SSH login failed. Check the host alias, network, verified host key and SSH agent."


def _worker(selected: worker_registry.Runtime | None = None) -> str:
    """Use the versioned private worker first, retaining standard python3 installations."""
    choice = selected or worker_registry.Runtime()
    if choice.wheel:
        return f'exec "$HOME/.local/share/chemrefine/workers/{choice.key}/bin/python"'
    return (
        f'python="$HOME/.local/share/chemrefine/workers/{choice.version}/bin/python"; '
        '[ -x "$python" ] || python=python3; exec "$python"'
    )


def check_connection(name: str) -> dict[str, str]:
    """Probe only the saved host's noninteractive Python and the worker version."""
    target, _ = _target(name)
    command = ssh_command(
        str(target.host),
        _worker(worker_registry.current(target))
        + " -I -B -c 'import os,chemrefine,chemrefine.remote_worker; "
        "print(os.name,chemrefine.__version__)'",
    )
    try:
        result = subprocess.run(  # noqa: S603 - strict saved host and fixed read-only probe
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            env=ssh_environment(),
            timeout=150,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise ConfigError(
            "SSH timed out or failed to start. Check OpenSSH, VPN and hostname."
        ) from None
    if result.returncode == 255:
        raise ConfigError(ssh_error(result.stderr or b""))
    if result.returncode or result.stdout.strip() != f"posix {__version__}".encode():
        raise ConfigError(
            f"SSH connected. Install the private worker or provide ChemRefine {__version__} "
            "on a POSIX host and no extra login output."
        )
    return {"name": name, "version": __version__}


def _ssh(
    host: str,
    request: BinaryIO,
    response: BinaryIO,
    selected: worker_registry.Runtime | None = None,
) -> None:
    """Use a fixed remote command. All workflow material travels through standard input."""
    result = subprocess.run(  # noqa: S603 - validated SSH alias, constant remote command
        ssh_command(host, _worker(selected) + " -I -B -m chemrefine.remote_worker"),
        stdin=request,
        stdout=response,
        stderr=subprocess.DEVNULL,
        timeout=1800,
        check=False,
        env=ssh_environment(),
    )
    if result.returncode:
        raise ConfigError("SSH connection or remote command failed.")


def publish(path: Path, response: BinaryIO, receipt: wire.Receipt) -> None:
    """Verify the entire snapshot and all job outcomes before making results visible."""
    if not receipt.checksum:
        raise ValueError("Missing results digest.")
    with io.user_write(path), tempfile.TemporaryDirectory(dir=path) as tmp:
        new = Path(tmp) / "verified"
        wire.unpack(response, new, receipt.checksum)
        failed = False
        for i in range(receipt.ticket.workflows):
            job = new / f"{i:06d}"
            code = int((job / "status").read_text(encoding="utf-8"))
            original = path / "inputs" / job.name / "input.yaml"
            config = job / "input.yaml"
            if (
                config.stat().st_size != original.stat().st_size
                or config.read_bytes() != original.read_bytes()
                or io.file_there(job / "success") != (code == 0)
            ):
                raise ValueError("Inconsistent job result.")
            failed |= code != 0
        if failed != (receipt.state == "failed"):
            raise ValueError("Inconsistent batch result.")
        results = path / "results"
        if io.absent(results):
            new.rename(results)
        elif wire.pack(results) != receipt.checksum:
            raise ValueError("Existing results were modified.")


def _exchange(path: Path, run: _Run, host: str, upload: Path | None = None) -> _Run:
    """Never resend a launch after an ambiguous response. Recovery only requests a receipt."""
    key = run.ticket.run_id
    state: _State = "unknown"
    try:
        with (
            tempfile.TemporaryFile(dir=path) as outgoing,
            tempfile.TemporaryFile(dir=path) as incoming,
        ):
            selected = run.worker or worker_registry.legacy()
            request = wire.request(key, run.ticket if upload else None)
            outgoing.write(wire.line(request.model_copy(update={"version": selected.version})))
            if upload and wire.pack(upload, outgoing) != run.ticket.payload:
                raise ValueError("Staging changed.")
            outgoing.seek(0)
            if selected.wheel or selected.version != __version__:
                _ssh(host, outgoing, incoming, selected)
            else:
                _ssh(host, outgoing, incoming)
            incoming.seek(0)
            receipt = wire.read(incoming, wire.Receipt)
            if receipt.ticket != run.ticket or (run.checksum and receipt.checksum != run.checksum):
                raise ValueError("Unexpected worker identity.")
            if receipt.state in ("complete", "failed"):
                state = "transfer_failed"
                publish(path, incoming, receipt)
            elif incoming.read(1) or receipt.checksum is not None:
                raise ValueError("Unexpected data on unfinished job.")
            return run.model_copy(update={"state": receipt.state, "checksum": receipt.checksum})
    except (ChemRefineError, OSError, ValueError, subprocess.TimeoutExpired, RecursionError):
        return run.model_copy(update={"state": state})


def launch(name: str, directory: str, approve: str) -> dict[str, Any]:
    """Recheck approval, commit a one-time local intent and submit one detached worker."""
    target, resource = _target(name)
    binding = _binding(target)
    source = io.expand_user_path(directory)
    plan = cloud_plan.transport_plan(resource, source)
    selected = worker_registry.current(target)
    key = approve[:20]
    if not re.fullmatch("[0-9a-f]{64}", approve) or not secrets.compare_digest(
        approve, _approval(key, binding + selected.key, source, plan["digest"])
    ):
        raise ConfigError("Review a fresh remote plan. The approval does not match.")
    path = wire.directory("client", key, create=True)
    with io.user_write(path), (path / "update").open("xb") as lock:
        portable_files.lock(lock.fileno())
        staged = path / "inputs"
        portable_files.mkdir_private(staged)
        cloud_plan.transport_stage(resource, source, staged, plan["digest"])
        ticket = wire.Ticket(
            run_id=key,
            digest=plan["digest"],
            payload=wire.pack(staged),
            nonce=secrets.token_hex(32),
            workflows=plan["workflows"],
        )
        run = _Run(
            profile=name,
            worker=selected,
            binding=binding,
            sources=plan["sources"],
            ticket=ticket,
            created=int(time.time()),
        )
        worker_registry.bind(path, ticket, selected)
        wire.save(path / "run.json", run)
        wire.save(path / "run.json", _exchange(path, run, str(target.host), staged))
    return status(key)


def recover(run_id: str) -> dict[str, Any]:
    """Poll a saved ID and collect a finished snapshot without starting another worker."""
    path = wire.directory("client", run_id)
    with io.user_write(path), (path / "update").open("r+b") as lock:
        portable_files.lock(lock.fileno())
        run = _read(path)
        local = path / "results"
        if run.state in ("complete", "failed") and not io.absent(local):
            try:
                if wire.pack(local) != run.checksum:
                    raise ValueError
            except (ChemRefineError, ValueError):
                raise ConfigError(
                    "Collected files changed. Move the results directory aside before recovering."
                ) from None
        else:
            target, _ = _target(run.profile)
            if _binding(target) != run.binding:
                raise ConfigError("Restore the original SSH profile before reconnecting.")
            wire.save(path / "run.json", _exchange(path, run, str(target.host)))
    return status(run_id)


def wait(run_id: str, *, timeout: float | None = None, poll_interval: float = 5) -> dict[str, Any]:
    """Poll and collect synchronously. A timeout stops waiting without cancelling remote work."""
    if (
        not math.isfinite(poll_interval)
        or poll_interval <= 0
        or (timeout is not None and (timeout < 0 or not math.isfinite(timeout)))
    ):
        raise ConfigError("Use a positive poll interval and a finite, nonnegative timeout.")
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        result = recover(run_id)
        if result["state"] not in ("running", "pending"):
            return result
        delay = (
            poll_interval if deadline is None else min(poll_interval, deadline - time.monotonic())
        )
        if delay <= 0:
            return result
        time.sleep(delay)
