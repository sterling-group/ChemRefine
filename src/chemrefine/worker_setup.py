"""Verified, explicit worker installation. This module has no job submission path."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, BinaryIO

from chemrefine import __version__, compute, remote, worker_registry, worker_wheels
from chemrefine.errors import ConfigError, WriteRefusedError
from chemrefine.worker_progress import DEFAULT_MINUTES, MESSAGES, Journal, failure

SCRIPT = Path(__file__).with_name("data") / "install_worker.py.txt"


def worker_python() -> str:
    """The versioned interpreter shared by the SSH and scheduler workers."""
    return f"~/.local/share/chemrefine/workers/{__version__}/bin/python"


def _wheel() -> tuple[bytes, str]:
    """Check the portable worker against the standalone desktop build manifest."""
    root = Path(sys.prefix)
    try:
        data = json.loads((root.parent / "manifest.json").read_bytes())
        wheel = root / "worker-wheel" / f"chemrefine-{__version__}-py3-none-any.whl"
        body = wheel.read_bytes()
        digest = hashlib.sha256(body).hexdigest()
        if data["version"] == __version__ and digest == data["worker_sha256"]:
            return body, digest
    except (OSError, KeyError, TypeError, ValueError):
        pass
    raise ConfigError("Install or repair the standalone desktop to use its bundled remote worker.")


def desktop_build() -> str:
    """Read a non-secret, bounded desktop release label even when Finder abbreviates it."""
    try:
        label = json.loads((Path(sys.prefix).parent / "manifest.json").read_bytes())[
            "desktop_build"
        ]
        if isinstance(label, str) and re.fullmatch("[0-9][0-9a-zA-Z.+-]{0,60}", label):
            return label
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return __version__


def desktop_identity() -> tuple[str, str]:
    """Return the verified controller revision and portable worker checksum."""
    _, digest = _wheel()
    data = json.loads((Path(sys.prefix).parent / "manifest.json").read_bytes())
    revision = data.get("revision")
    if not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ConfigError("Invalid application revision. Repair the desktop installation.")
    return revision, digest


def _command(cluster: bool, script: str, *args: str) -> str:
    """Use identical Python selection for the platform probe and installation."""
    module = (
        "if type module >/dev/null 2>&1; then module load miniconda >/dev/null 2>&1 || :; fi; "
        if cluster
        else ""
    )
    cmd = (
        module + "for p in python3.12 python3.11 python3.13 python3.14 python3; do "
        'if command -v "$p" >/dev/null; then exec "$p" -I -B -c '
        + shlex.join([script, *args])
        + "; fi; done; exit 41"
    )
    return "bash -lc " + shlex.quote(cmd)


def probe_command(cluster: bool, script: str) -> str:
    """Share the installer's interpreter selection with trusted engine_programs probes."""
    return _command(cluster, script)


def _platform(host: str, cluster: bool) -> str:
    """Resolve the remote ABI before downloading anything on the desktop."""
    result = subprocess.run(  # noqa: S603 - fixed SSH probe and a saved target
        remote.ssh_command(host, _command(cluster, worker_wheels.PROBE)),
        env=remote.ssh_environment(),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=60,
        check=False,
    )
    if result.returncode == 255:
        raise ConfigError(remote.ssh_error(result.stderr))
    if result.returncode:
        raise failure(result.returncode)
    matches = re.findall(rb"^worker-platform (\S+)$", result.stdout, re.MULTILINE)
    return matches[0].decode("ascii", errors="ignore") if len(matches) == 1 else ""


def _read(stream: BinaryIO, log: Journal) -> bool:
    """Consume only a bounded, attempt-specific event vocabulary, ignoring login banners."""
    tag = log.attempt.encode()
    ready = False
    while line := stream.readline(256):
        event = re.fullmatch(
            rb"CR4 ([0-9a-f]{24}) ([a-z_]{1,24}) ([0-9]{1,6}) ([0-9]{1,6})\n", line
        )
        if event and event[1] == tag:
            stage = event[2].decode()
            if stage in MESSAGES and stage not in {"complete", "failed"}:
                log.emit(stage, int(event[3]), int(event[4]))
                ready = stage == ("compatible" if log.layout == "check" else "ready")
        if ready and line.strip() == f"chemrefine-worker {__version__}".encode():
            return True
    return False


def _transfer(host: str, command: str, data: bytes | BinaryIO, log: Journal) -> None:
    """Read progress concurrently with the upload. Keep raw SSH exceptions out of journals."""
    log.emit("sending")
    argv = remote.ssh_command(host, command)
    rfd, wfd = os.pipe()
    with (
        ThreadPoolExecutor(max_workers=1) as pool,
        os.fdopen(rfd, "rb") as reader,
    ):

        def consume() -> bool:
            """Closing the reader on failure also unblocks a stalled writer."""
            with reader:
                return _read(reader, log)

        status = pool.submit(consume)
        try:
            result = subprocess.run(  # noqa: S603 - saved SSH alias and validated installer arguments
                argv,
                stdin=None if isinstance(data, bytes) else data,
                input=data if isinstance(data, bytes) else None,
                stdout=wfd,
                stderr=subprocess.PIPE,
                timeout=log.minutes * 60 + 900,
                env=remote.ssh_environment(),
                check=False,
            )
        finally:
            os.close(wfd)
        ok = status.result()
    if result.returncode == 255:
        raise ConfigError(remote.ssh_error(result.stderr))
    if result.returncode:
        raise failure(result.returncode)
    if not ok:
        raise ConfigError("Missing worker acknowledgement. Check the host before retrying.")


def _send(host: str, cluster: bool, log: Journal, reviewed: compute.Target | None = None) -> None:
    """Verify the complete local transfer before opening the installer connection."""

    def check_target() -> None:
        """Revalidate the saved target after possible waits for wheel downloads."""
        if reviewed is not None and compute.get_target(log.name) != reviewed:
            raise ConfigError("The profile changed during setup. Review the destination again.")

    body, digest = _wheel()
    args = (__version__, digest, log.extra, str(log.minutes), log.attempt, str(len(body)))
    script = SCRIPT.read_text("utf-8")
    layout = [log.layout] if log.layout else []
    if log.layout in {"check", "engines"}:
        from chemrefine import environments

        extras = tuple(log.extra.split(","))
        probes = environments.probes()
        modules = sorted({m for name in extras if name != "core" for m in probes[name]})
        minors = worker_wheels.supported_minors(body, extras)
        layout.extend([",".join(modules), ",".join(map(str, minors))])
    if log.mode == "offline":
        log.emit("detecting")
        check_target()
        abi = _platform(host, cluster)
        with tempfile.TemporaryFile() as packet:
            packet.write(body)
            proof = worker_wheels.assemble(abi, log.extra, packet, log.emit)
            packet.seek(0)
            check_target()
            _transfer(host, _command(cluster, script, *args, proof, *layout), packet, log)
    else:
        check_target()
        _transfer(host, _command(cluster, script, *args, "-", *layout), body, log)
    if log.layout:
        profile = compute.get_target(log.name)
        if (
            profile.host != host
            or (profile.kind == "cluster") != cluster
            or (reviewed is not None and reviewed != profile)
        ):
            raise ConfigError("The profile changed during setup. The new worker was not selected.")
        if log.layout == "check":
            return
        selected = worker_registry.Runtime(
            wheel=digest, extra=log.extra, generation=log.attempt if log.layout == "repair" else ""
        )
        worker_registry.remember(profile, selected)
        log.worker = selected.python


class Installation:
    """Bind one approved setup to a host before dispatching any work in a background thread."""

    def __init__(
        self,
        name: str,
        *,
        confirm: bool,
        extra: str,
        mode: str = "online",
        timeout_minutes: int = DEFAULT_MINUTES,
        notify: Callable[[str], None] | None = None,
        layout: str = "isolated",
    ) -> None:
        from chemrefine.engines import known_backend_extras

        if confirm is not True:
            raise ConfigError("Confirm the private worker installation first.")
        names = extra.split(",") if layout in {"check", "engines"} else [extra]
        if extra != "core" and not (
            1 <= len(names) <= 32
            and names == sorted(set(names))
            and set(names) <= known_backend_extras()
        ):
            raise ConfigError("Choose registered engine packages or just the core worker.")
        if (
            mode not in ("online", "offline")
            or type(timeout_minutes) is not int
            or not 1 <= timeout_minutes <= 180
        ):
            raise ConfigError("Choose a package source and a time limit of 1-180 minutes.")
        if mode == "offline" and extra not in worker_wheels.EXTRAS:
            raise ConfigError("Offline setup supports " + ", ".join(worker_wheels.EXTRAS) + ".")
        target = compute.get_target(name)
        if not target.host:
            raise ConfigError("Choose a saved SSH or Remote Slurm target.")
        self.host = target.host
        self.target = target
        self.cluster = target.kind == "cluster"
        try:
            self.log = Journal(name, extra, mode, timeout_minutes, notify)
            self.log.layout = layout
        except (OSError, WriteRefusedError):
            raise ConfigError(
                "Cannot create the private installation log on this computer."
            ) from None

    def run(self) -> None:
        """Stop on any failure. Never retry an installation automatically."""
        message = ""
        try:
            if self.log.layout in {"check", "engines"}:
                _send(self.host, self.cluster, self.log, self.target)
            else:
                _send(self.host, self.cluster, self.log)
        except ConfigError as exc:
            message = str(exc)
        except subprocess.TimeoutExpired:
            message = (
                "Worker setup interrupted at the SSH timeout. Check the worker before retrying."
            )
        except (OSError, WriteRefusedError, http.client.HTTPException, ImportError, UnicodeError):
            message = "Check the desktop connection, files, certificate store and free space."
        except Exception:
            message = "Unexpected installer problem. Check the last stage before retrying."
        self.log.end(message)

    def snapshot(self) -> dict[str, Any]:
        """Return the log and advertise the worker path only after a verified acknowledgement."""
        state = self.log.snapshot()
        if state["state"] == "complete" and self.log.layout != "check":
            state.update(python=self.log.worker or worker_python(), version=__version__)
            if self.log.worker:
                key = self.log.worker.split("/")[-3]
                state["environment"] = {
                    "key": key,
                    "label": f"{self.log.extra} · {__version__} · {key.split('-')[-1][:8]}",
                }
        return state


def manage_set(
    name: str,
    host: str,
    extras: tuple[str, ...],
    mode: str,
    timeout_minutes: int,
    progress: Callable[[str], None],
    *,
    check: bool,
) -> str:
    """Resolve or install a reviewed group for one saved SSH or Slurm profile."""
    if (
        type(check) is not bool
        or not isinstance(extras, tuple)
        or not 1 <= len(extras) <= 32
        or any(
            not isinstance(item, str) or not re.fullmatch("[a-z][a-z0-9-]{0,63}", item)
            for item in extras
        )
    ):
        raise ConfigError("Choose registered engine packages and a setup action.")
    task = Installation(
        name,
        confirm=True,
        extra=",".join(extras),
        mode=mode,
        timeout_minutes=timeout_minutes,
        layout="check" if check else "engines",
        notify=progress,
    )
    if task.host != host:
        raise ConfigError("The saved SSH alias changed. Refresh the target first.")
    task.run()
    result = task.snapshot()
    if result["state"] != "complete":
        raise ConfigError(result["message"])
    return "" if check else str(result["python"])


def install(
    name: str,
    *,
    confirm: bool,
    extra: str,
    mode: str = "online",
    timeout_minutes: int = DEFAULT_MINUTES,
    notify: Callable[[str], None] | None = None,
    isolated: bool = True,
) -> dict[str, str]:
    """Synchronous entry point for standalone CLI clients and older desktop integrations."""
    task = Installation(
        name,
        confirm=confirm,
        extra=extra,
        mode=mode,
        timeout_minutes=timeout_minutes,
        notify=notify,
        layout="isolated" if isolated else "",
    )
    task.run()
    state = task.snapshot()
    if state["state"] != "complete":
        raise ConfigError(f"{state['message']} Setup log ID {state['attempt']}.")
    return {"name": name, "python": state["python"], "version": __version__, "log": state["log"]}


class DesktopSetup:
    """One in-flight installer per desktop session, independent of HTTP request lifetimes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._task: Installation | None = None

    def running(self) -> bool:
        """Check for an active Compute installer before starting a Tools batch."""
        with self._lock:
            return self._task is not None and self._task.snapshot()["state"] == "running"

    def start(
        self,
        name: str,
        host: str,
        extra: str,
        mode: str,
        timeout_minutes: int,
        *,
        repair: bool = False,
    ) -> dict[str, Any]:
        """Reject duplicate clicks across tabs. Only explicit confirmation reaches this method."""
        with self._lock:
            if self._task and self._task.snapshot()["state"] == "running":
                raise ConfigError("A worker installation is already running. Check its progress.")
            task = Installation(
                name,
                confirm=True,
                extra=extra,
                mode=mode,
                timeout_minutes=timeout_minutes,
                layout="repair" if repair else "isolated",
            )
            if task.host != host:
                raise ConfigError("The saved SSH alias changed. Refresh the target first.")
            self._task = task
            threading.Thread(target=task.run, name="worker-install", daemon=True).start()
            return task.snapshot()

    def status(self, attempt: str) -> dict[str, Any]:
        """Allow reconnection after reopening the Compute view without launching again."""
        with self._lock:
            if not self._task or (attempt and self._task.log.attempt != attempt):
                raise ConfigError("No matching setup in this session. Check the saved log.")
            return self._task.snapshot()
