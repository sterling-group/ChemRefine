"""Fixed SSH endpoint. Only the launch request may start the detached supervisor."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import BinaryIO

from chemrefine import __version__, io, portable_files, runtime
from chemrefine import remote_wire as wire
from chemrefine.config import load_config
from chemrefine.errors import ConfigError
from chemrefine.execution_history import history


def supervise() -> None:
    """Run one reviewed batch sequentially, independently of the SSH connection."""
    runtime.require_execution()
    root = Path.cwd()
    job = wire.load(root / "ticket.json", wire.Ticket)
    with io.user_write(root):
        # Never repeat a batch if an operator invokes a supervisor twice.
        (root / "started").touch(exist_ok=False)
        if wire.pack(root / "work") != job.payload:
            raise ConfigError("The received SSH inputs changed before startup.")
        failed = False
        for i in range(job.workflows):
            folder = root / "work" / f"{i:06d}"
            with (folder / "run.log").open("xb") as log:
                result = subprocess.run(  # noqa: S603 - trusted interpreter, fixed entry point
                    [
                        runtime.python(),
                        "-I",
                        "-m",
                        "chemrefine",
                        "run",
                        "input.yaml",
                        "--compute",
                        "here",
                    ],
                    cwd=folder,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            io.write_user_file(folder / "status", f"{result.returncode}\n")
            # An interrupted driver may have live children. Its return code alone
            # cannot release its slot or authorize a snapshot of those outputs.
            evidence = history(load_config(folder / "input.yaml"), limit=1)
            expected = "failed" if result.returncode else "completed"
            if (
                result.returncode < 0
                or evidence["pending"]
                or not evidence["runs"]
                or evidence["runs"][0]["status"] != expected
            ):
                return
            if result.returncode:
                failed = True
            else:
                (folder / "success").touch(exist_ok=False)
        receipt = wire.Receipt(
            ticket=job, state="failed" if failed else "complete", checksum=wire.pack(root / "work")
        )
        wire.save(root / "finished.json", receipt)


def start(ticket: wire.Ticket, incoming: BinaryIO) -> wire.Receipt:
    """Claim one ticket and detach its supervisor for the SSH endpoint or portable local API."""
    root = wire.directory("worker", ticket.run_id, create=True)
    with io.user_write(root), (root / "active").open("xb") as lock:
        portable_files.lock(lock.fileno())
        wire.unpack(incoming, root / "work", ticket.payload)
        wire.save(root / "ticket.json", ticket)
        subprocess.Popen(  # noqa: S603 - trusted interpreter, fixed supervisor
            [
                runtime.python(),
                "-I",
                "-c",
                "from chemrefine.remote_worker import supervise; supervise()",
            ],
            cwd=root,
            pass_fds=(lock.fileno(),),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    return wire.Receipt(ticket=ticket, state="running")


def poll(root: Path) -> wire.Receipt:
    """Read the local or SSH worker receipt. An unlocked unfinished worker is unknown."""
    ticket = wire.load(root / "ticket.json", wire.Ticket)
    with (root / "active").open("rb") as lock:
        try:
            portable_files.lock(lock.fileno(), exclusive=False, blocking=False)
        except BlockingIOError:
            return wire.Receipt(ticket=ticket, state="running")
        if not io.absent(root / "finished.json"):
            return wire.load(root / "finished.json", wire.Receipt)
    return wire.Receipt(ticket=ticket, state="unknown")


def serve() -> None:
    """Handle one versioned request over standard streams without accepting shell code."""
    runtime.require_execution()
    if socket.gethostname().lower().split(".")[0].startswith(("g2-l-", "ganymede2")):
        raise ConfigError("Use Remote Slurm on Ganymede login hosts.")
    os.umask(0o077)
    incoming, outgoing = sys.stdin.buffer, sys.stdout.buffer
    request = wire.read(incoming, wire.Request)
    if request.version != __version__:
        raise ConfigError("Install matching ChemRefine versions on both hosts.")
    if request.start is not None:
        if request.run_id != request.start.run_id:
            raise ConfigError("Conflicting SSH submission IDs.")
        receipt = start(request.start, incoming)
    else:
        root = wire.directory("worker", request.run_id)
        receipt = poll(root)
    outgoing.write(wire.line(receipt))
    if receipt.checksum is not None:
        wire.pack(wire.directory("worker", request.run_id) / "work", outgoing)


if __name__ == "__main__":
    serve()
