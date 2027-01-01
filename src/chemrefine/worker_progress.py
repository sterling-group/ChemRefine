"""Private, credential-free worker installation journals and live desktop progress."""

from __future__ import annotations

import json
import secrets
import threading
import time
from collections.abc import Callable
from typing import Any

from chemrefine import __version__, io, paths, portable_files
from chemrefine.errors import ConfigError, WriteRefusedError

DEFAULT_MINUTES = 60
MESSAGES = {
    "starting": "Checking the bundled worker",
    "detecting": "Detecting remote Python and Linux compatibility",
    "downloading": "Checking desktop cache and downloading verified wheels",
    "downloaded": "Verified download",
    "cached": "Verified cached wheel",
    "sending": "Sending the worker over SSH",
    "runtime": "Remote Python selected",
    "received": "Remote host verified wheel",
    "validated": "Transfer verified",
    "environment": "Creating the private Python environment",
    "installing": "Installing dependencies",
    "resolving": "Resolving packages on the host",
    "unpacking": "Writing packages to the private environment",
    "checking": "Checking dependency consistency",
    "verifying": "Checking worker version and imports",
    "preview": "Resolving dependencies without installing engines",
    "compatible": "Dependencies resolved. No worker was installed.",
    "reusing": "Verifying the existing worker",
    "ready": "Remote installation verified",
    "heartbeat": "Remote setup active",
    "child_exit": "Installer subprocess exit",
    "failure": "Remote setup error",
    "complete": "Worker verified. No job was submitted.",
    "failed": "Setup stopped",
}
ERRORS = {
    40: "Worker or dependency integrity check failed.",
    41: "Use Python 3.11-3.14 with venv and ensurepip. On G2 check the miniconda module.",
    42: "The worker or log folder is linked, shared or not owned by the SSH user.",
    43: "Existing worker is incomplete or different. Inspect it before proceeding.",
    44: "Existing worker lacks the selected engine. Choose a prepared Python environment.",
    45: "Dependency installation failed. Check the log stage and the selected package source.",
    46: "Dependency, worker version or engine import verification failed.",
    47: "Time limit reached creating the environment.",
    48: "Time limit reached installing dependencies. Review the source and time limit.",
    49: "Time limit reached during final verification.",
    50: "Storage or quota exhausted. Check free space and inode limits.",
    51: "The remote Python or platform changed. Recheck the host before setup.",
    52: "Package download failed. Check network and TLS access or use offline setup.",
    53: "Permission denied or read-only storage on the remote host.",
    54: "No compatible binary distribution on the selected index for this Python or platform.",
    55: "Remote filesystem or process error. Inspect the last recorded stage.",
    56: "Dependency conflict. Try separate environments or choose compatible packages.",
    57: "Dependency check failed. Check the remote Python, pip and package source.",
    58: "No compatible binary distribution for one or more engines on this Python version.",
}


class Journal:
    """Record only controlled stage names and numbers. Never write child output to disk."""

    def __init__(
        self,
        name: str,
        extra: str,
        mode: str,
        minutes: int,
        notify: Callable[[str], None] | None = None,
    ) -> None:
        self.attempt = secrets.token_hex(12)
        self.name = name
        self.layout = ""
        self.worker = ""
        self.extra = extra
        self.mode = mode
        self.minutes = minutes
        self._start = time.monotonic()
        self._notify = notify
        self._events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._message = ""
        self._reason = ""
        self._state = "running"
        self._path = paths.state_home() / "worker-setup" / (self.attempt + ".json")
        portable_files.mkdir_private(self._path.parent, parents=True, exist_ok=True)
        self.emit("starting")

    def _seconds(self) -> int:
        """Monotonic elapsed time, including local transfer and verification."""
        return int(time.monotonic() - self._start)

    def emit(self, stage: str, current: int = 0, total: int = 0) -> None:
        """Mirror each safe stage atomically, including progress before a disconnect."""
        text = MESSAGES[stage]
        if stage == "failed":
            text = self._reason
        elif stage == "complete" and self.layout == "check":
            text = MESSAGES["compatible"]
        elif stage == "runtime":
            text = f"Remote Python 3.{current} · {total} minute limit"
        elif total:
            text += f" · {current}/{total}"
        elif current:
            text += f" · {current}"
        with self._lock:
            elapsed = self._seconds()
            if stage != "heartbeat":
                self._message = text
            self._events.append(
                {
                    "seconds": elapsed,
                    "stage": stage,
                    "message": text,
                    "current": current,
                    "total": total,
                }
            )
            record = {
                "version": __version__,
                "attempt": self.attempt,
                "mode": self.mode,
                "extra": self.extra,
                "timeout_minutes": self.minutes,
                "events": self._events,
            }
            with io.user_write(self._path):
                io.atomic_write(self._path, json.dumps(record).encode(), mode=0o600)
        if self._notify:
            self._notify(f"{elapsed}s · {text}")

    def end(self, error: str) -> None:
        """Record the public failure category without any raw diagnostics."""
        self._reason = error
        try:
            self.emit("failed" if error else "complete")
        except (OSError, WriteRefusedError):
            error = error or "Could not save the setup log. Check the worker before retrying."
        with self._lock:
            self._state = "failed" if error else "complete"
            self._message = error or self._message

    def snapshot(self) -> dict[str, Any]:
        """Publish one read-only snapshot to the authenticated desktop."""
        with self._lock:
            return {
                "attempt": self.attempt,
                "name": self.name,
                "state": self._state,
                "elapsed": self._seconds()
                if self._state == "running"
                else self._events[-1]["seconds"],
                "events": self._events.copy(),
                "message": self._message,
                "log": str(self._path),
                "mode": self.mode,
                "extra": self.extra,
                "timeout_minutes": self.minutes,
            }


def failure(code: int) -> ConfigError:
    """Translate only known codes. Never attach captured output to exceptions."""
    return ConfigError(
        ERRORS.get(code, "Unexpected installer exit. Check the last recorded stage.")
    )
