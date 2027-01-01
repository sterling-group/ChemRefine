"""Track a detached GUI driver while it verifies IBM access before taking the run lock."""

from __future__ import annotations

import socket
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from chemrefine import agent_tools, ids
from chemrefine.errors import RunLockError

if TYPE_CHECKING:
    from flask import Flask

    from chemrefine.config import Config


@dataclass
class _Driver:
    """The latest local launch in one output tree, identified by its unique log."""

    log_name: str
    process: subprocess.Popen[bytes]
    saw_lock: bool = False


class DriverTracker:
    """Augment this GUI's filesystem status only for its own reviewed launches."""

    def __init__(self, app: Flask) -> None:
        """Keep each GUI session independent, including its process handles."""
        self._lock = threading.Lock()
        self._drivers: dict[Path, _Driver] = {}
        app.extensions.setdefault("chemrefine_status", []).append(self)

    def launch(self, config: Config, action: str, argv: list[str]) -> dict[str, Any]:
        """Reserve the output tree across the lock-free gap between spawn and preflight."""
        directory = ids.agent_runs_dir(config.output_dir).resolve()

        def started(process: subprocess.Popen[bytes], log: Path) -> None:
            """Reap the detached child even if the user closes their browser tab."""
            self._drivers[directory] = _Driver(log.name, process)
            threading.Thread(target=process.wait, daemon=True).start()

        with self._lock:
            previous = self._drivers.get(directory)
            if previous and previous.process.poll() is None:
                raise RunLockError(f"A hardware driver is already active for {config.output_dir}.")
            return agent_tools.launch_driver(config, action, argv, on_start=started)

    def __call__(self, report: dict[str, Any]) -> None:
        """Poll the exact process, without masking a different driver or a damaged lock."""
        if not report["log"]:
            return
        path = Path(report["log"])
        with self._lock:
            driver = self._drivers.get(path.parent.resolve())
            if not driver or driver.log_name != path.name:
                return
            process = driver.process
            code = process.poll()
            if report["running"]:
                holder = report["holder"]
                if (
                    code is not None
                    or not holder
                    or holder["pid"] != process.pid
                    or holder["host"] != socket.gethostname()
                ):
                    return
                driver.saw_lock = True
            if code is None:
                phase = "running" if driver.saw_lock else "starting"
            else:
                phase = "finished" if code == 0 else "failed"
            report["running"] = code is None
            report["driver"] = {"pid": process.pid, "phase": phase, "exit_code": code}
