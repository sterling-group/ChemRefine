"""A reproducible five-point H + H2 study, with no arbitrary solver or input path."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import itertools
import json
import math
import os
import secrets
import signal
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from chemrefine import io, runtime, workflows
from chemrefine.catalog_models import digest
from chemrefine.engines import chemrefine_home
from chemrefine.errors import ConfigError
from chemrefine.gui import session_store
from chemrefine.quantities import HARTREE_TO_KJMOL

Row = dict[str, Any]
_DATA = Path(__file__).resolve().parents[1] / "data"
_EXPECTED = "030208b39c80bd6b63934042299cea2f1118fa95fcf08c59518a8261cf8eedfb"
_CASES = {"doublet": 0.75, "cation_singlet": 0.0, "cation_triplet": 2.0}
_SLOT = threading.Lock()


def inputs() -> tuple[Row, dict[str, str]]:
    """Exercise only the exact reviewed files in the installed collection."""
    example = json.loads((_DATA / "transfer-example.json").read_bytes())
    matches = [x["id"] for x in workflows.search() if x.get("revision") == example["revision"]]
    if len(matches) != 1:
        raise ConfigError("The hydrogen workflow revision is unavailable.")
    files = workflows.files(matches[0])
    if digest(files) != _EXPECTED or example["digest"] != _EXPECTED:
        raise ConfigError("The packaged hydrogen study changed. Repair the installation.")
    return example, files


def analyze(frames: list[Row], origin: str, run_id: str) -> Row:
    """Keep original frame order even when the summary is energy-sorted."""
    example, files = inputs()
    if len(frames) != 5:
        raise ConfigError("The study requires five complete observations.")
    lines = files["seed.xyz"].splitlines()
    output: list[Row] = []
    for i, frame in enumerate(frames):
        coords = [list(map(float, line.split()[1:4])) for line in lines[i * 5 + 2 : i * 5 + 5]]
        expected = [math.dist(a, b) for a, b in itertools.pairwise(coords)]
        if len(frame["distances_A"]) != 2 or any(
            abs(x - y) > 1e-5 or not math.isfinite(y)
            for x, y in zip(expected, frame["distances_A"], strict=True)
        ):
            raise ConfigError("Frame positions do not match the ordered input.")
        row = {"positions": coords, "symbols": ["H"] * 3, "distances": expected, "index": i}
        for key, target in _CASES.items():
            entry = frame[key]
            if not math.isfinite(entry["energy"]) or not math.isclose(
                entry["spin_square"], target, abs_tol=1e-5
            ):
                raise ConfigError("Spin or energy checks failed for one electronic state.")
            occ = entry["occupations"]
            if (
                len(occ) != 3
                or any(not -1.0e-5 <= x <= 2.00001 for x in occ)
                or not math.isclose(sum(occ), 3 if key == "doublet" else 2, abs_tol=1e-5)
            ):
                raise ConfigError("Inconsistent active-space occupations.")
            row[key] = {
                **entry,
                "delta": (entry["energy"] - frames[0][key]["energy"]) * HARTREE_TO_KJMOL,
            }
        output.append(row)
    barrier = output[2]["doublet"]["delta"]
    return {
        "frames": output,
        "origin": origin,
        "id": run_id,
        "revision": example["revision"],
        "digest": _EXPECTED,
        "doi": example["doi"],
        "method": example["method"],
        "barrier": barrier,
        "literature": 71.66,
        "deviation": barrier - 71.66,
        "symmetry_error": max(
            abs(output[i]["doublet"]["delta"] - output[4 - i]["doublet"]["delta"]) for i in (0, 1)
        ),
    }


def result(key: str) -> Row:
    """Read a supplied reference or one complete local study."""
    if key == "example":
        return analyze(inputs()[0]["frames"], "Recorded local reference", key)
    return analyze(session_store.read("transfer", key)["frames"], "Local calculation", key)


def _read_results(root: Path) -> list[Row]:
    """Verify both the driver tables and the scientific report at each geometry."""
    with (root / "steps.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 5 or {r["Conformer"] for r in rows} != {str(i) for i in range(5)}:
        raise ConfigError("Missing or duplicate structures in the completed study.")
    frames = []
    for i in range(5):
        data = json.loads((root / "step1_pino" / str(i) / "pino.json").read_bytes())
        row = next(r for r in rows if int(r["Conformer"]) == i)
        if (
            row["Step"] != "1"
            or row["Energy type"] != "electronic"
            or not math.isclose(
                data["doublet"]["energy"], float(row["Energy (Hartree)"]), abs_tol=1e-8
            )
        ):
            raise ConfigError("The driver and electronic energies disagree.")
        frames.append(data)
    return frames


class Session:
    """A one-use desktop review and a bounded, local-only child process."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.approval = ""
        self.expires = 0.0
        self.cancelled = threading.Event()
        self.closed = False
        self.thread: threading.Thread | None = None
        self.info: Row = {"state": "idle"}

    def running(self) -> bool:
        """Block installation during a calculation."""
        with self.lock:
            return bool(self.info["state"] == "running")

    def close(self) -> None:
        """Stop only our isolated local calculation on window close."""
        with self.lock:
            self.cancelled.set()
            self.closed = True
            thread = self.thread
        if thread:
            thread.join(4)

    def request(self, action: str, body: Row) -> Row:
        """Review and launch only the immutable local study. No implicit resume."""
        with self.lock:
            if action == "status" and not body:
                return self.info.copy()
            if (
                action == "cancel"
                and self.running()
                and body == {"id": self.info["id"], "confirm": True}
            ):
                self.cancelled.set()
                return self.info.copy()
            if self.closed or self.running():
                raise ConfigError("Wait for the current study to finish.")
            if action == "review" and not body:
                runtime.require_execution()
                inputs()
                self.approval = secrets.token_hex(32)
                self.expires = time.monotonic() + 300
                return {
                    "approval": self.approval,
                    "digest": _EXPECTED,
                    "frames": 5,
                    "cores": 4,
                    "seconds": 300,
                }
            if (
                action != "run"
                or not self.approval
                or time.monotonic() >= self.expires
                or body.get("confirm") is not True
                or body != {"confirm": True, "approval": self.approval}
            ):
                raise ConfigError("Review and confirm this exact CPU study first.")
            if not _SLOT.acquire(blocking=False):
                raise ConfigError("A transfer study is already running.")
            self.approval = ""
            self.cancelled.clear()
            self.info = {"state": "running", "id": session_store.new_id(), "points": 0}
            self.thread = threading.Thread(target=self._solve, daemon=True, name="transfer-study")
            try:
                self.thread.start()
            except RuntimeError:
                self.info = {"state": "failed"}
                _SLOT.release()
                raise
            return self.info.copy()

    def _solve(self) -> None:
        """Start the reviewed child in its own directory and retain only completed data."""
        key = self.info["id"]
        try:
            with (
                io.user_write(Path(tempfile.gettempdir())),
                tempfile.TemporaryDirectory(prefix="chemrefine-transfer-") as tmp,
            ):
                home = Path(tmp).resolve()
                folder = home / "study"
                workflows.write_study(inputs()[1], folder)
                interpreter = runtime.python()
                env = {
                    "HOME": str(home),
                    "PATH": os.defpath,
                    "CHEMREFINE_PYTHON": interpreter,
                    "CHEMREFINE_HOME": str(chemrefine_home().resolve()),
                    "TMPDIR": str(home),
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "CUDA_VISIBLE_DEVICES": "",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "LANG": "en_US.UTF-8",
                }
                deadline = time.monotonic() + 300
                with subprocess.Popen(  # noqa: S603 - pinned local input and trusted runtime
                    [
                        interpreter,
                        "-IB",
                        "-m",
                        "chemrefine",
                        "run",
                        "input.yaml",
                        "--compute",
                        "here",
                    ],
                    cwd=folder,
                    env=env,
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                ) as proc:
                    try:
                        while proc.poll() is None:
                            if self.cancelled.wait(0.25) or time.monotonic() > deadline:
                                raise ConfigError("Local study cancelled or timed out.")
                            with self.lock:
                                self.info["points"] = sum(
                                    io.file_there(
                                        folder / "outputs/step1_pino" / str(i) / "pino.json"
                                    )
                                    for i in range(5)
                                )
                    finally:
                        if proc.poll() is None:
                            with contextlib.suppress(ProcessLookupError):
                                os.killpg(proc.pid, signal.SIGTERM)
                            try:
                                proc.wait(3)
                            except subprocess.TimeoutExpired:
                                os.killpg(proc.pid, signal.SIGKILL)
                    if proc.returncode or self.cancelled.is_set():
                        raise ConfigError(
                            "The local study did not finish. Verify the required engine in Tools."
                        )
                frames = _read_results(folder / "outputs")
                data = analyze(frames, "Local calculation", key)
                session_store.store(
                    "transfer", key, {"frames": frames}, {"barrier": data["barrier"]}
                )
            status = {"state": "complete", "id": key, "points": 5}
        except Exception:
            status = {
                "state": "cancelled" if self.cancelled.is_set() else "failed",
                "id": key,
                "error": "Calculation stopped. Check the CPU engine, local storage and time limit.",
            }
        finally:
            _SLOT.release()
        with self.lock:
            self.info = status


def source_hash(text: str) -> str:
    """Fingerprint uploads without including host paths in exports."""
    return hashlib.sha256(text.encode()).hexdigest()
