"""Optional Slurm array execution for a reviewed study. This module never submits jobs."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

from flask import Flask

from chemrefine import io, portable_files
from chemrefine.catalog_models import canonical, digest
from chemrefine.errors import ConfigError
from chemrefine.gui import campaigns, visuals

Row = dict[str, Any]


def chains(batch: Row) -> list[list[int]]:
    """Parallelize independent seeds while keeping each optimization before its energy."""
    groups: list[list[int]] = []
    for idx, s in enumerate(batch["stages"]):
        if s["index"] != idx:
            raise ConfigError("Campaign ordering changed.")
        if s["depends"] is None:
            groups.append([idx])
        elif groups and groups[-1][-1] == s["depends"]:
            groups[-1].append(idx)
        else:
            raise ConfigError("The dependency is outside this local chain.")
    return groups


def bundle(batch: Row, folder: str) -> Row:
    """Generate an input-bound script for a user-controlled, CPU-preempt allocation."""
    groups = chains(batch)
    seconds = batch["seconds"] // len(groups)
    if seconds < 10:
        raise ConfigError("Allocate at least ten seconds per array member.")
    token = digest(batch)
    script = f"""#!/bin/bash
#SBATCH --partition=cpu-preempt
#SBATCH --array=0-{len(groups) - 1}%{min(8, len(groups))}
#SBATCH --requeue
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time={seconds // 60 + 2}
#SBATCH --output=experiment-%A-%a.log
set -eu
umask 077
exec python3 -IB -m chemrefine.gui.batch_array {token}
"""
    return visuals.save_capture(folder, "experiment", batch, {"sbatch": script.encode()})


def _load(path: Path) -> Row:
    """Open only a regular, bounded record inside this allocation's work directory."""
    if path.resolve() != path or not 0 < path.stat().st_size <= 16 * 1024**2:
        raise ConfigError("Check the batch input size and path.")
    with io.readonly_fd(path) as fd, os.fdopen(os.dup(fd), "rb") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ConfigError("Expected an object.")
    return obj


def _publish(path: Path, receipt: Row) -> None:
    """Atomically replace the last complete stage checkpoint."""
    with io.user_write(path):
        io.atomic_write(path, canonical({"record": receipt, "digest": digest(receipt)}), mode=0o600)


def verify(batch: Row, receipt: Row, job: str | None = None) -> Row:
    """Match checksums, assignment identity and dependencies. This is not a signature."""
    data: Row = receipt["record"]
    if (
        set(receipt) != {"record", "digest"}
        or set(data) != {"assignment", "job", "index", "results", "issued"}
        or type(data["issued"]) not in (int, float)
        or not 0 < data["issued"] <= time.time() + 60
        or receipt["digest"] != digest(data)
        or data["assignment"] != digest(batch)
        or not re.fullmatch(r"[0-9]+", data["job"])
        or (job and job != data["job"])
    ):
        raise ConfigError("Checkpoint does not match this assignment or scheduler job.")
    groups = chains(batch)
    n = data["index"]
    stages = data["results"]
    if type(n) is not int or not 0 <= n < len(groups) or len(stages) != len(groups[n]):
        raise ConfigError("Invalid array index or stage count.")
    complete = True
    for idx, result in zip(groups[n], stages, strict=True):
        if (
            type(result["index"]) is not int
            or result["index"] != idx
            or result["state"]
            not in (
                "planned",
                "complete",
                "inspect",
                "failed",
            )
        ):
            raise ConfigError("The checkpoint has an unexpected stage.")
        if result["state"] == "planned":
            if set(result) != {"index", "state"}:
                raise ConfigError("An unstarted stage contains output.")
        elif (
            set(result) - {"index"} != campaigns.RESULT_FIELDS
            or not re.fullmatch(r"[a-f0-9]{64}", result["input"])
            or not isinstance(result["error"], str)
            or not isinstance(result["report"], dict)
        ):
            raise ConfigError("Unrecognized result fields.")
        if result["state"] != "planned" and not complete:
            raise ConfigError("This result depends on an unfinished stage.")
        complete = result["state"] == "complete"
        if complete:
            campaigns.validate_observation(batch["stages"][idx], result)
    return data


def allocate(root: Path, token: str) -> None:
    """On an actual requeue, restore only this job's completed and verified stages."""
    job = os.environ.get("SLURM_ARRAY_JOB_ID", "")
    task = os.environ.get("SLURM_ARRAY_TASK_ID", "")
    if (
        not re.fullmatch("[0-9]{1,18}", job)
        or not re.fullmatch("[0-9]{1,3}", task)
        or os.environ.get("SLURM_JOB_PARTITION") != "cpu-preempt"
        or int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) < 2
    ):
        raise ConfigError("Use the reviewed CPU-preempt array allocation.")
    batch = _load(root / "experiment.json")
    if digest(batch) != token:
        raise ConfigError("Review the changed batch before running it.")
    groups = chains(batch)
    index = int(task)
    if index >= len(groups):
        raise ConfigError("Array member outside this campaign.")
    # One allocation owns every member, even when array elements start out of order.
    claim = root / "allocation.json"
    with portable_files.directory_lock(root, exclusive=True):
        if io.absent(claim):
            _publish(claim, {"assignment": token, "job": job})
        elif _load(claim).get("record") != {"assignment": token, "job": job}:
            raise ConfigError("Another allocation owns this experiment.")
    path = root / f"stage-{index}.json"
    stage_ids = groups[index]
    with io.user_write(path):
        fd = portable_files.open_private(root / f"stage-{index}.lock")
    try:
        portable_files.lock(fd, blocking=False)
        if not io.absent(path):
            data = verify(batch, _load(path), job)
            if data["index"] != index:
                raise ConfigError("Mismatched recovery member.")
        else:
            data = {
                "index": index,
                "job": job,
                "assignment": token,
                "issued": time.time(),
                "results": [{"index": i, "state": "planned"} for i in stage_ids],
            }
            _publish(path, data)
        # Wall time while waiting for reallocation also uses the granted member budget.
        deadline = (
            time.monotonic()
            + batch["seconds"] // len(groups)
            - max(0, time.time() - data["issued"])
        )
        app = Flask("chemrefine-allocation")
        app.extensions["catalog_review_key"] = os.urandom(32)
        runner = campaigns.Session(app)
        current = deepcopy(batch)
        current["reuse"] = False
        try:
            with app.app_context():
                for i, result in zip(stage_ids, data["results"], strict=True):
                    s = current["stages"][i]
                    s.update({k: v for k, v in result.items() if k in campaigns.RESULT_FIELDS})
                    if s["state"] == "complete":
                        continue
                    if s["state"] != "planned" or time.monotonic() >= deadline:
                        raise ConfigError("Review this unfinished case and its remaining budget.")
                    runner.solve_stage(current, s, deadline)
                    if s["state"] == "paused":
                        raise ConfigError("Array time budget exhausted.")
                    result.update({k: v for k, v in s.items() if k in campaigns.RESULT_FIELDS})
                    _publish(path, data)
                    if s["state"] != "complete":
                        raise ConfigError("Inspect the stage diagnostics.")
        finally:
            runner.close()
    finally:
        os.close(fd)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Use the reviewed batch script.")
    allocate(Path.cwd(), sys.argv[1])
