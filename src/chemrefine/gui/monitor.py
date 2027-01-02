"""Local desktop observations. Never launch, reconcile or modify a calculation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from pathlib import Path
from typing import Any

from flask import Blueprint, Response, current_app, request
from pydantic import Field, ValidationError

from chemrefine import cache, compute, execution_history, ids, io, pipeline, remote_wire
from chemrefine.config import Config, StepConfig, load_config
from chemrefine.errors import ConfigError
from chemrefine.gui.monitor_trace import monitor_format, trace
from chemrefine.state import FailureKind, FailureRecord

routes = Blueprint("monitor", __name__, url_prefix="/api/monitor")
Row = dict[str, Any]
_SID = r"(?:[0-9]+(?:-[0-9]+)*|train)"
_TAIL = 2 * 1024**2
_MAX_STRUCTURES = 250
_MAX_ROWS = 50
_DIAGNOSIS = (
    (
        "storage",
        r"no space left on device|disk quota exceeded",
        "Storage exhausted",
        "Check space and quota on both output and scratch volumes. Preserve existing results.",
    ),
    (
        "gpu-memory",
        r"(?:CUDA|GPU) (?:error: )?out of memory|CUBLAS_STATUS_ALLOC_FAILED",
        "GPU memory exhausted",
        "Review device memory, system size and competing GPU processes.",
    ),
    (
        "memory",
        r"oom[-_ ]?kill|(?<!gpu )(?<!cuda )(?<!cuda error: )out of memory|"
        r"memoryerror|cannot allocate memory",
        "Host memory exhausted",
        "Review memory per task and process count before choosing a larger limit.",
    ),
    (
        "preemption",
        r"preempted|due to preemption",
        "Scheduler preemption",
        "Check the original allocation for requeue or remaining tasks before resuming.",
    ),
    (
        "walltime",
        r"due to time limit|walltime (?:limit|exceeded)|time limit exceeded",
        "Wall time expired",
        "Review the original job and request sufficient time for the unfinished work.",
    ),
    (
        "scf",
        r"scf (?:not converged|failed to converge|did not converge|convergence failure)|"
        r"expected a finite energy from a converged scf",
        "SCF failed to converge",
        "Check charge, multiplicity, initial guess and SCF settings.",
    ),
    (
        "optimization",
        r"optimization did not converge|BFGS did not converge|"
        r"final atomic gradient exceeds|optimization has run out of",
        "Geometry optimization failed",
        "Check the last complete geometry, constraints and optimization limits.",
    ),
    (
        "license",
        r"licen[cs]e (?:checkout failed|not found|has expired)|unable to check out.*licen[cs]e",
        "License unavailable",
        "Verify the installation and license on the execution host.",
    ),
    (
        "dependency",
        r"ModuleNotFoundError|command not found|error while loading shared libraries",
        "Required software unavailable",
        "Check the engine installation and interpreter on the execution host.",
    ),
)

_ADVICE = {
    FailureKind.NOT_CONVERGED: "Review the last geometry and numerical settings before retrying.",
    FailureKind.MISSING_OUTPUT: "Check job status and output transfer before retrying.",
    FailureKind.UNPARSEABLE: "Inspect the output for truncation or unsupported engine output.",
    FailureKind.UNREADABLE: "Restore access to the original files before attempting recovery.",
    FailureKind.NOT_TERMINATED_NORMALLY: "Check the engine exit status and scheduler limits.",
    FailureKind.UNRESOLVED_NMS: "Check imaginary modes and the requested stationary point.",
    FailureKind.UNPROMOTED_NMS: "Verify the winning displacement and promotion before recovery.",
    FailureKind.FAILED: "Inspect this structure and its input before retrying.",
}


class _Request(remote_wire.Record):
    """Only saved workflow and canonical selectors, never artifact paths or commands."""

    config_path: str = Field(min_length=1, max_length=4096, pattern=r"^[^\x00-\x1f]+$")
    step: int | None = Field(default=None, ge=1)
    structure_id: str | None = Field(
        default=None, pattern=r"^[0-9]+(-[0-9]+)*$|^train$", max_length=128
    )


def _read(path: Path, limit: int, *, tail: bool = False) -> tuple[str, float | None, bool]:
    """Read a single bounded regular file. Ignore records still being written."""
    try:
        with io.readonly_fd(path) as fd:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ConfigError("Select regular, unlinked calculation artifacts.")
            size = info.st_size
            if size > limit and not tail:
                return "", info.st_mtime, True
            if size > limit:
                os.lseek(fd, size - limit, os.SEEK_SET)
            with os.fdopen(fd, "rb", closefd=False) as stream:
                data = stream.read(min(size, limit))
            incomplete = size > limit or len(data) != min(size, limit)
            if size > limit:
                data = data.partition(b"\n")[2]
            if tail and data and not data.endswith(b"\n"):
                complete = data.rfind(b"\n") + 1
                data = data[:complete]
                incomplete = True
            return data.decode("utf-8", errors="replace"), info.st_mtime, incomplete
    except FileNotFoundError:
        return "", None, False
    except OSError:
        raise ConfigError("Check permissions and file types in the calculation folder.") from None


def _sources(cfg: Config, step: StepConfig) -> list[str]:
    """Keep the dropdown inside the configuration's own canonical step tree."""
    folder = cfg.step_dir(step)
    if folder.resolve() != cfg.output_dir.resolve() / folder.name:
        raise ConfigError("A linked step directory cannot be monitored.")
    return [
        p.name
        for p, is_dir in io.tree_entries(folder)
        if is_dir and len(p.name) <= 128 and re.fullmatch(_SID, p.name)
    ]


def _measure(folder: Path, step: StepConfig, sid: str | None) -> tuple[Row, str]:
    """A tail is provisional, including where only a subset of files has arrived."""
    mtimes = []
    partial = False
    if sid is None:
        return {"updated": None, **trace(step.engine, "")}, ""
    if (folder / sid).resolve() != folder.resolve() / sid:
        raise ConfigError("A linked structure directory cannot be monitored.")

    def read(path: Path, limit: int = _TAIL, *, tail: bool = True) -> str:
        nonlocal partial
        text, mtime, cut = _read(path, limit, tail=tail)
        partial |= cut
        if mtime is not None:
            mtimes.append(mtime)
        return text

    def file(ext: str) -> Path:
        return ids.structure_artifact_path(folder, step.step, sid, ext)

    seed = read(ids.input_geometry_path(folder, step.step, sid), 256 * 1024)
    log = read(file("runlog"))
    error = read(file("err"), 128 * 1024)
    script = monitor_format(step.engine) == "script"
    output = log if script else read(file("out"))
    footer = read(file("json"), tail=False) if script else ""
    report = trace(step.engine, output, seed, footer)
    report["partial"] |= partial
    report["updated"] = max(mtimes, default=None)
    if report["partial"]:
        report["notes"].append("Showing recent complete records. Some measurements may be missing.")
    return report, "\n".join([error, output[-65536:], log[-65536:]])


def _failures(folder: Path) -> list[FailureRecord]:
    """Use the canonical failure format without ever following a linked ledger."""
    raw, mtime, cut = _read(cache.failed_jobs_path(folder), _TAIL)
    if mtime is None:
        return []
    if not cut:
        try:
            records = json.loads(raw)
            if isinstance(records, list) and all(isinstance(r, dict) for r in records):
                return [FailureRecord.from_json(r) for r in records]
        except (KeyError, TypeError, ValueError, RecursionError):
            pass
    raise ConfigError(
        "Failure ledger is incomplete, invalid or too large. Check execution history."
    )


def _issues(ledger: list[FailureRecord], step: int, sid: str | None, log: str) -> list[Row]:
    """Return fixed diagnostic wording, never arbitrary error text or executable advice."""
    entries = []
    for code, pattern, message, advice in _DIAGNOSIS:
        if re.search(pattern, log, re.I):
            entries.append(
                {
                    "code": code,
                    "message": message,
                    "advice": advice,
                    "step": step,
                    "structure_id": sid,
                }
            )
    for record in ledger:
        if (
            not isinstance(record.structure_id, str)
            or len(record.structure_id) > 128
            or not re.fullmatch(_SID, record.structure_id)
        ):
            raise ConfigError("Invalid failure ledger structure ID.")
        entries.append(
            {
                "code": record.kind.name.lower(),
                "message": record.kind.value,
                "advice": _ADVICE[record.kind],
                "step": step,
                "structure_id": record.structure_id,
            }
        )
        if len(entries) >= _MAX_ROWS:
            break
    return entries


def _recovery(
    run: Row,
    running: bool,
    pending: bool,
    changed: bool,
    step: StepConfig,
    failures: list[FailureRecord],
) -> Row:
    """Advice for the existing reviewed launch path. No new authority to resubmit."""
    action = None
    target = None
    if running or run.get("status") in ("running", "unknown"):
        reason = "A driver may still be active. Monitor the existing run."
    elif pending:
        reason = "Inspect unresolved submissions on the original host before any retry."
    elif changed:
        reason = "The saved workflow differs from the recorded run. Review its identity first."
    elif not run:
        reason = "No execution receipt. Confirm the original host and run before recovery."
    elif any(f.kind in {FailureKind.UNREADABLE, FailureKind.UNPROMOTED_NMS} for f in failures):
        reason = "Inspect the original files and restore access or promotion before recovery."
    elif failures and step.leaves_failures_pending:
        action = "rerun-errors"
        target = step.step
        reason = "Review retrying the pending failures in this step, then continuing the workflow."
    elif run["status"] in ("interrupted", "failed"):
        action = "resume"
        reason = "Inspect interrupted work and review a cache-aware resume before submission."
    elif failures:
        reason = "This step's failure policy has already resolved these failures."
    else:
        reason = "No unresolved execution requires recovery."
    return {"action": action, "reason": reason, "target": target}


def _inspect(req: _Request) -> Row:
    """Join the newest execution receipt with read-only traces for one selected structure."""
    cfg = load_config(io.expand_user_path(req.config_path))
    snapshot = execution_history.history(cfg, limit=1)
    run: Row = {}
    if snapshot["runs"]:
        snapshot = execution_history.history(cfg, run_id=snapshot["runs"][0]["run_id"])
        run = snapshot["runs"][0]
    pending = snapshot["pending"]
    attempts = run.get("attempts", [])
    active = pipeline.lock_status(cfg.output_dir).held
    changed = bool(
        run and run["config_sha256"] != hashlib.sha256(cfg.model_dump_json().encode()).hexdigest()
    )
    steps: list[Row] = []
    selected = None
    options = []
    cut = False
    preferred = req.step or (attempts[-1]["step"] if attempts and not changed else None)
    for step in cfg.steps:
        sources = _sources(cfg, step)
        cut |= len(sources) > _MAX_STRUCTURES
        steps.append(
            {"step": step.step, "engine": step.engine, "structures": sources[:_MAX_STRUCTURES]}
        )
        if preferred == step.step or (preferred is None and (selected is None or sources)):
            selected = step
            options = sources
    if selected is None:
        raise ConfigError("Choose a step in this workflow.")
    sid = req.structure_id
    if sid is None and options:
        sid = options[0]
        for attempt in reversed(attempts):
            if attempt["step"] == selected.step and attempt["tasks"]:
                current = attempt["tasks"][0]["structure_id"]
                if current in options:
                    sid = current
                break
    if sid is not None and sid not in options:
        raise ConfigError("Choose an available structure in this step.")
    folder = cfg.step_dir(selected)
    if ids.cache_dir(folder).resolve() != folder.resolve() / ids.cache_dir(folder).name:
        raise ConfigError("Inspect the step cache location before recovery.")
    failures = _failures(folder)
    report, log = _measure(folder, selected, sid)
    issues = _issues(failures, selected.step, sid, log)
    if changed:
        report["notes"].append("Workflow settings differ from the last execution receipt.")
    if cut or len(failures) > len(issues):
        report["notes"].append("Large inventories are abbreviated.")
    if sid and sid not in steps[selected.step - 1]["structures"]:
        steps[selected.step - 1]["structures"][-1] = sid
    if not report["updated"]:
        report["notes"].append("Waiting for visible engine output in this structure folder.")
    if pending:
        report["notes"].append("Execution history contains unresolved submissions.")
    all_attempts = {a["attempt_id"]: a for a in [*attempts, *pending]}
    return {
        **report,
        "running": active,
        "changed": changed,
        "run_id": run.get("run_id"),
        "state": run.get("status", "untracked" if active or options else "not-started"),
        "steps": steps,
        "step": selected.step,
        "structure_id": sid,
        "engine": selected.engine,
        "attempts": [
            {k: a[k] for k in ("attempt_id", "job_id", "state", "step", "local")}
            for a in list(all_attempts.values())[-_MAX_ROWS:]
        ],
        "issues": issues,
        "recovery": _recovery(run, active, bool(pending), changed, selected, failures),
    }


@routes.post("/inspect")
def inspect() -> Response:
    """Inspect one local workflow without contacting a provider or launching any action."""
    from flask import jsonify

    if (
        not current_app.config["CHEMREFINE_DESKTOP"]
        or request.remote_addr != "127.0.0.1"
        or not request.host.startswith("127.0.0.1:")
        or request.origin != f"http://{request.host}"
        or request.mimetype != "application/json"
        or request.args
        or not 0 < (request.content_length or 0) <= 8192
    ):
        raise ConfigError("Open the monitor in a local ChemRefine desktop session.")
    try:
        req = _Request.model_validate(compute.decode_object(request.get_data(cache=False)))
        return jsonify(_inspect(req))
    except ValidationError:
        raise ConfigError("Select a saved configuration and valid step and structure.") from None
    except (OSError, RuntimeError, ValueError, OverflowError, TypeError, KeyError):
        raise ConfigError(
            "Cannot validate local monitoring files. Check the workflow and its history."
        ) from None
