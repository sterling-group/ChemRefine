"""A reviewed local experiment graph with durable, independently checkpointed observations."""

from __future__ import annotations

import contextlib
import math
import secrets
import threading
import time
from copy import deepcopy
from typing import Any, Literal

from flask import Flask
from pydantic import Field

from chemrefine import paths, portable_files
from chemrefine import remote_wire as wire
from chemrefine.catalog_models import canonical, digest
from chemrefine.errors import ChemRefineError, ConfigError
from chemrefine.gui import (
    coordination,
    electronic,
    electronic_jobs,
    investigations,
    session_store,
    sketch,
)
from chemrefine.quantities import HARTREE_TO_KJMOL

Row = dict[str, Any]
_KIND = "campaign"
_TERMINAL = ("complete", "reused")
_LIMIT = 128
RESULT_FIELDS = frozenset(
    {"state", "error", "energy", "positions", "report", "input", "version", "ao_count"}
)


def validate_observation(source: Row, result: Row) -> None:
    """Verify dimensional consistency of imported observations. The user verifies origin."""
    n = len(source["config"]["graph"]["symbols"])
    if (
        not math.isfinite(result["energy"])
        or result["energy"] != result["report"]["energy"]
        or result["report"]["eligible"] is not True
        or result["report"]["converged"] is not True
        or result["report"]["multiplicity"] != source["spin"]
        or len(result["positions"]) != n
        or any(
            len(p) != 3 or any(not math.isfinite(x) or abs(x) > 1e4 for x in p)
            for p in result["positions"]
        )
    ):
        raise ConfigError("Inconsistent energy, geometry or spin in a returned observation.")


def _collect(data: Row) -> Row:
    """Update an exported campaign only from its own matching, non-regressing receipts."""
    import json

    from chemrefine.gui import batch_array

    if data.get("confirm") is not True or not 1 <= len(data["records"]) <= 128:
        raise ConfigError("Confirm the sources of the returned array files.")
    with session_store.draft_edit(_KIND):
        batch = session_store.read(_KIND, data["id"])
        if not batch.get("remote"):
            raise ConfigError("Select a previously exported array.")
        original = batch["remote"]
        for text in data["records"]:
            receipt = batch_array.verify(original, json.loads(text), batch.get("job"))
            batch["job"] = receipt["job"]
            for row in receipt["results"]:
                s = batch["stages"][row["index"]]
                if s["state"] == "complete" and any(row.get(k) != s.get(k) for k in RESULT_FIELDS):
                    raise ConfigError("An imported stage conflicts with a completed checkpoint.")
                if row["state"] != "planned":
                    s.update({k: v for k, v in row.items() if k in RESULT_FIELDS})
        batch["state"] = (
            "complete" if all(s["state"] == "complete" for s in batch["stages"]) else "partial"
        )
        _write(batch)
        return {"id": batch["id"]}


class Seed(wire.Record):
    """One physical geometry with explicit bonds and a selected spin multiplicity."""

    label: str = Field(min_length=1, max_length=100)
    graph: sketch.Graph
    layout: coordination.Layout | None = None
    spin: int = Field(ge=1, le=21)


class Program(wire.Record):
    """A finite local job plan with fixed methods, geometry choices and wall budget."""

    title: str = Field(min_length=1, max_length=80)
    project: str = Field(pattern=r"^[a-f0-9]{24}$")
    seeds: list[Seed] = Field(min_length=1, max_length=_LIMIT)
    method: Literal["HF", "PBE", "B3LYP", "PBE0"]
    basis: Literal["STO-3G", "def2-SVP", "def2-TZVP"]
    relax: bool
    steps: int = Field(ge=1, le=100)
    seconds: int = Field(ge=10, le=86400)
    conformers: int = Field(ge=1, le=24, default=1)
    reuse: bool = True


def _sample(seed: Seed, n: int) -> list[Row]:
    """Sample acyclic side-chain torsions while leaving rings and metal-donor axes fixed."""
    raw = seed.graph.model_dump(mode="json", exclude_none=True, exclude={"hints"})
    poses = [raw]
    if n == 1:
        return poses
    from rdkit import Chem
    from rdkit.Chem import Lipinski, rdMolTransforms

    mol = sketch.build(seed.graph, [])
    if not sketch.valid(mol, []):
        raise ConfigError("Conformer sampling requires valid valences.")
    fixed = {i for i, s in enumerate(seed.graph.symbols) if sketch.is_metal(s)}
    fixed.update(a.GetIdx() for i in tuple(fixed) for a in mol.GetAtomWithIdx(i).GetNeighbors())
    rotors = []
    for a, b in mol.GetSubstructMatches(Lipinski.RotatableBondSmarts):
        if a in fixed or b in fixed:
            continue
        left = [v.GetIdx() for v in mol.GetAtomWithIdx(a).GetNeighbors() if v.GetIdx() != b]
        right = [v.GetIdx() for v in mol.GetAtomWithIdx(b).GetNeighbors() if v.GetIdx() != a]
        if left and right:
            rotors.append((left[0], a, b, right[0]))
    if not rotors:
        return poses
    coords = raw["positions"]

    def key(xyz: list[list[float]]) -> str:
        """Reject duplicate geometries in the same atom order, up to rigid motion."""
        return digest([round(math.dist(x, y), 3) for i, x in enumerate(xyz) for y in xyz[:i]])

    seen = {key(coords)}
    for i in range(1, 4 * n + 1):
        other = Chem.Mol(mol)
        r = rotors[(i - 1) % len(rotors)]
        angle = 60 * (1 + (i - 1) // len(rotors) % 5)
        conf = other.GetConformer()
        rdMolTransforms.SetDihedralDeg(conf, *r, rdMolTransforms.GetDihedralDeg(conf, *r) + angle)
        xyz = conf.GetPositions().tolist()
        if any(math.dist(xyz[j], coords[j]) > 1e-5 for j in fixed):
            continue
        if any(
            math.dist(x, y) < min(1.05, 0.8 * math.dist(coords[j], coords[k]))
            for j, x in enumerate(xyz)
            for k, y in enumerate(xyz[:j])
        ):
            continue
        identity = key(xyz)
        if identity in seen:
            continue
        seen.add(identity)
        poses.append({**raw, "positions": xyz})
        if len(poses) >= n:
            break
    return poses


def build(program: Program) -> Row:
    """Prepare dependencies and estimate resource bounds without running any worker."""
    investigations.read(program.project)
    if len(program.seeds) * program.conformers * (1 + int(program.relax)) > _LIMIT:
        raise ConfigError(
            "Limit a reviewed batch to 128 stages including spin and conformer variants."
        )
    stages: list[Row] = []
    seen: dict[str, int] = {}
    for item in program.seeds:
        if len(item.graph.symbols) > 120:
            raise ConfigError("Use at most 120 atoms per local calculation.")
        for i, g in enumerate(_sample(item, program.conformers), 1):
            g["multiplicity"] = item.spin
            raw = {
                "mode": "states",
                "basis": program.basis,
                "method": program.method,
                "graph": g,
                "layout": item.layout.model_dump(mode="json") if item.layout else None,
                "multiplicities": [item.spin],
                "max_steps": program.steps,
            }
            parent = None
            for relax in [True, False] if program.relax else [False]:
                config = {**raw, "relax": relax}
                spec, source = electronic.campaign_input(config)
                identity = digest({"spec": spec, "parent": parent})
                if identity in seen:
                    parent = seen[identity]
                    continue
                idx = len(stages)
                seen[identity] = idx
                stages.append(
                    {
                        "index": idx,
                        "label": item.label,
                        "pose": i,
                        "formula": source["formula"],
                        "family": digest(
                            {
                                key: value
                                for key, value in g.items()
                                if key not in {"positions", "multiplicity"}
                            }
                        ),
                        "spin": item.spin,
                        "operation": "Relax" if relax else "Energy",
                        "depends": parent,
                        "config": config,
                        "state": "planned",
                        "error": "",
                        "energy": None,
                        "attempts": 0,
                    }
                )
                parent = idx
    return {
        "project": program.project,
        "title": program.title,
        "seconds": program.seconds,
        "reuse": program.reuse,
        "method": program.method,
        "basis": program.basis,
        "stages": stages,
        "id": session_store.new_id(),
        "state": "review",
        "cores": 2,
        "created": int(time.time()),
        "elapsed": 0.0,
        "estimated_points": sum(program.steps + 1 if s["config"]["relax"] else 1 for s in stages),
        "max_atoms": max(len(s["config"]["graph"]["symbols"]) for s in stages),
    }


def _write(batch: Row) -> None:
    """Keep an immutable source per stage and publish progress after each transition."""
    fields = ("title", "state", "project", "created", "elapsed", "basis", "method")
    session_store.store(_KIND, batch["id"], batch, {k: batch[k] for k in fields})


def _resolve(batch: Row, stage: Row) -> Row:
    """Accept an optimized parent only after all convergence and spin diagnostics pass."""
    raw: Row = deepcopy(stage["config"])
    if stage["depends"] is not None:
        parent = batch["stages"][stage["depends"]]
        if parent["state"] not in _TERMINAL:
            raise ConfigError("Waiting for an eligible optimized parent.")
        raw["graph"]["positions"] = parent["positions"]
    return raw


def _public(batch: Row) -> Row:
    """Return a compact status, never session approvals or the launch command."""
    minima: dict[str, float] = {}
    rows = []
    for row in batch["stages"]:
        if row["state"] in _TERMINAL and row["operation"] == "Energy":
            key = row["family"]
            minima[key] = min(minima.get(key, math.inf), row["energy"])
    for row in batch["stages"]:
        detail = {k: v for k, v in row.items() if k != "config"}
        if row["state"] in _TERMINAL and row["operation"] == "Energy":
            detail["relative"] = (row["energy"] - minima[row["family"]]) * HARTREE_TO_KJMOL
        rows.append(detail)
    return {
        **{k: v for k, v in batch.items() if k != "remote"},
        "array": bool(batch.get("remote")),
        "stages": rows,
    }


def _gate() -> int:
    """Hold a nonblocking machine-local execution fence across desktop processes."""
    from chemrefine import io

    folder = paths.state_home() / "desktop-records-v1" / "execution"
    with io.user_write(folder):
        portable_files.mkdir_private(folder, parents=True, exist_ok=True)
        fd = portable_files.open_private(folder / "worker.lock")
        try:
            portable_files.lock(fd, blocking=False)
        except OSError as exc:
            import os

            os.close(fd)
            raise ConfigError("Another desktop is processing a local campaign.") from exc
    return fd


def _apply(stage: Row, record: Row, *, cached: bool) -> None:
    """Retain warnings and withhold questionable structures from descendant jobs."""
    evidence = record["analysis"]["ranking"][0]
    row = record["rows"][0]
    stage.update(
        state=("reused" if cached else "complete") if evidence["eligible"] else "inspect",
        energy=evidence["energy"],
        positions=row["positions"],
        report=evidence,
        error=" · ".join(evidence["warnings"]),
    )


class Session:
    """One live bounded batch per desktop with a single-use, short-lived review."""

    def __init__(self, app: Flask) -> None:
        self.app = app
        self.lock = threading.RLock()
        self.worker = electronic_jobs.Session()
        self.pending: tuple[str, float, Row, str] | None = None
        self.thread: threading.Thread | None = None
        self.stop = threading.Event()
        self.active = ""
        self.closed = False
        self.issue = ""

    def running(self) -> bool:
        """Fence desktop updates until a campaign drains."""
        return bool(self.active)

    def close(self) -> None:
        """Stop only this session's child, leaving finished checks on disk."""
        with self.lock:
            self.stop.set()
            self.closed = True
            self.pending = None
            t = self.thread
        self.worker.close()
        if t:
            t.join(4)

    def request(self, data: Row) -> Row:
        """Review, start or inspect an exact campaign with no implicit cloud dispatch."""
        op = data["action"]
        if op == "collect":
            return _collect(data)
        if op == "list":
            return {
                "items": [
                    r
                    for r in session_store.listing(_KIND, None)
                    if r.get("project") == data["project"]
                ]
            }
        if op in {"status", "record"}:
            batch = session_store.read(_KIND, data["id"])
            if op == "record":
                stage = batch["stages"][data["index"]]
                return {
                    "config": stage["config"],
                    "positions": stage.get("positions"),
                    "source": stage.get("input"),
                }
            return {
                **_public(batch),
                "active": self.active == batch["id"],
                "warning": self.issue if not self.active else "",
            }
        with self.lock:
            if (
                op == "pause"
                and data == {"action": "pause", "id": self.active, "confirm": True}
                and self.active
            ):
                self.stop.set()
                return {"stopping": True}
            if self.closed or self.running():
                raise ConfigError("Wait for the active campaign to stop.")
            if op in ("review", "resume"):
                if op == "review":
                    batch = build(Program.model_validate_json(canonical(data["plan"])))
                    prior = ""
                else:
                    batch = session_store.read(_KIND, data["id"])
                    if batch.get("remote"):
                        raise ConfigError("Reconcile the existing array. Do not relaunch locally.")
                    prior = digest(batch)
                    if batch["state"] == "complete":
                        raise ConfigError("This campaign already completed.")
                    for s in batch["stages"]:
                        if s["state"] not in _TERMINAL:
                            for key in RESULT_FIELDS:
                                s.pop(key, None)
                            s.update(state="planned", error="", energy=None)
                token = secrets.token_hex(32)
                self.pending = (token, time.monotonic() + 300, batch, prior)
                return {**_public(batch), "approval": token, "retry": bool(prior)}
            if op == "bundle" and self.pending:
                from chemrefine.gui import batch_array

                token, expires, batch, prior = self.pending
                if (
                    prior
                    or expires <= time.monotonic()
                    or data.get("approval") != token
                    or data.get("confirm") is not True
                ):
                    raise ConfigError("Review a new batch before exporting.")
                self.pending = None
                exported = deepcopy(batch)
                exported.update(state="preparing export", remote=batch)
                _write(exported)
                result = batch_array.bundle(batch, data["folder"])
                exported["state"] = "exported"
                _write(exported)
                return {**result, "id": batch["id"]}
            if op == "start" and self.pending:
                token, expires, batch, prior = self.pending
                if (
                    expires <= time.monotonic()
                    or data != {"action": "start", "approval": token, "confirm": True}
                    or data["confirm"] is not True
                ):
                    raise ConfigError("Confirm the current campaign review within five minutes.")
                self.pending = None
                fd = _gate()
                try:
                    if prior and prior != digest(session_store.read(_KIND, batch["id"])):
                        raise ConfigError("This campaign has advanced. Review again.")
                    self.stop.clear()
                    self.issue = ""
                    batch["state"] = "running"
                    _write(batch)
                    self.active = batch["id"]
                    self.thread = threading.Thread(
                        target=self._run,
                        args=(self.app, batch, fd),
                        daemon=True,
                    )
                    self.thread.start()
                except BaseException:
                    import os

                    self.active = ""
                    os.close(fd)
                    raise
                return {"id": batch["id"]}
        raise ConfigError("Review this local campaign before starting.")

    def solve_stage(self, batch: Row, stage: Row, deadline: float) -> None:
        """Preflight each case and reuse exact successful numerical inputs across projects."""
        spec, source = electronic.campaign_input(_resolve(batch, stage))
        fingerprint = digest(source)
        review = self.worker.review(spec, fingerprint, source)
        identity = digest(
            {
                "spec": spec,
                "engine": {k: v for k, v in review.items() if k != "approval"},
                "schema": 1,
                "implementation": self.worker.code_digest(),
            }
        )
        stage.update(
            input=identity, ao_count=review.get("ao_count"), version=review["engine_version"]
        )
        if batch["reuse"]:
            with contextlib.suppress(ChemRefineError, OSError):
                past = session_store.read("calculation", identity[:24])
                if past.get("input") == identity and past["analysis"]["ranking"][0]["eligible"]:
                    _apply(stage, past, cached=True)
                    return
        if self.stop.is_set() or time.monotonic() >= deadline:
            stage["state"] = "paused"
            return
        handle = self.worker.start(spec, fingerprint, review["approval"])["id"]
        while True:
            job = self.worker.status(handle)
            if job["phase"] != "running":
                break
            if self.stop.wait(0.35) or time.monotonic() >= deadline:
                job = self.worker.cancel(handle)
                while job["phase"] == "running":
                    time.sleep(0.1)
                    job = self.worker.status(handle)
                if job["phase"] == "complete":
                    break
                stage["state"] = "paused"
                return
        if job["phase"] != "complete":
            raise ConfigError(job.get("error") or "Calculation stopped.")
        result = electronic.campaign_result(self.worker, handle)
        _apply(stage, result, cached=False)
        if stage["state"] == "complete" and batch["reuse"]:
            try:
                session_store.store(
                    "calculation",
                    identity[:24],
                    {"input": identity, **result},
                    {"method": batch["method"]},
                )
            except (ChemRefineError, OSError):
                stage["error"] = "Completed, but the optional shared result cache was unavailable."

    def _run(self, app: Flask, batch: Row, fd: int) -> None:
        """Checkpoint each node. Interrupted calls are never treated as successful results."""
        import os

        start = time.monotonic()
        prior = batch["elapsed"]
        deadline = start + batch["seconds"]
        try:
            with app.app_context():
                for s in batch["stages"]:
                    if self.stop.is_set() or time.monotonic() >= deadline:
                        break
                    if s["state"] in _TERMINAL:
                        continue
                    if (
                        s["depends"] is not None
                        and batch["stages"][s["depends"]]["state"] not in _TERMINAL
                    ):
                        s.update(state="blocked", error="Parent needs review.")
                        continue
                    s.update(state="running", attempts=s["attempts"] + 1)
                    _write(batch)
                    try:
                        self.solve_stage(batch, s, deadline)
                    except (ChemRefineError, OSError, ValueError) as e:
                        s.update(state="failed", error=str(e)[:400])
                    batch["elapsed"] = prior + time.monotonic() - start
                    _write(batch)
                states = {s["state"] for s in batch["stages"]}
                batch["state"] = (
                    "complete"
                    if states <= set(_TERMINAL)
                    else "paused"
                    if states & {"planned", "paused"}
                    else "inspect"
                )
                _write(batch)
        except Exception:
            self.issue = "Campaign interrupted. Inspect the last checkpoint before resuming."
        finally:
            os.close(fd)
            self.active = ""
