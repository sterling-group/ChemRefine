"""Persistent desktop projects and indexed, molecule-linked research observations."""

from __future__ import annotations

import time
from typing import Any

from pydantic import Field

from chemrefine import remote_wire as wire
from chemrefine.catalog import Catalog, default_root
from chemrefine.catalog_models import canonical, digest
from chemrefine.errors import ConfigError
from chemrefine.gui import jobs, session_store, sketch, study_analysis, transfer_study

Row = dict[str, Any]
_KIND = "investigation"


class Capture(wire.Record):
    """An inert, labelled artifact. Numerical claims are re-resolved when possible."""

    label: str = Field(min_length=1, max_length=140)
    kind: str = Field(min_length=1, max_length=48)
    data: Row


def clean_evidence(data: Any, depth: int = 0) -> Any:
    """Strip private execution state from every nested snapshot and refuse prototype keys."""
    if depth > 32:
        raise ConfigError("Simplify the selected records.")
    if isinstance(data, list):
        return [clean_evidence(v, depth + 1) for v in data]
    if isinstance(data, dict):
        if any(k in data for k in ("__proto__", "constructor", "prototype")):
            raise ConfigError("Invalid record.")
        omit = {
            "confirm",
            "folder",
            "approval",
            "coordination_approval",
            "hints",
            "token",
            "credentials",
            "api_key",
            "path",
            "password",
            "secret",
            "command",
            "headers",
            "environment",
            "review",
        }
        return {k: clean_evidence(v, depth + 1) for k, v in data.items() if k.lower() not in omit}
    return data


def _title(name: str) -> str:
    """Store user labels as plain text, never as filenames."""
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 100 or not name.isprintable():
        raise ConfigError("Use 1 to 100 visible characters for this name.")
    return name.strip()


def _store(p: Row) -> Row:
    """Publish a full revision and a small index for the start screen."""
    p["version"] += 1
    p["modified"] = int(time.time())
    session_store.store(
        _KIND,
        p["id"],
        p,
        {
            "name": p["name"],
            "version": p["version"],
            "count": len(p["entries"]),
            "molecules": len(p["structures"]),
        },
    )
    return p


def read(key: str) -> Row:
    """Return the exact persisted snapshot for internal scheduling or analysis."""
    return session_store.read(_KIND, key)


def _structure(p: Row, raw: Row) -> str:
    """Track the full directed electronic and geometry identity separately from the title."""
    graph = sketch.Graph.model_validate_json(canonical(raw["graph"]))
    bare = graph.model_dump(mode="json", exclude_none=True, exclude={"hints"})
    identifier = digest(bare)
    if not any(s["id"] == identifier for s in p["structures"]):
        if len(p["structures"]) >= 512:
            raise ConfigError("A project holds up to 512 structures.")
        label = _title(raw["label"])
        p["structures"].append(
            {
                "id": identifier,
                "label": label,
                "graph": bare,
                "layout": raw.get("layout"),
                "atoms": len(graph.symbols),
                "charge": sum(graph.charges or []),
            }
        )
    return identifier


def _record(card: Capture) -> tuple[Row, str]:
    """Distinguish original engine evidence, catalogue references and user assertions."""
    source = card.data
    if card.kind == "transfer":
        return transfer_study.result(source["id"]), "recorded"
    if card.kind == "archive":
        sel = study_analysis.Selection.model_validate(source)
        run, step = sel.resolve(Catalog(default_root()).get)
        return {
            "revision": run.revision,
            "step": step.number,
            "method": step.algorithm,
            "basis": step.basis,
            "operation": step.operation,
            "engine": step.engine,
            "frames": len(step.observations),
            "fingerprint": step.fingerprint,
        }, "archive"
    if card.kind == "receipt":
        row = next((r for r in jobs.overview()["rows"] if r["key"] == source["key"]), None)
        if row is None:
            raise ConfigError("Open Jobs and refresh the selected receipt.")
        return {
            k: row[k]
            for k in (
                "key",
                "kind",
                "run_id",
                "state",
                "job_id",
                "partition",
                "count",
                "created",
                "digest",
            )
            if k in row
        }, "receipt"
    if card.kind == "campaign":
        result = session_store.read("campaign", source["id"])
        return {
            "id": result["id"],
            "title": result["title"],
            "project": result["project"],
        }, "campaign"
    return clean_evidence(source), "snapshot"


def _capture(p: Row, body: Row) -> None:
    """Append distinct records to an existing molecule or the project-wide collection."""
    link = body.get("structure", "")
    if body.get("new"):
        link = _structure(p, body["new"])
        p["last_structure"] = link
    if link and not any(s["id"] == link for s in p["structures"]):
        raise ConfigError("Select a project structure.")
    items = body.get("items", [])
    if len(items) > 16 or (not items and not body.get("new")):
        raise ConfigError("Capture one structure or 1-16 records.")
    for x in items:
        card = Capture.model_validate(x)
        data, source = _record(card)
        if card.kind == "campaign" and p["id"] != data["project"]:
            raise ConfigError("Campaign belongs to another study.")
        if len(canonical(data)) > 10 * 1024**2:
            raise ConfigError("Reduce this capture to 10 MiB.")
        item = {
            "label": card.label,
            "kind": card.kind,
            "structure": link,
            "data": data,
            "source": source,
        }
        identity = digest(item)
        if not any(e["id"] == identity for e in p["entries"]):
            p["entries"].insert(0, {**item, "id": identity, "saved": int(time.time())})
    if len(p["entries"]) > 1024:
        raise ConfigError("Export this project and start a new one.")


def projects(body: Row) -> Row:
    """Validate optimistic edits inside the same OS lock, keeping one previous revision."""
    op = body["action"]
    if op == "list":
        return {"items": session_store.listing(_KIND)}
    if op == "open":
        return read(body["id"])
    with session_store.draft_edit(_KIND):
        if op == "new":
            return _store(
                {
                    "id": session_store.new_id(),
                    "name": _title(body["name"]),
                    "version": 0,
                    "entries": [],
                    "structures": [],
                    "manuscript": "",
                    "created": int(time.time()),
                }
            )
        p = read(body["id"])
        if p["version"] != body["version"]:
            raise ConfigError("Project changed. Refresh before editing.")
        if op == "capture":
            _capture(p, body)
        elif op == "edit":
            p["name"] = _title(body["name"])
            text = body["manuscript"]
            if not isinstance(text, str) or len(text) > 100000:
                raise ConfigError("Limit notes to 100,000 characters.")
            p["manuscript"] = text
        elif op == "unlink" and body.get("confirm") is True:
            p["entries"] = [e for e in p["entries"] if e["id"] != body["entry"]]
        elif op == "recover" and body.get("confirm") is True:
            snapshot = session_store.read(_KIND, p["id"], previous=True)
            snapshot["id"] = session_store.new_id()
            snapshot["name"] = snapshot["name"][:86] + " · recovered"
            snapshot["version"] = 0
            return _store(snapshot)
        else:
            raise ConfigError("Unsupported project request.")
        return _store(p)
