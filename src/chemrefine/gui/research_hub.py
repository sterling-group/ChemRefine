"""Authenticated, desktop-only entry points for cross-workspace research."""

from __future__ import annotations

import shutil
from typing import Any

from flask import Blueprint, current_app
from pydantic import ValidationError

from chemrefine import io, paths
from chemrefine.catalog_models import canonical
from chemrefine.errors import ConfigError
from chemrefine.gui import (
    campaigns,
    consult,
    discovery,
    evidence_checks,
    investigations,
    jobs,
    session_store,
    sketch,
    visuals,
)

routes = Blueprint("hub", __name__, url_prefix="/api/hub")
Row = dict[str, Any]


def _review(body: Row) -> Row:
    """Resolve archived evidence and avoid exposing any file location in a project export."""
    p = investigations.read(body["id"])
    if p["version"] != body["version"]:
        raise ConfigError("Refresh before export.")
    records = [
        session_store.read("campaign", c["id"])
        for c in session_store.listing("campaign", None)
        if c.get("project") == p["id"]
    ]
    document = {"schema": "chemrefine.investigation/1", "project": p, "calculations": records}
    token = sketch.sign("project-export", document)
    if body.get("action") == "save":
        if body.get("confirm") is not True or body["approval"] != token:
            raise ConfigError("Research changed. Review again before exporting.")
        lines = [
            p["name"],
            p["manuscript"],
            "Record index",
            *(e["id"] + " · " + e["label"] for e in p["entries"]),
        ]
        return visuals.save_capture(
            body["folder"], "research", document, {"md": "\n\n".join(lines).encode()}
        )
    return {"approval": token, "count": len(records), "bytes": len(canonical(document))}


@routes.post("/project", defaults={"kind": "project"})
@routes.post("/export", defaults={"kind": "export"})
@routes.post("/campaign", defaults={"kind": "campaign"})
@routes.post("/discovery", defaults={"kind": "discovery"})
@routes.post("/audit", defaults={"kind": "audit"})
@routes.post("/assistant", defaults={"kind": "assistant"})
@routes.post("/receipts", defaults={"kind": "receipts"})
def handle(kind: str) -> Row:
    """Accept no arbitrary commands, output paths or worker credentials."""
    body = visuals.desktop_body(24 * 1024**2)
    try:
        if kind == "project":
            return investigations.projects(body)
        if kind == "export":
            return _review(body)
        if kind == "campaign":
            session: campaigns.Session = current_app.extensions["campaign_jobs"]
            return session.request(body)
        if kind == "discovery":
            return discovery.design(body)
        if kind == "audit":
            if body == {"history": True}:
                return evidence_checks.history()
            return evidence_checks.check(body)
        if kind == "assistant":
            if body.get("action") in ("send", "status", "response"):
                return consult.bridge(body)
            return consult.advise(body)
        if kind == "receipts":
            info = jobs.overview()
            disk = shutil.disk_usage(
                paths.state_home()
                if io.dir_there(paths.state_home())
                else paths.state_home().parent
            )
            return {
                "free": disk.free,
                "total": disk.total,
                "jobs": [
                    {
                        k: r[k]
                        for k in (
                            "key",
                            "state",
                            "kind",
                            "job_id",
                            "run_id",
                            "partition",
                            "count",
                            "attention",
                            "created",
                            "active",
                        )
                        if k in r
                    }
                    for r in info["rows"][:100]
                ],
            }
        raise ConfigError("Choose a project operation.")
    except (
        KeyError,
        TypeError,
        OverflowError,
        RecursionError,
        AttributeError,
        IndexError,
        ValueError,
        ValidationError,
    ) as exc:
        raise ConfigError(
            "Check the study inputs, selected structure and numerical values."
        ) from exc
    except OSError as exc:
        raise ConfigError("Check the private study storage and available space.") from exc
