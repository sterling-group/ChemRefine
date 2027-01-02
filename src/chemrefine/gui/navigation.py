"""Local desktop palette, molecule tabs and background scientific job notices."""

from __future__ import annotations

import re
from typing import Any

from flask import Blueprint, current_app
from pydantic import ValidationError

from chemrefine.catalog import Catalog, default_root
from chemrefine.catalog_models import canonical
from chemrefine.errors import ChemRefineError, ConfigError
from chemrefine.gui import coordination, session_store, sketch, visuals

Row = dict[str, Any]
routes = Blueprint("navigation", __name__, url_prefix="/api/navigation")


def _thumbnail(document: Row) -> Row | None:
    """Prefer the most recently added structure. Exclude labels and sensitive notes."""
    if not document["structures"]:
        return None
    graph = document["structures"][-1]["graph"]
    n = len(graph["symbols"])
    if not 1 <= n <= 256:
        return None
    return {key: graph[key] for key in ("symbols", "positions", "bonds")}


def search_local(query: str) -> Row:
    """Search local titles and validated record identifiers without provider access."""
    q = query.strip().casefold()
    found: list[Row] = []
    recent: list[Row] = []
    missed = 0
    for row in session_store.listing("investigation", None):
        if not q and len(recent) >= 6:
            break
        if len(found) >= 36:
            break
        try:
            doc = session_store.read("investigation", row["id"])
            name = doc["name"]
            if not q:
                recent.append(
                    {
                        "id": doc["id"],
                        "name": name,
                        "saved": row["saved"],
                        "thumbnail": _thumbnail(doc),
                        "entries": len(doc["entries"]),
                    }
                )
                continue
            for group, items in (
                ("Study", [doc]),
                ("Molecule", doc["structures"]),
                ("Evidence", doc["entries"]),
            ):
                for e in items:
                    title = e.get("label") or name
                    parts = [title, e["id"], e.get("kind", "")]
                    if group == "Molecule":
                        parts.append("".join(e["graph"]["symbols"]))
                    if group == "Evidence":
                        data = e["data"]
                        parts.extend(
                            str(data.get(k, ""))[:400]
                            for k in ("doi", "method", "engine", "revision", "source", "text")
                        )
                    if q in " ".join(parts).casefold():
                        found.append(
                            {
                                "title": title,
                                "group": group,
                                "project": row["id"],
                                "id": e["id"],
                                "detail": name,
                            }
                        )
                        if len(found) >= 36:
                            break
        except (ChemRefineError, KeyError, TypeError, ValueError, OSError):
            missed += 1
    if q:
        catalog = Catalog(default_root())
        if catalog.initialized():
            for run in catalog.search(query, limit=18):
                found.append(
                    {
                        "title": run["label"],
                        "detail": run["revision"][:12],
                        "id": run["revision"],
                        "group": "Archive",
                    }
                )
        for s in session_store.listing("campaign", None):
            if (
                q
                in " ".join(
                    str(s.get(k, "")) for k in ("title", "method", "basis", "id")
                ).casefold()
            ):
                found.append(
                    {
                        "title": s["title"],
                        "detail": s["state"],
                        "id": s["id"],
                        "project": s["project"],
                        "group": "Calculation",
                    }
                )
                if len(found) >= 72:
                    break
    return {"found": found, "recent": recent, "unreadable": missed}


def tabs(data: Row, *, resume: bool) -> Row:
    """Validate limited inactive tabs, discarding old worker handles and session seals."""
    docs = data.get("docs", [])
    if not isinstance(docs, list) or len(docs) > 14:
        raise ConfigError("Keep at most fourteen open tabs.")
    clean = []
    for d in docs:
        if d["type"] == "study":
            if not re.fullmatch(r"[0-9a-f]{24}", d["id"]):
                raise ValueError
            clean.append({"type": "study", "id": d["id"], "name": str(d["name"])[:100]})
            continue
        if d["type"] != "structure" or not re.fullmatch(r"mol[0-9]+", d["id"]):
            raise ValueError
        graph = sketch.Graph.model_validate_json(canonical(d["graph"]))
        if graph.hints:
            graph = (
                sketch.reseal(graph, graph.hints.attributes) if resume else sketch.portable(graph)
            )
        layout = (
            coordination.Layout.model_validate_json(canonical(d["layout"]))
            if d.get("layout")
            else None
        )
        if layout:
            coordination.analysis(graph, layout)
        pins = d.get("pins", [])
        if len(pins) > 8 or any(
            not 2 <= len(p) <= 4
            or len(set(p)) != len(p)
            or any(type(i) is not int or i < 0 or i >= len(graph.symbols) for i in p)
            for p in pins
        ):
            raise ValueError
        clean.append(
            {
                "type": "structure",
                "id": d["id"],
                "name": str(d["name"])[:96],
                "graph": graph.model_dump(mode="json", exclude_none=True),
                "layout": layout.model_dump(mode="json") if layout else None,
                "pins": pins,
            }
        )
    if len({d["id"] for d in clean}) != len(clean):
        raise ValueError
    return {
        "docs": clean,
        "active": data.get("active", "")
        if any(d["id"] == data.get("active") for d in clean)
        else "",
    }


@routes.post("/search")
def search() -> Row:
    """Reject non-desktop requests before reading local project metadata."""
    body = visuals.desktop_body(2048)
    if (
        set(body) != {"query"}
        or not isinstance(body["query"], str)
        or len(body["query"]) > 120
        or any(ord(x) < 32 for x in body["query"])
    ):
        raise ConfigError("Use at most 120 plain query characters.")
    try:
        return search_local(body["query"])
    except (ChemRefineError, ValidationError, KeyError, TypeError, OSError) as exc:
        raise ConfigError("Search could not read one of the local indexes.") from exc


@routes.post("/activity")
def activity() -> Row:
    """Return only local states and identifiers. This never launches or collects jobs."""
    if visuals.desktop_body(256):
        raise ConfigError("Inspect activity without additional parameters.")
    rows = []
    for name, label in [
        ("electronic", "Electronic structure"),
        ("mechanism", "Mechanisms"),
        ("metal_lab", "Metal lab"),
        ("atomistic", "Molecular dynamics"),
    ]:
        for row in current_app.extensions[name + "_jobs"].recent()[:12]:
            rows.append({"page": name, "id": row["id"], "state": row["phase"], "label": label})
    for page, info, label in [
        ("flow", current_app.extensions["flow_jobs"].handle("status", {}), "Workflow canvas"),
        (
            "pathways",
            current_app.extensions["transfer_study"].request("status", {}),
            "Hydrogen study",
        ),
    ]:
        if info.get("id"):
            rows.append({"page": page, "id": info["id"], "state": info["state"], "label": label})
    for entry in session_store.listing("campaign", 20):
        rows.append(
            {"page": "hub", "id": entry["id"], "state": entry["state"], "label": "Study batch"}
        )
    return {"jobs": rows}


@routes.post("/settings")
def preferences() -> Row:
    """Store keyboard mappings and panel dimensions only, independent of browser ports."""
    body = visuals.desktop_body(2048)
    key = "0" * 24
    if not body:
        try:
            body = session_store.read("interface", key)
        except ChemRefineError:
            return {}
        saving = False
    else:
        saving = True
    opts = body.get("shortcuts", {})
    if (
        set(body) != {"shortcuts", "width", "split", "side"}
        or not isinstance(opts, dict)
        or set(opts) != {"search", "dock", "present", "pin", "save", "home"}
        or not all(isinstance(v, str) and re.fullmatch("[A-Y]", v) for v in opts.values())
        or len(set(opts.values())) != len(opts)
        or type(body["width"]) is not int
        or not 300 <= body["width"] <= 580
        or type(body["split"]) is not int
        or not 31 <= body["split"] <= 69
        or body["side"] not in ("left", "right")
    ):
        raise ConfigError("Choose distinct shortcuts and a supported panel size.")
    if saving:
        session_store.store("interface", key, body, {})
    return body
