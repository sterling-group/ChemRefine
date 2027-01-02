"""Local research views. A recovered draft can never continue an execution."""

from __future__ import annotations

import threading
from typing import Any

from flask import Blueprint, current_app
from pydantic import ValidationError

from chemrefine.catalog_models import canonical, digest
from chemrefine.errors import ConfigError
from chemrefine.gui import (
    catalyst,
    coordination,
    path_analysis,
    session_store,
    sketch,
    transfer_study,
    visuals,
)

routes = Blueprint("research", __name__, url_prefix="/api/research")
Row = dict[str, Any]
_EDIT_LOCK = threading.Lock()
_KEYS = {
    "name",
    "graph",
    "layout",
    "page",
    "pins",
    "tool",
    "measurement",
    "network",
    "screening",
    "orbitals",
    "workflow",
    "paths",
    "studies",
    "paper",
    "view",
    "molecule",
    "label",
    "electronic",
    "lesson",
    "modeling",
    "bonding",
    "mechanism",
    "dynamics",
    "protocol",
    "metalLab",
    "flow",
    "landscape",
    "spectroscopy",
    "atomistic",
    "navigation",
}
_FORBIDDEN = {
    "__proto__",
    "prototype",
    "constructor",
    "secret",
    "token",
    "password",
    "api_key",
    "apikey",
    "credential",
    "approval",
    "confirm",
    "coordination_approval",
    "private_key",
    "command",
    "access_token",
}


def _check(value: Any, depth: int = 0) -> None:
    """Do not persist requests, UI credentials or review capabilities."""
    if depth > 32:
        raise ConfigError("The saved data is nested too deeply.")
    if isinstance(value, list):
        for x in value:
            _check(x, depth + 1)
    if isinstance(value, dict):
        for key, x in value.items():
            if key.lower() in _FORBIDDEN:
                raise ConfigError("Remove private or execution-only fields before saving.")
            _check(x, depth + 1)


def _draft(d: Row, *, resume: bool) -> Row:
    """Validate editable graph and measurements. Recheck coordination in the new process."""
    if (
        not isinstance(d, dict)
        or d.keys() - _KEYS
        or not isinstance(d.get("name"), str)
        or not 0 < len(d["name"].strip()) <= 96
    ):
        raise ConfigError("Name the workspace using 1-96 characters.")
    _check(d)
    if d.get("navigation"):
        from chemrefine.gui import navigation

        d["navigation"] = navigation.tabs(d["navigation"], resume=resume)
    if d.get("flow"):
        from chemrefine.gui import flow

        document = flow.Diagram.model_validate_json(canonical(d["flow"]))
        d["flow"] = document.model_dump(mode="json", exclude={"graph": {"hints"}})
    if d.get("modeling"):
        from chemrefine.gui import modeling

        d["modeling"] = modeling.portable_draft(d["modeling"], resume=resume)
    raw = d.get("graph")
    if raw:
        graph = sketch.Graph.model_validate_json(canonical(raw))
        if graph.hints:
            if resume:
                graph = sketch.reseal(graph, graph.hints.attributes)
            else:
                graph = sketch.portable(graph)
        d.update(graph=graph.model_dump(mode="json"))
        if d.get("layout"):
            layout = coordination.Layout.model_validate_json(canonical(d["layout"]))
            if resume:
                d["inspection"] = catalyst.reinspect(graph, layout)
    pins = d.get("pins", [])
    n = len(raw["symbols"]) if raw else 0
    if (
        not isinstance(pins, list)
        or len(pins) > 8
        or any(
            not 2 <= len(p) <= 4
            or len(set(p)) != len(p)
            or any(type(a) is not int or not 0 <= a < n for a in p)
            for p in pins
        )
    ):
        raise ConfigError("A measurement refers to missing or repeated atoms.")
    return d


def _index() -> Row:
    """Return only safe summaries until the user requests a particular document."""
    return {
        "enabled": session_store.enabled(),
        "drafts": session_store.listing("draft"),
        "runs": session_store.listing("transfer"),
        "history": session_store.listing("electronic"),
    }


def _edit(action: str, body: Row) -> Row:
    """Compare revision on each write so two windows never silently replace one another."""
    if action == "list" and not body:
        return _index()
    if action == "preference" and set(body) == {"enabled"} and type(body["enabled"]) is bool:
        session_store.store("preference", "0" * 24, body, {})
        return _index()
    key = body.get("id")
    if not isinstance(key, str):
        raise ConfigError("Choose a valid session.")
    if action == "save":
        draft = _draft(body["draft"], resume=False)
        if key:
            existing = session_store.read("draft", key)
            if body.get("base") != digest(existing):
                raise ConfigError("This save changed in another window. Save a new copy.")
        else:
            key = session_store.new_id()
        base = digest(draft)
        session_store.store(
            "draft",
            key,
            draft,
            {
                "name": draft["name"],
                "page": draft.get("page"),
                "atoms": len((draft.get("graph") or {}).get("symbols", [])),
                "revision": base,
            },
        )
        return {"id": key, "base": base}
    if action == "restore":
        previous = body.get("previous") is True
        draft = session_store.read("draft", key, previous=previous)
        revision = digest(draft)
        return {
            "id": "" if previous else key,
            "base": revision,
            "draft": _draft(draft, resume=True),
        }
    if (
        action == "delete"
        and body.get("confirm") is True
        and body.get("kind") in ("transfer", "electronic", "draft")
    ):
        if body["kind"] == "draft" and digest(session_store.read("draft", key)) != body.get("base"):
            raise ConfigError("This save changed. Refresh the list before deleting.")
        session_store.forget(body["kind"], key)
        return _index()
    raise ConfigError("Choose a valid local record.")


@routes.post("/list", defaults={"action": "list"})
@routes.post("/preference", defaults={"action": "preference"})
@routes.post("/save", defaults={"action": "save"})
@routes.post("/delete", defaults={"action": "delete"})
@routes.post("/restore", defaults={"action": "restore"})
@routes.post("/path", defaults={"action": "path"})
@routes.post("/transfer", defaults={"action": "transfer"})
@routes.post("/review", defaults={"action": "review"})
@routes.post("/run", defaults={"action": "run"})
@routes.post("/cancel", defaults={"action": "cancel"})
@routes.post("/status", defaults={"action": "status"})
@routes.post("/paper", defaults={"action": "paper"})
@routes.post("/export", defaults={"action": "export"})
def serve(action: str) -> Row:
    """Read a bounded authenticated desktop request before dispatching any operation."""
    body = visuals.desktop_body(
        48 * 1024**2 if action in ("save", "export", "paper") else 10 * 1024**2
    )
    try:
        if action == "path":
            return path_analysis.review(body)
        if action == "transfer":
            return transfer_study.result(body["id"])
        if action in ("run", "status", "review", "cancel"):
            session: transfer_study.Session = current_app.extensions["transfer_study"]
            return session.request(action, body)
        if action in ("paper", "export"):
            from chemrefine.gui import publication

            return publication.prepare(body, save=action == "export")
        if action == "save" or (action == "delete" and body.get("kind") == "draft"):
            with _EDIT_LOCK, session_store.draft_edit():
                return _edit(action, body)
        with _EDIT_LOCK:
            return _edit(action, body)
    except (KeyError, ValueError, TypeError, ValidationError, IndexError, RecursionError) as exc:
        raise ConfigError(
            "This research record is invalid or incomplete. "
            "Check the input or open a previous save."
        ) from exc
    except OSError as exc:
        raise ConfigError(
            "Cannot access local research data. Check permissions and space."
        ) from exc
