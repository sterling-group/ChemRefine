"""Private, desktop-only study planning and analysis. There is no scheduler access."""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import os
import re
import secrets
import stat
from typing import Any

from flask import Blueprint, current_app, request
from pydantic import Field

from chemrefine import compute, io, paths, portable_files, workflows
from chemrefine import remote_wire as wire
from chemrefine.catalog import Catalog, default_root
from chemrefine.catalog_models import canonical
from chemrefine.errors import ConfigError
from chemrefine.gui import study_analysis as analysis
from chemrefine.gui import study_grid as grid

routes = Blueprint("studies", __name__, url_prefix="/api/studies")
Row = dict[str, Any]
_NOTE_BYTES = 65536


class _Note(analysis.Selection):
    """Append one private note to a revision and step."""

    title: analysis.Name
    text: str = Field(max_length=8192)
    citation: str = Field(max_length=2048)


class _Entry(_Note):
    """A note carries a UTC timestamp assigned locally."""

    date: str = Field(max_length=40)


class _Write(wire.Record):
    """Confirm a specific server-reviewed request. Raw bytes are never accepted."""

    approval: wire.Digest
    folder: str = Field(min_length=1, max_length=4096)
    spec: dict[str, Any]


def _notes(ref: analysis.Selection, new: _Note | None = None) -> list[Row]:
    """Confine append-only notes to a verified catalog revision in private user storage."""
    ref.resolve(Catalog(default_root()).get)
    root = paths.data_home() / "study-notes"
    if new is None and io.absent(root):
        return []
    with io.user_write(root):
        portable_files.mkdir_private(root, parents=True, exist_ok=True)
        with portable_files.directory_lock(root, exclusive=True):
            prefix = f"{ref.revision}-{ref.step}-"
            notes = []
            for path, _ in io.entries(root):
                if not re.fullmatch(prefix + r"[a-f0-9]{20}\.json", path.name):
                    continue
                if not portable_files.is_private(path):
                    raise ConfigError("Check the privacy of the notebook files.")
                with io.readonly_fd(path) as fd:
                    info = os.fstat(fd)
                    if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= _NOTE_BYTES:
                        raise ConfigError("Invalid notebook entry.")
                    with os.fdopen(fd, "rb", closefd=False) as stream:
                        item = _Entry.model_validate_json(stream.read(info.st_size))
                if (item.revision, item.step) != (ref.revision, ref.step):
                    raise ConfigError("Mismatched notebook identity.")
                notes.append(item.model_dump())
            if new is not None:
                if not new.title.strip() or not (new.text.strip() or new.citation.strip()):
                    raise ConfigError("Include a title and note or citation.")
                entry = _Entry(date=dt.datetime.now(dt.UTC).isoformat(), **new.model_dump())
                if len(canonical(entry.model_dump())) > _NOTE_BYTES:
                    raise ConfigError("Shorten this entry.")
                grid.save_file(
                    root / (prefix + secrets.token_hex(10) + ".json"), canonical(entry.model_dump())
                )
                notes.append(entry.model_dump())
    return sorted(notes, key=lambda row: row["date"], reverse=True)


def _support(spec: analysis.Selection) -> dict[str, bytes]:
    """Gather archive evidence and its private annotations in one snapshot."""
    return analysis.supporting(spec, _notes(spec))


def _sign(label: str, data: Row) -> str:
    """Tie explicit saves to this GUI session, destination and exact payload."""
    return hmac.digest(
        current_app.extensions["catalog_review_key"], canonical([label, data]), "sha256"
    ).hex()


def _review(op: str, body: Row) -> Row:
    """Recompute the entire plan before creation. Existing files cannot be substituted."""
    writing = op in ("create", "export")
    req = _Write.model_validate(body) if writing else None
    if req:
        raw, folder = req.spec, req.folder
    else:
        if (
            set(body) != {"spec", "folder"}
            or not isinstance(body["folder"], str)
            or not 1 <= len(body["folder"]) <= 4096
        ):
            raise ConfigError("Choose a destination folder.")
        raw, folder = body["spec"], body["folder"]
    if op in ("preview", "create"):
        report, cases = grid.grid(grid.Sweep.model_validate(raw))
        key = _sign("sweep", {"spec": raw, "folder": folder, "report": report})
        if req is None:
            return {"summary": report, "approval": key}
        if not hmac.compare_digest(req.approval, key):
            raise ConfigError("The grid or destination changed. Review it again.")
        return grid.materialize(folder, report, cases)
    output = _support(analysis.Selection.model_validate(raw))
    report = {
        "files": list(output),
        "bytes": sum(len(v) for v in output.values()),
        "methods": output["methods.txt"].decode(),
    }
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in output.items()}
    key = _sign("supporting", {"spec": raw, "folder": folder, "hashes": hashes})
    if req is None:
        return {"summary": report, "approval": key}
    if not hmac.compare_digest(req.approval, key):
        raise ConfigError("The archive, notes or destination changed. Review again.")
    dest = grid.destination(folder, "support")
    for name, content in output.items():
        grid.save_file(dest / name, content)
    return {"folder": str(dest), "files": list(output)}


@routes.post("/example", defaults={"action": "example"})
@routes.post("/preview", defaults={"action": "preview"})
@routes.post("/create", defaults={"action": "create"})
@routes.post("/support", defaults={"action": "support"})
@routes.post("/export", defaults={"action": "export"})
@routes.post("/benchmark", defaults={"action": "benchmark"})
@routes.post("/cluster", defaults={"action": "cluster"})
@routes.post("/notes", defaults={"action": "notes"})
@routes.post("/append", defaults={"action": "append"})
def studies(action: str) -> Row:
    """Accept bounded, authenticated, same-origin desktop requests only."""
    if (
        not current_app.config["CHEMREFINE_DESKTOP"]
        or request.remote_addr != "127.0.0.1"
        or not request.host.startswith("127.0.0.1:")
        or request.origin != f"http://{request.host}"
        or request.mimetype != "application/json"
        or request.args
        or not 0 < (request.content_length or 0) <= 2 * 1024**2
    ):
        raise ConfigError("Use the local ChemRefine desktop to work with studies.")
    body = compute.decode_object(request.get_data(cache=False))
    if action in ("create", "export", "append") and body.pop("confirm", None) is not True:
        raise ConfigError("Confirm this specific write first.")
    try:
        if action == "example" and not body:
            data = workflows.water_inputs()
            return {"xyz": data["step1.xyz"]}
        if action in ("preview", "create", "support", "export"):
            return _review(action, body)
        if action == "benchmark":
            return analysis.benchmark(analysis.Benchmark.model_validate(body))
        if action == "cluster":
            return analysis.cluster(analysis.Conformers.model_validate(body))
        if action == "notes":
            return {"notes": _notes(analysis.Selection.model_validate(body))}
        if action == "append":
            note = _Note.model_validate(body)
            return {
                "notes": _notes(analysis.Selection(revision=note.revision, step=note.step), note)
            }
    except (ValueError, TypeError, OverflowError, OSError):
        raise ConfigError("Check the study inputs, selections and local notebook.") from None
    raise ConfigError("Unknown study action.")
