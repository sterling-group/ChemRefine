"""Desktop orbital series, transition pairs and aligned molecular fields.

Only a private review can launch a calculation. Signed scientific data comes
from a bundled record or the bounded local worker. Browser probes can only
select a sampled field within a server-owned result.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import importlib
import math
import re
import secrets
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from ase.data import atomic_numbers
from flask import Blueprint, current_app
from pydantic import Field, ValidationError

from chemrefine import compute
from chemrefine import remote_wire as wire
from chemrefine.engines.api import ENGINES
from chemrefine.errors import ConfigError
from chemrefine.gui import orbital_data, orbital_run, visuals
from chemrefine.quantities import BOHR_TO_ANGSTROM

routes = Blueprint("orbital_lab", __name__, url_prefix="/api/orbital-lab")
Row = dict[str, Any]
_SERIES = "orbital_lab_series"
_PENDING = "orbital_lab_review"
_MUTEX = threading.RLock()
_EXAMPLES = {"water": "Water · closed shell", "radical": "OH radical · doublet"}
_DATA = Path(__file__).parents[1] / "data"


class _Grid(wire.Record):
    """Only a fixed sampling budget and an optional small singlet transition."""

    grid: int = Field(ge=32, le=64, multiple_of=16)
    depth: int = Field(ge=1, le=6)
    root: int = Field(ge=0, le=5)
    potential: bool


class _Pick(wire.Record):
    """A field belongs to one immutable result. The key is never an operating-system path."""

    token: str = Field(pattern=r"^[a-f0-9]{32}$")
    key: str = Field(pattern=r"^[a-z]+(-[0-9]{1,3})?$")


class _Save(_Pick):
    """Explicitly confirm one calculation record and field selection."""

    folder: str = Field(min_length=1, max_length=4096)
    confirm: bool


def _reply(spec: Row, result: Row, title: str, example: bool) -> Row:
    """Validate grid sizes and return only the table and available field names up front."""
    grid = spec["lab"]["grid"]
    fields = result["fields"]
    if (
        result["grid"] != grid
        or not result["converged"]
        or not 1 <= len(fields) <= 33
        or any(len(v) != 4 * ((grid**3 * 4 + 2) // 3) for v in fields.values())
    ):
        raise ConfigError("Incomplete orbital fields. Review the calculation again.")
    levels = orbital_data.analyse(
        orbital_data.Frontier(text=result["table"], title=title, unit="ha")
    )
    levels["warnings"].remove(orbital_data.TABLE_WARNING)
    levels["status"] = "complete"
    geometry = spec["positions"]
    if result["atoms"] != len(geometry):
        raise ConfigError("The orbital fields lost their geometry.")
    meta = {k: v for k, v in result.items() if k not in ("fields", "table", "transition")}
    sample = {
        "source": "example" if example else "local",
        "spec": spec,
        "settings": meta,
        "transition": result["transition"],
        "levels": levels,
        "available": [s for s in fields if s != "potential"]
        + (["esp"] if "potential" in fields else []),
    }
    token = secrets.token_hex(16)
    # Bound data per GUI session. A stale selection must never return another calculation's grids.
    with _MUTEX:
        series = current_app.extensions.setdefault(_SERIES, deque(maxlen=2))
        series.append((token, sample, fields, result["table"]))
    return {"token": token, **sample}


@routes.post("/example")
def example() -> Row:
    """Open an offline reference, independent of installed engines."""
    body = visuals.desktop_body(512)
    name = body.get("example")
    if not isinstance(name, str) or name not in _EXAMPLES or set(body) != {"example"}:
        raise ConfigError("Choose water or the hydroxyl radical.")
    try:
        data = compute.decode_object(gzip.decompress((_DATA / f"lab-{name}.json.gz").read_bytes()))
        return _reply(data["spec"], data["result"], _EXAMPLES[name], True)
    except (OSError, EOFError, TypeError, ValueError, KeyError):
        raise ConfigError("The bundled orbital series is missing or damaged.") from None


@routes.post("/review", defaults={"run": False})
@routes.post("/run", defaults={"run": True})
def calculate(run: bool) -> Row:
    """Bind the reviewed settings and local CPU engine to one five-minute approval."""
    body = visuals.desktop_body(16384)
    if run:
        token = body.pop("approval", None)
        confirm = body.pop("confirm", None)
    try:
        lab = _Grid.model_validate(body.pop("lab", None))
    except ValidationError:
        raise ConfigError("Choose a listed grid, depth and optional singlet root.") from None
    spec = orbital_run.checked_spec(body)
    if spec["multiplicity"] != 1 and lab.root:
        raise ConfigError("Select a restricted singlet for transition pairs.")
    spec["lab"] = lab.model_dump()
    if not orbital_run.WORKER_LOCK.acquire(blocking=False):
        raise ConfigError("A local calculation is in progress.")
    try:
        if run:
            prior = current_app.extensions.get(_PENDING)
            if (
                not prior
                or confirm is not True
                or token != prior[0]
                or spec != prior[1]
                or time.monotonic() >= prior[2]
            ):
                raise ConfigError("Review this geometry and all settings again.")
            del current_app.extensions[_PENDING]
            result = orbital_run.run_worker(spec, prior[3])
            return _reply(spec, result, "Builder geometry", False)
        current_app.extensions.pop(_PENDING, None)
        info = orbital_run.run_worker(spec, None)
        approval = secrets.token_hex(32)
        current_app.extensions[_PENDING] = (
            approval,
            spec,
            time.monotonic() + 300,
            info["engine_version"],
        )
        return {**info, "approval": approval}
    finally:
        orbital_run.WORKER_LOCK.release()


def _get(pick: _Pick) -> tuple[Row, dict[str, str], str]:
    """Resolve an opaque session handle without accepting caller-supplied bytes."""
    with _MUTEX:
        for token, data, fields, table in current_app.extensions.get(_SERIES, ()):
            if pick.token == token and pick.key in data["available"]:
                return data, fields, table
    raise ConfigError("This field is unavailable. Select a field in the current result.")


def _field(pick: _Pick) -> Row:
    """Build the aligned field record consumed by the same renderer as imported cubes."""
    data, fields, _ = _get(pick)
    settings = data["settings"]
    spec = data["spec"]
    kind = pick.key if pick.key in {"density", "spin", "esp"} else "orbital"
    raw = fields["density" if kind == "esp" else pick.key]
    values = np.frombuffer(base64.b64decode(raw, validate=True), dtype="<f4")
    low, high = float(values.min()), float(values.max())
    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        raise ConfigError("This field has no finite contour range.")
    level = {"density": 0.001, "esp": 0.001, "spin": 0.003}.get(kind, 0.02)
    if not (low < level < high or low < -level < high):
        level = abs((low + high) / 2) if low * high > 0 else max(-low, high) * 0.25
    atoms = [[s, *p] for s, p in zip(spec["symbols"], spec["positions"], strict=True)]
    record = {
        "atoms": atoms,
        "origin": [x * BOHR_TO_ANGSTROM for x in settings["origin_bohr"]],
        "units": [x * BOHR_TO_ANGSTROM for x in settings["spacing_bohr"]],
        "shape": [settings["grid"]] * 3,
        "coordinate_unit": "Bohr",
        "dataset": 1,
        "datasets": 1,
        "orbital_id": int(pick.key.split("-")[1])
        if pick.key.startswith(("restricted-", "alpha-", "beta-"))
        else None,
        "kind": kind,
        "level": level,
        "minimum": low,
        "maximum": high,
        "data": raw,
        "digest": hashlib.sha256(values.tobytes()).hexdigest(),
        "field": pick.key,
        "calculation": settings,
        "source": data["source"],
        "level_table_sha256": data["levels"]["source_sha256"],
    }
    if kind == "esp":
        potential = np.frombuffer(base64.b64decode(fields["potential"], validate=True), dtype="<f4")
        span = float(np.max(np.abs(potential)))
        if not math.isfinite(span) or not span:
            raise ConfigError("No finite potential color scale.")
        # A core singularity would otherwise wash out variation at the molecular surface.
        record.update(
            potential=fields["potential"],
            span=min(0.05, span),
            potential_digest=hashlib.sha256(potential.tobytes()).hexdigest(),
        )
    return record


def density_field(token: str) -> Row:
    """Resolve a sampled total density for downstream desktop analysis."""
    return _field(_Pick(token=token, key="density"))


@routes.post("/field")
def field() -> Row:
    """Stream only the selected binary grid with its authenticated provenance."""
    try:
        pick = _Pick.model_validate(visuals.desktop_body(512))
    except ValidationError:
        raise ConfigError("Choose a calculated field.") from None
    return visuals.field_reply(_field(pick))


def _cube(data: Row, name: str) -> bytes:
    """Produce an X-outer, Z-fastest cube. Grid steps, origin and positions are in bohr."""
    lines = [f"ChemRefine {data['field']} / {name}", "OUTER LOOP: X, MIDDLE LOOP: Y, INNER LOOP: Z"]
    meta = data["calculation"]
    lines.append(f"{len(data['atoms']):5d} " + " ".join(f"{x:.12e}" for x in meta["origin_bohr"]))
    for i, n in enumerate(data["shape"]):
        lines.append(
            f"{n:5d} "
            + " ".join(f"{x if j == i else 0:.12e}" for j, x in enumerate(meta["spacing_bohr"]))
        )
    for s, *position in data["atoms"]:
        z = atomic_numbers[s]
        lines.append(
            f"{z:5d} {z:12.6f} " + " ".join(f"{x / BOHR_TO_ANGSTROM:.12e}" for x in position)
        )
    values = np.frombuffer(base64.b64decode(data[name], validate=True), dtype="<f4")
    body = "\n".join(
        " ".join(f"{v:.9e}" for v in values[i : i + 6]) for i in range(0, len(values), 6)
    )
    return ("\n".join(lines) + "\n" + body + "\n").encode("ascii")


@routes.post("/export")
def export() -> Row:
    """Export the complete table, transition record and the selected volumetric data."""
    try:
        pick = _Save.model_validate(visuals.desktop_body(8192))
    except ValidationError:
        raise ConfigError("Review the selected field and choose an existing folder.") from None
    if not pick.confirm:
        raise ConfigError("Confirm the field export.")
    series, _, table = _get(pick)
    data = _field(pick)
    files = {"cube": _cube(data, "data"), "csv": table.encode("ascii")}
    if "potential" in data:
        files["potential.cube"] = _cube(data, "potential")
    return visuals.save_capture(
        pick.folder,
        "orbitals",
        {
            "version": "chemrefine.orbital-lab/1",
            **series,
            "field": {k: v for k, v in data.items() if k not in ("data", "potential")},
        },
        files,
    )


@routes.post("/matrix")
def matrix() -> Row:
    """Decompose a real transition block supplied in orthonormal orbital coordinates."""
    body = visuals.desktop_body(256 * 1024)
    text = body.get("matrix")
    if not isinstance(text, str) or not text.strip() or set(body) != {"matrix"}:
        raise ConfigError("Supply a real occupied by virtual MO matrix.")
    modules = [c.orbital_module for c in ENGINES.values() if hasattr(c, "orbital_module")]
    if len(modules) != 1:
        raise ConfigError("A single registered orbital adapter is required.")
    try:
        rows = [
            [float(v) for v in re.split(r"\s*,\s*|\s+", line.strip())]
            for line in text.splitlines()
            if line.strip()
        ]
        if not 1 <= len(rows) <= 128 or not 1 <= len(rows[0]) <= 128:
            raise ValueError
        result = importlib.import_module(modules[0]).transition_pairs(rows)
    except (ValueError, OverflowError, np.linalg.LinAlgError):
        raise ConfigError(
            "Use a nonzero finite rectangular matrix with up to 128 rows and columns."
        ) from None
    return {"digest": hashlib.sha256(text.encode()).hexdigest(), **result}
