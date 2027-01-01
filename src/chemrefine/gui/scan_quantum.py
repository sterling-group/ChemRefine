"""Single-use, local quantum refinements of a reviewed force-field torsion scan."""

from __future__ import annotations

import secrets
import time
from typing import Annotated, Any, Literal

from ase.data import atomic_numbers
from flask import Blueprint, current_app, request
from pydantic import Field

from chemrefine import compute
from chemrefine import remote_wire as wire
from chemrefine.catalog_models import canonical, digest
from chemrefine.errors import ConfigError
from chemrefine.gui import orbital_run
from chemrefine.gui.sketch import Graph
from chemrefine.quantities import HARTREE_TO_KCALMOL

routes = Blueprint("scan_quantum", __name__, url_prefix="/api/scan-quantum")
Row = dict[str, Any]
_PENDING = "scan_quantum_review"


class _Review(wire.Record):
    """An existing scan and fixed electronic settings, never a user-selected executable."""

    graph: Graph
    scan: Row
    method: Literal["HF", "PBE"]
    basis: Literal["STO-3G", "def2-SVP"]
    multiplicity: int = Field(ge=1, le=7)


class _Complete(wire.Record):
    """Only accept a complete, finite series returned by the isolated solver."""

    converged: bool
    energy_hartree: list[Annotated[float, Field(allow_inf_nan=False, ge=-1e6, le=1e6)]]


def _inputs(body: Row) -> tuple[Graph, Row, Row]:
    """Check scan identity and validate every coordinate set before a worker can run."""
    from chemrefine.gui.torsion import verified_scan

    try:
        review = _Review.model_validate_json(canonical(body))
    except (ValueError, RecursionError):
        raise ConfigError("Select a signed torsion scan, method, basis and multiplicity.") from None
    graph = review.graph
    # Preserve the exact JSON floats used to validate the scan signature.
    scan = verified_scan(graph, body["scan"])
    points = scan["points"]
    if scan["mode"] not in {"rigid", "relaxed"} or scan["step"] not in {30, 45, 60}:
        raise ConfigError("Start with a rigid or relaxed scan at 30°, 45° or 60° spacing.")
    charge = sum(graph.charges or [])
    count = sum(atomic_numbers[s] for s in graph.symbols) - charge
    if len(graph.symbols) > 18 or count > 80:
        raise ConfigError("Use a smaller scan with at most 18 atoms and 80 electrons.")
    fixed = {
        "symbols": graph.symbols,
        "charge": charge,
        "multiplicity": review.multiplicity,
        "method": review.method,
        "basis": review.basis,
    }
    frames = [
        orbital_run.checked_spec({**fixed, "positions": p["positions"]})["positions"]
        for p in points
    ]
    return graph, scan, {**fixed, "frames": frames}


def _refine(graph: Graph, scan: Row, spec: Row, info: Row) -> Row:
    """Preserve coordinates and angle identity, replacing each energy with an SCF total."""
    from chemrefine.gui.torsion import seal_scan

    reply = orbital_run.run_worker(spec, info["engine_version"])
    try:
        complete = _Complete.model_validate(reply)
        series = complete.energy_hartree
        if not complete.converged or len(series) != len(scan["points"]):
            raise ValueError
    except ValueError:
        raise ConfigError("The engine returned an incomplete or invalid quantum scan.") from None
    minimum = min(series)
    points = [
        {
            **p,
            "energy": energy * HARTREE_TO_KCALMOL,
            "relative": (energy - minimum) * HARTREE_TO_KCALMOL,
        }
        for p, energy in zip(scan["points"], series, strict=True)
    ]
    quantum = {
        **info,
        "source_mode": scan["mode"],
        "source_method": scan["method"],
        "energy_hartree": series,
    }
    return seal_scan(
        graph,
        {
            **scan,
            "method": f"{info['method']} / {info['basis']}",
            "mode": "quantum",
            "points": points,
            "quantum": quantum,
            "warnings": [
                *scan["warnings"],
                f"Single points on {scan['mode']} {scan['method']} geometries. "
                "No quantum relaxation or verification of electronic state continuity.",
            ],
        },
    )


@routes.post("/review", defaults={"run": False})
@routes.post("/run", defaults={"run": True})
def quantum_scan(run: bool) -> Row:
    """Confirm a matching bounded scan in the authenticated desktop within five minutes."""
    if (
        not current_app.config["CHEMREFINE_DESKTOP"]
        or request.remote_addr != "127.0.0.1"
        or not request.host.startswith("127.0.0.1:")
        or request.origin != f"http://{request.host}"
        or request.mimetype != "application/json"
        or request.args
        or not 0 < (request.content_length or 0) <= 256 * 1024
    ):
        raise ConfigError("Review a small torsion scan from the local desktop.")
    body = compute.decode_object(request.get_data(cache=False))
    if run:
        approval = body.pop("approval", None)
        confirmed = body.pop("confirm", None)
    graph, scan, spec = _inputs(body)
    identity = digest(body)
    if not orbital_run.WORKER_LOCK.acquire(blocking=False):
        raise ConfigError("A local calculation is in progress. Try again when it finishes.")
    try:
        if run:
            previous = current_app.extensions.get(_PENDING)
            if (
                confirmed is not True
                or not previous
                or approval != previous[0]
                or identity != previous[1]
                or time.monotonic() >= previous[2]
            ):
                raise ConfigError("Review this scan again, then confirm within five minutes.")
            del current_app.extensions[_PENDING]
            return _refine(graph, scan, spec, previous[3])
        current_app.extensions.pop(_PENDING, None)
        info = orbital_run.run_worker(spec, None)
        token = secrets.token_hex(32)
        current_app.extensions[_PENDING] = (token, identity, time.monotonic() + 300, info)
        return {**info, "approval": token}
    finally:
        orbital_run.WORKER_LOCK.release()
