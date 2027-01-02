"""Map reaction endpoints, propose geometries and review isolated local path searches."""

from __future__ import annotations

import importlib
import math
from itertools import combinations, pairwise
from typing import Annotated, Any, Literal

import numpy as np
from ase.data import atomic_masses, atomic_numbers, covalent_radii
from flask import Blueprint, current_app, request
from numpy.typing import NDArray
from pydantic import Field
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist

from chemrefine import remote_wire as wire
from chemrefine import runtime
from chemrefine.catalog_models import digest
from chemrefine.engines.api import ENGINES
from chemrefine.errors import ConfigError
from chemrefine.gui import electronic_jobs, visuals
from chemrefine.quantities import HARTREE_TO_KJMOL
from chemrefine.scientific.inputs import Frame, check_electrons, iter_frames

routes = Blueprint("mechanism", __name__, url_prefix="/api/mechanism")
Row = dict[str, Any]
Array = NDArray[np.float64]
_XYZ = Annotated[str, Field(min_length=1, max_length=8192)]
_Id = Annotated[str, Field(pattern=r"^[0-9a-f]{24}$")]


class Session(electronic_jobs.Session):
    """Separate tickets, launches and retained results sharing the local CPU lock."""

    def command(self) -> tuple[str, ...]:
        """Discover the isolated path worker via the local engine registry."""
        runtime.require_execution()
        modules = [
            cls.mechanism_module for cls in ENGINES.values() if hasattr(cls, "mechanism_module")
        ]
        if len(modules) != 1:
            raise ConfigError("One local path engine is required.")
        module = importlib.import_module(modules[0])
        if not module.__file__:
            raise ConfigError("Repair the local path engine installation.")
        return module.launcher(), "-I", "-B", module.__file__


class _Plan(wire.Record):
    """Endpoints in Å and an optional reactant-ordered intermediate or saddle seed."""

    reactant: _XYZ
    product: _XYZ
    waypoint: str = Field(default="", max_length=8192)
    mapping: list[Annotated[int, Field(ge=1, le=12)]] = Field(default_factory=list, max_length=12)
    charge: int = Field(ge=-4, le=4)
    multiplicity: int = Field(ge=1, le=7)
    other: int = Field(default=0, ge=0, le=7)
    images: Literal[5, 7, 9] = 5
    mode: Literal["neb", "string", "saddle", "minimum"] = "neb"
    basis: Literal["STO-3G", "def2-SVP"] = "STO-3G"


class _Start(wire.Record):
    """The exact material reviewed, including the one-based assignment."""

    plan: _Plan
    approval: wire.Digest
    confirm: Literal[True]


class _Job(wire.Record):
    """A handle scoped to this window and the last eight launches."""

    id: _Id


class _Animation(_Job):
    """Save only a user-selected validated trajectory from the active desktop."""

    folder: str = Field(min_length=1, max_length=4096)
    confirm: Literal[True]
    digest: wire.Digest


def _read(text: str, req: _Plan) -> Frame:
    """Read only isolated, explicit XYZ without dropping state or isotope information."""
    try:
        (frame,) = iter_frames("structure.xyz", text.encode())
    except (ValueError, TypeError, IndexError, KeyError, OverflowError):
        raise ConfigError("Use one complete XYZ geometry in Å with explicit hydrogens.") from None
    if (
        not 3 <= len(frame.symbols) <= 12
        or any(atomic_numbers[s] > 10 for s in frame.symbols)
        or frame.source_format != "xyz"
        or frame.cell_angstrom is not None
        or any(frame.pbc)
    ):
        raise ConfigError("Use 3-12 H to Ne atoms in a single nonperiodic plain XYZ frame.")
    if frame.charge not in (None, req.charge) or frame.multiplicity not in (None, req.multiplicity):
        raise ConfigError("The XYZ charge or multiplicity disagrees with the selected state.")
    points = np.array(frame.positions_angstrom)
    if np.max(np.abs(points)) > 1e4 or pdist(points).min() <= 0.3 or pdist(points).max() > 12:
        raise ConfigError("Check geometry and units. Atom separations must be over 0.30 to 12 Å.")
    return frame


def _assign(a: Frame, b: Frame, explicit: list[int]) -> list[int]:
    """Solve an element-constrained assignment on sorted local distance fingerprints."""
    if sorted(a.symbols) != sorted(b.symbols):
        raise ConfigError("Both sides must contain the same atoms. Include all fragments and H.")
    if explicit:
        if sorted(explicit) != list(range(1, len(a.symbols) + 1)) or any(
            a.symbols[i] != b.symbols[j - 1] for i, j in enumerate(explicit)
        ):
            raise ConfigError("Provide each product row exactly once and preserve every element.")
        return explicit

    def shells(f: Frame) -> Array:
        d = cdist(f.positions_angstrom, f.positions_angstrom)
        return np.concatenate(
            [np.sort(d[:, np.array(f.symbols) == s], axis=1) for s in sorted(set(f.symbols))],
            axis=1,
        )

    cost = cdist(shells(a), shells(b))
    cost += 1e-7 * (1 - np.eye(len(a.symbols)))
    cost[np.array(a.symbols)[:, None] != np.array(b.symbols)] = np.inf
    _, mapping = linear_sum_assignment(cost)
    return [int(i) + 1 for i in mapping]


def _align(points: Array, ref: Array) -> Array:
    """Fit translation and rotation to the mapped reactant without mirroring."""
    p = points - points.mean(axis=0)
    u, _, vh = np.linalg.svd(p.T @ (ref - ref.mean(axis=0)))
    u[:, -1] *= np.sign(np.linalg.det(u @ vh))
    return p @ u @ vh + ref.mean(axis=0)


def _candidates(a: Array, b: Array, symbols: tuple[str, ...]) -> tuple[list[Row], list[Row]]:
    """Construct geometric leads by advancing one contact change before the others."""
    changes: list[Row] = []
    for i, j in combinations(range(len(a)), 2):
        d, e = (math.dist(points[i], points[j]) for points in (a, b))
        radius = sum(covalent_radii[atomic_numbers[symbols[k]]] for k in (i, j))
        threshold = 0.80 if symbols[i] == symbols[j] == "H" else 1.18 * radius
        if min(d, e) <= threshold and max(d, e) > max(threshold, 1.3 * radius):
            label = f"{symbols[i]}{i + 1}-{symbols[j]}{j + 1}"
            changes.append(
                {"rows": [i + 1, j + 1], "name": label, "gained": e < d, "start": d, "end": e}
            )
    proposals = []
    for change in changes[:6]:
        i, j = (v - 1 for v in change["rows"])
        x = a + 0.25 * (b - a)
        # Bias the selected distance toward its product value using equal displacements.
        delta = x[i] - x[j]
        length = float(np.linalg.norm(delta))
        if length < 1e-6:
            continue
        shift = 0.425 * (change["end"] - length) * delta / length
        x[i] += shift
        x[j] -= shift
        if pdist(x).min() > 0.3 and pdist(x).max() <= 12:
            proposals.append(
                {
                    "label": ("Form " if change["gained"] else "Break ")
                    + change["name"]
                    + " first",
                    "positions": x.tolist(),
                }
            )
    return changes, proposals


def _prepare(req: _Plan) -> tuple[Row, Row]:
    """Bind geometry, atom map and state to an immutable reviewed path specification."""
    a, b = _read(req.reactant, req), _read(req.product, req)
    mapping = _assign(a, b, req.mapping)
    if req.other and (req.other == req.multiplicity or req.mode == "minimum"):
        raise ConfigError("Use a different spin multiplicity and select a path search.")
    try:
        check_electrons(a.symbols, req.charge, req.multiplicity)
        if req.other:
            check_electrons(a.symbols, req.charge, req.other)
    except ValueError:
        raise ConfigError("Charge and multiplicity must agree with the electron count.") from None
    start = np.asarray(a.positions_angstrom)
    end = _align(np.asarray(b.positions_angstrom)[np.array(mapping) - 1], start)
    midpoint = (start + end) / 2
    if req.waypoint.strip():
        seed = _read(req.waypoint, req)
        if seed.symbols != a.symbols:
            raise ConfigError("Enter the waypoint in reactant row order.")
        via = _align(np.asarray(seed.positions_angstrom), midpoint)
    else:
        via = midpoint
    changes, proposals = _candidates(start, end, a.symbols)
    spec = {
        "symbols": list(a.symbols),
        "start": start.tolist(),
        "end": end.tolist(),
        "seed": via.tolist(),
        "masses": [float(atomic_masses[atomic_numbers[s]]) for s in a.symbols],
        "method": "HF",
        **req.model_dump(exclude={"reactant", "product", "waypoint", "mapping"}),
    }
    n = req.images // 2
    images = [*np.linspace(start, via, n, endpoint=False), *np.linspace(via, end, n + 1)]
    issue = ""
    if np.linalg.norm(start - end) < 0.05:
        issue = "The mapped endpoints coincide. Review equivalent atom assignments."
    elif any(pdist(x).min() <= 0.30 for x in images):
        issue = "Interpolated atoms overlap. Adjust the map or supply a new waypoint."
    return spec, {
        "mapping": mapping,
        "changes": changes,
        "proposals": proposals,
        "images": [p.tolist() for p in images],
        "issue": issue,
        "ambiguous": len(set(a.symbols)) < len(a.symbols),
        "plan": {**req.model_dump(), "mapping": mapping},
        "spec": spec,
    }


def _profile(data: Row, spec: Row) -> Row:
    """Check the retained results before deriving any barrier or spin bracket."""
    rows = data["rows"]
    spin = data["spin"]
    crossings = [
        [p["frame"], q["frame"]]
        for p, q in pairwise(spin)
        if p["clean"] and q["clean"] and p["gap"] * q["gap"] < 0
    ]
    if not data["validated"]:
        return {"crossings": crossings}
    peak = data["peak"]
    if (
        data["checks"]
        or spec["mode"] == "minimum"
        or not 0 < peak < len(rows) - 1
        or rows[peak] != data["ts"]
        or data["frequency"][0] >= -30
        or len(data["frequency"]) < 2
        or min(data["frequency"][1:]) <= 10
        or any(
            len(row["positions"]) != len(spec["symbols"])
            or abs(row["s2"] - (spec["multiplicity"] ** 2 - 1) / 4) > 0.1
            for row in rows
        )
        or any(row["fmax"] >= 1e-4 for row in (rows[0], rows[-1], data["ts"]))
        or any(min(row["frequency"]) <= 10 for row in (rows[0], rows[-1]))
        or any(data["rmsd"][i][i] > 0.04 for i in (0, 1))
        or any(
            (q["energy"] - p["energy"]) * (1 if i < peak else -1) <= 0
            for i, (p, q) in enumerate(pairwise(rows))
        )
    ):
        raise ConfigError("Stationary point or IRC evidence failed its consistency checks.")
    relative = [(row["energy"] - rows[0]["energy"]) * HARTREE_TO_KJMOL for row in rows]
    return {
        "crossings": crossings,
        "relative": relative,
        "barrier": relative[peak],
        "reaction": relative[-1],
        "reverse": relative[peak] - relative[-1],
    }


def _result(session: Session, key: str) -> Row:
    """Compare only validated paths with identical endpoints, model, charge and spin."""
    source = session.source_for(key)
    data = session.result(key)
    reference = source["spec"]
    profile = _profile(data, reference)
    same = []
    if data["validated"]:
        for job in session.recent():
            if job["phase"] != "complete":
                continue
            other = session.source_for(job["id"])["spec"]
            if any(
                reference[name] != other[name]
                for name in ("symbols", "start", "end", "basis", "method", "charge", "multiplicity")
            ):
                continue
            values = session.result(job["id"])
            if values["validated"] and values["engine_version"] == data["engine_version"]:
                comparison = _profile(values, other)
                same.append(
                    {
                        "id": job["id"],
                        "mode": other["mode"],
                        "barrier": comparison["barrier"],
                        "ts_rmsd": float(
                            np.linalg.norm(
                                _align(
                                    np.asarray(values["ts"]["positions"]),
                                    np.asarray(data["ts"]["positions"]),
                                )
                                - np.asarray(data["ts"]["positions"])
                            )
                            / math.sqrt(len(other["symbols"]))
                        ),
                    }
                )
    return {
        "id": key,
        "source": source,
        "digest": session.binding_for(key),
        "data": data,
        **profile,
        "comparisons": sorted(same, key=lambda item: item["barrier"]),
    }


@routes.post("/map")
@routes.post("/review")
@routes.post("/start")
@routes.post("/recent")
@routes.post("/cancel")
@routes.post("/status")
@routes.post("/result")
@routes.post("/animation")
def mechanism() -> Row:
    """Accept only local, authenticated JSON and never treat client data as results."""
    body = visuals.desktop_body(64 * 1024)
    session: Session = current_app.extensions["mechanism_jobs"]
    action = request.path.rsplit("/", 1)[1]
    try:
        if action == "recent":
            if body:
                raise ConfigError("List local path searches without arguments.")
            return {"jobs": session.recent()}
        if action in ("map", "review", "start"):
            start = _Start.model_validate(body) if action == "start" else None
            req = start.plan if start else _Plan.model_validate(body)
            spec, source = _prepare(req)
            if action == "map":
                return source
            if source["issue"] or not req.mapping:
                raise ConfigError(source["issue"] or "Inspect the atom map first.")
            key = digest(source)
            if start:
                if body["confirm"] is not True:
                    raise ConfigError("Confirm this exact path search.")
                return session.start(spec, key, start.approval)
            return {**session.review(spec, key, source), "digest": key}
        if action == "animation":
            from chemrefine.gui import modeling_render

            motion = _Animation.model_validate(body)
            report = _result(session, motion.id)
            if body["confirm"] is not True or report["digest"] != motion.digest:
                raise ConfigError("Review this path before saving.")
            return modeling_render.motion(motion.folder, report)
        job = _Job.model_validate(body)
        if action == "status":
            return session.status(job.id)
        if action == "cancel":
            return session.cancel(job.id)
        return _result(session, job.id)
    except (ValueError, TypeError, OverflowError, RecursionError, KeyError, IndexError):
        raise ConfigError("Check XYZ, map, multiplicity and search settings.") from None
