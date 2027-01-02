"""Reviewed local electronic states, relaxed geometries, and spin-Hamiltonian fits."""

from __future__ import annotations

import math
from itertools import combinations
from typing import Annotated, Any, Literal

from flask import Blueprint, current_app, request
from pydantic import Field, ValidationError

from chemrefine import remote_wire as wire
from chemrefine.catalog_models import canonical, digest
from chemrefine.errors import ConfigError
from chemrefine.gui import catalyst, electronic_jobs, frontier, sketch, spin_analysis, visuals
from chemrefine.gui.coordination import Layout, analysis
from chemrefine.gui.electronic_report import export_results
from chemrefine.scientific.inputs import check_electrons

routes = Blueprint("electronic", __name__, url_prefix="/api/electronic")
Row = dict[str, Any]
_Atom = Annotated[int, Field(ge=0, lt=120)]
_Mult = Annotated[int, Field(ge=1, le=21)]
_Local = Annotated[int, Field(ge=1, le=6)]
_Id = Annotated[str, Field(pattern=r"^[0-9a-f]{24}$")]


class _Plan(wire.Record):
    """The client supplies the builder snapshot and choices, never worker input or energies."""

    graph: sketch.Graph
    layout: Layout | None = None
    mode: Literal["states", "exchange"]
    method: Literal["HF", "PBE", "PBE0", "B3LYP"]
    basis: Literal["STO-3G", "def2-SVP", "def2-TZVP"]
    relax: bool = False
    max_steps: int = Field(default=40, ge=1, le=100)
    stability: bool = True
    frozen: list[_Atom] = Field(default_factory=list, max_length=119)
    multiplicities: list[_Mult] = Field(default_factory=list, max_length=8)
    centers: list[_Atom] = Field(default_factory=list, max_length=4)
    spins: list[_Local] = Field(default_factory=list, max_length=4)


class _Start(_Plan):
    """The start request must match the reviewed geometry, electronic state and limits."""

    approval: wire.Digest
    confirm: Literal[True]


class _Job(wire.Record):
    """Lookup by an opaque handle in the current desktop process."""

    id: _Id


class _Select(_Job):
    """A result can update only the exact input graph the user reviewed."""

    row: int = Field(ge=0, lt=8)
    graph: sketch.Graph
    layout: Layout | None = None


class _Export(_Job):
    """Create a new folder from retained calculation evidence."""

    folder: str = Field(min_length=1, max_length=4096)
    confirm: Literal[True]


class _Compare(_Job):
    """A second run must use the same physical input and state search."""

    other: _Id


def _input(req: _Plan) -> tuple[Row, Row]:
    """Resolve charge, electron parity, and all spin patterns before the worker starts."""
    g = req.graph
    n = len(g.symbols)
    if n > 120 or g.connectivity != "explicit":
        raise ConfigError("Use up to 120 atoms, with reviewed bonds and explicit hydrogens.")
    checked = sketch.report(g, [])
    if not checked["approval"] or checked["implicit_h"]:
        raise ConfigError(
            "Review valence, atom separations, spin and charge. Add all hydrogen positions first."
        )
    if req.layout is not None:
        analysis(g, req.layout)
    charge = checked["charge"]
    if not -20 <= charge <= 20 or any(
        math.dist(i, j) > 100 for i, j in combinations(g.positions, 2)
    ):
        raise ConfigError("Use an isolated system within 100 Å and charge from -20 to +20.")
    if (
        len(set(req.frozen)) != len(req.frozen)
        or any(i >= n for i in req.frozen)
        or len(req.frozen) >= n
        or (req.frozen and not req.relax)
    ):
        raise ConfigError("Freeze distinct atoms only during optimization and leave an atom free.")
    patterns = []
    if req.mode == "exchange":
        if (
            req.relax
            or req.multiplicities
            or not 2 <= len(req.centers) <= 4
            or len(req.centers) != len(req.spins)
            or len(set(req.centers)) != len(req.centers)
            or max(req.centers) >= n
            or sum(req.spins) > 20
        ):
            raise ConfigError("Use 2 to 4 sites at fixed geometry. The sum of 2S cannot exceed 20.")
        patterns = spin_analysis.patterns(req.spins)
        states = [1 + sum(v * s for v, s in zip(row, req.spins, strict=True)) for row in patterns]
    else:
        states = req.multiplicities
        if not states or len(set(states)) != len(states) or req.centers or req.spins:
            raise ConfigError(
                "Select one to eight distinct multiplicities, without magnetic site settings."
            )
    try:
        for mult in states:
            check_electrons(tuple(g.symbols), charge, mult)
    except ValueError:
        raise ConfigError(
            "The proposed spin does not match the number of electrons and charge."
        ) from None
    spec = {
        **req.model_dump(exclude={"approval", "confirm", "graph", "layout"}),
        "positions": [list(p) for p in g.positions],
        "symbols": g.symbols,
        "charge": charge,
        "patterns": patterns,
    }
    source = {
        "graph": g.model_dump(mode="json", exclude_none=True),
        "layout": req.layout.model_dump(mode="json") if req.layout else None,
        "formula": checked["formula"],
        "spec": spec,
    }
    return spec, source


def _public(source: Row) -> Row:
    """Keep all physical atoms and connectivity without exporting session-only hint seals."""
    graph = source["graph"]
    return {**source, "graph": {k: v for k, v in graph.items() if k != "hints"}}


def _validated_rows(spec: Row, metadata: Row, rows: list[Row]) -> None:
    """Validate complete position arrays before replay; verify the final optimizer step."""
    count = len(spec["patterns"] or spec["multiplicities"])
    if len(rows) != count:
        raise ConfigError("The worker returned an incomplete state set.")
    for row in rows:
        path = row["trajectory"]
        if len(path) > spec["max_steps"] + 1:
            raise ConfigError("The optimizer exceeded its reviewed step budget.")
        for point in [row, *path]:
            xyz = point["positions"]
            if (
                len(xyz) != len(spec["symbols"])
                or any(
                    len(p) != 3 or any(not math.isfinite(x) or abs(x) > 1e4 for x in p) for p in xyz
                )
                or any(math.dist(xyz[i], spec["positions"][i]) > 1e-8 for i in spec["frozen"])
            ):
                raise ConfigError("Unexpected coordinates in the electronic result.")
        if (
            row["converged"]
            and spec["relax"]
            and (
                not path
                or row["fmax"] is None
                or not 0 <= row["fmax"] <= metadata["fmax_tolerance"]
                or any(path[-1][k] != row[k] for k in ("energy", "positions", "fmax"))
            )
        ):
            raise ConfigError("The recorded final energy, force and accepted geometry disagree.")


def _result(session: electronic_jobs.Session, job_id: str) -> Row:
    """Use retained rows, never client-supplied results, to reconstruct the analysis."""
    source = session.source_for(job_id)
    meta = session.review_for(job_id)
    data = session.result(job_id)
    spec = source["spec"]
    if digest(source) != session.binding_for(job_id) or any(
        data.get(k) != v for k, v in meta.items()
    ):
        raise ConfigError("The result does not match the reviewed calculation.")
    rows = data["rows"]
    _validated_rows(spec, meta, rows)
    return {
        "source": _public(source),
        "settings": meta,
        "rows": rows,
        "analysis": spin_analysis.analyze(spec, rows),
        "id": job_id,
    }


def _select(session: electronic_jobs.Session, req: _Select, data: Row, levels: bool) -> Row:
    """Prepare a new undoable geometry or an orbital table only for a compatible input."""
    source = session.source_for(req.id)
    # Annotation seals are per window. Compare every actual atom and bond via
    # the same public representation used by the editor and recovered results.
    original = source["graph"]
    if original.get("hints", {}).get("identity") == "0" * 64:
        stored = sketch.Graph.model_validate_json(canonical(original))
        if stored.hints:
            original = sketch.reseal(stored, stored.hints.attributes).model_dump(
                mode="json", exclude_none=True
            )
    if original != req.graph.model_dump(mode="json", exclude_none=True) or source["layout"] != (
        req.layout.model_dump(mode="json") if req.layout else None
    ):
        raise ConfigError(
            "The builder changed. Return to the exact source structure to apply this state."
        )
    if source["spec"]["mode"] != "states" or req.row >= len(data["rows"]):
        raise ConfigError(
            "Choose a calculated multiplicity. A broken-symmetry projection is not a pure state."
        )
    row = data["rows"][req.row]
    rank = next(r for r in data["analysis"]["ranking"] if r["row"] == req.row)
    if not rank["eligible"]:
        raise ConfigError("This state did not pass the convergence and spin checks.")
    if levels:
        if not row["table"]:
            raise ConfigError("No orbital table was returned for this state.")
        return frontier.linked_result(
            {
                **data["settings"],
                "table": row["table"],
                "energy_hartree": row["energy"],
                "multiplicity": row["multiplicity"],
                "converged": True,
            },
            {"symbols": req.graph.symbols, "positions": row["positions"]},
        )
    graph = sketch.Graph.model_validate_json(
        canonical({**original, "positions": row["positions"], "multiplicity": row["multiplicity"]})
    )
    approved = (
        catalyst.reinspect(graph, req.layout)
        if req.layout is not None
        else sketch.report(graph, [])
    )
    if not approved["approval"]:
        raise ConfigError(
            "The final structure cannot be applied safely. Review the exported coordinates."
        )
    changed = []
    for i, j in [*(b[:2] for b in graph.bonds), *(graph.dative or [])]:
        before = math.dist(req.graph.positions[i], req.graph.positions[j])
        after = math.dist(graph.positions[i], graph.positions[j])
        if abs(before - after) > 0.25 * before:
            changed.append([i, j])
    return {"report": approved, "changed_contacts": changed}


def _compare(a: Row, b: Row) -> Row:
    """Match identical inputs, permitting changes only to the method and orbital basis."""

    def control(run: Row) -> Row:
        source = run["source"]
        spec = source["spec"]
        return {
            "graph": source["graph"],
            "spec": {k: v for k, v in spec.items() if k not in ("method", "basis")},
        }

    if control(a) != control(b) or a["id"] == b["id"]:
        raise ConfigError("Choose another run with the same structure, state list and protocol.")
    left = a["analysis"]
    right = b["analysis"]
    if any(x["status"] in {"incomplete", "unresolved"} for x in (left, right)):
        raise ConfigError(
            "Resolve incomplete or ambiguous runs before comparing energy references."
        )
    values = []
    if left["mode"] == "states":
        for i in left["ranking"]:
            j = next(r for r in right["ranking"] if r["multiplicity"] == i["multiplicity"])
            values.append(
                {
                    "label": f"M = {i['multiplicity']}",
                    "current": i["delta_kcal"],
                    "other": j["delta_kcal"],
                }
            )
    else:
        for pair in left["exchange"]["pairs"]:
            for p in right["exchange"]["pairs"]:
                if (pair["i"], pair["j"]) == (p["i"], p["j"]):
                    values.append(
                        {
                            "label": f"{pair['i'] + 1} / {pair['j'] + 1}",
                            "current": pair["j_cm"],
                            "other": p["j_cm"],
                        }
                    )
    return {
        "method": b["settings"]["method"],
        "basis": b["settings"]["basis"],
        "summary": right["summary"],
        "status": right["status"],
        "values": values,
    }


@routes.post("/review")
@routes.post("/start")
@routes.post("/recent")
@routes.post("/status")
@routes.post("/cancel")
@routes.post("/results")
@routes.post("/compare")
@routes.post("/apply")
@routes.post("/levels")
@routes.post("/export")
def electronic() -> Row:
    """Restrict every operation, including reads, to the authenticated desktop origin."""
    body = visuals.desktop_body(512 * 1024)
    session: electronic_jobs.Session = current_app.extensions["electronic_jobs"]
    action = request.path.rsplit("/", 1)[1]
    try:
        raw = canonical(body)
        if action == "recent":
            if body:
                raise ConfigError("List session jobs without parameters.")
            return {"jobs": session.recent()}
        if action == "review":
            spec, source = _input(_Plan.model_validate_json(raw))
            info = session.review(spec, digest(source), source)
            return {**info, "formula": source["formula"], "spec": spec}
        if action == "start":
            start = _Start.model_validate_json(raw)
            if body["confirm"] is not True:
                raise ConfigError("Confirm the reviewed calculation.")
            spec, source = _input(start)
            return session.start(spec, digest(source), start.approval)
        if action in ("status", "cancel"):
            job = _Job.model_validate_json(raw)
            return session.status(job.id) if action == "status" else session.cancel(job.id)
        if action in ("apply", "levels"):
            selected = _Select.model_validate_json(raw)
            return _select(session, selected, _result(session, selected.id), action == "levels")
        if action == "export":
            save = _Export.model_validate_json(raw)
            if body["confirm"] is not True:
                raise ConfigError("Confirm the electronic export.")
            return export_results(_result(session, save.id), save.folder)
        if action == "compare":
            pair = _Compare.model_validate_json(raw)
            return _compare(_result(session, pair.id), _result(session, pair.other))
        data = _result(session, _Job.model_validate_json(raw).id)
        data["rows"] = [{**row, "table": bool(row["table"])} for row in data["rows"]]
        return data
    except (ValidationError, ValueError, TypeError, OverflowError, RecursionError, KeyError):
        raise ConfigError(
            "Check the electronic calculation, atom selection and numeric limits."
        ) from None


def campaign_input(raw: Row) -> tuple[Row, Row]:
    """Use the editor's exact graph, charge and configuration checks for a campaign row."""
    return _input(_Plan.model_validate_json(canonical(raw)))


def campaign_result(session: electronic_jobs.Session, key: str) -> Row:
    """Validate a finished campaign observation with the editor's spin diagnostics."""
    return _result(session, key)
