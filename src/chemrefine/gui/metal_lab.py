"""Desktop metal-state design and isolated local calculation reviews."""

from __future__ import annotations

import importlib
import re
from types import ModuleType
from typing import Annotated, Any, Literal

import numpy as np
from ase.data import atomic_numbers
from flask import Blueprint, current_app, request
from pydantic import Field, TypeAdapter
from scipy.spatial.distance import pdist

from chemrefine import remote_wire as wire
from chemrefine import runtime
from chemrefine.catalog_models import digest
from chemrefine.engines.api import ENGINES
from chemrefine.errors import ConfigError
from chemrefine.gui import electronic_jobs, metal_lab_design, metal_lab_result, visuals
from chemrefine.scientific.inputs import check_electrons, iter_frames

routes = Blueprint("metal_lab", __name__, url_prefix="/api/metal-lab")
Row = dict[str, Any]
_Spin = Annotated[int, Field(ge=1, le=15)]
_Index = Annotated[int, Field(ge=1, le=48)]
_Charge = Annotated[int, Field(ge=-12, le=12)]


def _provider(attribute: str) -> ModuleType:
    """Select one capability even when multiple variants inherit a single implementation."""
    modules = {getattr(cls, attribute) for cls in ENGINES.values() if hasattr(cls, attribute)}
    if len(modules) != 1:
        raise ConfigError("One compatible registered engine is required.")
    return importlib.import_module(modules.pop())


class Session(electronic_jobs.Session):
    """Independent launch tickets and retained results sharing the desktop CPU lock."""

    def command(self) -> tuple[str, ...]:
        """Start only the registered worker in its existing isolated environment."""
        runtime.require_execution()
        worker = _provider("crossing_module")
        if not worker.__file__:
            raise ConfigError("Repair the desktop electronic structure worker.")
        return worker.launcher(), "-I", "-B", worker.__file__


class _Input(wire.Record):
    """One isolated XYZ and explicit electronic state."""

    xyz: str = Field(min_length=1, max_length=16384)
    charge: _Charge
    multiplicity: _Spin


class _Local(_Input):
    """All-electron basis choices supported by the local worker."""

    basis: Literal["STO-3G", "def2-SVP"]
    method: Literal["HF", "PBE", "PBE0"]


class _MECP(_Local):
    """Search an isolated pair of spin surfaces from one seed."""

    mode: Literal["mecp"]
    other: _Spin


class _Scan(_Local):
    """Move a group rigidly along the anchor-to-first-atom direction in Å."""

    mode: Literal["scan"]
    other: _Spin
    anchor: _Index
    moving: list[_Index] = Field(min_length=1, max_length=47)
    start: float = Field(gt=0.3, le=20)
    end: float = Field(gt=0.3, le=20)
    count: int = Field(ge=3, le=21)


class _Binding(_Local):
    """Fragment charge is conserved and the remainder is the exact complement."""

    mode: Literal["binding"]
    ligand: list[_Index] = Field(min_length=1, max_length=47)
    ligand_charge: _Charge
    ligand_spin: _Spin
    residue_spin: _Spin


class _Active(_Local):
    """Literal AO targets, with optional bounded CASSCF optimization."""

    mode: Literal["active"]
    targets: list[Annotated[str, Field(pattern=r"^[A-Z][a-z]? [1-4][spd]$")]] = Field(
        min_length=1, max_length=16
    )
    threshold: float = Field(ge=0.01, le=0.99)
    optimize: bool


_Plan = Annotated[_MECP | _Scan | _Binding | _Active, Field(discriminator="mode")]
_ADAPTER: TypeAdapter[_Plan] = TypeAdapter(_Plan)


class _Start(wire.Record):
    """Launch the exact reviewed computation once."""

    plan: _Plan
    approval: wire.Digest
    confirm: Literal[True]


class _Job(wire.Record):
    """A handle to one local calculation retained by this session."""

    id: str = Field(pattern=r"^[0-9a-f]{24}$")


class _SOC(_Input):
    """Bounded singlet-root template request, without launch authority."""

    roots: int = Field(ge=1, le=30)


class _Excerpt(wire.Record):
    """A labelled external Cartesian table, separate from all calculated energies."""

    block: str = Field(min_length=1, max_length=131072)
    source: str = Field(min_length=1, max_length=160, pattern=r"^[^\x00-\x1f]+$")


def _check(state: Row) -> Row:
    """Require nonempty all-electron molecules with feasible spin and distances."""
    symbols = tuple(state["symbols"])
    pos = np.asarray(state["positions"])
    if (
        not 1 <= len(symbols) <= 48
        or any(atomic_numbers[s] > 36 for s in symbols)
        or abs(state["charge"]) > 12
        or np.max(np.abs(pos)) > 1e4
        or (len(pos) > 1 and (pdist(pos).min() <= 0.30 or pdist(pos).max() > 40))
    ):
        raise ConfigError(
            "Use 1-48 H-Kr atoms separated by over 0.30 to 40 Å, with charge ±12 or less."
        )
    if sum(atomic_numbers[s] for s in symbols) <= state["charge"]:
        raise ConfigError("Each electronic state needs at least one electron.")
    try:
        check_electrons(symbols, state["charge"], state["multiplicity"])
    except ValueError:
        raise ConfigError(
            "Charge and multiplicity must match the electron count of each state."
        ) from None
    return state


def _read(req: _Input) -> Row:
    """Reject conflicting XYZ metadata, periodic cells and unsupported extended frames."""
    (frame,) = iter_frames("metal.xyz", req.xyz.encode())
    if (
        frame.source_format != "xyz"
        or frame.cell_angstrom is not None
        or any(frame.pbc)
        or frame.isotopes
        or frame.masses
        or frame.charge not in (None, req.charge)
        or frame.multiplicity not in (None, req.multiplicity)
    ):
        raise ConfigError("Use one plain nonperiodic XYZ in Å, matching charge and spin.")
    return _check(
        {
            "symbols": list(frame.symbols),
            "positions": [list(p) for p in frame.positions_angstrom],
            "multiplicity": req.multiplicity,
            "charge": req.charge,
        }
    )


def _indices(numbers: list[int], n: int) -> list[int]:
    """Convert one-based rows, preserving the first as a possible scan endpoint."""
    if max(numbers) > n or len(set(numbers)) != len(numbers) or len(numbers) >= n:
        raise ConfigError(
            "Select distinct XYZ rows starting at 1. Leave at least one atom outside."
        )
    return [k - 1 for k in numbers]


def _prepare(req: _Plan) -> Row:
    """Expand every scan point and fragment on the server before approving any solve."""
    seed = _read(req)
    n = len(seed["symbols"])
    frames = [seed]
    if isinstance(req, (_Scan, _MECP)):
        if req.other == req.multiplicity or n < 2:
            raise ConfigError("Choose two different multiplicities and at least two atoms.")
        frames.append(_check({**seed, "multiplicity": req.other}))
    if isinstance(req, _Scan):
        moving = _indices(req.moving, n)
        if req.anchor > n or req.anchor - 1 in moving or req.end <= req.start:
            raise ConfigError(
                "Choose a fixed anchor outside the moving group and increasing distances."
            )
        p = np.asarray(seed["positions"])
        ray = p[moving[0]] - p[req.anchor - 1]
        length = np.linalg.norm(ray)
        frames = []
        for d in np.linspace(req.start, req.end, req.count):
            xyz = p.copy()
            xyz[moving] += ray * (d / length - 1)
            for mult in (req.multiplicity, req.other):
                frames.append(_check({**seed, "multiplicity": mult, "positions": xyz.tolist()}))
    if isinstance(req, _Binding):
        ligand = _indices(req.ligand, n)
        for keep, charge, spin in [
            (False, req.charge - req.ligand_charge, req.residue_spin),
            (True, req.ligand_charge, req.ligand_spin),
        ]:
            ids = [i for i in range(n) if (i in ligand) == keep]
            frames.append(
                _check(
                    {
                        "symbols": [seed["symbols"][i] for i in ids],
                        "positions": [seed["positions"][i] for i in ids],
                        "charge": charge,
                        "multiplicity": spin,
                    }
                )
            )
    if isinstance(req, _Active) and (
        req.method != "HF"
        or len(set(req.targets)) != len(req.targets)
        or any(
            t.split()[0] not in seed["symbols"] or not re.fullmatch(r"[A-Z][a-z]? [1-4][spd]", t)
            for t in req.targets
        )
    ):
        raise ConfigError("Use an HF reference and distinct element shells present in the XYZ.")
    return {**req.model_dump(exclude={"xyz"}), "frames": frames}


def _analysis(action: str, body: Row) -> Row:
    """Keep enumeration, generated inputs and external results separate from local runs."""
    if action == "states":
        report = metal_lab_design.enumerate_states(metal_lab_design.States.model_validate(body))
    elif action == "isomers":
        report = metal_lab_design.enumerate_isomers(metal_lab_design.Isomers.model_validate(body))
    elif action == "soc-input":
        req = _SOC.model_validate(body)
        report = _provider("metal_soc_module").template({**_read(req), "roots": req.roots})
    else:
        data = _Excerpt.model_validate(body)
        if not data.source.strip():
            raise ConfigError("Identify the external calculation and method.")
        report = _provider("metal_soc_module").analyze(data.block)
    return {"mode": action, "digest": digest(body), "plan": body, **report}


@routes.post("/states")
@routes.post("/isomers")
@routes.post("/soc-input")
@routes.post("/soc")
@routes.post("/review")
@routes.post("/start")
@routes.post("/status")
@routes.post("/cancel")
@routes.post("/recent")
@routes.post("/result")
def metal_lab() -> Row:
    """Require desktop origin and strict records for analysis, review and result replay."""
    body = visuals.desktop_body(256 * 1024)
    action = request.path.rsplit("/", 1)[1]
    try:
        if action in {"states", "isomers", "soc", "soc-input"}:
            return _analysis(action, body)
        session: Session = current_app.extensions["metal_lab_jobs"]
        if action == "recent":
            if body:
                raise ConfigError("List this session without arguments.")
            return {"jobs": session.recent()}
        if action in {"review", "start"}:
            start = _Start.model_validate(body) if action == "start" else None
            plan = start.plan if start else _ADAPTER.validate_python(body)
            spec = _prepare(plan)
            source = {"spec": spec, "plan": plan.model_dump()}
            key = digest(source)
            if start:
                if body["confirm"] is not True:
                    raise ConfigError("Confirm this exact local calculation.")
                return session.start(spec, key, start.approval)
            return {
                **session.review(spec, key, source),
                "digest": key,
                "plan": source["plan"],
                "states": [
                    {k: v for k, v in state.items() if k != "positions"}
                    for state in spec["frames"][: 3 if plan.mode == "binding" else 2]
                ],
            }
        job = _Job.model_validate(body)
        if action == "status":
            return session.status(job.id)
        if action == "cancel":
            return session.cancel(job.id)
        source = session.source_for(job.id)
        if digest(source) != session.binding_for(job.id):
            raise ConfigError("The retained source differs from the reviewed calculation.")
        data = session.result(job.id)
        report = metal_lab_result.report(source["spec"], session.review_for(job.id), data)
        return {
            "id": job.id,
            "mode": source["spec"]["mode"],
            "digest": digest(source),
            "plan": source["plan"],
            "evidence": data,
            **report,
        }
    except (
        ValueError,
        TypeError,
        OverflowError,
        RecursionError,
        KeyError,
        IndexError,
        AttributeError,
    ):
        raise ConfigError("Check the metal settings, atom rows and electronic state.") from None
