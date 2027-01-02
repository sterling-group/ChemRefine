"""Review, run and analyze finite molecular trajectories in one private desktop session."""

from __future__ import annotations

import importlib
import math
from contextvars import ContextVar
from itertools import islice
from typing import Annotated, Any, Literal

import numpy as np
from ase import units
from ase.data import atomic_masses, atomic_numbers
from flask import Blueprint, current_app, request
from pydantic import Field
from scipy.spatial.distance import pdist

from chemrefine import remote_wire as wire
from chemrefine import runtime
from chemrefine.catalog_models import digest
from chemrefine.engines.api import ENGINES
from chemrefine.errors import ConfigError
from chemrefine.gui import atomistic_analysis, atomistic_worker, electronic_jobs, visuals
from chemrefine.quantities import HARTREE_TO_EV, HARTREE_TO_KJMOL
from chemrefine.scientific.inputs import check_electrons, iter_frames

routes = Blueprint("atomistic", __name__, url_prefix="/api/atomistic")
Row = dict[str, Any]
_METHOD: ContextVar[str] = ContextVar("atomistic_method")


class Session(electronic_jobs.Session):
    """Bind the force provider to each request while sharing the window's launch ledger."""

    def command(self) -> tuple[str, ...]:
        """Only host-selected engine modules and launchers can enter the command line."""
        runtime.require_execution()
        method = _METHOD.get()
        exe, args = runtime.python(), ()
        if method in ("ab_initio", "neural"):
            available = [
                importlib.import_module(cls.atomistic_module)
                for cls in ENGINES.values()
                if hasattr(cls, "atomistic_module")
            ]
            selected = [m for m in available if method == m.KIND]
            if len(selected) != 1:
                raise ConfigError("One installed adapter is required for this potential.")
            exe, *extra = selected[0].command()
            args = tuple(extra)
        return exe, "-I", "-B", atomistic_worker.__file__, *args

    def review(self, spec: Row, binding: str, source: Row | None = None) -> Row:
        """Prepare the chosen field, without starting dynamics or evaluating a force."""
        token = _METHOD.set(spec["method"])
        try:
            return super().review(spec, binding, source)
        finally:
            _METHOD.reset(token)

    def start(self, spec: Row, binding: str, approval: str) -> Row:
        """Re-resolve the reviewed interpreter and pinned model before dispatch."""
        token = _METHOD.set(spec["method"])
        try:
            return super().start(spec, binding, approval)
        finally:
            _METHOD.reset(token)


class Plan(wire.Record):
    """Finite, isolated simulation with one distance coordinate, or an ordered XYZ series."""

    xyz: str = Field(min_length=1, max_length=2_000_000)
    method: Literal["mmff", "lj", "ab_initio", "neural", "trajectory"]
    charge: int = Field(default=0, ge=-4, le=4)
    multiplicity: int = Field(default=1, ge=1, le=7)
    basis: Literal["STO-3G", "def2-SVP"] = "STO-3G"
    epsilon: float = Field(default=0.0103, gt=0, le=2)
    sigma: float = Field(default=3.4, ge=0.3, le=10)
    steps: int = Field(default=500, ge=1, le=40_000)
    dt: float = Field(default=0.5, ge=0.001, le=1e6)
    temperature: float = Field(default=298.15, ge=1, le=2500)
    friction: float = Field(default=10, ge=0, le=500)
    stride: int = Field(default=2, ge=1, le=1000)
    seed: int = Field(default=812, ge=0, le=2**32 - 1)
    mode: Literal["plain", "meta", "umbrella"] = "plain"
    first: int = Field(default=1, ge=1, le=96)
    second: int = Field(default=2, ge=1, le=96)
    discard: int = Field(default=0, ge=0, le=39_999)
    centers: list[Annotated[float, Field(ge=0.3, le=50)]] = Field(
        default_factory=list, max_length=12
    )
    spring: float = Field(default=1, gt=0, le=100)
    height: float = Field(default=0.005, gt=0, le=0.25)
    width: float = Field(default=0.05, ge=0.005, le=2)
    pace: int = Field(default=25, ge=1, le=10000)
    bins: int = Field(default=25, ge=4, le=100)
    cutoff: float = Field(default=0.1, ge=0.001, le=10)


class _Start(wire.Record):
    """A one-time approval restricted to the exact source and simulation parameters."""

    plan: Plan
    approval: wire.Digest
    confirm: Literal[True]


class _Job(wire.Record):
    """Current window handle, never a path."""

    id: str = Field(pattern="^[0-9a-f]{24}$")


class _Movie(_Job):
    """Export one window as an animation and retain all numerical samples."""

    folder: str = Field(min_length=1, max_length=4096)
    digest: wire.Digest
    window: int = Field(ge=0, lt=12)
    fps: int = Field(ge=1, le=30)
    confirm: Literal[True]


def prepare(plan: Plan) -> tuple[Row, Row]:
    """Validate atom order, physical state, units, and total work across all windows."""
    external = plan.method == "trajectory"
    frames = list(islice(iter_frames("input.xyz", plan.xyz.encode()), 802 if external else 2))
    first = frames[0]
    n = len(first.symbols)
    if not 2 <= n <= 96 or not (2 <= len(frames) <= 801 if external else len(frames) == 1):
        raise ConfigError("Use 2-96 atoms and one XYZ frame, or import 2-801 recorded frames.")
    if max(plan.first, plan.second) > n or plan.first == plan.second:
        raise ConfigError("Choose two different atom rows, numbered from one.")
    for f in frames:
        if (
            f.source_format != "xyz"
            or f.cell_angstrom is not None
            or any(f.pbc)
            or f.symbols != first.symbols
            or f.isotopes
            or f.masses
        ):
            raise ConfigError("Use plain XYZ with fixed atom order, natural masses and no cell.")
        if not external and (
            f.charge not in (None, plan.charge) or f.multiplicity not in (None, plan.multiplicity)
        ):
            raise ConfigError("The XYZ charge or multiplicity differs from the selected state.")
        points = np.array(f.positions_angstrom)
        if np.max(np.abs(points)) > 1e4 or pdist(points).min() < 0.25:
            raise ConfigError("Check length units and overlapping atoms in the XYZ input.")
    if external:
        if plan.mode != "plain":
            raise ConfigError("Recorded frames cannot be assigned a simulated bias.")
        steps, stride = len(frames) - 1, 1
    else:
        steps, stride = plan.steps, plan.stride
        if plan.dt > (5 if plan.method == "lj" else 1):
            raise ConfigError("Use at most 1 fs for molecules or 5 fs for the 12-6 potential.")
        if plan.method == "lj":
            if len(set(first.symbols)) != 1 or plan.charge or plan.multiplicity != 1:
                raise ConfigError("The 12-6 model supports one neutral species without spin.")
        else:
            check_electrons(first.symbols, plan.charge, plan.multiplicity)
            if plan.method != "ab_initio" and plan.multiplicity != 1:
                raise ConfigError("Use a closed-shell molecule with this force field.")
            if plan.method == "neural" and plan.charge:
                raise ConfigError("Use a neutral molecule with this potential.")
        if plan.method == "ab_initio" and (
            n > 16 or any(atomic_numbers[s] > 18 for s in first.symbols)
        ):
            raise ConfigError("Use at most 16 atoms from H through Ar for local ab initio MD.")
    if steps % stride or steps <= plan.discard:
        raise ConfigError("Save at equal intervals through the final step. Leave production steps.")
    if plan.mode != "plain" and not plan.friction:
        raise ConfigError("Enhanced sampling requires a positive Langevin friction.")
    windows = 1
    if plan.mode == "umbrella":
        windows = len(plan.centers)
        if windows < 2 or plan.centers != sorted(set(plan.centers)):
            raise ConfigError("Set 2-12 distinct umbrella centers in increasing order.")
    if plan.mode == "meta" and not 1 <= (steps - plan.discard) // plan.pace <= 500:
        raise ConfigError("Choose a deposition interval giving 1-500 production hills.")
    limit = {"ab_initio": 200, "neural": 4000}.get(plan.method, 40_000)
    if steps * windows > limit:
        raise ConfigError(f"Choose up to {limit} time steps across all windows for this method.")
    count = (1 + steps // stride) * windows
    if count > 801 or count * n > 32_000:
        raise ConfigError("Keep at most 801 frames and 32,000 atom positions. Increase the stride.")
    ev_kj = HARTREE_TO_KJMOL / HARTREE_TO_EV
    spec = {
        **plan.model_dump(exclude={"xyz"}),
        "symbols": list(first.symbols),
        "positions": [list(p) for p in first.positions_angstrom],
        "masses": [float(atomic_masses[atomic_numbers[s]]) for s in first.symbols],
        "steps": steps,
        "stride": stride,
        "fs": units.fs,
        "kb": units.kB,
        "ev_kj": ev_kj,
        "kcal_ev": 4.184 / ev_kj,
    }
    if not all(math.isfinite(x) and x > 0 for x in spec["masses"]):
        raise ConfigError("No finite natural mass for one or more atoms.")
    source = {"spec": spec, "plan": plan.model_dump(), "xyz_sha256": first.source_digest}
    if external:
        spec = {**spec, "series": [[list(p) for p in f.positions_angstrom] for f in frames]}
    return spec, source


def _result(session: Session, key: str) -> Row:
    """Recompute diagnostics on server-held coordinates and pin them to the review."""
    source = session.source_for(key)
    data = session.result(key)
    review = session.review_for(key)
    if any(data.get(k) != v for k, v in review.items()) or digest(source) != session.binding_for(
        key
    ):
        raise ConfigError("The force provider or source differs from the reviewed input.")
    analysis = atomistic_analysis.analyze(source["spec"], data)
    return {"id": key, "source": source, "data": data, "digest": digest(source), **analysis}


@routes.post("/review")
@routes.post("/start")
@routes.post("/recent")
@routes.post("/status")
@routes.post("/cancel")
@routes.post("/result")
@routes.post("/movie")
def atomistic() -> Row:
    """Require loopback desktop credentials and confirmation before running or writing."""
    body = visuals.desktop_body(3 * 1024**2)
    session: Session = current_app.extensions["atomistic_jobs"]
    action = request.path.rsplit("/", 1)[1]
    try:
        if action == "recent":
            if body:
                raise ConfigError("List trajectories without parameters.")
            return {"jobs": session.recent()}
        if action in {"review", "start"}:
            start = _Start.model_validate(body) if action == "start" else None
            plan = start.plan if start else Plan.model_validate(body)
            spec, source = prepare(plan)
            if start:
                if body["confirm"] is not True:
                    raise ConfigError("Confirm the exact reviewed trajectory.")
                return session.start(spec, digest(source), start.approval)
            return {**session.review(spec, digest(source), source), "source": source}
        if action == "movie":
            from chemrefine.gui import atomistic_movie

            movie = _Movie.model_validate(body)
            report = _result(session, movie.id)
            if (
                body["confirm"] is not True
                or movie.digest != report["digest"]
                or movie.window >= len(report["data"]["windows"])
            ):
                raise ConfigError("Confirm the selected trajectory and window before saving.")
            return atomistic_movie.save(movie.folder, report, movie.window, movie.fps)
        job = _Job.model_validate(body)
        if action == "cancel":
            return session.cancel(job.id)
        if action == "status":
            return session.status(job.id)
        return _result(session, job.id)
    except (ValueError, TypeError, IndexError, KeyError, OverflowError, RecursionError):
        raise ConfigError("Check XYZ format, electron count and simulation parameters.") from None
