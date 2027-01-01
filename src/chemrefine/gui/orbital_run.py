"""Review and optionally compute local single-point orbitals, one molecule at a time."""

from __future__ import annotations

import importlib
import json
import math
import secrets
import subprocess
import tempfile
import threading
import time
from itertools import combinations
from pathlib import Path
from typing import Annotated, Any, Literal

from ase.data import atomic_numbers
from flask import Blueprint, current_app, request
from pydantic import Field, ValidationError

from chemrefine import compute, io, runtime
from chemrefine import remote_wire as wire
from chemrefine.calculation_request import Molecule
from chemrefine.engines.api import ENGINES
from chemrefine.errors import ConfigError
from chemrefine.gui.frontier import linked_result
from chemrefine.quantities import HARTREE_TO_EV

routes = Blueprint("orbital_run", __name__, url_prefix="/api/orbital-run")
Row = dict[str, Any]
# scan_quantum shares this limit with orbital previews on the same desktop.
WORKER_LOCK = threading.Lock()
_PENDING = "orbital_review"
_Coord = Annotated[float, Field(ge=-1e4, le=1e4, allow_inf_nan=False)]
_Point = Annotated[list[_Coord], Field(min_length=3, max_length=3)]


class _Spec(wire.Record):
    """Numeric geometry in angstrom, never a filename, command, template or backend override."""

    symbols: list[str] = Field(min_length=1, max_length=24)
    positions: list[_Point] = Field(min_length=1, max_length=24)
    charge: int = Field(ge=-4, le=4)
    multiplicity: int = Field(ge=1, le=7)
    method: Literal["HF", "PBE"]
    basis: Literal["STO-3G", "def2-SVP"]


def checked_spec(body: Row) -> Row:
    """Check one isolated molecule, reused by scan_quantum for every input geometry."""
    try:
        req = _Spec.model_validate(body)
    except ValidationError:
        raise ConfigError(
            "Use up to 24 atoms, charge -4 to 4, multiplicity 1 to 7 and a listed method and basis."
        ) from None
    if len(req.symbols) != len(req.positions) or any(
        not 1 <= atomic_numbers.get(s, 0) <= 18 for s in req.symbols
    ):
        raise ConfigError("Supply one XYZ position per atom, using elements H to Ar.")
    electrons = sum(atomic_numbers[s] for s in req.symbols) - req.charge
    if not 1 <= electrons <= 120:
        raise ConfigError("The desktop preview supports 1 to 120 electrons.")
    if any(not 0.3 <= math.dist(a, b) <= 12 for a, b in combinations(req.positions, 2)):
        raise ConfigError("Check the geometry. All atomic separations must be 0.30 to 12 Å.")
    try:
        Molecule(
            symbols=tuple(req.symbols),
            positions_angstrom=tuple((x, y, z) for x, y, z in req.positions),
            charge=req.charge,
            multiplicity=req.multiplicity,
        )
    except ValidationError:
        raise ConfigError("Check the electron count, charge and spin multiplicity.") from None
    return req.model_dump()


def run_worker(spec: Row, version: str | None) -> Row:
    """Run validated orbital or scan_quantum inputs in the same isolated, bounded CPU worker."""
    runtime.require_execution()
    modules = [cls.orbital_module for cls in ENGINES.values() if hasattr(cls, "orbital_module")]
    if len(modules) != 1:
        raise ConfigError("A single registered local orbital engine is required.")
    module = importlib.import_module(modules[0])
    if not module.__file__:
        raise ConfigError("The orbital engine script is missing. Repair this installation.")
    command = [module.launcher(), "-I", "-B", module.__file__]
    timeout = module.TIMEOUT_S
    with io.user_write(Path(tempfile.gettempdir())), tempfile.TemporaryDirectory() as folder:
        threads = str(module.CORES)
        env = {
            "HOME": folder,
            "TMPDIR": folder,
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": threads,
            "OPENBLAS_NUM_THREADS": threads,
            "MKL_NUM_THREADS": threads,
            "BLIS_NUM_THREADS": threads,
            "NUMEXPR_NUM_THREADS": threads,
            "VECLIB_MAXIMUM_THREADS": threads,
        }
        try:
            proc = subprocess.run(  # noqa: S603 - fixed engine script, data only on stdin
                command,
                cwd=folder,
                env=env,
                timeout=timeout,
                input=json.dumps({"spec": spec, "version": version, "ev": HARTREE_TO_EV}).encode(),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise ConfigError(
                f"Local calculation exceeded {timeout} seconds and was stopped."
            ) from None
        except OSError:
            raise ConfigError("Unable to start the local orbital engine.") from None
    if proc.returncode:
        raise ConfigError("The local orbital worker failed. Check the engine installation.")
    result = compute.decode_object(proc.stdout)
    if "error" in result:
        raise ConfigError(result["error"])
    return result


@routes.post("/review", defaults={"run": False})
@routes.post("/run", defaults={"run": True})
def orbitals(run: bool) -> Row:
    """Bind one explicit confirmation to the latest review in this authenticated session."""
    if (
        not current_app.config["CHEMREFINE_DESKTOP"]
        or request.remote_addr != "127.0.0.1"
        or not request.host.startswith("127.0.0.1:")
        or request.origin != f"http://{request.host}"
        or request.mimetype != "application/json"
        or request.args
        or not 0 < (request.content_length or 0) <= 16384
    ):
        raise ConfigError("Review a small molecule from the local desktop.")
    body = compute.decode_object(request.get_data(cache=False))
    if run:
        approval = body.pop("approval", None)
        confirmed = body.pop("confirm", None)
    spec = checked_spec(body)
    if not WORKER_LOCK.acquire(blocking=False):
        raise ConfigError("A local orbital calculation is in progress. Try again when it finishes.")
    try:
        if run:
            previous = current_app.extensions.get(_PENDING)
            if (
                confirmed is not True
                or not previous
                or approval != previous[0]
                or spec != previous[1]
                or time.monotonic() >= previous[2]
            ):
                raise ConfigError(
                    "Review this geometry and settings, then confirm within 5 minutes."
                )
            del current_app.extensions[_PENDING]
            return linked_result(run_worker(spec, previous[3]), spec)
        current_app.extensions.pop(_PENDING, None)
        info = run_worker(spec, None)
        token = secrets.token_hex(32)
        current_app.extensions[_PENDING] = (
            token,
            spec,
            time.monotonic() + 300,
            info["engine_version"],
        )
        return {**info, "approval": token}
    finally:
        WORKER_LOCK.release()
