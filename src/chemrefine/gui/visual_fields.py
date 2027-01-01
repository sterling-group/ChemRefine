"""Validate molecular Gaussian cube grids before creating any client-side surfaces."""

from __future__ import annotations

import base64
import hashlib
import math
import re
from typing import Any, Literal

import numpy as np
from ase.data import chemical_symbols
from pydantic import BaseModel, ConfigDict, Field

from chemrefine.errors import ConfigError
from chemrefine.quantities import BOHR_TO_ANGSTROM

Row = dict[str, Any]
MIB = 1024 * 1024
_CUBE = 24 * MIB
_LIMIT = 2_097_152
_INT = re.compile(r"[+-]?[0-9]{1,8}")
_REAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eEdD][+-]?[0-9]{1,4})?")


class FieldFile(BaseModel):
    """Select a dataset by file order. Only the user can assign the field's meaning."""

    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)
    kind: Literal["orbital", "homo", "lumo", "density", "spin", "esp"]
    cube: str = Field(min_length=1, max_length=_CUBE)
    potential: str | None = Field(default=None, min_length=1, max_length=_CUBE)
    dataset: int = Field(ge=1, le=64, default=1)


def _integer(text: str) -> int:
    """Disallow Python-specific number syntaxes and excessively large sizes."""
    if not _INT.fullmatch(text):
        raise ValueError
    return int(text)


def scalar(text: str) -> float:
    """Parse finite decimal numbers, including Fortran exponents."""
    if len(text) > 48 or not _REAL.fullmatch(text):
        raise ValueError
    v = float(text.replace("D", "E").replace("d", "e"))
    if not math.isfinite(v) or abs(v) > 1e20:
        raise ValueError
    return v


def _read(text: str, selection: int) -> Row:
    """Read X/Y/Z Gaussian cube layout, with Z fastest and interleaved channels."""
    if not text.isascii() or len(text) > _CUBE or "\x00" in text:
        raise ValueError
    # Never materialize a potentially enormous list of individual data strings.
    lines = iter(re.finditer(r"[^\n]*\n", text + "\n"))

    def line() -> str:
        """Read one bounded header line."""
        part = next(lines).group()
        if len(part) > 8192:
            raise ValueError
        return part.strip()

    notes = (line() + " " + line()).upper()
    loops = re.findall(r"(?:OUTER|MIDDLE|INNER)\s+LOOP\s*:\s*([A-Z])", notes)
    if loops and loops != ["X", "Y", "Z"]:
        raise ConfigError("Use X, Y, Z loop order with Z changing fastest.")
    head = line().split()
    if len(head) not in (4, 5):
        raise ValueError
    count = _integer(head[0])
    if not 1 <= abs(count) <= 1500:
        raise ValueError
    nval = _integer(head[4]) if len(head) == 5 else 1
    shape = []
    units = []
    for axis in range(3):
        n, *vector = line().split()
        shape.append(_integer(n))
        v = list(map(scalar, vector))
        if len(v) != 3 or any(c != 0 for i, c in enumerate(v) if i != axis) or v[axis] <= 0:
            raise ConfigError("Use a cube with positive X, Y and Z aligned grid vectors.")
        units.append(v[axis])
    if not (all(n < 0 for n in shape) or all(n > 0 for n in shape)):
        raise ConfigError("Cube grid counts must use one coordinate convention.")
    factor = BOHR_TO_ANGSTROM if shape[0] > 0 else 1.0
    shape = list(map(abs, shape))
    size = math.prod(shape)
    if size > _LIMIT or not all(2 <= n <= 512 for n in shape):
        raise ConfigError("Use 2 to 512 points per axis and at most 2,097,152 grid points.")
    origin = [scalar(v) * factor for v in head[1:4]]
    units = [v * factor for v in units]
    if min(units) < 1e-7 or max(units) > 1e3 or max(map(abs, origin)) > 1e5:
        raise ValueError
    atoms = []
    for _ in range(abs(count)):
        z, charge, x, y, w = line().split()
        index = _integer(z)
        scalar(charge)
        xyz = [scalar(q) * factor for q in (x, y, w)]
        if not 1 <= index < len(chemical_symbols) or max(map(abs, xyz)) > 1e5:
            raise ValueError
        atoms.append([chemical_symbols[index], *xyz])
    tokens = (t.group() for row in lines for t in re.finditer(r"\S+", row.group()))
    ids = None
    if count < 0:
        if nval != 1:
            raise ValueError
        nval = _integer(next(tokens))
        if not 1 <= nval <= 64:
            raise ValueError
        ids = [_integer(next(tokens)) for _ in range(nval)]
        if len(set(ids)) != nval:
            raise ValueError
    if not 1 <= selection <= nval <= 64:
        raise ConfigError("Choose an available cube dataset by its one-based position.")
    if size * nval > _LIMIT * 2:
        raise ConfigError("Split large orbital files into single-dataset cubes.")
    # scalar() rejects non-finite values and bounds the magnitude below float32 overflow.
    values = np.fromiter((scalar(v) for v in tokens), dtype="<f4", count=size * nval)
    if next(tokens, None) is not None:
        raise ValueError
    field = values[selection - 1 :: nval]
    return {
        "shape": shape,
        "origin": origin,
        "units": units,
        "atoms": atoms,
        "coordinate_unit": "Bohr" if factor != 1.0 else "Å",
        "datasets": nval,
        "orbital_id": ids[selection - 1] if ids else None,
        "minimum": float(field.min()),
        "maximum": float(field.max()),
        "digest": hashlib.sha256(text.encode("ascii")).hexdigest(),
        "data": base64.b64encode(field.tobytes()).decode("ascii"),
    }


def field_data(req: FieldFile) -> Row:
    """Reject mismatched maps and return a single validated scalar field in grid order."""
    if (req.kind == "esp") != (req.potential is not None):
        raise ConfigError("A potential map needs both the density cube and its potential cube.")
    try:
        main = _read(req.cube, req.dataset)
        other = _read(req.potential, 1) if req.potential else None
    except (ValueError, StopIteration):
        raise ConfigError(
            "Invalid cube. Check the atom block, grid and all scalar values."
        ) from None
    if other is not None:
        if other["datasets"] != 1 or any(
            main[k] != other[k] for k in ("shape", "atoms", "origin", "units")
        ):
            raise ConfigError(
                "The potential must be a single field with the same axes, origin, "
                "grid and atom coordinates as the density."
            )
        span = max(abs(other["minimum"]), abs(other["maximum"]))
        if not span:
            raise ConfigError("The potential has no nonzero values.")
        main.update(potential=other["data"], potential_digest=other["digest"], span=span)
    if main["minimum"] == main["maximum"]:
        raise ConfigError("A constant cube has no isosurface.")
    if req.kind in {"density", "esp"} and main["minimum"] < 0:
        raise ConfigError("Electron density must be nonnegative. Check the selected field.")
    peak = max(abs(main["minimum"]), abs(main["maximum"]))
    default = {"density": 0.001, "esp": 0.001, "spin": 0.003}.get(req.kind, 0.02)
    start = (
        default
        if main["minimum"] < default < main["maximum"]
        or main["minimum"] < -default < main["maximum"]
        else (
            abs((main["maximum"] + main["minimum"]) / 2)
            if main["minimum"] * main["maximum"] > 0
            else peak / 4
        )
    )
    return dict(main, kind=req.kind, dataset=req.dataset, level=start)
