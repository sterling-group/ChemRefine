"""Private desktop routes for electronic analysis of small grids and imported tables."""

from __future__ import annotations

import base64
import hashlib
from typing import Any, Literal

import numpy as np
from flask import Blueprint
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from chemrefine.errors import ConfigError
from chemrefine.gui import orbital_lab, visuals
from chemrefine.gui.bonding_tables import table_data
from chemrefine.gui.visual_fields import MIB, FieldFile, field_data
from chemrefine.quantities import BOHR_TO_ANGSTROM

routes = Blueprint("bonding", __name__, url_prefix="/api/bonding")
Row = dict[str, Any]
Grid = NDArray[np.float64]
_FERMI = (3 * np.pi**2) ** (1 / 3)


class _Request(BaseModel):
    """Keep inputs bounded and local. No filesystem paths or executable selections."""

    model_config = ConfigDict(
        strict=True, extra="forbid", allow_inf_nan=False, hide_input_in_errors=True
    )


class _Table(_Request):
    """A single named delimited table or second-order block."""

    kind: str = Field(max_length=24)
    text: str = Field(min_length=1, max_length=512 * 1024)


class _Field(_Request):
    """A matched grid pair, one field or an existing Orbital lab density."""

    kind: Literal["nci", "igmh", "elf", "lol", "nocv"]
    cube: str | None = Field(default=None, min_length=1, max_length=24 * MIB)
    partner: str | None = Field(default=None, min_length=1, max_length=24 * MIB)
    lab: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    demo: bool = False
    fragments: bool = False


@routes.post("/table")
def table() -> Row:
    """Return numeric values and a digest, never the source document."""
    try:
        req = _Table.model_validate(visuals.desktop_body(2 * MIB))
        return table_data(req.kind, req.text)
    except ValidationError:
        raise ConfigError("Choose a supported analysis and up to 512 KiB of text.") from None


def _encode(values: Grid) -> str:
    """Match the existing viewer's packed little-endian float32 convention."""
    return base64.b64encode(values.astype("<f4").tobytes()).decode("ascii")


def _decode(record: Row, key: str = "data") -> Grid:
    """Use double precision for all derivatives of the validated source grid."""
    raw = np.frombuffer(base64.b64decode(record[key]), dtype="<f4")
    return raw.astype(np.float64).reshape(record["shape"])


def _demo() -> Row:
    """Construct an analytic two-centre density for the offline NCI demonstration."""
    axis = np.linspace(-6, 6, 49)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    centers = [-2.5, 2.5]
    rho = np.zeros_like(x)
    for center in centers:
        rho += np.exp(-((x - center) ** 2 + y**2 + z**2) / 2) / (2 * np.pi) ** 1.5
    data = _encode(rho)
    return {
        "source": "Synthetic Gaussian pair",
        "coordinate_unit": "Bohr",
        "shape": list(rho.shape),
        "origin": [-6 * BOHR_TO_ANGSTROM] * 3,
        "units": [0.25 * BOHR_TO_ANGSTROM] * 3,
        "atoms": [["H", c * BOHR_TO_ANGSTROM, 0, 0] for c in centers],
        "data": data,
        "digest": hashlib.sha256(base64.b64decode(data)).hexdigest(),
    }


def _sources(req: _Field) -> Row:
    """Resolve exactly one input path and verify units, atom order and grid alignment."""
    if req.fragments and req.kind != "igmh":
        raise ConfigError("The fragment option only applies to IGMH.")
    if req.lab or req.demo:
        if req.kind != "nci" or req.cube or req.partner or (req.lab and req.demo):
            raise ConfigError("Select a single density source for NCI.")
        return orbital_lab.density_field(req.lab) if req.lab else _demo()
    if not req.cube or (req.kind == "igmh" and not req.partner):
        raise ConfigError("Select all required cubes.")
    if req.partner and req.kind in ("nci", "nocv"):
        raise ConfigError("Select only one cube for this field.")
    if req.kind == "igmh" and not req.fragments:
        result = field_data(FieldFile(kind="esp", cube=req.cube, potential=req.partner))
    else:
        result = field_data(
            FieldFile(kind="orbital" if req.kind == "nocv" else "density", cube=req.cube)
        )
        if req.partner:
            second = field_data(FieldFile(kind="density", cube=req.partner))
            if second["datasets"] != 1 or any(
                result[k] != second[k] for k in ("shape", "atoms", "origin", "units")
            ):
                raise ConfigError("The two grids and atom lists must match.")
            result.update(second=second["data"], second_digest=second["digest"])
    if result["datasets"] != 1:
        raise ConfigError("Use only single-dataset cubes.")
    result["source"] = "Imported cube"
    return result


def _gradient(rho: Grid, info: Row) -> tuple[list[Grid], list[float]]:
    """Differentiate with spacings in bohr, independent of the cube coordinate convention."""
    if rho.size > 1_000_000 or min(rho.shape) < 5 or float(rho.min()) < 0:
        raise ConfigError("Use nonnegative density on at least 5 points per axis and ≤ 10⁶ points.")
    spacing = [s / BOHR_TO_ANGSTROM for s in info["units"]]
    return list(np.gradient(rho, *spacing, edge_order=2)), spacing


def _signed_density(
    rho: Grid, grad: list[Grid], spacing: list[float], keep: NDArray[np.bool_]
) -> Grid:
    """Map density by the sign of the middle Hessian eigenvalue on selected voxels."""
    hessian = np.empty((int(keep.sum()), 3, 3))
    for i in range(3):
        for j in range(i, 3):
            curvature = np.gradient(grad[i], spacing[j], axis=j, edge_order=2)
            hessian[:, i, j] = hessian[:, j, i] = curvature[keep]
    signed = np.zeros_like(rho)
    signed[keep] = np.sign(np.linalg.eigvalsh(hessian)[:, 1]) * rho[keep]
    return signed


def _igmh(a: Grid, info: Row) -> Grid:
    """Compute interfragment cancellation given two pre-partitioned Hirshfeld densities."""
    b = _decode(info, "second")
    del info["second"]
    rho = a + b
    grad, spacing = _gradient(rho, info)
    grad_a, _ = _gradient(a, info)
    grad_b, _ = _gradient(b, info)
    free = np.linalg.norm(grad_a, axis=0) + np.linalg.norm(grad_b, axis=0)
    delta = np.maximum(0, free - np.linalg.norm(grad, axis=0))
    keep = rho >= 1e-8
    delta[~keep] = 0
    signed = _signed_density(rho, grad, spacing, keep)
    info.update(
        potential=_encode(signed),
        span=0.03,
        points=int(keep.sum()),
        method="Two supplied Hirshfeld fragment densities · below 1e-8 e/bohr³ set to 0",
    )
    return delta


def _nci(rho: Grid, info: Row) -> Grid:
    """Calculate reduced gradients and Hessian signs on a low-density mask.

    The Hessian is assembled only for selected points. Cut surfaces at the mask
    boundaries and smooth interpolation by the renderer are visualization artifacts.
    """
    grad, spacing = _gradient(rho, info)
    keep = (rho >= 1e-8) & (rho <= 0.05)
    if not keep.any():
        raise ConfigError("No density in the NCI window from 1e-8 to 0.05 e/bohr³.")
    signed = _signed_density(rho, grad, spacing, keep)
    rdg = np.full_like(rho, 100)
    norm = np.linalg.norm([g[keep] for g in grad], axis=0)
    rdg[keep] = np.minimum(100, norm / (2 * _FERMI * rho[keep] ** (4 / 3)))
    info.update(
        potential=_encode(signed),
        span=0.03,
        points=int(keep.sum()),
        method="Finite differences · 1e-8 to 0.05 e/bohr³ · RDG capped and masked at 100",
    )
    return rdg


def _localization(rho: Grid, info: Row, kind: str) -> Grid:
    """Apply real closed-shell ELF or LOL using positive kinetic energy density in au."""
    grad, _ = _gradient(rho, info)
    tau = _decode(info, "second")
    del info["second"]
    active = rho >= 1e-8
    density = rho[active]
    tf = 0.3 * _FERMI**2 * density ** (5 / 3)
    out = np.zeros_like(rho)
    if kind == "elf":
        excess = tau[active] - np.linalg.norm([g[active] for g in grad], axis=0) ** 2 / (
            8 * density
        )
        info["negative_excess"] = int(np.count_nonzero(excess < 0))
        out[active] = 1 / (1 + (excess / tf) ** 2)
    else:
        out[active] = 1 / (1 + tau[active] / tf)
    info.update(
        method="Closed shell · positive kinetic density · below 1e-8 e/bohr³ set to 0",
        points=int(active.sum()),
    )
    return out


def _scatter(info: Row, grid: Grid) -> Row:
    """Bound the plot separately from the full-resolution field carried by the viewer."""
    signed = _decode(info, "potential")
    select = np.flatnonzero(grid <= 2.5 if info["kind"] == "nci" else grid > 0)
    sample = select[np.linspace(0, len(select) - 1, min(4000, len(select)), dtype=int)]
    return {
        "count": len(select),
        "points": np.column_stack([signed.flat[sample], grid.flat[sample]]).tolist(),
    }


def _analyze(req: _Field) -> Row:
    """Produce a signed viewer receipt with the source digests and evaluation convention."""
    info = _sources(req)
    kind = req.kind
    grid = _decode(info)
    info.update(kind=kind, method="Imported field · supplied values")
    if kind == "nci":
        grid = _nci(grid, info)
    elif req.fragments:
        grid = _igmh(grid, info)
    elif kind in ("elf", "lol"):
        if "second" in info:
            grid = _localization(grid, info, kind)
        elif grid.max() > 1:
            raise ConfigError("An imported ELF or LOL grid must lie between 0 and 1.")
    elif kind == "nocv":
        volume = float(np.prod(info["units"])) / BOHR_TO_ANGSTROM**3
        info.update(
            gain=float(grid[grid > 0].sum()) * volume, loss=-float(grid[grid < 0].sum()) * volume
        )
    else:
        info["span"] = min(0.03, info["span"])
    info["data"] = _encode(grid)
    low, high = float(grid.min()), float(grid.max())
    if low == high:
        raise ConfigError("No contour range. Check the field type and sampling region.")
    level = {"nci": 0.5, "igmh": 0.005, "nocv": 0.003, "elf": 0.8, "lol": 0.5}[kind]
    if kind == "nci" and low >= 2.5:
        raise ConfigError("No points below reduced gradient 2.5. Check density units and grid.")
    if not (low < level < high or low < -level < high):
        if kind == "nci":
            level = min((low + high) / 2, (low + 2.5) / 2, low + 0.2)
        else:
            level = abs(low + high) / 2 if low * high > 0 else max(-low, high) / 4
    info.update(level=level, minimum=low, maximum=high)
    scatter = _scatter(info, grid) if "potential" in info else None
    return {**visuals.field_reply(info), "scatter": scatter}


@routes.post("/field")
def field() -> Row:
    """Read or derive electronic fields without launching calculations or external tools."""
    try:
        return _analyze(_Field.model_validate(visuals.desktop_body(53 * MIB)))
    except ValidationError:
        raise ConfigError("Check the field selection and cube sizes (24 MiB each).") from None
