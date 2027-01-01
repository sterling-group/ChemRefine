"""Prepare an explicitly reviewed grid of isolated, non-executing CPU study inputs."""

from __future__ import annotations

import hashlib
import itertools
import math
import os
import secrets
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import Field

from chemrefine import io, portable_files, workflows
from chemrefine import remote_wire as wire
from chemrefine.calculation_request import Molecule
from chemrefine.catalog_models import canonical, digest
from chemrefine.config import Config
from chemrefine.engines.api import get_engine
from chemrefine.errors import ConfigError
from chemrefine.scientific.inputs import Frame, iter_frames

Row = dict[str, Any]
_Method = Annotated[str, Field(pattern=r"^[a-zA-Z0-9+*(),.-]{1,36}$")]
_LIMIT = 1024
_MAX_GRID_BYTES = 64 * 1024**2


class Medium(wire.Record):
    """A display label and relative permittivity. The gas phase has no solvent."""

    name: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9 ._()+-]{0,31}$")
    dielectric: float | None = Field(allow_inf_nan=False, gt=1, le=1e6)


class Sweep(wire.Record):
    """Parameters under review. No executable text, paths or providers are accepted."""

    xyz: str = Field(min_length=1, max_length=2**20)
    methods: list[_Method] = Field(min_length=1, max_length=16)
    bases: list[_Method] = Field(min_length=1, max_length=16)
    media: list[Medium] = Field(min_length=1, max_length=16)
    charges: list[Annotated[int, Field(ge=-100, le=100)]] = Field(min_length=1, max_length=12)
    spins: list[Annotated[int, Field(ge=1, le=101)]] = Field(min_length=1, max_length=12)
    cores: int = Field(ge=1, le=128)


def _seeds(spec: Sweep) -> list[Frame]:
    """Read ordered XYZ frames, bound the Cartesian product and reject ambiguous choices."""
    dims: list[list[Any]] = [
        [s.lower() for s in spec.methods],
        [s.lower() for s in spec.bases],
        [s.name.strip().lower() for s in spec.media],
        [s.dielectric for s in spec.media],
        spec.spins,
        spec.charges,
    ]
    if any(len(set(d)) != len(d) for d in dims):
        raise ConfigError("Remove repeated methods, bases, electronic states or media.")
    for solvent in spec.media:
        if (solvent.name.strip().lower() == "gas") != (solvent.dielectric is None):
            raise ConfigError(
                "Use gas for a vacuum calculation. Supply a dielectric for each solvent."
            )
    n = math.prod(map(len, [*dims[:2], *dims[3:]]))
    seeds = []
    for frame in iter_frames("input.xyz", spec.xyz.strip().encode() + b"\n"):
        if frame.cell_angstrom is not None or any(frame.pbc):
            raise ConfigError("Use isolated molecules without periodic cells.")
        if (
            len(frame.symbols) > 1500
            or max(abs(n) for point in frame.positions_angstrom for n in point) > 1e5
        ):
            raise ConfigError(
                "Use at most 1,500 atoms per isolated structure and check coordinate units."
            )
        if len(set(frame.positions_angstrom)) != len(frame.symbols):
            raise ConfigError("Check coincident atoms before creating a study.")
        seeds.append(frame)
        if len(seeds) * n > _LIMIT:
            raise ConfigError("Reduce the selection to at most 1,024 combinations.")
    if not seeds:
        raise ConfigError("Supply at least one XYZ structure.")
    return seeds


def _files(
    engine: str, spec: Sweep, mol: Molecule, method: str, basis: str, solvent: Medium
) -> dict[str, str]:
    """Adapt the installed reference engine's recipe while isolating every case."""
    recipe = getattr(get_engine(engine), "study_recipe", None)
    if recipe is None:
        raise ConfigError("The reference engine has no sweep adapter.")
    options, template = recipe(method, basis, symbols=mol.symbols, dielectric=solvent.dielectric)
    raw = {
        "template_dir": "./templates",
        "output_dir": "./outputs",
        "input": "./step1.xyz",
        "charge": mol.charge,
        "multiplicity": mol.multiplicity,
        "max_cores": spec.cores,
        "max_gpus": 0,
        "dispatch": "local",
        "steps": [
            {
                "step": 1,
                "engine": engine,
                "operation": "sp",
                "options": {**options, "cores": spec.cores},
                "sample": {"method": "min", "count": 1},
            }
        ],
        "role_plan": workflows.single_point_roles(),
    }
    Config.model_validate(raw)
    return {
        "input.yaml": yaml.safe_dump(raw, sort_keys=False),
        "step1.xyz": mol.to_xyz(),
        "templates/step1.py": template,
    }


def grid(spec: Sweep) -> tuple[Row, list[dict[str, str]]]:
    """Build reproducible inputs in memory and show every excluded electronic state."""
    seeds = _seeds(spec)
    engine = yaml.safe_load(workflows.water_inputs()["input.yaml"])["steps"][0]["engine"]
    rows: list[Row] = []
    files: list[dict[str, str]] = []
    total = 0
    seen: set[str] = set()
    for i, method, basis, medium, q, m in itertools.product(
        range(len(seeds)), spec.methods, spec.bases, spec.media, spec.charges, spec.spins
    ):
        frame = seeds[i]
        case: Row = {
            "frame": i + 1,
            "charge": q,
            "spin": m,
            "method": method,
            "basis": basis,
            "medium": medium.name,
            "dielectric": medium.dielectric,
        }
        rows.append(case)
        try:
            frame.require_isolated(charge=q, multiplicity=m)
        except ValueError:
            case["reason"] = "Electron count or source metadata conflicts with this state."
            continue
        mol = Molecule(
            symbols=frame.symbols,
            positions_angstrom=frame.positions_angstrom,
            charge=q,
            multiplicity=m,
        )
        data = _files(engine, spec, mol, method, basis, medium)
        size = sum(len(v.encode()) for v in data.values())
        total += size
        if total > _MAX_GRID_BYTES:
            raise ConfigError("Choose a smaller grid. The generated inputs exceed 64 MiB.")
        key = digest(data)
        if key in seen:
            case["reason"] = "Identical input already included."
            continue
        seen.add(key)
        case.update(case=f"case-{len(files) + 1:04d}", sha256=key)
        files.append(data)
    return {
        "engine": engine,
        "cores": spec.cores,
        "rows": rows,
        "ready": len(files),
        "skipped": len(rows) - len(files),
        "source_sha256": hashlib.sha256(spec.xyz.encode()).hexdigest(),
    }, files


def destination(folder: str, kind: str) -> Path:
    """Create a unique private directory inside a user-selected existing parent."""
    parent = Path(io.expand_home(folder))
    if not parent.is_absolute() or "\0" in folder or not io.dir_there(parent):
        raise ConfigError("Choose an existing destination folder on this computer.")
    dest = parent / ("ChemRefine-" + kind + "-" + secrets.token_hex(5))
    with io.user_write(dest):
        portable_files.mkdir_private(dest)
    return dest


def save_file(path: Path, body: bytes) -> None:
    """Never replace or adopt existing results or saved data."""
    with (
        io.user_write(path),
        os.fdopen(portable_files.open_private(path, exclusive=True), "wb") as f,
    ):
        f.write(body)


def materialize(folder: str, report: Row, files: list[dict[str, str]]) -> Row:
    """Publish reviewed inputs to new directories without launching any calculation."""
    if not files:
        raise ConfigError("The grid has no eligible cases to write.")
    dest = destination(folder, "sweep")
    for i, data in enumerate(files, 1):
        workflows.write_study(data, dest / f"case-{i:04d}")
    save_file(dest / "cases.json", canonical(report))
    return {"folder": str(dest), "count": len(files)}
