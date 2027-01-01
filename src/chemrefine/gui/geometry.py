"""Desktop geometry drafts and identity-aware paths. Never run a solver or change an input."""

from __future__ import annotations

import base64
import csv
import hmac
import io as streams
import math
import os
import secrets
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii
from flask import Blueprint, current_app, request
from pydantic import Field, ValidationError

from chemrefine import compute, io, portable_files
from chemrefine import remote_wire as wire
from chemrefine.catalog import Catalog, default_root
from chemrefine.catalog_models import Digest, canonical
from chemrefine.errors import ConfigError
from chemrefine.gui.reaction import Pick

routes = Blueprint("geometry", __name__, url_prefix="/api/geometry")
Row = dict[str, Any]
_Atom = Annotated[int, Field(ge=1, le=1500)]
_V = Annotated[float, Field(ge=-1e5, le=1e5, allow_inf_nan=False)]
_KINDS = ("", "xyz", "distance", "angle", "dihedral")


class Frame(wire.Record):
    """Isolated molecular geometry with optional electronic state."""

    symbols: list[str] = Field(min_length=1, max_length=1500)
    positions: list[Annotated[list[_V], Field(min_length=3, max_length=3)]] = Field(
        min_length=1, max_length=1500
    )
    charge: int | None = Field(default=None, ge=-999, le=999)
    multiplicity: int | None = Field(default=None, ge=1, le=1000)

    def atoms(self) -> Atoms:
        """Validate elements and geometry without constructing an electronic calculator."""
        if len(self.symbols) != len(self.positions) or any(
            not atomic_numbers.get(s) for s in self.symbols
        ):
            raise ConfigError("Check the elements and the number of coordinates.")
        if len(set(map(tuple, self.positions))) != len(self.positions):
            raise ConfigError("Some atoms share a position. Review the input geometry.")
        return Atoms(symbols=self.symbols, positions=self.positions)


class _Source(wire.Record):
    """Resolve a catalog observation or user-reviewed in-memory frames."""

    pick: Pick | None = None
    frames: list[Frame] | None = Field(default=None, min_length=1, max_length=500)
    reviewed_order: bool = False


class _Rule(wire.Record):
    """One-based rows in the order of the reference geometry."""

    rows: list[_Atom] = Field(min_length=1, max_length=4)
    target: _V | None = None


class _Draft(wire.Record):
    """A constrained starting geometry and orthographic print view."""

    source: _Source
    index: int = Field(ge=0, lt=500)
    rules: list[_Rule] = Field(max_length=32)
    yaw: float = Field(ge=-180, le=180)
    pitch: float = Field(ge=-90, le=90)
    labels: bool
    title: str = Field(min_length=1, max_length=50)


class _Save(_Draft):
    """Write to a unique location only after the exact draft was previewed."""

    folder: str = Field(min_length=1, max_length=4096)
    approval: Digest
    confirm: Literal[True]


def _body() -> Row:
    """Read bounded JSON only from the local authenticated desktop."""
    if (
        not current_app.config["CHEMREFINE_DESKTOP"]
        or request.remote_addr != "127.0.0.1"
        or not request.host.startswith("127.0.0.1:")
        or request.origin != f"http://{request.host}"
        or request.mimetype != "application/json"
        or request.args
        or not 0 < (request.content_length or 0) <= 4 * 1024**2
    ):
        raise ConfigError("Use the local desktop with a supported geometry size.")
    return compute.decode_object(request.get_data(cache=False))


def _source(req: _Source) -> Row:
    """Keep revision-local atom identities, refusing inferred matches across source frames."""
    if req.frames:
        if req.pick is not None:
            raise ConfigError("Select one archive or one set of structures.")
        frames = req.frames
        if len(frames) > 1 and not req.reviewed_order:
            raise ConfigError("Confirm the atom order before following multiple frames.")
        if sum(len(f.symbols) for f in frames) > 25000 or any(
            f.symbols != frames[0].symbols for f in frames
        ):
            raise ConfigError("Use at most 25,000 atoms in total with identical element order.")
        for frame in frames:
            frame.atoms()
        return {
            "frames": [f.model_dump() for f in frames],
            "start": 0,
            "ids": None,
            "skipped": 0,
            "evidence": "Reviewed row order" if len(frames) > 1 else "Input row order",
        }
    if req.pick is None:
        raise ConfigError("Select one archive or one set of structures.")
    result, _, anchor = req.pick.read(Catalog(default_root()).get)
    if anchor.cell_angstrom is not None or any(anchor.pbc) or len(anchor.symbols) > 1500:
        raise ConfigError("Choose an isolated geometry with at most 1,500 atoms.")
    if not anchor.atom_ids and not req.reviewed_order:
        raise ConfigError(
            "No persistent IDs recorded. Review row order before comparing this structure."
        )
    root = anchor.inventory.root_id if anchor.inventory else anchor.structure_id
    rows: list[Row] = []
    skipped = 0
    start = None
    for stage in result.steps:
        for i, obs in enumerate(stage.observations):
            if root != (obs.inventory.root_id if obs.inventory else obs.structure_id):
                continue
            if (
                obs.cell_angstrom is not None
                or any(obs.pbc)
                or len(obs.symbols) != len(anchor.symbols)
            ):
                skipped += 1
                continue
            if anchor.atom_ids:
                keys = {name: j for j, name in enumerate(obs.atom_ids or ())}
                if set(keys) != set(anchor.atom_ids):
                    skipped += 1
                    continue
                indices = [keys[k] for k in anchor.atom_ids]
                if tuple((obs.source_rows or ())[j] for j in indices) != anchor.source_rows:
                    skipped += 1
                    continue
            else:
                indices = list(range(len(obs.symbols)))
            if any(
                obs.symbols[j] != anchor.symbols[k]
                or (obs.isotopes[j] if obs.isotopes else 0)
                != (anchor.isotopes[k] if anchor.isotopes else 0)
                for k, j in enumerate(indices)
            ):
                skipped += 1
                continue
            if len(rows) >= 500 or (len(rows) + 1) * len(anchor.symbols) > 25000:
                raise ConfigError(
                    "This trajectory exceeds the desktop frame limit. Choose a smaller archive."
                )
            if (stage.number, i) == (req.pick.step, req.pick.index):
                start = len(rows)
            f = Frame(
                symbols=list(anchor.symbols),
                positions=[list(obs.positions_angstrom[j]) for j in indices],
                charge=stage.charge,
                multiplicity=stage.multiplicity,
            )
            f.atoms()
            rows.append(
                {
                    **f.model_dump(),
                    "step": stage.number,
                    "observation": i,
                    "structure": obs.structure_id,
                    "source_order": [j + 1 for j in indices],
                }
            )
    if start is None:
        raise ConfigError("Could not establish correspondence with the reference.")
    return {
        "frames": rows,
        "ids": anchor.atom_ids,
        "skipped": skipped,
        "start": start,
        "evidence": "Archived atom IDs" if anchor.atom_ids else "Reviewed row order",
    }


def _frame(row: Row) -> Frame:
    """Read only the physical fields of a normalized observation."""
    return Frame.model_validate({k: row[k] for k in Frame.model_fields})


def _measure(atoms: Atoms, ids: list[int]) -> float | None:
    """Measure distances and angles in ångströms and degrees, using a signed torsion."""
    if len(ids) == 1:
        return None
    if len(ids) == 2:
        return float(atoms.get_distance(*ids))
    if len(ids) == 3:
        return float(atoms.get_angle(*ids))
    return (float(atoms.get_dihedral(*ids)) + 180) % 360 - 180


def constrain(frame: Frame, rules: list[_Rule]) -> tuple[Frame, str]:
    """Apply explicit one-atom moves to a copy, rejecting conflicting or degenerate constraints."""
    atoms = frame.atoms()
    freeze, targets = [], []
    seen: set[tuple[int, ...]] = set()
    expected = []
    try:
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            for rule in rules:
                indices = [i - 1 for i in rule.rows]
                key = min(tuple(indices), tuple(reversed(indices)))
                if key in seen or len(set(indices)) != len(indices) or max(indices) >= len(atoms):
                    raise ConfigError("Check the row numbers. Use each constraint only once.")
                seen.add(key)
                kind = _KINDS[len(indices)]
                line = kind + " " + " ".join(map(str, rule.rows))
                value = rule.target
                if value is None:
                    freeze.append(line)
                    expected.append((indices, _measure(atoms, indices)))
                    continue
                if kind == "distance" and 0.1 <= value <= 1000:
                    atoms.set_distance(indices[0], indices[1], value, fix=0)
                elif kind == "angle" and 0 < value < 180:
                    atoms.set_angle(indices[0], indices[1], indices[2], value)
                elif kind == "dihedral" and -180 <= value <= 180:
                    atoms.set_dihedral(indices[0], indices[1], indices[2], indices[3], value)
                else:
                    raise ConfigError(
                        "Use 0.1 to 1000 Å, an angle inside 0 to 180°, "
                        "or a torsion from -180° to 180°."
                    )
                targets.append(f"{line} {value:.12g}")
                expected.append((indices, value))
            for rows, wanted in expected:
                if wanted is None:
                    if not np.allclose(
                        atoms.positions[rows[0]], frame.positions[rows[0]], rtol=0, atol=1e-8
                    ):
                        raise ConfigError("A chosen atom is frozen. Move a different atom.")
                else:
                    observed = _measure(atoms, rows)
                    if observed is None:
                        raise ConfigError("Select a distance, angle or torsion for a target.")
                    diff = observed - wanted
                    if len(rows) == 4:
                        diff = (diff + 180) % 360 - 180
                    if not math.isfinite(diff) or abs(diff) > 1e-6:
                        raise ConfigError(
                            "The constraints conflict. Try a different order or atom selection."
                        )
    except (ZeroDivisionError, FloatingPointError, ValueError):
        raise ConfigError(
            "Undefined angle or dihedral. Check for coincident or collinear atoms."
        ) from None
    text = []
    if freeze:
        text.extend(["$freeze", *freeze])
    if targets:
        text.extend(["$set", *targets])
    changed = Frame(
        symbols=frame.symbols,
        positions=atoms.positions.tolist(),
        charge=frame.charge,
        multiplicity=frame.multiplicity,
    )
    changed.atoms()
    return changed, "".join(line + "\n" for line in text)


def _contacts(row: Row) -> set[tuple[int, int]]:
    """Use the viewer's covalent-radius rule as a distance guide, never as bond order."""
    xyz = np.array(row["positions"], dtype=float)
    radius = np.array([covalent_radii[atomic_numbers[s]] for s in row["symbols"]])
    pairs: set[tuple[int, int]] = set()
    for i, point in enumerate(xyz[:-1]):
        distances = np.linalg.norm(xyz[i + 1 :] - point, axis=1)
        nearby = np.flatnonzero(
            (distances > 0.32) & (distances < 1.18 * (radius[i] + radius[i + 1 :]))
        )
        pairs.update((i, int(j) + i + 1) for j in nearby)
        if len(pairs) > len(xyz) * 6:
            raise ConfigError("The geometry is too dense to infer contacts reliably.")
    return pairs


def trajectory(req: _Source) -> Row:
    """Annotate changes in guide connectivity between consecutive recorded observations."""
    data = _source(req)
    previous: set[tuple[int, int]] = set()
    for i, row in enumerate(data["frames"]):
        pairs = _contacts(row)
        row["changes"] = []
        if i:
            old = np.array(data["frames"][i - 1]["positions"])
            new = np.array(row["positions"])
            keys = previous ^ pairs
            if len(keys) > 500:
                raise ConfigError("Too many contacts changed at once. Check atom correspondence.")
            for a, b in sorted(keys):
                row["changes"].append(
                    {
                        "rows": [a + 1, b + 1],
                        "gained": (a, b) in pairs,
                        "before": float(np.linalg.norm(old[a] - old[b])),
                        "after": float(np.linalg.norm(new[a] - new[b])),
                    }
                )
        previous = pairs
    return data


@routes.post("/track")
def track() -> Row:
    """Collect trajectories without changing files or the active editor."""
    try:
        return trajectory(_Source.model_validate(_body()))
    except ValidationError:
        raise ConfigError("Check the trajectory, archive ID and coordinate limits.") from None


def _export(req: _Save, metadata: Row, track: Row, frame: Frame, code: str) -> Row:
    """Export a new private review bundle with one drawing and its exact coordinates."""
    from chemrefine.gui.geometry_plot import render

    folder = Path(io.expand_home(req.folder))
    if not folder.is_absolute() or not io.dir_there(folder) or "\0" in req.folder:
        raise ConfigError("Choose an existing folder on this computer.")
    destination = folder / ("ChemRefine-geometry-" + secrets.token_hex(5))
    state = (
        f"charge={frame.charge} multiplicity={frame.multiplicity}"
        if frame.charge is not None and frame.multiplicity is not None
        else "ChemRefine geometry"
    )
    xyz = io.plain_xyz_text(
        [(s, p[0], p[1], p[2]) for s, p in zip(frame.symbols, frame.positions, strict=True)],
        comment=state,
    )
    buf = streams.StringIO(newline="")
    csvout = csv.writer(buf)
    csvout.writerow(["frame", "row_a", "row_b", "change", "before_A", "after_A"])
    for i, each in enumerate(track["frames"], 1):
        for event in each["changes"]:
            csvout.writerow(
                [
                    i,
                    *event["rows"],
                    "gained" if event["gained"] else "lost",
                    event["before"],
                    event["after"],
                ]
            )
    files = {
        "geometry.xyz": xyz.encode(),
        "contacts.csv": buf.getvalue().encode(),
        "tracking.json": canonical({"settings": metadata, "trajectory": track}),
    }
    if code:
        files["constraints.txt"] = code.encode()
    for fmt in ("svg", "pdf", "png"):
        files["geometry." + fmt] = render(metadata, fmt)
    with io.user_write(destination):
        portable_files.mkdir_private(destination)
        for name, body in files.items():
            with os.fdopen(
                portable_files.open_private(destination / name, exclusive=True), "wb"
            ) as out:
                out.write(body)
    return {"path": str(destination), "files": list(files)}


@routes.post("/draft")
@routes.post("/save")
def prepare() -> Row:
    """Rebuild the draft from its input and verify the preview before any export."""
    from chemrefine.gui.geometry_plot import render

    try:
        saving = request.path.endswith("/save")
        raw = _body()
        req = _Save.model_validate(raw) if saving else _Draft.model_validate(raw)
        if not req.title.strip() or not req.title.isprintable():
            raise ConfigError("Use a short, printable title.")
        data = trajectory(req.source)
        if req.index >= len(data["frames"]):
            raise ConfigError("Choose a frame in this trajectory.")
        changed, code = constrain(_frame(data["frames"][req.index]), req.rules)
        metadata = {
            "frame": changed.model_dump(),
            "constraints": code,
            "guide_pairs": sorted(_contacts(changed.model_dump())),
            **req.model_dump(exclude={"folder", "confirm", "approval"}),
        }
        ticket = hmac.digest(
            current_app.extensions["catalog_review_key"],
            b"geometry-v1\0" + canonical(metadata),
            "sha256",
        ).hex()
        if isinstance(req, _Save):
            if raw["confirm"] is not True or not hmac.compare_digest(req.approval, ticket):
                raise ConfigError("Review this exact geometry before saving.")
            return _export(req, metadata, data, changed, code)
        image = base64.b64encode(render(metadata, "svg")).decode("ascii")
        return {
            "frame": changed.model_dump(),
            "constraints": code,
            "approval": ticket,
            "image": "data:image/svg+xml;base64," + image,
        }
    except ValidationError:
        raise ConfigError("Check your constraints, coordinates and title.") from None
