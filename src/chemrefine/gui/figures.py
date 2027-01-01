"""Rebuild selected desktop figures from the local archive for preview and export."""

from __future__ import annotations

import base64
import csv
import hmac
import io as streams
import os
import secrets
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, ValidationError

from chemrefine import io, portable_files
from chemrefine.catalog import Catalog, default_root
from chemrefine.catalog_models import Digest, ResultManifest, canonical
from chemrefine.errors import ConfigError
from chemrefine.gui import reaction, reaction_plot

Row = dict[str, Any]
_Atom = Annotated[int, Field(ge=1, le=1500)]


class Overlay(reaction.FigureInput):
    """Select two immutable geometries and a requested orthographic view."""

    kind: Literal["overlay"]
    title: str = Field(min_length=1, max_length=60)
    fixed: reaction.Pick
    mobile: reaction.Pick
    mapping: list[_Atom] | None = Field(None, min_length=1, max_length=1500)
    subset: list[_Atom] | None = Field(None, min_length=1, max_length=1500)
    pair: list[_Atom] | None = Field(None, min_length=2, max_length=2)
    confirm_mapping: bool = False
    yaw: float = Field(0, ge=-180, le=180)
    pitch: float = Field(0, ge=-90, le=90)
    arrows: bool = True
    labels: bool = False


class _Preview(reaction.FigureInput):
    """Only a preview can issue a session-scoped export confirmation."""

    spec: Annotated[reaction.Reaction | Overlay, Field(discriminator="kind")]


class _Export(_Preview):
    """Only allow explicit exports of the exact preview into an existing folder."""

    approval: Digest
    folder: str = Field(min_length=1, max_length=4096)
    format: Literal["svg", "pdf", "png", "all"]
    confirm: Literal[True]


def _overlay(spec: Overlay, lookup: reaction.Lookup) -> Row:
    """Automatic IDs require common source evidence, never just matching element order."""
    from chemrefine.gui.alignment import align

    left, _, fixed = spec.fixed.read(lookup)
    right, _, mobile = spec.mobile.read(lookup)
    if spec.mapping is None:

        def scope(result: ResultManifest, row: Any) -> str | None:
            """Use exact original-frame identity including source digest and authored IDs."""
            root = row.inventory.root_id if row.inventory else row.structure_id
            frame = next((f for f in result.frames if f.structure_id == root), None)
            if not frame or not row.atom_ids or not row.source_rows or None in row.source_rows:
                return None
            return frame.model_dump_json()

        key = scope(left, fixed)
        if not key or key != scope(right, mobile):
            raise ConfigError(
                "No shared source atom IDs. Review the atom rows and confirm a correspondence."
            )
    elif not spec.confirm_mapping:
        raise ConfigError("Confirm the manual atom mapping before fitting.")
    data = align(fixed, mobile, mapping=spec.mapping, subset=spec.subset, pair=spec.pair)
    data.update(
        title=spec.title,
        yaw=spec.yaw,
        pitch=spec.pitch,
        arrows=spec.arrows,
        labels=spec.labels,
        reference_name=fixed.structure_id[:22],
        current_name=mobile.structure_id[:22],
        reference_id=fixed.structure_id,
        current_id=mobile.structure_id,
        correspondence="reviewed" if spec.mapping else "source IDs",
        distance_unit="Å",
    )
    return data


def _table(spec: reaction.Reaction | Overlay, data: Row) -> bytes:
    """Export numeric data keyed to the full, printable labels in the JSON sidecar."""
    buf = streams.StringIO(newline="")
    writer = csv.writer(buf)
    if isinstance(spec, reaction.Reaction):
        writer.writerow(
            [
                "path",
                "level",
                "role",
                "revision",
                "step",
                "observation_index",
                spec.field,
                "unit",
                "relative",
                "forward_barrier",
                "net_change",
            ]
        )
        for p, path in enumerate(data["paths"], 1):
            for i, point in enumerate(path["points"], 1):
                writer.writerow(
                    [
                        p,
                        i,
                        point["role"],
                        point["revision"],
                        point["step"],
                        point["index"],
                        point["raw_hartree"],
                        data["unit"],
                        point["value"],
                        point["barrier"],
                        path["net"],
                    ]
                )
    else:
        writer.writerow(
            [
                "reference_row",
                "current_row",
                "element",
                "dx_angstrom",
                "dy_angstrom",
                "dz_angstrom",
                "shift_angstrom",
            ]
        )
        for i, j in enumerate(data["mapping"]):
            delta = [a - b for a, b in zip(data["aligned"][i], data["reference"][i], strict=True)]
            writer.writerow([i + 1, j, data["symbols"][i], *delta, data["displacements"][i]])
    return buf.getvalue().encode()


def _render(spec: reaction.Reaction | Overlay, data: Row, fmt: str) -> tuple[bytes, list[Row]]:
    """Preview and export always use the same renderer."""
    if isinstance(spec, reaction.Reaction):
        return reaction_plot.render(data, fmt)
    from chemrefine.gui import overlay_plot

    return overlay_plot.render(data, fmt), []


def _save(req: _Export, data: Row) -> Row:
    """Create a unique private export without replacing a previous figure."""
    folder = Path(io.expand_home(req.folder))
    if not folder.is_absolute() or "\0" in req.folder or not io.dir_there(folder):
        raise ConfigError("Choose an existing folder on this computer.")
    spec = req.spec
    directory = folder / ("ChemRefine-" + spec.kind + "-" + secrets.token_hex(5))
    formats = ("svg", "pdf", "png") if req.format == "all" else (req.format,)
    files = {spec.kind + "." + fmt: _render(spec, data, fmt)[0] for fmt in formats}
    files[spec.kind + ".csv"] = _table(spec, data)
    files[spec.kind + ".json"] = canonical(
        {"version": "chemrefine.figure/1", "spec": spec.model_dump(), "result": data}
    )
    with io.user_write(directory):
        portable_files.mkdir_private(directory)
        for name, body in files.items():
            with os.fdopen(
                portable_files.open_private(directory / name, exclusive=True), "wb"
            ) as out:
                out.write(body)
    return {"path": str(directory), "files": list(files)}


def handle(body: Row, key: bytes, *, export: bool) -> Row:
    """Resolve the same references on every request and bind approval to the reviewed values."""
    if export and body.get("confirm") is not True:
        raise ConfigError("Confirm the reviewed figure export.")
    try:
        req = _Export.model_validate(body) if export else _Preview.model_validate(body)
    except ValidationError:
        raise ConfigError(
            "Check the figure title, state labels, atom numbers and selected records."
        ) from None
    db = Catalog(default_root())
    lookup = lru_cache(maxsize=12)(db.get)
    spec = req.spec
    data = (
        reaction.profile(spec, lookup)
        if isinstance(spec, reaction.Reaction)
        else _overlay(spec, lookup)
    )
    signature = hmac.digest(key, canonical([spec.model_dump(), data]), "sha256").hex()
    if isinstance(req, _Export):
        if not hmac.compare_digest(req.approval, signature):
            raise ConfigError("The figure changed. Review the latest preview before exporting.")
        return _save(req, data)
    image, spots = _render(spec, data, "svg")
    return {
        "result": data,
        "approval": signature,
        "spots": spots,
        "image": "data:image/svg+xml;base64," + base64.b64encode(image).decode("ascii"),
    }
