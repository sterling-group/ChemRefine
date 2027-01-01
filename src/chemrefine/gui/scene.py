"""Private high-resolution captures with measurements computed from molecular coordinates."""

from __future__ import annotations

import base64
import csv
import io as streams
import math
from typing import Annotated, Any, Literal

import numpy as np
from flask import Blueprint
from pydantic import Field

from chemrefine import remote_wire as wire
from chemrefine.catalog_models import canonical
from chemrefine.errors import ConfigError
from chemrefine.gui import visuals
from chemrefine.gui.sketch import Graph
from chemrefine.gui.visual_fields import MIB

routes = Blueprint("scene", __name__, url_prefix="/api/scene")
Row = dict[str, Any]
_Index = Annotated[int, Field(ge=0, le=255)]
_Probe = Annotated[list[_Index], Field(min_length=2, max_length=4)]


class _Scene(wire.Record):
    """Uncompressed browser pixels only, paired with the original angstrom geometry."""

    graph: Graph
    folder: str = Field(min_length=1, max_length=4096)
    confirm: bool
    width: int = Field(ge=1, le=4096)
    height: int = Field(ge=1, le=4096)
    rgba: str = Field(max_length=86 * MIB)
    style: Literal["ball", "wire", "space"]
    hydrogens: bool
    labels: bool
    shell_only: bool = False
    probes: list[_Probe] = Field(max_length=9)
    preview: bool


def _measure(graph: Graph, ids: list[int]) -> Row:
    """Use the builder's ordered atom vectors, with an undefined result for singular angles."""
    if len(set(ids)) != len(ids) or max(ids) >= len(graph.symbols):
        raise ConfigError("Each measurement needs distinct atoms from the active structure.")
    kind = {2: "distance", 3: "angle", 4: "dihedral"}[len(ids)]
    unit = "Å" if len(ids) == 2 else "°"
    value: float | None = None
    pos = np.asarray([graph.positions[i] for i in ids])
    u = pos[0] - pos[1]
    if len(ids) == 2:
        value = math.hypot(*u)
    else:
        v = pos[2] - pos[1]
        n1 = np.cross(u, v)
        if len(ids) == 3:
            if math.hypot(*u) * math.hypot(*v):
                value = math.degrees(math.atan2(math.hypot(*n1), float(u @ v)))
        else:
            n2 = np.cross(pos[3] - pos[2], v)
            if math.hypot(*n1) * math.hypot(*n2) >= 1e-12:
                y = float(np.cross(n1, n2) @ v) / math.hypot(*v)
                value = math.degrees(math.atan2(y, float(n1 @ n2)))
    return {
        "kind": kind,
        "atoms": "-".join(graph.symbols[i] + str(i + 1) for i in ids),
        "value": value,
        "unit": unit,
        "status": "undefined" if value is None else "measured",
    }


@routes.post("/export")
def capture() -> Row:
    """Export only the submitted snapshot, without file reads or executable image formats."""
    from PIL import Image

    body = visuals.desktop_body(86 * MIB)
    try:
        # Validate the graph's fixed-length tuples in JSON mode without making
        # another serialized copy of a large frame.
        body["graph"] = Graph.model_validate_json(canonical(body.get("graph")))
        req = _Scene.model_validate(body)
        count = req.width * req.height * 4
        if not req.confirm or len(req.rgba) != 4 * ((count + 2) // 3):
            raise ValueError
        measurements = [_measure(req.graph, ids) for ids in req.probes]
        pixels = base64.b64decode(req.rgba, validate=True)
        if len(pixels) != count:
            raise ValueError
        buf = streams.BytesIO()
        Image.frombytes("RGBA", (req.width, req.height), pixels).save(buf, "PNG", dpi=(600, 600))
    except (ValueError, RecursionError):
        raise ConfigError(
            "Confirm a valid 3D view up to 4096 pixels per side and nine measurements."
        ) from None
    record = req.model_dump(
        exclude={"folder": True, "confirm": True, "rgba": True, "graph": {"hints"}}
    )
    out = streams.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=["kind", "atoms", "value", "unit", "status"])
    writer.writeheader()
    writer.writerows(measurements)
    return visuals.save_capture(
        req.folder,
        "scene",
        {
            "version": "chemrefine.scene/1",
            "dpi": 600,
            "coordinates": "angstrom",
            "index_base": 0,
            "measurements": measurements,
            **record,
        },
        {"png": buf.getvalue(), "csv": out.getvalue().encode()},
    )
