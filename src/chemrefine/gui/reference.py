"""Return a bundled single-point example without starting a worker or reading user paths."""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Any

from flask import Blueprint, current_app, request

from chemrefine import compute
from chemrefine.errors import ConfigError
from chemrefine.gui.frontier import linked_result

routes = Blueprint("reference", __name__)
_SAMPLE = Path(__file__).parents[1] / "data" / "frontier-example.json.gz"


@routes.post("/api/reference")
def example() -> dict[str, Any]:
    """Keep both large fields off the wire until a specific orbital is requested."""
    if (
        not current_app.config["CHEMREFINE_DESKTOP"]
        or request.remote_addr != "127.0.0.1"
        or not request.host.startswith("127.0.0.1:")
        or request.origin != f"http://{request.host}"
        or request.mimetype != "application/json"
        or request.args
        or not 0 < (request.content_length or 0) <= 256
    ):
        raise ConfigError("Open the orbital example in the local desktop.")
    body = compute.decode_object(request.get_data(cache=False))
    if body not in ({}, {"role": "homo"}, {"role": "lumo"}):
        raise ConfigError("Select the example, its HOMO or its LUMO.")
    try:
        sample = compute.decode_object(gzip.decompress(_SAMPLE.read_bytes()))
    except (OSError, EOFError):
        raise ConfigError("The bundled orbital example is missing or damaged.") from None
    cubes = sample["result"]["channels"][0].pop("cubes")
    if body:
        return {"cube": cubes[body["role"]]}
    sample["result"] = linked_result(sample["result"], sample["graph"], example=True)
    return sample
