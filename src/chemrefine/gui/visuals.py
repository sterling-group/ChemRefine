"""Private, offline import and explicit export of electronic fields and spectral data."""

from __future__ import annotations

import base64
import csv
import hmac
import io as streams
import os
import secrets
from pathlib import Path
from typing import Any, Literal

from flask import Blueprint, current_app, request
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from chemrefine import compute, io, portable_files
from chemrefine.catalog_models import Digest, canonical
from chemrefine.errors import ConfigError
from chemrefine.gui.visual_fields import MIB, FieldFile, field_data
from chemrefine.gui.visual_spectra import Spectrum, spectrum_data, spectrum_plot

routes = Blueprint("visuals", __name__, url_prefix="/api/visuals")
Row = dict[str, Any]


class _Export(BaseModel):
    """Save only after a matching preview and explicit local confirmation."""

    model_config = ConfigDict(
        strict=True, extra="forbid", allow_inf_nan=False, hide_input_in_errors=True
    )
    folder: str = Field(min_length=1, max_length=4096)
    confirm: bool
    approval: Digest


class _SpectrumExport(_Export):
    """Reconstruct a spectrum from the same data and plot settings."""

    spec: Spectrum


class _Capture(_Export):
    """A bounded canvas capture, never an uploaded compressed image or supplied filename."""

    receipt: str = Field(min_length=1, max_length=512 * 1024)
    view: Literal["surface", "slice"]
    level: float = Field(gt=0, le=1e20)
    span: float = Field(gt=0, le=1e20)
    molecule: bool = True
    opacity: float = Field(ge=0.05, le=1)
    plane: int = Field(ge=0, lt=512)
    camera: list[float] = Field(max_length=8)
    width: int = Field(ge=1, le=4096)
    height: int = Field(ge=1, le=4096)
    rgba: str = Field(max_length=86 * MIB)


def desktop_body(limit: int) -> Row:
    """Check local origin before reading a bounded field, spectrum or scene capture."""
    if (
        not current_app.config["CHEMREFINE_DESKTOP"]
        or request.remote_addr != "127.0.0.1"
        or not request.host.startswith("127.0.0.1:")
        or request.origin != f"http://{request.host}"
        or request.mimetype != "application/json"
        or request.args
        or not 0 < (request.content_length or 0) <= limit
    ):
        raise ConfigError("Use the local desktop with a supported file size.")
    return compute.decode_object(request.get_data(cache=False))


def _seal(info: Row) -> str:
    """Bind provenance to this private session without saving raw upload bytes."""
    return hmac.digest(
        current_app.extensions["catalog_review_key"], b"visuals/1\0" + canonical(info), "sha256"
    ).hex()


def _check(req: _Export, info: Row) -> None:
    """Refuse unconfirmed or stale uploads without invoking the renderer."""
    if not req.confirm or not hmac.compare_digest(req.approval, _seal(info)):
        raise ConfigError("Review the current preview and confirm the export.")


def save_capture(folder: str, stem: str, meta: Row, payload: dict[str, bytes]) -> Row:
    """Write a scene or scientific figure and metadata to a new private directory.

    Callers in this module and scene use fixed internal filename stems and suffixes.
    """
    dest = Path(io.expand_home(folder))
    if not dest.is_absolute() or "\0" in folder or not io.dir_there(dest):
        raise ConfigError("Choose an existing local folder.")
    dest = dest / ("ChemRefine-" + stem + "-" + secrets.token_hex(5))
    payload["json"] = canonical(meta)
    with io.user_write(dest):
        portable_files.mkdir_private(dest)
        for suffix, body in payload.items():
            with os.fdopen(
                portable_files.open_private(dest / (stem + "." + suffix), exclusive=True), "wb"
            ) as out:
                out.write(body)
    return {"path": str(dest), "files": [stem + "." + suffix for suffix in payload]}


def field_reply(data: Row) -> Row:
    """Package a new, validated field and bind its description to this window."""
    main = data.pop("data")
    potential = data.pop("potential", None)
    # Preserve floating-point spellings through the JavaScript round trip.
    receipt = canonical(data).decode("ascii")
    return {
        "receipt": receipt,
        "data": main,
        "potential": potential,
        "approval": _seal({"receipt": receipt}),
    }


@routes.post("/field")
def field() -> Row:
    """Return bounded field data and authenticated metadata in one response."""
    try:
        data = field_data(FieldFile.model_validate(desktop_body(53 * MIB)))
        return field_reply(data)
    except ValidationError:
        raise ConfigError("Choose a field type and a cube of at most 24 MiB per input.") from None


@routes.post("/field/export")
def capture() -> Row:
    """Preserve the rendered camera view with a separate, provenance-bound data record."""
    from PIL import Image

    try:
        req = _Capture.model_validate(desktop_body(87 * MIB))
        _check(req, {"receipt": req.receipt})
        info = compute.decode_object(req.receipt.encode("ascii"))
        count = req.width * req.height * 4
        if (
            count > 64 * MIB
            or len(req.rgba) != 4 * ((count + 2) // 3)
            or req.plane >= info["shape"][2]
        ):
            raise ValueError
        pixels = base64.b64decode(req.rgba, validate=True)
        if len(pixels) != count:
            raise ValueError
        buf = streams.BytesIO()
        Image.frombytes("RGBA", (req.width, req.height), pixels).save(buf, "PNG", dpi=(600, 600))
    except (ValueError, RecursionError):
        raise ConfigError("Check the preview and its image dimensions before saving.") from None
    record = req.model_dump(exclude={"folder", "confirm", "rgba", "approval", "receipt"})
    return save_capture(
        req.folder,
        "field",
        {"version": "chemrefine.field-capture/1", "info": info, **record},
        {"png": buf.getvalue()},
    )


def _csv(data: Row) -> bytes:
    """Keep raw and scaled line positions alongside signal values."""
    buf = streams.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["input_position", "display_position", "unit", "signal"])
    for source, line in zip(data["source"], data["lines"], strict=True):
        writer.writerow([source[0], line[0], data["unit"], source[1]])
    return buf.getvalue().encode()


@routes.post("/spectrum")
@routes.post("/spectrum/export")
def spectrum() -> Row:
    """Preview an isolated spectrum or save the exact reviewed trace in all print formats."""
    try:
        body = desktop_body(3 * MIB)
        if request.path.endswith("/export"):
            req = _SpectrumExport.model_validate(body)
            data = spectrum_data(req.spec)
            _check(req, data)
            files = {fmt: spectrum_plot(data, fmt) for fmt in ("svg", "pdf", "png")}
            files["csv"] = _csv(data)
            return save_capture(
                req.folder, "spectrum", {"version": "chemrefine.spectrum/1", **data}, files
            )
        data = spectrum_data(Spectrum.model_validate(body))
    except ValidationError:
        raise ConfigError(
            "Check the spectrum, display settings and file size (1 MiB maximum)."
        ) from None
    image = base64.b64encode(spectrum_plot(data, "svg")).decode("ascii")
    return {"data": data, "image": "data:image/svg+xml;base64," + image, "approval": _seal(data)}
