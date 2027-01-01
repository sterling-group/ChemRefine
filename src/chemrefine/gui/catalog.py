"""Session-gated inspection and explicit archival into the host's local catalog."""

from __future__ import annotations

import hmac
import json
import secrets
from typing import Annotated, Any, Literal, Self

from flask import Blueprint, Response, current_app, request
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from chemrefine import compute, io
from chemrefine.catalog import Catalog, capture, default_root
from chemrefine.catalog_models import Digest, Producer, ResultManifest
from chemrefine.config import load_config
from chemrefine.errors import ConfigError

routes = Blueprint("catalog", __name__, url_prefix="/api/catalog")
_PAGE = 25
_MAX_BODY = 16384
_Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")]


@routes.after_request
def private(response: Response) -> Response:
    """Keep scientific results and approvals out of browser caches."""
    response.cache_control.no_store = True
    return response


class _Request(BaseModel):
    """A closed JSON request with no database URL or destination path."""

    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)

    @classmethod
    def read(cls) -> Self:
        """Bound input and hide parser details and invalid payload values."""
        data = request.stream.read(_MAX_BODY + 1)
        if len(data) > _MAX_BODY or request.args:
            raise ConfigError("Expected a small JSON body without query parameters.")
        try:
            return cls.model_validate(compute.decode_object(data))
        except ValidationError:
            raise ConfigError("Invalid catalog request. Check the supplied fields.") from None


class _Search(_Request):
    """Search local entries in fixed-size pages."""

    query: str = Field("", max_length=128, pattern=r"^[^\x00-\x1f]*$")
    engine: _Name | None = None
    evidence: Literal["scientific", "cache"] | None = None
    offset: int = Field(0, ge=0, le=1_000_000_000)


class _Detail(_Request):
    """The exact revision of one archived result."""

    revision: Digest


class _Source(_Request):
    """Only a saved configuration and explicit catalog attribution may be reviewed."""

    config_path: str = Field(min_length=1, max_length=4096, pattern=r"^[^\x00-\x1f]+$")
    producer: Producer
    label: str = Field(min_length=1, max_length=128, pattern=r"^[^/\\]+$")

    @field_validator("label")
    @classmethod
    def _check_label(cls, value: str) -> str:
        """Use the same printable, trimmed label at review and confirmation."""
        if not value.isprintable() or value.strip() != value:
            raise ValueError
        return value

    def capture(self) -> ResultManifest:
        """Inspect the saved run on disk without accepting a manifest supplied by a client."""
        try:
            config = load_config(io.expand_user_path(self.config_path))
        except ConfigError:
            # Invalid YAML may carry private settings in the parser diagnostic.
            raise ConfigError("Choose a readable, valid saved workflow YAML file.") from None
        return capture(config, self.producer, self.label)

    def sign(self, revision: str) -> str:
        """Bind all selectors and the exact revision to this running GUI session."""
        fields = [self.config_path, self.producer, self.label, revision]
        key = current_app.extensions["catalog_review_key"]
        return hmac.digest(key, json.dumps(fields).encode(), "sha256").hex()


class _Archive(_Source):
    """A reviewed snapshot. Recheck the input tree before writing any catalog data."""

    revision: Digest
    approval: Digest


@routes.post("/search")
def search() -> dict[str, Any]:
    """Read a page and whether there is another, without creating an empty database."""
    params = _Search.read()
    db = Catalog(default_root())
    ready = db.initialized()
    rows = (
        db.search(
            params.query,
            engine=params.engine,
            evidence=params.evidence,
            offset=params.offset,
            limit=_PAGE + 1,
        )
        if ready
        else []
    )
    return {"initialized": ready, "rows": rows[:_PAGE], "more": len(rows) > _PAGE, "limit": _PAGE}


@routes.post("/detail")
def detail() -> dict[str, Any]:
    """Return the catalog copy, independent of the original run directory."""
    revision = _Detail.read().revision
    result = Catalog(default_root()).get(revision)
    from chemrefine.role_bridge import stage_metadata

    manifest = result.model_dump(mode="json")
    return {"summary": result.summary(), "manifest": manifest, **stage_metadata(manifest)}


@routes.post("/figure")
@routes.post("/figure/export")
def figure() -> dict[str, Any]:
    """Render or export a reviewed figure in the authenticated local desktop only."""
    if (
        not current_app.config["CHEMREFINE_DESKTOP"]
        or request.remote_addr != "127.0.0.1"
        or not request.host.startswith("127.0.0.1:")
        or request.origin != f"http://{request.host}"
        or request.mimetype != "application/json"
        or request.args
        or not 0 < (request.content_length or 0) <= 65536
    ):
        raise ConfigError("Use the local ChemRefine desktop to prepare a figure.")
    from chemrefine.gui import figures

    return figures.handle(
        compute.decode_object(request.get_data(cache=False)),
        current_app.extensions["catalog_review_key"],
        export=request.path.endswith("/export"),
    )


@routes.post("/verify")
def verify() -> dict[str, Any]:
    """Check stored evidence without connecting to a remote service."""
    _Request.read()
    return Catalog(default_root()).verify()


@routes.post("/preview")
def preview() -> dict[str, Any]:
    """Review the attribution, run ID and scientific contents without writing."""
    source = _Source.read()
    result = source.capture()
    return {"summary": result.summary(), "approval": source.sign(result.revision)}


@routes.post("/archive")
def archive() -> dict[str, Any]:
    """Archive only the matching reviewed run into a server-owned location."""
    args = _Archive.read()
    if not secrets.compare_digest(args.approval, args.sign(args.revision)):
        raise ConfigError("This review does not match. Review the saved run again.")
    result = args.capture()
    if result.revision != args.revision:
        raise ConfigError("The saved run changed. Review it again before archiving.")
    db = Catalog(default_root())
    if not db.initialized():
        db.initialize()
    return db.ingest(result)
