"""Contribute Qiskit controls and private, session-gated routes to the local builder."""

from __future__ import annotations

import hashlib
import secrets
import threading
import time
from importlib.resources import files
from typing import Any, TypeVar

from flask import Blueprint, Flask, Response, request
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, ValidationError

from chemrefine import io, runtime
from chemrefine.engines.qiskit.gui_accounts import account_action
from chemrefine.engines.qiskit.gui_results import results
from chemrefine.engines.qiskit.gui_run import Workflow
from chemrefine.engines.qiskit.gui_status import DriverTracker
from chemrefine.errors import ConfigError
from chemrefine.recovery import Action


class _Request(BaseModel):
    """Strict transport fields, with no echo of untrusted inputs on failure."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    config_path: str = Field(min_length=1)


class _Results(_Request):
    """One saved step and a bounded page of results."""

    step: StrictInt | str
    offset: StrictInt = 0
    limit: StrictInt = 20


class _Review(_Request):
    """The same workflow the user last loaded or saved, before form normalization."""

    source: str
    action: Action
    target: str | StrictInt | None = None
    online: StrictBool = False


class _Approval(BaseModel):
    """A typed backend and one recently checked review, with no mutable launch options."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    ticket: str
    backend: str
    approval: str | None = None


_T = TypeVar("_T", bound=BaseModel)


def _body(limit: int = 4 * 1024 * 1024) -> dict[str, Any]:
    """Require bounded JSON and reject cross-site requests even with a session token."""
    if (
        request.content_length is None
        or request.content_length > limit
        or request.headers.get("Sec-Fetch-Site") == "cross-site"
        or (request.origin and request.origin != request.host_url.rstrip("/"))
    ):
        raise ConfigError("Use the local ChemRefine GUI with a bounded JSON request.")
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ConfigError("Expected a JSON object.")
    return data


def _read(model: type[_T]) -> _T:
    """Report malformed requests without including submitted values."""
    try:
        return model.model_validate(_body())
    except ValidationError:
        raise ConfigError("Invalid Qiskit request.") from None


def register(app: Flask) -> dict[str, str]:
    """Attach the panel to one GUI session. Only its latest live check can launch a job."""
    api = Blueprint("qiskit", __name__, url_prefix="/api/qiskit")
    drivers = DriverTracker(app)
    lock = threading.Lock()
    pending: dict[str, tuple[float, Workflow, str]] = {}
    revision = 0

    @api.after_request
    def private(response: Response) -> Response:
        """Prevent browsers and proxies from caching private replies."""
        response.headers["Cache-Control"] = "no-store"
        return response

    @api.post("/account")
    def account() -> dict[str, Any]:
        """Handle explicit saved-profile and credential-manager operations only."""
        data = _body(16384)
        action = data.pop("action", None)
        if not isinstance(action, str):
            raise ConfigError("Choose an IBM account action.")
        if action != "devices" and (
            not app.config["CHEMREFINE_DESKTOP"]
            or request.remote_addr != "127.0.0.1"
            or not request.host.startswith("127.0.0.1:")
            or request.origin != f"http://{request.host}"
            or request.mimetype != "application/json"
        ):
            raise ConfigError("Use the local ChemRefine desktop to manage IBM accounts.")
        return account_action(action, data)

    @api.post("/results")
    def metrics() -> dict[str, Any]:
        """Serve verified, allowlisted metrics without reading the provider."""
        return results(**_read(_Results).model_dump())

    @api.post("/review")
    def review() -> dict[str, Any]:
        """Return estimates, issuing a short-lived challenge only after a live policy check."""
        nonlocal revision
        body = _read(_Review)
        with lock:
            revision += 1
            current = revision
            pending.clear()
        workflow = Workflow(
            path=io.expand_user_path(body.config_path).resolve(),
            digest=hashlib.sha256(body.source.encode()).hexdigest(),
            action=body.action,
            target=body.target,
        )
        data, reviewed = workflow.review(online=body.online)
        if reviewed is not None:
            with lock:
                if current != revision:
                    raise ConfigError("This review was superseded. Review the current workflow.")
                if reviews := app.extensions.get("launch_reviews"):
                    data["trust"] = reviews.preview(reviewed.launch_options())
                    reviewed = reviewed.model_copy(update={"trust_digest": data["trust"]["digest"]})
                ticket = secrets.token_urlsafe()
                pending[ticket] = (time.monotonic() + 120, reviewed, data["backend"])
                data["ticket"] = ticket
        return data

    @api.post("/launch")
    def launch() -> dict[str, Any]:
        """Consume one approval atomically. The child verifies the digest all over again."""
        body = _read(_Approval)
        with lock:
            grant = pending.pop(body.ticket, None)
        if grant is None or time.monotonic() >= grant[0] or body.backend != grant[2]:
            raise ConfigError("Invalid or expired approval. Review the IBM workload again.")
        _, workflow, backend = grant
        config = workflow.read()
        if reviews := app.extensions.get("launch_reviews"):
            from chemrefine.gui.jobs import track

            reviews.consume(workflow.launch_options(), body.approval)
            track(str(workflow.path), "workflow")
        argv = [
            runtime.python(),
            "-P",
            "-m",
            "chemrefine.engines.qiskit.gui_run",
            workflow.model_dump_json(
                exclude={"trust_digest"} if workflow.trust_digest is None else set()
            ),
            backend,
        ]
        return drivers.launch(config, workflow.action.value, argv)

    app.register_blueprint(api)
    panel = files(__package__).joinpath("panel")

    def asset(name: str) -> str:
        """Use only installed static resources. No workflow input goes into the markup."""
        return panel.joinpath(name).read_text(encoding="utf-8")

    return {
        "head": (
            '<link rel="stylesheet" href="static/qiskit-panel/gui.css">'
            '<script src="static/qiskit-panel/gui.js"></script>'
        ),
        "nav": asset("nav.html"),
        "tab": asset("tab.html"),
        "workflow": asset("workflow.html"),
        "step": asset("step.html"),
        "results": asset("results.html"),
    }
