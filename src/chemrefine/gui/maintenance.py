"""Private desktop tasks, serialized per application. No launch, scheduler or cloud API."""

from __future__ import annotations

import contextlib
import os
import secrets
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any, Literal

from pydantic import Field, ValidationError

from chemrefine import desktop_macos, engine_programs, environments, qualification
from chemrefine import desktop_updates as updates
from chemrefine import remote_wire as wire
from chemrefine.errors import ChemRefineError, ConfigError
from chemrefine.gui import engine_setup, jobs, program_setup

Row = dict[str, Any]


class _Engine(wire.Record):
    """Select a registered extra or built-in benchmark, never a command line."""

    action: Literal["install", "verify", "restore", "validate"]
    extra: str = Field(pattern=r"^[a-z][a-z0-9-]{0,63}$")
    generation: str = Field(default="", pattern="^([0-9a-f]{24})?$")
    confirm: Literal[True]


class _LocalChecks(wire.Record):
    """An exact selection of built-in CPU checks and their missing packages."""

    action: Literal["check-local"]
    suites: list[str] = Field(min_length=1, max_length=32)
    install: list[str] = Field(max_length=32)
    confirm: Literal[True]


class _Settings(wire.Record):
    """Persist an explicit choice to check for releases or download in the background."""

    action: Literal["settings"]
    mode: Literal["manual", "notify", "download"]
    channel: updates.Channel
    confirm: Literal[True]


class _Asset(wire.Record):
    """Bind a download or OS handoff to the specific displayed artifact."""

    action: Literal["download", "open", "install-update"]
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    sha256: wire.Digest
    confirm: Literal[True]


class Session:
    """One task per private desktop. Status survives page navigation and interrupted fetches."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._view: Row = {"busy": False, "message": "", "operation": "", "action": "idle"}
        self._offers: list[updates.Offer] = []
        self._queued: tuple[updates.Desktop, updates.Offer, desktop_macos.Prepared] | None = None
        self._closing = False
        self._last_attempt = 0
        self._native = False
        self._occupied: Callable[[], bool] = lambda: False
        self._report: Row | None = None
        self._reports: list[Row] = []
        self._review: engine_setup.Review | None = None
        self._batch: Row | None = None
        self._programs: Row | None = None
        self._checked: program_setup.CheckedPrograms | None = None

    def connections(self, body: Row) -> Row:
        """Serialize program links with the lookup that supplied their verified paths."""
        with self._lock:
            if self._view["busy"] and body.get("action") != "list":
                raise ConfigError("Wait for the current Tools action to finish.")
            result = program_setup.connections(body, self._checked)
            if body.get("action") == "forget":
                self._checked = None
                self._programs = None
            return result

    def bind_window(self, *, native: bool, occupied: Callable[[], bool]) -> None:
        """Bind local activity checks without giving the webview control of their result."""
        self._native = native
        self._occupied = occupied

    def automatic(self) -> bool:
        """Fetch at most once a day; an offline launch must always remain usable."""
        try:
            if os.environ.get("CHEMREFINE_NO_UPDATE_CHECK") == "1":
                return False
            app = updates.identity()
            prefs = updates.settings(app)
            self._offers = prefs.offers
            if prefs.mode == "manual":
                return False
            now = int(time.time())
            if now - max(prefs.checked, self._last_attempt) >= 86400:
                self._last_attempt = now
                self.request({"action": "check"})
            return True
        except (OSError, ChemRefineError):
            return False

    def _snapshot(self) -> Row:
        """Return display fields only. A busy operation never tries to read a half-built engine."""
        view = self._view.copy()
        if self._review and time.monotonic() >= self._review.expires:
            self._review = None
        view.update(
            native_window=self._native,
            queued_update=self._queued[1].build if self._queued else "",
            engine_batch=self._batch,
            engine_review=self._review.token if self._review and not view["busy"] else "",
            program_report=self._programs,
        )
        if not view["busy"]:
            try:
                app = updates.identity()
            except ConfigError:
                # Source installs have no trusted installer identity. Diagnostics
                # have their own endpoint and remain available without that manifest.
                view.update(
                    identity=None,
                    preferences=None,
                    releases=[],
                    inventory=None,
                    suites=[],
                    report=None,
                    reports=[],
                    message=(
                        "Diagnostics are available here. Use a standalone ChemRefine Desktop "
                        "installation to manage engines, run reference checks and update the app."
                    ),
                )
                return view
            cached = updates.cached(app)
            items = {v.revision: v for v in [*cached, *self._offers]}
            view.update(
                identity=app.model_dump(exclude={"public_key"}),
                publisher_key=bool(app.public_key),
                update_failure=updates.last_failure(app),
                preferences=updates.settings(app).model_dump(exclude={"offers", "revision"}),
                releases=[updates.describe(app, v) for v in items.values()],
                inventory=environments.inventory(),
                program_fields=engine_programs.override_fields(),
                program_guides=program_setup.guides(),
                suites=qualification.suites(),
                report=self._report,
                reports=self._reports.copy(),
            )
        return view

    @contextlib.contextmanager
    def worker_change(self) -> Iterator[None]:
        """Serialize Compute worker changes against Tools checks and installation."""
        with self._lock:
            if self._view["busy"] and self._view["action"] in ("check-engines", "install-engines"):
                raise ConfigError("Wait for the engine setup in Tools to finish.")
            self._review = None
            yield

    def request(self, body: Row, *, worker_active: Callable[[], bool] | None = None) -> Row:
        """Never replay an install or transfer on a status request."""
        with self._lock:
            if body == {"action": "status"}:
                return self._snapshot()
            if self._view["busy"]:
                raise ConfigError("Another maintenance task is already running.")
            if self._closing:
                raise ConfigError("ChemRefine is closing.")
            if body == {"action": "due"}:
                if not self._queued:
                    self.automatic()
                return self._snapshot()
            if self._queued:
                if (
                    body == {"action": "cancel-update", "confirm": True}
                    and body.get("confirm") is True
                ):
                    self._queued[2].cancel()
                    self._queued = None
                    self._view.update(message="Update cancelled. The verified download is saved.")
                    return self._snapshot()
                raise ConfigError("Cancel the pending update or quit to install it.")
            # Reject package operations before starting work or saving preferences.
            app = updates.identity()
            if body != {"action": "check"}:
                try:
                    if body.get("confirm") is not True:
                        raise ValueError
                    kind = body.get("action")
                    if kind == "settings":
                        prefs = _Settings.model_validate(body)
                        updates.configure(
                            app,
                            updates.Preferences(channel=prefs.channel, mode=prefs.mode),
                        )
                        self._offers = []
                        self._view.update(message="Update preferences saved.", error="")
                        return self._snapshot()
                    if kind in ("check-engines", "install-engines"):
                        if worker_active and worker_active():
                            raise ConfigError("Wait for worker setup in Compute to finish.")
                        request = engine_setup.Batch.model_validate(body)
                        plan = engine_setup.Plan.prepare(request, self._review)
                        self._review = None
                        self._batch = None
                        body = {"action": kind, "plan": plan}
                    elif kind == "inspect-programs":
                        query = engine_setup.ProgramCheck.model_validate(body)
                        query.target.resolve()
                        self._programs = None
                        self._checked = None
                        body = {"action": kind, "query": query}
                    elif kind in ("download", "open", "install-update"):
                        _Asset.model_validate(body)
                    elif kind == "check-local":
                        body = _LocalChecks.model_validate(body).model_dump()
                    else:
                        _Engine.model_validate(body)
                except (ValueError, ValidationError):
                    raise ConfigError("Review and confirm this exact desktop action.") from None
            if body["action"] in ("install", "restore", "check-local"):
                self._review = None
            self._view = {
                "operation": secrets.token_hex(12),
                "busy": True,
                "message": "Checking desktop settings",
                "action": body["action"],
            }
            threading.Thread(
                target=self._execute, args=(body.copy(),), name="desktop-tools", daemon=True
            ).start()
            return self._snapshot()

    def _progress(self, text: str) -> None:
        """Only controlled local messages reach the view."""
        with self._lock:
            self._view["message"] = text

    def _stage(self, app: updates.Desktop, target: updates.Offer) -> str:
        """Retain the original installer before downloading an upgrade."""
        if updates.describe(app, target)["action"] == "upgrade" and not self._direct(app):
            original = next(
                (v for v in [*self._offers, *updates.cached(app)] if v.revision == app.revision),
                None,
            )
            if not original:
                raise ConfigError(
                    "Current installer unavailable for rollback. Keep your original copy."
                )
            updates.stage(app, original, self._progress)
        updates.stage(app, target, self._progress)
        return "Download verified. Review the installer before changing the application."

    def _direct(self, app: updates.Desktop) -> bool:
        """The native Mac installer keeps the old application instead of a second DMG."""
        return bool(
            self._native
            and app.public_key
            and app.channel == "preview"
            and app.edition == "main"
            and app.target.startswith("macos-")
        )

    def _require_idle(self) -> None:
        """Decline a handoff while a job, installation or unresolved receipt needs attention."""
        if self._occupied():
            raise ConfigError("Finish active calculations and setup before updating.")
        current = jobs.overview()
        if current["warnings"] or any(
            r["active"] or r["state"] == "unresolved" for r in current["rows"]
        ):
            raise ConfigError("Review active or incomplete jobs before opening the installer.")

    def shutdown(self, *, normal: bool) -> None:
        """Consume a pending Mac handoff once, after a clean close with no active work."""
        with self._lock:
            self._closing = True
            queued, self._queued = self._queued, None
        if not queued:
            return
        app, offer, prepared = queued
        try:
            if not normal or self._view["busy"] or not self._direct(app):
                prepared.cancel()
                return
            self._require_idle()
            if updates.identity() != app:
                raise ConfigError("The running installation changed.")
            prepared.exchange(app, offer)
        except Exception:
            # A failed update must never launch the browser fallback or open another job.
            with contextlib.suppress(Exception):
                prepared.cancel()
            with contextlib.suppress(Exception):
                updates.record_failure(app, offer)

    def _local_checks(self, body: Row) -> str:
        """Run only the installed CPU suite catalog and exactly the approved downloads."""
        checks = qualification.suites()
        missing = [c["id"] for c in checks if not c["ready"]]
        if (
            not environments.inventory()["local"]
            or body["suites"] != [c["id"] for c in checks]
            or body["install"] != missing
        ):
            raise ConfigError("Local engines changed. Refresh Tools and review the packages again.")
        self._report = None
        self._reports = []
        for i, case in enumerate(checks, 1):
            name = case["id"]
            title = f"{i}/{len(checks)} · {case['title']}"

            def detail(message: str, prefix: str = title) -> None:
                """Use controlled activity names, never the output of a package installer."""
                self._progress(prefix + " · " + message)

            if name in missing:
                detail("Preparing a new private environment")
                environments.manage("install", name, "", detail)
            detail("Running fixed local checks")
            self._report = qualification.run(name, detail)
            self._reports.append(self._report)
            if not self._report["passed"]:
                return f"{case['title']} needs review. Stopped before the next suite."
        return "All local CPU checks passed."

    def _engines(self, plan: engine_setup.Plan, *, check: bool) -> str:
        """Publish immutable progress snapshots and authorize only complete preflights."""

        def publish(rows: list[Row]) -> None:
            """Copy row dictionaries before further updates on the worker thread."""
            with self._lock:
                self._batch = {
                    "selection": plan.selection.model_dump(),
                    "checking": check,
                    "rows": [r.copy() for r in rows],
                }

        ok = plan.execute(check=check, progress=self._progress, publish=publish)
        if check:
            if not ok:
                raise ConfigError(
                    "Check the packages and destinations below. No engines were installed."
                )
            with self._lock:
                self._review = engine_setup.Review.issue(plan)
            return "Dependencies resolved. Review the environments before installing."
        if not ok:
            raise ConfigError(
                "Setup stopped. Verified environments were kept. Check the results before retrying."
            )
        return "Selected engines installed and verified. No calculations were started."

    def _perform(self, body: Row) -> str:
        """Only the signed installer handoff may ask the OS to open an executable."""
        app = updates.identity()
        action = body["action"]
        if action in ("check-engines", "install-engines"):
            return self._engines(body["plan"], check=action == "check-engines")
        if action == "inspect-programs":
            query: engine_setup.ProgramCheck = body["query"]
            target = query.target.resolve()
            self._progress("Checking external programs on " + (target.host or "this computer"))
            found = engine_programs.inspect_programs(
                target.name, target.host or "", query.overrides
            )
            if target != query.target.resolve():
                raise ConfigError("Profile changed during program discovery. Check again.")
            with self._lock:
                self._checked = program_setup.CheckedPrograms(target, found, time.monotonic())
                self._programs = {
                    "target": query.target.model_dump(),
                    "overrides": query.overrides,
                    "rows": found,
                }
            return "Program lookup finished. No scientific programs were run."
        if action == "check-local":
            return self._local_checks(body)
        if action == "validate":
            self._reports = []
            self._report = None
            self._report = qualification.run(body["extra"], self._progress)
            return (
                "All checks passed."
                if self._report["passed"]
                else "One or more results are outside tolerance."
            )
        if action in ("install", "restore", "verify"):
            return environments.manage(
                action, body["extra"], body.get("generation", ""), self._progress
            )["message"]
        if action == "check":
            self._progress("Checking this edition on GitHub")
            prefs = updates.settings(app)
            self._offers = updates.discover(app, prefs)
            updates.configure(
                app,
                prefs.model_copy(
                    update={
                        "checked": int(time.time()),
                        "offers": self._offers,
                        "revision": app.revision,
                    }
                ),
            )
            for offer in self._offers:
                if updates.describe(app, offer)["action"] == "upgrade":
                    if prefs.mode == "download":
                        return self._stage(app, offer)
                    return "Update available · " + offer.build
            return "No newer compatible build found on this channel."
        items = self._offers if action == "download" else updates.cached(app)
        for item in items:
            if (item.revision, item.artifact.sha256) == (body["revision"], body["sha256"]):
                if action == "download":
                    return self._stage(app, item)
                if action == "install-update":
                    if not self._direct(app):
                        raise ConfigError("Open the installed Mac desktop to apply this update.")
                    self._require_idle()
                    self._progress("Preparing the application. Keep this window open.")
                    prepared = updates.prepare_mac(app, item)
                    with self._lock:
                        if self._closing:
                            prepared.cancel()
                            return "Update cancelled."
                        self._queued = (app, item, prepared)
                    return "Ready. Quit ChemRefine normally to install, then reopen it."
                if (app.public_key or app.channel != "preview") and not app.portable:
                    self._require_idle()
                updates.open_installer(app, item)
                return "Opened the verified download. Existing projects and workers are unchanged."
        raise ConfigError("This release changed or expired. Check for updates again.")

    def _execute(self, body: Row) -> None:
        """Keep untrusted installer output, environment variables and URLs out of errors."""
        try:
            result = {"message": self._perform(body)}
        except ConfigError as exc:
            result = {"error": str(exc), "message": ""}
        except Exception:
            result = {
                "error": "Task stopped. Check the network, storage and selected engine.",
                "message": "",
            }
        with self._lock:
            self._view.update(result, busy=False)
