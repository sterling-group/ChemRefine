"""One local vendor installation at a time, with explicit review and in-app questions."""

from __future__ import annotations

import os
import re
import secrets
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError

from chemrefine import compute, engine_programs, io, portable_files
from chemrefine import remote_wire as wire
from chemrefine.errors import ConfigError
from chemrefine.gui import (
    engine_setup,
    program_links,
    program_picker,
    program_setup,
    vendor_files,
    vendor_runner,
)

Row = dict[str, Any]
_REVIEW_SECONDS = 900
_STALE = "This installer step has changed. Refresh setup before continuing."
_INACTIVE = {"idle", "cancelled", "failed", "linked", "locate"}


class Prepare(wire.Record):
    """Select a vendor, never an installer path, URL or arbitrary arguments."""

    action: Literal["prepare"]
    target: engine_setup.Destination
    program: str = Field(max_length=64)
    confirm: Literal[True]


class License(wire.Record):
    """A native picker sends the license directly to a linked private installation."""

    action: Literal["license"]
    target: engine_setup.Destination
    program: str = Field(max_length=64)
    paths: dict[str, str] = Field(max_length=8)
    confirm: Literal[True]


class Action(wire.Record):
    """A confirmation is valid only for the reviewed artifact in this session."""

    id: str = Field(pattern=r"^[0-9a-f]{24}$")
    action: Literal["install", "stop", "answer"]
    digest: str = Field(default="", pattern=r"^[0-9a-f]{64}$")
    revision: int = Field(default=-1, ge=0)
    answer: str = Field(default="", max_length=1024)
    confirm: bool = False


def _local(destination: engine_setup.Destination) -> compute.Target:
    """No SSH alias, scheduler, elevation or implicit host fallback."""
    target = destination.resolve()
    if (
        target.kind != "local"
        or target.name != "here"
        or target.host
        or sys.platform not in ("darwin", "linux")
        or os.geteuid() == 0
    ):
        raise ConfigError("Install as a regular user on this Mac or Linux desktop.")
    return target


def _root() -> Path:
    """Keep old installations intact and avoid spaces in paths for vendor scripts."""
    folder = Path.home().resolve(strict=True) / "ChemRefine-Programs"
    if not re.fullmatch(r"/[\w./-]+", str(folder)):
        raise ConfigError("The vendor installer needs a home path without spaces or symbols.")
    with io.user_write(folder):
        portable_files.mkdir_private(folder, exist_ok=True)
    return folder


def _verify(target: compute.Target, program: str, destination: Path) -> bool:
    """A zero exit code alone can mean the vendor cancelled installation."""
    if destination.resolve() != destination or not io.dir_there(destination):
        return False
    overrides = {program: str(destination)}
    for field in engine_programs.override_fields():
        if field["program"] == program and field["kind"] == "root":
            overrides[field["name"]] = str(destination)
    rows = engine_programs.inspect_programs(target.name, "", overrides)
    for row in rows:
        if row["name"] == program and row["available"]:
            paths = row["paths"]
            if all(Path(p).resolve().is_relative_to(destination) for p in paths.values()):
                program_links.link_new(target, program, paths)
                return True
    return False


class Session:
    """Own the subprocess and its single-use approval independently of page refreshes."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._gate = threading.Event()
        self._screen = vendor_runner.Interaction()
        self._thread: threading.Thread | None = None
        self._closing = False
        self._cancel = False
        self._expires = 0.0
        self._state: Row = {"phase": "idle"}

    def _view(self) -> Row:
        """Only a dedicated local request receives the current vendor question."""
        state = self._state.copy()
        if state["phase"] == "running":
            state.update(self._screen.snapshot())
        return state

    def _phase(self, phase: str, message: str, **values: Any) -> None:
        """Update status without including raw errors, installer answers or logs."""
        with self._lock:
            self._state.update(phase=phase, message=message, **values)

    def handle(self, data: Row) -> Row:
        """Validate each transition. A status request cannot create or resume work."""
        try:
            if data == {"action": "status"}:
                with self._lock:
                    return self._view()
            if data.get("action") in ("prepare", "license"):
                if data.get("confirm") is not True:
                    raise ConfigError("Confirm the selected program and computer.")
                if data["action"] == "license":
                    return self._license(License.model_validate(data))
                return self._prepare(Prepare.model_validate(data))
            action = Action.model_validate(data)
            required = {
                "install": {"digest", "confirm"},
                "answer": {"answer", "revision"},
                "stop": {"confirm"},
            }
            if data.keys() != {"id", "action", *required[action.action]}:
                raise ConfigError(_STALE)
            with self._lock:
                self._advance(action)
                return self._view()
        except ValidationError:
            raise ConfigError("Check the installer request and try again.") from None

    def running(self) -> bool:
        """Report whether closing this window would interrupt program setup."""
        with self._lock:
            return self._state["phase"] not in _INACTIVE or bool(
                self._thread and self._thread.is_alive()
            )

    def _idle(self) -> None:
        """Guard file dialogs too, including simultaneous requests in two views."""
        if (
            self._closing
            or self._state["phase"] not in _INACTIVE
            or (self._thread and self._thread.is_alive())
        ):
            raise ConfigError("Finish the current program setup first.")

    def _license(self, query: License) -> Row:
        """The browser never handles the license file or its contents."""
        from chemrefine.gui import vendor_license

        with self._lock:
            self._idle()
            guide = program_setup.installer_guide(query.program)
            if "license_name" not in guide:
                raise ConfigError("Choose a program with a file-based license.")
            placed = vendor_license.place(_local(query.target), query.program, guide, query.paths)
            return {"placed": placed}

    def _prepare(self, query: Prepare) -> Row:
        """A local executable must come directly from the native chooser."""
        target = _local(query.target)
        guide = program_setup.installer_guide(query.program)
        with self._lock:
            self._idle()
            if query.program in program_links.links(target):
                raise ConfigError("A link already exists. Review it in Manage before installing.")
            self._cancel = False
            self._screen = vendor_runner.Interaction()
            self._gate = threading.Event()
            self._state = {
                "id": secrets.token_hex(12),
                "program": query.program,
                "phase": "choosing",
                "message": "Select your vendor download.",
            }
        selected = None
        try:
            if "download" not in guide:
                picked = program_picker.pick("installer")
                if picked is None:
                    raise ConfigError("Open the native desktop app to choose a vendor installer.")
                if not picked:
                    self._phase("cancelled", "No installer selected.")
                    return self._view()
                selected = Path(picked)
            with self._lock:
                if self._closing or self._cancel:
                    self._phase("cancelled", "Setup stopped.")
                    return self._view()
                self._phase("preparing", "Preparing the vendor installer for review.")
                self._thread = threading.Thread(
                    target=self._work,
                    args=(target, query.program, guide, selected),
                    daemon=True,
                    name="vendor-setup",
                )
                self._thread.start()
                return self._view()
        except Exception:
            self._phase("failed", "Could not open the vendor installer.")
            raise

    def _advance(self, step: Action) -> None:
        """No login, terms, registration or license question is answered automatically."""
        phase = self._state["phase"]
        if step.id != self._state.get("id") or phase in _INACTIVE or self._cancel:
            raise ConfigError(_STALE)
        if step.action == "stop":
            if phase == "checking" or not step.confirm:
                raise ConfigError(_STALE)
            self._stop()
        elif step.action == "install":
            if (
                phase != "review"
                or not step.confirm
                or time.monotonic() >= self._expires
                or step.digest != self._state["digest"]
            ):
                raise ConfigError(_STALE)
            self._phase("starting", "Rechecking the approved installer.")
            self._gate.set()
        else:
            if phase != "running" or step.revision < 0:
                raise ConfigError(_STALE)
            self._screen.reply(step.answer, step.revision)

    def _work(
        self, target: compute.Target, name: str, guide: dict[str, str], selected: Path | None
    ) -> None:
        """Hold a cross-process lock through preparation, interactive setup and linking."""
        try:
            root = _root()
            with (
                io.user_write(root),
                os.fdopen(portable_files.open_private(root / ".setup.lock"), "r+b") as lock,
            ):
                try:
                    portable_files.lock(lock.fileno(), blocking=False)
                except BlockingIOError:
                    raise ConfigError("Program setup is already open on this computer.") from None
                with tempfile.TemporaryDirectory(dir=root, prefix=".setup-") as tmp:
                    result = self._install(target, name, guide, selected, Path(tmp))
            self._phase(*result)
        except ConfigError as error:
            self._phase(
                "cancelled" if self._cancel else "failed",
                "Setup stopped. Existing links were kept." if self._cancel else str(error),
            )
        except Exception:
            self._phase(
                "failed",
                "Setup could not finish. Check permissions, free space and the selected installer.",
            )
        finally:
            self._screen.clear()

    def _install(
        self,
        target: compute.Target,
        name: str,
        guide: dict[str, str],
        selected: Path | None,
        work: Path,
    ) -> tuple[str, str]:
        """Pin the selected bytes and publish only a verified, newly created installation."""
        dest = work.parent / (name + "-" + self._state["id"])
        artifact = vendor_files.prepare(guide, selected, work)
        with self._lock:
            if self._cancel:
                raise ConfigError(_STALE)
            self._expires = time.monotonic() + _REVIEW_SECONDS
            self._phase(
                "review",
                "Ready to install on this computer.",
                filename=artifact.filename,
                digest=artifact.digest,
                size=artifact.size,
                destination=str(dest),
            )
        if not self._gate.wait(_REVIEW_SECONDS):
            raise ConfigError("The installer review expired. Select the download again.")
        with self._lock:
            if self._cancel or self._state["phase"] != "starting":
                raise ConfigError(_STALE)
        artifact.verify()
        if not io.absent(dest) or dest.is_symlink() or name in program_links.links(target):
            raise ConfigError("The installation or link changed. Check existing programs first.")
        argv = [str(artifact.path)]
        if guide["destination_mode"] == "prefix":
            argv.extend(["--", "-p", str(dest)])
        elif guide.get("folder_prompt") and guide.get("sha256") == artifact.digest:
            self._screen.installation_folder(guide["folder_prompt"], dest)
        with self._lock:
            if self._cancel:
                raise ConfigError(_STALE)
            self._phase("running", "Follow the vendor's questions here.")
        status = vendor_runner.run(argv, work, self._screen)
        self._screen.clear()
        with self._lock:
            if self._cancel:
                raise ConfigError(_STALE)
            self._phase("checking", "Checking installed files.")
        if status:
            raise ConfigError(
                "The installer did not finish. Check the vendor requirements and available space."
            )
        if _verify(target, name, dest):
            return (
                "linked",
                "Files found and linked on this computer. License access has not been tested.",
            )
        return (
            "locate",
            "Files were not found in the suggested folder. Select the installed folder below.",
        )

    def _stop(self) -> None:
        """Prevent a late process start or link after cancellation."""
        self._cancel = True
        self._screen.stop()
        self._gate.set()
        self._phase("stopping", "Stopping setup. Partial installation files may remain.")

    def close(self) -> None:
        """Never leave installer questions running when the desktop session ends."""
        with self._lock:
            self._closing = True
            if self._state["phase"] not in _INACTIVE and self._state["phase"] != "checking":
                self._stop()
            thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=5)
