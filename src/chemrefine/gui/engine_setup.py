"""Reviewed desktop package sets. Each resolver runs on the machine that will use it."""

from __future__ import annotations

import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import Field

from chemrefine import compute, environments, remote, worker_setup, worker_wheels
from chemrefine import remote_wire as wire
from chemrefine.errors import ConfigError

Row = dict[str, Any]
REVIEW_SECONDS = 30 * 60


class Destination(wire.Record):
    """Bind requests to the saved profile and the host the operator actually saw."""

    name: str = Field(min_length=1, max_length=64)
    kind: Literal["local", "ssh", "cluster", "cloud"]
    host: str = Field(max_length=253)

    def resolve(self) -> compute.Target:
        """Never accept an unsaved SSH address, changed alias or implicit local fallback."""
        target = compute.get_target(self.name)
        if (
            (self.kind, self.host) != (target.kind, target.host or "")
            or (self.kind == "local" and self.name != "here")
            or (remote.scheduler_host(self.host) and self.kind != "cluster")
        ):
            raise ConfigError("Check the saved destination in Compute. Use Remote Slurm for G2.")
        return target


class DestinationSource(Destination):
    """One explicit source preference per machine."""

    source: Literal["auto", "online", "offline"]


class Selection(wire.Record):
    """Only registered package groups and known target types can be requested."""

    targets: list[DestinationSource] = Field(min_length=1, max_length=16)
    extras: list[str] = Field(min_length=1, max_length=32)
    layout: Literal["combined", "separate"]
    timeout_minutes: int = Field(ge=1, le=180)

    def profiles(self) -> tuple[compute.Target, ...]:
        """Resolve again at confirmation and execution to catch changed targets."""
        if len(set(self.extras)) != len(self.extras) or not set(self.extras) <= set(
            environments.probes()
        ):
            raise ConfigError("Choose distinct registered engine packages.")
        if len({t.host for t in self.targets}) != len(self.targets):
            raise ConfigError("Select each computer or SSH alias only once.")
        for target in self.targets:
            if target.kind == "local" and (
                target.source != "auto" or not environments.inventory()["local"]
            ):
                raise ConfigError("Local package installation is unavailable on this computer.")
        return tuple(target.resolve() for target in self.targets)

    def groups(self) -> list[tuple[str, ...]]:
        """Preserve the chosen order of separate installations and canonicalize each set."""
        if self.layout == "combined":
            return [tuple(sorted(self.extras))]
        return [(extra,) for extra in self.extras]


class Batch(wire.Record):
    """An installer must present the matching single-use compatibility review."""

    action: Literal["check-engines", "install-engines"]
    confirm: Literal[True]
    selection: Selection
    review: str = Field(default="", pattern="^([a-f0-9]{32})?$")


class ProgramCheck(wire.Record):
    """Look for installed executables without starting them or modifying a workflow."""

    action: Literal["inspect-programs"]
    confirm: Literal[True]
    target: Destination
    overrides: dict[str, str] = Field(max_length=32)


@dataclass(frozen=True)
class Plan:
    """A private snapshot of every destination, including its original profile settings."""

    selection: Selection
    profiles: tuple[compute.Target, ...]

    @classmethod
    def prepare(cls, request: Batch, review: Review | None) -> Plan:
        """Authorize only the exact successful check and reject expired or stale inputs."""
        plan = cls(request.selection, request.selection.profiles())
        if request.action == "install-engines":
            if not (
                review
                and review.plan == plan
                and time.monotonic() < review.expires
                and secrets.compare_digest(review.token, request.review)
            ):
                raise ConfigError("Check compatibility again for these engines and destinations.")
        elif request.review:
            raise ConfigError("Start a fresh compatibility check.")
        return plan

    def execute(
        self, *, check: bool, progress: Callable[[str], None], publish: Callable[[list[Row]], None]
    ) -> bool:
        """Check each group; stop installation on failure without rolling back verified groups."""
        groups = self.selection.groups()
        jobs = [
            (target, profile, group)
            for target, profile in zip(self.selection.targets, self.profiles, strict=True)
            for group in groups
        ]
        rows: list[Row] = [
            {
                "target": t.name,
                "host": t.host,
                "extras": list(group),
                "state": "waiting",
                "mode": source(t, group),
                "message": "",
                "path": "",
            }
            for t, _, group in jobs
        ]
        publish(rows)
        ok = True
        for index, (target, profile, group) in enumerate(jobs):
            row = rows[index]
            if not check and not ok:
                row["state"] = "skipped"
                continue
            row["state"] = "checking" if check else "installing"
            publish(rows)
            prefix = (
                f"{index + 1}/{len(jobs)} · {target.host or 'This computer'} · {', '.join(group)}"
            )

            def update(message: str, label: str = prefix) -> None:
                """Keep package-manager output out of the public operation state."""
                progress(f"{label} · {message}")

            update("Checking dependencies" if check else "Preparing environment")
            try:
                if target.resolve() != profile:
                    raise ConfigError("Destination changed. Review the profile in Compute.")
                row["path"] = run_group(
                    target, group, row["mode"], self.selection.timeout_minutes, update, check=check
                )
            except ConfigError as exc:
                ok = False
                row["state"] = (
                    "conflict" if str(exc).startswith("Dependency conflict") else "failed"
                )
                row["message"] = str(exc)
            except Exception:
                ok = False
                row.update(
                    state="failed", message="Check the connection, package source and free space."
                )
            else:
                row["state"] = "compatible" if check else "installed"
            publish(rows)
        publish(rows)
        return ok


@dataclass(frozen=True)
class Review:
    """Only a successful check creates an approval token. Do not persist it on disk."""

    plan: Plan
    token: str
    expires: float

    @classmethod
    def issue(cls, plan: Plan) -> Review:
        """Start the review lifetime after the last resolver finishes."""
        return cls(plan, secrets.token_hex(16), time.monotonic() + REVIEW_SECONDS)


def source(target: DestinationSource, group: tuple[str, ...]) -> str:
    """Mirror the existing G2 preference without downgrading explicit offline requests."""
    if target.kind == "local":
        return "local"
    if target.source != "auto":
        return target.source
    if remote.scheduler_host(target.host) and len(group) == 1 and group[0] in worker_wheels.EXTRAS:
        return "offline"
    return "online"


def run_group(
    target: DestinationSource,
    group: tuple[str, ...],
    mode: str,
    minutes: int,
    progress: Callable[[str], None],
    *,
    check: bool,
) -> str:
    """Use only the existing verified desktop and remote worker installation paths."""
    if mode == "local":
        if check:
            environments.check_set(group, progress)
            return ""
        return environments.install_set(group, progress)
    if mode == "offline" and (len(group) != 1 or group[0] not in worker_wheels.EXTRAS):
        raise ConfigError(
            "No offline catalog for this selection. Choose separate cataloged engines "
            "or allow downloads on the host."
        )
    return worker_setup.manage_set(
        target.name, target.host, group, mode, minutes, progress, check=check
    )
