"""Private admission authority for a service operator.

Principals come from authenticated transport. Peer operations require both grants.
A hold commits before provider dispatch. Only a known terminal receipt releases
the concurrent slot. Charges always remain, including after policy changes.
"""

from __future__ import annotations

import os
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter

from chemrefine import io, portable_files
from chemrefine import remote_wire as wire
from chemrefine.errors import ConfigError, WriteRefusedError
from chemrefine.resources import ResourceName

_SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE grants (
    revision INTEGER PRIMARY KEY,
    principal TEXT NOT NULL, service TEXT NOT NULL,
    issued INTEGER NOT NULL, expires INTEGER NOT NULL, policy TEXT
);
CREATE INDEX current_grant ON grants(service, principal, revision);
CREATE TABLE admissions (
    run_id TEXT PRIMARY KEY NOT NULL, native_id TEXT UNIQUE NOT NULL,
    principal TEXT NOT NULL, service TEXT NOT NULL, payload_sha256 TEXT NOT NULL,
    service_revision INTEGER NOT NULL REFERENCES grants(revision),
    principal_revision INTEGER NOT NULL REFERENCES grants(revision),
    cpu_minutes INTEGER NOT NULL CHECK(cpu_minutes > 0),
    state TEXT NOT NULL CHECK(state IN ('held','complete','failed','cancelled')),
    admitted INTEGER NOT NULL, released INTEGER
);
CREATE INDEX usage_by_owner ON admissions(service, principal, state);
PRAGMA user_version=1;
COMMIT;
"""
# An empty string is never a valid authenticated principal.
_SERVICE = ""
_NAME = TypeAdapter(ResourceName)
_RUN_ID = TypeAdapter(wire.ID)
_Charge = Annotated[int, Field(ge=1, le=10**12)]
_Action = Literal["review", "submit", "status", "results"]


class Limits(wire.Record):
    """One service or principal's concurrent and lifetime allocation."""

    concurrent: int = Field(ge=0, le=10**12)
    total_jobs: int = Field(ge=0, le=10**12)
    cpu_minutes: int = Field(ge=0, le=10**12)
    submit: bool = False
    results: bool = False


class Permit(wire.Record):
    """Intersection of current grants at review time. This reserves no capacity."""

    service_revision: int = Field(gt=0)
    principal_revision: int = Field(gt=0)
    expires_at: int
    allow_submit: bool
    allow_results: bool
    cpu_minutes: _Charge = 60


class Usage(wire.Record):
    """Concurrent holds and cumulative charges across every grant revision."""

    concurrent: int = Field(ge=0)
    total_jobs: int = Field(ge=0)
    cpu_minutes: int = Field(ge=0)


class Admission(wire.Record):
    """Operator-owned binding to a single provider run."""

    principal: ResourceName
    service: ResourceName
    run_id: wire.ID
    native_id: wire.ID
    payload_sha256: wire.Digest
    state: Literal["held", "complete", "failed", "cancelled"]
    service_revision: int = Field(gt=0)
    principal_revision: int = Field(gt=0)
    cpu_minutes: _Charge
    admitted: int
    released: int | None = None


def _usage(db: sqlite3.Connection, principal: str, service: str) -> Usage:
    """Sum actual records rather than maintaining independently decremented counters."""
    row = db.execute(
        """SELECT COALESCE(SUM(state='held'),0) AS concurrent, COUNT(*) AS total_jobs,
                  COALESCE(SUM(cpu_minutes),0) AS cpu_minutes
           FROM admissions WHERE service=? AND (principal=? OR ?='')""",
        (service, principal, principal),
    ).fetchone()
    return Usage.model_validate(dict(row))


def _permit(
    db: sqlite3.Connection, principal: str, service: str, action: _Action, cpu_minutes: int
) -> Permit:
    """Recheck both scopes under the same lock used by the admission insert."""
    _NAME.validate_python(principal, strict=True)
    _NAME.validate_python(service, strict=True)
    if type(cpu_minutes) is not int or not 1 <= cpu_minutes <= 10**12:
        raise ConfigError("The CPU-minute charge must be a positive bounded integer.")
    if action not in ("review", "submit", "status", "results"):
        raise ConfigError("Unknown ledger operation.")
    grants = []
    for owner in (_SERVICE, principal):
        row = db.execute(
            """SELECT revision,expires,policy FROM grants
               WHERE service=? AND principal=? ORDER BY revision DESC LIMIT 1""",
            (service, owner),
        ).fetchone()
        if row is None or row["policy"] is None or row["expires"] <= time.time():
            raise ConfigError("No active grant for this request.")
        limits = Limits.model_validate_json(row["policy"])
        if action in ("review", "submit"):
            used = _usage(db, owner, service)
            if (
                used.concurrent >= limits.concurrent
                or used.total_jobs >= limits.total_jobs
                or used.cpu_minutes + cpu_minutes > limits.cpu_minutes
            ):
                raise ConfigError("The request exceeds an allocation quota.")
        grants.append((row["revision"], row["expires"], limits))
    aggregate, individual = grants
    permit = Permit(
        service_revision=aggregate[0],
        principal_revision=individual[0],
        expires_at=min(aggregate[1], individual[1]),
        allow_submit=aggregate[2].submit and individual[2].submit,
        allow_results=aggregate[2].results and individual[2].results,
        cpu_minutes=cpu_minutes,
    )
    if (action == "submit" and not permit.allow_submit) or (
        action == "results" and not permit.allow_results
    ):
        raise ConfigError("Grant does not allow this operation.")
    return permit


def _record(db: sqlite3.Connection, principal: str, service: str, run_id: str) -> Admission:
    """Scope every lookup by both owner and service before returning any metadata."""
    row = db.execute(
        "SELECT * FROM admissions WHERE principal=? AND service=? AND run_id=?",
        (
            _NAME.validate_python(principal, strict=True),
            _NAME.validate_python(service, strict=True),
            _RUN_ID.validate_python(run_id, strict=True),
        ),
    ).fetchone()
    if row is None:
        raise ConfigError("No such submission.")
    return Admission.model_validate(dict(row))


class Ledger:
    """Service-owned SQLite ledger. No provider calls are made inside transactions."""

    def __init__(self, root: Path):
        self.root = root.absolute()
        self.path = self.root / "federation.sqlite3"

    @contextmanager
    def _transaction(self, *, create: bool = False) -> Iterator[sqlite3.Connection]:
        """Refuse unsafe paths and commit policy checks and changes as a single unit."""
        try:
            if self.root.resolve() != self.root:
                raise ConfigError("Use a private ledger directory without links.")
            if create:
                with io.user_write(self.root):
                    portable_files.mkdir_private(self.root)
                    os.close(portable_files.open_private(self.path, exclusive=True))
            if not portable_files.is_private(
                self.root, directory=True
            ) or not portable_files.is_private(self.path):
                raise ConfigError("The ledger must be private and service-owned.")
            for suffix in ("-journal", "-wal", "-shm"):
                try:
                    if not portable_files.is_private(self.path.with_name(self.path.name + suffix)):
                        raise ConfigError("Unsafe federation ledger sidecar.")
                except FileNotFoundError:
                    pass
            with (
                io.user_write(self.path),
                closing(
                    sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=15)
                ) as db,
                db,
            ):
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("PRAGMA synchronous=FULL")
                db.execute("PRAGMA foreign_keys=ON")
                if create:
                    db.executescript(_SCHEMA)
                db.execute("BEGIN IMMEDIATE")
                if db.execute("PRAGMA user_version").fetchone()[0] != 1:
                    raise ConfigError("Unsupported federation ledger version.")
                yield db
        except (OSError, RuntimeError, sqlite3.Error, WriteRefusedError, ValueError):
            raise ConfigError("Invalid request or unavailable federation ledger.") from None

    def initialize(self) -> None:
        """Create a new private directory and empty ledger. Never replace an existing one."""
        with self._transaction(create=True):
            pass

    def grant(
        self, principal: str | None, service: str, limits: Limits | None, *, hours: int = 24
    ) -> int:
        """Append a policy revision or revoke it. None as principal sets the service limit."""
        if limits is not None and (
            type(limits) is not Limits or type(hours) is not int or not 1 <= hours <= 8760
        ):
            raise ConfigError("Expected validated limits and a grant of 1 to 8760 hours.")
        with self._transaction() as db:
            owner = _SERVICE if principal is None else _NAME.validate_python(principal, strict=True)
            _NAME.validate_python(service, strict=True)
            policy = (
                Limits.model_validate(vars(limits)).model_dump_json()
                if limits is not None
                else None
            )
            now = int(time.time())
            row = db.execute(
                "INSERT INTO grants(principal,service,issued,expires,policy) VALUES(?,?,?,?,?)",
                (owner, service, now, now + hours * 3600 if policy else now, policy),
            )
            return int(row.lastrowid or 0)

    def access(
        self, principal: str, service: str, *, action: _Action = "review", cpu_minutes: int = 60
    ) -> Permit:
        """Check live permissions. Only review and submit check remaining allocation."""
        with self._transaction() as db:
            return _permit(db, principal, service, action, cpu_minutes)

    def admit(
        self,
        principal: str,
        service: str,
        permit: Permit,
        run_id: str,
        native_id: str,
        payload_sha256: str,
        *,
        cpu_minutes: int = 60,
        quote_expires_at: int | None = None,
    ) -> Admission:
        """Durably reserve one launch. Lost replies must be resolved by the original ID."""
        with self._transaction() as db:
            current = _permit(db, principal, service, "submit", cpu_minutes)
            if (
                type(permit) is not Permit
                or Permit.model_validate(vars(permit)) != current
                or current.expires_at <= time.time()
                or (
                    quote_expires_at is not None
                    and (type(quote_expires_at) is not int or quote_expires_at <= time.time())
                )
            ):
                raise ConfigError("Grant changed or expired. Review a fresh request.")
            record = Admission(
                principal=principal,
                service=service,
                run_id=run_id,
                native_id=native_id,
                payload_sha256=payload_sha256,
                state="held",
                service_revision=current.service_revision,
                principal_revision=current.principal_revision,
                cpu_minutes=cpu_minutes,
                admitted=int(time.time()),
            )
            try:
                db.execute(
                    """INSERT INTO admissions VALUES(
                    :run_id,:native_id,:principal,:service,:payload_sha256,:service_revision,
                    :principal_revision,:cpu_minutes,:state,:admitted,:released)""",
                    record.model_dump(),
                )
            except sqlite3.IntegrityError:
                raise ConfigError(
                    "Submission ID already used. Check the original receipt."
                ) from None
            return record

    def lookup(
        self,
        principal: str,
        service: str,
        run_id: str,
        *,
        action: Literal["status", "results"] = "status",
    ) -> Admission:
        """Return only an owner's original receipt under unchanged, still-active grants."""
        if action not in ("status", "results"):
            raise ConfigError("Expected status or results.")
        with self._transaction() as db:
            permit = _permit(db, principal, service, action, 60)
            row = _record(db, principal, service, run_id)
            if (
                row.service_revision != permit.service_revision
                or row.principal_revision != permit.principal_revision
            ):
                raise ConfigError("No such submission.")
            return row

    def operator_lookup(self, principal: str, service: str, run_id: str) -> Admission:
        """Local operator only. Inspect a specific hold after grant expiry or revocation."""
        with self._transaction() as db:
            return _record(db, principal, service, run_id)

    def finish(self, principal: str, service: str, run_id: str, state: str) -> None:
        """Operator only. Release a hold after a verified terminal outcome, at most once."""
        if type(state) is not str or state not in ("complete", "failed", "cancelled"):
            raise ConfigError("A confirmed terminal state is required.")
        with self._transaction() as db:
            row = _record(db, principal, service, run_id)
            if row.state == state:
                return
            if row.state != "held":
                raise ConfigError("Cannot change a terminal outcome.")
            db.execute(
                "UPDATE admissions SET state=?,released=? WHERE run_id=? AND state='held'",
                (state, int(time.time()), row.run_id),
            )

    def usage(self, principal: str | None, service: str) -> Usage:
        """Operator only. Inspect cumulative usage even if the grant is no longer active."""
        with self._transaction() as db:
            owner = _SERVICE if principal is None else _NAME.validate_python(principal, strict=True)
            return _usage(db, owner, _NAME.validate_python(service, strict=True))
