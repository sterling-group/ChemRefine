"""Local service grants and admission holds, without delegating any computation."""

from __future__ import annotations

import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from chemrefine import federation_ledger, portable_files
from chemrefine.errors import ConfigError
from chemrefine.federation_ledger import Ledger, Limits, Usage

_USER = "student1"
_PEER = "student2"
_SERVICE = "lab1"
_RUN = "a" * 20
_NATIVE = "b" * 20
_PAYLOAD = "c" * 64
_FULL = Limits(concurrent=5, total_jobs=10, cpu_minutes=1000, submit=True, results=True)


@pytest.fixture
def ledger(tmp_path):
    db = Ledger(tmp_path / "lab ?#")
    db.initialize()
    for owner in (None, _USER, _PEER):
        db.grant(owner, _SERVICE, _FULL)
    return db


def _admit(db, *, minutes=60):
    permit = db.access(_USER, _SERVICE, cpu_minutes=minutes)
    return db.admit(_USER, _SERVICE, permit, _RUN, _NATIVE, _PAYLOAD, cpu_minutes=minutes)


def test_service_owns_protected_new_store(ledger, tmp_path):
    assert portable_files.is_private(ledger.root, directory=True)
    assert portable_files.is_private(ledger.path)
    with pytest.raises(ConfigError):
        ledger.initialize()
    with pytest.raises(ConfigError):
        Ledger(tmp_path / "missing").access(_USER, _SERVICE)
    assert ledger.usage(None, _SERVICE) == Usage(concurrent=0, total_jobs=0, cpu_minutes=0)
    sidecar = ledger.path.with_name(ledger.path.name + "-shm")
    os.close(portable_files.open_private(sidecar, exclusive=True))
    assert ledger.access(_USER, _SERVICE).allow_submit


@pytest.mark.skipif(os.name == "nt", reason="POSIX links and modes")
@pytest.mark.parametrize("attack", ["root", "database", "hardlink", "directory_link", "sidecar"])
def test_untrusted_store_fails_closed(attack, tmp_path, ledger):
    if attack == "root":
        ledger.root.chmod(0o755)
    elif attack == "database":
        ledger.path.chmod(0o644)
    elif attack == "hardlink":
        (tmp_path / "copy").hardlink_to(ledger.path)
    elif attack == "directory_link":
        linked = tmp_path / "link"
        linked.symlink_to(ledger.root)
        ledger = Ledger(linked)
    else:
        ledger.path.with_name(ledger.path.name + "-journal").symlink_to(tmp_path / "redirect")
    with pytest.raises(ConfigError):
        ledger.access(_USER, _SERVICE)


def test_corrupt_or_incompatible_database_does_not_echo_internal_details(ledger):
    with sqlite3.connect(ledger.path) as db:
        db.execute("PRAGMA user_version=10")
    db.close()
    with pytest.raises(ConfigError, match="version"):
        ledger.access(_USER, _SERVICE)
    ledger.path.write_bytes(b"private data" + b"X" * 100)
    with pytest.raises(ConfigError) as error:
        ledger.access(_USER, _SERVICE)
    assert "private data" not in str(error.value) and "sqlite" not in str(error.value).lower()


def test_two_grants_and_separate_permissions_required(tmp_path):
    db = Ledger(tmp_path / "ledger")
    db.initialize()
    with pytest.raises(ConfigError, match="No active"):
        db.access(_USER, _SERVICE)
    aggregate = db.grant(None, _SERVICE, _FULL)
    with pytest.raises(ConfigError, match="No active"):
        db.access(_USER, _SERVICE)
    limited = Limits(concurrent=1, total_jobs=1, cpu_minutes=60)
    member = db.grant(_USER, _SERVICE, limited)
    permit = db.access(_USER, _SERVICE)
    assert (permit.service_revision, permit.principal_revision) == (aggregate, member)
    assert not permit.allow_submit and not permit.allow_results
    with pytest.raises(ConfigError, match="allow"):
        db.admit(_USER, _SERVICE, permit, _RUN, _NATIVE, _PAYLOAD)
    with pytest.raises(ConfigError, match="allow"):
        db.access(_USER, _SERVICE, action="results")
    db.grant(_USER, _SERVICE, _FULL)
    db.grant(None, _SERVICE, limited.model_copy(update={"submit": True}))
    record = _admit(db)
    assert db.lookup(_USER, _SERVICE, _RUN) == record
    with pytest.raises(ConfigError, match="allow"):
        db.lookup(_USER, _SERVICE, _RUN, action="results")
    db.grant(None, _SERVICE, _FULL.model_copy(update={"submit": False}))
    assert db.access(_USER, _SERVICE, action="results").allow_results
    with pytest.raises(ConfigError, match="allow"):
        db.access(_USER, _SERVICE, action="submit")


@pytest.mark.parametrize("owner", [None, _USER])
@pytest.mark.parametrize("field,limit", [("total_jobs", 0), ("concurrent", 0), ("cpu_minutes", 59)])
def test_review_enforces_each_quota_for_both_owners(ledger, owner, field, limit):
    ledger.grant(owner, _SERVICE, _FULL.model_copy(update={field: limit}))
    with pytest.raises(ConfigError, match="quota"):
        ledger.access(_USER, _SERVICE)
    assert ledger.access(_USER, _SERVICE, action="status").allow_results


def test_overlapping_review_grants_expiry_and_authority_recheck(ledger, monkeypatch):
    clock = SimpleNamespace(time=lambda: 100)
    monkeypatch.setattr(federation_ledger, "time", clock)
    ledger.grant(None, _SERVICE, _FULL, hours=2)
    ledger.grant(_USER, _SERVICE, _FULL, hours=1)
    permit = ledger.access(_USER, _SERVICE)
    assert permit.expires_at == 3700
    clock.time = lambda: 3700
    with pytest.raises(ConfigError, match="No active"):
        ledger.admit(_USER, _SERVICE, permit, _RUN, _NATIVE, _PAYLOAD)
    ledger.grant(_USER, _SERVICE, _FULL, hours=3)
    changed = ledger.access(_USER, _SERVICE)
    assert changed.expires_at == 7300
    with pytest.raises(ConfigError, match="changed"):
        ledger.admit(_USER, _SERVICE, permit, _RUN, _NATIVE, _PAYLOAD)
    ledger.admit(_USER, _SERVICE, changed, _RUN, _NATIVE, _PAYLOAD)
    clock.time = lambda: 7400
    with pytest.raises(ConfigError, match="No active"):
        ledger.lookup(_USER, _SERVICE, _RUN)
    assert ledger.operator_lookup(_USER, _SERVICE, _RUN).state == "held"
    ledger.finish(_USER, _SERVICE, _RUN, "complete")
    assert ledger.usage(None, _SERVICE).concurrent == 0


@pytest.mark.parametrize("owner", [None, _USER])
def test_grant_replacement_cannot_reset_usage_or_transfer_prior_ownership(ledger, owner):
    permit = ledger.access(_USER, _SERVICE)
    held = _admit(ledger)
    ledger.grant(owner, _SERVICE, None)
    with pytest.raises(ConfigError, match="No active"):
        ledger.lookup(_USER, _SERVICE, _RUN)
    ledger.grant(owner, _SERVICE, _FULL)
    with pytest.raises(ConfigError, match="No such submission"):
        ledger.lookup(_USER, _SERVICE, _RUN, action="results")
    with pytest.raises(ConfigError, match="changed"):
        ledger.admit(_USER, _SERVICE, permit, "1" * 20, "2" * 20, _PAYLOAD)
    assert ledger.operator_lookup(_USER, _SERVICE, _RUN) == held
    assert ledger.usage(owner, _SERVICE) == Usage(concurrent=1, total_jobs=1, cpu_minutes=60)


@pytest.mark.parametrize("terminal", ["complete", "failed", "cancelled"])
def test_ambiguous_attempt_blocks_retry_and_terminal_is_idempotent(ledger, terminal):
    limits = Limits(concurrent=1, total_jobs=1, cpu_minutes=71, results=True, submit=True)
    ledger.grant(None, _SERVICE, limits)
    held = _admit(ledger, minutes=71)
    assert held.native_id == _NATIVE and held.payload_sha256 == _PAYLOAD and held.state == "held"
    reopened = Ledger(ledger.root)
    with pytest.raises(ConfigError, match="terminal"):
        reopened.finish(_USER, _SERVICE, _RUN, "unknown")
    with pytest.raises(ConfigError, match="quota"):
        reopened.access(_PEER, _SERVICE)
    assert reopened.lookup(_USER, _SERVICE, _RUN) == held
    reopened.finish(_USER, _SERVICE, _RUN, terminal)
    result = reopened.lookup(_USER, _SERVICE, _RUN, action="results")
    assert result.state == terminal and result.released is not None
    reopened.finish(_USER, _SERVICE, _RUN, terminal)
    assert reopened.lookup(_USER, _SERVICE, _RUN) == result
    with pytest.raises(ConfigError, match="terminal"):
        reopened.finish(_USER, _SERVICE, _RUN, "failed" if terminal == "complete" else "complete")
    with pytest.raises(ConfigError, match="quota"):
        reopened.access(_USER, _SERVICE)
    for owner in (None, _USER):
        assert ledger.usage(owner, _SERVICE) == Usage(concurrent=0, total_jobs=1, cpu_minutes=71)


def test_admission_globally_unique_but_authorization_is_owner_and_service_specific(ledger):
    _admit(ledger)
    for owner in (None, _USER):
        ledger.grant(owner, "lab2", _FULL)
    for user, service in ((_PEER, _SERVICE), (_USER, "lab2")):
        permit = ledger.access(user, service)
        for action in ("status", "results"):
            with pytest.raises(ConfigError, match="No such"):
                ledger.lookup(user, service, _RUN, action=action)
        with pytest.raises(ConfigError, match="No such"):
            ledger.finish(user, service, _RUN, "complete")
        for r, n in ((_RUN, "2" * 20), ("3" * 20, _NATIVE)):
            with pytest.raises(ConfigError, match="already used") as error:
                ledger.admit(user, service, permit, r, n, _PAYLOAD)
            assert _USER not in str(error.value)
        assert ledger.usage(user, service).total_jobs == 0
    assert ledger.usage(None, _SERVICE).concurrent == 1


@pytest.mark.parametrize("same_user", [True, False])
def test_parallel_admission_serializes_current_capacity(ledger, same_user):
    ledger.grant(_USER if same_user else None, _SERVICE, _FULL.model_copy(update={"concurrent": 1}))
    gate = threading.Barrier(2, timeout=15)

    def attempt(args):
        i, user = args
        db = Ledger(ledger.root)
        permit = db.access(user, _SERVICE)
        gate.wait()
        try:
            return db.admit(user, _SERVICE, permit, str(i) * 20, str(i + 2) * 20, _PAYLOAD)
        except ConfigError as error:
            assert "quota" in str(error)
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, [(1, _USER), (2, _USER if same_user else _PEER)]))
    assert sum(r is not None for r in results) == 1
    assert ledger.usage(None, _SERVICE) == Usage(concurrent=1, total_jobs=1, cpu_minutes=60)


def test_invalid_requests_and_tampering_are_rejected_without_charge(ledger):
    with pytest.raises(ValidationError):
        Limits.model_validate({"concurrent": 1, "total_jobs": 2, "cpu_minutes": 100, "submit": 1})
    for lifetime in (-1, 0, True, 8761):
        with pytest.raises(ConfigError):
            ledger.grant(None, _SERVICE, _FULL, hours=lifetime)
    with pytest.raises(ConfigError):
        ledger.grant(None, _SERVICE, _FULL.model_copy(update={"submit": "yes"}))
    with pytest.raises(ConfigError):
        ledger.grant("", _SERVICE, _FULL)
    with pytest.raises(ConfigError):
        ledger.access(_USER, "secret/file")
    with pytest.raises(ConfigError, match="Unknown"):
        ledger.access(_USER, _SERVICE, action="new")
    with pytest.raises(ConfigError, match="Expected"):
        ledger.lookup(_USER, _SERVICE, _RUN, action="submit")
    permit = ledger.access(_USER, _SERVICE)
    for minutes in (True, 0, -1, 10**12 + 1, "60", 1.5):
        with pytest.raises(ConfigError, match="CPU-minute"):
            ledger.access(_USER, _SERVICE, cpu_minutes=minutes)
        with pytest.raises(ConfigError, match="CPU-minute"):
            ledger.admit(_USER, _SERVICE, permit, _RUN, _NATIVE, _PAYLOAD, cpu_minutes=minutes)
    with pytest.raises(ConfigError, match="changed"):
        ledger.admit(_USER, _SERVICE, permit, _RUN, _NATIVE, _PAYLOAD, cpu_minutes=1)
    with pytest.raises(ConfigError):
        ledger.admit(_USER, _SERVICE, permit, "../bad", _NATIVE, _PAYLOAD)
    assert ledger.usage(None, _SERVICE) == Usage(concurrent=0, total_jobs=0, cpu_minutes=0)
