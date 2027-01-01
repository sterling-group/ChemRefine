"""Authenticated pool and SSH endpoints, with a real profile store and fake operators."""

from __future__ import annotations

import subprocess
from unittest.mock import Mock

import pytest

from chemrefine import pool, remote
from chemrefine.errors import ConfigError
from chemrefine.gui.app import create_app

_AUTH = {"X-ChemRefine-Token": "test"}
_REVIEW = {"name": "lab", "directory": "batch folder"}
_LAUNCH = {**_REVIEW, "approve": "a" * 64}
_ID = "b" * 20
_RUN = {"run_id": _ID}
_POOL = {
    "name": "lab",
    "members": [{"profile": "here", "minutes": 5}],
    "policy": {"max_cpus": 4, "deadline_minutes": 30},
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    forbidden = Mock(side_effect=AssertionError("unexpected live operation"))
    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    yield create_app(token="test").test_client()
    forbidden.assert_not_called()


@pytest.fixture
def actions(monkeypatch):
    calls = Mock()
    for module, group in [(pool, calls.pool), (remote, calls.remote)]:
        for operation in ("recent", "preview", "launch", "recover"):
            method = getattr(group, operation)
            method.return_value = {
                "recent": [_RUN],
                "preview": {"approval": _LAUNCH["approve"]},
            }.get(operation, _RUN)
            monkeypatch.setattr(module, operation, method)
    calls.pool.stop.return_value = _RUN
    monkeypatch.setattr(pool, "stop", calls.pool.stop)
    return calls


def _post(client, path, body):
    reply = client.post("/api/" + path, json=body, headers=_AUTH)
    assert reply.status_code == 200, reply.text
    assert reply.cache_control.no_store
    return reply.get_json()


def test_session_token_gate_precedes_all_profile_or_execution_actions(client, actions):
    for endpoint in ("pools", "remote"):
        assert client.get("/api/" + endpoint).status_code == 401
        for operation, body in (("plan", _REVIEW), ("launch", _LAUNCH), ("recover", _RUN)):
            assert client.post(f"/api/{endpoint}/{operation}", json=body).status_code == 401
    for endpoint, payload in (
        ("pools", _POOL),
        ("pools/remove", {"name": "lab"}),
        ("pools/stop", _RUN),
    ):
        assert client.post("/api/" + endpoint, json=payload).status_code == 401
    assert actions.mock_calls == []


def test_private_pool_crud_returns_catalog_and_local_receipts(client, actions):
    empty = client.get("/api/pools", headers=_AUTH)
    assert empty.cache_control.no_store and empty.get_json() == {"pools": [], "runs": [_RUN]}
    saved = _post(client, "pools", _POOL)
    assert saved["pools"][0]["name"] == "lab" and saved["runs"] == [_RUN]
    assert saved["pools"][0]["policy"]["strategy"] == "cost"
    assert client.get("/api/pools", headers=_AUTH).get_json() == saved
    repeated = client.post("/api/pools", headers=_AUTH, json=_POOL)
    assert repeated.status_code == 400 and "already exists" in repeated.get_json()["error"]
    assert _post(client, "pools/remove", {"name": "lab"}) == empty.get_json()
    actions.pool.launch.assert_not_called()
    actions.remote.launch.assert_not_called()


def test_pool_and_remote_operations_forward_exact_selectors(client, actions):
    listing = client.get("/api/remote", headers=_AUTH)
    assert listing.cache_control.no_store and listing.get_json() == {"runs": [_RUN]}
    actions.remote.recent.assert_called_once_with()
    for endpoint, operator in (("pools", actions.pool), ("remote", actions.remote)):
        assert _post(client, endpoint + "/plan", _REVIEW) == {"approval": _LAUNCH["approve"]}
        operator.preview.assert_called_once_with("lab", "batch folder")
        operator.launch.assert_not_called()
        assert _post(client, endpoint + "/launch", _LAUNCH) == _RUN
        assert _post(client, endpoint + "/recover", _RUN) == _RUN
        operator.recover.assert_called_once_with(_ID)
    assert _post(client, "pools/stop", _RUN) == _RUN
    actions.pool.stop.assert_called_once_with(_ID)
    actions.pool.launch.assert_called_once_with("lab", "batch folder", None, _LAUNCH["approve"])
    actions.remote.launch.assert_called_once_with("lab", "batch folder", _LAUNCH["approve"])


@pytest.mark.parametrize(
    ("endpoint", "body"),
    [
        ("pools", {**_POOL, "token": "PRIVATE"}),
        ("pools/remove", {"name": 1}),
        ("pools/plan", {**_REVIEW, "workers": 3}),
        ("pools/launch", _REVIEW),
        ("pools/launch", {**_LAUNCH, "approve": "PRIVATE"}),
        ("pools/recover", {**_RUN, "directory": "PRIVATE"}),
        ("pools/stop", {"run_id": True}),
        ("remote/plan", {**_REVIEW, "directory": "bad\0path"}),
        ("remote/plan", {**_REVIEW, "name": "--option"}),
        ("remote/launch", {**_LAUNCH, "host": "PRIVATE"}),
        ("remote/launch", {**_LAUNCH, "approve": "F" * 64}),
        ("remote/recover", {"run_id": "../other"}),
    ],
)
def test_bad_requests_are_rejected_without_echo_or_side_effects(client, actions, endpoint, body):
    error = client.post("/api/" + endpoint, json=body, headers=_AUTH)
    assert error.status_code == 400 and error.get_json()["exit_code"] == ConfigError.exit_code
    assert "PRIVATE" not in error.text and actions.mock_calls == []


def test_duplicate_json_fields_and_domain_errors_remain_sanitized(client, actions):
    duplicate = client.post(
        "/api/remote/launch", headers=_AUTH, data=b'{"approve":"PRIVATE","approve":"duplicate"}'
    )
    assert duplicate.status_code == 400 and "PRIVATE" not in duplicate.text
    actions.remote.launch.assert_not_called()
    actions.pool.launch.side_effect = ConfigError("The reviewed inputs changed.")
    error = client.post("/api/pools/launch", json=_LAUNCH, headers=_AUTH)
    assert error.status_code == 400 and error.get_json() == {
        "error": "The reviewed inputs changed.",
        "exit_code": 2,
    }
    actions.pool.launch.assert_called_once()
