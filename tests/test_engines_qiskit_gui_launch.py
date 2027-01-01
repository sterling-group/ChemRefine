"""Exercise the GUI's hardware boundary with real YAML and no provider or driver."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import yaml
from flask.testing import FlaskClient

from chemrefine import agent_tools
from chemrefine.engines.qiskit import hardware, ibm
from chemrefine.gui.app import create_app

_HEADERS = {"X-ChemRefine-Token": "gui-test-token"}
_API = "/api/qiskit/"
_PROFILE = "chemrefine:lab"
_DEVICE = "ibm_test"
_BINDING = hashlib.sha256(b"reviewed-instance").hexdigest()
_REMOTE = {"backend_name": _DEVICE, "account_name": _PROFILE}


@pytest.fixture(autouse=True)
def services(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Block real providers, OS keyrings and subprocess launches in every test."""
    calls = Mock(spec_set=["devices", "driver", "discover", "connect", "disconnect"])
    calls.devices.return_value = {
        "mode": "hardware",
        "backends": [
            {
                "name": _DEVICE,
                "operational": True,
                "status": "active",
                "num_qubits": 127,
                "pending_jobs": 0,
            }
        ],
        "unavailable_status_count": 0,
        "usage": {
            "scope": "active_instance",
            "instance_fingerprint": _BINDING,
            "plan": "open",
            "allocation_ru": 12.5,
            "limit_ru": 12.5,
            "consumed_ru": 1.25,
            "remaining_ru": 11.25,
            "limit_reached": False,
        },
    }
    calls.driver.return_value = {"pid": 123, "log": "driver.log", "output_dir": "out"}
    monkeypatch.setattr(hardware, "list_devices", calls.devices)
    monkeypatch.setattr(agent_tools, "launch_driver", calls.driver)
    for name in ("discover", "connect", "disconnect"):
        monkeypatch.setattr(ibm, name, getattr(calls, name))
    return calls


@pytest.fixture
def client() -> FlaskClient:
    return create_app(token=_HEADERS["X-ChemRefine-Token"]).test_client()


def _save(tmp_path: Path, *placements: dict[str, Any] | None, dispatch: str = "local") -> Path:
    """Each placement describes a consumed Runtime estimator. None is a local exact step."""
    steps = []
    for index, placement in enumerate(placements, 1):
        options: dict[str, Any] = {"algorithm": "exact"}
        if placement is not None:
            options = {
                "algorithm": "vqe",
                "estimator": {"name": "ibm_runtime", "options": placement},
            }
        steps.append(
            {"step": index, "name": f"stage{index}", "engine": "qiskit", "options": options}
        )
    path = tmp_path / "workflow.yaml"
    (tmp_path / "seed.xyz").write_text("2\nH2\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")
    path.write_text(
        yaml.safe_dump(
            {"steps": steps, "input": "seed.xyz", "output_dir": "out", "dispatch": dispatch}
        ),
        encoding="utf-8",
    )
    return path


def _review(path: Path, **changes: Any) -> dict[str, Any]:
    return {
        "config_path": str(path),
        "source": path.read_text(encoding="utf-8"),
        "action": "run",
        "target": None,
        **changes,
    }


def _post(client: FlaskClient, route: str, payload: Any, status: int = 200) -> Any:
    response = client.post(_API + route, json=payload, headers=_HEADERS)
    assert response.status_code == status, response.get_json()
    assert response.cache_control.no_store
    data = response.get_json()
    if status == 400:
        assert data["error"]
    return data


def _approval(client: FlaskClient, path: Path, **changes: Any) -> dict[str, str]:
    reviewed = _post(client, "review", _review(path, online=True, **changes))
    assert reviewed["ticket"] and reviewed["backend"] == _DEVICE
    assert reviewed["account_name"] == _PROFILE
    assert reviewed["usage"]["remaining_ru"] == 11.25
    assert reviewed["instance_ref"] == _BINDING[:12]
    assert _BINDING not in json.dumps(reviewed)
    return {"ticket": reviewed["ticket"], "backend": reviewed["backend"]}


@pytest.mark.parametrize("route", ["account", "results", "review", "launch"])
def test_token_and_method_required(client: FlaskClient, services: Mock, route: str) -> None:
    assert client.post(_API + route, json={}).status_code == 401
    assert client.get(_API + route, headers=_HEADERS).status_code == 405
    assert not services.mock_calls


@pytest.mark.parametrize(
    ("route", "payload"),
    [
        ("account", []),
        ("account", {"action": 1}),
        ("account", {"action": "unknown"}),
        ("account", {"action": "discover", "api_key": "private", "save": True}),
        ("review", {}),
        ("launch", {"ticket": 1, "backend": _DEVICE}),
        ("launch", {"ticket": "unknown", "backend": _DEVICE}),
    ],
)
def test_bad_requests_are_private(
    client: FlaskClient, services: Mock, route: str, payload: Any
) -> None:
    result = _post(client, route, payload, 400)
    assert "private" not in str(result)
    assert not services.mock_calls


def test_account_and_results(client: FlaskClient, services: Mock, tmp_path: Path) -> None:
    services.discover.return_value = []
    body = {"action": "discover", "api_key": "private"}
    _post(client, "account", body, 400)
    origin = "http://127.0.0.1:27189"
    local = create_app(token=_HEADERS["X-ChemRefine-Token"], desktop=True).test_client()
    for source in (None, "http://example.invalid", origin):
        headers = {**_HEADERS, **({"Origin": source} if source else {})}
        response = local.post(_API + "account", json=body, base_url=origin, headers=headers)
        if source != origin:
            assert response.status_code == 400
            services.discover.assert_not_called()
        else:
            assert response.get_json() == {"instances": []}
    services.discover.assert_called_once_with("private")
    path = _save(tmp_path, None)
    result = _post(
        client, "results", {"config_path": str(path), "step": "stage1", "limit": 2, "offset": 1}
    )
    assert result["method"] == "exact" and result["rows"] == []
    assert (result["limit"], result["offset"]) == (2, 1)
    services.driver.assert_not_called()
    services.devices.assert_not_called()


def test_offline_review_and_direct_run_cannot_grant_access(
    client: FlaskClient, services: Mock, tmp_path: Path
) -> None:
    path = _save(tmp_path, None, _REMOTE)
    review = _post(client, "review", _review(path))
    assert review["ticket"] is None and review["usage"] is None
    assert review["backend"] == _DEVICE
    assert [row["hardware"] for row in review["work"]["rows"]] == [False, True]
    direct = client.post(
        "/api/run",
        headers=_HEADERS,
        json={"config_path": str(path), "action": "run", "backend": _DEVICE},
    )
    assert direct.status_code == 400 and _DEVICE in direct.get_json()["error"]
    assert not services.mock_calls


def test_local_fake_and_retrieval_have_no_new_hardware(
    client: FlaskClient, services: Mock, tmp_path: Path
) -> None:
    path = _save(
        tmp_path,
        None,
        {"fake_backend": "FakeManilaV2"},
        {**_REMOTE, "retrieve_job_ids": ["already-submitted"]},
    )
    review = _post(client, "review", _review(path))
    assert review["backend"] is review["ticket"] is review["usage"] is None
    rows = review["work"]["rows"]
    assert [row["providers"][0]["placement"] for row in rows[1:]] == ["fake", "retrieve"]
    assert "already-submitted" not in str(review)
    assert not services.mock_calls


@pytest.mark.parametrize(
    "change",
    [
        {"plan": "non-open"},
        {"plan": None},
        {"remaining_ru": None},
        {"limit_reached": True},
        {"consumed_ru": 12.5, "remaining_ru": 0},
    ],
)
def test_unverified_or_exhausted_open_plan_refuses_ticket(
    client: FlaskClient, services: Mock, tmp_path: Path, change: dict[str, Any]
) -> None:
    services.devices.return_value["usage"].update(change)
    _post(client, "review", _review(_save(tmp_path, _REMOTE), online=True), 400)
    services.devices.assert_called_once_with(
        account_name=_PROFILE, instance=None, include_binding=True
    )
    services.driver.assert_not_called()


def test_inactive_device_refuses_ticket_even_with_positive_balance(
    client: FlaskClient, services: Mock, tmp_path: Path
) -> None:
    services.devices.return_value["backends"][0]["status"] = "maintenance"
    _post(client, "review", _review(_save(tmp_path, _REMOTE), online=True), 400)
    services.devices.assert_called_once_with(
        account_name=_PROFILE, instance=None, include_binding=True
    )
    services.driver.assert_not_called()


def test_hardware_ticket_is_one_use_and_bound_to_this_app(
    client: FlaskClient, services: Mock, tmp_path: Path
) -> None:
    path = _save(tmp_path, _REMOTE)
    approval = _approval(client, path)
    services.devices.assert_called_once_with(
        account_name=_PROFILE, instance=None, include_binding=True
    )
    direct = client.post("/api/run", headers=_HEADERS, json={"config_path": str(path), **approval})
    assert direct.status_code == 400 and _DEVICE in direct.get_json()["error"]
    other = create_app(token=_HEADERS["X-ChemRefine-Token"]).test_client()
    _post(other, "launch", approval, 400)
    services.driver.assert_not_called()
    assert _post(client, "launch", approval) == services.driver.return_value
    _post(client, "launch", approval, 400)
    services.driver.assert_called_once()
    config, action, argv = services.driver.call_args.args
    assert action == "run" and config.output_dir == tmp_path / "out"
    assert argv[1:4] == ["-P", "-m", "chemrefine.engines.qiskit.gui_run"]
    assert argv[-1] == _DEVICE and json.loads(argv[-2]) == {
        "path": str(path),
        "digest": hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest(),
        "action": action,
        "target": None,
        "instance_fingerprint": _BINDING,
    }
    assert _PROFILE not in str(argv) and approval["ticket"] not in str(argv)


@pytest.mark.parametrize("change", ["source", "saved", "backend", "expired"])
def test_hardware_review_cannot_authorize_a_different_or_stale_request(
    client: FlaskClient,
    services: Mock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    path = _save(tmp_path, _REMOTE)
    if change == "source":
        _post(client, "review", _review(path, source="steps: []", online=True), 400)
        services.devices.assert_not_called()
    else:
        original = _approval(client, path)
        approval = original.copy()
        if change == "saved":
            _save(tmp_path, _REMOTE, _REMOTE)
        elif change == "backend":
            approval["backend"] = "ibm_other"
        else:
            now = time.monotonic()
            monkeypatch.setattr(time, "monotonic", lambda: now + 121)
        _post(client, "launch", approval, 400)
        _post(client, "launch", original, 400)
    services.driver.assert_not_called()


def test_account_rejects_large_and_cross_site_requests(client: FlaskClient, services: Mock) -> None:
    for headers in ({"Sec-Fetch-Site": "cross-site"}, {"Origin": "https://elsewhere.invalid"}):
        response = client.post(
            _API + "account",
            headers={**_HEADERS, **headers},
            json={"action": "discover", "api_key": "private"},
        )
        assert response.status_code == 400 and "private" not in response.text
    _post(client, "account", {"action": "discover", "api_key": "x" * 16384}, 400)
    assert not services.mock_calls


def test_booleans_cannot_select_steps_or_pages(
    client: FlaskClient, services: Mock, tmp_path: Path
) -> None:
    path = _save(tmp_path, _REMOTE)
    for field in ("step", "offset", "limit"):
        request = {"config_path": str(path), "step": 1, field: True}
        _post(client, "results", request, 400)
    _post(client, "review", _review(path, action="rerun", target=True, online=True), 400)
    assert not services.mock_calls


@pytest.mark.parametrize(
    ("placements", "message"),
    [
        ([{**_REMOTE, "free_only": False}], "free_only"),
        ([{**_REMOTE, "mode": "session"}], "free_only"),
        ([{**_REMOTE, "resubmission_policy": "allow_unresolved"}], "refuse_unresolved"),
        ([_REMOTE, {**_REMOTE, "backend_name": "ibm_other"}], "one IBM backend"),
        ([_REMOTE, {**_REMOTE, "account_name": "other"}], "one IBM backend"),
        ([_REMOTE, {**_REMOTE, "instance": "other"}], "one IBM backend"),
        ([{"backend_name": _DEVICE}], "saved account"),
        ([{**_REMOTE, "account_name": "REPLACE_ACCOUNT"}], "saved account"),
        ([{**_REMOTE, "backend_name": "REPLACE_BACKEND"}], "saved account"),
    ],
)
def test_risky_or_ambiguous_work_never_opens_an_account(
    client: FlaskClient,
    services: Mock,
    tmp_path: Path,
    placements: list[dict[str, Any]],
    message: str,
) -> None:
    path = _save(tmp_path, *placements)
    assert message in _post(client, "review", _review(path, online=True), 400)["error"]
    assert not services.mock_calls


def test_scheduler_cannot_receive_gui_grants(
    client: FlaskClient, services: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("chemrefine.slurm.dispatch.sbatch_available", lambda **kwargs: True)
    path = _save(tmp_path, _REMOTE, dispatch="slurm")
    assert "local dispatch" in _post(client, "review", _review(path, online=True), 400)["error"]
    assert not services.mock_calls


def test_review_requires_a_valid_saved_workflow_and_matching_action(
    client: FlaskClient, services: Mock, tmp_path: Path
) -> None:
    path = _save(tmp_path, _REMOTE)
    _post(client, "review", _review(path, target=1, online=True), 400)
    path.write_text("steps: [invalid", encoding="utf-8")
    _post(client, "review", _review(path, online=True), 400)
    assert not services.mock_calls


def test_cache_and_rerun_error_scopes_match_standard_driver(
    client: FlaskClient, services: Mock, tmp_path: Path
) -> None:
    path = _save(tmp_path, _REMOTE, None)
    for action, target in [("rebuild-cache", 1), ("rerun-errors", "stage2")]:
        review = _post(client, "review", _review(path, action=action, target=target, online=True))
        assert review["backend"] is review["usage"] is review["ticket"] is None
    assert not services.mock_calls
    _approval(client, path, action="rerun", target="stage2")
    services.devices.assert_called_once()
    services.driver.assert_not_called()


def test_only_latest_positive_review_can_be_used(
    client: FlaskClient, services: Mock, tmp_path: Path
) -> None:
    path = _save(tmp_path, _REMOTE)
    previous = _approval(client, path)
    latest = _approval(client, path, action="resume")
    assert previous != latest
    _post(client, "launch", previous, 400)
    _post(client, "launch", {**latest, "target": 1}, 400)
    services.driver.assert_not_called()


def test_rerun_errors_checks_only_submittable_placements(client, services, tmp_path):
    """A cached prefix cannot select the account or backend for a later retry."""
    path = _save(tmp_path, {"backend_name": "ibm_other", "account_name": "different"}, _REMOTE)
    _approval(client, path, action="rerun-errors", target="stage2")
    services.devices.assert_called_once_with(
        account_name=_PROFILE, instance=None, include_binding=True
    )


def test_incomplete_estimates_cannot_authorize_hardware(client, services, tmp_path, monkeypatch):
    """An empty survivor set in cache may omit a target that Run can reach."""
    from chemrefine.engines.qiskit import gui_run

    path = _save(tmp_path, None, _REMOTE)
    monkeypatch.setattr(gui_run, "estimate_work", lambda config: {"rows": [{"step": 1}]})
    _post(client, "review", _review(path, online=True), 400)
    assert not services.mock_calls


@pytest.mark.parametrize("fingerprint", [None, "", "invalid", "z" * 64])
def test_review_requires_resolved_identity(client, services, tmp_path, fingerprint):
    """No approval from an old worker or a malformed discovery record."""
    usage = services.devices.return_value["usage"]
    if fingerprint is None:
        del usage["instance_fingerprint"]
    else:
        usage["instance_fingerprint"] = fingerprint
    path = _save(tmp_path, _REMOTE)
    refused = _post(client, "review", _review(path, online=True), 400)
    assert "verify the IBM instance" in refused["error"]
    services.driver.assert_not_called()


@pytest.mark.parametrize("account", [_PROFILE, "sdk-profile"])
def test_relinked_profile_cannot_spend_another_open_balance(
    client, services, tmp_path, monkeypatch, account, caplog
):
    """The detached worker must reject a new instance despite identical plan, RU and backend."""
    from chemrefine import recovery
    from chemrefine.engines.qiskit import gui_run
    from chemrefine.errors import ConfigError

    execute = Mock(side_effect=AssertionError("must fail before recovery can touch caches"))
    monkeypatch.setattr(recovery, "execute", execute)
    path = _save(tmp_path, {**_REMOTE, "account_name": account})
    data = _post(client, "review", _review(path, online=True))
    assert data["instance_ref"] == _BINDING[:12]
    approved = {"ticket": data["ticket"], "backend": data["backend"]}
    other = hashlib.sha256(b"other-open-instance").hexdigest()
    _post(client, "launch", {**approved, "instance_fingerprint": other}, 400)
    _post(client, "launch", approved)
    _, _, argv = services.driver.call_args.args
    services.devices.return_value["usage"]["instance_fingerprint"] = other
    assert gui_run.drive(*argv[-2:]) == ConfigError.exit_code
    assert "IBM instance changed" in caplog.text
    assert not any(value in caplog.text for value in (other, _BINDING, account))
    assert services.devices.call_count == 2
    execute.assert_not_called()


@pytest.mark.parametrize("attempt", ["approved", "wrong-ticket", "seed", "late-seed"])
def test_native_review_and_hardware_grant_are_both_required(
    tmp_path, services, monkeypatch, attempt
):
    """Keep the existing Builder trust checks through the provider's online verification."""
    from chemrefine import recovery
    from chemrefine.engines.qiskit import gui_run
    from chemrefine.gui import jobs

    record = Mock()
    execute = Mock(return_value=0)
    monkeypatch.setattr(jobs, "track", record)
    monkeypatch.setattr(recovery, "execute", execute)
    client = create_app(token=_HEADERS["X-ChemRefine-Token"], desktop=True).test_client()
    path = _save(tmp_path, _REMOTE)
    data = _post(client, "review", _review(path, online=True))
    assert data["trust"]["dispatch"] == "local"
    ack = {"ticket": data["ticket"], "backend": _DEVICE, "approval": data["trust"]["ticket"]}
    if attempt == "wrong-ticket":
        ack["approval"] = "wrong"
    if attempt == "seed":
        (tmp_path / "seed.xyz").write_text("1\nH\nH 0 0 0\n")
    if attempt in ("wrong-ticket", "seed"):
        _post(client, "launch", ack, 400)
        record.assert_not_called()
        services.driver.assert_not_called()
        return
    _post(client, "launch", ack)
    record.assert_called_once_with(str(path), "workflow")
    _, _, argv = services.driver.call_args.args
    assert ack["approval"] not in str(argv)
    if attempt == "late-seed":
        (tmp_path / "seed.xyz").write_text("1\nH\nH 0 0 0\n")
        assert gui_run.drive(*argv[-2:]) != 0
        execute.assert_not_called()
    else:
        assert gui_run.drive(*argv[-2:]) == 0
        execute.assert_called_once()


def test_new_offline_review_retires_old_hardware_authority(client, tmp_path, services):
    path = _save(tmp_path, _REMOTE)
    previous = _approval(client, path)
    _post(client, "review", _review(path))
    _post(client, "launch", previous, 400)
    services.driver.assert_not_called()
