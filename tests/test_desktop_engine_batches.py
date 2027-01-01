"""Authenticated Tools API for checked local, SSH and Slurm installs. No real installers."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from chemrefine import compute, desktop_updates, engine_programs, environments, worker_setup
from chemrefine import worker_registry as registry
from chemrefine.errors import ConfigError
from chemrefine.gui import engine_setup, maintenance
from chemrefine.gui.app import create_app

LOCAL = {"name": "here", "host": "", "kind": "local", "source": "auto"}
QUAC = {"name": "lab", "host": "ssh.quacserver.com", "kind": "ssh", "source": "auto"}
G2 = {"name": "ganymede", "host": "g2", "kind": "cluster", "source": "auto"}
ORIGIN = "http://127.0.0.1:34567"
HEADERS = {"Origin": ORIGIN, "X-ChemRefine-Token": "private"}
STATUS = {"action": "status"}


def check(*targets, layout="combined", extras=("qiskit", "pyscf")):
    return {
        "action": "check-engines",
        "confirm": True,
        "selection": {
            "targets": list(targets),
            "extras": list(extras),
            "timeout_minutes": 60,
            "layout": layout,
        },
    }


def install(request, token):
    return dict(request, action="install-engines", review=token)


@pytest.fixture
def desktop(tmp_path, monkeypatch):
    """Use real saved targets and session serialization with local package and SSH doubles."""
    for area in ("CONFIG", "STATE", "DATA"):
        monkeypatch.setenv(f"XDG_{area}_HOME", str(tmp_path / area))
    for target in (QUAC, G2):
        compute.add(
            {"name": target["name"], "host": target["host"], "kind": target["kind"], "max_cores": 8}
        )
    identity = desktop_updates.Desktop(
        edition="main", target="macos-arm64", build="2.0.0", revision="a" * 40
    )
    monkeypatch.setattr(desktop_updates, "identity", lambda: identity)
    monkeypatch.setattr(desktop_updates, "_response", Mock(side_effect=AssertionError("network")))
    monkeypatch.setattr(maintenance.qualification, "suites", lambda: [])
    monkeypatch.setattr(environments, "inventory", lambda: {"local": True})
    monkeypatch.setattr(
        environments, "probes", lambda: {"qiskit": ("qiskit_nature",), "pyscf": ("pyscf",)}
    )
    monkeypatch.setattr(worker_setup, "_transfer", Mock(side_effect=AssertionError("SSH")))
    monkeypatch.setattr(worker_setup, "_platform", Mock(side_effect=AssertionError("SSH")))
    monkeypatch.setattr(environments, "manage", Mock(side_effect=AssertionError("install")))
    monkeypatch.setattr(
        engine_programs, "inspect_programs", Mock(side_effect=AssertionError("lookup"))
    )
    calls = []

    def record(name, group, mode, preflight, progress):
        calls.append((name, group, mode, preflight))
        progress("Resolving" if preflight else "Verifying")
        return "" if preflight else "/private/" + name + "/" + ",".join(group)

    def via_ssh(name, host, extras, mode, timeout_minutes, progress, *, check):
        assert host == compute.get_target(name).host and timeout_minutes == 60
        return record(name, extras, mode, check, progress)

    monkeypatch.setattr(worker_setup, "manage_set", via_ssh)
    monkeypatch.setattr(environments, "check_set", lambda g, p: record("here", g, "local", True, p))
    monkeypatch.setattr(
        environments, "install_set", lambda g, p: record("here", g, "local", False, p)
    )
    app = create_app(token="private", desktop=True)
    client = app.test_client()
    session = app.extensions["desktop_tools"]
    done = threading.Event()
    original = session._execute

    def dispatch(body):
        try:
            original(body)
        finally:
            done.set()

    monkeypatch.setattr(session, "_execute", dispatch)

    def post(data, *, route="tools", code=200):
        response = client.post("/api/compute/" + route, json=data, headers=HEADERS, base_url=ORIGIN)
        assert response.status_code == code, response.get_data(as_text=True)
        return response.get_json()

    def run(data):
        done.clear()
        first = post(data)
        assert first["busy"] and not first["engine_review"]
        assert done.wait(8)
        result = post(STATUS)
        assert not result["busy"] and result["operation"] == first["operation"]
        return result

    yield SimpleNamespace(
        calls=calls,
        client=client,
        session=session,
        post=post,
        run=run,
        worker=app.extensions["worker_setup"],
        done=done,
    )
    worker_setup._transfer.assert_not_called()
    worker_setup._platform.assert_not_called()


@pytest.mark.parametrize("layout", ["combined", "separate"])
def test_review_then_install_many_targets_in_order(desktop, layout):
    request = check(LOCAL, QUAC, G2, layout=layout)
    checked = desktop.run(request)
    batch = checked["engine_batch"]
    assert batch["checking"] and batch["selection"] == request["selection"]
    assert all(row["state"] == "compatible" and not row["path"] for row in batch["rows"])
    group = [("pyscf", "qiskit")] if layout == "combined" else [("qiskit",), ("pyscf",)]
    expected = [
        (
            t["name"],
            g,
            "local" if t == LOCAL else ("offline" if t == G2 and g == ("pyscf",) else "online"),
            True,
        )
        for t in (LOCAL, QUAC, G2)
        for g in group
    ]
    assert desktop.calls == expected
    token = checked["engine_review"]
    assert len(token) == 32
    assert desktop.post(STATUS)["engine_review"] == token
    request = install(request, token)
    result = desktop.run(request)
    assert not result.get("error") and not result["engine_review"]
    assert not result["engine_batch"]["checking"]
    assert desktop.calls == expected + [(a, b, c, False) for a, b, c, _ in expected]
    for row, (name, extras, source, _) in zip(
        result["engine_batch"]["rows"], expected, strict=True
    ):
        assert row["state"] == "installed" and row["target"] == name
        assert row["mode"] == source and row["extras"] == list(extras)
        assert row["path"] == "/private/" + name + "/" + ",".join(extras)
    desktop.post(request, code=400)
    assert len(desktop.calls) == 2 * len(expected)


def test_unresolved_selection_has_no_install_token_or_online_fallback(desktop, monkeypatch):
    request = check(LOCAL, QUAC, dict(G2, source="offline"))
    monkeypatch.setattr(
        environments,
        "check_set",
        Mock(side_effect=ConfigError("Dependency conflict. Use separate environments.")),
    )
    remote = Mock(side_effect=RuntimeError("credential=never expose this"))
    monkeypatch.setattr(worker_setup, "manage_set", remote)
    report = desktop.run(request)
    assert report["error"] and not report["engine_review"]
    rows = report["engine_batch"]["rows"]
    assert [r["state"] for r in rows] == ["conflict", "failed", "failed"]
    assert "separate" in rows[0]["message"] and "offline catalog" in rows[2]["message"]
    assert "credential" not in json.dumps(report)
    remote.assert_called_once()
    assert remote.call_args.kwargs["check"]
    desktop.post(install(request, "a" * 32), code=400)
    assert not desktop.calls


def test_package_source_overrides_and_no_replay_after_partial_install(desktop, monkeypatch):
    request = check(
        dict(QUAC, source="offline"),
        dict(G2, source="online"),
        LOCAL,
        layout="separate",
        extras=("pyscf",),
    )
    token = desktop.run(request)["engine_review"]
    assert [item[2] for item in desktop.calls] == ["offline", "online", "local"]
    run = Mock(
        side_effect=["/private/first", ConfigError("Dependency conflict in updated catalog")]
    )
    monkeypatch.setattr(worker_setup, "manage_set", run)
    submit = install(request, token)
    response = desktop.run(submit)
    assert response["error"] and not response["engine_review"]
    rows = response["engine_batch"]["rows"]
    assert [item["state"] for item in rows] == ["installed", "conflict", "skipped"]
    assert rows[0]["path"] == "/private/first" and not rows[-1]["path"]
    desktop.post(submit, code=400)
    assert run.call_count == 2 and all(item[-1] for item in desktop.calls)


def test_stale_changed_or_reused_review_refused(desktop, monkeypatch):
    request = check(LOCAL, QUAC)
    token = desktop.run(request)["engine_review"]
    for wrong in (
        check(LOCAL, G2),
        check(LOCAL, QUAC, layout="separate"),
        check(LOCAL, QUAC, extras=("qiskit",)),
        check(LOCAL, dict(QUAC, source="offline")),
    ):
        desktop.post(install(wrong, token), code=400)
    desktop.post(dict(request, review=token), code=400)
    desktop.post(install(request, "b" * 32), code=400)
    compute.remove("lab")
    compute.add({"name": "lab", "kind": "ssh", "host": QUAC["host"], "max_cores": 16})
    desktop.post(install(request, token), code=400)
    assert all(item[-1] for item in desktop.calls)
    clock = SimpleNamespace(monotonic=Mock(return_value=10))
    monkeypatch.setattr(maintenance, "time", clock)
    monkeypatch.setattr(engine_setup, "time", clock)
    new_token = desktop.run(request)["engine_review"]
    clock.monotonic.return_value += engine_setup.REVIEW_SECONDS
    desktop.post(install(request, new_token), code=400)
    assert not desktop.post(STATUS)["engine_review"]


def test_selection_fails_closed_before_network_or_vending_review(desktop, monkeypatch):
    request = check(LOCAL)
    compute.add({"name": "wrong", "kind": "ssh", "host": "G2", "max_cores": 5})
    compute.add({"name": "other", "kind": "local", "max_cores": 5})
    cases = [
        check(LOCAL, extras=("bad",)),
        check(LOCAL, extras=("qiskit", "qiskit")),
        check(LOCAL, extras=()),
        check(QUAC, QUAC),
        check(LOCAL, layout="incorrect"),
        check(dict(LOCAL, source="online")),
        check(dict(QUAC, host="unknown")),
        check(dict(QUAC, name="wrong", host="G2")),
        check(dict(LOCAL, name="other")),
        check(dict(QUAC, kind="cluster")),
        dict(request, confirm=False),
        dict(request, confirm=1),
        dict(request, command="untrusted"),
        dict(request, selection=dict(request["selection"], timeout_minutes=0)),
    ]
    for body in cases:
        desktop.post(body, code=400)
    assert not desktop.post(STATUS)["engine_review"]
    monkeypatch.setattr(environments, "inventory", lambda: {"local": False})
    desktop.post(request, code=400)
    assert desktop.client.post("/api/compute/tools", json=request).status_code == 401
    assert not desktop.calls


def test_profile_changes_during_batch_block_next_action(desktop, monkeypatch):
    def changed(group, progress):
        compute.remove("lab")
        compute.add({"name": "lab", "kind": "ssh", "host": QUAC["host"], "max_cores": 16})

    monkeypatch.setattr(environments, "check_set", changed)
    report = desktop.run(check(LOCAL, QUAC))
    assert not report["engine_review"]
    assert "changed" in report["engine_batch"]["rows"][1]["message"]
    assert not desktop.calls


def test_credential_free_program_lookup_binds_saved_profile(desktop, monkeypatch):
    target = {k: v for k, v in QUAC.items() if k != "source"}
    body = {
        "action": "inspect-programs",
        "confirm": True,
        "target": target,
        "overrides": {"orca": "/opt/orca"},
    }
    rows = [{"name": "orca", "available": True, "path": "/opt/orca"}]
    lookup = Mock(return_value=rows)
    monkeypatch.setattr(engine_programs, "inspect_programs", lookup)
    result = desktop.run(body)
    lookup.assert_called_once_with("lab", QUAC["host"], body["overrides"])
    assert result["program_report"] == {
        "target": target,
        "overrides": body["overrides"],
        "rows": rows,
    }
    desktop.post(dict(body, target=dict(target, host="wrong")), code=400)

    def changed(*args):
        compute.remove("lab")
        compute.add({"name": "lab", "kind": "ssh", "host": QUAC["host"], "max_cores": 1})
        return rows

    lookup.side_effect = changed
    fail = desktop.run(body)
    assert "changed" in fail["error"] and fail["program_report"] is None
    assert not desktop.calls


def test_long_setup_status_and_mutual_exclusion(desktop, monkeypatch):
    request = check(LOCAL)
    select = {"name": "lab", "host": QUAC["host"], "key": "2.0.0.dev4"}
    old = {"name": "lab", "extra": "core", "confirm": True}
    start = dict(old, host=QUAC["host"], mode="online", timeout_minutes=60)
    running = Mock(return_value=True)
    monkeypatch.setattr(desktop.worker, "running", running)
    for route, data in [("tools", request), ("install-worker", old), ("worker-select", select)]:
        desktop.post(data, route=route, code=400)
    running.return_value = False
    entered = threading.Event()
    release = threading.Event()

    def pause(group, progress):
        progress("Review in progress")
        entered.set()
        assert release.wait(8)

    monkeypatch.setattr(environments, "check_set", pause)
    try:
        first = desktop.post(request)
        assert first["busy"] and entered.wait(5)
        snapshot = desktop.post(STATUS)
        assert snapshot["operation"] == first["operation"]
        assert "Review in progress" in snapshot["message"]
        assert snapshot["engine_batch"]["rows"][0]["state"] == "checking"
        assert not snapshot["engine_review"]
        for route, data in [
            ("worker-start", start),
            ("install-worker", old),
            ("worker-select", select),
        ]:
            desktop.post(data, route=route, code=400)
    finally:
        release.set()
    assert desktop.done.wait(8)
    token = desktop.post(STATUS)["engine_review"]
    assert token
    # Choosing an environment in Compute invalidates an earlier Tools review.
    selected = registry.Runtime(wheel="d" * 64, extra="pyscf,qiskit")
    registry.remember(compute.get_target("lab"), selected)
    desktop.post(dict(select, key=selected.key), route="worker-select")
    desktop.post(install(request, token), code=400)
    payload = desktop.client.get("/api/compute", headers=HEADERS, base_url=ORIGIN).get_json()
    lab = next(t for t in payload["targets"] if t["name"] == "lab")
    assert lab["worker_key"] == selected.key
    assert any("pyscf + qiskit" in option["label"] for option in lab["environments"])


@pytest.mark.parametrize("route", ["worker-start", "install-worker"])
def test_compute_changes_require_new_tools_review(desktop, monkeypatch, route):
    request = check(QUAC)
    token = desktop.run(request)["engine_review"]
    setup = {"name": "lab", "extra": "pyscf", "confirm": True}
    replacement = Mock(return_value={"message": "accepted"})
    if route == "worker-start":
        setup.update(host=QUAC["host"], mode="online", timeout_minutes=60)
        monkeypatch.setattr(desktop.worker, "start", replacement)
    else:
        monkeypatch.setattr(worker_setup, "install", replacement)
    desktop.post(dict(setup, confirm=False), route=route, code=400)
    replacement.assert_not_called()
    assert desktop.post(STATUS)["engine_review"] == token
    assert desktop.post(setup, route=route) == {"message": "accepted"}
    replacement.assert_called_once()
    assert not desktop.post(STATUS)["engine_review"]
    desktop.post(install(request, token), code=400)
