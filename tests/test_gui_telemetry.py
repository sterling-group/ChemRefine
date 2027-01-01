"""The desktop reads bounded resource data only after an explicit local request."""

from __future__ import annotations

import json
import runpy
from types import SimpleNamespace

import pytest

from chemrefine.errors import ConfigError
from chemrefine.gui import telemetry as t
from chemrefine.gui.app import create_app

_SITE = "http://127.0.0.1:41521"
_PATH = "/api/monitor/resources"
_HEADERS = {"X-ChemRefine-Token": "local", "Origin": _SITE}
_HOST = {
    "system": "Linux",
    "cpu": 0.0,
    "cores": 8,
    "used": 1234,
    "total": 16384,
    "gpus": [{"name": "device", "util": 0, "used": 800, "total": 12288}],
}


def fake(monkeypatch, payload, *, kind="local", fail=0):
    """Do not connect to a host or require a specific hardware driver."""
    calls = []
    target = SimpleNamespace(kind=kind, route="run" if kind in ("local", "slurm") else "remote")
    monkeypatch.setattr(t.compute, "get_resource", lambda name: target)
    monkeypatch.setattr(
        t.provider_probe, "probe_command", lambda target: (["fixed", "-I", "-B", "-"], None)
    )
    monkeypatch.setattr(t.remote, "ssh_environment", lambda: {"LC_ALL": "C"})

    def run(cmd, **kw):
        calls.append([cmd, kw["input"].splitlines()[0], kw["env"]])
        kw["stdout"].write(json.dumps(payload).encode())
        return SimpleNamespace(returncode=fail)

    monkeypatch.setattr(t.subprocess, "run", run)
    return calls


def test_measurements_are_authenticated_local_and_never_dispatch(monkeypatch):
    c = create_app(token="local", desktop=True).test_client()
    calls = fake(monkeypatch, _HOST)
    for edit in [
        {"headers": {}},
        {"headers": dict(_HEADERS, Origin="https://remote.example")},
        {"headers": _HEADERS, "query_string": "test=1"},
        {"headers": _HEADERS, "environ_overrides": {"REMOTE_ADDR": "192.0.2.1"}},
    ]:
        assert c.post(_PATH, base_url=_SITE, json={"name": "here"}, **edit).status_code in (
            400,
            401,
        )
    for body in (
        {"name": "here", "cmd": "bad"},
        {"name": ";anything"},
        {"name": "here", "connect": 1},
    ):
        assert c.post(_PATH, base_url=_SITE, json=body, headers=_HEADERS).status_code == 400
    b = create_app(token="local").test_client()
    assert b.post(_PATH, base_url=_SITE, headers=_HEADERS, json={"name": "here"}).status_code == 400
    assert not calls
    r = c.post(_PATH, base_url=_SITE, json={"name": "here"}, headers=_HEADERS)
    assert r.status_code == 200 and r.cache_control.no_store
    reading = r.get_json()
    assert reading is not None
    assert reading["cpu"] == 0 and reading["gpus"][0]["used"] == 800
    assert calls == [[["fixed", "-I", "-B", "-"], b"SCHEDULER=False", None]]


def test_ssh_requires_an_explicit_connection(monkeypatch):
    calls = fake(monkeypatch, _HOST, kind="ssh")
    with pytest.raises(ConfigError, match="Connect"):
        t.sample("remote")
    assert not calls
    assert t.sample("remote", connect=True)["kind"] == "ssh"
    assert calls[0][2] == {"LC_ALL": "C"}
    for blocked in ("elastic", "cloud"):
        calls = fake(monkeypatch, _HOST, kind=blocked)
        with pytest.raises(ConfigError):
            t.sample("remote", connect=True)
        assert not calls


@pytest.mark.parametrize(
    "edits",
    [
        {"used": 17000},
        {"used": 1, "total": None},
        {"cpu": -1.0},
        {"cpu": True},
        {"secret": "PRIVATE"},
        {"gpus": [{"name": "unit", "util": 105, "used": 0, "total": 23000}]},
    ],
)
def test_reject_malformed_readings(monkeypatch, edits):
    fake(monkeypatch, {**_HOST, **edits})
    with pytest.raises(ConfigError, match="No current sample"):
        t.sample("here")


def test_queue_uses_only_the_callers_account(monkeypatch):
    code = runpy.run_path(str(t._SAMPLE))
    calls = []

    def query(*args):
        calls.append(args)
        return "1234|gpu-preempt|PENDING|8|64G|gres/gpu:1|0:00|2:00:00|1|Resources\n" * 102

    monkeypatch.setitem(code["queue"].__globals__, "output", query)
    queue = code["sample"](True)
    assert len(calls) == 1 and calls[0][0:2] == ("squeue", "--me")
    assert queue["truncated"] and len(queue["jobs"]) == 100
    assert queue["jobs"][0]["reason"] == "Resources"
    logs = fake(monkeypatch, queue, kind="cluster")
    read = t.sample("cluster", connect=True)
    assert read["jobs"] == queue["jobs"] and "gpus" not in read
    assert logs[0][1] == b"SCHEDULER=True"
    for bad in (None, "malformed"):
        monkeypatch.setitem(code["queue"].__globals__, "output", lambda *_, result=bad: result)
        with pytest.raises(RuntimeError):
            code["sample"](True)


def test_nonzero_exit_never_becomes_an_idle_reading(monkeypatch):
    fake(monkeypatch, {}, fail=1)
    with pytest.raises(ConfigError, match="No current sample"):
        t.sample("here")


def test_darwin_unified_memory_does_not_invent_a_vram_total(monkeypatch):
    code = runpy.run_path(str(t._SAMPLE))
    monkeypatch.setattr(code["platform"], "system", lambda: "Darwin")
    utilities = {
        "top": "CPU usage: 4% user, 2.5% sys, 93.5% idle",
        "vm_stat": "page size of 16384 bytes\nPages free: 32768.\nPages inactive: 32768.",
        "sysctl": str(8 * 2**30),
    }
    monkeypatch.setitem(code["sample"].__globals__, "output", lambda name, *_: utilities.get(name))
    r = code["sample"](False)
    assert r["cpu"] == 6.5 and r["used"] == 7168 and r["total"] == 8192
    assert r["gpus"] == []
    utilities["nvidia-smi"] = "Example, N/A, 512, 24576\n"
    assert code["devices"]() == [{"name": "Example", "used": 512, "total": 24576, "util": None}]
    utilities.clear()
    assert code["sample"](False)["used"] is None
    assert code["sample"](False)["cpu"] is None
