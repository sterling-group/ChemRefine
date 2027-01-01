"""Private electronic job lifecycle, including a real process with synthetic NDJSON."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from chemrefine.errors import ConfigError
from chemrefine.gui import electronic_jobs as jobs
from chemrefine.gui import orbital_run

_SPEC = {"mode": "states", "method": "HF", "positions": [[1.0, 2.0, 3.0]]}
_EVENT = {"phase": "SCF", "index": 0, "step": 3, "energy": -10.5}
_ROW = {"rows": [{"energy": -10.5}]}


def _wait(session, identifier, *, progress=False):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        view = session.status(identifier)
        if view["phase"] != "running" or (progress and view["progress"]):
            return view
        time.sleep(0.01)
    pytest.fail("Electronic worker did not publish progress or finish in time.")


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr(jobs.runtime, "require_execution", lambda: None)
    obj = jobs.Session()
    yield obj
    obj.close()
    assert not orbital_run.WORKER_LOCK.locked()


@pytest.fixture
def simulated(monkeypatch, session):
    calls = []

    def compute(command, spec, version, activity):
        calls.append((command, json.loads(spec), version))
        return {"engine_version": "1.0"} if not version else _ROW

    monkeypatch.setattr(jobs, "_command", lambda: ("fixed",))
    monkeypatch.setattr(jobs, "_worker", compute)
    return calls


def test_window_owns_jobs_and_ordinary_gui_has_no_controller(tmp_path, monkeypatch):
    from chemrefine.gui.app import create_app

    monkeypatch.setenv("CHEMREFINE_HOME", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    cli = create_app(token="browser")
    assert "electronic_jobs" not in cli.extensions
    first = create_app(token="desktop", desktop=True).extensions["electronic_jobs"]
    second = create_app(token="second", desktop=True).extensions["electronic_jobs"]
    assert isinstance(first, jobs.Session) and first is not second


def test_bound_review_reconnect_and_duplicate_submission(session, simulated):
    source: jobs.Row = {"graph": {"coordinate": 0, "xyz": [(0.0, 0.0, 1.0)]}, "layout": "private"}
    metadata = session.review(_SPEC, "A", source)
    token = metadata.pop("approval")
    source["graph"]["coordinate"] = 5
    assert len(token) == 64
    assert session.recent() == []
    for wrong in ("invalid", "π", False):
        with pytest.raises(ConfigError):
            session.start(_SPEC, "A", wrong)
    with pytest.raises(ConfigError):
        jobs.Session().start(_SPEC, "A", token)
    with pytest.raises(ConfigError):
        session.start(_SPEC, "B", token)
    with pytest.raises(ConfigError):
        session.start(dict(_SPEC, method="PBE"), "A", token)
    with orbital_run.WORKER_LOCK, pytest.raises(ConfigError, match="progress"):
        session.start(_SPEC, "A", token)
    with ThreadPoolExecutor(4) as pool:
        ids = list(pool.map(lambda _: session.start(_SPEC, "A", token)["id"], range(8)))
    assert len(set(ids)) == 1
    identifier = ids[0]
    completed = _wait(session, identifier)
    assert completed["phase"] == "complete"
    assert session.cancel(identifier) == completed
    assert session.start(_SPEC, "A", token) == completed
    assert session.binding_for(identifier) == "A"
    assert session.review_for(identifier) == metadata == {"engine_version": "1.0"}
    assert session.source_for(identifier)["graph"]["coordinate"] == 0
    assert session.source_for(identifier)["graph"]["xyz"] == [[0.0, 0.0, 1.0]]
    session.source_for(identifier)["layout"] = None
    session.result(identifier)["rows"].clear()
    assert session.source_for(identifier)["layout"] == "private"
    assert session.result(identifier) == _ROW and session.recent() == [completed]
    assert completed["mode"] == "states" and completed["method"] == "HF"
    assert "private" not in json.dumps(completed) and token not in json.dumps(completed)
    assert simulated == [(("fixed",), _SPEC, None), (("fixed",), _SPEC, "1.0")]
    with pytest.raises(ConfigError):
        jobs.Session().result(identifier)
    session.close()
    with pytest.raises(ConfigError):
        session.status(identifier)
    with pytest.raises(ConfigError):
        session.review(_SPEC, "A")


def test_only_latest_review_and_eight_recent_runs(session, simulated, monkeypatch):
    clock = 10
    monkeypatch.setattr(jobs, "time", SimpleNamespace(monotonic=lambda: clock))
    first = session.review(_SPEC, "one")["approval"]
    current = session.review(_SPEC, "one")["approval"]
    with pytest.raises(ConfigError):
        session.start(_SPEC, "one", first)
    clock += 300
    with pytest.raises(ConfigError):
        session.start(_SPEC, "one", current)
    launched = []
    for _ in range(9):
        t = session.review(_SPEC, "same")["approval"]
        job = session.start(_SPEC, "same", t)
        launched.append((job["id"], t))
        _wait(session, job["id"])
    assert [v["id"] for v in session.recent()] == [i for i, _ in reversed(launched[1:])]
    with pytest.raises(ConfigError):
        session.status(launched[0][0])
    with pytest.raises(ConfigError):
        session.start(_SPEC, "same", launched[0][1])
    assert len(simulated) == 20


def test_review_interrupted_by_session_shutdown(session, monkeypatch, simulated):
    started = threading.Event()

    def delayed(command, spec, version, activity):
        started.set()
        assert activity.stop.wait(5)
        return {"engine_version": "1"}

    monkeypatch.setattr(jobs, "_worker", delayed)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(session.review, _SPEC, "A")
        assert started.wait(5)
        session.close()
        with pytest.raises(ConfigError, match="ended"):
            future.result(timeout=5)


def test_review_does_not_launch_changed_engine_and_releases_slot(session, simulated, monkeypatch):
    approval = session.review(_SPEC, "A")["approval"]
    monkeypatch.setattr(jobs, "_command", lambda: ("changed",))
    with pytest.raises(ConfigError, match="changed"):
        session.start(_SPEC, "A", approval)
    assert not orbital_run.WORKER_LOCK.locked() and not session.recent()
    monkeypatch.setattr(jobs, "_worker", lambda *args: {})
    with pytest.raises(ConfigError):
        session.review(_SPEC, "A")


def test_native_windows_refuses_before_resolving_worker_or_opening_pipes(monkeypatch):
    session = jobs.Session()
    monkeypatch.setattr(jobs.runtime, "windows", lambda: True)
    monkeypatch.setattr(jobs, "ENGINES", {})
    monkeypatch.setattr(jobs, "selectors", SimpleNamespace())
    with pytest.raises(ConfigError, match="Native Windows"):
        session.review(_SPEC, "A")
    assert session.recent() == [] and not orbital_run.WORKER_LOCK.locked()


def test_engine_must_be_available_and_registered(session, monkeypatch):
    monkeypatch.setattr(jobs, "ENGINES", {})
    with pytest.raises(ConfigError, match="registered"):
        session.review(_SPEC, "A")
    monkeypatch.setattr(jobs, "ENGINES", {"fake": SimpleNamespace(states_module="os")})
    module = SimpleNamespace(__file__=None)
    monkeypatch.setattr(jobs, "importlib", SimpleNamespace(import_module=lambda _: module))
    with pytest.raises(ConfigError, match="missing"):
        session.review(_SPEC, "A")


@pytest.mark.parametrize("mode", ["exception", "empty", "guard"])
def test_async_failure_preserves_no_unreviewed_result(session, monkeypatch, simulated, mode):
    approval = session.review(_SPEC, "A")["approval"]

    def broken(*args):
        if mode == "exception":
            raise RuntimeError("PRIVATE")
        if mode == "guard":
            raise ConfigError("Local refusal.")
        return {"rows": []}

    monkeypatch.setattr(jobs, "_worker", broken)
    identifier = session.start(_SPEC, "A", approval)["id"]
    state = _wait(session, identifier)
    assert state["phase"] == "failed" and state["error"] and "PRIVATE" not in state["error"]
    with pytest.raises(ConfigError):
        session.result(identifier)


# Only the Unix-like platforms can launch local electronic workers. No real
# calculation, environment discovery or network connection is made here.
@pytest.fixture
def script(tmp_path, monkeypatch):
    if os.name == "nt":
        pytest.skip("Native Windows execution is blocked by the runtime gate.")
    path = tmp_path / "fixed.py"
    module = SimpleNamespace(__file__=str(path), launcher=lambda: sys.executable)
    monkeypatch.setattr(jobs, "ENGINES", {"demo": SimpleNamespace(states_module="demo")})
    monkeypatch.setattr(jobs, "importlib", SimpleNamespace(import_module=lambda _: module))
    monkeypatch.setenv("PRIVATE", "PRIVATE")
    return path


def test_protocol_large_partial_line_and_no_ambient_secrets(session, script):
    script.write_text(
        """
import sys,json,os
assert sys.flags.isolated and sys.flags.dont_write_bytecode
assert "PRIVATE" not in os.environ and os.environ["CUDA_VISIBLE_DEVICES"]==""
assert os.environ["OMP_NUM_THREADS"]=="2"
assert os.getppid()==int(os.environ["CHEMREFINE_DESKTOP_PARENT"])
assert os.path.samefile(os.getcwd(),os.environ["HOME"])
payload=json.load(sys.stdin)
assert set(payload)=={"spec","version"}
assert set(payload["spec"])=={"positions","method","mode"}
if payload["version"] is None:
    result={"engine_version":"demo","cwd":os.getcwd()}
else:
    assert payload["version"]=="demo"
    print(json.dumps({"event":"progress","index":0,"step":3,"phase":"SCF","energy":-10.5}))
    result={"rows":[{"table":"q"*150000}]}
print(json.dumps({"event":"result","result":result}), flush=True)
""",
        encoding="utf-8",
    )
    review = session.review(_SPEC, "A", {"graph": "PRIVATE"})
    assert not Path(review["cwd"]).exists()
    job = session.start(_SPEC, "A", review["approval"])
    state = _wait(session, job["id"])
    assert state["phase"] == "complete" and state["progress"] == _EVENT
    assert session.result(job["id"]) == {"rows": [{"table": "q" * 150000}]}


@pytest.mark.parametrize(
    "code",
    [
        "raise RuntimeError('PRIVATE')",
        "print('PRIVATE')",
        'print(\'{"event":"result","result":{"engine_version":"fake"}}\',end="")',
        'print(\'{"event":"result","result":{"n":NaN}}\')',
        'print(\'{"event":"progress","phase":"SCF","step":-1,"index":0}\')',
        'print(\'{"event":"result","result":{}}\\\\n{"event":"result","result":{}}\')',
        'print(\'{"event":"error","error":123}\')',
        'print(\'{"event":"unknown"}\')',
        'print("x"*1000)',
    ],
)
def test_invalid_protocol_is_not_replayed_as_an_error(session, script, monkeypatch, code):
    script.write_text(code, encoding="utf-8")
    monkeypatch.setattr(jobs, "_LINE_LIMIT", 300)
    with pytest.raises(ConfigError) as exc:
        session.review(_SPEC, "A")
    assert "PRIVATE" not in str(exc.value)


def test_worker_safe_error_transport_failure_and_total_output_limit(session, script, monkeypatch):
    script.write_text("""print('{"event":"error","error":"Review geometry."}')""", encoding="utf-8")
    with pytest.raises(ConfigError, match="Review geometry"):
        session.review(_SPEC, "A")
    monkeypatch.setattr(jobs, "_OUTPUT_LIMIT", 10)
    with pytest.raises(ConfigError):
        session.review(_SPEC, "A")

    def offline(*args, **kwargs):
        raise OSError("PRIVATE")

    monkeypatch.setattr(
        jobs,
        "subprocess",
        SimpleNamespace(Popen=offline, PIPE=-1, DEVNULL=-3, SubprocessError=RuntimeError),
    )
    with pytest.raises(ConfigError, match="could not run"):
        session.review(_SPEC, "A")


@pytest.mark.parametrize("end", ["cancel", "close", "timeout", "early_eof"])
def test_running_process_is_reaped_before_releasing_slot(session, script, monkeypatch, end):
    script.write_text(
        f"""
import sys,json,time,os
if json.load(sys.stdin)["version"] is None:
    print('{{"event":"result","result":{{"engine_version":"ok"}}}}')
else:
    print('{{"event":"progress","phase":"SCF","index":0,"step":0}}',flush=True)
    if {end == "early_eof"}: os.close(1)
    time.sleep(15)
""",
        encoding="utf-8",
    )
    if end in {"timeout", "early_eof"}:
        monkeypatch.setattr(jobs, "_RUN_SECONDS", 1)
    token = session.review(_SPEC, "A")["approval"]
    identifier = session.start(_SPEC, "A", token)["id"]
    assert _wait(session, identifier, progress=True)["progress"]["phase"] == "SCF"
    assert session.start(_SPEC, "A", token)["id"] == identifier
    assert orbital_run.WORKER_LOCK.locked()
    with pytest.raises(ConfigError, match="progress"):
        jobs.Session().review(_SPEC, "A")
    with pytest.raises(ConfigError):
        session.result(identifier)
    if end == "close":
        session.close()
        assert session.recent() == []
    elif end == "cancel":
        with pytest.raises(ConfigError):
            session.cancel("bad-id")
        session.cancel(identifier)
        assert _wait(session, identifier)["phase"] == "cancelled"
    else:
        state = _wait(session, identifier)
        assert state["phase"] == "failed" and "exceeded" in state["error"]
    assert not orbital_run.WORKER_LOCK.locked()


def test_already_cancelled_does_not_spawn(session):
    activity = jobs._Activity()
    activity.stop.set()
    with pytest.raises(ConfigError, match="cancelled"):
        jobs._worker(("PRIVATE",), b"{}", None, activity)


def test_thread_start_failure_does_not_leave_a_running_job(monkeypatch, session, simulated):
    token = session.review(_SPEC, "A")["approval"]

    def unavailable(thread):
        raise RuntimeError("PRIVATE")

    monkeypatch.setattr(threading.Thread, "start", unavailable)
    with pytest.raises(ConfigError, match="Could not start"):
        session.start(_SPEC, "A", token)
    assert not session.recent()
