"""Exercise GUI status across detached startup without starting a real driver or SDK."""

from __future__ import annotations

import json
import os
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest

from chemrefine import agent_tools, pipeline
from chemrefine.config import load_config
from chemrefine.engines.qiskit.gui_status import DriverTracker
from chemrefine.errors import JobSubmissionError, RunLockError
from chemrefine.gui.app import create_app

_TOKEN = "test-status"


@pytest.fixture
def dashboard(tmp_path, monkeypatch):
    """Keep Flask, lock, log and launcher code real. Stub the OS process only."""
    config = tmp_path / "input.yaml"
    config.write_text("steps: [{step: 1, engine: qiskit}]\n", encoding="utf-8")
    app = create_app(token=_TOKEN)
    tracker = next(h for h in app.extensions["chemrefine_status"] if isinstance(h, DriverTracker))
    process = Mock(spec_set=["pid", "poll", "wait"])
    process.pid = os.getpid()
    process.poll.return_value = None
    spawn = Mock(return_value=process)
    monkeypatch.setattr(agent_tools.subprocess, "Popen", spawn)
    return config, app.test_client(), tracker, process, spawn


def _status(client, config):
    response = client.post(
        "/api/status",
        headers={"X-ChemRefine-Token": _TOKEN},
        json={"config_path": str(config)},
    )
    assert response.status_code == 200, response.get_json()
    return response.get_json()


def test_status_tracks_the_child_before_during_and_after_the_lock(dashboard):
    path, client, tracker, process, _spawn = dashboard
    config = load_config(path)
    assert "driver" not in _status(client, path)
    started = tracker.launch(config, "run", ["mock"])
    assert set(started) == {"pid", "log", "output_dir"}
    before = _status(client, path)
    assert before["running"] and before["holder"] is None
    assert before["driver"] == {"pid": process.pid, "phase": "starting", "exit_code": None}
    with pipeline.run_lock(config.output_dir):
        active = _status(client, path)
        assert active["running"]
        assert active["holder"]["pid"] == process.pid
        assert active["driver"]["phase"] == "running"
    # The child still owns the process even after it has released its file lock.
    assert _status(client, path)["driver"]["phase"] == "running"
    process.poll.return_value = 0
    done = _status(client, path)
    assert not done["running"]
    assert done["driver"] == {"pid": process.pid, "phase": "finished", "exit_code": 0}


def test_preflight_failure_remains_visible_without_ever_holding_the_lock(dashboard):
    path, client, tracker, process, _spawn = dashboard
    config = load_config(path)
    started = tracker.launch(config, "resume", ["mock"])
    Path(started["log"]).write_text("Instance changed\n", encoding="utf-8")
    process.poll.return_value = 2
    for _ in range(2):
        failure = _status(client, path)
        assert failure["driver"] == {"pid": process.pid, "phase": "failed", "exit_code": 2}
        assert not failure["running"]
        assert failure["log_tail"] == ["Instance changed"]
    # Replacing the tracked run should replace its failure, even with a reused PID.
    replacement = Mock(pid=process.pid)
    replacement.poll.return_value = None
    _spawn.return_value = replacement
    tracker.launch(config, "resume", ["mock"])
    assert _status(client, path)["driver"]["phase"] == "starting"


def test_status_is_private_to_the_launching_app_and_its_latest_log(dashboard):
    path, client, tracker, process, _spawn = dashboard
    started = tracker.launch(load_config(path), "run", ["mock"])
    assert _status(client, path)["running"]
    ordinary = agent_tools.run_status(str(path))
    assert "driver" not in ordinary and not ordinary["running"]
    assert _status(create_app(token=_TOKEN).test_client(), path) == ordinary
    process.poll.return_value = 1
    Path(started["log"]).with_name("zz-later.log").write_text("latest\n", encoding="utf-8")
    report = _status(client, path)
    assert "driver" not in report and report["log_tail"] == ["latest"]


@pytest.mark.parametrize("other", ["damaged", "pid", "host", "exited"])
def test_another_holder_or_unreadable_lock_is_never_hidden(dashboard, other):
    path, client, tracker, process, _spawn = dashboard
    config = load_config(path)
    tracker.launch(config, "run", ["mock"])
    holder = {"pid": process.pid, "host": socket.gethostname(), "started": "then"}
    if other == "host":
        holder["host"] = "different-host"
    if other == "pid":
        process.pid += 1
    if other == "exited":
        process.poll.return_value = 2
    lock = config.output_dir / pipeline.RUN_LOCK_NAME
    lock.write_text("" if other == "damaged" else json.dumps(holder), encoding="utf-8")
    status = _status(client, path)
    assert status["running"] and "driver" not in status
    assert status == agent_tools.run_status(str(path))


def test_concurrent_confirmations_only_spawn_once_and_failed_spawn_is_retryable(dashboard):
    path, _client, tracker, _process, spawn = dashboard
    config = load_config(path)
    spawn.side_effect = OSError("cannot launch")
    with pytest.raises(JobSubmissionError):
        tracker.launch(config, "run", ["mock"])
    spawn.reset_mock(side_effect=True)
    barrier = threading.Barrier(2, timeout=10)

    def launch():
        barrier.wait()
        try:
            return tracker.launch(config, "run", ["mock"])
        except RunLockError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = [pool.submit(launch) for _ in range(2)]
        assert sum(call.result() is not None for call in calls) == 1
    spawn.assert_called_once()
