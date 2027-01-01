"""Only the reviewed GUI worker may authorize hardware for a single invocation."""

from __future__ import annotations

import hashlib
import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from chemrefine import agent_tools, recovery
from chemrefine.engines.qiskit import gui_run, hardware
from chemrefine.errors import ConfigError, JobSubmissionError
from chemrefine.hardware_access import allow_hardware, require_hardware, worker_environment

_TARGET = "test_device"
_BINDING = hashlib.sha256(b"reviewed-instance").hexdigest()


def _workflow(tmp_path, **placement):
    estimator = {"name": "ibm_runtime", "options": placement}
    steps = [
        {
            "step": 1,
            "engine": "qiskit",
            "options": {"algorithm": "vqe", "estimator": estimator},
        },
        {"step": 2, "engine": "qiskit", "name": "local", "options": {"algorithm": "exact"}},
    ]
    path = tmp_path / "workflow.yaml"
    path.write_text(yaml.safe_dump({"dispatch": "local", "steps": steps}), encoding="utf-8")
    return str(path)


def test_standard_launcher_cannot_use_another_callers_grant(tmp_path, monkeypatch):
    assert "launch_driver" not in {tool.__name__ for tool in agent_tools.TOOLS}
    driver = Mock(side_effect=AssertionError("must refuse before spawning a driver"))
    monkeypatch.setattr(agent_tools, "launch_driver", driver)
    path = _workflow(tmp_path, backend_name=_TARGET)
    with allow_hardware(_TARGET):
        for action, target in [("run", None), ("resume", None), ("rerun", 2), ("rerun-errors", 1)]:
            with pytest.raises(ConfigError, match=_TARGET):
                agent_tools.start_run(path, action, target)
        require_hardware(_TARGET)
    driver.assert_not_called()


def test_cache_only_prefix_rebuild_simulation_and_retrieval_can_start(tmp_path, monkeypatch):
    driver = Mock(return_value={"pid": 123})
    monkeypatch.setattr(agent_tools, "launch_driver", driver)
    path = _workflow(tmp_path, backend_name=_TARGET)
    for action, target in [("rebuild-cache", 1), ("rerun-errors", None), ("rerun-errors", "local")]:
        assert agent_tools.start_run(path, action, target) == {"pid": 123}
    replay = _workflow(tmp_path, backend_name=_TARGET, retrieve_job_ids=["existing_job"])
    assert agent_tools.start_run(replay) == {"pid": 123}
    simulated = _workflow(tmp_path, fake_backend="FakeManilaV2")
    assert agent_tools.start_run(simulated) == {"pid": 123}


@pytest.fixture
def worker(tmp_path, monkeypatch):
    """Use real config validation and policy checks, with no SDK or driver calls."""
    path = Path(_workflow(tmp_path, backend_name=_TARGET, account_name="lab", instance="test"))
    workflow = gui_run.Workflow(
        path=path,
        digest=hashlib.sha256(path.read_bytes()).hexdigest(),
        instance_fingerprint=_BINDING,
        action=recovery.Action.RERUN,
        target=1,
    )
    devices = Mock(
        return_value={
            "backends": [{"name": _TARGET, "operational": True, "status": "active"}],
            "usage": {
                "scope": "active_instance",
                "instance_fingerprint": _BINDING,
                "plan": "open",
                "limit_ru": 3,
                "consumed_ru": 1,
                "remaining_ru": 2,
                "limit_reached": False,
            },
        }
    )
    execute = Mock(return_value=0)
    monkeypatch.setattr(hardware, "list_devices", devices)
    monkeypatch.setattr(recovery, "execute", execute)
    return workflow, devices, execute


@pytest.mark.parametrize("fails", [False, True])
def test_worker_executes_only_the_checked_config_and_revokes_access_on_exit(worker, fails):
    workflow, devices, execute = worker
    reviewed = workflow.read()

    def check_balance(**kwargs):
        with pytest.raises(ConfigError, match=_TARGET):
            require_hardware(_TARGET)
        # A save during discovery cannot replace the config the worker already checked.
        workflow.path.write_text("steps: []", encoding="utf-8")
        return devices.return_value

    def run(config, action, target):
        devices.assert_called_once_with(account_name="lab", instance="test", include_binding=True)
        assert config == reviewed and action is recovery.Action.RERUN and target == 1
        assert require_hardware(_TARGET) == _BINDING
        env = worker_environment()
        assert env and env["CHEMREFINE_WORKER_HARDWARE_TARGET"] == f"{_TARGET}:{_BINDING}"
        with pytest.raises(ConfigError, match="other_device"):
            require_hardware("other_device")
        if fails:
            raise JobSubmissionError("simulated failure")
        return 0

    devices.side_effect = check_balance
    execute.side_effect = run
    result = gui_run.drive(workflow.model_dump_json(), _TARGET)
    assert result == (JobSubmissionError.exit_code if fails else 0)
    execute.assert_called_once()
    with pytest.raises(ConfigError, match=_TARGET):
        require_hardware(_TARGET)


@pytest.mark.parametrize("change", ["file", "device", "cache-only"])
def test_worker_rejects_stale_or_inapplicable_grant_before_account_lookup(worker, change):
    workflow, devices, execute = worker
    backend = _TARGET
    if change == "file":
        workflow.path.write_bytes(workflow.path.read_bytes() + b"\n# edited after approval\n")
    elif change == "device":
        backend = "another_device"
    else:
        workflow = workflow.model_copy(update={"action": recovery.Action.REBUILD_CACHE})
    assert gui_run.drive(workflow.model_dump_json(), backend) == ConfigError.exit_code
    devices.assert_not_called()
    execute.assert_not_called()


@pytest.mark.parametrize("change", [{"consumed_ru": 3, "remaining_ru": 0}, {"plan": "non-open"}])
def test_worker_entrypoint_rechecks_live_open_plan_before_execution(worker, monkeypatch, change):
    workflow, devices, execute = worker
    devices.return_value["usage"].update(change)
    module = gui_run.__name__
    monkeypatch.setattr(sys, "argv", [module, workflow.model_dump_json(), _TARGET])
    monkeypatch.delitem(sys.modules, module)
    with pytest.raises(SystemExit) as result:
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    assert result.value.code == ConfigError.exit_code
    devices.assert_called_once_with(account_name="lab", instance="test", include_binding=True)
    execute.assert_not_called()
    with pytest.raises(ConfigError, match=_TARGET):
        require_hardware(_TARGET)
