"""Hardware discovery with a service double and an optional local snapshot."""

from __future__ import annotations

import json
import subprocess
import sys
import traceback
from importlib.metadata import PackageNotFoundError
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from chemrefine.engines.qiskit import hardware
from chemrefine.errors import ConfigError


class _Backend:
    """Minimal backend without a job, session, primitive or calibration API."""

    def __init__(
        self, name="ibm_alpha", *, qubits=127, operational=True, pending=0, status="active"
    ):
        self.name = name
        self.configuration = Mock(return_value=SimpleNamespace(n_qubits=qubits))
        self.status = Mock(
            return_value=SimpleNamespace(
                operational=operational, pending_jobs=pending, status_msg=status
            )
        )


@pytest.fixture
def runtime(monkeypatch):
    """Expose only the public read methods needed to discover an IBM device."""
    service = Mock(spec_set=["backends", "usage"])
    service.backends.return_value = []
    service.usage.return_value = {}
    sdk = SimpleNamespace(
        QiskitRuntimeService=Mock(return_value=service),
        fake_provider=SimpleNamespace(),
    )
    monkeypatch.setitem(sys.modules, "qiskit_ibm_runtime", sdk)
    monkeypatch.setitem(sys.modules, "qiskit.providers", SimpleNamespace(BackendV2=_Backend))
    monkeypatch.setattr(hardware, "version", lambda name: "0.50.1")
    return sdk


def test_discovery_lists_only_operational_devices_and_safe_usage_fields(runtime):
    service = runtime.QiskitRuntimeService.return_value
    unavailable = _Backend("ibm_missing")
    unavailable.status.side_effect = RuntimeError("private service details")
    working = _Backend(pending=7)
    service.backends.return_value = [
        _Backend("ibm_beta", status="internal"),
        _Backend("ibm_down", operational=False),
        unavailable,
        working,
    ]
    service.usage.return_value = {
        "usage_allocation_seconds": 600,
        "usage_limit_seconds": 150,
        "usage_consumed_seconds": 17.5,
        "usage_remaining_seconds": 130,
        "usage_limit_reached": False,
        "private": "ignored",
    }
    snapshot = hardware.discover_hardware(account_name="saved", instance="selected")
    runtime.QiskitRuntimeService.assert_called_once_with(name="saved", instance="selected")
    service.backends.assert_called_once_with(simulator=False)
    service.usage.assert_called_once_with()
    working.status.assert_called_once_with()
    assert snapshot == {
        "mode": "hardware",
        "backends": [
            {
                "name": "ibm_alpha",
                "num_qubits": 127,
                "operational": True,
                "status": "active",
                "pending_jobs": 7,
            },
            {
                "name": "ibm_beta",
                "num_qubits": 127,
                "operational": True,
                "status": "internal",
                "pending_jobs": 0,
            },
        ],
        "unavailable_status_count": 1,
        "usage": {
            "scope": "active_instance",
            "allocation_seconds": 600,
            "limit_seconds": 150,
            "consumed_seconds": 17.5,
            "remaining_seconds": 130,
            "limit_reached": False,
        },
    }


@pytest.mark.parametrize(
    ("usage", "remaining"),
    [
        ({"usage_allocation_seconds": 30, "usage_consumed_seconds": 2.25}, 27.75),
        ({"usage_limit_seconds": 90, "usage_consumed_seconds": 100}, 0),
        (
            {"usage_limit_seconds": 0, "usage_allocation_seconds": 90, "usage_consumed_seconds": 0},
            0,
        ),
        ({"usage_limit_seconds": 90}, None),
        ({"usage_limit_seconds": 90, "usage_remaining_seconds": 90}, None),
        ({"usage_consumed_seconds": 30}, None),
        ({"usage_allocation_seconds": True, "usage_consumed_seconds": 0}, None),
        ({"usage_allocation_seconds": 90, "usage_consumed_seconds": -1}, None),
        ({"usage_remaining_seconds": float("nan"), "usage_limit_seconds": float("inf")}, None),
        ({"usage_remaining_seconds": "unlimited", "usage_limit_reached": "no"}, None),
        (None, None),
    ],
)
def test_usage_never_invents_an_allocation_or_a_consumption_value(runtime, usage, remaining):
    runtime.QiskitRuntimeService.return_value.usage.return_value = usage
    result = hardware.discover_hardware(account_name="saved")
    assert result["usage"]["remaining_seconds"] == remaining
    assert result["usage"]["limit_reached"] is None
    assert result["backends"] == []
    json.dumps(result, allow_nan=False)


def test_unavailable_usage_keeps_devices_and_redacts_provider_messages(runtime):
    service = runtime.QiskitRuntimeService.return_value
    service.usage.side_effect = PermissionError("private service details")
    service.backends.return_value = [
        SimpleNamespace(
            name="ibm_ready",
            num_qubits=65,
            status=lambda: SimpleNamespace(
                operational=True, status_msg="private message", pending_jobs=-4
            ),
        ),
        _Backend("ibm_bad_width", qubits=True),
        _Backend("invalid: private service details"),
    ]
    result = hardware.discover_hardware(account_name="private user")
    assert "private" not in json.dumps(result)
    assert result["unavailable_status_count"] == 2
    assert result["backends"][0]["pending_jobs"] is None
    assert result["backends"][0]["status"] == "unknown"
    assert all(v is None for key, v in result["usage"].items() if key != "scope")


@pytest.mark.parametrize("stage", ["connect", "list"])
def test_failed_discovery_does_not_echo_credentials_or_provider_diagnostics(runtime, stage):
    target = runtime.QiskitRuntimeService
    if stage == "list":
        target = target.return_value.backends
    target.side_effect = RuntimeError("private service details")
    selectors = {"account_name": "private account", "instance": "private instance"}
    with pytest.raises(ConfigError, match="saved account") as exc:
        hardware.discover_hardware(**selectors)
    assert "private" not in "".join(traceback.format_exception(exc.value))


@pytest.mark.parametrize(
    "selectors",
    [
        {},
        {"account_name": " "},
        {"instance": "instance-only"},
        {"account_name": "saved", "instance": " "},
        {"fake_backend": "FakeManilaV2", "account_name": "saved"},
        {"fake_backend": "FakeManilaV2", "instance": "selected"},
        {"fake_backend": "__dict__"},
    ],
)
def test_invalid_selectors_fail_before_loading_the_sdk(monkeypatch, selectors):
    monkeypatch.setattr(hardware, "version", lambda name: pytest.fail("unexpected SDK lookup"))
    with pytest.raises(ConfigError):
        hardware.discover_hardware(**selectors)


def test_discovery_requires_the_compatible_optional_sdk(monkeypatch):
    monkeypatch.setattr(hardware, "version", Mock(side_effect=PackageNotFoundError()))
    with pytest.raises(ConfigError, match="install the qiskit-runtime"):
        hardware.discover_hardware(fake_backend="FakeManilaV2")
    monkeypatch.setattr(hardware, "version", lambda name: "0.51.0")
    with pytest.raises(ConfigError, match=r"0\.50\.x"):
        hardware.discover_hardware(fake_backend="FakeManilaV2")


def test_offline_snapshot_does_not_construct_a_service(runtime):
    runtime.fake_provider.FakeDemo = _Backend
    snapshot = hardware.discover_hardware(fake_backend="FakeDemo")
    assert snapshot["mode"] == "fake"
    assert snapshot["backends"][0]["name"] == "ibm_alpha"
    assert snapshot["usage"]["scope"] == "offline"
    assert snapshot["usage"]["remaining_seconds"] is None
    runtime.QiskitRuntimeService.assert_not_called()


def test_bad_snapshot_does_not_fall_back_to_the_service(runtime):
    class Broken(_Backend):
        def __init__(self):
            raise RuntimeError("cannot open snapshot")

    runtime.fake_provider.FakeBroken = Broken
    runtime.fake_provider.FakeOther = object
    for name in ("FakeMissing", "FakeBroken", "FakeOther"):
        with pytest.raises(ConfigError, match="fake backend"):
            hardware.discover_hardware(fake_backend=name)
    runtime.QiskitRuntimeService.assert_not_called()


def test_installed_fake_manila_is_offline(monkeypatch):
    sdk = pytest.importorskip("qiskit_ibm_runtime")
    service = Mock(side_effect=AssertionError("unexpected service"))
    monkeypatch.setattr(sdk, "QiskitRuntimeService", service)
    result = hardware.discover_hardware(fake_backend="FakeManilaV2")
    assert result["mode"] == "fake"
    assert result["backends"][0]["num_qubits"] == 5
    assert result["backends"][0]["status"] == "active"
    service.assert_not_called()


def test_hardware_module_does_not_import_runtime_at_registration():
    code = """
import sys
from chemrefine.engines.qiskit.hardware import discover_hardware
assert "qiskit_ibm_runtime" not in sys.modules
assert "qiskit" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("managed", [False, True])
def test_list_devices_uses_the_runtime_interpreter_and_private_stdin(
    tmp_path, monkeypatch, managed
):
    """Neither account selectors nor any generated Python from them belong on argv."""
    from chemrefine.engines import _provision

    monkeypatch.setenv("CHEMREFINE_HOME", str(tmp_path))
    python = _provision.backend_env_python("qiskit-runtime")
    if managed:
        python.parent.mkdir(parents=True)
        python.touch()
    else:
        # The tests must also pass when IBM's SDK is absent from the current environment.
        monkeypatch.setattr(_provision.importlib.util, "find_spec", lambda name: object())
    selectors = {"account_name": "my 'saved' account", "instance": "private:instance"}
    summary = {
        "mode": "hardware",
        "backends": [],
        "usage": {"scope": "active_instance"},
        "unavailable_status_count": 0,
    }
    run = Mock(return_value=subprocess.CompletedProcess([], 0, json.dumps(summary).encode()))
    monkeypatch.setattr(hardware.subprocess, "run", run)
    assert hardware.list_devices(**selectors) == summary
    run.assert_called_once()
    (command,) = run.call_args.args
    kwargs = run.call_args.kwargs
    assert command[0] == (str(python) if managed else sys.executable)
    assert "discover_hardware" in command[-1]
    assert all(text not in " ".join(command) for text in selectors.values())
    assert not kwargs.get("shell")
    assert json.loads(kwargs["input"]) == {**selectors, "fake_backend": None}
    assert 0 < kwargs["timeout"] <= 60
    assert kwargs["stderr"] == subprocess.DEVNULL


def test_list_devices_requires_an_explicit_selector_and_registered_profile(monkeypatch):
    from dataclasses import replace

    run = Mock(side_effect=AssertionError("must fail before running a child"))
    monkeypatch.setattr(hardware.subprocess, "run", run)
    with pytest.raises(ConfigError, match="explicit saved"):
        hardware.list_devices()
    with pytest.raises(ConfigError, match="cannot be combined"):
        hardware.list_devices(fake_backend="FakeManilaV2", account_name="saved")
    spec = hardware.SAMPLERS.spec("ibm_runtime")
    monkeypatch.setitem(
        hardware.SAMPLERS._specs, "ibm_runtime", replace(spec, backend_requirement=None)
    )
    with pytest.raises(ConfigError, match="backend profile"):
        hardware.list_devices(account_name="saved")
    run.assert_not_called()


@pytest.mark.parametrize(
    ("outcome", "fake", "reason"),
    [
        (subprocess.TimeoutExpired(cmd="private", timeout=60), False, "timed out"),
        (OSError("private"), True, "cannot start"),
        (subprocess.CompletedProcess([], 1, b"private", b"private"), True, "fake backend"),
        (subprocess.CompletedProcess([], 1, b"private", b"private"), False, "saved account"),
        (subprocess.CompletedProcess([], 0, b"private"), False, "invalid response"),
        (subprocess.CompletedProcess([], 0, b'{"private":1}'), False, "invalid response"),
    ],
)
def test_list_devices_redacts_worker_failures(monkeypatch, outcome, fake, reason):
    monkeypatch.setattr(hardware._provision, "require_backend", lambda requirement: None)
    monkeypatch.setattr(hardware._provision, "resolve_launcher", lambda requirement: sys.executable)
    monkeypatch.setattr(hardware.subprocess, "run", Mock(side_effect=[outcome]))
    selectors = {"fake_backend": "FakeManilaV2"} if fake else {"account_name": "saved"}
    with pytest.raises(ConfigError, match=reason) as exc:
        hardware.list_devices(**selectors)
    assert "private" not in "".join(traceback.format_exception(exc.value))


def test_list_devices_in_a_real_offline_worker(tmp_path, monkeypatch):
    pytest.importorskip("qiskit_ibm_runtime")
    monkeypatch.setenv("CHEMREFINE_HOME", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    result = hardware.list_devices(fake_backend="FakeManilaV2")
    assert result["mode"] == "fake"
    assert result["backends"][0]["num_qubits"] == 5
    assert result["usage"]["scope"] == "offline"
