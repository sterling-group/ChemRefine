"""Keep the Qiskit workspace and the Compute tab on a common credential store."""

import logging
import warnings
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from chemrefine import compute, compute_ibm, credential_store, ibm_connect
from chemrefine.engines.qiskit import ibm
from chemrefine.errors import ConfigError

_KEY = "placeholder-secret"
_CRN = "crn:v1:bluemix:public:quantum-computing:us-east:a/test-account:aaaa::"


def test_workspace_connections_share_storage_and_respect_replaced_profiles(tmp_path, monkeypatch):
    """Use a mock vault and no live account checks, including disconnect races."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    save = Mock()
    remove = Mock()
    monkeypatch.setattr(credential_store, "save", save)
    monkeypatch.setattr(credential_store, "delete", remove)
    monkeypatch.setattr(ibm_connect, "verify", Mock(return_value=["ibm_test"]))
    assert ibm.connect("lab", _KEY, _CRN) == ["ibm_test"]
    old = compute.get_service("lab")
    save.assert_called_once_with("ibm", old.account, _KEY)
    with pytest.raises(ConfigError):
        ibm.connect("lab", _KEY, _CRN)
    ibm.disconnect("lab")
    remove.assert_called_once_with("ibm", old.account)
    compute.connect_ibm("lab", _KEY, _CRN)
    newer = compute.get_service("lab")
    with pytest.raises(ConfigError, match="changed"):
        compute.disconnect_ibm(old)
    assert compute.get_service("lab") == newer
    assert remove.call_count == 1
    ibm.disconnect("lab")
    compute.add({"name": "lab", "kind": "ibm", "account": "sdk", "instance": _CRN})
    with pytest.raises(ConfigError, match="Compute"):
        ibm.disconnect("lab")
    assert compute.get_service("lab").account == "sdk"
    assert all(_KEY.encode() not in p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())


def test_runtime_disallows_ambient_key_logging(monkeypatch):
    """Check endpoint policy before opening the managed account."""
    monkeypatch.setenv("SSLKEYLOGFILE", "forbidden")
    read = Mock(side_effect=AssertionError("No lookup"))
    profile = SimpleNamespace(account="desktop-ibm-" + "b" * 32, instance=_CRN)
    monkeypatch.setattr(compute_ibm, "desktop_key", read)
    monkeypatch.setattr(compute, "get_service", lambda name: profile)
    with pytest.raises(ConfigError, match="verified IBM endpoints"):
        ibm.runtime_service(Mock(), name="chemrefine:lab")
    read.assert_not_called()


def test_private_sdk_restores_only_its_own_loggers(monkeypatch):
    """Nested calls must preserve disabled loggers and caller warning filters."""
    normal = logging.getLogger("ibm-cloud-sdk-core")
    disabled = logging.getLogger("qiskit_ibm_runtime")
    monkeypatch.setattr(normal, "disabled", False)
    monkeypatch.setattr(disabled, "disabled", True)
    monkeypatch.setattr(
        ibm, "sys", SimpleNamespace(flags=SimpleNamespace(context_aware_warnings=True))
    )
    outer = warnings.filters[:]
    with ibm.private_sdk():
        with ibm.private_sdk():
            assert normal.disabled and disabled.disabled
            assert not logging.getLogger("chemrefine").disabled
        assert normal.disabled and disabled.disabled
    assert not normal.disabled and disabled.disabled
    assert warnings.filters == outer


def test_private_sdk_overlapping_calls_do_not_leak_or_deadlock(monkeypatch):
    """Calling back into the SDK on a worker thread must not require the caller to exit."""
    entered, release = Event(), Event()
    logger = logging.getLogger("qiskit_ibm_runtime.api.session")
    monkeypatch.setattr(logger, "disabled", False)
    old = warnings.filters[:]

    def overlap():
        with ibm.private_sdk():
            entered.set()
            assert release.wait(10)
            assert logger.disabled

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            with ibm.private_sdk():
                child = pool.submit(overlap)
                assert entered.wait(10)
            assert logger.disabled
        finally:
            release.set()
        child.result(timeout=10)
    assert not logger.disabled and warnings.filters == old


def test_private_sdk_redacts_refresh_error_and_preserves_unrelated_warnings():
    with pytest.raises(ConfigError, match="authentication failed") as err, ibm.private_sdk():
        warnings.warn(
            "Unable to retrieve IBM Cloud access token. " + _KEY, UserWarning, stacklevel=2
        )
    assert _KEY not in str(err.value) and err.value.__suppress_context__
    with pytest.raises(UserWarning, match="another warning"), ibm.private_sdk():
        raise UserWarning("another warning")
