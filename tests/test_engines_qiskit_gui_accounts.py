"""Local GUI account requests use only the existing verified IBM connectors."""

from __future__ import annotations

import json
import traceback
from typing import Any
from unittest.mock import Mock

import pytest

from chemrefine.engines.qiskit import gui_accounts
from chemrefine.engines.qiskit.gui_accounts import account_action
from chemrefine.errors import ConfigError

_KEY = "test-only-key"
_CRN = "crn:v1:bluemix:public:quantum-computing:us-east:a/test-account:aaaa::"
_REQUEST = {"api_key": _KEY, "name": "lab", "instance": _CRN}


@pytest.fixture
def connector(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """No test may read credentials, contact the network or start a Runtime worker."""
    mock = Mock(spec_set=["discover", "connect", "disconnect", "list_devices"])
    monkeypatch.setattr(gui_accounts.ibm, "discover", mock.discover)
    monkeypatch.setattr(gui_accounts.ibm, "connect", mock.connect)
    monkeypatch.setattr(gui_accounts.ibm, "disconnect", mock.disconnect)
    monkeypatch.setattr(gui_accounts.hardware, "list_devices", mock.list_devices)
    return mock


def test_explicit_account_lifecycle(connector: Mock, caplog: pytest.LogCaptureFixture) -> None:
    """Discovery does not save, connection verifies a selected CRN, removal uses only its alias."""
    instances = [{"name": "test", "region": "us-east", "crn": _CRN}]
    connector.discover.return_value = instances
    connector.connect.return_value = ["ibm_test"]
    discovered = account_action("discover", {"api_key": _KEY})
    assert discovered == {"instances": instances}
    connector.discover.assert_called_once_with(_KEY)
    connector.connect.assert_not_called()
    connected = account_action("connect", _REQUEST)
    assert connected == {"account_name": "chemrefine:lab", "backends": ["ibm_test"]}
    connector.connect.assert_called_once_with("lab", _KEY, _CRN)
    connector.disconnect.assert_not_called()
    removed = account_action("disconnect", {"name": "lab"})
    assert removed == {"disconnected": True}
    connector.disconnect.assert_called_once_with("lab")
    connector.list_devices.assert_not_called()
    assert _KEY not in json.dumps([discovered, connected, removed]) + caplog.text


@pytest.mark.parametrize(
    "body",
    [{"account_name": "chemrefine:lab"}, {"account_name": "my 'saved' account", "instance": _CRN}],
)
def test_devices_use_explicit_alias_and_native_units(connector: Mock, body: dict[str, str]) -> None:
    """Use read-only discovery, preserving provider plan and unknown RU values."""
    snapshot = {
        "mode": "hardware",
        "backends": [
            {
                "name": "ibm_test",
                "num_qubits": 127,
                "operational": True,
                "status": "active",
                "pending_jobs": 0,
            }
        ],
        "unavailable_status_count": 1,
        "usage": {
            "scope": "active_instance",
            "plan": "open",
            "allocation_ru": 600.0,
            "limit_ru": None,
            "consumed_ru": 100.5,
            "remaining_ru": 499.5,
            "limit_reached": False,
        },
    }
    connector.list_devices.return_value = snapshot
    assert account_action("devices", body) == snapshot
    connector.list_devices.assert_called_once_with(
        account_name=body["account_name"], instance=body.get("instance")
    )
    connector.connect.assert_not_called()


@pytest.mark.parametrize(
    ("action", "body"),
    [
        ("run", _REQUEST),
        ("discover", []),
        ("discover", {}),
        ("discover", {"api_key": ""}),
        ("discover", {"api_key": None}),
        ("discover", {"api_key": _KEY + "\n"}),
        ("connect", {"api_key": _KEY, "instance": _CRN}),
        ("connect", {**_REQUEST, "name": "lab-" + _KEY}),
        ("connect", {**_REQUEST, "instance": "auto"}),
        ("connect", {**_REQUEST, "name": "bad/name"}),
        ("disconnect", {"name": "chemrefine:lab"}),
        ("disconnect", {"name": "lab", "api_key": _KEY}),
        ("devices", {"account_name": "chemrefine:"}),
        ("devices", {"instance": _CRN}),
        ("devices", {"account_name": " "}),
        ("devices", {"account_name": "lab", "instance": False}),
        ("devices", {"account_name": "lab", "api_key": _KEY}),
        ("devices", {"account_name": "lab", "fake_backend": "FakeManilaV2"}),
    ],
)
def test_invalid_requests_do_not_reach_connector(connector: Mock, action: str, body: Any) -> None:
    """Malformed inputs cannot select a default account or transport a key as an alias."""
    with pytest.raises(ConfigError) as error:
        account_action(action, body)
    assert _KEY not in str(error.value)
    assert not connector.mock_calls


@pytest.mark.parametrize(
    ("error", "hint"),
    [
        (RuntimeError(_KEY), "Could not verify"),
        (ConfigError(_KEY), "Could not verify"),
        (ConfigError("IBM rejected this key. " + _KEY), "IBM rejected this key"),
        (ConfigError("Cannot access the OS credential manager. " + _KEY), "keyring"),
    ],
)
def test_no_credentials_in_errors(
    connector: Mock, caplog: pytest.LogCaptureFixture, error: Exception, hint: str
) -> None:
    """Use fixed guidance even if an upstream diagnostic contains the supplied secret."""
    connector.connect.side_effect = error
    with pytest.raises(ConfigError, match=hint) as failure:
        account_action("connect", _REQUEST)
    assert failure.value.__context__ is None
    assert _KEY not in "".join(traceback.format_exception(failure.value)) + caplog.text
