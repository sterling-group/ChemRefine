"""Explicit IBM account actions for the local GUI. Never retain request data here."""

from __future__ import annotations

import re
import threading
from typing import Any

from chemrefine.engines.qiskit import hardware, ibm
from chemrefine.errors import ConfigError

_FIELDS = {
    "discover": {"api_key"},
    "connect": {"api_key", "name", "instance"},
    "disconnect": {"name"},
    "devices": {"account_name", "instance"},
}
_FAILURES = {
    "discover": "Could not list IBM instances. Check the API key, permissions and network.",
    "connect": "Could not verify and save this connection. Check the key and instance access.",
    "disconnect": "Could not remove the connection. Check the OS credential manager.",
    "devices": "Could not list IBM devices. Check the account, instance and Runtime installation.",
}
# Translate known connector failures into fixed hints. Never forward exception text.
_HINTS = {
    "IBM connection already exists": "Choose another name or disconnect this connection first.",
    "Cannot access the OS credential manager": "Install keyring and unlock the OS keyring.",
    "IBM rejected this key": "IBM rejected this key. Check your IBM Cloud API key.",
    "Install the qiskit-runtime extra in the CLI environment": (
        "Install the qiskit-runtime extra in the GUI environment."
    ),
    "This instance is no longer available to this key": "Refresh the IBM instance list.",
}
# A threaded GUI may receive overlapping saves. Serialize the vault's check and write.
_VAULT_LOCK = threading.Lock()


def _validate(action: str, body: dict[str, Any]) -> None:
    """Require explicit selectors and reject unknown fields, including misplaced secrets."""
    if action not in _FIELDS or not isinstance(body, dict) or body.keys() - _FIELDS[action]:
        raise ConfigError("Invalid IBM account request.")
    for field in _FIELDS[action]:
        value = body.get(field)
        if action == "devices" and field == "instance" and value is None:
            continue
        if (
            not isinstance(value, str)
            or not value
            or not value.isprintable()
            or value.strip() != value
        ):
            raise ConfigError(f"Enter a valid IBM {field.replace('_', ' ')}.")
    name = body.get("name")
    if action == "devices" and body["account_name"].startswith("chemrefine:"):
        name = body["account_name"].removeprefix("chemrefine:")
    if name is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", name):
        raise ConfigError(
            "Use 1 to 64 letters, digits, dots, underscores or hyphens for the connection "
            "name. Start with a letter or digit."
        )
    if action == "connect" and ibm.instance_region(body["instance"]) is None:
        raise ConfigError("Select a discovered IBM Quantum instance.")
    if action == "connect" and body["api_key"] in body["name"]:
        raise ConfigError("Choose a connection name that does not contain the API key.")


def account_action(action: str, body: dict[str, Any]) -> dict[str, Any]:
    """Perform one authenticated GUI request without exposing SDK errors or credentials."""
    _validate(action, body)
    try:
        if action == "discover":
            return {"instances": ibm.discover(body["api_key"])}
        if action == "devices":
            return hardware.list_devices(
                account_name=body["account_name"], instance=body.get("instance")
            )
        with _VAULT_LOCK:
            if action == "disconnect":
                ibm.disconnect(body["name"])
                return {"disconnected": True}
            backends = ibm.connect(body["name"], body["api_key"], body["instance"])
            return {"account_name": "chemrefine:" + body["name"], "backends": backends}
    except ConfigError as exc:
        message = _HINTS.get(str(exc).partition(".")[0], _FAILURES[action])
    except Exception:
        message = _FAILURES[action]
    raise ConfigError(message)
