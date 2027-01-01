"""Explicit, read-only discovery of IBM Runtime hardware and instance usage.

Only calling ``discover_hardware`` with a saved account name opens a service.
The offline path reads a packaged snapshot without opening an IBM account.
"""

from __future__ import annotations

import json
import re
import subprocess
from importlib.metadata import version
from typing import Any

from chemrefine.engines import _provision
from chemrefine.engines.qiskit.access import bind_instance
from chemrefine.engines.qiskit.ibm import private_sdk
from chemrefine.engines.qiskit.registry import SAMPLERS
from chemrefine.engines.qiskit.usage import usage_snapshot
from chemrefine.errors import ConfigError

_DISCOVERY_TIMEOUT_SECONDS = 60


def _check_selectors(
    account_name: str | None, instance: str | None, fake_backend: str | None
) -> None:
    """Require an explicit saved account or an offline snapshot, never ambient defaults."""
    if fake_backend is not None:
        if account_name is not None or instance is not None:
            raise ConfigError("fake_backend cannot be combined with an IBM account or instance")
        if not re.fullmatch(r"Fake[A-Za-z0-9]+", fake_backend):
            raise ConfigError("expected a public Runtime fake backend such as FakeManilaV2")
    elif not account_name or not account_name.strip():
        raise ConfigError("hardware discovery requires an explicit saved IBM account name")
    elif instance is not None and not instance.strip():
        raise ConfigError("the IBM instance must be a nonempty name or CRN")


def list_devices(
    *,
    account_name: str | None = None,
    instance: str | None = None,
    fake_backend: str | None = None,
    include_binding: bool = False,
) -> dict[str, Any]:
    """Query the managed Runtime environment, falling back to the current interpreter.

    Both paths use a time-limited child process. Selectors travel as JSON over
    stdin. Provider diagnostics may include private instance details, so never
    print the worker's stderr or include it in a command failure.
    """
    _check_selectors(account_name, instance, fake_backend)
    requirement = SAMPLERS.spec("ibm_runtime").backend_requirement
    if requirement is None:
        raise ConfigError("the IBM Runtime sampler has no declared backend profile")
    _provision.require_backend(requirement)
    interpreter = _provision.resolve_launcher(requirement)
    selectors: dict[str, Any] = {
        "account_name": account_name,
        "instance": instance,
        "fake_backend": fake_backend,
    }
    if include_binding:
        selectors["include_binding"] = True
    program = (
        "import json, sys\n"
        "from chemrefine.engines.qiskit.hardware import discover_hardware\n"
        "print(json.dumps(discover_hardware(**json.load(sys.stdin)), allow_nan=False))"
    )
    try:
        completed = subprocess.run(  # noqa: S603 - fixed code, managed interpreter, no shell
            [interpreter, "-P", "-c", program],
            input=json.dumps(selectors).encode(),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=_DISCOVERY_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise ConfigError(
            f"IBM hardware discovery timed out after {_DISCOVERY_TIMEOUT_SECONDS} seconds"
        ) from None
    except OSError:
        raise ConfigError("cannot start the qiskit-runtime discovery worker") from None
    if completed.returncode:
        advice = (
            "the local fake backend name"
            if fake_backend is not None
            else "the saved account, credentials, instance access and network connection"
        )
        raise ConfigError(f"IBM discovery failed. Check qiskit-ibm-runtime 0.50.x and {advice}")
    try:
        result = json.loads(completed.stdout)
    except ValueError:
        result = None
    if (
        not isinstance(result, dict)
        or set(result) != {"mode", "backends", "usage", "unavailable_status_count"}
        or result.get("mode") != ("fake" if fake_backend is not None else "hardware")
        or not isinstance(result.get("backends"), list)
        or not isinstance(result.get("usage"), dict)
        or type(result.get("unavailable_status_count")) is not int
    ):
        raise ConfigError("the qiskit-runtime discovery worker returned an invalid response")
    return result


def _backend_info(backend: Any) -> dict[str, Any] | None:
    """Query status once and expose only the public device fields."""
    status = backend.status()
    if status.operational is not True:
        return None
    # BackendV2.num_qubits can construct the full target including calibrations.
    # IBM's already-loaded configuration holds the same width.
    configuration = getattr(backend, "configuration", None)
    width = configuration().n_qubits if configuration else backend.num_qubits
    name = backend.name
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or type(width) is not int or width < 1:
        raise ValueError("invalid backend description")
    pending = getattr(status, "pending_jobs", None)
    message = str(getattr(status, "status_msg", "")).lower()
    return {
        "name": name,
        "num_qubits": width,
        "operational": True,
        # An IBM backend marked internal accepts jobs but does not process them.
        # Never forward arbitrary service text to the terminal or JSON output.
        "status": message
        if message in {"active", "internal", "online", "maintenance"}
        else "unknown",
        "pending_jobs": pending if type(pending) is int and pending >= 0 else None,
    }


def discover_hardware(
    *,
    account_name: str | None = None,
    instance: str | None = None,
    fake_backend: str | None = None,
    include_binding: bool = False,
) -> dict[str, Any]:
    """List operational QPUs and usage without creating a job, session or batch.

    Supply a saved account name and optionally an IBM instance, or a public fake
    backend class name for offline discovery. Multiple instances require an unambiguous
    choice. A managed profile is already bound to one CRN. Unknown usage and queue values
    are returned as JSON null.
    """
    _check_selectors(account_name, instance, fake_backend)

    try:
        if not version("qiskit-ibm-runtime").startswith("0.50."):
            raise ConfigError("hardware discovery requires qiskit-ibm-runtime 0.50.x")
        from qiskit.providers import BackendV2
        from qiskit_ibm_runtime import QiskitRuntimeService, fake_provider
    except ImportError:
        raise ConfigError("install the qiskit-runtime backend for IBM hardware discovery") from None

    bound = None
    if fake_backend is not None:
        factory = getattr(fake_provider, fake_backend, None)
        if not isinstance(factory, type) or not issubclass(factory, BackendV2):
            raise ConfigError("unknown Runtime fake backend. Try FakeManilaV2")
        try:
            candidates = [factory()]
        except Exception:
            raise ConfigError("cannot load the selected local Runtime fake backend") from None
    else:
        bound = bind_instance(QiskitRuntimeService, account_name, instance)
        candidates = bound.targets()

    backends = []
    unavailable = 0
    for backend in candidates:
        try:
            with private_sdk():
                info = _backend_info(backend)
        except Exception:
            unavailable += 1
            continue
        if info is not None:
            backends.append(info)
    usage = bound.usage() if bound else {**usage_snapshot(None), "plan": None}
    if include_binding and bound is not None:
        # The identity and RU snapshot must come from the same pinned SDK client.
        usage["instance_fingerprint"] = bound.fingerprint
    return {
        "mode": "fake" if fake_backend is not None else "hardware",
        "backends": sorted(backends, key=lambda item: item["name"]),
        "unavailable_status_count": unavailable,
        "usage": usage,
    }
