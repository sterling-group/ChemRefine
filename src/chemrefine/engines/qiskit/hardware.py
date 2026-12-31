"""Explicit, read-only discovery of IBM Runtime hardware and instance usage.

Only calling ``discover_hardware`` with a saved account name opens a service.
The offline path reads a packaged snapshot without opening an IBM account.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from collections.abc import Mapping
from importlib.metadata import version
from typing import Any

from chemrefine.engines import _provision
from chemrefine.engines.qiskit.ibm import runtime_service
from chemrefine.engines.qiskit.registry import SAMPLERS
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
    selectors = {"account_name": account_name, "instance": instance, "fake_backend": fake_backend}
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


def _seconds(value: object) -> int | float | None:
    """Accept only nonnegative, finite usage figures with unambiguous units."""
    if type(value) is int and value >= 0:
        return value
    if type(value) is float and math.isfinite(value) and value >= 0:
        return value
    return None


def _usage(service: Any) -> dict[str, Any]:
    """Read the active instance's seconds, never treating missing usage as zero."""
    data: Mapping[str, Any] = {}
    if service is not None:
        try:
            reported = service.usage()
        except Exception:
            # A restricted usage endpoint need not prevent listing accessible QPUs.
            reported = None
        if isinstance(reported, Mapping):
            data = reported
    allocation = _seconds(data.get("usage_allocation_seconds"))
    limit = _seconds(data.get("usage_limit_seconds"))
    consumed = _seconds(data.get("usage_consumed_seconds"))
    # Runtime 0.50 may fill remaining_seconds by assuming zero consumption
    # when the usage endpoint omitted that field. Do not report guessed capacity.
    remaining = _seconds(data.get("usage_remaining_seconds")) if consumed is not None else None
    reached = data.get("usage_limit_reached")
    # Runtime 0.50 uses an instance limit in preference to the plan allocation.
    available = limit if limit is not None else allocation
    if remaining is None and available is not None and consumed is not None:
        remaining = max(0, available - consumed)
    return {
        "scope": "offline" if service is None else "active_instance",
        "allocation_seconds": allocation,
        "limit_seconds": limit,
        "consumed_seconds": consumed,
        "remaining_seconds": remaining,
        "limit_reached": reached if isinstance(reached, bool) else None,
    }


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
) -> dict[str, Any]:
    """List operational QPUs and usage without creating a job, session or batch.

    Supply a saved account name and optionally an IBM instance, or a public fake
    backend class name for offline discovery. Runtime may enumerate several
    instances when none is specified. Usage applies only to the active instance
    after enumeration. Unknown usage and queue values are returned as JSON null.
    """
    _check_selectors(account_name, instance, fake_backend)

    try:
        if not version("qiskit-ibm-runtime").startswith("0.50."):
            raise ConfigError("hardware discovery requires qiskit-ibm-runtime 0.50.x")
        from qiskit.providers import BackendV2
        from qiskit_ibm_runtime import QiskitRuntimeService, fake_provider
    except ImportError:
        raise ConfigError("install the qiskit-runtime backend for IBM hardware discovery") from None

    service = None
    if fake_backend is not None:
        factory = getattr(fake_provider, fake_backend, None)
        if not isinstance(factory, type) or not issubclass(factory, BackendV2):
            raise ConfigError("unknown Runtime fake backend. Try FakeManilaV2")
        try:
            candidates = [factory()]
        except Exception:
            raise ConfigError("cannot load the selected local Runtime fake backend") from None
    else:
        try:
            service = runtime_service(QiskitRuntimeService, name=account_name, instance=instance)
            candidates = service.backends(simulator=False)
        except Exception:
            # SDK exceptions can include credential, instance and connection details.
            raise ConfigError(
                "cannot list IBM hardware. Check the saved account, credentials, "
                "instance access and network connection"
            ) from None

    backends = []
    unavailable = 0
    for backend in candidates:
        try:
            info = _backend_info(backend)
        except Exception:
            unavailable += 1
            continue
        if info is not None:
            backends.append(info)
    return {
        "mode": "fake" if fake_backend is not None else "hardware",
        "backends": sorted(backends, key=lambda item: item["name"]),
        "unavailable_status_count": unavailable,
        "usage": _usage(service),
    }
