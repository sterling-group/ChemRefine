"""Supply an in-memory Open account for tests with synthetic Runtime primitives."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

from chemrefine.engines.qiskit.access import BoundInstance

INSTANCE = "crn:v1:bluemix:public:quantum-computing:us-east:a/test-account:aaaa::"


def offline_binding(monkeypatch, backend, *, job=None):
    """Use actual binding and budget checks without the SDK, keyring or a network."""
    monkeypatch.setitem(
        sys.modules,
        "qiskit_ibm_runtime.utils.default_session",
        SimpleNamespace(get_cm_session=lambda: None),
    )
    service = SimpleNamespace(
        active_instance=lambda: INSTANCE,
        instances=lambda: [{"crn": INSTANCE, "plan": "open"}],
        usage=Mock(
            return_value={
                "usage_limit_ru": 10,
                "usage_consumed_ru": 1,
                "usage_limit_reached": False,
            }
        ),
        job=job,
    )
    service._account = SimpleNamespace(instance=INSTANCE, list_instances=service.instances)
    backend.service = service
    backend._instance = INSTANCE
    return BoundInstance(service, INSTANCE, "open")
