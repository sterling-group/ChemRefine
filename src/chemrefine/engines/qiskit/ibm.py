"""One IBM profile store shared with Compute, plus protected Runtime calls."""

from __future__ import annotations

import logging
import sys
import warnings
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from threading import Lock

from chemrefine.compute_ibm import runtime_service as runtime_service
from chemrefine.errors import ConfigError
from chemrefine.ibm_connect import discover as discover
from chemrefine.ibm_connect import instance_region as instance_region


def connect(name: str, key: str, instance: str) -> list[str]:
    """Store one verified IBM profile through the existing atomic desktop connector."""
    from chemrefine import compute

    devices: list[str] = compute.connect_ibm(name, key, instance)["backends"]
    return devices


def disconnect(name: str) -> None:
    """Never remove a host, cloud account or SDK profile with the same name."""
    from chemrefine import compute

    profile = compute.get_service(name)
    if not compute.managed_account(profile.account):
        raise ConfigError("Use Compute to unlink a named SDK account.")
    compute.disconnect_ibm(profile)


# Runtime 0.50 can log private response details and the Cloud SDK enables
# http.client wire logging at DEBUG. Only mute the relevant IBM loggers.
_SDK_LOGGERS = (
    "ibm-cloud-sdk-core",
    "qiskit_ibm_runtime",
    "qiskit_ibm_runtime.accounts.account",
    "qiskit_ibm_runtime.api.session",
    "qiskit_ibm_runtime.qiskit_runtime_service",
)
_SDK_LOCK = Lock()
_SDK_USERS = 0
_SDK_RESTORE = ExitStack()


def _block_key_fallback(stack: ExitStack) -> None:
    """Stop Runtime before it warns with raw IAM details and retries with a bare key."""
    stack.enter_context(warnings.catch_warnings())
    warnings.filterwarnings("error", message=r"Unable to retrieve IBM Cloud access token\.")


@contextmanager
def private_sdk() -> Iterator[None]:
    """Temporarily protect IBM diagnostics, including nested and concurrent calls.

    Share process-level settings until the final caller exits. Never hold the
    lock across an SDK call, which may itself dispatch work on another thread.
    """
    global _SDK_USERS
    local_warnings = getattr(getattr(sys, "flags", None), "context_aware_warnings", False)
    with ExitStack() as local:
        if local_warnings:
            _block_key_fallback(local)
        with _SDK_LOCK:
            if not _SDK_USERS:
                if not local_warnings:
                    _block_key_fallback(_SDK_RESTORE)
                for name in _SDK_LOGGERS:
                    logger = logging.getLogger(name)
                    _SDK_RESTORE.callback(setattr, logger, "disabled", logger.disabled)
                    logger.disabled = True
            _SDK_USERS += 1
        try:
            yield
        except UserWarning as exc:
            if not str(exc).startswith("Unable to retrieve IBM Cloud access token."):
                raise
            # The original SDK warning includes raw IAM error text. It must
            # not be raised verbatim if credentials expire during a job.
            raise ConfigError("IBM authentication failed. Check access before retrying.") from None
        finally:
            with _SDK_LOCK:
                _SDK_USERS -= 1
                if not _SDK_USERS:
                    _SDK_RESTORE.close()
