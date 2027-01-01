"""Invocation-scoped permission for real hardware, independent of saved inputs."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import ParamSpec, TypeVar

from chemrefine.errors import ConfigError


@dataclass
class _Grant:
    """Copies of an async context share this revocable authorization."""

    backend: str | None
    binding: str | None


_ALLOWED: ContextVar[_Grant | None] = ContextVar("hardware_backend", default=None)
_WORKER_TARGET = "CHEMREFINE_WORKER_HARDWARE_TARGET"
_Args = ParamSpec("_Args")
_Result = TypeVar("_Result")


@contextmanager
def allow_hardware(backend: str | None, *, binding: str | None = None) -> Iterator[None]:
    """Authorize a specific target in this call context, never in a config or cache."""
    grant = _Grant(backend, binding)
    token = _ALLOWED.set(grant)
    try:
        yield
    finally:
        grant.backend = None
        _ALLOWED.reset(token)


def bind_hardware_context(callback: Callable[_Args, _Result]) -> Callable[_Args, _Result]:
    """Carry a caller's revocable grant into an SDK-managed callback thread.

    The same grant expires when the originating scope exits. Preserve explicit
    overrides, including nested denials, and leave no state on a pooled thread.
    """
    grant = _ALLOWED.get()
    if grant is None:
        return callback

    def invoke(*args: _Args.args, **kwargs: _Args.kwargs) -> _Result:
        """Install the originating grant only in an otherwise empty context."""
        if _ALLOWED.get() is not None:
            return callback(*args, **kwargs)
        token = _ALLOWED.set(grant)
        try:
            return callback(*args, **kwargs)
        finally:
            _ALLOWED.reset(token)

    return invoke


def require_hardware(backend: str, *, worker: bool = False) -> str | None:
    """Check the target and return any additional provider binding for the worker."""
    grant = _ALLOWED.get()
    allowed = grant.backend if grant else None
    binding = grant.binding if grant else None
    if worker and grant is None and os.environ.get("CHEMREFINE_PROVIDER_JOURNAL_DIR"):
        if os.environ.get("SLURM_RESTART_COUNT", "0") != "0":
            raise ConfigError(
                "Hardware submission disabled on scheduler requeue. Check the journal."
            )
        allowed = os.environ.get(_WORKER_TARGET)
        if allowed and ":" in allowed:
            allowed, binding = allowed.split(":", 1)
    if not backend or backend.startswith("REPLACE_"):
        raise ConfigError(
            "Replace the hardware backend placeholder with an accessible device name."
        )
    if backend != allowed:
        raise ConfigError(
            f"Hardware execution on {backend!r} is disabled. Review the workload and costs "
            f"first. Only an explicit --allow-hardware {backend} authorizes this target."
        )
    if binding == "":
        raise ConfigError("Incomplete hardware authorization. Review the target again.")
    return binding


def worker_environment(extra: dict[str, str] | None = None) -> dict[str, str] | None:
    """Pass the active grant only at dispatch. Saved scripts cannot replay a grant."""
    grant = _ALLOWED.get()
    allowed = grant.backend if grant else None
    if not extra and allowed is None and _WORKER_TARGET not in os.environ:
        return None
    env = {**os.environ, **(extra or {})}
    env.pop(_WORKER_TARGET, None)
    if grant is not None and allowed is not None:
        # Carry the opaque binding and target as one value. Backend names cannot
        # contain colons. Older workers reject scoped grants on exact comparison.
        env[_WORKER_TARGET] = allowed if grant.binding is None else f"{allowed}:{grant.binding}"
    return env
