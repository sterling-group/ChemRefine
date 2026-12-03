"""Discover component builders in the orchestrator and in fresh worker processes.

Public modules register lightweight builders. Optional providers are imported
inside builders so that validation and catalog discovery work without Qiskit.
"""

import importlib
import pkgutil
from types import ModuleType

from chemrefine.engines.qiskit._compat import install_legacy_imports, legacy_module


def _public_modules() -> list[str]:
    """List the installed component implementations and extensions."""
    return [m.name for m in pkgutil.iter_modules(__path__) if not m.name.startswith("_")]


def load_components() -> list[str]:
    """Import public builders when the engines are ready for feature registration."""
    names = _public_modules()
    for name in names:
        importlib.import_module(f"{__name__}.{name}")
    return names


_load_components = load_components  # Earlier name used by extensions to refresh discovery.
__all__ = sorted(set(_public_modules()).union(install_legacy_imports(__name__, __path__)))


def __getattr__(name: str) -> ModuleType:
    """Resolve earlier component and solver names used as package attributes."""
    return legacy_module(__name__, name)


def __dir__() -> list[str]:
    """Include the historical exports even before their first import."""
    return sorted(set(globals()).union(__all__))
