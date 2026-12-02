"""Discover component builders in the orchestrator and in fresh worker processes.

Public modules register lightweight builders. Optional providers are imported
inside builders so that validation and catalog discovery work without Qiskit.
"""

import importlib
import pkgutil
from types import ModuleType

# Solvers have their own discovery pass after all component builders are available.
_SOLVER_ALIASES = frozenset(
    {"adaptive", "algorithms", "fermionic_algorithms", "krylov", "spectra", "subspace_algorithms"}
)


def _load_components() -> list[str]:
    """Import public component modules and keep historical names available for export."""
    names = [
        module.name for module in pkgutil.iter_modules(__path__) if not module.name.startswith("_")
    ]
    for name in names:
        if name not in _SOLVER_ALIASES:
            importlib.import_module(f"{__name__}.{name}")
    return names


def __getattr__(name: str) -> ModuleType:
    """Resolve historical solver modules on demand after component discovery."""
    if name in _SOLVER_ALIASES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = _load_components()
