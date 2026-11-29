"""Built-in Qiskit components, discovered in the orchestrator and worker alike.

Public modules register lightweight builders. Optional providers are imported
inside builders so that validation and catalog discovery work without Qiskit.
"""

import importlib
import pkgutil


def _load_components() -> list[str]:
    """Import each public component module once, including in fresh worker processes."""
    names = [
        module.name for module in pkgutil.iter_modules(__path__) if not module.name.startswith("_")
    ]
    for name in names:
        importlib.import_module(f"{__name__}.{name}")
    return names


__all__ = _load_components()
