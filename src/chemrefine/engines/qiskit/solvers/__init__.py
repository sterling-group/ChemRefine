"""Molecular solver implementations and their shared numerical routines."""

from importlib import import_module
from pkgutil import iter_modules


def load_solvers() -> None:
    """Discover the bundled solvers after the component registries are initialized."""
    for module in iter_modules(__path__):
        if not module.name.startswith("_"):
            import_module(f"{__name__}.{module.name}")
