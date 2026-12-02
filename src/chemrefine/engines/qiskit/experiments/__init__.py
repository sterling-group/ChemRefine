"""Built-in quantum experiments and the declaration used by extensions."""

from importlib import import_module
from pkgutil import iter_modules

from chemrefine.engines.qiskit.experiment_outputs import (
    EXPERIMENTS as EXPERIMENTS,
)
from chemrefine.engines.qiskit.experiment_outputs import (
    ExperimentResult as ExperimentResult,
)
from chemrefine.engines.qiskit.experiment_outputs import (
    register_experiment as register_experiment,
)


def load_experiments() -> None:
    """Load public experiment modules in the controller and in fresh worker processes."""
    for module in iter_modules(__path__):
        if not module.name.startswith("_"):
            import_module(f"{__name__}.{module.name}")
