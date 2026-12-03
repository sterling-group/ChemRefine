"""Qiskit Nature engine plugin."""

from types import ModuleType

from chemrefine.engines.qiskit._compat import install_legacy_imports, legacy_module
from chemrefine.engines.qiskit.components import load_components
from chemrefine.engines.qiskit.engine import QiskitEngine
from chemrefine.engines.qiskit.experiment import QiskitExperimentEngine
from chemrefine.engines.qiskit.experiments import load_experiments
from chemrefine.engines.qiskit.solvers import load_solvers

__all__ = ["QiskitEngine", "QiskitExperimentEngine"]


def __getattr__(name: str) -> ModuleType:
    """Resolve earlier module names used as package attributes."""
    return legacy_module(__name__, name)


# An installed extension may import an older path while registering its feature.
install_legacy_imports(__name__, __path__)
load_components()
load_solvers()
load_experiments()
