"""Compatibility import for chemrefine.engines.qiskit.experiments.lattice."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.experiments import lattice

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.experiments.lattice import *  # noqa: F403

sys.modules[__name__] = lattice
