"""Compatibility import for chemrefine.engines.qiskit.experiments.dynamics."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.experiments import dynamics

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.experiments.dynamics import *  # noqa: F403

sys.modules[__name__] = dynamics
