"""Compatibility import for chemrefine.engines.qiskit.experiments.resources."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.experiments import resources

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.experiments.resources import *  # noqa: F403

sys.modules[__name__] = resources
