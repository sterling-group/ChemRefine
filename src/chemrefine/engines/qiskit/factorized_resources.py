"""Compatibility import for chemrefine.engines.qiskit.experiments.factorized_resources."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.experiments import factorized_resources

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.experiments.factorized_resources import *  # noqa: F403

sys.modules[__name__] = factorized_resources
