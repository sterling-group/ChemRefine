"""Compatibility import for chemrefine.engines.qiskit.experiments.measurement_validation."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.experiments import measurement_validation

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.experiments.measurement_validation import *  # noqa: F403

sys.modules[__name__] = measurement_validation
