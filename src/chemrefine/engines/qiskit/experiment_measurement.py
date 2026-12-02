"""Compatibility import for chemrefine.engines.qiskit.experiments.measurement."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.experiments import measurement

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.experiments.measurement import *  # noqa: F403

sys.modules[__name__] = measurement
