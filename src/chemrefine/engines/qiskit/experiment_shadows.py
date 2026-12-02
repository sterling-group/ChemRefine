"""Compatibility import for chemrefine.engines.qiskit.experiments.shadows."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.experiments import shadows

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.experiments.shadows import *  # noqa: F403

sys.modules[__name__] = shadows
