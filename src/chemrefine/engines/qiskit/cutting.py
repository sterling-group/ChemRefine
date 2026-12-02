"""Compatibility import for chemrefine.engines.qiskit.experiments.cutting."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.experiments import cutting

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.experiments.cutting import *  # noqa: F403

sys.modules[__name__] = cutting
