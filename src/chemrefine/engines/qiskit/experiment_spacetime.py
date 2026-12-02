"""Compatibility import for chemrefine.engines.qiskit.experiments.spacetime."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.experiments import spacetime

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.experiments.spacetime import *  # noqa: F403

sys.modules[__name__] = spacetime
