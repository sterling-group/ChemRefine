"""Compatibility import for :mod:`chemrefine.engines.qiskit.solvers.ground_state`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.solvers import ground_state

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.solvers.ground_state import *  # noqa: F403

sys.modules[__name__] = ground_state
