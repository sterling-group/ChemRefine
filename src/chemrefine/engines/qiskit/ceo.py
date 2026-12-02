"""Compatibility import for :mod:`chemrefine.engines.qiskit.solvers.ceo`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.solvers import ceo

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.solvers.ceo import *  # noqa: F403

sys.modules[__name__] = ceo
