"""Compatibility import for :mod:`chemrefine.engines.qiskit.solvers.sqdrift`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.solvers import sqdrift

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.solvers.sqdrift import *  # noqa: F403

sys.modules[__name__] = sqdrift
