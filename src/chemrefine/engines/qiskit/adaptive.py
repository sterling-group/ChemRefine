"""Compatibility import for :mod:`chemrefine.engines.qiskit.solvers.adaptive`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.solvers import adaptive

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.solvers.adaptive import *  # noqa: F403

sys.modules[__name__] = adaptive
