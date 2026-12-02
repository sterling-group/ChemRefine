"""Compatibility import for :mod:`chemrefine.engines.qiskit.solvers.determinants`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.solvers import determinants

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.solvers.determinants import *  # noqa: F403

sys.modules[__name__] = determinants
