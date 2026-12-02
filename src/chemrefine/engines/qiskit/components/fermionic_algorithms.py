"""Compatibility import for :mod:`chemrefine.engines.qiskit.solvers.ffsim_vqe`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.solvers import ffsim_vqe

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.solvers.ffsim_vqe import *  # noqa: F403

sys.modules[__name__] = ffsim_vqe
