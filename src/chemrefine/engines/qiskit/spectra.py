"""Compatibility import for :mod:`chemrefine.engines.qiskit.solvers.spectral_math`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.solvers import spectral_math

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.solvers.spectral_math import *  # noqa: F403

sys.modules[__name__] = spectral_math
