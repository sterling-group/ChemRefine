"""Compatibility import for :mod:`chemrefine.engines.qiskit.solvers.spectra`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.solvers import spectra

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.solvers.spectra import *  # noqa: F403

sys.modules[__name__] = spectra
