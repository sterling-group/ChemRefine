"""Compatibility import for :mod:`chemrefine.engines.qiskit.components.sampling`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.components import sampling

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.components.sampling import *  # noqa: F403

sys.modules[__name__] = sampling
