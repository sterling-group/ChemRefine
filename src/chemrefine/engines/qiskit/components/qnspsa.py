"""Compatibility import for :mod:`chemrefine.engines.qiskit.components.optimizers`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.components import optimizers

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.components.optimizers import *  # noqa: F403

sys.modules[__name__] = optimizers
