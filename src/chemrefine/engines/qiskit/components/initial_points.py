"""Compatibility import for :mod:`chemrefine.engines.qiskit.components.initialization`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.components import initialization

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.components.initialization import *  # noqa: F403

sys.modules[__name__] = initialization
