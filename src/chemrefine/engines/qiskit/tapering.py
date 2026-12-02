"""Compatibility import for :mod:`chemrefine.engines.qiskit.components.tapering`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.components import tapering

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.components.tapering import *  # noqa: F403

sys.modules[__name__] = tapering
