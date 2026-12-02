"""Compatibility import for :mod:`chemrefine.engines.qiskit.components.runtime`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.components import runtime

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.components.runtime import *  # noqa: F403

sys.modules[__name__] = runtime
