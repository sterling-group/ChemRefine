"""Compatibility import for :mod:`chemrefine.engines.qiskit.components.runtime_options`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.components import runtime_options

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.components.runtime_options import *  # noqa: F403

sys.modules[__name__] = runtime_options
