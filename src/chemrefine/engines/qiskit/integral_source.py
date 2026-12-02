"""Compatibility imports for :mod:`chemrefine.engines.qiskit.problem`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit import problem as _implementation

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.problem import *  # noqa: F403

sys.modules[__name__] = _implementation
