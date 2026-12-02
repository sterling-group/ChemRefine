"""Compatibility imports for :mod:`chemrefine.engines.qiskit.artifacts.circuit_io`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.artifacts import circuit_io as _implementation

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.artifacts.circuit_io import *  # noqa: F403

sys.modules[__name__] = _implementation
