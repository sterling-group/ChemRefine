"""Compatibility imports for :mod:`chemrefine.engines.qiskit.result`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit import result as _implementation

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.result import *  # noqa: F403

sys.modules[__name__] = _implementation
