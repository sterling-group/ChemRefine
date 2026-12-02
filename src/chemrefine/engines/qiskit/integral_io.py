"""Compatibility imports for :mod:`chemrefine.engines.qiskit.integrals`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit import integrals as _implementation

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.integrals import *  # noqa: F403

sys.modules[__name__] = _implementation
