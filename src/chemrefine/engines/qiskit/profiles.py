"""Compatibility imports for :mod:`chemrefine.engines.qiskit.backend`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit import backend as _implementation

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.backend import *  # noqa: F403

sys.modules[__name__] = _implementation
