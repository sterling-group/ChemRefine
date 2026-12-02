"""Compatibility imports for :mod:`chemrefine.engines.qiskit.context`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit import context as _implementation

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.context import *  # noqa: F403

sys.modules[__name__] = _implementation
