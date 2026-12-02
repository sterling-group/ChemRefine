"""Compatibility imports for :mod:`chemrefine.engines.qiskit.artifacts.qpy_validation`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.artifacts import qpy_validation as _implementation

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.artifacts.qpy_validation import *  # noqa: F403

sys.modules[__name__] = _implementation
