"""Compatibility imports for :mod:`chemrefine.engines.qiskit.artifacts.bundles`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.artifacts import bundles as _implementation

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.artifacts.bundles import *  # noqa: F403

sys.modules[__name__] = _implementation
