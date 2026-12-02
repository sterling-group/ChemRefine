"""Compatibility import for :mod:`chemrefine.engines.qiskit.components.mappers`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.components import mappers

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.components.mappers import *  # noqa: F403

sys.modules[__name__] = mappers
