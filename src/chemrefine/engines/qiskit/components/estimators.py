"""Compatibility import for :mod:`chemrefine.engines.qiskit.components.primitives`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.components import primitives

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.components.primitives import *  # noqa: F403

sys.modules[__name__] = primitives
