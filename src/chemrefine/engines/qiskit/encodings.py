"""Compatibility import for :mod:`chemrefine.engines.qiskit.components.encodings`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.components import encodings

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.components.encodings import *  # noqa: F403

sys.modules[__name__] = encodings
