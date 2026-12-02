"""Compatibility import for :mod:`chemrefine.engines.qiskit.components.journal`."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.components import journal

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.components.journal import *  # noqa: F403

sys.modules[__name__] = journal
