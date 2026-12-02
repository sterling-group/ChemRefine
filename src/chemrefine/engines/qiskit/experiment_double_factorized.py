"""Compatibility import for chemrefine.engines.qiskit.experiments.double_factorized."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.experiments import double_factorized

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.experiments.double_factorized import *  # noqa: F403

sys.modules[__name__] = double_factorized
