"""Compatibility import for chemrefine.engines.qiskit.experiments.flow."""

import sys
from typing import TYPE_CHECKING

from chemrefine.engines.qiskit.experiments import flow

if TYPE_CHECKING:
    from chemrefine.engines.qiskit.experiments.flow import *  # noqa: F403

sys.modules[__name__] = flow
