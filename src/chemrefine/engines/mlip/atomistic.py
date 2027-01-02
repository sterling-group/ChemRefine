"""Offline neutral molecular potential for dynamics, pinned by the local operator."""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

KIND = "neural"
Array = NDArray[np.float64]
Row = dict[str, Any]


def command() -> tuple[str, ...]:
    """Never expose a checkpoint loader to paths from a request or portable project."""
    from chemrefine import io
    from chemrefine.engines import _provision
    from chemrefine.engines.mlip.engine import MlipEngine
    from chemrefine.errors import ConfigError

    path = Path(os.environ.get("CHEMREFINE_ATOMISTIC_MODEL", ""))
    sha = os.environ.get("CHEMREFINE_ATOMISTIC_SHA256", "").lower()
    if not path.is_absolute() or not re.fullmatch("[a-f0-9]{64}", sha) or not io.file_there(path):
        raise ConfigError(
            "Configure a trusted local MACE-OFF checkpoint with CHEMREFINE_ATOMISTIC_MODEL "
            "and CHEMREFINE_ATOMISTIC_SHA256 before opening the desktop."
        )
    requirement = MlipEngine().backend_requirement({"task_name": "mace_off", "model_name": "small"})
    _provision.require_backend(requirement)
    return _provision.resolve_launcher(requirement), __file__, str(path), sha


def prepare(spec: Row, run: bool) -> tuple[Row, Callable[[Array], tuple[float, Array]]]:
    """Hash on review, then load only an identical private copy on an approved run."""
    from ase import Atoms

    source, sha = sys.argv[2:]
    with Path(source).open("rb") as stream:
        if not 0 < os.fstat(stream.fileno()).st_size <= 512 * 1024**2:
            raise ValueError("Unsupported checkpoint size.")
        content = stream.read(512 * 1024**2 + 1)
    if hashlib.sha256(content).hexdigest() != sha:
        raise ValueError("The model changed.")
    version = importlib.metadata.version("mace-torch")
    atoms = Atoms(spec["symbols"], positions=spec["positions"], pbc=False)
    if run:
        from mace.calculators import MACECalculator

        # The launcher has already created a private scratch directory. Avoid globbing a
        # user path or letting a missing filename fall back to a network release.
        from chemrefine import io

        target = Path.cwd() / "reviewed.model"
        with io.user_write(target), target.open("xb") as out:
            out.write(content)
        atoms.calc = MACECalculator(model_paths=str(target), device="cpu")

    def evaluate(x: Array) -> tuple[float, Array]:
        """ASE supplies eV and forces in eV per angstrom, with no sign change."""
        atoms.set_positions(x)
        return float(atoms.get_potential_energy()), np.asarray(atoms.get_forces(), dtype=float)

    return {"engine": "MACE-OFF (local)", "model_sha256": sha, "engine_version": version}, evaluate
