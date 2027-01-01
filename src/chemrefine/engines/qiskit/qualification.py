"""A pinned molecule and three exact encodings. No provider, credentials or QPU."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from chemrefine.engines.qiskit.integrals import ElectronicStructureData
from chemrefine.errors import ConfigError

# PySCF direct_spin0 FCI for the archived Coulomb integrals, 0.735 Å, (1,1).
FIXTURE = "b7bb1e8505e2d276b030198e784731a9312ebe339f1fb3a86db50584cc00e515"
REFERENCE = {
    mapper: ("H₂ · exact / " + mapper.replace("_", " "), "Eh", -1.137306035753399, 1e-8)
    for mapper in ("jordan_wigner", "parity", "bravyi_kitaev")
}


def measure() -> dict[str, float]:
    """Solve the same two-electron singlet with each mapper using the public solver."""
    from chemrefine.engines.qiskit.api import prepare_problem, solve_exact

    raw = Path(__file__).with_name("h2_integrals.json").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != FIXTURE:
        raise ConfigError("The reference integral archive changed.")
    prepared = prepare_problem(ElectronicStructureData(**json.loads(raw)))
    return {
        mapper: solve_exact(prepared, options={"cores": 1, "mapper": mapper}).energy_hartree
        for mapper in REFERENCE
    }


def check_worker() -> dict[str, float]:
    """Measure in the selected local Qiskit environment and check its response."""
    import math
    import subprocess

    from chemrefine.engines import _provision
    from chemrefine.engines.qiskit.engine import QiskitEngine

    requirement = QiskitEngine().backend_requirement(None)
    _provision.require_backend(requirement)
    program = (
        f"import json\nfrom {QiskitEngine.qualification_module} import measure\n"
        "print(json.dumps(measure(), allow_nan=False))"
    )
    try:
        result = subprocess.run(  # noqa: S603 - fixed local qualification, no user code
            [_provision.resolve_launcher(requirement), "-P", "-c", program],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=120,
            check=True,
        )
        data = json.loads(result.stdout)
        if (
            not isinstance(data, dict)
            or data.keys() != REFERENCE.keys()
            or not all(type(x) is float and math.isfinite(x) for x in data.values())
        ):
            raise ValueError
        return data
    except (OSError, subprocess.SubprocessError, ValueError):
        raise ConfigError(
            "Local Qiskit qualification failed. Check the worker and H₂ fixture."
        ) from None
