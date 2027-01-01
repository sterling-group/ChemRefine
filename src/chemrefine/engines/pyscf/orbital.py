"""Bounded single-point frontier calculation for the desktop's private worker process."""

from __future__ import annotations

import importlib
import json
import math
import sys
from pathlib import Path
from typing import Any

Row = dict[str, Any]
_GRID = 80
CORES = 2
TIMEOUT_S = 90


class Refusal(ValueError):
    """Safe, static feedback to show when an input or SCF result is unsuitable."""


def launcher() -> str:
    """Use the registered CPU environment, without installing any dependencies."""
    from chemrefine.engines import _provision
    from chemrefine.engines.pyscf.engine import PyscfEngine

    requirement = PyscfEngine().backend_requirement({"gpu": False})
    _provision.require_backend(requirement)
    return _provision.resolve_launcher(requirement)


def _cube(mol: Any, column: Any, label: str, version: str) -> str:
    """Sample one signed coefficient column in the private process working directory."""
    cubegen = importlib.import_module("pyscf.tools.cubegen")
    path = Path("frontier.cube")
    field = cubegen.orbital(
        mol, str(path), column, nx=_GRID, ny=_GRID, nz=_GRID, margin=4.0, resolution=None
    )
    if not (math.isfinite(field.min()) and math.isfinite(field.max())):
        raise Refusal("The orbital grid contains nonfinite amplitudes.")
    # Replace the timestamp with the actual orbital identity and units.
    data = path.read_text(encoding="ascii").split("\n", 2)[2]
    return f"{label} (zero-based)\nPySCF {version} molecular orbital, coordinates in Bohr\n{data}"


def _frontiers(mf: Any, version: str, ev: float) -> Row:
    """Keep all levels in engine order, pairing each channel with its own two fields."""
    lines = ["index,occupation,energy_ha,spin"]
    channels = []
    data = (mf.mo_energy, mf.mo_occ, mf.mo_coeff)
    blocks = zip(("alpha", "beta"), *data, strict=True) if mf.mol.spin else [("restricted", *data)]
    for spin, energies, occupations, coefficients in blocks:
        filled: list[int] = []
        empty: list[int] = []
        for i, (energy, occ) in enumerate(zip(energies, occupations, strict=True)):
            if not math.isfinite(energy) or occ not in (0, 1 if mf.mol.spin else 2):
                raise Refusal("Expected finite energies and integer occupations.")
            lines.append(f"{i},{int(occ)},{float(energy)!r},{spin}")
            (filled if occ else empty).append(i)
        if not filled or not empty:
            continue
        h = max(filled, key=lambda i: (float(energies[i]) * ev, i))
        lumo = min(empty, key=lambda i: (float(energies[i]) * ev, i))
        eh, el = float(energies[h]), float(energies[lumo])
        if el < eh:
            raise Refusal("An empty level lies below an occupied one. Check the electronic state.")
        channels.append(
            {
                "spin": spin,
                "homo": h,
                "lumo": lumo,
                "homo_hartree": eh,
                "lumo_hartree": el,
                "gap_ev": (el - eh) * ev,
                "cubes": {
                    role: _cube(
                        mf.mol, coefficients[:, i], f"{spin} {role.upper()} MO {i}", version
                    )
                    for role, i in (("homo", h), ("lumo", lumo))
                },
            }
        )
    if not channels:
        raise Refusal("No spin channel has both occupied and vacant levels.")
    return {"table": "\n".join(lines) + "\n", "channels": channels}


def _frame(backend: Any, spec: Row, coords: list[Any], run: bool, ev: float) -> Row:
    """Start a fresh calculation for each geometry without transferring electronic states."""
    scan = "frames" in spec
    mol = backend.gto.M(
        atom=list(zip(spec["symbols"], coords, strict=True)),
        unit="Angstrom",
        basis=spec["basis"],
        charge=spec["charge"],
        spin=spec["multiplicity"] - 1,
        verbose=0,
        max_memory=1024,
    )
    n = mol.nao_nr()
    if scan and n > 120:
        raise Refusal("Use a smaller molecule or basis. A scan supports up to 120 basis functions.")
    if n > 240:
        raise Refusal(
            "Use a smaller basis or molecule. This preview supports up to 240 basis functions."
        )
    if max(mol.nelec) > n or (not scan and not any(0 < count < n for count in mol.nelec)):
        raise Refusal(
            "Choose a larger basis to get occupied and vacant orbitals in one spin channel."
        )
    meta = {
        "engine": "PySCF",
        "engine_version": backend.__version__,
        "atoms": mol.natm,
        "electrons": mol.nelectron,
        "ao_count": n,
        "cores": CORES,
        "timeout_s": TIMEOUT_S,
        "charge": mol.charge,
        "multiplicity": mol.spin + 1,
        "basis": spec["basis"],
        "method": spec["method"],
    }
    if not scan:
        meta["grid"] = _GRID
    if not run:
        return meta
    if spec["method"] == "PBE":
        dft = importlib.import_module("pyscf.dft")
        mf = dft.UKS(mol) if mol.spin else dft.RKS(mol)
        mf.xc = "PBE"
    else:
        mf = backend.scf.UHF(mol) if mol.spin else backend.scf.RHF(mol)
    mf.chkfile = None
    mf.max_cycle = 64
    mf.conv_tol = 1e-9
    energy = float(mf.kernel())
    if not mf.converged or not math.isfinite(energy):
        raise Refusal(
            "The calculation did not converge. Check the geometry, charge and multiplicity."
        )
    result = {**meta, "converged": True, "energy_hartree": energy}
    if not scan:
        result.update(_frontiers(mf, backend.__version__, ev))
    return result


def calculate(spec: Row, version: str | None, ev: float) -> Row:
    """Review the basis or solve all reviewed geometries within one worker time limit."""
    backend = importlib.import_module("pyscf")
    backend.lib.num_threads(CORES)
    if version is not None and version != backend.__version__:
        raise Refusal("The local engine changed. Review the calculation again.")
    if "frames" not in spec:
        return _frame(backend, spec, spec["positions"], version is not None, ev)
    frames = spec["frames"]
    if not 1 <= len(frames) <= 12:
        raise Refusal("A local scan supports up to 12 geometries.")
    # Atom order, elements and basis are fixed throughout the scan. Review only
    # the first basis, then solve all frames without computing any orbital grids.
    if version is None:
        return {**_frame(backend, spec, frames[0], False, ev), "frames": len(frames)}
    energies = []
    for i, coords in enumerate(frames, 1):
        try:
            info = _frame(backend, spec, coords, True, ev)
        except Refusal as exc:
            raise Refusal(f"Geometry {i} of {len(frames)}. {exc}") from None
        energies.append(info["energy_hartree"])
    return {"energy_hartree": energies, "converged": True}


def main() -> None:
    """Use a single JSON envelope in both directions, excluding engine logs."""
    payload = json.load(sys.stdin)
    try:
        response = calculate(payload["spec"], payload["version"], payload["ev"])
    except Refusal as exc:
        response = {"error": str(exc)}
    print(json.dumps(response, allow_nan=False))


if __name__ == "__main__":
    main()
