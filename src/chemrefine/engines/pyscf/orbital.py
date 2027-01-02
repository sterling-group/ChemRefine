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


def transition_pairs(matrix: Any) -> Row:
    """Factor a real occupied-by-virtual transition in orthonormal MO coordinates."""
    import numpy as np

    if np.iscomplexobj(matrix):
        raise Refusal("Only real transition coefficients are supported.")
    x = np.asarray(matrix, dtype=float)
    if x.ndim != 2 or not 0 < min(x.shape) <= max(x.shape) <= 240 or not np.isfinite(x).all():
        raise Refusal("Use a finite, nonempty occupied-by-virtual transition matrix.")
    norm = float(np.linalg.norm(x))
    if not math.isfinite(norm) or norm < 1e-12:
        raise Refusal("The transition amplitude norm is too small to resolve.")
    left, singular, right = np.linalg.svd(x / norm, full_matrices=False)
    indices = np.flatnonzero(singular > 1e-10)
    pairs = []
    for i in indices:
        # Resolve the arbitrary simultaneous sign. Repeated singular values
        # identify a paired subspace and still permit joint rotations.
        anchor = left[np.argmax(abs(left[:, i])), i]
        phase = 1 if anchor >= 0 else -1
        pairs.append(
            {
                "weight": float(singular[i] ** 2),
                "hole": (phase * left[:, i]).tolist(),
                "particle": (phase * right[i]).tolist(),
                "degenerate": int(np.count_nonzero(abs(singular - singular[i]) < 1e-8)) > 1,
            }
        )
    return {"norm": norm, "pairs": pairs, "matrix": x.tolist()}


def _lab_fields(mf: Any, lab: Row, ev: float) -> Row:
    """Evaluate fields together so all orbitals, densities and maps share one grid."""
    import base64

    import numpy as np

    cubegen = importlib.import_module("pyscf.tools.cubegen")
    mol = mf.mol
    n = lab["grid"]
    depth = lab["depth"]
    grid = cubegen.Cube(mol, n, n, n, resolution=None, margin=4.0)
    coords = grid.get_coords()
    data = (mf.mo_energy, mf.mo_occ, mf.mo_coeff)
    blocks = zip(("alpha", "beta"), *data, strict=True) if mol.spin else [("restricted", *data)]
    lines = ["index,occupation,energy_ha,spin"]
    columns = {}
    for spin, energies, occupations, coeff in blocks:
        for i, (energy, number) in enumerate(zip(energies, occupations, strict=True)):
            if number not in (0, 1 if mol.spin else 2) or not math.isfinite(energy):
                raise Refusal("Expected finite MO energies and integer occupations.")
            lines.append(f"{i},{int(number)},{float(energy)!r},{spin}")
        occ = np.flatnonzero(occupations > 0)
        virt = np.flatnonzero(occupations == 0)
        if len(occ) and len(virt) and max(energies[occ]) > min(energies[virt]):
            raise Refusal("An empty orbital lies below an occupied one.")
        for i in [*occ[-depth:], *virt[:depth]]:
            columns[f"{spin}-{i}"] = coeff[:, i]
    transition = None
    if lab["root"]:
        td = importlib.import_module("pyscf.tdscf").TDA(mf)
        td.singlet = True
        td.nstates = lab["root"]
        td.max_cycle = 64
        td.conv_tol = 1e-6
        td.kernel()
        root = lab["root"] - 1
        if (
            len(td.e) <= root
            or not np.all(td.converged[: root + 1])
            or not np.isfinite(td.e[: root + 1]).all()
            or min(td.e[: root + 1]) <= 0
        ):
            raise Refusal("Requested singlet root did not converge at positive energy.")
        transition = transition_pairs(td.xy[root][0])
        transition.update(root=root + 1, energy_ev=float(td.e[root]) * ev)
        occupied = mf.mo_coeff[:, mf.mo_occ > 0]
        virtual = mf.mo_coeff[:, mf.mo_occ == 0]
        for i, pair in enumerate(transition["pairs"][:3]):
            columns[f"hole-{i}"] = occupied @ pair["hole"]
            columns[f"particle-{i}"] = virtual @ pair["particle"]
    dm = mf.make_rdm1()
    total = dm[0] + dm[1] if mol.spin else dm
    spin_dm = dm[0] - dm[1] if mol.spin else None
    fields = {key: np.empty(len(coords), dtype="<f4") for key in columns}
    fields["density"] = np.empty(len(coords), dtype="<f4")
    if spin_dm is not None:
        fields["spin"] = np.empty(len(coords), dtype="<f4")
    # Limit peak memory to a small AO batch. Never form V(r) for every AO
    # pair and every grid point in the same array.
    weights = np.column_stack(list(columns.values()))
    for start in range(0, len(coords), 4096):
        block = slice(start, start + 4096)
        ao = mol.eval_gto("GTOval", coords[block])
        values = ao @ weights
        for j, key in enumerate(columns):
            fields[key][block] = values[:, j]
        fields["density"][block] = np.einsum("ij,ij->i", ao @ total, ao).clip(min=0)
        if spin_dm is not None:
            fields["spin"][block] = np.einsum("ij,ij->i", ao @ spin_dm, ao)
    if lab["potential"]:
        fields["potential"] = cubegen.mep(
            mol, "potential.cube", total, nx=n, ny=n, nz=n, margin=4.0, resolution=None
        )
    if any(not np.isfinite(a).all() for a in fields.values()):
        raise Refusal("Nonfinite field values. Try a different grid or disable the potential.")
    return {
        "table": "\n".join(lines) + "\n",
        "origin_bohr": grid.boxorig.tolist(),
        "spacing_bohr": (np.diag(grid.box) / (n - 1)).tolist(),
        "fields": {
            k: base64.b64encode(a.astype("<f4", copy=False).tobytes()).decode("ascii")
            for k, a in fields.items()
        },
        "transition": transition,
        "s2": float(mf.spin_square()[0]) if mol.spin else 0.0,
    }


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
    if lab := spec.get("lab"):
        if lab["root"] and (mol.spin or lab["root"] > mol.nelec[0] * (n - mol.nelec[0])):
            raise Refusal("Use a closed-shell singlet and a root within the excitation space.")
        if lab["potential"] and n > 120:
            raise Refusal("Use at most 120 basis functions for potential maps, or disable the map.")
        meta.update(lab)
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
    if lab:
        result.update(_lab_fields(mf, lab, ev))
    elif not scan:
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
