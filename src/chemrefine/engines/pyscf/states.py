"""Isolated spin-state and broken-symmetry calculations on a reviewed local geometry.

The script can run in a managed CPU environment without an installed ChemRefine.
Only the launcher's host-side routine imports the package.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import math
import os
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

CORES = 2
TIMEOUT_S = 1800
MAX_AO = 1200
SCF_TOL = 1e-9
SCF_CYCLES = 100
FORCE_TOL = 0.02
# Keep these with the isolated worker. Tests compare them to chemrefine.quantities.
_EV = 27.211386245988
_BOHR = 0.529177210903
MAX_STEP = 0.20
STABILITY_RESTARTS = 2
Row = dict[str, Any]
Array = NDArray[np.float64]
Emit = Callable[[Row], None]


class Refusal(ValueError):
    """A fixed message suitable for display in the desktop without exposing local paths."""


def launcher() -> str:
    """Use the existing CPU orbital launcher. No installation, shell or external service."""
    from chemrefine.engines.pyscf import orbital

    return orbital.launcher()


def _schedule(spec: Row) -> list[tuple[int, list[int]]]:
    """Keep input order and distinguish the spin projection from a spin eigenstate."""
    if spec["mode"] == "states":
        mult = spec["multiplicities"]
        if not 1 <= len(mult) <= 8 or len(set(mult)) != len(mult):
            raise Refusal("Select one to eight different multiplicities.")
        if spec["relax"] and (
            len(set(spec["frozen"])) >= len(spec["symbols"]) or not 1 <= spec["max_steps"] <= 100
        ):
            raise Refusal("Leave an atom free and choose 1 to 100 steps for relaxation.")
        return [(m, []) for m in mult]
    sites, spins, patterns = spec["centers"], spec["spins"], spec["patterns"]
    if (
        spec["mode"] != "exchange"
        or spec["relax"]
        or len(set(sites)) != len(spins)
        or len(sites) != len(spins)
        or not 2 <= len(spins) <= 4
        or not all(0 <= i < len(spec["symbols"]) for i in sites)
        or not all(1 <= s <= 6 for s in spins)
        or sum(spins) > 20
        or not 1 <= len(patterns) <= 8
        or patterns[0] != [1] * len(sites)
    ):
        raise Refusal("Use a fixed geometry and start with the aligned high-spin reference.")
    rows = []
    for pattern in patterns:
        if len(pattern) != len(spins) or not all(n in (-1, 1) for n in pattern):
            raise Refusal("Specify one positive or negative sign per magnetic center.")
        projection = sum(p * s for p, s in zip(pattern, spins, strict=True))
        if projection < 0:
            raise Refusal("Choose patterns with nonnegative total spin projection.")
        rows.append((1 + projection, pattern))
    return rows


def _model(backend: Any, spec: Row, positions: Array, multiplicity: int) -> Any:
    """Construct a molecule, refusing missing orbital bases or required core potentials."""
    basis = spec["basis"]
    if (
        basis not in {"STO-3G", "def2-SVP", "def2-TZVP"}
        or spec["method"] not in {"HF", "PBE", "PBE0", "B3LYP"}
        or not 1 <= len(spec["symbols"]) <= 120
        or not 1 <= multiplicity <= 21
        or not np.isfinite(positions).all()
    ):
        raise Refusal(
            "Use a supported basis, method, multiplicity and geometry of up to 120 atoms."
        )
    ecp = {}
    for symbol in sorted(set(spec["symbols"])):
        number = backend.gto.charge(symbol)
        if number > 36:
            if basis == "STO-3G" or 58 <= number <= 71 or number > 86:
                raise Refusal("Use a supported def2 basis for heavy atoms. Ce-Lu are unavailable.")
            if not backend.gto.basis.load_ecp(basis, symbol):
                raise Refusal("The matching def2 effective core potential is missing.")
            ecp[symbol] = basis
    mol = backend.gto.M(
        atom=list(zip(spec["symbols"], positions.tolist(), strict=True)),
        basis=basis,
        ecp=ecp,
        charge=spec["charge"],
        spin=multiplicity - 1,
        unit="Angstrom",
        verbose=0,
        max_memory=2048,
    )
    if any(mol.atom_nelec_core(i) <= 0 for i, s in enumerate(spec["symbols"]) if s in ecp):
        raise Refusal("Required effective core potentials were not applied.")
    if mol.nao_nr() > MAX_AO:
        raise Refusal("Use a smaller basis or molecule. The local limit is 1,200 basis functions.")
    if min(mol.nelec) < 0 or max(mol.nelec) > mol.nao_nr() or mol.nelectron < 1:
        raise Refusal("Check the electron count, multiplicity and available basis functions.")
    return mol


def _restart_limit(spec: Row) -> int:
    """Only fixed geometries can follow rotated orbitals without a new force check."""
    return STABILITY_RESTARTS if spec["stability"] and not spec["relax"] else 0


def _metadata(backend: Any, spec: Row, mol: Any) -> Row:
    """Record solver conventions and distinguish physical from explicit electrons."""
    cores = {s: int(mol.atom_nelec_core(i)) for i, s in enumerate(spec["symbols"])}
    return {
        "engine": "PySCF",
        "engine_version": backend.__version__,
        "atoms": mol.natm,
        "electrons": mol.nelectron,
        "total_electrons": sum(backend.gto.charge(s) for s in spec["symbols"]) - spec["charge"],
        "ecp": [{"symbol": s, "core_electrons": n} for s, n in cores.items() if n],
        "cores": CORES,
        "timeout_s": TIMEOUT_S,
        "ao_count": mol.nao_nr(),
        "charge": spec["charge"],
        "method": spec["method"],
        "basis": spec["basis"],
        "scf_tolerance": SCF_TOL,
        "max_cycles": SCF_CYCLES,
        "fmax_tolerance": FORCE_TOL,
        "max_atom_step": MAX_STEP,
        "max_stability_restarts": _restart_limit(spec),
        "grid_level": None if spec["method"] == "HF" else 3,
    }


def _spin_flip(high: Any, spec: Row, pattern: list[int]) -> Array:
    """Reverse a subset of the corresponding alpha-only occupied subspace.

    The null space of the beta-to-alpha occupied overlap avoids flipping paired
    orbitals. Diagonalize the spin-center projector in that subspace using
    symmetric orthogonalization and transfer the most localized orbitals. The
    resulting determinant has the requested alpha and beta electron counts.
    """
    overlap = high.get_ovlp()
    alpha, beta = [c[:, occ > 0] for c, occ in zip(high.mo_coeff, high.mo_occ, strict=True)]
    active_count = alpha.shape[1] - beta.shape[1]
    if active_count != sum(spec["spins"]):
        raise Refusal("High-spin occupations do not match the requested site spins.")
    u, _, _ = np.linalg.svd(alpha.T @ overlap @ beta, full_matrices=True)
    unpaired = alpha @ u[:, -active_count:]
    weights, axes = np.linalg.eigh(overlap)
    if weights.min() <= 1e-10:
        raise Refusal("The basis overlap is too ill-conditioned for a localized spin flip.")
    lowdin = (axes * np.sqrt(weights)) @ (axes.T @ unpaired)
    slices = high.mol.aoslice_by_atom()
    fragment = np.zeros(overlap.shape[0], dtype=bool)
    count = 0
    for site, spin, sign in zip(spec["centers"], spec["spins"], pattern, strict=True):
        if sign < 0:
            fragment[slice(*slices[site, 2:])] = True
            count += spin
    if not count:
        raise Refusal("The high-spin reference must appear only once.")
    projected = lowdin[fragment]
    _, eigvec = np.linalg.eigh(projected.T @ projected)
    selected = unpaired @ eigvec[:, -count:]
    density = np.array(high.make_rdm1(), copy=True, dtype=float)
    transfer = selected @ selected.T
    density[0] -= transfer
    density[1] += transfer
    return density


def _driver(backend: Any, mol: Any, method: str, unrestricted: bool) -> Any:
    """Create a CPU-only mean-field model with fixed SCF and quadrature settings."""
    if method == "HF":
        mf = backend.scf.UHF(mol) if unrestricted else backend.scf.RHF(mol)
    else:
        dft = importlib.import_module("pyscf.dft")
        mf = dft.UKS(mol) if unrestricted else dft.RKS(mol)
        mf.xc = method
        mf.grids.level = 3
    mf.verbose = 0
    mf.max_cycle = SCF_CYCLES
    mf.conv_tol = SCF_TOL
    mf.chkfile = None
    return mf


def _populations(mf: Any, unrestricted: bool) -> list[float]:
    """Return atom-resolved Mulliken spin populations in input order."""
    if not unrestricted:
        return [0.0] * mf.mol.natm
    da, db = mf.make_rdm1()
    local = np.einsum("ij,ji->i", da - db, mf.get_ovlp())
    values = [float(local[i:j].sum()) for _, _, i, j in mf.mol.aoslice_by_atom()]
    if not math.isclose(sum(values), mf.mol.spin, abs_tol=1e-5):
        raise Refusal("Spin populations were inconsistent with the requested projection.")
    return values


def _stability(mf: Any) -> tuple[bool | None, Any]:
    """Test internal orbital rotations only. An unavailable check is never a pass."""
    try:
        rotation, _, status, _ = mf.stability(internal=True, external=False, return_status=True)
    except Exception:
        return None, None
    return (bool(status) if isinstance(status, (bool, np.bool_)) else None), rotation


def _rotated_density(mf: Any, rotation: Any, unrestricted: bool) -> Array:
    """Use the proposed orbitals at the original occupations, checking each spin trace."""
    density = np.asarray(mf.make_rdm1(rotation, mf.mo_occ))
    if np.iscomplexobj(density):
        raise Refusal("The internal rotation must preserve a real density.")
    density = np.asarray(density, dtype=float)
    electrons = np.atleast_1d(np.einsum("...ij,ji->...", density, mf.get_ovlp()))
    target = np.asarray(mf.mol.nelec if unrestricted else [mf.mol.nelectron])
    if (
        density.ndim != (3 if unrestricted else 2)
        or electrons.shape != target.shape
        or not np.allclose(electrons, target, rtol=0, atol=1e-6)
        or not np.isfinite(density).all()
    ):
        raise Refusal("The proposed rotation changed the occupation or spin counts.")
    return density


def _table(mf: Any, unrestricted: bool) -> str:
    """Return final orbital energies and occupations for the desktop level diagram."""
    data = (mf.mo_energy, mf.mo_occ)
    blocks = zip(("alpha", "beta"), *data, strict=True) if unrestricted else [("restricted", *data)]
    lines = ["index,occupation,energy_ha,spin"]
    for spin, energy, occ in blocks:
        for i, (e, n) in enumerate(zip(energy, occ, strict=True)):
            if not math.isfinite(e) or not math.isfinite(n):
                raise Refusal("Orbital levels were not finite.")
            lines.append(f"{i},{float(n):g},{float(e)!r},{spin}")
    return "\n".join(lines) + "\n"


def _clear_step(xyz: Array, displacement: Array) -> bool:
    """Keep all pairs apart throughout a trial move, including between its endpoints."""
    i, j = np.triu_indices(len(xyz), 1)
    pair = xyz[i] - xyz[j]
    shift = displacement[i] - displacement[j]
    scale = np.einsum("ij,ij->i", shift, shift)
    along = -np.einsum("ij,ij->i", pair, shift)
    t = np.divide(along, scale, out=np.zeros_like(along), where=scale > 0).clip(0.0, 1.0)
    nearest = pair + t[:, None] * shift
    return bool(np.all(np.linalg.norm(nearest, axis=1) >= 0.30))


def _solve(
    backend: Any,
    spec: Row,
    multiplicity: int,
    pattern: list[int],
    high: Any,
    index: int,
    emit: Emit,
    row: Row,
) -> Any:
    """Solve a fixed state or optimize free coordinates, recording only accepted steps."""
    start = np.asarray(spec["positions"], dtype=float)
    moving = np.ones(len(start), dtype=bool)
    moving[spec["frozen"]] = False
    unrestricted = bool(pattern) or multiplicity != 1
    path = row["trajectory"]
    seed = None
    if index and pattern:
        if high is None:
            raise Refusal("No converged high-spin reference is available for the spin flip.")
        seed = _spin_flip(high, spec, pattern)

    previous: Any = None
    step = 0

    def progress(phase: str, **extra: Any) -> None:
        emit({"event": "progress", "index": index, "step": step, "phase": phase, **extra})

    def evaluate(xyz: Array) -> tuple[Any, Row, Array]:
        mol = _model(backend, spec, xyz, multiplicity)
        mf = _driver(backend, mol, spec["method"], unrestricted)
        progress("SCF")
        guess = seed
        if previous is not None:
            guess = backend.scf.addons.project_dm_nr2nr(previous.mol, previous.make_rdm1(), mol)
        last_update = time.monotonic()

        def cycle(values: Row) -> None:
            nonlocal last_update
            now = time.monotonic()
            if now - last_update >= 2 and math.isfinite(values["e_tot"]):
                progress(f"SCF cycle {values['cycle'] + 1}", energy=float(values["e_tot"]))
                last_update = now

        mf.callback = cycle
        energy = float(mf.kernel(dm0=guess))
        if not mf.converged or not math.isfinite(energy):
            raise Refusal("SCF did not converge to a finite energy.")
        point = {"positions": xyz.tolist(), "energy": energy}
        if not spec["relax"]:
            return mf, point, np.empty(0)
        progress("Gradient", energy=energy)
        grad = mf.nuc_grad_method()
        if spec["method"] != "HF":
            grad.grid_response = True
        gradient = np.asarray(grad.kernel(), dtype=float) * (_EV / _BOHR)
        if gradient.shape != xyz.shape or not np.isfinite(gradient).all():
            raise Refusal("The analytic gradient was not finite.")
        point["fmax"] = float(np.max(np.linalg.norm(gradient[moving], axis=1)))
        return mf, point, gradient[moving].ravel()

    xyz = start
    mf, latest, gradient = evaluate(xyz)
    if spec["relax"]:
        # Inverse BFGS in Cartesian angstroms. Keep the search direction intact
        # when capping the largest per-atom displacement, including line searches.
        inv = importlib.import_module("scipy.optimize").BFGS(init_scale=1.0)
        inv.initialize(gradient.size, "inv_hess")
        while True:
            step = len(path)
            path.append(latest)
            progress("Geometry", energy=latest["energy"], fmax=latest["fmax"])
            if latest["fmax"] <= FORCE_TOL:
                break
            if step >= spec["max_steps"]:
                raise Refusal(
                    "The geometry did not meet the force tolerance. Check the accepted steps."
                )
            previous = mf
            # Scaling gradients by 10 eV/Å² sets the initial inverse force constant.
            direction = -inv.dot(gradient / 10)
            length = np.linalg.norm(direction.reshape(-1, 3), axis=1).max()
            slope = float(direction @ gradient)
            if not math.isfinite(slope) or slope >= 0:
                raise Refusal("Could not find a downhill geometry step.")
            scale = min(1.0, MAX_STEP / length)
            displacement = np.zeros_like(xyz)
            for retry in range(12):
                factor = scale * 0.5**retry
                displacement[moving] = (factor * direction).reshape(-1, 3)
                if not _clear_step(xyz, displacement):
                    continue
                candidate = xyz + displacement
                trial, state, g = evaluate(candidate)
                if (state["energy"] - latest["energy"]) * _EV <= 1e-4 * factor * slope:
                    if np.any(g != gradient):
                        inv.update(factor * direction, (g - gradient) / 10)
                    mf, latest, gradient, xyz = trial, state, g, candidate
                    break
            else:
                raise Refusal(
                    "No valid energy-lowering geometry step. Check the starting structure."
                )
    stable = None
    if spec["stability"]:
        if not spec["relax"]:
            row["initial_energy"] = latest["energy"]
        while True:
            progress("Internal stability")
            stable, rotation = _stability(mf)
            if stable is not False or row["restarts"] >= _restart_limit(spec):
                break
            if rotation is None:
                row["restart_note"] = "The instability yielded no orbital rotation."
                break
            try:
                seed = _rotated_density(mf, rotation, unrestricted)
            except Exception:
                row["restart_note"] = "The proposed rotation did not yield a valid spin density."
                break
            try:
                row["restarts"] += 1
                progress(f"Following instability {row['restarts']}")
                candidate_mf, candidate_step, _ = evaluate(xyz)
            except Exception:
                row["restart_note"] = "The rotated SCF failed. The unstable solution was retained."
                break
            if candidate_step["energy"] >= latest["energy"] - SCF_TOL:
                row["restart_note"] = (
                    "The rotation did not reach a lower energy. The unstable solution was retained."
                )
                break
            mf, latest = candidate_mf, candidate_step
    s2 = float(mf.spin_square()[0])
    if not math.isfinite(s2):
        raise Refusal("The spin expectation was not finite.")
    row.update(
        **latest,
        converged=True,
        s2=s2,
        populations=_populations(mf, unrestricted),
        stable=stable,
        table=None if pattern else _table(mf, unrestricted),
    )
    progress("Complete", energy=latest["energy"])
    return mf


def calculate(spec: Row, version: str | None, emit: Emit) -> Row:
    """Review inputs without solving, or run all requested independent attempts."""
    backend = importlib.import_module("pyscf")
    backend.lib.num_threads(CORES)
    if version is not None and version != backend.__version__:
        raise Refusal("The local engine changed. Review this calculation again.")
    scheduled = _schedule(spec)
    # The largest projection exercises the highest occupation and checks basis capacity.
    mol = _model(
        backend, spec, np.asarray(spec["positions"], dtype=float), max(m for m, _ in scheduled)
    )
    if any((m - 1 - mol.nelectron) % 2 for m, _ in scheduled):
        raise Refusal("Multiplicity conflicts with the electron count.")
    meta = _metadata(backend, spec, mol)
    if version is None:
        return meta
    rows = []
    high = None
    for index, (multiplicity, pattern) in enumerate(scheduled):
        row: Row = {
            "multiplicity": multiplicity,
            "pattern": pattern,
            "converged": False,
            "energy": None,
            "s2": None,
            "populations": [],
            "positions": spec["positions"],
            "stable": None,
            "restarts": 0,
            "initial_energy": None,
            "restart_note": "",
            "trajectory": [],
            "error": "",
            "fmax": None,
            "table": None,
        }
        try:
            mf = _solve(backend, spec, multiplicity, pattern, high, index, emit, row)
            if pattern and index == 0:
                high = mf
        except Exception as exc:
            row["error"] = (
                str(exc)
                if isinstance(exc, Refusal)
                else "The electronic solver failed on this state."
            )
            emit(
                {
                    "event": "progress",
                    "index": index,
                    "step": len(row["trajectory"]),
                    "phase": "Failed",
                }
            )
        rows.append(row)
    return {**meta, "rows": rows}


def _watch(parent: int) -> None:
    """Exit only this isolated process when the launching desktop has gone away."""
    while os.getppid() == parent:
        time.sleep(0.5)
    os._exit(1)


def main() -> None:
    """Use newline-delimited JSON frames, suppressing backend prints on the protocol channel."""
    pid = os.getenv("CHEMREFINE_DESKTOP_PARENT")
    if pid:
        threading.Thread(target=_watch, args=(int(pid),), daemon=True).start()
    stream = sys.stdout

    def emit(data: Row) -> None:
        print(json.dumps(data, allow_nan=False, separators=(",", ":")), file=stream, flush=True)

    try:
        with contextlib.redirect_stdout(sys.stderr):
            req = json.load(sys.stdin)
            result = calculate(req["spec"], req["version"], emit)
        emit({"event": "result", "result": result})
    except Exception as exc:
        error = (
            str(exc)
            if isinstance(exc, Refusal)
            else "Check the geometry, spin, element and basis support in the local engine."
        )
        emit({"event": "error", "error": error})


if __name__ == "__main__":
    main()
