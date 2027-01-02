"""Small isolated CPU calculations for the transition-metal workspace.

This module also runs as a script in the engine environment. Only launcher()
imports the host package. Coordinates use Å, energies Eh and gradients Eh/Å.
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
from scipy.optimize import minimize
from scipy.spatial.distance import pdist

Row = dict[str, Any]
Array = NDArray[np.float64]
Emit = Callable[[Row], None]
Pair = Callable[[Array], list[Row]]
_BOHR = 0.529177210903
_MAX_POINTS = 96
_MAX_STEPS = 48


class Refusal(ValueError):
    """A fixed user-facing diagnostic without paths or engine log messages."""


def launcher() -> str:
    """Reuse the registered orbital environment without installing anything."""
    from chemrefine.engines.pyscf import orbital

    return orbital.launcher()


def _molecule(engine: Any, spec: Row, state: Row) -> Any:
    """Check electron count, all-electron basis capacity and Cartesian separations."""
    xyz = np.asarray(state["positions"], dtype=float)
    n = len(state["symbols"])
    if (
        not 1 <= n <= 48
        or xyz.shape != (n, 3)
        or not np.isfinite(xyz).all()
        or (n > 1 and (pdist(xyz).min() <= 0.30 or pdist(xyz).max() > 40))
        or not 1 <= state["multiplicity"] <= 15
        or abs(state["charge"]) > 12
        or not all(1 <= engine.gto.charge(s) <= 36 for s in state["symbols"])
    ):
        raise Refusal("Check H-Kr geometry, spin, charge and atom separations.")
    mol = engine.gto.M(
        atom=list(zip(state["symbols"], xyz.tolist(), strict=True)),
        basis=spec["basis"],
        charge=state["charge"],
        spin=state["multiplicity"] - 1,
        unit="Angstrom",
        verbose=0,
        max_memory=1536,
    )
    if (
        mol.nelectron < 1
        or min(mol.nelec) < 0
        or max(mol.nelec) > mol.nao_nr()
        or mol.nao_nr() > 220
    ):
        raise Refusal("Check spin, electron count and the limit of 220 basis functions.")
    return mol


def _solve(engine: Any, spec: Row, state: Row) -> tuple[Any, Row]:
    """Use RHF/ROHF or RKS/UKS, withholding incomplete or contaminated states."""
    mol = _molecule(engine, spec, state)
    if spec["method"] == "HF":
        mf = engine.scf.ROHF(mol) if mol.spin else engine.scf.RHF(mol)
    else:
        dft = importlib.import_module("pyscf.dft")
        mf = dft.UKS(mol) if mol.spin else dft.RKS(mol)
        mf.xc = spec["method"]
        mf.grids.level = 3
    mf.conv_tol = 1e-10
    mf.max_cycle = 100
    mf.chkfile = None
    energy = float(mf.kernel())
    if not mf.converged or not math.isfinite(energy):
        raise Refusal("SCF failed. Review charge, spin, geometry and basis.")
    s2 = float(mf.spin_square()[0])
    if not -1e-5 <= s2 - mol.spin * (mol.spin + 2) / 4 <= 0.10:
        raise Refusal("Spin contamination exceeds 0.10 in S². Check both states.")
    evidence = {**state, "s2": s2, "energy": energy, "converged": True}
    if spec["mode"] == "mecp":
        grad = mf.nuc_grad_method()
        if spec["method"] != "HF":
            grad.grid_response = True
        gradient = np.asarray(grad.kernel()) / _BOHR
        if not np.isfinite(gradient).all():
            raise Refusal("Nonfinite gradient. Inspect the reference state.")
        evidence["gradient"] = gradient.tolist()
    return mf, evidence


def crossing_search(positions: Array, evaluate: Pair) -> Row:
    """Minimize mean energy on E1-E2=0. Keep accepted steps for a separate residual test."""
    shape = positions.shape
    cache: dict[bytes, list[Row]] = {}
    history: list[list[Row]] = []

    def point(flat: Array) -> list[Row]:
        key = flat.tobytes()
        if key not in cache:
            if len(cache) >= _MAX_POINTS:
                raise Refusal("MECP evaluation budget exhausted. Choose a closer seed.")
            cache[key] = evaluate(flat.reshape(shape))
        return cache[key]

    def objective(flat: Array) -> tuple[float, Array]:
        a, b = point(flat)
        return (a["energy"] + b["energy"]) / 2, (
            np.ravel(a["gradient"]) + np.ravel(b["gradient"])
        ) / 2

    def gap(flat: Array) -> float:
        a, b = point(flat)
        return float(a["energy"] - b["energy"])

    def normal(flat: Array) -> Array:
        a, b = point(flat)
        return np.asarray(np.ravel(a["gradient"]) - np.ravel(b["gradient"]), dtype=float)

    def remember(flat: Array) -> None:
        pair = point(flat)
        if not history or history[-1] is not pair:
            history.append(pair)

    start = positions.astype(float).ravel()
    remember(start)
    result = minimize(
        objective,
        start,
        jac=True,
        method="SLSQP",
        callback=remember,
        constraints={"type": "eq", "fun": gap, "jac": normal},
        options={"ftol": 1e-10, "maxiter": _MAX_STEPS},
    )
    remember(result.x)
    return {
        "rows": history,
        "optimizer_success": bool(result.success),
        "steps": int(result.nit),
        "evaluations": 2 * len(cache),
    }


def _selectors(mol: Any, spec: Row) -> list[str]:
    """Check each literal element and shell against the projector reference basis."""
    reference = mol.copy()
    reference.basis = "minao"
    reference.build(False, False)
    labels = []
    for target in spec["targets"]:
        element, shell = target.split()
        if element not in spec["frames"][0]["symbols"] or shell not in {
            "1s",
            "2s",
            "2p",
            "3s",
            "3p",
            "3d",
            "4s",
            "4p",
        }:
            raise Refusal("Use valence shells present in the molecule and MINAO basis.")
        label = rf"^\s*\d+\s+{element}\s+{shell}"
        if not len(reference.search_ao_label(label)):
            raise Refusal("At least one selected shell is absent from the MINAO reference.")
        labels.append(label)
    return labels


def _active_space(mf: Any, spec: Row, emit: Emit) -> Row:
    """AVAS from an HF reference. Keep all singly occupied orbitals and never truncate."""
    avas = importlib.import_module("pyscf.mcscf.avas")
    selector = avas.AVAS(
        mf,
        _selectors(mf.mol, spec),
        threshold=spec["threshold"],
        openshell_option=3,
        canonicalize=False,
        verbose=0,
    )
    norb, nel, mo = selector.kernel()
    norb, nel = int(norb), int(nel)
    spin = mf.mol.spin
    core = (mf.mol.nelectron - nel) // 2
    alpha = (nel + spin) // 2
    beta = nel - alpha
    if (
        not 0 <= beta <= alpha <= norb
        or not 0 < nel < 2 * norb
        or core < 0
        or 2 * core + nel != mf.mol.nelectron
        or alpha - beta != spin
        or not np.allclose(mo.T @ mf.get_ovlp() @ mo, np.eye(mo.shape[1]), rtol=0, atol=1e-7)
    ):
        raise Refusal(
            "AVAS needs a nontrivial orthonormal active space. Review shells and threshold."
        )
    determinants = math.comb(norb, alpha) * math.comb(norb, beta)
    # Option 3 reports a block of forced unit weights between the rejected
    # and the accepted doubly occupied orbitals. The actual coefficient
    # matrix orders the doubly occupied block first, followed by the SOMOs.
    occupied = selector.occ_weights.tolist()
    if spin:
        if occupied[core : core + spin] != [1.0] * spin:
            raise Refusal("Check the installed AVAS open-shell weight convention.")
        occupied = occupied[:core] + occupied[core + spin :] + [None] * spin
    selection: Row = {
        "orbitals": norb,
        "electrons": nel,
        "alpha": alpha,
        "beta": beta,
        "core": core,
        "determinants": determinants if determinants < 2**53 else str(determinants),
        "occupied_weights": occupied,
        "virtual_weights": selector.vir_weights.tolist(),
        "ao_labels": mf.mol.ao_labels(),
        "selected_coefficients": mo[:, core : core + norb].tolist(),
    }
    if not spec["optimize"]:
        return selection
    if norb > 8 or determinants > 5000 or mf.mol.nao_nr() > 100 or determinants == 1:
        raise Refusal(
            "CASSCF needs 2-5000 determinants, up to 8 active orbitals and 100 AOs. "
            "Run selection alone to inspect the full space."
        )
    emit({"event": "progress", "index": 0, "step": 2, "phase": "Optimizing CASSCF orbitals"})
    mcscf = importlib.import_module("pyscf.mcscf")
    solver = mcscf.CASSCF(mf, norb, (alpha, beta))
    solver.max_cycle_macro = 40
    solver.conv_tol = 1e-8
    solver.chkfile = None
    solver.kernel(mo)
    if not solver.converged or not math.isfinite(solver.e_tot):
        raise Refusal("CASSCF did not converge. Review the active space.")
    square = float(solver.fcisolver.spin_square(solver.ci, norb, (alpha, beta))[0])
    if not abs(square - spin * (spin + 2) / 4) < 1e-4:
        raise Refusal("CASSCF spin differs from the target. Revisit the selected state.")
    density = solver.fcisolver.make_rdm1(solver.ci, norb, (alpha, beta))
    selection["casscf"] = {
        "energy": float(solver.e_tot),
        "s2": square,
        "converged": True,
        "occupations": np.linalg.eigvalsh(density)[::-1].tolist(),
    }
    return selection


def calculate(spec: Row, version: str | None, emit: Emit) -> Row:
    """Review without solving. Bind the execution to the exact engine version and method."""
    engine = importlib.import_module("pyscf")
    engine.lib.num_threads(2)
    if version is not None and engine.__version__ != version:
        raise Refusal("Engine version changed. Review again.")
    mode = spec["mode"]
    frames = spec["frames"]
    if (
        mode not in {"scan", "mecp", "binding", "active"}
        or spec["basis"] not in {"STO-3G", "def2-SVP"}
        or spec["method"] not in {"HF", "PBE", "PBE0"}
        or not 1 <= len(frames) <= 42
        or (mode == "active" and spec["method"] != "HF")
    ):
        raise Refusal("Unsupported mode, method or evaluation count.")
    aos = []
    for state in frames:
        mol = _molecule(engine, spec, state)
        aos.append(mol.nao_nr())
        if mode == "active":
            _selectors(mol, spec)
    info: Row = {
        "engine": "PySCF",
        "engine_version": engine.__version__,
        "cores": 2,
        "timeout_s": 1800,
        "ao": max(aos),
        "method": spec["method"],
        "basis": spec["basis"],
        "mode": mode,
        "limit": 2 * _MAX_POINTS if mode == "mecp" else len(frames),
    }
    if version is None:
        return info
    count = 0

    def run(state: Row) -> tuple[Any, Row]:
        nonlocal count
        count += 1
        emit(
            {
                "event": "progress",
                "index": 0,
                "step": count,
                "phase": f"SCF · M = {state['multiplicity']}",
            }
        )
        return _solve(engine, spec, state)

    if mode == "mecp":

        def pair(xyz: Array) -> list[Row]:
            return [run({**f, "positions": xyz.tolist()})[1] for f in frames]

        return {**info, **crossing_search(np.asarray(frames[0]["positions"]), pair)}
    if mode == "active":
        mf, row = run(frames[0])
        return {**info, "rows": [row], "selection": _active_space(mf, spec, emit)}
    return {**info, "rows": [run(frame)[1] for frame in frames]}


def _watch(parent: int) -> None:
    """End this private worker if the launching process disappears."""
    while os.getppid() == parent:
        time.sleep(0.5)
    os._exit(1)


def main() -> None:
    """Bounded JSON events on stdout, with no raw engine logs or exception text."""
    if pid := os.getenv("CHEMREFINE_DESKTOP_PARENT"):
        threading.Thread(target=_watch, args=(int(pid),), daemon=True).start()
    stream = sys.stdout

    def emit(event: Row) -> None:
        print(json.dumps(event, allow_nan=False), file=stream, flush=True)

    try:
        with contextlib.redirect_stdout(sys.stderr):
            payload = json.load(sys.stdin)
            data = calculate(payload["spec"], payload["version"], emit)
        emit({"event": "result", "result": data})
    except Exception as exc:
        error = (
            str(exc)
            if isinstance(exc, Refusal)
            else "Check the local engine, basis and electronic state."
        )
        emit({"event": "error", "error": error})


if __name__ == "__main__":
    main()
