"""Isolated, small-molecule HF path searches and stationary-point checks.

Only launcher() needs the host installation. The private worker needs the CPU
backend and its numeric dependencies. All lengths are Å, masses u and energies Eh.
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
_BOHR = 0.529177210903
# sqrt(Eh / (u Å²)) in radians/s, divided by 2πc in cm/s
_WAVENUMBER = math.sqrt(4.359744722206e-18 / (1.66053906892e-27 * 1e-20)) / (
    2 * math.pi * 29979245800
)
_GRAD = 1e-4
_DX = 0.002
_LIMIT = 1100


class Refusal(ValueError):
    """A fixed message safe for the desktop to display without paths or engine logs."""


def launcher() -> str:
    """Resolve the installed CPU engine without provisioning any new software."""
    from chemrefine.engines.pyscf import orbital

    return orbital.launcher()


def _align(mobile: Array, ref: Array) -> Array:
    """Preserve handedness and row identity during a rigid least-squares fit."""
    centered = mobile - mobile.mean(axis=0)
    u, _, vh = np.linalg.svd(centered.T @ (ref - ref.mean(axis=0)))
    u[:, -1] *= np.sign(np.linalg.det(u @ vh))
    return centered @ u @ vh + ref.mean(axis=0)


def _rmsd(a: Array, b: Array) -> float:
    """Compare mapped geometries after a proper rotation only."""
    return float(np.linalg.norm(_align(a, b) - b) / math.sqrt(len(a)))


def _norm(x: Array) -> float:
    """Return the maximum Cartesian vector length among all atoms."""
    return float(np.max(np.linalg.norm(x, axis=-1)))


def _unit(x: Array) -> Array:
    """Reject a collapsed tangent rather than normalizing numerical noise."""
    length = float(np.linalg.norm(x))
    if length < 1e-12:
        raise Refusal("Two path images coincide. Check the atom map or choose a new seed.")
    return x / length


def _model(backend: Any, spec: Row, pos: Array, mult: int) -> Any:
    """Check sizes, electronic state and geometry independently in the child."""
    distances = pdist(pos)
    if (
        not np.isfinite(pos).all()
        or distances.min() <= 0.30
        or distances.max() > 14
        or not 3 <= len(spec["symbols"]) <= 12
        or spec["method"] != "HF"
        or spec["basis"] not in ("STO-3G", "def2-SVP")
        or not 1 <= mult <= 7
        or not -4 <= spec["charge"] <= 4
        or not all(1 <= backend.gto.charge(el) <= 10 for el in spec["symbols"])
    ):
        raise Refusal("Outside the local HF limits. Check elements, basis and atom separations.")
    mol = backend.gto.M(
        atom=list(zip(spec["symbols"], pos.tolist(), strict=True)),
        unit="Angstrom",
        charge=spec["charge"],
        spin=mult - 1,
        basis=spec["basis"],
        verbose=0,
        max_memory=1024,
    )
    if min(mol.nelec) < 0 or max(mol.nelec) > mol.nao_nr() or mol.nao_nr() > 100:
        raise Refusal("Check the spin, electron count and 100-function basis limit.")
    return mol


class _Surface:
    """Memoized HF energies and analytic gradients for exactly one approved path."""

    def __init__(self, backend: Any, spec: Row, emit: Emit) -> None:
        self.backend, self.spec, self.emit = backend, spec, emit
        self.mult = spec["multiplicity"]
        self.mass = np.sqrt(np.asarray(spec["masses"]))[:, None]
        self.phase = "Reactant minimum"
        self.cache: dict[tuple[int, bytes], tuple[float, Array, float]] = {}

    def point(self, pos: Array, mult: int | None = None) -> tuple[float, Array, float]:
        """Evaluate one spin projection. Refuse failed SCF and nonfinite data."""
        mult = mult or self.mult
        key = mult, pos.tobytes()
        if key not in self.cache:
            if len(self.cache) >= _LIMIT:
                raise Refusal("Local evaluation limit reached. Use fewer images or a closer seed.")
            mol = _model(self.backend, self.spec, pos, mult)
            scf = self.backend.scf
            mf = scf.RHF(mol) if mult == 1 else scf.UHF(mol)
            mf.chkfile = None
            mf.conv_tol = 1e-10
            mf.max_cycle = 80
            energy = float(mf.kernel())
            if not mf.converged or not math.isfinite(energy):
                raise Refusal("SCF did not converge. Check the geometry, charge and spin.")
            gradient = np.asarray(mf.nuc_grad_method().kernel()) / _BOHR
            s2 = float(mf.spin_square()[0])
            if not np.isfinite(gradient).all() or not math.isfinite(s2):
                raise Refusal("Invalid gradient or spin expectation.")
            self.cache[key] = energy, gradient, s2
            self.emit(
                {
                    "event": "progress",
                    "index": 0,
                    "step": len(self.cache),
                    "phase": self.phase,
                    "energy": energy,
                    "fmax": _norm(gradient),
                }
            )
        return self.cache[key]

    def frame(self, pos: Array) -> Row:
        """Keep actual energies, gradients, spin and unrounded positions together."""
        e, g, s = self.point(pos)
        return {"positions": pos.tolist(), "energy": e, "fmax": _norm(g), "s2": s}

    def minimum(self, x: Array) -> Array:
        """Optimize without constraints and independently check the residual gradient."""

        def objective(flat: Array) -> tuple[float, Array]:
            e, g, _ = self.point(flat.reshape(x.shape))
            return e, g.ravel()

        result = minimize(
            objective,
            x.ravel(),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 65, "gtol": 1e-5, "ftol": 1e-13},
        )
        pos = np.asarray(result.x).reshape(x.shape)
        if _norm(self.point(pos)[1]) >= _GRAD:
            raise Refusal("Minimum search did not converge. Pre-optimize the endpoint geometries.")
        return pos

    def modes(self, x: Array) -> tuple[Array, Array, Array]:
        """Central differences of gradients in Cartesian space, then Eckart projection."""
        m = np.repeat(self.mass, 3)
        centered = x - np.average(x, axis=0, weights=self.mass[:, 0] ** 2)
        axes = np.eye(3)
        rigid = (
            np.vstack([np.tile(axes, len(x)), *[np.cross(centered, a).ravel() for a in axes]]) * m
        )
        _, s, vh = np.linalg.svd(rigid, full_matrices=True)
        vibr = vh[int(np.count_nonzero(s > s[0] * 1e-7)) :].T
        h = np.empty((x.size, x.size))
        for i in range(x.size):
            step = np.zeros_like(x)
            step.flat[i] = _DX
            h[:, i] = ((self.point(x + step)[1] - self.point(x - step)[1]) / (2 * _DX)).ravel()
        h = (h + h.T) / (2 * np.outer(m, m))
        w, u = np.linalg.eigh(vibr.T @ h @ vibr)
        frequencies = np.sign(w) * np.sqrt(np.abs(w)) * _WAVENUMBER
        return frequencies, w, vibr @ u

    def saddle(self, guess: Array) -> tuple[Array, Array, Array]:
        """Follow the lowest Hessian mode uphill and all orthogonal modes downhill."""
        x = guess.copy()
        self.phase = "TS refinement and frequencies"
        for _ in range(9):
            g = self.point(x)[1]
            freq, curvature, modes = self.modes(x)
            if _norm(g) < _GRAD:
                return x, freq, modes[:, 0].reshape(x.shape)
            denom = np.maximum(np.abs(curvature), 0.015)
            denom[0] *= -1
            move = (
                -(modes @ ((modes.T @ (g / self.mass).ravel()) / denom)).reshape(x.shape)
                / self.mass
            )
            x += move * (0.10 / max(0.10, _norm(move)))
        raise Refusal("Saddle refinement did not converge. Try a different path or TS seed.")

    def irc(self, ts: Array, mode: Array) -> list[Array]:
        """Follow steepest descent in mass-weighted coordinates with step halving."""
        history = [ts]
        direction = mode
        for i in range(100):
            x = history[-1]
            energy, gradient, _ = self.point(x)
            if i:
                if _norm(gradient) < _GRAD:
                    return history
                direction = -_unit(gradient / self.mass)
            for attempt in range(12):
                nxt = x + direction / self.mass * (0.035 / 2**attempt)
                if self.point(nxt)[0] < energy:
                    history.append(nxt)
                    break
            else:
                break
        raise Refusal("An IRC branch stalled before convergence. Inspect the path seed and state.")

    def band(self, a: Array, b: Array, seed: Array) -> tuple[list[Array], float]:
        """Climbing-image NEB or two-ended string growth plus equal-arc relaxation."""
        n = self.spec["images"] // 2
        string = self.spec["mode"] == "string"
        left, right = [a], [b]
        if string:
            self.phase = "Growing two string fronts"
            for k in range(n - 1):
                for branch in (left, right):
                    x = branch[-1]
                    tangent = _unit(seed - x)
                    new = x + (seed - x) / (n - k)
                    for _ in range(3):
                        g = self.point(new)[1]
                        new -= 0.30 * (g - np.sum(g * tangent) * tangent)
                    branch.append(new)
        else:
            left, right = [list(np.linspace(p, seed, n, endpoint=False)) for p in (a, b)]
        band = [*left, seed, *reversed(right)]
        self.phase = "Equal-arc string" if string else "Climbing-image NEB"
        for step in range(75):
            energies = np.array([self.point(x)[0] for x in band])
            peak = int(np.argmax(energies))
            forces = []
            for i in range(1, len(band) - 1):
                fwd, back = band[i + 1] - band[i], band[i] - band[i - 1]
                tangent = _unit(_unit(fwd) + _unit(back))
                g = self.point(band[i])[1]
                along = np.sum(g * tangent) * tangent
                force = -g + along
                if not string:
                    if step >= 3 and i == peak:
                        force += along
                    else:
                        force += 0.3 * (np.linalg.norm(fwd) - np.linalg.norm(back)) * tangent
                forces.append(force)
            residual = _norm(np.array(forces))
            if step >= 3 and residual < 0.002:
                if peak in (0, len(band) - 1):
                    raise Refusal("No internal maximum. Check the endpoints and mapping.")
                return band, residual
            for i, f in enumerate(forces, 1):
                band[i] = band[i] + min(0.35, 0.06 / max(1e-10, residual)) * f
            if string:
                flat = np.array(band).reshape(len(band), -1)
                arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(flat, axis=0), axis=1))]
                s = np.linspace(0, arc[-1], len(band))
                band = list(
                    np.array([np.interp(s, arc, c) for c in flat.T]).T.reshape(-1, *a.shape)
                )
        raise Refusal("The band did not converge. Check atom correspondence or add a waypoint.")

    def solve(self) -> Row:
        """Refine a seed, then separately test stationary points and IRC connectivity."""
        a0, b0, via = (np.asarray(self.spec[k], dtype=float) for k in ("start", "end", "seed"))
        a = _align(self.minimum(a0), a0)
        self.phase = "Product minimum"
        b = _align(self.minimum(b0), b0)
        if _rmsd(a, b) < 0.1:
            raise Refusal("The endpoints relaxed to indistinguishable mapped structures.")
        if max(_rmsd(a, a0), _rmsd(b, b0)) > 0.35:
            raise Refusal("An endpoint moved by over 0.35 Å RMSD. Review the optimized minima.")
        if self.spec["mode"] == "minimum":
            self.phase = "Intermediate optimization"
            point = self.minimum(via)
            self.phase = "Intermediate frequencies"
            frequencies = self.modes(point)[0]
            rmsd_to_minima = [_rmsd(point, target) for target in (a, b)]
            checks = []
            if min(rmsd_to_minima) < 0.1:
                checks.append("This candidate relaxed back to a mapped endpoint.")
            if frequencies[0] <= 10:
                checks.append("Candidate is unstable or has an unresolved soft mode.")
            if abs(self.point(point)[2] - (self.mult**2 - 1) / 4) > 0.1:
                checks.append("Spin contamination exceeds 0.10.")
            return {
                "rows": [self.frame(point)],
                "frequency": frequencies.tolist(),
                "minima": [self.frame(a), self.frame(b)],
                "distances": rmsd_to_minima,
                "checks": checks,
                "distinct": not checks,
                "validated": False,
                "spin": [],
                "band": [],
            }
        residual = None
        if self.spec["mode"] == "saddle":
            guess = via
            band: list[Array] = []
        else:
            band, residual = self.band(a, b, via)
            guess = max(band, key=lambda p: self.point(p)[0])
        ts, freq, mode = self.saddle(guess)
        evidence: Row = {
            "band": [self.frame(p) for p in band],
            "residual": residual,
            "ts": self.frame(ts),
            "frequency": freq.tolist(),
            "mode_vector": (mode / self.mass).tolist(),
            "minima": [self.frame(a), self.frame(b)],
            "validated": False,
            "rows": [self.frame(ts)],
            "checks": [],
            "spin": [],
        }
        if freq[0] >= -30 or freq[1] <= 10:
            evidence["checks"].append(
                "Expected exactly one imaginary mode below -30 cm⁻¹, all others above 10 cm⁻¹."
            )
            return evidence
        branches = []
        for label, direction in (("Forward IRC", mode), ("Reverse IRC", -mode)):
            self.phase = label
            try:
                branches.append(self.irc(ts, direction))
            except Refusal as exc:
                evidence["checks"].append(str(exc))
                return evidence
        fwd, rev = branches
        ends = [fwd[-1], rev[-1]]
        rmsd = [[_rmsd(end, target) for target in (a, b)] for end in ends]
        if rmsd[0][0] > rmsd[0][1]:
            fwd, rev = rev, fwd
            ends.reverse()
            rmsd.reverse()
        rows = [self.frame(x) for x in [*reversed(fwd), *rev[1:]]]
        peak = len(fwd) - 1
        evidence.update(
            rows=rows,
            peak=peak,
            first_branch="forward" if fwd is branches[0] else "reverse",
            rmsd=rmsd,
        )
        checks = evidence["checks"]
        for i, end in enumerate(ends):
            if rmsd[i][i] > 0.04 or rmsd[i][i] >= rmsd[i][1 - i]:
                checks.append("IRC endpoint mismatch after row-preserving rigid alignment.")
            self.phase = "IRC minimum frequencies"
            f = self.modes(end)[0]
            rows[0 if i == 0 else -1]["frequency"] = f.tolist()
            if np.min(f) <= 10:
                checks.append("An IRC endpoint is unstable or has an unresolved soft mode.")
        if any(abs(r["s2"] - (self.mult**2 - 1) / 4) > 0.1 for r in rows):
            checks.append("Spin contamination exceeds 0.10 on the primary IRC.")
        if any(rows[peak]["energy"] <= r["energy"] for r in (rows[0], rows[-1])):
            checks.append("The saddle must lie above both minima.")
        evidence["validated"] = not checks
        if other := self.spec["other"]:
            self.phase = "Vertical spin gaps"
            for i in sorted({*np.linspace(0, len(rows) - 1, 13, dtype=int).tolist(), peak}):
                e, _, s2 = self.point(np.asarray(rows[i]["positions"]), other)
                evidence["spin"].append(
                    {
                        "frame": i,
                        "energy": e,
                        "gap": e - rows[i]["energy"],
                        "s2": s2,
                        "clean": abs(s2 - (other**2 - 1) / 4) <= 0.1
                        and abs(rows[i]["s2"] - (self.mult**2 - 1) / 4) <= 0.1,
                    }
                )
        return evidence


def calculate(spec: Row, version: str | None, emit: Emit) -> Row:
    """Review the basis and state without SCF. Only a version-bound run can solve."""
    backend = importlib.import_module("pyscf")
    backend.lib.num_threads(2)
    if version is not None and backend.__version__ != version:
        raise Refusal("The engine version changed. Review the search again.")
    if spec["images"] not in (5, 7, 9) or spec["mode"] not in (
        "neb",
        "string",
        "saddle",
        "minimum",
    ):
        raise Refusal("Choose a supported path search and image count.")
    mol = _model(backend, spec, np.asarray(spec["start"]), spec["multiplicity"])
    if spec["other"]:
        _model(backend, spec, np.asarray(spec["start"]), spec["other"])
    info = {
        "engine_version": backend.__version__,
        "engine": "PySCF",
        "cores": 2,
        "ao": mol.nao_nr(),
        "evaluations": _LIMIT,
        "timeout_s": 1800,
        "gradient_limit": _GRAD,
        "difference_step": _DX,
    }
    if version is None:
        return info
    surface = _Surface(backend, spec, emit)
    return {**info, **surface.solve(), "calls": len(surface.cache)}


def _watch(parent: int) -> None:
    """Stop this private worker if the desktop exits unexpectedly."""
    while os.getppid() == parent:
        time.sleep(0.5)
    os._exit(1)


def main() -> None:
    """Exchange bounded JSON events over the private worker pipes."""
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
            else "Check the local HF engine, geometry, spin and basis."
        )
        emit({"event": "error", "error": error})


if __name__ == "__main__":
    main()
