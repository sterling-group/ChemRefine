"""Isolated CPU integrator. The parent supplies a vetted spec and optional force adapter.

Engine environments may be independent of the host. Keep the integrator usable as a
standalone script and express positions, mass and energy in Å, u and eV respectively.
"""

from __future__ import annotations

import contextlib
import importlib.util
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
from scipy.spatial.distance import pdist

Row = dict[str, Any]
Array = NDArray[np.float64]
Evaluate = Callable[[Array], tuple[float, Array]]
Emit = Callable[[Row], None]


class Refusal(ValueError):
    """A path-free message the desktop may display."""


def _classical(spec: Row) -> tuple[Row, Evaluate]:
    """Construct a single-species 12-6 pair potential or an explicit-H force field."""
    if spec["method"] == "lj":
        pairs = np.triu_indices(len(spec["symbols"]), 1)
        eps, sigma = spec["epsilon"], spec["sigma"]

        def pair(x: Array) -> tuple[float, Array]:
            """Sum each pair once, accumulating equal and opposite forces."""
            i, j = pairs
            d = x[i] - x[j]
            rr = np.sum(d * d, axis=1)
            u = (sigma**2 / rr) ** 3
            forces = np.zeros_like(x)
            force = d * (24 * eps * u * (2 * u - 1) / rr)[:, None]
            np.add.at(forces, i, force)
            np.add.at(forces, j, -force)
            return float((4 * eps * u * (u - 1)).sum()), forces

        return {"engine": "Lennard-Jones 12-6", "engine_version": "1"}, pair

    if spec["method"] != "mmff":
        raise Refusal("The requested force provider is unavailable.")
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdDetermineBonds, rdForceFieldHelpers

    try:
        lines = [
            " ".join([el, *map(str, p)])
            for el, p in zip(spec["symbols"], spec["positions"], strict=True)
        ]
        mol = Chem.MolFromXYZBlock(f"{len(lines)}\n\n" + "\n".join(lines) + "\n")
        rdDetermineBonds.DetermineBonds(mol, charge=spec["charge"])
        Chem.SanitizeMol(mol)
        if any(a.GetNumRadicalElectrons() or a.GetNumImplicitHs() for a in mol.GetAtoms()):
            raise ValueError
        properties = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
        field = rdForceFieldHelpers.MMFFGetMoleculeForceField(
            mol, properties, nonBondedThresh=1000.0, ignoreInterfragInteractions=False
        )
        if field is None:
            raise ValueError
        field.Initialize()
    except Exception:
        raise Refusal("Check explicit H, inferred valence, charge and MMFF94 atom types.") from None

    def molecular(x: Array) -> tuple[float, Array]:
        """Pass coordinates to both calls. The native gradient is in kcal/mol/Å."""
        coords = x.ravel().tolist()
        energy = float(field.CalcEnergy(coords))
        gradient = np.asarray(field.CalcGrad(coords), dtype=float).reshape(x.shape)
        return energy * spec["kcal_ev"], -gradient * spec["kcal_ev"]

    return {
        "engine": "MMFF94",
        "engine_version": rdBase.rdkitVersion,
        "connectivity": Chem.MolToSmiles(mol),
        "bonds": [
            [b.GetBeginAtomIdx() + 1, b.GetEndAtomIdx() + 1, b.GetBondTypeAsDouble()]
            for b in mol.GetBonds()
        ],
    }, molecular


def bias(
    spec: Row, x: Array, center: float | None, hills: list[float]
) -> tuple[float, float, Array]:
    """Return distance, added potential and its negative Cartesian derivative."""
    i, j = spec["first"] - 1, spec["second"] - 1
    d = x[i] - x[j]
    r = float(np.linalg.norm(d))
    value = radial = 0.0
    if center is not None:
        value = 0.5 * spec["spring"] * (r - center) ** 2
        radial = -spec["spring"] * (r - center)
    elif hills:
        delta = r - np.array(hills)
        gauss = spec["height"] * np.exp(-0.5 * (delta / spec["width"]) ** 2)
        value = float(gauss.sum())
        radial = float(gauss @ delta / spec["width"] ** 2)
    forces = np.zeros_like(x)
    forces[i] = radial * d / r
    forces[j] = -forces[i]
    return r, value, forces


def _window(
    spec: Row,
    evaluate: Evaluate,
    emit: Emit,
    index: int,
    center: float | None,
    rng: np.random.Generator,
) -> Row:
    """BAOAB with projected thermal noise. Zero damping reduces to velocity Verlet."""
    x = np.array(spec["positions"], dtype=float)
    mass = np.array(spec["masses"], dtype=float)[:, None]
    total_mass = mass.sum()
    kbt = spec["kb"] * spec["temperature"]
    dt = spec["fs"] * spec["dt"]
    decay = math.exp(-spec["friction"] * spec["dt"] / 1000)
    hills: list[float] = []
    rows: list[Row] = []
    samples: list[float] = []

    def thermal() -> Array:
        """Draw Maxwell velocities in the subspace of zero net linear momentum."""
        draw = rng.normal(size=x.shape) * np.sqrt(kbt / mass)
        return np.asarray(draw - (mass * draw).sum(axis=0) / total_mass, dtype=float)

    v = thermal()
    force = np.zeros_like(x)
    for step in range(spec["steps"] + 1):
        if step:
            v += 0.5 * dt * force / mass
            x += 0.5 * dt * v
            if spec["friction"]:
                v = decay * v + math.sqrt(1 - decay**2) * thermal()
            x += 0.5 * dt * v
        if not np.isfinite(x).all() or np.max(np.abs(x)) > 1e4 or pdist(x).min() < 0.25:
            raise Refusal("Atoms collided or left the simulation range. Check the step size.")
        energy, force = evaluate(x)
        if force.shape != x.shape or not math.isfinite(energy) or not np.isfinite(force).all():
            raise Refusal("The force provider returned invalid energies or forces.")
        distance, added, extra = bias(spec, x, center, hills)
        force = force + extra
        # Remove roundoff drift in the same subspace as the thermostat.
        force -= mass * force.sum(axis=0) / total_mass
        if step:
            v += 0.5 * dt * force / mass
        kinetic = float(0.5 * np.sum(mass * v * v))
        temperature = 2 * kinetic / ((3 * len(x) - 3) * spec["kb"])
        if not math.isfinite(temperature) or temperature > 1e5:
            raise Refusal("Unstable trajectory. Check geometry, potential and time step.")
        production = step - spec["discard"]
        if production > 0:
            samples.append(distance)
            if spec["mode"] == "meta" and production % spec["pace"] == 0:
                # A fresh hill's derivative vanishes exactly at its center.
                hills.append(distance)
                added += spec["height"]
        if step % spec["stride"] == 0:
            rows.append(
                {
                    "step": step,
                    "time_fs": step * spec["dt"],
                    "window": index,
                    "distance": distance,
                    "positions": x.tolist(),
                    "potential": energy,
                    "bias": added,
                    "kinetic": kinetic,
                    "total": energy + added + kinetic,
                    "temperature": temperature,
                }
            )
        if step % max(1, spec["steps"] // 100) == 0 or step == spec["steps"]:
            emit(
                {
                    "event": "progress",
                    "index": index,
                    "step": step,
                    "phase": "Integrating",
                    "energy": energy,
                }
            )
    return {"rows": rows, "samples": samples, "center": center, "hills": hills}


def calculate(spec: Row, version: str | None, emit: Emit, adapter: Any = None) -> Row:
    """Review before solving. Never use a default force field for a missing provider."""
    if spec["method"] == "trajectory":
        info = {
            "engine": "Recorded XYZ",
            "engine_version": "1",
            "frames": len(spec["series"]),
            "calls": 0,
        }
        if version is None:
            return info
        rows = []
        for i, positions in enumerate(spec["series"]):
            r = math.dist(positions[spec["first"] - 1], positions[spec["second"] - 1])
            rows.append(
                {
                    "step": i,
                    "window": 0,
                    "time_fs": i * spec["dt"],
                    "positions": positions,
                    "distance": r,
                }
            )
        samples = [r["distance"] for r in rows[spec["discard"] + 1 :]]
        return {
            **info,
            "rows": rows,
            "windows": [{"center": None, "samples": samples, "hills": []}],
        }
    if adapter is None:
        info, evaluate = _classical(spec)
    else:
        if spec["method"] != adapter.KIND:
            raise Refusal("The force provider does not match the reviewed method.")
        info, evaluate = adapter.prepare(spec, version is not None)
    centers = spec["centers"] if spec["mode"] == "umbrella" else [None]
    info.update(
        {
            "cores": 2,
            "timeout_s": 1800,
            "numpy": np.__version__,
            "calls": len(centers) * (spec["steps"] + 1),
            "frames": len(centers) * (1 + spec["steps"] // spec["stride"]),
        }
    )
    if version is None:
        return info
    if version != info["engine_version"]:
        raise Refusal("The force provider changed. Review the run again.")
    rows, windows = [], []
    streams = np.random.SeedSequence(spec["seed"]).spawn(len(centers))
    for i, center in enumerate(centers):
        data = _window(spec, evaluate, emit, i, center, np.random.default_rng(streams[i]))
        rows.extend(data.pop("rows"))
        windows.append(data)
    return {**info, "rows": rows, "windows": windows}


def _watch(parent: int) -> None:
    """End a private process if its desktop disappears."""
    while os.getppid() == parent:
        time.sleep(0.5)
    os._exit(1)


def main() -> None:
    """Read the bounded parent protocol. Adapter scripts are host-selected only."""
    if parent := os.getenv("CHEMREFINE_DESKTOP_PARENT"):
        threading.Thread(target=_watch, args=(int(parent),), daemon=True).start()
    stream = sys.stdout

    def emit(data: Row) -> None:
        print(json.dumps(data, allow_nan=False), file=stream, flush=True)

    try:
        with contextlib.redirect_stdout(sys.stderr):
            payload = json.load(sys.stdin)
            adapter = None
            if len(sys.argv) > 1:
                module = importlib.util.spec_from_file_location("force_adapter", sys.argv[1])
                if not module or not module.loader:
                    raise Refusal("The installed adapter is incomplete.")
                adapter = importlib.util.module_from_spec(module)
                module.loader.exec_module(adapter)
            result = calculate(payload["spec"], payload["version"], emit, adapter)
        emit({"event": "result", "result": result})
    except Exception as exc:
        error = "Check the installed force provider, molecular state, basis and model digest."
        if isinstance(exc, Refusal):
            error = str(exc)
        elif isinstance(exc, ArithmeticError):
            error = "A force or electronic state failed numerical, convergence or spin checks."
        emit({"event": "error", "error": error})


if __name__ == "__main__":
    main()
