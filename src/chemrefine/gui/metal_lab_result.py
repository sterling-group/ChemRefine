"""Recompute observables only from complete, review-bound electronic evidence."""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Any

import numpy as np
from ase.data import atomic_numbers
from numpy.typing import NDArray
from scipy.spatial.distance import pdist

from chemrefine.errors import ConfigError
from chemrefine.quantities import HARTREE_TO_KJMOL

Row = dict[str, Any]
Array = NDArray[np.float64]
_INVALID = "The electronic evidence is incomplete or inconsistent with the review."
_SPIN_NOTE = (
    "Check orbital character and stability. SCF convergence alone cannot rule out root changes."
)


def _number(value: Any) -> float:
    """Forbid boolean, nonfinite and implausible engine values before doing arithmetic."""
    if type(value) not in (float, int) or not abs(value) < 1e9:
        raise ConfigError(_INVALID)
    return float(value)


def _matrix(values: Any, n: int, m: int) -> Array:
    """Require complete finite arrays without coercing strings or booleans."""
    if (
        not isinstance(values, list)
        or len(values) != n
        or any(not isinstance(v, list) or len(v) != m for v in values)
    ):
        raise ConfigError(_INVALID)
    return np.array([[_number(k) for k in row] for row in values])


def _state(state: Row, frame: Row, moving: bool = False) -> None:
    """Bind the nuclear rows and spin expectation to the exact requested state."""
    if (
        state["converged"] is not True
        or any(state[k] != frame[k] for k in ("symbols", "multiplicity", "charge"))
        or (not moving and state["positions"] != frame["positions"])
        or not -1e-5 <= _number(state["s2"]) - (frame["multiplicity"] ** 2 - 1) / 4 <= 0.10
    ):
        raise ConfigError(_INVALID)
    _number(state["energy"])
    coords = _matrix(state["positions"], len(frame["symbols"]), 3)
    if len(coords) > 1 and (pdist(coords).min() <= 0.30 or pdist(coords).max() > 40):
        raise ConfigError(_INVALID)


def _profile(pairs: list[list[Row]], axis: list[float]) -> list[Row]:
    """Compute both spin series against a single lowest sampled energy."""
    low = min(s["energy"] for pair in pairs for s in pair)
    return [
        {
            "x": x,
            "a": (a["energy"] - low) * HARTREE_TO_KJMOL,
            "b": (b["energy"] - low) * HARTREE_TO_KJMOL,
            "gap": (b["energy"] - a["energy"]) * HARTREE_TO_KJMOL,
        }
        for x, (a, b) in zip(axis, pairs, strict=True)
    ]


def _crossing(spec: Row, data: Row) -> Row:
    """Independently screen seam stationarity, including the gradient-difference rank."""
    pairs = data["rows"]
    if (
        not 1 <= len(pairs) <= 50
        or type(data["steps"]) is not int
        or type(data["evaluations"]) is not int
        or not 1 <= data["steps"] <= 48
        or not 2 <= data["evaluations"] <= 192
        or data["evaluations"] % 2
        or type(data["optimizer_success"]) is not bool
    ):
        raise ConfigError(_INVALID)
    for idx, pair in enumerate(pairs):
        if len(pair) != 2 or pair[0]["positions"] != pair[1]["positions"]:
            raise ConfigError(_INVALID)
        for state, frame in zip(pair, spec["frames"], strict=True):
            _state(state, frame, moving=idx > 0)
        ga, gb = (_matrix(s["gradient"], len(s["symbols"]), 3).ravel() for s in pair)
    gap = pairs[-1][1]["energy"] - pairs[-1][0]["energy"]
    mean = (ga + gb) * 0.5
    normal = ga - gb
    length = float(np.linalg.norm(normal))
    residual = None
    if length > 1e-7:
        tangent = mean - normal * (normal @ mean / length**2)
        residual = float(np.linalg.norm(tangent))
    candidate = (
        data["optimizer_success"] and abs(gap) <= 1e-6 and residual is not None and residual <= 1e-4
    )
    return {
        "summary": "Stationary crossing candidate" if candidate else "Crossing unresolved",
        "candidate": candidate,
        "gap_eh": gap,
        "normal": length,
        "residual": residual,
        "profile": _profile(pairs, list(map(float, range(len(pairs))))),
        "warning": "No projected Hessian or minimum certification."
        " The horizontal axis is optimization history. " + _SPIN_NOTE,
    }


def _scan(spec: Row, rows: list[Row]) -> Row:
    """Bracket sign changes and keep exact sampled zeros separate from interpolation."""
    axis = np.linspace(spec["start"], spec["end"], spec["count"]).tolist()
    points = _profile([rows[i : i + 2] for i in range(0, len(rows), 2)], axis)
    crossings = [p["x"] for p in points if p["gap"] == 0]
    for p, q in pairwise(points):
        if p["gap"] * q["gap"] < 0:
            crossings.append(p["x"] - p["gap"] * (q["x"] - p["x"]) / (q["gap"] - p["gap"]))
    return {
        "profile": points,
        "crossings": sorted(crossings),
        "summary": f"{len(crossings)} zero gaps or sign changes across {len(points)} distances",
        "warning": "Rigid scan with linear interpolation only. A"
        " sign change does not establish an MECP. " + _SPIN_NOTE,
    }


def _binding(rows: list[Row]) -> Row:
    """Report both sign conventions, preserving any change in total spin channel."""
    whole, residue, ligand = rows
    diff = (residue["energy"] + ligand["energy"] - whole["energy"]) * HARTREE_TO_KJMOL
    c, a, b = (s["multiplicity"] - 1 for s in rows)
    conserved = abs(a - b) <= c <= a + b and not (a + b - c) % 2
    return {
        "summary": f"Vertical dissociation {diff:+.3f} kJ/mol",
        "dissociation_kj": diff,
        "binding_kj": -diff,
        "spin_allowed": conserved,
        "warning": ("Fragment spins cannot couple to the parent spin. " if not conserved else "")
        + "Frozen fragment geometries in their own bases."
        " No counterpoise, relaxation, zero-point, solvent or thermal corrections.",
    }


def _active(spec: Row, data: Row) -> Row:
    """Check AVAS dimension, reference populations, determinant count and optimized spin."""
    cas = data["selection"]
    n, e, core, a, b = (cas[k] for k in ("orbitals", "electrons", "core", "alpha", "beta"))
    state = data["rows"][0]
    total = sum(atomic_numbers[s] for s in state["symbols"]) - state["charge"]
    ao = data["ao"]
    occ, vir = cas["occupied_weights"], cas["virtual_weights"]
    if (
        any(type(k) is not int for k in (n, e, core, a, b, ao))
        or not 1 <= ao <= 220
        or not 0 <= core < core + n <= ao
        or not 0 < e < 2 * n
        or 2 * core + e != total
        or not 0 <= b <= a <= n
        or a + b != e
        or a - b != state["multiplicity"] - 1
        or str(cas["determinants"]) != str(math.comb(n, a) * math.comb(n, b))
        or len(cas["ao_labels"]) != ao
        or len(occ) != core + a
        or len(occ) + len(vir) != ao
        or occ[core + b :] != [None] * (a - b)
        or any(not -1e-7 <= _number(v) <= 1.0000001 for v in [*occ[: core + b], *vir])
        or sum(v >= spec["threshold"] for v in occ[: core + b]) != b
        or sum(v >= spec["threshold"] for v in vir) != n - a
        or spec["optimize"] != ("casscf" in cas)
    ):
        raise ConfigError(_INVALID)
    coefficients = _matrix(cas["selected_coefficients"], ao, n)
    if np.linalg.matrix_rank(coefficients) != n:
        raise ConfigError(_INVALID)
    if spec["optimize"]:
        cc = cas["casscf"]
        occupations = cc["occupations"]
        if (
            cc["converged"] is not True
            or n > 8
            or ao > 100
            or not 2 <= cas["determinants"] <= 5000
            or abs(_number(cc["s2"]) - (state["multiplicity"] ** 2 - 1) / 4) > 1e-4
            or len(occupations) != n
            or any(not -1e-6 <= _number(v) <= 2.000001 for v in occupations)
            or abs(sum(occupations) - e) > 1e-5
            or _number(cc["energy"]) > state["energy"] + 1e-6
        ):
            raise ConfigError(_INVALID)
    return {
        "summary": ("CASSCF" if spec["optimize"] else "AVAS selection") + f" · CAS({e},{n})",
        "warning": "All singly occupied MOs are retained. Inspect orbital character and"
        " sensitivity to targets, threshold"
        " and basis before using this space.",
    }


def report(spec: Row, review: Row, data: Row) -> Row:
    """Dispatch by the retained specification and reject incomplete or mismatched evidence."""
    if (
        not review.get("engine_version")
        or any(data[k] != v for k, v in review.items())
        or any(review[k] != spec[k] for k in ("mode", "method", "basis"))
    ):
        raise ConfigError(_INVALID)
    if spec["mode"] == "mecp":
        return _crossing(spec, data)
    rows = data["rows"]
    if len(rows) != len(spec["frames"]):
        raise ConfigError(_INVALID)
    for row, frame in zip(rows, spec["frames"], strict=True):
        _state(row, frame)
    if spec["mode"] == "scan":
        return _scan(spec, rows)
    if spec["mode"] == "binding":
        return _binding(rows)
    return _active(spec, data)
