"""Analyze reviewed electronic states and isotropic exchange models on the desktop.

All matrices use twice-spin integer labels, including local projections. Only the
zero or half magnetization sector is needed to count each multiplet exactly once.
"""

from __future__ import annotations

import math
from itertools import combinations, product
from typing import Any

import numpy as np
from numpy.typing import NDArray

from chemrefine.errors import ConfigError
from chemrefine.quantities import HARTREE_TO_EV, HARTREE_TO_J, HARTREE_TO_KCALMOL

Row = dict[str, Any]
_Matrix = NDArray[np.float64]
# Wavenumbers from the repo's Hartree and exact SI h and c, in cm^-1.
HARTREE_TO_CM = HARTREE_TO_J / (6.62607015e-34 * 299792458 * 100)
_CONVENTION = "H = -2 Σ(i<j) Jij Si·Sj"
_NEAR_KCAL = 1.0
_S2_TOL = 0.10
_COORD_TOL = 1e-7
_ZERO_CM = 1e-7


def patterns(spins: list[int]) -> list[list[int]]:
    """Enumerate once per global reversal. Keep nonnegative M and high spin first."""
    if (
        not 2 <= len(spins) <= 4
        or any(type(s) is not int or not 1 <= s <= 6 for s in spins)
        or sum(spins) > 20
    ):
        raise ConfigError("Use 2 to 4 centers with integer 2S from 1 to 6, totaling at most 20.")
    result = []
    for other in product((1, -1), repeat=len(spins) - 1):
        signs = [1, *other]
        if sum(a * b for a, b in zip(spins, signs, strict=True)) < 0:
            signs = [-s for s in signs]
        result.append(signs)
    return result


def _operators(spins: list[int], js: list[float]) -> tuple[_Matrix, _Matrix]:
    """Build S² and H in the smallest nonnegative M sector of the spin product."""
    labels = list(product(*(range(-s, s + 1, 2) for s in spins)))
    basis = [v for v in labels if sum(v) == sum(spins) % 2]
    index = {v: i for i, v in enumerate(basis)}
    square = np.eye(len(basis)) * (sum(s * (s + 2) for s in spins) / 4)
    h = np.zeros_like(square)
    # 2 Si·Sj = 2 Siz Sjz + Si+ Sj- + Si- Sj+. Fill the transpose separately.
    for (i, j), coupling in zip(combinations(range(len(spins)), 2), js, strict=True):
        for k, state in enumerate(basis):
            a, b = state[i], state[j]
            z = a * b / 2
            square[k, k] += z
            h[k, k] -= coupling * z
            if a == spins[i] or b == -spins[j]:
                continue
            moved = list(state)
            moved[i] += 2
            moved[j] -= 2
            other = index[tuple(moved)]
            scale = (
                math.sqrt((spins[i] - a) * (spins[i] + a + 2) * (spins[j] + b) * (spins[j] - b + 2))
                / 4
            )
            square[k, other] += scale
            square[other, k] += scale
            h[k, other] -= coupling * scale
            h[other, k] -= coupling * scale
    return square, h


def _spectrum(spins: list[int], js: list[float]) -> list[Row]:
    """Resolve S before energies so degeneracy cannot mix different spin labels."""
    square, h = _operators(spins, js)
    eigenvalues, vectors = np.linalg.eigh(square)
    twice = np.rint(np.sqrt(1 + 4 * eigenvalues) - 1).astype(int)
    if not np.allclose(eigenvalues, twice * (twice + 2) / 4, rtol=0, atol=1e-8):
        raise ConfigError("Failed to resolve total-spin sectors.")
    groups: list[tuple[float, int, int]] = []
    for label in np.unique(twice):
        projected = vectors[:, twice == label]
        energy = np.linalg.eigvalsh(projected.T @ h @ projected)
        start, count = float(energy[0]), 1
        for val in energy[1:]:
            if val - start <= _ZERO_CM:
                count += 1
            else:
                groups.append((start, int(label), count))
                start, count = float(val), 1
        groups.append((start, int(label), count))
    if sum((s + 1) * n for _, s, n in groups) != math.prod(x + 1 for x in spins):
        raise ConfigError("The multiplet degeneracies do not span the spin model.")
    e0 = min(e for e, _, _ in groups)
    levels = []
    for e, s, n in sorted(groups):
        gap = e - e0 if e - e0 > _ZERO_CM else 0.0
        levels.append(
            {
                "spin": s / 2,
                "multiplicity": s + 1,
                "copies": n,
                "degeneracy": n * (s + 1),
                "delta_cm": gap,
                "delta_kcal": gap * HARTREE_TO_KCALMOL / HARTREE_TO_CM,
            }
        )
    return sorted(levels, key=lambda item: (item["delta_cm"], item["spin"]))


def _number(x: Any) -> float | None:
    """Exclude booleans, nonfinite values and implausible worker numbers."""
    return float(x) if type(x) in (float, int) and -1e9 <= x <= 1e9 else None


def _same_geometry(spec: Row, row: Row) -> bool:
    """Exchange and vertical comparisons require the exact ordered input geometry."""
    expected = spec["positions"]
    coords = row.get("positions")
    return (
        isinstance(coords, list)
        and len(coords) == len(expected)
        and all(
            isinstance(v, list)
            and len(v) == 3
            and all(
                _number(a) is not None and abs(a - b) <= _COORD_TOL
                for a, b in zip(v, w, strict=True)
            )
            for v, w in zip(coords, expected, strict=True)
        )
    )


def _diagnostics(spec: Row, i: int, row: Row, pattern: list[int]) -> Row:
    """Retain failed rows, distinguishing convergence from quality of spin assignment."""
    warnings: list[str] = []
    spin = (row["multiplicity"] - 1) / 2
    bs = -1 in pattern
    ideal = spin**2 + sum(spec["spins"]) / 2 if bs else spin * (spin + 1)
    s2 = _number(row.get("s2"))
    error = s2 - ideal if s2 is not None else None
    energy = _number(row.get("energy"))
    converged = row.get("converged") is True and energy is not None
    if not converged:
        warnings.append("Missing energy or unconverged calculation.")
    elif not spec["relax"] and not _same_geometry(spec, row):
        warnings.append("The coordinates differ from the ordered input geometry.")
        converged = False
    if row.get("stable") is False:
        warnings.append("The determinant is internally unstable.")
    elif spec["stability"] and row.get("stable") is not True:
        warnings.append("Requested internal stability check unavailable.")
    if error is None or s2 is None or s2 < spin * (spin + 1) - 1e-5:
        warnings.append("Missing or inconsistent spin expectation.")
    elif not bs and abs(error) > _S2_TOL:
        warnings.append("Spin contamination exceeds the 0.10 S² screening threshold.")
    if pattern:
        maximum = sum(spec["spins"]) / 2
        if bs and s2 is not None and s2 > maximum * (maximum + 1) + _S2_TOL:
            warnings.append("The spin expectation exceeds the assumed local-spin model.")
        pops = row.get("populations")
        if (
            not isinstance(pops, list)
            or len(pops) != len(spec["symbols"])
            or any(_number(v) is None for v in pops)
        ):
            warnings.append("Complete atomic spin populations are required.")
        else:
            if abs(sum(pops) - 2 * spin) > 1e-5:
                warnings.append("Atomic spin populations disagree with the requested projection.")
            for site, sign, s in zip(spec["centers"], pattern, spec["spins"], strict=True):
                if sign * pops[site] < 0.2 * s:
                    warnings.append(f"Atom {site + 1} spin is missing, reversed or collapsed.")
    return {
        "row": i,
        "multiplicity": row["multiplicity"],
        "energy": energy,
        "converged": converged,
        "target_s2": ideal,
        "s2_error": error,
        "eligible": not warnings,
        "warnings": warnings,
        "delta_kcal": None,
        "delta_ev": None,
    }


def _fit(spec: Row, rows: list[Row], fit: Row, warnings: list[str]) -> list[float] | None:
    """Fit dimer projected exchange or a collinear pair Hamiltonian in cm^-1."""
    spins = spec["spins"]
    y = np.array([r["energy"] - rows[0]["energy"] for r in rows]) * HARTREE_TO_CM
    if len(spins) == 2:
        denominator = rows[0]["s2"] - rows[1]["s2"]
        fit["denominator"] = denominator
        if denominator < 0.05 * spins[0] * spins[1]:
            warnings.append("High-spin and broken-symmetry S² are not separated reliably.")
            return None
        return [float(y[1] / denominator)]
    # A fitted intercept avoids privileging one determinant as error-free.
    columns = list(combinations(range(len(spins)), 2))
    design = np.array(
        [
            [1.0, *(-p[i] * p[j] * spins[i] * spins[j] / 2 for i, j in columns)]
            for p in spec["patterns"]
        ]
    )
    values, _, rank, singular = np.linalg.lstsq(design, y, rcond=None)
    fit["rank"] = int(rank)
    if rank < design.shape[1]:
        warnings.append("Not enough independent spin patterns to determine all pair couplings.")
        return None
    fit["condition"] = float(singular[0] / singular[-1])
    if fit["condition"] > 1e6:
        warnings.append("Ill-conditioned spin mapping. Coupling estimates withheld.")
        return None
    errors = design @ values - y
    fit["rms_cm"] = float(np.linalg.norm(errors) / math.sqrt(len(errors)))
    fit["max_error_cm"] = float(np.max(np.abs(errors)))
    if len(y) == design.shape[1]:
        warnings.append("Exactly determined fit. No independent residual check is possible.")
    if fit["max_error_cm"] > max(0.10, 0.05 * float(np.ptp(y))):
        warnings.append("The pairwise model does not reproduce the determinant energies.")
        return None
    return [float(j) for j in values[1:]]


def _exchange(spec: Row, rows: list[Row], result: Row) -> None:
    """Withhold exchange and spin levels for an inconsistent set of determinants."""
    centers, spins = spec["centers"], spec["spins"]
    n = len(spins)
    warnings = result["warnings"]
    fit: Row = {
        "method": "Yamaguchi" if n == 2 else "Collinear fit",
        "convention": _CONVENTION,
        "parameters": 1 if n == 2 else math.comb(n, 2) + 1,
        "rank": None,
        "condition": None,
        "rms_cm": None,
        "max_error_cm": None,
        "denominator": None,
        "pairs": [],
        "levels": [],
        "ground_spins": [],
        "gap_cm": None,
    }
    result["exchange"] = fit
    warnings.append("Local spins are assumptions. Spin-orbit coupling and anisotropy are excluded.")
    if not result["complete"]:
        warnings.append("Incomplete pattern set. Pair couplings may be underdetermined.")
        return
    if not all(r["eligible"] for r in result["ranking"]):
        warnings.append("Check the site populations, spin and stability diagnostics in each row.")
        return
    try:
        js = _fit(spec, rows, fit, warnings)
        if js is None:
            return
        levels = _spectrum(spins, js)
    except np.linalg.LinAlgError:
        warnings.append("Numerical decomposition failed. No spin model is assigned.")
        return
    for (i, j), coupling in zip(combinations(centers, 2), js, strict=True):
        kind = "unresolved"
        if abs(coupling) > _ZERO_CM:
            kind = "ferromagnetic" if coupling > 0 else "antiferromagnetic"
        fit["pairs"].append(
            {
                "i": i,
                "j": j,
                "j_cm": coupling,
                "j_kcal": coupling * HARTREE_TO_KCALMOL / HARTREE_TO_CM,
                "kind": kind,
            }
        )
    fit["levels"] = levels
    fit["ground_spins"] = [r["spin"] for r in levels if not r["delta_cm"]]
    fit["gap_cm"] = 0.0 if levels[0]["copies"] > 1 else levels[1]["delta_cm"]
    result["status"] = "fitted"
    result["summary"] = "The fitted model places its minimum at S = " + ", ".join(
        f"{s:g}" for s in fit["ground_spins"]
    )
    if fit["gap_cm"] < 1.0:
        result["summary"] = "The lowest model multiplets are tied or nearly degenerate."
        warnings.append("Less than 1 cm⁻¹ separates the lowest multiplets. Treat as unresolved.")


def analyze(spec: Row, rows: list[Row]) -> Row:
    """Evaluate reviewed rows while keeping broken-symmetry and spin-pure states distinct."""
    magnetic = spec["mode"] == "exchange"
    if magnetic:
        centers = spec["centers"]
        expected = patterns(spec["spins"])
        if (
            spec["relax"]
            or spec["patterns"] != expected
            or len(set(centers)) != len(spec["spins"])
            or len(centers) != len(spec["spins"])
            or any(type(k) is not int or not 0 <= k < len(spec["symbols"]) for k in centers)
        ):
            raise ConfigError("Check magnetic sites, patterns and common geometry.")
        mults = [1 + sum(a * b for a, b in zip(spec["spins"], p, strict=True)) for p in expected]
    else:
        mults = spec["multiplicities"]
        if spec["mode"] != "states" or not mults or len(set(mults)) != len(mults):
            raise ConfigError("Review distinct candidate multiplicities.")
        expected = [[] for _ in mults]
    ranking = []
    for i, row in enumerate(rows):
        if (
            i >= len(expected)
            or row.get("pattern") != expected[i]
            or row.get("multiplicity") != mults[i]
        ):
            raise ConfigError("Worker returned states inconsistent with the reviewed order.")
        ranking.append(_diagnostics(spec, i, row, expected[i]))
    energies = sorted(r["energy"] for r in ranking if r["converged"])
    for item in ranking:
        if item["converged"]:
            diff = item["energy"] - energies[0]
            item["delta_kcal"] = diff * HARTREE_TO_KCALMOL
            item["delta_ev"] = diff * HARTREE_TO_EV
    complete = len(energies) == len(expected)
    result: Row = {
        "mode": spec["mode"],
        "status": "unresolved" if complete else "incomplete",
        "complete": complete,
        "candidate": None,
        "gap_kcal": None,
        "ranking": ranking,
        "exchange": None,
        "summary": "No reliable exchange assignment."
        if magnetic
        else "No reliable state assignment.",
        "warnings": [] if spec["stability"] else ["Internal orbital stability was not checked."],
    }
    if magnetic:
        _exchange(spec, rows, result)
        return result
    ranking.sort(key=lambda r: (not r["converged"], r["energy"] if r["converged"] else 0))
    warnings = result["warnings"]
    warnings.append(
        "Check sensitivity to method, basis, alternative solutions and spin-orbit effects."
    )
    if spec["relax"]:
        warnings.append(
            "Each geometry was relaxed separately. A minimum requires a vibrational check."
        )
        if spec.get("frozen"):
            warnings.append("Frozen coordinates restrict this comparison.")
    else:
        warnings.append("Vertical comparison at the supplied geometry.")
    if len(energies) > 1:
        result["gap_kcal"] = (energies[1] - energies[0]) * HARTREE_TO_KCALMOL
    if not complete:
        warnings.append(
            "At least one requested state is missing, unconverged or geometrically inconsistent."
        )
    elif not all(r["eligible"] for r in ranking):
        warnings.append("Inspect spin and stability diagnostics before comparing states.")
    elif len(mults) == 1:
        result.update(status="single", summary="Single converged state. No ordering was tested.")
    elif result["gap_kcal"] <= _NEAR_KCAL:
        warnings.append("The two lowest states are within 1 kcal/mol. Ordering is unresolved.")
    else:
        result.update(
            status="candidate",
            candidate=ranking[0]["multiplicity"],
            summary=f"Lowest tested multiplicity is {ranking[0]['multiplicity']}.",
        )
    return result
