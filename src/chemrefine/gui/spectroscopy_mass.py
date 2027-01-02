"""Nominal isotope envelopes with exact centroids and mass-conserving fragment hypotheses."""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache
from typing import Any

import numpy as np
from ase.data import atomic_numbers
from numpy.typing import NDArray
from scipy.constants import physical_constants

from chemrefine.errors import ConfigError

Row = dict[str, Any]
Array = NDArray[np.float64]
_ELECTRON = float(physical_constants["electron mass in u"][0])


def composition(formula: str) -> Counter[str]:
    """Read simple, explicit ion composition. Never add hydrogen or infer an adduct."""
    elements: Counter[str] = Counter()
    if not re.fullmatch(r"(?:[A-Z][a-z]?(?:[1-9][0-9]{0,2})?)+", formula):
        raise ConfigError("Supply an elemental ion formula such as C2H7O, including adduct atoms.")
    for name, n in re.findall(r"([A-Z][a-z]?)([0-9]*)", formula):
        if not atomic_numbers.get(name):
            raise ConfigError("Unknown element in ion formula.")
        elements[name] += int(n or 1)
    if sum(elements.values()) > 500:
        raise ConfigError("Use up to 500 atoms in the ion formula.")
    return elements


def _formula(counts: Counter[str]) -> str:
    """Canonicalize compositions in Hill order, including carbon-free formulas."""
    names = sorted(counts)
    if "C" in counts:
        names = [k for k in ("C", "H") if k in counts] + [k for k in names if k not in {"C", "H"}]
    return "".join(k + (str(counts[k]) if counts[k] > 1 else "") for k in names)


@lru_cache(maxsize=120)
def _isotopes(symbol: str) -> tuple[int, Array, Array, float]:
    """Read natural isotope probabilities and exact masses from the installed data table."""
    from rdkit import Chem

    table = Chem.GetPeriodicTable()
    z = atomic_numbers[symbol]
    items = [
        (i, table.GetAbundanceForIsotope(z, i), table.GetMassForIsotope(z, i))
        for i in range(1, 302)
        if table.GetAbundanceForIsotope(z, i) > 0
    ]
    if not items or any(a <= 0 or m <= 0 for _, a, m in items):
        raise ConfigError(f"No natural isotope distribution is available for {symbol}.")
    start = items[0][0]
    prob = np.zeros(items[-1][0] - start + 1)
    mass = np.zeros_like(prob)
    for i, a, m in items:
        prob[i - start] = a
        mass[i - start] = m
    prob /= prob.sum()
    return start, prob, mass * prob, float(mass[np.argmax(prob)])


def _mass(counts: Counter[str]) -> float:
    """Sum the most abundant isotope of each atom in the specified composition."""
    return math.fsum(_isotopes(s)[3] * n for s, n in counts.items())


def _mz(mass: float, z: int) -> float:
    """Account for missing or excess electrons at the signed charge."""
    return (mass - z * _ELECTRON) / abs(z)


def envelope(counts: Counter[str], z: int) -> Row:
    """Convolve abundance and first mass moments without enumerating isotopologues."""
    from rdkit import rdBase

    if z == 0 or abs(z) > 8:
        raise ConfigError("Choose a nonzero ion charge from -8 to +8.")
    p = np.ones(1)
    moment = np.zeros(1)
    first = 0
    for name, n in sorted(counts.items()):
        start, kernel, weighted, _ = _isotopes(name)
        first += start * n
        for _ in range(n):
            moment = np.convolve(moment, kernel) + np.convolve(p, weighted)
            p = np.convolve(p, kernel)
    entries = []
    for i in np.flatnonzero(p >= 1e-12):
        centroid = float(moment[i] / p[i])
        entries.append(
            {
                "x": _mz(centroid, z),
                "strength": float(100 * p[i] / p.max()),
                "label": f"Nominal mass {first + int(i)}",
                "probability": float(p[i]),
                "details": f"{100 * p[i]:.6g}% natural abundance",
            }
        )
    return {
        "entries": entries,
        "mono": _mz(_mass(counts), z),
        "retained": float(p[p >= 1e-12].sum()),
        "charge": z,
        "formula": _formula(counts),
        "table": rdBase.rdkitVersion,
    }


def _cleavages(smiles: str, counts: Counter[str]) -> dict[str, list[str]]:
    """Cut each non-ring heavy-atom single bond in a neutral, unlabeled graph once."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if (
        mol is None
        or len(Chem.GetMolFrags(mol)) != 1
        or mol.GetNumAtoms() > 120
        or any(
            a.GetIsotope() or a.GetFormalCharge() or a.GetNumRadicalElectrons()
            for a in mol.GetAtoms()
        )
    ):
        raise ConfigError("Use one neutral, closed-shell, unlabeled structure of up to 120 atoms.")
    graph = Chem.AddHs(mol)
    symbols = [atom.GetSymbol() for atom in graph.GetAtoms()]
    if Counter(symbols) != counts:
        raise ConfigError("Cleavage analysis requires the same neutral composition as the ion.")
    fragments: dict[str, list[str]] = {}
    for bond in graph.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if bond.IsInRing() or bond.GetBondTypeAsDouble() != 1.0 or "H" in (symbols[a], symbols[b]):
            continue
        cut = Chem.RWMol(graph)
        cut.RemoveBond(a, b)
        for side in Chem.GetMolFrags(cut):
            formula = _formula(Counter(symbols[k] for k in side))
            fragments.setdefault(formula, []).append(f"{symbols[a]}{a + 1}-{symbols[b]}{b + 1}")
    return fragments


def fragments(
    counts: Counter[str], z: int, candidates: str, smiles: str, observed: Array, tolerance: float
) -> list[Row]:
    """Match possible product ions with unchanged charge against measured centroids."""
    matches = _cleavages(smiles, counts) if smiles else {}
    for formula in candidates.split():
        matches.setdefault(_formula(composition(formula)), [])
        if len(matches) > 256:
            raise ConfigError("Use at most 256 distinct fragment hypotheses.")
    rows = []
    for formula, cuts in matches.items():
        part = composition(formula)
        if not part < counts:
            raise ConfigError("Each fragment formula must be a proper subset of the ion formula.")
        loss = counts - part
        x = _mz(_mass(part), z)
        row = {
            "fragment": formula,
            "x": x,
            "loss": _formula(loss),
            "loss_mass": _mass(loss),
            "bonds": cuts,
            "observed": None,
            "ppm": None,
        }
        if len(observed):
            nearest = float(observed[np.argmin(np.abs(observed - x))])
            delta = (nearest - x) * 1e6 / x
            if abs(delta) <= tolerance:
                row.update(observed=nearest, ppm=delta)
        rows.append(row)
    return sorted(rows, key=lambda r: r["x"], reverse=True)
