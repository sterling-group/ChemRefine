"""Charge and spin bookkeeping and rotation-unique coordination assignments."""

from __future__ import annotations

import math
import re
from collections import Counter
from itertools import combinations, permutations, product
from typing import Any, Literal

import numpy as np
from pydantic import Field

from chemrefine.errors import ConfigError
from chemrefine.gui.coordination import directions
from chemrefine.remote_wire import Record

Row = dict[str, Any]
_GROUP = {
    symbol: group
    for period in (
        "Sc Ti V Cr Mn Fe Co Ni Cu Zn",
        "Y Zr Nb Mo Tc Ru Rh Pd Ag Cd",
        "La Hf Ta W Re Os Ir Pt Au Hg",
    )
    for group, symbol in enumerate(period.split(), 3)
}
_GROUP["Lu"] = 3


class States(Record):
    """Each site has optional oxidation limits. Ligand charges follow the ionic model."""

    metals: str = Field(min_length=1, max_length=128)
    ligands: str = Field(max_length=256)
    charge: int = Field(ge=-24, le=24)


class Isomers(Record):
    """Identical monodentate site labels denote indistinguishable ligands."""

    geometry: Literal[
        "square-planar",
        "tetrahedral",
        "trigonal-bipyramidal",
        "square-pyramidal",
        "trigonal-prismatic",
        "octahedral",
    ]
    labels: str = Field(min_length=1, max_length=128)


def _values(text: str) -> list[int]:
    """Read signed, slash-delimited formal charge alternatives."""
    items = text.split("/")
    if any(not re.fullmatch(r"[+-]?[0-9]{1,2}", item) for item in items):
        raise ConfigError("Use signed whole charges separated by spaces. Use / for alternatives.")
    return sorted({int(item) for item in items})


def _couple(spins: tuple[int, ...]) -> list[int]:
    """Repeated angular momentum addition, tracking all distinct multiplicities."""
    totals = {0}
    for s in spins:
        totals = {k for t in totals for k in range(abs(t - s), t + s + 1, 2)}
    return sorted(t + 1 for t in totals)


def enumerate_states(req: States) -> Row:
    """Enumerate formal d counts and Pauli-allowed spins without asserting a ground state."""
    sites = []
    oxidation = []
    for token in req.metals.split():
        metal, sep, limits = token.partition(":")
        group = _GROUP.get(metal)
        if not group:
            raise ConfigError(
                "Use a group 3-12 symbol, optionally with oxidation limits like Fe:2/3."
            )
        allowed = _values(limits) if sep else list(range(group - 10, group + 1))
        if any(not 0 <= group - z <= 10 for z in allowed):
            raise ConfigError("Each specified formal d count must be between 0 and 10.")
        sites.append(metal)
        oxidation.append(allowed)
    charges = [_values(entry) for entry in req.ligands.split()]
    if (
        not 1 <= len(sites) <= 4
        or len(charges) > 32
        or math.prod(map(len, [*oxidation, *charges])) > 100_000
    ):
        raise ConfigError("Use one to four metals and up to 32 ligands. Narrow the charge ranges.")
    rows = []
    for ligand in product(*charges):
        for z in product(*oxidation):
            if sum(z) + sum(ligand) != req.charge:
                continue
            counts = [_GROUP[s] - v for s, v in zip(sites, z, strict=True)]
            for spins in product(*(range(d % 2, min(d, 10 - d) + 1, 2) for d in counts)):
                rows.append(
                    {
                        "oxidation": list(z),
                        "ligand_charges": list(ligand),
                        "d": counts,
                        "twice": list(spins),
                        "multiplicities": _couple(spins),
                    }
                )
                if len(rows) > 512:
                    raise ConfigError("Over 512 assignments. Restrict oxidation or ligand choices.")
    if not rows:
        raise ConfigError("No charge-balanced assignment. Check metal and ligand charge ranges.")
    return {
        "sites": sites,
        "rows": rows,
        "summary": f"{len(rows)} charge-balanced spin assignments",
        "warning": "Formal ionic counts with closed-shell ligands. Check unusual oxidation"
        " states, ligand radicals and metal-metal bonding before comparing energies.",
    }


def _site_group(geometry: str) -> tuple[list[tuple[int, ...]], tuple[int, ...]]:
    """Collect site permutations preserving pair angles, splitting by orientation in 3D."""
    vectors = np.array(directions(geometry))
    gram = vectors @ vectors.T
    proper = []
    mirror = tuple(range(len(vectors)))
    planar = np.linalg.matrix_rank(vectors) < 3
    for p in permutations(range(len(vectors))):
        rotated = vectors[list(p)]
        if np.allclose(gram, rotated @ rotated.T, atol=1e-8, rtol=0):
            # A planar reflection extends to a proper 3D rotation about an in-plane line.
            if planar or np.linalg.det(vectors.T @ rotated) > 0:
                proper.append(p)
            else:
                mirror = p
    return proper, mirror


def enumerate_isomers(req: Isomers) -> Row:
    """Enumerate proper-rotation orbits, retaining enantiomers and their mirror links."""
    vectors = directions(req.geometry)
    labels = req.labels.split()
    if len(labels) != len(vectors) or any(
        not re.fullmatch(r"[A-Za-z0-9()+-]{1,16}", label) for label in labels
    ):
        raise ConfigError(
            f"Supply {len(vectors)} short ligand names in site order, separated by spaces."
        )
    group, mirror = _site_group(req.geometry)

    def key(order: tuple[str, ...]) -> tuple[str, ...]:
        return min(tuple(order[i] for i in p) for p in group)

    classes = sorted({key(order) for order in set(permutations(labels))})
    pairs = [
        (i, j)
        for i, j in combinations(range(len(labels)), 2)
        if math.dist(vectors[i], vectors[j]) > 1.999999
    ]
    rows = []
    for idx, order in enumerate(classes, 1):
        reflected = key(tuple(order[i] for i in mirror))
        trans = [(order[i], order[j]) for i, j in pairs]
        repeated = any(a == b for a, b in trans)
        pattern = sorted(Counter(order).values())
        name = ""
        if (req.geometry == "square-planar" and pattern == [2, 2]) or (
            req.geometry == "octahedral" and pattern == [2, 4]
        ):
            small = min(set(order), key=order.count)
            name = "trans" if (small, small) in trans else "cis"
        if req.geometry == "octahedral" and pattern == [3, 3]:
            name = "mer" if repeated else "fac"
        rows.append(
            {
                "index": idx,
                "sites": list(order),
                "mirror": classes.index(reflected) + 1,
                "trans": [f"{a}-{b}" for a, b in trans],
                "name": name,
            }
        )
    return {
        "rows": rows,
        "vectors": vectors,
        "rotations": len(group),
        "summary": f"{len(rows)} site assignments under {len(group)} proper rotations",
        "warning": "Ideal monodentate sites only. Mirror partners are kept distinct."
        " Review sterics and relax any proposed structure.",
    }
