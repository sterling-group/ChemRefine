"""Molden vibrational tables and Cartesian displacement diagnostics for playback."""

from __future__ import annotations

import re
from itertools import combinations
from typing import Any

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from numpy.typing import NDArray
from scipy.spatial.distance import pdist

from chemrefine.errors import ConfigError
from chemrefine.gui.visual_fields import scalar
from chemrefine.quantities import BOHR_TO_ANGSTROM

Row = dict[str, Any]
Array = NDArray[np.float64]


def _sections(text: str) -> dict[str, list[str]]:
    """Extract only the geometry, frequency, normal coordinate and intensity blocks."""
    sections: dict[str, list[str]] = {}
    current = ""
    for raw in text.lstrip("\ufeff").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            current = line.upper()
            if current in ("[FREQ]", "[INT]", "[FR-COORD]", "[FR-NORM-COORD]"):
                if current in sections:
                    raise ConfigError("Choose a single set of Molden vibration sections.")
                sections[current] = []
        elif current in sections:
            sections[current].append(line)
    if len(sections) != 4:
        raise ConfigError("Molden analysis needs FREQ, FR-COORD, FR-NORM-COORD and INT.")
    return sections


def _projection(
    symbols: list[str], points: Array, displacement: Array, pairs: list[tuple[int, int]]
) -> str:
    """Describe the largest first-order length change and most mobile atom."""
    site = int(np.argmax(np.linalg.norm(displacement, axis=1)))
    text = f"Largest displacement {symbols[site]}{site + 1}"
    best = 0.0
    label = ""
    for a, b in pairs:
        d = points[a] - points[b]
        slope = abs(float((displacement[a] - displacement[b]) @ d) / np.linalg.norm(d))
        if slope > best:
            best = slope
            label = f"{symbols[a]}{a + 1}-{symbols[b]}{b + 1}"
    if best > 1e-4:
        text += f" · largest bond projection {label} ({best:.3f})"
    return text


def molden(text: str, raman: bool, scale: float) -> tuple[list[Row], Row]:
    """Read matching real modes in file order, converting the standard Bohr geometry."""
    try:
        sections = _sections(text)
        atom_lines = [v.split() for v in sections["[FR-COORD]"]]
        n = len(atom_lines)
        freq = [scalar(s) for s in sections["[FREQ]"]]
        intensity = [s.split() for s in sections["[INT]"]]
        if not 2 <= n <= 160 or not 1 <= len(freq) <= 3 * n or len(freq) != len(intensity):
            raise ValueError
        if any(len(v) != 4 or not atomic_numbers.get(v[0].capitalize()) for v in atom_lines):
            raise ValueError
        symbols = [v[0].capitalize() for v in atom_lines]
        points = np.array([[scalar(c) for c in v[1:]] for v in atom_lines]) * BOHR_TO_ANGSTROM
        if pdist(points).min() < 0.25 or np.abs(points).max() > 1e4:
            raise ValueError
        pairs = [
            (a, b)
            for a, b in combinations(range(n), 2)
            if np.linalg.norm(points[a] - points[b])
            < 1.18
            * (
                covalent_radii[atomic_numbers[symbols[a]]]
                + covalent_radii[atomic_numbers[symbols[b]]]
            )
        ]
        source = sections["[FR-NORM-COORD]"]
        if len(source) != (n + 1) * len(freq) or len(pairs) > n * 6:
            raise ValueError
        if raman and any(len(v) != 2 for v in intensity):
            raise ConfigError("Raman analysis needs the second INT column for every mode.")
        entries = []
        for i, nu in enumerate(freq):
            block = source[i * (n + 1) : (i + 1) * (n + 1)]
            if not re.fullmatch(rf"vibration\s+{i + 1}", block[0], re.IGNORECASE):
                raise ValueError
            vectors = np.array([[scalar(c) for c in v.split()] for v in block[1:]])
            if vectors.shape != (n, 3) or len(intensity[i]) not in (1, 2):
                raise ValueError
            strengths = [scalar(v) for v in intensity[i]]
            if nu <= 0:
                continue
            size = float(np.linalg.norm(vectors, axis=1).max())
            if size < 1e-12 or min(strengths) < 0 or nu > 1e5:
                raise ValueError
            vectors /= size
            entries.append(
                {
                    "x": nu * scale,
                    "strength": strengths[int(raman)],
                    "unscaled": nu,
                    "label": f"Mode {i + 1}",
                    "vectors": vectors.tolist(),
                    "details": _projection(symbols, points, vectors, pairs),
                }
            )
        if not entries:
            raise ConfigError("No positive-frequency normal modes in the supplied data.")
        return entries, {
            "symbols": symbols,
            "positions": points.tolist(),
            "guides": pairs,
            "excluded": [v for v in freq if v <= 0],
        }
    except (TypeError, ValueError, IndexError):
        raise ConfigError(
            "Check Molden units, row counts, mode numbering and displacements."
        ) from None
