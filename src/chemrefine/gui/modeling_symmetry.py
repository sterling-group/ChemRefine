"""Finite molecular symmetry operations verified against atom labels and connectivity."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator
from typing import Any

import numpy as np
from pydantic import Field

from chemrefine.errors import ConfigError
from chemrefine.gui import sketch
from chemrefine.gui.modeling_geometry import Structure

Row = dict[str, Any]


class Symmetry(Structure):
    """Recompute candidate operations on the exact submitted geometry before projection."""

    tolerance: float = Field(ge=1e-5, le=0.3, allow_inf_nan=False)
    operation: int | None = Field(default=None, ge=0, lt=64)


def _candidates(x: Any) -> Iterator[tuple[str, int, Any, Any]]:
    """Search principal directions, atom axes, bisectors and pair plane normals."""
    eye = np.eye(3)
    yield "Inversion", 2, np.zeros(3), -eye
    _, vectors = np.linalg.eigh(x.T @ x)
    sample = x[np.argsort(-np.linalg.norm(x, axis=1))[:10]]
    axes = [*vectors.T, *sample]
    for a, b in itertools.combinations(sample, 2):
        axes.extend((a - b, a + b, np.cross(a, b)))
    seen: list[Any] = []
    for axis in axes:
        norm = np.linalg.norm(axis)
        if norm < 1e-7:
            continue
        unit = axis / norm
        if seen and np.max(np.abs(np.asarray(seen) @ unit)) > 1 - 1e-9:
            continue
        seen.append(unit)
        outer = np.outer(unit, unit)
        yield "Mirror", 2, unit, eye - 2 * outer
        u, v, w = unit
        skew = np.array([[0, -w, v], [w, 0, -u], [-v, u, 0]])
        for order in (2, 3, 4, 5, 6):
            angle = 2 * math.pi / order
            c = math.cos(angle)
            yield f"C{order}", order, unit, c * eye + (1 - c) * outer + math.sin(angle) * skew


def _connectivity(g: sketch.Graph) -> Any:
    """Represent covalent orders, directed coordination and grouped faces distinctly."""
    matrix = np.zeros((len(g.symbols), len(g.symbols)))
    for i, j, k in g.bonds:
        matrix[i, j] = matrix[j, i] = k
    for i, j in g.dative or []:
        matrix[i, j], matrix[j, i] = 4, 5
    for face in g.haptic or []:
        matrix[face.atoms, face.metal] = 6
        matrix[face.metal, face.atoms] = 7
    return matrix


def find_operations(req: Symmetry) -> tuple[list[Row], sketch.Graph]:
    """Test cyclic generators and optionally average the coordinates over one cyclic group."""
    g = req.molecule()
    n = len(g.symbols)
    if n < 2:
        raise ConfigError("Choose at least two distinct sites to test symmetry.")
    from scipy.spatial import cKDTree

    coords = np.asarray(g.positions)
    center = coords.mean(axis=0)
    x = coords - center
    tree = cKDTree(x)
    if tree.query_pairs(1e-6):
        raise ConfigError("Separate coincident sites before testing symmetry.")
    zeros = [0] * n
    tags = [(a[:3] if a else ()) for a in (g.hints.attributes if g.hints else [()] * n)]
    labels = list(zip(g.symbols, g.charges or zeros, g.isotopes or zeros, tags, strict=True))
    edges = _connectivity(g)
    ids = np.arange(n)
    found: list[Row] = []
    projections: list[Any] = []
    for name, order, axis, matrix in _candidates(x):
        gaps, indices = tree.query(x @ matrix.T)
        if np.max(gaps) > req.tolerance or len(np.unique(indices)) != n:
            continue
        if any(labels[i] != labels[j] for i, j in enumerate(indices)):
            continue
        if not np.array_equal(edges, edges[np.ix_(indices, indices)]):
            continue
        if g.haptic:
            faces = {(f.metal, frozenset(f.atoms)) for f in g.haptic}
            if any(
                (indices[m], frozenset(indices[list(group)])) not in faces for m, group in faces
            ):
                continue
        orbit = ids
        for _ in range(order):
            orbit = orbit[indices]
        if not np.array_equal(orbit, ids):
            continue
        # Bring each member back to its reference orientation before averaging.
        projected = x.copy()
        op = np.eye(3)
        orbit = ids
        for _ in range(1, order):
            orbit = orbit[indices]
            op = op @ matrix
            projected += x[orbit] @ op
        projected /= order
        if np.max(np.linalg.norm(projected - x, axis=1)) > req.tolerance:
            continue
        found.append({"name": name, "axis": axis.tolist(), "error": float(np.max(gaps))})
        projections.append(projected + center)
    order_ids = sorted(range(len(found)), key=lambda k: found[k]["error"])
    selected: list[int] = []
    for k in order_ids:
        if any(
            found[j]["name"] == found[k]["name"]
            and abs(float(np.dot(found[j]["axis"], found[k]["axis"]))) > 0.998
            for j in selected
        ):
            continue
        selected.append(k)
        if len(selected) == 64:
            break
    if req.operation is not None:
        if req.operation >= len(selected):
            raise ConfigError("Recheck the geometry before selecting a symmetry operation.")
        xyz = projections[selected[req.operation]]
        g = sketch.Graph.model_validate(
            {**g.model_dump(), "positions": [tuple(p) for p in xyz.tolist()]}
        )
    return [found[k] for k in selected], g
