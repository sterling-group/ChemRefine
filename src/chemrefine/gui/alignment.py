"""Rigid overlays for two isolated catalog observations in a reviewed atom order."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from chemrefine.catalog_models import Observation
from chemrefine.errors import ConfigError

_Points = NDArray[np.float64]


def _positions(row: Observation, count: int) -> _Points:
    """Apply the desktop viewer's bounds before any geometry arithmetic."""
    if any(row.pbc) or row.cell_angstrom is not None:
        raise ConfigError("Choose two isolated structures without periodic cells.")
    try:
        points = np.asarray(row.positions_angstrom, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise ConfigError("Check that every atom has three Cartesian coordinates.") from None
    if points.shape != (count, 3) or not np.isfinite(points).all() or np.abs(points).max() > 1e5:
        raise ConfigError("Use finite 3D coordinates within ±100,000 Å for each atom.")
    return points


def _indices(rows: list[int], count: int, name: str) -> NDArray[np.intp]:
    """Check one-based UI rows before converting to zero-based array indices."""
    if (
        not isinstance(rows, list)
        or not 1 <= len(rows) <= count
        or any(type(i) is not int or not 1 <= i <= count for i in rows)
        or len(set(rows)) != len(rows)
    ):
        raise ConfigError(f"{name} needs distinct whole atom numbers from 1 to {count}.")
    return np.asarray(rows, dtype=np.intp) - 1


def _correspondence(
    reference: Observation, current: Observation, mapping: list[int] | None
) -> NDArray[np.intp]:
    """Require a full bijection. Element order or proximity cannot establish identity."""
    count = len(reference.symbols)
    if mapping is None:
        first, second = reference.atom_ids, current.atom_ids
        if not first or not second or len(set(first)) != count or set(first) != set(second):
            raise ConfigError("Atom IDs differ or are missing. Review the mapping before fitting.")
        target = {atom: i for i, atom in enumerate(second, 1)}
        mapping = [target[atom] for atom in first]
    order = _indices(mapping, count, "The mapping")
    if len(order) != count:
        raise ConfigError("Map each reference atom to exactly one current atom.")
    ref_mass = reference.isotopes or (0,) * count
    cur_mass = current.isotopes or (0,) * count
    for i, j in enumerate(order):
        if reference.symbols[i] != current.symbols[j] or ref_mass[i] != cur_mass[j]:
            raise ConfigError(
                f"Check reference atom {i + 1} and current atom {j + 1}. "
                "Their elements and isotope labels must match."
            )
    return order


def _fit(reference: _Points, current: _Points, fit: NDArray[np.intp]) -> _Points:
    """Minimize unweighted fit residuals by translation and a proper Kabsch rotation."""
    if len(reference) == 1:
        return reference.copy()
    if len(fit) < min(3, len(reference)):
        raise ConfigError("Use three or more fit atoms, or both atoms for a diatomic molecule.")
    fixed, moving = reference[fit], current[fit]
    target, origin = fixed.mean(axis=0), moving.mean(axis=0)
    try:
        left, singular, right = np.linalg.svd((moving - origin).T @ (fixed - target))
    except np.linalg.LinAlgError:
        raise ConfigError("Cannot determine a stable rotation. Check the fit atoms.") from None
    # A diatomic has no off-axis atoms. Rotation around its axis cannot change the overlay.
    if singular[0] == 0 or (len(fit) >= 3 and singular[1] <= 1e-12 * singular[0]):
        raise ConfigError("Choose distinct fit atoms spanning at least two directions.")
    if np.linalg.det(left @ right) < 0:
        left[:, -1] *= -1
    return (current - origin) @ (left @ right) + target


def align(
    reference: Observation,
    current: Observation,
    *,
    mapping: list[int] | None = None,
    subset: list[int] | None = None,
    pair: list[int] | None = None,
) -> dict[str, Any]:
    """Fit current onto reference and report all distances in ångströms.

    Each entry of mapping names the current row for that reference row. Only omit it
    when the caller has established that both snapshots share an atom-ID namespace.
    All inputs and output indices are one-based. Subset and pair use reference rows.
    """
    count = len(reference.symbols)
    if not 1 <= count <= 1500 or count != len(current.symbols):
        raise ConfigError("Choose structures with the same atom count, up to 1,500 atoms.")
    fixed = _positions(reference, count)
    order = _correspondence(reference, current, mapping)
    mobile = _positions(current, count)[order]
    fit = np.arange(count) if subset is None else _indices(subset, count, "The fit")
    aligned = _fit(fixed, mobile, fit)
    shifts = np.linalg.norm(aligned - fixed, axis=1)
    distance = None
    if pair is not None:
        rows = _indices(pair, count, "The distance")
        if len(rows) != 2:
            raise ConfigError("Select exactly two reference atoms to measure a distance.")
        a, b = rows
        before = float(np.linalg.norm(fixed[a] - fixed[b]))
        after = float(np.linalg.norm(mobile[a] - mobile[b]))
        distance = {"pair": pair, "before": before, "after": after, "delta": after - before}
    return {
        "symbols": list(reference.symbols),
        "reference": fixed.tolist(),
        "aligned": aligned.tolist(),
        "mapping": (order + 1).tolist(),
        "subset": subset,
        "rmsd": float(np.sqrt(np.mean(shifts**2))),
        "fit_rmsd": float(np.sqrt(np.mean(shifts[fit] ** 2))),
        "max_displacement": float(shifts.max()),
        "displacements": shifts.tolist(),
        "distance": distance,
    }
