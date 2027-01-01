"""Rigid metal-site placement of preformed ligands, preserving their atom order and hand."""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist

from chemrefine.errors import ConfigError
from chemrefine.gui import sketch

_Vector = tuple[float, float, float]
_Array = NDArray[np.float64]
_EPS = 1e-8
_NORTH = (0.0, 0.0, 1.0)
_SOUTH = (0.0, 0.0, -1.0)


def _ring(n: int, height: float = 0.0, stagger: float = 0.0) -> list[_Vector]:
    """Number sites counterclockwise about Z with the first at azimuth zero plus stagger."""
    radius = math.sqrt(1 - height**2)
    return [
        (radius * math.cos(a), radius * math.sin(a), height)
        for a in (stagger + math.tau * i / n for i in range(n))
    ]


# Equal edge lengths for both the rings and the links between them.
_PRISM = math.sqrt(3 / 7)
_ANTIPRISM = 1 / math.sqrt(1 + 2 * math.sqrt(2))
GEOMETRIES: dict[str, list[_Vector]] = {
    "linear": _ring(2),
    "bent": _ring(3)[:2],
    "trigonal-planar": _ring(3),
    "tetrahedral": [*_ring(3, -1 / 3), _NORTH],
    "square-planar": _ring(4),
    # Three mutually perpendicular legs. The cap is one centroid direction.
    "piano-stool": [*_ring(3, -math.sqrt(1 / 3)), _NORTH],
    "trigonal-bipyramidal": [*_ring(3), _NORTH, _SOUTH],
    "square-pyramidal": [*_ring(4), _NORTH],
    "octahedral": [*_ring(4), _NORTH, _SOUTH],
    "trigonal-prismatic": [*_ring(3, _PRISM), *_ring(3, -_PRISM)],
    "pentagonal-bipyramidal": [*_ring(5), _NORTH, _SOUTH],
    "square-antiprismatic": [*_ring(4, _ANTIPRISM), *_ring(4, -_ANTIPRISM, math.pi / 4)],
}


def _unit(v: _Array) -> _Array:
    """Normalize a nondegenerate vector."""
    length = float(np.linalg.norm(v))
    if length < _EPS:
        raise ConfigError("Choose distinct sites and check for coincident ligand atoms.")
    return v / length


def _frame(axis: _Array, guide: _Array) -> _Array:
    """Orient a proper orthonormal frame about an axis, with a stable axial fallback."""
    x = _unit(axis)
    z = np.cross(x, guide)
    if np.linalg.norm(z) < _EPS:
        z = np.cross(x, np.eye(3)[np.argmin(np.abs(x))])
    z = _unit(z)
    return np.column_stack((x, np.cross(z, x), z))


def _directions(ligand: sketch.Graph, xyz: _Array, donors: list[int]) -> tuple[_Array, _Array]:
    """Estimate outward substituent directions opposite each donor's available space."""
    neighbours: list[list[int]] = [[] for _ in xyz]
    for i, j, _order in ligand.bonds:
        neighbours[i].append(j)
        neighbours[j].append(i)
    dirs = np.zeros((len(donors), 3))
    cones = np.zeros(len(donors))
    for k, donor in enumerate(donors):
        if len(neighbours[donor]) == 1 and ligand.symbols[donor] in {"O", "S", "Se"}:
            cones[k] = math.pi / 3
        for index in neighbours[donor]:
            dirs[k] += _unit(xyz[index] - xyz[donor])
        # A central ion or symmetric coordination shell has no reliable direction.
        length = np.linalg.norm(dirs[k])
        if length > 0.1:
            dirs[k] /= length
        else:
            dirs[k] = 0
    return dirs, cones


def _pair_targets(sites: _Array, lengths: _Array, span: float) -> _Array:
    """Fit a donor chord to the requested metal distances without stretching the ligand.

    A triangle with the actual donor separation fixes the bite angle. Infeasible
    radii are projected to the nearest feasible pair for a diagnostic preview.
    In the plane of the sites, rotate that triangle to minimize total squared
    disagreement with the two requested site positions, weighting by radius.
    """
    a, b = lengths
    if span > a + b:
        drift = (span - a - b) / 2
        a, b = a + drift, b + drift
    elif span < abs(a - b):
        drift = math.copysign((abs(a - b) - span) / 2, a - b)
        a, b = a - drift, b + drift
    ideal = math.acos(np.clip(sites[0] @ sites[1], -1, 1))
    bite = math.acos(np.clip((a * a + b * b - span * span) / (2 * a * b), -1, 1))
    diff = ideal - bite
    theta = math.atan2(b * b * math.sin(diff), a * a + b * b * math.cos(diff))
    angles = np.array([theta, theta + bite])
    xy = np.column_stack((np.cos(angles), np.sin(angles)))
    return np.asarray((xy * np.array([[a], [b]])) @ _frame(*sites)[:, :2].T, dtype=float)


def _orient(
    coords: _Array, donors: list[int], sites: _Array, lengths: _Array, dirs: _Array, cones: _Array
) -> tuple[_Array, _Array, _Array]:
    """Return centered positions, row-vector base rotation and target translation."""
    source = coords[donors]
    target = sites * lengths[:, None]
    local = coords - source.mean(axis=0)
    if len(donors) == 1:
        direction = dirs[0]
        if not direction.any():
            direction = local[np.argmax(np.linalg.norm(local, axis=1))]
            if not direction.any():
                direction = sites[0]
        frame = _frame(sites[0], sites[0])
        tilt = math.cos(cones[0]) * sites[0] + math.sin(cones[0]) * frame[:, 1]
        rotation = _frame(direction, local.sum(axis=0)) @ _frame(tilt, frame[:, 1]).T
    elif len(donors) == 2:
        chord = source[1] - source[0]
        target = _pair_targets(sites, lengths, float(np.linalg.norm(chord)))
        rotation = (
            _frame(chord, dirs.sum(axis=0)) @ _frame(target[1] - target[0], target.mean(axis=0)).T
        )
    else:
        # Proper Kabsch rotation. Assignments needing a mirror image retain a
        # nonzero residual rather than silently reversing the ligand's stereo.
        try:
            u, singular, vt = np.linalg.svd(local[donors].T @ (target - target.mean(axis=0)))
        except np.linalg.LinAlgError:
            raise ConfigError("A stable donor fit could not be determined.") from None
        if singular[1] <= _EPS * singular[0]:
            raise ConfigError("Choose donors spanning more than a single line.")
        if np.linalg.det(u @ vt) < 0:
            u[:, -1] *= -1
        rotation = u @ vt
    return local, rotation, target.mean(axis=0)


def _rolls(axis: _Array, angles: _Array) -> _Array:
    """Apply positive right-handed twists to row vectors, in degrees."""
    x, y, z = axis
    k = np.array([[0, z, -y], [-z, 0, x], [y, -x, 0]])
    a = np.deg2rad(angles[:, None, None])
    return np.asarray(np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * (k @ k), dtype=float)


def _radii(symbols: list[str]) -> _Array:
    """Use the same van der Waals radii as the desktop fragment builder."""
    from rdkit import Chem

    pt = Chem.GetPeriodicTable()
    return np.array([pt.GetRvdw(pt.GetAtomicNumber(s)) for s in symbols])


def _bite_angles(axes: _Array) -> list[float]:
    """Angles of successive unordered donor pairs in input order."""
    return [math.degrees(math.acos(np.clip(a @ b, -1, 1))) for a, b in combinations(axes, 2)]


def fit_ligand(
    host: sketch.Graph,
    center: int,
    ligand: sketch.Graph,
    donors: list[int],
    vectors: list[tuple[float, float, float]],
    lengths: list[float],
    roll: float = 0.0,
) -> dict[str, Any]:
    """Fit the ordered donors to metal-centered rays using proper rigid transforms.

    Lengths and residuals are in Å. Angles and manual roll are in degrees.
    The score ranks poses heuristically within a search and is not an energy.
    Attached donor-metal pairs are excluded from nonbonded contact metrics.
    Direction errors measure the angular departure of the donor's mean
    substituent vector from the outward ray. For singly-connected O/S/Se
    the heuristic instead uses a bent M-D-X angle of 120 degrees (a cone
    of 60 degrees about the outward ray). Missing directions return null.
    """
    n = len(donors)
    if (
        type(center) is not int
        or not 0 <= center < len(host.symbols)
        or not 1 <= n <= 8
        or len(set(donors)) != n
        or any(type(i) is not int or not 0 <= i < len(ligand.symbols) for i in donors)
        or not math.isfinite(roll)
        or abs(roll) > 360
        or (n > 2 and roll != 0)
    ):
        raise ConfigError("Check donor indices and roll. Only one or two donors allow a twist.")
    try:
        rays = np.asarray(vectors, dtype=float)
        radii = np.asarray(lengths, dtype=float)
    except (ValueError, TypeError, OverflowError):
        raise ConfigError("Check the site directions and metal bond lengths.") from None
    if (
        rays.shape != (n, 3)
        or radii.shape != (n,)
        or not np.isfinite(rays).all()
        or np.max(np.abs(rays)) > 1e6
        or not np.isfinite(radii).all()
        or np.min(radii) < 0.1
        or np.max(radii) > 100
    ):
        raise ConfigError("Supply one finite site direction and positive bond length per donor.")
    sites = np.stack([_unit(v) for v in rays])
    xyz = np.array(ligand.positions)
    if any(np.linalg.norm(a - b) < _EPS for a, b in combinations(sites, 2)) or any(
        np.linalg.norm(xyz[i] - xyz[j]) < _EPS for i, j in combinations(donors, 2)
    ):
        raise ConfigError("Choose distinct sites and noncoincident donor positions.")
    host_xyz = np.array(host.positions)
    metal = host_xyz[center]
    dirs, cones = _directions(ligand, xyz, donors)
    local, rotation, offset = _orient(xyz, donors, sites, radii, dirs, cones)
    fitted = local[donors] @ rotation + offset
    distances = np.linalg.norm(fitted, axis=1)
    if np.min(distances) < _EPS:
        raise ConfigError("The proposed fit would put a donor at the metal center.")
    axes = fitted / distances[:, None]
    delta = fitted - sites * radii[:, None]
    rmsd = math.sqrt(float(np.mean(np.sum(delta**2, axis=1))))
    angles = np.degrees(np.arccos(np.clip(np.sum(axes * sites, axis=1), -1, 1)))
    axis = sites[0] if n == 1 else _unit(fitted[1] - fitted[0])
    samples = np.arange(0.0, 360.0, 15.0) if n <= 2 and len(xyz) > n else np.zeros(1)
    scale = _radii(ligand.symbols)[:, None] + _radii(host.symbols)
    scale[donors, center] = 0.0
    # Bounded overlap penalties across the metal-ligand interface. Contacts
    # one bond out from the donors are naturally closer to the central atom.
    soft = 0.87 * scale
    soft[:, center] *= 0.88
    hard = 0.70 * scale
    hard[:, center] *= 0.93
    known = np.linalg.norm(dirs, axis=1) > 0

    def evaluate(degrees: _Array) -> tuple[_Array, _Array, _Array, _Array, _Array]:
        transforms = rotation @ _rolls(axis, degrees)
        positions = local @ transforms + offset + metal
        dots = np.sum((dirs @ transforms) * axes, axis=2)
        separation = cdist(positions.reshape(-1, 3), host_xyz).reshape(len(degrees), len(xyz), -1)
        overlap = np.maximum(soft - separation, 0.0)
        severity = np.maximum(hard - separation, 0.0)
        errors = np.abs(np.arccos(np.clip(dots, -1, 1)) - cones)
        directional = np.sum((1.0 - np.cos(errors)) * known, axis=1)
        scores = (
            16 * rmsd**2
            + 12 * np.mean((distances - radii) ** 2)
            + 2 * directional / n
            + 15 * np.sum(overlap**2, axis=(1, 2))
            + 50 * np.sum(severity**2, axis=(1, 2))
        )
        return scores, positions, errors, separation, severity

    score, poses, direction, gaps, severe = evaluate(samples)
    # Break roundoff ties consistently for isolated or symmetric ligands.
    best = int(np.argmin(np.round(score, 10)))
    base_angle = float(samples[best])
    if roll:
        score, poses, direction, gaps, severe = evaluate(np.array([base_angle + roll]))
        best = 0
    external = gaps[best][scale > 0]
    return {
        "positions": poses[best].tolist(),
        "score": float(score[best]),
        "rmsd": rmsd,
        "clashes": int(np.count_nonzero(severe[best])),
        "closest": float(external.min()) if external.size else None,
        "distances": distances.tolist(),
        "angles": angles.tolist(),
        "orientation": float(roll),
        "best_roll": base_angle,
        "alternatives": len(samples),
        "direction_errors": [
            math.degrees(value) if defined else None
            for value, defined in zip(direction[best], known, strict=True)
        ],
        "bite_angles": _bite_angles(axes),
        "ideal_bites": _bite_angles(sites),
    }
