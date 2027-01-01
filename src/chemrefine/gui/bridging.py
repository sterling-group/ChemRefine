"""Rigid shared-donor and spanning ligand placement on fixed transition metals."""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from chemrefine.errors import ConfigError
from chemrefine.gui import ligands, sketch

_Array = NDArray[np.float64]
_Vec = tuple[float, float, float]
_EPS = 1e-8

# Distances are editable construction guides, independent of the host's oxidation state.
# Each pair indexes a SINGLE molecule, even where both sites use the very same atom.
_LIBRARY = (
    ("chloride", "Chloride", "[Cl-]", (0, 0), 2.35),
    ("bromide", "Bromide", "[Br-]", (0, 0), 2.50),
    ("iodide", "Iodide", "[I-]", (0, 0), 2.65),
    ("hydride", "Hydride", "[H-]", (0, 0), 1.75),
    ("hydroxide", "Hydroxide", "[OH-]", (0, 0), 2.00),
    ("oxide", "Oxide", "[O-2]", (0, 0), 1.90),
    ("sulfide", "Sulfide", "[S-2]", (0, 0), 2.30),
    ("methylthiolate", "Methylthiolate", "[S-]C", (0, 0), 2.30),
    ("co", "Carbonyl", "[C-]#[O+]", (0, 0), 1.90),
    ("acetate", "Acetate", "[O-]C(=O)C", (0, 2), 1.96),
    ("formate", "Formate", "[O-]C=O", (0, 2), 2.00),
    ("pyrazolate", "Pyrazolate", "[n-]1nccc1", (0, 1), 2.00),
    ("bipyridyl", "4,4'-Bipyridine", "n1ccc(-c2ccncc2)cc1", (0, 7), 2.10),
)


def library() -> list[dict[str, Any]]:
    """Describe each free ligand once, with one donor index per coordinated metal."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    options: Any = Chem.SmilesParserParams()
    options.removeHs = False
    result = []
    for code, name, smiles, donors, length in _LIBRARY:
        mol = Chem.MolFromSmiles(smiles, options)
        result.append(
            {
                "id": code,
                "name": name,
                "smiles": smiles,
                "donors": list(donors),
                "shared": donors[0] == donors[1],
                "lengths": [length, length],
                "formula": CalcMolFormula(mol),
                "charge": Chem.GetFormalCharge(mol),
            }
        )
    return result


def prepare(code: str) -> sketch.Graph:
    """Generate a free conformer with no restraint folding it toward a single metal."""
    for key, _, smiles, donors, _ in _LIBRARY:
        if key == code:
            # A single initial donor bypasses all chelate-folding restraints.
            return ligands.prepare("custom", smiles, [donors[0]])[0]
    raise ConfigError("Select an available bridging ligand.")


def _unit(v: _Array) -> _Array:
    """Reject a missing direction rather than fabricating a metal or site axis."""
    distance = float(np.linalg.norm(v))
    if distance < _EPS:
        raise ConfigError("Separate coincident atoms and select defined site directions.")
    return v / distance


def _frame(x: _Array, reference: _Array) -> _Array:
    """Form a right-handed orthonormal frame with a stable axial fallback."""
    x = _unit(x)
    y = reference - (reference @ x) * x
    if np.linalg.norm(y) < _EPS:
        y = np.eye(3)[np.argmin(np.abs(x))]
        y -= x * (x @ y)
    y = _unit(y)
    return np.column_stack((x, y, np.cross(x, y)))


def _circle(axis: _Array, radial: _Array, radius: float, foot: _Array, blockers: _Array) -> _Array:
    """Select a point on a sphere-intersection circle, resolving ties by clearance."""
    if np.linalg.norm(radial) > _EPS:
        return foot + radius * _unit(radial)
    basis = _frame(axis, radial)[:, 1:]
    phi = np.deg2rad(np.arange(0.0, 360.0, 15.0))
    ring = foot + radius * np.column_stack((np.cos(phi), np.sin(phi))) @ basis.T
    if not len(blockers):
        return np.asarray(ring[0])
    return np.asarray(ring[np.argmax(np.round(cdist(ring, blockers).min(axis=1), 8))])


def _shared(metals: _Array, lengths: _Array, targets: _Array, blockers: _Array) -> _Array:
    """Solve the intersection of two or three metal-centred distance spheres."""
    a, b = metals[:2]
    x = _unit(b - a)
    d = np.linalg.norm(b - a)
    p = (d * d + lengths[0] ** 2 - lengths[1] ** 2) / (2 * d)
    foot = a + p * x
    r2 = lengths[0] ** 2 - p * p
    if len(metals) == 2:
        if r2 < -_EPS:
            raise ConfigError("The two metal-donor distances cannot span these centres.")
        offset = targets.mean(axis=0) - foot
        return _circle(x, offset - (offset @ x) * x, math.sqrt(max(0, r2)), foot, blockers)
    w = metals[2] - a
    # Noncollinear metal positions define a unique reference plane.
    normal = _unit(np.cross(x, w))
    y = np.cross(normal, x)
    q = (w @ w + lengths[0] ** 2 - lengths[2] ** 2 - 2 * p * (w @ x)) / (2 * (w @ y))
    if r2 - q * q < -_EPS:
        raise ConfigError("The three metal-donor distance spheres have no common point.")
    foot += q * y
    height2 = r2 - q * q
    delta = normal * math.sqrt(0.0 if height2 < 1e-12 else height2)
    options = np.array([foot + delta, foot - delta])
    cost = np.sum((options[:, None] - targets) ** 2, axis=(1, 2))
    if len(blockers):
        cost += 20 * np.sum(np.maximum(2.0 - cdist(options, blockers), 0.0) ** 2, axis=1)
    return np.asarray(options[np.argmin(cost.round(10))])


def _span(metals: _Array, lengths: _Array, targets: _Array, span: float) -> _Array:
    """Match a rigid donor chord to two metal spheres without stretching the ligand.

    With a chosen chord direction, subtracting the chord from the second sphere
    reduces the problem to a shared point. Limit the preferred direction to
    feasible cone angles using the triangle inequalities.
    """
    base = metals[1] - metals[0]
    axis = _unit(base)
    d = float(np.linalg.norm(base))
    lo, hi = max(abs(d - span), abs(lengths[0] - lengths[1])), min(d + span, sum(lengths))
    if span < _EPS or lo > hi + _EPS:
        raise ConfigError("The donor separation is incompatible with the metal distances.")
    ray = targets[1] - targets[0]
    frame = _frame(axis, ray)
    wanted = axis if np.linalg.norm(ray) < _EPS else _unit(ray)
    delta = np.clip(np.linalg.norm(base - span * wanted), lo, hi)
    cosine = np.clip((d * d + span * span - delta * delta) / (2 * d * span), -1.0, 1.0)
    chord = span * (cosine * axis + math.sqrt(max(0.0, 1 - cosine**2)) * frame[:, 1])
    t = targets.copy()
    t[1] -= chord
    if delta < _EPS:
        direction = t.mean(axis=0) - metals[0]
        point = metals[0] + lengths[0] * (
            _unit(direction) if np.linalg.norm(direction) > _EPS else frame[:, 1]
        )
    else:
        shifted = metals.copy()
        shifted[1] -= chord
        point = _shared(shifted, lengths, t, np.empty((0, 3)))
    return np.stack([point, point + chord])


def _triple(
    donors: _Array, metals: _Array, lengths: _Array, targets: _Array
) -> tuple[_Array, _Array]:
    """Refine the rigid pose of three distinct donors from a proper least-squares alignment."""
    recentered = donors - donors.mean(axis=0)
    left, singular, right = np.linalg.svd(recentered.T @ (targets - targets.mean(axis=0)))
    if singular[1] < _EPS:
        raise ConfigError("Choose three noncollinear donors and distinct site targets.")
    # The final singular axis has arbitrary orientation for a planar triangle.
    left[:, -1] *= np.sign(np.linalg.det(left @ right))
    initial = left @ right
    start = targets.mean(axis=0)

    def residual(v: _Array) -> _Array:
        """Favor the metal distances while matching the specified site directions."""
        trial = recentered @ initial @ Rotation.from_rotvec(v[:3]).as_matrix() + start + v[3:]
        errors = np.linalg.norm(trial - metals, axis=1) - lengths
        return np.concatenate(((trial - targets).ravel(), 20 * errors))

    opt = least_squares(residual, np.zeros(6), max_nfev=24)
    if not opt.success or np.max(np.abs(opt.fun[-3:])) > 5:
        raise ConfigError("No stable rigid fit within 0.25 Å. Change the sites or ligand.")
    return initial @ Rotation.from_rotvec(opt.x[:3]).as_matrix(), start + opt.x[3:]


def _pose(
    xyz: _Array,
    donors: list[int],
    metals: _Array,
    lengths: _Array,
    targets: _Array,
    blockers: _Array,
    manual: float | None = None,
) -> tuple[_Array, _Array]:
    """Resolve bridge points and sample only twists preserving all contacts."""
    source = xyz[donors]
    local = xyz - source.mean(axis=0)
    if len(set(donors)) == 1:
        point = _shared(metals, lengths, targets, blockers)
        if len(xyz) == 1:
            return point[None, None], np.zeros(1)
        axis = point - metals.mean(axis=0)
        if np.linalg.norm(axis) < _EPS:
            plane = np.cross(metals[1] - metals[0], metals[-1] - metals[0])
            axis = (
                plane
                if np.linalg.norm(plane) > _EPS
                else _frame(metals[1] - metals[0], plane)[:, 1]
            )
        direction = local.sum(axis=0)
        if np.linalg.norm(direction) < _EPS:
            direction = local[np.argmax(np.linalg.norm(local, axis=1))]
        other = _frame(direction, local[np.argmax(np.linalg.norm(local, axis=1))])
        rotation = other @ _frame(axis, metals[1] - metals[0]).T
    elif len(donors) == 2:
        chord = source[1] - source[0]
        pair = _span(metals, lengths, targets, float(np.linalg.norm(chord)))
        point = pair.mean(axis=0)
        axis = pair[1] - pair[0]
        rotation = _frame(chord, local.sum(axis=0)) @ _frame(axis, point - metals.mean(axis=0)).T
    else:
        rotation, point = _triple(source, metals, lengths, targets)
        return (local @ rotation + point)[None], np.zeros(1)
    degrees = np.arange(0.0, 360.0, 15.0) if manual is None else np.array([manual])
    twists = Rotation.from_rotvec(np.deg2rad(degrees[:, None]) * _unit(axis)).as_matrix()
    return local @ rotation @ twists.transpose(0, 2, 1) + point, degrees


def _radii(symbols: list[str]) -> _Array:
    """Atom-specific van der Waals radii in angstroms."""
    from rdkit import Chem

    pt = Chem.GetPeriodicTable()
    return np.array([pt.GetRvdw(pt.GetAtomicNumber(s)) for s in symbols])


def _contact_scores(
    poses: _Array, host: _Array, scale: _Array, centers: list[int]
) -> tuple[_Array, _Array, _Array]:
    """Score only nonbonded interface pairs, with a smaller envelope at metal atoms."""
    distances = cdist(poses.reshape(-1, 3), host).reshape(len(poses), len(poses[0]), -1)
    soft, hard = scale * 0.87, scale * 0.70
    soft[:, centers] *= 0.88
    hard[:, centers] *= 0.93
    overlap = np.maximum(soft - distances, 0.0)
    severe = np.maximum(hard - distances, 0.0)
    scores = np.sum(15 * overlap**2 + 50 * severe**2, axis=(1, 2))
    return scores, distances, severe


def fit_bridge(
    host: sketch.Graph,
    centers: list[int],
    ligand: sketch.Graph,
    donors: list[int],
    vectors: list[_Vec],
    lengths: list[float],
    roll: float = 0.0,
) -> dict[str, Any]:
    """Place a single ligand at two or three ordered metal sites.

    Repeat the same donor index for a shared atom, or use distinct indices
    in matching metal order. Coordinates, distances and RMSD are in Å. The
    manual twist is in degrees relative to the best automatic roll. All
    fitted poses preserve the ligand's original internal distances and hand.
    """
    n = len(centers)
    if (
        n not in (2, 3)
        or len(set(centers)) != n
        or any(
            type(i) is not int
            or not 0 <= i < len(host.symbols)
            or not sketch.is_metal(host.symbols[i])
            for i in centers
        )
        or len(donors) != n
        or any(type(i) is not int or not 0 <= i < len(ligand.symbols) for i in donors)
        or len(set(donors)) not in (1, n)
        or not math.isfinite(roll)
        or abs(roll) > 360
        or (len(set(donors)) == 3 and roll)
    ):
        raise ConfigError("Use two or three distinct metals and a shared or ordered donor set.")
    ligands.validate_ligand(ligand, list(dict.fromkeys(donors)))
    try:
        rays = np.asarray(vectors, dtype=float)
        requested = np.asarray(lengths, dtype=float)
    except (ValueError, TypeError, OverflowError):
        raise ConfigError("Check the bridge site directions and metal-donor lengths.") from None
    if (
        rays.shape != (n, 3)
        or requested.shape != (n,)
        or not np.isfinite(rays).all()
        or not np.isfinite(requested).all()
        or np.max(np.abs(rays)) > 1e6
        or np.min(requested) < 0.5
        or np.max(requested) > 5
    ):
        raise ConfigError("Supply one direction and a distance from 0.5 to 5 Å per metal.")
    xyz = np.asarray(host.positions)
    metals = xyz[centers]
    if any(math.dist(a, b) < 0.32 for a, b in combinations(metals, 2)):
        raise ConfigError("Separate coincident metal centres before fitting a bridge.")
    sites = np.stack([_unit(ray) for ray in rays])
    targets = metals + sites * requested[:, None]
    other = np.delete(xyz, centers, axis=0)
    local = np.asarray(ligand.positions)
    poses, degrees = _pose(local, donors, metals, requested, targets, other)
    scale = _radii(ligand.symbols)[:, None] + _radii(host.symbols)
    scale[donors, centers] = 0
    scores, gaps, severe = _contact_scores(poses, xyz, scale, centers)
    best = int(np.argmin(scores.round(9)))
    base = float(degrees[best])
    if roll and len(degrees) > 1:
        poses, _ = _pose(local, donors, metals, requested, targets, other, base + roll)
        scores, gaps, severe = _contact_scores(poses, xyz, scale, centers)
        best = 0
    actual = poses[best][donors]
    arms = actual - metals
    distances = np.linalg.norm(arms, axis=1)
    unit = arms / distances[:, None]
    angles = np.degrees(
        np.arctan2(np.linalg.norm(np.cross(unit, sites), axis=1), np.sum(unit * sites, axis=1))
    )
    errors = distances - requested
    rmsd = math.sqrt(float(np.mean(np.sum((actual - targets) ** 2, axis=1))))
    shared = len(set(donors)) == 1
    bridge_angles = (
        [math.degrees(math.acos(np.clip(a @ b, -1.0, 1.0))) for a, b in combinations(unit, 2)]
        if shared
        else []
    )
    external = gaps[best][scale > 0]
    clashes = int(np.count_nonzero(severe[best]))
    strained = bool(rmsd > 0.4 or np.max(angles) > 22 or np.max(np.abs(errors)) > 0.15)
    notes = []
    if strained:
        notes.append("The bridge departs from the requested sites. Inspect distances and angles.")
    if clashes:
        notes.append(f"{clashes} short contacts with the scaffold. Try different sites or a twist.")
    return {
        "positions": poses[best].tolist(),
        "shared": shared,
        "distances": distances.tolist(),
        "length_errors": errors.tolist(),
        "angles": angles.tolist(),
        "bridge_angles": bridge_angles,
        "rmsd": rmsd,
        "score": float(scores[best] + 16 * rmsd**2 + 12 * np.mean(errors**2)),
        "best_roll": base,
        "orientation": float(roll) if len(degrees) > 1 else 0.0,
        "alternatives": len(degrees),
        "clashes": clashes,
        "closest": float(external.min()) if external.size else None,
        "cautions": notes,
        "strained": strained,
    }
