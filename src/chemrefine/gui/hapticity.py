"""Oriented, contiguous π faces for a local catalyst draft. No force field or solver."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist, pdist

from chemrefine.errors import ConfigError
from chemrefine.gui import sketch

Row = dict[str, Any]
_Array = NDArray[np.float64]
_EPS = 1e-8
# Atom order follows the SMILES before adding hydrogens. Heights are adjustable
# seeds for a rigid-body search, independent of metal or electronic state.
_LIBRARY = (
    ("cp", "Cyclopentadienyl (Cp)", "[cH-]1cccc1", (0, 1, 2, 3, 4), 1.65),
    (
        "cpstar",
        "Pentamethylcyclopentadienyl (Cp*)",
        "[c-]1(C)c(C)c(C)c(C)c1C",
        (0, 2, 4, 6, 8),
        1.7,
    ),
    ("benzene", "Benzene", "c1ccccc1", (0, 1, 2, 3, 4, 5), 1.7),
    ("toluene", "Toluene", "Cc1ccccc1", (1, 2, 3, 4, 5, 6), 1.7),
    ("hexamethylbenzene", "Hexamethylbenzene", "Cc1c(C)c(C)c(C)c(C)c1C", (1, 2, 4, 6, 8, 10), 1.75),
    ("ethene", "Ethene", "C=C", (0, 1), 1.8),
    ("ethyne", "Ethyne", "C#C", (0, 1), 1.8),
    ("allyl", "Allyl anion", "[CH2-]C=C", (0, 1, 2), 1.8),
    ("butadiene", "s-cis-1,3-Butadiene", "C=CC=C", (0, 1, 2, 3), 1.8),
    ("tropylium", "Tropylium cation", "[CH+]1C=CC=CC=C1", (0, 1, 2, 3, 4, 5, 6), 1.7),
    ("cot", "Cyclooctatetraenyl dianion", "[cH-]1cc[cH-]cccc1", (0, 1, 2, 3, 4, 5, 6, 7), 1.8),
)
_TEMPLATES = {code: (smiles, atoms) for code, _, smiles, atoms, _ in _LIBRARY}


def library() -> list[Row]:
    """Return independent metadata for the ligand picker without building any geometry."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    rows = []
    for code, name, smiles, atoms, height in _LIBRARY:
        mol = Chem.MolFromSmiles(smiles)
        rows.append(
            {
                "id": code,
                "name": name,
                "smiles": smiles,
                "atoms": list(atoms),
                "formula": CalcMolFormula(mol),
                "charge": Chem.GetFormalCharge(mol),
                "height": height,
                "hapticity": len(atoms),
            }
        )
    return rows


def _unit(vec: _Array) -> _Array:
    """Normalize coordinates or reject a singular or non-finite axis."""
    length = float(np.linalg.norm(vec))
    if not math.isfinite(length) or length < _EPS:
        raise ConfigError("Select a nonzero axis and distinct, nondegenerate face coordinates.")
    return vec / length


def _skeleton(code: str, n: int) -> _Array:
    """Construct the planar carbon backbone of a catalog ligand in angstrom."""
    if n == 2:
        half = 0.60 if code == "ethyne" else 0.67
        return np.array([[-half, 0, 0], [half, 0, 0]])
    if n == 3:
        v = 1.40 * math.sqrt(3) / 2
        return np.array([[-v, 0.70, 0], [0, 0, 0], [v, 0.70, 0]])
    if n == 4:
        return np.array([[-1.505, 1.10, 0], [-0.735, 0, 0], [0.735, 0, 0], [1.505, 1.10, 0]])
    radius = 1.41 / (2 * math.sin(math.pi / n))
    theta = math.tau * np.arange(n) / n
    return np.asarray(
        radius * np.column_stack([np.cos(theta), np.sin(theta), np.zeros(n)]), dtype=float
    )


def prepare(code: str) -> sketch.Graph:
    """Create a reproducible explicit-H, idealized free ligand in written atom order."""
    from rdkit import Chem

    if code not in _TEMPLATES:
        raise ConfigError("Choose a listed π ligand.")
    smiles, indices = _TEMPLATES[code]
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    xyz = np.zeros((mol.GetNumAtoms(), 3))
    xyz[list(indices)] = _skeleton(code, len(indices))
    for i in indices:
        links = [a.GetIdx() for a in mol.GetAtomWithIdx(i).GetNeighbors()]
        other = [j for j in links if j not in indices]
        direction = _unit(sum((xyz[i] - xyz[j] for j in links if j in indices), np.zeros(3)))
        tangent = np.cross([0, 0, 1], direction)
        if len(other) == 2:  # terminal CH2
            for j, sign in zip(other, (-1, 1), strict=True):
                xyz[j] = xyz[i] + 1.08 * (0.5 * direction + sign * math.sqrt(0.75) * tangent)
            continue
        j = other[0]
        substituent = mol.GetAtomWithIdx(j)
        if substituent.GetSymbol() == "H":
            xyz[j] = xyz[i] + 1.08 * direction
            continue
        xyz[j] = xyz[i] + 1.50 * direction
        hs = [a.GetIdx() for a in substituent.GetNeighbors() if a.GetSymbol() == "H"]
        for k, h in enumerate(hs):
            theta = math.tau * k / 3
            radial = math.cos(theta) * tangent + np.array([0, 0, math.sin(theta)])
            xyz[h] = xyz[j] + 1.09 * (direction + math.sqrt(8) * radial) / 3
    conformer = Chem.Conformer(len(xyz))
    conformer.Set3D(True)
    for i, point in enumerate(xyz):
        conformer.SetAtomPosition(i, point.tolist())
    mol.AddConformer(conformer)
    return sketch.graph(mol)


def validate_ligand(ligand: sketch.Graph, atoms: list[int]) -> None:
    """Only consider reviewed free molecules with a contiguous, eligible π subset."""
    from rdkit import Chem

    if (
        ligand.connectivity != "explicit"
        or ligand.dative
        or ligand.multiplicity not in (None, 1)
        or any(map(sketch.is_metal, ligand.symbols))
        or not sketch.pi_face(ligand, atoms)
    ):
        raise ConfigError("Choose two to eight connected π atoms on one free ligand.")
    warnings: list[str] = []
    mol = sketch.build(ligand, warnings)
    if (
        warnings
        or not sketch.valid(mol, warnings)
        or len(Chem.GetMolFrags(mol)) != 1
        or any(a.GetTotalNumHs() or a.GetNumRadicalElectrons() for a in mol.GetAtoms())
        or np.min(pdist(ligand.positions)) < 0.32
    ):
        raise ConfigError("Use one valid, closed-shell ligand with all hydrogens and no overlaps.")


def _perpendicular(axis: _Array) -> _Array:
    """Return a stable unit vector orthogonal to the requested approach."""
    v = np.eye(3)[np.argmin(np.abs(axis))]
    return _unit(v - (v @ axis) * axis)


def _plane(
    graph: sketch.Graph, atoms: list[int], approach: _Array | None = None
) -> tuple[_Array, _Array]:
    """Fit a centroid and normal, resolving the two-atom ambiguity from substituents."""
    xyz = np.asarray(graph.positions)
    center = xyz[atoms].mean(axis=0)
    local = xyz[sorted(atoms)] - center
    axis = _unit(local[1] - local[0])
    if len(atoms) == 2:
        # A bound linear alkyne has no unique π plane. Only the axial
        # displacement is meaningful, so choose the normal nearest the approach.
        projected = []
        for i, j, _ in graph.bonds:
            if (i in atoms) != (j in atoms):
                v = xyz[j if i in atoms else i] - center
                projected.append(v - (v @ axis) * axis)
        transverse = max(
            projected, key=lambda p: round(float(np.linalg.norm(p)), 7), default=np.zeros(3)
        )
        if np.linalg.norm(transverse) > 0.01:
            return center, _unit(np.cross(axis, transverse))
        if approach is not None:
            return center, _unit(approach - (approach @ axis) * axis)
        return center, _perpendicular(axis)
    _, s, vectors = np.linalg.svd(local, full_matrices=False)
    if s[1] < _EPS or s[1] - s[2] < _EPS:
        raise ConfigError("The selected atoms have no well-defined π plane.")
    # Fix the otherwise arbitrary sign of the plane normal using atom identity.
    normal = vectors[-1]
    crosses = np.cross(axis, local)
    signed = crosses @ normal
    pivot = int(np.argmax(np.abs(signed).round(8)))
    return center, normal if signed[pivot] >= 0 else -normal


def _metrics(xyz: _Array, metal: _Array, center: _Array, normal: _Array) -> Row:
    """Compute geometric diagnostics from exactly the coordinates that will be returned."""
    offset = center - metal
    if np.linalg.norm(offset) < _EPS:
        raise ConfigError("Metal coincides with the face centroid.")
    if offset @ normal < 0:
        normal = -normal
    height = float(offset @ normal)
    slip = float(np.linalg.norm(offset - height * normal))
    return {
        "centroid": center.tolist(),
        "normal": normal.tolist(),
        "hapticity": len(xyz),
        "distances": np.linalg.norm(xyz - metal, axis=1).tolist(),
        "height": height,
        "centroid_distance": float(np.linalg.norm(offset)),
        "slippage": slip,
        "tilt": math.degrees(math.atan2(slip, height)),
        "planarity": math.sqrt(float(np.mean(((xyz - center) @ normal) ** 2))),
    }


def measure(graph: sketch.Graph, metal: int, atoms: list[int]) -> Row:
    """Measure a π face about one centre. Atom distances follow the supplied order."""
    if not (
        type(metal) is int
        and 0 <= metal < len(graph.symbols)
        and sketch.is_metal(graph.symbols[metal])
        and sketch.pi_face(graph, atoms)
    ):
        raise ConfigError("Check the metal and contiguous π face indices.")
    xyz = np.asarray(graph.positions)
    center, normal = _plane(graph, atoms, xyz[atoms].mean(axis=0) - xyz[metal])
    return _metrics(xyz[atoms], xyz[metal], center, normal)


def _basis(z: _Array, x: _Array) -> _Array:
    """Build a right-handed local frame for either approach face."""
    tangent = _unit(x - (x @ z) * z)
    return np.array([tangent, np.cross(z, tangent), z])


def place(
    host: sketch.Graph,
    center: int,
    ligand: sketch.Graph,
    atoms: list[int],
    vector: tuple[float, float, float],
    height: float,
    roll: float = 0.0,
    flip: bool = False,
    *,
    slip: float = 0.0,
    tilt: float = 0.0,
) -> Row:
    """Rigidly seat a π face, minimizing interfacial crowding over an axial sweep.

    Input height is axial. Positive slip shifts the centroid along local +X.
    Positive tilt rotates the plane about +Y at that centroid. The manual
    roll offsets the automatically selected site-axis azimuth in degrees.
    Face reversal is a proper rotation and retains ligand handedness.
    Distances are in angstroms. Score is a steric ranking within this search.
    """
    from rdkit import Chem

    ray = np.asarray(vector, dtype=float)
    if (
        type(center) is not int
        or not 0 <= center < len(host.symbols)
        or not sketch.is_metal(host.symbols[center])
        or ray.shape != (3,)
        or not 1.0 <= height <= 4.0
        or not -360 <= roll <= 360
        or not 0.0 <= slip <= 1.5
        or not -45.0 <= tilt <= 45.0
        or type(flip) is not bool
        or len(host.symbols) + len(ligand.symbols) > 256
    ):
        raise ConfigError(
            "Check the metal, ligand size, orientation and centroid height (1 to 4 Å)."
        )
    validate_ligand(ligand, atoms)
    axis = _unit(ray)
    host_xyz = np.asarray(host.positions)
    target = host_xyz[center] + height * axis
    origin, normal = _plane(ligand, atoms)
    local = np.asarray(ligand.positions) - origin
    if math.sqrt(float(np.mean((local[atoms] @ normal) ** 2))) > 0.25:
        raise ConfigError("Choose a flatter π face. Planarity RMS exceeds 0.25 Å.")
    first, second = sorted(atoms)[:2]
    start = _basis(-normal if flip else normal, local[second] - local[first])
    end = _basis(axis, _perpendicular(axis))
    angle_y = math.radians(tilt)
    sn, cs = math.sin(angle_y), math.cos(angle_y)
    # Right-handed rotation of row vectors about local +Y. Rotate the
    # ligand about the face centre before translating it along local +X.
    incline = np.array([[cs, 0.0, -sn], [0.0, 1.0, 0.0], [sn, 0.0, cs]])
    coordinates = local @ start.T @ incline
    coordinates[:, 0] += slip
    table = Chem.GetPeriodicTable()

    def radii(symbols: list[str]) -> _Array:
        """Use the same radius convention as the sigma coordination search."""
        return np.array([table.GetRvdw(table.GetAtomicNumber(s)) for s in symbols])

    scale = radii(ligand.symbols)[:, None] + radii(host.symbols)
    scale[atoms, center] = 0
    soft = 0.87 * scale
    hard = 0.70 * scale
    soft[:, center] *= 0.88
    hard[:, center] *= 0.93

    def evaluate(degrees: _Array) -> tuple[_Array, _Array, _Array]:
        """Exclude the intentional metal-to-face contacts from steric penalties."""
        angles = np.deg2rad(degrees)
        cosines, sines = np.cos(angles), np.sin(angles)
        rotations = np.zeros((len(angles), 3, 3))
        rotations[:, 0, 0] = rotations[:, 1, 1] = cosines
        rotations[:, 0, 1] = sines
        rotations[:, 1, 0] = -sines
        rotations[:, 2, 2] = 1
        poses = (coordinates @ rotations) @ end + target
        gaps = cdist(poses.reshape(-1, 3), host_xyz).reshape(len(angles), len(local), -1)
        scores = 15 * np.sum(np.maximum(soft - gaps, 0.0) ** 2, axis=(1, 2))
        scores += 50 * np.sum(np.maximum(hard - gaps, 0.0) ** 2, axis=(1, 2))
        return poses, gaps, scores

    samples = np.arange(0.0, 360.0, 6.0)
    poses, gaps, scores = evaluate(samples)
    best = int(np.argmin(scores.round(10)))
    angle = float(samples[best])
    if roll:
        poses, gaps, scores = evaluate(np.array([angle + roll]))
        best = 0
    external = gaps[best][scale > 0]
    final = math.radians(angle + roll)
    lateral = math.cos(final) * end[0] + math.sin(final) * end[1]
    centroid = target + slip * lateral
    face_normal = cs * axis + sn * lateral
    return {
        **_metrics(poses[best, atoms], host_xyz[center], centroid, face_normal),
        "axial_height": float(height),
        "requested_slip": float(slip),
        "requested_tilt": float(tilt),
        "positions": poses[best].tolist(),
        "clashes": int(np.count_nonzero(gaps[best] < hard)),
        "closest": float(external.min()) if external.size else None,
        "score": float(scores[best]),
        "best_roll": angle,
        "orientation": float(roll),
        "alternatives": len(samples),
        "flip": flip,
    }
