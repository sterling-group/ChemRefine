"""Place one covalent substituent into a hydrogen site without relaxing the scaffold."""

from __future__ import annotations

import math
import re
import threading
from typing import Any, NamedTuple

import numpy as np
from flask import Blueprint, current_app, request
from numpy.typing import NDArray
from pydantic import Field

from chemrefine import compute
from chemrefine import remote_wire as wire
from chemrefine.catalog_models import canonical
from chemrefine.errors import ConfigError
from chemrefine.gui import sketch

routes = Blueprint("fragments", __name__, url_prefix="/api/fragments")
Row = dict[str, Any]
_Points = NDArray[np.float64]
_LOCK = threading.Lock()
# One * denotes the bond to the host. Formula labels describe attached groups.
_LIBRARY = (
    ("methyl", "Methyl", "Carbon", "CH₃", "*C"),
    ("ethyl", "Ethyl", "Carbon", "CH₂CH₃", "*CC"),
    ("isopropyl", "Isopropyl", "Carbon", "CH(CH₃)₂", "*C(C)C"),
    ("tert-butyl", "tert-Butyl", "Carbon", "C(CH₃)₃", "*C(C)(C)C"),
    ("vinyl", "Vinyl", "Carbon", "CH=CH₂", "*C=C"),
    ("ethynyl", "Ethynyl", "Carbon", "C≡CH", "*C#C"),
    ("cyclopropyl", "Cyclopropyl", "Rings", "C₃H₅", "*C1CC1"),
    ("phenyl", "Phenyl", "Rings", "C₆H₅", "*c1ccccc1"),
    ("benzyl", "Benzyl", "Rings", "CH₂C₆H₅", "*Cc1ccccc1"),
    ("pyridyl", "4-Pyridyl", "Rings", "C₅H₄N", "*c1ccncc1"),
    ("hydroxyl", "Hydroxyl", "Oxygen", "OH", "*O"),
    ("methoxy", "Methoxy", "Oxygen", "OCH₃", "*OC"),
    ("formyl", "Formyl", "Oxygen", "CHO", "*C=O"),
    ("acetyl", "Acetyl", "Oxygen", "COCH₃", "*C(=O)C"),
    ("carboxyl", "Carboxyl", "Oxygen", "COOH", "*C(=O)O"),
    ("ester", "Methyl ester", "Oxygen", "COOCH₃", "*C(=O)OC"),
    ("amine", "Amino", "Nitrogen", "NH₂", "*N"),
    ("dimethylamino", "Dimethylamino", "Nitrogen", "N(CH₃)₂", "*N(C)C"),
    ("amide", "Carbamoyl", "Nitrogen", "CONH₂", "*C(=O)N"),
    ("cyano", "Cyano", "Nitrogen", "C≡N", "*C#N"),
    ("nitro", "Nitro", "Nitrogen", "NO₂", "*[N+](=O)[O-]"),
    ("fluoro", "Fluoro", "Halogens", "F", "*F"),
    ("chloro", "Chloro", "Halogens", "Cl", "*Cl"),
    ("bromo", "Bromo", "Halogens", "Br", "*Br"),
    ("iodo", "Iodo", "Halogens", "I", "*I"),
    ("trifluoromethyl", "Trifluoromethyl", "Halogens", "CF₃", "*C(F)(F)F"),
    ("thiol", "Sulfanyl", "Sulfur", "SH", "*S"),
    ("methylthio", "Methylthio", "Sulfur", "SCH₃", "*SC"),
    ("sulfonamide", "Sulfamoyl", "Sulfur", "SO₂NH₂", "*S(=O)(=O)N"),
)
_SMILES = {item[0]: item[4] for item in _LIBRARY}


class _Request(wire.Record):
    """An attachment site, one substituent and a twist from its proposed orientation."""

    graph: sketch.Graph
    site: int = Field(ge=0, lt=256)
    fragment: str = Field(min_length=1, max_length=32)
    smiles: str = Field(default="", max_length=160)
    angle: float = Field(default=0.0, ge=-360, le=360, allow_inf_nan=False)


class _Group(NamedTuple):
    """Substituent aligned to the positive local Z axis, with its cap removed."""

    mol: Any
    anchor: int
    points: _Points


def _frame(direction: _Points, local: _Points) -> _Points:
    """Make a right-handed basis to orient a substituent without reflection."""
    length = np.linalg.norm(direction)
    if not math.isfinite(length) or length < 0.32:
        raise ConfigError("Separate atoms at the attachment site before placing a fragment.")
    z = direction / length
    transverse = local - (local @ z)[:, None] * z
    x = transverse[np.argmax(np.linalg.norm(transverse, axis=1))]
    if np.linalg.norm(x) < 1e-7:
        x = np.cross(z, np.eye(3)[np.argmin(np.abs(z))])
    x = x / np.linalg.norm(x)
    return np.column_stack((x, np.cross(z, x), z))


def _group(req: _Request) -> _Group:
    """Embed a capped fragment independently, then delete the cap and its hydrogens."""
    from rdkit import Chem
    from rdkit.Chem import rdForceFieldHelpers as ff

    if req.fragment != "custom" and (req.fragment not in _SMILES or req.smiles):
        raise ConfigError("Choose a library group or use Custom for your own substituent.")
    source = _SMILES.get(req.fragment, req.smiles.strip())
    if not re.fullmatch(r"[!-~]{1,160}", source) or "." in source or "|" in source:
        raise ConfigError("Enter one fragment SMILES of up to 160 characters, such as *OC.")
    params: Any = Chem.SmilesParserParams()
    params.removeHs = False
    params.parseName = False
    params.allowCXSMILES = False
    mol = Chem.MolFromSmiles(source, params)
    if mol is None or mol.GetNumAtoms() > 24:
        raise ConfigError("Check the fragment SMILES and limit it to 24 atoms including *.")
    caps = [a for a in mol.GetAtoms() if not a.GetAtomicNum()]
    if (
        len(caps) != 1
        or caps[0].GetDegree() != 1
        or caps[0].GetFormalCharge()
        or caps[0].GetNumExplicitHs()
    ):
        raise ConfigError("Use one terminal * to mark the point of attachment.")
    cap = caps[0].GetIdx()
    attached = caps[0].GetNeighbors()[0].GetIdx()
    if (
        mol.GetAtomWithIdx(attached).GetAtomicNum() == 1
        or mol.GetBondBetweenAtoms(cap, attached).GetBondType() != Chem.BondType.SINGLE
        or any(
            a.GetNumRadicalElectrons() or (a.GetAtomicNum() and a.GetAtomMapNum())
            for a in mol.GetAtoms()
        )
        or any(
            b.GetBondType()
            not in (
                Chem.BondType.SINGLE,
                Chem.BondType.DOUBLE,
                Chem.BondType.TRIPLE,
                Chem.BondType.AROMATIC,
            )
            for b in mol.GetBonds()
        )
    ):
        raise ConfigError("Use one single * bond to a heavy atom and omit radicals and atom maps.")
    # Use a distinguishable carbon cap to preserve specified stereochemistry in embedding.
    stub = Chem.Atom(6)
    stub.SetIsotope(13)
    draft = Chem.RWMol(mol)
    draft.ReplaceAtom(cap, stub)
    Chem.SanitizeMol(draft)
    embedded = sketch.embed(draft)
    if ff.UFFHasAllMoleculeParams(embedded):
        ff.UFFOptimizeMolecule(embedded, maxIters=100)
    xyz = embedded.GetConformer().GetPositions()
    frame = _frame(xyz[attached] - xyz[cap], xyz - xyz[attached])
    editable = Chem.RWMol(embedded)
    cut = [cap] + [
        a.GetIdx() for a in embedded.GetAtomWithIdx(cap).GetNeighbors() if a.GetIdx() != attached
    ]
    for idx in sorted(cut, reverse=True):
        editable.RemoveAtom(idx)
    anchor = attached - int(cap < attached)
    return _Group(
        editable.GetMol(), anchor, (editable.GetConformer().GetPositions() - xyz[attached]) @ frame
    )


def _sites(mol: Any, site: int) -> tuple[Any, int, list[int]]:
    """Choose replaceable hydrogens, respecting explicit selection and protected labels."""
    from rdkit import Chem

    if site >= mol.GetNumAtoms():
        raise ConfigError("Select a site on the current structure.")
    chosen = mol.GetAtomWithIdx(site)
    host = site
    if chosen.GetAtomicNum() == 1:
        if chosen.GetDegree() != 1:
            raise ConfigError("Select a hydrogen attached to one heavy atom.")
        host = chosen.GetNeighbors()[0].GetIdx()
    parent = mol.GetAtomWithIdx(host)
    if parent.GetAtomicNum() not in (5, 6, 7, 8, 14, 15, 16):
        raise ConfigError("Choose a substitutable hydrogen on B, C, N, O, Si, P or S.")
    template = Chem.AddHs(mol, addCoords=True, onlyOnAtoms=[host])
    hydrogens = [
        a.GetIdx()
        for a in template.GetAtomWithIdx(host).GetNeighbors()
        if a.GetAtomicNum() == 1
        and not (a.GetIsotope() or a.GetAtomMapNum() or a.GetFormalCharge())
        and (site == host or a.GetIdx() == site)
    ]
    if not hydrogens:
        raise ConfigError("Select a site with an ordinary, unmapped hydrogen to replace.")
    return template, host, hydrogens


def _join(mol: Any, group: _Group, host: int, removed: int | None) -> tuple[Any, int, int, float]:
    """Join a single fragment through a new bond and estimate its rest length."""
    from rdkit import Chem
    from rdkit.Chem import rdForceFieldHelpers as ff

    scaffold = Chem.RWMol(mol)
    if removed is not None:
        scaffold.RemoveAtom(removed)
        host -= int(removed < host)
    else:
        atom = scaffold.GetAtomWithIdx(host)
        atom.SetNumExplicitHs(max(0, atom.GetNumExplicitHs() - 1))
    offset = scaffold.GetNumAtoms()
    if offset + group.mol.GetNumAtoms() > 256:
        raise ConfigError("The attached structure would exceed the 256 atom limit.")
    product = Chem.RWMol(Chem.CombineMols(scaffold, group.mol))
    anchor = offset + group.anchor
    product.AddBond(host, anchor, Chem.BondType.SINGLE)
    Chem.SanitizeMol(product)
    bond = ff.GetUFFBondStretchParams(product, host, anchor)
    if bond:
        distance = bond[1]
    else:
        pt = Chem.GetPeriodicTable()
        distance = sum(
            pt.GetRcovalent(product.GetAtomWithIdx(i).GetAtomicNum()) for i in (host, anchor)
        )
    return product, host, anchor, float(distance)


def _contacts(
    product: Any, split: int, host: int, anchor: int, virtual: _Points
) -> tuple[_Points, _Points]:
    """Pair cutoffs for interfragment contacts, excluding bonded and 1-3 pairs."""
    from rdkit import Chem

    pt = Chem.GetPeriodicTable()
    radii = np.array([pt.GetRvdw(a.GetAtomicNum()) for a in product.GetAtoms()])
    # A cross-pair is at least three bonds apart unless it includes the site
    # plus the opposite attachment atom or one of its immediate neighbours.
    scale = radii[:split, None] + radii[None, split:]
    for origin, stop in ((host, anchor), (anchor, host)):
        for atom in product.GetAtomWithIdx(origin).GetNeighbors():
            i = atom.GetIdx()
            if i != stop:
                scale[min(i, stop), max(i, stop) - split] = 0
    scale[host, anchor - split] = 0
    scaffold = product.GetConformer().GetPositions()[:split]
    # Hidden H at the substitution site still occupy space. Keep them only in
    # the scoring geometry so a sketch never gains unrequested scaffold atoms.
    if len(virtual):
        cutoff = pt.GetRvdw(1) + radii[split:]
        cutoff[anchor - split] = 0
        scale = np.vstack((scale, np.tile(cutoff, (len(virtual), 1))))
        scaffold = np.vstack((scaffold, virtual))
    return scaffold, scale


def _metrics(positions: _Points, host: _Points, scale: _Points) -> tuple[float, int, float | None]:
    """Rank poses by repulsion alone, with a separate count of short contacts."""
    distances = np.linalg.norm(host[:, None, :] - positions[None, :, :], axis=2)
    crowding = np.maximum(0.95 * scale - distances, 0)
    closest = float(np.min(distances[scale > 0])) if np.any(scale) else None
    return float(np.sum(crowding**2)), int(np.sum(distances < 0.75 * scale)), closest


def _rotate(points: _Points, degrees: float, frame: _Points, origin: _Points) -> _Points:
    """Apply a right-handed twist in the local attachment frame."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    spin = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    return np.asarray((points @ spin) @ frame.T + origin, dtype=np.float64)


def _preview(req: _Request) -> Row:
    """Find the least crowded sampled pose, then apply the user's optional rotation."""
    warnings: list[str] = []
    if any(map(sketch.is_metal, req.graph.symbols)):
        raise ConfigError("Place ligands in Catalyst. Edit organic groups on a free ligand first.")
    if req.graph.connectivity != "explicit":
        raise ConfigError("Confirm the scaffold bonds and charges first.")
    mol = sketch.build(req.graph, warnings)
    if not sketch.valid(mol, warnings):
        raise ConfigError(warnings[0])
    template, site, options = _sites(mol, req.site)
    xyz = template.GetConformer().GetPositions()
    group = _group(req)
    count = mol.GetNumAtoms()
    best = math.inf
    angles = range(0, 360, 15) if group.mol.GetNumAtoms() > 1 else [0]
    for hydrogen in options:
        removed = hydrogen if hydrogen < count else None
        product, host, anchor, length = _join(mol, group, site, removed)
        split = anchor - group.anchor
        virtual = xyz[count:][np.arange(count, len(xyz)) != hydrogen]
        scaffold, scale = _contacts(product, split, host, anchor, virtual)
        frame = _frame(xyz[hydrogen] - xyz[site], xyz - xyz[site])
        origin = xyz[site] + length * frame[:, 2]
        for degrees in angles:
            p = _rotate(group.points, degrees, frame, origin)
            score, _, _ = _metrics(p, scaffold, scale)
            if score < best:
                best = score
                chosen = (
                    removed,
                    product,
                    host,
                    anchor,
                    split,
                    scaffold,
                    scale,
                    frame,
                    origin,
                    degrees,
                    length,
                )
    if not math.isfinite(best):
        raise ConfigError("Check the geometry near the chosen attachment site.")
    removed, product, host, anchor, split, scaffold, scale, frame, origin, degrees, length = chosen
    pose = _rotate(group.points, degrees + req.angle, frame, origin)
    _, clashes, closest = _metrics(pose, scaffold, scale)
    for index, point in enumerate(pose, start=split):
        product.GetConformer().SetAtomPosition(index, point)
    if clashes:
        warnings.append("Short contacts remain. Rotate the group or adjust the geometry.")
    report = sketch.report(sketch.graph(product), warnings)
    mapping = [
        None if i == removed else i - int(removed is not None and removed < i) for i in range(count)
    ]
    report["placement"] = {
        "site": host,
        "anchor": anchor,
        "removed": removed,
        "added": list(range(split, product.GetNumAtoms())),
        "mapping": mapping,
        "length": length,
        "angle": req.angle,
        "clashes": clashes,
        "closest": closest,
        "alternatives": len(angles) * len(options),
    }
    return report


@routes.post("/library")
@routes.post("/preview")
def fragments() -> Row:
    """Accept one bounded graph in an authenticated local desktop session."""
    from rdkit import rdBase

    if (
        not current_app.config["CHEMREFINE_DESKTOP"]
        or request.remote_addr != "127.0.0.1"
        or not request.host.startswith("127.0.0.1:")
        or request.origin != f"http://{request.host}"
        or request.mimetype != "application/json"
        or request.args
        or not 0 < (request.content_length or 0) <= 256 * 1024
    ):
        raise ConfigError("Open the local desktop and supply a single fragment request.")
    body = compute.decode_object(request.get_data(cache=False))
    if request.path.endswith("/library"):
        if body:
            raise ConfigError("Request the fragment library with an empty object.")
        return {
            "fragments": [
                {
                    "id": key,
                    "name": name,
                    "category": category,
                    "formula": formula,
                    "smiles": smiles,
                }
                for key, name, category, formula, smiles in _LIBRARY
            ]
        }
    try:
        payload = _Request.model_validate_json(canonical(body))
        with _LOCK, rdBase.BlockLogs():
            return _preview(payload)
    except (ValueError, TypeError, RuntimeError, IndexError, OverflowError):
        raise ConfigError("Check the fragment, attachment site and molecular valences.") from None
