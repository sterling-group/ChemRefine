"""Explicit donor sets and local conformers for mononuclear coordination drafts."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from chemrefine.errors import ConfigError
from chemrefine.gui import sketch

Row = dict[str, Any]
# Donor indices follow the written SMILES, never a canonicalized or H-stripped copy.
_LIBRARY = (
    ("water", "Water", "O", (0,)),
    ("ammonia", "Ammonia", "N", (0,)),
    ("chloride", "Chloride", "[Cl-]", (0,)),
    ("bromide", "Bromide", "[Br-]", (0,)),
    ("iodide", "Iodide", "[I-]", (0,)),
    ("fluoride", "Fluoride", "[F-]", (0,)),
    ("hydride", "Hydride", "[H-]", (0,)),
    ("hydroxide", "Hydroxide", "[OH-]", (0,)),
    ("methyl", "Methyl", "[CH3-]", (0,)),
    ("co", "Carbon monoxide", "[C-]#[O+]", (0,)),
    ("mecn", "Acetonitrile", "N#CC", (0,)),
    ("py", "Pyridine", "n1ccccc1", (0,)),
    ("pme3", "Trimethylphosphine", "P(C)(C)C", (0,)),
    ("pph3", "Triphenylphosphine", "P(c1ccccc1)(c1ccccc1)c1ccccc1", (0,)),
    ("dms", "Dimethyl sulfide", "S(C)C", (0,)),
    # Charge-separated resonance forms avoid encoding singlet carbenes as two radicals.
    ("nhc", "1,3-Dimethylimidazol-2-ylidene", "[c-]1[n+](C)ccn1C", (0,)),
    ("imes", "IMes", "[c-]1[n+](c2c(C)cc(C)cc2C)ccn1-c1c(C)cc(C)cc1C", (0,)),
    ("en", "Ethylenediamine", "NCCN", (0, 3)),
    ("bpy", "2,2'-Bipyridine", "n1ccccc1-c1ccccn1", (0, 11)),
    ("phen", "1,10-Phenanthroline", "n1c2c(ccc1)ccc1cccnc12", (0, 12)),
    ("dmpe", "dmpe", "P(CCP(C)C)(C)C", (0, 3)),
    ("dppe", "dppe", "P(CCP(c1ccccc1)c1ccccc1)(c1ccccc1)c1ccccc1", (0, 3)),
    ("dppp", "dppp", "P(CCCP(c1ccccc1)c1ccccc1)(c1ccccc1)c1ccccc1", (0, 4)),
    ("acac", "Acetylacetonate", "CC(=O)/C=C(\\[O-])C", (2, 5)),
    ("ox", "Oxalate", "[O-]C(=O)C(=O)[O-]", (0, 5)),
    ("gly", "Glycinate", "[O-]C(=O)CN", (0, 4)),
    ("pic", "Picolinate", "[O-]C(=O)c1ccccn1", (0, 8)),
    ("terpy", "2,2':6',2''-Terpyridine", "n1ccccc1-c1cccc(-c2ccccn2)n1", (0, 17, 16)),
    ("dien", "Diethylenetriamine", "NCCNCCN", (0, 3, 6)),
    ("tacn", "1,4,7-Triazacyclononane", "N1CCNCCNCC1", (0, 3, 6)),
    ("tren", "Tris(2-aminoethyl)amine", "NCCN(CCN)CCN", (3, 0, 6, 9)),
    ("cyclam", "Cyclam", "N1CCNCCCNCCNCCC1", (0, 3, 7, 10)),
    ("cyclen", "Cyclen", "N1CCNCCNCCNCC1", (0, 3, 6, 9)),
    ("salen", "Salen dianion", "[O-]c1ccccc1/C=N/CC/N=C/c1ccccc1[O-]", (0, 8, 11, 19)),
    (
        "por",
        "Porphinato",
        "C1=CC2=NC1=CC1=CC=C([N-]1)C=C1C=CC(=N1)C=C1C=CC(=C2)[N-]1",
        (3, 10, 16, 23),
    ),
    ("n4py", "N4Py", "N(Cc1ccccn1)(Cc1ccccn1)C(c1ccccn1)c1ccccn1", (0, 7, 14, 21, 27)),
    (
        "edta",
        "EDTA tetraanion",
        "[O-]C(=O)CN(CC(=O)[O-])CCN(CC(=O)[O-])CC(=O)[O-]",
        (4, 11, 0, 8, 15, 19),
    ),
)
_PRESETS = {code: (text, indices) for code, _, text, indices in _LIBRARY}
_CATEGORY = (
    "",
    "Monodentate",
    "Bidentate",
    "Tridentate",
    "Tetradentate",
    "Pentadentate",
    "Hexadentate",
)
_ALLOWED = {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "As", "Se", "Br", "I"}
_OPPOSITE = {
    "terpy": {(0, 2)},
    "tren": {(1, 2)},
    "salen": {(0, 2), (1, 3)},
    "cyclam": {(0, 2), (1, 3)},
    "cyclen": {(0, 2), (1, 3)},
    "por": {(0, 2), (1, 3)},
    "n4py": {(1, 3), (2, 4)},
    "edta": {(0, 4), (1, 2), (3, 5)},
}


def _parse(text: str) -> Any:
    """Require a single concrete ligand, preserving all input atom numbers."""
    from rdkit import Chem

    if not re.fullmatch(r"[!-~]{1,256}", text) or any(c in text for c in ".|<>"):
        raise ConfigError("Enter one ligand SMILES up to 256 characters, without a title or salts.")
    options: Any = Chem.SmilesParserParams()
    options.removeHs = False
    options.allowCXSMILES = False
    options.parseName = False
    mol = Chem.MolFromSmiles(text, options)
    if not mol or mol.GetNumAtoms() > 64 or any(a.GetAtomMapNum() > 999999 for a in mol.GetAtoms()):
        raise ConfigError("Check the ligand SMILES. Use up to 64 written atoms and six-digit maps.")
    _check_mol(mol)
    return mol


def _check_mol(mol: Any) -> None:
    """Exclude disconnected species, metals, query atoms and radical models."""
    from rdkit import Chem

    if (
        len(Chem.GetMolFrags(mol)) != 1
        or any(
            a.GetSymbol() not in _ALLOWED or a.GetNumRadicalElectrons() or a.HasQuery()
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
        raise ConfigError("Use one connected, closed-shell main-group ligand with ordinary bonds.")


def _eligible(a: Any) -> bool:
    """Screen common lone-pair donors and anionic X-type centers conservatively."""
    q: int = a.GetFormalCharge()
    s: str = a.GetSymbol()
    degree: int = a.GetTotalDegree()
    if s in {"H", "F", "Cl", "Br", "I", "C"}:
        return q == -1
    if s in {"P", "As", "N"}:
        return q <= 0 and degree <= 3 and not (s == "N" and a.GetIsAromatic() and degree > 2)
    return q <= 0 and s in {"O", "S", "Se"} and degree <= 2


def _indices(mol: Any, donors: list[int]) -> None:
    """Disallow duplicated and invalid donor choices before expensive preparation."""
    if (
        not 1 <= len(donors) <= 6
        or any(type(i) is not int or not 0 <= i < mol.GetNumAtoms() for i in donors)
        or len(set(donors)) != len(donors)
    ):
        raise ConfigError("Choose one to six distinct donor atoms in this ligand.")
    if not all(_eligible(mol.GetAtomWithIdx(i)) for i in donors):
        raise ConfigError(
            "Check donor elements, protonation and charges. Select available donor sites."
        )


def donor_choices(smiles: str) -> list[Row]:
    """Give the picker the exact written atom indices and candidate donors."""
    from rdkit import rdBase

    with rdBase.BlockLogs():
        mol = _parse(smiles)
    return [
        {
            "index": a.GetIdx(),
            "symbol": a.GetSymbol(),
            "charge": a.GetFormalCharge(),
            "eligible": _eligible(a),
        }
        for a in mol.GetAtoms()
    ]


def library() -> list[Row]:
    """Return fresh library metadata without running conformer searches."""
    from rdkit.Chem import rdMolDescriptors

    rows = []
    for code, name, smi, indices in _LIBRARY:
        mol = _parse(smi)
        rows.append(
            {
                "id": code,
                "name": name,
                "smiles": smi,
                "formula": rdMolDescriptors.CalcMolFormula(mol),
                "donors": list(indices),
                "denticity": len(indices),
                "category": _CATEGORY[len(indices)],
                "charge": sum(a.GetFormalCharge() for a in mol.GetAtoms()),
            }
        )
    return rows


def validate_ligand(graph: sketch.Graph, donors: list[int]) -> None:
    """Check a supplied conformation as-is, without inferring bonds or hydrogen positions."""
    if graph.connectivity != "explicit" or graph.dative or graph.multiplicity not in (None, 1):
        raise ConfigError("Use a free ligand with confirmed covalent connectivity.")
    warnings: list[str] = []
    mol = sketch.build(graph, warnings)
    if warnings or not sketch.valid(mol, warnings):
        raise ConfigError("Review the ligand's formal charges and valence.")
    _check_mol(mol)
    _indices(mol, donors)
    if any(a.GetTotalNumHs() for a in mol.GetAtoms()):
        raise ConfigError("Add explicit hydrogen positions before placing this ligand.")
    if any(
        math.dist(p, q) < 0.32 for i, p in enumerate(graph.positions) for q in graph.positions[:i]
    ):
        raise ConfigError("Separate overlapping ligand atoms before placement.")


def _relax(mol: Any, donors: list[int], kind: str) -> float:
    """Fold chelates around a mobile geometric guide. No metal parameters are used."""
    from rdkit.Chem import rdForceFieldHelpers as ff

    if mol.GetNumAtoms() == 1 or not ff.UFFHasAllMoleculeParams(mol):
        return 0.0
    force = ff.UFFGetMoleculeForceField(mol)
    if len(donors) > 1:
        ctr = np.mean(mol.GetConformer().GetPositions()[donors], axis=0)
        center = force.AddExtraPoint(*ctr, fixed=False) - 1
        radii = [
            2.30 if mol.GetAtomWithIdx(i).GetSymbol() in ("P", "As", "S", "Se") else 2.05
            for i in donors
        ]
        for i, don in enumerate(donors):
            r = radii[i]
            force.UFFAddDistanceConstraint(don, center, False, r, r, 500)
            for j, other in enumerate(donors[:i]):
                ratio = 2.0 if (j, i) in _OPPOSITE.get(kind, set()) else 1.39
                length = (r + radii[j]) * ratio * 0.5
                force.UFFAddDistanceConstraint(
                    don, other, False, length - 0.08, length + 0.08, 240 if kind != "custom" else 15
                )
            for neighbor in mol.GetAtomWithIdx(don).GetNeighbors():
                target = r + (0.55 if neighbor.GetSymbol() == "H" else 0.75)
                force.UFFAddDistanceConstraint(
                    neighbor.GetIdx(), center, False, target, r + 1.7, 300
                )
        for atom in mol.GetAtoms():
            if atom.GetIdx() not in donors:
                force.UFFAddDistanceConstraint(atom.GetIdx(), center, False, 2.4, 99, 60)
    force.Initialize()
    if force.Minimize(maxIts=500) != 0:
        return math.inf
    return float(force.CalcEnergy())


def _preserves_stereo(source: Any, trial: Any) -> bool:
    """Reconstruct stereo tags from positions and compare with specified input tags."""
    from rdkit import Chem

    check = Chem.Mol(trial)
    Chem.AssignStereochemistryFrom3D(check, replaceExistingTags=True)
    return all(
        not a.GetChiralTag() or a.GetChiralTag() == check.GetAtomWithIdx(a.GetIdx()).GetChiralTag()
        for a in source.GetAtoms()
    ) and all(
        not b.GetStereo() or b.GetStereo() == check.GetBondWithIdx(b.GetIdx()).GetStereo()
        for b in source.GetBonds()
    )


def prepare(ligand: str, smiles: str = "", donors: list[int] | None = None) -> list[sketch.Graph]:
    """Prepare deterministic starting poses, keeping local donor and isotope numbering."""
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdDistGeom

    custom = ligand == "custom"
    if not custom and (ligand not in _PRESETS or smiles or donors is not None):
        raise ConfigError("Select one preset, or Custom with SMILES and donors.")
    raw, indices = (smiles, tuple(donors or [])) if custom else _PRESETS[ligand]
    donor_ids = list(indices)
    with rdBase.BlockLogs():
        try:
            original = _parse(raw)
            _indices(original, donor_ids)
            mol = Chem.AddHs(original)
            if mol.GetNumAtoms() > 160:
                raise ConfigError("Limit generated ligands to 160 atoms including hydrogens.")
            opts: Any = rdDistGeom.ETKDGv3()
            opts.randomSeed = 42
            opts.maxIterations = 12
            opts.numThreads = 1
            if hasattr(opts, "timeout"):
                opts.timeout = 3
            count = 1 if len(indices) == 1 else 8
            ids = rdDistGeom.EmbedMultipleConfs(mol, numConfs=count, params=opts)
            poses: list[tuple[float, sketch.Graph]] = []
            for index in ids:
                trial = Chem.Mol(mol, confId=index)
                energy = _relax(trial, donor_ids, ligand)
                if not math.isfinite(energy) or not _preserves_stereo(mol, trial):
                    continue
                g = sketch.graph(trial)
                validate_ligand(g, donor_ids)
                poses.append((energy, g))
        except (ValueError, RuntimeError, OverflowError):
            raise ConfigError(
                "Could not embed this ligand. Check the structure or import coordinates."
            ) from None
    if not poses:
        raise ConfigError("No 3D conformer was generated. Import a prepared structure.")
    # Discard severe outliers from a failed fold around the guide. The biased
    # objective is comparable only between poses of this one input.
    poses.sort(key=lambda pair: pair[0])
    return [g for penalty, g in poses[:4] if penalty <= poses[0][0] + 30]
