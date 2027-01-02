"""An isolated, bounded molecular graph editor for the authenticated desktop."""

from __future__ import annotations

import hmac
import math
import os
import re
import secrets
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from ase.data import atomic_numbers, covalent_radii
from flask import Blueprint, current_app, request
from pydantic import Field, field_validator, model_validator

from chemrefine import compute, io, portable_files
from chemrefine import remote_wire as wire
from chemrefine.catalog_models import canonical
from chemrefine.errors import ConfigError
from chemrefine.scientific.inputs import check_electrons, iter_frames

routes = Blueprint("sketch", __name__, url_prefix="/api/sketch")
Row = dict[str, Any]
_LIMIT = 256
_MAX_BONDS = 4 * _LIMIT
_Byte = Annotated[int, Field(ge=0, lt=_LIMIT)]
_Length = Annotated[float, Field(ge=-1e4, le=1e4, allow_inf_nan=False)]
_Bond = tuple[_Byte, _Byte, Annotated[float, Field(ge=1, le=3, allow_inf_nan=False)]]
_Point = tuple[_Length, _Length, _Length]
_Bounded = Annotated[int, Field(ge=0, le=8)]
_PointList = Annotated[list[_Point], Field(min_length=1, max_length=_LIMIT)]
_Charges = Annotated[list[Annotated[int, Field(ge=-8, le=8)]], Field(max_length=_LIMIT)]
_Isotopes = Annotated[list[Annotated[int, Field(ge=0, le=350)]], Field(max_length=_LIMIT)]
_Kind = Literal["explicit", "none", "inferred"]


def is_metal(symbol: str) -> bool:
    """Identify the 3d, 4d and 5d centres supported by the coordination editor."""
    z = atomic_numbers.get(symbol, 0)
    return 21 <= z <= 30 or 39 <= z <= 48 or z == 57 or 71 <= z <= 80


def _require_nonmetal(symbols: list[str]) -> None:
    """Never assign coordination or move a metal centre through generic organic tools."""
    if any(map(is_metal, symbols)):
        raise ConfigError(
            "Use the metal builder or import a 3D MOL or SDF with explicit coordination. "
            "Generic geometry and hydrogen operations are unavailable for metal complexes."
        )


class _Hints(wire.Record):
    """Keep bracket atom and atom-map semantics only while the graph topology is unchanged."""

    attributes: list[tuple[bool, _Bounded, _Bounded, Annotated[int, Field(ge=0, le=999999)]]] = (
        Field(max_length=_LIMIT)
    )
    identity: wire.Digest


class Haptic(wire.Record):
    """One metal contact to a connected π face, with no synthetic atoms."""

    metal: _Byte
    atoms: list[_Byte] = Field(min_length=2, max_length=8)


def pi_face(graph: Graph, atoms: list[int]) -> bool:
    """Check local π connectivity for both free ligands and metal-bound faces.

    Order in the endpoint list is significant to the editor, but it need not
    be a walk around a ring. A charged terminus includes e.g. an allyl anion.
    """
    if not 2 <= len(atoms) <= 8 or any(
        type(i) is not int
        or not 0 <= i < len(graph.symbols)
        or graph.symbols[i] not in {"B", "C", "N", "O", "Si", "P", "S", "As", "Se"}
        for i in atoms
    ):
        return False
    neighbours: dict[int, set[int]] = {i: set() for i in atoms}
    if len(neighbours) != len(atoms):
        return False
    unsaturated: set[int] = set()
    for i, j, order in graph.bonds:
        if i in neighbours and j in neighbours:
            neighbours[i].add(j)
            neighbours[j].add(i)
            if order > 1:
                unsaturated.update((i, j))
    reached = {atoms[0]}
    pending = [atoms[0]]
    while pending:
        for i in neighbours[pending.pop()] - reached:
            reached.add(i)
            pending.append(i)
    charges = graph.charges or [0] * len(graph.symbols)
    return len(reached) == len(atoms) and all(
        i in unsaturated or (abs(charges[i]) == 1 and bool(neighbours[i] & unsaturated))
        for i in atoms
    )


class Graph(wire.Record):
    """Angstrom coordinates and a graph of distinct, zero-based atom pairs."""

    symbols: list[str] = Field(min_length=1, max_length=_LIMIT)
    positions: _PointList
    charges: _Charges | None = None
    isotopes: _Isotopes | None = None
    bonds: list[_Bond] = Field(max_length=_MAX_BONDS)
    dative: list[tuple[_Byte, _Byte]] | None = Field(
        default=None, max_length=_MAX_BONDS, exclude_if=lambda pairs: pairs is None
    )
    haptic: list[Haptic] | None = Field(
        default=None, max_length=_LIMIT, exclude_if=lambda contacts: contacts is None
    )
    multiplicity: int | None = Field(
        default=None, ge=1, le=21, exclude_if=lambda value: value is None
    )
    connectivity: _Kind = "explicit"
    hints: _Hints | None = None

    @field_validator("positions")
    @classmethod
    def _no_negative_zero(cls, value: list[_Point]) -> list[_Point]:
        """Keep review hashes stable when browser JSON converts negative zero to zero."""
        return [(x or 0.0, y or 0.0, z or 0.0) for x, y, z in value]

    @model_validator(mode="after")
    def _shape(self) -> Self:
        """Reject malformed columns and topology before invoking a native toolkit."""
        count = len(self.symbols)
        if any(not atomic_numbers.get(s) for s in self.symbols):
            raise ValueError("Unknown element.")
        if any(
            col is not None and len(col) != count
            for col in (self.positions, self.charges, self.isotopes)
        ):
            raise ValueError("Unequal column lengths.")
        if self.connectivity == "none" and self.bonds:
            raise ValueError("Unexpected bonds.")
        if (self.dative or self.haptic) and self.connectivity != "explicit":
            raise ValueError("Coordination requires reviewed connectivity.")
        seen = set()
        degrees = [0] * count
        for i, j, order in self.bonds:
            key = min(i, j), max(i, j)
            if i == j or max(i, j) >= count or key in seen or order not in (1, 1.5, 2, 3):
                raise ValueError("Invalid bond.")
            if order == 1.5 and any(is_metal(self.symbols[a]) for a in key):
                raise ValueError("Metal bonds must use an integer bond order.")
            seen.add(key)
            degrees[i] += 1
            degrees[j] += 1
        for donor, metal in self.dative or ():
            key = min(donor, metal), max(donor, metal)
            if (
                max(donor, metal) >= count
                or is_metal(self.symbols[donor])
                or not is_metal(self.symbols[metal])
                or key in seen
            ):
                raise ValueError("Invalid donor-to-metal bond.")
            seen.add(key)
            degrees[donor] += 1
            degrees[metal] += 1
        for contact in self.haptic or ():
            m = contact.metal
            if m >= count or not is_metal(self.symbols[m]) or not pi_face(self, contact.atoms):
                raise ValueError("Invalid metal or ligand face.")
            for i in contact.atoms:
                key = min(i, m), max(i, m)
                if key in seen:
                    raise ValueError("An atom cannot bind the same metal twice.")
                seen.add(key)
                degrees[i] += 1
            degrees[m] += 1
        if len(seen) > _MAX_BONDS or max(degrees) > 12:
            raise ValueError("Excessive coordination.")
        return self


class _Input(wire.Record):
    """Only UTF-8 structure text, never a file path supplied to a chemistry parser."""

    format: Literal["xyz", "extxyz", "mol", "sdf", "smiles"]
    text: str = Field(min_length=1, max_length=4 * 1024**2)
    infer: bool = False


class _Edit(wire.Record):
    """Explicit transformations; inspection never alters positions or adds atoms."""

    graph: Graph
    action: Literal["inspect", "infer", "add-h", "remove-h", "clean", "generate"]


class _Export(wire.Record):
    """Require the same graph the current desktop session has inspected."""

    graph: Graph
    approval: wire.Digest
    folder: str = Field(min_length=1, max_length=4096)
    confirm: bool


def sign(domain: str, data: object) -> str:
    """Bind editor state or a torsion scan to its original desktop session."""
    return hmac.digest(
        current_app.extensions["catalog_review_key"],
        domain.encode() + b"\0" + canonical(data),
        "sha256",
    ).hex()


def _topology(graph: Graph, attrs: object) -> str:
    """Atom or bond changes invalidate all imported bracket and mapping hints."""
    zeros = [0] * len(graph.symbols)
    fields: list[object] = [
        graph.symbols,
        graph.charges or zeros,
        graph.isotopes or zeros,
        graph.bonds,
        attrs,
    ]
    if graph.dative:
        fields.append(graph.dative)
    if graph.haptic:
        fields.append([face.model_dump() for face in graph.haptic])
    return sign("sketch-atoms-v1", fields)


def reseal(graph: Graph, attrs: list[tuple[bool, int, int, int]]) -> Graph:
    """Bind per-atom annotations to a newly assembled graph in the same desktop session."""
    if len(attrs) != len(graph.symbols):
        raise ConfigError("Provide exactly one annotation per atom.")
    hints = _Hints(attributes=attrs, identity=_topology(graph, attrs))
    return graph.model_copy(update={"hints": hints})


def _dative(mol: Any) -> list[tuple[int, int]]:
    """Extract ordered donor and acceptor indices without collapsing bond types to floats."""
    from rdkit import Chem

    return [
        (edge.GetBeginAtomIdx(), edge.GetEndAtomIdx())
        for edge in mol.GetBonds()
        if edge.GetBondType() == Chem.BondType.DATIVE
    ]


def _file_molecule(mol: Any, faces: list[Haptic]) -> Any:
    """Add V3000 haptic markers to a serialization copy only.

    Explicit faces avoid guessing whether neighbouring point donors belong
    to a single η contact. V3000 numbers endpoints from one.
    """
    from rdkit import Chem

    draft = Chem.RWMol(mol)
    coords = draft.GetConformer()
    for face in faces:
        marker = draft.AddAtom(Chem.AtomFromSmarts("*"))
        xyz = [tuple(coords.GetAtomPosition(i)) for i in face.atoms]
        coords.SetAtomPosition(
            marker, tuple(math.fsum(col) / len(xyz) for col in zip(*xyz, strict=True))
        )
        draft.AddBond(marker, face.metal, Chem.BondType.DATIVE)
        edge = draft.GetBondBetweenAtoms(marker, face.metal)
        ends = " ".join(str(i + 1) for i in face.atoms)
        edge.SetProp("_MolFileBondEndPts", f"({len(face.atoms)} {ends})")
        edge.SetProp("_MolFileBondAttach", "ALL")
    return draft.GetMol()


def _read_markers(mol: Any, block: str) -> tuple[Any, list[Haptic]]:
    """Accept only unambiguous dative dummy-to-metal ENDPTS groups.

    Remove marker atoms in descending order and remap all atom indices,
    including groups that share an entire face on different metal centres.
    """
    from rdkit import Chem

    marks: set[int] = set()
    groups: list[tuple[int, list[int]]] = []
    atom_ids: dict[str, int] = {}
    for edge in mol.GetBonds():
        ends = edge.HasProp("_MolFileBondEndPts")
        attach = edge.HasProp("_MolFileBondAttach")
        if not ends and not attach:
            continue
        marker = edge.GetBeginAtom()
        metal = edge.GetEndAtom()
        if (
            not ends
            or not attach
            or edge.GetProp("_MolFileBondAttach") != "ALL"
            or edge.GetBondType() != Chem.BondType.DATIVE
            or marker.GetAtomicNum()
            or marker.GetDegree() != 1
            or marker.GetFormalCharge()
            or marker.GetIsotope()
            or marker.GetAtomMapNum()
            or not is_metal(metal.GetSymbol())
        ):
            raise ConfigError("Use one neutral haptic marker per donor group with ATTACH=ALL.")
        # Unlike the endpoints of an ordinary bond, the numbers inside
        # ENDPTS are kept verbatim by RDKit, including non-sequential IDs.
        if not atom_ids:
            rows = block.partition("M  V30 BEGIN ATOM")[2].partition("M  V30 END ATOM")[0]
            numbers = re.findall(r"(?m)^M  V30[ \t]+([1-9][0-9]{0,8})[ \t]+", rows)
            atom_ids = {n: i for i, n in enumerate(numbers)}
            if len(atom_ids) != mol.GetNumAtoms() or len(numbers) != len(atom_ids):
                raise ConfigError("Use a V3000 atom table with unique positive identifiers.")
        raw = edge.GetProp("_MolFileBondEndPts")
        if not re.fullmatch(r"\(\s*[2-8](?:\s+[1-9][0-9]{0,8}){2,8}\s*\)", raw):
            raise ConfigError("Invalid haptic endpoint list.")
        count, *labels = raw[1:-1].split()
        if len(labels) != int(count) or any(
            n not in atom_ids or not mol.GetAtomWithIdx(atom_ids[n]).GetAtomicNum() for n in labels
        ):
            raise ConfigError("Haptic endpoints must be real ligand atoms.")
        marks.add(marker.GetIdx())
        groups.append((metal.GetIdx(), [atom_ids[n] for n in labels]))
    if not groups:
        return mol, []
    atoms = [i for i in range(mol.GetNumAtoms()) if i not in marks]
    if len(groups) > _LIMIT or len(atoms) > _LIMIT:
        raise ConfigError("Too many atoms or haptic markers for the sketcher.")
    ids = {old: new for new, old in enumerate(atoms)}
    faces = [Haptic(metal=ids[m], atoms=[ids[i] for i in face]) for m, face in groups]
    draft = Chem.RWMol(mol)
    for index in sorted(marks, reverse=True):
        draft.RemoveAtom(index)
    clean = draft.GetMol()
    Chem.SanitizeMol(clean)
    return clean, faces


def _disconnected(mol: Any, faces: list[Haptic] | None) -> bool:
    """Check component membership after linking each π face to its metal."""
    from rdkit import Chem

    membership = [0] * mol.GetNumAtoms()
    for k, indices in enumerate(Chem.GetMolFrags(mol)):
        for i in indices:
            membership[i] = k
    for face in faces or ():
        old, new = membership[face.atoms[0]], membership[face.metal]
        membership = [new if n == old else n for n in membership]
    return len(set(membership)) > 1


def coordinates(mol: Any) -> list[_Point]:
    """Give the builder and torsion scans JSON coordinates without negative zero."""
    return [
        (x or 0.0, y or 0.0, z or 0.0) for x, y, z in mol.GetConformer().GetPositions().tolist()
    ]


def graph(
    mol: Any,
    kind: _Kind = "explicit",
    *,
    multiplicity: int | None = None,
    haptic: list[Haptic] | None = None,
) -> Graph:
    """Preserve supported bond orders and atom metadata on imports and fragment previews."""
    from rdkit import Chem

    if mol.GetNumAtoms() > _LIMIT:
        raise ConfigError(f"The sketcher accepts up to {_LIMIT} atoms including hydrogens.")
    atoms = list(mol.GetAtoms())
    result = Graph(
        symbols=[a.GetSymbol() for a in atoms],
        positions=coordinates(mol),
        charges=[a.GetFormalCharge() for a in atoms],
        isotopes=[a.GetIsotope() for a in atoms],
        bonds=[
            (b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondTypeAsDouble())
            for b in mol.GetBonds()
            if b.GetBondType() != Chem.BondType.DATIVE
        ],
        dative=_dative(mol) or None,
        haptic=haptic,
        multiplicity=multiplicity,
        connectivity=kind,
    )
    attrs = [
        (a.GetNoImplicit(), a.GetNumExplicitHs(), a.GetNumRadicalElectrons(), a.GetAtomMapNum())
        for a in atoms
    ]
    return reseal(result, attrs)


def portable(graph: Graph) -> Graph:
    """Keep only matching bracket annotations and discard the ephemeral session seal."""
    hints = graph.hints
    if hints and hmac.compare_digest(hints.identity, _topology(graph, hints.attributes)):
        return graph.model_copy(update={"hints": hints.model_copy(update={"identity": "0" * 64})})
    return graph.model_copy(update={"hints": None})


def build(graph: Graph, warnings: list[str]) -> Any:
    """Rebuild a draft for the editor, fragment placement and torsion scans from data only."""
    from rdkit import Chem

    hints = graph.hints
    if hints and (
        len(hints.attributes) != len(graph.symbols)
        or not hmac.compare_digest(hints.identity, _topology(graph, hints.attributes))
    ):
        hints = None
        warnings.append("Topology changed. Review valence, radicals and atom labels after editing.")
    draft = Chem.RWMol()
    coords = Chem.Conformer(len(graph.symbols))
    coords.Set3D(True)
    for i, symbol in enumerate(graph.symbols):
        a = Chem.Atom(symbol)
        if graph.charges:
            a.SetFormalCharge(graph.charges[i])
        if graph.isotopes:
            a.SetIsotope(graph.isotopes[i])
        if hints:
            no_implicit, hs, radicals, number = hints.attributes[i]
            a.SetNoImplicit(no_implicit)
            a.SetNumExplicitHs(hs)
            a.SetNumRadicalElectrons(radicals)
            a.SetAtomMapNum(number)
        if is_metal(symbol) or (not hints and (symbol == "H" or graph.connectivity != "explicit")):
            a.SetNoImplicit(True)
        draft.AddAtom(a)
        coords.SetAtomPosition(i, graph.positions[i])
    orders = {
        1: Chem.BondType.SINGLE,
        1.5: Chem.BondType.AROMATIC,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
    }
    for i, j, order in graph.bonds:
        draft.AddBond(i, j, orders[order])
    for donor, metal in graph.dative or ():
        draft.AddBond(donor, metal, Chem.BondType.DATIVE)
    mol = draft.GetMol()
    mol.AddConformer(coords)
    return mol


def valid(mol: Any, warnings: list[str]) -> bool:
    """Validate editor, fragment and scan molecules without returning native diagnostics."""
    from rdkit import Chem

    charges = [a.GetFormalCharge() for a in mol.GetAtoms()]
    coordination = _dative(mol)
    status = Chem.SanitizeMol(mol, catchErrors=True)
    if status:
        if status == Chem.SanitizeFlags.SANITIZE_PROPERTIES:
            for issue in Chem.DetectChemistryProblems(mol):
                if issue.GetType() == "AtomValenceException":
                    warnings.append(
                        f"Check valence at atom {issue.GetAtomIdx() + 1}. Review bonds and charge."
                    )
        elif status == Chem.SanitizeFlags.SANITIZE_KEKULIZE:
            warnings.append("Check the aromatic ring, including any attached hydrogens.")
        warnings.append(
            "This draft is chemically incomplete. Check formal charges and bond orders."
        )
        return False
    if charges != [a.GetFormalCharge() for a in mol.GetAtoms()]:
        warnings.append("Set explicit formal charges and bond orders before normalization.")
        return False
    if coordination != _dative(mol):
        warnings.append(
            "A covalent bond would become dative. Specify donor-to-metal links explicitly."
        )
        return False
    Chem.AssignStereochemistryFrom3D(mol)
    return True


def _infer(graph: Graph) -> Graph:
    """Offer distance-based single bonds only after a deliberate request."""
    _require_nonmetal(graph.symbols)
    if graph.bonds:
        raise ConfigError("Start from unconnected atoms before guessing distance guides.")
    radii = [float(covalent_radii[atomic_numbers[s]]) for s in graph.symbols]
    pairs = [
        (j, i, 1.0)
        for i, p in enumerate(graph.positions)
        for j, q in enumerate(graph.positions[:i])
        if 0.32 < math.dist(p, q) < 1.18 * (radii[i] + radii[j])
    ]
    return Graph(
        symbols=graph.symbols,
        positions=graph.positions,
        charges=graph.charges,
        isotopes=graph.isotopes,
        multiplicity=graph.multiplicity,
        bonds=pairs,
        connectivity="inferred",
    )


def embed(mol: Any) -> Any:
    """Embed sketches and capped substituents reproducibly while preserving atom order."""
    from rdkit import Chem
    from rdkit.Chem import rdDistGeom

    _require_nonmetal([a.GetSymbol() for a in mol.GetAtoms()])
    if len(Chem.GetMolFrags(mol)) > 1:
        raise ConfigError("Generate 3D needs one connected molecule. Separate fragments first.")
    mol = Chem.AddHs(mol)
    if mol.GetNumAtoms() > _LIMIT:
        raise ConfigError("The generated molecule would exceed 256 atoms including hydrogens.")
    params: Any = rdDistGeom.ETKDGv3()
    params.randomSeed = 42
    params.maxIterations = 12
    params.numThreads = 1
    if hasattr(params, "timeout"):
        params.timeout = 8
    if rdDistGeom.EmbedMolecule(mol, params) != 0:
        raise ConfigError("Could not generate a 3D conformer. Check valences and ring geometry.")
    return mol


def _import(req: _Input, warnings: list[str]) -> Graph:
    """Read exactly one isolated molecule, rejecting partial multi-record imports."""
    from rdkit import Chem

    text = req.text.removeprefix("\ufeff")
    if "\x00" in text:
        raise ValueError("Embedded NUL.")
    if req.format in ("xyz", "extxyz"):
        source = iter_frames("sketch." + req.format, text.encode("utf8"))
        f = next(source)
        if next(source, None) is not None:
            raise ConfigError("Choose one XYZ frame. Use Molecules for a trajectory.")
        if any(f.pbc) or f.cell_angstrom is not None:
            raise ConfigError("The sketcher needs an isolated molecule without a cell.")
        if f.charge and not f.formal_charges:
            warnings.append(f"Charge {f.charge:+d} has no atomic assignments. Set formal charges.")
        warnings.append("XYZ has no bond orders. Check the geometry and electronic state.")
        draft = Graph(
            symbols=list(f.symbols),
            positions=list(f.positions_angstrom),
            charges=list(f.formal_charges or (0,) * len(f.symbols)),
            isotopes=list(f.isotopes or (0,) * len(f.symbols)),
            bonds=[],
            multiplicity=f.multiplicity,
            connectivity="none",
        )
        return _infer(draft) if req.infer else draft
    if req.infer:
        raise ConfigError("Distance guides are available for XYZ only.")
    multiplicity = None
    faces = None
    if req.format == "smiles":
        if not re.fullmatch(r"[!-~]{1,1024}", text.strip()):
            raise ConfigError("Enter a single SMILES string up to 1,024 characters.")
        options: Any = Chem.SmilesParserParams()
        options.removeHs = False
        options.parseName = False
        options.allowCXSMILES = False
        mol = Chem.MolFromSmiles(text.strip(), options)
    else:
        records = [block for block in re.split(r"(?m)^\$\$\$\$[ \t]*\r?\n?", text) if block.strip()]
        if len(records) != 1:
            raise ConfigError("Choose a single MOL or SDF structure.")
        mol = Chem.MolFromMolBlock(records[0], removeHs=False, sanitize=True, strictParsing=True)
        if mol and any(is_metal(a.GetSymbol()) for a in mol.GetAtoms()):
            # Native sanitation can silently replace a covalent metal bond by a dative one.
            original = Chem.MolFromMolBlock(records[0], removeHs=False, sanitize=False)
            if not original or _dative(original) != _dative(mol):
                raise ConfigError("Provide explicit donor-to-metal bond types in your structure.")
        if mol:
            mol, faces = _read_markers(mol, records[0])
        if req.format == "sdf":
            entries = re.findall(
                r"(?m)^>[ \t]*<CHEMREFINE_MULTIPLICITY>[^\n]*\n([^\n]*)", records[0]
            )
            if entries:
                if len(entries) != 1 or not re.fullmatch(r"[1-9][0-9]?", entries[0].strip()):
                    raise ConfigError("Check the CHEMREFINE_MULTIPLICITY field in the SDF record.")
                multiplicity = int(entries[0])
        warnings.append(
            "Retain the source file for SDF properties, atom labels and enhanced stereo groups."
        )
    if not mol or not 1 <= mol.GetNumAtoms() <= _LIMIT:
        raise ConfigError(
            "Check the structure format and valence. Import one molecule of up to 256 atoms."
        )
    if any(a.HasQuery() or not a.GetAtomicNum() for a in mol.GetAtoms()) or any(
        b.HasQuery()
        or b.GetBondType()
        not in (
            Chem.BondType.SINGLE,
            Chem.BondType.DOUBLE,
            Chem.BondType.TRIPLE,
            Chem.BondType.AROMATIC,
            Chem.BondType.DATIVE,
        )
        for b in mol.GetBonds()
    ):
        raise ConfigError("Use concrete elements and supported covalent or dative bonds.")
    if not mol.GetNumConformers() or not mol.GetConformer().Is3D():
        mol = embed(mol)
        warnings.append("Generated a 3D geometry with hydrogens. Check stereo and conformation.")
    return graph(mol, multiplicity=multiplicity, haptic=faces or None)


def _clean(mol: Any, warnings: list[str]) -> tuple[Any, str]:
    """Relax the current geometry using a bounded, local force field."""
    from rdkit import Chem
    from rdkit.Chem import rdForceFieldHelpers as ff

    if len(Chem.GetMolFrags(mol)) != 1 or mol.GetNumAtoms() < 2:
        raise ConfigError("Clean needs one connected molecule with at least two atoms.")
    if ff.MMFFHasAllMoleculeParams(mol):
        field = "MMFF94"
        status = ff.MMFFOptimizeMolecule(mol, maxIters=250)
    elif ff.UFFHasAllMoleculeParams(mol):
        field = "UFF"
        status = ff.UFFOptimizeMolecule(mol, maxIters=250)
    else:
        raise ConfigError("Neither force field has parameters for these atoms. Coordinates kept.")
    if status < 0:
        raise ConfigError("The force field could not initialize. Coordinates kept.")
    if status > 0:
        warnings.append("Reached the 250-iteration limit. The geometry has not converged.")
    warnings.append("Force-field coordinates are a starting point. Verify before a calculation.")
    return mol, field


def _remove_h(mol: Any) -> Any:
    """Keep mapped and isotopically distinct hydrogens when hiding ordinary H."""
    from rdkit import Chem

    params: Any = Chem.RemoveHsParameters()
    params.removeMapped = False
    return Chem.RemoveHs(mol, params)


def report(graph: Graph, warnings: list[str], field: str = "") -> Row:
    """Derive chemistry and export approval from the current sketch or fragment preview."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    mol = build(graph, warnings)
    accepted = valid(mol, warnings)
    metal = any(map(is_metal, graph.symbols))
    if metal:
        warnings.append(
            "Review metal coordination, charge and spin. Valence checks alone cannot "
            "establish a stable complex or ground state."
        )
    clash = any(
        math.dist(p, q) < 0.32 for i, p in enumerate(graph.positions) for q in graph.positions[:i]
    )
    if clash:
        warnings.append("Atoms closer than 0.32 Å need attention. Separate them before export.")
    if graph.connectivity != "explicit":
        warnings.append("Connectivity is unverified. Review every bond, order and charge.")
    hidden = 0
    formula = smiles = ""
    if accepted:
        formula = CalcMolFormula(mol)
        if graph.connectivity == "explicit":
            hidden = sum(a.GetNumImplicitHs() + a.GetNumExplicitHs() for a in mol.GetAtoms())
            if graph.haptic:
                warnings.append(
                    "Haptic contacts use V3000 endpoint groups. SMILES is omitted. "
                    "XYZ has coordinates only."
                )
            else:
                smiles = Chem.MolToSmiles(_remove_h(mol), isomericSmiles=True)
            if hidden:
                warnings.append(
                    "Formula includes implicit hydrogens. XYZ contains only visible atoms."
                )
            if _disconnected(mol, graph.haptic):
                warnings.append("Disconnected components are present. Check fragment charges.")
            if any(
                a.GetNumRadicalElectrons() and not is_metal(a.GetSymbol()) for a in mol.GetAtoms()
            ):
                warnings.append("Check radical sites and choose the electronic state separately.")
            if any(a.GetChiralTag() or a.GetIsotope() for a in mol.GetAtoms()) or any(
                b.GetStereo() for b in mol.GetBonds()
            ):
                warnings.append(
                    "Stereo follows the 3D geometry. Check it against the input. "
                    "XYZ omits isotope labels and connectivity."
                )
    body = graph.model_dump(exclude_none=True)
    body.setdefault("charges", [0] * len(graph.symbols))
    body.setdefault("isotopes", [0] * len(graph.symbols))
    allowed = accepted and not clash and graph.connectivity == "explicit"
    if graph.multiplicity is not None:
        try:
            check_electrons(
                tuple(graph.symbols) + ("H",) * hidden, sum(graph.charges or []), graph.multiplicity
            )
        except ValueError:
            warnings.append("Multiplicity and charge are incompatible with the electron count.")
            allowed = False
        if hidden:
            warnings.append(
                "Use explicit hydrogen positions before exporting a spin-labelled structure."
            )
            allowed = False
    return {
        "graph": body,
        "valid": accepted,
        "formula": formula,
        "smiles": smiles,
        "charge": sum(graph.charges or []),
        "implicit_h": hidden,
        "force_field": field,
        "warnings": warnings,
        "approval": sign("sketch-export-v1", body) if allowed else "",
    }


def _edit(req: _Edit, warnings: list[str]) -> tuple[Graph, str]:
    """Edit a copy; arbitrary drawing intermediates can always be inspected."""
    from rdkit import Chem

    draft = req.graph
    if req.action == "inspect":
        return draft, ""
    if req.action == "infer":
        return _infer(draft), ""
    _require_nonmetal(draft.symbols)
    if draft.connectivity != "explicit":
        raise ConfigError("Review and accept the graph before changing its chemistry.")
    mol = build(draft, warnings)
    if not valid(mol, warnings):
        raise ConfigError(warnings[-1])
    if req.action == "generate":
        mol = embed(mol)
        warnings.append("Generated a fresh trial conformation with explicit hydrogens.")
    elif req.action == "clean":
        mol, field = _clean(mol, warnings)
        return graph(mol, multiplicity=draft.multiplicity), field
    elif req.action == "add-h":
        mol = Chem.AddHs(mol, addCoords=True)
    else:
        mol = _remove_h(mol)
        if any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
            warnings.append(
                "Some hydrogens carry isotope or structural information and were retained."
            )
    return graph(mol, multiplicity=draft.multiplicity), ""


def _save(req: _Export) -> Row:
    """Export fresh private files in a unique directory without replacing user data."""
    from rdkit import Chem, rdBase

    review = report(req.graph, [])
    if (
        not req.confirm
        or not review["approval"]
        or not hmac.compare_digest(review["approval"], req.approval)
    ):
        raise ConfigError("Inspect this exact molecule again and confirm the export.")
    folder = Path(io.expand_home(req.folder))
    if not folder.is_absolute() or "\x00" in req.folder or not io.dir_there(folder):
        raise ConfigError("Choose an existing absolute folder.")
    mol = build(req.graph, [])
    valid(mol, [])
    marked = _file_molecule(mol, req.graph.haptic) if req.graph.haptic else mol
    block = Chem.MolToMolBlock(marked, includeStereo=True, forceV3000=True)
    if any(map(is_metal, req.graph.symbols)):
        reread = Chem.MolFromMolBlock(block, removeHs=False)
        if not reread:
            raise ConfigError("The writer could not preserve directed coordination bonds.")
        clean, faces = _read_markers(reread, block)
        saved = graph(clean, haptic=faces or None)
        original = req.graph
        zeros = [0] * len(original.symbols)
        if (
            sorted(saved.dative or []) != sorted(original.dative or [])
            or faces != (original.haptic or [])
            or saved.symbols != original.symbols
            or saved.charges != (original.charges or zeros)
            or saved.isotopes != (original.isotopes or zeros)
            or _metal_links(saved) != _metal_links(original)
        ):
            raise ConfigError("The writer could not preserve the coordination topology.")
    spin = req.graph.multiplicity
    spin_comment = f" multiplicity={spin}" if spin is not None else ""
    sdf_field = f">  <CHEMREFINE_MULTIPLICITY>\n{spin}\n\n" if spin is not None else ""
    xyz = io.plain_xyz_text(
        [
            (s, v[0], v[1], v[2])
            for s, v in zip(req.graph.symbols, req.graph.positions, strict=True)
        ],
        comment=f"charge={review['charge']}{spin_comment} visible atoms only",
    )
    dest = folder / ("ChemRefine-sketch-" + secrets.token_hex(5))
    record = {
        "version": "chemrefine.sketch/1",
        "rdkit_version": rdBase.rdkitVersion,
        "coordinate_units": "angstrom",
        "atom_annotations": [
            {
                "atom_map": a.GetAtomMapNum(),
                "radical_electrons": a.GetNumRadicalElectrons(),
                "hidden_h": a.GetNumExplicitHs() + a.GetNumImplicitHs(),
            }
            for a in mol.GetAtoms()
        ],
        "graph": {k: v for k, v in review["graph"].items() if k != "hints"},
        "formula": review["formula"],
        "smiles": review["smiles"],
        "implicit_h": review["implicit_h"],
        "charge": review["charge"],
        "warnings": review["warnings"],
    }
    if spin is not None:
        record["multiplicity"] = spin
    payload = {
        "molecule.mol": block.encode(),
        "molecule.sdf": (block + sdf_field + "$$$$\n").encode(),
        "molecule.xyz": xyz.encode(),
        "sketch.json": canonical(record),
    }
    with io.user_write(dest):
        portable_files.mkdir_private(dest)
        for name, body in payload.items():
            with os.fdopen(
                portable_files.open_private(dest / name, exclusive=True), "wb"
            ) as stream:
                stream.write(body)
    return {"path": str(dest), "files": list(payload)}


def _metal_links(g: Graph) -> set[_Bond]:
    """Keep explicit metal-metal links and their integer orders separate from proximity."""
    return {
        (min(i, j), max(i, j), order)
        for i, j, order in g.bonds
        if is_metal(g.symbols[i]) and is_metal(g.symbols[j])
    }


@routes.post("/import")
@routes.post("/edit")
@routes.post("/export")
def sketch() -> Row:
    """Allow structured requests only from an authenticated, local desktop session."""
    from rdkit import rdBase

    if (
        not current_app.config["CHEMREFINE_DESKTOP"]
        or request.remote_addr != "127.0.0.1"
        or not request.host.startswith("127.0.0.1:")
        or request.origin != f"http://{request.host}"
        or request.mimetype != "application/json"
        or request.args
        or not 0 < (request.content_length or 0) <= 5 * 1024**2
    ):
        raise ConfigError("Open the sketcher in the local desktop and check the input size.")
    body = compute.decode_object(request.get_data(cache=False))
    warnings: list[str] = []
    try:
        raw = canonical(body)
        with rdBase.BlockLogs():
            if request.path.endswith("/import"):
                graph = _import(_Input.model_validate_json(raw), warnings)
                return report(graph, warnings)
            if request.path.endswith("/edit"):
                graph, field = _edit(_Edit.model_validate_json(raw), warnings)
                return report(graph, warnings, field)
            return _save(_Export.model_validate_json(raw))
    except (ValueError, TypeError, RuntimeError, OverflowError, IndexError):
        raise ConfigError(
            "Check elements, coordinates, charges and bond orders. "
            "Use a single molecule of up to 256 atoms."
        ) from None
