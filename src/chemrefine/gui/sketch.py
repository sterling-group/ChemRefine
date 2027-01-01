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
from pydantic import Field, model_validator

from chemrefine import compute, io, portable_files
from chemrefine import remote_wire as wire
from chemrefine.catalog_models import canonical
from chemrefine.errors import ConfigError
from chemrefine.scientific.inputs import iter_frames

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


class _Hints(wire.Record):
    """Keep bracket atom and atom-map semantics only while the graph topology is unchanged."""

    attributes: list[tuple[bool, _Bounded, _Bounded, Annotated[int, Field(ge=0, le=999999)]]] = (
        Field(max_length=_LIMIT)
    )
    identity: wire.Digest


class Graph(wire.Record):
    """Angstrom coordinates and a graph of distinct, zero-based atom pairs."""

    symbols: list[str] = Field(min_length=1, max_length=_LIMIT)
    positions: _PointList
    charges: _Charges | None = None
    isotopes: _Isotopes | None = None
    bonds: list[_Bond] = Field(max_length=_MAX_BONDS)
    connectivity: _Kind = "explicit"
    hints: _Hints | None = None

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
        seen = set()
        degrees = [0] * count
        for i, j, order in self.bonds:
            key = min(i, j), max(i, j)
            if i == j or max(i, j) >= count or key in seen or order not in (1, 1.5, 2, 3):
                raise ValueError("Invalid bond.")
            seen.add(key)
            degrees[i] += 1
            degrees[j] += 1
        if max(degrees) > 12:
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
    return sign(
        "sketch-atoms-v1", [graph.symbols, graph.charges, graph.isotopes, graph.bonds, attrs]
    )


def coordinates(mol: Any) -> list[_Point]:
    """Give the builder and torsion scans JSON coordinates without negative zero."""
    return [
        (x or 0.0, y or 0.0, z or 0.0) for x, y, z in mol.GetConformer().GetPositions().tolist()
    ]


def graph(mol: Any, kind: _Kind = "explicit") -> Graph:
    """Preserve supported bond orders and atom metadata on imports and fragment previews."""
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
        ],
        connectivity=kind,
    )
    attrs = [
        (a.GetNoImplicit(), a.GetNumExplicitHs(), a.GetNumRadicalElectrons(), a.GetAtomMapNum())
        for a in atoms
    ]
    hints = _Hints(attributes=attrs, identity=_topology(result, attrs))
    return result.model_copy(update={"hints": hints})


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
        elif symbol == "H" or graph.connectivity != "explicit":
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
    mol = draft.GetMol()
    mol.AddConformer(coords)
    return mol


def valid(mol: Any, warnings: list[str]) -> bool:
    """Validate editor, fragment and scan molecules without returning native diagnostics."""
    from rdkit import Chem

    charges = [a.GetFormalCharge() for a in mol.GetAtoms()]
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
    Chem.AssignStereochemistryFrom3D(mol)
    return True


def _infer(graph: Graph) -> Graph:
    """Offer distance-based single bonds only after a deliberate request."""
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
        bonds=pairs,
        connectivity="inferred",
    )


def embed(mol: Any) -> Any:
    """Embed sketches and capped substituents reproducibly while preserving atom order."""
    from rdkit import Chem
    from rdkit.Chem import rdDistGeom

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
        warnings.append(
            "XYZ has no bond orders. Original metadata and spin are not carried forward."
        )
        draft = Graph(
            symbols=list(f.symbols),
            positions=list(f.positions_angstrom),
            charges=list(f.formal_charges or (0,) * len(f.symbols)),
            isotopes=list(f.isotopes or (0,) * len(f.symbols)),
            bonds=[],
            connectivity="none",
        )
        return _infer(draft) if req.infer else draft
    if req.infer:
        raise ConfigError("Distance guides are available for XYZ only.")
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
        )
        for b in mol.GetBonds()
    ):
        raise ConfigError("Use concrete elements and single, double, triple or aromatic bonds.")
    if not mol.GetNumConformers() or not mol.GetConformer().Is3D():
        mol = embed(mol)
        warnings.append("Generated a 3D geometry with hydrogens. Check stereo and conformation.")
    return graph(mol)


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
    clash = any(
        math.dist(p, q) < 0.32 for i, p in enumerate(graph.positions) for q in graph.positions[:i]
    )
    if clash:
        warnings.append(
            "Atoms closer than 0.32 Å need attention. Generate a new 3D geometry before export."
        )
    if graph.connectivity != "explicit":
        warnings.append("Connectivity is unverified. Review every bond, order and charge.")
    hidden = 0
    formula = smiles = ""
    if accepted:
        formula = CalcMolFormula(mol)
        if graph.connectivity == "explicit":
            hidden = sum(a.GetNumImplicitHs() + a.GetNumExplicitHs() for a in mol.GetAtoms())
            smiles = Chem.MolToSmiles(_remove_h(mol), isomericSmiles=True)
            if hidden:
                warnings.append(
                    "Formula includes implicit hydrogens. XYZ contains only visible atoms."
                )
            if len(Chem.GetMolFrags(mol)) > 1:
                warnings.append("Disconnected components are present. Check fragment charges.")
            if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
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
        return graph(mol), field
    elif req.action == "add-h":
        mol = Chem.AddHs(mol, addCoords=True)
    else:
        mol = _remove_h(mol)
        if any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
            warnings.append(
                "Some hydrogens carry isotope or structural information and were retained."
            )
    return graph(mol), ""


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
    block = Chem.MolToMolBlock(mol, includeStereo=True, forceV3000=True)
    xyz = io.plain_xyz_text(
        [
            (s, v[0], v[1], v[2])
            for s, v in zip(req.graph.symbols, req.graph.positions, strict=True)
        ],
        comment=f"charge={review['charge']} visible atoms only",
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
    payload = {
        "molecule.mol": block.encode(),
        "molecule.sdf": (block + "$$$$\n").encode(),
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
