"""Local molecular editing with explicit restraint residuals and atom-preserving 2D views."""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal, Self

from flask import Blueprint
from pydantic import Field, model_validator

from chemrefine.catalog_models import canonical
from chemrefine.errors import ConfigError
from chemrefine.gui import modeling_geometry as geo
from chemrefine.gui import modeling_symmetry as sym
from chemrefine.gui import sketch, visuals
from chemrefine.remote_wire import Record

routes = Blueprint("modeling", __name__, url_prefix="/api/modeling")
Row = dict[str, Any]
_Atom = Annotated[int, Field(ge=0, lt=256)]


class _Constraint(Record):
    """Ordered, zero-based atom rows with targets in angstrom or degrees."""

    ids: list[_Atom] = Field(min_length=2, max_length=4)
    target: float = Field(allow_inf_nan=False)

    @model_validator(mode="after")
    def _range(self) -> Self:
        """Refuse singular targets and repeated rows before calling the native library."""
        n = len(self.ids)
        low, high = {2: (0.32, 20), 3: (1, 179), 4: (-180, 180)}[n]
        if len(set(self.ids)) != n or not low <= self.target <= high:
            raise ConfigError("Use distinct atoms and 0.32-20 Å, 1-179° or a signed torsion ±180°.")
        return self


class _Draft(geo.Structure):
    """Persist the drawing and restraint set without a save destination or session approval."""

    constraints: list[_Constraint] = Field(default_factory=list, max_length=12)

    @model_validator(mode="after")
    def _indices(self) -> Self:
        """Rows must be present and a constraint has only one target in either direction."""
        seen: set[tuple[int, ...]] = set()
        for item in self.constraints:
            ids = tuple(item.ids)
            if self.cell or max(ids) >= len(self.graph.symbols) or min(ids, ids[::-1]) in seen:
                raise ConfigError("Use one target per coordinate in a finite structure.")
            seen.add(min(ids, ids[::-1]))
        return self


def portable_draft(raw: object, *, resume: bool) -> Row:
    """Validate modeling data and rebind atom hints on desktop workspace restore."""
    draft = _Draft.model_validate_json(canonical(raw))
    g = draft.graph
    if g.hints:
        if len(g.hints.attributes) != len(g.symbols):
            raise ConfigError("Check saved atom annotations.")
        g = sketch.reseal(g, g.hints.attributes) if resume else sketch.portable(g)
    return draft.model_copy(update={"graph": g}).model_dump(mode="json", exclude_none=True)


class _Relax(_Draft):
    """A short pinned preview or a bounded minimization of the current draft."""

    pin: _Atom | None = None
    preview: bool = False


class _Stereo(geo.Structure):
    """One tetrahedral stereocentre or the ends of one double bond."""

    ids: list[_Atom] = Field(min_length=1, max_length=2)
    label: Literal["R", "S", "E", "Z"]


def _molecule(g: sketch.Graph) -> Any:
    """Keep explicit-bond chemistry separate from coordinated and inferred drafts."""
    if g.connectivity != "explicit" or any(map(sketch.is_metal, g.symbols)) or g.dative or g.haptic:
        raise ConfigError("Use reviewed, explicit bonding on a nonmetal molecule.")
    warnings: list[str] = []
    mol = sketch.build(g, warnings)
    if warnings or not sketch.valid(mol, warnings):
        raise ConfigError(warnings[-1])
    return mol


def _stereo_labels(mol: Any) -> list[Row]:
    """Report CIP labels for potential centres and double bonds, including unassigned sites."""
    from rdkit import Chem

    Chem.AssignCIPLabels(mol, maxRecursiveIterations=100000)
    result: list[Row] = []
    for item in Chem.FindPotentialStereo(mol):
        site = item.centeredOn
        if item.type == Chem.StereoType.Atom_Tetrahedral:
            obj = mol.GetAtomWithIdx(site)
            ids = [site]
        elif item.type == Chem.StereoType.Bond_Double:
            obj = mol.GetBondWithIdx(site)
            ids = [obj.GetBeginAtomIdx(), obj.GetEndAtomIdx()]
        else:
            continue
        result.append(
            {"ids": ids, "label": obj.GetProp("_CIPCode") if obj.HasProp("_CIPCode") else "?"}
        )
    return result


def _stereo(req: _Stereo) -> sketch.Graph:
    """Re-embed an assigned stereoisomer and verify the selected configuration in 3D."""
    from rdkit import Chem

    g = req.molecule()
    mol = _molecule(g)
    labels = _stereo_labels(mol)
    source = next((v for v in labels if v["ids"] == req.ids), None)
    atom = len(req.ids) == 1
    if not source or (req.label in ("R", "S")) != atom:
        raise ConfigError("Choose a detected stereocentre or stereogenic double bond.")
    if source["label"] == req.label:
        return g
    if atom:
        a = mol.GetAtomWithIdx(req.ids[0])
        if source["label"] == "?":
            a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
            Chem.AssignCIPLabels(mol, maxRecursiveIterations=100000)
        if not a.HasProp("_CIPCode") or a.GetProp("_CIPCode") != req.label:
            a.InvertChirality()
    else:
        b = mol.GetBondBetweenAtoms(*req.ids)
        if len(b.GetStereoAtoms()) != 2:
            raise ConfigError("Give the double bond a defined 3D geometry before switching E/Z.")
        for edge in mol.GetBonds():
            edge.SetBondDir(Chem.BondDir.NONE)
        b.SetStereo(Chem.BondStereo.STEREOCIS if req.label == "Z" else Chem.BondStereo.STEREOTRANS)
        Chem.SetDoubleBondNeighborDirections(mol)
    result = sketch.graph(sketch.embed(mol), multiplicity=g.multiplicity)
    checked = _stereo_labels(_molecule(result))
    if {"ids": req.ids, "label": req.label} not in checked:
        raise ConfigError("Could not verify the requested configuration after embedding.")
    return result


def _describe(s: geo.Structure) -> Row:
    """Lay out the same atom rows in a plane without changing the submitted 3D coordinates."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor

    g = s.graph
    body = g.model_dump(exclude_none=True)
    body.setdefault("charges", [0] * len(g.symbols))
    body.setdefault("isotopes", [0] * len(g.symbols))
    data: Row = {
        "graph": body,
        "cell": s.cell,
        "contacts": geo.contacts(s),
        "layout": [],
        "wedges": [],
        "stereo": [],
        "warnings": [],
        "can_edit": False,
    }
    if (
        s.cell
        or g.connectivity != "explicit"
        or any(map(sketch.is_metal, g.symbols))
        or g.dative
        or g.haptic
    ):
        data["warnings"].append(
            "2D editing, stereo and force fields require an explicit nonmetal graph."
        )
        return data
    data["can_edit"] = True
    notes = data["warnings"]
    mol = sketch.build(g, notes)
    if sketch.valid(mol, notes):
        data["stereo"] = _stereo_labels(mol)
        data["implicit"] = sum(a.GetNumImplicitHs() + a.GetNumExplicitHs() for a in mol.GetAtoms())
        data["smiles"] = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)
        rdDepictor.Compute2DCoords(mol)
        Chem.WedgeMolBonds(mol, mol.GetConformer())
        data["layout"] = [p[:2] for p in sketch.coordinates(mol)]
        for b in mol.GetBonds():
            direction = b.GetBondDir()
            if direction in (Chem.BondDir.BEGINWEDGE, Chem.BondDir.BEGINDASH):
                data["wedges"].append(
                    [b.GetBeginAtomIdx(), b.GetEndAtomIdx(), direction == Chem.BondDir.BEGINDASH]
                )
    return data


def _value(mol: Any, ids: list[int]) -> float:
    """Measure signed torsions using the same coordinate convention as the optimizer."""
    from rdkit.Chem import rdMolTransforms as transform

    getter: dict[int, Any] = {
        2: transform.GetBondLength,
        3: transform.GetAngleDeg,
        4: transform.GetDihedralDeg,
    }
    value = float(getter[len(ids)](mol.GetConformer(), *ids))
    if not math.isfinite(value):
        raise ConfigError("Separate coincident or collinear sites before applying constraints.")
    return value


def _relax(req: _Relax) -> Row:
    """Optimize a copy with harmonic restraints and an optional exactly fixed dragged atom."""
    from rdkit.Chem import rdForceFieldHelpers as ff

    g = req.molecule()
    if len(g.symbols) < 2 or (req.pin is not None and req.pin >= len(g.symbols)):
        raise ConfigError("Choose at least two atoms and a valid drag handle.")
    mol = _molecule(g)
    if any(a.GetNumImplicitHs() + a.GetNumExplicitHs() for a in mol.GetAtoms()):
        raise ConfigError("Add hydrogen coordinates before relaxing.")
    if any(math.dist(p, q) < 1e-4 for i, p in enumerate(g.positions) for q in g.positions[:i]):
        raise ConfigError("Separate overlapping sites before relaxation.")
    if ff.MMFFHasAllMoleculeParams(mol):
        family = "MMFF"
        field = ff.MMFFGetMoleculeForceField(
            mol, ff.MMFFGetMoleculeProperties(mol), ignoreInterfragInteractions=False
        )
    elif ff.UFFHasAllMoleculeParams(mol):
        family = "UFF"
        field = ff.UFFGetMoleculeForceField(mol, ignoreInterfragInteractions=False)
    else:
        raise ConfigError("No complete force-field parameters are available for this structure.")
    if not field:
        raise ConfigError("The selected force field could not initialize.")
    if req.pin is not None:
        field.AddFixedPoint(req.pin)
    for item in req.constraints:
        _value(mol, item.ids)
        name, k = {2: ("Distance", 10000.0), 3: ("Angle", 5.0), 4: ("Torsion", 5.0)}[len(item.ids)]
        setter = getattr(field, f"{family}Add{name}Constraint")
        setter(*item.ids, False, item.target, item.target, k)
    field.Initialize()
    status = field.Minimize(maxIts=12 if req.preview else 400)
    if status < 0 or not math.isfinite(field.CalcEnergy()):
        raise ConfigError("The minimizer failed. Review the geometry and constraints.")
    result = sketch.Graph.model_validate({**g.model_dump(), "positions": sketch.coordinates(mol)})
    if req.preview:
        return {"positions": result.positions}
    values = []
    for item in req.constraints:
        actual = _value(mol, item.ids)
        residual = actual - item.target
        if len(item.ids) == 4:
            residual = (residual + 180) % 360 - 180
        values.append({"actual": actual, "residual": residual})
    return {
        **_describe(geo.Structure(graph=result)),
        "residuals": values,
        "field": "MMFF94" if family == "MMFF" else family,
        "converged": status == 0,
    }


@routes.post("/inspect", defaults={"action": "inspect"})
@routes.post("/relax", defaults={"action": "relax"})
@routes.post("/stereo", defaults={"action": "stereo"})
@routes.post("/symmetry", defaults={"action": "symmetry"})
@routes.post("/solvate", defaults={"action": "solvate"})
@routes.post("/cif", defaults={"action": "cif"})
@routes.post("/export", defaults={"action": "export"})
def modeling(action: str) -> Row:
    """Accept bounded local JSON and return a new draft, never a running calculation."""
    from rdkit import rdBase

    body = visuals.desktop_body(1024**2)
    try:
        raw = canonical(body)
        with rdBase.BlockLogs():
            if action == "inspect":
                return _describe(geo.Structure.model_validate_json(raw))
            if action == "relax":
                return _relax(_Relax.model_validate_json(raw))
            if action == "stereo":
                g = _stereo(_Stereo.model_validate_json(raw))
                return _describe(geo.Structure(graph=g))
            if action == "symmetry":
                req = sym.Symmetry.model_validate_json(raw)
                operations, g = sym.find_operations(req)
                if req.operation is None:
                    return {"operations": operations}
                return _describe(geo.Structure(graph=g))
            if action == "solvate":
                g = geo.solvate(geo.Solvent.model_validate_json(raw))
                return _describe(geo.Structure(graph=g))
            if action == "cif":
                s, note = geo.read_crystal(raw)
                return {**_describe(s), "note": note}
            if action == "export":
                from chemrefine.gui.modeling_render import export

                return export(raw)
    except (ValueError, RuntimeError, TypeError, IndexError, OverflowError, ArithmeticError):
        raise ConfigError(
            "Check atom rows, geometry, limits and the selected modeling settings."
        ) from None
    raise ConfigError("Choose a supported modeling action.")
