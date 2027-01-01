"""Bounded, in-memory structure import for guided desktop studies. No execution."""

from __future__ import annotations

import math
import os
import re
import secrets
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from ase.data import atomic_numbers
from pydantic import Field

from chemrefine import io, portable_files, roles, workflows
from chemrefine import remote_wire as wire
from chemrefine.errors import ConfigError
from chemrefine.scientific.inputs import check_electrons, iter_frames

_MAX_FRAMES = 500
_MAX_ATOMS = 1500
_MAX_TOTAL = 25000
Row = dict[str, Any]
Goal = Literal["energy", "relax", "screen"]
Coordinate = Annotated[float, Field(ge=-1e5, le=1e5, allow_inf_nan=False)]


def display_data() -> Row:
    """Share the chemistry library's unit conversions, colors and radii with the local viewer."""
    from ase.data import covalent_radii
    from ase.data.colors import jmol_colors

    from chemrefine.quantities import HARTREE_TO_KCALMOL, HARTREE_TO_KJMOL

    elements = {}
    for symbol, index in atomic_numbers.items():
        if index:
            rgb = jmol_colors[min(index, len(jmol_colors) - 1)]
            color = "#" + "".join(f"{round(channel * 255):02x}" for channel in rgb)
            elements[symbol] = [index, float(covalent_radii[index]), color]
    return {"elements": elements, "kcal": HARTREE_TO_KCALMOL, "kj": HARTREE_TO_KJMOL}


class _Import(wire.Record):
    """One plain-text coordinate file or one line of SMILES."""

    action: Literal["read"]
    format: Literal["xyz", "extxyz", "sdf", "mol", "smiles"]
    text: str = Field(min_length=1, max_length=4 * 1024**2)


class _Frame(wire.Record):
    """Imported Cartesian data. No source metadata is silently used in a different structure."""

    symbols: list[str] = Field(min_length=1, max_length=_MAX_ATOMS)
    positions: list[Annotated[list[Coordinate], Field(min_length=3, max_length=3)]] = Field(
        min_length=1, max_length=_MAX_ATOMS
    )

    def xyz(self, charge: int, multiplicity: int) -> str:
        """Validate coordinates, atom identities and spin parity before rendering plain XYZ."""
        if len(self.symbols) != len(self.positions) or not all(
            atomic_numbers.get(x) for x in self.symbols
        ):
            raise ConfigError("Check the element symbols and coordinates for each atom.")
        try:
            check_electrons(tuple(self.symbols), charge, multiplicity)
        except ValueError:
            raise ConfigError("Charge and multiplicity do not fit the electron count.") from None
        if len({tuple(round(x, 8) for x in row) for row in self.positions}) != len(self.symbols):
            raise ConfigError("Two atoms occupy the same position. Separate them before saving.")
        return io.plain_xyz_text(
            [(el, r[0], r[1], r[2]) for el, r in zip(self.symbols, self.positions, strict=True)],
            comment=f"charge={charge} multiplicity={multiplicity}",
        )


class _Save(wire.Record):
    """The desktop can create a new study or an exclusive XYZ export, never replace a project."""

    action: Literal["study", "export"]
    frames: list[_Frame] = Field(min_length=1, max_length=_MAX_FRAMES)
    folder: str = Field(min_length=1, max_length=4096)
    charge: int = Field(ge=-999, le=999)
    multiplicity: int = Field(ge=1, le=1000)
    goal: Goal = "energy"
    confirm: bool


def _graph_frame(mol: Any, original_count: int, *, embedded: bool) -> Row:
    """Read atom rows and zero-based bond endpoints from the very same RDKit graph."""
    from rdkit import Chem

    return {
        "symbols": [atom.GetSymbol() for atom in mol.GetAtoms()],
        "positions": mol.GetConformer().GetPositions().tolist(),
        "bonds": [[bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()] for bond in mol.GetBonds()],
        "charge": Chem.GetFormalCharge(mol),
        "multiplicity": None,
        "embedded": embedded,
        "unplaced_hydrogens": any(atom.GetTotalNumHs() for atom in mol.GetAtoms()),
        "hydrogens": mol.GetNumAtoms() - original_count,
        "annotated": True,
    }


def _mdl(text: str) -> Iterator[Row]:
    """Retain explicit 3D coordinates. Embed two-dimensional drawings with explicit hydrogens."""
    from rdkit import Chem
    from rdkit.Chem.rdDistGeom import EmbedMolecule

    for block in re.split(r"(?m)^\$\$\$\$[ \t]*\r?\n?", text):
        if not block.strip():
            continue
        mol = Chem.MolFromMolBlock(block, sanitize=True, removeHs=False, strictParsing=True)
        if mol is None or not mol.GetNumAtoms() or mol.GetNumAtoms() > _MAX_ATOMS:
            raise ValueError("Invalid structure.")
        embed = not mol.GetConformer().Is3D()
        original_count = mol.GetNumAtoms()
        if embed:
            mol = Chem.AddHs(mol)
            if mol.GetNumAtoms() > 256 or EmbedMolecule(mol, randomSeed=42, maxAttempts=10) != 0:
                raise ValueError("Cannot embed this 2D structure.")
        yield _graph_frame(mol, original_count, embedded=embed)


def _coordinates(req: _Import) -> Iterator[Row]:
    """Run the same isolated-molecule import rules used by scientific workflows."""
    text = req.text.removeprefix("\ufeff")
    if "\0" in text:
        raise ValueError("Expected UTF-8 text.")
    if req.format in ("mol", "sdf"):
        yield from _mdl(text)
        return
    if req.format == "smiles":
        if not re.fullmatch(r"[!-~]{1,256}", text.strip()):
            raise ConfigError("Enter one SMILES string of at most 256 characters.")
        mol, original_count = io.embed_smiles_molecule(text.strip(), preserve_explicit_h=True)
        # Match the scientific reader's atom-map check for SMILES with explicit labels.
        labels = [a.GetAtomMapNum() for a in mol.GetAtoms() if a.GetAtomMapNum()]
        if len(set(labels)) != len(labels) or any(label < 0 for label in labels):
            raise ValueError("Atom map numbers must be unique and positive.")
        yield _graph_frame(mol, original_count, embedded=True)
        return
    for frame in iter_frames("geometry.xyz", text.encode()):
        if any(frame.pbc) or frame.cell_angstrom is not None:
            raise ConfigError("Use isolated molecules here. Open periodic structures in Builder.")
        yield {
            "symbols": list(frame.symbols),
            "positions": [list(p) for p in frame.positions_angstrom],
            "bonds": [],
            "charge": frame.charge,
            "multiplicity": frame.multiplicity,
            "embedded": False,
            "hydrogens": 0,
            "annotated": frame.source_format != "xyz",
        }


def _read(req: _Import) -> Row:
    """Bound import and rendering work across a multi-structure file."""
    from rdkit import rdBase

    frames: list[Row] = []
    total = 0
    with rdBase.BlockLogs():
        for entry in _coordinates(req):
            symbols = entry["symbols"]
            total += len(symbols)
            if len(frames) >= _MAX_FRAMES or total > _MAX_TOTAL or len(symbols) > _MAX_ATOMS:
                raise ConfigError(
                    "Open up to 500 frames, 1,500 atoms per frame and 25,000 in total."
                )
            if not all(atomic_numbers.get(x) for x in symbols) or not all(
                math.isfinite(x) and abs(x) <= 1e5 for p in entry["positions"] for x in p
            ):
                raise ValueError("Unsupported atom or coordinate.")
            entry["nuclear_charge"] = sum(atomic_numbers[s] for s in symbols)
            frames.append(entry)
    if not frames:
        raise ValueError("No frames.")
    return {"frames": frames}


def _study(req: _Save, text: str) -> dict[str, str]:
    """Generate role-first choices exclusively from shipped, molecule-independent examples."""
    energy = req.goal == "energy"
    source = workflows.slurm_reference()["id"] if energy else "first-run"
    files = workflows.files(source)
    raw = yaml.safe_load(files["input.yaml"])
    steps = raw["steps"]
    if not energy:
        if req.goal == "relax":
            steps[:] = [{**steps[-1], "step": 1}]
            del files["templates/screen.inp"]
        for step in steps:
            step["operation"] = "opt_sp"
    raw.update(
        charge=req.charge, multiplicity=req.multiplicity, dispatch="local", max_gpus=0, max_cores=4
    )
    plan = roles.infer(raw)
    plan["nodes"].insert(0, {"id": "geometry", "role": "T01"})
    plan["links"].append({"source": "geometry", "target": "step1", "record": "D01"})
    for node in plan["nodes"]:
        if node["role"] in ("T28", "T30"):
            plan["links"].append(
                {"source": f"step{node['step']}", "target": node["id"], "record": "D03"}
            )
    raw["role_plan"] = plan
    if not roles.review(raw)["ready"]:
        raise ConfigError("The bundled plan has changed. Check this workflow in Builder.")
    files["input.yaml"] = yaml.safe_dump(raw, sort_keys=False)
    files["step1.xyz"] = text
    return files


def _save(req: _Save) -> Row:
    """Never change a source file or copy executable content supplied by a file upload."""
    path = Path(io.expand_home(req.folder))
    if not req.confirm or not path.is_absolute() or "\x00" in str(path):
        raise ConfigError("Confirm an absolute destination folder on this computer.")
    if sum(len(f.symbols) for f in req.frames) > _MAX_TOTAL:
        raise ConfigError("Reduce the number of frames before saving.")
    if any(frame.symbols != req.frames[0].symbols for frame in req.frames):
        raise ConfigError("Select frames with the same atom order for a single ensemble.")
    text = "".join(frame.xyz(req.charge, req.multiplicity) for frame in req.frames)
    if req.action == "study":
        return {"path": str(workflows.write_study(_study(req, text), path))}
    file = path / ("ChemRefine-geometry-" + secrets.token_hex(5) + ".xyz")
    with (
        io.user_write(file),
        os.fdopen(portable_files.open_private(file, exclusive=True), "wb") as out,
    ):
        out.write(text.encode())
    return {"xyz": str(file)}


def handle(body: Row) -> Row:
    """Hide parser diagnostics that could contain private molecular text or path details."""
    try:
        if body.get("action") == "read":
            return _read(_Import.model_validate(body))
        return _save(_Save.model_validate(body))
    except (ValueError, TypeError, RuntimeError, OverflowError, IndexError, OSError):
        raise ConfigError(
            "Check the format, atom coordinates and charge. Use XYZ, MOL, SDF or a single SMILES."
        ) from None
