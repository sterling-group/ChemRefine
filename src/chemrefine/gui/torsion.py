"""Desktop torsion scans on independent copies of a validated, explicit molecular graph."""

from __future__ import annotations

import csv
import hmac
import io as streams
import math
import os
import secrets
from itertools import combinations, pairwise
from pathlib import Path
from typing import Annotated, Any, Literal

from flask import Blueprint, current_app, request
from pydantic import Field

from chemrefine import compute, io, portable_files
from chemrefine import remote_wire as wire
from chemrefine.catalog_models import canonical
from chemrefine.errors import ConfigError
from chemrefine.gui import sketch
from chemrefine.gui.reaction_plot import figure_bytes, plot_style

routes = Blueprint("torsion", __name__, url_prefix="/api/torsion")
Row = dict[str, Any]
_Index = Annotated[int, Field(ge=0, lt=256)]
_Step = Literal[5, 10, 15, 30, 45, 60]
_MAX_ERROR = 0.1
_ITERATIONS = 750


class _Target(wire.Record):
    """An ordered, zero-based ABCD choice, with rotation about BC."""

    graph: sketch.Graph
    atoms: list[_Index] = Field(min_length=4, max_length=4)


class _Point(_Target):
    """One inexpensive rigid preview at an absolute dihedral angle."""

    angle: float = Field(ge=0, le=360, allow_inf_nan=False)


class _Scan(_Target):
    """An exhaustive, non-repeating sample of one turn."""

    mode: Literal["rigid", "relaxed"]
    step: _Step


class _Export(wire.Record):
    """Only a reviewed, unaltered scan can leave the current session."""

    graph: sketch.Graph
    folder: str = Field(min_length=1, max_length=4096)
    confirm: bool


def _normalize(value: Any) -> Any:
    """Make integral floats and negative zero round-trip through JSON.stringify."""
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_normalize(v) for v in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _approval(graph: sketch.Graph, data: Row) -> str:
    """Bind topology, all coordinates, units and energies to one preview."""
    return sketch.sign("torsion-v1", _normalize([graph.model_dump(), data]))


def seal_scan(graph: sketch.Graph, data: Row) -> Row:
    """Approve only server-generated force-field or electronic energy profiles."""
    return {**data, "approval": _approval(graph, data)}


def verified_scan(graph: sketch.Graph, scan: Row) -> Row:
    """Verify the supplied result before exporting it or computing single points."""
    data = dict(scan)
    approval = data.pop("approval", None)
    try:
        expected = _approval(graph, data)
    except (ValueError, RecursionError):
        raise ConfigError("Check the scan data and review this geometry again.") from None
    if not isinstance(approval, str) or not hmac.compare_digest(
        approval.encode(), expected.encode()
    ):
        raise ConfigError("Run the scan on this geometry again before continuing.")
    return data


def _geometry(mol: Any, atoms: list[int]) -> float:
    """Avoid undefined dihedrals and singular coordinates before using native force fields."""
    from rdkit.Chem import rdMolTransforms as mt

    conf = mol.GetConformer()
    xyz = sketch.coordinates(mol)
    if not all(abs(c) <= 1e4 for v in xyz for c in v):
        raise ConfigError("The rotated coordinates are out of range. Check the input geometry.")
    if any(math.dist(p, q) < 0.32 for p, q in combinations(xyz, 2)):
        raise ConfigError(
            "Atoms overlap within 0.32 Å. Relax the structure or choose another axis."
        )
    a, b, c, d = atoms
    angles = (mt.GetAngleDeg(conf, a, b, c), mt.GetAngleDeg(conf, b, c, d))
    value = mt.GetDihedralDeg(conf, a, b, c, d)
    if not math.isfinite(value) or not all(0.01 < v < 179.99 for v in angles):
        raise ConfigError("Choose four non-collinear atoms to define the dihedral.")
    return (value % 360) % 360  # wrap negative near-zero residuals rounded to exactly 360


def _rotor(req: _Target) -> Any:
    """Require one component and a true non-ring, single central bond."""
    from rdkit import Chem

    g, atoms = req.graph, req.atoms
    if any(map(sketch.is_metal, g.symbols)):
        raise ConfigError(
            "Scan a free ligand. The organic force-field scan cannot model a metal complex."
        )
    if g.connectivity != "explicit":
        raise ConfigError("Review and confirm connectivity and formal charges first.")
    if len(set(atoms)) != 4 or max(atoms) >= len(g.symbols):
        raise ConfigError("Choose four different atoms from this structure.")
    warnings: list[str] = []
    mol = sketch.build(g, warnings)
    if warnings or not sketch.valid(mol, warnings):
        raise ConfigError(warnings[0])
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ConfigError("A torsion scan needs one connected molecule.")
    if any(not mol.GetBondBetweenAtoms(i, j) for i, j in pairwise(atoms)):
        raise ConfigError("Pick a connected path A-B-C-D in order.")
    middle = mol.GetBondBetweenAtoms(atoms[1], atoms[2])
    if middle.GetBondType() != Chem.BondType.SINGLE or middle.IsInRing():
        raise ConfigError("The central bond must be a non-ring single bond.")
    if any(a.GetTotalNumHs() for a in mol.GetAtoms()):
        raise ConfigError("Use Add H before scanning so every hydrogen has a position.")
    if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        raise ConfigError("Check radical sites. This force-field scan requires a closed shell.")
    _geometry(mol, atoms)
    return mol


def _method(mol: Any) -> str:
    """Choose one parameter set for the entire profile, including the starting energy."""
    from rdkit.Chem import rdForceFieldHelpers as ff

    if ff.MMFFHasAllMoleculeParams(mol):
        return "MMFF94"
    if ff.UFFHasAllMoleculeParams(mol):
        return "UFF"
    raise ConfigError("Neither MMFF94 nor UFF covers all atoms in this structure.")


def _field(mol: Any, method: str) -> Any:
    """Rebuild after each rotation so coordinates and nonbonded terms match."""
    from rdkit.Chem import rdForceFieldHelpers as ff

    field = (
        ff.MMFFGetMoleculeForceField(mol, ff.MMFFGetMoleculeProperties(mol))
        if method == "MMFF94"
        else ff.UFFGetMoleculeForceField(mol)
    )
    if field is None:
        raise ConfigError("Could not initialize the torsion force field.")
    return field


def _energy(mol: Any, method: str) -> float:
    """Evaluate the molecular energy in kcal/mol without the restraint potential."""
    value = float(_field(mol, method).CalcEnergy())
    if not math.isfinite(value):
        raise ConfigError("The force field returned a non-finite energy.")
    return value


def _relax(mol: Any, method: str, atoms: list[int], angle: float) -> None:
    """Restrain only the requested dihedral, then require a converged minimization."""
    ff = _field(mol, method)
    constrain = ff.MMFFAddTorsionConstraint if method == "MMFF94" else ff.UFFAddTorsionConstraint
    target = (angle + 180) % 360 - 180
    constrain(*atoms, False, target, target, 10.0)
    ff.Initialize()
    if ff.Minimize(maxIts=_ITERATIONS) != 0:
        raise ConfigError("Constrained relaxation did not converge. Check the starting conformer.")


def _stereochemistry(mol: Any) -> list[int]:
    """Re-read atom chirality from positions, ignoring prior tags on the conformer."""
    from rdkit import Chem

    check = Chem.Mol(mol)
    Chem.AssignStereochemistryFrom3D(check, replaceExistingTags=True)
    return [int(a.GetChiralTag()) for a in check.GetAtoms()]


def _point(origin: Any, method: str, atoms: list[int], angle: float, relaxed: bool) -> Row:
    """Resample from the same starting conformer independently of scan direction."""
    from rdkit import Chem
    from rdkit.Chem import rdMolTransforms as mt

    mol = Chem.Mol(origin)
    a, b, c, d = atoms
    mt.SetDihedralDeg(mol.GetConformer(), a, b, c, d, angle)
    actual = _geometry(mol, atoms)
    if relaxed:
        before = _stereochemistry(mol)
        _relax(mol, method, atoms, angle)
        actual = _geometry(mol, atoms)
        after = _stereochemistry(mol)
        if any(start and start != end for start, end in zip(before, after, strict=True)):
            raise ConfigError("Relaxation changed a stereocenter. Review the starting geometry.")
    tolerance = _MAX_ERROR if relaxed else 1e-5
    if abs(math.remainder(actual - angle, 360)) > tolerance:
        raise ConfigError("The measured angle missed the target. Try another starting geometry.")
    return {
        "angle": angle,
        "actual": actual,
        "energy": _energy(mol, method),
        "positions": sketch.coordinates(mol),
    }


def _calculate(req: _Point | _Scan) -> Row:
    """Compare previews with the input and profiles with their own sampled minimum."""
    from rdkit import rdBase

    mol = _rotor(req)
    method = _method(mol)
    if isinstance(req, _Point):
        point = _point(mol, method, req.atoms, req.angle, False)
        return {**point, "method": method, "relative": point["energy"] - _energy(mol, method)}
    points = []
    relaxed = req.mode == "relaxed"
    for angle in range(0, 360, req.step):
        try:
            points.append(_point(mol, method, req.atoms, angle, relaxed))
        except ConfigError as exc:
            raise ConfigError(f"Scan stopped at {angle}°. {exc}") from None
    low = min(p["energy"] for p in points)
    for p in points:
        p["relative"] = p["energy"] - low
    warnings = ["Sampled potential energies in kcal/mol. Local minima can depend on the input."]
    if method == "UFF":
        warnings.append("MMFF94 had incomplete parameters. UFF was used for every angle.")
    return seal_scan(
        req.graph,
        {
            "mode": req.mode,
            "step": req.step,
            "atoms": req.atoms,
            "method": method,
            "rdkit_version": rdBase.rdkitVersion,
            "points": points,
            "warnings": warnings,
        },
    )


def _plots(scan: Row, labels: str) -> dict[str, bytes]:
    """Render the same sampled polyline to editable vectors and a 600 dpi raster."""
    with plot_style():
        from matplotlib.figure import Figure

        fig = Figure(figsize=(7.2, 4.4), dpi=100, facecolor="white")
        ax = fig.add_axes((0.13, 0.18, 0.81, 0.59))
        points = scan["points"]
        x = [p["angle"] for p in points]
        y = [p["relative"] for p in points]
        low = y.index(min(y))
        ink, teal = "#19374d", "#00756e"
        fig.text(0.055, 0.91, labels, fontsize=15, color=ink, weight="bold")
        sub = f"{scan['mode'].title()} · {scan['method']} · {scan['step']}° spacing"
        fig.text(0.055, 0.84, sub, fontsize=10, color="#4f6578")
        fig.text(0.944, 0.84, f"Sampled minimum at {x[low]}°", ha="right", fontsize=9, color=teal)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#a6b8c8")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2ebee", linewidth=0.7)
        ax.tick_params(colors=ink, length=3)
        ax.set_xticks(range(0, 361, 45 if scan["step"] == 45 else 60))
        ax.set_xlim(-5, 365)
        top = max(max(y), 1e-5)
        ax.set_ylim(-0.05 * top, 1.12 * top)
        ax.plot([*x, 360], [*y, y[0]], color=teal, linewidth=1.7)
        ax.scatter(x, y, s=20, color=teal, edgecolors="white", linewidths=0.6, zorder=4)
        ax.scatter([360], y[:1], s=20, facecolors="white", edgecolors=teal, zorder=4)
        ax.scatter([x[low]], [y[low]], s=42, color="#c65320", edgecolors="white", zorder=5)
        ax.set_xlabel("Target dihedral (°)", color=ink, labelpad=6)
        ax.set_ylabel("Relative energy (kcal/mol)", color=ink, labelpad=6)
        fig.text(
            0.055,
            0.025,
            "Zero at the lowest sampled energy. The open marker repeats 0° at 360°.",
            color="#4f6578",
            fontsize=8,
        )
        return {"torsion." + fmt: figure_bytes(fig, fmt) for fmt in ("svg", "pdf", "png")}


def _save(req: _Export, scan: Row) -> Row:
    """Write only server-approved frames to a fresh, private directory."""
    folder = Path(io.expand_home(req.folder))
    if (
        not req.confirm
        or not folder.is_absolute()
        or "\0" in req.folder
        or not io.dir_there(folder)
    ):
        raise ConfigError("Confirm the export and choose an existing folder on this computer.")
    symbols = req.graph.symbols
    labels = "-".join(symbols[i] + str(i + 1) for i in scan["atoms"])
    files = _plots(scan, labels)
    table = streams.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow(
        ["target_deg", "actual_deg", "energy_kcal_mol", "relative_kcal_mol", "energy_hartree"]
    )
    frames = []
    hartrees = scan.get("quantum", {}).get("energy_hartree", [])
    for i, p in enumerate(scan["points"]):
        writer.writerow(
            [p["angle"], p["actual"], p["energy"], p["relative"], hartrees[i] if hartrees else ""]
        )
        frames.extend(
            [
                str(len(symbols)),
                f"{scan['method']} {scan['mode']} target={p['angle']} actual={p['actual']:.8f} "
                f"relative_kcal_mol={p['relative']:.10g}",
                *(
                    f"{s} {x:.12f} {y:.12f} {z:.12f}"
                    for s, (x, y, z) in zip(symbols, p["positions"], strict=True)
                ),
            ]
        )
    files["torsion.csv"] = table.getvalue().encode()
    files["torsion.xyz"] = ("\n".join(frames) + "\n").encode()
    files["torsion.json"] = canonical(
        {
            "version": "chemrefine.torsion/1",
            "graph": req.graph.model_dump(exclude={"hints"}),
            "scan": scan,
            "units": {"angles": "degrees", "positions": "angstrom", "energy": "kcal/mol"},
            "index_base": 0,
        }
    )
    dest = folder / ("ChemRefine-torsion-" + secrets.token_hex(5))
    with io.user_write(dest):
        portable_files.mkdir_private(dest)
        for name, content in files.items():
            with os.fdopen(
                portable_files.open_private(dest / name, exclusive=True), "wb"
            ) as handle:
                handle.write(content)
    return {"path": str(dest), "files": list(files)}


@routes.post("/scan")
@routes.post("/point")
@routes.post("/export")
def torsion() -> Row:
    """Restrict every operation to an authenticated local desktop request."""
    from rdkit import rdBase

    if (
        not current_app.config["CHEMREFINE_DESKTOP"]
        or request.remote_addr != "127.0.0.1"
        or not request.host.startswith("127.0.0.1:")
        or request.origin != f"http://{request.host}"
        or request.mimetype != "application/json"
        or request.args
        or not 0 < (request.content_length or 0) <= 4 * 1024**2
    ):
        raise ConfigError("Open torsion scanning in the local desktop and check the input size.")
    body = compute.decode_object(request.get_data(cache=False))
    try:
        if request.path.endswith("/export"):
            result = body.pop("scan", None)
            if not isinstance(result, dict):
                raise ConfigError("Review the complete torsion scan before exporting.")
            req = _Export.model_validate_json(canonical(body))
            return _save(req, verified_scan(req.graph, result))
        kind = _Point if request.path.endswith("/point") else _Scan
        with rdBase.BlockLogs():
            return _calculate(kind.model_validate_json(canonical(body)))
    except (ValueError, TypeError, RuntimeError, OverflowError, IndexError):
        raise ConfigError("Check the torsion settings, molecular graph and coordinates.") from None
