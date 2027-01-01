"""Single-centre catalyst assemblies, atom tracking and coordination measurements."""

from __future__ import annotations

import csv
import hmac
import io
import math
import threading
from itertools import combinations, permutations
from typing import Annotated, Any, Literal

import numpy as np
from ase.data import atomic_numbers, chemical_symbols, covalent_radii
from flask import Blueprint, request
from pydantic import Field

from chemrefine import remote_wire as wire
from chemrefine.catalog_models import canonical
from chemrefine.errors import ConfigError
from chemrefine.gui import ligands, sketch, visuals
from chemrefine.gui.coordination_fit import GEOMETRIES, fit_ligand

routes = Blueprint("catalyst", __name__, url_prefix="/api/catalyst")
_LOCK = threading.Lock()
Row = dict[str, Any]
Vec = tuple[float, float, float]
Site = Annotated[int, Field(ge=0, lt=8)]
Atom = Annotated[int, Field(ge=0, lt=256)]
Length = Annotated[float, Field(ge=1, le=3.8, allow_inf_nan=False)]
Name = Annotated[str, Field(max_length=64, pattern=r"^[^\x00-\x1f]+$")]
_METALS = [s for s in chemical_symbols if sketch.is_metal(s)]
# Initial hypotheses, never calculated electronic states or optimized structures.
_EXAMPLES: dict[str, tuple[str, str, int, str, tuple[tuple[str, tuple[int, ...]], ...]]] = {
    "palladium": (
        "PdCl₂(dppe)",
        "Pd",
        2,
        "square-planar",
        (("dppe", (0, 1)), ("chloride", (2,)), ("chloride", (3,))),
    ),
    "ruthenium": (
        "cis-RuCl₂(bpy)₂",
        "Ru",
        2,
        "octahedral",
        (("bpy", (0, 1)), ("bpy", (2, 4)), ("chloride", (3,)), ("chloride", (5,))),
    ),
    "iron": (
        "[Fe(bpy)₃]²⁺",
        "Fe",
        2,
        "octahedral",
        (("bpy", (0, 1)), ("bpy", (2, 4)), ("bpy", (3, 5))),
    ),
    "n4py": (
        "[Fe(N4Py)]²⁺",
        "Fe",
        2,
        "octahedral",
        # The generated conformer can present either winding of the four
        # pyridyl donors. Fix the axial amine and fit the remaining order.
        (("n4py", (4,)),),
    ),
    "nickel": (
        "[Ni(en)₃]²⁺",
        "Ni",
        2,
        "octahedral",
        (("en", (0, 1)), ("en", (2, 4)), ("en", (3, 5))),
    ),
}


class _Layout(wire.Record):
    """Sites occupy fixed directions in the molecular frame, independent of the camera."""

    geometry: Name
    vectors: list[Vec] = Field(min_length=2, max_length=8)
    occupied: list[Atom | None] = Field(min_length=2, max_length=8)
    labels: list[Name | None] = Field(min_length=2, max_length=8)


class _Input(wire.Record):
    """Bounded, explicit desktop construction or measurement, never a calculation."""

    action: Literal["center", "example", "adopt", "state", "place", "remove", "inspect"]
    graph: sketch.Graph | None = None
    layout: _Layout | None = None
    geometry: Name = "octahedral"
    metal: str = Field(default="Ru", max_length=2)
    oxidation: int = Field(default=2, ge=-4, le=8)
    multiplicity: int | None = Field(default=None, ge=1, le=21)
    example: Name | None = None
    ligand: Name | None = None
    source: sketch.Graph | None = None
    smiles: str = Field(default="", max_length=256)
    donors: list[Atom] = Field(default_factory=list, max_length=6)
    selected: list[Site] = Field(default_factory=list, max_length=6)
    remove_site: Site | None = None
    lengths: list[Length] = Field(default_factory=list, max_length=6)
    roll: float = Field(default=0, ge=-180, le=180, allow_inf_nan=False)
    rank: int = Field(default=0, ge=0, lt=6)


class _Save(wire.Record):
    """Recompute all measured quantities from a reviewed, unchanged complex."""

    graph: sketch.Graph
    layout: _Layout
    folder: str = Field(min_length=1, max_length=4096)
    approval: wire.Digest
    confirm: bool


def _center(graph: sketch.Graph) -> int:
    """Require a single explicitly identified centre and directed coordination."""
    metals = [i for i, s in enumerate(graph.symbols) if sketch.is_metal(s)]
    if len(metals) != 1 or graph.connectivity != "explicit":
        raise ConfigError("Use one transition metal with confirmed connectivity.")
    center = metals[0]
    if any(center in (a, b) for a, b, _ in graph.bonds):
        raise ConfigError(
            "Use donor-to-metal coordinate bonds. Ordinary bonds to the metal are ambiguous."
        )
    return center


def _directions(geometry: str) -> list[Vec]:
    """Resolve an exact fixed template."""
    if geometry not in GEOMETRIES:
        raise ConfigError("Select a listed coordination geometry.")
    return GEOMETRIES[geometry]


def _single(
    symbol: str, charge: int, geometry: str, multiplicity: int | None
) -> tuple[sketch.Graph, _Layout]:
    """Place a metal ion at the origin with no implicit hydrogens."""
    if symbol not in _METALS:
        raise ConfigError("Choose a supported transition metal.")
    vectors = _directions(geometry)
    ion = sketch.Graph(
        symbols=[symbol],
        positions=[(0.0, 0.0, 0.0)],
        charges=[charge],
        isotopes=[0],
        bonds=[],
        multiplicity=multiplicity,
    )
    template = _Layout(
        geometry=geometry,
        vectors=vectors,
        occupied=[None] * len(vectors),
        labels=[None] * len(vectors),
    )
    return sketch.reseal(ion, [(True, 0, 0, 0)]), template


def _unit(graph: sketch.Graph, center: int, donor: int) -> Vec:
    """Read a unit metal-to-donor vector in the original frame."""
    d = np.subtract(graph.positions[donor], graph.positions[center])
    size = float(np.linalg.norm(d))
    if size < 0.32:
        raise ConfigError("A donor overlaps the centre. Review the input coordinates.")
    return float(d[0] / size), float(d[1] / size), float(d[2] / size)


def _adopt(graph: sketch.Graph, geometry: str) -> _Layout:
    """Assign imported dative bonds under a proper rotation. Never rotate the input geometry."""
    center = _center(graph)
    template = np.array(_directions(geometry))
    donors = [i for i, _ in graph.dative or []]
    n = len(template)
    if len(donors) > n:
        raise ConfigError("This template has fewer sites than the supplied donor bonds.")
    ids = list(range(n))
    vectors = template
    if donors:
        target = np.array([_unit(graph, center, i) for i in donors])
        # Enumerate at most 8! arrangements in batches. Proper rotations exclude
        # mirror images even in partially occupied tetrahedra or octahedra.
        choices = np.array(list(permutations(ids, len(donors))))
        best = math.inf
        for offset in range(0, len(choices), 512):
            selected = choices[offset : offset + 512]
            sample = template[selected]
            u, _, vt = np.linalg.svd(sample.transpose(0, 2, 1) @ target)
            u[:, :, 2] *= np.sign(np.linalg.det(u @ vt))[:, None]
            rotations = u @ vt
            errors = np.square(sample @ rotations - target).sum(axis=(1, 2))
            idx = int(np.argmin(errors))
            if errors[idx] < best - 1e-10:
                best = errors[idx]
                vectors = template @ rotations[idx]
                ids = selected[idx].tolist()
    sites: list[int | None] = [None] * n
    for i, atom in zip(ids, donors, strict=False):
        sites[i] = atom
    return _Layout(
        geometry=geometry,
        vectors=[tuple(v) for v in vectors.tolist()],
        occupied=sites,
        labels=[None] * n,
    )


def _groups(graph: sketch.Graph, layout: _Layout) -> list[Row]:
    """Recover whole ligands as covalent components after cutting only dative edges."""
    center = _center(graph)
    n = len(layout.vectors)
    ideal = np.array(_directions(layout.geometry))
    vectors = np.array(layout.vectors)
    occupied = layout.occupied
    donors = sorted(a for a in occupied if a is not None)
    if not (
        n == len(occupied) == len(layout.labels) == len(ideal)
        and donors == sorted(i for i, _ in graph.dative or [])
        and np.allclose(vectors @ vectors.T, ideal @ ideal.T, atol=1e-7, rtol=0)
        and np.linalg.det(ideal.T @ vectors) >= -1e-7
    ):
        raise ConfigError("Site assignments changed. Match the structure to its template again.")
    links: list[list[int]] = [[] for _ in graph.symbols]
    for i, j, _ in graph.bonds:
        links[i].append(j)
        links[j].append(i)
    seen = {center}
    groups: list[Row] = []
    for k, atom in enumerate(occupied):
        if atom is None or atom in seen:
            continue
        atoms = {atom}
        pending = [atom]
        while pending:
            for j in links[pending.pop()]:
                if j not in atoms:
                    atoms.add(j)
                    pending.append(j)
        seen.update(atoms)
        sites = [s for s, i in enumerate(occupied) if i in atoms]
        groups.append(
            {
                "name": layout.labels[k] or f"Ligand {len(groups) + 1}",
                "atoms": sorted(atoms),
                "sites": sites,
                "charge": sum((graph.charges or [0] * len(graph.symbols))[j] for j in atoms),
            }
        )
    if len(seen) != len(graph.symbols):
        raise ConfigError(
            "Remove unbound components and counterions before assigning the coordination sphere."
        )
    return groups


def _angle(a: Vec, b: Vec) -> float:
    """Angle of two unit vectors in degrees."""
    return math.degrees(
        math.acos(min(1.0, max(-1.0, sum(x * y for x, y in zip(a, b, strict=True)))))
    )


def _analysis(graph: sketch.Graph, layout: _Layout) -> Row:
    """Bind occupancy, formal charge and geometric deviations to the assembled coordinates."""
    center = _center(graph)
    groups = _groups(graph, layout)
    metal = graph.symbols[center]
    oxidation = (graph.charges or [0] * len(graph.symbols))[center]
    directions = {}
    contacts = []
    for i, atom in enumerate(layout.occupied):
        if atom is None:
            continue
        directions[i] = _unit(graph, center, atom)
        contacts.append(
            {
                "site": i,
                "donor": atom,
                "element": graph.symbols[atom],
                "distance": math.dist(graph.positions[center], graph.positions[atom]),
                "deviation": _angle(directions[i], layout.vectors[i]),
            }
        )
    angles: list[Row] = []
    for i, j in combinations(directions, 2):
        ideal = _angle(layout.vectors[i], layout.vectors[j])
        angles.append(
            {
                "sites": [i, j],
                "angle": _angle(directions[i], directions[j]),
                "ideal": ideal,
                "bite": any(i in g["sites"] and j in g["sites"] for g in groups),
            }
        )
    group = next(
        (
            i + 3
            for row in (
                "Sc Ti V Cr Mn Fe Co Ni Cu Zn",
                "Y Zr Nb Mo Tc Ru Rh Pd Ag Cd",
                "Lu Hf Ta W Re Os Ir Pt Au Hg",
            )
            for i, s in enumerate(row.split())
            if metal == s
        ),
        None,
    )
    d = group - oxidation if group is not None else None
    return {
        "center": center,
        "metal": metal,
        "oxidation": oxidation,
        "d_count": d if d is not None and 0 <= d <= 10 else None,
        "groups": groups,
        "contacts": contacts,
        "angles": angles,
        "angle_rms": math.sqrt(sum((a["angle"] - a["ideal"]) ** 2 for a in angles) / len(angles))
        if angles
        else None,
        "electrons": sum(atomic_numbers[s] for s in graph.symbols) - sum(graph.charges or []),
    }


def _attributes(graph: sketch.Graph) -> list[tuple[bool, int, int, int]]:
    """Read original atom semantics only after verifying signed hints in sketch.build."""
    warnings: list[str] = []
    mol = sketch.build(graph, warnings)
    original = [a.GetNumRadicalElectrons() for a in mol.GetAtoms()]
    if (
        warnings
        or not sketch.valid(mol, warnings)
        or any(a.GetTotalNumHs() for a in mol.GetAtoms())
    ):
        raise ConfigError("Use an intact, reviewed structure with all hydrogen positions supplied.")
    return [
        (
            a.GetNoImplicit(),
            a.GetNumExplicitHs(),
            original[a.GetIdx()] if sketch.is_metal(a.GetSymbol()) else a.GetNumRadicalElectrons(),
            a.GetAtomMapNum(),
        )
        for a in mol.GetAtoms()
    ]


def _detach(
    graph: sketch.Graph, layout: _Layout, site: int
) -> tuple[sketch.Graph, _Layout, list[int | None]]:
    """Remove a complete chelate and preserve all surviving atom indices via an explicit map."""
    group = next((g for g in _groups(graph, layout) if site in g["sites"]), None)
    if group is None:
        raise ConfigError("Select an occupied site to remove a ligand.")
    deleted = set(group["atoms"])
    keep = [i for i in range(len(graph.symbols)) if i not in deleted]
    ids = {old: new for new, old in enumerate(keep)}
    mapping = [ids.get(i) for i in range(len(graph.symbols))]
    attrs = _attributes(graph)
    product = sketch.Graph(
        symbols=[graph.symbols[i] for i in keep],
        positions=[graph.positions[i] for i in keep],
        charges=[graph.charges[i] if graph.charges else 0 for i in keep],
        isotopes=[graph.isotopes[i] if graph.isotopes else 0 for i in keep],
        bonds=[(ids[i], ids[j], k) for i, j, k in graph.bonds if i in ids],
        dative=[(ids[i], ids[j]) for i, j in graph.dative or [] if i in ids],
        multiplicity=graph.multiplicity,
    )
    result = layout.model_copy(
        update={
            "occupied": [ids.get(i) if i is not None else None for i in layout.occupied],
            "labels": [None if i in group["sites"] else s for i, s in enumerate(layout.labels)],
        }
    )
    return sketch.reseal(product, [attrs[i] for i in keep]), result, mapping


def _ligand(req: _Input) -> tuple[str, list[int], list[sketch.Graph]]:
    """Map each input to its own atom order before conformer generation."""
    if req.ligand == "sketch":
        if req.source is None:
            raise ConfigError("Choose a prepared ligand first.")
        ligands.validate_ligand(req.source, req.donors)
        return "From builder", req.donors, [req.source]
    if req.ligand == "custom":
        return "Custom ligand", req.donors, ligands.prepare("custom", req.smiles, req.donors)
    for item in ligands.library():
        if item["id"] == req.ligand:
            return item["name"], item["donors"], ligands.prepare(item["id"])
    raise ConfigError("Choose a ligand from the library.")


def _candidates(
    layout: _Layout,
    models: list[sketch.Graph],
    donors: list[int],
    selected: list[int],
    lengths: list[float],
) -> list[tuple[int, list[int]]]:
    """Shortlist full permutations by pair-distance strain before fitting rigid bodies."""
    n = len(donors)
    free = [i for i, a in enumerate(layout.occupied) if a is None]
    if len(free) < n:
        raise ConfigError(f"This ligand needs {n} sites. Only {len(free)} are open.")
    if len(selected) > n or not set(selected) <= set(free) or len(set(selected)) != len(selected):
        raise ConfigError("Pick distinct open sites in donor order.")
    remaining = [i for i in free if i not in selected]
    orders = np.array([selected + list(p) for p in permutations(remaining, n - len(selected))])
    sites = np.asarray(layout.vectors)[orders] * np.asarray(lengths)[None, :, None]
    i, j = np.triu_indices(n, k=1)
    spans = np.linalg.norm(sites[:, i] - sites[:, j], axis=-1)
    ranked = []
    for k, g in enumerate(models):
        xyz = np.asarray(g.positions)[donors]
        penalties = np.sum((spans - np.linalg.norm(xyz[i] - xyz[j], axis=1)) ** 2, axis=1)
        # Give each conformer a chance, even when many faces are equivalent.
        for m in np.argsort(penalties.round(8), kind="stable")[: max(12, 96 // len(models))]:
            ranked.append((float(penalties[m]), k, orders[m].tolist()))
    return [(k, order) for _, k, order in sorted(ranked)[:96]]


def _rank(
    req: _Input,
    graph: sketch.Graph,
    layout: _Layout,
    models: list[sketch.Graph],
    donors: list[int],
    lengths: list[float],
) -> tuple[int, Row]:
    """Sample poses and expose alternatives without confusing a fit with a force-field energy."""
    center = _center(graph)
    attempts = []
    for k, order in _candidates(layout, models, donors, req.selected, lengths):
        try:
            fit = fit_ligand(
                graph, center, models[k], donors, [layout.vectors[i] for i in order], lengths
            )
        except ConfigError:
            continue
        attempts.append({**fit, "conformer": k, "sites": order})
    if not attempts:
        raise ConfigError("No rigid alignment is defined for these donors and sites.")
    attempts.sort(key=lambda r: (r["clashes"], round(r["score"], 7)))
    # Show alternatives with different site assignments ahead of conformer variants.
    picks: list[Row] = []
    seen: set[tuple[int, ...]] = set()
    others: list[Row] = []
    for item in attempts:
        key = tuple(item["sites"])
        (others if key in seen else picks).append(item)
        seen.add(key)
    choices = (picks + others)[:6]
    if req.rank >= len(choices):
        raise ConfigError("Select a placement from this preview.")
    best = choices[req.rank]
    model = int(best["conformer"])
    if req.roll:
        rotated = fit_ligand(
            graph,
            center,
            models[model],
            donors,
            [layout.vectors[i] for i in best["sites"]],
            lengths,
            roll=req.roll,
        )
        best = {**best, **rotated}
        choices[req.rank] = best
        choices[req.rank] = best
    choices_info = [
        {key: r[key] for key in ("sites", "clashes", "rmsd", "conformer")} for r in choices
    ]
    return model, {**best, "choices": choices_info, "fits": len(attempts), "rank": req.rank}


def _place(graph: sketch.Graph, layout: _Layout, req: _Input) -> tuple[sketch.Graph, _Layout, Row]:
    """Add a rigid ligand and directed donor edges. Never distort the existing complex."""
    center = _center(graph)
    name, donors, models = _ligand(req)
    count = len(graph.symbols)
    if count + len(models[0].symbols) > 256:
        raise ConfigError("The complete assembly must fit within 256 atoms including hydrogens.")
    if req.lengths and len(req.lengths) not in (1, len(donors)):
        raise ConfigError("Enter one distance, or one distance for every donor.")
    metal_r = float(covalent_radii[atomic_numbers[graph.symbols[center]]])
    lengths = req.lengths or [
        round(metal_r + float(covalent_radii[atomic_numbers[models[0].symbols[i]]]), 3)
        for i in donors
    ]
    if len(lengths) == 1:
        lengths = lengths * len(donors)
    model, fit = _rank(req, graph, layout, models, donors, lengths)
    ligand = models[model]
    appended = list(range(count, count + len(ligand.symbols)))
    attrs = _attributes(graph) + _attributes(ligand)
    product = sketch.Graph(
        symbols=graph.symbols + ligand.symbols,
        positions=graph.positions + [tuple(p) for p in fit.pop("positions")],
        charges=(graph.charges or [0] * count) + (ligand.charges or [0] * len(appended)),
        isotopes=(graph.isotopes or [0] * count) + (ligand.isotopes or [0] * len(appended)),
        bonds=graph.bonds + [(count + a, count + b, k) for a, b, k in ligand.bonds],
        dative=(graph.dative or []) + [(count + i, center) for i in donors],
        multiplicity=graph.multiplicity,
    )
    labels = layout.labels.copy()
    occupied = layout.occupied.copy()
    for atom, site in zip(donors, fit["sites"], strict=True):
        occupied[site] = count + atom
        labels[site] = name
    update = layout.model_copy(update={"labels": labels, "occupied": occupied})
    return (
        sketch.reseal(product, attrs),
        update,
        {**fit, "targets": lengths, "name": name, "added": appended},
    )


def _check_fit(fit: Row) -> list[str]:
    """Flag potential conflicts and misleading placements for deliberate inspection."""
    warnings = []
    if fit["clashes"]:
        warnings.append(
            f"{fit['clashes']} short contacts with the scaffold. Try another site or orientation."
        )
    if (
        fit["rmsd"] > 0.4
        or max(fit["angles"]) > 22
        or any(abs(r - s) > 0.25 for r, s in zip(fit["distances"], fit["targets"], strict=True))
    ):
        warnings.append(
            "Donor geometry strains this template. Inspect the actual distances and bite angles."
        )
    if any(v is not None and v > 75 for v in fit["direction_errors"]):
        warnings.append("Check donor orientation. A substituent may face the metal.")
    return warnings


def _approval(approval: str, layout: _Layout) -> str:
    """Bind atom identity, coordinates and the exact site table to the same review."""
    data = layout.model_dump()
    data["vectors"] = [[x or 0.0 for x in v] for v in layout.vectors]
    return sketch.sign("coordination-v1", [approval, data]) if approval else ""


def _preview(req: _Input) -> Row:
    """Produce a reversible candidate plus a view-independent metal analysis."""
    notes: list[str] = []
    fit = None
    mapping: list[int | None] | None = None
    if req.action == "center":
        graph, layout = _single(req.metal, req.oxidation, req.geometry, req.multiplicity)
    elif req.action == "example":
        if req.example not in _EXAMPLES:
            raise ConfigError("Choose a listed starter.")
        _, metal, charge, geometry, steps = _EXAMPLES[req.example]
        graph, layout = _single(metal, charge, geometry, None)
        for name, sites in steps:
            graph, layout, trial = _place(
                graph, layout, _Input(action="place", ligand=name, selected=list(sites))
            )
            notes.extend(_check_fit(trial))
    else:
        if req.graph is None:
            raise ConfigError("Start with a metal centre or a reviewed complex.")
        graph = req.graph
        center = _center(graph)
        matched = _adopt(graph, req.geometry) if req.action == "adopt" else req.layout
        if matched is None:
            raise ConfigError("Match the current structure to a template first.")
        layout = matched
        _groups(graph, layout)
        mapping = list(range(len(graph.symbols)))
        if req.action == "state":
            charges = (graph.charges or [0] * len(graph.symbols)).copy()
            charges[center] = req.oxidation
            graph = sketch.reseal(
                graph.model_copy(update={"charges": charges, "multiplicity": req.multiplicity}),
                _attributes(graph),
            )
        if req.action == "remove" or (req.action == "place" and req.remove_site is not None):
            if req.remove_site is None:
                raise ConfigError("Specify a ligand to remove.")
            graph, layout, mapping = _detach(graph, layout, req.remove_site)
        if req.action == "place":
            graph, layout, fit = _place(graph, layout, req)
            notes.extend(_check_fit(fit))
    analysis = _analysis(graph, layout)
    if any(r["deviation"] > 30 for r in analysis["contacts"]):
        notes.append("A donor is over 30° from its ideal site. Check the template assignment.")
    report = sketch.report(graph, [])
    if report["implicit_h"]:
        raise ConfigError("Supply all hydrogen positions before using Catalyst.")
    return {
        **report,
        "coordination_approval": _approval(report["approval"], layout),
        "layout": layout.model_dump(),
        "analysis": analysis,
        "fit": fit,
        "mapping": mapping,
        "cautions": list(dict.fromkeys(notes)),
    }


def _save(req: _Save) -> Row:
    """Export measured, one-based coordination tables from the same graph as the sketch."""
    report = sketch.report(req.graph, [])
    if not req.confirm or not hmac.compare_digest(
        _approval(report["approval"], req.layout), req.approval
    ):
        raise ConfigError("Inspect and confirm the current complex before saving.")
    data = _analysis(req.graph, req.layout)
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["site", "donor", "element", "distance_angstrom", "site_deviation_deg"])
    for c in data["contacts"]:
        writer.writerow(
            [c["site"] + 1, c["donor"] + 1, c["element"], c["distance"], c["deviation"]]
        )
    buf2 = io.StringIO(newline="")
    angles = csv.writer(buf2)
    angles.writerow(["site1", "site2", "angle_deg", "ideal_deg", "same_ligand"])
    for a in data["angles"]:
        i, j = a["sites"]
        angles.writerow([i + 1, j + 1, a["angle"], a["ideal"], a["bite"]])
    return visuals.save_capture(
        req.folder,
        "coordination",
        {
            "version": "chemrefine.coordination/1",
            "graph": req.graph.model_dump(exclude={"hints"}),
            "layout": req.layout.model_dump(),
            "analysis": data,
            "index_base": 0,
            "charge": report["charge"],
        },
        {"csv": buf.getvalue().encode(), "angles.csv": buf2.getvalue().encode()},
    )


@routes.post("/library")
@routes.post("/donors")
@routes.post("/preview")
@routes.post("/export")
def catalyst() -> Row:
    """Local desktop only. Preview never places a job, changes the editor or writes a file."""
    from rdkit import rdBase

    body = visuals.desktop_body(512 * 1024)
    try:
        with _LOCK, rdBase.BlockLogs():
            if request.path.endswith("/library"):
                if body:
                    raise ConfigError("Open the catalyst library without parameters.")
                return {
                    "geometries": GEOMETRIES,
                    "metals": _METALS,
                    "ligands": ligands.library(),
                    "examples": [
                        {"id": k, "name": v[0], "geometry": v[3]} for k, v in _EXAMPLES.items()
                    ],
                }
            if request.path.endswith("/donors"):
                if set(body) != {"smiles"} or not isinstance(body["smiles"], str):
                    raise ConfigError("Enter one ligand SMILES.")
                return {"atoms": ligands.donor_choices(body["smiles"])}
            if request.path.endswith("/export"):
                return _save(_Save.model_validate_json(canonical(body)))
            return _preview(_Input.model_validate_json(canonical(body)))
    except (ValueError, TypeError, RuntimeError, IndexError, OverflowError, np.linalg.LinAlgError):
        raise ConfigError(
            "Review the coordination template, donor indices and molecular geometry."
        ) from None
