"""Catalyst assemblies, atom tracking and coordination measurements."""

from __future__ import annotations

import csv
import hmac
import io
import math
import threading
from itertools import permutations
from typing import Annotated, Any, Literal

import numpy as np
from ase.data import atomic_numbers, chemical_symbols, covalent_radii
from flask import Blueprint, request
from pydantic import Field

from chemrefine import remote_wire as wire
from chemrefine.catalog_models import canonical
from chemrefine.errors import ConfigError
from chemrefine.gui import bridging, hapticity, ligands, sketch, visuals
from chemrefine.gui import cluster_ligands as cluster
from chemrefine.gui import coordination as co
from chemrefine.gui.coordination import Layout as _Layout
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


class _Input(wire.Record):
    """Bounded, explicit desktop construction or measurement, never a calculation."""

    action: Literal[
        "center",
        "example",
        "adopt",
        "state",
        "place",
        "remove",
        "inspect",
        "restore",
        "focus",
        "add-metal",
        "delete-metal",
        "cap-face",
        "metal-link",
        "position",
        "reframe",
        "bridge",
        "pi",
    ]
    target: Site | None = None
    partners: list[Site] = Field(default_factory=list, max_length=2)
    sites: list[Site | None] = Field(default_factory=list, max_length=3)
    geometries: list[Name] = Field(default_factory=list, max_length=8)
    offset: tuple[float, float, float] = (3.3, 0.0, 0.0)
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    order: int = Field(default=0, ge=0, le=3)
    height: float | None = Field(default=None, ge=1, le=4, allow_inf_nan=False)
    slip: float = Field(default=0.0, ge=0, le=1.5, allow_inf_nan=False)
    tilt: float = Field(default=0.0, ge=-45, le=45, allow_inf_nan=False)
    flip: bool = False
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
    donors: list[Atom] = Field(default_factory=list, max_length=8)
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


def _single(
    symbol: str, charge: int, geometry: str, multiplicity: int | None
) -> tuple[sketch.Graph, _Layout]:
    """Place a metal ion at the origin with no implicit hydrogens."""
    if symbol not in _METALS:
        raise ConfigError("Choose a supported transition metal.")
    vectors = co.directions(geometry)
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


def _detach(
    graph: sketch.Graph, layout: _Layout, site: int
) -> tuple[sketch.Graph, _Layout, list[int | None]]:
    """Releasing a bridge frees all of its occupied sites, on every metal."""
    groups = co.analysis(graph, layout)["groups"]
    group = next((g for g in groups if site in g["sites"]), None)
    if group is None:
        raise ConfigError("Select an occupied site to remove a ligand.")
    return co.drop(graph, layout, set(group["atoms"]))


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
    center = co.metals(graph)[layout.focus]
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
    choices_info = [
        {key: r[key] for key in ("sites", "clashes", "rmsd", "conformer")} for r in choices
    ]
    return model, {**best, "choices": choices_info, "fits": len(attempts), "rank": req.rank}


def _place(graph: sketch.Graph, layout: _Layout, req: _Input) -> tuple[sketch.Graph, _Layout, Row]:
    """Add a rigid ligand and directed donor edges. Never distort the existing complex."""
    center = co.metals(graph)[layout.focus]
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
    links = [
        (layout.focus, site, [donor]) for donor, site in zip(donors, fit["sites"], strict=True)
    ]
    product, update = co.append_ligand(graph, layout, ligand, fit.pop("positions"), name, links)
    return product, update, {**fit, "targets": lengths, "name": name, "added": appended}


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
    for frame in [data, *data["peers"]]:
        frame["vectors"] = [[x or 0.0 for x in v] for v in frame["vectors"]]
    return sketch.sign("coordination-v1", [approval, data]) if approval else ""


_CLUSTERS = {
    "ferrocene": ("Ferrocene", "Fe", 2, "linear"),
    "bisbenzene": ("Bis(benzene)chromium", "Cr", 0, "linear"),
    "zeise": ("[PtCl₃(η²-C₂H₄)]⁻", "Pt", 2, "square-planar"),
    "arene-dimer": ("Ru₂(μ-Cl)₂Cl₂(η⁶-C₆H₆)₂", "Ru", 2, "piano-stool"),
    "pd-dimer": ("[Pd₂(μ-Cl)₂Cl₄]²⁻", "Pd", 2, "square-planar"),
    "cu-dimer": ("[Cu₂(μ-Cl)₂Cl₄]²⁻", "Cu", 2, "square-planar"),
    "paddlewheel": ("Cu₂(μ-OAc)₄", "Cu", 2, "square-pyramidal"),
    "oxo-core": ("Fe₃(μ₃-O) core · incomplete", "Fe", 3, "octahedral"),
}


def _starter(key: str, notes: list[str]) -> tuple[sketch.Graph, _Layout]:
    """Construct examples through the same fitters used for manual assembly."""
    _, symbol, charge, geometry = _CLUSTERS[key]
    graph, layout = _single(symbol, charge, geometry, None)

    def cap(code: str, slot: int) -> None:
        nonlocal graph, layout
        graph, layout, trial = cluster.face(graph, layout, code, slot)
        notes.extend(trial["cautions"])

    def cross(code: str, sites: list[int], length: float) -> None:
        nonlocal graph, layout
        graph, layout, trial = cluster.bridge(
            graph, layout, code, list(range(1, len(sites))), list(sites), [length]
        )
        notes.extend(trial["cautions"])

    def chloride(slot: int) -> None:
        nonlocal graph, layout
        graph, layout, trial = _place(
            graph, layout, _Input(action="place", ligand="chloride", selected=[slot])
        )
        notes.extend(_check_fit(trial))

    if key in ("ferrocene", "bisbenzene"):
        for i in [0, 1]:
            cap("cp" if key == "ferrocene" else "benzene", i)
    elif key == "zeise":
        cap("ethene", 0)
        for slot in [1, 2, 3]:
            chloride(slot)
    elif key == "paddlewheel":
        graph, layout, _ = cluster.add_metal(
            graph, layout, symbol, charge, geometry, (0.0, 0.0, -2.64), (180.0, 0.0, 0.0), 0
        )
        layout = co.active(layout.ordered(), 0)
        for i in range(4):
            cross("acetate", [i, (-i) % 4], 1.96)
    elif key == "oxo-core":
        span = 3.14
        elevation = math.degrees(math.acos(span / math.sqrt(3) / 1.90))
        layout = co.active([cluster.frame(geometry, (0.0, -elevation, 30.0))], 0)
        for xyz, az in [
            ((span, 0.0, 0.0), 150.0),
            ((span / 2, span * math.sqrt(3) / 2, 0.0), 270.0),
        ]:
            graph, layout, _ = cluster.add_metal(
                graph, layout, symbol, charge, geometry, xyz, (0.0, -elevation, az), 0
            )
            layout = co.active(layout.ordered(), 0)
        cross("oxide", [0, 0, 0], 1.90)
    else:
        ru = key == "arene-dimer"
        r = 2.40 if ru else 2.35
        graph, layout, _ = cluster.add_metal(
            graph,
            layout,
            symbol,
            charge,
            geometry,
            (r * math.sqrt(2), 0.0, 0.0),
            (0.0, 0.0, 45.0),
            0,
        )
        if ru:
            # Two orthogonal legs point inwards. The third points up and the
            # arene cap lies opposite the sum of the three leg directions.
            a = 1 / math.sqrt(2)
            frames = [
                co.vacant(
                    geometry,
                    [
                        (s * a, s * a, 0.0),
                        (s * a, -s * a, 0.0),
                        (0.0, 0.0, 1.0),
                        (-2 * s / math.sqrt(6), 0.0, -1 / math.sqrt(3)),
                    ],
                )
                for s in (1.0, -1.0)
            ]
        else:
            frames = [cluster.frame(geometry, (0.0, 0.0, 45.0)) for _ in range(2)]
        layout = co.active(frames, 0)
        cross("chloride", [0, 1], r)
        cross("chloride", [1, 0] if ru else [3, 2], r)
        for i in (0, 1):
            layout = co.active(layout.ordered(), i)
            if ru:
                cap("benzene", 3)
                chloride(2)
            else:
                for slot in (1, 2) if not i else (0, 3):
                    chloride(slot)
    return graph, co.active(layout.ordered(), 0)


def _preview(req: _Input) -> Row:
    """Build a reversible preview, validating every frame before changing any one of them."""
    notes: list[str] = []
    fit = None
    mapping: list[int | None] | None = None
    if req.action == "center":
        graph, layout = _single(req.metal, req.oxidation, req.geometry, req.multiplicity)
    elif req.action == "example":
        if req.example in _CLUSTERS:
            graph, layout = _starter(req.example, notes)
        elif req.example in _EXAMPLES:
            _, metal, charge, geometry, steps = _EXAMPLES[req.example]
            graph, layout = _single(metal, charge, geometry, None)
            for name, assigned in steps:
                graph, layout, trial = _place(
                    graph, layout, _Input(action="place", ligand=name, selected=list(assigned))
                )
                notes.extend(_check_fit(trial))
        else:
            raise ConfigError("Choose a listed starter.")
    else:
        if req.graph is None:
            raise ConfigError("Start with a reviewed metal complex.")
        graph = req.graph
        centers = co.metals(graph)
        if req.action == "restore":
            layout = co.restore(graph, req.geometries)
        elif req.action == "adopt" and len(centers) == 1:
            layout = co.restore(graph, [req.geometry])
        elif req.layout is not None:
            layout = req.layout
        else:
            raise ConfigError("Match each metal to its site template first.")
        previous = co.analysis(graph, layout)
        center = centers[layout.focus]
        mapping = list(range(len(graph.symbols)))
        if req.action == "state":
            charges = (graph.charges or [0] * len(graph.symbols)).copy()
            charges[center] = req.oxidation
            graph = sketch.reseal(
                graph.model_copy(update={"charges": charges, "multiplicity": req.multiplicity}),
                co.attributes(graph),
            )
        if req.action == "focus":
            if req.target is None:
                raise ConfigError("Select the active center.")
            layout = co.active(layout.ordered(), req.target)
        if req.action == "reframe":
            frames = layout.ordered()
            if previous["contacts"]:
                if any(req.rotation):
                    raise ConfigError("A populated template follows its measured directions.")
                names = dict(zip(layout.occupied, layout.labels, strict=True))
                matched_frame = co.adopt(graph, center, req.geometry)
                frames[layout.focus] = matched_frame.model_copy(
                    update={"labels": [names.get(i) for i in matched_frame.occupied]}
                )
            else:
                frames[layout.focus] = cluster.frame(req.geometry, req.rotation)
            layout = co.active(frames, layout.focus)
        if req.action == "add-metal":
            graph, layout, info = cluster.add_metal(
                graph,
                layout,
                req.metal,
                req.oxidation,
                req.geometry,
                req.offset,
                req.rotation,
                req.order,
            )
            notes.extend(info)
        if req.action == "metal-link":
            graph = cluster.link(graph, layout, req.target, req.order)
        if req.action == "position":
            graph, caution = cluster.position(graph, layout, req.target, req.offset, previous)
            notes.extend(caution)
        if req.action == "cap-face":
            graph, layout, info = cluster.cap_face(
                graph,
                layout,
                req.selected,
                req.metal,
                req.oxidation,
                req.geometry,
                req.height or 1.7,
                req.roll,
            )
            notes.extend(info)
        if req.action == "delete-metal":
            if len(centers) == 1 or previous["contacts"]:
                raise ConfigError("Remove all attached ligands first and keep at least one center.")
            graph, layout, mapping = co.drop(graph, layout, {center})
        if req.action == "remove" or (
            req.action in ("place", "bridge", "pi") and req.remove_site is not None
        ):
            if req.remove_site is None:
                raise ConfigError("Specify a ligand to remove.")
            graph, layout, mapping = _detach(graph, layout, req.remove_site)
        if req.action == "place":
            graph, layout, fit = _place(graph, layout, req)
            notes.extend(_check_fit(fit))
        if req.action == "bridge":
            graph, layout, fit = cluster.bridge(
                graph,
                layout,
                req.ligand,
                req.partners,
                req.sites,
                req.lengths,
                source=req.source,
                donors=req.donors,
                rank=req.rank,
                roll=req.roll,
            )
            notes.extend(fit["cautions"])
        if req.action == "pi":
            if len(req.sites) > 1:
                raise ConfigError("A π face uses one centroid site.")
            graph, layout, fit = cluster.face(
                graph,
                layout,
                req.ligand,
                req.sites[0] if req.sites else None,
                source=req.source,
                atoms=req.donors,
                height=req.height,
                slip=req.slip,
                tilt=req.tilt,
                flip=req.flip,
                rank=req.rank,
                roll=req.roll,
            )
            notes.extend(fit["cautions"])
    analysis = co.analysis(graph, layout)
    if any(r["deviation"] > 30 for m in analysis["centers"] for r in m["contacts"]):
        notes.append("A contact is over 30° from its ideal site. Check the template assignment.")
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


def reinspect(graph: sketch.Graph, layout: _Layout) -> Row:
    """Recompute all measurements and export approvals after an electronic relaxation."""
    return _preview(_Input(action="inspect", graph=graph, layout=layout))


def _cluster_tables(data: Row) -> dict[str, bytes]:
    """Report every metal with one-based atom and site numbers; never export temporary markers."""
    output = {}
    contacts = io.StringIO(newline="")
    angles = io.StringIO(newline="")
    pairs = io.StringIO(newline="")
    links = io.StringIO(newline="")
    cw, aw, pw, lw = map(csv.writer, [contacts, angles, pairs, links])
    cw.writerow(
        [
            "metal",
            "site",
            "kind",
            "atoms",
            "distance_A",
            "site_deviation_deg",
            "height_A",
            "slip_A",
            "tilt_deg",
            "planarity_A",
            "atom_distances_A",
        ]
    )
    aw.writerow(["metal", "site1", "site2", "angle_deg", "ideal_deg", "same_ligand"])
    pw.writerow(["metal1", "metal2", "distance_A", "declared_order"])
    lw.writerow(
        ["component", "charge", "mu", "metals", "sites", "donor_sets", "metal_donor_metal_deg"]
    )

    def ids(values: list[int]) -> str:
        """Use one-based display labels, never signed numbers or user-provided headings."""
        return " ".join(str(v + 1) for v in values)

    for m in data["centers"]:
        for c in m["contacts"]:
            f = c.get("face", {})
            cw.writerow(
                [
                    m["center"] + 1,
                    c["site"] + 1,
                    c["kind"],
                    ids(c["atoms"]),
                    c["distance"],
                    c["deviation"],
                    f.get("height"),
                    f.get("slippage"),
                    f.get("tilt"),
                    f.get("planarity"),
                    " ".join(str(v) for v in f.get("distances", [])),
                ]
            )
        for a in m["angles"]:
            i, j = a["sites"]
            aw.writerow([m["center"] + 1, i + 1, j + 1, a["angle"], a["ideal"], a["bite"]])
    for pair in data["pairs"]:
        i, j = pair["metals"]
        pw.writerow([i + 1, j + 1, pair["distance"], pair["order"]])
    for k, b in enumerate(data["bridges"], 1):
        points = b["bindings"]
        lw.writerow(
            [
                k,
                b["charge"],
                len(b["nuclei"]),
                ids([p["center"] for p in points]),
                ids([p["site"] for p in points]),
                " / ".join(ids(p["atoms"]) for p in points),
                " ".join(str(a["angle"]) for a in b["angles"]),
            ]
        )
    for filename, stream in (
        ("csv", contacts),
        ("angles.csv", angles),
        ("metals.csv", pairs),
        ("bridges.csv", links),
    ):
        output[filename] = stream.getvalue().encode()
    return output


def _save(req: _Save) -> Row:
    """Export measured, one-based coordination tables from the same graph as the sketch."""
    report = sketch.report(req.graph, [])
    if not req.confirm or not hmac.compare_digest(
        _approval(report["approval"], req.layout), req.approval
    ):
        raise ConfigError("Inspect and confirm the current complex before saving.")
    data = co.analysis(req.graph, req.layout)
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
    extended = bool(data["pairs"] or req.graph.haptic)
    return visuals.save_capture(
        req.folder,
        "coordination",
        {
            "version": "chemrefine.coordination/2" if extended else "chemrefine.coordination/1",
            "graph": req.graph.model_dump(exclude={"hints"}),
            "layout": req.layout.model_dump(),
            "analysis": data,
            "index_base": 0,
            "charge": report["charge"],
        },
        _cluster_tables(data)
        if extended
        else {"csv": buf.getvalue().encode(), "angles.csv": buf2.getvalue().encode()},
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
                    "bridges": bridging.library(),
                    "faces": hapticity.library(),
                    "clusters": [
                        {"id": k, "name": v[0], "geometry": v[3]} for k, v in _CLUSTERS.items()
                    ],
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
