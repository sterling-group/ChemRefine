"""Cluster frames, inter-center ligands, and centroid-bound π faces."""

from __future__ import annotations

import math
from itertools import combinations, product
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from chemrefine.errors import ConfigError
from chemrefine.gui import bridging, hapticity, sketch
from chemrefine.gui import coordination as co

Row = dict[str, Any]


def frame(geometry: str, rotation: co.Vec) -> co.Sphere:
    """Rotate a new template about fixed Cartesian X, Y, then Z axes."""
    if any(not -360 <= a <= 360 for a in rotation):
        raise ConfigError("Use finite template angles between -360° and 360°.")
    rays = Rotation.from_euler("xyz", rotation, degrees=True).apply(co.directions(geometry))
    return co.vacant(geometry, [tuple(row) for row in rays.tolist()])


def link(graph: sketch.Graph, layout: co.Layout, target: int | None, order: int) -> sketch.Graph:
    """Declare a separate metal-metal edge without inferring it from proximity."""
    ids = co.metals(graph)
    if target is None or target == layout.focus or not 0 <= target < len(ids):
        raise ConfigError("Select two different metals to edit their bond.")
    i, j = ids[layout.focus], ids[target]
    edges = [b for b in graph.bonds if set(b[:2]) != {i, j}]
    if order:
        edges.append((i, j, float(order)))
    return sketch.reseal(graph.model_copy(update={"bonds": edges}), co.attributes(graph))


def add_metal(
    graph: sketch.Graph,
    layout: co.Layout,
    metal: str,
    oxidation: int,
    geometry: str,
    offset: co.Vec,
    rotation: co.Vec,
    order: int,
) -> tuple[sketch.Graph, co.Layout, list[str]]:
    """Add a center in the selected center's Cartesian frame without moving the host."""
    ids = co.metals(graph)
    n = len(graph.symbols)
    if len(ids) >= 8 or n >= 256 or not sketch.is_metal(metal):
        raise ConfigError(
            "Select a transition metal. The builder accepts up to eight metals and 256 atoms."
        )
    if not 1 <= math.hypot(*offset) <= 40:
        raise ConfigError("Use a displacement of 1-40 Å relative to the selected metal.")
    xyz = np.add(graph.positions[ids[layout.focus]], offset)
    gaps = np.linalg.norm(np.asarray(graph.positions) - xyz, axis=1)
    if min(gaps[ids]) < 1 or min(gaps) < 0.32:
        raise ConfigError("New center overlaps a metal or ligand. Change its displacement.")
    notes = []
    if min(gaps) < 1.65:
        notes.append("A short contact is present. Review the new center before accepting.")
    added = sketch.Graph(
        symbols=[*graph.symbols, metal],
        positions=[*graph.positions, tuple(xyz.tolist())],
        charges=(graph.charges or [0] * n) + [oxidation],
        isotopes=(graph.isotopes or [0] * n) + [0],
        bonds=graph.bonds,
        dative=graph.dative,
        haptic=graph.haptic,
    )
    added = sketch.reseal(added, [*co.attributes(graph), (True, 0, 0, 0)])
    frames = [*layout.ordered(), frame(geometry, rotation)]
    if order:
        added = link(added, co.active(frames, layout.focus), len(ids), order)
    return added, co.active(frames, len(ids)), notes


def _slots(frame: co.Sphere, selected: int | None) -> list[int]:
    """Resolve an explicit site or all available ones on a single center."""
    available = [i for i, x in enumerate(frame.occupied) if x is None]
    if not available or (selected is not None and selected not in available):
        raise ConfigError("Choose an open site at each participating center.")
    return [selected] if selected is not None else available


def _preset(rows: list[Row], code: str | None) -> Row:
    """Use a fixed library code, never a file path."""
    for row in rows:
        if row["id"] == code:
            return row
    raise ConfigError("Select a library group or a prepared ligand.")


def _pick(poses: list[Row], rank: int) -> Row:
    """Give the user distinct, sterically ranked alternatives for comparison."""
    if not poses:
        raise ConfigError(
            "No placement satisfies these constraints. Check the separation, sites and ligand span."
        )
    poses.sort(key=lambda p: (p["clashes"], round(p["score"], 7)))
    if rank >= min(6, len(poses)):
        raise ConfigError("Choose a candidate from this preview.")
    return {
        **poses[rank],
        "fits": len(poses),
        "rank": rank,
        "choices": [{k: p[k] for k in ("sites", "clashes", "score")} for p in poses[:6]],
    }


def bridge(
    graph: sketch.Graph,
    layout: co.Layout,
    code: str | None,
    partners: list[int],
    sites: list[int | None],
    lengths: list[float],
    *,
    source: sketch.Graph | None = None,
    donors: list[int] | None = None,
    rank: int = 0,
    roll: float = 0,
) -> tuple[sketch.Graph, co.Layout, Row]:
    """Search across metal-specific site choices, fitting one shared molecule."""
    nuclei = [layout.focus, *partners]
    ids = co.metals(graph)
    n = len(nuclei)
    if n not in (2, 3) or len(set(nuclei)) != n or not all(0 <= k < len(ids) for k in nuclei):
        raise ConfigError("Choose two or three distinct metal centers for a bridge.")
    if sites and len(sites) != n:
        raise ConfigError("Choose a site or Auto for each metal.")
    if code == "sketch" and source is not None and donors:
        if len(donors) not in (1, n):
            raise ConfigError("Choose one shared donor or one per participating metal.")
        ligand = source
        name = "Custom bridge"
        requested = lengths or [2.1]
    else:
        row = _preset(bridging.library(), code)
        ligand = bridging.prepare(row["id"])
        name = row["name"]
        donors = row["donors"]
        requested = lengths or row["lengths"][:1]
    if len(set(donors)) == 1:
        donors = donors[:1] * n
    if (
        len(donors) != n
        or len(set(donors)) not in (1, n)
        or not all(0 <= i < len(ligand.symbols) for i in donors)
    ):
        raise ConfigError("Pick one shared donor or one distinct atom per metal in binding order.")
    if len(requested) == 1:
        requested = requested * n
    if len(requested) != n:
        raise ConfigError("Specify one length or a length per metal.")
    frames = layout.ordered()
    centers = [ids[i] for i in nuclei]
    slots = [_slots(frames[k], s) for k, s in zip(nuclei, sites or [None] * n, strict=True)]
    # Pre-screen site combinations by mismatch to the rigid donor chord lengths.
    pairs = list(combinations(range(n), 2))
    expected = [
        math.dist(ligand.positions[donors[i]], ligand.positions[donors[j]]) for i, j in pairs
    ]
    candidates = []
    for order in product(*slots):
        vectors = [frames[k].vectors[s] for k, s in zip(nuclei, order, strict=True)]
        targets = (
            np.asarray(graph.positions)[centers] + np.array(vectors) * np.array(requested)[:, None]
        )
        cost = sum(
            (math.dist(targets[i], targets[j]) - span) ** 2
            for (i, j), span in zip(pairs, expected, strict=True)
        )
        candidates.append((round(cost, 8), order, vectors))
    poses = []
    for _, order, vectors in sorted(candidates)[:24]:
        try:
            p = bridging.fit_bridge(graph, centers, ligand, donors, vectors, requested, roll)
        except ConfigError:
            continue
        poses.append({**p, "sites": list(order)})
    fit = _pick(poses, rank)
    bindings = [(k, s, [i]) for k, s, i in zip(nuclei, fit["sites"], donors, strict=True)]
    new, result = co.append_ligand(graph, layout, ligand, fit.pop("positions"), name, bindings)
    return (
        new,
        result,
        {
            **fit,
            "kind": "bridge",
            "name": name,
            "nuclei": nuclei,
            "targets": requested,
            "donors": [len(graph.symbols) + i for i in donors],
        },
    )


def face(
    graph: sketch.Graph,
    layout: co.Layout,
    code: str | None,
    site: int | None,
    *,
    source: sketch.Graph | None = None,
    atoms: list[int] | None = None,
    height: float | None = None,
    slip: float = 0,
    tilt: float = 0,
    flip: bool = False,
    rank: int = 0,
    roll: float = 0,
) -> tuple[sketch.Graph, co.Layout, Row]:
    """Seat one π face on one site. Only physical atoms are added to the host."""
    if code == "sketch" and source is not None and atoms:
        ligand = source
        name = "Custom π ligand"
        height = height or 1.7
    else:
        spec = _preset(hapticity.library(), code)
        ligand = hapticity.prepare(spec["id"])
        atoms = spec["atoms"]
        name = spec["name"]
        height = height or spec["height"]
    hapticity.validate_ligand(ligand, atoms)
    center = co.metals(graph)[layout.focus]
    poses = []
    for s in _slots(layout, site):
        p = hapticity.place(
            graph,
            center,
            ligand,
            atoms,
            layout.vectors[s],
            height,
            roll,
            flip,
            slip=slip,
            tilt=tilt,
        )
        poses.append({**p, "sites": [s]})
    fit = _pick(poses, rank)
    new, result = co.append_ligand(
        graph, layout, ligand, fit.pop("positions"), name, [(layout.focus, fit["sites"][0], atoms)]
    )
    notes = []
    if fit["clashes"]:
        notes.append(f"{fit['clashes']} close contacts. Check the face, height and twist.")
    if fit["planarity"] > 0.15:
        notes.append("Inspect the nonplanar face and individual metal distances.")
    if min(fit["distances"]) < 1.2 or fit["height"] < 0.6:
        notes.append(
            "An unusually short metal-to-face contact needs review. Check height and slip."
        )
    return (
        new,
        result,
        {
            **fit,
            "kind": "pi",
            "name": name,
            "nuclei": [layout.focus],
            "cautions": notes,
            "atoms": [len(graph.symbols) + i for i in atoms],
        },
    )


def position(
    graph: sketch.Graph, layout: co.Layout, target: int | None, offset: co.Vec, prior: Row
) -> tuple[sketch.Graph, list[str]]:
    """Translate a partner and its terminal ligands rigidly about the active reference."""
    ids = co.metals(graph)
    if (
        target is None
        or not 0 <= target < len(ids)
        or target == layout.focus
        or not 1 <= math.hypot(*offset) <= 40
    ):
        raise ConfigError("Choose a different metal and a displacement of 1-40 Å.")
    if any(target in g["nuclei"] for g in prior["bridges"]):
        raise ConfigError("Detach the partner's bridges before moving its coordination sphere.")
    moving = {ids[target]}
    for group in prior["centers"][target]["groups"]:
        moving.update(group["atoms"])
    xyz = np.asarray(graph.positions)
    delta = xyz[ids[layout.focus]] + np.array(offset) - xyz[ids[target]]
    xyz[list(moving)] += delta
    if np.max(abs(xyz)) > 1e4:
        raise ConfigError("Recenter the input before translating these atoms.")
    other = set(range(len(xyz))) - moving
    closest = min(math.dist(xyz[i], xyz[j]) for i in moving for j in other)
    if closest < 0.32 or any(
        math.dist(xyz[ids[target]], xyz[k]) < 1 for k in ids if k != ids[target]
    ):
        raise ConfigError("Overlapping metal or ligand coordinates. Change the displacement.")
    shifted = graph.model_copy(update={"positions": [tuple(row) for row in xyz.tolist()]})
    notes = ["Short contact between fragments. Inspect the separation."] if closest < 1.65 else []
    return shifted, notes


def cap_face(
    graph: sketch.Graph,
    layout: co.Layout,
    selected: list[int],
    symbol: str,
    oxidation: int,
    geometry: str,
    height: float,
    twist: float,
) -> tuple[sketch.Graph, co.Layout, list[str]]:
    """Share one existing face with a new metal on its reverse side, without copying the ligand."""
    if len(selected) != 1 or not 0 <= selected[0] < len(layout.occupied):
        raise ConfigError("Select a bound π face first.")
    slot = selected[0]
    metal = co.metals(graph)[layout.focus]
    donor = layout.occupied[slot]
    faces = graph.haptic or []
    face = next((h for h in faces if h.metal == metal and h.atoms[0] == donor), None)
    if face is None or any(h.metal != metal and set(h.atoms) == set(face.atoms) for h in faces):
        raise ConfigError("Choose a π face that is bound on one side only.")
    info = hapticity.measure(graph, metal, face.atoms)
    if info["height"] < 0.25:
        raise ConfigError("An approach side cannot be assigned to this nearly coplanar metal.")
    normal = np.array(info["normal"])
    point = np.array(info["centroid"]) + normal * height
    delta = tuple((point - graph.positions[metal]).tolist())
    candidate, extended, notes = add_metal(
        graph, layout, symbol, oxidation, geometry, delta, (0.0, 0.0, 0.0), 0
    )
    # A single vector pair fixes the normal. Twist fixes the free axial rotation.
    site = 3 if geometry == "piano-stool" else 0
    vectors = np.asarray(extended.vectors)
    direction = -normal
    aligned, _ = Rotation.align_vectors(direction[None, :], vectors[site][None, :])
    guide = Rotation.from_rotvec(direction * math.radians(twist)) * aligned
    rays = [tuple(v) for v in guide.apply(vectors).tolist()]
    occupied = extended.occupied.copy()
    labels = extended.labels.copy()
    occupied[site] = donor
    labels[site] = layout.labels[slot]
    updated = extended.model_copy(update={"vectors": rays, "occupied": occupied, "labels": labels})
    links = [*faces, sketch.Haptic(metal=len(graph.symbols), atoms=face.atoms)]
    bound = candidate.model_copy(update={"haptic": links})
    return sketch.reseal(bound, co.attributes(candidate)), updated, notes
