"""Coordination frames and connectivity for the desktop catalyst builder.

A sphere uses graph atom indices. Its ordered list of occupied sites designates
a donor atom or the first member of a haptic group. The graph is authoritative
for bond type and group membership. No centroid is a physical atom.
"""

from __future__ import annotations

import math
from itertools import combinations, permutations
from typing import Annotated, Any

import numpy as np
from ase.data import atomic_numbers
from pydantic import Field

from chemrefine import remote_wire as wire
from chemrefine.errors import ConfigError
from chemrefine.gui import sketch
from chemrefine.gui.coordination_fit import GEOMETRIES

Row = dict[str, Any]
Vec = tuple[float, float, float]
Site = Annotated[int, Field(ge=0, lt=8)]
Atom = Annotated[int, Field(ge=0, lt=256)]
Name = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[^\x00-\x1f]+$")]


class Sphere(wire.Record):
    """Fixed site directions for one metal, independent of the view."""

    geometry: Name
    vectors: list[Vec] = Field(min_length=2, max_length=8)
    occupied: list[Atom | None] = Field(min_length=2, max_length=8)
    labels: list[Name | None] = Field(min_length=2, max_length=8)


class Layout(Sphere):
    """Expose the selected center first, with the other frames in metal atom order."""

    focus: Site = 0
    peers: list[Sphere] = Field(default_factory=list, max_length=7)

    def ordered(self) -> list[Sphere]:
        """Return exactly one sphere per metal in original graph order."""
        if self.focus > len(self.peers):
            raise ConfigError("Select a metal that exists in this assembly.")
        frames = self.peers.copy()
        frames.insert(self.focus, Sphere(**self.model_dump(exclude={"focus", "peers"})))
        return frames


def active(frames: list[Sphere], focus: int) -> Layout:
    """Choose an active frame without renumbering atoms or any sites."""
    if not 0 <= focus < len(frames):
        raise ConfigError("Choose an existing metal center.")
    return Layout(
        **frames[focus].model_dump(), focus=focus, peers=frames[:focus] + frames[focus + 1 :]
    )


def directions(geometry: str) -> list[Vec]:
    """Resolve a fixed ligand-site template."""
    if geometry not in GEOMETRIES:
        raise ConfigError("Select a listed coordination geometry.")
    return GEOMETRIES[geometry]


def vacant(geometry: str, vectors: list[Vec] | None = None) -> Sphere:
    """Build an empty site table with an optional orientation."""
    rays = vectors or directions(geometry)
    return Sphere(
        geometry=geometry, vectors=rays, occupied=[None] * len(rays), labels=[None] * len(rays)
    )


def metals(graph: sketch.Graph) -> list[int]:
    """Keep metal indices explicit even when ligands precede or separate them."""
    ids = [i for i, s in enumerate(graph.symbols) if sketch.is_metal(s)]
    if not 1 <= len(ids) <= 8 or graph.connectivity != "explicit":
        raise ConfigError("Use one to eight transition metals with confirmed connectivity.")
    for i, j, order in graph.bonds:
        if (i in ids) != (j in ids) or (i in ids and order == 1.5):
            raise ConfigError(
                "Use directed donors or a π face for ligands. Use integer metal bond orders."
            )
    return ids


def _ends(graph: sketch.Graph, center: int) -> dict[int, Row]:
    """Resolve donor atoms and π centroids to their actual spatial endpoints."""
    from chemrefine.gui import hapticity

    ends: dict[int, Row] = {
        i: {"position": graph.positions[i], "atoms": [i], "kind": "sigma"}
        for i, j in graph.dative or []
        if j == center
    }
    for face in graph.haptic or []:
        if face.metal == center:
            info = hapticity.measure(graph, center, face.atoms)
            ends[face.atoms[0]] = {
                "position": info["centroid"],
                "atoms": face.atoms,
                "kind": "pi",
                "face": info,
            }
    return ends


def _unit(a: Vec, b: Vec) -> Vec:
    """Return a unit displacement between coordinate sites in angstroms."""
    v = np.subtract(b, a)
    length = float(np.linalg.norm(v))
    if length < 0.32:
        raise ConfigError("A donor or centroid overlaps its metal. Review the coordinates.")
    return float(v[0] / length), float(v[1] / length), float(v[2] / length)


def adopt(graph: sketch.Graph, center: int, geometry: str) -> Sphere:
    """Fit one imported sphere under proper rotations only. Never rotate the input atoms."""
    template = np.array(directions(geometry))
    ends = _ends(graph, center)
    n = len(template)
    if len(ends) > n:
        raise ConfigError("This template has fewer sites than the supplied ligand contacts.")
    if not ends:
        return vacant(geometry)
    target = np.array([_unit(graph.positions[center], v["position"]) for v in ends.values()])
    # Enumerate at most 8! orders in batches. Enforce a right-handed rotation.
    choices = np.array(list(permutations(range(n), len(ends))))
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
    occupied: list[int | None] = [None] * n
    for site, atom in zip(ids, ends, strict=True):
        occupied[site] = atom
    return Sphere(
        geometry=geometry,
        vectors=[tuple(v) for v in vectors.tolist()],
        occupied=occupied,
        labels=[None] * n,
    )


def restore(graph: sketch.Graph, geometries: list[str]) -> Layout:
    """Match every center to an explicit template or the closest equal-size template."""
    centers = metals(graph)
    if geometries and len(geometries) != len(centers):
        raise ConfigError("Supply a template for each metal in atom order.")
    frames = []
    for k, m in enumerate(centers):
        ends = _ends(graph, m)
        if geometries:
            frames.append(adopt(graph, m, geometries[k]))
            continue
        # Contact count alone cannot distinguish a square plane from a
        # tetrahedron or a piano stool. Compare the actual donor rays; π
        # contacts use their centroid, never one arbitrary member atom.
        choices = [key for key, rays in GEOMETRIES.items() if len(rays) == len(ends)]
        if not choices:
            choices = ["octahedral" if not ends else "linear"]
        measured = {i: _unit(graph.positions[m], e["position"]) for i, e in ends.items()}

        def residual(frame: Sphere, measured: dict[int, Vec] = measured) -> float:
            """Sum of squared differences between unit vectors in this frame."""
            return sum(
                math.dist(frame.vectors[j], measured[i]) ** 2
                for j, i in enumerate(frame.occupied)
                if i is not None
            )

        frames.append(min((adopt(graph, m, key) for key in choices), key=residual))
    return active(frames, 0)


def _verified(
    graph: sketch.Graph, centers: list[int], frames: list[Sphere]
) -> list[dict[int, Row]]:
    """Require a one-to-one correspondence between every site and the typed graph."""
    if len(centers) != len(frames):
        raise ConfigError("Each metal requires its own site template.")
    result = []
    for center, frame in zip(centers, frames, strict=True):
        ends = _ends(graph, center)
        rays = np.array(frame.vectors)
        ideal = np.array(directions(frame.geometry))
        if not (
            len(rays) == len(frame.occupied) == len(frame.labels) == len(ideal)
            and sorted(a for a in frame.occupied if a is not None) == sorted(ends)
            and np.allclose(rays @ rays.T, ideal @ ideal.T, atol=1e-7, rtol=0)
            and np.linalg.det(ideal.T @ rays) >= -1e-7
        ):
            raise ConfigError(
                "Site assignments changed. Match the structure to its templates again."
            )
        result.append(ends)
    return result


def _components(
    graph: sketch.Graph, centers: list[int], frames: list[Sphere], endpoints: list[dict[int, Row]]
) -> list[Row]:
    """Count each covalent component once even if it binds several centers."""
    edges: list[list[int]] = [[] for _ in graph.symbols]
    for i, j, _ in graph.bonds:
        edges[i].append(j)
        edges[j].append(i)
    seen = set(centers)
    result: list[Row] = []
    charges = graph.charges or [0] * len(graph.symbols)
    for start in range(len(graph.symbols)):
        if start in seen:
            continue
        atoms = {start}
        pending = [start]
        while pending:
            for neighbor in edges[pending.pop()]:
                if neighbor not in atoms:
                    atoms.add(neighbor)
                    pending.append(neighbor)
        seen.update(atoms)
        contacts = []
        name = None
        for k, frame in enumerate(frames):
            for s, d in enumerate(frame.occupied):
                if d is not None and d in atoms:
                    name = name or frame.labels[s]
                    end = endpoints[k][d]
                    contacts.append(
                        {
                            "nucleus": k,
                            "center": centers[k],
                            "site": s,
                            "donor": d,
                            "atoms": end["atoms"],
                            "kind": end["kind"],
                        }
                    )
        if not contacts:
            raise ConfigError(
                "Remove unbound components and counterions before assigning coordination sites."
            )
        nuclei = sorted({r["nucleus"] for r in contacts})
        result.append(
            {
                "name": name or f"Ligand {len(result) + 1}",
                "atoms": sorted(atoms),
                "bindings": contacts,
                "nuclei": nuclei,
                "charge": sum(charges[j] for j in atoms),
            }
        )
    return result


def _angle(a: Vec, b: Vec) -> float:
    """Angle between two unit vectors in degrees."""
    return math.degrees(
        math.acos(min(1.0, max(-1.0, sum(x * y for x, y in zip(a, b, strict=True)))))
    )


def _local(
    graph: sketch.Graph,
    k: int,
    center: int,
    frame: Sphere,
    ends: dict[int, Row],
    components: list[Row],
) -> Row:
    """Measure contacts in one frame, counting an entire π group as one site."""
    groups = []
    for g in components:
        sites = [c["site"] for c in g["bindings"] if c["nucleus"] == k]
        if sites:
            groups.append({**g, "sites": sites})
    groups.sort(key=lambda g: g["sites"][0])
    metal = graph.symbols[center]
    oxidation = (graph.charges or [0] * len(graph.symbols))[center]
    vectors = {}
    contacts = []
    for i, atom in enumerate(frame.occupied):
        if atom is None:
            continue
        endpoint = ends[atom]
        vectors[i] = _unit(graph.positions[center], endpoint["position"])
        contacts.append(
            {
                **endpoint,
                "site": i,
                "donor": atom,
                "element": graph.symbols[atom],
                "distance": math.dist(graph.positions[center], endpoint["position"]),
                "deviation": _angle(vectors[i], frame.vectors[i]),
            }
        )
    angles: list[Row] = []
    for i, j in combinations(vectors, 2):
        angles.append(
            {
                "sites": [i, j],
                "angle": _angle(vectors[i], vectors[j]),
                "ideal": _angle(frame.vectors[i], frame.vectors[j]),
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
        "geometry": frame.geometry,
        "groups": groups,
        "contacts": contacts,
        "angles": angles,
        "angle_rms": math.sqrt(sum((a["angle"] - a["ideal"]) ** 2 for a in angles) / len(angles))
        if angles
        else None,
    }


def analysis(graph: sketch.Graph, layout: Layout) -> Row:
    """Resolve the whole assembly and provide the focused sphere for the existing inspector."""
    centers = metals(graph)
    frames = layout.ordered()
    ends = _verified(graph, centers, frames)
    groups = _components(graph, centers, frames, ends)
    sites = [_local(graph, k, m, frames[k], ends[k], groups) for k, m in enumerate(centers)]
    pairs = []
    for a, b in combinations(range(len(centers)), 2):
        i, j = centers[a], centers[b]
        order = next((o for p, q, o in graph.bonds if {p, q} == {i, j}), 0.0)
        pairs.append(
            {
                "nuclei": [a, b],
                "metals": [i, j],
                "distance": math.dist(graph.positions[i], graph.positions[j]),
                "order": order,
            }
        )
    bridges = []
    for g in groups:
        if len(g["nuclei"]) < 2:
            continue
        angles = []
        for p, q in combinations(g["bindings"], 2):
            if p["center"] != q["center"] and set(p["atoms"]) == set(q["atoms"]):
                point = ends[p["nucleus"]][p["donor"]]["position"]
                value = _angle(
                    _unit(point, graph.positions[p["center"]]),
                    _unit(point, graph.positions[q["center"]]),
                )
                angles.append(
                    {"nuclei": [p["nucleus"], q["nucleus"]], "angle": value, "donor": p["donor"]}
                )
        bridges.append({**g, "angles": angles})
    return {
        **sites[layout.focus],
        "centers": sites,
        "components": groups,
        "pairs": pairs,
        "bridges": bridges,
        "electrons": sum(atomic_numbers[s] for s in graph.symbols) - sum(graph.charges or []),
    }


def attributes(graph: sketch.Graph) -> list[tuple[bool, int, int, int]]:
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


def drop(
    graph: sketch.Graph, layout: Layout, deleted: set[int]
) -> tuple[sketch.Graph, Layout, list[int | None]]:
    """Remove whole ligand components or a bare metal, remapping every contact and site."""
    keep = [i for i in range(len(graph.symbols)) if i not in deleted]
    ids = {i: new for new, i in enumerate(keep)}
    centers = metals(graph)
    surviving = [i for i, m in enumerate(centers) if m in ids]
    attrs = attributes(graph)
    product = sketch.Graph(
        symbols=[graph.symbols[i] for i in keep],
        positions=[graph.positions[i] for i in keep],
        charges=[graph.charges[i] if graph.charges else 0 for i in keep],
        isotopes=[graph.isotopes[i] if graph.isotopes else 0 for i in keep],
        bonds=[(ids[i], ids[j], k) for i, j, k in graph.bonds if i in ids and j in ids],
        dative=[(ids[i], ids[j]) for i, j in graph.dative or [] if i in ids and j in ids],
        haptic=[
            sketch.Haptic(metal=ids[h.metal], atoms=[ids[i] for i in h.atoms])
            for h in graph.haptic or []
            if h.atoms[0] in ids
        ]
        or None,
        multiplicity=graph.multiplicity if len(centers) == len(surviving) else None,
    )
    frames = []
    for k, frame in enumerate(layout.ordered()):
        if k in surviving:
            occupied = [ids.get(i) if i is not None else None for i in frame.occupied]
            labels = [
                name if d is not None else None
                for name, d in zip(frame.labels, occupied, strict=True)
            ]
            frames.append(frame.model_copy(update={"occupied": occupied, "labels": labels}))
    focus = surviving.index(layout.focus) if layout.focus in surviving else 0
    return (
        sketch.reseal(product, [attrs[i] for i in keep]),
        active(frames, focus),
        [ids.get(i) for i in range(len(graph.symbols))],
    )


def append_ligand(
    graph: sketch.Graph,
    layout: Layout,
    ligand: sketch.Graph,
    positions: list[list[float]],
    name: str,
    bindings: list[tuple[int, int, list[int]]],
) -> tuple[sketch.Graph, Layout]:
    """Append one copy. Each (nucleus, site, atom set) consumes exactly one vacant site."""
    n = len(graph.symbols)
    if n + len(ligand.symbols) > 256:
        raise ConfigError("The assembly must fit within 256 atoms including hydrogens.")
    centers = metals(graph)
    frames = layout.ordered()
    dative = list(graph.dative or [])
    haptic = list(graph.haptic or [])
    for k, slot, donors in bindings:
        frame = frames[k]
        if frame.occupied[slot] is not None:
            raise ConfigError("Choose an open site at each metal.")
        occupied = frame.occupied.copy()
        labels = frame.labels.copy()
        occupied[slot] = n + donors[0]
        labels[slot] = name
        frames[k] = frame.model_copy(update={"occupied": occupied, "labels": labels})
        if len(donors) == 1:
            dative.append((n + donors[0], centers[k]))
        else:
            haptic.append(sketch.Haptic(metal=centers[k], atoms=[n + i for i in donors]))
    product = sketch.Graph(
        symbols=graph.symbols + ligand.symbols,
        positions=graph.positions + [(x, y, z) for x, y, z in positions],
        charges=(graph.charges or [0] * n) + (ligand.charges or [0] * len(ligand.symbols)),
        isotopes=(graph.isotopes or [0] * n) + (ligand.isotopes or [0] * len(ligand.symbols)),
        bonds=graph.bonds + [(n + i, n + j, o) for i, j, o in ligand.bonds],
        dative=dative,
        haptic=haptic or None,
        multiplicity=graph.multiplicity,
    )
    return sketch.reseal(product, attributes(graph) + attributes(ligand)), active(
        frames, layout.focus
    )
