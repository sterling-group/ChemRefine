"""Local, geometry-only measures for an explicit coordination graph.

The steric map integrates clipped sphere unions along each z column, not atom
volumes in isolation. The field diagram uses normalized real d tensors.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from chemrefine.errors import ConfigError
from chemrefine.gui import coordination as co
from chemrefine.gui import sketch

Row = dict[str, Any]
Array = NDArray[np.float64]
_ORBITALS = ("xy", "xz", "yz", "x²-y²", "z²")
_TENSORS = np.array(
    [
        [[0, 1, 0], [1, 0, 0], [0, 0, 0]],
        [[0, 0, 1], [0, 0, 0], [1, 0, 0]],
        [[0, 0, 0], [0, 0, 1], [0, 1, 0]],
        [[1, 0, 0], [0, -1, 0], [0, 0, 0]],
        np.diag([-1, -1, 2]) / math.sqrt(3),
    ]
) / math.sqrt(2)


def _unit(x: Array) -> Array:
    """Normalize a direction only if the axis is defined."""
    length = float(np.linalg.norm(x))
    if length < 1e-8:
        raise ConfigError("The local direction is undefined. Review coincident centers.")
    return x / length


def axes(frame: co.Layout, site: int) -> tuple[Array, int | None]:
    """Construct a right-handed Cartesian basis using two ordered coordination rays."""
    if site >= len(frame.vectors):
        raise ConfigError("Choose a viewing axis on the focused metal.")
    z = _unit(np.asarray(frame.vectors[site]))
    rays = np.array(frame.vectors)
    planar = rays - np.outer(rays @ z, z)
    lengths = np.linalg.norm(planar, axis=1)
    anchor = next((i for i, n in enumerate(lengths) if n > 0.15), None)
    if anchor is None:
        # A linear template has no azimuth: choose an explicitly lab-dependent reference.
        guide = np.eye(3)[np.argmin(np.abs(z))]
        x = _unit(guide - z * np.dot(guide, z))
    else:
        x = _unit(planar[anchor])
    return np.column_stack((x, np.cross(z, x), z)), anchor


def occupancy(xyz: Array, radii: Array, radius: float, n: int) -> Row:
    """Midpoint integration in x and y with exact one-dimensional interval merging.

    Values are column occupancy fractions along +z, returned in ascending y.
    Each quadrant is normalized by its own available volume. Outside is null.
    """
    if radius <= 0 or n < 2 or n % 2 or xyz.shape != (len(radii), 3):
        raise ConfigError("Check steric sphere, atom list and even grid size.")
    step = 2 * radius / n
    line = (np.arange(n) + 0.5) * step - radius
    x, y = np.meshgrid(line, line)
    bound = np.sqrt(np.maximum(0.0, radius**2 - (x * x + y * y)))
    mask = bound > 0
    xs = x[mask]
    ys = y[mask]
    z = bound[mask]
    # Ignore atoms whose spheres cannot intersect. Limit temporary storage to
    # blocks of 1024 columns per atom, even for a 256-atom structure.
    active = np.linalg.norm(xyz, axis=1) < radius + radii
    coords = xyz[active]
    widths = radii[active]
    occupied = np.zeros_like(z)
    if len(coords):
        ax, ay, az = coords.T
        for k in range(0, len(z), 1024):
            sl = slice(k, k + 1024)
            h = z[sl, None]
            radial = widths**2 - (xs[sl, None] - ax) ** 2 - (ys[sl, None] - ay) ** 2
            half = np.sqrt(np.maximum(radial, 0))
            low = np.clip(az - half, -h, h)
            high = np.clip(az + half, -h, h)
            order = low.argsort(axis=1)
            low = np.take_along_axis(low, order, axis=1)
            high = np.take_along_axis(high, order, axis=1)
            end = np.maximum.accumulate(high, axis=1)
            low[:, 1:] = np.maximum(low[:, 1:], end[:, :-1])
            occupied[sl] = np.maximum(0, high - low).sum(axis=1)
    occupied = np.minimum(occupied, 2 * z)
    grid = np.full_like(bound, -1)
    grid[mask] = np.round(100 * occupied / (2 * z), 2)
    quadrants = {}
    for key, east, north in (
        ("NW", False, True),
        ("NE", True, True),
        ("SW", False, False),
        ("SE", True, False),
    ):
        quadrant = ((xs > 0) == east) & ((ys > 0) == north)
        quadrants[key] = float(100 * occupied[quadrant].sum() / (2 * z[quadrant].sum()))
    return {
        "percent": float(100 * occupied.sum() / (2 * z.sum())),
        "occupied_a3": float(occupied.sum() * step**2),
        "sampled_a3": float(2 * z.sum() * step**2),
        "quadrants": quadrants,
        "step": step,
        "n": n,
        "map": [[v if v >= 0 else None for v in row] for row in grid.tolist()],
    }


def cone(xyz: Array, radii: Array, axis: Array) -> Row:
    """Smallest enclosing full angle about a *fixed* donor axis at the actual geometry."""
    lengths = np.linalg.norm(xyz, axis=1)
    if not len(lengths):
        return {"degrees": None, "reason": "No included ligand atoms."}
    if np.any(lengths <= radii):
        return {"degrees": None, "reason": "A van der Waals sphere touches or encloses the metal."}
    angles = np.arccos(np.clip((xyz @ _unit(axis)) / lengths, -1, 1))
    bounds = angles + np.arcsin(radii / lengths)
    if bounds.max() >= math.pi / 2:
        return {"degrees": None, "reason": "Ligand extends outside the forward hemisphere."}
    return {"degrees": math.degrees(2 * float(bounds.max())), "edge": int(np.argmax(bounds))}


def field(directions: Array, pi_ratio: float) -> Row:
    """Diagonalize an equal-donor angular overlap model in local real d coordinates.

    Charges and distances never enter the fit. Each direction contributes a
    rank-one sigma projector and the two orthogonal tangent pi projectors.
    """
    if not len(directions):
        raise ConfigError("The ligand field needs a donor.")
    matrix = np.zeros((5, 5), dtype=float)
    for v in directions:
        n = _unit(v)
        # q_a = T_a n.  Sigma = sqrt(3/2) n.T T_a n.
        # Pi sum = 2 q_a.T (I - n n.T) q_b, independent of tangent frame.
        q = _TENSORS @ n
        longitudinal = np.outer(q @ n, q @ n)
        matrix += 1.5 * longitudinal + 2 * pi_ratio * (q @ q.T - longitudinal)
    matrix -= np.eye(5) * np.trace(matrix) / 5
    values, vectors = np.linalg.eigh(matrix)
    levels: list[Row] = []
    for j, value in enumerate(values):
        if not levels or abs(value - levels[-1]["energy"]) > 1e-7:
            levels.append(
                {"energy": float(value), "count": 0, "mix": dict.fromkeys(_ORBITALS, 0.0)}
            )
        row = levels[-1]
        row["count"] += 1
        for i, name in enumerate(_ORBITALS):
            row["mix"][name] += float(vectors[i, j] ** 2)
    for row in levels:
        # A sum over a degenerate subspace does not depend on an arbitrary eigenbasis.
        row["mix"] = {name: v / row["count"] for name, v in row["mix"].items()}
        row["label"] = " · ".join(k for k, v in row["mix"].items() if v >= 0.12) or "mixed"
    return {"levels": levels, "span": float(values[-1] - values[0]), "pi_ratio": pi_ratio}


def ledger(graph: sketch.Graph, info: Row) -> Row:
    """Count formal ionic electron contributions and flag unsupported ligand types."""
    m = info["center"]
    total_charge = sum(graph.charges or [])
    ligand_charge = sum(g["charge"] for g in info["components"])
    others = sum(c["oxidation"] for c in info["centers"] if c["center"] != m)
    donated = 0
    reasons = []
    for c in info["contacts"]:
        if c["kind"] == "pi":
            # Only charge-compatible common closed-shell face counts.
            group = next(g for g in info["groups"] if c["site"] in g["sites"])
            n = len(c["atoms"])
            amount = {(2, 0): 2, (3, -1): 4, (4, 0): 4, (5, -1): 6, (6, 0): 6}.get(
                (n, group["charge"])
            )
            if amount is None or len(group["sites"]) != 1:
                reasons.append("Review π donation for the assigned hapticity and charge.")
                continue
            donated += amount
        else:
            donated += 2
    if len(info["centers"]) > 1:
        reasons.append("Bridging donation and metal-metal valence require independent assignment.")
    if info["d_count"] is None:
        reasons.append("No supported group minus oxidation d count at this center.")
    if any(
        any(graph.symbols[a] == "O" and (graph.charges or [])[a] == -2 for a in g["atoms"])
        for g in info["groups"]
        if graph.charges
    ):
        reasons.append("Oxo ligands can contribute additional π electrons.")
    return {
        "charge": total_charge,
        "ligands": ligand_charge,
        "other_metals": others,
        "oxidation": total_charge - ligand_charge - others,
        "d": info["d_count"],
        "donation": None if reasons else donated,
        "count": None if reasons else donated + info["d_count"],
        "warnings": reasons,
    }


def populations(d: int | None, mult: int | None) -> list[int]:
    """Fill five model orbitals at the specified spin if all unpaired spins are metal d."""
    if d is None or mult is None or not 0 <= d <= 10 or (d - mult + 1) % 2:
        return []
    up = (d + mult - 1) // 2
    down = d - up
    if not (0 <= down <= up <= 5):
        return []
    return [int(i < up) + int(i < down) for i in range(5)]


def measurements(
    graph: sketch.Graph,
    layout: co.Layout,
    axis: int,
    ligand: int | None,
    radius: float,
    scale: float,
    hydrogen: bool,
    pi_ratio: float,
    n: int,
) -> Row:
    """Analyze the original atom positions without implicit distance normalization."""
    from rdkit import Chem

    info = co.analysis(graph, layout)
    m = info["center"]
    if not info["contacts"]:
        raise ConfigError("Attach a ligand to the focused center before screening.")
    orientation, xsite = axes(layout, axis)
    xyz = (np.array(graph.positions) - graph.positions[m]) @ orientation
    table = Chem.GetPeriodicTable()
    radii = np.array([table.GetRvdw(table.GetAtomicNumber(s)) for s in graph.symbols]) * scale
    groups = info["groups"]
    if ligand is not None:
        groups = [g for g in groups if ligand in g["sites"]]
        if not groups:
            raise ConfigError("Select an occupied ligand site for the steric map.")
    ids = sorted({i for g in groups for i in g["atoms"] if hydrogen or graph.symbols[i] != "H"})
    if not ids:
        raise ConfigError("No atoms in the mask. Include hydrogens or choose another ligand.")
    occ = occupancy(xyz[ids], radii[ids], radius, n)
    coarse = occupancy(xyz[ids], radii[ids], radius, n // 2)
    occ.update(
        coarse_percent=coarse["percent"],
        change_pp=abs(occ["percent"] - coarse["percent"]),
        ids=ids,
        frame=orientation.T.tolist(),
        axis=axis,
        xsite=xsite,
    )
    cones = []
    for g in info["groups"]:
        if len(g["sites"]) != 1 or len(g["nuclei"]) != 1:
            continue
        site = g["sites"][0]
        atom = layout.occupied[site]
        if (
            atom is None
            or next(c for c in info["contacts"] if c["site"] == site)["kind"] != "sigma"
        ):
            continue
        indices = [i for i in g["atoms"] if hydrogen or graph.symbols[i] != "H"]
        result = cone(xyz[indices], radii[indices], xyz[atom])
        if result["degrees"] is not None:
            result["edge"] = indices[result["edge"]]
        cones.append({"name": g["name"], "site": site, **result})
    warnings = []
    if xsite is None:
        warnings.append("Linear frame uses a lab-dependent azimuth.")
    if occ["change_pp"] > 0.5:
        warnings.append("Grid sensitivity exceeds 0.5 percentage points. Refine the map.")
    count = ledger(graph, info)
    warnings.extend(count["warnings"])
    pattern = None
    if len(info["centers"]) != 1 or any(c["kind"] != "sigma" for c in info["contacts"]):
        warnings.append("The angular overlap model is limited to one metal and atom donors.")
    else:
        directions = np.array([xyz[c["donor"]] for c in info["contacts"]])
        pattern = field(directions, pi_ratio)
        if len(directions) != len(layout.vectors):
            warnings.append("Open sites are omitted from the model field.")
    return {
        "metal": info["metal"],
        "center": m,
        "geometry": info["geometry"],
        "occupied": len(info["contacts"]),
        "sites": len(layout.vectors),
        "ledger": count,
        "steric": occ,
        "cones": cones,
        "bites": [a for a in info["angles"] if a["bite"]],
        "field": pattern,
        "warnings": warnings,
        "angle_rms": info["angle_rms"],
        "contacts": [
            {"site": c["site"], "distance": c["distance"], "donor": c["donor"], "kind": c["kind"]}
            for c in info["contacts"]
        ],
    }
