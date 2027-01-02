"""Constrained two-coordinate potential energy surfaces and traceable grid paths."""

from __future__ import annotations

import csv
import heapq
import io
import math
import threading
import time
from collections import OrderedDict, deque
from itertools import pairwise
from typing import Any, Literal, Self

import numpy as np
from flask import Blueprint, current_app, request
from pydantic import Field, model_validator

from chemrefine import remote_wire as wire
from chemrefine.catalog_models import canonical, digest
from chemrefine.errors import ConfigError
from chemrefine.gui import graph_ops, sketch, visuals
from chemrefine.gui.reaction_plot import figure_bytes, plot_style

routes = Blueprint("landscape", __name__, url_prefix="/api/landscape")
Row = dict[str, Any]
_LOCK = threading.Lock()
_LIMIT = 81


class Axis(wire.Record):
    """One-based atom numbers and a closed interval in angstrom or degrees."""

    atoms: list[int] = Field(min_length=2, max_length=4)
    start: float = Field(allow_inf_nan=False)
    end: float = Field(allow_inf_nan=False)
    n: int = Field(ge=3, le=33)

    @model_validator(mode="after")
    def bounds(self) -> Self:
        """Reject undefined coordinates and ambiguous wrapping."""
        low, high = {2: (0.5, 4), 3: (10, 170), 4: (-180, 180)}[len(self.atoms)]
        if not low <= self.start < self.end <= high or self.end - self.start < 1e-4:
            raise ValueError("Axis outside physical interval.")
        if len(set(self.atoms)) != len(self.atoms) or min(self.atoms) < 1:
            raise ValueError("Repeated or invalid atom.")
        return self

    def name(self) -> str:
        """Include the ordered coordinate and units in every diagram."""
        return "-".join(map(str, self.atoms)) + (" (Å)" if len(self.atoms) == 2 else " (°)")


class Scan(wire.Record):
    """The entire finite grid and sampling budget are reviewed together."""

    graph: sketch.Graph
    x: Axis
    y: Axis
    relaxed: bool = True
    adaptive: bool = True
    budget: int = Field(default=25, ge=9, le=_LIMIT)


class Path(wire.Record):
    """A session-bound grid and optional pair of selected path terminals."""

    key: wire.Digest
    start: int | None = Field(default=None, ge=0)
    end: int | None = Field(default=None, ge=0)


class Export(Path):
    """Bind the search path and frame reference to the requested figure."""

    folder: str = Field(min_length=1, max_length=4096)
    approval: wire.Digest
    confirm: Literal[True]


def _verify(p: Scan) -> tuple[Any, str]:
    """Check that axes are genuine, distinct, independently rotatable coordinates."""
    mol, method = graph_ops.organic(p.graph)
    seen = set()
    for axis in [p.x, p.y]:
        ids = [i - 1 for i in axis.atoms]
        if max(ids) >= len(p.graph.symbols):
            raise ConfigError("Choose atoms in this structure.")
        bonds = [mol.GetBondBetweenAtoms(a, b) for a, b in pairwise(ids)]
        if not all(bonds) or any(b.IsInRing() for b in bonds):
            raise ConfigError("Use bonded coordinates outside rings.")
        if len(ids) == 4 and bonds[1].GetBondTypeAsDouble() != 1:
            raise ConfigError("Choose a single central bond for each torsion.")
        idx = ids[1:-1] if len(ids) == 4 else ids
        key = (len(ids), min(idx, idx[::-1])[0], tuple(min(idx, idx[::-1])))
        if key in seen:
            raise ConfigError("The two coordinates must be distinct.")
        seen.add(key)
    if not p.adaptive and p.x.n * p.y.n > _LIMIT:
        raise ConfigError("For more than 81 grid sites enable adaptive sampling.")
    return mol, method


def _point(mol: Any, method: str, p: Scan, x: float, y: float) -> Row:
    """Restart each point from the same geometry and remeasure every relaxed target."""
    from rdkit import Chem
    from rdkit.Chem import rdMolTransforms as transforms

    probe = Chem.Mol(mol)
    conf = probe.GetConformer()
    coords = []
    for axis, value in ((p.x, x), (p.y, y)):
        ids = [i - 1 for i in axis.atoms]
        family, attr, k, tol = {
            2: ("Distance", "BondLength", 200000, 0.01),
            3: ("Angle", "AngleDeg", 100, 0.12),
            4: ("Torsion", "DihedralDeg", 12, 0.35),
        }[len(ids)]
        getattr(transforms, "Set" + attr)(conf, *ids, value)
        coords.append((family, attr, ids, value, k, tol))
    if p.relaxed:
        ff = graph_ops.potential(probe, method)
        for family, _, ids, target, k, _ in coords:
            add = getattr(
                ff, ("MMFF" if method == "MMFF94" else "UFF") + "Add" + family + "Constraint"
            )
            add(*ids, False, target, target, k)
        ff.Initialize()
        if ff.Minimize(maxIts=600) != 0:
            raise ConfigError("Relaxation did not converge.")
    observed = []
    for family, attr, ids, target, _, tol in coords:
        actual = float(getattr(transforms, "Get" + attr)(conf, *ids))
        deviation = actual - target
        if family == "Torsion":
            deviation = math.remainder(deviation, 360)
        if not math.isfinite(actual) or abs(deviation) > tol:
            raise ConfigError("A coordinate left its target. Check coupling and strain.")
        observed.append(actual)
    return {
        "energy": graph_ops.energy(probe, method),
        "positions": graph_ops.geometry(probe),
        "observed": observed,
    }


def _estimate(points: Any, rows: dict[int, Row]) -> tuple[Any, Any]:
    """Interpolate in normalized coordinate space with a fixed Matérn 5/2 prior."""
    from scipy.linalg import solve_triangular
    from scipy.spatial.distance import cdist

    known = list(rows)
    values = np.array([r["energy"] for r in rows.values()])
    scale = max(float(np.std(values)), 1e-4)
    mean = float(np.mean(values))

    def kernel(a: Any, b: Any) -> Any:
        """Assume characteristic length 0.24 of the sampled span on each axis."""
        t = math.sqrt(5) * cdist(a, b) / 0.24
        return (1 + t + t * t / 3) * np.exp(-t)

    training = points[known]
    c = np.linalg.cholesky(kernel(training, training) + 1e-8 * np.eye(len(known)))
    v = solve_triangular(c, kernel(training, points), lower=True)
    pred = mean + scale * (v.T @ solve_triangular(c, (values - mean) / scale, lower=True))
    sd = scale * np.sqrt(np.maximum(1 - (v * v).sum(axis=0), 0))
    pred[known] = values
    sd[known] = 0.0
    return pred, sd


def calculate(p: Scan, prior: Row | None = None, refine: list[int] | None = None) -> Row:
    """Refine the surrogate near low regions, curved ridges and uncertain grid sites."""
    mol, method = _verify(p)
    start = time.monotonic()
    nx, ny = p.x.n, p.y.n
    xs = np.linspace(p.x.start, p.x.end, nx)
    ys = np.linspace(p.y.start, p.y.end, ny)
    points = np.array([(i / (nx - 1), j / (ny - 1)) for j in range(ny) for i in range(nx)])
    total = len(points)
    limit = min(p.budget, total) if p.adaptive else total
    queue = (
        [j * nx + i for j in (0, ny // 2, ny - 1) for i in (0, nx // 2, nx - 1)]
        if p.adaptive
        else list(range(total))
    )
    rows: dict[int, Row] = {}
    failures: dict[int, str] = {}
    if prior:
        rows = {
            r["i"]: {key: r[key] for key in ("observed", "energy", "positions")}
            for r in prior["grid"]
            if r["status"] == "evaluated"
        }
        failures = {r["i"]: r["error"] for r in prior["grid"] if r["status"] == "failed"}
        queue = [k for k in (refine or []) if k not in rows and k not in failures]
        if not queue or len(queue) > _LIMIT:
            raise ConfigError("Choose a route with 1 to 81 estimates.")
        limit = len(queue)
    for _ in range(limit):
        if time.monotonic() - start > 38:
            raise ConfigError("Reduce the grid size or use a smaller molecule.")
        if not queue:
            if not rows:
                raise ConfigError("No valid starting sites. Check the axes.")
            pred, sd = _estimate(points, rows)
            z = pred.reshape(ny, nx)
            g = np.gradient(z)
            curvature = (abs(np.gradient(g[0], axis=0)) + abs(np.gradient(g[1], axis=1))).ravel()
            score = sd * (
                1
                + curvature / max(1e-6, float(np.max(curvature)))
                + np.exp(-(pred - pred.min()) / max(1, float(pred.std())))
            )
            score[list(rows) + list(failures)] = -1
            queue = [int(np.argmax(score))]
        idx = queue.pop(0)
        try:
            rows[idx] = _point(mol, method, p, float(xs[idx % nx]), float(ys[idx // nx]))
        except (ConfigError, RuntimeError, ValueError, OverflowError) as exc:
            failures[idx] = (
                str(exc)[:150] if isinstance(exc, ConfigError) else "Undefined coordinates."
            )
    if len(rows) < min(limit, 6):
        raise ConfigError("Too few usable observations. Adjust the coordinate ranges.")
    if len(rows) < total:
        pred, sd = _estimate(points, rows)
    else:
        pred = np.array([rows[i]["energy"] for i in range(total)])
        sd = np.zeros(total)
    baseline = min(r["energy"] for r in rows.values())
    grid = []
    for i in range(total):
        point = rows.get(i)
        grid.append(
            {
                "i": i,
                "x": float(xs[i % nx]),
                "y": float(ys[i // nx]),
                "status": "evaluated" if point else "failed" if i in failures else "estimated",
                "relative": None if i in failures else float(pred[i] - baseline),
                "uncertainty": None if i in failures else float(sd[i]),
                "error": failures.get(i, ""),
                **(point or {}),
            }
        )
    return {
        "grid": grid,
        "base": baseline,
        "nx": nx,
        "ny": ny,
        "method": method,
        "source": "Relaxed scan" if p.relaxed else "Rigid scan",
        "x": p.x.name(),
        "y": p.y.name(),
        "evaluations": len(rows),
        "failed": len(failures),
        "modelled": total - len(rows) - len(failures),
        "graph": p.graph.model_dump(mode="json", exclude_none=True, exclude={"hints"}),
        "spec": p.model_dump(mode="json", exclude={"graph"}),
    }


def imported(text: str) -> Row:
    """Read a complete rectangular external energy grid. Do not infer missing geometries."""
    if not isinstance(text, str) or len(text) > 512000:
        raise ValueError
    reader = csv.DictReader(io.StringIO(text.strip()))
    if reader.fieldnames != ["x", "y", "energy_kj_mol"]:
        raise ConfigError("Use the exact CSV header x,y,energy_kj_mol.")
    table: dict[tuple[float, float], float] = {}
    for r in reader:
        x, y, v = map(float, (r["x"], r["y"], r["energy_kj_mol"]))
        if (
            not all(math.isfinite(k) and abs(k) <= 1e8 for k in (x, y, v))
            or (x, y) in table
            or len(table) >= 4096
            or None in r
        ):
            raise ConfigError("Use at most 4,096 distinct finite samples.")
        table[x, y] = v
    xs = sorted({p[0] for p in table})
    ys = sorted({p[1] for p in table})
    if len(xs) * len(ys) != len(table) or any(
        not 3 <= len(a) <= 64 or not np.allclose(np.diff(a), np.diff(a)[0], rtol=1e-6, atol=0)
        for a in [xs, ys]
    ):
        raise ConfigError(
            "Supply a complete, evenly spaced rectangular grid of 3-64 sites per axis."
        )
    base = min(table.values())
    grid = [
        {
            "i": j * len(xs) + i,
            "x": x,
            "y": y,
            "energy": table[x, y],
            "relative": table[x, y] - base,
            "status": "imported",
            "uncertainty": None,
            "error": "",
        }
        for j, y in enumerate(ys)
        for i, x in enumerate(xs)
    ]
    return {
        "grid": grid,
        "base": base,
        "nx": len(xs),
        "ny": len(ys),
        "evaluations": len(grid),
        "method": "User CSV",
        "source": "External grid",
        "failed": 0,
        "modelled": 0,
        "graph": None,
        "x": "Coordinate X",
        "y": "Coordinate Y",
    }


def explore(surface: Row, start: int | None = None, end: int | None = None) -> Row:
    """Find the lowest maximum along a four-neighbor path. Use distance as a tie breaker."""
    nx = surface["nx"]
    grid = surface["grid"]
    active = {p["i"]: p["relative"] for p in grid if p["relative"] is not None}

    def neighbors(i: int) -> list[int]:
        """No diagonal corner cutting, wraparound or travel through failed observations."""
        return [
            j
            for j in (i - nx, i - 1, i + 1, i + nx)
            if j in active and abs(j % nx - i % nx) + abs(j // nx - i // nx) == 1
        ]

    minima = sorted(
        [i for i in active if neighbors(i) and all(active[i] < active[j] for j in neighbors(i))],
        key=lambda i: active[i],
    )
    if start is None:
        start = min(active, key=lambda i: active[i])
    if end is None:
        end = next(
            (i for i in minima if i != start),
            max(active, key=lambda i: abs(i % nx - start % nx) + abs(i // nx - start // nx)),
        )
    if start not in active or end not in active or start == end:
        raise ConfigError("Select two different valid cells.")
    heap = [(active[start], 0, start)]
    costs = {start: (active[start], 0)}
    while heap:
        height, steps, u = heapq.heappop(heap)
        if (height, steps) != costs[u]:
            continue
        if u == end:
            break
        for j in neighbors(u):
            cand = (max(height, active[j]), steps + 1)
            if j not in costs or costs[j] > cand:
                costs[j] = cand
                heapq.heappush(heap, (*cand, j))
    path = [end] if end in costs else []
    if path:
        # A detour below the optimal pass may still be much longer. Resolve
        # distance in the complete allowed subgraph, independently of prefixes.
        prev = {start: start}
        queue = deque([start])
        while queue and end not in prev:
            u = queue.popleft()
            for k in neighbors(u):
                if k not in prev and active[k] <= costs[end][0]:
                    prev[k] = u
                    queue.append(k)
    while path and path[-1] != start:
        path.append(prev[path[-1]])
    path.reverse()
    peak = max(path, key=lambda i: active[i]) if path else None
    return {
        "start": start,
        "end": end,
        "minima": minima,
        "path": path,
        "peak": peak,
        "rise": None if peak is None else active[peak] - active[start],
        "predicted": sum(grid[i]["status"] == "estimated" for i in path),
    }


def _export(s: Row, route: Row, folder: str) -> Row:
    """Store a vector contour map, raster proof and original observed or estimated rows."""
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure

    g, nx, ny = s["grid"], s["nx"], s["ny"]
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(
        ["index", "x", "y", "status", "energy_kJ_mol", "relative_kJ_mol", "model_sd", "on_path"]
    )
    for p in g:
        writer.writerow(
            [
                p["i"],
                p["x"],
                p["y"],
                p["status"],
                p.get("energy"),
                p["relative"],
                p["uncertainty"],
                p["i"] in route["path"],
            ]
        )
    x = [p["x"] for p in g[:nx]]
    y = [p["y"] for p in g[::nx]]
    z = np.array([p["relative"] for p in g], dtype=float).reshape(ny, nx)
    with plot_style():
        fig = Figure(figsize=(7, 5.4), layout="constrained")
        ax = fig.subplots()
        mesh = ax.pcolormesh(x, y, z, shading="nearest", cmap="viridis", norm=Normalize())
        if np.nanmax(z) > np.nanmin(z):
            ax.contour(x, y, z, levels=10, linewidths=0.55, colors="white", alpha=0.55)
        fig.colorbar(mesh, ax=ax, label="Relative potential energy (kJ/mol)")
        ax.scatter(
            [p["x"] for p in g if p["status"] == "evaluated"],
            [p["y"] for p in g if p["status"] == "evaluated"],
            color="white",
            edgecolor="#384660",
            linewidths=0.4,
            s=12,
            zorder=4,
        )
        if route["path"]:
            cells = [g[i] for i in route["path"]]
            ax.plot(
                [p["x"] for p in cells],
                [p["y"] for p in cells],
                color="#ee6633",
                marker="o",
                markersize=3,
                lw=2,
            )
        ax.set(xlabel=s["x"], ylabel=s["y"], title=s["source"] + " · " + s["method"])
        if s["modelled"]:
            fig.supxlabel(
                "White dots mark evaluations. Other colored cells are estimates. "
                f"Orange route includes {route['predicted']} estimates."
                if route["path"]
                else "White dots mark evaluations. Other colored cells are estimates.",
                size=7,
                color="#344b5e",
            )
        output = {fmt: figure_bytes(fig, fmt) for fmt in ["svg", "pdf", "png"]}
    output["csv"] = buf.getvalue().encode()
    return visuals.save_capture(folder, "surface", {**s, "path_analysis": route}, output)


@routes.post("/example")
@routes.post("/review")
@routes.post("/run")
@routes.post("/import")
@routes.post("/path")
@routes.post("/refine")
@routes.post("/export")
def surface_action() -> Row:
    """Serve data in the authenticated desktop only and bind every export to a preview."""
    body = visuals.desktop_body(1024**2)
    action = request.path.rsplit("/", 1)[-1]
    cache: OrderedDict[str, Row] = current_app.extensions["surface_cache"]
    try:
        if action == "example" and not body:
            return {"graph": graph_ops.seed_graph().model_dump(mode="json", exclude={"hints"})}
        if action == "run" and set(body) != {"plan", "approval", "confirm"}:
            raise ConfigError("Submit only the reviewed plan and confirmation.")
        if action == "import" and set(body) != {"text"}:
            raise ConfigError("Import only the CSV text.")
        if action == "review":
            plan = Scan.model_validate_json(canonical(body))
            _, method = _verify(plan)
            n = plan.x.n * plan.y.n
            return {
                "approval": sketch.sign("surface-scan", plan.model_dump()),
                "method": method,
                "size": n,
                "points": min(n, plan.budget) if plan.adaptive else n,
            }
        if not _LOCK.acquire(blocking=False):
            raise ConfigError("Finish the current surface request first.")
        try:
            if action in ("run", "import"):
                if action == "run":
                    plan = Scan.model_validate_json(canonical(body["plan"]))
                    if body.get("confirm") is not True or body["approval"] != sketch.sign(
                        "surface-scan", plan.model_dump()
                    ):
                        raise ConfigError("Review these scan settings first.")
                    data = calculate(plan)
                else:
                    data = imported(body["text"])
                key = digest(data)
                cache[key] = data
                if len(cache) > 4:
                    cache.popitem(last=False)
                route = explore(data)
                reply = {**data, "key": key}
            else:
                pick = (
                    Path.model_validate(body) if action == "path" else Export.model_validate(body)
                )
                key = pick.key
                if key not in cache:
                    raise ConfigError("Reopen the surface to refresh this view.")
                data = cache[key]
                route = explore(data, pick.start, pick.end)
                reply = {"key": key}
                if isinstance(pick, Export):
                    if body["confirm"] is not True or pick.approval != sketch.sign(
                        "surface-path", [key, route]
                    ):
                        raise ConfigError("Review the selected route before exporting it.")
                    if action == "export":
                        return _export(data, route, pick.folder)
                    if not data["graph"]:
                        raise ConfigError("Cannot relax imported data.")
                    plan = Scan.model_validate_json(
                        canonical({**data["spec"], "graph": data["graph"]})
                    )
                    data = calculate(plan, data, route["path"])
                    key = digest(data)
                    cache[key] = data
                    if len(cache) > 4:
                        cache.popitem(last=False)
                    route = explore(data, pick.start, pick.end)
                    reply = {**data, "key": key}
            return {**reply, "route": route, "approval": sketch.sign("surface-path", [key, route])}
        finally:
            _LOCK.release()
    except (
        KeyError,
        TypeError,
        ValueError,
        ArithmeticError,
        IndexError,
        RuntimeError,
        RecursionError,
        csv.Error,
    ) as exc:
        raise ConfigError(
            "Check the coordinates, units, numerical ranges and grid dimensions."
        ) from exc
