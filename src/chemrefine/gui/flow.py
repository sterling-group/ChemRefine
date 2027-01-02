"""A typed, local execution graph independent of the file-backed role-plan compiler."""

from __future__ import annotations

import secrets
import threading
import time
from collections import OrderedDict
from typing import Annotated, Any, Literal

from flask import Blueprint, Flask, current_app, request
from pydantic import Field, ValidationError

from chemrefine import remote_wire as wire
from chemrefine.catalog_models import canonical, digest
from chemrefine.errors import ChemRefineError, ConfigError
from chemrefine.gui import electronic, electronic_jobs, graph_ops, sketch, visuals

routes = Blueprint("flow", __name__, url_prefix="/api/flow")
Row = dict[str, Any]
Key = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,39}$")]
_OPERATIONS = Literal[
    "input", "embed", "relax", "energy", "filter", "branch", "merge", "states", "report"
]


class Node(wire.Record):
    """A step consuming a typed molecular ensemble. Settings never contain code or paths."""

    id: Key
    title: str = Field(min_length=1, max_length=70)
    kind: _OPERATIONS
    x: int = Field(ge=0, le=5000)
    y: int = Field(ge=0, le=3500)
    count: int = Field(default=4, ge=1, le=12)
    window: float = Field(default=12.0, ge=0, le=10000, allow_inf_nan=False)
    metric: Literal["count", "span", "atoms"] = "count"
    threshold: float = Field(default=2.0, ge=0, le=1e7, allow_inf_nan=False)
    method: Literal["HF", "PBE", "PBE0", "B3LYP"] = "HF"
    basis: Literal["STO-3G", "def2-SVP", "def2-TZVP"] = "STO-3G"
    spin: int = Field(default=1, ge=1, le=21)


class Edge(wire.Record):
    """Only the selected branch delivers its ensemble."""

    source: Key
    target: Key
    port: Literal["out", "yes", "no"] = "out"


class Diagram(wire.Record):
    """Versioned shareable graph. No evidence, jobs, file names or launch rights."""

    version: Literal[1]
    name: str = Field(min_length=1, max_length=100)
    graph: sketch.Graph
    nodes: list[Node] = Field(min_length=1, max_length=48)
    edges: list[Edge] = Field(max_length=100)
    seconds: int = Field(default=300, ge=15, le=3600)


def layout(g: Diagram, target: str | None = None) -> list[Node]:
    """Reject cycles, invalid ports and implicit fan-in before evaluating a single node."""
    nodes = {n.id: n for n in g.nodes}
    if len(nodes) != len(g.nodes) or (target is not None and target not in nodes):
        raise ConfigError("Choose unique node IDs and an existing evaluation target.")
    links: dict[str, list[str]] = {n: [] for n in nodes}
    for e in g.edges:
        if e.source not in nodes or e.target not in nodes or e.source == e.target:
            raise ConfigError("A connection refers to a missing node or itself.")
        if (nodes[e.source].kind == "branch") != (e.port != "out"):
            raise ConfigError("Use yes or no ports only on a decision.")
        if e.source in links[e.target]:
            raise ConfigError("Duplicate input to the same node.")
        links[e.target].append(e.source)
    if sum(n.kind == "input" for n in g.nodes) != 1:
        raise ConfigError("Each workflow requires exactly one molecular source.")
    order: list[Node] = []
    active: set[str] = set()
    seen: set[str] = set()

    def visit(key: str) -> None:
        """Walk only the prerequisites requested by the operator."""
        if key in active:
            raise ConfigError("Remove the cycle before running.")
        if key in seen:
            return
        active.add(key)
        n = nodes[key]
        if len(links[key]) != (0 if n.kind == "input" else 1) and not (
            n.kind == "merge" and 1 <= len(links[key]) <= 8
        ):
            raise ConfigError(f"Check the number of inputs to {n.title}.")
        for s in links[key]:
            visit(s)
        active.remove(key)
        seen.add(key)
        order.append(n)

    for key in [target] if target else list(nodes):
        visit(key)
    return order


def _preflight(diagram: Diagram, nodes: list[Node]) -> None:
    """Check every reachable path for compatible energy units and electronic settings."""
    labels: dict[str, set[str]] = {}
    field = ""
    for n in nodes:
        incoming = {label for e in diagram.edges if e.target == n.id for label in labels[e.source]}
        if n.kind in ("embed", "relax", "energy") and not field:
            _, field = graph_ops.organic(diagram.graph)
        if n.kind in ("input", "embed"):
            labels[n.id] = {""}
        elif n.kind in ("relax", "energy"):
            labels[n.id] = {field}
        elif n.kind == "states":
            electronic.campaign_input(
                {
                    "graph": {**diagram.graph.model_dump(mode="json"), "multiplicity": n.spin},
                    "method": n.method,
                    "basis": n.basis,
                    "mode": "states",
                    "multiplicities": [n.spin],
                }
            )
            labels[n.id] = {f"{n.method}/{n.basis} M={n.spin}"}
        else:
            if (n.kind == "filter" or (n.kind == "branch" and n.metric == "span")) and (
                len(incoming) != 1 or "" in incoming
            ):
                raise ConfigError(f"Supply energies from a single method and spin to {n.title}.")
            labels[n.id] = incoming


def _molecule(g: sketch.Graph, record: Row) -> tuple[Any, str]:
    """Always start from the graph's original topology and ordered coordinates."""
    return graph_ops.organic(g.model_copy(update={"positions": record["positions"]}))


def _rank(rows: list[Row]) -> tuple[list[Row], float]:
    """Never compare unevaluated rows, different methods, spins or incompatible units."""
    if not rows or len({r.get("model") for r in rows}) != 1 or any("energy" not in r for r in rows):
        raise ConfigError("Supply energies for one shared model and spin before ranking.")
    ordered = sorted(rows, key=lambda r: r["energy"])
    return ordered, float(ordered[-1]["energy"] - ordered[0]["energy"])


def _evaluate(n: Node, g: sketch.Graph, rows: list[Row]) -> tuple[list[Row], str]:
    """Evaluate a geometry operation with explicit units or route the incoming ensemble."""
    from rdkit import Chem

    if n.kind == "input":
        return [{"positions": g.positions, "label": "Input"}], "out"
    if not rows:
        return [], "skip"
    if n.kind == "branch":
        value = {"count": len(rows), "atoms": len(g.symbols)}.get(n.metric)
        measure = _rank(rows)[1] if value is None else value
        return rows, ("yes" if measure >= n.threshold else "no")
    if n.kind == "merge":
        merged = list({digest(r): r for r in rows}.values())
        if len(merged) > 48:
            raise ConfigError("Reduce the merge to 48 distinct observations.")
        return merged, "out"
    if n.kind == "filter":
        ranked, _ = _rank(rows)
        return [r for r in ranked if r["energy"] - ranked[0]["energy"] <= n.window][
            : n.count
        ], "out"
    if n.kind == "report":
        return rows, "out"
    if n.kind == "embed":
        from rdkit.Chem import rdDistGeom

        if len(rows) != 1:
            raise ConfigError("Choose one starting structure to generate conformers.")
        mol, _ = _molecule(g, rows[0])
        Chem.AssignStereochemistryFrom3D(mol)
        params: Any = rdDistGeom.ETKDGv3()
        params.randomSeed = 713
        params.numThreads = 1
        params.maxIterations = 12
        if hasattr(params, "timeout"):
            params.timeout = 12
        ids = rdDistGeom.EmbedMultipleConfs(mol, numConfs=n.count, params=params)
        if not ids:
            raise ConfigError("No conformer could be embedded.")
        return [
            {"positions": mol.GetConformer(i).GetPositions().tolist(), "label": f"Conformer {j}"}
            for j, i in enumerate(ids, 1)
        ], "out"
    output = []
    for r in rows:
        mol, method = _molecule(g, r)
        if n.kind == "relax":
            ff = graph_ops.potential(mol, method)
            ff.Initialize()
            if ff.Minimize(maxIts=600) != 0:
                raise ConfigError("Local relaxation did not converge. Inspect the structure.")
        output.append(
            {
                "positions": graph_ops.geometry(mol),
                "energy": graph_ops.energy(mol, method),
                "model": method,
                "label": r["label"],
            }
        )
    return output, "out"


def _summary(data: Row) -> Row:
    """Preserve the numerical method on every row, including after a merge."""
    values = data.get("rows", [])
    return {
        "count": len(values),
        "port": data.get("port", ""),
        "values": [{k: v for k, v in x.items() if k != "positions"} for x in values],
    }


class Session:
    """One reviewed invocation at a time, with content-bound reuse within this desktop."""

    def __init__(self, app: Flask):
        self.app = app
        self.guard = threading.RLock()
        self.pending: tuple[float, str, Diagram, list[Node]] | None = None
        self.info: Row = {"state": "idle", "nodes": {}}
        self.output: dict[str, Row] = {}
        self.cache: OrderedDict[str, Row] = OrderedDict()
        self.thread: threading.Thread | None = None
        self.stop = threading.Event()
        self.worker = electronic_jobs.Session()
        self.closed = False
        self.end = 0.0

    def running(self) -> bool:
        """Block simultaneous starts and installation while local work is active."""
        return bool(self.info["state"] == "running")

    def close(self) -> None:
        """Cancel this window's calculation on shutdown."""
        with self.guard:
            self.closed = True
            self.pending = None
            self.stop.set()
        self.worker.close()
        if self.thread:
            self.thread.join(3)

    def handle(self, action: str, body: Row) -> Row:
        """Tie the one-shot decision to the graph and exact set of upstream evaluations."""
        with self.guard:
            if action == "status" and not body:
                return {**self.info, "nodes": dict(self.info["nodes"])}
            if (
                action == "cancel"
                and self.running()
                and body.get("confirm") is True
                and body == {"id": self.info["id"], "confirm": True}
            ):
                self.stop.set()
                return {"stopping": True}
            if (
                action == "read"
                and body["id"] == self.info.get("id")
                and body["node"] in self.output
            ):
                return self.output[body["node"]]
            if self.closed or self.running():
                raise ConfigError("Wait for the active workflow first.")
            if action in ("review", "validate"):
                if action == "review":
                    self.pending = None
                allowed = {"diagram", "target"} if action == "review" else {"diagram"}
                if set(body) - allowed:
                    raise ConfigError("Unexpected workflow control fields.")
                diagram = Diagram.model_validate_json(canonical(body["diagram"]))
                order = layout(diagram, body.get("target"))
                if action == "validate":
                    return {
                        "diagram": diagram.model_dump(mode="json", exclude={"graph": {"hints"}})
                    }
                _preflight(diagram, order)
                self.pending = (time.monotonic() + 300, secrets.token_hex(32), diagram, order)
                return {
                    "approval": self.pending[1],
                    "steps": [n.id for n in order],
                    "quantum": sum(n.kind == "states" for n in order),
                    "seconds": diagram.seconds,
                    "signature": digest(diagram.model_dump()),
                    "atoms": len(diagram.graph.symbols),
                }
            if action == "start" and self.pending:
                expiry, token, g, sequence = self.pending
                if (
                    time.monotonic() >= expiry
                    or set(body) != {"approval", "confirm"}
                    or body.get("approval") != token
                    or body.get("confirm") is not True
                ):
                    raise ConfigError("Review this workflow again.")
                self.pending = None
                self.stop.clear()
                self.end = time.monotonic() + g.seconds
                self.info = {
                    "state": "running",
                    "id": secrets.token_hex(12),
                    "error": "",
                    "signature": digest(g.model_dump()),
                    "nodes": {n.id: {"state": "waiting"} for n in sequence},
                }
                self.output = {}
                self.thread = threading.Thread(target=self._run, args=(g, sequence), daemon=True)
                try:
                    self.thread.start()
                except RuntimeError:
                    self.thread = None
                    self.info.update(state="failed", error="Could not start the workflow worker.")
                    raise ConfigError("Could not start the workflow worker.") from None
                return {"id": self.info["id"]}
        raise ConfigError("No matching review or result in this session.")

    def _check(self) -> None:
        """Check the wall budget at each node and while awaiting an engine result."""
        if self.stop.is_set() or time.monotonic() >= self.end:
            raise ConfigError("Stopped or out of time.")

    def _quantum(self, n: Node, g: sketch.Graph, rows: list[Row]) -> list[Row]:
        """Calculate only current, preflighted electron counts and eligible state energies."""
        from chemrefine.quantities import HARTREE_TO_KJMOL

        if len(rows) > 8:
            raise ConfigError("Keep at most eight structures for electronic evaluation.")
        result = []
        for row in rows:
            self._check()
            spec, source = electronic.campaign_input(
                {
                    "graph": {
                        **g.model_dump(mode="json"),
                        "positions": row["positions"],
                        "multiplicity": n.spin,
                    },
                    "method": n.method,
                    "basis": n.basis,
                    "mode": "states",
                    "multiplicities": [n.spin],
                }
            )
            bind = digest(source)
            ticket = self.worker.review(spec, bind, source)
            self._check()
            key = self.worker.start(spec, bind, ticket["approval"])["id"]
            while self.worker.status(key)["phase"] == "running":
                if self.stop.wait(0.25) or time.monotonic() >= self.end:
                    self.worker.cancel(key)
                    self._check()
            record = electronic.campaign_result(self.worker, key)
            first = record["analysis"]["ranking"][0]
            if not first["eligible"]:
                raise ConfigError(
                    "Inspect spin, stability and convergence before comparing these states."
                )
            result.append(
                {
                    "positions": row["positions"],
                    "label": row["label"],
                    "multiplicity": n.spin,
                    "model": f"{n.method}/{n.basis} M={n.spin} · {ticket['engine_version']}",
                    "energy": float(first["energy"]) * HARTREE_TO_KJMOL,
                    "source": bind,
                    "s2_error": first["s2_error"],
                }
            )
        return result

    def _run(self, diagram: Diagram, sequence: list[Node]) -> None:
        """Keep completed independent branches usable if a different step fails."""
        errors = []
        try:
            with self.app.app_context():
                for n in sequence:
                    self._check()
                    parents = [e for e in diagram.edges if e.target == n.id]
                    with self.guard:
                        if any(e.source not in self.output for e in parents):
                            self.info["nodes"][n.id] = {"state": "blocked"}
                            continue
                        self.info["nodes"][n.id] = {"state": "running"}
                    try:
                        inputs = [
                            x
                            for e in parents
                            if self.output[e.source]["port"] == e.port
                            for x in self.output[e.source]["rows"]
                        ]
                        request_key = digest(
                            [
                                diagram.graph.model_dump(),
                                n.model_dump(exclude={"x", "y", "title", "id"}),
                                inputs,
                            ]
                        )
                        cached = n.kind != "states" and request_key in self.cache
                        if cached:
                            entry = self.cache[request_key]
                        else:
                            if n.kind == "states" and inputs:
                                records = self._quantum(n, diagram.graph, inputs)
                                port = "out"
                            else:
                                records, port = _evaluate(n, diagram.graph, inputs)
                            entry = {"rows": records, "port": port, "fingerprint": request_key}
                            if n.kind != "states":
                                self.cache[request_key] = entry
                                if len(self.cache) > 48:
                                    self.cache.popitem(last=False)
                        state = (
                            "skipped" if not entry["rows"] else "reused" if cached else "complete"
                        )
                        with self.guard:
                            self.output[n.id] = entry
                            self.info["nodes"][n.id] = {
                                "state": state,
                                **_summary(entry),
                                "fingerprint": request_key,
                            }
                    except (
                        ChemRefineError,
                        ValueError,
                        RuntimeError,
                        ArithmeticError,
                        OSError,
                    ) as e:
                        reason = (
                            str(e)
                            if isinstance(e, ChemRefineError)
                            else "Check this operation and input coordinates."
                        )
                        errors.append(n.title + " · " + reason)
                        with self.guard:
                            self.info["nodes"][n.id] = {"state": "failed", "error": reason}
            self._check()
            status = "inspect" if errors else "complete"
        except Exception as e:
            status = "stopped" if isinstance(e, ConfigError) else "failed"
            errors.append(
                str(e) if isinstance(e, ConfigError) else "The local worker was interrupted."
            )
        with self.guard:
            self.info.update(state=status, error=" · ".join(errors))
            for key, state in self.info["nodes"].items():
                if state["state"] in ("waiting", "running"):
                    self.info["nodes"][key] = {"state": "stopped"}


@routes.post("/seed")
@routes.post("/validate")
@routes.post("/review")
@routes.post("/start")
@routes.post("/status")
@routes.post("/read")
@routes.post("/cancel")
def execute_graph() -> Row:
    """Limit graph operations to the authenticated desktop and explicit launch boundary."""
    raw = visuals.desktop_body(2 * 1024**2)
    session: Session = current_app.extensions["flow_jobs"]
    action = request.path.rsplit("/", 1)[-1]
    if action == "seed" and not raw:
        return {"graph": graph_ops.seed_graph("CCCC").model_dump(mode="json", exclude={"hints"})}
    try:
        return session.handle(action, raw)
    except (
        ValidationError,
        KeyError,
        TypeError,
        ValueError,
        IndexError,
        RecursionError,
        OverflowError,
    ) as exc:
        raise ConfigError(
            "Review the workflow schema. Check names, limits, node IDs and links."
        ) from exc
