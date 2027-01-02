"""Desktop workflow graph contracts, real small force fields and an isolated solver stub."""

from __future__ import annotations

import json
import threading
import time
from copy import deepcopy
from itertools import pairwise
from types import SimpleNamespace

import pytest
from rdkit import Chem
from rdkit.Chem import rdDistGeom
from rdkit.Chem import rdForceFieldHelpers as ff
from test_gui_assets import _run_component_in_node
from test_gui_electronic import _H2, _worker

from chemrefine.errors import ConfigError
from chemrefine.gui import electronic_jobs, flow, graph_ops
from chemrefine.gui.app import create_app
from chemrefine.quantities import HARTREE_TO_KJMOL

_SITE = "http://127.0.0.1:42553"
_HEADERS = {"Origin": _SITE, "X-ChemRefine-Token": "practice"}


def _post(client, action, body, status=200, headers=_HEADERS):
    result = client.post("/api/flow/" + action, json=body, base_url=_SITE, headers=headers)
    assert result.status_code == status, result.text[:350]
    assert result.cache_control.no_store and "PRIVATE" not in result.text
    return result.get_json()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CHEMREFINE_HOME", str(tmp_path))
    app = create_app(token="practice", desktop=True, heartbeat=lambda: None)
    yield app.test_client()
    app.extensions["flow_jobs"].close()


def _node(key, kind=None, **opts):
    return {"id": key, "title": key, "kind": kind or key, "x": 50, "y": 80, **opts}


def _diagram(nodes=(), links=(), graph=None):
    return {
        "version": 1,
        "name": "Test graph",
        "seconds": 30,
        "graph": deepcopy(graph or _H2),
        "nodes": [_node("input"), *nodes],
        "edges": [{"source": s, "target": t, "port": p[0] if p else "out"} for s, t, *p in links],
    }


def _sequence(*steps, graph=None):
    nodes = [_node(n) if isinstance(n, str) else n for n in steps]
    ids = ["input", *[n["id"] for n in nodes]]
    return _diagram(nodes, pairwise(ids), graph)


def _launch(client, review):
    return _post(client, "start", {"confirm": True, "approval": review["approval"]})


def _wait(client, handle, expected="complete"):
    session = client.application.extensions["flow_jobs"]
    session.thread.join(10)
    assert not session.thread.is_alive()
    status = _post(client, "status", {})
    assert status["id"] == handle["id"] and status["state"] == expected, status.get("error")
    return status


def _run(client, diagram, target=None, expected="complete"):
    review = _post(client, "review", {"diagram": diagram, "target": target})
    status = _wait(client, _launch(client, review), expected)
    assert status["signature"] == review["signature"] and "approval" not in status
    return status


def _read(client, status, key):
    return _post(client, "read", {"id": status["id"], "node": key})


def test_graph_authentication_validate_review_and_one_use(client):
    _post(client, "seed", {}, 401, {})
    _post(client, "seed", {}, 400, {**_HEADERS, "Origin": "https://example.invalid"})
    _post(client, "seed?path=unknown", {}, 400)
    _post(create_app(token="practice", desktop=False).test_client(), "seed", {}, 400)
    diagram = _sequence("report")
    checked = _post(client, "validate", {"diagram": diagram})
    assert checked.keys() == {"diagram"} and "hints" not in checked["diagram"]["graph"]
    assert _post(client, "status", {}) == {"state": "idle", "nodes": {}}
    _post(client, "start", {"confirm": True, "approval": "0" * 64}, 400)
    first = _post(client, "review", {"diagram": diagram})
    ticket = _post(client, "review", {"diagram": checked["diagram"]})
    assert first["approval"] != ticket["approval"] and first["signature"] == ticket["signature"]
    for change in [
        {"approval": first["approval"]},
        {"confirm": 1},
        {"confirm": False},
        {"target": "report"},
    ]:
        _post(client, "start", {"approval": ticket["approval"], "confirm": True, **change}, 400)
    result = _wait(client, _launch(client, ticket))
    assert _read(client, result, "report")["rows"][0]["positions"] == _H2["positions"]
    _post(client, "start", {"confirm": True, "approval": ticket["approval"]}, 400)
    _post(client, "read", {"node": "report", "id": "0" * 24}, 400)
    _post(client, "read", {"node": "bad", "id": result["id"]}, 400)


@pytest.mark.parametrize(
    "change",
    [
        {"nodes": []},
        {"nodes": [_node("a", "report")]},
        {"nodes": [_node("input"), _node("report", "input")]},
        {"nodes": [_node("input"), _node("input", "report")]},
        {"nodes": [_node("input"), _node("cmd", "shell", command="PRIVATE")]},
        {"nodes": [_node("input"), _node("report", x=-1)]},
        {"nodes": [_node("input")] * 49},
        {"edges": []},
        {"edges": [{"source": "input", "target": "report", "port": "yes"}]},
        {"edges": [{"source": "report", "target": "report"}]},
        {"edges": [{"source": "missing", "target": "report"}]},
        {"edges": [{"source": "input", "target": "report"}] * 2},
        {"seconds": 14},
        {"approval": "PRIVATE"},
        {"version": 2},
    ],
)
def test_bad_graphs_cannot_be_validated_or_started(client, change):
    req = {"diagram": {**_sequence("report"), **change}}
    for route in ("validate", "review"):
        _post(client, route, req, 400)
    assert client.application.extensions["flow_jobs"].pending is None


def test_target_orders_only_prerequisites_and_rejects_bad_ports(client):
    cyclic = _diagram([_node("a", "report"), _node("b", "report")], [("a", "b"), ("b", "a")])
    assert "cycle" in _post(client, "review", {"diagram": cyclic}, 400)["error"]
    fan_in = _diagram(
        [_node("a", "report"), _node("b", "report")], [("input", "a"), ("input", "b"), ("a", "b")]
    )
    _post(client, "review", {"diagram": fan_in}, 400)
    _post(client, "review", {"diagram": _sequence("branch", "report")}, 400)
    _post(client, "review", {"diagram": _sequence("report"), "target": "absent"}, 400)
    graph = _sequence("report", "states")
    graph["nodes"].reverse()
    ticket = _post(client, "review", {"diagram": graph, "target": "report"})
    assert ticket["steps"] == ["input", "report"] and ticket["quantum"] == 0
    status = _wait(client, _launch(client, ticket))
    assert set(status["nodes"]) == {"input", "report"}
    _post(client, "read", {"id": status["id"], "node": "states"}, 400)


@pytest.mark.parametrize(
    "metric,threshold,port",
    [
        ("count", 1, "yes"),
        ("count", 2, "no"),
        ("atoms", 2, "yes"),
        ("atoms", 3, "no"),
    ],
)
def test_route_whole_ensemble_and_merge_only_populated_inputs(client, metric, threshold, port):
    graph = _diagram(
        [
            _node("branch", metric=metric, threshold=threshold),
            _node("high", "report"),
            _node("low", "report"),
            _node("merge"),
        ],
        [
            ("input", "branch"),
            ("branch", "high", "yes"),
            ("branch", "low", "no"),
            ("high", "merge"),
            ("low", "merge"),
        ],
    )
    status = _run(client, graph)
    active, inactive = ("high", "low") if port == "yes" else ("low", "high")
    assert status["nodes"]["branch"]["port"] == port
    assert status["nodes"][inactive]["state"] == "skipped"
    assert _read(client, status, inactive)["rows"] == []
    assert _read(client, status, "merge")["rows"] == _read(client, status, active)["rows"]
    assert status["nodes"]["merge"]["count"] == 1


def test_real_butane_force_field_ranking_and_content_bound_reuse(client):
    graph = _post(client, "seed", {})["graph"]
    assert graph["symbols"] == ["C"] * 4 + ["H"] * 10
    plan = _sequence(
        _node("embed", count=3),
        "energy",
        "relax",
        _node("filter", count=2, window=1000),
        _node("branch", metric="span", threshold=0),
        graph=graph,
    )
    status = _run(client, plan)
    assert status["nodes"]["embed"]["count"] == 3
    assert status["nodes"]["branch"]["port"] == "yes"
    scores = _read(client, status, "energy")["rows"]
    relaxed = _read(client, status, "relax")["rows"]
    # Independently construct the same topology and evaluate the selected coordinates.
    mol = Chem.AddHs(Chem.MolFromSmiles("CCCC"))
    for initial, row in zip(scores, relaxed, strict=True):
        assert row["energy"] <= initial["energy"] + 1e-6 and row["model"] == "MMFF94"
        conformer = Chem.Conformer(14)
        for i, xyz in enumerate(row["positions"]):
            conformer.SetAtomPosition(i, xyz)
        mol.RemoveAllConformers()
        mol.AddConformer(conformer)
        field = ff.MMFFGetMoleculeForceField(mol, ff.MMFFGetMoleculeProperties(mol))
        assert row["energy"] == pytest.approx(4.184 * field.CalcEnergy(), abs=1e-5)
    selected = _read(client, status, "filter")["rows"]
    assert selected == sorted(relaxed, key=lambda r: r["energy"])[:2]
    assert "positions" not in status["nodes"]["relax"]["values"][0]
    plan["nodes"][2].update(x=820, title="Display only")
    repeated = _run(client, plan)
    assert status["id"] != repeated["id"] and repeated["signature"] != status["signature"]
    assert all(n["state"] == "reused" for n in repeated["nodes"].values())
    assert _read(client, repeated, "relax")["rows"] == relaxed
    _post(client, "read", {"id": status["id"], "node": "input"}, 400)
    plan["nodes"][4]["count"] = 1
    changed = _run(client, plan)
    assert changed["nodes"]["relax"]["state"] == "reused"
    assert (
        changed["nodes"]["filter"]["count"] == 1
        and changed["nodes"]["filter"]["state"] == "complete"
    )
    assert changed["nodes"]["branch"]["state"] == "complete"
    plan["graph"]["positions"][0][0] += 0.01
    fresh = _run(client, plan, target="input")
    assert fresh["nodes"]["input"]["state"] == "complete"


def test_filter_window_merge_deduplication_and_cardinality_guards():
    g = flow.Diagram.model_validate_json(json.dumps(_diagram())).graph

    def evaluate(kind, rows, **kwargs):
        return flow._evaluate(flow.Node.model_validate(_node(kind, **kwargs)), g, rows)

    rows = [
        {"energy": x, "model": "same", "label": str(i)}
        for i, x in enumerate([10.0, 0.5, 0.0, 0.51])
    ]
    assert evaluate("filter", rows, window=0.5, count=4) == ([rows[2], rows[1]], "out")
    assert evaluate("branch", rows, metric="span", threshold=10) == (rows, "yes")
    assert evaluate("branch", rows, metric="span", threshold=10.01) == (rows, "no")
    assert evaluate("merge", [*rows, *rows]) == (rows, "out")
    with pytest.raises(ConfigError, match="48"):
        evaluate("merge", [{"label": str(i)} for i in range(49)])
    with pytest.raises(ConfigError, match="one starting"):
        evaluate("embed", rows)
    for bad in [[{}], [*rows, {"energy": 0.5, "model": "other"}]]:
        with pytest.raises(ConfigError):
            evaluate("filter", bad)


def test_node_failure_blocks_dependents_and_keeps_good_siblings(client, monkeypatch):
    graph = _post(client, "seed", {})["graph"]
    plan = _diagram(
        [_node("embed"), _node("child", "report"), _node("independent", "report")],
        [("input", "embed"), ("embed", "child"), ("input", "independent")],
        graph,
    )
    monkeypatch.setattr(rdDistGeom, "EmbedMultipleConfs", lambda *a, **kw: [])
    result = _run(client, plan, expected="inspect")
    assert result["nodes"]["embed"]["state"] == "failed"
    assert "embed" in result["error"]
    assert result["nodes"]["child"]["state"] == "blocked"
    assert _read(client, result, "independent")["rows"][0]["positions"] == graph["positions"]
    _post(client, "read", {"node": "child", "id": result["id"]}, 400)
    monkeypatch.setattr(
        graph_ops,
        "potential",
        lambda *a: SimpleNamespace(Initialize=lambda: None, Minimize=lambda **kw: 1),
    )
    failed = _run(client, _sequence("relax", graph=graph), expected="inspect")
    assert "converge" in failed["error"]


def test_electronic_evidence_uses_reviewed_worker_and_rechecks_spin(client, monkeypatch):
    calls = []
    contaminated = False

    def solver(command, raw, version, activity):
        spec = json.loads(raw)
        assert spec["multiplicities"] == [3] and spec["symbols"] == ["H", "H"]
        calls.append(version)
        reply = _worker(command, raw, version, activity)
        if version and contaminated:
            reply["rows"][0]["s2"] += 1
        return reply

    monkeypatch.setattr(electronic_jobs, "_command", lambda: ("fixture",))
    monkeypatch.setattr(electronic_jobs, "_worker", solver)
    plan = _sequence(_node("states", spin=3), "filter")
    ticket = _post(client, "review", {"diagram": plan})
    assert ticket["quantum"] == 1 and not calls
    status = _wait(client, _launch(client, ticket))
    row = _read(client, status, "filter")["rows"][0]
    assert row["energy"] == pytest.approx(-1.1 * HARTREE_TO_KJMOL)
    assert row["s2_error"] == 0 and row["source"] and "M=3" in row["model"]
    assert row["positions"] == _H2["positions"] and row["multiplicity"] == 3
    again = _run(client, plan)
    assert again["nodes"]["states"]["state"] == "complete"
    assert calls == [None, "1.0"] * 2
    contaminated = True
    flagged = _run(client, plan, expected="inspect")
    assert flagged["nodes"]["states"]["state"] == "failed"
    assert flagged["nodes"]["filter"]["state"] == "blocked"
    assert "spin" in flagged["error"].lower()
    assert not client.application.extensions["flow_jobs"].worker.running()


def test_cancel_by_active_handle_and_stop_before_dependents(client, monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    evaluate = flow._evaluate

    def slow(*args):
        entered.set()
        assert release.wait(5)
        return evaluate(*args)

    monkeypatch.setattr(flow, "_evaluate", slow)
    body = {"diagram": _sequence("report")}
    handle = _launch(client, _post(client, "review", body))
    try:
        assert entered.wait(5)
        assert _post(client, "status", {})["state"] == "running"
        _post(client, "review", body, 400)
        _post(client, "cancel", {"id": "incorrect", "confirm": True}, 400)
        _post(client, "cancel", {**handle, "confirm": False}, 400)
        _post(client, "cancel", {**handle, "confirm": 1}, 400)
        assert _post(client, "cancel", {**handle, "confirm": True})["stopping"]
    finally:
        release.set()
    result = _wait(client, handle, "stopped")
    assert result["nodes"]["report"]["state"] == "stopped"


def test_ticket_expiry_worker_limits_and_cancellation(client, monkeypatch):
    session = client.application.extensions["flow_jobs"]
    ticket = _post(client, "review", {"diagram": _sequence("report")})
    with monkeypatch.context() as patch:
        future = time.monotonic() + 301
        patch.setattr(flow, "time", SimpleNamespace(monotonic=lambda: future))
        _post(client, "start", {"confirm": True, "approval": ticket["approval"]}, 400)
    graph = flow.Diagram.model_validate_json(json.dumps(_sequence("states")))
    node = graph.nodes[1]
    row = {"positions": graph.graph.positions}
    with pytest.raises(ConfigError, match="eight"):
        session._quantum(node, graph.graph, [row] * 9)
    stopped = []
    session.end = time.monotonic() + 30
    monkeypatch.setattr(session.worker, "review", lambda *a: {"approval": "demo"})
    monkeypatch.setattr(session.worker, "start", lambda *a: {"id": "entry"})
    monkeypatch.setattr(session.worker, "status", lambda key: {"phase": "running"})
    monkeypatch.setattr(session.worker, "cancel", lambda key: stopped.append(key))

    def cancel(_seconds):
        session.stop.set()
        return True

    monkeypatch.setattr(session.stop, "wait", cancel)
    with client.application.app_context(), pytest.raises(ConfigError, match="Stopped"):
        session._quantum(node, graph.graph, [row])
    assert stopped == ["entry"]


def test_board_edits_and_receipt_monitor_never_launch():
    script = """
    (async()=>{
      const b=builder(),calls=[];
      b.page="flow";b.desktopMode=true;b.$nextTick=()=>{};
      b.studioPost=async(path,payload)=>{
        calls.push(path);
        if(path==="flow/seed")return {graph:{symbols:["H","H"],hints:{identity:"PRIVATE"}}};
        if(path==="flow/review")return {approval:"PRIVATE"};
        if(path==="roles/preview")return {nodes:[{step:1,status:"ready",role:"energy"}],
          links:[],issues:[]};
        if(path==="monitor/inspect")return {changed:false,steps:[{engine:"test"}],
          attempts:[{step:1,state:"finished"}],state:"complete",running:false};
        throw Error("Unexpected operation "+path);
      };
      await b.flowOpen();
      const initial=b.flowDraft(),f=b.flow;
      await b.flowReview();
      b.flowAdd("merge");
      const added=f.selected;
      if(f.review)throw Error("Stale approval");
      b.flowPort(initial.nodes[5],"out");b.flowLink(added);
      b.flowPort(initial.nodes[6],"out");b.flowLink(added);
      const parents=f.doc.edges.filter(e=>e.target===added).length;
      b.flowPort(f.doc.nodes.at(-1),"out");b.flowLink("compare");
      const cycle=f.error;
      b.flowUndo();const undone=f.doc.edges.length;
      b.flowUndo(true);const redone=f.doc.edges.length;
      await b.flowStart();
      const draft=b.flowDraft();
      b.flowRestore(draft);
      const restored=[f.review,f.status,b.flowRecords()];
      b.cfg={steps:[{step:1,engine:"test"}]};b.rawEdit=false;b.savedPath="/workflow/input.yaml";
      b.roleName=n=>n;b.dirty=()=>false;
      await b.flowImportBuilder();await b.flowWatch();
      const receipt=b.flowGraph().nodes[0].state;
      b.cfg.steps[0].engine="changed";
      await b.flowWatch();
      console.log(JSON.stringify({calls,parents,cycle,undone,redone,draft,restored,receipt,
        refused:f.error}));
    })();
    """
    result = json.loads(_run_component_in_node(script))
    assert result["calls"] == ["flow/seed", "flow/review", "roles/preview", "monitor/inspect"]
    assert result["parents"] == 2 and result["redone"] == result["undone"] + 1
    assert "cycle" in result["cycle"] and "PRIVATE" not in json.dumps(result)
    assert result["restored"] == [None, None, []]
    assert result["receipt"] == "finished" and "Reimport" in result["refused"]


def test_export_checks_topology_review_checks_reachable_chemistry(client, monkeypatch):
    def unexpected(*args):
        raise AssertionError("A review attempted an electronic calculation")

    monkeypatch.setattr(electronic_jobs, "_worker", unexpected)
    valid = _sequence("report")
    _post(client, "validate", {"diagram": valid, "target": "report"}, 400)
    _post(client, "review", {"diagram": valid, "launch": True}, 400)
    for invalid in [
        _sequence("filter"),
        _sequence(_node("branch", metric="span")),
        _sequence(_node("states", spin=2)),
        _sequence(_node("states", spin=5)),
        _sequence(_node("states", spin=1), graph={**_H2, "charges": [0, 1]}),
        _sequence("energy", graph={**_H2, "bonds": [], "connectivity": "none"}),
        _sequence("relax", graph={**_H2, "multiplicity": 3}),
        _sequence("embed", graph={**_H2, "symbols": ["Fe", "Fe"]}),
    ]:
        _post(client, "validate", {"diagram": invalid})
        _post(client, "review", {"diagram": invalid}, 400)
    broken = _sequence("report", "filter")
    partial = _post(client, "review", {"diagram": broken, "target": "report"})
    assert partial["steps"] == ["input", "report"]
    _post(client, "review", {"diagram": broken}, 400)
    _post(client, "start", {"approval": partial["approval"], "confirm": True}, 400)
    assert _post(client, "status", {})["state"] == "idle"


@pytest.mark.parametrize("settings", [{"spin": 3}, {"basis": "def2-SVP"}, {"method": "PBE"}])
def test_incompatible_energy_models_are_displayable_but_not_rankable(client, settings):
    plan = _diagram(
        [
            _node("left", "states"),
            _node("right", "states", **settings),
            _node("merge"),
            _node("filter"),
        ],
        [
            ("input", "left"),
            ("input", "right"),
            ("left", "merge"),
            ("right", "merge"),
            ("merge", "filter"),
        ],
    )
    show = _post(client, "review", {"diagram": plan, "target": "merge"})
    assert show["steps"] == ["input", "left", "right", "merge"] and show["quantum"] == 2
    _post(client, "review", {"diagram": plan}, 400)
    plan["nodes"][-1] = _node("filter", "branch", metric="span")
    _post(client, "review", {"diagram": plan}, 400)
    plan["nodes"][-1] = _node("filter", "report")
    assert _post(client, "review", {"diagram": plan})["quantum"] == 2


def test_cache_evicts_oldest_and_inactive_electronic_branches_do_not_launch(client, monkeypatch):
    def unexpected(*args):
        raise AssertionError("A skipped electronic branch tried to launch")

    monkeypatch.setattr(electronic_jobs, "_worker", unexpected)
    session = client.application.extensions["flow_jobs"]
    session.cache.update((str(i), {}) for i in range(48))
    plan = _diagram(
        [_node("branch", threshold=2), _node("states"), _node("report")],
        [("input", "branch"), ("branch", "states", "yes"), ("branch", "report", "no")],
    )
    status = _run(client, plan)
    assert status["nodes"]["states"]["state"] == "skipped"
    assert status["nodes"]["report"]["state"] == "complete"
    assert len(session.cache) == 48 and "0" not in session.cache and "47" in session.cache


@pytest.mark.parametrize("failure,phase", [(RuntimeError, "inspect"), (LookupError, "failed")])
def test_worker_errors_do_not_expose_traceback_or_paths(client, monkeypatch, failure, phase):
    def reject(*args):
        raise failure("PRIVATE")

    monkeypatch.setattr(flow, "_evaluate", reject)
    report = _run(client, _sequence("report"), expected=phase)
    assert report["error"] and "PRIVATE" not in report["error"]


def test_open_in_builder_preserves_the_calculated_multiplicity():
    result = json.loads(
        _run_component_in_node("""
        (async()=>{
          const b=builder(),f=b.flow;
          const original={symbols:["H","H"],positions:[[0,0,0],[0,0,2]],multiplicity:1};
          const changed=[[0,0,0],[0,0,2.1]];
          f.doc={graph:original,nodes:[{id:"spin",kind:"states",title:"Triplet"}]};
          f.selected="spin";
          f.detail={rows:[{positions:changed,multiplicity:3}]};
          b.elRunning=()=>false;
          let saved=null,route=null;
          b.studioPost=async(k,p)=>{route=k;return {graph:p.graph};};
          b.studioCommit=graph=>{saved=graph;};
          b.showPage=async key=>{b.page=key;};
          window.confirm=()=>true;
          await b.flowUse();
          console.log(JSON.stringify({saved,route,original,page:b.page}));
        })();
    """)
    )
    assert result["route"] == "sketch/edit" and result["page"] == "sketch"
    assert result["saved"]["multiplicity"] == 3 and result["saved"]["positions"][1][2] == 2.1
    assert result["original"]["multiplicity"] == 1


@pytest.mark.parametrize("supports_timeout", [True, False])
def test_embedding_parameter_compatibility(client, monkeypatch, supports_timeout):
    seed = _post(client, "seed", {})["graph"]
    diagram = flow.Diagram.model_validate_json(json.dumps(_sequence("embed", graph=seed)))
    params = SimpleNamespace()
    if supports_timeout:
        params.timeout = 0
    monkeypatch.setattr(rdDistGeom, "ETKDGv3", lambda: params)
    monkeypatch.setattr(rdDistGeom, "EmbedMultipleConfs", lambda *a, **kw: [])
    with pytest.raises(ConfigError, match="embedded"):
        flow._evaluate(diagram.nodes[1], diagram.graph, [{"positions": seed["positions"]}])
    assert params.randomSeed == 713 and params.maxIterations == 12 and params.numThreads == 1
    assert getattr(params, "timeout", None) == (12 if supports_timeout else None)


def test_failed_thread_start_consumes_ticket_and_allows_clean_shutdown(client, monkeypatch):
    session = client.application.extensions["flow_jobs"]
    review = _post(client, "review", {"diagram": _sequence("report")})

    def fail_to_start(_thread):
        raise RuntimeError("PRIVATE")

    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", fail_to_start)
        _post(client, "start", {"approval": review["approval"], "confirm": True}, 400)
    assert session.thread is None and not session.running()
    assert _post(client, "status", {})["state"] == "failed"
    _post(client, "start", {"approval": review["approval"], "confirm": True}, 400)
    session.close()
