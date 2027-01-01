"""Run the molecular-design controls with deterministic, offline desktop replies."""

from __future__ import annotations

import json

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolTransforms as mt
from test_gui_assets import _run_component_in_node

_BASE = """
    const b=builder(),m=b.ms,d=b.ds,calls=[],ids=[0,1,2,3];
    b.page="sketch"; b.desktopMode=true;
    const graph={symbols:["C","C","C","C","H"],connectivity:"explicit",
        charges:[0,0,0,0,0],isotopes:[0,0,0,0,0],bonds:[[0,1,1],[1,2,1],[2,3,1],[0,4,1]],
        positions:[[0,1,0],[0,0,0],[1,0,0],[1,0,1],[0,2,0]]};
    const product={...graph,symbols:["C","C","C","C","F"]};
    const pose={graph:product,approval:"ok",placement:{mapping:[0,1,2,3,null],
        site:0,anchor:4,added:[4]}};
    const deferred=()=>{
        let resolve,reject;
        const promise=new Promise((r,e)=>{resolve=r;reject=e});
        return {promise,resolve,reject};
    };
    let task,reply=()=>null;
    global.setTimeout=cb=>{task=cb;return 1}; global.clearTimeout=()=>{};
    b.studioPost=async(url,data)=>{calls.push([url,data]);return reply(url,data)};
    b.studioCommit(graph,{report:{graph,approval:"checked"}});
    d.fragments=[{id:"fluoro",name:"Fluoro"}];d.fragment="fluoro";
    const chain=()=>{b.studioTool("torsion");b.torsionSelect(ids)};
    const scan={mode:"rigid",method:"MMFF94",approval:"scan",step:60,atoms:ids,
        points:[0,60,120,180,240,300].map(a=>({angle:a,actual:a,energy:Math.abs(a-180),
            relative:Math.abs(a-180),positions:poseAt(graph,ids,a)}))};
    const send=x=>console.log(JSON.stringify(x));
"""


def _run(body: str) -> dict:
    result = json.loads(_run_component_in_node("(async()=>{\n" + _BASE + body + "\n})();"))
    assert isinstance(result, dict)
    return result


def test_probe_values_signed_torsion_and_rigid_rotation():
    r = _run("""
        const p=graph.positions;
        const moved=poseAt(graph,ids,270);
        const ring={...graph,bonds:[...graph.bonds,[3,0,1]]};
        send({distance:b.probeRead([0,3]),angle:b.probeRead([0,1,2]),start:b.probeRead(ids),
          end:probeValue(moved,ids),moved,flat:probeValue([p[0],p[1],[0,-1,0],p[3]],ids),
          ring:poseAt(ring,ids,0),choices:bondTargets(graph)});
    """)
    assert r["distance"]["value"] == pytest.approx(3**0.5)
    assert r["angle"]["value"] == 90 and r["start"]["value"] == 90
    assert r["end"]["value"] == pytest.approx(-90)
    assert r["moved"][:3] == [[0, 1, 0], [0, 0, 0], [1, 0, 0]] and r["moved"][4] == [0, 2, 0]
    assert r["moved"][3] == pytest.approx([1, 0, -1])
    assert r["flat"]["value"] is None and r["ring"] is None
    assert r["choices"][0] == [0, 1, 2, 3]


def test_fragment_preview_stays_separate_and_pins_follow_undo_redo():
    r = _run("""
        for(const pair of [[0,4],[0,3],[0,3]]){b.probeSelect(pair);b.probePin()}
        b.studioTool("fragment");d.site=4;reply=()=>pose;await b.fragmentPose();
        const preview=[b.designView().symbols[4],m.g.symbols[4],b.probeList(product)];
        b.fragmentCommit();
        const applied=[m.g.symbols[4],d.pins,m.selection];
        b.studioUndo();const original=[m.g.symbols[4],d.pins];
        b.studioUndo(true);send({preview,applied,original,redo:[m.g.symbols[4],d.pins],calls});
    """)
    assert r["preview"] == ["F", "H", []]
    assert r["applied"] == ["F", [[0, 3]], [4]]
    assert r["original"] == ["H", [[0, 4], [0, 3]]]
    assert r["redo"] == ["F", [[0, 3]]]
    assert len(r["calls"]) == 1 and r["calls"][0][0] == "fragments/preview"


def test_obsolete_placement_cannot_replace_an_edit_or_show_late_error():
    r = _run("""
        const old=deferred(),current=deferred();
        b.studioTool("fragment");d.site=4;reply=()=>old.promise;
        const first=b.fragmentPose();reply=()=>current.promise;const second=b.fragmentPose();
        b.studioNew();old.reject(new Error("outdated"));current.resolve(pose);
        await Promise.all([first,second]);b.fragmentCommit();
        send({atoms:m.g.symbols,waiting:d.waiting,placement:d.placement,error:d.error});
    """)
    assert r == {"atoms": [], "waiting": False, "placement": None, "error": ""}


def test_late_point_and_scan_after_change_are_discarded():
    r = _run("""
        chain();const first=deferred(),second=deferred();
        reply=()=>first.promise;b.torsionAngle(120);const point=task();
        reply=()=>second.promise;const sweep=b.torsionScan();
        first.resolve(scan.points[2]);await point;
        const before=[d.point,d.points,d.energy];b.studioNew();
        second.resolve(scan);await sweep;await b.saveScan();
        send({before,after:[d.scan,d.points,d.energy],busy:d.busy,urls:calls.map(x=>x[0])});
    """)
    assert r["before"] == r["after"] == [None, None, None] and not r["busy"]
    assert r["urls"] == ["torsion/point", "torsion/scan"]


def test_scan_minimum_curve_selection_and_apply_preserve_graph():
    r = _run("""
        chain();d.step=60;reply=()=>scan;await b.torsionScan();
        const initial=[d.point,d.angle,b.designView().positions[3],m.g.positions[3]];
        b.curvePick({clientX:310,currentTarget:{getBoundingClientRect:()=>({left:10,width:360})}});
        const picked=d.angle;b.torsionApply();
        const changed=[m.g.positions[3],m.g.bonds,m.selection,d.scan];
        b.studioUndo();send({initial,picked,changed,restored:m.g.positions[3]});
    """)
    assert r["initial"][:2] == [3, 180] and r["initial"][2] == pytest.approx([1, -1, 0])
    assert r["picked"] == 300 and r["changed"][0] == pytest.approx([1, 0.5, -(3**0.5) / 2])
    assert len(r["changed"][1]) == 4 and r["changed"][2:] == [[0, 1, 2, 3], None]
    assert r["restored"] == r["initial"][3] == [1, 0, 1]


def test_refinement_requires_matching_single_use_review():
    r = _run("""
        chain();d.step=60;const worker=deferred();
        reply=url=>url==="torsion/scan"?scan:url.endsWith("/review")?{approval:"once"}:worker.promise;
        await b.torsionScan();await b.refineScan(true);await b.refineScan(false);
        d.spin=3;await b.refineScan(true);await b.refineScan(false);
        const running=b.refineScan(true);await b.refineScan(true);
        worker.resolve({...scan,mode:"quantum"});await running;await b.refineScan(true);
        send({calls,base:d.baseScan.mode,active:d.scan.mode,busy:d.busy,review:d.review});
    """)
    assert not r["busy"] and r["review"] is None
    assert (r["base"], r["active"]) == ("rigid", "quantum")
    assert [path for path, _ in r["calls"]] == [
        "torsion/scan",
        "scan-quantum/review",
        "scan-quantum/review",
        "scan-quantum/run",
    ]
    reviewed = r["calls"][2][1]
    assert reviewed["multiplicity"] == 3 and reviewed["scan"]["approval"] == "scan"
    assert r["calls"][3][1] == {**reviewed, "approval": "once", "confirm": True}


def test_client_coordinates_follow_native_signed_angles_in_both_directions():
    data = _run("""
        const cases=[];
        for(const path of [ids,[...ids].reverse()]){
          for(const angle of [0,23.5,90,180,251,359.95]){
            cases.push({path,angle,positions:poseAt(graph,path,angle)});
          }
        }
        send({graph,cases});
    """)
    graph = data["graph"]
    m = Chem.RWMol()
    for symbol in graph["symbols"]:
        m.AddAtom(Chem.Atom(symbol))
    for i, j, _ in graph["bonds"]:
        m.AddBond(i, j, Chem.BondType.SINGLE)
    Chem.SanitizeMol(m)
    source = Chem.Conformer(len(graph["symbols"]))
    for i, p in enumerate(graph["positions"]):
        source.SetAtomPosition(i, p)
    m.AddConformer(source)
    for case in data["cases"]:
        copy = Chem.Mol(m)
        a, b, c, d = case["path"]
        mt.SetDihedralDeg(copy.GetConformer(), a, b, c, d, case["angle"])
        np.testing.assert_allclose(
            case["positions"], copy.GetConformer().GetPositions(), rtol=0, atol=1e-11
        )
