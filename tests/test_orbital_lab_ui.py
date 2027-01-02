"""Selection identity, asynchronous field ownership and explicit calculation intent."""

from __future__ import annotations

import json

from test_gui_assets import _run_component_in_node

_SCRIPT = """
 const b=builder(), l=b.lab;
 b.page="orbital-lab";
 b.desktopMode=true;
 b.$nextTick=async()=>{};
 const send=result=>console.log(JSON.stringify(result));
 const levels=[{index:0,energy_ev:-6,energy_ha:-.22,occupation:1,role:"homo"},
               {index:1,energy_ev:-6,energy_ha:-.22,occupation:1,role:"homo"},
               {index:2,energy_ev:2,energy_ha:.074,occupation:0,role:"lumo"}];
 const channel={levels,spin:"beta",gap_ha:.294,gap_ev:8,homo:levels[1],lumo:levels[2]};
 l.levels={channels:[channel]};
"""


def run(text):
    return json.loads(_run_component_in_node("(async()=>{" + _SCRIPT + text + "})();"))


def test_energy_ladder_keeps_degenerate_orbitals_distinct_and_scoped():
    result = run("""
        l.source="frontier";l.index=1;
        const rows=b.labRows(), gap=b.labGap();
        l.unit="Ha";
        const seen=[];
        b.labField=(key,caption)=>seen.push([key,caption]);
        b.labPick(levels[1]);b.labPick(levels[0]);b.labJump(1);b.labJump(1);
        send({rows,gap,ha:b.labGap(),seen});
    """)
    assert result["gap"] == "8.000 eV" and result["ha"] == "0.29400 Ha"
    rows = result["rows"]
    assert [r["index"] for r in rows] == [2, 1, 0]
    assert rows[0]["y"] < rows[1]["y"] == rows[2]["y"]
    assert rows[1]["target"] != rows[2]["target"] and rows[2]["arrow"] == "↓"
    assert [key for key, _ in result["seen"]] == ["homo", "", "homo", "lumo"]


def test_pending_field_cannot_overwrite_a_new_selection():
    result = run("""
        b.page="home";
        l.source="example";
        l.series={token:"result",available:["beta-1","beta-2"]};
        const queue=[];
        b.studioPost=async(route,body)=>new Promise(resolve=>queue.push([body,resolve]));
        const older=b.labPick(levels[1]), newer=b.labPick(levels[2]);
        const grid=key=>({receipt:JSON.stringify({kind:"orbital",field:key,shape:[2,2,2],
                      level:.02,maximum:1,minimum:-1}),approval:"local",data:"AAAAAw=="});
        queue[1][1](grid("beta-2"));await newer;
        queue[0][1](grid("beta-1"));await older;
        const selected=[l.field.info.field,l.fieldKey,l.index];
        await b.labPick(levels[0]);
        send({selected,missing:l.field.error,empty:l.field.info===null,pending:l.field.busy,
              requested:queue.map(([r])=>r.key)});
    """)
    assert result["selected"] == ["beta-2", "beta-2", 2]
    assert result["empty"] and result["missing"] and not result["pending"]
    assert result["requested"] == ["beta-1", "beta-2"]


def test_local_calculation_requires_unchanged_review_and_confirmation():
    result = run("""
        b.frontierCanRun=()=>true;
        b.frontierSpec=()=>({charge:0,positions:[[0,0,0]]});
        const calls=[];
        b.studioPost=async(route,body)=>{
          calls.push([route,body.confirm||false]);
          return {approval:"private"};
        };
        await b.labCalculate(true);
        await b.labCalculate(false);
        l.grid=64;
        await b.labCalculate(true);
        const stale=b.labReviewed();
        await b.labCalculate(false);
        window.confirm=()=>false;
        await b.labCalculate(true);
        l.matrix="private";l.field.folder="private";
        const prefs=b.orbitalLabDraft();
        b.orbitalLabRestore({...prefs,depth:-1,method:"untrusted",review:true});
        send({stale,calls,prefs,revised:l.review,depth:l.depth,method:l.method});
    """)
    assert result["calls"] == [["orbital-lab/review", False]] * 2
    assert not result["stale"] and not result["revised"]
    assert "private" not in json.dumps(result["prefs"]) and result["prefs"]["grid"] == 64
    assert result["depth"] == 3 and result["method"] == "HF"


def test_imported_transition_never_inherits_molecular_fields():
    result = run("""
        l.source="local";l.series={token:"secret"};l.fieldKey="density";
        b.studioPost=async()=>({matrix:[[1,0],[0,1]],pairs:[{hole:[1,0],particle:[0,-1],weight:.5}],norm:1});
        await b.labMatrix();
        const sides=["hole","particle"].map(k=>b.labVector(k));
        send({sides,source:l.source,key:l.fieldKey,series:l.series,levels:l.levels});
    """)
    assert result["source"] == "matrix" and result["key"] == ""
    assert not result["series"] and not result["levels"]
    assert [side[0]["mo"] for side in result["sides"]] == ["O1", "V2"]
