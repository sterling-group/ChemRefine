"""Exercise the real studio component and projection with offline, deferred transports."""

from __future__ import annotations

import json

from test_gui_assets import _run_component_in_node

_APP = """
    const b=builder(), m=b.ms, f=b.fo, calls=[];
    b.page="sketch"; b.desktopMode=true;
    const deferred=()=>{
        let resolve;
        const promise=new Promise(done=>{resolve=done});
        return {promise,resolve};
    };
    const graph={symbols:["H","H"],charges:[0,0],isotopes:[0,0],
        positions:[[0,0,0],[0.74,0,0]],bonds:[[0,1,1]],connectivity:"explicit"};
    const report={graph,approval:"checked",formula:"H2",charge:0,implicit_h:0};
    const calc={method:"PBE",basis:"def2-SVP",table:"table"};
    const levels=[{index:1,occupation:2},{index:2,occupation:0}];
    const analysis={approval:"figure",result:{title:"H2",source_sha256:"sample",window:4,
        channels:[{spin:"restricted",gap_ev:4,levels,homo:levels[0],count:2}]}};
    let allow=false, reply=()=>null;
    window.confirm=()=>allow;
    // Flush the real debounced inspector deterministically.
    let inspect=null;
    global.setTimeout=cb=>{inspect=cb;return 1;};
    global.clearTimeout=()=>{inspect=null;};
    b.api=async(method,url,data)=>{ calls.push([url,data]); return reply(url,data); };
    const send=out=>console.log(JSON.stringify(out));
"""


def _run(body: str) -> dict:
    """Leave network, filesystem and electronic structure engines out of the controls tests."""
    result = json.loads(_run_component_in_node("(async()=>{\n" + _APP + body + "\n})();"))
    assert isinstance(result, dict)
    return result


def test_measure_delete_renumber_shortcuts_and_branching_history():
    r = _run("""
        const key=(key,more={})=>b.studioKeys({key,preventDefault(){},...more});
        b.studioNew(); b.studioAdd([0,0,0]); b.studioAdd([1,0,0],0);
        m.element="O"; b.studioAdd([1,1,0],1); b.studioChange("charge",-1);
        m.order=2; b.studioJoin(2,1); b.studioJoin(1,1);
        b.studioTool("measure"); b.studioPick(0); b.studioPick(1);
        const length=b.studioMeasure(); b.studioPick(2); const angle=b.studioMeasure();
        key("Escape"); b.studioPick(0); key("Backspace");
        const erased=m.g; key("z",{metaKey:true}); const restored=m.g;
        key("z",{ctrlKey:true,shiftKey:true}); const redone=m.g;
        b.studioUndo(); b.studioOrder(1,1); b.studioUndo(true);
        send({length,angle,erased,restored,redone,branch:m.g,redo:m.canRedo,calls});
    """)
    assert r["length"] == "1.0000 Å" and r["angle"] == "90.00°"
    assert r["erased"] == r["redone"]
    assert r["erased"]["symbols"] == ["C", "O"] and r["erased"]["charges"] == [0, -1]
    assert r["erased"]["bonds"] == [[0, 1, 2]]
    assert r["restored"]["bonds"] == [[0, 1, 1], [1, 2, 2]]
    assert r["branch"]["bonds"][1] == [1, 2, 1] and not r["redo"] and not r["calls"]


def test_project_draw_cancel_and_move_in_depth():
    r = _run("""
        const colors=[];
        const gradient=()=>({addColorStop(_,color){colors.push(color)}});
        const ctx=new Proxy({createLinearGradient:gradient,createRadialGradient:gradient},
            {get:(object,key)=>object[key]??(()=>{})});
        const canvas={getContext:()=>ctx,setPointerCapture(){},focus(){},
            getBoundingClientRect:()=>({width:480,height:320,left:10,top:20})};
        b.$refs={studioSketch:canvas};
        const point=(x=250,y=180,type="pointerup")=>({currentTarget:canvas,button:0,
            clientX:x,clientY:y,type,isPrimary:true,pointerId:1,shiftKey:true});
        b.studioNew(); b.studioDown(point()); b.studioUp(point());
        m.element="O"; b.studioDown(point()); b.studioMove(point(352)); b.studioUp(point(352));
        const drawn=m.g; b.studioTool("move");
        b.studioDown(point()); b.studioMove(point(250,145));
        b.studioUp(point(250,145,"pointercancel")); const cancelled=m.g;
        b.studioDown(point()); b.studioMove(point(250,145)); b.studioUp(point(250,145));
        const moved=m.g; b.studioUndo();
        send({drawn,cancelled,moved,restored:m.g,painted:colors.length,
            invalid:colors.filter(color=>/NaN|Infinity/.test(color)).slice(0,1)});
    """)
    assert r["drawn"]["symbols"] == ["C", "O"] and r["drawn"]["bonds"] == [[0, 1, 1]]
    assert r["drawn"] == r["cancelled"] == r["restored"]
    assert r["moved"]["positions"][0][:2] == [0, 0]
    assert r["moved"]["positions"][0][2] != 0
    assert r["painted"] and not r["invalid"]


def test_connectivity_approval_and_export_follow_the_current_graph():
    r = _run("""
        const old=deferred(); reply=()=>old.promise;
        b.studioCommit({...graph,bonds:[],connectivity:"none"});
        const pending=inspect(); b.studioJoin(0,1);
        old.resolve(report); await pending; await b.studioSave();
        b.studioVerify(); const denied=[m.g.connectivity,m.report];
        allow=true; b.studioVerify();
        reply=()=>({...report,graph:{...graph,hints:{identity:"signed"}}});
        await inspect();
        reply=()=>({path:"/private",files:["molecule.xyz"]}); await b.studioSave();
        b.studioPick(1); b.studioChange(0,0.8); await b.studioSave();
        send({calls,denied,approval:m.report?.approval??null});
    """)
    assert r["denied"] == ["inferred", None] and r["approval"] is None
    assert [url for url, _ in r["calls"]] == ["/api/sketch/edit"] * 2 + ["/api/sketch/export"]
    inspected, saved = r["calls"][1][1], r["calls"][2][1]
    assert inspected["action"] == "inspect" and inspected["graph"]["connectivity"] == "explicit"
    assert saved["confirm"] and saved["approval"] == "checked"
    assert saved["graph"] == {**inspected["graph"], "hints": {"identity": "signed"}}


def test_opening_the_studio_reads_the_reference_without_starting_a_solver():
    r = _run("""
        reply=url=>url.endsWith("/reference")?{graph,result:calc}:
            url.endsWith("/edit")?report:analysis;
        await b.studioExample(); b.openWorkbench(); await inspect();
        b.frontierPin(); b.frontierPin();
        const first=[f.source,b.frontierChoice().index,b.frontierRows().map(v=>v.index)];
        b.studioAdd([0,2,0]); await b.frontierSave();
        send({first,pins:f.pins,result:f.result,calls:calls.map(c=>c[0])});
    """)
    assert r["calls"] == ["/api/reference", "/api/frontier/analyze", "/api/sketch/edit"]
    assert r["first"] == ["example", 1, [2, 1]]
    assert len(r["pins"]) == 1 and r["pins"][0]["gap"] == 4 and r["result"] is None


def test_editing_input_discards_inflight_analysis_and_stale_figure_approval():
    r = _run("""
        const old=deferred(); reply=()=>old.promise;
        const first=b.frontierAnalyze("old","Old","ha","import");
        f.text="replacement"; b.frontierInput();
        old.resolve(analysis); await first; await b.frontierSave();
        send({text:f.text,result:f.result,approval:f.approval,busy:f.busy,calls});
    """)
    assert r["text"] == "replacement" and r["result"] is None
    assert not r["approval"] and not r["busy"]
    assert [url for url, _ in r["calls"]] == ["/api/frontier/analyze"]


def test_local_solver_requires_a_matching_single_use_review():
    r = _run("""
        const late=deferred(), run=deferred(); reply=()=>late.promise;
        b.studioCommit(graph,{report:{...report,implicit_h:1}}); await b.frontierRun(false);
        b.studioCommit(graph,{report}); await b.frontierRun(true);
        const inFlight=b.frontierRun(false);
        b.studioPick(1); b.studioChange(0,0.9);
        late.resolve({approval:"old"}); await inFlight;
        const stale=f.review;
        b.studioCommit(graph,{report});
        reply=url=>url.endsWith("/review")?{approval:"fresh"}:
            url.endsWith("/run")?run.promise:analysis;
        await b.frontierRun(false); f.multiplicity=3; await b.frontierRun(true);
        const invalidated=!f.review;
        await b.frontierRun(false);
        const task=b.frontierRun(true); await b.frontierRun(true);
        run.resolve(calc); await task; await b.frontierRun(true);
        send({stale,invalidated,calls,busy:f.busy,source:f.source});
    """)
    assert r["stale"] is None and r["invalidated"] and not r["busy"]
    assert r["source"] == "local"
    assert [url for url, _ in r["calls"]] == [
        "/api/orbital-run/review",
        "/api/orbital-run/review",
        "/api/orbital-run/review",
        "/api/orbital-run/run",
        "/api/frontier/analyze",
    ]
    spec = r["calls"][2][1]
    assert spec["multiplicity"] == 3 and spec["positions"][1][0] == 0.74
    assert r["calls"][3][1] == {**spec, "approval": "fresh", "confirm": True}


def test_older_file_read_and_failed_transform_cannot_replace_the_edit():
    r = _run("""
        const pending=deferred();
        const file=b.studioFile({name:"old.xyz",size:42,text:()=>pending.promise});
        b.studioCommit(graph,{report}); pending.resolve("old body"); await file;
        const clean=deferred(); reply=()=>clean.promise;
        const inFlight=b.studioTransform("clean");
        await b.studioTransform("generate"); b.studioErase(0);
        clean.resolve(null); await inFlight;
        send({graph:m.g,err:m.error,busy:m.busy,calls});
    """)
    assert len(r["calls"]) == 1 and r["calls"][0][0] == "/api/sketch/edit"
    assert r["calls"][0][1] == {"action": "clean", "graph": r["graph"]}
    assert r["graph"]["positions"] == [[0, 0, 0], [0.74, 0, 0]] and r["err"] and not r["busy"]


def test_superseded_analysis_and_grid_do_not_take_over_newer_work():
    r = _run("""
        const first=deferred(), grid=deferred(), opened=[];
        b.visualLinked=async(...args)=>opened.push(args);
        reply=(url,payload)=>url.endsWith("/reference")?grid.promise:
            payload.title==="Older"?first.promise:analysis;
        const old=b.frontierAnalyze("old","Older","ev","import");
        await b.frontierAnalyze("table","H2","ha","example",calc);
        first.resolve({...analysis,approval:"obsolete"}); await old;
        const surface=b.frontierCube("homo");
        b.page="home"; grid.resolve({cube:"late"}); await surface;
        send({approved:f.approval,source:f.source,opened,busy:f.busy,calls});
    """)
    assert r["approved"] == "figure" and r["source"] == "example"
    assert not r["opened"] and not r["busy"]
    assert r["calls"][-1] == ["/api/reference", {"role": "homo"}]


def test_fragment_length_edit_preserves_internal_vectors_and_refuses_rings():
    r = _run("""
       const chain={symbols:["C","C","O"],charges:[0,0,0],isotopes:[0,0,0],
         positions:[[0,0,0],[1,0,0],[1,1,0]],bonds:[[0,1,1],[1,2,1]],connectivity:"explicit"};
       b.studioCommit(chain,{bond:0});
       b.studioLength("1.51");
       const stretched=m.g.positions;
       b.studioUndo();
       const restored=m.g.positions;
       b.studioCommit({...chain,bonds:[...chain.bonds,[2,0,1]]},{bond:1});
       b.studioLength("2");
       send({stretched,restored,ring:m.g.positions,fragment:b.studioFragment()});
    """)
    assert r["stretched"] == [[0, 0, 0], [1.51, 0, 0], [1.51, 1, 0]]
    assert r["restored"] == r["ring"] == [[0, 0, 0], [1, 0, 0], [1, 1, 0]]
    assert not r["fragment"]
