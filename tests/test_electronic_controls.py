"""Drive the desktop's real state controls against deferred, offline worker replies."""

from __future__ import annotations

import json

from test_gui_assets import _run_component_in_node

_APP = """
    const b=builder(),e=b.es,m=b.ms,calls=[];
    b.page="sketch";b.desktopMode=true;m.tool="electronic";
    b.chemistry.elements={H:[1],Fe:[26],O:[8]};
    const graph={symbols:["H","H"],charges:[0,0],isotopes:[0,0],connectivity:"explicit",
        positions:[[0,0,0],[1,0,0]],bonds:[[0,1,1]]};
    const report={graph,approval:"snapshot",implicit_h:0,formula:"H2"};
    const fixed={...graph,positions:[[0,0,0],[.75,0,0]],multiplicity:1};
    const running={phase:"running",id:"one"},done={...running,phase:"complete"};
    const row={converged:true,populations:[-.2,.4],pattern:[],multiplicity:1,
        positions:fixed.positions,trajectory:[{positions:graph.positions,energy:-1,fmax:.1},
                                            {positions:fixed.positions,energy:-2,fmax:.01}]};
    const result={id:"one",settings:{method:"HF",basis:"STO-3G"},
        rows:[{...row,converged:false,multiplicity:3},row],
        analysis:{ranking:[{row:0,eligible:false},{row:1,eligible:true}]},
        source:{formula:"H2",graph,layout:null,spec:{mode:"states",centers:[]}}};
    const deferred=()=>{let resolve,reject;
        const promise=new Promise((y,n)=>{resolve=y;reject=n}); return {promise,resolve,reject}};
    let tick,play,accept=false,prompt="",reply=()=>result;
    window.confirm=s=>{prompt=s;return accept};
    global.setTimeout=cb=>tick=cb;global.clearTimeout=id=>{if(id===tick)tick=null};
    global.setInterval=cb=>{play=cb;return 1};global.clearInterval=()=>{play=null};
    b.studioPost=async(path,data)=>{const name=path.split('/').pop();
        calls.push([name,JSON.parse(JSON.stringify(data))]);return reply(name,data)};
    b.studioCommit(graph,{report});
    const send=x=>console.log(JSON.stringify(x));
"""


def _run(body: str) -> dict:
    value = json.loads(_run_component_in_node("(async()=>{\n" + _APP + body + "\n})();"))
    assert isinstance(value, dict)
    return value


def test_spin_parity_freezing_and_declared_metal_states():
    r = _run("""
        const even=[b.elElectronCount(),b.elChoices(),e.mult];
        b.elPick(0);b.elPick(1);const frozen=b.elReady();b.elPick(1);
        const fixedAtom=b.elSpec().frozen;
        b.elMode('search');const vertical=b.elSpec();b.elToggle(3);
        const one=b.elReady();e.relax=true;const perState=b.elSpec();
        b.studioCommit({...graph,symbols:["Fe","Fe"],charges:[2,3]},{report});
        const unset=[e.mult,b.elChoices(),e.centers.map(c=>c.atom)];
        b.elMode('exchange');const invalid=b.elReady();
        e.centers[0].twice=4;e.centers[1].twice=5;
        send({even,fixedAtom,vertical,perState,one,frozen,unset,invalid,ex:b.elSpec(),calls});
    """)
    assert r["even"] == [2, [1, 3], 1]
    assert not r["frozen"] and r["fixedAtom"] == [0]
    assert r["vertical"]["multiplicities"] == [1, 3] and not r["vertical"]["frozen"]
    assert not r["one"] and r["perState"]["relax"] and r["perState"]["frozen"] == [0]
    assert r["unset"] == ["", list(range(2, 21, 2)), [0, 1]]
    assert not r["invalid"] and r["ex"]["spins"] == [4, 5] and not r["ex"]["relax"]
    assert not r["ex"]["multiplicities"] and not r["calls"]


def test_review_is_exact_and_cannot_be_replayed_during_launch():
    r = _run("""
        const check=deferred(),launch=deferred();reply=()=>check.promise;
        const stale=b.elReview();await b.elReview();e.limit=50;
        check.resolve({approval:"obsolete"});await stale;const first=e.review;
        reply=()=>({approval:"old"});await b.elReview();e.method="HF";await b.elRun();
        const refused=e.error;reply=()=>({approval:"fresh"});await b.elReview();
        reply=()=>launch.promise;const start=b.elRun();await b.elRun();await b.elReview();
        launch.resolve(running);await start;await b.elRun();
        send({first,refused,calls,running:b.elRunning(),review:e.review,working:e.working});
    """)
    assert not r["first"] and r["refused"] and r["running"] and not r["review"]
    assert not r["working"]
    assert [name for name, _ in r["calls"]] == ["review", "review", "review", "start"]
    assert r["calls"][-1][1] == {**r["calls"][-2][1], "approval": "fresh", "confirm": True}


def test_changed_structure_can_read_history_without_applying_stale_geometry():
    r = _run("""
        reply=name=>({review:{approval:"one"},start:running,status:done,recent:{jobs:[done]},
            results:result})[name];
        await b.elReview();await b.elRun();
        b.studioCommit(fixed,{report:{...report,graph:fixed}});await tick();
        const old=e.result;await b.elResults("one");await b.elUse();await b.elUse(true);
        send({old,history:e.history,same:b.elSame(),display:b.elShowing(),
            view:b.designView().positions,source:e.result.id,calls});
    """)
    assert r["old"] is None and r["source"] == "one" and r["history"][0]["phase"] == "complete"
    assert not r["same"] and not r["display"] and r["view"][1][0] == 0.75
    assert [n for n, _ in r["calls"]] == ["review", "start", "status", "recent", "results"]


def test_reviewed_results_animate_without_mutation_and_accept_only_after_contact_check():
    r = _run("""
        b.ds.pins=[[0,1]];await b.elResults("one");
        const selected=e.selected;const final=b.designView().positions;
        b.elPlay();const initial=b.designView().positions,hidden=b.elScene().spinMap;
        play();play();const preview=b.elScene().spinMap,untouched=m.g.positions;
        b.elChangeRow(0);await b.elUse();b.elChangeRow(1);
        reply=()=>({report:{...report,graph:fixed},changed_contacts:[[0,1]]});
        await b.elUse();const denied=m.rev;accept=true;await b.elUse();
        const applied=[m.g.positions,e.applied,m.tool,b.ds.pins];b.studioUndo();
        send({selected,initial,final,preview,hidden,untouched,denied,prompt,applied,
            restored:m.g.positions,calls});
    """)
    assert r["selected"] == 1 and r["hidden"] is None and r["preview"] == [-0.2, 0.4]
    assert r["initial"] == r["untouched"] == r["restored"] == [[0, 0, 0], [1, 0, 0]]
    assert r["denied"] == 1 and "25%" in r["prompt"]
    assert r["applied"][0] == r["final"] == [[0, 0, 0], [0.75, 0, 0]]
    assert r["applied"][1] and r["applied"][2:] == ["orbit", [[0, 1]]]
    assert [n for n, _ in r["calls"]] == ["results", "apply", "apply"]


def test_exchange_pair_is_highlighted_and_never_applied_as_a_pure_state():
    r = _run("""
        await b.elExample();const example=b.elSpec(),pair={i:0,j:1,j_cm:2};
        result.source={graph:m.g,layout:null,spec:example};result.analysis.exchange={pairs:[pair]};
        row.pattern=[1,-1];await b.elResults("one");b.elPair(pair);const shown=b.elScene();
        await b.elUse();await b.elUse(true);b.elPair(pair);
        send({example,shown,label:b.elPairLabel(pair),pattern:b.elPattern(b.elRow()),
            active:e.pair,calls});
    """)
    assert r["example"]["spins"] == [1, 1] and r["example"]["centers"] == [0, 1]
    assert r["shown"]["selection"] == [0, 1] and r["shown"]["activePair"]["j_cm"] == 2
    assert r["label"] == "H1 \u2013 H2" and r["pattern"] == "↑ ↓" and r["active"] is None
    assert r["calls"] == [["results", {"id": "one"}]]


def test_spin_seed_legend_keeps_the_reviewed_site_order_in_history():
    r = _run("""
        result.source={graph:{...m.g,symbols:['Fe','O','Cu']},layout:null,
            spec:{centers:[2,0]}};
        await b.elResults("one");
        send({legend:b.elSiteOrder()});
    """)
    assert r["legend"] == "Cu3 · Fe1"


def test_comparison_is_latest_only_and_export_uses_result_handle():
    r = _run("""
        await b.elResults("one");const older=deferred();e.comparing="two";
        reply=()=>older.promise;const before=b.elCompare();e.comparing="three";
        reply=()=>({summary:"fresh"});await b.elCompare();
        older.resolve({summary:"obsolete"});await before;
        reply=()=>({files:["states.csv"],path:"reports"});m.folder="~";await b.elExport();
        send({comparison:e.comparison,notice:e.message,calls});
    """)
    assert r["comparison"] == {"summary": "fresh"} and "reports" in r["notice"]
    assert r["calls"][-1] == ["export", {"id": "one", "folder": "~", "confirm": True}]
    assert r["calls"][1:3] == [["compare", {"id": "one", "other": v}] for v in ["two", "three"]]


def test_offline_status_recovers_even_if_job_finished_between_checks():
    r = _run("""
        reply=()=>({jobs:[running]});await b.elHistory();
        reply=()=>{throw Error("offline")};await tick();const lost=e.offline;
        reply=name=>({recent:{jobs:[done]},status:done,results:result})[name];
        await b.elHistory();if(tick&&b.elRunning())await tick();
        send({lost,stillRunning:b.elRunning(),offline:e.offline,phase:e.job?.phase,
            history:e.history,result:e.result?.id,calls});
    """)
    assert r["lost"] and not r["stillRunning"] and not r["offline"]
    assert r["phase"] == r["history"][0]["phase"] == "complete"
    assert r["result"] == "one"
    assert all(name in {"recent", "status", "results"} for name, _ in r["calls"])


def test_every_metal_frame_is_part_of_preview_and_apply_identity():
    r = _run("""
        const frame={geometry:"linear",vectors:[[1,0,0],[-1,0,0]],labels:["A","B"],occupied:[1,0]};
        const layout={...frame,focus:0,peers:[frame]};result.source.layout=layout;
        m.assembly={layout:JSON.parse(JSON.stringify(layout))};await b.elResults("one");
        const before=b.elShowing();m.assembly.layout.peers[0].occupied.reverse();await b.elUse();
        send({before,shown:b.elShowing(),view:b.designView().positions,calls});
    """)
    assert r["before"] and not r["shown"] and r["view"][1][0] == 1
    assert r["calls"] == [["results", {"id": "one"}]]


def test_save_and_import_during_an_apply_cannot_report_success():
    r = _run("""
        await b.elResults("one");const rev=m.rev;
        for(const field of ["saving","busy"]){
          const edit=deferred();reply=()=>edit.promise;const applying=b.elUse();
          m[field]=true;edit.resolve({report:{...report,graph:fixed},changed_contacts:[]});
          await applying;m[field]=false;
        }
        send({rev,same:rev===m.rev,applied:e.applied,working:e.working,calls});
    """)
    assert r["same"] and not r["applied"] and not r["working"]
    assert [name for name, _ in r["calls"]] == ["results", "apply", "apply"]


def test_cancel_tracks_one_job_and_does_not_fetch_or_apply_a_result():
    r = _run("""
        const stop=deferred(),cancelled={...running,phase:"cancelled"};
        reply=name=>name==="recent"?{jobs:[running]}:stop.promise;
        await b.elHistory();const old=tick;const pending=b.elCancel();await b.elCancel();
        stop.resolve(cancelled);await pending;reply=n=>n==="recent"?{jobs:[cancelled]}:cancelled;
        await old();await tick();send({phase:e.job.phase,result:e.result,calls});
    """)
    assert r["phase"] == "cancelled" and not r["result"]
    assert [n for n, _ in r["calls"]] == ["recent", "cancel", "status", "recent"]
    assert r["calls"][1][1] == {"id": "one"}
