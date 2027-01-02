"""A guided lesson must never operate a workflow or record pointer data."""

from __future__ import annotations

import json

from test_gui_assets import _run_component_in_node


def run(text):
    preamble = """
    const b=builder(), g=b.guide;
    b.desktopMode=true;
    b.page="home";
    b.api=async()=>{throw Error("unrequested call");};
    const send=value=>console.log(JSON.stringify(value));
    """
    return json.loads(_run_component_in_node("(async()=>{" + preamble + text + "})();"))


def test_catalog_covers_every_workspace_and_searches_content():
    result = run("""
        const rows=b.lessonResults();
        const missing=Object.keys(b.destinations).filter(name=>!b.lessonPages().includes(name));
        const valid=rows.every(item=>item.title&&item.steps.length>=3&&item.check&&item.steps.every(
                    step=>!!step.text&&!!step.control&&b.lessonPages().includes(step.page)));
        g.query="CASSCF h3";
        const study=b.lessonResults().map(r=>r.id);
        g.query="";g.filter="new";
        const count=b.lessonResults().length;
        b.lessonBrowse("orbital-lab");
        send({missing,valid,ids:rows.map(r=>r.id),study,count,orbital:b.lessonResults().length});
    """)
    assert result["ids"] == [f"{i:02d}" for i in range(1, 133)]
    assert result["valid"] and not result["missing"]
    assert "75" in result["study"] and result["orbital"] == 4 and result["count"] == 65


def test_guide_navigation_and_progress_do_not_invoke_product_actions():
    result = run("""
        const pages=[];
        b.showPage=page=>{pages.push(page);b.page=page;};
        b.pathTab=tab=>{pages.push(tab);b.way.tab=tab;};
        b.lessonShow();b.lessonSelect("75");
        b.lessonMark();
        const premature=g.done.length;
        for(let i=0;i<99;i++)b.lessonStepBy(1);
        const destination=b.lessonTarget();
        b.lessonMark();
        g.query="do not save";
        const saved=b.lessonDraft();
        const before=[...pages];
        await b.lessonGo();
        b.lessonSelect("76");
        await b.lessonGo();
        b.lessonSelect("77");
        await b.lessonGo();
        b.lessonRestore({...saved,done:["75","75","bad"],positions:{"75":7,"05":432,"x":1},query:"x",pointer:true});
        send({before,pages,premature,destination,saved,restored:b.lessonDraft(),open:g.open,pointer:g.pointer,query:g.query});
    """)
    assert (
        result["saved"]
        == result["restored"]
        == {"id": "75", "done": ["75"], "positions": {"75": 7}}
    )
    assert not result["before"] and not result["premature"]
    assert result["destination"] == "publication"
    assert result["pages"] == ["publication", "pathways", "mode", "irc"]
    assert not result["open"] and not result["pointer"] and not result["query"]


def test_shortcuts_skip_typing_and_respect_desktop_mode():
    result = run("""
        const log=[];
        const key=(value,typing=false)=>{
          const target={closest:(s)=>typing&&s.includes("input")};
          b.lessonKeys({key:value,target,preventDefault:()=>log.push(value)});
        };
        b.desktopMode=false;key("?");
        b.desktopMode=true;key("?",true);key("?");key("Escape");
        send({log,open:g.open});
    """)
    assert result == {"log": ["?", "Escape"], "open": False}


def test_pointer_is_opt_in_passive_and_removable():
    result = run("""
        const handlers=new Map(),classes=new Set();
        const host={
          addEventListener:(name,fn)=>handlers.set(name,fn),
          removeEventListener:(name,fn)=>{if(handlers.get(name)===fn)handlers.delete(name);},
        };
        global.document={...host,documentElement:host};
        Object.assign(window,host);
        const cursor={style:{},hidden:true};
        const pulse={style:{},hidden:true,
                     classList:{add:k=>classes.add(k),remove:k=>classes.delete(k)}};
        b.$refs={lessonCursor:cursor,lessonPulse:pulse};
        b.lessonPointer(true);
        handlers.get("pointermove")({clientX:34,clientY:70});
        const move=cursor.style.transform;
        handlers.get("pointerdown")({clientX:89,clientY:110});
        const down=pulse.style.transform;
        b.lessonPointer(false);
        send({move,down,hidden:cursor.hidden&&pulse.hidden,classes:[...classes],left:handlers.size});
    """)
    assert result["move"] == "translate3d(34px,70px,0)"
    assert result["down"] == "translate3d(89px,110px,0)"
    assert result["hidden"] and result["left"] == 0 and "lesson-pop" in result["classes"]


def test_research_lessons_only_navigate_and_keep_three_digit_progress():
    result = run("""
        const pages=[];
        b.showPage=async page=>{pages.push(page); b.page=page;};
        b.lessonShow();
        const lessons=b.lessonResults().filter(item=>Number(item.id)>=80);
        const counts={};
        for(const row of lessons){
           counts[row.page]=(counts[row.page]||0)+1;
           b.lessonSelect(row.id);
           await b.lessonGo();
           if(!b.lessonHere())throw Error("Unreachable lesson "+row.id);
           for(const step of row.steps)b.lessonStepBy(1);
           b.lessonMark();
        }
        const saved=b.lessonDraft();
        b.lessonRestore(saved);
        g.query="activation barriers";
        const hits=b.lessonResults().map(x=>x.id);
        send({pages,counts,id:g.id,done:g.done,step:b.lessonNumber(),hits});
    """)
    assert result["pages"] == [
        "hub",
        "modeling",
        "bonding",
        "mechanisms",
        "dynamics",
        "protocols",
        "metal-lab",
        "flow",
        "landscape",
        "atomistic",
        "spectroscopy",
        "home",
        "sketch",
        "publication",
        "molecules",
    ]
    assert result["counts"] == {
        "hub": 6,
        "modeling": 5,
        "bonding": 4,
        "mechanisms": 3,
        "dynamics": 4,
        "protocols": 4,
        "metal-lab": 6,
        "flow": 3,
        "landscape": 3,
        "atomistic": 4,
        "spectroscopy": 6,
        "home": 1,
        "sketch": 2,
        "publication": 1,
        "molecules": 1,
    }
    assert result["id"] == "132" and result["step"] == 11
    assert result["done"] == [str(i) for i in range(80, 133)]
    assert "85" in result["hits"]


def test_practice_lesson_only_routes_between_molecule_surface_study_and_publication():
    result = run("""
        const pages=[],steps=[];
        const blocked=()=>{throw Error("unexpected product action");};
        b.studioPost=b.pesRequest=b.hubCapture=b.pubBuild=b.navShow=b.navSave=blocked;
        b.showPage=async page=>{pages.push(page);b.page=page;};
        b.lessonShow();b.lessonSelect("132");
        for(const step of b.lessonItem().steps){
          await b.lessonGo();
          if(!b.lessonHere())throw Error("Lost target "+step.control);
          steps.push(b.lessonStep().control);
          b.lessonStepBy(1);
        }
        const progress=b.lessonDraft();
        b.lessonMark();
        b.lessonRestore(progress);
        send({pages,steps,unmarked:!g.done.includes("132"),target:b.lessonTarget()});
    """)
    assert result["pages"] == ["molecules", "sketch", "landscape", "hub", "publication"]
    assert result["steps"] == [
        "SMILES",
        "Edit in 3D",
        "Suggest bonds",
        "Confirm bonds & charges",
        "Add panel",
        "From 3D builder",
        "Review local scan",
        "Add panel",
        "Add from 3D builder",
        "Workspace or note",
        "Caption",
        "Generate preview",
    ]
    assert result["unmarked"] and result["target"] == "publication"


def test_tutorial_search_and_dock_highlight_do_not_invoke_any_controls():
    result = run("""
        const hits={};
        for(const [id,query] of Object.entries({
          "106":"oxidation iron", "108":"MECP gap", "109":"CASSCF AVAS",
          "112":"conditional conformer", "115":"torsion pentane", "120":"metadynamics umbrella",
          "122":"spin EPR", "123":"XAS", "124":"Raman", "125":"UV-visible", "126":"NMR",
          "127":"fragment hypotheses","128":"palette","129":"document tabs",
          "130":"split view","131":"presentation mode"
        })){
          g.query=query;
          if(!b.lessonResults().some(row=>row.id===id))hits[id]=query;
        }
        b.page="sketch"; b.lessonSelect("130");b.lessonStepBy(1);
        let scroll=0;const marked=new Set();
        const view={getAttribute:k=>k==="aria-label"?"View A":"",
          getClientRects:()=>[{}],scrollIntoView:()=>scroll++,
          classList:{add:x=>marked.add(x),remove:x=>marked.delete(x)},
          getBoundingClientRect:()=>({left:0,right:1,top:0,bottom:1}),
          click:()=>{throw Error("unexpected control operation");}};
        global.document={querySelectorAll:q=>q.includes(".nv-dock [aria-label]")?[view]:[]};
        window.getComputedStyle=()=>({visibility:"visible"});
        b.$refs={lessonBox:view};
        b.lessonLocate();
        const visible=marked.has("lesson-focus");
        b.lessonStepBy(1);
        send({hits,visible,scroll,cleared:marked.size===0});
    """)
    assert result == {"hits": {}, "visible": True, "scroll": 1, "cleared": True}


def test_pentane_lesson_reaches_review_with_explicit_bonds_and_no_scan(monkeypatch):
    from chemrefine.gui import landscape, molecules
    from chemrefine.gui.app import create_app

    def unexpected_calculation(*args, **kwargs):
        raise AssertionError("A tutorial preview started a calculation")

    monkeypatch.setattr(landscape, "calculate", unexpected_calculation)
    client = create_app(token="practice", desktop=True).test_client()
    origin = "http://127.0.0.1:48317"

    def post(route, body):
        r = client.post(
            "/api/" + route,
            base_url=origin,
            json=body,
            headers={"Origin": origin, "X-ChemRefine-Token": "practice"},
        )
        assert r.status_code == 200, r.text[:120]
        return r.get_json()

    frame = molecules.handle({"action": "read", "format": "smiles", "text": "CCCCC"})["frames"][0]
    assert frame["symbols"] == ["C"] * 5 + ["H"] * 12
    # Edit in 3D copies coordinates only. Users review every suggested
    # connection before the structure can be used for a surface scan.
    graph = {
        "symbols": frame["symbols"],
        "positions": frame["positions"],
        "charges": [0] * 17,
        "isotopes": [0] * 17,
        "bonds": [],
        "connectivity": "none",
    }
    inferred = post("sketch/edit", {"action": "infer", "graph": graph})["graph"]
    assert len(inferred["bonds"]) == 16 and all(order == 1 for _, _, order in inferred["bonds"])
    graph = {**inferred, "connectivity": "explicit"}
    checked = post("sketch/edit", {"action": "inspect", "graph": graph})
    assert checked["approval"] and not checked["implicit_h"] and checked["formula"] == "C5H12"
    axis = {"start": -150, "end": 150, "n": 5}
    plan = {
        "graph": graph,
        "x": {**axis, "atoms": [1, 2, 3, 4]},
        "y": {**axis, "atoms": [2, 3, 4, 5]},
        "adaptive": False,
        "relaxed": True,
        "budget": 33,
    }
    review = post("landscape/review", plan)
    assert review["method"] == "MMFF94" and review["points"] == review["size"] == 25
