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
    assert result["ids"] == [f"{i:02d}" for i in range(1, 102)]
    assert result["valid"] and not result["missing"]
    assert "75" in result["study"] and result["orbital"] == 4 and result["count"] == 34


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
    assert result["pages"] == ["hub", "modeling", "bonding", "mechanisms", "dynamics"]
    assert result["counts"] == {
        "hub": 6,
        "modeling": 5,
        "bonding": 4,
        "mechanisms": 3,
        "dynamics": 4,
    }
    assert result["id"] == "101" and result["step"] == 3
    assert result["done"] == [str(i) for i in range(80, 102)]
    assert "85" in result["hits"]
