"""Exercise shared viewer probes with no remote or simulation calls."""

import json

import pytest
from test_cluster_builder import _run

from chemrefine.gui.molecules import display_data

_SCENE = (
    "b.chemistry="
    + json.dumps(display_data())
    + """
      const frame={symbols:["O","H","H"],positions:[[0,0,0],[0,.95,0],[.95,0,0]]};
      const next={...frame,positions:[[0,0,0],[0,1.05,0],[.95,0,0]]};
      const mismatch={...frame,symbols:["H","H","O"]};
      let links=0,pinned=0;
      const gradient={addColorStop(){}};
      const ctx=new Proxy({
        createLinearGradient(){links++;return gradient;},
        createRadialGradient:()=>gradient,fillText(t){if(t.includes("Å"))pinned++;}
      },{get:(o,k)=>o[k]||(()=>{})});
      const canvas={getBoundingClientRect:()=>({width:500,height:300}),getContext:()=>ctx};
      b.$refs={molImage:canvas,progressScene:canvas,resultImage:canvas,baselineImage:canvas};
      b.$nextTick=callback=>callback();
      b.pub={message:""};b.pubCanvas=(element,title,caption)=>{
        calls.push({ok:element===canvas,title,caption});b.pub.message="Saved";
      };
    """
)


def test_viewer_coordinate_guides_are_opt_in_and_pins_follow_rows_only():
    out = _run(
        _SCENE
        + """
        b.page="molecules";
        const xyz={...frame,bonds:[]}, saved=JSON.stringify(xyz);
        b.acceptFrames([xyz,{...next,bonds:[]},mismatch],"water.xyz","xyz");
        const id="molImage",r=b.rulers[id];
        const counts=[links];
        b.rulerToggle(id,"guides");counts.push(links);
        r.input="1 2";b.rulerEnter(id);b.rulerPin(id);
        r.input="1 3 3";b.rulerEnter(id);const error=r.error;
        b.rulerSelect(id,[1,0,2]);b.rulerPin(id);
        const first=r.rows.map(x=>x.text);
        b.selectFrame(1);
        b.rulerPublish(id);
        const second=r.rows.map(x=>x.text);
        b.rulerUnpin(id,1);
        const remaining=r.rows.length;
        b.selectFrame(2);
        const cleared=[r.pins.length,r.rows.length];
        b.acceptFrames([xyz],"water.mol","mol");
        links=0;b.rulerToggle(id,"guides");
        const explicit=[links,r.optional];
        send({counts,first,second,error,remaining,cleared,explicit,
          unchanged:JSON.stringify(xyz)===saved,calls,pinned});
        """
    )
    assert out["counts"] == [0, 2]
    assert out["first"] == ["0.9500 Å", "90.00°"]
    assert out["second"] == ["1.0500 Å", "90.00°"]
    assert out["error"] and out["pinned"] and out["unchanged"]
    assert out["remaining"] == 1 and out["cleared"] == [0, 0]
    assert out["explicit"] == [0, False]
    assert out["calls"][0]["ok"] and "1.0500 Å" in out["calls"][0]["caption"]
    assert "distance guides" in out["calls"][0]["caption"]


def test_monitor_pins_reset_when_snapshot_identity_changes():
    out = _run(
        _SCENE
        + """
        b.page="monitor";
        b.monitor.snapshot={run_id:"run-a",structure_id:"water",step:2,frames:[frame,next]};
        b.monitor.frame=0;b.monitor.following=true;b.monitorPaint(true);
        const id="progressScene",r=b.rulers[id];
        let guides=[links];b.rulerToggle(id,"guides");guides.push(links);
        b.rulerSelect(id,[0,1]);b.rulerPin(id);
        const follows=b.monitor.following;
        b.monitorFrame(1);
        const span=r.rows[0].value;
        b.rulerPublish(id);
        b.monitor.snapshot.run_id="run-b";
        b.rulerPublish(id);
        b.monitorPaint(true);
        send({guides,follows,span,cleared:r.pins.length,calls});
        """
    )
    assert out["guides"] == [0, 2] and not out["follows"]
    assert out["span"] == pytest.approx(1.05)
    assert out["cleared"] == 0
    assert len(out["calls"]) == 1 and "Step 2" in out["calls"][0]["title"]


def test_results_and_pinned_result_keep_separate_annotations_and_explicit_bonds():
    out = _run(
        _SCENE
        + """
        b.page="results";
        const row={symbols:frame.symbols,positions_angstrom:frame.positions,structure_id:"one"};
        const base={...row,positions_angstrom:next.positions,structure_id:"two",bonds:[]};
        b.catalog.detail={summary:{revision:"q"},manifest:{steps:[{number:3,observations:[row]}]}};
        b.catalog.rowIndex=0;b.catalog.stepIndex=0;
        b.analysis.baseline={step:{number:1},summary:{revision:"z"},row:base};
        b.plotGeometry("resultImage",row,true);
        b.plotGeometry("baselineImage",base,true);
        const first=links;
        links=0;b.rulerToggle("resultImage","guides");
        const toggled=links;
        for(const id of ["baselineImage","resultImage"]){
          b.rulerSelect(id,[0,1]);b.rulerPin(id);b.rulerPublish(id);
        }
        b.rulerUnpin("baselineImage",0);
        send({first,toggled,calls,counts:[b.rulers.resultImage.pins.length,
          b.rulers.baselineImage.pins.length],optional:b.rulers.baselineImage.optional});
        """
    )
    assert out["first"] == 2 and out["toggled"] == 0
    assert out["counts"] == [1, 0] and not out["optional"]
    assert "1.0500 Å" in out["calls"][0]["caption"]
    assert "0.9500 Å" in out["calls"][1]["caption"]


_LAB = """
    b.page="screening";
    const graph={symbols:["Pd","Cl"],positions:[[0,0,0],[2.45,0,0]],charges:[2,-1],isotopes:[0,0],
       multiplicity:null,bonds:[],dative:[[1,0]]};
    const layout={geometry:"square-planar",occupied:[1,null,null,null],
       vectors:[[1,0,0],[0,1,0],[-1,0,0],[0,-1,0]]};
    const analysis={center:0,metal:"Pd",oxidation:2,groups:[{atoms:[1],sites:[0],nuclei:[0],
      name:"Chloride",bindings:[{kind:"sigma"}]}],contacts:[{site:0,donor:1}]};
    const assembly={layout,analysis,coordination_approval:"verified",cautions:[]};
    const example={...assembly,approval:"graph",graph,formula:"ClPd+",implicit_h:0};
    const lib={ligands:[{id:"bpy",denticity:2},{id:"py",denticity:1}],
       examples:[{id:"palladium",name:"Pd"}],clusters:[]};
    const batch={models:[{graph,layout,values:{steric:{percent:51}}}],approval:"screen",
        rows:[{model:0,metal:"Pd",spin:2,ligand:"keep",substitution:"keep",error:"parity"},
              {model:0,metal:"Pd",spin:1,ligand:"keep",substitution:"keep",error:""}]};
    b.studioPost=async(path,body)=>{calls.push(path);
       if(path==="catalyst/library")return lib;
       if(path==="catalyst/preview")return {...example,graph:body.graph||graph};
       if(path==="screening/preview")return batch;
       throw Error("Unexpected route");
    };
    b.studioCommit(graph,{report:example,assembly});
    await b.screeningOpen();
"""


def test_catalyst_selection_requires_checked_current_batch_and_supports_undo():
    out = _run(
        _LAB
        + """
        const initial=b.ms.rev;
        b.scPick(0);
        const first=b.sc.selected;
        b.sc.options.site="0";
        const choices=b.scChoices().map(x=>x.id);
        b.sc.accepted=true;
        await b.scApply();
        const stale=[b.ms.rev===initial,b.page,b.scFresh()];
        b.sc.options.spins="1, 2";
        await b.scRun();
        await b.scApply();
        const unreviewed=b.ms.rev===initial;
        b.sc.accepted=true;
        b.showPage=async name=>{b.page=name};
        b.studioTool=()=>{};
        await b.scApply();
        const applied=[b.ms.rev,b.page,b.ms.g.multiplicity,b.ms.assembly.coordination_approval];
        b.studioUndo();
        send({initial,first,choices,stale,unreviewed,applied,restored:b.ms.g.multiplicity,calls});
        """
    )
    assert out["first"] == 1 and out["choices"] == ["py"]
    assert out["stale"] == [True, "screening", False] and out["unreviewed"]
    assert out["applied"] == [out["initial"] + 1, "sketch", 1, "verified"]
    assert out["restored"] is None
    assert out["calls"] == [
        "catalyst/library",
        "screening/preview",
        "screening/preview",
        "catalyst/preview",
    ]


def test_catalyst_drafts_do_not_restore_approval_or_accept_late_screen():
    out = _run(
        _LAB
        + """
        b.sc.options.spins="1, 3";b.sc.options.mask="0";b.sc.options.include_h=false;
        const draft=b.screeningDraft(),delayed=deferred(),prior=b.studioPost;
        b.studioPost=()=>delayed.promise;
        const inflight=b.scRun();
        b.screeningRestore(draft);
        delayed.resolve({...batch,approval:"late"});await inflight;
        const after=[b.sc.approval,b.sc.table.length,b.sc.accepted];
        b.studioPost=prior;
        await b.screeningOpen();
        send({draft,after,reloaded:b.sc.options,final:b.sc.approval});
        """
    )
    assert out["after"] == ["", 0, False] and out["final"] == "screen"
    assert "approval" not in out["draft"] and "graph" not in out["draft"]
    assert out["reloaded"] == out["draft"]["options"]
