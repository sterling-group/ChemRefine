"""Drive the real desktop metal, bridge and π controls over isolated, deferred replies."""

from __future__ import annotations

import json

from test_gui_assets import _run_component_in_node

_APP = """
    const b=builder(),m=b.ms,c=b.ct,x=b.mx,calls=[];
    b.page="sketch";b.desktopMode=true;
    b.chemistry.elements={Cu:[29],Cl:[17],Ru:[44],Fe:[26],C:[6]};
    const graph={symbols:["Cu","Cl","Ru","Fe"],positions:[[0,0,0],[1,1,0],[3.15,.1,1],[0,-3,0]],
        isotopes:[0,0,0,0],charges:[1,-1,2,2],multiplicity:2,
        bonds:[[2,0,1]],dative:[[1,0],[1,2]],connectivity:"explicit"};
    const bindings=[{nucleus:0,site:0,center:0,donor:1,atoms:[1],kind:"sigma"},
        {nucleus:1,site:1,center:2,donor:1,atoms:[1],kind:"sigma"}];
    const bridge={nuclei:[0,1],bindings,atoms:[1],charge:-1,name:"Chloride"};
    const centers=[0,2,3].map((center,k)=>({center,metal:graph.symbols[center],
        oxidation:graph.charges[center],geometry:"linear",
        groups:k<2?[{...bridge,sites:[k]}]:[],contacts:bindings.filter(p=>p.center===center)}));
    const frames=centers.map((row,k)=>({geometry:row.geometry,vectors:[[1,0,0],[-1,0,0]],
        occupied:[0,1].map(s=>s===k?1:null),labels:[null,null]}));
    const state=k=>({graph,approval:"graph",charge:4,implicit_h:0,cautions:[],
        layout:{...frames[k],focus:k,peers:frames.filter((_,i)=>i!==k)},
        analysis:{...centers[k],centers,bridges:[bridge],pairs:[{metals:[0,2],order:1}]},
        coordination_approval:"sphere-"+k,mapping:[0,1,2,3]});
    c.library={metals:["Ru","Cu","Fe"],faces:[{id:"benzene",height:1.7,name:"Benzene"}],
        bridges:[{id:"chloride",name:"Chloride",shared:true},
            {id:"acetate",name:"Acetate",shared:false}]};
    const copy=v=>JSON.parse(JSON.stringify(v)),send=v=>console.log(JSON.stringify(v));
    const deferred=()=>{let resolve;const promise=new Promise(f=>resolve=f);
        return {resolve,promise}};
    let reply=body=>state(body.action==="focus"?body.target:0);
    b.studioPost=async(path,spec)=>{calls.push(copy(spec));return reply(spec)};
    const start=()=>{b.studioCommit(copy(graph),{report:state(0),assembly:state(0)});
        b.studioTool("catalyst");b.metalTab("metals")};
    global.setTimeout=()=>1;global.clearTimeout=()=>{};
"""


def _run(body: str) -> dict:
    result = json.loads(_run_component_in_node("(async()=>{\n" + _APP + body + "\n})();"))
    assert isinstance(result, dict)
    return result


def test_focus_uses_nucleus_order_and_keeps_current_graph_and_history():
    r = _run("""
        start();const rev=m.rev;b.ds.pins=[[0,2]];
        await b.focusNucleus(0);await b.focusNucleus(1);
        const guide=b.metalRepresentation();
        send({calls,unchanged:m.rev===rev,pins:b.ds.pins,metal:c.metal,label:b.nucleusLabel(1),
          active:b.selectedMetal(),centers:guide.metalAtoms,bridge:guide.bridgeAtoms,
          sites:[0,1,2].map(i=>b.nuclearFrame(i).occupied),partner:x.partner,trial:c.trial});
    """)
    assert len(r["calls"]) == 1 and r["calls"][0]["target"] == 1
    assert r["unchanged"] and r["pins"] == [[0, 2]] and not r["trial"]
    assert (r["active"], r["partner"], r["metal"], r["label"]) == (1, 0, "Ru", "M2 · Ru")
    assert r["sites"] == [[1, None], [None, 1], [None, None]]
    assert r["centers"] == [0, 2, 3] and set(r["bridge"]) == {1}


def test_explicit_link_and_position_preview_isolated_from_editable_coordinates():
    r = _run("""
        start();b.setOperation("position");await b.clusterChange();
        const old=m.g.positions[2];b.setOperation("metal-link");x.order=0;
        const moved={...graph,bonds:[]};reply=()=>({...state(0),graph:moved});
        await b.clusterChange();const before=[m.g.bonds,b.designView().bonds,b.metalCanSend()];
        b.metalCommit();const applied=m.g.bonds;b.studioUndo();const undone=m.g.bonds;
        b.studioUndo(true);send({calls,before,old,applied,undone,redone:m.g.bonds});
    """)
    move, link = r["calls"]
    assert move["offset"] == r["old"] == [3.15, 0.1, 1] and move["target"] == 1
    assert link["order"] == 0 and "offset" not in link
    assert r["before"] == [[[2, 0, 1]], [], False]
    assert r["applied"] == r["redone"] == [] and r["undone"] == [[2, 0, 1]]


def test_bridge_replacement_reopens_all_bound_sites_and_preserves_metal_order():
    r = _run("""
        start();await b.focusNucleus(1);const group=m.assembly.analysis.groups[0];
        const old=[b.availableSite(0,0),b.availableSite(1,1)];
        b.clusterReplace(group);const free=[b.availableSite(0,0),b.availableSite(1,1)];
        x.lengths="2.1, 2.4";await b.clusterPose(2);
        send({old,free,calls,description:b.bindingName(group),sites:b.ligandSites(group),action:c.action});
    """)
    spec = r["calls"][-1]
    assert spec["partners"] == [0] and spec["sites"] == [1, 0] and spec["remove_site"] == 1
    assert spec["rank"] == 2 and spec["lengths"] == [2.1, 2.4]
    assert r["old"] == [False, False] and r["free"] == [True, True]
    assert [r["description"], r["sites"], r["action"]] == ["μ₂ bridge", "M1A · M2B", "Swap bridge"]


def test_custom_bridge_one_shared_or_one_distinct_donor_per_selected_metal():
    r = _run("""
        start();b.metalTab("bridge");x.third=2;b.useCustomLigand(true);
        c.saved={graph:{symbols:["O","N","O"]}};b.metalDonor(2);
        b.clusterSite(0,1);b.metalHit({nucleus:1,site:0});b.clusterSite(2,1);
        await b.clusterPose();b.metalDonor(0);await b.clusterPose();
        b.metalDonor(1);await b.clusterPose();send({calls});
    """)
    shared, distinct = r["calls"]
    for spec in (shared, distinct):
        assert spec["sites"] == [1, 0, 1] and spec["partners"] == [1, 2]
        assert spec["source"]["symbols"] == ["O", "N", "O"] and spec["ligand"] == "sketch"
    assert shared["donors"] == [2] and distinct["donors"] == [2, 0, 1]


def test_import_haptic_face_restores_all_centers_and_keeps_centroids_out_of_atoms():
    r = _run("""
        const g={...graph,symbols:[...graph.symbols,"C","C"],haptic:[{metal:2,atoms:[4,5]}],
            charges:[...graph.charges,0,0],positions:[...graph.positions,[4,0,0],[4,1,0]],
            isotopes:[0,0,0,0,0,0],bonds:[...graph.bonds,[4,5,2]]};
        b.studioCommit(g,{report:{approval:"checked"}});m.tool="catalyst";
        const v=state(1);v.graph=g;v.layout.occupied[0]=4;
        v.analysis.contacts.push({site:0,kind:"pi",atoms:[4,5],donor:4,face:{hapticity:2}});
        reply=()=>v;await b.metalEnter();const name=b.bindingAtom(0,4);b.metalCommit();
        send({calls,name,symbols:m.g.symbols,rows:b.faceRows(),donors:b.metalRepresentation().donorAtoms});
    """)
    assert r["calls"][0]["action"] == "restore" and r["name"] == "η² centroid"
    assert len(r["symbols"]) == 6 and r["rows"][0]["nucleus"] == 1
    assert {4, 5} <= set(r["donors"])


def test_pi_and_custom_previews_send_ordered_atoms_and_discard_superseded_results():
    r = _run("""
        start();b.metalTab("pi");b.chooseGroup("pi","benzene");b.clusterSite(0,1);
        x.flip=true;x.twist=15;x.slip=.2;x.tilt=4;const slow=deferred();reply=()=>slow.promise;
        const old=b.clusterPose();b.useCustomLigand(true);
        c.saved={graph:{symbols:Array(8).fill("C")}};for(let i=7;i>=0;i--)b.metalDonor(i);
        reply=()=>({...state(0),approval:"current"});await b.clusterPose();
        slow.resolve(state(0));await old;send({calls,approval:c.trial.approval});
    """)
    old, current = r["calls"]
    assert old["sites"] == [1] and old["height"] == 1.7 and old["ligand"] == "benzene"
    assert old["flip"] and [old["tilt"], old["slip"], old["roll"]] == [4, 0.2, 15]
    assert current["donors"] == list(reversed(range(8))) and r["approval"] == "current"


def test_oxidation_review_and_frozen_focus_during_pending_trial():
    r = _run("""
        start();await b.focusNucleus(2);b.metalTab("state");c.spin=1;c.oxidation=3;
        const slow=deferred();reply=()=>slow.promise;const pending=b.metalUpdate();
        await b.focusNucleus(0);const blocked=b.metalCanSend();b.studioNew();
        slow.resolve(state(2));await pending;b.metalCommit();
        send({calls,blocked,trial:c.trial,atoms:m.g.symbols});
    """)
    focus, spec = r["calls"]
    assert focus["target"] == spec["layout"]["focus"] == 2
    assert spec["oxidation"] == 3 and spec["multiplicity"] == 1
    assert not r["blocked"] and r["trial"] is None and not r["atoms"]


def test_add_metal_settings_are_preview_only_and_a_new_operation_expires_them():
    r = _run("""
        start();await b.focusNucleus(1);b.metalTab("metals");
        Object.assign(x,{metal:"Fe",oxidation:3,geometry:"octahedral",offset:[0,0,3.9],
            rotation:[30,60,0],order:2});
        const stale=deferred();reply=()=>stale.promise;const pending=b.clusterChange();
        b.setOperation("reframe");x.geometry="tetrahedral";x.rotation[0]=15;
        reply=()=>({...state(1),approval:"current"});await b.clusterChange();
        stale.resolve(state(2));await pending;
        send({calls,name:c.action,approved:c.trial.approval,atoms:m.g.symbols,rev:m.rev});
    """)
    _, add, frame = r["calls"]
    assert add["action"] == "add-metal" and add["layout"]["focus"] == 1
    assert (add["metal"], add["oxidation"], add["geometry"], add["order"]) == (
        "Fe",
        3,
        "octahedral",
        2,
    )
    assert add["rotation"] == [30, 60, 0] and add["offset"] == [0, 0, 3.9]
    assert frame["action"] == "reframe" and frame["rotation"] == [15, 0, 0]
    assert "offset" not in frame and "order" not in frame
    assert r["rev"] == 1 and len(r["atoms"]) == 4 and r["approved"] == "current"


def test_bridge_rejects_stale_partner_sites_and_reused_nuclei():
    r = _run("""
        start();b.metalTab("bridge");x.partner=2;b.clusterSiteValue(1,"1");
        const allowed=b.clusterReady();
        x.partner=1;const blocked=b.clusterReady();await b.clusterPose();
        x.sites[1]=5;const badSite=b.availableSite(1,5);await b.clusterPose();
        b.clusterSiteValue(1,"");x.third=1;await b.clusterPose();
        x.third=0;await b.clusterPose();x.third=2;
        b.chooseGroup("bridge","acetate");await b.clusterPose();
        send({allowed,blocked,badSite,calls,third:x.third});
    """)
    assert r["allowed"] and r["blocked"] is False and r["badSite"] is False
    assert r["third"] is None and len(r["calls"]) == 1
    assert r["calls"][0]["partners"] == [1] and r["calls"][0]["sites"] == [None, None]
