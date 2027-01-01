"""Exercise catalyst selection, isolated previews and handoffs with offline desktop replies."""

from __future__ import annotations

import json

from test_gui_assets import _run_component_in_node

_BASE = """
    const b=builder(),m=b.ms,c=b.ct,calls=[];
    b.page="sketch";b.desktopMode=true;
    b.chemistry.elements={Ru:[44],Cl:[17],N:[7],C:[6]};
    const before={symbols:["N","C","N"],charges:[0,0,0],isotopes:[0,0,0],
        positions:[[0,0,0],[1,1,0],[2,0,0]],bonds:[[0,1,1],[1,2,1]],connectivity:"explicit"};
    const graph={symbols:["Ru","Cl"],charges:[2,-1],isotopes:[0,0],multiplicity:null,
        positions:[[0,0,0],[2.3,0,0]],bonds:[],connectivity:"explicit",dative:[[1,0]]};
    const report={graph,approval:"graph",charge:1,implicit_h:0,formula:"ClRu+"};
    const library={ligands:[{id:"bpy",name:"Bipyridine",formula:"C10H8N2",denticity:2},
        {id:"chloride",name:"Chloride",formula:"Cl-",denticity:1}]};
    const assembly={layout:{geometry:"square-planar",occupied:[1,null,null,null],
        vectors:[[1,0,0],[0,1,0],[-1,0,0],[0,-1,0]],labels:["chloride",null,null,null]},
        analysis:{center:0,metal:"Ru",oxidation:2,groups:[{sites:[0],atoms:[1]}]},
        coordination_approval:"assembly",cautions:[]};
    const trial={...report,...assembly};
    const deferred=()=>{let resolve,reject;
        const promise=new Promise((ok,no)=>{resolve=ok;reject=no});
        return {promise,resolve,reject}};
    let reply=()=>trial,timer=null;
    global.setTimeout=cb=>{timer=cb;return 1};global.clearTimeout=()=>{timer=null};
    b.studioPost=async(path,data)=>{calls.push([path,JSON.parse(JSON.stringify(data))]);
        return reply(path,data)};
    const start=()=>{b.studioCommit(graph,{report,assembly});c.library=library;
        b.studioTool("catalyst")};
    const send=x=>console.log(JSON.stringify(x));
"""


def _run(body: str) -> dict:
    result = json.loads(_run_component_in_node("(async()=>{\n" + _BASE + body + "\n})();"))
    assert isinstance(result, dict)
    return result


def test_preview_needs_approval_and_restores_prior_graph_and_pins():
    r = _run("""
        b.studioCommit(before,{report:{approval:"free",formula:"NCN",implicit_h:0}});
        b.ds.pins=[[0,1]];m.tool="catalyst";
        reply=path=>path==="catalyst/library"?library:{...trial,cautions:["Review clash"]};
        await b.metalEnter();b.metalCommit();
        const draft=[m.g.symbols,c.saved.graph.symbols,b.designView().symbols,b.ds.pins];
        c.accepted=true;b.metalCommit();
        const after=[m.g.dative,c.tab,c.selected,b.ds.pins,c.trial,m.assembly.layout.occupied];
        b.studioUndo();const old=[m.g.symbols,m.assembly,b.ds.pins];
        b.studioUndo(true);
        send({draft,after,old,again:[m.g.dative,m.assembly.layout.occupied],calls});
    """)
    assert r["draft"] == [["N", "C", "N"], ["N", "C", "N"], ["Ru", "Cl"], [[0, 1]]]
    assert r["after"] == [[[1, 0]], "ligand", [], [], None, [1, None, None, None]]
    assert r["old"] == [["N", "C", "N"], None, [[0, 1]]]
    assert r["again"] == [r["after"][0], r["after"][-1]]
    assert [call[0] for call in r["calls"]] == ["catalyst/library", "catalyst/preview"]


def test_ordered_sites_selected_candidate_distances_and_twist():
    r = _run("""
        start();b.metalHit({site:3});b.metalSite(1);b.metalSite(1);b.metalSite(2);
        c.distances="2.05, 2.1";await b.metalPose(2);
        b.metalRoll(33);b.metalCommit();const waiting=[m.rev,c.accepted];
        await timer();
        const shown=[c.rank,c.roll,b.metalOrder(c.selected),m.rev];
        b.metalPickPreset("chloride");
        send({calls,waiting,shown,reset:[c.selected,c.trial,c.distances,c.roll,c.rank]});
    """)
    first, second = [body for _, body in r["calls"]]
    assert first["selected"] == [3, 2] and first["lengths"] == [2.05, 2.1]
    assert first["rank"] == 2 and first["ligand"] == "bpy"
    assert second == {**first, "roll": 33}
    assert r["waiting"] == [1, False] and r["shown"] == [2, 33, "D · C", 1]
    assert r["reset"] == [[3], None, "", 0, 0]


def test_ordered_custom_donors_and_replacement_reserve_vacated_sites():
    r = _run("""
        start();c.custom=" NCN ";
        reply=path=>path==="catalyst/donors"?{atoms:before.symbols.map(symbol=>({symbol}))}:trial;
        await b.metalChoices();b.metalDonor(2);b.metalDonor(0);
        const label=b.metalDonorLabel();
        b.metalHit({atom:1});const occupied=[c.tab,c.focus,b.metalFree()];
        b.metalReplace(assembly.analysis.groups[0]);const available=b.metalFree();
        b.metalSite(3);await b.metalPose();
        b.metalDonor(2);send({label,occupied,available,calls,state:[c.donors,c.selected,c.trial]});
    """)
    assert r["label"] == "N3 → N1"
    assert r["occupied"] == ["inspect", 0, [1, 2, 3]]
    assert r["available"] == [0, 1, 2, 3]
    assert r["calls"][0] == ["catalyst/donors", {"smiles": "NCN"}]
    req = r["calls"][1][1]
    assert req["remove_site"] == 0 and req["selected"] == [0, 3] and req["donors"] == [2, 0]
    assert r["state"] == [[0], [0], None]


def test_ligand_import_does_not_overwrite_builder_or_modify_the_input():
    r = _run("""
        start();reply=path=>path==="sketch/import"?{approval:"ok",graph:before}:trial;
        await b.metalReadLigand({name:"test.SDF",size:3,text:async()=>"mol"});
        b.metalHit({atom:2});b.metalHit({atom:0});const seen=b.designView().symbols;
        b.metalShowLigand(false);await b.metalPose();
        send({calls,seen,original:m.g.symbols});
    """)
    assert r["seen"] == ["N", "C", "N"] and r["original"] == ["Ru", "Cl"]
    assert r["calls"][0] == ["sketch/import", {"text": "mol", "format": "sdf"}]
    req = r["calls"][1][1]
    assert req["source"]["symbols"] == r["seen"] and req["donors"] == [2, 0]


def test_failed_and_obsolete_requests_never_apply_or_export_a_preview():
    r = _run("""
        start();const slow=deferred();reply=()=>slow.promise;
        const old=b.metalPose();reply=()=>{throw new Error("unsuitable site")};
        await b.metalPose(1);slow.resolve(trial);await old;b.metalCommit();
        const failed=[c.trial,c.busy,c.error,m.rev];
        const next=deferred();reply=()=>next.promise;
        const stale=b.metalRemove(0);b.studioNew();next.resolve(trial);await stale;
        b.metalCommit();await b.metalSave();
        send({failed,state:[c.trial,c.error,c.busy,m.g.symbols,m.assembly],calls});
    """)
    assert r["failed"] == [None, "", "unsuitable site", 1]
    assert r["state"] == [None, "", "", [], None]
    assert [body["action"] for _, body in r["calls"]] == ["place", "place", "remove"]


def test_handoff_requires_spin_and_copies_declared_charge_and_multiplicity():
    r = _run("""
        start();let sent=null;b.showPage=async page=>{b.page=page};
        b.acceptFrames=frames=>{sent=frames[0]};await b.studioSend();
        const blocked=[sent,m.error];c.spin=2;c.oxidation=2;
        reply=()=>({...trial,graph:{...graph,multiplicity:2},mapping:[0,1]});
        b.ds.pins=[[0,1]];await b.metalUpdate();b.metalCommit();await b.studioSend();
        m.g.positions[0][0]=7;send({blocked,sent,pins:b.ds.pins,request:calls[0][1]});
    """)
    assert r["blocked"][0] is None and "multiplicity" in r["blocked"][1]
    assert r["request"]["action"] == "state" and r["request"]["multiplicity"] == 2
    assert r["sent"]["charge"] == 1 and r["sent"]["multiplicity"] == 2
    assert r["pins"] == [[0, 1]] and r["sent"]["positions"][0][0] == 0


def test_only_the_committed_assembly_can_authorize_export_and_edits_expire_it():
    r = _run("""
        start();reply=path=>path==="catalyst/export"?{path:"saved",files:["complex.json"]}:trial;
        await b.metalPose();await b.metalSave();
        b.metalClear();await b.metalSave();const note=c.notice;
        const changed={...graph,positions:[[0,0,0],[2.1,0,0]]};
        b.studioCommit(changed);await b.metalSave();
        send({calls,note,assembly:m.assembly,notice:c.notice});
    """)
    assert [url for url, _ in r["calls"]] == ["catalyst/preview", "catalyst/export"]
    req = r["calls"][1][1]
    assert req["graph"]["positions"][1][0] == 2.3
    assert req["layout"]["occupied"] == [1, None, None, None]
    assert req["approval"] == "assembly" and req["confirm"] is True
    assert "saved" in r["note"] and r["assembly"] is None and not r["notice"]


def test_new_source_and_invalid_distance_clear_stale_donor_and_candidate():
    r = _run("""
        start();await b.metalPose();c.distances="9";await b.metalPose();b.metalCommit();
        const blocked=[m.rev,c.trial,c.busy,c.error];c.source="sketch";c.donors=[2,0];
        c.saved={graph:before};
        b.studioCommit({...before,symbols:["C","N","C"]},{report:{approval:"ok",implicit_h:0}});
        m.tool="catalyst";await b.metalEnter();
        const pending=[c.saved.graph.symbols,c.donors,b.metalCanSend()];
        await b.metalReadLigand({size:5*1024*1024});
        send({blocked,pending,saved:c.saved});
    """)
    assert r["blocked"][:3] == [1, None, ""] and r["blocked"][3]
    assert r["pending"] == [["C", "N", "C"], [], False]
    assert r["saved"] is None
