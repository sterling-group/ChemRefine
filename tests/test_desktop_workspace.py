"""Run the same desktop component with deterministic inputs, no external jobs or services."""

from __future__ import annotations

import json

import pytest
from test_cluster_builder import _run
from test_gui_assets import INDEX

from chemrefine import roles
from chemrefine.gui.molecules import display_data
from chemrefine.quantities import HARTREE_TO_KCALMOL


def test_start_routes_to_science_without_issuing_a_run():
    result = _run("""
      b.schema.roles={roles:[{id:"T34",name:"Localize orbitals and extract integrals"}]};
      b.waterReference={id:"reference"};
      b.library.rows=[{id:"reference",system:"Water",engines:["fake"]}];
      b.showPage=async page=>{calls.push(page);b.page=page;};
      await b.startObjective();
      b.chooseObjective("screen");await b.startObjective();
      b.chooseObjective("quantum");await b.startObjective();
      const query=b.scientific.query;
      b.chooseObjective("energy");await b.focusExample();
      send({calls,query,goal:b.molecule.goal,selected:b.library.selected,prompts});
    """)
    assert result == {
        "calls": ["molecules", "molecules", "builder", "library"],
        "query": "Localize orbitals and extract integrals",
        "goal": "screen",
        "selected": "reference",
        "prompts": [],
    }


def test_molecule_inspection_uses_supplied_bonds_and_keeps_atom_rows_read_only():
    table = INDEX.read_text().split('<table class="cr-atoms">')[1].split("</table>")[0]
    assert "<input" not in table and "<select" not in table
    assert "pickAtom(coordinate.idx)" in table
    assert 'x-text="coordinate.symbol"' in table and 'x-text="coord"' in table
    out = _run(
        "b.chemistry="
        + json.dumps(display_data())
        + """;
      b.page="molecules";
      const frame={symbols:["O","H","H"],
        positions:[[0,0,.1173],[0,.7572,-.4692],[0,-.7572,-.4692]]};
      b.acceptFrames([frame],"Water");
      let links=0;
      const gradient={addColorStop(){}};
      const c=new Proxy({createLinearGradient(){links++;return gradient;},
        createRadialGradient:()=>gradient},{get:(obj,prop)=>obj[prop]||(()=>{})});
      b.$refs={molImage:{getBoundingClientRect:()=>({width:500,height:300}),getContext:()=>c}};
      const counts=[];
      for(const bonds of [undefined,[],[[0,1]],[[0,1],[0,2]]]) {
        links=0;
        b.drawMolecule("molImage",{...frame,bonds},true);
        counts.push(links);
      }
      const before=[b.frameFormula(),b.moleculeElectrons(),b.spinNotice()];
      [1,0,2].forEach(i=>b.pickAtom(i));
      const angle=b.measureSelection(),distance=b.measureAtoms(frame.positions.slice(0,2));
      const torsion=b.measureAtoms([[1,0,0],[0,0,0],[0,1,0],[0,1,1]]);
      const frozen=["editAtom","appendAtom","deleteAtom"].every(name=>!(name in b));
      b.editState("charge",{value:"1"});const issue=b.spinNotice();
      b.undoState();
      send({counts,angle,distance,torsion,before,frozen,issue,charge:b.molecule.charge,
        end:b.currentFrame().positions,count:b.currentFrame().symbols.length});
    """
    )
    assert out["counts"] == [0, 0, 1, 2] and out["count"] == 3
    assert out["before"][:2] == ["H2O", 10]
    assert out["frozen"]
    assert out["end"] == [[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692]]
    assert "Check" in out["issue"] and out["charge"] == 0
    assert float(out["angle"].strip("°")) == pytest.approx(104.48, abs=0.08)
    assert float(out["distance"].split()[0]) == pytest.approx(0.958, abs=0.001)
    assert abs(float(out["torsion"].strip("°"))) == 90


def test_library_xyz_preview_without_element_radii_does_not_invent_links():
    out = _run(r"""
      const gradient={addColorStop(){}};
      let links=0, atoms=0;
      const ctx={clearRect(){},createRadialGradient(){return gradient;},
        moveTo(){},lineTo(){links++},beginPath(){},stroke(){},arc(){atoms++},fill(){}};
      b.$refs={seed:{width:500,height:300,getContext:()=>ctx}};
      b.drawSeed("2\nclose\nO 0 0 0\nH 0.96 0 0");
      send({links,atoms});
    """)
    assert out == {"links": 0, "atoms": 2}


def test_bond_annotations_do_not_change_xyz_export():
    out = _run("""
      b.page="molecules";allow=true;
      const frame={symbols:["H","H"],positions:[[0,0,0],[0,0,4]],
        bonds:[[0,1]],unplaced_hydrogens:true};
      b.acceptFrames([frame],"pair.mol");
      b.privateRequest=async (route,body)=>{calls.push(body.frames);return {xyz:"file"};};
      await b.writeMolecule("export");
      send({calls,prompts,bonds:b.currentFrame().bonds});
    """)
    assert out["bonds"] == [[0, 1]]
    assert "without coordinates" in out["prompts"][0]
    assert out["calls"] == [[{"symbols": ["H", "H"], "positions": [[0, 0, 0], [0, 0, 4]]}]]


def test_no_write_on_cancel_or_mixed_state_and_preserve_source_label():
    out = _run("""
      b.page="molecules";b.library.starter=JSON.stringify(b.cfg);
      const frame={symbols:["H"],positions:[[0,0,0]],charge:0,multiplicity:2};
      b.acceptFrames([frame,{...frame,charge:1,multiplicity:1}],"sample.xyz");
      const currentOnly=!b.molecule.all;
      b.privateRequest=async (route,body)=>{
        calls.push([route,body.action,body.frames.length]);return {xyz:"file"};};
      b.molecule.all=true;await b.writeMolecule("study");const refusal=b.molecule.error;
      b.molecule.all=false;await b.writeMolecule("study");
      allow=true;b.molecule.study="../outside";await b.writeMolecule("study");
      await b.writeMolecule("export");
      send({calls,refusal,currentOnly,prompts,source:b.molecule.source});
    """)
    assert out["currentOnly"] and out["source"] == "sample.xyz" and "differ" in out["refusal"]
    assert out["calls"] == [["molecules", "export", 1]] and len(out["prompts"]) == 2


def test_graphical_connections_share_planner_rules_and_record_invalidation():
    out = _run(
        "b.schema.roles="
        + json.dumps(roles.catalog())
        + """;
      b.page="builder";b.syncYaml=()=>{};
      b.openGraph();const total=b.graphList().length;
      for(const id of ["T01","T05","T28"])b.graphAdd(id);
      const [a,c,d]=b.roleNodes().map(n=>n.id);
      b.graphConnect(c);b.graphChoose(a);b.graphCommit();
      const reverse=b.graphLayout().edges.length;
      b.graphConnect(a);b.graphChoose(c);b.graph.record="D01";b.graphCommit();
      b.graphConnect(c);b.graphChoose(d);b.graph.record="D03";b.graphCommit();
      const grid=b.graphLayout();
      const links=b.cfg.role_plan.links;
      b.cfg.role_plan.nodes.at(-1).evidence={revision:"example"};
      b.graphDisconnect(links[0]);const before=b.cfg.role_plan.links.length;
      allow=true;b.graphDisconnect(links[0]);
      const after=[b.cfg.role_plan.links.length,!!b.cfg.role_plan.nodes.at(-1).evidence];
      b.undoPlan();
      send({total,reverse,before,after,restored:b.cfg.role_plan.links.length,
        levels:grid.nodes.map(n=>n.level),edges:grid.edges.map(e=>e.edge.record)});
    """
    )
    assert out == {
        "total": 61,
        "reverse": 0,
        "before": 2,
        "after": [1, False],
        "restored": 2,
        "levels": [0, 1, 2],
        "edges": ["D01", "D03"],
    }


def test_energy_traces_have_gaps_and_refuse_incompatible_differences():
    out = _run(
        "b.chemistry="
        + json.dumps(display_data())
        + """;
      b.page="results";
      const stage={number:1,engine:"demo",operation:"sp",charge:0,multiplicity:1,
        fingerprint:"same",selected:[2,0],paths:[{points:[0,2,1,2]}],
        observations:[-1,-.8,-1.01,null,-3,-2].map((energy_hartree,i)=>({
          symbols:i===4?["Ne"]:["He"],positions_angstrom:[[0,0,0]],energy_hartree,converged:i!==5,
          structure_id:String(i)}))};
      b.catalog.detail={summary:{label:"A",revision:"a"},manifest:{steps:[stage]}};
      b.selectResultStep(0);
      const curve=b.energySeries();
      b.pinResult(); b.showObservation(0);
      const valid=b.resultDifference();stage.basis="changed";const blocked=b.resultDifference();
      delete stage.basis;
      b.selectSeries("0");b.seekSeries(3);const repeat=[b.analysis.point,b.catalog.rowIndex];
      b.analysis.unit="ha";const absolute=b.energySeries().value;
      b.selectSeries("selected"); const selected=b.energySeries().data;
      stage.passthrough=true;const empty=b.energySeries().count;
      stage.passthrough=false;b.analysis.field="gibbs_hartree";
      const missing=b.resultDifference();b.pinResult(true);
      send({curve,valid,blocked,repeat,absolute,selected,empty,missing,pin:b.analysis.baseline});
    """
    )
    assert out["curve"]["value"] == 0
    assert out["curve"]["data"][0] == pytest.approx(0.01 * HARTREE_TO_KCALMOL)
    assert out["curve"]["data"][-3:] == [None, None, None]
    assert out["repeat"] == [3, 2] and out["absolute"] == -1.01 and out["selected"] == [-1.01, -1]
    assert "6.2751" in out["valid"] and "withheld" in out["blocked"]
    assert out["empty"] == 0 and "unavailable" in out["missing"] and out["pin"] is None


def test_cloud_review_is_local_and_aggregate_limit_blocks_confirmation():
    out = _run("""
      b.page="cloud";b.cloud.name="lab";
      b.compute.clouds=[{name:"lab",provider:"aws",region:"mock"}];
      const controls={policy:{workers:1},alerts:[],blocked:["Over the limit"],billing:{}};
      b.privateRequest=async (route,body)=>{
        calls.push([route,body.action]);
        if(body.action==="reference")return {controls,directory:"folder",approval:"x",workers:1};
        return controls;
      };
      await b.spendingPanel(); await b.cloudControl("reference");
      const blocked=b.cloudBlocked();b.cloud.confirmed=true;
      await b.cloudControl("alert");await b.cloudControl("inventory");await b.cloudControl("save");
      send({calls,blocked,notice:b.spending.note,prompts});
    """)
    assert out["blocked"] and "offline" in out["notice"]
    assert out["calls"] == [["cloud-controls", "profile"], ["cloud-controls", "reference"]]
    assert len(out["prompts"]) == 3


def test_project_empty_state_requires_a_completed_search_and_no_visible_revision():
    out = _run("""
      b.page="projects";b.team.project="restored";b.team.actor="local";
      const sample={revision:"first",title:"Example",kind:"workflow"};
      const request=deferred();
      b.teamCall=()=>request.promise;
      const show=()=>b.noTeamRecords();
      const states=[show()];
      const running=b.searchTeam();
      states.push(show());
      request.resolve({records:[],more:false,limit:10});
      await running;
      states.push(show());
      b.teamCall=async(action)=>action==="get"?{summary:sample,document:{kind:"workflow"}}:
        {records:[sample],more:false,limit:10};
      await b.searchTeam();
      states.push(show());
      b.team.records=[];
      states.push(show());
      b.teamCall=async()=>null;
      await b.searchTeam();
      states.push(show());
      send({states});
    """)
    assert out["states"] == [False, False, True, False, False, False]


def test_project_search_submits_visible_text_and_supersedes_only_outstanding_reads():
    result = _run("""
      const q={value:"missing"},kind={value:"workflow"};
      const form={elements:{namedItem:name=>name==="query"?q:kind}};
      b.page="projects";Object.assign(b.team,{project:"saved",query:"old",kind:"result"});
      const late=deferred(),seen=[];
      b.api=async(method,path,body,options)=>{
        calls.push([body.query,body.kind]);
        seen.push(options.signal);
        if(body.query==="missing")return await late.promise;
        return {records:[],more:false,limit:25};
      };
      const first=b.submitProjectSearch(form);
      const reading=[b.team.busy,b.team.lookup,!!b.team.reader];
      await b.submitProjectSearch(form);
      await b.submitProjectSearch(form,true);
      late.resolve({records:[{revision:"old"}],more:false,limit:25});await first;
      const cleared=[q.value,kind.value,b.team.submitted,seen[0].aborted,b.noTeamRecords()];
      b.team.busy=true;
      await b.submitProjectSearch(form);
      b.stopProjectRead();
      send({calls,reading,cleared,busy:b.team.busy});
    """)
    assert result["calls"] == [["missing", "workflow"], ["", None]]
    assert result["reading"][0] and result["reading"][2] and "missing" in result["reading"][1]
    assert result["cleared"] == ["", "", "", True, True] and result["busy"]


def test_project_read_timeout_cannot_repopulate_a_switched_view():
    result = _run("""
      const saved=setTimeout;
      let timeout;
      global.setTimeout=(callback,ms)=>{timeout=callback;return 123;};
      try {
        b.page="projects";b.team.project="study";
        const late=deferred();let signal;
        b.api=async(method,url,body,flags)=>{signal=flags.signal;return late.promise;};
        const pending=b.searchTeam();timeout();
        late.resolve({records:[{revision:"late"}],limit:25});await pending;
        const before=[signal.aborted,b.team.error,b.team.busy,b.team.records.length];
        b.api=async()=>({});await b.searchTeam();
        send({before,error:b.team.error});
      }finally{global.setTimeout=saved;}
    """)
    assert result["before"][0] and "timed out" in result["before"][1]
    assert result["before"][2:] == [False, 0] and "Invalid" in result["error"]


def test_energy_difference_in_kj_uses_relative_minimum_and_signed_pin():
    out = _run(
        "b.chemistry="
        + json.dumps(display_data())
        + """;
      b.page="results";
      const stage={number:1,engine:"demo",operation:"sp",charge:0,multiplicity:1,
        fingerprint:"same",selected:[1],paths:[{points:[1,0]}],
        observations:[-1,-.999].map((energy_hartree,i)=>({
          symbols:["He"],positions_angstrom:[[0,0,0]],energy_hartree,converged:true,
          structure_id:String(i)}))};
      b.catalog.detail={summary:{label:"A",revision:"a"},manifest:{steps:[stage]}};
      b.analysis.unit="kj";
      b.selectResultStep(0);
      const curve=b.energySeries();
      const higher=b.formatEnergy(curve.value)+" "+curve.unit;
      b.pinResult();b.showObservation(0);
      send({low:curve.low,data:curve.data,value:curve.value,higher,
        difference:b.resultDifference()});
    """
    )
    assert out["low"] == 0 and out["data"][0] == 0
    assert out["value"] == pytest.approx(0.001 * 2625.499639479163, rel=1e-12)
    assert out["higher"] == "2.6255 kJ/mol"
    assert " ".join(out["difference"].split()) == "Current \u2212 pinned -2.6255 kJ/mol"
