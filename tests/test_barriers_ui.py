"""Exercise the composed desktop's path review, study capture and Discovery assignment."""

from __future__ import annotations

import json

import pytest
from test_barriers import _run, _spec
from test_gui_assets import _run_component_in_node

from chemrefine.gui import barriers, discovery


def _review_flow(script):
    run = _run()
    spec = _spec(run)
    data = barriers.analyze(barriers.Comparison.model_validate(spec), lambda _: run)
    design = {"metal": "Ni", "ligand": "dppe", "group": "keep", "spin": "1"}
    inputs = json.dumps(
        {
            "report": data,
            "profile": spec["profile"],
            "design": design,
            "view": discovery.design(design),
        }
    )
    js = """
    const b=builder(), h=b.hub,s=b.barriers,caseRow=inputs.view.rows[0];
    h.d=inputs.design;h.view=inputs.view;
    b.figure.preview={spec:inputs.profile};
    b.barrierFrom('results');
    Object.assign(s.states[0].conditions,inputs.report.spec.conditions[0]);
    b.barrierFill();
    const called=[];
    const send=x=>console.log(JSON.stringify(x));
    const assign=async()=>{
      s.checked=true;
      await b.barrierReview();
      s.candidate=caseRow.id;
      await b.barrierAssign();
    };
    b.studioPost=async(route,data)=>{
      called.push(route);
      if(route==='barriers/example')return {report:{example:true}};
      if(route==='barriers/review')return {approval:"window",report:inputs.report};
      if(route==='barriers/assign')return {source:"test evidence",id:data.candidate.id,
        barrier:inputs.report.channels[data.selected].barrier,
        selectivity:inputs.report.channels[data.selected].selectivity};
      throw new Error("Unexpected route");
    };
    """
    return json.loads(
        _run_component_in_node("(async()=>{const inputs=" + inputs + ";" + js + script + "})();")
    )


def test_barrier_transfer_preserves_csv_schema_and_report_identity():
    result = _review_flow("""
      window.confirm=()=>true;
      b.hubRank=async()=>{};
      h.project={};
      let captured;
      b.hubChange=async(action,x)=>{captured=x.items[0];};
      await assign();
      await b.barrierSave();
      send({count:s.states.length,shared:s.states[3].conditions.temperature,
        result:h.d,called,captured,digest:inputs.report.digest});
    """)
    assert result["count"] == 5 and result["shared"] == 300
    assert result["called"] == ["barriers/review", "barriers/assign"]
    assert result["captured"]["data"]["digest"] == result["digest"]
    assert "window" not in json.dumps(result["captured"])
    entry = discovery.design(result["result"])["rows"][0]
    assert entry["barrier"] == pytest.approx(55.0)
    assert entry["selectivity"] == pytest.approx(200 / 3)
    assert entry["source"] == "test evidence"


def test_no_transfer_on_replaced_source_example_or_cancelled_consent():
    result = _review_flow("""
      window.confirm=()=>false;
      await assign();
      window.confirm=()=>true;
      h.sample=true;
      await b.barrierAssign();
      h.sample=false;
      b.figure.preview=null;
      await b.barrierAssign();
      const stale=b.barrierValid();
      await b.barrierReview(true);
      await b.barrierAssign();
      send({stale,demo:b.barrierValid(),called,assigned:!!h.d.observations});
    """)
    assert result == {
        "stale": False,
        "demo": False,
        "called": ["barriers/review", "barriers/example"],
        "assigned": False,
    }


def test_changed_design_during_review_cannot_overwrite_observations():
    result = _review_flow("""
      window.confirm=()=>true;
      const previous=b.studioPost;
      b.studioPost=async(route,data)=>{
        if(route==='barriers/assign')h.d.observations="new content";
        return previous(route,data);
      };
      await assign();
      send({error:s.error,csv:h.d.observations});
    """)
    assert result["csv"] == "new content" and "changed" in result["error"]
