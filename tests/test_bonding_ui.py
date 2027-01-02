"""Keep desktop examples executable and comparison references scoped to their analysis."""

from __future__ import annotations

import json

from test_gui_assets import STATIC, _run_in_node

from chemrefine.gui.bonding_tables import table_data

_SCRIPT = """
const b=bondingStudio(),s=b.bonding;
b.page="bonding";b.desktopMode=true;
b.$nextTick=async()=>{};
const send=value=>console.log(JSON.stringify(value));
"""


def run(script):
    source = "\n".join((STATIC / f).read_text() for f in ("visuals.js", "bonding.js"))
    return json.loads(_run_in_node(source + "\n(async()=>{" + _SCRIPT + script + "})();"))


def test_examples_match_their_desktop_schemas():
    methods = run("send(s.methods)")
    assert len(methods) == 8
    for method in methods:
        data = table_data(method["key"], method["sample"])
        assert len(data["rows"]) > 1
        assert set(method.get("together", ())) <= set(data["numeric"])


def test_reordered_comparison_does_not_align_by_position_or_keep_stale_labels():
    data = run("""
        s.kind="occupations";
        b.studioPost=async(path,body)=>({
          columns:["Orbital","Occupation"],numeric:[1],
          rows:body.text==="A"?[["x",1.2],["y",1.5]]:[["y",1],["x",2],["other",0]],
          digest:body.text
        });
        b.bondingEdit("A"); await b.bondingAnalyze();await b.bondingPin();
        b.bondingEdit("B"); await b.bondingAnalyze();
        const pairs=b.bondingDisplayRows(), current=b.bondingSpec();
        b.bondingTable().filter="other";
        const filtered=b.bondingSpec(),records=b.bondingRecords();
        b.bondingEdit("PRIVATE");
        send({pairs,records,current,filtered,cleared:b.bondingTable().result===null,
           draft:b.bondingDraft()});
    """)
    assert data["pairs"] == [["y", 1, 1.5, -0.5], ["x", 2, 1.2, 0.8], ["other", 0, None, None]]
    assert data["current"]["rows"][0] == ["y", 1, 1.5]
    assert data["filtered"]["rows"] == [["other", 0, None]]
    assert data["cleared"] and "PRIVATE" not in json.dumps(data)
    assert [r["data"]["digest"] for r in data["records"]] == ["B", "A"]


def test_restore_discards_pending_and_private_field_material():
    data = run("""
        let finish;
        b.studioPost=async()=>new Promise(resolve=>{finish=resolve;});
        const pending=b.bondingOpen();
        b.bondingRestore({kind:"not allowed",volume:"elf"});
        finish({rows:[],digest:"stale"});await pending;
        s.field.info={digest:"xyz",shape:[3,3,3],method:"test",kind:"elf",
          source:"Imported cube",approval:"PRIVATE",token:"PRIVATE",data:"PRIVATE"};
        s.field.folder="PRIVATE";
        send({busy:s.busy,records:b.bondingRecords(),draft:b.bondingDraft()});
    """)
    assert not data["busy"] and len(data["records"]) == 1
    assert data["draft"] == {"view": "table", "volume": "elf", "kind": "strain"}
    assert "PRIVATE" not in json.dumps(data) and "stale" not in json.dumps(data)
