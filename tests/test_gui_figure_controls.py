"""Exercise the real desktop figure controls without a browser or network connection."""

from test_cluster_builder import _run

_SETUP = """
b.page="results"; b.desktopMode=true;
const d=b.figure;
const observations=["R","TS","P"].map((structure_id,i)=>({
    structure_id, energy_hartree:-20+i, symbols:["O","H","H"],
    positions_angstrom:[[0,0,0],[1,0,0],[0,1,0]],
    imaginary_freqs:i===1 ? [[3,-123]] : []
}));
const revision="a".repeat(64);
b.catalog.detail={summary:{label:"Test record",revision},manifest:{
    steps:[{number:1,fingerprint:"b".repeat(16),engine:"pyscf",observations}]
}};
b.catalog.stepIndex=0; b.catalog.loading=false;
b.catalogPost=async(channel,body)=>{
    calls.push({channel,body});
    if(channel==="figure/export")return {data:{path:"/test",files:["chart.svg"]}};
    return {data:{image:"image",approval:"test",result:{paths:body.spec.paths},spots:[]}};
};
b.figureOpen("reaction");
for(let i=0;i<3;i++){b.catalog.rowIndex=i;b.figureAdd();}
await b.figureRefresh();
"""


def test_figure_editor_and_reordering_use_archive_keys():
    result = _run(
        _SETUP
        + """
    const spec=b.figureSpec();
    b.figureEditPath("copy");b.figureFocus(1,1);
    b.catalog.rowIndex=2;b.figureAdd(true);
    const changed=b.figureSpec().paths[1].points[1].index;
    b.figureEditPath("remove");
    d.reviewed=true;
    d.drag=2;b.figureDrop(1);
    send({spec,changed,after:b.figureSpec(),channels:calls.map(x=>x.channel)});
    """
    )
    points = result["spec"]["paths"][0]["points"]
    assert [p["role"] for p in points] == ["reactant", "ts", "product"]
    assert points[1] == {"revision": "a" * 64, "step": 1, "index": 1, "label": "TS 1", "role": "ts"}
    assert result["changed"] == 2
    assert not result["after"]["reviewed_steps"]
    assert [p["index"] for p in result["after"]["paths"][0]["points"]] == [0, 2, 1]
    assert set(result["channels"]) == {"figure"}


def test_compare_first_requires_review_and_edits_invalidate_mapping():
    result = _run(
        _SETUP
        + """
    b.figureFocus(0,1);
    b.figureCompareFirst();
    const error=d.error;
    d.fit.mapping="1 3 2"; d.fit.confirmed=true; d.fit.subset="1,2,3"; d.fit.pair="1 2";
    const spec=b.figureSpec();
    b.figureSetFit("mobile");
    send({error,spec,confirmed:d.fit.confirmed,pair:d.fit.pair,submitted:calls.some(c=>c.body.spec.kind==="overlay")});
    """
    )
    assert "confirm" in result["error"]
    spec = result["spec"]
    assert (spec["fixed"]["index"], spec["mobile"]["index"]) == (0, 1)
    assert spec["mapping"] == [1, 3, 2] and spec["pair"] == [1, 2] and spec["subset"] == [1, 2, 3]
    assert not result["confirmed"] and result["pair"] == "" and not result["submitted"]


def test_latest_preview_wins_and_export_requires_current_settings_and_confirmation():
    result = _run(
        _SETUP
        + """
    const handler=b.catalogPost, old=deferred();
    b.catalogPost=()=>old.promise;
    const p=b.figureRefresh();
    b.catalogPost=handler;
    d.unit="kj"; await b.figureRefresh();
    old.resolve({data:{approval:"expired",image:"old",result:{}}}); await p;
    const marker=d.preview.approval;
    window.confirm=()=>false;await b.figureExport();
    window.confirm=()=>true;d.field="enthalpy_hartree";await b.figureExport();
    await b.figureRefresh(); await b.figureExport();
    b.staticMode=true; await b.figureExport();
    send({marker,submitted:calls.filter(x=>x.channel==="figure/export"),receipt:d.message});
    """
    )
    assert result["marker"] == "test"
    assert len(result["submitted"]) == 1
    body = result["submitted"][0]["body"]
    assert body["confirm"] and body["approval"] == "test"
    assert body["spec"]["unit"] == "kj" and body["spec"]["field"] == "enthalpy_hartree"
    assert "/test" in result["receipt"]
