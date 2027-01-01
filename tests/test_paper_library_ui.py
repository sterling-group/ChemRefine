"""Exercise the Desktop publication navigator against a small, offline catalog."""

from test_cluster_builder import _run

_ROWS = """
const demo = {id:"demo",title:"Tutorial",engines:["xtb"],doi:"example",operations:["sp"]};
const item = {id:"heme",title:"Heme",category:"Sterling Lab",engines:["orca"],roles:["T05"],
  doi:"10.1021/sulfur",authors:"Wang",paper:"sulfur",paper_title:"Iron carbene transfer",
  publication:"JACS 2026",case:"J1",case_title:"Insertion",also_in:["J2"],method:"ωB97X"};
b.library.rows = [
  {id:"water",engines:["pyscf"],title:"Water"}, demo, item,
  {...item,id:"doyle",title:"Doyle",case:"J2",case_title:"Rearrangement",also_in:[],gpu:true},
  {id:"h3-pyscf",title:"CASSCF",paper:"hydrogen",paper_title:"Hydrogen transfer",case:"H3",
   case_title:"Barrier",engines:["pyscf"],publication:"arXiv preprint 2026",doi:"10.48550/test",
   suggested_folder:"~/ChemRefine-h3-pyscf",method:"r²SCAN",version:"1.0.0"},
];
b.setLibraryScope("Paper examples");
const keys=()=>b.workflowMatches().map(row=>row.id);
"""


def test_publication_counts_and_cross_case_inputs_include_original_tutorials_once():
    result = _run(
        _ROWS
        + """
        const papers=b.publicationGroups().map(row=>[row.id,row.count]);
        const summary=b.publicationSummary(),all=keys();
        b.selectPublication("sulfur");
        const cases=b.publicationCases().map(row=>[row.id,row.title,row.count]);
        b.selectPublicationCase("J2");
        const shared=keys();
        b.selectPublication("tutorials");
        const original=keys();
        b.setLibraryScope("CPU only");
        send({papers,summary,all,cases,shared,original,cpu:keys()});
        """
    )
    assert result == {
        "papers": [["sulfur", 2], ["hydrogen", 1], ["tutorials", 1]],
        "summary": "2 sources · 3 cases · 3 calculations",
        "all": ["heme", "doyle", "h3-pyscf", "demo"],
        "cases": [["J1", "Insertion", 1], ["J2", "Rearrangement", 2]],
        "shared": ["heme", "doyle"],
        "original": ["demo"],
        "cpu": ["water", "demo", "heme", "h3-pyscf"],
    }


def test_case_filter_and_search_update_preview_without_reusing_past_destination():
    result = _run(
        _ROWS
        + """
        b.refreshLibrary();
        b.library.destination="~/first";
        b.selectWorkflow("doyle");
        const cleared=b.library.destination;
        b.library.destination="~/second";
        b.selectPublicationCase("H3");
        b.library.query="preprint r2scan 10.48550";
        b.refreshLibrary();
        const next=[b.library.paper,b.library.preview.id,b.library.destination];
        b.library.starter=JSON.stringify(b.cfg);
        b.api=async(method,url,body)=>{calls.push([method,url,body]);return null;};
        await b.copyExample();
        b.library.engine="orca";
        b.refreshLibrary();
        const empty=b.library.preview;
        b.resetLibraryFilters();
        b.library.query="wb97x carbene Wang";
        b.library.role="T05";
        b.refreshLibrary();
        send({cleared,next,calls,empty,filtered:b.library.matches.map(row=>row.id)});
        """
    )
    assert result["cleared"] == "" and result["empty"] is None
    assert result["next"] == ["hydrogen", "h3-pyscf", ""]
    assert result["calls"] == [
        [
            "POST",
            "/api/workflows/copy",
            {
                "identifier": "h3-pyscf",
                "version": "1.0.0",
                "destination": "~/ChemRefine-h3-pyscf",
            },
        ]
    ]
    assert result["filtered"] == ["heme", "doyle"]
