"""Task names are for people, stable catalog identifiers for records and saved plans."""

import re

from test_gui_assets import INDEX
from test_role_builder import _exercise


def test_task_labels_and_reference_text_keep_codes_out_of_visible_bindings():
    html = INDEX.read_text(encoding="utf-8")
    assert not re.search(r"\bT\d{2}\b", html)
    assert html.count('x-text="roleName(code)"') == 4
    assert ':selected="library.role === item.id" x-text="item.name"' in html
    assert "'Details for ' + candidate.name" in html
    assert 'x-text="roleName(observation.role)"' in html
    assert 'x-text="roleText(port.condition)"' in html
    assert 'x-text="roleText(field.meaning)"' in html
    assert 'x-text="roleText(example.next_step)"' in html
    for leaked in (
        'x-text="candidate.id"',
        'x-text="node.role ',
        'x-text="optionRole.id"',
        'x-text="scientific.reference"',
        'x-text="[node.role,',
        "(picked.role||",
        "(block.node.role||",
    ):
        assert leaked not in html


def test_task_names_resolve_for_search_plan_details_and_explanations():
    result = _exercise("""
      const before=JSON.stringify(b.schema.roles);
      const names=b.matchedRoles().map(row=>b.roleName(row.id));
      const examples=b.schema.roles.roles.flatMap(r=>[...r.inputs,...r.outputs])
        .map(p=>b.roleText(p.condition));
      const id=add("T34");
      const label=b.roleNodeTitle(id);
      b.inspectRole("T34");
      b.showPage=async page=>{b.page=page};
      await b.exploreTask("T34");
      const query=b.scientific.query;
      const found=b.matchedRoles().map(row=>row.id);
      b.graph.filter=query;
      const graph=b.graphList().map(row=>row.id);
      b.library.rows=[{id:"demo",roles:["T34"]}];
      b.library.query=query;
      console.log(JSON.stringify({names,examples,label,query,found,graph,
        sequence:b.librarySequence(b.chosenWorkflow()),
        preserved:b.cfg.role_plan.nodes[0].role,
        reference:b.scientific.reference,
        unchanged:JSON.stringify(b.schema.roles)===before,
        message:b.roleText("T34 requires D01, then T35."),
        xyz:["T50","T51","T34"].map(code=>b.roleAcceptsXYZ(code)),
        missing:b.roleName("T99")}));
    """)
    name = "Localize orbitals and extract integrals"
    assert name in result["names"] and result["query"] == result["sequence"] == name
    assert result["label"] == "1 · " + name
    assert result["found"] == result["graph"] == ["T34"]
    assert result["unchanged"] and result["preserved"] == result["reference"] == "T34"
    assert result["xyz"] == [True, True, False]
    assert name in result["message"] and "D01" in result["message"]
    for text in result["names"] + result["examples"] + [result["message"], result["missing"]]:
        assert not re.search(r"\bT\d{2}\b", text)
