"""Exercise first-frame projections and display-only sticks in the real library component."""

from __future__ import annotations

import json

import pytest
from test_cluster_builder import _run

from chemrefine import workflows
from chemrefine.gui.app import create_app
from chemrefine.gui.molecules import display_data


@pytest.mark.parametrize("desktop", [True, False])
def test_both_library_hosts_supply_the_same_display_radii(desktop):
    client = create_app(token="preview", desktop=desktop).test_client()
    data = client.get("/api/bootstrap", headers={"X-ChemRefine-Token": "preview"}).get_json()
    assert data is not None and data["chemistry"]["elements"] == display_data()["elements"]


def test_library_guides_use_three_dimensions_without_reordering_or_linking_fragments():
    result = _run(
        """
        const c={el:"C",x:1,y:1,z:1,radius:0.76};
        const points=[c,{...c,z:2.5},{...c,z:9},{...c,z:9.1},{...c,y:2,radius:null}];
        const before=JSON.stringify(points);
        const pairs=b.seedGuides(points);
        send({pairs,untouched:JSON.stringify(points)===before});
        """
    )
    assert result == {"pairs": [[0, 1]], "untouched": True}


def test_every_catalog_preview_and_first_frame_only():
    seeds = {r["id"]: r["xyz"] for r in workflows.previews()}
    seeds["first-frame"] = "2\nfirst\nC 0 0 0\nC 0 0 1.54\n1\nsecond\nO 1 0 0\n"
    seeds["invalid"] = "2\ninvalid\nC 0 0 NaN\nC 1 0 0"
    result = _run(
        "b.chemistry="
        + json.dumps(display_data())
        + ";const seeds="
        + json.dumps(seeds)
        + ";"
        + """
        const gradient={addColorStop(){}};
        let atoms, strokes, captions, start;
        const ctx={
          clearRect(){}, createRadialGradient:()=>gradient, createLinearGradient:()=>gradient,
          moveTo(x,y){start=[x,y]},lineTo(x,y){strokes.push([...start,x,y])},
          beginPath(){},stroke(){},arc(x,y,r){atoms.push([x,y,r])},fill(){},
          fillText(text){captions.push(text)},fillRect(){},strokeRect(){},save(){},restore(){},
        };
        b.$refs={seed:{width:880,height:340,getContext:()=>ctx}};
        const rows={};
        for (const [name,xyz] of Object.entries(seeds)) {
          atoms=[];strokes=[];captions=[];
          b.drawSeed(xyz);
          const valid=[...atoms,...strokes].flat().every(Number.isFinite);
          const visible=strokes.every(([x1,y1,x2,y2])=>{
            const at=(x,y)=>atoms.find(([a,b])=>a===x&&b===y);
            return Math.hypot(x1-x2,y1-y2)>at(x1,y1)[2]+at(x2,y2)[2];
          });
          rows[name]={atoms:atoms.length,links:strokes.length,valid,visible,captions};
        }
        send(rows);
        """
    )
    for key, xyz in seeds.items():
        row = result[key]
        assert row["valid"], key
        if not xyz or key == "invalid":
            assert row["atoms"] == row["links"] == 0
            continue
        count = int(xyz.splitlines()[0])
        if key.startswith("h3-"):
            # One H₂ pair in the full frame, repeated in the labeled magnified detail.
            assert row["atoms"] == 5 and row["links"] == 2
            assert len(row["captions"]) == 1 and "H\u2013H" in row["captions"][0]
            continue
        assert row["atoms"] == count and not row["captions"], key
        assert (row["links"] > 0) == (count > 1), key
    assert result["first-frame"]["links"] == 1
    for key, n in (("first-run", 9), ("pyscf-water", 2)):
        assert result[key]["links"] == n and result[key]["visible"]
