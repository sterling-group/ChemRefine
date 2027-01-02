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


def test_home_reaction_preview_keeps_both_fragments_and_works_after_rotation():
    """The rotatable Home card uses the real click example, not just the library drawing."""
    xyz = next(r["xyz"] for r in workflows.previews() if r["id"] == "transition-state")
    result = _run(
        "b.chemistry="
        + json.dumps(display_data())
        + ";const xyz="
        + json.dumps(xyz)
        + ";"
        + r"""
        b.page="home";b.library.rows=[{id:"transition-state",xyz}];
        const frames=[],gradient={addColorStop(){}};
        let frame;
        const ctx=new Proxy({
          scale(){frame={sticks:[],atoms:[]};frames.push(frame)},
          createLinearGradient(...pts){frame.sticks.push(pts);return gradient},
          createRadialGradient(){return gradient},
          arc(x,y,r){frame.atoms.push([x,y,r])}
        }, {get:(o,key)=>o[key]||(()=>{})});
        b.$nextTick=fn=>fn();
        b.$refs={homeImage:{getBoundingClientRect:()=>({width:540,height:200}),
            isConnected:true,offsetWidth:540,getContext:()=>ctx}};
        const draw=b.drawMolecule.bind(b);
        let pairs;
        b.drawMolecule=(id,data,...rest)=>{pairs=data.guides;draw(id,data,...rest)};
        b.chooseObjective("path");
        b.rotateStart("homeImage",{clientX:0,clientY:0,currentTarget:b.$refs.homeImage});
        b.rotateView("homeImage",{clientX:72,clientY:35});
        b.rotateEnd("homeImage",{type:"pointerup"});
        b.theme="dark";b.redrawScenes();
        const visible=frames[0].sticks.every(([x,y,u,v])=>{
          const at=(x,y)=>frames[0].atoms.find(([a,b])=>a===x&&b===y);
          return Math.hypot(x-u,y-v)>at(x,y)[2]+at(u,v)[2];
        });
        send({pairs,counts:frames.map(f=>[f.atoms.length,f.sticks.length]),
          visible,rotated:frames[0].sticks[0][0]!==frames[1].sticks[0][0],
          retained:JSON.stringify(frames[1])===JSON.stringify(frames[2]),
          unmodified:b.library.rows[0].xyz===xyz});
        """
    )
    assert result["counts"] == [[31, 32]] * 3
    pairs = {tuple(p) for p in result["pairs"]}
    # Atoms 1 to 17 are norbornene. The two reacting C-N distances are not existing bonds.
    assert len(pairs) == 32 and all((i < 17) == (j < 17) for i, j in pairs)
    assert result["visible"] and result["rotated"] and result["retained"] and result["unmodified"]


def test_home_and_library_share_first_frame_and_reject_invalid_positions():
    result = _run(
        "b.chemistry="
        + json.dumps(display_data())
        + ";"
        + r"""
        const rows=[];
        b.drawMolecule=(id,f)=>rows.push([id,f.symbols,f.positions,f.guides]);
        b.plotHomeSeed("3\nfirst\nH 0 0 0\nH 0 0 0.76\nH 0 0 100\n2\nother\nH 1 0 0\nH 2 0 0");
        b.plotHomeSeed("2\ninvalid\nC 0 0 0\nC 1 0 NaN");
        b.plotHomeSeed("2\ntruncated\nH 0 0 0");
        send({rows});
        """
    )
    assert result["rows"] == [
        ["homeImage", ["H"] * 3, [[0, 0, 0], [0, 0, 0.76], [0, 0, 100]], [[0, 1]]],
        ["homeImage", [], [], []],
        ["homeImage", [], [], []],
    ]


def test_archive_views_use_display_only_guides_and_respect_explicit_connectivity():
    out = _run(
        "b.chemistry="
        + json.dumps(display_data())
        + ";"
        + """
        const row={symbols:["C","O","O"],positions_angstrom:[[0,0,0],[1.3,0,0],[1.3,0,9]]};
        const saved=JSON.stringify(row),frames=[];
        b.drawMolecule=(id,f)=>frames.push([id,f.guides]);
        for (const id of ["resultImage","baselineImage","figureImage"]) b.plotGeometry(id,row,true);
        b.plotGeometry("resultImage",{...row,bonds:[]},true);
        send({frames,untouched:JSON.stringify(row)===saved});
        """
    )
    assert out["untouched"]
    assert out["frames"] == [
        ["resultImage", [[0, 1]]],
        ["baselineImage", [[0, 1]]],
        ["figureImage", [[0, 1]]],
        ["resultImage", []],
    ]
