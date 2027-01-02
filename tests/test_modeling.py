"""Exercise modeling through the authenticated desktop, including independent numerical checks."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from test_gui_assets import _node_or_skip

from chemrefine.gui import modeling
from chemrefine.gui.app import create_app

SITE = "http://127.0.0.1:8311"
HEAD = {"Origin": SITE, "X-ChemRefine-Token": "local"}
WATER = {
    "symbols": ["O", "H", "H"],
    "positions": [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.94, 0]],
    "bonds": [[0, 1, 1], [0, 2, 1]],
}
SALT = """data_salt
_cell_length_a 5.64
_cell_length_b 5.64
_cell_length_c 5.64
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_IT_number 225
loop_
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Na 0 0 0 1
Cl .5 .5 .5 1
"""


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return create_app(token="local", desktop=True).test_client()


def post(client, action, status=200, **kwargs):
    r = client.post("/api/modeling/" + action, json=kwargs, base_url=SITE, headers=HEAD)
    assert r.status_code == status, r.text[:400]
    assert r.cache_control.no_store
    return r.get_json()


def smiles(client, text):
    reply = client.post(
        "/api/sketch/import", json={"format": "smiles", "text": text}, base_url=SITE, headers=HEAD
    )
    assert reply.status_code == 200, reply.text[:400]
    return reply.get_json()["graph"]


def test_gate_and_no_file_input(client):
    for headers, code in [({}, 401), ({**HEAD, "Origin": "http://wrong"}, 400)]:
        r = client.post(
            "/api/modeling/inspect", json={"graph": WATER}, base_url=SITE, headers=headers
        )
        assert r.status_code == code
    post(create_app(token="local").test_client(), "inspect", 400, graph=WATER)
    post(client, "inspect", 400, graph=WATER, filename="/tmp/model.xyz")
    post(client, "cif", 400, filename="/tmp/model.cif")
    # Unknown operations are not registered.
    assert (
        client.post(
            "/api/modeling/unavailable", json={"graph": WATER}, base_url=SITE, headers=HEAD
        ).status_code
        == 404
    )


def test_drag_and_joint_restraints(client):
    g = smiles(client, "CCCO")
    g["positions"][0][1] += 0.3
    preview = post(client, "relax", graph=g, pin=0, preview=True)
    assert preview["positions"][0] == g["positions"][0]
    assert preview["positions"][1:] != g["positions"][1:]
    constraints = [
        {"ids": list(range(k)), "target": value} for k, value in ((2, 1.45), (3, 105), (4, 60))
    ]
    result = post(client, "relax", graph=g, pin=0, constraints=constraints)
    assert result["field"] in ("MMFF94", "UFF")
    pos = np.array(result["graph"]["positions"])
    assert pos[0].tolist() == g["positions"][0]
    assert np.linalg.norm(pos[0] - pos[1]) == pytest.approx(1.45, abs=0.02)
    a, b, c = pos[0] - pos[1], pos[2] - pos[1], pos[3] - pos[2]
    angle = math.degrees(math.atan2(np.linalg.norm(np.cross(a, b)), a @ b))
    assert angle == pytest.approx(105, abs=0.5)
    axis = b / np.linalg.norm(b)
    v = a - (a @ axis) * axis
    w = c - (c @ axis) * axis
    torsion = math.degrees(math.atan2(np.cross(axis, v) @ w, v @ w))
    assert torsion == pytest.approx(60, abs=0.5)
    assert result["residuals"][2]["residual"] == pytest.approx(torsion - 60, abs=1e-6)
    for ids in ([0, 0], [1, 2, 250], [0, 1, 2, 3, 4]):
        post(client, "relax", 400, graph=g, constraints=[{"ids": ids, "target": 1}])
    post(client, "relax", 400, graph=g, pin=256)
    post(
        client, "relax", 400, graph=g, constraints=[constraints[0], {"ids": [1, 0], "target": 1.7}]
    )
    post(client, "relax", 400, graph={**WATER, "symbols": ["Fe", "H", "H"]})
    post(client, "relax", 400, graph={**WATER, "symbols": ["C", "H", "H"]})


@pytest.mark.parametrize(
    ("text", "ids", "labels"), [("C[C@H](F)O", [1], "RS"), ("F/C=C/Cl", [1, 2], "EZ")]
)
def test_2d_and_stereo_roundtrip(client, text, ids, labels):
    g = smiles(client, text)
    view = post(client, "inspect", graph=g)
    assert view["graph"]["positions"] == g["positions"]
    assert len(view["layout"]) == len(g["symbols"])
    if len(ids) == 1:
        assert view["wedges"]
    first = view["stereo"][0]["label"]
    assert first in labels
    other = labels.replace(first, "")
    changed = post(client, "stereo", graph=g, ids=ids, label=other)
    assert changed["stereo"] == [{"ids": ids, "label": other}]
    assert changed["smiles"] != view["smiles"]
    back = post(client, "stereo", graph=changed["graph"], ids=ids, label=first)
    assert back["smiles"] == view["smiles"]
    post(client, "stereo", 400, graph=g, ids=[250], label="R")


def test_symmetry_projection_and_isotopic_exclusion(client):
    ops = post(client, "symmetry", graph=WATER, tolerance=0.05)["operations"]
    index = next(i for i, op in enumerate(ops) if op["name"] == "C2")
    assert any(op["name"] == "Mirror" for op in ops)
    result = post(client, "symmetry", graph=WATER, tolerance=0.05, operation=index)
    p, q, r = result["graph"]["positions"]
    assert math.dist(p, q) == pytest.approx(math.dist(p, r), abs=1e-8)
    isotope = {**WATER, "isotopes": [0, 0, 2]}
    ops = post(client, "symmetry", graph=isotope, tolerance=0.05)["operations"]
    assert all(op["name"] != "C2" for op in ops)
    post(client, "symmetry", 400, graph=isotope, tolerance=0.05, operation=63)


@pytest.mark.parametrize(("liquid", "size"), [("water", 3), ("acetonitrile", 6)])
def test_finite_shell_is_reproducible_and_clear(client, liquid, size):
    args = {"graph": WATER, "solvent": liquid, "count": 4, "seed": 72, "thickness": 2.5}
    a = post(client, "solvate", **args)
    assert post(client, "solvate", **args)["graph"] == a["graph"]
    assert a["graph"]["positions"][:3] == WATER["positions"]
    assert a["contacts"]["count"] == 0
    assert len(a["graph"]["symbols"]) == size * 4 + 3
    post(client, "solvate", 400, **{**args, "count": 65})


def test_periodic_roundtrip_and_minimum_image(client, tmp_path):
    crystal = post(client, "cif", text=SALT, repeat=[2, 1, 1])
    assert len(crystal["graph"]["symbols"]) == 16
    assert crystal["cell"][0] == pytest.approx([11.28, 0, 0])
    data = {k: crystal[k] for k in ("graph", "cell")}
    post(client, "relax", 400, **data)
    out = post(client, "export", kind="cif", folder=str(tmp_path), confirm=True, **data)
    new = post(client, "cif", text=(Path(out["path"]) / "modeling.cif").read_text())
    assert new["cell"] == crystal["cell"]
    assert new["graph"]["symbols"] == crystal["graph"]["symbols"]
    empty = {
        "symbols": ["O", "O"],
        "positions": [[0, 0, 0], [11.18, 0, 0]],
        "bonds": [],
        "connectivity": "none",
    }
    assert not post(client, "inspect", graph=empty)["contacts"]["count"]
    pair = post(client, "inspect", graph=empty, cell=crystal["cell"])["contacts"]["pairs"][0]
    assert pair["distance"] == pytest.approx(0.10)
    post(client, "cif", 400, text=SALT, repeat=[5, 5, 5])
    no_identity = SALT.replace(
        "_space_group_IT_number 225", "loop_\n_space_group_symop_operation_xyz\n'-x,-y,-z'"
    )
    post(client, "cif", 400, text=no_identity)
    for bad in (SALT + SALT, SALT.replace(".5 1", ".5 0.5"), SALT.replace("225", "912"), "bad"):
        post(client, "cif", 400, text=bad)


@pytest.mark.parametrize("kind", ["png", "torsion", "turntable"])
def test_programmatic_figure_and_rigid_motion(client, kind, tmp_path):
    args = {"graph": smiles(client, "CCCO"), "kind": kind, "folder": str(tmp_path), "width": 1024}
    if kind == "torsion":
        post(client, "export", 400, **args, confirm=True, torsion=[0, 1, 3, 2])
        args["torsion"] = [0, 1, 2, 3]
    post(client, "export", 400, **args, confirm=False)
    post(client, "export", 400, **args, confirm=True, camera=[[1, 0, 0]] * 3)
    assert not list(tmp_path.glob("ChemRefine-modeling-*"))
    path = Path(post(client, "export", **args, confirm=True)["path"])
    metadata = json.loads((path / "modeling.json").read_text())
    assert "hints" not in metadata["graph"] and "folder" not in metadata
    with Image.open(path / ("modeling.png" if kind == "png" else "modeling.gif")) as image:
        assert image.size == ((1024, 768) if kind == "png" else (640, 480))
        assert image.getpixel((0, 0)) == image.getpixel((image.width - 1, 0))
        if kind == "png":
            assert len(np.unique(np.asarray(image)[:, :, 0])) > 30
        else:
            assert image.n_frames == 36
            first = image.convert("RGB").tobytes()
            image.seek(8)
            assert image.convert("RGB").tobytes() != first


def test_modeling_draft_rebinds_annotations(client):
    g = smiles(client, "[13CH3:1]O")
    with client.application.app_context():
        clean = modeling.portable_draft({"graph": g}, resume=False)
        assert clean["graph"]["hints"]["identity"] == "0" * 64
        original = modeling.portable_draft(clean, resume=True)
        assert original["graph"]["hints"] == g["hints"]


def test_modeling_draft_undo_and_record_isolation_in_node():
    static = Path(modeling.__file__).parent / "static"
    code = "\n".join((static / name).read_text() for name in ["design.js", "modeling.js"])
    code += """
    function molecularScene(){return {fit(){}}}
    const assert=require("node:assert/strict");
    const app=modelingStudio();
    app.studioPost=async(_,body)=>body;
    app.ms={rev:1,g:"""
    code += (
        json.dumps(WATER)
        + """};
    (async()=>{
      await app.modelingOpen();
      app.modelingSelect([0,1]);
      app.md.target=1.1;app.modelingConstrain();
      assert.equal(app.md.constraints[0].target,1.1);
      app.modelingSelect([1,0]); app.md.target=1.3; app.modelingConstrain();
      assert.equal(app.md.constraints.length,1);
      await app.modelingUndo();
      assert.equal(app.md.constraints[0].target,1.1);
      await app.modelingUndo(true);
      assert.equal(app.md.constraints[0].target,1.3);
      app.md.folder="/never/record";
      const records=app.modelingRecords();
      assert(!JSON.stringify(records).includes("never"));
      app.modelingRestore(null);assert.equal(app.modelingDraft(),null);
      app.modelingRestore(records[0].data);
      assert.equal(app.md.constraints[0].target,1.3);
    })().catch(e=>{console.error(e);process.exitCode=1});
    """
    )
    subprocess.run([_node_or_skip("test modeling drafts"), "-e", code], check=True, timeout=15)
