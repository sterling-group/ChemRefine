"""Transition-metal coordination graph invariants on the authenticated desktop routes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from rdkit import Chem

from chemrefine.errors import ConfigError
from chemrefine.gui import sketch
from chemrefine.gui.app import create_app
from chemrefine.scientific.inputs import iter_frames

_SITE = "http://127.0.0.1:8749"
_HEADERS = {"Origin": _SITE, "X-ChemRefine-Token": "test"}
# Synthetic cis geometry with all hydrogens placed. The dative edges deliberately
# point to a metal with a smaller index than each donor.
_COMPLEX: dict[str, Any] = {
    "symbols": ["Pt", "Cl", "Cl", "N", "N"] + ["H"] * 6,
    "positions": [
        [0, 0, 0],
        [2.3, 0, 0],
        [0, 2.3, 0],
        [-2, 0, 0],
        [0, -2, 0],
        [-2.4, 0.9, 0],
        [-2.4, -0.5, 0.8],
        [-2.4, -0.5, -0.8],
        [0.9, -2.4, 0],
        [-0.5, -2.4, 0.8],
        [-0.5, -2.4, -0.8],
    ],
    "charges": [2, -1, -1] + [0] * 8,
    "bonds": [[3, i, 1] for i in range(5, 8)] + [[4, i, 1] for i in range(8, 11)],
    "dative": [[1, 0], [2, 0], [3, 0], [4, 0]],
    "multiplicity": 1,
}
_AMMINE = {
    "symbols": ["N", "Cu"],
    "positions": [[0, 0, 0], [2, 0, 0]],
    "charges": [0, 2],
    "bonds": [],
    "dative": [[0, 1]],
}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Keep the application and sketch artifacts isolated."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CHEMREFINE_HOME", str(tmp_path / "app"))
    return create_app(token="test", desktop=True).test_client()


def _post(client, route, status=200, **payload):
    response = client.post("/api/sketch/" + route, json=payload, base_url=_SITE, headers=_HEADERS)
    assert response.status_code == status, response.text[:200]
    return response.get_json()


def _inspect(client, g, status=200):
    return _post(client, "edit", status, graph=g, action="inspect")


def test_metals_and_nonmetals():
    centres = ("Sc", "Co", "Zn", "Y", "Rh", "Cd", "La", "Lu", "W", "Pt", "Au", "Hg")
    nonmetals = ("H", "Ca", "Rb", "Sr", "Al", "Ga", "Ce", "Ba", "Tl", "Cl", "X")
    assert all(map(sketch.is_metal, centres))
    assert not any(map(sketch.is_metal, nonmetals))


@pytest.mark.parametrize(
    "patch",
    [
        {"connectivity": "none"},
        {"connectivity": "inferred"},
        {"dative": [[0, 0]]},
        {"dative": [[1, 0]]},
        {"dative": [[0, 3]]},
        {"dative": [[0, -1]]},
        {"dative": [[True, 1]]},
        {"dative": [[0, 1], [0, 1]]},
        {"dative": [[0, 1, 1]]},
        {"bonds": [[1, 0, 1]]},
        {"symbols": ["Fe", "Pd"]},
        {"symbols": ["N", "P"]},
        {"multiplicity": 0},
        {"multiplicity": True},
        {"multiplicity": 22},
        {"multiplicity": 1.5},
    ],
)
def test_malformed_coordination_rejected_before_native_chemistry(client, patch):
    _inspect(client, _AMMINE | patch, 400)


def test_nonmetal_default_remains_unchanged(client):
    state = _post(client, "import", format="smiles", text="N")
    assert "multiplicity" not in state["graph"]
    assert "dative" not in state["graph"]
    saved = sketch.Graph.model_validate_json(json.dumps(state["graph"])).model_dump()
    assert "multiplicity" not in saved and "dative" not in saved


def test_metal_does_not_acquire_implicit_h_or_reduce_dative_to_single(client):
    state = _inspect(client, _AMMINE)
    assert state["valid"] and state["formula"] == "H3CuN+2"
    assert state["implicit_h"] == 3 and state["graph"]["bonds"] == []
    assert "->" in state["smiles"] or "<-" in state["smiles"]
    assert not _inspect(client, _AMMINE | {"multiplicity": 2})["approval"]
    single = dict(_COMPLEX, bonds=_COMPLEX["bonds"] + [[3, 0, 1]], dative=[[1, 0], [2, 0], [4, 0]])
    state = _inspect(client, single)
    assert not state["valid"] and not state["approval"]
    assert "dative" in " ".join(state["warnings"])


def test_multiplicity_and_charge_approval_do_not_assign_atomic_spin(client, tmp_path):
    draft = _inspect(client, dict(_COMPLEX, multiplicity=2))
    assert draft["valid"] and not draft["approval"]
    assert "electron count" in " ".join(draft["warnings"])
    state = _inspect(client, dict(_COMPLEX, multiplicity=3))
    assert state["approval"]
    params = {"confirm": True, "folder": str(tmp_path), "approval": state["approval"]}
    _post(client, "export", 400, graph=_COMPLEX, **params)
    _post(client, "export", 400, graph=dict(state["graph"], dative=[[3, 0], [4, 0]]), **params)
    save = _post(client, "export", graph=state["graph"], **params)
    folder = Path(save["path"])
    record = json.loads((folder / "sketch.json").read_text())
    assert record["multiplicity"] == record["graph"]["multiplicity"] == 3
    assert record["graph"]["dative"] == _COMPLEX["dative"]
    assert not any(row["radical_electrons"] for row in record["atom_annotations"])
    xyz = (folder / "molecule.xyz").read_bytes()
    frame = next(iter_frames("molecule.xyz", xyz))
    assert frame.multiplicity == 3 and frame.charge == 0
    imported = _post(client, "import", format="xyz", text=xyz.decode())
    assert imported["graph"]["multiplicity"] == 3 and not imported["approval"]
    assert "dative" not in imported["graph"]
    for fmt in ("mol", "sdf"):
        text = (folder / f"molecule.{fmt}").read_text()
        assert "V3000" in text and "RAD=" not in text
        check = Chem.MolFromMolBlock(text, removeHs=False)
        edges = [
            [b.GetBeginAtomIdx(), b.GetEndAtomIdx()]
            for b in check.GetBonds()
            if b.GetBondType() == Chem.BondType.DATIVE
        ]
        assert edges == _COMPLEX["dative"]
        replay = _post(client, "import", text=text, format=fmt)
        assert replay["graph"]["bonds"] == state["graph"]["bonds"]
        assert replay["graph"]["dative"] == edges
        assert replay["graph"]["positions"] == _COMPLEX["positions"]
        assert replay["graph"]["charges"] == _COMPLEX["charges"]
        assert replay["graph"].get("multiplicity") == (3 if fmt == "sdf" else None)
        assert replay["approval"] and replay["formula"] == state["formula"]
    _post(
        client,
        "import",
        400,
        format="sdf",
        text=text.replace("MULTIPLICITY>\n3", "MULTIPLICITY>\n3a"),
    )
    _post(
        client,
        "import",
        400,
        format="sdf",
        text=text.replace("$$$$", ">  <CHEMREFINE_MULTIPLICITY>\n1\n\n$$$$"),
    )
    _post(
        client, "import", 400, format="mol", text=text.replace("M  V30 9 9 4 1", "M  V30 9 1 4 1")
    )


def test_dative_roundtrip_validation_precedes_any_write(client, tmp_path, monkeypatch):
    reviewed = _inspect(client, _COMPLEX)
    monkeypatch.setattr(Chem, "MolFromMolBlock", lambda *a, **kw: None)
    result = _post(
        client,
        "export",
        400,
        graph=reviewed["graph"],
        approval=reviewed["approval"],
        confirm=True,
        folder=str(tmp_path),
    )
    assert "directed" in result["error"] and not list(tmp_path.glob("ChemRefine-*"))


def test_review_metadata_survives_movement_and_spin_changes_only(client):
    with client.application.app_context():
        g = sketch.Graph.model_validate_json(json.dumps(_COMPLEX))
        with pytest.raises(ConfigError):
            sketch.reseal(g, [])
        attrs = [(True, 0, 0, i + 1) for i in range(len(g.symbols))]
        sealed = sketch.reseal(g, attrs).model_dump(exclude_none=True, mode="json")
    sealed["positions"][3] = [-2.1, -0.0, 0]
    updated = _inspect(client, dict(sealed, multiplicity=3))
    assert ":4" in updated["smiles"] and "-0.0" not in json.dumps(updated["graph"]["positions"])
    assert updated["approval"]
    broken = _inspect(client, dict(sealed, dative=sealed["dative"][1:]))
    assert ":4" not in broken["smiles"]
    assert "Topology changed" in " ".join(broken["warnings"])


def test_unsupported_metal_operations_and_implicit_generation_leave_original_untouched(client):
    before = _inspect(client, _COMPLEX)
    for action in ("clean", "generate", "add-h", "remove-h", "infer"):
        error = _post(client, "edit", 400, action=action, graph=_COMPLEX)
        assert "metal" in error["error"]
    _post(client, "import", 400, format="xyz", text="1\n\nFe 0 0 0\n", infer=True)
    _post(client, "import", 400, format="smiles", text="[NH3]->[Cu+2]")
    assert _inspect(client, _COMPLEX) == before
