"""Metal topology tests through the authenticated 3D editor and RDKit interchange."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from rdkit import Chem

from chemrefine.gui import sketch
from chemrefine.gui.app import create_app

_SITE = "http://127.0.0.1:8752"
_HEADERS = {"Origin": _SITE, "X-ChemRefine-Token": "test"}
_ETA: dict[str, Any] = {
    "symbols": ["Fe", "C", "C"],
    "positions": [[0, 0, 1.8], [-0.65, 0, 0], [0.65, 0, 0]],
    "bonds": [[1, 2, 2]],
    "haptic": [{"metal": 0, "atoms": [1, 2]}],
}
_INLINE = """
     RDKit          3D

  0  0  0  0  0  0  0  0  0  0999 V3000
M  V30 BEGIN CTAB
M  V30 COUNTS 4 2 0 0 0
M  V30 BEGIN ATOM
M  V30 1 C -0.65 0 0 0
M  V30 2 * 0 0 0 0
M  V30 3 Fe 0 0 1.8 0
M  V30 4 C 0.65 0 0 0
M  V30 END ATOM
M  V30 BEGIN BOND
M  V30 1 2 1 4
M  V30 2 9 2 3 ENDPTS=(2 4 1) ATTACH=ALL
M  V30 END BOND
M  V30 END CTAB
M  END
"""


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CHEMREFINE_HOME", str(tmp_path / "app"))
    return create_app(token="test", desktop=True).test_client()


def post(client, route, status=200, **kwargs):
    res = client.post("/api/sketch/" + route, base_url=_SITE, headers=_HEADERS, json=kwargs)
    assert res.status_code == status, res.text[:125]
    return res.get_json()


def inspect(client, graph, status=200):
    return post(client, "edit", status, graph=graph, action="inspect")


def save(client, state, folder, status=200):
    return post(
        client,
        "export",
        status,
        graph=state["graph"],
        folder=str(folder),
        confirm=True,
        approval=state["approval"],
    )


def ring(symbols, n, charge):
    """Create reproducible parallel rings with each hydrogen explicitly placed."""
    g: dict[str, Any] = {
        "symbols": symbols.copy(),
        "charges": [2] * len(symbols),
        "positions": [[0, 0, 3.6 * i] for i in range(len(symbols))],
        "bonds": [],
        "haptic": [],
    }
    for k in range(1 if n == 6 else 2):
        base = len(g["symbols"])
        g["haptic"].append({"metal": 0, "atoms": list(range(base, base + n))})
        g["charges"].extend([charge] + [0] * (2 * n - 1))
        g["symbols"].extend(["C"] * n + ["H"] * n)
        for r in (1.2, 2.28):
            for i in range(n):
                angle = (i + 0.5 * k) * math.tau / n
                g["positions"].append([r * math.cos(angle), r * math.sin(angle), 1.8 * (-1) ** k])
        for i in range(n):
            g["bonds"].extend([[base + i, base + (i + 1) % n, 1.5], [base + i, base + i + n, 1]])
    return g


@pytest.mark.parametrize("n", [5, 6])
def test_ferrocene_and_arene_real_endpoint_roundtrip(client, tmp_path, n):
    g = ring(["Fe"], n, -1 if n == 5 else 0)
    g["multiplicity"] = 1
    state = inspect(client, g)
    assert state["formula"] == ("C10H10Fe" if n == 5 else "C6H6Fe+2")
    assert not state["smiles"] and not state["implicit_h"] and state["approval"]
    assert "Disconnected" not in " ".join(state["warnings"])
    p = Path(save(client, state, tmp_path)["path"])
    record = json.loads((p / "sketch.json").read_text())
    assert record["graph"]["haptic"] == g["haptic"]
    assert int((p / "molecule.xyz").read_text().splitlines()[0]) == len(g["symbols"])
    for fmt in ("mol", "sdf"):
        block = (p / f"molecule.{fmt}").read_text()
        parsed = Chem.MolFromMolBlock(block, removeHs=False)
        assert parsed.GetNumAtoms() == len(g["symbols"]) + len(g["haptic"])
        expanded = Chem.HapticBondsToDative(parsed)
        assert expanded.GetNumAtoms() == len(g["symbols"])
        pairs = [
            (b.GetBeginAtomIdx(), b.GetEndAtomIdx())
            for b in expanded.GetBonds()
            if b.GetBondType() == Chem.BondType.DATIVE
        ]
        assert sorted(pairs) == sorted((i, 0) for group in g["haptic"] for i in group["atoms"])
        for k, group in enumerate(g["haptic"]):
            xyz = parsed.GetConformer().GetPositions()[len(g["symbols"]) + k]
            np.testing.assert_allclose(
                xyz, np.mean(np.asarray(g["positions"])[group["atoms"]], axis=0), atol=1e-6
            )
        out = post(client, "import", text=block, format=fmt)
        replay = out["graph"]
        assert replay["haptic"] == g["haptic"] and "dative" not in replay
        assert replay["symbols"] == g["symbols"] and replay["charges"] == g["charges"]
        assert replay.get("multiplicity") == (1 if fmt == "sdf" else None)
        np.testing.assert_allclose(replay["positions"], g["positions"], atol=1e-6)
        assert out["formula"] == state["formula"] and out["approval"]


@pytest.mark.parametrize("symbol,charge", [("H", -1), ("O", -2), ("Cl", -1), ("S", -2)])
@pytest.mark.parametrize("order", [None, 1, 2, 3])
def test_shared_atom_and_metal_order_are_independent(client, tmp_path, symbol, charge, order):
    graph = {
        "symbols": ["Ru", symbol, "Ru"],
        "positions": [[-1.35, 0, 0], [0, 1.3, 0], [1.35, 0, 0]],
        "charges": [2, charge, 2],
        "bonds": [] if not order else [[2, 0, order]],
        "dative": [[1, 0], [1, 2]],
        "multiplicity": 1,
    }
    state = inspect(client, graph)
    assert state["charge"] == 4 + charge and not state["implicit_h"] and state["approval"]
    doc = Path(save(client, state, tmp_path)["path"]) / "molecule.sdf"
    replay = post(client, "import", text=doc.read_text(), format="sdf")
    assert replay["graph"]["symbols"] == graph["symbols"]
    assert replay["graph"]["charges"] == graph["charges"]
    assert replay["graph"]["dative"] == graph["dative"]
    assert replay["graph"]["bonds"] == graph["bonds"]
    assert replay["formula"] == state["formula"] and replay["approval"]


def test_shared_arene_and_dative_bridge_in_one_sdf(client, tmp_path):
    g = ring(["Fe", "Ru"], 6, 0)
    g["haptic"].append({"metal": 1, "atoms": list(reversed(g["haptic"][0]["atoms"]))})
    g["dative"] = [[14, 0], [14, 1]]
    g["charges"].append(-1)
    g["positions"].append([3.4, 0, 1.8])
    g["symbols"].append("Cl")
    state = inspect(client, g)
    assert state["formula"] == "C6H6ClFeRu+3" and not state["smiles"]
    p = Path(save(client, state, tmp_path)["path"])
    out = post(client, "import", text=(p / "molecule.sdf").read_text(), format="sdf")
    assert out["graph"]["haptic"] == g["haptic"]
    assert out["graph"]["dative"] == g["dative"]
    assert len(out["graph"]["symbols"]) == 15


def test_allyl_and_haptic_coordinates_maintain_hint_and_approval_scope(client, tmp_path):
    g = {
        "symbols": ["Pd", "C", "C", "C"],
        "charges": [2, -1, 0, 0],
        "positions": [[0, 0, 2], [-1, 0, 0], [0, 0.6, 0], [1, 0, 0]],
        "bonds": [[1, 2, 1], [2, 3, 2]],
        "haptic": [{"metal": 0, "atoms": [1, 2, 3]}],
    }
    state = inspect(client, g)
    assert state["formula"] == "C3H5Pd+" and state["implicit_h"] == 5
    p = Path(save(client, state, tmp_path)["path"])
    original = post(client, "import", text=(p / "molecule.mol").read_text(), format="mol")
    moved = original["graph"]
    moved["positions"][0][2] = 2.5
    assert "Topology changed" not in " ".join(inspect(client, moved)["warnings"])
    moved["haptic"][0]["atoms"] = [2, 3]
    changed = inspect(client, moved)
    assert "Topology changed" in " ".join(changed["warnings"])
    save(client, original, tmp_path, 400)


@pytest.mark.parametrize(
    "bad",
    [
        {"bonds": [[1, 2, 1]]},
        {"bonds": [[1, 2, 2], [0, 1, 1]]},
        {"bonds": [[0, 1, 1.5], [1, 2, 2]]},
        {"dative": [[1, 0]]},
        {"connectivity": "inferred"},
        {"haptic": [{"metal": 0, "atoms": [1]}]},
        {"haptic": [{"metal": 0, "atoms": [1, 1]}]},
        {"haptic": [{"metal": 0, "atoms": [0, 1]}]},
        {"haptic": [{"metal": 0, "atoms": [1, 3]}]},
        {"haptic": [{"metal": 1, "atoms": [1, 2]}]},
        {"haptic": [{"metal": 3, "atoms": [1, 2]}]},
        {"haptic": [{"metal": 0, "atoms": [1, 2]}, {"metal": 0, "atoms": [2, 1]}]},
    ],
)
def test_invalid_faces_and_overlap_rejected(client, bad):
    inspect(client, _ETA | bad, 400)


def test_pi_face_needs_conjugation_and_a_connected_induced_subgraph():
    free = sketch.Graph(
        symbols=["C"] * 5,
        bonds=[(0, 1, 2), (2, 3, 2), (2, 4, 1)],
        positions=[(0, 0, i) for i in range(5)],
    )
    assert sketch.pi_face(free, [1, 0])
    assert not sketch.pi_face(free, [0, 1, 2, 3])
    assert not sketch.pi_face(free, [2, 3, 4])
    assert not sketch.pi_face(free, [1, 2, 3] * 3)


def test_marker_in_middle_remaps_atom_order_but_preserves_endpoint_order(client):
    g = post(client, "import", text=_INLINE, format="mol")["graph"]
    assert g["symbols"] == ["C", "Fe", "C"]
    assert g["haptic"] == [{"metal": 1, "atoms": [2, 0]}]
    assert g["bonds"] == [[0, 2, 2]]
    renumbered = (
        _INLINE.replace("V30 1 C", "V30 12 C")
        .replace("V30 1 2 1 4", "V30 1 2 12 4")
        .replace("(2 4 1)", "(2 4 12)")
    )
    replay = post(client, "import", text=renumbered, format="mol")["graph"]
    assert replay == g


@pytest.mark.parametrize(
    "before,after",
    [
        ("ALL", "ANY"),
        ("ATTACH=ALL", ""),
        ("ENDPTS=(2 4 1)", ""),
        ("(2 4 1)", "(3 4 1)"),
        ("(2 4 1)", "(2 4 2)"),
        ("(2 4 1)", "(2 1 7)"),
        ("(2 4 1)", "(1 1)"),
        ("(2 4 1)", "(2 1 1)"),
        ("(2 4 1)", "(2 4 3)"),
        ("2 9 2 3", "2 1 2 3"),
        ("2 9 2 3", "2 9 1 3"),
        ("2 9 2 3", "2 9 3 2"),
    ],
)
def test_malformed_file_groups_rejected(client, before, after):
    post(client, "import", 400, text=_INLINE.replace(before, after), format="mol")


def test_marker_bounds_and_write_mismatch_are_checked(client, tmp_path, monkeypatch):
    original = Chem.MolFromMolBlock
    with monkeypatch.context() as mismatch:
        mismatch.setattr(
            Chem, "MolFromMolBlock", lambda *args, **kwargs: original(_INLINE, removeHs=False)
        )
        post(client, "import", 400, text=_INLINE.replace("V30 4 C", "V30 1 C"), format="mol")
    with monkeypatch.context() as bounded:
        bounded.setattr(sketch, "_LIMIT", 2)
        post(client, "import", 400, text=_INLINE, format="mol")
    state = inspect(client, _ETA)
    monkeypatch.setattr(
        Chem, "MolFromMolBlock", lambda *args, **kwargs: original(_INLINE, removeHs=False)
    )
    result = save(client, state, tmp_path, 400)
    assert "preserve" in result["error"] and not list(tmp_path.glob("ChemRefine-sketch-*"))
