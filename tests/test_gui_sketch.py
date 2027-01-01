"""The desktop sketcher preserves chemical identity and isolates drafts from file writes."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from rdkit import Chem
from rdkit.Chem import rdDistGeom
from rdkit.Chem import rdForceFieldHelpers as ff

from chemrefine import portable_files
from chemrefine.gui.app import create_app

SITE = "http://127.0.0.1:8311"
HEAD = {"Origin": SITE, "X-ChemRefine-Token": "local"}
WATER = "3\nWater\nO 0 0 0\nH .96 0 0\nH -.24 .93 0\n"
CO = {
    "symbols": ["C", "O"],
    "positions": [[0, 0, 0], [1.2, 0, 0]],
    "bonds": [[0, 1, 2]],
}


def desktop(enabled=True):
    return create_app(token="local", desktop=enabled).test_client()


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Keep desktop state in an isolated directory."""
    monkeypatch.setenv("HOME", str(tmp_path))
    return desktop()


def post(client, route, status=200, **payload):
    r = client.post("/api/sketch/" + route, json=payload, base_url=SITE, headers=HEAD)
    assert r.status_code == status, r.text[:200]
    assert r.cache_control.no_store
    return r.get_json()


def edit(client, graph, action="inspect", status=200):
    return post(client, "edit", status, graph=graph, action=action)


def test_gate(client):
    for extra in [
        {},
        {"headers": {"X-ChemRefine-Token": "local"}},
        {"headers": dict(HEAD, Origin="https://other.example")},
        {"headers": HEAD, "query_string": "where=else"},
        {"headers": HEAD, "environ_overrides": {"REMOTE_ADDR": "192.0.2.1"}},
    ]:
        r = client.post(
            "/api/sketch/import", json={"format": "xyz", "text": WATER}, base_url=SITE, **extra
        )
        assert r.status_code == (400 if extra else 401)
    post(desktop(False), "import", 400, text="C", format="smiles")
    for raw in (b'{"text":"a","text":"b"}', b" " * (5 * 1024**2 + 1)):
        r = client.post(
            "/api/sketch/import",
            data=raw,
            base_url=SITE,
            headers=HEAD,
            content_type="application/json",
        )
        assert r.status_code == 400


def test_connectivity_is_reviewed(client):
    state = post(client, "import", format="xyz", text=WATER)
    graph = state["graph"]
    assert state["formula"] == "H2O" and not state["smiles"] and not state["approval"]
    assert graph["connectivity"] == "none" and not graph["bonds"]
    assert graph["positions"][1] == [0.96, 0, 0]
    guesses = edit(client, graph, "infer")
    assert guesses["graph"] == post(client, "import", format="xyz", text=WATER, infer=True)["graph"]
    assert guesses["graph"]["connectivity"] == "inferred"
    assert guesses["graph"]["bonds"] == [[0, 1, 1], [0, 2, 1]]
    assert "unverified" in " ".join(guesses["warnings"])
    assert not guesses["approval"]
    edit(client, guesses["graph"], "infer", 400)
    edit(client, guesses["graph"], "add-h", 400)
    accepted = edit(client, dict(guesses["graph"], connectivity="explicit"))
    assert accepted["approval"] and accepted["smiles"] == "O"
    salt = post(client, "import", format="extxyz", text="1\ncharge=1\nNa 0 0 0\n")
    assert "+1" in " ".join(salt["warnings"]) and not salt["approval"]


@pytest.mark.parametrize(
    ("fmt", "text"),
    [
        ("xyz", WATER * 2),
        ("xyz", '1\nLattice="2 0 0 0 2 0 0 0 2"\nF 0 0 0\n'),
        ("xyz", "1\n\nH 0 0 NaN"),
        ("xyz", "1\n\nA 0 0 0\x00"),
        ("sdf", "a\n$$$$\nb\n$$$$\n"),
        ("mol", "invalid"),
        ("smiles", "*N"),
        ("smiles", "C1"),
        ("smiles", "C C"),
        ("smiles", "C" * 1025),
        ("smiles", "C" * 100),
        ("smiles", "N.Cl"),
    ],
)
def test_bad_source_rejected(client, fmt, text):
    post(client, "import", 400, format=fmt, text=text)


def test_request_limits(client):
    post(client, "import", 400, format="smiles", text="CO", infer=True)
    post(client, "import", 400, format="smiles", text="CO", filename="/tmp/f")
    cases: list[dict[str, object]] = [
        {"symbols": ["C", "X"]},
        {"charges": [0]},
        {"isotopes": [-2, 0]},
        {"positions": [[0, 0, 0], [0, 0, 1e6]]},
        {"positions": [[0, 0, 0], [0, 0, float("nan")]]},
        {"connectivity": "none"},
        {"bonds": [[0, 1, 1.25]]},
        {"bonds": [[0, 2, 1]]},
        {"bonds": [[1, 1, 1]]},
        {"bonds": [[0, 1, 1], [1, 0, 2]]},
        {"bonds": [[True, 0, 1]]},
        {"symbols": ["C"] * 257, "positions": [[0, 0, 0]] * 257},
        {
            "symbols": ["C"] * 14,
            "positions": [[0, 0, 0]] * 14,
            "bonds": [[0, i, 1] for i in range(1, 14)],
        },
    ]
    for bad in cases:
        edit(client, CO | bad, status=400)


def test_edit_unfinished_drawings(client):
    draft = dict(CO, symbols=["F", "F"])
    state = edit(client, draft)
    assert not state["valid"] and not state["approval"] and not state["smiles"]
    assert state["graph"]["bonds"] == draft["bonds"]
    assert "valence at atom 1" in " ".join(state["warnings"])
    edit(client, draft, "clean", 400)
    broken = edit(client, dict(CO, bonds=[[0, 1, 1.5]]))
    assert "aromatic" in " ".join(broken["warnings"])
    normalization = edit(
        client,
        {
            "symbols": list("CNOO"),
            "positions": [[i, 0, 0] for i in range(4)],
            "bonds": [[0, 1, 1], [1, 2, 2], [1, 3, 2]],
        },
    )
    assert not normalization["valid"] and "charges" in " ".join(normalization["warnings"])
    separated = edit(client, dict(CO, bonds=[]))
    assert "Disconnected" in " ".join(separated["warnings"])
    edit(client, separated["graph"], "generate", 400)
    edit(client, separated["graph"], "clean", 400)
    overlap = edit(client, dict(CO, positions=[[0, 0, 0]] * 2))
    assert overlap["valid"] and overlap["implicit_h"] == 2 and not overlap["approval"]
    fixed = edit(client, overlap["graph"], "generate")
    assert fixed["approval"] and fixed["smiles"] == "C=O"


@pytest.mark.parametrize(
    ("smiles", "formula"),
    [
        ("c1cc[nH]c1", "C4H5N"),
        ("NC(=O)c1cccnc1", "C6H6N2O"),
        ("[NH4+]", "H4N+"),
        ("F/C=C/F", "C2H2F2"),
        ("C[C@H](O)F", "C2H5FO"),
        ("[CH3]", "CH3"),
        ("[2H]C(=O)O", "CH2O2"),
    ],
)
def test_stereochemistry_hydrogens_and_charge(client, smiles, formula):
    state = post(client, "import", format="smiles", text=smiles)
    for action in ["inspect", "remove-h", "add-h", "generate", "clean"]:
        state = edit(client, state["graph"], action)
        assert state["valid"] and state["formula"] == formula and state["smiles"] == smiles
        assert state["approval"]
        if action == "remove-h":
            assert state["implicit_h"] > 0
            if smiles.startswith("[2H]"):
                assert 2 in state["graph"]["isotopes"]
                assert "retained" in " ".join(state["warnings"])
        elif action == "clean":
            assert state["force_field"] == "MMFF94"
        if "c1" in smiles:
            assert any(bond[2] == 1.5 for bond in state["graph"]["bonds"])
        assert state["charge"] == int(smiles == "[NH4+]")


def test_generate_reproducible_preserving_indices(client, monkeypatch):
    graph = dict(CO, symbols=["N", "C"], bonds=[[0, 1, 3]])
    one = edit(client, graph, "generate")
    assert one == edit(client, graph, "generate")
    assert one["graph"]["symbols"] == ["N", "C", "H"]
    assert one["graph"]["bonds"][0] == [0, 1, 3]
    assert one["formula"] == "CHN" and one["smiles"] == "C#N"
    monkeypatch.setattr(rdDistGeom, "ETKDGv3", SimpleNamespace)
    monkeypatch.setattr(rdDistGeom, "EmbedMolecule", lambda *a: -1)
    assert "generate" in edit(client, graph, "generate", 400)["error"]
    params = SimpleNamespace(timeout=0)
    monkeypatch.setattr(rdDistGeom, "ETKDGv3", lambda: params)
    edit(client, graph, "generate", 400)
    assert params.timeout == 8 and params.numThreads == 1 and params.maxIterations == 12


def test_hints_expire_on_topology_change(client):
    state = post(client, "import", format="smiles", text="[H:11]C")
    stripped = edit(client, state["graph"], "remove-h")
    assert ":11" in stripped["smiles"]
    graph = stripped["graph"]
    graph["positions"][0][0] += 0.1
    assert ":11" in edit(client, graph)["smiles"]
    graph["symbols"][1] = "O"
    edited = edit(client, graph)
    assert ":11" not in edited["smiles"] and "Topology changed" in " ".join(edited["warnings"])
    graph["symbols"][1] = "C"
    graph["hints"]["attributes"][0][3] = 42
    assert ":42" not in edit(client, graph)["smiles"]


def test_atom_limit_after_hydrogens(client):
    graph = {
        "symbols": ["C"] * 87,
        "positions": [[i, 0, 0] for i in range(87)],
        "bonds": [[i, i + 1, 1] for i in range(86)],
    }
    edit(client, graph, "add-h", 400)


def test_clean_fallback_and_limits(client, monkeypatch):
    graph = post(client, "import", format="smiles", text="CCO")["graph"]
    monkeypatch.setattr(ff, "MMFFHasAllMoleculeParams", lambda _: False)
    assert edit(client, graph, "clean")["force_field"] == "UFF"
    monkeypatch.setattr(ff, "UFFOptimizeMolecule", lambda mol, maxIters: 1)
    limited = edit(client, graph, "clean")
    assert "not converged" in " ".join(limited["warnings"])
    monkeypatch.setattr(ff, "UFFOptimizeMolecule", lambda mol, maxIters: -1)
    assert "initialize" in edit(client, graph, "clean", 400)["error"]
    monkeypatch.setattr(ff, "UFFHasAllMoleculeParams", lambda _: False)
    assert "parameters" in edit(client, graph, "clean", 400)["error"]


def test_export_requires_exact_graph_and_private_target(client, tmp_path):
    state = post(client, "import", format="smiles", text="C[C@H](O)F")
    payload = {
        "graph": state["graph"],
        "approval": state["approval"],
        "confirm": True,
        "folder": str(tmp_path),
    }
    post(client, "export", 400, **dict(payload, confirm=False))
    post(client, "export", 400, **dict(payload, folder="relative"))
    post(desktop(), "export", 400, **payload)
    post(client, "export", 400, **dict(payload, graph=CO))
    result = post(client, "export", **payload)
    path = Path(result["path"])
    assert path.parent == tmp_path and portable_files.is_private(path, directory=True)
    assert set(result["files"]) == {"molecule.xyz", "molecule.mol", "molecule.sdf", "sketch.json"}
    assert all(portable_files.is_private(path / name) for name in result["files"])
    record = json.loads((path / "sketch.json").read_text())
    assert record["smiles"] == state["smiles"] and "hints" not in record["graph"]
    assert record["graph"]["positions"] == state["graph"]["positions"]
    assert record["rdkit_version"] and record["coordinate_units"] == "angstrom"
    assert len(record["atom_annotations"]) == len(state["graph"]["symbols"])
    for fmt in ("mol", "sdf", "xyz"):
        text = (path / ("molecule." + fmt)).read_text()
        imported = post(client, "import", format=fmt, text=text)
        assert imported["formula"] == state["formula"]
        if fmt != "xyz":
            assert imported["smiles"] == state["smiles"]
            assert Chem.MolFromMolBlock(text, removeHs=False).GetNumAtoms() == len(
                state["graph"]["symbols"]
            )
    again = post(client, "export", **payload)
    assert again["path"] != str(path)
    payload["graph"]["positions"][0][0] += 0.01
    post(client, "export", 400, **payload)


def test_incomplete_native_diagnostics(client, monkeypatch):
    """Kekulization can fail alongside valence. Other failures still block export."""
    problem = SimpleNamespace(GetType=lambda: "KekulizeException")
    monkeypatch.setattr(Chem, "DetectChemistryProblems", lambda mol: [problem])
    state = edit(client, dict(CO, symbols=["F", "F"]))
    assert not state["valid"] and not state["approval"] and state["warnings"]
    monkeypatch.setattr(
        Chem, "SanitizeMol", lambda mol, catchErrors: Chem.SanitizeFlags.SANITIZE_CLEANUP
    )
    assert not edit(client, CO)["valid"]
