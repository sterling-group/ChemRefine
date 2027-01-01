"""Check the free-ligand catalogue independently of the metal-site ranking."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from flask import Flask
from rdkit import Chem
from rdkit.Chem import rdDistGeom
from rdkit.Chem import rdForceFieldHelpers as ff

from chemrefine.errors import ConfigError
from chemrefine.gui import ligands, sketch


@pytest.fixture(autouse=True)
def session():
    app = Flask(__name__)
    app.extensions["catalog_review_key"] = b"ligand-preview"
    with app.app_context():
        yield


def test_catalogue_produces_valid_free_ligands():
    entries = ligands.library()
    assert len(entries) == len({e["id"] for e in entries})
    assert {e["denticity"] for e in entries} == set(range(1, 7))
    assert {"nhc", "n4py", "dppe", "por", "edta"} <= {e["id"] for e in entries}
    for e in entries:
        choices = ligands.donor_choices(e["smiles"])
        donors = e["donors"]
        assert len(set(donors)) == e["denticity"]
        assert all(choices[i]["eligible"] for i in donors)
        poses = ligands.prepare(e["id"])
        assert 1 <= len(poses) <= 4
        for g in poses:
            assert g.symbols[: len(choices)] == [a["symbol"] for a in choices]
            assert all(s == "H" for s in g.symbols[len(choices) :])
            assert sum(g.charges) == e["charge"]
            assert np.isfinite(g.positions).all()
            reloaded = sketch.report(g, [])
            assert reloaded["approval"] and reloaded["implicit_h"] == 0
            assert reloaded["formula"] == e["formula"]
        assert [p["index"] for p in choices] == list(range(len(choices)))


@pytest.mark.parametrize(
    ("code", "distance"),
    [("en", 2.85), ("phen", 2.78), ("bpy", 2.79), ("dppe", 3.3), ("acac", 2.75)],
)
def test_bidentate_candidates_are_chelation_ready(code, distance):
    item = next(e for e in ligands.library() if e["id"] == code)
    a, b = item["donors"]
    g = ligands.prepare(code)[0]
    assert math.dist(g.positions[a], g.positions[b]) == pytest.approx(distance, abs=0.22)


@pytest.mark.parametrize(
    ("code", "opposite"),
    [
        ("terpy", [(0, 2)]),
        ("salen", [(0, 2), (1, 3)]),
        ("cyclam", [(0, 2), (1, 3)]),
        ("n4py", [(1, 3), (2, 4)]),
        ("edta", [(0, 4), (1, 2), (3, 5)]),
    ],
)
def test_higher_denticity_keeps_ordered_opposite_pairs(code, opposite):
    ids = next(e for e in ligands.library() if e["id"] == code)["donors"]
    coords = np.array(ligands.prepare(code)[0].positions)[ids]
    for a, xyz in enumerate(coords):
        for b in range(a + 1, len(coords)):
            reference = 4.1 if (a, b) in opposite else 2.85
            assert math.dist(xyz, coords[b]) == pytest.approx(reference, abs=0.39)


def test_custom_numbering_annotations_and_stereo():
    smi = "[15NH2:7][C@H](C)CO"
    atoms = ligands.donor_choices(smi)
    assert [i["index"] for i in atoms if i["eligible"]] == [0, 4]
    a = ligands.prepare("custom", smi, [4, 0])[0]
    b = ligands.prepare("custom", smi, [4, 0])[0]
    np.testing.assert_allclose(a.positions, b.positions, atol=1e-6)
    assert a.hints is not None and a.isotopes is not None
    assert a.hints.attributes[0][-1] == 7 and a.isotopes[0] == 15
    for spec in [smi, "N/C=C/CO", "N/C=C\\CO"]:
        g = ligands.prepare("custom", spec, [0, 4])[0]
        mol = sketch.build(g, [])
        assert sketch.valid(mol, [])
        assert Chem.MolToSmiles(Chem.RemoveHs(mol)) == Chem.MolToSmiles(Chem.MolFromSmiles(spec))
    assert ligands.donor_choices("[H]N([H])[H]")[1]["symbol"] == "N"


def test_donor_filter_does_not_offer_saturated_or_protonated_nitrogen():
    assert not ligands.donor_choices("[NH4+]")[0]["eligible"]
    assert not ligands.donor_choices("[nH]1cccc1")[0]["eligible"]
    c, o = ligands.donor_choices("[C-]#[O+]")
    assert c["eligible"] and not o["eligible"]
    assert ligands.donor_choices("[H-]")[0]["eligible"]


@pytest.mark.parametrize(
    "smi",
    [
        "",
        " ",
        "C" * 257,
        "N title",
        "N |x|",
        "O.N",
        "C->N",
        "C1",
        "[13NH3:1000000]",
        "N" + "C" * 64,
        "[Fe+2]",
        "[NH2]",
        "*N",
        "C$C",
    ],
)
def test_nonligand_smiles_rejected(smi):
    with pytest.raises(ConfigError):
        ligands.donor_choices(smi)


@pytest.mark.parametrize("donors", [[], None, [0, 0], [2], [1], [False], [-1], [0] * 7])
def test_custom_requires_available_distinct_donor_indices(donors):
    with pytest.raises(ConfigError):
        ligands.prepare("custom", "NC", donors)


def test_explicit_ligand_validation_and_rejection():
    g = ligands.prepare("water")[0]
    ligands.validate_ligand(g, [0])
    patches: list[dict[str, object]] = [
        {"connectivity": "inferred"},
        {"multiplicity": 3},
        {"positions": [g.positions[0]] * 3},
        {"bonds": []},
        {"charges": [-1, 0, 0]},
        {"hints": None, "bonds": [(0, 1, 2.0), (0, 2, 2.0)]},
    ]
    for patch in patches:
        with pytest.raises(ConfigError):
            ligands.validate_ligand(g.model_copy(update=patch), [0])
    o = sketch.Graph(symbols=["O"], positions=[(0.0, 0.0, 0.0)], bonds=[])
    with pytest.raises(ConfigError, match="hydrogen"):
        ligands.validate_ligand(o, [0])
    with pytest.raises(ConfigError, match="ligand"):
        ligands.validate_ligand(
            sketch.Graph(
                symbols=["O", "N"], positions=[(0.0, 0.0, 0.0), (2.0, 0.0, 0.0)], bonds=[]
            ),
            [0],
        )


def test_preset_cannot_be_overridden_or_exceed_expansion_budget():
    for key, text, donors in [
        ("unknown", "", None),
        ("en", "OO", None),
        ("en", "", [0]),
        ("custom", "N" + "C" * 60, [0]),
    ]:
        with pytest.raises(ConfigError):
            ligands.prepare(key, text, donors)


def test_stereo_inversion_rejected(monkeypatch):
    real = ligands._relax

    def mirror(mol, donors, kind):
        result = real(mol, donors, kind)
        conf = mol.GetConformer()
        for i, (x, y, z) in enumerate(conf.GetPositions()):
            conf.SetAtomPosition(i, (-x, y, z))
        return result

    monkeypatch.setattr(ligands, "_relax", mirror)
    with pytest.raises(ConfigError, match="No 3D"):
        ligands.prepare("custom", "N[C@@H](C)CO", [0])


def test_failed_geometry_search_and_legacy_timeout(monkeypatch):
    monkeypatch.setattr(rdDistGeom, "ETKDGv3", SimpleNamespace)
    monkeypatch.setattr(rdDistGeom, "EmbedMultipleConfs", lambda *_a, **_k: [])
    with pytest.raises(ConfigError, match="No 3D"):
        ligands.prepare("water")

    def error(*_a, **_k):
        raise RuntimeError("native diagnostics")

    monkeypatch.setattr(rdDistGeom, "EmbedMultipleConfs", error)
    with pytest.raises(ConfigError, match="Could not embed"):
        ligands.prepare("water")


def test_failed_force_field_cannot_supply_ranked_pose(monkeypatch):
    ref = ff.UFFGetMoleculeForceField

    def unfinished(mol):
        real = ref(mol)
        return SimpleNamespace(Initialize=real.Initialize, Minimize=lambda **_kw: 1)

    monkeypatch.setattr(ff, "UFFGetMoleculeForceField", unfinished)
    with pytest.raises(ConfigError, match="No 3D"):
        ligands.prepare("water")
