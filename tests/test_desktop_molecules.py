"""Native molecular preparation round trips. No network, launch, or remote worker."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml
from rdkit import Chem
from rdkit.Chem import rdDepictor

from chemrefine import io, roles, workflows
from chemrefine.config import load_config
from chemrefine.errors import ConfigError
from chemrefine.gui import molecules as editor
from chemrefine.gui.app import create_app
from chemrefine.scientific import read_frames

WATER = "3\ncharge=0 multiplicity=1\nO 0 0 0\nH .96 0 0\nH -.3 .90 0\n"


def read(fmt, text):
    return editor.handle({"format": fmt, "action": "read", "text": text})["frames"]


def save(folder, *frames, **options):
    return editor.handle(
        {
            "action": "study",
            "goal": "energy",
            "charge": 0,
            "multiplicity": 1,
            "frames": [{"symbols": f["symbols"], "positions": f["positions"]} for f in frames],
            "folder": str(folder),
            "confirm": True,
            **options,
        }
    )


@pytest.mark.parametrize(
    ("goal", "tasks"),
    [
        ("energy", ["T01", "T05", "T28"]),
        ("relax", ["T01", "T08", "T28"]),
        ("screen", ["T01", "T08", "T30", "T08", "T28"]),
    ],
)
def test_role_bound_study_never_overwrites_an_existing_study(goal, tasks, tmp_path):
    path = tmp_path / "a study"
    frames = read("xyz", WATER * 2)
    frames[0]["positions"][0][0] = 0.012345
    first = save(path, *frames, goal=goal)
    raw = yaml.safe_load(Path(first["path"]).read_bytes())
    assert roles.review(raw)["ready"]
    assert [n["role"] for n in raw["role_plan"]["nodes"]] == tasks
    config = load_config(first["path"])
    assert config.dispatch == "local" and config.max_gpus == 0
    records = read_frames(path / "step1.xyz")
    assert len(records) == 2 and records[0].positions_angstrom[0][0] == pytest.approx(0.012345)
    assert records[0].multiplicity == 1 and records[0].charge == 0
    assert len(io.read_xyz_frames(path / "step1.xyz")) == 2 and not config.output_dir.exists()
    with pytest.raises(ConfigError, match="already exists"):
        save(path, *frames, goal=goal)
    with pytest.raises(ConfigError):
        workflows.write_study({"input.yaml": "", "../out": ""}, path)
    assert not (tmp_path / "out").exists()


def test_smiles_orders_and_charge_export_through_native_route(tmp_path):
    client = create_app(token="private", desktop=True).test_client()
    origin = "http://127.0.0.1:4500"

    def call(body, site=origin):
        return client.post(
            "/api/compute/molecules",
            base_url=origin,
            json=body,
            headers={"Origin": site, "X-ChemRefine-Token": "private"},
        )

    body = {"action": "read", "format": "smiles", "text": "[NH4+]"}
    assert call(body, "https://elsewhere.test").status_code == 400
    reply = call(body)
    assert reply.status_code == 200 and reply.cache_control.no_store
    (frame,) = reply.get_json()["frames"]
    assert frame["symbols"] == ["N", "H", "H", "H", "H"] and frame["charge"] == 1
    assert frame["embedded"] and frame["hydrogens"] == 4
    assert frame["bonds"] == [[0, 1], [0, 2], [0, 3], [0, 4]]
    with pytest.raises(ConfigError, match="electron count"):
        save(tmp_path, frame, charge=0)
    record = Path(save(tmp_path, frame, charge=1, action="export")["xyz"])
    assert record.parent == tmp_path and read_frames(record)[0].charge == 1
    large = call({"action": "read", "format": "xyz", "text": WATER * 350})
    assert len(large.get_json()["frames"]) == 350
    assert call({"action": "read", "format": "xyz", "text": " " * 6 * 1024**2}).status_code == 400


def test_xyz_coordinates_do_not_supply_connectivity():
    (plain,) = read("xyz", WATER)
    (extended,) = read("extxyz", WATER.replace("charge=0", "Properties=species:S:1:pos:R:3"))
    assert plain["bonds"] == extended["bonds"] == []
    assert plain["symbols"] == extended["symbols"] == ["O", "H", "H"]
    assert plain["positions"] == extended["positions"] == [[0, 0, 0], [0.96, 0, 0], [-0.3, 0.9, 0]]


def test_smiles_connectivity_follows_explicit_atom_order_and_fragments():
    (frame,) = read("smiles", "[H]O[H].[Na+]")
    assert frame["symbols"] == ["H", "O", "H", "Na"]
    assert frame["bonds"] == [[0, 1], [1, 2]]
    assert frame["hydrogens"] == 0
    with pytest.raises(ConfigError):
        read("smiles", "[CH3:1][CH3:1]")


def test_mdl_3d_preserves_original_atoms_and_connectivity_per_record():
    # Equal coordinates with different graphs. Close contacts must not become bonds.
    def block(smiles):
        mol = Chem.MolFromSmiles(smiles)
        conf = Chem.Conformer(3)
        conf.Set3D(True)
        for i, z in enumerate((0.0, 5.0, 5.8)):
            conf.SetAtomPosition(i, (0.0, 0.0, z))
        mol.AddConformer(conf)
        return Chem.MolToMolBlock(mol)

    first = block("CO.N")
    second = block("C.ON")
    (single,) = read("mol", first)
    a, b = read("sdf", first + "$$$$\n" + second + "$$$$\n")
    assert single == a
    assert a["symbols"] == b["symbols"] == ["C", "O", "N"]
    assert a["hydrogens"] == b["hydrogens"] == 0
    assert a["unplaced_hydrogens"] and b["unplaced_hydrogens"]
    assert a["positions"] == b["positions"] == [[0, 0, 0], [0, 0, 5], [0, 0, 5.8]]
    assert a["bonds"] == [[0, 1]]
    assert b["bonds"] == [[1, 2]]


def test_mol_and_sdf_respect_3d_and_embed_drawings(monkeypatch):
    mol = Chem.MolFromSmiles("CCO")
    rdDepictor.Compute2DCoords(mol)
    drawing = Chem.MolToMolBlock(mol)
    (embedded,) = read("mol", drawing)
    assert embedded["embedded"] and len(embedded["symbols"]) == 9
    assert embedded["bonds"][:2] == [[0, 1], [1, 2]]
    assert len(embedded["bonds"]) == 8 and embedded["hydrogens"] == 6
    with monkeypatch.context() as m:
        m.setattr("rdkit.Chem.rdDistGeom.EmbedMolecule", lambda *args, **kwargs: -1)
        with pytest.raises(ConfigError):
            read("mol", drawing)
    ion, _ = io.embed_smiles_molecule("[NH4+]")
    block = Chem.MolToMolBlock(ion)
    first, second = read("sdf", block + "$$$$\n" + block + "$$$$\n")
    assert first == second and first["charge"] == 1 and not first["embedded"]
    assert not first["unplaced_hydrogens"]
    assert first["positions"][0] == pytest.approx(
        list(ion.GetConformer().GetAtomPosition(0)), abs=1e-4
    )
    for content in ("bad", "   ", "\0", Chem.MolToMolBlock(Chem.MolFromSmiles("*"))):
        with pytest.raises(ConfigError):
            read("mol", content)


def test_private_failures_and_scientific_boundaries(monkeypatch, tmp_path):
    for fmt, text in [
        ("xyz", "1\n\nHe 1e7 0 0"),
        ("xyz", "9\n\nH 1 0 0"),
        ("xyz", WATER * 501),
        ("xyz", '1\nLattice="1 0 0 0 1 0 0 0 1" pbc="T T T"\nHe 0 0 0'),
        ("smiles", "CC\nN"),
        ("smiles", "?bad"),
        ("xyz", "1\n\nXx 0 0 0"),
    ]:
        with pytest.raises(ConfigError) as error:
            read(fmt, text)
        assert text not in str(error.value)
    (frame,) = read("xyz", WATER)
    other = {**frame, "symbols": ["C", "H", "H"]}
    for bad in (
        {"symbols": ["Ghost"], "positions": [[0, 0, 0]]},
        {"symbols": ["H", "H"], "positions": [[0, 0, 0], [0, 0, 0]]},
        {"symbols": ["H"], "positions": [[0, None, 0]]},
    ):
        with pytest.raises(ConfigError):
            save(tmp_path, bad)
    with pytest.raises(ConfigError, match="same atom order"):
        save(tmp_path, frame, other)
    with pytest.raises(ConfigError, match="Confirm"):
        save(tmp_path, frame, confirm=False)
    with monkeypatch.context() as m:
        m.setattr(editor, "_MAX_TOTAL", 3)
        with pytest.raises(ConfigError, match="Reduce"):
            save(tmp_path, frame, frame)
    monkeypatch.setattr(roles, "review", Mock(return_value={"ready": False}))
    with pytest.raises(ConfigError, match="changed"):
        save(tmp_path, frame)
    assert not list(tmp_path.iterdir())
    assert json.loads(json.dumps(frame)) == frame
