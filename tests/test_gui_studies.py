"""Desktop research studies use reviewed, synthetic, private data only."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from catalog_samples import manifest

from chemrefine import portable_files
from chemrefine.catalog import Catalog, default_root
from chemrefine.config import load_config
from chemrefine.engines.api import get_engine
from chemrefine.engines.pyscf import engine
from chemrefine.errors import ConfigError
from chemrefine.gui.app import create_app
from chemrefine.quantities import HARTREE_TO_KCALMOL

SITE = "http://127.0.0.1:33123"
HEADERS = {"Origin": SITE, "X-ChemRefine-Token": "private"}


def session(desktop=True):
    return create_app(token="private", desktop=desktop, heartbeat=lambda: None).test_client()


def post(client, verb, body, status=200):
    response = client.post("/api/studies/" + verb, json=body, base_url=SITE, headers=HEADERS)
    assert response.status_code == status, response.text[:380]
    assert response.cache_control.no_store
    return response.get_json()


def inputs(folder, **edits):
    spec = {
        "xyz": "2\nexample\nH 0 0 0\nH 0 0 0.76\n",
        "methods": ["PBE", "HF"],
        "bases": ["def2-SVP"],
        "media": [{"name": "gas", "dielectric": None}, {"name": "test", "dielectric": 12.5}],
        "charges": [0],
        "spins": [1, 2],
        "cores": 3,
    }
    spec.update(edits)
    return {"folder": str(folder), "spec": spec}


def data(rows=(), **changes):
    water = manifest()
    stage = water.steps[0]
    seed = stage.observations[0]
    members = [
        seed.model_copy(update={"terminated_normally": True, "imaginary_freqs": (), **d})
        for d in rows
    ]
    stage = stage.model_copy(
        update={"observations": tuple(members) or stage.observations, **changes}
    )
    return water.model_copy(update={"steps": (stage,)})


def insert(db, archive):
    archive = archive.model_copy(update={"run_id": archive.revision[:32]})
    db.ingest(archive)
    return {"revision": archive.revision, "step": 1}


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    folder = tmp_path / "figures with spaces"
    folder.mkdir()
    db = Catalog(default_root())
    db.initialize()
    return session(), folder, db


def test_no_unauthenticated_cross_site_or_non_desktop_access(lab):
    client, folder, _ = lab
    path = "/api/studies/preview"
    body = inputs(folder)
    assert client.post(path, json=body, base_url=SITE).status_code == 401
    for headers in (
        dict(HEADERS, Origin="https://unrelated.invalid"),
        {"X-ChemRefine-Token": "private"},
    ):
        assert client.post(path, json=body, base_url=SITE, headers=headers).status_code == 400
    post(session(False), "preview", body, 400)
    post(client, "preview?extra=1", body, 400)
    post(client, "example", {"bad": "unexpected"}, 400)
    assert not list(folder.iterdir())


def test_review_no_job_then_create_real_cases(lab):
    client, folder, _ = lab
    spec = inputs(folder)
    sample = post(client, "example", {})
    assert sample["xyz"].lstrip().startswith("3")
    reply = post(client, "preview", spec)
    assert not list(folder.iterdir())
    summary = reply["summary"]
    assert summary["ready"] == 4 and summary["skipped"] == 4
    assert {row["spin"] for row in summary["rows"] if "case" in row} == {1}
    approved = dict(spec, confirm=True, approval=reply["approval"])
    for token in (1, False, "yes", None):
        post(client, "create", dict(approved, confirm=token), 400)
    post(client, "create", dict(approved, folder=str(folder.parent)), 400)
    post(client, "create", dict(approved, spec={**spec["spec"], "cores": 4}), 400)
    post(session(), "create", approved, 400)
    assert not list(folder.iterdir())
    saved = post(client, "create", approved)
    root = Path(saved["folder"])
    assert root.parent == folder and portable_files.is_private(root, directory=True)
    assert json.loads((root / "cases.json").read_text()) == summary
    assert sorted(x.name for x in root.iterdir()) == [
        "case-0001",
        "case-0002",
        "case-0003",
        "case-0004",
        "cases.json",
    ]
    for i in range(1, 5):
        case = root / f"case-{i:04d}"
        path = case / "input.yaml"
        cfg = load_config(path)
        assert cfg.dispatch == "local" and cfg.max_cores == 3 and cfg.max_gpus == 0
        step = cfg.steps[0]
        assert step.engine == "pyscf" and step.operation == "sp"
        source = (case / "templates/step1.py").read_text()
        assert 'atom="$XYZ_PATH"' in source and "geometry_angstrom" not in source
        assert ("ddCOSMO" in source) == (i in (2, 4))
        assert step.options.get("extra", {}).get("dielectric") == (12.5 if i % 2 == 0 else None)
        assert not (case / "outputs").exists()


def test_multiple_frames_and_duplicate_inputs(lab):
    client, folder, _ = lab
    xyz = inputs(folder)["spec"]["xyz"]
    result = post(client, "preview", inputs(folder, xyz=xyz * 2 + xyz.replace("0.76", "0.85")))[
        "summary"
    ]
    assert result["ready"] == 8 and result["skipped"] == 16
    assert any("Identical" in x.get("reason", "") for x in result["rows"])
    assert {r["frame"] for r in result["rows"] if r.get("case")} == {1, 3}
    blank = inputs(folder, spins=[2])
    post(
        client,
        "create",
        dict(blank, approval=post(client, "preview", blank)["approval"], confirm=True),
        400,
    )


@pytest.mark.parametrize(
    "edits",
    [
        {"methods": ["PBE", "pbe"]},
        {"bases": ["bad.basis"]},
        {"methods": ["../../eng"]},
        {"methods": ["unregistered"]},
        {"xyz": "3\nnot complete"},
        {"xyz": "2\nx\nH 0 0 0\nH 0 0 0\n"},
        {"xyz": "2\nx\nH 0 0 0\nH 0 0 700000\n"},
        {"xyz": "2\nx\nH 0 0 0\nH 0 0 1\n" * 129},
        {"media": [{"name": "gas", "dielectric": 2}]},
        {"media": [{"name": "methanol", "dielectric": None}]},
        {"media": [{"name": "trial", "dielectric": 0}]},
        {"charges": [False]},
        {"cores": 0},
        {"template": "untrusted"},
        {"provider": "untrusted"},
    ],
)
def test_unsafe_or_invalid_sweep_never_writes(lab, edits):
    client, folder, _ = lab
    post(client, "preview", inputs(folder, **edits), 400)
    assert not list(folder.iterdir())


def test_explicit_solvent_guard(monkeypatch):
    adapter = get_engine("pyscf")
    for eps in (0, True, float("nan"), float("inf")):
        with pytest.raises(ConfigError):
            adapter.study_recipe("PBE", "def2-SVP", symbols=("H",), dielectric=eps)
    monkeypatch.setattr(engine, "_ENERGY_TEMPLATE", "unexpected")
    with pytest.raises(ConfigError, match="solvent"):
        adapter.study_recipe("PBE", "def2-SVP", symbols=("H",), dielectric=10)


def comparison(source, **kw):
    r = {
        **source,
        "case": "Water",
        "column": "A",
        "reference": 2.0,
        "citation": "Synthetic fixture",
        "start": 0,
        "end": 1,
    }
    r.update(kw)
    return r


def test_benchmark_signed_errors_metrics_and_sparse_overlap(lab):
    client, _, db = lab
    rows = [
        {"energy_hartree": -2.0},
        {"energy_hartree": -2.0 + 3 / HARTREE_TO_KCALMOL},
        {"energy_hartree": -2.0 - 2 / HARTREE_TO_KCALMOL},
    ]
    src = insert(db, data(rows))
    points = [
        comparison(src),
        comparison(src, case="B", end=2, reference=1),
        comparison(src, column="Other"),
    ]
    body = {"field": "energy_hartree", "rows": points, "confirmed": True}
    r = post(client, "benchmark", body)
    assert r["unit"] == "kcal/mol" and len(r["rows"]) == 3
    assert r["rows"][0]["change"] == pytest.approx(3)
    assert r["rows"][0]["error"] == pytest.approx(1)
    col, other = r["summaries"]
    assert col["count"] == 2 and other["count"] == 1
    assert col["mae"] == pytest.approx(2) and col["rmse"] == pytest.approx(5**0.5)
    assert col["bias"] == pytest.approx(-1)
    post(client, "benchmark", dict(body, confirmed=False), 400)
    post(client, "benchmark", dict(body, field="gibbs_hartree"), 400)
    for row in (
        comparison(src),
        comparison(src, column="Z", reference=7),
        comparison(src, case="C", end=0),
        comparison(src, case="D", end=99),
    ):
        post(client, "benchmark", dict(body, rows=[points[0], row]), 400)
    different = insert(db, data(rows, basis="different"))
    post(
        client, "benchmark", dict(body, rows=[points[0], comparison(different, case="extra")]), 400
    )


@pytest.mark.parametrize(
    "change",
    [
        {"converged": False},
        {"terminated_normally": False},
        {"energy_hartree": None},
        {"isotopes": (0, 2, 0)},
        {"symbols": ("O", "F", "H")},
    ],
)
def test_incompatible_pairs(lab, change):
    client, _, db = lab
    src = insert(db, data([{}, change]))
    post(
        client,
        "benchmark",
        {"field": "energy_hartree", "rows": [comparison(src)], "confirmed": True},
        400,
    )


def test_cluster_skips_failures_and_duplicates_do_not_inflate_population(lab):
    client, _, db = lab
    source = insert(
        db,
        data(
            [
                {"energy_hartree": -2.0},
                {
                    "energy_hartree": -2.0,
                    "positions_angstrom": ((2.0, 0.0, 0.0), (2.958, 0.0, 0.0), (1.76, 0.927, 0.0)),
                },
                {
                    "energy_hartree": -2.0 + 1 / HARTREE_TO_KCALMOL,
                    "positions_angstrom": ((0.0, 0.0, 0.0), (1.38, 0.0, 0.0), (-0.24, 0.927, 0.0)),
                },
                {"energy_hartree": -3.0, "converged": False},
                {"imaginary_freqs": ((2, -200.0),)},
            ]
        ),
    )
    spec = {
        **source,
        "order_confirmed": True,
        "cutoff": 0.1,
        "temperature": 300,
        "field": "energy_hartree",
    }
    report = post(client, "cluster", spec)
    first, second = report["clusters"]
    assert first["count"] == 2 and first["percent"] == pytest.approx(84.256, abs=0.01)
    assert second["relative"] == pytest.approx(1)
    assert report["omitted"] == 2
    assert sum(x["percent"] for x in report["clusters"]) == pytest.approx(100)
    assert report["members"][1]["rmsd"] < 1e-9
    for bad in ({"order_confirmed": False}, {"temperature": 0}, {"field": "enthalpy_hartree"}):
        post(client, "cluster", dict(spec, **bad), 400)
    for change in ({"isotopes": (0, 2, 0)}, {"symbols": ("H", "O", "H")}):
        post(client, "cluster", dict(spec, **insert(db, data([{}, change]))), 400)


def test_notes_are_revision_scoped_and_supporting_information_refuses_stale_review(lab):
    client, folder, db = lab
    src = insert(db, data([{}, {"converged": False}]))
    other = insert(db, data())
    before = db.bundle(src["revision"])
    entry = {
        **src,
        "title": "Solvent trial",
        "text": "New finding",
        "citation": "Researcher supplied",
        "confirm": True,
    }
    assert post(client, "notes", src)["notes"] == []
    post(client, "append", dict(entry, confirm=1), 400)
    post(client, "append", dict(entry, text="", citation=""), 400)
    assert len(post(client, "append", entry)["notes"]) == 1
    assert post(session(), "notes", src)["notes"][0]["text"] == entry["text"]
    assert post(client, "notes", other)["notes"] == []
    req = {"spec": src, "folder": str(folder)}
    preview = post(client, "support", req)
    assert not list(folder.iterdir()) and "New finding" in preview["summary"]["methods"]
    post(client, "append", dict(entry, text="Second finding"))
    post(client, "export", dict(req, approval=preview["approval"], confirm=True), 400)
    saved = post(
        client, "export", dict(req, approval=post(client, "support", req)["approval"], confirm=True)
    )
    dest = Path(saved["folder"])
    assert set(saved["files"]) == {"methods.txt", "structures.xyz", "evidence.json", "energies.csv"}
    assert "Researcher supplied" in (dest / "methods.txt").read_text()
    assert (dest / "structures.xyz").read_text().count("units=angstrom") == 2
    with (dest / "energies.csv").open() as stream:
        ok, bad = csv.DictReader(stream)
        assert ok["energy_hartree"] and bad["energy_hartree"] == ""
    assert len(json.loads((dest / "evidence.json").read_bytes())["notes"]) == 2
    assert db.bundle(src["revision"]) == before
    post(client, "notes", dict(src, step=2), 400)


def test_malformed_note_privacy_identity_and_size(lab, monkeypatch):
    """A local note must link to exactly one revision and stay private."""
    from chemrefine import paths
    from chemrefine.gui import studies

    client, _, db = lab
    source = insert(db, data())
    note = {**source, "title": "Check", "text": "Results", "citation": "", "confirm": True}
    post(client, "append", note)
    entry = next((paths.data_home() / "study-notes").glob("*.json"))
    payload = json.loads(entry.read_bytes())
    assert portable_files.is_private(entry)
    entry.write_bytes(b"")
    post(client, "notes", source, 400)
    entry.write_text(json.dumps(dict(payload, step=3)))
    post(client, "notes", source, 400)
    original = portable_files.is_private
    monkeypatch.setattr(
        studies.portable_files, "is_private", lambda p, **kw: p != entry and original(p, **kw)
    )
    assert "privacy" in post(client, "notes", source, 400)["error"]


def test_blank_notes_nonperiodic_and_size_limits(lab):
    client, folder, db = lab
    source = insert(db, data())
    text = post(client, "support", {"folder": str(folder), "spec": source})["summary"]["methods"]
    assert "No notes" in text
    post(client, "support", {"spec": source}, 400)
    cell = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    periodic = insert(db, data([{"cell_angstrom": cell}]))
    large = insert(db, data([{}] * 2001))
    for selection in (periodic, large):
        post(
            client,
            "cluster",
            {
                **selection,
                "field": "energy_hartree",
                "temperature": 298.15,
                "order_confirmed": True,
                "cutoff": 0.4,
            },
            400,
        )
        post(client, "support", {"folder": str(folder), "spec": selection}, 400)


def test_grid_bounds_and_adapter_guard(lab, monkeypatch):
    from chemrefine.gui import study_grid

    client, folder, _ = lab
    spec = inputs("relative")
    post(
        client,
        "create",
        dict(spec, approval=post(client, "preview", spec)["approval"], confirm=True),
        400,
    )
    with monkeypatch.context() as m:
        m.setattr(study_grid, "iter_frames", lambda *args: ())
        post(client, "preview", inputs(folder), 400)
    with monkeypatch.context() as m:
        m.setattr(study_grid, "get_engine", lambda name: None)
        post(client, "preview", inputs(folder), 400)
    post(
        client,
        "preview",
        inputs(
            folder,
            xyz='2\nLattice="1 0 0 0 1 0 0 0 1" Properties=species:S:1:pos:R:3\nH 0 0 0\nH 0 0 1\n',
        ),
        400,
    )
    monkeypatch.setattr(engine, "_ENERGY_TEMPLATE", 'atom=options["extra"]["geometry_angstrom"]')
    with pytest.raises(ConfigError, match="solvent model"):
        get_engine("pyscf").study_recipe("HF", "def2-SVP", symbols=("H",), dielectric=20)


def test_unsafe_grid_and_note_sizes(lab, monkeypatch):
    from chemrefine.gui import studies, study_grid

    client, folder, db = lab
    # Trigger both byte budgets with tiny fixtures.
    monkeypatch.setattr(study_grid, "_MAX_GRID_BYTES", 10)
    post(client, "preview", inputs(folder), 400)
    monkeypatch.setattr(studies, "_NOTE_BYTES", 8)
    source = insert(db, data())
    post(
        client,
        "append",
        {**source, "title": "Entry", "text": "test", "citation": "", "confirm": True},
        400,
    )


def test_ui_cell_signs_guard_and_review_binding():
    from test_cluster_builder import _run

    result = _run("""
      const s=b.studies;
      b.page="studies";
      s.xyz="1\\n\\nH 0 0 0";s.spins="2";s.media="gas, trial=20";
      b.api=async (method,url,body)=>{calls.push({url,body});
        return {approval:"signed",summary:{ready:4}}};
      await b.studyReview(); s.cores=6; await b.studyReview(true);
      const stale=s.error; await b.studyReview();
      window.confirm=()=>false; await b.studyReview(true);
      b.staticMode=true;window.confirm=()=>true;await b.studyReview(true);
      send({calls,stale});
    """)
    assert len(result["calls"]) == 2 and all(
        c["url"] == "/api/studies/preview" for c in result["calls"]
    )
    assert "changed" in result["stale"]
    assert result["calls"][0]["body"]["spec"]["media"] == [
        {"name": "gas", "dielectric": None},
        {"name": "trial", "dielectric": 20},
    ]
