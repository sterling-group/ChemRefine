"""Desktop protocol checks using real engine writers, parsers and no job submission."""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
from pathlib import Path

import pytest
from ase import Atoms
from test_gui_assets import _node_or_skip

from chemrefine import portable_files, workflows
from chemrefine.config import load_config
from chemrefine.engines.api import get_engine
from chemrefine.engines.orca import inspect
from chemrefine.gui import protocols
from chemrefine.gui.app import create_app
from chemrefine.state import PipelineState, Structure
from chemrefine.step import build_context, preflight_batches
from chemrefine.validate import validate_config_file

SITE = "http://127.0.0.1:34111"
HEADERS = {"Origin": SITE, "X-ChemRefine-Token": "private"}
DATA = Path(__file__).parent / "data" / "engines" / "orca"
XYZ = "2\nDihydrogen\nH 0 0 0\nH 0 0 0.74\n"


def session(desktop=True):
    return create_app(token="private", desktop=desktop, heartbeat=lambda: None).test_client()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    return session()


def post(client, action, data, code=200):
    res = client.post("/api/protocols/" + action, base_url=SITE, headers=HEADERS, json=data)
    assert res.status_code == code, res.text[:400]
    assert res.cache_control.no_store
    return res.get_json()


def request_for(tmp_path, **options):
    spec = {"xyz": XYZ, "charge": 0, "multiplicity": 1, **options}
    return {"spec": spec, "folder": str(tmp_path)}


def test_desktop_auth_and_malformed_requests(client, tmp_path):
    body = request_for(tmp_path)
    path = "/api/protocols/preview"
    assert client.post(path, json=body, base_url=SITE).status_code == 401
    cross = dict(HEADERS, Origin="http://other.invalid")
    assert client.post(path, headers=cross, json=body, base_url=SITE).status_code == 400
    post(session(False), "preview", body, 400)
    post(client, "preview?other=1", body, 400)
    post(client, "analyze", {"path": "/etc/passwd"}, 400)
    post(client, "analyze", {"text": "random"}, 400)
    post(client, "options", {"unexpected": True}, 400)
    result = post(client, "options", {})
    assert set(result["targets"]) == {"native", "gpu"}
    assert result["xyz"] == workflows.water_inputs()["step1.xyz"]
    assert not list(tmp_path.iterdir())


def test_signed_create_replays_and_changes(client, tmp_path):
    body = request_for(tmp_path, method="B3LYP", solvent="water", waters=3)
    review = post(client, "preview", body)
    approved = dict(body, confirm=True, approval=review["approval"])
    for false in (False, 1, "yes"):
        post(client, "create", dict(approved, confirm=false), 400)
    post(client, "create", dict(approved, folder=str(tmp_path.parent)), 400)
    post(client, "create", dict(approved, spec={**body["spec"], "cores": 5}), 400)
    post(session(), "create", approved, 400)
    assert not list(tmp_path.iterdir())
    saved = post(client, "create", approved)
    root = Path(saved["folder"])
    assert portable_files.is_private(root, directory=True)
    assert saved["warnings"] == [] and root.parent == tmp_path
    assert json.loads((root / "protocol.json").read_text()) == review["summary"]
    assert not (root / "outputs").exists()
    for name, content in review["files"].items():
        assert (root / name).read_text() == content
    stages = review["summary"]["steps"]
    assert [s["kind"] for s in stages] == ["shell", "opt", "freq", "sp"]
    assert inspect.assembly_settings(stages[0]["example"].split("* xyzfile")[0]).count == 3
    assert all("CPCM(water)" in s["example"] for s in stages[1:])
    assert sum(r["count"] for r in review["summary"]["basis"]) == 11
    post(client, "create", approved, 400)
    assert list(tmp_path.iterdir()) == [root]


@pytest.mark.parametrize("method", ["PBE", "PBE0", "B3LYP", "RI-B2PLYP", "DLPNO-CCSD(T)"])
def test_real_native_writers_and_batch_preflight(tmp_path, method):
    spec = protocols.Protocol(
        **request_for(tmp_path, refinement=method, solvent="methanol", cores=2, maxcore=1600)[
            "spec"
        ]
    )
    report, files = protocols.prepare(spec, tmp_path)
    assert report["allocation_mb"] == 4267
    path = workflows.write_study(files, tmp_path / "trial")
    assert validate_config_file(path).ok
    config = load_config(path)
    preflight_batches(config, config.steps, local=True)
    seed = PipelineState(
        structures=(
            Structure(
                id="0",
                atoms=Atoms(
                    "H2",
                    positions=[
                        [0, 0, 0],
                        [0, 0, 0.74],
                    ],
                ),
            ),
        )
    )
    for step, card in zip(config.steps, report["steps"], strict=True):
        engine = get_engine(step.engine)
        ctx = build_context(config, step, seed, engine)
        target, _, _ = engine.prepare(ctx).files[0]
        actual = target.read_text()
        assert "* xyzfile 0 1" in actual and "CPCM(methanol)" in actual
        assert actual.split("* xyzfile")[0] == card["example"].split("* xyzfile")[0]
        assert inspect.inspect_template(actual).has_freq == (card["kind"] == "freq")
        assert ctx.operation == inspect.inspect_template(actual).operation
        assert engine.memory_mb(ctx) == report["allocation_mb"]
    assert method in actual
    if method in {"RI-B2PLYP", "DLPNO-CCSD(T)"}:
        assert "def2-TZVPP/C" in actual
    assert ("TightPNO" in actual) == (method == "DLPNO-CCSD(T)")


def test_gpu_preflight_and_render(tmp_path):
    spec = protocols.Protocol(**request_for(tmp_path, target="gpu", mode="sp")["spec"])
    _, files = protocols.prepare(spec, tmp_path)
    path = workflows.write_study(files, tmp_path / "gpu")
    config = load_config(path)
    assert validate_config_file(path).warnings == ()
    [step] = config.steps
    engine = get_engine(step.engine)
    assert config.max_gpus == 1 and engine.backend_requirement(step.options).extra == "pyscf-gpu"
    assert step.options["device"] == "cuda" and step.options["df"]
    seed = PipelineState(
        structures=(
            Structure(
                id="0",
                atoms=Atoms(
                    "H2",
                    positions=[
                        [0, 0, 0],
                        [0, 0, 0.74],
                    ],
                ),
            ),
        )
    )
    ctx = build_context(config, step, seed, engine)
    assert engine.gpus(ctx) == 1
    script = engine.prepare(ctx).files[0][0].read_text()
    ast.parse(script)
    assert ".density_fit().to_gpu()" in script and "not converged" in script
    assert "$XYZ_PATH" not in script and "_inp.xyz" in script


@pytest.mark.parametrize(
    ("symbol", "core"),
    [
        ("Kr", 0),
        ("Rb", 28),
        ("Xe", 28),
        ("Cs", 46),
        ("La", 46),
        ("Ce", 28),
        ("Lu", 28),
        ("Hf", 60),
        ("Rn", 60),
    ],
)
def test_ecp_selection(client, tmp_path, symbol, core):
    xyz = f"2\nseed\n{symbol} 0 0 0\n{symbol} 0 0 3\n"
    review = post(client, "preview", request_for(tmp_path, xyz=xyz, mode="sp"))
    el = review["summary"]["basis"][0]
    assert el["core"] == core and el["element"] == symbol and el["count"] == 2
    assert (el["ecp"] == "def2-ECP") == bool(core)


def test_anion_diffuse_default_and_guard_against_screen_reader(client, tmp_path, monkeypatch):
    path = tmp_path / "orca"
    path.touch(mode=0o700)
    monkeypatch.setattr(protocols.shutil, "which", lambda _name: str(path))
    body = request_for(tmp_path, charge=-1, multiplicity=2)
    review = post(client, "preview", body)["summary"]
    assert review["executables"] == {}
    assert any("screen reader" in msg for msg in review["warnings"])
    assert all(s["basis"] == "def2-TZVPD" for s in review["steps"])
    (tmp_path / "orca_2json").touch(mode=0o700)
    assert post(client, "preview", body)["summary"]["executables"] == {"orca": str(path)}


@pytest.mark.parametrize(
    "options",
    [
        {"xyz": XYZ * 2},
        {"xyz": "1\nbad\nRa 0 0 0\n"},
        {"xyz": " "},
        {"multiplicity": 2},
        {"xyz": "1\nbad\nRb 0 0 0\n", "charge": 11, "mode": "sp"},
        {"waters": -1},
        {"waters": 1, "mode": "sp"},
        {"solvent": "methanol", "waters": 1},
        {"cores": 0},
        {"multiplicity": 3, "refinement": "RI-B2PLYP"},
        {"basis": "bad\n%scf end"},
        {"refinement": "PBE\n$NEW_JOB"},
        {"executable": "/untrusted"},
        {"target": "gpu"},
        {"target": "gpu", "mode": "sp", "solvent": "water"},
        {"target": "gpu", "mode": "sp", "refinement": "RI-B2PLYP"},
        {"target": "gpu", "mode": "sp", "xyz": "1\nbad\nXe 0 0 0\n"},
    ],
)
def test_bad_input(client, tmp_path, options):
    post(client, "preview", request_for(tmp_path, **options), 400)
    assert not list(tmp_path.iterdir())


def test_read_recorded_hessian_and_missing_table(client):
    content = (DATA / "freq" / "step1_0.out").read_text()
    report = post(client, "analyze", {"text": content})["report"]
    assert report["complete"] and report["scf"] and report["optimized"]
    assert report["energy_hartree"] == pytest.approx(-56.423114636134)
    assert report["gibbs_hartree"] == pytest.approx(-56.40854764)
    assert report["last_scf_cycles"] == 3 and len(report["series"]["energy"]) == 4
    assert report["imaginary_modes"] == [6] and len(report["frequencies_cm"]) == 6
    for text in (
        content.replace("VIBRATIONAL FREQUENCIES", "missing"),
        content.replace("3765.42 cm**-1", "missing"),
    ):
        missing = post(client, "analyze", {"text": text})["report"]
        assert missing["imaginary_modes"] is None and not missing["complete"]
    post(client, "analyze", {"text": content + content}, 400)
    interrupted = (DATA / "opt_killed" / "step1_0.out").read_text()
    assert not post(client, "analyze", {"text": interrupted})["report"]["complete"]


def test_reviewed_recovery_and_last_scf_verdict(client, tmp_path):
    text = "SCF CONVERGED AFTER 5 CYCLES\nSCF NOT CONVERGED AFTER 125 CYCLES\n"
    failed = post(client, "analyze", {"text": text})
    assert not failed["report"]["complete"]
    key = failed["recovery"]
    assert key["sha256"] == hashlib.sha256(text.encode()).hexdigest()
    recovered = post(client, "analyze", {"text": text + "SCF CONVERGED AFTER 3 CYCLES"})
    assert recovered["recovery"] is None
    body = request_for(tmp_path, recovery=key)
    review = post(client, "preview", body)
    assert "SlowConv" in review["files"]["templates/step1.inp"]
    assert "MaxIter 500" in review["files"]["templates/step3.inp"]
    assert key["signature"] not in review["files"]["protocol.json"]
    post(session(), "preview", body, 400)
    post(client, "preview", request_for(tmp_path, recovery=dict(key, sha256="a" * 64)), 400)
    assert not list(tmp_path.iterdir())


def test_js_draft_and_stale_review_guard():
    code = (Path(protocols.__file__).parent / "static/protocols.js").read_text()
    subprocess.run(
        [
            _node_or_skip("exercise protocol controls"),
            "-e",
            code
            + """
    const assert=require('node:assert/strict');
    (async()=>{
      const b=protocolStudio();
      b.protocolRestore();
      assert.equal(b.protocolDraft(),null);
      b.protocol.spec.xyz='seed';
      const p=b.protocol;
      p.review={raw:JSON.stringify(b.protocolBody()),approval:'private',summary:{title:'test'}};
      assert.equal(b.protocolRecords().length,1);
      p.spec.charge=1;
      await b.protocolReview(true);
      assert.equal(p.review,null);
      assert.match(p.error,/changed/);
      const draft=b.protocolDraft();
      b.protocolRestore({...draft,approval:'bad',saved:{path:'/untrusted'}});
      assert.equal(b.protocol.spec.xyz,'seed');
      assert.equal(b.protocol.saved,null);
      assert.equal(b.protocol.review,null);
    })().catch(e=>{console.error(e);process.exitCode=1});
    """,
        ],
        check=True,
    )
