"""Monitor real isolated workflow folders and journals. No calculation or scheduler."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_pyscf_calculation_recipe import worker as worker

from chemrefine import cache, execution, ids, pipeline
from chemrefine.config import load_config
from chemrefine.gui import monitor
from chemrefine.gui.app import create_app
from chemrefine.gui.monitor_trace import trace
from chemrefine.state import FailureKind, FailureRecord

_SITE = "http://127.0.0.1:31516"
_HEADERS = {"Origin": _SITE, "X-ChemRefine-Token": "local"}
_ROUTE = "/api/monitor/inspect"
_DATA = Path(__file__).parent / "data/engines"
_SEED = "2\nexample\nH 0 0 0\nH 0 0 1\n"


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    cfg = tmp_path / "input.yaml"
    cfg.write_text("steps:\n  - {step: 1, engine: orca, operation: opt}\n")
    return SimpleNamespace(
        path=cfg,
        client=create_app(token="local", desktop=True, heartbeat=lambda: None).test_client(),
        cfg=load_config(cfg),
        folder=tmp_path / "outputs/step1",
    )


def inspect(s, status=200, **params):
    response = s.client.post(
        _ROUTE, json={"config_path": str(s.path), **params}, headers=_HEADERS, base_url=_SITE
    )
    assert response.status_code == status, response.text[:350]
    assert "PRIVATE" not in response.text and response.cache_control.no_store
    return response.get_json()


def test_gate(session):
    s = session
    data = {"config_path": str(s.path)}
    for edit in [{}, {"Origin": "https://foreign.example"}, {"Origin": "http://localhost:123"}]:
        headers = {"X-ChemRefine-Token": "local", **edit}
        assert s.client.post(_ROUTE, json=data, base_url=_SITE, headers=headers).status_code == 400
    assert s.client.post(_ROUTE, json=data, base_url=_SITE).status_code == 401
    variants: list[dict[str, Any]] = [
        {"environ_overrides": {"REMOTE_ADDR": "192.0.2.1"}},
        {"query_string": "peek=1"},
        {"json": {"config_path": "x" * 8500}},
        {"data": b"blob"},
    ]
    for extra in variants:
        payload = {"json": data} if "data" not in extra else {}
        payload.update(extra)
        assert s.client.post(_ROUTE, base_url=_SITE, headers=_HEADERS, **payload).status_code == 400
    c = create_app(token="local").test_client()
    assert c.post(_ROUTE, json=data, base_url=_SITE, headers=_HEADERS).status_code == 400
    for invalid in [
        {"step": True},
        {"structure_id": ".."},
        {"structure_id": "1/2"},
        {"path": "PRIVATE"},
        {"step": 0},
        {"step": 9},
        {"structure_id": "4"},
    ]:
        inspect(s, 400, **invalid)
    assert not s.folder.parent.exists()


def test_empty_and_progressive_engine_output_is_private(session):
    s = session
    state = inspect(s)
    assert state["state"] == "not-started" and not state["running"]
    assert state["structure_id"] is None and state["recovery"]["action"] is None
    assert not s.folder.parent.exists()
    folder = s.folder / "2-1"
    folder.mkdir(parents=True)
    out = folder / "step1_2-1.out"
    inp = folder / "step1_2-1_inp.xyz"
    inp.write_text(_SEED)
    out.write_text(
        "PRIVATE from a log\nFINAL SINGLE POINT ENERGY -4.1\nFINAL SINGLE POINT ENERGY -4."
    )
    before = {f.name: f.read_bytes() for f in folder.iterdir()}
    one = inspect(s, step=1, structure_id="2-1")
    assert one["steps"] == [{"step": 1, "engine": "orca", "structures": ["2-1"]}]
    assert one["series"]["energy"] == [-4.1] and one["frames"][0]["symbols"] == ["H", "H"]
    assert one["partial"] and one["updated"] and one["state"] == "untracked"
    assert before == {f.name: f.read_bytes() for f in folder.iterdir()}
    with out.open("a") as f:
        f.write("2D+00\n")
    two = inspect(s)
    assert two["series"]["energy"] == [-4.1, -4.2] and not two["partial"]


def test_recovery_requires_clear_journal_and_current_configuration(session):
    s = session
    s.folder.mkdir(parents=True)
    with pytest.raises(KeyboardInterrupt), execution.recording(s.cfg, "run"):
        raise KeyboardInterrupt
    state = inspect(s)
    assert state["state"] == "interrupted" and state["recovery"]["action"] == "resume"
    assert state["run_id"]
    with pipeline.run_lock(s.cfg.output_dir), execution.recording(s.cfg, "resume"):
        state = inspect(s)
        assert state["state"] == "running" and state["running"]
        assert state["recovery"]["action"] is None
    state = inspect(s)
    assert state["state"] == "completed" and state["recovery"]["action"] is None
    cache.save_failure_records(s.folder, [FailureRecord("0", FailureKind.NOT_CONVERGED, "PRIVATE")])
    state = inspect(s)
    assert state["recovery"]["action"] == "rerun-errors" and state["recovery"]["target"] == 1
    assert state["issues"][0]["code"] == "not_converged"
    cache.save_failure_records(s.folder, [FailureRecord("0", FailureKind.UNREADABLE, "PRIVATE")])
    assert inspect(s)["recovery"]["action"] is None
    with s.path.open("a") as f:
        f.write("max_cores: 8\n")
    assert "differs" in inspect(s)["recovery"]["reason"]


def test_pending_submission_blocks_resume_even_after_interruption(session):
    s = session
    for name in ("0", "1"):
        (s.folder / name).mkdir(parents=True)
    inp = s.folder / "1" / "step1_1.inp"
    inp.write_text("PRIVATE")
    with pytest.raises(KeyboardInterrupt), execution.recording(s.cfg, "run"):
        key = execution.intent(
            SimpleNamespace(step_cfg=s.cfg.steps[0]),
            [(inp, inp.with_suffix(".out"), "1")],
            inp,
            local=False,
            batch="cr1234567890",
            array=False,
            ntasks=1,
            cpus_per_task=2,
            gpus=0,
            memory_mb=1024,
        )
        execution.accepted(key, "5678", pid=None)
        raise KeyboardInterrupt
    view = inspect(s)
    assert view["recovery"]["action"] is None and "unresolved" in view["recovery"]["reason"]
    assert view["structure_id"] == "1"
    assert view["attempts"] == [
        {"attempt_id": key, "job_id": "5678", "state": "accepted", "step": 1, "local": False}
    ]
    assert inspect(s, structure_id="0")["structure_id"] == "0"


def test_skip_and_best_are_not_pending(session):
    s = session
    s.path.write_text("steps:\n  - {step: 1, engine: orca, operation: opt, on_failure: skip}\n")
    cfg = load_config(s.path)
    s.folder.mkdir(parents=True)
    cache.save_failure_records(s.folder, [FailureRecord("0", FailureKind.FAILED, "PRIVATE")])
    assert inspect(s)["recovery"]["action"] is None
    with execution.recording(cfg, "run"):
        pass
    assert "resolved" in inspect(s)["recovery"]["reason"]
    with pytest.raises(RuntimeError), execution.recording(cfg, "run"):
        raise RuntimeError
    state = inspect(s)
    assert state["state"] == "failed" and state["recovery"]["action"] == "resume"


@pytest.mark.parametrize(
    "content", ["PRIVATE!", "{}", "[{}]", '[{"structure_id":"../PRIVATE","kind":"failed"}]']
)
def test_ledger_corruption_refuses_suggestions(session, content):
    s = session
    ledger = cache.failed_jobs_path(s.folder)
    ledger.parent.mkdir(parents=True)
    ledger.write_text(content)
    inspect(s, 400)


@pytest.mark.skipif(os.name == "nt", reason="POSIX link permissions")
@pytest.mark.parametrize("kind", ["step", "cache", "structure", "file", "pipe", "hardlink"])
def test_refuse_links_and_pipes(session, kind):
    s = session
    other = s.path.parent / "outside"
    other.mkdir()
    if kind == "step":
        s.folder.parent.mkdir()
        s.folder.symlink_to(other)
    elif kind == "cache":
        s.folder.mkdir(parents=True)
        ids.cache_dir(s.folder).symlink_to(other)
    elif kind == "structure":
        s.folder.mkdir(parents=True)
        (s.folder / "0").symlink_to(other)
    else:
        target = s.folder / "0" / "step1_0.out"
        target.parent.mkdir(parents=True)
        if kind == "file":
            target.symlink_to(s.path)
        elif kind == "hardlink":
            target.hardlink_to(s.path)
        else:
            os.mkfifo(target)
    inspect(s, 400)


def test_capped_history_and_selected_late_id(session, monkeypatch):
    s = session
    monkeypatch.setattr(monitor, "_MAX_STRUCTURES", 1)
    monkeypatch.setattr(monitor, "_MAX_ROWS", 2)
    for n in ("0", "1"):
        (s.folder / n).mkdir(parents=True)
    cache.save_failure_records(
        s.folder, [FailureRecord(str(i), FailureKind.FAILED, "PRIVATE") for i in range(3)]
    )
    result = inspect(s, structure_id="1")
    assert result["steps"][0]["structures"] == ["1"] and len(result["issues"]) == 2
    assert any("abbreviated" in s for s in result["notes"])


def test_tail_bounds_and_hidden_logs(session):
    s = session
    d = s.folder / "0"
    d.mkdir(parents=True)
    (d / "step1_0.out").write_text(
        "FINAL SINGLE POINT ENERGY -99\n"
        + "x" * monitor._TAIL
        + "\nFINAL SINGLE POINT ENERGY -44\n"
    )
    (d / "step1_0.err").write_text(
        "PRIVATE\nslurmstepd: error: Detected 1 oom_kill event\n"
        "Disk quota exceeded\nBFGS did not converge within the requested steps.\n"
        "SCF not converged\nDUE TO TIME LIMIT\nPREEMPTED\nCUDA out of memory\n"
        "license checkout failed\nModuleNotFoundError: PRIVATE\n"
    )
    data = inspect(s)
    assert data["partial"] and data["series"]["energy"] == [-44]
    assert {x["code"] for x in data["issues"]} == {
        "memory",
        "storage",
        "scf",
        "walltime",
        "optimization",
        "preemption",
        "gpu-memory",
        "license",
        "dependency",
    }
    assert monitor._read(d / "step1_0.out", 10)[2] is True


def test_actual_native_artifacts():
    f = _DATA / "orca/opt_killed/step1_0.out"
    snapshot = trace("orca", f.read_text())
    assert len(snapshot["frames"]) == 2
    samples = snapshot["series"]
    assert samples["energy"] == [-1.005106704672]
    assert samples["scf"] == [-1.054241403837, -1.054241403837]
    assert samples["gradient"] == [0.0974472836]
    assert samples["displacement"] == pytest.approx([0.079377])
    ext = trace("pyscf-extopt", (_DATA / "pyscf-extopt/opt/step1_0.out").read_text())
    assert len(ext["frames"]) == 5 and ext["series"]["energy"][0] == pytest.approx(
        -155.140892767700
    )
    qc = trace("qchem", (_DATA / "qchem/sp/step1_0.out").read_text())
    assert len(qc["frames"][0]["symbols"]) == 14
    assert qc["series"]["energy"] == pytest.approx([-721.7792406363, -721.7792413729])


def test_unfinished_and_incompatible_rows():
    frame = "CARTESIAN COORDINATES (ANGSTROEM)\n--\n"
    invalid = ["C NAN 0 0\n\n", "O 0 0 0\nH 1 0 1\n\n", "H 0 0 0", "Xyz 0 0 0\n\n"]
    for lines in invalid:
        sample = trace("orca", frame + lines, _SEED)
        assert (
            sample["partial"]
            and len(sample["frames"]) == 1
            and sample["frames"][0]["symbols"] == ["H", "H"]
        )
    assert trace("qchem", "Standard Nuclear Orientation (Angstroms)\n2 H 1 0 0\n\n")["partial"]
    sample = trace("orca", "FINAL SINGLE POINT ENERGY 1e999\nFINAL SINGLE POINT ENERGY -1-2\n")
    assert sample["partial"] and not sample["series"]["energy"]
    assert not trace("other", frame + "H 0 0 0\n\n")["frames"]
    assert not trace("orca", "", "2\nfoo\nO 0 0 0\n\n")["frames"]


def test_series_keep_only_the_last_complete_cycles():
    output = "Cycle Energy DIIS Error\n----\n1 -801.3 8e-2\n2 -801.4 1e-5\nend\n"
    sample = trace("qchem", output + "Cycle Energy DIIS Error\n1 -600.0 2e-4\n")
    assert sample["series"]["scf"] == [-600.0]
    table = trace(
        "pyscf", "cycle= 1 E= -1 delta_E= 0\ncycle= 2 E= -1.1\nconverged SCF energy = -1.1"
    )
    assert table["series"]["scf"] == [-1, -1.1] and table["series"]["energy"] == [-1.1]
    lines = "FINAL SINGLE POINT ENERGY -1.1\n" * 300
    sample = trace("orca", lines + "x" * 3000)
    assert len(sample["series"]["energy"]) == 200 and sample["partial"]
    repeated = trace("orca", "CARTESIAN COORDINATES (ANGSTROEM)\nH 0 0 0\n\n" * 120)
    assert len(repeated["frames"]) == 100 and repeated["partial"]


def test_pyscf_script_records(session):
    s = session
    s.path.write_text("steps:\n  - {step: 1, engine: pyscf, operation: sp}\n")
    folder = s.folder / "0"
    folder.mkdir(parents=True)
    (folder / "step1_0_inp.xyz").write_text(_SEED)
    (folder / "step1_0.json").write_text(
        json.dumps(
            {"energy_hartree": -1, "converged": False, "positions_angstrom": [[0, 0, 0], [0, 0, 1]]}
        )
    )
    result = inspect(s)
    assert result["series"]["energy"] == [-1] and result["frames"]
    assert "unconverged" in " ".join(result["notes"])
    for invalid in ("null", "{", "[]", "{}"):
        parsed = trace("pyscf", "CHEMREFINE_OPT " + invalid)
        assert parsed["partial"]


def test_real_generated_optimizer_progress_does_not_change_numerics(worker, capsys):
    import numpy as np

    def minimize(objective, initial, **kw):
        energy, gradient = objective(initial)
        assert energy == -1.12 and len(gradient) == 6
        return SimpleNamespace(success=True, nit=1, x=initial)

    worker.minimize.side_effect = minimize
    worker.grad.kernel.side_effect = [[[0, 0, -0.01], [0, 0, 0.01]], np.zeros((2, 3))]
    result = worker.calculate("optimize")
    logged = capsys.readouterr().out
    assert "CHEMREFINE_OPT " in logged
    trace_data = trace("pyscf", logged, footer=json.dumps(result))
    assert trace_data["series"]["gradient"] == pytest.approx([0.01 / 3**0.5, 0.0])
    assert trace_data["series"]["energy"] == [-1.12, -1.12]
    assert trace_data["frames"][0]["positions"] == result["positions_angstrom"]


def test_oversized_failure_ledger_and_read_failures_are_not_treated_as_empty(session, monkeypatch):
    ledger = cache.failed_jobs_path(session.folder)
    ledger.parent.mkdir(parents=True)
    ledger.write_text(" " * (monitor._TAIL + 1))
    inspect(session, 400)

    def blocked(path):
        raise PermissionError("PRIVATE")

    monkeypatch.setattr(monitor, "load_config", blocked)
    inspect(session, 400)


def test_absent_latest_task_does_not_fabricate_a_directory(session):
    s = session
    directory = s.folder / "0"
    directory.mkdir(parents=True)
    inp = directory / "step1_0.inp"
    inp.write_text("input")
    with execution.recording(s.cfg, "run"):
        execution.intent(
            SimpleNamespace(step_cfg=s.cfg.steps[0]),
            [(inp, inp.with_suffix(".out"), "2")],
            inp,
            local=False,
            batch="cr1234567890",
            array=False,
            ntasks=1,
            cpus_per_task=2,
            gpus=0,
            memory_mb=1024,
        )
    data = inspect(s)
    assert data["structure_id"] == "0" and data["recovery"]["action"] is None
    with s.path.open("a") as f:
        f.write("  - {step: 2, engine: orca, operation: opt}\n")
    (s.folder.parent / "step2" / "1").mkdir(parents=True)
    data = inspect(s, step=2)
    assert data["structure_id"] == "1" and data["step"] == 2


def test_skip_unrecognized_and_invalid_numbers():
    assert not trace("pyscf", "converged SCF energy = nan")["series"]["energy"]
    assert not trace("orca", "Norm of the Cartesian gradient ... 1\nMissing\n")["series"][
        "gradient"
    ]
    assert not trace("pyscf", "", _SEED, '{"energy_hartree":0.1}')["series"]["gradient"]
    assert [i["code"] for i in monitor._issues([], 1, "0", "CUDA out of memory")] == ["gpu-memory"]
