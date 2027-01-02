"""Trajectory invariants, biased force checks and local desktop approval round trips."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from chemrefine.errors import ConfigError
from chemrefine.gui import atomistic as md
from chemrefine.gui import atomistic_analysis as analysis
from chemrefine.gui import atomistic_worker as worker
from chemrefine.gui.app import create_app

AR = "2\nPair\nAr 0 0 0\nAr 3.8 0.1 0\n"
WATER = "3\nWater\nO 0 0 0\nH 0.957 0 0\nH -0.239 0.927 0\n"
BASE = {
    "xyz": AR,
    "method": "lj",
    "steps": 40,
    "dt": 1.0,
    "stride": 2,
    "temperature": 20.0,
    "bins": 8,
}
SITE = "http://127.0.0.1:45452"
HEADERS = {"Origin": SITE, "X-ChemRefine-Token": "session"}


def spec(**overrides):
    return md.prepare(md.Plan.model_validate({**BASE, **overrides}))[0]


@pytest.mark.parametrize(
    "settings",
    [
        {"first": 0},
        {"first": 2},
        {"second": 3},
        {"discard": 40},
        {"xyz": WATER},
        {"xyz": AR.replace("3.8", "0.1")},
        {"mode": "umbrella", "centers": [3.9, 3.8]},
        {"mode": "umbrella", "centers": [3.8, 3.8]},
        {"mode": "umbrella", "centers": [3.8]},
        {"mode": "meta", "pace": 41},
        {"mode": "meta", "friction": 0},
        {"mode": "meta", "pace": 1, "steps": 600},
        {"stride": 3},
        {"seed": True},
        {"temperature": float("nan")},
        {"width": 0.0},
        {"dt": 5.1},
        {"steps": 10000, "stride": 1},
        {"method": "ab_initio", "steps": 250},
        {"method": "neural", "xyz": WATER, "charge": 2},
        {"mode": "umbrella", "steps": 30000, "centers": [3.8, 3.9]},
        {"method": "trajectory", "xyz": AR + WATER},
        {"method": "trajectory", "xyz": AR},
        {"xyz": AR.replace("Pair", 'Lattice="1 0 0 0 1 0 0 0 1" pbc=F')},
        {"method": "mmff", "xyz": WATER.replace("Water", "charge=2")},
    ],
)
def test_bad_settings(settings):
    with pytest.raises((ValueError, ConfigError)):
        spec(**settings)


@pytest.mark.parametrize("method,xyz", [("mmff", WATER), ("lj", AR)])
def test_classical_force_sign_units_and_total_momentum(method, xyz):
    s = spec(method=method, xyz=xyz)
    info, evaluate = worker._classical(s)
    assert info["engine_version"]
    p = np.array(s["positions"])
    energy, force = evaluate(p)
    delta = np.zeros_like(p)
    delta[1, 0] = 1e-6
    slope = (evaluate(p + delta)[0] - evaluate(p - delta)[0]) / 2e-6
    assert np.isfinite(energy)
    assert force[1, 0] == pytest.approx(-slope, rel=1e-6, abs=1e-8)
    assert force.sum(axis=0) == pytest.approx(np.zeros(3), abs=1e-8)


@pytest.mark.parametrize("target,hills", [(3.5, []), (None, [3.75, 3.85, 3.86])])
def test_bias_matches_derivative(target, hills):
    s = spec()
    x = np.array(s["positions"])
    r, v, f = worker.bias(s, x, target, hills)
    assert r == pytest.approx(math.hypot(3.8, 0.1))
    assert v > 0
    d = np.zeros_like(x)
    d[0, 1] = 1e-6
    slope = (
        worker.bias(s, x + d, target, hills)[1] - worker.bias(s, x - d, target, hills)[1]
    ) / 2e-6
    assert f[0, 1] == pytest.approx(-slope, rel=1e-6)
    assert f[0] == pytest.approx(-f[1])


def simulate(s):
    info = worker.calculate(s, None, lambda event: pytest.fail("review cannot step"))
    return worker.calculate(s, info["engine_version"], lambda event: None)


def test_velocity_verlet_nve_and_reproducibility():
    s = spec(friction=0, steps=120, seed=45)
    data = simulate(s)
    assert data == simulate(s)
    assert data != simulate({**s, "seed": 55})
    xyz = np.array([r["positions"] for r in data["rows"]])
    assert np.max(np.abs(xyz.mean(axis=1) - xyz[0].mean(axis=0))) < 1e-12
    assert np.ptp([r["total"] for r in data["rows"]]) < 1e-7
    report = analysis.analyze(s, data)
    assert report["profile"]["issue"] and not report["profile"]["kj"]
    assert data["rows"][0]["rmsd"] < 1e-12


def test_hill_pace_excludes_equilibration_and_uses_negative_bias():
    s = spec(mode="meta", pace=10, discard=10)
    data = simulate(s)
    w = data["windows"][0]
    assert len(w["samples"]) == 30
    assert w["hills"] == w["samples"][9::10]
    assert data["rows"][9]["bias"] == 0
    assert data["rows"][10]["bias"] == s["height"]
    profile = analysis.analyze(s, data)["profile"]
    expected = (
        -np.exp(
            -0.5 * ((np.array(profile["distance"])[:, None] - w["hills"]) / s["width"]) ** 2
        ).sum(axis=1)
        * s["height"]
    )
    keep = np.array(profile["total"]) > 0
    reference = expected[keep] - expected[keep].min()
    assert [v for v in profile["kj"] if v is not None] == pytest.approx(reference * s["ev_kj"])
    w["hills"].pop()
    with pytest.raises(ConfigError):
        analysis.analyze(s, data)


def test_umbrella_distinct_streams_and_overlap():
    s = spec(mode="umbrella", centers=[3.79, 3.81], steps=80)
    data = simulate(s)
    w1, w2 = data["windows"]
    assert w1["samples"] != w2["samples"]
    report = analysis.analyze(s, data)
    assert len(data["rows"]) == 2 * report["per_window"]
    assert report["profile"]["iterations"] > 0
    assert min(v for v in report["profile"]["kj"] if v is not None) == 0
    w2["samples"] = [v + 1 for v in w2["samples"]]
    disconnected = analysis.profile(s, data["windows"])
    assert not disconnected["kj"]
    assert "overlap" in disconnected["issue"]


def test_wham_recovers_known_distribution_with_unequal_window_sizes():
    probability = np.array([0.1, 0.4, 0.2, 0.3])
    bias = np.array([[0, 1, 4, 9], [4, 1, 0, 1]], dtype=float)
    counts = probability * np.exp(-bias)
    counts *= np.array([[700], [250]]) / counts.sum(axis=1, keepdims=True)
    recovered, iterations = analysis.wham(counts, bias)
    assert iterations > 1 and np.exp(recovered) == pytest.approx(probability, abs=1e-8)


def test_import_removes_translation_rotation_but_preserves_chirality():
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    def frame(x):
        return "4\nframe\n" + "".join(f"C {a} {b} {c}\n" for a, b, c in x)

    s = spec(
        method="trajectory", xyz=frame(points) + frame(points[:, [1, 2, 0]] + 3) + frame(-points)
    )
    data = simulate(s)
    report = analysis.analyze(s, data)
    assert [r["cluster"] for r in data["rows"]] == [0, 0, 1]
    assert report["clusters"] == [{"frame": 0, "size": 2}, {"frame": 2, "size": 1}]
    assert not report["profile"]["kj"] and "kinetic" not in data["rows"][0]
    data["rows"][1]["positions"][0][0] += 0.5
    with pytest.raises(ConfigError):
        analysis.analyze(s, data)


def test_neural_requires_operator_pinned_local_file(monkeypatch):
    monkeypatch.delenv("CHEMREFINE_ATOMISTIC_MODEL", raising=False)
    s = spec(method="neural", xyz=WATER)
    with pytest.raises(ConfigError, match="trusted local"):
        md.Session().review(s, "")


def test_desktop_one_shot_review_execution_and_movie(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CHEMREFINE_NO_UPDATE_CHECK", "1")
    app = create_app(token="session", desktop=True)
    client = app.test_client()

    def post(action, body, status=200, origin=SITE):
        r = client.post(
            "/api/atomistic/" + action,
            base_url=SITE,
            headers={**HEADERS, "Origin": origin},
            json=body,
        )
        assert r.status_code == status, r.get_json()
        assert r.cache_control.no_store
        return r.get_json()

    try:
        plan = {**BASE, "steps": 6}
        post("review", plan, 400, origin="http://localhost:8000")
        post("recent", {"x": True}, 400)
        post("review", {"x": True}, 400)
        review = post("review", plan)
        assert not post("recent", {})["jobs"]
        ticket = {"plan": plan, "approval": review["approval"], "confirm": True}
        post("start", {**ticket, "confirm": 1}, 400)
        post("start", {**ticket, "plan": {**plan, "steps": 8}}, 400)
        job = post("start", ticket)
        assert post("start", ticket)["id"] == job["id"]
        ref = {"id": job["id"]}
        for _ in range(160):
            job = post("status", ref)
            if job["phase"] != "running":
                break
            time.sleep(0.05)
        assert job["phase"] == "complete"
        assert post("cancel", ref)["phase"] == "complete"
        result = post("result", ref)
        assert len(result["data"]["rows"]) == 4 and result["source"]["spec"]["steps"] == 6
        movie = {
            **ref,
            "digest": result["digest"],
            "window": 0,
            "fps": 12,
            "folder": str(tmp_path),
            "confirm": True,
        }
        post("movie", {**movie, "digest": "0" * 64}, 400)
        post("movie", {**movie, "window": 1}, 400)
        directory = Path(post("movie", movie)["path"])
        with Image.open(directory / "trajectory.gif") as image:
            assert image.size == (960, 540) and image.n_frames == 4
        assert len((directory / "trajectory.csv").read_text().splitlines()) == 5
        assert len((directory / "trajectory.window-1.xyz").read_text().splitlines()) == 16
        assert "approval" not in json.loads((directory / "trajectory.json").read_bytes())
        assert len(post("recent", {})["jobs"]) == 1
    finally:
        app.extensions["atomistic_jobs"].close()


def test_joint_surface_uses_only_saved_unbiased_production_frames():
    s = spec(method="mmff", xyz=WATER, steps=160, stride=2, discard=32, dt=0.25)
    grid = analysis.analyze(s, simulate(s))["landscape"]
    counts = np.array(grid["counts"])
    assert counts.sum() == 64
    for i, j in np.ndindex(counts.shape):
        if counts[i, j]:
            assert grid["kj"][i][j] == pytest.approx(
                -s["kb"] * s["ev_kj"] * s["temperature"] * np.log(counts[i, j] / counts.max())
            )
        else:
            assert grid["kj"][i][j] is None


def test_missing_mass_and_invalid_sampling_settings(monkeypatch):
    with pytest.raises(ConfigError, match="Recorded"):
        spec(method="trajectory", xyz=AR + AR, mode="meta")
    with pytest.raises(ConfigError, match="closed-shell"):
        spec(method="mmff", multiplicity=3)
    with pytest.raises(ConfigError, match="H through Ar"):
        spec(method="ab_initio", xyz=AR.replace("Ar", "Kr"))
    monkeypatch.setattr(md, "atomic_masses", {18: float("nan")})
    with pytest.raises(ConfigError, match="mass"):
        spec()


def test_missing_and_changed_adapters(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(md, "ENGINES", {})
    with pytest.raises(ConfigError, match="installed adapter"):
        md.Session().review(spec(method="ab_initio"), "")
    with pytest.raises(worker.Refusal, match="unavailable"):
        worker.calculate(spec(method="ab_initio"), None, print)
    with pytest.raises(worker.Refusal, match="does not match"):
        worker.calculate(spec(), None, print, SimpleNamespace(KIND="different"))
    with pytest.raises(worker.Refusal, match="changed"):
        worker.calculate(spec(), "invalid", print)
    session = SimpleNamespace(
        source_for=lambda _: {},
        result=lambda _: {"engine": "new"},
        review_for=lambda _: {"engine": "old"},
    )
    with pytest.raises(ConfigError, match="differs"):
        md._result(session, "key")


def test_failed_profiles_and_incomplete_windows():
    s = spec(mode="umbrella", centers=[3.8, 3.81], steps=210)
    data = simulate(s)
    with pytest.raises(ConfigError, match="Incomplete"):
        analysis.analyze(s, {**data, "rows": data["rows"][:-1]})
    # Only one observation connects two very cold, distant umbrellas.
    sparse = spec(mode="umbrella", centers=[1.0, 1.1], temperature=1, steps=200, bins=4)
    windows = [{"samples": [1.0] * 199 + [1.1]}, {"samples": [1.1] * 200}]
    result = analysis.profile(sparse, windows)
    assert result["overlap"] == [0.005] and not result["kj"] and result["iterations"] == 0
    assert "did not converge" in result["issue"]
    meta = spec(mode="meta", pace=40)
    assert "two hills" in analysis.profile(meta, simulate(meta)["windows"])["issue"]


def test_reject_invalid_forces_and_excess_heating(monkeypatch):
    from rdkit import Chem
    from rdkit.Chem import rdForceFieldHelpers

    s = spec()
    for source, evaluate, reason in [
        ({**s, "positions": [[0, 0, 0], [0, 0, 0]]}, lambda x: None, "collided"),
        (s, lambda x: (float("nan"), x), "invalid energies"),
        (s, lambda x: (1.0, x * 1e5), "Unstable"),
    ]:
        with pytest.raises(worker.Refusal, match=reason):
            worker._window(source, evaluate, lambda event: None, 0, None, np.random.default_rng(1))
    m = spec(method="mmff", xyz=WATER)
    monkeypatch.setattr(rdForceFieldHelpers, "MMFFGetMoleculeForceField", lambda *a, **k: None)
    with pytest.raises(worker.Refusal, match="MMFF94"):
        worker._classical(m)
    monkeypatch.setattr(Chem.Atom, "GetNumRadicalElectrons", lambda _: 1)
    with pytest.raises(worker.Refusal, match="MMFF94"):
        worker._classical(m)


def test_render_two_windows_and_write_no_accidental_join(tmp_path):
    from chemrefine.gui import atomistic_movie

    s = spec(method="mmff", xyz=WATER, steps=2, mode="umbrella", centers=[0.95, 0.96], dt=0.2)
    data = simulate(s)
    report = {"source": {"spec": s}, "data": data, **analysis.analyze(s, data)}
    with atomistic_movie._LOCK, pytest.raises(ConfigError, match="being rendered"):
        atomistic_movie.save(str(tmp_path), report, 1, 12)
    directory = Path(atomistic_movie.save(str(tmp_path), report, 1, 12)["path"])
    assert len(list(directory.glob("*.xyz"))) == 2
    far = AR.replace("3.8", "100.0")
    large = spec(method="trajectory", xyz=far + far.replace("100.0", "99.0"))
    payload = {"source": {"spec": large}, "data": simulate(large)}
    assert atomistic_movie._gif(payload, 0, 12)[0].startswith(b"GIF")


def test_isolated_protocol_and_parent_shutdown(monkeypatch, capsys):
    import io
    import runpy
    import sys
    from types import SimpleNamespace

    from chemrefine.engines.pyscf import atomistic as hf

    payload = json.dumps({"spec": spec(), "version": None})
    monkeypatch.setattr(sys, "argv", [worker.__file__])
    monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
    monkeypatch.delenv("CHEMREFINE_DESKTOP_PARENT", raising=False)
    runpy.run_path(worker.__file__, run_name="__main__")
    assert json.loads(capsys.readouterr().out)["result"]["frames"] == 21
    monkeypatch.setattr(
        worker,
        "threading",
        SimpleNamespace(Thread=lambda **kw: SimpleNamespace(start=lambda: None)),
    )
    monkeypatch.setenv("CHEMREFINE_DESKTOP_PARENT", "234")
    for path, expected in [(hf.__file__, "does not match"), ("missing", "incomplete")]:
        monkeypatch.setattr(sys, "argv", [worker.__file__, path])
        monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
        worker.main()
        assert expected in json.loads(capsys.readouterr().out)["error"]
    monkeypatch.setattr(sys, "stdin", io.StringIO("secret"))
    worker.main()
    assert "secret" not in json.loads(capsys.readouterr().out)["error"]

    def fail(*args):
        raise ArithmeticError("private")

    monkeypatch.setattr(sys, "argv", [worker.__file__])
    monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
    monkeypatch.setattr(worker, "calculate", fail)
    worker.main()
    assert "convergence" in json.loads(capsys.readouterr().out)["error"]
    events: list[float] = []
    pids = iter((1, 2))
    monkeypatch.setattr(
        worker, "os", SimpleNamespace(getppid=lambda: next(pids), _exit=events.append)
    )
    monkeypatch.setattr(worker, "time", SimpleNamespace(sleep=events.append))
    worker._watch(1)
    assert events == [0.5, 1]
