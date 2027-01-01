"""Reviewed torsion refinement with real input geometry and synthetic SCF energies."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from chemrefine.engines.pyscf import orbital
from chemrefine.gui import orbital_run, scan_quantum
from chemrefine.gui.app import create_app
from chemrefine.quantities import HARTREE_TO_EV, HARTREE_TO_KCALMOL

_SITE = "http://127.0.0.1:42154"
_HEADERS = {"Origin": _SITE, "X-ChemRefine-Token": "desktop"}
_REVIEW = "/api/scan-quantum/review"
_RUN = "/api/scan-quantum/run"
_ENERGIES = [-154.99, -154.998, -154.992, -155, -154.992, -154.998]


def _client(desktop=True):
    return create_app(token="desktop", desktop=desktop).test_client()


def _post(browser, endpoint, payload, status=200, **kwargs):
    opts = {"base_url": _SITE, "headers": _HEADERS, "json": payload}
    res = browser.post(endpoint, **{**opts, **kwargs})
    assert res.status_code == status, res.text[:195]
    assert "PRIVATE" not in res.text and res.cache_control.no_store
    return res.get_json()


@pytest.fixture
def browser(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CHEMREFINE_HOME", str(tmp_path))
    monkeypatch.setattr(orbital_run.runtime, "require_execution", lambda: None)
    monkeypatch.setattr(orbital, "launcher", lambda: "/fake/python")
    monkeypatch.setattr(orbital_run.subprocess, "run", lambda *a, **k: pytest.fail("real worker"))
    return _client()


def _body(browser, smiles="CCCC", step=60):
    graph = _post(browser, "/api/sketch/import", {"text": smiles, "format": "smiles"})["graph"]
    scan = _post(
        browser,
        "/api/torsion/scan",
        {
            "graph": graph,
            "atoms": [0, 1, 2, 3],
            "mode": "rigid",
            "step": step,
        },
    )
    return {"graph": graph, "scan": scan, "method": "HF", "basis": "STO-3G", "multiplicity": 1}


@pytest.fixture
def stub(monkeypatch):
    state = SimpleNamespace(calls=[], reply={"energy_hartree": _ENERGIES, "converged": True})

    def simulate(command, **kw):
        assert command == ["/fake/python", "-I", "-B", orbital.__file__]
        assert kw["env"]["OMP_NUM_THREADS"] == "2" and kw["timeout"] == 90
        assert kw["env"]["CUDA_VISIBLE_DEVICES"] == ""
        payload = json.loads(kw["input"])
        state.calls.append(payload)
        spec = payload["spec"]
        data = (
            {
                "engine": "Test",
                "engine_version": "1.0",
                "method": spec["method"],
                "basis": spec["basis"],
                "charge": spec["charge"],
                "multiplicity": spec["multiplicity"],
                "frames": len(spec["frames"]),
            }
            if payload["version"] is None
            else state.reply
        )
        return SimpleNamespace(returncode=0, stdout=json.dumps(data).encode())

    monkeypatch.setattr(orbital_run.subprocess, "run", simulate)
    return state


@pytest.mark.parametrize("endpoint", [_REVIEW, _RUN])
def test_desktop_gate(browser, endpoint):
    _post(_client(False), endpoint, {}, 400)
    for expected, opts in [
        (401, {"headers": {}}),
        (400, {"base_url": "http://localhost:42154"}),
        (400, {"headers": {**_HEADERS, "Origin": "https://example.org"}}),
        (400, {"environ_overrides": {"REMOTE_ADDR": "192.0.2.1"}}),
        (400, {"content_type": "text/plain"}),
        (400, {"query_string": {"url": "PRIVATE"}}),
        (400, {"json": {"extra": "x" * (256 * 1024)}}),
    ]:
        _post(browser, endpoint, {}, expected, **opts)


def test_require_authentic_coarse_scan_before_review(browser):
    body = _body(browser)
    _post(browser, _REVIEW, {**body, "backend": "PRIVATE"}, 400)
    _post(browser, _REVIEW, {**body, "multiplicity": 2}, 400)
    _post(browser, _REVIEW, _body(browser, step=15), 400)
    _post(browser, _REVIEW, _body(browser, smiles="CCCCCC"), 400)
    _post(_client(), _REVIEW, body, 400)
    for target in ("graph", "scan"):
        changed = copy.deepcopy(body)
        geometry = changed["graph"] if target == "graph" else changed["scan"]["points"][0]
        geometry["positions"][0][0] += 0.001
        _post(browser, _REVIEW, changed, 400)
    with orbital_run.WORKER_LOCK:
        _post(browser, _REVIEW, body, 400)


def test_review_binds_graph_frames_and_electronic_settings(browser, stub, monkeypatch, tmp_path):
    body = _body(browser)
    now = 1000.0
    monkeypatch.setattr(scan_quantum, "time", SimpleNamespace(monotonic=lambda: now))
    _post(browser, _RUN, body, 400)
    old = _post(browser, _REVIEW, body)["approval"]
    launch = {**body, "confirm": True, "approval": old}
    now += 300
    _post(browser, _RUN, launch, 400)
    launch["approval"] = _post(browser, _REVIEW, body)["approval"]
    for patch in (
        {"confirm": 1},
        {"approval": old},
        {"method": "PBE"},
        {"basis": "def2-SVP"},
        {"multiplicity": 3},
        _body(browser, step=30),
    ):
        _post(browser, _RUN, {**launch, **patch}, 400)
    assert [r["version"] for r in stub.calls] == [None, None]
    result = _post(browser, _RUN, launch)
    _post(browser, _RUN, launch, 400)
    assert stub.calls[-1]["version"] == "1.0" and len(stub.calls) == 3
    spec = stub.calls[-1]["spec"]
    assert spec == stub.calls[1]["spec"] and spec["symbols"] == body["graph"]["symbols"]
    assert spec["frames"] == [p["positions"] for p in body["scan"]["points"]]
    assert result["mode"] == "quantum" and result["method"] == "HF / STO-3G"
    assert result["quantum"]["energy_hartree"] == _ENERGIES
    assert result["quantum"]["source_mode"] == "rigid"
    assert "approval" not in result["quantum"]
    for original, p, energy in zip(
        body["scan"]["points"], result["points"], _ENERGIES, strict=True
    ):
        assert p["positions"] == original["positions"] and p["actual"] == original["actual"]
        assert p["energy"] == pytest.approx(energy * HARTREE_TO_KCALMOL)
        assert p["relative"] == pytest.approx((energy - min(_ENERGIES)) * HARTREE_TO_KCALMOL)
    _post(browser, _REVIEW, {**body, "scan": result}, 400)
    out = {"graph": body["graph"], "scan": result, "confirm": True, "folder": str(tmp_path)}
    reply = _post(browser, "/api/torsion/export", out)
    assert (Path(reply["path"]) / "torsion.csv").is_file()
    result["quantum"]["energy_hartree"][0] += 0.01
    _post(browser, "/api/torsion/export", out, 400)


@pytest.mark.parametrize(
    "patch",
    [
        {"converged": False},
        {"converged": 1},
        {"energy_hartree": [1.0]},
        {"energy_hartree": [float("nan")] * 6},
        {"error": "SCF failed"},
    ],
)
def test_failure_consumes_approval_and_no_partial_curve(browser, stub, patch):
    body = _body(browser)
    stub.reply.update(patch)
    launch = {**body, "confirm": True, "approval": _post(browser, _REVIEW, body)["approval"]}
    response = _post(browser, _RUN, launch, 400)
    assert "points" not in response and not orbital_run.WORKER_LOCK.locked()
    _post(browser, _RUN, launch, 400)
    assert len(stub.calls) == 2


def test_worker_review_then_independent_energies_without_grids(monkeypatch):
    frames = [[[0, 0, 0], [0, 0, 0.74 + i / 100]] for i in range(6)]
    spec = {
        "symbols": ["H", "H"],
        "frames": frames,
        "charge": 0,
        "multiplicity": 1,
        "method": "HF",
        "basis": "STO-3G",
    }
    seen = []
    mol = SimpleNamespace(natm=2, nelectron=2, charge=0, spin=0, nelec=(1, 1), nao_nr=lambda: 2)

    def molecule(**kw):
        seen.append([coords for _, coords in kw["atom"]])
        return mol

    energies = iter([*_ENERGIES, 0.0, float("nan")])
    backend = SimpleNamespace(
        __version__="test",
        lib=SimpleNamespace(num_threads=lambda n: None),
        gto=SimpleNamespace(M=molecule),
        scf=SimpleNamespace(
            RHF=lambda m: SimpleNamespace(converged=True, kernel=lambda: next(energies))
        ),
    )
    monkeypatch.setitem(sys.modules, "pyscf", backend)
    review = orbital.calculate(spec, None, HARTREE_TO_EV)
    assert review["frames"] == 6 and "grid" not in review and seen == frames[:1]
    actual = orbital.calculate(spec, review["engine_version"], HARTREE_TO_EV)
    assert actual == {"converged": True, "energy_hartree": _ENERGIES} and seen[1:] == frames
    with pytest.raises(orbital.Refusal, match="Geometry 2 of 6"):
        orbital.calculate(spec, "test", HARTREE_TO_EV)
    with pytest.raises(orbital.Refusal, match="12"):
        orbital.calculate({**spec, "frames": frames * 3}, None, HARTREE_TO_EV)
    mol.nao_nr = lambda: 121
    with pytest.raises(orbital.Refusal, match="120"):
        orbital.calculate(spec, None, HARTREE_TO_EV)
