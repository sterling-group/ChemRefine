"""Opt-in local frontier calculations, with no real engine or external service in tests."""

from __future__ import annotations

import hashlib
import io
import json
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from chemrefine.engines import _provision
from chemrefine.engines.pyscf import orbital
from chemrefine.errors import ConfigError
from chemrefine.gui import orbital_run, reference
from chemrefine.gui.app import create_app
from chemrefine.gui.orbital_data import Frontier, analyse
from chemrefine.gui.sketch import Graph
from chemrefine.gui.visual_fields import FieldFile, field_data
from chemrefine.quantities import HARTREE_TO_EV

_SITE = "http://127.0.0.1:42591"
_HEADERS = {"Origin": _SITE, "X-ChemRefine-Token": "session"}
_H2 = {
    "symbols": ["H", "H"],
    "positions": [[0, 0, 0], [0.74, 0, 0]],
    "charge": 0,
    "multiplicity": 1,
    "method": "HF",
    "basis": "STO-3G",
}
_REVIEW = "/api/orbital-run/review"
_RUN = "/api/orbital-run/run"
_REFERENCE = "/api/reference"


def _client(desktop=True):
    return create_app(token="session", desktop=desktop).test_client()


def _post(browser, path, body, status=200):
    response = browser.post(path, json=body, base_url=_SITE, headers=_HEADERS)
    assert response.status_code == status, response.text[:250]
    assert response.cache_control.no_store and "PRIVATE" not in response.text
    return response.get_json()


@pytest.fixture
def browser(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CHEMREFINE_HOME", str(tmp_path))
    monkeypatch.setattr(orbital_run.runtime, "require_execution", lambda: None)
    monkeypatch.setattr(orbital, "launcher", lambda: "/local/worker/python")
    return _client()


@pytest.mark.parametrize("path", [_REVIEW, _RUN, _REFERENCE])
def test_local_desktop_authorization(browser, path):
    _post(_client(False), path, {}, 400)
    for expected, kw in (
        (401, {"headers": {}}),
        (400, {"headers": {**_HEADERS, "Origin": "https://example.org"}}),
        (400, {"base_url": "http://localhost:42591"}),
        (400, {"environ_overrides": {"REMOTE_ADDR": "192.0.2.1"}}),
        (400, {"content_type": "text/plain"}),
        (400, {"query_string": {"x": "a"}}),
        (400, {"data": b" " * 16385}),
    ):
        params = {
            "base_url": _SITE,
            "headers": _HEADERS,
            "data": b"{}",
            "content_type": "application/json",
        }
        res = browser.post(path, **{**params, **kw})
        assert res.status_code == expected


@pytest.mark.parametrize(
    "patch",
    [
        {"engine": "PRIVATE"},
        {"file": "PRIVATE"},
        {"positions": [[0, 0, 0]]},
        {"positions": [[0, 0, 0], [0.12, 0, 0]]},
        {"positions": [[0, 0, 0], [0, 0, 12.1]]},
        {"symbols": ["H", "Fe"]},
        {"symbols": ["H", "PRIVATE"]},
        {"method": "B3LYP"},
        {"basis": "PRIVATE"},
        {"multiplicity": 2},
        {"charge": 2},
        {"charge": True},
        {"symbols": ["H"] * 25},
        {"symbols": ["Ar"] * 7, "positions": [[i, 0, 0] for i in range(7)]},
        {"positions": [[1, 2, 3], [float("inf"), 0, 0]]},
    ],
)
def test_geometry_and_resource_limits_precede_engine(browser, monkeypatch, patch):
    monkeypatch.setattr(orbital, "launcher", lambda: pytest.fail("Unexpected engine call"))
    _post(browser, _REVIEW, {**_H2, **patch}, 400)


def test_one_time_confirmation_and_private_worker(browser, monkeypatch):
    runs = []

    def run(command, **kw):
        body = json.loads(kw["input"])
        runs.append(body)
        assert command == ["/local/worker/python", "-I", "-B", orbital.__file__]
        assert body["spec"] == _H2 and body["ev"] == HARTREE_TO_EV
        assert kw["cwd"] == kw["env"]["HOME"] == kw["env"]["TMPDIR"]
        assert kw["env"]["OMP_NUM_THREADS"] == "2" and kw["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert "PRIVATE" not in kw["env"] and kw["timeout"] == 90
        assert Path(kw["cwd"]).is_dir() and kw["stderr"] == subprocess.DEVNULL
        return SimpleNamespace(returncode=0, stdout=b'{"engine_version":"test","table":"levels"}')

    monkeypatch.setenv("PRIVATE", "private")
    monkeypatch.setattr(orbital_run.subprocess, "run", run)
    now = 1000
    monkeypatch.setattr(orbital_run, "time", SimpleNamespace(monotonic=lambda: now))
    token = _post(browser, _REVIEW, _H2)["approval"]
    launch = {**_H2, "confirm": True, "approval": token}
    assert [entry["version"] for entry in runs] == [None]
    for patch in (
        {"approval": "bad"},
        {"confirm": 1},
        {"confirm": False},
        {"basis": "def2-SVP"},
        {"positions": [[0, 0, 0], [1, 0, 0]]},
    ):
        _post(browser, _RUN, {**launch, **patch}, 400)
    _post(_client(), _RUN, launch, 400)
    now += 300
    _post(browser, _RUN, launch, 400)
    launch["approval"] = _post(browser, _REVIEW, _H2)["approval"]
    _post(browser, _RUN, launch)
    _post(browser, _RUN, launch, 400)
    assert [entry["version"] for entry in runs] == [None, None, "test"]


def test_single_worker_and_missing_engine(browser, monkeypatch):
    with orbital_run.WORKER_LOCK:
        _post(browser, _REVIEW, _H2, 400)
    monkeypatch.setattr(orbital, "__file__", None)
    _post(browser, _REVIEW, _H2, 400)
    monkeypatch.setattr(orbital_run, "ENGINES", {})
    _post(browser, _REVIEW, _H2, 400)


@pytest.mark.parametrize(
    "problem",
    [
        OSError("PRIVATE"),
        subprocess.TimeoutExpired(["PRIVATE"], 90),
        SimpleNamespace(returncode=1, stdout=b"PRIVATE"),
        SimpleNamespace(returncode=0, stdout=b'{"error":"SCF failed"}'),
        SimpleNamespace(returncode=0, stdout=b"PRIVATE"),
    ],
)
def test_worker_refusals_are_private_and_release_the_lock(browser, monkeypatch, problem):
    def fail(*args, **kwargs):
        if isinstance(problem, Exception):
            raise problem
        return problem

    monkeypatch.setattr(orbital_run.subprocess, "run", fail)
    _post(browser, _REVIEW, _H2, 400)
    assert not orbital_run.WORKER_LOCK.locked()


def test_backend_discovery_without_install(monkeypatch):
    asked: list = []
    monkeypatch.setattr(_provision, "require_backend", asked.append)
    monkeypatch.setattr(_provision, "resolve_launcher", lambda req: req.extra)
    assert orbital.launcher() == "pyscf"
    assert len(asked) == 1 and asked[0].extra == "pyscf"

    def unavailable(req):
        raise ConfigError("Unavailable")

    monkeypatch.setattr(_provision, "require_backend", unavailable)
    with pytest.raises(ConfigError, match="Unavailable"):
        orbital.launcher()


@pytest.fixture
def engine(tmp_path, monkeypatch):
    """Synthetic numerical engine with a recognizable coefficient on each column."""
    monkeypatch.chdir(tmp_path)
    mol = SimpleNamespace(natm=2, nelectron=2, charge=0, spin=0, nelec=(1, 1), nao_nr=lambda: 3)
    state = SimpleNamespace(
        mol=mol,
        converged=True,
        kernel=lambda: -1.0,
        mo_energy=np.array([-0.75, 0.5, 0.25]),
        mo_occ=np.array([2, 0, 0]),
        mo_coeff=np.eye(3),
        calls=[],
        columns=[],
        field=np.zeros(1),
    )

    def driver(name):
        def build(molecule):
            assert molecule is mol
            state.calls.append(name)
            return state

        return build

    def molecule(**kwargs):
        assert kwargs["unit"] == "Angstrom" and kwargs["max_memory"] == 1024
        assert kwargs["atom"] == [("H", [0, 0, 0]), ("H", [0.74, 0, 0])]
        mol.charge = kwargs["charge"]
        mol.spin = kwargs["spin"]
        return mol

    def grid(molecule, filename, col, **kwargs):
        assert kwargs == {"nx": 80, "ny": 80, "nz": 80, "resolution": None, "margin": 4}
        state.columns.append(col.tolist())
        Path(filename).write_text("label\ntimestamp\nfield data\n")
        return state.field

    backend = SimpleNamespace(
        __version__="test",
        lib=SimpleNamespace(num_threads=state.calls.append),
        gto=SimpleNamespace(M=molecule),
        scf=SimpleNamespace(RHF=driver("RHF"), UHF=driver("UHF")),
    )
    monkeypatch.setitem(sys.modules, "pyscf", backend)
    dft = SimpleNamespace(RKS=driver("RKS"), UKS=driver("UKS"))
    monkeypatch.setitem(sys.modules, "pyscf.dft", dft)
    monkeypatch.setitem(sys.modules, "pyscf.tools.cubegen", SimpleNamespace(orbital=grid))
    return state


@pytest.mark.parametrize("method", ["HF", "PBE"])
@pytest.mark.parametrize("mult", [1, 2])
def test_channels_and_matching_signed_fields(engine, method, mult):
    spec = {**_H2, "method": method, "multiplicity": mult, "charge": mult - 1}
    if mult == 2:
        engine.mol.nelec = (1, 0)
        engine.mol.nelectron = 1
        engine.mo_occ = [[1, 0, 0], [0, 0, 0]]
        engine.mo_energy = [engine.mo_energy, engine.mo_energy + 0.02]
        engine.mo_coeff = [engine.mo_coeff, -engine.mo_coeff]
    review = orbital.calculate(spec, None, HARTREE_TO_EV)
    assert engine.calls == [2] and "table" not in review and review["ao_count"] == 3
    result = orbital.calculate(spec, review["engine_version"], HARTREE_TO_EV)
    expected = ("R" if mult == 1 else "U") + ("HF" if method == "HF" else "KS")
    assert engine.calls == [2, 2, expected]
    if method == "PBE":
        assert engine.xc == "PBE"
    assert engine.conv_tol == 1e-9 and engine.max_cycle == 64 and engine.chkfile is None
    assert engine.columns == [[1, 0, 0], [0, 0, 1]]
    parsed = analyse(Frontier(text=result["table"]))["channels"]
    assert len(parsed) == mult
    if mult == 2:
        assert parsed[1]["spin"] == "beta" and parsed[1]["gap_ev"] is None
    (ch,) = result["channels"]
    assert ch["spin"] == parsed[0]["spin"] and ch["homo"] == 0 and ch["lumo"] == 2
    assert ch["gap_ev"] == pytest.approx(HARTREE_TO_EV)
    assert "LUMO MO 2" in ch["cubes"]["lumo"] and "timestamp" not in ch["cubes"]["homo"]


@pytest.mark.parametrize(
    ("attr", "value", "reason"),
    [
        ("converged", False, "converge"),
        ("mo_occ", [1, 1, 0], "integer"),
        ("mo_occ", [2] * 3, "spin"),
        ("mo_energy", [0.6, 0.5, 0.25], "empty level"),
        ("field", np.array([np.nan]), "amplitudes"),
        ("nao_nr", lambda: 241, "240"),
        ("nao_nr", lambda: 1, "larger basis"),
    ],
)
def test_unphysical_or_oversized_solution_refused(engine, attr, value, reason):
    setattr(engine.mol if attr == "nao_nr" else engine, attr, value)
    with pytest.raises(orbital.Refusal, match=reason):
        orbital.calculate(_H2, "test", HARTREE_TO_EV)


def test_cli_version_check(engine, monkeypatch, capsys):
    for version in (None, "changed"):
        payload = {"spec": _H2, "ev": HARTREE_TO_EV, "version": version}
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
        runpy.run_path(orbital.__file__, run_name="__main__")
        response = json.loads(capsys.readouterr().out)
        if version is None:
            assert response["engine_version"] == "test"
        else:
            assert "changed" in response["error"]
    assert engine.calls == [2, 2]


def test_nicotinamide_reference_is_complete_and_offline(browser, monkeypatch):
    monkeypatch.setattr(orbital_run, "run_worker", lambda *args: pytest.fail("unexpected worker"))
    info = _post(browser, _REFERENCE, {})
    graph = Graph.model_validate_json(json.dumps(info["graph"]))
    result = info["result"]
    assert len(graph.symbols) == result["atoms"] == 15 and graph.symbols.count("H") == 6
    assert (result["method"], result["basis"], result["engine_version"]) == (
        "PBE",
        "def2-SVP",
        "2.15.1",
    )
    assert result["converged"] and result["energy_hartree"] == pytest.approx(-416.1941446422633)
    assert result["electrons"] == 64 and result["ao_count"] == 156
    (channel,) = result["channels"]
    assert "cubes" not in channel
    spec = {"text": result["table"], "provenance": result["provenance"]}
    api = "/api/frontier/analyze"
    proved = _post(browser, api, spec)["result"]
    assert proved["calculation"]["positions_angstrom"] == info["graph"]["positions"]
    assert proved["calculation"]["example"] and not proved["warnings"]
    _post(_client(), api, spec, 400)
    _post(browser, api, {**spec, "text": result["table"] + "\n"}, 400)
    _post(browser, api, {**spec, "provenance": spec["provenance"] + " "}, 400)
    (diagram,) = analyse(Frontier(text=result["table"]))["channels"]
    assert diagram["gap_ev"] == pytest.approx(3.32202984812079)
    assert diagram["homo"]["index"] == channel["homo"] == 31
    assert diagram["lumo"]["index"] == channel["lumo"] == 32
    hashes = set()
    for role in ("homo", "lumo"):
        cube = _post(browser, _REFERENCE, {"role": role})["cube"]
        ch = field_data(FieldFile(cube=cube, kind=role))
        assert ch["shape"] == [80] * 3 and ch["minimum"] < 0 < ch["maximum"]
        assert ch["digest"] == hashlib.sha256(cube.encode()).hexdigest()
        hashes.add(ch["digest"])
        assert [a[0] for a in ch["atoms"]] == graph.symbols
        np.testing.assert_allclose([a[1:] for a in ch["atoms"]], graph.positions, atol=1e-6)
    assert len(hashes) == 2
    _post(browser, _REFERENCE, {"role": "PRIVATE"}, 400)
    monkeypatch.setattr(reference, "_SAMPLE", Path("missing"))
    _post(browser, _REFERENCE, {}, 400)


def test_open_shell_pair_uses_per_spin_coefficients_and_consistent_tie_break(engine):
    # Two occupied degenerate alpha levels and one occupied beta level.
    engine.mol.nelec = (2, 1)
    engine.mol.nelectron = 3
    engine.mo_occ = [[1, 1, 0], [1, 0, 0]]
    engine.mo_energy = [[-0.6, -0.6, 0.5], [-0.2, 0.1, 0.4]]
    engine.mo_coeff = [np.eye(3), -np.eye(3)]
    spec = {**_H2, "charge": -1, "multiplicity": 2}
    result = orbital.calculate(spec, "test", HARTREE_TO_EV)
    parsed = analyse(Frontier(text=result["table"]))["channels"]
    assert [c["spin"] for c in result["channels"]] == ["alpha", "beta"]
    for actual, read in zip(result["channels"], parsed, strict=True):
        assert actual["spin"] == read["spin"]
        assert actual["gap_ev"] == pytest.approx(read["gap_ev"])
        for role in ("homo", "lumo"):
            assert actual[role] == read[role]["index"]
    assert engine.columns == [[0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0]]
