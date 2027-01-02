"""Exact double-well dynamics, geometry mapping and one-use desktop reviews."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import pytest

from chemrefine.engines.pyscf import mechanism as solver
from chemrefine.errors import ConfigError
from chemrefine.gui import STATIC_DIR, electronic_jobs, mechanism
from chemrefine.gui.app import create_app
from chemrefine.quantities import BOHR_TO_ANGSTROM, HARTREE_TO_KJMOL

_SITE = "http://127.0.0.1:41387"
_HEADERS = {"X-ChemRefine-Token": "desktop", "Origin": _SITE}
_A = "4\nAmmonia\nN 0 0 0.38\nH 0.94 0 0\nH -0.47 0.814064 0\nH -0.47 -0.814064 0"
_B = _A.replace("0.38", "-0.38")
_PLAN = {"reactant": _A, "product": _B, "charge": 0, "multiplicity": 1}


def _post(client, action, body, status=200, headers=None):
    result = client.post(
        "/api/mechanism/" + action,
        json=body,
        base_url=_SITE,
        headers=_HEADERS if headers is None else headers,
    )
    assert result.status_code == status, result.text[:180]
    assert result.cache_control.no_store and "PRIVATE" not in result.text
    return result.get_json()


@pytest.fixture
def client():
    app = create_app(token="desktop", desktop=True)
    return app.test_client()


class Well(solver._Surface):
    """Symmetric quartic along the inversion coordinate and harmonic orthogonal space."""

    def __init__(self, spec):
        super().__init__(None, spec, lambda event: None)
        self.mass = np.ones_like(self.mass)
        self.center = np.asarray(spec["seed"])
        self.length = float(np.linalg.norm(self.center - spec["start"]))
        self.axis = (self.center - spec["start"]) / self.length

    def point(self, x, mult=None):
        delta = x - self.center
        q = np.sum(delta * self.axis)
        perpendicular = delta - self.axis * q
        energy = (q * q - self.length**2) ** 2 + 0.5 * np.sum(perpendicular**2)
        gradient = 4 * q * (q * q - self.length**2) * self.axis + perpendicular
        return float(energy + (q if mult == 3 else 0)), gradient, 2 if mult == 3 else 0


def _surface(**kwargs):
    spec, _ = mechanism._prepare(mechanism._Plan.model_validate({**_PLAN, **kwargs}))
    return Well(spec)


@pytest.mark.parametrize("mode", ["neb", "string", "saddle"])
def test_symmetric_surface_has_a_single_saddle_and_both_branches(mode):
    well = _surface(mode=mode, other=3)
    evidence = well.solve()
    assert evidence["validated"] and not evidence["checks"]
    assert evidence["frequency"][0] == pytest.approx(
        -2 * well.length * solver._WAVENUMBER, rel=1e-4
    )
    assert all(v > 10 for v in evidence["frequency"][1:])
    assert len(evidence["rows"]) > 8 and evidence["peak"] > 0
    assert evidence["spin"][0]["gap"] < 0 < evidence["spin"][-1]["gap"]
    score = mechanism._profile(evidence, well.spec)
    assert score["barrier"] == pytest.approx(well.length**4 * HARTREE_TO_KJMOL, rel=1e-5)
    assert abs(score["reaction"]) < 1e-7
    assert solver._BOHR == BOHR_TO_ANGSTROM


def test_bad_saddle_and_irc_do_not_create_diagrams(monkeypatch):
    well = _surface()
    monkeypatch.setattr(well, "irc", lambda x, m: [x, np.asarray(well.spec["start"])])
    data = well.solve()
    assert not data["validated"] and "mismatch" in data["checks"][0]
    assert "barrier" not in mechanism._profile(data, well.spec)
    monkeypatch.setattr(well, "saddle", lambda guess: (guess, np.array([-500, -38, 24]), guess))
    data = well.solve()
    assert not data["validated"] and len(data["rows"]) == 1
    assert "imaginary" in data["checks"][0]


def test_evidence_is_rechecked_before_plot():
    well = _surface()
    data = well.solve()
    for field, value in [("s2", 0.5), ("energy", 1), ("fmax", 1), ("frequency", [-200, 120])]:
        modified = copy.deepcopy(data)
        modified["rows"][0][field] = value
        with pytest.raises(ConfigError, match="consistency"):
            mechanism._profile(modified, well.spec)
    data["spin"] = [
        {"gap": g, "clean": ok, "frame": i}
        for i, (g, ok) in enumerate([(-1, True), (1, True), (-1, False)])
    ]
    assert mechanism._profile(data, well.spec)["crossings"] == [[0, 1]]


def test_intermediate_must_be_distinct_and_have_real_modes():
    well = _surface(mode="minimum")
    current = well.solve()
    assert not current["validated"] and not current["distinct"]
    assert "unstable" in current["checks"][0]
    well.spec["seed"] = well.spec["start"]
    result = well.solve()
    assert not result["distinct"] and "endpoint" in result["checks"][0]


def test_map_protects_row_identity_and_distinguishes_mirrored_endpoints(client):
    data = _post(client, "map", _PLAN)
    assert data["mapping"] == [1, 2, 3, 4] and not data["issue"] and data["ambiguous"]
    assert not data["changes"] and len(data["images"]) == 5
    assert "energy" not in data
    mirrored = np.asarray(data["spec"]["end"])
    assert solver._rmsd(mirrored, np.asarray(data["spec"]["start"])) > 0.2
    b = _B.splitlines()
    b[2], b[3] = b[3], b[2]
    reordered = _post(client, "map", {**_PLAN, "product": "\n".join(b)})
    assert reordered["mapping"][0] == 2
    repeated = _post(client, "map", {**_PLAN, "product": _A})
    assert repeated["issue"]
    _post(client, "review", repeated["plan"], 400)


def test_reaction_contact_hypotheses_and_state_checks(client):
    plan = {
        "reactant": "3\nH3\nH -0.74 0 0\nH 0 0 0\nH 1.70 0 0",
        "product": "3\nH3\nH -1.70 0 0\nH 0 0 0\nH 0.74 0 0",
        "multiplicity": 2,
        "charge": 0,
        "mapping": [1, 2, 3],
    }
    data = _post(client, "map", plan)
    assert len(data["proposals"]) == 2
    assert [p["gained"] for p in data["changes"]] == [False, True]
    assert data["proposals"][0]["positions"] != data["proposals"][1]["positions"]


@pytest.mark.parametrize(
    "alter",
    [
        {"product": _A.replace("N ", "C ")},
        {"product": "PRIVATE"},
        {"reactant": _A + "\n" + _B},
        {"reactant": _A.replace("Ammonia", "units=Bohr")},
        {"product": _B.replace("Ammonia", "charge=2")},
        {"product": _B.replace("-0.38", "nan")},
        {"mapping": [2, 1, 3, 4]},
        {"mapping": [1, 1, 3, 4]},
        {"mapping": [1, 2, 3]},
        {"multiplicity": 2},
        {"other": 1},
        {"other": 2},
        {"waypoint": _B.replace("N ", "C ")},
        {"mode": "minimum", "other": 3},
        {"images": 23},
        {"method": "PRIVATE"},
        {"engine": "PRIVATE"},
    ],
)
def test_refuse_invalid_inputs_before_worker(client, alter):
    _post(client, "map", {**_PLAN, **alter}, 400)


def test_authentication_and_binding(client, monkeypatch, tmp_path):
    _post(client, "map", _PLAN, 401, headers={})
    _post(client, "map", _PLAN, 400, headers={**_HEADERS, "Origin": "https://example.org"})
    _post(client, "review", _PLAN, 400)
    plan = _post(client, "map", _PLAN)["plan"]
    calls = []
    monkeypatch.setattr(solver, "launcher", lambda: "/trusted/python")
    monkeypatch.setattr(mechanism.runtime, "require_execution", lambda: None)

    def run(command, raw, version, activity):
        assert command == ("/trusted/python", "-I", "-B", solver.__file__)
        calls.append(version)
        return (
            {"engine_version": "test"}
            if version is None
            else {**Well(json.loads(raw)).solve(), "engine_version": "test"}
        )

    monkeypatch.setattr(electronic_jobs, "_worker", run)
    ticket = _post(client, "review", plan)
    assert calls == [None]
    launch = {"plan": plan, "confirm": True, "approval": ticket["approval"]}
    _post(client, "start", {**launch, "confirm": 1}, 400)
    _post(client, "start", {**launch, "plan": {**plan, "mode": "string"}}, 400)
    _post(client, "start", {**launch, "plan": {**plan, "mapping": [1, 3, 2, 4]}}, 400)
    job = _post(client, "start", launch)
    assert _post(client, "start", launch)["id"] == job["id"]
    key = {"id": job["id"]}
    for _ in range(200):
        if _post(client, "status", key)["phase"] != "running":
            break
        time.sleep(0.005)
    result = _post(client, "result", key)
    assert result["digest"] == ticket["digest"] and "approval" not in json.dumps(result)
    assert result["data"]["validated"] and result["comparisons"][0]["ts_rmsd"] < 1e-10
    from pathlib import Path

    from PIL import Image

    export = {**key, "folder": str(tmp_path), "digest": result["digest"], "confirm": True}
    _post(client, "animation", {**export, "confirm": 1}, 400)
    _post(client, "animation", {**export, "digest": "0" * 64}, 400)
    out = Path(_post(client, "animation", export)["path"])
    meta = json.loads((out / "trajectory.json").read_text())
    assert result["data"]["peak"] in meta["frames"]
    assert meta["energies_kj_mol"] == result["relative"]
    assert (out / "trajectory.xyz").read_text().count("energy_hartree=") == len(result["relative"])
    with Image.open(out / "trajectory.gif") as gif:
        assert gif.n_frames == len(meta["frames"]) and gif.size == (1152, 648)

    assert _post(client, "cancel", key)["phase"] == "complete"
    assert _post(client, "recent", {})["jobs"][0]["id"] == job["id"]
    assert calls == [None, "test"]


def test_worker_review_never_evaluates_scf_and_refuses_version_change(monkeypatch):
    backend = SimpleNamespace(
        __version__="local",
        lib=SimpleNamespace(num_threads=lambda n: None),
        gto=SimpleNamespace(
            charge=lambda s: 1, M=lambda **kw: SimpleNamespace(nao_nr=lambda: 8, nelec=(5, 5))
        ),
    )
    monkeypatch.setattr(solver.importlib, "import_module", lambda name: backend)
    spec = _surface(other=3).spec
    info = solver.calculate(spec, None, lambda event: pytest.fail("Unexpected solve"))
    assert info["engine_version"] == "local" and info["ao"] == 8
    with pytest.raises(solver.Refusal, match="version"):
        solver.calculate(spec, "changed", print)
    bad_mf = SimpleNamespace(kernel=lambda: -2, converged=False)
    backend.scf = SimpleNamespace(RHF=lambda mol: bad_mf)
    with pytest.raises(solver.Refusal, match="did not converge"):
        solver.calculate(spec, "local", print)


@pytest.mark.skipif(not shutil.which("node"), reason="Node required for the classic script")
def test_desktop_preview_and_restore_never_preserve_launch_authority():
    code = (
        (STATIC_DIR / "mechanism.js").read_text()
        + """
    (async()=>{
      const app=mechanismStudio(),calls=[];
      app.$nextTick=()=>{};
      app.studioPost=async(route,plan)=>{
        calls.push(route);
        if(route==='mechanism/recent')return {jobs:[]};
        if(route==='mechanism/map')return {plan,images:[[],[],[]],mapping:[1,2,3,4]};
        if(route==='mechanism/review')return {approval:'PRIVATE'};
      };
      await app.mechanismOpen();
      await app.mechanismReview();
      const draft=app.mechanismDraft();
      app.mechanismRestore({...draft,review:{approval:'PRIVATE'}});
      console.log(JSON.stringify([draft,app.mech.review,app.mechanismRecords(),calls]));
    })();
    """
    )
    result = subprocess.run(["node", "-e", code], capture_output=True, check=True, text=True)
    draft, ticket, records, calls = json.loads(result.stdout)
    assert draft["order"] == "1 2 3 4" and ticket is None and not records
    assert calls == ["mechanism/recent", "mechanism/map", "mechanism/review"]
    assert "PRIVATE" not in result.stdout


def test_neutral_coordinate_assignment_and_candidate_collisions(client):
    _post(
        client,
        "map",
        {
            **_PLAN,
            "product": _B.replace("N 0 0 -0.38", "N 0 0 0.01").replace("0.94 0 0", "0.1 0 0"),
        },
        400,
    )
    _post(client, "map", {**_PLAN, "product": _B.replace("N ", "S ")}, 400)
    _post(client, "recent", {"id": "PRIVATE"}, 400)
    preview = _post(client, "map", {**_PLAN, "waypoint": _A})
    assert preview["spec"]["seed"] == preview["images"][2]
    a = np.array([[0.0, 0, 0], [0.7, 0, 0], [0, 4, 0]])
    b = a.copy()
    b[1, 0] = -2.1
    changes, seeds = mechanism._candidates(a, b, ("H", "H", "H"))
    assert len(changes) == 1 and not seeds
    b[1, 0] = 4.0
    a[2] = [2.5, 0, 0]
    b[2] = [2.5, 0, 0]
    changes, seeds = mechanism._candidates(a, b, ("H", "H", "H"))
    assert changes and not seeds


def test_overlapping_interpolated_images_block_review(client):
    start = "5\nR\nC -2 0 0\nC 2 0 0\nC 0 3 0\nH 0 0 0.7\nH 0 0 -0.7"
    end = start.replace("0 0 0.7", "0 0 -0.8").replace("0 0 -0.7", "0 0 0.8")
    preview = _post(
        client, "map", {**_PLAN, "reactant": start, "product": end, "mapping": [1, 2, 3, 4, 5]}
    )
    assert "overlap" in preview["issue"]
    _post(client, "review", preview["plan"], 400)


def test_engine_discovery_does_not_invent_a_worker(monkeypatch):
    from chemrefine.engines.pyscf import orbital

    monkeypatch.setattr(orbital, "launcher", lambda: "/registered/runtime")
    monkeypatch.setattr(mechanism.runtime, "require_execution", lambda: None)
    session = mechanism.Session()
    assert session.command() == ("/registered/runtime", "-I", "-B", solver.__file__)
    monkeypatch.setattr(solver, "__file__", None)
    with pytest.raises(ConfigError, match="Repair"):
        session.command()
    monkeypatch.setattr(mechanism, "ENGINES", {})
    with pytest.raises(ConfigError, match="One local"):
        session.command()


def test_comparisons_exclude_other_states_and_failed_jobs():
    well = _surface()
    values = well.solve()

    def result(key):
        return {**values, "validated": key != "uncertain", "engine_version": "model"}

    def source(key):
        return {"spec": {**well.spec, "multiplicity": 3 if key == "triplet" else 1}}

    session = SimpleNamespace(
        source_for=source,
        result=result,
        binding_for=lambda key: "digest",
        recent=lambda: [
            {"phase": "failed"},
            *({"id": k, "phase": "complete"} for k in ("uncertain", "triplet", "own")),
        ],
    )
    assert not mechanism._result(session, "uncertain")["comparisons"]
    assert [c["id"] for c in mechanism._result(session, "own")["comparisons"]] == ["own"]


def test_refinement_of_displaced_saddle_and_invalid_curvature(monkeypatch):
    surface = _surface()
    x = surface.center + 0.08 * surface.axis
    ts, freq, _ = surface.saddle(x)
    assert np.linalg.norm(ts - surface.center) < 1e-4 and freq[0] < 0
    monkeypatch.setattr(surface, "point", lambda y: (1.0, np.ones_like(y), 0.0))
    with pytest.raises(solver.Refusal, match="refinement did not converge"):
        surface.saddle(x)
    with pytest.raises(solver.Refusal, match="Minimum search"):
        surface.minimum(x)
    with pytest.raises(solver.Refusal, match="stalled"):
        surface.irc(x, surface.axis)
    with pytest.raises(solver.Refusal, match="did not converge"):
        surface.band(
            np.asarray(surface.spec["start"]), np.asarray(surface.spec["end"]), surface.center
        )
    monkeypatch.setattr(surface, "point", lambda y: (1.0, np.zeros_like(y), 0.0))
    with pytest.raises(solver.Refusal, match="No internal maximum"):
        surface.band(
            np.asarray(surface.spec["start"]), np.asarray(surface.spec["end"]), surface.center
        )
    with pytest.raises(solver.Refusal, match="coincide"):
        solver._unit(np.zeros(3))


def test_abort_if_minima_coalesce_or_change_too_much(monkeypatch):
    surface = _surface()
    monkeypatch.setattr(surface, "minimum", lambda x: surface.center)
    with pytest.raises(solver.Refusal, match="indistinguishable"):
        surface.solve()
    monkeypatch.setattr(surface, "minimum", lambda x: 2 * x)
    with pytest.raises(solver.Refusal, match="moved"):
        surface.solve()


def test_stalled_branch_or_suspicious_spin_withholds_profiles(monkeypatch):
    surface = _surface()

    def stalled(ts, mode):
        raise solver.Refusal("IRC stalled")

    monkeypatch.setattr(surface, "irc", stalled)
    assert surface.solve()["checks"] == ["IRC stalled"]
    surface = _surface()
    monkeypatch.setattr(surface, "irc", lambda ts, mode: [ts, ts.copy()])
    original = surface.point

    def contaminated(x, mult=None):
        e, g, _ = original(x, mult)
        return e, g, 0.5

    monkeypatch.setattr(surface, "point", contaminated)
    data = surface.solve()
    checks = " ".join(data["checks"])
    assert "unstable" in checks and "contamination" in checks and "above" in checks
    surface.spec["mode"] = "minimum"
    assert "contamination" in " ".join(surface.solve()["checks"])


def test_cpu_point_conversion_caching_and_limits(monkeypatch):
    spec = _surface().spec
    pos = np.asarray(spec["start"])
    mol = SimpleNamespace(nao_nr=lambda: 8, nelec=(5, 5))
    mf = SimpleNamespace(
        converged=True,
        kernel=lambda: -2.0,
        spin_square=lambda: (0.0, 1),
        nuc_grad_method=lambda: SimpleNamespace(
            kernel=lambda: np.ones_like(pos) * BOHR_TO_ANGSTROM
        ),
    )
    engine = SimpleNamespace(
        scf=SimpleNamespace(RHF=lambda mol: mf, UHF=lambda mol: mf),
        gto=SimpleNamespace(charge=lambda s: 1, M=lambda **kwargs: mol),
    )
    messages: list[solver.Row] = []
    surface = solver._Surface(engine, spec, messages.append)
    point = surface.point(pos)
    assert point[0] == -2.0 and np.allclose(point[1], 1.0)
    surface.point(pos)
    surface.point(pos, 3)
    assert len(messages) == 2 and messages[0]["step"] == 1
    mf.spin_square = lambda: (float("nan"), 1)
    with pytest.raises(solver.Refusal, match="spin expectation"):
        surface.point(pos + 1)
    with pytest.raises(solver.Refusal, match="Outside"):
        surface.point(pos * 0)
    mol.nao_nr = lambda: 101
    with pytest.raises(solver.Refusal, match="basis limit"):
        surface.point(pos + 2)
    monkeypatch.setattr(solver, "_LIMIT", 2)
    with pytest.raises(solver.Refusal, match="evaluation limit"):
        surface.point(pos + 3)


def test_private_worker_protocol_and_parent_exit(monkeypatch, capsys):
    import io
    import runpy
    import sys

    fake = SimpleNamespace(
        __version__="model",
        lib=SimpleNamespace(num_threads=lambda n: None),
        gto=SimpleNamespace(
            charge=lambda s: 1, M=lambda **kw: SimpleNamespace(nao_nr=lambda: 8, nelec=(5, 5))
        ),
    )
    monkeypatch.setitem(sys.modules, "pyscf", fake)
    spec = _surface().spec
    monkeypatch.delenv("CHEMREFINE_DESKTOP_PARENT", raising=False)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"spec": spec, "version": None})))
    runpy.run_path(solver.__file__, run_name="__main__")
    assert json.loads(capsys.readouterr().out)["result"]["ao"] == 8
    monkeypatch.setenv("CHEMREFINE_DESKTOP_PARENT", "123")
    monkeypatch.setattr(
        solver,
        "threading",
        SimpleNamespace(Thread=lambda **kw: SimpleNamespace(start=lambda: None)),
    )
    spec["mode"] = "unsafe"
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"spec": spec, "version": None})))
    solver.main()
    assert "supported path" in json.loads(capsys.readouterr().out)["error"]
    monkeypatch.setattr(sys, "stdin", io.StringIO("PRIVATE"))
    solver.main()
    assert "PRIVATE" not in json.loads(capsys.readouterr().out)["error"]
    seen: list[float] = []
    pids = iter((123, 124))
    monkeypatch.setattr(
        solver, "os", SimpleNamespace(getppid=lambda: next(pids), _exit=seen.append)
    )
    monkeypatch.setattr(solver, "time", SimpleNamespace(sleep=seen.append))
    solver._watch(123)
    assert seen == [0.5, 1]


def test_irc_cannot_validate_an_unbounded_descent(monkeypatch):
    surface = _surface()

    def downhill(x):
        return -float(np.sum(x * surface.axis)), -surface.axis, 0.0

    monkeypatch.setattr(surface, "point", downhill)
    with pytest.raises(solver.Refusal, match="stalled"):
        surface.irc(surface.center, surface.axis)
