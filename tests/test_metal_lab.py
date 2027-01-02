"""Formal-state enumeration, spin surfaces, external coupling and desktop isolation."""

from __future__ import annotations

import io
import json
import math
import runpy
import shutil
import subprocess
import sys
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from chemrefine.engines.pyscf import crossing as engine
from chemrefine.errors import ConfigError
from chemrefine.gui import STATIC_DIR, electronic_jobs, metal_lab, metal_lab_result
from chemrefine.gui.app import create_app
from chemrefine.quantities import BOHR_TO_ANGSTROM, HARTREE_TO_KJMOL

_SITE = "http://127.0.0.1:42146"
_HEADERS = {"Origin": _SITE, "X-ChemRefine-Token": "desktop"}
_H2 = "2\nSeed in angstroms\nH 0 0 0\nH 0 0 1.52"
_BASE = {"xyz": _H2, "charge": 0, "multiplicity": 1, "basis": "STO-3G", "method": "HF"}
_MECP = {**_BASE, "mode": "mecp", "other": 3}
_SCAN = {**_MECP, "mode": "scan", "anchor": 1, "moving": [2], "start": 1.0, "end": 2.0, "count": 3}
_ACTIVE = {**_BASE, "mode": "active", "targets": ["H 1s"], "threshold": 0.2, "optimize": True}
_BIND = {
    **_BASE,
    "mode": "binding",
    "ligand": [2],
    "ligand_charge": 0,
    "ligand_spin": 2,
    "residue_spin": 2,
}
_BLOCK = """
---------------------------------------------------
CALCULATED SOCME BETWEEN TRIPLETS AND SINGLETS
---------------------------------------------------
Root                 <T|HSO|S>  (Re, Im) cm-1
  T      S             Z                    X                     Y
---------------------------------------------------
  1      0    (   0.00 ,   -3.00 )    (   4.00 ,    0.00 )    (  -0.00 ,    0.00 )
  2      1    (   0.00 ,    0.00 )    (  -0.00 ,    0.00 )    (   0.00 ,  1.2D+1 )
"""


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CHEMREFINE_HOME", str(tmp_path))
    app = create_app(token="desktop", desktop=True)
    yield app.test_client()
    app.extensions["metal_lab_jobs"].close()


def _post(client, action, body, status=200, headers=_HEADERS):
    res = client.post("/api/metal-lab/" + action, json=body, base_url=_SITE, headers=headers)
    assert res.status_code == status, res.text[:250]
    assert res.cache_control.no_store and "PRIVATE" not in res.text
    return res.get_json()


def _spec(plan):
    return metal_lab._prepare(metal_lab._ADAPTER.validate_python(plan))


def _info(plan):
    return {k: plan[k] for k in ("mode", "method", "basis")} | {"engine_version": "test", "ao": 2}


def test_charge_constraints_d_counts_and_clebsch_gordan(client):
    req = {"metals": "Fe", "charge": -4, "ligands": "-1 -1 -1 -1 -1 -1"}
    mono = _post(client, "states", req)
    assert [(r["oxidation"], r["d"], r["multiplicities"]) for r in mono["rows"]] == [
        ([2], [6], [1]),
        ([2], [6], [3]),
        ([2], [6], [5]),
    ]
    pair = _post(client, "states", {"metals": "Fe:2/3 Fe:2/3", "charge": 1, "ligands": "-2 -1 -1"})
    assert {tuple(r["oxidation"]) for r in pair["rows"]} == {(2, 3), (3, 2)}
    high = next(r for r in pair["rows"] if r["twice"] == [4, 5])
    assert high["multiplicities"] == [2, 4, 6, 8, 10]
    ambiguous = _post(client, "states", {"metals": "Cu", "charge": 1, "ligands": "0/-1"})
    assert sorted(r["d"][0] for r in ambiguous["rows"]) == [9, 10]
    for change in (
        {"metals": "PRIVATE"},
        {"metals": "Fe:9"},
        {"metals": "Fe:3"},
        {"ligands": "?!"},
        {"ligands": "0/1 " * 24},
        {"metals": "Fe " * 5},
    ):
        _post(client, "states", {**req, **change}, 400)


@pytest.mark.parametrize(
    ("geometry", "labels", "rotations", "forms", "count"),
    [
        ("square-planar", "A A B B", 8, {"cis", "trans"}, 2),
        ("octahedral", "A A A B B B", 24, {"fac", "mer"}, 2),
        ("octahedral", "A A A A B B", 24, {"cis", "trans"}, 2),
        ("octahedral", "A B C D E F", 24, {""}, 30),
        ("tetrahedral", "A B C D", 12, {""}, 2),
        ("trigonal-bipyramidal", "A A A A B", 6, {""}, 2),
    ],
)
def test_rotation_orbits_preserve_hand(client, geometry, labels, rotations, forms, count):
    result = _post(client, "isomers", {"geometry": geometry, "labels": labels})
    assert len(result["rows"]) == count and result["rotations"] == rotations
    assert {r["name"] for r in result["rows"]} == forms
    for row in result["rows"]:
        assert result["rows"][row["mirror"] - 1]["mirror"] == row["index"]
        if len(labels.split()) == len(set(labels.split())):
            assert row["mirror"] != row["index"]


def test_soc_cartesian_excerpt_and_template_are_separate(client):
    req = {"source": "Synthetic root table", "block": _BLOCK}
    result = _post(client, "soc", req)
    assert "evidence" not in result
    big, small = result["rows"]
    assert big["triplet"] == 2 and big["y"] == [0, 12] and big["norm_cm"] == 12
    assert small["norm_cm"] == 5 and small["rms_cm"] == pytest.approx(5 / math.sqrt(3))
    assert small["z"] == [0, -3] and small["x"] == [4, 0]
    for block in [
        _BLOCK.replace("cm-1", "eV"),
        _BLOCK.replace("1.2D+1", "NaN"),
        _BLOCK.replace("1.2D+1", "1e309"),
        _BLOCK + _BLOCK.splitlines()[-1],
        _BLOCK + "PRIVATE",
    ]:
        _post(client, "soc", {**req, "block": block}, 400)
    _post(client, "soc", {**req, "source": " "}, 400)
    body = {"xyz": _H2, "charge": 0, "multiplicity": 1, "roots": 1}
    response = _post(client, "soc-input", body)
    assert "dosoc true" in response["input"] and "* xyz 0 1" in response["input"]
    assert "approval" not in response and "evidence" not in response
    _post(client, "soc-input", {**body, "multiplicity": 3}, 400)


def test_invalid_requests_never_reach_worker(client, monkeypatch):
    monkeypatch.setattr(electronic_jobs, "_worker", lambda *a: pytest.fail("Unexpected solve"))
    _post(client, "review", _MECP, 401, {})
    _post(client, "review", _MECP, 400, {**_HEADERS, "Origin": "https://example.org"})
    for plan in [
        {**_MECP, "xyz": "PRIVATE"},
        {**_MECP, "other": 1},
        {**_MECP, "other": 2},
        {**_MECP, "xyz": _H2.replace("Seed in angstroms", "charge=2")},
        {**_MECP, "xyz": _H2.replace("Seed in angstroms", "units=bohr")},
        {**_MECP, "xyz": _H2.replace("H ", "Ag ")},
        {**_MECP, "xyz": _H2.replace("1.52", "0.01")},
        {**_MECP, "extra": "PRIVATE"},
        {**_BIND, "ligand_spin": 1},
        {**_BIND, "ligand": [1, 1]},
        {**_SCAN, "moving": [1]},
        {**_SCAN, "count": False},
        {**_SCAN, "end": 1.0},
        {**_ACTIVE, "targets": [".*"]},
        {**_ACTIVE, "targets": ["O 2p"]},
        {**_ACTIVE, "method": "PBE"},
        {**_ACTIVE, "targets": ["H 1s", "H 1s"]},
    ]:
        _post(client, "review", plan, 400)


def test_minimize_on_seam_and_withhold_false_stationary_points():
    spec = _spec(_MECP)

    def pair(xyz):
        # E1-E2 = 2 x. Their common minimum lies at x=0, y=0.4 on the seam.
        x, y = xyz[1, :2].tolist()
        settings = []
        for sign, frame in zip([1, -1], spec["frames"], strict=True):
            energy = x * x + (y - 0.4) ** 2 + sign * x
            gradient = [[0, 0, 0], [2 * x + sign, 2 * (y - 0.4), 0]]
            settings.append(
                {
                    **frame,
                    "positions": xyz.tolist(),
                    "gradient": gradient,
                    "energy": float(energy),
                    "s2": 0 if sign == 1 else 2,
                    "converged": True,
                }
            )
        return settings

    info = _info(_MECP)
    data = {**info, **engine.crossing_search(np.array(spec["frames"][0]["positions"]), pair)}
    analysis = metal_lab_result.report(spec, info, data)
    assert analysis["candidate"] and analysis["residual"] < 1e-7 and abs(analysis["gap_eh"]) < 1e-7
    assert data["rows"][-1][0]["positions"][1][:2] == pytest.approx([0, 0.4])
    assert engine._BOHR == BOHR_TO_ANGSTROM
    for field, value in [
        ("energy", 0.01),
        ("gradient", [[0, 0, 0], [1, 0.1, 0]]),
        ("gradient", [[0, 0, 0], [1, 0, 0]]),
    ]:
        changed = deepcopy(data)
        changed["rows"][-1][1][field] = value
        assert not metal_lab_result.report(spec, info, changed)["candidate"]
    with pytest.raises(ConfigError):
        changed["rows"][-1][1]["positions"] = [[0, 0, 0], [0, 0, 1]]
        metal_lab_result.report(spec, info, changed)


def test_rigid_scan_shared_reference_and_evidence_rejection():
    spec = _spec(_SCAN)
    info = _info(_SCAN)
    rows = [
        {**f, "energy": e, "s2": (f["multiplicity"] ** 2 - 1) / 4, "converged": True}
        for f, e in zip(spec["frames"], [-1.1, -1, -1, -1.1, -1, -1.2], strict=True)
    ]
    data = {**info, "rows": rows}
    out = metal_lab_result.report(spec, info, data)
    assert out["crossings"] == pytest.approx([1.25])
    assert out["profile"][-1]["b"] == 0
    assert out["profile"][0]["b"] == pytest.approx(0.2 * HARTREE_TO_KJMOL)
    assert [r["positions"][1][2] for r in rows] == [1, 1, 1.5, 1.5, 2, 2]
    for change in (
        {"converged": False},
        {"s2": 2},
        {"positions": [[0, 0, 0], [0, 0, 1.1]]},
        {"energy": float("nan")},
        {"energy": False},
    ):
        bad = deepcopy(data)
        bad["rows"][0].update(change)
        with pytest.raises(ConfigError):
            metal_lab_result.report(spec, info, bad)
    with pytest.raises(ConfigError):
        metal_lab_result.report(spec, info, {**data, "rows": rows[:-1]})


def test_session_launch_binding_idempotent_and_spin_channel(client, monkeypatch):
    calls = []

    def worker(command, raw, version, activity):
        calls.append(version)
        spec = json.loads(raw)
        info = _info(spec)
        if not version:
            return info
        return {
            **info,
            "rows": [
                {**f, "energy": e, "s2": (f["multiplicity"] ** 2 - 1) / 4, "converged": True}
                for f, e in zip(spec["frames"], [-1.1, -0.5, -0.5], strict=True)
            ],
        }

    monkeypatch.setattr(engine, "launcher", lambda: sys.executable)
    monkeypatch.setattr(metal_lab.runtime, "require_execution", lambda: None)
    monkeypatch.setattr(electronic_jobs, "_worker", worker)
    ticket = _post(client, "review", _BIND)
    assert calls == [None]
    launch = {"plan": _BIND, "approval": ticket["approval"], "confirm": True}
    _post(client, "start", {**launch, "confirm": 1}, 400)
    _post(client, "start", {**launch, "plan": {**_BIND, "ligand": [1]}}, 400)
    handle = {"id": _post(client, "start", launch)["id"]}
    assert _post(client, "start", launch)["id"] == handle["id"]
    session = client.application.extensions["metal_lab_jobs"]
    assert session._get(handle["id"])[1].done.wait(5)
    assert _post(client, "status", handle)["phase"] == "complete"
    result = _post(client, "result", handle)
    assert result["digest"] == ticket["digest"] and "approval" not in json.dumps(result)
    assert result["dissociation_kj"] == pytest.approx(0.1 * HARTREE_TO_KJMOL)
    assert result["binding_kj"] == -result["dissociation_kj"] and result["spin_allowed"]
    assert _post(client, "cancel", handle)["phase"] == "complete"
    assert _post(client, "recent", {})["jobs"][0]["id"] == handle["id"]
    assert calls == [None, "test"]
    monkeypatch.setattr(session, "binding_for", lambda key: "mismatched")
    _post(client, "result", handle, 400)


def test_availability_independent_active_space_checks():
    spec = _spec(_ACTIVE)
    info = _info(_ACTIVE)
    selection: dict[str, object] = {
        "orbitals": 2,
        "electrons": 2,
        "core": 0,
        "alpha": 1,
        "beta": 1,
        "determinants": 4,
        "ao_labels": ["0 H 1s", "1 H 1s"],
        "selected_coefficients": [[1, 0], [0, 1]],
        "occupied_weights": [0.9],
        "virtual_weights": [0.8],
        "casscf": {"s2": 0, "energy": -1.1, "occupations": [1.8, 0.2], "converged": True},
    }
    data = {
        **info,
        "rows": [{**spec["frames"][0], "energy": -1, "s2": 0, "converged": True}],
        "selection": selection,
    }
    assert "CAS(2,2)" in metal_lab_result.report(spec, info, data)["summary"]
    for change in (
        {"core": 1},
        {"alpha": 2},
        {"determinants": 1},
        {"virtual_weights": [0.01]},
        {"selected_coefficients": [[1], [1]]},
        {"selected_coefficients": [[1, 1], [1, 1]]},
        {"casscf": {"energy": -1.1, "s2": 0, "converged": True, "occupations": [1, 0.2]}},
    ):
        with pytest.raises(ConfigError):
            metal_lab_result.report(spec, info, {**data, "selection": {**selection, **change}})


_FERRIC = {
    **_ACTIVE,
    "xyz": "1\nFerric ion\nFe 0 0 0",
    "charge": 3,
    "multiplicity": 6,
    "targets": ["Fe 3d"],
    "optimize": False,
}


@pytest.mark.parametrize("plan", [_MECP, _ACTIVE, _SCAN, _BIND, _FERRIC])
def test_tiny_worker_smoke_when_installed(plan, monkeypatch):
    pytest.importorskip("pyscf")
    monkeypatch.setattr(engine, "launcher", lambda: sys.executable)
    monkeypatch.setattr(metal_lab.runtime, "require_execution", lambda: None)
    session = metal_lab.Session()
    spec = _spec(plan)
    ticket = session.review(spec, "review")
    try:
        job = session.start(spec, "review", ticket["approval"])["id"]
        assert session._get(job)[1].done.wait(40)
        assert session.status(job)["phase"] == "complete", session.status(job)["error"]
        result = metal_lab_result.report(spec, session.review_for(job), session.result(job))
        if plan == _MECP:
            assert result["candidate"] and abs(result["gap_eh"]) < 1e-6
        elif plan == _ACTIVE:
            assert result["summary"] == "CASSCF · CAS(2,2)"
        elif plan == _FERRIC:
            selected = session.result(job)["selection"]
            assert selected["occupied_weights"][-5:] == [None] * 5
            assert selected["alpha"] == 5 and selected["beta"] == 0
        elif plan == _SCAN:
            assert len(result["crossings"]) == 1
        else:
            assert result["spin_allowed"]
    finally:
        session.close()


@pytest.mark.skipif(not shutil.which("node"), reason="Requires the desktop JavaScript runtime")
def test_sketch_spin_handoff_and_restore_never_authorize_execution():
    code = (
        (STATIC_DIR / "metal_lab.js").read_text()
        + """
    const app=metalLabStudio(),calls=[];
    app.metalLabRestore(undefined);
    app.ms={g:{symbols:["Fe","O","Fe"],positions:[[0,0,0],[0,0,2],[0,0,4]],charges:[2,-2,2],bonds:[]},report:{approval:true,charge:2}};
    app.es={};app.ct={};app.elChoices=()=>[1,3,5,7,9];
    app.complexMetal=g=>g.symbols[0]==="Fe";
    app.designPreview=app.elRunning=()=>false;
    app.elOpen=k=>calls.push(k);app.elChange=()=>{};
    app.metalLabFrom("sketch");
    app.mlab.result={mode:"states",sites:["Fe","Fe"],plan:app.metalLabPlan(),
      rows:[{twice:[4,4],oxidation:[2,2],ligand_charges:[-2],multiplicities:[1,3,5,7,9]}]};
    app.metalLabTransfer(true);
    app.metalLabTransfer(false);
    app.mlab.review={approval:"PRIVATE"};
    const draft=app.metalLabDraft();
    app.metalLabRestore({...draft,approval:"PRIVATE",review:{approval:"PRIVATE"}});
    console.log(JSON.stringify([draft,app.es,app.mlab.review,app.metalLabRecords(),calls]));
    """
    )
    result = subprocess.run(["node", "-e", code], capture_output=True, check=True, text=True)
    draft, es, review, records, calls = json.loads(result.stdout)
    assert draft["metals"] == "Fe Fe" and draft["ligands"] == "-2" and draft["charge"] == 2
    assert es["centers"] == [{"atom": 0, "twice": 4}, {"atom": 2, "twice": 4}]
    assert es["candidates"] == [1, 3, 5, 7, 9]
    assert review is None and not records and calls == ["exchange", "search"]
    assert "PRIVATE" not in result.stdout


def test_bounded_requests_and_registry_contract(client, monkeypatch):
    from chemrefine.engines.pyscf import orbital

    _post(client, "states", {"metals": "Fe Fe Fe Fe", "ligands": "", "charge": 10}, 400)
    _post(client, "isomers", {"geometry": "octahedral", "labels": "A B"}, 400)
    _post(client, "review", {**_MECP, "charge": 2}, 400)
    _post(client, "recent", {"id": 123}, 400)
    monkeypatch.setattr(orbital, "launcher", lambda: sys.executable)
    monkeypatch.setattr(metal_lab.runtime, "require_execution", lambda: None)
    session = metal_lab.Session()
    assert session.command() == (sys.executable, "-I", "-B", engine.__file__)
    monkeypatch.setattr(engine, "__file__", None)
    with pytest.raises(ConfigError, match="Repair"):
        session.command()
    monkeypatch.setattr(metal_lab, "ENGINES", {})
    with pytest.raises(ConfigError, match="compatible"):
        session.command()


@pytest.fixture
def quadratic(monkeypatch):
    """Analytic two-state fixture with independent controls for failed SCF and active spaces."""
    state = SimpleNamespace(nao=2, spin_error=0.0, converged=True, bad_grad=False, solves=0)

    def mol(atom, spin, **kwargs):
        return SimpleNamespace(
            spin=spin,
            atom=atom,
            nao_nr=lambda: state.nao,
            nelec=(1 + spin // 2, 1 - spin // 2),
            nelectron=2,
            ao_labels=lambda: ["1 H 1s", "2 H 1s"],
            copy=lambda: SimpleNamespace(
                build=lambda *a: None,
                search_ao_label=lambda label: [0, 1] if label.endswith("1s") else [],
            ),
        )

    def reference(m):
        state.solves += 1
        distance = m.atom[1][1][2] - m.atom[0][1][2]
        offset = distance - 1.45
        sign = 1 if not m.spin else -1
        force = float("nan") if state.bad_grad else (2 * offset + sign) * BOHR_TO_ANGSTROM
        return SimpleNamespace(
            mol=m,
            grids=SimpleNamespace(),
            kernel=lambda: -1 + offset**2 + sign * offset,
            converged=state.converged,
            get_ovlp=lambda: np.eye(2),
            spin_square=lambda: (m.spin + state.spin_error,),
            nuc_grad_method=lambda: SimpleNamespace(kernel=lambda: [[0, 0, -force], [0, 0, force]]),
        )

    state.selector = SimpleNamespace(
        kernel=lambda: (2, 2, np.eye(2)), occ_weights=np.array([0.8]), vir_weights=np.array([0.9])
    )
    state.solver = SimpleNamespace(
        kernel=lambda coeff: None,
        converged=True,
        e_tot=-1.2,
        ci=None,
        fcisolver=SimpleNamespace(
            spin_square=lambda *a: (0,), make_rdm1=lambda *a: np.diag([1.9, 0.1])
        ),
    )
    registry = {
        "pyscf": SimpleNamespace(
            __version__="fixture",
            lib=SimpleNamespace(num_threads=lambda n: None),
            gto=SimpleNamespace(M=mol, charge=lambda s: 1),
            scf=SimpleNamespace(RHF=reference, ROHF=reference),
        ),
        "pyscf.dft": SimpleNamespace(RKS=reference, UKS=reference),
        "pyscf.mcscf.avas": SimpleNamespace(AVAS=lambda *a, **kw: state.selector),
        "pyscf.mcscf": SimpleNamespace(CASSCF=lambda *a: state.solver),
    }
    monkeypatch.setattr(engine, "importlib", SimpleNamespace(import_module=registry.__getitem__))
    return state


def test_gradient_units_version_budget_and_convergence(quadratic, monkeypatch):
    spec = _spec({**_MECP, "method": "PBE"})
    review = engine.calculate(spec, None, print)
    assert quadratic.solves == 0
    with pytest.raises(engine.Refusal, match="version"):
        engine.calculate(spec, "different", print)
    with pytest.raises(engine.Refusal, match="Unsupported"):
        engine.calculate({**spec, "method": "unknown"}, "fixture", print)
    out = engine.calculate(spec, "fixture", print)
    result = metal_lab_result.report(spec, review, out)
    assert result["candidate"] and result["normal"] == pytest.approx(math.sqrt(8))
    hf = engine.calculate(_spec(_MECP), "fixture", print)
    assert hf["rows"][-1][0]["gradient"] == out["rows"][-1][0]["gradient"]
    assert math.dist(*out["rows"][-1][0]["positions"]) == pytest.approx(1.45)
    for change in ({"evaluations": 999}, {"engine_version": "changed"}):
        with pytest.raises(ConfigError):
            metal_lab_result.report(spec, review, {**out, **change})
    overlap = deepcopy(out)
    for row in overlap["rows"][-1]:
        row["positions"] = [[0, 0, 0], [0, 0, 0]]
    with pytest.raises(ConfigError):
        metal_lab_result.report(spec, review, overlap)
    with pytest.raises(engine.Refusal, match="separations"):
        engine.calculate({**spec, "frames": overlap["rows"][-1]}, None, print)
    for field, value, issue in [
        ("nao", 221, "basis functions"),
        ("converged", False, "SCF failed"),
        ("spin_error", 0.5, "Spin contamination"),
        ("bad_grad", True, "gradient"),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(quadratic, field, value)
            with pytest.raises(engine.Refusal, match=issue):
                engine.calculate(spec, "fixture", print)
    monkeypatch.setattr(engine, "_MAX_POINTS", 1)
    with pytest.raises(engine.Refusal, match="budget"):
        engine.calculate(spec, "fixture", print)
    scan = engine.calculate(_spec(_SCAN), "fixture", print)
    assert len(scan["rows"]) == 6


def test_open_shell_avas_includes_singly_occupied_orbitals(quadratic):
    spec = _spec({**_ACTIVE, "multiplicity": 3, "optimize": False})
    with pytest.raises(engine.Refusal, match="weight convention"):
        engine.calculate(spec, "fixture", print)
    quadratic.selector.occ_weights = np.ones(2)
    quadratic.selector.vir_weights = np.array([])
    selected = engine.calculate(spec, "fixture", print)
    assert selected["selection"]["occupied_weights"] == [None, None]
    assert selected["selection"]["determinants"] == 1
    review = engine.calculate(spec, None, print)
    report = metal_lab_result.report(spec, review, selected)
    assert report["summary"] == "AVAS selection · CAS(2,2)"
    with pytest.raises(engine.Refusal, match="determinants"):
        engine.calculate({**spec, "optimize": True}, "fixture", print)


def test_avas_convergence_and_natural_occupations(quadratic):
    spec = _spec(_ACTIVE)
    for label in ["H 1d", "H 2p"]:
        with pytest.raises(engine.Refusal, match="MINAO"):
            engine.calculate({**spec, "targets": [label]}, None, print)
    result = engine.calculate(spec, "fixture", print)
    assert result["selection"]["casscf"]["occupations"] == [1.9, 0.1]
    quadratic.solver.converged = False
    with pytest.raises(engine.Refusal, match="converge"):
        engine.calculate(spec, "fixture", print)
    quadratic.solver.converged = True
    quadratic.solver.fcisolver.spin_square = lambda *a: (2,)
    with pytest.raises(engine.Refusal, match="spin differs"):
        engine.calculate(spec, "fixture", print)
    quadratic.selector.kernel = lambda: (2, 2, np.ones((2, 2)))
    with pytest.raises(engine.Refusal, match="orthonormal"):
        engine.calculate(spec, "fixture", print)


def test_worker_protocol_redaction_and_parent_lifetime(quadratic, monkeypatch, capsys):
    monitored = []
    monkeypatch.setenv("CHEMREFINE_DESKTOP_PARENT", "123")
    client = SimpleNamespace(start=lambda: monitored.append(True))
    monkeypatch.setattr(engine, "threading", SimpleNamespace(Thread=lambda **kw: client))
    spec = _spec(_MECP)
    for version, kind in ((None, "result"), ("different", "error")):
        monkeypatch.setattr(
            sys, "stdin", io.StringIO(json.dumps({"spec": spec, "version": version}))
        )
        engine.main()
        assert json.loads(capsys.readouterr().out)["event"] == kind
    assert monitored == [True, True]
    parents = iter([123, 456])
    monkeypatch.setattr(
        engine, "os", SimpleNamespace(getppid=lambda: next(parents), _exit=monitored.append)
    )
    monkeypatch.setattr(engine, "time", SimpleNamespace(sleep=monitored.append))
    engine._watch(123)
    assert monitored[-2:] == [0.5, 1]
    monkeypatch.delenv("CHEMREFINE_DESKTOP_PARENT")
    monkeypatch.setattr(sys, "stdin", io.StringIO("PRIVATE"))
    runpy.run_path(engine.__file__, run_name="__main__")
    line = capsys.readouterr().out
    assert "PRIVATE" not in line and json.loads(line)["event"] == "error"


@pytest.mark.skipif(not shutil.which("node"), reason="Requires the desktop JavaScript runtime")
def test_local_scan_chart_capture_and_mecp_seed_are_bound_to_selected_frame():
    code = (
        (STATIC_DIR / "metal_lab.js").read_text()
        + """
    (async()=>{
      const app=metalLabStudio(),calls=[],labels=[];
      app.page="metal-lab";app.metalLabMode("scan");
      const plan=app.metalLabPlan();
      const rows=[];
      for(let k=0;k<3;k++) for(const multiplicity of [1,3])
        rows.push({symbols:["H","H"],positions:[[0,0,0],[0,0,k+1]],multiplicity});
      const report={mode:"scan",summary:"Synthetic",warning:"Test",plan,
        evidence:{rows,engine:"Fixture",engine_version:"test"},
        profile:[{x:1,a:0,b:2,gap:2},{x:2,a:1,b:1,gap:0},{x:3,a:2,b:0,gap:-2}],
        crossings:[2]};
      const ctx=new Proxy({fillText:t=>labels.push(t)},{get:(o,k)=>o[k]||(()=>{})});
      app.$refs={metalLabPlot:{clientWidth:540,getContext:()=>ctx}};
      app.studioPost=async(key,payload)=>{
        calls.push(key);
        if(key==="metal-lab/review")return {approval:"PRIVATE"};
        if(key==="metal-lab/start"&&payload.confirm===true)return {id:"job",phase:"running"};
        if(key==="metal-lab/status")return {id:"job",phase:"complete"};
        if(key==="metal-lab/recent")return {jobs:[]};
        if(key==="metal-lab/result")return report;
        throw Error("Unexpected request");
      };
      await app.metalLabRun();
      if(app.metalLabRecords().length||!app.mlab.review)throw Error("Wrong review state");
      await app.metalLabRun(true);
      app.metalLabPaint();
      const records=app.metalLabRecords();
      const selected=app.mlab.selected;
      app.metalLabSeed();
      console.log(JSON.stringify([app.metalLabPlan(),records,selected,labels,calls]));
    })();
    """
    )
    result = subprocess.run(["node", "-e", code], capture_output=True, check=True, text=True)
    plan, records, selected, labels, calls = json.loads(result.stdout)
    assert plan["mode"] == "mecp" and plan["xyz"].endswith("H 0 0 2") and selected == 1
    assert "A · M 1" in labels and "B · M 3" in labels and "Distance / Å" in labels
    assert records[0]["data"]["mode"] == "scan" and "PRIVATE" not in result.stdout
    assert calls == [
        "metal-lab/" + key for key in ("review", "start", "status", "recent", "result")
    ]
