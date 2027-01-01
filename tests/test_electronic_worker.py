"""Run the isolated solver against deterministic orbitals and analytic model potentials."""

from __future__ import annotations

import io
import json
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from chemrefine.engines.pyscf import orbital, states
from chemrefine.quantities import BOHR_TO_ANGSTROM, HARTREE_TO_EV

_BASE = {
    "symbols": ["H", "H"],
    "positions": [[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]],
    "charge": 0,
    "mode": "states",
    "method": "HF",
    "basis": "STO-3G",
    "relax": False,
    "multiplicities": [1, 3],
    "frozen": [],
    "max_steps": 24,
    "stability": True,
    "centers": [],
    "spins": [],
    "patterns": [],
}
_PAIR = {
    **_BASE,
    "mode": "exchange",
    "multiplicities": [],
    "centers": [0, 1],
    "spins": [1, 1],
    "patterns": [[1, 1], [1, -1]],
}


@pytest.fixture
def engine(monkeypatch):
    """Minimal backend with an explicit H-H basis and a harmonic energy in angstrom."""
    from scipy import optimize

    params = SimpleNamespace(
        missing=False,
        no_ecp=False,
        nao=2,
        converge=True,
        gradient=True,
        stable=True,
        s2=0.0,
        versions=[],
        calls=[],
        errors=False,
        projections=0,
        flat=False,
        constant=False,
        origins=[],
    )

    def build(**kwargs):
        assert kwargs["unit"] == "Angstrom" and kwargs["verbose"] == 0
        za = {"H": 1, "Ru": 44, "Lu": 71}
        n = sum(za[s] for s, _ in kwargs["atom"]) - kwargs["charge"]
        cores = [28 if not params.no_ecp and s in kwargs["ecp"] else 0 for s, _ in kwargs["atom"]]
        n -= sum(cores)
        spin = kwargs["spin"]
        return SimpleNamespace(
            spin=spin,
            natm=len(cores),
            nelectron=n,
            nelec=((n + spin) // 2, (n - spin) // 2),
            xyz=np.array([a[1] for a in kwargs["atom"]]),
            nao_nr=lambda: params.nao,
            atom_nelec_core=cores.__getitem__,
            aoslice_by_atom=lambda: np.array([[0, 1, 0, 1], [1, 2, 1, 2]]),
        )

    class Solver:
        def __init__(self, molecule, method):
            self.mol = molecule
            self.method = method
            self.grids = SimpleNamespace(level=0)
            self.converged = params.converge
            occ: list[int] | list[list[int]] = [2, 0]
            if method.startswith("U"):
                occ = [[1, 1], [0, 0]] if molecule.spin else [[1, 0], [0, 1]]
            self.mo_occ = np.array(occ)
            self.mo_energy = self.mo_occ * (-0.3)
            self.mo_coeff = np.stack((np.eye(2), np.eye(2)))

        def kernel(self, dm0=None):
            assert self.max_cycle == 100 and self.conv_tol == 1e-9 and self.chkfile is None
            if params.errors:
                raise RuntimeError("PRIVATE")
            if dm0 is not None and self.method.startswith("U"):
                np.testing.assert_allclose(dm0, self.make_rdm1())
            params.calls.append((self, dm0))
            self.callback({"cycle": 0, "e_tot": -1.0})
            self.callback({"cycle": 1, "e_tot": -1.0})
            if params.flat:
                return -1.0
            delta = self.mol.xyz[1, 2] - self.mol.xyz[0, 2] - 1.0
            return -1 + delta**2 / HARTREE_TO_EV

        def nuc_grad_method(self):
            g = SimpleNamespace(grid_response=False)

            def grad():
                assert g.grid_response == self.method.endswith("KS")
                x = (
                    2
                    * (self.mol.xyz[1, 2] - self.mol.xyz[0, 2] - 1.0)
                    * BOHR_TO_ANGSTROM
                    / HARTREE_TO_EV
                )
                if params.constant:
                    x = BOHR_TO_ANGSTROM / HARTREE_TO_EV
                if not params.gradient:
                    x = np.nan
                return np.array([[0.0, 0.0, -x], [0.0, 0.0, x]])

            g.kernel = grad
            return g

        def make_rdm1(self):
            if self.method.startswith("U"):
                return np.stack([np.diag(row) for row in self.mo_occ])
            return np.diag(self.mo_occ)

        def get_ovlp(self):
            return np.eye(2)

        def spin_square(self):
            return (2 if self.mol.spin else params.s2, 1)

        def stability(self, **kwargs):
            assert kwargs == {"internal": True, "external": False, "return_status": True}
            if params.stable == "fail":
                raise NotImplementedError
            return None, None, params.stable, None

    def project(a, dm, b):
        assert a.spin == b.spin and a is not b
        params.origins.append(a.xyz.tolist())
        params.projections += 1
        return dm

    params.maker = Solver
    params.build = build
    params.optimize = optimize
    fake = SimpleNamespace(
        __version__="x",
        lib=SimpleNamespace(num_threads=params.versions.append),
        gto=SimpleNamespace(
            M=build,
            charge={"H": 1, "Ru": 44, "Lu": 71}.__getitem__,
            basis=SimpleNamespace(load_ecp=lambda basis, s: [] if params.missing else [28, []]),
        ),
        scf=SimpleNamespace(
            RHF=lambda m: Solver(m, "RHF"),
            UHF=lambda m: Solver(m, "UHF"),
            addons=SimpleNamespace(project_dm_nr2nr=project),
        ),
    )
    monkeypatch.setitem(sys.modules, "pyscf", fake)
    monkeypatch.setitem(
        sys.modules,
        "pyscf.dft",
        SimpleNamespace(RKS=lambda m: Solver(m, "RKS"), UKS=lambda m: Solver(m, "UKS")),
    )
    return params


def _run(spec=_BASE, version="x"):
    events: list[dict] = []
    result = states.calculate(spec, version, events.append)
    assert all(e["event"] == "progress" and e["phase"] for e in events)
    json.dumps(result, allow_nan=False)
    return result, events


def test_review_never_runs_and_ecp_is_checked(engine, monkeypatch):
    monkeypatch.setattr(orbital, "launcher", lambda: "/trusted/python")
    assert states.launcher() == "/trusted/python"
    review, events = _run(version=None)
    assert not engine.calls and not events
    assert (review["cores"], review["timeout_s"], review["ao_count"]) == (2, 1800, 2)
    assert review["ecp"] == [] and review["grid_level"] is None
    assert review["total_electrons"] == review["electrons"] == 2
    heavy = {**_BASE, "symbols": ["Ru"], "positions": [[0, 0, 0]], "charge": 2, "basis": "def2-SVP"}
    engine.nao = 31
    review, events = _run(heavy, None)
    assert (review["total_electrons"], review["electrons"]) == (42, 14)
    assert review["ecp"] == [{"symbol": "Ru", "core_electrons": 28}]
    engine.missing = True
    with pytest.raises(states.Refusal, match="missing"):
        _run(heavy, None)
    engine.missing = False
    engine.no_ecp = True
    with pytest.raises(states.Refusal, match="not applied"):
        _run(heavy, None)
    with pytest.raises(states.Refusal, match="heavy atoms"):
        _run({**heavy, "basis": "STO-3G"}, None)
    with pytest.raises(states.Refusal, match="Ce-Lu"):
        _run({**heavy, "symbols": ["Lu"]}, None)
    assert not engine.calls


def test_model_size_and_occupancy_gates(engine):
    with pytest.raises(states.Refusal, match="engine changed"):
        _run(version="y")
    with pytest.raises(states.Refusal, match="supported basis"):
        _run({**_BASE, "method": "unknown"})
    with pytest.raises(states.Refusal, match="electron count"):
        _run({**_BASE, "multiplicities": [1, 2]})
    engine.nao = 1201
    with pytest.raises(states.Refusal, match="1,200"):
        _run()
    engine.nao = 1
    with pytest.raises(states.Refusal, match="available basis"):
        _run()


@pytest.mark.parametrize(
    "spec",
    [
        {**_BASE, "multiplicities": [1, 1]},
        {**_BASE, "relax": True, "max_steps": 101},
        {**_BASE, "relax": True, "frozen": [0, 1]},
        {**_PAIR, "relax": True},
        {**_PAIR, "centers": [0, 0]},
        {**_PAIR, "spins": [1, 0]},
        {**_PAIR, "patterns": []},
        {**_PAIR, "patterns": [[1, 1], [1, 0]]},
        {**_PAIR, "patterns": [[1, 1], [-1, -1]]},
    ],
)
def test_reject_invalid_schedule(engine, spec):
    with pytest.raises(states.Refusal):
        _run(spec, None)
    assert not engine.calls


@pytest.mark.parametrize("method", ["HF", "PBE", "B3LYP", "PBE0"])
def test_vertical_levels_and_projection_use_identical_input(engine, method):
    geometry = [[0.0, 0.0, 0.9], [0.0, 0.0, 1.9]]
    result, events = _run({**_BASE, "method": method, "positions": geometry})
    assert [e["phase"] for e in events] == ["SCF", "Internal stability", "Complete"] * 2
    a, b = result["rows"]
    assert a["energy"] == b["energy"] == -1.0
    assert a["table"].splitlines()[1] == "0,2,-0.6,restricted"
    assert b["table"].splitlines()[-1] == "1,0,-0.0,beta"
    assert b["populations"] == [1.0, 1.0] and b["s2"] == 2
    assert a["populations"] == [0.0, 0.0] and a["s2"] == 0
    assert a["positions"] == b["positions"] == geometry
    assert a["trajectory"] == [] and b["trajectory"] == []
    assert a["stable"] and b["stable"] and engine.projections == 0
    for model, dm in engine.calls:
        assert dm is None
        if method != "HF":
            assert model.xc == method and model.grids.level == 3


def test_exchange_seed_is_site_localized_without_leaking_partner_state(engine):
    result, events = _run({**_PAIR, "stability": False})
    hi, lo = result["rows"]
    assert hi["populations"] == [1, 1] and lo["populations"] == [1, -1]
    assert (hi["multiplicity"], lo["multiplicity"]) == (3, 1)
    assert (hi["pattern"], lo["pattern"]) == ([1, 1], [1, -1])
    assert not hi["table"] and not lo["table"]
    assert hi["stable"] is None and lo["stable"] is None
    assert all(m.method == "UHF" for m, _ in engine.calls)
    assert engine.calls[0][1] is None and engine.calls[1][1] is not None
    assert not any(e["phase"] == "Gradient" for e in events)


def test_reject_ill_conditioned_seed_and_invalid_spin_population(engine):
    mol = engine.build(
        atom=[("H", [0, 0, 0]), ("H", [0, 0, 2])],
        charge=0,
        spin=2,
        unit="Angstrom",
        verbose=0,
        ecp={},
    )
    mf = engine.maker(mol, "UHF")
    with pytest.raises(states.Refusal, match="occupations"):
        states._spin_flip(mf, {**_PAIR, "spins": [1, 2]}, [1, -1])
    with pytest.raises(states.Refusal, match="only once"):
        states._spin_flip(mf, _PAIR, [1, 1])
    mf.get_ovlp = lambda: np.diag([1.0, 0.0])
    with pytest.raises(states.Refusal, match="overlap"):
        states._spin_flip(mf, _PAIR, [1, -1])
    with pytest.raises(states.Refusal, match="populations"):
        states._populations(mf, True)
    mf.mo_energy[1, 0] = np.nan
    with pytest.raises(states.Refusal, match="Orbital"):
        states._table(mf, True)


@pytest.mark.parametrize("status", ["fail", None, False, np.bool_(True)])
def test_stability_unavailable_does_not_pass(engine, status):
    engine.stable = status
    row = _run()[0]["rows"][0]
    assert row["converged"]
    assert row["stable"] is (None if status == "fail" or status is None else bool(status))


@pytest.mark.parametrize("method", ["HF", "PBE"])
def test_relaxation_uses_free_cartesian_gradient_and_accepted_trajectory(engine, method):
    r, e = _run({**_BASE, "method": method, "relax": True, "frozen": [0], "multiplicities": [1]})
    row = r["rows"][0]
    assert row["converged"] and row["fmax"] <= 0.02 and engine.projections
    assert row["positions"][0] == [0.0, 0.0, 0.0]
    assert row["positions"][1][2] == pytest.approx(1.0, abs=0.01)
    assert row["energy"] == pytest.approx(-1.0, abs=1e-5)
    path = row["trajectory"]
    coords = np.array([f["positions"] for f in path])
    assert np.all(np.diff(coords[:, :, 2], axis=0)[:, 0] == 0.0)
    assert np.all(np.linalg.norm(np.diff(coords, axis=0), axis=2) <= 0.2 + 1e-12)
    assert len(path) == len([event for event in e if event["phase"] == "Geometry"])
    assert path[0]["positions"] == _BASE["positions"] and path[0]["fmax"] == pytest.approx(2.0)
    assert path[-1]["positions"] == row["positions"] and path[-1]["energy"] == row["energy"]
    assert all(s["positions"][0] == [0.0, 0.0, 0.0] for s in path)


def test_bounded_cycle_progress_and_stationary_geometry(engine, monkeypatch):
    ticks = iter([0.0, 3.0, 4.0])
    monkeypatch.setattr(states, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    spec = {**_BASE, "relax": True, "multiplicities": [1], "positions": [[0, 0, 0], [0, 0, 1]]}
    r, events = _run(spec)
    row = r["rows"][0]
    assert row["converged"] and len(row["trajectory"]) == 1
    assert [e["phase"] for e in events if e["phase"].startswith("SCF")] == ["SCF", "SCF cycle 1"]
    assert events[1]["energy"] == -1.0


def test_line_search_rejections_never_seed_new_scf(engine, monkeypatch):
    spec = {**_BASE, "relax": True, "multiplicities": [1], "max_steps": 1}
    row = _run(spec)[0]["rows"][0]
    assert not row["converged"] and "force tolerance" in row["error"]
    assert row["energy"] is None and len(row["trajectory"]) == 2

    engine.origins.clear()
    engine.flat = True
    row = _run(spec)[0]["rows"][0]
    assert not row["converged"] and "No valid" in row["error"]
    assert len(row["trajectory"]) == 1
    assert engine.origins == [spec["positions"]] * 12
    engine.flat = False
    engine.constant = True
    row = _run(spec)[0]["rows"][0]
    assert not row["converged"] and "force tolerance" in row["error"]

    engine.origins.clear()
    monkeypatch.setattr(states, "_clear_step", lambda *args: False)
    row = _run(spec)[0]["rows"][0]
    assert not row["converged"] and "No valid" in row["error"] and not engine.origins
    monkeypatch.setattr(engine.optimize.BFGS, "dot", lambda self, gradient: -gradient)
    row = _run(spec)[0]["rows"][0]
    assert not row["converged"] and "downhill" in row["error"]


def test_guard_checks_the_entire_segment_including_the_frozen_atom():
    initial = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    assert not states._clear_step(initial, np.array([[0.0, 0.0, 0.0], [-2.712, 0.0, 0.0]]))
    assert states._clear_step(initial, np.array([[0.0, 0.0, 0.0], [-0.2, 0.0, 0.0]]))


@pytest.mark.integration
def test_real_frozen_hydrogen_does_not_cross_the_other_nucleus():
    backend = pytest.importorskip("pyscf")
    spec = {
        **_BASE,
        "relax": True,
        "multiplicities": [1],
        "frozen": [0],
        "positions": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
    }
    result, _ = _run(spec, backend.__version__)
    row = result["rows"][0]
    assert row["converged"]
    path = np.array([f["positions"] for f in row["trajectory"]])
    assert np.all(path[:, 0] == 0.0) and np.all(path[:, 1, 0] > 0)
    assert np.linalg.norm(np.diff(path, axis=0), axis=2).max() <= 0.2 + 1e-12
    assert row["positions"][1][0] == pytest.approx(0.712, abs=0.002)
    assert row["fmax"] <= 0.02


def test_high_spin_flip_is_invariant_to_occupied_orbital_rotations():
    # One paired orbital, three alpha-only orbitals. The magnetic sites have
    # twice-spin 1 and 2. Reverse only the first magnetic site.
    high = SimpleNamespace(
        mo_occ=np.array([[1, 1, 1, 1], [1, 0, 0, 0]]),
        mol=SimpleNamespace(
            aoslice_by_atom=lambda: np.array([[0, 1, 0, 1], [1, 2, 1, 2], [2, 4, 2, 4]])
        ),
        get_ovlp=lambda: np.eye(4),
        make_rdm1=lambda: np.stack([np.eye(4), np.diag([1.0, 0.0, 0.0, 0.0])]),
    )
    for coefficients in (np.eye(4), np.linalg.qr(np.random.default_rng(42).normal(size=(4, 4)))[0]):
        high.mo_coeff = np.stack((coefficients, np.eye(4)))
        dm = states._spin_flip(high, {"centers": [1, 2], "spins": [1, 2]}, [-1, 1])
        np.testing.assert_allclose(dm[0], np.diag([1, 0, 1, 1]), atol=1e-12)
        np.testing.assert_allclose(dm[1], np.diag([1, 1, 0, 0]), atol=1e-12)


def test_solver_failures_are_safe_and_do_not_promote_a_failed_reference(engine):
    engine.errors = True
    a, b = _run(_PAIR)[0]["rows"]
    assert not a["converged"] and not b["converged"]
    assert "PRIVATE" not in a["error"] and "high-spin" in b["error"]
    engine.errors = False
    engine.converge = False
    assert "SCF" in _run()[0]["rows"][0]["error"]
    engine.converge = True
    engine.gradient = False
    assert "analytic gradient" in _run({**_BASE, "relax": True})[0]["rows"][0]["error"]
    engine.s2 = np.nan
    assert "spin expectation" in _run()[0]["rows"][0]["error"]


@pytest.mark.parametrize("version,error", [("x", ""), ("wrong", "changed")])
def test_standalone_protocol(engine, monkeypatch, capsys, version, error):
    monkeypatch.delenv("CHEMREFINE_DESKTOP_PARENT", raising=False)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"spec": _PAIR, "version": version})))
    runpy.run_path(states.__file__, run_name="__main__")
    data = [json.loads(s) for s in capsys.readouterr().out.splitlines()]
    if error:
        assert data[-1]["event"] == "error" and error in data[-1]["error"]
    else:
        assert data[0]["event"] == "progress" and data[-1]["event"] == "result"
        assert len(data[-1]["result"]["rows"]) == 2


def test_bad_envelope_and_parent_watchdog(monkeypatch, capsys):
    recorded = {}

    class Thread:
        def __init__(self, **kw):
            recorded.update(kw)

        def start(self):
            recorded["started"] = True

    monkeypatch.setattr(states, "threading", SimpleNamespace(Thread=Thread))
    monkeypatch.setenv("CHEMREFINE_DESKTOP_PARENT", "123")
    monkeypatch.setattr(sys, "stdin", io.StringIO("PRIVATE"))
    states.main()
    msg = json.loads(capsys.readouterr().out)
    assert msg["event"] == "error" and "PRIVATE" not in msg["error"]
    assert recorded == {"target": states._watch, "args": (123,), "daemon": True, "started": True}
    polls = iter([123, 456])
    sleeps: list[float] = []
    monkeypatch.setattr(states, "time", SimpleNamespace(sleep=sleeps.append))
    monkeypatch.setattr(
        states, "os", SimpleNamespace(getppid=lambda: next(polls), _exit=sleeps.append)
    )
    states._watch(123)
    assert sleeps == [0.5, 1]


@pytest.mark.parametrize("flag,relax", [(False, False), (True, True)])
def test_no_stability_restarts_when_disabled_or_relaxing(engine, monkeypatch, flag, relax):
    def unstable(self, **kwargs):
        assert flag
        return self.mo_coeff, None, False, None

    monkeypatch.setattr(engine.maker, "stability", unstable)
    result, events = _run(
        {**_BASE, "positions": [[0, 0, 0], [0, 0, 1]], "stability": flag, "relax": relax}
    )
    assert result["max_stability_restarts"] == 0
    assert len(engine.calls) == 2
    assert not any("Following" in event["phase"] for event in events)
    for row in result["rows"]:
        assert row["stable"] is (False if flag else None)
        assert row["restarts"] == 0 and row["initial_energy"] is None


@pytest.mark.parametrize("final", ["lower", "higher", "failed", "limit", "invalid", "unavailable"])
def test_follow_lower_orbitals_only_and_recheck_diagnostics(engine, monkeypatch, final):
    # Restricted singlet. Occupation [2,0] and a unitary column swap must
    # generate density [[0,0],[0,2]], not the original density or coefficients.
    calls: list[object] = []
    checks = []
    swap = np.array([[0.0, 1.0], [1.0, 0.0]])

    def stability(self, **kwargs):
        checks.append(len(calls))
        if final == "unavailable" and len(calls) == 2:
            raise ValueError
        return swap, None, final == "lower" and len(calls) == 2, None

    def density(self, rotated, occ):
        assert rotated is swap and occ is self.mo_occ
        return (rotated * occ) @ rotated.T * (0.5 if final == "invalid" else 1.0)

    def kernel(self, dm0=None):
        calls.append(dm0)
        if len(calls) == 1:
            assert dm0 is None
            return -1.0
        np.testing.assert_allclose(dm0, [[0, 0], [0, 2]])
        if final == "failed":
            raise RuntimeError("PRIVATE")
        self.mo_energy = np.array([-0.85, 0.0])
        return -0.99 if final == "higher" else -1.0 - (len(calls) - 1) * 0.1

    monkeypatch.setattr(engine.maker, "stability", stability)
    monkeypatch.setattr(engine.maker, "make_rdm1", density)
    monkeypatch.setattr(engine.maker, "kernel", kernel)
    result, events = _run({**_BASE, "multiplicities": [1]})
    row = result["rows"][0]
    assert row["converged"] and row["initial_energy"] == -1.0
    assert result["max_stability_restarts"] == 2
    assert row["restarts"] == len(calls) - 1
    assert sum(e["phase"].startswith("Following") for e in events) == row["restarts"]
    assert "PRIVATE" not in row["restart_note"]
    if final == "lower":
        assert checks == [1, 2] and row["stable"] and row["energy"] == -1.1
        assert "-0.85" in row["table"]
    elif final == "limit":
        assert checks == [1, 2, 3] and row["stable"] is False and row["energy"] == -1.2
    elif final == "unavailable":
        assert checks == [1, 2] and row["stable"] is None and row["energy"] == -1.1
    else:
        assert row["restart_note"] and row["stable"] is False and row["energy"] == -1.0
        assert checks == [1] and "-0.85" not in row["table"]


def test_exchange_restarts_preserve_spin_blocks_and_report_collapse(engine, monkeypatch):
    calls: list[object] = []
    old_density = engine.maker.make_rdm1
    rotation = np.stack([np.eye(2), np.eye(2)[::-1]])

    def density(self, rot=None, occ=None):
        if rot is None:
            return old_density(self)
        assert rot is rotation and occ is self.mo_occ
        return (rot * occ[:, None, :]) @ rot.transpose(0, 2, 1)

    def kernel(self, dm0=None):
        calls.append(dm0)
        if len(calls) == 3:
            np.testing.assert_allclose(dm0, [np.diag([1.0, 0.0])] * 2)
            self.mo_occ = np.array([[1, 0], [1, 0]])
            engine.s2 = 0.0
            return -1.2
        return -1.0

    monkeypatch.setattr(engine.maker, "make_rdm1", density)
    monkeypatch.setattr(engine.maker, "kernel", kernel)
    monkeypatch.setattr(
        engine.maker, "stability", lambda *a, **kw: (rotation, None, len(calls) != 2, None)
    )
    engine.s2 = 1.0
    a, b = _run(_PAIR)[0]["rows"]
    assert a["restarts"] == 0 and b["restarts"] == 1
    assert b["stable"] and b["s2"] == 0.0 and b["populations"] == [0.0, 0.0]
    assert b["pattern"] == [1, -1] and b["energy"] == -1.2


def test_reject_changed_spin_even_with_same_total_electrons():
    mf = SimpleNamespace(mol=SimpleNamespace(nelec=(1, 1)), mo_occ=None, get_ovlp=lambda: np.eye(2))
    mf.make_rdm1 = lambda *_: np.stack([np.eye(2), np.zeros((2, 2))])
    with pytest.raises(states.Refusal, match="spin counts"):
        states._rotated_density(mf, None, True)
    mf.make_rdm1 = lambda *_: np.eye(2, dtype=complex)
    with pytest.raises(states.Refusal, match="real density"):
        states._rotated_density(mf, None, False)
