"""Spin-state assignments and exact isotropic model spectra from synthetic evidence."""

from __future__ import annotations

import json
import math
from itertools import combinations

import numpy as np
import pytest

from chemrefine.errors import ConfigError
from chemrefine.gui import spin_analysis as sa
from chemrefine.quantities import HARTREE_TO_EV, HARTREE_TO_KCALMOL

_COORDS = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.2]]


def _states():
    spec = {
        "mode": "states",
        "symbols": ["O", "O"],
        "positions": _COORDS,
        "relax": False,
        "multiplicities": [1, 3],
        "stability": True,
    }
    rows = [
        {
            "multiplicity": mult,
            "converged": True,
            "energy": e,
            "s2": s2,
            "stable": True,
            "pattern": [],
            "positions": _COORDS,
        }
        for mult, e, s2 in [(1, -149.99, 0.0), (3, -150.0, 2.0)]
    ]
    return spec, rows


def _magnetic(spins, js):
    n = len(spins)
    signs = sa.patterns(spins)
    p = [[i, 0.0, 0.0] for i in range(2 * n)]
    spec = {
        "mode": "exchange",
        "spins": spins,
        "centers": list(range(1, 2 * n, 2)),
        "symbols": ["N", "Fe"] * n,
        "positions": p,
        "patterns": signs,
        "relax": False,
        "stability": True,
    }
    rows = []
    for pattern in signs:
        population = [x * y for x, y in zip(spins, pattern, strict=True)]
        pairs = combinations(population, 2)
        energy = -sum(j * a * b for j, (a, b) in zip(js, pairs, strict=True)) / 2
        rows.append(
            {
                "pattern": pattern,
                "multiplicity": 1 + sum(population),
                "converged": True,
                "stable": True,
                "positions": p,
                "energy": -200.0 + energy / sa.HARTREE_TO_CM,
                "s2": sum(population) ** 2 / 4 + sum(spins) / 2,
                "populations": [v for m in population for v in (0.0, m)],
            }
        )
    return spec, rows


def test_vertical_relaxed_and_single_state_outcomes():
    spec, rows = _states()
    out = sa.analyze(spec, rows)
    assert out["candidate"] == 3 and out["status"] == "candidate" and out["complete"]
    assert out["gap_kcal"] == pytest.approx(0.01 * HARTREE_TO_KCALMOL)
    assert "Vertical" in " ".join(out["warnings"])
    first, second = out["ranking"]
    assert (first["row"], first["delta_ev"], second["row"]) == (1, 0, 0)
    assert second["delta_ev"] == pytest.approx(0.01 * HARTREE_TO_EV)
    assert out["exchange"] is None
    spec.update(relax=True, frozen=[0], stability=False)
    rows[0].update(positions=[[0, 0, 0], [0, 0, 1.3]], stable=None)
    out = sa.analyze(spec, rows)
    assert out["candidate"] == 3 and all(
        w in " ".join(out["warnings"]) for w in ["separately", "Frozen", "stability"]
    )
    spec["frozen"] = []
    spec["multiplicities"] = [1]
    one = sa.analyze(spec, rows[:1])
    assert one["status"] == "single" and one["gap_kcal"] is one["candidate"] is None
    json.dumps(one, allow_nan=False)


@pytest.mark.parametrize(
    "patch,status",
    [
        ({"energy": -149.9999}, "unresolved"),
        ({"s2": 0.30}, "unresolved"),
        ({"s2": -1.0}, "unresolved"),
        ({"s2": None}, "unresolved"),
        ({"stable": False}, "unresolved"),
        ({"stable": None}, "unresolved"),
        ({"converged": False}, "incomplete"),
        ({"energy": None}, "incomplete"),
        ({"energy": float("nan")}, "incomplete"),
        ({"energy": True}, "incomplete"),
        ({"positions": [[0, 0, 0], [0, 0, 1.20002]]}, "incomplete"),
        ({"positions": [[0, 0, 0], []]}, "incomplete"),
        ({"positions": []}, "incomplete"),
    ],
)
def test_unqualified_state_never_nominates_another_state(patch, status):
    spec, rows = _states()
    rows[0].update(patch)
    outcome = sa.analyze(spec, rows)
    assert outcome["status"] == status and outcome["candidate"] is None
    if status == "incomplete":
        assert outcome["ranking"][-1]["delta_kcal"] is None
    json.dumps(outcome, allow_nan=False)


def test_invalid_schedules_are_rejected():
    spec, rows = _states()
    for subset in (rows[:0], rows[:1]):
        assert sa.analyze(spec, subset)["status"] == "incomplete"
    wrong: dict
    for wrong in ({"multiplicities": [1, 1]}, {"mode": "bad"}, {"multiplicities": []}):
        with pytest.raises(ConfigError):
            sa.analyze({**spec, **wrong}, rows)
    for bad in ([*rows, rows[0]], rows[::-1], [dict(rows[0], pattern=[1])]):
        with pytest.raises(ConfigError):
            sa.analyze(spec, bad)
    for badspins in ([1], [0, 1], [-1, 2], [7, 1], [True, 1], [6, 6, 6, 6], [1] * 5):
        with pytest.raises(ConfigError):
            sa.patterns(badspins)
    mag, run = _magnetic([1, 2], [-10])
    for bad in (
        {"relax": True},
        {"centers": [1, 1]},
        {"centers": [0, 1, 1]},
        {"centers": [True, 2]},
        {"centers": [1, 4]},
        {"patterns": [[1, 1]]},
    ):
        with pytest.raises(ConfigError):
            sa.analyze({**mag, **bad}, run)


def test_yamaguchi_sign_factor_and_pair_indices():
    assert pytest.approx(219474.631363, abs=1e-5) == sa.HARTREE_TO_CM
    spec, rows = _magnetic([1, 1], [-100.0])
    # A broken-symmetry determinant only 0.8 below HS in S² changes the fitted J.
    rows[1]["s2"] = 1.2
    out = sa.analyze(spec, rows)
    assert out["status"] == "fitted" and out["candidate"] is None
    result = out["exchange"]
    (pair,) = result["pairs"]
    assert result["denominator"] == pytest.approx(0.8)
    assert pair["kind"] == "antiferromagnetic" and (pair["i"], pair["j"]) == (1, 3)
    assert pair["j_cm"] == pytest.approx(-125.0)
    assert pair["j_kcal"] == pytest.approx(-125.0 * HARTREE_TO_KCALMOL / sa.HARTREE_TO_CM)
    assert result["ground_spins"] == [0] and result["gap_cm"] == pytest.approx(250.0)
    assert [r["degeneracy"] for r in result["levels"]] == [1, 3]
    assert result["levels"][1]["delta_kcal"] == pytest.approx(-2 * pair["j_kcal"])
    assert out["ranking"][1]["target_s2"] == 1.0
    json.dumps(out, allow_nan=False)


def test_heterospin_reversal_and_ferromagnetic_spectrum():
    assert sa.patterns([1, 3]) == [[1, 1], [-1, 1]]
    spec, rows = _magnetic([1, 3], [50.0])
    x = sa.analyze(spec, rows)["exchange"]
    assert x["ground_spins"] == [2] and x["gap_cm"] == pytest.approx(200.0)
    assert x["pairs"][0]["kind"] == "ferromagnetic"
    assert [r["multiplicity"] for r in x["levels"]] == [5, 3]


@pytest.mark.parametrize(
    "patch",
    [
        {"populations": []},
        {"populations": [0, 1, 0, 1]},
        {"populations": [0.5, 1, 0, -1]},
        {"s2": 3.0},
        {"populations": [0, 0.05, 0, -0.05]},
        {"populations": [0, 1, 0, float("nan")]},
        {"s2": 2.0},
        {"s2": 1.99},
        {"s2": -0.5},
        {"stable": False},
        {"stable": None},
        {"converged": False},
    ],
)
def test_failed_projection_or_local_collapse_withholds_exchange(patch):
    spec, rows = _magnetic([1, 1], [-100.0])
    rows[1].update(patch)
    out = sa.analyze(spec, rows)
    assert out["status"] in {"unresolved", "incomplete"}
    assert not out["exchange"]["pairs"] and not out["exchange"]["levels"]
    assert out["warnings"]


def test_three_site_frustration_exact_degeneracy():
    spec, rows = _magnetic([1, 1, 1], [-40.0] * 3)
    out = sa.analyze(spec, rows)
    fit = out["exchange"]
    assert fit["rank"] == fit["parameters"] == 4 and fit["rms_cm"] < 1e-7
    assert "Exactly determined" in " ".join(out["warnings"])
    first, second = fit["levels"]
    assert (first["spin"], first["copies"], first["degeneracy"]) == (0.5, 2, 4)
    assert second["spin"] == 1.5 and second["delta_cm"] == pytest.approx(120.0)
    assert fit["gap_cm"] == 0 and fit["ground_spins"] == [0.5]


def test_tied_spin_sectors_and_missing_reference():
    spec, rows = _magnetic([1, 1], [0.0])
    fit = sa.analyze(spec, rows)["exchange"]
    assert fit["ground_spins"] == [0.0, 1.0] and fit["gap_cm"] == 0
    assert fit["pairs"][0]["kind"] == "unresolved"
    partial = sa.analyze(spec, rows[:1])
    assert partial["status"] == "incomplete" and "underdetermined" in partial["warnings"][-1]


def _full_spectrum(spins, js):
    # Independent construction in the full tensor product using Cartesian spin operators.
    def build_axis(site):
        n = spins[site]
        m = np.arange(n + 1) - n / 2
        plus = np.diag(np.sqrt((n / 2 - m[:-1]) * (n / 2 + m[:-1] + 1)), -1)
        for matrix in ((plus + plus.T) / 2, (plus - plus.T) / (2j), np.diag(m)):
            yield np.kron(
                np.eye(math.prod(s + 1 for s in spins[:site])),
                np.kron(matrix, np.eye(math.prod(s + 1 for s in spins[site + 1 :]))),
            )

    ops = [list(build_axis(i)) for i in range(len(spins))]
    h = -2 * sum(
        j * (a @ b)
        for j, (u, v) in zip(js, combinations(ops, 2), strict=True)
        for a, b in zip(u, v, strict=True)
    )
    e = np.linalg.eigvalsh(h)
    return e - e[0]


def test_four_site_fit_matches_independent_matrix_and_detects_non_pairwise_term():
    spins, js = [1, 2, 3, 1], [14.0, -73.0, 4.0, -9.0, 11.0, 25.0]
    spec, rows = _magnetic(spins, js)
    out = sa.analyze(spec, rows)
    fit = out["exchange"]
    assert (fit["rank"], fit["parameters"]) == (7, 7)
    assert [p["j_cm"] for p in fit["pairs"]] == pytest.approx(js)
    assert fit["max_error_cm"] < 1e-7
    expanded = [r["delta_cm"] for r in fit["levels"] for _ in range(r["degeneracy"])]
    np.testing.assert_allclose(expanded, _full_spectrum(spins, js), atol=1e-6, rtol=0)
    for row in rows:
        row["energy"] += math.prod(row["pattern"]) * 40 / sa.HARTREE_TO_CM
    bad = sa.analyze(spec, rows)
    assert bad["status"] == "unresolved" and not bad["exchange"]["pairs"]
    assert bad["exchange"]["max_error_cm"] == pytest.approx(40.0)


def test_low_rank_ill_conditioned_and_solver_failures_are_closed(monkeypatch):
    spec, rows = _magnetic([1, 1, 1], [10.0] * 3)
    for rank, last in [(3, 0.0), (4, 1e-9)]:

        def broken(*args, count=rank, tiny=last, **kwargs):
            return (None, None, count, [1.0, tiny])

        with monkeypatch.context() as case:
            case.setattr(np.linalg, "lstsq", broken)
            assert sa.analyze(spec, rows)["status"] == "unresolved"
    with monkeypatch.context() as case:

        def failed(*args, **kwargs):
            raise np.linalg.LinAlgError

        case.setattr(np.linalg, "eigh", failed)
        assert sa.analyze(spec, rows)["status"] == "unresolved"
    for incorrect in (0.5, 0.0):
        with monkeypatch.context() as case:

            def inaccurate(h, value=incorrect):
                return np.full(len(h), value), np.eye(len(h))

            case.setattr(np.linalg, "eigh", inaccurate)
            with pytest.raises(ConfigError):
                sa.analyze(spec, rows)
