"""Closed forms and eligibility gates for trajectory and thermochemistry analyses."""

from __future__ import annotations

import math

import numpy as np
import pytest
from catalog_samples import manifest

from chemrefine.catalog import Catalog
from chemrefine.errors import ConfigError
from chemrefine.gui import dynamics, network
from chemrefine.gui import dynamics_thermo as thermo
from chemrefine.gui.app import create_app

_ORIGIN = "http://127.0.0.1:41314"
_HEADERS = {"Origin": _ORIGIN, "X-ChemRefine-Token": "local"}
_T = 300.0
_RT = 8.31446261815324e-3 * _T
_PREFIX = 1.380649e-23 * _T / 6.62607015e-34
_COMMON = {
    "temperature": _T,
    "temperature_end": 350,
    "pressure": 1,
    "pressure_end": 4,
    "selected": 1,
    "order": 0,
    "seconds": 1,
    "kie": 1,
    "sigma": 0,
}
_SIMPLE = {"species": "A | 1 | 1 | -\nB | 0 | 1 | product", "steps": "A -> B | 75 | -"}
_BRANCH = {
    "species": "A | 1 | 1 | -\nP | 0 | 1 | product\nQ | 0 | 1 | product",
    "steps": "A -> P | 75 | -\nA -> Q | 75 | -",
}


def _run(inputs, **options):
    return dynamics.evolve(dynamics.Experiment.model_validate({**_COMMON, **inputs, **options}))


def test_first_order_trajectory_and_isotope_ratio():
    data = _run(_SIMPLE, kie=3)
    assert data["solver"] == "matrix exponential" and len(data["times"]) == 81
    k = _PREFIX * math.exp(-75 / _RT)
    assert data["rates"][0]["light"] == pytest.approx(k)
    for i, t in enumerate(data["times"]):
        light = math.exp(-t * k)
        assert data["light"][i] == pytest.approx([light, 1 - light])
        assert data["heavy"][i][0] == pytest.approx(math.exp(-t * k / 3))
    assert data["ratio"] == pytest.approx((1 - math.exp(-k)) / (1 - math.exp(-k / 3)))
    assert data["ratio"] < 3 and data["intervals"] == []


def test_bimolecular_consumption_exact_second_order():
    data = _run({"species": "A | 0.5 | 1 | -\nD | 0 | 2 | product", "steps": "2 A -> D | 75 | -"})
    assert data["solver"] == "BDF" and data["rates"][0]["molecularity"] == 2
    k = _PREFIX * math.exp(-75 / _RT)
    for i, t in enumerate(data["times"]):
        a = 0.5 / (1 + k * t)
        assert data["light"][i] == pytest.approx([a, (0.5 - a) / 2], abs=1e-7)
    assert data["balance_error"] < 1e-8


def test_competing_paths_pressure_map_and_reproducible_uncertainty():
    result = _run(_BRANCH, order=1, kie=2, sigma=1.5)
    assert result["grid"][0]["fractions"] == pytest.approx([0.5, 0.5])
    assert result["grid"][-1]["fractions"] == pytest.approx([0.8, 0.2])
    assert result["grid"][-1]["heavy"] == pytest.approx([2 / 3, 1 / 3])
    assert result["grid"][0]["lower"][0] == pytest.approx(1 / (1 + math.exp(-1.5 / _RT)))
    assert result["grid"][0]["higher"][0] < 0.5
    assert result["samples"] == 32
    assert result["intervals"] == _run(_BRANCH, order=1, kie=2, sigma=1.5)["intervals"]
    assert all(a <= b <= c for a, b, c in result["intervals"])


def test_reversible_barrier_shift_preserves_rate_ratio():
    data = _run(
        {
            "species": "A | 1 | 1 | -\nB | 0 | 1 | -\nP | 0 | 1 | product",
            "steps": "A -> B | 65 | 75\nB -> P | 75 | -",
        },
        order=2,
        kie=4,
        pressure=2,
    )
    a, b, _ = data["rates"]
    for kind in ("light", "heavy"):
        assert a[kind] / b[kind] == pytest.approx(math.exp(10 / _RT))
    assert b["reverse"] and a["heavy"] == pytest.approx(_PREFIX * math.exp(-65 / _RT))


def test_unresolved_product_fraction_is_not_zero_selectivity():
    data = _run({**_SIMPLE, "steps": "A -> B | 300 | -"})
    assert data["fractions"] is None and data["ratio"] is None
    assert all(v["fractions"] is None and v["reason"] for v in data["grid"])


def _model():
    return {
        "title": "Network",
        "kind": "gibbs",
        "unit": "kj",
        "temperature": _T,
        "states": [{"label": "R", "energy": 0}, {"label": "P", "energy": -1, "product": True}],
        "links": [{"source": 0, "target": 1, "label": "TS", "energy": 75}],
    }


def test_network_snapshot_reuses_eyring_gates_and_units():
    model = _model()
    data = _run({"network": model}, start_molar=2)
    assert data["initial"] == [2, 0]
    assert data["rates"][0]["light"] == pytest.approx(
        network.analyze(model)["kinetics"]["rates"][0]
    )
    model["kind"] = "electronic"
    with pytest.raises(ConfigError, match="Gibbs"):
        _run({"network": model})
    model["kind"] = "gibbs"
    model["links"][0]["energy"] = None
    with pytest.raises(ConfigError, match="transition-state"):
        _run({"network": model})


@pytest.mark.parametrize(
    "alter",
    [
        {"species": "A | 1 | 1 | -\nA | 0 | 1 | product"},
        {"species": "A | 1 | 1 | -\nB | 0 | 1 | -"},
        {"steps": "2 A -> B | 75 | -"},
        {"steps": "A -> B | 75 | 74"},
        {"steps": "C -> B | 75 | -"},
        {"steps": "A -> B | nan | -"},
        {"steps": "A -> B | -0.01 | -"},
        {"steps": "A -> B | 1 | -"},
        {"species": "A | 1 | 1 | -\nB | 0 | 1 | product\nC | 0 | 1 | -"},
        {"selected": 2},
        {"pressure_end": 1},
        {"network": _model()},
    ],
)
def test_reject_invalid_or_unresolved_model(alter):
    with pytest.raises(ConfigError):
        _run({**_SIMPLE, **alter})


def test_span_wraparound_and_all_terms():
    result = thermo.span(thermo.Cycle(temperature=_T, delta=-10, text="A | 0 | 40\nB | -20 | 1"))
    assert result["terms"] == [[40, 50], [1, 21]]
    assert result["tdts"] == 0 and result["tdi"] == 1 and result["span"] == 50
    for name in ("ts_share", "i_share"):
        assert sum(r[name] for r in result["states"]) == pytest.approx(1)
    expected = _PREFIX * (1 - math.exp(-10 / _RT)) / sum(math.exp(x / _RT) for x in [40, 50, 1, 21])
    assert result["tof"] == pytest.approx(expected)
    with pytest.raises(ConfigError):
        thermo.span(thermo.Cycle(temperature=_T, delta=-10, text="A | 0 | 2\nB | 3 | 5"))


def test_span_single_step_reduces_to_forward_minus_reverse():
    result = thermo.span(thermo.Cycle(temperature=_T, delta=-4, text="A | 1 | 76"))
    assert result["tof"] == pytest.approx(_PREFIX * (math.exp(-75 / _RT) - math.exp(-79 / _RT)))


def test_vibration_cutoff_half_weight_and_high_frequency():
    v = thermo.vibrations([100], _T, 100)
    h = 6.62607015e-34
    inertia = h / (8 * math.pi**2 * 29979245800 * 100)
    reduced = 1 / (1 / inertia + 1e44)
    free = (
        8.31446261815324 * 0.5 * (1 + math.log(8 * math.pi**3 * reduced * 1.380649e-23 * _T / h**2))
    )
    assert v["s_q"] == pytest.approx((v["s_ho"] + free) / 2)
    assert v["zpe"] == pytest.approx(0.598132828)
    assert v["g_q"] == pytest.approx(v["zpe"] + v["thermal"] - _T * v["s_q"] / 1000)
    high = thermo.vibrations([3000], _T, 10)
    assert high["g_q"] == pytest.approx(high["g_ho"], abs=1e-6)


def test_ensemble_degeneracy_reference_and_low_mode_handling():
    plan = thermo.Ensemble(
        temperature=_T, cutoff=100, text="A | -2000000 | 1 | 3 200\nB | -2000000 | 3 | 3 200"
    )
    data = thermo.ensemble(plan)
    assert data["lowering"] == pytest.approx(-_RT * math.log(4))
    assert [r["weight"] for r in data["rows"]] == pytest.approx([0.25, 0.75])
    assert data["rows"][0]["low"] == 1 and np.isfinite(data["g"])
    for invalid in ["A | 0 | 1 | -45 300", "A | 0 | 0 | 4", "A | 0 | 1 | 50\nB | 0 | 1 | 10 20"]:
        with pytest.raises(ConfigError):
            thermo.ensemble(plan.model_copy(update={"text": invalid}))


def test_isotope_factor_and_ts_mode_count():
    text = "400 700 900 | -600 540 750"
    plan = thermo.Isotopes(
        temperature=_T, cutoff=100, light=text, heavy=text, correction=_RT * math.log(2)
    )
    assert thermo.isotope(plan)["kie"] == pytest.approx(2)
    for invalid in ["200 400 | 200 300", "100 500 | -400 -600", "100 300 | -100", "10 | -10"]:
        with pytest.raises(ConfigError):
            thermo.isotope(plan.model_copy(update={"heavy": invalid}))


def _post(client, action, body, status=200, headers=None):
    response = client.post(
        "/api/dynamics/" + action,
        json=body,
        base_url=_ORIGIN,
        headers=_HEADERS if headers is None else headers,
    )
    assert response.status_code == status, response.text[:120]
    assert response.cache_control.no_store
    return response.get_json()


def test_authenticated_analysis_rejects_browser_data():
    client = create_app(token="local", desktop=True).test_client()
    inputs = {**_COMMON, **_SIMPLE}
    _post(client, "batch", inputs, 401, {})
    _post(client, "batch", inputs, 400, {**_HEADERS, "Origin": "http://example.org"})
    _post(create_app(token="local").test_client(), "batch", inputs, 400)
    _post(client, "batch", {**inputs, "rates": [1]}, 400)
    _post(client, "batch", {**inputs, "selected": True}, 400)
    assert len(_post(client, "batch", inputs)["digest"]) == 64
    assert (
        _post(client, "span", {"temperature": _T, "text": "A | 2 | 10", "delta": -1})["span"] == 8
    )
    a = {"temperature": _T, "cutoff": 100}
    assert _post(client, "ensemble", {**a, "text": "A | 2 | 1 | 10 44"})["rows"][0]["weight"] == 1
    assert _post(client, "isotope", {**a, "light": "500 | -33", "heavy": "500 | -33"})["kie"] == 1


def test_complete_default_batch_round_trip(monkeypatch):
    client = create_app(token="local", desktop=True).test_client()
    example = {
        **_COMMON,
        "network": None,
        "steps": "A + B -> I | 65 | 75\nI -> P | 70 | -\nI -> Q | 72 | -",
        "species": "A | 0.50 | 1 | -\nB | 0.50 | 1 | -\nI | 0 | 2 | -\n"
        "P | 0 | 2 | product\nQ | 0 | 2 | product",
        "start_molar": 1,
        "temperature_end": 365,
        "pressure_end": 6,
        "selected": 2,
        "order": 1,
        "kie": 2.5,
        "sigma": 1.5,
    }
    result = _post(client, "batch", example)
    assert result["solver"] == "BDF" and len(result["times"]) == 81
    assert result["ratio"] == pytest.approx(1.06839259, rel=1e-5)
    assert result["balance_error"] < 1e-8 and result["samples"] == 32
    assert len(result["grid"]) == 25 and all(row["fractions"] for row in result["grid"])
    assert "temperature" in _post(client, "batch", {**example, "temperature": None}, 400)["error"]

    def refused(_):
        raise FloatingPointError

    monkeypatch.setattr(dynamics, "evolve", refused)
    assert "numerical limit" in _post(client, "batch", example, 400)["error"]


def test_archived_network_rechecks_review_and_immutable_source(tmp_path, monkeypatch):
    db = Catalog(tmp_path / "archive")
    db.initialize()
    monkeypatch.setattr(network, "default_root", lambda: db.root)
    sample = manifest()
    stage = sample.steps[0]
    rows = tuple(
        stage.observations[0].model_copy(
            update={"gibbs_hartree": energy, "terminated_normally": True, "imaginary_freqs": modes}
        )
        for energy, modes in ((-76.28, ()), (-76.25, ((1, -320.0),)), (-76.29, ()))
    )
    run = sample.model_copy(
        update={"steps": (stage.model_copy(update={"observations": rows, "algorithm": "HF"}),)}
    )
    db.ingest(run)
    points = [
        {"revision": run.revision, "step": 1, "index": i, "role": role, "label": role}
        for i, role in enumerate(("reactant", "ts", "product"))
    ]
    profile = {
        "kind": "reaction",
        "field": "gibbs_hartree",
        "unit": "kcal",
        "reference": "first",
        "title": "Archived trial",
        "paths": [{"name": "Main", "points": points}],
    }
    client = create_app(token="local", desktop=True).test_client()
    raw = client.post("/api/network/import", json=profile, base_url=_ORIGIN, headers=_HEADERS)
    assert raw.status_code == 200
    model = raw.get_json()["model"]
    _post(client, "batch", {**_COMMON, "network": model}, 400)
    model["reviewed"] = True
    checked = _post(client, "batch", {**_COMMON, "network": model})
    assert checked["rates"][0]["light"] > 0
    model["links"][0]["energy"] += 0.2
    _post(client, "batch", {**_COMMON, "network": model}, 400)


def test_guarded_tables_invalid_species_or_molecules():
    for changes in [
        {"steps": "A -> B | 75"},
        {"steps": "3 A + A -> B | 75 | -"},
        {"species": "A | 1 | 1 | -\nB | 0 | 1 | bogus"},
        {
            "species": "A | 1 | 1 | -\nB | 0 | 1 | product\nC | 0 | 1 | -",
            "steps": "C -> B | 60 | -",
        },
    ]:
        with pytest.raises(ConfigError):
            _run({**_SIMPLE, **changes})
    with pytest.raises(ConfigError, match="unique"):
        thermo.span(thermo.Cycle(temperature=_T, delta=-1, text="A | 2 | 35\nA | 2 | 20"))


def test_pressure_model_and_ineligible_temperature_cells():
    model = _model()
    model.update(correction="pressure", kind="hs")
    model["links"][0].update(energy=500, entropy=600)
    data = _run({"network": model}, temperature_end=1000)
    assert "below" in data["grid"][-1]["reason"]
    assert data["grid"][-1]["fractions"] is None
    with pytest.raises(ConfigError, match="order"):
        _run({"network": model}, order=1)
    model["states"].append({"label": "B", "energy": -1})
    model["links"][0].update(target=2, reverse=True, energy=65, entropy=0)
    model["links"].append({"source": 2, "target": 1, "label": "Exit", "energy": 71})
    data = _run({"network": model})
    assert [v["reverse"] for v in data["rates"]] == [False, True, False]


def test_negative_barrier_draws_are_discarded():
    result = _run({**_SIMPLE, "steps": "A -> B | 2 | -"}, seconds=1e-9, sigma=10)
    assert 16 <= result["samples"] < 32
    assert "excluded" in result["warnings"][-1]
    assert "lower" not in result["grid"][0]
    with pytest.raises(ConfigError, match="negative barriers"):
        _run({**_BRANCH, "steps": "A -> P | 0 | -\nA -> Q | 0 | -"}, seconds=1e-9, sigma=10)


def test_solver_failure_and_timeouts_never_return_bad_concentrations(monkeypatch):
    from types import SimpleNamespace

    plan = dynamics.Experiment.model_validate(
        {**_COMMON, "species": "A | 1 | 1 | -\nP | 0 | 2 | product", "steps": "2 A -> P | 75 | -"}
    )
    batch = dynamics._Batch(dynamics._manual(plan))

    def calculate():
        return batch.solve(np.array([1.0]), np.array([1.0]))

    batch.deadline = -1
    with pytest.raises(ConfigError, match="budget"):
        calculate()
    batch.deadline = float("inf")

    def delayed(fn, span, initial, **opts):
        batch.deadline = -1
        fn(0, initial)

    monkeypatch.setattr(dynamics, "solve_ivp", delayed)
    with pytest.raises(ConfigError, match="solver exceeded"):
        calculate()
    batch.deadline = float("inf")

    def refused(*args, **kwargs):
        return SimpleNamespace(success=False)

    monkeypatch.setattr(dynamics, "solve_ivp", refused)
    with pytest.raises(ConfigError, match="integration failed"):
        calculate()

    def bad_output(*args, **kwargs):
        return SimpleNamespace(success=True, t=[1], y=np.array([[0.0], [1.0]]))

    monkeypatch.setattr(dynamics, "solve_ivp", bad_output)
    with pytest.raises(ConfigError, match="conservation"):
        calculate()


def test_concurrent_analysis_is_bounded():
    client = create_app(token="local", desktop=True).test_client()
    with dynamics._SLOT:
        _post(client, "batch", {**_COMMON, **_SIMPLE}, 400)
