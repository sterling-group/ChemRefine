"""Closed-form benchmarks, scientific guards and desktop export for reaction networks."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest
from catalog_samples import manifest

from chemrefine.catalog import Catalog
from chemrefine.errors import ConfigError
from chemrefine.gui import network
from chemrefine.gui.app import create_app
from chemrefine.quantities import HARTREE_TO_KCALMOL

_T = 298.15
_RT = _T * 8.31446261815324 / 4184
_ORIGIN = "http://127.0.0.1:31405"
_HEADERS = {"Origin": _ORIGIN, "X-ChemRefine-Token": "local"}


def _branch():
    # Identical product energies but unequal barriers. Kinetic shares differ from equilibrium.
    return {
        "title": "Two routes",
        "kind": "gibbs",
        "unit": "kcal",
        "states": [
            {"label": "R", "energy": 0},
            {"label": "A", "energy": -4, "product": True},
            {"label": "B", "energy": -4, "product": True},
        ],
        "links": [
            {"source": 0, "target": 1, "label": "TS 1", "energy": 15},
            {"source": 0, "target": 2, "label": "TS 2", "energy": 15 + _RT * math.log(2)},
        ],
    }


@pytest.mark.parametrize(
    "unit,factor", [("kcal", 1), ("kj", 4.184), ("ha", 1 / HARTREE_TO_KCALMOL)]
)
def test_parallel_eyring_rates_balance_and_renewal(unit, factor):
    model = _branch()
    model["unit"] = unit
    for item in model["states"] + model["links"]:
        item["energy"] = (item["energy"] - 251.4) * factor
    result = network.analyze(model)
    fit = result["kinetics"]
    expected = 1.380649e-23 * _T / 6.62607015e-34 * math.exp(-15 / _RT)
    assert fit["rates"] == pytest.approx([expected, expected / 2])
    assert fit["selectivity"] == pytest.approx([0, 2 / 3, 1 / 3])
    assert result["boltzmann"][1] == result["boltzmann"][2]
    assert fit["residence_s"] == pytest.approx([1 / (1.5 * expected), 0, 0])
    assert [row["control"] for row in fit["steps"]] == pytest.approx([2 / 3, 1 / 3], abs=0.00015)
    assert fit["frequency"] == pytest.approx(1.5 * expected)
    model["reset_seconds"] = 0.1
    cycle = network.analyze(model)["kinetics"]
    assert cycle["frequency"] == pytest.approx(1 / (fit["passage_s"] + 0.1))
    assert cycle["selectivity"] == fit["selectivity"]


def test_reversible_intermediate_revisits_and_detailed_balance():
    model = _branch()
    model["states"][1].update(product=False, energy=-0.8)
    model["links"][0].update(reverse=True, transmission=0.3)
    model["links"][1].update(source=1)
    fit = network.analyze(model)["kinetics"]
    a, b, c = fit["rates"]
    assert a / b == pytest.approx(math.exp(0.8 / _RT))
    assert fit["passage_s"] == pytest.approx(1 / a + 1 / c + b / (a * c))
    assert fit["events"] == pytest.approx([1 + b / c, b / c, 1])
    assert fit["steps"][0]["reverse"]["events"] == pytest.approx(b / c)
    assert fit["selectivity"] == pytest.approx([0, 0, 1])


def test_entropy_and_temperature_sweep_with_standard_states():
    model = _branch()
    model.update(kind="hs", sweep_end=433.15, correction="pressure")
    model["states"][0]["molecules"] = 2
    model["links"][0]["entropy"] = 12
    model["links"][1]["degeneracy"] = 3
    result = network.analyze(model)
    change = _RT * math.log(0.08205736608096 * _T)
    assert result["correction"] == pytest.approx(change)
    assert result["saddles"][0] == pytest.approx(15 - _T * 12 / 4184 - change)
    assert result["saddles"][1] == pytest.approx(15 + _RT * math.log(2 / 3) - change)
    assert len(result["sweep"]) == 21
    assert result["sweep"][0]["selectivity"] == result["kinetics"]["selectivity"]
    assert result["sweep"][-1]["temperature"] == 433.15
    assert result["sweep"][-1]["frequency"] > result["kinetics"]["frequency"]
    model["correction"] = "solution"
    assert network.analyze(model)["correction"] == pytest.approx(-change)


def test_populations_do_not_require_a_rate_model():
    model = _branch()
    model["links"] = []
    model["states"][1]["degeneracy"] = 2
    model["states"][0]["energy"] = 5000
    result = network.analyze(model)
    assert result["kinetics"] is None
    assert result["boltzmann"] == pytest.approx([0, 2 / 3, 1 / 3])
    model["kind"] = "electronic"
    with pytest.raises(ConfigError):
        network.analyze(model)
    model["states"][1]["degeneracy"] = 1
    result = network.analyze(model)
    assert result["kinetics"] is result["boltzmann"] is None


@pytest.mark.parametrize(
    "edits",
    [
        {"temperature": float("nan")},
        {"temperature": 0},
        {"unit": "eV"},
        {"sweep_end": _T},
        {"kind": "zpe", "sweep_end": 400},
        {"pressure_bar": -1},
        {"molarity": 0},
        {"start": 1},
        {"start": 4},
        {"start": True},
        {"extra": "forbidden"},
        {"title": "unsafe\nmultiline"},
    ],
)
def test_input_rejections(edits):
    with pytest.raises(ConfigError):
        network.analyze({**_branch(), **edits})


@pytest.mark.parametrize(
    "edits",
    [
        {"source": 1},
        {"source": 2},
        {"target": 4},
        {"reverse": True},
        {"transmission": 0},
        {"entropy": 12},
        {"degeneracy": 0},
        {"degeneracy": 1.1},
        {"molecules": 2},
    ],
)
def test_step_rejections(edits):
    model = _branch()
    model["links"][0].update(edits)
    with pytest.raises(ConfigError):
        network.analyze(model)


def test_incomplete_or_unstable_networks_keep_the_diagram_and_withhold_rates():
    model = _branch()
    model["links"][0].update(energy=None)
    assert "transition-state" in network.analyze(model)["reason"]
    model["links"][0].update(energy=-1)
    assert "below" in network.analyze(model)["reason"]
    model["links"][0].update(energy=10000)
    assert "numerical" in network.analyze(model)["reason"]
    model["states"][1]["product"] = False
    assert "trapped" in network.analyze(model)["reason"]
    model["links"][0].update(energy=1, reverse=True)
    model["links"][1].update(energy=30)
    assert network.analyze(model)["kinetics"] is None
    model["links"].pop(0)
    assert "cannot be reached" in network.analyze(model)["reason"]


@pytest.fixture
def gui(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    for var in ("MPLCONFIGDIR", "XDG_CACHE_HOME", "XDG_STATE_HOME", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(var, str(tmp_path / var))
    return create_app(token="local", desktop=True, heartbeat=lambda: None).test_client()


def _post(gui, path, payload, status=200):
    r = gui.post(f"/api/network/{path}", json=payload, base_url=_ORIGIN, headers=_HEADERS)
    assert r.status_code == status, r.text[:300]
    assert r.cache_control.no_store
    return r.get_json()


def test_desktop_only_reviewed_reproducible_exports(gui, tmp_path):
    spec = {**_branch(), "sweep_end": 318.15}
    assert (
        gui.post("/api/network/analyze", json={"spec": spec}, base_url=_ORIGIN).status_code == 401
    )
    _post(create_app(token="local").test_client(), "analyze", {"spec": spec}, 400)
    result = _post(gui, "analyze", {"spec": spec})
    folder = tmp_path / "Figures"
    folder.mkdir()
    payload = {"spec": spec, "approval": result["approval"], "confirm": True, "folder": str(folder)}
    _post(gui, "export", {**payload, "confirm": False}, 400)
    _post(gui, "export", {**payload, "spec": {**spec, "title": "Changed"}}, 400)
    assert not list(folder.iterdir())
    saved = _post(gui, "export", payload)
    path = Path(saved["path"])
    assert path.parent == folder
    assert (path / "network.png").read_bytes().startswith(b"\x89PNG")
    assert (path / "network.pdf").read_bytes().startswith(b"%PDF")
    assert "<svg" in (path / "network.svg").read_text()
    assert json.loads((path / "network.json").read_text())["analysis"] == result["view"]
    table = list(csv.DictReader((path / "network.csv").read_text().splitlines()))
    assert float(table[1]["selectivity"]) == pytest.approx(2 / 3)
    sweep = list(csv.DictReader((path / "network.sweep.csv").read_text().splitlines()))
    assert len(sweep) == 3 * 21


@pytest.mark.parametrize("modes", [((1, -212.0),), None, ((1, -212.0), (2, -150.0))])
def test_archive_requires_review_and_rechecks_immutable_evidence(gui, tmp_path, monkeypatch, modes):
    db = Catalog(tmp_path / "archive")
    db.initialize()
    monkeypatch.setattr(network, "default_root", lambda: db.root)
    sample = manifest()
    stage = sample.steps[0]
    rows = tuple(
        stage.observations[0].model_copy(
            update={
                "gibbs_hartree": value,
                "terminated_normally": True,
                "imaginary_freqs": freq,
            }
        )
        for value, freq in ((-76.28, ()), (-76.25, modes), (-76.29, ()))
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
        "title": "Archive",
        "paths": [{"name": "Main", "points": points}],
    }
    model = _post(gui, "import", profile)["model"]
    assert model["links"][0]["energy"] == pytest.approx(0.03 * HARTREE_TO_KCALMOL)
    assert _post(gui, "analyze", {"spec": model})["view"]["kinetics"] is None
    model["reviewed"] = True
    checked = _post(gui, "analyze", {"spec": model})["view"]
    assert bool(checked["kinetics"]) == bool(modes and len(modes) == 1)
    assert checked["archive"]["paths"][0]["points"][1]["index"] == 1
    model["links"][0]["energy"] += 0.1
    _post(gui, "analyze", {"spec": model}, 400)
    _post(gui, "import", {**profile, "reference": "each"}, 400)


def test_edit_restore_and_late_responses_in_the_builder():
    from test_gui_assets import _run_component_in_node

    values = json.loads(
        _run_component_in_node("""
      (async()=>{
        const b=builder();
        b.page='network'; b.desktopMode=true; b.staticMode=false;
        let finish;
        b.api=()=>new Promise(resolve=>{finish=resolve});
        const draft=b.networkDraft();
        const lookup=b.networkOpen();
        b.netUnits('kj');
        const energy=b.net.spec.links[0].energy;
        finish({view:{old:true},approval:'expired'});
        await lookup;
        const stale = !!b.net.view || !!b.net.approval;
        const restored = b.networkRestore({...draft,reviewed:true});
        const pinned = b.networkDraft().reviewed;
        const invalid = b.networkRestore({...draft,start:100});
        window.confirm=()=>true;
        b.netSelect('state',1);
        b.netDelete();
        console.log(JSON.stringify({stale,energy,restored,pinned,invalid,
            states:b.net.spec.states.length,links:b.net.spec.links.length}));
        b.networkRestore(draft);
      })().catch(e=>{console.error(e);process.exitCode=1;});
    """)
    )
    assert values == {
        "stale": False,
        "energy": pytest.approx(9 * 4.184),
        "restored": True,
        "pinned": False,
        "invalid": False,
        "states": 3,
        "links": 0,
    }
