"""Exact direct-channel limits and fail-closed catalog reassignment in Discovery."""

from __future__ import annotations

import math

import pytest
from catalog_samples import manifest

from chemrefine.catalog import Catalog
from chemrefine.catalog_models import SourceFrame, digest
from chemrefine.errors import ConfigError
from chemrefine.gui import barriers, discovery
from chemrefine.gui.app import create_app
from chemrefine.quantities import HARTREE_TO_KJMOL, MOLAR_GAS_CONSTANT
from chemrefine.scientific.sampling import Sampling

_SITE = "http://127.0.0.1:45001"
_HEADERS = {"Origin": _SITE, "X-ChemRefine-Token": "session"}


def _run():
    """Create five synthetic, fully attributed observations without running a solver."""
    sample = manifest()
    stage = sample.steps[0]
    seed = stage.observations[0]
    frame = SourceFrame(
        structure_id="0",
        source_digest=digest("frame"),
        source_index=0,
        atom_ids=("1", "2", "3"),
        symbols=("Ni", "H", "H"),
        positions_angstrom=seed.positions_angstrom,
    )
    rows = []
    rt = MOLAR_GAS_CONSTANT * 300 / 1000
    for i, (g, e) in enumerate(
        ((0, 0), (55, 54), (-12, -9), (55 + rt * math.log(2), 50), (-4, -3))
    ):
        modes = ((6, -240.0),) if i in [1, 3] else ()
        rows.append(
            seed.model_copy(
                update={
                    "atom_ids": frame.atom_ids,
                    "source_rows": (0, 1, 2),
                    "symbols": frame.symbols,
                    "evaluation_id": digest(["evaluation", i]),
                    "output_sha256": digest(["output", i]),
                    "xyz_sha256": digest(["xyz", i]),
                    "positions_angstrom": (
                        (0.0, 0.0, 0.0),
                        (1.0 + i / 10, 0.0, 0.0),
                        (-0.5, 1.0, 0.0),
                    ),
                    "gibbs_hartree": -100.0 + g / HARTREE_TO_KJMOL,
                    "energy_hartree": -100.05 + e / HARTREE_TO_KJMOL,
                    "terminated_normally": True,
                    "imaginary_freqs": modes,
                    "frequencies": (modes or ((6, 300.0),)) + ((7, 501.0), (8, 600.0)),
                }
            )
        )
    stage = stage.model_copy(
        update={
            "observations": tuple(rows),
            "algorithm": "HF",
            "basis": "basis",
            "operation": "freq",
        }
    )
    return sample.model_copy(
        update={"evidence": "scientific", "frames": (frame,), "steps": (stage,)}
    )


def _spec(run):
    points = []
    conditions = []
    for index, role in enumerate(("reactant", "ts", "product", "ts", "product")):
        key = {"revision": run.revision, "step": 1, "index": index}
        points.append({**key, "label": role + str(index), "role": role})
        conditions.append(
            {
                **key,
                "temperature": 300.0,
                "solvent": "gas phase",
                "standard": "1 atm",
                "settings": "HF basis, RRHO",
                "citation": f"record {index}",
                "bound": 1.0,
            }
        )
    profile = {
        "kind": "reaction",
        "field": "gibbs_hartree",
        "unit": "kcal",
        "reference": "first",
        "title": "Offline two-path test",
        "paths": [
            {"name": "A", "points": points[:3]},
            {"name": "B", "points": [points[0], *points[3:]]},
        ],
    }
    return {"profile": profile, "conditions": conditions, "checked": True}


def _candidate(metal="Ni", spin="1"):
    data = {"metal": metal, "ligand": "ligand", "group": "keep", "spin": spin}
    return {**data, "id": discovery.identifier(data)}


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    for key in ("HOME", "CHEMREFINE_HOME", "MPLCONFIGDIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(key, str(tmp_path))
    db = Catalog(tmp_path / "archive")
    db.initialize()
    run = _run()
    db.ingest(run)
    monkeypatch.setattr(barriers, "default_root", lambda: db.root)
    client = create_app(token="session", desktop=True, heartbeat=lambda: None).test_client()
    return client, _spec(run)


def _post(client, action, data, status=200):
    r = client.post("/api/barriers/" + action, headers=_HEADERS, base_url=_SITE, json=data)
    assert r.status_code == status, r.text[:400]
    assert r.cache_control.no_store
    return r.get_json()


def _analyze(run, spec):
    return barriers.analyze(barriers.Comparison.model_validate(spec), lambda _: run)


def test_reread_exact_archive_on_candidate_assignment(prepared):
    client, spec = prepared
    review = _post(client, "review", spec)
    result = review["report"]
    a, b = result["channels"]
    assert a["barrier"] == pytest.approx(55)
    assert a["barrier_bound"] == 2
    assert b["delta"] == pytest.approx(MOLAR_GAS_CONSTANT * 300 * math.log(2) / 1000)
    assert a["selectivity"] == pytest.approx(200 / 3)
    assert b["selectivity"] == pytest.approx(100 / 3)
    assert sum(c["selectivity"] for c in (a, b)) == pytest.approx(100)
    rt = MOLAR_GAS_CONSTANT * 300 / 1000
    assert a["selectivity_range"] == pytest.approx(
        [100 / (1 + 0.5 * math.exp(v / rt)) for v in [2, -2]]
    )
    assert "reverse" in " ".join(result["warnings"])
    assert "cannot be ranked" in " ".join(result["warnings"])
    payload = {
        "spec": spec,
        "candidate": _candidate(),
        "selected": 0,
        "approval": review["approval"],
        "confirm": True,
    }
    record = _post(client, "assign", payload)
    assert record["barrier"] == a["barrier"] and record["selectivity"] == a["selectivity"]
    assert len(record["source"]) < 180 and result["digest"] in record["source"]
    assert result["observations"][0]["revision"][:16] in record["source"]
    _post(client, "assign", dict(payload, confirm=False), 400)
    _post(client, "assign", dict(payload, candidate=_candidate("Pt")), 400)
    _post(client, "assign", dict(payload, candidate=_candidate(spin="3")), 400)
    _post(client, "assign", dict(payload, selected=2), 400)
    _post(client, "review", dict(spec, barrier=12), 400)
    for state in spec["conditions"]:
        state["temperature"] = 330
    _post(client, "assign", payload, 400)


def test_demo_lacks_assignment_authority_and_rejects_imports(prepared):
    client, _ = prepared
    demo = _post(client, "example", {})
    assert demo["report"]["example"] and "approval" not in demo
    assert demo["report"]["channels"][0]["barrier"] == 60
    _post(client, "example", {"value": 99}, 400)
    _post(client, "assign", demo, 400)


def test_single_path_and_common_reactant_uncertainty():
    run = _run()
    spec = _spec(run)
    spec["conditions"][0]["bound"] = None
    result = _analyze(run, spec)
    assert result["channels"][0]["barrier_bound"] is None
    assert result["channels"][0]["selectivity_range"]
    spec["conditions"][1]["bound"] = None
    assert _analyze(run, spec)["channels"][0]["selectivity_range"] is None
    spec["profile"]["paths"] = spec["profile"]["paths"][:1]
    spec["profile"]["paths"][0]["points"].pop()
    spec["conditions"] = spec["conditions"][:2]
    assert _analyze(run, spec)["channels"][0]["selectivity"] is None


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s["profile"].update(field="energy_hartree"),
        lambda s: s["profile"].update(reference="each"),
        lambda s: s.update(checked=False),
        lambda s: s["conditions"].pop(),
        lambda s: s["conditions"][1].update(temperature=310.0),
        lambda s: s["conditions"][1].update(solvent="water"),
        lambda s: s["conditions"][1].update(standard="1 M"),
        lambda s: s["conditions"][1].update(settings="different basis"),
        lambda s: s["profile"]["paths"][0]["points"].pop(),
        lambda s: s["profile"]["paths"][1]["points"].__setitem__(
            0, dict(s["profile"]["paths"][1]["points"][0], index=2)
        ),
        lambda s: s["profile"]["paths"][1]["points"][1].update(index=1),
        lambda s: s["profile"]["paths"][1]["points"][2].update(index=2),
    ],
)
def test_incompatible_profile_or_conditions(change):
    run = _run()
    spec = _spec(run)
    change(spec)
    with pytest.raises(ConfigError):
        _analyze(run, spec)


def test_reject_unknown_condition(prepared):
    client, spec = prepared
    spec["conditions"][0]["citation"] = "unknown"
    _post(client, "review", spec, 400)


@pytest.mark.parametrize(
    "change",
    [
        {"terminated_normally": None},
        {"gibbs_hartree": None},
        {"frequencies": None},
        {"frequencies": ((6, -240.0), (7, 0.0), (8, 0.0))},
        {"frequencies": ((6, -240.0), (7, 600.0))},
        {"imaginary_freqs": ()},
        {"gibbs_hartree": -101.0},
        {"evaluation_id": digest(["evaluation", 0])},
        {"sampling": Sampling(input_id="0", evidence_sha256=digest("data"), gibbs_hartree=-2.0)},
    ],
)
def test_reject_missing_or_contradictory_observations(change):
    run = _run()
    step = run.steps[0]
    rows = list(step.observations)
    rows[1] = rows[1].model_copy(update=change)
    edited = run.model_copy(
        update={"steps": (step.model_copy(update={"observations": tuple(rows)}),)}
    )
    with pytest.raises(ConfigError):
        _analyze(edited, _spec(edited))


def test_reject_periodic_cache_and_high_product():
    run = _run()
    step = run.steps[0]
    with pytest.raises(ConfigError):
        cache = run.model_copy(update={"evidence": "cache"})
        _analyze(cache, _spec(cache))
    with pytest.raises(ConfigError):
        periodic = tuple(
            r.model_copy(
                update={"cell_angstrom": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))}
            )
            for r in step.observations
        )
        modified = run.model_copy(
            update={"steps": (step.model_copy(update={"observations": periodic}),)}
        )
        _analyze(modified, _spec(modified))
    with pytest.raises(ConfigError):
        rows = list(step.observations)
        rows[2] = rows[2].model_copy(update={"gibbs_hartree": -99.9})
        modified = run.model_copy(
            update={"steps": (step.model_copy(update={"observations": tuple(rows)}),)}
        )
        _analyze(modified, _spec(modified))


def test_mixed_steps_require_review_and_keep_caveats():
    run = _run()
    stage = run.steps[0]
    rows = list(stage.observations)
    rows[1] = rows[1].model_copy(update={"energy_hartree": -101.0})
    first = stage.model_copy(update={"observations": tuple(rows), "basis": None})
    second = first.model_copy(update={"number": 2, "fingerprint": "a" * 16})
    run = run.model_copy(update={"steps": (first, second)})
    spec = _spec(run)
    spec["profile"]["paths"][0]["points"][1]["step"] = 2
    spec["conditions"][1]["step"] = 2
    with pytest.raises(ConfigError):
        _analyze(run, spec)
    spec["profile"]["reviewed_steps"] = True
    warnings = " ".join(_analyze(run, spec)["warnings"])
    assert (
        "fingerprint" in warnings and "Incomplete method" in warnings and "nonpositive" in warnings
    )
