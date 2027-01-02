"""Quantitative checks for candidate design, external references and paired regressions."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_study_desk import change, post, project

from chemrefine.errors import ConfigError
from chemrefine.gui import consult, discovery, evidence_checks
from chemrefine.gui.app import create_app


@pytest.fixture
def desktop(tmp_path, monkeypatch):
    for var in ("HOME", "XDG_STATE_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(var, str(tmp_path))
    return create_app(token="test", desktop=True).test_client()


def design(**changes):
    return {"metal": "Ni,Pd,Pt", "ligand": "dppe,dmpe", "group": "keep", "spin": "1", **changes}


def measured():
    table = discovery.design(design())["csv"]
    matrix = list(csv.reader(io.StringIO(table)))
    for i, values in enumerate([(77, 80), (78, 80), (78, 81), (80, 79)]):
        matrix[i + 1][-3:] = [*map(str, values), "Measured"]
    output = io.StringIO()
    csv.writer(output).writerows(matrix)
    return output.getvalue()


def test_large_categorical_design_has_stable_ids_without_inventing_energies(desktop):
    params = design(
        metal="Ni,Pd,Pt,Ru,Rh",
        ligand=",".join("L" + str(i) for i in range(20)),
        group=",".join("R" + str(i) for i in range(10)),
    )
    a = post(desktop, "discovery", params)
    b = post(desktop, "discovery", {**params, "metal": "Pd,Ni,Pt,Ru,Rh"})
    ids = {x["id"] for x in a["rows"]}
    assert len(ids) == 1000
    assert ids == {x["id"] for x in b["rows"]}
    assert [x["rank"] for x in a["rows"] if "rank" in x] == list(range(1, 9))
    assert not a["fitted"] and all(x["mean"] is None for x in a["rows"])
    assert a["csv"] == discovery.design({**params, "observations": a["csv"]})["csv"]


@pytest.mark.parametrize("mode", ["uncertainty", "improvement"])
@pytest.mark.parametrize("target", ["barrier", "selectivity"])
def test_ranks_are_out_of_sample_and_front_is_observed(mode, target):
    x = design(observations=measured(), acquisition=mode, target=target)
    result = discovery.design(x)
    assert result == discovery.design(x) and result["training"] == 4 and result["front"] == 2
    new = [r for r in result["rows"] if r["mean"] is not None]
    assert len(new) == 2 and new[0]["score"] >= new[1]["score"] >= 0
    assert all(r["sigma"] > 0 and r[target] is None and not r["pareto"] for r in new)
    assert {(r["barrier"], r["selectivity"]) for r in result["rows"] if r["pareto"]} == {
        (77, 80),
        (78, 81),
    }


@pytest.mark.parametrize(
    "change",
    [
        {"metal": "Ni,Ni"},
        {"spin": "0"},
        {"group": "=formula"},
        {"noise": 0},
        {"observations": "wrong columns"},
        {"observations": measured().replace("Measured", "")},
        {"observations": measured().replace("Measured", "=untrusted")},
        {"observations": measured().replace(",77,", ",NaN,")},
        {"observations": measured().replace(",77,", ",1300,")},
        {"observations": measured().replace("Ni", "Zn")},
        {"observations": measured() + measured().splitlines()[1]},
    ],
)
def test_unsafe_ambiguous_or_untraceable_data_is_refused(change):
    with pytest.raises(ConfigError):
        discovery.design(design(**change))


def evidence():
    return {
        "csv": """case,method,version,quantity,unit,value,reference,source,converged,s2,multiplicity
A,HF,b1,gap,eV,3,4,paper,yes,0,1
A,HF,b2,gap,eV,6,4,paper,yes,0,1
B,HF,b1,gap,eV,6,5,paper,yes,0,1
B,HF,b2,gap,eV,6,5,paper,yes,0,1
C,HF,b1,gap,eV,6,7,paper,unknown,,
C,HF,b2,gap,eV,6,7,paper,yes,1,1
""",
        "baseline": "b1",
        "tolerance": 0.5,
    }


def test_paired_error_bootstrap_and_spin_filter(desktop):
    result = post(desktop, "audit", evidence())
    assert result == post(desktop, "audit", evidence())
    group = result["summary"][0]["paired"]
    assert (result["cases"], result["paired"]) == (3, 2)
    assert (group["mae"], group["rmse"], group["bias"]) == (1, 1, 0)
    assert group["intervals"]["bias"] == [-1.0, 1.0]
    assert result["rows"][-1]["issues"] == ["Check spin expectation"]
    assert [d["regression"] for d in result["drift"]] == [True, False]
    assert post(desktop, "audit", {"example": True})["rows"][0]["error"] == pytest.approx(
        -0.0053618, abs=1e-6
    )


@pytest.mark.parametrize("edit", ["Ha", "kcal/mol", "K", "eV,NaN"])
def test_incompatible_reference_sets_never_share_an_error_metric(edit):
    spec = evidence()
    spec["csv"] = spec["csv"].replace("eV", edit, 1)
    with pytest.raises(ConfigError):
        evidence_checks.check(spec)


def test_untrusted_swarm_result_matches_task_generation_and_hash(desktop, monkeypatch):
    import hashlib

    p = change(
        desktop,
        project(desktop),
        items=[{"kind": "note", "label": "Read me", "data": {"text": "private"}}],
    )
    req = {
        "id": p["id"],
        "purpose": "evidence",
        "entries": [p["entries"][0]["id"]],
        "external": True,
    }
    result = post(desktop, "assistant", req)
    assert "private" not in json.dumps(result)
    task = result["plan"]["tasks"][0]
    data = {"role": "author", "text": "<script>untrusted</script>"}
    origin = "g2:" + "a" * 16
    h = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    ticket = {
        "spec": task,
        "id": result["plan"]["id"] + "/review",
        "generation": 1,
        "result": origin,
    }
    view = {"tasks": [ticket.copy()], "jobs": [{"id": origin, "state": "ready", "archive": [h]}]}

    def cli(args, **kwargs):
        assert args[1] in ("task", "state", "artifact")
        obj = {
            "task": ticket,
            "state": view,
            "artifact": {"origin": origin, "hash": h, "untrusted": data},
        }[args[1]]
        return SimpleNamespace(stdout=json.dumps(obj).encode())

    monkeypatch.setenv("CHEMREFINE_SWARM_CLI", str(Path.cwd() / "quac-swarm"))
    monkeypatch.setattr(consult.subprocess, "run", cli)
    submitted = {
        "action": "response",
        "request": req,
        "approval": result["approval"],
        "confirm": True,
    }
    assert post(desktop, "assistant", submitted)["untrusted"] == data
    view["tasks"][0]["generation"] = 2
    post(desktop, "assistant", submitted, 400)
    view["tasks"][0]["generation"] = 1
    data["text"] = "changed"
    post(desktop, "assistant", submitted, 400)
