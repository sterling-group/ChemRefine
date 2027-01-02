"""Local-only command palette, keyboard history, tab identity and restore boundaries."""

from __future__ import annotations

import json
from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import pytest
from catalog_samples import manifest
from test_gui_assets import _run_component_in_node
from test_study_desk import _SEED, change, project

from chemrefine.catalog import Catalog
from chemrefine.gui import navigation, session_store
from chemrefine.gui.app import create_app

_SITE = "http://127.0.0.1:20833"
_TOKEN = {"X-ChemRefine-Token": "test", "Origin": _SITE}
_KEYS = {"search": "K", "dock": "J", "present": "E", "pin": "M", "save": "S", "home": "H"}
_PREFS = {"shortcuts": _KEYS, "side": "right", "width": 350, "split": 45}


@pytest.fixture
def client(tmp_path, monkeypatch):
    for v in ("HOME", "XDG_STATE_HOME", "XDG_DATA_HOME", "CHEMREFINE_HOME", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(v, str(tmp_path))
    return create_app(token="test", desktop=True).test_client()


def post(client, op, data, status=200):
    r = client.post("/api/" + op, base_url=_SITE, headers=_TOKEN, json=data)
    assert r.status_code == status, r.text[:180]
    assert r.cache_control.no_store
    return r.get_json()


@pytest.mark.parametrize("action", ["search", "settings", "activity"])
def test_gate(client, action):
    path = "navigation/" + action
    assert client.post("/api/" + path, base_url=_SITE, json={}).status_code == 401
    post(create_app(token="test").test_client(), path, {}, 400)
    r = client.post(
        "/api/" + path, base_url=_SITE, json={}, headers={**_TOKEN, "Origin": "https://example.com"}
    )
    assert r.status_code == 400


def test_palette_reopens_exact_revision_and_returns_no_private_contents(
    client, monkeypatch, tmp_path
):
    p = project(client)
    p = change(
        client,
        p,
        new=_SEED,
        items=[{"label": "Spin note", "kind": "note", "data": {"text": "my private benchmark"}}],
    )
    db = Catalog(tmp_path / "records")
    db.initialize()
    db.ingest(manifest(label="benzene"))
    monkeypatch.setattr(navigation, "default_root", lambda: db.root)

    def find(query):
        return post(client, "navigation/search", {"query": query})

    r = find("")
    assert r["recent"][0]["thumbnail"]["positions"] == _SEED["graph"]["positions"]
    assert "my private" not in json.dumps(r)
    assert find("BENZENE")["found"][0]["id"] == manifest(label="benzene").revision
    assert find("hydrogen")["found"][0]["group"] == "Molecule"
    assert find("study")["found"][0]["project"] == p["id"]
    entry = find("benchmark")["found"][0]
    assert entry["title"] == "Spin note" and "private" not in json.dumps(entry)
    session_store.store(
        "campaign",
        "f" * 24,
        {},
        {"title": "Solvation energy", "project": p["id"], "state": "planned", "basis": "custom"},
    )
    assert find("solvation")["found"][0]["group"] == "Calculation"
    post(client, "navigation/search", {"query": "A" * 121}, 400)
    post(client, "navigation/search", {"query": "\n"}, 400)


def test_only_display_preferences_survive_restart(client):
    assert post(client, "navigation/settings", {}) == {}
    assert post(client, "navigation/settings", _PREFS) == _PREFS
    other = create_app(token="test", desktop=True).test_client()
    assert post(other, "navigation/settings", {}) == _PREFS
    for bad in (
        {"split": True},
        {"width": 590},
        {"token": "x"},
        {"side": "top"},
        {"shortcuts": {**_KEYS, "save": "K"}},
        {"shortcuts": {**_KEYS, "home": "Z"}},
    ):
        post(other, "navigation/settings", {**_PREFS, **bad}, 400)
    assert post(other, "navigation/settings", {}) == _PREFS


def test_no_jobs_started_by_alerts(client):
    ext = client.application.extensions
    ext["electronic_jobs"] = SimpleNamespace(
        recent=lambda: [{"id": "xyz", "phase": "complete", "approval": "sensitive"}]
    )
    response = post(client, "navigation/activity", {})
    assert response == {
        "jobs": [
            {
                "page": "electronic",
                "label": "Electronic structure",
                "id": "xyz",
                "state": "complete",
            }
        ]
    }
    post(client, "navigation/activity", {"confirm": True}, 400)


def test_molecular_tabs_keep_coordinates_and_never_restore_approvals(client):
    doc: dict[str, Any] = {
        "type": "structure",
        "id": "mol1",
        "name": "Hydrogen",
        "graph": _SEED["graph"],
        "pins": [[0, 1]],
    }
    nav = {"docs": [doc, {"type": "study", "id": "a" * 24, "name": "Trial"}], "active": "mol1"}
    draft: dict[str, Any] = {"name": "Open tabs", "page": "sketch", "navigation": nav}
    ref = post(client, "research/save", {"id": "", "draft": draft})
    other = create_app(token="test", desktop=True).test_client()
    mounted = post(other, "research/restore", ref)["draft"]["navigation"]
    assert mounted["active"] == "mol1" and mounted["docs"][0]["pins"] == [[0, 1]]
    assert mounted["docs"][0]["graph"]["positions"] == doc["graph"]["positions"]
    for bad in (
        {"id": "../x"},
        {"pins": [[1, 1]]},
        {"pins": [[3, 5]]},
        {"approval": "no"},
        {"type": "exec"},
    ):
        copy = deepcopy(draft)
        copy["navigation"]["docs"][0].update(bad)
        post(client, "research/save", {"id": "", "draft": copy}, 400)
    draft["navigation"]["docs"].append(doc)
    post(client, "research/save", {"id": "", "draft": draft}, 400)


def test_pinned_empty_draft_and_archive_switch():
    reply = _run_component_in_node("""
    (async()=>{
     const b=builder();
     b.page='sketch';b.deskChanged=()=>{};
     b.ms.g={symbols:['H','H'],positions:[[0,0,0],[0,0,.7]],bonds:[[0,1,1]]};
     b.navPin();b.ms.g={symbols:[]};b.navCapture();
     const pending=b.nav.active;
     b.ms.g={symbols:['C']};b.navCapture();
     const events=[];
     b.showPage=page=>events.push(page);
     b.catalog.query='other';b.catalog.engine='x';b.catalog.evidence='scientific';
     b.$refs={};
     await b.navChoose({group:"Archive",id:'e'.repeat(64)});
     const a=b.catalog;
     console.log(JSON.stringify([pending,b.nav.docs[0].graph.symbols,a.query,a.selected,a.engine,a.evidence,events]));
    })()""")
    assert json.loads(reply) == ["", ["H", "H"], "e" * 64, "e" * 64, "", "", ["results"]]


def test_delay_never_applies_an_old_tab_over_a_new_edit():
    text = _run_component_in_node("""
    (async()=>{
     const b=builder(),events=[];
     b.showPage=()=>events.push('change');
     b.studioCommit=()=>events.push('apply');
     b.studioPost=async()=>{b.ms.rev++;return {graph:{}}};
     const ok=await b.navApply({name:'Earlier',graph:{}});
     console.log(JSON.stringify([ok,b.nav.working,events]));
    })()""")
    assert json.loads(text) == [False, False, []]
