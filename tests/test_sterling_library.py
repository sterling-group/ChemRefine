"""Offline integrity and Desktop checks for the published Sterling study collection."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from chemrefine import workflows
from chemrefine.gui.app import create_app

# Independently computed from publications/sterling at quac88/ChemRefine commit
# 21cd2a763252e7c6ff90f4a8f7fb4b506b095cf9. Pin every relative path and byte
# without requiring that checkout or any network access in an installed build.
_REVISION_MAP = "ea4fc3c858f8e0170614e81762526b77e76c0d9193ff49b03fa735220c9bfb75"
_ASSET_MAP = "fabec8891577ca8c34f35ab1ddcfd9a459e0ee028f416f155d2d380ffbf2da4f"
_PAPERS = {
    "chemrefine": ("10.1021/acs.jctc.5c01881", 35),
    "sulfur": ("10.1021/jacs.6c02960", 29),
    "cyclopropanation": ("10.1021/jacs.6c16304", 46),
    "nickel": ("10.1021/jacs.4c17586", 26),
    "hydrogen": ("10.48550/arXiv.2609.28711", 6),
    "lewis": ("10.26434/chemrxiv.15013226/v1", 8),
}


def _fingerprint(entries: dict[str, str]) -> str:
    """The sorted key mapping makes lookup order and host paths irrelevant."""
    return hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()


def test_all_sterling_revisions_and_assets_match_the_released_collection():
    rows = [row for row in workflows.search() if row.get("paper")]
    assert len(rows) == 150
    assert _fingerprint({r["id"]: r["revision"] for r in rows}) == _REVISION_MAP
    assets = {}
    for row in rows:
        files = workflows.files(row["id"], version=row["version"])
        assert set(row["files"]) == files.keys()
        for name, text in files.items():
            assets[f"{row['id']}/{name}"] = hashlib.sha256(text.encode()).hexdigest()
    assert len(assets) == 876
    assert _fingerprint(assets) == _ASSET_MAP


def test_paper_and_case_search_preserve_the_original_tutorials():
    entries = workflows.search()
    assert len(entries) == 162
    assert sum(bool(row.get("doi")) for row in entries) == 153
    assert {r["id"] for r in entries if r.get("doi") and not r.get("paper")} == {
        "transition-state",
        "host-guest",
        "conformers",
    }
    rows = [r for r in entries if r.get("paper")]
    assert Counter(r["paper"] for r in rows) == {k: v[1] for k, v in _PAPERS.items()}
    assert len({(r["paper"], r["case"]) for r in rows}) == 15
    # The two J1 reference calculations also belong in J2, each under a single ID.
    assert {r["id"]: r["also_in"] for r in rows if r["also_in"]} == {
        "j1-carbene-me": ["J2"],
        "j1-heme": ["J2"],
    }
    for row in rows:
        assert row["doi"] == _PAPERS[row["paper"]][0]
        assert all(
            row[key].strip()
            for key in (
                "paper_title",
                "publication",
                "case_title",
                "purpose",
                "method",
                "formula",
                "validation",
                "mode",
                "data_doi",
            )
        )
        assert row["frames"] > 0 and row["multiplicity"] > 0
        assert row["engines"] and row["operations"]
        assert len(row["step_titles"]) == len(row["operations"])
    assert {r["id"] for r in workflows.search("10.1021/jacs.4c17586")} == {
        r["id"] for r in rows if r["paper"] == "nickel"
    }
    assert "h3-pyscf" in {r["id"] for r in workflows.search("Fernando arXiv CASSCF")}
    assert "j6-mecn" in {r["id"] for r in workflows.search("Nickel MeCN")}
    assert "c7-prepare" in {r["id"] for r in workflows.search("decane training")}


def test_desktop_can_preview_and_copy_one_paper_calculation(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    client = create_app(token="paper-check", desktop=True).test_client()
    headers = {"X-ChemRefine-Token": "paper-check"}
    url = "/api/workflows"
    rows = client.get(url, headers=headers).get_json()["workflows"]
    papers = {r["id"]: r for r in rows if r.get("paper")}
    assert len(papers) == 150
    for row in papers.values():
        assert row["suggested_folder"].startswith("~/ChemRefine-")
        lines = row["xyz"].splitlines()
        assert len(lines) == int(lines[0]) + 2
    largest = papers["c7-prepare"]
    assert largest["frames"] == 470
    assert largest["xyz"].splitlines()[0] == "32"
    entry = papers["h3-pyscf"]
    assert entry["frames"] == 5 and len(entry["xyz"].splitlines()) == 5
    assert entry["paper"] == "hydrogen" and entry["case"] == "H3"
    assert entry["charge"] == 0 and entry["multiplicity"] == 2
    assert entry["engines"] == ["pyscf"] and entry["gpu"] is False
    destination = tmp_path / "Hydrogen study"
    body = {"identifier": entry["id"], "version": entry["version"], "destination": str(destination)}
    copy = url + "/copy"
    assert client.post(copy, json={**body, "version": "0.0.0"}, headers=headers).status_code == 400
    assert not destination.exists()
    reply = client.post(copy, json=body, headers=headers)
    assert reply.status_code == 200
    config = Path(reply.get_json()["path"])
    assert config == destination / "input.yaml"
    assets = workflows.files("h3-pyscf")
    assert {
        p.relative_to(destination).as_posix(): p.read_bytes()
        for p in destination.rglob("*")
        if p.is_file()
    } == {name: text.encode() for name, text in assets.items()}
    assert not (destination / "outputs").exists()
    config.write_text("local change", encoding="utf-8")
    assert client.post(copy, json=body, headers=headers).status_code == 400
    assert config.read_text(encoding="utf-8") == "local change"
    assert workflows.files("h3-pyscf") == assets
