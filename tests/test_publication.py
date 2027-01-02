"""Scientific publication previews bind to actual studies and explicit panel data."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import struct
from pathlib import Path

import pytest
from catalog_samples import manifest
from PIL import Image, PngImagePlugin

from chemrefine.catalog import Catalog
from chemrefine.gui import study_analysis, transfer_study
from chemrefine.gui.app import create_app
from chemrefine.quantities import HARTREE_TO_KJMOL

_ORIGIN = "http://127.0.0.1:31405"
_HEADERS = {"Origin": _ORIGIN, "X-ChemRefine-Token": "local"}
_URI = "data:image/png;base64,"


def _panel(*, image=None, color="#087e76", caption="Example"):
    if image is None:
        out = io.BytesIO()
        tags = PngImagePlugin.PngInfo()
        tags.add_text("Comment", "Untrusted metadata")
        Image.new("RGBA", (96, 62), color).save(out, "PNG", pnginfo=tags)
        image = _URI + base64.b64encode(out.getvalue()).decode()
    return {"title": "Example · 298 K", "caption": caption, "image": image}


def _draft(source, **changes):
    return {
        "title": "A reproducible study",
        "source": source,
        "run": "example",
        "columns": 2,
        "panels": [],
        "notes": "",
        "refs": "",
        **changes,
    }


@pytest.fixture
def gui(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    for key in ("XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME", "MPLCONFIGDIR"):
        monkeypatch.setenv(key, str(tmp_path / key))
    return create_app(token="local", desktop=True, heartbeat=lambda: None).test_client()


def _post(gui, data, *, save=False, status=200):
    route = "/api/research/export" if save else "/api/research/paper"
    response = gui.post(route, base_url=_ORIGIN, headers=_HEADERS, json=data)
    assert response.status_code == status, response.text[:350]
    assert response.cache_control.no_store
    return response.get_json()


def _save(gui, data, preview, tmp_path):
    payload = {**data, "approval": preview["approval"], "folder": str(tmp_path), "confirm": True}
    saved = _post(gui, payload, save=True)
    path = Path(saved["path"])
    assert path.parent == tmp_path
    assert set(saved["files"]) == {x.name for x in path.iterdir()}
    assert (path / "report.pdf").read_bytes().startswith(b"%PDF")
    assert (path / "report.png").read_bytes()[:4] == b"\x89PNG"
    receipt = json.loads((path / "report.json").read_text())
    assert receipt["version"] == "chemrefine.publication/1"
    assert receipt["summary"] == preview["summary"]
    for suffix, pin in receipt["files"].items():
        assert hashlib.sha256((path / f"report.{suffix}").read_bytes()).hexdigest() == pin
    return path, receipt


def test_transfer_report_plots_all_spins_and_keeps_original_energies(gui, tmp_path):
    req = _draft("transfer", notes="A small example\nFrame order matters.", panels=[_panel()])
    result = _post(gui, req)
    # The numerical supplement and the user's free-form notes get separate pages.
    assert len(result["pages"]) == result["page_count"] == 4
    assert result["image"] == result["pages"][0]
    assert "71.655" in result["summary"]
    assert "Recorded local reference" in result["methods"]
    for img in result["pages"]:
        with Image.open(io.BytesIO(base64.b64decode(img.removeprefix(_URI)))) as page:
            assert page.size == (850, 1100)
    path, receipt = _save(gui, req, result, tmp_path)
    data = transfer_study.result("example")
    assert data["doi"] in (path / "report.methods.txt").read_text()
    assert json.loads((path / "report.evidence.json").read_text())["digest"] == data["digest"]
    assert receipt["source"] == "transfer"
    rows = list(csv.DictReader((path / "report.energies.csv").read_text().splitlines()))
    assert len(rows) == 15
    for i, row in enumerate(rows):
        number = i // 3
        key = row["state"]
        expected = data["frames"][number][key]["energy"]
        baseline = data["frames"][0][key]["energy"]
        assert float(row["energy_hartree"]) == expected
        assert float(row["relative_kj_mol"]) == pytest.approx(
            (expected - baseline) * HARTREE_TO_KJMOL
        )
    assert len((path / "report.structures.xyz").read_text().splitlines()) == 25


def test_archive_report_is_bound_to_original_observations(gui, tmp_path, monkeypatch):
    db = Catalog(tmp_path / "archive")
    db.initialize()
    monkeypatch.setattr(study_analysis, "default_root", lambda: db.root)
    record = manifest()
    stage = record.steps[0]
    first = stage.observations[0]
    failed = first.model_copy(update={"converged": False, "energy_hartree": -80.0})
    record = record.model_copy(
        update={"steps": (stage.model_copy(update={"observations": (failed, first)}),)}
    )
    db.ingest(record)
    spec = _draft("archive", revision=record.revision, step=1, refs="User-provided literature.")
    result = _post(gui, spec)
    assert record.revision in result["methods"]
    assert "Electronic energies · 1" in result["summary"]
    path, receipt = _save(gui, spec, result, tmp_path)
    assert receipt["references"] == spec["refs"]
    assert spec["refs"] in (path / "report.notes.txt").read_text()
    assert b"User-provided" not in (path / "report.evidence.json").read_bytes()
    rows = list(csv.DictReader((path / "report.energies.csv").read_text().splitlines()))
    assert rows[0]["energy_hartree"] == ""
    assert float(rows[1]["energy_hartree"]) == first.energy_hartree
    _post(gui, {**spec, "step": 2}, status=400)


@pytest.mark.parametrize("columns", [1, 2, 3])
def test_multicolumn_canvas_layout_preview_scrubs_non_pixel_data(gui, tmp_path, columns):
    draft = _draft("panels", columns=columns, panels=[_panel(caption="Caption " * 65), _panel()])
    result = _post(gui, draft)
    assert result["page_count"] == (3 if columns == 1 else 2)
    if columns != 3:
        return
    path, receipt = _save(gui, draft, result, tmp_path)
    assert receipt["columns"] == 3
    assert "Untrusted metadata" not in (path / "report.panel-A.png").read_bytes().decode("latin-1")
    assert (path / "report.panel-B.png").exists()
    assert not (path / "report.evidence.json").exists()
    assert receipt["panels"][0]["caption"] == draft["panels"][0]["caption"].strip()


def test_guards_desktop_preview_and_bound_exports(gui, tmp_path):
    req = _draft("panels", panels=[_panel()])
    assert gui.post("/api/research/paper", base_url=_ORIGIN, json=req).status_code == 401
    _post(create_app(token="local").test_client(), req, status=400)
    preview = _post(gui, req)
    folder = tmp_path / "output"
    folder.mkdir()
    save = {**req, "approval": preview["approval"], "folder": str(folder), "confirm": True}
    for change in (
        {"notes": "Changed"},
        {"refs": "Updated"},
        {"title": "New title"},
        {"columns": 3},
        {"panels": [_panel(color="red")]},
        {"panels": [_panel(caption="Altered")]},
        {"approval": "0" * 64},
        {"confirm": 1},
        {"confirm": False},
    ):
        _post(gui, {**save, **change}, save=True, status=400)
    other = create_app(token="local", desktop=True, heartbeat=lambda: None).test_client()
    _post(other, save, save=True, status=400)
    assert not list(folder.iterdir())


@pytest.mark.parametrize(
    "invalid",
    [
        {"panels": []},
        {"panels": [_panel()] * 13},
        {"title": " \n"},
        {"columns": 0},
        {"columns": True},
        {"source": "transfer", "run": "../../example"},
        {"source": "archive", "step": 0},
        {"panels": [_panel(image="https://invalid.invalid/panel.png")]},
        {"panels": [_panel(image=_URI + "A" * 256)]},
        {"notes": "a" * 6001},
        {"panels": [_panel(caption="a" * 601)]},
        {"source": "unknown"},
        {"raw_data": {}},
    ],
)
def test_invalid_publication_sources_and_limits(gui, invalid):
    req = _draft("panels", panels=[_panel()])
    _post(gui, {**req, **invalid}, status=400)


def test_png_boundaries_reject_malformed_or_trailing_data(gui):
    panel = _panel()
    data = base64.b64decode(panel["image"].removeprefix(_URI))
    for raw in [data[:50], data + b"more", data[:16] + struct.pack(">II", 9000, 9000) + data[24:]]:
        bad = _panel(image=_URI + base64.b64encode(raw).decode())
        _post(gui, _draft("panels", panels=[bad]), status=400)
