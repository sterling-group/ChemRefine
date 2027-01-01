"""A renderer-independent view export and its recomputed geometric annotations."""

from __future__ import annotations

import base64
import csv
import json
import math
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from rdkit.Geometry.rdGeometry import ComputeSignedDihedralAngle, Point3D

from chemrefine import portable_files
from chemrefine.gui.app import create_app

_SITE = "http://127.0.0.1:42188"
_HEADERS = {"Origin": _SITE, "X-ChemRefine-Token": "local"}
_PIXELS = bytes(range(24))
_SCENE: dict[str, Any] = {
    "graph": {
        "symbols": ["F", "C", "C", "Cl"],
        "positions": [[0, 1, 0], [0, 0, 0], [1.5, 0, 0], [1.5, 0, 1]],
        "bonds": [[0, 1, 1], [1, 2, 1], [2, 3, 1]],
    },
    "folder": "~",
    "confirm": True,
    "width": 3,
    "height": 2,
    "rgba": base64.b64encode(_PIXELS).decode(),
    "style": "ball",
    "hydrogens": True,
    "labels": False,
    "probes": [[1, 2], [0, 1, 2], [0, 1, 2, 3]],
    "preview": True,
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("CHEMREFINE_HOME", str(tmp_path / "cfg"))
    monkeypatch.chdir(tmp_path)
    return create_app(token="local", desktop=True).test_client()


def _post(client, status=200, patch=None, **params):
    opts = {"headers": _HEADERS, "base_url": _SITE, "json": {**_SCENE, **(patch or {})}}
    r = client.post("/api/scene/export", **{**opts, **params})
    assert r.status_code == status, r.text[:190]
    assert r.cache_control.no_store and "PRIVATE" not in r.text
    return r.get_json()


def test_gate_and_invalid_requests_do_not_write(client, tmp_path):
    _post(create_app(token="local", desktop=False).test_client(), 400)
    _post(client, 401, headers={})
    _post(client, 400, headers={**_HEADERS, "Origin": "https://example.org"})
    for patch in (
        {"confirm": False},
        {"confirm": 1},
        {"preview": 0},
        {"labels": "yes"},
        {"folder": "relative"},
        {"graph": None},
        {"graph": {**_SCENE["graph"], "symbols": ["PRIVATE"]}},
        {"probes": [[0]]},
        {"probes": [[0, 0]]},
        {"probes": [[0, 4]]},
        {"probes": [[0, 2]] * 10},
        {"probes": [[0, -1]]},
        {"probes": [[0, 1, 2, 3, 4]]},
        {"height": 4097},
        {"width": 4097},
        {"width": 0},
        {"rgba": "!" * 32},
        {"rgba": "A" * 30 + "=="},
        {"rgba": "data:image/png;base64," + _SCENE["rgba"]},
        {"style": "PRIVATE"},
        {"filename": "PRIVATE"},
    ):
        _post(client, 400, patch)
    assert not list(tmp_path.glob("ChemRefine-scene-*"))


@pytest.mark.parametrize("z", [-1, 1])
def test_capture_pixel_dimensions_units_and_probe_sign(client, tmp_path, z):
    coords = [*_SCENE["graph"]["positions"][:3], [1.5, 0, z]]
    response = _post(client, patch={"graph": {**_SCENE["graph"], "positions": coords}})
    dest = Path(response["path"])
    assert dest.parent == tmp_path and portable_files.is_private(dest, directory=True)
    assert sorted(response["files"]) == ["scene.csv", "scene.json", "scene.png"]
    assert all(portable_files.is_private(p) for p in dest.iterdir())
    with Image.open(dest / "scene.png") as picture:
        assert picture.size == (3, 2) and picture.mode == "RGBA" and picture.tobytes() == _PIXELS
        assert picture.info["dpi"] == pytest.approx((600, 600), abs=0.02)
    meta = json.loads((dest / "scene.json").read_bytes())
    assert meta["graph"]["positions"] == coords and meta["index_base"] == 0
    assert "hints" not in meta["graph"]
    assert not {"folder", "rgba", "confirm"}.intersection(meta)
    assert meta["preview"] and meta["style"] == "ball" and not meta["labels"]
    assert meta["probes"] == _SCENE["probes"]
    expected = math.degrees(ComputeSignedDihedralAngle(*(Point3D(*xyz) for xyz in coords)))
    assert [m["value"] for m in meta["measurements"]] == pytest.approx([1.5, 90, expected])
    with (dest / "scene.csv").open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["kind"] for r in rows] == ["distance", "angle", "dihedral"]
    assert [r["atoms"] for r in rows] == ["C2-C3", "F1-C2-C3", "F1-C2-C3-Cl4"]
    assert [r["unit"] for r in rows] == ["Å", "°", "°"]
    assert [float(r["value"]) for r in rows] == pytest.approx([1.5, 90, 90 * z])
    assert all(r["status"] == "measured" for r in rows)


def test_singular_values_are_marked_and_plain_view_may_omit_probes(client):
    graph = {**_SCENE["graph"], "positions": [[0, 0, 0], [0, 0, 0], [1, 1, 1], [2, 2, 2]]}
    first = Path(_post(client, patch={"graph": graph})["path"])
    with (first / "scene.csv").open(encoding="utf8", newline="") as f:
        distance, angle, dihedral = csv.DictReader(f)
    assert distance["status"] == "measured"
    assert angle["status"] == dihedral["status"] == "undefined"
    assert angle["value"] == dihedral["value"] == ""
    meta = json.loads((first / "scene.json").read_bytes())
    assert meta["measurements"][2]["value"] is None
    plain = Path(_post(client, patch={"probes": [], "style": "space", "preview": False})["path"])
    assert plain != first and len((plain / "scene.csv").read_bytes().splitlines()) == 1


def test_long_edge_uses_full_resolution(client):
    rgba = base64.b64encode(bytes(4096 * 2 * 4)).decode()
    path = Path(_post(client, patch={"width": 4096, "rgba": rgba})["path"])
    with Image.open(path / "scene.png") as image:
        assert image.size == (4096, 2)
