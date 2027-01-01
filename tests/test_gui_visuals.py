"""Synthetic electronic fields and spectra in the real authenticated desktop layer."""

from __future__ import annotations

import base64
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from test_cluster_builder import _run

from chemrefine import portable_files
from chemrefine.errors import ConfigError
from chemrefine.gui import visual_fields
from chemrefine.gui.app import create_app
from chemrefine.gui.visual_fields import FieldFile, field_data
from chemrefine.gui.visual_spectra import Spectrum, spectrum_data
from chemrefine.quantities import BOHR_TO_ANGSTROM

_SITE = "http://127.0.0.1:42731"
_HEADERS = {"Origin": _SITE, "X-ChemRefine-Token": "session"}
_CUBE = """PRIVATE
OUTER LOOP: X, MIDDLE LOOP: Y, INNER LOOP: Z
1 -1 0 0
2 1 0 0
2 0 2 0
2 0 0 3
8 8.0 0.0 1.0 2.0
"""
_DATA = "1D-1 0 1.0 3\n4 5 6 7"
_FIELD = {"kind": "density", "cube": _CUBE + _DATA}
_TRACE = {
    "kind": "uv",
    "mode": "trace",
    "text": "# PRIVATE\nnm,absorbance\n300,1\n250,0\n270,-0.24",
}
_LINES = {"kind": "ir", "text": "frequency,intensity\n100,1\n200,2"}


def _post(client, action, body, status=200):
    response = client.post("/api/visuals/" + action, json=body, headers=_HEADERS, base_url=_SITE)
    assert response.status_code == status, response.text[:200]
    assert response.cache_control.no_store and "PRIVATE" not in response.text
    return response.get_json()


def _client(enabled=True):
    return create_app(token="session", desktop=enabled, heartbeat=lambda: None).test_client()


@pytest.fixture
def browser(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in ["HOME", "CHEMREFINE_HOME", "MPLCONFIGDIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME"]:
        monkeypatch.setenv(key, str(tmp_path))
    return _client()


@pytest.mark.parametrize("kind", ["density", "spin", "homo", "lumo", "orbital"])
def test_registered_field_geometry_and_order(browser, kind):
    result = _post(browser, "field", dict(_FIELD, kind=kind))
    receipt = json.loads(result["receipt"])
    assert receipt["digest"] == hashlib.sha256((_CUBE + _DATA).encode()).hexdigest()
    assert receipt["kind"] == kind and receipt["coordinate_unit"] == "Bohr"
    assert receipt["origin"] == [-BOHR_TO_ANGSTROM, 0, 0]
    assert receipt["atoms"][0] == ["O", 0, BOHR_TO_ANGSTROM, 2 * BOHR_TO_ANGSTROM]
    assert receipt["units"] == pytest.approx([BOHR_TO_ANGSTROM * x for x in (1, 2, 3)])
    assert list(np.frombuffer(base64.b64decode(result["data"]), dtype="<f4")) == pytest.approx(
        [0.1, 0, 1, 3, 4, 5, 6, 7]
    )


def test_multi_orbital_and_angstrom_convention(browser):
    head = _CUBE.replace("\n1 -1", "\n-1 -1").replace("\n2 ", "\n-2 ")
    values = " ".join(f"{x} {-x}" for x in range(8))
    req = {"cube": head + "2 25\n26\n" + values, "kind": "lumo", "dataset": 2}
    reply = _post(browser, "field", req)
    meta = json.loads(reply["receipt"])
    assert meta["orbital_id"] == 26 and meta["dataset"] == 2
    assert meta["coordinate_unit"] == "Å" and meta["units"] == [1, 2, 3]
    assert list(np.frombuffer(base64.b64decode(reply["data"]), dtype="<f4")) == [
        0,
        -1,
        -2,
        -3,
        -4,
        -5,
        -6,
        -7,
    ]
    assert 0 < meta["level"] < 7
    _post(browser, "field", dict(req, dataset=3), 400)
    for extra in ("2 25 25\n", "0\n", "65\n"):
        _post(browser, "field", dict(req, cube=head + extra + values), 400)
    _post(browser, "field", dict(req, cube=head.replace("-1 -1 0 0", "-1 -1 0 0 2") + values), 400)
    plain = _post(
        browser, "field", dict(req, cube=_CUBE.replace("1 -1 0 0", "1 -1 0 0 2") + values)
    )
    assert json.loads(plain["receipt"])["datasets"] == 2


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "0 " * 8,
        "<untrusted>",
        "0 1",
        "1 2 3 4 5 6 7 8 9",
        "-1 2 3 4 5 6 7 8",
        "0 1 2 3 4 5 6 NaN",
        "0 1 2 3 4 5 6 1d305",
        "0 1 2 3 4 5 6 1e-1_0",
    ],
)
def test_malformed_or_unsuitable_values(browser, bad):
    _post(browser, "field", dict(_FIELD, cube=_CUBE + bad), 400)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("1 -1", "invalid -1"),
        ("1 -1", "0 -1"),
        ("1 -1 0 0", "1 -1"),
        ("PRIVATE", "NUL\0"),
        ("PRIVATE", "b" * 8193),
        ("OUTER LOOP: X", "OUTER LOOP: Z"),
        ("2 1 0 0", "2 1 1 0"),
        ("2 1 0 0", "-2 1 0 0"),
        ("2 1 0 0", "513 1 0 0"),
        ("2 1 0 0", "2 1e-9 0 0"),
        ("8 8.0", "119 8.0"),
    ],
)
def test_malformed_axes_and_atoms(browser, old, new):
    _post(browser, "field", dict(_FIELD, cube=_CUBE.replace(old, new) + _DATA), 400)


def test_cube_limits_and_signed_grid(monkeypatch):
    with pytest.raises(ConfigError):
        field_data(
            FieldFile(
                kind="spin",
                cube=_CUBE.replace("1 -1 0 0", "1 -1 0 0 3") + _DATA.replace("2", "150"),
            )
        )
    monkeypatch.setattr(visual_fields, "_LIMIT", 8)
    with pytest.raises(ConfigError, match="Split"):
        field_data(FieldFile(kind="spin", cube=_CUBE.replace("1 -1 0 0", "1 -1 0 0 3") + _DATA))
    spin = field_data(FieldFile(kind="spin", cube=_CUBE + "0 1 -2 4 6 -9 13 0"))
    assert spin["minimum"] == -9 and spin["maximum"] == 13
    narrow = field_data(FieldFile(kind="spin", cube=_CUBE + "1 2 3 4 5 6 7 8"))
    assert narrow["level"] == 4.5


def test_density_map_requires_matching_geometry_and_grid(browser):
    field = dict(_FIELD, kind="esp")
    _post(browser, "field", field, 400)
    _post(browser, "field", dict(field, potential=_CUBE + "0 " * 8), 400)
    _post(browser, "field", dict(_FIELD, potential=_CUBE + _DATA), 400)
    for bad in (
        _CUBE.replace("1 -1", "1 -2"),
        _CUBE.replace("8 8", "7 8"),
        _CUBE.replace("2 0 2 0", "2 0 2.1 0"),
    ):
        _post(browser, "field", dict(field, potential=bad + _DATA), 400)
    out = _post(browser, "field", dict(field, potential=_CUBE + "0 1 -2 3 4 5 -8 7"))
    assert json.loads(out["receipt"])["span"] == 8
    assert out["potential"] != out["data"]


def test_field_capture_names_units_and_explicit_confirmation(browser, tmp_path):
    field = _post(browser, "field", _FIELD)
    payload = {
        "receipt": field["receipt"],
        "approval": field["approval"],
        "view": "slice",
        "level": 0.05,
        "span": 2,
        "opacity": 0.85,
        "plane": 1,
        "camera": [],
        "width": 2,
        "height": 3,
        "rgba": base64.b64encode(bytes(range(24))).decode(),
        "folder": str(tmp_path),
        "confirm": True,
    }
    action = "field/export"
    for bad in (
        {"receipt": field["receipt"] + " "},
        {"confirm": 1},
        {"confirm": False},
        {"width": 3001},
        {"width": 4097, "rgba": base64.b64encode(bytes(4097 * 3 * 4)).decode()},
        {"width": 1},
        {"rgba": "!" * 32},
        {"plane": 2},
        {"folder": "relative"},
        {"rgba": "a" * 30 + "=="},
    ):
        _post(browser, action, {**payload, **bad}, 400)
    _post(_client(), action, payload, 400)
    assert not list(tmp_path.glob("ChemRefine-field*"))
    out = _post(browser, action, payload)
    d = Path(out["path"])
    with Image.open(d / "field.png") as image:
        assert image.size == (2, 3) and image.tobytes() == bytes(range(24))
        assert image.info["dpi"][0] == pytest.approx(600, abs=0.1)
    record = json.loads((d / "field.json").read_bytes())
    assert record["info"] == json.loads(field["receipt"]) and record["view"] == "slice"
    assert "approval" not in record and "rgba" not in record and "folder" not in record
    assert portable_files.is_private(d, directory=True)
    rgba = base64.b64encode(bytes(4096 * 3 * 4)).decode()
    large = _post(browser, action, {**payload, "width": 4096, "rgba": rgba})
    with Image.open(Path(large["path"]) / "field.png") as image:
        assert image.size == (4096, 3) and image.mode == "RGBA"


@pytest.mark.parametrize("which", ["field", "spectrum", "field/export", "spectrum/export"])
def test_only_authenticated_local_desktop(browser, which):
    path = "/api/visuals/" + which
    assert browser.post(path, json={}, base_url=_SITE).status_code == 401
    cases: list[dict[str, object]] = [
        {"query_string": {"foreign": "1"}},
        {"headers": {**_HEADERS, "Origin": "http://other"}},
        {"base_url": "http://evil.example:42731"},
        {"environ_base": {"REMOTE_ADDR": "192.0.2.9"}},
        {"data": "bad"},
    ]
    for kwargs in cases:
        opt = {"headers": _HEADERS, "base_url": _SITE}
        if "data" not in kwargs:
            opt["json"] = {}
        assert browser.post(path, **{**opt, **kwargs}).status_code == 400
    _post(_client(False), which, {}, 400)
    _post(browser, which, {"unknown": "PRIVATE"}, 400)


@pytest.mark.parametrize(
    "bad", ["# comment", "1 2 3", "-9,3", "300,-1", "500,∞", "1 1\n" * 2049, "nm,absorbance\n300,0"]
)
def test_spectrum_input_rejections(browser, bad):
    _post(browser, "spectrum", dict(_LINES, text=bad), 400)


def test_gaussian_broadening_and_units(browser):
    row = spectrum_data(
        Spectrum.model_validate({**_LINES, "text": "100,2", "scale": 0.95, "width": 4})
    )
    assert row["lines"] == [(95.0, 2.0)]
    assert row["limits"][0] > row["limits"][1]
    x, y = min(row["trace"], key=lambda p: abs(p[0] - 97.0))
    assert x == pytest.approx(97.0, abs=0.01)
    assert y == pytest.approx(1.0, abs=0.01)
    lines = spectrum_data(Spectrum(kind="raman", text="shift\tactivity\n300 4\n225 1"))
    assert lines["limits"] == [222.0, 303.0] and lines["trace"] == []
    for bad in (
        dict(_LINES, width=0.00001),
        dict(_TRACE, scale=0.8),
        dict(_TRACE, width=4),
        dict(_TRACE, text="9 0\n9 1"),
    ):
        _post(browser, "spectrum", bad, 400)


@pytest.mark.parametrize(
    "spec", [_TRACE, dict(_LINES, width=6, scale=0.96), dict(_LINES, kind="raman", text="600 0")]
)
def test_spectrum_vector_and_raster_export(browser, tmp_path, spec):
    preview = _post(browser, "spectrum", spec)
    raw = base64.b64decode(preview["image"].split(",", 1)[1])
    assert b"<text" in raw and b"PRIVATE" not in raw
    payload = {
        "approval": preview["approval"],
        "spec": spec,
        "folder": str(tmp_path),
        "confirm": True,
    }
    _post(browser, "spectrum/export", dict(payload, spec=_LINES), 400)
    out = _post(browser, "spectrum/export", payload)
    dest = Path(out["path"])
    assert {p.suffix for p in dest.iterdir()} == {".png", ".pdf", ".svg", ".json", ".csv"}
    assert (dest / "spectrum.svg").read_bytes() == raw
    assert (dest / "spectrum.pdf").read_bytes().startswith(b"%PDF")
    with Image.open(dest / "spectrum.png") as image:
        assert image.size == (4320, 2460)
    record = json.loads((dest / "spectrum.json").read_bytes())
    assert record["lines"] == preview["data"]["lines"]
    with (dest / "spectrum.csv").open() as f:
        rows = list(csv.DictReader(f))
        assert float(rows[0]["display_position"]) == record["lines"][0][0]


def test_figure_controls_keep_source_local_and_drop_stale_responses():
    data = _run("""
        b.page='visuals'; b.desktopMode=true; b.visualTab('spectrum'); const v=b.visuals;
        const pending=deferred();
        b.api=async(method,route,spec)=>{calls.push([method,route,spec]);return pending.promise;};
        const f={name:'test.csv',size:12,text:async()=> '50 2'};
        const p=b.visualSpectrumFile({files:[f],value:''});
        await Promise.resolve(); b.visualInvalidate();
        pending.resolve({image:'late',approval:'stale',data:{}}); await p;
        send({spectrum:v.spectrum,position:v.position,calls,stored:localStorage._d});
    """)
    assert data["spectrum"] is None and data["position"] is None and data["stored"] == {}
    assert len(data["calls"]) == 1 and data["calls"][0][1] == "/api/visuals/spectrum"
