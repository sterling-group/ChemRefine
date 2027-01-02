"""Spectrum axes, peak matching, displacement playback, isotopes and reviewed exports."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from chemrefine.errors import ConfigError
from chemrefine.gui import spectroscopy as sp
from chemrefine.gui.app import create_app
from chemrefine.quantities import BOHR_TO_ANGSTROM

MOLDEN = """[Molden Format]
[FREQ]
-39
1000
1200
[FR-COORD]
C 0 0 0
O 2.1 0 0
[FR-NORM-COORD]
vibration 1
0 1 0
0 1 0
vibration 2
-0.4 0 0
0.3 0 0
vibration 3
0 1 0
0 -1 0
[INT]
0 0
1 2
2 4
"""
SITE = "http://127.0.0.1:49111"
HEADERS = {"Origin": SITE, "X-ChemRefine-Token": "session"}


def report(kind, **kwargs):
    return sp.analyze(sp.Spectrum.model_validate({"kind": kind, **kwargs}))


def test_linear_alignment_no_extrapolation_or_vertical_offset():
    fit = sp.compare([2, 1, 0], [1, 3, 1], "# x,y\n-2, 5\n10 2\n10.5 4\n11 6\n12 2\n13 9", 10)
    assert fit["count"] == 4 and fit["excluded"] == 2
    assert fit["scale"] == 2 and fit["rmse"] == 0 and fit["correlation"] == pytest.approx(1)
    assert fit["x"] == [10, 10.5, 11, 12]
    zero = sp.compare([0, 1, 2], [1, 2, 1], "0 -1\n1 -2\n2 -1")
    assert zero["scale"] == 0 and zero["correlation"] == pytest.approx(-1)
    assert sp.compare([0, 1, 2], [1, 1, 1], "0 2\n1 2\n2 2")["correlation"] is None


@pytest.mark.parametrize(
    "x,y,text",
    [
        ([1, 1], [1, 2], "1 1\n2 2\n3 3"),
        ([1, 2], [1], "1 1\n2 2\n3 3"),
        ([1, 2], [1, 2], "1 NaN\n1.5 3\n2 5"),
        ([1, 2], [1, 2], "1 1\n1 1\n2 5"),
        ([1, 2], [1, 2], "1 1\n2 3\n3 3"),
        ([1, 2], [1, 2], "1 1\n2 3"),
        ([1, 3], [0, 0], "1 1\n2 2\n3 3"),
    ],
)
def test_invalid_overlap_data_refused(x, y, text):
    with pytest.raises(ConfigError):
        sp.compare(x, y, text)


@pytest.mark.parametrize("kind,strength", [("ir", 1), ("raman", 2)])
def test_frequency_columns_and_vector_geometry(kind, strength):
    r = report(kind, text=MOLDEN, scale=0.97, shift=2)
    first = r["entries"][0]
    assert first["label"] == "Mode 2" and first["strength"] == strength
    assert first["aligned"] == 972 and first["unscaled"] == 1000
    assert "C1-O2" in first["details"]
    assert first["vectors"][0] == [-1, 0, 0] and first["vectors"][1][0] == pytest.approx(0.75)
    assert r["geometry"]["positions"][1][0] == pytest.approx(BOHR_TO_ANGSTROM * 2.1)
    assert r["reverse"] == (kind == "ir")
    assert r["geometry"]["excluded"] == [-39]


@pytest.mark.parametrize(
    "change",
    [
        ("[INT]", "[MISSING]"),
        ("vibration 2", "vibration 4"),
        ("1 2\n2 4", "1\n2 4"),
        ("-0.4 0 0", "-0.4 0"),
        ("0.3 0 0", "1E309 0 0"),
        ("O 2.1", "O 0.01"),
        ("[FREQ]", "[FREQ]\n[FREQ]"),
        ("2 4", "-2 4"),
    ],
)
def test_bad_molden_displacements_and_intensities(change):
    with pytest.raises(ConfigError):
        report("raman", text=MOLDEN.replace(*change))


def test_gaussian_width_and_shared_assignment():
    r = report("raman", text="1010 2 | stretch", width=10)
    assert np.interp(1015, r["x"], r["y"]) == pytest.approx(1, abs=2e-5)
    data = report("ir", text="1000 1\n1001 2", experiment="998 1\n1000 2\n1004 0.5", tolerance=2)
    a, b = data["entries"]
    assert a["shared"] and b["shared"] and b["delta"] == -1
    unmatched = report("ir", text="1001 1", experiment="998 1\n1000 2\n1004 0.5", tolerance=0.2)
    assert unmatched["entries"][0]["observed"] is None


def test_uv_ev_to_nm_assignment_and_overlap():
    r = report("uv", unit="eV", text="3.0,0.05 | S1", width=20, experiment="400 2\n414 4\n425 2")
    state = r["entries"][0]
    assert state["label"] == "S1"
    assert state["x"] == pytest.approx(413.28066)
    assert state["observed"] == 414
    assert r["fit"]["scale"] > 0 and r["unit"] == "nm"
    assert report("uv", text="413.28066 1")["entries"][0]["energy_ev"] == pytest.approx(3)


def test_nmr_reference_binomial_integrals_and_hz_conversion():
    values = report("nmr", text="28 3 7:2 | CH3", reference=30, nmr="shielding", mhz=500, width=1)
    peaks = values["entries"]
    center = 2 / (1 - 30e-6)
    assert [p["strength"] for p in peaks] == [0.75, 1.5, 0.75]
    assert [p["x"] for p in peaks] == pytest.approx([center - 0.014, center, center + 0.014])
    four = report("nmr", text="-1.2 1 7:1 1:1 | H4")
    assert len(four["entries"]) == 4 and sum(row["strength"] for row in four["entries"]) == 1
    single = report("nmr", text="0 1", mhz=500, width=1)
    assert np.interp(0.001, single["x"], single["y"]) == pytest.approx(0.5)


def test_mass_centroids_and_charge_corrected_envelope():
    info = report("ms", formula="Cl2", charge=2)
    a, b, c = info["entries"]
    p = 0.7578
    assert info["retained"] == pytest.approx(1)
    assert [r["probability"] for r in (a, b, c)] == pytest.approx(
        [p * p, 2 * p * (1 - p), (1 - p) ** 2], abs=0.002
    )
    assert a["x"] == pytest.approx(34.96885268 - 0.00054858)
    assert b["x"] - a["x"] == pytest.approx(0.998525, abs=1e-5)
    assert report("ms", formula="Cl2", charge=-2)["mono"] - a["x"] == pytest.approx(0.00109716)


def test_ms_graph_cleavage_and_manual_neutral_loss():
    r = report(
        "ms",
        formula="C2H6O",
        smiles="CCO",
        fragments="C2H4",
        experiment="31.01784 20\n46.04133 10",
        tolerance=5,
    )
    fragments = {f["fragment"]: f for f in r["fragments"]}
    assert fragments["CH3O"]["bonds"] == ["C1-C2"]
    assert fragments["CH3O"]["observed"] == 31.01784
    assert abs(fragments["CH3O"]["ppm"]) < 1
    assert fragments["C2H4"]["loss"] == "H2O"
    assert fragments["C2H4"]["loss_mass"] == pytest.approx(18.010565)
    assert all(f["loss_mass"] + f["x"] == pytest.approx(r["mono"]) for f in fragments.values())
    assert r["entries"][0]["observed"] == 46.04133
    assert r["y"] == [100, 50]


@pytest.mark.parametrize(
    "plan",
    [
        {"kind": "ms", "formula": "C0"},
        {"kind": "ms", "formula": "Xx2"},
        {"kind": "ms", "formula": "[C]"},
        {"kind": "ms", "formula": "CO", "charge": 0},
        {"kind": "ms", "formula": "C501"},
        {"kind": "ms", "formula": "CO", "smiles": "CC"},
        {"kind": "ms", "formula": "CO", "fragments": "H2O"},
        {"kind": "ms", "formula": "CO", "experiment": "28 0"},
        {"kind": "ms", "formula": "CO", "shift": 1},
        {"kind": "nmr", "text": "1 1 7:1 7:1 7:6 3:10"},
        {"kind": "nmr", "text": "1 1 7:0"},
        {"kind": "nmr", "text": "0 0"},
        {"kind": "uv", "text": "3 -1"},
        {"kind": "uv", "text": "2 1", "scale": 0.9},
        {"kind": "ir", "text": ""},
    ],
)
def test_bad_physical_inputs(plan):
    with pytest.raises(ConfigError):
        report(**plan)


def test_desktop_and_review_bound_exports(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CHEMREFINE_NO_UPDATE_CHECK", "1")
    client = create_app(token="session", desktop=True).test_client()

    def post(action, body, status=200, origin=SITE):
        r = client.post(
            "/api/spectroscopy/" + action,
            json=body,
            base_url=SITE,
            headers={**HEADERS, "Origin": origin},
        )
        assert r.status_code == status, r.get_json()
        assert r.cache_control.no_store
        return r.get_json()

    plan = {"kind": "ir", "text": "1110 1 | =foo", "experiment": "1100 1\n1110 2\n1120 1"}
    post("analyze", plan, 400, origin="https://example.com")
    post("analyze", {**plan, "unknown": 1}, 400)
    post("analyze", {**plan, "text": "bad numeric columns"}, 400)
    reply = post("analyze", plan)
    export = {"plan": plan, "folder": str(tmp_path), "confirm": True, "approval": reply["approval"]}
    post("export", {**export, "confirm": 1}, 400)
    post("export", {**export, "plan": {**plan, "width": 20}}, 400)
    path = Path(post("export", export)["path"])
    saved = json.loads((path / "ir.json").read_bytes())
    assert saved["result"]["sha256"] == reply["result"]["sha256"]
    assert saved["result"]["entries"][0]["label"] == "=foo"
    assert "foo" not in (path / "ir.assignments.csv").read_text()
    assert len(list(csv.reader((path / "ir.comparison.csv").read_text().splitlines()))) == 4


def test_large_or_nonfinite_and_incomplete_spectra():
    with pytest.raises(ConfigError):
        sp.compare([1, 2], [1, 3], "0 1\n" * 20001)
    with pytest.raises(ConfigError):
        sp.compare([1, 2], [1, np.inf], "0 1\n1 2\n2 3")
    assert report("ir", text="# wavenumber and strength\n1001 2")["entries"]
    with pytest.raises(ConfigError):
        report("ir", text="1001")
    with pytest.raises(ValueError):
        sp._optical(sp.Spectrum(kind="nmr"))
    with pytest.raises(ConfigError):
        report("nmr", text="1 1 7:12 8:12\n" * 7)
    with pytest.raises(ConfigError):
        report("ms", formula="CC", experiment="1 -3")
    with pytest.raises(ConfigError):
        report("ms", formula="Tc")
    with pytest.raises(ConfigError):
        report("ms", formula="CO", smiles="[C-]#[O+]")
    with pytest.raises(ConfigError):
        report("ms", formula="C300", fragments=" ".join(f"C{i}" for i in range(1, 258)))
    assert report("ms", formula="H2O", fragments="HO")["fragments"][0]["observed"] is None


@pytest.mark.parametrize(
    "change",
    [
        ("0 0\n1 2\n2 4", "0 0\n1 2"),
        ("C 0 0 0", "Xx 0 0 0"),
        ("vibration 3\n0 1 0", "vibration 3"),
        ("0 1 0\n0 -1 0", "0 1\n0 -1"),
        ("1000\n1200", "-1000\n-1200"),
    ],
)
def test_molden_alignment_and_mode_selection(change):
    with pytest.raises(ConfigError):
        report("ir", text="# source\n" + MOLDEN.replace(*change))


def test_no_experiment_exports_only_assignments(monkeypatch, tmp_path):
    from flask import Flask

    plan = sp.Spectrum(kind="ms", formula="C2H6O")
    data = sp.analyze(plan)
    with Flask(__name__).app_context():
        path = Path(sp._capture(plan, data, str(tmp_path))["path"])
    assert (path / "ms.assignments.csv").is_file()
    assert not (path / "ms.comparison.csv").exists()
