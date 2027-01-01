"""Frontier preview and export with a real output fixture and controlled orbital tables."""

from __future__ import annotations

import base64
import csv
import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from chemrefine import portable_files
from chemrefine.errors import ConfigError
from chemrefine.gui import orbital_data
from chemrefine.gui.app import create_app
from chemrefine.gui.orbital_data import Frontier, analyse
from chemrefine.quantities import HARTREE_TO_EV

_SITE = "http://127.0.0.1:42731"
_HEADERS = {"Origin": _SITE, "X-ChemRefine-Token": "session"}
_TABLE = "# PRIVATE\nindex,occupation,energy_ev\n3,2,-4.4\n2,2,-9.1\n5,0,+1.2\n4,0,-0.5"
_CASES = Path(__file__).parent / "data" / "engines" / "orca"
_HEADER = "ORBITAL ENERGIES\n----------------\n"
_COLUMNS = "NO    OCC    E(Eh)      E(eV)\n"
_ALPHA = "SPIN UP ORBITALS\n" + _COLUMNS + "0 1 -0.50 -13.6057\n1 0 -0.25 -6.8028\n"
_BETA = "SPIN DOWN ORBITALS\n" + _COLUMNS + "0 1 -0.25 -6.8028\n1 0 0.5 13.6057\n"
_BLOCK = _HEADER + _COLUMNS + "0 2 -0.50 -13.6057\n1 0 0 0\n"
_START = "*** SCF CONVERGED AFTER 10 CYCLES ***\n"
_END = "****ORCA TERMINATED NORMALLY****\n"


def _post(browser, action, body, status=200):
    r = browser.post("/api/frontier/" + action, json=body, headers=_HEADERS, base_url=_SITE)
    assert r.status_code == status, r.text[:200]
    assert r.cache_control.no_store and "PRIVATE" not in r.text
    return r.get_json()


def _client(enabled=True):
    return create_app(token="session", desktop=enabled, heartbeat=lambda: None).test_client()


@pytest.fixture
def browser(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in ["HOME", "CHEMREFINE_HOME", "MPLCONFIGDIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME"]:
        monkeypatch.setenv(key, str(tmp_path))
    return _client()


def test_restricted_orbital_table_preview(browser):
    spec = {"text": _TABLE, "title": "μ <test> & $x$", "unit": "ha", "window": 1}
    preview = _post(browser, "analyze", spec)
    data = preview["result"]
    assert data["status"] == "table" and data["input_unit"] == "ev" and data["warnings"]
    assert data["source_sha256"] == hashlib.sha256(_TABLE.encode()).hexdigest()
    (channel,) = data["channels"]
    assert channel["spin"] == "restricted"
    assert channel["homo"]["index"] == 3 and channel["lumo"]["index"] == 4
    assert channel["gap_ev"] == pytest.approx(3.9)
    assert channel["gap_ha"] == pytest.approx(3.9 / HARTREE_TO_EV)
    assert [v["role"] for v in channel["levels"]] == ["occupied", "homo", "lumo", "virtual"]
    svg = base64.b64decode(preview["image"].split(",", 1)[1])
    assert b"<text" in svg and b"PRIVATE" not in svg
    assert b"&lt;test&gt; &amp; $x$" in svg and b"HOMO" in svg and b"LUMO" in svg
    assert [v["index"] for v in preview["spots"]] == [4, 3]
    assert all(0 < v["x"] < 1 and 0 < v["y"] < 1 for v in preview["spots"])


def test_hartree_open_shell_table_unmixed_channels(browser):
    text = (
        "\ufeffindex,occupation,energy_ha,spin\r\n"
        '0,1,-5d-1,"alpha"\n1,0,-2.5D-1,alpha\n0,1,-0.6,beta\n1,0,-0.4,beta'
    )
    reply = _post(browser, "analyze", {"text": text})
    result = reply["result"]
    assert result["input_unit"] == "ha" and "cross-spin" in result["warnings"][-1]
    alpha, beta = result["channels"]
    assert (alpha["spin"], beta["spin"]) == ("alpha", "beta")
    assert alpha["gap_ha"] == 0.25
    assert beta["gap_ev"] == pytest.approx(0.2 * HARTREE_TO_EV)
    assert {spot["spin"] for spot in reply["spots"]} == {"alpha", "beta"}
    assert "gap_ev" not in result


def test_unsorted_rows_and_spatial_gap_in_a_supplied_window():
    data = analyse(Frontier(text="91\t0\t-0.01\n90\t2\t-0.02", unit="ha"))
    assert data["channels"][0]["gap_ev"] == pytest.approx(0.01 * HARTREE_TO_EV)
    data = analyse(Frontier(text="index occupation energy\n800 2 9\n799 0 12\n"))
    assert data["channels"][0]["gap_ev"] == 3


def test_degenerate_manifold_and_coincident_frontiers(browser):
    text = "\n".join(f"{i} {2 if i % 2 == 0 else 0} 0" for i in range(16))
    reply = _post(browser, "analyze", {"text": text, "window": 8})
    (channel,) = reply["result"]["channels"]
    assert channel["gap_ev"] == 0 and len(channel["warnings"]) == 3
    assert [v["role"] for v in channel["levels"]] == ["homo"] * 8 + ["lumo"] * 8
    ys = [spot["y"] for spot in reply["spots"]]
    assert ys == sorted(ys) and len(set(ys)) == 16 and 0 < ys[0] < ys[-1] < 1


@pytest.mark.parametrize(
    "text",
    [
        "0 2 -2\n1 1 -1\n2 0 1",
        "0 2 -2\n1 0.0001 -1\n2 0 -1e-6",
        "0 1 -4 alpha\n1 0.5 -3 alpha\n2 0 3 alpha",
        "0 2 -1",
        "0 0 -1",
        "0 0 -4\n1 2 -1",
    ],
)
def test_partial_inverted_and_one_sided_tables_withhold_gap(browser, text):
    reply = _post(browser, "analyze", {"text": text})
    (channel,) = reply["result"]["channels"]
    assert channel["warnings"] and channel["homo"] is None and channel["lumo"] is None
    assert channel["gap_ev"] is None and channel["gap_ha"] is None
    svg = base64.b64decode(reply["image"].split(",", 1)[1])
    assert b"Gap withheld" in svg and b"HOMO" not in svg and b"LUMO" not in svg


def test_last_real_output_block_uses_hartree_column():
    text = (_CASES / "freq" / "step1_0.out").read_text()
    data = analyse(Frontier(text=text))
    assert data["status"] == "complete" and "last complete" in data["warnings"][0]
    (channel,) = data["channels"]
    assert channel["count"] == 16 and channel["homo"]["index"] == 4
    assert channel["homo"]["energy_ha"] == -0.164295
    assert channel["lumo"]["energy_ha"] == 0.043931
    assert channel["gap_ev"] == pytest.approx(0.208226 * HARTREE_TO_EV)
    killed = (_CASES / "opt_killed" / "step1_0.out").read_text()
    assert analyse(Frontier(text=killed))["channels"][0]["gap_ev"] is None


def test_spin_output_channels_never_borrow_a_previous_beta():
    for trailer in ["", "*Only the first 1 virtual orbitals were printed.\n"]:
        text = _START + _HEADER + _ALPHA + trailer + _BETA + _END
        data = analyse(Frontier(text=text))
        assert data["status"] == "complete"
        assert [v["gap_ha"] for v in data["channels"]] == [0.25, 0.75]
        broken = analyse(Frontier(text=text + _START + _HEADER + _ALPHA))
        assert broken["status"] == "unconfirmed"
        assert all(v["gap_ha"] is None for v in broken["channels"])


@pytest.mark.parametrize(
    "text",
    [
        _BLOCK,
        _START + _BLOCK,
        _BLOCK + _END,
        _START + _END + _BLOCK + _END,
        _START + _BLOCK + _END + "Next job starting...",
        _START + _BLOCK + _END + _START,
        _START + _BLOCK + _END + _END,
        _START + _BLOCK + "ERROR TERMINATION\n" + _END,
        _START + _BLOCK + "NOT TERMINATED NORMALLY\n",
        _START + _BLOCK + "The optimization did not converge\n" + _END,
        _START + "SCF NOT CONVERGED\n" + _BLOCK + _END,
        _START + _BLOCK + _START + _HEADER + _COLUMNS,
    ],
)
def test_lack_of_run_evidence(text):
    data = analyse(Frontier(text=text))
    assert data["status"] == "unconfirmed" and "withheld" in data["warnings"][-1]
    assert data["channels"][0]["gap_ev"] is None


@pytest.mark.parametrize(
    "text",
    [
        "index occupation energy_lumo",
        '0,2,"-4',
        "index occupation energy",
        "0 2 0\n0 0 1",
        "# comment only",
        "0 2 1\n2 0 4",
        "0 2 0\n1 nan 2",
        "0 2 -1\n1 0 inf",
        "0 2 1e15",
        "0 2 -1 alpha",
        "0 -1 -1",
        "0 1 -1 spin",
        "0 2 -2 restricted\n1 1 -1 beta",
        "-5 2 -1",
        "X" * 257,
        "\x00",
        "0 2 -1\n" * 10_001,
        _HEADER,
        _HEADER + "unrecognized table",
        _HEADER + _COLUMNS + _COLUMNS,
        _HEADER + _BETA,
        _HEADER + _ALPHA + _END,
        _BLOCK + "-1 0 1 27.2114",
        _BLOCK.replace("-13.6057", "13.6057"),
        _BLOCK.replace("1 0", "3 0"),
        _BLOCK.replace("1 0 0 0", "1 0 0"),
    ],
)
def test_malformed_or_ambiguous_input(text):
    with pytest.raises(ConfigError):
        analyse(Frontier(text=text))


def test_orbital_bounds(monkeypatch):
    monkeypatch.setattr(orbital_data, "_MAX", 1)
    with pytest.raises(ConfigError, match="10,000"):
        analyse(Frontier(text=_BLOCK))
    with pytest.raises(ConfigError):
        analyse(Frontier(text="ë" * (5 * 1024**2)))


@pytest.mark.parametrize("action", ["analyze", "export"])
def test_only_local_authenticated_desktop_json(browser, action):
    path = "/api/frontier/" + action
    assert browser.post(path, json={}).status_code == 401
    for overrides in (
        {"headers": {**_HEADERS, "Origin": "https://example.com"}},
        {"base_url": "http://example.com"},
        {"environ_base": {"REMOTE_ADDR": "192.0.2.7"}},
        {"query_string": "token=PRIVATE"},
        {"data": '{"text":"PRIVATE","text":0}', "content_type": "application/json"},
        {"data": "PRIVATE"},
    ):
        opts = {"headers": _HEADERS, "base_url": _SITE}
        if "data" not in overrides:
            opts["json"] = {"text": _TABLE}
        assert browser.post(path, **{**opts, **overrides}).status_code == 400
    _post(_client(False), action, {"text": _TABLE}, 400)
    _post(browser, action, {"unknown": "PRIVATE"}, 400)


@pytest.mark.parametrize(
    "override",
    [{"title": "   "}, {"title": "🤩"}, {"window": 9}, {"window": True}, {"unit": "nm"}],
)
def test_invalid_display_settings(browser, override):
    _post(browser, "analyze", {"text": _TABLE, **override}, 400)


def test_export_only_an_approved_preview_in_session(browser, tmp_path):
    spec = {"text": _TABLE, "title": "Example", "window": 1}
    preview = _post(browser, "analyze", spec)
    req = {
        "spec": spec,
        "folder": str(tmp_path),
        "confirm": True,
        "approval": preview["approval"],
    }
    _post(_client(), "export", req, 400)
    for override in (
        {"confirm": False},
        {"confirm": 1},
        {"folder": "./"},
        {"folder": str(tmp_path / "missing")},
        {"approval": "0" * 64},
        {"spec": dict(spec, window=4)},
        {"spec": dict(spec, title="Changed")},
        {"spec": dict(spec, text=_TABLE + "\n# Changed")},
    ):
        _post(browser, "export", {**req, **override}, 400)
    assert not list(tmp_path.glob("ChemRefine-frontier-*"))
    response = _post(browser, "export", req)
    dest = Path(response["path"])
    assert dest.parent == tmp_path and portable_files.is_private(dest, directory=True)
    assert set(response["files"]) == {p.name for p in dest.iterdir()}
    raw = base64.b64decode(preview["image"].split(",", 1)[1])
    assert (dest / "frontier.svg").read_bytes() == raw
    assert (dest / "frontier.pdf").read_bytes().startswith(b"%PDF")
    with Image.open(dest / "frontier.png") as image:
        assert image.info["dpi"] == pytest.approx((600, 600), abs=0.1)
    assert "PRIVATE" not in (dest / "frontier.json").read_text()
    assert json.loads((dest / "frontier.json").read_bytes()) == {
        "version": "chemrefine.frontier/1",
        "result": preview["result"],
    }
    with (dest / "frontier.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [row["role"] for row in rows] == ["occupied", "homo", "lumo", "virtual"]
    assert float(rows[1]["gap_ev"]) == pytest.approx(3.9)
