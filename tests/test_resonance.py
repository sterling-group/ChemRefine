"""EPR and XAS analysis of bounded synthetic inputs and external table shapes."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from scipy.signal import find_peaks
from test_gui_assets import STATIC, _run_in_node

from chemrefine.gui import resonance
from chemrefine.gui.app import create_app

SITE = "http://127.0.0.1:45311"
HEADERS = {"Origin": SITE, "X-ChemRefine-Token": "test"}
NATIVE_EPR = """MULLIKEN ATOMIC CHARGES AND SPIN POPULATIONS
-----------------------------------------
 0 N  :    0.12    1.21
 1 H  :   -0.12   -0.21
Sum of atomic charges:    0.000000
ELECTRONIC G-MATRIX
The g-matrix:
 2.00210 0.0 0.0
 0.0 2.00450 0.0
 0.0 0.0 2.00591
Nucleus   1H : A:ISTP=    1 I=  0.5 P=1.0 MHz/au**3
A(Tot)     3.0        4.0        5.0   A(iso)=   4.000
****ORCA TERMINATED NORMALLY****
"""
NATIVE_XAS = """ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS
------------------------
Transition Energy Energy Wavelength fosc(D2) D2 DX DY DZ
           (eV) (cm-1) (nm) (au**2) (au) (au) (au)
------------------------
0-1 A -> 1-1 B 7101.1 57274706 0.175 0.050 0.001 0.001 0.0 0.0
0-1 A -> 2-1 B 7111.2 57356170 0.174 0.035 0.003 0.001 0.0 0.0
------------------------
****ORCA TERMINATED NORMALLY****
"""


@pytest.fixture(scope="module")
def client():
    return create_app(token="test", desktop=True, heartbeat=lambda: None).test_client()


def post(client, action, body, code=200):
    r = client.post("/api/resonance/" + action, json=body, headers=HEADERS, base_url=SITE)
    assert r.status_code == code, r.text[:360]
    assert r.cache_control.no_store
    return r.get_json()


def test_isotropic_hyperfine_multiplicity_and_degeneracy():
    spec = resonance.EPR(
        g="2 2 2",
        hyperfine="H1 0.5 28\nH2 0.5 26 28 30",
        populations="H1 1.2\nH2 -0.2",
        derivative=False,
        width=0.1,
    )
    result = resonance.epr(spec)
    assert result["spin_sum"] == pytest.approx(1)
    assert result["projections"] == 4 and result["directions"] == 1
    assert result["hyperfine"][1]["iso"] == 28
    assert result["field_mt"] == pytest.approx(339.376742, abs=0.0001)
    x, y = np.asarray(result["x"]), np.asarray(result["y"])
    peaks = find_peaks(y, height=0.2)[0]
    np.testing.assert_allclose(np.diff(x[peaks]), [1.00027, 1.00027], atol=0.004)
    np.testing.assert_allclose(y[peaks], [0.5, 1, 0.5], atol=0.001)
    derivative = resonance.epr(spec.model_copy(update={"derivative": True}))
    assert abs(sum(derivative["y"])) < 1e-6
    assert np.sign(derivative["y"][peaks[1] - 5]) == 1
    assert np.sign(derivative["y"][peaks[1] + 5]) == -1


def test_epr_matrix_rotation_powder_and_experimental_scale(client):
    spec = {"g": "0 -2.1 0\n2 0 0\n0 0 2.2", "ghz": 9.5}
    r = post(client, "epr", spec)
    assert r["g"] == pytest.approx([2, 2.1, 2.2]) and r["directions"] == 8192
    assert r["mean_g"] == pytest.approx(2.1)
    assert r["x"][0] < 309 and r["x"][-1] > 339
    measured = "\n".join(
        f"{x + 0.01},{y * 3}" for x, y in zip(r["x"][::20], r["y"][::20], strict=True)
    )
    fit = post(client, "epr", dict(spec, experiment=measured, shift=0.01))["comparison"]
    assert fit["scale"] == pytest.approx(3)
    assert fit["correlation"] == pytest.approx(1) and fit["rmse"] < 1e-10


def test_xas_broadening_integrates_strength_and_resolves_fwhm():
    r = resonance.xas(resonance.XAS(table="# eV f\n7120 1.5\n7120 2D-1", width=2.0))
    x, y = np.asarray(r["x"]), np.asarray(r["y"])
    assert (x[1] - x[0]) * sum(y) == pytest.approx(1.7)
    assert r["strength_sum"] == pytest.approx(1.7)
    assert r["peak_ev"] == pytest.approx(7120, abs=1e-4)
    assert np.interp(7121.0, x, y) / max(y) == pytest.approx(0.5, abs=1e-5)
    assert r["rise_ev"] is None


def test_measured_absorption_comparison_and_edge(client):
    spec = {"source": "spectrum", "table": "7101 0\n7102 1\n7103 3\n7104 5\n7105 5.5"}
    measured = "7102,0\n7103,2\n7104,6\n7105,10\n7106,11\n7110,99"
    r = post(client, "xas", dict(spec, experiment=measured, shift=1.0))
    assert r["rise_ev"] == 7103 and r["peak_ev"] == 7105
    assert r["comparison"]["excluded"] == 1 and r["comparison"]["scale"] == 2
    assert r["comparison"]["rmse"] == 0
    post(client, "xas", dict(spec, experiment=measured, shift=100), 400)


def test_native_import_extracts_only_selected_columns(client):
    for kind, text in [("epr", NATIVE_EPR), ("xas", NATIVE_XAS)]:
        source = post(client, "import", {"kind": kind, "text": text})
        assert source["sha256"] == hashlib.sha256(text.encode()).hexdigest()
        data = post(client, kind, source["tables"])
        if kind == "epr":
            assert data["g"] == pytest.approx([2.0021, 2.0045, 2.00591])
            assert data["sites"][1] == {"label": "1H", "population": -0.21}
            assert data["hyperfine"] == [{"label": "1H", "a": [4], "spin": 0.5, "iso": 4}]
        else:
            assert source["tables"]["table"] == "7101.1 0.050\n7111.2 0.035"
            assert data["strength_sum"] == pytest.approx(0.085)
        for invalid in [text + text, text.replace("TERMINATED NORMALLY", "failed")]:
            post(client, "import", {"kind": kind, "text": invalid}, 400)


@pytest.mark.parametrize(
    ("action", "data"),
    [
        ("import", {"kind": "xas", "text": NATIVE_XAS.replace("(eV)", "(a.u.)")}),
        ("import", {"kind": "epr", "text": NATIVE_EPR.replace("A(iso)=", "A")}),
        ("import", {"path": "/tmp/data.out"}),
        ("epr", {"g": "1 2\n3 4"}),
        ("epr", {"g": "0 0 0"}),
        ("epr", {"g": "2 2 2", "ghz": True}),
        ("epr", {"g": "2 2 2", "hyperfine": "H 0.8 4"}),
        ("epr", {"g": "2 2 2", "hyperfine": "H 0.5 2000"}),
        ("epr", {"g": "2 2 2", "hyperfine": "\n".join(f"H{i} 1 5" for i in range(7))}),
        ("epr", {"g": "2 2 2", "populations": "H1 0.2\nH1 0.7"}),
        ("epr", {"g": "2 2 2", "populations": "H1 nan"}),
        ("xas", {"table": "7120,-4"}),
        ("xas", {"table": "7110 1\n7100 1\n7112 1\n7113 4\n7114 3", "source": "spectrum"}),
        ("xas", {"table": "11 1\n10000 1", "width": 0.001}),
        ("xas", {"table": "7100 2 3"}),
        ("xas", {"table": "7111 1e309"}),
    ],
)
def test_invalid_spectrum_inputs(client, action, data):
    post(client, action, data, 400)


def test_resonance_authentication(client):
    url = "/api/resonance/epr"
    assert client.post(url, json={"g": "2 2 2"}, base_url=SITE).status_code == 401
    post(create_app(token="test", desktop=False).test_client(), "epr", {"g": "2 2 2"}, 400)
    post(client, "epr?other=true", {"g": "2 2 2"}, 400)


def test_control_state_invalidation_and_spin_volume_link():
    result = _run_in_node(
        (STATIC / "resonance.js").read_text()
        + """
    (async()=>{
      const r = Object.assign(resonanceStudio(), {
        page:"spectroscopy",desktopMode:true,spectra:{tab:"epr"},
        api:async()=>({kind:"epr",sha256:"abc"}),$nextTick:()=>{},
        visuals:{}, showPage:async p=>{r.page=p;},visualFile:(file,key)=>{r.file=key;},
      });
      r.resonanceRestore();
      await r.resonanceOpen();
      const first=r.resonanceRecords().length;
      r.resonanceEdit(true);
      const after=r.resonanceRecords().length;
      r.resonanceRestore(r.resonanceDraft());
      await r.resonanceCube({target:{files:[{}]}});
      console.log(JSON.stringify([first,after,r.rx.epr.source,r.page,r.file,r.visuals.kind]));
    })();
    """
    )
    assert json.loads(result) == [1, 0, "User tables", "visuals", "cube", "spin"]
