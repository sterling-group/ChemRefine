"""Analytic and negative controls for the authenticated desktop electronic analyses."""

from __future__ import annotations

import base64
import hashlib
import json

import numpy as np
import pytest

from chemrefine.errors import ConfigError
from chemrefine.gui.app import create_app
from chemrefine.gui.bonding_tables import table_data
from chemrefine.quantities import BOHR_TO_ANGSTROM, HARTREE_TO_KCALMOL

_SITE = "http://127.0.0.1:42731"
_HEADERS = {"Origin": _SITE, "X-ChemRefine-Token": "session"}
_QTAIM = "point,rho,lambda1,lambda2,lambda3\n"
_OCC = "orbital,occupation\n"
_NBO = "donor,acceptor,e2_kcal,gap_ha,fock_ha\n"
_STRAIN = "coordinate,ab_ha,a_ha,b_ha,a_ref_ha,b_ref_ha\n"
_FUKUI = "atom,q_minus,q_n,q_plus\n"
_NOCV = "channel,nu,orbital_kcal\n"
_CC = "state,t1,d1\n"


@pytest.fixture
def client(tmp_path, monkeypatch):
    for key in ["HOME", "CHEMREFINE_HOME", "MPLCONFIGDIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME"]:
        monkeypatch.setenv(key, str(tmp_path))
    return create_app(token="session", desktop=True, heartbeat=lambda: None).test_client()


def _post(client, path, body, status=200):
    reply = client.post("/api/" + path, base_url=_SITE, headers=_HEADERS, json=body)
    assert reply.status_code == status, reply.text[:300]
    assert reply.cache_control.no_store
    assert "PRIVATE" not in reply.text
    return reply.get_json()


def test_session_only_and_single_section(client):
    text = """PRIVATE
SECOND ORDER PERTURBATION THEORY ANALYSIS OF FOCK MATRIX IN NBO BASIS
Donor NBO / Acceptor NBO   E(2)    E(j)-E(i)   F(i,j)
  2. BD ( 1) C 1 - H 2 / 12. BD*( 1) C 3 - H 4  2.45 1.14 -0.04
  7. LP ( 1) O 5       / 11. BD*( 1) C 3 - H 9  9.12 0.82  0.07
"""
    body = {"kind": "nbo", "text": text}
    assert client.post("/api/bonding/table", json=body, base_url=_SITE).status_code == 401
    assert client.post("/api/bonding/table", headers=_HEADERS, json=body).status_code == 400
    data = _post(client, "bonding/table", body)
    assert data["rows"][0] == ["2. BD ( 1) C 1 - H 2 → 12. BD*( 1) C 3 - H 4", 2.45, 1.14, -0.04]
    assert data["metrics"]["Largest E(2)"] == 9.12
    assert data["digest"] == hashlib.sha256(text.encode()).hexdigest()
    _post(client, "bonding/table", dict(body, path="/private"), 400)
    _post(client, "bonding/table", dict(body, text=text + text), 400)


def test_bcp_signatures_and_ellipticity():
    text = (
        _QTAIM
        + """A,.1,-4,-2,-1
B,.2,-6,-2,1
C,.3,-3,1,2
D,.4,1,2,3
E,.5,-2,0,2
"""
    )
    data = table_data("qtaim", text)
    assert data["rows"][1] == ["B", 0.2, -7.0, 2.0, -6.0, -2.0, 1.0, "Bond"]
    assert [row[-1] for row in data["rows"]] == ["Attractor", "Bond", "Ring", "Cage", "Degenerate"]
    assert data["numeric"] == [1, 2, 3, 4, 5, 6]
    assert data["metrics"]["Bond CPs"] == 1


def test_activation_strain_keeps_reference_and_path_orientation():
    result = table_data("strain", _STRAIN + "3,-3,-1,-2,-1,-2\n1,-2.95,-.95,-1.95,-1,-2")
    assert result["metrics"]["Peak coordinate"] == "1.0"
    assert result["rows"][1][1:] == pytest.approx(
        np.array([0.05, 0.1, -0.05, 0.05, 0.05]) * HARTREE_TO_KCALMOL
    )


def test_condensed_vertical_charge_differences_and_paired_occupations():
    data = table_data("fukui", _FUKUI + "O,0.3,-0.2,-0.1\nC,0.7,0.2,-0.9")
    assert data["rows"][0][1:5] == pytest.approx([-0.1, 0.5, -0.6, 0.2])
    assert data["metrics"]["Largest f⁺"] == "C"
    occ = table_data("occupations", "\ufefforbital\toccupation\nA\t2\nB\t1D0\nC\t0")
    assert list(occ["metrics"].values()) == [3, 1]
    cc = table_data("cc", _CC + "A,.01,.02\nB,.03,.01")
    assert cc["metrics"] == {"Max T1": 0.03, "Max D1": 0.02}


def test_eda_residual_and_nocv_sum():
    text = "state,electrostatic,pauli,orbital,dispersion,interaction\n"
    eda = table_data("eda", text + '"a, b",-15,19,-6,-1,-3.2\nC,-20,21,-8,-2,-9')
    assert eda["rows"][0][0] == "a, b"
    assert eda["rows"][0][-2:] == pytest.approx([-3, -0.2])
    assert eda["metrics"]["Max |residual|"] == pytest.approx(0.2)
    pairs = table_data("nocv", _NOCV + "sigma,.5,-7.5\npi,.2,-.5")
    assert pairs["rows"][1] == ["pi", -0.5, 0.2]
    assert pairs["metrics"]["Σ ΔEorb"] == -8


@pytest.mark.parametrize(
    ("kind", "text"),
    [
        ("nan", "x,y\nA,1"),
        ("nbo", "1. LP O / incomplete"),
        ("nbo", "not a table"),
        ("nbo", _NBO + "LP,BD*,-1,.2,0"),
        ("nbo", _NBO + "LP,BD*,2,0,0"),
        ("qtaim", _QTAIM + "C,1,1,0,2"),
        ("qtaim", _QTAIM + "C,1,-1,-1e-320,2"),
        ("occupations", " "),
        ("occupations", _OCC + 'A,"1.0'),
        ("occupations", _OCC + "A,2.1"),
        ("occupations", _OCC + "A,1\nA,2"),
        ("occupations", _OCC + ",1"),
        ("occupations", _OCC + "A"),
        ("occupations", _OCC + "A,NaN"),
        ("occupations", "occupation,orbital\n1,A"),
        ("nocv", _NOCV + "A,-.1,-2"),
        ("strain", _STRAIN + "1,0,0,0,0,0"),
        ("strain", _STRAIN + "1,0,0,0,0,0\n2,0,0,0,0,1"),
        ("strain", _STRAIN + "1,0,0,0,0,0\n3,0,0,0,0,0\n2,0,0,0,0,0"),
        ("fukui", _FUKUI + "A,0,0,.2"),
        ("cc", _CC + "A,-.1,.1"),
    ],
)
def test_reject_invalid_records(kind, text):
    with pytest.raises(ConfigError):
        table_data(kind, text)


def _cube(values, coord=0, angstrom=False, datasets=1):
    n = len(values)
    step = BOHR_TO_ANGSTROM if angstrom else 1
    count = -n if angstrom else n
    header = f"""PRIVATE
X Y Z
1 0 0 0 {datasets}
{count} {step} 0 0
{count} 0 {step} 0
{count} 0 0 {step}
1 1 {coord} 0 0
"""
    return header + " ".join(str(v) for v in np.repeat(values.flatten(), datasets))


def _floats(response, key="data"):
    shape = json.loads(response["receipt"])["shape"]
    return np.frombuffer(base64.b64decode(response[key]), dtype="<f4").reshape(shape)


def _axes():
    a = np.arange(-2, 3)
    return np.meshgrid(a, a, a, indexing="ij")


def test_nci_matches_quadratic_density_on_bohr_and_angstrom_axes(client):
    x, y, z = _axes()
    rho = 0.025 - 0.001 * (x**2 + y**2) + 0.0005 * z**2
    for flag in [True, False]:
        r = _post(client, "bonding/field", {"kind": "nci", "cube": _cube(rho, angstrom=flag)})
        assert _floats(r, "potential") == pytest.approx(-rho)
        expected = 0.002 / (2 * (3 * np.pi**2) ** (1 / 3) * 0.024 ** (4 / 3))
        assert _floats(r)[3, 2, 2] == pytest.approx(expected, rel=1e-5)
        assert _floats(r)[2, 2, 2] == pytest.approx(0)
        assert r["scatter"]["count"] == 125


def test_nci_real_bundled_series_and_synthetic_example(client):
    data = _post(client, "orbital-lab/example", {"example": "water"})
    result = _post(client, "bonding/field", {"lab": data["token"], "kind": "nci"})
    info = json.loads(result["receipt"])
    assert data["token"] not in result["receipt"]
    assert info["minimum"] < info["level"] < 2.5
    assert info["calculation"]["basis"] == data["settings"]["basis"]
    demo = _post(client, "bonding/field", {"kind": "nci", "demo": True})
    assert json.loads(demo["receipt"])["source"] == "Synthetic Gaussian pair"
    assert _floats(demo, "potential")[24, 24, 24] < 0
    assert len(demo["scatter"]["points"]) == 4000
    _post(client, "bonding/field", {"lab": "0" * 32, "kind": "nci"}, 400)


def test_igmh_partitioned_gradients_and_import(client):
    x, y, z = _axes()
    a = 0.02 + 0.002 * x - 0.0005 * (x**2 + y**2 + z**2)
    b = 0.02 - 0.002 * x - 0.0005 * (x**2 + y**2 + z**2)
    body = {"kind": "igmh", "cube": _cube(a), "partner": _cube(b), "fragments": True}
    r = _post(client, "bonding/field", body)
    assert _floats(r)[2, 2, 2] == pytest.approx(0.004)
    assert _floats(r, "potential") == pytest.approx(-(a + b))
    imp = _post(
        client,
        "bonding/field",
        {"kind": "igmh", "cube": _cube(_floats(r)), "partner": _cube(_floats(r, "potential"))},
    )
    assert np.array_equal(_floats(imp), _floats(r))
    assert json.loads(imp["receipt"])["span"] == 0.03


@pytest.mark.parametrize("kind", ["elf", "lol"])
def test_localization_positive_kinetic_convention_and_tail(client, kind):
    x, y, z = _axes()
    rho = 0.02 + x * 0.005
    hom = 0.3 * (3 * np.pi**2) ** (2 / 3) * rho ** (5 / 3)
    kinetic = 1.5 * hom + 0.005**2 / (8 * rho) + 0.0001 * (y**2 + z**2)
    response = _post(
        client, "bonding/field", {"kind": kind, "cube": _cube(rho), "partner": _cube(kinetic)}
    )
    grid = _floats(response)
    expected = 1 / (1 + 1.5**2) if kind == "elf" else 1 / (1 + kinetic[2, 2, 2] / hom[2, 2, 2])
    assert grid[2, 2, 2] == pytest.approx(expected)
    assert "second_digest" in response["receipt"] and '"second":' not in response["receipt"]
    imp = _post(client, "bonding/field", {"kind": kind, "cube": _cube(grid)})
    assert np.array_equal(_floats(imp), grid)
    tail = rho.copy()
    tail[0] = 0
    assert (
        _floats(
            _post(
                client,
                "bonding/field",
                {"kind": kind, "cube": _cube(tail), "partner": _cube(kinetic)},
            )
        )[0].max()
        == 0
    )


def test_nocv_lobe_integrals(client):
    x, _, _ = _axes()
    data = _post(client, "bonding/field", {"kind": "nocv", "cube": _cube(x * 0.01)})
    receipt = json.loads(data["receipt"])
    assert receipt["gain"] == pytest.approx(0.75)
    assert receipt["loss"] == pytest.approx(0.75)
    assert data["scatter"] is None and data["potential"] is None


def test_grid_errors(client):
    x, _, _ = _axes()
    cube = _cube(x + 3)
    rho = _cube(0.01 + x * 0.001)
    for body in [
        {"kind": "unknown"},
        {"kind": "nci", "demo": True, "cube": rho},
        {"kind": "elf", "fragments": True, "cube": rho},
        {"kind": "igmh", "cube": rho},
        {"kind": "nocv", "partner": rho, "cube": rho},
        {"kind": "elf", "partner": _cube(x + 3, coord=1), "cube": rho},
        {"kind": "lol", "cube": _cube(x + 3, datasets=2)},
        {"kind": "nci", "cube": _cube(np.arange(8).reshape(2, 2, 2))},
        {"kind": "nci", "cube": cube},
        {"kind": "nci", "cube": _cube((x + 3) * 1e-7)},
        {"kind": "elf", "cube": cube},
        {"kind": "elf", "cube": _cube((x + 3) * 1e-11), "partner": cube},
    ]:
        _post(client, "bonding/field", body, 400)
