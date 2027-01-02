"""Offline calculations, phase-consistent pairs and guarded desktop orbital fields."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from chemrefine.engines.pyscf import orbital
from chemrefine.gui import orbital_lab, orbital_run
from chemrefine.gui.app import create_app
from chemrefine.gui.visual_fields import FieldFile, field_data
from chemrefine.quantities import BOHR_TO_ANGSTROM, HARTREE_TO_EV

_SITE = "http://127.0.0.1:42591"
_HEADERS = {"Origin": _SITE, "X-ChemRefine-Token": "session"}


@pytest.fixture
def desktop(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CHEMREFINE_HOME", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    return create_app(token="session", desktop=True).test_client()


def post(client, route, body, status=200):
    response = client.post("/api/orbital-lab/" + route, json=body, headers=_HEADERS, base_url=_SITE)
    assert response.status_code == status, response.text[:160]
    assert response.cache_control.no_store
    return response.get_json()


def sample(client, series, key):
    result = post(client, "field", {"token": series["token"], "key": key})
    info = json.loads(result["receipt"])
    data = base64.b64decode(result["data"], validate=True)
    assert info["field"] == key and info["digest"] == hashlib.sha256(data).hexdigest()
    return np.frombuffer(data, dtype="<f4").reshape(info["shape"]), info


def test_water_occupations_electron_density_and_excitation(desktop):
    """The entire finite basis is sampled, so summing occupied MO squares is exact."""
    water = post(desktop, "example", {"example": "water"})
    assert water["source"] == "example"
    s = water["settings"]
    assert s["energy_hartree"] == pytest.approx(-74.962946656539)
    channels = water["levels"]["channels"]
    assert len(channels) == 1 and channels[0]["spin"] == "restricted"
    homo, lumo = channels[0]["homo"], channels[0]["lumo"]
    assert (homo["index"], lumo["index"]) == (4, 5)
    assert channels[0]["gap_ev"] == pytest.approx(
        (lumo["energy_ha"] - homo["energy_ha"]) * HARTREE_TO_EV
    )
    density, info = sample(desktop, water, "density")
    assert info["units"] == pytest.approx(np.array(s["spacing_bohr"]) * BOHR_TO_ANGSTROM)
    assert info["origin"] == pytest.approx(np.array(s["origin_bohr"]) * BOHR_TO_ANGSTROM)
    assert density.shape == (32, 32, 32)
    occupied = [sample(desktop, water, "restricted-" + str(i))[0] for i in range(5)]
    virtual = [sample(desktop, water, "restricted-" + str(i))[0] for i in range(5, 7)]
    np.testing.assert_allclose(
        2 * np.sum(np.square(occupied), axis=0), density, rtol=4e-7, atol=1e-8
    )
    transition = water["transition"]
    assert transition["energy_ev"] == pytest.approx(13.19953462362)
    assert transition["root"] == 1
    pair = transition["pairs"][0]
    assert pair["weight"] == pytest.approx(1)
    for name, mos in [("hole", occupied), ("particle", virtual)]:
        grid, _ = sample(desktop, water, name + "-0")
        expected = np.einsum("i,ijkl->jkl", pair[name], np.array(mos))
        np.testing.assert_allclose(grid, expected, atol=1e-7)
    assert "spin" not in water["available"]


def test_oh_spin_sign_and_total_density(desktop):
    radical = post(desktop, "example", {"example": "radical"})
    assert [v["spin"] for v in radical["levels"]["channels"]] == ["alpha", "beta"]
    assert radical["settings"]["s2"] == pytest.approx(0.7532619431)
    assert radical["transition"] is None
    a, b = [
        np.sum(
            np.square([sample(desktop, radical, f"{spin}-{i}")[0] for i in range(count)]), axis=0
        )
        for spin, count in [("alpha", 5), ("beta", 4)]
    ]
    rho, _ = sample(desktop, radical, "density")
    spin, info = sample(desktop, radical, "spin")
    assert info["minimum"] < 0 < info["maximum"]
    np.testing.assert_allclose(a + b, rho, rtol=4e-7, atol=1e-8)
    np.testing.assert_allclose(a - b, spin, atol=5e-6)
    for key in ["hole-0", "restricted-4", "potential", "../../other"]:
        post(desktop, "field", {"token": radical["token"], "key": key}, 400)


def test_pair_weights_reconstruction_degeneracy_and_sign():
    matrix = np.array([[1.0, -3.0, 4.0], [-3.0, 0.0, 1.0]])
    result = orbital.transition_pairs(matrix)
    pairs = result["pairs"]
    weights = np.array([p["weight"] for p in pairs])
    assert weights.sum() == pytest.approx(1.0)
    assert weights[0] > weights[1] > 0
    left, right = (np.array([p[k] for p in pairs]) for k in ("hole", "particle"))
    np.testing.assert_allclose(left @ left.T, np.eye(2), atol=1e-10)
    np.testing.assert_allclose(right @ right.T, np.eye(2), atol=1e-10)
    np.testing.assert_allclose(
        left.T @ np.diag(np.sqrt(weights)) @ right * result["norm"], matrix, atol=1e-10
    )
    assert all(v[abs(v).argmax()] >= 0 for v in left)
    assert all(p["degenerate"] for p in orbital.transition_pairs(np.eye(2))["pairs"])
    assert len(orbital.transition_pairs([[1, 2], [2, 4]])["pairs"]) == 1
    with pytest.raises(ValueError):
        orbital.transition_pairs(np.array([[1j]]))


def test_matrix_and_guards(desktop):
    matrix = "0.6,0\n0 0.8"
    r = post(desktop, "matrix", {"matrix": matrix})
    assert r["digest"] == hashlib.sha256(matrix.encode()).hexdigest()
    assert [p["weight"] for p in r["pairs"]] == pytest.approx([0.64, 0.36])
    assert "token" not in r and "fields" not in r
    for text in ["", "0 0", "1 2\n3", "1 2j", "2,NaN", "inf", "1,,2", "1 " * 129]:
        post(desktop, "matrix", {"matrix": text}, 400)
    post(desktop, "matrix", {"matrix": "1", "path": "/tmp"}, 400)


def test_esp_roundtrip_cube_and_provenance(desktop, tmp_path):
    series = post(desktop, "example", {"example": "water"})
    pick = {"token": series["token"], "key": "esp"}
    data = post(desktop, "field", pick)
    receipt = json.loads(data["receipt"])
    assert receipt["span"] == 0.05
    assert data["data"] == post(desktop, "field", {**pick, "key": "density"})["data"]
    potential = np.frombuffer(base64.b64decode(data["potential"]), dtype="<f4")
    assert potential.min() < 0 < potential.max()
    body = {**pick, "folder": str(tmp_path)}
    post(desktop, "export", body, 400)
    post(desktop, "export", {**body, "confirm": False}, 400)
    folder = Path(post(desktop, "export", {**body, "confirm": True})["path"])
    record = json.loads((folder / "orbitals.json").read_text())
    assert "token" not in record and "data" not in record["field"]
    assert record["field"] == receipt
    assert (folder / "orbitals.csv").read_text().splitlines()[
        0
    ] == "index,occupation,energy_ha,spin"
    check = field_data(
        FieldFile(
            kind="esp",
            cube=(folder / "orbitals.cube").read_text(),
            potential=(folder / "orbitals.potential.cube").read_text(),
        )
    )
    assert check["data"] == data["data"] and check["potential"] == data["potential"]
    assert check["origin"] == pytest.approx(receipt["origin"])
    assert check["units"] == pytest.approx(receipt["units"])


def test_results_are_window_scoped_and_bounded(desktop):
    body = {"example": "water"}
    previous = post(desktop, "example", body)
    pick = {"token": previous["token"], "key": "density"}
    post(create_app(token="session", desktop=True).test_client(), "field", pick, 400)
    for _ in range(2):
        post(desktop, "example", body)
    post(desktop, "field", pick, 400)
    post(create_app(token="session", desktop=False).test_client(), "example", body, 400)
    for headers, status in [({}, 401), ({**_HEADERS, "Origin": "https://other.test"}, 400)]:
        res = desktop.post("/api/orbital-lab/example", json=body, base_url=_SITE, headers=headers)
        assert res.status_code == status


def test_run_binds_approval_to_all_settings_and_expires(desktop, monkeypatch):
    data = json.loads(gzip.decompress((orbital_lab._DATA / "lab-water.json.gz").read_bytes()))
    spec = data["spec"]
    versions = []

    def fake(request, version):
        assert request == spec
        versions.append(version)
        return data["result"] if version else {"engine_version": "test"}

    monkeypatch.setattr(orbital_run, "run_worker", fake)
    invalid_options: list[dict[str, object]] = [
        {"depth": 7},
        {"grid": 256},
        {"root": 6},
        {"potential": 1},
        {"grid": 32.0},
        {"path": "no"},
    ]
    for invalid in invalid_options:
        post(desktop, "review", {**spec, "lab": {**spec["lab"], **invalid}}, 400)
    post(desktop, "review", {**spec, "multiplicity": 3}, 400)
    assert not versions
    approval = post(desktop, "review", spec)["approval"]
    body = {**spec, "confirm": True, "approval": approval}
    post(desktop, "run", {**body, "lab": {**spec["lab"], "grid": 64}}, 400)
    post(desktop, "run", {**body, "confirm": False}, 400)
    post(desktop, "run", {**body, "approval": "bad"}, 400)
    run = post(desktop, "run", body)
    assert run["source"] == "local" and run["spec"] == spec
    post(desktop, "run", body, 400)
    next_token = post(desktop, "review", spec)["approval"]
    with monkeypatch.context() as context:
        now = orbital_lab.time.monotonic()
        context.setattr(orbital_lab.time, "monotonic", lambda: now + 301)
        post(desktop, "run", {**body, "approval": next_token}, 400)
    assert versions == [None, "test", None]


def test_field_worker_chooses_requested_root_and_preserves_joint_phase(monkeypatch):
    """Small analytic AO model, independent of an installed quantum engine."""
    from types import SimpleNamespace

    n = 32
    coordinates = np.linspace(-1.0, 1.0, n**3)
    cube = SimpleNamespace(
        boxorig=np.zeros(3), box=np.diag([2.0, 2.0, 2.0]), get_coords=lambda: coordinates[:, None]
    )

    def basis(points):
        return np.column_stack((np.ones(len(points)), points[:, 0], points[:, 0] ** 2))

    mol = SimpleNamespace(spin=0, eval_gto=lambda label, points: basis(points))
    dm = np.diag([2.0, 0.0, 0.0])
    mf = SimpleNamespace(
        mol=mol,
        mo_energy=np.array([-0.3, 0.2, 0.4]),
        mo_occ=np.array([2.0, 0.0, 0.0]),
        mo_coeff=np.eye(3),
        make_rdm1=lambda: dm,
    )
    td = SimpleNamespace(
        e=np.array([0.5, 0.7]),
        converged=[True, True],
        kernel=lambda: None,
        xy=[(np.array([[1.0, 0.0]]), 0), (np.array([[-0.6, 0.8]]), 0)],
    )

    def potential(molecule, filename, density, **kwargs):
        assert molecule is mol and filename == "potential.cube"
        assert kwargs["nx"] == kwargs["ny"] == kwargs["nz"] == n
        assert density is dm
        return coordinates**2

    modules = {
        "pyscf.tdscf": SimpleNamespace(TDA=lambda ref: td),
        "pyscf.tools.cubegen": SimpleNamespace(Cube=lambda *_a, **_kw: cube, mep=potential),
    }
    monkeypatch.setattr(orbital, "importlib", SimpleNamespace(import_module=modules.__getitem__))
    spec = {"grid": n, "depth": 1, "root": 2, "potential": True}
    result = orbital._lab_fields(mf, spec, HARTREE_TO_EV)
    assert result["transition"]["energy_ev"] == pytest.approx(0.7 * HARTREE_TO_EV)
    assert td.singlet and td.nstates == 2
    grids = {
        k: np.frombuffer(base64.b64decode(v), dtype="<f4") for k, v in result["fields"].items()
    }
    assert "restricted-2" not in grids  # outside the requested display window
    np.testing.assert_allclose(grids["hole-0"], 1.0)
    np.testing.assert_allclose(
        grids["particle-0"], -0.6 * coordinates + 0.8 * coordinates**2, atol=1e-7
    )
    np.testing.assert_allclose(grids["density"], 2.0)
    np.testing.assert_allclose(grids["potential"], coordinates**2, atol=1e-7)
    td.converged[1] = False
    with pytest.raises(orbital.Refusal, match="did not converge"):
        orbital._lab_fields(mf, spec, HARTREE_TO_EV)
