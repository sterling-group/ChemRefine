"""Geometric and correspondence checks for interactive catalog overlays."""

import json

import numpy as np
import pytest

from chemrefine.catalog_models import Observation
from chemrefine.errors import ConfigError
from chemrefine.gui.alignment import align


def _reference() -> Observation:
    """A labelled, asymmetric tetrahedron, including one deuterium."""
    return Observation(
        structure_id="ref",
        symbols=("C", "O", "H", "H"),
        atom_ids=("carbon", "oxygen", "protium", "deuterium"),
        isotopes=(13, 0, 0, 2),
        positions_angstrom=((0, 0, 0), (2, 0, 0), (0, 1, 0), (0, 0, 1)),
    )


def _mobile(shift: float = 0.0) -> Observation:
    """Rotate 90° about Z, translate by (4, -2, 3) and reorder the atoms."""
    return Observation(
        structure_id="test",
        symbols=("H", "C", "H", "O"),
        atom_ids=("protium", "carbon", "deuterium", "oxygen"),
        isotopes=(0, 13, 2, 0),
        positions_angstrom=((3, -2, 3), (4, -2, 3), (4, -2, 4 + shift), (4, 0, 3)),
    )


def test_exact_superposition_by_id_and_json_round_trip():
    ref, mobile = _reference(), _mobile()
    original = (ref.model_dump_json(), mobile.model_dump_json())
    data = align(ref, mobile)
    assert data["mapping"] == [2, 4, 1, 3]
    assert data["symbols"] == ["C", "O", "H", "H"]
    assert data["subset"] is None and data["distance"] is None
    np.testing.assert_allclose(data["aligned"], ref.positions_angstrom, atol=1e-12)
    np.testing.assert_array_equal(data["reference"], ref.positions_angstrom)
    assert data["fit_rmsd"] == data["rmsd"] < 1e-12
    assert data["max_displacement"] < 1e-12
    assert (ref.model_dump_json(), mobile.model_dump_json()) == original
    assert json.loads(json.dumps(data, allow_nan=False)) == data


@pytest.mark.parametrize("shift", [0.6, -0.3])
def test_subset_rmsd_all_atom_rmsd_and_signed_pair_delta(shift):
    ref = _reference().model_copy(update={"atom_ids": None})
    current = _mobile(shift)
    data = align(ref, current, mapping=[2, 4, 1, 3], subset=[1, 3, 2], pair=[1, 4])
    assert data["subset"] == [1, 3, 2]
    assert data["displacements"] == pytest.approx([0, 0, 0, abs(shift)])
    assert data["max_displacement"] == pytest.approx(abs(shift))
    assert data["fit_rmsd"] < 1e-12
    assert data["rmsd"] == pytest.approx(abs(shift) / 2)
    metric = data["distance"]
    assert metric["pair"] == [1, 4]
    assert metric["before"] == 1
    assert metric["after"] == pytest.approx(1 + shift)
    assert metric["delta"] == pytest.approx(shift)


def test_enantiomer_cannot_be_reflected_into_a_match():
    ref = _reference()
    xyz = np.array(ref.positions_angstrom)
    xyz[:, 2] *= -1
    mirror = ref.model_copy(update={"positions_angstrom": tuple(map(tuple, xyz.tolist()))})
    data = align(ref, mirror)
    aligned = np.array(data["aligned"])
    assert data["rmsd"] > 0.1
    assert np.linalg.det(aligned[1:] - aligned[0]) == pytest.approx(-2)


def test_one_atom_and_antiparallel_diatomic():
    single = Observation(structure_id="atom", symbols=("He",), positions_angstrom=((8, 9, 0),))
    origin = single.model_copy(update={"positions_angstrom": ((0, 0, 0),), "isotopes": (0,)})
    assert align(single, origin, mapping=[1])["aligned"] == [[8, 9, 0]]
    diatomic = Observation(
        structure_id="pair", symbols=("H", "F"), positions_angstrom=((0, 0, 0), (1, 0, 0))
    )
    reverse = diatomic.model_copy(update={"positions_angstrom": ((15, 3, 2), (14, 3, 2))})
    assert align(diatomic, reverse, mapping=[1, 2])["rmsd"] < 1e-12
    with pytest.raises(ConfigError, match="distinct fit atoms"):
        align(
            diatomic,
            reverse.model_copy(update={"positions_angstrom": ((0, 0, 0),) * 2}),
            mapping=[1, 2],
        )


@pytest.mark.parametrize("mapping", [[1, 2], [1, 2, 3, 3], [1, 4, 2, 3], [2, 4, 3, 1]])
def test_mapping_must_be_complete_unique_and_preserve_elements_and_isotopes(mapping):
    with pytest.raises(ConfigError):
        align(_reference(), _mobile(), mapping=mapping)


@pytest.mark.parametrize("ids", [None, ("carbon", "oxygen", "protium", "other")])
def test_same_elements_in_same_order_do_not_establish_atom_correspondence(ids):
    ref = _reference()
    other = ref.model_copy(update={"atom_ids": ids})
    with pytest.raises(ConfigError, match="mapping"):
        align(ref, other)
    assert align(ref, other, mapping=[1, 2, 3, 4])["rmsd"] < 1e-12


@pytest.mark.parametrize(
    "params",
    [
        {"subset": [1, 2]},
        {"subset": []},
        {"subset": [4, 3, 0]},
        {"pair": [1]},
        {"pair": [2, 2]},
        {"pair": [1, 2, 3]},
        {"pair": [1, 5]},
        {"pair": [True, 2]},
        {"mapping": [2, 4, 1.0, 3]},
    ],
)
def test_invalid_indices(params):
    with pytest.raises(ConfigError):
        align(_reference(), _mobile(), **params)


@pytest.mark.parametrize(
    "xyz",
    [
        ((0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)),
        ((0, 0, 0), (1, 0, 0), (2, 1e-14, 0), (3, 0, 0)),
        ((1, 1, 1),) * 4,
        ((0, 0, float("inf")),) * 4,
        ((0, float("nan"), 0),) * 4,
        ((0, 0, 1e100),) * 4,
        ((0, 0, 0),) * 3,
        ((0, 0),) * 4,
        ((0, 0, 1), (1,), (3, 0, 0), (0, 0, 1)),
    ],
)
def test_unstable_or_malformed_geometries(xyz):
    ref = _reference()
    with pytest.raises(ConfigError):
        align(ref, ref.model_copy(update={"positions_angstrom": xyz}))


def test_cell_periodic_and_oversized_inputs():
    ref = _reference()
    for update in ({"pbc": (False, False, True)}, {"cell_angstrom": np.eye(3).tolist()}):
        with pytest.raises(ConfigError, match="isolated"):
            align(ref.model_copy(update=update), ref)
    many = Observation(
        structure_id="large", symbols=("He",) * 1501, positions_angstrom=((0, 0, 0),) * 1501
    )
    for current in (ref, many):
        with pytest.raises(ConfigError, match="atom count"):
            align(many, current)


def test_svd_failure_reports_an_actionable_error(monkeypatch):
    def failed(*args):
        raise np.linalg.LinAlgError("not a public message")

    monkeypatch.setattr(np.linalg, "svd", failed)
    with pytest.raises(ConfigError, match="Check the fit atoms"):
        align(_reference(), _mobile())
