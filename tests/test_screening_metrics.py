"""Analytic reference cases for the geometry-only catalyst descriptors."""

import math

import numpy as np
import pytest

from chemrefine.errors import ConfigError
from chemrefine.gui import screening_metrics as met


def test_union_clipping_quadrants_and_grid_axes():
    center = np.zeros((1, 3))
    full = met.occupancy(center, np.array([3.0]), 2, 80)
    assert full["percent"] == pytest.approx(100)
    assert full["map"][0][0] is None
    assert all(q == pytest.approx(100) for q in full["quadrants"].values())
    # Two coincident atoms and a third completely outside the sphere.
    r = met.occupancy(
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [3.5, 0.0, 0.0]]), np.ones(3), 2, 120
    )
    assert r["percent"] == pytest.approx(12.5, abs=0.03)
    assert r["occupied_a3"] == pytest.approx(4 * math.pi / 3, abs=0.012)
    # A lens of two equal spheres separated by one radius has volume 5π/12.
    r = met.occupancy(np.array([[0.0, 0.0, 1.0]]), np.ones(1), 1, 120)
    assert r["percent"] == pytest.approx(31.25, abs=0.02)
    r = met.occupancy(np.array([[0.8, -0.8, 0]]), np.array([0.5]), 2, 80)
    assert r["quadrants"]["SE"] > 0
    assert sum(r["quadrants"].values()) == pytest.approx(r["quadrants"]["SE"])
    assert r["map"][23][56] > 0
    assert r["map"][56][23] == 0
    with pytest.raises(ConfigError):
        met.occupancy(center, np.ones(1), 2, 51)


def test_cone_fixed_axis_and_inapplicable_geometries():
    axis = np.array([1.0, 0, 0])
    atom = np.array([[2.0, 0, 0]])
    assert met.cone(atom, np.ones(1), axis)["degrees"] == pytest.approx(60)
    assert met.cone(atom, np.ones(1) * 2, axis)["degrees"] is None
    assert met.cone(atom, np.ones(1), -axis)["degrees"] is None


def test_angular_overlap_reference_multiplets_and_rotation_invariance():
    o = np.vstack([np.eye(3), -np.eye(3)])
    theta = 0.7
    u, v = math.sin(theta), math.cos(theta)
    rot = np.array([[v, 0, u], [0, 1, 0], [-u, 0, v]])
    for directions in (o, o @ rot):
        f = met.field(directions, 0)
        assert [x["count"] for x in f["levels"]] == [3, 2]
        assert [x["energy"] for x in f["levels"]] == pytest.approx([-1.2, 1.8])
        assert met.field(directions, 0.2)["span"] == pytest.approx(3 - 4 * 0.2)
        for level in f["levels"]:
            assert sum(level["mix"].values()) == pytest.approx(1.0)
    td = met.field(np.array([[1.0, 1, 1], [1, -1, -1], [-1, -1, 1], [-1, 1, -1]]), 0)
    assert [x["count"] for x in td["levels"]] == [2, 3]
    assert td["span"] == pytest.approx(4 / 3)
    assert met.populations(6, 5) == [2, 1, 1, 1, 1]
    assert met.populations(6, 1) == [2, 2, 2, 0, 0]
    assert met.populations(6, 4) == met.populations(9, 4) == met.populations(6, None) == []
