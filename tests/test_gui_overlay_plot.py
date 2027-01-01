"""Export aligned structures and measurements without recomputing a study."""

from io import BytesIO
from xml.etree import ElementTree

import numpy as np
import pytest
from PIL import Image

from chemrefine.catalog_models import Observation
from chemrefine.errors import ConfigError
from chemrefine.gui import overlay_plot
from chemrefine.gui.alignment import align


def example(**fields):
    """Move the fourth atom by 0.7 Å along Z after fitting the other three."""
    ref = Observation(
        structure_id="fixed",
        symbols=("C", "H", "H", "H"),
        positions_angstrom=((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)),
    )
    mobile = ref.model_copy(
        update={"positions_angstrom": (*ref.positions_angstrom[:3], (0, 0, 1.7))}
    )
    data = align(ref, mobile, mapping=[1, 2, 3, 4], subset=[1, 2, 3], pair=[1, 4])
    data.update(
        title="Overlay",
        reference_name="A",
        current_name="B",
        yaw=60,
        pitch=25,
        arrows=True,
        labels=True,
    )
    data.update(fields)
    return data


def svg(data):
    raw = overlay_plot.render(data, "svg")
    root = ElementTree.fromstring(raw)
    return raw, [el.text or "" for el in root.findall(".//{*}text")]


def test_vector_labels_and_signed_distances():
    data = example(title="Overlay $x^2$ <script /> & control")
    raw, text = svg(data)
    assert not ElementTree.fromstring(raw).findall(".//{*}image")
    assert b"<script" not in raw and data["title"] in text
    assert b"#c45426" in raw and b"#087f83" in raw
    assert {
        "Reference · A",
        "Current · B",
        "RMSD · all atoms",
        "RMSD · fit atoms",
        "Maximum shift",
        "C1",
        "H4",
        "0.350 Å",
        "0.000 Å",
        "0.700 Å",
        "Distance · atoms 1-4   (Δ +0.700 Å)",
        "1.000 → 1.700 Å",
    } <= set(text)
    assert any("arrows: 1" in t and "guides only" in t for t in text)
    assert overlay_plot.render(data, "pdf").startswith(b"%PDF")
    with Image.open(BytesIO(overlay_plot.render(data, "png"))) as image:
        assert image.size == (4320, 2880)
        assert image.info["dpi"] == pytest.approx((600, 600), abs=0.01)


def test_turning_end_on_removes_arrow_but_preserves_measurement():
    raw, text = svg(example(yaw=0, pitch=0, labels=False))
    assert "1.000 → 1.700 Å" in text and "H4" not in text
    assert any("arrows: 0" in t for t in text)
    assert raw != overlay_plot.render(example(yaw=90, pitch=0, labels=False), "svg")
    xyz = np.array([(0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 0.0, 0.0)])
    rotated = overlay_plot._project(xyz, 90, 90)
    # Yaw moves +Z to +X. Pitch then moves the original +X into +Y.
    x, y, origin = rotated
    assert x[0] > origin[0] and x[1] == pytest.approx(origin[1])
    assert y[1] > origin[1] and y[0] == pytest.approx(origin[0])


def test_printable_legend_bounds_and_hidden_annotations():
    _, text = svg(
        example(title="W" * 60, reference_name="W" * 60, arrows=False, labels=False, distance=None)
    )
    assert "W" * 60 in text and any(t.endswith("…") for t in text)
    assert "3 of 4 atoms" in text
    assert "H4" not in text and not any("arrows" in t for t in text)


def test_limits_on_arrows_labels_and_proximity_guides():
    # A sparse grid leaves enough room for markers. A deliberately dense input
    # must not generate an unbounded number of guides or crowded labels.
    grid = np.asarray([(i, j, 0) for j in range(6) for i in range(10)], dtype=float)
    data = example(
        symbols=["C"] * 60,
        reference=grid,
        aligned=grid + np.array([1.5, 0.0, 0.0]),
        yaw=0,
        pitch=0,
        displacements=[1.5] * 60,
        distance=None,
    )
    _, text = svg(data)
    assert any("arrows: 12" in t and "labelled: 32/60" in t for t in text)
    dense = np.zeros((1500, 3))
    dense[:750, 0] = 0.8
    assert not overlay_plot._guides(dense, np.ones(1500))
    data.update(symbols=["C"] * 1500, reference=dense, aligned=dense, displacements=[0.0] * 1500)
    raw, _ = svg(data)
    assert len(raw) < 2_000_000


@pytest.mark.parametrize(
    "changed",
    [
        {"symbols": []},
        {"symbols": ["C"] * 1501},
        {"reference": [[np.inf, 0, 0]] * 4},
        {"yaw": np.nan},
        {"title": "\ninput"},
        {"reference_name": "X" * 61},
        {"current_name": "  "},
    ],
)
def test_invalid_input_rejected(changed):
    with pytest.raises(ConfigError):
        overlay_plot.render(example(**changed), "svg")


def test_invalid_format_rejected():
    with pytest.raises(ConfigError, match="SVG"):
        overlay_plot.render(example(), "html")


def test_labels_stay_within_plot_region():
    from matplotlib.figure import Figure

    ax = Figure().add_subplot()
    corners = np.array([[100.0, 250.0, 0.0], [1.0, 1.0, 0.0]])
    assert overlay_plot._labels(ax, corners, ["H"], [0], np.array([4.0, 3.0])) == 0
    assert not ax.texts
