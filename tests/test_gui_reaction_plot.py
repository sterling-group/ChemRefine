"""Publication rendering and click targets from a bounded, already-resolved profile."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from xml.etree import ElementTree

import pytest
from PIL import Image

from chemrefine.errors import ConfigError
from chemrefine.gui.reaction_plot import render


def profile():
    """A schematic relative energy profile. No physical calculation is needed."""
    return {
        "title": "Ligand exchange · ΔG",
        "axis": "ΔG (kcal/mol)",
        "paths": [
            {
                "name": "Path A",
                "points": [
                    {"label": "Reactant", "role": "reactant", "value": 0.0},
                    {"label": "TS1", "role": "ts", "value": 15.26},
                    {"label": "Product", "role": "product", "value": -1.5},
                ],
            }
        ],
        "warnings": ["Verify imaginary mode"],
    }


def svg(data):
    root = ElementTree.fromstring(data)
    return root, [e.text for e in root.findall(".//{*}text")]


def test_editable_vector_output_and_matching_level_centers():
    data, spots = render(profile(), "svg")
    root, labels = svg(data)
    assert {"TS1", "15.26", "-1.50", "0.00", "Ligand exchange · ΔG", "ΔG (kcal/mol)"} <= set(labels)
    assert "Transition state" in labels
    assert any("Review required" in label for label in labels if label)
    assert root.attrib["width"] == "518.4pt"
    assert not root.findall(".//{*}image")
    assert not root.findall(".//{*}date")
    assert [(s["path"], s["index"]) for s in spots] == [(0, 0), (0, 1), (0, 2)]
    a, b, c = spots
    assert 0 < a["x"] < b["x"] < c["x"] < 1
    assert 0 < b["y"] < a["y"] < c["y"] < 1
    assert (a["y"] - b["y"]) / (c["y"] - a["y"]) == pytest.approx(15.26 / 1.5)
    for fmt in ("pdf", "png"):
        data2, other = render(profile(), fmt)
        assert other == spots
        if fmt == "pdf":
            assert data2.startswith(b"%PDF-") and b"/CreationDate" not in data2
            assert b"/FontFile2" in data2 and b"/Subtype /Image" not in data2
        else:
            with Image.open(BytesIO(data2)) as im:
                assert im.format == "PNG"
                assert im.size[0] == 4320
                assert im.info["dpi"] == pytest.approx((600, 600), abs=0.1)
                for s in spots:
                    pixel = im.getpixel((round(s["x"] * im.width), round(s["y"] * im.height)))
                    assert isinstance(pixel, tuple)
                    rgb = pixel[:3]
                    if s["index"] != 1:
                        assert rgb == (8, 127, 131)


def test_three_coincident_paths_have_distinct_clickable_targets_and_reference():
    p = profile()
    p.update(reference="each", axis="ΔE (Ha)", warnings=[])
    values = [0, 0, 0, -0.000031, 0, 0, 0, 0, 0, 0, 0, 1e-8]
    p["paths"] = [
        {
            "name": f"Mechanism {letter}",
            "points": [
                {"label": f"{letter} {i}", "role": "intermediate", "value": v}
                for i, v in enumerate(values)
            ],
        }
        for letter in "ABC"
    ]
    data, spots = render(p, "svg")
    root, labels = svg(data)
    assert "Separate zeros per path" in labels
    assert "Transition state" not in labels
    assert "1.00e-08" in labels and "-0.000031" in labels
    assert all(item["label"] in labels for path in p["paths"] for item in path["points"])
    assert len({x["x"] for x in spots}) == 36
    assert all(0 < pt["x"] < 1 and 0 < pt["y"] < 1 for pt in spots)
    assert len({pt["y"] for pt in spots if pt["index"] == 1}) == 1
    assert float(root.attrib["width"][:-2]) > 518.4
    p["reference"] = "first"
    p["paths"][1]["points"].pop()
    assert "Shared zero · first state" in svg(render(p, "svg")[0])[1]


def test_render_plain_labels_and_flat_series_are_repeatable_across_threads():
    import matplotlib as mpl

    p = profile()
    p["paths"][0]["points"] = p["paths"][0]["points"][:1]
    p["paths"].append(dict(p["paths"][0], name="Path B"))
    p["title"] = r'<script>alert("1")</script> & $\input{x}$'
    with mpl.rc_context({"text.usetex": True, "svg.fonttype": "path"}):
        with ThreadPoolExecutor(max_workers=2) as pool:
            outputs = list(pool.map(lambda _: render(p, "svg"), range(4)))
        assert mpl.rcParams["text.usetex"] and mpl.rcParams["svg.fonttype"] == "path"
    assert outputs[0] == outputs[1] == outputs[2] == outputs[3]
    data, spots = outputs[0]
    root, labels = svg(data)
    assert p["title"] in labels
    assert labels.count("Reactant") == 1
    assert not root.findall(".//{*}script") and not root.findall(".//{*}a")
    assert spots[0]["x"] != spots[1]["x"] and spots[0]["y"] == spots[1]["y"]


def test_reject_unrepresentable_data_and_formats():
    p = profile()
    with pytest.raises(ConfigError):
        render(p, "eps")
    for title in ("bad\nlabel", "z" * 61, "label\u6f22"):
        with pytest.raises(ConfigError):
            render(dict(p, title=title), "svg")
    p["paths"][0]["points"][0]["value"] = float("inf")
    with pytest.raises(ConfigError):
        render(p, "svg")
    invalid: list[list[dict]] = [[], [{"points": []}], p["paths"] * 4]
    for paths in invalid:
        with pytest.raises(ConfigError):
            render(dict(p, paths=paths), "svg")
