"""Offline reaction diagrams resolve the energies of specific archived observations."""

import math

import pytest
from catalog_samples import manifest
from pydantic import ValidationError

from chemrefine.catalog_models import Observation, ResultManifest, Stage
from chemrefine.errors import ConfigError
from chemrefine.gui.reaction import Reaction, profile

_CELL = ((5.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 0.0, 5.0))


def _row(energy, **edits):
    template = manifest().steps[0].observations[0].model_dump()
    template.update(energy_hartree=energy, terminated_normally=True, imaginary_freqs=())
    return Observation.model_validate({**template, **edits})


def _stage(*rows, **edits):
    template = manifest().steps[0].model_dump()
    template.update(algorithm="DFT", basis="def2-SVP", xc="PBE", observations=rows)
    return Stage.model_validate({**template, **edits})


def _archive(*steps):
    data = manifest().model_dump()
    data.update(steps=steps)
    return ResultManifest.model_validate(data)


def _point(archive, index, role, label, step=1):
    return {
        "revision": archive.revision,
        "step": step,
        "index": index,
        "role": role,
        "label": label,
    }


def _pair(archive):
    return [_point(archive, 0, "reactant", "R"), _point(archive, 1, "product", "P")]


def _request(*paths, **options):
    data = {
        "kind": "reaction",
        "title": "  Reaction  ",
        "field": "energy_hartree",
        "unit": "ha",
        "reference": "first",
        "paths": [{"name": f"Path {n}", "points": points} for n, points in enumerate(paths, 1)],
    }
    return Reaction.model_validate({**data, **options})


def _calculate(req, *archives):
    return profile(req, {a.revision: a for a in archives}.__getitem__)


@pytest.mark.parametrize(
    ("unit", "legend", "factor"),
    [("ha", "Ha", 1.0), ("kcal", "kcal/mol", 627.509474), ("kj", "kJ/mol", 2625.49964)],
)
def test_signed_profile_preserves_occurrences_and_uses_preceding_minimum(unit, legend, factor):
    """Two elementary barriers measured from distinct wells, with a repeated structure ID."""
    arc = _archive(
        _stage(_row(-90.0)),
        _stage(
            _row(-76.011, imaginary_freqs=((3, -524.1),)),
            _row(-76.042),
            _row(-76.000),
            _row(-75.980, imaginary_freqs=((2, -73.0),)),
            _row(-76.025),
            number=2,
            evaluated=(0, 1, 2, 3, 4),
        ),
    )
    before = arc.model_dump_json()
    entries = [
        (2, "reactant", "R"),
        (3, "ts", "TS1"),
        (4, "intermediate", "I"),
        (0, "ts", "TS2"),
        (1, "product", "P"),
    ]
    points = [_point(arc, i, role, label, step=2) for i, role, label in entries]
    result = _calculate(_request(points, unit=unit), arc)
    (path,) = result["paths"]
    assert result["axis"] == f"ΔE ({legend})"
    assert result["title"] == "Reaction"
    assert path["net"] == pytest.approx(-0.042 * factor)
    assert [p["value"] for p in path["points"]] == pytest.approx(
        [0, 0.020 * factor, -0.025 * factor, -0.011 * factor, -0.042 * factor]
    )
    r, ts1, middle, ts2, product = path["points"]
    assert ts1["barrier"] == pytest.approx(0.020 * factor)
    assert ts2["barrier"] == pytest.approx(0.014 * factor)
    assert ts2["raw_hartree"] == -76.011
    assert ts2["imaginary_freqs"] == ((3, -524.1),)
    assert r["barrier"] is middle["barrier"] is product["barrier"] is None
    assert all(p["structure_id"] == "0" and p["run_id"] == arc.run_id for p in path["points"])
    assert [p["index"] for p in path["points"]] == [2, 3, 4, 0, 1]
    assert all(p["revision"] == arc.revision and p["step"] == 2 for p in path["points"])
    assert all(p["evidence"] == "cache" and p["basis"] == "def2-SVP" for p in path["points"])
    assert not middle["notes"] and "reaction coordinate" in ts2["notes"][0]
    assert arc.model_dump_json() == before


@pytest.mark.parametrize(
    ("field", "label", "difference"),
    [
        ("gibbs_hartree", "ΔG", 0.04),
        ("enthalpy_hartree", "ΔH", -0.03),
        ("energy_zpe_hartree", "ΔE + ZPE", 0.0),
    ],
)
def test_corrected_energies_have_independent_zeros(field, label, difference):
    arc = _archive(
        _stage(
            _row(-76.0, gibbs_hartree=-75.95, enthalpy_hartree=-75.91, energy_zpe_hartree=-75.90),
            _row(-76.1, gibbs_hartree=-75.91, enthalpy_hartree=-75.94, energy_zpe_hartree=-75.90),
        )
    )
    result = _calculate(_request(_pair(arc), field=field), arc)
    assert result["axis"] == f"{label} (Ha)"
    assert result["paths"][0]["net"] == pytest.approx(difference)
    assert any("standard state" in w for w in result["warnings"])


@pytest.mark.parametrize("reference", ["first", "each"])
def test_zero_choice_changes_ordinates_but_not_path_net_or_barrier(reference):
    a = _archive(_stage(_row(-76.0), _row(-76.01)))
    b = _archive(_stage(_row(-76.03), _row(-76.01), _row(-75.98)))
    alt = _pair(b)
    alt.insert(1, _point(b, 2, "ts", "TS"))
    result = _calculate(_request(_pair(a), alt, reference=reference), a, b)
    first, second = result["paths"]
    assert first["net"] == pytest.approx(-0.01)
    assert second["net"] == pytest.approx(0.02)
    assert second["points"][1]["barrier"] == pytest.approx(0.05)
    assert [p["value"] for p in second["points"]] == pytest.approx(
        [-0.03, 0.02, -0.01] if reference == "first" else [0, 0.05, 0.02]
    )
    assert any("separate zeros" in w for w in result["warnings"]) == (reference == "each")


def test_separate_paths_reset_both_energy_and_chemical_context():
    first = _archive(_stage(_row(-76.0), _row(-75.99)))
    other = _archive(_stage(_row(-74.0), _row(-73.96), charge=1, multiplicity=2, xc="B3LYP"))
    paths = (_pair(first), _pair(other))
    with pytest.raises(ConfigError, match=r"Path 2 · R.*composition"):
        _calculate(_request(*paths), first, other)
    result = _calculate(_request(*paths, reference="each"), first, other)
    assert result["paths"][1]["net"] == pytest.approx(0.04)


@pytest.mark.parametrize(
    "edit",
    [
        {"engine": "orca"},
        {"algorithm": "HF"},
        {"basis": "other"},
        {"xc": "PBE0"},
        {"charge": 2},
        {"multiplicity": 3},
    ],
)
def test_review_cannot_override_different_methods_or_states(edit):
    arc = _archive(_stage(_row(-76.0)), _stage(_row(-76.5), number=2, **edit))
    points = [_point(arc, 0, "reactant", "R"), _point(arc, 0, "product", "P", step=2)]
    reason = "composition" if {"charge", "multiplicity"} & edit.keys() else "software or method"
    with pytest.raises(ConfigError, match=f"Path 1 · P.*{reason}"):
        _calculate(_request(points, reviewed_steps=True), arc)


@pytest.mark.parametrize(
    "edit",
    [
        {"symbols": ("S", "H", "H")},
        {"isotopes": (0, 2, 0)},
        {"cell_angstrom": _CELL},
        {"cell_angstrom": _CELL, "pbc": (True, True, True)},
    ],
)
def test_formula_isotope_and_boundary_mismatches_are_not_comparable(edit):
    start = _row(-76.0, cell_angstrom=_CELL if "pbc" in edit else None)
    arc = _archive(_stage(start, _row(-76.1, **edit)))
    with pytest.raises(ConfigError, match="different composition"):
        _calculate(_request(_pair(arc), reviewed_steps=True), arc)


def test_isotope_follows_element_across_reordering():
    start = _row(-76.0, isotopes=(18, 2, 0))
    end = _row(
        -76.1,
        symbols=("H", "H", "O"),
        isotopes=(0, 2, 18),
        positions_angstrom=start.positions_angstrom[::-1],
    )
    arc = _archive(_stage(start, end))
    assert not _calculate(_request(_pair(arc)), arc)["warnings"]


@pytest.mark.parametrize("edit", [{"operation": "opt"}, {"fingerprint": "d" * 16}])
def test_mixed_step_settings_require_acknowledgement_and_leave_a_note(edit):
    arc = _archive(_stage(_row(-76.0)), _stage(_row(-76.1), number=2, **edit))
    points = [_point(arc, 0, "reactant", "R"), _point(arc, 0, "product", "P", step=2)]
    with pytest.raises(ConfigError, match="different step"):
        _calculate(_request(points), arc)
    result = _calculate(_request(points, reviewed_steps=True), arc)
    assert any(
        "Comparison enabled" in warning and "Path 1 · P" in warning
        for warning in result["warnings"]
    )


@pytest.mark.parametrize("edits", [{"passthrough": True}, {"evaluated": (0,)}])
def test_rejects_uncomputed_even_when_a_numeric_value_is_present(edits):
    arc = _archive(_stage(_row(-76.0), _row(-76.1), **edits))
    with pytest.raises(ConfigError, match="not evaluated"):
        _calculate(_request(_pair(arc)), arc)


@pytest.mark.parametrize("edits", [{"converged": False}, {"terminated_normally": False}])
def test_rejects_failed_rows(edits):
    arc = _archive(_stage(_row(-76.0), _row(-76.01, **edits)))
    with pytest.raises(ConfigError, match="did not converge or terminate"):
        _calculate(_request(_pair(arc)), arc)


def test_unknown_evidence_does_not_become_a_success():
    arc = _archive(
        _stage(
            _row(-76.0, converged=None),
            _row(-76.01, terminated_normally=None, imaginary_freqs=((0, -80.0),)),
            algorithm=None,
            xc=None,
        )
    )
    result = _calculate(_request(_pair(arc)), arc)
    r, p = result["paths"][0]["points"]
    assert r["converged"] is None and p["terminated_normally"] is None
    for point in (r, p):
        assert any("unconfirmed" in n for n in point["notes"])
        assert any("Method" in n for n in point["notes"])
    assert any("minimum" in n for n in p["notes"])


@pytest.mark.parametrize("modes", [None, (), ((0, 0.0),), ((0, 42.0),), ((1, -100.0), (2, -2.0))])
def test_ts_label_does_not_certify_a_saddle(modes):
    arc = _archive(_stage(_row(-76.0), _row(-76.03, imaginary_freqs=modes), _row(-76.05)))
    points = _pair(arc)
    points.insert(1, _point(arc, 1, "ts", "TS"))
    points[-1]["index"] = 2
    result = _calculate(_request(points), arc)
    ts = result["paths"][0]["points"][1]
    assert ts["barrier"] == pytest.approx(-0.03)
    assert any("one recorded imaginary" in n for n in ts["notes"])
    assert any("below" in n for n in ts["notes"])


def test_unfinished_paths_do_not_invent_endpoints_or_activation_energies():
    arc = _archive(_stage(_row(-76.0), _row(-76.01)))
    one = [_point(arc, 0, "reactant", "R")]
    two = [_point(arc, 0, "ts", "TS1"), _point(arc, 1, "ts", "TS2")]
    result = _calculate(_request(one, two), arc)
    assert [p["net"] for p in result["paths"]] == [None, None]
    assert all(p["barrier"] is None for p in result["paths"][1]["points"])
    assert sum("preceding" in w for w in result["warnings"]) == 2
    assert sum("incomplete" in w for w in result["warnings"]) == 2


def test_missing_correction_never_falls_back_to_total_energy():
    arc = _archive(_stage(_row(-76.0, gibbs_hartree=-75.99), _row(-76.1)))
    with pytest.raises(ConfigError, match=r"Path 1 · P.*no recorded value"):
        _calculate(_request(_pair(arc), field="gibbs_hartree"), arc)


@pytest.mark.parametrize("value", [math.inf, math.nan])
def test_corrupt_nonfinite_data_is_rejected_even_after_deserialization(value):
    arc = manifest()
    req = _request([_point(arc, 0, "reactant", "R")])
    bad = _row(-76.0).model_copy(update={"energy_hartree": value})
    broken = arc.model_copy(
        update={"steps": (arc.steps[0].model_copy(update={"observations": (bad,)}),)}
    )
    with pytest.raises(ConfigError, match="no recorded value"):
        profile(req, lambda _: broken)


@pytest.mark.parametrize("high", [1e13, 1e308])
def test_relative_range_checked_after_conversion(high):
    arc = _archive(_stage(_row(0.0), _row(high)))
    with pytest.raises(ConfigError, match="outside the figure limits"):
        _calculate(_request(_pair(arc), unit="kj"), arc)


@pytest.mark.parametrize("position", [{"index": 2}, {"step": 2}])
def test_out_of_bounds_pick_fails_without_wrapping(position):
    arc = _archive(_stage(_row(-76.0), _row(-76.01)))
    points = _pair(arc)
    points[-1].update(position)
    with pytest.raises(ConfigError, match="Select a step and observation"):
        _calculate(_request(points), arc)


@pytest.mark.parametrize(
    "change",
    [
        {"step": 0},
        {"index": -1},
        {"index": True},
        {"index": "0"},
        {"revision": "xyz"},
        {"role": "saddle"},
        {"label": "  "},
        {"label": "x" * 19},
        {"label": "bad\nlabel"},
        {"raw_hartree": -5000},
        {"converged": True},
    ],
)
def test_figure_input_refuses_invalid_or_injected_state_fields(change):
    points = _pair(_archive(_stage(_row(-76.0), _row(-76.01))))
    points[0].update(change)
    with pytest.raises(ValidationError):
        _request(points)


@pytest.mark.parametrize(
    "change",
    [
        {"kind": "other"},
        {"unit": "eV"},
        {"reference": "minimum"},
        {"field": "forces_ev_per_a"},
        {"title": "x" * 61},
        {"title": "\u200b"},
        {"reviewed_steps": 1},
        {"paths": []},
        {"extra": "value"},
    ],
)
def test_figure_input_refuses_unknown_or_unbounded_specifications(change):
    with pytest.raises(ValidationError):
        _request(_pair(_archive(_stage(_row(-76.0), _row(-76.01)))), **change)


def test_figures_are_size_bounded_at_request_boundary():
    arc = _archive(_stage(_row(-76.0), _row(-76.01)))
    points = _pair(arc)
    full = points * 6
    paths = _calculate(_request(full, full, full), arc)["paths"]
    assert [len(path["points"]) for path in paths] == [12, 12, 12]
    with pytest.raises(ValidationError):
        _request(full, full, full, full)
    with pytest.raises(ValidationError):
        _request([*full, points[0]])
    with pytest.raises(ValidationError):
        _request([])
    with pytest.raises(ValidationError):
        _request(points, paths=[{"name": "A" * 25, "points": points}])
