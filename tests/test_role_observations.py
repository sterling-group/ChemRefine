"""Exercise the local scientific observations independently of any optional runtime."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

import numpy as np
import pytest

from chemrefine.errors import ConfigError
from chemrefine.quantities import HARTREE_TO_KCALMOL
from chemrefine.role_observations import evaluate, examples


def _sample(role):
    data = examples()[role]
    return data["inputs"], data["settings"]


@pytest.mark.parametrize(
    "role",
    ["T07", "T11", "T16", "T17", "T18", "T19", "T21", "T22", "T26", "T27", "T31", "T35", "T36"],
)
def test_all_examples_replay_serializable_evidence_without_mutating_inputs(role):
    inputs, settings = _sample(role)
    before = deepcopy((inputs, settings))
    output = evaluate(role, inputs, settings)
    assert output == json.loads(json.dumps(output, allow_nan=False))
    assert (inputs, settings) == before
    assert output == evaluate(role, *_sample(role))
    with pytest.raises(ConfigError):
        evaluate(role, {**inputs, "extra": 42}, settings)


@pytest.mark.parametrize(
    "role,path,value",
    [
        ("T07", ["dielectric"], 0.7),
        ("T11", ["site"], "missing"),
        ("T11", ["shielding_ppm"], float("inf")),
        ("T11", ["D13", "property"], "shift"),
        ("T11", ["D10", "multiplicity"], 2),
        ("T11", ["D01", "unit"], "bohr"),
        ("T11", ["D01", "atoms", 1, "id"], "H1"),
        ("T11", ["D01", "xyz", 0, 1], True),
        ("T11", ["D01", "xyz", 0], ["x", 1, 2]),
        ("T11", ["D01", "xyz", 0], [0, 0]),
        ("T16", ["D17", "state_ref"], "triplet"),
        ("T16", ["D16", "complete"], False),
        ("T16", ["D16", "candidate_class"], "minimum"),
        ("T16", ["D17", "mode_index"], 5),
        ("T16", ["D12", "direction"], "unknown"),
        ("T17", ["D13", "count"], 2),
        ("T17", ["D01", 1, "xyz", 0, 0], 2),
        ("T17", ["frames", 1, "id"], "a"),
        ("T18", ["rendered_endpoints"], []),
        ("T18", ["D13", "method"], "NEB"),
        ("T19", ["step"], [0, 2, 6]),
        ("T19", ["time_fs"], [0, 2, 3]),
        ("T19", ["frames", 1, "atoms", 0, "isotope"], 2),
        ("T19", ["segment"], " "),
        ("T19", ["source", "section"], ""),
        ("T21", ["state_ref"], "triplet"),
        ("T21", ["evaluation_id"], "another-evaluation"),
        ("T21", ["D03", "convention"], "zero_point_corrected"),
        ("T21", ["D13", "temperature_k"], 0),
        ("T22", ["D05", "atom_ids"], ["H2", "H1"]),
        ("T22", ["D05", "vectors"], {}),
        ("T22", ["D05", "vectors", "0"], [[0, 0, 0], [0, 0, 0]]),
        ("T22", ["D05", "convention"], "mass_weighted"),
        ("T22", ["displacement_angstrom"], -1),
        ("T22", ["mode_index"], 1),
        ("T26", ["D04", "structure_ref"], "other"),
        ("T26", ["D05", "frequencies_cm1"], []),
        ("T27", ["pairs"], [["H2", "H2"]]),
        ("T27", ["pairs"], [["H2", "missing"]]),
        ("T31", ["D03", 1, "reference"], "other method"),
        ("T31", ["D02"], ["b", "a"]),
        ("T35", ["D20", "occupations"], [1]),
        ("T35", ["D20", "packing"], "packed"),
        ("T35", ["D13", "unit"], "eV"),
        ("T35", ["D20", "h2e"], [[[1]]]),
        ("T36", ["D23", "roots", 0, "amplitudes"], [[1, 0], [1, 0]]),
        ("T36", ["D23", "roots", 0, "determinants"], ["01", "01"]),
        ("T36", ["D23", "roots", 0, "determinants"], ["11", "01"]),
        ("T36", ["D23", "roots", 0, "determinants"], ["x0", "01"]),
        ("T36", ["D23", "roots", 0, "determinants"], ["01"]),
        ("T36", ["D23", "problem_ref"], "different"),
        ("T36", ["D23", "num_modes"], 4096),
        ("T36", ["ket"], 1),
    ],
)
def test_malformed_or_incompatible_scientific_evidence_is_refused(role, path, value):
    i, s = _sample(role)
    obj = i if path[0] in i else s
    for key in path[:-1]:
        obj = obj[key]
    obj[path[-1]] = value
    with pytest.raises(ConfigError):
        evaluate(role, i, s)


def test_requested_solvent_is_distinct_from_an_effective_setting_and_nmr_shift():
    solvent = evaluate("T07", *_sample("T07"))["D11"]
    assert solvent["kind"] == "continuum" and solvent["status"] == "requested"
    output = evaluate("T11", *_sample("T11"))
    assert output["D40"]["shielding"] == 26 and "shift" not in output["D40"]
    assert output["D19"]["reader"] == "manual-extract-v1"


def test_directional_branch_band_and_time_series_remain_distinct():
    irc = evaluate("T16", *_sample("T16"))["D14"]
    assert irc["direction"] == "forward" and irc["connectivity"] == "unassessed"
    assert irc["geometry_refs"] == ["a", "b", "c"]
    i, s = _sample("T17")
    assert evaluate("T17", i, s)["D14"]["kind"] == "interpolation"
    i["D13"]["method"] = "NEB"
    assert evaluate("T17", i, s)["D14"]["kind"] == "extracted_band"
    i, s = _sample("T19")
    trajectory = evaluate("T19", i, s)["D15"]
    assert trajectory["time_fs"] == [0, 1, 2] and trajectory["continuity"] == "complete"


def test_thermal_corrects_once_and_relative_report_preserves_survivor_order():
    i, s = _sample("T21")
    thermal = evaluate("T21", i, s)["D06"]
    assert thermal["energy_zpe_hartree"] == pytest.approx(-1.115)
    primary = evaluate("T31", *_sample("T31"))["D18"]
    assert primary["relative_energies"] == pytest.approx([0, 0.01 * HARTREE_TO_KCALMOL])
    comparison: dict[str, Any] = {
        "D02": ["a", "b"],
        "D06": [
            thermal,
            {**thermal, "structure_ref": "b", "energy_ref": "e2", "energy_zpe_hartree": -1.125},
        ],
        "D13": {"scope": "survivors", "energy_type": "energy_zpe_hartree"},
    }
    report = evaluate("T31", comparison, {})["D18"]
    assert report["reference"] == "b" and report["comparison_set"] == ["a", "b"]
    assert report["relative_energies"] == pytest.approx([0.01 * HARTREE_TO_KCALMOL, 0])
    comparison["D06"][1]["conditions"] = {**thermal["conditions"], "temperature_k": 500}
    with pytest.raises(ConfigError):
        evaluate("T31", comparison, {})


def test_stationarity_depends_on_coverage_independent_residuals_and_threshold():
    i, s = _sample("T26")
    assert evaluate("T26", i, s)["D16"]["candidate_class"] == "first-order saddle"
    i["D04"]["forces_ev_per_a"][1][0] = 2
    assert evaluate("T26", i, s)["D16"]["converged"] is False
    del i["D04"]
    obs = evaluate("T26", i, s)["D16"]
    assert obs["candidate_class"] == "undetermined" and obs["converged"] is None
    i["D19"] = {
        "converged": True,
        "state_ref": "singlet",
        "structure_ref": "a",
        "source": _sample("T11")[1]["source"],
    }
    i["D05"]["frequencies_cm1"] = [120.0]
    assert evaluate("T26", i, s)["D16"]["candidate_class"] == "minimum"
    i["D05"]["frequencies_cm1"] = [-2.0]
    assert evaluate("T26", i, s)["D16"]["candidate_class"] == "undetermined"
    i["D01"]["atoms"].append({"id": "O", "element": "O", "isotope": 16})
    i["D05"]["atom_ids"].append("O")
    i["D01"]["xyz"].append([0, 1.0, 0])
    i["D05"]["frequencies_cm1"] = [-30.0]
    assert not evaluate("T26", i, s)["D16"]["complete"]
    i["D05"]["frequencies_cm1"] = [-400.0, -30.0, 300.0]
    assert evaluate("T26", i, s)["D16"]["candidate_class"] == "higher-order saddle"


def test_both_displacements_and_requested_signed_derivatives():
    i, s = _sample("T22")
    pos, neg = evaluate("T22", i, s)["D01"]
    assert pos["id"] != neg["id"] and pos["atoms"] == neg["atoms"]
    other = evaluate("T22", i, {**s, "displacement_angstrom": 0.25})["D01"]
    assert pos["id"] != other[0]["id"]
    np.testing.assert_allclose((np.array(pos["xyz"]) + neg["xyz"]) / 2, i["D01"]["xyz"])
    assert np.linalg.norm(np.array(pos["xyz"]) - neg["xyz"]) == pytest.approx(0.2)
    motion = evaluate("T27", *_sample("T27"))["D17"]
    assert motion["pair_projections"][0]["derivative"] == pytest.approx(2**0.5)
    assert sum(entry["fraction"] for entry in motion["top_atoms"]) == pytest.approx(1.0)


def test_real_integral_symmetry_and_spin_blocks():
    i, s = _sample("T35")
    d = evaluate("T35", i, s)["D21"]
    assert d["particles"] == [1, 1] and d["occupations"] == [[1], [1]]
    i["D20"].update(occupations=[2, 0], h1e=[[0, 1], [0, 1]], h2e=np.zeros((2, 2, 2, 2)).tolist())
    with pytest.raises(ConfigError):
        evaluate("T35", i, s)
    i["D20"]["h1e"][1][0] = 1.0
    i["D20"]["h2e"][0][1][0][1] = 1.0
    with pytest.raises(ConfigError):
        evaluate("T35", i, s)


def test_energy_roots_do_not_imply_amplitudes():
    i: dict[str, Any] = {
        "D13": {"problem_ref": "demo"},
        "D22": {
            "problem_ref": "demo",
            "energy_convention": "absolute_total",
            "energies": [-1.5, -1.25],
        },
    }
    s = {"reference_root": 0}
    result = evaluate("T36", i, s)
    assert result["D22"]["excitation_gaps"] == [0, 0.25] and "D24" not in result
    i["D22"]["diagnostics"] = [{"spin_squared": 0}, {"residual_norm": 0.001}]
    assert evaluate("T36", i, s)["D22"]["diagnostics"] == i["D22"]["diagnostics"]
    i["D22"]["diagnostics"][0]["spin_squared"] = -1
    with pytest.raises(ConfigError):
        evaluate("T36", i, s)


def test_sparse_density_handles_complex_amplitudes_and_fermionic_signs():
    i, s = _sample("T36")
    i["D23"]["roots"][0]["amplitudes"][1] = [0.0, 0.6]
    result = evaluate("T36", i, s)["D24"]
    assert result["density_origin"] == "state"
    np.testing.assert_allclose(
        result["one_body"], [[[0.64, 0], [0, 0.48]], [[0, -0.48], [0.36, 0]]]
    )
    i["D23"].update(
        num_modes=3,
        particle_count=2,
        roots=[
            {"index": 0, "determinants": ["110"], "amplitudes": [[1, 0]]},
            {"index": 1, "determinants": ["011"], "amplitudes": [[1, 0]]},
        ],
    )
    result = evaluate("T36", i, {"bra": 0, "ket": 1})["D24"]
    assert result["density_origin"] == "transition" and result["one_body"][2][0] == [-1, 0]


def test_mode_direction_swaps_displacements_and_requires_an_atom_by_xyz_matrix():
    sample = examples()["T22"]
    inputs, settings = deepcopy(sample["inputs"]), sample["settings"]
    vector = np.asarray(inputs["D05"]["vectors"]["0"])
    plus, minus = evaluate("T22", inputs, settings)["D01"]
    inputs["D05"]["vectors"]["0"] = (-vector).tolist()
    first, second = evaluate("T22", inputs, settings)["D01"]
    np.testing.assert_allclose(first["xyz"], minus["xyz"])
    np.testing.assert_allclose(second["xyz"], plus["xyz"])
    for invalid in (vector.T, vector[:1], np.zeros_like(vector)):
        inputs["D05"]["vectors"]["0"] = invalid.tolist()
        with pytest.raises(ConfigError):
            evaluate("T22", inputs, settings)
