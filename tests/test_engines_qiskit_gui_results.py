"""Offline GUI inspection of Qiskit reports and molecular output."""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from chemrefine import pipeline
from chemrefine.config import load_config
from chemrefine.engines.api import get_step_engine
from chemrefine.engines.qiskit import gui_results
from chemrefine.engines.qiskit.artifacts.bundles import read_bundle, write_bundle
from chemrefine.engines.qiskit.gui_results import results
from chemrefine.errors import CacheError, ConfigError
from chemrefine.state import PipelineState
from chemrefine.step import build_context

_TUTORIALS = Path(__file__).resolve().parents[1] / "examples/tutorials"


def _copy(root, folder):
    shutil.copytree(_TUTORIALS / folder, root / folder, ignore=shutil.ignore_patterns("outputs*"))
    return root / folder


def _values(page):
    return {m["label"]: (m["value"], m["unit"]) for m in page["rows"][0]["metrics"]}


def test_unrun_and_invalid_requests_never_create_outputs(tmp_path):
    path = _copy(tmp_path, "qiskit_experiment") / "measurement.yaml"
    assert results(str(path), 1)["total"] == 0
    for offset, limit in ((False, 1), (-1, 1), (1, True), (0, 0), (0, 101)):
        with pytest.raises(ConfigError, match="page size"):
            results(str(path), 1, offset, limit)
    with pytest.raises(ConfigError, match="valid Qiskit"):
        results(str(path), 7)
    original = path.read_text()
    path.write_text(original.replace("operation: properties", "operation: dynamics"))
    with pytest.raises(ConfigError, match="valid Qiskit"):
        results(str(path), 1)
    path.write_text(original.replace("molecule.xyz", "molecule.csv"))
    with pytest.raises(ConfigError, match="XYZ"):
        results(str(path), 1)
    assert not (path.parent / "outputs_measurement").exists()


def test_real_standalone_measurement_uses_the_artifact_once(tmp_path, monkeypatch):
    """No XYZ energy is emitted by the tutorial. Its experiment still has a result."""
    pytest.importorskip("qiskit")
    path = _copy(tmp_path, "qiskit_experiment") / "measurement.yaml"
    config = load_config(path)
    config.steps[0].options["backend_python"] = sys.executable
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CHEMREFINE_HOME", str(tmp_path / "home"))
    assert config.steps[0].options["algorithm"]["options"]["sampler"] == "statevector"
    pipeline.run(config)
    monkeypatch.setattr(pipeline, "run", lambda *args: pytest.fail("inspection submitted work"))
    artifact = config.output_dir / "step1/experiment/artifact.json"
    raw = json.loads(artifact.read_text())
    raw["metadata"]["provider_record"] = "private-context"
    artifact.write_text(json.dumps(raw))

    def snapshot():
        return {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}

    before = snapshot()
    page = results(str(path), "1")
    assert page["total"] == 1 and page["rows"][0]["structure_id"] is None
    assert page["method"] == "pauli_measurement" and page["operation"] == "properties"
    assert _values(page) == {
        "Expectation": (1.0, "observable units"),
        "Standard error": (0.0, "observable units"),
        "Total shots": (4096, "shots"),
        "Production shots": (4032, "shots"),
        "Circuit width": (2, "qubits"),
    }
    assert "private-context" not in json.dumps(page, allow_nan=False)
    assert results(str(path), 1, offset=1)["rows"] == []
    assert snapshot() == before
    artifact.with_name(raw["payload"]).write_bytes(b"broken")
    with pytest.raises(CacheError, match="Cannot verify"):
        results(str(path), 1)


def test_filtered_molecular_rows_and_linked_artifact(tmp_path, monkeypatch):
    """Use two accepted rows and sidecars to test selection without a chemistry calculation."""
    _copy(tmp_path, "qiskit_sp/templates")
    path = _copy(tmp_path, "qiskit_linked") / "input.yaml"
    config = load_config(path)
    structures = pipeline.bootstrap(config).structures
    accepted = [replace(s, energy_hartree=-1.1) for s in reversed(structures[1:])]

    def inspect(planned, step, parents):
        ctx = build_context(planned, step, parents, get_step_engine(step))
        return ctx, PipelineState(tuple(accepted))

    monkeypatch.setattr(gui_results, "inspect_step", inspect)
    sidecar = config.output_dir / "step1_solve/1/step1_1.json"
    sidecar.parent.mkdir(parents=True)
    result = {
        "solver": "vqe",
        "success": True,
        "total_energy_hartree": None,
        "electronic_energy_hartree": -1.1,
        "energy_hartree": -1.1,
        "converged": False,
    }
    data = {"energy_hartree": -1.1, "engine_metadata": {"result": result, "solver": {}}}
    sidecar.write_text(json.dumps(data))
    page = results(str(path), "solve", offset=1, limit=1)
    assert (page["offset"], page["limit"], page["total"]) == (1, 1, 2)
    assert page["rows"][0]["structure_id"] == "1"
    assert _values(page) == {"Electronic energy": (-1.1, "Eh"), "Converged": (False, "")}
    result["total_energy_hartree"] = -1.1
    sidecar.write_text(json.dumps(data))
    assert _values(results(str(path), 1, 1))["Total energy"] == (-1.1, "Eh")
    write_bundle(
        config.output_dir / "step2/1/experiment/artifact.json",
        kind="pauli_measurement",
        arrays={},
        metadata={
            "expectation": -1.0,
            "standard_error": 0.01,
            "shots": 100,
            "groups": [{"shots": 90}],
        },
    )
    linked = results(str(path), 2, 1)
    assert linked["rows"][0]["structure_id"] == "1"
    assert _values(linked)["Expectation"] == (-1.0, "observable units")
    assert "Total energy" not in _values(linked)
    data["energy_hartree"] = -9
    sidecar.write_text(json.dumps(data))
    with pytest.raises(CacheError, match="Cannot verify"):
        results(str(path), 1, 1)
    accepted[1] = replace(accepted[1], id="unknown")
    with pytest.raises(CacheError, match="Cannot verify"):
        results(str(path), 1, 1)


def test_energy_units_missing_error_and_numeric_only_fields():
    fields = gui_results._metrics(
        {
            "expectation": -2.0,
            "active_energy_hartree": -2.0,
            "units": "hartree",
            "total_energy_hartree": -1.2,
            "standard_error": None,
            "input_shots": 90,
            "valid_shots": 80,
            "other": "private",
        }
    )
    values = {m["label"]: (m["value"], m["unit"]) for m in fields}
    assert values == {
        "Active energy": (-2.0, "Eh"),
        "Total energy": (-1.2, "Eh"),
        "Standard error": ("Unavailable", ""),
        "Input shots": (90, "shots"),
        "Particle-valid shots": (80, "shots"),
    }
    for malformed in ("private", float("inf")):
        with pytest.raises(ValueError, match="invalid metric"):
            gui_results._metrics({"expectation": malformed})


def test_shadow_retention_and_trajectory_units(tmp_path):
    path = tmp_path / "artifact.json"
    write_bundle(
        path,
        kind="fermionic_shadows",
        arrays={},
        metadata={"total_shots": 20, "acceptance": [{"accepted_shots": 6}, {"accepted_shots": 8}]},
    )
    assert gui_results._report(read_bundle(path)) == [
        {"label": "Total shots", "value": 20, "unit": "shots"},
        {"label": "Retained shots", "value": 14, "unit": "shots"},
        {"label": "Acceptance", "value": 70.0, "unit": "%"},
    ]
    write_bundle(
        path,
        kind="spacetime_postselection",
        arrays={},
        metadata={"raw_shots": 10, "accepted_shots": 11},
    )
    with pytest.raises(ValueError, match="postselection counts"):
        gui_results._report(read_bundle(path))
    for kind, unit, arrays in (
        ("lattice_trajectory", "model units", {"energies": np.array([-0.5])}),
        ("double_factorized_trajectory", "Eh", {"energies": np.array([-0.5])}),
        ("variational_trajectory", "Hamiltonian units", {"expectations": np.array([[-0.5, 0.4]])}),
    ):
        write_bundle(path, kind=kind, arrays={"times": np.array([0]), **arrays}, metadata={})
        assert gui_results._report(read_bundle(path))[-1] == {
            "label": "Final energy",
            "value": -0.5,
            "unit": unit,
        }
