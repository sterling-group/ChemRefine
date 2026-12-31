"""Molecular checkpoints carry the correct initial state into each form of dynamics."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from chemrefine.engines.qiskit.artifacts.bundles import read_bundle
from chemrefine.engines.qiskit.artifacts.checkpoints import (
    active_integrals,
    read_parameterized_circuit,
)
from chemrefine.engines.qiskit.artifacts.circuit_io import (
    load_circuit,
    save_logical_circuit,
    validate_circuit_bundle,
)
from chemrefine.engines.qiskit.artifacts.state_io import validate_state_references
from chemrefine.engines.qiskit.experiment import run_experiment, run_report_worker
from chemrefine.engines.qiskit.integrals import load_integrals
from chemrefine.engines.qiskit.options import ActiveSpaceOptions, QiskitOptions
from chemrefine.engines.qiskit.problem import prepare_problem
from chemrefine.engines.qiskit.workflow import run_job, validate_options
from chemrefine.errors import ConfigError, OutputParseError

_H2 = Path(__file__).resolve().parents[1] / "examples/tutorials/qiskit_sp"
_MAX_BYTES = 1048576

pytestmark = [
    pytest.mark.filterwarnings("ignore:.*:DeprecationWarning:qiskit.*"),
    pytest.mark.filterwarnings("ignore:.*:scipy.sparse.SparseEfficiencyWarning"),
]


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    """Solve the stored H₂ integral problem once and retain all three products."""
    pytest.importorskip("qiskit_nature")
    pytest.importorskip("qiskit_algorithms")
    directory = tmp_path_factory.mktemp("molecular-checkpoints")
    result = run_job(
        _H2 / "h2.xyz",
        charge=0,
        multiplicity=1,
        options={
            "algorithm": "vqe",
            "integral_source": {"bundle_path": str(_H2 / "h2_mo.json")},
            "circuit_export": {"max_bytes": _MAX_BYTES},
            "checkpoint_export": ["integrals", "parameterized_circuit"],
        },
        artifact_dir=directory,
    )
    sidecar = directory / "h2.json"
    sidecar.write_text(json.dumps({"engine_metadata": result.as_metadata()}))
    validate_state_references(sidecar, circuit_max_bytes=_MAX_BYTES)
    products = {}
    for name in result.metadata["quantum_artifacts"]:
        path = directory / name
        products[read_bundle(path).description.kind] = path
    assert set(products) == {"bound_circuit", "parameterized_circuit", "electronic_structure"}
    return result, products


def test_variational_checkpoint_restores_the_optimum_and_active_hamiltonian(tmp_path, checkpoints):
    """Binding the unbound circuit at time zero must recover the original VQE result."""
    from qiskit.quantum_info import Statevector

    result, products = checkpoints
    path = products["parameterized_circuit"]
    description = validate_circuit_bundle(read_bundle(path), parameterized=True)
    circuit = read_parameterized_circuit(path, max_bytes=_MAX_BYTES)
    bound = load_circuit(products["bound_circuit"])
    assert description == bound.description
    assert tuple(map(str, circuit.parameters)) == description.parameter_order
    assert circuit.num_parameters > 0 and not bound.circuit.num_parameters
    assert Statevector(circuit.assign_parameters(description.parameter_values)).equiv(
        Statevector(bound.circuit)
    )

    output = run_report_worker(
        {
            "experiment": {
                "name": "variational_dynamics",
                "options": {
                    "circuit_path": str(path),
                    "observable": description.active_hamiltonian,
                    "initial_parameters": description.parameter_values,
                    "dynamics": {"time": 0.1, "steps": 1, "integrator": "euler"},
                },
            }
        },
        tmp_path / "var.json",
        source={
            "step": 1,
            "structure_id": "0",
            "kind": "parameterized_circuit",
            "root": 0,
            "row_key": "test",
        },
    )
    trajectory = read_bundle(output)
    assert trajectory.metadata["source_fields"] == {"observable": "active_hamiltonian"}
    assert "observable" not in trajectory.metadata["resolved_options"]["experiment"]["options"]
    np.testing.assert_allclose(trajectory.arrays["parameters"][0], description.parameter_values)
    energy = trajectory.arrays["expectations"][0, 0] + sum(description.energy_offsets.values())
    assert energy == pytest.approx(result.energy_hartree, abs=1e-9)
    assert energy == pytest.approx(-1.1373060358, abs=1e-6)


def test_double_factorized_checkpoint_starts_at_the_occupation_reference(tmp_path, checkpoints):
    """Time zero is the determinant reference energy, even after a correlated solve."""
    pytest.importorskip("ffsim")
    pytest.importorskip("pyscf")
    result, products = checkpoints
    path = products["electronic_structure"]
    data = load_integrals(path)
    original = load_integrals(_H2 / "h2_mo.json")
    assert data.molecular_metadata == original.molecular_metadata
    np.testing.assert_allclose(data.one_body_integrals, original.one_body_integrals)
    np.testing.assert_allclose(data.two_body_integrals, original.two_body_integrals)
    assert data.nuclear_repulsion_energy == original.nuclear_repulsion_energy
    output = run_experiment(
        {
            "experiment": {
                "name": "double_factorized_evolution",
                "options": {
                    "integral_bundle_path": str(path),
                    "times": [0, 0.5],
                    "evolution": {"exact_reference": True},
                },
            }
        },
        tmp_path / "df.json",
    )
    trajectory = read_bundle(output)
    np.testing.assert_allclose(trajectory.arrays["occupations"][0], [1, 0, 1, 0], atol=1e-12)
    assert data.nuclear_repulsion_energy is not None
    reference = (
        2 * np.asarray(data.one_body_integrals)[0, 0]
        + np.asarray(data.two_body_integrals)[0, 0, 0, 0]
        + data.nuclear_repulsion_energy
    )
    assert trajectory.arrays["energies"][0] == pytest.approx(reference, abs=1e-10)
    assert reference > result.energy_hartree


def test_active_integrals_preserve_reordered_occupations_and_offsets(tmp_path):
    """The exported tensors describe the transformed basis and retain the nuclear term once."""
    pytest.importorskip("qiskit_nature")
    data = replace(load_integrals(_H2 / "h2_mo.json"), energy_offsets={"extra": -0.25})
    prepared = prepare_problem(
        data,
        active_space=ActiveSpaceOptions(electrons=2, orbitals=2, active_orbitals=[1, 0]),
    )
    xyz = _H2 / "h2.xyz"
    exported = active_integrals(prepared, xyz, 0)
    assert exported.metadata["active_orbitals"] == [1, 0]
    assert exported.metadata["transformations"] == prepared.metadata["transformations"]
    np.testing.assert_array_equal(exported.orbital_occupations, [0, 1])
    np.testing.assert_array_equal(exported.orbital_occupations_beta, [0, 1])
    np.testing.assert_allclose(
        exported.one_body_integrals, np.asarray(data.one_body_integrals)[::-1, ::-1]
    )
    assert exported.nuclear_repulsion_energy == data.nuclear_repulsion_energy
    assert sum(exported.energy_offsets.values()) == pytest.approx(-0.25)
    multiple = tmp_path / "two.xyz"
    multiple.write_text((xyz.read_text().strip() + "\n") * 2)
    with pytest.raises(ConfigError, match="exactly one XYZ"):
        active_integrals(prepared, multiple, 0)


@pytest.mark.parametrize(
    "options", [{"algorithm": "vqe"}, {"algorithm": "adapt_vqe", "circuit_export": {}}]
)
def test_only_vqe_with_circuit_export_can_save_variational_parameters(options):
    parsed = QiskitOptions.from_raw({**options, "checkpoint_export": ["parameterized_circuit"]})
    with pytest.raises(ConfigError, match="requires vqe and circuit_export"):
        validate_options(parsed)


def test_parameterized_writer_rejects_wrong_bindings_register_or_size(tmp_path, checkpoints):
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    result, _ = checkpoints
    retained = result.circuits[0]
    description = retained.description
    output = tmp_path / "refused.json"
    bad = QuantumCircuit(description.num_qubits)
    bad.ry(Parameter("wrong"), 0)
    for circuit in (bad, retained.circuit):
        with pytest.raises(ConfigError, match="parameter order"):
            save_logical_circuit(output, circuit, description, max_bytes=_MAX_BYTES)
    measured = retained.parameterized.copy()
    measured.measure_all()
    with pytest.raises(ConfigError, match="register"):
        save_logical_circuit(output, measured, description, max_bytes=_MAX_BYTES)
    with pytest.raises(ConfigError, match="max_bytes"):
        save_logical_circuit(output, retained.parameterized, description, max_bytes=1)
    assert not output.exists()


def test_parameterized_reader_rejects_bound_and_inconsistent_programs(
    tmp_path, checkpoints, monkeypatch
):
    from qiskit import qpy

    _, products = checkpoints
    with pytest.raises(ConfigError, match="cannot load circuit"):
        read_parameterized_circuit(tmp_path / "absent.qpy", max_bytes=100)
    with pytest.raises(OutputParseError, match="parameterized_circuit"):
        read_parameterized_circuit(products["bound_circuit"], max_bytes=_MAX_BYTES)
    path = products["parameterized_circuit"]
    with pytest.raises(OutputParseError, match="bound_circuit"):
        load_circuit(path)
    with pytest.raises(OutputParseError, match="max_bytes"):
        read_parameterized_circuit(path, max_bytes=1)
    valid = read_parameterized_circuit(path, max_bytes=_MAX_BYTES)
    raw = tmp_path / "raw.qpy"
    with raw.open("wb") as stream:
        qpy.dump(valid, stream, version=13)
    actual = read_parameterized_circuit(raw, max_bytes=_MAX_BYTES)
    assert tuple(actual.parameters) == tuple(valid.parameters)
    bound = load_circuit(products["bound_circuit"])
    monkeypatch.setattr(qpy, "load", lambda stream: [bound.circuit])
    with pytest.raises(OutputParseError, match="parameter order"):
        read_parameterized_circuit(path, max_bytes=_MAX_BYTES)


@pytest.mark.parametrize(
    ("options", "missing"),
    [
        ({"algorithm": "vqe", "circuit_export": {}}, "bound_circuit"),
        ({"checkpoint_export": ["integrals"]}, "electronic_structure"),
        ({"algorithm": "skqd"}, "determinant_states"),
    ],
)
def test_omitted_required_sidecar_references_are_not_a_cache_hit(tmp_path, options, missing):
    """An old energy-only sidecar remains readable only for steps requesting no products."""
    output = tmp_path / "result.json"
    output.write_text('{"energy_hartree": -1.1}')
    validate_state_references(output, options=QiskitOptions())
    with pytest.raises(OutputParseError, match=missing):
        validate_state_references(output, options=QiskitOptions.from_raw(options))


def test_all_requested_checkpoint_kinds_must_be_referenced(checkpoints):
    """Valid sibling files cannot stand in for the missing product or its missing reference."""
    _, products = checkpoints
    required = QiskitOptions.from_raw(
        {
            "algorithm": "vqe",
            "circuit_export": {},
            "checkpoint_export": ["integrals", "parameterized_circuit"],
        }
    )
    sidecar = products["bound_circuit"].parent / "requested.json"

    def validate(kinds):
        refs = [products[kind].name for kind in kinds]
        sidecar.write_text(json.dumps({"engine_metadata": {"quantum_artifacts": refs}}))
        validate_state_references(sidecar, options=required)

    validate(products)
    for kind in products:
        with pytest.raises(OutputParseError, match=kind):
            validate(products.keys() - {kind})


def test_vqd_requires_each_exported_root_once_regardless_of_descriptor_order(checkpoints):
    """Ask for two roots and simulate incomplete or ambiguous sidecar declarations."""
    from chemrefine.engines.qiskit.artifacts.circuit_io import save_circuit

    _, products = checkpoints
    path = products["bound_circuit"]
    bound = load_circuit(path)
    second = save_circuit(
        path.with_name("second.json"),
        replace(bound, description=bound.description.model_copy(update={"root": 1})),
    )
    options = QiskitOptions.from_raw({"algorithm": "vqd", "circuit_export": {}})
    sidecar = path.with_name("vqd.json")

    def validate(*names):
        sidecar.write_text(json.dumps({"engine_metadata": {"quantum_artifacts": names}}))
        validate_state_references(sidecar, options=options)

    validate(second.name, path.name)
    for names in [(path.name,), (second.name,), (path.name, path.name)]:
        with pytest.raises(OutputParseError, match="bound_circuit"):
            validate(*names)
