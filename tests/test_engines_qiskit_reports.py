"""Standalone and linked Qiskit reports use one public method and source vocabulary."""

from __future__ import annotations

import sys
from dataclasses import replace

import pytest
from ase import Atoms

from chemrefine.config import StepConfig
from chemrefine.engines.api import (
    ArtifactEngine,
    JobExecutable,
    TemplateDriven,
    get_step_engine,
    preflight_steps,
)
from chemrefine.engines.qiskit.artifacts.bundles import bundle_dependencies, read_bundle
from chemrefine.engines.qiskit.experiment import ReportOptions, Source
from chemrefine.errors import ConfigError, OutputParseError, OutputTerminationError
from chemrefine.job_log import runlog_path
from chemrefine.state import PipelineState, RowInput, StepContext, StepInputs, Structure

_BUDGET = {"energy_error_hartree": 0.001, "synthesis_error_hartree": 0.0001}


def _report(operation, name, *, source="previous", **kwargs):
    """Build a step from the same public fields a YAML user supplies."""
    return StepConfig(
        engine="qiskit",
        step=2,
        operation=operation,
        options={
            "algorithm": {"name": name, "options": kwargs},
            "source": source,
            "cores": 8,
            "backend_python": sys.executable,
        },
    )


@pytest.mark.parametrize(
    "source",
    [
        "solve",
        "Previous",
        {},
        {"step": 0},
        {"step": True},
        {"step": ""},
        {"step": "../solve"},
        {"step": "solve", "root": -1},
        {"step": "solve", "root": True},
        {"step": "solve", "root": "1"},
        {"step": "solve", "root": 1, "file": "other.qpy"},
    ],
)
def test_report_source_is_an_explicit_earlier_step_selector(source):
    with pytest.raises(ConfigError, match="source"):
        ReportOptions.from_raw({"algorithm": "pauli_measurement", "source": source})


@pytest.mark.parametrize(
    ("method", "field"),
    [
        ("pauli_measurement", "circuit_path"),
        ("fermionic_shadows", "circuit_path"),
        ("circuit_cutting", "circuit_path"),
        ("spacetime_postselection", "preparation_path"),
        ("variational_dynamics", "circuit_path"),
        ("variational_dynamics", "observable"),
        ("variational_dynamics", "initial_parameters"),
        ("double_factorized_evolution", "integral_bundle_path"),
        ("factorized_resources", "integral_bundle_path"),
        ("rdm_reconstruction", "rdm_bundle_path"),
        ("pauli_resources", "hamiltonian"),
    ],
)
def test_source_and_manual_input_cannot_both_supply_the_same_field(method, field):
    with pytest.raises(ConfigError, match=f"source.*algorithm.options.{field}"):
        ReportOptions.from_raw(
            {"source": "previous", "algorithm": {"name": method, "options": {field: "manual"}}}
        )


@pytest.mark.parametrize("name", ["surface_code_resources", "lattice_dynamics"])
def test_independent_models_have_no_per_structure_source(name):
    with pytest.raises(ConfigError, match=r"does not support options\.source"):
        ReportOptions.from_raw({"algorithm": name, "source": {"step": 1}})


@pytest.mark.parametrize(
    ("step", "files"),
    [
        (_report("properties", "pauli_measurement", observable={"Z": 1}), ()),
        (_report("properties", "fermionic_shadows", shadows={"num_particles": 1}), ()),
        (
            _report(
                "properties",
                "rdm_reconstruction",
                reconstruction={"num_particles": 1, "energy_weight": 1.0},
                hamiltonian_bundle_path="integrals.json",
            ),
            ("hamiltonian_bundle_path",),
        ),
        (_report("circuit_analysis", "circuit_cutting", observable={"X": 1}), ()),
        (
            _report(
                "circuit_analysis",
                "spacetime_postselection",
                circuit_path="clifford.qpy",
                spacetime={"checks": ["ZI"]},
                sampler={"name": "aer", "options": {"noise_model": {"errors": [{}]}}},
            ),
            ("circuit_path",),
        ),
        (_report("dynamics", "variational_dynamics"), ()),
        (_report("dynamics", "double_factorized_evolution"), ()),
        (_report("resources", "pauli_resources", budget=_BUDGET), ()),
        (
            _report(
                "resources",
                "factorized_resources",
                method="thc",
                thc_bundle_path="factors.json",
                budget=_BUDGET,
            ),
            ("thc_bundle_path",),
        ),
    ],
)
def test_linked_preflight_discovers_only_independently_supplied_files(step, files):
    """The eventual producer input is unknown and must never be opened or dispatched."""
    engine = get_step_engine(step)
    assert isinstance(engine, JobExecutable)
    assert not isinstance(engine, (ArtifactEngine, TemplateDriven))
    preflight_steps([step], charge=0, multiplicity=1)
    assert engine.input_file_options(step.options) == tuple(
        ("algorithm", "options", key) for key in files
    )
    assert engine.backend_requirement(step.options).extra.startswith("qiskit")
    parsed = ReportOptions.from_raw(step.options)
    assert parsed.algorithm.options == step.options["algorithm"]["options"]
    with pytest.raises(ConfigError, match="has not been resolved"):
        parsed.worker_options()


def test_reports_reject_templates_obsolete_options_and_missing_explicit_fields():
    step = _report("properties", "pauli_measurement", observable={"Z": 1})
    with pytest.raises(ConfigError, match="template"):
        preflight_steps([step.model_copy(update={"template": "job.py"})], charge=0, multiplicity=1)
    with pytest.raises(ConfigError, match=r"options\.experiment.*options\.algorithm"):
        get_step_engine(step).input_file_options({"experiment": "pauli_measurement"})
    with pytest.raises(ConfigError, match=r"options\.algorithm\.options"):
        preflight_steps([_report("properties", "pauli_measurement")], charge=0, multiplicity=1)
    with pytest.raises(ConfigError, match=r"options\.algorithm\.options"):
        preflight_steps(
            [_report("properties", "pauli_measurement", observable={"Z": 1}, sampler="absent")],
            charge=0,
            multiplicity=1,
        )
    with pytest.raises(ConfigError, match=r"operation: sp.*lattice_dynamics"):
        preflight_steps(
            [
                StepConfig(
                    engine="qiskit", step=1, operation="dynamics", options={"algorithm": "vqe"}
                )
            ],
            charge=0,
            multiplicity=1,
        )


def _linked_context(tmp_path):
    """Two analytical estimates with distinct Hamiltonians and a nonzero source root."""
    step = _report(
        "resources", "pauli_resources", source={"step": "solve", "root": 1}, budget=_BUDGET
    )
    assert ReportOptions.from_raw(step.options).source == Source(step="solve", root=1)
    row_inputs = {}
    structures = []
    for sid in ("7", "3"):
        structures.append(
            Structure(id=sid, parent_id="2", atoms=Atoms("H"), energy_hartree=-1.0, converged=True)
        )
        row = _report(
            "resources",
            "pauli_resources",
            source=None,
            hamiltonian={"Z": float(sid)},
            budget=_BUDGET,
        )
        row_inputs[sid] = RowInput(
            options=row.options,
            files={},
            identity={
                "step": 1,
                "structure_id": sid,
                "kind": "bound_circuit",
                "root": 1,
                "row_key": f"key-{sid}",
            },
        )
    (tmp_path / "cpu.slurm.header").write_text("#!/bin/bash\n")
    return StepContext(
        step_cfg=step,
        step_dir=tmp_path / "step2",
        template_dir=tmp_path,
        template=None,
        operation=step.operation,
        scratch_dir=tmp_path / "scratch",
        prev_state=PipelineState(structures=tuple(structures)),
        row_inputs=row_inputs,
        charge=0,
        multiplicity=1,
        max_cores=2,
        slurm_template="cpu.slurm.header",
        dispatch="local",
    )


def test_linked_worker_matches_each_source_and_requires_its_own_completion(tmp_path):
    """Run real analytical workers, then model recovery using their durable results."""
    ctx = _linked_context(tmp_path)
    engine = get_step_engine(ctx.step_cfg)
    with pytest.raises(ConfigError, match="source for structure '7'"):
        engine.prepare(replace(ctx, row_inputs={}))
    jobs = engine.prepare(ctx)
    assert [job[2] for job in jobs.files] == ["7", "3"]
    engine.submit(jobs, ctx)
    for i, (script, path, sid) in enumerate(jobs.files):
        assert path == ctx.step_dir / sid / "experiment" / "artifact.json"
        assert "<source>" not in script.read_text()
        report = read_bundle(path)
        assert report.metadata["source"] == ctx.row_inputs[sid].identity
        assert report.metadata["normalization_hartree"] == float(sid)
        assert report.metadata["resolved_options"]["cores"] == 2
        single = StepInputs(files=(jobs.files[i],))
        assert engine.parse(single, ctx).structures == (ctx.prev_state.by_id[sid],)

    with pytest.raises(OutputParseError, match="unmatched"):
        engine.parse(jobs, replace(ctx, row_inputs={}))
    first, second = jobs.files
    with pytest.raises(OutputParseError, match="different source"):
        engine.parse(StepInputs(files=((*second[:2], first[2]),)), ctx)

    log = runlog_path(first[1].parent, first[0].stem)
    original = log.read_text()
    for broken in (
        "",
        original.replace("exit_code=0", "exit_code=8"),
        original.replace("scratch_kept=false", "scratch_kept=true"),
    ):
        log.write_text(broken)
        with pytest.raises(OutputTerminationError, match="completion"):
            engine.parse(jobs, ctx)
    log.write_text(original)
    bundle_dependencies(first[1])["payload"].unlink()
    with pytest.raises(OutputParseError):
        engine.validate_outputs(jobs, ctx)


def test_linked_pauli_report_keeps_large_hamiltonians_in_the_source_payload(tmp_path):
    """The active Hamiltonian can exceed the one MiB descriptor limit by itself."""
    from chemrefine.engines.qiskit.experiment import run_report_worker

    translation = str.maketrans("01", "IZ")
    hamiltonian = {f"{i:0256b}".translate(translation): 1.0 for i in range(4096)}
    source = {"step": 1, "structure_id": "0", "kind": "bound_circuit", "root": 0, "row_key": "abc"}
    options = {
        "experiment": {
            "name": "pauli_resources",
            "options": {"hamiltonian": hamiltonian, "budget": _BUDGET},
        }
    }
    output = run_report_worker(options, tmp_path / "report.json", source=source)
    metadata = read_bundle(output).metadata
    assert metadata["source"] == source
    assert metadata["source_fields"] == {"hamiltonian": "active_hamiltonian"}
    assert metadata["normalization_hartree"] == len(hamiltonian) - 1
    assert "hamiltonian" not in metadata["resolved_options"]["experiment"]["options"]
