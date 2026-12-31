"""Artifact quantum steps run through ordinary scheduling and preserve their products."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from chemrefine.config import Config, StepConfig
from chemrefine.engines.api import (
    ArtifactEngine,
    JobExecutable,
    TemplateDriven,
    get_engine,
    get_step_engine,
)
from chemrefine.engines.qiskit.artifacts.bundles import bundle_dependencies, read_bundle
from chemrefine.engines.qiskit.experiment import (
    EXPERIMENTS,
    ExperimentResult,
    QiskitExperimentOptions,
    run_experiment,
    validate_experiment,
)
from chemrefine.errors import ConfigError, NoUsableCacheError, OutputParseError
from chemrefine.state import PipelineState, StepContext, Structure
from chemrefine.step import StepMode, rebuild_cache_step, run_step


def _options():
    """A two-site hopping experiment with a known analytic trajectory."""
    return {
        "backend_python": sys.executable,
        "cores": 8,
        "algorithm": {
            "name": "lattice_dynamics",
            "options": {
                "model": {
                    "num_sites": 2,
                    "spinful": False,
                    "edges": [{"source": 0, "target": 1}],
                },
                "times": [0, 0.37],
                "dynamics": {"exact_reference": True},
            },
        },
    }


def _ctx(tmp_path, **updates):
    """One artifact step, with inherited structures that must not acquire new energies."""
    templates = tmp_path / "templates"
    templates.mkdir(exist_ok=True)
    (templates / "cpu.slurm.header").write_text("#!/bin/bash\n")
    return StepContext(
        step_cfg=StepConfig(
            step=1, engine="qiskit", operation="dynamics", options={**_options(), **updates}
        ),
        step_dir=tmp_path / "step1",
        template_dir=templates,
        template=None,
        operation="dynamics",
        scratch_dir=tmp_path / "scratch",
        prev_state=PipelineState(structures=(Structure(id="0", atoms=Atoms("H")),)),
        charge=0,
        multiplicity=1,
        max_cores=2,
        slurm_template="cpu.slurm.header",
        dispatch="local",
    )


def test_artifact_engine_schedules_real_worker_and_preserves_scratch_payloads(tmp_path):
    """The shared local job script copies a complete real numerical bundle back."""
    pytest.importorskip("qiskit_fermions")
    seeds = (
        Structure(id="7", atoms=Atoms("H"), energy_hartree=-0.5),
        Structure(id="2-1", parent_id="2", atoms=Atoms("He"), energy_hartree=-2.8),
    )
    ctx = replace(_ctx(tmp_path), prev_state=PipelineState(structures=seeds))
    engine = get_step_engine(ctx.step_cfg)
    assert get_engine("qiskit").component_catalog()["experiment"].default == "lattice_dynamics"
    assert isinstance(engine, ArtifactEngine)
    assert isinstance(engine, JobExecutable)
    assert not isinstance(engine, TemplateDriven)
    inputs = engine.prepare(ctx)
    assert len(inputs.files) == 1
    assert inputs.files[0][1] == ctx.step_dir / "experiment" / "artifact.json"
    assert engine.slurm_layout(ctx) == (1, 2)
    assert engine.gpus(ctx) == 0
    assert not engine.single_node(ctx)
    assert engine.memory_mb(ctx) is None
    engine.submit(inputs, ctx)
    result = engine.parse(inputs, ctx)
    assert result.structures == ctx.prev_state.structures
    bundle = read_bundle(engine.artifact(ctx))
    assert bundle.metadata["resolved_options"]["cores"] == 2
    np.testing.assert_allclose(
        bundle.arrays["occupations"][1], [np.cos(0.37) ** 2, np.sin(0.37) ** 2], atol=1e-12
    )
    assert bundle_dependencies(engine.artifact(ctx))["payload"].exists()
    assert not list(ctx.scratch_dir.glob("_work_*"))


def test_artifact_recovery_validates_payload_and_never_executes_during_rebuild(
    tmp_path, monkeypatch
):
    """A manifest alone cannot serve a cache after its NPZ payload disappears."""
    pytest.importorskip("qiskit_fermions")
    ctx = _ctx(tmp_path)
    engine = get_step_engine(ctx.step_cfg)
    config = Config(
        template_dir=ctx.template_dir,
        output_dir=tmp_path,
        charge=0,
        multiplicity=1,
        max_cores=2,
        steps=[ctx.step_cfg],
        dispatch="local",
    )
    first = run_step(config, ctx.step_cfg, ctx.prev_state, engine=engine)
    assert not first.cache_hit
    assert run_step(config, ctx.step_cfg, ctx.prev_state, engine=engine).cache_hit

    def refuse_submit(*args, **kwargs):
        """Detect any accidental scheduling from non-executing recovery paths."""
        pytest.fail("rebuild/cache-only must not submit")

    monkeypatch.setattr(engine, "submit", refuse_submit)
    monkeypatch.setattr("chemrefine.step.get_step_engine", lambda step: engine)
    rebuild_cache_step(config, ctx.step_cfg, ctx.prev_state)
    bundle_dependencies(engine.artifact(ctx))["payload"].unlink()
    with pytest.raises(NoUsableCacheError):
        run_step(config, ctx.step_cfg, ctx.prev_state, engine=engine, mode=StepMode.CACHE_ONLY)
    with pytest.raises(OutputParseError):
        rebuild_cache_step(config, ctx.step_cfg, ctx.prev_state)


@pytest.mark.parametrize(
    "options,match",
    [
        ({"experiment": "missing"}, "unsupported"),
        ({"experiment": {"name": "lattice_dynamics", "options": {"typo": 1}}}, "typo"),
        ({"device": "cuda"}, "cpu"),
        ({"max_output_bytes": 1}, "max_output_bytes"),
        (
            {"experiment": {"name": "lattice_dynamics", "options": {"model": {"num_sites": 99}}}},
            "max_qubits",
        ),
        (
            {"experiment": {"name": "lattice_dynamics", "options": {"occupied_modes": [0, 0]}}},
            "distinct",
        ),
        (
            {"experiment": {"name": "lattice_dynamics", "options": {"occupied_modes": [-1]}}},
            "distinct",
        ),
    ],
)
def test_invalid_experiments_fail_before_publication(tmp_path, options, match):
    """Unsupported configurations cannot produce a successful artifact descriptor."""
    with pytest.raises(ConfigError, match=match):
        run_experiment(options, tmp_path / "artifact.json")
    assert not (tmp_path / "artifact.json").exists()


def test_declared_provider_and_single_artifact_failure_policy(tmp_path):
    """Preflight, backend discovery and runtime share one options interpretation."""
    ctx = _ctx(tmp_path)
    engine = get_step_engine(ctx.step_cfg)
    assert engine.backend_requirement(ctx.step_cfg.options).extra == "qiskit-fermionic"
    assert {"qiskit", "qiskit-aer", "qiskit-fermionic"} <= engine.backend_extras()
    with pytest.raises(ConfigError, match="on_failure"):
        engine.check_step(
            ctx.step_cfg.model_copy(update={"on_failure": "skip"}),
            charge=ctx.charge,
            multiplicity=ctx.multiplicity,
        )
    assert engine.output_dirs(ctx) == ("checkpoints", "provider_jobs")
    assert '"$INP_NAME"' in engine.run_block(ctx, Path("$INP_NAME"), Path("out")).body


@pytest.mark.parametrize("operation", [None, "properties"])
def test_registered_python_experiment_uses_same_bundle_contract(tmp_path, monkeypatch, operation):
    """Independent builders can publish reports without fabricating a molecular energy."""
    from chemrefine.engines.qiskit import experiment_outputs

    monkeypatch.setattr(EXPERIMENTS, "_specs", dict(EXPERIMENTS._specs))
    monkeypatch.setattr(experiment_outputs, "_CONTRACTS", dict(experiment_outputs._CONTRACTS))

    def validate_report(bundle, options):
        """A report extension declares its local scientific output contract."""
        assert isinstance(bundle.metadata["cores"], int)

    experiment_outputs.register_experiment_output("report", "report", validate_report)

    @EXPERIMENTS.register("report", operation=operation, capabilities=frozenset({"cuda"}))
    def report(**context):
        """A provider-free report exercises registry extensibility."""
        return ExperimentResult(kind="report", arrays={}, metadata={"cores": context["cores"]})

    options = QiskitExperimentOptions.from_raw({"experiment": "report", "device": "cuda"})
    validate_experiment(options)
    step = StepConfig(
        step=1,
        engine="qiskit",
        operation="properties",
        options={"algorithm": "report", "device": "cuda"},
    )
    adapter = get_step_engine(step)
    if operation is None:
        # A Python-only extension runs directly but declares no YAML calculation type.
        with pytest.raises(ConfigError, match=r"no pipeline operation.*run_experiment"):
            adapter.backend_requirement(step.options)
    else:
        assert adapter.backend_requirement(step.options).extra == "qiskit"
    path = run_experiment(options.model_dump(), tmp_path / "artifact.json")
    assert read_bundle(path).metadata["cores"] == 1


def test_spinful_trajectory_records_mode_order(tmp_path):
    """Spinful occupations retain the explicit alpha-then-beta convention."""
    options = {"experiment": {"name": "lattice_dynamics", "options": {"model": {"num_sites": 1}}}}
    path = run_experiment(options, tmp_path / "artifact.json")
    assert read_bundle(path).metadata["mode_order"] == "alpha_then_beta"


def test_recorded_lattice_artifact_contract():
    """A recorded real lattice result remains readable without executing an SDK."""
    root = Path(__file__).parent / "data" / "engines" / "qiskit"
    contract = json.loads((root / "artifact_contract.json").read_text())
    result = read_bundle(root / contract["fixtures"][0])
    assert result.description.kind == "lattice_trajectory"
    np.testing.assert_allclose(result.arrays["occupations"][0], [1, 0], atol=1e-12)


def test_experiment_discovery_skips_private_helpers(tmp_path, monkeypatch):
    """A worker-only helper can sit beside discoverable experiments without being imported."""
    from chemrefine.engines.qiskit import experiments

    (tmp_path / "_private.py").write_text("raise AssertionError('private helper loaded')")
    monkeypatch.setattr(experiments, "__path__", [str(tmp_path)])
    experiments.load_experiments()


def test_drop_in_experiment_runs_and_recovers_in_fresh_processes(tmp_path):
    """A single installed module supplies both the discovered worker and its recovery contract."""
    package = Path(__file__).resolve().parents[1] / "src/chemrefine"
    clone = tmp_path / "chemrefine"
    shutil.copytree(package, clone, ignore=shutil.ignore_patterns("__pycache__"))
    experiments = clone / "engines/qiskit/experiments"
    (experiments / "demo.py").write_text(
        "from pydantic import BaseModel\n"
        "from chemrefine.engines.qiskit.experiments import ExperimentResult, register_experiment\n"
        "class Options(BaseModel):\n"
        "    value: int = 7\n"
        "def check(bundle, options):\n"
        "    if bundle.metadata['value'] != options['value']: raise ValueError('wrong value')\n"
        "@register_experiment('demo', Options, kind='demo_result', validator=check)\n"
        "def run(*, options, **context):\n"
        "    return ExperimentResult('demo_result', {}, {'value': options.value})\n"
    )

    worker = (
        "from pathlib import Path\n"
        "from chemrefine.engines.qiskit.experiment import run_experiment\n"
        "run_experiment({'experiment': 'demo'}, Path('artifact.json'))"
    )
    controller = (
        "from pathlib import Path\n"
        "from chemrefine.engines.qiskit.artifacts.bundles import read_bundle\n"
        "from chemrefine.engines.qiskit import QiskitEngine\n"
        "from chemrefine.engines.qiskit.experiment_outputs import validate_experiment_output\n"
        "schema = QiskitEngine().component_catalog()['experiment'].components['demo']\n"
        "assert schema.options_schema['properties']['value']['default'] == 7\n"
        "bundle = read_bundle(Path('artifact.json'))\n"
        "validate_experiment_output('demo', bundle, {'value': 7})\n"
    )
    for program in (worker, controller):
        subprocess.run([sys.executable, "-c", program], cwd=tmp_path, check=True)
