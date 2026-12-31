"""Whole-workflow planning and structure-aware reuse for Qiskit reports."""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from typer.testing import CliRunner

from chemrefine import cache, pipeline
from chemrefine.cli import app
from chemrefine.config import Config, StepConfig, load_config
from chemrefine.engines.api import get_step_engine, plan_inputs, preview_work
from chemrefine.engines.qiskit.artifacts.bundles import (
    bundle_dependencies,
    read_bundle,
    write_bundle,
)
from chemrefine.engines.qiskit.artifacts.circuit_io import CircuitDescription
from chemrefine.engines.qiskit.links import plan_link
from chemrefine.errors import CacheError, ConfigError, NoUsableCacheError, OutputParseError
from chemrefine.ids import structure_artifact_path
from chemrefine.state import PipelineState, RowInput, StepInputs, StepResults, Structure
from chemrefine.step import StepMode, build_context, derive_step_key, rebuild_cache_step, run_step
from chemrefine.validate import validate_config_text

_TUTORIALS = Path(__file__).resolve().parents[1] / "examples/tutorials"
_LINKED = _TUTORIALS / "qiskit_linked/input.yaml"
_BUDGET = {"energy_error_hartree": 0.001}


def _step(n, operation, method, source="previous", **settings):
    return StepConfig(
        step=n,
        engine="qiskit",
        operation=operation,
        options={
            "source": source,
            "algorithm": {"name": method, "options": settings},
            "backend_python": sys.executable,
        },
    )


def _solve(**options):
    return StepConfig(
        step=1,
        name="solve",
        engine="qiskit",
        operation="sp",
        options={"algorithm": "vqe", **options},
    )


def _config(tmp_path, *steps):
    return Config(
        steps=list(steps), template_dir=tmp_path, output_dir=tmp_path / "outputs", dispatch="local"
    )


def test_plan_requests_only_required_exports_and_preserves_authored_options(tmp_path):
    """Two different consumers can depend on the same immutable producer."""
    source = _solve(circuit_export={"max_bytes": 1234567})
    dynamics = _step(2, "dynamics", "variational_dynamics")
    integrals = _step(
        3,
        "resources",
        "factorized_resources",
        {"step": "solve"},
        budget={**_BUDGET, "synthesis_error_hartree": 0.00001},
    )
    config = _config(tmp_path, source, dynamics, integrals)
    planned = plan_inputs(config)
    assert planned.steps[0].options["checkpoint_export"] == ["integrals", "parameterized_circuit"]
    assert planned.steps[0].options["circuit_export"] == {"max_bytes": 1234567}
    assert "checkpoint_export" not in source.options
    assert plan_inputs(planned) == planned
    assert "export integrals" in preview_work(config)[1]
    assert "parameterized_circuit" in preview_work(config)[2]
    assert "electronic_structure" in preview_work(config)[3]


def test_linked_dry_run_shows_sources_and_survivor_limits(tmp_path):
    """Preview is SDK-free and has no output footprint."""
    cfg = _copy_tutorial(tmp_path)
    result = CliRunner().invoke(
        app, ["run", str(tmp_path / "qiskit_linked/input.yaml"), "--dry-run"]
    )
    assert result.exit_code == 0, result.output
    assert "up to 3 job" in result.output
    assert result.output.count("up to 2 job") == 2
    assert result.output.count("bound_circuit from step 1") == 2
    assert "1024 shots per structure" in result.output
    assert "recomputing" in result.output
    assert not cfg.output_dir.exists()


@pytest.mark.parametrize(
    ("solve", "report", "reason"),
    [
        (_solve(), _step(2, "sp", "vqe"), "only available"),
        (
            _solve(),
            _step(2, "properties", "pauli_measurement", {"step": 2}, observable={"ZZ": 1}),
            "earlier",
        ),
        (
            _solve(),
            _step(2, "properties", "pauli_measurement", {"step": "missing"}, observable={"ZZ": 1}),
            "earlier",
        ),
        (
            _solve(algorithm="exact"),
            _step(2, "properties", "pauli_measurement", observable={"ZZ": 1}),
            "cannot export",
        ),
        (
            _solve(circuit_export=None),
            _step(2, "resources", "pauli_resources", budget=_BUDGET),
            "explicitly disabled",
        ),
        (
            _solve(),
            _step(2, "resources", "pauli_resources", {"step": 1, "root": 1}, budget=_BUDGET),
            "root",
        ),
        (
            _solve(),
            _step(2, "dynamics", "double_factorized_evolution", {"step": 1, "root": 0}),
            "integrals",
        ),
        (
            _solve(algorithm="adapt_vqe"),
            _step(2, "dynamics", "variational_dynamics"),
            "requires vqe",
        ),
        (
            _solve(mapper="parity"),
            _step(2, "properties", "fermionic_shadows", shadows={"num_particles": 1}),
            "Jordan-Wigner",
        ),
        (
            _solve(),
            _step(2, "resources", "pauli_resources", budget=_BUDGET).model_copy(
                update={"charge": 1}
            ),
            "charge",
        ),
        (
            _solve(),
            _step(2, "resources", "pauli_resources", budget=_BUDGET).model_copy(
                update={"multiplicity": 2}
            ),
            "multiplicity",
        ),
        (
            _solve(),
            _step(2, "properties", "rdm_reconstruction", reconstruction={"num_particles": 1}),
            "linked fermionic_shadows",
        ),
    ],
)
def test_impossible_declarations_fail_before_scheduling(tmp_path, solve, report, reason):
    """Source errors are decidable without a run directory or optional providers."""
    config = _config(tmp_path, solve, report)
    with pytest.raises(ConfigError, match=reason):
        plan_inputs(config)
    result = validate_config_text(
        config.model_dump_json(exclude_none=True)
        if solve.options.get("circuit_export", False) is not None
        else config.model_dump_json()
    )
    assert not result.ok
    assert not config.output_dir.exists()


def test_source_cannot_cross_a_geometry_change_or_fall_back(tmp_path):
    resource = _step(3, "resources", "pauli_resources", {"step": 1}, budget=_BUDGET)
    middle = StepConfig(step=2, engine="qiskit", operation="sp")
    with pytest.raises(ConfigError, match="cannot cross"):
        plan_inputs(_config(tmp_path, _solve(), middle, resource))
    standalone = _step(2, "dynamics", "lattice_dynamics", source=None)
    with pytest.raises(ConfigError, match="single-point source"):
        plan_inputs(
            _config(
                tmp_path,
                _solve(),
                standalone,
                _step(3, "resources", "pauli_resources", budget=_BUDGET),
            )
        )
    with pytest.raises(ConfigError, match=r"requires options\.source"):
        plan_link(_config(tmp_path, _solve(), standalone), standalone)


def _circuit(path, coefficient, root=0, *, kind="bound_circuit", mapper="jordan_wigner"):
    """Small valid two-qubit checkpoint requiring no Qiskit installation to inspect."""
    metadata = CircuitDescription(
        root=root,
        num_qubits=2,
        num_spin_orbitals=2,
        num_particles=(1, 0),
        mapping={"name": mapper},
        active_space={},
        parameter_order=("theta",),
        parameter_values=(0.5,),
        energy_offsets={},
        active_hamiltonian={"ZZ": coefficient},
    )
    qpy = np.fromfile(_TUTORIALS / "qiskit_experiment/bell_clifford.qpy", dtype=np.uint8)
    write_bundle(path, kind=kind, arrays={"qpy": qpy}, metadata=metadata.model_dump(mode="json"))


def _sidecar(cfg, sid, names):
    first = cfg.steps[0]
    output = structure_artifact_path(cfg.step_dir(first), first.step, sid, "json")
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(
        json.dumps({"engine_metadata": {"quantum_artifacts": names, "result": {"num_qubits": 2}}})
    )
    return output


def test_named_root_selection_and_reverse_artifact_order(tmp_path):
    method = {"name": "vqd", "options": {"k": 2, "target_root": 1}}
    step = _step(2, "properties", "pauli_measurement", observable={"ZZ": 1})
    config = _config(tmp_path, _solve(algorithm=method), step)
    out = _sidecar(config, "8", ["second.json", "first.json"])
    _circuit(out.parent / "first.json", 1)
    _circuit(out.parent / "second.json", 2, 1)
    link = plan_link(config, step)
    assert link.bind(step, "8", out, "key").files["descriptor"].name == "second.json"
    explicit = _step(
        2, "circuit_analysis", "circuit_cutting", {"step": 1, "root": 0}, observable={"ZZ": 1}
    )
    row = plan_link(config, explicit).bind(explicit, "8", out, "key")
    assert row.files["descriptor"].name == "first.json"
    with pytest.raises(OutputParseError, match="canonical"):
        link.bind(step, "8", out.parent / "attempt1" / out.name, "key")
    with pytest.raises(OutputParseError, match="found 0"):
        link.bind(step, "8", _sidecar(config, "8", ["first.json"]), "key")
    with pytest.raises(OutputParseError, match="found 2"):
        link.bind(step, "8", _sidecar(config, "8", ["second.json"] * 2), "key")


def test_check_conventions_and_bind_logical_trajectory_inputs(tmp_path):
    variational = _step(2, "dynamics", "variational_dynamics")
    config = _config(tmp_path, _solve(), variational)
    out = _sidecar(config, "8", ["fixed.json", "free.json"])
    _circuit(out.parent / "fixed.json", 1)
    _circuit(out.parent / "free.json", 1, kind="parameterized_circuit")

    def bind(step):
        return plan_link(config, step).bind(step, "8", out, "key")

    settings = bind(variational).options["algorithm"]["options"]
    assert settings["observable"] == {"ZZ": 1} and list(settings["initial_parameters"]) == [0.5]
    assert Path(settings["circuit_path"]).name == "free.json"
    with pytest.raises(OutputParseError, match="observable must match"):
        bind(_step(2, "properties", "pauli_measurement", observable={"ZZZZ": 1}))
    with pytest.raises(OutputParseError, match="particle count"):
        bind(_step(2, "properties", "fermionic_shadows", shadows={"num_particles": 2}))
    shadows = _step(2, "properties", "fermionic_shadows", shadows={"num_particles": 1})
    assert bind(shadows).identity["structure_id"] == "8"
    _circuit(out.parent / "fixed.json", 1, mapper="parity")
    with pytest.raises(OutputParseError, match="Jordan-Wigner"):
        bind(shadows)
    raw = json.loads(out.read_text())
    raw["engine_metadata"]["result"]["num_qubits"] = 4
    out.write_text(json.dumps(raw))
    with pytest.raises(OutputParseError, match="register"):
        bind(variational)


def test_integrals_and_spacetime_link_distinct_payloads(tmp_path):
    """A source may supply either the active-space integrals or a state preparation."""
    evolution = _step(2, "dynamics", "double_factorized_evolution")
    cfg = _config(tmp_path, _solve(), evolution)
    out = _sidecar(cfg, "8", ["integrals.json", "bound.json"])
    from chemrefine.engines.qiskit.integrals import load_integrals, save_integrals

    saved = out.parent / "integrals.json"
    save_integrals(saved, load_integrals(_TUTORIALS / "qiskit_sp/h2_mo.json"))
    _circuit(out.parent / "bound.json", 1)
    entry = plan_link(cfg, evolution).bind(evolution, "8", out, "row")
    assert entry.options["algorithm"]["options"]["integral_bundle_path"] == str(saved)
    assert entry.identity["root"] is None
    raw = load_config(_TUTORIALS / "qiskit_experiment/spacetime_postselection.yaml").steps[0]
    settings = raw.options["algorithm"]["options"].copy()
    settings.pop("preparation_path")
    spacetime = _step(2, "circuit_analysis", "spacetime_postselection", **settings)
    row = plan_link(cfg, spacetime).bind(spacetime, "8", out, "row")
    supplied = row.options["algorithm"]["options"]
    assert supplied["preparation_path"] == str(out.parent / "bound.json")
    assert supplied["circuit_path"] == settings["circuit_path"]


def test_shadow_reconstruction_links_need_both_tensors_and_matching_sector(tmp_path):
    reconstruction = _step(
        3, "properties", "rdm_reconstruction", reconstruction={"num_particles": 1}
    )
    one = _step(2, "properties", "fermionic_shadows", shadows={"num_particles": 1, "max_order": 1})
    with pytest.raises(ConfigError, match="max_order"):
        plan_inputs(_config(tmp_path, _solve(), one, reconstruction))
    two = _step(2, "properties", "fermionic_shadows", shadows={"num_particles": 1, "max_order": 2})
    config = _config(tmp_path, _solve(), two, reconstruction)
    link = plan_link(config, reconstruction)
    path = config.step_dir(two) / "1/experiment/artifact.json"
    arrays = {"one_body": np.zeros((2, 2)), "two_body": np.zeros((2,) * 4)}
    for sid, n, error in [("2", 1, "expected linked"), ("1", 2, "particle count"), ("1", 1, "")]:
        write_bundle(
            path,
            kind="fermionic_shadows",
            arrays=arrays,
            metadata={"num_particles": n, "source": {"structure_id": sid}},
        )
        if error:
            with pytest.raises(OutputParseError, match=error):
                link.bind(reconstruction, "1", path, "key")
        else:
            row = link.bind(reconstruction, "1", path, "key")
            assert row.options["algorithm"]["options"]["rdm_bundle_path"] == str(path)


def _prepared_rows(tmp_path):
    """Represent two survivors in reverse energy order relative to the original manifest."""
    first = _solve(circuit_export={})
    report = _step(2, "resources", "pauli_resources", budget=_BUDGET)
    cfg = _config(tmp_path, first, report)
    (tmp_path / "cpu.slurm.header").write_text("#!/bin/bash\n")
    seed = PipelineState(
        tuple(Structure(id=sid, atoms=Atoms("H"), energy_hartree=-1.0) for sid in ("1", "7"))
    )
    rows = []
    for s in seed.structures:
        output = _sidecar(cfg, s.id, ["state.json"])
        _circuit(output.parent / "state.json", int(s.id))
        rows.append((output.with_suffix(".py"), output, s.id))
    ctx = build_context(cfg, first, seed, get_step_engine(first))
    key = derive_step_key(ctx, first, get_step_engine(first))
    cache.save_manifest(
        StepInputs(files=tuple(rows)),
        ctx.step_dir,
        operation="sp",
        engine="qiskit",
        stamp=key.manifest_stamp(),
    )
    cache.save(
        step_cfg=first,
        key=key,
        results=StepResults(structures=seed.structures),
        step_dir=ctx.step_dir,
        chemrefine_version="test",
    )
    return cfg, report, PipelineState(seed.structures[::-1])


def test_only_one_changed_input_recomputes_and_rebuild_never_submits(tmp_path, monkeypatch):
    cfg, report, parents = _prepared_rows(tmp_path)
    first = run_step(cfg, report, parents)
    assert list(first.state.by_id) == ["7", "1"]

    def read(sid):
        return read_bundle(cfg.step_dir(report) / sid / "experiment/artifact.json")

    old = read("1").description.payload
    assert read("7").metadata["normalization_hartree"] == 7.0
    assert run_step(cfg, report, parents).cache_hit
    _circuit(cfg.step_dir(cfg.steps[0]) / "7/state.json", 4)
    with pytest.raises(NoUsableCacheError):
        run_step(cfg, report, parents, mode=StepMode.CACHE_ONLY)
    assert not run_step(cfg, report, parents).cache_hit
    assert read("1").description.payload == old
    assert read("7").metadata["normalization_hartree"] == 4.0
    monkeypatch.setattr(
        "chemrefine.engines._execution.run_batch", lambda *a, **kw: pytest.fail("submitted")
    )
    assert len(rebuild_cache_step(cfg, report, parents).state.structures) == 2
    artifact = cfg.step_dir(report) / "1/experiment/artifact.json"
    bundle_dependencies(artifact)["payload"].unlink()
    with pytest.raises(NoUsableCacheError):
        run_step(cfg, report, parents, mode=StepMode.CACHE_ONLY)


def test_switch_between_one_report_and_per_structure_without_adopting_wrong_layout(tmp_path):
    cfg, report, parents = _prepared_rows(tmp_path)
    standalone = _step(
        2, "resources", "pauli_resources", source=None, budget=_BUDGET, hamiltonian={"ZZ": 5.0}
    )
    assert not run_step(cfg, standalone, parents).cache_hit
    with pytest.raises(CacheError, match="per-structure provenance"):
        rebuild_cache_step(cfg, report, parents)
    assert not run_step(cfg, report, parents).cache_hit
    assert run_step(cfg, report, parents).cache_hit
    assert not run_step(cfg, standalone, parents).cache_hit
    assert run_step(cfg, standalone, parents).cache_hit


def test_row_input_errors_are_local_and_precede_processing(tmp_path):
    cfg, report, parents = _prepared_rows(tmp_path)

    def attempt(state=parents):
        run_step(cfg, report, state, mode=StepMode.CACHE_ONLY)

    for changed in ({"converged": False}, {"energy_hartree": 0.0}, {"parent_id": "new"}):
        with pytest.raises(CacheError, match="matching source"):
            attempt(PipelineState((replace(parents.structures[0], **changed),)))
    where = cfg.step_dir(cfg.steps[0])
    (where / "7/state.json").unlink()
    with pytest.raises(CacheError, match=r"source step 1.*structure '7'"):
        attempt()
    path = cache.manifest_path(where)
    manifest = json.loads(path.read_text())
    manifest["files"].append(manifest["files"][0])
    path.write_text(json.dumps(manifest))
    with pytest.raises(CacheError, match="ambiguous"):
        attempt()
    path.unlink()
    with pytest.raises(CacheError, match="verified result manifest"):
        attempt()
    missing = RowInput({}, {"payload": tmp_path / "missing.npz"}, {})
    with pytest.raises(CacheError, match="unreadable source"):
        cache.StepKey.of(
            report, parents.structures, None, row_inputs=dict.fromkeys(parents.by_id, missing)
        )


def _copy_tutorial(tmp_path):
    """Copy only the authored inputs to exercise relative paths without existing outputs."""
    for name in ("qiskit_sp/templates", "qiskit_linked"):
        shutil.copytree(
            _TUTORIALS / name, tmp_path / name, ignore=shutil.ignore_patterns("outputs*")
        )
    return load_config(tmp_path / "qiskit_linked/input.yaml")


@pytest.mark.integration
def test_live_three_geometry_solve_measure_estimate_and_relocate(tmp_path, monkeypatch):
    """The tutorial runs one CPU worker per survivor, then reuses a moved tree offline."""
    pytest.importorskip("qiskit_nature")
    pytest.importorskip("pyscf")
    original = tmp_path / "initial"
    cfg = _copy_tutorial(original)
    cfg = cfg.model_copy(
        update={
            "steps": [
                s.model_copy(update={"options": {**s.options, "backend_python": sys.executable}})
                for s in cfg.steps
            ]
        }
    )
    outcomes = pipeline.run(cfg)
    assert "circuit_export" not in cfg.steps[0].options
    assert all(list(o.state.by_id) == ["2", "1"] for o in outcomes)
    assert outcomes[0].state.by_id["2"].energy_hartree == pytest.approx(-1.137306, abs=1e-6)
    costs = []
    for sid in ("2", "1"):
        measure = read_bundle(cfg.output_dir / "step2" / sid / "experiment/artifact.json")
        cost = read_bundle(cfg.output_dir / "step3" / sid / "experiment/artifact.json")
        assert measure.metadata["expectation"] == -1
        assert measure.metadata["source"] == cost.metadata["source"]
        assert cost.metadata["source"]["structure_id"] == sid
        costs.append(cost.metadata["normalization_hartree"])
        assert all(
            o.state.by_id[sid].energy_hartree == outcomes[0].state.by_id[sid].energy_hartree
            for o in outcomes
        )
    assert costs[0] != costs[1]
    assert not (cfg.output_dir / "step2/0").exists()
    original.rename(tmp_path / "moved")
    moved = load_config(tmp_path / "moved/qiskit_linked/input.yaml")
    monkeypatch.setattr(
        "chemrefine.engines._execution.run_batch", lambda *a, **kw: pytest.fail("submitted")
    )
    plan = pipeline.RunPlan(default=StepMode.CACHE_ONLY)
    assert all(outcome.cache_hit for outcome in pipeline.run(moved, plan))


def test_automatic_hamiltonian_requires_molecular_source_and_nuclear_term(tmp_path):
    """A bare circuit or an electronic-only model cannot supply a total molecular energy."""
    from chemrefine.engines.api import preflight_steps
    from chemrefine.engines.qiskit.experiment import run_experiment

    standalone = _step(
        2,
        "properties",
        "pauli_measurement",
        None,
        observable="hamiltonian",
        circuit_path="test.qpy",
    )
    with pytest.raises(ConfigError, match=r"requires options\.source"):
        preflight_steps([standalone], charge=0, multiplicity=1)
    with pytest.raises(ConfigError, match=r"requires options\.source"):
        run_experiment({"experiment": standalone.options["algorithm"]}, tmp_path / "out.json")
    report = _step(2, "properties", "pauli_measurement", observable="hamiltonian")
    preflight_steps([report], charge=0, multiplicity=1)
    cfg = _config(tmp_path, _solve(), report)
    out = _sidecar(cfg, "8", ["state.json"])
    _circuit(out.parent / "state.json", 1)
    with pytest.raises(OutputParseError, match="nuclear_repulsion_energy"):
        plan_link(cfg, report).bind(report, "8", out, "key")


def _molecular_checkpoint(path, coefficient):
    """A Bell preparation with a constant Pauli coefficient and two separate offsets."""
    _circuit(path, coefficient)
    saved = read_bundle(path)
    metadata = dict(saved.metadata)
    metadata["active_hamiltonian"] = {"II": -0.8, "ZZ": coefficient}
    metadata["energy_offsets"] = {"nuclear_repulsion_energy": 0.6, "inactive": -0.1}
    write_bundle(path, kind="bound_circuit", metadata=metadata, arrays=saved.arrays)


def test_linked_hamiltonian_keeps_ranking_and_validates_offsets_on_recovery(tmp_path, monkeypatch):
    """Only the measurement estimate gets the offsets, even on cache-only and rebuild."""
    pytest.importorskip("qiskit")
    cfg, _, parents = _prepared_rows(tmp_path)
    report = _step(
        2,
        "properties",
        "pauli_measurement",
        {"step": "solve"},
        observable="hamiltonian",
        measurement={"shots": 128, "pilot_shots": 8},
    )
    cfg = _config(tmp_path, cfg.steps[0], report)
    for sid in parents.by_id:
        _molecular_checkpoint(cfg.step_dir(cfg.steps[0]) / sid / "state.json", float(sid))
    result = run_step(cfg, report, parents)
    assert result.state.structures == parents.structures
    assert all(s.energy_hartree == -1.0 for s in result.state.structures)
    for sid in parents.by_id:
        path = cfg.step_dir(report) / sid / "experiment/artifact.json"
        metadata = read_bundle(path).metadata
        assert metadata["source"]["structure_id"] == sid
        assert metadata["source_fields"] == {"observable": "active_hamiltonian"}
        assert "observable" not in metadata["resolved_options"]["experiment"]["options"]
        assert metadata["units"] == "hartree"
        assert metadata["standard_error"] == 0
        assert metadata["expectation"] == metadata["active_energy_hartree"]
        assert metadata["active_energy_hartree"] == pytest.approx(float(sid) - 0.8)
        assert metadata["energy_offsets"] == {"nuclear_repulsion_energy": 0.6, "inactive": -0.1}
        assert metadata["total_energy_hartree"] == pytest.approx(float(sid) - 0.3)
    monkeypatch.setattr(
        "chemrefine.engines._execution.run_batch", lambda *a, **kw: pytest.fail("submitted")
    )
    assert run_step(cfg, report, parents, mode=StepMode.CACHE_ONLY).cache_hit
    assert len(rebuild_cache_step(cfg, report, parents).state.structures) == 2
    path = cfg.step_dir(report) / "1/experiment/artifact.json"
    original = path.read_text()
    for key, incorrect in (
        ("standard_error", 0.5),
        ("total_energy_hartree", 10.0),
        ("active_energy_hartree", -1.0),
        ("energy_offsets", {"inactive": 0.5}),
        ("energy_offsets", {"inactive": -0.3, "nuclear_repulsion_energy": 0.8}),
        ("source_fields", {}),
    ):
        raw = json.loads(original)
        raw["metadata"][key] = incorrect
        path.write_text(json.dumps(raw))
        with pytest.raises(NoUsableCacheError):
            run_step(cfg, report, parents, mode=StepMode.CACHE_ONLY)
    rebuilt = rebuild_cache_step(cfg, report, parents)
    assert list(rebuilt.state.by_id) == ["7"]


def test_hamiltonian_worker_checks_link_before_measuring(tmp_path):
    pytest.importorskip("qiskit")
    from chemrefine.engines.qiskit.experiment import run_report_worker

    report = _step(2, "properties", "pauli_measurement", observable="hamiltonian")
    cfg = _config(tmp_path, _solve(), report)
    out = _sidecar(cfg, "7", ["state.json"])
    state = out.parent / "state.json"
    _molecular_checkpoint(state, 1.0)
    row = plan_link(cfg, report).bind(report, "7", out, "key")
    _molecular_checkpoint(state, 2.0)
    with pytest.raises(ConfigError, match="no longer matches"):
        run_report_worker(
            {"experiment": row.options["algorithm"]}, tmp_path / "out.json", source=row.identity
        )


@pytest.mark.parametrize("action", ["run", "rerun"])
def test_invalid_report_source_cannot_invalidate_previous_results(tmp_path, action):
    """Reject impossible transfers before a fresh run can discard a valid cache."""
    from chemrefine.recovery import Action, execute

    config = _config(
        tmp_path,
        _solve(algorithm="exact"),
        _step(2, "properties", "pauli_measurement", observable={"ZZ": 1}),
    )
    saved = config.step_dir(config.steps[0]) / "_cache" / "step.json"
    saved.parent.mkdir(parents=True)
    saved.write_text("retained")
    with pytest.raises(ConfigError, match="cannot export"):
        execute(config, Action(action))
    assert saved.read_text() == "retained"
