"""Local H2 comparisons use one verified state and never submit the hardware example."""

from __future__ import annotations

import json
import runpy
import shutil
import sys
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from chemrefine import cache, pipeline
from chemrefine.cli import app
from chemrefine.config import load_config
from chemrefine.engines.api import plan_inputs
from chemrefine.engines.qiskit.benchmark import benchmark_report
from chemrefine.errors import CacheError, ConfigError, OutputParseError
from chemrefine.inspection import inspect_step
from chemrefine.state import PipelineState

_TUTORIALS = Path(__file__).resolve().parents[1] / "examples/tutorials"


def test_h2_verification_matches_explicit_shot_filtering():
    """The standard XX group has no ZZ bit. Only a joint Bell readout can filter it."""
    estimate = runpy.run_path(str(_TUTORIALS / "qiskit_hardware/mitigation.py"))["sector_estimates"]
    terms = {"IZ": 0.4, "ZI": -0.4, "ZZ": -0.01, "XX": 0.18}
    scalar = -0.33

    def moments(strings):
        pairs = [(1 - 2 * int(s[1]), 1 - 2 * int(s[0])) for s in strings]
        return [sum(v) / len(v) for v in zip(*[(a, b, a * b) for a, b in pairs], strict=True)]

    z = moments(["00", "01", "01", "01", "10", "11"])
    bell = moments(["00", "01", "01", "10", "10", "10", "11"])
    partial = estimate(terms, scalar, z, bell[:1])
    full = estimate(terms, scalar, z, bell)
    # Z keeps three 01 and one 10. Bell keeps three 10 and one 11.
    z_energy = scalar + 0.4 * (-0.5) - 0.4 * 0.5 + 0.01
    assert partial["verified_Ha"] == pytest.approx(z_energy + 0.18 / 7)
    assert full["verified_Ha"] == pytest.approx(z_energy + 0.18 * 0.5)
    assert partial["energy_Ha"] == full["energy_Ha"]
    assert full["z_weight"] == pytest.approx(4 / 6)
    assert full["bell_weight"] == pytest.approx(4 / 7)
    assert "bell_weight" not in partial
    assert estimate(terms, scalar, [-1, 1, -1.02], [0])["z_weight"] == pytest.approx(1.01)
    with pytest.raises(ValueError, match="odd-sector weight"):
        estimate(terms, scalar, moments(["00", "11"]), bell)
    with pytest.raises(ValueError, match="odd-sector weight"):
        estimate(terms, scalar, z, moments(["00", "01"]))
    with pytest.raises(ValueError, match="three joint"):
        estimate(terms, scalar, z, bell[:2])


def _copy(root):
    """Use the shipped YAML and geometry, with no outputs from a checkout."""
    for directory in ("qiskit_sp", "qiskit_hardware"):
        shutil.copytree(
            _TUTORIALS / directory,
            root / directory,
            ignore=shutil.ignore_patterns("outputs*", "__pycache__"),
        )
    return root / "qiskit_hardware/input.yaml"


def test_hardware_is_only_an_opt_in_suffix(tmp_path):
    """The offline benchmark's cache is also the prefix of the QPU template."""
    offline = _copy(tmp_path)
    local = load_config(offline)
    remote = load_config(offline.with_name("hardware.yaml"))
    assert local.steps == remote.steps[:4] and len(remote.steps) == 5
    assert local.output_dir == remote.output_dir
    assert [s.name for s in remote.steps] == ["exact", "vqe", "ideal_shots", "noisy", "hardware"]
    noise = local.steps[3].options["algorithm"]["options"]["sampler"]["options"]
    assert noise["fake_backend"] == "FakeManilaV2" and "backend_name" not in noise
    device = remote.steps[4].options["algorithm"]["options"]["sampler"]["options"]
    assert "fake_backend" not in device and device["backend_name"].startswith("REPLACE_")
    assert device["account_name"].startswith("REPLACE_")
    assert "token" not in device
    for cfg in (local, remote):
        with pytest.raises(CacheError, match="no completed benchmark"):
            benchmark_report(cfg)
        assert not cfg.output_dir.exists()


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda c: c.update(input="never_read.csv"), "one XYZ"),
        (lambda c: c["steps"][1]["options"].update(estimator="aer_statevector"), "ideal"),
        (lambda c: c["steps"][0]["options"].update(mapper="jordan_wigner"), "sector"),
        (
            lambda c: c["steps"][2]["options"]["algorithm"]["options"].update(observable={"ZI": 1}),
            "observable: hamiltonian",
        ),
        (
            lambda c: c["steps"][3]["options"]["algorithm"]["options"].update(
                sampler="statevector"
            ),
            "fake device",
        ),
    ],
)
def test_unrelated_workflows_are_not_labeled_benchmarks(tmp_path, change, reason):
    path = _copy(tmp_path)
    raw = yaml.safe_load(path.read_text())
    change(raw)
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match=reason):
        benchmark_report(load_config(path))
    assert not (path.parent / "outputs").exists()


def test_report_checks_the_actual_geometry_and_integral_input(tmp_path):
    path = _copy(tmp_path)
    cfg = load_config(path)
    molecule = cfg.input.read_text()
    cfg.input.write_text(molecule + "\n" + molecule)
    with pytest.raises(ConfigError, match="exactly one"):
        benchmark_report(cfg)
    cfg.input.write_text(molecule.replace("0.735000", "0.759000"))
    with pytest.raises(ConfigError, match="H2/STO-3G"):
        benchmark_report(cfg)
    cfg.input.write_text(molecule)
    for step in cfg.steps[:2]:
        del step.options["integral_source"]
    with pytest.raises(ConfigError, match="stored molecular integrals"):
        benchmark_report(cfg)
    assert not cfg.output_dir.exists()


@pytest.fixture(scope="module")
def offline_run(tmp_path_factory):
    """Run the real CPU and fake SDK workers once. Never execute hardware.yaml."""
    for provider in ("qiskit_nature", "qiskit_ibm_runtime", "qiskit_aer", "qiskit_mitigation"):
        if find_spec(provider) is None:
            pytest.skip(f"optional provider {provider} not installed")
    root = tmp_path_factory.mktemp("offline-h2")
    path = _copy(root)
    config = load_config(path)
    assert len(config.steps) == 4
    settings = config.steps[-1].options["algorithm"]["options"]["sampler"]["options"]
    assert settings["fake_backend"] == "FakeManilaV2" and "backend_name" not in settings
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HOME", str(root))
        mp.setenv("CHEMREFINE_HOME", str(root / "home"))
        mp.setenv("QISKIT_PARALLEL", "FALSE")
        for name in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "RAYON_NUM_THREADS",
        ):
            mp.setenv(name, "1")
        for step in config.steps:
            step.options["backend_python"] = sys.executable
        outcomes = pipeline.run(config)
        assert len(outcomes) == 4
    return path


def _snapshot(root):
    """Detect writes, including timestamp-only rewrites, while inspecting a run."""
    return {p.relative_to(root): p.stat().st_mtime_ns for p in root.rglob("*")}


def test_offline_h2_report_and_cli_are_read_only(offline_run, monkeypatch):
    """Inspect both YAML files without starting a worker or resolving any provider."""

    def forbidden(*args, **kwargs):
        pytest.fail("an inspection must not schedule or provision work")

    monkeypatch.setattr(pipeline, "run", forbidden)
    monkeypatch.setattr(pipeline, "preflight_backends", forbidden)
    before = _snapshot(offline_run.parent)
    report = benchmark_report(load_config(offline_run))
    assert report["num_qubits"] == 2 and report["mapping"] == "parity"
    assert report["structure_id"] == "0"
    assert report["energy_offsets"]["nuclear_repulsion_energy"] == pytest.approx(0.719969)
    exact, vqe, ideal, noisy, hardware = report["rows"]
    reference = report["reference_energy_hartree"]
    assert reference == pytest.approx(-1.1373060357534, abs=1e-9)
    assert exact["total_energy_hartree"] == reference
    assert vqe["total_energy_hartree"] == pytest.approx(reference, abs=1e-7)
    assert [row["jobs"] for row in (exact, vqe, ideal, noisy)] == [0, 0, 0, 4]
    assert len(noisy["job_ids"]) == 4
    assert noisy["backend"] == "FakeManilaV2"
    for directory, row in (("step3_ideal_shots", ideal), ("step4_noisy", noisy)):
        path = offline_run.parent / "outputs" / directory / "0/experiment/artifact.json"
        groups = json.loads(path.read_text())["metadata"]["groups"]
        requests = [g[stage] for stage in ("pilot_sampling", "sampling") for g in groups]
        assert [r["request_index"] for r in requests] == list(range(4))
        assert [i for r in requests for i in r.get("provider_job_ids", [])] == row["job_ids"]
        if row is ideal:
            assert all(
                "provider_job_ids" not in r and "provider_backend" not in r for r in requests
            )
        else:
            assert all(r["provider_backend"] == "fake_manila" for r in requests)
    for measured in (ideal, noisy):
        assert measured["shots"] == 8192 and measured["standard_error"] > 0
        assert measured["provenance"]["package_versions"]["qiskit"]
        assert measured["total_energy_hartree"] == pytest.approx(
            measured["active_energy_hartree"] + sum(report["energy_offsets"].values())
        )
        delta = measured["total_energy_hartree"] - reference
        assert measured["error_hartree"] == pytest.approx(delta)
        assert measured["absolute_error_hartree"] == pytest.approx(abs(delta))
        assert measured["relative_error"] == pytest.approx(abs(delta / reference))
    assert hardware["status"] == "missing" and hardware["total_energy_hartree"] is None
    assert hardware["jobs"] is None and hardware["job_ids"] == []
    cli = CliRunner()
    text = cli.invoke(app, ["qiskit", "report", str(offline_run)])
    assert text.exit_code == 0, text.output
    assert "FakeManilaV2" in text.output and "missing" in text.output
    remote = cli.invoke(
        app, ["qiskit", "report", str(offline_run.with_name("hardware.yaml")), "--json"]
    )
    assert remote.exit_code == 0, remote.output
    data = json.loads(remote.output)
    assert data["rows"][:-1] == report["rows"][:-1]
    assert data["rows"][-1]["status"] == "missing"
    assert "REPLACE_WITH_SAVED_ACCOUNT" not in remote.output
    assert _snapshot(offline_run.parent) == before


@pytest.fixture
def copied_run(offline_run, tmp_path):
    """Relocate an accepted run before each independent corruption test."""
    shutil.copytree(offline_run.parent.parent, tmp_path, dirs_exist_ok=True)
    return load_config(tmp_path / "qiskit_hardware/input.yaml")


def test_report_refuses_stale_or_ambiguous_manifest(copied_run):
    config = plan_inputs(copied_run)
    first = config.steps[0]
    parents = pipeline.bootstrap(config)
    ctx, state = inspect_step(config, first, parents)
    assert state is not None
    path = cache.manifest_path(ctx.step_dir)
    manifest = json.loads(path.read_text())
    manifest["files"][0]["row_key"] = "changed"
    path.write_text(json.dumps(manifest))
    with pytest.raises(CacheError, match="manifest"):
        inspect_step(config, first, parents)
    path.unlink()
    with pytest.raises(CacheError, match="incomplete"):
        inspect_step(config, first, parents)


def test_report_rejects_changed_settings_and_corrupt_counts(copied_run):
    algorithm = copied_run.steps[2].options["algorithm"]["options"]
    algorithm["measurement"]["shots"] = 1024
    with pytest.raises(CacheError, match="stale"):
        benchmark_report(copied_run)
    algorithm["measurement"]["shots"] = 8192
    path = copied_run.output_dir / "step3_ideal_shots/0/experiment/artifact.json"
    raw = json.loads(path.read_text())
    raw["metadata"]["total_energy_hartree"] += 1.0
    path.write_text(json.dumps(raw))
    with pytest.raises(OutputParseError, match="total energy"):
        benchmark_report(copied_run)


def test_report_cannot_relabel_a_device_or_use_unverified_jobs(copied_run):
    path = copied_run.output_dir / "step4_noisy/0/experiment/artifact.json"
    raw = json.loads(path.read_text())
    original = path.read_bytes()
    raw["metadata"]["groups"][0]["sampling"]["options"]["fake_backend"] = "FakeOther"
    path.write_text(json.dumps(raw))
    with pytest.raises(CacheError, match="sampler disagrees"):
        benchmark_report(copied_run)
    path.write_bytes(original)
    next((path.parent / "provider_jobs").glob("*.json")).unlink()
    with pytest.raises(CacheError, match="Runtime job journal"):
        benchmark_report(copied_run)


def test_report_checks_molecular_sidecar_against_cached_energy(copied_run):
    path = copied_run.output_dir / "step1_exact/0/step1_0.json"
    raw = json.loads(path.read_text())
    result = raw["engine_metadata"]["result"]
    result["total_energy_hartree"] += 1
    path.write_text(json.dumps(raw))
    with pytest.raises(CacheError, match="inconsistent molecular"):
        benchmark_report(copied_run)
    del result["total_energy_hartree"]
    path.write_text(json.dumps(raw))
    with pytest.raises(CacheError, match="invalid benchmark metadata"):
        benchmark_report(copied_run)


@pytest.mark.parametrize("invalid", ["empty", "wrong_id"])
def test_report_rejects_mismatched_survivors(tmp_path, monkeypatch, invalid):
    from chemrefine.engines.qiskit import benchmark

    def inspect(config, step, parents):
        survivors = () if invalid == "empty" else (replace(parents.structures[0], id="4"),)
        return None, PipelineState(survivors)

    monkeypatch.setattr(benchmark, "inspect_step", inspect)
    with pytest.raises(CacheError, match="benchmark"):
        benchmark_report(load_config(_copy(tmp_path)))


@pytest.mark.parametrize("engine", ["pyscf", "qiskit"])
def test_read_only_inspection_reapplies_filters_without_sdk(tmp_path, engine):
    """Exercise the shared inspector with and without an engine-specific validator."""
    from chemrefine.engines.api import get_step_engine
    from chemrefine.state import StepInputs, StepResults
    from chemrefine.step import build_context, derive_step_key

    path = _copy(tmp_path)
    raw = yaml.safe_load(path.read_text())
    raw["steps"] = [
        {
            "step": 1,
            "engine": engine,
            "operation": "sp",
            "sample": {"method": "min", "count": 1},
            "options": {"method": "hf", "basis": "sto-3g"} if engine == "pyscf" else {},
        }
    ]
    path.write_text(yaml.safe_dump(raw))
    config = load_config(path)
    initial = pipeline.bootstrap(config).structures[0]
    parents = PipelineState((initial, replace(initial, id="1")))
    first = config.steps[0]
    runner = get_step_engine(first)
    ctx = build_context(config, first, parents, runner)
    key = derive_step_key(ctx, first, runner)
    jobs = []
    for structure in parents.structures:
        output = ctx.step_dir / structure.id / f"step1_{structure.id}.json"
        output.parent.mkdir(parents=True)
        output.write_text('{"engine_metadata": {}}')
        jobs.append((output.with_suffix(".py"), output, structure.id))
    cache.save_manifest(
        StepInputs(files=tuple(jobs)),
        ctx.step_dir,
        operation="sp",
        engine=engine,
        stamp=key.manifest_stamp(),
    )
    results = StepResults(
        structures=tuple(replace(s, energy_hartree=-float(s.id)) for s in parents.structures)
    )
    cache.save(
        step_cfg=first, key=key, results=results, step_dir=ctx.step_dir, chemrefine_version="test"
    )
    _, state = inspect_step(config, first, parents)
    assert state is not None and [s.id for s in state.structures] == ["1"]
    manifest = cache.manifest_path(ctx.step_dir)
    record = json.loads(manifest.read_text())
    record["files"].reverse()
    manifest.write_text(json.dumps(record))
    with pytest.raises(CacheError, match="manifest"):
        inspect_step(config, first, parents)
    manifest.unlink()
    with pytest.raises(CacheError, match="stale"):
        inspect_step(config, first, parents)


def test_report_rejects_fake_device_in_hardware_slot(tmp_path):
    path = _copy(tmp_path)
    remote = load_config(path.with_name("hardware.yaml"))
    remote.steps[4].options["algorithm"] = remote.steps[3].options["algorithm"]
    with pytest.raises(ConfigError, match="optional hardware"):
        benchmark_report(remote)


def test_inconsistent_mapping_cannot_be_compared(copied_run):
    path = copied_run.output_dir / "step1_exact/0/step1_0.json"
    data = json.loads(path.read_text())
    data["engine_metadata"]["mapping"]["options"]["two_qubit_reduction"] = False
    path.write_text(json.dumps(data))
    with pytest.raises(CacheError, match="mapping"):
        benchmark_report(copied_run)


def test_report_does_not_mix_preparations(copied_run, monkeypatch):
    """A changed canonical file between validation and reporting must still identify step 2."""
    from chemrefine.engines.qiskit import benchmark
    from chemrefine.engines.qiskit.artifacts.bundles import read_bundle

    def replaced(path, **kwargs):
        bundle = read_bundle(path, **kwargs)
        bundle.description.metadata["source"]["step"] = 1
        return bundle

    monkeypatch.setattr(benchmark, "read_bundle", replaced)
    with pytest.raises(CacheError, match="same VQE preparation"):
        benchmark_report(copied_run)


def test_optional_result_requires_matching_journal_without_submitting(copied_run, monkeypatch):
    """Mock a fifth read in memory using the fake simulator's observations only."""
    from types import SimpleNamespace

    from chemrefine.engines.qiskit import benchmark
    from chemrefine.engines.qiskit.artifacts.bundles import read_bundle
    from chemrefine.engines.qiskit.components.journal import read_journal

    config = load_config(copied_run.output_dir.parent / "hardware.yaml")
    config.steps[4].options["algorithm"]["options"]["sampler"]["options"]["backend_name"] = "mock"
    local = config.output_dir / "step4_noisy/0/experiment"
    records = list(read_journal(local / "provider_jobs"))
    empty = False

    def inspect(planned, step, parents):
        if step.step != 5:
            return inspect_step(planned, step, parents)
        return SimpleNamespace(step_cfg=step, step_dir=planned.step_dir(step)), parents

    def artifact(path, **options):
        if "step5_hardware" not in path.parts:
            return read_bundle(path, **options)
        bundle = read_bundle(local / path.name, **options)
        if empty:
            bundle.description.metadata.update(groups=[], shots=0)
        for group in bundle.description.metadata["groups"]:
            for which in ("pilot_sampling", "sampling"):
                group[which]["options"] = {"backend_name": "mock"}
                group[which]["provider_backend"] = "mock"
        return bundle

    monkeypatch.setattr(benchmark, "inspect_step", inspect)
    monkeypatch.setattr(benchmark, "read_bundle", artifact)
    monkeypatch.setattr(
        benchmark,
        "read_journal",
        lambda path, **kwargs: (
            records if "step5_hardware" in path.parts else read_journal(path, **kwargs)
        ),
    )
    with pytest.raises(CacheError, match="Runtime job journal"):
        benchmark_report(config)
    for index, record in enumerate(records):
        records[index] = record.model_copy(
            update={"summary": record.summary.model_copy(update={"backend": "mock"})}
        )
    result = benchmark_report(config)
    assert result["rows"][-1]["status"] == "complete"
    assert result["rows"][-1]["backend"] == "mock"
    empty = True
    with pytest.raises(CacheError, match="zero-shot"):
        benchmark_report(config)
    assert not config.step_dir(config.steps[-1]).exists()


def test_cli_rejects_unverified_runtime_settings_without_opening_an_account(tmp_path):
    """Report failure is a typed refusal, never a credential lookup or a simulated row."""
    path = _copy(tmp_path)
    raw = yaml.safe_load(path.read_text())
    settings = raw["steps"][3]["options"]["algorithm"]["options"]["sampler"]["options"]
    settings["backend_name"] = "unexpected_second_target"
    path.write_text(yaml.safe_dump(raw))
    result = CliRunner().invoke(app, ["qiskit", "report", str(path), "--json"])
    assert result.exit_code == ConfigError.exit_code
    assert "invalid Runtime sampler settings" in result.output
    assert "unexpected_second_target" not in result.output
    assert not (path.parent / "outputs").exists()


def _requests():
    """One pilot and one production request for an in-memory mock target."""
    return [
        {
            "pilot_shots": 2,
            "shots": 6,
            "pilot_sampling": {
                "request_index": 0,
                "provider_job_ids": ["pilot"],
                "provider_backend": "mock",
            },
            "sampling": {
                "request_index": 1,
                "provider_job_ids": ["production"],
                "provider_backend": "mock",
            },
        }
    ]


def _report_options(**runtime):
    """Construct inspection settings only, with no account or provider construction."""
    from chemrefine.engines.qiskit.experiment import ReportOptions

    return ReportOptions.from_raw(
        {
            "source": "previous",
            "algorithm": {
                "name": "pauli_measurement",
                "options": {
                    "observable": "hamiltonian",
                    "sampler": {
                        "name": "ibm_runtime",
                        "options": {"backend_name": "mock", **runtime},
                    },
                },
            },
        }
    )


def _completed(directory, identifier, shots):
    """Record a completed mock request with a local intent and no service calls."""
    from chemrefine.engines.qiskit.components.journal import (
        RequestJournal,
        RequestSummary,
        request_digest,
    )

    journal = RequestJournal(directory)
    summary = RequestSummary(
        kind="sampler", backend="mock", implementation="executor", pub_count=1, nominal_shots=shots
    )
    record = journal.begin(request_digest(identifier.encode()), summary)
    submitted = journal.update(record, "submitted", job_id=identifier)
    return journal.update(submitted, "completed")


def test_explicit_retrieval_checks_own_archived_jobs_only(tmp_path):
    """A previously completed job can stay in the prior attempt on retrieval."""
    from chemrefine.engines.qiskit.benchmark import _verified_jobs

    structure = tmp_path / "step5_hardware/0"
    directory = structure / "experiment"
    archive = structure / "attempt1/experiment/provider_jobs"
    current = directory / "provider_jobs"
    options = _report_options(retrieve_job_ids=["pilot", "production"])
    groups = _requests()
    production = _completed(current, "production", 6)
    _completed(structure.parent / "1/attempt1/experiment/provider_jobs", "pilot", 2)
    with pytest.raises(CacheError, match="Runtime job journal"):
        _verified_jobs(directory, options, groups)
    _completed(archive, "pilot", 2)
    before = _snapshot(tmp_path)
    with pytest.raises(CacheError, match="Runtime job journal"):
        _verified_jobs(directory, _report_options(), groups)
    assert _verified_jobs(directory, options, groups) == ["pilot", "production"]
    reverse = _report_options(retrieve_job_ids=["production", "pilot"])
    with pytest.raises(CacheError, match="retrieval order"):
        _verified_jobs(directory, reverse, groups)
    external = _report_options(journal_dir=str(current), retrieve_job_ids=["pilot", "production"])
    with pytest.raises(CacheError, match="Runtime job journal"):
        _verified_jobs(directory, external, groups)
    explicit = _report_options(
        journal_dir=str(current),
        journal_history_dirs=[str(archive)],
        retrieve_job_ids=["pilot", "production"],
    )
    assert _verified_jobs(directory, explicit, groups) == ["pilot", "production"]
    assert _snapshot(tmp_path) == before
    small = _report_options(retrieve_job_ids=["pilot", "production"], max_journal_records=1)
    with pytest.raises(CacheError, match="history exceeds"):
        _verified_jobs(directory, small, groups)
    # On retrieval an archived submitted record can have a completed current copy.
    previous = production.model_copy(update={"state": "submitted"})
    saved = archive / f"{previous.request_id}.json"
    saved.write_text(previous.model_dump_json())
    assert _verified_jobs(directory, options, groups) == ["pilot", "production"]
    saved.write_text(previous.model_copy(update={"request_digest": "0" * 64}).model_dump_json())
    with pytest.raises(CacheError, match="conflicting"):
        _verified_jobs(directory, options, groups)


def test_journal_and_sample_provenance_must_agree_per_request(tmp_path):
    """Changing IDs, order, target or shots must fail even when totals still match."""
    from chemrefine.engines.qiskit.benchmark import _verified_jobs
    from chemrefine.engines.qiskit.components.journal import (
        RequestJournal,
        RequestSummary,
        request_digest,
    )

    journal = tmp_path / "provider_jobs"
    summary = RequestSummary(kind="sampler", implementation="executor", backend="mock")
    RequestJournal(journal).begin(request_digest(b"unrelated"), summary)
    _completed(journal, "pilot", 2)
    _completed(journal, "production", 6)
    groups, options = _requests(), _report_options()
    assert _verified_jobs(tmp_path, options, groups) == ["pilot", "production"]
    groups[0].update(pilot_shots=3, shots=5)
    with pytest.raises(CacheError, match="Runtime job journal"):
        _verified_jobs(tmp_path, options, groups)
    bad_samples: list[dict[str, object]] = [
        {"provider_job_ids": []},
        {"provider_job_ids": ["pilot"]},
        {"request_index": 0},
        {"provider_job_ids": None},
    ]
    for invalid in bad_samples:
        groups = _requests()
        groups[0]["sampling"].update(invalid)
        with pytest.raises(CacheError, match="one distinct provider job ID"):
            _verified_jobs(tmp_path, options, groups)
    with pytest.raises(CacheError, match="Runtime job journal"):
        _verified_jobs(tmp_path, _report_options(backend_name="different"), _requests())


def test_sample_retains_only_runtime_job_identity(monkeypatch):
    """A provider-independent fake result cannot inject arbitrary provider metadata."""
    from types import SimpleNamespace

    from chemrefine.engines.qiskit.components.sampling import SamplingSession
    from chemrefine.engines.qiskit.context import SamplerResource
    from chemrefine.engines.qiskit.registry import SAMPLERS

    measured = SimpleNamespace(num_qubits=1)
    metadata: dict[str, object] = {
        "provider_job_ids": ("local-id",),
        "jobs": [{"unused": "private"}],
    }

    class Result(list):
        """Expose the public attributes of a V2 primitive result."""

    result = Result(
        [SimpleNamespace(data=SimpleNamespace(meas=SimpleNamespace(get_counts=lambda: {"0": 4})))]
    )
    result.metadata = metadata
    sampler = SimpleNamespace(
        backend=SimpleNamespace(name="fake_manila"),
        run=lambda *args, **kwargs: SimpleNamespace(result=lambda: result),
    )
    monkeypatch.setattr(SAMPLERS, "build", lambda *args, **kwargs: SamplerResource(sampler))
    from chemrefine.engines.qiskit.options import ComponentSelection

    selected = ComponentSelection(name="ibm_runtime", options={"fake_backend": "FakeManilaV2"})
    with SamplingSession(selected) as session:
        first = session._sample_measured(measured, 4)
        assert first.metadata["provider_job_ids"] == ["local-id"]
        assert first.metadata["provider_backend"] == "fake_manila"
        assert "jobs" not in first.metadata
        for invalid in (None, [], ["a", "b"], [None], [""]):
            metadata["provider_job_ids"] = invalid
            with pytest.raises(ConfigError, match="one provider job ID"):
                session._sample_measured(measured, 4)
