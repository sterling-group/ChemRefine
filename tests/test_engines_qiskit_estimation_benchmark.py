"""Provider-free inspection of one-PUB IBM estimator benchmark records."""

from __future__ import annotations

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from chemrefine.cli import app
from chemrefine.config import load_config
from chemrefine.engines.qiskit import benchmark
from chemrefine.engines.qiskit.components.journal import (
    RequestJournal,
    RequestSummary,
    request_digest,
)
from chemrefine.engines.qiskit.experiment import ReportOptions
from chemrefine.errors import CacheError, ConfigError

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples/tutorials/qiskit_hardware"


def test_kingston_comparison_reads_only_hardware_and_exact_rows(monkeypatch, capsys):
    """A missing QPU result must never be filled from the local simulator."""
    raw: dict[str, object] = {
        "backend": "ibm_kingston",
        "status": "missing",
        "total_energy_hartree": None,
        "job_ids": [],
    }
    treated = dict(raw)

    def read(config):
        row = raw if config.steps[-1].name == "kingston_unmitigated" else treated
        return {"reference_energy_hartree": -1.1, "rows": [{"total_energy_hartree": -0.8}, row]}

    monkeypatch.setattr(benchmark, "benchmark_report", read)
    compare = runpy.run_path(str(_EXAMPLES / "compare_kingston.py"))["compare"]
    compare()
    pending = capsys.readouterr().out
    assert pending.count("pending") == 3 and "-0.800" not in pending
    raw.update(
        status="complete",
        total_energy_hartree=-1.05,
        shots=8064,
        job_ids=["one"],
        trex=False,
        zne=False,
        z_verification=None,
    )
    treated.update(
        status="complete",
        total_energy_hartree=-1.102,
        shots=8064,
        job_ids=["two"],
        trex=True,
        zne=True,
        z_verification={"pauli": "ZZ", "sector": -1},
        unverified_total_energy_hartree=-1.09,
    )
    compare()
    output = capsys.readouterr().out
    assert "+50.0000" in output and "+10.0000" in output and "-2.0000" in output
    assert output.rstrip().endswith(" 2.0000")
    treated["job_ids"] = raw["job_ids"]
    with pytest.raises(ValueError, match="distinct"):
        compare()


def _estimator_report(*, hardware=False, retrieve=()):
    """Use the shipped controls, substituting only a synthetic journal target."""
    config = load_config(_EXAMPLES / "mitigated_hardware.yaml")
    step = config.steps[4 if hardware else 3]
    options = step.options["algorithm"]["options"]["estimator"]["options"]
    if hardware:
        options["backend_name"] = "mock_qpu"
        options.pop("account_name")
        options["retrieve_job_ids"] = list(retrieve)
    return ReportOptions.from_raw(step.options)


def _metadata(**changes):
    """Stand in for an already validated numerical product. No real QPU data is used."""
    return {
        "provider_job_ids": ["mock_id"],
        "provider_backend": "fake_manila",
        "nominal_shots": 4608,
        "shots": 8064,
        "calibration_shots": 1152,
        "shots_per_basis": 1152,
        "measurement_bases": 2,
        "twirling_randomizations": 32,
        "noise_factors": [1, 3, 5],
        "standard_error": None,
        "trex": True,
        "zne": True,
        "z_verification": {"pauli": "ZZ", "sector": -1},
        "sector_weight": 0.94,
        "unverified_total_energy_hartree": -1.1,
        "total_energy_hartree": -1.13,
        "active_energy_hartree": -1.85,
        "energy_offsets": {"nuclear_repulsion_energy": 0.72},
        "execution_provenance": {"provider_profile": "qiskit-runtime"},
        "source": {"step": 2, "root": 0},
        **changes,
    }


def _record(directory, *, state="completed", **changes):
    """Write only synthetic local journal entries, never a provider request."""
    journal = RequestJournal(directory / "provider_jobs")
    fields = {
        "kind": "estimator",
        "backend": "fake_manila",
        "implementation": "executor",
        "pub_count": 1,
        "nominal_shots": 4608,
    }
    summary = RequestSummary(**(fields | changes))
    intent = journal.begin(request_digest(b"mock estimator request"), summary)
    submitted = journal.update(intent, "submitted", job_id="mock_id")
    if state == "completed":
        journal.update(submitted, "completed")


def test_estimator_can_replace_either_or_both_runtime_rows():
    offline = load_config(_EXAMPLES / "mitigated.yaml")
    assert benchmark._layout(offline) == ["exact", "statevector", "statevector", "FakeManilaV2"]
    configured = load_config(_EXAMPLES / "mitigated_hardware.yaml")
    assert benchmark._layout(configured)[3:] == ["FakeManilaV2", "ibm_kingston"]
    control = load_config(_EXAMPLES / "unmitigated_hardware.yaml")
    assert benchmark._layout(control) == benchmark._layout(configured)
    original = load_config(_EXAMPLES / "hardware.yaml")
    original.steps[4].options["algorithm"]["options"]["sampler"]["options"]["backend_name"] = (
        "ibm_kingston"
    )
    for index in (3, 4):
        mixed = configured.model_copy(deep=True)
        mixed.steps[index] = original.steps[index]
        assert benchmark._layout(mixed) == benchmark._layout(configured)
    configured.steps[2].options["algorithm"] = configured.steps[3].options["algorithm"]
    with pytest.raises(ConfigError, match="statevector shots"):
        benchmark._layout(configured)


@pytest.mark.parametrize(
    "edits",
    [
        {"kind": "sampler"},
        {"nominal_shots": 8064},
        {"pub_count": 2},
        {"implementation": "legacy_v2"},
        {"backend": "different"},
        {"state": "submitted"},
    ],
)
def test_estimator_checks_the_actual_publication_and_nominal_budget(tmp_path, edits):
    """An expanded shot count cannot be substituted for the journaled nominal count."""
    _record(tmp_path, **edits)
    with pytest.raises(CacheError, match="Runtime job journal"):
        benchmark._estimator_fields(tmp_path, _estimator_report(), _metadata())


@pytest.mark.parametrize("shots", [0, 4609, True])
def test_estimator_refuses_invalid_or_over_budget_nominal_shots(tmp_path, shots):
    with pytest.raises(CacheError, match="nominal shots"):
        benchmark._estimator_fields(tmp_path, _estimator_report(), _metadata(nominal_shots=shots))


def test_estimator_requires_one_job_and_uses_only_explicit_retrieval_history(tmp_path):
    directory = tmp_path / "0/experiment"
    _record(tmp_path / "0/attempt1/experiment", backend="mock_qpu")
    data = _metadata(provider_backend="mock_qpu")
    with pytest.raises(CacheError, match="Runtime job journal"):
        benchmark._estimator_fields(directory, _estimator_report(hardware=True), data)
    wrong = _estimator_report(hardware=True, retrieve=("other",))
    with pytest.raises(CacheError, match="explicit retrieval"):
        benchmark._estimator_fields(directory, wrong, data)
    replay = _estimator_report(hardware=True, retrieve=("mock_id",))
    fields = benchmark._estimator_fields(directory, replay, data)
    assert fields["job_ids"] == ["mock_id"]
    assert fields["nominal_shots"] == 4608
    assert fields["calibration_shots"] == 1152
    for ids in ([], ["mock_id", "extra"]):
        with pytest.raises(CacheError, match="one distinct provider job ID"):
            benchmark._estimator_fields(directory, replay, data | {"provider_job_ids": ids})
    assert not directory.exists()


@pytest.mark.parametrize("verify", [True, False])
def test_cli_shows_estimator_controls_and_nullable_uncertainty(tmp_path, monkeypatch, verify):
    """Exercise the text and JSON CLI without loading any optional SDK."""
    path = _EXAMPLES / "mitigated.yaml"
    config = load_config(path)
    step = config.steps[3]
    data = _metadata()
    if not verify:
        data.update(
            z_verification=None,
            sector_weight=None,
            shots=2304,
            calibration_shots=0,
            noise_factors=[],
            twirling_randomizations=1,
            unverified_total_energy_hartree=-1.13,
            trex=False,
            zne=False,
        )
        controls = step.options["algorithm"]["options"]
        controls.pop("z_verification")
        controls["estimator"]["options"].update(trex=False, zne={"enable": False})
    ctx = SimpleNamespace(step_dir=tmp_path, step_cfg=step)
    _record(tmp_path / "0/experiment")
    monkeypatch.setattr(
        benchmark, "read_bundle", lambda *args, **kwargs: SimpleNamespace(metadata=data)
    )
    row = benchmark._measurement(ctx, "0", "FakeManilaV2")
    assert row["jobs"] == 1 and row["job_ids"] == ["mock_id"]
    assert row["algorithm"] == "pauli_estimation"
    assert row["standard_error"] == data["standard_error"]
    row.update(name="noisy", backend="FakeManilaV2", error_hartree=0.007, status="complete")
    monkeypatch.setattr(benchmark, "benchmark_report", lambda config: {"rows": [row]})
    cli = CliRunner()
    text = cli.invoke(app, ["qiskit", "report", str(path)])
    assert text.exit_code == 0, text.output
    assert "4608 nominal shots" in text.output
    assert "—" in next(line for line in text.output.splitlines() if line.startswith("noisy"))
    if verify:
        assert "8064 expanded" in text.output and "1152 calibration" in text.output
        assert "TREX=on" in text.output and "ZNE=on" in text.output
        assert "ZZ sector -1" in text.output and "weight=0.940000" in text.output
        assert "before verification -1.10000000 Ha" in text.output
    else:
        assert "TREX=off" in text.output and "ZNE=off" in text.output
        assert "before verification" not in text.output
        assert "2304 expanded" in text.output and "0 calibration" in text.output
    document = cli.invoke(app, ["qiskit", "report", str(path), "--json"])
    assert document.exit_code == 0, document.output
    assert json.loads(document.output)["rows"] == [row]
