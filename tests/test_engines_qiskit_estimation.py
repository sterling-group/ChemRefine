"""Z-sector estimation, mitigation budgets and H2 integration without a service account."""

from __future__ import annotations

import itertools
import runpy
import shutil
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest
import yaml

from chemrefine import pipeline
from chemrefine.config import load_config
from chemrefine.engines.api import get_engine, require_hardware_access
from chemrefine.engines.qiskit.benchmark import benchmark_report
from chemrefine.engines.qiskit.components.runtime_options import RuntimeEstimatorOptions
from chemrefine.engines.qiskit.estimates import _estimation_cost, estimate_work, format_estimate
from chemrefine.engines.qiskit.experiment import ReportOptions, run_experiment
from chemrefine.engines.qiskit.experiments.estimation import (
    EstimationExperimentOptions,
    ZVerification,
    acquisition,
    estimates,
)
from chemrefine.errors import ConfigError
from chemrefine.hardware_access import allow_hardware

_TUTORIALS = Path(__file__).resolve().parents[1] / "examples/tutorials"
_CHECK = {"pauli": "ZZ", "sector": -1}
_OBSERVABLE = {"II": -1.0, "IZ": 0.4, "ZI": -0.4, "ZZ": -0.01, "XX": 0.2}


def _options(*, runtime=None, **fields):
    """Supply a fully local estimator with an explicit per-basis shot count."""
    return {
        "circuit_path": "input.qpy",
        "observable": _OBSERVABLE,
        "z_verification": _CHECK,
        "estimator": {
            "name": "ibm_runtime",
            "options": {"fake_backend": "FakeManilaV2", "default_shots": 1152, **(runtime or {})},
        },
        **fields,
    }


@pytest.mark.parametrize("verify,trex,zne", list(itertools.product([False, True], repeat=3)))
def test_independent_mitigation_toggles(verify, trex, zne):
    """One vector PUB, two bases and optional shared calibration at each setting."""
    raw = _options(
        z_verification=_CHECK if verify else None, runtime={"trex": trex, "zne": {"enable": zne}}
    )
    options = EstimationExperimentOptions.model_validate(raw)
    runtime, labels, bases = options.plan()
    assert labels == ("IZ", "XX", "ZI", "ZZ") and bases == 2
    plan = acquisition(runtime, labels, bases)
    assert plan["shots"] == 1152 * (2 * (3 if zne else 1) + int(trex))
    assert plan["nominal_shots"] == 4608 and plan["calibration_shots"] == int(trex) * 1152
    assert plan["trex"] == trex and plan["zne"] == zne
    assert plan["twirling_randomizations"] == (32 if trex else 1)
    # Raw Z counts are 00=1, 01=6, 10=2, 11=1. The X term stays unchanged.
    values = {"IZ": -0.4, "ZI": 0.4, "XX": 0.25, "ZZ": -0.6}
    data = estimates(options, values, {"nuclear_repulsion_energy": 0.7, "inactive": -0.2})
    assert data["unverified_total_energy_hartree"] == pytest.approx(-0.764)
    assert data["sector_weight"] == (0.8 if verify else None)
    assert data["total_energy_hartree"] == pytest.approx(-0.84 if verify else -0.764)
    assert data["standard_error"] is None


def test_symmetry_adds_only_missing_moments_and_preserves_extrapolation():
    """Products can require extra observables. Never clip mitigated sector weights."""
    options = EstimationExperimentOptions.model_validate(
        _options(observable={"ZII": 2, "IXX": 1}, z_verification={"pauli": "ZZZ", "sector": 1})
    )
    runtime, labels, bases = options.plan()
    assert labels == ("IXX", "IZZ", "ZII", "ZZZ")
    assert acquisition(runtime, labels, bases)["nominal_shots"] == 4 * 1152
    moments = {"ZII": 0.8, "IZZ": 0.5, "ZZZ": 1.1, "IXX": 0.1}
    result = estimates(options, moments, None)
    assert result["expectation"] == pytest.approx(2 * 1.3 / 2.1 + 0.1)
    assert result["sector_weight"] == pytest.approx(1.05)
    assert "total_energy_hartree" not in result
    with pytest.raises(ValueError, match="sector weight"):
        estimates(options, dict(moments, ZZZ=-1), None)
    with pytest.raises(ValueError, match="nonfinite"):
        estimates(options, dict(moments, IXX=float("inf")), None)
    with pytest.raises(ValueError, match="default_shots"):
        acquisition(RuntimeEstimatorOptions(fake_backend="FakeManilaV2"), labels, bases)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"z_verification": {"pauli": "XX", "sector": 1}}, "pattern"),
        ({"z_verification": {"pauli": "II", "sector": 1}}, "pattern"),
        ({"z_verification": {"pauli": "ZZ", "sector": 0}}, "sector"),
        ({"z_verification": {"pauli": "ZZ", "sector": True}}, "sector"),
        ({"z_verification": {"pauli": "ZZZ", "sector": 1}}, "width"),
        ({"z_verification": {"pauli": "Z" * 21, "sector": 1}}, "20"),
        ({"observable": {"XI": 1, "IZ": 1}}, "commute"),
        ({"observable": {"XX": 1}}, "diagonal"),
        ({"observable": {"II": 1, "ZZ": 0}}, "nonconstant"),
        (
            {
                "observable": {
                    "Z" * 13 + format(i, "013b").translate(str.maketrans("01", "IZ")): 1
                    for i in range(4097)
                },
                "z_verification": None,
            },
            "max_terms",
        ),
        ({"estimator": {"name": "statevector"}}, "ibm_runtime"),
        ({"runtime": {"default_shots": None}}, "default_shots"),
        ({"runtime": {"implementation": "legacy_v2"}}, "executor"),
        ({"runtime": {"max_nominal_shots": 4607}}, "max_nominal_shots"),
        ({"runtime": {"zne": {"enable": True, "noise_factors": [1, 3]}}}, "at least three"),
        ({"runtime": {"zne": {"enable": True, "extrapolator": ["exponential"]}}}, "linear"),
        ({"runtime": {"trex": True, "twirling": {"shots_per_randomization": 2048}}}, "complete"),
        ({"runtime": {"trex": True, "twirling": {"num_randomizations": 7}}}, "divide"),
        ({"runtime": {"trex": True, "twirling": {"enable_measure": False}}}, "twirling"),
        (
            {
                "runtime": {
                    "fake_backend": None,
                    "backend_name": "test",
                    "retrieve_job_ids": ["a", "b"],
                }
            },
            "one Runtime",
        ),
        (
            {
                "runtime": {
                    "fake_backend": None,
                    "backend_name": "test",
                    "pec": {"enable": True},
                    "noise_learning": {"enabled": True},
                }
            },
            "gate-folding",
        ),
    ],
)
def test_invalid_estimator_options_fail_preflight(changes, reason):
    """Reject ambiguous science and unbudgeted Runtime expansions without SDK imports."""
    with pytest.raises(ValueError, match=reason):
        EstimationExperimentOptions.model_validate(_options(**changes))


def test_standalone_estimator_guards_before_runtime(tmp_path, monkeypatch):
    """Check input bytes, logical sector and output budget before opening Runtime."""
    qc = pytest.importorskip("qiskit").QuantumCircuit
    from qiskit import qpy

    from chemrefine.engines.qiskit.components import estimator_execution

    def forbidden(*args, **kwargs):
        pytest.fail("invalid input reached the executor")

    monkeypatch.setattr(estimator_execution, "run_estimation", forbidden)
    circuit_path = tmp_path / "input.qpy"
    output = tmp_path / "artifact.json"
    options = _options(circuit_path=str(circuit_path))
    job = {"experiment": {"name": "pauli_estimation", "options": options}}
    circuit = qc(2)
    with circuit_path.open("wb") as stream:
        qpy.dump(circuit, stream)
    options["max_circuit_bytes"] = 2
    with pytest.raises(ConfigError, match="input byte"):
        run_experiment(job, output)
    del options["max_circuit_bytes"]
    with pytest.raises(ConfigError, match="outside"):
        run_experiment(job, output)
    options["z_verification"] = None
    with pytest.raises(ConfigError, match="max_output_bytes"):
        run_experiment({**job, "max_output_bytes": 1}, output)
    check = ZVerification.model_validate(_CHECK)
    with pytest.raises(ConfigError, match="bound"):
        check.check_state(qc(1))
    circuit.reset(1)
    with pytest.raises(ConfigError, match="reset"):
        check.check_state(circuit)
    assert not output.exists()


def _copy(tmp_path):
    """Give each preview an isolated input tree without real hardware or caches."""
    for name in ("qiskit_sp", "qiskit_hardware"):
        shutil.copytree(
            _TUTORIALS / name,
            tmp_path / name,
            ignore=shutil.ignore_patterns("outputs*", "__pycache__"),
        )
    return tmp_path / "qiskit_hardware"


def test_previews_and_hardware_gate_without_account(tmp_path):
    """Names, limits and the explicit hardware gate apply to estimator jobs too."""
    root = _copy(tmp_path)
    config = load_config(root / "mitigated_hardware.yaml")
    step = config.steps[-1]
    assert step.options["algorithm"]["name"] == "pauli_estimation"
    text = get_engine("qiskit").describe_work(step)
    assert "verify ZZ" in text and "TREX=True" in text and "ZNE=True" in text
    assert "REAL HARDWARE" in text and "ibm_kingston" in text
    result = estimate_work(config)
    assert result["hardware"]["expanded_shots"] is None
    assert result["hardware"]["runtime_jobs"] == 1
    assert "needs source Hamiltonian" in format_estimate(result)
    with allow_hardware(None), pytest.raises(ConfigError, match="disabled"):
        require_hardware_access([step])
    step.options["algorithm"]["options"].pop("z_verification")
    assert "verify ZZ" not in get_engine("qiskit").describe_work(step)
    options = ReportOptions.from_raw(
        {"algorithm": {"name": "pauli_estimation", "options": _options()}}
    )
    assert _estimation_cost(options, None, {})[:4] == (None,) * 4
    assert _estimation_cost(options, 1, {})[:4] == (2, 2, 4608, 2304)
    assert not config.output_dir.exists()


def test_kingston_comparison_matches_layout_reference_and_expanded_shots(tmp_path):
    """The two QPU steps differ in corrections and use distinct result directories."""
    root = _copy(tmp_path)
    local = load_config(root / "mitigated.yaml")
    directories = set()
    for variant, enabled, shots, nominal in (
        ("unmitigated", False, 4032, 16128),
        ("mitigated", True, 1152, 4608),
    ):
        config = load_config(root / f"{variant}_hardware.yaml")
        assert config.output_dir == local.output_dir
        assert config.steps[:-1] == local.steps
        step = config.steps[-1]
        directories.add(config.step_dir(step))
        assert step.step == 5 and step.operation == "properties"
        assert step.options["source"] == {"step": "vqe"}
        algorithm = step.options["algorithm"]
        assert algorithm["name"] == "pauli_estimation"
        settings = algorithm["options"]
        assert settings["observable"] == "hamiltonian"
        # Supply the known H2 Pauli labels without generating a checkpoint or opening IBM.
        options = EstimationExperimentOptions.model_validate(
            {**settings, "circuit_path": "h2.qpy", "observable": _OBSERVABLE}
        )
        runtime, labels, bases = options.plan()
        assert runtime.backend_name == "ibm_kingston" and runtime.account_name == "chemrefine"
        assert runtime.initial_layout == (68, 67) and runtime.seed_transpiler == 7
        assert runtime.default_shots == shots and runtime.max_jobs == 1
        assert runtime.trex_enabled is enabled and runtime.zne_enabled is enabled
        assert runtime.twirling.enable_measure is enabled and not runtime.twirling.enable_gates
        assert settings["z_verification"] == (_CHECK if enabled else None)
        plan = acquisition(runtime, labels, bases)
        assert plan["nominal_shots"] == runtime.max_nominal_shots == nominal
        assert plan["shots"] == 8064
        assert plan["calibration_shots"] == (1152 if enabled else 0)
        assert plan["noise_factors"] == ([1, 3, 5] if enabled else [])
        with allow_hardware(None), pytest.raises(ConfigError, match="disabled"):
            require_hardware_access([step])
    assert len(directories) == 2 and not local.output_dir.exists()


def test_kingston_shot_sweep_matches_physical_shots_without_submitting(tmp_path):
    """Include calibration, exclude the simulator and protect prior journals."""
    folder = _TUTORIALS / "qiskit_kingston_sweep"
    sweep = runpy.run_path(str(folder / "sweep.py"))
    original = load_config(_TUTORIALS / "qiskit_hardware/mitigated.yaml")
    directories = set()
    for budget in (8064, 16128, 32256, 64512):
        for method in ("z_only", "z_trex_zne"):
            path = folder / f"{method}_{budget}.yaml"
            assert yaml.safe_load(path.read_text()) == sweep["settings"](budget, method)
            config = load_config(path)
            assert config.output_dir.resolve() == original.output_dir.resolve()
            step = config.steps[-1]
            directories.add(config.step_dir(step))
            assert step.step == 5 and step.options["source"] == {"step": "vqe"}
            settings = step.options["algorithm"]["options"]
            assert settings["z_verification"] == _CHECK and settings["observable"] == "hamiltonian"
            options = EstimationExperimentOptions.model_validate(
                {**settings, "circuit_path": "h2.qpy", "observable": _OBSERVABLE}
            )
            runtime, labels, bases = options.plan()
            assert runtime.backend_name == "ibm_kingston" and runtime.initial_layout == (68, 67)
            assert runtime.max_jobs == 1 and runtime.resubmission_policy == "refuse_unresolved"
            full = method == "z_trex_zne"
            assert runtime.trex_enabled == runtime.zne_enabled == full
            plan = acquisition(runtime, labels, bases)
            assert plan["shots"] == budget
            assert plan["nominal_shots"] == runtime.max_nominal_shots
            assert plan["calibration_shots"] == (budget // 7 if full else 0)
            assert plan["twirling_randomizations"] == (32 if full else 1)
            with allow_hardware(None), pytest.raises(ConfigError, match="disabled"):
                require_hardware_access([step])
    assert len(directories) == 8
    with pytest.raises(ValueError, match="complete measurement"):
        sweep["settings"](8000, "z_trex_zne")
    file = tmp_path / "edited.yaml"
    file.write_text("steps: []")
    with pytest.raises(ValueError, match="Preserving"):
        sweep["prepare"](file, sweep["settings"](8064, "z_only"), 8064)
    assert file.read_text() == "steps: []"


def test_kingston_time_projection_scales_execution_only():
    """Durations scale with shots. Native resource-unit observations remain historical."""
    timing = runpy.run_path(str(_TUTORIALS / "qiskit_kingston_sweep/sweep.py"))["timing"]
    job = {
        "device": "ibm_kingston",
        "initial_layout": [68, 67],
        "usage_status": "complete",
        "shots": 8064,
        "trex": True,
        "zne": True,
        "circuits_execution_time_ns": 2_000_000_000,
        "usage_ru": 0.075,
    }
    expected = {
        "prior_jobs": 1,
        "prior_shots_per_job": 8064,
        "prior_mean_usage_ru": 0.075,
        "estimated_circuit_seconds": 2.0,
    }
    assert timing(8064, "z_trex_zne", [job]) == expected
    assert timing(16128, "z_trex_zne", [job]) == {**expected, "estimated_circuit_seconds": 4.0}
    other = {**job, "usage_ru": 0.125}
    assert timing(8064, "z_trex_zne", [job, other]) == {
        **expected,
        "prior_jobs": 2,
        "prior_mean_usage_ru": 0.1,
    }
    for field in ("usage_ru", "circuits_execution_time_ns"):
        for bad in (None, True, -1, float("nan"), float("inf"), 10**400, "2"):
            with pytest.raises(ValueError, match=field):
                timing(8064, "z_trex_zne", [{**job, field: bad}])
    with pytest.raises(ValueError, match="No matching"):
        timing(16128, "z_only", [job])


def test_mitigated_h2_pipeline_and_optional_preview(tmp_path, monkeypatch):
    """Run the shipped local workflow. Only inspect the optional fifth step."""
    for name in ("qiskit_nature", "qiskit_ibm_runtime", "qiskit_aer", "qiskit_mitigation"):
        if find_spec(name) is None:
            pytest.skip(f"optional provider {name} is unavailable")
    root = _copy(tmp_path)
    local = load_config(root / "mitigated.yaml")
    optional = load_config(root / "mitigated_hardware.yaml")
    assert len(local.steps) == 4 and optional.steps[:4] == local.steps
    runtime = local.steps[-1].options["algorithm"]["options"]["estimator"]["options"]
    assert runtime["fake_backend"] == "FakeManilaV2" and "backend_name" not in runtime
    monkeypatch.setenv("HOME", str(tmp_path))
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("QISKIT_PARALLEL", "FALSE")
    for config in (local, optional):
        for step in config.steps:
            step.options["backend_python"] = sys.executable
    with allow_hardware(None):
        assert len(pipeline.run(local)) == 4
    result = benchmark_report(optional)
    row = result["rows"][3]
    assert row["trex"] and row["zne"] and row["z_verification"] == _CHECK
    assert row["jobs"] == 1 and row["shots"] == 8064 and row["nominal_shots"] == 4608
    assert row["calibration_shots"] == 1152 and row["standard_error"] is None
    assert row["active_energy_hartree"] + 0.71996899445 == pytest.approx(
        row["total_energy_hartree"]
    )
    assert abs(row["total_energy_hartree"] - result["reference_energy_hartree"]) < 0.08
    assert result["rows"][4]["status"] == "missing"
    assert estimate_work(optional)["hardware"] == {
        "runtime_jobs": 1,
        "nominal_shots": 4608,
        "circuits": 2,
        "circuit_executions": 7,
        "expanded_shots": 8064,
    }
