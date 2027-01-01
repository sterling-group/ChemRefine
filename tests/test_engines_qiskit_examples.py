"""Example coverage for the Qiskit engine's nested component options.

The shared example tests file top-level engine knobs through ``qiskit/knobs.json``.
These nested models and registry components belong to Qiskit, so their example-versus-
test-only coverage travels with the engine's own tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from chemrefine.config import Config, StepConfig, load_config
from chemrefine.engines.api import get_step_engine, plan_inputs, preview_work
from chemrefine.engines.qiskit.options import (
    ActiveSpaceOptions,
    CircuitExportOptions,
    ComponentSelection,
    IntegralSourceOptions,
)
from chemrefine.engines.qiskit.registry import REGISTRIES
from chemrefine.errors import ConfigError
from chemrefine.introspect import schema_document
from chemrefine.validate import validate_config_file

REPO = Path(__file__).resolve().parent.parent

REQUIRED = {
    "active_space": {"electrons", "orbitals"},
    "integral_source": {"bundle_path", "max_input_bytes", "geometry_tolerance_angstrom"},
    "circuit_export": {"max_bytes"},
    "selection": {"name", "options"},
    "mapper": set(),
    "algorithm": {
        "max_residual_product_terms",
        "measure_residuals",
        "residual_variance_tolerance",
        "energy_increase_tolerance",
        "evolution",
        "gradient_norm",
        "max_pool_size",
        "selection_threshold",
        "tetris",
        "variant",
        "betas",
        "excitation_ranks",
        "fidelity_shots",
        "k",
        "max_excitations",
        "max_measurements",
        "overlap_tolerance",
        "num_roots",
        "num_steps",
        "projection",
        "spin_constraint",
        "target_root",
        "time_step",
    },
    "ansatz": {"reps", "preserve_spin", "max_pool_size"},
    "initial_state": set(),
    "estimator": {
        "resubmission_policy",
        "default_precision",
        "seed",
        "implementation",
        "fake_backend",
        "initial_layout",
        "default_shots",
        "trex",
        "twirling",
        "max_jobs",
        "max_nominal_shots",
    },
    "sampler": {"seed"},
    "optimizer": {"maxiter", "fidelity_shots"},
    "initial_point": set(),
}

TESTS_ONLY = {
    "active_space": {
        "active_orbitals",
    },
    "selection": set(),
    "mapper": {
        "base_mapper",
        "generators",
        "max_qubits",
        "max_statevector_bytes",
        "max_symmetries",
        "min_qubits",
        "sectors",
        "tolerance",
        "two_qubit_reduction",
    },
    "algorithm": {
        "conditioning_tolerance",
        "frequency_tolerance",
        "initial_points",
        "max_excitation_operators",
        "max_generated_determinants",
        "max_pauli_terms",
        "max_product_terms",
        "minimum_probability",
        "orbital_optimization",
        "product_formula",
        "repetitions",
        "residual_tolerance",
        "sector_tolerance",
        "suzuki_order",
        "target_s2",
        "ansatz",
        "configuration_recovery",
        "counts",
        "eigenvalue_threshold",
        "energy_tol",
        "gradient_threshold",
        "initial_parameters",
        "initial_scale",
        "initialization",
        "interaction_pairs",
        "max_circuits",
        "max_evaluations",
        "max_iterations",
        "max_memory_mb",
        "max_parameters",
        "max_statevector_dimension",
        "max_subspace_dimension",
        "max_total_diagonalizations",
        "max_total_shots",
        "n_reps",
        "num_batches",
        "num_groups",
        "occupancies_tol",
        "parameter_values",
        "randomizations",
        "reps",
        "samples_per_batch",
        "sci_max_cycle",
        "sci_max_space",
        "seed",
        "shots",
        "spin_tolerance",
        "spin_variant",
        "symmetrize_spin",
        "times",
        "with_final_orbital_rotation",
    },
    "ansatz": {
        "entanglement",
        "excitations",
        "flatten",
        "generalized",
        "include_imaginary",
        "mode",
        "ranks",
        "skip_final_rotation_layer",
        "su2_gates",
    },
    "initial_state": {
        "alpha",
        "beta",
    },
    "estimator": {
        "account_name",
        "free_only",
        "channel",
        "close_mode",
        "dynamical_decoupling",
        "instance",
        "journal_dir",
        "journal_history_dirs",
        "max_execution_time",
        "max_journal_records",
        "max_parameter_sets",
        "max_pubs_per_job",
        "max_request_bytes",
        "max_time",
        "mode",
        "mode_id",
        "noise_learning",
        "pec",
        "resilience_level",
        "retrieve_job_ids",
        "zne",
        "abelian_grouping",
        "backend_name",
        "method",
        "noise_model",
        "optimization_level",
        "seed_simulator",
        "seed_transpiler",
        "simulation_precision",
    },
    "sampler": {
        "account_name",
        "free_only",
        "resubmission_policy",
        "backend_name",
        "channel",
        "close_mode",
        "default_shots",
        "dynamical_decoupling",
        "fake_backend",
        "implementation",
        "initial_layout",
        "instance",
        "journal_dir",
        "journal_history_dirs",
        "max_execution_time",
        "max_jobs",
        "max_journal_records",
        "max_nominal_shots",
        "max_parameter_sets",
        "max_pubs_per_job",
        "max_request_bytes",
        "max_time",
        "mode",
        "mode_id",
        "retrieve_job_ids",
        "twirling",
        "method",
        "noise_model",
        "optimization_level",
        "seed_simulator",
        "seed_transpiler",
        "simulation_precision",
    },
    "optimizer": {
        "allowed_increase",
        "hessian_delay",
        "regularization",
        "resamplings",
        "adaptive",
        "blocking",
        "disp",
        "eps",
        "fatol",
        "ftol",
        "gtol",
        "learning_rate",
        "maxfev",
        "maxfun",
        "maxls",
        "perturbation",
        "rhobeg",
        "second_order",
        "seed",
        "tol",
        "trust_region",
        "xatol",
        "xtol",
    },
    "initial_point": {
        "scale",
        "seed",
    },
}

_UNIVERSE = {
    "active_space": set(ActiveSpaceOptions.model_fields),
    "integral_source": set(IntegralSourceOptions.model_fields),
    "circuit_export": set(CircuitExportOptions.model_fields),
    "selection": set(ComponentSelection.model_fields),
    **{
        category: {
            field
            for name in registry.names()
            for field in registry.spec(name).options_cls.model_fields
        }
        for category, registry in REGISTRIES.items()
    },
}


def test_tutorials_cover_every_operation_and_method():
    """Every method offered in the schema has a working configuration in a tutorial."""
    profiles = schema_document()["engines"]["qiskit"]["operation_profiles"]
    expected = {
        (operation, method)
        for operation, profile in profiles.items()
        for method in profile["methods"]
    }
    illustrated = set()
    for path in sorted(REPO.glob("examples/tutorials/qiskit*/*.yaml")):
        report = validate_config_file(path)
        assert report.ok and report.config is not None, (path, report.issues)
        preview = preview_work(report.config)
        for step in report.config.steps:
            if step.engine == "qiskit":
                options = get_step_engine(step).options_cls.from_raw(step.options)
                assert options.algorithm.name in preview[step.step], path
                illustrated.add((step.operation or "sp", options.algorithm.name))
    assert illustrated == expected


@pytest.mark.parametrize(
    ("tutorial", "budget"),
    [
        ("qiskit_experiment/measurement", "4096 shots per job"),
        ("qiskit_experiment/majorana_shadows", "1600 shots per job"),
        ("qiskit_cutting/automatic", "4096 shots per subexperiment"),
    ],
)
def test_standalone_work_preview_counts_shots_at_the_right_scope(tutorial, budget):
    """A standalone acquisition has its own budget regardless of input seed count."""
    config = load_config(REPO / "examples/tutorials" / f"{tutorial}.yaml")
    preview = preview_work(config)[1]
    assert "one standalone job" in preview
    assert budget in preview
    assert config.steps[0].options["algorithm"]["name"] in preview


def test_work_preview_distinguishes_unknown_and_unreadable_ensemble_sizes(tmp_path):
    step = StepConfig(step=1, engine="qiskit")
    config = Config(steps=[step])
    assert "one job per survivor" in preview_work(config)[1]
    invalid = tmp_path / "incomplete.xyz"
    invalid.write_text("2\n")
    with pytest.raises(ConfigError, match="input geometries"):
        preview_work(Config(steps=[step], input=invalid))


def test_preview_warns_only_when_a_consumer_adds_an_export():
    """An explicit producer export already participates in the molecular cache key."""
    config = load_config(REPO / "examples/tutorials/qiskit_linked/input.yaml")
    requested = preview_work(config)
    explicit = preview_work(plan_inputs(config))
    assert "export bound_circuit" in requested[1]
    assert requested[1] == explicit[1]
    for step in (2, 3):
        assert "recomputing" in requested[step]
        assert "recomputing" not in explicit[step]


def _example_options() -> list[dict[str, Any]]:
    """Raw single-point options, before defaults are filled in."""
    return [
        step.get("options") or {}
        for path in sorted(
            set(REPO.glob("examples/**/input.yaml"))
            | set(REPO.glob("examples/tutorials/qiskit_sp/*.yaml"))
        )
        for step in yaml.safe_load(path.read_text(encoding="utf-8")).get("steps", [])
        if step.get("engine") == "qiskit" and step.get("operation") in (None, "sp")
    ]


def test_qiskit_nested_knob_universe_is_fully_filed() -> None:
    """Every nested field is assigned to examples or tests only, never both or neither."""
    assert set(REQUIRED) | set(TESTS_ONLY) == set(_UNIVERSE)
    for section, universe in _UNIVERSE.items():
        required = REQUIRED.get(section, set())
        tests_only = TESTS_ONLY.get(section, set())
        assert required.isdisjoint(tests_only), f"{section}: knob filed in both sets"
        assert required | tests_only == universe, (
            f"{section}: unfiled or stale knobs: {sorted(universe ^ (required | tests_only))}"
        )


def test_qiskit_examples_cover_required_nested_knobs() -> None:
    """Each example-required field appears at its own nesting level in a Qiskit step."""
    examples = _example_options()
    assert examples, "no shipped example uses the Qiskit engine"
    used: dict[str, set[str]] = {section: set() for section in _UNIVERSE}
    for options in examples:
        for category in ("active_space", "integral_source", "circuit_export"):
            used[category] |= set(options.get(category) or {})
        for category in REGISTRIES:
            selection = options.get(category)
            if not isinstance(selection, dict):
                continue
            used["selection"] |= set(selection)
            used[category] |= set(selection.get("options") or {})
    for section, required in REQUIRED.items():
        missing = required - used[section]
        assert not missing, f"{section}: no Qiskit example uses {sorted(missing)}"
