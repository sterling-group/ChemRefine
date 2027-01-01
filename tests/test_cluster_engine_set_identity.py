"""Use disposable Slurm client receipts with no login or scheduler interaction."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from chemrefine import cluster, compute, worker_registry
from chemrefine import remote_wire as wire
from chemrefine.errors import ConfigError


@pytest.fixture
def profile(tmp_path, monkeypatch):
    for key in ("CONFIG", "DATA", "STATE"):
        monkeypatch.setenv(f"XDG_{key}_HOME", str(tmp_path / key))
    compute.add({"name": "lab", "kind": "cluster", "host": "lab-slurm", "max_cores": 4})
    target = compute.get_target("lab")
    study = tmp_path / "water"
    study.mkdir()
    (study / "input.yaml").write_text("input: seed.xyz\nsteps: [{step: 1, engine: fake}]\n")
    (study / "seed.xyz").write_text("1\nHydrogen\nH 0 0 0\n")
    exchange = Mock()
    monkeypatch.setattr(cluster, "_exchange", exchange)
    monkeypatch.setattr(cluster, "_ssh", Mock(side_effect=AssertionError("Unexpected SSH")))
    return target, str(study), exchange


def allocation(python):
    return cluster.Allocation(
        name="lab", partition="cpu-preempt", cpus=4, gpus=0, memory_gb=8, minutes=15, python=python
    )


@pytest.mark.parametrize("choice", ["combined", "single", "default", "legacy", "custom"])
def test_original_worker_identity_is_retained_for_recovery(profile, choice):
    target, source, exchange = profile
    selected = worker_registry.Runtime(
        wheel="1" * 64, extra="pyscf" if choice == "single" else "pyscf,qiskit"
    )
    worker_registry.remember(target, selected)
    python = {
        "legacy": worker_registry.BASE + "1.2.3rc1/bin/python",
        "default": cluster.DEFAULT_PYTHON,
        "custom": "/opt/lab software/bin/python3.12",
    }.get(choice, selected.python)
    expected = selected if choice in ("single", "combined") else worker_registry.legacy(python)
    task = allocation(python)
    review = cluster.plan(task, source)
    row = cluster.launch(task, source, review["approval"])
    directory = wire.directory("cluster-client", row["run_id"])
    binding = wire.load(directory / "worker.json", worker_registry.Binding)
    assert binding.runtime == expected
    assert row["python"] == python
    assert row["worker_version"] == expected.version
    worker_registry.remember(target, worker_registry.Runtime(wheel="2" * 64, extra="mlip-mace"))
    assert cluster.recover(row["run_id"])["worker_version"] == expected.version
    assert [c.args[-1] for c in exchange.call_args_list] == ["launch", "recover"]
    for invocation in exchange.call_args_list:
        run = invocation.args[2]
        assert run.allocation.python == python
        assert run.runtime == expected


def test_unreadable_worker_selection_never_claims_a_run(profile, monkeypatch):
    _target, source, exchange = profile
    task = allocation(cluster.DEFAULT_PYTHON)
    review = cluster.plan(task, source)
    monkeypatch.setattr(worker_registry, "current", Mock(side_effect=ConfigError("Bad selection")))
    with pytest.raises(ConfigError, match="Bad selection"):
        cluster.launch(task, source, review["approval"])
    exchange.assert_not_called()
    assert not (wire.home("cluster-client") / review["run_id"]).exists()
