"""The portable pilot defaults to review and cannot resubmit after a disconnect."""

import json
import runpy
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import chemrefine
from chemrefine import compute, slurm_review, workflows
from chemrefine.errors import ConfigError


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    for key in ("HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME"):
        monkeypatch.setenv(key, str(tmp_path / key))
    monkeypatch.setattr(subprocess, "Popen", Mock(side_effect=AssertionError("unexpected launch")))
    verify = Mock()
    monkeypatch.setattr(slurm_review, "verify_alias", verify)
    api = Mock()
    api.jobs.return_value = ()
    api.water_reference.return_value = tmp_path / "input.yaml"
    plan = api.plan.return_value
    plan.id = "c" * 20
    plan.repeat = False
    plan.payload_sha256 = workflows.slurm_reference()["payload"]
    job = plan.submit.return_value
    job.id, job.route, job.profile, job.water = "c" * 20, "run", "here", True
    job.payload_sha256 = plan.payload_sha256
    job.status.return_value = {"state": "complete"}
    job.result.return_value = SimpleNamespace(
        energy_hartree=-75.0,
        agrees=True,
        converged=True,
        absolute_difference_hartree=0.0,
        folder=tmp_path,
        tolerance_hartree=1e-6,
        reference_hartree=-75.0,
    )
    monkeypatch.setattr(chemrefine, "portable", api, raising=False)
    path = Path(__file__).parents[1] / "examples" / "portable_water.py"
    return SimpleNamespace(
        main=runpy.run_path(str(path))["main"], api=api, plan=plan, job=job, verify=verify
    )


def test_preflight_and_repeat_never_launch_twice(pilot, capsys):
    assert pilot.main([]) == 0
    pilot.plan.show.assert_called_once()
    pilot.plan.submit.assert_not_called()
    pilot.api.plan.assert_called_once_with(
        pilot.api.water_reference.return_value,
        on="here",
        min_cpus=4,
        partition=None,
        worker_sha256=None,
    )
    assert pilot.main(["--submit"]) == 0
    pilot.api.jobs.return_value = (pilot.job,)
    assert pilot.main([]) == 0
    pilot.job.result.assert_called_once_with(timeout=900, poll_interval=10)
    assert pilot.main(["--submit", "--acknowledge-previous"]) == 0
    pilot.plan.submit.assert_called_once_with()
    row = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert row["agrees"] and row["job_id"] == pilot.job.id and row["target"] == "here"


def test_g2_requires_verified_profile_and_reviewed_acknowledgement(pilot, capsys):
    pilot.verify.side_effect = ConfigError("wrong host")
    assert pilot.main(["--on", "g2", "--submit"]) == 1
    assert [item["name"] for item in compute.inventory()["targets"]] == ["here"]
    pilot.verify.side_effect = None
    pilot.plan.repeat = True
    assert pilot.main(["--on", "g2", "--submit"]) == 1
    pilot.plan.submit.assert_not_called()
    assert compute.get_target("g2").kind == "cluster"
    pilot.job.profile, pilot.job.route = "g2", "cluster"
    pilot.job.status.return_value = {"state": "complete", "job_id": "1234"}
    assert pilot.main(["--on", "g2", "--submit", "--acknowledge-previous"]) == 0
    assert pilot.api.plan.call_args.kwargs["partition"] == "cpu-preempt"
    pilot.plan.submit.assert_called_once_with(acknowledge_previous=True)
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["slurm_job_id"] == "1234"


def test_existing_cluster_and_explicit_recovery_never_submit(pilot):
    compute.add({"name": "school", "kind": "cluster", "host": "ganymede2", "max_cores": 8})
    pilot.job.profile, pilot.job.route = "school", "cluster"
    pilot.api.jobs.return_value = (pilot.job,)
    assert pilot.main(["--on", "g2"]) == 0
    pilot.job.result.assert_not_called()
    pilot.api.job.return_value = pilot.job
    assert pilot.main(["--job", pilot.job.id]) == 0
    pilot.api.job.assert_called_once_with(pilot.job.id)
    pilot.job.result.assert_called_once()
    pilot.api.plan.assert_not_called()
    with pytest.raises(SystemExit):
        pilot.main(["--acknowledge-previous"])
    with pytest.raises(SystemExit):
        pilot.main(["--job", pilot.job.id, "--submit"])


def test_changed_water_input_never_submits(pilot):
    pilot.plan.payload_sha256 = "b" * 64
    assert pilot.main(["--submit"]) == 1
    pilot.plan.submit.assert_not_called()
