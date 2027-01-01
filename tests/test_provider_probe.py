"""Read-only inspection uses a fixed protocol and never contacts a provider in these tests."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import shutil
import socket
import subprocess
import sys
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from chemrefine import compute, engines, provider_probe, remote, slurm_review, worker_registry
from chemrefine.errors import ConfigError
from chemrefine.provider_probe import probe
from chemrefine.resources import ComputeResource


@pytest.fixture
def transport(tmp_path, monkeypatch):
    """Execute only the packaged inspector in process. Simulate all command outputs."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("SINFO_PARTITION", "private")
    monkeypatch.setattr(subprocess, "Popen", Mock(side_effect=AssertionError("cannot launch")))
    for name, kind, host in (
        ("desk", "ssh", "secret-alias"),
        ("college", "cluster", "g2"),
        ("invalid", "ssh", "g2"),
    ):
        compute.add({"name": name, "kind": kind, "host": host, "max_cores": 16})
    monkeypatch.setattr(slurm_review, "verify_alias", Mock())
    monkeypatch.setattr(remote, "ssh_command", lambda host, cmd: ["/usr/bin/ssh", host, cmd])
    monkeypatch.setattr(provider_probe.runtime, "python", lambda: "/worker/python")
    monkeypatch.setattr(
        provider_probe.environments,
        "probes",
        lambda: {"pyscf": ("pyscf",), "other": ("sample",), "unsupported": ("missing",)},
    )
    monkeypatch.setattr(provider_probe, "ENGINES", {"exe"})
    monkeypatch.setattr(
        provider_probe, "get_engine", lambda _: SimpleNamespace(desktop_programs={"exe": ()})
    )
    monkeypatch.setattr(shutil, "which", lambda _: str(tmp_path / "exe"))
    managed = tmp_path / "python"
    managed.touch()
    monkeypatch.setattr(
        engines,
        "backend_env_python",
        lambda extra: managed if extra == "other" else tmp_path / "absent",
    )
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "3.1.1")
    wheel = tmp_path / "chemrefine-3.1.1-py3-none-any.whl"
    wheel.write_bytes(b"wheel-1")
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: None if name == "missing" else object()
    )

    def package(name):
        if name == "sample":
            raise importlib.metadata.PackageNotFoundError(name)
        return SimpleNamespace(metadata={"Name": name}, version="2.0.0")

    monkeypatch.setattr(importlib.metadata, "distribution", package)
    monkeypatch.setattr(
        importlib.metadata, "packages_distributions", lambda: {"sample": ["actual-package"]}
    )
    calls = []
    monkeypatch.setenv("TEST_PROBE_SYSTEM", "linux")

    def run(argv, **options):
        if "input" in options:
            calls.append((argv, options["env"]))
            assert options["timeout"] == 120 and options["stderr"] is subprocess.DEVNULL
            data = io.StringIO()
            with monkeypatch.context() as m, redirect_stdout(data):
                m.setattr(sys, "platform", os.environ["TEST_PROBE_SYSTEM"])
                exec(options["input"], {})
            options["stdout"].write(data.getvalue().encode())
            return SimpleNamespace(returncode=0)
        assert options["timeout"] == 25 and "SINFO_PARTITION" not in options["env"]
        if argv[0] == "sinfo":
            text = "\n".join(
                f"cpu*|up|{state}|3|64|80000|(null)|12:30:00"
                for state in ["idle", "mix", "drain", "down*", "plnd", "resv"]
            )
            text += "\ngpu|up|alloc|1|128|700000|gpu:H200:4(S:0-1)|7-00:00:00"
            text = os.environ.get("TEST_PROBE_ROWS", text)
        elif argv[0] == "nvidia-smi":
            text = "NVIDIA Example, 1024"
        elif argv[0] == "/usr/sbin/system_profiler":
            assert argv[1:] == ["SPDisplaysDataType", "-json"]
            text = os.environ["TEST_PROBE_DISPLAYS"]
        elif argv[0] == "/usr/sbin/sysctl":
            text = "16000000000"
        else:
            assert argv[1:4] == ["-I", "-B", "-c"]
            data = io.StringIO()
            with monkeypatch.context() as m, redirect_stdout(data):
                m.setattr(sys, "argv", argv[4:])
                exec(argv[4], {})
            text = data.getvalue()
        return SimpleNamespace(returncode=0, stdout=text.encode())

    monkeypatch.setattr(subprocess, "run", run)
    return calls


def test_worker_uses_registered_engine_packages_and_redacts_host(transport):
    local = probe(compute.get_resource("here"))
    assert local.usable_cpus and not local.partitions and local.cpus
    assert local.gpus and local.gpus[0].memory_mb == 1073
    assert local.engine_version("pyscf") == "2.0.0"
    assert local.engine_version("unsupported") is None
    actual = next(entry for entry in local.engines if entry.name == "other")
    assert actual.managed and actual.package == "actual-package"
    assert local.engines[0].source == "executable"
    assert transport[0] == (["/worker/python", "-I", "-B", "-"], None)
    resource = compute.get_resource("desk")
    result = probe(resource)
    assert "secret-alias" not in result.model_dump_json()
    cmd, env = transport[-1]
    assert cmd[1] == "secret-alias" and "worker=python3" in cmd[2] and env["LC_ALL"] == "C"


def test_scheduler_observes_worker_and_partitions_only(transport, monkeypatch):
    pin = hashlib.sha256(b"wheel-1").hexdigest()
    monkeypatch.setattr(worker_registry, "current", lambda _: worker_registry.Runtime(wheel=pin))
    result = probe(compute.get_resource("college"))
    slurm_review.verify_alias.assert_called_once_with("g2")
    assert result.hostname_sha256 is None
    assert result.worker_sha256 == pin and result.engine_version("pyscf") == "2.0.0"
    assert result.cpus is result.usable_cpus is result.memory_mb is None
    assert result.gpus is None and result.free_disk_mb is None
    assert result.partitions[0].name == "cpu" and result.partitions[0].gres is None
    assert result.partitions[0].max_minutes == 750
    assert result.partitions[-1].max_minutes == 10080
    assert result.partitions[3].node_state == "down*"
    assert result.partitions[-1].gres == "gpu:H200:4(S:0-1)"
    assert "worker=python3" not in transport[-1][0][-1] and pin in transport[-1][0][-1]
    monkeypatch.setattr(
        worker_registry, "current", lambda _: worker_registry.Runtime(wheel="f" * 64)
    )
    with pytest.raises(ConfigError, match="inspection failed"):
        probe(compute.get_resource("college"))


def test_reject_wrong_route_before_connection(transport):
    for resource in (
        compute.get_resource("invalid"),
        ComputeResource(name="desk", kind="cluster", cpus=3),
        ComputeResource(name="elastic", kind="elastic", provider="aws", region="west", cpus=1),
    ):
        with pytest.raises(ConfigError):
            probe(resource)
    assert not transport


@pytest.mark.parametrize(
    "fault", ["timeout", "malformed", "oversized", "unexpected", "login", "no_partition", "nonzero"]
)
def test_reject_untrusted_or_incomplete_target_data(fault, transport, monkeypatch):
    def broken(argv, **kwargs):
        row: dict[str, object] = {
            "system": "Linux",
            "architecture": "x86_64",
            "python_version": "3.11",
            "chemrefine_version": "2.0",
        }
        if fault == "timeout":
            raise subprocess.TimeoutExpired("private", 5)
        if fault == "login":
            row.update(
                cpus=10,
                partitions=[{"name": "lab", "state": "up", "node_state": "idle", "nodes": 2}],
            )
        if fault == "unexpected":
            row["host"] = "private"
        data = json.dumps(row).encode()
        if fault == "malformed":
            data = b'{"private":1,"private":2}'
        if fault == "oversized":
            data += b" " * 300000
        kwargs["stdout"].write(data)
        return SimpleNamespace(returncode=int(fault == "nonzero"))

    monkeypatch.setattr(subprocess, "run", broken)
    with pytest.raises(ConfigError) as exc:
        probe(compute.get_resource("college" if fault in {"login", "no_partition"} else "here"))
    assert "private" not in str(exc.value)


def test_mac_gpu_model_excludes_displays_and_unified_ram(transport, monkeypatch):
    monkeypatch.setenv("TEST_PROBE_SYSTEM", "darwin")
    card = {
        "sppci_model": "Apple M4 Pro",
        "sppci_vram": "32 GB",
        "spdisplays_ndrvs": [{"_name": "secret", "serial": "secret"}],
    }
    monkeypatch.setenv(
        "TEST_PROBE_DISPLAYS",
        json.dumps({"SPDisplaysDataType": [card, {"sppci_model": "secret/path"}]}),
    )
    result = probe(compute.get_resource("here"))
    assert result.memory_mb == 16000
    assert result.gpus == (provider_probe.GPU(model="Apple M4 Pro"),)
    assert "secret" not in result.model_dump_json()
    for missing in ("", "{}", "broken", '{"SPDisplaysDataType":[null]}'):
        monkeypatch.setenv("TEST_PROBE_DISPLAYS", missing)
        assert probe(compute.get_resource("here")).gpus is None


def test_host_fingerprint_stays_private_and_saved_observations_still_load(transport, monkeypatch):
    monkeypatch.setattr(socket, "gethostname", lambda: "Private-Workstation.local")
    obs = probe(compute.get_resource("desk"))
    digest = hashlib.sha256(b"private-workstation.local").hexdigest()
    assert obs.hostname_sha256 == digest
    assert digest not in repr(obs)
    assert "hostname_sha256" not in obs.model_dump()
    serialized = obs.model_dump_json()
    assert digest not in serialized and "private-workstation" not in serialized.lower()
    old = provider_probe.Observation.model_validate_json(serialized)
    assert old.hostname_sha256 is None and old.engine_version("pyscf") == "2.0.0"


def test_engine_identity_and_version_evidence_are_unambiguous(transport):
    obs = probe(compute.get_resource("here"))
    assert obs.engine_version("exe") is None
    with pytest.raises(ValidationError, match="Duplicate engine"):
        provider_probe.Observation.model_validate({**obs.model_dump(), "engines": obs.engines * 2})
    with pytest.raises(ValidationError, match="Executable detection"):
        provider_probe.Engine(name="exe", source="executable", version="3.2")
    with pytest.raises(ValidationError, match="distribution"):
        provider_probe.Engine(name="pkg", source="package", version="3.2")


@pytest.mark.parametrize(
    "fields", ["bad|4|(null)", "4|bad|(null)", "4|4|gpu:1:wrong", "4|4|bad/secret"]
)
def test_malformed_scheduler_capacity_fails_closed(fields, transport, monkeypatch):
    monkeypatch.setenv("TEST_PROBE_ROWS", "lab|up|mix|1|" + fields + "|infinite")
    with pytest.raises(ConfigError, match="inspection failed"):
        probe(compute.get_resource("college"))


@pytest.mark.parametrize("missing", ["", "0", "N/A", "none", "(null)"])
def test_missing_scheduler_capacity_stays_unknown(missing, transport, monkeypatch):
    monkeypatch.setenv("TEST_PROBE_ROWS", "lab|up|mix|1|" + "|".join([missing] * 4))
    (row,) = probe(compute.get_resource("college")).partitions
    assert row.cpus_per_node is row.memory_mb_per_node is None
    assert row.gres is None


@pytest.mark.parametrize(
    ("limit", "minutes"),
    [
        ("7-00:00:00", 10080),
        ("12-00:00:00", 10080),
        ("2-03:10:30", 3070),
        ("04:59", 4),
        ("0:59", 0),
        ("3:30:59", 210),
        ("infinite", 10080),
        ("UNLIMITED", 10080),
        ("N/A", None),
        ("not_set", None),
        ("", None),
        ("1:60:00", None),
        ("noise", None),
    ],
)
def test_scheduler_time_limit_is_conservative(transport, monkeypatch, limit, minutes):
    monkeypatch.setenv("TEST_PROBE_ROWS", "lab|up|idle|1|8|16000|(null)|" + limit)
    (group,) = probe(compute.get_resource("college")).partitions
    assert group.max_minutes == minutes
