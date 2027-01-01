"""Capacity matching on synthetic snapshots, including heterogeneous Slurm rows."""

import pytest

from chemrefine.broker_capacity import CapacityFit, assess_capacity
from chemrefine.provider_probe import GPU, Observation, Partition
from chemrefine.providers import ProviderCapabilities
from chemrefine.resources import ComputeResource


def _provider(kind="local", *, limits=None, **observed):
    machine = ComputeResource(name="lab", kind=kind, **(limits or {"cpus": 32}))
    return ProviderCapabilities(
        resource=machine,
        status="observed",
        observed_at=100,
        observed=Observation(
            system="Linux",
            architecture="x86_64",
            python_version="3.12.3",
            chemrefine_version="2.0.0.dev4",
            **observed,
        ),
    )


def _fit(row, **overrides):
    request = {"cpus": 4, "memory_gb": None, "gpus": 0, "accelerator": None, "partition": None}
    return assess_capacity(row, **{**request, **overrides})


def _group(name="lab", **overrides):
    fields = {
        "state": "up",
        "nodes": 3,
        "node_state": "mix",
        "cpus_per_node": 8,
        "memory_mb_per_node": 8192,
        "max_minutes": 60,
        "gres": "gpu:nvidia_h200_nvl:2(S:0-15)",
    }
    return Partition(name=name, **{**fields, **overrides})


def test_capacity_requires_observed_portable_target():
    profiles = [
        ComputeResource(name="here", cpus=4),
        ComputeResource(name="temp", kind="elastic", provider="aws", region="east", cpus=4),
        ComputeResource(name="hpc", kind="slurm", cpus=4),
    ]
    for profile, status in zip(profiles, ("declared", "on_demand", "unreachable"), strict=True):
        result = _fit(ProviderCapabilities(resource=profile, status=status))
        assert result.reasons and not result.partitions


@pytest.mark.parametrize("kind", ["local", "cloud", "ssh"])
def test_worker_demands_require_evidence_for_each_requested_dimension(kind):
    row = _provider(kind)
    missing = _fit(row, gpus=1, memory_gb=8)
    assert len(missing.reasons) == 3
    assert all("unknown" in reason.lower() for reason in missing.reasons)
    worker = _provider(kind, cpus=32, usable_cpus=4, memory_mb=8000)
    assert _fit(worker, memory_gb=8) == CapacityFit()
    assert _fit(worker, memory_gb=9).reasons
    assert _fit(worker, cpus=5).reasons
    assert _fit(worker, partition="lab").reasons
    assert _fit(worker, walltime_minutes=5).reasons
    assert _fit(worker, accelerator="a100").reasons
    assert _fit(_provider(kind, cpus=2, usable_cpus=8)).reasons


def test_profile_limits_cannot_be_widened_by_observed_capabilities():
    row = _provider(
        "cluster", limits={"cpus": 4, "gpus": 0, "memory_gb": 4}, partitions=(_group(),)
    )
    denied = _fit(row, cpus=5, memory_gb=6, gpus=1)
    assert len(denied.reasons) == 3 and not denied.partitions
    assert all("profile" in reason for reason in denied.reasons)
    assert _fit(row, cpus=4, memory_gb=4).partitions == ("lab",)


def test_gpu_matching_requires_enough_cards_of_the_exact_normalized_model():
    a = GPU(model="NVIDIA GeForce RTX 4090")
    b = GPU(model="NVIDIA GeForce RTX 4090 D")
    observed = {"usable_cpus": 8, "gpus": (a, a, b)}
    worker = _provider(**observed)
    assert _fit(worker, gpus=3) == CapacityFit()
    assert _fit(worker, gpus=4).reasons
    assert _fit(worker, gpus=2, accelerator="nvidia_geforce_rtx-4090") == CapacityFit()
    assert _fit(worker, gpus=3, accelerator=a.model).reasons
    assert _fit(worker, gpus=1, accelerator="4090").reasons
    profiled = _provider(
        limits={"cpus": 8, "gpus": 3, "accelerator": "NVIDIA_GeForce_RTX_4090"}, **observed
    )
    assert _fit(profiled, gpus=1, accelerator=b.model).reasons
    assert _fit(profiled, gpus=3).reasons
    assert _fit(profiled, gpus=2, accelerator=a.model) == CapacityFit()


def test_one_slurm_group_must_satisfy_all_filters_on_the_same_node():
    rows = (
        _group(cpus_per_node=2, nodes=100),
        _group(memory_mb_per_node=8191),
        _group(gres="gpu:nvidia_A100-SXM4-80gb:4(S:1,3,5,7)"),
        _group(max_minutes=14),
    )
    demand = {"memory_gb": 8, "gpus": 2, "accelerator": "NVIDIA H200 NVL", "walltime_minutes": 15}
    assert _fit(_provider("cluster", partitions=rows), **demand).reasons
    eligible = _provider("cluster", partitions=(*rows, _group(max_minutes=15)))
    assert _fit(eligible, **demand) == CapacityFit(partitions=("lab",))
    assert _fit(eligible, cpus=9).reasons
    assert _fit(eligible, memory_gb=9).reasons
    assert _fit(eligible, gpus=5).reasons
    assert _fit(eligible, **{**demand, "walltime_minutes": 16}).reasons


def test_slurm_missing_facts_are_not_evidence_and_old_snapshots_load():
    group = _group().model_dump()
    group.pop("max_minutes")
    group.update(gres=None, memory_mb_per_node=None)
    row = _provider("cluster", partitions=(Partition(**group),))
    assert _fit(row).partitions == ("lab",)
    assert _fit(row, walltime_minutes=1).reasons
    assert _fit(row, memory_gb=1).reasons
    assert _fit(row, gpus=1).reasons
    assert _fit(_provider("cluster", partitions=(_group(cpus_per_node=None),))).reasons


def test_match_partition_names_deterministically_without_assuming_idle_nodes():
    groups = (
        _group("z", node_state="mix-"),
        _group("a", node_state="alloc"),
        _group("a", node_state="idle"),
        _group("offline", node_state="down*"),
        _group("reserved", node_state="resv"),
        _group("empty", nodes=0),
        _group("disabled", state="down"),
        _group("drained", node_state="drain"),
        _group("unresponsive", node_state="idle*"),
    )
    for ordered in (groups, tuple(reversed(groups))):
        row = _provider("cluster", partitions=ordered)
        assert _fit(row) == CapacityFit(partitions=("a", "z"))
        assert _fit(row, partition="z") == CapacityFit(partitions=("z",))
        assert _fit(row, partition="offline").reasons
    assert _fit(_provider("cluster")).reasons


def test_slurm_gpu_counts_preserve_types_and_slice_boundaries():
    gres = (
        "gpu:nvidia_a100_80gb_pcie:1(S:1,3,5,7),gpu:nvidia_a100_80gb_pcie_3g.40gb:2(S:0-7),"
        "gpu:nvidia_a100_3g.20gb:2(S:0-7),shard:128,mps:100"
    )
    row = _provider("cluster", partitions=(_group(gres=gres),))
    assert _fit(row, gpus=5).partitions == ("lab",)
    assert _fit(row, gpus=6).reasons
    assert _fit(row, gpus=1, accelerator="NVIDIA A100 80GB PCIe").partitions == ("lab",)
    assert _fit(row, gpus=2, accelerator="nvidia_a100_80gb_pcie").reasons
    assert _fit(row, gpus=2, accelerator="NVIDIA A100 80GB PCIe 3g.40gb").partitions == ("lab",)
    assert _fit(row, gpus=1, accelerator="a100").reasons
    untyped = _provider("cluster", partitions=(_group(gres="gpu:4"),))
    assert _fit(untyped, gpus=4).partitions == ("lab",)
    assert _fit(untyped, gpus=1, accelerator="h100").reasons


def test_shared_preempt_partitions_follow_remote_slurm_rules():
    row = _provider("cluster", partitions=(_group("cpu-preempt"), _group("gpu-preempt")))
    assert _fit(row).partitions == ("cpu-preempt",)
    assert _fit(row, gpus=1).partitions == ("gpu-preempt",)
    assert _fit(row, partition="gpu-preempt").reasons
    assert _fit(row, gpus=1, partition="cpu-preempt").reasons
