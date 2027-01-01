"""Pure single-worker capacity checks against a provider snapshot.

A match describes hardware and profile compatibility. It does not predict
availability or guarantee that a scheduler will grant a GPU model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from chemrefine.provider_probe import Partition
from chemrefine.providers import ProviderCapabilities


@dataclass(frozen=True)
class CapacityFit:
    """Disqualifying reasons and, for eligible clusters, matching Slurm partitions."""

    reasons: tuple[str, ...] = ()
    partitions: tuple[str, ...] = ()


def _model(name: str) -> str:
    """Treat separators and case alike, preserving vendor, variant and slice details."""
    return re.sub(r"[ _-]+", "_", name.strip().casefold())


def _gpu_count(gres: str | None, model: str | None) -> int:
    """Count matching GPU resources on one node, ignoring topology and unrelated GRES."""
    total = 0
    # Socket annotations can themselves contain commas, as in (S:1,3,5,7).
    for item in re.sub(r"\([^()]*\)", "", gres or "").split(","):
        match = re.fullmatch(r"gpu:(?:([a-z0-9_.+-]+):)?([0-9]+)", item.strip().casefold())
        if match and (model is None or _model(match[1] or "") == model):
            total += int(match[2])
    return total


def _slurm(
    groups: tuple[Partition, ...],
    cpus: int,
    memory_gb: int | None,
    gpus: int,
    model: str | None,
    partition: str | None,
    walltime_minutes: int | None,
) -> CapacityFit:
    """Apply constraints to the same node shape, never adding across groups or nodes."""
    # Busy hardware may accept queued work. A trailing '-' is Slurm's backfill
    # planning flag. Ignore down, draining, unresponsive and unknown states.
    eligible = [
        group
        for group in groups
        if (partition is None or group.name == partition)
        and group.state.casefold() == "up"
        and group.nodes > 0
        and group.node_state.casefold().removesuffix("-")
        in {"idle", "mix", "mixed", "alloc", "allocated"}
        # Keep the CPU/GPU admission rules of cluster.Allocation.
        and group.name != ("cpu-preempt" if gpus else "gpu-preempt")
    ]
    if not eligible:
        which = f" {partition}" if partition else ""
        return CapacityFit((f"No compatible, operational Slurm partition{which} was observed.",))

    eligible = [group for group in eligible if (group.cpus_per_node or 0) >= cpus]
    if not eligible:
        return CapacityFit((f"No eligible Slurm node reports at least {cpus} CPUs.",))
    # The actual single-node submission passes --mem=NG to Slurm. Its partition
    # capacity field is in MiB, unlike the decimal MB used by the workstation probe.
    if memory_gb is not None:
        eligible = [
            group for group in eligible if (group.memory_mb_per_node or 0) >= memory_gb * 1024
        ]
        if not eligible:
            return CapacityFit((f"No CPU-compatible Slurm node reports {memory_gb} GiB of RAM.",))
    if gpus:
        eligible = [group for group in eligible if _gpu_count(group.gres, model) >= gpus]
        if not eligible:
            kind = f" of type {model}" if model else ""
            return CapacityFit((f"No matching Slurm node reports at least {gpus} GPUs{kind}.",))
    if walltime_minutes is not None:
        eligible = [group for group in eligible if (group.max_minutes or 0) >= walltime_minutes]
        if not eligible:
            return CapacityFit(
                (f"No matching Slurm group confirms {walltime_minutes} minutes of walltime.",)
            )
    return CapacityFit(partitions=tuple(sorted({group.name for group in eligible})))


def assess_capacity(
    row: ProviderCapabilities,
    *,
    cpus: int,
    memory_gb: int | None,
    gpus: int,
    accelerator: str | None,
    partition: str | None,
    walltime_minutes: int | None = None,
) -> CapacityFit:
    """Check requested capacity against both configured limits and observed hardware.

    The caller validates numeric requirements. Missing data for a required
    dimension precludes a match. An unset profile GPU ceiling still permits
    a match backed by a device or Slurm GPU count.
    """
    resource = row.resource
    if resource.kind == "elastic":
        return CapacityFit(("On-demand cloud workers require a separate cloud review.",))
    if resource.kind == "slurm":
        return CapacityFit(("Local Slurm is unsupported by portable execution.",))
    obs = row.observed
    if row.status != "observed" or obs is None:
        return CapacityFit(("No live resource observation is available.",))

    reasons: list[str] = []
    if cpus > resource.cpus:
        reasons.append(f"Needs {cpus} CPUs, profile limit {resource.cpus}.")
    if memory_gb is not None and resource.memory_gb is not None and memory_gb > resource.memory_gb:
        reasons.append(f"Needs {memory_gb} GB of RAM, profile limit {resource.memory_gb} GB.")
    if resource.gpus is not None and gpus > resource.gpus:
        reasons.append(f"Needs {gpus} GPUs, profile limit {resource.gpus}.")
    if accelerator is not None and not gpus:
        reasons.append("A GPU model requires a positive GPU count.")
    model = _model(accelerator) if accelerator else None
    if resource.accelerator and gpus:
        if model and model != _model(resource.accelerator):
            reasons.append(f"Requested GPU model conflicts with profile {resource.accelerator}.")
        model = _model(resource.accelerator)
    if reasons:
        return CapacityFit(tuple(reasons))
    if resource.kind == "cluster":
        return _slurm(obs.partitions, cpus, memory_gb, gpus, model, partition, walltime_minutes)
    if partition is not None:
        reasons.append("A Slurm partition requires a cluster.")
    if walltime_minutes is not None:
        reasons.append("Workstation execution cannot enforce a walltime limit.")
    if obs.usable_cpus is None:
        reasons.append("Usable CPU count is unknown.")
    elif cpus > obs.usable_cpus or (obs.cpus is not None and cpus > obs.cpus):
        reasons.append(f"Fewer than {cpus} usable CPUs observed.")
    if memory_gb is not None:
        if obs.memory_mb is None:
            reasons.append("Worker memory is unknown.")
        elif memory_gb * 1000 > obs.memory_mb:
            reasons.append(f"Needs {memory_gb} GB of RAM, observed {obs.memory_mb} MB.")
    if gpus:
        if obs.gpus is None:
            reasons.append("GPU capacity is unknown.")
        elif sum(model is None or _model(gpu.model) == model for gpu in obs.gpus) < gpus:
            reasons.append(f"Fewer than {gpus} matching GPUs observed.")
    return CapacityFit(tuple(reasons))
