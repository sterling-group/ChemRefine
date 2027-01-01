"""Release minimal scientific results only for the approved catalog operation."""

from __future__ import annotations

import csv
import os
import tempfile
from collections.abc import Iterator, Sequence
from io import BytesIO, StringIO
from pathlib import Path

import yaml

from chemrefine import cloud_plan, input_tree, io, portable, provider_sdk, workflows
from chemrefine import remote_wire as wire
from chemrefine._portable_result import parse_energy, read_result
from chemrefine.calculation_request import Operation
from chemrefine.config import Config
from chemrefine.errors import ChemRefineError, ConfigError
from chemrefine.resources import ComputeResource

MAX_RELEASE_BYTES = 1024**2
_RUNLOG = "outputs/step1/0/step1_0.runlog"
_INVALID = (
    ChemRefineError,
    OSError,
    ValueError,
    TypeError,
    OverflowError,
    RecursionError,
    IndexError,
    KeyError,
    csv.Error,
    yaml.YAMLError,
)


def _read(path: Path, limit: int) -> bytes:
    """Bound each read, even if the file changes after the manifest check."""
    with io.readonly_fd(path) as fd, os.fdopen(fd, "rb", closefd=False) as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError
    return data


def _templates(folder: Path) -> Iterator[Path]:
    """Walk only the template tree already checked for links and unsafe names."""
    for path, is_dir in io.tree_entries(folder):
        if is_dir:
            yield from _templates(path)
        else:
            yield path


def _catalog_inputs(folder: Path, operation: Operation) -> tuple[ComputeResource, Path, list[Path]]:
    """Allow the normalized config, a portable seed and templates only."""
    config = folder / "input.yaml"
    raw = _read(config, 256 * 1024)
    if any(isinstance(token, yaml.tokens.AliasToken) for token in yaml.scan(raw)):
        raise ValueError
    cfg = Config.model_validate(yaml.safe_load(raw))
    (step,) = cfg.steps
    seed = cfg.input or cfg.default_input()
    if (
        step.step != 1
        or step.operation != ("sp" if operation == "energy" else operation)
        or cfg.dispatch != "local"
        or cfg.max_gpus
        or cfg.template_dir != Path("templates")
        or seed.suffix != ".xyz"
        or not all(input_tree.portable(p) for p in seed.parts)
        or (seed.parent != Path() and seed.parts[0] != "templates")
    ):
        raise ValueError
    files = [config]
    if seed.parent == Path():
        files.append(folder / seed)
    files.extend(_templates(folder / "templates"))
    return ComputeResource(name="catalog", cpus=cfg.max_cores, gpus=0), seed, files


def verify_calculation_inputs(folder: Path, operation: Operation, files: Sequence[str]) -> None:
    """Require the generated recipe alone at operator review, export and peer validation."""
    from chemrefine.calculation_sdk import verify_study

    if set(files) != {
        "input.yaml",
        "step1.xyz",
        "templates/step1.py",
        "templates/cpu.slurm.header",
    }:
        raise ConfigError("Expected only the files of the generated calculation.")
    verify_study(folder, operation)


def _table_energy(folder: Path) -> float:
    """Accept exactly one finite step-one electronic energy, excluding all other fields."""
    data = _read(folder / "outputs/steps.csv", MAX_RELEASE_BYTES)
    reader = csv.DictReader(StringIO(data.decode("utf-8")), strict=True)
    (row,) = reader
    names = reader.fieldnames or []
    if (
        len(names) != len(set(names))
        or None in row
        or None in row.values()
        or row.get("Step") != "1"
        or row.get("Energy type") != "electronic"
    ):
        raise ValueError
    return parse_energy(row.get("Energy (Hartree)", ""))


def _canonical(
    source: Path, destination: Path, payload: str, *, water: bool, operation: Operation
) -> tuple[str, bytes]:
    """Rebuild allowlisted inputs, numerical evidence and fixed markers in a private tree."""
    original = source / "000000"
    if not io.file_there(original / "success") or _read(original / "status", 16).strip() != b"0":
        raise ValueError
    folder = destination / "000000"
    if water:
        files = [original / name for name in workflows.water_inputs()]
    else:
        cpu, seed, files = _catalog_inputs(original, operation)
    budget = MAX_RELEASE_BYTES
    for path in files:
        data = _read(path, budget)
        budget -= len(data)
        io.write_tree_file(folder / path.relative_to(original), data)
    if wire.pack(destination) != payload:
        raise ValueError
    if water:
        result = read_result(original, water=True)
        if not result.converged or not result.agrees or result.energy_hartree is None:
            raise ValueError
        energy = result.energy_hartree
        # Keep the logged precision even if the electronic energy table was rounded.
        lines = _read(original / _RUNLOG, MAX_RELEASE_BYTES).decode("utf-8").splitlines()
        (scf,) = [
            float(line.partition("=")[2])
            for line in lines
            if line.strip().startswith("converged SCF energy")
        ]
        io.write_tree_file(folder / _RUNLOG, f"converged SCF energy = {scf!r}\n")
    else:
        # Recheck just the authenticated input subset offline, without starting an engine.
        summary = cloud_plan.transport_plan(cpu, folder)
        # Recheck the publication's single-geometry scope on the bounded, verified copy.
        if summary["needs_gpu"] or len(io.read_xyz_frames(folder / seed)) != 1:
            raise ValueError
        energy = _table_energy(original)
        if operation != "energy":
            from chemrefine.calculation_data import load_study_data

            # Rebuild the canonical model on both sides. Never relay a raw
            # sidecar, program transcript, checkpoint, or unvalidated field.
            verify_calculation_inputs(folder, operation, summary["files"])
            calculation = load_study_data(original, energy_hartree=energy)
            io.write_tree_file(
                folder / "outputs/step1/0/calculation.json",
                calculation.model_dump_json(exclude_none=True).encode(),
            )
    io.write_tree_file(folder / "success", b"")
    io.write_tree_file(folder / "status", b"0\n")
    io.write_tree_file(
        folder / "outputs/steps.csv",
        f"Step,Energy type,Energy (Hartree)\n1,electronic,{energy!r}\n",
    )
    return wire.pack(destination), provider_sdk.pack_results(destination)


def _export(
    job: portable.Job, *, water: bool, operation: Operation = "energy"
) -> tuple[str, bytes]:
    """Check the complete stored operator receipt on both sides of a read-only export."""
    try:
        if type(job) is not portable.Job or job.water != water or job != portable.job(job.id):
            raise ValueError
        status = job.status()
        if status["state"] != "complete":
            raise ValueError
        source = Path(status["results"])
        if wire.pack(source) != status["result_sha256"]:
            raise ValueError
        with io.tree_write(Path(tempfile.gettempdir())), tempfile.TemporaryDirectory() as tmp:
            digest, body = _canonical(
                source, Path(tmp) / "release", job.payload_sha256, water=water, operation=operation
            )
        if len(body) > MAX_RELEASE_BYTES or wire.pack(source) != status["result_sha256"]:
            raise ValueError
        return digest, body
    except _INVALID:
        raise ConfigError("No verified water or catalog result is available for release.") from None


def _validate(
    body: bytes, digest: str, payload: str, *, water: bool, operation: Operation = "energy"
) -> None:
    """Require a bounded canonical release and the exact payload the peer already knows."""
    try:
        if (
            type(body) is not bytes
            or len(body) > MAX_RELEASE_BYTES
            or type(digest) is not str
            or type(payload) is not str
            or (payload == workflows.slurm_reference()["payload"]) != water
        ):
            raise ValueError
        with io.tree_write(Path(tempfile.gettempdir())), tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp) / "received"
            wire.unpack(BytesIO(body), tree, digest)
            if _canonical(
                tree, Path(tmp) / "canonical", payload, water=water, operation=operation
            ) != (digest, body):
                raise ValueError
    except _INVALID:
        raise ConfigError("Invalid or inconsistent result release.") from None


def export_result(job: portable.Job) -> tuple[str, bytes]:
    """Release only a converged water reference within tolerance."""
    return _export(job, water=True)


def validate_release(body: bytes, digest: str) -> None:
    """Validate the water reference and its canonical SCF evidence."""
    _validate(body, digest, workflows.slurm_reference()["payload"], water=True)


def export_table(job: portable.Job, *, operation: Operation = "energy") -> tuple[str, bytes]:
    """Release one energy and only the explicitly published calculation data."""
    return _export(job, water=False, operation=operation)


def validate_table(
    body: bytes, digest: str, payload_sha256: str, *, operation: Operation = "energy"
) -> None:
    """Match the released result to the approved operation and payload."""
    _validate(body, digest, payload_sha256, water=False, operation=operation)
