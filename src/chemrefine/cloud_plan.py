"""Inspect cloud inputs offline, then stage only the bytes the operator reviewed.

An input tree is trusted executable material. The allowlist keeps unrelated files
off workers, but cannot sandbox a template or recognize every secret in code.
The estimate rounds the full worker lifetime plus ten minutes of idle cleanup
per worker up to cents at the supplied rate. It cannot constrain provider billing.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
from collections.abc import Iterator
from decimal import ROUND_CEILING, Decimal
from itertools import islice
from pathlib import Path
from typing import Any

import yaml

from chemrefine import cloud_worker, input_tree, io, portable_files
from chemrefine.compute import CloudProfile
from chemrefine.config import STEP_OPTION_PATHS, Config
from chemrefine.engines.api import AuxFileConsuming, ExecutablesDeclaring, JobExecutable, get_engine
from chemrefine.errors import ConfigError, EngineNotFoundError, WriteRefusedError
from chemrefine.resource_jobs import engine_requirements, job_request
from chemrefine.resources import ComputeResource
from chemrefine.scaffold import plan_templates
from chemrefine.state import PipelineState
from chemrefine.step import build_context
from chemrefine.validate import validate_config_file

_MAX_WORKFLOWS = 1_000
_MAX_FILES = 10_000
_MAX_TOTAL = 64 * 1024 * 1024
_MAX_FILE = 8 * 1024 * 1024
_MAX_CONFIG = 256 * 1024
_GRACE = 10
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}")
_SENSITIVE = re.compile(
    r"(?i)(?:^|[._-])(?:credentials?|secrets?|tokens?|passwords?|api[._-]?key|id_rsa)(?:[._-]|$)"
)
_SECRET_TEXT = re.compile(
    rb"(?i)-----BEGIN [^-]*PRIVATE KEY-----|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|"
    rb"(?:api[_-]?key|access[_-]?key(?:_id)?|secret|token|password|authorization|private_key)"
    rb"""["']?\s*[:=]"""
)
_TEMPLATES = (".py", ".yaml", ".yml", ".inp", ".in", ".xyz", ".slurm.header")


_directory = input_tree.directory


def _names(handle: input_tree.Directory) -> list[str]:
    """Only portable component names can be included in a manifest."""
    with os.scandir(handle) as entries:
        names = [entry.name for entry in islice(entries, _MAX_FILES + 1)]
    if len(names) > _MAX_FILES or any(
        not input_tree.portable(name) or not _NAME.fullmatch(name) or _SENSITIVE.search(name)
        for name in names
    ):
        raise ConfigError("Use only workflow inputs. Remove hidden, sensitive or unsafe filenames.")
    return sorted(names)


def _read(handle: input_tree.Directory, name: str, limit: int) -> bytes:
    """Bound reads even for growing files and reject links, devices and pipes."""
    with input_tree.file(handle, name) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ConfigError("Only regular input files without links are accepted.")
        data = stream.read(max(limit + 1, 0))
    if len(data) > limit:
        raise ConfigError("Cloud input size limit exceeded. Reduce the batch or file size.")
    if b"\0" in data or _SECRET_TEXT.search(data):
        raise ConfigError("Remove binary content and credential material from cloud inputs.")
    text = data.decode("utf-8-sig")
    if name.endswith(".xyz") and not re.match(r"\s*[1-9]\d*[ \t]*[\r\n]", text):
        raise ConfigError("XYZ inputs must start with an atom count.")
    if name.endswith(".csv") and "smiles" not in text.partition("\n")[0].casefold():
        raise ConfigError("CSV inputs must include a SMILES column.")
    return data


def _relative(value: str) -> bool:
    """Permit a restricted relative file or directory within one workflow."""
    path = Path(value)
    return bool(path.parts) and all(
        _NAME.fullmatch(part) and input_tree.portable(part) for part in path.parts
    )


def _external(value: Any) -> bool:
    """Inspect nested options too, including a template's extra settings."""
    if isinstance(value, dict):
        return any(
            key in (*STEP_OPTION_PATHS, "backend_python") or _external(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_external(item) for item in value)
    return isinstance(value, str) and bool(re.search(r"(^[~/]|(?:^|/)\.\.(?:/|$)|://|\\)", value))


def _config(raw: bytes, resource: ComputeResource, notes: set[str]) -> tuple[Config, bytes]:
    """Constrain site-specific fields without changing the user's source configuration."""
    if any(isinstance(token, yaml.tokens.AliasToken) for token in yaml.scan(raw)):
        raise ConfigError("Expand YAML aliases before staging cloud workflows.")
    config = Config.model_validate(yaml.safe_load(raw))
    dispatch = "slurm" if resource.kind == "slurm" else "local"
    if config.dispatch not in ("auto", dispatch):
        raise ConfigError(f"These workers require dispatch: {dispatch} or auto.")
    if config.template_dir != Path("templates") or config.output_dir != Path("outputs"):
        raise ConfigError("Use template_dir: ./templates and output_dir: ./outputs.")
    staged = config.model_dump(mode="json", exclude_unset=True)
    if config.scratch_dir == Path("/scratch"):
        staged.pop("scratch_dir")
        notes.add("Use worker scratch under outputs instead of /scratch.")
    elif config.scratch_dir is not None and not _relative(str(config.scratch_dir)):
        raise ConfigError("Remove scratch_dir or choose a relative path inside the workflow.")
    names = [config.slurm_template]
    for step in config.steps:
        names.extend(name for name in (step.slurm_template, step.template) if name is not None)
        if _external(step.options):
            raise ConfigError("Cloud workflows cannot reference external files or interpreters.")
    if not all(_relative(name) for name in names):
        raise ConfigError("Template and header paths must stay inside templates/.")
    commands = {
        engine.executable_keys[0]
        for step in config.steps
        if isinstance(engine := get_engine(step.engine), ExecutablesDeclaring)
    }
    for key, value in config.executables.items():
        if key not in commands or not _NAME.fullmatch(key):
            raise ConfigError("Only a declared engine program can be selected for cloud runs.")
        if (
            (Path(value).is_absolute() or value.startswith("/"))
            and Path(value).name == key
            and ".." not in Path(value).parts
        ):
            staged["executables"][key] = key
            notes.add(f"Use {key} from the worker PATH in place of its absolute executable path.")
        elif not _NAME.fullmatch(value):
            raise ConfigError("Use a bare executable command installed on the cloud image.")
    cores, gpus = resource.limits(config.max_cores, config.max_gpus)
    staged.update(
        dispatch=dispatch,
        output_dir="./outputs",
        max_cores=cores,
        max_gpus=gpus,
    )
    # Files are staged for a POSIX worker even when reviewed on Windows.
    for field in ("input", "template_dir", "scratch_dir"):
        if staged.get(field) is not None:
            staged[field] = Path(staged[field]).as_posix()
    return config, yaml.safe_dump(staged, sort_keys=False).encode()


def normalized_input(raw: bytes, resource: ComputeResource) -> bytes:
    """Return the exact configuration bytes for verifying a generated portable study."""
    return _config(raw, resource, set())[1]


def _templates(
    handle: input_tree.Directory, prefix: Path = Path("templates")
) -> Iterator[tuple[input_tree.Directory, Path]]:
    """Walk only a shallow template tree using anchored handles."""
    for name in _names(handle):
        path = prefix / name
        if stat.S_ISDIR(input_tree.entry(handle, name).st_mode):
            if len(path.parts) > 8:
                raise ConfigError("The template tree is too deep.")
            with _directory(Path(name), handle) as child:
                yield from _templates(child, path)
        elif name.endswith(_TEMPLATES):
            yield handle, path
        else:
            raise ConfigError("Remove unsupported files from templates/ before planning.")


def _guests(
    root: Path, template: Path, files: dict[Path, bytes], engine: AuxFileConsuming
) -> set[Path]:
    """Check quoted paths lexically before an engine can inspect the local filesystem."""
    for name in re.findall(r'"([^"\n]+)"', files[template.relative_to(root)].decode()):
        path = Path(os.path.normpath(template.parent / name))
        if name.startswith(("/", "~")) or not path.is_relative_to(root):
            raise ConfigError("Template data must stay inside the workflow.")
        if path.suffix == ".xyz" and path.relative_to(root) not in files:
            raise ConfigError("Include the referenced geometry in the template tree.")
    return {
        path.relative_to(root)
        for path in engine.template_aux_files(template).values()
        if path.suffix == ".xyz"
    }


def _validate(root: Path, files: dict[Path, bytes], resource: ComputeResource) -> bool:
    """Check an isolated snapshot against the worker's allocation, never this host's GPUs."""
    needs_gpu = False
    report = validate_config_file(root / "input.yaml")
    config = report.config
    if config is None:
        raise ConfigError("Invalid cloud workflow. Check input.yaml with chemrefine validate.")
    plans = plan_templates(config)
    if any(not item.exists for item in plans):
        raise ConfigError("Supply every required template and Slurm header before staging.")
    allowed = {item.path.relative_to(root) for item in plans}
    allowed.update(Path("templates") / name for name in ("cpu.slurm.header", "cuda.slurm.header"))
    allowed.update({Path("input.yaml"), (config.input or config.default_input()).relative_to(root)})
    for step in config.steps:
        engine, hardware = engine_requirements(step)
        if hardware:
            raise ConfigError("Cloud approval cannot authorize a separate hardware submission.")
        ctx = build_context(config, step, PipelineState(), engine)
        if isinstance(engine, AuxFileConsuming) and ctx.template is not None:
            allowed.update(_guests(root, ctx.template, files, engine))
        if isinstance(engine, JobExecutable):
            request = job_request(engine, ctx, local=resource.kind != "slurm")
            needs_gpu |= request.gpus > 0
            memory = request.concurrent_memory_mb(config.max_cores, config.max_gpus)
            if memory and resource.memory_gb is not None and memory > resource.memory_gb * 1000:
                raise ConfigError("Declared concurrent job memory exceeds the worker profile.")
    if files.keys() - allowed:
        raise ConfigError("Remove unrelated template files before staging.")
    return needs_gpu


def _write(root: Path, files: dict[Path, bytes]) -> None:
    """Write only validated relative names under a fresh private staging directory."""
    with io.user_write(root):
        portable_files.mkdir_private(root)
        for name, content in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with path.open("xb") as stream:
                stream.write(content)


def _prepare(
    profile: CloudProfile | ComputeResource, directory: Path, workers: int, temporary: Path
) -> dict[str, Any]:
    """Build the reviewed manifest from private, normalized copies in stable order."""
    if type(workers) is not int or not 1 <= workers <= profile.max_workers:
        raise ConfigError("Worker count must be a positive integer within the profile limit.")
    resource = profile.to_resource() if isinstance(profile, CloudProfile) else profile
    pricing: dict[str, Any] = {}
    if isinstance(profile, CloudProfile):
        minutes = profile.max_minutes + _GRACE
        price = (Decimal(str(profile.hourly_usd)) * workers * minutes / 60).quantize(
            Decimal("0.01"), rounding=ROUND_CEILING
        )
        if price > Decimal(str(profile.budget_usd)):
            raise ConfigError(
                "Estimated worker cost with ten minutes of cleanup exceeds the budget."
            )
        pricing = {"estimated_usd": float(price), "grace_minutes": _GRACE}
    elif resource.kind == "elastic":
        raise ConfigError("Elastic deployment requires a reviewed cloud profile.")
    root = directory.absolute()
    if root.resolve(strict=True) != root:
        raise ConfigError("Choose a workflow directory without symlinks or parent traversal.")
    placement = "Slurm" if resource.kind == "slurm" else "local"
    notes = {f"Pin {placement} dispatch and cap concurrent CPU and GPU use to the worker profile."}
    names: list[str] = []
    total = 0
    parsed: dict[bytes, tuple[Config, bytes]] = {}
    checked: set[tuple[tuple[Path, bytes], ...]] = set()
    needs_gpu = False
    digest = hashlib.sha256()
    with _directory(root) as batch:
        entries = _names(batch)
        sources = ["."] if "input.yaml" in entries else entries
        if not workers <= len(sources) <= _MAX_WORKFLOWS:
            raise ConfigError(
                "Provide at least one workflow per worker and at most 1000 workflows."
            )
        for index, folder in enumerate(sources):
            with _directory(Path(folder), batch) as handle:
                raw = _read(handle, "input.yaml", min(_MAX_CONFIG, _MAX_TOTAL - total))
                if raw not in parsed:
                    parsed[raw] = _config(raw, resource, notes)
                config, encoded = parsed[raw]
                seed = config.input or config.default_input()
                if not _relative(str(seed)) or seed.suffix not in (".xyz", ".csv"):
                    raise ConfigError("Declare a relative regular .xyz or .csv seed file.")
                contents = set(_names(handle))
                if contents - {"input.yaml", "templates", str(seed)}:
                    raise ConfigError(
                        "Use only input.yaml, seed and templates/. Remove existing outputs."
                    )
                files = {Path("input.yaml"): encoded}
                total += len(encoded)
                if seed.parent == Path():
                    files[seed] = _read(handle, seed.name, min(_MAX_FILE, _MAX_TOTAL - total))
                    total += len(files[seed])
                if "templates" in contents:
                    with _directory(Path("templates"), handle) as templates:
                        for parent, path in _templates(templates):
                            if len(names) + len(files) >= _MAX_FILES:
                                raise ConfigError("Too many input files. Split the batch.")
                            files[path] = _read(
                                parent, path.name, min(_MAX_FILE, _MAX_TOTAL - total)
                            )
                            total += len(files[path])
                if seed not in files or not files[seed].strip():
                    raise ConfigError("Provide the declared seed file with structures.")
                if len(names) + len(files) > _MAX_FILES:
                    raise ConfigError("Too many input files. Split the batch.")
                dest = temporary / f"{index:06d}"
                _write(dest, files)
                # Repeated folders commonly differ only by their seed geometry. The
                # validator reads the seed's presence, never its contents.
                key = tuple((p, body) for p, body in files.items() if p != seed)
                if key not in checked:
                    needs_gpu = _validate(dest, files, resource) or needs_gpu
                    checked.add(key)
                for path, data in sorted(files.items()):
                    names.append((Path(folder) / path).as_posix())
                    if (dest / path).read_bytes() != data:
                        raise ConfigError("Cloud input changed during staging.")
                    digest.update(len(data).to_bytes(8))
                    digest.update(data)
    engines = {step.engine for config, _ in parsed.values() for step in config.steps}
    summary = {
        "engines": sorted(engines),
        "image_required": resource.kind == "elastic"
        and cloud_worker.requires_image(
            engines, needs_gpu=needs_gpu, prepared=resource.prepared_image
        ),
        "sources": sources,
        "workflows": len(sources),
        "workers": workers,
        "bytes": total,
        **pricing,
        "files": names,
        "normalizations": sorted(notes),
    }
    if isinstance(profile, ComputeResource):
        summary["needs_gpu"] = needs_gpu
    digest.update(json.dumps([profile.model_dump(), summary], sort_keys=True).encode())
    return {**summary, "digest": digest.hexdigest()}


def _snapshot(
    profile: CloudProfile | ComputeResource,
    directory: Path,
    workers: int,
    destination: Path | None = None,
    approval: str = "",
) -> dict[str, Any]:
    """Discard previews and failed checks. Publish only complete approved inputs."""
    try:
        with io.user_write(directory):
            if destination is not None:
                destination = destination.absolute()
                if (
                    destination.resolve(strict=True) != destination
                    or not portable_files.is_private(destination, directory=True)
                    or any(destination.iterdir())
                ):
                    raise ConfigError("Staging requires an empty private directory (mode 0700).")
            with tempfile.TemporaryDirectory(dir=destination) as scratch:
                temp = Path(scratch).resolve(strict=True)
                result = _prepare(profile, directory, workers, temp)
                if destination is not None:
                    if approval != result["digest"]:
                        raise ConfigError(
                            "Cloud plan changed. Review the new preview before launching."
                        )
                    for item in temp.iterdir():
                        item.rename(destination / item.name)
                return result
    except (
        WriteRefusedError,
        OSError,
        RuntimeError,
        ValueError,
        yaml.YAMLError,
        EngineNotFoundError,
    ):
        raise ConfigError(
            "Cannot stage cloud inputs. Check input.yaml, permissions and unlinked regular files."
        ) from None


def plan(profile: CloudProfile, directory: Path, workers: int) -> dict[str, Any]:
    """Preview the exact upload, capped worker lifetime cost and a digest without network access."""
    return _snapshot(profile, directory, workers)


def stage(
    profile: CloudProfile, directory: Path, workers: int, destination: Path, expected_digest: str
) -> None:
    """Recreate the plan in a private directory and reject any mismatch before launch."""
    _snapshot(profile, directory, workers, destination, expected_digest)


def transport_plan(resource: ComputeResource, directory: Path) -> dict[str, Any]:
    """Review isolated, local or scheduler-bound copies without allocating machines."""
    return _snapshot(resource, directory, 1)


def transport_stage(
    resource: ComputeResource, directory: Path, destination: Path, expected_digest: str
) -> None:
    """Recheck the exact reviewed input set before publishing its numbered folders."""
    _snapshot(resource, directory, 1, destination, expected_digest)
