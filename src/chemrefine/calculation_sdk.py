"""The scientific SDK for portable, engine-supplied molecular calculations."""

from __future__ import annotations

import os
import secrets
import stat
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar, Protocol, runtime_checkable

import yaml
from pydantic import BaseModel, ConfigDict, Field

from chemrefine import (
    cloud_plan,
    cluster,
    energy_provider,
    input_tree,
    io,
    paths,
    portable,
    portable_files,
    workflows,
)
from chemrefine import remote_wire as wire
from chemrefine.broker import Offer
from chemrefine.calculation_request import Calculation, Molecule, Operation, calculation
from chemrefine.config import fold_engine_name
from chemrefine.engines.api import ENGINES, get_engine
from chemrefine.errors import ConfigError, EngineNotFoundError, WriteRefusedError
from chemrefine.resources import ComputeResource

__all__ = [
    "Calculation",
    "Molecule",
    "Operation",
    "ScientificEngine",
    "calculation",
    "capabilities",
    "plan_calculation",
    "recipe",
    "study",
    "verify_study",
]


@runtime_checkable
class ScientificEngine(Protocol):
    """Optional engine extension for one self-contained, structured CPU workflow."""

    calculation_operations: ClassVar[tuple[str, ...]]

    def calculation_recipe(
        self,
        operation: str,
        method: str,
        basis: str,
        *,
        symbols: tuple[str, ...],
        multiplicity: int,
    ) -> tuple[dict[str, object], str]:
        """Validate the scientific model and return options plus a fixed worker template."""
        ...


def capabilities() -> dict[str, tuple[str, ...]]:
    """Installed recipes only. Provider access and deployment checks happen at review."""
    return {
        name: engine.calculation_operations
        for name in sorted(ENGINES)
        if isinstance(engine := get_engine(name), ScientificEngine)
    }


def recipe(request: Calculation) -> tuple[dict[str, object], str]:
    """Refuse an unsupported operation before selecting or contacting any provider."""
    try:
        request = Calculation.model_validate(request)
    except ValueError as exc:
        raise ConfigError("Invalid scientific request or molecular state.") from exc
    try:
        backend = get_engine(fold_engine_name(request.engine))
    except EngineNotFoundError as exc:
        raise ConfigError("Unknown calculation engine.") from exc
    if (
        not isinstance(backend, ScientificEngine)
        or request.operation not in backend.calculation_operations
    ):
        raise ConfigError(f"Engine {request.engine!r} has no recipe for {request.operation!r}.")
    return backend.calculation_recipe(
        request.operation,
        request.method,
        request.basis,
        symbols=request.molecule.symbols,
        multiplicity=request.molecule.multiplicity,
    )


def _inputs(request: Calculation, cpus: int) -> tuple[dict[str, str], bool]:
    """Generate the study solely from the request, without a client-supplied script."""
    if type(cpus) is not int or cpus < 1:
        raise ConfigError("Choose a positive integer CPU count.")
    options, template = recipe(request)
    molecule = request.molecule
    engine = fold_engine_name(request.engine)
    energy = request.operation == "energy"
    if energy:
        ref = workflows.water_inputs()
        config = yaml.safe_load(ref["input.yaml"])
        step = config["steps"][0]
        if (
            engine == step["engine"]
            and cpus == config["max_cores"]
            and {**options, "cores": cpus} == {**step["options"], "gpu": False, "df": False}
        ):
            water = Molecule.from_xyz(
                ref["step1.xyz"], charge=config["charge"], multiplicity=config["multiplicity"]
            )
            if molecule.to_xyz() == water.to_xyz():
                return ref, True
    extra: dict[str, object] = {
        "geometry_angstrom": [
            [s, list(v)] for s, v in zip(molecule.symbols, molecule.positions_angstrom, strict=True)
        ]
    }
    if request.operation == "optimize":
        extra.update(
            max_steps=request.max_steps or 100,
            gradient_tolerance=request.gradient_tolerance or 0.0003,
        )
    document = {
        "template_dir": "./templates",
        "output_dir": "./outputs",
        "charge": molecule.charge,
        "multiplicity": molecule.multiplicity,
        "input": "./step1.xyz",
        "max_cores": cpus,
        "max_gpus": 0,
        "dispatch": "auto",
        "steps": [
            {
                "step": 1,
                "engine": engine,
                "operation": "sp" if energy else request.operation,
                "options": {**options, "cores": cpus, "extra": extra},
                "sample": {"method": "min", "count": 1},
            }
        ],
    }
    if energy:
        document["role_plan"] = workflows.single_point_roles()
    # Preserve the original energy study serialization. The electronic state
    # already lives in the configuration. No source filename or comment is sent.
    lines = molecule.to_xyz().splitlines()
    lines[1] = ""
    return {
        "step1.xyz": "\n".join(lines) + "\n",
        "input.yaml": yaml.safe_dump(document, sort_keys=False),
        "templates/step1.py": template,
        "templates/cpu.slurm.header": "#!/bin/bash\n",
    }, False


def study(request: Calculation, *, cpus: int = 4) -> Path:
    """Write the inputs for operator review or publication, without making a plan."""
    files, reference = _inputs(request, cpus)
    if reference:
        return portable.water_reference()
    root = paths.data_home() / "calculation-studies"
    with io.user_write(root):
        portable_files.mkdir_private(root, parents=True, exist_ok=True)
    return workflows.write_study(files, root / secrets.token_hex(10))


def _input_bytes(parent: input_tree.Directory, name: str) -> bytes:
    """Use the portable staging limits before reading a regular, unlinked file."""
    limit = 256 * 1024 if name == "input.yaml" else 8 * 1024**2
    with input_tree.file(parent, name) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
            raise ValueError
        body = stream.read(info.st_size + 1)
        if len(body) != info.st_size:
            raise ValueError
        return body


def _study_files(folder: Path) -> dict[str, bytes]:
    """Read only the four generated inputs from pinned directories."""
    with input_tree.directory(folder) as root:
        files = {name: _input_bytes(root, name) for name in ("input.yaml", "step1.xyz")}
        with input_tree.directory(Path("templates"), root) as templates:
            for name in ("step1.py", "cpu.slurm.header"):
                files[f"templates/{name}"] = _input_bytes(templates, name)
    return files


def _check_payload(files: dict[str, bytes], expected: str) -> None:
    """Match the original wire manifest independently of result files and recipe updates."""
    with io.tree_write(Path(tempfile.gettempdir())), tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        for name, content in files.items():
            io.write_tree_file(root / "000000" / name, content, mode=0o600)
        if wire.pack(root) != expected:
            raise ValueError


class _RecordedOptions(BaseModel):
    """Scientific fields of a saved recipe, independent of the installed engine.

    Read only the recorded contract. Engine-specific scheduling and implementation
    details remain covered by the exact payload check.
    """

    model_config = ConfigDict(strict=True)
    method: str
    basis: str
    xc: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


def _recorded_request(raw: dict[str, Any], seed: bytes, operation: Operation) -> Calculation:
    """Recover scientific settings from the normalized study without loading an engine."""
    (step,) = raw["steps"]
    if (
        step["step"] != 1
        or step["operation"] != ("sp" if operation == "energy" else operation)
        or Path(raw["input"]) != Path("step1.xyz")
        or "charge" in step
        or "multiplicity" in step
    ):
        raise ValueError
    molecule = Molecule.from_xyz(seed, charge=raw["charge"], multiplicity=raw["multiplicity"])
    options = _RecordedOptions.model_validate(step["options"])
    extra = options.extra
    if "geometry_angstrom" in extra and extra["geometry_angstrom"] != [
        [symbol, list(xyz)]
        for symbol, xyz in zip(molecule.symbols, molecule.positions_angstrom, strict=True)
    ]:
        raise ValueError
    return Calculation(
        operation=operation,
        engine=step["engine"],
        method=(options.xc or "") if options.method == "dft" else options.method,
        basis=options.basis,
        molecule=molecule,
        max_steps=extra.get("max_steps"),
        gradient_tolerance=extra.get("gradient_tolerance"),
    )


def verify_study(
    folder: Path,
    operation: Operation,
    *,
    request: Calculation | None = None,
    payload_sha256: str | None = None,
) -> None:
    """Require today's exact recipe for publication or the original inputs for recovery.

    Recovery additionally checks that the saved request describes the scientific
    settings in the authenticated inputs. Never execute or import returned templates.
    """
    try:
        files = _study_files(folder)
        if payload_sha256 is not None:
            _check_payload(files, payload_sha256)
        data = files["input.yaml"]
        if any(isinstance(t, yaml.tokens.AliasToken) for t in yaml.scan(data)):
            raise ValueError
        raw = yaml.safe_load(data)
        recorded = _recorded_request(raw, files["step1.xyz"], operation)
        if request is not None and recorded.fingerprint != request.fingerprint:
            raise ValueError
        if payload_sha256 is None:
            current, _ = _inputs(recorded, raw["max_cores"])
            expected = cloud_plan.normalized_input(
                current.pop("input.yaml").encode(),
                ComputeResource(name="study", cpus=raw["max_cores"], gpus=0),
            )
            if data != expected or any(files[k] != v.encode() for k, v in current.items()):
                raise ValueError
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        yaml.YAMLError,
        RecursionError,
        WriteRefusedError,
    ) as exc:
        raise ConfigError("Calculation inputs differ from the approved scientific recipe.") from exc


def plan_calculation(
    request: Calculation,
    *,
    provider: str | Offer = "here",
    cpus: int = 4,
    partition: str | None = None,
    allocation: cluster.Allocation | None = None,
    worker_sha256: str | None = None,
) -> portable.Plan:
    """Bind a science-only request to one reviewed destination and input manifest."""
    if not isinstance(request, Calculation):
        raise ConfigError("Expected a Calculation request.")
    if type(cpus) is not int or cpus < 1:
        raise ConfigError("Choose a positive integer CPU count.")
    recipe(request)
    target = energy_provider.select(
        provider, engine=fold_engine_name(request.engine), cpus=cpus, operation=request.operation
    )
    source = study(request, cpus=cpus)
    plan = portable.plan(
        source,
        on=target,
        min_cpus=cpus,
        partition=partition,
        allocation=allocation,
        worker_sha256=worker_sha256,
    )
    return replace(plan, calculation=request)
