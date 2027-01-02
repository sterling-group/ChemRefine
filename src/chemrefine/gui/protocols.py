"""Private chemistry protocol preparation and output review, separate from submission."""

from __future__ import annotations

import hashlib
import hmac
import importlib
import os
import secrets
import shutil
import threading
import time
from collections import deque
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import yaml
from flask import Blueprint, current_app
from pydantic import Field, ValidationError

from chemrefine import compute, engine_programs, io, workflows
from chemrefine import remote_wire as wire
from chemrefine.calculation_request import Molecule
from chemrefine.catalog_models import canonical
from chemrefine.config import Config, resolve_relative_paths
from chemrefine.engines.api import (
    ENGINES,
    TemplateDriven,
    WhitespacePathIntolerant,
    get_engine,
    preflight_steps,
    require_whitespace_free,
)
from chemrefine.errors import ConfigError
from chemrefine.gui import monitor_trace, program_links, visuals
from chemrefine.validate import effective_header, validate_config_file

routes = Blueprint("protocols", __name__, url_prefix="/api/protocols")
Row = dict[str, Any]
_LOCK = threading.Lock()
_MAX_LOG = 24 * 1024**2


class Recovery(wire.Record):
    """An explicit selection of a reviewed SCF failure in this desktop session."""

    sha256: wire.Digest
    signature: wire.Digest


class Protocol(wire.Record):
    """One isolated state and the closed set of choices the engine adapter will verify."""

    xyz: str = Field(min_length=1, max_length=1024**2)
    charge: int = Field(ge=-100, le=100)
    multiplicity: int = Field(ge=1, le=101)
    target: Literal["native", "gpu"] = "native"
    mode: Literal["composite", "opt", "freq", "opt-freq", "sp"] = "composite"
    method: str = Field(default="PBE", max_length=32)
    basis: str = Field(default="auto", max_length=32)
    refinement: str = Field(default="PBE0", max_length=32)
    high_basis: str = Field(default="auto", max_length=32)
    cores: int = Field(default=4, ge=1, le=256)
    maxcore: int = Field(default=1500, ge=128, le=1048576)
    solvent: str = Field(default="none", max_length=32)
    waters: int = Field(default=0, ge=0, le=64)
    recovery: Recovery | None = None


class _Preview(wire.Record):
    """An existing parent directory and a value-only protocol."""

    spec: Protocol
    folder: str = Field(min_length=1, max_length=4096)


class _Save(_Preview):
    """One-use authorization to write a reviewed set of files into a new directory."""

    confirm: bool
    approval: wire.Digest


class _Output(wire.Record):
    """One uploaded text record. Opening server-side filenames is intentionally unsupported."""

    text: str = Field(min_length=1, max_length=_MAX_LOG)


def _adapters() -> dict[str, ModuleType]:
    """Discover explicit direct-engine capabilities, excluding inherited external bridges."""
    adapters = {}
    for key, cls in ENGINES.items():
        if "protocol_module" in vars(cls):
            module = importlib.import_module(vars(cls)["protocol_module"])
            info = module.catalog()
            if info["engine"] != key or info["id"] in adapters:
                raise ConfigError("Check the protocol engine registrations.")
            adapters[info["id"]] = module
    return adapters


def native_adapter() -> ModuleType:
    """Expose the registered native output adapter for spectroscopy import."""
    adapter = _adapters().get("native")
    if adapter is None:
        raise ConfigError("No native protocol output reader is available.")
    return adapter


def _sign(data: Any) -> str:
    """Use a protocol-specific domain with the application's session review key."""
    return hmac.digest(
        current_app.extensions["catalog_review_key"], b"protocol/1\0" + canonical(data), "sha256"
    ).hex()


def _executable(engine: Any, notes: list[str]) -> dict[str, str]:
    """Check local paths and sibling tools without running external programs."""
    programs = getattr(engine, "desktop_programs", {})
    if not programs:
        return {}
    linked = program_links.links(compute.get_target("here"))
    paths = {}
    for name, siblings in programs.items():
        choice = linked.get(name, {}).get(name) or shutil.which(name)
        if choice and engine_programs.valid_path(choice, True):
            file = Path(choice).resolve()
            candidates = [file, *(file.parent / item for item in siblings)]
            if all(io.file_there(p) and os.access(p, os.X_OK) for p in candidates):
                paths[name] = str(file)
                continue
        notes.append(
            f"No verified local {engine.label} installation. Before running, link the chemistry "
            f"program in Tools and set executables.{name} in Builder. A matching filename alone "
            "can identify a screen reader."
        )
    return paths


def prepare(spec: Protocol, parent: Path) -> tuple[Row, dict[str, str]]:
    """Build the complete portable study in memory, preflighting its engines and budget."""
    if spec.recovery and not hmac.compare_digest(
        spec.recovery.signature, _sign(["scf", spec.recovery.sha256])
    ):
        raise ConfigError("Review the failed SCF output in this session first.")
    try:
        mol = Molecule.from_xyz(spec.xyz, charge=spec.charge, multiplicity=spec.multiplicity)
    except (ValueError, StopIteration) as exc:
        raise ConfigError(
            "Check the single XYZ geometry, element names, charge and spin multiplicity."
        ) from exc
    if len(mol.symbols) > 5000 or any(abs(c) > 1e5 for p in mol.positions_angstrom for c in p):
        raise ConfigError("Limit the structure to 5,000 atoms and check coordinate units.")
    adapter = _adapters().get(spec.target)
    if adapter is None:
        raise ConfigError("This installation lacks the requested protocol adapter.")
    info = adapter.catalog()
    engine = get_engine(info["engine"])
    if not isinstance(engine, TemplateDriven):
        raise ConfigError("The selected protocol requires a registered template writer.")
    if isinstance(engine, WhitespacePathIntolerant):
        require_whitespace_free(parent, what="Destination", reason=engine.whitespace_path_reason)
    options = spec.model_dump(exclude={"xyz", "recovery"})
    options["recovery"] = spec.recovery.sha256 if spec.recovery else None
    report = adapter.build(mol, options)
    executable = _executable(engine, report["warnings"])
    files = {"step1.xyz": mol.to_xyz()}
    steps: list[Row] = []
    summary: list[Row] = []
    for i, row in enumerate(report.pop("stages"), 1):
        name = f"templates/step{i}.{engine.template_suffix}"
        files[name] = row.pop("template")
        step = {
            "step": i,
            "engine": info["engine"],
            "operation": row["operation"],
            "on_failure": "stop",
            "sample": {"method": "min", "count": 1},
        }
        if extra := row.pop("options"):
            step["options"] = extra
        steps.append(step)
        summary.append({**row, "file": name, "step": i})
    raw = {
        "template_dir": "./templates",
        "output_dir": "./outputs",
        "input": "./step1.xyz",
        "charge": mol.charge,
        "multiplicity": mol.multiplicity,
        "max_cores": spec.cores,
        "max_gpus": int(spec.target == "gpu"),
        "dispatch": "local",
        "executables": executable,
        "steps": steps,
    }
    config = resolve_relative_paths(Config.model_validate(raw), base=parent / "protocol")
    preflight_steps(config.steps, charge=mol.charge, multiplicity=mol.multiplicity)
    header = effective_header(config, config.steps[0], engine)
    files[f"templates/{header}"] = (
        "#!/bin/bash\n"
        + ("#SBATCH --gres=gpu:1\n" if spec.target == "gpu" else "")
        + "# Check partition, wall time and allocation before switching to Slurm.\n"
    )
    files["input.yaml"] = yaml.safe_dump(raw, sort_keys=False)
    report.update(
        schema="chemrefine.protocol/1",
        engine=info["engine"],
        title=info["title"],
        steps=summary,
        settings=options,
        executables=executable,
        atoms=len(mol.symbols),
        charge=mol.charge,
        multiplicity=mol.multiplicity,
        source_sha256=mol.source_sha256,
        hashes={k: hashlib.sha256(v.encode()).hexdigest() for k, v in files.items()},
    )
    files["protocol.json"] = canonical(report).decode() + "\n"
    return report, files


def _review(body: Row, *, save: bool) -> Row:
    """Pin every file and the canonical destination to an expiring one-use review."""
    req = _Save.model_validate(body) if save else _Preview.model_validate(body)
    parent = Path(io.expand_home(req.folder))
    if not parent.is_absolute() or "\0" in req.folder or not io.dir_there(parent):
        raise ConfigError("Choose an existing destination folder on this computer.")
    parent = parent.resolve()
    report, files = prepare(req.spec, parent)
    key = _sign([req.folder, str(parent), report])
    with _LOCK:
        pending = current_app.extensions.setdefault("protocol_reviews", deque(maxlen=32))
        now = time.monotonic()
        if not isinstance(req, _Save):
            approval = secrets.token_hex(32)
            pending.append((approval, key, now + 900))
            return {"summary": report, "files": files, "approval": approval, "folder": str(parent)}
        match = next(
            (t for t in pending if t[0] == req.approval and t[1] == key and t[2] >= now), None
        )
        if not req.confirm or match is None:
            raise ConfigError("Confirm the unchanged review in this window before writing.")
        pending.remove(match)
    path = workflows.write_study(files, parent / ("ChemRefine-protocol-" + secrets.token_hex(6)))
    validation = validate_config_file(path)
    if not validation.ok:
        raise ConfigError(f"Review the saved workflow at {path}. {validation.issues[0].message}")
    return {
        "path": str(path),
        "folder": str(path.parent),
        "warnings": [w.message for w in validation.warnings],
    }


def _analyze(data: _Output) -> Row:
    """Sign only a diagnosed failure, never an arbitrary log or a reported success."""
    adapter = native_adapter()
    report = adapter.analyze(data.text)
    trace = monitor_trace.trace(adapter.catalog()["engine"], data.text)
    report.update(series=trace["series"], units=trace["units"], partial_trace=trace["partial"])
    recovery = None
    if report["scf"] is False:
        key = report["sha256"]
        recovery = {"sha256": key, "signature": _sign(["scf", key])}
    return {"report": report, "recovery": recovery}


@routes.post("/options", defaults={"action": "options"})
@routes.post("/preview", defaults={"action": "preview"})
@routes.post("/create", defaults={"action": "create"})
@routes.post("/analyze", defaults={"action": "analyze"})
def protocols(action: str) -> Row:
    """Handle local, authenticated requests. No endpoint in this blueprint submits work."""
    data = visuals.desktop_body(2 * (_MAX_LOG if action == "analyze" else 1024**2))
    try:
        if action == "options" and not data:
            return {
                "targets": {k: m.catalog() for k, m in _adapters().items()},
                "xyz": workflows.water_inputs()["step1.xyz"],
            }
        if action in {"preview", "create"}:
            return _review(data, save=action == "create")
        if action == "analyze":
            return _analyze(_Output.model_validate(data))
    except ValidationError as exc:
        issue = exc.errors(include_input=False)[0]
        field = ".".join(map(str, issue["loc"]))
        raise ConfigError(f"Check {field or 'protocol'}. {issue['msg']}") from None
    except (TypeError, ValueError, OSError, RuntimeError, OverflowError, StopIteration):
        raise ConfigError("Check the protocol, output format and local destination.") from None
    raise ConfigError("Unknown protocol request.")
