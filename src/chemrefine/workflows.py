"""Search the versioned workflow library and copy complete, unexecuted examples."""

from __future__ import annotations

import re
import shutil
import tomllib
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from chemrefine import io, portable_files
from chemrefine.config import Config
from chemrefine.engines.api import OptionsDeclaring, get_engine
from chemrefine.errors import ConfigError, WriteRefusedError

_DATA = Path(__file__).resolve().with_name("data")
_BUNDLED = _DATA / "examples"
_NAME = r"^[A-Za-z0-9][A-Za-z0-9_.-]*(/[A-Za-z0-9][A-Za-z0-9_.-]*)*$"
_Relative = Annotated[str, Field(pattern=_NAME)]


class _Bundle(BaseModel):
    """A curated entry. Restrict every path component before reading or copying."""

    model_config = ConfigDict(strict=True, extra="forbid")

    id: Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")]
    version: str
    title: str
    system: str
    category: str
    description: str
    authors: str | None = None
    doi: str | None = None
    folder: _Relative
    files: list[_Relative]


class _PaperBundle(_Bundle):
    """One independently reconstructed calculation in a cited scientific case."""

    step_titles: list[str] = Field(min_length=1)
    paper: _Relative
    paper_title: str
    publication: str
    case: _Relative
    case_title: str
    also_in: list[_Relative]
    purpose: str
    formula: str
    method: str
    mode: str
    validation: str
    data_doi: str
    authors: str
    doi: str
    charge: int
    multiplicity: int = Field(ge=1)
    frames: int = Field(ge=1)
    revision: str = Field(pattern=r"^[a-f0-9]{64}$")


@lru_cache(maxsize=1)
def _aliases(text: str) -> dict[str, str]:
    """Reuse validation for the same installed index. Changed bytes are always rechecked."""
    return TypeAdapter(dict[_Relative, _Relative]).validate_json(text)


def _read(path: Path) -> str:
    """Read a regular library file, rejecting symlinks in any component."""
    try:
        if path.resolve(strict=True) != path or not io.file_there(path):
            raise ConfigError("Workflow assets must be regular files without symlinks.")
        return path.read_bytes().decode("utf-8")
    except (OSError, RuntimeError, UnicodeError) as exc:
        raise ConfigError(f"Cannot read bundled workflow file {path.name}.") from exc


def _asset(folder: str, name: str) -> str:
    """Use installed data in a wheel and source examples only in a src checkout."""
    if io.dir_there(_BUNDLED):
        key = f"{folder}/{name}"
        if io.absent(_BUNDLED / (key + ".txt")):
            # Follow just one relative catalog alias. The build and release
            # checks verify that both originals have exactly the same bytes.
            try:
                key = _aliases(_read(_BUNDLED / "aliases.txt"))[key]
            except (KeyError, ValueError):
                raise ConfigError("Invalid workflow asset index. Reinstall ChemRefine.") from None
        return _read(_BUNDLED / (key + ".txt"))
    if _DATA.parent.parent.name != "src":
        raise ConfigError("Workflow data is missing. Reinstall ChemRefine.")
    return _read(_DATA.parents[2] / "examples" / folder / name)


def _catalog() -> list[_Bundle]:
    """Validate the manifest before using any folder, filename or revision."""
    return _parse_catalog(_read(_DATA / "workflows.toml"))


@lru_cache(maxsize=1)
def _parse_catalog(text: str) -> list[_Bundle]:
    """Cache by content. Only model dumps, never the parsed models, leave this module."""
    try:
        catalog = tomllib.loads(text)
        rows = [
            (_PaperBundle if isinstance(row, dict) and "paper" in row else _Bundle).model_validate(
                row
            )
            for row in catalog["workflow"]
        ]
        if not rows or len({row.id for row in rows}) != len(rows):
            raise ValueError
        for row in rows:
            if "input.yaml" not in row.files or len(set(row.files)) != len(row.files):
                raise ValueError
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError("Invalid workflow catalog. Check the ChemRefine installation.") from exc
    return rows


def _describe(bundle: _Bundle, *, preview: bool = False) -> dict[str, Any]:
    """Derive run requirements without resolving executables or opening external inputs."""
    try:
        raw = yaml.safe_load(_asset(bundle.folder, "input.yaml"))
        config = Config.model_validate(raw)
    except (ValueError, yaml.YAMLError) as exc:
        raise ConfigError(f"Invalid input.yaml for workflow {bundle.id}.") from exc
    seed = str(config.input)
    if seed not in bundle.files or not seed.endswith((".xyz", ".csv")):
        raise ConfigError(f"Missing or invalid seed in workflow {bundle.id}.")
    row = {
        **bundle.model_dump(exclude_none=True),
        "engines": list(dict.fromkeys(step.engine for step in config.steps)),
        "operations": [step.operation or step.engine for step in config.steps],
        "gpu": any(
            engine.options_cls.from_raw_lenient(step.options).gpu_demand > 0
            for step in config.steps
            if isinstance(engine := get_engine(step.engine), OptionsDeclaring)
        ),
        "input": seed,
    }
    if preview:
        from chemrefine.role_bridge import role_ids

        row.update(
            xyz=_first_xyz(row),
            roles=role_ids(raw),
            suggested_folder=suggested_folder(bundle.id),
        )
    return row


def previews() -> list[dict[str, Any]]:
    """Build the Desktop library once per request without reading every template."""
    return [_describe(bundle, preview=True) for bundle in _catalog()]


def search(query: str = "") -> list[dict[str, Any]]:
    """Return fresh metadata for every workflow matching all search terms."""
    words = query.casefold().split()
    results = []
    for bundle in _catalog():
        row = _describe(bundle)
        text = " ".join(map(str, row.values())).casefold()
        if all(word in text for word in words):
            results.append(row)
    return results


def load(identifier: str, *, version: str | None = None) -> dict[str, Any]:
    """Select a bundled workflow by stable ID and optionally verify its revision."""
    for bundle in _catalog():
        if bundle.id == identifier and version in (None, bundle.version):
            return _describe(bundle)
    raise ConfigError("Unknown workflow ID or revision. Check 'chemrefine workflows list'.")


def files(identifier: str, *, version: str | None = None) -> dict[str, str]:
    """Read the declared assets for copying or recording a workflow revision in memory."""
    row = load(identifier, version=version)
    return {name: _asset(row["folder"], name) for name in row["files"]}


def suggested_folder(identifier: str) -> str:
    """Suggest an unused direct child of home without creating or claiming anything."""
    stem = "ChemRefine-" + identifier
    home = Path.home()
    for number in range(1, 101):
        name = stem if number == 1 else f"{stem}-{number}"
        try:
            (home / name).lstat()
        except FileNotFoundError:
            return f"~/{name}"
        except OSError:
            break
    return ""


def copy_workflow(identifier: str, destination: Path, *, version: str | None = None) -> Path:
    """Check all inputs first, then write only declared files to a new private directory."""
    inputs = files(identifier, version=version)
    return write_study(inputs, destination)


def write_study(inputs: dict[str, str], destination: Path) -> Path:
    """Publish a complete, private new study. Never reuse a pre-existing destination."""
    if "input.yaml" not in inputs or any(not re.fullmatch(_NAME, k) for k in inputs):
        raise ConfigError("Expected a complete workflow with relative filenames.")
    directory = io.expand_user_path(str(destination))
    try:
        with io.user_write(directory):
            try:
                portable_files.mkdir_private(directory)
            except FileExistsError:
                raise ConfigError(
                    f"Cannot copy workflow. {directory} already exists. "
                    "Choose a new folder name. The existing files were kept."
                ) from None
            except (FileNotFoundError, NotADirectoryError):
                raise ConfigError(
                    f"Cannot copy workflow. Choose an existing parent folder instead of "
                    f"{directory.parent}."
                ) from None
            except PermissionError:
                raise ConfigError(
                    f"Cannot copy workflow. No permission to create {directory}. "
                    "Choose a writable location in your home folder."
                ) from None
            try:
                for name, contents in inputs.items():
                    io.write_user_file(directory / name, contents)
            except BaseException:
                shutil.rmtree(directory, ignore_errors=True)
                raise
    except (WriteRefusedError, ValueError) as exc:
        raise ConfigError(f"Cannot copy workflow to {directory}. {exc}") from exc
    return directory / "input.yaml"


def preview_xyz(row: dict[str, Any]) -> str:
    """Preview the first XYZ frame using only paths from the installed revision."""
    saved = load(row.get("id", ""), version=row.get("version"))
    if saved["input"] != row.get("input") or saved["folder"] != row.get("folder"):
        raise ConfigError("Workflow inputs changed. Refresh the library.")
    return _first_xyz(saved)


def _first_xyz(saved: dict[str, Any]) -> str:
    """Project just the first frame of a validated catalog input."""
    if not saved["input"].endswith(".xyz"):
        return ""
    lines = _asset(saved["folder"], saved["input"]).splitlines()
    try:
        count = int(lines[0])
        if count < 1 or len(lines) < count + 2:
            raise ValueError
    except (IndexError, ValueError) as exc:
        raise ConfigError("Invalid first frame in workflow XYZ file.") from exc
    return "\n".join(lines[: count + 2])


def slurm_reference() -> dict[str, Any]:
    """Look up the versioned water study and its independent energy reference."""
    return dict(tomllib.loads(_read(_DATA / "workflows.toml"))["slurm_reference"])


def water_inputs() -> dict[str, str]:
    """Render the four-role CPU test using the original example's geometry and template."""
    ref = slurm_reference()
    inputs = {
        k: v.replace("\r\n", "\n") for k, v in files(ref["id"], version=ref["version"]).items()
    }
    raw = yaml.safe_load(inputs["input.yaml"])
    raw.update(
        max_cores=4,
        max_gpus=0,
        dispatch="auto",
        role_plan=single_point_roles(),
    )
    inputs["input.yaml"] = yaml.safe_dump(raw, sort_keys=False)
    inputs["templates/cpu.slurm.header"] = (
        "#!/bin/bash\n#SBATCH --partition=cpu-preempt\n#SBATCH --time=00:15:00\n#SBATCH --mem=8G\n"
    )
    return inputs


def single_point_roles() -> dict[str, Any]:
    """Link the seed, one energy evaluation, its retained structure and its report."""
    return {
        "version": 1,
        "nodes": [
            {"id": "geometry", "role": "T01"},
            {"id": "energy", "role": "T05", "step": 1},
            {"id": "retain", "role": "T28", "step": 1, "settings": {"count": 1}},
            {"id": "report", "role": "T31", "step": 1},
        ],
        "links": [
            {"source": "geometry", "target": "energy", "record": "D01"},
            {"source": "energy", "target": "retain", "record": "D03"},
        ],
    }
