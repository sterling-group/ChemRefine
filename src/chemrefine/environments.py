"""Install engine libraries outside the desktop, publishing only complete verified generations."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import venv
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from chemrefine import __version__, io, portable_files, runtime, worker_wheels
from chemrefine.errors import ConfigError

Progress = Callable[[str], None]
_EXTRA = r"[a-z][a-z0-9-]{0,63}"
_GENERATION = r"[0-9a-f]{24}"


def _app() -> tuple[Path, str]:
    """Resolve only the packaged application wheel, never an ambient checkout or index build."""
    try:
        root = Path(sys.prefix)
        record = json.loads((root.parent / "manifest.json").read_bytes())
        app = record["application"]
        name = app["wheel"]
        digest = app["sha256"]
        if (
            record["version"] == __version__
            and re.fullmatch(r"chemrefine-[A-Za-z0-9._+-]+\.whl", name)
            and re.fullmatch("[0-9a-f]{64}", digest)
        ):
            return root / "chemrefine-wheel" / name, digest
    except (ValueError, OSError, TypeError, KeyError):
        pass
    raise ConfigError("Use the installed desktop to manage local engine packages.")


def _root(home: Path, extra: str) -> Path:
    """Separate the same engine installed by distinct builds and locations."""
    wheel, digest = _app()
    token = hashlib.sha256((str(wheel) + digest).encode()).hexdigest()[:24]
    return home / "desktop-engines" / token / extra


_Name = Annotated[str, Field(pattern=f"^{_EXTRA}$")]
_Key = Annotated[str, Field(pattern=f"^{_GENERATION}$")]


class _Selections(BaseModel):
    """One atomic selection for engines sharing a desktop build."""

    model_config = ConfigDict(extra="forbid", strict=True)
    active: dict[_Name, _Key] = Field(default_factory=dict)
    combined: dict[_Key, list[_Name]] = Field(default_factory=dict)


def _selections(build: Path) -> _Selections:
    """Before the first combined installation, only legacy per-engine pointers exist."""
    path = build / "selections.json"
    if io.absent(path) and not path.is_symlink():
        return _Selections()
    try:
        if path.resolve() != path or not portable_files.is_private(path):
            raise ValueError
        return _Selections.model_validate_json(path.read_bytes())
    except (OSError, ValueError):
        raise ConfigError("Check the engine selections and their permissions.") from None


def _publish(root: Path, folder: Path, extras: tuple[str, ...]) -> None:
    """Commit an entire group with one atomic rename, preserving earlier generations."""
    key = folder.parent.name
    build = root.parent
    with portable_files.directory_lock(build, exclusive=True):
        choices = _selections(build)
        if len(extras) == 1 and extras[0] not in choices.active:
            io.write_tree_file(root / "active", key, mode=0o600)
            return
        if len(extras) > 1:
            choices.combined[key] = list(extras)
        choices.active.update(dict.fromkeys(extras, key))
        io.write_tree_file(build / "selections.json", choices.model_dump_json(), mode=0o600)


def selected(home: Path, extra: str) -> Path | None:
    """Select an acknowledged immutable environment. Other installations remain unchanged."""
    if not runtime.bundled() or not re.fullmatch(_EXTRA, extra):
        return None
    try:
        root = _root(home, extra)
    except ConfigError:
        return None
    choices = _selections(root.parent)
    if extra in choices.active:
        return _folder(root, choices.active[extra], choices)
    pointer = root / "active"
    if io.absent(pointer):
        return None
    if not portable_files.is_private(pointer) or pointer.resolve() != pointer:
        raise ConfigError("Check the engine selection file and its permissions.")
    return _folder(root, io.read_utf8(pointer, what="active engine"), choices)


def _folder(root: Path, key: str, choices: _Selections) -> Path:
    """Validate generation, owner, path and ready marker before use."""
    if re.fullmatch(_GENERATION, key):
        if root.name in choices.combined.get(key, ()):
            folder = root.parent / ".combined" / key / "combined"
        else:
            folder = root / key / root.name
        if (
            folder.resolve() == folder
            and io.file_there(folder / ".ready")
            and portable_files.is_private(folder, directory=True)
            and portable_files.is_private(folder / ".ready")
        ):
            if sys.platform == "darwin":
                _bundle_link(folder)
            return folder
    raise ConfigError("Incomplete or unsafe engine environment. Repair it in a new folder.")


def probes() -> dict[str, tuple[str, ...]]:
    """Discover the libraries each registered provider needs for a real import check."""
    from chemrefine.engines.api import ENGINES, get_engine

    checks = {}
    for name in ENGINES:
        probe = getattr(get_engine(name), "backend_probes", None)
        if probe:
            checks.update(probe())
    return checks


def _pinned(extra: str) -> bool:
    """Use the pre-verified Linux CPU catalog where the wheel tags match."""
    import platform

    return (
        extra in worker_wheels.ENGINES
        and sys.platform == "linux"
        and platform.machine() == "x86_64"
        and sys.version_info[:2] == (3, 12)
    )


def inventory() -> dict[str, Any]:
    """List known executable names and local environments without starting external tools."""
    from chemrefine.engines import backend_env_python, chemrefine_home
    from chemrefine.engines.api import ENGINES, get_engine

    packages = []
    for extra in sorted(probes()):
        choices: list[str] = []
        current = ""
        location = ""
        try:
            root = _root(chemrefine_home(), extra)
            active = selected(chemrefine_home(), extra)
            current = active.parent.name if active else ""
            location = str(active) if active else ""
            choices.extend(
                key for key, group in _selections(root.parent).combined.items() if extra in group
            )
            for sub, folder in io.tree_entries(root):
                if (
                    folder
                    and re.fullmatch(_GENERATION, sub.name)
                    and io.file_there(sub / extra / ".ready")
                ):
                    choices.append(sub.name)
            present = io.file_there(backend_env_python(extra))
            state = "Installed" if present else "Available"
        except (OSError, ConfigError):
            state = "Check installation"
        packages.append(
            {
                "extra": extra,
                "state": state,
                "pinned": _pinned(extra),
                "current": current,
                "path": location,
                "previous": sorted(key for key in choices if key != current),
            }
        )
    programs: dict[str, tuple[str, ...]] = {}
    for name in sorted(ENGINES):
        programs.update(getattr(get_engine(name), "desktop_programs", {}))
    executables = []
    for name, helpers in sorted(programs.items()):
        located = shutil.which(name)
        if located and not all(
            io.file_there(Path(located).resolve().parent / helper) for helper in helpers
        ):
            located = None
        executables.append({"name": name, "path": located})
    return {"packages": packages, "executables": executables, "local": not runtime.windows()}


def _run(argv: list[str], cwd: Path, timeout: int, error: str) -> None:
    """Use fixed commands in an isolated environment and never surface package-manager output."""
    env = {
        key: os.environ[key]
        for key in (
            "HOME",
            "PATH",
            "LANG",
            "TMPDIR",
            "TEMP",
            "USERPROFILE",
            "SystemRoot",
            "SSL_CERT_FILE",
        )
        if key in os.environ
    }
    env.update(
        PIP_CONFIG_FILE=os.devnull,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    result = subprocess.run(  # noqa: S603 - fixed venv, pip and registered import commands
        argv,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE if "--dry-run" in argv else subprocess.DEVNULL,
        timeout=timeout,
        check=False,
    )
    if result.returncode:
        if sys.platform == "darwin" and result.returncode < 0:
            raise ConfigError(
                f"macOS ended the engine process (signal {-result.returncode}). "
                "Check system security messages and resource limits before trying again. "
                "No installation was selected by this operation."
            )
        if "--dry-run" in argv:
            raise _resolver_error(result.stderr or b"")
        raise ConfigError(error)


def _verify(python: Path, imports: tuple[str, ...], version: str) -> None:
    """Check dependency metadata, the controlling package version and every declared import."""
    command = [str(python), "-I", "-B"]
    _run(
        [*command, "-m", "pip", "--isolated", "--disable-pip-version-check", "check"],
        python.parent,
        180,
        "Dependency check failed. Keep existing jobs in their original environment.",
    )
    _run(
        [
            *command,
            "-c",
            "import importlib,sys,chemrefine\nif chemrefine.__version__!=sys.argv[1]:sys.exit(4)\n"
            "[importlib.import_module(name) for name in sys.argv[2:]]",
            version,
            *imports,
        ],
        python.parent,
        240,
        "The engine import or version check failed. Try a separate repair.",
    )


def _bundle_link(folder: Path) -> Path:
    """Reject copy fallback or a different interpreter before starting an environment."""
    python = runtime.env_python(folder)
    try:
        if not python.is_symlink() or not python.samefile(sys.executable):
            raise ValueError
    except (OSError, ValueError):
        raise ConfigError(
            "The engine folder must link to this app's Python. "
            "Use a local filesystem that supports symbolic links."
        ) from None
    return python


def prepare_macos(folder: Path, progress: Progress) -> None:
    """Use the installed application interpreter with a separate, verified package prefix."""
    progress("Creating a private engine folder linked to the application runtime")
    try:
        # Do not let the library bootstrap pip until we have ruled out copying Python.
        venv.EnvBuilder(symlinks=True, with_pip=False).create(str(folder))
    except (OSError, ValueError) as exc:
        if getattr(exc, "errno", None) in (errno.ENOSPC, errno.EDQUOT):
            raise ConfigError("Insufficient space or quota for the engine folder.") from None
        raise ConfigError(
            "Cannot create a linked engine folder. Check the local storage location and access."
        ) from None
    python = _bundle_link(folder)
    command = [str(python), "-I", "-B"]
    progress("Verifying the app interpreter and private package location")
    _run(
        [
            *command,
            "-c",
            "import os,sys; same=os.path.samefile;"
            "sys.exit(0 if same(sys.prefix,sys.argv[1]) and "
            "same(sys.base_prefix,sys.argv[2]) and not same(sys.prefix,sys.base_prefix) else 1)",
            str(folder),
            sys.prefix,
        ],
        folder,
        60,
        "The engine interpreter could not verify its private package location.",
    )
    progress("Initializing pip in the verified private engine folder")
    _run(
        [*command, "-m", "ensurepip", "--upgrade", "--default-pip"],
        folder,
        180,
        "Could not initialize pip with the app's Python. Check the desktop installation.",
    )


def _resolver_error(detail: bytes) -> ConfigError:
    """Convert package-manager diagnostics to fixed, safe messages."""
    text = detail.lower()
    if any(k in text for k in (b"no space left", b"disk quota", b"errno 28")):
        return ConfigError("Insufficient space or quota for dependency checks.")
    if any(
        k in text
        for k in (
            b"certificate",
            b"connection",
            b"network",
            b"timed out",
            b"name resolution",
            b"retrying",
        )
    ):
        return ConfigError("Package download failed. Check the network and certificate settings.")
    if any(k in text for k in (b"conflicting dependencies", b"resolutionimpossible")):
        return ConfigError(
            "Dependency conflict. Separate the engines or choose another combination."
        )
    if any(
        k in text
        for k in (
            b"no matching distribution",
            b"could not find a version",
            b"not a supported wheel",
        )
    ):
        return ConfigError(
            "No compatible binary distribution. Check the Python version and platform."
        )
    return ConfigError(
        "Dependency check failed. Check the package source and binary wheel support."
    )


def _wheel(extras: tuple[str, ...] = ()) -> Path:
    """Use only the wheel shipped with this exact desktop."""
    wheel, expected = _app()
    body = wheel.read_bytes()
    if hashlib.sha256(body).hexdigest() != expected:
        raise ConfigError("The bundled application wheel changed. Repair the desktop first.")
    if extras and sys.version_info[1] not in worker_wheels.supported_minors(body, extras):
        raise ConfigError("The selected engine packages do not support this Python version.")
    return wheel


def _prepare(folder: Path, progress: Progress) -> None:
    """Create an isolated candidate or a disposable resolver environment."""
    portable_files.mkdir_private(folder, parents=True)
    if sys.platform == "darwin":
        prepare_macos(folder, progress)
    else:
        progress("Creating an isolated environment")
        _run(
            [sys.executable, "-I", "-B", "-m", "venv", "--copies", str(folder)],
            folder,
            180,
            "Cannot create a private environment. Check free space and permissions.",
        )


def _packages(
    folder: Path,
    wheel: Path,
    extras: tuple[str, ...],
    progress: Progress,
    *,
    dry_run: bool,
) -> None:
    """Resolve one exact extras set in a fresh environment, with no source builds."""
    pip = [
        str(runtime.env_python(folder)),
        "-I",
        "-B",
        "-m",
        "pip",
        "--isolated",
        "--disable-pip-version-check",
        "install",
        "--no-input",
        "--no-compile",
        "--only-binary=:all:",
        "--no-cache-dir",
    ]
    if dry_run:
        pip += ["--dry-run", "--ignore-installed"]
    requirement = f"chemrefine[{','.join(extras)}] @ {wheel.as_uri()}"
    with io.user_write(folder.parent), tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        if len(extras) == 1 and _pinned(extras[0]):
            files = worker_wheels.prepare_local(
                extras[0],
                Path(tmp),
                lambda _, n, total: progress(f"Checking pinned wheels · {n}/{total}"),
            )
            args = (
                ["--no-index", requirement, *files]
                if dry_run
                else ["--no-index", "--no-deps", str(wheel), *files]
            )
        else:
            args = [
                "--index-url",
                "https://pypi.org/simple",
                requirement,
            ]
        progress(
            "Checking package compatibility"
            if dry_run
            else "Installing binary packages in the new folder"
        )
        _run(
            [*pip, *args],
            Path(tmp),
            3600,
            "Install failed. Check space, network and compatible binary wheels.",
        )


def _inputs(extras: tuple[str, ...]) -> tuple[Path, tuple[str, ...]]:
    """Validate the local target, extra names, interpreter and bundled wheel."""
    runtime.require_execution()
    checks = probes()
    if (
        not runtime.bundled()
        or not extras
        or any(
            not isinstance(extra, str) or extra not in checks or not re.fullmatch(_EXTRA, extra)
            for extra in extras
        )
        or tuple(sorted(set(extras))) != extras
    ):
        raise ConfigError("Choose registered desktop engines once each.")
    return _wheel(extras), tuple(dict.fromkeys(name for extra in extras for name in checks[extra]))


def check_set(extras: tuple[str, ...], progress: Progress) -> None:
    """Check dependencies without installing engines or publishing an environment."""
    wheel, _ = _inputs(extras)
    with (
        io.user_write(Path(tempfile.gettempdir())),
        tempfile.TemporaryDirectory(prefix="chemrefine-check-") as tmp,
    ):
        folder = Path(tmp).resolve() / "check"
        _prepare(folder, progress)
        _packages(folder, wheel, extras, progress, dry_run=True)


def install_set(extras: tuple[str, ...], progress: Progress) -> str:
    """Create and verify a single environment before activating it for all members."""
    wheel, imports = _inputs(extras)
    return str(_change(extras, imports, progress, wheel=wheel))


def _change(
    extras: tuple[str, ...],
    imports: tuple[str, ...],
    progress: Progress,
    *,
    wheel: Path | None = None,
    generation: str | None = None,
) -> Path:
    """Serialize immutable generation creation and restoration for this build."""
    from chemrefine.engines import chemrefine_home

    name = extras[0] if len(extras) == 1 else "combined"
    root = _root(chemrefine_home(), name if len(extras) == 1 else ".combined")
    if root.resolve() != root:
        raise ConfigError("Choose a private engine folder without links.")
    with io.user_write(root):
        portable_files.mkdir_private(root, parents=True, exist_ok=True)
        if not all(portable_files.is_private(p, directory=True) for p in (root, root.parent)):
            raise ConfigError("Choose a private engine folder without links.")
        with portable_files.directory_lock(root, exclusive=True):
            if generation is not None:
                folder = _folder(root, generation, _selections(root.parent))
            else:
                wheel = wheel or _wheel()
                folder = root / secrets.token_hex(12) / name
                portable_files.mkdir_private(folder.parent)
            try:
                if wheel is not None:
                    _prepare(folder, progress)
                    _packages(folder, wheel, extras, progress, dry_run=False)
                progress("Checking dependency versions and engine imports")
                _verify(runtime.env_python(folder), imports, __version__)
                if generation is None:
                    io.write_tree_file(folder / ".ready", __version__, mode=0o600)
            except BaseException:
                if generation is None:
                    shutil.rmtree(folder.parent, ignore_errors=True)
                raise
            # A post-rename interruption must never delete an active generation.
            _publish(root, folder, extras)
    return folder


def manage(action: str, extra: str, generation: str, progress: Progress) -> dict[str, str]:
    """Only flip the active pointer after a successful check. Never delete a generation."""
    from chemrefine.engines import backend_env_python

    runtime.require_execution()
    checks = probes()
    if (
        not runtime.bundled()
        or extra not in checks
        or action not in ("install", "verify", "restore")
    ):
        raise ConfigError("Choose an engine from the installed desktop.")
    if action == "verify":
        progress("Verifying installed libraries")
        _verify(backend_env_python(extra), checks[extra], __version__)
        return {"message": "Dependency and import checks passed."}
    _change(
        (extra,),
        checks[extra],
        progress,
        generation=generation if action == "restore" else None,
    )
    return {
        "message": "Verified and selected for new calculations. Earlier environments were kept."
    }
