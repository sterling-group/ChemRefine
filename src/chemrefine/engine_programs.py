"""Read-only desktop discovery of separately installed scientific executables."""

from __future__ import annotations

import json
import os
import secrets
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any

from chemrefine import compute, remote, runtime, worker_setup
from chemrefine.config import reject_shell_unsafe
from chemrefine.errors import ConfigError

_LIMIT = 65536
_INVALID = "Could not verify the program lookup response. Check the selected computer."

# The local and remote interpreters run the same fixed, standard-library-only
# lookup. No path is embedded in shell text, evaluated, sourced or executed.
_LOOKUP = """
import json, os, sys
from pathlib import Path

token, specs, overrides, folders = json.load(sys.stdin.buffer)


def executable(path):
    return path.is_absolute() and path.is_file() and os.access(path, os.X_OK)


def readable(path):
    return path.is_absolute() and path.is_dir() and os.access(path, os.R_OK | os.X_OK)


def locations(program):
    # Only test named paths under system and application folders. A bounded,
    # nonrecursive home search also finds versioned, unpacked distributions.
    home = Path.home()
    names = folders[program]
    for parent in (home, home / "Library", home / "software", home / "Applications",
                   Path("/Applications"), Path("/opt"), Path("/usr/local")):
        for name in names:
            yield parent / name
    prefixes = tuple(name.casefold() for name in names)
    for parent in (home, home / "software"):
        try:
            if parent.is_symlink() or parent.stat().st_uid != os.getuid():
                continue
            if parent.stat().st_mode & 0o022:
                continue
            with os.scandir(parent) as entries:
                for count, entry in enumerate(entries):
                    if count >= 512:
                        raise OverflowError
                    if entry.name.casefold().startswith(prefixes) and not entry.is_symlink():
                        yield parent / entry.name
        except OSError:
            continue


def in_folder(folder, program):
    return (folder / program, folder / "bin" / program)


def locate(program, helpers, directories):
    chosen = overrides.get(program)
    root = aux = ""
    if directories:
        base, data = directories
        root = overrides.get(base) or (not chosen and os.getenv(base.upper()))
        aux = overrides.get(data) or (
            not chosen and not overrides.get(base) and os.getenv(data.upper())
        )
        if root and not readable(Path(root)):
            return ["", "root"]
    if chosen:
        path = Path(chosen)
        groups = [in_folder(path, program) if path.is_dir() else [path]]
    elif root:
        groups = [[Path(root) / "bin" / program]]
    else:
        groups = [
            (Path(entry) / program for entry in os.get_exec_path() if entry),
            (path for folder in locations(program) for path in in_folder(folder, program)),
        ]
    failure = ["", "missing"]
    for group in groups:
        match = None
        for count, path in enumerate(group):
            if count >= 256:
                raise OverflowError
            if not executable(path):
                continue
            if helpers and not all(executable(path.resolve().parent / item) for item in helpers):
                failure = [str(path), "helper"]
                continue
            paths = {program: str(path)}
            if directories:
                install = Path(root) if root else None
                if not install and path.parent.name == "bin":
                    inferred = path.parent.parent
                    if (inferred / data).is_dir():
                        install = inferred
                if install:
                    paths[base] = str(install)
                if aux or install:
                    directory = Path(aux) if aux else install / data
                    if not readable(directory):
                        failure = [str(path), "auxiliary"]
                        continue
                    if data in overrides or (install and directory == install / data):
                        paths[data] = str(directory)
                    elif install:
                        # Nonstandard environment data needs explicit confirmation.
                        failure = [str(path), "auxiliary"]
                        continue
            if match:
                if not path.samefile(match[0]):
                    return ["", "ambiguous"]
            else:
                match = [str(path), "found", paths]
        if match:
            return match
    return failure


result = {}
for key, spec in specs.items():
    try:
        result[key] = locate(key, *spec)
    except (OSError, OverflowError, RuntimeError):
        result[key] = ["", "limited"]
print(token + " " + json.dumps(result, separators=(",", ":")))
"""

_Specs = dict[str, tuple[tuple[str, ...], tuple[str, ...]]]


def _programs() -> tuple[_Specs, dict[str, tuple[str, ...]]]:
    """Build the probe from declarations owned by each installed engine."""
    from chemrefine.engines.api import ENGINES, get_engine

    specs: _Specs = {}
    folders = {}
    for key in sorted(ENGINES):
        engine = get_engine(key)
        roots = getattr(engine, "desktop_directories", {})
        for name, helpers in getattr(engine, "desktop_programs", {}).items():
            specs[name] = helpers, roots.get(name, ())
            folders[name] = getattr(engine, "desktop_folders", {}).get(name, (name,))
    return specs, folders


def override_fields() -> list[dict[str, str]]:
    """Describe the optional executable fields to display in desktop Tools."""
    specs, _ = _programs()
    return [
        {"program": program, "name": key, "kind": kind}
        for program, (_, extra) in sorted(specs.items())
        for key, kind in zip((program, *extra), ("executable", "root", "auxiliary"), strict=False)
    ]


def valid_path(path: str, local: bool) -> bool:
    """Keep paths usable under the same execution rules as the Builder."""
    if not isinstance(path, str) or len(path) > 4096 or not path.isprintable():
        return False
    parsed = Path(path) if local else PurePosixPath(path)
    if not parsed.is_absolute() or ".." in parsed.parts:
        return False
    try:
        reject_shell_unsafe(path, what="program path", fix="use a plain absolute path")
    except ValueError:
        return False
    return True


def _query(command: list[str], env: dict[str, str], data: bytes) -> bytes:
    """Limit the output and execution time even if a login prints a banner."""
    try:
        with (
            subprocess.Popen(  # noqa: S603 - fixed lookup, strict saved host, data only on stdin
                command,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            ) as proc,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):

            def exchange() -> bytes:
                if proc.stdin is None or proc.stdout is None:
                    raise OSError
                with proc.stdin:
                    proc.stdin.write(data)
                return proc.stdout.read(_LIMIT + 1)

            try:
                output = pool.submit(exchange).result(timeout=45)
                if len(output) > _LIMIT or proc.wait(timeout=5):
                    raise ConfigError(_INVALID)
            finally:
                if proc.poll() is None:
                    proc.kill()
    except (OSError, subprocess.TimeoutExpired):
        raise ConfigError("Program lookup failed. Check the connection and Python.") from None
    return output


def _matches(
    name: str, file: str, roots: tuple[str, ...], paths: dict[str, str], local: bool
) -> bool:
    """An explicit path may identify a file, a folder, or the folder above bin."""
    if not valid_path(file, local):
        return False
    parse = Path if local else PurePosixPath
    path = parse(file)
    if name in paths:
        selected = parse(paths[name])
        return path in (selected, selected / name, selected / "bin" / name)
    if roots and roots[0] in paths:
        return path == parse(paths[roots[0]]) / "bin" / name
    return path.name == name


def _validated_paths(
    name: str,
    file: str,
    extra: Any,
    roots: tuple[str, ...],
    paths: dict[str, str],
    local: bool,
) -> dict[str, str]:
    """Accept only this program's checked paths, anchored to the user or discovered file."""
    if (
        not isinstance(extra, dict)
        or extra.get(name) != file
        or not extra.keys() <= {name, *roots}
        or not all(valid_path(value, local) for value in extra.values())
    ):
        raise ConfigError(_INVALID)
    if roots:
        base, aux = roots
        parse = Path if local else PurePosixPath
        if any(
            key in paths and (key not in extra or parse(extra[key]) != parse(paths[key]))
            for key in roots
        ):
            raise ConfigError(_INVALID)
        if base in extra:
            root = parse(extra[base])
            if base not in paths and parse(file) != root / "bin" / name:
                raise ConfigError(_INVALID)
            if aux not in extra or (aux not in paths and parse(extra[aux]) != root / aux):
                raise ConfigError(_INVALID)
        elif aux in extra and aux not in paths:
            raise ConfigError(_INVALID)
    return dict(extra)


def _rows(
    raw: bytes, token: str, specs: _Specs, paths: dict[str, str], local: bool
) -> list[dict[str, Any]]:
    """Use local labels and a bounded response, never remote error or terminal text."""
    matches = [row for row in raw.splitlines() if row.startswith(token.encode() + b" ")]
    if len(matches) != 1:
        raise ConfigError(_INVALID)
    data = compute.decode_object(matches[0].split(b" ", 1)[1])
    if data.keys() != specs.keys():
        raise ConfigError(_INVALID)
    rows = []
    for name, (helpers, roots) in sorted(specs.items()):
        item = data[name]
        if not isinstance(item, list) or len(item) not in (2, 3):
            raise ConfigError(_INVALID)
        file, code = item[:2]
        notes = {
            "found": f"Found. Use executables.{name} in Builder. License not checked.",
            "missing": "Choose the installation folder or the executable.",
            "ambiguous": "Multiple installations found. Choose a specific folder or executable.",
            "limited": "Could not finish the search. Choose a specific folder or executable.",
        }
        if helpers:
            notes["helper"] = "Check for " + ", ".join(helpers) + " beside this executable."
        if roots:
            notes["found"] = (
                f"Found. Builder can use executables.{name} for the wrapper, "
                f"executables.{roots[0]} for the root and executables.{roots[1]} "
                "for auxiliary data. License not checked."
            )
            notes["root"] = f"Check the installation directory in executables.{roots[0]}."
            notes["auxiliary"] = f"Check the auxiliary directory in executables.{roots[1]}."
        if (
            not isinstance(code, str)
            or code not in notes
            or not isinstance(file, str)
            or (code in ("root", "missing", "ambiguous", "limited")) != (file == "")
            or (file and not _matches(name, file, roots, paths, local))
            or (len(item) == 3 and code != "found")
        ):
            raise ConfigError(_INVALID)
        row: dict[str, Any] = {
            "name": name,
            "path": file,
            "available": code == "found",
            "note": notes[code],
        }
        if code == "found":
            row["paths"] = (
                _validated_paths(name, file, item[2], roots, paths, local)
                if len(item) == 3
                else {name: file}
            )
        rows.append(row)
    return rows


def inspect_programs(name: str, host: str, overrides: dict[str, str]) -> list[dict[str, Any]]:
    """Check executable paths on this computer or a saved SSH/Slurm target without running them."""
    local = name in ("local", "here") and host == ""
    fields = override_fields()
    allowed = {field["name"] for field in fields}
    if not isinstance(overrides, dict) or not overrides.keys() <= allowed:
        raise ConfigError("Choose only registered external program paths.")
    paths = {k: v for k, v in overrides.items() if v != ""}
    if any(not valid_path(v, local) for v in paths.values()):
        raise ConfigError("Supply plain absolute paths on the selected computer.")
    specs, folders = _programs()
    token = secrets.token_hex(16)
    data = json.dumps([token, specs, paths, folders]).encode()
    if len(data) > _LIMIT:
        raise ConfigError("The external program selection is too large.")
    if local:
        command = [runtime.python(), "-I", "-B", "-S", "-c", _LOOKUP]
        keys = {
            "PATH",
            "HOME",
            "SystemRoot",
            *(key.upper() for _, roots in specs.values() for key in roots),
        }
        env = {k: v for k, v in os.environ.items() if k in keys}
    else:
        target = compute.get_target(name)
        if not host or target.host != host or target.kind not in ("ssh", "cluster", "cloud"):
            raise ConfigError("Choose the saved host again before checking programs.")
        command = remote.ssh_command(
            host, worker_setup.probe_command(target.kind == "cluster", _LOOKUP)
        )
        env = remote.ssh_environment()
    return _rows(_query(command, env, data), token, specs, paths, local)
