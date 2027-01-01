"""Place a user-selected license in one linked, local desktop installation."""

from __future__ import annotations

import os
import re
import secrets
import stat
import sys
from contextlib import ExitStack
from pathlib import Path

from chemrefine import compute, engine_programs, io, portable_files
from chemrefine.errors import ConfigError, WriteRefusedError
from chemrefine.gui import program_links, program_picker

_TARGET = "Choose a linked program installed on this computer by ChemRefine."
_SOURCE = "Choose the original license file you own. Check its name and permissions."
_EXISTING = "This installation already has a license file. It was left unchanged."
_LIMIT = 1024 * 1024


def _open(stack: ExitStack, name: str, parent: int | None, *, folder: bool = True) -> int:
    """Pin a single component, including every ancestor. Never follow a link or block on a FIFO."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | (os.O_DIRECTORY if folder else os.O_NONBLOCK)
    with io.user_write(Path(name)):
        fd = os.open(name, flags, dir_fd=parent)
    stack.callback(os.close, fd)
    return fd


def _directory(stack: ExitStack, path: Path) -> int:
    """Walk down from the filesystem root using only open directory descriptors."""
    parent = _open(stack, path.anchor, None)
    for part in path.parts[1:]:
        parent = _open(stack, part, parent)
    return parent


def _installation(
    stack: ExitStack, home: Path, root: Path, program: str, aux: str, filename: str
) -> tuple[int, ...]:
    """Bind the managed folder, wrapper and data directory across the native dialog."""
    base = _open(stack, root.parent.name, _directory(stack, home))
    install = _open(stack, root.name, base)
    binaries = _open(stack, "bin", install)
    wrapper = _open(stack, program, binaries, folder=False)
    data = _open(stack, aux, install)
    licenses = _open(stack, "license", data)
    if (
        not portable_files.is_private(base, directory=True)
        or not all(
            portable_files.is_private(fd, directory=True, relaxed=True)
            for fd in (install, binaries, data, licenses)
        )
        or not portable_files.is_private(wrapper, relaxed=True)
        or not os.fstat(wrapper).st_mode & stat.S_IXUSR
    ):
        raise ConfigError(_TARGET)
    try:
        os.stat(filename, dir_fd=licenses, follow_symlinks=False)
    except FileNotFoundError:
        return base, install, binaries, wrapper, data, licenses
    raise ConfigError(_EXISTING)


def _read(selected: str, filename: str) -> bytes:
    """Read only the bounded, owner-controlled regular file selected in the native window."""
    if not engine_programs.valid_path(selected, local=True) or Path(selected).name != filename:
        raise ConfigError(_SOURCE)
    with ExitStack() as stack:
        parent = _directory(stack, Path(selected).parent)
        before = os.stat(filename, dir_fd=parent, follow_symlinks=False)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_mode & 0o7111
            or not 0 < before.st_size <= _LIMIT
        ):
            raise ConfigError(_SOURCE)
        fd = _open(stack, filename, parent, folder=False)
        if not portable_files.is_private(fd, relaxed=True) or not os.path.samestat(
            before, os.fstat(fd)
        ):
            raise ConfigError(_SOURCE)
        with os.fdopen(fd, "rb", closefd=False) as source:
            data = source.read(_LIMIT + 1)
        current = os.stat(filename, dir_fd=parent, follow_symlinks=False)
        if (
            len(data) != before.st_size
            or before.st_ctime_ns != current.st_ctime_ns
            or not os.path.samestat(before, current)
        ):
            raise ConfigError(_SOURCE)
        return data


def _publish(folder: int, path: Path, data: bytes) -> None:
    """Complete and flush a private copy before atomic publication without replacement."""
    flags = os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY
    stage = ".license-" + secrets.token_hex(16)
    with io.user_write(path):
        fd = os.open(stage, flags, 0o600, dir_fd=folder)
        try:
            portable_files.set_private(fd)
            with os.fdopen(fd, "wb", closefd=False) as out:
                out.write(data)
                out.flush()
                os.fsync(fd)
            if not portable_files.is_private(fd) or not os.path.samestat(
                os.fstat(fd), os.stat(stage, dir_fd=folder, follow_symlinks=False)
            ):
                raise ConfigError(_TARGET)
            try:
                os.link(
                    stage, path.name, src_dir_fd=folder, dst_dir_fd=folder, follow_symlinks=False
                )
            except FileExistsError:
                raise ConfigError(_EXISTING) from None
        finally:
            try:
                if os.path.samestat(
                    os.fstat(fd), os.stat(stage, dir_fd=folder, follow_symlinks=False)
                ):
                    os.unlink(stage, dir_fd=folder)
            finally:
                os.close(fd)


def place(
    target: compute.Target, program: str, guide: dict[str, str], expected: dict[str, str]
) -> bool:
    """After user confirmation, copy a native selection. Never return the file or its contents."""
    if (
        sys.platform not in ("darwin", "linux")
        or target.kind != "local"
        or target.name != "here"
        or target.host is not None
        or guide.get("license_name") != f"{program}.license.dat"
    ):
        raise ConfigError(_TARGET)
    fields = {
        field["kind"]: field["name"]
        for field in engine_programs.override_fields()
        if field["program"] == program
    }
    if fields.keys() != {"executable", "root", "auxiliary"} or not isinstance(expected, dict):
        raise ConfigError(_TARGET)
    filename = guide["license_name"]
    aux = fields["auxiliary"]
    try:
        home = Path.home().resolve(strict=True)
        root = Path(expected.get(fields["root"], ""))
        paths = {
            program: str(root / "bin" / program),
            fields["root"]: str(root),
            aux: str(root / aux),
        }
        if (
            root.parent != home / "ChemRefine-Programs"
            or not re.fullmatch(re.escape(program) + "-[0-9a-f]{24}", root.name)
            or expected != paths
            or program_links.links(target).get(program) != paths
        ):
            raise ConfigError(_TARGET)
        with ExitStack() as stack:
            original = _installation(stack, home, root, program, aux, filename)
            selection = program_picker.pick("license")
            if selection is None:
                raise ConfigError("Use the desktop app's native file picker to select a license.")
            if not selection:
                return False
            data = _read(selection, filename)
            # Saved links use the same lock. Do not hold it while a user is choosing a file.
            with io.readonly_fd(compute.config_directory() / "compute.lock") as lock:
                portable_files.lock(lock, exclusive=False, blocking=False)
                if program_links.links(target).get(program) != paths:
                    raise ConfigError(_TARGET)
                current = _installation(stack, home, root, program, aux, filename)
                for left, right in zip(original, current, strict=True):
                    if not os.path.samestat(os.fstat(left), os.fstat(right)):
                        raise ConfigError(_TARGET)
                _publish(current[-1], root / aux / "license" / filename, data)
        return True
    except (OSError, WriteRefusedError, RuntimeError, TypeError):
        raise ConfigError(
            "Could not copy the license. Check the selected file, installation and permissions."
        ) from None
