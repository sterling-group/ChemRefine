"""Prepare local vendor installers for review. This module never launches one."""

from __future__ import annotations

import ctypes
import hashlib
import http.client
import os
import platform
import re
import ssl
import stat
import sys
import time
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

from chemrefine import io, portable_files
from chemrefine.errors import ConfigError, WriteRefusedError

_BOOTSTRAP_LIMIT = 2 * 1024**2
_ARCHIVE_LIMIT = 8 * 1024**3
_BLOCK = 1024**2
_CHANGED = "The reviewed installer changed. Select and review the installer again."
_PRIVATE = "Choose an original download in a folder you own. Avoid links or shared write access."
_PROTECTION = "Could not preserve the download's macOS protections. Select the original file."
_FAIL = "Could not prepare a private installer. Check file permissions and available disk space."


def _registered(guide: dict[str, str]) -> bool:
    """Restrict the endpoint, filename policy and digest to shipped engine declarations."""
    from chemrefine.engines.api import ENGINES

    return any(guide in getattr(cls, "desktop_setup", {}).values() for cls in ENGINES.values())


def _bootstrap(guide: dict[str, str]) -> bytes:
    """Fetch one pinned script from its declared HTTPS endpoint, with no redirects."""
    from certifi import where

    url = re.fullmatch(r"https://([a-z0-9.-]+)/([a-zA-Z0-9_-]+\.sh)", guide["download"])
    if (
        not url
        or url[2] != guide["installer"]
        or not re.fullmatch(guide["pattern"], url[2])
        or not re.fullmatch("[0-9a-f]{64}", guide.get("sha256", ""))
    ):
        raise ConfigError("Check the vendor download information in this desktop build.")
    try:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.load_verify_locations(cafile=where())
        deadline = time.monotonic() + 30
        data = bytearray()
        with closing(http.client.HTTPSConnection(url[1], timeout=10, context=context)) as conn:
            conn.request("GET", "/" + url[2], headers={"Accept-Encoding": "identity"})
            with closing(conn.getresponse()) as response:
                if response.status != 200:
                    raise ConfigError("The vendor did not return the requested installer.")
                while True:
                    chunk = response.read1(65536)
                    if time.monotonic() >= deadline:
                        raise TimeoutError
                    if not chunk:
                        break
                    if len(data) + len(chunk) > _BOOTSTRAP_LIMIT:
                        raise ConfigError("The vendor installer exceeds the expected size.")
                    data.extend(chunk)
    except (OSError, http.client.HTTPException):
        raise ConfigError(
            "Could not download the installer. Check your secure connection."
        ) from None
    if not data or hashlib.sha256(data).hexdigest() != guide["sha256"]:
        raise ConfigError("The vendor download does not match the reviewed checksum. Update Tools.")
    return bytes(data)


def _compatible(name: str) -> bool:
    """Require unambiguous platform and CPU labels in the vendor archive filename."""
    os_names = {
        "linux": "linux",
        "mac": "darwin",
        "macos": "darwin",
        "macosx": "darwin",
        "darwin": "darwin",
        "osx": "darwin",
        "windows": "windows",
        "win64": "windows",
    }
    cpu_names = {
        "x86_64": "x86",
        "x86-64": "x86",
        "amd64": "x86",
        "x64": "x86",
        "intel": "x86",
        "intel64": "x86",
        "arm64": "arm",
        "aarch64": "arm",
        "apple": "arm",
        "applesilicon": "arm",
    }

    def labels(options: dict[str, str]) -> set[str]:
        pattern = r"(?<![a-z0-9])(" + "|".join(options) + r")(?![a-z0-9])"
        return {options[tag] for tag in re.findall(pattern, name.lower())}

    return labels(os_names) == {sys.platform} and labels(cpu_names) == {
        cpu_names.get(platform.machine().lower(), "unsupported")
    }


def _mac_protection(fd: int, copy_to: int | None = None) -> bytes:
    """Copy Darwin extended attributes by descriptor and fingerprint quarantine explicitly.

    Python's portable stat copy cannot guarantee that a macOS quarantine attribute
    survives. Use the OS copy operation and fail closed on any error except ENOATTR.
    """
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        read = lib.fgetxattr
        read.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_int,
        ]
        read.restype = ctypes.c_ssize_t
        buf = ctypes.create_string_buffer(65536)
        n = read(fd, b"com.apple.quarantine", buf, len(buf), 0, 0)
        if n < 0 and ctypes.get_errno() != 93:  # Darwin ENOATTR
            raise ConfigError(_PROTECTION)
        mark = b"" if n < 0 else hashlib.sha256(buf.raw[:n]).digest()
        if copy_to is not None:
            copy = lib.fcopyfile
            copy.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
            copy.restype = ctypes.c_int
            # COPYFILE_XATTR copies all extended attributes without copying permissions.
            if copy(fd, copy_to, None, 1 << 2) or _mac_protection(copy_to) != mark:
                raise ConfigError(_PROTECTION)
        return mark
    except (AttributeError, OSError, ctypes.ArgumentError):
        raise ConfigError(_PROTECTION) from None


def _stamp(info: os.stat_result) -> tuple[int, ...]:
    """Bind approval to a specific inode, its content and its last metadata change."""
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _private(work: Path) -> bool:
    """Check the new temporary directory and every resolved path component."""
    return (
        work.resolve(strict=True) == work
        and portable_files.is_private(work, directory=True)
        and stat.S_IMODE(work.stat().st_mode) == 0o700
    )


def _stream(source: BinaryIO, size: int, target: BinaryIO | None = None) -> str:
    """Hash exactly the reviewed byte count. Copy in bounded chunks when staging."""
    digest = hashlib.sha256()
    while chunk := source.read(min(_BLOCK, size + 1)):
        size -= len(chunk)
        if size < 0:
            raise ConfigError(_CHANGED)
        digest.update(chunk)
        if target is not None:
            target.write(chunk)
    if size:
        raise ConfigError(_CHANGED)
    return digest.hexdigest()


def _archive(path: Path, target: BinaryIO) -> tuple[str, bytes]:
    """Stage the selected self-extracting archive without touching its permissions."""
    if (
        path.resolve(strict=True) != path
        or not portable_files.is_private(path.parent, directory=True, relaxed=True)
        or not portable_files.is_private(path, relaxed=True)
    ):
        raise ConfigError(_PRIVATE)
    with io.readonly_fd(path) as fd, os.fdopen(fd, "rb", closefd=False) as source:
        info = os.fstat(fd)
        if (
            not portable_files.is_private(fd, relaxed=True)
            or info.st_mode & 0o7000
            or not 0 < info.st_size <= _ARCHIVE_LIMIT
        ):
            raise ConfigError(_PRIVATE)
        header = source.read(65536)
        if not re.match(
            rb"#![ \t]*(?:/bin/|/usr/bin/env )(?:ba)?sh[ \t]*\n", header
        ) or not re.search(rb"(?im)^#[^\n]{0,160}\bmakeself\b", header):
            raise ConfigError("Choose the original self-extracting vendor installer.")
        source.seek(0)
        digest = _stream(source, info.st_size, target)
        target.flush()
        mark = _mac_protection(fd, target.fileno()) if sys.platform == "darwin" else b""
        if _stamp(path.lstat()) != _stamp(info):
            raise ConfigError(_CHANGED)
        return digest, mark


@dataclass(frozen=True)
class Artifact:
    """One private staged copy used by the desktop vendor installer review."""

    path: Path
    filename: str
    digest: str
    size: int
    _identity: tuple[int, ...] = field(repr=False)
    _quarantine: bytes = field(repr=False)

    def verify(self) -> None:
        """Recheck the complete reviewed file immediately before the desktop launches it."""
        try:
            if not _private(self.path.parent) or self.path.name != self.filename:
                raise ConfigError(_CHANGED)
            with io.readonly_fd(self.path) as fd, os.fdopen(fd, "rb", closefd=False) as stream:
                info = os.fstat(fd)
                if (
                    not portable_files.is_private(fd)
                    or stat.S_IMODE(info.st_mode) != 0o700
                    or _stamp(info) != self._identity
                    or _stream(stream, self.size) != self.digest
                    or (sys.platform == "darwin" and _mac_protection(fd) != self._quarantine)
                    or _stamp(self.path.lstat()) != self._identity
                ):
                    raise ConfigError(_CHANGED)
        except (OSError, RuntimeError, ValueError):
            raise ConfigError(_CHANGED) from None


def prepare(guide: dict[str, str], selected: Path | None, work: Path) -> Artifact:
    """Stage a pinned download or a native-picker selection for local desktop review.

    The caller supplies an empty private directory and owns its cleanup. A digest
    identifies a chosen archive for review but does not authenticate its publisher.
    """
    if sys.platform not in ("darwin", "linux") or not _registered(guide):
        raise ConfigError("Choose a supported installer on this computer.")
    try:
        if not _private(work) or io.entries(work):
            raise ConfigError(_FAIL)
        if selected is None:
            if "download" not in guide:
                raise ConfigError("Select the vendor installer using the desktop file chooser.")
            body = _bootstrap(guide)
            path = work / guide["installer"]
        else:
            if (
                "download" in guide
                or not re.fullmatch(guide["pattern"], selected.name, flags=re.ASCII)
                or selected.suffix.lower() != ".run"
                or not _compatible(selected.name)
            ):
                raise ConfigError(
                    "Choose the vendor build for this operating system and processor."
                )
            path = work / selected.name
        with io.user_write(path):
            fd = portable_files.open_private(path, exclusive=True)
            try:
                with os.fdopen(fd, "wb") as stream:
                    if selected is None:
                        stream.write(body)
                        digest = guide["sha256"]
                        mark = _mac_protection(fd) if sys.platform == "darwin" else b""
                    else:
                        digest, mark = _archive(selected, stream)
                    stream.flush()
                    os.fchmod(fd, 0o700)
                    info = os.fstat(fd)
            except BaseException:
                path.unlink(missing_ok=True)
                raise
        return Artifact(path, path.name, digest, info.st_size, _stamp(info), mark)
    except (OSError, RuntimeError, ValueError, WriteRefusedError, ImportError, re.error):
        raise ConfigError(_FAIL) from None
