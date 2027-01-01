"""Stage a verified QUAC Mac application. Only a normal window close can exchange it."""

from __future__ import annotations

import contextlib
import ctypes
import importlib
import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from chemrefine import io, portable_files
from chemrefine.errors import ChemRefineError, ConfigError

if TYPE_CHECKING:
    from chemrefine.desktop_updates import Desktop, Offer

_APP = "ChemRefine.app"
_IDENTIFIER = "org.quac88.chemrefine"


def _root() -> Path:
    """Refuse translocated, read-only or redirected copies and unrelated installations."""
    runtime = Path(sys.prefix)
    app = runtime.parent.parent.parent
    app = app.parent.resolve() / app.name
    if (
        sys.platform != "darwin"
        or runtime.resolve() != app / "Contents/Resources/python"
        or app.name != _APP
        or "AppTranslocation" in app.parts
        or "Volumes" in app.parts
        or app.stat().st_uid != os.getuid()
        or not os.access(app.parent, os.W_OK)
    ):
        raise ConfigError("Move ChemRefine.app to a writable Applications folder and reopen it.")
    return app


def _run(*args: str) -> bytes:
    """Use fixed system tools without inheriting loader overrides or exposing their output."""
    try:
        result = subprocess.run(  # noqa: S603 - internal argument vectors with absolute system tools
            list(args),
            env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(Path.home())},
            check=True,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=240,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ConfigError("macOS could not prepare this update. Your copy is unchanged.") from exc
    return result.stderr


def _seal(path: Path, app: Desktop, build: str, revision: str) -> str:
    """Validate product, architecture, release, update trust root and the complete Mac seal."""
    if path.resolve() != path or not io.dir_there(path):
        raise ConfigError("Expected a local application bundle.")
    _run("/usr/bin/codesign", "--verify", "--deep", "--strict", str(path))
    info = plistlib.loads((path / "Contents/Info.plist").read_bytes())
    data = json.loads((path / "Contents/Resources/manifest.json").read_bytes())
    if (
        info.get("CFBundleIdentifier") != _IDENTIFIER
        or info.get("CFBundleExecutable") != "ChemRefine"
        or data.get("edition") != app.edition
        or data.get("channel") != app.channel
        or data.get("target") != app.target
        or data.get("desktop_build") != build
        or data.get("revision") != revision
        or data.get("update_public_key") != app.public_key
    ):
        raise ConfigError("The Mac app does not match the verified update.")
    details = _run("/usr/bin/codesign", "-d", "--verbose=4", str(path))
    cdhash = re.search(rb"^CDHash=([a-f0-9]{40,64})$", details, re.MULTILINE)
    if not cdhash:
        raise ConfigError("Missing Mac application seal.")
    return cdhash[1].decode("ascii")


def _quarantine(path: Path, url: str) -> None:
    """Inform macOS that this application came from a web download."""
    foundation = importlib.import_module("Foundation")
    item = foundation.NSURL.fileURLWithPath_(str(path))
    ok, _ = item.setResourceValue_forKey_error_(
        {
            "LSQuarantineType": "LSQuarantineTypeWebDownload",
            "LSQuarantineAgentName": "ChemRefine",
            "LSQuarantineDataURL": foundation.NSURL.URLWithString_(url),
        },
        foundation.NSURLQuarantinePropertiesKey,
        None,
    )
    if not ok:
        raise ConfigError("macOS could not register this download. Use the installer manually.")


def _exchange(current: Path, incoming: Path) -> None:
    """Darwin's same-volume RENAME_SWAP has no intermediate missing-app state."""
    swap = ctypes.CDLL(None, use_errno=True).renamex_np
    swap.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    swap.restype = ctypes.c_int
    if swap(os.fsencode(current), os.fsencode(incoming), 0x00000002) != 0:
        raise ConfigError("macOS refused the replacement. Your installed copy is unchanged.")


@dataclass(frozen=True)
class Prepared:
    """One in-memory approval, including the seals of the original and the exact staged copy."""

    installed: Path
    incoming: Path
    before: str
    after: str
    incoming_inode: int

    def exchange(self, app: Desktop, offer: Offer) -> None:
        """Check both sealed copies again at shutdown and retain the original for rollback."""
        folder = self.incoming.parent
        if (
            self.installed != _root()
            or folder.parent != self.installed.parent
            or not portable_files.is_private(folder, directory=True)
            or self.incoming.stat().st_ino != self.incoming_inode
            or _seal(self.installed, app, app.build, app.revision) != self.before
            or _seal(self.incoming, app, offer.build, offer.revision) != self.after
        ):
            raise ConfigError("The installed or prepared application changed. Check again.")
        _exchange(self.installed, self.incoming)

    def cancel(self) -> None:
        """Discard only our pending copy. Never remove the installed or swapped-out app."""
        folder = self.incoming.parent
        if (
            folder.parent == self.installed.parent
            and folder.name.startswith(".ChemRefine-")
            and folder.resolve() == folder
            and portable_files.is_private(folder, directory=True)
            and io.dir_there(self.incoming)
            and self.incoming.resolve() == self.incoming
            and self.incoming.stat().st_ino == self.incoming_inode
        ):
            _discard(folder)


def _discard(folder: Path) -> None:
    """Make read-only directories in an abandoned copy removable, without following links."""
    with io.user_write(folder):
        for root, _, _ in os.walk(folder, followlinks=False):
            Path(root).chmod(0o700)
        shutil.rmtree(folder)


def prepare(app: Desktop, offer: Offer, image: Path) -> Prepared:
    """Copy only the signed image's named bundle to a private sibling on the same volume."""
    installed = _root()
    before = _seal(installed, app, app.build, app.revision)
    with io.user_write(installed.parent):
        folder = Path(tempfile.mkdtemp(prefix=".ChemRefine-", dir=installed.parent))
        incoming = folder / _APP
        try:
            # Never recursively clean a directory containing a mounted image.
            mount = Path(tempfile.mkdtemp(prefix="ChemRefine-mount-")).resolve()
            try:
                _run(
                    "/usr/bin/hdiutil",
                    "attach",
                    "-quiet",
                    "-readonly",
                    "-nobrowse",
                    "-noautoopen",
                    "-mountpoint",
                    str(mount),
                    str(image),
                )
                try:
                    source = mount / _APP
                    after = _seal(source, app, offer.build, offer.revision)
                    _run("/usr/bin/ditto", str(source), str(incoming))
                finally:
                    _run("/usr/bin/hdiutil", "detach", str(mount))
            finally:
                with contextlib.suppress(OSError):
                    mount.rmdir()
            _quarantine(incoming, offer.url(app))
            if _seal(incoming, app, offer.build, offer.revision) != after:
                raise ConfigError("The installed copy would differ from the disk image.")
            return Prepared(installed, incoming, before, after, incoming.stat().st_ino)
        except BaseException:
            with contextlib.suppress(OSError, ChemRefineError):
                _discard(folder)
            raise
