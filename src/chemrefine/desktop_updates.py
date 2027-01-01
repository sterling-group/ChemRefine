"""QUAC release checks and verified, user-approved installation handoffs."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import ssl
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

from packaging.version import Version
from pydantic import Field

from chemrefine import compute, io, paths, portable_files
from chemrefine import remote_wire as wire
from chemrefine.errors import ConfigError

if TYPE_CHECKING:
    from chemrefine.desktop_macos import Prepared

Channel = Literal["stable", "beta", "nightly", "preview"]
Edition = Literal["main", "python"]
Target = Literal["macos-arm64", "macos-x86_64", "windows-x86_64", "linux-x86_64"]
_BUILD = r"[0-9]+\.[0-9]+\.[0-9]+(?:(?:\.dev|a|b|rc|\.post)[0-9]+)?(?:-r[0-9]+)?"
_REPO = "quac88/ChemRefine"
_RELEASES = f"https://api.github.com/repos/{_REPO}/releases?per_page=50"
_CDN = {"release-assets.githubusercontent.com", "objects.githubusercontent.com"}
Progress = Callable[[str], None]


class Desktop(wire.Record):
    """Select exactly one update identity from the installed package."""

    edition: Edition
    target: Target
    build: str = Field(pattern="^" + _BUILD + "$", max_length=48)
    revision: str = Field(pattern="^[a-f0-9]{40}$")
    channel: Channel = "preview"
    public_key: wire.Digest | None = None
    portable: bool = False
    check_daily: bool = False


class Artifact(wire.Record):
    """Bounded metadata. All download URLs are constructed from known release paths."""

    size: int = Field(ge=1, le=1536 * 1024 * 1024)
    sha256: wire.Digest


class Offer(wire.Record):
    """The application keeps the verified release identity outside the renderer."""

    build: str = Field(pattern="^" + _BUILD + "$", max_length=48)
    revision: str = Field(pattern="^[a-f0-9]{40}$")
    channel: Channel
    artifact: Artifact
    proof: str = ""
    signature: str = ""

    def tag(self, app: Desktop) -> str:
        """Published previews and signed builds use distinct revision tags."""
        middle = "" if self.channel == "preview" else self.channel + "-"
        return f"desktop-{app.edition}-{middle}{self.revision[:12]}"

    def filename(self, app: Desktop) -> str:
        """Choose the installed processor, operating system and product line."""
        ext = {
            "macos-arm64": "dmg",
            "macos-x86_64": "dmg",
            "windows-x86_64": "exe",
            "linux-x86_64": "tar.gz" if app.portable else "deb",
        }[app.target]
        return f"ChemRefine-{self.build}-{app.edition}-{app.target}.{ext}"

    def url(self, app: Desktop) -> str:
        """No path, repository or origin is ever taken from an HTTP request body."""
        return f"https://github.com/{_REPO}/releases/download/{self.tag(app)}/{self.filename(app)}"


class Preferences(wire.Record):
    """A background check never authorizes installation."""

    channel: Channel
    mode: Literal["manual", "notify", "download"] = "manual"
    checked: int = Field(default=0, ge=0)
    revision: str = Field(default="", pattern="^([0-9a-f]{40})?$")
    offers: list[Offer] = Field(default_factory=list, max_length=3)


def identity() -> Desktop:
    """Keep production trust anchored in the shipped application, never a downloaded key."""
    try:
        raw = compute.decode_object((Path(sys.prefix).parent / "manifest.json").read_bytes())
        return Desktop(
            edition=raw["edition"],
            target=raw["target"],
            build=raw["desktop_build"],
            revision=raw["revision"],
            channel=raw.get("channel", "preview"),
            public_key=raw.get("update_public_key"),
            check_daily=raw.get("check_daily", False),
            portable=raw["target"] == "linux-x86_64"
            and Path(sys.prefix).parent.parent != Path("/opt"),
        )
    except (OSError, KeyError, ValueError, ConfigError):
        raise ConfigError(
            "Open an installed ChemRefine Desktop build to check for updates."
        ) from None


def _home(app: Desktop) -> Path:
    """Per-platform update cache survives app replacement and contains no secrets."""
    return (
        paths.data_home()
        / "desktop-updates"
        / app.edition
        / app.target
        / ("portable" if app.portable else "installed")
        / ("preview" if app.channel == "preview" else "signed")
    )


def _private(folder: Path) -> None:
    """Never open a package from a shared or redirected cache directory."""
    portable_files.mkdir_private(folder, parents=True, exist_ok=True)
    if folder.resolve() != folder or not portable_files.is_private(folder, directory=True):
        raise ConfigError("Use a private local update directory without links.")


def settings(app: Desktop) -> Preferences:
    """Honor saved preferences, including explicit manual-only choices on earlier builds."""
    path = _home(app) / "preferences.json"
    if io.absent(path):
        return Preferences(channel=app.channel, mode="notify" if app.check_daily else "manual")
    prefs = wire.load(path, Preferences)
    if (prefs.revision and prefs.revision != app.revision) or (
        app.channel == "preview" and app.public_key and any(not r.signature for r in prefs.offers)
    ):
        return Preferences(channel=prefs.channel, mode=prefs.mode)
    for offer in prefs.offers:
        _trusted(app, offer)
    return prefs


def configure(app: Desktop, prefs: Preferences) -> None:
    """A production build cannot silently switch to unsigned previews or vice versa."""
    if (prefs.channel == "preview") != (app.channel == "preview"):
        raise ConfigError("Preview and signed releases use separate update channels.")
    root = _home(app)
    with io.user_write(root):
        _private(root)
        wire.save(root / "preferences.json", prefs)


class _Attempt(wire.Record):
    """Remember a failed handoff for the original revision only."""

    current: str = Field(pattern="^[0-9a-f]{40}$")
    build: str = Field(pattern="^" + _BUILD + "$", max_length=48)


def record_failure(app: Desktop, offer: Offer) -> None:
    """Record a failed exchange without storing a local path or process error."""
    root = _home(app)
    with io.user_write(root):
        _private(root)
        wire.save(root / "attempt.json", _Attempt(current=app.revision, build=offer.build))


def last_failure(app: Desktop) -> str:
    """Warn on the next launch if the application could not install on quit."""
    note = _home(app) / "attempt.json"
    if io.absent(note):
        return ""
    attempt = wire.load(note, _Attempt)
    return attempt.build if attempt.current == app.revision else ""


@contextmanager
def _response(url: str) -> Iterator[http.client.HTTPResponse]:
    """Only allow the GitHub releases API, the fork and the two asset redirect hosts."""
    from certifi import where

    context = ssl.create_default_context()
    context.load_verify_locations(cafile=where())
    for _ in range(4):
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.netloc not in {"api.github.com", "github.com", *_CDN}:
            raise ConfigError("Unexpected desktop update download host.")
        conn = http.client.HTTPSConnection(parts.netloc, timeout=60, context=context)
        try:
            path = parts.path + ("?" + parts.query if parts.query else "")
            conn.request(
                "GET",
                path,
                headers={
                    "User-Agent": "ChemRefine-Desktop",
                    "Accept": "application/octet-stream"
                    if parts.netloc != "api.github.com"
                    else "application/vnd.github+json",
                },
            )
            response = conn.getresponse()
            if response.status in (301, 302, 303, 307, 308):
                url = response.getheader("Location") or ""
                if urlsplit(url).netloc not in _CDN:
                    raise ConfigError("Unexpected desktop update redirect.")
                continue
            if response.status != 200:
                raise ConfigError(
                    "Release service unavailable. Check the network or try again later."
                )
            yield response
            return
        finally:
            conn.close()
    raise ConfigError("Too many redirects fetching a desktop update.")


def _read(url: str, limit: int) -> bytes:
    """Apply a limit even for chunked transfer encoding."""
    with _response(url) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ConfigError("Update metadata exceeds its allowed size.")
    return data


def _trusted(app: Desktop, offer: Offer) -> None:
    """Authenticate signed packages before staging and again before opening, including rollback."""
    if app.channel == offer.channel == "preview" and not app.public_key:
        return  # Legacy preview builds can only reveal files, never install them.
    if not app.public_key or (offer.channel == "preview") != (app.channel == "preview"):
        raise ConfigError("Missing trusted update key or incompatible channel.")
    from nacl.exceptions import BadSignatureError
    from nacl.signing import VerifyKey

    payload = offer.proof.encode("utf-8")
    try:
        VerifyKey(bytes.fromhex(app.public_key)).verify(payload, bytes.fromhex(offer.signature))
    except (BadSignatureError, ValueError):
        raise ConfigError("Desktop update signature verification failed.") from None
    spec = compute.decode_object(payload)
    if (
        spec.get("schema") != "chemrefine.desktop/1"
        or spec.get("revision") != offer.revision
        or spec.get("channel") != offer.channel
        or spec.get("edition") != app.edition
        or spec.get("build") != offer.build
        or spec.get("files", {}).get(offer.filename(app)) != offer.artifact.model_dump()
    ):
        raise ConfigError("The signed update does not match this build or installer.")


def _order(build: str) -> tuple[Version, int]:
    """Compare desktop refresh numbers numerically without changing the worker package version."""
    package, _, number = build.partition("-r")
    return Version(package), int(number or "0")


def _candidate(app: Desktop, channel: Channel, release: dict[str, Any]) -> Offer | None:
    """Reject wrong-edition, draft, cross-channel, duplicate and unexpected asset identities."""
    rev = release["target_commitish"]
    if release["draft"] or not isinstance(rev, str) or not re.fullmatch("[a-f0-9]{40}", rev):
        return None
    # A fork preview tags its build workflow. The paired source record identifies
    # the exact Sterling commit that must match the tag and the installed manifest.
    markers = [f for f in release["assets"] if f["name"].startswith("sterling-source-")]
    if markers:
        if len(markers) != 1 or channel != "preview" or app.edition != "main":
            return None
        source = markers[0]
        marker = re.fullmatch(r"sterling-source-([a-f0-9]{40})\.json", source["name"])
        if not marker or source.get("state") != "uploaded":
            return None
        rev = marker[1]
        base = f"https://github.com/{_REPO}/releases/download/desktop-main-{rev[:12]}"
        if source.get("browser_download_url") != f"{base}/{source['name']}":
            return None
    middle = "" if channel == "preview" else channel + "-"
    tag = f"desktop-{app.edition}-{middle}{rev[:12]}"
    if release["tag_name"] != tag or release["prerelease"] != (channel != "stable"):
        return None
    if channel == "preview" and app.public_key:
        # Legacy releases predate publisher signatures. Never let an unsigned
        # installer from an old cache or an unrelated release become executable.
        proofs = [a for a in release["assets"] if a["name"] == "desktop-update.json"]
        if not markers or len(proofs) != 1 or proofs[0].get("state") != "uploaded":
            return None
        proof_url = f"https://github.com/{_REPO}/releases/download/{tag}/desktop-update.json"
        if proofs[0].get("browser_download_url") != proof_url:
            return None
    names = []
    for item in release["assets"]:
        ext = r"tar\.gz" if app.portable else "(dmg|exe|deb)"
        match = re.fullmatch(
            r"ChemRefine-(" + _BUILD + ")-" + app.edition + "-" + app.target + r"\." + ext,
            item["name"],
        )
        if match:
            names.append((match[1], item))
    if len(names) != 1:
        return None
    build, asset = names[0]
    if not isinstance(asset.get("digest"), str) or not re.fullmatch(
        "sha256:[a-f0-9]{64}", asset["digest"]
    ):
        return None
    details = Artifact(size=asset["size"], sha256=asset["digest"].removeprefix("sha256:"))
    offer = Offer(build=build, revision=rev, channel=channel, artifact=details)
    if asset["state"] != "uploaded" or asset["browser_download_url"] != offer.url(app):
        raise ConfigError("Unexpected installer name or destination.")
    return offer


def _signed(app: Desktop, offer: Offer) -> Offer:
    """Download only a candidate's small signed envelope, never an executable on check."""
    if offer.channel != "preview" or app.public_key:
        url = offer.url(app).rsplit("/", 1)[0] + "/desktop-update.json"
        envelope = compute.decode_object(_read(url, 65536))
        offer = Offer(
            **{**offer.model_dump(), "proof": envelope["proof"], "signature": envelope["signature"]}
        )
    _trusted(app, offer)
    return offer


def discover(app: Desktop, prefs: Preferences) -> list[Offer]:
    """Find the best upgrade, current rollback copy and closest earlier compatible installer."""
    if (app.channel == "preview") != (prefs.channel == "preview"):
        raise ConfigError("Choose an update channel compatible with this installation.")
    entries = json.loads(_read(_RELEASES, 4096 * 1024))
    if not isinstance(entries, list):
        raise ConfigError("Invalid release catalog.")
    visible = [v for item in entries if (v := _candidate(app, prefs.channel, item))]
    visible.sort(key=lambda v: _order(v.build), reverse=True)
    current = _order(app.build)
    best = next((v for v in visible if _order(v.build) > current), None)
    local = (
        visible
        if prefs.channel == app.channel
        else [v for item in entries if (v := _candidate(app, app.channel, item))]
    )
    same = next((v for v in local if v.build == app.build and v.revision == app.revision), None)
    prior = next((v for v in visible if _order(v.build) < current), None)
    return [_signed(app, v) for v in (best, same, prior) if v]


def _location(app: Desktop, offer: Offer) -> Path:
    """Keep exact releases side by side."""
    return _home(app) / offer.revision / offer.filename(app)


def _verify(file: Path, asset: Artifact) -> None:
    """Re-read the private artifact, never trusting a name or saved flag."""
    if (
        file.resolve() != file
        or not portable_files.is_private(file)
        or file.stat().st_size != asset.size
    ):
        raise ConfigError("The local installer is missing, shared or changed.")
    with io.readonly_fd(file) as descriptor, os.fdopen(descriptor, "rb", closefd=False) as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != asset.sha256:
            raise ConfigError("Installer checksum mismatch. Keep the current application.")


def stage(app: Desktop, offer: Offer, progress: Progress) -> None:
    """Download to a private temporary file, enforce byte count and digest, then publish."""
    _trusted(app, offer)
    dest = _location(app, offer)
    with io.user_write(dest):
        _private(dest.parent)
        if not io.absent(dest) and not io.absent(dest.parent / "receipt.json"):
            try:
                _verify(dest, offer.artifact)
            except ConfigError:
                # A damaged file may be replaced only by a freshly verified copy.
                pass
            else:
                wire.save(dest.parent / "receipt.json", offer)
                return
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            scratch = Path(tmp) / "payload"
            total = offer.artifact.size
            with (
                _response(offer.url(app)) as source,
                os.fdopen(portable_files.open_private(scratch, exclusive=True), "wb") as output,
            ):
                remaining = total
                while remaining:
                    block = source.read(min(remaining, 1024**2))
                    if not block:
                        raise ConfigError("Download incomplete. The installed app was not changed.")
                    output.write(block)
                    remaining -= len(block)
                    progress(f"{offer.build} · {100 * (total - remaining) // total}% downloaded")
                if source.read(1):
                    raise ConfigError("Unexpected bytes after the update package.")
                output.flush()
                os.fsync(output.fileno())
            _verify(scratch, offer.artifact)
            scratch.replace(dest)
        _verify(dest, offer.artifact)
        wire.save(dest.parent / "receipt.json", offer)


def cached(app: Desktop) -> list[Offer]:
    """Keep verified rollback candidates visible across restarts, even while offline."""
    saved = []
    for folder, is_dir in io.tree_entries(_home(app)):
        if is_dir and re.fullmatch("[0-9a-f]{40}", folder.name):
            note = folder / "receipt.json"
            if not io.absent(note):
                offer = wire.load(note, Offer)
                if offer.revision != folder.name:
                    raise ConfigError("Update receipt does not match its folder.")
                if app.channel == "preview" and app.public_key and not offer.signature:
                    continue
                if (offer.channel == "preview") == (app.channel == "preview"):
                    _trusted(app, offer)
                    saved.append(offer)
    return saved


def describe(app: Desktop, offer: Offer) -> dict[str, Any]:
    """No release text, URLs to execute, or private filesystem arguments from the webview."""
    relation = (
        "current"
        if offer.revision == app.revision
        else "upgrade"
        if _order(offer.build) > _order(app.build)
        else "rollback"
    )
    return {
        "revision": offer.revision,
        "authenticated": bool(app.public_key and offer.signature),
        "build": offer.build,
        "channel": offer.channel,
        "name": offer.filename(app),
        "sha256": offer.artifact.sha256,
        "size": offer.artifact.size,
        "action": relation,
        "downloaded": not io.absent(_location(app, offer))
        and not io.absent(_location(app, offer).parent / "receipt.json"),
    }


def open_installer(app: Desktop, offer: Offer) -> None:
    """Reveal previews only. Signed builds can hand a verified installer to the OS for approval."""
    _trusted(app, offer)
    file = _location(app, offer)
    _verify(file, offer.artifact)
    path = (
        file.parent if (app.channel == "preview" and not app.public_key) or app.portable else file
    )
    if sys.platform == "win32":
        os.startfile(str(path))  # type: ignore[attr-defined]  # noqa: S606
    else:
        launch = "/usr/bin/open" if sys.platform == "darwin" else "/usr/bin/xdg-open"
        subprocess.Popen(  # noqa: S603 - fixed desktop opener with reverified input
            [launch, str(path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )


def prepare_mac(app: Desktop, offer: Offer) -> Prepared:
    """Require the exact publisher-approved build before mounting a downloaded image."""
    from chemrefine import desktop_macos

    if (
        not app.public_key
        or app.edition != "main"
        or app.channel != "preview"
        or app.target not in ("macos-arm64", "macos-x86_64")
        or offer.revision == app.revision
        or _order(offer.build) <= _order(app.build)
    ):
        raise ConfigError("Install on quit requires a newer, signed QUAC Mac update.")
    _trusted(app, offer)
    image = _location(app, offer)
    _verify(image, offer.artifact)
    return desktop_macos.prepare(app, offer, image)
