"""Stage a private CPython, verified dependencies and the local application wheel."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import runpy
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import unquote, urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["version"]
RUNTIMES = json.loads((HERE / "python.json").read_text("utf-8"))


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(cache: Path, url: str, sha256: str) -> Path:
    """Recheck cached files too. Only publish complete downloads to the builder cache."""
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.hostname not in {"files.pythonhosted.org", "github.com"}:
        raise ValueError("Unexpected download origin")
    name = unquote(parts.path.rsplit("/", 1)[-1])
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]+", name):
        raise ValueError("Unsafe archive name")
    dest = cache / name
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=cache) as folder:
            staged = Path(folder) / name
            for attempt in range(3):
                try:
                    with (
                        urllib.request.urlopen(url, timeout=120) as source,  # noqa: S310
                        staged.open("wb") as target,
                    ):
                        shutil.copyfileobj(source, target)
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)
            if digest(staged) != sha256:
                raise ValueError(f"Corrupt download: {name}")
            staged.replace(dest)
    if digest(dest) != sha256:
        raise ValueError(f"Corrupt cached file: {name}")
    return dest


def host() -> str:
    architecture = {"amd64": "x86_64", "aarch64": "arm64"}.get(
        platform.machine().lower(), platform.machine().lower()
    )
    system = {"win32": "windows", "darwin": "macos"}.get(sys.platform, sys.platform)
    return f"{system}-{architecture}"


def run(*args: str | Path) -> None:
    """Build or check with explicit executables and no shell interpretation."""
    subprocess.run(args, check=True)  # noqa: S603


def linux_bindings(site: Path, payload: Path) -> None:
    """Bundle only the matching GTK Python bindings, never the host's site-packages."""
    for package in ("gi", "cairo"):
        src = Path("/usr/lib/python3/dist-packages") / package
        if not list(src.glob("*.cpython-312-*.so")):
            raise RuntimeError("Build Linux on Ubuntu 24.04 with python3-gi and python3-cairo")
        shutil.copytree(src, site / package, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copyfile(
            Path(f"/usr/share/doc/python3-{package}/copyright"),
            payload / f"{package}-copyright.txt",
        )


def stage(args: argparse.Namespace) -> None:
    target = host()
    if args.target != target or target not in RUNTIMES:
        raise ValueError(f"Use a native {args.target} builder, found {target}")
    if not re.fullmatch("[0-9a-f]{40}", args.revision):
        raise ValueError("Expected a full Git revision")
    edition = "main" if (ROOT / "rust/chemrefine-python").is_dir() else "python"
    if args.edition != edition:
        raise ValueError(f"This tree supplies the {edition} edition")
    native = target == "linux-x86_64" and edition == "main"
    tag = "cp311-abi3-manylinux*_x86_64" if native else "py3-none-any"
    (wheel,) = args.wheels.resolve().glob(f"chemrefine-{VERSION}-{tag}.whl")
    if not wheel.is_file():
        raise FileNotFoundError(wheel)
    payload = args.payload.resolve()
    payload.mkdir(parents=True, exist_ok=False)
    cache = args.cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    runtime = RUNTIMES[target]
    archive = fetch(cache, **runtime)
    with tarfile.open(archive, "r:gz") as tree:
        tree.extractall(payload, filter="data")
    python = payload / "python"
    windows = sys.platform == "win32"
    exe = python / ("python.exe" if windows else "bin/python3")
    site = python / ("Lib/site-packages" if windows else "lib/python3.12/site-packages")
    pip = [exe, "-I", "-B", "-m", "pip", "--isolated", "--disable-pip-version-check"]
    install = [
        *pip,
        "install",
        "--no-compile",
        "--no-cache-dir",
        "--no-index",
        "--no-build-isolation",
    ]
    locks = HERE / "locks"
    urls = (locks / f"{target}.txt").read_text("utf-8").splitlines()
    builder = (locks / "builder.txt").read_text("utf-8").strip()
    with ThreadPoolExecutor(max_workers=6) as pool:
        downloads = list(pool.map(lambda s: fetch(cache, *s.split("#sha256=")), [builder, *urls]))
    # Only proxy_tools lacks a wheel. Build its verified source with a pinned backend.
    run(*install, "--no-deps", downloads[0])
    with tempfile.TemporaryDirectory(dir=cache) as folder:
        for item in downloads[1:]:
            shutil.copyfile(item, Path(folder) / item.name)
        shutil.copyfile(wheel, Path(folder) / wheel.name)
        run(*install, "--find-links", folder, f"chemrefine[desktop]=={VERSION}")
    run(*pip, "uninstall", "-y", "setuptools")
    run(*pip, "check")
    if not windows and sys.platform == "linux":
        linux_bindings(site, payload)
    # Pip-generated entry points contain absolute paths to the build machine.
    # The desktop uses its own launchers and python -m for child processes.
    if windows:
        shutil.rmtree(python / "Scripts", ignore_errors=True)
    else:
        for path in (python / "bin").iterdir():
            if path.name not in {"python", "python3", "python3.12"}:
                path.unlink()
    for cache_dir in list(python.rglob("__pycache__")):
        shutil.rmtree(cache_dir)
    # Keep the fork's own wheel available after a move for optional engine environments.
    (python / "chemrefine-wheel").mkdir()
    shutil.copyfile(wheel, python / "chemrefine-wheel" / wheel.name)
    shutil.copyfile(HERE / "launch.py", payload / "launch.py")
    shutil.copyfile(ROOT / "LICENSE", payload / "LICENSE")
    # A Mac or Windows controller can prepare a Linux worker with the same fork.
    portable = args.worker_wheels or args.wheels
    (worker,) = portable.glob(f"chemrefine-{VERSION}-py3-none-any.whl")
    (python / "worker-wheel").mkdir()
    release = runpy.run_path(str(HERE / "portable_worker.py"))["release"](edition)
    if "sha256" in release and digest(worker) != release["sha256"]:
        raise ValueError("Supply the approved portable worker with --worker-wheels")
    shutil.copyfile(worker, python / "worker-wheel" / worker.name)
    channel = os.environ.get("CHEMREFINE_CHANNEL", "preview")
    public = os.environ.get("CHEMREFINE_UPDATE_PUBLIC_KEY", "")
    if channel not in {"preview", "beta", "stable", "nightly"} or (
        channel != "preview"
        and (
            not re.fullmatch("[0-9a-f]{64}", public)
            or (channel == "stable" and not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", VERSION))
        )
    ):
        raise ValueError(
            "Signed channels require a trusted update key. Stable requires a final version."
        )
    owner = "sterling-group" if os.environ.get("QUAC_STERLING_SOURCE") == "1" else "quac88"
    quac = owner == "sterling-group" and channel == "preview"
    if quac:
        public = os.environ.get("QUAC_PREVIEW_PUBLIC_KEY", "")
        if not re.fullmatch("[0-9a-f]{64}", public):
            raise ValueError("Invalid QUAC update verification key.")
    manifest = {
        "channel": channel,
        "check_daily": quac,
        "update_public_key": (public or None) if quac or channel != "preview" else None,
        "desktop_build": release["build"],
        "worker_revision": release.get("revision", args.revision),
        "worker_sha256": digest(worker),
        "edition": edition,
        "version": VERSION,
        "revision": args.revision,
        "source": f"https://github.com/{owner}/ChemRefine/tree/{args.revision}",
        "target": target,
        "native_planner": native,
        "python": runtime,
        "application": {"wheel": wheel.name, "sha256": digest(wheel)},
        "dependencies": urls,
        "build_dependency": builder,
    }
    (payload / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")
    run(exe, "-I", "-B", "-X", "utf8", payload / "launch.py", "--self-test")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=RUNTIMES, required=True)
    parser.add_argument("--edition", choices=("main", "python"), required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--worker-wheels", type=Path)
    for name in ("payload", "cache", "wheels"):
        parser.add_argument("--" + name, type=Path, required=True)
    stage(parser.parse_args())
